"""Run and score the frozen BACK-51 GPU-to-GPU peer fabric leg study."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simllm.backends.composed_rnic import (
    ComposedRnicCell,
    ComposedRnicDmaObservations,
    ComposedRnicSession,
)
from simllm.backends.rnic_records import rnic_session_config_from_json
from simllm.core import (
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CompletionReducer,
    ControlMode,
    ControlWork,
    ExecutionGraph,
    ExecutionOperation,
    OperationCorrelation,
    RequestPhase,
    RnicAuthorityMode,
    ScheduledRequest,
    StepRecord,
    VirtualClock,
)
from simllm.core.authority import check_completion_event_projection

STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_JSON = STUDY_DIR / "expectations.json"
EXPECTATIONS_MD = STUDY_DIR / "expectations.md"
RNIC_SOURCE_DIR = REPO_ROOT / "simllm" / "backends" / "rnic"

INITIAL_FREEZE_COMMIT = "38aaaefb4b12869b47c13299623c6bc678436c4a"
FREEZE_COMMIT = "51934d35126217501a9d77dcb0785b9797221c1c"
EXPECTED_EXPECTATIONS_JSON_SHA256 = (
    "24b534205e256a9619a301170951862895aa2fc0f1854616c548060cdb848183"
)
EXPECTED_EXPECTATIONS_MD_SHA256 = (
    "8fedfdd41579e09181b010d2eceea4c810ab94a4b234d46252e8b50e157b128e"
)

T0 = 7_000


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def _native_executable(build_dir: Path, name: str) -> Path:
    candidates = (
        build_dir / name,
        build_dir / f"{name}.exe",
        build_dir / "Release" / name,
        build_dir / "Release" / f"{name}.exe",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError(f"native executable {name} not found under {build_dir}")


def _build_and_ctest(build_dir: Path) -> dict[str, int]:
    subprocess.run(
        [
            "cmake",
            "-S",
            str(RNIC_SOURCE_DIR),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DSIMLLM_RNIC_BUILD_TESTS=ON",
            "-DSIMLLM_RNIC_BUILD_TOOLS=ON",
            "-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON",
        ],
        check=True,
    )
    subprocess.run(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "--parallel",
        ],
        check=True,
    )
    completed = subprocess.run(
        [
            "ctest",
            "--test-dir",
            str(build_dir),
            "-C",
            "Release",
            "--output-on-failure",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    print(completed.stdout, end="")
    match = re.search(
        r"100% tests passed, (\d+) tests failed out of (\d+)",
        completed.stdout,
    )
    if match is None:
        raise RuntimeError("failed to parse native CTest summary")
    failed = int(match.group(1))
    total = int(match.group(2))
    return {"passed": total - failed, "failed": failed, "total": total}


def _profile(rate_gbps: int) -> CoarseDeviceProfile:
    return CoarseDeviceProfile(
        gpus_per_node=8,
        rnics_per_node=8,
        rnic_rate_bps=rate_gbps * 1_000_000_000,
        nvlink_rate_bps=100_000_000_000,
        launch_service_ps=0,
        control_service_ps=0,
        nccl_channel_service_ps=0,
        completion_delivery_ps=0,
        copy_engines=(),
        goal_base_tag=1000,
    )


def _graph(
    step_index: int,
    release_ps: int,
    payload_bytes: int,
    wqe_count: int,
    request_id: str,
) -> ExecutionGraph:
    correlation = OperationCorrelation(request_ids=(request_id,))
    operations = tuple(
        ExecutionOperation(
            operation_id=f"dma-wqe-{ordinal}",
            rank=0,
            logical_queue=f"dma-control-{ordinal}",
            work=ControlWork(
                message=f"dma-send-{ordinal}",
                destination_ranks=(8,),
                payload_bytes=payload_bytes,
                mode=ControlMode.SYNCHRONOUS,
            ),
            correlation=correlation,
        )
        for ordinal in range(wqe_count)
    )
    return ExecutionGraph(
        execution_id=f"{request_id}-step-{step_index}-at-{release_ps}",
        step_index=step_index,
        released_at_ps=release_ps,
        operations=operations,
        completion_operation_ids=(operations[-1].operation_id,),
    )


def _project_three_steps(cell: ComposedRnicCell, label: str) -> dict[str, Any]:
    clock = VirtualClock(T0)
    reducer = CompletionReducer(clock)
    session = ComposedRnicSession(cell, session_id=label)
    runtime = CoarseDeviceRuntime(
        _profile(cell.link_rate_gbps),
        authority_mode=RnicAuthorityMode.STRUCTURAL,
        native_session=session,
    )
    request_id = f"{label}-req"
    step_latencies: list[int] = []
    for step_index in range(3):
        phase = RequestPhase.PREFILL if step_index == 0 else RequestPhase.DECODE
        record = StepRecord(
            step_index=step_index,
            virtual_time_ps=clock.now_ps,
            scheduled=[ScheduledRequest(request_id, phase, 1)],
            num_sampled=1,
            sampled_request_ids=[request_id],
        )
        graph = _graph(
            step_index,
            clock.now_ps,
            cell.payload_bytes,
            cell.wqe_count,
            request_id,
        )
        execution = runtime.execute(graph)
        report = runtime.last_report
        if report is None:
            raise RuntimeError(f"missing runtime report for {label}")
        check_completion_event_projection(graph, execution, report)
        step = reducer.reduce(record, graph, execution, report)
        step_latencies.append(step.step_latency_ps)

    metric = reducer.latest_request_metrics[0]
    assert metric.ttft_ps is not None
    assert metric.tpot_ps is not None
    assert metric.tpot_ps.denominator == 1
    return {
        "session_id": label,
        "jct_ps": cell.jct_ps,
        "step_latencies_ps": step_latencies,
        "ttft_ps": metric.ttft_ps,
        "tpot_ps": metric.tpot_ps.numerator,
    }


def _cpp_validate_effective_hardware(
    session_record_exe: Path,
    scratch_dir: Path,
    effective_hw: dict[str, Any],
) -> bool:
    raw = _canonical_json_bytes(effective_hw)
    sha = _sha256_bytes(raw)
    target = scratch_dir / f"ehw_{sha[:16]}.json"
    target.write_bytes(raw)
    proc = subprocess.run(
        [
            str(session_record_exe),
            "--validate-effective-hardware",
            str(target),
            sha,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def _python_validate_session_config(
    template_record: dict[str, Any],
    effective_hw: dict[str, Any],
) -> bool:
    candidate = copy.deepcopy(template_record)
    candidate["effective_hardware"] = effective_hw
    candidate["hardware_config_sha256"] = _sha256_bytes(
        _canonical_json_bytes(effective_hw)
    )
    try:
        rnic_session_config_from_json(candidate)
    except (TypeError, ValueError):
        return False
    return True


def run_study(output_root: Path, build_dir: Path | None = None) -> dict[str, Any]:
    out_resolved = output_root.resolve()
    try:
        out_resolved.relative_to(REPO_ROOT)
        inside_repo = True
    except ValueError:
        inside_repo = False
    if inside_repo:
        raise RuntimeError(
            "--output-root must reside outside the repository checkout"
        )
    out_resolved.mkdir(parents=True, exist_ok=True)

    expectations = json.loads(EXPECTATIONS_JSON.read_text(encoding="utf-8"))
    json_sha = _sha256_file(EXPECTATIONS_JSON)
    md_sha = _sha256_file(EXPECTATIONS_MD)

    ancestry_initial = (
        subprocess.run(
            [
                "git",
                "-C",
                str(REPO_ROOT),
                "merge-base",
                "--is-ancestor",
                INITIAL_FREEZE_COMMIT,
                "HEAD",
            ],
            check=False,
        ).returncode
        == 0
    )
    ancestry_final = (
        subprocess.run(
            [
                "git",
                "-C",
                str(REPO_ROOT),
                "merge-base",
                "--is-ancestor",
                FREEZE_COMMIT,
                "HEAD",
            ],
            check=False,
        ).returncode
        == 0
    )
    freeze_json_sha = _sha256_bytes(
        subprocess.run(
            [
                "git",
                "-C",
                str(REPO_ROOT),
                "show",
                f"{FREEZE_COMMIT}:examples/rnic_gpu_peer_fabric_v1/expectations.json",
            ],
            check=True,
            capture_output=True,
        ).stdout
    )
    freeze_md_sha = _sha256_bytes(
        subprocess.run(
            [
                "git",
                "-C",
                str(REPO_ROOT),
                "show",
                f"{FREEZE_COMMIT}:examples/rnic_gpu_peer_fabric_v1/expectations.md",
            ],
            check=True,
            capture_output=True,
        ).stdout
    )
    g1_ok = (
        ancestry_initial
        and ancestry_final
        and json_sha == EXPECTED_EXPECTATIONS_JSON_SHA256 == freeze_json_sha
        and md_sha == EXPECTED_EXPECTATIONS_MD_SHA256 == freeze_md_sha
    )

    ephemeral_build = build_dir is None
    active_build = (
        (out_resolved / "cmake_build") if build_dir is None else build_dir.resolve()
    )
    ctest_summary = _build_and_ctest(active_build)
    g2_ok = ctest_summary["failed"] == 0 and ctest_summary["passed"] >= 14

    probe_exe = _native_executable(
        active_build, "simllm_rnic_gpu_peer_fabric_probe"
    )
    gpu_test_exe = _native_executable(
        active_build, "simllm_rnic_gpu_device_test"
    )
    session_record_exe = _native_executable(
        active_build, "simllm_rnic_session_record_test"
    )
    probe_binary_sha256 = _sha256_file(probe_exe)
    session_record_binary_sha256 = _sha256_file(session_record_exe)

    # Check frozen baseline artifacts and live regeneration of rnic_gpu_endpoint_v1
    # and BACK-50 second-device effective hardware digests.
    artifact_checks: dict[str, bool] = {}
    for rel_path, expected_sha in expectations["frozen_artifact_sha256"].items():
        artifact_checks[rel_path] = _sha256_file(REPO_ROOT / rel_path) == expected_sha
    live_gpu_endpoint_csv = subprocess.run(
        [str(gpu_test_exe), "--study-csv"],
        check=True,
        capture_output=True,
    ).stdout
    live_gpu_endpoint_ok = (
        _sha256_bytes(live_gpu_endpoint_csv)
        == expectations["frozen_artifact_sha256"][
            "examples/rnic_gpu_endpoint_v1/results.csv"
        ]
    )
    g3_ok = all(artifact_checks.values()) and live_gpu_endpoint_ok

    probe_json_path = out_resolved / "probe_output.json"
    subprocess.run(
        [str(probe_exe), "--out", str(probe_json_path)],
        check=True,
    )
    probe = json.loads(probe_json_path.read_text(encoding="utf-8"))

    # E5 and R8 validation in both C++ and Python before cleaning up build_dir.
    scratch_ehw = out_resolved / "ehw_checks"
    scratch_ehw.mkdir(parents=True, exist_ok=True)
    routes = probe["e5_effective_hardware_routes"]
    disabled_rec = routes["disabled"]
    p2p_rec = routes["pcie_switch_p2p"]
    scale_up_rec = routes["dedicated_scale_up_port"]

    e5_cpp_valid = all(
        _cpp_validate_effective_hardware(
            session_record_exe, scratch_ehw, rec["effective_hardware"]
        )
        for rec in (disabled_rec, p2p_rec, scale_up_rec)
    )
    e5_py_valid = all(
        _python_validate_session_config(rec, rec["effective_hardware"])
        for rec in (disabled_rec, p2p_rec, scale_up_rec)
    )
    route_hashes = {
        disabled_rec["hardware_config_sha256"],
        p2p_rec["hardware_config_sha256"],
        scale_up_rec["hardware_config_sha256"],
    }
    disabled_gpu_entry = disabled_rec["effective_hardware"]["dma"]["gpu_devices"][0]
    p2p_gpu_entry = p2p_rec["effective_hardware"]["dma"]["gpu_devices"][0]
    scale_gpu_entry = scale_up_rec["effective_hardware"]["dma"]["gpu_devices"][0]
    e5_ok = (
        "peer_route" not in disabled_gpu_entry
        and p2p_gpu_entry.get("peer_route") == "pcie_switch_p2p"
        and scale_gpu_entry.get("peer_route") == "dedicated_scale_up_port"
        and len(route_hashes) == 3
        and e5_cpp_valid
        and e5_py_valid
    )

    # R8: malformed or disabled peer_route values rejected in both C++ and Python.
    r8_bad_values: list[Any] = ["disabled", "", "nvlink_mesh", 1]
    r8_checks: list[bool] = []
    for idx, bad_val in enumerate(r8_bad_values):
        bad_ehw = copy.deepcopy(p2p_rec["effective_hardware"])
        bad_ehw["dma"]["gpu_devices"][0]["peer_route"] = bad_val
        cpp_rejected = not _cpp_validate_effective_hardware(
            session_record_exe, scratch_ehw, bad_ehw
        )
        py_rejected = not _python_validate_session_config(
            {**p2p_rec, "session_id": f"bad-{idx}"}, bad_ehw
        )
        r8_checks.append(cpp_rejected and py_rejected)
    shutil.rmtree(scratch_ehw, ignore_errors=True)
    if ephemeral_build:
        shutil.rmtree(active_build, ignore_errors=True)

    # Evaluate G4 and G5 across E1 and E2 isolated peer transfer cells.
    isolated_cells = list(probe["e1_posted_write"]) + list(
        probe["e2_nonposted_read"]
    )
    g4_ok = all(
        row["host_requester_tx"] == 0
        and row["host_completer_tx"] == 0
        and row["host_requester_bytes"] == 0
        and row["host_completer_bytes"] == 0
        and row["attributed_requester_tx"]
        == row["attributed_completer_tx"]
        == row["total_transactions"]
        == 1
        and row["attributed_useful_bytes"]
        == row["total_useful_bytes"]
        == row["payload_bytes"]
        and row["gpu4002_requester_useful_bytes"] == row["payload_bytes"]
        and row["gpu4003_completer_useful_bytes"] == row["payload_bytes"]
        and row["d2h_modeled_link_bytes"] == row["h2d_modeled_link_bytes"]
        and row["d2h_modeled_link_bytes"] + row["h2d_modeled_link_bytes"]
        == row["modeled_link_bytes"]
        for row in isolated_cells
    )
    g5_ok = all(
        row["qpc_transactions"] == 0 and row["mtt_mpt_transactions"] == 0
        for row in isolated_cells
    ) and all(
        row["rnic_memory_access_count"] == 8
        for row in probe["e4_and_b4_dma"]["p2p_endpoint_ledgers"]
    )

    refusals = probe["refusal_controls"]
    g6_ok = bool(refusals["transactional_state_unchanged"])

    fatal_guards = {
        "G1_expectations_sha256_freeze_ancestry_and_external_output_root": g1_ok,
        "G2_native_rnic_ctest_release_werror_all_green": g2_ok,
        "G3_accepted_rnic_artifacts_and_back50_effective_hardware_digests_byte_identical": g3_ok,
        "G4_zero_host_endpoint_charge_and_100pct_endpoint_conservation_on_peer_transfers": g4_ok,
        "G5_zero_mkey_mpt_mtt_translation_reads_on_gpu_peer_transfers": g5_ok,
        "G6_transactional_peer_route_and_endpoint_rejections_leave_fabric_and_registry_unchanged": g6_ok,
    }
    if not all(fatal_guards.values()):
        failed = [k for k, v in fatal_guards.items() if not v]
        raise RuntimeError(f"VOID: fatal guard(s) failed: {failed}")

    # Score E1: 12 PostedWrite cells.
    e1_exp = expectations["exact_oracles"][0]["expected"]
    e1_residuals: dict[str, int] = {}
    e1_shape_ok = len(probe["e1_posted_write"]) == e1_exp["cell_count"]
    for row in probe["e1_posted_write"]:
        key = f"{row['payload_bytes']}_{row['lane_count']}_{row['switch_base_latency_ps']}"
        p_key = str(row["payload_bytes"])
        e1_residuals[key] = abs(
            row["completed_at_ps"] - e1_exp["completed_at_ps"][key]
        )
        e1_shape_ok = (
            e1_shape_ok
            and row["request_direction"] == "device_to_device"
            and row["requester_endpoint_id"] == 4002
            and row["completer_endpoint_id"] == 4003
            and row["completer_kind"] == "gpu"
            and row["modeled_link_bytes"]
            == e1_exp["modeled_link_bytes_total"][p_key]
        )
    e1_pass = e1_shape_ok and max(e1_residuals.values()) == 0

    # Score E2: 12 NonPostedRead cells.
    e2_exp = expectations["exact_oracles"][1]["expected"]
    e2_residuals: dict[str, int] = {}
    e2_ready_residuals: dict[str, int] = {}
    e2_shape_ok = len(probe["e2_nonposted_read"]) == e2_exp["cell_count"]
    for row in probe["e2_nonposted_read"]:
        key = f"{row['payload_bytes']}_{row['lane_count']}_{row['switch_base_latency_ps']}"
        r_key = f"{row['lane_count']}_{row['switch_base_latency_ps']}"
        p_key = str(row["payload_bytes"])
        e2_residuals[key] = abs(
            row["completed_at_ps"] - e2_exp["completed_at_ps"][key]
        )
        e2_ready_residuals[key] = abs(
            row["completion_ready_at_ps"]
            - e2_exp["completion_ready_at_ps"][r_key]
        )
        e2_shape_ok = (
            e2_shape_ok
            and row["request_direction"] == "device_to_device"
            and row["requester_endpoint_id"] == 4002
            and row["completer_endpoint_id"] == 4003
            and row["completer_kind"] == "gpu"
            and row["modeled_link_bytes"]
            == e2_exp["modeled_link_bytes_total"][p_key]
        )
    e2_pass = (
        e2_shape_ok
        and max(e2_residuals.values()) == 0
        and max(e2_ready_residuals.values()) == 0
    )

    # Score E3: pipelining savings at sw_ps = 0.
    e3_exp = expectations["exact_oracles"][2]["expected"]
    e3_savings: dict[str, int] = {}
    e3_residuals: dict[str, int] = {}
    for row in probe["e1_posted_write"]:
        if row["switch_base_latency_ps"] != 0:
            continue
        key = f"{row['payload_bytes']}_{row['lane_count']}"
        saving = 2 * row["single_hop_completed_at_ps"] - row["completed_at_ps"]
        e3_savings[key] = saving
        e3_residuals[key] = abs(saving - e3_exp["pipelining_savings_ps"][key])
    e3_pass = (
        len(e3_residuals) == len(e3_exp["pipelining_savings_ps"])
        and max(e3_residuals.values()) == 0
    )

    # Score E4: three-device peer stage + RNIC GPUDirect conservation and TTFT/TPOT projection.
    e4_exp = expectations["exact_oracles"][3]["expected"]
    zero_obs = ComposedRnicDmaObservations.from_json(
        probe["e4_and_b4_dma"]["zero_penalty_observations"]
    )
    e4_projections: dict[str, Any] = {}
    e4_residuals: dict[str, int] = {}
    for payload in (4096, 16384):
        for lanes in (16, 8):
            key = f"{payload}_{lanes}"
            gd_proj = _project_three_steps(
                zero_obs.single_wqe[("gpu_direct", payload, lanes, 400)],
                f"gd-{key}",
            )
            p2p_proj = _project_three_steps(
                zero_obs.single_wqe[("gpu_p2p_direct", payload, lanes, 400)],
                f"p2p-{key}",
            )
            ttft_delta = p2p_proj["ttft_ps"] - gd_proj["ttft_ps"]
            tpot_delta = p2p_proj["tpot_ps"] - gd_proj["tpot_ps"]
            expected_delta = e4_exp["p2p_delta_ps"][key]
            e4_projections[key] = {
                "gpu_direct_ttft_ps": gd_proj["ttft_ps"],
                "gpu_p2p_direct_ttft_ps": p2p_proj["ttft_ps"],
                "ttft_delta_ps": ttft_delta,
                "tpot_delta_ps": tpot_delta,
            }
            e4_residuals[key] = max(
                abs(ttft_delta - expected_delta),
                abs(tpot_delta - expected_delta),
            )
    e4_ledgers_ok = len(
        probe["e4_and_b4_dma"]["p2p_endpoint_ledgers"]
    ) == e4_exp["cell_count"] and all(
        row["host_completer_transactions"] == e4_exp["host_control_transactions"]
        and row["host_completer_useful_bytes"]
        == e4_exp["host_control_useful_bytes"]
        and row["host_requester_transactions"] == 0
        and row["gpu4002_requester_transactions"] == 1
        and row["gpu4002_requester_useful_bytes"] == row["payload_bytes"]
        and row["gpu4003_completer_transactions"] == 2
        and row["gpu4003_completer_useful_bytes"] == 2 * row["payload_bytes"]
        for row in probe["e4_and_b4_dma"]["p2p_endpoint_ledgers"]
    )
    e4_pass = e4_ledgers_ok and max(e4_residuals.values()) == 0

    exact_oracle_results = {
        "E1_two_leg_pcie_p2p_posted_write_closed_form": {
            "passed": e1_pass,
            "max_residual_ps": max(e1_residuals.values()),
        },
        "E2_two_leg_pcie_p2p_nonposted_read_closed_form": {
            "passed": e2_pass,
            "max_residual_ps": max(e2_residuals.values()),
            "max_ready_residual_ps": max(e2_ready_residuals.values()),
        },
        "E3_per_tlp_switch_pipelining_savings_over_unpipelined_two_hop": {
            "passed": e3_pass,
            "pipelining_savings_ps": e3_savings,
            "max_residual_ps": max(e3_residuals.values()),
        },
        "E4_three_device_peer_stage_plus_rnic_gpudirect_conservation_and_ttft_projection": {
            "passed": e4_pass,
            "projections": e4_projections,
            "max_residual_ps": max(e4_residuals.values()),
        },
        "E5_effective_hardware_peer_route_projection_and_hash_separation": {
            "passed": e5_ok,
            "distinct_route_hashes": len(route_hashes),
            "route_sha256": {
                "disabled": disabled_rec["hardware_config_sha256"],
                "pcie_switch_p2p": p2p_rec["hardware_config_sha256"],
                "dedicated_scale_up_port": scale_up_rec[
                    "hardware_config_sha256"
                ],
            },
        },
    }

    # Score B1: tag-window ladder.
    b1_exp = expectations["behavioral_instances"][0]["expected"]
    b1_by_w = {
        str(row["max_outstanding_read_requests"]): row
        for row in probe["b1_tag_window"]
    }
    b1_pass = (
        b1_by_w["1"]["completed_at_ps"]
        > b1_by_w["2"]["completed_at_ps"]
        > b1_by_w["64"]["completed_at_ps"]
        and b1_by_w["1"]["outstanding_read_wait_ps"]
        > b1_by_w["2"]["outstanding_read_wait_ps"]
        > b1_by_w["64"]["outstanding_read_wait_ps"]
        and all(
            b1_by_w[w]["completed_at_ps"]
            == b1_exp["completed_at_ps_by_window"][w]
            and b1_by_w[w]["outstanding_read_wait_ps"]
            == b1_exp["outstanding_read_wait_ps_by_window"][w]
            for w in ("1", "2", "64")
        )
    )

    # Score B2: switch_path and acs penalties.
    b2_by_arm = {row["arm"]: row for row in probe["b2_path_penalties"]}
    b2_pass = (
        b2_by_arm["base"]["posted_write_completed_ps"]
        < b2_by_arm["base_plus_switch"]["posted_write_completed_ps"]
        < b2_by_arm["base_plus_switch_plus_acs"]["posted_write_completed_ps"]
        and b2_by_arm["base"]["nonposted_read_completed_ps"]
        < b2_by_arm["base_plus_switch"]["nonposted_read_completed_ps"]
        < b2_by_arm["base_plus_switch_plus_acs"]["nonposted_read_completed_ps"]
        and b2_by_arm["base_plus_switch"]["posted_write_switch_occurrences"]
        == 16
        and b2_by_arm["base_plus_switch_plus_acs"][
            "posted_write_acs_occurrences"
        ]
        == 16
        and b2_by_arm["base_plus_switch"]["nonposted_read_switch_occurrences"]
        == 8
        and b2_by_arm["base_plus_switch_plus_acs"][
            "nonposted_read_acs_occurrences"
        ]
        == 8
    )

    # Score B3: concurrent P2P and RNIC DMA contention.
    b3_row = probe["b3_contention"]
    b3_pass = (
        b3_row["contended_wqe_completed_ps"]
        > b3_row["isolated_wqe_completed_ps"]
        and b3_row["contended_link_queue_wait_ps"]
        > b3_row["isolated_link_queue_wait_ps"]
        and b3_row["contended_link_queue_wait_ps"] > 0
    )

    # Score B4: two-regime crossover against Root Complex host_bounce.
    rc_obs = ComposedRnicDmaObservations.from_json(
        probe["e4_and_b4_dma"]["rc_penalized_observations"]
    )
    b4_details: dict[str, Any] = {}
    b4_zero_ok = True
    b4_rc_ok = True
    for payload in (4096, 16384):
        hb_zero = _project_three_steps(
            zero_obs.single_wqe[("host_bounce", payload, 16, 400)],
            f"hb-zero-{payload}",
        )
        p2p_zero = _project_three_steps(
            zero_obs.single_wqe[("gpu_p2p_direct", payload, 16, 400)],
            f"p2p-zero-{payload}",
        )
        hb_rc = _project_three_steps(
            rc_obs.single_wqe[("host_bounce", payload, 16, 400)],
            f"hb-rc-{payload}",
        )
        p2p_rc = _project_three_steps(
            rc_obs.single_wqe[("gpu_p2p_direct", payload, 16, 400)],
            f"p2p-rc-{payload}",
        )
        zero_hop_diff = p2p_zero["ttft_ps"] - hb_zero["ttft_ps"]
        rc_saving = hb_rc["ttft_ps"] - p2p_rc["ttft_ps"]
        b4_zero_ok = (
            b4_zero_ok
            and zero_hop_diff == 4445
            and (p2p_zero["tpot_ps"] - hb_zero["tpot_ps"]) == 4445
        )
        b4_rc_ok = (
            b4_rc_ok
            and p2p_rc["ttft_ps"] < hb_rc["ttft_ps"]
            and p2p_rc["tpot_ps"] < hb_rc["tpot_ps"]
        )
        b4_details[str(payload)] = {
            "zero_penalty_host_bounce_ttft_ps": hb_zero["ttft_ps"],
            "zero_penalty_gpu_p2p_direct_ttft_ps": p2p_zero["ttft_ps"],
            "zero_penalty_p2p_minus_bounce_ps": zero_hop_diff,
            "rc_penalized_host_bounce_ttft_ps": hb_rc["ttft_ps"],
            "rc_penalized_gpu_p2p_direct_ttft_ps": p2p_rc["ttft_ps"],
            "rc_penalized_p2p_saving_ps": rc_saving,
        }
    b4_pass = b4_zero_ok and b4_rc_ok

    behavioral_results = {
        "B1_outstanding_read_tag_window_ladder_on_d2d_nonposted_read": {
            "passed": b1_pass,
            "observed": probe["b1_tag_window"],
        },
        "B2_switch_and_acs_path_penalties_shift_p2p_completion_monotonically": {
            "passed": b2_pass,
            "observed": probe["b2_path_penalties"],
        },
        "B3_concurrent_p2p_and_rnic_dma_contention_on_shared_pcie_links": {
            "passed": b3_pass,
            "observed": b3_row,
        },
        "B4_pcie_switch_p2p_crossover_against_root_complex_host_bounce": {
            "passed": b4_pass,
            "observed": b4_details,
        },
    }

    refusal_results = {
        "R1_default_disabled_peer_route_refuses_peer_device_local_transfer": bool(
            refusals["R1_default_disabled_peer_route"]
        ),
        "R2_dedicated_scale_up_port_route_refuses_pcie_peer_transfer_naming_comp34_comp35": bool(
            refusals["R2_dedicated_scale_up_port_route"]
        ),
        "R3_self_device_local_transfer_and_self_peer_owner_refused_under_p2p_route": bool(
            refusals["R3_self_device_local_transfer"]
        ),
        "R4_ungranted_peer_gpu_region_refused_under_p2p_route": bool(
            refusals["R4_ungranted_peer_gpu_region"]
        ),
        "R5_detached_or_unattributed_peer_completer_refused_under_p2p_route": bool(
            refusals["R5_detached_or_unattributed_peer_completer"]
        ),
        "R6_device_to_device_direction_rejected_on_host_store_or_host_pinned_path": bool(
            refusals["R6_device_to_device_bad_op_or_path"]
        ),
        "R7_device_to_device_direction_rejected_when_unattributed_or_naming_host_endpoint": bool(
            refusals["R7_device_to_device_unattributed_or_host"]
        ),
        "R8_malformed_or_disabled_peer_route_in_effective_hardware_json_rejected_in_cpp_and_python": all(
            r8_checks
        ),
    }

    scored = {
        "schema": "simllm-study-scored-v1",
        "study_id": "rnic_gpu_peer_fabric_v1",
        "task_ids": ["BACK-51"],
        "calibration_claim": False,
        "initial_freeze_commit": INITIAL_FREEZE_COMMIT,
        "freeze_commit": FREEZE_COMMIT,
        "expectations_json_sha256": json_sha,
        "expectations_md_sha256": md_sha,
        "probe_binary_sha256": probe_binary_sha256,
        "session_record_binary_sha256": session_record_binary_sha256,
        "probe_output_sha256": _sha256_file(probe_json_path),
        "ctest_summary": ctest_summary,
        "fatal_guards": fatal_guards,
        "exact_oracles": exact_oracle_results,
        "exact_oracle_summary": {
            "passed": sum(
                1 for item in exact_oracle_results.values() if item["passed"]
            ),
            "total": len(exact_oracle_results),
        },
        "behavioral_instances": behavioral_results,
        "behavioral_summary": {
            "passed": sum(
                1 for item in behavioral_results.values() if item["passed"]
            ),
            "total": len(behavioral_results),
        },
        "refusal_controls": refusal_results,
        "refusal_summary": {
            "passed": sum(1 for ok in refusal_results.values() if ok),
            "total": len(refusal_results),
        },
    }
    scored_path = out_resolved / "scored.json"
    scored_path.write_text(
        json.dumps(scored, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    scored["scored_json_sha256"] = _sha256_file(scored_path)
    return scored


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="External output directory (defaults to SIMLLM_DATA_ROOT/rnic_gpu_peer_fabric_v1)",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="Optional external CMake build directory",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    output_root = args.output_root
    if output_root is None:
        data_root = os.environ.get("SIMLLM_DATA_ROOT", "").strip()
        if not data_root:
            raise SystemExit(
                "Pass --output-root outside the checkout or set SIMLLM_DATA_ROOT"
            )
        output_root = Path(data_root) / "rnic_gpu_peer_fabric_v1"
    scored = run_study(output_root, build_dir=args.build_dir)
    print(
        json.dumps(
            {
                "study_id": scored["study_id"],
                "exact_oracle_summary": scored["exact_oracle_summary"],
                "behavioral_summary": scored["behavioral_summary"],
                "refusal_summary": scored["refusal_summary"],
                "scored_json_sha256": scored["scored_json_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    if (
        scored["exact_oracle_summary"]["passed"]
        != scored["exact_oracle_summary"]["total"]
        or scored["behavioral_summary"]["passed"]
        != scored["behavioral_summary"]["total"]
        or scored["refusal_summary"]["passed"]
        != scored["refusal_summary"]["total"]
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
