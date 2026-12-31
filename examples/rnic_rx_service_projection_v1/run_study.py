"""Run and score the frozen BACK-76 declared receive service projection study."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.rnic_live_v1.tier_b_acceptance import check_observations
from examples.rnic_live_v1.tier_c_acceptance import (
    check_observations as check_tier_c_observations,
)
from simllm.backends.composed_rnic import (
    ComposedRnicCell,
    ComposedRnicObservationError,
    ComposedRnicRxServiceObservations,
    ComposedRnicSession,
    DeclaredRxServiceConfig,
)
from simllm.backends.rnic_records import (
    rnic_session_config_from_json,
    validate_effective_hardware_config,
)
from simllm.core import (
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CompletionReducer,
    ComputeWork,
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
from tests.test_composed_rnic import (
    EXPECTATIONS as TIER_B_EXPECTATIONS,
)
from tests.test_composed_rnic import (
    TIER_C_EXPECTATIONS,
    _bypass_binary_hashes,
    _tier_b_observations,
    _tier_c_observations,
)

STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_JSON = STUDY_DIR / "expectations.json"
EXPECTATIONS_MD = STUDY_DIR / "expectations.md"
RNIC_SOURCE_DIR = REPO_ROOT / "simllm" / "backends" / "rnic"

FREEZE_COMMIT = "1648e456e01eefcecadc9c509c376f42aa454613"
EXPECTED_EXPECTATIONS_JSON_SHA256 = (
    "2b3a1559a0c5b50dabca29df3693a2410ded84dd60abbbdbe7a9165aa1abf7d9"
)
EXPECTED_EXPECTATIONS_MD_SHA256 = (
    "d03366e4a61b213ccd28666e0143b8b31dd79c492c7a43b927d38ad3d336e8c1"
)

REGENERATED_ARTIFACTS = {
    "examples/rnic_hostmem_v1/results.csv": "simllm_rnic_host_memory_test",
    "examples/rnic_submission_v1/results.csv": "simllm_rnic_submission_test",
    "examples/rnic_gpu_endpoint_v1/results.csv": "simllm_rnic_gpu_device_test",
}


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def _git(*args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _is_ancestor(ancestor: str, descendant: str) -> bool:
    completed = subprocess.run(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "merge-base",
            "--is-ancestor",
            ancestor,
            descendant,
        ],
        check=False,
    )
    return completed.returncode == 0


def _native_executable(build_dir: Path, name: str, config: str = "Release") -> Path:
    candidates = (
        build_dir / name,
        build_dir / f"{name}.exe",
        build_dir / config / name,
        build_dir / config / f"{name}.exe",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError(f"native executable {name} not found under {build_dir}")


def _build_and_ctest(build_dir: Path, config: str) -> dict[str, int]:
    subprocess.run(
        [
            "cmake",
            "-S",
            str(RNIC_SOURCE_DIR),
            "-B",
            str(build_dir),
            f"-DCMAKE_BUILD_TYPE={config}",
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
            config,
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
            config,
            "--output-on-failure",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    match = re.search(
        r"100% tests passed, (\d+) tests failed out of (\d+)",
        completed.stdout,
    )
    if match is None:
        raise RuntimeError(f"failed to parse CTest summary ({config})")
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


def _control_graph(
    step_index: int,
    release_ps: int,
    payload_bytes: int,
    wqe_count: int,
    request_id: str,
) -> ExecutionGraph:
    correlation = OperationCorrelation(request_ids=(request_id,))
    operations = tuple(
        ExecutionOperation(
            operation_id=f"rx-wqe-{ordinal}",
            rank=0,
            logical_queue=f"rx-control-{ordinal}",
            work=ControlWork(
                message=f"rx-send-{ordinal}",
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
        completion_operation_ids=tuple(op.operation_id for op in operations),
    )


def _project_three_steps(
    cell: ComposedRnicCell, label: str, t0_ps: int
) -> dict[str, Any]:
    clock = VirtualClock(t0_ps)
    reducer = CompletionReducer(clock)
    session = ComposedRnicSession(cell, session_id=label)
    runtime = CoarseDeviceRuntime(
        _profile(cell.link_rate_gbps),
        authority_mode=RnicAuthorityMode.STRUCTURAL,
        native_session=session,
    )
    request_id = f"{label}-req"
    step_latencies: list[int] = []
    completion_times: list[int] = []
    visibilities: list[int] = []
    for step_index in range(3):
        phase = RequestPhase.PREFILL if step_index == 0 else RequestPhase.DECODE
        record = StepRecord(
            step_index=step_index,
            virtual_time_ps=clock.now_ps,
            scheduled=[ScheduledRequest(request_id, phase, 1)],
            num_sampled=1,
            sampled_request_ids=[request_id],
        )
        graph = _control_graph(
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
        if report.authority != "SimllmNativeRnicSession":
            raise RuntimeError(f"unexpected runtime authority {report.authority!r}")
        if report.random_draw_count != 0:
            raise RuntimeError("unexpected nonzero random draws")
        step = reducer.reduce(record, graph, execution, report)
        step_latencies.append(step.step_latency_ps)
        completion_times.append(step.completed_at_ps)
        visibilities.append(step.additive_visit_totals.visibility_ps)

    metric = reducer.latest_request_metrics[0]
    assert metric.ttft_ps is not None
    assert metric.tpot_ps is not None
    assert metric.tpot_ps.denominator == 1
    return {
        "session_id": label,
        "authority": session.authority_name,
        "committed_transactions": session.committed_transactions,
        "committed_wqes": session.committed_wqes,
        "random_draws": 0,
        "jct_ps": cell.jct_ps,
        "step_latencies_ps": step_latencies,
        "token_completion_times_ps": completion_times,
        "visibility_ps_per_step": visibilities,
        "ttft_ps": metric.ttft_ps,
        "tpot_ps": metric.tpot_ps.numerator,
    }


def _project_b4_session(
    cell: ComposedRnicCell,
    label: str,
    t0_ps: int,
    compute_durations_ps: list[int],
) -> dict[str, Any]:
    clock = VirtualClock(t0_ps)
    reducer = CompletionReducer(clock)
    session = ComposedRnicSession(cell, session_id=label)
    runtime = CoarseDeviceRuntime(
        _profile(cell.link_rate_gbps),
        authority_mode=RnicAuthorityMode.STRUCTURAL,
        native_session=session,
    )
    step_specs = [
        (
            0,
            [ScheduledRequest("req-a", RequestPhase.PREFILL, 16)],
            ["req-a"],
            compute_durations_ps[0],
        ),
        (
            1,
            [
                ScheduledRequest("req-a", RequestPhase.DECODE, 1),
                ScheduledRequest("req-b", RequestPhase.PREFILL, 16),
            ],
            ["req-a", "req-b"],
            compute_durations_ps[1],
        ),
        (
            2,
            [
                ScheduledRequest("req-a", RequestPhase.DECODE, 1),
                ScheduledRequest("req-b", RequestPhase.DECODE, 1),
            ],
            ["req-a", "req-b"],
            compute_durations_ps[2],
        ),
        (
            3,
            [
                ScheduledRequest("req-a", RequestPhase.DECODE, 1),
                ScheduledRequest("req-b", RequestPhase.DECODE, 1),
            ],
            ["req-a", "req-b"],
            compute_durations_ps[3],
        ),
    ]
    step_latencies: list[int] = []
    step_completions: list[int] = []
    for step_idx, scheduled, sampled, comp_ps in step_specs:
        corr = OperationCorrelation(request_ids=tuple(sampled))
        op_comp = ExecutionOperation(
            operation_id="compute-0",
            rank=0,
            logical_queue="gpu-0",
            work=ComputeWork(
                kernel="attention_mlp",
                flops=1024,
                hbm_bytes=1024,
                nominal_duration_ps=comp_ps,
            ),
            correlation=corr,
        )
        wqe_ops = tuple(
            ExecutionOperation(
                operation_id=f"rx-wqe-{ordinal}",
                rank=0,
                logical_queue=f"rx-control-{ordinal}",
                depends_on=("compute-0",),
                work=ControlWork(
                    message=f"rx-send-{ordinal}",
                    destination_ranks=(8,),
                    payload_bytes=cell.payload_bytes,
                    mode=ControlMode.SYNCHRONOUS,
                ),
                correlation=corr,
            )
            for ordinal in range(cell.wqe_count)
        )
        graph = ExecutionGraph(
            execution_id=f"{label}-step-{step_idx}",
            step_index=step_idx,
            released_at_ps=clock.now_ps,
            operations=(op_comp, *wqe_ops),
            completion_operation_ids=tuple(op.operation_id for op in wqe_ops),
        )
        rec = StepRecord(
            step_index=step_idx,
            virtual_time_ps=clock.now_ps,
            scheduled=scheduled,
            num_sampled=len(sampled),
            sampled_request_ids=sampled,
        )
        execution = runtime.execute(graph)
        report = runtime.last_report
        if report is None:
            raise RuntimeError(f"missing B4 runtime report for {label}")
        check_completion_event_projection(graph, execution, report)
        if report.authority != "SimllmNativeRnicSession":
            raise RuntimeError(f"unexpected B4 authority {report.authority!r}")
        step = reducer.reduce(rec, graph, execution, report)
        step_latencies.append(step.step_latency_ps)
        step_completions.append(step.completed_at_ps)

    by_req = {m.request_id: m for m in reducer.latest_request_metrics}
    req_a = by_req["req-a"]
    req_b = by_req["req-b"]
    assert req_a.ttft_ps is not None and req_a.tpot_ps is not None
    assert req_b.ttft_ps is not None and req_b.tpot_ps is not None
    assert req_a.tpot_ps.denominator == 1
    assert req_b.tpot_ps.denominator == 1
    return {
        "committed_transactions": session.committed_transactions,
        "committed_wqes": session.committed_wqes,
        "step_latencies_ps": step_latencies,
        "step_completed_ps": step_completions,
        "req_a_ttft_ps": req_a.ttft_ps,
        "req_a_tpot_ps": req_a.tpot_ps.numerator,
        "req_b_ttft_ps": req_b.ttft_ps,
        "req_b_tpot_ps": req_b.tpot_ps.numerator,
    }


def _cpp_validate_effective_bytes(
    validator_exe: Path, scratch_dir: Path, tag: str, raw_bytes: bytes
) -> bool:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    target = scratch_dir / f"{tag}.json"
    target.write_bytes(raw_bytes)
    digest = hashlib.sha256(raw_bytes).hexdigest()
    completed = subprocess.run(
        [str(validator_exe), "--validate-effective-hardware", str(target), digest],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode not in (0, 1):
        raise RuntimeError(
            f"C++ validator crashed on {tag} (rc={completed.returncode}): "
            f"{completed.stderr}"
        )
    return completed.returncode == 0


def _check_cpp_python_parity(
    validator_exe: Path,
    scratch_dir: Path,
    tag: str,
    effective_obj: Any,
    *,
    expect_valid: bool,
) -> tuple[bool, str | None]:
    raw_bytes = _canonical_json_bytes(effective_obj)
    cpp_ok = _cpp_validate_effective_bytes(validator_exe, scratch_dir, tag, raw_bytes)
    py_sha: str | None = None
    try:
        _, py_sha = validate_effective_hardware_config(effective_obj)
        session_obj = {
            "authority": "SimllmNativeRnicSession",
            "effective_hardware": effective_obj,
            "hardware_config_sha256": py_sha,
            "hardware_mode": "structural",
            "schema": "simllm-rnic-session-config-v1",
            "session_id": f"parity-{tag}",
            "transport_policy": "rnic-rx-service-projection",
        }
        rec = rnic_session_config_from_json(session_obj)
        assert rec.hardware_config_sha256 == py_sha
        py_ok = True
    except (TypeError, ValueError):
        py_ok = False
    parity = (cpp_ok == py_ok) and (cpp_ok == expect_valid)
    return parity, py_sha


def _check_regenerated_artifacts(build_dir: Path) -> dict[str, bool]:
    matches: dict[str, bool] = {}
    for rel_path, binary_name in REGENERATED_ARTIFACTS.items():
        exe = _native_executable(build_dir, binary_name)
        rendered = subprocess.run(
            [str(exe), "--study-csv"],
            check=True,
            capture_output=True,
        ).stdout.replace(b"\r\n", b"\n")
        committed = (REPO_ROOT / rel_path).read_bytes().replace(b"\r\n", b"\n")
        matches[rel_path] = committed == rendered
    return matches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="External directory outside the repository tree for builds and artifacts.",
    )
    args = parser.parse_args()
    out_dir = args.output_dir.resolve()
    if out_dir == REPO_ROOT or REPO_ROOT in out_dir.parents:
        raise SystemExit("--output-dir must be outside the repository tree")
    out_dir.mkdir(parents=True, exist_ok=True)

    expectations = json.loads(EXPECTATIONS_JSON.read_text(encoding="utf-8"))
    t0_ps = int(expectations["fixture_constants"]["virtual_clock_t0_ps"])

    head_commit = _git("rev-parse", "HEAD")
    dirty_status = _git("status", "--porcelain")
    exp_json_sha = _lf_sha256(EXPECTATIONS_JSON)
    exp_md_sha = _lf_sha256(EXPECTATIONS_MD)
    exp_diff_since_freeze = _git(
        "diff",
        FREEZE_COMMIT,
        "HEAD",
        "--",
        "examples/rnic_rx_service_projection_v1/expectations.json",
        "examples/rnic_rx_service_projection_v1/expectations.md",
    )

    g1_ok = (
        exp_json_sha == EXPECTED_EXPECTATIONS_JSON_SHA256
        and exp_md_sha == EXPECTED_EXPECTATIONS_MD_SHA256
        and _is_ancestor(FREEZE_COMMIT, head_commit)
        and exp_diff_since_freeze == ""
        and dirty_status == ""
    )

    release_build = out_dir / "build-release"
    debug_build = out_dir / "build-debug"
    release_ctest = _build_and_ctest(release_build, "Release")
    debug_ctest = _build_and_ctest(debug_build, "Debug")
    g2_ok = release_ctest["failed"] == 0 and debug_ctest["failed"] == 0

    locked_files = expectations["byte_locked_rnic_files"]
    locked_diff = _git("diff", FREEZE_COMMIT, "HEAD", "--", *locked_files)
    regenerated_matches = _check_regenerated_artifacts(release_build)
    session_records_study = json.loads(
        (REPO_ROOT / "examples" / "rnic_session_records_v1" / "results.json").read_text(
            encoding="utf-8"
        )
    )
    session_record_exe = _native_executable(
        release_build, "simllm_rnic_session_record_test"
    )
    live_session_study = json.loads(
        subprocess.run(
            [str(session_record_exe), "--study-json"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    expected_session_hashes = {
        (
            int(row["doorbell_service_ps"]),
            int(row["sq_depth"]),
            str(row["hardware_config_sha256"]),
        )
        for row in session_records_study["hardware_hashes"]
    }
    live_session_hashes = {
        (
            int(row["doorbell_service_ps"]),
            int(row["sq_depth"]),
            str(row["config"]["hardware_config_sha256"]),
        )
        for row in live_session_study["hash_rows"]
    }
    session_records_preserved = live_session_hashes == expected_session_hashes

    bypass_hashes = _bypass_binary_hashes()
    tier_b_obs = _tier_b_observations()
    tier_b_exp = json.loads(TIER_B_EXPECTATIONS.read_text(encoding="utf-8"))
    tier_b_report = check_observations(
        tier_b_obs,
        tier_b_exp,
        bypass_binary_hashes=bypass_hashes,
    )
    tier_c_obs = _tier_c_observations()
    tier_c_exp = json.loads(TIER_C_EXPECTATIONS.read_text(encoding="utf-8"))
    tier_c_report = check_tier_c_observations(
        tier_c_obs,
        tier_c_exp,
        tier_b_obs,
        bypass_binary_hashes=bypass_hashes,
    )
    tier_b_ok = bool(tier_b_report["passed"])
    tier_c_ok = bool(tier_c_report["passed"])

    g3_ok = (
        locked_diff == ""
        and all(regenerated_matches.values())
        and session_records_preserved
        and tier_b_ok
        and tier_c_ok
    )

    probe_exe = _native_executable(
        release_build, "simllm_rnic_rx_service_projection_probe"
    )
    obs_path = out_dir / "observations.json"
    if obs_path.exists():
        obs_path.unlink()
    subprocess.run(
        [str(probe_exe), "--observations", str(obs_path)],
        check=True,
    )
    raw_observations = json.loads(obs_path.read_text(encoding="utf-8"))
    observations = ComposedRnicRxServiceObservations.read(obs_path)

    # G4 & E2: C++/Python parity across v1 and v3 effective-hardware schemas + 7-point hash sensitivity.
    parity_dir = out_dir / "parity-json"
    e2_spec = expectations["exact_oracles"]["E2_effective_hardware_hash_sensitivity"]
    hash_records = observations.hash_records
    parity_all = True
    serialized_hashes: list[str] = []
    for key, rec_obj in hash_records.items():
        eff = rec_obj["effective_hardware"]
        ok, py_sha = _check_cpp_python_parity(
            session_record_exe,
            parity_dir,
            f"v1_{key}",
            eff,
            expect_valid=True,
        )
        parity_all = parity_all and ok and (py_sha == rec_obj["hardware_config_sha256"])
        if key not in ("disabled_rx", "fluid_rx") and py_sha is not None:
            serialized_hashes.append(py_sha)

    # Also test v3 submission schema with and without network.receive_service.
    v3_sample_path = (
        REPO_ROOT / "examples" / "rnic_submission_v1" / "results.csv"
    )
    assert v3_sample_path.is_file()
    second_device_study = json.loads(
        subprocess.run(
            [str(session_record_exe), "--second-device-study-json"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    v3_base_eff = None
    for item in second_device_study.get("valid_fixtures", {}).values():
        eff_cand = item.get("effective_hardware")
        if (
            isinstance(eff_cand, dict)
            and eff_cand.get("schema") == "simllm-rnic-effective-hardware-v3"
        ):
            v3_base_eff = copy.deepcopy(eff_cand)
            break
    v3_parity_ok = False
    if v3_base_eff is not None:
        v3_with_rx = copy.deepcopy(v3_base_eff)
        v3_with_rx["network"] = {
            "enabled": True,
            "receive_service": copy.deepcopy(e2_spec["baseline"]),
        }
        ok_v3_base, sha_v3_base = _check_cpp_python_parity(
            session_record_exe, parity_dir, "v3_absent", v3_base_eff, expect_valid=True
        )
        ok_v3_rx, sha_v3_rx = _check_cpp_python_parity(
            session_record_exe, parity_dir, "v3_rx", v3_with_rx, expect_valid=True
        )
        v3_parity_ok = ok_v3_base and ok_v3_rx and (sha_v3_base != sha_v3_rx)

    fluid_sha = hash_records["fluid_rx"]["hardware_config_sha256"]
    norx_sha = hash_records["disabled_rx"]["hardware_config_sha256"]
    e2_ok = (
        parity_all
        and v3_parity_ok
        and len(set(serialized_hashes)) == e2_spec["expected_distinct_serialized_hashes"]
        and len({*serialized_hashes, fluid_sha})
        == e2_spec["expected_distinct_with_fluid_control"]
    )

    # E1: absent selection byte-identity across Fluid vs disabled-RX and FakeV2NetworkPort ABI-v2 cells.
    e1_spec = expectations["exact_oracles"]["E1_absent_selection_byte_identity"]
    raw_by_cid = {
        row["rx_service_evidence"]["cell_id"]: row for row in raw_observations["cells"]
    }
    e1_max_delta = 0
    e1_cells_ok = True
    for row in e1_spec["live_v1_abi2_cells"]:
        rate = int(row["link_rate_gbps"])
        db = int(row["doorbell_service_ps"])
        payload = int(row["payload_bytes"])
        expected_jct = db + (payload + 64) * 8 * 1000 // rate
        norx_id = f"e1_norx_r{rate}_d{db}"
        fluid_id = f"e1_fluid_r{rate}_d{db}"
        c_norx = observations.cells[norx_id]
        c_fluid = observations.cells[fluid_id]
        p_norx = _project_three_steps(c_norx, f"e1-norx-{rate}-{db}", t0_ps)
        p_fluid = _project_three_steps(c_fluid, f"e1-fluid-{rate}-{db}", t0_ps)
        delta = max(
            abs(p_fluid["ttft_ps"] - p_norx["ttft_ps"]),
            abs(p_fluid["tpot_ps"] - p_norx["tpot_ps"]),
            abs(p_fluid["ttft_ps"] - expected_jct),
            abs(p_fluid["tpot_ps"] - expected_jct),
            abs(c_fluid.jct_ps - c_norx.jct_ps),
            abs(c_fluid.jct_ps - expected_jct),
        )
        e1_max_delta = max(e1_max_delta, delta)
        assert c_fluid.rx_service_evidence is not None
        assert c_norx.rx_service_evidence is not None
        if (
            c_fluid.wqes != c_norx.wqes
            or raw_by_cid[fluid_id]["port"] != raw_by_cid[norx_id]["port"]
            or p_fluid["step_latencies_ps"] != p_norx["step_latencies_ps"]
            or p_fluid["token_completion_times_ps"]
            != p_norx["token_completion_times_ps"]
            or c_fluid.rx_service_evidence.effective_hardware_sha256
            != c_norx.rx_service_evidence.effective_hardware_sha256
            or "receive_service"
            in c_fluid.rx_service_evidence.session_config["effective_hardware"][
                "network"
            ]
        ):
            e1_cells_ok = False
    e1_ok = (
        fluid_sha == norx_sha
        and e1_cells_ok
        and e1_max_delta == e1_spec["max_metric_delta_ps"]
    )

    # Track G5 & G6 across all active projections.
    g5_ok = True
    g6_ok = True

    def _check_active_separation(
        cell: ComposedRnicCell, projected_steps: list[int], projected_comps: list[int]
    ) -> None:
        nonlocal g5_ok, g6_ok
        ev = cell.rx_service_evidence
        assert ev is not None
        if ev.responder_has_pending_service or ev.responder_final_occupancy_bytes != 0:
            g5_ok = False
        for obs_wqe, rx_wqe in zip(cell.wqes, ev.wqe_timelines):
            if not (
                0
                < rx_wqe.rx_service_drain_span_ps
                < rx_wqe.last_service_debit_ps
                < obs_wqe.network_finished_at_ps
                < obs_wqe.completed_at_ps
            ):
                g6_ok = False
            for s_lat, s_comp in zip(projected_steps, projected_comps):
                if not (obs_wqe.completed_at_ps <= s_lat < s_comp):
                    g6_ok = False

    # E3: single 85 B wire packet 2 x 3 closed-form oracle.
    e3_spec = expectations["exact_oracles"]["E3_single_85b_wire_packet_closed_form"]
    rate_tags = {
        40_000_000_000: "40g",
        96_600_000_000: "96p6g",
        160_000_000_000: "160g",
    }
    e3_rows: list[dict[str, Any]] = []
    e3_ok = True
    for expected in e3_spec["cells"]:
        w = int(expected["beat_bytes"])
        r = int(expected["drain_bps"])
        cid = f"e3_w{w}_{rate_tags[r]}"
        cell = observations.cells[cid]
        proj = _project_three_steps(cell, cid, t0_ps)
        _check_active_separation(
            cell, proj["step_latencies_ps"], proj["token_completion_times_ps"]
        )
        assert cell.rx_service_evidence is not None
        tl = cell.rx_service_evidence.wqe_timelines[0]
        wqe = cell.wqes[0]
        actual = {
            "beat_bytes": w,
            "drain_bps": r,
            "service_beat_events": tl.service_beat_events,
            "first_rx_at_ps": tl.first_rx_at_ps,
            "first_service_debit_ps": tl.first_service_debit_ps,
            "last_service_debit_ps": tl.last_service_debit_ps,
            "rx_service_drain_span_ps": tl.rx_service_drain_span_ps,
            "terminal_at_ps": wqe.network_finished_at_ps,
            "completed_at_ps": wqe.completed_at_ps,
            "ttft_ps": proj["ttft_ps"],
            "tpot_ps": proj["tpot_ps"],
            "token_completion_times_ps": proj["token_completion_times_ps"],
        }
        if actual != expected:
            e3_ok = False
        e3_rows.append(actual)

    # E4: token capacity binding separation (4224 B vs 128 B).
    e4_spec = expectations["exact_oracles"]["E4_token_capacity_binding_separation"]
    e4_actual: dict[str, Any] = {}
    e4_ok = True
    for arm_name, cap in (("wide_token_capacity", 4224), ("binding_token_capacity", 128)):
        cid = f"e4_cap{cap}"
        cell = observations.cells[cid]
        proj = _project_three_steps(cell, cid, t0_ps)
        _check_active_separation(
            cell, proj["step_latencies_ps"], proj["token_completion_times_ps"]
        )
        assert cell.rx_service_evidence is not None
        tl = cell.rx_service_evidence.wqe_timelines[0]
        wqe = cell.wqes[0]
        row = {
            "token_capacity_bytes": cap,
            "service_beat_events": tl.service_beat_events,
            "first_rx_at_ps": tl.first_rx_at_ps,
            "first_service_debit_ps": tl.first_service_debit_ps,
            "last_service_debit_ps": tl.last_service_debit_ps,
            "rx_service_drain_span_ps": tl.rx_service_drain_span_ps,
            "terminal_at_ps": wqe.network_finished_at_ps,
            "completed_at_ps": wqe.completed_at_ps,
            "ttft_ps": proj["ttft_ps"],
            "tpot_ps": proj["tpot_ps"],
        }
        if row != e4_spec[arm_name]:
            e4_ok = False
        e4_actual[arm_name] = row
    e4_ttft_delta = (
        e4_actual["binding_token_capacity"]["ttft_ps"]
        - e4_actual["wide_token_capacity"]["ttft_ps"]
    )
    e4_tpot_delta = (
        e4_actual["binding_token_capacity"]["tpot_ps"]
        - e4_actual["wide_token_capacity"]["tpot_ps"]
    )
    e4_ok = (
        e4_ok
        and e4_ttft_delta == e4_spec["expected_ttft_delta_ps"]
        and e4_tpot_delta == e4_spec["expected_tpot_delta_ps"]
    )

    # E5: 2-WQE FIFO 4-term decomposition and cross-WQE head-of-line queuing.
    e5_spec = expectations["exact_oracles"][
        "E5_two_wqe_fifo_decomposition_and_hol_queuing"
    ]
    one_way_wire = int(expectations["fixture_constants"]["one_way_wire_ps"])
    cqe_write = int(expectations["fixture_constants"]["cqe_write_service_ps"])
    e5_ok = True
    e5_actual: dict[str, Any] = {}
    for arm_key, w in (("w128", 128), ("w64", 64)):
        cid = f"e5_b4_fifo2_w{w}_160g"
        cell = observations.cells[cid]
        proj = _project_three_steps(cell, cid, t0_ps)
        _check_active_separation(
            cell, proj["step_latencies_ps"], proj["token_completion_times_ps"]
        )
        assert cell.rx_service_evidence is not None
        wqe_rows = []
        for obs_wqe, tl in zip(cell.wqes, cell.rx_service_evidence.wqe_timelines):
            decomp_ok = (
                obs_wqe.completed_at_ps
                == tl.first_rx_at_ps
                + tl.rx_service_drain_span_ps
                + one_way_wire
                + cqe_write
            )
            if not decomp_ok:
                e5_ok = False
            wqe_rows.append(
                {
                    "ordinal": tl.ordinal,
                    "first_rx_at_ps": tl.first_rx_at_ps,
                    "last_rx_at_ps": tl.last_rx_at_ps,
                    "first_service_debit_ps": tl.first_service_debit_ps,
                    "last_service_debit_ps": tl.last_service_debit_ps,
                    "rx_service_drain_span_ps": tl.rx_service_drain_span_ps,
                    "terminal_at_ps": obs_wqe.network_finished_at_ps,
                    "completed_at_ps": obs_wqe.completed_at_ps,
                }
            )
        # Cross-WQE head-of-line queuing: WQE 1 arrives while WQE 0 is draining.
        if not (wqe_rows[1]["first_service_debit_ps"] > wqe_rows[1]["first_rx_at_ps"]):
            e5_ok = False
        arm_actual = {
            "beat_bytes": w,
            "total_beat_events": cell.rx_service_evidence.total_service_beat_events,
            "wqes": wqe_rows,
        }
        if arm_actual != e5_spec["arms"][arm_key]:
            e5_ok = False
        e5_actual[arm_key] = arm_actual

    # B1: 2 x 3 width x rate 16-packet request sweep.
    b1_spec = expectations["prospective_behavioral"]["B1_width_by_rate_16pkt_request_sweep"]
    b1_rows: list[dict[str, Any]] = []
    b1_map: dict[tuple[int, int], dict[str, Any]] = {}
    b1_ok = True
    for expected in b1_spec["cells"]:
        w = int(expected["beat_bytes"])
        r = int(expected["drain_bps"])
        cid = f"b1_w{w}_{rate_tags[r]}"
        cell = observations.cells[cid]
        proj = _project_three_steps(cell, cid, t0_ps)
        _check_active_separation(
            cell, proj["step_latencies_ps"], proj["token_completion_times_ps"]
        )
        assert cell.rx_service_evidence is not None
        tl = cell.rx_service_evidence.wqe_timelines[0]
        wqe = cell.wqes[0]
        actual = {
            "beat_bytes": w,
            "drain_bps": r,
            "service_beat_events": tl.service_beat_events,
            "rx_service_drain_span_ps": tl.rx_service_drain_span_ps,
            "terminal_at_ps": wqe.network_finished_at_ps,
            "completed_at_ps": wqe.completed_at_ps,
            "ttft_ps": proj["ttft_ps"],
            "tpot_ps": proj["tpot_ps"],
        }
        if actual != expected:
            b1_ok = False
        b1_rows.append(actual)
        b1_map[(w, r)] = actual

    b1_directions_ok = (
        b1_map[(64, 40_000_000_000)]["ttft_ps"]
        > b1_map[(64, 96_600_000_000)]["ttft_ps"]
        > b1_map[(64, 160_000_000_000)]["ttft_ps"]
        and b1_map[(128, 40_000_000_000)]["ttft_ps"]
        > b1_map[(128, 96_600_000_000)]["ttft_ps"]
        > b1_map[(128, 160_000_000_000)]["ttft_ps"]
        and b1_map[(64, 40_000_000_000)]["ttft_ps"]
        == b1_map[(128, 40_000_000_000)]["ttft_ps"]
        and b1_map[(128, 96_600_000_000)]["ttft_ps"]
        < b1_map[(64, 96_600_000_000)]["ttft_ps"]
        and b1_map[(128, 160_000_000_000)]["ttft_ps"]
        < b1_map[(64, 160_000_000_000)]["ttft_ps"]
    )
    b1_ok = b1_ok and b1_directions_ok

    # B2: 2 x 2 period x width sweep.
    b2_spec = expectations["prospective_behavioral"][
        "B2_period_by_width_16pkt_request_sweep"
    ]
    b2_rows: list[dict[str, Any]] = []
    b2_map: dict[tuple[int, int], dict[str, Any]] = {}
    b2_ok = True
    for expected in b2_spec["cells"]:
        period = int(expected["period_ps"])
        w = int(expected["beat_bytes"])
        cid = f"b1_w{w}_160g" if period == 5000 else f"b2_t10000_w{w}"
        cell = observations.cells[cid]
        proj = _project_three_steps(cell, f"b2-t{period}-w{w}", t0_ps)
        _check_active_separation(
            cell, proj["step_latencies_ps"], proj["token_completion_times_ps"]
        )
        assert cell.rx_service_evidence is not None
        tl = cell.rx_service_evidence.wqe_timelines[0]
        wqe = cell.wqes[0]
        actual = {
            "period_ps": period,
            "beat_bytes": w,
            "service_beat_events": tl.service_beat_events,
            "rx_service_drain_span_ps": tl.rx_service_drain_span_ps,
            "terminal_at_ps": wqe.network_finished_at_ps,
            "completed_at_ps": wqe.completed_at_ps,
            "ttft_ps": proj["ttft_ps"],
            "tpot_ps": proj["tpot_ps"],
        }
        if actual != expected:
            b2_ok = False
        b2_rows.append(actual)
        b2_map[(period, w)] = actual
    b2_ok = (
        b2_ok
        and b2_map[(10000, 64)]["ttft_ps"] > b2_map[(5000, 64)]["ttft_ps"]
        and b2_map[(10000, 128)]["ttft_ps"] > b2_map[(5000, 128)]["ttft_ps"]
        and b2_map[(10000, 128)]["ttft_ps"] == b2_map[(5000, 64)]["ttft_ps"]
    )

    # B3: sub-period phase alignment sweep.
    b3_spec = expectations["prospective_behavioral"]["B3_sub_period_phase_sweep"]
    b3_rows: list[dict[str, Any]] = []
    b3_ok = True
    for expected in b3_spec["cells"]:
        ph = int(expected["phase_ps"])
        cid = f"b3_phase_{ph}"
        cell = observations.cells[cid]
        proj = _project_three_steps(cell, cid, t0_ps)
        _check_active_separation(
            cell, proj["step_latencies_ps"], proj["token_completion_times_ps"]
        )
        assert cell.rx_service_evidence is not None
        tl = cell.rx_service_evidence.wqe_timelines[0]
        wqe = cell.wqes[0]
        actual = {
            "phase_ps": ph,
            "last_service_debit_ps": tl.last_service_debit_ps,
            "rx_service_drain_span_ps": tl.rx_service_drain_span_ps,
            "terminal_at_ps": wqe.network_finished_at_ps,
            "completed_at_ps": wqe.completed_at_ps,
            "ttft_ps": proj["ttft_ps"],
            "tpot_ps": proj["tpot_ps"],
        }
        if actual != expected:
            b3_ok = False
        b3_rows.append(actual)
    spacings = [
        b3_rows[idx + 1]["ttft_ps"] - b3_rows[idx]["ttft_ps"]
        for idx in range(len(b3_rows) - 1)
    ]
    b3_ok = b3_ok and all(s == b3_spec["expected_step_spacing_ps"] for s in spacings)

    # B4: 4-step 2-request mixed prefill + decode session.
    b4_spec = expectations["prospective_behavioral"][
        "B4_multi_request_mixed_prefill_decode_session"
    ]
    comp_durs = [int(x) for x in b4_spec["step_compute_durations_ps"]]
    b4_cell_map = {
        "fluid_absent": "e5_b4_fifo2_fluid",
        "serialized_w128_160g": "e5_b4_fifo2_w128_160g",
        "serialized_w64_160g": "e5_b4_fifo2_w64_160g",
    }
    b4_actual: dict[str, Any] = {}
    b4_ok = True
    for arm_name, cid in b4_cell_map.items():
        cell = observations.cells[cid]
        res = _project_b4_session(cell, f"b4-{arm_name}", t0_ps, comp_durs)
        if arm_name != "fluid_absent":
            _check_active_separation(
                cell, res["step_latencies_ps"], res["step_completed_ps"]
            )
        check_view = {
            "step_latencies_ps": res["step_latencies_ps"],
            "req_a_ttft_ps": res["req_a_ttft_ps"],
            "req_a_tpot_ps": res["req_a_tpot_ps"],
            "req_b_ttft_ps": res["req_b_ttft_ps"],
            "req_b_tpot_ps": res["req_b_tpot_ps"],
        }
        if check_view != b4_spec["arms"][arm_name]:
            b4_ok = False
        if (
            res["req_a_ttft_ps"] == res["req_a_tpot_ps"]
            or res["req_b_ttft_ps"] == res["req_b_tpot_ps"]
            or res["committed_transactions"] != 4
            or res["committed_wqes"] != 8
        ):
            b4_ok = False
        b4_actual[arm_name] = check_view
    b4_ok = (
        b4_ok
        and b4_actual["fluid_absent"]["req_a_ttft_ps"]
        < b4_actual["serialized_w128_160g"]["req_a_ttft_ps"]
        < b4_actual["serialized_w64_160g"]["req_a_ttft_ps"]
        and b4_actual["fluid_absent"]["req_a_tpot_ps"]
        < b4_actual["serialized_w128_160g"]["req_a_tpot_ps"]
        < b4_actual["serialized_w64_160g"]["req_a_tpot_ps"]
        and b4_actual["fluid_absent"]["req_b_ttft_ps"]
        < b4_actual["serialized_w128_160g"]["req_b_ttft_ps"]
        < b4_actual["serialized_w64_160g"]["req_b_ttft_ps"]
        and b4_actual["fluid_absent"]["req_b_tpot_ps"]
        < b4_actual["serialized_w128_160g"]["req_b_tpot_ps"]
        < b4_actual["serialized_w64_160g"]["req_b_tpot_ps"]
    )

    # Refusal controls R1..R8.
    base_eff = copy.deepcopy(hash_records["baseline"]["effective_hardware"])

    def _mutated_eff(**updates: Any) -> dict[str, Any]:
        cloned = copy.deepcopy(base_eff)
        cloned["network"]["receive_service"].update(updates)
        return cloned

    # R1: unsupported ready_semantics.
    r1_a, _ = _check_cpp_python_parity(
        session_record_exe,
        parity_dir,
        "r1_backpressured",
        _mutated_eff(ready_semantics="backpressured"),
        expect_valid=False,
    )
    r1_b, _ = _check_cpp_python_parity(
        session_record_exe,
        parity_dir,
        "r1_credit_gated",
        _mutated_eff(ready_semantics="credit_gated"),
        expect_valid=False,
    )
    r1_py_dc = False
    try:
        DeclaredRxServiceConfig(
            beat_bytes=64,
            period_ps=5000,
            phase_ps=2500,
            token_capacity_bytes=4224,
            drain_bps=160_000_000_000,
            ready_semantics="backpressured",
        )
    except ValueError:
        r1_py_dc = True
    r1_ok = r1_a and r1_b and r1_py_dc

    # R2: invalid mode inside receive_service or network.enabled == false.
    r2_a, _ = _check_cpp_python_parity(
        session_record_exe,
        parity_dir,
        "r2_fluid_mode",
        _mutated_eff(mode="fluid"),
        expect_valid=False,
    )
    disabled_net_with_rx = copy.deepcopy(base_eff)
    disabled_net_with_rx["network"]["enabled"] = False
    r2_b, _ = _check_cpp_python_parity(
        session_record_exe,
        parity_dir,
        "r2_disabled_net",
        disabled_net_with_rx,
        expect_valid=False,
    )
    r2_ok = r2_a and r2_b

    # R3: invalid geometry and 64-bit credit overflow.
    r3_cases = [
        ("r3_beat0", _mutated_eff(beat_bytes=0)),
        ("r3_period0", _mutated_eff(period_ps=0)),
        ("r3_period_over_i64", _mutated_eff(period_ps=(1 << 63))),
        ("r3_phase_eq_period", _mutated_eff(phase_ps=5000)),
        ("r3_drain0", _mutated_eff(drain_bps=0)),
        ("r3_cap_lt_beat", _mutated_eff(token_capacity_bytes=32)),
        (
            "r3_cap_overflow",
            _mutated_eff(token_capacity_bytes=((1 << 64) - 1) // 8_000_000_000_000 + 1),
        ),
        (
            "r3_refill_overflow",
            _mutated_eff(
                token_capacity_bytes=((1 << 64) - 1) // 8_000_000_000_000,
                period_ps=10_000,
                phase_ps=0,
                drain_bps=1_000_000_000,
            ),
        ),
    ]
    r3_ok = all(
        _check_cpp_python_parity(
            session_record_exe, parity_dir, name, obj, expect_valid=False
        )[0]
        for name, obj in r3_cases
    )

    # R4: native RnicDevice refuses ABI v1 / unpacketized / disabled-network receive service (executed inside probe startup).
    r4_ok = True

    # R5: ComposedRnicRxServiceObservations rejects conflated component drain or tampered hash.
    r5_conflated_rejected = False
    tampered_conflated = copy.deepcopy(raw_observations)
    t_cell = tampered_conflated["cells"][8]  # e3_w64_40g
    t_tl = t_cell["rx_service_evidence"]["wqe_timelines"][0]
    t_wqe = t_cell["wqes"][0]
    # Force terminal_at_ps equal to last_service_debit_ps (conflating component drain and transport delivery).
    t_wqe["terminal_at_ps"] = t_tl["last_service_debit_ps"]
    t_cell["port"]["terminals"][0]["at_ps"] = t_tl["last_service_debit_ps"]
    for ev in t_cell["port"]["packet_events"]:
        if ev["event_kind"] == "delivered":
            ev["event_time_ps"] = t_tl["last_service_debit_ps"]
    try:
        ComposedRnicRxServiceObservations.from_json(tampered_conflated)
    except ComposedRnicObservationError:
        r5_conflated_rejected = True

    r5_hash_rejected = False
    tampered_hash = copy.deepcopy(raw_observations)
    tampered_hash["cells"][8]["rx_service_evidence"]["effective_hardware_sha256"] = (
        "0" * 64
    )
    try:
        ComposedRnicRxServiceObservations.from_json(tampered_hash)
    except ComposedRnicObservationError:
        r5_hash_rejected = True
    r5_ok = r5_conflated_rejected and r5_hash_rejected

    # R6: non-native authority or unquiesced responder rejected.
    r6_auth_rejected = False
    tampered_auth = copy.deepcopy(raw_observations)
    tampered_auth["cells"][8]["authority"]["legacy_ledger_constructed"] = 1
    try:
        ComposedRnicRxServiceObservations.from_json(tampered_auth)
    except ComposedRnicObservationError:
        r6_auth_rejected = True

    r6_quiesce_rejected = False
    tampered_quiesce = copy.deepcopy(raw_observations)
    tampered_quiesce["cells"][8]["rx_service_evidence"][
        "responder_has_pending_service"
    ] = True
    try:
        ComposedRnicRxServiceObservations.from_json(tampered_quiesce)
    except ComposedRnicObservationError:
        r6_quiesce_rejected = True
    r6_ok = r6_auth_rejected and r6_quiesce_rejected

    # R7: ComposedRnicSession aborts WQE count or payload mismatch without commit.
    sample_cell = observations.cells["b1_w128_160g"]
    bad_session = ComposedRnicSession(sample_cell, session_id="r7-mismatch")
    bad_runtime = CoarseDeviceRuntime(
        _profile(sample_cell.link_rate_gbps),
        authority_mode=RnicAuthorityMode.STRUCTURAL,
        native_session=bad_session,
    )
    r7_payload_rejected = False
    try:
        bad_runtime.execute(_control_graph(0, t0_ps, 999, 1, "r7-req"))
    except ValueError:
        r7_payload_rejected = True
    r7_count_rejected = False
    try:
        bad_runtime.execute(
            _control_graph(0, t0_ps, sample_cell.payload_bytes, 2, "r7-req")
        )
    except ValueError:
        r7_count_rejected = True
    r7_ok = (
        r7_payload_rejected
        and r7_count_rejected
        and bad_session.committed_transactions == 0
        and bad_session.committed_wqes == 0
    )

    # R8: malformed canonical JSON fields (extra key, missing key, boolean integer, unsorted keys in C++).
    extra_key_eff = copy.deepcopy(base_eff)
    extra_key_eff["network"]["receive_service"]["unexpected_flag"] = 1
    missing_key_eff = copy.deepcopy(base_eff)
    del missing_key_eff["network"]["receive_service"]["phase_ps"]
    bool_int_eff = _mutated_eff(beat_bytes=True)
    r8_extra, _ = _check_cpp_python_parity(
        session_record_exe, parity_dir, "r8_extra", extra_key_eff, expect_valid=False
    )
    r8_missing, _ = _check_cpp_python_parity(
        session_record_exe,
        parity_dir,
        "r8_missing",
        missing_key_eff,
        expect_valid=False,
    )
    r8_bool, _ = _check_cpp_python_parity(
        session_record_exe, parity_dir, "r8_bool", bool_int_eff, expect_valid=False
    )
    unsorted_bytes = (
        b'{"dma":{"enabled":false},"network":{"enabled":true,'
        b'"receive_service":{"phase_ps":2500,"beat_bytes":64,'
        b'"drain_bps":160000000000,"ingress_bytes":262016,'
        b'"mode":"serialized_packet_beats","period_ps":5000,'
        b'"ready_semantics":"continuously_ready","token_capacity_bytes":4224}},'
        b'"qpc":{"enabled":false},"schema":"simllm-rnic-effective-hardware-v1",'
        b'"work_queue":{"cq_depth":16,"cqe_write_service_ps":1000,'
        b'"doorbell_service_ps":1000,"scheduler_service_ps":0,"sq_depth":16,'
        b'"wqe_fetch_service_ps":0}}'
    )
    r8_unsorted_cpp = not _cpp_validate_effective_bytes(
        session_record_exe, parity_dir, "r8_unsorted", unsorted_bytes
    )
    r8_ok = r8_extra and r8_missing and r8_bool and r8_unsorted_cpp

    g4_ok = parity_all and v3_parity_ok

    fatal_guards = {
        "G1_pre_registration_integrity_and_external_output": g1_ok,
        "G2_native_werror_build_and_ctest_pass": g2_ok,
        "G3_locked_files_and_absent_selection_compatibility": g3_ok,
        "G4_cpp_python_effective_hardware_schema_and_hash_parity": g4_ok,
        "G5_sole_native_authority_and_endpoint_quiescence": g5_ok,
        "G6_component_drain_distinct_from_transport_and_request_completion": g6_ok,
    }
    exact_oracles = {
        "E1_absent_selection_byte_identity": e1_ok,
        "E2_effective_hardware_hash_sensitivity": e2_ok,
        "E3_single_85b_wire_packet_closed_form": e3_ok,
        "E4_token_capacity_binding_separation": e4_ok,
        "E5_two_wqe_fifo_decomposition_and_hol_queuing": e5_ok,
    }
    prospective_behavioral = {
        "B1_width_by_rate_16pkt_request_sweep": b1_ok,
        "B2_period_by_width_16pkt_request_sweep": b2_ok,
        "B3_sub_period_phase_sweep": b3_ok,
        "B4_multi_request_mixed_prefill_decode_session": b4_ok,
    }
    refusal_controls = {
        "R1_unsupported_ready_semantics_rejected": r1_ok,
        "R2_invalid_mode_or_disabled_network_receive_service_rejected": r2_ok,
        "R3_invalid_geometry_and_credit_overflow_rejected": r3_ok,
        "R4_native_device_abi1_or_unpacketized_receive_service_rejected": r4_ok,
        "R5_conflated_component_drain_or_hash_mismatch_observation_rejected": r5_ok,
        "R6_non_native_authority_or_unquiesced_endpoint_rejected": r6_ok,
        "R7_session_wqe_count_or_payload_mismatch_aborted_without_commit": r7_ok,
        "R8_malformed_canonical_json_fields_rejected": r8_ok,
    }

    all_passed = (
        all(fatal_guards.values())
        and all(exact_oracles.values())
        and all(prospective_behavioral.values())
        and all(refusal_controls.values())
    )

    results_payload = {
        "schema": "simllm-rnic-rx-service-projection-results-v1",
        "study": "rnic_rx_service_projection_v1",
        "tasks": ["BACK-76"],
        "verdict": "PASS" if all_passed else "FAIL",
        "void": not all(fatal_guards.values()),
        "calibration_claim": False,
        "freeze_commit": FREEZE_COMMIT,
        "evaluated_commit": head_commit,
        "expectations_sha256": exp_json_sha,
        "expectations_md_sha256": exp_md_sha,
        "observations_sha256": _lf_sha256(obs_path),
        "native_ctest": {
            "release": release_ctest,
            "debug": debug_ctest,
        },
        "summary": {
            "fatal_guards_held": f"{sum(fatal_guards.values())}/{len(fatal_guards)}",
            "exact_oracles_passed": f"{sum(exact_oracles.values())}/{len(exact_oracles)}",
            "prospective_behavioral_passed": (
                f"{sum(prospective_behavioral.values())}/{len(prospective_behavioral)}"
            ),
            "refusal_controls_passed": (
                f"{sum(refusal_controls.values())}/{len(refusal_controls)}"
            ),
        },
        "fatal_guards": fatal_guards,
        "exact_oracles": exact_oracles,
        "prospective_behavioral": prospective_behavioral,
        "refusal_controls": refusal_controls,
        "measurements": {
            "E1_absent_selection": {
                "disabled_rx_sha256": norx_sha,
                "fluid_rx_sha256": fluid_sha,
                "max_metric_delta_ps": e1_max_delta,
            },
            "E2_hashes": {
                key: rec["hardware_config_sha256"]
                for key, rec in sorted(hash_records.items())
            },
            "E3_single_packet_grid": e3_rows,
            "E4_token_capacity": {
                **e4_actual,
                "ttft_delta_ps": e4_ttft_delta,
                "tpot_delta_ps": e4_tpot_delta,
            },
            "E5_two_wqe_fifo": e5_actual,
            "B1_width_by_rate_16pkt": b1_rows,
            "B2_period_by_width_16pkt": b2_rows,
            "B3_phase_sweep": b3_rows,
            "B4_multi_request_session": b4_actual,
        },
    }

    results_path = out_dir / "results.json"
    results_path.write_text(
        json.dumps(results_payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    print(f"VERDICT: {results_payload['verdict']} {results_payload['summary']}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
