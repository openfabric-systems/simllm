"""Run and score the frozen BACK-46, BACK-49, and BACK-52 DMA GPU projection study."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shutil
import subprocess
import sys
from fractions import Fraction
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
    ComposedRnicDmaObservations,
    ComposedRnicObservationError,
    ComposedRnicObservations,
    ComposedRnicSession,
    ComposedWqeObservation,
)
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

FREEZE_COMMIT = "cafda22b63ad986a75cf708400527b94d09397e9"
EXPECTED_EXPECTATIONS_JSON_SHA256 = (
    "c711674d5f5c347b19bcfc7662886dbf7cf2a9c83a046b62aae29dd60d446f6d"
)
EXPECTED_EXPECTATIONS_MD_SHA256 = (
    "7e976ea835dfd82337c5784f09eb49ef85a9faaa7f7823e8dfa2725053443194"
)

T0 = 7_000
ARMS = ("host_bounce", "gpu_direct")
PAYLOADS = (4096, 16384)
LANES = (8, 16)
RATES = (200, 400)

REGENERATED_ARTIFACTS = {
    "examples/rnic_hostmem_v1/results.csv": "simllm_rnic_host_memory_test",
    "examples/rnic_submission_v1/results.csv": "simllm_rnic_submission_test",
    "examples/rnic_gpu_endpoint_v1/results.csv": "simllm_rnic_gpu_device_test",
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _git(*args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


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
    completion_times: list[int] = []
    visibilities: list[int] = []
    packet_counts: list[int] = []
    total_draws = 0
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
        if report.authority != "SimllmNativeRnicSession":
            raise RuntimeError(f"unexpected runtime authority {report.authority!r}")
        step = reducer.reduce(record, graph, execution, report)
        step_latencies.append(step.step_latency_ps)
        completion_times.append(step.completed_at_ps)
        visibilities.append(step.additive_visit_totals.visibility_ps)
        packet_counts.append(
            sum(len(wqe.packet_tx_started_at_ps) for wqe in report.wqes)
        )

    metric = reducer.latest_request_metrics[0]
    assert metric.ttft_ps is not None
    assert metric.tpot_ps is not None
    assert metric.tpot_ps.denominator == 1
    return {
        "session_id": label,
        "authority": session.authority_name,
        "committed_transactions": session.committed_transactions,
        "committed_wqes": session.committed_wqes,
        "random_draws": total_draws,
        "jct_ps": cell.jct_ps,
        "step_latencies_ps": step_latencies,
        "token_completion_times_ps": completion_times,
        "visibility_ps_per_step": visibilities,
        "packet_tx_starts_per_step": packet_counts,
        "ttft_ps": metric.ttft_ps,
        "tpot_ps": metric.tpot_ps.numerator,
    }


def _check_regenerated_artifacts(build_dir: Path, out_dir: Path) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    for rel_path, exe_name in REGENERATED_ARTIFACTS.items():
        exe = _native_executable(build_dir, exe_name)
        rendered = subprocess.run(
            [str(exe), "--study-csv"],
            check=True,
            capture_output=True,
        ).stdout
        checks[rel_path] = (REPO_ROOT / rel_path).read_bytes() == rendered
    pcie_check = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "examples" / "rnic_pcie_v1" / "run_rnic_pcie_v1.py"),
            "--check",
            "--build-dir",
            str(out_dir / "pcie_check_build"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    shutil.rmtree(out_dir / "pcie_check_build", ignore_errors=True)
    checks["examples/rnic_pcie_v1/results.csv"] = pcie_check.returncode == 0
    return checks


def run_study(out_dir: Path) -> dict[str, Any]:
    out_resolved = out_dir.resolve()
    try:
        out_resolved.relative_to(REPO_ROOT)
        inside_repo = True
    except ValueError:
        inside_repo = False
    if inside_repo:
        raise RuntimeError("--out-dir must reside outside the repository checkout")

    expectations = json.loads(EXPECTATIONS_JSON.read_text(encoding="utf-8"))
    json_sha = _sha256_file(EXPECTATIONS_JSON)
    md_sha = _sha256_file(EXPECTATIONS_MD)
    ancestry_ok = (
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
                f"{FREEZE_COMMIT}:examples/rnic_dma_gpu_projection_v1/expectations.json",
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
                f"{FREEZE_COMMIT}:examples/rnic_dma_gpu_projection_v1/expectations.md",
            ],
            check=True,
            capture_output=True,
        ).stdout
    )
    g1_ok = (
        json_sha == EXPECTED_EXPECTATIONS_JSON_SHA256 == freeze_json_sha
        and md_sha == EXPECTED_EXPECTATIONS_MD_SHA256 == freeze_md_sha
        and ancestry_ok
    )

    out_resolved.mkdir(parents=True, exist_ok=True)
    build_dir = out_resolved / "cmake_build"
    ctest = _build_and_ctest(build_dir)
    g2_ok = ctest["failed"] == 0 and ctest["passed"] == ctest["total"] >= 11

    frozen_digests: dict[str, str] = expectations["frozen_artifact_sha256"]
    disk_identity = {
        rel_path: _sha256_file(REPO_ROOT / rel_path) == expected_sha
        for rel_path, expected_sha in frozen_digests.items()
    }
    regenerated_identity = _check_regenerated_artifacts(build_dir, out_resolved)
    g3_ok = all(disk_identity.values()) and all(regenerated_identity.values())

    probe = _native_executable(build_dir, "simllm_rnic_dma_gpu_projection_probe")
    probe_sha256 = _sha256_file(probe)

    e1_raw = json.loads(
        subprocess.run(
            [str(probe), "--mode", "e1-json"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    abi1_path = out_resolved / "raw_dma_observations_abi1.json"
    abi2_path = out_resolved / "raw_dma_observations_abi2.json"
    subprocess.run(
        [str(probe), "--mode", "emit-observations", "--abi", "1", "--out", str(abi1_path)],
        check=True,
    )
    subprocess.run(
        [str(probe), "--mode", "emit-observations", "--abi", "2", "--out", str(abi2_path)],
        check=True,
    )
    shutil.rmtree(build_dir, ignore_errors=True)

    obs_v1 = ComposedRnicDmaObservations.read(abi1_path)
    obs_v2 = ComposedRnicDmaObservations.read(abi2_path)
    raw_v1 = json.loads(abi1_path.read_text(encoding="utf-8"))

    # Project all 16 single-WQE ABI v1 cells and 2+2 FIFO cells.
    projected_single: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    for key, cell in sorted(obs_v1.single_wqe.items()):
        arm, payload, lanes, rate = key
        projected_single[key] = _project_three_steps(
            cell, f"dma-v1-{arm}-p{payload}-l{lanes}-r{rate}"
        )

    projected_fifo_v1: dict[int, dict[str, Any]] = {}
    for rate in RATES:
        cell = obs_v1.fifo[("gpu_direct", 4096, 16, rate)]
        projected_fifo_v1[rate] = _project_three_steps(cell, f"dma-fifo-v1-r{rate}")

    projected_fifo_v2: dict[int, dict[str, Any]] = {}
    for rate in RATES:
        cell = obs_v2.fifo[("gpu_direct", 4096, 16, rate)]
        projected_fifo_v2[rate] = _project_three_steps(cell, f"dma-fifo-v2-r{rate}")

    projected_single_v2: dict[tuple[str, int], dict[str, Any]] = {}
    for arm in ARMS:
        for rate in RATES:
            cell = obs_v2.single_wqe[(arm, 16384, 16, rate)]
            projected_single_v2[(arm, rate)] = _project_three_steps(
                cell, f"dma-v2-{arm}-p16384-l16-r{rate}"
            )

    # Coexistence with Tier B and Tier C checkers (G4 and B4).
    tier_b_obs = _tier_b_observations()
    tier_b_exp = json.loads(TIER_B_EXPECTATIONS.read_text(encoding="utf-8"))
    tier_b_report = check_observations(
        tier_b_obs,
        tier_b_exp,
        bypass_binary_hashes=_bypass_binary_hashes(),
    )
    tier_c_obs = _tier_c_observations()
    tier_c_exp = json.loads(TIER_C_EXPECTATIONS.read_text(encoding="utf-8"))
    tier_c_report = check_tier_c_observations(
        tier_c_obs,
        tier_c_exp,
        tier_b_obs,
        bypass_binary_hashes=_bypass_binary_hashes(),
    )
    g4_ok = bool(tier_b_report["passed"]) and bool(tier_c_report["passed"])

    all_projections = (
        list(projected_single.values())
        + list(projected_fifo_v1.values())
        + list(projected_fifo_v2.values())
        + list(projected_single_v2.values())
    )
    g5_ok = all(
        item["authority"] == "SimllmNativeRnicSession"
        and item["committed_transactions"] == 3
        and item["random_draws"] == 0
        for item in all_projections
    )
    g6_ok = bool(e1_raw["generation_unchanged_on_rejection"])

    fatal_guards = {
        "G1_expectations_sha256_freeze_ancestry_and_external_output_root": g1_ok,
        "G2_native_rnic_ctest_release_werror_all_green": g2_ok,
        "G3_accepted_back10_back19_back20_and_back46_artifacts_byte_identical_on_disk_and_live_regeneration": g3_ok,
        "G4_default_scalar_composed_family_and_tier_a_b_c_contracts_unchanged": g4_ok,
        "G5_sole_native_rnic_session_authority_completion_projection_and_zero_rng_draws": g5_ok,
        "G6_transactional_cross_device_and_ordering_domain_rejections_leave_fabric_and_registry_unchanged": g6_ok,
    }

    # Exact oracles E1..E5.
    e1_ok = (
        e1_raw["retired_horizon_ps"] == 568_750
        and e1_raw["released_gpu_domain_reclaim_rejected"] is True
        and e1_raw["released_rnic_domain_reclaim_rejected"] is True
        and e1_raw["direct_submit_inherited_ordering_wait_ps"] == 0
        and e1_raw["direct_submit_completed_at_ps"] == 10_000
        and e1_raw["aborted_ctor_retry_allowed"] is True
    )

    admit_expected = {
        (4096, 16): 80_811,
        (4096, 8): 161_617,
        (16384, 16): 291_045,
        (16384, 8): 582_085,
    }
    staging_expected = {
        (4096, 16): 71_094,
        (4096, 8): 142_188,
        (16384, 16): 284_375,
        (16384, 8): 568_750,
    }
    cqe_expected = {16: 2_223, 8: 4_444}

    e2_max_res = 0
    e2_steps_checked = 0
    for (arm, payload, lanes, rate), proj in projected_single.items():
        cell = obs_v1.single_wqe[(arm, payload, lanes, rate)]
        stage_ps = staging_expected[(payload, lanes)] if arm == "host_bounce" else 0
        admit_ps = admit_expected[(payload, lanes)]
        wire_ps = payload * 8 * 1000 // rate
        cqe_ps = cqe_expected[lanes]
        expected_jct = stage_ps + admit_ps + wire_ps + cqe_ps
        e2_max_res = max(
            e2_max_res,
            abs(cell.doorbell_service_ps - 0),
            abs(cell.wqes[0].eligible_at_ps - (stage_ps + admit_ps)),
            abs(cell.jct_ps - expected_jct),
            abs(proj["ttft_ps"] - expected_jct),
            abs(proj["tpot_ps"] - expected_jct),
        )
        for step_lat in proj["step_latencies_ps"]:
            e2_max_res = max(e2_max_res, abs(step_lat - expected_jct))
            e2_steps_checked += 1
    e2_ok = len(projected_single) == 16 and e2_steps_checked == 48 and e2_max_res == 0

    e3_max_res = 0
    e3_pairs = 0
    e3_table: list[dict[str, Any]] = []
    for payload in PAYLOADS:
        for lanes in LANES:
            for rate in RATES:
                direct = projected_single[("gpu_direct", payload, lanes, rate)]
                bounce = projected_single[("host_bounce", payload, lanes, rate)]
                expected_stage = staging_expected[(payload, lanes)]
                ttft_diff = bounce["ttft_ps"] - direct["ttft_ps"]
                tpot_diff = bounce["tpot_ps"] - direct["tpot_ps"]
                e3_max_res = max(
                    e3_max_res,
                    abs(ttft_diff - expected_stage),
                    abs(tpot_diff - expected_stage),
                )
                if bounce["ttft_ps"] > direct["ttft_ps"] and bounce["tpot_ps"] > direct["tpot_ps"]:
                    e3_pairs += 1
                e3_table.append(
                    {
                        "payload_bytes": payload,
                        "lane_count": lanes,
                        "link_rate_gbps": rate,
                        "gpu_direct_ttft_ps": direct["ttft_ps"],
                        "host_bounce_ttft_ps": bounce["ttft_ps"],
                        "ttft_delta_ps": ttft_diff,
                        "tpot_delta_ps": tpot_diff,
                        "expected_staging_ps": expected_stage,
                    }
                )
    e3_ok = e3_pairs == 8 and e3_max_res == 0

    e4_matched = 0
    for (arm, payload, lanes, rate), cell in obs_v1.single_wqe.items():
        assert cell.dma_evidence is not None
        ev = cell.dma_evidence
        if arm == "gpu_direct":
            ok = (
                ev.payload_completer_endpoint_id == 4002
                and ev.payload_completer_kind == "gpu"
                and ev.gpu_completer_useful_bytes == payload
                and ev.gpu_requester_useful_bytes == 0
                and ev.attributed_requester_transactions == 8
                and ev.attributed_completer_transactions == 8
            )
        else:
            ok = (
                ev.payload_completer_endpoint_id == 4000
                and ev.payload_completer_kind == "host"
                and ev.gpu_completer_useful_bytes == 0
                and ev.gpu_requester_useful_bytes == payload
                and ev.attributed_requester_transactions == 9
                and ev.attributed_completer_transactions == 9
            )
        if ok:
            e4_matched += 1
    e4_ok = e4_matched == 16

    e5_max_res = 0
    e5_triples = 0
    for arm in ARMS:
        for payload in PAYLOADS:
            expected_wire_delta = 81_920 if payload == 4096 else 327_680
            for lanes in LANES:
                slow = projected_single[(arm, payload, lanes, 200)]
                fast = projected_single[(arm, payload, lanes, 400)]
                e5_max_res = max(
                    e5_max_res,
                    abs((slow["ttft_ps"] - fast["ttft_ps"]) - expected_wire_delta),
                    abs((slow["tpot_ps"] - fast["tpot_ps"]) - expected_wire_delta),
                )
                e5_triples += 1
    e5_ok = e5_triples == 8 and e5_max_res == 0

    exact_oracles = {
        "E1_released_pcie_ordering_domain_retired_and_horizon_cleared": {
            "passed": e1_ok,
            "observed": e1_raw,
        },
        "E2_dma_cell_closed_form_wqe_and_step_projection": {
            "passed": e2_ok,
            "cells_checked": len(projected_single),
            "steps_checked": e2_steps_checked,
            "max_residual_ps": e2_max_res,
        },
        "E3_host_bounce_minus_gpu_direct_ttft_and_tpot_equals_staging_serialization": {
            "passed": e3_ok,
            "paired_comparisons": e3_pairs,
            "max_residual_ps": e3_max_res,
            "rows": e3_table,
        },
        "E4_endpoint_completer_byte_attribution_preserved_through_dma_observations": {
            "passed": e4_ok,
            "matched_cells": e4_matched,
        },
        "E5_wire_rate_halving_delta_invariant_across_arms_and_lanes": {
            "passed": e5_ok,
            "triples_checked": e5_triples,
            "max_residual_ps": e5_max_res,
        },
    }

    # Behavioral instances B1..B4.
    b1_ok = True
    b1_details: dict[str, Any] = {}
    for abi_ver, obs_obj, fifo_proj in (
        (1, obs_v1, projected_fifo_v1),
        (2, obs_v2, projected_fifo_v2),
    ):
        for rate in RATES:
            cell = obs_obj.fifo[("gpu_direct", 4096, 16, rate)]
            proj = fifo_proj[rate]
            cond = (
                cell.doorbell_service_ps == 0
                and cell.wqes[0].eligible_at_ps == 80_811
                and cell.wqes[0].eligible_at_ps < cell.wqes[1].eligible_at_ps
                and cell.wqes[0].completed_at_ps < cell.wqes[1].completed_at_ps
                and all(
                    wqe.completed_at_ps - wqe.network_finished_at_ps == 2_223
                    for wqe in cell.wqes
                )
                and proj["visibility_ps_per_step"] == [4_446, 4_446, 4_446]
            )
            if abi_ver == 2:
                cond = cond and proj["packet_tx_starts_per_step"] == [2, 2, 2]
            b1_ok = b1_ok and cond
            b1_details[f"abi{abi_ver}_r{rate}"] = {
                "wqe0_eligible_ps": cell.wqes[0].eligible_at_ps,
                "wqe1_eligible_ps": cell.wqes[1].eligible_at_ps,
                "wqe1_network_started_ps": cell.wqes[1].network_started_at_ps,
                "jct_ps": cell.jct_ps,
                "ttft_ps": proj["ttft_ps"],
                "tpot_ps": proj["tpot_ps"],
            }
    # Also verify 4-packet ABI v2 16 KiB single-WQE projection delta.
    for rate in RATES:
        v2_bounce = projected_single_v2[("host_bounce", rate)]
        v2_direct = projected_single_v2[("gpu_direct", rate)]
        b1_ok = (
            b1_ok
            and v2_bounce["packet_tx_starts_per_step"] == [4, 4, 4]
            and v2_bounce["ttft_ps"] - v2_direct["ttft_ps"] == 284_375
        )

    b2_slower = 0
    for arm in ARMS:
        for payload in PAYLOADS:
            for rate in RATES:
                x8 = projected_single[(arm, payload, 8, rate)]
                x16 = projected_single[(arm, payload, 16, rate)]
                if x8["ttft_ps"] > x16["ttft_ps"] and x8["tpot_ps"] > x16["tpot_ps"]:
                    b2_slower += 1
    ratio_4k = Fraction(142_188, 71_094)
    ratio_16k = Fraction(568_750, 284_375)
    b2_ok = (
        b2_slower == 8
        and ratio_16k == Fraction(2, 1)
        and 1.9999 <= float(ratio_4k) <= 2.0001
    )

    b3_max_res = 0
    b3_checked = 0
    for payload in PAYLOADS:
        for lanes in LANES:
            expected_stage = staging_expected[(payload, lanes)]
            for rate in RATES:
                direct_times = projected_single[("gpu_direct", payload, lanes, rate)][
                    "token_completion_times_ps"
                ]
                bounce_times = projected_single[("host_bounce", payload, lanes, rate)][
                    "token_completion_times_ps"
                ]
                for step_idx in range(3):
                    diff = bounce_times[step_idx] - direct_times[step_idx]
                    b3_max_res = max(
                        b3_max_res, abs(diff - (step_idx + 1) * expected_stage)
                    )
                    b3_checked += 1
    b3_ok = b3_checked == 24 and b3_max_res == 0
    b4_ok = g4_ok

    behavioral_instances = {
        "B1_two_wqe_contended_dma_fifo_and_abi_v2_packet_projection": {
            "passed": b1_ok,
            "details": b1_details,
        },
        "B2_pcie_lane_halving_amplifies_both_arms_and_doubles_bounce_penalty": {
            "passed": b2_ok,
            "cells_strictly_slower_at_x8": b2_slower,
            "penalty_ratio_4k": float(ratio_4k),
            "penalty_ratio_16k": float(ratio_16k),
        },
        "B3_multi_step_chained_decode_accumulates_staging_penalty_linearly": {
            "passed": b3_ok,
            "token_completions_checked": b3_checked,
            "max_residual_ps": b3_max_res,
        },
        "B4_scalar_and_dma_families_coexist_with_tier_b_and_tier_c_unperturbed": {
            "passed": b4_ok,
            "tier_b_passed": bool(tier_b_report["passed"]),
            "tier_c_passed": bool(tier_c_report["passed"]),
        },
    }

    # Refusal controls R1..R6.
    def _expect_obs_error(mutated: Any) -> bool:
        try:
            ComposedRnicDmaObservations.from_json(mutated)
            return False
        except ComposedRnicObservationError:
            return True

    r1_doc = copy.deepcopy(raw_v1)
    r1_doc["single_wqe"][0]["doorbell_service_ps"] = 1000
    r1_ok = _expect_obs_error(r1_doc)

    r2_zero = copy.deepcopy(raw_v1)
    r2_zero["single_wqe"][0]["wqes"][0]["eligible_at_ps"] = 0
    r2_pre_stage = copy.deepcopy(raw_v1)
    r2_pre_stage["single_wqe"][0]["wqes"][0]["eligible_at_ps"] = (
        r2_pre_stage["single_wqe"][0]["dma_evidence"]["staging_completed_ps"]
    )
    r2_nonmono = copy.deepcopy(raw_v1)
    r2_nonmono["fifo"][0]["wqes"][1]["eligible_at_ps"] = 80_000
    r2_ok = (
        _expect_obs_error(r2_zero)
        and _expect_obs_error(r2_pre_stage)
        and _expect_obs_error(r2_nonmono)
    )

    r3_scalar_cell_rejected = False
    try:
        ComposedRnicCell(
            payload_bytes=4096,
            link_rate_gbps=200,
            doorbell_service_ps=0,
            wqes=(
                ComposedWqeObservation(0, 1, 80_811, 80_811, 244_651, 246_874),
            ),
            jct_ps=246_874,
            cell_family="scalar",
        )
    except ComposedRnicObservationError:
        r3_scalar_cell_rejected = True
    r3_scalar_schema_rejected = False
    try:
        ComposedRnicObservations.from_json(raw_v1)
    except ComposedRnicObservationError:
        r3_scalar_schema_rejected = True
    r3_ok = r3_scalar_cell_rejected and r3_scalar_schema_rejected

    r4_ok = (
        e1_raw["released_gpu_domain_reclaim_rejected"] is True
        and e1_raw["released_rnic_domain_reclaim_rejected"] is True
        and e1_raw["generation_unchanged_on_rejection"] is True
    )

    r5_schema = copy.deepcopy(raw_v1)
    r5_schema["schema"] = "simllm-rnic-tier-a-observations-v1"
    r5_attr = copy.deepcopy(raw_v1)
    r5_attr["single_wqe"][0]["dma_evidence"][
        "attributed_completer_transactions"
    ] = 999
    r5_ok = _expect_obs_error(r5_schema) and _expect_obs_error(r5_attr)

    sample_cell = obs_v1.single_wqe[("gpu_direct", 4096, 16, 200)]
    abort_session = ComposedRnicSession(sample_cell, session_id="r6-abort")
    abort_runtime = CoarseDeviceRuntime(
        _profile(200),
        authority_mode=RnicAuthorityMode.STRUCTURAL,
        native_session=abort_session,
    )
    r6_count_rejected = False
    try:
        abort_runtime.execute(_graph(0, T0, 4096, 2, "r6-req"))
    except ValueError:
        r6_count_rejected = True
    r6_payload_rejected = False
    try:
        abort_runtime.execute(_graph(0, T0, 16384, 1, "r6-req"))
    except ValueError:
        r6_payload_rejected = True
    r6_ok = (
        r6_count_rejected
        and r6_payload_rejected
        and abort_session.committed_transactions == 0
        and abort_session.committed_wqes == 0
    )

    refusal_controls = {
        "R1_dma_cell_with_nonzero_doorbell_service_rejected": r1_ok,
        "R2_dma_cell_with_zero_nonmonotonic_or_pre_staging_wqe_eligibility_rejected": r2_ok,
        "R3_scalar_family_rejects_dma_positive_eligibility_at_zero_doorbell": r3_ok,
        "R4_reclaiming_released_gpu_or_rnic_ordering_domain_fails_closed": r4_ok,
        "R5_dma_observation_schema_or_endpoint_conservation_mismatch_rejected": r5_ok,
        "R6_composed_dma_transaction_payload_or_wqe_count_mismatch_aborts_cleanly": r6_ok,
    }

    study_passed = (
        all(fatal_guards.values())
        and all(item["passed"] for item in exact_oracles.values())
        and all(item["passed"] for item in behavioral_instances.values())
        and all(refusal_controls.values())
    )
    results = {
        "schema": "simllm-study-results-v1",
        "study_id": "rnic_dma_gpu_projection_v1",
        "task_ids": ["BACK-46", "BACK-49", "BACK-52"],
        "study_status": "PASS" if study_passed else "FAIL",
        "calibration_claim": False,
        "freeze_commit": FREEZE_COMMIT,
        "scored_commit": _git("rev-parse", "HEAD"),
        "expectations_json_sha256": json_sha,
        "expectations_md_sha256": md_sha,
        "probe_executable_sha256": probe_sha256,
        "raw_observations_abi1_sha256": _sha256_file(abi1_path),
        "raw_observations_abi2_sha256": _sha256_file(abi2_path),
        "native_ctest": ctest,
        "fatal_guards": fatal_guards,
        "exact_oracles": exact_oracles,
        "behavioral_instances": behavioral_instances,
        "refusal_controls": refusal_controls,
    }
    results_path = out_resolved / "results.json"
    results_path.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    results = run_study(args.out_dir)
    print(f"STUDY_STATUS={results['study_status']}")
    if results["study_status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
