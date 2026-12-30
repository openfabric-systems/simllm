"""Run the frozen BACK-45 mixed-media ownership crossing study.

Executes eight near-crossing cells varying NVLink bandwidth, receiving-capacity
fabric authority (rnic-nn-fluid, packetized rnic-nn, and ingress-blind
LogGopsimStepSink), and node placement (AABB versus AAAB), alongside all five
far-from-crossing cells of examples/mixed_attribution_v1 to verify exact 0 ps
preservation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent

EXPECTATIONS_COMMIT = "0d82519ffac4eaf5fe9651431d7b04fee024d0c2"
EXPECTATIONS_SHA256 = (
    "9c842ba8d8ea69463609a6c4bcaf4f5059ae00144730d99701516377b0b4da6a"
)

NEAR_REQUEST_ID = "crossing-req"
NEAR_STEP_COUNT = 3
NEAR_NEW_TOKENS = 25
NEAR_SAMPLED = 1
NEAR_LAYERS = 4
NEAR_HIDDEN_SIZE = 3_000
NEAR_INTERMEDIATE_SIZE = 6_000
NEAR_DTYPE_BYTES = 2
NEAR_NUM_EXPERTS = 16
NEAR_TOP_K = 4
NEAR_PAIR_BYTES = 150_000
NEAR_COMPUTE_PS = 4_000
LINKSPEED_BPS = 400_000_000_000
LOGGOPSIM_LATENCY_NS = 2_000
NEAR_FACTOR = Fraction(2, 1)

EP_RANKS = (0, 1, 2, 3)
HOSTS = {
    "AABB": ("a", "a", "b", "b"),
    "AAAB": ("a", "a", "a", "b"),
}
NVLINK_RATES = {
    "nv25": 25_000_000_000,
    "nv1875": 18_750_000_000,
    "nv15": 15_000_000_000,
}

#: name -> (sink_kind, profile_or_mode, host_key, rate_key)
NEAR_CELLS: dict[str, tuple[str, str, str, str]] = {
    "fluid-aabb-nv25": ("htsim", "rnic-nn-fluid", "AABB", "nv25"),
    "fluid-aabb-nv1875": ("htsim", "rnic-nn-fluid", "AABB", "nv1875"),
    "fluid-aabb-nv15": ("htsim", "rnic-nn-fluid", "AABB", "nv15"),
    "packet-aabb-nv25": ("htsim", "rnic-nn", "AABB", "nv25"),
    "packet-aabb-nv1875": ("htsim", "rnic-nn", "AABB", "nv1875"),
    "packet-aabb-nv15": ("htsim", "rnic-nn", "AABB", "nv15"),
    "loggopsim-noingress-aabb-nv25": ("loggopsim", "loggopsim-ideal", "AABB", "nv25"),
    "fluid-aaab-nv25": ("htsim", "rnic-nn-fluid", "AAAB", "nv25"),
}


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _load_mixed_attribution_module():
    target = REPO_ROOT / "examples/mixed_attribution_v1/run_study.py"
    spec = importlib.util.spec_from_file_location("mixed_attribution_v1_runner", target)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load {target}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _near_dims():
    from simllm.compute import ModelDims

    return ModelDims(
        num_layers=NEAR_LAYERS,
        hidden_size=NEAR_HIDDEN_SIZE,
        intermediate_size=NEAR_INTERMEDIATE_SIZE,
        num_heads=12,
        num_kv_heads=4,
        head_size=64,
        vocab_size=49_152,
        dtype_bytes=NEAR_DTYPE_BYTES,
        num_experts=NEAR_NUM_EXPERTS,
        top_k=NEAR_TOP_K,
        moe_intermediate_size=1_500,
        local_num_experts=4,
    )


def _physical_manifest(hosts: tuple[str, ...]):
    from simllm.placement import PlacementManifest, RankPlacement

    counts: dict[str, int] = {}
    ranks = []
    for global_rank, hostname in enumerate(hosts):
        local_rank = counts.get(hostname, 0)
        counts[hostname] = local_rank + 1
        ranks.append(
            RankPlacement(
                global_rank=global_rank,
                hostname=hostname,
                local_rank=local_rank,
            )
        )
    return PlacementManifest(ranks=ranks)


def _near_record(step_index: int, virtual_time_ps: int):
    from simllm.core import RequestPhase, ScheduledRequest, StepRecord

    return StepRecord(
        step_index=step_index,
        virtual_time_ps=virtual_time_ps,
        scheduled=[
            ScheduledRequest(
                NEAR_REQUEST_ID,
                RequestPhase.PREFILL,
                NEAR_NEW_TOKENS,
                context_length=NEAR_NEW_TOKENS * (step_index + 1),
            )
        ],
        num_sampled=NEAR_SAMPLED,
    )


def _media_json(media) -> dict[str, int]:
    return {
        "queue_ps": media.queue_ps,
        "kernel_ps": media.kernel_ps,
        "nvlink_ps": media.nvlink_ps,
        "fabric_ps": media.fabric_ps,
        "co_critical_ps": media.co_critical_ps,
        "collective_base_ps": media.collective_base_ps,
        "collective_floor_ps": media.collective_floor_ps,
        "collective_registration_ps": media.collective_registration_ps,
        "control_ps": media.control_ps,
        "total_ps": media.total_ps,
    }


def _attribution_json(attribution) -> dict[str, int]:
    return {
        "queue_ps": attribution.queue_ps,
        "kv_ps": attribution.kv_ps,
        "kernel_ps": attribution.kernel_ps,
        "dma_ps": attribution.dma_ps,
        "collective_ps": attribution.collective_ps,
        "nic_ps": attribution.nic_ps,
        "control_ps": attribution.control_ps,
        "total_ps": attribution.total_ps,
    }


def _locality_json(locality) -> dict[str, Any]:
    return {
        "authority": locality.authority,
        "artifact_count": locality.artifact_count,
        "backend_runs": locality.backend_runs,
        "total_directed_bytes": locality.total_directed_bytes,
        "fabric_directed_bytes": locality.fabric_directed_bytes,
        "nvlink_directed_bytes": locality.nvlink_directed_bytes,
        "nvlink_service_ps": locality.nvlink_service_ps,
        "compute_service_ps": locality.compute_service_ps,
        "nvlink_bandwidth_bytes_per_second": (
            locality.nvlink_bandwidth_bytes_per_second
        ),
        "composed_phase_service_ps": list(locality.composed_phase_service_ps),
        "fabric_phase_service_ps": list(locality.fabric_phase_service_ps),
        "local_phase_service_ps": list(locality.local_phase_service_ps),
        "base_phase_latency_ps": list(locality.base_phase_latency_ps),
        "local_phase_medium": list(locality.local_phase_medium),
        "artifact_operation_ids": [list(ops) for ops in locality.artifact_operation_ids],
    }


def _crossing_json(report) -> dict[str, Any]:
    return {
        "step_index": report.step_index,
        "near_factor": f"{report.near_factor.numerator}/{report.near_factor.denominator}",
        "mixed_media_count": report.mixed_media_count,
        "near_crossing_count": report.near_crossing_count,
        "co_critical_count": report.co_critical_count,
        "nvlink_owned_mixed_count": report.nvlink_owned_mixed_count,
        "fabric_owned_mixed_count": report.fabric_owned_mixed_count,
        "min_mixed_dominance_ratio": (
            None
            if report.min_mixed_dominance_ratio is None
            else f"{report.min_mixed_dominance_ratio.numerator}/{report.min_mixed_dominance_ratio.denominator}"
        ),
        "max_mixed_dominance_ratio": (
            None
            if report.max_mixed_dominance_ratio is None
            else f"{report.max_mixed_dominance_ratio.numerator}/{report.max_mixed_dominance_ratio.denominator}"
        ),
        "owners": [art.owner for art in report.artifacts],
    }


def _recompute_step_stdlib(locality: dict[str, Any]) -> dict[str, Any]:
    kernel_ps = nvlink_ps = fabric_ps = co_critical_ps = base_ps = 0
    masked_nvlink_ps = masked_fabric_ps = 0
    owners: list[str] = []
    for composed, fabric, local, base, medium in zip(
        locality["composed_phase_service_ps"],
        locality["fabric_phase_service_ps"],
        locality["local_phase_service_ps"],
        locality["base_phase_latency_ps"],
        locality["local_phase_medium"],
        strict=True,
    ):
        realized = max(local, fabric)
        if composed != base + realized:
            raise AssertionError("composed_ps != base + max(local, fabric)")
        base_ps += base
        if realized == 0:
            owners.append("unserviced")
        elif medium == "gpu-compute":
            kernel_ps += realized
            owners.append("kernel")
        elif local == fabric:
            co_critical_ps += realized
            owners.append("co-critical")
        elif local > fabric:
            nvlink_ps += realized
            masked_fabric_ps += fabric
            owners.append("nvlink")
        else:
            fabric_ps += realized
            masked_nvlink_ps += local
            owners.append("fabric")
    return {
        "owners": owners,
        "kernel_ps": kernel_ps,
        "nvlink_ps": nvlink_ps,
        "fabric_ps": fabric_ps,
        "co_critical_ps": co_critical_ps,
        "collective_base_ps": base_ps,
        "masked_nvlink_ps": masked_nvlink_ps,
        "masked_fabric_ps": masked_fabric_ps,
        "total_ps": kernel_ps + nvlink_ps + fabric_ps + co_critical_ps + base_ps,
    }


def _recompute_request_stdlib(cell: dict[str, Any]) -> dict[str, Any]:
    accounted_through_ps = 0
    first_token_at_ps = None
    last_token_at_ps = None
    ttft: dict[str, Any] = {}
    decode: dict[str, int] = {
        "queue_ps": 0,
        "kernel_ps": 0,
        "nvlink_ps": 0,
        "fabric_ps": 0,
        "co_critical_ps": 0,
        "collective_base_ps": 0,
        "collective_floor_ps": 0,
        "collective_registration_ps": 0,
        "control_ps": 0,
        "total_ps": 0,
    }
    inter_token_ps: list[int] = []
    step_recomputations: list[dict[str, Any]] = []
    for step in cell["steps"]:
        recomputed = _recompute_step_stdlib(step["locality"])
        step_recomputations.append(recomputed)
        queue_ps = step["virtual_time_ps"] - accounted_through_ps
        interval = {
            "queue_ps": queue_ps,
            "kernel_ps": recomputed["kernel_ps"],
            "nvlink_ps": recomputed["nvlink_ps"],
            "fabric_ps": recomputed["fabric_ps"],
            "co_critical_ps": recomputed["co_critical_ps"],
            "collective_base_ps": recomputed["collective_base_ps"],
            "collective_floor_ps": 0,
            "collective_registration_ps": 0,
            "control_ps": 0,
            "total_ps": recomputed["total_ps"] + queue_ps,
        }
        accounted_through_ps = step["completed_at_ps"]
        if first_token_at_ps is None:
            first_token_at_ps = step["completed_at_ps"]
            ttft = interval
        else:
            assert last_token_at_ps is not None
            inter_token_ps.append(step["completed_at_ps"] - last_token_at_ps)
            for key in decode:
                decode[key] += interval[key]
        last_token_at_ps = step["completed_at_ps"]
    tpot = Fraction(sum(inter_token_ps), len(inter_token_ps))
    return {
        "ttft_ps": first_token_at_ps,
        "tpot_ps": str(tpot),
        "token_count": len(cell["steps"]),
        "first_token_at_ps": first_token_at_ps,
        "last_token_at_ps": last_token_at_ps,
        "ttft_media": ttft,
        "decode_media": decode,
        "steps": step_recomputations,
    }


def _run_near_cell(out_dir: Path, label: str) -> dict[str, Any]:
    from simllm.backends import (
        HtsimRequestMetricReducer,
        HtsimStepSink,
        HtsimStepSinkConfig,
        LogGopsimStepSink,
        LogGopsimStepSinkConfig,
        attribute_step_detail,
        inspect_step_crossing,
    )
    from simllm.compute import ComputeProvider, DurationEstimate

    class FixedProvider(ComputeProvider):
        def estimate(self, kernel, gpu):
            del kernel, gpu
            return DurationEstimate(
                duration_ps=NEAR_COMPUTE_PS,
                bound="declared-fixed",
            )

    sink_kind, profile_or_mode, host_key, rate_key = NEAR_CELLS[label]
    nvlink_rate = NVLINK_RATES[rate_key]
    manifest = _physical_manifest(HOSTS[host_key])

    if sink_kind == "htsim":
        sink: Any = HtsimStepSink(
            HtsimStepSinkConfig(
                profile=profile_or_mode,
                tp_ranks=(0,),
                dims=_near_dims(),
                workdir=out_dir / "near" / label,
                ep_ranks=EP_RANKS,
                linkspeed_bps=LINKSPEED_BPS,
                provider=FixedProvider(),
                placement_manifest=manifest,
                nvlink_bandwidth_bytes_per_second=nvlink_rate,
                num_goal_ranks=len(EP_RANKS),
            )
        )
    elif sink_kind == "loggopsim":
        sink = LogGopsimStepSink(
            LogGopsimStepSinkConfig(
                tp_ranks=(0,),
                dims=_near_dims(),
                workdir=out_dir / "near" / label,
                latency_ns=LOGGOPSIM_LATENCY_NS,
                ep_ranks=EP_RANKS,
                linkspeed_bps=LINKSPEED_BPS,
                provider=FixedProvider(),
                placement_manifest=manifest,
                nvlink_bandwidth_bytes_per_second=nvlink_rate,
                num_goal_ranks=len(EP_RANKS),
                acknowledge_fan_in=True,
            )
        )
    else:
        raise AssertionError(f"unknown sink_kind {sink_kind!r}")

    started = time.time()
    reducer = HtsimRequestMetricReducer({NEAR_REQUEST_ID: 0})
    virtual_time_ps = 0
    steps: list[dict[str, Any]] = []
    raw_results = []
    raw_localities = []
    for step_index in range(NEAR_STEP_COUNT):
        record = _near_record(step_index, virtual_time_ps)
        result = sink(record)
        if result is None:
            raise AssertionError(f"near cell {label} step {step_index} returned None")
        virtual_time_ps = result.completed_at_ps
        locality = sink.locality_outcomes[step_index]
        network = sink.outcomes[step_index]
        detail = attribute_step_detail(result, locality)
        crossing = inspect_step_crossing(result, locality, near_factor=NEAR_FACTOR)
        metrics = reducer.consume(record, result, locality)
        raw_results.append(result)
        raw_localities.append(locality)
        steps.append(
            {
                "step_index": step_index,
                "virtual_time_ps": record.virtual_time_ps,
                "step_latency_ps": result.step_latency_ps,
                "completed_at_ps": result.completed_at_ps,
                "quiescent": network.quiescent,
                "attribution": _attribution_json(detail.attribution),
                "media": _media_json(detail.media),
                "masked": {
                    "nvlink_ps": detail.masked.nvlink_ps,
                    "fabric_ps": detail.masked.fabric_ps,
                },
                "locality": _locality_json(locality),
                "crossing": _crossing_json(crossing),
                "metrics": [
                    {
                        "request_id": m.request_id,
                        "latency_ps": m.latency_ps,
                        "ttft_ps": m.ttft_ps,
                        "tpot_ps": None if m.tpot_ps is None else str(m.tpot_ps),
                        "attribution": _attribution_json(m.attribution),
                    }
                    for m in metrics
                ],
            }
        )

    (totals,) = reducer.totals()
    fan_in_stamps = []
    if sink_kind == "loggopsim":
        fan_in_stamps = [
            inv.fan_in.to_json() for inv in sink.provenance.invocations
        ]
    return {
        "name": label,
        "sink_kind": sink_kind,
        "profile_or_mode": profile_or_mode,
        "host_layout": host_key,
        "hosts": list(HOSTS[host_key]),
        "nvlink_bandwidth_bytes_per_second": nvlink_rate,
        "wall_seconds": round(time.time() - started, 3),
        "steps": steps,
        "fan_in_stamps": fan_in_stamps,
        "totals": {
            "request_id": totals.request_id,
            "ttft_ps": totals.ttft_ps,
            "tpot_ps": None if totals.tpot_ps is None else str(totals.tpot_ps),
            "token_count": totals.token_count,
            "first_token_at_ps": totals.first_token_at_ps,
            "last_token_at_ps": totals.last_token_at_ps,
            "ttft_attribution": _attribution_json(totals.ttft_attribution),
            "decode_attribution": _attribution_json(totals.decode_attribution),
            "ttft_media": _media_json(totals.ttft_media),
            "decode_media": _media_json(totals.decode_media),
        },
        "_raw_results": raw_results,
        "_raw_localities": raw_localities,
    }


def _run_far_baseline_cells(out_dir: Path) -> dict[str, dict[str, Any]]:
    from simllm.backends import StepLocalityOutcome, inspect_step_crossing
    from simllm.core import StepResult

    mixed_mod = _load_mixed_attribution_module()
    projection = mixed_mod._routed_projection()
    far_cells: dict[str, dict[str, Any]] = {}
    for label in (
        "all-local-450",
        "all-local-225",
        "mixed-450",
        "mixed-225",
        "all-remote-450",
    ):
        cell = mixed_mod._run_cell(out_dir / "far_baseline", label, projection)
        # Normalize media dicts to include all 9 MediumAttribution keys + total_ps
        for key in ("ttft_media", "decode_media"):
            cell["totals"][key].setdefault("collective_floor_ps", 0)
            cell["totals"][key].setdefault("collective_registration_ps", 0)
        for step in cell["steps"]:
            step["media"].setdefault("collective_floor_ps", 0)
            step["media"].setdefault("collective_registration_ps", 0)
            loc_dict = step["locality"]
            loc_obj = StepLocalityOutcome(
                step_index=step["step_index"],
                authority=loc_dict["authority"],
                compatibility_fast_path=(label == "all-remote-450"),
                total_directed_bytes=loc_dict["total_directed_bytes"],
                fabric_directed_bytes=loc_dict["fabric_directed_bytes"],
                nvlink_directed_bytes=loc_dict["nvlink_directed_bytes"],
                fabric_segments=0,
                nvlink_segments=0,
                phase_count=len(loc_dict["composed_phase_service_ps"]),
                backend_runs=loc_dict["backend_runs"],
                compute_service_ps=loc_dict["compute_service_ps"],
                nvlink_service_ps=loc_dict["nvlink_service_ps"],
                nvlink_bandwidth_bytes_per_second=loc_dict[
                    "nvlink_bandwidth_bytes_per_second"
                ],
                fabric_phase_service_ps=tuple(loc_dict["fabric_phase_service_ps"]),
                composed_phase_service_ps=tuple(loc_dict["composed_phase_service_ps"]),
                local_phase_service_ps=tuple(loc_dict["local_phase_service_ps"]),
                base_phase_latency_ps=tuple(loc_dict["base_phase_latency_ps"]),
                local_phase_medium=tuple(loc_dict["local_phase_medium"]),
                artifact_count=loc_dict["artifact_count"],
            )
            step_res = StepResult(
                step_index=step["step_index"],
                step_latency_ps=step["step_latency_ps"],
                completed_at_ps=step["completed_at_ps"],
            )
            crossing = inspect_step_crossing(step_res, loc_obj, near_factor=NEAR_FACTOR)
            step["crossing"] = _crossing_json(crossing)
        far_cells[label] = cell
    return far_cells


def _run_refusal_controls(out_dir: Path, sample_near_cell: dict[str, Any]) -> list[dict[str, Any]]:
    from simllm.backends import (
        LogGopsimFanInError,
        LogGopsimStepSink,
        LogGopsimStepSinkConfig,
        compare_step_ownership_flip,
        inspect_step_crossing,
    )
    from simllm.compute import ComputeProvider, DurationEstimate
    from simllm.core import StepResult

    class FixedProvider(ComputeProvider):
        def estimate(self, kernel, gpu):
            del kernel, gpu
            return DurationEstimate(duration_ps=NEAR_COMPUTE_PS, bound="declared-fixed")

    controls: list[dict[str, Any]] = []

    # R1: unacknowledged LogGOPSim fan-in refused before invocation
    sink_unack = LogGopsimStepSink(
        LogGopsimStepSinkConfig(
            tp_ranks=(0,),
            dims=_near_dims(),
            workdir=out_dir / "refusal_r1",
            latency_ns=LOGGOPSIM_LATENCY_NS,
            ep_ranks=EP_RANKS,
            linkspeed_bps=LINKSPEED_BPS,
            provider=FixedProvider(),
            placement_manifest=_physical_manifest(HOSTS["AABB"]),
            nvlink_bandwidth_bytes_per_second=NVLINK_RATES["nv25"],
            num_goal_ranks=len(EP_RANKS),
            acknowledge_fan_in=False,
        )
    )
    r1_ok = False
    r1_diag = ""
    try:
        sink_unack(_near_record(0, 0))
    except LogGopsimFanInError as exc:
        r1_diag = f"{type(exc).__name__}: {exc}"
        r1_ok = (
            "receiver rank 0 from sources 2, 3" in str(exc)
            and len(sink_unack.provenance.invocations) == 1
            and all(
                not inv.fan_in.fan_in_detected
                for inv in sink_unack.provenance.invocations
            )
        )
    controls.append(
        {
            "id": "R1_unacknowledged_loggopsim_fan_in_refused_before_invocation",
            "passed": r1_ok,
            "diagnostic": r1_diag,
        }
    )

    res0 = sample_near_cell["_raw_results"][0]
    loc0 = sample_near_cell["_raw_localities"][0]

    # R2: near_factor < 1 and non-rational rejected
    r2_sub = []
    r2_diags = []
    for bad_factor, expected_exc in (
        (Fraction(9, 10), ValueError),
        (True, TypeError),
        (1.25, TypeError),
    ):
        try:
            inspect_step_crossing(res0, loc0, near_factor=bad_factor)  # type: ignore[arg-type]
        except expected_exc as exc:
            r2_sub.append(True)
            r2_diags.append(f"{type(exc).__name__}: {exc}")
        else:
            r2_sub.append(False)
    controls.append(
        {
            "id": "R2_near_factor_below_unity_or_non_rational_rejected",
            "passed": len(r2_sub) == 3 and all(r2_sub),
            "diagnostic": "; ".join(r2_diags),
        }
    )

    # R3: None locality rejected
    r3_ok = False
    r3_diag = ""
    try:
        inspect_step_crossing(res0, None)
    except ValueError as exc:
        r3_ok = "requires a simulated StepLocalityOutcome" in str(exc)
        r3_diag = f"{type(exc).__name__}: {exc}"
    controls.append(
        {
            "id": "R3_unsimulated_none_locality_rejected_by_crossing_inspector",
            "passed": r3_ok,
            "diagnostic": r3_diag,
        }
    )

    # R4: NVLink outcome missing medium projection rejected
    stripped_loc = replace(
        loc0,
        local_phase_service_ps=(),
        base_phase_latency_ps=(),
        local_phase_medium=(),
    )
    r4_ok = False
    r4_diag = ""
    try:
        inspect_step_crossing(res0, stripped_loc)
    except ValueError as exc:
        r4_ok = "requires the per-artifact medium projection" in str(exc)
        r4_diag = f"{type(exc).__name__}: {exc}"
    controls.append(
        {
            "id": "R4_nvlink_outcome_missing_medium_projection_rejected",
            "passed": r4_ok,
            "diagnostic": r4_diag,
        }
    )

    # R5: ownership flip comparison rejects mismatched artifact count or operations
    short_loc = replace(
        loc0,
        composed_phase_service_ps=loc0.composed_phase_service_ps[:2],
        fabric_phase_service_ps=loc0.fabric_phase_service_ps[:2],
        local_phase_service_ps=loc0.local_phase_service_ps[:2],
        base_phase_latency_ps=loc0.base_phase_latency_ps[:2],
        local_phase_medium=loc0.local_phase_medium[:2],
        artifact_operation_ids=loc0.artifact_operation_ids[:2],
        nvlink_service_ps=sum(
            loc
            for loc, med in zip(
                loc0.local_phase_service_ps[:2],
                loc0.local_phase_medium[:2],
                strict=True,
            )
            if med == "nvlink"
        ),
    )
    short_res = StepResult(
        step_index=0,
        step_latency_ps=sum(short_loc.composed_phase_service_ps),
        completed_at_ps=sum(short_loc.composed_phase_service_ps),
    )
    mutated_ops = list(loc0.artifact_operation_ids)
    mutated_ops[1] = ("corrupted-op-id",)
    bad_ops_loc = replace(loc0, artifact_operation_ids=tuple(mutated_ops))
    r5_count_ok = False
    r5_ops_ok = False
    r5_diags = []
    try:
        compare_step_ownership_flip(res0, loc0, short_res, short_loc)
    except ValueError as exc:
        r5_count_ok = "artifact count" in str(exc)
        r5_diags.append(f"{type(exc).__name__}: {exc}")
    try:
        compare_step_ownership_flip(res0, loc0, res0, bad_ops_loc)
    except ValueError as exc:
        r5_ops_ok = "operation_ids changed" in str(exc)
        r5_diags.append(f"{type(exc).__name__}: {exc}")
    controls.append(
        {
            "id": "R5_ownership_flip_comparison_rejects_mismatched_artifact_count_or_operations",
            "passed": r5_count_ok and r5_ops_ok,
            "diagnostic": "; ".join(r5_diags),
        }
    )

    # R6: composed makespan disagreement rejected
    bad_makespan_res = StepResult(
        step_index=res0.step_index,
        step_latency_ps=res0.step_latency_ps + 1_000,
        completed_at_ps=res0.completed_at_ps + 1_000,
    )
    r6_ok = False
    r6_diag = ""
    try:
        inspect_step_crossing(bad_makespan_res, loc0)
    except ValueError as exc:
        r6_ok = "conserve the step makespan" in str(exc)
        r6_diag = f"{type(exc).__name__}: {exc}"
    controls.append(
        {
            "id": "R6_composed_makespan_disagreement_rejected",
            "passed": r6_ok,
            "diagnostic": r6_diag,
        }
    )
    return controls


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="External output directory outside the git checkout.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Diagnostic override only; voids G8.",
    )
    args = parser.parse_args(argv)

    out_dir = args.output_dir.resolve()
    try:
        out_dir.relative_to(REPO_ROOT.resolve())
    except ValueError:
        pass
    else:
        raise SystemExit("--output-dir must point outside the git repository")
    out_dir.mkdir(parents=True, exist_ok=True)

    expectations_path = STUDY_DIR / "expectations.json"
    expectations = json.loads(expectations_path.read_text(encoding="utf-8"))
    observed_exp_sha = _sha256_lf(expectations_path)

    ancestor_proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", EXPECTATIONS_COMMIT, "HEAD"],
        cwd=REPO_ROOT,
        check=False,
    )
    head_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()
    dirty_before = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
    ).strip()

    near_cells = {
        label: _run_near_cell(out_dir, label) for label in NEAR_CELLS
    }
    far_cells = _run_far_baseline_cells(out_dir)
    all_cells = {**near_cells, **far_cells}
    refusal_controls = _run_refusal_controls(
        out_dir, near_cells["fluid-aabb-nv25"]
    )

    dirty_after = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
    ).strip()

    # ------------------------------------------------------------------
    # Fatal guards (unscored)
    # ------------------------------------------------------------------
    g1_ok = (
        observed_exp_sha == EXPECTATIONS_SHA256
        and ancestor_proc.returncode == 0
        and head_commit != EXPECTATIONS_COMMIT
    )

    g2_failures = 0
    g3_failures = 0
    g4_failures = 0
    g5_failures = 0
    for cell in all_cells.values():
        if len(cell["steps"]) != 3 or cell["totals"]["ttft_ps"] <= 0:
            g4_failures += 1
        for part_key in ("ttft_attribution", "decode_attribution"):
            att = cell["totals"][part_key]
            med_key = "ttft_media" if part_key == "ttft_attribution" else "decode_media"
            med = cell["totals"][med_key]
            if att["total_ps"] != med["total_ps"] or att["kernel_ps"] != med["kernel_ps"]:
                g2_failures += 1
            if att["collective_ps"] != (
                med["nvlink_ps"]
                + med["fabric_ps"]
                + med["co_critical_ps"]
                + med["collective_base_ps"]
                + med["collective_floor_ps"]
                + med["collective_registration_ps"]
            ):
                g2_failures += 1
            if any(att[k] != 0 for k in ("kv_ps", "dma_ps", "nic_ps", "control_ps")):
                g3_failures += 1
        for step in cell["steps"]:
            if not step["quiescent"]:
                g4_failures += 1
            if (
                step["attribution"]["total_ps"] != step["step_latency_ps"]
                or step["media"]["total_ps"] != step["step_latency_ps"]
            ):
                g2_failures += 1
            loc = step["locality"]
            lengths = {
                len(loc["composed_phase_service_ps"]),
                len(loc["fabric_phase_service_ps"]),
                len(loc["local_phase_service_ps"]),
                len(loc["base_phase_latency_ps"]),
                len(loc["local_phase_medium"]),
            }
            nv_sum = sum(
                local_ps
                for local_ps, med in zip(
                    loc["local_phase_service_ps"],
                    loc["local_phase_medium"],
                    strict=True,
                )
                if med == "nvlink"
            )
            if len(lengths) != 1 or nv_sum != loc["nvlink_service_ps"]:
                g5_failures += 1

    far_remote = far_cells["all-remote-450"]
    g6_ok = (
        len(far_remote["stripped_steps"]) == 3
        and len(far_remote["stripped_totals"]) == 1
        and far_remote["stripped_totals"][0]["ttft_ps"] == far_remote["totals"]["ttft_ps"]
        and far_remote["stripped_totals"][0]["tpot_ps"] == far_remote["totals"]["tpot_ps"]
        and far_remote["stripped_totals"][0]["ttft_attribution"]
        == far_remote["totals"]["ttft_attribution"]
        and far_remote["stripped_totals"][0]["decode_attribution"]
        == far_remote["totals"]["decode_attribution"]
    )
    g7_ok = all(
        step["locality"]["backend_runs"] == 0
        and step["locality"]["fabric_directed_bytes"] == 0
        and step["media"]["fabric_ps"] == 0
        for name in ("all-local-450", "all-local-225")
        for step in far_cells[name]["steps"]
    )
    g8_ok = (not args.allow_dirty) and dirty_before == "" and dirty_after == ""

    fatal_guards = [
        {
            "id": "G1_expectations_sha256_and_freeze_ancestry_verified",
            "passed": g1_ok,
            "observed": {
                "expectations_sha256": observed_exp_sha,
                "ancestor_rc": ancestor_proc.returncode,
            },
        },
        {
            "id": "G2_all_intervals_and_steps_conserve_realized_latency_and_rollup",
            "passed": g2_failures == 0,
            "observed": {"failures": g2_failures, "cells_checked": len(all_cells)},
        },
        {
            "id": "G3_inactive_latency_buckets_are_identically_zero",
            "passed": g3_failures == 0,
            "observed": {"failures": g3_failures},
        },
        {
            "id": "G4_backend_quiescence_and_three_step_request_completion",
            "passed": g4_failures == 0,
            "observed": {"failures": g4_failures, "steps_checked": 3 * len(all_cells)},
        },
        {
            "id": "G5_per_artifact_medium_tuples_match_length_and_conserve_nvlink_service",
            "passed": g5_failures == 0,
            "observed": {"failures": g5_failures},
        },
        {
            "id": "G6_far_from_crossing_all_remote_legacy_stripped_byte_identity",
            "passed": g6_ok,
            "observed": {"stripped_steps": len(far_remote["stripped_steps"])},
        },
        {
            "id": "G7_far_from_crossing_all_local_cells_invoke_zero_backends",
            "passed": g7_ok,
            "observed": {"all_local_steps_checked": 6},
        },
        {
            "id": "G8_clean_worktree_and_no_writes_outside_output_dir",
            "passed": g8_ok,
            "observed": {
                "allow_dirty": args.allow_dirty,
                "git_status_clean": dirty_before == "" and dirty_after == "",
            },
        },
    ]

    # ------------------------------------------------------------------
    # Exact-oracle rows
    # ------------------------------------------------------------------
    e1_mismatches = 0
    for cell in all_cells.values():
        recomputed = _recompute_request_stdlib(cell)
        tot = cell["totals"]
        if (
            recomputed["ttft_ps"] != tot["ttft_ps"]
            or recomputed["tpot_ps"] != tot["tpot_ps"]
            or recomputed["token_count"] != tot["token_count"]
            or recomputed["ttft_media"] != tot["ttft_media"]
            or recomputed["decode_media"] != tot["decode_media"]
        ):
            e1_mismatches += 1
        for step, step_rec in zip(cell["steps"], recomputed["steps"], strict=True):
            if (
                step["crossing"]["owners"] != step_rec["owners"]
                or step["masked"]["nvlink_ps"] != step_rec["masked_nvlink_ps"]
                or step["masked"]["fabric_ps"] != step_rec["masked_fabric_ps"]
            ):
                e1_mismatches += 1

    far_expected = expectations["fixture"]["far_from_crossing_baseline"]["cells"]
    e2_mismatches: dict[str, Any] = {}
    for label, exp in far_expected.items():
        cell = far_cells[label]
        tot = cell["totals"]
        step0 = cell["steps"][0]
        ok = (
            tot["ttft_ps"] == exp["ttft_ps"]
            and tot["tpot_ps"] == exp["tpot_ps"]
            and tot["ttft_media"]["kernel_ps"] == exp["kernel_ps"]
            and tot["ttft_media"]["nvlink_ps"] == exp["nvlink_ps"]
            and tot["ttft_media"]["fabric_ps"] == exp["fabric_ps"]
            and tot["ttft_media"]["co_critical_ps"] == exp["co_critical_ps"]
            and step0["masked"]["nvlink_ps"] == exp["masked_nvlink_ps"]
            and all(s["crossing"]["near_crossing_count"] == 0 for s in cell["steps"])
        )
        if not ok:
            e2_mismatches[label] = tot

    closed_forms = expectations["closed_forms"]
    e3_observed: dict[str, Any] = {}
    e3_ok = True
    for label in ("fluid-aabb-nv25", "fluid-aabb-nv1875", "fluid-aabb-nv15"):
        cf = closed_forms[label]
        cell = near_cells[label]
        tot = cell["totals"]
        step0 = cell["steps"][0]
        e3_observed[label] = {
            "ttft_ps": tot["ttft_ps"],
            "tpot_ps": tot["tpot_ps"],
            "ttft_media": tot["ttft_media"],
            "step0_masked": step0["masked"],
            "dominance_ratio": step0["crossing"]["min_mixed_dominance_ratio"],
        }
        coll_locals = [
            lp
            for lp, med in zip(
                step0["locality"]["local_phase_service_ps"],
                step0["locality"]["local_phase_medium"],
                strict=True,
            )
            if med == "nvlink"
        ]
        coll_fabrics = [
            fp
            for fp, med in zip(
                step0["locality"]["fabric_phase_service_ps"],
                step0["locality"]["local_phase_medium"],
                strict=True,
            )
            if med == "nvlink"
        ]
        if not (
            coll_locals == [cf["local_per_collective_ps"]] * 8
            and coll_fabrics == [cf["fabric_per_collective_ps"]] * 8
            and tot["ttft_ps"] == cf["ttft_ps"]
            and tot["tpot_ps"] == cf["tpot_ps"]
            and tot["ttft_media"]["kernel_ps"] == cf["kernel_ps"]
            and tot["ttft_media"]["nvlink_ps"] == cf["nvlink_ps"]
            and tot["ttft_media"]["fabric_ps"] == cf["fabric_ps"]
            and tot["ttft_media"]["co_critical_ps"] == cf["co_critical_ps"]
            and step0["masked"]["nvlink_ps"] == cf["masked_nvlink_ps"]
            and step0["masked"]["fabric_ps"] == cf["masked_fabric_ps"]
        ):
            e3_ok = False

    lgs_cell = near_cells["loggopsim-noingress-aabb-nv25"]
    lgs_cf = closed_forms["loggopsim-noingress-aabb-nv25"]
    lgs_step0 = lgs_cell["steps"][0]
    lgs_coll_fab = [
        fp
        for fp, med in zip(
            lgs_step0["locality"]["fabric_phase_service_ps"],
            lgs_step0["locality"]["local_phase_medium"],
            strict=True,
        )
        if med == "nvlink"
    ]
    e4_ok = (
        lgs_coll_fab == [lgs_cf["dispatch_fabric_ps"], lgs_cf["combine_fabric_ps"]] * 4
        and lgs_cell["totals"]["ttft_ps"] == lgs_cf["ttft_ps"]
        and lgs_cell["totals"]["tpot_ps"] == lgs_cf["tpot_ps"]
        and lgs_cell["totals"]["ttft_media"]["nvlink_ps"] == lgs_cf["nvlink_ps"]
        and lgs_cell["totals"]["ttft_media"]["fabric_ps"] == lgs_cf["fabric_ps"]
        and lgs_step0["masked"]["nvlink_ps"] == lgs_cf["masked_nvlink_ps"]
        and lgs_step0["masked"]["fabric_ps"] == lgs_cf["masked_fabric_ps"]
        and len(lgs_cell["fan_in_stamps"]) == 24
        and sum(1 for s in lgs_cell["fan_in_stamps"] if s["fan_in_detected"]) == 12
    )

    aaab_cell = near_cells["fluid-aaab-nv25"]
    aaab_cf = closed_forms["fluid-aaab-nv25"]
    aaab_step0 = aaab_cell["steps"][0]
    aaab_coll_loc = [
        lp
        for lp, med in zip(
            aaab_step0["locality"]["local_phase_service_ps"],
            aaab_step0["locality"]["local_phase_medium"],
            strict=True,
        )
        if med == "nvlink"
    ]
    aaab_coll_fab = [
        fp
        for fp, med in zip(
            aaab_step0["locality"]["fabric_phase_service_ps"],
            aaab_step0["locality"]["local_phase_medium"],
            strict=True,
        )
        if med == "nvlink"
    ]
    e5_ok = (
        aaab_coll_loc == [aaab_cf["local_per_collective_ps"]] * 8
        and aaab_coll_fab == [aaab_cf["fabric_per_collective_ps"]] * 8
        and aaab_cell["totals"]["ttft_ps"] == aaab_cf["ttft_ps"]
        and aaab_cell["totals"]["tpot_ps"] == aaab_cf["tpot_ps"]
        and aaab_cell["totals"]["ttft_media"]["nvlink_ps"] == aaab_cf["nvlink_ps"]
        and aaab_cell["totals"]["ttft_media"]["fabric_ps"] == aaab_cf["fabric_ps"]
        and aaab_step0["masked"]["fabric_ps"] == aaab_cf["masked_fabric_ps"]
    )

    e6_ok = (
        near_cells["fluid-aabb-nv25"]["steps"][0]["crossing"]["min_mixed_dominance_ratio"]
        == "4/3"
        and near_cells["fluid-aabb-nv1875"]["steps"][0]["crossing"][
            "min_mixed_dominance_ratio"
        ]
        == "1/1"
        and near_cells["fluid-aabb-nv15"]["steps"][0]["crossing"][
            "min_mixed_dominance_ratio"
        ]
        == "5/4"
        and all(
            near_cells[name]["steps"][s]["crossing"]["near_crossing_count"] == 8
            and near_cells[name]["steps"][s]["crossing"]["mixed_media_count"] == 8
            for name in (
                "fluid-aabb-nv25",
                "fluid-aabb-nv1875",
                "fluid-aabb-nv15",
                "packet-aabb-nv25",
                "packet-aabb-nv1875",
                "packet-aabb-nv15",
                "loggopsim-noingress-aabb-nv25",
            )
            for s in range(NEAR_STEP_COUNT)
        )
    )

    exact_oracles = [
        {
            "id": "E1_stdlib_independent_recomputation_across_all_13_cells",
            "passed": e1_mismatches == 0,
            "observed": {"cells_verified": len(all_cells), "mismatches": e1_mismatches},
        },
        {
            "id": "E2_far_from_crossing_mixed_attribution_v1_five_cells_exact_to_zero_ps",
            "passed": len(e2_mismatches) == 0,
            "observed": {
                "mismatches": e2_mismatches,
                "mixed_450_min_dominance_ratio": far_cells["mixed-450"]["steps"][0][
                    "crossing"
                ]["min_mixed_dominance_ratio"],
                "mixed_225_min_dominance_ratio": far_cells["mixed-225"]["steps"][0][
                    "crossing"
                ]["min_mixed_dominance_ratio"],
            },
        },
        {
            "id": "E3_fluid_near_crossing_three_arm_closed_forms_exact",
            "passed": e3_ok,
            "observed": e3_observed,
        },
        {
            "id": "E4_ingress_blind_loggopsim_combine_undercharge_exact",
            "passed": e4_ok,
            "observed": {
                "collective_fabric_ps": lgs_coll_fab,
                "ttft_ps": lgs_cell["totals"]["ttft_ps"],
                "ttft_media": lgs_cell["totals"]["ttft_media"],
                "fan_in_detected_invocations": sum(
                    1 for s in lgs_cell["fan_in_stamps"] if s["fan_in_detected"]
                ),
            },
        },
        {
            "id": "E5_local_ingress_aaab_placement_closed_form_exact",
            "passed": e5_ok,
            "observed": {
                "local_per_collective_ps": aaab_coll_loc[0],
                "fabric_per_collective_ps": aaab_coll_fab[0],
                "ttft_ps": aaab_cell["totals"]["ttft_ps"],
                "masked_fabric_ps": aaab_step0["masked"]["fabric_ps"],
            },
        },
        {
            "id": "E6_inspect_step_crossing_exact_rational_ratios_and_counts",
            "passed": e6_ok,
            "observed": {
                "fluid_nv25_ratio": near_cells["fluid-aabb-nv25"]["steps"][0][
                    "crossing"
                ]["min_mixed_dominance_ratio"],
                "fluid_nv1875_ratio": near_cells["fluid-aabb-nv1875"]["steps"][0][
                    "crossing"
                ]["min_mixed_dominance_ratio"],
                "fluid_nv15_ratio": near_cells["fluid-aabb-nv15"]["steps"][0][
                    "crossing"
                ]["min_mixed_dominance_ratio"],
                "packet_nv1875_ratio": near_cells["packet-aabb-nv1875"]["steps"][0][
                    "crossing"
                ]["min_mixed_dominance_ratio"],
            },
        },
    ]

    # ------------------------------------------------------------------
    # Prospective behavioral instances
    # ------------------------------------------------------------------
    from simllm.backends import compare_step_ownership_flip

    flip_lgs_to_fluid = compare_step_ownership_flip(
        lgs_cell["_raw_results"][0],
        lgs_cell["_raw_localities"][0],
        near_cells["fluid-aabb-nv25"]["_raw_results"][0],
        near_cells["fluid-aabb-nv25"]["_raw_localities"][0],
    )
    flip_lgs_to_pkt = compare_step_ownership_flip(
        lgs_cell["_raw_results"][0],
        lgs_cell["_raw_localities"][0],
        near_cells["packet-aabb-nv25"]["_raw_results"][0],
        near_cells["packet-aabb-nv25"]["_raw_localities"][0],
    )
    b1_ok = (
        flip_lgs_to_fluid.flip_counts_by_pair == (("nvlink", "fabric", 4),)
        and flip_lgs_to_pkt.flip_counts_by_pair == (("nvlink", "fabric", 4),)
        and lgs_cell["totals"]["ttft_media"]["nvlink_ps"] == 24_000_000
        and near_cells["fluid-aabb-nv25"]["totals"]["ttft_media"]["nvlink_ps"] == 0
        and near_cells["packet-aabb-nv25"]["totals"]["ttft_media"]["nvlink_ps"] == 0
        and lgs_cell["totals"]["decode_media"]["nvlink_ps"] == 48_000_000
        and near_cells["fluid-aabb-nv25"]["totals"]["decode_media"]["nvlink_ps"] == 0
        and near_cells["packet-aabb-nv25"]["totals"]["decode_media"]["nvlink_ps"] == 0
    )

    flip_f25_to_f1875 = compare_step_ownership_flip(
        near_cells["fluid-aabb-nv25"]["_raw_results"][0],
        near_cells["fluid-aabb-nv25"]["_raw_localities"][0],
        near_cells["fluid-aabb-nv1875"]["_raw_results"][0],
        near_cells["fluid-aabb-nv1875"]["_raw_localities"][0],
    )
    flip_f1875_to_f15 = compare_step_ownership_flip(
        near_cells["fluid-aabb-nv1875"]["_raw_results"][0],
        near_cells["fluid-aabb-nv1875"]["_raw_localities"][0],
        near_cells["fluid-aabb-nv15"]["_raw_results"][0],
        near_cells["fluid-aabb-nv15"]["_raw_localities"][0],
    )
    b2_ok = (
        flip_f25_to_f1875.flip_counts_by_pair == (("fabric", "co-critical", 8),)
        and flip_f25_to_f1875.step_latency_delta_ps == 0
        and flip_f25_to_f1875.co_critical_ps_delta == 64_000_000
        and flip_f25_to_f1875.fabric_ps_delta == -64_000_000
        and flip_f1875_to_f15.flip_counts_by_pair == (("co-critical", "nvlink", 8),)
        and flip_f1875_to_f15.step_latency_delta_ps == 16_000_000
        and flip_f1875_to_f15.nvlink_ps_delta == 80_000_000
        and flip_f1875_to_f15.co_critical_ps_delta == -64_000_000
    )

    pkt1875 = near_cells["packet-aabb-nv1875"]
    pkt1875_fab = [
        fp
        for fp, med in zip(
            pkt1875["steps"][0]["locality"]["fabric_phase_service_ps"],
            pkt1875["steps"][0]["locality"]["local_phase_medium"],
            strict=True,
        )
        if med == "nvlink"
    ]
    flip_tie_break = compare_step_ownership_flip(
        near_cells["fluid-aabb-nv1875"]["_raw_results"][0],
        near_cells["fluid-aabb-nv1875"]["_raw_localities"][0],
        pkt1875["_raw_results"][0],
        pkt1875["_raw_localities"][0],
    )
    b3_ok = (
        all(8_000_000 < fp <= 9_000_000 for fp in pkt1875_fab)
        and flip_tie_break.flip_counts_by_pair == (("co-critical", "fabric", 8),)
        and pkt1875["totals"]["ttft_media"]["co_critical_ps"] == 0
        and pkt1875["steps"][0]["masked"]["nvlink_ps"] == 64_000_000
    )

    pkt15 = near_cells["packet-aabb-nv15"]
    flip_pkt_1875_to_15 = compare_step_ownership_flip(
        pkt1875["_raw_results"][0],
        pkt1875["_raw_localities"][0],
        pkt15["_raw_results"][0],
        pkt15["_raw_localities"][0],
    )
    b4_ok = (
        flip_pkt_1875_to_15.flip_counts_by_pair == (("fabric", "nvlink", 8),)
        and pkt15["totals"]["ttft_ps"] == 80_004_000
        and pkt15["totals"]["tpot_ps"] == "80004000"
        and pkt15["totals"]["ttft_media"]["nvlink_ps"] == 80_000_000
        and pkt15["totals"]["ttft_media"]["fabric_ps"] == 0
        and pkt15["steps"][0]["masked"]["fabric_ps"]
        > near_cells["fluid-aabb-nv15"]["steps"][0]["masked"]["fabric_ps"]
    )

    flip_aabb_to_aaab = compare_step_ownership_flip(
        near_cells["fluid-aabb-nv25"]["_raw_results"][0],
        near_cells["fluid-aabb-nv25"]["_raw_localities"][0],
        aaab_cell["_raw_results"][0],
        aaab_cell["_raw_localities"][0],
    )
    b5_ok = (
        flip_aabb_to_aaab.flip_counts_by_pair == (("fabric", "nvlink", 8),)
        and aaab_cell["totals"]["ttft_media"]["nvlink_ps"] == 96_000_000
        and aaab_cell["totals"]["ttft_media"]["fabric_ps"] == 0
    )

    b6_surpluses = {
        name: (
            near_cells[name]["steps"][0]["masked"]["nvlink_ps"]
            + near_cells[name]["steps"][0]["masked"]["fabric_ps"]
        )
        for name in (
            "fluid-aabb-nv25",
            "fluid-aabb-nv1875",
            "fluid-aabb-nv15",
            "packet-aabb-nv25",
            "packet-aabb-nv1875",
            "packet-aabb-nv15",
        )
    }
    b6_ok = (
        b6_surpluses["fluid-aabb-nv25"] == 48_000_000
        and b6_surpluses["fluid-aabb-nv1875"] == 0
        and b6_surpluses["fluid-aabb-nv15"] == 64_000_000
        and b6_surpluses["packet-aabb-nv25"] == 48_000_000
        and b6_surpluses["packet-aabb-nv1875"] == 64_000_000
        and b6_surpluses["packet-aabb-nv15"] > 64_000_000
        and all(
            near_cells[name]["totals"]["ttft_ps"]
            == near_cells[name]["totals"]["ttft_media"]["total_ps"]
            for name in b6_surpluses
        )
    )

    behavioral_instances = [
        {
            "id": "B1_ingress_aware_fabric_flips_combine_ownership_from_nvlink_to_fabric",
            "passed": b1_ok,
            "observed": {
                "loggopsim_ttft_nvlink_ps": lgs_cell["totals"]["ttft_media"]["nvlink_ps"],
                "fluid_ttft_nvlink_ps": near_cells["fluid-aabb-nv25"]["totals"][
                    "ttft_media"
                ]["nvlink_ps"],
                "packet_ttft_nvlink_ps": near_cells["packet-aabb-nv25"]["totals"][
                    "ttft_media"
                ]["nvlink_ps"],
                "fluid_flips": [list(p) for p in flip_lgs_to_fluid.flip_counts_by_pair],
                "packet_flips": [list(p) for p in flip_lgs_to_pkt.flip_counts_by_pair],
            },
        },
        {
            "id": "B2_fluid_nvlink_rate_ladder_flips_fabric_to_co_critical_to_nvlink",
            "passed": b2_ok,
            "observed": {
                "nv25_to_nv1875_flips": [
                    list(p) for p in flip_f25_to_f1875.flip_counts_by_pair
                ],
                "nv25_to_nv1875_latency_delta_ps": flip_f25_to_f1875.step_latency_delta_ps,
                "nv1875_to_nv15_flips": [
                    list(p) for p in flip_f1875_to_f15.flip_counts_by_pair
                ],
                "nv1875_to_nv15_latency_delta_ps": flip_f1875_to_f15.step_latency_delta_ps,
            },
        },
        {
            "id": "B3_packetized_headers_and_slots_break_fluid_tie_toward_fabric_at_nv1875",
            "passed": b3_ok,
            "observed": {
                "packet_nv1875_collective_fabric_ps": pkt1875_fab[0],
                "packet_nv1875_ttft_ps": pkt1875["totals"]["ttft_ps"],
                "tie_break_flips": [
                    list(p) for p in flip_tie_break.flip_counts_by_pair
                ],
            },
        },
        {
            "id": "B4_packetized_rnic_nn_flips_to_nvlink_and_masks_packetization_overhead_at_nv15",
            "passed": b4_ok,
            "observed": {
                "packet_nv15_ttft_ps": pkt15["totals"]["ttft_ps"],
                "fluid_nv15_ttft_ps": near_cells["fluid-aabb-nv15"]["totals"]["ttft_ps"],
                "packet_nv15_masked_fabric_ps": pkt15["steps"][0]["masked"]["fabric_ps"],
                "fluid_nv15_masked_fabric_ps": near_cells["fluid-aabb-nv15"]["steps"][
                    0
                ]["masked"]["fabric_ps"],
            },
        },
        {
            "id": "B5_node_consolidation_aabb_to_aaab_flips_ownership_via_matched_receiving_capacity",
            "passed": b5_ok,
            "observed": {
                "aabb_to_aaab_flips": [
                    list(p) for p in flip_aabb_to_aaab.flip_counts_by_pair
                ],
                "aaab_ttft_nvlink_ps": aaab_cell["totals"]["ttft_media"]["nvlink_ps"],
                "aaab_masked_fabric_ps": aaab_step0["masked"]["fabric_ps"],
            },
        },
        {
            "id": "B6_masked_service_non_additivity_across_crossing_boundary",
            "passed": b6_ok,
            "observed": {"masked_surplus_by_cell_ps": b6_surpluses},
        },
    ]

    guards_passed = sum(1 for g in fatal_guards if g["passed"])
    exact_passed = sum(1 for e in exact_oracles if e["passed"])
    beh_passed = sum(1 for b in behavioral_instances if b["passed"])
    ref_passed = sum(1 for r in refusal_controls if r["passed"])

    is_void = guards_passed != len(fatal_guards)
    all_scored_pass = (
        not is_void
        and exact_passed == len(exact_oracles)
        and beh_passed == len(behavioral_instances)
        and ref_passed == len(refusal_controls)
    )
    verdict = "VOID" if is_void else ("PASS" if all_scored_pass else "FAIL")

    serializable_near = {
        name: {k: v for k, v in cell.items() if not k.startswith("_raw_")}
        for name, cell in near_cells.items()
    }
    serializable_far = {
        name: {
            "totals": cell["totals"],
            "step0_crossing": cell["steps"][0]["crossing"],
            "step0_masked": cell["steps"][0]["masked"],
        }
        for name, cell in far_cells.items()
    }

    payload = {
        "schema": "simllm-study-results-v1",
        "study_id": "mixed_ownership_crossing_v1",
        "tasks": ["BACK-45"],
        "calibration_claim": False,
        "expectations_freeze_commit": EXPECTATIONS_COMMIT,
        "expectations_sha256": observed_exp_sha,
        "run_commit": head_commit,
        "void": is_void,
        "verdict": verdict,
        "summary": {
            "fatal_guards_held": f"{guards_passed}/{len(fatal_guards)}",
            "exact_oracles_passed": f"{exact_passed}/{len(exact_oracles)}",
            "prospective_behavioral_passed": f"{beh_passed}/{len(behavioral_instances)}",
            "refusal_controls_passed": f"{ref_passed}/{len(refusal_controls)}",
        },
        "fatal_guards": fatal_guards,
        "exact_oracles": exact_oracles,
        "prospective_behavioral_instances": behavioral_instances,
        "refusal_controls": refusal_controls,
        "near_crossing_cells": serializable_near,
        "far_from_crossing_baseline_cells": serializable_far,
    }

    results_path = out_dir / "results.json"
    results_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"VERDICT: {verdict} | "
        f"guards={guards_passed}/{len(fatal_guards)} | "
        f"exact={exact_passed}/{len(exact_oracles)} | "
        f"behavioral={beh_passed}/{len(behavioral_instances)} | "
        f"refusals={ref_passed}/{len(refusal_controls)}"
    )
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
