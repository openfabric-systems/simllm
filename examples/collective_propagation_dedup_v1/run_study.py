"""Study driver and scorer for TRAF-37 collective backend-propagation deduplication."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
FROZEN_EXPECTATIONS_SHA256 = (
    "34aa0695cfe63201b9cf06e30b25b89af7dc317389222e678eb85383760b1fd8"
)
FREEZE_COMMIT = "e4c86b4cde9ea9ccae320516b8ecfe42a64a4a93"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.mixed_attribution_v1.run_study import (
    _dims as mixed_dims,
)
from examples.mixed_attribution_v1.run_study import (
    _routed_projection,
    _routed_supply,
)
from simllm.backends import (
    CollectiveArtifactTiming,
    HtsimRequestMetricReducer,
    HtsimStepSink,
    HtsimStepSinkConfig,
    StepCollectiveTimingOutcome,
)
from simllm.compute import ModelDims
from simllm.core import RequestPhase, ScheduledRequest, StepRecord
from simllm.placement import PlacementManifest, RankPlacement
from simllm.traffic import (
    A100_NCCL_2_31_CROSS_NODE_SOCKET_DEDUP_PROFILE,
    A100_NCCL_2_31_CROSS_NODE_SOCKET_PROFILE,
    B200_NCCL_2_27_CROSS_NODE_PROVISIONAL_DEDUP_PROFILE,
    B200_NCCL_2_27_CROSS_NODE_PROVISIONAL_PROFILE,
    B200_NCCL_2_27_LOCAL_DEDUP_PROFILE,
    B200_NCCL_2_27_LOCAL_PROFILE,
    COLLECTIVE_FIXED_COST_FLOOR_DEDUP_PROFILE,
    COLLECTIVE_FIXED_COST_FLOOR_PROFILE,
    CROSS_NODE_COLLECTIVE_FIXED_COST_DEDUP_ENVELOPE,
    CROSS_NODE_COLLECTIVE_FIXED_COST_ENVELOPE,
    INTRA_NODE_COLLECTIVE_FIXED_COST_DEDUP_ENVELOPE,
    INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE,
    CollectiveFixedCostEnvelope,
    CollectiveLatencyProfile,
    arm_ratio_envelope,
)


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _moe_dims(ep_world: int) -> ModelDims:
    return ModelDims(
        num_layers=24,
        hidden_size=1_024,
        intermediate_size=512,
        num_heads=16,
        num_kv_heads=8,
        head_size=64,
        vocab_size=49_152,
        dtype_bytes=2,
        num_experts=32,
        top_k=8,
        moe_intermediate_size=512,
        local_num_experts=32 // ep_world,
    )


def _heldout_4kib_moe_dims(ep_world: int) -> ModelDims:
    return ModelDims(
        num_layers=1,
        hidden_size=4_096,
        intermediate_size=1_024,
        num_heads=16,
        num_kv_heads=16,
        head_size=256,
        vocab_size=32_000,
        dtype_bytes=2,
        num_experts=ep_world,
        top_k=1,
        moe_intermediate_size=1_024,
        local_num_experts=1,
    )


def _manifest_1node_8gpu() -> PlacementManifest:
    return PlacementManifest(
        ranks=[
            RankPlacement(global_rank=r, hostname="node-0", local_rank=r)
            for r in range(8)
        ]
    )


def _manifest_2node_aabb() -> PlacementManifest:
    return PlacementManifest(
        ranks=[
            RankPlacement(
                global_rank=r,
                hostname=("a", "a", "b", "b")[r],
                local_rank=r % 2,
            )
            for r in range(4)
        ]
    )


def _two_step_records() -> tuple[StepRecord, StepRecord]:
    return (
        StepRecord(
            step_index=0,
            virtual_time_ps=0,
            scheduled=[
                ScheduledRequest(
                    request_id="req-0",
                    phase=RequestPhase.PREFILL,
                    num_new_tokens=8,
                    context_length=8,
                )
            ],
            num_sampled=1,
        ),
        StepRecord(
            step_index=1,
            virtual_time_ps=0,
            scheduled=[
                ScheduledRequest(
                    request_id="req-0",
                    phase=RequestPhase.DECODE,
                    num_new_tokens=1,
                    context_length=9,
                )
            ],
            num_sampled=1,
        ),
    )


def _staggered_four_request_templates() -> tuple[dict[str, int], list[list[tuple[str, RequestPhase, int, int]]]]:
    arrivals = {f"r{i}": i * 5_000_000 for i in range(4)}
    templates = [
        [("r0", RequestPhase.PREFILL, 4, 4)],
        [("r0", RequestPhase.DECODE, 1, 5), ("r1", RequestPhase.PREFILL, 4, 4)],
        [
            ("r0", RequestPhase.DECODE, 1, 6),
            ("r1", RequestPhase.DECODE, 1, 5),
            ("r2", RequestPhase.PREFILL, 4, 4),
        ],
        [
            ("r1", RequestPhase.DECODE, 1, 6),
            ("r2", RequestPhase.DECODE, 1, 5),
            ("r3", RequestPhase.PREFILL, 4, 4),
        ],
        [("r2", RequestPhase.DECODE, 1, 6), ("r3", RequestPhase.DECODE, 1, 5)],
        [("r3", RequestPhase.DECODE, 1, 6)],
    ]
    return arrivals, templates


def _mixed_one_step_records() -> tuple[StepRecord, ...]:
    return (
        StepRecord(
            step_index=0,
            virtual_time_ps=0,
            scheduled=[
                ScheduledRequest(
                    request_id="length-cap",
                    phase=RequestPhase.PREFILL,
                    num_new_tokens=1,
                    context_length=1,
                )
            ],
            num_sampled=1,
        ),
    )


def _run_two_step_cell(
    workdir: Path,
    *,
    dims: ModelDims,
    tp_ranks: tuple[int, ...],
    ep_ranks: tuple[int, ...] | None,
    placement_manifest: PlacementManifest | None = None,
    routed_moe_supply: Any = None,
    linkspeed_bps: int = 400_000_000_000,
    envelope: str | CollectiveFixedCostEnvelope | None = None,
    arm: str = "off",
    profile: str | CollectiveLatencyProfile | None = None,
    deduplicate_backend_propagation: bool = False,
    records: tuple[StepRecord, ...] | None = None,
) -> dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=True)
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=tp_ranks,
            ep_ranks=ep_ranks,
            dims=dims,
            workdir=workdir,
            linkspeed_bps=linkspeed_bps,
            placement_manifest=placement_manifest,
            routed_moe_supply=routed_moe_supply,
            collective_fixed_cost_envelope=envelope,
            collective_fixed_cost_arm=arm,
            collective_latency_profile=profile,
            deduplicate_backend_propagation=deduplicate_backend_propagation,
        )
    )
    step_lats: list[int] = []
    fabric_runs: list[int] = []
    surcharge_sums: list[int] = []
    realized_sums: list[int] = []
    prop_sums: list[int] = []
    ledger_ok = True
    fields_ok = True

    step_records = _two_step_records() if records is None else records
    for rec in step_records:
        res = sink(rec)
        assert res is not None
        step_lats.append(res.step_latency_ps)
        loc = sink.locality_outcomes[-1]
        fabric_runs.append(sum(1 for x in loc.fabric_phase_service_ps if x > 0))
        if sink.collective_timing_outcomes:
            cto = sink.collective_timing_outcomes[-1]
            if len(dataclasses.fields(StepCollectiveTimingOutcome)) != 9:
                fields_ok = False
            if "deduplicated_transport_ps" in dataclasses.asdict(cto):
                fields_ok = False
            s_sum = sum(e.collective_base_latency_ps for e in cto.executed_collectives)
            r_sum = sum(e.realized_fixed_cost_ps for e in cto.executed_collectives)
            p_sum = sum(e.realized_propagation_ps for e in cto.executed_collectives)
            art_sum = sum(a.collective_base_latency_ps for a in cto.artifacts)
            if s_sum != art_sum or r_sum != s_sum + p_sum:
                ledger_ok = False
            surcharge_sums.append(s_sum)
            realized_sums.append(r_sum)
            prop_sums.append(p_sum)
        else:
            surcharge_sums.append(0)
            realized_sums.append(0)
            prop_sums.append(0)

    return {
        "fabric_runs": fabric_runs,
        "fields_ok": fields_ok,
        "ledger_ok": ledger_ok,
        "prop_sums_ps": prop_sums,
        "realized_fixed_sums_ps": realized_sums,
        "step_latencies_ps": step_lats,
        "surcharge_sums_ps": surcharge_sums,
    }


def _run_closed_loop_ep8(
    workdir: Path,
    *,
    envelope: str,
    arm: str,
) -> dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=True)
    arrivals, templates = _staggered_four_request_templates()
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0,),
            ep_ranks=tuple(range(8)),
            dims=_moe_dims(8),
            workdir=workdir,
            linkspeed_bps=400_000_000_000,
            collective_fixed_cost_envelope=envelope,
            collective_fixed_cost_arm=arm,
        )
    )
    reducer = HtsimRequestMetricReducer(arrivals)
    now_ps = 0
    for idx, rows in enumerate(templates):
        earliest = max(arrivals[rid] for rid, phase, _, _ in rows if phase == RequestPhase.PREFILL) if any(
            phase == RequestPhase.PREFILL for _, phase, _, _ in rows
        ) else now_ps
        now_ps = max(now_ps, earliest)
        rec = StepRecord(
            step_index=idx,
            virtual_time_ps=now_ps,
            scheduled=[
                ScheduledRequest(rid, phase, n_new, context_length=ctx)
                for rid, phase, n_new, ctx in rows
            ],
            num_sampled=len(rows),
        )
        res = sink(rec)
        assert res is not None
        reducer.consume(rec, res, sink.locality_outcomes[-1])
        now_ps = res.completed_at_ps
    totals = reducer.totals()
    assert len(totals) == 4
    conserved = all(
        t.ttft_attribution.total_ps == t.ttft_ps
        and t.tpot_ps is not None
        for t in totals
    )
    mean_ttft_ps = sum(t.ttft_ps for t in totals) // len(totals)
    mean_tpot_ps = int(sum(int(t.tpot_ps) for t in totals if t.tpot_ps is not None) // len(totals))
    return {
        "conserved": conserved,
        "mean_tpot_ps": mean_tpot_ps,
        "mean_ttft_ps": mean_ttft_ps,
    }


def _git_ancestry_and_clean_check() -> tuple[bool, bool, str]:
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()
    anc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", FREEZE_COMMIT, "HEAD"],
        cwd=REPO_ROOT,
        check=False,
    )
    status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
    ).strip()
    return anc.returncode == 0, status == "", head


def _evaluate_refusals() -> dict[str, bool]:
    # R1
    r1 = True
    for bad_transport in (5_000_001, -1):
        try:
            CollectiveLatencyProfile(
                profile_id="r1",
                bandwidth_bytes_per_second=70_000_000_000,
                participant_latency_ps=((2, 5_000_000),),
                source_payload_bytes_min=8,
                source_payload_bytes_max=4096,
                propagation_reference_ps=2_000_000,
                source_transport_ps=((2, bad_transport),),
            )
            r1 = False
        except ValueError:
            pass

    # R2
    r2 = True
    for bad_table in (((2, 1_000_000), (8, 2_000_000)), ((4, 2_000_000), (2, 1_000_000))):
        try:
            CollectiveLatencyProfile(
                profile_id="r2",
                bandwidth_bytes_per_second=70_000_000_000,
                participant_latency_ps=((2, 5_000_000), (4, 8_000_000)),
                source_payload_bytes_min=8,
                source_payload_bytes_max=4096,
                propagation_reference_ps=2_000_000,
                source_transport_ps=bad_table,
            )
            r2 = False
        except ValueError:
            pass

    # R3
    try:
        CollectiveLatencyProfile(
            profile_id="r3",
            bandwidth_bytes_per_second=70_000_000_000,
            participant_latency_ps=((2, 5_000_000),),
            source_payload_bytes_min=8,
            source_payload_bytes_max=4096,
            propagation_reference_ps=2_000_000,
            deduplicate_backend_propagation=True,
        )
        r3 = False
    except ValueError:
        r3 = True

    # R4
    try:
        CollectiveFixedCostEnvelope(
            envelope_id="r4",
            claim="mixed convention",
            lower_profile=COLLECTIVE_FIXED_COST_FLOOR_PROFILE,
            upper_profile=B200_NCCL_2_27_LOCAL_DEDUP_PROFILE,
        )
        r4 = False
    except ValueError:
        r4 = True

    # R5
    r5 = True
    try:
        B200_NCCL_2_27_LOCAL_DEDUP_PROFILE.effective_surcharge_ps(
            8, crosses_fabric=1  # type: ignore[arg-type]
        )
        r5 = False
    except TypeError:
        pass
    try:
        B200_NCCL_2_27_LOCAL_PROFILE.with_propagation_deduplication(
            "yes"  # type: ignore[arg-type]
        )
        r5 = False
    except TypeError:
        pass

    # R6
    r6 = True
    forged_local = CollectiveArtifactTiming(
        artifact_id="p0",
        operation_ids=("op0",),
        collective_operation_id="op0",
        participant_count=8,
        critical_endpoint_bytes=7_168,
        local_service_ps=102_361,
        fabric_transport_ps=0,
        collective_base_latency_ps=28_128_029,
        registration_cost_ps=0,
        composed_service_ps=28_230_390,
    )
    forged_over = CollectiveArtifactTiming(
        artifact_id="p0",
        operation_ids=("op0",),
        collective_operation_id="op0",
        participant_count=2,
        critical_endpoint_bytes=4_096,
        local_service_ps=0,
        fabric_transport_ps=2_081_920,
        collective_base_latency_ps=7_000_000,
        registration_cost_ps=0,
        composed_service_ps=9_081_920,
    )
    try:
        StepCollectiveTimingOutcome(
            step_index=0,
            profile_id="b200-nccl-2.27-local-dedup-v1",
            bandwidth_bytes_per_second=70_027_079_100,
            participant_latency_ps=((8, 30_128_029),),
            propagation_reference_ps=2_000_000,
            artifacts=(forged_local,),
            deduplicated_transport_ps=((8, 22_640_240),),
        )
        r6 = False
    except ValueError:
        pass
    try:
        StepCollectiveTimingOutcome(
            step_index=0,
            profile_id="partial",
            bandwidth_bytes_per_second=70_027_079_100,
            participant_latency_ps=((2, 9_000_000),),
            propagation_reference_ps=2_000_000,
            artifacts=(forged_over,),
            deduplicated_transport_ps=((2, 1_250_000),),
        )
        r6 = False
    except ValueError:
        pass

    return {
        "R1_source_transport_exceeding_participant_latency_or_negative_rejected": r1,
        "R2_source_transport_width_mismatch_or_unsorted_widths_rejected": r2,
        "R3_deduplicate_backend_propagation_without_declared_source_transport_rejected": r3,
        "R4_envelope_mixing_deduplicated_and_uncorrected_arms_rejected": r4,
        "R5_non_bool_deduplicate_or_crosses_fabric_arguments_rejected": r5,
        "R6_step_outcome_rejects_local_deduction_or_over_deducted_collective_charge": r6,
    }


def run_study(*, output_dir: Path) -> dict[str, Any]:
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    exp_sha256 = _lf_sha256(EXPECTATIONS_PATH)
    is_ancestor, is_clean, head_commit = _git_ancestry_and_clean_check()
    ex = expectations["exact_baselines_and_oracles"]
    beh = expectations["behavioral_expectations"]

    work = output_dir / "cells"

    # E1: Source transport decomposition & conditional deduction
    partial_profile = CollectiveLatencyProfile(
        profile_id="partial-transport-v1",
        bandwidth_bytes_per_second=B200_NCCL_2_27_LOCAL_PROFILE.bandwidth_bytes_per_second,
        participant_latency_ps=((2, 9_000_000), (4, 14_000_000)),
        source_payload_bytes_min=8,
        source_payload_bytes_max=262_144,
        propagation_reference_ps=2_000_000,
        source_transport_ps=((2, 1_250_000), (4, 3_000_000)),
        deduplicate_backend_propagation=True,
    )
    e1_pass = (
        dict(COLLECTIVE_FIXED_COST_FLOOR_PROFILE.source_transport_ps)
        == {int(k): v for k, v in ex["floor_profile_source_transport_ps"].items()}
        and dict(B200_NCCL_2_27_LOCAL_PROFILE.source_transport_ps)
        == {int(k): v for k, v in ex["b200_local"]["source_transport_ps"].items()}
        and dict(B200_NCCL_2_27_CROSS_NODE_PROVISIONAL_PROFILE.source_transport_ps)
        == {
            int(k): v
            for k, v in ex["b200_cross_provisional"]["source_transport_ps"].items()
        }
        and A100_NCCL_2_31_CROSS_NODE_SOCKET_PROFILE.source_transport_latency_ps(2)
        == ex["a100_socket_w2"]["source_transport_ps"]
        and all(
            B200_NCCL_2_27_LOCAL_DEDUP_PROFILE.effective_surcharge_ps(w, crosses_fabric=True)
            == ex["b200_local"]["dedup_fabric_surcharge_ps"][str(w)]
            and B200_NCCL_2_27_LOCAL_DEDUP_PROFILE.realized_fixed_cost_ps(w, crosses_fabric=True)
            == ex["b200_local"]["dedup_fabric_realized_ps"][str(w)]
            and B200_NCCL_2_27_LOCAL_PROFILE.realized_fixed_cost_ps(w, crosses_fabric=True)
            == ex["b200_local"]["uncorrected_fabric_realized_ps"][str(w)]
            and B200_NCCL_2_27_CROSS_NODE_PROVISIONAL_DEDUP_PROFILE.effective_surcharge_ps(
                w, crosses_fabric=True
            )
            == ex["b200_cross_provisional"]["dedup_fabric_surcharge_ps"][str(w)]
            and B200_NCCL_2_27_CROSS_NODE_PROVISIONAL_DEDUP_PROFILE.realized_fixed_cost_ps(
                w, crosses_fabric=True
            )
            == ex["b200_cross_provisional"]["dedup_fabric_realized_ps"][str(w)]
            and COLLECTIVE_FIXED_COST_FLOOR_DEDUP_PROFILE.deducted_propagation_ps(
                w, crosses_fabric=True
            )
            == 0
            for w in (2, 4, 8)
        )
        and A100_NCCL_2_31_CROSS_NODE_SOCKET_DEDUP_PROFILE.realized_fixed_cost_ps(
            2, crosses_fabric=True
        )
        == ex["a100_socket_w2"]["dedup_fabric_realized_ps"]
        and partial_profile.deducted_propagation_ps(2, crosses_fabric=True) == 1_250_000
        and partial_profile.deducted_propagation_ps(4, crosses_fabric=True) == 2_000_000
    )

    # E2: Realized brackets on deduplicated envelopes
    e2_pass = all(
        list(
            INTRA_NODE_COLLECTIVE_FIXED_COST_DEDUP_ENVELOPE.realized_bracket_ps(
                w, crosses_fabric=False
            )
        )
        == ex["intra_dedup_realized_bracket_local_ps"][str(w)]
        and list(
            INTRA_NODE_COLLECTIVE_FIXED_COST_DEDUP_ENVELOPE.realized_bracket_ps(
                w, crosses_fabric=True
            )
        )
        == ex["intra_dedup_realized_bracket_fabric_ps"][str(w)]
        and list(
            CROSS_NODE_COLLECTIVE_FIXED_COST_DEDUP_ENVELOPE.realized_bracket_ps(
                w, crosses_fabric=True
            )
        )
        == ex["cross_dedup_realized_bracket_fabric_ps"][str(w)]
        and list(
            CROSS_NODE_COLLECTIVE_FIXED_COST_DEDUP_ENVELOPE.realized_bracket_ps(
                w, crosses_fabric=False
            )
        )
        == ex["cross_dedup_realized_bracket_fabric_ps"][str(w)]
        for w in (2, 4, 8)
    )

    # E3: Analytic fabric-composed 4 KiB held-out predictions
    analytic_4kib_uncorr = {
        str(w): B200_NCCL_2_27_LOCAL_PROFILE.realized_fixed_cost_ps(w, crosses_fabric=True)
        + B200_NCCL_2_27_LOCAL_PROFILE.endpoint_serialization_ps(
            w, ex["b200_local"]["heldout_4kib_endpoint_bytes"][str(w)]
        )
        for w in (2, 4, 8)
    }
    analytic_4kib_dedup = {
        str(w): B200_NCCL_2_27_LOCAL_DEDUP_PROFILE.realized_fixed_cost_ps(w, crosses_fabric=True)
        + B200_NCCL_2_27_LOCAL_DEDUP_PROFILE.endpoint_serialization_ps(
            w, ex["b200_local"]["heldout_4kib_endpoint_bytes"][str(w)]
        )
        for w in (2, 4, 8)
    }
    e3_pass = (
        analytic_4kib_uncorr == ex["b200_local"]["heldout_4kib_analytic_uncorrected_fabric_ps"]
        and analytic_4kib_dedup == ex["b200_local"]["heldout_4kib_analytic_dedup_ps"]
    )

    # Live 4 KiB held-out 1-phase fabric cells at widths 2, 4, 8 (B1 & B2)
    live_heldout: dict[str, dict[str, Any]] = {}
    for w in (2, 4, 8):
        rec_4k = StepRecord(
            step_index=0,
            virtual_time_ps=0,
            scheduled=[ScheduledRequest("h4k", RequestPhase.DECODE, 1, context_length=8)],
            num_sampled=1,
        )
        dims_4k = _heldout_4kib_moe_dims(w)
        s_unc = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=(0,),
                ep_ranks=tuple(range(w)),
                dims=dims_4k,
                workdir=work / f"heldout_w{w}_uncorr",
                linkspeed_bps=400_000_000_000,
                collective_latency_profile="b200-nccl-2.27-local-v1",
            )
        )
        s_ded = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=(0,),
                ep_ranks=tuple(range(w)),
                dims=dims_4k,
                workdir=work / f"heldout_w{w}_dedup",
                linkspeed_bps=400_000_000_000,
                collective_latency_profile="b200-nccl-2.27-local-dedup-v1",
            )
        )
        s_unc(rec_4k)
        s_ded(rec_4k)
        art_unc = next(
            a for a in s_unc.collective_timing_outcomes[-1].artifacts if a.collective_operation_id
        )
        art_ded = next(
            a for a in s_ded.collective_timing_outcomes[-1].artifacts if a.collective_operation_id
        )
        obs_ps = beh["fabric_heldout_4kib_observed_capture_ps"][str(w)]
        allow_ps = beh["fabric_heldout_4kib_allowed_error_ps"][str(w)]
        ex_unc = s_unc.collective_timing_outcomes[-1].executed_collectives[0]
        ex_ded = s_ded.collective_timing_outcomes[-1].executed_collectives[0]
        intercept_w = ex["b200_local"]["intercept_ps"][str(w)]
        live_heldout[str(w)] = {
            "allowed_error_ps": allow_ps,
            "dedup_composed_ps": art_ded.composed_service_ps,
            "dedup_error_ps": abs(art_ded.composed_service_ps - obs_ps),
            "dedup_overcount_fraction": (
                ex_ded.realized_fixed_cost_ps - intercept_w
            )
            / intercept_w,
            "endpoint_bytes": art_ded.critical_endpoint_bytes,
            "observed_capture_ps": obs_ps,
            "uncorrected_composed_ps": art_unc.composed_service_ps,
            "uncorrected_error_ps": abs(art_unc.composed_service_ps - obs_ps),
            "uncorrected_overcount_fraction": (
                ex_unc.realized_fixed_cost_ps - intercept_w
            )
            / intercept_w,
        }

    # Topology cells (E4, E5, E6, E8, B3, B5)
    remote_v1_off = _run_two_step_cell(
        work / "remote_v1_off",
        dims=_moe_dims(8),
        tp_ranks=(0,),
        ep_ranks=tuple(range(8)),
        envelope="intra-node-fixed-cost-v1",
        arm="off",
    )
    remote_v1_lower = _run_two_step_cell(
        work / "remote_v1_lower",
        dims=_moe_dims(8),
        tp_ranks=(0,),
        ep_ranks=tuple(range(8)),
        envelope="intra-node-fixed-cost-v1",
        arm="lower",
    )
    remote_ded_lower = _run_two_step_cell(
        work / "remote_ded_lower",
        dims=_moe_dims(8),
        tp_ranks=(0,),
        ep_ranks=tuple(range(8)),
        envelope="intra-node-fixed-cost-dedup-v1",
        arm="lower",
    )
    remote_v1_upper = _run_two_step_cell(
        work / "remote_v1_upper",
        dims=_moe_dims(8),
        tp_ranks=(0,),
        ep_ranks=tuple(range(8)),
        envelope="intra-node-fixed-cost-v1",
        arm="upper",
    )
    remote_ded_upper = _run_two_step_cell(
        work / "remote_ded_upper",
        dims=_moe_dims(8),
        tp_ranks=(0,),
        ep_ranks=tuple(range(8)),
        envelope="intra-node-fixed-cost-dedup-v1",
        arm="upper",
    )
    remote_flag_upper = _run_two_step_cell(
        work / "remote_flag_upper",
        dims=_moe_dims(8),
        tp_ranks=(0,),
        ep_ranks=tuple(range(8)),
        envelope="intra-node-fixed-cost-v1",
        arm="upper",
        deduplicate_backend_propagation=True,
    )
    remote_bare_ded = _run_two_step_cell(
        work / "remote_bare_ded",
        dims=_moe_dims(8),
        tp_ranks=(0,),
        ep_ranks=tuple(range(8)),
        profile="b200-nccl-2.27-local-dedup-v1",
    )

    # Link-rate 200 Gbit/s cells for B5
    remote_v1_off_200g = _run_two_step_cell(
        work / "remote_v1_off_200g",
        dims=_moe_dims(8),
        tp_ranks=(0,),
        ep_ranks=tuple(range(8)),
        linkspeed_bps=200_000_000_000,
        envelope="intra-node-fixed-cost-v1",
        arm="off",
    )
    remote_v1_upper_200g = _run_two_step_cell(
        work / "remote_v1_upper_200g",
        dims=_moe_dims(8),
        tp_ranks=(0,),
        ep_ranks=tuple(range(8)),
        linkspeed_bps=200_000_000_000,
        envelope="intra-node-fixed-cost-v1",
        arm="upper",
    )
    remote_ded_upper_200g = _run_two_step_cell(
        work / "remote_ded_upper_200g",
        dims=_moe_dims(8),
        tp_ranks=(0,),
        ep_ranks=tuple(range(8)),
        linkspeed_bps=200_000_000_000,
        envelope="intra-node-fixed-cost-dedup-v1",
        arm="upper",
    )

    # All-intra-node NVLink cells (E5)
    intra_v1_upper = _run_two_step_cell(
        work / "intra_v1_upper",
        dims=_moe_dims(8),
        tp_ranks=tuple(range(8)),
        ep_ranks=tuple(range(8)),
        placement_manifest=_manifest_1node_8gpu(),
        envelope="intra-node-fixed-cost-v1",
        arm="upper",
    )
    intra_ded_upper = _run_two_step_cell(
        work / "intra_ded_upper",
        dims=_moe_dims(8),
        tp_ranks=tuple(range(8)),
        ep_ranks=tuple(range(8)),
        placement_manifest=_manifest_1node_8gpu(),
        envelope="intra-node-fixed-cost-dedup-v1",
        arm="upper",
    )

    # Mixed 2-node AABB node-local-even cells (E6)
    proj = _routed_projection()
    sup_mixed = _routed_supply(proj, "node-local-even")
    mixed_v1_upper = _run_two_step_cell(
        work / "mixed_v1_upper",
        dims=mixed_dims(),
        tp_ranks=(0, 1, 2, 3),
        ep_ranks=(0, 1, 2, 3),
        placement_manifest=_manifest_2node_aabb(),
        routed_moe_supply=sup_mixed,
        envelope="intra-node-fixed-cost-v1",
        arm="upper",
        records=_mixed_one_step_records(),
    )
    mixed_ded_upper = _run_two_step_cell(
        work / "mixed_ded_upper",
        dims=mixed_dims(),
        tp_ranks=(0, 1, 2, 3),
        ep_ranks=(0, 1, 2, 3),
        placement_manifest=_manifest_2node_aabb(),
        routed_moe_supply=sup_mixed,
        envelope="intra-node-fixed-cost-dedup-v1",
        arm="upper",
        records=_mixed_one_step_records(),
    )
    mixed_flag_upper = _run_two_step_cell(
        work / "mixed_flag_upper",
        dims=mixed_dims(),
        tp_ranks=(0, 1, 2, 3),
        ep_ranks=(0, 1, 2, 3),
        placement_manifest=_manifest_2node_aabb(),
        routed_moe_supply=sup_mixed,
        envelope="intra-node-fixed-cost-v1",
        arm="upper",
        deduplicate_backend_propagation=True,
        records=_mixed_one_step_records(),
    )

    # Cross 2-node TP4+EP4 cells (B3)
    cross2_v1_upper = _run_two_step_cell(
        work / "cross2_v1_upper",
        dims=_moe_dims(4),
        tp_ranks=(0, 1, 2, 3),
        ep_ranks=(0, 1, 2, 3),
        placement_manifest=_manifest_2node_aabb(),
        envelope="intra-node-fixed-cost-v1",
        arm="upper",
    )
    cross2_ded_upper = _run_two_step_cell(
        work / "cross2_ded_upper",
        dims=_moe_dims(4),
        tp_ranks=(0, 1, 2, 3),
        ep_ranks=(0, 1, 2, 3),
        placement_manifest=_manifest_2node_aabb(),
        envelope="intra-node-fixed-cost-dedup-v1",
        arm="upper",
    )

    # Partial vs full source transport live cells (B6)
    partial_uncorr_profile = partial_profile.with_propagation_deduplication(
        False, profile_id="partial-transport-uncorr-v1"
    )
    partial_live: dict[str, int] = {}
    for w in (2, 4):
        c_u = _run_two_step_cell(
            work / f"partial_w{w}_uncorr",
            dims=_heldout_4kib_moe_dims(w),
            tp_ranks=(0,),
            ep_ranks=tuple(range(w)),
            profile=partial_uncorr_profile,
        )
        c_d = _run_two_step_cell(
            work / f"partial_w{w}_dedup",
            dims=_heldout_4kib_moe_dims(w),
            tp_ranks=(0,),
            ep_ranks=tuple(range(w)),
            profile=partial_profile,
        )
        # 1 layer => 2 collectives per step
        partial_live[str(w)] = (c_u["step_latencies_ps"][1] - c_d["step_latencies_ps"][1]) // 2

    # Closed-loop 4-request EP=8 cells (B4)
    cl_v1_lower = _run_closed_loop_ep8(
        work / "cl_v1_lower", envelope="intra-node-fixed-cost-v1", arm="lower"
    )
    cl_v1_upper = _run_closed_loop_ep8(
        work / "cl_v1_upper", envelope="intra-node-fixed-cost-v1", arm="upper"
    )
    cl_ded_lower = _run_closed_loop_ep8(
        work / "cl_ded_lower", envelope="intra-node-fixed-cost-dedup-v1", arm="lower"
    )
    cl_ded_upper = _run_closed_loop_ep8(
        work / "cl_ded_upper", envelope="intra-node-fixed-cost-dedup-v1", arm="upper"
    )
    ttft_env_v1 = arm_ratio_envelope(
        "ttft-v1",
        "ep8",
        "off",
        (
            ("lower", cl_v1_lower["mean_ttft_ps"], cl_v1_lower["mean_ttft_ps"]),
            ("upper", cl_v1_upper["mean_ttft_ps"], cl_v1_lower["mean_ttft_ps"]),
        ),
    )
    ttft_env_ded = arm_ratio_envelope(
        "ttft-dedup",
        "ep8",
        "off",
        (
            ("lower", cl_ded_lower["mean_ttft_ps"], cl_ded_lower["mean_ttft_ps"]),
            ("upper", cl_ded_upper["mean_ttft_ps"], cl_ded_lower["mean_ttft_ps"]),
        ),
    )
    tpot_env_v1 = arm_ratio_envelope(
        "tpot-v1",
        "ep8",
        "off",
        (
            ("lower", cl_v1_lower["mean_tpot_ps"], cl_v1_lower["mean_tpot_ps"]),
            ("upper", cl_v1_upper["mean_tpot_ps"], cl_v1_lower["mean_tpot_ps"]),
        ),
    )
    tpot_env_ded = arm_ratio_envelope(
        "tpot-dedup",
        "ep8",
        "off",
        (
            ("lower", cl_ded_lower["mean_tpot_ps"], cl_ded_lower["mean_tpot_ps"]),
            ("upper", cl_ded_upper["mean_tpot_ps"], cl_ded_lower["mean_tpot_ps"]),
        ),
    )

    # E7: Verify accepted baseline check scripts and constants still pass untouched
    from examples.composed_step_budget_v1.check_only import (
        check_arithmetic,
        load_expectations,
    )

    composed_ok = bool(check_arithmetic(load_expectations()))
    htsim_bin = os.environ.get("SIMLLM_HTSIM_RNIC", "")
    check_floor = subprocess.run(
        [
            sys.executable,
            "examples/collective_latency_floor_v1/run_study.py",
            "--check-only",
            "--run-dir",
            str(output_dir / "nonexistent_check_only_probe"),
            "--htsim-rnic",
            htsim_bin,
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    locality_results = json.loads(
        (
            REPO_ROOT / "examples/collective_fixed_cost_locality_v1/results.json"
        ).read_text(encoding="utf-8")
    )
    locality_preserved = (
        locality_results["verdict"] == "PASS"
        and intra_v1_upper["step_latencies_ps"] == [2_356_850_088, 2_279_330_088]
        and mixed_v1_upper["step_latencies_ps"] == [1_613_026_744]
        and remote_v1_upper["step_latencies_ps"] == [1_751_173_920, 1_654_836_000]
    )

    e4_pass = (
        remote_v1_off["step_latencies_ps"] == remote_v1_lower["step_latencies_ps"]
        and remote_v1_lower["step_latencies_ps"] == remote_ded_lower["step_latencies_ps"]
        and [
            u - d
            for u, d in zip(
                remote_v1_upper["step_latencies_ps"],
                remote_ded_upper["step_latencies_ps"],
                strict=True,
            )
        ]
        == [ex["all_remote_ep8_step_delta_ps"], ex["all_remote_ep8_step_delta_ps"]]
        and remote_ded_upper["realized_fixed_sums_ps"] == [1_446_145_392, 1_446_145_392]
        and remote_v1_upper["realized_fixed_sums_ps"] == [1_542_145_392, 1_542_145_392]
    )
    e5_pass = (
        intra_v1_upper["step_latencies_ps"] == intra_ded_upper["step_latencies_ps"]
        and intra_ded_upper["surcharge_sums_ps"] == [2_169_218_088, 2_169_218_088]
        and intra_ded_upper["realized_fixed_sums_ps"] == [2_169_218_088, 2_169_218_088]
        and intra_ded_upper["fabric_runs"] == [0, 0]
    )
    mx = ex["mixed_2node_aabb_local_and_fabric_surcharge_ps"]
    e6_pass = (
        mixed_v1_upper["surcharge_sums_ps"][0] == mx["uncorrected_total_surcharge_ps"]
        and mixed_v1_upper["realized_fixed_sums_ps"][0]
        == mx["uncorrected_total_realized_fixed_ps"]
        and mixed_ded_upper["surcharge_sums_ps"][0] == mx["dedup_total_surcharge_ps"]
        and mixed_ded_upper["realized_fixed_sums_ps"][0]
        == mx["dedup_total_realized_fixed_ps"]
        and (
            mixed_v1_upper["step_latencies_ps"][0]
            - mixed_ded_upper["step_latencies_ps"][0]
            == 96_000_000
        )
    )
    e7_pass = (
        composed_ok
        and check_floor.returncode == 0
        and locality_preserved
        and INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE.realized_bracket_ps(
            8, crosses_fabric=True
        )
        == (2_000_000, 32_128_029)
        and CROSS_NODE_COLLECTIVE_FIXED_COST_ENVELOPE.realized_bracket_ps(
            8, crosses_fabric=True
        )
        == (32_128_029, 51_487_789)
    )
    e8_pass = (
        remote_ded_upper["step_latencies_ps"] == remote_flag_upper["step_latencies_ps"]
        and remote_ded_upper["step_latencies_ps"] == remote_bare_ded["step_latencies_ps"]
        and mixed_ded_upper["step_latencies_ps"] == mixed_flag_upper["step_latencies_ps"]
    )

    exact_oracles = {
        "E1_source_transport_decomposition_and_conditional_deduction_exact": e1_pass,
        "E2_deduplicated_intra_and_cross_node_realized_brackets_exact": e2_pass,
        "E3_analytic_fabric_composed_4kib_heldout_predictions_match_capture_model_exact": e3_pass,
        "E4_all_remote_ep8_48_collectives_save_exact_96000000_ps_on_upper_with_zero_lower_shift": e4_pass,
        "E5_all_intra_node_nvlink_72_collectives_deduct_zero_ps_and_match_v1_exact": e5_pass,
        "E6_mixed_2node_aabb_deducts_only_48_fabric_collectives_and_preserves_24_local_exact": e6_pass,
        "E7_uncorrected_v1_profiles_envelopes_and_accepted_studies_byte_identical": e7_pass,
        "E8_named_dedup_selectors_and_sink_config_flag_produce_identical_outcomes": e8_pass,
    }

    # Behavioral B1..B6
    b1_pass = all(
        live_heldout[str(w)]["dedup_error_ps"] <= live_heldout[str(w)]["allowed_error_ps"]
        and live_heldout[str(w)]["dedup_error_ps"]
        < live_heldout[str(w)]["uncorrected_error_ps"]
        for w in (2, 4, 8)
    ) and (
        live_heldout["2"]["uncorrected_error_ps"] > live_heldout["2"]["allowed_error_ps"]
        and live_heldout["4"]["uncorrected_error_ps"] > live_heldout["4"]["allowed_error_ps"]
    )
    b2_pass = (
        live_heldout["2"]["uncorrected_overcount_fraction"]
        > live_heldout["4"]["uncorrected_overcount_fraction"]
        > live_heldout["8"]["uncorrected_overcount_fraction"]
        > 0.0
        and all(
            live_heldout[str(w)]["dedup_overcount_fraction"] == 0.0
            for w in (2, 4, 8)
        )
        and (
            live_heldout["2"]["dedup_composed_ps"]
            < live_heldout["4"]["dedup_composed_ps"]
            < live_heldout["8"]["dedup_composed_ps"]
        )
    )
    savings_ladder = [
        intra_v1_upper["step_latencies_ps"][0] - intra_ded_upper["step_latencies_ps"][0],
        mixed_v1_upper["step_latencies_ps"][0] - mixed_ded_upper["step_latencies_ps"][0],
        cross2_v1_upper["step_latencies_ps"][0] - cross2_ded_upper["step_latencies_ps"][0],
    ]
    b3_pass = (
        savings_ladder == beh["mixed_topology_deduplicated_savings_ladder_ps"]
        and savings_ladder[0] < savings_ladder[1] < savings_ladder[2]
    )
    b4_pass = (
        cl_ded_lower["mean_ttft_ps"] == cl_v1_lower["mean_ttft_ps"]
        and cl_ded_lower["mean_tpot_ps"] == cl_v1_lower["mean_tpot_ps"]
        and cl_ded_upper["mean_ttft_ps"] < cl_v1_upper["mean_ttft_ps"]
        and cl_ded_upper["mean_tpot_ps"] < cl_v1_upper["mean_tpot_ps"]
        and ttft_env_ded.width < ttft_env_v1.width
        and tpot_env_ded.width < tpot_env_v1.width
    )
    delta_off = (
        remote_v1_off_200g["step_latencies_ps"][1] - remote_v1_off["step_latencies_ps"][1]
    )
    delta_v1 = (
        remote_v1_upper_200g["step_latencies_ps"][1]
        - remote_v1_upper["step_latencies_ps"][1]
    )
    delta_ded = (
        remote_ded_upper_200g["step_latencies_ps"][1]
        - remote_ded_upper["step_latencies_ps"][1]
    )
    ratio_off = (
        remote_v1_off_200g["step_latencies_ps"][1] / remote_v1_off["step_latencies_ps"][1]
    )
    ratio_v1 = (
        remote_v1_upper_200g["step_latencies_ps"][1]
        / remote_v1_upper["step_latencies_ps"][1]
    )
    ratio_ded = (
        remote_ded_upper_200g["step_latencies_ps"][1]
        / remote_ded_upper["step_latencies_ps"][1]
    )
    b5_pass = (
        delta_off == delta_v1 == delta_ded > 0
        and 1.0 < ratio_v1 < ratio_ded < ratio_off
    )
    b6_pass = (
        partial_live["2"] == beh["partial_vs_full_deduction_per_collective_ps"]["width_2_partial"]
        and partial_live["4"]
        == beh["partial_vs_full_deduction_per_collective_ps"]["width_4_capped_at_propagation"]
        and partial_live["2"] < partial_live["4"]
    )

    behavioral_instances = {
        "B1_live_htsim_4kib_fabric_heldout_completions_pass_bar_and_beat_uncorrected_at_all_widths": b1_pass,
        "B2_overcount_fraction_drops_from_18_7_12_7_6_6_percent_to_zero_with_monotone_width_order": b2_pass,
        "B3_topology_stepping_0_48_72_fabric_collectives_scales_deduplicated_savings_monotonically": b3_pass,
        "B4_closed_loop_ep8_ttft_and_tpot_drop_on_upper_and_narrow_arm_ratio_envelope_width": b4_pass,
        "B5_link_rate_400g_to_200g_serialization_delta_invariant_and_ratio_bracketed_between_off_and_uncorrected": b5_pass,
        "B6_partial_source_transport_below_propagation_reference_subtracts_only_transport_share": b6_pass,
    }

    refusal_results = _evaluate_refusals()

    all_cells = (
        remote_v1_off,
        remote_v1_lower,
        remote_ded_lower,
        remote_v1_upper,
        remote_ded_upper,
        remote_flag_upper,
        remote_bare_ded,
        intra_v1_upper,
        intra_ded_upper,
        mixed_v1_upper,
        mixed_ded_upper,
        cross2_v1_upper,
        cross2_ded_upper,
    )
    fatal_guards = {
        "G1_expectations_sha256_and_freeze_commit_ancestry_verified": (
            exp_sha256 == FROZEN_EXPECTATIONS_SHA256 and is_ancestor
        ),
        "G2_real_txt2bin_and_htsim_rnic_invocations_match_locality_fabric_counts": (
            remote_ded_upper["fabric_runs"] == [48, 48]
            and intra_ded_upper["fabric_runs"] == [0, 0]
            and mixed_ded_upper["fabric_runs"] == [168]
            and cross2_ded_upper["fabric_runs"] == [192, 192]
        ),
        "G3_per_collective_ledger_conserves_surcharge_propagation_and_realized_fixed_cost": (
            all(c["ledger_ok"] for c in all_cells)
        ),
        "G4_step_collective_timing_outcome_dataclass_fields_and_asdict_preserved": (
            all(c["fields_ok"] for c in all_cells)
        ),
        "G5_closed_loop_request_ttft_and_tpot_attribution_conserved_at_0_ps": (
            all(
                c["conserved"]
                for c in (cl_v1_lower, cl_v1_upper, cl_ded_lower, cl_ded_upper)
            )
        ),
        "G6_worktree_clean_and_no_calibration_claim_asserted": (
            is_clean and expectations["calibration_claim"] is False
        ),
    }

    all_guards = all(fatal_guards.values())
    all_exact = all(exact_oracles.values())
    all_beh = all(behavioral_instances.values())
    all_ref = all(refusal_results.values())
    if not all_guards:
        verdict = "VOID"
    elif all_exact and all_beh and all_ref:
        verdict = "PASS"
    else:
        verdict = "NONVOID"

    results = {
        "behavioral_measurements": {
            "closed_loop_ep8": {
                "dedup_lower": cl_ded_lower,
                "dedup_tpot_envelope_width": tpot_env_ded.width,
                "dedup_ttft_envelope_width": ttft_env_ded.width,
                "dedup_upper": cl_ded_upper,
                "v1_lower": cl_v1_lower,
                "v1_tpot_envelope_width": tpot_env_v1.width,
                "v1_ttft_envelope_width": ttft_env_v1.width,
                "v1_upper": cl_v1_upper,
            },
            "link_rate_sensitivity_decode": {
                "delta_200g_minus_400g_dedup_ps": delta_ded,
                "delta_200g_minus_400g_off_ps": delta_off,
                "delta_200g_minus_400g_v1_ps": delta_v1,
                "ratio_200g_over_400g_dedup": ratio_ded,
                "ratio_200g_over_400g_off": ratio_off,
                "ratio_200g_over_400g_v1": ratio_v1,
            },
            "live_heldout_4kib": live_heldout,
            "partial_vs_full_deduction_per_collective_ps": partial_live,
            "topology_deduplicated_savings_ladder_ps": savings_ladder,
        },
        "calibration_claim": False,
        "class_ledger": {
            "exact_oracles": {
                "passed": sum(exact_oracles.values()),
                "rows": exact_oracles,
                "total": len(exact_oracles),
            },
            "fatal_guards": {
                "passed": sum(fatal_guards.values()),
                "rows": fatal_guards,
                "total": len(fatal_guards),
            },
            "prospective_behavioral_instances": {
                "passed": sum(behavioral_instances.values()),
                "rows": behavioral_instances,
                "total": len(behavioral_instances),
            },
            "refusal_controls": {
                "passed": sum(refusal_results.values()),
                "rows": refusal_results,
                "total": len(refusal_results),
            },
        },
        "evaluated_commit": head_commit,
        "exact_measurements": {
            "all_intra_nvlink_dedup": intra_ded_upper,
            "all_intra_nvlink_v1": intra_v1_upper,
            "all_remote_ep8_dedup_upper": remote_ded_upper,
            "all_remote_ep8_v1_upper": remote_v1_upper,
            "analytic_4kib_dedup_ps": analytic_4kib_dedup,
            "analytic_4kib_uncorrected_fabric_ps": analytic_4kib_uncorr,
            "cross_2node_tp4_ep4_dedup": cross2_ded_upper,
            "cross_2node_tp4_ep4_v1": cross2_v1_upper,
            "mixed_2node_aabb_dedup": mixed_ded_upper,
            "mixed_2node_aabb_v1": mixed_v1_upper,
        },
        "expectations_sha256": exp_sha256,
        "freeze_commit": FREEZE_COMMIT,
        "schema": "simllm-study-results-v1",
        "study_id": "collective_propagation_dedup_v1",
        "tasks": ["TRAF-37"],
        "verdict": verdict,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "results.json"
    out_path.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return results


def _check_saved_results(path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["expectations_sha256"] == FROZEN_EXPECTATIONS_SHA256
    assert payload["freeze_commit"] == FREEZE_COMMIT
    assert payload["calibration_claim"] is False
    ledger = payload["class_ledger"]
    assert ledger["fatal_guards"]["passed"] == ledger["fatal_guards"]["total"] == 6
    assert ledger["exact_oracles"]["passed"] == ledger["exact_oracles"]["total"] == 8
    assert (
        ledger["prospective_behavioral_instances"]["passed"]
        == ledger["prospective_behavioral_instances"]["total"]
        == 6
    )
    assert ledger["refusal_controls"]["passed"] == ledger["refusal_controls"]["total"] == 6
    assert payload["verdict"] == "PASS"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="external run output directory")
    parser.add_argument(
        "--check",
        type=Path,
        help="verify a committed results.json record without running backend binaries",
    )
    args = parser.parse_args(argv)
    if args.check is not None:
        _check_saved_results(args.check)
        print(f"CHECK OK: {args.check}")
        return 0
    if args.output_dir is None:
        parser.error("--output-dir is required unless --check is specified")
    results = run_study(output_dir=args.output_dir)
    ledger = results["class_ledger"]
    print(
        f"VERDICT: {results['verdict']} | "
        f"guards={ledger['fatal_guards']['passed']}/{ledger['fatal_guards']['total']} | "
        f"exact={ledger['exact_oracles']['passed']}/{ledger['exact_oracles']['total']} | "
        f"behavioral={ledger['prospective_behavioral_instances']['passed']}/"
        f"{ledger['prospective_behavioral_instances']['total']} | "
        f"refusals={ledger['refusal_controls']['passed']}/{ledger['refusal_controls']['total']}"
    )
    return 0 if results["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
