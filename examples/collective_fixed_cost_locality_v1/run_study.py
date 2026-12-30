"""TRAF-42 study: locality-aware collective fixed cost and per-collective evidence."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = STUDY_DIR.parents[1]
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
EXPECTATIONS_FREEZE_COMMIT = "ba2b03ca313ba712d5de51c5264f6b30d96738d6"
EXPECTATIONS_SHA256 = (
    "ae070a1f3f008f02da18cc061183d3ce56bca9ecacf8c16a91d511a980ddb09f"
)
ACCEPTED_ALL_REMOTE_STUDY = (
    REPOSITORY_ROOT / "examples/collective_fixed_cost_envelope_v1/run_study.py"
)
ACCEPTED_ALL_REMOTE_SUMMARY = (
    REPOSITORY_ROOT
    / "examples/collective_fixed_cost_envelope_v1/results-summary.json"
)
ACCEPTED_ALL_REMOTE_SHA256 = (
    "870eef3a0b5d11486911971afc1f52f9e46bc2d6bff613addaa0d22c78206ff6"
)

LINK_400G = 400_000_000_000
LINK_200G = 200_000_000_000


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _git_head(repo: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _is_ancestor(commit: str) -> bool:
    return (
        subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "merge-base", "--is-ancestor", commit, "HEAD"],
            check=False,
        ).returncode
        == 0
    )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _moe_dims(ep_world: int) -> Any:
    from simllm.compute import ModelDims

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


def _dense_dims() -> Any:
    from simllm.compute import ModelDims

    return ModelDims(
        num_layers=24,
        hidden_size=1_024,
        intermediate_size=2_048,
        num_heads=16,
        num_kv_heads=8,
        head_size=64,
        vocab_size=49_152,
        dtype_bytes=2,
    )


def _manifest_1node_8gpu() -> Any:
    from simllm.placement import PlacementManifest, RankPlacement

    return PlacementManifest(
        ranks=[
            RankPlacement(global_rank=r, hostname="node-0", local_rank=r)
            for r in range(8)
        ]
    )


def _manifest_2node_aabb() -> Any:
    from simllm.placement import PlacementManifest, RankPlacement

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


def _selection_kwargs(selection: str) -> dict[str, Any]:
    mapping: dict[str, dict[str, Any]] = {
        "default": {},
        "intra-off": {
            "collective_fixed_cost_envelope": "intra-node-fixed-cost-v1",
            "collective_fixed_cost_arm": "off",
        },
        "intra-lower": {
            "collective_fixed_cost_envelope": "intra-node-fixed-cost-v1",
            "collective_fixed_cost_arm": "lower",
        },
        "intra-upper": {
            "collective_fixed_cost_envelope": "intra-node-fixed-cost-v1",
            "collective_fixed_cost_arm": "upper",
        },
        "cross-lower": {
            "collective_fixed_cost_envelope": "cross-node-fixed-cost-provisional-v1",
            "collective_fixed_cost_arm": "lower",
        },
        "cross-upper": {
            "collective_fixed_cost_envelope": "cross-node-fixed-cost-provisional-v1",
            "collective_fixed_cost_arm": "upper",
        },
        "bare-b200-local": {
            "collective_latency_profile": "b200-nccl-2.27-local-v1",
        },
    }
    return dict(mapping[selection])


def _two_step_records() -> tuple[Any, ...]:
    from simllm.core import RequestPhase, ScheduledRequest, StepRecord

    return (
        StepRecord(
            step_index=0,
            virtual_time_ps=0,
            scheduled=[
                ScheduledRequest(
                    request_id="envelope",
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
                    request_id="envelope",
                    phase=RequestPhase.DECODE,
                    num_new_tokens=1,
                    context_length=9,
                )
            ],
            num_sampled=1,
        ),
    )


def _staggered_four_request_records() -> tuple[dict[str, int], list[Any]]:
    """Deterministic 4-request staggered closed-loop batch trajectory (prompt=4, gen=3)."""
    from simllm.core import RequestPhase

    # Request r0..r3 each need 1 prefill (4 tokens) + 2 decode steps (total 3 output tokens).
    # Arrivals at 0, 5_000_000, 10_000_000, 15_000_000 ps.
    arrivals = {f"r{i}": i * 5_000_000 for i in range(4)}
    templates = [
        # step 0: r0 prefill
        [("r0", RequestPhase.PREFILL, 4, 4)],
        # step 1: r0 decode 1, r1 prefill
        [("r0", RequestPhase.DECODE, 1, 5), ("r1", RequestPhase.PREFILL, 4, 4)],
        # step 2: r0 decode 2 (done), r1 decode 1, r2 prefill
        [
            ("r0", RequestPhase.DECODE, 1, 6),
            ("r1", RequestPhase.DECODE, 1, 5),
            ("r2", RequestPhase.PREFILL, 4, 4),
        ],
        # step 3: r1 decode 2 (done), r2 decode 1, r3 prefill
        [
            ("r1", RequestPhase.DECODE, 1, 6),
            ("r2", RequestPhase.DECODE, 1, 5),
            ("r3", RequestPhase.PREFILL, 4, 4),
        ],
        # step 4: r2 decode 2 (done), r3 decode 1
        [("r2", RequestPhase.DECODE, 1, 6), ("r3", RequestPhase.DECODE, 1, 5)],
        # step 5: r3 decode 2 (done)
        [("r3", RequestPhase.DECODE, 1, 6)],
    ]
    return arrivals, templates


def _topology_config(topology: str, model_kind: str) -> dict[str, Any]:
    if topology == "all_intra_nvlink":
        return {
            "dims": _moe_dims(8) if model_kind == "moe_reducing_ep" else _dense_dims(),
            "ep_ranks": tuple(range(8)) if model_kind == "moe_reducing_ep" else None,
            "placement_manifest": _manifest_1node_8gpu(),
            "tp_ranks": tuple(range(8)),
        }
    if topology == "mixed_aabb_node_local_even":
        from examples.mixed_attribution_v1.run_study import (
            _dims as mixed_dims,
        )
        from examples.mixed_attribution_v1.run_study import (
            _routed_projection,
            _routed_supply,
        )

        proj = _routed_projection()
        return {
            "dims": mixed_dims(),
            "ep_ranks": (0, 1, 2, 3),
            "placement_manifest": _manifest_2node_aabb(),
            "routed_moe_supply": _routed_supply(proj, "node-local-even"),
            "tp_ranks": (0, 1, 2, 3),
        }
    if topology == "cross_2node_tp4_ep4":
        return {
            "dims": _moe_dims(4) if model_kind == "moe_reducing_ep" else _dense_dims(),
            "ep_ranks": (0, 1, 2, 3) if model_kind == "moe_reducing_ep" else None,
            "placement_manifest": _manifest_2node_aabb(),
            "tp_ranks": (0, 1, 2, 3),
        }
    if topology == "all_remote_compat":
        return {
            "dims": _moe_dims(8),
            "ep_ranks": tuple(range(8)),
            "placement_manifest": None,
            "tp_ranks": (0,),
        }
    raise ValueError(f"unknown topology {topology!r}")


def _run_two_step_cell(
    output_dir: Path,
    *,
    cell_id: str,
    topology: str,
    model_kind: str,
    selection: str,
    link_bps: int = LINK_400G,
) -> dict[str, Any]:
    from simllm.backends import HtsimStepSink, HtsimStepSinkConfig, attribute_step_detail
    from simllm.core import RequestPhase, ScheduledRequest, StepRecord

    workdir = output_dir / "cells" / cell_id
    topo_kw = _topology_config(topology, model_kind)
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            workdir=workdir,
            linkspeed_bps=link_bps,
            **topo_kw,
            **_selection_kwargs(selection),
        )
    )
    records = (
        (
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
        if topology == "mixed_aabb_node_local_even"
        else _two_step_records()
    )
    virtual_time_ps = 0
    step_results = []
    conservation_ok = True
    for rec in records:
        rec.virtual_time_ps = virtual_time_ps
        res = sink(rec)
        if res is None:
            raise RuntimeError(f"cell {cell_id} returned None")
        loc = sink.locality_outcomes[-1]
        detail = attribute_step_detail(res, loc)
        if (
            detail.attribution.total_ps != res.step_latency_ps
            or detail.media.total_ps != res.step_latency_ps
            or res.completed_at_ps != virtual_time_ps + res.step_latency_ps
        ):
            conservation_ok = False
        step_results.append(res)
        virtual_time_ps = res.completed_at_ps

    goal_manifest = [
        {
            "bytes": p.stat().st_size,
            "name": p.name,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in sorted(workdir.glob("*.goal"))
    ]
    locality_records = [
        outcome.to_locality_record() for outcome in sink.collective_timing_outcomes
    ]
    raw_asdict_outcomes = [
        asdict(outcome) for outcome in sink.collective_timing_outcomes
    ]
    payload = {
        "backend_runs_per_step": [
            loc.backend_runs for loc in sink.locality_outcomes
        ],
        "cell_id": cell_id,
        "collective_timing_asdict": raw_asdict_outcomes,
        "collective_timing_locality_records": locality_records,
        "conservation_ok": conservation_ok,
        "goal_manifest": goal_manifest,
        "link_bps": link_bps,
        "locality_outcomes": [asdict(loc) for loc in sink.locality_outcomes],
        "model_kind": model_kind,
        "network_outcomes": [asdict(out) for out in sink.outcomes],
        "selection": selection,
        "step_latencies_ps": [r.step_latency_ps for r in step_results],
        "step_results": [asdict(r) for r in step_results],
        "topology": topology,
    }
    _write_json(workdir / "cell_summary.json", payload)
    return payload


def _run_closed_loop_cell(
    output_dir: Path,
    *,
    cell_id: str,
    topology: str,
    selection: str,
    link_bps: int = LINK_400G,
) -> dict[str, Any]:
    from simllm.backends import (
        HtsimRequestMetricReducer,
        HtsimStepSink,
        HtsimStepSinkConfig,
        attribute_step_detail,
    )
    from simllm.core import ScheduledRequest, StepRecord

    workdir = output_dir / "closed_loop" / cell_id
    topo_kw = _topology_config(topology, "moe_reducing_ep")
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            workdir=workdir,
            linkspeed_bps=link_bps,
            **topo_kw,
            **_selection_kwargs(selection),
        )
    )
    arrivals, templates = _staggered_four_request_records()
    reducer = HtsimRequestMetricReducer(arrivals)
    virtual_time_ps = 0
    conservation_ok = True
    step_latencies: list[int] = []

    for idx, items in enumerate(templates):
        # Ensure step cannot launch before every scheduled request has arrived
        earliest = max(arrivals[rid] for rid, _ph, _n, _c in items)
        virtual_time_ps = max(virtual_time_ps, earliest)
        rec = StepRecord(
            step_index=idx,
            virtual_time_ps=virtual_time_ps,
            scheduled=[
                ScheduledRequest(
                    request_id=rid,
                    phase=ph,
                    num_new_tokens=num_new,
                    context_length=ctx,
                )
                for rid, ph, num_new, ctx in items
            ],
            num_sampled=len(items),
        )
        res = sink(rec)
        if res is None:
            raise RuntimeError(f"closed-loop cell {cell_id} step {idx} returned None")
        loc = sink.locality_outcomes[-1]
        detail = attribute_step_detail(res, loc)
        intervals = reducer.consume(rec, res, loc)
        if (
            detail.attribution.total_ps != res.step_latency_ps
            or any(iv.attribution.total_ps != iv.latency_ps for iv in intervals)
        ):
            conservation_ok = False
        step_latencies.append(res.step_latency_ps)
        virtual_time_ps = res.completed_at_ps

    totals = {row.request_id: row for row in reducer.totals()}
    req_rows: dict[str, dict[str, Any]] = {}
    for rid in sorted(arrivals):
        row = totals[rid]
        if (
            row.tpot_ps is None
            or row.ttft_attribution.total_ps != row.ttft_ps
            or row.decode_attribution.total_ps
            != row.last_token_at_ps - row.first_token_at_ps
        ):
            conservation_ok = False
        req_rows[rid] = {
            "ttft_ps": row.ttft_ps,
            "tpot_ps_float": float(row.tpot_ps) if row.tpot_ps is not None else 0.0,
        }

    mean_ttft = sum(r["ttft_ps"] for r in req_rows.values()) / len(req_rows)
    mean_tpot = sum(r["tpot_ps_float"] for r in req_rows.values()) / len(req_rows)
    summary = {
        "backend_runs_per_step": [loc.backend_runs for loc in sink.locality_outcomes],
        "cell_id": cell_id,
        "conservation_ok": conservation_ok,
        "mean_tpot_ps": mean_tpot,
        "mean_ttft_ps": mean_ttft,
        "requests": req_rows,
        "selection": selection,
        "step_latencies_ps": step_latencies,
        "topology": topology,
    }
    _write_json(workdir / "summary.json", summary)
    return summary


def _evaluate_refusal_controls() -> list[dict[str, Any]]:
    from simllm.backends import (
        CollectiveArtifactTiming,
        ExecutedCollectiveFixedCost,
        StepCollectiveTimingOutcome,
    )
    from simllm.traffic import (
        B200_NCCL_2_27_LOCAL_PROFILE,
        COLLECTIVE_FIXED_COST_FLOOR_PROFILE,
        COLLECTIVE_PROPAGATION_REFERENCE_PS,
        INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE,
        CollectiveFixedCostEnvelope,
        CollectiveLatencyProvenance,
    )

    # R1: non-bool crosses_fabric rejected
    r1_ok = True
    for bad in (1, 0, "false", None):
        for fn in (
            lambda b=bad: B200_NCCL_2_27_LOCAL_PROFILE.realized_fixed_cost_ps(
                8, crosses_fabric=b  # type: ignore[arg-type]
            ),
            lambda b=bad: INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE.realized_bracket_ps(
                8, crosses_fabric=b  # type: ignore[arg-type]
            ),
        ):
            try:
                fn()
                r1_ok = False
            except TypeError:
                pass

    # R2: malformed captured_collectives or locality rejected on provenance
    r2_cases = [
        {"evidence_class": "provisional-transferred", "captured_collectives": (("all-reduce", "ring"),)},
        {"evidence_class": "calibrated", "captured_collectives": (("all-reduce",),)},  # type: ignore[dict-item]
        {"evidence_class": "calibrated", "captured_collectives": ((" ", "ring"),)},
        {"evidence_class": "calibrated", "captured_crosses_fabric": 1},  # type: ignore[dict-item]
    ]
    r2_ok = True
    for extra in r2_cases:
        try:
            CollectiveLatencyProvenance(
                source="src",
                locator="loc",
                transfer="tr",
                participant_latency_band_ps=((2, 1, 2),),
                **extra,  # type: ignore[arg-type]
            )
            r2_ok = False
        except (TypeError, ValueError):
            pass

    # R3: invalid operation/locality arguments rejected on evidence queries
    r3_ok = True
    for fn in (
        lambda: B200_NCCL_2_27_LOCAL_PROFILE.collective_evidence_class("", "ring", crosses_fabric=False),
        lambda: B200_NCCL_2_27_LOCAL_PROFILE.collective_evidence_class("all-reduce", " ", crosses_fabric=False),
        lambda: INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE.collective_evidence_class(
            "upper", collective="all-reduce", algorithm_hint="ring", crosses_fabric=1  # type: ignore[arg-type]
        ),
    ):
        try:
            fn()
            r3_ok = False
        except (TypeError, ValueError):
            pass

    # R4: inconsistent ExecutedCollectiveFixedCost rejected
    r4_ok = True
    for kwargs in (
        {
            "crosses_fabric": False,
            "collective_base_latency_ps": 10,
            "realized_propagation_ps": 2_000_000,
            "realized_fixed_cost_ps": 2_000_010,
        },
        {
            "crosses_fabric": True,
            "collective_base_latency_ps": 10,
            "realized_propagation_ps": 2_000_000,
            "realized_fixed_cost_ps": 999,
        },
        {
            "crosses_fabric": False,
            "collective_base_latency_ps": 0,
            "realized_propagation_ps": 0,
            "realized_fixed_cost_ps": 0,
            "evidence_class": "bogus",
        },
    ):
        base = {
            "collective_operation_id": "op-0",
            "collective": "all-reduce",
            "algorithm_hint": "ring",
            "participant_count": 8,
            "critical_endpoint_bytes": 2048,
            "realized_bracket_ps": None,
            "evidence_class": "calibrated",
        }
        base.update(kwargs)
        try:
            ExecutedCollectiveFixedCost(**base)  # type: ignore[arg-type]
            r4_ok = False
        except ValueError:
            pass

    # R5: StepCollectiveTimingOutcome rejects mismatched executed_collective_ledger
    art = CollectiveArtifactTiming(
        artifact_id="a0",
        operation_ids=("op-0",),
        collective_operation_id="op-0",
        participant_count=8,
        critical_endpoint_bytes=2048,
        local_service_ps=10_000,
        fabric_transport_ps=0,
        collective_base_latency_ps=30_128_029,
        composed_service_ps=30_138_029,
    )
    wrong_cross = ExecutedCollectiveFixedCost(
        collective_operation_id="op-0",
        collective="all-reduce",
        algorithm_hint="ring",
        participant_count=8,
        critical_endpoint_bytes=2048,
        crosses_fabric=True,
        collective_base_latency_ps=30_128_029,
        realized_propagation_ps=2_000_000,
        realized_fixed_cost_ps=32_128_029,
        realized_bracket_ps=None,
        evidence_class="transferred-at-use",
    )
    r5_ok = False
    try:
        StepCollectiveTimingOutcome(
            step_index=0,
            profile_id=B200_NCCL_2_27_LOCAL_PROFILE.profile_id,
            bandwidth_bytes_per_second=B200_NCCL_2_27_LOCAL_PROFILE.bandwidth_bytes_per_second,
            participant_latency_ps=B200_NCCL_2_27_LOCAL_PROFILE.participant_latency_ps,
            propagation_reference_ps=COLLECTIVE_PROPAGATION_REFERENCE_PS,
            artifacts=(art,),
            evidence_class="calibrated",
            executed_collective_ledger=(wrong_cross,),
        )
    except ValueError:
        r5_ok = True

    # R6: envelope point-of-use cannot upgrade to calibrated
    r6_ok = False
    try:
        CollectiveFixedCostEnvelope(
            envelope_id="bad-upgrade",
            claim="cannot upgrade",
            lower_profile=COLLECTIVE_FIXED_COST_FLOOR_PROFILE,
            upper_profile=B200_NCCL_2_27_LOCAL_PROFILE,
            applied_evidence_class=(("upper", "calibrated", "attempt upgrade"),),
        )
    except ValueError:
        r6_ok = True

    return [
        {"id": "R1", "name": "R1_non_bool_crosses_fabric_rejected_on_profile_and_envelope", "passed": r1_ok},
        {"id": "R2", "name": "R2_malformed_captured_collectives_or_locality_rejected_on_provenance", "passed": r2_ok},
        {"id": "R3", "name": "R3_invalid_operation_or_locality_arguments_rejected_on_evidence_queries", "passed": r3_ok},
        {"id": "R4", "name": "R4_inconsistent_executed_collective_fixed_cost_record_rejected", "passed": r4_ok},
        {"id": "R5", "name": "R5_step_outcome_rejects_mismatched_executed_collectives_ledger", "passed": r5_ok},
        {"id": "R6", "name": "R6_envelope_point_of_use_cannot_upgrade_to_calibrated", "passed": r6_ok},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--htsim-rnic", type=Path, required=True)
    parser.add_argument("--txt2bin", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(REPOSITORY_ROOT))
    if not args.output_dir.is_absolute():
        raise SystemExit("--output-dir must be an absolute path")
    if args.output_dir.resolve().is_relative_to(REPOSITORY_ROOT):
        raise SystemExit("--output-dir must reside outside the repository")
    if not args.htsim_rnic.is_file() or not os.access(args.htsim_rnic, os.X_OK):
        raise SystemExit(f"missing executable htsim_rnic: {args.htsim_rnic}")
    if not args.txt2bin.is_file() or not os.access(args.txt2bin, os.X_OK):
        raise SystemExit(f"missing executable txt2bin: {args.txt2bin}")

    os.environ["SIMLLM_HTSIM_RNIC"] = str(args.htsim_rnic)
    os.environ["SIMLLM_TXT2BIN"] = str(args.txt2bin)

    import simllm.backends.step_sink as step_sink_module
    from simllm.backends import (
        CollectiveArtifactTiming,
        StepCollectiveTimingOutcome,
    )
    from simllm.traffic import (
        A100_NCCL_2_31_CROSS_NODE_SOCKET_PROFILE,
        COLLECTIVE_PROPAGATION_REFERENCE_PS,
        CROSS_NODE_COLLECTIVE_FIXED_COST_ENVELOPE,
        INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE,
    )

    exp_sha = _lf_sha256(EXPECTATIONS_PATH)
    freeze_anc = _is_ancestor(EXPECTATIONS_FREEZE_COMMIT)
    g1_ok = exp_sha == EXPECTATIONS_SHA256 and freeze_anc

    # Execute two-step sweep cells
    cells: dict[str, dict[str, Any]] = {}
    two_step_specs = [
        ("intra_moe_default", "all_intra_nvlink", "moe_reducing_ep", "default", LINK_400G),
        ("intra_moe_off", "all_intra_nvlink", "moe_reducing_ep", "intra-off", LINK_400G),
        ("intra_moe_lower", "all_intra_nvlink", "moe_reducing_ep", "intra-lower", LINK_400G),
        ("intra_moe_upper", "all_intra_nvlink", "moe_reducing_ep", "intra-upper", LINK_400G),
        ("intra_moe_cross_lower", "all_intra_nvlink", "moe_reducing_ep", "cross-lower", LINK_400G),
        ("intra_moe_bare_b200", "all_intra_nvlink", "moe_reducing_ep", "bare-b200-local", LINK_400G),
        ("intra_dense_upper", "all_intra_nvlink", "dense_tp", "intra-upper", LINK_400G),
        ("mixed_moe_off", "mixed_aabb_node_local_even", "moe_reducing_ep", "intra-off", LINK_400G),
        ("mixed_moe_lower", "mixed_aabb_node_local_even", "moe_reducing_ep", "intra-lower", LINK_400G),
        ("mixed_moe_upper_400g", "mixed_aabb_node_local_even", "moe_reducing_ep", "intra-upper", LINK_400G),
        ("mixed_moe_upper_200g", "mixed_aabb_node_local_even", "moe_reducing_ep", "intra-upper", LINK_200G),
        ("mixed_moe_cross_lower", "mixed_aabb_node_local_even", "moe_reducing_ep", "cross-lower", LINK_400G),
        ("mixed_moe_bare_b200", "mixed_aabb_node_local_even", "moe_reducing_ep", "bare-b200-local", LINK_400G),
        ("cross_2node_moe_upper", "cross_2node_tp4_ep4", "moe_reducing_ep", "intra-upper", LINK_400G),
        ("remote_moe_default", "all_remote_compat", "moe_reducing_ep", "default", LINK_400G),
        ("remote_moe_off", "all_remote_compat", "moe_reducing_ep", "intra-off", LINK_400G),
        ("remote_moe_lower", "all_remote_compat", "moe_reducing_ep", "intra-lower", LINK_400G),
        ("remote_moe_upper", "all_remote_compat", "moe_reducing_ep", "intra-upper", LINK_400G),
        ("remote_moe_cross_lower", "all_remote_compat", "moe_reducing_ep", "cross-lower", LINK_400G),
        ("remote_moe_cross_upper", "all_remote_compat", "moe_reducing_ep", "cross-upper", LINK_400G),
        ("remote_moe_bare_b200", "all_remote_compat", "moe_reducing_ep", "bare-b200-local", LINK_400G),
    ]
    for cid, topo, mkind, sel, lbps in two_step_specs:
        cells[cid] = _run_two_step_cell(
            args.output_dir,
            cell_id=cid,
            topology=topo,
            model_kind=mkind,
            selection=sel,
            link_bps=lbps,
        )

    # Execute 4-request closed-loop cells
    closed_loop: dict[str, dict[str, Any]] = {}
    for topo in ("all_intra_nvlink", "cross_2node_tp4_ep4", "all_remote_compat"):
        for sel in ("intra-off", "intra-lower", "intra-upper", "cross-upper"):
            cid = f"cl_{topo}_{sel.replace('-', '_')}_400g"
            closed_loop[cid] = _run_closed_loop_cell(
                args.output_dir,
                cell_id=cid,
                topology=topo,
                selection=sel,
                link_bps=LINK_400G,
            )

    # Load accepted all-remote study for E8
    spec = importlib.util.spec_from_file_location("accepted_env_v1", ACCEPTED_ALL_REMOTE_STUDY)
    assert spec is not None and spec.loader is not None
    accepted_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(accepted_mod)
    accepted_mod.check_arithmetic(accepted_mod.load_expectations())
    accepted_summary = json.loads(ACCEPTED_ALL_REMOTE_SUMMARY.read_text(encoding="utf-8"))
    accepted_meas = accepted_summary["measured_step_latency_ps"]

    # Evaluate Exact Oracles E1..E12
    intra_env = INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE
    cross_env = CROSS_NODE_COLLECTIVE_FIXED_COST_ENVELOPE
    e1_obs = {
        "crosses_fabric_false": {
            str(w): list(intra_env.realized_bracket_ps(w, crosses_fabric=False))
            for w in (2, 4, 8)
        },
        "crosses_fabric_true": {
            str(w): list(intra_env.realized_bracket_ps(w, crosses_fabric=True))
            for w in (2, 4, 8)
        },
    }
    e1_ok = e1_obs == {
        "crosses_fabric_false": {"2": [0, 10722112], "4": [0, 15745167], "8": [0, 30128029]},
        "crosses_fabric_true": {"2": [2000000, 12722112], "4": [2000000, 17745167], "8": [2000000, 32128029]},
    }

    e2_obs = {
        "crosses_fabric_false": {
            str(w): list(cross_env.realized_bracket_ps(w, crosses_fabric=False))
            for w in (2, 4, 8)
        },
        "crosses_fabric_true": {
            str(w): list(cross_env.realized_bracket_ps(w, crosses_fabric=True))
            for w in (2, 4, 8)
        },
    }
    e2_ok = e2_obs == {
        "crosses_fabric_false": {"2": [10722112, 13487792], "4": [15745167, 24042207], "8": [30128029, 49487789]},
        "crosses_fabric_true": {"2": [12722112, 15487792], "4": [17745167, 26042207], "8": [32128029, 51487789]},
    }

    rec_e3 = cells["intra_moe_upper"]["collective_timing_locality_records"][0]
    e3_ok = (
        rec_e3["count_by_evidence_class"] == {"calibrated": 24, "transferred-at-use": 48}
        and rec_e3["surcharge_by_evidence_class_ps"] == {"calibrated": 723072696, "transferred-at-use": 1446145392}
        and rec_e3["realized_fixed_cost_by_evidence_class_ps"] == {"calibrated": 723072696, "transferred-at-use": 1446145392}
        and sum(r["realized_propagation_ps"] for r in rec_e3["executed_collectives"]) == 0
    )

    rec_e4 = cells["intra_dense_upper"]["collective_timing_locality_records"][0]
    e4_ok = (
        rec_e4["count_by_evidence_class"] == {"calibrated": 48}
        and rec_e4["surcharge_by_evidence_class_ps"] == {"calibrated": 1446145392}
        and sum(r["realized_propagation_ps"] for r in rec_e4["executed_collectives"]) == 0
    )

    rec_e5 = cells["intra_moe_lower"]["collective_timing_locality_records"][0]
    e5_ok = (
        rec_e5["count_by_evidence_class"] == {"structural-floor": 72}
        and rec_e5["realized_fixed_cost_by_evidence_class_ps"] == {"structural-floor": 0}
        and sum(r["realized_propagation_ps"] for r in rec_e5["executed_collectives"]) == 0
    )

    rec_e6 = cells["mixed_moe_upper_400g"]["collective_timing_locality_records"][0]
    e6_local_rows = [r for r in rec_e6["executed_collectives"] if not r["crosses_fabric"]]
    e6_fab_rows = [r for r in rec_e6["executed_collectives"] if r["crosses_fabric"]]
    e6_ok = (
        rec_e6["count_by_evidence_class"] == {"transferred-at-use": 72}
        and len(e6_local_rows) == 24
        and len(e6_fab_rows) == 48
        and sum(r["realized_fixed_cost_ps"] for r in e6_local_rows) == 377_884_008
        and sum(r["realized_fixed_cost_ps"] for r in e6_fab_rows) == 851_768_016
        and rec_e6["surcharge_by_evidence_class_ps"] == {"transferred-at-use": 1_133_652_024}
        and rec_e6["realized_fixed_cost_by_evidence_class_ps"] == {"transferred-at-use": 1_229_652_024}
    )

    rec_e7 = cells["cross_2node_moe_upper"]["collective_timing_locality_records"][0]
    e7_ok = (
        rec_e7["count_by_evidence_class"] == {"transferred-at-use": 72}
        and rec_e7["surcharge_by_evidence_class_ps"] == {"transferred-at-use": 1133652024}
        and rec_e7["realized_fixed_cost_by_evidence_class_ps"] == {"transferred-at-use": 1277652024}
    )

    e8_ok = (
        _lf_sha256(ACCEPTED_ALL_REMOTE_SUMMARY) == ACCEPTED_ALL_REMOTE_SHA256
        and cells["remote_moe_off"]["step_latencies_ps"] == [
            accepted_meas["ep8-prefill-400g-off"],
            accepted_meas["ep8-decode-400g-off"],
        ]
        and cells["remote_moe_lower"]["step_latencies_ps"] == [
            accepted_meas["ep8-prefill-400g-floor"],
            accepted_meas["ep8-decode-400g-floor"],
        ]
        and cells["remote_moe_upper"]["step_latencies_ps"] == [
            accepted_meas["ep8-prefill-400g-local"],
            accepted_meas["ep8-decode-400g-local"],
        ]
        and cells["remote_moe_cross_upper"]["step_latencies_ps"] == [
            accepted_meas["ep8-prefill-400g-cross"],
            accepted_meas["ep8-decode-400g-cross"],
        ]
        and all(
            sorted(row.keys())
            == [
                "arm",
                "artifacts",
                "bandwidth_bytes_per_second",
                "envelope_id",
                "evidence_class",
                "participant_latency_ps",
                "profile_id",
                "propagation_reference_ps",
                "step_index",
            ]
            for cid in ("remote_moe_lower", "remote_moe_upper", "remote_moe_cross_upper")
            for row in cells[cid]["collective_timing_asdict"]
        )
    )

    e9_ok = (
        cells["remote_moe_default"]["step_results"] == cells["remote_moe_off"]["step_results"]
        and cells["remote_moe_default"]["network_outcomes"] == cells["remote_moe_off"]["network_outcomes"]
        and cells["remote_moe_default"]["locality_outcomes"] == cells["remote_moe_off"]["locality_outcomes"]
        and cells["remote_moe_default"]["collective_timing_asdict"] == []
        and cells["remote_moe_off"]["collective_timing_asdict"] == []
        and cells["remote_moe_default"]["goal_manifest"] == cells["remote_moe_off"]["goal_manifest"]
        and cells["intra_moe_default"]["step_results"] == cells["intra_moe_off"]["step_results"]
    )

    a100 = A100_NCCL_2_31_CROSS_NODE_SOCKET_PROFILE
    e10_ok = (
        a100.collective_evidence_class("all-reduce", "ring", crosses_fabric=True) == "calibrated"
        and a100.realized_fixed_cost_ps(2, crosses_fabric=True) == 42_140_799
        and a100.collective_evidence_class("all-reduce", "ring", crosses_fabric=False) == "transferred-at-use"
        and a100.realized_fixed_cost_ps(2, crosses_fabric=False) == 40_140_799
        and a100.collective_evidence_class("all-to-allv", "pairwise", crosses_fabric=True) == "transferred-at-use"
    )

    def _strip_bracket(cell_dict: dict[str, Any]) -> list[tuple[str, str, int]]:
        return [
            (r["collective_operation_id"], r["evidence_class"], r["realized_fixed_cost_ps"])
            for r in cell_dict["collective_timing_locality_records"][0]["executed_collectives"]
        ]

    e11_ok = (
        _strip_bracket(cells["intra_moe_upper"])
        == _strip_bracket(cells["intra_moe_cross_lower"])
        == _strip_bracket(cells["intra_moe_bare_b200"])
        and _strip_bracket(cells["mixed_moe_upper_400g"])
        == _strip_bracket(cells["mixed_moe_cross_lower"])
        == _strip_bracket(cells["mixed_moe_bare_b200"])
        and _strip_bracket(cells["remote_moe_upper"])
        == _strip_bracket(cells["remote_moe_cross_lower"])
        == _strip_bracket(cells["remote_moe_bare_b200"])
    )

    e12_ok = all(cl["conservation_ok"] for cl in closed_loop.values())

    exact_oracles = [
        {"id": "E1", "observed": e1_obs, "passed": e1_ok},
        {"id": "E2", "observed": e2_obs, "passed": e2_ok},
        {
            "id": "E3",
            "observed": {
                "counts": rec_e3["count_by_evidence_class"],
                "surcharge_ps": rec_e3["surcharge_by_evidence_class_ps"],
            },
            "passed": e3_ok,
        },
        {
            "id": "E4",
            "observed": {
                "counts": rec_e4["count_by_evidence_class"],
                "surcharge_ps": rec_e4["surcharge_by_evidence_class_ps"],
            },
            "passed": e4_ok,
        },
        {
            "id": "E5",
            "observed": {
                "counts": rec_e5["count_by_evidence_class"],
                "realized_fixed_cost_ps": rec_e5["realized_fixed_cost_by_evidence_class_ps"],
            },
            "passed": e5_ok,
        },
        {
            "id": "E6",
            "observed": {
                "counts": rec_e6["count_by_evidence_class"],
                "realized_fixed_cost_ps": rec_e6["realized_fixed_cost_by_evidence_class_ps"],
                "surcharge_ps": rec_e6["surcharge_by_evidence_class_ps"],
            },
            "passed": e6_ok,
        },
        {
            "id": "E7",
            "observed": {
                "counts": rec_e7["count_by_evidence_class"],
                "realized_fixed_cost_ps": rec_e7["realized_fixed_cost_by_evidence_class_ps"],
                "surcharge_ps": rec_e7["surcharge_by_evidence_class_ps"],
            },
            "passed": e7_ok,
        },
        {"id": "E8", "passed": e8_ok},
        {"id": "E9", "passed": e9_ok},
        {"id": "E10", "passed": e10_ok},
        {"id": "E11", "passed": e11_ok},
        {"id": "E12", "passed": e12_ok},
    ]

    # Behavioral instances B1..B6
    intra_off_per_coll = [
        loc["nvlink_service_ps"] / 72.0
        for loc in cells["intra_moe_off"]["locality_outcomes"]
    ]
    intra_low_per_coll = [
        loc["nvlink_service_ps"] / 72.0
        for loc in cells["intra_moe_lower"]["locality_outcomes"]
    ]
    remote_off_per_coll = [
        sum(loc["fabric_phase_service_ps"]) / 48.0
        for loc in cells["remote_moe_off"]["locality_outcomes"]
    ]
    b1_ok = (
        all(v < COLLECTIVE_PROPAGATION_REFERENCE_PS for v in intra_off_per_coll)
        and all(v < COLLECTIVE_PROPAGATION_REFERENCE_PS for v in intra_low_per_coll)
        and all(v > COLLECTIVE_PROPAGATION_REFERENCE_PS for v in remote_off_per_coll)
    )

    def _cl_pair(topo: str, sel: str) -> tuple[float, float]:
        row = closed_loop[f"cl_{topo}_{sel.replace('-', '_')}_400g"]
        return (row["mean_ttft_ps"], row["mean_tpot_ps"])

    intra_ttfts = [_cl_pair("all_intra_nvlink", s)[0] for s in ("intra-off", "intra-lower", "intra-upper", "cross-upper")]
    intra_tpots = [_cl_pair("all_intra_nvlink", s)[1] for s in ("intra-off", "intra-lower", "intra-upper", "cross-upper")]
    rem_ttfts = [_cl_pair("all_remote_compat", s)[0] for s in ("intra-off", "intra-lower", "intra-upper", "cross-upper")]
    rem_tpots = [_cl_pair("all_remote_compat", s)[1] for s in ("intra-off", "intra-lower", "intra-upper", "cross-upper")]
    b2_ok = (
        intra_ttfts[0] < intra_ttfts[1] < intra_ttfts[2] < intra_ttfts[3]
        and intra_tpots[0] < intra_tpots[1] < intra_tpots[2] < intra_tpots[3]
        and rem_ttfts[0] == rem_ttfts[1] < rem_ttfts[2] < rem_ttfts[3]
        and rem_tpots[0] == rem_tpots[1] < rem_tpots[2] < rem_tpots[3]
    )

    dense_trans_share = rec_e4["surcharge_by_evidence_class_ps"].get("transferred-at-use", 0) / sum(
        rec_e4["surcharge_by_evidence_class_ps"].values()
    )
    moe_trans_share = rec_e3["surcharge_by_evidence_class_ps"]["transferred-at-use"] / sum(
        rec_e3["surcharge_by_evidence_class_ps"].values()
    )
    b3_ok = dense_trans_share == 0.0 and abs(moe_trans_share - (2.0 / 3.0)) < 1e-12

    cal_counts = [
        rec_e3["count_by_evidence_class"].get("calibrated", 0),
        rec_e6["count_by_evidence_class"].get("calibrated", 0),
        rec_e7["count_by_evidence_class"].get("calibrated", 0),
    ]
    fab_counts = [
        sum(1 for r in rec_e3["executed_collectives"] if r["crosses_fabric"]),
        sum(1 for r in rec_e6["executed_collectives"] if r["crosses_fabric"]),
        sum(1 for r in rec_e7["executed_collectives"] if r["crosses_fabric"]),
    ]
    prop_sums = [
        sum(r["realized_propagation_ps"] for r in rec_e3["executed_collectives"]),
        sum(r["realized_propagation_ps"] for r in rec_e6["executed_collectives"]),
        sum(r["realized_propagation_ps"] for r in rec_e7["executed_collectives"]),
    ]
    b4_ok = (
        cal_counts == [24, 0, 0]
        and fab_counts == [0, 48, 72]
        and prop_sums == [0, 96_000_000, 144_000_000]
    )

    mix400_loc = cells["mixed_moe_upper_400g"]["locality_outcomes"][0]
    mix200_loc = cells["mixed_moe_upper_200g"]["locality_outcomes"][0]
    rec_mix200 = cells["mixed_moe_upper_200g"]["collective_timing_locality_records"][0]
    local_fixed_400 = sum(
        r["realized_fixed_cost_ps"] for r in rec_e6["executed_collectives"] if not r["crosses_fabric"]
    )
    local_fixed_200 = sum(
        r["realized_fixed_cost_ps"] for r in rec_mix200["executed_collectives"] if not r["crosses_fabric"]
    )
    b5_ok = (
        mix400_loc["nvlink_service_ps"] == mix200_loc["nvlink_service_ps"]
        and local_fixed_400 == local_fixed_200 == 377_884_008
        and sum(mix200_loc["fabric_phase_service_ps"]) > sum(mix400_loc["fabric_phase_service_ps"])
        and cells["mixed_moe_upper_200g"]["step_latencies_ps"][0] > cells["mixed_moe_upper_400g"]["step_latencies_ps"][0]
    )

    local_br = intra_env.realized_bracket_ps(8, crosses_fabric=False)
    pre_br = intra_env.realized_bracket_ps(8, crosses_fabric=True)
    cross_br = cross_env.realized_bracket_ps(8, crosses_fabric=True)
    ratio_pre = cross_br[1] / pre_br[1]
    ratio_corr = cross_br[1] / local_br[1]
    b6_ok = (
        local_br == (0, 30_128_029)
        and abs(ratio_pre - 1.602582) < 1e-5
        and abs(ratio_corr - 1.708966) < 1e-5
        and ratio_corr > ratio_pre
    )

    behavioral_results = [
        {
            "family": "BF1_realized_local_floor_and_arm_ordering",
            "id": "B1",
            "observed": {
                "intra_lower_per_collective_ps": [round(v, 2) for v in intra_low_per_coll],
                "intra_off_per_collective_ps": [round(v, 2) for v in intra_off_per_coll],
                "remote_off_per_collective_ps": [round(v, 2) for v in remote_off_per_coll],
            },
            "passed": b1_ok,
        },
        {
            "family": "BF1_realized_local_floor_and_arm_ordering",
            "id": "B2",
            "observed": {
                "all_intra_nvlink_mean_ttft_ps": intra_ttfts,
                "all_remote_compat_mean_ttft_ps": rem_ttfts,
            },
            "passed": b2_ok,
        },
        {
            "family": "BF2_per_collective_evidence_partition",
            "id": "B3",
            "observed": {
                "dense_transferred_share": dense_trans_share,
                "moe_transferred_share": round(moe_trans_share, 6),
            },
            "passed": b3_ok,
        },
        {
            "family": "BF2_per_collective_evidence_partition",
            "id": "B4",
            "observed": {
                "calibrated_counts": cal_counts,
                "fabric_crossing_counts": fab_counts,
                "realized_propagation_sums_ps": prop_sums,
            },
            "passed": b4_ok,
        },
        {
            "family": "BF3_bandwidth_sensitivity_under_mixed_locality",
            "id": "B5",
            "observed": {
                "local_realized_fixed_200g_ps": local_fixed_200,
                "local_realized_fixed_400g_ps": local_fixed_400,
                "nvlink_service_200g_ps": mix200_loc["nvlink_service_ps"],
                "nvlink_service_400g_ps": mix400_loc["nvlink_service_ps"],
                "step_latency_200g_ps": cells["mixed_moe_upper_200g"]["step_latencies_ps"][0],
                "step_latency_400g_ps": cells["mixed_moe_upper_400g"]["step_latencies_ps"][0],
            },
            "passed": b5_ok,
        },
        {
            "family": "BF3_bandwidth_sensitivity_under_mixed_locality",
            "id": "B6",
            "observed": {
                "corrected_upper_ratio": round(ratio_corr, 6),
                "local_realized_bracket_ps": list(local_br),
                "pre_traf42_upper_ratio": round(ratio_pre, 6),
            },
            "passed": b6_ok,
        },
    ]

    refusal_controls = _evaluate_refusal_controls()

    # Fatal guards G1..G6
    g2_ok = (
        all(
            cells[cid]["backend_runs_per_step"] == [0, 0]
            for cid in cells
            if cells[cid]["topology"] == "all_intra_nvlink"
        )
        and all(
            cells[cid]["backend_runs_per_step"] == [168]
            for cid in cells
            if cells[cid]["topology"] == "mixed_aabb_node_local_even"
        )
        and all(
            cells[cid]["backend_runs_per_step"] == [48, 48]
            for cid in cells
            if cells[cid]["topology"] == "all_remote_compat"
        )
        and cells["cross_2node_moe_upper"]["backend_runs_per_step"] == [192, 192]
    )
    g3_ok = all(
        sum(r["collective_base_latency_ps"] for r in rec["executed_collectives"])
        == sum(loc["base_phase_latency_ps"])
        for c in cells.values()
        for rec, loc in zip(
            c["collective_timing_locality_records"],
            c["locality_outcomes"],
            strict=False,
        )
    )
    g4_ok = (
        tuple(f.name for f in fields(StepCollectiveTimingOutcome))
        == (
            "step_index",
            "profile_id",
            "bandwidth_bytes_per_second",
            "participant_latency_ps",
            "propagation_reference_ps",
            "artifacts",
            "envelope_id",
            "arm",
            "evidence_class",
        )
        and tuple(f.name for f in fields(CollectiveArtifactTiming))
        == (
            "artifact_id",
            "operation_ids",
            "collective_operation_id",
            "participant_count",
            "critical_endpoint_bytes",
            "local_service_ps",
            "fabric_transport_ps",
            "collective_base_latency_ps",
            "composed_service_ps",
            "registration_cost_ps",
        )
        and step_sink_module._DEFERRED_PUBLICATIONS
        == (
            "outcomes",
            "locality_outcomes",
            "collective_timing_outcomes",
            "collective_floor_timing_outcomes",
            "dependency_cross_check_reports",
            "collective_registration_outcomes",
            "packet_breakdowns",
            "bottleneck_reports",
            "session_evidence",
            "peer_evidence",
        )
    )
    g5_ok = all(c["conservation_ok"] for c in cells.values()) and all(
        cl["conservation_ok"] for cl in closed_loop.values()
    )
    repo_dirty = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    g6_ok = repo_dirty == ""

    fatal_guards = [
        {"id": "G1", "name": "G1_frozen_expectations_sha256_and_ancestor_verified", "passed": g1_ok},
        {"id": "G2", "name": "G2_real_htsim_rnic_and_txt2bin_executed_on_all_fabric_cells_and_zero_on_all_local", "passed": g2_ok},
        {"id": "G3", "name": "G3_bijective_per_collective_records_and_zero_ps_surcharge_sum_parity", "passed": g3_ok},
        {"id": "G4", "name": "G4_locked_asdict_dataclass_fields_and_deferred_publications_preserved", "passed": g4_ok},
        {"id": "G5", "name": "G5_zero_ps_step_and_request_ttft_tpot_conservation", "passed": g5_ok},
        {"id": "G6", "name": "G6_clean_worktree_and_no_writes_outside_output_dir", "passed": g6_ok},
    ]

    void = not all(g["passed"] for g in fatal_guards)
    all_passed = (
        not void
        and all(e["passed"] for e in exact_oracles)
        and all(b["passed"] for b in behavioral_results)
        and all(r["passed"] for r in refusal_controls)
    )
    evidence_classes = {
        "exact_oracles": {
            "passed": sum(1 for e in exact_oracles if e["passed"]),
            "total": len(exact_oracles),
        },
        "fatal_guards": {
            "passed": sum(1 for g in fatal_guards if g["passed"]),
            "total": len(fatal_guards),
        },
        "prospective_behavioral_instances": {
            "passed": sum(1 for b in behavioral_results if b["passed"]),
            "total": len(behavioral_results),
        },
        "refusal_controls": {
            "passed": sum(1 for r in refusal_controls if r["passed"]),
            "total": len(refusal_controls),
        },
    }
    payload = {
        "behavioral_results": behavioral_results,
        "calibration_claim": False,
        "chronology": {
            "expectations_freeze_commit": EXPECTATIONS_FREEZE_COMMIT,
            "expectations_sha256": exp_sha,
            "freeze_is_ancestor": freeze_anc,
            "run_commit": _git_head(REPOSITORY_ROOT),
        },
        "closed_loop_summaries": closed_loop,
        "evidence_classes": evidence_classes,
        "exact_oracles": exact_oracles,
        "fatal_guards": fatal_guards,
        "refusal_controls": refusal_controls,
        "schema": "simllm-study-results-v1",
        "study_id": "collective_fixed_cost_locality_v1",
        "tasks": ["TRAF-42"],
        "two_step_cell_latencies_ps": {
            cid: c["step_latencies_ps"] for cid, c in cells.items()
        },
        "verdict": "VOID" if void else ("PASS" if all_passed else "FAIL"),
        "void": void,
    }
    _write_json(args.output_dir / "results.json", payload)
    print(json.dumps(evidence_classes, indent=2, sort_keys=True))
    print("VERDICT:", payload["verdict"])


if __name__ == "__main__":
    main()
