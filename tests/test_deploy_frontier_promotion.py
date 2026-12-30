# SPDX-FileCopyrightText: Copyright (c) 2026 Yifeng Wang
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for DEPLOY-8 Wave P-4 frontier promotion protocol."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from simllm.backends import SerialStepLowerer, SerialStepLowererConfig
from simllm.compute import ComputeProvider, DurationEstimate, ModelDims
from simllm.core import (
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CompletionReducer,
    KvPoolSpec,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    StepResult,
    VirtualClock,
)
from simllm.deploy import (
    DEPLOYMENT_PROMOTION_RECORD_SCHEMA,
    BudgetSpec,
    DeploymentCandidate,
    EnvelopeSpec,
    EstimatorInputs,
    FabricSpec,
    ModelRef,
    ModelWork,
    PoolSpec,
    PromotedExecutionRecord,
    PromotedFrontierPoint,
    PromotedSimulationRecord,
    ScanInputs,
    SlaSpec,
    SurrogateLoopConfig,
    SurrogateQueuePolicy,
    SurrogateRequest,
    SurrogateReserveMode,
    SurrogateServingLoop,
    WorkloadPoint,
    candidate_key,
    frontier_record_to_json,
    pareto_front,
    promote_frontier_point,
    promote_surrogate_loop,
    promotion_record_from_json,
    promotion_record_sha256,
    promotion_record_to_json,
    render_candidate_manifests,
    scan,
    scan_with_promotion,
    surrogate_loop_stamp,
)

ROOT = Path(__file__).parents[1]
STUDY_DIR = ROOT / "examples" / "deploy_frontier_promotion_v1"
EXPECTED_FROZEN_SHA256 = (
    "55c8205caf641b897d2d7dd21a0e00918f9131d1bb8657232442060b49368d50"
)


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class _BatchFormulaProvider(ComputeProvider):
    def estimate(self, kernel, gpu):
        tokens = int(dict(kernel.config).get("new_tokens", 1))
        return DurationEstimate(
            duration_ps=(20 + tokens) * 1_000_000,
            bound="memory",
        )


def _dims() -> ModelDims:
    return ModelDims(
        num_layers=2,
        hidden_size=4_096,
        intermediate_size=16_384,
        num_heads=32,
        num_kv_heads=8,
        head_size=128,
        vocab_size=32_768,
        dtype_bytes=2,
    )


def _candidate(
    cid: str,
    pools: tuple[PoolSpec, ...],
    *,
    inter_bps: int = 400_000_000_000,
    max_nodes: int | None = 4,
) -> DeploymentCandidate:
    return DeploymentCandidate(
        candidate_id=cid,
        model=ModelRef(
            framework="vllm",
            model_id="synthetic/deploy8-dense",
            inventory_sha256="b" * 64,
        ),
        pools=pools,
        fabric=FabricSpec(
            inter_node_bits_per_second=inter_bps,
            intra_node_bytes_per_second=450_000_000_000,
        ),
        workload=WorkloadPoint(
            arrival_rate_rps=64,
            prompt_tokens=64,
            output_tokens=16,
            kv_context_tokens=512,
        ),
        sla=SlaSpec(tpot_target_ps=None, ttft_target_ps=None),
        budget=BudgetSpec(max_gpus=32, max_nodes=max_nodes),
    )


def _scan_inputs() -> ScanInputs:
    envelopes = {
        "h200": EnvelopeSpec(
            device="h200",
            peak_flops_per_second=2_000_000_000_000_000,
            hbm_bytes_per_second=4_000_000_000_000,
            efficiency=1.0,
            source="deploy8-unit-envelope",
        )
    }

    def _resolve_est(cand: DeploymentCandidate, _batch: int) -> EstimatorInputs:
        dec_pool = next(
            p for p in cand.pools if p.role in {"decode", "combined"}
        )
        coll_bytes = 65_536 if dec_pool.gpus_per_engine in {8, 16} else 0
        return EstimatorInputs(
            model_work=ModelWork(
                kernel_name="decode_step",
                flops_per_batch_item=1_000_000_000,
                static_logical_hbm_bytes=80_000_000,
                dynamic_hbm_bytes_per_batch_item=4_000_000,
                logical_collective_bytes_per_gpu_per_batch_item=coll_bytes,
                inventory_sha256="b" * 64,
                source="deploy8-unit-work",
            ),
            envelopes=envelopes,
        )

    return ScanInputs(
        estimator_inputs=_resolve_est,
        static_rank_bytes_per_pool=lambda cand: {
            p.role: 20_000_000_000 for p in cand.pools
        },
        device_hbm_capacity_bytes={"h200": 141_000_000_000},
    )


def _decode_record(batch: int, step_index: int = 0) -> StepRecord:
    return StepRecord(
        step_index=step_index,
        virtual_time_ps=0,
        scheduled=[
            ScheduledRequest(
                f"req-{i}",
                RequestPhase.DECODE,
                num_new_tokens=1,
                context_length=64,
            )
            for i in range(batch)
        ],
        num_sampled=batch,
    )


def _coarse_runner(cand, point, manifests):
    key = candidate_key(cand)
    exec_recs = []
    sim_recs = []
    cursor = 0
    for pool_idx, pool_pack in enumerate(manifests.host_packing.pools):
        tp_ranks = tuple(range(cursor, cursor + pool_pack.gpus_per_engine))
        cursor += pool_pack.pool_gpus
        rec = _decode_record(point.batch_per_gpu, step_index=pool_idx)
        graph = SerialStepLowerer(
            SerialStepLowererConfig(
                dims=_dims(),
                tp_ranks=tp_ranks,
                provider=_BatchFormulaProvider(),
            )
        ).lower(rec)
        rt = CoarseDeviceRuntime(
            CoarseDeviceProfile(
                nvlink_rate_bps=cand.fabric.intra_node_bytes_per_second * 8,
                rnic_rate_bps=cand.fabric.inter_node_bits_per_second,
            )
        )
        exec_res = rt.execute(graph)
        assert rt.last_report is not None
        step_res = CompletionReducer(VirtualClock(rec.virtual_time_ps)).reduce(
            rec, graph, exec_res, rt.last_report
        )
        exec_recs.append(
            PromotedExecutionRecord(
                candidate_key=key,
                pool_role=pool_pack.role,
                engine_index=0,
                batch_per_gpu=point.batch_per_gpu,
                participant_global_ranks=tp_ranks,
                execution_graph=graph,
            )
        )
        sim_recs.append(
            PromotedSimulationRecord(
                candidate_key=key,
                execution_id=graph.execution_id,
                pool_role=pool_pack.role,
                batch_per_gpu=point.batch_per_gpu,
                authority="coarse-device-runtime",
                step_result=step_res,
                execution_result=exec_res,
                requires_physical_topology=True,
            )
        )
    return tuple(exec_recs), tuple(sim_recs)


def test_frozen_expectations_digest_and_locked_files() -> None:
    exp_path = STUDY_DIR / "expectations.json"
    assert _lf_sha256(exp_path) == EXPECTED_FROZEN_SHA256
    payload = json.loads(exp_path.read_text(encoding="utf-8"))
    assert payload["task_id"] == "DEPLOY-8"
    assert payload["calibration_claim"] is False
    for rel_path, expected_sha in payload["preserved_sha256"].items():
        assert _lf_sha256(ROOT / rel_path) == expected_sha


def test_promote_disabled_is_byte_identical_and_never_calls_runner() -> None:
    cands = (
        _candidate("tp8-1node", (PoolSpec("decode", 1, 8, 8, 1, 1, 1, "h200"),)),
        _candidate("tp16-2node", (PoolSpec("decode", 1, 16, 16, 1, 1, 1, "h200"),)),
    )
    inputs = _scan_inputs()
    called = False

    def _boom_runner(*_args):
        nonlocal called
        called = True
        raise AssertionError("runner must not run when promote=False")

    baseline = scan(cands, (1, 8), inputs)
    disabled, promoted = scan_with_promotion(
        cands, (1, 8), inputs, promote=False, runner=_boom_runner
    )
    assert not called
    assert promoted == ()
    assert frontier_record_to_json(disabled) == frontier_record_to_json(baseline)


def test_five_way_join_roundtrip_pareto_filter_and_disaggregated_isolation() -> None:
    c_tp8 = _candidate("tp8", (PoolSpec("decode", 1, 8, 8, 1, 1, 1, "h200"),))
    c_pd = _candidate(
        "p1tp4-d1tp8",
        (
            PoolSpec("prefill", 1, 4, 4, 1, 1, 1, "h200"),
            PoolSpec("decode", 1, 8, 8, 1, 1, 1, "h200"),
        ),
    )
    inputs = _scan_inputs()
    rec_all, prom_all = scan_with_promotion(
        (c_tp8, c_pd),
        (1, 8),
        inputs,
        promote=True,
        pareto_only=False,
        runner=_coarse_runner,
    )
    _rec_par, prom_par = scan_with_promotion(
        (c_tp8, c_pd),
        (1, 8),
        inputs,
        promote=True,
        pareto_only=True,
        runner=_coarse_runner,
    )
    assert len(prom_all) == 4
    all_pts = tuple(p for cf in rec_all.candidates for p in cf.points)
    assert [p.frontier_point for p in prom_par] == list(pareto_front(all_pts))

    sha_by_pt = {
        (p.candidate_key, p.frontier_point.batch_per_gpu): promotion_record_sha256(p)
        for p in prom_all
    }
    for item in prom_par:
        wire = promotion_record_to_json(item)
        assert wire["schema"] == DEPLOYMENT_PROMOTION_RECORD_SCHEMA
        restored = promotion_record_from_json(wire)
        assert promotion_record_sha256(restored) == promotion_record_sha256(item)
        assert (
            promotion_record_sha256(item)
            == sha_by_pt[(item.candidate_key, item.frontier_point.batch_per_gpu)]
        )
        assert item.estimate_to_simulation_step_ratio == Fraction(
            item.primary_decode_simulation.simulated_step_ps,
            item.frontier_point.step_ps,
        )

    pd_prom = next(p for p in prom_all if p.candidate.candidate_id == "p1tp4-d1tp8")
    assert [e.participant_global_ranks for e in pd_prom.executions] == [
        (0, 1, 2, 3),
        (4, 5, 6, 7, 8, 9, 10, 11),
    ]


def test_surrogate_loop_promotion_and_refusal_controls() -> None:
    c_tp4 = _candidate("tp4", (PoolSpec("decode", 1, 4, 4, 1, 1, 1, "h200"),))
    c_other = _candidate("tp2", (PoolSpec("decode", 1, 2, 2, 1, 1, 1, "h200"),))
    inputs = _scan_inputs()
    rec = scan((c_tp4, c_other), (1,), inputs)
    pt_tp4 = rec.candidates[0].points[0]
    pt_other = rec.candidates[1].points[0]
    manifests = render_candidate_manifests(c_tp4, gpus_per_node=8)

    loop_cfg = SurrogateLoopConfig(
        resolved_max_num_scheduled_tokens=16,
        max_num_seqs=4,
        enable_chunked_prefill=True,
        long_prefill_token_threshold=0,
        max_model_len=64,
        queue_policy=SurrogateQueuePolicy.FCFS,
        scheduler_block_size=16,
        num_kv_blocks=16,
        reserve_mode=SurrogateReserveMode.NONE,
        watermark=0.0,
        enable_prefix_caching=False,
    )
    stamp = surrogate_loop_stamp(pt_tp4.stamp)
    loop = SurrogateServingLoop(
        loop_cfg,
        (
            SurrogateRequest(
                request_id="r0",
                arrived_at_ps=0,
                prompt_token_ids=(1, 2, 3, 4),
                max_output_tokens=2,
            ),
        ),
        KvPoolSpec(
            pool_id="decode-kv",
            block_bytes=65_536,
            block_tokens=16,
            capacity_blocks=16,
        ),
        stamp=stamp,
    )
    graphs = []
    lowerer = SerialStepLowerer(
        SerialStepLowererConfig(
            dims=_dims(),
            tp_ranks=(0, 1, 2, 3),
            provider=_BatchFormulaProvider(),
        )
    )

    def _sink(step_rec: StepRecord) -> StepResult:
        graphs.append(lowerer.lower(step_rec))
        dur = 10_000_000
        return StepResult(
            step_index=step_rec.step_index,
            completed_at_ps=step_rec.virtual_time_ps + dur,
            step_latency_ps=dur,
        )

    loop_res = loop.run(step_sink=_sink)
    promoted_loop = promote_surrogate_loop(
        c_tp4,
        pt_tp4,
        loop_res,
        rendered_manifests=manifests,
        pool_role="decode",
        participant_global_ranks=(0, 1, 2, 3),
        execution_graphs=graphs,
    )
    assert len(promoted_loop.executions) == 3
    assert (
        promotion_record_sha256(
            promotion_record_from_json(promotion_record_to_json(promoted_loop))
        )
        == promotion_record_sha256(promoted_loop)
    )

    # R1: candidate_key mismatch
    with pytest.raises(ValueError, match="candidate_key"):
        promote_frontier_point(c_tp4, pt_other, inputs=inputs, runner=_coarse_runner)

    # R2: infeasible candidate under structural host packing (2 hosts > max_nodes=1)
    c_bad = _candidate(
        "too-many-nodes",
        (PoolSpec("decode", 1, 16, 16, 1, 1, 1, "h200"),),
        max_nodes=1,
    )
    pt_bad = scan((c_bad,), (1,), inputs).candidates[0].points[0]
    with pytest.raises(ValueError, match="cannot promote rejected candidate"):
        promote_frontier_point(
            c_bad,
            pt_bad,
            inputs=inputs,
            runner=_coarse_runner,
        )

    # R3: out-of-pool rank
    valid_prom = promote_frontier_point(
        c_tp4, pt_tp4, inputs=inputs, runner=_coarse_runner
    )
    bad_graph = SerialStepLowerer(
        SerialStepLowererConfig(
            dims=_dims(),
            tp_ranks=(0, 1, 2, 7),
            provider=_BatchFormulaProvider(),
        )
    ).lower(_decode_record(1))
    with pytest.raises(ValueError, match="cross outside role"):
        PromotedFrontierPoint(
            candidate=c_tp4,
            frontier_point=pt_tp4,
            estimate_stamp=pt_tp4.stamp,
            rendered_manifests=manifests,
            executions=(
                PromotedExecutionRecord(
                    candidate_key=candidate_key(c_tp4),
                    pool_role="decode",
                    engine_index=0,
                    batch_per_gpu=1,
                    participant_global_ranks=(0, 1, 2, 7),
                    execution_graph=bad_graph,
                ),
            ),
            simulations=(
                replace(
                    valid_prom.simulations[0],
                    execution_id=bad_graph.execution_id,
                    execution_result=None,
                    execution_result_sha256=None,
                ),
            ),
        )

    # R7: tampered SHA-256 on wire
    wire = promotion_record_to_json(valid_prom)
    wire["simulations"][0]["step_result_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="digest disagrees"):
        promotion_record_from_json(wire)


def test_ps1_strict_pareto_pruning_at_100g() -> None:
    c_tp8_100 = _candidate(
        "tp8-100g",
        (PoolSpec("decode", 1, 8, 8, 1, 1, 1, "h200"),),
        inter_bps=100_000_000_000,
    )
    c_tp16_100 = _candidate(
        "tp16-100g",
        (PoolSpec("decode", 1, 16, 16, 1, 1, 1, "h200"),),
        inter_bps=100_000_000_000,
    )
    inputs = _scan_inputs()
    _, prom_all = scan_with_promotion(
        (c_tp8_100, c_tp16_100),
        (1, 8, 32),
        inputs,
        promote=True,
        pareto_only=False,
        runner=_coarse_runner,
    )
    _, prom_par = scan_with_promotion(
        (c_tp8_100, c_tp16_100),
        (1, 8, 32),
        inputs,
        promote=True,
        pareto_only=True,
        runner=_coarse_runner,
    )
    assert len(prom_all) == 6
    assert len(prom_par) == 5
    sha_all = {
        (p.candidate_key, p.frontier_point.batch_per_gpu): promotion_record_sha256(p)
        for p in prom_all
    }
    for p in prom_par:
        assert (
            promotion_record_sha256(p)
            == sha_all[(p.candidate_key, p.frontier_point.batch_per_gpu)]
        )

