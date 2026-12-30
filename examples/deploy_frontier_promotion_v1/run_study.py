# SPDX-FileCopyrightText: Copyright (c) 2026 Yifeng Wang
# SPDX-License-Identifier: Apache-2.0
"""Run or check the pre-registered DEPLOY-8 Wave P-4 frontier promotion study."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[1]
if os.fspath(REPO_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(REPO_ROOT))

from simllm.backends import (
    HtsimStepSink,
    HtsimStepSinkConfig,
    SerialStepLowerer,
    SerialStepLowererConfig,
)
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
    execution_graph_from_json,
    execution_result_from_json,
    step_result_from_json,
    validate_execution_graph,
)
from simllm.deploy import (
    DEPLOYMENT_PROMOTION_RECORD_SCHEMA,
    BudgetSpec,
    DeploymentCandidate,
    EnvelopeSpec,
    EstimatorClass,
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
from simllm.placement import DisaggregatedDeploymentManifests, RankMapper

EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
FREEZE_COMMIT = "d3d72563a30671a9aa7e3d2afc59626d05e44bac"
FREEZE_EXPECTATIONS_LF_SHA256 = (
    "55c8205caf641b897d2d7dd21a0e00918f9131d1bb8657232442060b49368d50"
)


class _BatchFormulaProvider(ComputeProvider):
    """Exact (20 + batch) us decode compute matching the frozen envelope."""

    def estimate(self, kernel, gpu):
        tokens = int(dict(kernel.config).get("new_tokens", 1))
        return DurationEstimate(
            duration_ps=(20 + tokens) * 1_000_000,
            bound="memory",
        )


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def _pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    ).encode("utf-8")


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _is_ancestor(older: str, newer: str) -> bool:
    return (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", older, newer],
            cwd=REPO_ROOT,
            check=False,
        ).returncode
        == 0
    )


def _configured_exec(env_name: str) -> Path:
    raw = os.environ.get(env_name)
    if not raw:
        raise RuntimeError(f"required environment variable {env_name} is unset")
    path = Path(raw)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise RuntimeError(f"{env_name} does not name an executable file")
    return path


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


def _make_candidate(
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
            source="deploy8-study-envelope",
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
                source="deploy8-study-work",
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


def _evaluate_worker(workdir: Path) -> dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=True)
    _configured_exec("SIMLLM_TXT2BIN")
    _configured_exec("SIMLLM_HTSIM_RNIC")
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    dims = _dims()
    inputs = _scan_inputs()

    all_quiescent = True
    all_contracts_valid = True
    sink_backend_runs: dict[str, int] = {}

    def _validate_promoted(prom: PromotedFrontierPoint) -> None:
        nonlocal all_contracts_valid
        wire = promotion_record_to_json(prom)
        if wire.get("schema") != DEPLOYMENT_PROMOTION_RECORD_SCHEMA:
            all_contracts_valid = False
        restored = promotion_record_from_json(wire)
        if promotion_record_sha256(restored) != promotion_record_sha256(prom):
            all_contracts_valid = False
        DisaggregatedDeploymentManifests(
            placement=restored.rendered_manifests.placement,
            fabric=restored.rendered_manifests.fabric,
        ).validate()
        RankMapper(
            restored.rendered_manifests.placement,
            mode=restored.rendered_manifests.fabric.goal_rank_mapping,
            fabric=restored.rendered_manifests.fabric,
        )
        for ex_w in wire["executions"]:
            validate_execution_graph(execution_graph_from_json(ex_w["execution_graph"]))
        for sim_w in wire["simulations"]:
            step_result_from_json(sim_w["step_result"])
            if sim_w["execution_result"] is not None:
                execution_result_from_json(sim_w["execution_result"])

    def _make_htsim_runner(profile: str, tag: str):
        def _runner(cand, point, manifests):
            nonlocal all_quiescent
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
                        dims=dims,
                        tp_ranks=tp_ranks,
                        provider=_BatchFormulaProvider(),
                    )
                ).lower(rec)
                run_dir = (
                    workdir
                    / f"{tag}-{cand.candidate_id}-b{point.batch_per_gpu}-{pool_pack.role}"
                )
                sink = HtsimStepSink(
                    HtsimStepSinkConfig(
                        profile=profile,
                        tp_ranks=tp_ranks,
                        dims=dims,
                        workdir=run_dir,
                        linkspeed_bps=cand.fabric.inter_node_bits_per_second,
                        provider=_BatchFormulaProvider(),
                        placement_manifest=manifests.placement,
                        fabric_manifest=manifests.fabric,
                        nvlink_bandwidth_bytes_per_second=(
                            cand.fabric.intra_node_bytes_per_second
                        ),
                    )
                )
                step_res = sink(rec)
                assert step_res is not None
                outcome = sink.outcomes[-1]
                if not outcome.quiescent:
                    all_quiescent = False
                loc = sink.locality_outcomes[-1]
                sink_backend_runs[
                    f"{tag}:{cand.candidate_id}:b{point.batch_per_gpu}:{pool_pack.role}"
                ] = loc.backend_runs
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
                        authority=f"htsim-step-sink:{profile}",
                        step_result=step_res,
                        requires_physical_topology=True,
                    )
                )
            return tuple(exec_recs), tuple(sim_recs)

        return _runner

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
                    dims=dims,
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

    # G2: promote=False planning-only byte-identical FrontierRecord and zero runner calls
    g2_cands = tuple(
        _make_candidate(f"tp{tp}-400g", (PoolSpec("decode", 1, tp, tp, 1, 1, 1, "h200"),))
        for tp in (2, 4, 8, 16)
    )
    runner_invoked_when_disabled = False

    def _forbidden_runner(*_args):
        nonlocal runner_invoked_when_disabled
        runner_invoked_when_disabled = True
        raise AssertionError("forbidden runner invoked when promote=False")

    base_frontier = scan(g2_cands, (1, 8, 32), inputs)
    disabled_frontier, disabled_promotions = scan_with_promotion(
        g2_cands,
        (1, 8, 32),
        inputs,
        promote=False,
        runner=_forbidden_runner,
    )
    g2_held = (
        not runner_invoked_when_disabled
        and disabled_promotions == ()
        and _canonical_json_bytes(frontier_record_to_json(base_frontier))
        == _canonical_json_bytes(frontier_record_to_json(disabled_frontier))
    )

    # G3: locked deploy files preserved
    g3_held = all(
        _lf_sha256(REPO_ROOT / rel) == sha
        for rel, sha in expectations["preserved_sha256"].items()
    )

    # Sweep 1: TP in {2, 4, 8, 16} at 400G, batch = 8 on packet rnic-nn (E1, B2)
    _, width_prom_nn = scan_with_promotion(
        g2_cands,
        (8,),
        inputs,
        promote=True,
        pareto_only=False,
        runner=_make_htsim_runner("rnic-nn", "w400-nn"),
    )
    for item in width_prom_nn:
        _validate_promoted(item)
    width_by_id = {p.candidate.candidate_id: p for p in width_prom_nn}
    e1_exp = expectations["exact_oracles"]["E1_intra_node_promoted_step_ps_b8"]
    e1_ok = (
        width_by_id["tp2-400g"].primary_decode_simulation.simulated_step_ps
        == e1_exp["tp2_step_ps"]
        and width_by_id["tp4-400g"].primary_decode_simulation.simulated_step_ps
        == e1_exp["tp4_step_ps"]
        and width_by_id["tp8-400g"].primary_decode_simulation.simulated_step_ps
        == e1_exp["tp8_step_ps"]
        and width_by_id["tp8-400g"].frontier_point.step_ps
        == e1_exp["tp8_estimate_step_ps"]
    )
    b2_ok = (
        width_by_id["tp2-400g"].primary_decode_simulation.simulated_step_ps
        < width_by_id["tp4-400g"].primary_decode_simulation.simulated_step_ps
        < width_by_id["tp8-400g"].primary_decode_simulation.simulated_step_ps
        < width_by_id["tp16-400g"].primary_decode_simulation.simulated_step_ps
    )

    # Sweep 2: inter_node_link_bps in {100G, 200G, 400G} for TP8 (1-host) and TP16 (2-host), batch = 8, fluid & nn
    tp8_rate_nn: dict[str, int] = {}
    tp8_backend_runs: dict[str, int] = {}
    tp16_fluid_by_rate: dict[str, int] = {}
    tp16_nn_by_rate: dict[str, int] = {}
    tp16_delta_by_rate: dict[str, int] = {}
    for bps in (100_000_000_000, 200_000_000_000, 400_000_000_000):
        c8 = _make_candidate(
            f"tp8-{bps // 1_000_000_000}g",
            (PoolSpec("decode", 1, 8, 8, 1, 1, 1, "h200"),),
            inter_bps=bps,
        )
        c16 = _make_candidate(
            f"tp16-{bps // 1_000_000_000}g",
            (PoolSpec("decode", 1, 16, 16, 1, 1, 1, "h200"),),
            inter_bps=bps,
        )
        _, p_fl = scan_with_promotion(
            (c8, c16),
            (8,),
            inputs,
            promote=True,
            pareto_only=False,
            runner=_make_htsim_runner("rnic-nn-fluid", f"rate-{bps}-fl"),
        )
        _, p_nn = scan_with_promotion(
            (c8, c16),
            (8,),
            inputs,
            promote=True,
            pareto_only=False,
            runner=_make_htsim_runner("rnic-nn", f"rate-{bps}-nn"),
        )
        for item in (*p_fl, *p_nn):
            _validate_promoted(item)
        k = str(bps)
        tp8_rate_nn[k] = p_nn[0].primary_decode_simulation.simulated_step_ps
        tp8_backend_runs[k] = sink_backend_runs[
            f"rate-{bps}-nn:{c8.candidate_id}:b8:decode"
        ]
        tp16_fluid_by_rate[k] = p_fl[1].primary_decode_simulation.simulated_step_ps
        tp16_nn_by_rate[k] = p_nn[1].primary_decode_simulation.simulated_step_ps
        tp16_delta_by_rate[k] = tp16_nn_by_rate[k] - tp16_fluid_by_rate[k]

    e2_ok = (
        tp16_fluid_by_rate
        == expectations["exact_oracles"]["E2_cross_node_tp16_b8_fluid_step_ps"]
    )
    e3_ok = (
        tp16_nn_by_rate
        == expectations["exact_oracles"]["E3_cross_node_tp16_b8_packet_nn_step_ps"]
    )
    e4_ok = (
        tp16_delta_by_rate
        == expectations["exact_oracles"]["E4_packet_minus_fluid_tp16_b8_delta_ps"]
    )
    b1_ok = (
        tp16_fluid_by_rate["100000000000"]
        > tp16_fluid_by_rate["200000000000"]
        > tp16_fluid_by_rate["400000000000"]
        and tp16_nn_by_rate["100000000000"]
        > tp16_nn_by_rate["200000000000"]
        > tp16_nn_by_rate["400000000000"]
        and set(tp8_rate_nn.values()) == {29_064_000}
        and set(tp8_backend_runs.values()) == {0}
    )
    b4_ok = (
        tp16_delta_by_rate["100000000000"]
        > tp16_delta_by_rate["200000000000"]
        > tp16_delta_by_rate["400000000000"]
        > 0
        and tp16_delta_by_rate["100000000000"]
        == 2 * tp16_delta_by_rate["200000000000"]
        and tp16_delta_by_rate["200000000000"]
        == 2 * tp16_delta_by_rate["400000000000"]
    )

    # Sweep 3: batch_per_gpu in {1, 8, 32} on TP8 and TP16 (400G packet rnic-nn) + pareto_only (B3, B5, E6)
    c_tp8_400 = _make_candidate(
        "batch-tp8-400g", (PoolSpec("decode", 1, 8, 8, 1, 1, 1, "h200"),)
    )
    c_tp16_400 = _make_candidate(
        "batch-tp16-400g", (PoolSpec("decode", 1, 16, 16, 1, 1, 1, "h200"),)
    )
    rec_all, prom_all = scan_with_promotion(
        (c_tp8_400, c_tp16_400),
        (1, 8, 32),
        inputs,
        promote=True,
        pareto_only=False,
        runner=_make_htsim_runner("rnic-nn", "batch-all"),
    )
    _, prom_par = scan_with_promotion(
        (c_tp8_400, c_tp16_400),
        (1, 8, 32),
        inputs,
        promote=True,
        pareto_only=True,
        runner=_make_htsim_runner("rnic-nn", "batch-par"),
    )
    for item in (*prom_all, *prom_par):
        _validate_promoted(item)

    by_cid_b = {
        (p.candidate.candidate_id, p.frontier_point.batch_per_gpu): p
        for p in prom_all
    }
    b3_ok = True
    batch_rows: dict[str, dict[str, Any]] = {}
    for cid in ("batch-tp8-400g", "batch-tp16-400g"):
        xs = [
            by_cid_b[(cid, b)].primary_decode_simulation.simulated_x_tokens_per_second_per_request
            for b in (1, 8, 32)
        ]
        ys = [
            by_cid_b[(cid, b)].primary_decode_simulation.simulated_y_tokens_per_second_per_gpu
            for b in (1, 8, 32)
        ]
        if not (xs[0] > xs[1] > xs[2] and ys[0] < ys[1] < ys[2]):
            b3_ok = False
        batch_rows[cid] = {
            str(b): {
                "simulated_step_ps": by_cid_b[(cid, b)].primary_decode_simulation.simulated_step_ps,
                "estimate_step_ps": by_cid_b[(cid, b)].frontier_point.step_ps,
            }
            for b in (1, 8, 32)
        }

    all_frontier_pts = tuple(
        pt for cf in rec_all.candidates if cf.accepted for pt in cf.points
    )
    expected_pareto_pts = pareto_front(all_frontier_pts)
    sha_lookup = {
        (p.candidate_key, p.frontier_point.batch_per_gpu): promotion_record_sha256(p)
        for p in prom_all
    }
    b5_ok = (
        tuple(p.frontier_point for p in prom_par) == expected_pareto_pts
        and len(prom_par) < len(prom_all)
        and all(
            promotion_record_sha256(p)
            == sha_lookup[(p.candidate_key, p.frontier_point.batch_per_gpu)]
            for p in prom_par
        )
    )

    # E6: exact rational coordinate and ratio conservation
    e6_exp = expectations["exact_oracles"][
        "E6_exact_rational_coordinate_and_ratio_conservation"
    ]
    p_tp8_b8 = by_cid_b[("batch-tp8-400g", 8)]
    p_tp16_b8 = by_cid_b[("batch-tp16-400g", 8)]
    e6_ok = (
        p_tp8_b8.estimate_to_simulation_step_ratio
        == Fraction(*e6_exp["tp8_b8_estimate_to_sim_step_ratio"])
        and p_tp16_b8.estimate_to_simulation_step_ratio
        == Fraction(*e6_exp["tp16_b8_400g_nn_estimate_to_sim_step_ratio"])
        and all(
            (
                item.frontier_point.x_tokens_per_second_per_request
                / item.primary_decode_simulation.simulated_x_tokens_per_second_per_request
            )
            == item.estimate_to_simulation_step_ratio
            and (
                item.frontier_point.y_tokens_per_second_per_gpu
                / item.primary_decode_simulation.simulated_y_tokens_per_second_per_gpu
            )
            == item.estimate_to_simulation_step_ratio
            for item in prom_all
        )
    )

    # E5 & B6: disaggregated 1P(TP4)+1D(TP8) rank isolation on CoarseDeviceRuntime + SurrogateServingLoop promotion
    c_pd = _make_candidate(
        "pd-1p4-1d8",
        (
            PoolSpec("prefill", 1, 4, 4, 1, 1, 1, "h200"),
            PoolSpec("decode", 1, 8, 8, 1, 1, 1, "h200"),
        ),
    )
    _, (pd_prom,) = scan_with_promotion(
        (c_pd,),
        (8,),
        inputs,
        promote=True,
        pareto_only=False,
        runner=_coarse_runner,
    )
    _validate_promoted(pd_prom)
    e5_exp = expectations["exact_oracles"][
        "E5_disaggregated_p1tp4_d1tp8_pool_rank_isolation"
    ]
    e5_ok = (
        list(pd_prom.executions[0].participant_global_ranks)
        == e5_exp["prefill_global_ranks"]
        and list(pd_prom.executions[1].participant_global_ranks)
        == e5_exp["decode_global_ranks"]
        and pd_prom.rendered_manifests.host_packing.total_nodes
        == e5_exp["total_nodes"]
        and len(pd_prom.executions) == e5_exp["execution_count"]
        and len(pd_prom.simulations) == e5_exp["simulation_count"]
    )

    # B6: SurrogateServingLoop (ESTIMATE-LOOP) + CoarseDeviceRuntime multi-step promotion
    c_loop = _make_candidate(
        "loop-tp4", (PoolSpec("decode", 1, 4, 4, 1, 1, 1, "h200"),)
    )
    loop_pt = scan((c_loop,), (1,), inputs).candidates[0].points[0]
    loop_manifests = render_candidate_manifests(c_loop, gpus_per_node=8)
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
    loop = SurrogateServingLoop(
        loop_cfg,
        (
            SurrogateRequest(
                request_id="r0",
                arrived_at_ps=0,
                prompt_token_ids=(1, 2, 3, 4),
                max_output_tokens=3,
            ),
        ),
        KvPoolSpec(
            pool_id="decode-kv",
            block_bytes=65_536,
            block_tokens=16,
            capacity_blocks=16,
        ),
        stamp=surrogate_loop_stamp(loop_pt.stamp),
    )
    loop_graphs = []
    loop_exec_results = []
    loop_lowerer = SerialStepLowerer(
        SerialStepLowererConfig(
            dims=dims,
            tp_ranks=(0, 1, 2, 3),
            provider=_BatchFormulaProvider(),
        )
    )
    loop_rt = CoarseDeviceRuntime(
        CoarseDeviceProfile(
            nvlink_rate_bps=c_loop.fabric.intra_node_bytes_per_second * 8,
            rnic_rate_bps=c_loop.fabric.inter_node_bits_per_second,
        )
    )

    def _loop_sink(step_rec: StepRecord) -> StepResult:
        gr = loop_lowerer.lower(step_rec)
        ex_r = loop_rt.execute(gr)
        assert loop_rt.last_report is not None
        st_r = CompletionReducer(VirtualClock(step_rec.virtual_time_ps)).reduce(
            step_rec, gr, ex_r, loop_rt.last_report
        )
        loop_graphs.append(gr)
        loop_exec_results.append(ex_r)
        return st_r

    loop_res = loop.run(step_sink=_loop_sink)
    loop_prom = promote_surrogate_loop(
        c_loop,
        loop_pt,
        loop_res,
        rendered_manifests=loop_manifests,
        pool_role="decode",
        participant_global_ranks=(0, 1, 2, 3),
        execution_graphs=loop_graphs,
        authority="surrogate-loop+coarse-device-runtime",
        execution_results=loop_exec_results,
    )
    _validate_promoted(loop_prom)
    b6_ok = (
        loop_prom.estimate_stamp.estimator_class is EstimatorClass.ESTIMATE_LOOP
        and len(loop_prom.executions) == 4
        and len(loop_prom.simulations) == 4
        and all(s.execution_result is not None for s in loop_prom.simulations)
        and pd_prom.simulations[1].execution_result is not None
    )

    # Refusal controls R1..R8
    def _raises(exc_types, fn) -> bool:
        try:
            fn()
        except exc_types:
            return True
        return False

    other_pt = width_by_id["tp2-400g"].frontier_point
    r1_ok = _raises(
        (ValueError,),
        lambda: promote_frontier_point(
            c_loop, other_pt, inputs=inputs, runner=_coarse_runner
        ),
    ) and _raises(
        (ValueError,),
        lambda: PromotedFrontierPoint(
            candidate=c_loop,
            frontier_point=loop_pt,
            estimate_stamp=replace(loop_pt.stamp, candidate_key="f" * 64),
            rendered_manifests=loop_manifests,
            executions=(loop_prom.executions[0],),
            simulations=(loop_prom.simulations[0],),
        ),
    )

    c_infeasible = _make_candidate(
        "infeasible-tp16",
        (PoolSpec("decode", 1, 16, 16, 1, 1, 1, "h200"),),
        max_nodes=1,
    )
    pt_infeasible = scan((c_infeasible,), (1,), inputs).candidates[0].points[0]
    r2_ok = _raises(
        (ValueError,),
        lambda: promote_frontier_point(
            c_infeasible,
            pt_infeasible,
            inputs=inputs,
            runner=_coarse_runner,
        ),
    )

    bad_rank_graph = SerialStepLowerer(
        SerialStepLowererConfig(
            dims=dims,
            tp_ranks=(0, 1, 2, 7),
            provider=_BatchFormulaProvider(),
        )
    ).lower(_decode_record(1))
    r3_ok = _raises(
        (ValueError,),
        lambda: PromotedFrontierPoint(
            candidate=c_loop,
            frontier_point=loop_pt,
            estimate_stamp=loop_pt.stamp,
            rendered_manifests=loop_manifests,
            executions=(
                PromotedExecutionRecord(
                    candidate_key=candidate_key(c_loop),
                    pool_role="decode",
                    engine_index=0,
                    batch_per_gpu=1,
                    participant_global_ranks=(0, 1, 2, 7),
                    execution_graph=bad_rank_graph,
                ),
            ),
            simulations=(
                replace(
                    loop_prom.simulations[0],
                    execution_id=bad_rank_graph.execution_id,
                    execution_result=None,
                    execution_result_sha256=None,
                ),
            ),
        ),
    )

    base_1pt_prom = promote_frontier_point(
        c_loop, loop_pt, inputs=inputs, runner=_coarse_runner
    )
    r4_ok = _raises(
        (ValueError,),
        lambda: PromotedFrontierPoint(
            candidate=c_loop,
            frontier_point=loop_pt,
            estimate_stamp=loop_pt.stamp,
            rendered_manifests=loop_manifests,
            executions=base_1pt_prom.executions,
            simulations=(
                replace(
                    base_1pt_prom.simulations[0],
                    execution_id="wrong-exec-id",
                    execution_result=None,
                    execution_result_sha256=None,
                ),
            ),
        ),
    ) and _raises(
        (ValueError,),
        lambda: PromotedSimulationRecord(
            candidate_key=candidate_key(c_loop),
            execution_id=base_1pt_prom.executions[0].execution_id,
            pool_role="decode",
            batch_per_gpu=1,
            authority="coarse-device-runtime",
            step_result=replace(
                base_1pt_prom.simulations[0].step_result,
                completed_at_ps=base_1pt_prom.simulations[0].step_result.completed_at_ps + 1,
            ),
            execution_result=base_1pt_prom.simulations[0].execution_result,
        ),
    )

    r5_ok = _raises(
        (ValueError,),
        lambda: PromotedFrontierPoint(
            candidate=c_loop,
            frontier_point=loop_pt,
            estimate_stamp=loop_pt.stamp,
            rendered_manifests=loop_manifests,
            executions=(replace(base_1pt_prom.executions[0], batch_per_gpu=4),),
            simulations=(replace(base_1pt_prom.simulations[0], batch_per_gpu=4),),
        ),
    )

    r6_ok = _raises(
        (ValueError,),
        lambda: PromotedFrontierPoint(
            candidate=c_loop,
            frontier_point=loop_pt,
            estimate_stamp=loop_pt.stamp,
            rendered_manifests=loop_manifests,
            executions=(),
            simulations=(),
        ),
    ) and _raises(
        (ValueError,),
        lambda: PromotedFrontierPoint(
            candidate=c_loop,
            frontier_point=loop_pt,
            estimate_stamp=loop_pt.stamp,
            rendered_manifests=loop_manifests,
            executions=base_1pt_prom.executions,
            simulations=(),
        ),
    )

    tampered_wire = promotion_record_to_json(base_1pt_prom)
    tampered_wire["executions"][0]["execution_graph_sha256"] = "0" * 64
    r7_ok = _raises(
        (ValueError,),
        lambda: promotion_record_from_json(tampered_wire),
    )

    r8_ok = _raises(
        (ValueError,),
        lambda: promote_frontier_point(
            c_loop,
            loop_pt,
            inputs=inputs,
            runner=_coarse_runner,
            render_physical_topology=False,
        ),
    )

    return {
        "guards_partial": {
            "G2_promote_disabled_byte_identical_frontier_record_and_zero_runner_calls": {
                "held": g2_held
            },
            "G3_locked_deploy_estimator_and_frontier_sha256_preserved": {
                "held": g3_held
            },
            "G4_canonical_json_roundtrip_and_5way_contract_validation": {
                "held": all_contracts_valid
            },
            "G6_real_txt2bin_and_htsim_rnic_quiescent_execution": {
                "held": all_quiescent
            },
        },
        "exact_oracles": {
            "E1_intra_node_promoted_step_ps_b8": e1_ok,
            "E2_cross_node_tp16_b8_fluid_step_ps": e2_ok,
            "E3_cross_node_tp16_b8_packet_nn_step_ps": e3_ok,
            "E4_packet_minus_fluid_tp16_b8_delta_ps": e4_ok,
            "E5_disaggregated_p1tp4_d1tp8_pool_rank_isolation": e5_ok,
            "E6_exact_rational_coordinate_and_ratio_conservation": e6_ok,
        },
        "behavioral_instances": {
            "B1": b1_ok,
            "B2": b2_ok,
            "B3": b3_ok,
            "B4": b4_ok,
            "B5": b5_ok,
            "B6": b6_ok,
        },
        "refusal_controls": {
            "R1_rejects_candidate_key_mismatch_across_candidate_point_stamp_or_manifests": r1_ok,
            "R2_rejects_promoting_infeasible_or_unaccepted_candidate": r2_ok,
            "R3_rejects_execution_graph_ranks_outside_rendered_pool_placement": r3_ok,
            "R4_rejects_simulation_record_execution_id_step_index_or_completion_mismatch": r4_ok,
            "R5_rejects_batch_per_gpu_mismatch_between_point_and_promoted_execution": r5_ok,
            "R6_rejects_empty_executions_or_unpaired_simulations": r6_ok,
            "R7_rejects_tampered_content_sha256_on_promotion_wire_deserialization": r7_ok,
            "R8_rejects_packet_fabric_promotion_when_physical_topology_rendering_disabled": r8_ok,
        },
        "measurements": {
            "width_sweep_b8_400g_nn_step_ps": {
                cid: width_by_id[cid].primary_decode_simulation.simulated_step_ps
                for cid in ("tp2-400g", "tp4-400g", "tp8-400g", "tp16-400g")
            },
            "tp8_1node_b8_nn_by_rate_ps": tp8_rate_nn,
            "tp8_1node_backend_runs_by_rate": tp8_backend_runs,
            "tp16_2node_b8_fluid_by_rate_ps": tp16_fluid_by_rate,
            "tp16_2node_b8_nn_by_rate_ps": tp16_nn_by_rate,
            "tp16_2node_b8_packet_minus_fluid_ps": tp16_delta_by_rate,
            "batch_sweep_400g_nn": batch_rows,
            "pareto_count": len(prom_par),
            "all_points_count": len(prom_all),
            "disaggregated_pd_step_ps": {
                ex.pool_role: sim.simulated_step_ps
                for ex, sim in zip(pd_prom.executions, pd_prom.simulations, strict=True)
            },
            "surrogate_loop_promoted_steps": len(loop_prom.executions),
        },
    }


def _run_study(out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    head_commit = _git("rev-parse", "HEAD")
    exp_lf_sha = _lf_sha256(EXPECTATIONS_PATH)
    g1_held = (
        _is_ancestor(FREEZE_COMMIT, head_commit)
        and head_commit != FREEZE_COMMIT
        and exp_lf_sha == FREEZE_EXPECTATIONS_LF_SHA256
    )

    payloads = []
    for idx in (1, 2):
        wdir = out_dir / f"worker-{idx}"
        proc = subprocess.run(
            [
                sys.executable,
                os.fspath(Path(__file__).resolve()),
                "--worker",
                "--workdir",
                os.fspath(wdir),
            ],
            cwd=REPO_ROOT,
            env=os.environ.copy(),
            check=True,
            capture_output=True,
            text=True,
            timeout=600,
        )
        payloads.append(json.loads(proc.stdout.splitlines()[-1]))

    b1 = _canonical_json_bytes(payloads[0])
    b2 = _canonical_json_bytes(payloads[1])
    g5_held = b1 == b2
    payload = payloads[0]

    fatal_guards = {
        "G1_expectation_chronology_and_digest": {
            "held": g1_held,
            "freeze_commit": FREEZE_COMMIT,
            "run_commit": head_commit,
            "expectations_lf_sha256": exp_lf_sha,
        },
        **payload["guards_partial"],
        "G5_two_fresh_process_determinism": {
            "held": g5_held,
            "first_sha256": hashlib.sha256(b1).hexdigest(),
            "second_sha256": hashlib.sha256(b2).hexdigest(),
        },
    }

    gp = sum(1 for g in fatal_guards.values() if g["held"])
    gt = len(fatal_guards)
    ep = sum(1 for v in payload["exact_oracles"].values() if v)
    et = len(payload["exact_oracles"])
    bp = sum(1 for v in payload["behavioral_instances"].values() if v)
    bt = len(payload["behavioral_instances"])
    rp = sum(1 for v in payload["refusal_controls"].values() if v)
    rt = len(payload["refusal_controls"])

    if gp != gt:
        verdict = "VOID"
    elif ep == et and bp == bt and rp == rt:
        verdict = "PASS"
    else:
        verdict = "NONVOID"

    results = {
        "schema": "simllm-deploy-frontier-promotion-results-v1",
        "task_id": "DEPLOY-8",
        "calibration_claim": False,
        "verdict": verdict,
        "freeze_commit": FREEZE_COMMIT,
        "run_commit": head_commit,
        "expectations_lf_sha256": exp_lf_sha,
        "runtime_environment": {
            "htsim_rnic": "${SIMLLM_HTSIM_RNIC}",
            "txt2bin": "${SIMLLM_TXT2BIN}",
        },
        "evidence_tallies": {
            "fatal_guards": {"held": gp, "total": gt},
            "exact_oracles": {"passed": ep, "total": et},
            "behavioral_instances": {"passed": bp, "total": bt},
            "refusal_controls": {"passed": rp, "total": rt},
        },
        "fatal_guards": fatal_guards,
        "exact_oracles": payload["exact_oracles"],
        "behavioral_instances": payload["behavioral_instances"],
        "refusal_controls": payload["refusal_controls"],
        "measurements": payload["measurements"],
    }

    (out_dir / "results.json").write_bytes(_pretty_json_bytes(results))
    print(
        f"VERDICT: {verdict} | guards={gp}/{gt} | exact={ep}/{et} | "
        f"behavioral={bp}/{bt} | refusals={rp}/{rt}"
    )
    return 0 if verdict == "PASS" else 1


def _check_results(results_path: Path) -> int:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    if data.get("schema") != "simllm-deploy-frontier-promotion-results-v1":
        raise SystemExit("unexpected results schema")
    if data.get("calibration_claim") is not False:
        raise SystemExit("calibration_claim must be False")
    if data.get("freeze_commit") != FREEZE_COMMIT:
        raise SystemExit("freeze_commit disagrees with pre-registration")
    if data.get("expectations_lf_sha256") != FREEZE_EXPECTATIONS_LF_SHA256:
        raise SystemExit("expectations_lf_sha256 disagrees with pre-registration")
    if _lf_sha256(EXPECTATIONS_PATH) != FREEZE_EXPECTATIONS_LF_SHA256:
        raise SystemExit("tracked expectations.json was modified after freeze")
    tallies = data["evidence_tallies"]
    if (
        tallies["fatal_guards"] != {"held": 6, "total": 6}
        or tallies["exact_oracles"] != {"passed": 6, "total": 6}
        or tallies["refusal_controls"] != {"passed": 8, "total": 8}
        or data.get("verdict") not in {"PASS", "NONVOID"}
    ):
        raise SystemExit(f"study check failed: {tallies}")
    print(f"CHECK OK: {results_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--workdir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        if args.workdir is None:
            raise SystemExit("--worker requires --workdir")
        print(
            json.dumps(
                _evaluate_worker(args.workdir),
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        return 0
    if args.check is not None:
        return _check_results(args.check)
    if args.out is None:
        raise SystemExit("pass --out <dir> or --check <results.json>")
    return _run_study(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
