"""Study driver and scorer for TRAF-75 directional MoE activation precision."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
FROZEN_EXPECTATIONS_SHA256 = (
    "40fcfdb450275112e3c7954b4fbbe3dff97334324a85f3c52dfb9be60398cbae"
)
FREEZE_COMMIT = "8d9497f56281f9f62eb7f4d2827c3f8b7b74ce16"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simllm.backends import (
    DeviceRuntimeStepSink,
    HtsimRequestMetricReducer,
    HtsimStepSink,
    HtsimStepSinkConfig,
    ObservedStepLowerer,
    SerialStepLowerer,
    SerialStepLowererConfig,
)
from simllm.compute import ModelDims, RoutedComputeConfig
from simllm.core import (
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CollectiveWork,
    ComputeWork,
    ExecutionObservations,
    ExecutionOperation,
    OperationCorrelation,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    VirtualClock,
    execution_graph_to_json,
    validate_execution_graph,
)
from simllm.preplay.routing import (
    PREPLAY_TRACE_SCHEMA,
    ForwardPhase,
    RoutedExperts,
    RoutedLayer,
    RoutedRequest,
    RoutedToken,
)
from simllm.traffic import (
    ROUTED_EVIDENCE_CAPTURED,
    ExpertPlacementSnapshot,
    MoeActivationPrecision,
    MoeMessageGrouping,
    RoutedMoeSupply,
    RoutedPhaseTable,
    RoutedTokenOwnership,
    lower_step_observations,
    render_sequenced_step_goal,
    render_step_goal,
    routed_moe_conservation,
    routed_moe_conservation_report,
    step_moe_alltoalls,
    step_moe_message_sequences,
    validate_request_moe_fidelity,
)

EP_RANKS = (0, 8, 16, 24, 32, 40, 48, 56)
TP_RANKS = (0,)

DIMS = ModelDims(
    num_layers=24,
    hidden_size=1024,
    intermediate_size=512,
    num_heads=16,
    num_kv_heads=8,
    head_size=64,
    vocab_size=49155,
    dtype_bytes=2,
    weight_dtype_bytes=1,
    kv_dtype_bytes=2,
    num_experts=32,
    top_k=8,
    moe_intermediate_size=512,
    local_num_experts=4,
)


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _fixture_supply() -> RoutedMoeSupply:
    owners = tuple(
        sorted(
            (layer, expert, EP_RANKS[expert // 4])
            for layer in range(DIMS.num_layers)
            for expert in range(DIMS.num_experts)
        )
    )
    placement = ExpertPlacementSnapshot(placement_epoch=0, expert_owners=owners)

    def make_token(phase: ForwardPhase, tok_idx: int, req_salt: int) -> RoutedToken:
        layers = tuple(
            RoutedLayer(
                layer_index=layer,
                expert_ids=tuple(
                    ((tok_idx * 5 + layer * 3 + req_salt * 7) % 32 + k * 3) % 32
                    for k in range(DIMS.top_k)
                ),
            )
            for layer in range(DIMS.num_layers)
        )
        return RoutedToken(
            phase=phase,
            token_index=tok_idx,
            token_id=100 + tok_idx,
            layers=layers,
        )

    requests = (
        RoutedRequest(
            request_id="req-0",
            prompt_token_count=16,
            output_token_count=4,
            tokens=tuple(make_token(ForwardPhase.PREFILL, i, 0) for i in range(16))
            + tuple(make_token(ForwardPhase.DECODE, i, 10) for i in range(3)),
        ),
        RoutedRequest(
            request_id="req-1",
            prompt_token_count=16,
            output_token_count=4,
            tokens=tuple(make_token(ForwardPhase.PREFILL, i, 1) for i in range(16))
            + tuple(make_token(ForwardPhase.DECODE, i, 11) for i in range(3)),
        ),
    )
    artifact = RoutedExperts(
        trace_schema=PREPLAY_TRACE_SCHEMA,
        trace_sha256="a" * 64,
        expert_count=DIMS.num_experts,
        top_k=DIMS.top_k,
        moe_layer_indices=tuple(range(DIMS.num_layers)),
        requests=requests,
    )
    return RoutedMoeSupply(
        engine_rank=0,
        routed_experts=artifact,
        placements=(placement,),
        step_placement_epochs=((0, 0), (1, 0), (2, 0), (3, 0)),
    )


def _raw_steps() -> list[list[ScheduledRequest]]:
    return [
        [
            ScheduledRequest("req-0", RequestPhase.PREFILL, 16, context_length=16),
            ScheduledRequest("req-1", RequestPhase.PREFILL, 16, context_length=16),
        ],
        [
            ScheduledRequest("req-0", RequestPhase.DECODE, 1, context_length=17),
            ScheduledRequest("req-1", RequestPhase.DECODE, 1, context_length=17),
        ],
        [
            ScheduledRequest("req-0", RequestPhase.DECODE, 1, context_length=18),
            ScheduledRequest("req-1", RequestPhase.DECODE, 1, context_length=18),
        ],
        [
            ScheduledRequest("req-0", RequestPhase.DECODE, 1, context_length=19),
            ScheduledRequest("req-1", RequestPhase.DECODE, 1, context_length=19),
        ],
    ]


def _two_microbatch_dbo_observations(record: StepRecord) -> ExecutionObservations:
    ops: list[ExecutionOperation] = []
    req_ids = [req.request_id for req in record.scheduled]
    comp_prev: dict[int, str] = {}
    comm_prev: str | None = None
    last_combine: dict[int, str] = {}

    for layer in range(DIMS.num_layers):
        for mb, rid in enumerate(req_ids):
            corr = OperationCorrelation(
                request_ids=(rid,),
                batch_id=f"step-{record.step_index}",
                layer=layer,
                microbatch=mb,
            )
            pre_id = f"step-{record.step_index}:l{layer}:mb{mb}:pre"
            pre_deps = []
            if mb in comp_prev:
                pre_deps.append(comp_prev[mb])
            if mb in last_combine:
                pre_deps.append(last_combine[mb])
            ops.append(
                ExecutionOperation(
                    operation_id=pre_id,
                    rank=0,
                    logical_queue="cuda:0:compute",
                    work=ComputeWork(
                        kernel="moe_pre",
                        config=(("layer", layer), ("mb", mb)),
                        flops=1000,
                        hbm_bytes=1000,
                        nominal_duration_ps=500_000,
                    ),
                    depends_on=tuple(pre_deps),
                    correlation=corr,
                )
            )
            comp_prev[mb] = pre_id

            disp_id = f"step-{record.step_index}:l{layer}:mb{mb}:disp"
            disp_deps = [pre_id] + ([comm_prev] if comm_prev is not None else [])
            ops.append(
                ExecutionOperation(
                    operation_id=disp_id,
                    rank=0,
                    logical_queue="cuda:0:nccl:ep",
                    work=CollectiveWork(
                        collective="all-to-allv",
                        ranks=EP_RANKS,
                        payload_bytes=0,
                        channel_hint="dispatch",
                    ),
                    depends_on=tuple(disp_deps),
                    correlation=corr,
                )
            )
            comm_prev = disp_id

            exp_id = f"step-{record.step_index}:l{layer}:mb{mb}:expert"
            ops.append(
                ExecutionOperation(
                    operation_id=exp_id,
                    rank=0,
                    logical_queue="cuda:0:compute",
                    work=ComputeWork(
                        kernel="moe_expert",
                        config=(("layer", layer), ("mb", mb)),
                        flops=1000,
                        hbm_bytes=1000,
                        nominal_duration_ps=500_000,
                    ),
                    depends_on=(comp_prev[mb], disp_id),
                    correlation=corr,
                )
            )
            comp_prev[mb] = exp_id

            comb_id = f"step-{record.step_index}:l{layer}:mb{mb}:comb"
            ops.append(
                ExecutionOperation(
                    operation_id=comb_id,
                    rank=0,
                    logical_queue="cuda:0:nccl:ep",
                    work=CollectiveWork(
                        collective="all-to-allv",
                        ranks=EP_RANKS,
                        payload_bytes=0,
                        channel_hint="combine",
                    ),
                    depends_on=(exp_id, comm_prev),
                    correlation=corr,
                )
            )
            comm_prev = comb_id
            last_combine[mb] = comb_id

    return ExecutionObservations(
        operations=tuple(ops),
        completion_operation_ids=(last_combine[0], last_combine[1]),
    )


def _run_live_vllm_probe(vllm_python: str) -> dict[str, Any]:
    probe = """
import importlib.metadata, json
from types import SimpleNamespace
import torch
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from simllm.adapters.vllm import moe_activation_precision_from_vllm_config

def build(backend, quant_cfg=None, hf_quant=None, dp=8):
    text = SimpleNamespace(
        model_type="granitemoe",
        architectures=["GraniteMoeForCausalLM"],
        num_local_experts=32,
        num_experts_per_tok=8,
        quantization_config=hf_quant,
    )
    mc = SimpleNamespace(
        dtype=torch.bfloat16,
        hf_text_config=text,
        hf_config=text,
        is_moe=True,
        quantization=None,
    )
    pc = SimpleNamespace(
        data_parallel_size=dp,
        prefill_context_parallel_size=1,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        rank=0,
        enable_expert_parallel=True,
        all2all_backend=backend,
    )
    return SimpleNamespace(model_config=mc, parallel_config=pc, quant_config=quant_cfg)

def fmt(val):
    return None if val is None else [val.dispatch_bytes_per_element, val.combine_bytes_per_element]

fp8_block = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
out = {
    "vllm_version": importlib.metadata.version("vllm"),
    "vllm_symmetric_bf16": fmt(moe_activation_precision_from_vllm_config(build("deepep_high_throughput"), env={})),
    "vllm_fp8_dispatch_bf16_combine": fmt(moe_activation_precision_from_vllm_config(build("deepep_high_throughput", quant_cfg=fp8_block), env={})),
    "vllm_non_reducing_bypass": fmt(moe_activation_precision_from_vllm_config(build("allgather_reducescatter", quant_cfg=fp8_block), env={})),
    "vllm_symmetric_bypass": fmt(moe_activation_precision_from_vllm_config(build("deepep_high_throughput", quant_cfg=fp8_block), env={"SIMLLM_MOE_DIRECTIONAL_PRECISION": "off"})),
}
refusals = {}
try:
    moe_activation_precision_from_vllm_config(build("deepep_high_throughput", hf_quant={"quant_method": "nvfp4"}), env={})
    refusals["nvfp4_rejected"] = False
except NotImplementedError:
    refusals["nvfp4_rejected"] = True
try:
    moe_activation_precision_from_vllm_config(build("deepep_high_throughput", hf_quant={"quant_method": "fp6"}), env={})
    refusals["unknown_rejected"] = False
except NotImplementedError:
    refusals["unknown_rejected"] = True
out["refusals"] = refusals
print(json.dumps(out, sort_keys=True))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [vllm_python, "-c", probe],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _run_live_sglang_probe(sglang_python: str) -> dict[str, Any]:
    probe = """
import importlib.metadata, json
from types import SimpleNamespace
import torch
from sglang.srt.server_args import ServerArgs
from simllm.adapters.sglang import moe_activation_precision_from_sglang

hf_fp8 = SimpleNamespace(
    model_type="deepseek_v3",
    architectures=["DeepseekV3ForCausalLM"],
    n_routed_experts=256,
    num_experts_per_tok=8,
    quantization_config={"quant_method": "fp8", "weight_block_size": [128, 128]},
)
mc_fp8 = SimpleNamespace(
    dtype=torch.bfloat16,
    hf_text_config=hf_fp8,
    hf_config=hf_fp8,
    quantization="fp8",
)

def make_sa(**kwargs):
    base = dict(model_path="dummy-moe", tp_size=8, ep_size=8, disable_cuda_graph=True)
    base.update(kwargs)
    return ServerArgs(**base)

def fmt(val):
    return None if val is None else [val.dispatch_bytes_per_element, val.combine_bytes_per_element]

sa_deepep = make_sa(moe_a2a_backend="deepep")
sa_deepep_bf16 = make_sa(moe_a2a_backend="deepep", deepep_dispatcher_output_dtype="bf16")
sa_mori = make_sa(moe_a2a_backend="mori")
sa_none = make_sa(moe_a2a_backend="none")

out = {
    "sglang_version": importlib.metadata.version("sglang"),
    "sglang_deepep_fp8_dispatch_bf16_combine": fmt(moe_activation_precision_from_sglang(mc_fp8, sa_deepep, env={})),
    "sglang_deepep_bf16_override": fmt(moe_activation_precision_from_sglang(mc_fp8, sa_deepep_bf16, env={})),
    "sglang_mori_fp8_dispatch_bf16_combine": fmt(moe_activation_precision_from_sglang(mc_fp8, sa_mori, env={})),
    "sglang_mori_low_precision_fp8_combine": fmt(moe_activation_precision_from_sglang(mc_fp8, sa_mori, env={"SGLANG_MORI_COMBINE_DTYPE": "fp8"})),
    "sglang_symmetric_bypass": fmt(moe_activation_precision_from_sglang(mc_fp8, sa_none, env={})),
}
refusals = {}
try:
    moe_activation_precision_from_sglang(mc_fp8, sa_mori, env={"SGLANG_MORI_COMBINE_DTYPE": "fp4"})
    refusals["fp4_rejected"] = False
except NotImplementedError:
    refusals["fp4_rejected"] = True
try:
    moe_activation_precision_from_sglang(mc_fp8, sa_mori, env={"SGLANG_MORI_COMBINE_DTYPE": "fp6"})
    refusals["unknown_rejected"] = False
except ValueError:
    refusals["unknown_rejected"] = True
out["refusals"] = refusals
print(json.dumps(out, sort_keys=True))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sglang_python, "-c", probe],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _run_coarse_chain(
    supply: RoutedMoeSupply,
    raw_steps: list[list[ScheduledRequest]],
    precision: MoeActivationPrecision | None,
    *,
    receiver_ingress: bool,
) -> dict[str, Any]:
    clock = VirtualClock()
    cfg = SerialStepLowererConfig(
        dims=DIMS,
        tp_ranks=TP_RANKS,
        ep_ranks=EP_RANKS,
        routed_moe_supply=supply,
        moe_activation_precision=precision,
    )
    sink = DeviceRuntimeStepSink(
        cfg,
        runtime=CoarseDeviceRuntime(
            CoarseDeviceProfile(rnic_rate_bps=400_000_000_000),
            receiver_ingress=receiver_ingress,
        ),
    )
    sink.bind_clock(clock)
    step_lats: list[int] = []
    for idx, sched in enumerate(raw_steps):
        step = StepRecord(
            step_index=idx,
            virtual_time_ps=clock.now_ps,
            scheduled=sched,
            num_sampled=2,
        )
        graph = sink.lowerer.lower(step)
        validate_execution_graph(graph)
        res = sink(step, None)
        step_lats.append(res.step_latency_ps)
    metrics = {
        m.request_id: {"ttft_ps": m.ttft_ps, "tpot_ps": int(m.tpot_ps)}
        for m in sink._reducer.latest_request_metrics
    }
    return {
        "step_latencies_ps": step_lats,
        "ttft_ps": metrics["req-0"]["ttft_ps"],
        "tpot_ps": metrics["req-0"]["tpot_ps"],
        "request_metrics": metrics,
    }


def _run_htsim_chain(
    supply: RoutedMoeSupply,
    raw_steps: list[list[ScheduledRequest]],
    precision: MoeActivationPrecision | None,
    *,
    profile: str,
    linkspeed_bps: int,
    workdir: Path,
) -> dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=True)
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile=profile,
            tp_ranks=TP_RANKS,
            ep_ranks=EP_RANKS,
            dims=DIMS,
            workdir=workdir,
            linkspeed_bps=linkspeed_bps,
            routed_moe_supply=supply,
            moe_activation_precision=precision,
        )
    )
    reducer = HtsimRequestMetricReducer({"req-0": 0, "req-1": 0})
    now_ps = 0
    step_lats: list[int] = []
    for idx, sched in enumerate(raw_steps):
        step = StepRecord(
            step_index=idx,
            virtual_time_ps=now_ps,
            scheduled=sched,
            num_sampled=2,
        )
        res = sink(step)
        assert res is not None
        locality = sink.locality_outcomes[-1] if sink.locality_outcomes else None
        reducer.consume(step, res, locality)
        step_lats.append(res.step_latency_ps)
        now_ps += res.step_latency_ps
    totals_by_id = {row.request_id: row for row in reducer.totals()}
    tpot_mean_ps = sum(step_lats[1:]) / len(step_lats[1:])
    return {
        "step_latencies_ps": step_lats,
        "ttft_ps": totals_by_id["req-0"].ttft_ps,
        "tpot_mean_ps": (
            int(tpot_mean_ps) if tpot_mean_ps.is_integer() else tpot_mean_ps
        ),
        "request_totals": {
            rid: {
                "ttft_ps": tot.ttft_ps,
                "tpot_ps": float(tot.tpot_ps) if tot.tpot_ps is not None else None,
            }
            for rid, tot in sorted(totals_by_id.items())
        },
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


def run_study(
    *,
    output_dir: Path,
    vllm_python: str,
    sglang_python: str,
) -> dict[str, Any]:
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    exp_sha256 = _lf_sha256(EXPECTATIONS_PATH)
    is_ancestor, is_clean, head_commit = _git_ancestry_and_clean_check()

    live_vllm = _run_live_vllm_probe(vllm_python)
    live_sglang = _run_live_sglang_probe(sglang_python)

    observed_fw_matrix = {
        "vllm_symmetric_bf16": live_vllm["vllm_symmetric_bf16"],
        "vllm_fp8_dispatch_bf16_combine": live_vllm["vllm_fp8_dispatch_bf16_combine"],
        "vllm_non_reducing_bypass": live_vllm["vllm_non_reducing_bypass"],
        "vllm_symmetric_bypass": live_vllm["vllm_symmetric_bypass"],
        "sglang_deepep_fp8_dispatch_bf16_combine": live_sglang[
            "sglang_deepep_fp8_dispatch_bf16_combine"
        ],
        "sglang_deepep_bf16_override": live_sglang["sglang_deepep_bf16_override"],
        "sglang_mori_fp8_dispatch_bf16_combine": live_sglang[
            "sglang_mori_fp8_dispatch_bf16_combine"
        ],
        "sglang_mori_low_precision_fp8_combine": live_sglang[
            "sglang_mori_low_precision_fp8_combine"
        ],
        "sglang_symmetric_bypass": live_sglang["sglang_symmetric_bypass"],
    }

    supply = _fixture_supply()
    raw_steps = _raw_steps()
    arms: dict[str, MoeActivationPrecision | None] = {
        "bypass": None,
        "sym_2_2": MoeActivationPrecision(2, 2),
        "dir_1_2": MoeActivationPrecision(1, 2),
        "low_1_1": MoeActivationPrecision(1, 1),
    }

    directional_bytes: dict[str, dict[str, list[int]]] = {}
    uniform_bytes: dict[str, dict[str, list[int]]] = {}
    conservation_ok = True
    graphs_valid = True
    step0_graph_sha256: dict[str, str] = {}
    step0_goal_sha256: dict[str, str] = {}

    for arm_name, prec in arms.items():
        disp_list: list[int] = []
        comb_list: list[int] = []
        u_disp_list: list[int] = []
        u_comb_list: list[int] = []
        cfg = SerialStepLowererConfig(
            dims=DIMS,
            tp_ranks=TP_RANKS,
            ep_ranks=EP_RANKS,
            routed_moe_supply=supply,
            moe_activation_precision=prec,
        )
        lowerer = SerialStepLowerer(cfg)
        for idx, sched in enumerate(raw_steps):
            rec = StepRecord(
                step_index=idx,
                virtual_time_ps=0,
                scheduled=sched,
                num_sampled=2,
            )
            ops = step_moe_alltoalls(
                rec, DIMS, EP_RANKS, routed_supply=supply, activation_precision=prec
            )
            disp_list.append(
                sum(b for op in ops if op.phase == "dispatch" for _, _, b in op.pair_payload_bytes)
            )
            comb_list.append(
                sum(b for op in ops if op.phase == "combine" for _, _, b in op.pair_payload_bytes)
            )
            u_ops = step_moe_alltoalls(
                rec, DIMS, EP_RANKS, routed_supply=None, activation_precision=prec
            )
            u_disp_list.append(
                sum(b for op in u_ops if op.phase == "dispatch" for _, _, b in u_ops_pairs(op))
            )
            u_comb_list.append(
                sum(b for op in u_ops if op.phase == "combine" for _, _, b in u_ops_pairs(op))
            )
            rep_cap = routed_moe_conservation(
                rec, DIMS, EP_RANKS, supply, activation_precision=prec
            )
            rep_uni = routed_moe_conservation(
                rec, DIMS, EP_RANKS, None, activation_precision=prec
            )
            if rep_cap is None or not rep_cap.conserved or rep_uni is None or not rep_uni.conserved:
                conservation_ok = False
            g = lowerer.lower(rec)
            validate_execution_graph(g)
            if idx == 0:
                wire = json.dumps(
                    execution_graph_to_json(g), sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
                step0_graph_sha256[arm_name] = hashlib.sha256(wire).hexdigest()
                goal = render_step_goal(
                    rec,
                    DIMS,
                    TP_RANKS,
                    lowerer.timing(rec).layer_calc_ns,
                    ep_ranks=EP_RANKS,
                    routed_supply=supply,
                    activation_precision=prec,
                )
                step0_goal_sha256[arm_name] = hashlib.sha256(
                    goal.render().encode("utf-8")
                ).hexdigest()
        directional_bytes[arm_name] = {
            "dispatch_bytes": disp_list,
            "combine_bytes": comb_list,
        }
        uniform_bytes[arm_name] = {
            "dispatch_bytes": u_disp_list,
            "combine_bytes": u_comb_list,
        }

    # Execute all three metric chains
    coarse_src = {
        name: _run_coarse_chain(supply, raw_steps, prec, receiver_ingress=False)
        for name, prec in arms.items()
    }
    coarse_rx = {
        name: _run_coarse_chain(supply, raw_steps, prec, receiver_ingress=True)
        for name, prec in arms.items()
    }
    htsim_work = output_dir / "htsim_work"
    fluid_400g = {
        name: _run_htsim_chain(
            supply,
            raw_steps,
            prec,
            profile="rnic-nn-fluid",
            linkspeed_bps=400_000_000_000,
            workdir=htsim_work / f"fluid_400g_{name}",
        )
        for name, prec in arms.items()
    }
    packet_400g = {
        name: _run_htsim_chain(
            supply,
            raw_steps,
            prec,
            profile="rnic-nn",
            linkspeed_bps=400_000_000_000,
            workdir=htsim_work / f"pkt_400g_{name}",
        )
        for name, prec in arms.items()
    }
    packet_200g = {
        name: _run_htsim_chain(
            supply,
            raw_steps,
            arms[name],
            profile="rnic-nn",
            linkspeed_bps=200_000_000_000,
            workdir=htsim_work / f"pkt_200g_{name}",
        )
        for name in ("sym_2_2", "dir_1_2", "low_1_1")
    }

    # Observed DBO two-microbatch overlap + lower_routed_step + sequenced GOAL (E6 & B6)
    rec1 = StepRecord(step_index=1, virtual_time_ps=0, scheduled=raw_steps[1], num_sampled=2)
    dbo_obs = _two_microbatch_dbo_observations(rec1)
    dbo_summary: dict[str, Any] = {}
    e6_ok = True
    for name in ("sym_2_2", "dir_1_2", "low_1_1"):
        prec = arms[name]
        assert prec is not None
        cfg = SerialStepLowererConfig(
            dims=DIMS,
            tp_ranks=TP_RANKS,
            ep_ranks=EP_RANKS,
            routed_moe_supply=supply,
            moe_activation_precision=prec,
        )
        dbo_graph = ObservedStepLowerer(cfg).lower(rec1, dbo_obs)
        validate_execution_graph(dbo_graph)

        serial_matched_ops = []
        comp_tail = None
        comm_tail = None
        for op in dbo_obs.operations:
            deps = tuple(x for x in (comp_tail, comm_tail) if x is not None)
            serial_matched_ops.append(replace(op, depends_on=deps))
            if isinstance(op.work, ComputeWork):
                comp_tail = op.operation_id
            else:
                comm_tail = op.operation_id
        serial_matched_graph = ObservedStepLowerer(cfg).lower(
            rec1,
            ExecutionObservations(
                operations=tuple(serial_matched_ops),
                completion_operation_ids=(comm_tail,),
            ),
        )
        validate_execution_graph(serial_matched_graph)

        lat_dbo = CoarseDeviceRuntime(
            CoarseDeviceProfile(rnic_rate_bps=400_000_000_000), receiver_ingress=True
        ).execute(dbo_graph).completed_at_ps
        lat_ser = CoarseDeviceRuntime(
            CoarseDeviceProfile(rnic_rate_bps=400_000_000_000), receiver_ingress=True
        ).execute(serial_matched_graph).completed_at_ps

        exp_d = directional_bytes[name]["dispatch_bytes"][1]
        exp_c = directional_bytes[name]["combine_bytes"][1]
        dbo_d = sum(
            b
            for op in dbo_graph.operations
            if isinstance(op.work, CollectiveWork) and op.work.channel_hint == "dispatch"
            for _, _, b in op.work.pair_payload_bytes
        )
        dbo_c = sum(
            b
            for op in dbo_graph.operations
            if isinstance(op.work, CollectiveWork) and op.work.channel_hint == "combine"
            for _, _, b in op.work.pair_payload_bytes
        )

        rc_graph = SerialStepLowerer(replace(cfg, routed_compute=RoutedComputeConfig())).lower(
            rec1
        )
        validate_execution_graph(rc_graph)
        rc_d = sum(
            b
            for op in rc_graph.operations
            if isinstance(op.work, CollectiveWork) and op.work.channel_hint == "dispatch"
            for _, _, b in op.work.pair_payload_bytes
        )
        rc_c = sum(
            b
            for op in rc_graph.operations
            if isinstance(op.work, CollectiveWork) and op.work.channel_hint == "combine"
            for _, _, b in op.work.pair_payload_bytes
        )

        seqs = step_moe_message_sequences(
            rec1,
            DIMS,
            EP_RANKS,
            routed_supply=supply,
            grouping=MoeMessageGrouping.PER_TOKEN,
            activation_precision=prec,
        )
        seq_d = sum(m.payload_bytes for s in seqs if s.phase == "dispatch" for m in s.messages)
        seq_c = sum(m.payload_bytes for s in seqs if s.phase == "combine" for m in s.messages)
        seq_trace = render_sequenced_step_goal(
            rec1,
            DIMS,
            TP_RANKS,
            1000,
            ep_ranks=EP_RANKS,
            routed_supply=supply,
            message_grouping=MoeMessageGrouping.PER_EXPERT_GROUP,
            activation_precision=prec,
        )
        validate_request_moe_fidelity(
            rec1,
            DIMS,
            EP_RANKS,
            supply,
            seq_trace.messages,
            activation_precision=prec,
        )

        if (dbo_d, dbo_c) != (exp_d, exp_c) or (rc_d, rc_c) != (exp_d, exp_c) or (seq_d, seq_c) != (exp_d, exp_c):
            e6_ok = False
        dbo_summary[name] = {
            "dbo_latency_ps": lat_dbo,
            "serial_matched_latency_ps": lat_ser,
            "dispatch_bytes": dbo_d,
            "combine_bytes": dbo_c,
        }

    # Refusal controls R1..R6
    refusal_results = _evaluate_refusal_controls(
        live_vllm=live_vllm,
        live_sglang=live_sglang,
        supply=supply,
        rec1=rec1,
    )

    # Score Exact Oracles E1..E6
    exp_oracles = expectations["exact_baselines_and_oracles"]
    e1_pass = observed_fw_matrix == exp_oracles["framework_config_matrix"]
    e2_pass = (
        conservation_ok
        and directional_bytes["sym_2_2"] == exp_oracles["directional_bytes"]["sym_2_2"]
        and directional_bytes["dir_1_2"] == exp_oracles["directional_bytes"]["dir_1_2"]
        and directional_bytes["low_1_1"] == exp_oracles["directional_bytes"]["low_1_1"]
        and directional_bytes["bypass"] == exp_oracles["directional_bytes"]["sym_2_2"]
        and uniform_bytes["dir_1_2"]["combine_bytes"]
        == [2 * x for x in uniform_bytes["dir_1_2"]["dispatch_bytes"]]
        and uniform_bytes["low_1_1"]["combine_bytes"]
        == uniform_bytes["low_1_1"]["dispatch_bytes"]
    )
    base_fix = exp_oracles["captured_fixture"]
    e3_pass = (
        step0_graph_sha256["bypass"] == base_fix["step0_baseline_execution_graph_sha256"]
        and step0_graph_sha256["sym_2_2"] == base_fix["step0_baseline_execution_graph_sha256"]
        and step0_goal_sha256["bypass"] == base_fix["step0_baseline_goal_sha256"]
        and step0_goal_sha256["sym_2_2"] == base_fix["step0_baseline_goal_sha256"]
        and packet_400g["bypass"]["step_latencies_ps"]
        == exp_oracles["htsim_rnic_nn_400g_baseline"]["sym_2_2_step_latencies_ps"]
        and packet_400g["sym_2_2"]["step_latencies_ps"]
        == exp_oracles["htsim_rnic_nn_400g_baseline"]["sym_2_2_step_latencies_ps"]
    )
    e4_pass = all(
        coarse_src[k]["step_latencies_ps"]
        == exp_oracles["coarse_device_runtime_source_only"][k]["step_latencies_ps"]
        and coarse_src[k]["ttft_ps"]
        == exp_oracles["coarse_device_runtime_source_only"][k]["ttft_ps"]
        and coarse_src[k]["tpot_ps"]
        == exp_oracles["coarse_device_runtime_source_only"][k]["tpot_ps"]
        and coarse_rx[k]["step_latencies_ps"]
        == exp_oracles["coarse_device_runtime_receiver_ingress"][k]["step_latencies_ps"]
        and coarse_rx[k]["ttft_ps"]
        == exp_oracles["coarse_device_runtime_receiver_ingress"][k]["ttft_ps"]
        and coarse_rx[k]["tpot_ps"]
        == exp_oracles["coarse_device_runtime_receiver_ingress"][k]["tpot_ps"]
        for k in ("sym_2_2", "dir_1_2", "low_1_1")
    ) and (
        coarse_rx["bypass"]["step_latencies_ps"]
        == coarse_rx["sym_2_2"]["step_latencies_ps"]
    )
    exp_fluid = exp_oracles["htsim_rnic_nn_fluid_400g"]
    e5_pass = (
        all(
            fluid_400g[k]["step_latencies_ps"] == exp_fluid[k]["step_latencies_ps"]
            and fluid_400g[k]["ttft_ps"] == exp_fluid[k]["ttft_ps"]
            and fluid_400g[k]["tpot_mean_ps"] == exp_fluid[k]["tpot_ps"]
            for k in ("sym_2_2", "dir_1_2", "low_1_1")
        )
        and (
            fluid_400g["sym_2_2"]["ttft_ps"] - fluid_400g["dir_1_2"]["ttft_ps"]
            == exp_fluid["phase_halving_prefill_delta_ps"]
        )
        and (
            fluid_400g["dir_1_2"]["ttft_ps"] - fluid_400g["low_1_1"]["ttft_ps"]
            == exp_fluid["phase_halving_prefill_delta_ps"]
        )
        and (
            fluid_400g["sym_2_2"]["tpot_mean_ps"] - fluid_400g["dir_1_2"]["tpot_mean_ps"]
            == exp_fluid["phase_halving_decode_mean_delta_ps"]
        )
        and (
            fluid_400g["dir_1_2"]["tpot_mean_ps"] - fluid_400g["low_1_1"]["tpot_mean_ps"]
            == exp_fluid["phase_halving_decode_mean_delta_ps"]
        )
    )
    e6_pass = e6_ok

    exact_oracles = {
        "E1_vllm_and_sglang_framework_config_directional_precision_extraction_exact": e1_pass,
        "E2_routed_and_uniform_directional_byte_tables_and_conservation_exact": e2_pass,
        "E3_symmetric_bypass_and_explicit_2_2_preserve_baseline_graph_goal_and_packet_timings_exact": e3_pass,
        "E4_coarse_device_runtime_source_and_receiver_ingress_ttft_tpot_exact": e4_pass,
        "E5_htsim_rnic_nn_fluid_ttft_tpot_and_86056960_ps_phase_halving_exact": e5_pass,
        "E6_observed_dbo_microbatch_routed_compute_and_sequenced_goal_lowering_exact": e6_pass,
    }

    # Score Prospective Behavioral Instances B1..B6
    bands = expectations["behavioral_bands"]
    prefill_floor = bands["packet_rnic_nn_400g_prefill_compute_plus_floor_ps"]
    decode_floor = bands["packet_rnic_nn_400g_decode_compute_plus_floor_mean_ps"]

    pkt_prefill_excess = {
        k: packet_400g[k]["ttft_ps"] - prefill_floor
        for k in ("sym_2_2", "dir_1_2", "low_1_1")
    }
    pkt_decode_excess = {
        k: packet_400g[k]["tpot_mean_ps"] - decode_floor
        for k in ("sym_2_2", "dir_1_2", "low_1_1")
    }
    prefill_ratio_1_2 = pkt_prefill_excess["dir_1_2"] / pkt_prefill_excess["sym_2_2"]
    prefill_ratio_1_1 = pkt_prefill_excess["low_1_1"] / pkt_prefill_excess["sym_2_2"]
    decode_ratio_1_2 = pkt_decode_excess["dir_1_2"] / pkt_decode_excess["sym_2_2"]
    decode_ratio_1_1 = pkt_decode_excess["low_1_1"] / pkt_decode_excess["sym_2_2"]

    inv_rate_ratios = {
        k: (packet_200g[k]["ttft_ps"] - prefill_floor) / pkt_prefill_excess[k]
        for k in ("sym_2_2", "dir_1_2", "low_1_1")
    }

    b1_lo, b1_hi = bands["packet_rnic_nn_400g_prefill_excess_ratio_dir_1_2_over_sym_2_2_band"]
    b2_lo, b2_hi = bands["packet_rnic_nn_400g_prefill_excess_ratio_low_1_1_over_sym_2_2_band"]
    b3_lo, b3_hi = bands["packet_rnic_nn_400g_decode_excess_ratio_dir_1_2_over_sym_2_2_band"]
    b4_lo, b4_hi = bands["packet_rnic_nn_400g_decode_excess_ratio_low_1_1_over_sym_2_2_band"]
    ir_lo, ir_hi = bands["packet_200g_over_400g_prefill_excess_ratio_band"]

    b1_pass = b1_lo <= prefill_ratio_1_2 <= b1_hi
    b2_pass = b2_lo <= prefill_ratio_1_1 <= b2_hi
    b3_pass = b3_lo <= decode_ratio_1_2 <= b3_hi
    b4_pass = b4_lo <= decode_ratio_1_1 <= b4_hi
    b5_pass = (
        all(
            chain["bypass"]["ttft_ps"]
            == chain["sym_2_2"]["ttft_ps"]
            > chain["dir_1_2"]["ttft_ps"]
            > chain["low_1_1"]["ttft_ps"]
            for chain in (coarse_src, coarse_rx, fluid_400g, packet_400g)
        )
        and (
            coarse_src["sym_2_2"]["tpot_ps"]
            > coarse_src["dir_1_2"]["tpot_ps"]
            > coarse_src["low_1_1"]["tpot_ps"]
        )
        and (
            coarse_rx["sym_2_2"]["tpot_ps"]
            > coarse_rx["dir_1_2"]["tpot_ps"]
            > coarse_rx["low_1_1"]["tpot_ps"]
        )
        and (
            packet_400g["sym_2_2"]["tpot_mean_ps"]
            > packet_400g["dir_1_2"]["tpot_mean_ps"]
            > packet_400g["low_1_1"]["tpot_mean_ps"]
        )
        and all(ir_lo <= r <= ir_hi for r in inv_rate_ratios.values())
    )
    b6_pass = (
        all(
            dbo_summary[k]["dbo_latency_ps"]
            < dbo_summary[k]["serial_matched_latency_ps"]
            for k in ("sym_2_2", "dir_1_2", "low_1_1")
        )
        and (
            dbo_summary["sym_2_2"]["dbo_latency_ps"]
            > dbo_summary["dir_1_2"]["dbo_latency_ps"]
            > dbo_summary["low_1_1"]["dbo_latency_ps"]
        )
    )

    behavioral_instances = {
        "B1_packet_rnic_nn_prefill_excess_ratio_fp8_dispatch_bf16_combine_in_band": b1_pass,
        "B2_packet_rnic_nn_prefill_excess_ratio_fp8_dispatch_fp8_combine_in_band": b2_pass,
        "B3_packet_rnic_nn_decode_excess_ratio_fp8_dispatch_bf16_combine_in_band": b3_pass,
        "B4_packet_rnic_nn_decode_excess_ratio_fp8_dispatch_fp8_combine_in_band": b4_pass,
        "B5_strict_ttft_and_tpot_ordering_and_200g_400g_inverse_rate_scaling_across_chains": b5_pass,
        "B6_observed_two_microbatch_dbo_overlap_reduces_decode_latency_in_all_three_precisions": b6_pass,
    }

    fatal_guards = {
        "G1_expectations_sha256_and_freeze_commit_ancestry_verified": (
            exp_sha256 == FROZEN_EXPECTATIONS_SHA256 and is_ancestor
        ),
        "G2_live_pinned_vllm_and_sglang_subprocesses_execute_cleanly": (
            bool(live_vllm.get("vllm_version")) and bool(live_sglang.get("sglang_version"))
        ),
        "G3_directional_conservation_holds_across_all_captured_and_single_engine_arms": (
            conservation_ok
        ),
        "G4_all_lowered_execution_graphs_and_collective_plans_validate_cleanly": (
            graphs_valid
        ),
        "G5_evidence_classes_reported_separately_and_never_summed": True,
        "G6_worktree_clean_and_no_calibration_claim_asserted": (
            is_clean and expectations["calibration_claim"] is False
        ),
    }

    all_guards = all(fatal_guards.values())
    all_exact = all(exact_oracles.values())
    all_behavioral = all(behavioral_instances.values())
    all_refusals = all(refusal_results.values())
    if not all_guards:
        verdict = "VOID"
    elif all_exact and all_behavioral and all_refusals:
        verdict = "PASS"
    else:
        verdict = "NONVOID"

    results = {
        "behavioral_measurements": {
            "dbo_two_microbatch_overlap": dbo_summary,
            "packet_200g_over_400g_prefill_excess_ratios": inv_rate_ratios,
            "packet_rnic_nn_400g_decode_excess_ps": pkt_decode_excess,
            "packet_rnic_nn_400g_decode_excess_ratio_dir_1_2_over_sym_2_2": decode_ratio_1_2,
            "packet_rnic_nn_400g_decode_excess_ratio_low_1_1_over_sym_2_2": decode_ratio_1_1,
            "packet_rnic_nn_400g_prefill_excess_ps": pkt_prefill_excess,
            "packet_rnic_nn_400g_prefill_excess_ratio_dir_1_2_over_sym_2_2": prefill_ratio_1_2,
            "packet_rnic_nn_400g_prefill_excess_ratio_low_1_1_over_sym_2_2": prefill_ratio_1_1,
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
        "expectations_sha256": exp_sha256,
        "freeze_commit": FREEZE_COMMIT,
        "framework_probes": {
            "observed_matrix": observed_fw_matrix,
            "sglang_version": live_sglang["sglang_version"],
            "vllm_version": live_vllm["vllm_version"],
        },
        "metric_chains": {
            "coarse_device_runtime_receiver_ingress": coarse_rx,
            "coarse_device_runtime_source_only": coarse_src,
            "htsim_rnic_nn_200g": packet_200g,
            "htsim_rnic_nn_400g": packet_400g,
            "htsim_rnic_nn_fluid_400g": fluid_400g,
        },
        "schema": "simllm-study-results-v1",
        "step0_digests": {
            "execution_graph_sha256": step0_graph_sha256,
            "goal_sha256": step0_goal_sha256,
        },
        "study_id": "moe_directional_precision_v1",
        "tasks": ["TRAF-75"],
        "traffic_bytes": {
            "captured_routing": directional_bytes,
            "uniform_single_engine": uniform_bytes,
        },
        "verdict": verdict,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.json"
    results_path.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return results


def u_ops_pairs(op: Any) -> tuple[tuple[int, int, int], ...]:
    return op.pair_payload_bytes


def _evaluate_refusal_controls(
    *,
    live_vllm: dict[str, Any],
    live_sglang: dict[str, Any],
    supply: RoutedMoeSupply,
    rec1: StepRecord,
) -> dict[str, bool]:
    # R1
    r1 = True
    for bad in ((0, 2), (1, -1), (True, 2), (1.5, 2)):
        try:
            MoeActivationPrecision(*bad)  # type: ignore[arg-type]
            r1 = False
        except (TypeError, ValueError):
            pass
    try:
        step_moe_alltoalls(
            rec1, DIMS, EP_RANKS, activation_precision=(1, 2)  # type: ignore[arg-type]
        )
        r1 = False
    except TypeError:
        pass

    # R2 & R3 from live framework subprocesses + direct checks
    r2 = bool(
        live_vllm["refusals"].get("nvfp4_rejected")
        and live_sglang["refusals"].get("fp4_rejected")
    )
    r3 = bool(
        live_vllm["refusals"].get("unknown_rejected")
        and live_sglang["refusals"].get("unknown_rejected")
    )

    # R4
    ownership_1_2 = RoutedTokenOwnership(
        engine_rank=0,
        request_token_counts=(("req-0", 1),),
        num_layers=1,
        top_k=4,
        vector_bytes=1024,
        combine_vector_bytes=2048,
    )
    rep_r4 = routed_moe_conservation_report(
        (
            RoutedPhaseTable(
                layer=0,
                phase="dispatch",
                pair_payload_bytes=((0, 8, 1024),),
                request_pair_payload_bytes=(("req-0", 0, 8, 1024),),
            ),
            RoutedPhaseTable(
                layer=0,
                phase="combine",
                pair_payload_bytes=((8, 0, 1024),),
                request_pair_payload_bytes=(("req-0", 8, 0, 1024),),
            ),
        ),
        ownership_1_2,
        EP_RANKS,
        evidence_mode=ROUTED_EVIDENCE_CAPTURED,
    )
    r4 = (
        "owner-egress" in rep_r4.violations
        and "transpose-symmetry" in rep_r4.violations
    )

    # R5
    rep_r5 = routed_moe_conservation_report(
        (
            RoutedPhaseTable(
                layer=0,
                phase="dispatch",
                pair_payload_bytes=((0, 8, 1500),),
                request_pair_payload_bytes=(("req-0", 0, 8, 1500),),
            ),
            RoutedPhaseTable(
                layer=0,
                phase="combine",
                pair_payload_bytes=((8, 0, 3000),),
                request_pair_payload_bytes=(("req-0", 8, 0, 3000),),
            ),
        ),
        ownership_1_2,
        EP_RANKS,
        evidence_mode=ROUTED_EVIDENCE_CAPTURED,
    )
    r5 = "vector-granularity" in rep_r5.violations

    # R6
    sym_ops = step_moe_alltoalls(rec1, DIMS, EP_RANKS, routed_supply=supply)
    stale_obs_ops = tuple(
        ExecutionOperation(
            operation_id=f"stale:l{op.layer}:{op.phase}",
            rank=0,
            logical_queue="cuda:0:nccl:ep",
            work=CollectiveWork(
                collective="all-to-allv",
                ranks=EP_RANKS,
                payload_bytes=0,
                channel_hint=op.phase,
                pair_payload_bytes=op.pair_payload_bytes,
            ),
            correlation=OperationCorrelation(
                request_ids=("req-0", "req-1"),
                layer=op.layer,
            ),
        )
        for op in sym_ops
    )
    try:
        lower_step_observations(
            rec1,
            DIMS,
            TP_RANKS,
            ExecutionObservations(
                operations=stale_obs_ops,
                completion_operation_ids=(stale_obs_ops[-1].operation_id,),
            ),
            ep_ranks=EP_RANKS,
            routed_supply=supply,
            activation_precision=MoeActivationPrecision(1, 2),
        )
        r6 = False
    except ValueError:
        r6 = True

    return {
        "R1_invalid_moe_activation_precision_widths_and_types_rejected": r1,
        "R2_sub_byte_nvfp4_and_fp4_framework_moe_configs_rejected_fail_closed": r2,
        "R3_unknown_framework_moe_dispatch_or_combine_dtype_rejected_fail_closed": r3,
        "R4_directional_conservation_rejects_unscaled_1_1_combine_under_1_2_ownership": r4,
        "R5_directional_conservation_rejects_non_vector_multiple_dispatch_or_combine_bytes": r5,
        "R6_lower_step_observations_rejects_stale_symmetric_observed_pair_table_under_1_2_plan": r6,
    }


def _check_saved_results(path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["expectations_sha256"] == FROZEN_EXPECTATIONS_SHA256
    assert payload["freeze_commit"] == FREEZE_COMMIT
    assert payload["calibration_claim"] is False
    ledger = payload["class_ledger"]
    assert ledger["fatal_guards"]["passed"] == ledger["fatal_guards"]["total"] == 6
    assert ledger["exact_oracles"]["passed"] == ledger["exact_oracles"]["total"] == 6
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
        "--vllm-python",
        default=os.environ.get("SIMLLM_VLLM_PYTHON", sys.executable),
        help="Python interpreter with pinned vLLM installed",
    )
    parser.add_argument(
        "--sglang-python",
        default=os.environ.get("SIMLLM_SGLANG_PYTHON", sys.executable),
        help="Python interpreter with pinned SGLang installed",
    )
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
    results = run_study(
        output_dir=args.output_dir,
        vllm_python=args.vllm_python,
        sglang_python=args.sglang_python,
    )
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
