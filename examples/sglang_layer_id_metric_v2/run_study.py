"""Run the pre-registered SGL-16 metric-chain and strict-subset layer-audit study."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import types
from array import array
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
TRACKED_GRANITE_FIXTURE = (
    REPOSITORY_ROOT
    / "examples"
    / "sglang_composed_deployment_v1"
    / "fixtures"
    / "routing-trace.jsonl"
)

INITIAL_EXPECTATIONS_FREEZE_COMMIT = "25f409428e318a5dcf2b41e0e8982ea181f73db0"
EXPECTATIONS_FREEZE_COMMIT = "4eaf06a984b323c82cca6f0b747beef21cde9295"
EXPECTATIONS_SHA256 = (
    "d10189595d11d0df080a40af6f6023d3b5b35ff89395f5e5eab208de4eed9b44"
)
PINNED_SGLANG_COMMIT = "bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3"
GRANITE_MODEL_ID = "ibm-granite/granite-3.0-1b-a400m-instruct"
GRANITE_MODEL_REVISION = "ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445"
GRANITE_ROUTING_FIXTURE_SHA256 = (
    "da0096b696564f365003d11565f4cbc5bed33ab47f7236c52b3ca7c989fd4982"
)

ENGINE_SEED = 173
TORCH_NUM_THREADS = 8
ARRIVAL_SPACING_PS = 1_000_000_000
LINK_400G = 400_000_000_000
LINK_100G = 100_000_000_000
ROOFLINE_EFFICIENCY = 0.7
PROPAGATION_PER_ARTIFACT_PS = 2_000_000

_GOAL_SEND_RE = re.compile(r"\bsend\s+(\d+)b\s+to\s+(\d+)\b")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _git_head(root: Path) -> str:
    completed = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _is_ancestor(commit: str, root: Path = REPOSITORY_ROOT) -> bool:
    completed = subprocess.run(
        ["git", "-C", str(root), "merge-base", "--is-ancestor", commit, "HEAD"],
        check=False,
    )
    return completed.returncode == 0


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _short_prompt(length: int, offset: int = 0) -> tuple[int, ...]:
    return tuple(1000 + 100 * offset + step for step in range(length))


def _long_prompt(length: int) -> tuple[int, ...]:
    return tuple(1500 + step for step in range(length))


def _copy_tokenizer_assets(granite_model: Path, target_dir: Path) -> None:
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
    ):
        src = granite_model / name
        if src.is_file():
            shutil.copyfile(src, target_dir / name)


def _materialize_synthetic_models(granite_model: Path, models_dir: Path) -> dict[str, Path]:
    """Build deterministic Mixtral and strict-subset GLM4-MoE snapshots inside output_dir."""

    import torch
    from transformers import (
        Glm4MoeConfig,
        Glm4MoeForCausalLM,
        MixtralConfig,
        MixtralForCausalLM,
    )

    mixtral_dir = models_dir / "mixtral_4l_sibling"
    glm4_dir = models_dir / "glm4_moe_4l_subset_2_3"
    if not (mixtral_dir / "config.json").is_file():
        mixtral_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(ENGINE_SEED)
        m_cfg = MixtralConfig(
            vocab_size=49155,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_local_experts=8,
            num_experts_per_tok=2,
            max_position_embeddings=512,
            eos_token_id=0,
            bos_token_id=0,
            pad_token_id=0,
            tie_word_embeddings=False,
        )
        m_model = MixtralForCausalLM(m_cfg)
        with torch.no_grad():
            m_model.lm_head.weight[0].fill_(-1e4)
            m_model.lm_head.weight[49152:49155].fill_(-1e4)
        m_model.save_pretrained(mixtral_dir, safe_serialization=True)
        _copy_tokenizer_assets(granite_model, mixtral_dir)

    if not (glm4_dir / "config.json").is_file():
        glm4_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(ENGINE_SEED)
        g_cfg = Glm4MoeConfig(
            vocab_size=49155,
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            n_routed_experts=8,
            n_shared_experts=0,
            num_experts_per_tok=2,
            n_group=1,
            topk_group=1,
            first_k_dense_replace=2,
            norm_topk_prob=True,
            max_position_embeddings=512,
            eos_token_id=0,
            bos_token_id=0,
            pad_token_id=0,
            tie_word_embeddings=False,
        )
        g_model = Glm4MoeForCausalLM(g_cfg)
        with torch.no_grad():
            g_model.lm_head.weight[0].fill_(-1e4)
            g_model.lm_head.weight[49152:49155].fill_(-1e4)
        g_model.save_pretrained(glm4_dir, safe_serialization=True)
        _copy_tokenizer_assets(granite_model, glm4_dir)

    return {"mixtral": mixtral_dir, "glm4_subset": glm4_dir}


CAPTURE_CELLS: dict[str, dict[str, Any]] = {
    "granite_short": {
        "arch": "granite",
        "requests": [("s0", _short_prompt(8, 0), 4)],
        "max_total_tokens": 256,
        "context_length": 512,
        "max_running_requests": 2,
        "layer_audit": True,
    },
    "granite_short_audit_off": {
        "arch": "granite",
        "requests": [("s0", _short_prompt(8, 0), 4)],
        "max_total_tokens": 256,
        "context_length": 512,
        "max_running_requests": 2,
        "layer_audit": False,
    },
    "granite_long": {
        "arch": "granite",
        "requests": [("l0", _long_prompt(96), 8)],
        "max_total_tokens": 256,
        "context_length": 512,
        "max_running_requests": 2,
        "layer_audit": True,
    },
    "granite_preempt": {
        "arch": "granite",
        "requests": [(f"p{k}", _short_prompt(8, k), 20) for k in range(8)],
        "max_total_tokens": 96,
        "context_length": 512,
        "max_running_requests": 8,
        "layer_audit": True,
    },
    "mixtral_short": {
        "arch": "mixtral",
        "requests": [("ms0", _short_prompt(8, 0), 4)],
        "max_total_tokens": 256,
        "context_length": 512,
        "max_running_requests": 2,
        "layer_audit": True,
    },
    "mixtral_long": {
        "arch": "mixtral",
        "requests": [("ml0", _long_prompt(32), 4)],
        "max_total_tokens": 256,
        "context_length": 512,
        "max_running_requests": 2,
        "layer_audit": True,
    },
    "mixtral_closed_loop": {
        "arch": "mixtral",
        "requests": [(f"m{k}", _short_prompt(8, k), 6) for k in range(4)],
        "max_total_tokens": 512,
        "context_length": 512,
        "max_running_requests": 8,
        "layer_audit": True,
    },
    "glm4_subset_short": {
        "arch": "glm4_subset",
        "requests": [("gs0", _short_prompt(8, 0), 4)],
        "max_total_tokens": 256,
        "context_length": 512,
        "max_running_requests": 2,
        "layer_audit": True,
    },
    "glm4_subset_long": {
        "arch": "glm4_subset",
        "requests": [("gl0", _long_prompt(32), 4)],
        "max_total_tokens": 256,
        "context_length": 512,
        "max_running_requests": 2,
        "layer_audit": True,
    },
}


METRIC_CELLS: dict[str, dict[str, Any]] = {
    "granite_linear_fluid_400g": {
        "arch": "granite",
        "placement_mode": "linear",
        "layer_perm": "identity",
        "profile": "rnic-nn-fluid",
        "link_bps": LINK_400G,
    },
    "granite_cyclic_true_fluid_400g": {
        "arch": "granite",
        "placement_mode": "cyclic",
        "layer_perm": "identity",
        "profile": "rnic-nn-fluid",
        "link_bps": LINK_400G,
    },
    "granite_cyclic_shift1_fluid_400g": {
        "arch": "granite",
        "placement_mode": "cyclic",
        "layer_perm": "shift1",
        "profile": "rnic-nn-fluid",
        "link_bps": LINK_400G,
    },
    "granite_cyclic_rev_fluid_400g": {
        "arch": "granite",
        "placement_mode": "cyclic",
        "layer_perm": "reverse",
        "profile": "rnic-nn-fluid",
        "link_bps": LINK_400G,
    },
    "granite_cyclic_true_packet_400g": {
        "arch": "granite",
        "placement_mode": "cyclic",
        "layer_perm": "identity",
        "profile": "rnic-nn",
        "link_bps": LINK_400G,
    },
    "granite_cyclic_rev_packet_400g": {
        "arch": "granite",
        "placement_mode": "cyclic",
        "layer_perm": "reverse",
        "profile": "rnic-nn",
        "link_bps": LINK_400G,
    },
    "granite_cyclic_true_packet_100g": {
        "arch": "granite",
        "placement_mode": "cyclic",
        "layer_perm": "identity",
        "profile": "rnic-nn",
        "link_bps": LINK_100G,
    },
    "mixtral_linear_fluid_400g": {
        "arch": "mixtral",
        "placement_mode": "linear",
        "layer_perm": "identity",
        "profile": "rnic-nn-fluid",
        "link_bps": LINK_400G,
    },
    "mixtral_linear_packet_100g": {
        "arch": "mixtral",
        "placement_mode": "linear",
        "layer_perm": "identity",
        "profile": "rnic-nn",
        "link_bps": LINK_100G,
    },
}


def _run_child_capture(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(REPOSITORY_ROOT))
    from simllm.preplay import (
        FrameworkOracleRequest,
        PromptFormat,
        SglangCpuRunner,
    )

    spec = CAPTURE_CELLS[args.child_capture]
    models = {
        "granite": args.granite_model,
        "mixtral": args.output_dir / "models" / "mixtral_4l_sibling",
        "glm4_subset": args.output_dir / "models" / "glm4_moe_4l_subset_2_3",
    }
    model_dir = models[spec["arch"]]
    model_id = (
        GRANITE_MODEL_ID
        if spec["arch"] == "granite"
        else f"synthetic/{spec['arch']}"
    )
    model_rev = (
        GRANITE_MODEL_REVISION
        if spec["arch"] == "granite"
        else hashlib.sha256((model_dir / "config.json").read_bytes()).hexdigest()[:40]
    )
    cell_dir = args.output_dir / "captures" / args.child_capture
    cell_dir.mkdir(parents=True, exist_ok=True)
    runner = SglangCpuRunner(
        model_id=model_id,
        model_revision=model_rev,
        model_path=model_dir,
        tokenizer_sha256=_sha256(model_dir / "tokenizer.json"),
        observed_source=_git_head(args.sglang_source),
        authored_against_source=PINNED_SGLANG_COMMIT,
        dtype="float32",
        torch_num_threads=TORCH_NUM_THREADS,
        engine_seed=ENGINE_SEED,
        layer_audit=bool(spec["layer_audit"]),
    )
    requests = [
        FrameworkOracleRequest(
            request_id=rid,
            prompt_sha256=hashlib.sha256(
                json.dumps(list(tokens)).encode("utf-8")
            ).hexdigest(),
            prompt_format=PromptFormat.TEXT,
            input_token_ids=tuple(tokens),
            max_new_tokens=max_new,
        )
        for rid, tokens, max_new in spec["requests"]
    ]
    runner.capture(
        requests,
        cell_dir / "trace.jsonl",
        max_total_tokens=spec["max_total_tokens"],
        context_length=spec["context_length"],
        max_running_requests=spec["max_running_requests"],
        page_size=1,
        overwrite=True,
        observation_path=cell_dir / "observations.jsonl",
        raw_response_path=cell_dir / "responses.json",
    )


def _prepare_granite_max6_trace(target_path: Path) -> Path:
    """Slice p0..p3 of the pinned tracked Granite trace to max_new_tokens=6."""

    from simllm.preplay.framework_schema import StopReason
    from simllm.preplay.framework_trace import (
        read_framework_preplay_trace,
        write_framework_preplay_trace,
    )

    if target_path.is_file():
        return target_path
    source = read_framework_preplay_trace(TRACKED_GRANITE_FIXTURE)
    selected = []
    for req in source.requests:
        if req.request_id not in {"p0", "p1", "p2", "p3"}:
            continue
        selected.append(
            replace(
                req,
                max_new_tokens=6,
                output_token_ids=req.output_token_ids[:6],
                output_length=6,
                stop_reason=StopReason.LENGTH_CAP,
                matched_stop_string=None,
                decode_dispatch=req.decode_dispatch[:5],
            )
        )
    kv_subset = tuple(
        replace(ev, sequence=idx)
        for idx, ev in enumerate(
            ev
            for ev in source.kv_events
            if ev.request_id in {None, "p0", "p1", "p2", "p3"}
        )
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    return write_framework_preplay_trace(
        target_path,
        replace(source, requests=tuple(selected), kv_events=kv_subset),
        overwrite=True,
    )


def _permute_routed_experts(routed: Any, mode: str) -> Any:
    from simllm.preplay import RoutedLayer

    if mode == "identity":
        return routed
    num_layers = len(routed.moe_layer_indices)
    new_requests = []
    for req in routed.requests:
        new_tokens = []
        for tok in req.tokens:
            by_layer = {entry.layer_index: entry.expert_ids for entry in tok.layers}
            remapped = []
            for l_idx in routed.moe_layer_indices:
                if mode == "shift1":
                    src = (l_idx + 1) % num_layers
                elif mode == "reverse":
                    src = (num_layers - 1) - l_idx
                else:
                    raise ValueError(f"unknown layer_perm {mode!r}")
                remapped.append(
                    RoutedLayer(layer_index=l_idx, expert_ids=by_layer[src])
                )
            new_tokens.append(replace(tok, layers=tuple(remapped)))
        new_requests.append(replace(req, tokens=tuple(new_tokens)))
    return replace(routed, requests=tuple(new_requests))


def _build_manifest_for_metric_cell(
    *,
    num_layers: int,
    num_experts: int,
    ep_world: int,
    placement_mode: str,
) -> Any:
    from simllm.placement import (
        DeclaredExpertLayout,
        PlacementManifest,
        declared_sglang_manifest,
    )

    base = declared_sglang_manifest(
        tp=ep_world,
        pp=1,
        ep_size=ep_world,
        nodes=ep_world,
        gpus_per_node=1,
        framework_version="0.5.19.dev345+gbfeae4e79",
        experts=DeclaredExpertLayout(
            num_layers=num_layers,
            moe_layers=tuple(range(num_layers)),
            num_experts=num_experts,
            placement_strategy="linear",
            placement_epoch=0,
        ),
    )
    if placement_mode == "linear":
        return base
    if placement_mode != "cyclic":
        raise ValueError(f"unknown placement_mode {placement_mode!r}")

    per_rank = num_experts // ep_world
    rotated_ranks = []
    for placement in base.ranks:
        rank_id = placement.global_rank
        local_map: dict[int, list[int]] = {}
        for layer in range(num_layers):
            owned = [
                expert
                for expert in range(num_experts)
                if ((expert // per_rank) + layer) % ep_world == rank_id
            ]
            local_map[layer] = owned
        rotated_ranks.append(replace(placement, local_expert_ids=local_map))
    return PlacementManifest(
        ranks=rotated_ranks,
        source=base.source,
        framework=base.framework,
        framework_version=base.framework_version,
    )


def _sum_goal_send_bytes(goal_dir: Path) -> int:
    total = 0
    for goal_file in sorted(goal_dir.glob("*.goal")):
        for line in goal_file.read_text(encoding="utf-8").splitlines():
            match = _GOAL_SEND_RE.search(line)
            if match is not None:
                total += int(match.group(1))
    return total


def _run_child_metric_cell(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(REPOSITORY_ROOT))
    os.environ["SIMLLM_HTSIM_RNIC"] = str(args.htsim_rnic)
    if args.txt2bin is not None:
        os.environ["SIMLLM_TXT2BIN"] = str(args.txt2bin)

    import torch

    from simllm.adapters.sglang import (
        SglangSchedulerPump,
        SimWorkerConfig,
        build_in_process_scheduler,
        configure,
        install,
        latest_worker,
        reset_configuration,
        tokenized_generate_request,
    )
    from simllm.backends import (
        HtsimRequestMetricReducer,
        HtsimStepSink,
        HtsimStepSinkConfig,
        attribute_step_detail,
    )
    from simllm.compute import ModelDims
    from simllm.core import EventPhase, RequestBookkeeper
    from simllm.preplay import (
        RequestArrival,
        join_framework_arrivals,
        project_framework_routing,
        read_replay_oracle_requests,
        write_preplay_replay_run,
    )
    from simllm.traffic import ExpertPlacementSnapshot, RoutedMoeSupply, step_moe_alltoalls
    from simllm.workload import AdmissionMode, RequestAdmissionGate

    torch.set_num_threads(TORCH_NUM_THREADS)
    name = args.child_metric
    spec = METRIC_CELLS[name]
    cell_dir = args.output_dir / "metric_cells" / name
    cell_dir.mkdir(parents=True, exist_ok=True)

    if spec["arch"] == "granite":
        model_dir = args.granite_model
        trace_path = _prepare_granite_max6_trace(
            args.output_dir / "traces" / "granite_p0_p3_max6.jsonl"
        )
        request_ids = ("p0", "p1", "p2", "p3")
        ep_world = 8
        dims = ModelDims(
            num_layers=24,
            hidden_size=1024,
            intermediate_size=512,
            num_heads=16,
            num_kv_heads=8,
            head_size=64,
            vocab_size=49155,
            dtype_bytes=2,
            num_experts=32,
            top_k=8,
            moe_intermediate_size=512,
            local_num_experts=32 // ep_world,
        )
    else:
        model_dir = args.output_dir / "models" / "mixtral_4l_sibling"
        trace_path = (
            args.output_dir / "captures" / "mixtral_closed_loop" / "trace.jsonl"
        )
        request_ids = ("m0", "m1", "m2", "m3")
        ep_world = 4
        dims = ModelDims(
            num_layers=4,
            hidden_size=64,
            intermediate_size=128,
            num_heads=4,
            num_kv_heads=2,
            head_size=16,
            vocab_size=49155,
            dtype_bytes=2,
            num_experts=8,
            top_k=2,
            moe_intermediate_size=128,
            local_num_experts=8 // ep_world,
        )

    arrivals_map = {
        rid: idx * ARRIVAL_SPACING_PS for idx, rid in enumerate(request_ids)
    }
    arrivals = tuple(
        RequestArrival(request_id=rid, arrived_at_ps=arrivals_map[rid])
        for rid in request_ids
    )
    replay_bookkeeper = RequestBookkeeper()
    joined_run = join_framework_arrivals(
        arrivals, trace_path, replay_bookkeeper
    ).run
    replay_path = write_preplay_replay_run(
        joined_run, cell_dir / "joined-replay.json"
    )
    oracles = read_replay_oracle_requests(
        trace_path, trace_schema="simllm-preplay-trace-v2"
    )

    routed = _permute_routed_experts(
        project_framework_routing(trace_path),
        spec["layer_perm"],
    )
    manifest = _build_manifest_for_metric_cell(
        num_layers=dims.num_layers,
        num_experts=dims.num_experts,
        ep_world=ep_world,
        placement_mode=spec["placement_mode"],
    )
    ep_ranks = tuple(range(ep_world))
    snapshot = ExpertPlacementSnapshot.from_manifest(manifest, ep_ranks)
    supply = RoutedMoeSupply(
        engine_rank=0,
        routed_experts=routed,
        placements=(snapshot,),
        step_placement_epochs=tuple((step, 0) for step in range(512)),
    )

    htsim_dir = cell_dir / "htsim"
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile=spec["profile"],
            tp_ranks=(0,),
            dims=dims,
            workdir=htsim_dir,
            ep_ranks=ep_ranks,
            linkspeed_bps=spec["link_bps"],
            routed_moe_supply=supply,
            placement_manifest=manifest,
            emit_packet_breakdown=True,
        )
    )

    install()
    reset_configuration()
    configure(
        step_sink=sink,
        dims=dims,
        config=SimWorkerConfig(
            mode="virtual",
            efficiency=ROOFLINE_EFFICIENCY,
            replay_run_path=str(replay_path),
            step_records_path=str(cell_dir / "steps.jsonl"),
        ),
    )
    scheduler = build_in_process_scheduler(
        model_path=str(model_dir),
        device="cpu",
        dtype="float32",
        tp_size=1,
        page_size=1,
        context_length=512,
        max_total_tokens=4096,
        max_running_requests=8,
        chunked_prefill_size=-1,
        random_seed=ENGINE_SEED,
    )
    worker = latest_worker()
    if worker is None or worker.step_sink is not sink:
        raise RuntimeError("SimTpModelWorker did not bind HtsimStepSink")

    pump = SglangSchedulerPump(scheduler)
    gate = RequestAdmissionGate(
        worker.clock,
        replay_bookkeeper,
        mode=AdmissionMode.ARRIVAL_GATED,
    )

    def submit_arrival(arrival: Any) -> None:
        oracle = oracles[arrival.request_id]
        pump.submit(
            [
                tokenized_generate_request(
                    request_id=arrival.request_id,
                    input_token_ids=oracle.input_token_ids,
                    max_new_tokens=len(oracle.output_token_ids),
                    tokenizer=getattr(scheduler, "tokenizer", None),
                )
            ]
        )

    steps_executed = 0
    while gate.has_pending or pump.has_unfinished_requests:
        gate.admit_ready(submit_arrival)
        if pump.has_unfinished_requests:
            outcome = pump.step()
            steps_executed += 1
            if steps_executed > 256:
                raise RuntimeError("pump exceeded 256 steps without completing")
            if not outcome.ran_batch and pump.has_unfinished_requests:
                raise RuntimeError(
                    "the scheduler ran no batch while requests were unfinished"
                )
        elif gate.has_pending:
            gate.advance_to_next_arrival()

    records = list(worker.step_records)
    results = list(worker.step_results)
    if (
        not records
        or len(records) != len(results)
        or len(records) != len(sink.packet_breakdowns)
    ):
        raise RuntimeError("step records disagree with results or packet breakdowns")

    reducer = HtsimRequestMetricReducer(arrivals_map)
    step_summaries: list[dict[str, Any]] = []
    planned_routed_bytes = 0
    total_completion_events = 0
    conservation_ok = True
    fluid_closed_form_ok = True

    ps_per_byte = 8_000_000_000_000 // int(spec["link_bps"])
    for idx, (record, step_res) in enumerate(zip(records, results, strict=True)):
        if step_res is None:
            raise RuntimeError(f"step {record.step_index} produced no StepResult")
        breakdown_proj = sink.packet_breakdowns[idx]
        loc = sink.locality_outcomes[idx]
        exec_res = breakdown_proj.execution_result
        step_latency_ps = step_res.step_latency_ps
        step_detail = attribute_step_detail(
            step_res, loc, packet_breakdown=breakdown_proj
        )
        reducer.consume(
            record, step_res, loc, packet_breakdown=breakdown_proj
        )

        events = exec_res.events
        total_completion_events += len(events)
        completed_events = [
            ev for ev in events if ev.phase is EventPhase.COMPLETED
        ]
        if (
            not events
            or len(events) != 5 * len(breakdown_proj.visits)
            or exec_res.completed_at_ps != step_res.completed_at_ps
            or step_res.completed_at_ps - record.virtual_time_ps != step_latency_ps
            or completed_events[-1].timestamp_ps != exec_res.completed_at_ps
            or breakdown_proj.breakdown.operation_latency_ps != step_latency_ps
            or step_detail.attribution.total_ps != step_latency_ps
            or step_detail.media.nvlink_ps != 0
        ):
            conservation_ok = False

        moe_ops = step_moe_alltoalls(
            record, dims, ep_ranks, routed_supply=supply
        )
        step_bytes = sum(
            size
            for op in moe_ops
            for _src, _dst, size in op.pair_payload_bytes
        )
        planned_routed_bytes += step_bytes
        if spec["profile"] == "rnic-nn-fluid":
            expected_fabric_ps = (
                step_bytes * ps_per_byte
                + 2 * dims.num_layers * PROPAGATION_PER_ARTIFACT_PS
            )
            tie_tick_ps = step_detail.media.fabric_ps - expected_fabric_ps
            if not (0 <= tie_tick_ps <= 2 * dims.num_layers):
                fluid_closed_form_ok = False

        step_summaries.append(
            {
                "completion_event_count": len(events),
                "fabric_ps": step_detail.media.fabric_ps,
                "kernel_ps": step_detail.media.kernel_ps,
                "routed_bytes": step_bytes,
                "step_index": record.step_index,
                "step_latency_ps": step_latency_ps,
                "terminal_completion_event_ps": exec_res.completed_at_ps,
            }
        )

    totals = {row.request_id: row for row in reducer.totals()}
    if set(totals) != set(request_ids):
        raise RuntimeError("HtsimRequestMetricReducer missing request totals")

    req_metrics: dict[str, dict[str, Any]] = {}
    for rid in request_ids:
        item = totals[rid]
        tpot = item.tpot_ps
        if (
            tpot is None
            or item.ttft_attribution.total_ps != item.ttft_ps
            or item.decode_attribution.total_ps
            != item.last_token_at_ps - item.first_token_at_ps
        ):
            conservation_ok = False
        req_metrics[rid] = {
            "first_token_ps": item.first_token_at_ps,
            "last_token_ps": item.last_token_at_ps,
            "output_tokens": item.token_count,
            "tpot_ps_float": 0.0 if tpot is None else float(tpot),
            "tpot_ps_num": 0 if tpot is None else tpot.numerator,
            "tpot_ps_den": 1 if tpot is None else tpot.denominator,
            "ttft_ps": item.ttft_ps,
        }

    emitted_tokens = dict(pump.emitted_token_ids)
    tokens_match_oracle = all(
        tuple(emitted_tokens.get(rid, ())) == tuple(oracles[rid].output_token_ids)
        for rid in request_ids
    )
    goal_send_bytes = _sum_goal_send_bytes(htsim_dir)

    _write_json(
        cell_dir / "summary.json",
        {
            "cell_id": name,
            "conservation_ok": conservation_ok,
            "fluid_closed_form_ok": fluid_closed_form_ok,
            "goal_send_bytes": goal_send_bytes,
            "planned_routed_bytes": planned_routed_bytes,
            "requests": req_metrics,
            "step_count": len(records),
            "steps": step_summaries,
            "tokens_match_oracle": tokens_match_oracle,
            "total_completion_events": total_completion_events,
            "total_served_tokens": sum(
                len(emitted_tokens.get(rid, ())) for rid in request_ids
            ),
        },
    )


def _rotation_changed_fraction(trace_path: Path) -> float:
    from simllm.preplay import project_framework_routing

    routed = project_framework_routing(trace_path)
    layer_count = len(routed.moe_layer_indices)
    total_tokens = 0
    changed_tokens = 0
    for req in routed.requests:
        for tok in req.tokens:
            total_tokens += 1
            tuples = [layer.expert_ids for layer in tok.layers]
            rotated = tuples[1:] + tuples[:1]
            if layer_count > 1 and tuples != rotated:
                changed_tokens += 1
    return changed_tokens / total_tokens if total_tokens else 0.0


def _verify_glm4_dense_zero_rows(responses_path: Path) -> bool:
    payload = json.loads(responses_path.read_text(encoding="utf-8"))
    for entry in payload["requests"]:
        resp = entry["response"]
        encoded = resp["meta_info"]["routed_experts"]
        raw = base64.b64decode(encoded, validate=True)
        vals = array("i")
        vals.frombytes(raw)
        if sys.byteorder != "little":
            vals.byteswap()
        # 4 total decoder layers, top_k=2 => 8 ints per forwarded token
        if len(vals) % 8 != 0:
            return False
        for base in range(0, len(vals), 8):
            # dense layers 0 and 1 occupy [base:base+4]
            if (
                vals[base] != 0
                or vals[base + 1] != 0
                or vals[base + 2] != 0
                or vals[base + 3] != 0
            ):
                return False
    return True


@contextmanager
def _fake_topk_for_controls():
    class FakeTopK:
        def __init__(self, layer_id: int | None = None) -> None:
            self.layer_id = layer_id
            self.topk_config = object()

    names = (
        "sglang",
        "sglang.srt",
        "sglang.srt.layers",
        "sglang.srt.layers.moe",
        "sglang.srt.layers.moe.topk",
    )
    saved = {name: sys.modules.get(name) for name in names}
    try:
        for name in names:
            sys.modules[name] = types.ModuleType(name)
        sys.modules["sglang.srt.layers.moe.topk"].TopK = FakeTopK  # type: ignore[attr-defined]
        yield FakeTopK
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


def _evaluate_refusal_controls(output_dir: Path) -> list[dict[str, Any]]:
    from simllm.adapters.sglang.oracle import (
        ORACLE_LAYER_AUDIT_ENV,
        ORACLE_LOG_ENV,
        _observe_capturer_create,
        _observe_routed_capture,
    )
    from simllm.preplay.framework_runner import _routed_expert_ids

    ctrl_log = output_dir / "refusal_controls.jsonl"
    prev_log = os.environ.get(ORACLE_LOG_ENV)
    prev_audit = os.environ.get(ORACLE_LAYER_AUDIT_ENV)
    os.environ[ORACLE_LOG_ENV] = str(ctrl_log)
    os.environ[ORACLE_LAYER_AUDIT_ENV] = "1"
    try:
        with _fake_topk_for_controls() as FakeTopK:
            # R1: missing or ambiguous sibling layer_id rejected
            class AmbiguousModel:
                def named_modules(self):
                    r = FakeTopK(None)
                    s1 = types.SimpleNamespace(layer_id=0)
                    s2 = types.SimpleNamespace(layer_id=1)
                    return [
                        ("model.layers.0.mlp", object()),
                        ("model.layers.0.mlp.topk", r),
                        ("model.layers.0.mlp.e1", s1),
                        ("model.layers.0.mlp.e2", s2),
                    ]

            r1_ok = False
            try:
                _observe_capturer_create(
                    lambda **_kw: types.SimpleNamespace(num_layers=2),
                    model=AmbiguousModel(),
                )
            except RuntimeError as exc:
                r1_ok = "unique sibling layer id" in str(exc)

            # R2: module name layer index mismatch rejected
            class MismatchModel:
                def named_modules(self):
                    r = FakeTopK(3)
                    return [
                        ("model.layers.1.mlp", object()),
                        ("model.layers.1.mlp.topk", r),
                    ]

            r2_ok = False
            try:
                _observe_capturer_create(
                    lambda **_kw: types.SimpleNamespace(num_layers=4),
                    model=MismatchModel(),
                )
            except RuntimeError as exc:
                r2_ok = "disagrees with its explicit layer id" in str(exc)

            # R3: unlabeled or out-of-order capture rejected
            r3_unlabeled = False
            try:
                _observe_routed_capture(
                    lambda *_a: None,
                    types.SimpleNamespace(num_layers=4),
                    None,
                    object(),
                )
            except RuntimeError as exc:
                r3_unlabeled = "no framework layer id" in str(exc)

            class ValidSubsetModel:
                def named_modules(self):
                    return [
                        ("model.layers.1.mlp", object()),
                        ("model.layers.1.mlp.topk", FakeTopK(1)),
                        ("model.layers.3.mlp", object()),
                        ("model.layers.3.mlp.topk", FakeTopK(3)),
                    ]

            cap = types.SimpleNamespace(num_layers=4)
            _observe_capturer_create(lambda **_kw: cap, model=ValidSubsetModel())
            _observe_routed_capture(lambda *_a: None, cap, 1, object())
            r3_order = False
            try:
                _observe_routed_capture(lambda *_a: None, cap, 1, object())
            except RuntimeError as exc:
                r3_order = "disagrees with the replaced" in str(exc)
            r3_ok = r3_unlabeled and r3_order

            # R4: legacy 0..num_layers-1 counter fails on strict-subset (2, 3)
            glm_obs = [
                json.loads(line)
                for line in (
                    output_dir
                    / "captures"
                    / "glm4_subset_short"
                    / "observations.jsonl"
                )
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            audit_rows = [
                r for r in glm_obs if r.get("kind") == "dispatch-layer-agreement"
            ]
            legacy_disagreements = sum(
                1
                for idx, row in enumerate(audit_rows)
                if (idx % 4) != row["framework_layer_id"]
            )
            r4_ok = bool(audit_rows) and legacy_disagreements > 0 and all(
                row["agrees"] is True for row in audit_rows
            )

        # R5: contaminated non-MoE buffer slot rejected fail-closed
        arr = array("i", [9, 0, 5, 2, 0, 0, 7, 1])
        if sys.byteorder != "little":
            arr.byteswap()
        bad_resp = {
            "meta_info": {
                "routed_experts": base64.b64encode(arr.tobytes()).decode("ascii")
            }
        }
        r5_ok = False
        try:
            _routed_expert_ids(
                bad_resp,
                token_count=1,
                layer_count=4,
                top_k=2,
                moe_layer_indices=(1, 3),
            )
        except RuntimeError as exc:
            r5_ok = "non-MoE layer 0" in str(exc)

        return [
            {
                "id": "R1",
                "name": "R1_missing_or_ambiguous_sibling_layer_id_rejected",
                "passed": r1_ok,
            },
            {
                "id": "R2",
                "name": "R2_module_name_layer_index_mismatch_rejected",
                "passed": r2_ok,
            },
            {
                "id": "R3",
                "name": "R3_unlabeled_or_out_of_order_routed_capture_rejected",
                "passed": r3_ok,
            },
            {
                "id": "R4",
                "legacy_dense_counter_disagreements": legacy_disagreements,
                "name": "R4_legacy_dense_counter_surrogate_fails_on_strict_subset_moe",
                "passed": r4_ok,
            },
            {
                "id": "R5",
                "name": "R5_contaminated_non_moe_buffer_slot_rejected_fail_closed",
                "passed": r5_ok,
            },
        ]
    finally:
        if prev_log is None:
            os.environ.pop(ORACLE_LOG_ENV, None)
        else:
            os.environ[ORACLE_LOG_ENV] = prev_log
        if prev_audit is None:
            os.environ.pop(ORACLE_LAYER_AUDIT_ENV, None)
        else:
            os.environ[ORACLE_LAYER_AUDIT_ENV] = prev_audit


def _launch_self(extra_args: list[str], args: argparse.Namespace) -> None:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--granite-model",
        str(args.granite_model),
        "--sglang-source",
        str(args.sglang_source),
        "--htsim-rnic",
        str(args.htsim_rnic),
        "--output-dir",
        str(args.output_dir),
        *extra_args,
    ]
    if args.txt2bin is not None:
        cmd.extend(["--txt2bin", str(args.txt2bin)])
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(REPOSITORY_ROOT)
        if not existing
        else str(REPOSITORY_ROOT) + os.pathsep + existing
    )
    subprocess.run(cmd, check=True, env=env)


def _read_capture_info(capture_dir: Path) -> dict[str, Any]:
    from simllm.preplay.framework_trace import read_framework_preplay_trace

    trace = read_framework_preplay_trace(capture_dir / "trace.jsonl")
    obs = [
        json.loads(line)
        for line in (capture_dir / "observations.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    qual = [r for r in obs if r.get("kind") == "dispatch-layer-qualified"][-1]
    audits = [r for r in obs if r.get("kind") == "dispatch-layer-agreement"]
    workers = [r for r in obs if r.get("kind") == "worker-qualified"]
    storages = [r for r in obs if r.get("kind") == "capture-storage-qualified"]
    preemptions = [r for r in obs if r.get("kind") == "preemption"]
    token_layer_dispatches = sum(
        len(tok.routing)
        for req in trace.requests
        for tok in (*req.prefill_dispatch, *req.decode_dispatch)
    )
    return {
        "audit_count": len(audits),
        "audit_disagreements": sum(1 for r in audits if r.get("agrees") is not True),
        "layer_ids": qual["layer_ids"],
        "mapping": qual["mapping"],
        "model_class": trace.provenance.model_class,
        "moe_layer_indices": list(trace.provenance.moe_layer_indices),
        "preemption_events": len(preemptions),
        "request_outputs": {
            req.request_id: list(req.output_token_ids) for req in trace.requests
        },
        "request_preemptions": {
            req.request_id: req.framework_preemption_count for req in trace.requests
        },
        "source": qual["source"],
        "storage_unpinned_cpu": bool(storages)
        and all(
            r.get("device") == "cpu" and r.get("pinned") is False
            for r in storages
        ),
        "token_layer_dispatches": token_layer_dispatches,
        "worker_qualified": bool(workers)
        and all(
            r.get("worker_class") == "TpModelWorker"
            and r.get("model_runner_class") == "ModelRunner"
            and r.get("parameter_devices") == ["cpu"]
            for r in workers
        ),
    }


def _run_parent(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(REPOSITORY_ROOT))
    if _sha256(EXPECTATIONS_PATH) != EXPECTATIONS_SHA256:
        raise SystemExit("frozen expectations.json SHA-256 drifted")
    if _sha256(TRACKED_GRANITE_FIXTURE) != GRANITE_ROUTING_FIXTURE_SHA256:
        raise SystemExit("tracked Granite routing fixture SHA-256 drifted")
    if not _is_ancestor(EXPECTATIONS_FREEZE_COMMIT):
        raise SystemExit("freeze commit is not an ancestor of HEAD")
    if _git_head(args.sglang_source) != PINNED_SGLANG_COMMIT:
        raise SystemExit("SGLang source commit disagrees with pinned commit")
    if not args.output_dir.is_absolute():
        raise SystemExit("--output-dir must be an absolute path")
    if args.output_dir.resolve().is_relative_to(REPOSITORY_ROOT):
        raise SystemExit("--output-dir must reside outside the repository")
    if not args.granite_model.is_dir() or not (args.granite_model / "config.json").is_file():
        raise SystemExit(f"missing Granite model snapshot: {args.granite_model}")
    if not args.htsim_rnic.is_file() or not os.access(args.htsim_rnic, os.X_OK):
        raise SystemExit(f"missing executable htsim_rnic: {args.htsim_rnic}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _materialize_synthetic_models(args.granite_model, args.output_dir / "models")

    for cap_name in CAPTURE_CELLS:
        _launch_self(["--child-capture", cap_name], args)

    for metric_name in METRIC_CELLS:
        _launch_self(["--child-metric", metric_name], args)

    cap_info = {
        name: _read_capture_info(args.output_dir / "captures" / name)
        for name in CAPTURE_CELLS
    }
    metric_info = {
        name: json.loads(
            (args.output_dir / "metric_cells" / name / "summary.json").read_text(
                encoding="utf-8"
            )
        )
        for name in METRIC_CELLS
    }

    # Verify strict-subset DeclaredExpertLayout -> ExpertPlacementSnapshot (E12)
    from simllm.placement import DeclaredExpertLayout, declared_sglang_manifest
    from simllm.traffic import ExpertPlacementSnapshot

    subset_manifest = declared_sglang_manifest(
        tp=4,
        pp=1,
        ep_size=4,
        nodes=4,
        gpus_per_node=1,
        experts=DeclaredExpertLayout(
            num_layers=4,
            moe_layers=(2, 3),
            num_experts=8,
        ),
    )
    subset_snapshot = ExpertPlacementSnapshot.from_manifest(
        subset_manifest, (0, 1, 2, 3)
    )
    subset_layers = sorted({layer for layer, _e, _r in subset_snapshot.expert_owners})

    # Audit-on vs audit-off byte/trace identity on Granite short
    trace_on = (
        args.output_dir / "captures" / "granite_short" / "trace.jsonl"
    ).read_bytes()
    trace_off = (
        args.output_dir / "captures" / "granite_short_audit_off" / "trace.jsonl"
    ).read_bytes()
    dense_zero_ok = _verify_glm4_dense_zero_rows(
        args.output_dir / "captures" / "glm4_subset_short" / "responses.json"
    ) and _verify_glm4_dense_zero_rows(
        args.output_dir / "captures" / "glm4_subset_long" / "responses.json"
    )

    audited_captures = [
        name for name, spec in CAPTURE_CELLS.items() if spec["layer_audit"]
    ]
    g1 = all(
        cap_info[n]["worker_qualified"] and cap_info[n]["storage_unpinned_cpu"]
        for n in CAPTURE_CELLS
    )
    g2 = all(
        cap_info[n]["audit_count"] > 0 and cap_info[n]["audit_disagreements"] == 0
        for n in audited_captures
    )
    g3 = (
        cap_info["granite_preempt"]["preemption_events"] >= 1
        and sum(cap_info["granite_preempt"]["request_preemptions"].values()) >= 1
        and all(
            len(toks) == 20
            for toks in cap_info["granite_preempt"]["request_outputs"].values()
        )
    )
    g4 = dense_zero_ok and (trace_on == trace_off)
    g5 = all(
        m["tokens_match_oracle"] and m["total_completion_events"] > 0
        for m in metric_info.values()
    )
    g6 = all(m["conservation_ok"] for m in metric_info.values())
    repo_dirty = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    g7 = repo_dirty == ""

    fatal_guards = [
        {"id": "G1", "name": "G1_pinned_sglang_source_and_cpu_worker_qualified", "passed": g1},
        {"id": "G2", "name": "G2_zero_layer_audit_disagreements_across_all_three_architectures", "passed": g2},
        {"id": "G3", "name": "G3_real_decode_retraction_and_resume_in_granite_preempt", "passed": g3},
        {"id": "G4", "name": "G4_dense_layers_untouched_zeros_and_audit_off_byte_identity", "passed": g4},
        {"id": "G5", "name": "G5_live_sglang_closed_loop_completion_events_and_replay_tokens", "passed": g5},
        {"id": "G6", "name": "G6_zero_ps_completion_event_step_result_ttft_tpot_conservation", "passed": g6},
        {"id": "G7", "name": "G7_no_writes_outside_output_dir", "passed": g7},
    ]

    def _check_fluid_exact(
        eid: str,
        cid: str,
        exp_bytes: int,
        exp_s0_bytes: int,
        exp_s0_fab: int,
    ) -> dict[str, Any]:
        m = metric_info[cid]
        s0 = m["steps"][0]
        ok = (
            m["goal_send_bytes"] == exp_bytes
            and m["planned_routed_bytes"] == exp_bytes
            and s0["routed_bytes"] == exp_s0_bytes
            and s0["fabric_ps"] == exp_s0_fab
            and m["fluid_closed_form_ok"]
            and m["conservation_ok"]
        )
        return {
            "cell_id": cid,
            "expected": {
                "routed_bytes": exp_bytes,
                "step0_fabric_ps": exp_s0_fab,
                "step0_routed_bytes": exp_s0_bytes,
            },
            "id": eid,
            "observed": {
                "goal_send_bytes": m["goal_send_bytes"],
                "planned_routed_bytes": m["planned_routed_bytes"],
                "step0_fabric_ps": s0["fabric_ps"],
                "step0_routed_bytes": s0["routed_bytes"],
            },
            "passed": ok,
        }

    exact_oracles = [
        _check_fluid_exact("E1", "granite_linear_fluid_400g", 25337856, 3862528, 173250608),
        _check_fluid_exact("E2", "granite_cyclic_true_fluid_400g", 25030656, 3829760, 172595248),
        _check_fluid_exact("E3", "granite_cyclic_shift1_fluid_400g", 25448448, 3895296, 173905968),
        _check_fluid_exact("E4", "granite_cyclic_rev_fluid_400g", 25739264, 4026368, 176527408),
        {
            "cell_id": "granite_cyclic_true_packet_400g",
            "id": "E5",
            "observed_goal_send_bytes": metric_info["granite_cyclic_true_packet_400g"]["goal_send_bytes"],
            "passed": (
                metric_info["granite_cyclic_true_packet_400g"]["goal_send_bytes"] == 25030656
                and metric_info["granite_cyclic_true_packet_400g"]["planned_routed_bytes"] == 25030656
                and metric_info["granite_cyclic_true_packet_400g"]["conservation_ok"]
            ),
        },
        {
            "cell_id": "granite_cyclic_true_packet_100g",
            "id": "E6",
            "observed_goal_send_bytes": metric_info["granite_cyclic_true_packet_100g"]["goal_send_bytes"],
            "passed": (
                metric_info["granite_cyclic_true_packet_100g"]["goal_send_bytes"] == 25030656
                and metric_info["granite_cyclic_true_packet_100g"]["planned_routed_bytes"] == 25030656
                and metric_info["granite_cyclic_true_packet_100g"]["conservation_ok"]
            ),
        },
        {
            "cell_id": "mixtral_linear_fluid_400g",
            "id": "E7",
            "observed_goal_send_bytes": metric_info["mixtral_linear_fluid_400g"]["goal_send_bytes"],
            "passed": (
                metric_info["mixtral_linear_fluid_400g"]["goal_send_bytes"]
                == metric_info["mixtral_linear_fluid_400g"]["planned_routed_bytes"]
                and metric_info["mixtral_linear_fluid_400g"]["fluid_closed_form_ok"]
                and metric_info["mixtral_linear_fluid_400g"]["conservation_ok"]
            ),
        },
        {
            "cell_id": "mixtral_linear_packet_100g",
            "id": "E8",
            "observed_goal_send_bytes": metric_info["mixtral_linear_packet_100g"]["goal_send_bytes"],
            "passed": (
                metric_info["mixtral_linear_packet_100g"]["goal_send_bytes"]
                == metric_info["mixtral_linear_packet_100g"]["planned_routed_bytes"]
                and metric_info["mixtral_linear_packet_100g"]["conservation_ok"]
            ),
        },
        {
            "capture_group": "granite_live_captures",
            "id": "E9",
            "observed": {
                "audit_counts": {
                    k: cap_info[k]["audit_count"]
                    for k in ("granite_short", "granite_long", "granite_preempt")
                },
                "layer_ids": cap_info["granite_short"]["layer_ids"],
                "model_class": cap_info["granite_short"]["model_class"],
                "source": cap_info["granite_short"]["source"],
            },
            "passed": all(
                cap_info[k]["model_class"] == "GraniteMoeForCausalLM"
                and cap_info[k]["layer_ids"] == list(range(24))
                and cap_info[k]["source"] == ["sibling.layer_id"]
                and cap_info[k]["audit_disagreements"] == 0
                for k in ("granite_short", "granite_long", "granite_preempt")
            ),
        },
        {
            "capture_group": "mixtral_live_captures",
            "id": "E10",
            "observed": {
                "audit_counts": {
                    k: cap_info[k]["audit_count"]
                    for k in ("mixtral_short", "mixtral_long", "mixtral_closed_loop")
                },
                "layer_ids": cap_info["mixtral_short"]["layer_ids"],
                "model_class": cap_info["mixtral_short"]["model_class"],
                "source": cap_info["mixtral_short"]["source"],
            },
            "passed": all(
                cap_info[k]["model_class"] == "MixtralForCausalLM"
                and cap_info[k]["layer_ids"] == [0, 1, 2, 3]
                and cap_info[k]["source"] == ["sibling.layer_id"]
                and cap_info[k]["audit_disagreements"] == 0
                for k in ("mixtral_short", "mixtral_long", "mixtral_closed_loop")
            ),
        },
        {
            "capture_group": "glm4_subset_live_captures",
            "id": "E11",
            "observed": {
                "audit_counts": {
                    k: cap_info[k]["audit_count"]
                    for k in ("glm4_subset_short", "glm4_subset_long")
                },
                "layer_ids": cap_info["glm4_subset_short"]["layer_ids"],
                "model_class": cap_info["glm4_subset_short"]["model_class"],
                "moe_layer_indices": cap_info["glm4_subset_short"]["moe_layer_indices"],
                "source": cap_info["glm4_subset_short"]["source"],
            },
            "passed": all(
                cap_info[k]["model_class"] == "Glm4MoeForCausalLM"
                and cap_info[k]["layer_ids"] == [2, 3]
                and cap_info[k]["moe_layer_indices"] == [2, 3]
                and cap_info[k]["source"] == ["topk.layer_id"]
                and cap_info[k]["audit_disagreements"] == 0
                for k in ("glm4_subset_short", "glm4_subset_long")
            ),
        },
        {
            "id": "E12",
            "observed": {
                "owner_count": len(subset_snapshot.expert_owners),
                "snapshot_layers": subset_layers,
            },
            "passed": len(subset_snapshot.expert_owners) == 16 and subset_layers == [2, 3],
        },
    ]

    # Behavioral instances B1..B8
    m_ct_f = metric_info["granite_cyclic_true_fluid_400g"]
    m_cs_f = metric_info["granite_cyclic_shift1_fluid_400g"]
    m_cr_f = metric_info["granite_cyclic_rev_fluid_400g"]

    def _sum_ttft(cell_summary: dict[str, Any]) -> int:
        return int(sum(r["ttft_ps"] for r in cell_summary["requests"].values()))

    b1_ok = (
        m_ct_f["goal_send_bytes"] < m_cs_f["goal_send_bytes"] < m_cr_f["goal_send_bytes"]
        and m_ct_f["steps"][0]["terminal_completion_event_ps"]
        < m_cs_f["steps"][0]["terminal_completion_event_ps"]
        < m_cr_f["steps"][0]["terminal_completion_event_ps"]
        and m_ct_f["steps"][0]["step_latency_ps"]
        < m_cs_f["steps"][0]["step_latency_ps"]
        < m_cr_f["steps"][0]["step_latency_ps"]
        and m_cs_f["requests"]["p0"]["ttft_ps"] - m_ct_f["requests"]["p0"]["ttft_ps"]
        == 1_310_720
        and m_cr_f["requests"]["p0"]["ttft_ps"] - m_ct_f["requests"]["p0"]["ttft_ps"]
        == 3_932_160
        and _sum_ttft(m_ct_f) < _sum_ttft(m_cs_f) < _sum_ttft(m_cr_f)
    )

    m_ct_p400 = metric_info["granite_cyclic_true_packet_400g"]
    m_cr_p400 = metric_info["granite_cyclic_rev_packet_400g"]
    b2_ok = (
        m_cr_p400["goal_send_bytes"] > m_ct_p400["goal_send_bytes"]
        and m_cr_p400["steps"][0]["terminal_completion_event_ps"]
        > m_ct_p400["steps"][0]["terminal_completion_event_ps"]
        and m_cr_p400["steps"][0]["step_latency_ps"]
        > m_ct_p400["steps"][0]["step_latency_ps"]
        and m_cr_p400["requests"]["p0"]["ttft_ps"]
        > m_ct_p400["requests"]["p0"]["ttft_ps"]
        and _sum_ttft(m_cr_p400) > _sum_ttft(m_ct_p400)
    )

    pkt_fluid_ratio = (
        m_ct_p400["steps"][0]["fabric_ps"] / m_ct_f["steps"][0]["fabric_ps"]
    )
    b3_ok = (
        1.005 <= pkt_fluid_ratio <= 1.15
        and m_ct_p400["steps"][0]["terminal_completion_event_ps"]
        > m_ct_f["steps"][0]["terminal_completion_event_ps"]
        and m_ct_p400["requests"]["p0"]["ttft_ps"]
        > m_ct_f["requests"]["p0"]["ttft_ps"]
    )

    m_ct_p100 = metric_info["granite_cyclic_true_packet_100g"]
    prop_48 = 48 * PROPAGATION_PER_ARTIFACT_PS
    ser_ratio_100_400 = (m_ct_p100["steps"][0]["fabric_ps"] - prop_48) / (
        m_ct_p400["steps"][0]["fabric_ps"] - prop_48
    )
    b4_ok = (
        3.85 <= ser_ratio_100_400 <= 4.15
        and m_ct_p400["step_count"] > m_ct_p100["step_count"]
        and m_ct_p400["total_served_tokens"] == 24
        and m_ct_p100["total_served_tokens"] == 24
        and all(
            m_ct_p100["requests"][rid]["ttft_ps"]
            > m_ct_p400["requests"][rid]["ttft_ps"]
            and m_ct_p100["requests"][rid]["tpot_ps_float"]
            > m_ct_p400["requests"][rid]["tpot_ps_float"]
            for rid in ("p0", "p1", "p2", "p3")
        )
    )

    mx_f400 = metric_info["mixtral_linear_fluid_400g"]
    mx_p100 = metric_info["mixtral_linear_packet_100g"]

    def _mean_tpot(cell_summary: dict[str, Any]) -> float:
        return sum(
            r["tpot_ps_float"] for r in cell_summary["requests"].values()
        ) / len(cell_summary["requests"])

    b5_ok = (
        mx_p100["steps"][0]["terminal_completion_event_ps"]
        > mx_f400["steps"][0]["terminal_completion_event_ps"]
        and mx_p100["steps"][0]["step_latency_ps"]
        > mx_f400["steps"][0]["step_latency_ps"]
        and all(
            mx_p100["requests"][rid]["ttft_ps"]
            > mx_f400["requests"][rid]["ttft_ps"]
            for rid in ("m0", "m1", "m2", "m3")
        )
        and _mean_tpot(mx_p100) > _mean_tpot(mx_f400)
        and mx_f400["total_served_tokens"] == 24
        and mx_p100["total_served_tokens"] == 24
    )

    rot_fractions = {
        name: _rotation_changed_fraction(
            args.output_dir / "captures" / name / "trace.jsonl"
        )
        for name in ("granite_long", "mixtral_long", "glm4_subset_long")
    }
    b6_ok = all(frac >= 0.80 for frac in rot_fractions.values())

    b7_ok = (
        cap_info["granite_preempt"]["preemption_events"] >= 1
        and cap_info["granite_preempt"]["audit_disagreements"] == 0
        and all(
            len(toks) == 20
            for toks in cap_info["granite_preempt"]["request_outputs"].values()
        )
    )

    obs_audits_b8 = {
        name: cap_info[name]["audit_count"]
        for name in (
            "mixtral_short",
            "mixtral_long",
            "glm4_subset_short",
            "glm4_subset_long",
        )
    }
    obs_dispatches_b8 = {
        name: cap_info[name]["token_layer_dispatches"]
        for name in (
            "mixtral_short",
            "mixtral_long",
            "glm4_subset_short",
            "glm4_subset_long",
        )
    }
    b8_ok = (
        obs_audits_b8
        == {
            "glm4_subset_long": 8,
            "glm4_subset_short": 8,
            "mixtral_long": 16,
            "mixtral_short": 16,
        }
        and obs_dispatches_b8
        == {
            "glm4_subset_long": 70,
            "glm4_subset_short": 22,
            "mixtral_long": 140,
            "mixtral_short": 44,
        }
        and dense_zero_ok
    )

    behavioral_results = [
        {
            "family": "BF1_layer_id_metric_sensitivity",
            "id": "B1",
            "observed": {
                "p0_ttft_ps": [
                    m_ct_f["requests"]["p0"]["ttft_ps"],
                    m_cs_f["requests"]["p0"]["ttft_ps"],
                    m_cr_f["requests"]["p0"]["ttft_ps"],
                ],
                "routed_bytes": [
                    m_ct_f["goal_send_bytes"],
                    m_cs_f["goal_send_bytes"],
                    m_cr_f["goal_send_bytes"],
                ],
                "summed_ttft_ps": [
                    _sum_ttft(m_ct_f),
                    _sum_ttft(m_cs_f),
                    _sum_ttft(m_cr_f),
                ],
            },
            "passed": b1_ok,
        },
        {
            "family": "BF1_layer_id_metric_sensitivity",
            "id": "B2",
            "observed": {
                "cyclic_rev_p0_ttft_ps": m_cr_p400["requests"]["p0"]["ttft_ps"],
                "cyclic_rev_summed_ttft_ps": _sum_ttft(m_cr_p400),
                "cyclic_true_p0_ttft_ps": m_ct_p400["requests"]["p0"]["ttft_ps"],
                "cyclic_true_summed_ttft_ps": _sum_ttft(m_ct_p400),
            },
            "passed": b2_ok,
        },
        {
            "family": "BF2_packet_and_closed_loop_feedback",
            "id": "B3",
            "observed": {
                "fluid_step0_fabric_ps": m_ct_f["steps"][0]["fabric_ps"],
                "packet_over_fluid_ratio": round(pkt_fluid_ratio, 6),
                "packet_step0_fabric_ps": m_ct_p400["steps"][0]["fabric_ps"],
            },
            "passed": b3_ok,
        },
        {
            "family": "BF2_packet_and_closed_loop_feedback",
            "id": "B4",
            "observed": {
                "step0_serialization_ratio_100g_over_400g": round(ser_ratio_100_400, 6),
                "steps_100g": m_ct_p100["step_count"],
                "steps_400g": m_ct_p400["step_count"],
            },
            "passed": b4_ok,
        },
        {
            "family": "BF2_packet_and_closed_loop_feedback",
            "id": "B5",
            "observed": {
                "mixtral_400g_fluid_mean_tpot_ps": round(_mean_tpot(mx_f400), 2),
                "mixtral_400g_fluid_steps": mx_f400["step_count"],
                "mixtral_100g_packet_mean_tpot_ps": round(_mean_tpot(mx_p100), 2),
                "mixtral_100g_packet_steps": mx_p100["step_count"],
            },
            "passed": b5_ok,
        },
        {
            "family": "BF3_multi_architecture_and_strict_subset_audit",
            "id": "B6",
            "observed": {k: round(v, 6) for k, v in rot_fractions.items()},
            "passed": b6_ok,
        },
        {
            "family": "BF3_multi_architecture_and_strict_subset_audit",
            "id": "B7",
            "observed": {
                "audit_count": cap_info["granite_preempt"]["audit_count"],
                "audit_disagreements": cap_info["granite_preempt"]["audit_disagreements"],
                "preemption_events": cap_info["granite_preempt"]["preemption_events"],
                "request_preemptions": cap_info["granite_preempt"]["request_preemptions"],
            },
            "passed": b7_ok,
        },
        {
            "family": "BF3_multi_architecture_and_strict_subset_audit",
            "id": "B8",
            "observed": {
                "batch_audits": obs_audits_b8,
                "token_layer_dispatches": obs_dispatches_b8,
            },
            "passed": b8_ok,
        },
    ]

    refusal_controls = _evaluate_refusal_controls(args.output_dir)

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
        "captures": cap_info,
        "chronology": {
            "expectations_freeze_commit": EXPECTATIONS_FREEZE_COMMIT,
            "expectations_sha256": EXPECTATIONS_SHA256,
            "freeze_is_ancestor": True,
            "initial_expectations_freeze_commit": INITIAL_EXPECTATIONS_FREEZE_COMMIT,
            "run_commit": _git_head(REPOSITORY_ROOT),
            "sglang_observed_commit": _git_head(args.sglang_source),
        },
        "evidence_classes": evidence_classes,
        "exact_oracles": exact_oracles,
        "fatal_guards": fatal_guards,
        "metric_cells": metric_info,
        "refusal_controls": refusal_controls,
        "schema": "simllm-study-results-v1",
        "study_id": "sglang_layer_id_metric_v2",
        "tasks": ["SGL-16"],
        "verdict": "VOID" if void else ("PASS" if all_passed else "FAIL"),
        "void": void,
    }
    _write_json(args.output_dir / "results.json", payload)
    print(json.dumps(evidence_classes, indent=2, sort_keys=True))
    print("VERDICT:", payload["verdict"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--granite-model", type=Path, required=True)
    parser.add_argument("--sglang-source", type=Path, required=True)
    parser.add_argument("--htsim-rnic", type=Path, required=True)
    parser.add_argument("--txt2bin", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--child-capture", type=str, default=None)
    parser.add_argument("--child-metric", type=str, default=None)
    args = parser.parse_args()
    if args.child_capture is not None:
        _run_child_capture(args)
    elif args.child_metric is not None:
        _run_child_metric_cell(args)
    else:
        _run_parent(args)


if __name__ == "__main__":
    main()
