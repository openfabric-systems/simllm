"""Run the frozen SGL-25 SGLang control-cell geometry alignment study."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"

FREEZE_COMMIT = "e842fdd5a203fe9df821876c789bbf6745a0c8bb"
EXPECTATIONS_SHA256 = "96cc4fa8c1a4fd5a6bb7eca5b0827613d6345018380a70998fc7d1b1417dcb30"
RESULT_SCHEMA = "simllm-sglang-control-geometry-result-v1"

NUM_LAYERS = 24
HIDDEN_SIZE = 1024
INTERMEDIATE_SIZE = 512
NUM_HEADS = 16
NUM_KV_HEADS = 8
HEAD_SIZE = 64
VOCAB_SIZE = 49155
DTYPE_BYTES = 2
NUM_EXPERTS = 32
TOP_K = 8
MOE_INTERMEDIATE_SIZE = 512
ENGINE_RANK = 0
TORCH_NUM_THREADS = 4


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _git_head(path: Path = REPOSITORY_ROOT) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=path,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _require_ancestor(commit: str) -> None:
    completed = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
        cwd=REPOSITORY_ROOT,
        check=False,
    )
    if completed.returncode != 0:
        raise SystemExit(f"freeze commit {commit} is not an ancestor of HEAD")


def _require_clean_worktree() -> None:
    completed = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    if completed.stdout.strip():
        raise SystemExit("the scored run requires a clean tracked worktree")


def _fraction_json(value: Fraction) -> dict[str, int]:
    return {"numerator": value.numerator, "denominator": value.denominator}


def _prompt_token_ids(index: int, prompt_tokens: int) -> tuple[int, ...]:
    return tuple(1000 + 100 * index + step for step in range(prompt_tokens))


def _dims(ep_world: int) -> Any:
    from simllm.compute import ModelDims

    return ModelDims(
        num_layers=NUM_LAYERS,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=INTERMEDIATE_SIZE,
        num_heads=NUM_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        vocab_size=VOCAB_SIZE,
        dtype_bytes=DTYPE_BYTES,
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        moe_intermediate_size=MOE_INTERMEDIATE_SIZE,
        local_num_experts=NUM_EXPERTS // ep_world,
    )


def _dims_dict(dims: Any) -> dict[str, Any]:
    weight_bytes = int(dims.weight_bytes)
    lm_head_bytes = int(dims.lm_head_bytes)
    return {
        "num_layers": int(dims.num_layers),
        "hidden_size": int(dims.hidden_size),
        "intermediate_size": int(dims.intermediate_size),
        "num_heads": int(dims.num_heads),
        "num_kv_heads": int(dims.num_kv_heads),
        "head_size": int(dims.head_size),
        "vocab_size": int(dims.vocab_size),
        "dtype_bytes": int(dims.dtype_bytes),
        "num_experts": int(dims.num_experts),
        "top_k": int(dims.top_k),
        "moe_intermediate_size": (
            None
            if dims.moe_intermediate_size is None
            else int(dims.moe_intermediate_size)
        ),
        "local_num_experts": int(dims.local_num_experts),
        "weight_bytes": weight_bytes,
        "lm_head_bytes": lm_head_bytes,
        "resident_weight_bytes": weight_bytes + lm_head_bytes,
    }


def _attribution_json(attribution: Any) -> dict[str, int]:
    return {
        "queue_ps": int(attribution.queue_ps),
        "kv_ps": int(attribution.kv_ps),
        "kernel_ps": int(attribution.kernel_ps),
        "dma_ps": int(attribution.dma_ps),
        "collective_ps": int(attribution.collective_ps),
        "nic_ps": int(attribution.nic_ps),
        "control_ps": int(attribution.control_ps),
        "total_ps": int(attribution.total_ps),
    }


def _sglang_child_probe(sglang_python: Path) -> dict[str, str]:
    probe = subprocess.run(
        [
            str(sglang_python),
            "-c",
            (
                "import importlib.metadata, json, sys; "
                "print(json.dumps({"
                "'python_version': '.'.join(map(str, sys.version_info[:3])), "
                "'sglang_version': importlib.metadata.version('sglang')"
                "}))"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(probe.stdout.strip())


def _tree_manifest(directory: Path, pattern: str) -> dict[str, str]:
    if not directory.is_dir():
        return {}
    return {
        path.name: _sha256(path)
        for path in sorted(directory.glob(pattern))
        if path.is_file()
    }


def _independent_stdlib_metrics(
    step_rows: list[dict[str, Any]],
    arrivals_ps: dict[str, int],
    request_ids: list[str],
) -> dict[str, dict[str, Any]]:
    """Recompute per-request TTFT, TPOT, and 7-component sums with stdlib only."""

    active: set[str] = set()
    first_token_ps: dict[str, int] = {}
    last_token_ps: dict[str, int] = {}
    token_counts: dict[str, int] = dict.fromkeys(request_ids, 0)
    prev_end_ps: dict[str, int] = {}
    pending_attr: dict[str, dict[str, int]] = {
        rid: dict.fromkeys(
            (
                "queue_ps",
                "kv_ps",
                "kernel_ps",
                "dma_ps",
                "collective_ps",
                "nic_ps",
                "control_ps",
            ),
            0,
        )
        for rid in request_ids
    }
    ttft_attr: dict[str, dict[str, int]] = {}
    decode_attr: dict[str, dict[str, int]] = {
        rid: dict.fromkeys(pending_attr[rid], 0) for rid in request_ids
    }

    for step in step_rows:
        step_start = int(step["virtual_time_ps"])
        step_end = int(step["completed_at_ps"])
        step_attr = step["attribution"]
        scheduled_ids = [row["request_id"] for row in step["scheduled"]]
        sampled_ids = set(step["sampled_request_ids"])

        for rid in scheduled_ids:
            if rid not in active:
                active.add(rid)
                prev_end_ps[rid] = arrivals_ps[rid]

        for rid in list(active):
            if rid in scheduled_ids:
                gap = step_start - prev_end_ps[rid]
                if gap < 0:
                    raise AssertionError(f"negative queue gap for {rid}: {gap}")
                pending_attr[rid]["queue_ps"] += gap
                for key in (
                    "kv_ps",
                    "kernel_ps",
                    "dma_ps",
                    "collective_ps",
                    "nic_ps",
                    "control_ps",
                ):
                    pending_attr[rid][key] += int(step_attr[key])
                prev_end_ps[rid] = step_end
                if rid in sampled_ids:
                    token_counts[rid] += 1
                    snap = dict(pending_attr[rid])
                    for key in pending_attr[rid]:
                        pending_attr[rid][key] = 0
                    if token_counts[rid] == 1:
                        first_token_ps[rid] = step_end
                        ttft_attr[rid] = snap
                    else:
                        for key, val in snap.items():
                            decode_attr[rid][key] += val
                    last_token_ps[rid] = step_end

        for rid in list(active):
            if token_counts[rid] >= 12:
                active.remove(rid)

    out: dict[str, dict[str, Any]] = {}
    for rid in request_ids:
        ttft = first_token_ps[rid] - arrivals_ps[rid]
        tpot = Fraction(last_token_ps[rid] - first_token_ps[rid], token_counts[rid] - 1)
        ttft_comp = dict(ttft_attr[rid])
        ttft_comp["total_ps"] = sum(ttft_comp.values())
        dec_comp = dict(decode_attr[rid])
        dec_comp["total_ps"] = sum(dec_comp.values())
        out[rid] = {
            "token_count": token_counts[rid],
            "first_token_ps": first_token_ps[rid],
            "last_token_ps": last_token_ps[rid],
            "ttft_ps": ttft,
            "tpot_ps": tpot,
            "ttft_attribution": ttft_comp,
            "decode_attribution": dec_comp,
        }
    return out


def check_registry(
    args: argparse.Namespace,
    *,
    require_clean: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if _sha256(EXPECTATIONS_PATH) != EXPECTATIONS_SHA256:
        raise SystemExit("frozen expectations.json bytes drifted")
    frozen = _load_json(EXPECTATIONS_PATH)
    if frozen.get("schema") != "simllm-sglang-control-geometry-expectations-v1":
        raise SystemExit("expectations schema drifted")
    if frozen.get("status") != "EXPECTATIONS_ONLY":
        raise SystemExit("expectations status drifted")
    _require_ancestor(FREEZE_COMMIT)
    if require_clean:
        _require_clean_worktree()

    for path in (args.run_dir, args.model_path, args.sglang_python, args.sglang_source, args.htsim_rnic):
        if not path.is_absolute():
            raise SystemExit(f"runtime path must be absolute: {path}")
    if args.run_dir.exists():
        raise SystemExit(f"run directory already exists: {args.run_dir}")
    if args.run_dir.resolve().is_relative_to(REPOSITORY_ROOT):
        raise SystemExit("run directory must be outside the repository")

    if not args.sglang_python.is_file() or not os.access(args.sglang_python, os.X_OK):
        raise SystemExit(f"SGLang Python is not executable: {args.sglang_python}")
    if not args.htsim_rnic.is_file() or not os.access(args.htsim_rnic, os.X_OK):
        raise SystemExit(f"htsim_rnic is not executable: {args.htsim_rnic}")
    txt2bin = os.environ.get("SIMLLM_TXT2BIN")
    if txt2bin is not None:
        txt2bin_path = Path(txt2bin)
        if not txt2bin_path.is_file() or not os.access(txt2bin_path, os.X_OK):
            raise SystemExit(f"SIMLLM_TXT2BIN is not executable: {txt2bin_path}")

    probe = _sglang_child_probe(args.sglang_python)
    frontend = frozen["frontend"]
    if probe["python_version"] != frontend["python_version"]:
        raise SystemExit(
            f"SGLang Python {frontend['python_version']} required, got {probe['python_version']}"
        )
    if probe["sglang_version"] != frontend["version"]:
        raise SystemExit(
            f"installed SGLang {frontend['version']} required, got {probe['sglang_version']}"
        )
    observed_sglang_commit = _git_head(args.sglang_source)
    if observed_sglang_commit != frontend["commit"]:
        raise SystemExit(
            f"pinned SGLang commit {frontend['commit']} required, got {observed_sglang_commit}"
        )

    model_config = args.model_path / "config.json"
    if not model_config.is_file() or _sha256(model_config) != frozen["model"]["config_sha256"]:
        raise SystemExit("cached model config SHA-256 disagrees with freeze")

    trace_rel = frozen["routing_trace"]["path"]
    trace_path = REPOSITORY_ROOT / trace_rel
    if not trace_path.is_file() or _sha256(trace_path) != frozen["routing_trace"]["sha256"]:
        raise SystemExit("tracked routing trace SHA-256 disagrees with freeze")

    preserved_hashes: dict[str, str] = {}
    for rel_path, expected_sha in frozen["preserved_end_to_end_v1_files"].items():
        target = REPOSITORY_ROOT / rel_path
        if not target.is_file():
            raise SystemExit(f"preserved file missing: {rel_path}")
        actual_sha = _sha256(target)
        if actual_sha != expected_sha:
            raise SystemExit(f"preserved file {rel_path} drifted: {actual_sha} != {expected_sha}")
        preserved_hashes[rel_path] = actual_sha

    provenance = {
        "expectations_sha256": EXPECTATIONS_SHA256,
        "freeze_commit": FREEZE_COMMIT,
        "head_commit": _git_head(REPOSITORY_ROOT),
        "model_config_sha256": _sha256(model_config),
        "preserved_end_to_end_v1_files": preserved_hashes,
        "routing_trace_sha256": _sha256(trace_path),
        "sglang_commit": observed_sglang_commit,
        "sglang_python_version": probe["python_version"],
        "sglang_version": probe["sglang_version"],
    }
    return frozen, provenance


def _run_child_cell(args: argparse.Namespace) -> None:
    import hashlib as _hashlib

    import torch

    from simllm.adapters.sglang import install
    from simllm.adapters.sglang.pump import (
        SglangSchedulerPump,
        build_in_process_scheduler,
        tokenized_generate_request,
    )
    from simllm.adapters.sglang.worker import (
        SimTpModelWorker,
        SimWorkerConfig,
        configure,
        latest_worker,
        reset_configuration,
    )
    from simllm.backends import (
        HtsimRequestMetricReducer,
        HtsimStepSink,
        HtsimStepSinkConfig,
        attribute_step,
    )
    from simllm.compute import HostInitiationModel, RooflineProvider
    from simllm.core import (
        BookkeepingScope,
        CreatedObjectKind,
        CreatedObjectRecord,
        CreatedObjectRef,
        ObjectOwner,
        OperationCorrelation,
        RequestBookkeeper,
        framework_request_arrivals,
    )
    from simllm.preplay import project_framework_routing
    from simllm.traffic import ExpertPlacementSnapshot, RoutedMoeSupply
    from simllm.workload import AdmissionMode, RequestAdmissionGate

    frozen = _load_json(EXPECTATIONS_PATH)
    sched_cfg = frozen["scheduler"]
    request_ids = list(sched_cfg["request_ids"])
    prompt_tokens = int(sched_cfg["prompt_tokens"])
    max_new_tokens = int(sched_cfg["max_new_tokens"])
    arrival_spacing_ps = int(sched_cfg["arrival_spacing_ps"])
    efficiency = float(sched_cfg["roofline_efficiency"])

    all_specs = {
        row["cell_id"]: ("sink", row) for row in frozen["cells"]["sink_cells"]
    }
    for row in frozen["cells"]["control_cells"]:
        all_specs[row["cell_id"]] = ("control", row)

    cell_kind, spec = all_specs[args.child_cell]
    cell_dir = args.run_dir / "cells" / args.child_cell
    cell_dir.mkdir(parents=True, exist_ok=False)

    torch.set_num_threads(TORCH_NUM_THREADS)
    reset_configuration()

    bookkeeper = RequestBookkeeper()
    declared_arrivals = {
        rid: idx * arrival_spacing_ps for idx, rid in enumerate(request_ids)
    }
    facts = []
    for rid, arrived_at_ps in declared_arrivals.items():
        digest = _hashlib.sha256(rid.encode("utf-8")).hexdigest()
        facts.append(
            CreatedObjectRecord(
                ref=CreatedObjectRef(
                    kind=CreatedObjectKind.FRAMEWORK_REQUEST,
                    object_id=f"sglang-control-geometry-v1:{digest}",
                ),
                owner=ObjectOwner.FRAMEWORK,
                created_at_ps=arrived_at_ps,
                scope=BookkeepingScope(
                    correlation=OperationCorrelation(request_ids=(rid,)),
                ),
                native_id=rid,
                metadata=(
                    ("declared_arrival_ps", arrived_at_ps),
                    ("declared_max_new_tokens", max_new_tokens),
                ),
            )
        )
    bookkeeper.extend(facts)
    arrivals = {
        item.request_id: item.arrived_at_ps
        for item in framework_request_arrivals(bookkeeper.snapshot())
    }
    if arrivals != declared_arrivals:
        raise AssertionError("bookkeeping arrivals disagree with declared arrivals")

    host_model = HostInitiationModel.ideal()
    sink = None
    ep_world = spec["ep_world"]
    target_dims = None if ep_world is None else _dims(int(ep_world))
    workdir = cell_dir / "htsim"

    if cell_kind == "sink":
        assert ep_world is not None and target_dims is not None
        ep_ranks = tuple(range(int(ep_world)))
        trace_path = REPOSITORY_ROOT / frozen["routing_trace"]["path"]
        routed = project_framework_routing(trace_path)
        placement = ExpertPlacementSnapshot(
            placement_epoch=0,
            expert_owners=tuple(
                (layer, expert, expert % int(ep_world))
                for layer in range(NUM_LAYERS)
                for expert in range(NUM_EXPERTS)
            ),
        )
        supply = RoutedMoeSupply(
            engine_rank=ENGINE_RANK,
            routed_experts=routed,
            placements=(placement,),
            step_placement_epochs=tuple((step, 0) for step in range(4096)),
        )
        sink = HtsimStepSink(
            HtsimStepSinkConfig(
                profile=str(sched_cfg["profile"]),
                tp_ranks=(0,),
                dims=target_dims,
                workdir=workdir,
                ep_ranks=ep_ranks,
                linkspeed_bps=int(spec["bandwidth_bps"]),
                provider=RooflineProvider(efficiency),
                host_model=host_model,
                routed_moe_supply=supply,
            )
        )

    steps_jsonl_path = cell_dir / "steps.jsonl"
    configure_mode = spec["configure_mode"]
    worker_cfg = SimWorkerConfig(
        mode="virtual",
        efficiency=efficiency,
        step_records_path=str(steps_jsonl_path),
        model_dims_override=(
            target_dims if configure_mode == "config_model_dims_override" else None
        ),
    )

    install()
    if configure_mode == "hook_dims":
        configure(
            step_sink=sink,
            host_model=host_model,
            config=worker_cfg,
            dims=target_dims,
        )
    else:
        configure(
            step_sink=sink,
            host_model=host_model,
            config=worker_cfg,
        )

    started = time.time()
    scheduler = build_in_process_scheduler(
        model_path=str(args.model_path),
        device=str(sched_cfg["device"]),
        dtype=str(sched_cfg["dtype"]),
        tp_size=int(sched_cfg["tp_size"]),
        page_size=int(sched_cfg["page_size"]),
        context_length=int(sched_cfg["context_length"]),
        max_total_tokens=int(sched_cfg["max_total_tokens"]),
        max_running_requests=int(sched_cfg["max_running_requests"]),
        chunked_prefill_size=int(sched_cfg["chunked_prefill_size"]),
        random_seed=int(sched_cfg["random_seed"]),
    )
    worker = latest_worker()
    if worker is None or not isinstance(worker, SimTpModelWorker):
        raise AssertionError("SimTpModelWorker was not constructed")
    if worker.step_sink is not sink:
        raise AssertionError("worker did not receive the configured step sink")
    tree_cache_class = type(getattr(scheduler, "tree_cache", None)).__name__

    pump = SglangSchedulerPump(scheduler)
    gate = RequestAdmissionGate(
        worker.clock,
        bookkeeper,
        mode=AdmissionMode.ARRIVAL_GATED,
    )

    def submit(arrival: Any) -> None:
        idx = request_ids.index(arrival.request_id)
        pump.submit(
            [
                tokenized_generate_request(
                    request_id=arrival.request_id,
                    input_token_ids=_prompt_token_ids(idx, prompt_tokens),
                    max_new_tokens=max_new_tokens,
                    tokenizer=getattr(scheduler, "tokenizer", None),
                )
            ]
        )

    batch_runs = 0
    while gate.has_pending or pump.has_unfinished_requests:
        gate.admit_ready(submit)
        if pump.has_unfinished_requests:
            before = len(worker.step_records)
            outcome = pump.step()
            delta = len(worker.step_records) - before
            if outcome.ran_batch:
                batch_runs += 1
                if delta != 1:
                    raise AssertionError(f"one batch emitted {delta} records")
            elif delta != 0:
                raise AssertionError("idle step emitted a record")
        elif gate.has_pending:
            gate.advance_to_next_arrival()
    wall_seconds = round(time.time() - started, 3)

    records = tuple(worker.step_records)
    results = tuple(worker.step_results)
    locality_by_step = (
        {item.step_index: item for item in sink.locality_outcomes}
        if sink is not None
        else {}
    )
    network_by_step = (
        {item.step_index: item for item in sink.outcomes}
        if sink is not None
        else {}
    )

    reducer = HtsimRequestMetricReducer(arrivals)
    conservation = {
        "intervals": 0,
        "interval_conservation_failures": 0,
        "inactive_component_violations": 0,
        "artifact_partition_failures": 0,
        "makespan_conservation_failures": 0,
        "mid_prompt_extend_rows": 0,
        "retraction_count": sum(int(item.retraction_count) for item in pump.completions),
    }
    step_rows: list[dict[str, Any]] = []
    htsim_invocations = 0
    total_routed_bytes = 0
    rank_egress_bytes: dict[int, int] = (
        dict.fromkeys(range(int(ep_world)), 0) if cell_kind == "sink" else {}
    )
    routing_checks = {
        "all_captured": True,
        "all_epoch_zero": True,
        "all_quiescent": True,
        "all_zero_nvlink": True,
    }

    for record, result in zip(records, results, strict=True):
        locality = locality_by_step.get(record.step_index)
        network = network_by_step.get(record.step_index)
        for scheduled in record.scheduled:
            if (
                scheduled.phase.value == "prefill"
                and scheduled.context_length != prompt_tokens
            ):
                conservation["mid_prompt_extend_rows"] += 1
        if locality is not None and (
            locality.compute_service_ps
            + sum(
                composed
                for composed, fabric in zip(
                    locality.composed_phase_service_ps,
                    locality.fabric_phase_service_ps,
                    strict=True,
                )
                if fabric
            )
            != result.step_latency_ps
        ):
            conservation["makespan_conservation_failures"] += 1

        step_attr = attribute_step(result, locality)
        metrics = reducer.consume(record, result, locality)
        conservation["intervals"] += len(metrics)
        for metric in metrics:
            if metric.attribution.total_ps != metric.latency_ps:
                conservation["interval_conservation_failures"] += 1
            if locality is not None:
                inactive_ps = (
                    metric.attribution.kv_ps
                    or metric.attribution.dma_ps
                    or metric.attribution.nic_ps
                    or metric.attribution.control_ps
                )
            else:
                inactive_ps = (
                    metric.attribution.kv_ps
                    or metric.attribution.kernel_ps
                    or metric.attribution.dma_ps
                    or metric.attribution.collective_ps
                    or metric.attribution.nic_ps
                )
            if inactive_ps:
                conservation["inactive_component_violations"] += 1

        sampled_ids = (
            list(record.sampled_request_ids)
            if record.sampled_request_ids is not None
            else [item.request_id for item in record.scheduled]
        )
        row: dict[str, Any] = {
            "step_index": int(record.step_index),
            "virtual_time_ps": int(record.virtual_time_ps),
            "step_latency_ps": int(result.step_latency_ps),
            "completed_at_ps": int(result.completed_at_ps),
            "num_sampled": int(
                record.num_sampled
                if record.num_sampled is not None
                else len(record.scheduled)
            ),
            "sampled_request_ids": sampled_ids,
            "scheduled": [
                {
                    "request_id": item.request_id,
                    "phase": item.phase.value,
                    "num_new_tokens": int(item.num_new_tokens),
                    "context_length": int(item.context_length),
                    "num_cached_tokens": int(item.num_cached_tokens),
                }
                for item in record.scheduled
            ],
            "attribution": _attribution_json(step_attr),
        }
        if locality is not None and network is not None:
            if len(locality.composed_phase_service_ps) != locality.artifact_count:
                conservation["artifact_partition_failures"] += 1
            if network.routing_mode != "captured":
                routing_checks["all_captured"] = False
            if network.placement_epoch != 0:
                routing_checks["all_epoch_zero"] = False
            if not network.quiescent:
                routing_checks["all_quiescent"] = False
            if locality.nvlink_directed_bytes != 0:
                routing_checks["all_zero_nvlink"] = False
            htsim_invocations += int(locality.backend_runs)
            total_routed_bytes += int(locality.total_directed_bytes)
            row["compute_service_ps"] = int(locality.compute_service_ps)
            row["compute_estimate_ps"] = int(network.compute_estimate_ps)
            row["backend_runs"] = int(locality.backend_runs)
            row["total_directed_bytes"] = int(locality.total_directed_bytes)
        step_rows.append(row)

    goal_manifest = _tree_manifest(workdir, "*.goal")
    csv_manifest = _tree_manifest(workdir, "*.csv")
    if cell_kind == "sink":
        for goal_name in goal_manifest:
            goal_path = workdir / goal_name
            rank = -1
            for line in goal_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("rank "):
                    rank = int(line.split()[1])
                elif ": send " in line:
                    words = line.split()
                    rank_egress_bytes[rank] += int(words[2].removesuffix("b"))

    totals_by_id = {item.request_id: item for item in reducer.totals()}
    completions_by_id = {item.request_id: item for item in pump.completions}
    stdlib_oracle = _independent_stdlib_metrics(step_rows, arrivals, request_ids)

    request_rows: list[dict[str, Any]] = []
    stdlib_mismatches = 0
    for rid in request_ids:
        total = totals_by_id[rid]
        completion = completions_by_id[rid]
        indep = stdlib_oracle[rid]
        assert total.tpot_ps is not None
        reducer_ttft_attr = _attribution_json(total.ttft_attribution)
        reducer_dec_attr = _attribution_json(total.decode_attribution)
        if (
            total.token_count != indep["token_count"]
            or total.first_token_at_ps != indep["first_token_ps"]
            or total.last_token_at_ps != indep["last_token_ps"]
            or total.ttft_ps != indep["ttft_ps"]
            or total.tpot_ps != indep["tpot_ps"]
            or reducer_ttft_attr != indep["ttft_attribution"]
            or reducer_dec_attr != indep["decode_attribution"]
        ):
            stdlib_mismatches += 1
        request_rows.append(
            {
                "request_id": rid,
                "arrival_ps": arrivals[rid],
                "finish_reason": completion.finish_reason,
                "output_tokens": int(completion.output_token_count),
                "reducer_token_count": int(total.token_count),
                "first_token_at_ps": int(total.first_token_at_ps),
                "last_token_at_ps": int(total.last_token_at_ps),
                "ttft_ps": int(total.ttft_ps),
                "tpot_ps": _fraction_json(total.tpot_ps),
                "ttft_attribution": reducer_ttft_attr,
                "decode_attribution": reducer_dec_attr,
            }
        )

    cell_payload = {
        "batch_runs": batch_runs,
        "cell_id": args.child_cell,
        "cell_kind": cell_kind,
        "configure_mode": configure_mode,
        "conservation": conservation,
        "csv_file_count": len(csv_manifest),
        "csv_manifest_sha256": hashlib.sha256(
            json.dumps(csv_manifest, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "csv_manifest": csv_manifest,
        "ep_world": ep_world,
        "goal_file_count": len(goal_manifest),
        "goal_manifest_sha256": hashlib.sha256(
            json.dumps(goal_manifest, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "goal_manifest": goal_manifest,
        "htsim_runs": htsim_invocations,
        "makespan_ps": int(results[-1].completed_at_ps),
        "peak_rank_egress_bytes": (
            max(rank_egress_bytes.values()) if rank_egress_bytes else 0
        ),
        "record_count": len(records),
        "requests": request_rows,
        "result_count": len(results),
        "routed_bytes": total_routed_bytes,
        "routing_checks": routing_checks,
        "sink_dims": None if sink is None else _dims_dict(sink.dims),
        "sink_identity_ok": worker.step_sink is sink,
        "stdlib_metric_mismatches": stdlib_mismatches,
        "step0_compute_estimate_ps": (
            int(step_rows[0]["compute_estimate_ps"])
            if cell_kind == "sink"
            else int(step_rows[0]["step_latency_ps"])
        ),
        "step0_compute_service_ps": (
            int(step_rows[0]["compute_service_ps"])
            if cell_kind == "sink"
            else int(step_rows[0]["step_latency_ps"])
        ),
        "step0_latency_ps": int(step_rows[0]["step_latency_ps"]),
        "step_results_tuple": [
            [int(r.step_index), int(r.step_latency_ps), int(r.completed_at_ps)]
            for r in results
        ],
        "steps_jsonl_sha256": _sha256(steps_jsonl_path),
        "tree_cache_class": tree_cache_class,
        "wall_seconds": wall_seconds,
        "worker_class": type(worker).__name__,
        "worker_dims": _dims_dict(worker.dims),
    }
    _write_json(cell_dir / "cell_result.json", cell_payload)


def _run_child_reset_check(args: argparse.Namespace) -> None:
    import torch

    from simllm.adapters.sglang import install
    from simllm.adapters.sglang.pump import build_in_process_scheduler
    from simllm.adapters.sglang.worker import (
        configure,
        latest_worker,
        reset_configuration,
    )

    frozen = _load_json(EXPECTATIONS_PATH)
    sched_cfg = frozen["scheduler"]
    torch.set_num_threads(2)
    reset_configuration()
    configure(dims=_dims(8))
    cleared = reset_configuration()
    hooks_dims_cleared = cleared.dims is None
    install()
    build_in_process_scheduler(
        model_path=str(args.model_path),
        device=str(sched_cfg["device"]),
        dtype=str(sched_cfg["dtype"]),
        tp_size=int(sched_cfg["tp_size"]),
        page_size=int(sched_cfg["page_size"]),
        context_length=int(sched_cfg["context_length"]),
        max_total_tokens=int(sched_cfg["max_total_tokens"]),
        max_running_requests=int(sched_cfg["max_running_requests"]),
        chunked_prefill_size=int(sched_cfg["chunked_prefill_size"]),
        random_seed=int(sched_cfg["random_seed"]),
    )
    worker = latest_worker()
    assert worker is not None
    print(
        json.dumps(
            {
                "hooks_dims_cleared": hooks_dims_cleared,
                "worker_dims": _dims_dict(worker.dims),
            },
            sort_keys=True,
        )
    )


def _evaluate_refusal_controls(
    args: argparse.Namespace,
    child_env: dict[str, str],
    frozen: dict[str, Any],
) -> list[dict[str, Any]]:
    from types import SimpleNamespace

    from simllm.adapters.sglang.worker import (
        SimWorkerConfig,
        _resolve_dims_override,
        configure,
        reset_configuration,
    )

    rows: list[dict[str, Any]] = []
    ep8 = _dims(8)
    ep4 = _dims(4)

    # R1: non-ModelDims configure(dims=...) rejected before mutating hooks
    reset_configuration()
    configure(dims=ep8)
    r1_passed = False
    r1_error = ""
    try:
        configure(dims="invalid")  # type: ignore[arg-type]
    except TypeError as exc:
        r1_error = str(exc)
        r1_passed = (
            "dims must be a ModelDims or None" in r1_error
            and configure().dims == ep8
        )
    finally:
        reset_configuration()
    rows.append(
        {
            "control_id": "R1_non_model_dims_hook",
            "diagnostic": r1_error,
            "passed": r1_passed,
        }
    )

    # R2: disagreeing configure(dims=...) vs SimWorkerConfig.model_dims_override
    r2_passed = False
    r2_error = ""
    try:
        _resolve_dims_override(ep8, SimWorkerConfig(model_dims_override=ep4), None)
    except ValueError as exc:
        r2_error = str(exc)
        r2_passed = "model_dims_override" in r2_error
    rows.append(
        {
            "control_id": "R2_hook_vs_config_conflict",
            "diagnostic": r2_error,
            "passed": r2_passed,
        }
    )

    # R3: disagreeing explicit configure(dims=...) vs step_sink.dims
    r3_passed = False
    r3_error = ""
    try:
        _resolve_dims_override(ep4, SimWorkerConfig(), SimpleNamespace(dims=ep8))
    except ValueError as exc:
        r3_error = str(exc)
        r3_passed = "step sink must select the same ModelDims" in r3_error
    rows.append(
        {
            "control_id": "R3_hook_vs_sink_conflict",
            "diagnostic": r3_error,
            "passed": r3_passed,
        }
    )

    # R4: reset_configuration() clears dims hook in a live SGLang worker process
    completed = subprocess.run(
        [
            str(args.sglang_python),
            str(Path(__file__).resolve()),
            "--child-reset-check",
            "--model-path",
            str(args.model_path),
        ],
        env=child_env,
        check=True,
        capture_output=True,
        text=True,
    )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    reset_obs = json.loads(lines[-1])
    expected_raw = frozen["geometries"]["unoverridden_reader_fallback"]
    r4_passed = (
        bool(reset_obs["hooks_dims_cleared"])
        and reset_obs["worker_dims"] == expected_raw
    )
    rows.append(
        {
            "control_id": "R4_reset_clears_dims_hook",
            "observed_resident_weight_bytes": reset_obs["worker_dims"][
                "resident_weight_bytes"
            ],
            "passed": r4_passed,
        }
    )
    return rows


def _launch_one_cell(
    sglang_python: Path,
    model_path: Path,
    run_dir: Path,
    cell_id: str,
    child_env: dict[str, str],
) -> str:
    subprocess.run(
        [
            str(sglang_python),
            str(Path(__file__).resolve()),
            "--child-cell",
            cell_id,
            "--model-path",
            str(model_path),
            "--run-dir",
            str(run_dir),
        ],
        env=child_env,
        check=True,
    )
    return cell_id


def _frac(obj: dict[str, int]) -> Fraction:
    return Fraction(int(obj["numerator"]), int(obj["denominator"]))


def run_study(args: argparse.Namespace) -> int:
    frozen, provenance = check_registry(args, require_clean=not args.allow_dirty)
    if args.check_only:
        print(
            json.dumps(
                {
                    "check_only": True,
                    "expectations_sha256": EXPECTATIONS_SHA256,
                    "freeze_commit": FREEZE_COMMIT,
                    "task_id": frozen["task_id"],
                },
                sort_keys=True,
            )
        )
        return 0

    args.run_dir.mkdir(parents=True, exist_ok=False)
    (args.run_dir / "cells").mkdir(parents=True, exist_ok=False)

    child_env = dict(os.environ)
    child_env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "SIMLLM_SGLANG_ENABLE": "1",
            "SIMLLM_HTSIM_RNIC": str(args.htsim_rnic),
            "PYTHONPATH": str(REPOSITORY_ROOT),
        }
    )

    all_cell_ids = [
        row["cell_id"] for row in frozen["cells"]["sink_cells"]
    ] + [row["cell_id"] for row in frozen["cells"]["control_cells"]]

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = [
            pool.submit(
                _launch_one_cell,
                args.sglang_python,
                args.model_path,
                args.run_dir,
                cell_id,
                child_env,
            )
            for cell_id in all_cell_ids
        ]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()

    cells: dict[str, dict[str, Any]] = {}
    for cell_id in all_cell_ids:
        cells[cell_id] = _load_json(
            args.run_dir / "cells" / cell_id / "cell_result.json"
        )

    refusal_rows = _evaluate_refusal_controls(args, child_env, frozen)

    # Fatal guards G1..G6
    valid_caches = {"RadixCache", "UnifiedRadixCache"}
    g1_ok = True  # check_registry passed without aborting
    g2_ok = all(
        c["worker_class"] == "SimTpModelWorker"
        and c["tree_cache_class"] in valid_caches
        and c["sink_identity_ok"]
        and c["batch_runs"] == c["record_count"] == c["result_count"]
        for c in cells.values()
    )
    g3_ok = all(
        c["conservation"]["mid_prompt_extend_rows"] == 0
        and c["conservation"]["retraction_count"] == 0
        and all(
            r["finish_reason"] == "length"
            and r["output_tokens"] == 12
            and r["reducer_token_count"] == 12
            for r in c["requests"]
        )
        for c in cells.values()
    )
    g4_ok = (
        sum(c["conservation"]["intervals"] for c in cells.values()) == 480
        and all(
            c["conservation"]["interval_conservation_failures"] == 0
            and c["conservation"]["inactive_component_violations"] == 0
            and c["conservation"]["artifact_partition_failures"] == 0
            and c["conservation"]["makespan_conservation_failures"] == 0
            for c in cells.values()
        )
    )
    sink_ids = [row["cell_id"] for row in frozen["cells"]["sink_cells"]]
    g5_ok = all(
        all(cells[cid]["routing_checks"].values()) for cid in sink_ids
    )
    ep8_lo, ep8_hi = frozen["sanity_bounds_ps"]["control_ep8_step0_bounds_ps"]
    ep4_lo, ep4_hi = frozen["sanity_bounds_ps"]["control_ep4_step0_bounds_ps"]
    g6_ok = (
        ep8_lo <= cells["control-ep8-matched"]["step0_latency_ps"] <= ep8_hi
        and ep4_lo <= cells["control-ep4-matched"]["step0_latency_ps"] <= ep4_hi
    )
    fatal_guards = [
        {"guard_id": "G1_provenance_and_end_to_end_v1_lock", "passed": g1_ok},
        {"guard_id": "G2_in_process_closed_loop_authority", "passed": g2_ok},
        {"guard_id": "G3_no_mid_prompt_extend_or_retraction_and_12_tokens", "passed": g3_ok},
        {"guard_id": "G4_seven_component_conservation_480_intervals", "passed": g4_ok},
        {"guard_id": "G5_captured_routing_on_all_sink_cells", "passed": g5_ok},
        {"guard_id": "G6_first_principles_step0_compute_bounds", "passed": g6_ok},
    ]

    # Exact-oracle rows E1..E4 (14 rows)
    ep8_geom = frozen["geometries"]["ep8_per_rank"]
    ep4_geom = frozen["geometries"]["ep4_per_rank"]
    raw_geom = frozen["geometries"]["unoverridden_reader_fallback"]
    exact_rows: list[dict[str, Any]] = []

    for sink_cid in ("ep8-400g", "ep8-200g", "ep8-100g"):
        ok = (
            cells[sink_cid]["worker_dims"] == ep8_geom
            and cells[sink_cid]["sink_dims"] == ep8_geom
            and cells["control-ep8-matched"]["worker_dims"] == ep8_geom
        )
        exact_rows.append(
            {
                "family": "E1",
                "passed": ok,
                "resident_weight_bytes": cells[sink_cid]["worker_dims"][
                    "resident_weight_bytes"
                ],
                "row_id": f"E1_{sink_cid}_matches_control_ep8_geometry",
            }
        )
    exact_rows.append(
        {
            "family": "E1",
            "passed": (
                cells["ep4-400g"]["worker_dims"] == ep4_geom
                and cells["ep4-400g"]["sink_dims"] == ep4_geom
                and cells["control-ep4-matched"]["worker_dims"] == ep4_geom
            ),
            "resident_weight_bytes": cells["ep4-400g"]["worker_dims"][
                "resident_weight_bytes"
            ],
            "row_id": "E1_ep4-400g_matches_control_ep4_geometry",
        }
    )

    for ctrl_spec, expected_geom in (
        (frozen["cells"]["control_cells"][0], ep8_geom),
        (frozen["cells"]["control_cells"][2], ep4_geom),
        (frozen["cells"]["control_cells"][3], raw_geom),
    ):
        cid = ctrl_spec["cell_id"]
        c = cells[cid]
        ok = (
            c["worker_dims"] == expected_geom
            and c["record_count"] == ctrl_spec["expected_steps"]
            and c["makespan_ps"] == ctrl_spec["expected_makespan_ps"]
            and c["step0_latency_ps"] == ctrl_spec["expected_step0_ps"]
        )
        exact_rows.append(
            {
                "family": "E2",
                "makespan_ps": c["makespan_ps"],
                "passed": ok,
                "row_id": f"E2_{cid}_exact_trajectory",
                "step0_latency_ps": c["step0_latency_ps"],
                "steps": c["record_count"],
            }
        )
    exact_rows.append(
        {
            "family": "E2",
            "mismatches": sum(
                c["stdlib_metric_mismatches"] for c in cells.values()
            ),
            "passed": all(c["stdlib_metric_mismatches"] == 0 for c in cells.values()),
            "row_id": "E2_stdlib_fraction_recomputation_40_request_rows",
        }
    )

    for matched_id, legacy_id in (
        ("ep8-400g", "ep8-400g-legacy"),
        ("ep4-400g", "ep4-400g-legacy"),
    ):
        cm = cells[matched_id]
        cl = cells[legacy_id]
        ok = (
            cm["steps_jsonl_sha256"] == cl["steps_jsonl_sha256"]
            and cm["goal_manifest"] == cl["goal_manifest"]
            and cm["csv_manifest"] == cl["csv_manifest"]
            and cm["step_results_tuple"] == cl["step_results_tuple"]
            and cm["requests"] == cl["requests"]
        )
        exact_rows.append(
            {
                "csv_files_compared": cm["csv_file_count"],
                "family": "E3",
                "goal_files_compared": cm["goal_file_count"],
                "passed": ok,
                "row_id": f"E3_{matched_id}_vs_{legacy_id}_byte_identical_artifacts",
                "steps_jsonl_sha256": cm["steps_jsonl_sha256"],
            }
        )
    exact_rows.append(
        {
            "family": "E3",
            "passed": (
                cells["control-ep8-matched"]["steps_jsonl_sha256"]
                == cells["control-ep8-config-override"]["steps_jsonl_sha256"]
                and cells["control-ep8-matched"]["step_results_tuple"]
                == cells["control-ep8-config-override"]["step_results_tuple"]
                and cells["control-ep8-matched"]["requests"]
                == cells["control-ep8-config-override"]["requests"]
            ),
            "row_id": "E3_control_hook_dims_vs_config_override_byte_identical",
        }
    )

    ep8_sink_specs = frozen["cells"]["sink_cells"][:3]
    exact_rows.append(
        {
            "family": "E4",
            "passed": all(
                cells[s["cell_id"]]["record_count"] == s["expected_steps"]
                and cells[s["cell_id"]]["htsim_runs"] == s["expected_htsim_runs"]
                and cells[s["cell_id"]]["routed_bytes"] == s["expected_routed_bytes"]
                and cells[s["cell_id"]]["peak_rank_egress_bytes"]
                == s["expected_peak_rank_egress"]
                for s in ep8_sink_specs
            ),
            "row_id": "E4_ep8_sink_ladder_reproduces_end_to_end_v1_counts_and_bytes",
        }
    )
    ep4_spec = frozen["cells"]["sink_cells"][3]
    exact_rows.append(
        {
            "family": "E4",
            "passed": (
                cells["ep4-400g"]["record_count"] == ep4_spec["expected_steps"]
                and cells["ep4-400g"]["htsim_runs"] == ep4_spec["expected_htsim_runs"]
                and cells["ep4-400g"]["routed_bytes"]
                == ep4_spec["expected_routed_bytes"]
                and cells["ep4-400g"]["peak_rank_egress_bytes"]
                == ep4_spec["expected_peak_rank_egress"]
            ),
            "row_id": "E4_ep4_sink_cell_reproduces_end_to_end_v1_counts_and_bytes",
        }
    )
    rounding_cap = int(frozen["layer_calc_rounding_ceiling_ps"])
    exact_rows.append(
        {
            "ep4_service_minus_estimate_ps": abs(
                cells["ep4-400g"]["step0_compute_service_ps"]
                - cells["control-ep4-matched"]["step0_latency_ps"]
            ),
            "ep8_service_minus_estimate_ps": abs(
                cells["ep8-400g"]["step0_compute_service_ps"]
                - cells["control-ep8-matched"]["step0_latency_ps"]
            ),
            "family": "E4",
            "passed": (
                cells["ep8-400g"]["step0_compute_estimate_ps"]
                == cells["control-ep8-matched"]["step0_latency_ps"]
                and cells["ep4-400g"]["step0_compute_estimate_ps"]
                == cells["control-ep4-matched"]["step0_latency_ps"]
                and abs(
                    cells["ep8-400g"]["step0_compute_service_ps"]
                    - cells["control-ep8-matched"]["step0_latency_ps"]
                )
                <= rounding_cap
                and abs(
                    cells["ep4-400g"]["step0_compute_service_ps"]
                    - cells["control-ep4-matched"]["step0_latency_ps"]
                )
                <= rounding_cap
            ),
            "row_id": "E4_step0_compute_estimate_and_layer_calc_alignment",
        }
    )

    # Prospective behavioral instances B1..B4 (12 instances)
    behavioral_rows: list[dict[str, Any]] = []
    behavioral_rows.append(
        {
            "family": "B1",
            "instance_id": "B1_ep8_step_count_strict_monotonicity_with_control",
            "observed": [
                cells["ep8-100g"]["record_count"],
                cells["ep8-200g"]["record_count"],
                cells["ep8-400g"]["record_count"],
                cells["control-ep8-matched"]["record_count"],
            ],
            "passed": (
                cells["ep8-100g"]["record_count"]
                < cells["ep8-200g"]["record_count"]
                < cells["ep8-400g"]["record_count"]
                < cells["control-ep8-matched"]["record_count"]
            ),
        }
    )
    behavioral_rows.append(
        {
            "family": "B1",
            "instance_id": "B1_ep8_makespan_strict_monotonicity_with_control",
            "observed_ps": [
                cells["control-ep8-matched"]["makespan_ps"],
                cells["ep8-400g"]["makespan_ps"],
                cells["ep8-200g"]["makespan_ps"],
                cells["ep8-100g"]["makespan_ps"],
            ],
            "passed": (
                cells["control-ep8-matched"]["makespan_ps"]
                < cells["ep8-400g"]["makespan_ps"]
                < cells["ep8-200g"]["makespan_ps"]
                < cells["ep8-100g"]["makespan_ps"]
            ),
        }
    )
    ctrl_ep8_reqs = {
        r["request_id"]: r for r in cells["control-ep8-matched"]["requests"]
    }
    sink_ep8_reqs = {r["request_id"]: r for r in cells["ep8-400g"]["requests"]}
    for rid in frozen["scheduler"]["request_ids"]:
        rc = ctrl_ep8_reqs[rid]
        rs = sink_ep8_reqs[rid]
        behavioral_rows.append(
            {
                "control_ttft_ps": rc["ttft_ps"],
                "family": "B1",
                "instance_id": f"B1_{rid}_control_ep8_beats_ep8_400g_ttft_and_tpot",
                "passed": (
                    rc["ttft_ps"] < rs["ttft_ps"]
                    and _frac(rc["tpot_ps"]) < _frac(rs["tpot_ps"])
                ),
                "sink_400g_ttft_ps": rs["ttft_ps"],
            }
        )

    behavioral_rows.append(
        {
            "family": "B2",
            "instance_id": "B2_ep4_step_count_and_makespan_ordering",
            "observed_makespans_ps": [
                cells["control-ep4-matched"]["makespan_ps"],
                cells["ep4-400g"]["makespan_ps"],
            ],
            "observed_steps": [
                cells["ep4-400g"]["record_count"],
                cells["control-ep4-matched"]["record_count"],
            ],
            "passed": (
                cells["ep4-400g"]["record_count"]
                < cells["control-ep4-matched"]["record_count"]
                and cells["control-ep4-matched"]["makespan_ps"]
                < cells["ep4-400g"]["makespan_ps"]
            ),
        }
    )
    ctrl_ep4_reqs = {
        r["request_id"]: r for r in cells["control-ep4-matched"]["requests"]
    }
    sink_ep4_reqs = {r["request_id"]: r for r in cells["ep4-400g"]["requests"]}
    behavioral_rows.append(
        {
            "family": "B2",
            "instance_id": "B2_ep4_all_requests_ttft_and_tpot_strictly_below_400g",
            "passed": all(
                ctrl_ep4_reqs[rid]["ttft_ps"] < sink_ep4_reqs[rid]["ttft_ps"]
                and _frac(ctrl_ep4_reqs[rid]["tpot_ps"])
                < _frac(sink_ep4_reqs[rid]["tpot_ps"])
                for rid in frozen["scheduler"]["request_ids"]
            ),
        }
    )

    b3_lo, b3_hi = frozen["behavioral_bands"]["B3_control_ep4_over_ep8_step0_ratio"]
    b3_ratio = (
        cells["control-ep4-matched"]["step0_latency_ps"]
        / cells["control-ep8-matched"]["step0_latency_ps"]
    )
    behavioral_rows.append(
        {
            "band": [b3_lo, b3_hi],
            "family": "B3",
            "instance_id": "B3_control_ep4_over_ep8_step0_ratio_in_band",
            "observed_ratio": round(b3_ratio, 6),
            "passed": b3_lo <= b3_ratio <= b3_hi,
        }
    )
    behavioral_rows.append(
        {
            "family": "B3",
            "instance_id": "B3_control_ep8_makespan_strictly_below_control_ep4",
            "observed_makespans_ps": [
                cells["control-ep8-matched"]["makespan_ps"],
                cells["control-ep4-matched"]["makespan_ps"],
            ],
            "passed": (
                cells["control-ep8-matched"]["makespan_ps"]
                < cells["control-ep4-matched"]["makespan_ps"]
            ),
        }
    )

    b4_lo, b4_hi = frozen["behavioral_bands"]["B4_unoverridden_over_ep8_step0_ratio"]
    b4_ratio = (
        cells["control-unoverridden-baseline"]["step0_latency_ps"]
        / cells["control-ep8-matched"]["step0_latency_ps"]
    )
    behavioral_rows.append(
        {
            "band": [b4_lo, b4_hi],
            "family": "B4",
            "instance_id": "B4_unoverridden_over_ep8_step0_ratio_in_band",
            "observed_ratio": round(b4_ratio, 6),
            "passed": b4_lo <= b4_ratio <= b4_hi,
        }
    )
    behavioral_rows.append(
        {
            "family": "B4",
            "instance_id": "B4_matched_control_removes_step_count_inversion",
            "observed_steps": {
                "control_ep8_matched": cells["control-ep8-matched"]["record_count"],
                "control_unoverridden_baseline": cells[
                    "control-unoverridden-baseline"
                ]["record_count"],
                "ep8_100g": cells["ep8-100g"]["record_count"],
                "ep8_400g": cells["ep8-400g"]["record_count"],
            },
            "passed": (
                cells["control-unoverridden-baseline"]["record_count"]
                < cells["ep8-100g"]["record_count"]
                and cells["control-ep8-matched"]["record_count"]
                > cells["ep8-400g"]["record_count"]
            ),
        }
    )

    denoms = frozen["denominators"]
    if (
        len(fatal_guards) != denoms["fatal_guards"]
        or len(exact_rows) != denoms["exact_oracle_rows"]
        or len(behavioral_rows) != denoms["behavioral_instances"]
        or len(refusal_rows) != denoms["refusal_controls"]
    ):
        raise AssertionError("evaluated evidence counts drifted from frozen denominators")

    fatal_ok = all(g["passed"] for g in fatal_guards)
    exact_passed = sum(1 for r in exact_rows if r["passed"])
    behav_passed = sum(1 for r in behavioral_rows if r["passed"])
    refusal_passed = sum(1 for r in refusal_rows if r["passed"])

    if not fatal_ok:
        verdict = "VOID"
    elif (
        exact_passed == len(exact_rows)
        and behav_passed == len(behavioral_rows)
        and refusal_passed == len(refusal_rows)
    ):
        verdict = "PASS"
    else:
        verdict = "FAIL"

    # Strip verbose per-file manifests from top-level published results.json while
    # retaining file counts and manifest SHA-256 digests.
    published_cells: dict[str, Any] = {}
    for cid, payload in cells.items():
        compact = {
            k: v
            for k, v in payload.items()
            if k not in ("csv_manifest", "goal_manifest", "step_results_tuple")
        }
        published_cells[cid] = compact

    summary = {
        "behavioral": {
            "evaluated": len(behavioral_rows),
            "passed": behav_passed,
            "rows": behavioral_rows,
        },
        "cells": published_cells,
        "exact_oracle": {
            "evaluated": len(exact_rows),
            "passed": exact_passed,
            "rows": exact_rows,
        },
        "fatal_guards": {
            "evaluated": len(fatal_guards),
            "passed": sum(1 for g in fatal_guards if g["passed"]),
            "rows": fatal_guards,
        },
        "provenance": provenance,
        "refusal_controls": {
            "evaluated": len(refusal_rows),
            "passed": refusal_passed,
            "rows": refusal_rows,
        },
        "schema": RESULT_SCHEMA,
        "task_id": "SGL-25",
        "verdict": verdict,
    }
    _write_json(args.run_dir / "results.json", summary)
    print(
        json.dumps(
            {
                "behavioral": f"{behav_passed}/{len(behavioral_rows)}",
                "exact_oracle": f"{exact_passed}/{len(exact_rows)}",
                "fatal_guards": f"{sum(1 for g in fatal_guards if g['passed'])}/{len(fatal_guards)}",
                "refusal_controls": f"{refusal_passed}/{len(refusal_rows)}",
                "results_sha256": _sha256(args.run_dir / "results.json"),
                "verdict": verdict,
            },
            sort_keys=True,
        )
    )
    return 0 if verdict == "PASS" else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--sglang-python", type=Path)
    parser.add_argument("--sglang-source", type=Path)
    parser.add_argument("--htsim-rnic", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--max-workers", type=int, default=5)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--child-cell", type=str, default=None)
    parser.add_argument("--child-reset-check", action="store_true")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.child_cell is not None:
        _run_child_cell(args)
        return
    if args.child_reset_check:
        _run_child_reset_check(args)
        return
    for required in ("model_path", "sglang_python", "sglang_source", "htsim_rnic", "run_dir"):
        if getattr(args, required) is None:
            parser.error(f"--{required.replace('_', '-')} is required")
    raise SystemExit(run_study(args))


if __name__ == "__main__":
    main()
