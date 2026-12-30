"""Run the frozen PLAY-15 inter-token decode interval composition split study.

This driver executes the nine-cell (3 arrival families x 3 link rates) replay
frozen in ``expectations.json``, reduces per-request TTFT, TPOT and per-interval
scheduling compositions through :class:`~simllm.backends.HtsimRequestMetricReducer`,
and scores the composition-stable serialization bound and additive co-scheduling
TPOT decomposition through :func:`~simllm.backends.compare_request_tpot_composition`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import fields, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
FREEZE_COMMIT = "5861fca8c1c85d76a86193cfd227be98d76f7ec6"
EXPECTED_EXPECTATIONS_SHA256 = (
    "0fd5d36d6ecce696e29b32455fb6ed3d25be9020fdc40672c2f6c69564e246b2"
)
PS_PER_SECOND = 1_000_000_000_000


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_expectations() -> dict[str, Any]:
    raw = EXPECTATIONS_PATH.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_EXPECTATIONS_SHA256:
        raise SystemExit(
            f"expectations.json SHA-256 drifted: {digest} != {EXPECTED_EXPECTATIONS_SHA256}"
        )
    return json.loads(raw.decode("utf-8"))


def _model_snapshot_path(cache_dir: Path, expectations: dict[str, Any]) -> Path:
    revision = expectations["model"]["revision"]
    return (
        cache_dir
        / "hub"
        / "models--ibm-granite--granite-3.0-1b-a400m-instruct"
        / "snapshots"
        / revision
    )


def check_only(args: argparse.Namespace) -> dict[str, Any]:
    expectations = load_expectations()
    model_dir = _model_snapshot_path(args.cache_dir, expectations)
    config_path = model_dir / "config.json"
    if not model_dir.is_dir() or not config_path.is_file():
        raise SystemExit(f"pinned model snapshot is missing: {model_dir}")
    config_sha = file_sha256(config_path)
    if config_sha != expectations["model"]["config_sha256"]:
        raise SystemExit(
            f"pinned model config.json SHA-256 mismatch: {config_sha}"
        )
    vllm_version = importlib.metadata.version("vllm")
    expected_vllm = expectations["frontend"]["version"]
    if vllm_version.split("+")[0] != expected_vllm:
        raise SystemExit(
            f"expected vLLM {expected_vllm}, observed {vllm_version!r}"
        )
    if not args.htsim_rnic.is_file() or not (args.htsim_rnic.stat().st_mode & 0o111):
        raise SystemExit(f"htsim_rnic is missing or not executable: {args.htsim_rnic}")
    txt2bin = os.environ.get("SIMLLM_TXT2BIN")
    if txt2bin is not None:
        converter = Path(txt2bin)
        if not converter.is_file() or not (converter.stat().st_mode & 0o111):
            raise SystemExit(f"SIMLLM_TXT2BIN is not executable: {converter}")
    denoms = expectations["denominators"]
    if len(expectations["cells"]) != denoms["cells"]:
        raise AssertionError("cell count disagrees with frozen denominators")
    return expectations


@contextmanager
def offline_environment() -> Iterator[None]:
    values = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_DISABLE_REQUEST_ID_RANDOMIZATION": "1",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_USE_V1": "1",
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "SIMLLM_VLLM_WORKER_MODE": "skeleton",
        "SIMLLM_VLLM_MODE": "virtual",
    }
    previous = {name: os.environ.get(name) for name in values}
    try:
        os.environ.update(values)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _capture(args: argparse.Namespace, expectations: dict[str, Any]) -> None:
    from simllm.preplay import (
        PreplayRequest,
        SamplingConfig,
        read_preplay_trace,
        run_transformers_preplay,
    )

    capture_dir = args.run_dir / "capture"
    capture_dir.mkdir(parents=True, exist_ok=False)
    trace_path = capture_dir / "greedy.jsonl"
    with offline_environment():
        run_transformers_preplay(
            (
                PreplayRequest(
                    request_id=spec["request_id"],
                    prompt=spec["prompt"],
                    max_new_tokens=int(spec["max_new_tokens"]),
                )
                for spec in expectations["request_specs"]
            ),
            trace_path,
            model_id=expectations["model"]["model_id"],
            revision=expectations["model"]["revision"],
            cache_dir=args.cache_dir,
            sampling=SamplingConfig.greedy(),
        )
    trace = read_preplay_trace(trace_path)
    summary = {
        "sha256": file_sha256(trace_path),
        "requests": [
            {
                "request_id": request.request_id,
                "prompt_tokens": len(request.input_token_ids),
                "output_tokens": len(request.output_token_ids),
                "stop_reason": request.stop_reason.value,
            }
            for request in trace.requests
        ],
    }
    (capture_dir / "capture_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _raw_capture(trace_path: Path) -> dict[str, Any]:
    """Read greedy.jsonl with the standard library alone."""

    requests: dict[str, dict[str, Any]] = {}
    forwards: dict[tuple[str, str], list[dict[str, Any]]] = {}
    header: dict[str, Any] = {}
    footer: dict[str, Any] = {}
    with trace_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            kind = row["row_type"]
            if kind == "header":
                header = row["provenance"]
            elif kind == "footer":
                footer = row
            elif kind == "request":
                requests[row["request_id"]] = {
                    "input_token_ids": list(row["input_token_ids"]),
                    "output_token_ids": list(row["output_token_ids"]),
                    "stop_reason": row["stop_reason"],
                    "stop_strings": list(row["stop_strings"]),
                    "max_new_tokens": row["max_new_tokens"],
                }
            elif kind == "forward-token":
                key = (row["request_id"], row["phase"])
                routing = {
                    entry["layer_index"]: tuple(entry["expert_ids"])
                    for entry in row["routing"]
                }
                forwards.setdefault(key, []).append(
                    {
                        "token_index": row["token_index"],
                        "token_id": row["token_id"],
                        "routing": routing,
                    }
                )
            else:
                raise AssertionError(f"unexpected capture row_type {kind!r}")
    for key, rows in forwards.items():
        if [row["token_index"] for row in rows] != list(range(len(rows))):
            raise AssertionError(f"non-contiguous capture forward rows for {key}")
    return {"header": header, "footer": footer, "requests": requests, "forwards": forwards}


def _dims(geometry: dict[str, Any], ep_world: int) -> Any:
    from simllm.compute import ModelDims

    num_experts = int(geometry["num_experts"])
    return ModelDims(
        num_layers=int(geometry["num_layers"]),
        hidden_size=int(geometry["hidden_size"]),
        intermediate_size=int(geometry["intermediate_size"]),
        num_heads=int(geometry["num_heads"]),
        num_kv_heads=int(geometry["num_kv_heads"]),
        head_size=int(geometry["head_size"]),
        vocab_size=int(geometry["vocab_size"]),
        dtype_bytes=int(geometry["dtype_bytes"]),
        num_experts=num_experts,
        top_k=int(geometry["top_k"]),
        moe_intermediate_size=int(geometry["moe_intermediate_size"]),
        local_num_experts=num_experts // ep_world,
    )


def _goal_sends(path: Path) -> dict[int, dict[tuple[int, int], int]]:
    result: dict[int, dict[tuple[int, int], int]] = {}
    rank = -1
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("rank "):
            rank = int(line.split()[1])
        if ": send " not in line:
            continue
        words = line.split()
        pair = (rank, int(words[4]))
        tag = int(words[6])
        bucket = result.setdefault(tag, {})
        if pair in bucket:
            raise AssertionError(f"{path.name}: duplicate send for tag {tag}, pair {pair}")
        bucket[pair] = int(words[2].removesuffix("b"))
    return result


def _independent_request_pairs(
    record: Any,
    raw: dict[str, Any],
    *,
    ep_world: int,
    num_layers: int,
    top_k: int,
    vector_bytes: int,
    engine_rank: int,
) -> dict[str, dict[tuple[str, int, int], int]]:
    tables: dict[str, dict[tuple[str, int, int], int]] = {}
    for scheduled in record.scheduled:
        if scheduled.num_new_tokens == 0:
            continue
        request_id = scheduled.request_id
        entry = raw["requests"][request_id]
        prompt_len = len(entry["input_token_ids"])
        if scheduled.phase.value == "prefill":
            end = scheduled.context_length
            start = end - scheduled.num_new_tokens
            rows = raw["forwards"][(request_id, "prefill")]
        else:
            start = scheduled.context_length - scheduled.num_new_tokens - prompt_len
            end = start + scheduled.num_new_tokens
            rows = raw["forwards"][(request_id, "decode")]
        if start < 0 or end > len(rows) or start >= end:
            raise AssertionError(
                f"independent slice [{start}, {end}) for {request_id} outside capture"
            )
        for row in rows[start:end]:
            for layer in range(num_layers):
                experts = row["routing"][layer]
                if len(experts) != top_k:
                    raise AssertionError("capture row top_k mismatch")
                destinations = {expert % ep_world for expert in experts}
                destinations.discard(engine_rank)
                for destination in destinations:
                    dispatch_id = f"step-{record.step_index}:layer-{layer}:ep-dispatch"
                    combine_id = f"step-{record.step_index}:layer-{layer}:ep-combine"
                    dispatch = tables.setdefault(dispatch_id, {})
                    combine = tables.setdefault(combine_id, {})
                    d_key = (request_id, engine_rank, destination)
                    c_key = (request_id, destination, engine_rank)
                    dispatch[d_key] = dispatch.get(d_key, 0) + vector_bytes
                    combine[c_key] = combine.get(c_key, 0) + vector_bytes
    return tables


def _library_request_pairs(
    record: Any,
    dims: Any,
    ep_ranks: tuple[int, ...],
    supply: Any,
) -> dict[str, dict[tuple[str, int, int], int]]:
    from simllm.traffic import step_moe_alltoalls

    operations = step_moe_alltoalls(record, dims, ep_ranks, routed_supply=supply)
    tables: dict[str, dict[tuple[str, int, int], int]] = {}
    for operation in operations:
        operation_id = (
            f"step-{record.step_index}:layer-{operation.layer}:ep-{operation.phase}"
        )
        tables[operation_id] = {
            (request_id, source, destination): size
            for request_id, source, destination, size in operation.request_pair_payload_bytes
        }
    return tables


def _check_step_routing(
    record: Any,
    locality: Any,
    raw: dict[str, Any],
    *,
    dims: Any,
    ep_ranks: tuple[int, ...],
    supply: Any,
    workdir: Path,
    routing: dict[str, Any],
    geometry: dict[str, Any],
) -> None:
    num_layers = int(geometry["num_layers"])
    top_k = int(geometry["top_k"])
    vector_bytes = int(geometry["hidden_size"]) * int(geometry["dtype_bytes"])
    engine_rank = int(geometry["engine_rank"])

    independent = _independent_request_pairs(
        record,
        raw,
        ep_world=len(ep_ranks),
        num_layers=num_layers,
        top_k=top_k,
        vector_bytes=vector_bytes,
        engine_rank=engine_rank,
    )
    library = _library_request_pairs(record, dims, ep_ranks, supply)
    for operation_id in sorted(set(independent) | set(library)):
        expected = independent.get(operation_id, {})
        actual = library.get(operation_id, {})
        routing["request_pair_rows"] += len(expected)
        if expected != actual:
            routing["request_pair_mismatches"].append(
                {
                    "operation_id": operation_id,
                    "expected_rows": len(expected),
                    "actual_rows": len(actual),
                }
            )
    for index, operation_ids in enumerate(locality.artifact_operation_ids):
        moe_ids = [op_id for op_id in operation_ids if ":ep-" in op_id]
        if not moe_ids:
            continue
        if len(moe_ids) != 1:
            raise AssertionError("one executed artifact carries multiple MoE operations")
        operation_id = moe_ids[0]
        goal_path = workdir / f"step-{record.step_index:06d}.artifact-{index:04d}.goal"
        if not goal_path.is_file():
            routing["goal_mismatches"].append(
                {"operation_id": operation_id, "reason": "missing_goal_file"}
            )
            continue
        sends = _goal_sends(goal_path)
        observed: dict[tuple[int, int], int] = {}
        for pairs in sends.values():
            for pair, size in pairs.items():
                observed[pair] = observed.get(pair, 0) + size
        expected_pairs: dict[tuple[int, int], int] = {}
        for (_request_id, source, destination), size in independent.get(
            operation_id, {}
        ).items():
            pair = (source, destination)
            expected_pairs[pair] = expected_pairs.get(pair, 0) + size
        routing["goal_rows"] += len(expected_pairs)
        if observed != expected_pairs:
            routing["goal_mismatches"].append(
                {
                    "operation_id": operation_id,
                    "artifact": goal_path.name,
                }
            )
        is_dispatch = operation_id.endswith(":ep-dispatch")
        for source, destination in observed:
            owner = source if is_dispatch else destination
            if owner != engine_rank:
                routing["ownership_violations"].append(
                    {
                        "operation_id": operation_id,
                        "source": source,
                        "destination": destination,
                    }
                )


def _attribution_to_dict(attribution: Any) -> dict[str, int]:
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


def _attribution_from_dict(payload: dict[str, Any]) -> Any:
    from simllm.core import LatencyAttribution

    return LatencyAttribution(
        queue_ps=int(payload["queue_ps"]),
        kv_ps=int(payload["kv_ps"]),
        kernel_ps=int(payload["kernel_ps"]),
        dma_ps=int(payload["dma_ps"]),
        collective_ps=int(payload["collective_ps"]),
        nic_ps=int(payload["nic_ps"]),
        control_ps=int(payload["control_ps"]),
    )


def _media_to_dict(media: Any) -> dict[str, int]:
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


def _media_from_dict(payload: dict[str, Any]) -> Any:
    from simllm.backends import MediumAttribution

    return MediumAttribution(
        queue_ps=int(payload["queue_ps"]),
        kernel_ps=int(payload["kernel_ps"]),
        nvlink_ps=int(payload["nvlink_ps"]),
        fabric_ps=int(payload["fabric_ps"]),
        co_critical_ps=int(payload["co_critical_ps"]),
        collective_base_ps=int(payload["collective_base_ps"]),
        collective_floor_ps=int(payload["collective_floor_ps"]),
        collective_registration_ps=int(payload["collective_registration_ps"]),
        control_ps=int(payload["control_ps"]),
    )


def _interval_to_dict(record: Any) -> dict[str, Any]:
    return {
        "request_id": record.request_id,
        "interval_index": record.interval_index,
        "from_token_index": record.from_token_index,
        "to_token_index": record.to_token_index,
        "started_at_ps": record.started_at_ps,
        "completed_at_ps": record.completed_at_ps,
        "latency_ps": record.latency_ps,
        "attribution": _attribution_to_dict(record.attribution),
        "media": _media_to_dict(record.media),
        "steps": [
            {
                "step_index": step.step_index,
                "scheduled": [
                    {
                        "request_id": member.request_id,
                        "phase": member.phase.value,
                        "num_new_tokens": member.num_new_tokens,
                        "context_length": member.context_length,
                    }
                    for member in step.scheduled
                ],
            }
            for step in record.steps
        ],
    }


def _interval_from_dict(payload: dict[str, Any]) -> Any:
    from simllm.backends import (
        DecodeIntervalRecord,
        IntervalStepComposition,
        ScheduledStepMember,
    )
    from simllm.core import RequestPhase

    return DecodeIntervalRecord(
        request_id=str(payload["request_id"]),
        interval_index=int(payload["interval_index"]),
        from_token_index=int(payload["from_token_index"]),
        to_token_index=int(payload["to_token_index"]),
        started_at_ps=int(payload["started_at_ps"]),
        completed_at_ps=int(payload["completed_at_ps"]),
        latency_ps=int(payload["latency_ps"]),
        attribution=_attribution_from_dict(payload["attribution"]),
        media=_media_from_dict(payload["media"]),
        steps=tuple(
            IntervalStepComposition(
                step_index=int(step["step_index"]),
                scheduled=tuple(
                    ScheduledStepMember(
                        request_id=str(member["request_id"]),
                        phase=RequestPhase(member["phase"]),
                        num_new_tokens=int(member["num_new_tokens"]),
                        context_length=int(member["context_length"]),
                    )
                    for member in step["scheduled"]
                ),
            )
            for step in payload["steps"]
        ),
    )


def _totals_from_row(row: dict[str, Any]) -> Any:
    from simllm.backends import RequestLatencyTotals

    tpot = (
        None
        if row["tpot_numerator"] is None
        else Fraction(int(row["tpot_numerator"]), int(row["tpot_denominator"]))
    )
    return RequestLatencyTotals(
        request_id=str(row["request_id"]),
        arrived_at_ps=int(row["arrival_ps"]),
        first_token_at_ps=int(row["first_token_at_ps"]),
        last_token_at_ps=int(row["last_token_at_ps"]),
        token_count=int(row["token_count"]),
        ttft_ps=int(row["ttft_ps"]),
        tpot_ps=tpot,
        ttft_attribution=_attribution_from_dict(row["ttft_attribution"]),
        decode_attribution=_attribution_from_dict(row["decode_attribution"]),
        ttft_media=_media_from_dict(row["ttft_media"]),
        decode_media=_media_from_dict(row["decode_media"]),
    )


def _observe_outputs(
    outputs: Sequence[Any],
    completed_at_ps: int,
    served: dict[str, list[int]],
    token_times: dict[str, list[int]],
    finishes: dict[str, dict[str, Any]],
) -> None:
    for output in outputs:
        request_id = output.request_id
        if request_id not in served or len(output.outputs) != 1:
            raise AssertionError("engine returned unknown or multi-choice request")
        choice = output.outputs[0]
        cumulative = list(choice.token_ids)
        previous = served[request_id]
        if cumulative[: len(previous)] != previous:
            raise AssertionError(f"request {request_id} mutated emitted prefix")
        new_tokens = cumulative[len(previous) :]
        served[request_id].extend(new_tokens)
        token_times[request_id].extend([completed_at_ps] * len(new_tokens))
        if output.finished:
            if request_id in finishes:
                raise AssertionError(f"request {request_id} finished twice")
            finishes[request_id] = {
                "finish_reason": choice.finish_reason,
                "stop_reason": choice.stop_reason,
            }


def _verify_interval_steps_against_stream(
    steps_jsonl_path: Path,
    results_by_step: dict[int, int],
    decode_intervals: dict[str, tuple[Any, ...]],
) -> dict[str, Any]:
    """Independently reconstruct per-interval step chains from steps.jsonl."""

    from simllm.core import sampled_request_ids, step_records_from_jsonl

    stream_records = tuple(step_records_from_jsonl(steps_jsonl_path))
    expected_by_req: dict[str, list[list[tuple[int, tuple[tuple[str, str, int, int], ...]]]]] = {}
    pending_by_req: dict[str, list[tuple[int, tuple[tuple[str, str, int, int], ...]]]] = {}
    seen_first_token: set[str] = set()

    for rec in stream_records:
        if not rec.scheduled:
            continue
        sampled = sampled_request_ids(rec)
        step_sig = (
            rec.step_index,
            tuple(
                (
                    s.request_id,
                    s.phase.value,
                    s.num_new_tokens,
                    s.context_length,
                )
                for s in rec.scheduled
            ),
        )
        if rec.step_index not in results_by_step:
            raise AssertionError(f"missing result for step {rec.step_index}")
        for scheduled in rec.scheduled:
            req_id = scheduled.request_id
            chain = pending_by_req.setdefault(req_id, [])
            chain.append(step_sig)
            if req_id not in sampled:
                continue
            if req_id not in seen_first_token:
                seen_first_token.add(req_id)
                pending_by_req[req_id] = []
            else:
                expected_by_req.setdefault(req_id, []).append(list(chain))
                pending_by_req[req_id] = []

    compared_intervals = 0
    mismatches: list[dict[str, Any]] = []
    for req_id, intervals in decode_intervals.items():
        expected_chains = expected_by_req.get(req_id, [])
        if len(intervals) != len(expected_chains):
            mismatches.append(
                {
                    "request_id": req_id,
                    "reason": "interval_count_mismatch",
                    "observed": len(intervals),
                    "expected": len(expected_chains),
                }
            )
            continue
        for iv, exp_chain in zip(intervals, expected_chains, strict=True):
            compared_intervals += 1
            obs_chain = [(step.step_index, step.exact_key) for step in iv.steps]
            if obs_chain != exp_chain:
                mismatches.append(
                    {
                        "request_id": req_id,
                        "interval_index": iv.interval_index,
                    }
                )
    return {
        "compared_intervals": compared_intervals,
        "mismatches": mismatches,
    }


def _run_cell(
    args: argparse.Namespace,
    expectations: dict[str, Any],
    cell_id: str,
) -> None:
    from vllm import LLM, SamplingParams

    from simllm.adapters.vllm import (
        SimExecutorConfig,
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
    from simllm.compute import GPU_ENVELOPES, HostInitiationModel, RooflineProvider
    from simllm.core import RequestBookkeeper, framework_request_arrivals
    from simllm.preplay import (
        RequestArrival,
        join_preplay_arrivals,
        project_preplay_routing,
        read_preplay_trace,
        write_preplay_replay_run,
        write_routed_experts,
    )
    from simllm.traffic import ExpertPlacementSnapshot, RoutedMoeSupply
    from simllm.workload import AdmissionMode, RequestAdmissionGate

    cell_specs = {c["cell_id"]: c for c in expectations["cells"]}
    if cell_id not in cell_specs:
        raise SystemExit(f"unknown cell_id {cell_id!r}")
    cell_spec = cell_specs[cell_id]
    geometry = expectations["geometry"]
    sched_defaults = expectations["scheduler_defaults"]
    ep_world = int(cell_spec["ep_world"])
    bandwidth_bps = int(cell_spec["bandwidth_bps"])
    arrival_spacing_ps = int(cell_spec["arrival_spacing_ps"])
    request_ids = tuple(cell_spec["request_ids"])
    ep_ranks = tuple(range(ep_world))
    num_layers = int(geometry["num_layers"])
    num_experts = int(geometry["num_experts"])
    engine_rank = int(geometry["engine_rank"])

    cell_dir = args.run_dir / "cells" / cell_id
    cell_dir.mkdir(parents=True, exist_ok=False)
    trace_path = args.run_dir / "capture" / "greedy.jsonl"
    trace = read_preplay_trace(trace_path)
    raw = _raw_capture(trace_path)
    requests = {
        req.request_id: req
        for req in trace.requests
        if req.request_id in request_ids
    }
    if set(requests) != set(request_ids):
        raise AssertionError(f"capture missing requests for {cell_id}")

    bookkeeper = RequestBookkeeper()
    replay_run = join_preplay_arrivals(
        (
            RequestArrival(
                request_id=request_id,
                arrived_at_ps=index * arrival_spacing_ps,
            )
            for index, request_id in enumerate(request_ids)
        ),
        trace_path,
        bookkeeper,
    )
    replay_path = write_preplay_replay_run(replay_run, cell_dir / "replay-run.json")
    routed = project_preplay_routing(replay_run)
    write_routed_experts(routed, cell_dir / "routed-experts.json")
    arrivals = {
        arrival.request_id: arrival.arrived_at_ps
        for arrival in framework_request_arrivals(bookkeeper.snapshot())
    }

    placement = ExpertPlacementSnapshot(
        placement_epoch=0,
        expert_owners=tuple(
            (layer, expert, expert % ep_world)
            for layer in range(num_layers)
            for expert in range(num_experts)
        ),
    )
    supply = RoutedMoeSupply(
        engine_rank=engine_rank,
        routed_experts=routed,
        placements=(placement,),
        step_placement_epochs=tuple((step, 0) for step in range(4096)),
    )
    dims = _dims(geometry, ep_world)
    workdir = cell_dir / "htsim"
    host_model = HostInitiationModel.ideal()
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile=str(geometry["network_profile"]),
            tp_ranks=(engine_rank,),
            dims=dims,
            workdir=workdir,
            ep_ranks=ep_ranks,
            linkspeed_bps=bandwidth_bps,
            provider=RooflineProvider(float(geometry["roofline_efficiency"])),
            gpu=GPU_ENVELOPES[str(geometry["gpu_envelope"])],
            host_model=host_model,
            routed_moe_supply=supply,
        )
    )

    served: dict[str, list[int]] = {req_id: [] for req_id in request_ids}
    token_times: dict[str, list[int]] = {req_id: [] for req_id in request_ids}
    finishes: dict[str, dict[str, Any]] = {}
    steps_jsonl_path = cell_dir / "steps.jsonl"
    model_path = _model_snapshot_path(args.cache_dir, expectations)

    identity_ok = True
    llm: Any | None = None
    started = time.time()
    reset_configuration()
    configure(
        step_sink=sink,
        host_model=host_model,
        config=SimExecutorConfig(
            mode="virtual",
            token_id=512,
            step_records_path=str(steps_jsonl_path),
            replay_run_path=str(replay_path),
        ),
    )
    try:
        with offline_environment():
            llm = LLM(
                model=str(model_path),
                worker_cls="simllm.adapters.vllm.SimWorker",
                enforce_eager=True,
                max_model_len=int(sched_defaults["max_model_len"]),
                max_num_seqs=int(sched_defaults["max_num_seqs"]),
                num_gpu_blocks_override=int(sched_defaults["num_gpu_blocks_override"]),
                disable_log_stats=True,
                enable_chunked_prefill=bool(sched_defaults["enable_chunked_prefill"]),
                enable_prefix_caching=bool(sched_defaults["enable_prefix_caching"]),
                async_scheduling=bool(sched_defaults["async_scheduling"]),
            )
            worker = latest_worker()
            if worker is None or worker.replay is None:
                raise AssertionError("replay SimWorker was not constructed")

            def submit(arrival: Any) -> None:
                nonlocal identity_ok
                request = requests[arrival.request_id]
                assigned = llm.llm_engine.add_request(
                    arrival.request_id,
                    {"prompt_token_ids": list(request.input_token_ids)},
                    SamplingParams(
                        temperature=0.0,
                        max_tokens=len(request.output_token_ids),
                        min_tokens=0,
                        stop=list(request.stop_strings),
                        detokenize=True,
                    ),
                    arrival_time=arrival.arrived_at_ps / PS_PER_SECOND,
                )
                identity_ok = identity_ok and (assigned == arrival.request_id)

            gate = RequestAdmissionGate(
                worker.clock,
                bookkeeper,
                mode=AdmissionMode.ARRIVAL_GATED,
            )
            while gate.has_pending or llm.llm_engine.has_unfinished_requests():
                gate.admit_ready(submit)
                if llm.llm_engine.has_unfinished_requests():
                    before = len(worker.step_records)
                    outputs = llm.llm_engine.step()
                    if len(worker.step_records) != before + 1:
                        raise AssertionError("one engine step did not emit one record")
                    _observe_outputs(
                        outputs,
                        worker.clock.now_ps,
                        served,
                        token_times,
                        finishes,
                    )
                elif gate.has_pending:
                    gate.advance_to_next_arrival()
            records = tuple(worker.step_records)
            results = tuple(worker.step_results)
            replay_snapshot = worker.replay.snapshot()
            admitted = gate.admitted_request_ids
    finally:
        if llm is not None:
            llm.llm_engine.engine_core.shutdown()
        reset_configuration()
    wall_seconds = time.time() - started

    if len(records) != len(results):
        raise AssertionError("step record and result counts differ")
    locality_by_step = {out.step_index: out for out in sink.locality_outcomes}
    network_by_step = {out.step_index: out for out in sink.outcomes}

    reducer = HtsimRequestMetricReducer(arrivals)
    reducer_second = HtsimRequestMetricReducer(arrivals)
    routing: dict[str, Any] = {
        "request_pair_rows": 0,
        "request_pair_mismatches": [],
        "goal_rows": 0,
        "goal_mismatches": [],
        "ownership_violations": [],
    }
    conservation = {
        "reduced_metrics": 0,
        "interval_conservation_failures": 0,
        "inactive_component_violations": 0,
        "makespan_conservation_failures": 0,
    }
    step_rows: list[dict[str, Any]] = []
    htsim_invocations = 0
    total_routed_bytes = 0

    for record, result in zip(records, results, strict=True):
        locality = locality_by_step.get(record.step_index)
        network = network_by_step.get(record.step_index)
        if result.completed_at_ps != record.virtual_time_ps + result.step_latency_ps:
            conservation["makespan_conservation_failures"] += 1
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
        metrics_second = reducer_second.consume(record, result, locality)
        if metrics != metrics_second:
            raise AssertionError("second reducer disagreed on emitted RequestMetrics")
        conservation["reduced_metrics"] += len(metrics)
        for metric in metrics:
            if metric.attribution.total_ps != metric.latency_ps:
                conservation["interval_conservation_failures"] += 1
            if (
                metric.attribution.kv_ps
                or metric.attribution.dma_ps
                or metric.attribution.nic_ps
                or metric.attribution.control_ps
            ):
                conservation["inactive_component_violations"] += 1

        row: dict[str, Any] = {
            "step_index": record.step_index,
            "virtual_time_ps": record.virtual_time_ps,
            "step_latency_ps": result.step_latency_ps,
            "completed_at_ps": result.completed_at_ps,
            "total_new_tokens": record.total_new_tokens,
            "num_sampled": record.num_sampled,
            "scheduled": [
                {
                    "request_id": s.request_id,
                    "phase": s.phase.value,
                    "num_new_tokens": s.num_new_tokens,
                    "context_length": s.context_length,
                }
                for s in record.scheduled
            ],
            "attribution": _attribution_to_dict(step_attr),
            "simulated": locality is not None,
        }
        if locality is not None and network is not None:
            row.update(
                {
                    "compute_service_ps": locality.compute_service_ps,
                    "total_directed_bytes": locality.total_directed_bytes,
                    "fabric_phase_service_ps": list(locality.fabric_phase_service_ps),
                    "composed_phase_service_ps": list(locality.composed_phase_service_ps),
                    "routing_mode": network.routing_mode,
                    "placement_epoch": network.placement_epoch,
                    "quiescent": network.quiescent,
                    "backend_runs": locality.backend_runs,
                }
            )
            htsim_invocations += locality.backend_runs
            total_routed_bytes += locality.total_directed_bytes
            _check_step_routing(
                record,
                locality,
                raw,
                dims=dims,
                ep_ranks=ep_ranks,
                supply=supply,
                workdir=workdir,
                routing=routing,
                geometry=geometry,
            )
        step_rows.append(row)

    totals_first = reducer.totals()
    totals_second = reducer_second.totals()
    intervals_first = reducer.decode_intervals()
    intervals_second = reducer_second.decode_intervals()
    determinism_ok = (totals_first == totals_second) and (
        intervals_first == intervals_second
    )

    stream_check = _verify_interval_steps_against_stream(
        steps_jsonl_path,
        {res.step_index: res.completed_at_ps for res in results},
        intervals_first,
    )

    totals_by_id = {row.request_id: row for row in totals_first}
    request_rows = []
    for index, request_id in enumerate(request_ids):
        oracle = requests[request_id]
        total = totals_by_id[request_id]
        finish = finishes.get(request_id, {})
        tpot = total.tpot_ps
        request_rows.append(
            {
                "request_id": request_id,
                "arrival_ps": index * arrival_spacing_ps,
                "prompt_tokens": len(oracle.input_token_ids),
                "oracle_output_tokens": len(oracle.output_token_ids),
                "oracle_stop_reason": oracle.stop_reason.value,
                "served_matches_oracle": served[request_id]
                == list(oracle.output_token_ids),
                "served_tokens": len(served[request_id]),
                "finish_reason": finish.get("finish_reason"),
                "stop_reason": finish.get("stop_reason"),
                "token_count": total.token_count,
                "first_token_at_ps": total.first_token_at_ps,
                "last_token_at_ps": total.last_token_at_ps,
                "ttft_ps": total.ttft_ps,
                "tpot_numerator": None if tpot is None else tpot.numerator,
                "tpot_denominator": None if tpot is None else tpot.denominator,
                "ttft_attribution": _attribution_to_dict(total.ttft_attribution),
                "decode_attribution": _attribution_to_dict(total.decode_attribution),
                "ttft_media": _media_to_dict(total.ttft_media),
                "decode_media": _media_to_dict(total.decode_media),
                "decode_intervals": [
                    _interval_to_dict(iv) for iv in intervals_first[request_id]
                ],
            }
        )

    payload = {
        "cell_id": cell_id,
        "family": cell_spec["family"],
        "arrival_spacing_ps": arrival_spacing_ps,
        "ep_world": ep_world,
        "bandwidth_bps": bandwidth_bps,
        "wall_seconds": round(wall_seconds, 2),
        "scheduler_steps": len(records),
        "simulated_steps": len(sink.locality_outcomes),
        "htsim_invocations": htsim_invocations,
        "total_routed_bytes": total_routed_bytes,
        "determinism_replay_equal": determinism_ok,
        "stream_composition_check": stream_check,
        "identity": {
            "add_request_returned_oracle_id": identity_ok,
            "admitted": list(admitted),
            "replay_completed": sorted(replay_snapshot.completed_request_ids),
        },
        "requests": request_rows,
        "steps": step_rows,
        "routing": routing,
        "conservation": conservation,
    }
    (cell_dir / "cell.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _stop_reason_agrees(row: dict[str, Any]) -> bool:
    oracle = row["oracle_stop_reason"]
    finish = row["finish_reason"]
    stop = row["stop_reason"]
    if oracle == "length-cap":
        return finish == "length"
    if oracle == "eos":
        return finish == "stop" and stop is None
    if oracle == "stop-string":
        return finish == "stop" and stop is not None
    raise AssertionError(f"unknown oracle stop reason {oracle!r}")


def _exact_step_key(step: dict[str, Any]) -> tuple[tuple[str, str, int, int], ...]:
    return tuple(
        (
            s["request_id"],
            s["phase"],
            int(s["num_new_tokens"]),
            int(s["context_length"]),
        )
        for s in step["scheduled"]
    )


def _steps_by_exact_key(cell: dict[str, Any]) -> dict[Any, dict[str, Any]]:
    mapping: dict[Any, dict[str, Any]] = {}
    for step in cell["steps"]:
        if not step.get("simulated"):
            continue
        key = _exact_step_key(step)
        if key in mapping:
            raise AssertionError("duplicate simulated exact step composition")
        mapping[key] = step
    return mapping


def _evaluate_refusal_controls(cells: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    from simllm.backends import (
        MediumAttribution,
        RequestLatencyTotals,
        compare_request_tpot_composition,
    )
    from simllm.core import LatencyAttribution

    sample_row = cells["a_staggered_200g"]["requests"][0]
    sample_totals = _totals_from_row(sample_row)
    sample_ivs = tuple(_interval_from_dict(iv) for iv in sample_row["decode_intervals"])

    controls: dict[str, dict[str, Any]] = {}

    #: R1: mismatched request_id.
    try:
        compare_request_tpot_composition(
            sample_totals,
            replace(sample_totals, request_id="r99"),
            sample_ivs,
            sample_ivs,
        )
    except ValueError as exc:
        controls["R1_mismatched_request_id_refused"] = {
            "passed": "cannot compare different requests" in str(exc),
            "error": str(exc),
        }
    else:
        controls["R1_mismatched_request_id_refused"] = {"passed": False, "error": None}

    #: R2: mismatched token_count.
    other_row = cells["a_staggered_200g"]["requests"][1]
    other_totals = replace(
        _totals_from_row(other_row),
        request_id=sample_totals.request_id,
    )
    other_ivs = tuple(
        replace(_interval_from_dict(iv), request_id=sample_totals.request_id)
        for iv in other_row["decode_intervals"]
    )
    try:
        compare_request_tpot_composition(
            sample_totals,
            other_totals,
            sample_ivs,
            other_ivs,
        )
    except ValueError as exc:
        controls["R2_mismatched_token_count_refused"] = {
            "passed": "token_count differs" in str(exc),
            "error": str(exc),
        }
    else:
        controls["R2_mismatched_token_count_refused"] = {"passed": False, "error": None}

    #: R3: single-token request without TPOT.
    single_totals = RequestLatencyTotals(
        request_id="r_single",
        arrived_at_ps=0,
        first_token_at_ps=1_000,
        last_token_at_ps=1_000,
        token_count=1,
        ttft_ps=1_000,
        tpot_ps=None,
        ttft_attribution=LatencyAttribution(kernel_ps=400, collective_ps=600),
        decode_attribution=LatencyAttribution(),
        ttft_media=MediumAttribution(kernel_ps=400, fabric_ps=600),
        decode_media=MediumAttribution(),
    )
    try:
        compare_request_tpot_composition(single_totals, single_totals, (), ())
    except ValueError as exc:
        controls["R3_single_token_request_without_tpot_refused"] = {
            "passed": "no inter-token TPOT" in str(exc),
            "error": str(exc),
        }
    else:
        controls["R3_single_token_request_without_tpot_refused"] = {
            "passed": False,
            "error": None,
        }

    #: R4: corrupted interval span.
    last_iv = sample_ivs[-1]
    shrunk_attr = LatencyAttribution(
        queue_ps=last_iv.attribution.queue_ps,
        kv_ps=last_iv.attribution.kv_ps,
        kernel_ps=last_iv.attribution.kernel_ps - 1,
        dma_ps=last_iv.attribution.dma_ps,
        collective_ps=last_iv.attribution.collective_ps,
        nic_ps=last_iv.attribution.nic_ps,
        control_ps=last_iv.attribution.control_ps,
    )
    shrunk_media = replace(last_iv.media, kernel_ps=last_iv.media.kernel_ps - 1)
    corrupted_last = replace(
        last_iv,
        completed_at_ps=last_iv.completed_at_ps - 1,
        latency_ps=last_iv.latency_ps - 1,
        attribution=shrunk_attr,
        media=shrunk_media,
    )
    corrupted_ivs = sample_ivs[:-1] + (corrupted_last,)
    try:
        compare_request_tpot_composition(
            sample_totals,
            sample_totals,
            corrupted_ivs,
            sample_ivs,
        )
    except ValueError as exc:
        controls["R4_corrupted_interval_span_refused"] = {
            "passed": "expected" in str(exc),
            "error": str(exc),
        }
    else:
        controls["R4_corrupted_interval_span_refused"] = {"passed": False, "error": None}

    return controls


def _score(args: argparse.Namespace, expectations: dict[str, Any]) -> dict[str, Any]:
    from simllm.backends import RequestLatencyTotals, compare_request_tpot_composition
    from simllm.core import LatencyAttribution

    cells: dict[str, dict[str, Any]] = {}
    for spec in expectations["cells"]:
        cell_path = args.run_dir / "cells" / spec["cell_id"] / "cell.json"
        cells[spec["cell_id"]] = json.loads(cell_path.read_text(encoding="utf-8"))
    capture_summary = json.loads(
        (args.run_dir / "capture" / "capture_summary.json").read_text(encoding="utf-8")
    )

    families: dict[str, dict[int, dict[str, Any]]] = {}
    for cell in cells.values():
        families.setdefault(cell["family"], {})[int(cell["bandwidth_bps"])] = cell

    halving_pairs = expectations["halving_pairs"]
    paired_records: list[dict[str, Any]] = []
    comparisons_by_key: dict[tuple[str, str, str], Any] = {}

    for family_name in ("staggered_a", "simultaneous_a", "staggered_six"):
        by_bw = families[family_name]
        for pair in halving_pairs:
            pair_id = pair["pair_id"]
            ref_cell = by_bw[int(pair["reference_bps"])]
            cand_cell = by_bw[int(pair["candidate_bps"])]
            ref_reqs = {r["request_id"]: r for r in ref_cell["requests"]}
            cand_reqs = {r["request_id"]: r for r in cand_cell["requests"]}
            for req_id, ref_row in ref_reqs.items():
                cand_row = cand_reqs[req_id]
                ref_tot = _totals_from_row(ref_row)
                cand_tot = _totals_from_row(cand_row)
                ref_ivs = tuple(
                    _interval_from_dict(iv) for iv in ref_row["decode_intervals"]
                )
                cand_ivs = tuple(
                    _interval_from_dict(iv) for iv in cand_row["decode_intervals"]
                )
                comp = compare_request_tpot_composition(
                    ref_tot, cand_tot, ref_ivs, cand_ivs
                )
                comparisons_by_key[(family_name, pair_id, req_id)] = comp
                paired_records.append(
                    {
                        "family": family_name,
                        "pair_id": pair_id,
                        "reference_cell": ref_cell["cell_id"],
                        "candidate_cell": cand_cell["cell_id"],
                        "request_id": req_id,
                        "token_count": comp.token_count,
                        "interval_count": comp.interval_count,
                        "stable_interval_count": comp.stable_interval_count,
                        "changed_interval_count": comp.changed_interval_count,
                        "reference_tpot_ps": [
                            comp.reference_tpot_ps.numerator,
                            comp.reference_tpot_ps.denominator,
                        ],
                        "candidate_tpot_ps": [
                            comp.candidate_tpot_ps.numerator,
                            comp.candidate_tpot_ps.denominator,
                        ],
                        "reference_tpot_float_ps": float(comp.reference_tpot_ps),
                        "candidate_tpot_float_ps": float(comp.candidate_tpot_ps),
                        "unsplit_tpot_ratio_float": (
                            None
                            if comp.unsplit_tpot_ratio is None
                            else float(comp.unsplit_tpot_ratio)
                        ),
                        "stable_tpot_ratio_float": (
                            None
                            if comp.stable_tpot_ratio is None
                            else float(comp.stable_tpot_ratio)
                        ),
                        "serialization_tpot_delta_ps": [
                            comp.serialization_tpot_delta_ps.numerator,
                            comp.serialization_tpot_delta_ps.denominator,
                        ],
                        "coscheduling_tpot_delta_ps": [
                            comp.coscheduling_tpot_delta_ps.numerator,
                            comp.coscheduling_tpot_delta_ps.denominator,
                        ],
                        "serialization_tpot_delta_float_ps": float(
                            comp.serialization_tpot_delta_ps
                        ),
                        "coscheduling_tpot_delta_float_ps": float(
                            comp.coscheduling_tpot_delta_ps
                        ),
                        "reference_ttft_ps": ref_tot.ttft_ps,
                        "candidate_ttft_ps": cand_tot.ttft_ps,
                        "ttft_ratio_float": cand_tot.ttft_ps / ref_tot.ttft_ps,
                        "arrival_ps": ref_tot.arrived_at_ps,
                    }
                )

    all_request_rows = [
        (cell_id, row)
        for cell_id, cell in cells.items()
        for row in cell["requests"]
    ]
    phys = expectations["physical_bounds_ps"]
    fast_a = cells["a_staggered_400g"]
    fast_a_prefill = [
        step
        for step in fast_a["steps"]
        if step.get("simulated")
        and any(s["phase"] == "prefill" for s in step["scheduled"])
    ]
    fast_a_decode = [
        step
        for step in fast_a["steps"]
        if step.get("simulated")
        and step["scheduled"]
        and all(s["phase"] == "decode" for s in step["scheduled"])
    ]

    floors = expectations["regime_floors"]
    r01_stag_200_100 = comparisons_by_key[("staggered_a", "200g_to_100g", "r01")]
    stag_a_200_100_changed = sum(
        comparisons_by_key[("staggered_a", "200g_to_100g", req_id)].changed_interval_count
        for req_id in ("r00", "r01", "r02")
    )
    stag_six_changed = sum(
        comp.changed_interval_count
        for (fam, _pair, _req), comp in comparisons_by_key.items()
        if fam == "staggered_six"
    )
    stag_six_stable = sum(
        comp.stable_interval_count
        for (fam, _pair, _req), comp in comparisons_by_key.items()
        if fam == "staggered_six"
    )

    totals_field_names = [f.name for f in fields(RequestLatencyTotals)]
    expected_totals_fields = [
        "request_id",
        "arrived_at_ps",
        "first_token_at_ps",
        "last_token_at_ps",
        "token_count",
        "ttft_ps",
        "tpot_ps",
        "ttft_attribution",
        "decode_attribution",
        "ttft_media",
        "decode_media",
    ]

    fatal_guards: dict[str, dict[str, Any]] = {
        "G1_pinned_environment_and_capture": {
            "held": (
                len(capture_summary["requests"]) == 6
                and all(
                    r["prompt_tokens"] > 0 and r["output_tokens"] >= 2
                    for r in capture_summary["requests"]
                )
                and len(cells) == 9
                and all(
                    step.get("quiescent") is True
                    and step.get("routing_mode") == "captured"
                    for cell in cells.values()
                    for step in cell["steps"]
                    if step.get("simulated")
                )
            ),
            "captured_requests": len(capture_summary["requests"]),
            "simulated_steps": sum(c["simulated_steps"] for c in cells.values()),
        },
        "G2_makespan_and_inactive_components": {
            "held": all(
                c["conservation"]["makespan_conservation_failures"] == 0
                and c["conservation"]["inactive_component_violations"] == 0
                for c in cells.values()
            ),
            "reduced_metrics": sum(
                c["conservation"]["reduced_metrics"] for c in cells.values()
            ),
        },
        "G3_physical_step_service_bounds": {
            "held": (
                bool(fast_a_prefill)
                and bool(fast_a_decode)
                and all(
                    phys["decode_compute_floor_ps"]
                    <= s["compute_service_ps"]
                    <= phys["decode_compute_ceiling_ps"]
                    for s in fast_a_decode
                )
                and all(
                    phys["prefill_makespan_floor_ps"]
                    <= s["step_latency_ps"]
                    <= phys["prefill_makespan_ceiling_ps"]
                    for s in fast_a_prefill
                )
                and all(
                    phys["decode_makespan_floor_ps"]
                    <= s["step_latency_ps"]
                    <= phys["decode_makespan_ceiling_ps"]
                    for s in fast_a_decode
                )
            ),
            "prefill_steps": len(fast_a_prefill),
            "decode_steps": len(fast_a_decode),
        },
        "G4_staggered_case_a_schedule_divergence_realized": {
            "held": (
                stag_a_200_100_changed
                >= int(floors["staggered_a_200g_to_100g_min_changed_intervals"])
                and r01_stag_200_100.unsplit_tpot_ratio is not None
                and r01_stag_200_100.unsplit_tpot_ratio
                > Fraction(
                    int(floors["staggered_a_r01_200g_to_100g_unsplit_ratio_floor_exclusive"])
                )
            ),
            "changed_intervals_200g_to_100g": stag_a_200_100_changed,
            "r01_unsplit_ratio_float": float(r01_stag_200_100.unsplit_tpot_ratio),
        },
        "G5_staggered_six_multi_intrusion_realized": {
            "held": (
                stag_six_changed >= int(floors["staggered_six_min_changed_intervals"])
                and stag_six_stable >= int(floors["staggered_six_min_stable_intervals"])
            ),
            "staggered_six_changed_intervals": stag_six_changed,
            "staggered_six_stable_intervals": stag_six_stable,
        },
        "G6_request_latency_totals_schema_unchanged": {
            "held": totals_field_names == expected_totals_fields,
            "fields": totals_field_names,
        },
    }

    #: Exact-oracle relations (12).
    exact_oracle: dict[str, dict[str, Any]] = {}

    exact_oracle["E1_oracle_token_and_stop_replay"] = {
        "passed": len(all_request_rows) == 36
        and all(
            row["served_matches_oracle"] and _stop_reason_agrees(row)
            for _, row in all_request_rows
        ),
        "served_request_runs": len(all_request_rows),
    }

    pair_rows = sum(c["routing"]["request_pair_rows"] for c in cells.values())
    goal_rows = sum(c["routing"]["goal_rows"] for c in cells.values())
    routing_bad = sum(
        len(c["routing"]["request_pair_mismatches"])
        + len(c["routing"]["goal_mismatches"])
        + len(c["routing"]["ownership_violations"])
        for c in cells.values()
    )
    exact_oracle["E2_goal_artifact_routing_fidelity"] = {
        "passed": pair_rows > 0 and goal_rows > 0 and routing_bad == 0,
        "request_pair_rows": pair_rows,
        "goal_rows": goal_rows,
        "violations": routing_bad,
    }

    e3_ok = True
    e4_ok = True
    e5_ok = True
    total_intervals_checked = 0
    for _cell_id, row in all_request_rows:
        tot = _totals_from_row(row)
        ivs = tuple(_interval_from_dict(iv) for iv in row["decode_intervals"])
        total_intervals_checked += len(ivs)
        if not (
            tot.ttft_ps > 0
            and tot.ttft_ps == tot.first_token_at_ps - tot.arrived_at_ps
            and tot.ttft_attribution.total_ps == tot.ttft_ps
            and tot.ttft_media.total_ps == tot.ttft_ps
            and tot.tpot_ps is not None
            and tot.tpot_ps * (tot.token_count - 1)
            == tot.decode_attribution.total_ps
            == tot.decode_media.total_ps
            == tot.last_token_at_ps - tot.first_token_at_ps
        ):
            e3_ok = False
        if len(ivs) != tot.token_count - 1:
            e4_ok = False
        else:
            if (
                ivs[0].started_at_ps != tot.first_token_at_ps
                or ivs[-1].completed_at_ps != tot.last_token_at_ps
            ):
                e4_ok = False
            for idx, iv in enumerate(ivs):
                if (
                    iv.latency_ps != iv.completed_at_ps - iv.started_at_ps
                    or iv.attribution.total_ps != iv.latency_ps
                    or iv.media.total_ps != iv.latency_ps
                ):
                    e4_ok = False
                if idx > 0 and iv.started_at_ps != ivs[idx - 1].completed_at_ps:
                    e4_ok = False
        sum_attr = LatencyAttribution()
        from simllm.backends import MediumAttribution

        sum_media = MediumAttribution()
        for iv in ivs:
            sum_attr = sum_attr + iv.attribution
            sum_media = sum_media + iv.media
        if sum_attr != tot.decode_attribution or sum_media != tot.decode_media:
            e5_ok = False

    exact_oracle["E3_existing_ttft_and_tpot_conservation"] = {
        "passed": e3_ok and len(all_request_rows) == 36,
        "requests": len(all_request_rows),
    }
    exact_oracle["E4_decode_interval_contiguous_telescoping"] = {
        "passed": e4_ok and total_intervals_checked > 0,
        "intervals": total_intervals_checked,
    }
    exact_oracle["E5_decode_interval_componentwise_rollup"] = {
        "passed": e5_ok and total_intervals_checked > 0,
        "intervals": total_intervals_checked,
    }

    stream_compared = sum(
        c["stream_composition_check"]["compared_intervals"] for c in cells.values()
    )
    stream_mismatches = sum(
        len(c["stream_composition_check"]["mismatches"]) for c in cells.values()
    )
    exact_oracle["E6_interval_step_composition_matches_step_stream"] = {
        "passed": stream_compared == total_intervals_checked and stream_mismatches == 0,
        "compared_intervals": stream_compared,
        "mismatches": stream_mismatches,
    }

    all_comps = list(comparisons_by_key.values())
    exact_oracle["E7_class_cardinality_and_span_partition"] = {
        "passed": len(all_comps) == 24
        and all(
            comp.stable_interval_count + comp.changed_interval_count
            == comp.interval_count
            == comp.token_count - 1
            and comp.stable_reference_span_ps + comp.changed_reference_span_ps
            == comp.reference_decode_span_ps
            and comp.stable_candidate_span_ps + comp.changed_candidate_span_ps
            == comp.candidate_decode_span_ps
            for comp in all_comps
        ),
        "comparisons": len(all_comps),
    }

    e8_ok = True
    for comp in all_comps:
        ref_reconst = (
            Fraction(comp.stable_interval_count, comp.interval_count)
            * comp.stable_reference_tpot_ps
            if comp.stable_interval_count
            else Fraction(0)
        ) + (
            Fraction(comp.changed_interval_count, comp.interval_count)
            * comp.changed_reference_tpot_ps
            if comp.changed_interval_count
            else Fraction(0)
        )
        cand_reconst = (
            Fraction(comp.stable_interval_count, comp.interval_count)
            * comp.stable_candidate_tpot_ps
            if comp.stable_interval_count
            else Fraction(0)
        ) + (
            Fraction(comp.changed_interval_count, comp.interval_count)
            * comp.changed_candidate_tpot_ps
            if comp.changed_interval_count
            else Fraction(0)
        )
        if ref_reconst != comp.reference_tpot_ps or cand_reconst != comp.candidate_tpot_ps:
            e8_ok = False
    exact_oracle["E8_rational_tpot_weighted_class_reconstitution"] = {
        "passed": e8_ok and len(all_comps) == 24,
        "comparisons": len(all_comps),
    }

    exact_oracle["E9_additive_serialization_plus_coscheduling_identity"] = {
        "passed": len(all_comps) == 24
        and all(
            comp.reference_tpot_ps
            + comp.serialization_tpot_delta_ps
            + comp.coscheduling_tpot_delta_ps
            == comp.candidate_tpot_ps
            and comp.reference_decode_span_ps
            + comp.serialization_span_delta_ps
            + comp.coscheduling_span_delta_ps
            == comp.candidate_decode_span_ps
            for comp in all_comps
        ),
        "comparisons": len(all_comps),
    }

    sim_comps = [
        comp
        for (fam, _pair, _req), comp in comparisons_by_key.items()
        if fam == "simultaneous_a"
    ]
    sim_cells = families["simultaneous_a"]
    sim_keys_400 = [
        _exact_step_key(s)
        for s in sim_cells[400_000_000_000]["steps"]
        if s.get("simulated")
    ]
    sim_keys_200 = [
        _exact_step_key(s)
        for s in sim_cells[200_000_000_000]["steps"]
        if s.get("simulated")
    ]
    sim_keys_100 = [
        _exact_step_key(s)
        for s in sim_cells[100_000_000_000]["steps"]
        if s.get("simulated")
    ]
    exact_oracle["E10_simultaneous_control_zero_coscheduling_term"] = {
        "passed": (
            len(sim_comps) == 6
            and all(
                comp.changed_interval_count == 0
                and comp.coscheduling_span_delta_ps == 0
                and comp.coscheduling_tpot_delta_ps == Fraction(0)
                and comp.stable_candidate_tpot_ps == comp.candidate_tpot_ps
                and all(iv.is_exact_context_matched for iv in comp.intervals)
                for comp in sim_comps
            )
            and sim_keys_400 == sim_keys_200 == sim_keys_100
        ),
        "simultaneous_comparisons": len(sim_comps),
        "matched_step_sequence_length": len(sim_keys_400),
    }

    abs_tol = int(expectations["halving_bounds"]["affinity_abs_tol_ps"])
    rel_tol = float(expectations["halving_bounds"]["affinity_rel_tol"])
    affinity_compared = 0
    affinity_failures = 0
    worst_rel_residual = 0.0
    for fam_cells in families.values():
        m400 = _steps_by_exact_key(fam_cells[400_000_000_000])
        m200 = _steps_by_exact_key(fam_cells[200_000_000_000])
        m100 = _steps_by_exact_key(fam_cells[100_000_000_000])
        shared_keys = set(m400) & set(m200) & set(m100)
        for key in shared_keys:
            s400 = m400[key]["fabric_phase_service_ps"]
            s200 = m200[key]["fabric_phase_service_ps"]
            s100 = m100[key]["fabric_phase_service_ps"]
            for f400, f200, f100 in zip(s400, s200, s100, strict=True):
                if not f400 and not f200 and not f100:
                    continue
                affinity_compared += 1
                residual = abs(f100 - 3 * f200 + 2 * f400)
                tol = max(abs_tol, rel_tol * f100)
                if f100:
                    worst_rel_residual = max(worst_rel_residual, residual / f100)
                if residual > tol:
                    affinity_failures += 1
    exact_oracle["E11_three_point_fabric_affinity_over_matched_steps"] = {
        "passed": affinity_compared > 0 and affinity_failures == 0,
        "artifacts_compared": affinity_compared,
        "failures": affinity_failures,
        "worst_relative_residual": worst_rel_residual,
    }

    exact_oracle["E12_reducer_determinism_on_replay"] = {
        "passed": all(c["determinism_replay_equal"] for c in cells.values()),
        "cells": len(cells),
    }

    #: Behavioral relations (3 families, 8 instances).
    ratio_floor = Fraction(int(expectations["halving_bounds"]["ratio_floor_exclusive"]))
    ratio_ceil = Fraction(int(expectations["halving_bounds"]["ratio_ceiling_exclusive"]))
    behavioral_instances: dict[str, dict[str, Any]] = {}

    for family_name in ("staggered_a", "simultaneous_a", "staggered_six"):
        for pair in halving_pairs:
            pair_id = pair["pair_id"]
            inst_id = f"B1_{family_name}_{pair_id}"
            comps = [
                comp
                for (fam, pid, _req), comp in comparisons_by_key.items()
                if fam == family_name and pid == pair_id
            ]
            stable_iv_ratios = [
                iv.latency_ratio
                for comp in comps
                for iv in comp.intervals
                if iv.is_composition_stable and iv.latency_ratio is not None
            ]
            stable_req_ratios = [
                comp.stable_tpot_ratio
                for comp in comps
                if comp.stable_interval_count > 0 and comp.stable_tpot_ratio is not None
            ]
            violations = [
                float(r)
                for r in stable_iv_ratios
                if not (ratio_floor < r < ratio_ceil)
            ] + [
                float(r)
                for r in stable_req_ratios
                if not (ratio_floor < r < ratio_ceil)
            ]
            behavioral_instances[inst_id] = {
                "family": "B1_stable_class_halving_bound",
                "passed": bool(stable_iv_ratios) and not violations,
                "stable_intervals": len(stable_iv_ratios),
                "stable_interval_ratio_min": (
                    float(min(stable_iv_ratios)) if stable_iv_ratios else None
                ),
                "stable_interval_ratio_max": (
                    float(max(stable_iv_ratios)) if stable_iv_ratios else None
                ),
                "stable_request_ratio_min": (
                    float(min(stable_req_ratios)) if stable_req_ratios else None
                ),
                "stable_request_ratio_max": (
                    float(max(stable_req_ratios)) if stable_req_ratios else None
                ),
                "violations": violations,
            }

    r01_sim_200_100 = comparisons_by_key[("simultaneous_a", "200g_to_100g", "r01")]
    r01_changed_has_prefill = any(
        any(step.has_prefill for step in iv.candidate.steps)
        for iv in r01_stag_200_100.intervals
        if not iv.is_composition_stable
    )
    behavioral_instances["B2_r01_causal_coscheduling_isolation"] = {
        "family": "B2_r01_causal_coscheduling_isolation",
        "passed": (
            r01_stag_200_100.unsplit_tpot_ratio is not None
            and r01_stag_200_100.unsplit_tpot_ratio > ratio_ceil
            and r01_stag_200_100.stable_tpot_ratio is not None
            and ratio_floor < r01_stag_200_100.stable_tpot_ratio < ratio_ceil
            and r01_stag_200_100.coscheduling_tpot_delta_ps
            > r01_stag_200_100.serialization_tpot_delta_ps
            > Fraction(0)
            and r01_changed_has_prefill
            and r01_sim_200_100.coscheduling_tpot_delta_ps == Fraction(0)
            and r01_sim_200_100.unsplit_tpot_ratio is not None
            and ratio_floor < r01_sim_200_100.unsplit_tpot_ratio < ratio_ceil
        ),
        "staggered_unsplit_ratio": float(r01_stag_200_100.unsplit_tpot_ratio),
        "staggered_stable_ratio": float(r01_stag_200_100.stable_tpot_ratio),
        "staggered_serialization_delta_ps": float(
            r01_stag_200_100.serialization_tpot_delta_ps
        ),
        "staggered_coscheduling_delta_ps": float(
            r01_stag_200_100.coscheduling_tpot_delta_ps
        ),
        "changed_interval_has_prefill": r01_changed_has_prefill,
        "simultaneous_unsplit_ratio": float(r01_sim_200_100.unsplit_tpot_ratio),
        "simultaneous_coscheduling_delta_ps": float(
            r01_sim_200_100.coscheduling_tpot_delta_ps
        ),
    }

    matched_step_ratios: list[Fraction] = []
    zero_arrival_ttft_ratios: list[Fraction] = []
    for family_name in ("staggered_a", "simultaneous_a", "staggered_six"):
        fam_cells = families[family_name]
        for pair in halving_pairs:
            ref_cell = fam_cells[int(pair["reference_bps"])]
            cand_cell = fam_cells[int(pair["candidate_bps"])]
            ref_steps = _steps_by_exact_key(ref_cell)
            cand_steps = _steps_by_exact_key(cand_cell)
            for key in set(ref_steps) & set(cand_steps):
                matched_step_ratios.append(
                    Fraction(
                        int(cand_steps[key]["step_latency_ps"]),
                        int(ref_steps[key]["step_latency_ps"]),
                    )
                )
            ref_reqs = {r["request_id"]: r for r in ref_cell["requests"]}
            cand_reqs = {r["request_id"]: r for r in cand_cell["requests"]}
            for req_id, ref_row in ref_reqs.items():
                if int(ref_row["arrival_ps"]) == 0:
                    zero_arrival_ttft_ratios.append(
                        Fraction(
                            int(cand_reqs[req_id]["ttft_ps"]),
                            int(ref_row["ttft_ps"]),
                        )
                    )
    b3_violations = [
        float(r)
        for r in (matched_step_ratios + zero_arrival_ttft_ratios)
        if not (ratio_floor < r < ratio_ceil)
    ]
    behavioral_instances["B3_matched_step_and_zero_queue_ttft_halving_bound"] = {
        "family": "B3_matched_step_and_zero_queue_ttft_halving_bound",
        "passed": (
            bool(matched_step_ratios)
            and bool(zero_arrival_ttft_ratios)
            and not b3_violations
        ),
        "matched_step_comparisons": len(matched_step_ratios),
        "matched_step_ratio_min": float(min(matched_step_ratios)),
        "matched_step_ratio_max": float(max(matched_step_ratios)),
        "zero_arrival_ttft_comparisons": len(zero_arrival_ttft_ratios),
        "zero_arrival_ttft_ratio_min": float(min(zero_arrival_ttft_ratios)),
        "zero_arrival_ttft_ratio_max": float(max(zero_arrival_ttft_ratios)),
        "violations": b3_violations,
    }

    refusal_controls = _evaluate_refusal_controls(cells)

    denoms = expectations["denominators"]
    if len(fatal_guards) != denoms["fatal_guards"]:
        raise AssertionError("fatal guard count drifted")
    if len(exact_oracle) != denoms["exact_oracle_rows"]:
        raise AssertionError("exact-oracle row count drifted")
    if len(behavioral_instances) != denoms["behavioral_instances"]:
        raise AssertionError("behavioral instance count drifted")
    if len(refusal_controls) != denoms["refusal_controls"]:
        raise AssertionError("refusal control count drifted")

    violated_guards = [name for name, g in fatal_guards.items() if not g["held"]]
    exact_passed = sum(1 for row in exact_oracle.values() if row["passed"])
    behavioral_passed = sum(
        1 for row in behavioral_instances.values() if row["passed"]
    )
    refusal_passed = sum(1 for row in refusal_controls.values() if row["passed"])

    if violated_guards:
        verdict = "VOID"
    elif (
        exact_passed == len(exact_oracle)
        and behavioral_passed == len(behavioral_instances)
        and refusal_passed == len(refusal_controls)
    ):
        verdict = "PASS"
    else:
        verdict = "FAIL"

    return {
        "schema": "simllm-interval-composition-split-results-v1",
        "task_id": "PLAY-15",
        "verdict": verdict,
        "void": bool(violated_guards),
        "freeze_commit": FREEZE_COMMIT,
        "expectations_sha256": EXPECTED_EXPECTATIONS_SHA256,
        "environment": {
            "python_version": sys.version.split()[0],
            "vllm_version": importlib.metadata.version("vllm"),
            "transformers_version": importlib.metadata.version("transformers"),
        },
        "capture": capture_summary,
        "evidence_classes": {
            "fatal_guards": {
                "held": len(fatal_guards) - len(violated_guards),
                "total": len(fatal_guards),
                "violated": violated_guards,
                "rows": fatal_guards,
            },
            "exact_oracle": {
                "passed": exact_passed,
                "total": len(exact_oracle),
                "rows": exact_oracle,
            },
            "behavioral": {
                "passed": behavioral_passed,
                "total": len(behavioral_instances),
                "families": denoms["behavioral_families"],
                "rows": behavioral_instances,
            },
            "refusal_controls": {
                "passed": refusal_passed,
                "total": len(refusal_controls),
                "rows": refusal_controls,
            },
        },
        "cells_summary": {
            cell_id: {
                "family": cell["family"],
                "arrival_spacing_ps": cell["arrival_spacing_ps"],
                "bandwidth_bps": cell["bandwidth_bps"],
                "scheduler_steps": cell["scheduler_steps"],
                "simulated_steps": cell["simulated_steps"],
                "htsim_invocations": cell["htsim_invocations"],
                "total_routed_bytes": cell["total_routed_bytes"],
                "wall_seconds": cell["wall_seconds"],
            }
            for cell_id, cell in cells.items()
        },
        "paired_comparisons": paired_records,
    }


def _child_cmd(args: argparse.Namespace, mode: str) -> list[str]:
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        "--cache-dir",
        str(args.cache_dir),
        "--htsim-rnic",
        str(args.htsim_rnic),
        "--run-dir",
        str(args.run_dir),
        "--internal",
        mode,
    ]


def _run_child(args: argparse.Namespace, mode: str) -> None:
    env = os.environ.copy()
    env["SIMLLM_HTSIM_RNIC"] = str(args.htsim_rnic)
    completed = subprocess.run(_child_cmd(args, mode), check=False, env=env)
    if completed.returncode != 0:
        raise RuntimeError(f"child stage {mode!r} failed with exit code {completed.returncode}")


def run_study(args: argparse.Namespace, expectations: dict[str, Any]) -> dict[str, Any]:
    args.run_dir.mkdir(parents=True, exist_ok=False)
    os.environ["SIMLLM_HTSIM_RNIC"] = str(args.htsim_rnic)
    _run_child(args, "capture")

    cell_ids = [c["cell_id"] for c in expectations["cells"]]
    workers = max(1, int(args.max_parallel_cells))
    if workers == 1:
        for cell_id in cell_ids:
            _run_child(args, f"cell:{cell_id}")
    else:
        errors: list[str] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_run_child, args, f"cell:{cell_id}"): cell_id
                for cell_id in cell_ids
            }
            for future in as_completed(futures):
                cell_id = futures[future]
                try:
                    future.result()
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{cell_id}: {exc}")
        if errors:
            raise SystemExit("parallel cell execution failed: " + "; ".join(errors))

    results = _score(args, expectations)
    (args.run_dir / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=(
            Path(os.environ["HF_HOME"])
            if os.environ.get("HF_HOME")
            else None
        ),
        required=not bool(os.environ.get("HF_HOME")),
    )
    parser.add_argument(
        "--htsim-rnic",
        type=Path,
        default=(
            Path(os.environ["SIMLLM_HTSIM_RNIC"])
            if os.environ.get("SIMLLM_HTSIM_RNIC")
            else None
        ),
        required=not bool(os.environ.get("SIMLLM_HTSIM_RNIC")),
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--max-parallel-cells", type=int, default=3)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--internal", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    expectations = check_only(args)
    if args.check_only:
        print(
            f"check-only ok: freeze_commit={FREEZE_COMMIT} "
            f"cells={len(expectations['cells'])}"
        )
        return
    if args.internal == "capture":
        _capture(args, expectations)
        return
    if args.internal and args.internal.startswith("cell:"):
        _run_cell(args, expectations, args.internal.removeprefix("cell:"))
        return
    if args.internal == "score":
        results = _score(args, expectations)
        (args.run_dir / "results.json").write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(results["evidence_classes"], indent=2, sort_keys=True))
        return
    results = run_study(args, expectations)
    print(
        json.dumps(
            {
                "verdict": results["verdict"],
                "fatal_guards": [
                    results["evidence_classes"]["fatal_guards"]["held"],
                    results["evidence_classes"]["fatal_guards"]["total"],
                ],
                "exact_oracle": [
                    results["evidence_classes"]["exact_oracle"]["passed"],
                    results["evidence_classes"]["exact_oracle"]["total"],
                ],
                "behavioral": [
                    results["evidence_classes"]["behavioral"]["passed"],
                    results["evidence_classes"]["behavioral"]["total"],
                ],
                "refusal_controls": [
                    results["evidence_classes"]["refusal_controls"]["passed"],
                    results["evidence_classes"]["refusal_controls"]["total"],
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
