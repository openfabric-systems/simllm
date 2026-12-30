"""Run the frozen SGL-22 live SGLang sampled-row rule confirmation study."""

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

FREEZE_COMMIT = "65d9f3eddc6b30b388806a49ac034bbd73f06e19"
EXPECTATIONS_SHA256 = "637dd1e50a5e6430632274f3d1aff7a0392962894e4c46d69f9b4d390d993f21"
RESULT_SCHEMA = "simllm-sglang-live-sampled-rows-result-v1"
TORCH_NUM_THREADS = 4
MAX_PUMP_STEPS = 512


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


def _frac(obj: dict[str, int]) -> Fraction:
    return Fraction(int(obj["numerator"]), int(obj["denominator"]))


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


def _dims_from_frozen(geom: dict[str, Any]) -> Any:
    from simllm.compute import ModelDims

    return ModelDims(
        num_layers=int(geom["num_layers"]),
        hidden_size=int(geom["hidden_size"]),
        intermediate_size=int(geom["intermediate_size"]),
        num_heads=int(geom["num_heads"]),
        num_kv_heads=int(geom["num_kv_heads"]),
        head_size=int(geom["head_size"]),
        vocab_size=int(geom["vocab_size"]),
        dtype_bytes=int(geom["dtype_bytes"]),
        num_experts=int(geom["num_experts"]),
        top_k=int(geom["top_k"]),
        moe_intermediate_size=int(geom["moe_intermediate_size"]),
        local_num_experts=int(geom["local_num_experts"]),
    )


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


def _independent_stdlib_metrics(
    step_rows: list[dict[str, Any]],
    arrivals_ps: dict[str, int],
    max_tokens_by_id: dict[str, int],
) -> dict[str, dict[str, Any]]:
    request_ids = list(arrivals_ps)
    active: set[str] = set()
    first_token_ps: dict[str, int] = {}
    last_token_ps: dict[str, int] = {}
    token_counts: dict[str, int] = dict.fromkeys(request_ids, 0)
    prev_end_ps: dict[str, int] = {}
    keys = (
        "queue_ps",
        "kv_ps",
        "kernel_ps",
        "dma_ps",
        "collective_ps",
        "nic_ps",
        "control_ps",
    )
    pending_attr: dict[str, dict[str, int]] = {
        rid: dict.fromkeys(keys, 0) for rid in request_ids
    }
    ttft_attr: dict[str, dict[str, int]] = {}
    decode_attr: dict[str, dict[str, int]] = {
        rid: dict.fromkeys(keys, 0) for rid in request_ids
    }

    for step in step_rows:
        step_start = int(step["virtual_time_ps"])
        step_end = int(step["completed_at_ps"])
        step_attr = step["attribution"]
        scheduled_ids = [row["request_id"] for row in step["scheduled"]]
        sampled_ids = set(step["effective_sampled_request_ids"])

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
                for key in keys[1:]:
                    pending_attr[rid][key] += int(step_attr[key])
                prev_end_ps[rid] = step_end
                if rid in sampled_ids:
                    token_counts[rid] += 1
                    snap = dict(pending_attr[rid])
                    for key in keys:
                        pending_attr[rid][key] = 0
                    if token_counts[rid] == 1:
                        first_token_ps[rid] = step_end
                        ttft_attr[rid] = snap
                    else:
                        for key, val in snap.items():
                            decode_attr[rid][key] += val
                    last_token_ps[rid] = step_end

        for rid in list(active):
            if token_counts[rid] >= max_tokens_by_id[rid]:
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
    if frozen.get("schema") != "simllm-sglang-live-sampled-rows-expectations-v1":
        raise SystemExit("expectations schema drifted")
    if frozen.get("status") != "EXPECTATIONS_ONLY":
        raise SystemExit("expectations status drifted")
    _require_ancestor(FREEZE_COMMIT)
    if require_clean:
        _require_clean_worktree()

    for path in (args.run_dir, args.model_path, args.sglang_python, args.sglang_source):
        if not path.is_absolute():
            raise SystemExit(f"runtime path must be absolute: {path}")
    if args.run_dir.exists():
        raise SystemExit(f"run directory already exists: {args.run_dir}")
    if args.run_dir.resolve().is_relative_to(REPOSITORY_ROOT):
        raise SystemExit("run directory must be outside the repository")
    if not args.sglang_python.is_file() or not os.access(args.sglang_python, os.X_OK):
        raise SystemExit(f"SGLang Python is not executable: {args.sglang_python}")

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

    provenance = {
        "expectations_sha256": EXPECTATIONS_SHA256,
        "freeze_commit": FREEZE_COMMIT,
        "head_commit": _git_head(REPOSITORY_ROOT),
        "model_config_sha256": _sha256(model_config),
        "sglang_commit": observed_sglang_commit,
        "sglang_python_version": probe["python_version"],
        "sglang_version": probe["sglang_version"],
    }
    return frozen, provenance


def _harvest_scheduler_reqs(scheduler: Any, known_reqs: dict[str, Any]) -> None:
    for req in getattr(scheduler, "waiting_queue", ()) or ():
        known_reqs[str(req.rid)] = req
    running = getattr(scheduler, "running_batch", None)
    for req in getattr(running, "reqs", ()) or ():
        known_reqs[str(req.rid)] = req
    chunked = getattr(scheduler, "chunked_req", None)
    if chunked is not None:
        known_reqs[str(chunked.rid)] = chunked


def _run_child_cell(args: argparse.Namespace) -> None:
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
    from simllm.backends import HtsimRequestMetricReducer, attribute_step
    from simllm.compute import HostInitiationModel
    from simllm.core import (
        BookkeepingScope,
        CreatedObjectKind,
        CreatedObjectRecord,
        CreatedObjectRef,
        ObjectOwner,
        OperationCorrelation,
        RequestBookkeeper,
        framework_request_arrivals,
        sampled_request_ids,
    )
    from simllm.workload import AdmissionMode, RequestAdmissionGate

    frozen = _load_json(EXPECTATIONS_PATH)
    cell_specs = {row["cell_id"]: row for row in frozen["cells"]}
    spec = cell_specs[args.child_cell]
    defaults = frozen["scheduler_defaults"]
    geom = frozen["geometry"]
    dims = _dims_from_frozen(geom)
    if dims.weight_bytes + dims.lm_head_bytes != int(geom["resident_weight_bytes"]):
        raise AssertionError("resident weight bytes drifted from freeze")

    cell_dir = args.run_dir / "cells" / args.child_cell
    cell_dir.mkdir(parents=True, exist_ok=False)
    steps_jsonl_path = cell_dir / "steps.jsonl"

    torch.set_num_threads(TORCH_NUM_THREADS)
    reset_configuration()
    sample_identity = bool(spec["sample_identity"])
    os.environ["SIMLLM_SGLANG_SAMPLE_IDENTITY"] = "1" if sample_identity else "0"

    req_specs = {row["request_id"]: row for row in spec["requests"]}
    declared_arrivals = {
        row["request_id"]: int(row["arrival_ps"]) for row in spec["requests"]
    }
    max_tokens_by_id = {
        row["request_id"]: int(row["max_new_tokens"]) for row in spec["requests"]
    }

    bookkeeper = RequestBookkeeper()
    facts = []
    for rid, arrived_at_ps in declared_arrivals.items():
        digest = hashlib.sha256(rid.encode("utf-8")).hexdigest()
        facts.append(
            CreatedObjectRecord(
                ref=CreatedObjectRef(
                    kind=CreatedObjectKind.FRAMEWORK_REQUEST,
                    object_id=f"sglang-live-sampled-rows-v1:{args.child_cell}:{digest}",
                ),
                owner=ObjectOwner.FRAMEWORK,
                created_at_ps=arrived_at_ps,
                scope=BookkeepingScope(
                    correlation=OperationCorrelation(request_ids=(rid,)),
                ),
                native_id=rid,
                metadata=(
                    ("declared_arrival_ps", arrived_at_ps),
                    ("declared_max_new_tokens", max_tokens_by_id[rid]),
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

    install()
    configure(
        host_model=HostInitiationModel.ideal(),
        config=SimWorkerConfig(
            mode="virtual",
            efficiency=float(geom["roofline_efficiency"]),
            sample_identity=sample_identity,
            step_records_path=str(steps_jsonl_path),
            model_dims_override=dims,
        ),
    )

    started = time.time()
    scheduler = build_in_process_scheduler(
        model_path=str(args.model_path),
        device=str(defaults["device"]),
        dtype=str(defaults["dtype"]),
        tp_size=int(defaults["tp_size"]),
        page_size=int(defaults["page_size"]),
        context_length=int(defaults["context_length"]),
        max_total_tokens=int(spec["max_total_tokens"]),
        max_running_requests=int(spec["max_running_requests"]),
        chunked_prefill_size=int(spec["chunked_prefill_size"]),
        enable_mixed_chunk=bool(spec["enable_mixed_chunk"]),
        random_seed=int(defaults["random_seed"]),
    )
    worker = latest_worker()
    if worker is None or not isinstance(worker, SimTpModelWorker):
        raise AssertionError("SimTpModelWorker was not constructed")
    tree_cache_class = type(getattr(scheduler, "tree_cache", None)).__name__

    pump = SglangSchedulerPump(scheduler)
    gate = RequestAdmissionGate(
        worker.clock,
        bookkeeper,
        mode=AdmissionMode.ARRIVAL_GATED,
    )
    known_reqs: dict[str, Any] = {}

    def submit(arrival: Any) -> None:
        rspec = req_specs[arrival.request_id]
        base = int(rspec["prompt_base"])
        plen = int(rspec["prompt_tokens"])
        tokens = tuple(base + k for k in range(plen))
        pump.submit(
            [
                tokenized_generate_request(
                    request_id=arrival.request_id,
                    input_token_ids=tokens,
                    max_new_tokens=int(rspec["max_new_tokens"]),
                    tokenizer=getattr(scheduler, "tokenizer", None),
                )
            ]
        )
        _harvest_scheduler_reqs(scheduler, known_reqs)

    batch_runs = 0
    step_guard = 0
    per_step_observations: list[dict[str, Any]] = []
    while gate.has_pending or pump.has_unfinished_requests:
        step_guard += 1
        if step_guard > MAX_PUMP_STEPS:
            raise AssertionError(f"exceeded {MAX_PUMP_STEPS} scheduler steps")
        gate.admit_ready(submit)
        if pump.has_unfinished_requests:
            _harvest_scheduler_reqs(scheduler, known_reqs)
            before_records = len(worker.step_records)
            before_lens = {
                rid: len(getattr(req, "output_ids", ()) or ())
                for rid, req in known_reqs.items()
            }
            retracted_before = {
                rid: int(getattr(req, "retraction_count", 0) or 0)
                for rid, req in known_reqs.items()
            }
            outcome = pump.step()
            _harvest_scheduler_reqs(scheduler, known_reqs)
            delta_records = len(worker.step_records) - before_records
            if outcome.ran_batch:
                batch_runs += 1
                if delta_records != 1:
                    raise AssertionError(f"one batch emitted {delta_records} records")
                rec = worker.step_records[-1]
                res = worker.step_results[-1]
                after_lens = {
                    rid: len(getattr(req, "output_ids", ()) or ())
                    for rid, req in known_reqs.items()
                }
                retracted_after = {
                    rid: int(getattr(req, "retraction_count", 0) or 0)
                    for rid, req in known_reqs.items()
                }
                scheduled_rids = [item.request_id for item in rec.scheduled]
                grew_in_sched_order = [
                    rid
                    for rid in scheduled_rids
                    if after_lens[rid] - before_lens[rid] > 0
                ]
                unscheduled_grew = [
                    rid
                    for rid in known_reqs
                    if rid not in scheduled_rids
                    and after_lens[rid] != before_lens[rid]
                ]
                invalid_deltas = [
                    rid
                    for rid in known_reqs
                    if (after_lens[rid] - before_lens[rid]) not in (0, 1)
                ]
                per_step_observations.append(
                    {
                        "completed_at_ps": int(res.completed_at_ps),
                        "forward_mode": outcome.forward_mode or "",
                        "grew_in_sched_order": grew_in_sched_order,
                        "invalid_deltas": invalid_deltas,
                        "pump_output_grew": list(outcome.output_grew_request_ids),
                        "retracted_before": retracted_before,
                        "retracted_after": retracted_after,
                        "step_index": int(rec.step_index),
                        "unscheduled_grew": unscheduled_grew,
                    }
                )
            elif delta_records != 0:
                raise AssertionError("idle step emitted a record")
        elif gate.has_pending:
            gate.advance_to_next_arrival()
    wall_seconds = round(time.time() - started, 3)

    records = tuple(worker.step_records)
    results = tuple(worker.step_results)
    reducer = HtsimRequestMetricReducer(arrivals)

    step_mismatches = 0
    mid_prompt_unsampled_rows = 0
    zero_sampled_steps = 0
    mixed_batch_steps = 0
    mixed_partial_sample_steps = 0
    post_retraction_unsampled_chunks = 0
    sampled_step_counts: dict[str, int] = dict.fromkeys(req_specs, 0)
    first_scheduled_completed_ps: dict[str, int] = {}
    first_sampled_prefill_completed_ps: dict[str, int] = {}
    in_memory_none_fields_ok = True

    conservation = {
        "intervals": 0,
        "interval_conservation_failures": 0,
        "inactive_component_violations": 0,
    }
    step_rows: list[dict[str, Any]] = []

    for rec, res, obs in zip(records, results, per_step_observations, strict=True):
        eff_sampled_set = sampled_request_ids(rec)
        grew_list = obs["grew_in_sched_order"]
        grew_set = set(grew_list)
        if sample_identity:
            if (
                rec.sampled_request_ids is None
                or rec.num_sampled is None
                or list(rec.sampled_request_ids) != grew_list
                or int(rec.num_sampled) != len(grew_list)
                or eff_sampled_set != grew_set
                or obs["pump_output_grew"] != grew_list
                or bool(obs["unscheduled_grew"])
                or bool(obs["invalid_deltas"])
            ):
                step_mismatches += 1
        else:
            if rec.num_sampled is not None or rec.sampled_request_ids is not None:
                in_memory_none_fields_ok = False
            if (
                eff_sampled_set != grew_set
                or obs["pump_output_grew"] != grew_list
                or bool(obs["unscheduled_grew"])
                or bool(obs["invalid_deltas"])
            ):
                step_mismatches += 1

        if len(eff_sampled_set) == 0:
            zero_sampled_steps += 1
        mode_upper = obs["forward_mode"].upper()
        if "MIXED" in mode_upper:
            mixed_batch_steps += 1
            if 0 < len(eff_sampled_set) < len(rec.scheduled):
                mixed_partial_sample_steps += 1

        for item in rec.scheduled:
            rid = item.request_id
            if rid not in first_scheduled_completed_ps:
                first_scheduled_completed_ps[rid] = int(res.completed_at_ps)
            if item.phase.value == "prefill":
                if rid not in eff_sampled_set:
                    mid_prompt_unsampled_rows += 1
                    if obs["retracted_before"].get(rid, 0) > 0:
                        post_retraction_unsampled_chunks += 1
                elif rid not in first_sampled_prefill_completed_ps:
                    first_sampled_prefill_completed_ps[rid] = int(res.completed_at_ps)

        for rid in eff_sampled_set:
            sampled_step_counts[rid] += 1

        step_attr = attribute_step(res, None)
        metrics = reducer.consume(rec, res, None)
        conservation["intervals"] += len(metrics)
        for metric in metrics:
            if metric.attribution.total_ps != metric.latency_ps:
                conservation["interval_conservation_failures"] += 1
            if (
                metric.attribution.kv_ps
                or metric.attribution.kernel_ps
                or metric.attribution.dma_ps
                or metric.attribution.collective_ps
                or metric.attribution.nic_ps
            ):
                conservation["inactive_component_violations"] += 1

        step_rows.append(
            {
                "attribution": _attribution_json(step_attr),
                "completed_at_ps": int(res.completed_at_ps),
                "effective_sampled_request_ids": [
                    s.request_id
                    for s in rec.scheduled
                    if s.request_id in eff_sampled_set
                ],
                "forward_mode": obs["forward_mode"],
                "grew_request_ids": obs["grew_in_sched_order"],
                "num_sampled": rec.num_sampled,
                "sampled_request_ids": (
                    None
                    if rec.sampled_request_ids is None
                    else list(rec.sampled_request_ids)
                ),
                "scheduled": [
                    {
                        "context_length": int(s.context_length),
                        "num_cached_tokens": int(s.num_cached_tokens),
                        "num_new_tokens": int(s.num_new_tokens),
                        "phase": s.phase.value,
                        "request_id": s.request_id,
                    }
                    for s in rec.scheduled
                ],
                "step_index": int(rec.step_index),
                "step_latency_ps": int(res.step_latency_ps),
                "virtual_time_ps": int(rec.virtual_time_ps),
            }
        )

    jsonl_rows = [
        json.loads(line)
        for line in steps_jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    jsonl_absent_fields_ok = all(
        "num_sampled" not in row and "sampled_request_ids" not in row
        for row in jsonl_rows
    )
    stripped_jsonl_rows = [
        {
            k: v
            for k, v in row.items()
            if k not in ("num_sampled", "sampled_request_ids")
        }
        for row in jsonl_rows
    ]

    totals_by_id = {item.request_id: item for item in reducer.totals()}
    completions_by_id = {item.request_id: item for item in pump.completions}
    stdlib_oracle = _independent_stdlib_metrics(
        step_rows, arrivals, max_tokens_by_id
    )

    request_rows: list[dict[str, Any]] = []
    cumulative_count_mismatches = 0
    stdlib_metric_mismatches = 0
    for rid in req_specs:
        total = totals_by_id[rid]
        comp = completions_by_id[rid]
        indep = stdlib_oracle[rid]
        req_obj = known_reqs[rid]
        final_output_ids_len = len(getattr(req_obj, "output_ids", ()) or ())
        streamed_len = len(pump.output_token_ids(rid))
        assert total.tpot_ps is not None
        if not (
            sampled_step_counts[rid]
            == final_output_ids_len
            == int(comp.output_token_count)
            == streamed_len
            == int(total.token_count)
        ):
            cumulative_count_mismatches += 1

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
            stdlib_metric_mismatches += 1

        request_rows.append(
            {
                "arrival_ps": arrivals[rid],
                "declared_max_new_tokens": max_tokens_by_id[rid],
                "decode_attribution": reducer_dec_attr,
                "final_req_output_ids_len": final_output_ids_len,
                "finish_reason": comp.finish_reason,
                "first_sampled_prefill_completed_at_ps": first_sampled_prefill_completed_ps.get(
                    rid
                ),
                "first_scheduled_completed_at_ps": first_scheduled_completed_ps[rid],
                "first_token_at_ps": int(total.first_token_at_ps),
                "last_token_at_ps": int(total.last_token_at_ps),
                "output_token_count": int(comp.output_token_count),
                "reducer_token_count": int(total.token_count),
                "request_id": rid,
                "retraction_count": int(comp.retraction_count),
                "sampled_step_count": sampled_step_counts[rid],
                "streamed_token_count": streamed_len,
                "tpot_ps": _fraction_json(total.tpot_ps),
                "ttft_attribution": reducer_ttft_attr,
                "ttft_ps": int(total.ttft_ps),
            }
        )

    cell_payload = {
        "batch_runs": batch_runs,
        "cell_id": args.child_cell,
        "conservation": conservation,
        "cumulative_count_mismatches": cumulative_count_mismatches,
        "in_memory_none_fields_ok": in_memory_none_fields_ok,
        "jsonl_absent_fields_ok": jsonl_absent_fields_ok,
        "makespan_ps": int(results[-1].completed_at_ps),
        "mid_prompt_unsampled_rows": mid_prompt_unsampled_rows,
        "mixed_batch_steps": mixed_batch_steps,
        "mixed_partial_sample_steps": mixed_partial_sample_steps,
        "post_retraction_unsampled_chunks": post_retraction_unsampled_chunks,
        "record_count": len(records),
        "requests": request_rows,
        "result_count": len(results),
        "sample_identity": sample_identity,
        "stdlib_metric_mismatches": stdlib_metric_mismatches,
        "step_mismatches": step_mismatches,
        "step_results_tuple": [
            [int(r.step_index), int(r.step_latency_ps), int(r.completed_at_ps)]
            for r in results
        ],
        "steps_jsonl_sha256": _sha256(steps_jsonl_path),
        "stripped_jsonl_rows": stripped_jsonl_rows,
        "total_retraction_count": sum(
            int(r["retraction_count"]) for r in request_rows
        ),
        "tree_cache_class": tree_cache_class,
        "wall_seconds": wall_seconds,
        "worker_class": type(worker).__name__,
        "zero_sampled_steps": zero_sampled_steps,
    }
    _write_json(cell_dir / "cell_result.json", cell_payload)


def _run_child_refusal_r1(args: argparse.Namespace) -> None:
    import torch

    from simllm.adapters.sglang import install
    from simllm.adapters.sglang.pump import build_in_process_scheduler
    from simllm.adapters.sglang.worker import (
        SimWorkerConfig,
        configure,
        reset_configuration,
    )

    frozen = _load_json(EXPECTATIONS_PATH)
    defaults = frozen["scheduler_defaults"]
    torch.set_num_threads(2)
    reset_configuration()
    os.environ["SIMLLM_SGLANG_SAMPLE_IDENTITY"] = "0"
    install()
    configure(config=SimWorkerConfig(sample_identity=False))
    refused = False
    diagnostic = ""
    try:
        build_in_process_scheduler(
            model_path=str(args.model_path),
            device=str(defaults["device"]),
            dtype=str(defaults["dtype"]),
            tp_size=int(defaults["tp_size"]),
            page_size=int(defaults["page_size"]),
            context_length=int(defaults["context_length"]),
            max_total_tokens=256,
            max_running_requests=4,
            chunked_prefill_size=4,
            random_seed=int(defaults["random_seed"]),
        )
    except RuntimeError as exc:
        diagnostic = str(exc)
        refused = "SIMLLM_SGLANG_SAMPLE_IDENTITY=0" in diagnostic
    print(
        json.dumps(
            {"diagnostic": diagnostic, "passed": refused},
            sort_keys=True,
        )
    )


def _evaluate_refusal_controls(
    args: argparse.Namespace,
    child_env: dict[str, str],
) -> list[dict[str, Any]]:
    from simllm.adapters.sglang.worker import SimWorkerConfig
    from simllm.core import (
        RequestPhase,
        ScheduledRequest,
        StepRecord,
        sampled_request_ids,
    )

    rows: list[dict[str, Any]] = []

    completed = subprocess.run(
        [
            str(args.sglang_python),
            str(Path(__file__).resolve()),
            "--child-refusal-r1",
            "--model-path",
            str(args.model_path),
        ],
        env=child_env,
        check=True,
        capture_output=True,
        text=True,
    )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    r1_obs = json.loads(lines[-1])
    rows.append(
        {
            "control_id": "R1_compat_off_refuses_chunked_prefill",
            "diagnostic": r1_obs["diagnostic"],
            "passed": bool(r1_obs["passed"]),
        }
    )

    r2_passed = False
    r2_diag = ""
    try:
        SimWorkerConfig(sample_identity=1)  # type: ignore[arg-type]
    except TypeError as exc:
        r2_diag = str(exc)
        r2_passed = "sample_identity must be a bool" in r2_diag
    rows.append(
        {
            "control_id": "R2_non_bool_sample_identity_refused",
            "diagnostic": r2_diag,
            "passed": r2_passed,
        }
    )

    r3_passed = False
    r3_diag = ""
    try:
        ambiguous = StepRecord(
            step_index=0,
            virtual_time_ps=0,
            scheduled=(
                ScheduledRequest("a", RequestPhase.PREFILL, 4, 4),
                ScheduledRequest("b", RequestPhase.PREFILL, 4, 4),
            ),
            num_sampled=1,
        )
        sampled_request_ids(ambiguous)
    except ValueError as exc:
        r3_diag = str(exc)
        r3_passed = True
    rows.append(
        {
            "control_id": "R3_ambiguous_partial_num_sampled_without_ids_refused",
            "diagnostic": r3_diag,
            "passed": r3_passed,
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
            "PYTHONPATH": str(REPOSITORY_ROOT),
        }
    )

    cell_ids = [row["cell_id"] for row in frozen["cells"]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = [
            pool.submit(
                _launch_one_cell,
                args.sglang_python,
                args.model_path,
                args.run_dir,
                cid,
                child_env,
            )
            for cid in cell_ids
        ]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()

    cells = {
        cid: _load_json(args.run_dir / "cells" / cid / "cell_result.json")
        for cid in cell_ids
    }
    refusal_rows = _evaluate_refusal_controls(args, child_env)

    # Fatal guards G1..G5
    valid_caches = {"RadixCache", "UnifiedRadixCache"}
    floors = frozen["regime_floors"]
    c1 = cells["C1_chunked_prefill_extend"]
    c2 = cells["C2_mixed_extend_and_decode"]
    c3 = cells["C3_decode_retraction_and_reprefill"]
    c4a = cells["C4a_unchunked_sampled_on"]
    c4b = cells["C4b_unchunked_compat_off"]

    g1_ok = True
    g2_ok = all(
        c["worker_class"] == "SimTpModelWorker"
        and c["tree_cache_class"] in valid_caches
        and c["batch_runs"] == c["record_count"] == c["result_count"]
        for c in cells.values()
    )
    g3_ok = (
        c1["mid_prompt_unsampled_rows"] >= floors["C1_min_mid_prompt_unsampled_rows"]
        and c1["zero_sampled_steps"] >= floors["C1_min_zero_sampled_steps"]
        and c2["mixed_batch_steps"] >= floors["C2_min_mixed_batch_steps"]
        and c2["mixed_partial_sample_steps"]
        >= floors["C2_min_mixed_partial_sample_steps"]
        and c3["total_retraction_count"] >= floors["C3_min_retraction_count"]
        and c3["post_retraction_unsampled_chunks"]
        >= floors["C3_min_post_retraction_unsampled_chunks"]
    )
    g4_ok = all(
        r["finish_reason"] == "length"
        and r["output_token_count"] == r["declared_max_new_tokens"]
        for c in cells.values()
        for r in c["requests"]
    )
    total_intervals = sum(c["conservation"]["intervals"] for c in cells.values())
    g5_ok = (
        total_intervals == frozen["denominators"]["total_reduced_intervals"]
        and all(
            c["conservation"]["interval_conservation_failures"] == 0
            and c["conservation"]["inactive_component_violations"] == 0
            for c in cells.values()
        )
    )
    fatal_guards = [
        {"guard_id": "G1_provenance", "passed": g1_ok},
        {"guard_id": "G2_in_process_authority", "passed": g2_ok},
        {"guard_id": "G3_regime_reachability", "passed": g3_ok},
        {"guard_id": "G4_completion_discipline", "passed": g4_ok},
        {"guard_id": "G5_attribution_conservation_174_intervals", "passed": g5_ok},
    ]

    # Exact-oracle rows E1..E3 (12 rows)
    exact_rows: list[dict[str, Any]] = []
    sampled_cells = (
        "C1_chunked_prefill_extend",
        "C2_mixed_extend_and_decode",
        "C3_decode_retraction_and_reprefill",
        "C4a_unchunked_sampled_on",
    )
    for cid in sampled_cells:
        c = cells[cid]
        exact_rows.append(
            {
                "family": "E1",
                "passed": c["step_mismatches"] == 0,
                "row_id": f"E1_{cid}_per_step_output_ids_growth_exact",
                "step_mismatches": c["step_mismatches"],
                "steps_checked": c["record_count"],
            }
        )
    for cid in sampled_cells:
        c = cells[cid]
        exact_rows.append(
            {
                "cumulative_count_mismatches": c["cumulative_count_mismatches"],
                "family": "E2",
                "passed": (
                    c["cumulative_count_mismatches"] == 0
                    and c["stdlib_metric_mismatches"] == 0
                ),
                "row_id": f"E2_{cid}_cumulative_tokens_and_stdlib_metrics_exact",
                "stdlib_metric_mismatches": c["stdlib_metric_mismatches"],
            }
        )
    exact_rows.append(
        {
            "family": "E3",
            "passed": (
                bool(c4b["jsonl_absent_fields_ok"])
                and bool(c4b["in_memory_none_fields_ok"])
                and c4b["step_mismatches"] == 0
            ),
            "row_id": "E3_compat_fields_absent_in_jsonl_and_memory",
        }
    )
    exact_rows.append(
        {
            "family": "E3",
            "passed": c4a["stripped_jsonl_rows"] == c4b["stripped_jsonl_rows"],
            "row_id": "E3_compat_wire_projection_exact",
            "steps_compared": c4b["record_count"],
        }
    )
    exact_rows.append(
        {
            "family": "E3",
            "passed": c4a["step_results_tuple"] == c4b["step_results_tuple"],
            "row_id": "E3_compat_step_results_exact",
        }
    )
    exact_rows.append(
        {
            "family": "E3",
            "passed": (
                c4a["requests"] == c4b["requests"]
                and c4b["stdlib_metric_mismatches"] == 0
            ),
            "row_id": "E3_compat_request_metrics_exact",
        }
    )

    # Behavioral instances B1..B2 (4 instances)
    behavioral_rows: list[dict[str, Any]] = []
    for cid in ("C1_chunked_prefill_extend", "C2_mixed_extend_and_decode"):
        c = cells[cid]
        ok = all(
            r["first_token_at_ps"] > r["first_scheduled_completed_at_ps"]
            and r["first_token_at_ps"] == r["first_sampled_prefill_completed_at_ps"]
            for r in c["requests"]
        )
        behavioral_rows.append(
            {
                "family": "B1",
                "instance_id": f"B1_{cid}_ttft_lands_on_final_prefill_chunk",
                "passed": ok,
            }
        )

    retracted_reqs = [r for r in c3["requests"] if r["retraction_count"] >= 1]
    survivor_reqs = [r for r in c3["requests"] if r["retraction_count"] == 0]
    b2_finish_ok = (
        len(retracted_reqs) == 1
        and len(survivor_reqs) == 1
        and retracted_reqs[0]["last_token_at_ps"]
        > survivor_reqs[0]["last_token_at_ps"]
    )
    b2_tpot_ok = (
        len(retracted_reqs) == 1
        and len(survivor_reqs) == 1
        and _frac(retracted_reqs[0]["tpot_ps"]) > _frac(survivor_reqs[0]["tpot_ps"])
    )
    behavioral_rows.append(
        {
            "family": "B2",
            "instance_id": "B2_retracted_request_completes_after_survivor",
            "passed": b2_finish_ok,
            "retracted_last_token_ps": (
                retracted_reqs[0]["last_token_at_ps"] if retracted_reqs else None
            ),
            "survivor_last_token_ps": (
                survivor_reqs[0]["last_token_at_ps"] if survivor_reqs else None
            ),
        }
    )
    behavioral_rows.append(
        {
            "family": "B2",
            "instance_id": "B2_retracted_request_tpot_exceeds_survivor",
            "passed": b2_tpot_ok,
            "retracted_tpot_ps": (
                retracted_reqs[0]["tpot_ps"] if retracted_reqs else None
            ),
            "survivor_tpot_ps": (
                survivor_reqs[0]["tpot_ps"] if survivor_reqs else None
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

    published_cells: dict[str, Any] = {}
    for cid, payload in cells.items():
        published_cells[cid] = {
            k: v
            for k, v in payload.items()
            if k not in ("step_results_tuple", "stripped_jsonl_rows")
        }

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
        "task_id": "SGL-22",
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
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--max-workers", type=int, default=5)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--child-cell", type=str, default=None)
    parser.add_argument("--child-refusal-r1", action="store_true")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.child_cell is not None:
        _run_child_cell(args)
        return
    if args.child_refusal_r1:
        _run_child_refusal_r1(args)
        return
    for required in ("model_path", "sglang_python", "sglang_source", "run_dir"):
        if getattr(args, required) is None:
            parser.error(f"--{required.replace('_', '-')} is required")
    raise SystemExit(run_study(args))


if __name__ == "__main__":
    main()
