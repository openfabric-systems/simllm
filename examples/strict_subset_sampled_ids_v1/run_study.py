"""Run the frozen CORE-17 strict-subset sampled_request_ids study.

Drives both live in-process vLLM 0.27.1 (SimWorker) and live in-process SGLang
bfeae4e7 (SimTpModelWorker + SglangSchedulerPump) across a three-role mixed
batch (decode + completed prefill + incomplete chunked prefill in one step) and
unchunked wire-preservation controls, reducing every step through both
CompletionReducer (CORE-5) and HtsimRequestMetricReducer.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
FREEZE_COMMIT = "0a1b2b0f3315b63c151826855a519801000516d3"
EXPECTED_EXPECTATIONS_SHA256 = (
    "662f83cdf6658236a68c489d85b8f0dcec8665e7c4854cd45bdeb766bafdff25"
)
NO_REPLAY_FIXTURE_PATH = (
    REPOSITORY_ROOT / "tests" / "fixtures" / "vllm" / "no_replay_r1_p4_steps.jsonl"
)
EXPECTED_NO_REPLAY_SHA256 = (
    "71862c9a49814bef3fc830f647f1b439d9c4d6ad0ef9707be6597528adb1808a"
)
PS_PER_SECOND = 1_000_000_000_000


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_expectations() -> dict[str, Any]:
    raw = EXPECTATIONS_PATH.read_bytes()
    digest = _sha256_bytes(raw)
    if digest != EXPECTED_EXPECTATIONS_SHA256:
        raise SystemExit(
            f"expectations.json SHA-256 drifted: {digest} != {EXPECTED_EXPECTATIONS_SHA256}"
        )
    return json.loads(raw.decode("utf-8"))


def _model_snapshot_path(cache_dir: Path, expectations: dict[str, Any]) -> Path:
    return (
        cache_dir
        / "hub"
        / "models--ibm-granite--granite-3.0-1b-a400m-instruct"
        / "snapshots"
        / expectations["model"]["revision"]
    )


def _probe_python_pkg(python_bin: Path, pkg: str) -> str:
    completed = subprocess.run(
        [
            str(python_bin),
            "-c",
            f"import importlib.metadata as m; print(m.version({pkg!r}))",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _probe_sglang_commit(sglang_source: Path | None) -> str:
    from simllm.adapters.sglang.worker import PINNED_SGLANG_COMMIT

    if sglang_source is not None and (sglang_source / ".git").exists():
        completed = subprocess.run(
            ["git", "-C", str(sglang_source), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()
    return PINNED_SGLANG_COMMIT


def check_only(args: argparse.Namespace) -> dict[str, Any]:
    expectations = load_expectations()
    model_dir = _model_snapshot_path(args.cache_dir, expectations)
    config_path = model_dir / "config.json"
    if not model_dir.is_dir() or not config_path.is_file():
        raise SystemExit(f"pinned model snapshot missing: {model_dir}")
    if _sha256_bytes(config_path.read_bytes()) != expectations["model"]["config_sha256"]:
        raise SystemExit("pinned Granite config.json SHA-256 mismatch")
    for name, py_path in (
        ("vllm-python", args.vllm_python),
        ("sglang-python", args.sglang_python),
    ):
        if not py_path.is_file() or not (py_path.stat().st_mode & 0o111):
            raise SystemExit(f"{name} is missing or not executable: {py_path}")
    return expectations


@contextmanager
def _vllm_env() -> Iterator[None]:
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
    previous = {k: os.environ.get(k) for k in values}
    try:
        os.environ.update(values)
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class CoreConstantStepSink:
    """Reduce every non-empty adapter step through CoarseDeviceRuntime + CompletionReducer."""

    def __init__(self, bookkeeper: Any, service_ps: int) -> None:
        from simllm.core import CoarseDeviceProfile, CoarseDeviceRuntime

        self.bookkeeper = bookkeeper
        self.service_ps = int(service_ps)
        self.runtime = CoarseDeviceRuntime(CoarseDeviceProfile())
        self.reducer: Any | None = None
        self._bound_clock: Any | None = None

    def bind_clock(self, clock: Any) -> None:
        from simllm.core import CompletionReducer

        if self._bound_clock is clock and self.reducer is not None:
            return
        if self.reducer is not None:
            raise RuntimeError("sink clock already bound to a different VirtualClock")
        self._bound_clock = clock
        self.reducer = CompletionReducer(
            clock,
            bookkeeping=self.bookkeeper.snapshot(),
        )

    def __call__(self, record: Any, observations: Any = None) -> Any:
        del observations
        from simllm.core import (
            ComputeWork,
            ExecutionGraph,
            ExecutionOperation,
            OperationCorrelation,
        )

        if not record.scheduled:
            return None
        if self.reducer is None:
            raise RuntimeError("sink clock not bound before step execution")
        request_ids = tuple(item.request_id for item in record.scheduled)
        op = ExecutionOperation(
            operation_id=f"core17-compute-{record.step_index}",
            rank=0,
            logical_queue="core17-compute",
            work=ComputeWork("core17-step", nominal_duration_ps=self.service_ps),
            correlation=OperationCorrelation(request_ids=request_ids),
        )
        graph = ExecutionGraph(
            execution_id=f"core17-step-{record.step_index}",
            step_index=record.step_index,
            released_at_ps=record.virtual_time_ps,
            operations=(op,),
            completion_operation_ids=(op.operation_id,),
        )
        execution = self.runtime.execute(graph, bookkeeping=self.bookkeeper)
        report = self.runtime.last_report
        if report is None:
            raise AssertionError("CoarseDeviceRuntime omitted its report")
        return self.reducer.reduce(record, graph, execution, report)


def _populate_bookkeeper(cell_id: str, req_specs: list[dict[str, Any]]) -> tuple[Any, dict[str, int]]:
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

    bookkeeper = RequestBookkeeper()
    facts = []
    for row in req_specs:
        rid = str(row["request_id"])
        arrived_at_ps = int(row["arrival_ps"])
        digest = hashlib.sha256(rid.encode("utf-8")).hexdigest()
        facts.append(
            CreatedObjectRecord(
                ref=CreatedObjectRef(
                    kind=CreatedObjectKind.FRAMEWORK_REQUEST,
                    object_id=f"core17:{cell_id}:{digest}",
                ),
                owner=ObjectOwner.FRAMEWORK,
                created_at_ps=arrived_at_ps,
                scope=BookkeepingScope(
                    correlation=OperationCorrelation(request_ids=(rid,)),
                ),
                native_id=rid,
                metadata=(
                    ("declared_arrival_ps", arrived_at_ps),
                    ("declared_max_new_tokens", int(row["max_new_tokens"])),
                ),
            )
        )
    bookkeeper.extend(facts)
    arrivals = {
        item.request_id: item.arrived_at_ps
        for item in framework_request_arrivals(bookkeeper.snapshot())
    }
    return bookkeeper, arrivals


def _constant_locality(step_index: int, service_ps: int) -> Any:
    from simllm.backends import StepLocalityOutcome

    return StepLocalityOutcome(
        step_index=step_index,
        authority="execution-graph",
        compatibility_fast_path=True,
        total_directed_bytes=0,
        fabric_directed_bytes=0,
        nvlink_directed_bytes=0,
        fabric_segments=0,
        nvlink_segments=0,
        phase_count=1,
        backend_runs=0,
        compute_service_ps=service_ps,
        nvlink_service_ps=0,
        nvlink_bandwidth_bytes_per_second=1,
        fabric_phase_service_ps=(0,),
        composed_phase_service_ps=(service_ps,),
    )


def _summarize_core_metrics(
    results: tuple[Any, ...],
    arrivals: dict[str, int],
) -> dict[str, dict[str, Any]]:
    by_req: dict[str, list[Any]] = {rid: [] for rid in arrivals}
    for res in results:
        for metric in res.request_metrics:
            by_req[metric.request_id].append(metric)
    out: dict[str, dict[str, Any]] = {}
    for rid, items in by_req.items():
        if not items:
            raise AssertionError(f"no RequestMetrics emitted for {rid}")
        last = items[-1]
        tpot = last.tpot_ps
        out[rid] = {
            "token_count": last.token_index,
            "first_token_at_ps": items[0].completed_at_ps,
            "last_token_at_ps": last.completed_at_ps,
            "ttft_ps": last.ttft_ps,
            "tpot_numerator": None if tpot is None else tpot.numerator,
            "tpot_denominator": None if tpot is None else tpot.denominator,
            "metrics_history": [
                {
                    "token_index": m.token_index,
                    "phase": m.phase.value,
                    "completed_at_ps": m.completed_at_ps,
                    "latency_ps": m.latency_ps,
                    "ttft_ps": m.ttft_ps,
                    "tpot_numerator": None if m.tpot_ps is None else m.tpot_ps.numerator,
                    "tpot_denominator": None if m.tpot_ps is None else m.tpot_ps.denominator,
                    "attribution_total_ps": m.attribution.total_ps,
                }
                for m in items
            ],
        }
    return out


def _summarize_htsim_totals(
    records: tuple[Any, ...],
    results: tuple[Any, ...],
    arrivals: dict[str, int],
    service_ps: int,
) -> dict[str, dict[str, Any]]:
    from simllm.backends import HtsimRequestMetricReducer

    reducer = HtsimRequestMetricReducer(arrivals)
    for rec, res in zip(records, results, strict=True):
        if not rec.scheduled:
            continue
        reducer.consume(rec, res, _constant_locality(rec.step_index, service_ps))
    out: dict[str, dict[str, Any]] = {}
    for row in reducer.totals():
        out[row.request_id] = {
            "token_count": row.token_count,
            "first_token_at_ps": row.first_token_at_ps,
            "last_token_at_ps": row.last_token_at_ps,
            "ttft_ps": row.ttft_ps,
            "tpot_numerator": None if row.tpot_ps is None else row.tpot_ps.numerator,
            "tpot_denominator": None if row.tpot_ps is None else row.tpot_ps.denominator,
            "ttft_total_ps": row.ttft_attribution.total_ps,
            "decode_total_ps": row.decode_attribution.total_ps,
        }
    return out


def _run_vllm_cell(
    args: argparse.Namespace,
    expectations: dict[str, Any],
    spec: dict[str, Any],
) -> None:
    from vllm import LLM, SamplingParams

    from simllm.adapters.vllm import (
        SimExecutorConfig,
        configure,
        latest_worker,
        reset_configuration,
    )
    from simllm.core import sampled_request_ids
    from simllm.workload import AdmissionMode, RequestAdmissionGate

    cell_id = spec["cell_id"]
    req_list = (
        expectations["three_role_requests"]
        if spec["enable_chunked_prefill"]
        else expectations["unchunked_requests"]
    )
    req_by_id = {r["request_id"]: r for r in req_list}
    service_ps = int(expectations["step_service_ps"])
    cell_dir = args.run_dir / "cells" / cell_id
    cell_dir.mkdir(parents=True, exist_ok=False)
    steps_jsonl_path = cell_dir / "steps.jsonl"

    bookkeeper, arrivals = _populate_bookkeeper(cell_id, req_list)
    sink = CoreConstantStepSink(bookkeeper, service_ps)
    model_path = _model_snapshot_path(args.cache_dir, expectations)

    served_counts: dict[str, int] = dict.fromkeys(req_by_id, 0)
    per_step_engine_grew: list[list[str]] = []
    per_step_cumulative_after: list[dict[str, int]] = []

    llm: Any | None = None
    reset_configuration()
    configure(
        step_sink=sink,
        config=SimExecutorConfig(
            mode="virtual",
            token_id=512,
            step_records_path=str(steps_jsonl_path),
            emit_sampled_request_ids=bool(spec["emit_flag"]),
        ),
    )
    try:
        with _vllm_env():
            llm_kwargs: dict[str, Any] = {
                "model": str(model_path),
                "worker_cls": "simllm.adapters.vllm.SimWorker",
                "enforce_eager": True,
                "max_model_len": 128,
                "max_num_seqs": 8,
                "num_gpu_blocks_override": 256,
                "disable_log_stats": True,
                "enable_chunked_prefill": bool(spec["enable_chunked_prefill"]),
                "enable_prefix_caching": False,
                "async_scheduling": False,
            }
            if spec["chunk_budget_tokens"] is not None:
                llm_kwargs["max_num_batched_tokens"] = int(spec["chunk_budget_tokens"])
            llm = LLM(**llm_kwargs)
            worker = latest_worker()
            if worker is None:
                raise AssertionError("SimWorker was not constructed")
            sink.bind_clock(worker.clock)

            def submit(arrival: Any) -> None:
                row = req_by_id[arrival.request_id]
                base = int(row["prompt_base"])
                plen = int(row["prompt_tokens"])
                prompt_ids = [base + k for k in range(plen)]
                assigned = llm.llm_engine.add_request(
                    arrival.request_id,
                    {"prompt_token_ids": prompt_ids},
                    SamplingParams(
                        temperature=0.0,
                        max_tokens=int(row["max_new_tokens"]),
                        min_tokens=int(row["max_new_tokens"]),
                        ignore_eos=True,
                        detokenize=False,
                    ),
                    arrival_time=arrival.arrived_at_ps / PS_PER_SECOND,
                )
                if assigned != arrival.request_id:
                    raise AssertionError("vLLM mutated request_id")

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
                    delta = len(worker.step_records) - before
                    if delta != 1:
                        raise AssertionError(f"expected 1 StepRecord, got {delta}")
                    grew: list[str] = []
                    for out in outputs:
                        rid = out.request_id
                        new_len = len(out.outputs[0].token_ids)
                        if new_len > served_counts[rid]:
                            if new_len != served_counts[rid] + 1:
                                raise AssertionError("unexpected multi-token jump")
                            served_counts[rid] = new_len
                            grew.append(rid)
                    per_step_engine_grew.append(grew)
                    per_step_cumulative_after.append(dict(served_counts))
                elif gate.has_pending:
                    gate.advance_to_next_arrival()

            records = tuple(worker.step_records)
            results = tuple(worker.step_results)
    finally:
        if llm is not None:
            llm.llm_engine.engine_core.shutdown()
        reset_configuration()

    if len(records) != len(per_step_engine_grew):
        raise AssertionError("step record count disagrees with engine loop count")

    step_rows = []
    for rec, res, grew, cum_after in zip(
        records, results, per_step_engine_grew, per_step_cumulative_after, strict=True
    ):
        eff = sampled_request_ids(rec)
        step_rows.append(
            {
                "step_index": rec.step_index,
                "virtual_time_ps": rec.virtual_time_ps,
                "completed_at_ps": res.completed_at_ps,
                "step_latency_ps": res.step_latency_ps,
                "num_sampled": rec.num_sampled,
                "sampled_request_ids": (
                    None
                    if rec.sampled_request_ids is None
                    else list(rec.sampled_request_ids)
                ),
                "effective_sampled_set": sorted(eff),
                "framework_grew_ids": grew,
                "cumulative_tokens_after": cum_after,
                "forward_mode": None,
                "scheduled": [
                    {
                        "request_id": s.request_id,
                        "phase": s.phase.value,
                        "num_new_tokens": s.num_new_tokens,
                        "context_length": s.context_length,
                    }
                    for s in rec.scheduled
                ],
            }
        )

    payload = {
        "cell_id": cell_id,
        "framework": "vllm",
        "framework_version": importlib.metadata.version("vllm"),
        "served_token_counts": served_counts,
        "core_metrics": _summarize_core_metrics(results, arrivals),
        "htsim_totals": _summarize_htsim_totals(records, results, arrivals, service_ps),
        "steps": step_rows,
    }
    (cell_dir / "cell.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _run_sglang_cell(
    args: argparse.Namespace,
    expectations: dict[str, Any],
    spec: dict[str, Any],
) -> None:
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
    from simllm.compute import HostInitiationModel
    from simllm.core import sampled_request_ids
    from simllm.workload import AdmissionMode, RequestAdmissionGate

    cell_id = spec["cell_id"]
    req_list = (
        expectations["three_role_requests"]
        if spec["enable_chunked_prefill"]
        else expectations["unchunked_requests"]
    )
    req_by_id = {r["request_id"]: r for r in req_list}
    service_ps = int(expectations["step_service_ps"])
    cell_dir = args.run_dir / "cells" / cell_id
    cell_dir.mkdir(parents=True, exist_ok=False)
    steps_jsonl_path = cell_dir / "steps.jsonl"

    torch.set_num_threads(2)
    sample_identity = bool(spec["emit_flag"])
    os.environ["SIMLLM_SGLANG_SAMPLE_IDENTITY"] = "1" if sample_identity else "0"

    bookkeeper, arrivals = _populate_bookkeeper(cell_id, req_list)
    sink = CoreConstantStepSink(bookkeeper, service_ps)
    model_path = _model_snapshot_path(args.cache_dir, expectations)

    reset_configuration()
    install()
    configure(
        step_sink=sink,
        host_model=HostInitiationModel.ideal(),
        config=SimWorkerConfig(
            mode="virtual",
            sample_identity=sample_identity,
            step_records_path=str(steps_jsonl_path),
        ),
    )
    try:
        scheduler = build_in_process_scheduler(
            model_path=str(model_path),
            device="cpu",
            dtype="float32",
            tp_size=1,
            page_size=1,
            context_length=256,
            max_total_tokens=1024,
            max_running_requests=8,
            chunked_prefill_size=int(spec["chunk_budget_tokens"]),
            enable_mixed_chunk=bool(spec["enable_chunked_prefill"]),
            random_seed=173,
        )
        worker = latest_worker()
        if worker is None or not isinstance(worker, SimTpModelWorker):
            raise AssertionError("SimTpModelWorker was not constructed")
        sink.bind_clock(worker.clock)

        pump = SglangSchedulerPump(scheduler)
        gate = RequestAdmissionGate(
            worker.clock,
            bookkeeper,
            mode=AdmissionMode.ARRIVAL_GATED,
        )
        known_reqs: dict[str, Any] = {}
        prev_lens: dict[str, int] = dict.fromkeys(req_by_id, 0)
        per_step_grew: list[list[str]] = []
        per_step_cum: list[dict[str, int]] = []
        per_step_modes: list[str | None] = []

        def submit(arrival: Any) -> None:
            row = req_by_id[arrival.request_id]
            base = int(row["prompt_base"])
            plen = int(row["prompt_tokens"])
            tokens = [base + k for k in range(plen)]
            pump.submit(
                [
                    tokenized_generate_request(
                        request_id=arrival.request_id,
                        input_token_ids=tokens,
                        max_new_tokens=int(row["max_new_tokens"]),
                        stop_token_ids=[],
                    )
                ]
            )
            for req in getattr(scheduler, "waiting_queue", ()) or ():
                rid = str(getattr(req, "rid", ""))
                if rid in req_by_id:
                    known_reqs[rid] = req

        while gate.has_pending or pump.has_unfinished_requests:
            gate.admit_ready(submit)
            if pump.has_unfinished_requests:
                before = len(worker.step_records)
                outcome = pump.step()
                if not outcome.ran_batch:
                    if gate.has_pending:
                        gate.advance_to_next_arrival()
                        continue
                    raise AssertionError("SGLang pump idled with unfinished requests")
                if len(worker.step_records) != before + 1:
                    raise AssertionError("SGLang step did not emit 1 StepRecord")
                batch_reqs = list(
                    getattr(getattr(scheduler, "last_batch", None), "reqs", ()) or ()
                )
                grew: list[str] = []
                for req in batch_reqs:
                    rid = str(req.rid)
                    known_reqs[rid] = req
                    cur_len = len(getattr(req, "output_ids", ()) or ())
                    if cur_len > prev_lens[rid]:
                        if cur_len != prev_lens[rid] + 1:
                            raise AssertionError("unexpected multi-token SGLang jump")
                        prev_lens[rid] = cur_len
                        grew.append(rid)
                per_step_grew.append(grew)
                per_step_cum.append(dict(prev_lens))
                per_step_modes.append(outcome.forward_mode)
            elif gate.has_pending:
                gate.advance_to_next_arrival()

        records = tuple(worker.step_records)
        results = tuple(worker.step_results)
        served_counts = {
            c.request_id: c.output_token_count for c in pump.completions
        }
    finally:
        reset_configuration()

    step_rows = []
    for rec, res, grew, cum_after, fmode in zip(
        records,
        results,
        per_step_grew,
        per_step_cum,
        per_step_modes,
        strict=True,
    ):
        eff = sampled_request_ids(rec)
        step_rows.append(
            {
                "step_index": rec.step_index,
                "virtual_time_ps": rec.virtual_time_ps,
                "completed_at_ps": res.completed_at_ps,
                "step_latency_ps": res.step_latency_ps,
                "num_sampled": rec.num_sampled,
                "sampled_request_ids": (
                    None
                    if rec.sampled_request_ids is None
                    else list(rec.sampled_request_ids)
                ),
                "effective_sampled_set": sorted(eff),
                "framework_grew_ids": grew,
                "cumulative_tokens_after": cum_after,
                "forward_mode": fmode,
                "scheduled": [
                    {
                        "request_id": s.request_id,
                        "phase": s.phase.value,
                        "num_new_tokens": s.num_new_tokens,
                        "context_length": s.context_length,
                    }
                    for s in rec.scheduled
                ],
            }
        )

    payload = {
        "cell_id": cell_id,
        "framework": "sglang",
        "framework_version": importlib.metadata.version("sglang"),
        "served_token_counts": served_counts,
        "core_metrics": _summarize_core_metrics(results, arrivals),
        "htsim_totals": _summarize_htsim_totals(records, results, arrivals, service_ps),
        "steps": step_rows,
    }
    (cell_dir / "cell.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _is_three_role_step(step: dict[str, Any]) -> bool:
    eff = set(step["effective_sampled_set"])
    has_decode = any(s["phase"] == "decode" for s in step["scheduled"])
    has_completed_prefill = any(
        s["phase"] == "prefill" and s["request_id"] in eff
        for s in step["scheduled"]
    )
    has_chunked_prefill = any(
        s["phase"] == "prefill" and s["request_id"] not in eff
        for s in step["scheduled"]
    )
    decode_count = sum(1 for s in step["scheduled"] if s["phase"] == "decode")
    num_sampled = step["num_sampled"]
    return (
        has_decode
        and has_completed_prefill
        and has_chunked_prefill
        and num_sampled is not None
        and 0 < int(num_sampled) < len(step["scheduled"])
        and int(num_sampled) > decode_count
    )


def _evaluate_synthetic_reducer_and_refusals(
    service_ps: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    from simllm.core import (
        CoarseDeviceProfile,
        CoarseDeviceRuntime,
        CompletionReducer,
        ComputeWork,
        ExecutionGraph,
        ExecutionOperation,
        OperationCorrelation,
        RequestPhase,
        ScheduledRequest,
        StepRecord,
        VirtualClock,
        sampled_request_ids,
    )

    def _run_one(clock: Any, runtime: Any, reducer: Any, rec: Any) -> Any:
        rids = tuple(s.request_id for s in rec.scheduled)
        op = ExecutionOperation(
            f"op-{rec.step_index}",
            0,
            "q",
            ComputeWork("w", nominal_duration_ps=service_ps),
            correlation=OperationCorrelation(request_ids=rids),
        )
        g = ExecutionGraph(
            f"g-{rec.step_index}",
            rec.step_index,
            rec.virtual_time_ps,
            (op,),
            (op.operation_id,),
        )
        ex = runtime.execute(g)
        return reducer.reduce(rec, g, ex, runtime.last_report)

    synthetic: dict[str, dict[str, Any]] = {}

    #: E9: decode-only unique inference when sampled_request_ids is None.
    sched = [
        ScheduledRequest("d0", RequestPhase.DECODE, 1, context_length=9),
        ScheduledRequest("p0", RequestPhase.PREFILL, 4, context_length=4),
        ScheduledRequest("p1", RequestPhase.PREFILL, 4, context_length=4),
    ]
    rec_e9 = StepRecord(0, 0, sched, num_sampled=1, sampled_request_ids=None)
    clk9 = VirtualClock()
    rt9 = CoarseDeviceRuntime(CoarseDeviceProfile())
    red9 = CompletionReducer(clk9)
    res9 = _run_one(clk9, rt9, red9, rec_e9)
    synthetic["E9"] = {
        "passed": sampled_request_ids(rec_e9) == {"d0"}
        and [m.request_id for m in res9.request_metrics] == ["d0"]
    }

    #: E10: zero-sample wire record carries pending attribution into next step.
    clk10 = VirtualClock()
    rt10 = CoarseDeviceRuntime(CoarseDeviceProfile())
    red10 = CompletionReducer(clk10)
    rec_z0 = StepRecord(
        0,
        0,
        [ScheduledRequest("p0", RequestPhase.PREFILL, 8, context_length=8)],
        num_sampled=0,
        sampled_request_ids=None,
    )
    res_z0 = _run_one(clk10, rt10, red10, rec_z0)
    rec_z1 = StepRecord(
        1,
        service_ps,
        [ScheduledRequest("p0", RequestPhase.PREFILL, 4, context_length=12)],
        num_sampled=1,
        sampled_request_ids=None,
    )
    res_z1 = _run_one(clk10, rt10, red10, rec_z1)
    synthetic["E10"] = {
        "passed": (
            sampled_request_ids(rec_z0) == set()
            and res_z0.request_metrics == ()
            and len(res_z1.request_metrics) == 1
            and res_z1.request_metrics[0].ttft_ps == 2 * service_ps
        )
    }

    #: E11: all-sample (num_sampled=2, None) and legacy (num_sampled=None, None) match.
    two_reqs = [
        ScheduledRequest("a", RequestPhase.PREFILL, 4, context_length=4),
        ScheduledRequest("b", RequestPhase.PREFILL, 4, context_length=4),
    ]
    rec_all = StepRecord(0, 0, two_reqs, num_sampled=2, sampled_request_ids=None)
    rec_leg = StepRecord(0, 0, two_reqs, num_sampled=None, sampled_request_ids=None)
    clk_a, clk_l = VirtualClock(), VirtualClock()
    res_all = _run_one(
        clk_a, CoarseDeviceRuntime(CoarseDeviceProfile()), CompletionReducer(clk_a), rec_all
    )
    res_leg = _run_one(
        clk_l, CoarseDeviceRuntime(CoarseDeviceProfile()), CompletionReducer(clk_l), rec_leg
    )
    synthetic["E11"] = {
        "passed": (
            sampled_request_ids(rec_all) == {"a", "b"}
            and sampled_request_ids(rec_leg) == {"a", "b"}
            and res_all.request_metrics == res_leg.request_metrics
        )
    }

    refusals: dict[str, dict[str, Any]] = {}
    cases = (
        (
            "R1_ambiguous_partial_prefill_without_ids_refused",
            lambda: sampled_request_ids(
                StepRecord(0, 0, sched, num_sampled=2, sampled_request_ids=None)
            ),
            "CORE-17",
        ),
        (
            "R2_unscheduled_sampled_request_id_refused",
            lambda: sampled_request_ids(
                StepRecord(0, 0, sched, num_sampled=1, sampled_request_ids=["ghost"])
            ),
            "unscheduled",
        ),
        (
            "R3_duplicate_sampled_request_id_refused",
            lambda: sampled_request_ids(
                StepRecord(0, 0, sched, num_sampled=2, sampled_request_ids=["d0", "d0"])
            ),
            "unique",
        ),
        (
            "R4_sampled_cardinality_disagreement_refused",
            lambda: sampled_request_ids(
                StepRecord(0, 0, sched, num_sampled=2, sampled_request_ids=["d0"])
            ),
            "cardinality",
        ),
    )
    for name, action, needle in cases:
        try:
            action()
        except ValueError as exc:
            refusals[name] = {"passed": needle in str(exc), "error": str(exc)}
        else:
            refusals[name] = {"passed": False, "error": None}

    return synthetic, refusals


def _score(args: argparse.Namespace, expectations: dict[str, Any]) -> dict[str, Any]:
    from simllm.core import step_records_from_jsonl, step_records_to_json

    cells: dict[str, dict[str, Any]] = {}
    raw_lines_by_cell: dict[str, list[dict[str, Any]]] = {}
    roundtrip_equal: dict[str, bool] = {}

    for spec in expectations["cells"]:
        cid = spec["cell_id"]
        cell_dir = args.run_dir / "cells" / cid
        cells[cid] = json.loads((cell_dir / "cell.json").read_text(encoding="utf-8"))
        steps_path = cell_dir / "steps.jsonl"
        raw_lines = [
            json.loads(line)
            for line in steps_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        raw_lines_by_cell[cid] = raw_lines
        parsed = step_records_from_jsonl(steps_path)
        roundtrip_equal[cid] = step_records_to_json(parsed) == raw_lines

    vllm_ver = _probe_python_pkg(args.vllm_python, "vllm")
    sglang_ver = _probe_python_pkg(args.sglang_python, "sglang")
    sglang_commit = _probe_sglang_commit(args.sglang_source)
    model_cfg_sha = _sha256_bytes(
        (_model_snapshot_path(args.cache_dir, expectations) / "config.json").read_bytes()
    )

    c1 = cells["C1_vllm_three_role_default"]
    c2 = cells["C2_vllm_three_role_opt_in"]
    c3 = cells["C3_sglang_three_role_default"]
    c4a = cells["C4a_vllm_unchunked_all_sample_wire"]
    c4b = cells["C4b_sglang_unchunked_legacy_wire"]

    c1_three_role = [s for s in c1["steps"] if _is_three_role_step(s)]
    c3_three_role = [
        s
        for s in c3["steps"]
        if _is_three_role_step(s)
        and s["forward_mode"] is not None
        and "MIXED" in s["forward_mode"].upper()
    ]
    c1_zero_steps = [
        s for s in c1["steps"] if s["scheduled"] and s["num_sampled"] == 0
    ]
    c1_all_steps = [
        s
        for s in c1["steps"]
        if s["scheduled"] and s["num_sampled"] == len(s["scheduled"])
    ]

    expected_three_counts = {
        r["request_id"]: int(r["max_new_tokens"])
        for r in expectations["three_role_requests"]
    }
    expected_unchunked_counts = {
        r["request_id"]: int(r["max_new_tokens"])
        for r in expectations["unchunked_requests"]
    }

    fatal_guards = {
        "G1_pinned_frameworks_and_model": {
            "held": (
                vllm_ver.split("+")[0] == expectations["frontends"]["vllm_version"]
                and sglang_ver.startswith(
                    expectations["frontends"]["sglang_version_prefix"]
                )
                and sglang_commit == expectations["frontends"]["sglang_commit"]
                and model_cfg_sha == expectations["model"]["config_sha256"]
            ),
            "vllm_version": vllm_ver,
            "sglang_version": sglang_ver,
            "sglang_commit": sglang_commit,
        },
        "G2_vllm_three_role_step_realized": {
            "held": len(c1_three_role) >= 1,
            "three_role_step_indices": [s["step_index"] for s in c1_three_role],
        },
        "G3_sglang_three_role_step_realized": {
            "held": len(c3_three_role) >= 1,
            "three_role_step_indices": [s["step_index"] for s in c3_three_role],
        },
        "G4_zero_and_all_sample_steps_realized_in_c1": {
            "held": len(c1_zero_steps) >= 1 and len(c1_all_steps) >= 4,
            "zero_sample_steps": len(c1_zero_steps),
            "all_sample_steps": len(c1_all_steps),
        },
        "G5_all_requests_completed_exact_lengths": {
            "held": (
                c1["served_token_counts"] == expected_three_counts
                and c2["served_token_counts"] == expected_three_counts
                and c3["served_token_counts"] == expected_three_counts
                and c4a["served_token_counts"] == expected_unchunked_counts
                and c4b["served_token_counts"] == expected_unchunked_counts
            ),
        },
    }

    synthetic, refusal_controls = _evaluate_synthetic_reducer_and_refusals(
        int(expectations["step_service_ps"])
    )

    exact_oracle: dict[str, dict[str, Any]] = {}

    #: E1: C1 vLLM mask matches engine outputs & strict-subset preserves scheduled order.
    e1_ok = True
    for s in c1["steps"]:
        grew_set = set(s["framework_grew_ids"])
        if set(s["effective_sampled_set"]) != grew_set:
            e1_ok = False
        n_sched = len(s["scheduled"])
        n_samp = int(s["num_sampled"])
        if 0 < n_samp < n_sched:
            expected_ordered = [
                m["request_id"]
                for m in s["scheduled"]
                if m["request_id"] in grew_set
            ]
            if s["sampled_request_ids"] != expected_ordered:
                e1_ok = False
    exact_oracle["E1_c1_vllm_mask_matches_engine_outputs"] = {
        "passed": e1_ok,
        "steps_checked": len(c1["steps"]),
    }

    #: E2: C1 wire presence iff 0 < num_sampled < len(scheduled).
    e2_ok = all(
        ("sampled_request_ids" in line)
        == (0 < int(line["num_sampled"]) < len(line["scheduled"]))
        for line in raw_lines_by_cell["C1_vllm_three_role_default"]
    )
    exact_oracle["E2_c1_vllm_zero_and_all_sample_omit_wire_field"] = {
        "passed": e2_ok,
        "lines_checked": len(raw_lines_by_cell["C1_vllm_three_role_default"]),
    }

    #: E3: C2 opt-in emits sampled_request_ids on all lines & matches C1 metrics.
    c2_lines = raw_lines_by_cell["C2_vllm_three_role_opt_in"]
    exact_oracle["E3_c2_vllm_opt_in_emits_all_and_matches_c1_metrics"] = {
        "passed": (
            bool(c2_lines)
            and all("sampled_request_ids" in line for line in c2_lines)
            and any(
                line["scheduled"] and line["sampled_request_ids"] == []
                for line in c2_lines
            )
            and c2["core_metrics"] == c1["core_metrics"]
        ),
        "lines_checked": len(c2_lines),
    }

    #: E4: C3 SGLang mask matches scheduler outputs & preserves scheduled order.
    e4_ok = True
    for s in c3["steps"]:
        grew_set = set(s["framework_grew_ids"])
        expected_ordered = [
            m["request_id"]
            for m in s["scheduled"]
            if m["request_id"] in grew_set
        ]
        if set(s["effective_sampled_set"]) != grew_set:
            e4_ok = False
        if s["sampled_request_ids"] != expected_ordered:
            e4_ok = False
    exact_oracle["E4_c3_sglang_mask_matches_scheduler_outputs"] = {
        "passed": e4_ok,
        "steps_checked": len(c3["steps"]),
    }

    #: E5: Cross-framework exact TTFT and TPOT agreement across C1, C2, C3.
    exp_lat = expectations["expected_three_role_latencies_ps"]
    e5_ok = True
    for cell_obj in (c1, c2, c3):
        for rid, target in exp_lat.items():
            cm = cell_obj["core_metrics"][rid]
            hm = cell_obj["htsim_totals"][rid]
            target_tpot = Fraction(int(target["tpot_ps"]), 1)
            cm_tpot = Fraction(int(cm["tpot_numerator"]), int(cm["tpot_denominator"]))
            hm_tpot = Fraction(int(hm["tpot_numerator"]), int(hm["tpot_denominator"]))
            if not (
                cm["token_count"] == hm["token_count"] == int(target["token_count"])
                and cm["ttft_ps"] == hm["ttft_ps"] == hm["ttft_total_ps"] == int(target["ttft_ps"])
                and cm_tpot == hm_tpot == target_tpot
                and hm["decode_total_ps"] == int(target["tpot_ps"]) * (int(target["token_count"]) - 1)
            ):
                e5_ok = False
    exact_oracle["E5_cross_framework_exact_ttft_and_tpot_agreement"] = {
        "passed": e5_ok,
    }

    #: E6: C4a unchunked vLLM omits sampled_request_ids on all non-empty lines.
    c4a_nonempty = [
        line
        for line in raw_lines_by_cell["C4a_vllm_unchunked_all_sample_wire"]
        if line["scheduled"]
    ]
    exact_oracle["E6_c4a_vllm_unchunked_wire_omits_sampled_ids"] = {
        "passed": bool(c4a_nonempty)
        and all(
            line.get("num_sampled") == len(line["scheduled"])
            and "sampled_request_ids" not in line
            for line in c4a_nonempty
        ),
        "nonempty_lines": len(c4a_nonempty),
    }

    #: E7: C4b legacy SGLang wire omits both fields & resolves to full scheduled set.
    c4b_lines = raw_lines_by_cell["C4b_sglang_unchunked_legacy_wire"]
    exact_oracle["E7_c4b_sglang_legacy_wire_omits_both_fields"] = {
        "passed": bool(c4b_lines)
        and all(
            "num_sampled" not in line and "sampled_request_ids" not in line
            for line in c4b_lines
        )
        and all(
            set(s["effective_sampled_set"])
            == {m["request_id"] for m in s["scheduled"]}
            for s in c4b["steps"]
        ),
        "lines_checked": len(c4b_lines),
    }

    #: E8: JSON wire roundtrip across all 5 cells.
    exact_oracle["E8_json_wire_roundtrip_preserves_all_five_cells"] = {
        "passed": all(roundtrip_equal.values()) and len(roundtrip_equal) == 5,
        "cells": roundtrip_equal,
    }

    exact_oracle["E9_reducer_decode_only_unique_inference_preserved"] = synthetic["E9"]
    exact_oracle["E10_reducer_zero_sample_wire_record_preserved"] = synthetic["E10"]
    exact_oracle["E11_reducer_all_sample_and_legacy_wire_records_preserved"] = (
        synthetic["E11"]
    )

    fixture_bytes = NO_REPLAY_FIXTURE_PATH.read_bytes().replace(b"\r\n", b"\n")
    fixture_records = step_records_from_jsonl(NO_REPLAY_FIXTURE_PATH)
    fixture_lines = [
        json.loads(line)
        for line in fixture_bytes.decode("utf-8").splitlines()
        if line.strip()
    ]
    exact_oracle["E12_committed_no_replay_fixture_unchanged"] = {
        "passed": (
            _sha256_bytes(fixture_bytes) == EXPECTED_NO_REPLAY_SHA256
            and step_records_to_json(fixture_records) == fixture_lines
        ),
    }

    #: Behavioral relations (2 families, 4 instances).
    behavioral_instances: dict[str, dict[str, Any]] = {}
    for label, cell_obj, three_steps in (
        ("c1_vllm", c1, c1_three_role),
        ("c3_sglang", c3, c3_three_role),
    ):
        ttft_diff = (
            cell_obj["core_metrics"]["p_chunk"]["ttft_ps"]
            - cell_obj["core_metrics"]["p_done"]["ttft_ps"]
        )
        behavioral_instances[
            f"B1_{label}_chunked_prefill_defers_ttft"
        ] = {
            "family": "B1_chunked_prefill_defers_ttft_beyond_completed_cohort_peer",
            "passed": ttft_diff == 2 * int(expectations["step_service_ps"]),
            "ttft_p_chunk_ps": cell_obj["core_metrics"]["p_chunk"]["ttft_ps"],
            "ttft_p_done_ps": cell_obj["core_metrics"]["p_done"]["ttft_ps"],
            "ttft_delta_ps": ttft_diff,
        }
        mixed_step = three_steps[0] if three_steps else None
        cum = mixed_step["cumulative_tokens_after"] if mixed_step else {}
        behavioral_instances[
            f"B2_{label}_three_role_step_token_progression"
        ] = {
            "family": "B2_strict_subset_step_advances_decode_without_spurious_token",
            "passed": (
                mixed_step is not None
                and cum.get("d0") == 3
                and cum.get("p_done") == 1
                and cum.get("p_chunk") == 0
            ),
            "step_index": None if mixed_step is None else mixed_step["step_index"],
            "cumulative_tokens_after": cum,
        }

    denoms = expectations["denominators"]
    if len(fatal_guards) != denoms["fatal_guards"]:
        raise AssertionError("fatal guard denominator mismatch")
    if len(exact_oracle) != denoms["exact_oracle_rows"]:
        raise AssertionError("exact-oracle denominator mismatch")
    if len(behavioral_instances) != denoms["behavioral_instances"]:
        raise AssertionError("behavioral denominator mismatch")
    if len(refusal_controls) != denoms["refusal_controls"]:
        raise AssertionError("refusal denominator mismatch")

    violated = [k for k, v in fatal_guards.items() if not v["held"]]
    exact_passed = sum(1 for v in exact_oracle.values() if v["passed"])
    beh_passed = sum(1 for v in behavioral_instances.values() if v["passed"])
    ref_passed = sum(1 for v in refusal_controls.values() if v["passed"])

    if violated:
        verdict = "VOID"
    elif (
        exact_passed == len(exact_oracle)
        and beh_passed == len(behavioral_instances)
        and ref_passed == len(refusal_controls)
    ):
        verdict = "PASS"
    else:
        verdict = "FAIL"

    return {
        "schema": "simllm-strict-subset-sampled-ids-results-v1",
        "task_id": "CORE-17",
        "verdict": verdict,
        "void": bool(violated),
        "freeze_commit": FREEZE_COMMIT,
        "expectations_sha256": EXPECTED_EXPECTATIONS_SHA256,
        "frontends_observed": {
            "vllm_version": vllm_ver,
            "sglang_version": sglang_ver,
            "sglang_commit": sglang_commit,
        },
        "evidence_classes": {
            "fatal_guards": {
                "held": len(fatal_guards) - len(violated),
                "total": len(fatal_guards),
                "violated": violated,
                "rows": fatal_guards,
            },
            "exact_oracle": {
                "passed": exact_passed,
                "total": len(exact_oracle),
                "rows": exact_oracle,
            },
            "behavioral": {
                "passed": beh_passed,
                "total": len(behavioral_instances),
                "families": denoms["behavioral_families"],
                "rows": behavioral_instances,
            },
            "refusal_controls": {
                "passed": ref_passed,
                "total": len(refusal_controls),
                "rows": refusal_controls,
            },
        },
        "cells": cells,
    }


def _run_child_cell(args: argparse.Namespace, spec: dict[str, Any]) -> None:
    python_bin = (
        args.vllm_python if spec["framework"] == "vllm" else args.sglang_python
    )
    cmd = [
        str(python_bin),
        str(Path(__file__).resolve()),
        "--cache-dir",
        str(args.cache_dir),
        "--vllm-python",
        str(args.vllm_python),
        "--sglang-python",
        str(args.sglang_python),
        "--run-dir",
        str(args.run_dir),
        "--internal",
        f"cell:{spec['cell_id']}",
    ]
    if args.sglang_source is not None:
        cmd += ["--sglang-source", str(args.sglang_source)]
    completed = subprocess.run(cmd, check=False, env=os.environ.copy())
    if completed.returncode != 0:
        raise SystemExit(
            f"child cell {spec['cell_id']} failed with exit code {completed.returncode}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ["HF_HOME"]) if os.environ.get("HF_HOME") else None,
        required=not bool(os.environ.get("HF_HOME")),
    )
    parser.add_argument(
        "--vllm-python",
        type=Path,
        default=(
            Path(os.environ["SIMLLM_VLLM_PYTHON"])
            if os.environ.get("SIMLLM_VLLM_PYTHON")
            else None
        ),
        required=not bool(os.environ.get("SIMLLM_VLLM_PYTHON")),
    )
    parser.add_argument(
        "--sglang-python",
        type=Path,
        default=(
            Path(os.environ["SIMLLM_SGLANG_PYTHON"])
            if os.environ.get("SIMLLM_SGLANG_PYTHON")
            else None
        ),
        required=not bool(os.environ.get("SIMLLM_SGLANG_PYTHON")),
    )
    parser.add_argument(
        "--sglang-source",
        type=Path,
        default=(
            Path(os.environ["SIMLLM_SGLANG_SOURCE"])
            if os.environ.get("SIMLLM_SGLANG_SOURCE")
            else None
        ),
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--internal", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    expectations = check_only(args)
    if args.check_only:
        print(f"check-only ok: freeze_commit={FREEZE_COMMIT}")
        return
    if args.internal and args.internal.startswith("cell:"):
        cid = args.internal.removeprefix("cell:")
        by_id = {c["cell_id"]: c for c in expectations["cells"]}
        spec = by_id[cid]
        if spec["framework"] == "vllm":
            _run_vllm_cell(args, expectations, spec)
        else:
            _run_sglang_cell(args, expectations, spec)
        return
    args.run_dir.mkdir(parents=True, exist_ok=False)
    for spec in expectations["cells"]:
        _run_child_cell(args, spec)
    results = _score(args, expectations)
    (args.run_dir / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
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
