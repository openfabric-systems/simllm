"""Run one cell in a live SGLang engine and write down what its KV cache did.

    python engine_arm.py JOB.json

The scheduler, its radix tree and its allocator are SGLang's own. Its worker is the simulated
one, whose clock is virtual, so a request is sent at its time on that clock. This program does
not know what the study expects of a cell. It has to run in an environment with SGLang, one
process for each cell, because SGLang keeps its parallel state for a whole process.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import kv_rows
import predict
from witness import Witness

POOL = "sglang-kv"
DTYPE = "bfloat16"
#: a simulated engine in this process, offline
SETTINGS = {
    "CUDA_VISIBLE_DEVICES": "",
    "HF_HUB_OFFLINE": "1",
    "OMP_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "TORCHDYNAMO_DISABLE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}


# The engine


def engine_identity(names: list[str]) -> dict[str, Any]:
    """Return the version of SGLang and the digests of the sources that the study rests on."""

    import sglang

    root = Path(sglang.__file__).parent / "srt"
    return {
        "version": sglang.__version__,
        "sources_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names
        },
    }


def load_packages(job: dict[str, Any]) -> None:
    """Import simllm from the packages of the job, and give SGLang the simulated worker."""

    sys.path.insert(0, job["packages"])
    logging.disable(logging.WARNING)
    import torch

    torch.set_num_threads(1)
    import simllm
    from simllm.adapters.sglang import install

    if not Path(simllm.__file__).is_relative_to(job["packages"]):
        raise RuntimeError(f"simllm comes from {simllm.__file__}")
    install()


def build_engine(job: dict[str, Any], sink: Any, **config: Any) -> tuple[Any, Any, Any]:
    """Return a scheduler with the settings of the cell, the pump that steps it, and its worker."""

    from simllm.adapters.sglang.pump import SglangSchedulerPump, build_in_process_scheduler
    from simllm.adapters.sglang.worker import SimWorkerConfig, configure, latest_worker

    settings = job["cell"]["engine"]
    configure(
        step_sink=sink,
        config=SimWorkerConfig(
            gpu=job["cell"]["gpu"], token_id=predict.vllm.SAMPLED_TOKEN, **config
        ),
    )
    # the old packages do not know this option, and no cell with them needs it
    without_tree = {} if settings["radix_cache"] else {"disable_radix_cache": True}
    scheduler = build_in_process_scheduler(
        model_path=job["model"],
        device="cpu",
        dtype=DTYPE,
        page_size=settings["page_tokens"],
        context_length=settings["context_length"],
        max_total_tokens=settings["pool_tokens"],
        max_prefill_tokens=settings["max_prefill_tokens"],
        max_running_requests=settings["max_requests"],
        chunked_prefill_size=settings["chunk_tokens"] or -1,
        enable_mixed_chunk=settings["mixed_chunk"],
        **without_tree,
    )
    return scheduler, SglangSchedulerPump(scheduler), latest_worker()


def play(pump: Any, clock: Any, requests: list[dict], arrived: Callable[[str, int], None]) -> None:
    """Send every request at its time. An idle engine waits for the next arrival."""

    from simllm.adapters.sglang.pump import tokenized_generate_request

    order = {item["name"]: index for index, item in enumerate(requests)}
    later = [dict(item) for item in requests]
    while True:
        due = [item for item in later if item.get("at_ps", clock.now_ps + 1) <= clock.now_ps]
        due.sort(key=lambda item: (item["at_ps"], order[item["name"]]))
        for item in due:
            later.remove(item)
            arrived(item["name"], item["at_ps"])
        pump.submit(
            [
                tokenized_generate_request(
                    request_id=item["name"],
                    input_token_ids=predict.vllm.prompt_tokens(item["prompt"]),
                    max_new_tokens=item["outputs"],
                )
                for item in due
            ]
        )
        if pump.has_unfinished_requests:
            ended = {completion.request_id for completion in pump.step().completions}
            for item in later:
                if item.get("after") in ended:
                    item["at_ps"] = clock.now_ps + item["think_ps"]
            continue
        # SGLang notices that it has nothing to do, and forgets what it knew of the outputs
        pump.step()
        if not later:
            return
        clock.advance_to(min(item["at_ps"] for item in later if "at_ps" in item))


class OwnCounters:
    """Add up what SGLang counts of its prefill batches and its evictions."""

    def __init__(self) -> None:
        self.hits, self.prefilled = [0, 0], [0, 0]
        self.evicted_nodes = self.evicted_tokens = 0
        #: each batch keeps its statistics as long as it lives
        self.seen: dict[int, Any] = {}

    def patches(self) -> list[Any]:
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        run_batch, evict = Scheduler.run_batch, UnifiedRadixCache._evict_device_leaf

        def seen_batch(scheduler: Any, batch: Any, *args: Any, **named: Any) -> Any:
            told = batch.prefill_stats
            if told is not None and id(told) not in self.seen:
                self.seen[id(told)] = told
                hits, tokens = told.log_hit_tokens, told.log_input_tokens
                again = told.reprocessed_log_hit_tokens, told.reprocessed_log_input_tokens
                for total, count, part in (
                    (self.hits, hits, again[0]), (self.prefilled, tokens, again[1])
                ):
                    total[0] += count - part
                    total[1] += part
            return run_batch(scheduler, batch, *args, **named)

        def seen_evict(tree: Any, *args: Any) -> Any:
            self.evicted_nodes += 1
            return evict(tree, *args)

        return [
            mock.patch.object(Scheduler, "run_batch", seen_batch),
            mock.patch.object(UnifiedRadixCache, "_evict_device_leaf", seen_evict),
        ]

    # the two methods that the tree calls of its collector of metrics

    def observe_eviction_duration(self, seconds: float) -> None:
        del seconds

    def increment_eviction_num_tokens(self, tokens: int) -> None:
        self.evicted_tokens += tokens

    def answer(self, requests: list[dict], completions: list[Any]) -> dict[str, Any]:
        told = {one.request_id: one for one in completions}
        answers = [told[item["name"]] for item in requests]
        return {
            "hit_tokens": self.hits,
            "prefill_tokens": self.prefilled,
            "evicted_nodes": self.evicted_nodes,
            "evicted_tokens": self.evicted_tokens,
            "requests_sha256": predict.digest(
                (one.request_id, one.cached_token_count, one.retraction_count) for one in answers
            ),
        }


# The step sink


class Stopwatch:
    """Tell which parts of the program take how much of this thread's processor time."""

    def __init__(self) -> None:
        self.spent_ns: Counter[str] = Counter()
        self.inside = ["engine"]
        self.since = time.thread_time_ns()

    def charge(self) -> None:
        now = time.thread_time_ns()
        self.spent_ns[self.inside[-1]] += now - self.since
        self.since = now

    def around(self, part: str, function: Callable[..., Any]) -> Callable[..., Any]:
        """Return the same function. Its time counts for its own part and for no other."""

        def timed(*args: Any, **named: Any) -> Any:
            self.charge()
            self.inside.append(part)
            try:
                return function(*args, **named)
            finally:
                self.charge()
                self.inside.pop()

        return timed

    def around_the_observer(self, sink: type) -> list[Any]:
        """Return the changes that tell the observer, the step sink and the engine apart."""

        from simllm.adapters.sglang import kv_stream, layer_kv

        put_around, observer = kv_stream.put_around, layer_kv.LayerKvObserver

        def timed(owner: Any, name: str, hook: Callable[..., Any]) -> None:
            setattr(owner, name, self.around("engine", getattr(owner, name)))
            put_around(owner, name, self.around("observer", hook))

        return [
            mock.patch.object(kv_stream, "put_around", timed),
            mock.patch.object(layer_kv, "put_around", timed),
            *(
                mock.patch.object(observer, name, self.around("observer", getattr(observer, name)))
                for name in ("observe", "check_pool")
            ),
            mock.patch.object(sink, "__call__", self.around("sink", sink.__call__)),
        ]


def step_sink(job: dict[str, Any]) -> Any:
    """Return the sink of a cell. It serves the KV cache and keeps statistics of it."""

    from simllm.backends.device_step_sink import DeviceRuntimeStepSink
    from simllm.backends.step_lowerer import SerialStepLowererConfig
    from simllm.compute import GPU_ENVELOPES, ModelDims
    from simllm.core import CoarseDeviceProfile, CoarseDeviceRuntime, KvPoolSpec, KvStatistics

    cell, model = job["cell"], job["model_config"]
    settings, heads = cell["engine"], model["num_attention_heads"]
    dims = ModelDims(
        num_layers=model["num_hidden_layers"],
        hidden_size=model["hidden_size"],
        intermediate_size=model["intermediate_size"],
        num_heads=heads,
        num_kv_heads=model["num_key_value_heads"],
        head_size=model.get("head_dim") or model["hidden_size"] // heads,
        vocab_size=model["vocab_size"],
        dtype_bytes=2,
    )
    size, rate = settings["page_tokens"], job["gpu"]["kv_rate_bps"]
    of_a_token = 2 * dims.num_kv_heads * dims.head_size * dims.dtype_bytes * dims.num_layers
    pool = KvPoolSpec(
        pool_id=POOL,
        block_bytes=size * of_a_token,
        block_tokens=size,
        capacity_blocks=settings["pool_tokens"] // size,
        num_layers=dims.num_layers,
    )
    return DeviceRuntimeStepSink(
        SerialStepLowererConfig(
            dims=dims, gpu=GPU_ENVELOPES[cell["gpu"]], tp_ranks=(0,), kv_service_rate_bps=rate
        ),
        runtime=CoarseDeviceRuntime(CoarseDeviceProfile(hbm_rate_bps=rate), kv_pools=(pool,)),
        kv_statistics=KvStatistics(pool),
    )


def sink_without_a_pool(job: dict[str, Any]) -> Callable[[Any], Any]:
    """Return a sink that gives each step the time of the frozen formula and sees no KV cache."""

    from simllm.core import StepResult

    clockwork = predict.vllm.Clockwork(job["model_config"], job["gpu"], job["gpu"]["kv_rate_bps"])

    def sink(record: Any) -> Any:
        rows = [
            (item.context_length - item.num_new_tokens, item.num_new_tokens)
            for item in record.scheduled
        ]
        took = clockwork.step_ps(rows, record.num_sampled)
        return StepResult(
            step_index=record.step_index,
            step_latency_ps=took,
            completed_at_ps=record.virtual_time_ps + took,
        )

    return sink


class Watch:
    """Look at the KV operations of every step on their way from the sink to its runtime."""

    def __init__(
        self, sink: Any, stopwatch: Stopwatch, witness: Witness, keep_steps: bool
    ) -> None:
        self.sink, self.witness, self.keep_steps = sink, witness, keep_steps
        self.layers = sink.kv_pool.num_layers
        #: the rows of :mod:`kv_rows`, those of the accesses for one layer
        self.operations: list[tuple] = []
        self.accesses: list[tuple] = []
        self.pages: list[tuple[int, int]] = []
        #: the operations themselves with their names, if the job wants to keep them
        self.steps: list[list[tuple[str, Any]]] = []
        self.steps_whose_layers_differ: list[int] = []
        self.misnamed: list[str] = []
        self.record: Any = None
        self.lower = sink.lowerer.lower
        self.execute = stopwatch.around("sink", sink.runtime.execute)
        sink.lowerer.lower = self.seen_lower
        sink.runtime.execute = stopwatch.around("study", self.seen_execute)

    def seen_lower(self, record: Any, observations: Any = None) -> Any:
        self.record = record
        return self.lower(record, observations)

    def seen_execute(self, graph: Any) -> Any:
        from simllm.core import KvCacheWork

        items = [item for item in graph.operations if isinstance(item.work, KvCacheWork)]
        works, step = [item.work for item in items], self.record.step_index
        self.look_at_names(items)
        rows = kv_rows.of_the_pool(works)
        self.operations += rows
        self.witness.see(rows)
        accesses, same = kv_rows.of_one_layer(
            kv_rows.of_the_layers(works, step), self.layers if self.record.scheduled else 0
        )
        self.accesses += accesses
        if not same:
            self.steps_whose_layers_differ.append(step)
        if self.keep_steps:
            self.steps.append([(item.operation_id, item.work) for item in items])
        result = self.execute(graph)
        if self.record.scheduled:
            self.pages.append(self.sink.kv_blocks())
        return result

    def look_at_names(self, items: list[Any]) -> None:
        """Every operation has to say where it belongs."""

        from simllm.core import KvCacheAction

        for item in items:
            work, told = item.work, item.correlation
            step = self.record.step_index if work.layer is not None else work.placement_epoch - 1
            if (
                (work.pool_id, work.dtype) != (POOL, DTYPE)
                or (work.request_id is None) != (work.action is KvCacheAction.EVICT)
                or told is None
                or told.request_ids != (() if work.request_id is None else (work.request_id,))
                or (told.batch_id, told.layer) != (f"step-{step}", work.layer)
            ):
                self.misnamed.append(item.operation_id)

    def answer(self) -> dict[str, Any]:
        digest = predict.digest
        return {
            "pool_sha256": digest(self.pages),
            "operations": predict.counted(self),
            "operations_sha256": digest(self.operations),
            "computed_twice": sum(
                end - start
                for _, action, _, _, start, end, _, cause in self.operations
                if (action, cause) == ("free", "duplicate-discard")
            ),
            "accesses_sha256": digest(self.accesses),
            "steps_whose_layers_differ": self.steps_whose_layers_differ,
            "misnamed_operations": self.misnamed[:10],
            "side_by_side": {
                "same_stream": digest(predict.in_one_order(self.operations)),
                "same_requests": digest(predict.by_request(self.operations, self.accesses)),
            },
        }


def stream_to_json(steps: list[list[tuple[str, Any]]]) -> list[list[Any]]:
    """Return the KV operations of every step for a program that has other packages."""

    def plain(value: Any) -> Any:
        return getattr(value, "value", value)

    return [
        [
            (name, {item.name: plain(getattr(work, item.name)) for item in fields(work)})
            for name, work in step
        ]
        for step in steps
    ]


# The runs


def run(job: dict[str, Any], out: Path) -> dict[str, Any]:
    """Run a cell with the KV service, the witness and SGLang's own counters."""

    load_packages(job)
    settings = job["cell"]["engine"]
    stopwatch, counters = Stopwatch(), OwnCounters()
    witness = Witness(settings["page_tokens"], settings["pool_tokens"])
    sink = step_sink(job)
    changes = [
        *witness.patches(), *counters.patches(), *stopwatch.around_the_observer(type(sink))
    ]
    for change in changes:
        change.start()
    watch = Watch(sink, stopwatch, witness, job["keep_stream"])
    requests = predict.expand(job["cell"]["workload"], job["gaps"])
    scheduler, pump, worker = build_engine(job, sink, kv_service="per-layer")
    scheduler.tree_cache.metrics_collector = counters
    play(pump, worker.clock, requests, sink.kv_statistics.arrive)
    answer = what_the_worker_did(worker)
    # the last requests give their slots back after the last step
    worker.drain()
    stopwatch.charge()
    for change in changes:
        change.stop()
    if watch.steps:
        stream = {"pool": asdict(sink.kv_pool), "steps": stream_to_json(watch.steps)}
        (out / "stream.json").write_text(json.dumps(stream), encoding="utf-8")
    from simllm.core import kv_statistics_to_json

    return {
        **answer,
        **watch.answer(),
        "statistics": kv_statistics_to_json(sink.kv_statistics.report()),
        "engine": counters.answer(requests, pump.completions),
        "witness": witness.answer(),
        "processor_ns": dict(stopwatch.spent_ns),
    }


def what_the_worker_did(worker: Any) -> dict[str, Any]:
    records, results = worker.step_records, worker.step_results
    schedule = [
        (
            index,
            record.virtual_time_ps,
            item.request_id,
            item.context_length - item.num_new_tokens,
            item.num_new_tokens,
        )
        for index, record in enumerate(records)
        for item in record.scheduled
    ]
    times = [
        (record.virtual_time_ps, result.completed_at_ps)
        for record, result in zip(records, results, strict=True)
    ]
    return {
        "steps": len(records),
        "schedule_sha256": predict.digest(schedule),
        "times_sha256": predict.digest(times),
    }


def run_beside_the_older_observer(job: dict[str, Any], out: Path) -> dict[str, Any]:
    """Run a cell under ``SIMLLM_SGLANG_ORACLE_CAPTURE``, with the KV service or without it."""

    oracle_log, step_records = out / "oracle.jsonl", out / "records.jsonl"
    os.environ["SIMLLM_SGLANG_ORACLE_LOG"] = str(oracle_log)
    load_packages(job)
    from sglang.srt.plugins.hook_registry import HookRegistry

    from simllm.adapters.sglang.oracle import register_oracle_hooks

    # its first row has the number of the process, so that this one is the same in every run
    with mock.patch.object(os, "getpid", lambda: 1):
        register_oracle_hooks()
    HookRegistry.apply_hooks()
    config = {"step_records_path": str(step_records)}
    if job["kv_service"]:
        sink = step_sink(job)
        config["kv_service"], arrived = "per-layer", sink.kv_statistics.arrive
    else:
        sink, arrived = sink_without_a_pool(job), lambda name, at_ps: None
    _, pump, worker = build_engine(job, sink, **config)
    play(pump, worker.clock, predict.expand(job["cell"]["workload"], job["gaps"]), arrived)
    answers = [
        (
            one.request_id,
            one.finish_reason,
            one.output_token_count,
            one.cached_token_count,
            one.retraction_count,
            pump.output_token_ids(one.request_id),
        )
        for one in pump.completions
    ]
    rows = oracle_log.read_bytes()
    answer = {
        **what_the_worker_did(worker),
        "records_sha256": hashlib.sha256(step_records.read_bytes()).hexdigest(),
        "answers_sha256": predict.digest(answers),
        "oracle_sha256": hashlib.sha256(rows).hexdigest(),
        "oracle_rows": rows.count(b"\n"),
    }
    step_records.unlink()
    oracle_log.unlink()
    return answer


def main() -> None:
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(job["out"])
    os.environ.update(SETTINGS)
    answer = (run_beside_the_older_observer if job["older_observer"] else run)(job, out)
    answer["identity"] = engine_identity(job["engine_sources"])
    (out / "answer.json").write_text(
        json.dumps(answer, indent=1, sort_keys=True), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
