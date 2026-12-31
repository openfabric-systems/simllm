"""Run one cell in a live vLLM engine and write down what its KV cache did.

    python engine_arm.py JOB.json

The engine is vLLM's own. Its worker is ``SimWorker``, whose clock is virtual, so a request
is sent at its time on that clock. vLLM measures its requests and its KV cache itself
(``--kv-cache-metrics``); this program lets it read the same clock and keeps its measurements
beside ours. It has to run in an environment with vLLM 0.27.1.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import predict

POOL = "vllm-kv"
#: a simulated engine in this process, offline, that keeps the names of its requests
SETTINGS = {
    "CUDA_VISIBLE_DEVICES": "",
    "HF_HUB_OFFLINE": "1",
    "SIMLLM_VLLM_MODE": "virtual",
    "SIMLLM_VLLM_ORACLE_CAPTURE": "1",
    "SIMLLM_VLLM_ORACLE_KV_DETAIL": "v3",
    "SIMLLM_VLLM_ORACLE_SCOPE": "kv",
    "SIMLLM_VLLM_WORKER_MODE": "skeleton",
    "TOKENIZERS_PARALLELISM": "false",
    "TORCHDYNAMO_DISABLE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "VLLM_DISABLE_REQUEST_ID_RANDOMIZATION": "1",
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_LOGGING_LEVEL": "ERROR",
    "VLLM_NO_USAGE_STATS": "1",
    "VLLM_PLUGINS": "",
    "VLLM_TARGET_DEVICE": "cpu",
    "VLLM_USE_V2_MODEL_RUNNER": "0",
}


def engine_options(job: dict[str, Any]) -> dict[str, Any]:
    engine = job["cell"]["engine"]
    return {
        "model": job["model"],
        "worker_cls": "simllm.adapters.vllm.SimWorker",
        "skip_tokenizer_init": True,
        "enforce_eager": True,
        "dtype": "bfloat16",
        "max_model_len": engine["max_model_len"],
        "max_num_seqs": engine["max_requests"],
        "max_num_batched_tokens": engine["budget"],
        "block_size": engine["block_tokens"],
        "num_gpu_blocks_override": engine["num_blocks"],
        "enable_prefix_caching": engine["prefix_caching"],
        "enable_chunked_prefill": engine["chunked"],
        "long_prefill_token_threshold": engine["long_prefill_threshold"],
        "async_scheduling": False,
        "disable_log_stats": False,
        "kv_cache_metrics": True,
        "kv_cache_metrics_sample": 1.0,
    }


def engine_identity(names: list[str]) -> dict[str, Any]:
    """Return the version of vLLM and the digests of the sources that the study rests on."""

    import vllm

    root = Path(vllm.__file__).parent
    return {
        "version": vllm.__version__.split("+")[0],
        "sources_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names
        },
    }


def play(llm: Any, requests: list[dict], clock: Any, arrived: Callable[[str, int], None]) -> None:
    """Send every request at its time. An idle engine waits for the next arrival."""

    from vllm import SamplingParams

    engine = llm.llm_engine
    order = {item["name"]: index for index, item in enumerate(requests)}
    later = [dict(item) for item in requests]
    while True:
        due = [item for item in later if item.get("at_ps", clock.now_ps + 1) <= clock.now_ps]
        for item in sorted(due, key=lambda item: (item["at_ps"], order[item["name"]])):
            later.remove(item)
            arrived(item["name"], item["at_ps"])
            engine.add_request(
                item["name"],
                {"prompt_token_ids": predict.prompt_tokens(item["prompt"])},
                SamplingParams(
                    temperature=0.0,
                    max_tokens=item["outputs"],
                    ignore_eos=True,
                    detokenize=False,
                ),
                arrival_time=EngineMetrics.second(item["at_ps"]),
            )
        if engine.has_unfinished_requests():
            ended = {output.request_id for output in engine.step() if output.finished}
            for item in later:
                if item.get("after") in ended:
                    item["at_ps"] = clock.now_ps + item["think_ps"]
        elif later:
            clock.advance_to(min(item["at_ps"] for item in later if "at_ps" in item))
        else:
            break
    # the scheduler names the last finished requests in a step without work
    engine.step()


class EngineMetrics:
    """Keep what vLLM measures of its own requests and KV cache, on the virtual clock."""

    def __init__(self) -> None:
        self.iterations: list[Any] = []
        self.events: list[tuple[int, int, list[int]]] = []
        self.cached: list[bool] = []
        self.admissions: list[tuple[str, int, int, bool]] = []
        self.used_blocks: list[int] = []

    @staticmethod
    def second(at_ps: int) -> float:
        """Return a time in the unit of vLLM's request statistics, which here is a picosecond.

        vLLM takes a zero for a time that it does not know yet, so the clock starts later.
        """

        return float(at_ps + 10**12)

    def watch(self, clock: Any) -> list[Any]:
        """Return the changes that let this object see everything."""

        from vllm.v1 import engine
        from vllm.v1.core import kv_cache_metrics
        from vllm.v1.core.block_pool import BlockPool
        from vllm.v1.core.kv_cache_manager import KVCacheManager
        from vllm.v1.core.sched import scheduler as scheduling
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm.v1.engine import llm_engine
        from vllm.v1.metrics import stats as request_stats

        evict = BlockPool._maybe_evict_cached_block
        record = KVCacheManager.record_prefix_cache_stats
        make_stats = Scheduler.make_stats

        def seen_evict(pool: Any, block: Any) -> bool:
            measured = block.block_id in pool.metrics_collector.block_metrics
            was_cached = evict(pool, block)
            if measured:
                self.cached.append(was_cached)
            return was_cached

        def seen_record(manager: Any, request: Any, num_hits: int) -> None:
            self.admissions.append(
                (request.request_id, request.num_tokens, num_hits, request.num_preemptions > 0)
            )
            record(manager, request, num_hits)

        def seen_stats(scheduler: Any, *args: Any, **named: Any) -> Any:
            stats = make_stats(scheduler, *args, **named)
            for event in stats.kv_cache_eviction_events:
                spans = (event.lifetime_seconds, event.idle_seconds, *event.reuse_gaps_seconds)
                lifetime, idle, *gaps = (round(span * 1e9) for span in spans)
                self.events.append((lifetime, idle, gaps))
            total = scheduler.kv_cache_manager.block_pool.num_gpu_blocks - 1
            self.used_blocks.append(round(stats.kv_cache_usage * total))
            return stats

        iteration_stats = llm_engine.IterationStats

        def seen_iteration() -> Any:
            self.iterations.append(iteration_stats())
            return self.iterations[-1]

        def now() -> float:
            return self.second(clock.now_ps)

        # the collector of the evictions counts in nanoseconds, here in picoseconds
        ticks = SimpleNamespace(monotonic_ns=lambda: clock.now_ps, monotonic=now, time=now)
        return [
            *(
                mock.patch.object(module, "time", ticks)
                for module in (kv_cache_metrics, request_stats, engine, scheduling)
            ),
            mock.patch.object(llm_engine, "IterationStats", seen_iteration),
            mock.patch.object(BlockPool, "_maybe_evict_cached_block", seen_evict),
            mock.patch.object(KVCacheManager, "record_prefix_cache_stats", seen_record),
            mock.patch.object(Scheduler, "make_stats", seen_stats),
        ]

    def answer(self, steps: int) -> dict[str, Any]:
        admitted = {False: [0, 0, 0], True: [0, 0, 0]}
        for _, tokens, hits, preempted in self.admissions:
            for index, value in enumerate((1, tokens, hits)):
                admitted[preempted][index] += value
        events = [(*event, cached) for event, cached in zip(self.events, self.cached, strict=True)]
        evicted = [event for event in events if event[-1]]
        finished = [item for step in self.iterations for item in step.finished_requests]
        latencies = {
            "eviction_lifetime_ps": [lifetime for lifetime, *_ in evicted],
            "eviction_idle_ps": [idle for _, idle, *_ in evicted],
            "ttft_ps": [
                round(value) for step in self.iterations for value in step.time_to_first_tokens_iter
            ],
            "inter_token_ps": [
                round(gap) for step in self.iterations for gap in step.inter_token_latencies_iter
            ],
            "tpot_ps": [
                Fraction(round(item.decode_time), item.num_generation_tokens - 1)
                for item in finished
                if item.num_generation_tokens > 1
            ],
        }
        return {
            "measured": {
                "evicted_blocks": len(evicted),
                "preemptions": sum(step.num_preempted_reqs for step in self.iterations),
                **{name: predict.spelled(predict.tail(row)) for name, row in latencies.items()},
            },
            "eviction_events": len(events),
            "events_of_blocks_never_cached": self.cached.count(False),
            "eviction_events_sha256": predict.digest(events),
            "admitted": admitted[False],
            "admitted_after_preemption": admitted[True],
            "used_blocks_sha256": predict.digest([used] for used in self.used_blocks[:steps]),
        }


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


def kv_statistics(pool: Any, stopwatch: Stopwatch) -> tuple[Any, Any]:
    """Return two statistics of a pool: one for the sink, and one that sees no epochs.

    The first one passes everything on to the second one.
    """

    from simllm.core import KvStatistics

    told, blind = KvStatistics(pool), KvStatistics(pool)
    collect = stopwatch.around("statistics", tuple)
    for name in ("arrive", "refuse", "step"):
        ours, others = stopwatch.around("statistics", getattr(told, name)), getattr(blind, name)

        def both(*args: Any, ours: Any = ours, others: Any = others, **named: Any) -> None:
            if named:  # a step, whose operations come one by one
                works, *args = args
                works = collect(works)
                ours(works, *args, **named)
                others((replace(work, placement_epoch=0) for work in works), *args, **named)
            else:
                ours(*args)
                others(*args)

        setattr(told, name, stopwatch.around("study", both))
    return told, blind


def step_sink(job: dict[str, Any], stopwatch: Stopwatch) -> tuple[Any, tuple[Any, Any] | None]:
    """Return the sink of a cell and its two KV statistics, if the job asks for them."""

    from simllm.backends.device_step_sink import DeviceRuntimeStepSink
    from simllm.backends.step_lowerer import SerialStepLowererConfig
    from simllm.compute import GPU_ENVELOPES, ModelDims
    from simllm.core import CoarseDeviceProfile, CoarseDeviceRuntime, KvPoolSpec

    cell, model = job["cell"], job["model_config"]
    engine = cell["engine"]
    heads = model["num_attention_heads"]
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
    rate = job["kv_rate_bps"]
    pool = KvPoolSpec(
        pool_id=POOL,
        block_bytes=engine["block_tokens"]
        * 2
        * dims.num_kv_heads
        * dims.head_size
        * dims.dtype_bytes
        * dims.num_layers,
        block_tokens=engine["block_tokens"],
        capacity_blocks=engine["num_blocks"] - 1,
        num_layers=dims.num_layers,
    )
    statistics = kv_statistics(pool, stopwatch) if job["statistics"] else None
    named = {} if statistics is None else {"kv_statistics": statistics[0]}
    sink = DeviceRuntimeStepSink(
        SerialStepLowererConfig(
            dims=dims, gpu=GPU_ENVELOPES[cell["gpu"]], tp_ranks=(0,), kv_service_rate_bps=rate
        ),
        runtime=CoarseDeviceRuntime(CoarseDeviceProfile(hbm_rate_bps=rate), kv_pools=(pool,)),
        **named,
    )
    return sink, statistics


def mutations(operations: list[tuple[str, Any]]) -> dict[str, list[tuple[str, Any]]]:
    """Return the KV operations of a step with a preemption, each time with one change."""

    from simllm.core import KvCacheAction

    def first(action: Any, start: int = 0, request: str | None = None) -> int:
        return next(
            index
            for index, (_, work) in enumerate(operations)
            if index >= start and work.action is action and request in (None, work.request_id)
        )

    at = first(KvCacheAction.RECOMPUTE)
    before, (name, lost), after = operations[:at], operations[at], operations[at + 1 :]
    release = first(KvCacheAction.RELEASE, request=lost.request_id)
    other = operations[first(KvCacheAction.WRITE, at)][1]

    def changed(**changes: Any) -> list[tuple[str, Any]]:
        return [*before, (name, replace(lost, **changes)), *after]

    return {
        "a recompute of one token less than its request had": changed(
            token_end=lost.token_end - 1
        ),
        "a recompute of one token more than its request had": changed(
            token_end=lost.token_end + 1
        ),
        "a recompute before its request gives its blocks back": [
            *before[:release],
            (name, lost),
            *before[release:],
            *after,
        ],
        "a recompute of a request that kept its blocks": changed(
            request_id=other.request_id, token_end=other.token_start
        ),
        "a recompute that comes twice": [*before, (name, lost), (f"{name}-again", lost), *after],
    }


class Watch:
    """Look at every step that the runtime executes."""

    def __init__(self, sink: Any, stopwatch: Stopwatch, mutate: bool) -> None:
        self.sink = sink
        self.runtime = sink.runtime
        self.mutate = mutate
        self.mutated: dict[str, dict[str, Any]] = {}
        #: the reports of the runtime in their printed form
        self.reports = {"runtime": hashlib.sha256(), "kv": hashlib.sha256()}
        self.schedule: list[tuple] = []
        self.times: list[tuple[int, int]] = []
        self.blocks: list[tuple[int, int]] = []
        self.rewritten: list[int] = []
        self.rewritten_bytes: list[int] = []
        self.recomputes = Counter({"operations": 0, "bytes": 0, "duration_ps": 0})
        self.lower = sink.lowerer.lower
        self.execute = stopwatch.around("sink", self.runtime.execute)
        self.runtime.execute = stopwatch.around("study", self.seen_execute)
        sink.lowerer.lower = self.seen_lower
        self.record: Any = None

    def seen_lower(self, record: Any, observations: Any = None) -> Any:
        self.record = record
        return self.lower(record, observations)

    def seen_execute(self, graph: Any) -> Any:
        if self.mutate:
            self.try_mutations(graph)
        result = self.execute(graph)
        report = self.runtime.last_report
        self.reports["runtime"].update(repr((result, report)).encode())
        self.reports["kv"].update(repr(self.runtime.last_kv_report).encode())
        if not self.record.scheduled:
            return result
        index = len(self.times)
        self.times.append((graph.released_at_ps, result.completed_at_ps))
        for item in self.record.scheduled:
            computed = item.context_length - item.num_new_tokens
            self.schedule.append(
                (index, graph.released_at_ps, item.request_id, computed, item.num_new_tokens)
            )
        self.blocks.append(self.sink.kv_blocks())
        self.count_lost_tokens(graph, report)
        return result

    def count_lost_tokens(self, graph: Any, report: Any) -> None:
        """Add up what the reports of the runtime say about preemptions."""

        from simllm.core import KvCacheAction, KvCacheWork

        layer_of = {
            item.operation_id: item.work.layer
            for item in graph.operations
            if isinstance(item.work, KvCacheWork)
        }
        timed = {item.operation_id: item for item in report.operations}
        tokens = moved = 0
        for demand in self.runtime.last_kv_report.demands:
            if demand.action is KvCacheAction.RECOMPUTE:
                timing = timed[demand.operation_id]
                self.recomputes["operations"] += 1
                self.recomputes["bytes"] += demand.byte_count
                self.recomputes["duration_ps"] += timing.completed_at_ps - timing.eligible_at_ps
            elif demand.action is KvCacheAction.WRITE:
                if layer_of[demand.operation_id] is None:
                    tokens += getattr(demand, "restored_tokens", 0)
                else:
                    moved += getattr(demand, "restored_bytes", 0)
        self.rewritten.append(tokens)
        self.rewritten_bytes.append(moved)

    def try_mutations(self, graph: Any) -> None:
        """Give the ledger the first step with a preemption, each time with one change."""

        from simllm.core import KvCacheAction, KvCacheWork

        operations = [
            (item.operation_id, item.work)
            for item in graph.operations
            if isinstance(item.work, KvCacheWork)
        ]
        if all(work.action is not KvCacheAction.RECOMPUTE for _, work in operations):
            return
        self.mutate = False
        ledger = self.runtime.kv_ledger
        for name, changed in {"nothing": operations, **mutations(operations)}.items():
            before = ledger.report()
            message = None
            try:
                ledger.clone().consume(changed)
            except ValueError as error:
                message = str(error)
            self.mutated[name] = {
                "message": message,
                "ledger_unchanged": ledger.report() == before,
            }

    def answer(self) -> dict[str, Any]:
        lost = self.runtime.last_kv_report.pool(POOL)
        return {
            "steps": len(self.times),
            "schedule_sha256": predict.digest(self.schedule),
            "times_sha256": predict.digest(self.times),
            "pool_sha256": predict.digest(self.blocks),
            "recomputes": dict(self.recomputes),
            "rewritten_sha256": predict.digest([count] for count in self.rewritten),
            "rewritten_bytes_sha256": predict.digest([count] for count in self.rewritten_bytes),
            "in_the_steps": {
                "rewritten_tokens": sum(self.rewritten),
                "rewritten_bytes": sum(self.rewritten_bytes),
            },
            "in_the_ledger": {
                name: getattr(lost, name, None)
                for name in (
                    "recomputed_tokens",
                    "rewritten_tokens",
                    "rewritten_bytes",
                    "refound_tokens",
                    "missing_tokens",
                )
            },
            "mutations": self.mutated,
        }


def run(job: dict[str, Any], out: Path) -> dict[str, Any]:
    log = out / "oracle.jsonl"
    log.unlink(missing_ok=True)  # the observer appends
    os.environ["SIMLLM_VLLM_ORACLE_LOG"] = str(log)
    sys.path.insert(0, job["packages"])
    import vllm.platforms
    from vllm.platforms.cpu import CpuPlatform

    vllm.platforms._current_platform = CpuPlatform()
    from vllm.v1.executor import uniproc_executor

    uniproc_executor.get_ip = lambda: "127.0.0.1"
    uniproc_executor.get_open_port = lambda: 29_500

    import simllm
    from simllm.adapters.vllm import SimExecutorConfig, configure, latest_worker
    from simllm.adapters.vllm.oracle import register_oracle_hooks

    if not Path(simllm.__file__).is_relative_to(job["packages"]):
        raise RuntimeError(f"simllm comes from {simllm.__file__}")
    register_oracle_hooks()
    stopwatch = Stopwatch()
    sink, statistics = step_sink(job, stopwatch)
    streams = {name: out / f"{name}.jsonl" for name in ("records", "results")}
    configure(
        step_sink=sink,
        config=SimExecutorConfig(
            mode="virtual",
            gpu=job["cell"]["gpu"],
            token_id=predict.SAMPLED_TOKEN,
            emit_sampled_request_ids=True,
            kv_service="per-layer",
            step_records_path=str(streams["records"]),
            step_results_path=str(streams["results"]),
        ),
    )
    from vllm import LLM

    llm = LLM(**engine_options(job))
    clock = latest_worker().clock
    metrics = EngineMetrics()
    watch = Watch(sink, stopwatch, bool(job.get("mutate")))
    call = stopwatch.around("sink", type(sink).__call__)
    changes = [*metrics.watch(clock), mock.patch.object(type(sink), "__call__", call)]
    arrived = statistics[0].arrive if statistics else lambda name, at_ps: None
    for change in changes:
        change.start()
    try:
        play(llm, predict.expand(job["cell"]["workload"], job["gaps"]), clock, arrived)
    finally:
        for change in changes:
            change.stop()
    stopwatch.charge()
    if job.get("keep_rows"):
        rows = {"times": watch.times, "schedule": watch.schedule, "events": metrics.events}
        (out / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    answer = watch.answer()
    answer["engine"] = metrics.answer(answer["steps"])
    answer["processor_ns"] = dict(stopwatch.spent_ns)
    answer["printed_sha256"] = {
        **{name: digest.hexdigest() for name, digest in watch.reports.items()},
        **{name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in streams.items()},
    }
    for path in (log, *streams.values()):
        path.unlink()
    if statistics:
        from simllm.core import kv_statistics_to_json

        told, blind = (kv_statistics_to_json(one.report()) for one in statistics)
        answer |= {"statistics": told, "blind_statistics": blind}
    return answer


def main() -> None:
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(job["out"])
    os.environ.update(SETTINGS)
    os.environ["VLLM_CACHE_ROOT"] = str(out / "cache")
    answer = run(job, out)
    answer["identity"] = engine_identity(job["engine_sources"])
    (out / "answer.json").write_text(
        json.dumps(answer, indent=1, sort_keys=True), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
