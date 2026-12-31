"""The vLLM adapter from end to end on the stand-in engine (VLLM-3, 5, 7 and 9).

Only the comparison with an installed vLLM needs vLLM, and it is skipped
without one. Everything else runs with neither vLLM nor torch nor a GPU. The
expected schedules were recorded with vLLM 0.27.1; they and the expected
latencies are frozen in ``examples/vllm_adapter_completeness_v1``.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import re
import sys
from dataclasses import dataclass, fields, replace
from fractions import Fraction
from functools import partial
from pathlib import Path

import pytest

import simllm.adapters
from simllm.adapters.vllm import virtual_stats
from simllm.adapters.vllm._version import PINNED_VLLM_VERSION
from simllm.adapters.vllm.virtual_stats import StreamStepSource, VirtualRequestStats
from simllm.adapters.vllm_standin import (
    StandinEngine,
    config,
    parity,
    small_llama,
    standin_config,
    standin_vllm,
    transcribed,
)
from simllm.backends import SerialStepLowererConfig, render_step_records_goal
from simllm.backends.pipeline_step_sink import PipelineRuntimeStepSink
from simllm.core import (
    AdditiveVisitTotals,
    LatencyAttribution,
    RequestMetric,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    StepRecordStream,
    StepResult,
    step_record_to_json,
    step_records_from_jsonl,
)
from simllm.core.runtime import CoarseDeviceProfile, CoarseDeviceRuntime
from simllm.core.step_io import StepResultStream, step_result_to_json, step_results_from_jsonl
from simllm.placement import RankMapper, declared_manifest
from simllm.traffic import plan_step_locality

REPOSITORY = Path(__file__).parents[1]
EXPECTED = json.loads(
    (REPOSITORY / "examples/vllm_adapter_completeness_v1/expectations.json").read_text(
        encoding="utf-8"
    )
)
REFERENCE = EXPECTED["engine_reference"]
STATISTICS = EXPECTED["virtual_stats"]["cells"]
PLACEMENT = EXPECTED["placement"]
LOOPS = ("run", "run_busy_loop")


@pytest.fixture
def adapter():
    with standin_vllm() as package:
        yield package


@pytest.fixture(autouse=True)
def no_settings_from_outside(monkeypatch):
    for name in (
        virtual_stats.VIRTUAL_STATS_ENV,
        virtual_stats.STEP_RECORDS_ENV,
        virtual_stats.STEP_RESULTS_ENV,
        virtual_stats.SAMPLED_IDS_ENV,
        "VLLM_PP_LAYER_PARTITION",
    ):
        monkeypatch.delenv(name, raising=False)


def start(adapter, *, loggers=(), sink=None, executor=None, settings=None, **flags):
    """An engine with the four requests of the frozen workload in its queue."""

    adapter.reset_configuration()
    adapter.configure(
        config=adapter.SimExecutorConfig(emit_sampled_request_ids=True, **(settings or {})),
        step_sink=sink,
    )
    engine = StandinEngine(
        standin_config(**flags), executor or adapter.SimExecutor, stat_loggers=loggers
    )
    for request in EXPECTED["workload"]["requests"]:
        engine.add_request(
            request["request_id"],
            range(3, 3 + request["prompt_tokens"]),
            request["output_tokens"],
        )
    return engine


def serve(adapter, *, loop="run_busy_loop", **options):
    engine = start(adapter, **options)
    getattr(engine, loop)()
    return engine


def client_name(internal_id):
    return re.sub(r"-[0-9a-f]{8}$", "", internal_id)


def schedule_of(record):
    return {
        "scheduled": [
            f"{client_name(entry.request_id)}:{entry.phase.value}:{entry.num_new_tokens}:"
            f"{entry.context_length}"
            for entry in record.scheduled
        ],
        "sampled": [client_name(name) for name in record.sampled_request_ids or ()],
        "finished": [client_name(name) for name in record.finished_request_ids],
    }


def rows_of(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# The stand-in engine (VLLM-5)


def test_starting_an_engine_makes_the_calls_of_vllm(adapter):
    calls = []

    class Observed(adapter.SimExecutor):
        def collective_rpc(self, method, *args, **kwargs):
            calls.append(method)
            return super().collective_rpc(method, *args, **kwargs)

    engine = start(adapter, executor=Observed)
    assert calls == REFERENCE["init_rpc_order"]
    assert engine.vllm_config.cache_config.num_gpu_blocks == 128
    calls.clear()
    assert engine.model_executor.supported_tasks == ("generate",)
    assert calls == REFERENCE["supported_tasks_rpc"]


def test_the_block_pool_follows_the_memory_of_the_executor(adapter):
    # keys and values of 16 tokens, 8 heads of 128 elements, 2 bytes each, 4 layers
    block_bytes = 2 * 16 * 8 * 128 * 2 * 4
    engine = start(
        adapter, num_gpu_blocks=None, settings={"kv_memory_bytes": 10 * block_bytes - 1}
    )
    assert engine.vllm_config.cache_config.num_gpu_blocks == 9


@pytest.mark.parametrize("budget", [128, 32])
@pytest.mark.parametrize("loop", LOOPS)
def test_one_stage_schedules_what_vllm_scheduled(adapter, budget, loop):
    engine = serve(adapter, loop=loop, max_num_batched_tokens=budget)
    expected = REFERENCE["single_stage_steps"][str(budget)]
    # only the busy loop runs the empty step that names the last finished requests
    steps = expected if loop == "run_busy_loop" else expected[:-1]
    assert [schedule_of(record) for record in engine.model_executor.step_records] == steps
    assert engine.scheduler.make_stats().kv_cache_usage == 0  # every block came back


@pytest.mark.parametrize("budget", [128, 32])
def test_two_stages_overlap_as_in_vllm(adapter, tmp_path, budget):
    reference = REFERENCE["pipeline"]
    records, results = tmp_path / "records.jsonl", tmp_path / "results.jsonl"
    engine = start(
        adapter,
        sink=PipelineRuntimeStepSink(
            runtime=CoarseDeviceRuntime(
                CoarseDeviceProfile(rnic_rate_bps=reference["rnic_rate_bps"])
            ),
            rank_map=tuple(reference["rank_map"]),
        ),
        settings={"step_records_path": str(records), "step_results_path": str(results)},
        max_num_batched_tokens=budget,
        pipeline_parallel_size=2,
    )
    executor, scheduler = engine.model_executor, engine.scheduler
    events, returns = [], []

    def observe(owner, name, event):
        original = getattr(owner, name)

        def call(first, *args, **kwargs):
            events.append(event(first))
            return original(first, *args, **kwargs)

        setattr(owner, name, call)

    observe(executor, "execute_model", lambda step: f"execute:{step.total_num_scheduled_tokens}")
    observe(executor, "sample_tokens", lambda grammar: "sample")
    observe(
        scheduler, "update_from_output", lambda step: f"update:{step.total_num_scheduled_tokens}"
    )
    while scheduler.has_requests() or engine.batch_queue:
        outputs, executed = engine.step_fn()
        returns.append(
            ["none" if outputs is None else "outputs", "executed" if executed else "idle"]
        )

    expected = reference["budgets"][str(budget)]
    assert events == expected["events"]
    assert returns == expected["returns"]
    assert [
        {
            "release_ps": record.virtual_time_ps,
            **schedule_of(record),
            "latency_ps": result.step_latency_ps,
            "completed_at_ps": result.completed_at_ps,
        }
        for record, result in zip(executor.step_records, executor.step_results, strict=True)
    ] == expected["steps"]
    assert step_records_from_jsonl(records) == executor.step_records
    assert step_results_from_jsonl(results) == executor.step_results


@pytest.mark.parametrize("second_runner", [True, False])
def test_the_two_model_runners_get_the_tokens_in_their_own_fields(adapter, second_runner):
    vllm_config = standin_config(pipeline_parallel_size=2)
    vllm_config.use_v2_model_runner = second_runner
    adapter.configure(
        step_sink=PipelineRuntimeStepSink(runtime=CoarseDeviceRuntime(), rank_map=(0, 8))
    )
    engine = StandinEngine(vllm_config, adapter.SimExecutor)
    steps = []
    execute_model = engine.model_executor.execute_model
    engine.model_executor.execute_model = lambda step, non_block: (
        steps.append(step) or execute_model(step, non_block)
    )
    engine.add_request("a", [3, 4, 5], 2)
    engine.run()

    # the token of the first step is not there yet when the second one is planned
    first, nothing, second = steps[:3]
    assert nothing.total_num_scheduled_tokens == 0
    [new] = first.scheduled_new_reqs
    cached = second.scheduled_cached_reqs
    assert new.prompt_token_ids == [3, 4, 5]
    assert new.prefill_token_ids == ([3, 4, 5] if second_runner else None)
    [[token]] = cached.new_token_ids
    everything = {} if second_runner else {new.req_id: [3, 4, 5, token]}
    assert cached.all_token_ids == everything
    assert first.preempted_req_ids == set()


def test_every_module_is_put_back_on_exit():
    before = dict(sys.modules)
    outside = simllm.adapters.vllm

    def nothing_changed():
        assert simllm.adapters.vllm is outside
        assert all(sys.modules.get(name) is module for name, module in before.items())
        assert not {
            name
            for name in sys.modules.keys() - before.keys()
            if name.startswith(("vllm", "simllm.adapters.vllm"))
        }

    for _ in range(2):
        with standin_vllm() as inside:
            assert inside is sys.modules["simllm.adapters.vllm"] is not outside
            assert sys.modules["vllm"].__version__ == f"{PINNED_VLLM_VERSION}+standin"
            assert issubclass(inside.SimExecutor, transcribed.Executor)
        nothing_changed()
    with pytest.raises(KeyError, match="from inside"), standin_vllm():
        raise KeyError("from inside")
    nothing_changed()


@pytest.mark.skipif(importlib.util.find_spec("vllm") is not None, reason="vLLM is installed")
def test_outside_the_environment_the_executor_still_asks_for_vllm():
    with standin_vllm():
        pass
    with pytest.raises(ImportError, match=f"requires vLLM v{PINNED_VLLM_VERSION}"):
        simllm.adapters.vllm.SimExecutor(standin_config())


def test_the_stand_in_engine_refuses_what_it_does_not_model(adapter):
    engine = start(adapter, num_gpu_blocks=4)
    with pytest.raises(NotImplementedError, match="3 blocks is full.*no preemption"):
        engine.run()
    with pytest.raises(ValueError, match="1 to 255 tokens, got 256"):
        engine.add_request("long", range(256), 1)
    with pytest.raises(ValueError, match="max_tokens must be at least 1"):
        engine.add_request("mute", range(3), 0)


def test_the_configuration_holds_only_what_is_read(adapter, tmp_path, monkeypatch):
    """A value that is missing from it is therefore one that no result depends on."""

    classes = parity._CONFIG_CLASSES
    read = set()
    for cls in classes:

        def observed(self, name, cls=cls):
            read.add((cls, name))
            return object.__getattribute__(self, name)

        monkeypatch.setattr(cls, "__getattribute__", observed, raising=False)

    serve(adapter, num_gpu_blocks=None, tensor_parallel_size=2)
    serve(
        adapter,
        sink=PipelineRuntimeStepSink(runtime=CoarseDeviceRuntime(), rank_map=(0, 8)),
        pipeline_parallel_size=2,
    )
    adapter.executor_placement(expert_flags(tp=2, dp=2))
    monkeypatch.setenv(virtual_stats.STEP_RECORDS_ENV, str(tmp_path / "records"))
    monkeypatch.setenv(virtual_stats.STEP_RESULTS_ENV, str(tmp_path / "results"))
    adapter.SimStatLogger(standin_config(), path=tmp_path / "statistics")

    unread = {
        f"{cls.__name__}.{name}"
        for cls in classes
        for name in {field.name for field in fields(cls)}
        | {name for name, value in vars(cls).items() if parity._is_method(value)}
        if not name.startswith("__") and (cls, name) not in read
    }
    assert unread == set()


@pytest.mark.skipif(
    importlib.util.find_spec("vllm") is None
    or importlib.metadata.version("vllm") != PINNED_VLLM_VERSION,
    reason="needs the pinned vLLM",
)
def test_the_stand_ins_match_the_pinned_vllm(monkeypatch):
    assert parity.differences_from_vllm() == []

    # and the comparison does notice a difference
    @dataclass
    class SchedulerStats(transcribed.SchedulerStats):
        extra: int = 0

    @dataclass
    class VllmConfig(config.VllmConfig):
        extra: int = 0

    monkeypatch.setattr(transcribed, "SchedulerStats", SchedulerStats)
    monkeypatch.setattr(parity, "_CONFIG_CLASSES", (VllmConfig,))
    monkeypatch.setattr(
        transcribed.Executor, "execute_model", lambda self, scheduler_output: None
    )
    assert [line.split(":")[0] for line in parity.differences_from_vllm()] == [
        "Executor.execute_model",
        "SchedulerStats",
        "VllmConfig.extra",
    ]


# Request statistics in virtual time (VLLM-3)


@pytest.mark.parametrize("cell", STATISTICS)
@pytest.mark.parametrize("loop", LOOPS)
def test_the_rows_hold_the_latencies_in_virtual_time(adapter, tmp_path, cell, loop):
    width, budget = map(int, re.fullmatch(r"tp(\d+)-budget(\d+)", cell).groups())
    path = tmp_path / "statistics.jsonl"
    engine = serve(
        adapter,
        loop=loop,
        loggers=[partial(adapter.SimStatLogger, path=path)],
        max_num_batched_tokens=budget,
        tensor_parallel_size=width,
    )
    rows = rows_of(path)
    assert [row["sequence"] for row in rows] == list(range(len(rows)))
    assert {row["schema"] for row in rows} == {adapter.VIRTUAL_STATS_SCHEMA}
    finished = {
        client_name(request.pop("request_id")): request
        for row in rows
        for request in row["finished_requests"]
    }
    prompts = {
        request["request_id"]: request["prompt_tokens"]
        for request in EXPECTED["workload"]["requests"]
    }
    assert finished == {
        name: {**latencies, "ttft_origin": "first-schedule", "prompt_tokens": prompts[name]}
        for name, latencies in STATISTICS[cell]["requests"].items()
    }
    # the first tokens and the gaps of the rows add up to the same latencies
    elapsed = {
        client_name(token["request_id"]): token["ttft_ps"]
        for row in rows
        for token in row["first_tokens"]
    }
    for row in rows:
        for name, gaps in row["inter_token_latencies_ps"].items():
            elapsed[client_name(name)] += sum(gaps)
    assert elapsed == {name: request["end_to_end_ps"] for name, request in finished.items()}

    sampled = sum(len(record.sampled_request_ids) for record in engine.model_executor.step_records)
    for counter, total in (
        ("prompt_tokens", 128),
        ("frontend_prompt_tokens", 128),
        ("generation_tokens", sampled),
        ("frontend_generation_tokens", 12),
    ):
        assert sum(row[counter] for row in rows) == total
    assert sampled == 12


@pytest.mark.parametrize("budget", [128, 32])
def test_the_exported_streams_give_the_rows_of_the_executor(adapter, tmp_path, budget):
    records, results = tmp_path / "records.jsonl", tmp_path / "results.jsonl"
    serve(
        adapter,
        loggers=[
            partial(adapter.SimStatLogger, path=tmp_path / "executor"),
            lambda vllm_config, index: adapter.SimStatLogger(
                vllm_config,
                index,
                path=tmp_path / "streams",
                source=adapter.StreamStepSource(records, results),
            ),
        ],
        settings={"step_records_path": str(records), "step_results_path": str(results)},
        max_num_batched_tokens=budget,
        tensor_parallel_size=4,
    )
    rows = (tmp_path / "executor").read_bytes()
    assert rows and rows == (tmp_path / "streams").read_bytes()

    # the module docstring's way to look at a saved run
    stats = VirtualRequestStats()
    for record, result in zip(
        step_records_from_jsonl(records), step_results_from_jsonl(results), strict=True
    ):
        stats.consume(record, result)
    assert {
        client_name(request.request_id): (request.ttft_ps, str(request.tpot_ps))
        for request in stats.take_interval().finished_requests
    } == {
        name: (request["ttft_ps"], request["tpot_ps"])
        for name, request in STATISTICS[f"tp4-budget{budget}"]["requests"].items()
    }


@pytest.mark.parametrize("budget", [128, 32])
def test_how_often_the_logger_is_called_only_groups_the_rows(adapter, tmp_path, budget):
    def content(every):
        engine = start(adapter, max_num_batched_tokens=budget)
        path = tmp_path / f"every-{every}"
        stat_logger = adapter.SimStatLogger(engine.vllm_config, path=path)
        steps = 0
        while engine.scheduler.has_requests():
            engine.step_fn()
            steps += 1
            if steps % every == 0:
                stat_logger.record(engine.scheduler.make_stats(), None)
        stat_logger.record(engine.scheduler.make_stats(), None)
        rows = rows_of(path)
        gaps = {}
        for row in rows:
            for name, values in row["inter_token_latencies_ps"].items():
                gaps.setdefault(name, []).extend(values)
        return len(rows), {
            "span": (rows[0]["started_at_ps"], rows[-1]["ended_at_ps"]),
            "totals": [
                sum(row[name] for row in rows)
                for name in ("steps", "prompt_tokens", "generation_tokens")
            ],
            "first_tokens": [token for row in rows for token in row["first_tokens"]],
            "gaps": gaps,
            "finished": [request for row in rows for request in row["finished_requests"]],
        }

    (steps, each), (half, second), (once, end) = content(1), content(2), content(1000)
    assert (half, once) == (steps // 2, 1)
    assert each == second == end


def test_paced_mode_gives_the_same_rows(adapter, tmp_path):
    for mode in ("virtual", "paced"):
        serve(
            adapter,
            loggers=[partial(adapter.SimStatLogger, path=tmp_path / mode)],
            settings={"mode": mode},
        )
    assert (tmp_path / "virtual").read_bytes() == (tmp_path / "paced").read_bytes()


def test_the_logger_changes_nothing_about_the_run(adapter, tmp_path):
    runs = {}
    for name, loggers in (
        ("without", []),
        ("with", [partial(adapter.SimStatLogger, path=tmp_path / "with" / "statistics")]),
    ):
        folder = tmp_path / name
        engine = serve(
            adapter,
            loggers=loggers,
            settings={"step_records_path": str(folder / "records")},
            max_num_batched_tokens=32,
        )
        runs[name] = (folder / "records").read_bytes(), engine.model_executor.step_results
    assert runs["with"] == runs["without"]
    assert [path.name for path in (tmp_path / "without").iterdir()] == ["records"]


def test_log_reports_the_throughput_in_virtual_time(adapter, tmp_path, caplog):
    engine = serve(
        adapter,
        loggers=[partial(adapter.SimStatLogger, path=tmp_path / "rows")],
        tensor_parallel_size=4,
    )
    [stat_logger] = engine.stat_loggers
    with caplog.at_level("INFO", logger=adapter.SimStatLogger.__module__):
        stat_logger.log()
        stat_logger.log()  # nothing happened since
    [message] = caplog.messages
    total_ps = STATISTICS["tp4-budget128"]["completed_at_ps"][-1]
    assert message == (
        f"Engine 000: {total_ps / 1e12:.6f} s of virtual time, "
        f"prompt throughput {128e12 / total_ps:.1f} tokens/s, "
        f"generation throughput {12e12 / total_ps:.1f} tokens/s"
    )


def step(index, scheduled, *, sampled=None, finished=(), metrics=()):
    """Step ``index`` runs from ``index`` to ``index + 1`` microseconds."""

    record = StepRecord(
        step_index=index,
        virtual_time_ps=index * 10**6,
        scheduled=[
            ScheduledRequest(
                request_id=name,
                phase=phase,
                num_new_tokens=8 if phase is RequestPhase.PREFILL else 1,
                context_length=8 + index,
            )
            for name, phase in scheduled.items()
        ],
        finished_request_ids=list(finished),
        num_sampled=len(scheduled) if sampled is None else len(sampled),
        sampled_request_ids=None if sampled is None else list(sampled),
    )
    return record, StepResult(index, 10**6, (index + 1) * 10**6, request_metrics=tuple(metrics))


PREFILL, DECODE = RequestPhase.PREFILL, RequestPhase.DECODE


def test_a_request_that_never_got_a_token_has_no_latency():
    stats = VirtualRequestStats()
    stats.consume(*step(0, {"gone": PREFILL, "alone": PREFILL}, sampled=["alone"]))
    stats.consume(*step(1, {}, finished=["gone", "alone", "unknown"]))
    interval = stats.take_interval()
    assert [
        (one.request_id, one.ttft_ps, one.tpot_ps, one.end_to_end_ps, one.generation_tokens)
        for one in interval.finished_requests
    ] == [("gone", None, None, None, 0), ("alone", 10**6, None, 10**6, 1)]
    assert (interval.steps, interval.started_at_ps, interval.ended_at_ps) == (2, 0, 2 * 10**6)
    # the next interval starts where this one ended
    assert stats.take_interval() == virtual_stats.VirtualInterval(2 * 10**6, 2 * 10**6)


def test_a_step_sink_that_knows_the_arrival_sets_the_time_to_first_token():
    metric = RequestMetric(
        request_id="a",
        phase=PREFILL,
        token_index=1,
        completed_at_ps=900_000,
        latency_ps=900_000,
        ttft_ps=5_000_000,
        tpot_ps=None,
        attribution=LatencyAttribution(kernel_ps=900_000),
        additive_visit_totals=AdditiveVisitTotals(service_ps=900_000, visit_count=1),
    )
    stats = VirtualRequestStats()
    stats.consume(*step(0, {"a": PREFILL}, metrics=[metric]))
    stats.consume(*step(1, {"a": DECODE}))
    stats.consume(*step(2, {}, finished=["a"]))
    [finished] = stats.take_interval().finished_requests
    assert finished.ttft_origin == "step-sink"
    # the second token had no metric, so it came when its step completed
    assert (finished.ttft_ps, finished.tpot_ps) == (5_000_000, Fraction(1_100_000))
    assert finished.end_to_end_ps == 6_100_000


@pytest.mark.parametrize(
    ("reported", "closed"),
    [
        ([("late", 2)], ["late-0000000a"]),
        ([("late", 1)], []),  # the engine already made a token the front end has not seen
        ([("early", 1)], []),  # not from the newest step: some steps ahead, or a new name
        ([("twin", 1)], []),  # one of two answers, and nobody can say which
        ([("twin", 1), ("twin", 1)], ["0_twin-0000000c", "1_twin-0000000d"]),
        ([("lat", 2), ("nobody", 2)], []),
    ],
)
def test_a_report_of_the_front_end_closes_a_request_only_where_it_is_certain(reported, closed):
    stats = VirtualRequestStats()
    stats.consume(*step(0, {"late-0000000a": PREFILL, "early-0000000b": PREFILL}))
    stats.consume(
        *step(
            1,
            {"late-0000000a": DECODE, "0_twin-0000000c": PREFILL, "1_twin-0000000d": PREFILL},
        )
    )
    stats.finish_reported(reported)
    assert [one.request_id for one in stats.take_interval().finished_requests] == closed
    # the record of the next step closes the others, and none of them twice
    everything = ["late-0000000a", "early-0000000b", "0_twin-0000000c", "1_twin-0000000d"]
    stats.consume(*step(2, {}, finished=everything))
    assert sorted(
        closed + [one.request_id for one in stats.take_interval().finished_requests]
    ) == sorted(everything)


def test_steps_that_do_not_follow_each_other_are_refused():
    stats = VirtualRequestStats()
    record, result = step(3, {"a": PREFILL})
    with pytest.raises(ValueError, match="result of step 4 does not belong to.*step 3"):
        stats.consume(record, replace(result, step_index=4))
    stats.consume(record, result)
    with pytest.raises(ValueError, match="step 3 follows step 3"):
        stats.consume(record, result)


def test_unknown_sampled_requests_are_refused():
    record, result = step(0, {"a": PREFILL, "b": PREFILL})
    with pytest.raises(ValueError, match="step 0: .*SIMLLM_VLLM_SAMPLED_REQUEST_IDS=1"):
        VirtualRequestStats().consume(replace(record, num_sampled=1), result)


def test_the_streams_of_a_running_engine_are_read_as_they_grow(tmp_path):
    records, results = tmp_path / "records.jsonl", tmp_path / "results.jsonl"
    source = StreamStepSource(records, results)
    assert source.poll() == []  # the engine is not there yet

    # an earlier run left its records, and the new one empties only the results
    records.write_text(json.dumps(step_record_to_json(step(7, {"old": PREFILL})[0])) + "\n")
    result_stream = StepResultStream(results)
    assert source.poll() == []

    steps = [step(0, {"a": PREFILL}), step(1, {"a": DECODE}), step(2, {}, finished=["a"])]
    record_stream = StepRecordStream(records)
    record_stream.append(steps[0][0])
    assert source.poll() == []  # a result always comes after its record
    result_stream.append(steps[0][1])
    assert source.poll() == steps[:1]

    # half a line stays where it is
    record_stream.append(steps[1][0])
    record_stream.append(steps[2][0])
    line = json.dumps(step_result_to_json(steps[1][1])) + "\n"
    for part, expected in ((line[:30], []), (line[30:], steps[1:2])):
        with open(results, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(part)
        assert source.poll() == expected
    result_stream.append(steps[2][1])
    assert source.poll() == steps[2:]

    StepResultStream(results)
    with pytest.raises(RuntimeError, match="was emptied while it was read"):
        source.poll()


def test_results_without_records_are_refused(tmp_path):
    StepResultStream(tmp_path / "results").append(step(0, {"a": PREFILL})[1])
    with pytest.raises(RuntimeError, match="results whose records are missing"):
        StreamStepSource(tmp_path / "records", tmp_path / "results").poll()


def test_the_plugin_exists_only_where_it_was_asked_for(monkeypatch):
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    finders = len(sys.meta_path)

    def offered():
        return importlib.metadata.entry_points(group="vllm.stat_logger_plugins")

    virtual_stats.register_virtual_stats()
    assert not offered() and len(sys.meta_path) == finders

    monkeypatch.setenv(virtual_stats.VIRTUAL_STATS_ENV, "statistics.jsonl")
    virtual_stats.register_virtual_stats()
    virtual_stats.register_virtual_stats()
    assert len(sys.meta_path) == finders + 1
    [entry] = offered()
    assert entry.name == "simllm_virtual_stats"
    assert entry.load() is simllm.adapters.vllm.SimStatLogger
    # asking for one package or one module still finds that one
    assert importlib.metadata.version("pytest") == pytest.__version__
    assert importlib.util.find_spec("simllm_virtual_stats") is None

    monkeypatch.delenv(virtual_stats.VIRTUAL_STATS_ENV)
    assert not offered()


def test_the_package_itself_offers_no_stat_logger():
    # vLLM's AsyncLLM turns statistics on for everyone as soon as one is installed
    text = (REPOSITORY / "pyproject.toml").read_text(encoding="utf-8")
    groups = re.findall(r'^\[project\.entry-points\."(.+)"\]$', text, flags=re.MULTILINE)
    assert groups == ["sglang.srt.plugins", "vllm.general_plugins"]
    assert (
        'simllm_virtual_stats = "simllm.adapters.vllm.virtual_stats:register_virtual_stats"' in text
    )


def test_asking_for_the_statistics_asks_for_the_sampled_requests(adapter):
    def emits(**environment):
        return adapter.SimExecutorConfig.from_env(environment).emit_sampled_request_ids

    assert not emits()
    assert emits(SIMLLM_VLLM_VIRTUAL_STATS="rows")
    assert not emits(SIMLLM_VLLM_VIRTUAL_STATS="rows", SIMLLM_VLLM_SAMPLED_REQUEST_IDS="0")


def test_records_and_results_need_two_files(adapter):
    with pytest.raises(ValueError, match="STEP_RECORDS and SIMLLM_VLLM_STEP_RESULTS name the same"):
        adapter.SimExecutorConfig(step_records_path="steps", step_results_path="steps")


@pytest.mark.parametrize(
    ("given", "flags", "match"),
    [
        ((), {}, "set SIMLLM_VLLM_VIRTUAL_STATS$"),
        (("VIRTUAL_STATS",), {}, "need SIMLLM_VLLM_STEP_RECORDS and SIMLLM_VLLM_STEP_RESULTS$"),
        (("VIRTUAL_STATS", "STEP_RECORDS"), {}, "need SIMLLM_VLLM_STEP_RESULTS$"),
        (
            ("VIRTUAL_STATS", "STEP_RECORDS", "STEP_RESULTS"),
            {"data_parallel_size": 2},
            "2 data-parallel replicas",
        ),
        (
            ("VIRTUAL_STATS", "STEP_RECORDS", "STEP_RESULTS"),
            {"_api_process_count": 2},
            "2 API server processes",
        ),
    ],
)
def test_a_logger_without_its_steps_names_what_is_missing(
    adapter, tmp_path, monkeypatch, given, flags, match
):
    for name in given:
        monkeypatch.setenv(f"SIMLLM_VLLM_{name}", str(tmp_path / name))
    vllm_config = standin_config()
    vllm_config.parallel_config = replace(vllm_config.parallel_config, **flags)
    with pytest.raises(ValueError, match=match):
        adapter.SimStatLogger(vllm_config)
    assert not list(tmp_path.iterdir())


def test_a_logger_needs_the_sampled_requests_of_its_executor(adapter, tmp_path):
    adapter.configure(config=adapter.SimExecutorConfig())
    with pytest.raises(ValueError, match="SIMLLM_VLLM_SAMPLED_REQUEST_IDS=1"):
        StandinEngine(
            standin_config(),
            adapter.SimExecutor,
            stat_loggers=[partial(adapter.SimStatLogger, path=tmp_path / "rows")],
        )


# The declared placement (VLLM-7)


def expert_flags(*, tp, pp=1, dp=1, backend="deepep_high_throughput"):
    vllm_config = standin_config(
        hf_config=small_llama(
            architectures=["GraniteMoeForCausalLM"], num_local_experts=32, num_experts_per_tok=8
        ),
        tensor_parallel_size=tp,
        pipeline_parallel_size=pp,
        data_parallel_size=dp,
    )
    vllm_config.parallel_config.enable_expert_parallel = True
    vllm_config.parallel_config.all2all_backend = backend
    return vllm_config


@pytest.mark.parametrize("dp", PLACEMENT["grid"]["dp"])
@pytest.mark.parametrize("pp", PLACEMENT["grid"]["pp"])
@pytest.mark.parametrize("tp", PLACEMENT["grid"]["tp"])
def test_the_flags_give_the_placement(adapter, tmp_path, tp, pp, dp):
    vllm_config = standin_config(
        tensor_parallel_size=tp, pipeline_parallel_size=pp, data_parallel_size=dp
    )
    manifest = adapter.declared_manifest_from_vllm_config(vllm_config, gpus_per_node=4)
    by_hand = declared_manifest(tp=tp, pp=pp, dp=dp, gpus_per_node=4)
    assert manifest.save(tmp_path / "a").read_bytes() == by_hand.save(tmp_path / "b").read_bytes()

    # and once more without the builder
    def rank_of(replica, stage, member):
        return (replica * pp + stage) * tp + member

    placed = {rank.global_rank: rank for rank in manifest.ranks}
    assert sorted(placed) == list(range(tp * pp * dp))
    for replica in range(dp):
        for stage in range(pp):
            for member in range(tp):
                number = rank_of(replica, stage, member)
                rank = placed[number]
                assert (rank.hostname, rank.local_rank) == (f"node-{number // 4}", number % 4)
                assert {name: group.global_ranks for name, group in rank.groups.items()} == {
                    "tp": [rank_of(replica, stage, other) for other in range(tp)],
                    "pp": [rank_of(replica, other, member) for other in range(pp)],
                    "dp": [rank_of(other, stage, member) for other in range(dp)],
                }


@pytest.mark.parametrize(
    "case", PLACEMENT["decode_step_locality"], ids=lambda c: f"tp{c['tp']}-{c['gpus_per_node']}gpus"
)
def test_a_sink_gets_the_ranks_the_flags_say(adapter, case):
    """Only the flags change between the cases, never the sink."""

    def build(placement):
        mapper = RankMapper(placement.manifest)

        def price(record):
            plan = plan_step_locality(
                record, placement.dims, placement.tp_ranks, rank_mapper=mapper
            )
            splits.append({"fabric_bytes": plan.fabric_bytes, "nvlink_bytes": plan.nvlink_bytes})
            return StepResult(record.step_index, 7, record.virtual_time_ps + 7)

        return price

    splits = []
    engine = serve(
        adapter,
        sink=adapter.StepSinkFromPlacement(build),
        settings={"gpus_per_node": case["gpus_per_node"]},
        loop="run",
        tensor_parallel_size=case["tp"],
    )
    executor = engine.model_executor
    # the first step reads the prompts, the two after it write four tokens each
    assert splits[1] == splits[2] == {name: case[name] for name in splits[1]}
    assert executor.step_results[-1].completed_at_ps == 3 * 7
    assert executor.placement.tp_ranks == tuple(range(case["tp"]))
    assert executor.placement.ep_ranks is None
    assert executor.placement.dims.num_heads == 32 // case["tp"]


@pytest.mark.parametrize(
    "case", PLACEMENT["expert_groups"], ids=lambda c: f"tp{c['tp']}-pp{c['pp']}-dp{c['dp']}"
)
def test_the_experts_of_a_layer_share_a_group(adapter, case):
    tp, pp, dp = case["tp"], case["pp"], case["dp"]
    vllm_config = expert_flags(tp=tp, pp=pp, dp=dp)
    group = case["ep_group_of_rank_0"]
    placement = adapter.executor_placement(vllm_config)
    assert placement.manifest.group_ranks(0, "ep") == group == list(placement.ep_ranks)
    owners = [placement.manifest.by_rank(rank).local_expert_ids[0] for rank in group]
    assert sorted(expert for owned in owners for expert in owned) == list(range(32))
    assert {len(owned) for owned in owners} == {placement.dims.local_num_experts}

    # the last replica sits behind the others
    vllm_config.parallel_config.data_parallel_rank = dp - 1
    last = adapter.executor_placement(vllm_config)
    assert last.rank == (dp - 1) * pp * tp
    assert last.tp_ranks == tuple(range(last.rank, last.rank + tp))
    vllm_config.parallel_config.data_parallel_rank = dp
    with pytest.raises(ValueError, match=f"data_parallel_rank {dp} is outside {dp} replicas"):
        adapter.executor_placement(vllm_config)


def test_every_engine_builds_a_sink_of_its_own(adapter):
    built = []

    def build(placement):
        built.append(placement)
        return lambda record: None

    sink = adapter.StepSinkFromPlacement(build)
    engines = [start(adapter, sink=sink, tensor_parallel_size=tp) for tp in (2, 4)]
    assert [len(placement.tp_ranks) for placement in built] == [2, 4]
    assert [engine.model_executor.placement for engine in engines] == built
    assert engines[0].model_executor.step_sink is not engines[1].model_executor.step_sink


def test_a_sink_that_nobody_built_is_refused(adapter):
    with pytest.raises(TypeError, match="build must be a callable"):
        adapter.StepSinkFromPlacement(None)
    with pytest.raises(RuntimeError, match="has no sink yet"):
        adapter.StepSinkFromPlacement(lambda placement: None)(step(0, {"a": PREFILL})[0])
    with pytest.raises(TypeError, match="must return a step sink, got NoneType"):
        start(adapter, sink=adapter.StepSinkFromPlacement(lambda placement: None))


@pytest.mark.parametrize("number", [0, -1, True, 2.0])
def test_a_node_has_at_least_one_gpu(adapter, number):
    with pytest.raises(ValueError, match="SIMLLM_VLLM_GPUS_PER_NODE must be an integer of at"):
        adapter.SimExecutorConfig(gpus_per_node=number)


def test_the_number_of_gpus_per_node_comes_from_the_environment(adapter):
    assert adapter.SimExecutorConfig.from_env({}).gpus_per_node == 8
    config = adapter.SimExecutorConfig.from_env({"SIMLLM_VLLM_GPUS_PER_NODE": "2"})
    assert config.gpus_per_node == 2
    with pytest.raises(ValueError, match="gpus_per_node must be >= 1"):
        adapter.declared_manifest_from_vllm_config(standin_config(), gpus_per_node=0)


# The offline trace (VLLM-9)


@pytest.mark.parametrize("experts", [False, True])
def test_an_engine_exports_its_run_as_one_trace(adapter, tmp_path, experts):
    records = tmp_path / "records.jsonl"
    adapter.configure(
        config=adapter.SimExecutorConfig(
            emit_sampled_request_ids=True, step_records_path=str(records)
        )
    )
    engine = StandinEngine(
        expert_flags(tp=2, dp=2) if experts else standin_config(tensor_parallel_size=4),
        adapter.SimExecutor,
    )
    for request in EXPECTED["workload"]["requests"]:
        engine.add_request(request["request_id"], range(request["prompt_tokens"]), 3)
    engine.run_busy_loop()
    executor = engine.model_executor
    export = executor.render_goal_trace()

    # the saved records and a configuration written by hand give the same trace
    by_hand = render_step_records_goal(
        step_records_from_jsonl(records),
        SerialStepLowererConfig(
            dims=executor.dims,
            tp_ranks=(0, 1) if experts else (0, 1, 2, 3),
            ep_ranks=(0, 1, 2, 3) if experts else None,
            provider=executor.compute_provider,
            gpu=executor.gpu,
        ),
    )
    assert export.trace.render() == by_hand.trace.render()
    assert export.blocks == by_hand.blocks
    assert export.empty_step_indices == (len(executor.step_records) - 1,)
    assert any(":ep-" in m.operation_id for m in export.trace.messages) == experts


def test_an_export_keeps_the_time_the_engine_waited(adapter):
    engine = start(adapter, tensor_parallel_size=2)
    engine.run()
    executor = engine.model_executor
    busy_ps = executor.clock.now_ps
    executor.clock.advance_to(busy_ps + 5_000_000_500)
    engine.add_request("later", range(16), 2)
    engine.run()
    timers = [block.release_ns for block in executor.render_goal_trace().blocks]
    # rounded up to a whole nanosecond
    assert timers == [None, None, None, -(-(busy_ps + 5_000_000_500) // 1000), None]
    without = executor.render_goal_trace(keep_idle_gaps=False)
    assert {block.release_ns for block in without.blocks} == {None}


def test_overlapping_stages_have_no_trace_yet(adapter):
    engine = start(
        adapter,
        sink=PipelineRuntimeStepSink(runtime=CoarseDeviceRuntime(), rank_map=(0, 8)),
        pipeline_parallel_size=2,
    )
    engine.run()
    with pytest.raises(NotImplementedError, match="2 pipeline stages.*VLLM-53"):
        engine.model_executor.render_goal_trace()
