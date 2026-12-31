"""One GOAL trace for a whole recorded run (VLLM-9).

``replay`` below reads the rendered text and computes when every operation
finishes, so the timing checks do not rely on the code that built the trace.
The expected times are the frozen ones of ``examples/vllm_adapter_completeness_v1``.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from graphlib import TopologicalSorter
from itertools import pairwise
from pathlib import Path

import pytest

from simllm.adapters.vllm import SimExecutorConfig
from simllm.backends import (
    SerialStepLowerer,
    SerialStepLowererConfig,
    render_step_records_goal,
)
from simllm.compute import ModelDims, RooflineProvider
from simllm.core import RequestPhase, ScheduledRequest, StepRecord, StepResult
from simllm.goal import GoalMessage, GoalTrace, join_goal_traces
from simllm.traffic import render_step_goal

EXPECTED = json.loads(
    (
        Path(__file__).parents[1]
        / "examples/vllm_adapter_completeness_v1/expectations.json"
    ).read_text(encoding="utf-8")
)
TRACE = EXPECTED["goal_trace"]


@dataclass(frozen=True)
class Flow:
    tag: int
    completion_time_ps: int


def replay(trace: GoalTrace, message_ps=lambda payload_bytes: 0) -> tuple[int, list[Flow]]:
    """When the rendered trace ends, and when each of its messages arrives."""

    operations: dict[str, tuple[str, int, str]] = {}
    waits: dict[str, list[tuple[str, str]]] = defaultdict(list)
    ends: dict[tuple[int, int, int], dict[str, str]] = defaultdict(dict)
    rank = -1
    for line in trace.render().splitlines():
        line = line.strip()
        if match := re.fullmatch(r"rank (\d+) \{", line):
            rank = int(match[1])
        elif match := re.fullmatch(r"(\w+): calc (\d+)(?: cpu (\d+))?", line):
            operations[match[1]] = ("calc", int(match[2]) * 1000, f"{rank}/{match[3] or 0}")
        elif match := re.fullmatch(r"(\w+): (send|recv) (\d+)b (?:to|from) (\d+) tag (\d+)", line):
            label, kind, size, peer, tag = match.groups()
            operations[label] = (kind, message_ps(int(size)), "")
            source, target = (rank, int(peer)) if kind == "send" else (int(peer), rank)
            ends[source, target, int(tag)][kind] = label
        elif match := re.fullmatch(r"(\w+) (i?requires) (\w+)", line):
            waits[match[1]].append((match[2], match[3]))
        else:
            assert line in ("}", "") or line.startswith("num_ranks"), line
    sender = {pair["recv"]: pair["send"] for pair in ends.values()}
    assert all(len(pair) == 2 for pair in ends.values()), "a message without a partner"

    graph = {label: [other for _, other in waits[label]] for label in operations}
    for receive, send in sender.items():
        graph[receive].append(send)
    start: dict[str, int] = {}
    finish: dict[str, int] = {}
    streams = defaultdict(list)
    for label in TopologicalSorter(graph).static_order():
        kind, duration, stream = operations[label]
        start[label] = max(
            (finish[other] if how == "requires" else start[other] for how, other in waits[label]),
            default=0,
        )
        finish[label] = start[label] + duration
        if kind == "recv":
            finish[label] = max(start[label], start[sender[label]] + duration)
        elif kind == "calc":
            streams[stream].append((start[label], finish[label]))
    for intervals in streams.values():
        intervals.sort()
        assert all(first[1] <= second[0] for first, second in pairwise(intervals)), (
            "two calculations share a processor stream at the same time"
        )
    flows = [Flow(tag, finish[pair["recv"]]) for (_, _, tag), pair in ends.items()]
    return max(finish.values()), flows


def message_time(profile: str, rate_gbps: int):
    """The closed form of the frozen expectations for one message."""

    ps_per_byte = 8000 // rate_gbps
    if profile == "rnic-nn-fluid":
        return lambda size: 2_000_000 + size * ps_per_byte
    return lambda size: 2_000_000 + (size // 4096 + 1) * 4160 * ps_per_byte


def lowerer_config(tp: int) -> SerialStepLowererConfig:
    return SerialStepLowererConfig(
        dims=ModelDims(
            num_layers=4,
            hidden_size=4096,
            intermediate_size=16384 // tp,
            num_heads=32 // tp,
            num_kv_heads=8 // tp,
            head_size=128,
            vocab_size=32000,
            dtype_bytes=2,
        ),
        tp_ranks=tuple(range(tp)),
        provider=RooflineProvider(efficiency=0.7),
        gpu=SimExecutorConfig(gpu="b100").gpu_spec(),
    )


def expert_config(**changes) -> SerialStepLowererConfig:
    """Eight experts over four ranks, two of which share a tensor group."""

    dense = lowerer_config(2)
    dims = replace(
        dense.dims,
        num_experts=8,
        top_k=2,
        moe_intermediate_size=16384,
        local_num_experts=2,
    )
    return replace(dense, dims=dims, ep_ranks=(0, 1, 2, 3), **changes)


def schedule(budget: int) -> list[StepRecord]:
    """The recorded steps of the pinned engine, the empty last one included."""

    records = []
    for index, step in enumerate(EXPECTED["engine_reference"]["single_stage_steps"][str(budget)]):
        scheduled = []
        for entry in step["scheduled"]:
            request_id, phase, new_tokens, context = entry.split(":")
            scheduled.append(
                ScheduledRequest(
                    request_id=request_id,
                    phase=RequestPhase(phase),
                    num_new_tokens=int(new_tokens),
                    context_length=int(context),
                )
            )
        records.append(
            StepRecord(
                step_index=index,
                virtual_time_ps=0,
                scheduled=scheduled,
                finished_request_ids=step["finished"],
                num_sampled=len(step["sampled"]),
                sampled_request_ids=step["sampled"],
            )
        )
    return records


def released(records, release_ps, latency_ps):
    """Give the records the release times of a recording run, and its results."""

    records = [
        replace(record, virtual_time_ps=release)
        for record, release in zip(records, release_ps, strict=True)
    ]
    results = [
        StepResult(record.step_index, latency, record.virtual_time_ps + latency)
        for record, latency in zip(records, latency_ps, strict=True)
    ]
    return records, results


# Joining traces


def two_rank_step(tag: int, calc_ns: int, name: str) -> GoalTrace:
    """Rank 0 computes and sends, rank 1 receives and then computes."""

    trace = GoalTrace(2)
    calc = trace.rank(0).calc(calc_ns, operation_id=f"{name}:calc")
    send = trace.rank(0).send(64, to=1, tag=tag)
    trace.rank(0).requires(send, calc)
    receive = trace.rank(1).recv(64, source=0, tag=tag)
    trace.rank(1).requires(trace.rank(1).calc(calc_ns), receive)
    trace.record_message(
        GoalMessage(
            operation_id=f"{name}:message",
            source_rank=0,
            destination_rank=1,
            payload_bytes=64,
            tag=tag,
            send_label=send,
            receive_label=receive,
        )
    )
    return trace


def test_joining_one_trace_returns_its_text():
    part = two_rank_step(7, 5, "a")
    joined = join_goal_traces([part])
    assert joined.trace.render() == part.render()
    assert joined.trace.messages == part.messages


def test_the_next_part_waits_for_what_the_rank_still_had_to_finish():
    joined = join_goal_traces([two_rank_step(7, 5, "a"), two_rank_step(8, 6, "b")])
    lines = {line.strip() for line in joined.trace.render().splitlines()}
    # rank 0 ends its first part with the send, rank 1 with the calculation
    assert {line for line in lines if line.startswith(("r0op2 requires", "r1op2 requires"))} == {
        "r0op2 requires r0op1",
        "r1op2 requires r1op1",
    }
    assert [message.send_label for message in joined.trace.messages] == ["r0op1", "r0op3"]
    assert [message.receive_label for message in joined.trace.messages] == ["r1op0", "r1op2"]
    assert [
        (part.operation_count, part.message_count, part.payload_bytes, part.first_tag)
        for part in joined.segments
    ] == [(4, 1, 64, 7), (4, 1, 64, 8)]


def test_an_operation_that_only_had_to_start_is_still_waited_for():
    first = GoalTrace(1)
    long, short = first.rank(0).calc(100), first.rank(0).calc(1, cpu=1)
    first.rank(0).irequires(short, long)
    second = GoalTrace(1)
    second.rank(0).calc(10)
    joined = join_goal_traces([first, second])
    assert replay(joined.trace) == (110_000, [])


def test_a_rank_without_work_in_a_part_keeps_waiting_for_the_part_before():
    first, second, third = GoalTrace(2), GoalTrace(2), GoalTrace(2)
    first.rank(0).calc(1)
    first.rank(1).calc(50)
    second.rank(0).calc(1)
    third.rank(1).calc(10)
    assert replay(join_goal_traces([first, second, third]).trace)[0] == 60_000


def test_releases_run_beside_the_work():
    parts = [GoalTrace(1) for _ in range(5)]
    for part in parts:
        part.rank(0).calc(10)
    joined = join_goal_traces(parts, release_ns=[None, 100, 105, 0, 200])
    # 0-10, released at 100, still busy at 105, follows directly, released at 200
    assert replay(joined.trace)[0] == 210_000
    timers = [op.text for op in joined.trace.operations if op.text.endswith("cpu 1")]
    assert timers == ["calc 100 cpu 1", "calc 5 cpu 1", "calc 95 cpu 1"]
    assert [part.release_ns for part in joined.segments] == [None, 100, 105, None, 200]
    # equal releases share a timer, because a calc of 0 would still take a nanosecond
    joined = join_goal_traces(parts[:3], release_ns=[7, 7, 7])
    assert [op.text for op in joined.trace.operations].count("calc 7 cpu 1") == 1


def _shared_operation_id():
    return [two_rank_step(7, 5, "a"), two_rank_step(8, 5, "a")]


@pytest.mark.parametrize(
    ("parts", "release_ns", "error", "match"),
    [
        ([], None, ValueError, "at least one"),
        (["num_ranks 1"], None, TypeError, "expected GoalTrace"),
        ([GoalTrace(1), GoalTrace(2)], None, ValueError, "has 2 ranks, expected 1"),
        (
            [two_rank_step(7, 5, "a"), two_rank_step(7, 5, "b")],
            None,
            ValueError,
            r"reuses tag 7 of traces\[0\]",
        ),
        (_shared_operation_id(), None, ValueError, "reuses operation id 'a:calc'"),
        ([two_rank_step(2**32, 5, "a")], None, ValueError, "exceeds 4294967295"),
        ([GoalTrace(1)], [1, 2], ValueError, "2 entries for 1 traces"),
        ([GoalTrace(1)], [-1], ValueError, "nonnegative"),
        ([GoalTrace(1)], [True], TypeError, "expected an integer"),
        ([GoalTrace(1), GoalTrace(1)], [9, 8], ValueError, "before the earlier release 9"),
    ],
)
def test_traces_that_cannot_be_joined(parts, release_ns, error, match):
    with pytest.raises(error, match=match):
        join_goal_traces(parts, release_ns=release_ns)


def test_a_release_needs_a_free_processor_stream():
    part = GoalTrace(1)
    part.rank(0).calc(1, cpu=255)
    assert join_goal_traces([part]).trace.render() == part.render()
    with pytest.raises(ValueError, match="no processor stream"):
        join_goal_traces([part], release_ns=[1])


# A recorded run as one trace


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_one_record_renders_to_the_text_of_the_single_step_renderer(tp):
    config = lowerer_config(tp)
    for record in schedule(128)[:3]:
        alone = render_step_goal(
            record,
            config.dims,
            config.tp_ranks,
            SerialStepLowerer(config).timing(record).layer_calc_ns,
        )
        export = render_step_records_goal([record], config)
        assert export.trace.render() == alone.render()
        assert export.trace.messages == alone.messages


def test_expert_exchanges_stay_inside_their_step():
    config = expert_config()
    records = schedule(128)[:3]
    export = render_step_records_goal(records, config)
    alone = [
        render_step_goal(
            record,
            config.dims,
            config.tp_ranks,
            SerialStepLowerer(config).timing(record).layer_calc_ns,
            ep_ranks=config.ep_ranks,
        )
        for record in records
    ]
    assert render_step_records_goal(records[:1], config).trace.render() == alone[0].render()
    assert [block.message_count for block in export.blocks] == [
        len(trace.messages) for trace in alone
    ]
    # in every layer the engine's rank dispatches to three others and gets three answers
    exchanges = [message for message in export.trace.messages if ":ep-" in message.operation_id]
    assert len(exchanges) == 3 * 4 * (3 + 3)
    for block, following in pairwise(export.blocks):
        assert block.last_tag + 1 == following.first_tag
    completed_ps, flows = replay(export.trace, message_time("rnic-nn-fluid", 400))
    assert list(export.step_completions_ps(flows)) == [0, 1, 2]
    assert max(export.step_completions_ps(flows).values()) == completed_ps


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_every_step_keeps_its_own_tags_and_its_size(tp):
    config = lowerer_config(tp)
    records = schedule(32)
    export = render_step_records_goal(records, config)
    size = TRACE["per_step_size"][f"tp{tp}"]
    assert [block.step_index for block in export.blocks] == list(range(7))
    assert export.empty_step_indices == (7,)
    next_tag = 1000
    for block, record in zip(export.blocks, records, strict=False):
        assert (block.operation_count, block.message_count) == (
            size["operations"],
            size["messages"],
        )
        # each of the 8 allreduces moves its payload 2 * (W - 1) times in all
        payload = record.total_new_tokens * 4096 * 2
        assert block.payload_bytes == 8 * 2 * (tp - 1) * payload
        assert block.first_tag == next_tag
        next_tag = block.last_tag + 1
    messages = export.trace.messages
    assert len(messages) == 7 * size["messages"]
    assert sum(message.payload_bytes for message in messages) == sum(
        block.payload_bytes for block in export.blocks
    )


@pytest.mark.parametrize(
    "cell",
    TRACE["cells"],
    ids=lambda cell: f"tp{cell['tp']}-{cell['rate_gbps']}g-{cell['profile']}",
)
def test_a_run_takes_the_sum_of_its_steps(cell):
    config = lowerer_config(cell["tp"])
    records = schedule(128)
    message = message_time(cell["profile"], cell["rate_gbps"])
    export = render_step_records_goal(records, config)
    completed_ps, flows = replay(export.trace, message)
    assert completed_ps == cell["completed_ps"][-1]
    assert list(export.step_completions_ps(flows).values()) == cell["completed_ps"]
    alone = [
        replay(render_step_records_goal([record], config).trace, message)[0]
        for record in records[:3]
    ]
    assert alone == cell["step_ps"]


def test_a_run_with_split_prompts():
    cell = TRACE["chunked_fluid_cell"]
    export = render_step_records_goal(schedule(32), lowerer_config(cell["tp"]))
    message = message_time(cell["profile"], cell["rate_gbps"])
    completed_ps, flows = replay(export.trace, message)
    assert completed_ps == cell["completed_ps"][-1]
    assert list(export.step_completions_ps(flows).values()) == cell["completed_ps"]


def test_a_single_device_run_is_its_computation():
    export = render_step_records_goal(schedule(128), lowerer_config(1))
    assert replay(export.trace) == (TRACE["compute_only"]["completed_ps"][-1], [])
    assert [(block.first_tag, block.last_tag) for block in export.blocks] == [(None, None)] * 3
    assert export.step_completions_ps([]) == {}


@pytest.mark.parametrize("case", TRACE["release_cases"], ids=lambda case: case["case"])
def test_idle_time_of_the_recording_run_is_kept(case):
    config = lowerer_config(case["tp"])
    records, results = released(
        schedule(128)[:3],
        case["release_ps"],
        EXPECTED["virtual_stats"]["cells"]["tp4-budget128"]["step_latency_ps"][:3],
    )
    export = render_step_records_goal(records, config, results=results)
    assert [block.release_ns for block in export.blocks] == case["timer_ns"]
    assert [block.released_at_ps for block in export.blocks] == case["release_ps"]
    completed_ps, flows = replay(
        export.trace, message_time(case["profile"], case["rate_gbps"])
    )
    assert completed_ps == case["completed_ps"][-1]
    assert list(export.step_completions_ps(flows).values()) == case["completed_ps"]
    if case["case"] == "no_gap":
        assert export.trace.render() == render_step_records_goal(records, config).trace.render()


def test_time_before_the_first_working_step_is_not_part_of_the_trace():
    records, results = released(schedule(128)[:2], [5_000_000, 900_000_000], [1000, 1000])
    empty = StepRecord(step_index=0, virtual_time_ps=0)
    records = [empty, *(replace(record, step_index=record.step_index + 1) for record in records)]
    results = [
        StepResult(0, 0, 0),
        *(replace(result, step_index=result.step_index + 1) for result in results),
    ]
    export = render_step_records_goal(records, lowerer_config(2), results=results)
    assert export.origin_ps == 5_000_000
    assert [block.release_ns for block in export.blocks] == [None, 895_000]
    assert export.empty_step_indices == (0,)


def test_ranks_outside_the_group_hold_a_placeholder():
    export = render_step_records_goal(schedule(128)[:1], lowerer_config(2), num_goal_ranks=3)
    assert [operation.text for operation in export.trace.rank(2).operations] == ["calc 0"]
    export = render_step_records_goal(schedule(128)[:1], lowerer_config(1), num_goal_ranks=2)
    assert [operation.text for operation in export.trace.rank(1).operations] == ["calc 0"]
    with pytest.raises(ValueError, match="cannot contain rank 1"):
        render_step_records_goal(schedule(128), lowerer_config(2), num_goal_ranks=1)


def test_messages_that_do_not_fit_the_trace_are_refused():
    export = render_step_records_goal(schedule(128)[:1], lowerer_config(2))
    _, flows = replay(export.trace)
    with pytest.raises(ValueError, match="tag 999 belongs to no step"):
        export.step_completions_ps([*flows, Flow(999, 0)])
    with pytest.raises(ValueError, match="completed 31 of 32 messages"):
        export.step_completions_ps(flows[1:])


def _results(records, **changes):
    results = [StepResult(record.step_index, 0, record.virtual_time_ps) for record in records]
    results[-1] = replace(results[-1], **changes)
    return results


@pytest.mark.parametrize(
    ("change", "match"),
    [
        # R2
        (lambda records: ([], None), "no step of the run carries work"),
        (lambda records: (records[3:], None), "no step of the run carries work"),
        # R3
        (lambda records: (records[::-1], None), "step indices must increase"),
        (lambda records: ([records[0], records[0]], None), "step indices must increase"),
        # R4
        (lambda records: (records, _results(records)[:-1]), "3 results do not match 4 records"),
        (lambda records: (records, _results(records, step_index=9)), "belongs to step 9"),
        (
            lambda records: (
                [replace(records[0], virtual_time_ps=5)],
                [StepResult(records[0].step_index, 0, 4)],
            ),
            "before its release at 5 ps",
        ),
        (
            lambda records: (
                records[:2],
                [StepResult(0, 7, 7), StepResult(1, 7, 7)],
            ),
            "overlapping steps are not a serial chain",
        ),
    ],
)
def test_runs_that_have_no_trace(change, match):
    records, results = change(schedule(128))
    with pytest.raises(ValueError, match=match):
        render_step_records_goal(records, lowerer_config(2), results=results)


def test_per_rank_compute_is_refused():
    config = expert_config(local_experts_by_rank={rank: 2 for rank in range(4)})
    with pytest.raises(ValueError, match="cannot be rendered"):
        render_step_records_goal(schedule(128), config)
