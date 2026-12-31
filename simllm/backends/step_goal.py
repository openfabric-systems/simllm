"""Render a recorded run of steps as one GOAL trace (the offline mode).

The frontend ran to completion under virtual time and left one
:class:`~simllm.core.StepRecord` per engine step. Here those records become one
dependency trace. Every step is the trace that
:func:`simllm.traffic.render_step_goal` writes for it, with the compute time of
:class:`~simllm.backends.step_lowerer.SerialStepLowerer`, and the steps follow
one another on every rank. A single network simulation then times the run.

The trace is the serial chain of those two authorities: computation and
communication do not overlap inside a step, steps do not overlap each other,
and the engine's own time between two steps is not part of it. Every rank is
its own network endpoint, as in the default compatibility mode of
:class:`~simllm.backends.step_sink.HtsimStepSink`.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from simllm.backends.step_lowerer import SerialStepLowerer, SerialStepLowererConfig
from simllm.core.step import StepRecord, StepResult
from simllm.goal import GoalTrace, join_goal_traces
from simllm.traffic import (
    StepCollective,
    gathering_step_collectives,
    render_step_goal,
    serial_step_collectives,
    step_moe_alltoalls,
    step_tp_allreduces,
)

PS_PER_NS = 1000


class CompletedMessage(Protocol):
    """What a network backend reports about one finished GOAL message."""

    @property
    def tag(self) -> int: ...

    @property
    def completion_time_ps(self) -> int: ...


@dataclass(frozen=True)
class StepGoalBlock:
    """One step's part of the joined trace.

    ``released_at_ps`` is the release the recording run gave the step.
    ``release_ns`` is the timer that holds the step back in the trace, counted
    from the trace's start, and ``None`` for a step that only follows the
    previous one. The step owns the message tags from ``first_tag`` to
    ``last_tag``; both are ``None`` for a step that only computes.
    """

    step_index: int
    released_at_ps: int
    release_ns: int | None
    operation_count: int
    message_count: int
    payload_bytes: int
    first_tag: int | None
    last_tag: int | None


@dataclass(frozen=True)
class StepRecordsGoal:
    """A whole run as one trace, plus the place of every step in it."""

    trace: GoalTrace
    blocks: tuple[StepGoalBlock, ...]
    #: steps that scheduled nothing and therefore left no trace
    empty_step_indices: tuple[int, ...]
    #: recorded virtual time that the trace's time zero stands for
    origin_ps: int

    def step_completions_ps(
        self, messages: Iterable[CompletedMessage]
    ) -> dict[int, int]:
        """When each communicating step completed, in the trace's own time.

        ``messages`` are the finished messages of one simulation of the trace,
        for example ``RnicRunResult.flows``. A step completes with its last
        message, because the serial chain ends every communicating step with
        one. A step that only computes sends nothing, so it is absent. Messages
        that belong to no step, and steps with missing messages, are errors.
        """

        blocks = [block for block in self.blocks if block.first_tag is not None]
        starts = [block.first_tag for block in blocks]
        seen = dict.fromkeys((block.step_index for block in blocks), 0)
        completed: dict[int, int] = {}
        for message in messages:
            position = bisect_right(starts, message.tag) - 1
            if position < 0 or message.tag > blocks[position].last_tag:
                raise ValueError(f"message tag {message.tag} belongs to no step of this trace")
            step_index = blocks[position].step_index
            seen[step_index] += 1
            completed[step_index] = max(
                completed.get(step_index, 0), message.completion_time_ps
            )
        for block in blocks:
            if seen[block.step_index] != block.message_count:
                raise ValueError(
                    f"step {block.step_index} completed {seen[block.step_index]} of "
                    f"{block.message_count} messages"
                )
        return dict(sorted(completed.items()))


def render_step_records_goal(
    records: Iterable[StepRecord],
    config: SerialStepLowererConfig,
    *,
    results: Iterable[StepResult] | None = None,
    num_goal_ranks: int | None = None,
    base_tag: int = 1000,
) -> StepRecordsGoal:
    """Render ``records`` as one trace over the ranks of ``config``.

    A step that schedules nothing leaves no trace. A step without messages, as
    on a single device, becomes its compute chain. One record alone renders to
    the exact text of :func:`simllm.traffic.render_step_goal`.

    Without ``results`` every step starts when the previous one is done. With
    the recording run's ``results`` the trace also keeps the moments at which
    the engine had nothing to do: a step that was released after the previous
    completion waited for a request, not for the hardware, so it keeps its
    release time, relative to the first step and rounded up to whole
    nanoseconds. If the simulated network is slower than the recording run was,
    the previous step may still be busy at that time, and the step then follows
    it as usual.
    """

    if not isinstance(config, SerialStepLowererConfig):
        raise TypeError("config must be a SerialStepLowererConfig")
    if config.routed_compute is not None or config.local_experts_by_rank is not None:
        raise ValueError(
            "a GOAL trace carries one compute time per layer for all ranks, so "
            "routed_compute and local_experts_by_rank cannot be rendered"
        )
    records = tuple(records)
    _check_order(records)
    work = [record for record in records if record.total_new_tokens > 0]
    if not work:
        raise ValueError("no step of the run carries work, so there is no trace to render")
    origin_ps = work[0].virtual_time_ps
    release_by_step = (
        {} if results is None else _recorded_releases(records, tuple(results), origin_ps)
    )

    goal_ranks = _goal_rank_count(work, config, num_goal_ranks)
    lowerer = SerialStepLowerer(config)
    parts = []
    next_tag = base_tag
    for record in work:
        part = _render_step(record, config, lowerer, goal_ranks, next_tag)
        if part.messages:
            next_tag = max(message.tag for message in part.messages) + 1
        parts.append(part)
    joined = join_goal_traces(
        parts, release_ns=[release_by_step.get(record.step_index) for record in work]
    )
    return StepRecordsGoal(
        trace=joined.trace,
        blocks=tuple(
            StepGoalBlock(
                step_index=record.step_index,
                released_at_ps=record.virtual_time_ps,
                release_ns=segment.release_ns,
                operation_count=segment.operation_count,
                message_count=segment.message_count,
                payload_bytes=segment.payload_bytes,
                first_tag=segment.first_tag,
                last_tag=segment.last_tag,
            )
            for record, segment in zip(work, joined.segments, strict=True)
        ),
        empty_step_indices=tuple(
            record.step_index for record in records if record.total_new_tokens <= 0
        ),
        origin_ps=origin_ps,
    )


def _check_order(records: Sequence[StepRecord]) -> None:
    previous = None
    for position, record in enumerate(records):
        if not isinstance(record, StepRecord):
            raise TypeError(f"records[{position}] must be a StepRecord")
        if previous is not None and record.step_index <= previous:
            raise ValueError(
                f"records[{position}] has step index {record.step_index} after "
                f"{previous}; step indices must increase"
            )
        previous = record.step_index


def _recorded_releases(
    records: Sequence[StepRecord],
    results: Sequence[StepResult],
    origin_ps: int,
) -> dict[int, int]:
    """Release timers, in ns after ``origin_ps``, of the steps that waited."""

    if len(results) != len(records):
        raise ValueError(f"{len(results)} results do not match {len(records)} records")
    releases: dict[int, int] = {}
    busy_until_ps: int | None = None
    for position, (record, result) in enumerate(zip(records, results, strict=True)):
        if not isinstance(result, StepResult):
            raise TypeError(f"results[{position}] must be a StepResult")
        if result.step_index != record.step_index:
            raise ValueError(
                f"results[{position}] belongs to step {result.step_index}, "
                f"records[{position}] to step {record.step_index}"
            )
        if result.completed_at_ps < record.virtual_time_ps:
            raise ValueError(
                f"step {record.step_index} completed at {result.completed_at_ps} ps, "
                f"before its release at {record.virtual_time_ps} ps"
            )
        if busy_until_ps is not None and record.virtual_time_ps < busy_until_ps:
            raise ValueError(
                f"step {record.step_index} was released at {record.virtual_time_ps} ps, "
                f"while an earlier step ran until {busy_until_ps} ps; overlapping steps "
                "are not a serial chain"
            )
        if busy_until_ps is not None and record.virtual_time_ps > busy_until_ps:
            wait_ps = record.virtual_time_ps - origin_ps
            if wait_ps > 0:
                releases[record.step_index] = -(-wait_ps // PS_PER_NS)
        busy_until_ps = max(busy_until_ps or 0, result.completed_at_ps)
    return releases


def _collectives(record: StepRecord, config: SerialStepLowererConfig) -> list[StepCollective]:
    form = config.collective_form
    ep_ranks = config.exchange_ranks
    if form is not None and form.has_gathers:
        return gathering_step_collectives(
            record,
            config.dims,
            config.tp_ranks,
            ep_ranks,
            form,
            config.moe_activation_precision,
        )
    return serial_step_collectives(
        step_tp_allreduces(
            record,
            config.dims,
            config.tp_ranks,
            ep_ranks=ep_ranks,
            routed_supply=config.routed_moe_supply,
            activation_precision=config.moe_activation_precision,
        ),
        step_moe_alltoalls(
            record,
            config.dims,
            ep_ranks if ep_ranks is not None else (),
            routed_supply=config.routed_moe_supply,
            uniform_tokens_per_rank=config.uniform_tokens_per_rank,
            activation_precision=config.moe_activation_precision,
        ),
    )


def _goal_rank_count(
    work: Sequence[StepRecord],
    config: SerialStepLowererConfig,
    num_goal_ranks: int | None,
) -> int:
    """All steps share one rank space, wide enough for every participant."""

    participants = set(config.tp_ranks)
    for record in work:
        for collective in _collectives(record, config):
            participants.update(collective.work.ranks)
    needed = max(participants) + 1
    if num_goal_ranks is None:
        return needed
    if num_goal_ranks < needed:
        raise ValueError(f"num_goal_ranks={num_goal_ranks} cannot contain rank {needed - 1}")
    return num_goal_ranks


def _render_step(
    record: StepRecord,
    config: SerialStepLowererConfig,
    lowerer: SerialStepLowerer,
    num_goal_ranks: int,
    base_tag: int,
) -> GoalTrace:
    timing = lowerer.timing(record)
    if not _collectives(record, config):
        if config.moe_layer_split is not None:
            raise ValueError(
                f"step {record.step_index} exchanges no expert activations, so "
                "moe_layer_split does not apply to it"
            )
        return _compute_only_trace(
            record, config.tp_ranks, timing.layer_calc_ns, num_goal_ranks
        )
    return render_step_goal(
        record,
        config.dims,
        config.tp_ranks,
        timing.layer_calc_ns,
        ep_ranks=config.ep_ranks,
        routed_supply=config.routed_moe_supply,
        uniform_tokens_per_rank=config.uniform_tokens_per_rank,
        activation_precision=config.moe_activation_precision,
        moe_layer_split=(
            config.moe_layer_split(record, timing)
            if callable(config.moe_layer_split)
            else config.moe_layer_split
        ),
        collective_form=config.collective_form,
        num_goal_ranks=num_goal_ranks,
        base_tag=base_tag,
    )


def _compute_only_trace(
    record: StepRecord,
    ranks: Sequence[int],
    layer_calc_ns: Sequence[int],
    num_goal_ranks: int,
) -> GoalTrace:
    """The layer chain of a step that sends nothing.

    Operation ids and the placeholder on idle ranks follow the single-step
    renderer, which refuses a step without messages.
    """

    trace = GoalTrace(num_goal_ranks)
    for rank in ranks:
        previous = None
        for layer, cost_ns in enumerate(layer_calc_ns):
            label = trace.rank(rank).calc(
                cost_ns,
                operation_id=f"step-{record.step_index}:layer-{layer}:rank-{rank}:compute",
            )
            if previous is not None:
                trace.rank(rank).requires(label, previous)
            previous = label
    for rank in set(range(num_goal_ranks)) - set(ranks):
        trace.rank(rank).calc(0)
    return trace
