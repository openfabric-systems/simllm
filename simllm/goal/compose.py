"""Join GOAL traces one after another.

A step renderer writes one self-contained trace per step. A run is those
traces placed end to end: on every rank, the operations a trace starts with
wait for everything the rank still had to finish in the trace before it. The
seam consists of dependencies only, so it adds no time.

The order is kept rank by rank. When every rank finishes a trace at the same
moment, as the ranks of a symmetric tensor-parallel step do, the joined trace
takes exactly the sum of its parts. When they do not, a rank that finishes
early also starts its next part early, and the sum no longer holds. GOAL has no
free operation that could make all ranks wait for the slowest one: every
message takes time.

A part may also carry a release time. It then starts no earlier than that
moment, counted from the start of the joined trace. The wait is one ``calc``
per rank on a processor stream that no part uses, so it runs beside the work
instead of delaying it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

from simllm.goal.emitter import GoalTrace

#: ``cpu`` is one byte and ``tag`` four bytes in the binary GOAL format
MAX_GOAL_CPU = 2**8 - 1
MAX_GOAL_TAG = 2**32 - 1

_CPU_CLAUSE = re.compile(r"\bcpu (\d+)\b")
_TAG_CLAUSE = re.compile(r"\btag (\d+)\b")


@dataclass(frozen=True)
class GoalSegment:
    """Where one input trace landed in the joined trace.

    ``first_tag`` and ``last_tag`` bound the message tags the part uses and are
    ``None`` for a part without messages. No other part uses a tag of the part,
    so a completed flow names the part it belongs to. ``release_ns`` is the
    timer that holds the part back, ``None`` when nothing does.
    """

    index: int
    operation_count: int
    message_count: int
    payload_bytes: int
    first_tag: int | None
    last_tag: int | None
    release_ns: int | None


@dataclass(frozen=True)
class JoinedGoalTrace:
    """One trace plus the place of every part in it."""

    trace: GoalTrace
    segments: tuple[GoalSegment, ...]


def join_goal_traces(
    traces: Iterable[GoalTrace],
    *,
    release_ns: Sequence[int | None] | None = None,
) -> JoinedGoalTrace:
    """Place ``traces`` one after another in a single trace.

    All parts must have the same number of ranks, and no two may share a
    message tag or a semantic operation id: with a shared tag a receive could
    match the message of another part. Labels are renumbered, everything else is
    copied, so joining one trace returns its exact text.

    ``release_ns`` holds one entry per part, ``None`` or 0 for a part that only
    waits for the previous one. The other entries must not decrease.
    """

    parts = tuple(traces)
    if not parts:
        raise ValueError("traces: at least one trace is required")
    for index, part in enumerate(parts):
        if not isinstance(part, GoalTrace):
            raise TypeError(f"traces[{index}]: expected GoalTrace")
        if part.num_ranks != parts[0].num_ranks:
            raise ValueError(
                f"traces[{index}]: has {part.num_ranks} ranks, expected {parts[0].num_ranks}"
            )
    releases = _checked_releases(release_ns, len(parts))
    tag_ranges = _disjoint_tag_ranges(parts)
    _require_disjoint_operation_ids(parts)
    timer_cpu = _free_cpu(parts) if any(releases) else None

    joined = GoalTrace(parts[0].num_ranks)
    # what each rank still has to finish before its next part may start
    frontiers: list[tuple[str, ...]] = [()] * joined.num_ranks
    # when each rank's newest timer ends, and that timer's label
    timers: list[tuple[int, str | None]] = [(0, None)] * joined.num_ranks
    segments = []
    for index, (part, release) in enumerate(zip(parts, releases, strict=True)):
        labels: list[dict[str, str]] = []
        for rank in range(joined.num_ranks):
            source, target = part.rank(rank), joined.rank(rank)
            operations, dependencies = source.operations, source.dependencies
            renamed: dict[str, str] = {}
            labels.append(renamed)
            if not operations:
                continue
            gates = frontiers[rank]
            if release:
                elapsed, timer = timers[rank]
                if release > elapsed:
                    tick = target.calc(release - elapsed, cpu=timer_cpu)
                    if timer is not None:
                        target.requires(tick, timer)
                    timer = tick
                    timers[rank] = (release, timer)
                assert timer is not None  # release > 0 always starts a timer
                gates = (*gates, timer)
            for operation in operations:
                renamed[operation.label] = target.copy_operation(operation)
            waiting = {dependency.operation_label for dependency in dependencies}
            for operation in operations:
                if operation.label not in waiting:
                    for gate in gates:
                        target.requires(renamed[operation.label], gate)
            for dependency in dependencies:
                declare = (
                    target.requires if dependency.relation == "requires" else target.irequires
                )
                declare(
                    renamed[dependency.operation_label],
                    renamed[dependency.predecessor_label],
                    provenance=dependency.provenance,
                )
            # An operation that others only wait to *start* may still be running
            # when they finish, so it stays in the frontier.
            finished = {
                dependency.predecessor_label
                for dependency in dependencies
                if dependency.relation == "requires"
            }
            frontiers[rank] = tuple(
                renamed[operation.label]
                for operation in operations
                if operation.label not in finished
            )
        for message in part.messages:
            joined.record_message(
                replace(
                    message,
                    send_label=labels[message.source_rank][message.send_label],
                    receive_label=labels[message.destination_rank][message.receive_label],
                )
            )
        first_tag, last_tag = tag_ranges[index]
        segments.append(
            GoalSegment(
                index=index,
                operation_count=sum(len(renamed) for renamed in labels),
                message_count=len(part.messages),
                payload_bytes=sum(message.payload_bytes for message in part.messages),
                first_tag=first_tag,
                last_tag=last_tag,
                release_ns=release or None,
            )
        )
    return JoinedGoalTrace(trace=joined, segments=tuple(segments))


def _checked_releases(
    release_ns: Sequence[int | None] | None, count: int
) -> tuple[int, ...]:
    if release_ns is None:
        return (0,) * count
    values = tuple(release_ns)
    if len(values) != count:
        raise ValueError(f"release_ns: has {len(values)} entries for {count} traces")
    latest = 0
    checked = []
    for index, value in enumerate(values):
        if value is None:
            checked.append(0)
            continue
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"release_ns[{index}]: expected an integer or None")
        if value < 0:
            raise ValueError(f"release_ns[{index}]: must be nonnegative, got {value}")
        if value and value < latest:
            raise ValueError(
                f"release_ns[{index}]: {value} is before the earlier release {latest}"
            )
        latest = max(latest, value)
        checked.append(value)
    return tuple(checked)


def _disjoint_tag_ranges(
    parts: Sequence[GoalTrace],
) -> tuple[tuple[int | None, int | None], ...]:
    owners: dict[int, int] = {}
    ranges: list[tuple[int | None, int | None]] = []
    for index, part in enumerate(parts):
        tags = {
            int(clause.group(1))
            for operation in part.operations
            if (clause := _TAG_CLAUSE.search(operation.text)) is not None
        }
        for tag in sorted(tags):
            if tag > MAX_GOAL_TAG:
                raise ValueError(f"traces[{index}]: tag {tag} exceeds {MAX_GOAL_TAG}")
            owner = owners.setdefault(tag, index)
            if owner != index:
                raise ValueError(f"traces[{index}]: reuses tag {tag} of traces[{owner}]")
        ranges.append((min(tags), max(tags)) if tags else (None, None))
    return tuple(ranges)


def _require_disjoint_operation_ids(parts: Sequence[GoalTrace]) -> None:
    owners: dict[str, int] = {}
    for index, part in enumerate(parts):
        for operation_id in {
            operation.operation_id
            for operation in part.operations
            if operation.operation_id is not None
        }:
            owner = owners.setdefault(operation_id, index)
            if owner != index:
                raise ValueError(
                    f"traces[{index}]: reuses operation id {operation_id!r} of traces[{owner}]"
                )


def _free_cpu(parts: Sequence[GoalTrace]) -> int:
    """The first processor stream above every stream the parts use."""

    used = 0
    for part in parts:
        for operation in part.operations:
            clause = _CPU_CLAUSE.search(operation.text)
            if clause is not None:
                used = max(used, int(clause.group(1)))
    if used >= MAX_GOAL_CPU:
        raise ValueError("release_ns: the traces leave no processor stream for a timer")
    return used + 1
