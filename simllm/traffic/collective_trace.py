"""Read, write and render collective traces.

A trace in the format ``simllm-collective-trace-v1`` lists the communication of
a run, one JSON object per line and per operation of one rank group. Groups that
run an operation side by side are separate records. A record starts once its
release time has come and each of its ranks is done with the records before it.

``send_counts`` counts vectors of ``hidden_size`` elements. Every vector may
carry ``routing_bytes`` more, such as the experts that a dispatched token
selected.

- ``ALL_REDUCE`` has one count, the vectors that each rank holds.
- ``ALL_GATHER`` and ``REDUCE_SCATTER`` have one count per rank, the vectors that
  it contributes or keeps. TRAF-95 owns counts that differ.
- ``ALL_TO_ALLV`` has a square table with one row per sender. Its diagonal is
  what stays on a rank.
- ``SEND_RECV`` and ``KV_TRANSFER`` have one count, which goes from the first
  rank to the second.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from enum import Enum
from pathlib import Path
from typing import Any

from simllm.compute import ModelDims
from simllm.core import CollectiveWork, StepRecord
from simllm.goal import GoalTrace, JoinedGoalTrace, join_goal_traces
from simllm.traffic.collective_form import StepCollective, StepCollectiveForm
from simllm.traffic.collective_plan import collective_tag_count, render_collective
from simllm.traffic.step_comm import MoeActivationPrecision

COLLECTIVE_TRACE_SCHEMA = "simllm-collective-trace-v1"


class CollectiveTraceOp(str, Enum):
    ALL_REDUCE = "ALL_REDUCE"
    ALL_GATHER = "ALL_GATHER"
    REDUCE_SCATTER = "REDUCE_SCATTER"
    ALL_TO_ALLV = "ALL_TO_ALLV"
    SEND_RECV = "SEND_RECV"
    KV_TRANSFER = "KV_TRANSFER"


_RINGS = {
    CollectiveTraceOp.ALL_REDUCE: "all-reduce",
    CollectiveTraceOp.ALL_GATHER: "all-gather",
    CollectiveTraceOp.REDUCE_SCATTER: "reduce-scatter",
}
_POINT_TO_POINT = (CollectiveTraceOp.SEND_RECV, CollectiveTraceOp.KV_TRANSFER)


def _integer(name: str, value: object, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}, got {value!r}")
    return value


def _sequence(name: str, value: object) -> tuple:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a list, got {value!r}")
    return tuple(value)


@dataclass(frozen=True)
class CollectiveTraceRecord:
    """One operation of one rank group; the module text defines the counts."""

    step: int
    layer: int | None
    op: CollectiveTraceOp
    group_type: str
    group_global_ranks: tuple[int, ...]
    send_counts: tuple[int, ...] | tuple[tuple[int, ...], ...]
    element_bytes: int
    hidden_size: int
    placement_epoch: int
    release_time_ns: int
    routing_bytes: int = 0

    def __post_init__(self) -> None:
        try:
            op = CollectiveTraceOp(self.op)
        except ValueError:
            raise ValueError(f"op {self.op!r} is not a collective trace operation") from None
        if not isinstance(self.group_type, str) or not self.group_type:
            raise ValueError(f"group_type must be a name, got {self.group_type!r}")
        for name, minimum in (
            ("step", 0),
            ("element_bytes", 1),
            ("hidden_size", 1),
            ("placement_epoch", 0),
            ("release_time_ns", 0),
            ("routing_bytes", 0),
        ):
            _integer(name, getattr(self, name), minimum)
        if self.layer is not None:
            _integer("layer", self.layer, 0)
        ranks = tuple(
            _integer("group_global_ranks", rank, 0)
            for rank in _sequence("group_global_ranks", self.group_global_ranks)
        )
        if len(set(ranks)) != len(ranks):
            raise ValueError(f"group_global_ranks {ranks} repeats a rank")
        if len(ranks) < 2 or (op in _POINT_TO_POINT and len(ranks) != 2):
            raise ValueError(f"{op.value} cannot run in a group of {len(ranks)} ranks")
        object.__setattr__(self, "op", op)
        object.__setattr__(self, "group_global_ranks", ranks)
        object.__setattr__(self, "send_counts", self._checked_counts(op, len(ranks)))

    def _checked_counts(self, op: CollectiveTraceOp, width: int) -> tuple:
        counts = _sequence("send_counts", self.send_counts)
        if op is CollectiveTraceOp.ALL_TO_ALLV:
            table = tuple(
                tuple(_integer("send_counts", count, 0) for count in _sequence("send_counts", row))
                for row in counts
            )
            if len(table) != width or any(len(row) != width for row in table):
                raise ValueError(f"send_counts of {op.value} must be a {width} by {width} table")
            if not any(
                count for i, row in enumerate(table) for j, count in enumerate(row) if i != j
            ):
                raise ValueError(f"send_counts of {op.value} move nothing between ranks")
            return table
        counts = tuple(_integer("send_counts", count, 1) for count in counts)
        per_rank = op in (CollectiveTraceOp.ALL_GATHER, CollectiveTraceOp.REDUCE_SCATTER)
        if len(counts) != (width if per_rank else 1):
            raise ValueError(
                f"send_counts of {op.value} must hold "
                f"{f'one count for each of its {width} ranks' if per_rank else 'one count'}"
            )
        if len(set(counts)) > 1:
            raise ValueError(
                f"{op.value} with the unequal send_counts {counts} is not modeled (TRAF-95)"
            )
        return counts

    def to_json(self) -> dict[str, Any]:
        """The JSON object of this record; ``routing_bytes`` only if there are any."""

        payload: dict[str, Any] = {"schema": COLLECTIVE_TRACE_SCHEMA}
        payload.update((field.name, getattr(self, field.name)) for field in fields(self))
        payload["op"] = self.op.value
        payload["group_global_ranks"] = list(self.group_global_ranks)
        payload["send_counts"] = [
            list(count) if isinstance(count, tuple) else count for count in self.send_counts
        ]
        if not self.routing_bytes:
            del payload["routing_bytes"]
        return payload

    @classmethod
    def from_json(cls, payload: object) -> CollectiveTraceRecord:
        """Parse one JSON object, refusing anything the format does not name."""

        if not isinstance(payload, Mapping):
            raise TypeError(f"a record must be an object, got {payload!r}")
        values = dict(payload)
        schema = values.pop("schema", None)
        if schema != COLLECTIVE_TRACE_SCHEMA:
            raise ValueError(f"schema must be {COLLECTIVE_TRACE_SCHEMA!r}, got {schema!r}")
        known = {field.name for field in fields(cls)}
        missing = sorted(known - {"routing_bytes"} - values.keys())
        unknown = sorted(values.keys() - known)
        if missing or unknown:
            raise ValueError(f"missing fields {missing}, unknown fields {unknown}")
        return cls(**values)

    @property
    def work(self) -> CollectiveWork:
        """The semantic collective that the pattern expansion takes."""

        vector_bytes = self.hidden_size * self.element_bytes + self.routing_bytes
        ranks = self.group_global_ranks
        if self.op in _RINGS:
            return CollectiveWork(
                collective=_RINGS[self.op],
                ranks=ranks,
                payload_bytes=self.send_counts[0] * vector_bytes,
                algorithm_hint="ring",
                channel_hint=self.group_type,
            )
        table = (
            self.send_counts
            if self.op is CollectiveTraceOp.ALL_TO_ALLV
            else ((0, self.send_counts[0]),)
        )
        return CollectiveWork(
            collective="all-to-allv",
            ranks=ranks,
            payload_bytes=0,
            algorithm_hint="pairwise",
            channel_hint=self.group_type,
            pair_payload_bytes=tuple(
                sorted(
                    (source, destination, count * vector_bytes)
                    for source, row in zip(ranks, table)
                    for destination, count in zip(ranks, row, strict=True)
                    if count and source != destination
                )
            ),
        )


def read_collective_trace(path: str | Path) -> list[CollectiveTraceRecord]:
    """Load a trace file; a bad line is named by its number."""

    records = []
    with open(Path(path), encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(CollectiveTraceRecord.from_json(json.loads(line)))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return records


def write_collective_trace(
    records: Iterable[CollectiveTraceRecord], path: str | Path
) -> Path:
    """Write one JSON object per record, newline delimited."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(json.dumps(record.to_json()) + "\n" for record in records)
    return path


def render_collective_trace(
    records: Iterable[CollectiveTraceRecord],
    *,
    num_goal_ranks: int | None = None,
    base_tag: int = 1000,
) -> JoinedGoalTrace:
    """Render a trace as one GOAL trace.

    Record ``i`` becomes the operation ``record-i`` and segment ``i`` of the
    result, whose tags tell its messages apart from the others. The release times
    must not decrease.
    """

    records = tuple(records)
    if not records:
        raise ValueError("a collective trace needs at least one record")
    needed = max(rank for record in records for rank in record.group_global_ranks) + 1
    if num_goal_ranks is None:
        num_goal_ranks = needed
    elif num_goal_ranks < needed:
        raise ValueError(f"num_goal_ranks={num_goal_ranks} cannot contain rank {needed - 1}")
    parts = []
    latest = 0
    for index, record in enumerate(records):
        if record.release_time_ns < latest:
            raise ValueError(
                f"record {index} is released at {record.release_time_ns} ns, before the "
                f"previous one at {latest} ns"
            )
        latest = record.release_time_ns
        part = GoalTrace(num_goal_ranks)
        work = record.work
        render_collective(part, work, base_tag, operation_id=f"record-{index}")
        base_tag += collective_tag_count(work)
        parts.append(part)
    joined = join_goal_traces(parts, release_ns=[record.release_time_ns for record in records])
    for rank in range(num_goal_ranks):
        if not joined.trace.rank(rank).operations:
            joined.trace.rank(rank).calc(0)
    return joined


def step_trace_records(
    record: StepRecord,
    collectives: Sequence[StepCollective],
    dims: ModelDims,
    release_ns: Sequence[int],
    *,
    collective_form: StepCollectiveForm | None = None,
    activation_precision: MoeActivationPrecision | None = None,
) -> list[CollectiveTraceRecord]:
    """Describe the collectives of one engine step as trace records.

    A trace has no computation, so ``release_ns`` gives the start of every
    collective. ``collective_form`` and ``activation_precision`` are those of
    the step; they say how many bytes a dispatched vector has.
    """

    if len(release_ns) != len(collectives):
        raise ValueError(f"{len(release_ns)} release times for {len(collectives)} collectives")
    records = []
    for item, release in zip(collectives, release_ns, strict=True):
        work = item.work
        element_bytes, routing_bytes = dims.dtype_bytes, 0
        if activation_precision is not None and item.name == "ep-dispatch":
            element_bytes = activation_precision.dispatch_bytes_per_element
        if activation_precision is not None and item.name == "ep-combine":
            element_bytes = activation_precision.combine_bytes_per_element
        if item.name == "ep-dispatch" and work.collective == "all-gather":
            routing_bytes = (collective_form or StepCollectiveForm()).routing_bytes(dims)
        vector_bytes = dims.hidden_size * element_bytes + routing_bytes

        def vectors(size: int, name: str = item.name, vector: int = vector_bytes) -> int:
            if size % vector:
                raise ValueError(f"{name}: {size} bytes are no whole number of {vector}")
            return size // vector

        for group in work.groups:
            width = len(group)
            if work.collective == "all-to-allv":
                sizes = {
                    (source, destination): size
                    for source, destination, size in work.pair_payload_bytes
                }
                counts: Any = [
                    [
                        0
                        if source == destination
                        else vectors(sizes.get((source, destination), 0))
                        if sizes
                        else vectors(work.payload_bytes)
                        for destination in group
                    ]
                    for source in group
                ]
            else:
                one = vectors(work.payload_bytes)
                counts = [one] if work.collective == "all-reduce" else [one] * width
            records.append(
                CollectiveTraceRecord(
                    step=record.step_index,
                    layer=item.layer,
                    op=(
                        CollectiveTraceOp.ALL_TO_ALLV
                        if work.collective == "all-to-allv"
                        else CollectiveTraceOp(work.collective.upper().replace("-", "_"))
                    ),
                    group_type=item.name.split("-", 1)[0],
                    group_global_ranks=group,
                    send_counts=counts,
                    element_bytes=element_bytes,
                    hidden_size=dims.hidden_size,
                    placement_epoch=item.placement_epoch,
                    release_time_ns=release,
                    routing_bytes=routing_bytes,
                )
            )
    return records
