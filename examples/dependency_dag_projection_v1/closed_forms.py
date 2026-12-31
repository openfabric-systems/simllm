"""The formulas of the freeze and two solvers, without repository code.

An operation is a row of ``expectations.json``: the kind (``c`` a computation, ``r`` a
ring all-reduce, ``x`` a pairwise all-to-all), the first rank, the nanoseconds or the
payload bytes, and the predecessors by index. A collective also takes the next rank.

``solve`` is the solver of the freeze: every transfer has its ports for itself.
``solve_packet_by_packet`` was written after the freeze, when one prediction had
failed. It follows every packet of a step whose transfers share one network.
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import count
from math import ceil

from study_io import EXPECTED

WORKLOAD = EXPECTED["workload"]
PROPAGATION_PS = WORKLOAD["propagation_ps_per_round"]
FLUID, PACKETS = WORKLOAD["networks"]
PAYLOAD_BYTES, HEADER_BYTES = 4_096, 64
Row = Sequence
Times = list[tuple[int, int]]


def round_ps(network: str, payload_bytes: int, gbps: int) -> int:
    """One round of a transfer that has its two ports for itself."""

    ps_per_byte = 8_000 // gbps
    if network == FLUID:
        return PROPAGATION_PS + payload_bytes * ps_per_byte
    packets = ceil(payload_bytes / PAYLOAD_BYTES)
    last = payload_bytes - PAYLOAD_BYTES * (packets - 1) + HEADER_BYTES
    whole = PAYLOAD_BYTES + HEADER_BYTES
    return PROPAGATION_PS + (whole * packets + last) * ps_per_byte


def local_round_ps(payload_bytes: int) -> int:
    """One round inside a node, rounded up to a nanosecond."""

    return 1_000 * ceil(payload_bytes * 10**9 / WORKLOAD["local_bytes_per_second"])


def rounds_of(row: Row) -> int:
    return {"c": 0, "r": 2, "x": 1}[row[0]]


def duration_ps(network: str, gbps: int) -> Callable[[Row], int]:
    """How long an operation takes when nothing shares its ports."""

    def of(row: Row) -> int:
        kind, _, size, *_ = row
        if kind == "c":
            return 1_000 * size
        return rounds_of(row) * round_ps(network, size // rounds_of(row), gbps)

    return of


def waits_for(rows: Sequence[Row], queues: Sequence[str]) -> list[set[int]]:
    """The predecessors of every operation, and the one before it in its queue."""

    earlier, last = [], {}
    for index, (row, queue) in enumerate(zip(rows, queues, strict=True)):
        earlier.append({*row[3], *last.get(queue, ())})
        last[queue] = (index,)
    return earlier


def solve(rows: Sequence[Row], queues: Sequence[str], duration: Callable[[Row], int]) -> Times:
    """When every operation starts and ends, in any order of listing."""

    earlier = waits_for(rows, queues)
    times: dict[int, tuple[int, int]] = {}
    while len(times) < len(rows):
        for index, needed in enumerate(earlier):
            if index not in times and needed <= times.keys():
                start = max((times[one][1] for one in needed), default=0)
                times[index] = start, start + duration(rows[index])
    return [times[index] for index in range(len(rows))]


def dependency_order(earlier: Sequence[set[int]], completion: Sequence[int] = ()) -> list[int]:
    """Predecessors first, then what the step waits for, then the order of listing."""

    awaited = set(completion or range(len(earlier)))
    for _ in earlier:
        awaited |= {one for index in awaited for one in earlier[index]}
    order: list[int] = []
    while len(order) < len(earlier):
        ready = [
            (index not in awaited, index)
            for index, needed in enumerate(earlier)
            if index not in order and needed <= set(order)
        ]
        order.append(min(ready)[1])
    return order


@dataclass(eq=False)
class _Flow:
    operation: int
    source: int
    left_bytes: int
    number: int
    credit: Fraction = Fraction(0)
    arrived: bool = False


def solve_packet_by_packet(
    rows: Sequence[Row], queues: Sequence[str], gbps: int, completion: Sequence[int] = ()
) -> Times:
    """The same for the packet network, with all transfers of the step on it.

    The network has one clock of packet slots for all its ports. The first flow after a
    pause starts the clock, and a flow that finds it running waits for the next slot, also
    when a slot opens just then. Flows from the same port to the same port take turns.
    They also share a queue pair, which reports them in the order in which they were
    posted. What can be posted at the same time is posted in the order of
    ``dependency_order``.
    """

    ps_per_byte = 8_000 // gbps
    slot_ps = (PAYLOAD_BYTES + HEADER_BYTES) * ps_per_byte
    earlier, numbers = waits_for(rows, queues), count()
    order = dependency_order(earlier, completion)
    starts: dict[int, int] = {}
    ends: dict[int, int] = {}
    rounds_left = [rounds_of(row) for row in rows]
    in_flight = [0] * len(rows)
    sending: list[_Flow] = []
    #: the flows of every port that have not been reported, in the order of posting
    posted: defaultdict[int, list[_Flow]] = defaultdict(list)
    #: when a computation ends or the last packet of a flow arrives
    events: list[tuple[int, int, int, _Flow | None]] = []
    next_slot = 0

    def send_round(index: int, now: int) -> None:
        nonlocal next_slot
        if not sending:
            next_slot = max(next_slot, now)
        _, rank, size, *_ = rows[index]
        for source in (rank, rank + 1):
            flow = _Flow(index, source, size // rounds_of(rows[index]), next(numbers))
            sending.append(flow)
            posted[source].append(flow)
        rounds_left[index] -= 1
        in_flight[index] = 2

    def open_slot(now: int) -> None:
        nonlocal next_slot
        for source in {flow.source for flow in sending}:
            sharing = [flow for flow in sending if flow.source == source]
            for flow in sharing:
                flow.credit += Fraction(1, len(sharing))
            chosen = max(sharing, key=lambda flow: (flow.credit, -flow.number))
            chosen.credit -= 1
            packet = min(PAYLOAD_BYTES, chosen.left_bytes)
            chosen.left_bytes -= packet
            if not chosen.left_bytes:
                sending.remove(chosen)
                arrives = now + slot_ps + PROPAGATION_PS + (packet + HEADER_BYTES) * ps_per_byte
                heapq.heappush(events, (arrives, next(numbers), chosen.operation, chosen))
        next_slot = now + slot_ps

    while len(ends) < len(rows):
        times = [events[0][0]] if events else []
        now = min([*times, next_slot] if sending else times, default=0)
        if sending and next_slot == now:
            open_slot(now)
        while events and events[0][0] == now:
            _, _, index, flow = heapq.heappop(events)
            if flow is None:
                ends[index] = now
                continue
            flow.arrived = True
            queue = posted[flow.source]
            while queue and queue[0].arrived:
                index = queue.pop(0).operation
                in_flight[index] -= 1
                if not in_flight[index] and not rounds_left[index]:
                    ends[index] = now
        for index in order:
            if index not in starts and earlier[index] <= ends.keys():
                starts[index] = now
                if rows[index][0] == "c":
                    done = now + 1_000 * rows[index][2]
                    heapq.heappush(events, (done, next(numbers), index, None))
            if index in starts and rounds_left[index] and not in_flight[index]:
                send_round(index, now)
        if sending and next_slot == now:
            open_slot(now)
    return [(starts[index], ends[index]) for index in range(len(rows))]
