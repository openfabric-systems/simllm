"""What a KV pool and its requests did over time.

The ledger in :mod:`simllm.core.kv` says what a pool holds and what moved, and it knows no
time. :class:`KvStatistics` follows the same operations together with the start and the end
of every step. It reports how full the pool was, how much room its blocks wasted, how old
the texts were that it evicted, how long requests waited for blocks, what a preemption cost
them, and the latencies that they saw. It decides nothing and changes no time.

A step's blocks and tokens count from its start, because a scheduler gives them out before
the model runs. A finished request gives its blocks back when its last step ends, but an
engine says so only together with its next scheduler pass. ``placement_epoch`` tells the two
apart. An operation with an epoch that an earlier step has already shown happened when the
last step ended. Every other one happens when its own step starts, and so does one with
epoch zero, which says nothing.

:class:`~simllm.backends.DeviceRuntimeStepSink` feeds the statistics that it is given. With
another runtime loop, call :meth:`KvStatistics.step` after every execution.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, fields, is_dataclass, replace
from fractions import Fraction
from typing import Any

from simllm.core.execution import KvCacheAction, KvCacheWork
from simllm.core.kv import KvLifecycleLedger, KvPoolAccounting, KvPoolSpec
from simllm.core.step import RequestMetric

#: Versioned name of the JSON form of a report.
KV_STATISTICS_SCHEMA = "simllm-kv-statistics-v1"

#: The operations that give blocks or tokens to a request.
_SERVING = frozenset(
    {
        KvCacheAction.ALLOCATE,
        KvCacheAction.BIND_PREFIX,
        KvCacheAction.TOUCH,
        KvCacheAction.RETAIN,
        KvCacheAction.WRITE,
    }
)


@dataclass(frozen=True)
class KvTail:
    """How some values are distributed.

    A percentile is the smallest value that so many percent of all values do not exceed, so
    it always is one of them.
    """

    count: int
    p50: int | Fraction
    p90: int | Fraction
    p99: int | Fraction
    max: int | Fraction

    @classmethod
    def of(cls, values: Iterable[int | Fraction]) -> KvTail | None:
        """Return the tail of some values, or ``None`` if there are none."""

        ordered = sorted(values)
        if not ordered:
            return None
        ranks = (-(-len(ordered) * percent // 100) for percent in (50, 90, 99))
        return cls(len(ordered), *(ordered[rank - 1] for rank in ranks), ordered[-1])


@dataclass(frozen=True)
class KvRequestStatistics:
    """What one request saw. A latency without tokens to measure it is ``None``."""

    request_id: str
    #: from its arrival to its first token
    ttft_ps: int | None
    #: the mean and the longest time between two of its tokens
    tpot_ps: Fraction | None
    longest_gap_ps: int | None
    #: how often it lost its blocks, and the tokens that it had then
    preemptions: int
    lost_tokens: int
    #: how long it waited for blocks before its first preemption, and after one
    refused_wait_ps: int
    preempted_wait_ps: int
    #: from its return after a preemption until it had computed its lost tokens again
    recompute_ps: int


@dataclass(frozen=True)
class KvStatisticsReport:
    """What a pool and its requests did from the start of the first step to the end of the last.

    ``live_block_ps``, ``cached_block_ps`` and ``live_token_ps`` are numbers of blocks or
    tokens, summed over this time.
    """

    pool_id: str
    started_at_ps: int | None
    ended_at_ps: int | None
    #: blocks in use, blocks that only hold a cached text, and the tokens in those in use
    live_block_ps: int
    cached_block_ps: int
    live_token_ps: int
    #: the most blocks in use, and the most token slots in them that held nothing
    peak_live_blocks: int
    peak_empty_slots: int
    #: the share of the token slots in use that held nothing
    fragmentation: Fraction | None
    #: evicted blocks, and the times since their last release, since their last allocation
    #: or hit, and since their allocation
    evicted_blocks: int
    eviction_age_ps: KvTail | None
    eviction_idle_ps: KvTail | None
    eviction_lifetime_ps: KvTail | None
    #: tokens that steps computed, and tokens that requests found in the cache
    written_tokens: int
    found_tokens: int
    #: preemptions, the tokens that the requests had then, and what became of these
    preemptions: int
    lost_tokens: int
    rewritten_tokens: int
    refound_tokens: int
    missing_tokens: int
    #: how often the pool refused blocks to a waiting request
    refusals: int
    #: how long at least one request waited for blocks, and how long each of them did
    blocked_ps: int
    capacity_wait_ps: KvTail | None
    ttft_ps: KvTail | None
    tpot_ps: KvTail | None
    inter_token_ps: KvTail | None
    #: in the order in which the statistics heard of them
    requests: tuple[KvRequestStatistics, ...]


@dataclass
class _Block:
    allocated_at_ps: int
    #: its last allocation or hit
    used_at_ps: int
    released_at_ps: int


@dataclass
class _Request:
    arrived_at_ps: int | None = None
    #: whether a scheduler pass has had to do with it
    scheduled: bool = False
    ttft_ps: int | None = None
    tpot_ps: Fraction | None = None
    longest_gap_ps: int | None = None
    preemptions: int = 0
    lost_tokens: int = 0
    refused_wait_ps: int = 0
    preempted_wait_ps: int = 0
    recompute_ps: int = 0
    #: since when it waits for blocks, and since when it gets lost tokens back
    waiting_since_ps: int | None = None
    recomputing_since_ps: int | None = None

    def stop_waiting(self, at_ps: int) -> tuple[int, int] | None:
        """End the wait for blocks and return it."""

        since_ps, self.waiting_since_ps = self.waiting_since_ps, None
        if since_ps is None:
            return None
        if self.preemptions:
            self.preempted_wait_ps += at_ps - since_ps
        else:
            self.refused_wait_ps += at_ps - since_ps
        return since_ps, at_ps

    def stop_recomputing(self, at_ps: int) -> None:
        since_ps, self.recomputing_since_ps = self.recomputing_since_ps, None
        if since_ps is not None:
            self.recompute_ps += at_ps - since_ps


class KvStatistics:
    """Follow one pool from its first operation on.

    The statistics replay the operations on a pool of their own. After every step they
    compare it with the runtime's, so they notice an operation that was left out.
    """

    def __init__(self, spec: KvPoolSpec) -> None:
        if not isinstance(spec, KvPoolSpec):
            raise TypeError("spec must be a KvPoolSpec")
        self._spec = spec
        # What single layers read and write does not change what the pool holds, so the
        # replay leaves it out and needs no layers.
        self._ledger = KvLifecycleLedger((replace(spec, num_layers=None),))
        self._blocks: dict[str, _Block] = {}
        self._requests: dict[str, _Request] = {}
        self._newest_epoch = 0
        self._started_at_ps: int | None = None
        self._ended_at_ps: int | None = None
        #: up to when the sums over time count
        self._summed_to_ps = 0
        self._live_block_ps = 0
        self._cached_block_ps = 0
        self._live_token_ps = 0
        self._peak_live_blocks = 0
        self._peak_empty_slots = 0
        self._eviction_ages_ps: list[int] = []
        self._eviction_idles_ps: list[int] = []
        self._eviction_lifetimes_ps: list[int] = []
        self._written_tokens = 0
        self._refusals = 0
        self._waits: list[tuple[int, int]] = []
        self._gaps_ps: list[int] = []

    @property
    def spec(self) -> KvPoolSpec:
        """The pool that these statistics follow."""

        return self._spec

    # -- what an engine tells ----------------------------------------------

    def arrive(self, request_id: str, at_ps: int) -> None:
        """Say when a request arrived, so its first token counts from then.

        Without it, the first token counts as in the metrics of the step that samples it.
        """

        request = self._requests.setdefault(request_id, _Request())
        if request.arrived_at_ps is not None:
            raise ValueError(f"request {request_id!r} arrives twice")
        if request.scheduled:
            raise ValueError(f"request {request_id!r} arrives after its first step")
        request.arrived_at_ps = at_ps

    def refuse(self, request_id: str, at_ps: int) -> None:
        """Say that a scheduler pass had no blocks for a waiting request.

        The pass comes after the last step, so this comes before the pass's own step.
        """

        if self._ended_at_ps is not None and at_ps < self._ended_at_ps:
            raise ValueError(
                f"request {request_id!r} is refused at {at_ps} ps, before the last step "
                f"ended at {self._ended_at_ps} ps"
            )
        request = self._schedule(request_id, at_ps)
        self._refusals += 1
        if request.waiting_since_ps is None:
            request.waiting_since_ps = at_ps

    def step(
        self,
        works: Iterable[KvCacheWork],
        accounting: KvPoolAccounting,
        *,
        start_ps: int,
        end_ps: int,
        metrics: Iterable[RequestMetric] = (),
        finished: Iterable[str] = (),
    ) -> None:
        """Follow one step.

        ``works`` are its KV operations in their order, and ``accounting`` is the runtime's
        row for the pool after them. ``metrics`` are the tokens that the step sampled.
        ``finished`` names requests that ended before it, also those that gave up waiting.
        """

        last_end_ps = start_ps if self._ended_at_ps is None else self._ended_at_ps
        if start_ps < last_end_ps:
            raise ValueError(
                f"a step starts at {start_ps} ps, before the last one ended at {last_end_ps} ps"
            )
        if end_ps < start_ps:
            raise ValueError(f"a step ends at {end_ps} ps, before its start at {start_ps} ps")
        if self._started_at_ps is None:
            self._started_at_ps = self._summed_to_ps = start_ps
        for request_id in finished:
            request = self._requests.get(request_id)
            if request is not None:
                self._keep(request.stop_waiting(last_end_ps))
                request.stop_recomputing(last_end_ps)
        known = self._newest_epoch
        restored: list[_Request] = []
        for work in works:
            if work.pool_id != self._spec.pool_id or self._is_of_one_layer(work):
                continue
            epoch = work.placement_epoch
            self._follow(work, last_end_ps if 0 < epoch <= known else start_ps, restored)
            self._newest_epoch = max(self._newest_epoch, epoch)
        self._let_pass(end_ps)
        self._ended_at_ps = end_ps
        for request in restored:
            request.stop_recomputing(end_ps)
        self._compare(accounting)
        for metric in metrics:
            self._sample(metric)

    # -- what a study reads ------------------------------------------------

    def report(self) -> KvStatisticsReport:
        """Return the statistics up to the end of the last step.

        A wait or a recompute that still goes on counts up to then.
        """

        end_ps = self._ended_at_ps
        rows: list[KvRequestStatistics] = []
        waits = list(self._waits)
        for request_id, state in self._requests.items():
            request = replace(state)
            if end_ps is not None:
                wait = request.stop_waiting(max(end_ps, request.waiting_since_ps or 0))
                if wait is not None:
                    waits.append(wait)
                request.stop_recomputing(end_ps)
            rows.append(
                KvRequestStatistics(
                    request_id=request_id,
                    ttft_ps=request.ttft_ps,
                    tpot_ps=request.tpot_ps,
                    longest_gap_ps=request.longest_gap_ps,
                    preemptions=request.preemptions,
                    lost_tokens=request.lost_tokens,
                    refused_wait_ps=request.refused_wait_ps,
                    preempted_wait_ps=request.preempted_wait_ps,
                    recompute_ps=request.recompute_ps,
                )
            )
        pool = self._pool()
        slots = self._live_block_ps * self._spec.block_tokens
        capacity_waits = (row.refused_wait_ps + row.preempted_wait_ps for row in rows)
        return KvStatisticsReport(
            pool_id=self._spec.pool_id,
            started_at_ps=self._started_at_ps,
            ended_at_ps=end_ps,
            live_block_ps=self._live_block_ps,
            cached_block_ps=self._cached_block_ps,
            live_token_ps=self._live_token_ps,
            peak_live_blocks=self._peak_live_blocks,
            peak_empty_slots=self._peak_empty_slots,
            fragmentation=Fraction(slots - self._live_token_ps, slots) if slots else None,
            evicted_blocks=len(self._eviction_ages_ps),
            eviction_age_ps=KvTail.of(self._eviction_ages_ps),
            eviction_idle_ps=KvTail.of(self._eviction_idles_ps),
            eviction_lifetime_ps=KvTail.of(self._eviction_lifetimes_ps),
            written_tokens=self._written_tokens,
            found_tokens=pool.prefix_hit_tokens,
            preemptions=sum(row.preemptions for row in rows),
            lost_tokens=pool.recomputed_tokens,
            rewritten_tokens=pool.rewritten_tokens,
            refound_tokens=pool.refound_tokens,
            missing_tokens=pool.missing_tokens,
            refusals=self._refusals,
            blocked_ps=_covered(waits),
            capacity_wait_ps=KvTail.of(wait for wait in capacity_waits if wait),
            ttft_ps=KvTail.of(row.ttft_ps for row in rows if row.ttft_ps is not None),
            tpot_ps=KvTail.of(row.tpot_ps for row in rows if row.tpot_ps is not None),
            inter_token_ps=KvTail.of(self._gaps_ps),
            requests=tuple(rows),
        )

    # -- the replay --------------------------------------------------------

    def _pool(self) -> KvPoolAccounting:
        return self._ledger.report().pool(self._spec.pool_id)

    def _is_of_one_layer(self, work: KvCacheWork) -> bool:
        return (
            self._spec.num_layers is not None
            and work.layer is not None
            and work.action in (KvCacheAction.READ, KvCacheAction.WRITE)
        )

    def _schedule(self, request_id: str, at_ps: int) -> _Request:
        """Return a request that a scheduler pass has to do with."""

        request = self._requests.setdefault(request_id, _Request())
        if request.arrived_at_ps is not None and at_ps < request.arrived_at_ps:
            raise ValueError(
                f"request {request_id!r} arrives at {request.arrived_at_ps} ps, after its "
                f"first step at {at_ps} ps"
            )
        request.scheduled = True
        return request

    def _follow(self, work: KvCacheWork, at_ps: int, restored: list[_Request]) -> None:
        """Replay one operation at its time.

        A request whose last lost tokens this step computes again joins ``restored``.
        """

        self._let_pass(at_ps)
        demand = self._ledger.observe(work, operation_id="replay")
        action, blocks = work.action, self._blocks
        if action in _SERVING:
            request = self._schedule(work.request_id, at_ps)
            self._keep(request.stop_waiting(at_ps))
            missing = self._ledger.missing_tokens(self._spec.pool_id, work.request_id)
            if missing or demand.restored_tokens:
                if request.recomputing_since_ps is None:
                    request.recomputing_since_ps = at_ps
                if not missing and action is KvCacheAction.WRITE:
                    restored.append(request)
                elif not missing:
                    request.stop_recomputing(at_ps)
        if action is KvCacheAction.ALLOCATE:
            for block_id in work.block_ids:
                blocks[block_id] = _Block(at_ps, at_ps, at_ps)
        elif action in (KvCacheAction.TOUCH, KvCacheAction.RETAIN):
            for block_id in work.block_ids:
                blocks[block_id].used_at_ps = at_ps
        elif action is KvCacheAction.RELEASE:
            for block_id in work.block_ids:
                blocks[block_id].released_at_ps = at_ps
        elif action is KvCacheAction.EVICT:
            for block_id in work.block_ids:
                block = blocks[block_id]
                self._eviction_ages_ps.append(at_ps - block.released_at_ps)
                self._eviction_idles_ps.append(at_ps - block.used_at_ps)
                self._eviction_lifetimes_ps.append(at_ps - block.allocated_at_ps)
        elif action is KvCacheAction.WRITE and work.token_end is not None:
            self._written_tokens += work.token_end - work.token_start
        elif action is KvCacheAction.RECOMPUTE:
            request = self._schedule(work.request_id, at_ps)
            request.stop_recomputing(at_ps)
            request.preemptions += 1
            request.lost_tokens += work.token_end - work.token_start
            request.waiting_since_ps = at_ps

    def _let_pass(self, until_ps: int) -> None:
        """Add up what the pool holds up to an event."""

        span_ps = until_ps - self._summed_to_ps
        if span_ps < 0:
            raise ValueError(
                f"an operation from {until_ps} ps comes after one from {self._summed_to_ps} ps"
            )
        if not span_ps:
            return
        pool = self._pool()
        self._live_block_ps += pool.live_blocks * span_ps
        self._cached_block_ps += pool.reclaimable_blocks * span_ps
        self._live_token_ps += pool.live_tokens * span_ps
        empty_slots = pool.live_blocks * pool.block_tokens - pool.live_tokens
        self._peak_live_blocks = max(self._peak_live_blocks, pool.live_blocks)
        self._peak_empty_slots = max(self._peak_empty_slots, empty_slots)
        self._summed_to_ps = until_ps

    def _keep(self, wait: tuple[int, int] | None) -> None:
        if wait is not None:
            self._waits.append(wait)

    def _compare(self, accounting: KvPoolAccounting) -> None:
        """Refuse a pool that the operations do not lead to."""

        # the bytes include what single layers moved
        ours = replace(
            self._pool(),
            read_bytes=accounting.read_bytes,
            write_bytes=accounting.write_bytes,
            rewritten_bytes=accounting.rewritten_bytes,
        )
        if ours == accounting:
            return
        other = ", ".join(
            f"{item.name} {getattr(ours, item.name)} and not {getattr(accounting, item.name)}"
            for item in fields(ours)
            if getattr(ours, item.name) != getattr(accounting, item.name)
        )
        raise ValueError(
            f"the operations of KV pool {self._spec.pool_id!r} lead to another pool than the "
            f"runtime's: {other}"
        )

    def _sample(self, metric: RequestMetric) -> None:
        request = self._requests.setdefault(metric.request_id, _Request())
        request.tpot_ps = metric.tpot_ps
        if metric.token_index > 1:
            self._gaps_ps.append(metric.latency_ps)
            request.longest_gap_ps = max(metric.latency_ps, request.longest_gap_ps or 0)
        elif request.arrived_at_ps is None:
            request.ttft_ps = metric.ttft_ps
        else:
            request.ttft_ps = metric.completed_at_ps - request.arrived_at_ps


def _covered(intervals: Iterable[tuple[int, int]]) -> int:
    """Return the time that at least one interval covers."""

    covered_ps, reached_ps = 0, 0
    for since_ps, until_ps in sorted(intervals):
        reached_ps = max(reached_ps, since_ps)
        covered_ps += max(until_ps - reached_ps, 0)
        reached_ps = max(reached_ps, until_ps)
    return covered_ps


def kv_statistics_to_json(report: KvStatisticsReport) -> dict[str, Any]:
    """Return a report as ``json`` writes it. An exact fraction becomes its two parts."""

    return {"schema": KV_STATISTICS_SCHEMA, **_plain(report)}


def _plain(value: Any) -> Any:
    if isinstance(value, Fraction):
        return {"numerator": value.numerator, "denominator": value.denominator}
    if is_dataclass(value):
        return {item.name: _plain(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


__all__ = [
    "KV_STATISTICS_SCHEMA",
    "KvRequestStatistics",
    "KvStatistics",
    "KvStatisticsReport",
    "KvTail",
    "kv_statistics_to_json",
]
