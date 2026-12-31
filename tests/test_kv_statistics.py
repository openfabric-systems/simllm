"""The statistics of a KV pool over time, from small streams that one can follow by hand."""

from __future__ import annotations

import json
import random
from collections import Counter
from fractions import Fraction

import pytest

from simllm.core import (
    KvCacheAction,
    KvCacheWork,
    KvLifecycleLedger,
    KvPoolSpec,
    KvStatistics,
    KvTail,
    LatencyAttribution,
    RequestMetric,
    RequestPhase,
    kv_statistics_to_json,
)
from simllm.core.completion import AdditiveVisitTotals

BLOCK_TOKENS = 4
ALLOCATE, BIND_PREFIX, EVICT, RECOMPUTE, RELEASE, TOUCH, WRITE = (
    KvCacheAction[name]
    for name in ("ALLOCATE", "BIND_PREFIX", "EVICT", "RECOMPUTE", "RELEASE", "TOUCH", "WRITE")
)


def spec(**changes) -> KvPoolSpec:
    fields = {"pool_id": "kv", "block_bytes": 16, "block_tokens": BLOCK_TOKENS}
    return KvPoolSpec(**(fields | {"capacity_blocks": 6} | changes))


def work(action, request=None, blocks=(), span=(None, None), epoch=0, **more) -> KvCacheWork:
    return KvCacheWork(
        action, "kv", request_id=request, block_ids=tuple(blocks),
        token_start=span[0], token_end=span[1], placement_epoch=epoch, **more,
    )


def token(request, index, at_ps, latency_ps, tpot_ps=None) -> RequestMetric:
    return RequestMetric(
        request_id=request,
        phase=RequestPhase.DECODE,
        token_index=index,
        completed_at_ps=at_ps,
        latency_ps=latency_ps,
        ttft_ps=latency_ps if index == 1 else 0,
        tpot_ps=None if tpot_ps is None else Fraction(tpot_ps),
        attribution=LatencyAttribution(kernel_ps=latency_ps),
        additive_visit_totals=AdditiveVisitTotals(),
    )


class Engine:
    """A runtime's pool and the statistics that follow it."""

    def __init__(self, **changes) -> None:
        self.statistics = KvStatistics(spec(**changes))
        self.ledger = KvLifecycleLedger((spec(**changes),))

    def step(self, start_ps, end_ps, *works, metrics=(), finished=()) -> None:
        self.ledger.consume((str(index), item) for index, item in enumerate(works))
        self.statistics.step(
            works,
            self.ledger.report().pool("kv"),
            start_ps=start_ps,
            end_ps=end_ps,
            metrics=metrics,
            finished=finished,
        )

    def report(self):
        return self.statistics.report()


def test_a_tail_consists_of_values_that_occurred():
    assert KvTail.of([]) is None
    assert KvTail.of([7]) == KvTail(1, 7, 7, 7, 7)
    assert KvTail.of(range(100, 0, -1)) == KvTail(100, 50, 90, 99, 100)
    assert KvTail.of([1, 2, 3]) == KvTail(3, 2, 3, 3, 3)
    assert KvTail.of([Fraction(1, 3), Fraction(1, 2)]).p50 == Fraction(1, 3)
    draw = random.Random(3)
    for _ in range(50):
        values = [draw.randrange(20) for _ in range(draw.randrange(1, 40))]
        tail = KvTail.of(values)
        for percent, value in ((50, tail.p50), (90, tail.p90), (99, tail.p99)):
            enough = [
                item
                for item in set(values)
                if 100 * sum(other <= item for other in values) >= percent * len(values)
            ]
            assert value == min(enough)


# The pool over time


def test_blocks_come_back_when_the_last_step_ends_and_not_when_the_next_one_starts():
    engine = Engine()
    engine.step(
        100, 110,
        work(ALLOCATE, "a", ("0", "1"), epoch=1), work(WRITE, "a", ("0", "1"), (0, 6), epoch=1),
    )
    # "a" ended with the first step, which the engine reports 90 ps later
    engine.step(
        200, 230,
        work(RELEASE, "a", ("1", "0"), epoch=1),
        work(EVICT, None, ("0",), epoch=2, cause="capacity"),
        work(ALLOCATE, "b", ("2", "3", "0"), epoch=2),
        work(WRITE, "b", ("2", "3", "0"), (0, 9), epoch=2),
        finished=("a",),
    )
    told = engine.report()
    assert (told.started_at_ps, told.ended_at_ps) == (100, 230)
    # two blocks for 10 ps and three for 30 ps, with 6 and 9 tokens
    assert (told.live_block_ps, told.live_token_ps) == (110, 330)
    assert told.fragmentation == 1 - Fraction(330, 440)
    # one block with a cached text for the 90 ps in between
    assert told.cached_block_ps == 90
    assert (told.peak_live_blocks, told.peak_empty_slots) == (3, 3)
    assert told.evicted_blocks == 1
    assert told.eviction_age_ps == KvTail(1, 90, 90, 90, 90)
    assert told.eviction_idle_ps == told.eviction_lifetime_ps == KvTail(1, 100, 100, 100, 100)
    assert (told.written_tokens, told.found_tokens) == (15, 0)


def test_without_epochs_everything_happens_when_its_step_starts():
    engine = Engine()
    engine.step(100, 110, work(ALLOCATE, "a", ("0",)), work(WRITE, "a", ("0",), (0, 4)))
    engine.step(200, 230, work(RELEASE, "a", ("0",)), work(EVICT, None, ("0",), cause="capacity"))
    told = engine.report()
    # the block stays in use until the second step, and no state lasts no time
    assert (told.live_block_ps, told.cached_block_ps) == (100, 0)
    assert told.eviction_age_ps.max == 0 and told.eviction_lifetime_ps.max == 100


def test_a_hit_makes_a_block_younger_but_not_its_text():
    engine = Engine()
    engine.step(
        0, 10, work(ALLOCATE, "a", ("0",), epoch=1), work(WRITE, "a", ("0",), (0, 4), epoch=1)
    )
    engine.step(
        20, 30,
        work(RELEASE, "a", ("0",), epoch=1),
        work(BIND_PREFIX, "b", ("0",), (0, 4), epoch=2),
        work(TOUCH, "b", ("0",), epoch=2),
        work(ALLOCATE, "b", ("1",), epoch=2),
        work(WRITE, "b", ("0", "1"), (4, 5), epoch=2),
    )
    engine.step(
        50, 60, work(RELEASE, "b", ("1", "0"), epoch=2),
        work(EVICT, None, ("0",), epoch=3, cause="capacity"),
    )
    told = engine.report()
    ages = (told.eviction_age_ps, told.eviction_idle_ps, told.eviction_lifetime_ps)
    assert [age.max for age in ages] == [20, 30, 50]
    assert (told.found_tokens, told.written_tokens) == (4, 5)


@pytest.mark.parametrize("seed", range(6))
def test_the_sums_agree_with_a_look_at_every_picosecond(seed):
    """Play random requests, and count blocks and tokens once in every picosecond."""

    draw = random.Random(seed)
    engine = Engine(capacity_blocks=9)
    films: dict[int, tuple[int, int, int]] = {}
    held: dict[str, list[str]] = {}
    tokens: Counter[str] = Counter()
    cached: dict[str, int] = {}
    ages, now, number = [], 5, 0
    leaving: list[str] = []
    #: the newest epoch with an operation; a real step always writes some tokens
    shown = 0
    for epoch in range(1, 61):
        start = now + (draw.choice((0, 0, 3)) if held else 0)
        works = []
        released = {}
        for name in leaving:
            blocks = held.pop(name)
            works.append(work(RELEASE, name, reversed(blocks), epoch=shown))
            released |= {block: tokens.pop(block) for block in blocks}
        cached |= {block: now for block, count in released.items() if count == BLOCK_TOKENS}
        for at_ps in range(now, start):
            films[at_ps] = (sum(map(len, held.values())), len(cached), sum(tokens.values()))
        while sum(map(len, held.values())) < 6:
            name, number, shown = f"r{number}", number + 1, epoch
            count = draw.randrange(1, 11)
            blocks = []
            for block in map(str, range(9)):
                if len(blocks) < -(-count // BLOCK_TOKENS) and block not in tokens:
                    blocks.append(block)
                    tokens[block] = min(BLOCK_TOKENS, count - BLOCK_TOKENS * (len(blocks) - 1))
                    if block in cached:
                        works.append(work(EVICT, None, (block,), epoch=epoch, cause="capacity"))
                        ages.append(start - cached.pop(block))
            held[name] = blocks
            works.append(work(ALLOCATE, name, blocks, epoch=epoch))
            works.append(work(WRITE, name, blocks, (0, count), epoch=epoch))
        now = start + draw.randrange(1, 9)
        for at_ps in range(start, now):
            films[at_ps] = (sum(map(len, held.values())), len(cached), sum(tokens.values()))
        engine.step(start, now, *works)
        leaving = [name for name in held if draw.random() < 0.5]
    told = engine.report()
    live, idle, filled = (sum(column) for column in zip(*films.values(), strict=True))
    assert (told.live_block_ps, told.cached_block_ps, told.live_token_ps) == (live, idle, filled)
    assert len(films) == told.ended_at_ps - told.started_at_ps
    assert told.peak_live_blocks == max(blocks for blocks, _, _ in films.values())
    assert told.peak_empty_slots == max(
        BLOCK_TOKENS * blocks - count for blocks, _, count in films.values()
    )
    assert told.eviction_age_ps == KvTail.of(ages) and told.evicted_blocks == len(ages) > 20


# Requests that wait, lose their blocks and compute them again


def test_a_preemption_costs_a_wait_and_the_time_until_the_tokens_are_back():
    engine = Engine()
    statistics = engine.statistics
    statistics.arrive("a", 0)
    statistics.arrive("b", 3)
    engine.step(
        10, 20,
        work(ALLOCATE, "a", ("0", "1"), epoch=1), work(WRITE, "a", ("0", "1"), (0, 8), epoch=1),
        metrics=[token("a", 1, 20, 10)],
    )
    # "b" finds no blocks in two passes
    statistics.refuse("b", 20)
    engine.step(20, 30, metrics=[token("a", 2, 30, 10, 10)])
    statistics.refuse("b", 30)
    engine.step(
        30, 40,
        work(RELEASE, "a", ("1", "0"), epoch=3), work(RECOMPUTE, "a", (), (0, 8), epoch=3),
    )
    engine.step(
        40, 50,
        work(EVICT, None, ("1",), epoch=4, cause="capacity"),
        work(ALLOCATE, "b", ("1",), epoch=4), work(WRITE, "b", ("1",), (0, 3), epoch=4),
        metrics=[token("b", 1, 50, 10)],
    )
    # "a" comes back at 60 ps and has its last lost token at 90 ps
    engine.step(
        60, 70,
        work(RELEASE, "b", ("1",), epoch=4),
        work(BIND_PREFIX, "a", ("0",), (0, 4), epoch=5), work(TOUCH, "a", ("0",), epoch=5),
        work(ALLOCATE, "a", ("2",), epoch=5), work(WRITE, "a", ("0", "2"), (4, 6), epoch=5),
        finished=("b",),
    )
    engine.step(
        70, 90,
        work(ALLOCATE, "a", ("3",), epoch=6), work(WRITE, "a", ("2", "3"), (6, 9), epoch=6),
        metrics=[token("a", 3, 90, 60, 35)],
    )
    engine.step(90, 95, metrics=[token("a", 4, 95, 5, 25)])
    told = engine.report()
    first, second = told.requests
    assert (first.request_id, second.request_id) == ("a", "b")
    # the first token counts from the arrival, not from the first step
    assert (first.ttft_ps, second.ttft_ps) == (20, 47)
    assert (first.tpot_ps, first.longest_gap_ps) == (25, 60)
    assert (second.tpot_ps, second.longest_gap_ps) == (None, None)
    assert (first.preemptions, first.lost_tokens) == (1, 8)
    assert (first.refused_wait_ps, first.preempted_wait_ps, first.recompute_ps) == (0, 30, 30)
    assert (second.refused_wait_ps, second.preempted_wait_ps, second.recompute_ps) == (20, 0, 0)
    assert (told.preemptions, told.lost_tokens) == (1, 8)
    assert (told.rewritten_tokens, told.refound_tokens, told.missing_tokens) == (4, 4, 0)
    # "b" waits from 20 to 40 ps and "a" from 30 to 60 ps
    assert (told.refusals, told.blocked_ps) == (2, 40)
    assert told.capacity_wait_ps == KvTail(2, 20, 30, 30, 30)
    assert told.ttft_ps == KvTail(2, 20, 47, 47, 47)
    assert told.inter_token_ps == KvTail(3, 10, 60, 60, 60)
    assert told.tpot_ps == KvTail(1, 25, 25, 25, 25)


def preempted(engine: Engine) -> None:
    """Preempt request "a" at 10 ps, when it has two full blocks."""

    engine.step(0, 10, work(ALLOCATE, "a", ("0", "1")), work(WRITE, "a", ("0", "1"), (0, 8)))
    engine.step(10, 20, work(RELEASE, "a", ("1", "0")), work(RECOMPUTE, "a", (), (0, 8)))


def test_tokens_that_the_cache_still_has_cost_no_time():
    engine = Engine()
    preempted(engine)
    engine.step(
        20, 50,
        work(BIND_PREFIX, "a", ("0", "1"), (0, 8)), work(TOUCH, "a", ("0", "1")),
        work(ALLOCATE, "a", ("2",)), work(WRITE, "a", ("0", "1", "2"), (8, 9)),
    )
    (row,) = engine.report().requests
    assert (row.preempted_wait_ps, row.recompute_ps) == (10, 0)


def test_a_second_preemption_ends_the_first_recompute():
    engine = Engine()
    preempted(engine)
    evict = work(EVICT, None, ("0", "1"), cause="capacity")
    engine.step(30, 40, evict, work(ALLOCATE, "a", ("2",)), work(WRITE, "a", ("2",), (0, 3)))
    engine.step(45, 50, work(RELEASE, "a", ("2",)), work(RECOMPUTE, "a", (), (0, 3)))
    engine.step(50, 60, work(ALLOCATE, "a", ("2", "3")), work(WRITE, "a", ("2", "3"), (0, 7)))
    engine.step(60, 80, work(WRITE, "a", ("3",), (7, 8)))
    engine.step(80, 90)
    (row,) = engine.report().requests
    assert (row.preemptions, row.lost_tokens) == (2, 11)
    assert row.preempted_wait_ps == 20 + 5
    # from 30 to 45 ps, and from 50 ps until the eighth token at 80 ps
    assert row.recompute_ps == 15 + 30


def test_a_report_on_the_way_counts_what_goes_on_and_changes_nothing():
    engine = Engine()
    preempted(engine)
    (row,) = engine.report().requests
    assert (row.preempted_wait_ps, engine.report().blocked_ps) == (10, 10)
    evict = work(EVICT, None, ("0", "1"), cause="capacity")
    engine.step(20, 30, evict, work(ALLOCATE, "a", ("2",)), work(WRITE, "a", ("2",), (0, 3)))
    # a refusal of the next pass, which has not run yet
    engine.statistics.refuse("b", 35)
    told = engine.report()
    assert [row.recompute_ps for row in told.requests] == [10, 0]
    assert (told.missing_tokens, told.blocked_ps, told.capacity_wait_ps.count) == (5, 10, 1)
    engine.step(35, 50, work(ALLOCATE, "a", ("3",)), work(WRITE, "a", ("2", "3"), (3, 8)))
    told = engine.report()
    assert [row.recompute_ps for row in told.requests] == [30, 0]
    assert [row.refused_wait_ps for row in told.requests] == [0, 15]
    assert (told.blocked_ps, told.missing_tokens) == (25, 0)


def test_a_request_that_gives_up_computes_nothing_again():
    engine = Engine()
    preempted(engine)
    evict = work(EVICT, None, ("0", "1"), cause="capacity")
    engine.step(20, 30, evict, work(ALLOCATE, "a", ("2",)), work(WRITE, "a", ("2",), (0, 3)))
    engine.step(70, 80, work(RELEASE, "a", ("2",)), finished=("a",))
    told = engine.report()
    assert (told.requests[0].recompute_ps, told.missing_tokens) == (10, 5)


def test_a_request_that_gives_up_no_longer_waits():
    engine = Engine()
    preempted(engine)
    engine.statistics.refuse("b", 20)
    engine.step(20, 30)
    engine.step(70, 80, finished=("a", "b", "nobody"))
    told = engine.report()
    assert [(row.refused_wait_ps, row.preempted_wait_ps) for row in told.requests] == [
        (0, 20), (10, 0)
    ]
    assert (told.blocked_ps, told.missing_tokens) == (20, 8)


def test_without_an_arrival_the_first_token_counts_as_the_step_says():
    engine = Engine()
    engine.step(
        10, 30, work(ALLOCATE, "a", ("0",)), work(WRITE, "a", ("0",), (0, 4)),
        metrics=[token("a", 1, 30, 20)],
    )
    assert engine.report().requests[0].ttft_ps == 20


# What is not a run of one engine


def test_arrivals_come_once_and_before_the_first_step():
    engine = Engine()
    engine.statistics.arrive("a", 5)
    with pytest.raises(ValueError, match="'a' arrives twice"):
        engine.statistics.arrive("a", 5)
    engine.statistics.arrive("late", 50)
    with pytest.raises(ValueError, match="'late' arrives at 50 ps, after its first step at 10"):
        engine.step(10, 20, work(ALLOCATE, "late", ("0",)))
    engine = Engine()
    engine.step(10, 20, work(ALLOCATE, "b", ("0",)))
    with pytest.raises(ValueError, match="'b' arrives after its first step"):
        engine.statistics.arrive("b", 5)


def test_time_does_not_run_backward():
    engine = Engine()
    engine.step(10, 20, work(ALLOCATE, "a", ("0",), epoch=1))
    with pytest.raises(ValueError, match="starts at 19 ps, before the last one ended at 20 ps"):
        engine.step(19, 30)
    with pytest.raises(ValueError, match="ends at 29 ps, before its start at 30 ps"):
        engine.step(30, 29)
    with pytest.raises(ValueError, match="refused at 19 ps, before the last step ended at 20"):
        engine.statistics.refuse("b", 19)
    with pytest.raises(ValueError, match="an operation from 20 ps comes after one from 25 ps"):
        engine.step(
            25, 30, work(ALLOCATE, "b", ("1",), epoch=2), work(RELEASE, "a", ("0",), epoch=1)
        )


def test_an_operation_that_was_left_out_is_noticed():
    engine = Engine()
    works = [work(ALLOCATE, "a", ("0", "1")), work(WRITE, "a", ("0", "1"), (0, 5))]
    engine.ledger.consume((str(index), item) for index, item in enumerate(works))
    with pytest.raises(ValueError, match="live_tokens 0 and not 5"):
        engine.statistics.step(
            works[:1], engine.ledger.report().pool("kv"), start_ps=0, end_ps=1
        )
    # other pools of the same runtime do not matter
    engine = Engine()
    engine.statistics.step(
        [KvCacheWork(ALLOCATE, "other", request_id="a", block_ids=("0",))],
        engine.ledger.report().pool("kv"),
        start_ps=0,
        end_ps=1,
    )
    with pytest.raises(TypeError, match="must be a KvPoolSpec"):
        KvStatistics("kv")


# The forms of a report


def test_a_report_without_steps_is_empty():
    told = KvStatistics(spec()).report()
    assert (told.started_at_ps, told.ended_at_ps, told.requests) == (None, None, ())
    assert told.fragmentation is None and told.ttft_ps is None and told.blocked_ps == 0


def test_the_json_form_keeps_fractions_exact():
    engine = Engine()
    engine.step(
        0, 10, work(ALLOCATE, "a", ("0",)), work(WRITE, "a", ("0",), (0, 3)),
        metrics=[token("a", 2, 10, 5, Fraction(5, 3))],
    )
    told = json.loads(json.dumps(kv_statistics_to_json(engine.report())))
    assert told["schema"] == "simllm-kv-statistics-v1" and told["pool_id"] == "kv"
    assert told["fragmentation"] == {"numerator": 1, "denominator": 4}
    third = {"numerator": 5, "denominator": 3}
    assert told["tpot_ps"] == {"count": 1, "p50": third, "p90": third, "p99": third, "max": third}
    assert told["inter_token_ps"]["max"] == 5 and told["ttft_ps"] is None
    assert told["requests"] == [
        {
            "request_id": "a",
            "ttft_ps": None,
            "tpot_ps": third,
            "longest_gap_ps": 5,
            "preemptions": 0,
            "lost_tokens": 0,
            "refused_wait_ps": 0,
            "preempted_wait_ps": 0,
            "recompute_ps": 0,
        }
    ]
