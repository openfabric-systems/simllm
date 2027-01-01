"""What becomes of the tokens that a preemption takes: the ledger's account of them."""

from __future__ import annotations

import random
from itertools import pairwise

import pytest

from simllm.core import KvCacheAction, KvCacheWork, KvLifecycleLedger, KvPoolSpec
from simllm.core.kv_lost_tokens import LostTokens, tokens_in

LAYERS = 3
BLOCK_TOKENS = 4
#: of one token in one layer
TOKEN_BYTES = 6

ALLOCATE, BIND_PREFIX, EVICT = (
    KvCacheAction.ALLOCATE, KvCacheAction.BIND_PREFIX, KvCacheAction.EVICT
)
READ, RECOMPUTE, RELEASE = KvCacheAction.READ, KvCacheAction.RECOMPUTE, KvCacheAction.RELEASE
RETAIN, TOUCH, WRITE = KvCacheAction.RETAIN, KvCacheAction.TOUCH, KvCacheAction.WRITE
FREE = KvCacheAction.FREE


def ledger(*, layers=LAYERS, blocks=8) -> KvLifecycleLedger:
    return KvLifecycleLedger(
        (
            KvPoolSpec(
                pool_id="kv",
                block_bytes=BLOCK_TOKENS * TOKEN_BYTES * LAYERS,
                block_tokens=BLOCK_TOKENS,
                capacity_blocks=blocks,
                num_layers=layers,
            ),
        )
    )


def work(action, request=None, blocks=(), span=(None, None), **more) -> KvCacheWork:
    return KvCacheWork(
        action, "kv", request_id=request, block_ids=tuple(blocks),
        token_start=span[0], token_end=span[1], **more,
    )


def by_layers(request, blocks, *cuts) -> list[KvCacheWork]:
    """Give a request new tokens. Every layer writes them, in one piece between two cuts."""

    accesses = [(WRITE, *span) for span in pairwise(cuts)] + [(READ, 0, cuts[-1])]
    return [
        work(WRITE, request, blocks, (cuts[0], cuts[-1])),
        *(
            work(
                action,
                request,
                blocks[start // BLOCK_TOKENS : -(-end // BLOCK_TOKENS)],
                (start, end),
                layer=layer,
                byte_count=(end - start) * TOKEN_BYTES,
            )
            for layer in range(LAYERS)
            for action, start, end in accesses
        ),
    ]


def follow(pools: KvLifecycleLedger, works):
    """Let the ledger consume one step and return its row and the demands."""

    demands = pools.consume((str(index), item) for index, item in enumerate(works))
    return pools.report().pool("kv"), demands


def account(row) -> tuple[int, ...]:
    return (
        row.recomputed_tokens,
        row.rewritten_tokens,
        row.rewritten_bytes,
        row.refound_tokens,
        row.missing_tokens,
    )


# The tokens of single requests


def test_missing_tokens_are_a_set_of_every_request():
    lost = LostTokens()
    lost.lose("a", 0, 10)
    lost.lose("b", 0, 3)
    assert (lost.count, lost.of("a"), lost.of("b"), lost.of("c")) == (13, 10, 3, 0)
    # tokens that never were lost do not come back
    assert lost.bring_back("a", 4, 6) == ((4, 6),)
    assert lost.bring_back("a", 5, 20) == ((6, 10),)
    assert lost.bring_back("c", 0, 5) == ()
    assert (lost.count, lost.of("a")) == (7, 4)
    copy = lost.clone()
    assert copy.bring_back("a", 0, 4) == ((0, 4),)
    assert (copy.count, copy.of("a"), lost.count, lost.of("a")) == (3, 0, 7, 4)


@pytest.mark.parametrize("seed", range(8))
def test_intervals_agree_with_plain_sets(seed):
    draw = random.Random(seed)
    lost, missing = LostTokens(), {"a": set(), "b": set()}
    for _ in range(300):
        request = draw.choice("ab")
        start = draw.randrange(40)
        end = start + draw.randrange(1, 12)
        tokens = set(range(start, end))
        if draw.random() < 0.5:
            lost.lose(request, start, end)
            missing[request] |= tokens
        else:
            back = lost.bring_back(request, start, end)
            assert {token for span in back for token in range(*span)} == tokens & missing[request]
            assert tokens_in(back, 0, 100) == len(tokens & missing[request])
            missing[request] -= tokens
        assert {name: lost.of(name) for name in missing} == {
            name: len(tokens) for name, tokens in missing.items()
        }
        assert lost.count == sum(map(len, missing.values()))


# A pool that moves the bytes of all layers at once


def test_writes_and_hits_bring_lost_tokens_back():
    pools = ledger(layers=None)
    token = TOKEN_BYTES * LAYERS
    follow(
        pools,
        [
            work(ALLOCATE, "a", ("0", "1", "2")),
            work(WRITE, "a", ("0", "1", "2"), (0, 10), byte_count=10 * token),
        ],
    )
    row, _ = follow(pools, [work(RELEASE, "a", ("2", "1", "0")), work(RECOMPUTE, "a", (), (0, 10))])
    assert account(row) == (10, 0, 0, 0, 10)
    assert pools.missing_tokens("kv", "a") == 10
    row, demands = follow(
        pools,
        [
            work(BIND_PREFIX, "a", ("0",), (0, 4)),
            work(TOUCH, "a", ("0",)),
            work(ALLOCATE, "a", ("3", "4", "5")),
            work(WRITE, "a", ("0", "3", "4", "5"), (4, 13), byte_count=9 * token),
        ],
    )
    assert account(row) == (10, 6, 6 * token, 4, 0)
    assert [(item.restored_tokens, item.restored_bytes) for item in demands] == [
        (4, 0), (0, 0), (0, 0), (6, 6 * token)
    ]
    # the bytes of a write do not change by it
    assert row.write_bytes == 19 * token and demands[-1].byte_count == 9 * token


def test_a_hit_brings_back_no_more_than_was_lost():
    """Request "a" loses the first block of a prompt that "b" has computed further."""

    pools = ledger(layers=None)
    works = [work(ALLOCATE, "a", ("0",)), work(WRITE, "a", ("0",), (0, 4))]
    works += [work(ALLOCATE, "b", ("1", "2")), work(WRITE, "b", ("1", "2"), (0, 8))]
    works += [work(RELEASE, "a", ("0",)), work(RECOMPUTE, "a", (), (0, 4))]
    follow(pools, works)
    row, demands = follow(
        pools,
        [work(BIND_PREFIX, "a", ("1", "2"), (0, 8)), work(RETAIN, "a", ("1", "2"))],
    )
    assert (row.prefix_hit_tokens, demands[0].restored_tokens) == (8, 4)
    assert account(row) == (4, 0, 0, 4, 0)


def test_a_plain_pool_takes_what_its_stream_declares():
    pools = ledger(layers=None)
    works = [work(ALLOCATE, "a", ("0", "1")), work(WRITE, "a", ("0", "1"), (0, 5), byte_count=90)]
    row, _ = follow(pools, works)
    # nobody has to have had the tokens, and what is lost twice is missing once
    follow(pools, [work(RECOMPUTE, "a", (), (0, 30))])
    row, _ = follow(pools, [work(RECOMPUTE, "a", (), (20, 40))])
    assert account(row) == (50, 0, 0, 0, 40)
    # a write that does not say which tokens it has brings none back
    row, demands = follow(pools, [work(WRITE, "a", ("1",), byte_count=18)])
    assert account(row) == (50, 0, 0, 0, 40) and demands[0].restored_tokens == 0
    # the tokens may arrive with a transfer, whose bytes are in another pool
    row, demands = follow(
        pools, [work(ALLOCATE, "a", ("2",)), work(WRITE, "a", ("2",), (6, 10))]
    )
    assert account(row) == (50, 4, 0, 0, 36)
    assert (demands[1].restored_tokens, demands[1].restored_bytes) == (4, 0)


# A pool that takes its bytes from single layers


def test_every_layer_says_which_of_its_bytes_a_preemption_cost():
    pools = ledger()
    follow(pools, [work(ALLOCATE, "a", ("0", "1", "2")), *by_layers("a", "012", 0, 10)])
    row, _ = follow(pools, [work(RELEASE, "a", ("2", "1", "0")), work(RECOMPUTE, "a", (), (0, 10))])
    assert account(row) == (10, 0, 0, 0, 10)
    works = [
        work(BIND_PREFIX, "a", ("0",), (0, 4)),
        work(TOUCH, "a", ("0",)),
        work(EVICT, None, ("1",), cause="capacity"),
        work(ALLOCATE, "a", ("3", "4", "5")),
        # tokens 4 to 9 were lost, and 10 to 12 are new
        *by_layers("a", ("0", "3", "4", "5"), 4, 8, 13),
    ]
    row, demands = follow(pools, works)
    assert account(row) == (10, 6, 6 * TOKEN_BYTES * LAYERS, 4, 0)
    told = [
        (item.layer, item.token_start, demand.restored_tokens, demand.restored_bytes)
        for item, demand in zip(works, demands)
        if item.action is WRITE
    ]
    assert told == [
        (None, 4, 6, 0),
        *(
            line
            for layer in range(LAYERS)
            for line in ((layer, 4, 4, 4 * TOKEN_BYTES), (layer, 8, 2, 2 * TOKEN_BYTES))
        ),
    ]
    assert all(item.restored_tokens == 0 for item in demands if item.action is READ)


def test_a_request_can_lose_its_tokens_again_before_all_are_back():
    pools = ledger()
    follow(pools, [work(ALLOCATE, "a", ("0", "1", "2")), *by_layers("a", "012", 0, 10)])
    follow(pools, [work(RELEASE, "a", ("0", "1", "2")), work(RECOMPUTE, "a", (), (0, 10))])
    evict = work(EVICT, None, ("0", "1"), cause="capacity")
    row, _ = follow(pools, [evict, work(ALLOCATE, "a", ("3", "4")), *by_layers("a", "34", 0, 6)])
    assert account(row) == (10, 6, 6 * TOKEN_BYTES * LAYERS, 0, 4)
    row, _ = follow(pools, [work(RELEASE, "a", ("3", "4")), work(RECOMPUTE, "a", (), (0, 6))])
    assert account(row) == (16, 6, 6 * TOKEN_BYTES * LAYERS, 0, 10)
    # the tokens stay missing if the request never returns
    row, _ = follow(pools, [work(ALLOCATE, "b", ("5",)), *by_layers("b", "5", 0, 4)])
    assert row.missing_tokens == pools.missing_tokens("kv", "a") == 10


LOST = work(RECOMPUTE, "a", (), (0, 10))
GIVEN = work(RELEASE, "a", ("2", "1", "0"))
OTHER = by_layers("b", ("3", "4"), 5, 6)


@pytest.mark.parametrize(
    ("works", "message"),
    [
        ([GIVEN, work(RECOMPUTE, "a", (), (0, 9)), *OTHER], r"\[0, 9\) again, but it had"),
        ([GIVEN, work(RECOMPUTE, "a", (), (0, 11)), *OTHER], r"\[0, 11\) again"),
        ([GIVEN, work(RECOMPUTE, "a", (), (1, 10)), *OTHER], r"\[1, 10\) again"),
        ([LOST, GIVEN, *OTHER], "has not given its blocks back"),
        ([GIVEN, work(RECOMPUTE, "b", (), (0, 5)), *OTHER], "request 'b' has to compute"),
        ([GIVEN, LOST, LOST, *OTHER], "has not given its blocks back"),
    ],
)
def test_a_request_loses_what_it_had_and_only_after_its_blocks(works, message):
    pools = ledger()
    follow(
        pools,
        [
            work(ALLOCATE, "a", ("0", "1", "2")),
            *by_layers("a", "012", 0, 10),
            work(ALLOCATE, "b", ("3", "4")),
            *by_layers("b", "34", 0, 5),
        ],
    )
    before = pools.report()
    with pytest.raises(ValueError, match=message):
        follow(pools.clone(), works)
    assert pools.report() == before
    row, _ = follow(pools, [GIVEN, LOST, *OTHER])
    assert account(row) == (10, 0, 0, 0, 10)


def test_a_copy_in_the_middle_of_a_step_knows_what_was_lost():
    pools = ledger()
    follow(pools, [work(ALLOCATE, "a", ("0", "1", "2")), *by_layers("a", "012", 0, 10)])
    pools.observe(GIVEN, operation_id="given")
    copy = pools.clone()
    for one in (copy, pools):
        one.observe(LOST, operation_id="lost")
    evict = work(EVICT, None, ("0", "1"), cause="capacity")
    commit, *layers = by_layers("a", "345", 0, 11)
    for item in (evict, work(ALLOCATE, "a", ("3", "4", "5")), commit):
        pools.observe(item, operation_id="again")
    copy = pools.clone()
    for one in (copy, pools):
        told = [one.observe(item, operation_id="layer").restored_tokens for item in layers]
        # every layer writes, and then it reads
        assert told == [10, 0] * LAYERS


def test_a_recompute_belongs_to_the_step_of_its_release():
    pools = ledger()
    follow(pools, [work(ALLOCATE, "a", ("0", "1", "2")), *by_layers("a", "012", 0, 10)])
    follow(pools, [GIVEN])
    with pytest.raises(ValueError, match="in this step"):
        follow(pools, [LOST])


# A request that exchanges blocks for others with the same text


def same_text_twice() -> KvLifecycleLedger:
    """Requests "a" and "b" have computed the same eight tokens, each in blocks of its own."""

    pools = ledger()
    works = [work(ALLOCATE, "a", ("0", "1", "2")), *by_layers("a", "012", 0, 10)]
    works += [work(ALLOCATE, "b", ("3", "4", "5")), *by_layers("b", "345", 0, 9)]
    follow(pools, works)
    return pools


GIVES = [work(RELEASE, "b", ("4", "3")), work(FREE, "b", ("3", "4"))]
TAKES = [work(RETAIN, "b", ("0", "1"))]
GOES_ON = by_layers("b", "015", 9, 10)
ENDS = work(RELEASE, "b", ("5", "1", "0"))


def test_a_request_that_exchanged_blocks_can_sit_out_steps_and_lose_its_tokens():
    pools = same_text_twice()
    row, _ = follow(pools, [*GIVES, *TAKES, *by_layers("a", "012", 10, 11)])
    assert (row.live_blocks, row.live_tokens) == (4, 12)
    follow(pools, by_layers("a", "012", 11, 12))
    with pytest.raises(ValueError, match=r"\[0, 8\) again, but it had \[0, 9\)"):
        follow(pools.clone(), [ENDS, work(RECOMPUTE, "b", (), (0, 8))])
    row, _ = follow(pools, [ENDS, work(RECOMPUTE, "b", (), (0, 9))])
    assert account(row) == (9, 0, 0, 0, 9)
    assert (row.live_blocks, pools.missing_tokens("kv", "b")) == (3, 9)


@pytest.mark.parametrize("between", [0, 1, 2])
def test_an_exchange_changes_nothing_for_the_next_tokens(between):
    pools = same_text_twice()
    works = [*GIVES, *TAKES]
    if between:
        follow(pools, works)
        works = []
    for _ in range(between - 1):
        follow(pools, [])
    row, _ = follow(pools, [*works, *GOES_ON])
    assert (row.live_blocks, row.live_tokens, row.freed_blocks) == (4, 12, 2)
    assert account(row) == (0, 0, 0, 0, 0)


def test_a_request_can_exchange_all_its_blocks_in_parts():
    pools = ledger()
    works = [work(ALLOCATE, "a", ("0", "1")), *by_layers("a", "01", 0, 8)]
    follow(pools, [*works, work(ALLOCATE, "b", ("3", "4")), *by_layers("b", "34", 0, 8)])
    # request "a" ends, so nobody uses its blocks when "b" takes them
    works = [work(RELEASE, "a", ("1", "0")), work(RELEASE, "b", ("4",)), work(RELEASE, "b", ("3",))]
    works += [work(FREE, "b", ("3", "4")), work(TOUCH, "b", ("0",)), work(TOUCH, "b", ("1",))]
    follow(pools, works)
    row, _ = follow(pools, [work(ALLOCATE, "b", ("5",)), *by_layers("b", "015", 8, 9)])
    assert (row.live_blocks, row.live_tokens, row.reclaimable_blocks) == (3, 9, 0)


@pytest.mark.parametrize(
    ("works", "message"),
    [
        (GIVES, r"gave back 2 of the 3 blocks with its 9 tokens and took no others"),
        ([*GIVES, work(RETAIN, "b", ("0",))], "gave back 1 of the 3 blocks"),
        ([*GIVES, work(RECOMPUTE, "b", (), (0, 9))], "given back only 2 of its 3 blocks"),
        ([*GIVES, *TAKES, work(RECOMPUTE, "b", (), (0, 9))], "has not given its blocks back"),
        ([*GIVES, *by_layers("b", "5", 9, 10)], "its blocks hold 1 tokens"),
        ([*GIVES, *by_layers("b", "015", 9, 10)], "does not hold"),
        ([*GIVES, *TAKES, GOES_ON[1]], "has no new tokens left to write"),
    ],
)
def test_an_exchange_has_to_be_complete(works, message):
    pools = same_text_twice()
    before = pools.report()
    with pytest.raises(ValueError, match=message):
        follow(pools.clone(), works)
    assert pools.report() == before


# What the pool holds, and what older readers see


def test_live_tokens_count_every_block_in_use_once():
    pools = ledger()
    row, _ = follow(pools, [work(ALLOCATE, "a", ("0", "1", "2")), *by_layers("a", "012", 0, 10)])
    assert row.live_tokens == 10
    share = [
        work(BIND_PREFIX, "b", ("0", "1"), (0, 8)),
        work(RETAIN, "b", ("0", "1")),
        work(ALLOCATE, "b", ("3",)),
    ]
    row, _ = follow(pools, [*share, *by_layers("b", "013", 8, 9)])
    assert row.live_tokens == 11
    row, _ = follow(pools, [work(RELEASE, "a", ("2", "1", "0"))])
    assert (row.live_blocks, row.live_tokens) == (3, 9)
    row, _ = follow(pools, [work(RELEASE, "b", ("3", "1", "0"))])
    assert (row.live_tokens, row.reclaimable_blocks) == (0, 2)
    row, _ = follow(
        pools,
        [
            work(BIND_PREFIX, "c", ("0",), (0, 4)),
            work(TOUCH, "c", ("0",)),
            work(EVICT, None, ("1",), cause="capacity"),
            work(ALLOCATE, "c", ("1",)),
            *by_layers("c", "01", 4, 5),
        ],
    )
    assert (row.live_blocks, row.live_tokens) == (2, 5)


def test_the_printed_form_has_no_new_words():
    pools = ledger()
    follow(pools, [work(ALLOCATE, "a", ("0", "1", "2")), *by_layers("a", "012", 0, 10)])
    row, demands = follow(pools, [GIVEN, LOST])
    text = repr((row, demands))
    assert "recomputed_tokens=10" in text
    for name in ("live_tokens", "rewritten", "refound", "missing", "restored"):
        assert name not in text
