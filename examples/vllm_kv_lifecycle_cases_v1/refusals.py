"""Try what the KV statistics refuse, each time after the same thing in its right form."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from simllm.backends import DeviceRuntimeStepSink, SerialStepLowererConfig
from simllm.compute import GPU_ENVELOPES, ModelDims
from simllm.core import (
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    KvCacheAction,
    KvCacheWork,
    KvLifecycleLedger,
    KvPoolSpec,
    KvStatistics,
)

RATE_BPS = 18_760_000_000_000
DIMS = ModelDims(
    num_layers=2,
    hidden_size=64,
    intermediate_size=128,
    num_heads=2,
    num_kv_heads=2,
    head_size=32,
    vocab_size=256,
    dtype_bytes=2,
)
BLOCK_TOKENS = 4
#: 4 tokens of 2 layers, with keys and values of 2 heads of 32 elements of 2 bytes
POOL = KvPoolSpec(
    pool_id="kv",
    block_bytes=BLOCK_TOKENS * 2 * 2 * 2 * 32 * 2,
    block_tokens=BLOCK_TOKENS,
    capacity_blocks=8,
    num_layers=2,
)


def sink(statistics_of: KvPoolSpec, rate_bps: int | None = RATE_BPS) -> DeviceRuntimeStepSink:
    """Return a step sink that serves ``POOL``, or none if it has no rate."""

    return DeviceRuntimeStepSink(
        SerialStepLowererConfig(
            dims=DIMS, gpu=GPU_ENVELOPES["h100"], tp_ranks=(0,), kv_service_rate_bps=rate_bps
        ),
        runtime=CoarseDeviceRuntime(
            CoarseDeviceProfile(hbm_rate_bps=RATE_BPS), kv_pools=(POOL,)
        ),
        kv_statistics=KvStatistics(statistics_of),
    )


class Run:
    """Statistics after one step from 10 to 20 ps, in which request "a" got a full block."""

    def __init__(self) -> None:
        self.statistics = KvStatistics(POOL)
        self.ledger = KvLifecycleLedger((replace(POOL, num_layers=None),))
        self.arrive("a", 5)
        self.step("a", 10, 20)

    def arrive(self, request: str, at_ps: int) -> None:
        self.statistics.arrive(request, at_ps)

    def step(self, request: str, start_ps: int, end_ps: int, *, operations: int = 2) -> None:
        """Give a request a block and four tokens, and tell of so many of the two operations."""

        common = {"pool_id": POOL.pool_id, "request_id": request, "block_ids": (request,)}
        works = [
            KvCacheWork(action=KvCacheAction.ALLOCATE, **common),
            KvCacheWork(
                action=KvCacheAction.WRITE, token_start=0, token_end=BLOCK_TOKENS, **common
            ),
        ]
        self.ledger.consume((str(index), work) for index, work in enumerate(works))
        self.statistics.step(
            works[:operations],
            self.ledger.report().pool(POOL.pool_id),
            start_ps=start_ps,
            end_ps=end_ps,
        )


def arrives_twice() -> None:
    run = Run()
    run.arrive("b", 15)
    run.arrive("b", 15)


def arrives_after_a_step_that_had_it() -> None:
    run = Run()
    run.step("b", 20, 30)
    run.arrive("b", 15)


def arrives_later_than_its_step() -> None:
    run = Run()
    run.arrive("b", 25)
    run.step("b", 20, 30)


#: for every refusal the ways to run into it
WRONG: dict[str, tuple[Callable[[], object], ...]] = {
    "statistics for a step sink without a KV pool": (lambda: sink(POOL, None),),
    "statistics of another pool than that of the step sink": (
        lambda: sink(replace(POOL, capacity_blocks=7)),
        lambda: sink(replace(POOL, pool_id="another")),
    ),
    "a request that arrives twice": (arrives_twice,),
    "a request that arrives after its first step": (
        arrives_after_a_step_that_had_it,
        arrives_later_than_its_step,
    ),
    "a step that starts before the last one ended": (lambda: Run().step("b", 19, 30),),
    "operations that lead to another pool than the runtime's": (
        lambda: Run().step("b", 20, 30, operations=1),
    ),
}


def try_right_forms() -> None:
    """Do everything once as it should be. An error here is an error of the study."""

    sink(POOL)
    run = Run()
    run.arrive("b", 15)
    run.step("b", 20, 30)


def messages() -> dict[str, list[str | None]]:
    """Return the words of every refusal, and ``None`` for what was not refused."""

    try_right_forms()
    found: dict[str, list[str | None]] = {}
    for text, attempts in WRONG.items():
        found[text] = []
        for attempt in attempts:
            try:
                attempt()
            except ValueError as error:
                found[text].append(str(error))
            else:
                found[text].append(None)
    return found
