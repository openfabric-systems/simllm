"""What a KV service by layers needs from every engine.

``SIMLLM_VLLM_KV_SERVICE=per-layer`` and ``SIMLLM_SGLANG_KV_SERVICE=per-layer`` make an
adapter report the KV reads and writes of every layer to its step sink. How an engine gives
its blocks to requests is its own matter: :mod:`simllm.adapters.vllm.layer_kv` and
:mod:`simllm.adapters.sglang.layer_kv` follow it. What a layer does with the blocks is the
same in every engine and belongs here. It first writes the keys and values of a step's new
tokens to the cache and then reads those of the whole context.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from simllm.core import (
    ExecutionObservations,
    ExecutionOperation,
    KvCacheAction,
    KvCacheWork,
    KvPoolSpec,
    OperationCorrelation,
)

#: where the reads of the KV cache are charged
KV_SERVICE_IN_KERNEL = "in-kernel"
KV_SERVICE_PER_LAYER = "per-layer"

#: The service sees one worker, whose layers share one queue for their KV operations.
KV_RANK = 0
KV_QUEUE = f"cuda:{KV_RANK}:kv"


@runtime_checkable
class KvServiceStepSink(Protocol):
    """A sink that serves the KV reads and writes of every layer.

    It takes them as the observations of a step.
    """

    @property
    def kv_pool(self) -> KvPoolSpec | None:
        """The pool of blocks that the sink accounts for; ``None`` if it serves none."""
        ...

    def kv_blocks(self) -> tuple[int, int]:
        """Return how many blocks of the pool are live and how many are reclaimable."""
        ...


@dataclass(frozen=True)
class KvRow:
    """The tokens of one request that a step computes, and its blocks from the first token on."""

    request_id: str
    token_start: int
    token_end: int
    block_ids: tuple[str, ...]


def observe_layers(
    lifecycle: Iterable[ExecutionOperation],
    step_index: int,
    rows: Sequence[KvRow],
    pool: KvPoolSpec,
    num_layers: int,
    dtype: str,
) -> ExecutionObservations:
    """Return a step's KV operations: what the engine did to its pool, then every layer.

    A layer writes the new tokens of all rows and then reads their contexts, both in the
    order of the rows.
    """

    size = pool.block_tokens
    intervals = []
    for action in (KvCacheAction.WRITE, KvCacheAction.READ):
        for row in rows:
            start = row.token_start if action is KvCacheAction.WRITE else 0
            held = row.block_ids[start // size : -(-row.token_end // size)]
            intervals.append((action, row.request_id, start, row.token_end, held))
    token_bytes = pool.bytes_per_token_and_layer
    accesses = (
        ExecutionOperation(
            operation_id=(
                f"step-{step_index}:layer-{layer}:rank-{KV_RANK}:kv-{action.value}:{request_id}"
            ),
            rank=KV_RANK,
            logical_queue=KV_QUEUE,
            work=KvCacheWork(
                action=action,
                pool_id=pool.pool_id,
                request_id=request_id,
                block_ids=blocks,
                token_start=start,
                token_end=end,
                layer=layer,
                dtype=dtype,
                byte_count=(end - start) * token_bytes,
            ),
            correlation=OperationCorrelation(
                request_ids=(request_id,), batch_id=f"step-{step_index}", layer=layer
            ),
        )
        for layer in range(num_layers)
        for action, request_id, start, end, blocks in intervals
    )
    return ExecutionObservations(operations=(*lifecycle, *accesses))


def require_same_pool(sink: KvServiceStepSink, engine_blocks: tuple[int, int]) -> None:
    """Compare the pool in the runtime with the engine's, after a step has run."""

    ours = sink.kv_blocks()
    if ours != engine_blocks:
        raise RuntimeError(
            f"KV pool {sink.kv_pool.pool_id!r} has {ours[0]} live and {ours[1]} reclaimable "
            f"blocks in the runtime, but {engine_blocks[0]} and {engine_blocks[1]} in the "
            "engine; something changed the engine's pool that its KV observer does not record"
        )


__all__ = [
    "KV_QUEUE",
    "KV_RANK",
    "KV_SERVICE_IN_KERNEL",
    "KV_SERVICE_PER_LAYER",
    "KvRow",
    "KvServiceStepSink",
    "observe_layers",
    "require_same_pool",
]
