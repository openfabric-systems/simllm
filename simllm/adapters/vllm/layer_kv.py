"""Report what every layer of vLLM's model runner does to its KV cache.

``SIMLLM_VLLM_KV_SERVICE=per-layer`` gives the model runner of
:class:`~simllm.adapters.vllm.SimWorker` a :class:`LayerKvObserver`. In a real runner each
layer first writes the keys and values of a step's new tokens to the cache and then reads
those of the whole context. Two sources say which tokens and blocks these are:

* The scheduler output tells the runner the blocks and the computed tokens of each request.
  The observer keeps them in the way of vLLM's own runner.
* The rows of the KV oracle at level v3 say what the block pool did: which blocks it gave
  away, shared, evicted and took back. They are projected while the engine runs.

The two check each other. A step is refused if the block pool was asked for other tokens
than the scheduler output has. After each step the pool in the simulated runtime must hold
as many blocks as the engine's own. If the sink keeps
:class:`~simllm.core.KvStatistics`, the observer tells it which waiting requests found no
blocks, because no KV operation says so.

:class:`~simllm.backends.DeviceRuntimeStepSink` serves the operations if its configuration
has a ``kv_service_rate_bps``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from simllm.adapters.vllm.kv_bridge import VllmKvGeometry, VllmKvProjection, VllmKvStream
from simllm.adapters.vllm.oracle import follow_oracle_rows
from simllm.core import (
    ExecutionObservations,
    ExecutionOperation,
    KvCacheAction,
    KvCacheWork,
    OperationCorrelation,
    StepRecord,
)

if TYPE_CHECKING:
    from simllm.adapters.vllm.executor import KvServiceStepSink

__all__ = ["LayerKvObserver", "require_observable_engine"]

#: The observer sees one worker, whose layers share one queue for their KV operations.
_RANK = 0
_QUEUE = f"cuda:{_RANK}:kv"


def require_observable_engine(vllm_config: Any) -> None:
    """Refuse an engine whose KV cache does more than one observer can see."""

    parallel = vllm_config.parallel_config
    for name in ("world_size", "tensor_parallel_size", "data_parallel_size"):
        size = int(getattr(parallel, name, 1) or 1)
        if size != 1:
            raise ValueError(
                f"a KV service by layers observes the KV cache of one worker; this engine has "
                f"{name}={size} (VLLM-58)"
            )
    if getattr(vllm_config.scheduler_config, "async_scheduling", False):
        raise ValueError(
            "a KV service by layers needs --no-async-scheduling: an asynchronous scheduler "
            "changes the block pool for the next step before this one has run (VLLM-58)"
        )
    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        raise ValueError(
            "a KV service by layers does not see what a KV connector loads and stores; remove "
            "--kv-transfer-config (VLLM-58)"
        )


@dataclass
class _Request:
    """The blocks of a request from its first token on, and its computed tokens."""

    blocks: list[int]
    computed: int


class LayerKvObserver:
    """Follow one engine and return the KV operations of each of its steps."""

    def __init__(self, num_layers: int, sink: KvServiceStepSink) -> None:
        pool = sink.kv_pool
        if pool is None:
            raise ValueError("the step sink serves no KV pool")
        self._num_layers = num_layers
        self._sink = sink
        #: the sink's statistics over time, if it keeps some
        self._statistics = getattr(sink, "kv_statistics", None)
        self._pool = pool
        self._rows = follow_oracle_rows()
        self._stream: VllmKvStream | None = None
        self._dtype = ""
        self._requests: dict[str, _Request] = {}
        self._new_tokens: dict[str, int] = {}
        #: live and reclaimable blocks of the engine's pool after its last scheduler pass
        self._engine_blocks: tuple[int, int] | None = None

    def set_cache(self, kv_cache_config: Any) -> None:
        """Take over the KV cache that the engine configured for its worker."""

        groups = list(getattr(kv_cache_config, "kv_cache_groups", None) or ())
        if len(groups) != 1 or len(groups[0].layer_names) != self._num_layers:
            raise ValueError(
                f"a KV service by layers needs all {self._num_layers} layers in one group that "
                f"shares its blocks, not groups of {[len(item.layer_names) for item in groups]}"
            )
        spec = groups[0].kv_cache_spec
        block_tokens = int(spec.block_size)
        token_bytes, rest = divmod(int(spec.page_size_bytes), block_tokens)
        elements = 2 * int(spec.num_kv_heads) * int(spec.head_size)
        if rest or token_bytes % elements:
            raise ValueError(
                f"a block of {spec.page_size_bytes} bytes does not hold {block_tokens} tokens "
                f"of {elements} whole elements"
            )
        ours = (self._pool.block_tokens, self._pool.bytes_per_token_and_layer)
        if ours != (block_tokens, token_bytes):
            raise ValueError(
                f"the engine keeps {block_tokens} tokens in a block and {token_bytes} bytes per "
                f"token and layer; pool {self._pool.pool_id!r} of the step sink has {ours[0]} "
                f"and {ours[1]}"
            )
        self._dtype = str(spec.dtype).removeprefix("torch.")
        self._stream = VllmKvStream(
            VllmKvGeometry(
                pool_id=self._pool.pool_id,
                block_tokens=block_tokens,
                capacity_blocks=int(kv_cache_config.num_blocks),
                num_layers=self._num_layers,
                num_kv_heads=int(spec.num_kv_heads),
                head_size=int(spec.head_size),
                dtype=self._dtype,
                dtype_bytes=token_bytes // elements,
            ),
            first_row=self._rows.first_row,
        )

    def update(self, scheduler_output: Any) -> None:
        """Take over the blocks and tokens of a step, as vLLM's runner updates its states."""

        for name in (
            "scheduled_spec_decode_tokens",
            "kv_cache_block_copies",
            "new_block_ids_to_zero",
        ):
            if getattr(scheduler_output, name, None):
                raise ValueError(
                    f"the scheduler output has {name}, which a KV service by layers does not "
                    "model (VLLM-58)"
                )
        for request_id in scheduler_output.finished_req_ids:
            self._requests.pop(request_id, None)
        for item in scheduler_output.scheduled_new_reqs:
            (blocks,) = item.block_ids
            self._requests[item.req_id] = _Request(list(blocks), int(item.num_computed_tokens))
        cached = scheduler_output.scheduled_cached_reqs
        for request_id, new_blocks, computed in zip(
            cached.req_ids, cached.new_block_ids, cached.num_computed_tokens, strict=True
        ):
            request = self._requests[request_id]
            request.computed = int(computed)
            if request_id in cached.resumed_req_ids:
                (blocks,) = new_blocks
                request.blocks = list(blocks)
            elif new_blocks is not None:
                (blocks,) = new_blocks
                request.blocks.extend(blocks)
        self._new_tokens = {
            request_id: int(count)
            for request_id, count in scheduler_output.num_scheduled_tokens.items()
        }

    def observe(self, record: StepRecord) -> ExecutionObservations:
        """Return what the block pool did since the last step, then the layers' accesses."""

        if self._stream is None:
            raise RuntimeError("the engine has not configured a KV cache yet")
        projection = self._stream.feed(self._rows.take())
        self._check_size(projection)
        for snapshot in projection.pool_snapshots:
            if snapshot["kind"] == "step":
                self._engine_blocks = (
                    snapshot["live_blocks"],
                    snapshot["reclaimable_cached_blocks"],
                )
        spans = [
            (request_id, self._requests[request_id].computed, count)
            for request_id, count in self._new_tokens.items()
        ]
        asked = [
            (work.request_id, work.token_start, work.token_end - work.token_start)
            for _, work in projection.operations
            if work.action is KvCacheAction.WRITE
        ]
        if asked != spans:
            raise ValueError(
                f"step {record.step_index} computes {spans} (request, computed tokens, new "
                f"tokens), but the block pool was asked for {asked}"
            )
        if self._statistics is not None:
            for decision in projection.reserve_decisions:
                if decision.consequence == "deferred-waiting":
                    self._statistics.refuse(decision.request_id, record.virtual_time_ps)
        return ExecutionObservations(
            operations=(
                *(
                    ExecutionOperation(name, _RANK, _QUEUE, work)
                    for name, work in projection.operations
                ),
                *self._accesses(record.step_index, spans),
            )
        )

    def check_pool(self) -> None:
        """Compare the pool in the runtime with the engine's, after a step has run."""

        ours = self._sink.kv_blocks()
        if self._engine_blocks is not None and ours != self._engine_blocks:
            raise RuntimeError(
                f"KV pool {self._pool.pool_id!r} has {ours[0]} live and {ours[1]} reclaimable "
                f"blocks in the runtime, but {self._engine_blocks[0]} and "
                f"{self._engine_blocks[1]} in the engine; something changed the engine's pool "
                "that its KV observer does not record"
            )

    def _check_size(self, projection: VllmKvProjection) -> None:
        usable = projection.usable_pool_spec.capacity_blocks
        if usable != self._pool.capacity_blocks:
            raise ValueError(
                f"the engine's pool has {usable} usable blocks, but pool "
                f"{self._pool.pool_id!r} of the step sink has {self._pool.capacity_blocks}"
            )

    def _accesses(
        self, step_index: int, spans: list[tuple[str, int, int]]
    ) -> list[ExecutionOperation]:
        """Return the writes and then the reads of every layer, in the scheduler's order."""

        size = self._pool.block_tokens
        intervals = []
        for action in (KvCacheAction.WRITE, KvCacheAction.READ):
            for request_id, computed, count in spans:
                start = computed if action is KvCacheAction.WRITE else 0
                end = computed + count
                held = self._requests[request_id].blocks[start // size : -(-end // size)]
                intervals.append((action, request_id, start, end, tuple(map(str, held))))
        token_bytes = self._pool.bytes_per_token_and_layer
        return [
            ExecutionOperation(
                operation_id=(
                    f"step-{step_index}:layer-{layer}:rank-{_RANK}:kv-{action.value}:{request_id}"
                ),
                rank=_RANK,
                logical_queue=_QUEUE,
                work=KvCacheWork(
                    action=action,
                    pool_id=self._pool.pool_id,
                    request_id=request_id,
                    block_ids=blocks,
                    token_start=start,
                    token_end=end,
                    layer=layer,
                    dtype=self._dtype,
                    byte_count=(end - start) * token_bytes,
                ),
                correlation=OperationCorrelation(
                    request_ids=(request_id,), batch_id=f"step-{step_index}", layer=layer
                ),
            )
            for layer in range(self._num_layers)
            for action, request_id, start, end, blocks in intervals
        ]
