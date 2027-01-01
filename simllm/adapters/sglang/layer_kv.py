"""Report what every layer of SGLang's model runner does to its KV cache.

``SIMLLM_SGLANG_KV_SERVICE=per-layer`` gives the simulated worker a :class:`LayerKvObserver`.
In a real runner each layer first writes the keys and values of a step's new tokens to the
cache and then reads those of the whole context. Which tokens and slots these are, and how the
requests got them, :class:`~simllm.adapters.sglang.kv_stream.SglangKvStream` reads off the
scheduler's own objects while it runs.

The step must compute the tokens for which the scheduler has placed slots. After each step the
pool in the simulated runtime must hold as many pages as the engine's own. If the sink keeps
:class:`~simllm.core.KvStatistics`, the observer tells it which waiting requests found no
slots, because no KV operation says so.

:class:`~simllm.backends.DeviceRuntimeStepSink` serves the operations if its configuration
has a ``kv_service_rate_bps``. Its pool has one block for each page of SGLang. By default a
page is a single token.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from simllm.adapters.layer_kv import (
    KV_QUEUE,
    KV_RANK,
    KvServiceStepSink,
    observe_layers,
    require_same_pool,
)
from simllm.adapters.sglang.kv_stream import SglangKvStream, put_around
from simllm.core import (
    ExecutionObservations,
    ExecutionOperation,
    OperationCorrelation,
    StepRecord,
    VirtualClock,
)

__all__ = ["LayerKvObserver", "require_observable_engine"]

#: Settings that let something else change the slots, or the slots of something else.
_NOT_SEEN = {
    "enable_hierarchical_cache": "what HiCache keeps in host memory",
    "enable_lmcache": "what LMCache stores and loads",
    "enable_flexkv": "what FlexKV stores and loads",
    "enable_hisparse": "the host memory behind a sparse attention",
    "enable_unified_memory": "a memory that several pools share",
    "enable_streaming_session": "the slots of a session that stays open",
    "enable_session_radix_cache": "the slots of a session that stays open",
    "strip_thinking_cache": "the slots that a request frees beside the radix tree",
    "speculative_algorithm": "the slots of tokens that a draft only proposes",
    "dllm_algorithm": "the blocks of a diffusion model",
}
#: the caches whose methods the stream follows
_KNOWN_CACHES = ("UnifiedRadixCache", "ChunkCache")


def require_observable_engine(server_args: Any) -> None:
    """Refuse a server whose KV cache does more than one observer can see."""

    for name in ("tp_size", "pp_size", "dp_size", "attn_cp_size"):
        size = int(getattr(server_args, name, 1) or 1)
        if size != 1:
            raise ValueError(
                f"a KV service by layers observes the KV cache of one worker; this server has "
                f"{name}={size} (SGL-39)"
            )
    if not getattr(server_args, "disable_overlap_schedule", False):
        raise ValueError(
            "a KV service by layers needs --disable-overlap-schedule: an overlapping scheduler "
            "changes its slots for the next step before this one has run (SGL-39)"
        )
    mode = getattr(server_args, "disaggregation_mode", None) or "null"
    if mode != "null":
        raise ValueError(
            f"a KV service by layers does not see the slots that --disaggregation-mode {mode} "
            "sends or receives (SGL-39)"
        )
    if getattr(server_args, "enable_priority_scheduling", False) and not getattr(
        server_args, "disable_priority_preemption", False
    ):
        raise ValueError(
            "a KV service by layers needs --disable-priority-preemption beside "
            "--enable-priority-scheduling: it does not know a request that makes room for a "
            "more important one (SGL-39)"
        )
    for name, what in _NOT_SEEN.items():
        if getattr(server_args, name, None):
            raise ValueError(
                f"a KV service by layers does not see {what}; remove "
                f"--{name.replace('_', '-')} (SGL-39)"
            )


class LayerKvObserver:
    """Follow one scheduler and return the KV operations of each of its steps."""

    def __init__(self, num_layers: int, sink: KvServiceStepSink, clock: VirtualClock) -> None:
        pool = sink.kv_pool
        if pool is None:
            raise ValueError("the step sink serves no KV pool")
        self._num_layers = num_layers
        self._sink = sink
        self._clock = clock
        #: the sink's statistics over time, if it keeps some
        self._statistics = getattr(sink, "kv_statistics", None)
        self._pool = pool
        self._dtype = ""
        self._scheduler: Any = None
        self._stream: SglangKvStream | None = None
        #: the newest epoch so far, and the step that has it
        self._last_step = (0, 0)

    def follow(self, scheduler: Any) -> None:
        """Stand around the passes of a scheduler, which may still be building its KV cache.

        Everything else waits for the first pass, when the scheduler has all its objects.
        """

        if self._scheduler is not None:
            raise RuntimeError("this KV observer already follows a scheduler")
        self._scheduler = scheduler
        put_around(scheduler, "get_next_batch_to_run", self._plan)

    @property
    def pending(self) -> bool:
        """Whether something has happened to the slots since :meth:`observe`."""

        return self._stream is not None and self._stream.pending

    def observe(self, record: StepRecord) -> ExecutionObservations:
        """Return what happened to the slots since the last step, then the layers' accesses."""

        if self._stream is None:
            raise RuntimeError(
                "no scheduler has made a pass that this KV observer could follow; "
                "LayerKvObserver.follow() takes it"
            )
        step = self._stream.take()
        placed = [(row.request_id, row.token_start, row.token_end) for row in step.rows]
        computed = [
            (item.request_id, item.context_length - item.num_new_tokens, item.context_length)
            for item in record.scheduled
        ]
        if placed != computed:
            raise ValueError(
                f"step {record.step_index} computes {computed} (request, first and last token), "
                f"but the scheduler has placed {placed}"
            )
        known, before = self._last_step
        lifecycle = []
        for name, work in step.operations:
            late = work.placement_epoch <= known  # when requests end, the step is over
            index = before if late else record.step_index
            lifecycle.append(
                ExecutionOperation(
                    name,
                    KV_RANK,
                    KV_QUEUE,
                    work,
                    correlation=OperationCorrelation(
                        request_ids=() if work.request_id is None else (work.request_id,),
                        batch_id=f"step-{index}",
                    ),
                )
            )
            if not late:
                self._last_step = work.placement_epoch, index
        return observe_layers(
            lifecycle, record.step_index, step.rows, self._pool, self._num_layers, self._dtype
        )

    def check_pool(self) -> None:
        """Compare the pool in the runtime with the engine's, after a step has run."""

        if self._stream is not None:
            require_same_pool(self._sink, self._stream.pages())

    def _plan(self, method: Callable[..., Any], *args: Any, **named: Any) -> Any:
        """Stand around one pass of the scheduler."""

        if self._stream is None:
            self._require_same_cache()
            self._stream = SglangKvStream(self._scheduler, self._pool, self._dtype)
        plan = self._stream.plan(method, *args, **named)
        if self._statistics is not None:
            for request_id in self._stream.refused:
                self._statistics.refuse(request_id, self._clock.now_ps)
        return plan

    def _require_same_cache(self) -> None:
        """Compare the scheduler's KV cache with the sink's pool before its first use."""

        config = self._scheduler.model_config
        cache = self._scheduler.tree_cache
        allocator = self._scheduler.token_to_kv_pool_allocator
        pool = self._pool
        kind = type(cache).__name__
        if kind not in _KNOWN_CACHES or cache.supports_swa() or cache.supports_mamba():
            raise ValueError(
                f"a KV service by layers follows {' and '.join(_KNOWN_CACHES)} for layers that "
                f"all keep the same tokens; this engine has another cache, {kind} (SGL-39)"
            )
        if getattr(getattr(config, "attention_arch", None), "name", "") == "MLA":
            raise ValueError(
                "a KV service by layers counts a key and a value for each head; this model keeps "
                "them compressed (SGL-39)"
            )
        layers = int(config.num_hidden_layers)
        if layers != self._num_layers:
            raise ValueError(
                f"the engine has {layers} layers, but the step sink has {self._num_layers}"
            )
        dtype = allocator.dtype
        token_bytes = 2 * int(config.get_num_kv_heads(1)) * int(config.head_dim) * dtype.itemsize
        page = int(allocator.page_size)
        if (page, token_bytes) != (pool.block_tokens, pool.bytes_per_token_and_layer):
            raise ValueError(
                f"the engine keeps {page} tokens in a page and {token_bytes} bytes per token and "
                f"layer; pool {pool.pool_id!r} of the step sink has {pool.block_tokens} in a "
                f"block and {pool.bytes_per_token_and_layer}"
            )
        pages = int(allocator.size) // page
        if pages != pool.capacity_blocks:
            raise ValueError(
                f"the engine's pool has {pages} pages, but pool {pool.pool_id!r} of the step "
                f"sink has {pool.capacity_blocks} blocks"
            )
        if allocator.available_size() != pages * page:
            raise ValueError(
                "the scheduler has used its KV pool already; a KV observer has to follow it from "
                "its first pass on"
            )
        self._dtype = str(dtype).removeprefix("torch.")
