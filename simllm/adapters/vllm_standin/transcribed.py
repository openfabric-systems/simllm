"""Types of vLLM 0.27.1, transcribed as far as the adapter meets them.

Every class mirrors one class of the pinned release: the same field names in the
same order with the same defaults, and the same method signatures. A method that
exists there and not here is one that neither the adapter nor the stand-in
engine calls. Objects that the adapter hands on without opening them are typed
``Any``.
"""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass, field
from enum import IntEnum
from functools import cached_property
from typing import Any, NamedTuple

# vllm.distributed.utils


def get_pp_indices(
    num_hidden_layers: int, pp_rank: int, pp_size: int
) -> tuple[int, int]:
    """The layers of one pipeline stage.

    Layers that do not divide evenly go to the stages in the middle, starting
    with the last but one, because the outer stages also hold the embeddings.
    """

    explicit = os.environ.get("VLLM_PP_LAYER_PARTITION")
    if explicit is not None:
        partitions = [int(layers) for layers in explicit.split(",")]
        if len(partitions) != pp_size:
            raise ValueError(f"{len(partitions)=} does not match {pp_size=}.")
        if sum(partitions) != num_hidden_layers:
            raise ValueError(f"{sum(partitions)=} does not match {num_hidden_layers=}.")
    else:
        partitions = [num_hidden_layers // pp_size] * pp_size
        for index in range(2, num_hidden_layers % pp_size + 2):
            partitions[-index] += 1
    start = sum(partitions[:pp_rank])
    return start, start + partitions[pp_rank]


# vllm.v1.core.sched.output


@dataclass
class NewRequestData:
    """A request that is scheduled for the first time."""

    req_id: str
    prompt_token_ids: list[int] | None
    mm_features: list[Any]
    sampling_params: Any
    pooling_params: Any
    block_ids: tuple[list[int], ...]
    num_computed_tokens: int
    lora_request: Any
    prompt_embeds: Any = None
    prompt_is_token_ids: list[bool] | None = None
    prefill_token_ids: list[int] | None = None


@dataclass
class CachedRequestData:
    """The requests of a step that the workers already know, as parallel lists."""

    req_ids: list[str]
    resumed_req_ids: set[str]
    #: only filled with several pipeline stages
    new_token_ids: list[list[int]]
    #: only for the first model runner, for requests that sat out the previous step
    all_token_ids: dict[str, list[int]]
    new_block_ids: list[tuple[list[int], ...] | None]
    num_computed_tokens: list[int]
    num_output_tokens: list[int]

    @classmethod
    def make_empty(cls) -> CachedRequestData:
        return cls(
            req_ids=[],
            resumed_req_ids=set(),
            new_token_ids=[],
            all_token_ids={},
            new_block_ids=[],
            num_computed_tokens=[],
            num_output_tokens=[],
        )


@dataclass
class SchedulerOutput:
    """What the scheduler decided for one step."""

    scheduled_new_reqs: list[NewRequestData]
    scheduled_cached_reqs: CachedRequestData
    num_scheduled_tokens: dict[str, int]
    total_num_scheduled_tokens: int
    scheduled_spec_decode_tokens: dict[str, list[int]]
    scheduled_encoder_inputs: dict[str, list[int]]
    num_common_prefix_blocks: list[int]
    #: the requests that finished in the step before this one
    finished_req_ids: set[str]
    free_encoder_mm_hashes: list[str]
    scheduled_encoder_input_stats: Any = None
    preempted_req_ids: set[str] | None = None
    has_structured_output_requests: bool = False
    pending_structured_output_tokens: bool = False
    num_invalid_spec_tokens: dict[str, int] | None = None
    kv_connector_metadata: Any = None
    ec_connector_metadata: Any = None
    ec_manager_metadata: Any = None
    new_block_ids_to_zero: list[int] | None = None
    kv_cache_block_copies: list[Any] | None = None
    partial_tail_offloads: dict[str, list[tuple[int, int, int]]] | None = None
    num_spec_tokens_to_schedule: int = 0

    @classmethod
    def make_empty(cls) -> SchedulerOutput:
        return cls(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={},
            total_num_scheduled_tokens=0,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            num_common_prefix_blocks=[],
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
        )


# vllm.v1.outputs


@dataclass
class ModelRunnerOutput:
    """What the model produced in one step."""

    req_ids: list[str]
    req_id_to_index: dict[str, int]
    sampled_token_ids: list[list[int]] = field(default_factory=list)
    logprobs: Any = None
    prompt_logprobs_dict: dict[str, Any] = field(default_factory=dict)
    pooler_output: list[Any] | None = None
    kv_connector_output: Any = None
    ec_connector_output: Any = None
    num_nans_in_logits: dict[str, int] | None = None
    cudagraph_stats: Any = None
    routed_experts: Any = None


# vllm.v1.kv_cache_interface


class KVQuantMode(IntEnum):
    """The only mode whose page size is transcribed."""

    NONE = 0


@dataclass(frozen=True)
class FullAttentionSpec:
    """The cache of one attention layer."""

    block_size: int
    _: KW_ONLY
    num_kv_heads: int
    head_size: int
    dtype: Any
    kv_quant_mode: KVQuantMode = KVQuantMode.NONE
    page_size_padded: int | None = None
    indexes_kv_by_block_stride: bool = False
    head_size_v: int = None  # type: ignore[assignment]
    sliding_window: int | None = None
    attention_chunk_size: int | None = None
    non_causal: bool = False

    def __post_init__(self) -> None:
        if self.head_size_v is None:
            object.__setattr__(self, "head_size_v", self.head_size)

    @property
    def page_size_bytes(self) -> int:
        """Bytes of the keys and the values of one block."""

        return (
            2 * self.block_size * self.num_kv_heads * self.head_size * self.dtype.itemsize
        )


# vllm.v1.worker.worker_base


class CompilationTimes(NamedTuple):
    language_model: float
    encoder: float


# vllm.v1.executor.abstract


class Executor(ABC):
    """The interface between the engine and whatever runs the model."""

    uses_ray: bool = False
    supports_pp: bool = False

    def __init__(self, vllm_config: Any) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.load_config = vllm_config.load_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.device_config = vllm_config.device_config
        self.speculative_config = vllm_config.speculative_config
        self.observability_config = vllm_config.observability_config
        self._init_executor()
        self.is_sleeping = False
        self.sleeping_tags: set[str] = set()
        self.kv_output_aggregator: Any = None

    @abstractmethod
    def _init_executor(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def collective_rpc(
        self,
        method: str | Callable[[Any], Any],
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
    ) -> Any:
        raise NotImplementedError

    @abstractmethod
    def check_health(self) -> None:
        raise NotImplementedError

    def get_kv_cache_specs(self) -> list[dict[str, Any]]:
        return self.collective_rpc("get_kv_cache_spec")

    def determine_available_memory(self) -> list[int]:
        return self.collective_rpc("determine_available_memory")

    def initialize_from_config(self, kv_cache_configs: list[Any]) -> None:
        self.collective_rpc("initialize_from_config", args=(kv_cache_configs,))

    def compile_or_warm_up_model(self) -> None:
        times: list[CompilationTimes] = self.collective_rpc("compile_or_warm_up_model")
        if times:
            compilation_config = self.vllm_config.compilation_config
            compilation_config.compilation_time = max(t.language_model for t in times)
            compilation_config.encoder_compilation_time = max(t.encoder for t in times)

    @cached_property
    def supported_tasks(self) -> tuple[str, ...]:
        return self.collective_rpc("get_supported_tasks")[0]

    def execute_model(self, scheduler_output: SchedulerOutput, non_block: bool = False) -> Any:
        return self.collective_rpc(
            "execute_model", args=(scheduler_output,), non_block=non_block
        )[0]

    def sample_tokens(self, grammar_output: Any, non_block: bool = False) -> Any:
        return self.collective_rpc(
            "sample_tokens", args=(grammar_output,), non_block=non_block
        )[0]

    def reset_mm_cache(self) -> None:
        self.collective_rpc("reset_mm_cache")

    def shutdown(self) -> None:
        self.collective_rpc("shutdown")

    @classmethod
    def supports_async_scheduling(cls) -> bool:
        return False


# vllm.v1.metrics.stats


@dataclass
class PrefixCacheStats:
    reset: bool = False
    requests: int = 0
    queries: int = 0
    hits: int = 0
    preempted_requests: int = 0
    preempted_queries: int = 0
    preempted_hits: int = 0


@dataclass
class SchedulerStats:
    """The state of the scheduler after a step."""

    num_running_reqs: int = 0
    num_waiting_reqs: int = 0
    num_skipped_waiting_reqs: int = 0
    step_counter: int = 0
    current_wave: int = 0
    kv_cache_usage: float = 0.0
    iteration_details: Any = None
    prefix_cache_stats: PrefixCacheStats = field(default_factory=PrefixCacheStats)
    connector_prefix_cache_stats: PrefixCacheStats | None = None
    kv_cache_eviction_events: list[Any] = field(default_factory=list)
    spec_decoding_stats: Any = None
    kv_connector_stats: dict[str, Any] | None = None
    waiting_lora_adapters: dict[str, int] = field(default_factory=dict)
    running_lora_adapters: dict[str, int] = field(default_factory=dict)
    cudagraph_stats: Any = None
    perf_stats: Any = None


@dataclass
class PromptTokenStats:
    ALL_SOURCES: tuple[str, ...] = (
        "local_compute",
        "local_cache_hit",
        "external_kv_transfer",
    )

    computed: int = 0
    local_cache_hit: int = 0
    external_kv_transfer: int = 0
    cached_tokens: int = 0
    total: int = 0


@dataclass
class FinishedRequestStats:
    """A finished request as the front end saw it, with wall-clock times."""

    finish_reason: Any
    #: the client's name for the request, not the engine's
    request_id: str | None = None
    e2e_latency: float = 0.0
    num_prompt_tokens: int = 0
    num_generation_tokens: int = 0
    max_tokens_param: int | None = None
    queued_time: float = 0.0
    prefill_time: float = 0.0
    inference_time: float = 0.0
    decode_time: float = 0.0
    mean_time_per_output_token: float = 0.0
    is_corrupted: bool = False
    num_cached_tokens: int = 0


class IterationStats:
    """What the front end counted in the outputs of one step."""

    def __init__(self) -> None:
        self.iteration_timestamp = time.time()
        self.num_generation_tokens = 0
        self.prompt_token_stats = PromptTokenStats()
        self.num_preempted_reqs = 0
        self.finished_requests: list[FinishedRequestStats] = []
        self.max_num_generation_tokens_iter: list[int] = []
        self.n_params_iter: list[int] = []
        self.time_to_first_tokens_iter: list[float] = []
        self.inter_token_latencies_iter: list[float] = []
        self.num_corrupted_reqs: int = 0

    @property
    def num_prompt_tokens(self) -> int:
        return self.prompt_token_stats.total


# vllm.v1.metrics.loggers


class StatLoggerBase(ABC):
    """The interface of a stat logger."""

    @abstractmethod
    def __init__(self, vllm_config: Any, engine_index: int = 0): ...

    @abstractmethod
    def record(
        self,
        scheduler_stats: SchedulerStats | None,
        iteration_stats: IterationStats | None,
        mm_cache_stats: Any = None,
        engine_idx: int = 0,
    ): ...

    @abstractmethod
    def log_engine_initialized(self): ...

    def log(self):
        pass

    def record_sleep_state(self, is_awake: int, level: int):
        pass
