"""The configuration that a stand-in engine and its executor run on.

The attribute names are those of the ``VllmConfig`` of vLLM 0.27.1. Only the
attributes that the adapter or the stand-in engine reads are here, so a value
that is missing is one that no result depends on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from simllm.adapters.vllm_standin.transcribed import get_pp_indices


@dataclass(frozen=True)
class StandinDType:
    """What is needed of a ``torch.dtype`` where torch is missing."""

    name: str
    itemsize: int

    def __str__(self) -> str:
        return f"torch.{self.name}"


@dataclass
class ModelConfig:
    #: the fields of the model's ``config.json``
    hf_config: Any
    dtype: Any
    max_model_len: int
    runner_type: str = "generate"
    enforce_eager: bool = True
    is_multimodal_model: bool = False

    @property
    def hf_text_config(self) -> Any:
        return self.hf_config

    @property
    def is_moe(self) -> bool:
        return self.get_num_experts() > 0

    def get_num_experts(self) -> int:
        # the first of these names that the model has, in the order of vLLM
        for name in ("num_experts", "moe_num_experts", "n_routed_experts", "num_local_experts"):
            if hasattr(self.hf_config, name):
                return getattr(self.hf_config, name) or 0
        return 0

    def get_hidden_size(self) -> int:
        return self.hf_config.hidden_size

    def get_head_size(self) -> int:
        return self.hf_config.head_dim

    def get_vocab_size(self) -> int:
        return self.hf_config.vocab_size

    def get_total_num_hidden_layers(self) -> int:
        return self.hf_config.num_hidden_layers

    def get_layers_start_end_indices(self, parallel_config: ParallelConfig) -> tuple[int, int]:
        stage = (
            parallel_config.rank // parallel_config.tensor_parallel_size
        ) % parallel_config.pipeline_parallel_size
        return get_pp_indices(
            self.get_total_num_hidden_layers(),
            stage,
            parallel_config.pipeline_parallel_size,
        )

    def get_num_layers(self, parallel_config: ParallelConfig) -> int:
        start, end = self.get_layers_start_end_indices(parallel_config)
        return end - start

    def get_num_attention_heads(self, parallel_config: ParallelConfig) -> int:
        return self.hf_config.num_attention_heads // parallel_config.tensor_parallel_size

    def get_num_kv_heads(self, parallel_config: ParallelConfig) -> int:
        # vLLM replicates the heads when there are fewer of them than ranks
        heads = self.hf_config.num_key_value_heads
        return max(1, heads // parallel_config.tensor_parallel_size)


@dataclass
class ParallelConfig:
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    data_parallel_size: int = 1
    data_parallel_rank: int = 0
    prefill_context_parallel_size: int = 1
    rank: int = 0
    enable_expert_parallel: bool = False
    all2all_backend: str = "allgather_reducescatter"
    #: API server processes in front of the engine
    _api_process_count: int = 1

    @property
    def world_size(self) -> int:
        return (
            self.pipeline_parallel_size
            * self.tensor_parallel_size
            * self.prefill_context_parallel_size
        )


@dataclass
class SchedulerConfig:
    max_num_batched_tokens: int
    max_num_seqs: int
    async_scheduling: bool = False


@dataclass
class CacheConfig:
    block_size: int
    num_gpu_blocks_override: int | None
    cache_dtype: str = "auto"
    #: the engine fills this in once the caches are initialized
    num_gpu_blocks: int | None = None


@dataclass
class CompilationConfig:
    compilation_time: float = 0.0
    encoder_compilation_time: float = 0.0


@dataclass
class VllmConfig:
    model_config: ModelConfig
    cache_config: CacheConfig
    parallel_config: ParallelConfig
    scheduler_config: SchedulerConfig
    compilation_config: CompilationConfig = field(default_factory=CompilationConfig)
    quant_config: Any = None
    load_config: Any = None
    device_config: Any = None
    lora_config: Any = None
    speculative_config: Any = None
    observability_config: Any = None
    kv_transfer_config: Any = None
    #: vLLM derives this from the model; its two model runners get the tokens of
    #: a request in different fields of the schedule
    use_v2_model_runner: bool = True

    @property
    def max_concurrent_batches(self) -> int:
        return self.parallel_config.pipeline_parallel_size


def small_llama(**fields: Any) -> SimpleNamespace:
    """The ``config.json`` of a dense four-layer model, with ``fields`` on top."""

    return SimpleNamespace(
        **{
            "architectures": ["LlamaForCausalLM"],
            "num_hidden_layers": 4,
            "hidden_size": 4096,
            "intermediate_size": 16384,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 32000,
            **fields,
        }
    )


def standin_config(
    *,
    hf_config: Any = None,
    tensor_parallel_size: int = 1,
    pipeline_parallel_size: int = 1,
    data_parallel_size: int = 1,
    max_num_batched_tokens: int = 128,
    max_num_seqs: int = 8,
    max_model_len: int = 256,
    block_size: int = 16,
    num_gpu_blocks: int | None = 128,
) -> VllmConfig:
    """A configuration as vLLM would build it from the flags of the same names.

    Everything else keeps vLLM's default and can be set on the result.
    ``num_gpu_blocks=None`` sizes the pool from the memory the executor reports.
    """

    return VllmConfig(
        model_config=ModelConfig(
            hf_config=small_llama() if hf_config is None else hf_config,
            dtype=StandinDType("bfloat16", 2),
            max_model_len=max_model_len,
        ),
        cache_config=CacheConfig(
            block_size=block_size,
            num_gpu_blocks_override=num_gpu_blocks,
        ),
        parallel_config=ParallelConfig(
            tensor_parallel_size=tensor_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
            data_parallel_size=data_parallel_size,
        ),
        scheduler_config=SchedulerConfig(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
        ),
    )
