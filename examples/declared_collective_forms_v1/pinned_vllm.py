"""Family V3: what the code of the pinned vLLM sends for each form.

    python pinned_vllm.py source FOLDER

No device and no process group is used. The module variables in which vLLM keeps
its groups hold a :class:`Group`, which notes what this rank hands to a
collective and answers with a tensor of the right shape. The decoder layers, the
expert blocks, the reduction after the attention, the splitting of the tokens,
the router, the runner, the choice of the group, the dispatch and the combine are
vLLM's own code. The norms and the arithmetic of the attention and of the experts
are left out, because they send nothing.
"""

from __future__ import annotations

import importlib.metadata
import inspect
import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from lanes import ADAPTER, EXPERTS, main, step
from study_io import verdict
from vllm import forward_context
from vllm.distributed import parallel_state
from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.all2all_utils import maybe_make_prepare_finalize
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import GroupedTopKRouter
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.models import deepseek_v2, granitemoe, mixtral, registry
from vllm.model_executor.models.utils import sequence_parallel_chunk_impl

from simllm.traffic import ExpertExchange, StepCollectiveForm, gathering_step_collectives

# vLLM registers this function of its own as an operator for GPUs only
deepseek_v2.sequence_parallel_chunk = sequence_parallel_chunk_impl
granitemoe.sequence_parallel_chunk = sequence_parallel_chunk_impl

TP, DP = ADAPTER["real_engine"]["tp"], ADAPTER["real_engine"]["dp"]
#: small enough for a CPU; the widths of the elements are those of the workload
DIMS = SimpleNamespace(hidden=64, experts=16, top_k=4, layers=3)


class Group:
    """A process group of vLLM that notes its calls; this rank is the first member."""

    rank_in_group = 0
    is_first_rank = is_last_rank = True

    def __init__(self, ranks: range, calls: list[list[Any]]) -> None:
        self.ranks, self.calls = list(ranks), calls
        self.world_size = len(self.ranks)

    def note(self, collective: str, *tensors: torch.Tensor) -> None:
        size = sum(tensor.numel() * tensor.element_size() for tensor in tensors)
        self.calls.append([collective, self.ranks, size])

    def all_reduce(self, tensor):
        self.note("all-reduce", tensor)
        return tensor

    def all_gather(self, tensor, dim):
        self.note("all-gather", tensor)
        return torch.cat([tensor] * self.world_size, dim)

    def reduce_scatter(self, tensor, dim):
        return self.reduce_scatterv(tensor, dim, [tensor.shape[dim] // self.world_size])

    def all_gatherv(self, tensors, dim, sizes):
        assert dim == 0 and len(sizes) == self.world_size
        assert all(tensor.shape[0] == sizes[0] for tensor in tensors)
        self.note("all-gather", *tensors)
        return [tensor.new_zeros((sum(sizes), *tensor.shape[1:])) for tensor in tensors]

    def reduce_scatterv(self, tensor, dim, sizes):
        assert dim == 0
        kept = tensor[: sizes[0]]
        self.note("reduce-scatter", kept)
        return kept


def install_groups(tokens: int, calls: list[list[Any]]) -> None:
    """Rank 0 of TP x DP ranks, with the same number of tokens in every engine."""

    parallel_state._TP = Group(range(TP), calls)
    parallel_state._DP = Group(range(0, TP * DP, TP), calls)
    parallel_state._PP = Group(range(1), calls)
    parallel_state._EP = expert_group = Group(range(TP * DP), calls)
    manager = object.__new__(AgRsAll2AllManager)
    manager.dp_world_size, manager.world_size = DP, TP * DP
    expert_group.device_communicator = SimpleNamespace(all2all_manager=manager)
    expert_group.dispatch, expert_group.combine = manager.dispatch, manager.combine
    metadata = forward_context.DPMetadata(torch.tensor([tokens] * DP))
    forward_context._forward_context = SimpleNamespace(dp_metadata=metadata)


def expert_runner(sequence_parallel: bool) -> MoERunner:
    """vLLM's runner of an expert layer under its default backend."""

    config = FusedMoEConfig(
        num_experts=DIMS.experts,
        experts_per_token=DIMS.top_k,
        hidden_dim=DIMS.hidden,
        intermediate_size=2 * DIMS.hidden,
        num_local_experts=DIMS.experts // (TP * DP),
        num_logical_experts=DIMS.experts,
        activation=MoEActivation.SILU,
        device="cpu",
        routing_method=RoutingMethodType.DeepSeekV3,
        moe_parallel_config=FusedMoEParallelConfig.make(
            tp_size_=TP,
            pcp_size_=1,
            dp_size_=DP,
            sp_size_=TP if sequence_parallel else 1,
            vllm_parallel_config=SimpleNamespace(
                enable_expert_parallel=True,
                all2all_backend="allgather_reducescatter",
                enable_eplb=False,
            ),
        ),
        in_dtype=torch.bfloat16,
    )
    quantization = FusedMoEQuantConfig.make()
    exchange = maybe_make_prepare_finalize(config, quantization, allow_new_interface=True)
    # vLLM adds up the outputs of a token's experts with an operator for GPUs
    adder = SimpleNamespace(apply=lambda fused_expert_output, **_: fused_expert_output.sum(1))

    def experts(x, topk_weights, topk_ids, **shared):
        everything, _, _, ids, weights = exchange.prepare(
            x, topk_weights, topk_ids, DIMS.experts, None, False, quantization
        )
        produced = everything.new_zeros((len(everything), DIMS.top_k, DIMS.hidden))
        output = torch.zeros_like(x)
        exchange.finalize(output, produced, weights, ids, False, adder)
        return output

    runner = object.__new__(MoERunner)
    torch.nn.Module.__init__(runner)
    runner.moe_config = config
    runner.router = GroupedTopKRouter(DIMS.top_k, DIMS.experts, num_expert_group=1, topk_group=1)
    runner.routed_experts = SimpleNamespace(
        forward_modular=experts,
        _ensure_moe_quant_config_init=lambda: None,
        quant_method=SimpleNamespace(
            is_monolithic=False,
            supports_internal_mk=True,
            skip_forward_padding=False,
            has_unpadded_output=False,
            topk_indices_dtype=exchange.topk_indices_dtype() or torch.int32,
            moe_kernel=exchange,
        ),
    )
    runner.gate = runner._shared_experts = None
    runner.routed_input_transform = runner.routed_output_transform = None
    runner.routed_scaling_factor = 1.0
    runner.layer_name = "layer"
    runner._forward_entry = lambda hidden, logits, shared, ids, *_: runner._forward_impl(
        hidden, logits, shared, ids
    )
    return runner


def norm(hidden_states, residual=None):
    return hidden_states if residual is None else (hidden_states, residual)


def attention(reduce_results: bool) -> Callable[..., torch.Tensor]:
    """The last projection of an attention, whose sum over the ranks is what is sent."""

    projection = SimpleNamespace(
        input_is_parallel=True,
        tp_rank=0,
        tp_size=TP,
        skip_bias_add=False,
        bias=None,
        reduce_results=reduce_results,
        return_bias=False,
        quant_method=SimpleNamespace(apply=lambda layer, hidden_states, bias: hidden_states),
    )
    return lambda positions, hidden_states, *_: RowParallelLinear.forward(projection, hidden_states)


def expert_block(block: type, sequence_parallel: bool) -> Callable[..., torch.Tensor]:
    held = SimpleNamespace(
        hidden_size=DIMS.hidden,
        is_sequence_parallel=sequence_parallel,
        gate=lambda hidden: (hidden.new_zeros((len(hidden), DIMS.experts)), None),
        experts=expert_runner(sequence_parallel),
    )
    return lambda hidden_states, **options: block.forward(held, hidden_states, **options)


def two_norm_layer(sequence_parallel: bool, block: type, name: str) -> SimpleNamespace:
    """What the forward pass of a decoder layer reads."""

    whole_layer = block is deepseek_v2.DeepseekV2MoE
    return SimpleNamespace(
        input_layernorm=norm,
        post_attention_layernorm=norm,
        self_attn=attention(reduce_results=not whole_layer),
        residual_multiplier=1.0,
        routed_scaling_factor=1.0,
        use_mha=True,
        layer_idx=0,
        use_sequence_parallel_moe=sequence_parallel,
        **{name: expert_block(block, sequence_parallel)},
    )


def run_mixtral(positions, hidden_states):
    layer = two_norm_layer(False, mixtral.MixtralMoE, "block_sparse_moe")
    residual = None
    for _ in range(DIMS.layers):
        hidden_states, residual = mixtral.MixtralDecoderLayer.forward(
            layer, positions, hidden_states, residual
        )


def run_granite(positions, hidden_states):
    layer = two_norm_layer(True, granitemoe.GraniteMoeMoE, "block_sparse_moe")
    for _ in range(DIMS.layers):
        hidden_states = granitemoe.GraniteMoeDecoderLayer.forward(layer, positions, hidden_states)


def run_deepseek(positions, hidden_states):
    class Layer(SimpleNamespace):
        def __call__(self, *inputs):
            return deepseek_v2.DeepseekV2DecoderLayer.forward(self, *inputs)

    layer = Layer(**vars(two_norm_layer(True, deepseek_v2.DeepseekV2MoE, "mlp")))
    model = SimpleNamespace(
        config=SimpleNamespace(),
        hidden_size=DIMS.hidden,
        layers=[layer] * DIMS.layers,
        start_layer=0,
        end_layer=DIMS.layers,
        aux_hidden_state_layers=(),
        norm=norm,
    )
    deepseek_v2.DeepseekV2Model.forward(model, None, positions, None, hidden_states)


FRAMINGS = {"none": run_mixtral, "expert-block": run_granite, "decoder-layer": run_deepseek}


def listed(framing: str, tokens: int) -> list[list[Any]]:
    """The inventory of this repository, from the point of view of rank 0."""

    dims = replace(
        EXPERTS,
        num_layers=DIMS.layers,
        hidden_size=DIMS.hidden,
        num_experts=DIMS.experts,
        top_k=DIMS.top_k,
    )
    form = StepCollectiveForm(ExpertExchange.ALL_GATHER, framing)
    return [
        [item.work.collective, list(group), item.work.payload_bytes]
        for item in gathering_step_collectives(step(tokens), dims, range(TP), range(TP * DP), form)
        for group in item.work.groups
        if 0 in group
    ]


def framing_of(architecture: str) -> str:
    """Which part of a layer the module of an architecture splits by tokens."""

    module, _ = registry._TEXT_GENERATION_MODELS[architecture]
    text = inspect.getsource(importlib.import_module(f"vllm.model_executor.models.{module}"))
    if "tensor_model_parallel_reduce_scatter(" in text:
        return "decoder-layer"
    if "sequence_parallel_chunk(" in text:
        return "expert-block"
    return "none" if "sequence_parallel" not in text else "something else"


def source(folder: Path) -> dict[str, Any]:
    checks, sent = {}, {}
    for framing, run in FRAMINGS.items():
        for tokens in ADAPTER["real_engine"]["tokens_per_engine"]:
            calls: list[list[Any]] = []
            install_groups(tokens, calls)
            run(torch.arange(tokens), torch.zeros(tokens, DIMS.hidden, dtype=torch.bfloat16))
            checks[f"{framing}-{tokens}-tokens"] = calls == listed(framing, tokens)
            sent[f"{framing}-{tokens}-tokens"] = [
                f"{collective} in {ranks}: {size} bytes" for collective, ranks, size in calls
            ]
    framings = {
        architecture: (framing, framing_of(architecture))
        for framing, architectures in ADAPTER["sequence_parallelism_by_architecture"].items()
        for architecture in architectures
    }
    checks |= {name: found == expected for name, (expected, found) in framings.items()}
    checks["pinned_version"] = importlib.metadata.version("vllm") == "0.27.1"
    return verdict(checks, calls=sent)


if __name__ == "__main__":
    main({"source": source})
