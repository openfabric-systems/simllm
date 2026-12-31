"""The families that need the pinned vLLM.

    python pinned_vllm.py CODE_ROOT LANE FOLDER

CODE_ROOT holds the packages of this tree or those of the freeze commit. ``model`` has
the families W1 and W3 and its half of E1. ``engines`` is the family L1, ``before`` the
family L3 with the packages of the freeze commit. ``off-path`` writes what three models
that both versions read leave behind. No device and no process group is used.

In W3 the module variables in which vLLM keeps its groups hold a :class:`Group`, which
notes what this rank hands to a collective and answers with a tensor of the right shape.
The decoder layers, the expert blocks, the splitting of the tokens, the router, the
runner with its reductions, the order of the shared expert and the default exchange are
vLLM's own code. The norms and the arithmetic of the attention and of the experts send
nothing and are left out. The kernels for an all-to-all need libraries of their own, so
:class:`AllToAll` notes what they send if the experts of a token spread evenly.
"""

from __future__ import annotations

import importlib.metadata
import inspect
import json
import os
import re
import sys
from collections.abc import Callable, Iterable
from fractions import Fraction
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
# a second stream for the shared expert would need a device
os.environ["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] = "1"

import torch
from study_io import EXPECTED, refused, verdict, write_answer

CODE_ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(CODE_ROOT))

from vllm import EngineArgs, LLMEngine, SamplingParams, forward_context
from vllm.config import set_current_vllm_config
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
from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.models import deepseek_v2, ernie45_moe, glm4_moe, qwen2_moe, qwen3_moe
from vllm.model_executor.models.utils import sequence_parallel_chunk_impl

import simllm
from simllm.adapters import vllm as adapter
from simllm.core.step_io import step_result_to_json

SHAPES = EXPECTED["shapes"]
LIVE = EXPECTED["live"]
STACKS = EXPECTED["stacks_in_vllm"]
PROMPT_TOKENS, TOLERANCE_PS = (32, 2_048), 3


# The real engine


def write_lines(path: Path, lines: Iterable[str]) -> None:
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8", newline="\n")


def arguments(folder: Path, config: dict[str, Any], **flags: Any) -> EngineArgs:
    """An engine for a model of which only the ``config.json`` exists."""

    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return EngineArgs(
        model=str(folder),
        skip_tokenizer_init=True,
        enforce_eager=True,
        dtype="bfloat16",
        max_model_len=4_096,
        max_num_batched_tokens=4_096,
        max_num_seqs=4,
        num_gpu_blocks_override=512,
        enable_prefix_caching=False,
        async_scheduling=False,
        distributed_executor_backend=adapter.SimExecutor,
        **flags,
    )


def serve(folder: Path, config: dict[str, Any], gpu: str) -> dict[str, list[Fraction]]:
    """The first token and the time per later one, for each prompt in its turn."""

    adapter.reset_configuration()
    adapter.configure(
        config=adapter.SimExecutorConfig(
            gpu=gpu,
            efficiency=LIVE["efficiency"],
            emit_sampled_request_ids=True,
            step_records_path=str(folder / "records.jsonl"),
        )
    )
    statistics = folder / "statistics.jsonl"
    engine = LLMEngine.from_engine_args(
        arguments(folder / "model", config),
        stat_loggers=[partial(adapter.SimStatLogger, path=statistics)],
    )
    for tokens in PROMPT_TOKENS:
        engine.add_request(
            str(tokens),
            {"prompt_token_ids": list(range(tokens, 2 * tokens))},
            SamplingParams(
                max_tokens=LIVE["output_tokens"], temperature=0, ignore_eos=True, detokenize=False
            ),
        )
        while engine.has_unfinished_requests():
            engine.step()
    results = map(step_result_to_json, adapter.latest_executor().step_results)
    write_lines(folder / "results.jsonl", map(json.dumps, results))
    engine.engine_core.shutdown()
    # vLLM adds a random word to the name of a request
    texts = {
        path: re.sub(r'-[0-9a-f]{8}(?=")', "", path.read_text(encoding="utf-8")).splitlines()
        for path in folder.glob("*.jsonl")
    }
    for path, lines in texts.items():
        write_lines(path, lines)
    return {
        request["request_id"]: [Fraction(request["ttft_ps"]), Fraction(request["tpot_ps"])]
        for line in texts[statistics]
        for request in json.loads(line)["finished_requests"]
    }


def as_frozen(found: dict[str, list[Fraction]], frozen: dict[str, list[int]]) -> bool:
    return found.keys() == frozen.keys() and all(
        abs(got - want) <= TOLERANCE_PS
        for name, times in frozen.items()
        for got, want in zip(found[name], times, strict=True)
    )


def engines(folder: Path) -> dict[str, Any]:
    checks = {}
    for name, frozen in LIVE["engines"].items():
        shape, gpu = name.split()
        checks[name] = as_frozen(serve(folder / name, SHAPES[shape]["config"], gpu), frozen)
    return {"families": {"L1": verdict(checks)}}


def before(folder: Path) -> dict[str, Any]:
    checks = {}
    for name in SHAPES:
        run = partial(serve, folder / name, SHAPES[name]["config"], "h100")
        frozen = LIVE["vllm_before"].get(name)
        checks[name] = as_frozen(run(), frozen) if frozen else refused(
            (), run, (NotImplementedError, ValueError)
        )
    return {"families": {"L3": verdict(checks)}}


def off_path(folder: Path) -> dict[str, Any]:
    common = {
        "bos_token_id": 1, "eos_token_id": 2, "hidden_act": "silu", "hidden_size": 256,
        "intermediate_size": 512, "max_position_embeddings": 4_096, "num_attention_heads": 8,
        "num_hidden_layers": 4, "num_key_value_heads": 4, "torch_dtype": "bfloat16",
        "vocab_size": 1_024,
    }
    experts = {"num_experts_per_tok": 2, "num_local_experts": 8}
    models = {
        "llama": {"architectures": ["LlamaForCausalLM"], "model_type": "llama"},
        "granite": {"architectures": ["GraniteMoeForCausalLM"], "model_type": "granitemoe"} | experts,
        "mixtral": {"architectures": ["MixtralForCausalLM"], "model_type": "mixtral"} | experts,
    }
    for name, own in models.items():
        serve(folder / name, common | own, "h100")
    return {}


# The families W1 and E1


MODULES = {
    "ernie4_5_moe": (ernie45_moe, "Ernie4_5_MoeDecoderLayer"),
    "qwen2_moe": (qwen2_moe, "Qwen2MoeDecoderLayer"),
    "qwen3_moe": (qwen3_moe, "Qwen3MoeDecoderLayer"),
    "glm4_moe": (glm4_moe, "Glm4MoeDecoderLayer"),
}


def built_by_vllm(vllm_config: Any) -> list[list[Any]]:
    from layer_recorder import built_layers

    config = vllm_config.model_config.hf_text_config
    module, name = MODULES[config.model_type]
    layer_class = getattr(module, name)
    given = (
        {"vllm_config": vllm_config}
        if "vllm_config" in inspect.signature(layer_class).parameters
        else {"config": config}
    )
    group = SimpleNamespace(device_group=SimpleNamespace(size=lambda: 1), rank_in_group=0)
    with set_current_vllm_config(vllm_config):
        return built_layers(
            lambda layer: layer_class(**given, prefix=f"model.layers.{layer}"),
            config.num_hidden_layers,
            [module],
            get_ep_group=lambda: group,
            get_tensor_model_parallel_world_size=lambda: 1,
        )


def layers_of_vllm(folder: Path) -> dict[str, Any]:
    from layer_recorder import read_layers, reads_exactly

    routed, work = {}, {}
    for shape, rows in EXPECTED["layers_that_a_framework_routes"].items():
        for index, row in enumerate(rows):
            name = f"{shape} {json.dumps(row['change'])}" if row["change"] else shape
            config = SHAPES[shape]["config"] | row["change"]
            vllm_config = arguments(folder / f"{shape}-{index}", config).create_engine_config()
            dims = adapter.model_dims_from_vllm_config(vllm_config)
            built = built_by_vllm(vllm_config)
            routed[name] = (
                "".join(kind for kind, *_ in built) == row["vllm"] and built == read_layers(dims)
            )
            if not row["change"]:
                work[name] = reads_exactly(dims, EXPECTED["exact_work"][shape])
    config = SHAPES["qwen3-every-second-layer"]["config"]
    vllm_config = arguments(folder / "every-second", config).create_engine_config()
    work["qwen3-every-second-layer"] = reads_exactly(
        adapter.model_dims_from_vllm_config(vllm_config),
        EXPECTED["exact_work"]["qwen3-every-second-layer"],
    )
    return {"W1": verdict(routed), "E1": verdict(work)}


# The family W3

TP, DP = STACKS["tensor_ranks"], STACKS["engines"]
HIDDEN, EXPERTS, TOP_K = (STACKS[name] for name in ("hidden_size", "experts", "top_k"))
Calls = list[list[Any]]
# vLLM registers this function of its own as an operator for GPUs only
for module in (deepseek_v2, qwen3_moe):
    module.sequence_parallel_chunk = sequence_parallel_chunk_impl


class Group:
    """A process group of vLLM that notes its calls; this rank is the first member."""

    rank_in_group = 0
    is_first_rank = is_last_rank = True

    def __init__(self, ranks: range, calls: Calls) -> None:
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
        assert dim == 0 and all(tensor.shape[0] == sizes[0] for tensor in tensors)
        self.note("all-gather", *tensors)
        return [tensor.new_zeros((sum(sizes), *tensor.shape[1:])) for tensor in tensors]

    def reduce_scatterv(self, tensor, dim, sizes):
        assert dim == 0
        kept = tensor[: sizes[0]]
        self.note("reduce-scatter", kept)
        return kept


class AllToAll:
    """An exchange that sends a token to each of its experts and returns their sums."""

    def __init__(self, group: Group) -> None:
        self.group = group

    def output_is_reduced(self) -> bool:
        return True

    def topk_indices_dtype(self) -> None:
        return None

    def send(self, states: torch.Tensor) -> None:
        self.group.note("all-to-all", states[: len(states) * TOP_K // self.group.world_size])


def install_groups(tokens: int, calls: Calls) -> Group:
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
    return expert_group


def projection(reduce_results: bool) -> Callable[[torch.Tensor], torch.Tensor]:
    """The last projection of a block, whose sum over the ranks is what is sent."""

    held = SimpleNamespace(
        input_is_parallel=True,
        tp_rank=0,
        tp_size=TP,
        skip_bias_add=False,
        bias=None,
        reduce_results=reduce_results,
        return_bias=False,
        quant_method=SimpleNamespace(apply=lambda layer, hidden_states, bias: hidden_states),
    )
    return partial(RowParallelLinear.forward, held)


def mlp(block: type, reduce_results: bool = True) -> Callable[[torch.Tensor], torch.Tensor]:
    """A dense MLP of a model, or its shared expert, which reduces nothing itself."""

    last = projection(reduce_results)
    held = SimpleNamespace(
        gate_up_proj=lambda states: (states, None),
        act_fn=lambda states: states,
        down_proj=lambda states: (last(states), None),
        expert_gate=None,
    )
    return partial(block.forward, held)


def expert_runner(form: str, group: Group, shared: Callable[..., Any] | None) -> MoERunner:
    """vLLM's runner of an expert layer."""

    split = form in ("expert-block", "decoder-layer")
    reducing = form.startswith("reducing")
    config = FusedMoEConfig(
        num_experts=EXPERTS,
        experts_per_token=TOP_K,
        hidden_dim=HIDDEN,
        intermediate_size=2 * HIDDEN,
        num_local_experts=EXPERTS // (TP * DP),
        num_logical_experts=EXPERTS,
        activation=MoEActivation.SILU,
        device="cpu",
        routing_method=RoutingMethodType.DeepSeekV3,
        moe_parallel_config=FusedMoEParallelConfig.make(
            tp_size_=TP,
            pcp_size_=1,
            dp_size_=DP,
            sp_size_=TP if split else 1,
            vllm_parallel_config=SimpleNamespace(
                enable_expert_parallel=True,
                all2all_backend=(
                    "deepep_high_throughput" if reducing else "allgather_reducescatter"
                ),
                enable_eplb=False,
            ),
        ),
        in_dtype=torch.bfloat16,
    )
    quantization = FusedMoEQuantConfig.make()
    # vLLM adds up the outputs of a token's experts with an operator for GPUs
    adder = SimpleNamespace(apply=lambda fused_expert_output, **_: fused_expert_output.sum(1))
    if reducing:
        exchange = AllToAll(group)
    else:
        exchange = maybe_make_prepare_finalize(config, quantization, allow_new_interface=True)

    def experts(x, topk_weights, topk_ids, **_):
        if reducing:
            for _phase in ("dispatch", "combine"):
                exchange.send(x)
            return torch.zeros_like(x)
        everything, _, _, ids, weights = exchange.prepare(
            x, topk_weights, topk_ids, EXPERTS, None, False, quantization
        )
        produced = everything.new_zeros((len(everything), TOP_K, HIDDEN))
        output = torch.zeros_like(x)
        exchange.finalize(output, produced, weights, ids, False, adder)
        return output

    runner = object.__new__(MoERunner)
    torch.nn.Module.__init__(runner)
    runner.moe_config = config
    runner.router = GroupedTopKRouter(TOP_K, EXPERTS, num_expert_group=1, topk_group=1)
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
    if shared is not None:
        runner._shared_experts = SharedExperts(shared, config, False, lambda: False)
    runner.routed_input_transform = runner.routed_output_transform = None
    runner.routed_scaling_factor = 1.0
    runner.layer_name = "layer"
    runner._forward_entry = lambda hidden, logits, shared, ids, *_: runner._forward_impl(
        hidden, logits, shared, ids
    )
    return runner


def norm(hidden_states, residual=None):
    return hidden_states if residual is None else (hidden_states, residual)


#: the model whose layers run for a form: a layer, a dense MLP and an expert block
ERNIE = (
    ernie45_moe.Ernie4_5_MoeDecoderLayer, ernie45_moe.Ernie4_5_MoeMLP, ernie45_moe.Ernie4_5_MoeMoE
)
RUN_BY = {
    **dict.fromkeys(("reducing", "reducing-shared", "all-gather", "all-gather-shared"), ERNIE),
    "expert-block": (
        qwen3_moe.Qwen3MoeDecoderLayer, qwen3_moe.Qwen3MoeMLP, qwen3_moe.Qwen3MoeSparseMoeBlock
    ),
    "decoder-layer": (
        deepseek_v2.DeepseekV2DecoderLayer, deepseek_v2.DeepseekV2MLP, deepseek_v2.DeepseekV2MoE
    ),
}


def called_by_vllm(form: str, schedule: str) -> Calls:
    """What rank 0 calls in one forward pass over a stack of these layers."""

    tokens = STACKS["tokens"]
    calls: Calls = []
    group = install_groups(tokens, calls)
    layer_class, dense_class, expert_class = RUN_BY[form]
    split = form in ("expert-block", "decoder-layer")
    whole_layers = form == "decoder-layer"
    shared = mlp(dense_class, reduce_results=False) if form.endswith("-shared") else None

    class Layer(SimpleNamespace):
        def __call__(self, *inputs):
            return layer_class.forward(self, *inputs)

    def layer(kind: str) -> Layer:
        routed = kind == "r"
        block = SimpleNamespace(
            hidden_size=HIDDEN,
            is_sequence_parallel=split,
            gate=lambda states: (states.new_zeros((len(states), EXPERTS)), None),
            experts=expert_runner(form, group, shared),
        )
        attention = projection(reduce_results=not (whole_layers and routed))
        return Layer(
            input_layernorm=norm,
            post_attention_layernorm=norm,
            self_attn=lambda positions, hidden_states: attention(hidden_states),
            mlp=partial(expert_class.forward, block) if routed else mlp(dense_class),
            use_mha=True,
            layer_idx=0,
            routed_scaling_factor=1.0,
            use_sequence_parallel_moe=whole_layers and routed,
        )

    layers = [layer(kind) for kind in schedule]
    positions = torch.arange(tokens)
    states = torch.zeros(tokens, HIDDEN, dtype=torch.bfloat16)
    if whole_layers:
        model = SimpleNamespace(
            config=SimpleNamespace(),
            hidden_size=HIDDEN,
            layers=layers,
            start_layer=0,
            end_layer=len(layers),
            aux_hidden_state_layers=(),
            norm=norm,
        )
        deepseek_v2.DeepseekV2Model.forward(model, None, positions, None, states)
    else:
        residual = None
        for one in layers:
            states, residual = one(positions, states, residual)
    return calls


def listed(form: str, schedule: str) -> Calls:
    """The inventory of this repository, from the point of view of rank 0."""

    from lanes import FORMS, seen_by_rank_0
    from workload import step

    from simllm.compute import ModelDims, with_routed_layers
    from simllm.traffic import ExpertExchange, StepCollectiveForm, gathering_step_collectives

    plain = ModelDims(
        num_layers=len(schedule),
        hidden_size=HIDDEN,
        intermediate_size=4 * HIDDEN,
        num_heads=2,
        num_kv_heads=2,
        head_size=16,
        vocab_size=64,
        dtype_bytes=2,
        num_experts=EXPERTS,
        top_k=TOP_K,
        moe_intermediate_size=2 * HIDDEN,
        local_num_experts=EXPERTS // (TP * DP),
    )
    dims = with_routed_layers(
        plain,
        [layer for layer, kind in enumerate(schedule) if kind == "r"],
        shared_expert_intermediate_size=HIDDEN if form.endswith("-shared") else 0,
    )
    framing = FORMS[form]["framing"]
    exchange = (
        StepCollectiveForm(ExpertExchange.ALL_TO_ALL)
        if framing == "reducing"
        else StepCollectiveForm(ExpertExchange.ALL_GATHER, framing)
    )
    return [
        [collective.replace("allv", "all"), ranks, size]
        for item in gathering_step_collectives(
            step(STACKS["tokens"]), dims, range(TP), range(TP * DP), exchange
        )
        for _, collective, ranks, size in [seen_by_rank_0(item.layer, item.work)]
    ]


def model(folder: Path) -> dict[str, Any]:
    checks = {}
    for name, frozen in STACKS["calls"].items():
        checks[f"{name} vLLM"] = called_by_vllm(*name.split()) == frozen
        checks[f"{name} inventory"] = listed(*name.split()) == frozen
    families = {**layers_of_vllm(folder), "W3": verdict(checks)}
    return {"families": families, "version": importlib.metadata.version("vllm")}


LANES = {"model": model, "engines": engines, "before": before, "off-path": off_path}


def require_the_pinned_code() -> None:
    if not Path(simllm.__file__).resolve().is_relative_to(CODE_ROOT):
        raise RuntimeError(f"{simllm.__file__} is not the code of {CODE_ROOT}")
    if importlib.metadata.version("vllm") != EXPECTED["pinned_frameworks"]["vllm"]:
        raise RuntimeError("void: another version of vLLM")


if __name__ == "__main__":
    require_the_pinned_code()
    write_answer(Path(sys.argv[3]), LANES[sys.argv[2]](Path(sys.argv[3])))
