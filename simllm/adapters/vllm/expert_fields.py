"""Where the model classes of vLLM 0.27.1 read the geometry of their expert layers.

A mixture of experts states its geometry in the ``config.json`` of the checkpoint, but
the model classes agree neither on the names nor on the rules. Granite calls the width of
an expert ``intermediate_size``. Qwen calls it ``moe_intermediate_size``, and the first
name means its dense layers. Each class also decides with its own fields which layers are
routed and how wide the shared expert is that every token passes beside its own.

A class is in :data:`EXPERT_FIELDS_BY_ARCHITECTURE` only after its code was read. Another
model in which vLLM counts experts is refused, because its geometry would be a guess. A
class of the table refuses a field that asks for a dense layer or a shared expert and that
its code does not read (VLLM-57).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from numbers import Integral
from typing import Any

#: fields whose positive value asks for a shared expert or for dense layers
UNSUPPORTED_POSITIVE_MOE_FIELDS = (
    "n_shared_experts",
    "num_shared_experts",
    "shared_expert_intermediate_size",
    "moe_shared_expert_intermediate_size",
    "shared_intermediate_size",
    "first_k_dense_replace",
    "num_dense_layers",
)

#: strides that ask for dense layers unless they are 1
UNSUPPORTED_STRIDE_MOE_FIELDS = ("moe_layer_freq", "decoder_sparse_step")

#: lists that name dense layers
UNSUPPORTED_LAYER_LIST_MOE_FIELDS = ("mlp_only_layers",)

#: every field that is refused in a class that does not read it
UNSUPPORTED_VLLM_MOE_FIELDS = (
    UNSUPPORTED_POSITIVE_MOE_FIELDS
    + UNSUPPORTED_STRIDE_MOE_FIELDS
    + UNSUPPORTED_LAYER_LIST_MOE_FIELDS
)


@dataclass(frozen=True)
class ExpertFields:
    """How one model class reads its expert layers.

    ``experts``, ``top_k`` and ``width`` name the fields for the experts of a layer, for
    those that a token uses, and for the width of one. ``routes`` says whether a layer of
    the model is routed, and ``shared_width`` how wide its shared experts are together.
    ``reads`` names the :data:`UNSUPPORTED_VLLM_MOE_FIELDS` that the class does read.
    """

    experts: str
    top_k: str
    width: str
    routes: Callable[[Any, int], bool] = lambda config, layer: True
    shared_width: Callable[[Any], int] = lambda config: 0
    reads: frozenset[str] = frozenset()

    def refuse_unread(self, architecture: str | None, *configs: Any) -> None:
        """Refuse a field that asks for something that this class does not build."""

        for name in UNSUPPORTED_VLLM_MOE_FIELDS:
            for value in (getattr(config, name, None) for config in configs):
                if value is None or name in self.reads or not _asks(name, value):
                    continue
                raise NotImplementedError(
                    f"vLLM MoE field {name}={value!r} asks for a dense layer or a shared "
                    f"expert, and the code of {architecture or 'a class without a name'} "
                    "does not read it; tracked by VLLM-57"
                )


def _asks(name: str, value: Any) -> bool:
    if name in UNSUPPORTED_LAYER_LIST_MOE_FIELDS:
        return bool(value)
    number = _integer(name, value)
    return number != 1 if name in UNSUPPORTED_STRIDE_MOE_FIELDS else number > 0


def _integer(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"vLLM MoE mechanism field {name} must be an integer, got {value!r}")
    return int(value)


def _field(config: Any, name: str, default: int | None = None) -> int:
    value = getattr(config, name, None)
    return _integer(name, default if value is None else value)


def _qwen_routes(config: Any, layer: int) -> bool:
    """``qwen2_moe.py:309-315`` and ``qwen3_moe.py:386-392``."""

    listed_dense = getattr(config, "mlp_only_layers", None) or ()
    return layer not in listed_dense and (layer + 1) % _field(config, "decoder_sparse_step", 1) == 0


def _glm_routes(config: Any, layer: int) -> bool:
    """``glm4_moe.py:358-361``."""

    return layer >= _field(config, "first_k_dense_replace")


def _ernie_routes(config: Any, layer: int) -> bool:
    """``ernie45_moe.py:338-351``. The interval counts from the first layer of the model."""

    first = _field(config, "moe_layer_start_index", 0)
    last = _field(config, "moe_layer_end_index", layer)
    return (
        bool(getattr(config, "use_moe", True))
        and first <= layer <= last
        and (layer + 1) % _field(config, "moe_layer_interval", 1) == 0
    )


def _several(count: str) -> Callable[[Any], int]:
    """Shared experts that are each as wide as a routed one."""

    return lambda config: _field(config, "moe_intermediate_size") * _field(config, count, 0)


#: every layer is routed, and ``intermediate_size`` is the width of an expert
_ALL_ROUTED = ExpertFields("num_local_experts", "num_experts_per_tok", "intermediate_size")
_QWEN = ExpertFields(
    "num_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    routes=_qwen_routes,
    shared_width=lambda config: _field(config, "shared_expert_intermediate_size", 0),
    reads=frozenset({"shared_expert_intermediate_size", "decoder_sparse_step", "mlp_only_layers"}),
)

EXPERT_FIELDS_BY_ARCHITECTURE: Mapping[str, ExpertFields] = {
    "GraniteMoeForCausalLM": _ALL_ROUTED,
    "MixtralForCausalLM": _ALL_ROUTED,
    "PhiMoEForCausalLM": _ALL_ROUTED,
    "GptOssForCausalLM": _ALL_ROUTED,
    "MiniMaxM2ForCausalLM": _ALL_ROUTED,
    "OlmoeForCausalLM": replace(_ALL_ROUTED, experts="num_experts"),
    "Qwen2MoeForCausalLM": _QWEN,
    "Qwen3MoeForCausalLM": _QWEN,
    "Glm4MoeForCausalLM": ExpertFields(
        "n_routed_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        routes=_glm_routes,
        shared_width=_several("n_shared_experts"),
        reads=frozenset({"n_shared_experts", "first_k_dense_replace"}),
    ),
    "Ernie4_5_MoeForCausalLM": ExpertFields(
        "moe_num_experts",
        "moe_k",
        "moe_intermediate_size",
        routes=_ernie_routes,
        shared_width=_several("moe_num_shared_experts"),
    ),
}


def expert_fields(
    architecture: str | None, *configs: Any, has_experts: bool
) -> ExpertFields | None:
    """The fields of the experts of a model, or None if all its layers are dense.

    The first of ``configs`` is the one that the class reads, and any other is searched
    for unread fields too. ``has_experts`` is vLLM's own answer. A configuration without
    the name of a class is read like that of Granite.
    """

    fields = EXPERT_FIELDS_BY_ARCHITECTURE.get(architecture) if architecture else _ALL_ROUTED
    if fields is not None and getattr(configs[0], fields.experts, None):
        fields.refuse_unread(architecture, *configs)
        return fields
    if has_experts:
        raise NotImplementedError(
            f"vLLM counts experts in this model, but how its class {architecture!r} reads "
            "and places them is not known here; its geometry is tracked by VLLM-57 and "
            "what it sends by VLLM-56"
        )
    return None
