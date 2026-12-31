"""Decoder layers that a framework builds itself, without their weights."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from types import ModuleType
from typing import Any
from unittest import mock

import torch

from simllm.compute import MixedModelDims, ModelDims, routed_layers

#: stands in for a part whose size does not matter here, whatever is asked of it
NOTHING = mock.MagicMock()
OTHER_PARTS = ("LayerCommunicator", "LayerScatterModes", "ReplicatedLinear", "RMSNorm", "TopK")


def built_layers(
    build: Callable[[int], Any], layers: int, modules: list[ModuleType], **settings: Any
) -> list[list[Any]]:
    """What ``build`` makes of each layer: ``d`` or ``r``, and its MLP parameters.

    A token uses the first number of parameters, and the layer holds the second. The
    parallel linear layers and the experts of ``modules`` become recorders, and what is
    not an MLP becomes nothing. ``settings`` replaces what asks for a running engine.
    """

    linears: list[int] = []
    experts: list[list[int]] = []

    def linear(input_size: int, output_size: int | list[int], *_: Any, **__: Any) -> Any:
        outputs = output_size if isinstance(output_size, list) else [output_size]
        linears.append(input_size * sum(outputs))
        return NOTHING

    def routed(
        *, num_experts: int, top_k: int, hidden_size: int, intermediate_size: int, **_: Any
    ) -> Any:
        experts.append([3 * hidden_size * intermediate_size * n for n in (top_k, num_experts)])
        return NOTHING

    recorders = {
        "MergedColumnParallelLinear": linear,
        "RowParallelLinear": linear,
        "FusedMoEFactory": routed,
        "get_moe_impl_class": lambda *_: routed,
        **dict.fromkeys(OTHER_PARTS, NOTHING),
        **settings,
    }
    rows = []
    with ExitStack() as patches, torch.device("meta"):
        for module in modules:
            own = {name: value for name, value in recorders.items() if hasattr(module, name)}
            own |= {name: NOTHING for name in vars(module) if name.endswith(("Attention", "Gate"))}
            patches.enter_context(mock.patch.multiple(module, **own))
        for layer in range(layers):
            linears.clear()
            experts.clear()
            build(layer)
            parameters = [sum(linears) + sum(one[side] for one in experts) for side in (0, 1)]
            rows.append(["r" if experts else "d", *parameters])
    return rows


def read_layers(dims: ModelDims) -> list[list[Any]]:
    """The same rows from the geometry that a reader returns."""

    if not isinstance(dims, MixedModelDims):
        kind = "r" if dims.num_experts else "d"
        totals = dims.mlp_active_params, dims.mlp_resident_params
        return [[kind, *(total // dims.num_layers for total in totals)]] * dims.num_layers
    kinds = [dims.layer_mlp_params(experts) for experts in (dims.top_k, dims.resident_experts)]
    routed = routed_layers(dims)
    return [
        ["dr"[layer in routed], *(pair[layer in routed] for pair in kinds)]
        for layer in range(dims.num_layers)
    ]


def exact_work_of(dims: ModelDims) -> dict[str, Any]:
    """The columns of ``exact_work`` that a geometry has."""

    rows = read_layers(dims)
    used, held = ({kind: row[side] for kind, *row in rows} for side in (0, 1))
    return {
        "routed_layers": len(routed_layers(dims)),
        "attention_parameters_per_layer": dims.attention_params // dims.num_layers,
        "mlp_parameters_per_token": used,
        "mlp_parameters_held": held,
        "parameters_used_per_token": dims.attention_params + dims.mlp_active_params,
        "parameters_held": dims.attention_params + dims.mlp_resident_params,
        "weight_bytes": dims.weight_bytes,
    }


def reads_exactly(dims: ModelDims, frozen: dict[str, Any]) -> bool:
    found = exact_work_of(dims)
    return found == {name: frozen[name] for name in found}
