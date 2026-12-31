"""The refusal controls R1 to R6.

    python refusals.py FOLDER

What the readers do cover is in the families W1 and W2, with real configurations. Here
a configuration is a plain object with the fields of a ``config.json``.
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from lanes import Cell, captured_routing
from study_io import EXPECTED, refused, verdict, write_answer
from workload import SHAPES

from simllm.adapters.sglang import model_dims_from_sglang
from simllm.adapters.vllm_standin import small_llama, standin_config, standin_vllm
from simllm.backends import SerialStepLowererConfig
from simllm.compute import MixedModelDims, ModelDims, RoutedComputeConfig
from simllm.traffic import MoeLayerComputeSplit

CONTROLS = EXPECTED["refusal_controls"]
CELL = Cell.named("glm reducing-shared tp2-dp4 1 prefix")
Case = tuple[dict[str, Any], dict[str, int]]


def schedules_that_say_nothing() -> dict[str, bool]:
    fields = {field.name: getattr(CELL.dims, field.name) for field in dataclasses.fields(ModelDims)}
    without_experts = fields | {"num_experts": 0, "top_k": 0}
    values = {
        "a-layer-that-is-not-there": fields | {"moe_layers": (1, 6)},
        "a-layer-twice": fields | {"moe_layers": (1, 1)},
        "layers-out-of-order": fields | {"moe_layers": (2, 1)},
        "routed-layers-without-experts": without_experts | {"moe_layers": (1,)},
        "a-negative-shared-width": fields
        | {"moe_layers": (1,), "shared_expert_intermediate_size": -1},
        "no-schedule-at-all": fields,
    }
    return {
        name: refused(
            words,
            partial(MixedModelDims, **values[name]),
            TypeError if name == "no-schedule-at-all" else ValueError,
        )
        for name, words in CONTROLS["R1"]["words"].items()
    }


def computation_that_is_not_split() -> dict[str, dict[str, bool]]:
    split = MoeLayerComputeSplit(
        pre_dispatch_ns=1, routed_expert_ns=1, shared_expert_ns=1, post_combine_ns=1
    )
    alone = Cell("glm", "reducing", "tp1-dp4", 1, CELL.schedule)
    unpriced = alone, replace(alone, form="reducing-shared").all("r")

    def routed_compute(cell: Cell) -> SerialStepLowererConfig:
        return SerialStepLowererConfig(
            cell.dims,
            cell.tp_ranks,
            ep_ranks=cell.ep_ranks,
            routed_moe_supply=captured_routing(cell, cell.routed),
            routed_compute=RoutedComputeConfig(),
        )

    other_layers = captured_routing(CELL, range(5))
    return {
        "R2": {
            "a-dense-layer": refused(
                CONTROLS["R2"]["words"], partial(CELL.render, moe_layer_split=split)
            )
        },
        "R3": {
            name: refused(CONTROLS["R3"]["words"], partial(routed_compute, one))
            for name, one in zip(CONTROLS["R3"]["cases"], unpriced, strict=True)
        },
        "R4": {
            "routing-of-other-layers": refused(
                CONTROLS["R4"]["words"], partial(CELL.render, routed_supply=other_layers)
            )
        },
    }


def configurations_of_vllm() -> dict[str, Case]:
    """The fields of the model, and its ranks where they matter."""

    per_token = {"num_experts_per_tok": 8}
    granite = {
        "architectures": ["GraniteMoeForCausalLM"], "intermediate_size": 512,
        "num_local_experts": 32, **per_token,
    }
    return {
        "DeepseekV2ForCausalLM": (
            {
                "architectures": ["DeepseekV2ForCausalLM"], "first_k_dense_replace": 1,
                "kv_lora_rank": 512, "moe_intermediate_size": 1_536, "n_routed_experts": 160,
                "n_shared_experts": 2, **per_token,
            },
            {},
        ),
        "GraniteMoeSharedForCausalLM": (
            granite
            | {
                "architectures": ["GraniteMoeSharedForCausalLM"], "shared_intermediate_size": 1_024
            },
            {},
        ),
        "JambaForCausalLM": (
            {
                "architectures": ["JambaForCausalLM"], "expert_layer_offset": 1,
                "expert_layer_period": 2, "num_experts": 16, "num_experts_per_tok": 2,
            },
            {},
        ),
        "granite-with-a-shared-width": (granite | {"shared_expert_intermediate_size": 1_024}, {}),
        "granite-with-a-dense-prefix": (granite | {"first_k_dense_replace": 1}, {}),
        "qwen3-shared-expert-with-split-tokens": (
            SHAPES["qwen3-30b-a3b"]["config"] | {"shared_expert_intermediate_size": 1_024},
            {"tensor_parallel_size": 2, "data_parallel_size": 2},
        ),
    }


def refused_by_the_vllm_reader() -> dict[str, bool]:
    checks = {}
    with standin_vllm() as adapter:
        for name, (fields, ranks) in configurations_of_vllm().items():
            config = standin_config(hf_config=small_llama(**fields), **ranks)
            config.parallel_config.enable_expert_parallel = bool(ranks)
            checks[name] = refused(
                CONTROLS["R5"]["words"][name],
                partial(adapter.model_dims_from_vllm_config, config),
                NotImplementedError,
            )
    return checks


def configurations_of_sglang() -> dict[str, Case]:
    small = SHAPES["qwen3-30b-a3b"]["config"]
    qwen3, qwen2, ernie, glm = (
        SHAPES[name]["config"]
        for name in ("qwen3-30b-a3b", "qwen1.5-moe-a2.7b", "ernie-4.5-21b-a3b", "glm-4.5-air")
    )
    ffn_config = SimpleNamespace(moe_num_experts=16, moe_top_k=4, ffn_hidden_size=10_752)
    quant_mixtral = {
        "architectures": ["QuantMixtralForCausalLM"], "intermediate_size": 14_336,
        "model_type": "quant_mixtral", "num_experts_per_tok": 2, "num_local_experts": 8,
    }
    return {
        "dbrx": (
            small_without(small)
            | {
                "architectures": ["DbrxForCausalLM"], "ffn_config": ffn_config,
                "model_type": "dbrx",
            },
            {},
        ),
        "deepseek_v3": (
            glm | {"architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3"}, {}
        ),
        "quant_mixtral": (small_without(small) | quant_mixtral, {}),
        "qwen3-with-a-shared-width": (qwen3 | {"shared_expert_intermediate_size": 1_024}, {}),
        "qwen3-every-second-layer": (qwen3 | {"decoder_sparse_step": 2}, {}),
        "qwen3-with-a-listed-dense-layer": (qwen3 | {"mlp_only_layers": [5]}, {}),
        "qwen2-every-second-layer": (qwen2 | {"decoder_sparse_step": 2}, {}),
        "qwen2-with-a-listed-dense-layer": (qwen2 | {"mlp_only_layers": [5]}, {}),
        "ernie-on-two-tensor-ranks": (ernie, {"tp_size": 2}),
        "glm-on-two-expert-ranks": (glm, {"moe_ep_size": 2}),
    }


def small_without(config: dict[str, Any]) -> dict[str, Any]:
    """The configuration without the fields that say something of its experts."""

    words = ("expert", "moe", "mlp", "sparse")
    return {name: value for name, value in config.items() if not any(w in name for w in words)}


def read_by_sglang(fields: dict[str, Any], ranks: dict[str, int]) -> Callable[[], ModelDims]:
    hf = SimpleNamespace(**fields)
    config = SimpleNamespace(
        hf_config=hf,
        hf_text_config=hf,
        num_hidden_layers=hf.num_hidden_layers,
        num_attention_heads=hf.num_attention_heads,
        head_dim=128,
        vocab_size=hf.vocab_size,
        dtype=SimpleNamespace(itemsize=2),
        get_num_kv_heads=lambda tp: hf.num_key_value_heads // tp,
    )
    return partial(model_dims_from_sglang, config, **ranks)


def refused_by_the_sglang_reader() -> dict[str, bool]:
    configurations = configurations_of_sglang()
    return {
        name: refused(
            CONTROLS["R6"]["words"], read_by_sglang(*configurations[name]), NotImplementedError
        )
        for name in CONTROLS["R6"]["cases"]
    }


if __name__ == "__main__":
    found = {
        "R1": schedules_that_say_nothing(),
        **computation_that_is_not_split(),
        "R5": refused_by_the_vllm_reader(),
        "R6": refused_by_the_sglang_reader(),
    }
    controls = {name: verdict(checks) for name, checks in found.items()}
    write_answer(Path(sys.argv[1]), {"refusal_controls": controls})
