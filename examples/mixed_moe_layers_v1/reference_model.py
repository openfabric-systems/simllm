"""The families E2 and E3, with the model classes of the transformers library.

    python reference_model.py CODE_ROOT FOLDER

It runs where vLLM is installed, because its reader gives the geometry of the tiny
models. The large ones have no memory behind their parameters.
"""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from study_io import EXPECTED, verdict, write_answer
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))

from layer_recorder import read_layers
from pinned_vllm import SHAPES, adapter, arguments, require_the_pinned_code

#: the parameters of a layer that its geometry has, and those that no geometry has
PROJECTION = re.compile(r"model\.layers\.(\d+)\.(self_attn|mlp)\.(.*_proj)(\.weight)?")
LEFT_OUT = re.compile(r"norm|embed_tokens|lm_head|\.bias$|\.gate\.|shared_expert_gate")
#: what makes a model of the same kind small enough to run here
TINY = {
    "bos_token_id": 1, "eos_token_id": 2, "head_dim": 8, "hidden_size": 32,
    "intermediate_size": 48, "moe_intermediate_size": 16, "moe_k": 3, "moe_layer_end_index": 5,
    "moe_num_experts": 8, "n_routed_experts": 8, "num_attention_heads": 4, "num_experts": 8,
    "num_experts_per_tok": 3, "num_hidden_layers": 6, "num_key_value_heads": 2,
    "shared_expert_intermediate_size": 24, "vocab_size": 64,
}
TOKENS = 5


def model_of(config: dict[str, Any]) -> torch.nn.Module:
    # the default operator multiplies all experts at once, and the counter does not know it
    return AutoModelForCausalLM.from_config(
        AutoConfig.for_model(**config), experts_implementation="eager"
    )


def held_by_the_reference() -> dict[str, bool]:
    checks = {}
    for name, row in SHAPES.items():
        with torch.device("meta"):
            model = model_of(row["config"])
        layers: dict[int, dict[str, int]] = defaultdict(lambda: {"self_attn": 0, "mlp": 0})
        routed, outside, unknown = set(), 0, []
        for parameter, tensor in model.named_parameters():
            projection = PROJECTION.fullmatch(parameter)
            if projection is None:
                outside += tensor.numel()
                if not LEFT_OUT.search(parameter):
                    unknown.append(parameter)
                continue
            layer, part, own, _ = projection.groups()
            layers[int(layer)][part] += tensor.numel()
            if own.startswith("experts."):
                routed.add(int(layer))
        frozen = EXPECTED["exact_work"][name]
        rows = [
            {
                "self_attn": frozen["attention_parameters_per_layer"],
                "mlp": frozen["mlp_parameters_held"][kind],
            }
            for kind in row["schedule"]
        ]
        checks |= {
            f"{name} layers": [layers[layer] for layer in range(row["layers"])] == rows
            and routed == {layer for layer, kind in enumerate(row["schedule"]) if kind == "r"},
            f"{name} left out": not unknown
            and outside == frozen["parameters_outside_the_dims"],
            f"{name} whole model": sum(one.numel() for one in model.parameters())
            == frozen["parameters_of_the_reference_model"],
        }
    return checks


def counted_by_torch(folder: Path) -> dict[str, bool]:
    checks = {}
    for name, row in SHAPES.items():
        config = {key: TINY.get(key, value) for key, value in row["config"].items()}
        read = arguments(folder / name, config).create_engine_config()
        layers = read_layers(adapter.model_dims_from_vllm_config(read))
        model = model_of(config).eval()
        counter = FlopCounterMode(display=False)
        with counter, torch.no_grad():
            model(torch.arange(3, 3 + TOKENS)[None])
        counts = {
            module.partition(".layers.")[2]: sum(operators.values())
            for module, operators in counter.get_flop_counts().items()
        }
        checks[name] = [
            counts[f"{layer}.mlp"]
            - sum(counts.get(f"{layer}.mlp.{gate}", 0) for gate in ("gate", "shared_expert_gate"))
            for layer in range(TINY["num_hidden_layers"])
        ] == [2 * TOKENS * used for _, used, _ in layers]
    return checks


if __name__ == "__main__":
    require_the_pinned_code()
    target = Path(sys.argv[2])
    families = {"E2": held_by_the_reference(), "E3": counted_by_torch(target)}
    write_answer(target, {"families": {name: verdict(found) for name, found in families.items()}})
