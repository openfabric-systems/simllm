"""The families that need the pinned SGLang.

    python pinned_sglang.py CODE_ROOT LANE FOLDER

CODE_ROOT holds the packages of this tree or those of the freeze commit. ``model`` has
the family W2 and its half of E1. ``engines`` has the families L2 and L4. ``off-path``
writes what four models that both versions read leave behind. No device is used.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys
from fractions import Fraction
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from sglang.srt.distributed.parallel_state import cleanup_dist_env_and_memory
from study_io import EXPECTED, refused, verdict, write_answer

CODE_ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(CODE_ROOT))

import simllm
from simllm.adapters.sglang import install
from simllm.adapters.sglang.pump import (
    SglangSchedulerPump,
    build_in_process_scheduler,
    tokenized_generate_request,
)
from simllm.adapters.sglang.worker import (
    SimWorkerConfig,
    configure,
    latest_worker,
    model_dims_from_sglang,
    reset_configuration,
)
from simllm.core import step_record_to_json, step_result_to_json

SHAPES = EXPECTED["shapes"]
LIVE = EXPECTED["live"]
PROMPT_TOKENS, TOLERANCE_PS = (32, 2_048), 3


def model_folder(folder: Path, config: dict[str, Any]) -> Path:
    """A model of which only the ``config.json`` exists."""

    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return folder


def serve(
    folder: Path, config: dict[str, Any], gpu: str, dims: Any = None
) -> dict[str, list[Fraction]]:
    """The first token and the time per later one, for each prompt in its turn."""

    reset_configuration()
    configure(
        config=SimWorkerConfig(
            mode="virtual", gpu=gpu, efficiency=LIVE["efficiency"], model_dims_override=dims
        )
    )
    scheduler = build_in_process_scheduler(
        model_path=str(model_folder(folder / "model", config)),
        dtype="bfloat16",
        context_length=4_096,
        max_total_tokens=8_192,
        max_running_requests=4,
    )
    worker, pump = latest_worker(), SglangSchedulerPump(scheduler)
    times = {}
    for tokens in PROMPT_TOKENS:
        start = len(worker.step_results)
        pump.submit(
            [
                tokenized_generate_request(
                    request_id=str(tokens),
                    # another first token than in the other prompt, or SGLang reuses its KV
                    input_token_ids=list(range(tokens, 2 * tokens)),
                    max_new_tokens=LIVE["output_tokens"],
                )
            ]
        )
        while pump.has_unfinished_requests:
            pump.step()
        first, *others = (result.step_latency_ps for result in worker.step_results[start:])
        times[str(tokens)] = [Fraction(first), Fraction(sum(others), LIVE["output_tokens"] - 1)]
    for name, rows, to_json in (
        ("records", worker.step_records, step_record_to_json),
        ("results", worker.step_results, step_result_to_json),
    ):
        text = "".join(json.dumps(to_json(row)) + "\n" for row in rows)
        (folder / f"{name}.jsonl").write_text(text, encoding="utf-8", newline="\n")
    cleanup_dist_env_and_memory()  # SGLang keeps one engine in a process
    return times


def as_frozen(found: dict[str, list[Fraction]], frozen: dict[str, list[int]]) -> bool:
    return found.keys() == frozen.keys() and all(
        abs(got - want) <= TOLERANCE_PS
        for name, times in frozen.items()
        for got, want in zip(found[name], times, strict=True)
    )


def whole_model_dims(shape: str, form: str) -> Any:
    """What the reader gives today, without the schedule and the shared expert."""

    from workload import dims_of, shape_of

    routed = form != "every_layer_dense"
    layers = SHAPES[shape]["layers"]
    changed = {"schedule": ("r" if routed else "d") * layers, "shared": 0}
    return dims_of(shape, shape_of(shape, tp=1, ranks=1, **changed))


def engines(folder: Path) -> dict[str, Any]:
    released, by_hand = {}, {}
    for name, frozen in LIVE["engines"].items():
        shape, gpu = name.split()
        if shape in EXPECTED["layers_that_a_framework_routes"]:
            found = serve(folder / name, SHAPES[shape]["config"], gpu)
            released[name] = as_frozen(found, frozen)
    for shape, forms in LIVE["sglang_with_whole_model_dims"].items():
        for form, frozen in forms.items():
            dims = whole_model_dims(shape, form)
            found = serve(folder / f"{shape} {form}", SHAPES[shape]["config"], "h100", dims)
            by_hand[f"{shape} {form}"] = as_frozen(found, frozen)
    return {"families": {"L2": verdict(released), "L4": verdict(by_hand)}}


def off_path(folder: Path) -> dict[str, Any]:
    common = {
        "bos_token_id": 1, "eos_token_id": 2, "head_dim": 32, "hidden_act": "silu",
        "hidden_size": 256, "intermediate_size": 512, "max_position_embeddings": 4_096,
        "num_attention_heads": 8, "num_hidden_layers": 4, "num_key_value_heads": 4,
        "torch_dtype": "bfloat16", "vocab_size": 4_096,
    }
    experts = {"num_experts_per_tok": 2, "num_local_experts": 8}
    models = {
        "llama": {"architectures": ["LlamaForCausalLM"], "model_type": "llama"},
        "granite": {"architectures": ["GraniteMoeForCausalLM"], "model_type": "granitemoe"} | experts,
        "mixtral": {"architectures": ["MixtralForCausalLM"], "model_type": "mixtral"} | experts,
        "qwen3": {
            "architectures": ["Qwen3MoeForCausalLM"], "decoder_sparse_step": 1,
            "mlp_only_layers": [], "model_type": "qwen3_moe", "moe_intermediate_size": 128,
            "num_experts": 8, "num_experts_per_tok": 2,
        },
    }
    for name, own in models.items():
        serve(folder / name, common | own, "h100")
    return {}


def built_by_sglang(config: Any, fused: bool) -> list[list[Any]]:
    """``fused`` puts the shared expert of GLM into the kernel of the routed ones."""

    from layer_recorder import built_layers
    from sglang.srt.models import deepseek_v2, ernie4, glm4_moe, qwen2_moe, qwen3_moe

    layer_class, *modules = {
        "ernie4_5_moe": (ernie4.Ernie4DecoderLayer, ernie4, deepseek_v2),
        "qwen2_moe": (qwen2_moe.Qwen2MoeDecoderLayer, qwen2_moe),
        "qwen3_moe": (qwen3_moe.Qwen3MoeDecoderLayer, qwen3_moe, qwen2_moe),
        "glm4_moe": (glm4_moe.Glm4MoeDecoderLayer, glm4_moe),
    }[config.model_type]
    alone = dict.fromkeys(("attn_tp_size", "moe_ep_size", "moe_tp_size", "tp_size"), 1)
    return built_layers(
        lambda layer: layer_class(config, layer),
        config.num_hidden_layers,
        modules,
        enable_moe_dense_fully_dp=lambda: False,
        get_exec=lambda: SimpleNamespace(moe=SimpleNamespace(ep_num_redundant_experts=0)),
        get_parallel=lambda: SimpleNamespace(attn_tp_rank=0, **alone),
        is_shared_experts_fusion_disabled=lambda: not fused,
    )


def model(folder: Path) -> dict[str, Any]:
    from layer_recorder import read_layers, reads_exactly
    from sglang.srt.configs.model_config import ModelConfig

    routed, work = {}, {}
    for shape, rows in EXPECTED["layers_that_a_framework_routes"].items():
        for index, row in enumerate(rows):
            name = f"{shape} {json.dumps(row['change'])}" if row["change"] else shape
            config = SHAPES[shape]["config"] | row["change"]
            path = str(model_folder(folder / f"{shape}-{index}", config))
            read = ModelConfig(path, dtype="bfloat16")
            built = [built_by_sglang(read.hf_config, fused) for fused in (False, True)]
            checks = ["".join(kind for kind, *_ in one) == row["sglang"] for one in built]
            if row["sglang_reader"] == "refuses":
                checks.append(
                    refused(["SGL-18"], partial(model_dims_from_sglang, read), NotImplementedError)
                )
            else:
                dims = model_dims_from_sglang(read)
                checks += [one == read_layers(dims) for one in built]
                if not row["change"]:
                    work[name] = reads_exactly(dims, EXPECTED["exact_work"][shape])
            routed[name] = all(checks)
    families = {"W2": verdict(routed), "E1": verdict(work)}
    return {"families": families, "version": importlib.metadata.version("sglang")}


LANES = {"model": model, "engines": engines, "off-path": off_path}


if __name__ == "__main__":
    if not Path(simllm.__file__).resolve().is_relative_to(CODE_ROOT):
        raise RuntimeError(f"{simllm.__file__} is not the code of {CODE_ROOT}")
    if importlib.metadata.version("sglang") != EXPECTED["pinned_frameworks"]["sglang"]:
        raise RuntimeError("void: another version of SGLang")
    install()
    write_answer(Path(sys.argv[3]), LANES[sys.argv[2]](Path(sys.argv[3])))
