"""The frozen shapes, as rows of the formulas and as geometries of this repository."""

from __future__ import annotations

import os
from fractions import Fraction
from typing import Any

from closed_forms import Gpu, Shape
from study_io import EXPECTED

from simllm.compute import ModelDims, with_routed_layers
from simllm.core import RequestPhase, ScheduledRequest, StepRecord

SHAPES = EXPECTED["shapes"]
EFFICIENCY = EXPECTED["live"]["efficiency"]
GPUS = {
    "h100": Gpu(989_500 * 10**9, 3_350 * 10**9, Fraction(str(EFFICIENCY))),
    "b200": Gpu(2_250 * 10**12, 8_000 * 10**9, Fraction(str(EFFICIENCY))),
}
#: the lanes that start many simulators run beside a dozen other programs
WORKERS = max(2, (os.cpu_count() or 2) // 3)


def shape_of(name: str, *, tp: int = 1, ranks: int = 1, **changed: Any) -> Shape:
    """One rank of a frozen shape, whose experts are spread whole over ``ranks``."""

    row = SHAPES[name]
    config = row["config"]
    return Shape(
        **{
            "schedule": row["schedule"],
            "hidden": config["hidden_size"],
            "heads": config["num_attention_heads"] // tp,
            "kv_heads": config["num_key_value_heads"] // tp,
            "head": row["head"],
            "vocab": config["vocab_size"],
            "dense": config["intermediate_size"] // tp,
            "expert": row["expert"],
            "top_k": row["top_k"],
            "resident": row["experts"] // ranks,
            "shared": row["shared"] // tp,
            **changed,
        }
    )


def dims_of(name: str, shape: Shape) -> ModelDims:
    """The same rank as the renderers and the providers take it."""

    routed = [layer for layer, kind in enumerate(shape.schedule) if kind == "r"]
    experts = {
        "num_experts": SHAPES[name]["experts"],
        "top_k": shape.top_k,
        "moe_intermediate_size": shape.expert,
        "local_num_experts": shape.resident,
    }
    plain = ModelDims(
        num_layers=shape.layers,
        hidden_size=shape.hidden,
        intermediate_size=shape.dense,
        num_heads=shape.heads,
        num_kv_heads=shape.kv_heads,
        head_size=shape.head,
        vocab_size=shape.vocab,
        dtype_bytes=shape.element_bytes,
        **(experts if routed else {}),
    )
    if not routed:
        return plain
    return with_routed_layers(plain, routed, shared_expert_intermediate_size=shape.shared)


def step(tokens: int, context: int = 0) -> StepRecord:
    """One request: its whole prompt, or its next token if ``context`` is longer."""

    phase = RequestPhase.DECODE if context > tokens else RequestPhase.PREFILL
    request = ScheduledRequest("r", phase, tokens, context_length=context or tokens)
    return StepRecord(0, 0, [request], num_sampled=1, sampled_request_ids=["r"])
