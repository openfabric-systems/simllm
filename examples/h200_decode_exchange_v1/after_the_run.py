"""Why two parts of the rule missed, and how far the shared exchange may be off.

    python after_the_run.py

Nothing here was frozen, and no score depends on it. The program was written after the scored
run. `one_node.json` has what the source measured of an exchange on one node of each GPU.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from itertools import product
from pathlib import Path
from statistics import median
from typing import Any

STUDY = Path(__file__).resolve().parent
REPOSITORY = STUDY.parents[1]
for place in (str(STUDY), str(REPOSITORY)):
    if place not in sys.path:
        sys.path.insert(0, place)

import h200_rule

from simllm.calibration.external_decode_rows import default_h200_decode_rows_dir

Rows = dict[str, float]
decode = h200_rule.decode
ROWS: Rows = json.loads(
    (default_h200_decode_rows_dir() / "rows.json").read_text(encoding="utf-8")
)["rows_us"]
H100 = h200_rule.on_h100()
PREDICTED = h200_rule.on_h200(H100)
SAME_RELEASE = json.loads((STUDY / "h100_rows.json").read_text(encoding="utf-8"))["rows_us"]
ONE_NODE = json.loads((STUDY / "one_node.json").read_text(encoding="utf-8"))["one_node"]
PASSES = tuple(product(decode.GPUS, h200_rule.BATCHES, (False, True)))
#: one row that is plainly wrong: 333 us, and 108 with 1 or 8 tokens of context
ODD = decode.attention_key(4, 4)


def ms(rows: Rows, gpus: int, requests: int, two: bool) -> float:
    return h200_rule.decode_us(rows, gpus, requests, two) / 1e3


def percent(new: float, old: float) -> float:
    return 100 * (new / old - 1)


def name_of(gpus: int, requests: int, two: bool) -> str:
    return f"{gpus} GPUs, {requests} requests, {'two batches' if two else 'one batch'}"


def spread(values: Sequence[float]) -> dict[str, float]:
    return {"least": min(values), "median": median(values), "most": max(values)}


def part_of(key: str) -> str:
    part = key.split("/")[0]
    return "exchange" if part in decode.MESSAGE_BYTES else part


def saved_by_a_pass() -> dict[str, Any]:
    """The milliseconds that the H200 saves, as predicted and as measured."""

    saved = {
        name_of(*at): [ms(H100, *at) - ms(rows, *at) for rows in (PREDICTED, ROWS)]
        for at in PASSES
    }
    ratios = {name: one / other for name, (one, other) in saved.items()}
    least = min(ratios, key=ratios.get)
    return {
        "predicted over measured": spread([*ratios.values()]),
        "within 10 percent": sum(abs(one - 1) <= 0.1 for one in ratios.values()),
        "passes": len(ratios),
        "least": {"pass": least, "ms": saved[least]},
    }


def errors_by_part() -> dict[str, dict[str, float]]:
    """The error of a pass if only one kind of row keeps its prediction, the largest of each."""

    found: dict[str, dict[str, float]] = {}
    for at in PASSES:
        measured = ms(ROWS, *at)
        for part in ("exchange", "experts", "attention", "shared experts", "matrix"):
            mixed = {key: (PREDICTED if part_of(key) == part else ROWS)[key] for key in ROWS}
            found.setdefault(part, {})[name_of(*at)] = percent(ms(mixed, *at), measured)
        found.setdefault("all", {})[name_of(*at)] = percent(ms(PREDICTED, *at), measured)
    return {part: spread([*errors.values()]) for part, errors in found.items()}


def attention() -> dict[str, Any]:
    """What an attention saves by its requests, and what a token of context takes."""

    saved: dict[int, list[float]] = {}
    for requests, context in product(decode.POWERS, decode.CONTEXTS):
        key = decode.attention_key(requests, context)
        if key in SAME_RELEASE and key != ODD and context <= 128:
            saved.setdefault(requests, []).append(H100[key] - ROWS[key])
    token = {}
    for gpu, rows in (("h100", H100), ("h200", ROWS)):
        slopes = []
        for requests in (16, 32, 64, 128, 256):
            longest = decode.contexts(requests)[-1]
            more = [rows[decode.attention_key(requests, context)] for context in (256, longest)]
            slopes.append(1e3 * (more[1] - more[0]) / (longest - 256) / requests)
        token[gpu] = {
            "ns": median(slopes),
            # a token has 576 numbers of two bytes
            "percent_of_the_memory": 100 * 1152 / median(slopes) * 1e3
            / {"h100": h200_rule.H100_MEMORY, "h200": h200_rule.H200_MEMORY}[gpu],
        }
    busy = [key for key in SAME_RELEASE if part_of(key) == "attention"]
    busy = [key for key in busy if int(key.split("/")[1].split()[0]) >= 16]
    return {
        "us_saved_up_to_128_tokens_of_context": {
            f"{requests} requests": spread(values) for requests, values in saved.items()
        },
        "us_saved_with_16_requests_or_more": median(H100[key] - ROWS[key] for key in busy),
        "rows_with_16_requests_or_more": len(busy),
        "a_token_of_context": token,
        "odd_row": {
            f"{context} tokens of context": ROWS[decode.attention_key(4, context)]
            for context in (1, 4, 8)
        },
    }


def shared_exchange() -> dict[str, Any]:
    """The passes if every exchange were faster on H200 by as much as on one node."""

    ratios = {
        (what, tokens): gpus["h200"][tokens] / gpus["h100"][tokens]
        for what, gpus in ONE_NODE["us_with_8_of_256_experts_and_7168_numbers"].items()
        for tokens in gpus["h100"]
    }
    ratio = median(ratios.values())
    faster = {key: us * (ratio if part_of(key) == "exchange" else 1) for key, us in ROWS.items()}
    shorter = {name_of(*at): -percent(ms(faster, *at), ms(ROWS, *at)) for at in PASSES}
    best = {
        name: {
            f"{gpus} GPUs": round(h200_rule.best(rows, gpus, 100)[0]) for gpus in decode.GPUS
        }
        for name, rows in (("as stored", ROWS), ("faster", faster))
    }
    return {
        "h200_over_h100_on_one_node": {"cases": len(ratios), **spread([*ratios.values()])},
        "a_pass_is_shorter_by_percent": spread([*shorter.values()]),
        "tokens_per_second_and_gpu_within_100_ms": best,
    }


def saved_by_products() -> dict[str, dict[str, float]]:
    """The median up to 128 tokens, and what the rule has."""

    byte = h200_rule.byte_us(H100) * (1 - h200_rule.H100_MEMORY / h200_rule.H200_MEMORY)
    out = {}
    for one in h200_rule.PRODUCTS:
        keys = [decode.product_key(one, t) for t in decode.PRODUCT_TOKENS if t <= 128]
        out[f"{one[1]} from {one[2]}"] = {
            "measured": median(H100[key] - ROWS[key] for key in keys),
            "predicted": byte * h200_rule.product_bytes(one),
        }
    return out


def rounded(value: Any) -> Any:
    if isinstance(value, dict):
        return {name: rounded(entry) for name, entry in value.items()}
    if isinstance(value, list):
        return [rounded(entry) for entry in value]
    return round(value, 3) + 0.0 if isinstance(value, float) else value


def findings() -> dict[str, Any]:
    return rounded(
        {
            "saved_by_a_pass": saved_by_a_pass(),
            "error_of_a_pass_percent": errors_by_part(),
            "attention": attention(),
            "shared_exchange": shared_exchange(),
            "us_saved_by_products": saved_by_products(),
        }
    )


if __name__ == "__main__":
    print(json.dumps(findings(), indent=1))
