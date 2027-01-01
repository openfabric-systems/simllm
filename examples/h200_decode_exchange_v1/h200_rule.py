"""What the H200 changes in a decode, and what that says before its rows are read.

    python h200_rule.py          # the predictions of expectations.json

A pass is the one of ../decode_exchange_overlap_v1/decode_rule.py, which is frozen, and it is
made of single operations. This file says how long each of them takes on H200, from the same
operation on H100 and the weights that it reads. expectations.md explains it. Times are in
microseconds. Nothing of the code that will be tested is used here.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from statistics import median

STUDY = Path(__file__).resolve().parent
sys.path[:0] = [str(STUDY.parent / "decode_exchange_overlap_v1")]

import decode_rule as decode

#: the H100 rows that the planner has
PLANNER = (
    STUDY.parents[1] / "offline" / "calibration" / "external-databases"
    / "cda7740c21e5e687c7737b1b97b7ea231ea23e9f383b7fa445b34dcc34ecb0e7" / "rows.json"
)
Rows = Mapping[str, float]

#: bytes in a microsecond, and bytes. Of what the source says about the two systems nothing
#: else differs that a decode would notice
H100_MEMORY, H200_MEMORY = decode.MEMORY_BYTES_PER_US, 4.8e6
H200_CAPACITY = 141 * 2**30
#: weights of the attention without its first product: the queries of all heads, the products
#: before and after the cached numbers, which the engine keeps in BF16, and the output
ATTENTION_BYTES = 1536 * 128 * 192 + 2 * (2 * 128 * 128 * 512) + 128 * 128 * decode.WIDE
PRODUCTS = (decode.ATTENTION_IN, decode.DENSE_IN, decode.DENSE_OUT, decode.VOCABULARY)
BUSY = 512  # tokens with which a product computes all the time
BATCHES, BEYOND = (16, 32, 64, 128, 256), (384, 512)
CONTEXTS = (512, 1024, 2048, 4096, 8192)


# The same operations on H100


def h100_keys() -> dict[str, list[str]]:
    """Rows of H100 from the releases that the H200 tables have. The planner has others."""

    longest = {16: 2048, 32: 1024, 64: 512, 128: 256, 256: 128}
    return {
        "attention": [
            decode.attention_key(r, n)
            for r in decode.POWERS for n in decode.contexts(r)
            if 4 <= n <= longest.get(r, decode.CONTEXTS[-1])
        ],
        "matrix": [
            decode.product_key(product, t)
            for product in PRODUCTS for t in (*decode.PRODUCT_TOKENS, BUSY)
        ],
    }


def keys() -> dict[str, list[str]]:
    """Every row of H200: those of decode_rule.py, and the products with 512 tokens."""

    out = decode.keys()
    out["matrix"] += [decode.product_key(product, BUSY) for product in PRODUCTS]
    return out


def on_h100() -> dict[str, float]:
    """Every row on H100, from the releases that the H200 tables have.

    The attention of that release lacks long contexts. There the row of the planner's release
    stands in, moved by the median difference between the two for so many requests.
    """

    out = json.loads(PLANNER.read_text(encoding="utf-8"))["rows_us"]
    same = json.loads((STUDY / "h100_rows.json").read_text(encoding="utf-8"))["rows_us"]
    for r in decode.POWERS:
        names = [decode.attention_key(r, n) for n in decode.contexts(r)]
        apart = median(same[key] - out[key] for key in names if key in same)
        out.update({key: out[key] + apart for key in names if key not in same})
    return {**out, **same}


# What the H200 changes


def product_bytes(product: tuple[str, int, int]) -> int:
    kind, n, k = product
    return n * k * (2 if kind == "bfloat16" else 1)


def byte_us(h100: Rows) -> float:
    """How long an H100 takes to read a byte of weights, from the two largest products."""

    large, small = decode.VOCABULARY, decode.DENSE_IN
    took = h100[decode.product_key(large, 1)] - h100[decode.product_key(small, 1)]
    return took / (product_bytes(large) - product_bytes(small))


def weights_of(key: str) -> int:
    """The bytes of weights that an operation reads."""

    part, *rest = key.split("/")
    if part == "experts":
        return decode.EXPERTS // int(rest[0].split()[0]) * decode.EXPERT_BYTES
    if part == "matrix":
        n, k = map(int, rest[2].split(" from "))
        return product_bytes((rest[0], n, k))
    return {"shared experts": decode.EXPERT_BYTES, "attention": ATTENTION_BYTES}.get(part, 0)


def on_h200(h100: Rows) -> dict[str, float]:
    """Every row on H200. The weights arrive sooner, and everything else stays as it is.

    A product keeps at least its share of the time with 512 tokens, because a GPU that
    computes all the time does not wait for its weights.
    """

    saved = byte_us(h100) * (1 - H100_MEMORY / H200_MEMORY)
    out = {}
    for part, names in keys().items():
        for key in names:
            out[key] = h100[key] - saved * weights_of(key)
            if part == "matrix":
                _, kind, tokens, widths = key.split("/")
                busy = h100[f"matrix/{kind}/{BUSY} tokens/{widths}"]
                least = int(tokens.split()[0]) / BUSY * busy
                out[key] = min(h100[key], max(out[key], least))
    return out


# The passes


def product(rows: Rows, one: tuple[str, int, int], tokens: float, wide: int) -> float:
    """As in decode_rule.py, but from 256 tokens the line goes on to the row with 512."""

    steps = (*decode.PRODUCT_TOKENS, BUSY)
    return decode.line({t: rows[decode.product_key(one, t)] for t in steps}, tokens) * wide / one[1]


def decode_us(rows: Rows, gpus: int, requests: int, two: bool, *, context=2048, **how) -> float:
    """A pass as in decode_rule.py, and with two batches up to 512 requests.

    No layer with experts sees more than 256 of them together. Only the products of the three
    other layers and the one with the vocabulary do.
    """

    def with_all_requests(of) -> float:
        hidden = 18432
        dense = (
            of(rows, decode.ATTENTION_IN, requests, 2112)
            + of(rows, decode.DENSE_IN, requests, 2 * hidden)
            + of(rows, decode.DENSE_OUT, requests, decode.WIDE) * hidden / decode.DENSE_OUT[2]
        )
        return decode.DENSE_LAYERS * dense + of(rows, decode.VOCABULARY, requests, 129280)

    us = decode.decode_us(rows, gpus, requests, two, context=context, **how)
    if requests > 256:
        us += with_all_requests(product) - with_all_requests(decode.product)
    return us


def floor_us(gpus: int, requests: int, two: bool, *, nvlink: bool = True) -> float:
    """What the messages and the weights need at full speed, as in decode_rule.py."""

    layers = decode.LAYERS - decode.DENSE_LAYERS
    share = decode.leaving(gpus, nvlink)
    flown = layers * math.fsum(decode.sent(what, requests, share) for what in decode.MESSAGE_BYTES)
    network = flown / decode.NETWORK_BYTES_PER_US
    weights = layers * (decode.experts_on(gpus) + 1) * decode.EXPERT_BYTES / H200_MEMORY
    return max(network, 2 * weights) if two else network + weights


def most_requests(gpus: int, context: int = 2100, capacity: int = H200_CAPACITY) -> int:
    """How many requests of a GPU fit beside its weights, as in decode_rule.py."""

    wide, sparse = decode.WIDE, decode.LAYERS - decode.DENSE_LAYERS
    attention = wide * (1536 + 576 + 128 * 128) + 1536 * 128 * 192 + 512 * 128 * 256
    weights = (
        decode.LAYERS * attention
        + decode.DENSE_LAYERS * 3 * wide * 18432
        + sparse * (1 + decode.experts_on(gpus)) * decode.EXPERT_BYTES
        + sparse * 2 * decode.EXPERTS * wide
        + 2 * 2 * 129280 * wide
    )
    return int((0.835 * capacity - weights) // (context * decode.LAYERS * 2 * 576)) // 2 * 2


def best(rows: Rows, gpus: int, limit_ms: float) -> tuple[float, int, str]:
    """Tokens per second and GPU, requests and form of the best pass within the limit."""

    return max(
        (requests / us * 1e6, requests, form)
        for form, two in decode.FORMS.items()
        for requests in range(16, 513 if two else 257, 16) if requests <= most_requests(gpus)
        if (us := decode_us(rows, gpus, requests, two)) <= limit_ms * 1e3
    )


def table(value, steps=BATCHES) -> dict:
    """A value for every width, form and step."""

    return {
        f"{gpus} GPUs": {
            form: {str(step): value(gpus, step, two) for step in steps}
            for form, two in decode.FORMS.items()
        }
        for gpus in decode.GPUS
    }


def answers(rows: Rows, h100: Rows) -> dict:
    """What the rule gives with the rows of both GPUs."""

    def ms(one: Rows, gpus: int, requests: int, two: bool, **how) -> float:
        return decode_us(one, gpus, requests, two, **how) / 1e3

    def gain(one: Rows) -> dict:
        return {
            f"{gpus} GPUs": {
                str(b): round(100 * (ms(one, gpus, b, False) / ms(one, gpus, b, True) - 1), 1)
                for b in BATCHES
            }
            for gpus in decode.GPUS
        }

    return {
        "pass_ms": table(lambda *at: round(ms(rows, *at), 2)),
        "pass_ms_of_two_batches_beyond_256": {
            f"{gpus} GPUs": {str(b): round(ms(rows, gpus, b, True), 2) for b in BEYOND}
            for gpus in decode.GPUS
        },
        "pass_ms_of_64_requests_by_context": table(
            lambda gpus, context, two: round(ms(rows, gpus, 64, two, context=context), 2),
            CONTEXTS,
        ),
        "h100_ms": table(lambda *at: round(ms(h100, *at), 2)),
        "saved_percent": table(lambda *at: round(100 * (1 - ms(rows, *at) / ms(h100, *at)), 1)),
        "gain_of_the_overlap_percent": {"h200": gain(rows), "h100": gain(h100)},
        "floor_ms": table(lambda *at: round(floor_us(*at) / 1e3, 1)),
        "most_requests": {f"{gpus} GPUs": most_requests(gpus) for gpus in decode.GPUS},
        "best": {
            f"{gpus} GPUs": {
                f"{limit} ms": dict(
                    zip(
                        ("tokens_per_second_and_gpu", "requests", "form"),
                        (round(found[0]), *found[1:]),
                    )
                )
                for limit in (50, 100) if (found := best(rows, gpus, limit))
            }
            for gpus in decode.GPUS
        },
    }


def predictions() -> dict:
    h100 = on_h100()
    rows, took = on_h200(h100), byte_us(h100)
    saved = took * (1 - H100_MEMORY / H200_MEMORY)
    return {
        "memory": {
            "share_of_its_speed": round(1 / (took * H100_MEMORY), 3),
            "us_saved_by_an_expert": round(saved * decode.EXPERT_BYTES, 2),
            "us_saved_by_an_attention": round(saved * ATTENTION_BYTES, 2),
            "us_saved_by_the_vocabulary": round(saved * product_bytes(decode.VOCABULARY), 1),
        },
        "rows_us": {
            part: {key: round(rows[key], 1) for key in names}
            for part, names in keys().items()
        },
        **answers(rows, h100),
    }


def main() -> None:
    print(json.dumps(predictions(), indent=1))


if __name__ == "__main__":
    main()
