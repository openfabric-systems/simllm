"""What the stand-ins lacked, and what supports the rule where it has no row.

    python after_the_run.py

Nothing here was frozen, and no score depends on it. The program was written after the scored
run. `comments.json` has what the comments of the published run's instructions say about the
speed of a decode.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable, Sequence
from itertools import product
from operator import mul
from pathlib import Path
from statistics import fmean
from typing import Any

STUDY = Path(__file__).resolve().parent
REPOSITORY = STUDY.parents[1]
for place in (str(STUDY), str(REPOSITORY)):
    if place not in sys.path:
        sys.path.insert(0, place)

import decode_rule

from simllm.calibration.external_decode_rows import default_h100_decode_rows_dir

Rows = dict[str, float]
ROWS: Rows = json.loads(
    (default_h100_decode_rows_dir() / "rows.json").read_text(encoding="utf-8")
)["rows_us"]
PUBLIC = decode_rule.known()
STAND_INS = decode_rule.filled(PUBLIC)
COMMENTS = json.loads((STUDY / "comments.json").read_text(encoding="utf-8"))
#: the passes of P1 and P2 at three sizes, and the ones of P3 with the longest context
PASSES = [
    *product((16, 32), (16, 64, 256), (False, True), (2048,)),
    *product((64,), (64,), (False, True), (8192,)),
]


def ms(rows: Rows, gpus: int, requests: int, two: bool, context: int = 2048, **how: Any) -> float:
    return decode_rule.decode_us(rows, gpus, requests, two, context=context, **how) / 1e3


def percent(new: float, old: float) -> float:
    return 100 * (new / old - 1)


def spread(errors: Sequence[float]) -> dict[str, float]:
    return {
        "least": min(errors),
        "most": max(errors),
        "root_mean_square": math.sqrt(fmean(one * one for one in errors)),
    }


def part_of(key: str) -> str:
    part = key.split("/")[0]
    return "exchange" if part in decode_rule.MESSAGE_BYTES else part


def errors_by_part() -> dict[str, dict[str, float]]:
    """The error of a pass if only one kind of row keeps its stand-ins."""

    out = {}
    kinds = ("exchange", "experts", "attention")
    for gpus, requests, two, context in PASSES:
        real = ms(ROWS, gpus, requests, two, context)
        form = "two batches" if two else "one batch"
        out[f"{gpus} GPUs, {requests} requests, {context} context, {form}"] = {
            **{
                kind: percent(
                    ms(
                        {key: (STAND_INS if part_of(key) == kind else ROWS)[key] for key in ROWS},
                        gpus, requests, two, context,
                    ),
                    real,
                )
                for kind in kinds
            },
            "all": percent(ms(STAND_INS, gpus, requests, two, context), real),
        }
    return out


def fitted(columns: list[list[float]], times: list[float]) -> tuple[list[float], list[float]]:
    """Factors with the least squares of the relative error, and these errors in percent."""

    lines = [[one / us for one in line] for line, us in zip(columns, times, strict=True)]
    size = len(lines[0])
    table = [
        [math.fsum(line[i] * line[j] for line in lines) for j in range(size)]
        + [math.fsum(line[i] for line in lines)]
        for i in range(size)
    ]
    for i in range(size):
        table[i] = [one / table[i][i] for one in table[i]]
        for j in range(size):
            if j != i:
                table[j] = [
                    a - table[j][i] * b for a, b in zip(table[j], table[i], strict=True)
                ]
    factors = [line[-1] for line in table]
    return factors, [100 * (math.fsum(map(mul, line, factors)) - 1) for line in lines]


def expert_points() -> list[tuple[int, float, float]]:
    """Experts of a GPU, blocks of the busiest one and the time, for every row."""

    return [
        (decode_rule.EXPERTS // gpus, blocks, ROWS[decode_rule.expert_key(gpus, load, tokens)])
        for table in (decode_rule.EXPERT_ROWS, decode_rule.OTHER_EXPERT_ROWS)
        for gpus, entries in table.items() for blocks, load, tokens in entries
    ]


def experts() -> dict[str, Any]:
    """Two mechanisms with three numbers each: an expert and its blocks add up, or not."""

    points = expert_points()
    times = [us for *_, us in points]
    (fixed, expert, block), errors = fitted([[1.0, e, b] for e, b, _ in points], times)
    longest: list[tuple[float, list[float]]] = []
    least = math.inf
    for an_expert, quarters in product(range(8, 23), range(16, 57)):
        longer = [max(an_expert * e, quarters / 4 * b) for e, b, _ in points]
        # the fixed time with the least squares of the relative error
        rest = math.fsum(
            (us - one) / us**2 for one, us in zip(longer, times, strict=True)
        ) / math.fsum(1 / us**2 for us in times)
        found = [percent(rest + one, us) for one, us in zip(longer, times, strict=True)]
        longest.append((spread(found)["root_mean_square"], found))
        for other in range(61):
            least = min(
                least,
                max(abs(percent(other + one, us)) for one, us in zip(longer, times, strict=True)),
            )
    return {
        "rows": len(points),
        "us": {"fixed": fixed, "each expert": expert, "each block": block},
        "they add up": spread(errors),
        "the longer of both": spread(min(longest)[1]),
        "the longer of both misses at least by": least,
    }


def contexts(requests: int) -> dict[int, float]:
    return {
        context: ROWS[decode_rule.attention_key(requests, context)]
        for context in decode_rule.contexts(requests)
    }


def attention() -> dict[str, Any]:
    """The time from 256 tokens of context on, and the step before it."""

    points = [
        (requests, context, us)
        for requests in decode_rule.POWERS
        for context, us in contexts(requests).items() if context >= 256
    ]
    (fixed, request, token), errors = fitted(
        [[1.0, n, n * context] for n, context, _ in points], [us for *_, us in points]
    )
    steps = {n: contexts(n)[256] - contexts(n)[128] for n in decode_rule.POWERS}
    return {
        "rows": len(points),
        "us": {"fixed": fixed, "each request": request},
        "ns_for_a_token_of_context": 1e3 * token,
        # a token has 576 numbers of two bytes
        "share_of_the_memory_percent": 100 * 1152 / token / decode_rule.MEMORY_BYTES_PER_US,
        "errors_percent": spread(errors),
        "us_more_at_256_than_at_128": {"least": min(steps.values()), "most": max(steps.values())},
    }


def start_of_an_exchange() -> dict[str, dict[str, float]]:
    """The time before the first token counts, from a line through 2 to 32 tokens."""

    steps = [t for t in decode_rule.EXCHANGE_TOKENS if t <= 32]
    return {
        what: {
            f"{nodes} nodes": fitted(
                [[1.0, t] for t in steps],
                [ROWS[decode_rule.exchange_key(what, nodes, t)] for t in steps],
            )[0][0]
            for nodes in decode_rule.NODES
        }
        for what in decode_rule.MESSAGE_BYTES
    }


def products() -> dict[str, float]:
    """The most that a product takes over the line between its powers of two, in percent."""

    return {
        f"{tokens} tokens": max(
            percent(ROWS[key], STAND_INS[key])
            for product in (decode_rule.ATTENTION_IN, decode_rule.DENSE_IN, decode_rule.DENSE_OUT)
            for key in (decode_rule.product_key(product, tokens),)
        )
        for tokens in (80, 96, 160, 192)
    }


def line(points: dict[float, float], x: float) -> float:
    (low, a), (high, b) = points.items()
    return a + (x - low) * (b - a) / (high - low)


def left_out(keys: Callable[[float], str], steps: Sequence[float], axis: Callable) -> float:
    """The last of three rows from the other two, in percent."""

    *known, last = steps
    return percent(line({axis(s): ROWS[keys(s)] for s in known}, axis(last)), ROWS[keys(last)])


def beyond_the_rows() -> dict[str, Any]:
    """For nine nodes and longer contexts the rule goes on with a line. The last rows test it."""

    nodes = [
        left_out(
            lambda n, what=what, tokens=tokens: decode_rule.exchange_key(what, n, tokens),
            (2, 4, 8),
            lambda n: 1 - 1 / n,
        )
        for what in decode_rule.MESSAGE_BYTES
        for tokens in decode_rule.EXCHANGE_TOKENS if tokens >= 16
    ]
    context = [
        left_out(
            lambda c, n=n: decode_rule.attention_key(n, c), list(contexts(n))[-3:], lambda c: c
        )
        for n in decode_rule.POWERS
    ]
    return {"eight nodes from two and four": spread(nodes), "twice the context": spread(context)}


def compared_with_comments() -> dict[str, Any]:
    runs = COMMENTS["overlap_on_two_nodes"]["output_tokens_per_second"]
    log = COMMENTS["log_of_four_nodes"]["requests_and_tokens_per_second"]
    requests = round(fmean(n for n, _ in log) / 2) * 2
    nine = COMMENTS["nine_nodes"]
    seconds = nine["requests"] * nine["tokens_out"] / nine["output_tokens_per_second"]
    on_a_gpu = round(nine["requests"] / 72 / 2) * 2
    return {
        "gain on two nodes, 128 requests, percent": {
            "H20, engine": [percent(run["two batches"], run["one batch"]) for run in runs],
            "H100, rule": percent(ms(ROWS, 16, 128, False), ms(ROWS, 16, 128, True)),
        },
        "a token on nine nodes, ms": {
            "DGX, benchmark": 1e3 * seconds / (nine["tokens_out"] - 1),
            "H100, rule, one batch": ms(ROWS, 72, on_a_gpu, False),
            "H100, rule, two batches": ms(ROWS, 72, on_a_gpu, True),
            "requests": on_a_gpu,
        },
        "a token on four nodes, ms": {
            "H800, log": fmean(1e3 * n / speed for n, speed in log),
            "H100, rule, one batch": ms(ROWS, 32, requests, False),
            "H100, rule, two batches": ms(ROWS, 32, requests, True),
            "requests": requests,
        },
        "256 requests in one batch, from 4 to 8 nodes, percent": percent(
            ms(ROWS, 32, 256, False), ms(ROWS, 64, 256, False)
        ),
    }


def rounded(value: Any) -> Any:
    if isinstance(value, dict):
        return {name: rounded(one) for name, one in value.items()}
    if isinstance(value, list):
        return [rounded(one) for one in value]
    return value if isinstance(value, int) else round(value, 2)


def findings() -> dict[str, Any]:
    return rounded(
        {
            "error_of_a_pass_percent": errors_by_part(),
            "experts": experts(),
            "attention": attention(),
            "start_of_an_exchange_us": start_of_an_exchange(),
            "products_percent": products(),
            "beyond_the_rows_percent": beyond_the_rows(),
            "comments": compared_with_comments(),
        }
    )


if __name__ == "__main__":
    print(json.dumps(findings(), indent=2))
