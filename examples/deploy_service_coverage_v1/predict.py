"""Predict the passes that were not read yet from the rows that were.

    python predict.py                 # every prediction of expectations.json, as JSON

A pass is a sum of parts that were measured apart: the attention, the experts, the matrix
products of every token, and the one of the last token. The tables of the external H200
database have them at widths, batches and lengths in steps of two. Before the freeze only
every second step was read: the "known" rows below. This program interpolates each part to
the rows between them and adds the parts up. ``known`` refuses any other row, so that the
program cannot read by accident what the scored run has to find out. It uses the landed
database and nothing of the code that the study tests.
"""

from __future__ import annotations

import json
import math
import sys
from functools import cache
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simllm.calibration.external_db import (
    ExternalDatabaseGapError,
    ExternalOperationDatabase,
)

PS_PER_MS = 1_000_000_000
TOLERANCE = 0.15
# Above this the matrix tables have no row.
MOST_TOKENS = 32768


class NotRead(PermissionError):
    """The row belongs to the scored run."""


@cache
def database() -> ExternalOperationDatabase:
    return ExternalOperationDatabase.load()


def row(table: str, *key) -> float | None:
    try:
        return database().served_latency(table, key)
    except ExternalDatabaseGapError:
        return None


def products(tokens: int, n: int, k: int, kind: str = "fp8_block") -> float:
    """A matrix product for ``tokens`` tokens, from k to n features."""

    return database().query_gemm(m=tokens, n=n, k=k, quant_mode=kind).latency_ms


def moved(number_of_bytes: int) -> float:
    """Norms, gates and embeddings: the database prices them by their bytes."""

    return database().query_memory_operation(number_of_bytes)


# DeepSeek-V3: 61 layers, of which 58 have experts. Every GPU has its own requests.
WIDE, DENSE, ROUTED, VOCABULARY = 7168, 18432, 2048, 129280


def decode_attention(batch: int, length: int) -> float | None:
    found = row("generation_mla_module", "bfloat16", "fp8_block", 128, batch, length)
    return None if found is None else 61 * found


def prefill_attention(batch: int, length: int) -> float | None:
    found = row("context_mla_module", "bfloat16", "bfloat16", "fp8_block", 128, length, batch)
    return None if found is None else 61 * found


def experts(load: str):
    def of(width: int, group_tokens: int) -> float | None:
        found = row(
            "wideep_moe", "wideep_compute_cutlass", "fp8_block", load, 8, 256, WIDE, ROUTED,
            256, 1, width, group_tokens,
        )
        return None if found is None else 58 * found

    return of


def deepseek_tokens(tokens: int) -> float:
    return math.fsum(
        [
            moved(tokens * WIDE * 2),
            2 * 61 * moved(tokens * 4 * WIDE * 2),
            3 * products(tokens, 2 * DENSE, WIDE),
            3 * moved(tokens * 3 * DENSE * 2),
            3 * products(tokens, WIDE, DENSE),
            58 * products(tokens, 256, WIDE, "bfloat16"),
            58 * products(tokens, 2 * ROUTED, WIDE),
            58 * moved(tokens * 3 * ROUTED * 2),
            58 * products(tokens, WIDE, ROUTED),
        ]
    )


def deepseek_last(batch: int) -> float:
    return products(batch, VOCABULARY, WIDE, "bfloat16")


# Qwen3-32B-FP8: 64 layers. The GPUs share every prompt (tensor parallel).


def qwen_attention(width: int, batch: int, length: int) -> float | None:
    heads, shared = 64 // width, 8 // width
    if row("context_attention", "fp8", "fp8", shared, 128, 0, heads, length, batch) is None:
        return None
    found = database().query_context_attention(
        b=batch, s=length, prefix=0, n=heads, n_kv=shared, kv_quant_mode="fp8",
        fmha_quant_mode="fp8", window_size=0, head_size=128,
    )
    query, key = heads * 128, shared * 128
    norms = 4 * moved(2 * query) + 4 * moved(2 * key)
    turns = 2 * moved(2 * (query + key))
    written = 2 * moved(key)  # one byte each
    return 64 * (found.latency_ms + 1.1 * (norms + turns + written))


def qwen_tokens(width: int, tokens: int) -> float:
    wide, dense, heads = 5120, 25600 // width, 8192 // width
    reduce = database().query_custom_allreduce(
        quant_mode="half", tp_size=width, size=tokens * wide
    ).latency_ms
    return math.fsum(
        [
            moved(tokens * wide * 2),
            2 * 64 * moved(tokens * 4 * wide * 2),
            64 * products(tokens, heads + 2 * 128 * (8 // width), wide),
            64 * products(tokens, wide, heads),
            64 * products(tokens, 2 * dense, wide),
            64 * moved(tokens * 3 * dense * 2),
            64 * products(tokens, wide, dense),
            129 * reduce,
        ]
    )


def qwen_last(width: int, batch: int) -> float:
    return products(batch, 151936 // width, 5120, "bfloat16")


# The known steps of every part, axis by axis.
DECODES = {"batch": (1, 2, 8, 32, 128, 512), "length": (257, 1025, 4097, 16385, 65537)}
PROMPTS = {"batch": (1, 4, 16), "length": (128, 512, 2048, 8192)}
TOKENS = (1, 2, 8, 32, 128, 512, 2048, 8192, 32768)
GROUPS = {"width": (2, 8, 32, 128), "group_tokens": (4, 16, 64, 256, 1024, 4096, 16384)}
# Read before the freeze too, but off the steps above: one token on each GPU of a group.
READ_TOO = {"experts": {(2, 2), (8, 8), (32, 32), (128, 128)}}


def deepseek(phase: str, load: str) -> dict:
    attention = (
        (decode_attention, DECODES) if phase == "decode" else (prefill_attention, PROMPTS)
    )
    return {
        "attention": attention,
        "experts": (experts(load), GROUPS),
        "tokens": (deepseek_tokens, {"tokens": TOKENS}),
        "last token": (deepseek_last, {"batch": TOKENS}),
    }


DEEPSEEK_WIDTHS = (2, 4, 8, 16, 32, 64, 128)
LENGTHS = (128, 256, 512, 1024, 2048, 4096, 8192)
COVERAGES = {
    "deepseek-decode": {
        "phase": "decode",
        "widths": DEEPSEEK_WIDTHS,
        "batches": (1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
        "lengths": (257, 513, 1025, 2049, 4097, 8193, 16385, 32769, 65537),
        "parts": deepseek("decode", "power_law_1.01_eplb"),
    },
    "deepseek-decode-skewed": {
        "phase": "decode",
        "widths": DEEPSEEK_WIDTHS,
        "batches": (1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
        "lengths": (257, 513, 1025, 2049, 4097, 8193, 16385, 32769, 65537),
        "parts": deepseek("decode", "power_law_1.2"),
    },
    "deepseek-prefill": {
        "phase": "prefill",
        "widths": DEEPSEEK_WIDTHS,
        "batches": (1, 2, 4, 8, 16),
        "lengths": LENGTHS,
        "parts": deepseek("prefill", "power_law_1.01_eplb"),
    },
    "qwen-prefill": {
        "phase": "prefill",
        "widths": (2, 4, 8),
        "batches": (1, 2, 4, 8, 16),
        "lengths": LENGTHS,
        "parts": {
            "attention": (qwen_attention, {"width": (2, 8), **PROMPTS}),
            "tokens": (qwen_tokens, {"width": (2, 8), "tokens": TOKENS}),
            "last token": (qwen_last, {"width": (2, 8), "batch": TOKENS}),
        },
    },
}


def coordinates(name: str, cell: tuple[int, int, int]) -> dict[str, int]:
    """What the parts see of a pass: one token per request, or whole prompts."""

    width, batch, length = cell
    tokens = batch if COVERAGES[name]["phase"] == "decode" else batch * length
    return {
        "width": width, "batch": batch, "length": length,
        "tokens": tokens, "group_tokens": tokens * width,
    }


def place(name: str, part: str, cell: tuple[int, int, int]) -> tuple[int, ...]:
    at = coordinates(name, cell)
    return tuple(at[axis] for axis in COVERAGES[name]["parts"][part][1])


@cache
def measured(name: str, part: str, at: tuple[int, ...]) -> int | None:
    """One row in ps. Only the scored run may ask for any row."""

    of, grid = COVERAGES[name]["parts"][part]
    if "tokens" in grid and at[-1] > MOST_TOKENS:
        return None
    found = of(*at)
    return None if found is None else round(found * PS_PER_MS)


def is_known(name: str, part: str, at: tuple[int, ...]) -> bool:
    grid = COVERAGES[name]["parts"][part][1]
    return all(step in grid[axis] for axis, step in zip(grid, at, strict=True))


def known(name: str, part: str, at: tuple[int, ...]) -> int | None:
    if not is_known(name, part, at):
        raise NotRead(f"{name}, {part} at {at} is for the scored run")
    return measured(name, part, at)


def around(at: int, steps: tuple[int, ...]) -> tuple[int, ...] | None:
    """The step itself, or the steps below and above."""

    if at in steps:
        return (at,)
    below = [step for step in steps if step < at]
    above = [step for step in steps if step > at]
    return (max(below), min(above)) if below and above else None


def power_law(at: tuple[int, ...], sides: list[tuple[int, ...]], service) -> int | None:
    """A straight line between the logarithms along each axis."""

    total = 0.0
    for corner in product(*sides):
        weight = 1.0
        for value, side, step in zip(at, sides, corner, strict=True):
            if len(side) == 2:
                part = math.log(value / side[0]) / math.log(side[1] / side[0])
                weight *= part if step == side[1] else 1.0 - part
        found = service(corner)
        if found is None:
            return None
        total += weight * math.log(found)
    return round(math.exp(total))


def bend(name: str, part: str, axis: int, corner: tuple[int, ...]) -> float | None:
    """How much the logarithm of a part bends at a known row, over steps of four."""

    steps = tuple(COVERAGES[name]["parts"][part][1].values())[axis]
    where = steps.index(corner[axis])
    if where in (0, len(steps) - 1) or (steps[where - 1], steps[where]) == (1, 2):
        return None
    values = [
        known(name, part, (*corner[:axis], step, *corner[axis + 1 :]))
        for step in steps[where - 1 : where + 2]
    ]
    if None in values:
        return None
    return math.log(values[0]) - 2 * math.log(values[1]) + math.log(values[2])


def expected(name: str, part: str, at: tuple[int, ...], *, finished: bool) -> float:
    """How much too high the logarithm of the interpolated part should be.

    Over a step h a straight line is c h^2 u (1 - u) / 2 above a curve with the second
    derivative c, at the fraction u of the step. Over steps of four the second difference
    is c h^2. With the other half of the rows the steps are half as long.
    """

    grid = COVERAGES[name]["parts"][part][1]
    sides = [around(a, steps) for a, steps in zip(at, grid.values(), strict=True)]
    total = 0.0
    for axis, side in enumerate(sides):
        if len(side) == 1:
            continue
        found = [
            b for corner in product(*sides) if (b := bend(name, part, axis, corner)) is not None
        ]
        if not found:
            continue
        u = math.log(at[axis] / side[0]) / math.log(side[1] / side[0])
        scale = 1.0
        if finished:
            u, scale = (2 * u) % 1.0, 0.25
        total += scale * u * (1 - u) / 2 * sum(found) / len(found)
    return total


def predicted(name: str, cell: tuple[int, int, int]) -> tuple[int, float] | None:
    """A pass from the known rows, and by which share it should be too long."""

    total, excess = 0, 0.0
    for part, (_, grid) in COVERAGES[name]["parts"].items():
        at = place(name, part, cell)
        sides = [around(a, steps) for a, steps in zip(at, grid.values(), strict=True)]
        if None in sides:
            return None
        value = power_law(at, sides, lambda corner, p=part: known(name, p, corner))
        if value is None:
            return None
        total += value
        excess += value - value / math.exp(expected(name, part, at, finished=False))
    return total, excess / (total - excess)


def standing(name: str, cell: tuple[int, int, int]) -> str:
    """Whether all rows of a pass are known, were read too, or are for the scored run."""

    where = [(part, place(name, part, cell)) for part in COVERAGES[name]["parts"]]
    if all(is_known(name, part, at) for part, at in where):
        return "known"
    if all(is_known(name, part, at) or at in READ_TOO.get(part, ()) for part, at in where):
        return "read too"
    return "blind"


def cells(name: str) -> list[tuple[int, int, int]]:
    """The passes that the tables can have. Which of them they have is for the scored run."""

    coverage = COVERAGES[name]
    found = []
    for cell in product(coverage["widths"], coverage["batches"], coverage["lengths"]):
        at = coordinates(name, cell)
        if at["tokens"] <= MOST_TOKENS and (
            "experts" not in coverage["parts"] or at["group_tokens"] <= 16384
        ):
            found.append(cell)
    return found


def predictions(name: str) -> dict[str, list]:
    """[width, batch, length, ps], and for a blind pass the share that is too much."""

    found: dict[str, list] = {"known": [], "read too": [], "blind": [], "not predicted": []}
    for cell in cells(name):
        answer = predicted(name, cell)
        if answer is None:
            found["not predicted"].append([*cell])
        elif (kind := standing(name, cell)) == "known":
            found[kind].append([*cell, answer[0]])
        else:
            found[kind].append([*cell, answer[0], round(answer[1], 4)])
    return found


def boxes(name: str, within) -> tuple[int, int]:
    """How many boxes of neighbouring passes there are, and in how many every corner holds."""

    coverage, whole, held = COVERAGES[name], 0, 0
    possible = {cell for cell in cells(name) if predicted(name, cell) is not None}
    axes = [coverage["widths"], coverage["batches"], coverage["lengths"]]
    for low in product(*(range(len(steps) - 1) for steps in axes)):
        corners = [
            tuple(steps[at + up] for steps, at, up in zip(axes, low, ups, strict=True))
            for ups in product((0, 1), repeat=3)
        ]
        if not possible.issuperset(corners):
            continue
        whole += 1
        held += all(within(corner) for corner in corners)
    return whole, held


# What a planner asks. 141 GB on a GPU, the network of the frontier study.
GPU_BYTES = 141_000_000_000
PORT_BITS, NODE_BYTES = 400_000_000_000, 900_000_000_000
EXCHANGED = 58 * 2 * 8 * WIDE * 2  # bytes that one token sends and receives
CACHED = 61 * (512 + 64) * 2  # bytes that one token leaves in the cache
ATTENTION_WEIGHTS = (
    WIDE * 1536 + 1536 * 128 * 192 + WIDE * 576 + 512 * 128 * 256 + 128 * 128 * WIDE
)
EXPERT_WEIGHTS = 3 * WIDE * ROUTED
FIXED_WEIGHTS = (
    61 * ATTENTION_WEIGHTS + 3 * 3 * WIDE * DENSE + 58 * EXPERT_WEIGHTS + 4 * WIDE * VOCABULARY
)


def weights(width: int) -> int:
    """Bytes of the model on each GPU of a group: one copy of all but the experts."""

    return FIXED_WEIGHTS + 58 * 256 * EXPERT_WEIGHTS // width


def network(width: int, batch: int) -> int:
    """The longest of the landed floors: one flow of the port, and the bytes in the node."""

    nodes, total = max(1, width // 8), batch * EXCHANGED
    local = total // nodes
    flow = math.ceil((total - local) / (nodes - 1)) if nodes > 1 else 0
    return max(flow * 8 * 10**12 // PORT_BITS, local * 10**12 // NODE_BYTES)


def best_batch(name: str, width: int, length: int, limit_ps: int) -> tuple[int, float] | None:
    """The most requests on a GPU with a step within the limit, and its tokens a second."""

    room = (GPU_BYTES - weights(width)) // (length * CACHED)
    found = None
    for batch in range(1, min(512, room) + 1):
        answer = predicted(name, (width, batch, length))
        if answer is None:
            continue
        step = max(answer[0] / (1 + answer[1]), network(width, batch))
        if step <= limit_ps:
            found = (batch, batch * 1e12 / step)
    return found


def floor_ps(name: str, cell: tuple[int, int, int]) -> int:
    """No pass is faster than its bytes at 4.8 TB/s or its products at 1979 TFLOP/s."""

    at = coordinates(name, cell)
    width, batch, tokens = at["width"], at["batch"], at["tokens"]
    if name.startswith("qwen"):
        layer = 2 * 5120 * 8192 + 2 * 5120 * 1024 + 3 * 5120 * 25600
        head = 5120 * 151936
        read = (64 * layer + 2 * head) / width
        work = 2 * (tokens * 64 * layer + batch * head) / width
    else:
        head = WIDE * VOCABULARY
        kept = batch * (at["length"] - 1) if COVERAGES[name]["phase"] == "decode" else tokens
        read = FIXED_WEIGHTS - 2 * head + 58 * max(1, 8 / width) * EXPERT_WEIGHTS + kept * CACHED
        layers = 61 * ATTENTION_WEIGHTS + 58 * 9 * EXPERT_WEIGHTS + 9 * WIDE * DENSE
        work = 2 * (tokens * layers + batch * head)
    return int(max(read / 4.8e12, work / 1.979e15) * 1e12)


def main() -> None:
    print(json.dumps({name: predictions(name) for name in COVERAGES}))


if __name__ == "__main__":
    main()
