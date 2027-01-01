"""What the first scored run showed, looked at afterwards. Nothing here was frozen.

    python after_the_run.py

It prints the numbers of RESULTS.md that are not part of the frozen checks: how well the
held-out rows of each part are met, how even the expert rows are, what is left of the errors
without the experts, what the coverages do with each load, the widths that the planner
prefers under the condition on all held-out passes, and two published systems.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections.abc import Iterable
from dataclasses import replace
from functools import cache, partial
from itertools import product
from pathlib import Path

STUDY = Path(__file__).resolve().parent
REPOSITORY = STUDY.parents[1]
for place in (str(STUDY), str(REPOSITORY)):
    if place not in sys.path:
        sys.path.insert(0, place)

import predict

from simllm.calibration.external_db import ExternalDatabaseGapError
from simllm.calibration.external_pass_parts import EXPERT_LOADS
from simllm.deploy.service_coverage import (
    ServiceCoverage,
    ServiceNotCovered,
    deepseek_v3_h200_coverage,
    qwen3_32b_h200_prefill_coverage,
)

EXPECTED = json.loads((STUDY / "expectations.json").read_text(encoding="utf-8"))
MODEL = "0" * 64
#: rows of the experts that are no step of the coverages, in tokens of the whole group
TOKENS_BETWEEN = (48, 80, 96, 160, 192, 320, 384, 768, 1536, 3072, 6144, 12288)
WIDTHS = (2, 4, 8, 16, 32, 64, 128)
LIMIT_PS = 50_000_000_000
CONTEXT = 4097


@cache
def decode(load: str) -> ServiceCoverage:
    return deepseek_v3_h200_coverage(
        predict.database(), "decode", inventory_sha256=MODEL, expert_load=load
    )


@cache
def coverage(name: str) -> ServiceCoverage:
    """The coverage that the study calls by this name."""

    if name == "deepseek-prefill":
        return deepseek_v3_h200_coverage(predict.database(), "prefill", inventory_sha256=MODEL)
    if name == "qwen-prefill":
        return qwen3_32b_h200_prefill_coverage(predict.database(), inventory_sha256=MODEL)
    return decode("power_law_1.2" if name.endswith("skewed") else "power_law_1.01_eplb")


def parts(names: Iterable[str] = tuple(predict.COVERAGES)) -> dict[str, dict[str, float]]:
    """How well the known rows of a part meet its held-out rows."""

    found = {}
    for name in names:
        for part in coverage(name).parts:
            errors = []
            for row in part.rows:
                held_out = any(
                    step in steps for step, steps in zip(row.place, part.held_out, strict=True)
                )
                said = coverage(name).part_ps(part.name, row.place, known_only=True)
                if held_out and said is not None:
                    errors.append(said / row.duration_ps - 1)
            found[f"{name}, {part.name}"] = {
                "rows": len(errors),
                "median_percent": round(100 * statistics.median(map(abs, errors)), 1),
                "lowest_percent": round(100 * min(errors), 1),
                "highest_percent": round(100 * max(errors), 1),
                "beyond_15_percent": sum(abs(one) > 0.15 for one in errors),
            }
    return found


def falling_rows() -> dict[str, dict[str, float]]:
    """Neighbouring rows of the experts in which twice the tokens take less time."""

    found = {}
    for load in EXPERT_LOADS:
        (experts,) = (part for part in decode(load).parts if part.name == "experts")
        rows = {row.place: row.duration_ps for row in experts.rows}
        changes = [
            rows[width, 2 * tokens] / duration - 1
            for (width, tokens), duration in rows.items()
            if (width, 2 * tokens) in rows
        ]
        found[load] = {
            "pairs": len(changes),
            "falling": sum(one < 0 for one in changes),
            "largest_fall_percent": round(-100 * min(changes), 1),
        }
    return found


def without_the_experts() -> dict[str, dict[str, int]]:
    """The blind passes again, with the experts that the known rows predict as the truth.

    Qwen3-32B has no experts, so its passes are counted as they are.
    """

    found = {}
    for name in predict.COVERAGES:
        near = met = 0
        blind = EXPECTED["predictions"][name]["blind"]
        for width, batch, length, *_ in blind:
            said = measured = 0
            due = 0.0
            for part, (_, grid) in predict.COVERAGES[name]["parts"].items():
                at = predict.place(name, part, (width, batch, length))
                sides = [
                    predict.around(step, steps)
                    for step, steps in zip(at, grid.values(), strict=True)
                ]
                one = predict.power_law(at, sides, partial(predict.known, name, part))
                said += one
                if part == "experts":
                    measured += one
                else:
                    measured += predict.measured(name, part, at)
                    due += one * predict.expected(name, part, at, finished=False)
            error = said / measured - 1
            near += abs(error - due / said) <= 0.05
            met += abs(error) <= 0.15
        found[name] = {"passes": len(blind), "within_5_points": near, "within_15_percent": met}
    return found


def experts_between(load: str) -> dict[tuple[int, int], int]:
    """The rows of the experts that no coverage interpolates with."""

    found = {}
    for width, tokens in product(WIDTHS, TOKENS_BETWEEN):
        key = ("wideep_compute_cutlass", "fp8_block", load, 8, 256, 7168, 2048, 256, 1)
        try:
            latency = predict.database().served_latency("wideep_moe", (*key, width, tokens))
        except ExternalDatabaseGapError:
            continue
        found[width, tokens] = round(58 * latency * predict.PS_PER_MS)
    return found


def loads() -> dict[str, dict[str, object]]:
    """Each load: the held-out passes, and passes whose experts have a row between the steps.

    A pass of ``tokens / width`` requests on each GPU is compared with the same pass in which
    the measured row takes the place of the interpolated experts, at all measured lengths.
    Only passes that the neighbours alone would admit are compared.
    """

    found = {}
    for load in EXPERT_LOADS:
        table = decode(load)
        neighbours = replace(table, least_share_percent=0)
        worst: dict[tuple[int, int], float] = {}
        for (width, tokens), measured in experts_between(load).items():
            if tokens % width:
                continue
            said = table.part_ps("experts", (width, tokens))
            for length in table.steps("length"):
                try:
                    whole = neighbours.service(width, tokens // width, length).duration_ps
                except ServiceNotCovered:
                    continue
                one = (said - measured) / (whole - said + measured)
                if abs(one) > abs(worst.get((width, tokens), 0.0)):
                    worst[width, tokens] = one
        met, compared = table.held_out_passes
        try:
            table.service(8, 24, 3000)
            interpolates = True
        except ServiceNotCovered:
            interpolates = False
        found[load] = {
            "met": met,
            "held_out": compared,
            "interpolates": interpolates,
            "compared": len(worst),
            "beyond_15_percent": sum(abs(one) > 0.15 for one in worst.values()),
            "largest_percent": round(100 * max(map(abs, worst.values())), 1),
        }
    return found


def planner() -> dict[str, dict[int, tuple[int, int]]]:
    """Requests on a GPU and tokens per second of a GPU with a token every 50 ms."""

    found: dict[str, dict[int, tuple[int, int]]] = {}
    for name in ("deepseek-decode", "deepseek-decode-skewed"):
        found[name] = {}
        for width in (8, 16, 32, 64, 128):
            room = (predict.GPU_BYTES - predict.weights(width)) // (CONTEXT * predict.CACHED)
            best = (0, 0)
            for requests in range(1, min(512, room) + 1):
                try:
                    step = coverage(name).service(width, requests, CONTEXT).duration_ps
                except ServiceNotCovered:
                    continue
                if step <= LIMIT_PS:
                    best = max(best, (requests, round(requests * 10**12 / step)))
            found[name][width] = best
    return found


def published_systems() -> dict[str, dict[str, float]]:
    """Decode steps in ms: two published systems, and the parts of H200 at the same batch.

    The systems are SGLang on 72 H100 with 256 requests on each GPU, and DeepSeek's own
    profile of 128 GPUs with 128. The tokens per second are those of a node of 8 GPUs.
    """

    found = {}
    for name, per_node, width, batch, length in (
        ("SGLang", 22282, 64, 256, 2049),
        ("DeepSeek", 18598, 128, 128, 4097),
    ):
        found[name] = {"published": round(8 * batch / per_node * 1000, 1)}
        for load in EXPERT_LOADS:
            step = decode(load).service(width, batch, length)
            assert step.measured
            found[name][load] = round(step.duration_ps / 1e9, 1)
    return found


def main() -> None:
    shown = (parts, falling_rows, without_the_experts, loads, planner, published_systems)
    print(json.dumps({one.__name__: one() for one in shown}, indent=1))


if __name__ == "__main__":
    main()
