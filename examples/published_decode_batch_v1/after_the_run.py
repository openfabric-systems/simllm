"""Where the rule and the published run part, looked at after the scored run.

    python after_the_run.py

Nothing here was frozen, and no score depends on it. `pictures.json` has what four pictures of
the article show. They were opened after the scored run. The program sets the frozen rule
beside them: one layer part by part, every batch of the article, and the pass with the load of
the busiest GPU that the article shows for each step.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from statistics import fmean

STUDY = Path(__file__).resolve().parent
if str(STUDY) not in sys.path:
    sys.path.insert(0, str(STUDY))

import rule

ROWS = json.loads((STUDY / "rows.json").read_text(encoding="utf-8"))["rows_us"].__getitem__
PICTURES = json.loads((STUDY / "pictures.json").read_text(encoding="utf-8"))
PROFILE, ABLATION = (
    PICTURES[name]["parts_ms"] for name in ("profile-decode.png", "tbo-breakdown-decode.png")
)
SPEED = PICTURES["tbo-overall.png"]["tokens_per_second_and_node"]
STEPS = PICTURES["eplb-throughput-vs-imbalance.png"]["steps"]
SPARSE = rule.LAYERS - rule.DENSE_LAYERS
STANDARD, MTP = 22282, 17373
#: examples/deployment_curve_v1: 32 requests on each GPU, one batch, no exchange
FLAGSHIP = 9544.657796
#: the forms of the pictures: tokens together, two batches, slow attention, what the run shows
FORMS = {
    "two batches of 128": (128, True, False, (PROFILE["two batches"], ABLATION["two batches"])),
    "one batch of 256": (256, False, False, (ABLATION["one batch"],)),
    "one batch of 128, twice": (
        128, False, False, (ABLATION["one batch of 128 tokens, times two"],)
    ),
    "simulated MTP, two batches of 128": (
        128, True, True, (PROFILE["two batches, simulated MTP"],)
    ),
}


def busiest(balancedness: float) -> tuple[float, float]:
    """The busiest GPU over the mean in a pass of 256 tokens, and in one of its two batches.

    The published recorder counts both batches of a pass together. It gives the mean over all
    61 layers, and the three without experts count as 1 there. Half of the tokens spread more
    by chance: independent spreads add as squares, and the frozen loads have the two sizes.
    """

    both = SPARSE / (rule.LAYERS * balancedness - rule.DENSE_LAYERS)
    chance = (rule.BUSIEST[128] - 1) ** 2 - (rule.BUSIEST[256] - 1) ** 2
    return both, 1 + math.sqrt((both - 1) ** 2 + chance)


def parts(tokens: int, slow: bool = False, balancedness: float | None = None) -> rule.Parts:
    """The parts of the frozen rule, or the same with the load that the article shows."""

    frozen = rule.parts(ROWS, tokens, rule.PREDICTION, slow)
    if balancedness is None:
        return frozen
    load = busiest(balancedness)[0 if tokens == 256 else 1]
    received = tokens * load
    return replace(
        frozen,
        dispatch=rule.exchange(ROWS, "dispatch", received, rule.PREDICTION),
        combine=rule.exchange(
            ROWS, "combine", received / rule.BUSIEST_IN_TEST[tokens], rule.PREDICTION
        ),
        experts=rule.experts(
            ROWS, rule.BLOCKS[tokens] * load / rule.BUSIEST[tokens], rule.PREDICTION
        ),
    )


def layer(p: rule.Parts, tokens: int, overlap: bool) -> dict[str, float]:
    """A layer as the pictures have it: milliseconds for 256 tokens, on the busy side.

    With two batches an exchange has only the time in which the GPU works for it or waits.
    """

    below = {"dispatch": p.shared + p.prepare, "combine": p.core + p.router}
    whole = p.two_batches() / 2 if overlap else p.one_after_the_other()
    dispatch, combine = p.dispatch, p.combine
    if overlap:
        dispatch = max(dispatch, rule.DISPATCH_KERNELS + below["dispatch"]) - below["dispatch"]
        combine = max(combine, rule.COMBINE_KERNELS + below["combine"]) - below["combine"]
    found = {"layer": whole, "dispatch": dispatch, "combine": combine, "experts": p.experts}
    found["everything else"] = whole - dispatch - combine - p.experts
    return {name: us * 256 / tokens / 1e3 for name, us in found.items()}


def seen(one: dict[str, float]) -> dict[str, float]:
    """A layer of a picture in the same five numbers."""

    kept = {name: one[name] for name in ("layer", "dispatch", "combine", "experts")}
    # fsum, because sum() adds in another way from Python 3.12 on, and a mean here ends in a 5
    less = (-one[name] for name in ("dispatch", "combine", "experts"))
    return {**kept, "everything else": math.fsum((one["layer"], *less))}


def layers(balancedness: float | None = None) -> dict:
    """Every form of the pictures, the run beside the rule."""

    return {
        name: {
            "run": {part: fmean(seen(one)[part] for one in shown) for part in seen(shown[0])},
            "rule": layer(parts(tokens, slow, balancedness), tokens, overlap),
        }
        for name, (tokens, overlap, slow, shown) in FORMS.items()
    }


def batches() -> dict:
    """Tokens per second and node for every batch that the picture and the rule have."""

    out = {}
    for tokens in (32, 64, 128, 256):
        run = {form: SPEED[form][str(tokens)] for form in ("two batches", "one batch")}
        own = {
            form: rule.per_node(tokens, rule.decode_pass(ROWS, tokens, form == "two batches"))
            for form in run
        }
        out[tokens] = {
            "run": run,
            "rule": own,
            "error_percent": {form: 100 * (own[form] / run[form] - 1) for form in run},
            "gain_percent": {
                name: 100 * (one["two batches"] / one["one batch"] - 1)
                for name, one in (("run", run), ("rule", own))
            },
        }
    return out


def decode_pass(balancedness: float | None = None, slow: bool = False) -> float:
    """Milliseconds of a pass with two batches of 128."""

    took = rule.decode_pass(ROWS, 256, True, slow=slow)
    for load, sign in ((balancedness, 1), (None, -1)):
        took += sign * parts(128, slow, load).two_batches_over(SPARSE)
    return took / 1e3


def steps() -> list[dict[str, float]]:
    """The case study: throughput of a GPU in each step, in the run and with its load."""

    return [
        {"step": step, "balancedness": shown, "run": run, "rule": 256e3 / decode_pass(shown)}
        for step, shown, run in STEPS
    ]


def where_the_time_is() -> dict:
    """What lies between the pass of the rule and the published one, in milliseconds."""

    shown = fmean(balancedness for _, balancedness, _ in STEPS)
    out = {}
    for name, made, published, slow, form in (
        ("standard", 256, STANDARD, False, "two batches of 128"),
        ("simulated MTP", 128 * 1.7, MTP, True, "simulated MTP, two batches of 128"),
    ):
        run, frozen = rule.per_node(made, published) / 1e3, decode_pass(slow=slow)
        loaded = decode_pass(shown, slow)
        one = layers(shown)[form]
        in_layers = SPARSE * (one["run"]["layer"] - one["rule"]["layer"])
        out[name] = {
            "run": run,
            "rule": frozen,
            "difference": run - frozen,
            "load of the busiest GPU": loaded - frozen,
            "rest of the 58 layers": in_layers,
            "outside them": run - loaded - in_layers,
            "tokens per second and node with that load": rule.per_node(made, loaded * 1e3),
        }
    return out


def flagship() -> dict[str, float]:
    """The flagship has 32 requests on each GPU, and the picture has this batch too."""

    run = SPEED["one batch"]["32"]
    exchange = parts(32).dispatch + parts(32).combine
    with_exchange = rule.per_node(32, rule.per_node(32, FLAGSHIP) + SPARSE * exchange)
    return {
        "run": run,
        "flagship": FLAGSHIP,
        "error_percent": 100 * (FLAGSHIP / run - 1),
        "flagship with the exchange of the tables": with_exchange,
        "error_percent_with_it": 100 * (with_exchange / run - 1),
    }


def main() -> None:
    compared = steps()
    ratio = [one["rule"] / one["run"] for one in compared]
    shown = [one["balancedness"] for one in compared]
    answer = {
        "one layer, ms for 256 tokens": layers(),
        "the same with the mean load of the run": layers(fmean(shown)),
        "tokens per second and node by requests on a GPU": batches(),
        "case study": {
            "steps": len(compared),
            "balancedness": {"least": min(shown), "mean": fmean(shown), "most": max(shown)},
            "busiest over mean, pass and batch": busiest(fmean(shown)),
            "run, tokens per second and node": 8 * fmean(one["run"] for one in compared),
            "rule, tokens per second and node": 8 * fmean(one["rule"] for one in compared),
            "rule over run": {"least": min(ratio), "mean": fmean(ratio), "most": max(ratio)},
        },
        "where the time is, ms": where_the_time_is(),
        "the flagship at its own batch": flagship(),
    }
    print(json.dumps(answer, indent=1, default=float))


if __name__ == "__main__":
    main()
