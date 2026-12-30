"""Compare GPU captures with frozen CC1 timetables, including 6 ns release rounding."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from statistics import mean, median, stdev

from . import calibrated, projection

# The training capture was taken at one common set of offsets. Only the fresh
# retimed captures test the predictions fitted to that training set.
CAPTURES = {
    "cross": {"guard": "guard_218", "peak": "peak_218"},
    "solo": {"guard": "guard_218"},
    "matched": {"bulk": "reference", "peer_nvrtc": "reference"},
    "retimed": {"bulk": "matched_bulk", "peer_nvrtc": "matched_peer_nvrtc"},
    "mixed": {"optimized": "matched_mixed", "guarded": "mixed_guard"},
    "twin": {"twin_a": "mixed_guard", "twin_b": "mixed_guard"},
    "margin": {"near": "guard_960", "wide": "guard_1280"},
    "reverse": {"wide": "guard_1280", "near": "guard_960"},
    "target": {"wide": "guard_1280", "focused": "guard_focused"},
    "steady": {"guarded": "mixed_guard"},
}


def deadlines(rows, profile):
    return deadline_summary(rows, profile, projection.slots(profile))


def deadline_summary(rows, profile, windows):
    budgets = [int(w["deadline_ns"]) - int(w["release_ns"]) for w in windows]
    late = Counter()
    misses = []
    offsets = []
    for row in rows:
        differences = [t - b for t, b in zip(row.durations, budgets, strict=True)]
        misses.append(sum(d > 0 for d in differences))
        offsets.append(max(differences))
        late.update(w["key"] for w, d in zip(windows, differences, strict=True) if d > 0)
    totals = [sum(row.durations) for row in rows]
    return {
        "profile": profile,
        "groups": len(windows) * len(rows),
        "late_groups": sum(misses),
        "late_by_key": dict(late),
        "late_trials": sum(n > 0 for n in misses),
        "trials": len(rows),
        "min_margin_ns": -max(offsets),
        "sum_group_budgets_ns": sum(budgets),
        "median_sum_max8_ns": median(totals),
        "mean_sum_max8_ns": mean(totals),
    }


def order_effects(rows):
    """Equal-weight all cells of the randomized crossover, conditioning on both parities."""
    cells = defaultdict(list)
    for trial, row in enumerate(rows):
        key = not row.repeat, row.position % 2 == 0, trial % 2 == 0
        cells[key].append(sum(row.durations))
    if len(cells) != 8:
        raise ValueError("Need all eight crossover cells")
    effects = {}
    for i, name in enumerate(("switch_repeat_ns", "position_even_odd_ns", "arm_even_odd_ns")):
        effects[name] = sum((1 if k[i] else -1) * mean(v) for k, v in cells.items()) / 4
    effects["cell_sizes"] = [len(cells[k]) for k in sorted(cells)]
    return effects


def paired_difference(rows):
    """Peer minus bulk across balanced four-trial blocks on identical releases."""
    deltas = []
    for i in range(0, len(rows), 4):
        block = rows[i : i + 4]
        if Counter(r.arm for r in block) != {"bulk": 2, "peer_nvrtc": 2}:
            raise ValueError("Unbalanced matched acquisition")
        deltas.append(
            sum((1 if r.arm == "peer_nvrtc" else -1) * sum(r.durations) for r in block) / 2
        )
    return {
        "blocks": len(deltas),
        "mean_ns": mean(deltas),
        "standard_error_ns": stdev(deltas) / len(deltas) ** 0.5,
        "min_ns": min(deltas),
        "max_ns": max(deltas),
    }


def report():
    captures = {}
    for capture, profiles in CAPTURES.items():
        data = list(projection.trials(capture))
        captures[capture] = {}
        for arm, profile in profiles.items():
            rows = [r for r in data if r.arm == arm]
            summary = deadlines(rows, profile)
            if capture in ("cross", "twin"):
                summary["order"] = order_effects(rows)
            captures[capture][arm] = summary
    profiles = ("peak_218", "guard_218", *projection.PROFILES)
    return {
        "model_period_ns": {p: calibrated.run(p).period_ns for p in profiles},
        "projection_by_layer": [
            arm for k, arm, _ in projection.select("matched_mixed") if k in projection.PROJECT
        ],
        "measured_peer_minus_bulk": paired_difference(list(projection.trials("matched"))),
        "measured_gpu": captures,
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
