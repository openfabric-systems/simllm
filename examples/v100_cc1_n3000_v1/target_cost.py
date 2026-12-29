"""Sensitivity to whole-group work and exposed wire at fixed arithmetic."""

import argparse
import json

from . import strict, strict_search


def requirements(rows, *, wire_ns=None, first=12, last=89, target_ns=strict.TARGET_NS):
    """Optimistic per-step allowance for an inclusive region of the graph.

    Omit all unused calendar time. Hold the other GPU intervals fixed.
    A caller may replace net exposed exchange time for a scenario.
    No timing bound or measured result is implied by this calculation.
    """
    strict.price({"reference": rows})
    if strict_search.visibility_exclusions(rows[0]):
        raise ValueError("unsafe consumer advance")
    if not 0 <= first <= last < len(rows[0]) or target_ns <= 0:
        raise ValueError("invalid region or target")
    if wire_ns is not None and wire_ns < 0:
        raise ValueError("negative wire time")
    trials = []
    for row, costs in zip(rows, strict_search.projection_budget(rows), strict=True):
        current = sum(w.measured_ns for w in row[first : last + 1])
        fixed = sum(w.measured_ns for w in row) - current
        exposed = costs["net_wire_ns"] if wire_ns is None else wire_ns
        available = target_ns - fixed - exposed
        trials.append(
            {
                "trial": costs["step_index"],
                "tied": costs["tied"],
                "current_ns": current,
                "other_service_ns": fixed,
                "exposed_ns": exposed,
                "available_ns": available,
                "mean_group_budget_ns": available / (last - first + 1) if available > 0 else None,
                "required_speedup": max(1.0, current / available) if available > 0 else None,
                "minimum_saving_ns": max(0, current - available),
            }
        )
    return {
        "scope": "DERIVED sensitivity without unused calendar time",
        "target_ns": target_ns,
        "groups": [first, last],
        "wire_override_ns": wire_ns,
        "trials": trials,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("--wire-ns", type=int)
    parser.add_argument("--first", type=int, default=12)
    parser.add_argument("--last", type=int, default=89)
    parser.add_argument("--target-ns", type=int, default=strict.TARGET_NS)
    args = vars(parser.parse_args())
    data = strict.campaigns()
    rows = data[args.pop("reference")]
    print(json.dumps(requirements(rows, **args), indent=2))


if __name__ == "__main__":
    main()
