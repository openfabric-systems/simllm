"""Select one recorded GPU bank for an entire 91-group step."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from . import delivery_search, strict


def search(training, *, guard_ns, site_guards=None):
    """Minimize over disjoint, complete physical programs on one card image.

    Every site within a bank uses the ordinary egglog and CP-SAT search.
    Cross-bank service transfers and mid-step reprogramming are forbidden.
    Taking the minimum of the individual optima is exact over this union.
    """
    if not training:
        raise ValueError("no bank observations")
    by_bank = defaultdict(dict)
    reference = None
    for name, rows in training.items():
        if not rows or not rows[0]:
            raise ValueError("empty capture")
        w = rows[0][0]
        shape = strict.shape(rows[0])
        # The command selector alone can differ. Keep image, clock,
        # kernel mask, capture settings, payload and framing comparable.
        common = w.image_id, tuple(site[:6] + site[7:12] for site in shape)
        if reference is None:
            reference = common
        elif reference != common:
            raise ValueError("different image, clock, workload or framing")
        by_bank[w.front_end][name] = rows

    plans = [
        delivery_search.search(records, guard_ns=guard_ns, site_guards=site_guards)
        for _, records in sorted(by_bank.items())
    ]
    plans.sort(key=lambda p: (p["period_ns"], p["front_end"]))
    return {
        "selected": plans[0],
        "comparison": [
            {
                "layout": strict.COMMANDS[p["front_end"]],
                "front_end": p["front_end"],
                "training": p["training"],
                "steps": sum(len(training[n]) for n in p["training"]),
                "period_ns": p["period_ns"],
                "exposed_ns": p["exposed_ns"],
                "reserved_gpu_ns": sum(p["budget_ns"]),
                "gap_ns": p["delta_ns"],
            }
            for p in plans
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="+")
    parser.add_argument("--guard-ns", type=int, required=True)
    parser.add_argument("--site-guard", type=int, nargs=2, action="append", default=[])
    parser.add_argument("--csv", type=Path, default=strict.DATA)
    args = parser.parse_args()
    data = strict.campaigns(args.csv)
    floors = {}
    for i, ns in args.site_guard:
        if ns < 0:
            parser.error("negative guard")
        floors[i] = max(floors.get(i, 0), ns)
    try:
        report = search(
            {name: data[name] for name in args.captures},
            guard_ns=args.guard_ns,
            site_guards=floors,
        )
    except (KeyError, ValueError) as e:
        parser.error(str(e))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
