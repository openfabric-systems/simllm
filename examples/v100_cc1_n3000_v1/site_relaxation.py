"""Optimistic limits on recombining the recorded CC1 site costs."""

import argparse
import json
from pathlib import Path

from . import live, strict


def _cuts(costs, families, target_ns):
    total = sum(costs)
    deficit = max(0, total - target_ns)
    cuts = {}
    for family in (*strict.PROJECTIONS, "other", "all_projections", "all"):
        selected = [
            ns
            for ns, key in zip(costs, families, strict=True)
            if key == family
            or family == "all"
            or (family == "all_projections" and key in strict.PROJECTIONS)
        ]
        service = sum(selected)
        cuts[family] = {
            "groups": len(selected),
            "service_ns": service,
            "available_ns": target_ns - (total - service),
            "required_cut_pct": 100 * deficit / service,
            "shortfall_if_free_ns": max(0, deficit - service),
        }
    return {"service_ns": total, "deficit_ns": deficit, "cuts": cuts}


def analyze(captures, *, target_ns=strict.TARGET_NS):
    """Relax cross-site compatibility, wire, guards and alignment.

    Each site may independently select a different capture, trial and
    (in the first scenario only) rank. None of these choices may price a
    real calendar. Group service already includes the dispatch interval.
    """
    if not captures or type(target_ns) is not int or target_ns <= 0:
        raise ValueError("need captures and a positive integer target")
    keys = None
    costs = {"single_rank": [], "rank_max": [], "capture_max": []}
    for rows in captures.values():
        worst = live.price(rows, worst=True)
        if len({strict.shape(row) for row in rows}) != 1:
            raise ValueError("mixed profiles within a capture")
        if {row[0].tied for row in rows} != {0, 1}:
            raise ValueError("need both dense and tied trials")
        layout = [(w.key, w.payload_bytes) for w in rows[0]]
        if keys is None:
            keys = layout
        elif keys != layout:
            raise ValueError("incompatible site order or payload")
        sites = list(zip(*rows, strict=True))
        costs["single_rank"].append([min(min(w.ranks_ns) for w in site) for site in sites])
        costs["rank_max"].append([min(w.measured_ns for w in site) for site in sites])
        costs["capture_max"].append(worst)
    families = [key if key in strict.PROJECTIONS else "other" for key, _ in keys]
    return {
        "scope": "DERIVED from recorded sites with zero exposed exchange and unused time",
        "target_ns": target_ns,
        "captures": len(captures),
        "steps": sum(map(len, captures.values())),
        "scenarios": {
            label: _cuts([min(site) for site in zip(*values, strict=True)], families, target_ns)
            for label, values in costs.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="*", help="default to all captures in the CSV")
    parser.add_argument("--csv", type=Path, default=strict.DATA)
    parser.add_argument("--target-ns", type=int, default=strict.TARGET_NS)
    args = parser.parse_args()
    data = strict.campaigns(args.csv)
    if args.captures:
        missing = set(args.captures) - data.keys()
        if missing:
            parser.error(f"unknown captures {sorted(missing)}")
        data = {name: data[name] for name in args.captures}
    print(json.dumps(analyze(data, target_ns=args.target_ns), indent=2))


if __name__ == "__main__":
    main()
