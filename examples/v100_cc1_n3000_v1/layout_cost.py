"""Compare complete GPU groups under a common measured delivery profile."""

import argparse
import json
from collections import Counter
from statistics import median

from . import live, strict, strict_search


def compare(control, candidate):
    """Split observed service changes into changed groups and their surroundings.

    The instant of each release can still differ. These are empirical
    differences over campaigns, never isolated device instruction costs.
    """
    strict.price({"control": control, "candidate": candidate})
    for rows in (control, candidate):
        if strict_search.visibility_exclusions(rows[0]):
            raise ValueError("unsafe consumer advance")
    if Counter(r[0].tied for r in control)[0] * len(candidate) != Counter(
        r[0].tied for r in candidate
    )[0] * len(control):
        raise ValueError("different dense and tied proportions")
    changed = {
        i
        for i, (a, b) in enumerate(zip(control[0], candidate[0], strict=True))
        if strict.site(a) != strict.site(b)
    }
    following = {i + 1 for i in changed if i + 1 < len(control[0])} - changed
    all_sites = set(range(len(control[0])))

    def describe(sites):
        def service(rows):
            return median(sum(r[i].measured_ns for i in sites) for r in rows)

        baseline, observed = service(control), service(candidate)
        return {
            "sites": sorted(sites),
            "control_ns": baseline,
            "candidate_ns": observed,
            "delta_ns": observed - baseline,
        }

    return {
        "changed": describe(changed),
        "successor": describe(following),
        "other": describe(all_sites - changed - following),
        "whole": describe(all_sites),
    }


def matched(control, candidate):
    """Compare per-step service and final receipts at the same programmed dates."""
    summary = compare(control, candidate)
    if len(control) != len(candidate):
        raise ValueError("different step counts")
    differences = []
    for a, b in zip(control, candidate, strict=True):
        if a[0].tied != b[0].tied:
            raise ValueError("different input order")
        for x, y in zip(a, b, strict=True):
            if (x.budget_ns, x.release_ns, x.arm_ns) != (y.budget_ns, y.release_ns, y.arm_ns):
                raise ValueError("different calendars")
        diff = [y.measured_ns - x.measured_ns for x, y in zip(a, b, strict=True)]
        differences.append(
            {
                "tied": a[0].tied,
                "last_delta_ns": diff[-1],
                "service_delta_ns": sum(diff),
                "by_key_ns": {
                    key: sum(diff[i] for i, x in enumerate(a) if x.key == key)
                    for key in strict.PROJECTIONS
                },
            }
        )
    return {"aggregate": summary, "paired_steps": differences}


def delivery(control, candidate):
    """Compare the observed cost of switching the return program.

    Match by input order, without pooling prices across wire profiles.
    Sum the reader and its incoming wire once, even if that reader also
    produces the next changed broadcast. Keep reservation slack separate.
    """
    for name, rows in (("control", control), ("candidate", candidate)):
        strict.price({name: rows})
        if strict_search.visibility_exclusions(rows[0]):
            raise ValueError("unsafe consumer advance")
    if [r[0].tied for r in control] != [r[0].tied for r in candidate]:
        raise ValueError("different step counts or input order")
    x, y = control[0], candidate[0]
    for a, b in zip(strict.shape(x), strict.shape(y), strict=True):
        if a[:12] != b[:12] or a[-1][0] != b[-1][0]:
            raise ValueError("different image, commands, payload or frame layout")
    producers = [
        i for i, (a, b) in enumerate(zip(strict.shape(x), strict.shape(y), strict=True)) if a != b
    ]
    readers = [i + 1 for i in producers]
    if not readers:
        raise ValueError("identical returns, compare kernel layouts instead")
    if any(
        strict.site(a) != strict.site(b) and i not in readers
        for i, (a, b) in enumerate(zip(x, y, strict=True))
    ):
        raise ValueError("unrelated kernel change outside affected readers")

    def exposure(w):
        return w.reserved_ns - w.prearm_ns - w.overlap_ns

    wire = sum(exposure(y[i]) - exposure(x[i]) for i in producers)
    steps = []
    for a, b in zip(control, candidate, strict=True):
        left, right = live.summarize(a), live.summarize(b)
        service = right["sum_group_max_ns"] - left["sum_group_max_ns"]
        reader = sum(b[i].measured_ns - a[i].measured_ns for i in readers)
        slack = right["remaining_ns"] - left["remaining_ns"]
        last = right["last_tag_ns"] - left["last_tag_ns"]
        if wire + service + slack != last:
            raise ValueError("inconsistent terminal accounting")
        steps.append(
            {
                "tied": a[0].tied,
                "reader_ns": reader,
                "wire_and_reader_ns": wire + reader,
                "other_service_ns": service - reader,
                "unused_ns": slack,
                "last_ns": last,
            }
        )
    return {
        "producer_sites": producers,
        "reader_sites": readers,
        "exposed_wire_delta_ns": wire,
        "median_wire_and_reader_delta_ns": median(t["wire_and_reader_ns"] for t in steps),
        "step_deltas": steps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control")
    parser.add_argument("candidate", nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--matched", action="store_true")
    mode.add_argument("--delivery", action="store_true")
    args = parser.parse_args()
    data = strict.campaigns()
    comparison = delivery if args.delivery else matched if args.matched else compare
    results = {k: comparison(data[args.control], data[k]) for k in args.candidate}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
