"""Rebuild the calibrated CC1 optimizer results offline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .optimizer import TICK_NS, Menu, compare, solve
from .prices import ORIGINAL, ZERO, Calibration, Dispatch, gather, reference, ticks
from .wire import calendar, validate

BASE_NS = {32: 2_859_856, 128: 2_774_576, 512: 2_758_400}


def controls(ranks: int, certify: bool) -> dict:
    """Reconstruct the two original winners and the exposed-cost crossover."""
    menu = reference()
    fused = {**menu, "sparse": (menu["sparse"][0],)}
    separate = {**menu, "sparse": (menu["sparse"][1],)}
    plan = solve(ranks, menu, ORIGINAL, certify=certify)
    other = solve(ranks, fused, ORIGINAL, certify=certify)
    base = plan.replay(ORIGINAL).total_period_ps // 1000
    alternative = other.replay(ORIGINAL).total_period_ps // 1000
    if (base, alternative, plan.entries, other.entries) != (
        BASE_NS[ranks],
        BASE_NS[ranks] + 5440,
        462,
        452,
    ):
        raise AssertionError("original optima changed")

    # The published sensitivity prices *exposed* time. The physical
    # replay can hide some or all of one launch inside the PLE gather.
    cross = (alternative - base) // (plan.entries - other.entries)
    tie = base + (plan.entries - 1) * cross
    flat = Dispatch(ORIGINAL.first, cross // TICK_NS, cross // TICK_NS)
    split_tie = solve(ranks, separate, flat, certify=certify).replay(flat)
    fused_tie = solve(ranks, fused, flat, certify=certify).replay(flat)
    if (
        cross != 544
        or tie != alternative + (other.entries - 1) * cross
        or split_tie.total_period_ps != fused_tie.total_period_ps
        or split_tie.total_period_ps != (tie - cross) * 1000
    ):
        raise AssertionError("original crossover changed")
    return {
        "ranks": ranks,
        "split_ns": base,
        "fused_ns": alternative,
        "scalar_crossover_ns": cross,
        "scalar_tie_ns": tie,
        "fork_tie_ns": tie - cross,
    }


def budget(ranks: int, menu: Menu, certify: bool) -> dict:
    """Largest common dispatch tick (including startup) giving TPOT below 3 ms."""

    def period(t: int, proof: bool = False) -> int:
        prices = Dispatch(t, t, t)
        plan = solve(ranks, menu, prices, certify=proof)
        return plan.replay(prices).total_period_ps // 1000

    # Every feasible schedule is nondecreasing in the common charge.
    limit = 3_000_000
    lo, hi = 0, limit // TICK_NS
    if period(lo) >= limit:
        raise ValueError("deadline unreachable even at free dispatch")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if period(mid) < limit:
            lo = mid
        else:
            hi = mid
    return {
        "ranks": ranks,
        "max_common_ns": lo * TICK_NS,
        "tpot_ns": period(lo, certify),
        "next_tick_tpot_ns": period(hi, certify),
    }


def marker_check(profile: Calibration, queued: Dispatch) -> list[dict]:
    """Cross-check 100 prequeued windows with the two 128-entry gap prices."""
    rows = []
    for n in (452, 462):
        # First-to-last GPU stamps exclude startup and terminal receipt.
        # Across windows use the queued gap, inside use the chained gap.
        predicted = (99 * queued.local + (n - 100) * ticks(profile.gap_ps)) * TICK_NS
        observed_ps = profile.provider.marker_train("native", n, "gpu").duration_ps
        rows.append({"entries": n, "predicted_ns": predicted, "observed_ps": observed_ps})
    return rows


def study(*, certify: bool = False) -> dict:
    original = [controls(n, certify) for n in BASE_NS]
    dense = Calibration()
    policies = dense.policies()
    native = policies["native"]
    policies["free_local"] = Dispatch(native.first, native.ordered, 0)
    policies["startup_4us"] = Dispatch(ORIGINAL.first, native.ordered, native.local)
    policies["queued"] = Dispatch(
        native.first,
        native.ordered,
        ticks(dense.provider.launch("native_queued_128_gap_mean").duration_ps),
    )
    fixtures = {"striped": Calibration("striped"), "layout_p95": Calibration("dense", 95)}
    cases = {key: [] for key in [*policies, *fixtures, "direct_1k_stress", "ptx_sites"]}
    menu_ns = {}
    templates = {}
    budgets = []
    for ranks in BASE_NS:
        if certify:
            from .certify import check_degrees

            check_degrees(ranks)
        menu = dense.menu(ranks)
        budgets.append(budget(ranks, menu, certify))
        windows = list(calendar(ranks))
        for options in (menu, reference()):
            windows.extend(c.gather for group in options.values() for c in group if c.gather)
        # Cover the original two- and four-owner wire controls too,
        # without inventing PTX durations for them.
        windows.extend(gather("router", p, original=True) for p in (2, 4))
        unique = {(w.pattern, w.degree, w.peer_bytes): w for w in windows}
        for w in unique.values():
            validate(ranks, w)
        templates[str(ranks)] = len(unique)
        menu_ns[str(ranks)] = {
            family: {
                c.name: {
                    "native": c.service(native, 0) * TICK_NS,
                    "zero": c.service(ZERO, 0) * TICK_NS,
                }
                for c in choices
            }
            for family, choices in menu.items()
        }
        for name, policy in policies.items():
            cases[name].append(compare(ranks, menu, policy, certify=certify))
        for name, fixture in fixtures.items():
            cases[name].append(compare(ranks, fixture.menu(ranks), native, certify=certify))
        cases["direct_1k_stress"].append(
            compare(ranks, menu, native, dense.direct_delta_ps, certify=certify)
        )
        cases["ptx_sites"].append(compare(ranks, reference(), native, certify=certify))
    return {
        "schema": 1,
        "workload": "CC1 one greedy token, 16384 visible, 2048 selected",
        "original": original,
        "validated_templates": templates,
        "below_3ms": budgets,
        "prequeued_marker_check": marker_check(dense, policies["queued"]),
        "tick_ns": TICK_NS,
        "dispatch_ns": {
            name: {k: getattr(p, k) * TICK_NS for k in ("first", "ordered", "local")}
            for name, p in policies.items()
        },
        "direct_1k_extra_ps": dense.direct_delta_ps,
        "dense_site_ns_excluding_first_launch": menu_ns,
        "scenarios": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="write results.json to this directory")
    parser.add_argument("--certify", action="store_true", help="also run egglog and CP-SAT")
    args = parser.parse_args()
    results = study(certify=args.certify)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "results.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
    print("MODEL  CC1 single-token dense median, microseconds")
    print("ranks  entries      TPOT     gross    hidden   exposed  free-fixed  free-opt")
    for row in results["scenarios"]["native"]:
        print(
            f"{row['ranks']:5}  {row['entries']:7}  "
            + "  ".join(
                f"{row[k + '_ns'] / 1000:8.3f}"
                for k in ("tpot", "gross", "hidden", "exposed", "fixed_free", "zero_opt")
            )
        )


if __name__ == "__main__":
    main()
