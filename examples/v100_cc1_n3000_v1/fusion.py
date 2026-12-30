"""Reprice the eight-rank CC1 fusion study at the original graph boundaries."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import median

from . import calibrated as cal
from . import matched, projection
from .model import TICK
from .staging import Mixer

CORE = ("gdn_project", "sparse_project", "ffn_pair")
# SM70 simulation cycles per complete group at 1,005 MHz. The first two
# columns are unguarded. The last two include the first successful poll.
ARCHIVE = {
    # original, optimized, guarded, fused, local edges before fusion
    "gdn_project": (17279, 16470, 17436, 15884, 2),
    "sparse_project": (54393, 54393, 54523, 52085, 6),
    "ffn_pair": (18613, 14304, 14613, 11199, 1),
}
CYCLE = 1000 / 1005
GRAPH_NS = 1689.6
ARM_NS = 2853
HANDOFF_NS = (5542 - 2519) * CYCLE / 5


def simulated(
    *,
    anchor="board_bulk",
    fuse=CORE,
    down_first=False,
    resident_sparse=False,
    handoff_ns=HANDOFF_NS,
    credit_ns=ARM_NS,
    ordering_ns=0,
    flight_ns=1030,
):
    """Reproduce the supplied simulation. These launch credits are assumptions."""
    if not set(fuse).issubset(CORE) or resident_sparse and "sparse_project" not in fuse:
        raise ValueError("invalid fusion or sparse worker selection")
    if not 0 <= credit_ns <= ARM_NS or not handoff_ns >= 0:
        raise ValueError("invalid launch or handoff credit")
    if anchor not in ("board_bulk", "matched_bulk", "bulk_repeat", "bulk_switch"):
        raise ValueError("the starting receipt must include the bulk projection")
    params = cal.parameters(anchor, ddr_gbps=12, lead_ns=3008)
    params.update(
        ffn_lead_ns=12288 if down_first else 3008,
        down_first=down_first,
        prepost_ns=ARM_NS,
        ordering_ns=ordering_ns,
        flight_ns=flight_ns,
    )
    prices = params["receipt_ns"]
    for name, (original, optimized, guarded, fused, edges) in ARCHIVE.items():
        # Keep the measured non-body remainder subject to a body-time floor.
        # Charge a successful poll and replace only the surviving transitions.
        floor = optimized * CYCLE + edges * GRAPH_NS
        change = (optimized - original) * CYCLE - credit_ns - edges * (2208 - GRAPH_NS)
        delta = (guarded - optimized) * CYCLE
        if name in fuse:
            delta += (fused - guarded) * CYCLE - GRAPH_NS
        if name == "sparse_project" and resident_sparse:
            delta += 3916 * CYCLE + (edges - 1) * (handoff_ns - GRAPH_NS)
        prices[name] = [max(floor, receipt + change) + delta for receipt in prices[name]]
    return params


def trials(capture=None):
    return projection.trials(capture, path=cal.HERE / "fusion_trials.csv")


def windows(schedule):
    """Count from the proposed ASU arm for preposted sites, else the GPU release."""
    arms = {e.site: e.start for e in schedule.events if e.kind == "Arm"}
    result = []
    for event in schedule.events:
        if event.kind != "GPU":
            continue
        start = arms.get(event.site, event.start) if event.key in CORE else event.start
        result.append(
            {
                "key": event.key,
                "start_ns": start * TICK,
                "release_ns": (start * TICK + 5) // 6 * 6,
                "deadline_ns": event.end * TICK,
            }
        )
    return result


def _crossover(captures, default, overrides, margin):
    """Use two reversed captures. A None arm pools only the unchanged groups."""
    if margin is not None and (type(margin) is not int or margin < 0):
        raise ValueError("nonnegative integer margin required")
    rows = [r for r in trials() if r.capture in captures]
    if len(rows) != 400 or any(
        sum(r.capture == name and r.arm == arm for r in rows) != 100
        for name in captures
        for arm in {default, *overrides.values()}
        if arm is not None
    ):
        raise ValueError("incomplete fusion crossover or unknown arm")
    prices = {}
    for i, slot in enumerate(projection.slots("guard_1280")):
        key = slot["key"]
        arm = overrides.get(key, default)
        ns = [r.durations[i] for r in rows if arm is None or r.arm == arm]
        value = median(ns) if margin is None else max(ns) + margin
        prices.setdefault(key, []).append(value)
    return prices


def measured(arm="packed", *, guard=False):
    """Two opposite registration orders. No launch credit or speculative reads."""
    captures = ("poll", "poll_reverse") if arm in ("plain", "guarded") else ("packed", "inverted")
    prices = _crossover(captures, arm, {}, 1280 if guard else None)
    return {
        "receipt_ns": prices,
        "lead_ns": 3008,
        "ffn_lead_ns": 3008,
        "ddr_gbps": 12,
        "fpga_ns": cal.fpga_prices(memory=False),
    }


def training_prices(ffn="plain", vocab="dual", *, guard=False):
    """Pool unchanged sites. Use the matching arm for each altered group."""
    source = {"ffn_pair": ffn, "vocab_pick": vocab}
    return _crossover(("dual", "dual_reverse"), None, source, 1280 if guard else None)


def pair_prices(gdn="challenge", sparse="challenge", *, margin=None):
    """For a tested combination, keep every site from its own trials."""
    source = {"gdn_project": gdn, "sparse_project": sparse}
    return _crossover(
        ("challenge", "challenge_reverse"), gdn if gdn == sparse else None, source, margin
    )


def adaptive_prices(*, margin=None, fixture=None):
    """Post-test model only. Never use these prices to recreate the frozen holdout.

    By default take the slower of the two fixture statistics at each
    position. Select a fixture explicitly for within-workload changes.
    """
    if fixture not in (None, "tied", "dense"):
        raise ValueError("unknown selector input")
    if margin is not None and (type(margin) is not int or margin < 0):
        raise ValueError("nonnegative integer margin required")
    rows = list(trials("adaptive"))
    arms = ("tied", "dense") if fixture is None else (fixture,)
    columns = [[r.durations for r in rows if r.arm == arm] for arm in arms]
    if any(len(data) != 100 for data in columns):
        raise ValueError("incomplete adaptive trials")
    prices = {}
    for i, slot in enumerate(projection.slots("guard_1280")):
        values = ([trial[i] for trial in data] for data in columns)
        ns = max(median(v) if margin is None else max(v) + margin for v in values)
        prices.setdefault(slot["key"], []).append(ns)
    return prices


def design(prices, lanes, rows, scans, split):
    """A complete model with no launch credit, resident worker or partial GPU publication."""
    costs = cal.fpga_prices(memory=False)
    if scans == 8:
        # 32 serial logits per bank, three pairwise top-8 merges with four
        # compare stages each. Keep the measured non-scan remainder.
        costs["Top 8 and softmax"] += 5 * (32 + 3 * 4 - 256)
    elif scans != 1:
        raise ValueError("only one or eight scans supported")
    return {
        "receipt_ns": prices,
        "lead_ns": 3008,
        "ffn_lead_ns": 3008,
        "ddr_gbps": 12,
        "fpga_ns": costs,
        "mixer": asdict(Mixer(lanes, rows, split)),
    }


SIMULATIONS = {
    "preposted": {"fuse": ()},
    "gdn": {"fuse": ("gdn_project",)},
    "gdn_sparse": {"fuse": ("gdn_project", "sparse_project")},
    "best_fusion": {},
    "mixed": {"resident_sparse": True},
    "down_first": {"down_first": True},
    "hybrid_down": {"resident_sparse": True, "down_first": True},
}
EXPERIMENTS = {
    "control": ("control", False),
    "packed": ("packed", False),
    "control_guard": ("control", True),
    "packed_guard": ("packed", True),
    "plain": ("plain", False),
    "guarded": ("guarded", False),
    "plain_guard": ("plain", True),
}


DESIGNS = {
    # Original fabric, parallel top, lane sharing, and an expanded lane budget.
    "original": (512, 768, 1, False),
    "retiled": (512, 704, 8, True),
    "joined": (768, 608, 8, True),
    "joined_guard": (768, 608, 8, True),
    "expanded": (832, 608, 8, True),
    "fast": (512, 768, 1, False),
    "fast_guard": (768, 608, 8, True),
    "fast_shared": (768, 608, 8, True),
    "fast_expanded": (832, 608, 8, True),
    "adaptive": (768, 608, 8, True),
    "adaptive_guard": (768, 608, 8, True),
}


def configuration(name):
    if name in ("adaptive", "adaptive_guard"):
        return design(
            adaptive_prices(margin=1280 if name == "adaptive_guard" else None), *DESIGNS[name]
        )
    if name.startswith("fast") and name in DESIGNS:
        return design(pair_prices(margin=1280 if name == "fast_guard" else None), *DESIGNS[name])
    if name in DESIGNS:
        return design(training_prices(guard=name == "joined_guard"), *DESIGNS[name])
    if name in SIMULATIONS:
        return simulated(**SIMULATIONS[name])
    arm, guard = EXPERIMENTS[name]
    return measured(arm, guard=guard)


def schedule_for(capture, arm):
    """Return the frozen trial schedule. The archive offsets were tested with split GDN and FFN."""
    if capture in ("dense", "adaptive"):
        return "fast_guard"
    if capture in ("challenge", "challenge_reverse"):
        return "joined_guard"
    if capture in ("plain", "joined", "fast"):
        return arm
    if capture in ("chat", "hybrid"):
        return "best_fusion" if capture == "chat" else "hybrid_down"
    if capture in ("retime", "safe"):
        return arm + ("_guard" if capture == "safe" else "")
    return "guard_1280"


def probes():
    """Reduce isolated device pairs and mapped host word controls separately."""
    data = defaultdict(list)
    with (cal.HERE / "fusion_probes.csv").open() as f:
        for r in csv.DictReader(f):
            data[r["probe"]].append(
                (int(r["reference_ns"]), int(r["candidate_ns"]), int(r["local_loop_ns"] or 0))
            )
    result = {}
    for name, rows in data.items():
        ref, candidate, local = map(median, zip(*rows, strict=True))
        summary = {
            "pairs": len(rows),
            "reference_ns": ref,
            "candidate_ns": candidate,
            "paired_delta_ns": median(b - a for a, b, _ in rows),
        }
        if name == "handoff":
            summary.update(local_loop_ns=local, per_edge_ns=(candidate - min(ref, local)) / 5)
        result[name] = summary
    return result


def transfer(*, arm="guarded", gdn=False, ffn=False, sparse_workers=False, credit_ns=0):
    """Hypothetical transfer of isolated pair deltas to the measured packed chain.

    A group already includes one local transition where the pair is
    replaced. A paired delta accounts for that transition exactly once.
    The cooperative FFN and worker remap were tested with input guards.
    Only the guarded variant permits a modeled prepost credit.
    """
    if arm not in ("plain", "guarded") or (arm == "plain" and (ffn or sparse_workers or credit_ns)):
        raise ValueError("guarded measurements required for these options")
    if not 0 <= credit_ns <= ARM_NS:
        raise ValueError("invalid launch credit")
    p = measured(arm)
    evidence = probes()
    prices = p["receipt_ns"]
    if gdn:
        delta = evidence["gdn"]["paired_delta_ns"]
        prices["gdn_project"] = [t + delta for t in prices["gdn_project"]]
    if ffn:
        delta = evidence["ffn"]["paired_delta_ns"]
        prices["ffn_pair"] = [t + delta for t in prices["ffn_pair"]]
    if sparse_workers:
        # Same sparse arithmetic in both arms. The whole remapped chain
        # was timed with normal launches. Replace the five transitions
        # using the study's graph proxy, not a second body adjustment.
        idx = [
            i for i, s in enumerate(projection.slots("guard_1280")) if s["key"] == "sparse_project"
        ]
        rows = list(trials("remap"))
        shift = 5 * (evidence["handoff"]["per_edge_ns"] - GRAPH_NS)
        for j, i in enumerate(idx):
            remap = median(r.durations[i] for r in rows if r.arm == "remap")
            ref = median(r.durations[i] for r in rows if r.arm == "guarded")
            prices["sparse_project"][j] += remap - ref + shift
    if credit_ns:
        p["prepost_ns"] = ARM_NS
        for key in CORE:
            prices[key] = [t - credit_ns for t in prices[key]]
    return p


HOLDOUTS = {
    "adaptive_tied": ("adaptive", "tied"),
    "adaptive_dense": ("adaptive", "dense"),
    "dense_plain": ("dense", "plain"),
    "dense_vote": ("dense", "vote"),
    "fast_guard": ("fast", "fast_guard"),
    "fast": ("fast", "fast"),
    "joined": ("joined", "joined"),
    "joined_guard": ("joined", "joined_guard"),
    "plain": ("plain", "plain"),
    "plain_guard": ("plain", "plain_guard"),
    "packed": ("retime", "packed"),
    "packed_guard": ("safe", "packed"),
    "control": ("retime", "control"),
    "control_guard": ("safe", "control"),
}


def timetable():
    """One row per actual holdout window. Use a signed minimum margin."""
    for profile, (capture, arm) in HOLDOUTS.items():
        calendar = schedule_for(capture, arm)
        plan = cal.replay(**configuration(calendar))
        events = [e for e in plan.events if e.kind == "GPU"]
        sample = [r.durations for r in trials(capture) if r.arm == arm]
        for i, (e, w, values) in enumerate(
            zip(events, windows(plan), zip(*sample, strict=True), strict=True)
        ):
            budget = w["deadline_ns"] - w["release_ns"]
            yield {
                "profile": profile,
                "calendar": calendar,
                "period_ns": plan.period_ns,
                "group": i,
                "site": e.site,
                **w,
                "budget_ns": budget,
                "trials": len(values),
                "median_ns": median(values),
                "worst_ns": max(values),
                "min_margin_ns": budget - max(values),
                "late": sum(x > budget for x in values),
            }


def recover(row, reference):
    """Replay a recorded service vector with no GPU release before the reference.

    This is a counterfactual propagation of delays. Earlier completions may
    absorb a slip. Every changed packet and memory event is rescheduled.
    """
    params = configuration(reference)
    return _recover(row, params, windows(cal.replay(**params)))


def _recover(row, params, planned):
    prices = {}
    for slot, duration in zip(planned, row.durations, strict=True):
        # A start on a 16 ns tick takes at most 4 ns to reach the 6 ns grid.
        prices.setdefault(slot["key"], []).append(duration + 4)
    floors = [slot["start_ns"] for slot in planned]
    return cal.replay(**(params | {"receipt_ns": prices, "gpu_floors_ns": floors}))


def recovery(reference="joined", capture="joined"):
    """Keep trial correlations. Every value below is MODEL, including the peak."""
    params = configuration(reference)
    planned = windows(cal.replay(**params))
    totals = defaultdict(list)
    for row in trials(capture):
        totals[row.arm].append(_recover(row, params, planned).period_ns)
    return {
        arm: {
            "trials": len(v),
            "under_3800us": sum(t < 3_800_000 for t in v),
            "median_ns": median(v),
            "p95_nearest_rank_ns": sorted(v)[(95 * len(v) - 1) // 100],
            "worst_ns": max(v),
        }
        for arm, v in totals.items()
    }


def report():
    schedules = {
        name: cal.replay(**configuration(name)) for name in (*SIMULATIONS, *EXPERIMENTS, *DESIGNS)
    }
    schedules["guard_1280"] = cal.run("guard_1280")
    captures = {}
    rows = list(trials())
    for capture, arm in sorted({(r.capture, r.arm) for r in rows}):
        name = schedule_for(capture, arm)
        subset = [r for r in rows if r.capture == capture and r.arm == arm]
        result = matched.deadline_summary(subset, name, windows(schedules[name]))
        captures.setdefault(capture, {})[arm] = result
    return {
        "model_period_ns": {k: v.period_ns for k, v in schedules.items()},
        "measured_gpu": captures,
        "isolated_probes": probes(),
        "hypothetical_transfers_ns": {
            name: cal.replay(**transfer(**options)).period_ns
            for name, options in {
                "plain_gdn": {"arm": "plain", "gdn": True},
                "guarded_gdn": {"gdn": True},
                "guarded_ffn": {"ffn": True},
                "guarded_sparse_workers": {"sparse_workers": True},
                "guarded_all": {"gdn": True, "ffn": True, "sparse_workers": True},
                "guarded_all_full_credit": {
                    "gdn": True,
                    "ffn": True,
                    "sparse_workers": True,
                    "credit_ns": ARM_NS,
                },
            }.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", choices=(*SIMULATIONS, *EXPERIMENTS, *DESIGNS), default="fast_guard"
    )
    parser.add_argument("--out", type=Path, default=Path("build/fusion"))
    parser.add_argument("--report", action="store_true")
    parser.add_argument(
        "--recover", choices=DESIGNS, help="Replay the joined trials with slip recovery"
    )
    parser.add_argument("--flight-ns", type=int, default=1030)
    parser.add_argument("--timetable", type=Path, help="Write all GPU holdout windows as CSV")
    args = parser.parse_args()
    if args.timetable:
        rows = list(timetable())
        with args.timetable.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        return
    if args.recover:
        print(json.dumps(recovery(args.recover), indent=2))
        return
    if args.report:
        print(json.dumps(report(), indent=2))
        return
    params = configuration(args.profile)
    params["flight_ns"] = args.flight_ns
    summary = cal.export(args.out, args.profile, params)
    print(f"{summary['status']} | {args.profile} | {summary['period_ns']} ns | {args.out}")


if __name__ == "__main__":
    main()
