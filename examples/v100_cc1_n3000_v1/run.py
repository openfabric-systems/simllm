"""Reoptimize eight-rank placement and export a relative event calendar."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from examples.v100_cc1_tpot_v1.prices import Dispatch
from simllm.compute.stage_overlap import (
    SelectiveStageDescriptor,
    simulate_selective_stage_resequenced_queue,
)

from .fabric import refill_gbps
from .model import LAYER_NS, NATIVE, SLOT_NS, TICK, Config, solve

CASES = {
    "gpu": {"mixer": False, "router": False},
    "route": {"mixer": False},
    "low_dec": {},
    "packed": {"lanes": 256, "packed": True},
    "lean": {"lanes": 1024, "mhz": 250},
}


def replay(c: Config, **options):
    sections = solve(c, **options)
    events = []
    loads = []
    stages = []
    t = work = 0
    counts = {"gpu_entries": 0, "ordered": 0, "local": 0, "wire_windows": 0}
    times = {"gpu": 0, "release": 0, "wire": 0, "fpga": 0, "io": 0, "wait": 0, "hidden": 0}
    for section in sections:
        begin = t
        need = None
        for e in section.events:
            if e.kind == "fpga" and e.name in ("rms", "logits") and need is None:
                need = t
            if e.kind == "wire":
                counts["wire_windows"] += 1
                stages.append(
                    SelectiveStageDescriptor(
                        stage_subcohort_count=1,
                        collective_ops_per_subcohort=1,
                        pre_collective_compute_ps=work * 16000,
                        collective_wire_ps=e.ticks * 16000,
                        overlap_local_compute_ps=e.parallel * 16000,
                    )
                )
                work = 0
            else:
                work += e.elapsed
            if e.kind == "gpu":
                ordered = bool(events and events[-1]["kind"] != "gpu")
                counts["ordered"] += int(ordered)
                counts["gpu_entries"] += e.entries
                counts["local"] += e.entries - int(ordered or not events)
            if e.parallel:
                counts["gpu_entries"] += 1
                counts["local"] += 1
                times["hidden"] += min(e.ticks, e.parallel)
                times["gpu"] += e.parallel - c.dispatch.local
                times["release"] += c.dispatch.local
            times[e.kind] += e.ticks
            times["release"] += e.release
            events.append(
                {
                    "site": section.site,
                    "kind": e.kind,
                    "key": e.name,
                    "start": t,
                    "end": t + e.elapsed,
                    "release": e.release,
                    "duration": e.ticks,
                    "parallel_normalize": e.parallel,
                    "bytes": e.payload,
                    "entries": e.entries,
                }
            )
            t += e.elapsed
        if section.weights:
            if need is None or begin + section.load_ticks > need:
                raise ValueError("late weight refill")
            setup = c.cycles(16)
            loads.append(
                {
                    "site": section.site,
                    "begin": begin,
                    "end": begin + section.load_ticks,
                    "need": need,
                    "retire": t,
                    "bytes": section.weights,
                    "ddr_a_bytes": section.weights // 2,
                    "ddr_b_bytes": section.weights // 2,
                    "required_gbps": refill_gbps(section.weights, need - begin, setup_ticks=setup),
                }
            )
    stages.append(
        SelectiveStageDescriptor(
            stage_subcohort_count=1,
            collective_ops_per_subcohort=0,
            pre_collective_compute_ps=work * 16000,
            collective_wire_ps=0,
            overlap_local_compute_ps=0,
        )
    )
    result = simulate_selective_stage_resequenced_queue(tuple(stages), max_subcohorts=1)
    if (
        result.total_period_ps != t * 16000
        or not result.fits_reserve_table
        or t != sum(times.values()) - 2 * times["hidden"]
        or result.hidden_collective_ps != times["hidden"] * 16000
    ):
        raise ValueError("selective-stage queue disagrees with the release calendar")
    summary = dict(
        period_ns=t * TICK,
        **counts,
        mixers=sum(s.mixer for s in sections),
        routers=sum(s.router for s in sections),
        weight_bytes=sum(s.weights for s in sections),
        peak_refill_gbps=max((p["required_gbps"] for p in loads), default=0),
        components_ns={k: n * TICK for k, n in times.items()},
        capacity=asdict(c.budget),
        screen=(
            "over_75_percent"
            if min(asdict(c.budget.margin75).values()) < 0
            else "partial_counts_only"
        ),
        integrated_fit="unverified",
        config=asdict(c),
        options=options,
    )
    return summary, events, loads


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--case", choices=CASES, action="append")
    p.add_argument(
        "--graph", type=Path, help="JSON with kernel overrides (ns) and replacement fragments"
    )
    p.add_argument("--ddr-gbps", type=float, default=24)
    p.add_argument("--pcie-gbps", type=float, default=6)
    p.add_argument("--flight-ns", type=int, default=1030)
    p.add_argument(
        "--parallel-ports", action="store_true", help="Use four simultaneous unpadded launches"
    )
    p.add_argument(
        "--archive", action="store_true", help="Use the original pair prices and parallel ports"
    )
    p.add_argument("--issue-gap", type=int, default=1, help="Non-payload issue cycles per cell")
    p.add_argument(
        "--conversion-stages",
        type=int,
        default=9,
        help="Assumed read-side decoder cycles per matrix in packed mode",
    )
    p.add_argument("--mhz", type=float)
    p.add_argument("--decoders", type=int, default=128)
    p.add_argument("--local-ns", type=int, default=NATIVE.local * TICK)
    p.add_argument("--ordered-ns", type=int, default=NATIVE.ordered * TICK)
    p.add_argument(
        "--ffn-ns", type=int, help="FFN pair including native ordered and internal launches"
    )
    p.add_argument(
        "--ffn-by-layer",
        action="store_true",
        help="Use the 40 measured layer medians for this allocation pattern",
    )
    args = p.parse_args()
    if sum((args.archive, args.ffn_by_layer, args.ffn_ns is not None)) > 1:
        p.error("choose one FFN source")
    if min(args.local_ns, args.ordered_ns) < 0:
        p.error("negative dispatch time")
    graph = json.loads(args.graph.read_text()) if args.graph else {}
    if (args.ffn_by_layer or args.ffn_ns is not None) and "ffn" in graph.get("fragments", {}):
        p.error("an explicit FFN fragment replaces pair pricing")
    output = {}
    args.out.mkdir(exist_ok=True, parents=True)
    selected = args.case or [name for name in CASES if name != "packed"]
    if "packed" in selected and args.archive:
        p.error("packed is an additional design study")
    for case in selected:
        values = CASES[case].copy()
        if args.mhz is not None:
            values["mhz"] = args.mhz
        dispatch = Dispatch(NATIVE.first, (args.ordered_ns + 15) // 16, (args.local_ns + 15) // 16)
        pair = SLOT_NS if args.ffn_ns is None else args.ffn_ns
        if args.ffn_by_layer:
            pair = LAYER_NS
        c = Config(
            **values,
            delivered=args.ddr_gbps,
            bridge=args.pcie_gbps,
            flight_ns=args.flight_ns,
            scalar=not (args.archive or args.parallel_ports),
            ffn_ns=None if args.archive else pair,
            dispatch=dispatch,
            decoders=args.decoders,
            issue_gap=args.issue_gap,
            conversion_stages=args.conversion_stages,
        )
        row, events, loads = replay(c, **graph)
        output[case] = row
        print(
            case,
            row["period_ns"],
            "ns",
            row["mixers"],
            "mixers",
            row["routers"],
            "routers",
            "remaining under 75%",
            row["capacity"]["margin75"],
        )
        for key, rows in (("events", events), ("loads", loads)):
            with (args.out / f"{case}_{key}.csv").open("w", newline="") as f:
                if rows:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
    (args.out / "results.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
