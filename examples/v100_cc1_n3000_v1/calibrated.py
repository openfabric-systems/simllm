"""Replay the measured V100 staging profiles or the source simulation."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from math import ceil
from pathlib import Path

from . import projection
from .staging import replay

HERE = Path(__file__).parent
DATA = json.loads((HERE / "staging_receipts.json").read_text())
BOARD = json.loads((HERE / "fpga_receipts.json").read_text())
TAILS = json.loads((HERE / "staging_tail_ns.json").read_text())
BOARD_PROFILES = (*TAILS, "board", "board12", "concurrent", "board_max", "board_bulk")
PROFILES = (
    "archive",
    "model",
    "holdout_bulk",
    "transition",
    *BOARD_PROFILES,
    *DATA["receipt_ns"],
    *projection.PROFILES,
    "guard_218",
    "peak_218",
)


def fpga_prices(capture=BOARD, *, statistic="median", memory=True, concurrent=False):
    """Map raw N3000 cycle statistics to service ns. Each cost includes its setup."""

    def ns(key):
        return capture["cycles"][key][statistic] * 1000 / capture["clock_mhz"]

    costs = {"router_project": ns("router"), "Top 8 and softmax": ns("top")}
    if memory:
        down = ns("down_load")
        if concurrent:
            # Sites 2 and 3 have no early transfer into a running FPGA mixer.
            # Sites 4, 6, ... 78 are the other 38 even-numbered sites.
            down = [down, down] + [ns("down_overlap_load"), down] * 38
        costs.update(
            {
                "Load weights": ns("project_load"),
                "Router weights": ns("project_load"),
                "Norm, gate, down": down,
                "Up weights": ns("up_load"),
            }
        )
    return costs


def configuration(profile="board"):
    """Return independent keyword arguments suitable for editing before replay."""
    if profile in projection.PROFILES:
        return {
            "lead_ns": 0,
            "ddr_gbps": 12,
            "fpga_ns": fpga_prices(memory=False),
            "receipt_ns": projection.prices(profile),
        }
    if profile in ("guard_218", "peak_218"):
        params = parameters("board_peak", ddr_gbps=12, lead_ns=0)
        if profile == "guard_218":
            for key, values in params["receipt_ns"].items():
                params["receipt_ns"][key] = [x + projection.MARGIN_NS for x in values]
        return params
    if profile in TAILS:
        prices = {k: list(v) for k, v in TAILS[profile].items()}
        return configuration("board_max") | {"receipt_ns": prices}
    if profile in BOARD_PROFILES:
        prices = fpga_prices(
            statistic="maximum" if profile == "board_max" else "median",
            memory=profile != "board12",
            concurrent=profile == "concurrent",
        )
        gpu = "holdout_bulk" if profile == "board_bulk" else "transition"
        return configuration(gpu) | {"fpga_ns": prices}
    if profile == "archive":
        return {"release_ns": 1936, "stream": True}
    if profile == "model":
        return {}
    if profile == "transition":
        # Only the 40 unmeasured output projections still have a local launch.
        ns = int(DATA["controls_ns"]["second_entry_ns"]["p50"])
        return configuration("spaced") | {"local_ns": ns}
    if profile == "holdout_bulk":
        prices = configuration("spaced")["receipt_ns"]
        for key in ("gdn", "sparse"):
            del prices[key]
            alt = key + "_project"
            prices[alt] = list(DATA["receipt_ns"]["bulk"][alt])
        return {"receipt_ns": prices}
    return {"receipt_ns": {k: list(v) for k, v in DATA["receipt_ns"][profile].items()}}


def parameters(profile="board", **overrides):
    """Patch individual labels. A null price drops the label, e.g. before fusion."""
    params = configuration(profile)
    if "ddr_gbps" in overrides and profile in BOARD_PROFILES:
        # An explicit bandwidth requests a rate sweep while keeping the router.
        params["fpga_ns"] = fpga_prices(
            statistic="maximum" if profile == "board_max" or profile in TAILS else "median",
            memory=False,
        )
    for key, value in overrides.items():
        if key in ("fpga_ns", "gpu_ns", "receipt_ns") and isinstance(value, dict):
            prices = params.setdefault(key, {})
            for name, price in value.items():
                if price is None:
                    del prices[name]
                else:
                    prices[name] = price
        else:
            params[key] = value
    return params


def run(profile="board", **overrides):
    """Apply explicit parameters and price updates to a fresh profile."""
    return replay(**parameters(profile, **overrides))


def sensitivity(profile="board"):
    """Period savings in ns from shortening one GPU service group by 10%."""
    params = configuration(profile)
    base = replay(**params).period_ns
    result = {}
    for key, values in params.get("receipt_ns", {}).items():
        timing = [v * 0.9 for v in values]
        result[key] = base - run(profile, receipt_ns={key: timing}).period_ns
    return dict(sorted(result.items(), key=lambda item: -item[1]))


def deadlines(capture=BOARD):
    """Compare each board sample with its slot in the archive, excluding network time."""
    archive = replay(**configuration("archive"))
    budgets = {}
    for e in archive.events:
        if e.kind == "DDR":
            name = {135168: "project_load", 180224: "down_load", 147456: "up_load"}[e.bytes]
            budget = e.end - e.start
        elif e.key == "logits":
            # A full-vector engine cannot begin work on early waves. The
            # comparison window begins when the final input is present.
            name = "router_initial" if e.site == 0 else "router"
            ready = max(
                archive.events[j].end for j in e.parents if archive.events[j].key != "router"
            )
            budget = e.end - ready
        elif e.key == "top":
            name, budget = "top", e.end - e.start
        else:
            continue
        if budgets.setdefault(name, budget * 16) != budget * 16:
            raise ValueError(f"nonuniform slot budget for {name}")
    result = {}
    new_limits = fpga_prices(capture, statistic="maximum")
    windows = {
        "project_load": "Load weights",
        "router": "router_project",
        "top": "Top 8 and softmax",
        "down_load": "Norm, gate, down",
        "up_load": "Up weights",
    }
    for name, ns in budgets.items():
        key = name.removesuffix("_initial")
        for kind in (
            [key, key.replace("_load", "_overlap_load")]
            if name in ("up_load", "down_load")
            else [key]
        ):
            stats = capture["cycles"][kind]
            values = [t * 1000 / capture["clock_mhz"] for t in stats["samples"]]
            maximum_slot = 16 * ceil(new_limits[windows[key]] / 16)
            result[name if kind == key else kind] = {
                "board_max_slot_ns": maximum_slot,
                "late_at_board_max": sum(t > maximum_slot for t in values),
                "budget_ns": ns,
                "median_ns": stats["median_ns"],
                "worst_ns": max(values),
                "late": sum(t > ns for t in values),
                "samples": len(values),
            }
    return result


def compare():
    """Change one assumption at a time for the 91-group acquisition."""
    cases = {
        "archive": configuration("archive"),
        "model_bulk": {},
        "observed_offsets": configuration("scheduled"),
        "board": configuration("board"),
        "board_no_lead": configuration("board") | {"lead_ns": 0},
        "board12": configuration("board12"),
        "board12_no_lead": configuration("board12") | {"lead_ns": 0},
        "concurrent": configuration("concurrent"),
        "board_stream": configuration("board") | {"stream": True},
        "board_bulk": configuration("board_bulk"),
        "board_max": configuration("board_max"),
        **{
            profile: configuration(profile)
            for profile in (*TAILS, "peak_218", "guard_218", *projection.PROFILES)
        },
        "spaced": configuration("spaced"),
        "transition": configuration("transition"),
        "transition_no_local": configuration("transition") | {"local_ns": 0},
        "holdout_bulk": configuration("holdout_bulk"),
        "spaced_no_lead": configuration("spaced") | {"lead_ns": 0},
        "spaced_stream": configuration("spaced") | {"stream": True},
        "spaced_ddr_10": configuration("spaced") | {"ddr_gbps": 10},
        "spaced_ddr_9": configuration("spaced") | {"ddr_gbps": 9},
    }
    return {name: replay(**params).period_ns for name, params in cases.items()}


def export(out, profile, params):
    schedule = replay(**params)
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "status": "MODEL, full token unverified",
        "profile": profile,
        "parameters": params,
        "period_ns": schedule.period_ns,
        "packets_all_ranks": 8 * len(schedule.packets),
        "events": len(schedule.events),
        "time_unit": "16 ns ticks except fields ending in _ns",
    }
    (out / "parameters.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name in ("events", "packets", "sites"):
        rows = getattr(schedule, name)
        with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=[*asdict(rows[0]), *(["source"] if name == "events" else [])]
            )
            writer.writeheader()
            for row in rows:
                d = asdict(row)
                if name == "events":
                    d["parents"] = " ".join(map(str, d["parents"]))
                    d["source"] = (
                        "receipt_ns"
                        if row.kind == "GPU" and row.key in params.get("receipt_ns", {})
                        else "fpga_ns"
                        if row.label in params.get("fpga_ns", {})
                        else "gpu_ns"
                        if row.kind == "GPU" and row.key in params.get("gpu_ns", {})
                        else "model"
                    )
                writer.writerow(d)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="board")
    parser.add_argument("--out", type=Path, default=Path("build/staging"))
    parser.add_argument("--overrides", type=Path, help="JSON object of replay keyword arguments")
    parser.add_argument("--lead-ns", type=int)
    parser.add_argument("--ddr-gbps", type=float)
    parser.add_argument("--stream", action=argparse.BooleanOptionalAction)
    parser.add_argument("--compare", action="store_true", help="Print the fixed period sweep in ns")
    parser.add_argument(
        "--sensitivity", action="store_true", help="Print period savings for 10% faster GPU groups"
    )
    parser.add_argument(
        "--deadlines", action="store_true", help="Compare board samples with the source timetable"
    )
    args = parser.parse_args()
    if args.deadlines:
        print(json.dumps(deadlines(), indent=2))
        return
    if args.sensitivity:
        print(json.dumps(sensitivity(args.profile), indent=2))
        return
    if args.compare:
        print(json.dumps(compare(), indent=2))
        return
    changes = json.loads(args.overrides.read_text()) if args.overrides else {}
    for name in ("lead_ns", "ddr_gbps", "stream"):
        if (value := getattr(args, name)) is not None:
            changes[name] = value
    params = parameters(args.profile, **changes)
    summary = export(args.out, args.profile, params)
    print(f"{summary['status']} | {args.profile} | {summary['period_ns']} ns | {args.out}")


if __name__ == "__main__":
    main()
