"""Replay the measured V100 staging profiles or the source simulation."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from .staging import replay

HERE = Path(__file__).parent
DATA = json.loads((HERE / "staging_receipts.json").read_text())
PROFILES = ("archive", "model", "holdout_bulk", "transition", *DATA["receipt_ns"])


def configuration(profile="spaced"):
    """Return independent keyword arguments suitable for editing before replay."""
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


def parameters(profile="spaced", **overrides):
    """Patch individual labels. A null price drops the label, e.g. before fusion."""
    params = configuration(profile)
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


def run(profile="spaced", **overrides):
    """Apply explicit parameters and price updates to a fresh profile."""
    return replay(**parameters(profile, **overrides))


def sensitivity(profile="spaced"):
    """Period savings in ns from shortening one GPU service group by 10%."""
    params = configuration(profile)
    base = replay(**params).period_ns
    result = {}
    for key, values in params.get("receipt_ns", {}).items():
        timing = [v * 0.9 for v in values]
        result[key] = base - run(profile, receipt_ns={key: timing}).period_ns
    return dict(sorted(result.items(), key=lambda item: -item[1]))


def compare():
    """Change one assumption at a time for the 91-group acquisition."""
    cases = {
        "archive": configuration("archive"),
        "model_bulk": {},
        "observed_offsets": configuration("scheduled"),
        "spaced": configuration(),
        "transition": configuration("transition"),
        "transition_no_local": configuration("transition") | {"local_ns": 0},
        "holdout_bulk": configuration("holdout_bulk"),
        "spaced_no_lead": configuration() | {"lead_ns": 0},
        "spaced_stream": configuration() | {"stream": True},
        "spaced_ddr_10": configuration() | {"ddr_gbps": 10},
        "spaced_ddr_9": configuration() | {"ddr_gbps": 9},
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
    parser.add_argument("--profile", choices=PROFILES, default="spaced")
    parser.add_argument("--out", type=Path, default=Path("build/staging"))
    parser.add_argument("--overrides", type=Path, help="JSON object of replay keyword arguments")
    parser.add_argument("--lead-ns", type=int)
    parser.add_argument("--ddr-gbps", type=float)
    parser.add_argument("--stream", action=argparse.BooleanOptionalAction)
    parser.add_argument("--compare", action="store_true", help="Print the fixed period sweep in ns")
    parser.add_argument(
        "--sensitivity", action="store_true", help="Print period savings for 10% faster GPU groups"
    )
    args = parser.parse_args()
    if args.sensitivity:
        print(json.dumps(sensitivity(args.profile), indent=2))
        return
    if args.compare:
        print(json.dumps(compare(), indent=2))
        return
    changes = json.loads(args.overrides.read_text()) if args.overrides else {}
    params = parameters(args.profile, **changes)
    for name in ("lead_ns", "ddr_gbps", "stream"):
        if (value := getattr(args, name)) is not None:
            params[name] = value
    summary = export(args.out, args.profile, params)
    print(f"{summary['status']} | {args.profile} | {summary['period_ns']} ns | {args.out}")


if __name__ == "__main__":
    main()
