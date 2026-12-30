"""Fit one-token queued V100 and FPGA timings and evaluate disjoint holdouts."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np

from simllm.compute import (
    KernelSpec,
    RooflineProvider,
    StageDescriptor,
    simulate_stage_resequenced_queue,
)
from simllm.compute.v100_timing import V100TimingProvider
from simllm.compute.volta import V100_PCIE_FP16

HERE = Path(__file__).resolve().parent
OUTPUTS = (33, 65, 97, 129, 193, 257, 385, 513)
WIDTHS = (512, 1024, 1536, 2048, 2560, 3072, 4096)
KEYS = (256, 512, 768, 1024, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 8192)
GROUPS = (1, 2, 3, 4, 6, 8)
FAMILIES = ("project", "score", "transfer", "launch")


def rows(name):
    with (HERE / f"{name}.csv").open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def observations():
    """Tables of per-device medians, in integer picoseconds."""
    data = {family: {} for family in FAMILIES}

    def insert(family, point, device, row, count):
        bucket = data[family].setdefault(point, {})
        value = round(1000 * float(row["p50_ns"]))
        if value <= 0 or device in bucket or int(row["samples"]) != count:
            raise ValueError(f"invalid {family} observation for {point} on {device}")
        bucket[device] = value

    for r in rows("shapes"):
        family = r["family"]
        if family == "noop":
            continue
        k = int(r["k"])
        point = (int(r["outputs"]), k) if family == "project" else k
        insert(family, point, int(r["device"]), r, 100)
    for r in rows("fabric"):
        groups = int(r["groups"])
        insert("transfer", groups, int(r["peer"]), r, 24 if groups in (3, 6) else 36)
    # Keep the paired GPU deltas. Signed host differences and single-marker
    # zero spans stay outside the price list.
    metrics = {
        "gpu",
        "wall",
        "host",
        "terminal",
        "gap_mean",
        "gpu_delta",
        "terminal_delta",
        "release_push",
        "push_sent",
        "sent_tag",
        "first_sent_tag",
        "sent_entry_est",
        "bracket",
    }
    for source in ("native", "driver"):
        for r in rows(source):
            mode, n, metric = r["mode"], int(r["n"]), r["metric"]
            if mode == "idle" and metric in ("gpu", "terminal"):
                continue
            if metric in metrics and (metric != "gpu" or n > 1):
                name = f"{source}_{mode}_{n}_{metric}"
                count = (
                    12800
                    if metric in {"release_push", "push_sent", "sent_tag", "sent_entry_est"}
                    else 200
                )
                insert("launch", name, int(r["device"]), r, count)
    for family, points in zip(FAMILIES[:3], (product(OUTPUTS, WIDTHS), KEYS, GROUPS), strict=True):
        if set(data[family]) != set(points):
            raise ValueError(f"incomplete {family} grid")
    for family, table in data.items():
        expected = set(range(1 if family == "transfer" else 0, 8))
        if not table or any(set(v) != expected for v in table.values()):
            raise ValueError(f"incomplete {family} device coverage")
    return data


def withheld(family, x):
    if family == "project":
        return x[0] in (97, 193) or x[1] in (1536, 2560)
    if family == "score":
        return x in (768, 2560, 5120)
    return family == "transfer" and x in (3, 6)


def fit(data, *, full=False, uncertainty=None):
    tables = {}
    for family, points in data.items():
        tables[family] = {
            x: round(median(v for i, v in devices.items() if full or i < 6))
            for x, devices in points.items()
            if full or not withheld(family, x)
        }
    model = V100TimingProvider(
        projection_ps=tables["project"],
        score_ps=tables["score"],
        transfer_ps=tables["transfer"],
        launch_ps=tables["launch"],
        uncertainty=uncertainty or dict.fromkeys(FAMILIES, 0.0),
    )
    return model, tables


def floor_ps(family, x):
    # Each distinct FP16 operand once, then the FP32 output store.
    if family == "project":
        n, k = x
        spec = KernelSpec("project", 2 * n * k, 2 * (n + 1) * k + 4 * n)
    else:
        spec = KernelSpec("score", 2 * 4 * x * 128, 2 * (x + 4) * 128 + 4 * x)
    return RooflineProvider(efficiency=1.0).estimate(spec, V100_PCIE_FP16).duration_ps


def nearest(table, x):
    # Cartesian grid, independent closest coordinate, ties to smaller knots.
    if isinstance(x, int):
        return table[min(table, key=lambda k: (abs(k - x), k))]
    point = tuple(
        min({k[i] for k in table}, key=lambda z: (abs(z - c), z)) for i, c in enumerate(x)
    )
    return table[point]


def summarize(values):
    return {
        "n": len(values),
        "p50": round(median(values), 7),
        "p95": round(float(np.percentile(values, 95)), 7),
        "max": round(max(values), 7),
    }


def evaluate(data):
    model, tables = fit(data)
    queries = {
        "project": lambda x: model.projection(*x),
        "score": model.score,
        "transfer": model.transfer,
        "launch": model.launch,
    }
    errors = defaultdict(list)
    for family, points in data.items():
        for x, devices in points.items():
            unseen = withheld(family, x)
            estimate = queries[family](x)
            if (estimate.bound == "interpolated") != unseen:
                raise AssertionError((family, x, estimate))
            predictions = {"model": estimate.duration_ps}
            if family != "launch":
                predictions["nearest"] = nearest(tables[family], x)
            if family in ("project", "score"):
                predictions["peak"] = floor_ps(family, x)
            for i, actual in devices.items():
                if not unseen and i < 6:
                    continue
                split = "both" if i >= 6 and unseen else "device" if i >= 6 else "shape"
                for source, predicted in predictions.items():
                    error = abs(predicted / actual - 1)
                    errors[family, split, source].append(error)
                    errors[family, "all", source].append(error)
                    if unseen:
                        errors[family, "unseen", source].append(error)
    report = {
        f"{family}.{split}.{source}": summarize(values)
        for (family, split, source), values in sorted(errors.items())
    }
    return report


def explore(model, outputs, width, keys, groups):
    """Run a queue with one transfer per window under both overlap choices."""
    wire = model.transfer(groups)
    project = model.projection(outputs, width)
    score = model.score(keys)
    costs = [project.duration_ps] * 40 + [score.duration_ps] * 10
    result = {
        name: {"ps": value.duration_ps, "source": value.bound}
        for name, value in (("project", project), ("score", score), ("transfer", wire))
    }
    for overlap in (False, True):
        stages = tuple(
            StageDescriptor(
                pre_collective_compute_ps=0 if overlap else cost,
                overlap_local_compute_ps=cost if overlap else 0,
                collective_wire_ps=wire.duration_ps,
            )
            for cost in costs
        )
        elapsed = simulate_stage_resequenced_queue(stages)[0]
        expected = sum((max if overlap else sum)((v, wire.duration_ps)) for v in costs)
        if elapsed != expected:
            raise AssertionError((elapsed, expected))
        result["concurrent_ps" if overlap else "serial_ps"] = elapsed
    return result


def fusion_sensitivity(model, backend, exposed, extra_work_ps=5_440_000):
    """Compare ten avoided launches with a caller-specified cost of fusion.

    Use only on a schedule whose compute prices exclude dispatch. The
    companion window sweep already includes its execution overhead.
    """
    if not 0 <= exposed <= 1 or extra_work_ps < 0:
        raise ValueError("expected an exposed fraction in [0,1] and nonnegative extra work")
    prefix = "native_long" if backend == "native" else f"driver_{backend}"
    delta = model.launch(f"{prefix}_462_gpu_delta").duration_ps
    saving = round(exposed * delta) - extra_work_ps
    return {
        "backend": backend,
        "ten_marker_delta_ps": delta,
        "exposed_fraction": exposed,
        "extra_work_ps": extra_work_ps,
        "break_even_fraction": extra_work_ps / delta,
        "fusion_saving_ps": saving,
        "choice": "fused" if saving > 0 else "separate" if saving < 0 else "tie",
    }


def marker_diagnostic(data):
    """Additional interpolation check, separate from the frozen device split."""
    reduced = dict(data)
    reduced["launch"] = {
        key: rows
        for key, rows in data["launch"].items()
        if not key.startswith(
            ("driver_graph_128_", "driver_graph_256_", "driver_stream_128_", "driver_stream_256_")
        )
    }
    model, _ = fit(reduced)
    report = {}
    for metric in ("gpu", "host", "wall"):
        values = []
        for backend, n in product(("graph", "stream"), (128, 256)):
            estimate = model.marker_train(backend, n, metric)
            if estimate.bound != "interpolated":
                raise AssertionError("unexpected marker knot")
            truth = data["launch"][f"driver_{backend}_{n}_{metric}"]
            values.extend(abs(estimate.duration_ps / v - 1) for v in truth.values())
        report[f"marker.unseen.{metric}"] = summarize(values)
    return report


def calibrated():
    data = observations()
    report = evaluate(data)
    report.update(marker_diagnostic(data))
    uncertainty = {f: report[f"{f}.all.model"]["p95"] for f in FAMILIES}
    return fit(data, full=True, uncertainty=uncertainty)[0], report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="save the refit profile and holdout summary")
    parser.add_argument("--outputs", type=int, default=161)
    parser.add_argument("--width", type=int, default=1792)
    parser.add_argument("--keys", type=int, default=3584)
    parser.add_argument("--groups", type=int, default=5)
    parser.add_argument(
        "--exposed", type=float, default=1.0, help="marker cost left on the critical path"
    )
    parser.add_argument(
        "--backend",
        choices=("native", "stream", "graph", "graph_wait", "graph_wait_publish"),
        default="native",
    )
    parser.add_argument("--extra-work-ps", type=int, default=5_440_000)
    args = parser.parse_args()
    model, report = calibrated()
    if args.write:
        args.write.mkdir(parents=True, exist_ok=True)
        model.save(args.write / "profile.json")
        (args.write / "holdout.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
    print(
        json.dumps(
            {
                "window_replay": explore(model, args.outputs, args.width, args.keys, args.groups),
                "separate_sensitivity": fusion_sensitivity(
                    model, args.backend, args.exposed, args.extra_work_ps
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
