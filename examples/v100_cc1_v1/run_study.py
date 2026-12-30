"""Choose CC1 router and sparse layouts using measured V100 window costs."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from simllm.compute import (
    KernelSpec,
    ProfileTableProvenance,
    ProfileTableProvider,
    StageDescriptor,
    simulate_stage_resequenced_queue,
)
from simllm.compute.volta import V100_STREAM_HMMA_FP16

HERE = Path(__file__).resolve().parent
GPU = V100_STREAM_HMMA_FP16
CLOCKS = (("sm_mhz", 1005), ("memory_mhz", 877))
FIXTURES = ("dense", "striped")
PERCENTILES = (50, 95)
LAYOUTS = ("split", "fused")
OPERATIONS = (
    "empty",
    "project",
    "router_split",
    "router_fused",
    "score",
    "sparse_split",
    "sparse_fused",
    "select",
)


def _read(path: Path, axes: dict, fields: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Map CSV rows onto the complete Cartesian grid in axis order."""
    index = {tuple(map(str, key)): i for i, key in enumerate(product(*axes.values()))}
    shape = tuple(len(axis) for axis in axes.values())
    values = {name: np.empty(shape, dtype=np.int64) for name in fields}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(axes).union(fields).issubset(reader.fieldnames or ()):
            raise ValueError(f"missing columns in {path.name}")
        for row in reader:
            key = tuple(row[name] for name in axes)
            if key not in index:
                raise ValueError(f"duplicate or out-of-range key {key} in {path.name}")
            i = index.pop(key)
            for name in fields:
                values[name].flat[i] = int(row[name])
    if index:
        raise ValueError(f"missing sample {next(iter(index))} in {path.name}")
    return values


def _summary(samples: np.ndarray) -> dict:
    """Pool equal-sized groups with linear percentile interpolation."""
    p50, p95, p99 = np.percentile(samples, (50, 95, 99), method="linear")
    return {"n": samples.size, "p50_ns": float(p50), "p95_ns": float(p95), "p99_ns": float(p99)}


def kernels(data: Path, filename: str = "kernel.csv") -> dict:
    """Summarize 28-window replay means and separate single-window maxima."""
    fields = tuple(op + suffix for op in OPERATIONS for suffix in ("_ns", "_max_ns"))
    rows = _read(
        data / filename, {"fixture": FIXTURES, "device": range(8), "round": range(100)}, fields
    )
    results = {}
    for i, fixture in enumerate(FIXTURES):
        results[fixture] = {}
        for op in OPERATIONS:
            samples = rows[f"{op}_ns"][i] / 28
            maxima = rows[f"{op}_max_ns"][i]
            if np.any(samples <= 0) or np.any(maxima < samples):
                raise ValueError(f"invalid window times for {fixture} {op}")
            results[fixture][op] = {
                **_summary(samples),
                "device_p50_ns": np.median(samples, axis=1).tolist(),
                "max_ns": int(maxima.max()),
            }
        for part in ("router", "sparse"):
            saving = (rows[f"{part}_split_ns"][i] - rows[f"{part}_fused_ns"][i]) / 28
            results[fixture][part + "_saving"] = {
                **_summary(saving),
                "min_ns": float(saving.min()),
                "device_p50_ns": np.median(saving, axis=1).tolist(),
            }
    return results


def fabric(data: Path) -> dict:
    """Each observation averages opposite directions for one peer in one round."""
    rows = _read(
        data / "fabric.csv",
        {"train": range(8), "round": range(16), "peer": range(1, 8)},
        ("slot_sum_ns", "tap_sum_ns"),
    )
    result = {}
    if np.any(rows["tap_sum_ns"] <= 0) or np.any(rows["slot_sum_ns"] <= rows["tap_sum_ns"]):
        raise ValueError("invalid paired transfer times")
    rows["differential_sum_ns"] = rows["slot_sum_ns"] - rows["tap_sum_ns"]
    for name in ("slot", "tap", "differential"):
        samples = rows[f"{name}_sum_ns"] / 2
        result[name] = {
            **_summary(samples),
            "peer_p50_ns": np.median(samples, axis=(0, 1)).tolist(),
            "max_ns": float(samples.max()),
        }
    return result


def profile(measurements: dict) -> ProfileTableProvider:
    """Encode variant, fixture and percentile in the name to prevent interpolation."""
    table = {
        (f"cc1_{fixture}_{op}_p{p}", CLOCKS, GPU.name): round(
            measurements[fixture][op][f"p{p}_ns"] * 1000
        )
        for fixture, op, p in product(FIXTURES, OPERATIONS, PERCENTILES)
    }
    return ProfileTableProvider(
        table,
        provenance=ProfileTableProvenance(
            source="capture",
            version="v100_cc1_v1",
            gpu=GPU.name,
            created="2026-12-27",
            references=("kernel.csv", "fabric.csv", "expectations.md"),
        ),
    )


def _objective(router_ps: int, sparse_ps: int, wire_ps: int, concurrent: bool) -> int:
    """Simulate 40 router and 10 sparse stages and check the integer identity."""

    def stage(cost: int) -> StageDescriptor:
        return StageDescriptor(
            pre_collective_compute_ps=0 if concurrent else cost,
            overlap_local_compute_ps=cost if concurrent else 0,
            collective_wire_ps=wire_ps,
        )

    stages = (stage(router_ps),) * 40 + (stage(sparse_ps),) * 10
    elapsed = simulate_stage_resequenced_queue(stages)[0]
    if concurrent:
        expected = 40 * max(router_ps, wire_ps) + 10 * max(sparse_ps, wire_ps)
    else:
        expected = 40 * router_ps + 10 * sparse_ps + 50 * wire_ps
    if elapsed != expected:
        raise AssertionError(f"queue returned {elapsed} ps, expected {expected} ps")
    return elapsed


def replay(provider: ProfileTableProvider, network: dict) -> list[dict]:
    """Enumerate both layouts per component and retain every exact minimum."""
    results = []
    for fixture, p in product(FIXTURES, PERCENTILES):
        service = round(network["slot"][f"p{p}_ns"] * 1000)
        costs = {}
        for component, layout in product(("router", "sparse"), LAYOUTS):
            name = f"cc1_{fixture}_{component}_{layout}_p{p}"
            estimate = provider.estimate(KernelSpec(name, 0, 0, CLOCKS), GPU)
            if estimate.bound != "measured":
                raise ValueError(f"missing exact measurement for {name}")
            costs[component, layout] = estimate.duration_ps
        for mode, count in product(("serial", "concurrent"), (0, 1, 4, 8)):
            values = {
                f"{router}_{sparse}": _objective(
                    costs["router", router],
                    costs["sparse", sparse],
                    count * service,
                    mode == "concurrent",
                )
                for router, sparse in product(LAYOUTS, repeat=2)
            }
            best = min(values.values())
            results.append(
                {
                    "fixture": fixture,
                    "percentile": p,
                    "mode": mode,
                    "intervals": count,
                    "service_ps": service,
                    "objective_ps": values,
                    "winners": [name for name, cost in values.items() if cost == best],
                }
            )
    return results


def run(data: Path, out: Path) -> dict:
    """Write a standalone profile, reload it and replay the layout comparisons."""
    measurements = kernels(data)
    network = fabric(data)
    out.mkdir(parents=True, exist_ok=True)
    path = profile(measurements).save(out / "profile.json")
    results = {
        "kernels": measurements,
        "swapped": kernels(data, "swapped.csv"),
        "fabric": network,
        "simulation": replay(ProfileTableProvider.load(path), network),
    }
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for row in run(HERE, args.out)["simulation"]:
        print(row["fixture"], row["percentile"], row["mode"], row["intervals"], *row["winners"])
