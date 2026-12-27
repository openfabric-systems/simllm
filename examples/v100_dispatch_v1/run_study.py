"""Replay reduced V100 card measurements and price explicit dependency edges."""

from __future__ import annotations

import argparse
import csv
import json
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
EDGE = "fpga_dependent_empty_512_after_store_16kib"
TEN = {"a": "fpga_ten_dependent_entries_a", "b": "fpga_ten_dependent_entries_b"}
FUSION_PS = 5_440_000


def _read(path: Path, rounds: int, captures: tuple[str, ...]) -> dict[str, dict[str, np.ndarray]]:
    """Index by device and round. CSV order has no timing significance."""
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = [f for f in reader.fieldnames or () if f.endswith("_ns")]
        samples = {c: {f: np.empty((8, rounds), dtype=np.int64) for f in fields} for c in captures}
        seen = set()
        for row in reader:
            capture = row.get("capture", "primary")
            pair, index = int(row["pair"]), int(row["round"])
            key = (capture, pair, index)
            if capture not in samples or not (0 <= pair < 8 and 0 <= index < rounds):
                raise ValueError(f"unknown sample {key}")
            if key in seen:
                raise ValueError(f"duplicate sample {key}")
            seen.add(key)
            for field in fields:
                samples[capture][field][pair, index] = int(row[field])
    if len(seen) != len(captures) * 8 * rounds:
        raise ValueError(f"missing samples in {path.name}")
    return samples


def _summary(values: np.ndarray) -> dict:
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {
        "n": values.size,
        "p50_ns": float(p50),
        "p95_ns": round(float(p95), 3),
        "p99_ns": round(float(p99), 3),
        "host_p50_ns": [float(np.median(v)) for v in np.split(values, 2)],
        "pair_p50_ns": np.median(values, axis=1).tolist(),
    }


def primary(data: Path) -> dict:
    """One observation per replay, normalized by the number of added entries."""
    rows = _read(data / "primary.csv", 100, ("primary",))["primary"]
    groups = [rows[f"store{i}_sum_ns"] / 2 for i in range(1, 9)]
    estimates = {
        "store": np.mean(groups, axis=0),
        "first_receipt": rows["first_ns"],
        "queued_window": rows["queued_sum_ns"] / 2,
    }
    for key in ("empty", "small", "chain", "math", "read", "store_read"):
        estimates[key] = rows[f"{key}_sum_ns"] / (112 if key == "chain" else 16)
    result = {key: _summary(v) for key, v in estimates.items()}
    result["store"]["position_p50_ns"] = [float(np.median(g)) for g in groups]
    return result


def crossover(data: Path) -> dict:
    """Balance session medians within each table, never across unrelated rounds."""
    sessions = _read(data / "spans.csv", 200, ("original", "shifted", "reversed"))
    result = {}
    for table in TEN:
        metrics = {}
        for field in ("all", "changed", "early"):
            key = f"{field}_{table}_ns"
            medians = {name: float(np.median(rows[key])) for name, rows in sessions.items()}
            medians["balanced"] = (medians["original"] + medians["reversed"]) / 2
            metrics[field] = medians
        if abs(metrics["all"]["balanced"] - metrics["changed"]["balanced"]) > 20:
            raise ValueError(f"unchanged windows bias table {table} by over 20 ns")
        result[table] = metrics
    return result


def profile(measurements: dict, comparisons: dict) -> ProfileTableProvider:
    """Expose just the three measured serial contrasts as distinct exact keys."""
    costs = {EDGE: measurements["store"]["p50_ns"]}
    for table, name in TEN.items():
        costs[name] = comparisons[table]["all"]["balanced"]
    return ProfileTableProvider(
        {(name, CLOCKS, GPU.name): round(ns * 1000) for name, ns in costs.items()},
        provenance=ProfileTableProvenance(
            source="capture",
            version="v100_dispatch_v1",
            gpu=GPU.name,
            created="2026-12-27",
            references=("primary.csv", "spans.csv", "RESULTS.md"),
        ),
    )


def stage_ps(local_ps: int, wire_ps: int) -> int:
    """Schedule the local dependency and transfer after the same producer."""
    stage = StageDescriptor(
        pre_collective_compute_ps=0,
        overlap_local_compute_ps=local_ps,
        collective_wire_ps=wire_ps,
    )
    return simulate_stage_resequenced_queue((stage,))[0]


def replay(provider: ProfileTableProvider | None) -> list[dict]:
    """The disabled reference has no dispatch charge. Each probe starts after launch."""

    def lookup(name: str) -> int:
        if provider is None:
            return 0
        return provider.estimate(KernelSpec(name, 0, 0, CLOCKS), GPU).duration_ps

    edge = lookup(EDGE)
    cases = {f"{n}_edges": n * edge for n in (0, 1, 10)}
    cases.update({name: lookup(name) for name in TEN.values()})
    results = []
    for name, local_ps in cases.items():
        for wire_ps in (0, 5_440_000, 20_000_000):
            elapsed = stage_ps(local_ps, wire_ps)
            row = {
                "case": name,
                "wire_ps": wire_ps,
                "stage_ps": elapsed,
                "exposed_ps": elapsed - stage_ps(0, wire_ps),
            }
            if name in TEN.values() or name == "10_edges":
                row["fusion_saving_ps"] = elapsed - stage_ps(FUSION_PS, wire_ps)
            results.append(row)
    return results


def run(data: Path, out: Path) -> dict:
    measurements = primary(data)
    comparisons = crossover(data)
    out.mkdir(parents=True, exist_ok=True)
    path = profile(measurements, comparisons).save(out / "profile.json")
    results = {
        "primary": measurements,
        "span_medians_ns": comparisons,
        "simulation": replay(ProfileTableProvider.load(path)),
    }
    (out / "results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(HERE, args.out)
    print("Median dependent increment (ns)", result["primary"]["store"]["p50_ns"])
    for table, values in result["span_medians_ns"].items():
        print(f"Table {table} balanced ten-entry increment (ns)", values["all"]["balanced"])
