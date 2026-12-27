"""Regression checks for the reduced V100 captures and explicit stage costs."""

import csv
from pathlib import Path

import pytest

from examples.v100_dispatch_v1 import run_study as study
from simllm.compute import KernelSpec, ProfileTableProvider


def test_reproduce_artifacts(tmp_path: Path) -> None:
    results = study.run(study.HERE, tmp_path)
    for name in ("profile.json", "results.json"):
        assert (tmp_path / name).read_text(encoding="utf-8") == (study.HERE / name).read_text(
            encoding="utf-8"
        )
    primary = results["primary"]
    store = primary["store"]
    assert store["n"] == 800
    assert store["host_p50_ns"] == [1741.875, 1753.125]
    assert [store[key] for key in ("p50_ns", "p95_ns", "p99_ns")] == [1746.75, 1761.753, 1765.939]
    assert primary["chain"]["p50_ns"] == pytest.approx(1613.816964)
    assert primary["first_receipt"]["p50_ns"] == 4451
    assert primary["queued_window"]["p50_ns"] == 2109


@pytest.mark.parametrize("fault", ["duplicate", "missing", "unknown"])
def test_reject_invalid_sample_keys(tmp_path: Path, fault: str) -> None:
    lines = (study.HERE / "primary.csv").read_text(encoding="utf-8").splitlines()
    if fault == "duplicate":
        lines[-1] = lines[1]
    elif fault == "missing":
        lines.pop()
    else:
        lines[-1] = "-1," + lines[-1].split(",", 1)[1]
    (tmp_path / "primary.csv").write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match=f"{fault} sample"):
        study.primary(tmp_path)


def test_balance_opposite_orders_within_each_table(tmp_path: Path) -> None:
    lines = (study.HERE / "spans.csv").read_text(encoding="utf-8").splitlines()
    (tmp_path / "spans.csv").write_text(
        "\n".join([lines[0], *reversed(lines[1:])]), encoding="utf-8"
    )
    spans = study.crossover(tmp_path)
    assert spans["a"]["early"]["original"] == 24_595
    assert spans["a"]["all"]["shifted"] == 44_322
    assert spans["a"]["all"]["balanced"] == (43_410 - 10_452) / 2
    assert spans["b"]["all"]["balanced"] == (17_370 + 16_428) / 2
    assert spans["a"]["changed"]["balanced"] == 16_467.5
    assert spans["b"]["changed"]["balanced"] == 16_892.75


def test_detect_residual_order_effect(tmp_path: Path) -> None:
    with (
        (study.HERE / "spans.csv").open(encoding="utf-8", newline="") as src,
        (tmp_path / "spans.csv").open("w", encoding="utf-8", newline="") as dst,
    ):
        reader = csv.reader(src)
        writer = csv.writer(dst)
        header = next(reader)
        writer.writerow(header)
        column = header.index("all_b_ns")
        for row in reader:
            row[column] = str(int(row[column]) - 100)
            writer.writerow(row)
    with pytest.raises(ValueError, match="table b"):
        study.crossover(tmp_path)


def test_measured_profile_and_stage_exposure() -> None:
    profile = ProfileTableProvider.load(study.HERE / "profile.json")
    with pytest.raises(KeyError):
        profile.estimate(
            KernelSpec(study.EDGE, 0, 0, (("sm_mhz", 1005), ("memory_mhz", 850))), study.GPU
        )

    costs_ps = {
        "0_edges": 0,
        "1_edges": 1_746_750,
        "10_edges": 17_467_500,
        "fpga_ten_dependent_entries_a": 16_479_000,
        "fpga_ten_dependent_entries_b": 16_899_000,
    }
    rows = study.replay(profile)
    assert {(row["case"], row["wire_ps"]) for row in rows} == {
        (case, wire) for case in costs_ps for wire in (0, 5_440_000, 20_000_000)
    }
    for row in rows:
        local = costs_ps[row["case"]]
        wire = row["wire_ps"]
        assert row["stage_ps"] == max(local, wire)
        assert row["exposed_ps"] == max(0, local - wire)
        if row["case"] not in ("0_edges", "1_edges"):
            assert row["fusion_saving_ps"] == max(local, wire) - max(5_440_000, wire)


def test_disabled_profile_preserves_wire_time() -> None:
    rows = study.replay(None)
    assert len(rows) == 15
    for row in rows:
        assert row["stage_ps"] == row["wire_ps"]
        assert row["exposed_ps"] == 0


@pytest.mark.parametrize(("edge_ns", "saving_ns"), [(543, -10), (544, 0), (545, 10)])
def test_fusion_boundary(edge_ns: int, saving_ns: int) -> None:
    costs = {
        (name, study.CLOCKS, study.GPU.name): edge_ns * 1000
        for name in (study.EDGE, *study.TEN.values())
    }
    rows = study.replay(ProfileTableProvider(costs))
    savings = {r["wire_ps"]: r["fusion_saving_ps"] for r in rows if r["case"] == "10_edges"}
    assert savings[0] == saving_ns * 1000
    assert savings[20_000_000] == 0
