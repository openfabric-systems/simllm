"""Check the reduced captures, public table and every CC1 layout cost."""

import json
from itertools import product
from pathlib import Path

import pytest

from examples.v100_cc1_v1 import run_study as study
from simllm.compute import KernelSpec, ProfileTableProvider


def test_replay(tmp_path: Path) -> None:
    results = study.run(study.HERE, tmp_path)
    for filename in ("profile.json", "results.json"):
        assert json.loads((tmp_path / filename).read_text()) == json.loads(
            (study.HERE / filename).read_text()
        )
    assert results["fabric"]["slot"]["n"] == 896
    assert results["fabric"]["slot"]["p50_ns"] == 2720
    assert results["fabric"]["differential"]["p50_ns"] == 2114.5
    assert results["kernels"]["dense"]["router_fused"]["n"] == 800
    assert results["kernels"]["dense"]["sparse_fused"]["max_ns"] == 18744
    for capture, fixture, part in product(
        ("kernels", "swapped"), study.FIXTURES, ("router", "sparse")
    ):
        saving = results[capture][fixture][part + "_saving"]["p50_ns"]
        assert 0 < saving < 500 if part == "router" else saving > 500


def test_clock_and_layout_lookup() -> None:
    provider = ProfileTableProvider.load(study.HERE / "profile.json")
    spec = KernelSpec("cc1_dense_router_fused_p50", 0, 0, study.CLOCKS)
    assert provider.estimate(spec, study.GPU).duration_ps == 9942839
    with pytest.raises(KeyError):
        provider.estimate(KernelSpec(spec.name, 0, 0, (("sm_mhz", 1200),)), study.GPU)


def test_all_layouts_and_ties() -> None:
    data = study.kernels(study.HERE)
    rows = study.replay(study.profile(data), study.fabric(study.HERE))
    assert len(rows) == 32
    for row in rows:
        durations = data[row["fixture"]]
        quantile = f"p{row['percentile']}_ns"
        wire = row["intervals"] * row["service_ps"]

        price = {}
        for component, layout in product(("router", "sparse"), ("split", "fused")):
            key = f"{component}_{layout}"
            t = round(1000 * durations[key][quantile])
            price[key] = max(t, wire) if row["mode"] == "concurrent" else t + wire

        expected = {
            f"{r}_{s}": 40 * price["router_" + r] + 10 * price["sparse_" + s]
            for r, s in product(("split", "fused"), repeat=2)
        }
        assert row["objective_ps"] == expected
        ties = {k for k, v in expected.items() if v == min(expected.values())}
        assert set(row["winners"]) == ties
        if row["mode"] == "serial" or row["intervals"] < 4:
            assert ties == {"fused_fused"}
        elif row["intervals"] == 4:
            assert ties == {"split_fused", "fused_fused"}
        else:
            assert len(ties) == 4


@pytest.mark.parametrize("filename", ["kernel.csv", "fabric.csv"])
def test_bad_sample(tmp_path: Path, filename: str) -> None:
    lines = (study.HERE / filename).read_text().splitlines(keepends=True)
    read = study.kernels if filename == "kernel.csv" else study.fabric
    for extra, match in [
        ("", "missing"),
        (lines[1], "duplicate"),
        ("bad," + lines[1], "out-of-range"),
    ]:
        (tmp_path / filename).write_text("".join(lines[:-1]) + extra)
        with pytest.raises(ValueError, match=match):
            read(tmp_path)
