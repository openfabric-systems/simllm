import csv
import json

import pytest

from examples.v100_cc1_n3000_v1 import calibrated as cal


def test_lead3_assumptions():
    sweep = cal.compare()
    assert sweep["archive"] == 236_656 * 16
    assert sweep["spaced"] == sweep["spaced_no_lead"] == 4_319_328
    assert sweep["spaced_stream"] == 4_269_408
    assert sweep["observed_offsets"] == 4_299_008
    assert sweep["spaced_ddr_9"] > sweep["spaced_ddr_10"] >= sweep["spaced"]


def test_profile_isolation():
    before = cal.run()
    options = cal.configuration()
    options["receipt_ns"]["ffn_pair"][0] += 4000
    assert cal.run(**options).period_ns > before.period_ns
    assert cal.run() == before


def test_export_preserves_times_and_provenance(tmp_path):
    params = cal.configuration()
    summary = cal.export(tmp_path, "spaced", params)
    assert summary == json.loads((tmp_path / "parameters.json").read_text())
    assert summary["packets_all_ranks"] == 43_456
    with (tmp_path / "events.csv").open() as f:
        events = list(csv.DictReader(f))
    measured = [e for e in events if e["source"] == "receipt_ns"]
    assert len(measured) == 91
    assert all(e["start"] == e["body"] for e in measured)
    modeled = [e for e in events if e["kind"] == "GPU" and e["source"] == "model"]
    assert len(modeled) == 40
    assert {e["key"] for e in modeled} == {"peer1f1p0"}
    for e in events:
        for parent in e["parents"].split():
            assert int(events[int(parent)]["end"]) <= int(e["start"])
    assert int(events[-1]["end"]) * 16 == summary["period_ns"]


@pytest.mark.parametrize("name", cal.PROFILES)
def test_all_profiles_run(name):
    replay = cal.run(name)
    assert len(replay.sites) == 82
    assert replay.period_ns > 0


@pytest.mark.parametrize(
    ("mode", "profile", "predicted", "late"),
    [("holdout", "spaced", 2_696_752, 2816), ("holdout_bulk", "holdout_bulk", 2_972_992, 3604)],
)
def test_frozen_hardware_schedule(mode, profile, predicted, late):
    with (cal.HERE / "staging_holdout.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == mode]
    params = cal.configuration(profile)
    events = [
        e for e in cal.run(profile).events if e.kind == "GPU" and e.key in params["receipt_ns"]
    ]
    assert len(events) == len(rows) == 91
    assert sum(int(r["predicted_ns"]) for r in rows) == predicted
    assert sum(int(r["late"]) for r in rows) == late
    for e, r in zip(events, rows, strict=True):
        assert (e.key, e.start * 16, e.end * 16) == (r["key"], int(r["start_ns"]), int(r["end_ns"]))
        assert int(r["release_ns"]) == (e.start * 16 + 5) // 6 * 6


def test_patch_only_one_group():
    control = cal.configuration("spaced")["receipt_ns"]
    params = cal.parameters("spaced", receipt_ns={"gdn": None, "joint": 18_000})
    prices = params["receipt_ns"]
    assert "gdn" not in prices and prices["joint"] == 18_000
    assert prices["ffn_pair"] == control["ffn_pair"]
    assert "joint" not in cal.configuration("spaced")["receipt_ns"]
    assert cal.replay(**params).period_ns < cal.run("spaced").period_ns


def test_only_unpriced_transitions_exposed():
    profile = cal.configuration("transition")
    assert profile["local_ns"] == 2208
    assert cal.run("transition").period_ns == 4_330_320
    assert cal.run("transition", local_ns=0).period_ns == 4_242_000
    assert cal.run("holdout_bulk", local_ns=0) == cal.run("holdout_bulk")
    order = cal.sensitivity("transition")
    assert list(order)[:3] == ["ffn_pair", "sparse", "gdn"]
    assert order["ffn_pair"] == 97_952
