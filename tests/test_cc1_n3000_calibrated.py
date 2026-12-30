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
    summary = cal.export(tmp_path, "board", params)
    assert summary == json.loads((tmp_path / "parameters.json").read_text())
    assert summary["packets_all_ranks"] == 43_456
    with (tmp_path / "events.csv").open() as f:
        events = list(csv.DictReader(f))
    measured = [e for e in events if e["source"] == "receipt_ns"]
    assert sum(e["source"] == "fpga_ns" for e in events) == 276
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
    [
        ("holdout", "spaced", 2_696_752, 2816),
        ("holdout_bulk", "holdout_bulk", 2_972_992, 3604),
        ("board", "board", 2_696_752, 2834),
        ("board_holdout_bulk", "board_bulk", 2_972_992, 3636),
        ("board_p95", "board_p95", 2_756_544, 352),
        ("board_peak", "board_peak", 2_807_008, 88),
    ],
)
def test_frozen_hardware_schedule(mode, profile, predicted, late):
    name = "staging_board_holdout.csv" if mode.startswith("board") else "staging_holdout.csv"
    if profile in cal.TAILS:
        name = "staging_tail_holdout.csv"
    with (cal.HERE / name).open() as f:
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


def test_board_counters_and_deadlines():
    from statistics import median

    for row in cal.BOARD["cycles"].values():
        assert len(row["samples"]) == 100
        assert median(row["samples"]) * 5 == row["median_ns"]
        assert max(row["samples"]) == row["maximum"]
    costs = cal.fpga_prices()
    assert costs["router_project"] == 1550
    assert costs["Top 8 and softmax"] == 1620
    assert costs["Load weights"] == costs["Router weights"] == 7125
    rows = cal.deadlines()
    assert len(rows) == 8
    assert {k: r["late"] for k, r in rows.items() if r["late"]} == {"router": 100, "top": 100}
    assert rows["router"]["budget_ns"] == 1280
    assert rows["router_initial"]["budget_ns"] == 1728
    assert rows["top"]["budget_ns"] == 608
    assert not any(r["late_at_board_max"] for r in rows.values())


def test_fpga_override_and_rate_sweep():
    z = cal.run()
    assert z.period_ns == cal.run("board12").period_ns == 4_381_728
    assert cal.run("board_bulk").period_ns == 4_376_304
    assert z.period_ns == cal.run(lead_ns=0).period_ns
    assert cal.run(ddr_gbps=12) == cal.run("board12")
    assert cal.run(ddr_gbps=9).period_ns > z.period_ns
    assert cal.run(fpga_ns={"Top 8 and softmax": 608}).period_ns < z.period_ns
    assert cal.run("board_max").period_ns == z.period_ns
    # Every projection has to wait for the last fragment of its input.
    later = [e for e in z.events if e.label == "router_project" and e.site > 0]
    assert len(later) == 39
    for e in later:
        waves = [z.events[i] for i in e.parents if z.events[i].key == "mixed"]
        assert len(waves) == 4
        assert e.start >= max(w.end for w in waves)
        assert e.end - e.start == 97


def test_tail_prices_keep_the_same_graph_and_fpga_samples():
    spaced = cal.configuration("spaced")["receipt_ns"]
    p95 = cal.configuration("board_p95")
    peak = cal.configuration("board_peak")
    assert p95["fpga_ns"] == peak["fpga_ns"] == cal.fpga_prices(statistic="maximum")
    assert p95["receipt_ns"].keys() == peak["receipt_ns"].keys() == spaced.keys()
    for key, sites in spaced.items():
        for median, high, maximum in zip(
            sites, p95["receipt_ns"][key], peak["receipt_ns"][key], strict=True
        ):
            assert 0 < median <= high <= maximum
    assert cal.run("board_p95").period_ns == 4_441_600
    assert cal.run("board_peak").period_ns == 4_491_888


@pytest.mark.parametrize(
    ("profile", "gpu_sum", "late", "affected", "worst"),
    [
        ("board", 2675692, 2834, 100, 3097),
        ("board_p95", 2675181.5, 352, 88, 1681),
        ("board_peak", 2683657.5, 88, 48, 743),
    ],
)
def test_fresh_trials(profile, gpu_sum, late, affected, worst):
    from statistics import median

    with (cal.HERE / "staging_trials.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["profile"] == profile]
    assert [int(r["trial"]) for r in rows] == list(range(100))
    assert median(int(r["gpu_sum_ns"]) for r in rows) == gpu_sum
    assert sum(int(r["late_groups"]) for r in rows) == late
    delays = [int(r["max_end_minus_deadline_ns"]) for r in rows]
    assert max(delays) == worst
    assert sum(d > 0 for d in delays) == affected
