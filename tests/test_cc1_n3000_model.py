import csv
import itertools
import json
from dataclasses import replace

import pytest

from examples.v100_cc1_n3000_v1.model import NATIVE, OBS, SLOT_NS, TICK, Config
from examples.v100_cc1_n3000_v1.run import CASES, main, replay


@pytest.mark.parametrize(
    "case,reference,updated,entries,windows,mixers,routers",
    [
        ("gpu", 5344336, 5365632, 484, 325, 0, 0),
        ("route", 5119056, 5142272, 444, 365, 0, 40),
        ("low_dec", 4490224, 4513440, 288, 365, 78, 40),
        ("lean", 4131056, 4154272, 288, 365, 78, 40),
    ],
)
def test_refit(case, reference, updated, entries, windows, mixers, routers):
    c = Config(**CASES[case])
    for config, expected in ((replace(c, ffn_ns=None, scalar=False), reference), (c, updated)):
        r, events, loads = replay(config)
        assert r["period_ns"] == expected
        assert r["gpu_entries"] == entries == 1 + r["ordered"] + r["local"]
        assert r["wire_windows"] == windows
        assert r["mixers"] == mixers and r["routers"] == routers
        assert r["weight_bytes"] == 327680 * mixers + 135168 * routers
        assert not any(e["site"] < 2 and e["key"] == "rms" for e in events)
        assert all(x["retire"] <= y["begin"] for x, y in itertools.pairwise(loads))
        assert all(x["begin"] < x["end"] <= x["need"] for x in loads)
        assert events[-1]["end"] * TICK == expected
        assert all(a["end"] == b["start"] for a, b in itertools.pairwise(events))
        assert r["components_ns"]["hidden"] == (3520 if config.scalar else 3424)


def test_ffn_no_double_charge():
    c = Config()
    r, events, _ = replay(c)
    pairs = [e for e in events if e["key"] == "ffn_pair"]
    assert len(pairs) == 40
    assert SLOT_NS == 24201
    assert all((v["end"] - v["start"]) * 16 == 24208 for v in pairs)
    assert all(v["entries"] == 2 for v in pairs)
    assert abs(OBS["slots"]["lean"]["sum40_max8_ns"]["median"] / (24208 * 40) - 1) < 0.001
    old, _, _ = replay(replace(c, ffn_ns=None))
    assert r["period_ns"] - old["period_ns"] == 40 * (24208 - 24080)
    custom = replace(c, dispatch=replace(NATIVE, local=NATIVE.local + 1))
    assert replay(custom)[0]["period_ns"] - r["period_ns"] == 16 * r["local"]


def test_placement_avoids_slow_refills():
    slow, _, _ = replay(Config(delivered=1))
    assert slow["mixers"] == slow["routers"] == 0
    assert slow["period_ns"] == replay(Config(mixer=False, router=False))[0]["period_ns"]
    assert replay(Config(delivered=10))[0]["period_ns"] > replay(Config())[0]["period_ns"]


def test_new_kernel_and_cli(monkeypatch, tmp_path):
    graph = tmp_path / "test.json"
    graph.write_text(json.dumps({"overrides": {"test": 10000}, "fragments": {"ffn": ["test"]}}))
    monkeypatch.setattr(
        "sys.argv", ["run", "--out", str(tmp_path), "--case", "lean", "--graph", str(graph)]
    )
    main()
    rows = list(csv.DictReader((tmp_path / "lean_events.csv").open()))
    assert sum(e["key"] == "test" for e in rows) == 40
    assert not any(e["key"] == "ffn_pair" for e in rows)
    summary = json.loads((tmp_path / "results.json").read_text())["lean"]
    assert summary["gpu_entries"] == 248
    assert summary["period_ns"] < 4154272


def test_inputs():
    with pytest.raises(ValueError):
        Config(ffn_ns=100)
    with pytest.raises(ValueError):
        Config(bridge=0)
    with pytest.raises(ValueError):
        replay(Config(), fragments={"gdn": []})


def test_packed_memory_and_conversion_cost():
    c = Config(lanes=256, packed=True)
    packed, _, loads = replay(c)
    assert packed["period_ns"] == 5005168
    assert packed["weight_bytes"] == 30965760
    assert sum(l["ddr_a_bytes"] for l in loads) == sum(l["ddr_b_bytes"] for l in loads) == 15482880
    budget = c.budget
    assert (budget.matrix_m20k, budget.codec_lut6, budget.margin75.m20k) == (120, 44800, 25)
    assert budget.increment.dsp == 384
    assert replay(replace(c, conversion_stages=0))[0]["period_ns"] < packed["period_ns"]
    assert packed["integrated_fit"] == "unverified"
    assert replay(Config())[0]["screen"] == "over_75_percent"


def test_custom_names_and_timing():
    with pytest.raises(ValueError):
        replay(Config(), overrides={"normalize": -2})
    with pytest.raises(ValueError):
        replay(Config(), overrides={"ea64": 12})
    with pytest.raises(ValueError):
        replay(Config(), fragments={"ffn": ["missing"]})
    row, _, _ = replay(Config(), overrides={"rms": 20000}, fragments={"gdn": ["rms"]})
    assert row["mixers"] > 0
    assert replay(Config(issue_gap=2))[0]["period_ns"] > replay(Config())[0]["period_ns"]


def test_gather_overlap_and_output_slots():
    r, events, _ = replay(Config())
    assert r["wire_windows"] == 365
    assert r["ordered"] == 89 and r["local"] == 198
    assert sum(e["parallel_normalize"] > 0 for e in events) == 1
    assert [e["site"] for e in events if e["key"] == "ffn_pair"] == list(range(1, 80, 2))
    assert r["capacity"]["margin75"]["m20k"] == -367


def test_public_table_and_replacement_example():
    from examples.v100_cc1_n3000_v1.model import ROOT
    from examples.v100_cc1_n3000_v1.summary import comparison

    assert comparison() == json.loads((ROOT / "results.json").read_text())
    proposal = json.loads((ROOT / "graph.json").read_text())
    row, _, _ = replay(Config(**CASES["route"]), **proposal)
    assert row["period_ns"] == 4906272
    assert row["gpu_entries"] == 374


def test_recorded_layer_order_and_other_calendars():
    from examples.v100_cc1_n3000_v1.model import LAYER_MEDIANS, LAYER_NS

    c = Config(ffn_ns=LAYER_NS)
    _, events, _ = replay(c)
    slots = [(e["end"] - e["start"]) * TICK for e in events if e["key"] == "ffn_pair"]
    assert slots == [((p + 15) // 16) * 16 for p in LAYER_NS]
    assert sum(slots) == 966752
    errors = [
        abs(p - y)
        for key, observed in LAYER_MEDIANS.items()
        if key != "slots_low_dec"
        for p, y in zip(slots, observed, strict=True)
    ]
    assert len(errors) == 280 and sum(errors) / len(errors) == 62.4
    with pytest.raises(ValueError):
        Config(ffn_ns=LAYER_NS[:-1])
