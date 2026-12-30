import csv
import itertools
import json
from dataclasses import asdict

import pytest

from examples.v100_cc1_n3000_v1 import calibrated as cal
from examples.v100_cc1_n3000_v1 import fusion as f
from examples.v100_cc1_n3000_v1 import optimize, staging


@pytest.mark.parametrize(
    "name,ns",
    list(
        zip(
            f.SIMULATIONS,
            (3933792, 3836784, 3795648, 3708448, 3693040, 3592176, 3576768),
            strict=True,
        )
    ),
)
def test_archive(name, ns):
    plan = cal.replay(**f.configuration(name))
    assert plan.period_ns == ns
    assert len(plan.events) == 6228
    assert len(plan.packets) == 5432
    assert len(plan.sites) == 82
    assert sum(e.bytes for e in plan.events if e.kind == "DDR") == 30_965_760
    assert len(f.windows(plan)) == 91
    arms = [e for e in plan.events if e.kind == "Arm"]
    assert len(arms) == 80
    for e in arms:
        assert (16 * e.start) % 6 == 0
        assert e.start >= plan.events[e.parents[0]].end
    reservations = [(16 * e.start, 16 * e.start + 66) for e in arms]
    reservations.extend(
        (p.issue_ns, p.issue_ns + 6 * (p.wire_payload // 64 + 1)) for p in plan.packets
    )
    reservations.sort()
    assert all(a[1] <= b[0] for a, b in itertools.pairwise(reservations))
    if f.SIMULATIONS[name].get("down_first"):
        routers = [e for e in plan.events if e.key == "logits"]
        bursts = [e for e in plan.events if e.label == "Norm, gate, down" and e.site % 2]
        assert len(bursts) == 39
        assert all(
            b.start * 16 + 12288 >= r.end * 16 for b, r in zip(bursts, routers[1:], strict=True)
        )


@pytest.mark.parametrize(
    "name,ns",
    [
        ("original", 3959520),
        ("joined", 3775440),
        ("joined_guard", 4017856),
        ("expanded", 3754864),
        ("fast", 3731456),
        ("fast_shared", 3547216),
        ("fast_guard", 3789072),
        ("fast_expanded", 3526640),
    ],
)
def test_design(name, ns):
    params = f.configuration(name)
    schedule = cal.replay(**json.loads(json.dumps(params)))
    assert schedule.period_ns == ns
    assert len(schedule.packets) * 8 == 43_456
    assert sum(p.bytes for p in schedule.packets) == 1_107_218
    assert sum(e.bytes for e in schedule.events if e.kind == "DDR") == 30_965_760
    assert sum(e.bytes for e in schedule.events if e.kind == "IO") == 888_300
    assert all(schedule.events[j].end <= e.start for e in schedule.events for j in e.parents)
    assert len(f.windows(schedule)) == 91
    assert all(e.key != "arm" for e in schedule.events)
    if params["mixer"]["split"]:
        mixed = [p for p in schedule.packets if schedule.events[p.id].key == "mixed"]
        assert len(mixed) == 78 * 14
        for i, p in enumerate(mixed):
            first = i % 14 < 7
            assert p.offset == (0 if first else 256)
            parent = schedule.events[schedule.events[p.id].parents[0]]
            assert parent.label == ("Mix first 128" if first else "Mix last 128")
            assert p.issue_ns >= parent.end * 16


def test_saved_groups():
    with (cal.HERE / "fusion_timetable.csv").open() as stream:
        frozen = list(csv.DictReader(stream))
    measured = list(f.timetable())
    assert len(frozen) == 91 * len(f.HOLDOUTS)
    assert frozen == [{k: str(v) for k, v in row.items()} for row in measured]
    assert all(r["trials"] == 100 for r in measured)
    assert all(
        r["release_ns"] % 6 == 0 and 0 <= r["release_ns"] - r["start_ns"] <= 4 for r in measured
    )
    assert all((r["late"] == 0) == (r["min_margin_ns"] >= 0) for r in measured)


def test_probes_and_acquisitions():
    result = f.report()
    pairs = result["isolated_probes"]
    assert [pairs[p]["paired_delta_ns"] for p in ("gdn", "ffn", "sparse")] == [-1024, 9216, -4096]
    assert pairs["handoff"]["per_edge_ns"] == 1433.6
    assert result["hypothetical_transfers_ns"]["guarded_all_full_credit"] == 4340096
    captures = result["measured_gpu"]
    assert all(r["groups"] == 9100 for arms in captures.values() for r in arms.values())
    assert captures["fast"]["fast"]["late_groups"] == 3894
    assert captures["fast"]["fast_guard"]["late_groups"] == 0
    assert captures["fast"]["fast_guard"]["min_margin_ns"] == 220
    assert captures["plain"]["plain"]["late_groups"] == 3649
    assert captures["joined"]["joined"]["late_groups"] == 3728
    assert captures["joined"]["joined_guard"]["min_margin_ns"] == 104
    assert captures["safe"]["packed"]["late_groups"] == 0
    assert captures["chat"]["packed"]["late_groups"] == 8548
    assert captures["hybrid"]["packed"]["late_groups"] == 8531


def test_replay_options(tmp_path):
    profile = "fast_guard"
    params = f.configuration(profile)
    cal.export(tmp_path, profile, params)
    assert json.loads((tmp_path / "parameters.json").read_text())["parameters"] == params
    assert asdict(staging.Mixer()) == f.configuration("fast")["mixer"]
    for extra in (
        {"prepost_ns": "early"},
        {"ordering_ns": 1},
        {"prepost_ns": 64},
        {"down_first": True, "ddr_gbps": 10},
        {"mixer": {"rows": 504}},
        {"mixer": {"lanes": -2}},
        {"gpu_floors_ns": [1]},
        {"gpu_floors_ns": [0] * 92},
    ):
        with pytest.raises(ValueError):
            cal.replay(**(params | extra))
    with pytest.raises(ValueError):
        f.transfer(arm="plain", credit_ns=1000)
    with pytest.raises(ValueError):
        f.simulated(fuse=(), resident_sparse=True)
    sample = next(f.trials("joined"))
    reference = f.windows(cal.replay(**f.configuration("joined")))
    adjusted = f.windows(f.recover(sample, "joined"))
    assert all(a["start_ns"] >= b["start_ns"] for a, b in zip(adjusted, reference, strict=True))


def test_optional_optimizers():
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    assert optimize.select({(2, 1): 6, (1, 2): 4, (1, 1): 4})["choice"] == (1, 1)
    assert optimize.compatible(
        [
            [("split", optimize.ORDINARY), ("cooperative", optimize.COOPERATIVE)],
            [(512, optimize.ORDINARY)],
        ]
    ) == [
        ["split"],
        [512],
    ]
    assert optimize.challengers() == {
        "choice": ("finiteQ", "voteCombined"),
        "period_ns": 3733968,
        "candidates": 4,
    }


def test_same_calendar_on_both_fixtures():
    plan = f.windows(cal.replay(**f.configuration("fast_guard")))
    stats = {}
    for capture in ("adaptive", "dense"):
        trials = list(f.trials(capture))
        for arm in {row.arm for row in trials}:
            rows = [r for r in trials if r.arm == arm]
            assert f.schedule_for(capture, arm) == "fast_guard"
            result = f.matched.deadline_summary(rows, "fast_guard", plan)
            stats[capture, arm] = result["late_groups"], result["min_margin_ns"]
    assert stats == {
        ("adaptive", "tied"): (0, 630),
        ("adaptive", "dense"): (0, 631),
        ("dense", "plain"): (0, 518),
        ("dense", "vote"): (802, -4494),
    }
    assert cal.replay(**f.configuration("adaptive")).period_ns == 3568528
    assert cal.replay(**f.configuration("adaptive_guard")).period_ns == 3780752
    assert f.pair_prices(margin=1280) != f.adaptive_prices(margin=1280)
    with pytest.raises(ValueError):
        f.adaptive_prices(fixture="unknown")
    with pytest.raises(ValueError):
        f.pair_prices(margin=-1)
