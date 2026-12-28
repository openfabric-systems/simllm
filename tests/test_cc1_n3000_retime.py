from dataclasses import replace

import pytest

from examples.v100_cc1_n3000_v1 import live, retime


@pytest.fixture(scope="module")
def data():
    return retime.campaigns()


def test_scope_and_clock_change(data):
    full = data["run18"]
    reduced = data["run20"]
    assert retime.report(full)["median_gpu_ns"] == 4391531
    assert retime.report(reduced)["median_gpu_ns"] == 4246382.5
    for other in (reduced, data["run14"], data["run19"]):
        with pytest.raises(ValueError):
            live.price([full[0], other[0]])
    with pytest.raises(ValueError):
        retime.schedule(full, wire="unavailable", guard_ns=1500)
    with pytest.raises(ValueError):
        retime.schedule(full, wire="wide", guard_ns=-1)


def test_new_calendar_and_rank_maxima(data):
    assert set(data).isdisjoint({"run13", "run15", "run17", "run23"})
    assert all(
        live.summarize(t)["payload_bytes"] == 31813888 for runs in data.values() for t in runs
    )
    for row in data["run21"]:
        for w in row:
            if w.groups:
                assert w.lead_cycles == (704 if w.group and w.payload_bytes <= 4096 else 840)
                assert (w.slot_cycles, w.drain_cycles, w.join_cycles) == (17, 744, 64)
    assert retime.report(data["run21"])["median_tag_ns"] == 5928885
    assert retime.report(data["run21"])["min_slack_ns"] == 460


def test_solver_rejects_missing_inputs(data):
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    with pytest.raises(ValueError, match="no eligible"):
        retime.select({"reduced": data["run20"]}, ["base"], guard_ns=1500)
    with pytest.raises(ValueError, match="both input"):
        retime.select({"one": data["run18"][:1]}, ["wide"], guard_ns=1500)
    with pytest.raises(ValueError, match="both input"):
        retime.select({"dense": data["run18"][::2]}, ["wide"], guard_ns=1500)
    stale = list(data["run18"][0])
    stale[0] = replace(stale[0], ranks_ns=(200000,) * 8)
    with pytest.raises(ValueError, match="missed"):
        retime.select({"late": [stale, *data["run18"][1:]]}, ["wide"], guard_ns=1500)


PLANS = pytest.mark.parametrize(
    "training,guard,full,source,validation,commit_guard",
    [
        (["run14", "run18"], 1500, True, "run18", "run21", 0),
        (["run14", "run16", "run18", "run20"], 1800, False, "run20", "run22", 0),
        (["run12", "run19", "run16"], 1750, True, "run19", "run24", 3500),
    ],
)


@PLANS
def test_reproduce_hardware_releases(data, training, guard, full, source, validation, commit_guard):
    period, releases, arms = retime.schedule(
        data[source], wire="wide", guard_ns=guard, commit_guard_ns=commit_guard
    )
    for trace in data[validation]:
        assert period == live.summarize(trace)["scheduled_ns"]
        assert releases == [w.release_ns for w in trace]
        assert arms == [w.arm_ns for w in trace]
    if full:
        assert all(w.snapshots for w in trace)
    assert trace[0].implementation == data[source][0][0].implementation


def test_reduced_recording(data):
    stats = retime.report(data["run22"])
    assert stats["median_tag_ns"] == 5810533
    assert stats["min_slack_ns"] == 560
    assert stats["implementation"] == (1380, 31, 0)


@PLANS
def test_egglog_and_cp_sat(data, training, guard, full, source, validation, commit_guard):
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    winner = retime.select(
        {k: data[k] for k in training},
        ["base", "wide"],
        guard_ns=guard,
        commit_guard_ns=commit_guard,
        require_snapshots=full,
    )
    assert winner["choice"] == (source, "wide")
    assert winner["period_ns"] == live.summarize(data[validation][0])["scheduled_ns"]


def test_commit_allowance(data):
    stats = retime.report(data["run24"])
    assert stats["median_tag_ns"] == 7007216
    assert stats["min_slack_ns"] == 901
    src = data["run19"]
    before = retime.schedule(src, wire="wide", guard_ns=1750)
    after = retime.schedule(src, wire="wide", guard_ns=1750, commit_guard_ns=3500)
    assert before[1:] == after[1:]
    assert after[0] == 7010862
    assert abs(after[0] - before[0] - 1750) < 6


def test_inverse_calendar_limits(data):
    pytest.importorskip("ortools.sat.python.cp_model")
    groups = ["ffn_pair", "gdn_project", "sparse_project"]
    training = data["run20"]
    wire = data["run22"][0]
    assert retime.target(training, wire, groups[:1], guard_ns=1800) is None
    for keys, share, period, margin in [
        (groups[:2], 3884, 3799842, 560),
        (groups, 5059, 3799920, 1173),
    ]:
        result = retime.target(training, wire, keys, guard_ns=1800)
        best, budgets, p, starts, arms = result
        assert (best, p) == (share, period)
        assert live.replay(wire, budgets) == (p, starts, arms)
        assert (
            min(
                b - retime.scaled_ns(w, best if w.key in keys else 10000)
                for row in data["run22"]
                for w, b in zip(row, budgets, strict=True)
            )
            == margin
        )
        # Test the next basis point with an independent integer replay.
        higher = [
            max(retime.scaled_ns(v, best + 1 if v.key in keys else 10000) for v in g)
            for g in zip(*training, strict=True)
        ]
        assert live.replay(wire, higher, startup_ns=132000, guard_ns=1800)[0] >= live.TARGET_NS
        # Template times are not part of calibration.
        assert retime.target(training, data["run22"][1], keys, guard_ns=1800) == result
    with pytest.raises(ValueError, match="different graph"):
        retime.target(training, data["run21"][0], groups, guard_ns=1800)
    with pytest.raises(ValueError, match="unknown"):
        retime.target(training, wire, ["missing"], guard_ns=1800)


def test_scaled_ns_preserves_dispatch(data):
    w = data["run20"][0][4]
    assert retime.scaled_ns(w, 0) == w.dispatch_ns
    assert retime.scaled_ns(w, 10000) == w.measured_ns
    with pytest.raises(ValueError):
        retime.scaled_ns(w, -1)
    with pytest.raises(ValueError):
        retime.scaled_ns(replace(w, dispatch_ns=w.measured_ns + 1), 5000)
