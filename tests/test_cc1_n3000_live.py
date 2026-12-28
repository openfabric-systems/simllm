from dataclasses import replace

import pytest

from examples.v100_cc1_n3000_v1 import live


def test_installed_image_payload_correct_periods():
    caps = live.captures()
    expected = {
        ("run3", 0): (8331887, 6108782, 1685592, 2983),
        ("run4", 1): (8004698, 6070196, 1525392, 1812),
        ("run4", 2): (8004938, 6086269, 1525392, 2156),
    }
    installed = {k for k in caps if k[0] in ("run1", "run2", "run3", "run4")}
    assert installed == set(expected)
    for key, values in expected.items():
        s = live.summarize(caps[key])
        assert (
            s["last_tag_ns"],
            s["sum_group_max_ns"],
            s["reserved_ns"],
            s["min_slack_ns"],
        ) == values


@pytest.mark.parametrize("trace", live.captures().values())
def test_complete_trace_and_payment_once(trace):
    s = live.summarize(trace)
    assert sum(bool(w.groups) for w in trace) == 89
    assert sum(w.key == "ffn_pair" for w in trace) == 40
    assert sum(w.key == "gdn_project" for w in trace) == 30
    assert sum(w.key == "sparse_project" for w in trace) == 10
    assert all(len(w.ranks_ns) == 8 and min(w.ranks_ns) > 0 for w in trace)
    assert s["payload_bytes"] == 31813888
    assert s["last_tag_ns"] == s["sum_group_max_ns"] + s["reserved_ns"] + s["remaining_ns"]
    assert s["last_tag_ns"] == trace[-1].release_ns + max(trace[-1].ranks_ns)
    assert s["scheduled_ns"] == live.align(trace[-1].release_ns + trace[-1].budget_ns)
    assert s["missed"] == 0
    for w in trace:
        assert w.frame_bytes * w.groups >= w.payload_bytes
        if w.groups:
            assert w.arm_ns == live.align(w.release_ns + w.budget_ns)
            assert w.arm_ns + w.reserved_ns == trace[w.group + 1].release_ns
        else:
            assert w.key in ("normalize", "commit") and w.reserved_ns == 0
    edge = live.threshold(trace)
    assert 0 < edge < 10000
    assert live.sensitivity(trace, basis_points=edge) < live.TARGET_NS
    assert live.sensitivity(trace, basis_points=edge + 1) >= live.TARGET_NS


def test_repricing_and_bad_rows():
    caps = live.captures()
    a, b = caps["run4", 1], caps["run4", 2]
    assert live.price([a, b], worst=True) == [
        max(x.measured_ns, y.measured_ns) for x, y in zip(a, b, strict=True)
    ]
    budgets = live.price([a, b])
    assert live.replay(a, budgets, guard_ns=1000)[0] > live.replay(a, budgets)[0]
    assert live.sensitivity(a, basis_points=5000, keys={"ffn_pair"}) > live.sensitivity(
        a, basis_points=5000
    )
    with pytest.raises(ValueError):
        live.summarize([replace(a[0], arm_ns=0), *a[1:]])
    with pytest.raises(ValueError):
        live.price([a, [replace(b[0], groups=2), *b[1:]]])
    with pytest.raises(ValueError):
        live.replay(a, budgets[:-1])


def test_calibrated_consumer_choice():
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    caps = live.captures()
    rows = [v for (run, _), v in caps.items() if run in {"run5", "run6", "run8", "run9"}]
    forms, costs = live.choose_consumers(rows)
    assert len(rows) == 13
    assert [forms.count(k) for k in ("split", "collect_reduce", "collect_rms")] == [55, 35, 1]
    assert sum(costs) == 5732349
    for i, group in enumerate(zip(*rows, strict=True)):
        expected = {
            w.fusion: max(other.measured_ns for other in group if other.fusion == w.fusion)
            for w in group
        }
        assert (costs[i], forms[i]) == min((t, f) for f, t in expected.items())
    with pytest.raises(ValueError, match="layout"):
        live.choose_consumers([rows[0], caps["run4", 2]])
    with pytest.raises(ValueError, match="consumer"):
        live.choose_consumers([[replace(rows[0][0], fusion="collect_rms"), *rows[0][1:]]])


def test_fastest_complete_campaign():
    caps = live.captures()
    runs = [v for (name, _), v in caps.items() if name == "run12"]
    stats = [live.summarize(r) for r in runs]
    assert [s["last_tag_ns"] for s in stats] == [
        7209743,
        7209792,
        7209571,
        7209867,
        7209746,
        7209905,
    ]
    assert min(s["min_slack_ns"] for s in stats) == 288
    assert min(map(live.threshold, runs)) == 4418
    assert {s["reserved_ns"] for s in stats} == {1280688}
    assert {s["scheduled_ns"] for s in stats} == {7211544}
    assert all(0 < w.dispatch_ns < w.measured_ns for row in runs for w in row)
    assert [s["sum_dispatch_max_ns"] for s in stats] == [5867, 5856, 5870, 5870, 5859, 5897]
    # The earlier calibration measured the same bodies using smaller
    # frames on short vectors. Apply its prices to the final wire plan.
    prices = live.price([caps["run5", i] for i in range(3)], worst=True)
    period, releases, arms = live.replay(runs[0], prices, startup_ns=132000, guard_ns=1800)
    assert period == 7211544
    assert releases == [w.release_ns for w in runs[0]]
    assert arms == [w.arm_ns for w in runs[0]]
    assert not {run for run, _ in caps}.intersection({"run7", "run10"})
    assert ("run11", 5) not in caps
