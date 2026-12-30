from collections import Counter

import pytest

from examples.v100_cc1_n3000_v1 import calibrated as cal
from examples.v100_cc1_n3000_v1 import matched, projection


@pytest.mark.parametrize(
    "profile", sorted({p for arms in matched.CAPTURES.values() for p in arms.values()})
)
def test_frozen_slots(profile):
    if profile == "reference":
        s = cal.run("board12", lead_ns=0)
    else:
        s = cal.run(profile)
    assert len(s.packets) * 8 == 43_456
    gpu = [e for e in s.events if e.kind == "GPU"]
    projections = {e.site: e for e in gpu if e.key == "peer1f1p0"}
    assert len(projections) == (40 if profile in ("reference", "guard_218", "peak_218") else 0)
    groups = [e for e in gpu if e.key != "peer1f1p0"]
    rows = projection.slots(profile)
    assert len(groups) == len(rows) == 91
    for i, (e, row) in enumerate(zip(groups, rows, strict=True)):
        key, end = e.key, e.end
        if profile == "reference" and key in ("gdn", "sparse"):
            key += "_project"
            end = projections[e.site].end
        assert (int(row["group"]), row["key"]) == (i, key)
        assert (int(row["start_ns"]), int(row["deadline_ns"])) == (e.start * 16, end * 16)
        assert int(row["release_ns"]) == (e.start * 16 + 5) // 6 * 6


@pytest.mark.parametrize("capture", matched.CAPTURES)
def test_acquisitions(capture):
    rows = list(projection.trials(capture))
    assert Counter(r.arm for r in rows) == {a: 100 for a in matched.CAPTURES[capture]}
    for i, row in enumerate(rows):
        assert row.position == i
        assert len(row.durations) == 91 and min(row.durations) > 0
        if i:
            assert row.repeat == (row.arm == rows[i - 1].arm)
    if capture in ("matched", "retimed", "mixed", "margin", "reverse", "target"):
        for i in range(0, len(rows), 4):
            a, b, c, d = rows[i : i + 4]
            assert a.arm == d.arm != b.arm == c.arm


def test_whole_groups_and_choices():
    assert cal.run("matched_bulk") == cal.run("matched_mixed")
    assert cal.run("matched_bulk", local_ns=0, release_ns=0) == cal.run("matched_bulk")
    costs = projection.prices("matched_bulk")
    assert len(costs["gdn_project"]) == 30
    assert len(costs["sparse_project"]) == 10
    assert "gdn" not in costs and "sparse" not in costs
    assert projection.prices("bulk_repeat") != projection.prices("bulk_switch")
    with pytest.raises(ValueError, match="visibility"):
        cal.run("matched_mixed", stream=True)


def test_measured_results():
    result = matched.report()
    assert result["projection_by_layer"] == ["bulk"] * 40
    paired = result["measured_peer_minus_bulk"]
    assert paired["blocks"] == 50 and paired["min_ns"] > 0
    assert paired["mean_ns"] == pytest.approx(228187, abs=1)
    measured = result["measured_gpu"]
    assert measured["cross"]["guard"]["min_margin_ns"] == -119
    assert measured["solo"]["guard"]["min_margin_ns"] == 98
    assert measured["cross"]["peak"]["late_groups"] == 66
    assert measured["retimed"]["bulk"]["late_groups"] == 4507
    assert measured["retimed"]["peer_nvrtc"]["late_groups"] == 4327
    assert measured["mixed"]["guarded"]["late_trials"] == 4
    assert measured["steady"]["guarded"]["min_margin_ns"] == 296
    for arm in measured["twin"].values():
        assert arm["order"]["switch_repeat_ns"] > 40000
        assert abs(arm["order"]["position_even_odd_ns"]) < 3000


def test_two_orders_and_target():
    original = list(projection.trials("margin"))
    reversed_plans = list(projection.trials("reverse"))
    assert [(r.arm, r.repeat) for r in original] == [(r.arm, r.repeat) for r in reversed_plans]
    near = projection.prices("guard_960")
    near["vocab_pick"][0] += 512
    assert near == projection.prices("guard_focused")
    assert cal.run("guard_focused").period_ns == 4_560_272
    assert cal.run("guard_focused").period_ns < cal.run("guard_218").period_ns
    result = matched.report()["measured_gpu"]
    assert result["margin"]["near"]["min_margin_ns"] == 189
    assert result["reverse"]["near"]["late_by_key"] == {"vocab_pick": 2}
    assert result["margin"]["wide"]["min_margin_ns"] == 99
    assert result["reverse"]["wide"]["min_margin_ns"] == 346
    assert result["target"]["focused"]["min_margin_ns"] == -36
    assert result["target"]["focused"]["late_by_key"] == {"ffn_pair": 1}
    assert result["target"]["wide"]["min_margin_ns"] == 591
