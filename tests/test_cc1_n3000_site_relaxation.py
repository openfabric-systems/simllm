"""Independent-site diagnostics never supply a program to the solver."""

import pytest

from examples.v100_cc1_n3000_v1 import site_relaxation, strict


@pytest.fixture(scope="module")
def sample():
    data = strict.campaigns()
    return {name: data[name] for name in ("run136", "run407")}


def test_relaxation_minimizes_before_summing(sample):
    result = site_relaxation.analyze(sample)
    rows = [row for capture in sample.values() for row in capture]
    assert result["steps"] == len(rows)
    scores = result["scenarios"]
    best = sum(min(t for r in rows for t in r[i].ranks_ns) for i in range(len(rows[0])))
    group = sum(min(max(r[i].ranks_ns) for r in rows) for i in range(len(rows[0])))
    worst = sum(
        min(max(max(r[i].ranks_ns) for r in capture) for capture in sample.values())
        for i in range(len(rows[0]))
    )
    assert scores["single_rank"]["service_ns"] == best
    assert scores["rank_max"]["service_ns"] == group
    assert scores["capture_max"]["service_ns"] == worst
    assert best < group < worst
    assert group < min(sum(w.measured_ns for w in r) for r in rows)


def test_optimistic_cuts_can_exceed_one_hundred_percent(sample):
    scenario = site_relaxation.analyze(sample)["scenarios"]["single_rank"]
    cuts = scenario["cuts"]
    total = scenario["service_ns"]
    assert cuts["other"]["service_ns"] + cuts["all_projections"]["service_ns"] == total
    assert cuts["all_projections"]["groups"] == sum(strict.PROJECTIONS.values())
    for family, count in strict.PROJECTIONS.items():
        part = cuts[family]
        assert part["groups"] == count
        assert part["available_ns"] == part["service_ns"] - scenario["deficit_ns"]
        assert part["required_cut_pct"] == pytest.approx(
            100 * (total - strict.TARGET_NS) / part["service_ns"]
        )
    assert cuts["sparse_project"]["required_cut_pct"] > 100
    assert cuts["sparse_project"]["shortfall_if_free_ns"] > 0
    relaxed = site_relaxation.analyze(sample, target_ns=total)
    assert relaxed["scenarios"]["single_rank"]["cuts"]["other"]["required_cut_pct"] == 0


def test_relaxation_rejects_missing_inputs(sample):
    with pytest.raises(ValueError, match="captures"):
        site_relaxation.analyze({})
    with pytest.raises(ValueError, match="target"):
        site_relaxation.analyze(sample, target_ns=0)
    with pytest.raises(ValueError, match="dense and tied"):
        site_relaxation.analyze({"partial": sample["run136"][:1]})
