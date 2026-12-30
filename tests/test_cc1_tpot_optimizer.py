"""Regression tests for calibrated CC1 optimization and counterfactuals."""

import json
from pathlib import Path

import pytest

from examples.v100_cc1_tpot_v1.optimizer import compare, solve
from examples.v100_cc1_tpot_v1.prices import (
    TICK_PS,
    ZERO,
    Calibration,
    Dispatch,
    degrees,
    reference,
    ticks,
)
from examples.v100_cc1_tpot_v1.run_study import study


@pytest.fixture(scope="module")
def results():
    return study()


def test_offline_rebuild(results):
    path = Path(__file__).resolve().parents[1] / "examples/v100_cc1_tpot_v1/results.json"
    assert json.dumps(results, indent=2) + "\n" == path.read_text(encoding="utf-8")
    assert results["validated_templates"] == {"32": 16, "128": 20, "512": 21}


@pytest.mark.parametrize(
    "i,n,old,new,budget",
    [
        (0, 32, 2_859_856, 4_066_496, 272),
        (1, 128, 2_774_576, 3_981_216, 432),
        (2, 512, 2_758_400, 3_965_040, 464),
    ],
)
def test_optima_and_exposure(results, i, n, old, new, budget):
    control = results["original"][i]
    assert control["split_ns"] == old
    assert control["fused_ns"] == old + 5440
    assert control["scalar_tie_ns"] == old + 461 * 544
    row = results["scenarios"]["native"][i]
    assert (row["ranks"], row["entries"], row["tpot_ns"]) == (n, 452, new)
    assert row["layout"] == {"router": {"fused": 40}, "sparse": {"fused": 10}}
    assert row["zero_layout"] == {"router": {"rows8": 40}, "sparse": {"split": 10}}
    assert row["gross_ns"] == 256 * 2864 + 196 * 1936
    assert row["hidden_ns"] == 3424 - 2864
    assert row["exposed_ns"] == new - row["fixed_free_ns"] == 1_112_080
    assert row["later_exposed_ns"] == 1_109_216
    assert row["reoptimized_delta_ns"] == new - row["zero_opt_ns"] == 1_203_120
    # Remove the original startup, replace both families and add exposed dispatch.
    assert new == old - 4000 + 40 * (7632 - 6480) + 10 * (15792 - 10544) + 1_112_080
    assert results["scenarios"]["gated"][i]["tpot_ns"] == new + 196 * (2864 - 1936)
    bound = results["below_3ms"][i]
    assert bound["max_common_ns"] == budget
    assert bound["tpot_ns"] < 3_000_000 <= bound["next_tick_tpot_ns"]


@pytest.mark.parametrize("fixture,percentile", [("dense", 50), ("striped", 50), ("dense", 95)])
def test_no_double_counting(fixture, percentile):
    profile = Calibration(fixture, percentile)
    native = profile.policies()["native"]
    for part, choices in profile.menu(512).items():
        for c in choices[:2]:
            # Restore the common receipt and compare to the raw whole window.
            projected = c.service(native, 0) * TICK_PS + profile.empty
            observed = profile.windows[f"{part}_{c.name}"]
            assert 0 <= projected - observed < c.entries * TICK_PS
        for c in choices[2:]:
            assert c.service(native, 0) - c.service(ZERO, 0) == native.ordered


def test_overlap_is_replayed():
    profile = Calibration()
    menu = profile.menu(32)
    prices = profile.policies()["native"]
    stress = compare(32, menu, prices, profile.direct_delta_ps)
    assert stress["hidden_ns"] == prices.local * 16
    for t in [0, 1, 34, 35, 36, 121]:
        row = compare(32, menu, Dispatch(prices.first, prices.ordered, t))
        assert row["hidden_ns"] == min(t * 16, 560)
        assert row["exposed_ns"] == row["gross_ns"] - row["hidden_ns"]
    assert compare(32, menu, ZERO)["reoptimized_delta_ns"] == 0


def test_ownership_changes_launch_class():
    profile = Calibration()
    plan = solve(512, profile.menu(512), ZERO)
    assert (plan.entries, plan.ordered, plan.local) == (502, 295, 206)
    assert plan.replay(ZERO).total_collective_ops == 376 + 40
    assert degrees(512, "router") == (2, 4, 8)
    assert degrees(512, "sparse") == (2, 4, 8, 16)
    assert degrees(32, "sparse") == (2,)


def test_optimize_at_original_crossover():
    menu = reference()
    for cost, optimal in [(33, 462), (34, 452), (35, 452)]:
        assert solve(128, menu, Dispatch(250, cost, cost)).entries == optimal


def test_invalid_inputs():
    for bad in [-1, 1.5, True]:
        with pytest.raises(ValueError):
            ticks(bad)
        with pytest.raises(ValueError):
            Dispatch(0, 0, bad)
    with pytest.raises(ValueError):
        Calibration().menu(64)
    with pytest.raises(ValueError):
        solve(32, {**reference(), "router": ()}, ZERO)


def test_measured_and_reference_logits_have_different_precision():
    calibrated = Calibration().menu(32)["router"]
    assert [c.gather.peer_bytes for c in calibrated if c.gather] == [512, 256, 128]
    assert [c.gather.peer_bytes for c in reference()["router"] if c.gather] == [64, 32, 16]


def test_prequeued_marker_check_compares_like_intervals(results):
    for row in results["prequeued_marker_check"]:
        n = row["entries"]
        assert row["predicted_ns"] == (n - 100) * 1936 + 99 * 2544
        assert row["observed_ps"] == {452: 998_912_000, 462: 1_020_928_000}[n]


def test_offline_explorer_tracks_dense_costs(results):
    html = Path(__file__).resolve().parents[1] / "examples/v100_cc1_tpot_v1/explorer.html"
    block = html.read_text(encoding="utf-8").split('<script id="model" type="application/json">')[1]
    data = json.loads(block.split("</script>")[0])
    for policy in ["native", "gated"]:
        assert data["presets"][policy] == results["dispatch_ns"][policy]
    assert set(data["presets"]["free"].values()) == {0}
    assert set(data["widths"]) == {"32", "128", "512"}
    for plan in results["scenarios"]["native"]:
        rank = str(plan["ranks"])
        table = data["widths"][rank]
        for part, menu in results["dense_site_ns_excluding_first_launch"][rank].items():
            assert table[part] == {k: v["zero"] for k, v in menu.items()}
        assert data["ordered"] == plan["ordered"] and data["local"] == plan["local"]
        assert data["slack_ns"] == plan["hidden_ns"]
        assert (
            table["fixed_ns"] + 40 * table["router"]["fused"] + 10 * table["sparse"]["fused"]
            == plan["fixed_free_ns"]
        )
