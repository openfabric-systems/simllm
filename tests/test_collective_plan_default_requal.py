"""Regression tests for TRAF-41 post-TRAF-33 requalification and prose amendments."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_granite_live_step_lowering_matches_requalified_24_allreduce_closed_form() -> None:
    from examples.collective_plan_default_v1.run_study import (
        GRANITE_LAYERS,
        LIVE_RANKS,
        _compute_ps,
        _dims,
        _execute,
        _graph_transport,
        _lower,
        _step_record,
        _transport_bounds,
    )

    dims = _dims(GRANITE_LAYERS, moe=True)
    prefill = _step_record(0, 0, 54, prefill=True)
    decode = _step_record(1, 0, 3, prefill=False)

    g_pre_def = _lower(
        prefill, dims, LIVE_RANKS, path="serial", attach=True, ep_ranks=LIVE_RANKS
    )
    g_pre_byp = _lower(
        prefill, dims, LIVE_RANKS, path="serial", attach=False, ep_ranks=LIVE_RANKS
    )
    g_dec_def = _lower(
        decode, dims, LIVE_RANKS, path="serial", attach=True, ep_ranks=LIVE_RANKS
    )
    g_dec_byp = _lower(
        decode, dims, LIVE_RANKS, path="serial", attach=False, ep_ranks=LIVE_RANKS
    )

    t_pre = _graph_transport(g_pre_def)
    t_dec = _graph_transport(g_dec_def)
    assert t_pre["message_count"] == 3_024
    assert t_pre["fabric_bytes"] == 74_317_824
    assert t_pre["nvlink_bytes"] == 0
    assert t_dec["message_count"] == 3_024
    assert t_dec["fabric_bytes"] == 4_128_768
    assert t_dec["nvlink_bytes"] == 0

    pre_comp = _compute_ps(g_pre_def)
    dec_comp = _compute_ps(g_dec_def)
    assert pre_comp == 99_336_000
    assert dec_comp == 98_880_000

    res_pre_400_def = _execute(g_pre_def, 400_000_000_000)[0]
    res_pre_400_byp = _execute(g_pre_byp, 400_000_000_000)[0]
    res_dec_400_def = _execute(g_dec_def, 400_000_000_000)[0]
    res_dec_400_byp = _execute(g_dec_byp, 400_000_000_000)[0]

    assert res_pre_400_def.completed_at_ps == 616_906_560
    assert res_pre_400_byp.completed_at_ps == 616_906_560
    assert res_dec_400_def.completed_at_ps == 127_633_920
    assert res_dec_400_byp.completed_at_ps == 127_633_920

    assert _transport_bounds(t_pre, pre_comp, 400_000_000_000) == (
        563_822_400,
        1_588_716_480,
    )
    assert _transport_bounds(t_dec, dec_comp, 400_000_000_000) == (
        124_684_800,
        184_479_360,
    )


def test_composed_step_budget_floor_is_preserved_and_reducing_ep_shares_match() -> None:
    from examples.composed_step_budget_v1.check_only import (
        check_arithmetic,
        load_expectations,
    )

    frozen = load_expectations()
    derived = check_arithmetic(frozen)
    assert derived["collective_floor_total_ps"] == 1_446_145_392

    halved = copy.deepcopy(frozen)
    halved["constants_ps"]["collective_floor_total"] = 723_072_696
    with pytest.raises(SystemExit, match="48 base charges"):
        check_arithmetic(halved)

    results = json.loads(
        (REPO_ROOT / "examples" / "composed_step_budget_v1" / "results.json").read_text(
            encoding="utf-8"
        )
    )
    for cell in results["composed_decode_step"].values():
        assert cell["collective_floor_ps"] == 1_446_145_392
        share_24 = 723_072_696 / cell["median_decode_step_ps"]
        assert math.isclose(
            share_24,
            cell["half_overlap_counterfactual_share"],
            rel_tol=0.0,
            abs_tol=1e-15,
        )


def test_amended_reports_record_requalified_numbers() -> None:
    from examples.collective_plan_default_requal_v1.run_study import (
        _check_amended_prose,
    )

    ok, checks = _check_amended_prose()
    assert ok, f"missing prose checks: {checks}"
