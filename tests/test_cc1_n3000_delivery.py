"""Calibration domains and full measured delivery schedules."""

import pytest

from examples.v100_cc1_n3000_v1 import delivery_search as delivery
from examples.v100_cc1_n3000_v1 import strict


@pytest.fixture(scope="module")
def captures():
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    return strict.campaigns()


def test_measured_wires_reproduce_known_capture(captures):
    train = {"run183": captures["run183"]}
    plan = delivery.search(train, guard_ns=1290)
    assert plan["period_ns"] == 4_289_502 + (43_146 - 39_234)
    assert plan["exposed_ns"] == 513_780
    assert plan["appended_bytes_per_rank"] == 0
    assert not any(plan["paired"])
    assert plan["sender_floor_ns"][5] == 43_146
    # The original run190 used the earlier sender reservation.
    with pytest.raises(ValueError):
        delivery.holdout(train, plan, "run190", captures["run190"])
    with pytest.raises(ValueError, match="separate"):
        delivery.holdout(train, plan, "run183", captures["run183"])
    changed = dict(plan, paired=[1] * 91)
    with pytest.raises(ValueError, match="pairing"):
        delivery.holdout(train, changed, "run190", captures["run190"])


def test_joined_prices_need_measured_delivery_and_neighbours(captures):
    training = {k: captures[k] for k in ("run182", "run183", "run189", "run191", "run193")}
    plan = delivery.search(training, guard_ns=1550)
    choices, edges = delivery.menus(training)
    observed = []
    for i, menu in enumerate(choices):
        opt = next(
            o
            for o in menu
            if o.source == plan["sources"][i] and strict.site(o.window) == plan["profiles"][i]
        )
        if observed:
            assert (observed[-1].identity, opt.identity) in edges[i]
            assert observed[-1].outgoing == opt.incoming
        observed.append(opt)
    with pytest.raises(ValueError, match="different image"):
        delivery.menus({**training, "run180": captures["run180"]})
    with pytest.raises(ValueError, match="advance"):
        delivery.menus({"run131": captures["run131"]})


def test_new_observed_schedule_and_sender_reservations(captures):
    train = {"run223": captures["run223"]}
    plan = delivery.search(train, guard_ns=1420)
    assert plan["budget_ns"][5] == 43_146
    assert plan["period_ns"] == 4_232_028
    assert delivery.holdout(train, plan, "run228", captures["run228"]) == {
        "capture": "run228",
        "steps": 6,
        "min_ns": 4_230_472,
        "max_ns": 4_231_244,
        "median_ns": 4_230_530.5,
        "min_slack_ns": 101,
    }
    grouped = delivery.search({"run217": captures["run217"]}, guard_ns=1430)
    assert grouped["sender_floor_ns"][12] == grouped["budget_ns"][12] == 59_154
    assert plan["sender_floor_ns"][12] == 0
    with pytest.raises(ValueError, match="different image"):
        delivery.menus({**train, "run227": captures["run227"]})
    assert not {"run215", "run219", "run222", "run224", "run225", "run237"} & set(captures)


def test_consumer_price_follows_the_ffn_store(captures):
    train = {name: captures[name] for name in ("run223", "run236")}
    menus, _ = delivery.menus(train)
    # Identical sparse operators now see different producer layouts.
    items = menus[15]
    assert len(items) == len({o.producer for o in items}) == 2
    assert len({strict.site(o.window) for o in items}) == 1
    for item in items:
        assert item.service_ns == max(row[15].measured_ns for row in train[item.source])
    # Independent full-calendar extraction agrees with the private launcher.
    plan = delivery.search(train, guard_ns=1460)
    assert plan["period_ns"] == 4_143_996
    for i, source in enumerate(plan["sources"][1:], 1):
        assert strict.site(train[source][0][i - 1]) == plan["profiles"][i - 1]


def test_holdout_checks_operator_provenance(captures):
    train = {"run223": captures["run223"]}
    plan = delivery.search(train, guard_ns=1420)
    changed = list(plan["producers"])
    changed[15] = (0, 0)
    with pytest.raises(ValueError, match="predecessor"):
        delivery.holdout(train, dict(plan, producers=changed), "run228", captures["run228"])


@pytest.mark.parametrize(
    ("sample", "holdout", "end", "median", "margin"),
    [
        ("run236", "run241", 4_142_358, 4_140_918, 134),
        ("run247", "run248", 4_074_618, 4_073_129.5, 595),
    ],
)
def test_vector_store_holdouts(captures, sample, holdout, end, median, margin):
    train = {sample: captures[sample]}
    plan = delivery.search(train, guard_ns=1460)
    assert plan["period_ns"] == end
    assert plan["exposed_ns"] == (517_776 if sample == "run247" else 513_780)
    observed = delivery.holdout(train, plan, holdout, captures[holdout])
    assert observed["steps"] == 6
    assert observed["median_ns"] == median
    assert observed["min_slack_ns"] == margin


def test_stale_sum_on_repeat_excludes_the_sender(captures):
    assert "run243" not in captures
    with pytest.raises(ValueError, match="advance"):
        delivery.menus({"run240": captures["run240"]})
    assert delivery.strict_search.visibility_exclusions(captures["run240"][0]) == (12,)


@pytest.mark.parametrize("order", [("run239", "run240"), ("run240", "run239")])
def test_visibility_applies_to_every_donor(captures, order):
    training = {name: captures[name] for name in order}
    with pytest.raises(ValueError, match="unsafe producer advances"):
        delivery.strict_search.search(
            training, guard_ns=1460, startup_ns=14500, observed_edges=True
        )
    with pytest.raises(ValueError, match="unsafe consumer advance"):
        delivery.menus(training)


def test_tighter_donor_pair_uses_zero_advance_at_the_corrected_site(captures):
    train = {k: captures[k] for k in ("run247", "run248")}
    plan = delivery.search(train, guard_ns=1080)
    assert plan["advance_cycles"][12] == 0
    assert plan["period_ns"] == 4_054_422
    assert plan["exposed_ns"] == 517_776
    obs = delivery.holdout(train, plan, "run267", captures["run267"])
    assert obs["median_ns"] == 4_052_657
    assert obs["min_slack_ns"] == 162


@pytest.mark.parametrize("name", ["run251", "run252", "run253", "run261", "run266"])
def test_partition_and_page_prices_remain_separate(captures, name):
    train = {name: captures[name]}
    if name in {"run252", "run253"}:
        with pytest.raises(ValueError, match="advance"):
            delivery.menus(train)
    else:
        plan = delivery.search(train, guard_ns=1460)
        assert [strict.site(w) for w in train[name][0]] == plan["profiles"]


def test_guard_floor_is_local_and_never_removes_coverage(captures):
    training = {name: captures[name] for name in ("run247", "run248", "run267", "run286")}
    original = delivery.search(training, guard_ns=1000)
    policy = {10: 1460, 14: 1460, 79: 1460, 33: 500}
    result = delivery.search(training, guard_ns=1000, site_guards=policy)
    assert result["period_ns"] == 4_045_206
    obs = delivery.holdout(training, result, "run301", captures["run301"])
    assert obs["steps"] == 6
    assert obs["median_ns"] == 4_043_436
    assert obs["min_slack_ns"] == 48
    assert result["exposed_ns"] == 517_776
    assert result["site_guard_ns"] == [1460 if i in (10, 14, 79) else 1000 for i in range(91)]
    assert result["profiles"] == original["profiles"]
    assert [
        i
        for i, (a, b) in enumerate(zip(original["budget_ns"], result["budget_ns"], strict=True))
        if a != b
    ] == [10, 14, 79]
    for invalid in ({91: 20}, {-1: 20}, {15: -2}):
        with pytest.raises(ValueError, match="site guard"):
            delivery.search(training, guard_ns=1000, site_guards=invalid)


def test_transition_floors_cover_consumers_only(captures):
    training = {
        k: captures[k] for k in ("run247", "run248", "run267", "run286", "run301", "run321")
    }
    edge = (13, "gdn_project", "ffn_pair", 1380)
    sites = {
        10: 1460,
        14: 1460,
        79: 1460,
        13: 1880,
        17: 1460,
        20: 1460,
        78: 1650,
        84: 1650,
        30: 1460,
    }
    plan = delivery.search(training, guard_ns=1000, site_guards=sites, edge_guards=[edge])
    assert plan["period_ns"] == 4_035_990
    obs = delivery.holdout(training, plan, "run326", captures["run326"])
    assert obs["median_ns"] == 4_034_286.5
    assert obs["min_slack_ns"] == 508
    assert obs["steps"] == 6
    prices = plan["site_guard_ns"]
    assert prices[12] == 1000
    assert prices[14] == 1460
    assert prices[16] == 1000
    assert prices[18] == 1380
    assert prices[84] == 1650
    for invalid in [
        (0, *edge[1:]),
        (91, *edge[1:]),
        (*edge[:3], -1),
        (13, "gdn_project", "gdn_project", 1000),
    ]:
        with pytest.raises(ValueError, match="edge guard"):
            delivery.search({"run321": captures["run321"]}, guard_ns=1000, edge_guards=[invalid])


def test_retime_decoder_after_recurrent_input(captures):
    train = {k: captures[k] for k in ("run335", "run351", "run352")}
    guards = {
        4: 11500,
        10: 1460,
        11: 5600,
        12: 2600,
        13: 1880,
        14: 1880,
        17: 1460,
        19: 2280,
        20: 1460,
        30: 1460,
        33: 1460,
        51: 1460,
        71: 2480,
        72: 1460,
        78: 1650,
        79: 1460,
        84: 1650,
    }
    plan = delivery.search(
        train,
        guard_ns=1000,
        site_guards=guards,
        edge_guards=[(13, "gdn_project", "ffn_pair", 1380)],
    )
    assert plan["period_ns"] == 4_019_838
    assert plan["exposed_ns"] == 524_478
    assert plan["profiles"][5][1] == 65580
    assert sum(key[1] == 851997 for key in plan["profiles"]) == 39
    obs = delivery.holdout(train, plan, "run358", captures["run358"])
    assert obs["median_ns"] == 4_018_008.5
    assert obs["min_slack_ns"] == 332
    assert obs["steps"] == 6


def test_folded_delivery_keeps_the_sender_and_reader_together(captures):
    from dataclasses import replace

    from examples.v100_cc1_n3000_v1 import strict_search

    a = captures["run363"][0]
    b = captures["run373"][0]
    c = captures["run374"][0]
    for row in (a, b, c):
        assert sum(w.paired for w in row) == 78
        assert sum(w.append_bytes for w in row) == 319_488
        assert not strict_search.visibility_exclusions(row)
        assert not row[8].advance_cycles and not row[12].advance_cycles
        assert strict.unqualified_wave(replace(row[12], advance_cycles=363))
        assert strict.unqualified_wave(replace(row[13], advance_cycles=362))
    assert strict.qualified_pair(a[13], a[14])
    assert strict.qualified_pair(b[13], b[14])
    assert strict.qualified_pair(c[13], c[14])
    assert not strict.qualified_pair(b[13], c[14])
    assert not strict.qualified_pair(c[13], b[14])
    assert not strict.qualified_pair(a[13], c[14])
    mixed = list(c)
    mixed[14] = replace(c[14], variant_id=b[14].variant_id)
    with pytest.raises(ValueError, match="unmeasured reader"):
        strict.shape(mixed)
    with pytest.raises(ValueError, match="different image"):
        delivery.menus({k: captures[k] for k in ("run358", "run362")})


def test_retained_sums_charge_the_wire_once(captures):
    from examples.v100_cc1_n3000_v1 import layout_cost

    delta = layout_cost.delivery(captures["run360"], captures["run361"])
    assert delta["producer_sites"] == list(range(11, 89))
    assert delta["reader_sites"] == list(range(12, 90))
    assert delta["exposed_wire_delta_ns"] == 21_060
    assert delta["median_wire_and_reader_delta_ns"] == -18_420.5
    assert [t["reader_ns"] for t in delta["step_deltas"]] == [-46_860, -32_101]
    for t in delta["step_deltas"]:
        assert t["last_ns"] == t["wire_and_reader_ns"] + t["other_service_ns"] + t["unused_ns"]
    with pytest.raises(ValueError, match="step counts"):
        layout_cost.delivery(captures["run362"], captures["run361"])
    with pytest.raises(ValueError, match="identical returns"):
        layout_cost.delivery(captures["run361"], captures["run364"])


def test_folded_plan_replays_all_six_held_out_steps(captures):
    training = {"run374": captures["run374"]}
    plan = delivery.search(
        training,
        guard_ns=1000,
        site_guards={
            4: 11500,
            11: 5600,
            12: 2600,
            19: 2280,
            71: 2480,
            33: 1460,
            72: 1460,
            51: 1460,
            14: 1880,
            10: 1460,
            79: 1460,
            13: 1880,
            17: 1460,
            20: 1460,
            78: 1650,
            84: 1650,
            30: 1460,
        },
    )
    assert plan["period_ns"] == 3_996_756
    assert plan["exposed_ns"] == 669_564
    assert plan["sender_floor_ns"][5] == 43146
    assert sum(plan["paired"]) == 78
    assert plan["advance_cycles"].count(363) == 77
    assert delivery.holdout(training, plan, "run380", captures["run380"]) == {
        "capture": "run380",
        "steps": 6,
        "median_ns": 3995573,
        "min_ns": 3995541,
        "max_ns": 3995604,
        "min_slack_ns": 82,
    }


def test_run403_replay_uses_only_the_earlier_capture(captures):
    training = {"run402": captures["run402"]}
    plan = delivery.search(
        training,
        guard_ns=1000,
        site_guards={
            4: 11500,
            10: 1460,
            11: 5600,
            12: 2600,
            13: 1880,
            14: 1880,
            17: 1460,
            18: 1710,
            19: 2280,
            20: 1460,
            27: 1350,
            29: 1360,
            30: 1460,
            33: 1460,
            36: 1360,
            38: 1280,
            42: 1670,
            43: 1360,
            44: 1670,
            48: 1670,
            49: 1670,
            51: 1460,
            67: 1280,
            68: 1360,
            71: 2480,
            72: 1460,
            77: 1360,
            78: 1650,
            79: 1460,
            84: 3480,
            86: 1210,
            90: 1860,
        },
    )
    assert plan["period_ns"] == 3944232
    assert plan["exposed_ns"] == 637686
    assert plan["advance_cycles"].count(432) == 77
    assert not plan["advance_cycles"][8] and not plan["advance_cycles"][12]
    assert delivery.holdout(training, plan, "run403", captures["run403"]) == {
        "capture": "run403",
        "steps": 6,
        "median_ns": 3942352.5,
        "min_ns": 3942252,
        "max_ns": 3943291,
        "min_slack_ns": 207,
    }


def test_launch_overlap_is_specific_to_observed_readers(captures):
    from dataclasses import replace

    from examples.v100_cc1_n3000_v1 import strict_search

    plain = captures["run404"][0]
    root = captures["run406"][0]
    for row in (plain, root):
        assert not strict_search.visibility_exclusions(row)
        assert strict.qualified_pair(row[13], row[14])
        assert strict.unqualified_wave(replace(row[13], advance_cycles=688))
        assert strict.unqualified_wave(replace(row[13], advance_cycles=559))
        assert strict.unqualified_wave(replace(row[13], front_end=22))
    assert not strict.qualified_pair(plain[13], root[14])
    assert not strict.qualified_pair(root[13], plain[14])
    mixed = list(root)
    mixed[14] = replace(mixed[14], variant_id=captures["run421"][0][14].variant_id)
    with pytest.raises(ValueError, match="unmeasured reader"):
        strict.shape(mixed)
    assert "run405" not in captures and "run398" not in captures


def test_grouped_leaves_keep_all_layouts_with_no_advance(captures):
    for n, code in ((421, 5), (422, 6), (423, 4), (424, 7)):
        name = f"run{n}"
        row = captures[name][0]
        assert all(
            strict.lowering(w.key, *strict.site(w))["fold_quarter"] == code for w in row[12:90]
        )
        assert all(w.advance_cycles == 0 for w in row if w.paired)
        assert delivery.menus({name: captures[name]})[0][13][0].source == name


def test_run407_replay_uses_only_the_earlier_capture(captures):
    training = {"run406": captures["run406"]}
    plan = delivery.search(
        training,
        guard_ns=1000,
        site_guards={
            4: 11500,
            10: 1460,
            11: 5600,
            12: 2600,
            13: 1880,
            14: 1880,
            17: 1460,
            18: 1710,
            19: 2280,
            20: 1460,
            27: 1350,
            29: 1360,
            30: 1460,
            33: 1460,
            36: 1360,
            38: 1280,
            42: 1670,
            43: 1360,
            44: 1670,
            48: 1670,
            49: 1670,
            51: 1460,
            67: 1280,
            68: 1360,
            71: 2480,
            72: 1460,
            77: 1360,
            78: 1650,
            79: 1460,
            84: 3480,
            86: 1210,
            90: 1860,
        },
    )
    assert plan["period_ns"] == 3865734
    assert plan["exposed_ns"] == 578550
    assert plan["advance_cycles"].count(560) == 77
    assert not plan["advance_cycles"][8] and not plan["advance_cycles"][12]
    assert delivery.holdout(training, plan, "run407", captures["run407"]) == {
        "capture": "run407",
        "steps": 6,
        "median_ns": 3863916.0,
        "min_ns": 3863824,
        "max_ns": 3864046,
        "min_slack_ns": 37,
    }


def test_run449_replay_uses_only_the_earlier_capture(captures):
    training = {"run439": captures["run439"]}
    plan = delivery.search(
        training,
        guard_ns=1000,
        site_guards={
            4: 11500,
            10: 1460,
            11: 5600,
            12: 2600,
            13: 1880,
            14: 1880,
            17: 1460,
            18: 1710,
            19: 2280,
            20: 1460,
            21: 1290,
            27: 1350,
            29: 1360,
            30: 1460,
            33: 1460,
            36: 1360,
            38: 1280,
            42: 1670,
            43: 1360,
            44: 1670,
            48: 1670,
            49: 1670,
            51: 1460,
            56: 1320,
            67: 1280,
            68: 1360,
            71: 2480,
            72: 1460,
            77: 1580,
            78: 1650,
            79: 1460,
            84: 3480,
            86: 1210,
            88: 1390,
            90: 1860,
        },
    )
    assert plan["period_ns"] == 3830742
    assert plan["exposed_ns"] == 578550
    assert plan["advance_cycles"].count(560) == 77
    assert not plan["advance_cycles"][8] and not plan["advance_cycles"][12]
    assert delivery.holdout(training, plan, "run449", captures["run449"]) == {
        "capture": "run449",
        "steps": 6,
        "median_ns": 3828863.0,
        "min_ns": 3828826,
        "max_ns": 3829673,
        "min_slack_ns": 100,
    }


def test_run499_replay_uses_only_the_earlier_capture(captures):
    training = {"run496": captures["run496"]}
    plan = delivery.search(
        training,
        guard_ns=1000,
        site_guards={
            4: 11500,
            9: 1340,
            10: 1460,
            11: 5600,
            12: 2600,
            13: 1880,
            14: 1880,
            17: 1460,
            18: 1710,
            19: 2280,
            20: 1460,
            21: 1660,
            23: 1270,
            27: 1350,
            28: 1450,
            29: 1360,
            30: 1460,
            33: 1460,
            36: 1360,
            38: 1560,
            40: 1460,
            42: 1670,
            43: 1360,
            44: 1670,
            45: 1220,
            48: 1670,
            49: 1670,
            50: 1650,
            51: 1460,
            54: 1460,
            56: 1320,
            57: 1660,
            63: 1990,
            67: 1280,
            68: 1360,
            71: 2480,
            72: 1460,
            77: 1580,
            78: 1650,
            79: 1460,
            81: 1860,
            84: 3480,
            86: 1210,
            88: 1390,
            89: 1280,
            90: 1860,
        },
    )
    assert plan["period_ns"] == 3799974
    assert plan["exposed_ns"] == 578550
    assert plan["advance_cycles"].count(560) == 77
    assert not plan["advance_cycles"][8] and not plan["advance_cycles"][12]
    assert delivery.holdout(training, plan, "run499", captures["run499"]) == {
        "capture": "run499",
        "steps": 6,
        "median_ns": 3798154.5,
        "min_ns": 3798098,
        "max_ns": 3798388,
        "min_slack_ns": 190,
    }


def test_run795_keeps_the_full_eight_rank_schedule(captures):
    from statistics import median

    from examples.v100_cc1_n3000_v1 import live

    assert {"run791", "run792", "run793", "run794"}.isdisjoint(captures)
    training = {n: captures[n] for n in ("run638", "run634")}
    plan = delivery.search(
        training,
        guard_ns=780,
        site_guards={
            2: 1280,
            4: 11500,
            5: 1450,
            8: 1650,
            11: 5600,
            12: 1650,
            24: 1030,
            27: 1350,
            33: 990,
            34: 890,
            37: 990,
            38: 950,
            41: 1350,
            43: 1030,
            45: 1090,
            48: 1100,
            49: 1430,
            57: 1090,
            58: 890,
            59: 1320,
            60: 2230,
            61: 990,
            65: 1090,
            68: 1220,
            70: 1100,
            80: 1450,
            81: 1220,
            89: 1750,
            90: 1260,
        },
    )
    assert plan["period_ns"] == 3_766_800
    assert plan["exposed_ns"] == 580_086
    rows = captures["run795"]
    assert delivery.holdout(training, plan, "run795", rows) == {
        "capture": "run795",
        "steps": 12,
        "median_ns": 3_765_162.5,
        "min_ns": 3_765_040,
        "max_ns": 3_765_351,
        "min_slack_ns": 46,
    }
    records = [live.summarize(row) for row in rows]
    assert {r["reserved_ns"] - r["overlap_ns"] for r in records} == {580_086}
    assert median(r["sum_group_max_ns"] for r in records) == 3_005_756
    assert median(r["sum_dispatch_max_ns"] for r in records) == 7_898.5
