"""Measured CC1 release overlap, pricing isolation and layout eligibility."""

from dataclasses import replace
from itertools import pairwise

import pytest

from examples.v100_cc1_n3000_v1 import graph, live, pipeline


@pytest.fixture(scope="module")
def data():
    return pipeline.campaigns()


@pytest.fixture(scope="module")
def options():
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    return {"guard_ns": 1800, "startup_ns": 24000}


def test_release_overlap_preserves_physical_reservations(data):
    for name, steps in data.items():
        assert {row[0].tied for row in steps} == {0, 1}, name
        assert len({graph.shape(row) for row in steps}) == 1
        for row in steps:
            stats = live.summarize(row)
            overlap = sum(w.advance_cycles + w.prearm_cycles for w in row) * 6
            assert stats.get("overlap_ns", 0) == overlap
            assert (
                stats["sum_group_max_ns"] + stats["reserved_ns"] - overlap + stats["remaining_ns"]
                == stats["last_tag_ns"]
            )
            for a, b in pairwise(row):
                if a.groups:
                    assert a.join_cycles > 0
                    assert b.release_ns == a.arm_ns + a.reserved_ns - a.overlap_ns
                else:
                    assert not a.overlap_ns
    baseline = data["run66"][0]
    assert "overlap_ns" not in live.summarize(baseline)
    early = data["run67"][0]
    assert live.summarize(early)["overlap_ns"] == 88 * 400 * 6
    assert live.summarize(early)["scheduled_ns"] == 5089560
    assert early[1].join_cycles == 24
    assert early[1].reserved_ns == (624 + 3 * 8 * 17 + 632 + 24) * 6


def test_incompatible_dates_and_launch_policies(data):
    row = data["run67"][0]
    for name in ("run70", "run71", "run73"):
        other = data[name][0]
        assert graph.shape(other) != graph.shape(row)
        with pytest.raises(ValueError, match="different graph"):
            live.price([row, other])
        with pytest.raises(ValueError, match="launch configuration or advance"):
            graph.price({n: data[n] for n in ("run67", name)})
    for i, change in (
        (1, {"advance_cycles": -1}),
        (1, {"advance_cycles": row[1].reserved_ns // 6}),
        (1, {"advance_cycles": 399}),
        (2, {"advance_cycles": 1}),
        (1, {"front_end": 1}),
        (1, {"smem_style": 3}),
    ):
        trace = list(row)
        trace[i] = replace(trace[i], **change)
        with pytest.raises(ValueError):
            graph.shape(trace)


def test_direct_writer_requires_a_matching_producer(data, options):
    row = data["run67"][0]
    ffn, gdn, sparse = row[8], row[5], row[15]

    def writer(w, extra=0):
        mask = w.site_mask | graph.DIRECT | extra
        return replace(w, site_mask=mask, kernel_mask=w.kernel_mask | mask)

    m = graph.site(writer(ffn, graph.FFN_DOWN))
    n = graph.site(writer(gdn))
    assert m & graph.DIRECT and n & graph.DIRECT
    assert graph.site(data["run75"][0][5]) == n
    assert graph.site(data["run75"][0][8]) == m | graph.GATE
    assert graph.allowed([m, n]) == {m, n}
    assert graph.allowed([m, n], allow_push=False) == set()
    assert graph.allowed([m, n], allow_direct=False) == set()
    assert graph.allowed([m, n], scaled_experts=False) == {n}
    for w in (
        writer(ffn),
        writer(gdn, graph.RECURRENT),
        writer(sparse),
        writer(data["run66"][0][8]),
    ):
        with pytest.raises(ValueError, match="direct page"):
            graph.site(w)


def test_fused_norm_uses_its_packed_pair_layout(data, options):
    original = data["run67"][0][13]
    mask = original.site_mask | graph.NORM_DOWN
    fused = replace(original, kernel_mask=mask, site_mask=mask)
    assert graph.site(fused) == mask
    assert graph.allowed([mask]) == {mask}
    for bad in (
        mask & ~graph.COLLECT,
        mask & ~graph.UP,
        mask | graph.DOWN,
        mask | graph.MIXER,
    ):
        with pytest.raises(ValueError, match="fused RMS"):
            graph.site(replace(fused, site_mask=bad, kernel_mask=bad))
        assert graph.allowed([bad]) == set()
    for changes in ({"packed": 1}, {"fusion": "collect_rms"}):
        with pytest.raises(ValueError, match="fused RMS"):
            graph.site(replace(fused, **changes))


def test_registered_implementations(data, options):
    observed = {
        graph.site(w) for name in ("run66", "run68", "run69", "run74") for w in data[name][0]
    }
    assert all(
        any(mask & bit for mask in observed)
        for bit in (graph.MIXER, graph.FFN_DOWN, graph.GATE, graph.SELECTOR)
    )
    assert graph.allowed(observed) == observed
    assert graph.allowed(observed, scaled_experts=False) == {
        m for m in observed if not m & (graph.EXPERT | graph.FFN_DOWN | graph.GATE)
    }
    assert graph.allowed(observed, scaled_sparse=False) == {
        m for m in observed if not m & (graph.SPARSE | graph.SELECTOR)
    }


def test_measured_site_pricing_and_calendar(data, options):
    training = {name: data[name] for name in ("run67", "run74")}
    choice = pipeline.search(training, **options)
    template = training["run67"][0]
    assert choice["mixed_layouts"]
    assert choice["price_scope"] == "measured_profile"
    assert choice["overlap_ns"] == 211200
    assert max(choice["choice_counts"]) == 2
    plan = pipeline.calendar(template, choice)
    for i, (mask, cost, source) in enumerate(
        zip(choice["masks"], choice["prices"], choice["sources"], strict=True)
    ):
        assert (cost, source) == max(
            (max(row[i].ranks_ns), name)
            for name, steps in training.items()
            for row in steps
            if graph.site(row[i]) == mask
        )
        w = template[i]
        if w.groups:
            _, _, arm, lead, drain, join = plan[i]
            assert join > 0
            retired = arm + lead + 8 * 17 * w.groups * 6 + drain
            assert plan[i + 1][0] == retired + join - w.advance_cycles * 6
    assert live.align(plan[-1][1]) == choice["period_ns"]
    with pytest.raises(ValueError, match="training"):
        pipeline.validate(data, choice, "run74")
    with pytest.raises(ValueError, match="different graph"):
        pipeline.validate(data, choice, "run70")


def test_exploration_uses_worst_across_advances(data, options):
    training = {name: data[name] for name in ("run67", "run71")}
    with pytest.raises(ValueError, match="advance"):
        pipeline.search(training, **options)
    with pytest.raises(ValueError, match="advance"):
        pipeline.search({"run67": training["run67"]}, advance_cycles=596, **options)
    choice = pipeline.explore(training, advance_cycles=540, **options)
    assert choice["price_scope"] == "worst_across_advances"
    assert choice["overlap_ns"] == 88 * 540 * 6
    for i, mask in enumerate(choice["masks"]):
        assert choice["prices"][i] == max(
            row[i].measured_ns
            for steps in training.values()
            for row in steps
            if graph.site(row[i]) == mask
        )
    for name in ("run70", "run73"):
        with pytest.raises(ValueError, match="launch configuration"):
            pipeline.explore({**training, name: data[name]}, advance_cycles=540, **options)
    with pytest.raises(ValueError, match="reservation"):
        pipeline.explore(training, advance_cycles=10000, **options)


def test_compare_profiles_excludes_screened_holdouts(data, options):
    training = {name: data[name] for name in ("run67", "run70", "run71", "run73")}
    choice = pipeline.best(training, **options)
    assert len(choice["training"]) == 1
    assert choice["screened"] == sorted(training)
    assert set(choice["sources"]) == set(choice["training"])
    for name in training:
        with pytest.raises(ValueError, match="training"):
            pipeline.validate(data, choice, name)


@pytest.mark.parametrize(
    "capture,scheduled,median_ns,slack,overlap",
    [
        ("run85", 4340982, 4339613, 626, 296280),
        ("run100", 4138572, 4137252, 372, 302688),
        ("run101", 3996630, 3995272, 562, 300600),
        ("run108", 3926058, 3924857, 18, 322944),
        ("run112", 3871848, 3870216, 252, 318324),
        ("run121", 3799266, 3797882, 214, 332208),
        ("run122", 3798054, 3797037, 390, 332100),
        ("run123", 3799266, 3797837, 188, 332208),
        ("run124", 3798054, 3796863, 502, 332100),
        ("run126", 3798882, 3796832, 137, 332100),
    ],
)
def test_identical_held_out_releases(data, options, capture, scheduled, median_ns, slack, overlap):
    plan, observed = pipeline.replay(data, capture)
    assert plan["period_ns"] == scheduled
    assert observed["median_tag_ns"] == median_ns
    assert observed["min_slack_ns"] == slack
    assert observed["overlap_ns"] == plan["overlap_ns"] == overlap
    assert capture not in plan["training"]
    if capture == "run112":
        assert plan["guards"][5] == 4300
        assert plan["guards"][11] == 2500
        assert plan["guards"][15] == 3600
        assert plan["guards"][13] == 1600
        stats = pipeline.account(data[capture])
        assert stats["net_wire_ns"] == 518460
        assert stats["card_release_to_send_ns"] == 7704
        assert stats["gpu_ns"] == 3159828
        changed = dict(plan, sources=["unknown"] * 91)
        with pytest.raises(ValueError, match="training price"):
            pipeline.validate(data, changed, capture)


def test_physical_contracts(data, options):
    row = data["run113"][0]
    shared = graph.site(row[13])
    assert shared & graph.SMALL and shared & graph.HALF_TILE
    assert not graph.site(row[14]) & graph.HALF_TILE
    assert graph.site(row[15]) & graph.SPARSE_PAGE
    for mask in [
        shared & ~graph.DIRECT,
        shared | graph.CACHE,
        (shared | graph.PAIR_UP) & ~graph.SMALL,
        shared | graph.NORM_DOWN,
    ]:
        assert not graph.allowed({mask})
        with pytest.raises(ValueError):
            graph.site(replace(row[13], site_mask=mask, kernel_mask=row[13].kernel_mask | mask))
    for guards in [{91: 1000}, {-1: 50}, {1: -100}]:
        with pytest.raises(ValueError, match="allowance"):
            pipeline.search({"run113": data["run113"]}, site_guards=guards, **options)
    assert set(data).isdisjoint(
        {
            "run65",
            "run77",
            "run82",
            "run87",
            "run91",
            "run103",
            "run105",
            "run106",
            "run114",
            "run115",
            "run116",
            "run120",
            "run125",
        }
    )


def test_balance_prices_only_accepted_steps_and_respects_tick_rounding(data, options):
    training = {"run122": data["run122"]}
    row = training["run122"][0]
    plan = pipeline.balance(
        training, startup_ns=14500, site_floors={5: 4300, 11: 2500}, sparse_guard_ns=2200
    )
    assert plan["period_ns"] == 3799938
    assert plan["guard_ns"] == 1229
    assert plan["guards"][5] == 4300
    assert plan["guards"][15] == 2200
    assert plan["advance_cycles"] == [w.advance_cycles for w in row]
    assert live.align(pipeline.calendar(row, plan)[-1][1]) == plan["period_ns"]
    larger = {**plan, "guards": [max(g, 1230) for g in plan["guards"]]}
    assert graph._calendar(row, larger)[1] >= live.TARGET_NS
    with pytest.raises(graph.NoSchedule):
        pipeline.balance(training, startup_ns=14500, deadline_ns=1000)
    with pytest.raises(ValueError):
        pipeline.balance(training, startup_ns=14500, advance_cycles=500)


@pytest.mark.parametrize("original,repeat", [("run121", "run123"), ("run122", "run124")])
def test_repeat_uses_original_prices_guards_and_inputs(data, options, original, repeat):
    first = pipeline.replay(data, original)[0]
    rerun = pipeline.replay(data, repeat)[0]
    assert first == rerun
    assert len(data[repeat]) == 5
    assert len(data[original]) == 3
    assert all(
        live.summarize(s)["last_tag_ns"] < live.TARGET_NS for s in data[original] + data[repeat]
    )
    assert all(not live.summarize(s)["missed"] for s in data[original] + data[repeat])
