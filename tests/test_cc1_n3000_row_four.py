"""A new folded layout needs a measured complete parent and its own observations."""

from dataclasses import replace

import pytest

from examples.v100_cc1_n3000_v1 import strict


def test_signed_row_layouts_require_the_correct_parent():
    sites = ((12, "ffn_pair"), (13, "gdn_project"), (15, "sparse_project"), (89, "vocab_pick"))
    for group, key in sites:
        mask, ident = strict.paired_site(group, True, False, True, 2, 3)
        original = strict.lowering(key, mask, ident)
        for code in (1, 2, 3):
            variant = ident | (code << 60)
            assert strict.lowering(key, mask, variant) == dict(original, row_four=code)
            for bit in (42, 52, 53, 54, 56, 58):
                with pytest.raises(ValueError):
                    strict.lowering(key, mask, variant ^ (1 << bit))


def test_four_row_rewrites_have_no_inherited_price_or_advance():
    pytest.importorskip("egglog")
    from examples.v100_cc1_n3000_v1 import strict_search

    rows = strict.campaigns()["run435"]
    keys = {
        (i, rows[0][i].site_mask, rows[0][i].variant_id | (3 << 52) | (code << 60))
        for code in (1, 2, 3)
        for i in range(12, 90)
    }
    assert strict_search.equivalent(keys, rows[0]) == keys
    menu = strict.price({"run435": rows})
    for i, mask, variant in keys:
        assert (mask, variant) not in menu[i]
        if i not in (12, 89):
            candidate = replace(rows[0][i], variant_id=variant, advance_cycles=560)
            assert strict.unqualified_wave(candidate)


def test_signed_transpose_and_scaled_activation_require_complete_parents():
    cases = ((12, "ffn_pair"), (13, "gdn_project"), (15, "sparse_project"), (89, "vocab_pick"))
    for i, key in cases:
        mask, parent = strict.paired_site(i, True, False, True, 2, 3)
        for code in (4, 5, 6, 7):
            v = parent | (code << 60)
            if code < 6:
                assert strict.lowering(key, mask, v)["lane_layout"] == code - 3
            elif i == 12:
                assert strict.lowering(key, mask, v)["recoded_ffn"] == code - 5
            else:
                with pytest.raises(ValueError):
                    strict.lowering(key, mask, v)
            with pytest.raises(ValueError):
                strict.lowering(key, mask, v ^ (1 << 52))
        if i in (13, 15):
            assert strict.lowering(key, mask, parent | (1 << 59))["scaled_activation"] == 1


def test_fused_entry_does_not_inherit_launch_or_wire_credit():
    pytest.importorskip("egglog")
    from examples.v100_cc1_n3000_v1 import delivery_search

    data = strict.campaigns()
    for n in (551, 561, 571, 581):
        rows = data[f"run{n}"]
        row = rows[0]
        assert row[1].drain_cycles == 888
        assert all(w.advance_cycles == 0 for w in row)
        assert strict.schedule_floor_ns(row[5]) == 43146
        with pytest.raises(ValueError, match="different image, commands"):
            delivery_search.menus({"candidate": rows, "control": data["run585"]})
    for n in (540, 545, 591, 592):
        assert f"run{n}" not in data


def test_entry_consumer_credits_are_scoped_to_resident_set_image_and_drain():
    rows = strict.campaigns()
    for n in (632, 633, 634):
        row = rows[f"run{n}"][0]
        assert not any(strict.unqualified_wave(w) for w in row)
        for w in row:
            if not w.advance_cycles:
                continue
            assert strict.unqualified_wave(replace(w, front_end=25))
            assert strict.unqualified_wave(replace(w, front_end=29))
            assert strict.unqualified_wave(replace(w, image_id=9))
            assert strict.unqualified_wave(replace(w, drain_cycles=w.drain_cycles + 1))
    for n, profile in ((587, 31), (606, 32), (612, 33)):
        assert rows[f"run{n}"][0][0].front_end == profile


def test_compact_entry_prices_replay_both_inputs_and_preserve_early_return_edges():
    pytest.importorskip("egglog")
    pytest.importorskip("ortools")
    from examples.v100_cc1_n3000_v1 import delivery_search

    data = strict.campaigns()
    candidates = {f"run{n}": data[f"run{n}"] for n in (631, 632, 633, 634)}
    plan = delivery_search.search(candidates, guard_ns=1000)
    assert plan["front_end"] == 30
    assert len(plan["profiles"]) == 91
    assert plan["advance_cycles"][12] == 0
    assert all(plan["advance_cycles"][i] in (0, 363, 432, 560) for i in range(11, 89))


def test_reordered_keys_require_the_same_parent_and_separate_clocks():
    data = strict.campaigns()
    for n, front in ((641, 35), (662, 34)):
        row = data[f"run{n}"][0]
        assert row[0].front_end == front
        assert strict.schedule_floor_ns(row[5]) == 43146
        changed = [w for w in row if w.key == "sparse_project"]
        assert len(changed) == 10
        for w in changed:
            assert strict.lowering(w.key, *strict.site(w))["sparse_tail"] == 7
            assert strict.unqualified_wave(replace(w, advance_cycles=560))
            with pytest.raises(ValueError):
                strict.lowering(w.key, w.site_mask, w.variant_id ^ (1 << 52))
    for n in (635, 636, 637):
        assert f"run{n}" not in data


def test_launch_grid_and_resident_placement_have_separate_service_prices():
    pytest.importorskip("egglog")
    from examples.v100_cc1_n3000_v1 import delivery_search

    data = strict.campaigns()
    for profile, n in enumerate((671, 673, 675, 677, 681, 691), 36):
        rows = data[f"run{n}"]
        assert rows[0][0].front_end == profile
        assert all(not w.advance_cycles for row in rows for w in row)
        assert strict.schedule_floor_ns(rows[0][5]) == 43146
        assert strict.unqualified_wave(replace(rows[0][14], advance_cycles=560))
        with pytest.raises(ValueError, match="different image, commands"):
            delivery_search.menus({"candidate": rows, "control": data["run631"]})


def test_panel_router_requires_matched_gate_and_upper():
    pytest.importorskip("egglog")
    from examples.v100_cc1_n3000_v1 import delivery_search

    rows = strict.campaigns()["run691"]
    delivery_search.menus({"alternative": rows})
    for row in rows:
        panels = [
            w.group for w in row if strict.lowering(w.key, *strict.site(w)).get("panel_layout")
        ]
        assert panels == list(range(12, 89, 2))
        m, v = strict.site(row[14])
        for bit in (44, 48, 52):
            with pytest.raises(ValueError, match="panel"):
                strict.lowering("ffn_pair", m, v ^ (1 << bit))


def test_bank_choice_optimizes_every_complete_program_independently():
    pytest.importorskip("egglog")
    pytest.importorskip("ortools")
    from examples.v100_cc1_n3000_v1 import bank_search, delivery_search

    data = strict.campaigns()
    training = {k: data[k] for k in ("run631", "run691", "run711")}
    result = bank_search.search(training, guard_ns=1500)
    baseline = [delivery_search.search({k: rows}, guard_ns=1500) for k, rows in training.items()]
    assert result["selected"] == min(baseline, key=lambda p: p["period_ns"])
    assert len(result["comparison"]) == 3
    assert all(row["steps"] == 2 for row in result["comparison"])
    winner = result["selected"]
    assert set(winner["sources"]) == set(winner["training"])
    with pytest.raises(ValueError, match="different image"):
        bank_search.search(dict(training, prior=data["run190"]), guard_ns=1500)
    with pytest.raises(ValueError, match="no bank"):
        bank_search.search({}, guard_ns=1500)


def test_upper_table_qualified_only_on_the_compiled_pair():
    data = strict.campaigns()
    for n, clocks in ((712, 363), (713, 432), (714, 560)):
        examples = data[f"run{n}"]
        for row in examples:
            assert row[0].front_end == 42
            assert row[12].advance_cycles == 0
            assert sum(w.paired and w.advance_cycles == clocks for w in row) == 77
            assert not any(strict.unqualified_wave(w) for w in row)
            example = row[14]
            assert strict.qualified_pair(example, row[15])
            assert not strict.qualified_pair(example, replace(row[15], front_end=30))
            assert strict.unqualified_wave(replace(example, front_end=41))
            assert strict.unqualified_wave(replace(example, image_id=9))
    assert not {"run715", "run716", "run717"}.intersection(data)


def test_changed_warp_assignments_never_reuse_compact_credits():
    pytest.importorskip("egglog")
    pytest.importorskip("ortools")
    from examples.v100_cc1_n3000_v1 import bank_search

    data = strict.campaigns()
    names = ["run631", "run721", "run731", "run741"]
    for n, layout in zip(names[1:], (43, 44, 45), strict=True):
        row = data[n][0]
        assert row[0].front_end == layout
        assert not any(w.advance_cycles for w in row)
        assert strict.unqualified_wave(replace(row[14], advance_cycles=363))
    report = bank_search.search({n: data[n] for n in names}, guard_ns=1430)
    assert {e["front_end"] for e in report["comparison"]} == {30, 43, 44, 45}
    assert len(report["selected"]["training"]) == 1


def test_adjacent_kernel_rewrites_use_distinct_complete_measurements():
    pytest.importorskip("egglog")
    pytest.importorskip("ortools")
    from examples.v100_cc1_n3000_v1 import bank_search

    data = strict.campaigns()
    names = {"run753": 46, "run762": 47, "run772": 48, "run801": 49}
    assert {"run752", "run781", "run782"}.isdisjoint(data)
    for name, layout in names.items():
        assert len(data[name]) == 2
        for row in data[name]:
            assert {w.front_end for w in row} == {layout}
            assert not any(w.advance_cycles for w in row)
            assert strict.unqualified_wave(replace(row[14], advance_cycles=363))
    result = bank_search.search({name: data[name] for name in names}, guard_ns=1000)
    assert {(r["front_end"], *r["training"]) for r in result["comparison"]} == {
        (layout, name) for name, layout in names.items()
    }
