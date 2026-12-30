"""Sender geometry, measured overlap and calibration separation."""

from itertools import pairwise

import pytest

from examples.v100_cc1_n3000_v1 import live, pipeline, strict, timeline


@pytest.mark.parametrize("groups,cycles", [(4, 482), (8, 994)])
def test_paired_sender_geometry(groups, cycles):
    # Analytical schedule only. No measured trial is relabeled as paired.
    offsets = live.sender_offsets_ns(groups, 17, 1)
    assert len(offsets) == 8 * groups
    for rank, start in enumerate((0, 17, 0, 17, 64, 81, 64, 81)):
        assert offsets[rank::8] == tuple(6 * (start + 128 * g) for g in range(groups))
    assert max(offsets) + 17 * 6 == cycles * 6
    assert live.sender_offsets_ns(groups, 17, 0) == tuple(102 * j for j in range(8 * groups))
    with pytest.raises(ValueError):
        live.sender_offsets_ns(groups, 16, 1)


@pytest.fixture(scope="module")
def original():
    return pipeline.campaigns()["run126"]


def test_prior_capture_cost_and_overlap_are_unchanged(original):
    assert pipeline.account(original)["last_ns"] == 3796832
    for row in original:
        view = timeline.series(row)
        assert not view["image"]
        assert view["target"] == 3800000
        assert view["reserved"] == 836784
        assert view["overlap"] == 332100
        for w, shown in zip(row, view["groups"], strict=True):
            assert w.delivery == (0, 0, 0)
            assert not shown["paired"] and not shown["append"]
            assert w.slots_ns == 8 * w.sender_ns == shown["send"]
            assert len(shown["offsets"]) == w.groups * 8


def test_legacy_csv_cannot_price_a_new_image(original):
    with pytest.raises(ValueError, match="CSV fields"):
        strict.campaigns(pipeline.DATA)
    with pytest.raises(ValueError, match="image"):
        strict.price({"run126": original})
    with pytest.raises(ValueError, match="both"):
        strict.price({"run126": original[:1]})


def test_pdf_uses_the_same_sender_dates(original):
    pytest.importorskip("reportlab")
    from examples.v100_cc1_n3000_v1 import vertical_pdf

    windows, _ = vertical_pdf.read_trial(pipeline.DATA, "run126", 0)
    for w, pdf in zip(original[0], windows, strict=True):
        assert pdf.offsets == w.sender_offsets_ns
        assert sum(pdf.phases) == w.reserved_ns


def test_measured_profiles():
    for name, rows in strict.campaigns().items():
        if {row[0].tied for row in rows} == {0, 1}:
            menus = strict.price({name: rows})
            for i, menu in enumerate(menus):
                key = strict.site(rows[0][i])
                assert menu == {key: (max(row[i].measured_ns for row in rows), name)}
        else:
            with pytest.raises(ValueError, match="both"):
                strict.price({name: rows})
        for row in rows:
            view = timeline.series(row)
            assert view["target"] == 2000000
            assert view["image"] == str(row[0].image_id)
            assert view["reserved"] == sum(w.reserved_ns for w in row)
            assert view["overlap"] == sum(w.prearm_ns + w.overlap_ns for w in row)
            for w, nxt in pairwise(row):
                if w.groups:
                    assert nxt.release_ns == w.arm_ns + w.reserved_ns - w.overlap_ns
                if w.paired:
                    assert w.append_bytes == 4096
                    stride, final = (76, 34) if w.image_id == 9 else (128, 98)
                    assert w.slots_ns == ((w.groups - 1) * stride + final) * live.TICK_NS
                assert view["groups"][w.group]["variant"] == str(w.variant_id)


def test_strict_calendar_reproduces_independent_measurements():
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    from examples.v100_cc1_n3000_v1 import strict_search

    captures = strict.campaigns()
    training = {name: captures[name] for name in ("run136", "run137")}
    plan = strict_search.search(training, guard_ns=2500, startup_ns=14500)
    assert plan["period_ns"] == 4767720
    obs = strict_search.holdout(training, plan, "run139", captures["run139"])
    assert obs == {
        "capture": "run139",
        "steps": 4,
        "median_ns": 4765041.5,
        "min_ns": 4764996,
        "max_ns": 4765103,
        "min_slack_ns": 243,
    }
    with pytest.raises(ValueError, match="separate"):
        strict_search.holdout(training, plan, "run136", captures["run136"])
    with pytest.raises(ValueError, match="different"):
        strict_search.holdout(training, plan, "run145", captures["run145"])
    with pytest.raises(ValueError, match="unsafe"):
        strict_search.search({"run131": captures["run131"]}, guard_ns=2500, startup_ns=14500)
    with pytest.raises(ValueError, match="profile"):
        strict.price({"run129": captures["run129"], **training})


def test_group_price_cannot_cross_layout_or_firmware():
    from dataclasses import replace

    ref = strict.campaigns()["run136"]
    for diff in ({"image_id": 7}, {"image_id": 9}, {"front_end": 20}):
        changed = [[replace(w, **diff) for w in row] for row in ref]
        with pytest.raises(ValueError, match="profile"):
            strict.price({"first": ref, "second": changed})
    with pytest.raises(ValueError, match="different graph"):
        live.price([ref[0], [replace(w, variant_id=w.variant_id + 1) for w in ref[1]]])


@pytest.fixture(scope="module")
def forward():
    return strict.campaigns()


def test_text_calendar_keeps_the_empirical_source_floor(forward):
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    from examples.v100_cc1_n3000_v1 import strict_search

    training = {"run154": forward["run154"]}
    plan = strict_search.search(training, guard_ns=1520, startup_ns=14500)
    assert (plan["image_id"], plan["front_end"], plan["command_layout"]) == (4, 16, "text")
    assert plan["period_ns"] == 4_635_924
    assert plan["target_ns"] == 2_000_000
    assert plan["sources"] == ["run154"] * 91
    assert plan["source_floors_ns"] == [0] * 5 + [43_938] + [0] * 85
    assert plan["budget_ns"][5] == forward["run154"][0][5].budget_ns == 43_938
    assert live.align(max(r[5].measured_ns for r in forward["run154"]) + 1520) == 40_590
    assert "run158" not in forward
    assert strict_search.holdout(training, plan, "run159", forward["run159"]) == {
        "capture": "run159",
        "steps": 4,
        "median_ns": 4_634_264.5,
        "min_ns": 4_634_233,
        "max_ns": 4_634_365,
        "min_slack_ns": 611,
    }
    with pytest.raises(ValueError, match="front end"):
        strict_search.holdout(training, {**plan, "front_end": 9}, "run159", forward["run159"])


def test_front_end_is_a_separate_price_domain(forward):
    from dataclasses import replace

    from examples.v100_cc1_n3000_v1 import strict_search

    text, selective = forward["run154"], forward["run153"]
    assert strict.source_floor_ns(text[0][5]) == 43_938
    assert not strict.source_floor_ns(replace(text[0][5], image_id=7))
    for name in ("run136", "run153"):
        assert not any(map(strict.source_floor_ns, forward[name][0]))
        with pytest.raises(ValueError, match="profile"):
            strict.price({"run154": text, name: forward[name]})
    # Equal lowerings do not allow borrowing the other front end's price.
    assert all(strict.site(a) == strict.site(b) for a, b in zip(text[0], selective[0], strict=True))
    for name in ("run153", "run154"):
        menu = strict.price({name: forward[name]})
        assert menu[5] == {
            strict.site(text[0][5]): (max(r[5].measured_ns for r in forward[name]), name)
        }
    # The stale-read restrictions survive all command layouts on image 4.
    for name in ("run136", "run153", "run154"):
        row = list(forward[name][0])
        assert strict_search.visibility_exclusions(row) == ()
        row[8] = replace(row[8], advance_cycles=1)
        row[15] = replace(row[15], advance_cycles=401)
        assert strict_search.visibility_exclusions(row) == (8, 15)


def test_timely_tags_alone_do_not_qualify_a_shorter_text_source(forward):
    from dataclasses import replace

    # Derived negative fixture. Replay the changed epochs to isolate source qualification.
    shortened = []
    for row in forward["run154"]:
        budgets = [w.budget_ns for w in row]
        budgets[5] = live.align(max(r[5].measured_ns for r in forward["run154"]) + 1520)
        _, starts, arms = live.replay(row, budgets)
        changed = [
            replace(w, budget_ns=b, release_ns=r, arm_ns=a)
            for w, b, r, a in zip(row, budgets, starts, arms, strict=True)
        ]
        assert not live.summarize(changed)["missed"]
        shortened.append(changed)
    with pytest.raises(ValueError, match="source reservation"):
        strict.price({"shortened": shortened})


def test_extended_layouts_in_the_measured_egraph(forward):
    pytest.importorskip("egglog")
    from examples.v100_cc1_n3000_v1 import strict_search

    example = forward["run154"][0]
    ffn, gdn, sparse = example[12:14] + [example[15]]
    keys = set()
    for u in range(1, 10):
        for page in range(3):
            variant = 1 | (u << 1) | (page << 20)
            key = (13, gdn.site_mask, variant)
            keys.add(key)
            assert strict.lowering(gdn.key, *key[1:])["state"] == u - 1
    for u in range(20, 24):
        key = (13, gdn.site_mask, 1 | (u << 1))
        keys.add(key)
        assert strict.lowering(gdn.key, *key[1:])["state"] == u - 3
    for gate in range(5):
        keys.add((12, ffn.site_mask, 0x15 | (gate << 16)))
    for width in (1, 2, 3):
        for field in (22, 24, 26):
            keys.add((12, ffn.site_mask, (0x95 if field == 26 else 0x15) | (width << field)))
    for gate in (0, 3):
        for width in (2, 3):
            for order in (0, 1, 2):
                variant = 0x15 | (gate << 16) | (width << 28) | (order << 30)
                keys.add((12, ffn.site_mask, variant))
    for values in (0, 1, 2):
        keys.add((15, sparse.site_mask, 1 | (values << 4)))
    assert strict_search.equivalent(keys, example) == keys
    # Synthetic terms exercise encoding only. They never enter the measured menu.
    menu = strict.price({"run154": forward["run154"]})
    assert all(set(m) == {strict.site(w)} for m, w in zip(menu, example, strict=True))


def test_reject_incompatible_encodings(forward):
    example = forward["run154"][0]
    ffn, gdn, sparse = example[12:14] + [example[15]]
    for w, v in (
        (gdn, 1),
        (gdn, 1 | (18 << 1)),
        (gdn, 1 | (19 << 1)),
        (gdn, 1 | (24 << 1)),
        (gdn, 1 | (20 << 1) | (1 << 20)),
        (gdn, 1 | (10 << 1) | (1 << 20)),
        (gdn, 3 | (3 << 20)),
        (gdn, 3 | (1 << 24)),
        (gdn, 3 | (1 << 32)),
        (ffn, 0x15 | (7 << 16)),
        (ffn, 0x15 | (5 << 16) | (1 << 24)),
        (ffn, 0x25 | (1 << 19) | (1 << 15)),
        (ffn, 0x15 | (1 << 20)),
        (ffn, 0x15 | (1 << 26)),
        (ffn, 0x15 | (1 << 28)),
        (ffn, 0x15 | (1 << 30)),
        (ffn, 0x15 | (3 << 30) | (2 << 28)),
        (ffn, 0x15 | (2 << 16) | (2 << 28)),
        (ffn, 0x15 | (2 << 22) | (1 << 24)),
        (ffn, 0x11 | (1 << 19)),
        (sparse, 1 | (3 << 4)),
    ):
        with pytest.raises(ValueError):
            strict.lowering(w.key, w.site_mask, v)
    with pytest.raises(ValueError, match="KV"):
        strict.lowering(sparse.key, sparse.site_mask & ~(1 << 49), 1 | (2 << 4))
    with pytest.raises(ValueError, match="packed"):
        strict.lowering(ffn.key, ffn.site_mask & ~(1 << 40), 0x15 | (3 << 16))


def test_search_retains_measured_neighbours(forward):
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    from examples.v100_cc1_n3000_v1 import strict_search

    subset = {k: forward[k] for k in ("run136", "run137", "run157", "run164", "run173", "run174")}
    settings = {"guard_ns": 1510, "startup_ns": 14500}
    result = strict_search.search(subset, observed_edges=True, **settings)
    assert result["observed_edges"]
    assert result["period_ns"] >= strict_search.search(subset, **settings)["period_ns"]
    for i, (previous, next_site) in enumerate(pairwise(result["profiles"])):
        assert any(
            (previous, next_site) == (strict.site(rows[0][i]), strict.site(rows[0][i + 1]))
            for rows in subset.values()
        )


def test_ordered_sparse_and_plane_schedule_on_new_steps(forward):
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    from examples.v100_cc1_n3000_v1 import strict_search

    training = {k: forward[k] for k in ("run136", "run176", "run177")}
    plan = strict_search.search(training, guard_ns=1670, startup_ns=14500, observed_edges=True)
    assert plan["period_ns"] == 4_542_210
    result = strict_search.holdout(training, plan, "run180", forward["run180"])
    assert result["steps"] == 6
    assert result["median_ns"] == 4_540_083
    assert result["min_slack_ns"] == 786
    assert not {"run178", "run179"} & forward.keys()
    with pytest.raises(ValueError, match="different image"):
        strict.price({**training, "run182": forward["run182"]})


def test_same_step_with_grid_dependency_and_child_invalidation(forward):
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    from examples.v100_cc1_n3000_v1 import strict_search

    training = {"run182": forward["run182"]}
    plan = strict_search.search(training, guard_ns=1610, startup_ns=14500, observed_edges=True)
    assert plan["command_layout"] == "childinvalidate"
    assert plan["period_ns"] == 4_325_784
    result = strict_search.holdout(training, plan, "run185", forward["run185"])
    assert result["steps"] == 6
    assert result["median_ns"] == 4_324_049
    assert result["min_slack_ns"] == 538
    for state in range(10, 13):
        w = forward["run185"][0][13]
        assert strict.lowering(w.key, w.site_mask, 1 | (state << 1))["state"] == state - 1


def test_projection_budget_does_not_double_count_dispatch(forward):
    from examples.v100_cc1_n3000_v1 import strict_search

    rows = forward["run185"]
    samples = strict_search.projection_budget(rows)
    for row, t in zip(rows, samples, strict=True):
        projections = sum(t["projection_ns"].values())
        service = t["other_service_ns"] + projections
        assert t["dispatch_within_service_ns"] == sum(w.dispatch_ns for w in row)
        assert t["net_wire_ns"] == 513_780
        assert t["overlap_ns"] == 323_004
        assert service + t["unused_ns"] + t["net_wire_ns"] == t["last_ns"]
        assert t["required_reduction_ns"] == t["last_ns"] - t["unused_ns"] - strict.TARGET_NS
        assert t["required_reduction_ns"] == projections - t["available_projection_ns"]


def test_best_holdout_and_complete_tree_and_ffn_prices(forward):
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    from examples.v100_cc1_n3000_v1 import strict_search

    training = {"run183": forward["run183"]}
    plan = strict_search.search(training, guard_ns=1290, startup_ns=14500, observed_edges=True)
    assert plan["period_ns"] == 4_289_502
    result = strict_search.holdout(training, plan, "run190", forward["run190"])
    assert result == {
        "capture": "run190",
        "steps": 6,
        "median_ns": 4_288_142,
        "min_ns": 4_288_016,
        "max_ns": 4_288_202,
        "min_slack_ns": 284,
    }
    assert "run187" not in forward
    for name in ("run189", "run191", "run193"):
        measured = {name: forward[name]}
        plan = strict_search.search(measured, guard_ns=2000, startup_ns=14500)
        assert plan["profiles"] == [strict.site(w) for w in forward[name][0]]


def test_ffn_output_layouts_preserve_the_complete_parent(forward):
    pytest.importorskip("egglog")
    from dataclasses import replace

    from examples.v100_cc1_n3000_v1 import strict_search

    for capture in ("run358", "run365"):
        row = forward[capture][0]
        keys = set()
        for i in (8, 12, 88):
            w = row[i]
            parents = [w.variant_id]
            if i != 8 and capture == "run365":
                parents.extend([854045, *(9259549 | (k << 41) for k in (1, 2, 3))])
            for parent in parents:
                original = strict.lowering(w.key, w.site_mask, parent)
                keys.add((i, w.site_mask, parent))
                for code in range(1, 2 if i == 8 else 6):
                    v = parent | (code << 44)
                    fields = strict.lowering(w.key, w.site_mask, v)
                    assert fields == dict(original, ffn_pull=code)
                    keys.add((i, *strict.site(replace(w, variant_id=v))))
        assert strict_search.equivalent(keys, row) == keys


def test_ffn_output_requires_matching_gate_and_page(forward):
    from dataclasses import replace

    row = forward["run365"][0]
    w = row[12]
    v = w.variant_id | (2 << 41) | (5 << 44)
    for code in (6, 7):
        with pytest.raises(ValueError):
            strict.lowering(w.key, w.site_mask, w.variant_id | (code << 44))
    for bit in (1, 2, 9, 11, 14, 19, 23, 32, 38, 43, 47):
        with pytest.raises(ValueError):
            strict.lowering(w.key, w.site_mask, v ^ (1 << bit))
    for bit in (18, 35, 37, 41, 44, 45):
        with pytest.raises(ValueError):
            strict.lowering(w.key, w.site_mask ^ (1 << bit), v)
    for change in ({"group": 8}, {"group": 13}, {"packed": 3}, {"snapshots": 1}):
        with pytest.raises(ValueError):
            strict.site(replace(w, variant_id=v, **change))
    with pytest.raises(ValueError):
        strict.lowering("gdn_project", w.site_mask, v)
    early = row[8]
    with pytest.raises(ValueError):
        strict.site(replace(early, variant_id=early.variant_id | (2 << 44)))
    with pytest.raises(ValueError):
        strict.site(replace(early, variant_id=early.variant_id | (1 << 44), group=12))
    # A decoded variant cannot inherit a previous pair's visibility evidence.
    assert not strict.qualified_pair(replace(w, variant_id=v, advance_cycles=363))


def test_folded_physical_cuts_are_distinct_in_egglog(forward):
    pytest.importorskip("egglog")
    from examples.v100_cc1_n3000_v1 import strict_search

    row = forward["run365"][0]
    # Calendar IDs are structural examples only. No timing is copied.
    calendars = {
        12: (2199032515101, 4398055770653, 6597079026205),
        13: (2199031663149, 4398054918701, 6597078174253),
        15: (2199032711727, 4398055967279, 6597079222831),
        89: (2199031663147, 4398054918699, 6597078174251),
    }
    keys = set()
    for i, variants in calendars.items():
        w = row[i]
        original = strict.lowering(w.key, *strict.site(w))
        keys.add((i, *strict.site(w)))
        for code, v in enumerate(
            variants + tuple(w.variant_id | (c << 41) for c in range(4, 8)), 1
        ):
            assert v == w.variant_id | (code << 41)
            fields = strict.lowering(w.key, w.site_mask, v)
            assert fields == dict(original, fold_quarter=code)
            keys.add((i, w.site_mask, v))
    assert strict_search.equivalent(keys, row) == keys


def test_folded_cuts_require_the_packed_two_row_parent(forward):
    from dataclasses import replace

    row = forward["run365"][0]
    w = row[12]
    v = w.variant_id | (1 << 41)
    for code in range(1, 8):
        with pytest.raises(ValueError):
            strict.lowering(w.key, w.site_mask, w.variant_id | (code << 41) | (1 << 35))
    for bit in (0, 9, 11, 14, 23, 32, 35, 38, 47):
        with pytest.raises(ValueError):
            strict.lowering(w.key, w.site_mask, v ^ (1 << bit))
    for bit in (18, 35, 37, 43, 44, 45, 46):
        with pytest.raises(ValueError):
            strict.lowering(w.key, w.site_mask ^ (1 << bit), v)
    for change in ({"group": 8}, {"fusion": "split"}, {"packed": 3}, {"snapshots": 1}):
        with pytest.raises(ValueError):
            strict.site(replace(w, variant_id=v, **change))
    raw = forward["run358"][0][12]
    with pytest.raises(ValueError):
        strict.lowering(raw.key, raw.site_mask, v & ~(2 << 10))
    sparse = row[15]
    with pytest.raises(ValueError):
        strict.lowering(sparse.key, sparse.site_mask, sparse.variant_id | (3 << 35) | (2 << 41))


def test_octet_programs_preserve_ids_and_normalization(forward):
    pytest.importorskip("egglog")
    from examples.v100_cc1_n3000_v1 import strict_search

    row = forward["run358"][0]
    keys = set()
    # Physical IDs from the raw mixer calendars for the time-major
    # five-bit lower, split byte lower and byte upper, respectively.
    raw_ids = {
        12: (4295819292, 12885753885, 17180721181),
        13: (4294967340, 12884901933, 17179869229),
        15: (4296015918, 12885950511, 17180917807),
        89: (4294967338, 12884901931, 17179869227),
    }
    for i, ids in raw_ids.items():
        w = row[i]
        variants = {}
        for code in range(1, 8):
            split = int((code & 3) in (0, 3))
            v = (w.variant_id & ~1) | split | (code << 32)
            variants[code] = v
            keys.add((i, w.site_mask, v))
            for append in (False, True):
                mask = w.site_mask | (strict.APPENDED_RETURN if append else 0)
                fields = strict.lowering(w.key, mask, v | (int(append) << 11))
                assert (fields["octet"], fields["dot"]) == (code, split)
            with pytest.raises(ValueError):
                strict.lowering(w.key, w.site_mask, v ^ 1)
        assert tuple(variants[k] for k in (1, 3, 4)) == ids
    assert strict_search.equivalent(keys, row) == keys


def test_octet_rejects_incompatible_or_unpacked_layouts(forward):
    from dataclasses import replace

    row = forward["run358"][0]
    w = row[12]
    v = w.variant_id | (4 << 32)
    for bit in (18, 35, 37, 40, 43, 44, 45, 46):
        with pytest.raises(ValueError):
            strict.lowering(w.key, w.site_mask ^ (1 << bit), v)
    for bit in (7, 9, 22, 35, 38):
        with pytest.raises(ValueError):
            strict.lowering(w.key, w.site_mask, v | (1 << bit))
    for change in ({"group": 8}, {"fusion": "split"}, {"packed": 3}, {"snapshots": 1}):
        with pytest.raises(ValueError):
            strict.site(replace(w, variant_id=v, **change))
    for i, bits in ((13, 2 << 16), (15, 1 << 24)):
        w = row[i]
        with pytest.raises(ValueError):
            strict.lowering(w.key, w.site_mask, w.variant_id | (4 << 32) | bits)


def test_signed_weight_layouts_keep_separate_prices(forward):
    pytest.importorskip("egglog")
    from examples.v100_cc1_n3000_v1 import strict_search

    row = forward["run267"][0]
    keys = set()
    for i in (12, 13, 15, 89):
        w = row[i]
        for front in (0, 1, 2):
            for post in (0, 1):
                v = w.variant_id | (1 << 9) | (post << 14) | (front << 22)
                fields = strict.lowering(w.key, w.site_mask, v)
                assert fields["leaf"] == 1 + post + 2 * front
                assert fields["stripe"] == 0
                keys.add((i, w.site_mask, v))
        for bits in (1 << 14, (1 << 9) | (3 << 22), (1 << 9) | (1 << 26)):
            with pytest.raises(ValueError):
                strict.lowering(w.key, w.site_mask, w.variant_id | bits)
        with pytest.raises(ValueError):
            strict.lowering(w.key, w.site_mask, (w.variant_id & ~1) | (1 << 9))
    assert strict_search.equivalent(keys, row) == keys


def test_gate_tournament_and_static_sparse_scale(forward):
    pytest.importorskip("egglog")
    from examples.v100_cc1_n3000_v1 import strict_search

    row = forward["run267"][0]
    ffn, sparse = row[12], row[15]
    pairs = ffn.variant_id | (1 << 28)
    sector = sparse.variant_id | (1 << 20)
    assert strict.lowering(ffn.key, ffn.site_mask, pairs)["gate"] == 7
    assert strict.lowering(sparse.key, sparse.site_mask, sector)["sparse_page"] == 1
    keys = {(12, ffn.site_mask, pairs), (15, sparse.site_mask, sector)}
    assert strict_search.equivalent(keys, row) == keys
    with pytest.raises(ValueError):
        strict.lowering(ffn.key, ffn.site_mask, pairs | (1 << 30))
    with pytest.raises(ValueError):
        strict.lowering(sparse.key, sparse.site_mask | (1 << 50), sector)
    with pytest.raises(ValueError):
        strict.lowering(sparse.key, sparse.site_mask, sector | (2 << 20))


def test_slowdown_extends_to_following_groups(forward):
    from examples.v100_cc1_n3000_v1 import layout_cost

    control = forward["run267"]
    signed = layout_cost.compare(control, forward["run276"])
    assert signed["changed"]["sites"] == list(range(12, 90))
    assert signed["changed"]["delta_ns"] == 17_291.5
    trial = layout_cost.compare(control, forward["run283"])
    assert len(trial["changed"]["sites"]) == 39
    assert trial["successor"]["sites"] == [i + 1 for i in trial["changed"]["sites"]]
    assert trial["changed"]["delta_ns"] == 27_365
    assert trial["successor"]["delta_ns"] == 32_777
    assert trial["whole"]["delta_ns"] == 58_896
    with pytest.raises(ValueError, match="proportions"):
        layout_cost.compare(control, forward["run283"][:-1])
    with pytest.raises(ValueError, match="different image"):
        layout_cost.compare(control, forward["run240"])
    with pytest.raises(ValueError, match="unsafe"):
        layout_cost.compare(forward["run240"], forward["run240"])


def test_sparse_layout_tracks_consumers_and_command_count(forward):
    pytest.importorskip("egglog")
    from examples.v100_cc1_n3000_v1 import strict_search

    row = forward["run286"][0]
    w = row[15]
    layouts = set()
    keys = set()
    for front in (0, 1, 2):
        for extra in range(4 if front else 2):
            code = extra if front else 2 * extra
            v = w.variant_id | (front << 24) | (code << 26)
            f = strict.lowering(w.key, w.site_mask, v)
            layouts.add((f["projection"], f["readers"]))
            keys.add((15, w.site_mask, v))
    assert layouts == {(x, y) for x in range(5) for y in range(2)}
    assert strict_search.equivalent(keys, row) == keys
    for opt in range(4):
        v = w.variant_id | (3 << 24) | (opt << 26)
        assert strict.lowering(w.key, w.site_mask, v)["projection"] == opt + 5
    for v in (w.variant_id | (1 << 26), 47 | (1 << 24)):
        with pytest.raises(ValueError):
            strict.lowering(w.key, w.site_mask, v)


def test_remaining_requirement_is_a_sensitivity(forward):
    from examples.v100_cc1_n3000_v1 import target_cost

    control = forward["run267"]
    groups = target_cost.requirements(control)
    free = target_cost.requirements(control, wire_ns=0)
    assert groups["groups"] == [12, 89]
    for r, x, y in zip(control, groups["trials"], free["trials"], strict=True):
        assert x["current_ns"] == sum(w.measured_ns for w in r[12:90])
        assert x["available_ns"] == y["available_ns"] - 517_776
        assert x["available_ns"] + x["other_service_ns"] + x["exposed_ns"] == 2_000_000
        assert x["current_ns"] / x["required_speedup"] == pytest.approx(x["available_ns"])
    bounded = target_cost.requirements(control, first=12, last=12)
    assert all(x["required_speedup"] is None for x in bounded["trials"])
    for bad in ({"first": 91}, {"target_ns": 0}, {"wire_ns": -1}):
        with pytest.raises(ValueError):
            target_cost.requirements(control, **bad)


def test_live_recurrent_state_alternatives(forward):
    from examples.v100_cc1_n3000_v1 import layout_cost

    control = forward["run301"]
    expected = {320: (20, 5335.5), 321: (22, -7400.5), 322: (21, 1702), 323: (23, 5790)}
    for n, (code, change) in expected.items():
        candidate = forward["run" + str(n)]
        recurrent = [w for w in candidate[0] if w.key == "gdn_project"]
        assert len(recurrent) == 30
        assert all((w.variant_id >> 1) & 31 == code for w in recurrent)
        result = layout_cost.compare(control, candidate)
        assert result["changed"]["delta_ns"] == change
        assert len(result["successor"]["sites"]) == 30


def test_equal_calendar_and_first_reads(forward):
    from dataclasses import replace

    from examples.v100_cc1_n3000_v1 import layout_cost, strict_search

    result = layout_cost.matched(forward["run341"], forward["run340"])
    assert result["aggregate"]["whole"]["delta_ns"] == -55_707
    assert [item["service_delta_ns"] for item in result["paired_steps"]] == [
        -52_464,
        -61_504,
        -49_910,
        -61_520,
    ]
    with pytest.raises(ValueError, match="different calendars"):
        layout_cost.matched(forward["run335"], forward["run352"])
    for n in (339, 340, 343):
        row = forward[f"run{n}"][0]
        assert not strict_search.visibility_exclusions(row)
        trial = list(row)
        trial[14] = replace(trial[14], advance_cycles=666)
        trial[12] = replace(trial[12], advance_cycles=1)
        assert 12 in strict_search.visibility_exclusions(trial)
        if n != 343:
            assert 14 in strict_search.visibility_exclusions(trial)
        trial[13] = replace(trial[13], advance_cycles=486)
        assert 13 in strict_search.visibility_exclusions(trial)


def test_new_projection_encodings(forward):
    from examples.v100_cc1_n3000_v1 import layout_cost

    for n, expected in ((351, 2539.5), (352, -29998.5)):
        result = layout_cost.compare(forward["run335"], forward[f"run{n}"])
        assert result["changed"]["delta_ns"] == expected
    g = forward["run351"][0][13]
    assert strict.lowering(g.key, *strict.site(g))["axis"] == 2
    f = forward["run352"][0][12]
    assert strict.lowering(f.key, *strict.site(f))["wide"] == 6


def test_family_sensitivity_does_not_sum_unrelated_rank_peaks(forward):
    from examples.v100_cc1_n3000_v1 import target_cost

    rows = forward["run401"]
    result = target_cost.requirements(rows, first=0, last=90, families=["gdn_project"], wire_ns=0)
    samples = result["trials"]
    assert min(x["max_other_rank_ns"] for x in samples) == 2_135_777
    assert max(x["max_other_rank_ns"] for x in samples) == 2_184_833
    for x in samples:
        assert x["selected_groups"] == 30
        assert x["max_other_rank_ns"] <= x["other_service_ns"]
        assert x["available_ns"] < 0
        assert x["required_speedup"] is None
    with pytest.raises(ValueError, match="unknown projection"):
        target_cost.requirements(rows, families=["unknown"])
    with pytest.raises(ValueError, match="no matching"):
        target_cost.requirements(rows, first=12, last=12, families=["gdn_project"])
