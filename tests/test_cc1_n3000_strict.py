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
                    assert w.slots_ns == ((w.groups - 1) * 128 + 98) * live.TICK_NS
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
    for diff in ({"image_id": 7}, {"front_end": 20}):
        changed = [[replace(w, **diff) for w in row] for row in ref]
        with pytest.raises(ValueError, match="profile"):
            strict.price({"first": ref, "second": changed})
    with pytest.raises(ValueError, match="different graph"):
        live.price([ref[0], [replace(w, variant_id=w.variant_id + 1) for w in ref[1]]])
