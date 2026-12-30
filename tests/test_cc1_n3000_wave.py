"""Analytical four-sender schedule. No image 9 measurements are synthesized."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from examples.v100_cc1_n3000_v1 import fold, live, strict, strict_search, timeline


def proposed(waves):
    """An isolated reservation, with no rank observations or GPU price."""
    return live.Window(
        group=14 if waves == 4 else 15,
        key="ffn_pair" if waves == 4 else "sparse_project",
        fusion="collect_reduce",
        packed=3,
        payload_bytes=1024 * waves,
        frame_bytes=1024,
        groups=waves,
        slot_cycles=17,
        lead_cycles=96 if waves == 4 else 112,
        drain_cycles=985 if waves == 4 else 1193,
        join_cycles=24,
        budget_ns=0,
        release_ns=0,
        arm_ns=0,
        dispatch_ns=0,
        ranks_ns=(),
        image_id=9,
        paired=1,
        append_bytes=4096,
    )


@pytest.mark.parametrize("waves,span,retire", [(4, 262, 1247), (8, 566, 1759)])
def test_elapsed_phase_and_each_sender(waves, span, retire):
    w = proposed(waves)
    offsets = tuple(6 * (76 * g + 17 * (r // 4)) for g in range(waves) for r in range(8))
    assert w.sender_offsets_ns == offsets
    assert w.slots_ns == span * 6
    assert w.sender_ns == 17 * waves * 6
    assert w.reserved_ns == 6 * (w.lead_cycles + retire + 24)
    assert w.overlap_ns == 0
    assert live.replay([w], [6])[0] == 6 + w.reserved_ns
    # A capture supplies its own drain. No model constant replaces it.
    assert replace(w, drain_cycles=777).reserved_ns == 6 * (w.lead_cycles + span + 777 + 24)
    assert timeline.sender_schedule(w) == {
        "paired": True,
        "append": 4096,
        "send": 6 * span,
        "offsets": offsets,
        "waveTicks": 76,
    }
    serial = replace(w, paired=0, append_bytes=0)
    assert serial.sender_offsets_ns == live.sender_offsets_ns(waves, 17, 0)
    assert serial.slots_ns == 136 * waves * 6
    assert replace(w, image_id=8).sender_offsets_ns == live.sender_offsets_ns(waves, 17, 1)
    with pytest.raises(ValueError):
        replace(w, append_bytes=0)
    with pytest.raises(ValueError):
        replace(w, image_id=0)


def test_wave_pdf_uses_actual_starts_in_both_plots():
    pytest.importorskip("reportlab")
    from examples.v100_cc1_n3000_v1 import vertical_pdf as pdf

    w = proposed(8)
    window = pdf.Window(
        w.group, w.key, 0, 0, 0, (), w.groups, 102, 672, 7158, 144, True, paired=1, image_id=9
    )
    assert window.offsets == w.sender_offsets_ns
    assert sum(window.phases) == w.reserved_ns
    page = Mock()
    pdf.exchange(page, [window])
    starts = [c.args[1] for c in page.box.call_args_list if c.args[-1] == pdf.TX]
    assert len(starts) == 64
    assert starts == pytest.approx([208 + (672 + d) * 484 / w.reserved_ns for d in window.offsets])
    assert any(
        "76-tick" in c.args[2] and "(0,1,2,3)" in c.args[2] for c in page.text.call_args_list
    )


def test_no_unverified_advance_for_either_return_type():
    w = proposed(4)
    assert not strict.unqualified_wave(w)
    assert strict.unqualified_wave(replace(w, advance_cycles=1))
    raw = replace(w, paired=0, append_bytes=0)
    row = [replace(raw, group=i) for i in range(16)]
    row[15] = replace(proposed(8), paired=0, append_bytes=0, advance_cycles=400)
    assert strict_search.visibility_exclusions(row) == ()
    for i in (8, 12):
        row[i] = replace(row[i], advance_cycles=1)
    row[14] = replace(w, advance_cycles=1)
    row[15] = replace(row[15], advance_cycles=401)
    assert strict_search.visibility_exclusions(row) == (8, 12, 14, 15)


def test_wire_only_projection_keeps_gpu_budgets_and_never_adds_a_price():
    data = strict.campaigns()
    row = data["run267"][0]
    before = live.summarize(row)
    result = fold.wave9(row)
    assert result == {
        "status": "MODEL, not built",
        "sites": list(range(11, 89)),
        "appended_bytes_per_rank": 78 * 4096,
        "raw_exposed_ns": 517_776,
        "exposed_ns": 835_248,
        "period_ns": 4_371_894,
    }
    assert result["period_ns"] - result["exposed_ns"] == before["scheduled_ns"] - 517_776
    assert live.summarize(row) == before
    assert all(w.image_id == 4 and not w.paired for w in row)
    with pytest.raises(ValueError, match="full returns"):
        fold.wave9(data["run240"][0])


def test_incompatible_consumer_and_unsafe_raw_advance_cannot_train():
    data = strict.campaigns()
    # Deliberately invalid fixtures. Neither enters a measured profile.
    row = [replace(w, image_id=9) for w in data["run267"][0]]
    row[12] = replace(row[12], site_mask=row[12].site_mask | strict.APPENDED_RETURN)
    with pytest.raises(ValueError, match="incompatible return"):
        strict.shape(row)
    bad = [[replace(w, image_id=9) for w in row] for row in data["run240"]]
    with pytest.raises(ValueError, match="unsafe producer"):
        strict.price({"invalid": bad})


def test_egglog_keeps_the_incoming_delivery_as_a_dependency():
    pytest.importorskip("egglog")
    # Only geometry and a lowering term enter the equivalence check.
    example = [proposed(8), proposed(4)]
    mask = (1 << 45) | strict.APPENDED_RETURN
    term = {(1, mask, 0x15)}
    assert strict_search.equivalent(term, example) == term
    with pytest.raises(ValueError, match="incompatible return"):
        strict_search.equivalent({(1, mask ^ strict.APPENDED_RETURN, 0x15)}, example)
