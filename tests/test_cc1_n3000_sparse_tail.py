"""Preserve paired sparse producers, consumers and measured-only pricing."""

import pytest

from examples.v100_cc1_n3000_v1 import strict

# Calendar 362 and calendar 372 use the same query projection and byte page.
SPLIT_MASK = 1_020_535_778_476_479
GROUP_MASK = 457_585_825_055_167
CONTROL = 1_048_623
TRIAL = 68_720_525_327


def layouts():
    for code in (1, 2, 3, 4):
        mask = GROUP_MASK if code <= 2 else SPLIT_MASK
        variant = (CONTROL & ~(3 << 4) if code <= 2 else CONTROL) | (code << 35)
        yield code, mask, variant


def test_sparse_writer_and_reader_are_one_choice():
    fields = strict.lowering("sparse_project", GROUP_MASK, TRIAL)
    assert fields["sparse_tail"] == 2
    for code, mask, variant in layouts():
        fields = strict.lowering("sparse_project", mask, variant)
        assert fields["sparse_tail"] == code
        assert fields["rank"] == 7 and fields["sparse_page"] == 1
        assert (fields["split_kv"], fields["values"]) == ((0, 0) if code <= 2 else (1, 2))
        for bad_mask in (mask ^ (1 << 49), mask & ~(1 << 48), mask & ~(1 << 47)):
            with pytest.raises(ValueError):
                strict.lowering("sparse_project", bad_mask, variant)
        for bit in (1, 4, 6, 7, 20, 24, 27):
            with pytest.raises(ValueError):
                strict.lowering("sparse_project", mask, variant ^ (1 << bit))
    for code in (5, 6, 7):
        with pytest.raises(ValueError):
            strict.lowering("sparse_project", SPLIT_MASK, CONTROL | (code << 35))
    with pytest.raises(ValueError):
        strict.lowering("gdn_project", 1 << 46, 2 | (1 << 35))


def test_sparse_alternatives_do_not_inherit_the_control_price():
    pytest.importorskip("egglog")
    from examples.v100_cc1_n3000_v1 import strict_search

    # This older image-8 control has the same operators and its own timing.
    # A legal rewrite can be extracted without acquiring a measured cost.
    rows = strict.campaigns()["run360"]
    assert strict.site(rows[0][15]) == (SPLIT_MASK, CONTROL)
    keys = {(15, mask, variant) for _, mask, variant in layouts()}
    assert strict_search.equivalent(keys, rows[0]) == keys
    menu = strict.price({"run360": rows})[15]
    assert set(menu) == {(SPLIT_MASK, CONTROL)}
