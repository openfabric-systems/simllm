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
