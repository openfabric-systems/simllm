"""Only an observed folded program can carry a sliced gate and matching post."""

from dataclasses import replace

import pytest

from examples.v100_cc1_n3000_v1 import strict


def test_residue_programs_require_the_exact_basis_and_post():
    mask, parent = strict.paired_site(12, True, False, True, 2)
    old = strict.lowering("ffn_pair", mask, parent)
    for code in (1, 2, 3):
        variant = parent | (code << 56)
        assert strict.lowering("ffn_pair", mask, variant) == dict(old, ffn_slice=code)
        for field in (strict.APPENDED_RETURN, 1 << 40):
            with pytest.raises(ValueError):
                strict.lowering("ffn_pair", mask ^ field, variant)
        for bit in (42, 45, 52, 54):
            with pytest.raises(ValueError):
                strict.lowering("ffn_pair", mask, variant ^ (1 << bit))
        with pytest.raises(ValueError):
            strict.lowering("gdn_project", mask, variant)


def test_sliced_gate_has_no_unmeasured_price_or_advance():
    pytest.importorskip("egglog")
    from examples.v100_cc1_n3000_v1 import strict_search

    captures = strict.campaigns()
    rows = captures["run435"]
    keys = {
        (i, rows[0][i].site_mask, rows[0][i].variant_id | (code << 56))
        for code in (1, 2, 3)
        for i in range(12, 89, 2)
    }
    assert strict_search.equivalent(keys, rows[0]) == keys
    menu = strict.price({"run435": rows})
    assert all((mask, variant) not in menu[i] for i, mask, variant in keys)
    for _, _, variant in keys:
        w = replace(rows[0][14], variant_id=variant, advance_cycles=560)
        assert strict.unqualified_wave(w)


def test_signed_lookup_composes_only_with_the_whole_row_selector():
    for lookup in (1, 2, 3):
        for gate in (1, 2, 3):
            args = strict.paired_site(12, True, False, True, 2, lookup, gate)
            if (lookup, gate) == (3, 1):
                program = strict.lowering("ffn_pair", *args)
                assert (program["early_lower"], program["ffn_slice"]) == (3, 1)
            else:
                with pytest.raises(ValueError):
                    strict.lowering("ffn_pair", *args)
