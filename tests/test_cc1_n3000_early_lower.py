"""Only the matched F2R prefixes carry the folded mixer codes."""

from dataclasses import replace

import pytest

from examples.v100_cc1_n3000_v1 import strict


@pytest.mark.parametrize(
    ("shift", "choice"), [(52, "early_lower"), (54, "upper_hint"), (58, "upper_rows")]
)
def test_f2r_variants_keep_the_parent_program(shift, choice):
    sites = ((12, "ffn_pair"), (13, "gdn_project"), (15, "sparse_project"), (89, "vocab_pick"))
    for group, key in sites:
        for pull in (0, 2) if group == 12 else (0,):
            mask, ident = strict.paired_site(group, True, False, True, pull)
            original = strict.lowering(key, mask, ident)
            for code in (1, 2, 3):
                v = ident | (code << shift)
                assert strict.lowering(key, mask, v) == {**original, choice: code}
                with pytest.raises(ValueError):
                    strict.lowering(key, mask, v ^ (2 << 41))
                with pytest.raises(ValueError):
                    strict.lowering(key, mask, v | strict.EARLY_LOWER | strict.UPPER_HINT)
                with pytest.raises(ValueError):
                    strict.lowering(key, mask ^ strict.APPENDED_RETURN, v)
    mask, ident = strict.paired_site(12, True, False, True, 1)
    with pytest.raises(ValueError):
        strict.lowering("ffn_pair", mask, ident | (1 << shift))


@pytest.mark.parametrize("shift", [52, 54, 58])
def test_hints_and_lookup_inherit_no_service_or_advance(shift):
    pytest.importorskip("egglog")
    from examples.v100_cc1_n3000_v1 import strict_search

    captures = strict.campaigns()
    rows = captures["run435"]
    row = rows[0]
    keys = {
        (i, row[i].site_mask, row[i].variant_id | (code << shift))
        for code in (1, 2, 3)
        for i in range(12, 90)
    }
    assert strict_search.equivalent(keys, row) == keys
    menu = strict.price({"run435": rows})
    assert all((mask, variant) not in menu[i] for i, mask, variant in keys)
    advanced = captures["run407"][0][13]
    assert advanced.advance_cycles
    for code in (1, 2, 3):
        candidate = replace(advanced, variant_id=advanced.variant_id | (code << shift))
        # Lookup was subsequently measured with this producer. The
        # unchanged run407 reader still lacks the matching lookup.
        if shift == 52 and code == 3:
            assert not strict.unqualified_wave(candidate)
            assert not strict.qualified_pair(candidate, captures["run407"][0][14])
            assert strict.qualified_pair(candidate, captures["run496"][0][14])
        else:
            assert strict.unqualified_wave(candidate)


def test_measurements_cover_the_three_signed_return_offsets():
    captures = strict.campaigns()
    for run, ticks in (("run494", 363), ("run495", 432), ("run496", 560)):
        for row in captures[run]:
            readers = [w for w in row if w.variant_id & strict.EARLY_LOWER]
            assert len(readers) == 78
            for reader in readers:
                sender = row[reader.group - 1]
                assert strict.lowering(reader.key, *strict.site(reader))["early_lower"] == 3
                if sender.group == 12:
                    assert sender.advance_cycles == 0
                else:
                    assert sender.advance_cycles == ticks
                    assert strict.qualified_pair(sender, reader)
                    assert not strict.qualified_pair(
                        sender, replace(reader, variant_id=reader.variant_id ^ (1 << 52))
                    )
