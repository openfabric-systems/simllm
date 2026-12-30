"""Suffixes keep their parents' physical delivery and measured-only cost keys."""

import pytest

from examples.v100_cc1_n3000_v1 import strict

RAW = 70_438_009_078_207
MIXER = 105_794_180_645_311
FOLDED = 123_386_366_689_727
F2 = 8_407_597
F2R = F2 | (2 << 41)


def test_recurrent_suffixes_keep_state_and_fold_parent():
    for mask, parent in ((RAW, 44), (MIXER, 45), (FOLDED, F2), (FOLDED, F2R)):
        original = strict.lowering("gdn_project", mask, parent)
        for code in range(1, 8):
            assert strict.lowering("gdn_project", mask, parent | (code << 47)) == dict(
                original, gdn_suffix=code
            )
    for code in (2, 4, 6):
        assert strict.lowering("gdn_project", RAW, 65_580 | (code << 47))["axis"] == 1
    for invalid in (42, 46, 65_580, 44 | (1 << 20)):
        with pytest.raises(ValueError):
            strict.lowering("gdn_project", RAW, invalid | (1 << 47))
    with pytest.raises(ValueError):
        strict.lowering("sparse_project", MIXER, 45 | (1 << 47))


def test_unpriced_recurrent_choices_are_distinct():
    pytest.importorskip("egglog")
    from examples.v100_cc1_n3000_v1 import strict_search

    rows = strict.campaigns()["run365"]
    assert strict.site(rows[0][13]) == (FOLDED, F2)
    variants = {(13, FOLDED, parent | (code << 47)) for parent in (F2, F2R) for code in range(1, 8)}
    assert strict_search.equivalent(variants, rows[0]) == variants
    assert set(strict.price({"run365": rows})[13]) == {(FOLDED, F2)}
