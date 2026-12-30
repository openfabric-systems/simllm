"""Connected projection rewrites, independent timing captures and physical layout."""

from dataclasses import replace
from statistics import median

import pytest

from examples.v100_cc1_n3000_v1 import live, projection_rules, reshape, retime


@pytest.fixture(scope="module")
def data():
    return retime.campaigns(reshape.DATA)


@pytest.fixture(scope="module")
def replayed(data):
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    return {name: reshape.replay(data, name) for name in reshape.EXPERIMENTS}


@pytest.mark.parametrize(
    "name,mask,wire,guard,snapshots,period",
    [
        ("run35", 447, "wide", 1800, 0, 5288868),
        ("run39", 255, "compact", 1800, 0, 5158080),
        ("run42", 164287, "compact", 1800, 0, 5152518),
        ("run43", 164287, "compact", 1200, 0, 5098518),
        ("run45", 164287, "compact", 1800, 1, 5419332),
    ],
)
def test_measured_calendars(data, replayed, name, mask, wire, guard, snapshots, period):
    choice, report = replayed[name]
    assert choice["choice"] == (mask, wire)
    assert choice["guard_ns"] == guard
    assert choice["period_ns"] == period
    assert report["implementation"] == (1380, mask, snapshots)
    assert report["steps"] == len(data[name])
    if name == "run45":
        assert choice["training"] == ["run44"]

    receipts, errors = [], []
    for row in data[name]:
        stats = live.summarize(row)
        assert stats["scheduled_ns"] == choice["period_ns"]
        assert stats["missed"] == 0
        assert stats["payload_bytes"] == 31813888
        assert stats["reserved_ns"] == report["broadcast_reservation_ns"]
        assert choice["releases"] == [w.release_ns for w in row]
        assert choice["arms"] == [w.arm_ns for w in row]
        assert len(row) == 91 and sum(bool(w.groups) for w in row) == 89
        receipts.append(row[-1].release_ns + max(row[-1].ranks_ns))
        errors.extend(
            max(w.ranks_ns) - price for w, price in zip(row, choice["prices"], strict=True)
        )
    assert report["median_period_error_ns"] == median(receipts) - choice["period_ns"]
    assert report["median_site_error_ns"] == median(errors)
    assert report["median_site_absolute_error_ns"] == median(map(abs, errors))
    assert report["worst_site_overrun_before_guard_ns"] == max(errors)


def test_site_price_provenance(data, replayed):
    for holdout, (choice, _) in replayed.items():
        training = choice["training"]
        assert set(training).isdisjoint(reshape.EXPERIMENTS)
        assert all(int(name[3:]) < int(holdout[3:]) for name in training)
        mask, _ = choice["choice"]
        for w, source, price in zip(
            data[holdout][0], choice["sources"], choice["prices"], strict=True
        ):
            bits = reshape.SHARED | reshape.BITS.get(w.key, 0)
            compatible = {
                name: max(max(row[w.group].ranks_ns) for row in data[name])
                for name in training
                if data[name][0][0].kernel_mask & bits == mask & bits
            }
            assert compatible[source] == price == max(compatible.values())


def test_compact_reservations(data):
    for w in data["run43"][0]:
        if not w.groups:
            assert w.reserved_ns == w.arm_ns == 0
            continue
        if w.group == 0:
            expected = (840, 744, 64)
        else:
            expected = (760 if w.payload_bytes > 4096 else 640, 688, 36)
        assert (w.lead_cycles, w.drain_cycles, w.join_cycles) == expected
        assert (w.slot_cycles, w.frame_bytes) == (17, 1024)
        assert w.groups == (w.payload_bytes + 1023) // 1024 <= 31


def test_optimistic_diagnostic(data):
    rows = [row for campaign in data.values() for row in campaign]
    costs = sum(min(max(w.ranks_ns) for w in group) for group in zip(*rows, strict=True))
    assert reshape.optimistic_envelope(data) == {
        "steps": len(rows),
        "sender_slots_ns": 400656,
        "optimistic_ns": costs + 400656,
    }
    with pytest.raises(ValueError, match="no measurements"):
        reshape.optimistic_envelope({})


def test_ordered_rewrites():
    path = projection_rules.path
    assert path("ffn_pair", 128 | 2048 | 8192) == ["ScaledSelectGate", "Pair"]
    assert path("gdn_project", 33024) == ["ScaledHistory", "State", "ScaledReadout"]
    assert path("sparse_project", 512 | 4096 | 16384 | 65536) == [
        "WarpQKV",
        "Bins",
        "Pick",
        "Keys",
        "Values",
        "Finish",
    ]
    assert projection_rules.term(["Sum", "Normalize"]) == "(Normalize (Sum (Source)))"
    with pytest.raises(ValueError, match="unknown family"):
        path("absent", 0)


def test_eligibility(data):
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    original = {"run29": data["run29"], "run26": data["run26"]}
    restricted = reshape.search(original, guard_ns=1800, allow_byte_weights=False)
    assert restricted["choice"] == (31, "compact")
    assert set(restricted["sources"]) == {"run29"}
    scaled = {"run41": data["run41"]}
    for restriction in ({"small_scales": False}, {"allow_byte_weights": False}):
        with pytest.raises(ValueError, match="no eligible"):
            reshape.search(scaled, guard_ns=1800, **restriction)
    # A shared mixer can still use an unscaled recurrence at every site.
    fallback = reshape.search({**scaled, "run38": data["run38"]}, guard_ns=1800, small_scales=False)
    assert fallback["choice"] == (131519, "compact")
    for w, source in zip(data["run38"][0], fallback["sources"], strict=True):
        if w.key == "gdn_project":
            assert source == "run38"


def _changed(steps, index=None, **fields):
    return [
        [replace(w, **fields) if index is None or w.group == index else w for w in row]
        for row in steps
    ]


@pytest.mark.parametrize(
    "index,fields",
    [
        (None, {"sm_mhz": 1005}),
        (None, {"snapshots": 1}),
        (0, {"payload_bytes": 1023}),
    ],
)
def test_cannot_mix_hardware_or_shapes(data, index, fields):
    original = data["run29"]
    changed = _changed(original, index, **fields)
    with pytest.raises(ValueError, match="different hardware, recording or graph"):
        list(reshape.profiles({"original": original, "changed": changed}))


@pytest.mark.parametrize(
    "index,fields",
    [
        (0, {"payload_bytes": 1025}),
        (0, {"frame_bytes": 512}),
        (0, {"packed": 1}),
        (0, {"fusion": "collect_rms"}),
        (0, {"ranks_ns": (200000,) * 8}),
        (None, {"kernel_mask": 31 | 128 | 1024}),
        (None, {"kernel_mask": 31 | 64 | 131072}),
        (None, {"kernel_mask": 31 | 32768}),
    ],
)
def test_invalid_training_step(data, index, fields):
    with pytest.raises(ValueError):
        list(reshape.profiles({"invalid": _changed(data["run29"], index, **fields)}))


def test_need_both_inputs(data):
    with pytest.raises(ValueError, match="both input"):
        list(reshape.profiles({"dense": data["run26"][::2]}))


def test_holdout_checks(data, replayed):
    choice, _ = replayed["run43"]
    with pytest.raises(ValueError, match="part of training"):
        reshape.validate(data, choice, choice["training"][0])
    with pytest.raises(ValueError, match="wrong period"):
        reshape.validate(data, {**choice, "period_ns": choice["period_ns"] + 6}, "run43")
    for field in ("arms", "releases"):
        with pytest.raises(ValueError, match="release or arm"):
            reshape.validate(data, {**choice, field: [0] * 91}, "run43")
    with pytest.raises(ValueError, match="broadcast reservations"):
        reshape.validate(data, {**choice, "choice": (164287, "base")}, "run43")
    with pytest.raises(ValueError, match="different graph"):
        reshape.validate({**data, "wrong": _changed(data["run43"], snapshots=1)}, choice, "wrong")
    with pytest.raises(ValueError, match="incomplete holdout"):
        reshape.validate({**data, "one": data["run43"][:1]}, choice, "one")


def test_inverse_design_and_evidence(data):
    assert len(data) == 20 and sum(map(len, data.values())) == 59
    assert "run25" not in data
    assert reshape.optimistic_envelope(data)["optimistic_ns"] == 3990898
    assert retime.report(data["run43"])["median_tag_ns"] == 5097039
    assert retime.report(data["run43"])["min_slack_ns"] == 77
    assert retime.report(data["run45"])["median_tag_ns"] == 5417502.5
    pytest.importorskip("ortools.sat.python.cp_model")
    for guard, share, period in [(1200, 6303, 3799758), (1800, 6149, 3799980)]:
        result = retime.target(data["run41"], data["run43"][0], list(reshape.BITS), guard_ns=guard)
        assert (result[0], result[2]) == (share, period)


def test_card_stamp_spacing(data):
    row = data["run43"][0]
    with pytest.raises(ValueError, match="stamp guard"):
        retime.calendar(row, [1] * 91, wire="compact", guard_ns=0)
