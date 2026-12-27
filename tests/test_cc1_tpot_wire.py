"""Packet and placement checks for one native CC1 token."""

from dataclasses import replace

import pytest

from examples.v100_cc1_tpot_v1 import wire
from examples.v100_cc1_tpot_v1.wire import Window, calendar, validate


@pytest.mark.parametrize(
    "ranks,count,templates,flows,packets,bytes_per_rank,wire_ns",
    [
        (32, 335, 8, 177_824, 189_984, 1_620_412, 540_160),
        (128, 376, 10, 734_720, 793_600, 1_689_132, 593_632),
        (512, 376, 10, 3_231_744, 3_876_864, 2_108_332, 637_536),
    ],
)
def test_original_wire_bill(ranks, count, templates, flows, packets, bytes_per_rank, wire_ns):
    windows = calendar(ranks)
    assert len(windows) == len({w.label for w in windows}) == count
    assert len({(w.pattern, w.degree, w.peer_bytes) for w in windows}) == templates
    assert sum(w.degree - 1 for w in windows) * ranks == flows
    assert sum((w.degree - 1) * ((w.peer_bytes + 255) // 256) for w in windows) * ranks == packets
    assert (
        sum((w.degree - 1) * w.peer_bytes for w in windows) + 64 * packets // ranks
        == bytes_per_rank
    )
    assert sum(w.ticks() for w in windows) * 16 == wire_ns
    for w in windows:
        validate(ranks, w)


@pytest.mark.parametrize("ranks", [32, 128, 512])
def test_layer_dependencies(ranks):
    windows = calendar(ranks)
    assert windows[0].label == "00.embeddings"
    assert windows[1] == Window("01.ple", "row", 16, 1280)
    assert windows[1].ticks() * 16 == 3424
    for layer in range(1, 41):
        names = ["attention_down", "attention_up"]
        if layer % 4 == 0:
            names.append("qsa")
        names.extend(
            ["attention_scatter", "attention_gather", "ff_down", "ff_up", "expert_scatter"]
        )
        if ranks > 32:
            names.append("expert_fold")
        names.append("expert_gather")
        block = [w for w in windows[2:] if w.label.startswith(f"{layer:02d}.")]
        assert [w.label.split(".")[1] for w in block] == names
        assert block[names.index("attention_scatter")].pattern == "head"
        assert block[names.index("attention_gather")].pattern == "row"
        assert block[0].peer_bytes == (32 if layer <= 2 else 34)
    tail = ["41.final_down", "41.final_up", "41.logits"]
    if ranks > 32:
        tail.append("41.logits_gather")
    assert [w.label for w in windows[-len(tail) :]] == tail


def test_peer_coordinates():
    def group(pattern, degree):
        return wire._groups(128, Window("test", pattern, degree, 256))[0]

    assert group("row", 16) == list(range(16))
    assert group("head", 16) == list(range(0, 32, 2))
    assert group("col", 4) == [0, 32, 64, 96]
    assert group("seq", 8) == [0, 1, 32, 33, 64, 65, 96, 97]


def test_extra_latency_applied_before_rounding_once_per_epoch():
    # Three shifts with two packets each. The final packet carries one byte.
    window = Window("tail", "row", 4, 257)
    finish_ps = 2 * 64_000 + 1_030_000 + (320 + 320 + 65) * 80
    ticks, slack = divmod(-finish_ps, 16_000)
    assert window.ticks() == window.ticks(slack) == -ticks
    assert window.ticks(slack + 1) == 1 - ticks
    assert window.ticks(16_000) == window.ticks() + 1
    validate(32, window)


@pytest.mark.parametrize("ranks", [0, 16, 32.0, 64, 256, 1024])
def test_unsupported_ranks(ranks):
    with pytest.raises(ValueError):
        calendar(ranks)
    with pytest.raises(ValueError):
        validate(ranks, Window("test", "row", 16, 34))


@pytest.mark.parametrize(
    "pattern,degree",
    [
        ("unknown", 16),
        ("row", 0),
        ("row", 1),
        ("row", 3),
        ("row", 64),
        ("head", 8),
        ("seq", 3),
        ("seq", 16),
        ("col", 8),
        ("col", 2.0),
    ],
)
def test_illegal_layout(pattern, degree):
    with pytest.raises(ValueError):
        validate(128, Window("test", pattern, degree, 256))


@pytest.mark.parametrize("invalid", [0, -1, 2.5, True])
def test_invalid_payload(invalid):
    with pytest.raises(ValueError):
        replace(calendar(32)[0], peer_bytes=invalid).ticks()


@pytest.mark.parametrize("invalid", [-1, 2.5, True])
def test_invalid_latency(invalid):
    with pytest.raises(ValueError):
        calendar(32)[0].ticks(invalid)


def test_replay_catches_incorrect_deadline(monkeypatch):
    monkeypatch.setattr(Window, "ticks", lambda self: 1)
    with pytest.raises(ValueError, match="packet replay"):
        validate(32, calendar(32)[0])


def test_replay_catches_port_oversubscription(monkeypatch):
    monkeypatch.setattr(wire, "_PACKET_SLOT_PS", 16_000)
    with pytest.raises(ValueError, match="overlaps transmissions"):
        validate(32, calendar(32)[0])
