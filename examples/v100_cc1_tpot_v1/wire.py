"""Permutation calendar for the 40-layer CC1 model on a nonblocking fabric."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

_TICK_PS = 16_000
_PROPAGATION_PS = 1_030_000
_PS_PER_BYTE = 80  # 100 Gb/s
_PAYLOAD = 256
_FRAMING = 64
_CELL = _PAYLOAD + _FRAMING
_PACKET_SLOT_PS = 32_000  # Spacing budget per packet between successive permutations.


@dataclass(frozen=True)
class Window:
    """Each rank sends peer_bytes to each of the other degree - 1 group members."""

    label: str
    pattern: str
    degree: int
    peer_bytes: int

    def ticks(self, extra_ps: int = 0) -> int:
        """Round the whole epoch up once, including any additional path latency."""
        if type(self.degree) is not int or self.degree < 2:
            raise ValueError("a window needs at least two participants")
        if type(self.peer_bytes) is not int or self.peer_bytes <= 0:
            raise ValueError("peer_bytes must be a positive integer")
        if type(extra_ps) is not int or extra_ps < 0:
            raise ValueError("extra_ps must be a nonnegative integer")

        packets = (self.peer_bytes + _PAYLOAD - 1) // _PAYLOAD
        last_start = (self.degree - 2) * packets * _PACKET_SLOT_PS
        # One full cell of pipeline latency plus the framed message. The final
        # packet pays framing on its actual payload, including short tails.
        serialized = (_CELL + self.peer_bytes + packets * _FRAMING) * _PS_PER_BYTE
        completion = last_start + _PROPAGATION_PS + serialized + extra_ps
        return (completion + _TICK_PS - 1) // _TICK_PS


def _check_ranks(ranks: int) -> None:
    if type(ranks) is not int or ranks not in (32, 128, 512):
        raise ValueError("CC1 rank count must be 32, 128 or 512")


def calendar(ranks: int) -> tuple[Window, ...]:
    """Communication order, with the input at layer 00 and vocabulary at 41."""
    _check_ranks(ranks)
    cohorts = ranks // 32
    windows = [Window("00.embeddings", "row", 32, 256), Window("01.ple", "row", 16, 1280)]
    for layer in range(1, 41):
        prefix = f"{layer:02d}."
        # The initial, post-PLE and final down projections carry no extra
        # two-byte stripe. Ordinary gated residual down projections do.
        windows.append(Window(prefix + "attention_down", "row", 16, 32 if layer <= 2 else 34))
        windows.append(Window(prefix + "attention_up", "row", 16, 256))
        if layer % 4 == 0:
            owners = min(16, 2 * cohorts)
            summaries = 8 if ranks == 32 else 1
            windows.append(Window(prefix + "qsa", "seq", owners, summaries * 1032))
        windows.append(Window(prefix + "attention_scatter", "head", 16, 256))
        windows.append(Window(prefix + "attention_gather", "row", 16, 256))
        windows.append(Window(prefix + "ff_down", "row", 16, 34))
        windows.append(Window(prefix + "ff_up", "row", 16, 256))
        windows.append(Window(prefix + "expert_scatter", "row", 32, 256))
        if cohorts > 1:
            windows.append(Window(prefix + "expert_fold", "col", cohorts, 512))
        windows.append(Window(prefix + "expert_gather", "row", 16, 256))
    windows.append(Window("41.final_down", "row", 16, 32))
    windows.append(Window("41.final_up", "row", 16, 256))
    windows.append(Window("41.logits", "row", 32, 8))
    if cohorts > 1:
        windows.append(Window("41.logits_gather", "col", cohorts, 32 * 8))
    return tuple(windows)


def _groups(ranks: int, window: Window) -> list[list[int]]:
    """Partition rank IDs by the coordinates held fixed in this exchange."""
    degree = window.degree
    groups = defaultdict(list)
    for rank in range(ranks):
        cohort, lane = divmod(rank, 32)
        if window.pattern == "row":
            key = (cohort, lane // degree)
        elif window.pattern == "col":
            key = (cohort // degree, lane)
        elif window.pattern == "head":
            key = (cohort, lane % 2)
        elif window.pattern == "seq":
            key = (2 * cohort // degree, lane // 2)
        else:
            raise ValueError(f"unknown pattern {window.pattern!r}")
        groups[key].append(rank)
    if any(len(group) != degree for group in groups.values()):
        raise ValueError(f"{window.pattern} degree {degree} cannot partition {ranks} ranks")
    return list(groups.values())


def validate(ranks: int, window: Window) -> None:
    """Check every permutation and replay packet timing independently of the closed form.

    All flows within a shift have identical releases and packet sizes. After
    proving each port has one flow per shift, one packet timeline covers every
    source and destination on this full-duplex, nonblocking fabric.
    """
    _check_ranks(ranks)
    deadline = window.ticks() * _TICK_PS
    groups = _groups(ranks, window)
    peers = [set() for _ in range(ranks)]
    release = tx_free = rx_free = 0
    for shift in range(1, window.degree):
        destinations = set()
        for group in groups:
            for src, dst in zip(group, group[shift:] + group[:shift], strict=True):
                if dst == src or dst in peers[src] or dst in destinations:
                    raise ValueError(f"{window.label} has a port conflict or duplicate peer")
                destinations.add(dst)
                peers[src].add(dst)
        if len(destinations) != ranks:
            raise ValueError(f"{window.label} has an incomplete permutation")

        if tx_free > release:
            raise ValueError(f"{window.label} overlaps transmissions")
        tx_free = release
        for offset in range(0, window.peer_bytes, _PAYLOAD):
            payload = min(_PAYLOAD, window.peer_bytes - offset)
            tx_free += _CELL * _PS_PER_BYTE
            arrival = tx_free + _PROPAGATION_PS
            if rx_free > arrival:
                raise ValueError(f"{window.label} overlaps receptions")
            rx_free = arrival + (payload + _FRAMING) * _PS_PER_BYTE
            release += _PACKET_SLOT_PS
    if not deadline - _TICK_PS < rx_free <= deadline:
        raise ValueError(f"{window.label} packet replay disagrees with the calendar")
