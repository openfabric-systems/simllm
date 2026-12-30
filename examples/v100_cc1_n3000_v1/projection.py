"""Price whole GPU groups from the matched eight-rank acquisition."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from statistics import median

from .model import TICK

HERE = Path(__file__).parent
PROJECT = {"gdn_project", "sparse_project"}
MARGIN_NS = 752
GUARDS = {"mixed_guard": MARGIN_NS, "guard_960": 960, "guard_1280": 1280, "guard_focused": 960}
CONDITIONAL = {"bulk_repeat": True, "bulk_switch": False}
PROFILES = ("matched_bulk", "matched_peer_nvrtc", "matched_mixed", *GUARDS, *CONDITIONAL)


@dataclass(frozen=True)
class Trial:
    capture: str
    position: int
    arm: str
    repeat: bool
    durations: tuple[int, ...]  # Each value is the maximum of eight ranks.


def trials(capture=None, *, path=HERE / "matched_trials.csv"):
    with path.open() as f:
        reader = csv.reader(f)
        next(reader)
        for name, position, arm, repeat, *values in reader:
            if capture is None or capture == name:
                yield Trial(name, int(position), arm, bool(int(repeat)), tuple(map(int, values)))


def slots(profile):
    with (HERE / "matched_windows.csv").open() as f:
        return [row for row in csv.DictReader(f) if row["profile"] == profile]


def select(profile):
    """Return (key, arm, ns) in execution order. Use only the matched training trials."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown projection profile {profile!r}")
    sample = [
        t
        for t in trials("matched")
        if profile not in CONDITIONAL or t.repeat == CONDITIONAL[profile]
    ]
    arms = ("bulk", "peer_nvrtc")
    columns = {
        arm: list(zip(*(t.durations for t in sample if t.arm == arm), strict=True)) for arm in arms
    }
    for row, bulk, peer in zip(slots("reference"), *(columns[a] for a in arms), strict=True):
        key = row["key"]
        values = dict(zip(arms, (bulk, peer), strict=True))
        if profile in ("matched_bulk", "matched_peer_nvrtc"):
            arm = profile.removeprefix("matched_")
        elif profile in CONDITIONAL:
            arm = "bulk"
        elif key in PROJECT:
            # Both variants have identical dependencies with publication at completion.
            # On this serial placement choose the shorter rounded duration, ties to bulk.
            arm = min(arms, key=lambda a: ceil(median(values[a]) / TICK))
        else:
            arm = "bulk"  # Hold controls fixed when comparing to the bulk schedule.
        ns = max(values[arm]) + GUARDS[profile] if profile in GUARDS else median(values[arm])
        if profile == "guard_focused" and key == "vocab_pick":
            ns += 512
        yield key, arm, ns


def prices(profile):
    result = {}
    for key, _, ns in select(profile):
        result.setdefault(key, []).append(ns)
    return result
