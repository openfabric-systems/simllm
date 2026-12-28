"""Replay measured V100 group timings with a revised 1 KiB broadcast calendar."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from statistics import median

from . import live

DATA = Path(__file__).with_name("retimed.csv")
# Each triple is the lead, drain and consumer join in 6 ns ticks.
WIRE = {"base": (840, 744, 64), "wide": (704, 744, 64)}
STARTUP_NS = 132000


def campaigns(path: Path = DATA) -> dict[str, list[list[live.Window]]]:
    """Return complete campaigns, keeping trial order for paired analyses."""
    sets = {}
    for (name, trial), row in live.captures(path).items():
        series = sets.setdefault(name, [])
        if trial != len(series) or live.summarize(row)["missed"]:
            raise ValueError("incomplete campaign or missed budget")
        if len({w.implementation for w in row}) != 1:
            raise ValueError("implementation changed within a step")
        if series and row[0].implementation != series[0][0].implementation:
            raise ValueError("implementation changed within a campaign")
        series.append(row)
    return sets


def schedule(
    rows: Sequence[Sequence[live.Window]], *, wire: str, guard_ns: int, commit_guard_ns: int = 0
) -> tuple[int, list[int], list[int]]:
    """Rebuild serial releases. Preserve the first broadcast and startup floor."""
    if min(guard_ns, commit_guard_ns) < 0:
        raise ValueError("negative guard")
    times = live.price(rows, worst=True)
    if len({w.implementation for row in rows for w in row}) != 1:
        raise ValueError("inconsistent implementation")
    if wire not in WIRE:
        raise ValueError("unknown communication plan")
    slots = []
    for w in rows[0]:
        if w.groups:
            if w.frame_bytes != 1024 or w.slot_cycles != 17:
                raise ValueError("requires 1 KiB frames")
            lead, drain, join = WIRE[
                "base" if not w.group or (wire == "wide" and w.payload_bytes > 4096) else wire
            ]
            w = replace(w, lead_cycles=lead, drain_cycles=drain, join_cycles=join)
        slots.append(w)
    # The two adjacent GPU-only budgets share a boundary. The compiler
    # rounds their releases, and advances the nominal end by the exact
    # price. Charge that few-ns rounding once, the same way as the device.
    end = 0
    releases, arms = [], []
    for w, cost in zip(slots, times, strict=True):
        releases.append(live.align(end))
        margin = max(guard_ns, commit_guard_ns) if w.key == "commit" else guard_ns
        end += max(STARTUP_NS if w.group == 0 else 0, cost + margin)
        arm = live.align(end) if w.groups else 0
        arms.append(arm)
        if w.groups:
            end = arm + w.reserved_ns
    return live.align(end), releases, arms


def select(
    data: dict[str, list[list[live.Window]]],
    wires: Sequence[str],
    *,
    guard_ns: int,
    require_snapshots: bool = True,
    commit_guard_ns: int = 0,
) -> dict:
    """Minimize modeled completion over whole measured kernel bundles.

    Callers provide the eligible training captures and the allowed wire
    plans. A selected pair still needs an independent hardware run.
    """
    from . import optimize

    if any(wire not in WIRE for wire in wires):
        raise ValueError("unknown communication plan")
    # Compare only the same connected workload. Each campaign must
    # demonstrate both input classes before it can supply prices.
    shapes = set()
    for rows in data.values():
        if {row[0].tied for row in rows if row} != {0, 1}:
            raise ValueError("need both input classes")
        for row in rows:
            if len({(w.tied, w.implementation) for w in row}) != 1:
                raise ValueError("inconsistent input or implementation")
            if live.summarize(row)["missed"]:
                raise ValueError("missed GPU budget")
            shapes.add(tuple((w.key, w.payload_bytes, w.groups, w.frame_bytes) for w in row))
    if len(shapes) > 1:
        raise ValueError("cannot mix different graphs")
    pool = [
        (
            name,
            optimize.ORDINARY
            if not require_snapshots or rows[0][0].snapshots
            else optimize.SPECIAL_INPUT,
        )
        for name, rows in data.items()
    ]
    if not wires or not any(v == optimize.ORDINARY for _, v in pool):
        raise ValueError("no eligible implementation")
    configs, profiles = optimize.compatible([pool, [(w, optimize.ORDINARY) for w in wires]])
    return optimize.select(
        {
            (name, wire): schedule(
                data[name], wire=wire, guard_ns=guard_ns, commit_guard_ns=commit_guard_ns
            )[0]
            for name in configs
            for wire in profiles
        }
    )


def report(rows: Sequence[Sequence[live.Window]]) -> dict:
    stats = [live.summarize(row) for row in rows]
    return {
        "steps": len(rows),
        "implementation": rows[0][0].implementation,
        "median_tag_ns": median(s["last_tag_ns"] for s in stats),
        "median_gpu_ns": median(s["sum_group_max_ns"] for s in stats),
        "min_slack_ns": min(s["min_slack_ns"] for s in stats),
    }


if __name__ == "__main__":
    for name, rows in campaigns().items():
        print(name, report(rows))
