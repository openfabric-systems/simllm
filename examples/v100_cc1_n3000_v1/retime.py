"""Replay measured V100 group timings with a revised 1 KiB broadcast calendar."""

from collections.abc import Collection, Sequence
from dataclasses import replace
from pathlib import Path
from statistics import median

from . import live

DATA = Path(__file__).with_name("retimed.csv")
# Each triple is the lead, drain and consumer join in 6 ns ticks.
WIRE = {"base": (840, 744, 64), "wide": (704, 744, 64), "compact": (640, 688, 36)}
STARTUP_NS = 132000
# Same fitted sender slot. These new reservations are opt-in.
SHORT_WIRE = {
    "buffer": ((96, 632, 24), (112, 632, 24)),
    "fast": ((600, 604, 12), (708, 604, 12)),
    "direct": ((88, 604, 12), (100, 604, 12)),
    "posted": ((112, 632, 24), (140, 632, 24)),
    "push": ((224, 688, 36), (360, 688, 36)),
    "slim": ((624, 632, 24), (736, 632, 24)),
}


def geometry(wire: str, first: bool, size: int) -> tuple[int, int, int]:
    """Return lead, drain and consumer join in six-nanosecond card ticks."""
    if wire not in WIRE and wire not in SHORT_WIRE:
        raise ValueError("unknown communication plan")
    if first:
        return WIRE["base"]
    if wire == "direct" and size not in (4096, 8192):
        return geometry("fast", first, size)
    if wire == "buffer" and size not in (4096, 8192):
        return geometry("compact", first, size)
    if wire == "posted" and size not in (4096, 8192):
        return geometry("slim", first, size)
    if wire == "push" and size not in (4096, 8192):
        return geometry("compact", first, size)
    if wire in SHORT_WIRE:
        return SHORT_WIRE[wire][int(size > 4096)]
    if size > 4096:
        if wire == "compact":
            return 760, 688, 36
        return WIRE["base"]
    return WIRE[wire]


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
    return calendar(rows[0], times, wire=wire, guard_ns=guard_ns, commit_guard_ns=commit_guard_ns)


def calendar(
    windows: Sequence[live.Window],
    times: Sequence[int],
    *,
    wire: str,
    guard_ns: int,
    commit_guard_ns: int = 0,
) -> tuple[int, list[int], list[int]]:
    """Apply a fitted broadcast plan to explicit per-site GPU prices, in ns."""
    if any(type(g) is not int or g < 0 for g in (guard_ns, commit_guard_ns)) or any(
        type(t) is not int or t <= 0 for t in times
    ):
        raise ValueError("invalid price or guard")
    if any(w.site_mask is not None for w in windows):
        raise ValueError("use graph.calendar for site-specific sources")
    if wire not in WIRE:
        raise ValueError("unknown communication plan")
    slots = []
    for w in windows:
        if w.payload_bytes < 0 or w.groups != (w.payload_bytes + 1023) // 1024 or w.groups > 31:
            raise ValueError("inconsistent 1 KiB broadcast shape")
        if w.groups:
            if w.frame_bytes != 1024 or w.slot_cycles != 17:
                raise ValueError("requires 1 KiB frames")
            lead, drain, join = geometry(wire, not w.group, w.payload_bytes)
            w = replace(w, lead_cycles=lead, drain_cycles=drain, join_cycles=join)
        slots.append(w)
    # The two adjacent GPU-only budgets share a boundary. The compiler
    # rounds their releases, and advances the nominal end by the exact
    # price. Charge that few-ns rounding once, the same way as the device.
    end = 0
    retired = 0
    releases, arms = [], []
    for w, cost in zip(slots, times, strict=True):
        releases.append(live.align(end))
        margin = max(guard_ns, commit_guard_ns) if w.key == "commit" else guard_ns
        end += max(STARTUP_NS if w.group == 0 else 0, cost + margin)
        arm = live.align(end) if w.groups else 0
        arms.append(arm)
        if w.groups:
            if arm < retired + 64 * live.TICK_NS:
                raise ValueError("broadcast arm inside stamp guard")
            end = arm + w.reserved_ns
            retired = end - w.join_cycles * live.TICK_NS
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


def scaled_ns(w: live.Window, basis_points: int) -> int:
    """Scale the group after reserving its maximum release-to-send component."""
    if type(basis_points) is not int or not 0 <= basis_points <= 10000:
        raise ValueError("fraction must be between 0 and 10000 basis points")
    if not 0 <= w.dispatch_ns <= w.measured_ns:
        raise ValueError("invalid dispatch time")
    return w.dispatch_ns + ((w.measured_ns - w.dispatch_ns) * basis_points + 9999) // 10000


def target(
    training: Sequence[Sequence[live.Window]],
    template: Sequence[live.Window],
    keys: Collection[str],
    *,
    guard_ns: int,
    deadline_ns: int = live.TARGET_NS,
) -> tuple[int, list[int], int, list[int], list[int]] | None:
    """Find the largest share of selected GPU work that a fixed wire plan allows.

    The result is (basis points, budgets, period, releases, arms) or None
    if even zero selected work beyond dispatch cannot meet the deadline.
    This is an inverse design constraint. It supplies no measured speedup.
    """
    from ortools.sat.python import cp_model as cp

    if guard_ns < 0 or deadline_ns <= 0:
        raise ValueError("invalid guard or deadline")
    if not keys or set(keys).difference(w.key for w in template):
        raise ValueError("unknown or missing GPU groups")
    if {row[0].tied for row in training if row} != {0, 1}:
        raise ValueError("need both input classes")
    # Compare graph, layout and implementation. Never price the template
    # as a training sample. Its only role is to fix the wire reservations.
    live.price([*training, template], worst=True)
    for row in [*training, template]:
        if live.summarize(row)["missed"] or len({(w.tied, w.implementation) for w in row}) != 1:
            raise ValueError("inconsistent input, implementation or missed budget")

    model = cp.CpModel()
    share = model.new_int_var(0, 10000, "share")
    groups = list(zip(*training, strict=True))
    ticks = []
    for i, g in enumerate(groups):
        duration = model.new_int_var(1, max(1, deadline_ns // live.TICK_NS), f"ticks_{i}")
        ticks.append(duration)
        if i == 0:
            model.add(live.TICK_NS * duration >= STARTUP_NS)
        x = share if g[0].key in keys else 10000
        for w in g:
            if not 0 <= w.dispatch_ns <= w.measured_ns:
                raise ValueError("invalid dispatch time")
            model.add(
                10000 * (live.TICK_NS * duration - w.dispatch_ns - guard_ns)
                >= (w.measured_ns - w.dispatch_ns) * x
            )
    fixed = sum(w.reserved_ns for w in template)
    model.add(live.TICK_NS * sum(ticks) + fixed < deadline_ns)
    model.maximize(share)
    solver = cp.CpSolver()
    solver.parameters.num_search_workers = 1
    status = solver.solve(model)
    if status == cp.INFEASIBLE:
        return None
    if status != cp.OPTIMAL:
        raise RuntimeError("no proven optimum")
    best = solver.value(share)
    budgets = []
    for i, g in enumerate(groups):
        fraction = best if g[0].key in keys else 10000
        cost = max(scaled_ns(w, fraction) for w in g)
        budgets.append(max(STARTUP_NS if i == 0 else 1, cost + guard_ns))
    period, starts, arms = live.replay(template, budgets)
    if period >= deadline_ns:
        raise RuntimeError("inconsistent target replay")
    return best, budgets, period, starts, arms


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
