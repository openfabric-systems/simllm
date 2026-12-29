"""Empirical CC1 replay with eight real senders and GPU mixing. All times in ns."""

import csv
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import median

DATA = Path(__file__).with_name("live.csv")
TICK_NS = 6
TARGET_NS = 3_800_000


def align(ns: int) -> int:
    return (ns + TICK_NS - 1) // TICK_NS * TICK_NS


@dataclass(frozen=True)
class Window:
    group: int
    key: str
    fusion: str
    packed: int
    payload_bytes: int
    frame_bytes: int
    groups: int
    slot_cycles: int
    lead_cycles: int
    drain_cycles: int
    join_cycles: int
    budget_ns: int
    release_ns: int
    arm_ns: int
    dispatch_ns: int
    ranks_ns: tuple[int, ...]
    sm_mhz: int = 1005
    kernel_mask: int = 0
    snapshots: int = 1
    tied: int | None = None
    site_mask: int | None = None
    advance_cycles: int = 0
    smem_style: int = 0
    front_end: int = 0
    prearm_cycles: int = 0

    @property
    def prearm_ns(self) -> int:
        """Early page read relative to the aligned GPU completion budget."""
        if type(self.prearm_cycles) is not int or self.prearm_cycles < 0:
            raise ValueError("invalid prearm")
        return self.prearm_cycles * TICK_NS

    @property
    def implementation(self) -> tuple[int, ...]:
        """Keep the original triple for the default launch configuration."""
        base = (self.sm_mhz, self.kernel_mask, self.snapshots)
        return base + (
            (self.smem_style, self.front_end) if self.smem_style or self.front_end else ()
        )

    @property
    def measured_ns(self) -> int:
        return max(self.ranks_ns)

    @property
    def reserved_ns(self) -> int:
        """Physical broadcast reservation, including the full join."""
        return TICK_NS * (
            self.lead_cycles
            + 8 * self.slot_cycles * self.groups
            + self.drain_cycles
            + self.join_cycles
        )

    @property
    def overlap_ns(self) -> int:
        """Advance of the next GPU release relative to this wire's normal join."""
        advance = self.advance_cycles
        if (
            type(advance) is not int
            or advance < 0
            or (
                advance
                and (
                    not self.groups
                    or self.join_cycles <= 0
                    or advance * TICK_NS >= self.reserved_ns
                )
            )
        ):
            raise ValueError("invalid wire advance")
        return advance * TICK_NS


def captures(path: Path = DATA) -> dict[tuple[str, int], list[Window]]:
    """Read payload-correct trials. See LIVE.md for all exclusions."""
    out = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = (row.pop("capture"), int(row.pop("trial")))
            key = row.pop("key")
            fusion = row.pop("fusion")
            times = tuple(int(row.pop(f"rank{i}_ns")) for i in range(8))
            w = Window(
                key=key, fusion=fusion, ranks_ns=times, **{k: int(v) for k, v in row.items()}
            )
            out.setdefault(name, []).append(w)
    return out


def replay(
    windows: Sequence[Window],
    budgets: Sequence[int] | None = None,
    *,
    startup_ns: int = 0,
    guard_ns: int = 0,
) -> tuple[int, list[int], list[int]]:
    """Reserve each broadcast after its producer. Reprice complete GPU intervals."""
    if budgets is None:
        budgets = [w.budget_ns for w in windows]
    if min(guard_ns, startup_ns) < 0:
        raise ValueError("negative allowance")
    releases, arms = [], []
    t = 0
    for w, budget in zip(windows, budgets, strict=True):
        if type(budget) is not int or budget <= 0:
            raise ValueError("use positive integer nanoseconds")
        start = align(t)
        releases.append(start)
        elapsed = budget + guard_ns
        if not w.group:
            elapsed = max(elapsed, startup_ns)
        t = start + elapsed
        if w.groups:
            t = align(t) - w.prearm_ns
            if t <= start or w.prearm_ns + w.overlap_ns >= w.reserved_ns:
                raise ValueError("prearm exceeds available overlap")
            arms.append(t)
            t += w.reserved_ns - w.overlap_ns
        else:
            if w.advance_cycles or w.prearm_cycles:
                raise ValueError("advance without a wire")
            arms.append(0)
    return align(t), releases, arms


def summarize(windows: Sequence[Window]) -> dict[str, int]:
    period, releases, arms = replay(windows)
    if len(windows) != 91 or [w.group for w in windows] != list(range(91)):
        raise ValueError("incomplete 40-layer trial")
    if releases != [w.release_ns for w in windows] or arms != [w.arm_ns for w in windows]:
        raise ValueError("recorded epoch disagrees with replay")
    times = [w.measured_ns for w in windows]
    measured = releases[-1] + times[-1]
    reserved = sum(w.reserved_ns for w in windows)
    prearm = sum(w.prearm_ns for w in windows)
    overlap = sum(w.overlap_ns for w in windows) + prearm
    return {
        "last_tag_ns": measured,
        "scheduled_ns": period,
        "sum_group_max_ns": sum(times),
        "sum_dispatch_max_ns": sum(w.dispatch_ns for w in windows),
        "reserved_ns": reserved,
        **({"overlap_ns": overlap} if overlap else {}),
        **({"prearm_ns": prearm} if prearm else {}),
        "remaining_ns": measured - sum(times) - reserved + overlap,
        "missed": sum(w.measured_ns > w.budget_ns for w in windows),
        "min_slack_ns": min(w.budget_ns - w.measured_ns for w in windows),
        "payload_bytes": 64 * sum(w.payload_bytes for w in windows),
    }


def price(rows: Sequence[Sequence[Window]], *, worst: bool = False) -> list[int]:
    """Compute per-group rank-max costs across matching trials."""
    if not rows:
        raise ValueError("no trials")
    out = []
    for group in zip(*rows, strict=True):
        if (
            len(
                {
                    (
                        w.group,
                        w.key,
                        w.payload_bytes,
                        w.frame_bytes,
                        w.groups,
                        w.fusion,
                        w.packed,
                        w.implementation,
                        w.site_mask,
                        w.advance_cycles,
                        w.prearm_cycles,
                    )
                    for w in group
                }
            )
            != 1
        ):
            raise ValueError("different graph or framing")
        times = [w.measured_ns for w in group]
        out.append(max(times) if worst else int(median(times) + 0.5))
    return out


def choose_consumers(rows: Sequence[Sequence[Window]]) -> tuple[list[str], list[int]]:
    """Select measured implementations of the same return at each fixed boundary.

    The three versions preserve the consumer output and broadcast schema.
    The first two returns have a separate residual. A group that follows
    any other producer has no reduction to fuse. Pool repeated observations
    of the same form before minimizing its worst measured rank time.
    """
    from . import optimize

    if not rows:
        raise ValueError("no calibration rows")
    for trace in rows:
        if summarize(trace)["missed"]:
            raise ValueError("missed producer budget")
    allowed, blocked = optimize.ORDINARY, optimize.SPECIAL_INPUT
    options, costs = [], []
    for i, group in enumerate(zip(*rows, strict=True)):
        if (
            len(
                {
                    (
                        w.key,
                        w.payload_bytes,
                        w.frame_bytes,
                        w.groups,
                        w.packed,
                        w.implementation,
                        w.advance_cycles,
                        w.prearm_cycles,
                    )
                    for w in group
                }
            )
            != 1
        ):
            raise ValueError("different layout, graph or framing")
        prior = rows[0][i - 1].key if i else None
        reduced = prior in {"ffn_pair", "sparse_project", "gdn_project"}
        rms = reduced and group[0].key not in {"keep", "inject_dense_post"}
        legal = {"split": True, "collect_reduce": reduced, "collect_rms": rms}
        maxima = {}
        for w in group:
            if not legal.get(w.fusion):
                raise ValueError("invalid consumer")
            maxima[w.fusion] = max(maxima.get(w.fusion, 0), w.measured_ns)
        costs.append(maxima)
        options.append([(k, allowed if ok and k in maxima else blocked) for k, ok in legal.items()])
    forms, budgets = [], []
    # The dependency chain and every network reservation stay fixed. Each
    # choice is independent and completion is monotone in each GPU price.
    for prices, menu in zip(costs, optimize.compatible(options), strict=True):
        winner = optimize.select({(k,): prices[k] for k in menu})
        forms.append(winner["choice"][0])
        budgets.append(winner["period_ns"])
    return forms, budgets


def sensitivity(
    windows: Sequence[Window], *, basis_points: int, keys: Collection[str] | None = None
) -> int:
    """Scale selected GPU groups and drop empirical guards for an optimistic model."""
    if type(basis_points) is not int or basis_points < 0:
        raise ValueError("nonnegative integer basis points required")
    budgets = [
        max(1, (w.measured_ns * basis_points + 9999) // 10000)
        if keys is None or w.key in keys
        else w.measured_ns
        for w in windows
    ]
    return replay(windows, budgets)[0]


def threshold(windows: Sequence[Window]) -> int | None:
    """Largest share of GPU time in basis points for strictly under 3.8 ms."""
    if sensitivity(windows, basis_points=0) >= TARGET_NS:
        return None
    lo, hi = 0, 10001
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if sensitivity(windows, basis_points=mid) < TARGET_NS:
            lo = mid
        else:
            hi = mid
    return lo


if __name__ == "__main__":
    for name, trace in captures().items():
        print(*name, summarize(trace), "MODEL GPU share in basis points", threshold(trace))
