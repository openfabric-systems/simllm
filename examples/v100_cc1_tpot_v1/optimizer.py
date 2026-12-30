"""Optimize the recovered CC1 sites, then replay paid and free dispatch."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from simllm.compute.stage_overlap import (
    SelectiveStageDescriptor,
    SelectiveStageOverlapResult,
    simulate_selective_stage_resequenced_queue,
)

from .prices import TICK_PS, ZERO, Choice, Dispatch
from .wire import Window, calendar

# Original zero-dispatch GPU totals with 40 fused routers and 10 split
# selectors. Remove those sites before inserting any new prices.
GPU_NS = {32: 2_313_440, 128: 2_172_128, 512: 2_112_048}
TICK_NS = TICK_PS // 1000
NORMALIZE = 2864 // TICK_NS
LOCKED_ENTRIES = 402
TAIL = 64 // TICK_NS
Menu = dict[str, tuple[Choice, ...]]


def fixed_work(ranks: int) -> int:
    return (GPU_NS[ranks] - 40 * 6480 - 10 * 10544) // TICK_NS


def reduction(w: Window) -> bool:
    return w.label.endswith((".attention_scatter", ".expert_scatter", ".expert_fold"))


def releases(ranks: int, w: Window) -> bool:
    # Consecutive network passes need no intervening GPU entry.
    return not reduction(w) and not (ranks > 32 and w.label == "41.logits")


def family(w: Window) -> str | None:
    if w.label.endswith(".expert_scatter"):
        return "router"
    if w.label.endswith(".qsa"):
        return "sparse"
    return None


@dataclass(frozen=True)
class Plan:
    ranks: int
    sites: dict[str, Choice]
    extra_ps: int

    @property
    def entries(self) -> int:
        return LOCKED_ENTRIES + sum(c.entries for c in self.sites.values())

    @property
    def ordered(self) -> int:
        return sum(releases(self.ranks, w) for w in calendar(self.ranks)) + sum(
            c.gather is not None for c in self.sites.values()
        )

    @property
    def local(self) -> int:
        return self.entries - self.ordered - 1

    @property
    def layout(self) -> dict[str, dict[str, int]]:
        return {
            f: dict(
                Counter(self.sites[w.label].name for w in calendar(self.ranks) if family(w) == f)
            )
            for f in ("router", "sparse")
        }

    def gross(self, prices: Dispatch) -> int:
        return prices.first + self.ordered * prices.ordered + self.local * prices.local

    def replay(self, prices: Dispatch) -> SelectiveStageOverlapResult:
        """Only Normalize may overlap a transfer. Collapse serial locked work.

        The position of serial terms between barriers is immaterial for
        this objective. Do not infer individual kernel start times here.
        """
        stages = []

        def emit(work: int, window: Window | None = None, local: int = 0):
            stages.append(
                SelectiveStageDescriptor(
                    stage_subcohort_count=1,
                    collective_ops_per_subcohort=int(window is not None),
                    pre_collective_compute_ps=work * TICK_PS,
                    overlap_local_compute_ps=local * TICK_PS,
                    collective_wire_ps=window.ticks(self.extra_ps) * TICK_PS if window else 0,
                )
            )

        # Count each site's first launch here. Reserve the normalization
        # launch for the fork and charge extra site launches at their edges.
        windows = calendar(self.ranks)
        adjacent = (
            LOCKED_ENTRIES + len(self.sites) - 2 - sum(releases(self.ranks, w) for w in windows)
        )
        work = fixed_work(self.ranks) - NORMALIZE + prices.first + adjacent * prices.local
        for w in windows:
            if w.label in self.sites:
                choice = self.sites[w.label]
                work += choice.work
                if choice.gather:
                    emit(work, choice.gather)
                    work = prices.ordered
                elif choice.entries == 2:
                    work += prices.local
            emit(work, w, NORMALIZE + prices.local if w.label == "01.ple" else 0)
            work = TAIL if reduction(w) else 0
            if releases(self.ranks, w):
                work += prices.ordered
        emit(work)
        result = simulate_selective_stage_resequenced_queue(tuple(stages), max_subcohorts=1)
        if not result.fits_reserve_table:
            raise ValueError("schedule exceeds reservation capacity")
        return result


def solve(
    ranks: int, menu: Menu, prices: Dispatch, extra_ps: int = 0, *, certify: bool = False
) -> Plan:
    windows = calendar(ranks)
    costs = []
    sites = {}
    for w in windows:
        part = family(w)
        if part:
            options = menu[part]
            cost = {c.name: c.service(prices, extra_ps) for c in options}
            if not cost or len(cost) != len(options):
                raise ValueError("need distinct, nonempty site choices")
            costs.append(cost)
            sites[w.label] = min(options, key=lambda c: (cost[c.name], c.entries, c.name))
    plan = Plan(ranks, sites, extra_ps)

    # Independent additive lower bound. Every alternative rejoins the same
    # dependency chain before the next choice, away from the only fork.
    ple = next(w.ticks(extra_ps) for w in windows if w.label == "01.ple")
    ordered = sum(releases(ranks, w) for w in windows)
    fixed = (
        fixed_work(ranks)
        - NORMALIZE
        + sum(w.ticks(extra_ps) + TAIL * reduction(w) for w in windows)
        + max(0, NORMALIZE + prices.local - ple)
        + prices.first
        + ordered * prices.ordered
        + (LOCKED_ENTRIES + len(sites) - 2 - ordered) * prices.local
    )
    optimum = fixed + sum(min(site.values()) for site in costs)
    if certify:
        from .certify import check_optimum

        check_optimum(fixed, costs, optimum)
    if plan.replay(prices).total_period_ps != optimum * TICK_PS:
        raise AssertionError("stage replay disagrees with optimum")
    return plan


def compare(
    ranks: int, menu: Menu, prices: Dispatch, extra_ps: int = 0, *, certify: bool = False
) -> dict:
    plan = solve(ranks, menu, prices, extra_ps, certify=certify)
    zero = solve(ranks, menu, ZERO, extra_ps, certify=certify)
    paid = plan.replay(prices)
    free = plan.replay(ZERO)
    tpot = paid.total_period_ps // 1000
    fixed_free = free.total_period_ps // 1000
    zero_opt = zero.replay(ZERO).total_period_ps // 1000
    gross = plan.gross(prices) * TICK_NS
    exposed = tpot - fixed_free
    hidden = (paid.hidden_collective_ps - free.hidden_collective_ps) // 1000
    if exposed + hidden != gross or not 0 <= exposed <= gross or zero_opt > fixed_free:
        raise AssertionError("invalid exposure accounting")
    return {
        "ranks": ranks,
        "layout": plan.layout,
        "entries": plan.entries,
        "ordered": plan.ordered,
        "local": plan.local,
        "windows": paid.total_collective_ops,
        "wire_ns": paid.raw_collective_ps // 1000,
        "tpot_ns": tpot,
        "gross_ns": gross,
        "hidden_ns": hidden,
        "exposed_ns": exposed,
        "later_exposed_ns": exposed - prices.first * TICK_NS,
        "fixed_free_ns": fixed_free,
        "zero_opt_ns": zero_opt,
        "zero_layout": zero.layout,
        "reoptimized_delta_ns": tpot - zero_opt,
    }
