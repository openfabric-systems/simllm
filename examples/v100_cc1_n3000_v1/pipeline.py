"""Choose measured CC1 GPU groups with early release on the fitted STRIPE8 image.

The advance belongs to the outgoing broadcast. GPU durations already include
the measured release-to-tag interval at that advance profile. A search can
mix complete implementations of a site, while its pricing always stays local
to that site and clock, recording mode, shared-memory policy and front end.
"""

from collections import defaultdict
from pathlib import Path

from . import graph, live, retime

DATA = Path(__file__).with_name("pipeline.csv")


def campaigns(path=DATA):
    """Read the same integer columns as graph.csv plus the three launch fields."""
    return retime.campaigns(path)


def search(training, *, guard_ns, startup_ns, read="slim", posted="buffer", **options):
    """Optimize a single measured profile with independently chosen site layouts.

    Pass mixed_layouts=False to tie the arithmetic across repeated sites.
    Each source reports the capture with the largest observed rank time
    for the selected implementation. The returned calendar is a model
    until an independent capture matches the full schedule.
    """
    options.setdefault("mixed_layouts", True)
    choice = graph.search(
        training,
        guard_ns=guard_ns,
        startup_ns=startup_ns,
        read=read,
        posted=posted,
        **options,
    )
    choice["overlap_ns"] = (
        sum(choice["advance_cycles"]) + sum(choice["prearm_cycles"])
    ) * live.TICK_NS
    choice["price_scope"] = (
        "worst_across_advances" if choice["pool_advances"] else "measured_profile"
    )
    return choice


def explore(training, *, advance_cycles, **options):
    """Use the worst measured prices across advances for a new modeled timetable.

    This opt-in screen retains the maximum over all trials, ranks and
    advances of each measured implementation at each site. It gives no
    deadline guarantee for a new advance. Supply a vector of 91 advances
    or a scalar for all broadcasts after the initial lookup.
    """
    return search(training, pool_advances=True, advance_cycles=advance_cycles, **options)


def best(training, **options):
    """Compare whole launch profiles, keeping their measured prices separate."""
    profiles = defaultdict(dict)
    signature = None
    for name, rows in training.items():
        if not rows or not rows[0]:
            raise ValueError("empty campaign")
        row = rows[0]
        current = tuple((w.key, w.payload_bytes, w.packed, w.sm_mhz, w.snapshots) for w in row)
        if signature is not None and signature != current:
            raise ValueError("different clock, recording or layout")
        signature = current
        profile = (
            row[0].smem_style,
            row[0].front_end,
            tuple((w.advance_cycles, w.prearm_cycles) for w in row),
        )
        profiles[profile][name] = rows
    if not profiles:
        raise ValueError("empty training")
    choices = []
    for _, data in sorted(profiles.items()):
        try:
            choices.append(search(data, **options))
        except graph.NoSchedule:
            # A push-free search, for example, may exclude a whole profile.
            continue
    if not choices:
        raise graph.NoSchedule("no eligible profile")
    winner = min(choices, key=lambda c: (c["period_ns"], c["masks"]))
    return {**winner, "screened": sorted(training)}


def validate(data, choice, holdout):
    """Replay a measured holdout after excluding all captures used for selection."""
    observed = graph.validate(data, choice, holdout)
    training = {name: data[name] for name in choice["training"]}
    prices = graph.price(training, pool_advances=choice["pool_advances"])
    for menu, mask, cost, source in zip(
        prices, choice["masks"], choice["prices"], choice["sources"], strict=True
    ):
        if menu.get(mask) != (cost, source):
            raise ValueError("changed training price or source")
    return observed


def calendar(template, choice):
    """Return the physical joins. The next release includes its planned advance."""
    return graph.calendar(template, choice)


# Each profile fixes the recorded front end and clock. The consumer lead
# attached to an exchange is applied once, after the complete reservation.
# Values are training names, projection guard, sparse guard, default
# advance in ticks and direct FFN/GDN page advance in ticks.
EXPERIMENTS = {
    "run85": (("run67", "run75"), 1370, 4150, 410, 600),
    "run100": (("run84",), 1710, 3100, 446, 606),
    "run101": (("run94",), 1450, 3400, 450, 600),
    "run108": (("run102",), 1280, 3650, 478, 646),
    "run112": (("run107",), 1600, 3600, 478, 635),
    "run121": (("run113",), 1080, 2330, 486, 666),
    "run122": (("run117",), 1200, 2700, 485, 666),
    # Repeats retain the earlier training and guards. No trial from
    # the first pass is reused to price a repeat.
    "run123": (("run113",), 1080, 2330, 486, 666),
    "run124": (("run117",), 1200, 2700, 485, 666),
    "run126": (("run117", "run122"), 1070, 2190, 485, 666),
}

# Total allowance at a site, replacing the family default. Site 5 is the
# initial posted recurrent output. Its first delivery can take longer.
SITE_GUARDS = {
    "run108": {5: 4300, 11: 2100},
    "run112": {5: 4300, 11: 2500},
    "run121": {
        1: 1250,
        4: 1400,
        5: 4300,
        6: 2060,
        7: 1300,
        11: 2500,
        14: 1800,
        27: 1640,
        29: 1510,
        32: 1310,
        36: 1390,
        38: 1300,
        44: 1210,
        52: 1330,
        58: 1570,
        61: 1320,
        64: 1480,
        65: 1840,
        66: 1280,
        69: 1340,
        80: 1820,
        81: 1400,
        90: 1300,
    },
    "run122": {1: 1500, 5: 4300, 6: 1940, 11: 2500},
    "run126": {
        1: 1300,
        5: 4300,
        6: 2060,
        8: 1240,
        11: 2500,
        45: 1150,
        51: 1360,
        53: 1190,
        62: 1310,
        66: 1390,
        72: 1920,
        77: 1350,
        90: 1260,
    },
}


SITE_GUARDS["run123"] = SITE_GUARDS["run121"].copy()
SITE_GUARDS["run124"] = SITE_GUARDS["run122"].copy()


def retime_pages(
    training,
    *,
    guard_ns,
    sparse_guard_ns,
    advance_cycles,
    page_cycles,
    startup_ns=14500,
    **contracts,
):
    """Choose sources, then re-solve with earlier releases after direct pages.

    A new release is a modeling decision. It must be measured again before
    it can serve as a calibration point. Do not use the nonnegative GPU
    slack alone to infer that PCIe writes were visible to every consumer.
    """
    choices = dict(
        guard_ns=guard_ns, startup_ns=startup_ns, sparse_guard_ns=sparse_guard_ns, **contracts
    )
    first = explore(training, advance_cycles=advance_cycles, **choices)
    profile = [
        page_cycles if k & graph.DIRECT else a
        for k, a in zip(first["masks"], first["advance_cycles"], strict=True)
    ]
    second = explore(training, advance_cycles=profile, **choices)
    if first["masks"] != second["masks"]:
        raise ValueError("new advances changed the selected sources")
    return second


def replay(data, holdout):
    training, guard, sparse, advance, page = EXPERIMENTS[holdout]
    choice = retime_pages(
        {k: data[k] for k in training},
        guard_ns=guard,
        sparse_guard_ns=sparse,
        advance_cycles=advance,
        page_cycles=page,
        mixed_layouts=False,
        site_guards=SITE_GUARDS.get(holdout),
    )
    return choice, validate(data, choice, holdout)


def balance(training, *, deadline_ns=live.TARGET_NS, site_floors=None, **options):
    """Maximize the uniform site margin of a chosen observed calendar.

    The measured profiles fix the release advances. The initial allowance
    and per-site floors are also fixed. Starting at a feasible solve means
    increasing allowances cannot invalidate an inter-arm guard. Keep the
    selected kernels and round each actual boundary as the board does.
    """
    if type(deadline_ns) is not int or not 0 < deadline_ns <= 16_000_000:
        raise ValueError("invalid deadline")
    if any(
        k in options
        for k in ("guard_ns", "site_guards", "advance_cycles", "prearm_cycles", "pool_advances")
    ):
        raise ValueError("use measured advances and site floors")
    base = search(training, guard_ns=0, site_guards=site_floors, **options)
    if base["period_ns"] >= deadline_ns:
        raise graph.NoSchedule("no margin available at this deadline")
    template = next(iter(training.values()))[0]

    def candidate(ns):
        choice = {**base, "guard_ns": ns, "guards": [max(g, ns) for g in base["guards"]]}
        _, choice["period_ns"] = graph._calendar(template, choice)
        return choice

    lo, hi = 0, deadline_ns
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if candidate(mid)["period_ns"] < deadline_ns:
            lo = mid
        else:
            hi = mid
    return candidate(lo)


def account(steps):
    """Separate observed maxima, gross source costs, overlapped time and slack."""
    from statistics import median

    if any(row and row[0].image_id for row in steps):
        # Give medians only over repetitions of the same physical program.
        live.price(steps)
    summaries = [live.summarize(row) for row in steps]
    if any(s["missed"] for s in summaries):
        raise ValueError("late campaign")
    rows = []
    for step, summary in zip(steps, summaries, strict=True):
        counts = {
            "gpu_ns": summary["sum_group_max_ns"],
            "card_release_to_send_ns": summary["sum_dispatch_max_ns"],
            "lead_ns": sum(w.lead_cycles * live.TICK_NS for w in step),
            "slots_ns": sum(w.slots_ns for w in step),
            "drain_join_ns": sum((w.drain_cycles + w.join_cycles) * live.TICK_NS for w in step),
            "prearm_ns": sum(w.prearm_ns for w in step),
            "consumer_advance_ns": sum(w.overlap_ns for w in step),
            "net_wire_ns": summary["reserved_ns"] - summary.get("overlap_ns", 0),
            "unused_ns": summary["remaining_ns"],
            "last_ns": summary["last_tag_ns"],
        }
        if step[0].image_id:
            counts.update(
                sender_ns=sum(w.sender_ns for w in step),
                paired_windows=sum(w.paired for w in step),
                appended_bytes_per_rank=sum(w.append_bytes for w in step),
            )
        for name in graph.FAMILY:
            counts[name + "_ns"] = sum(w.measured_ns for w in step if w.key == name)
        rows.append(counts)
    return {k: median(r[k] for r in rows) for k in rows[0]}


if __name__ == "__main__":
    data = campaigns()
    for capture in EXPERIMENTS:
        choice, observed = replay(data, capture)
        print(capture, choice["period_ns"], observed)
        print("MEASURED intervals and scheduled reservations", account(data[capture]))
        cut = graph.target(data, choice)
        print(
            "MODEL, not built. Retained basis points for three projection families",
            None if cut is None else cut["basis_points"],
        )
