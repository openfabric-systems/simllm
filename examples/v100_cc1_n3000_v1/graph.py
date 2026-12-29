"""Optimize measured GPU implementations and the FPGA source at each CC1 site."""

import re
from pathlib import Path
from statistics import median

from . import live, reshape, retime

DATA = Path(__file__).with_name("graph.csv")
BASE = 164287
COLLECT, UP, EXPERT, RECURRENT, SPARSE, PUSH, DOWN = (1 << i for i in range(18, 25))
MIXER, FFN_DOWN, GATE, SELECTOR, DIRECT = (1 << i for i in range(25, 30))
NORM_DOWN = 1 << 30
GDN_FAST = 1 << 31
CACHE = 1 << 32
MERGE_GATE = 1 << 33
SPARSE_PAGE = 1 << 34
SMALL = 1 << 35
HALF_TILE = 1 << 36
PAIR_UP = 1 << 37
PAIR_DOWN = 1 << 38
MIXER_BITS = PAIR_UP | PAIR_DOWN | COLLECT | UP | DOWN | MIXER | NORM_DOWN | SMALL
FAMILY = {"ffn_pair": EXPERT, "gdn_project": RECURRENT, "sparse_project": SPARSE}
FAMILY_BITS = {
    "ffn_pair": EXPERT | FFN_DOWN | GATE | MERGE_GATE,
    "gdn_project": RECURRENT | GDN_FAST,
    "sparse_project": SPARSE | SELECTOR | SPARSE_PAGE,
}
EXTRA = (
    HALF_TILE
    | MERGE_GATE
    | SPARSE_PAGE
    | CACHE
    | GDN_FAST
    | MIXER_BITS
    | EXPERT
    | RECURRENT
    | SPARSE
    | PUSH
    | FFN_DOWN
    | GATE
    | SELECTOR
    | DIRECT
)
PUSH_WIRES = ("push", "posted", "direct", "buffer")
READ_WIRES = ("compact", "slim", "fast")


class NoSchedule(ValueError):
    """A well-formed campaign lacks a feasible solution under the requested limits."""


def _norm_layout(mask):
    return mask & (COLLECT | UP | MIXER | DOWN) == COLLECT | UP


def site(w):
    """Only bits affecting this particular launch group enter its price."""
    if w.image_id or w.variant_id:
        raise ValueError("use strict pricing for image-specific captures")
    flags = 0
    if w.packed & 3:
        flags |= MIXER_BITS
    if w.key in FAMILY:
        flags |= FAMILY_BITS[w.key] | PUSH
    mask = w.kernel_mask if w.site_mask is None else w.site_mask
    if mask & ~EXTRA != BASE or mask & ~w.kernel_mask:
        raise ValueError("invalid site program")
    if mask & (PAIR_UP | PAIR_DOWN) and not mask & SMALL:
        raise ValueError("shared activations require the five-bit mixer")
    if (
        mask & SMALL
        and (w.site_mask is not None or w.packed & 3)
        and (w.packed & 3 != 3 or not _norm_layout(mask) or mask & NORM_DOWN)
    ):
        raise ValueError("five-bit mixer requires the original packed layout")
    if (
        mask & NORM_DOWN
        and (w.site_mask is not None or w.packed & 3)
        and (w.packed & 3 != 3 or w.fusion != "collect_reduce" or not _norm_layout(mask))
    ):
        raise ValueError("fused RMS needs packed rank-pair reduction and striped up")
    if mask & DIRECT and (w.site_mask is not None or w.key in FAMILY):
        if not mask & PUSH or not (
            (w.key == "ffn_pair" and mask & FFN_DOWN)
            or (w.key == "gdn_project" and not mask & RECURRENT)
        ):
            raise ValueError("direct page writer requires posted fixed down or original GDN")
        flags |= DIRECT
    if mask & HALF_TILE:
        if not flags & DIRECT or mask & CACHE:
            raise ValueError("smaller tiles need an uncached direct page writer")
        flags |= HALF_TILE
    if mask & CACHE:
        if not flags & DIRECT:
            raise ValueError("weight hints need a direct page writer")
        flags |= CACHE
    key = BASE | (mask & flags)
    if key & SPARSE_PAGE and (not key & PUSH or key & SPARSE):
        raise ValueError("sparse page writer needs a posted original projection")
    if key & MERGE_GATE and not key & GATE:
        raise ValueError("parallel selection needs the packed gate")
    if key & GDN_FAST and key & RECURRENT:
        raise ValueError("incompatible GDN projections")
    if w.prearm_cycles and not key & DIRECT:
        raise ValueError("only segment-gated direct pages can prearm")
    if w.groups:
        modes = PUSH_WIRES if key & PUSH else READ_WIRES
        actual = (w.lead_cycles, w.drain_cycles, w.join_cycles)
        if not any(retime.geometry(mode, not w.group, w.payload_bytes) == actual for mode in modes):
            raise ValueError("wire timing disagrees with the site source")
    return key


def allowed(masks, *, allow_push=True, scaled_experts=True, scaled_sparse=True, allow_direct=True):
    """Saturate registered, byte-preserving layout choices and source paths."""
    from egglog import bindings

    # A term denotes all observable outputs, including route and mutable state.
    # The base itself requires the synthetic high-byte and GDN bank contracts.
    pairs = [
        (COLLECT, "Sum", "RankPairs", True),
        (DOWN, "Lower", "LowerWarp", True),
        (UP, "Raise", "FourHeads", True),
        (EXPERT, "Route", "RouteWarp", scaled_experts),
        (RECURRENT, "Recur", "RowPair", True),
        (SPARSE, "Qkv", "Digits", scaled_sparse),
        (PUSH, "Fetch", "Post", allow_push),
        (MIXER, "Mixer", "PairedMixer", True),
        (FFN_DOWN, "ExpertDown", "FixedDown", scaled_experts),
        (GATE, "Gate", "PackedGate", scaled_experts),
        (SELECTOR, "Select", "PackedVote", scaled_sparse),
        (DIRECT, "Stage", "WritePage", allow_push and allow_direct),
        (NORM_DOWN, "SeparateNorm", "FoldNormDown", True),
        (HALF_TILE, "ProducerTile", "HalfTile", True),
        (PAIR_UP, "Head", "TwoHeads", True),
        (PAIR_DOWN, "Row", "TwoRows", True),
        (SMALL, "HighByte", "FiveBit", True),
        (MERGE_GATE, "SerialTop", "ParallelTop", scaled_experts),
        (SPARSE_PAGE, "SparseStaging", "SparsePage", scaled_sparse and allow_direct and allow_push),
        (CACHE, "ColdWeight", "HintLower", True),
        (GDN_FAST, "RecurrentRow", "InterleavedRow", True),
    ]
    constructors = " ".join(f"({op} G)" for _, a, b, _ in pairs for op in (a, b))
    rules = [
        f"(datatype G (Input) {constructors})",
        "(relation impl (i64 G))",
        "(relation reference (G))",
        "(relation legal (i64))",
    ]

    def term(mask):
        root = "(Input)"
        for flag, a, b, _ in pairs:
            root = f"({b if flag & mask else a} {root})"
        return root

    for _, a, b, enabled in pairs:
        if enabled:
            rules.append(f"(rewrite ({a} x) ({b} x))")
    unique = sorted(set(masks))
    for mask in unique:
        if mask & ~EXTRA != BASE:
            raise ValueError("unsupported base layout")
        if mask & SPARSE_PAGE and (not mask & PUSH or mask & SPARSE):
            continue
        if mask & MERGE_GATE and not mask & GATE:
            continue
        if mask & HALF_TILE and (not mask & DIRECT or mask & CACHE):
            continue
        if mask & CACHE and not mask & DIRECT:
            continue
        if mask & GDN_FAST and mask & RECURRENT:
            continue
        if mask & (PAIR_UP | PAIR_DOWN) and not mask & SMALL:
            continue
        if mask & SMALL and (not _norm_layout(mask) or mask & NORM_DOWN):
            continue
        if mask & NORM_DOWN and not _norm_layout(mask):
            continue
        if mask & DIRECT and (
            not mask & PUSH
            or mask & (RECURRENT | SPARSE | SELECTOR)
            or (mask & (EXPERT | GATE) and not mask & FFN_DOWN)
        ):
            continue
        rules.append(f"(impl {mask} {term(mask)})")
    rules.append(f"(reference {term(BASE)})")
    rules.append("(rule ((impl m x) (reference x)) ((legal m)))")
    rules.extend([f"(run {len(pairs) + 4})", f"(print-function legal {max(1, len(unique))})"])
    out = str(bindings.EGraph().parse_and_run_program("\n".join(rules))[-1])
    return {int(m) for m in re.findall(r"\(legal (\d+)\) ->", out)}


def shape(row, *, include_advances=True):
    """Compare fixed payloads, return layout and clock across all observations."""
    if live.summarize(row)["missed"] or len({(w.tied, w.implementation) for w in row}) != 1:
        raise ValueError("late or mixed trial")
    reshape._check_layout(row)
    if row[0].kernel_mask & ~EXTRA != BASE:
        raise ValueError("unexpected kernel bundle")
    if any(type(v) is not int or v < 0 for v in (row[0].smem_style, row[0].front_end)):
        raise ValueError("invalid launch configuration")
    for w in row:
        site(w)
    return tuple(
        (
            w.key,
            w.packed,
            w.groups,
            w.payload_bytes,
            w.fusion,
            w.sm_mhz,
            w.snapshots,
            w.smem_style,
            w.front_end,
            w.advance_cycles if include_advances else None,
            w.prearm_cycles if include_advances else None,
        )
        for w in row
    )


def price(training, *, pool_advances=False, **contracts):
    pool = [{} for _ in range(91)]
    layout = None
    for name, rows in training.items():
        if {row[0].tied for row in rows if row} != {0, 1}:
            raise ValueError("need both dense and tied inputs")
        live.price(rows, worst=True)
        for row in rows:
            current = shape(row, include_advances=not pool_advances)
            if layout is None:
                layout = current
            if layout != current:
                raise ValueError(
                    "different clock, recording, layout, launch configuration or advance"
                )
            for w, options in zip(row, pool, strict=True):
                key = site(w)
                options[key] = max((w.measured_ns, name), options.get(key, (0, "")))
    if not training:
        raise ValueError("empty training")
    legal = allowed(set().union(*pool), **contracts)
    return [{k: v for k, v in options.items() if k in legal} for options in pool]


def _advances(template, advance_cycles, pool_advances):
    measured = [w.advance_cycles for w in template]
    if advance_cycles is None:
        if pool_advances:
            raise ValueError("specify a target advance for pooled exploration")
        return measured
    if type(advance_cycles) is int:
        values = [advance_cycles if w.groups and w.group else 0 for w in template]
    else:
        values = list(advance_cycles)
    for w, v in zip(template, values, strict=True):
        if type(v) is not int or v < 0 or (v and not w.groups):
            raise ValueError("invalid advance")
    if values != measured and not pool_advances:
        raise ValueError("unmeasured advance requires pooled exploration")
    return values


def search(
    training,
    *,
    guard_ns,
    startup_ns,
    read="slim",
    posted="posted",
    sparse_guard_ns=0,
    mixed_layouts=False,
    pool_advances=False,
    advance_cycles=None,
    prearm_cycles=None,
    site_guards=None,
    **contracts,
):
    """Minimize the aligned chain. Charge staging inside each posted producer."""
    from ortools.sat.python import cp_model as cp

    if read not in ("compact", "slim") or posted not in ("posted", "buffer", "push"):
        raise ValueError("unknown source schedule")
    if any(type(n) is not int or n < 0 for n in (guard_ns, startup_ns, sparse_guard_ns)):
        raise ValueError("invalid allowance")
    sets = price(training, pool_advances=pool_advances, **contracts)
    template = next(iter(training.values()))[0]
    advances = _advances(template, advance_cycles, pool_advances)
    guards = [
        max(guard_ns, sparse_guard_ns) if w.key == "sparse_project" else guard_ns for w in template
    ]
    for i, v in (site_guards or {}).items():
        if type(i) is not int or not 0 <= i < len(guards) or type(v) is not int or v < 0:
            raise ValueError("invalid per-site allowance")
        guards[i] = v
    prearms = [w.prearm_cycles for w in template]
    if prearm_cycles is not None:
        if not pool_advances or type(prearm_cycles) is not int or prearm_cycles < 0:
            raise ValueError("new prearm needs an exploratory search and nonnegative ticks")
        prearms = [prearm_cycles] * len(template)
    model = cp.CpModel()
    limit = 16_000_000
    choices = []
    # Earlier experiments used one layout per family to avoid first-use
    # overhead. The pipeline search can choose complete measured sites.
    shared = {
        bit: model.new_bool_var(f"layout_{bit}")
        for bit in (
            COLLECT,
            UP,
            EXPERT,
            RECURRENT,
            SPARSE,
            DOWN,
            MIXER,
            FFN_DOWN,
            GATE,
            SELECTOR,
            NORM_DOWN,
            GDN_FAST,
            MERGE_GATE,
            SMALL,
            PAIR_UP,
            PAIR_DOWN,
        )
        if not mixed_layouts
    }
    periods = []
    carry = 0
    previous_join = None
    for i, (w, options) in enumerate(zip(template, sets, strict=True)):
        if not options:
            raise NoSchedule("no eligible implementation")
        # The one local transition before the final commit has a fixed
        # price. Carry the exact ns into the next reservation and round
        # only once, exactly like the hardware table compiler.
        local = not w.groups and i != len(template) - 1
        if local and len(options) != 1:
            raise ValueError("ambiguous local transition")
        allowance = guards[i]
        candidates = []
        intervals = []
        joins = []
        for j, k in enumerate(sorted(options)):
            wire = posted if k & PUSH else read
            duration = max(startup_ns if i == 0 else 0, options[k][0] + allowance)
            reserved = 0
            interval = live.align(carry + duration)
            if w.groups:
                lead, drain, join = retime.geometry(wire, i == 0, w.payload_bytes)
                net = lead + 8 * w.slot_cycles * w.groups + drain + join - advances[i]
                pre = prearms[i] if k & DIRECT else 0
                interval -= live.TICK_NS * pre
                if net <= pre or interval <= 0:
                    continue
                reserved = live.TICK_NS * net
                joins.append((j, live.TICK_NS * (join - advances[i])))
                intervals.append((j, interval))
            span = 0 if local else interval + reserved
            candidates.append((j, span))
        if not candidates:
            raise NoSchedule("advance exceeds reservation")
        index = model.new_int_var(0, len(options) - 1, f"site_{i}")
        cost = model.new_int_var(0, limit, f"duration_{i}")
        model.add_allowed_assignments([index, cost], candidates)
        periods.append(cost)
        carry = carry + duration if local else 0
        if w.groups:
            # A GPU may release before the previous wire retires. Its
            # own broadcast must still arm outside the physical guard.
            if previous_join is not None:
                prior, offsets = previous_join
                pairs = [
                    (j, k)
                    for j, offset in offsets
                    for k, interval in intervals
                    if offset + interval >= 64 * live.TICK_NS
                ]
                if not pairs:
                    raise NoSchedule("stamp guard violation")
                if len(pairs) < len(offsets) * len(intervals):
                    model.add_allowed_assignments([prior, index], pairs)
            previous_join = index, joins
        for bit, flag in shared.items():
            if (bit & MIXER_BITS and w.packed & 3) or FAMILY_BITS.get(w.key, 0) & bit:
                model.add_allowed_assignments(
                    [index, flag], [(j, int(bool(k & bit))) for j, k in enumerate(sorted(options))]
                )
        choices.append(index)
    period = sum(periods)
    model.add(period <= limit)
    # All boundaries are serial. Each site's next release is monotone in
    # its own cost. Use the stable mask order only to break period ties.
    model.minimize(period * (1 + sum(map(len, sets))) + sum(choices))
    solver = cp.CpSolver()
    solver.parameters.num_search_workers = 1
    if solver.solve(model) != cp.OPTIMAL:
        raise NoSchedule("no schedule fits")
    masks = [sorted(opts)[solver.value(index)] for opts, index in zip(sets, choices, strict=True)]
    prices, sources = zip(*(opts[k] for opts, k in zip(sets, masks, strict=True)), strict=True)
    return {
        "period_ns": solver.value(period),
        "masks": masks,
        "prices": list(prices),
        "sources": list(sources),
        "guard_ns": guard_ns,
        "guards": guards,
        "sparse_guard_ns": sparse_guard_ns,
        "startup_ns": startup_ns,
        "read": read,
        "posted": posted,
        "advance_cycles": advances,
        "prearm_cycles": [v if k & DIRECT else 0 for v, k in zip(prearms, masks, strict=True)],
        "smem_style": template[0].smem_style,
        "front_end": template[0].front_end,
        "mixed_layouts": mixed_layouts,
        "pool_advances": pool_advances,
        "training": sorted(training),
        "choice_counts": list(map(len, sets)),
    }


def calendar(template, choice):
    """Return (release, end, arm, lead, drain, join) per site in ns."""
    schedule, period = _calendar(template, choice)
    if period != choice["period_ns"]:
        raise ValueError("calendar drift")
    return schedule


def _calendar(template, choice):
    end = 0
    retired = 0
    schedule = []
    advances = choice.get("advance_cycles", [w.advance_cycles for w in template])
    for w, mask, price_ns, advance in zip(
        template, choice["masks"], choice["prices"], advances, strict=True
    ):
        if type(advance) is not int or advance < 0 or (advance and not w.groups):
            raise ValueError("invalid advance")
        start = live.align(end)
        end += max(
            choice["startup_ns"] if w.group == 0 else 0,
            price_ns
            + (
                choice["guards"][w.group]
                if "guards" in choice
                else max(
                    choice["guard_ns"],
                    choice.get("sparse_guard_ns", 0) if w.key == "sparse_project" else 0,
                )
            ),
        )
        arm = lead = drain = join = 0
        if w.groups:
            pre = choice.get("prearm_cycles", [0] * len(template))[w.group]
            if type(pre) is not int or pre < 0 or (pre and not mask & DIRECT):
                raise ValueError("invalid prearm")
            arm = live.align(end) - live.TICK_NS * pre
            wire = choice["posted"] if mask & PUSH else choice["read"]
            lead, drain, join = (
                live.TICK_NS * n for n in retime.geometry(wire, w.group == 0, w.payload_bytes)
            )
            if arm < retired + 64 * live.TICK_NS:
                raise ValueError("stamp guard violation")
        schedule.append((start, end, arm, lead, drain, join))
        if arm:
            retired = arm + lead + 8 * w.slot_cycles * w.groups * live.TICK_NS + drain
            end = retired + join - advance * live.TICK_NS
            if end <= arm + pre * live.TICK_NS or arm <= start:
                raise ValueError("advance exceeds reservation")
    return schedule, live.align(end)


def validate(data, choice, holdout):
    if holdout in choice["training"] or holdout in choice.get("screened", ()):
        raise ValueError("holdout used for training")
    template = data[choice["training"][0]][0]
    check_advances = not choice.get("pool_advances", False)
    reference = shape(template, include_advances=check_advances)
    plan = calendar(template, choice)
    rows = data[holdout]
    if {t[0].tied for t in rows if t} != {0, 1}:
        raise ValueError("incomplete holdout")
    errors = []
    for trial in rows:
        if (
            shape(trial, include_advances=check_advances) != reference
            or [site(w) for w in trial] != choice["masks"]
            or [w.advance_cycles for w in trial] != choice.get("advance_cycles", [0] * len(trial))
            or [w.prearm_cycles for w in trial] != choice.get("prearm_cycles", [0] * len(trial))
            or trial[0].smem_style != choice.get("smem_style", 0)
            or trial[0].front_end != choice.get("front_end", 0)
        ):
            raise ValueError("different graph")
        for w, t, price_ns in zip(trial, plan, choice["prices"], strict=True):
            actual = (
                w.release_ns,
                w.release_ns + w.budget_ns,
                w.arm_ns,
                6 * w.lead_cycles,
                6 * w.drain_cycles,
                6 * w.join_cycles,
            )
            if actual != t:
                raise ValueError("different timetable")
            errors.append(w.measured_ns - price_ns)
    overlap = sum(w.overlap_ns + w.prearm_ns for w in rows[0])
    return {
        **retime.report(rows),
        "median_absolute_error_ns": median(map(abs, errors)),
        "largest_overrun_ns": max(errors),
        "push_count": sum(bool(m & PUSH) for m in choice["masks"]),
        "reservation_ns": sum(w.reserved_ns for w in rows[0]),
        **({"overlap_ns": overlap} if overlap else {}),
    }


def floor(data):
    """Optimistic serial floor, even allowing a free data source on every rank."""
    rows = [t for steps in data.values() for t in steps]
    if not rows or len({shape(t) for t in rows}) != 1:
        raise ValueError("incompatible measurements")
    gpu = sum(min(w.measured_ns for w in g) for g in zip(*rows, strict=True))
    slots = sum(w.slot_cycles * w.groups * 8 * 6 for w in rows[0])
    return {"gpu_ns": gpu, "slots_ns": slots, "total_ns": gpu + slots}


TRAINING = tuple(f"run{i}" for i in range(47, 56))
# Training membership and the wire options used when each calendar was issued.
EXPERIMENTS = {
    "run58": (TRAINING, {"guard_ns": 1500, "read": "compact", "posted": "posted"}),
    "run59": (
        TRAINING,
        {"guard_ns": 1600, "read": "compact", "posted": "posted", "allow_push": False},
    ),
    "run62": (
        TRAINING,
        {"guard_ns": 1420, "sparse_guard_ns": 2400, "read": "slim", "posted": "buffer"},
    ),
    "run63": (
        ("run61",),
        {"guard_ns": 1900, "sparse_guard_ns": 2700, "read": "slim", "posted": "buffer"},
    ),
}


def replay(data, holdout):
    names, options = EXPERIMENTS[holdout]
    choice = search({n: data[n] for n in names}, startup_ns=18_000, **options)
    return choice, validate(data, choice, holdout)


def firmware(
    training,
    *,
    fold=False,
    pipelined=False,
    tail_senders=8,
    staged_5bit=False,
    flight_ns=0,
    deadline_ns=live.TARGET_NS,
):
    """Screen architecture changes under exceptionally optimistic assumptions.

    The serial screen starts with the fastest *sample* for every site.
    The pipeline screen uses the per-site maximum for each choice and
    the measured working allowances. It can hide every frame except
    a chosen tail of one to eight senders. Neither screen charges lead,
    drain, join, staging setup, control or additional consumer time.
    An option passing this test still needs an implementation.
    """
    from ortools.sat.python import cp_model as cp

    samples = floor(training)
    steps = [r for rows in training.values() for r in rows]
    template = steps[0]
    if type(flight_ns) is not int or flight_ns < 0:
        raise ValueError("invalid flight")
    if type(deadline_ns) is not int or deadline_ns < 1:
        raise ValueError("invalid deadline")
    if (
        type(tail_senders) is not int
        or not 1 <= tail_senders <= 8
        or (tail_senders != 8 and not pipelined)
    ):
        raise ValueError("invalid pipeline tail")
    if pipelined:
        menus = price(training)
        costs = [min(t for t, _ in menu.values()) for menu in menus]
    else:
        costs = [min(w.measured_ns for w in g) for g in zip(*steps, strict=True)]

    # Even a single copy of the synthetic high-byte lower and upper
    # matrices must fit in addition to the existing fitted shell.
    model = cp.CpModel()
    resident = model.new_bool_var("on_chip_mixer")
    mixer_bytes = 260 * 8192 + 2048 * 4 * 256
    available_bytes = (2713 - 1434) * 2560
    if staged_5bit:
        # This synthetic fixture has 17 distinct coefficients. A separate
        # 5-bit bank plus the existing A+B staging reader and channels.
        mixer_bytes = mixer_bytes * 5 // 8
        available_bytes -= (538 + 68) * 2560
    model.add(mixer_bytes * resident <= available_bytes)
    # Nine active experts, gate/up/down Q4 weights, no scales.
    macs = 9 * 3 * 64 * 2048
    # 512 MAC/cycle, 128 bytes/cycle after selection, 200 MHz.
    stream_ns = 5 * max((macs + 511) // 512, (macs + 255) // 256)
    stream = []
    terms = []
    for w, cost in zip(template, costs, strict=True):
        sources = [cost]
        if w.key == "ffn_pair":
            sources.append(stream_ns)
        if w.packed & 3:
            # Give a resident mixer the entire group for free.
            sources.append(0)
        flags = [model.new_bool_var(f"g{w.group}_source{k}") for k in range(len(sources))]
        model.add_exactly_one(flags)
        if w.packed & 3:
            model.add(flags[-1] <= resident)
        if w.key == "ffn_pair":
            stream.append(flags[1])
        gpu = sum(t * b for t, b in zip(sources, flags, strict=True))
        count = 4 if fold and w.payload_bytes == 8192 else w.groups
        wave = w.slot_cycles * 8 * live.TICK_NS
        if count:
            terms.append(flight_ns)
        if pipelined:
            guard = 2400 if w.key == "sparse_project" else 1420
            # Each rank produces one 1 KiB fragment per wave. Assume
            # immediate release of all but the chosen tail, with the
            # full producer interval available for transmission.
            tail = tail_senders * w.slot_cycles * live.TICK_NS
            span = model.new_int_var(0, 16_000_000, f"span{w.group}")
            model.add(span >= count * wave)
            model.add(span >= gpu + guard + tail)
            if not w.group:
                model.add(span >= 18_000 + tail)
            terms.append(span)
        else:
            terms.append(gpu + count * wave)
    total = sum(terms)
    model.minimize(total)
    solver = cp.CpSolver()
    solver.parameters.num_search_workers = 1
    if solver.solve(model) != cp.OPTIMAL:
        raise RuntimeError("architecture search failed")
    best = solver.value(total)
    return {
        "period_ns": best,
        "below_target": best < deadline_ns,
        "saved_ns_vs_serial_samples": samples["total_ns"] - best,
        "mixer_bytes": mixer_bytes,
        "available_bytes": available_bytes,
        "resident": bool(solver.value(resident)),
        "streamed_ffn": solver.value(sum(stream)),
        "stream_ns": stream_ns,
    }


def target(data, choice, keys=tuple(FAMILY), deadline_ns=live.TARGET_NS):
    """Invert a selected calendar, retaining dispatch and every allowance.

    One common basis-point fraction applies to every matching observation.
    Rebuild the worst-case price *after* scaling. Retain the same sites
    for all non-scaled groups and the selected wire source throughout.
    """
    if (
        not keys
        or not set(keys) <= FAMILY.keys()
        or type(deadline_ns) is not int
        or deadline_ns <= 0
    ):
        raise ValueError("invalid keys or deadline")
    template = data[choice["training"][0]][0]
    calendar(template, choice)
    samples = []
    for i, mask in enumerate(choice["masks"]):
        site_rows = [row[i] for n in choice["training"] for row in data[n] if site(row[i]) == mask]
        if max(w.measured_ns for w in site_rows) != choice["prices"][i]:
            raise ValueError("changed training prices")
        samples.append(site_rows)

    def scale(bp):
        prices = [
            max(retime.scaled_ns(w, bp) for w in group) if group[0].key in keys else old
            for group, old in zip(samples, choice["prices"], strict=True)
        ]
        candidate = {**choice, "prices": prices}
        _, period = _calendar(template, candidate)
        return {"basis_points": bp, "prices": prices, "period_ns": period}

    lo, hi = -1, 10001
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if scale(mid)["period_ns"] < deadline_ns:
            lo = mid
        else:
            hi = mid
    return None if lo < 0 else scale(lo)


if __name__ == "__main__":
    data = retime.campaigns(DATA)
    train = {n: data[n] for n in TRAINING}
    for name in EXPERIMENTS:
        choice, observed = replay(data, name)
        print(name, choice["period_ns"], observed)
        if name == "run62":
            for keys in [*([k] for k in FAMILY), list(FAMILY)]:
                result = target(data, choice, keys)
                print(
                    "MODEL, not built",
                    keys,
                    None if result is None else (result["basis_points"], result["period_ns"]),
                )
    for mode in (
        {},
        {"fold": True},
        {"pipelined": True},
        {"pipelined": True, "tail_senders": 1},
        {"staged_5bit": True},
        {"pipelined": True, "tail_senders": 1, "flight_ns": 1030},
    ):
        print("MODEL, not built", mode, firmware(train, **mode))
