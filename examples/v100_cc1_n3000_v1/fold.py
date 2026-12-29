"""Screen paired broadcasts and a rounded receive sum on the 6 ns shell.

The baseline is a calendar built from measured site prices. The new wire
cadence, extra drain, FPGA resources and net GPU savings are modeling inputs.
They do not change replay, certify timing closure or prove data visibility.
"""

from . import graph, live, pipeline

# Two independent receive paths carry two of the eight sources at a time.
# Starts are 0, 17, 64 and 81. The final packet occupies 17 cycles.
WAVE_CYCLES = live.PAIRED_STRIDE
LAST_WAVE_CYCLES = 98
SUM_BYTES = live.APPEND_BYTES
STAMP_GUARD_NS = 64 * live.TICK_NS


def _baseline(row, choice, data):
    """Use the supplied row for geometry only. Rebuild prices from training."""
    n = len(row)
    for field in ("masks", "prices", "sources", "advance_cycles", "prearm_cycles", "guards"):
        if field not in choice or len(choice[field]) != n:
            raise ValueError("incomplete site vector")
    if any(type(v) is not int or v for v in choice["prearm_cycles"]) or any(
        w.prearm_cycles for w in row
    ):
        raise ValueError("requires ordinary arming")
    if any(
        type(v) is not int or v < 0
        for v in (
            choice["guard_ns"],
            choice["sparse_guard_ns"],
            choice["startup_ns"],
            *choice["guards"],
        )
    ):
        raise ValueError("invalid allowance")
    if any(
        type(v) is not int or v <= 0
        for v in (*choice["prices"], *choice["masks"], choice["period_ns"])
    ):
        raise ValueError("invalid price, mask or period")
    if choice["read"] not in ("compact", "slim") or choice["posted"] not in (
        "posted",
        "buffer",
        "push",
    ):
        raise ValueError("unknown source schedule")
    if data is None:
        data = pipeline.campaigns()
    if not choice["training"] or any(name not in data for name in choice["training"]):
        raise ValueError("missing training capture")
    training = {name: data[name] for name in choice["training"]}
    pooled = choice["pool_advances"]
    # graph.price checks both input classes, rejects late or mixed observations
    # and intersects each site's implementations with the egglog rules.
    menus = graph.price(training, pool_advances=pooled)
    template = next(iter(training.values()))[0]
    if (
        graph.shape(row, include_advances=not pooled)
        != graph.shape(template, include_advances=not pooled)
        or choice["front_end"] != template[0].front_end
        or choice["smem_style"] != template[0].smem_style
        or (not pooled and list(choice["advance_cycles"]) != [w.advance_cycles for w in template])
    ):
        raise ValueError("different graph or launch profile")
    for i, menu in enumerate(menus):
        if menu.get(choice["masks"][i]) != (choice["prices"][i], choice["sources"][i]):
            raise ValueError(f"unmeasured implementation, price or source at site {i}")
    return graph.calendar(template, choice), training


def _eligible(i, row, masks):
    # The early split consumers do not accept an appended sum. Producer
    # 11 itself is split, but feeds the first eligible consumer at 12.
    if not 11 <= i <= 88 or not masks[i] & graph.PUSH:
        return False
    w, consumer = row[i], row[i + 1]
    return (
        w.key in graph.FAMILY
        and w.groups == (4 if w.key == "ffn_pair" else 8)
        and w.frame_bytes == 1024
        and w.payload_bytes == 1024 * w.groups
        and w.slot_cycles == 17
        and consumer.key in (*graph.FAMILY, "vocab_pick")
        and not consumer.snapshots
        and consumer.fusion == "collect_reduce"
        and consumer.packed & 3 == 3
        and masks[i + 1] & graph.COLLECT
        and not masks[i + 1] & graph.NORM_DOWN
    )


def wave9(row):
    """MODEL the 76-tick schedule at fixed GPU budgets without creating prices.

    Only the projected exchanges replace their recorded sender and drain.
    Keep the ordinary lead and join, remove all paired advances and preserve
    other exchanges. No projected window is returned as a capture.
    """
    from . import strict, strict_search

    strict.shape(row)
    if any(w.paired or w.prearm_cycles for w in row):
        raise ValueError("requires a serial capture without prearm")
    if strict_search.visibility_exclusions(row) or any(row[i].advance_cycles for i in (8, 12)):
        raise ValueError("requires qualified advances and full returns at 8 and 12")
    masks = [w.site_mask for w in row]
    sites = [i for i in range(len(row)) if _eligible(i, row, masks)]
    if sites != list(range(11, 89)):
        raise ValueError("requires the 78 eligible posted exchanges")

    # MODEL, from the end of the final sender slot through retirement,
    # including the extra 4096-byte result. Capture replay uses CSV drains.
    drain_ticks = {4: 985, 8: 1193}
    change = 0
    for i in sites:
        w = row[i]
        offsets = live.sender_offsets_ns(w.groups, w.slot_cycles, 1, live.FOUR_SENDER_IMAGE)
        send = offsets[-1] + w.slot_cycles * live.TICK_NS
        cost = send + (w.lead_cycles + drain_ticks[w.groups] + w.join_cycles) * live.TICK_NS
        change += cost - (w.reserved_ns - w.overlap_ns)
    raw = sum(w.reserved_ns - w.overlap_ns for w in row)
    return {
        "status": "MODEL, not built",
        "sites": sites,
        "appended_bytes_per_rank": len(sites) * SUM_BYTES,
        "raw_exposed_ns": raw,
        "exposed_ns": raw + change,
        "period_ns": live.replay(row)[0] + change,
    }


def _consumer_work(training, index, mask):
    """Conservative bound on removable GPU work after dispatch."""
    samples = (row[index] for rows in training.values() for row in rows)
    return min(w.measured_ns - w.dispatch_ns for w in samples if graph.site(w) == mask)


def screen(row, choice, *, credit_ns, extra_cycles=123, added_alms=32000, added_ram=56, data=None):
    """Minimize a proposed overlay on a measured pipeline choice.

    Supply a training or holdout row of the same shape and an optional
    campaign mapping. Only choice["training"] contributes costs. For each
    selected producer, preserve raw DMA, append 64 beats, and replace the
    next group's two-stage collection and normalization with one
    normalization. Only packed rank-pair consumers without snapshots
    qualify. A consumer with a fused down projection keeps its raw path.
    credit_ns is the assumed *net* saving at that consumer, rounded down
    to whole ticks. extra_cycles covers the entire additional drain per
    broadcast, including the appended writes. The default assumes 64 beats
    plus 59 cycles for serialization and handoff. All GPU allowances and
    release advances remain fixed. Resource estimates use the fitted base
    shell and a 75 percent planning limit for logic and memory blocks.
    """
    from ortools.sat.python import cp_model as cp

    if any(type(v) is not int or v < 0 for v in (credit_ns, extra_cycles, added_alms, added_ram)):
        raise ValueError("nonnegative integer costs required")
    if extra_cycles < SUM_BYTES // 64:
        raise ValueError("extra DMA requires at least 64 cycles")
    calendar, training = _baseline(row, choice, data)
    credit = credit_ns // live.TICK_NS * live.TICK_NS
    masks = choice["masks"]
    model = cp.CpModel()
    image = model.new_bool_var("receive_sum")
    if 234058 + added_alms > 427200 * 3 // 4 or 1434 + added_ram > 2713 * 3 // 4:
        model.add(image == 0)
    picked = {}
    wire_costs = []
    for i, w in enumerate(row):
        if not _eligible(i, row, masks):
            continue
        # Never discount measured dispatch or let a long holdout justify
        # more savings than a matched training observation can provide.
        if credit >= _consumer_work(training, i + 1, masks[i + 1]):
            raise ValueError("credit exceeds consumer work after dispatch")
        _, _, arm, lead, drain, join = calendar[i]
        if drain // live.TICK_NS + extra_cycles >= 1 << 24:
            raise ValueError("drain exceeds the reservation field")
        old = 8 * w.slot_cycles * w.groups
        new = WAVE_CYCLES * (w.groups - 1) + LAST_WAVE_CYCLES
        delta = (new + extra_cycles - old) * live.TICK_NS
        use = picked[i] = model.new_bool_var(f"sum_{i}")
        model.add(use <= image)
        wire_costs.append(delta * use)

        # A wire change shifts retirement and all downstream boundaries
        # together. Its consumer saving shortens the time from retirement
        # to the next arm, independently of any other selected site.
        retired = arm + lead + old * live.TICK_NS + drain
        advance = choice["advance_cycles"][i] * live.TICK_NS
        model.add(retired + delta * use + join - advance > arm)
        model.add(calendar[i + 1][2] - credit * use >= retired + STAMP_GUARD_NS)

    count = sum(picked.values())
    raw_bytes = 8 * sum(w.groups * w.frame_bytes for w in row)
    model.add(2**21 + raw_bytes + SUM_BYTES * count <= 2**24)
    saved = credit * count - sum(wire_costs)
    # Strictly prefer the raw image and then fewer changes on a tie.
    model.maximize((len(picked) + 2) * saved - image - count)
    solver = cp.CpSolver()
    solver.parameters.num_search_workers = 1
    if solver.solve(model) != cp.OPTIMAL:
        raise graph.NoSchedule("no optimal overlay")
    sites = [i for i, use in picked.items() if solver.value(use)]
    savings = solver.value(saved)
    return {
        "status": "MODEL, not built",
        "period_ns": choice["period_ns"] - savings,
        "raw_ns": choice["period_ns"],
        "saved_ns": savings,
        "gpu_saved_ns": credit * len(sites),
        "wire_change_ns": solver.value(sum(wire_costs)),
        "appended_bytes_per_rank": SUM_BYTES * len(sites),
        "sites": sites,
        "credit_ns": credit,
        "extra_cycles": extra_cycles,
        "image": bool(solver.value(image)),
    }
