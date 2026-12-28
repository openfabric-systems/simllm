"""Select three connected projection paths with the fitted raw multicast image."""

import itertools
from collections import defaultdict
from pathlib import Path
from statistics import median

from . import live, optimize, projection_rules, retime

DATA = Path(__file__).with_name("reshape.csv")
# Static mixer encoding and return reduction are shared by all three paths.
SHARED = 31 | 32 | 64 | 131072
BITS = {
    "ffn_pair": 128 | 1024 | 2048 | 8192,
    "gdn_project": 256 | 32768,
    "sparse_project": 512 | 4096 | 16384 | 65536,
}
OPTIONS = {
    "ffn_pair": tuple(g | d for g in (0, 128, 1024, 128 | 8192, 1024 | 8192) for d in (0, 2048)),
    "gdn_project": (0, 256, 33024),
    "sparse_project": tuple(
        a | b | c | d for a in (0, 512) for b in (0, 4096) for c in (0, 16384) for d in (0, 65536)
    ),
}


def _check_layout(row):
    """Enforce the physical packing expected by the measured GPU programs."""
    if row[0].key != "lookup" or row[-1].key != "commit" or row[-1].groups:
        raise ValueError("expected a connected graph ending in GPU commit")
    for i, w in enumerate(row):
        if not w.groups and (w.payload_bytes or w.frame_bytes or w.slot_cycles or w.reserved_ns):
            raise ValueError("unexpected GPU-only reservation")
        if not 0 <= w.dispatch_ns <= w.measured_ns or min(w.ranks_ns) <= 0 or len(w.ranks_ns) != 8:
            raise ValueError("invalid rank durations")
        if (
            w.groups != (w.payload_bytes + 1023) // 1024
            or not 0 <= w.groups <= 31
            or (w.groups and (w.frame_bytes != 1024 or w.slot_cycles != 17))
        ):
            raise ValueError("expected the fitted 1 KiB raw layout")
        mixer = (w.key in BITS or w.key == "vocab_pick") and row[i - 1].key != "up"
        packed = (3 if mixer else 0) | (4 if w.key == "ffn_pair" else 0)
        if mixer:
            form = "collect_rms" if w.kernel_mask & 64 else "collect_reduce"
        else:
            form = "collect_reduce" if w.key in {"keep", "inject_dense_post"} else "split"
        if w.packed != packed or w.fusion != form:
            raise ValueError("return or packing does not match the kernel mask")
    frames = sum(w.groups for w in row) * 1024
    if frames > 2**21 or 2**21 + 8 * frames > 2**24:
        raise ValueError("raw buffers exceed the mapped pool")


def profiles(data, *, allow_byte_weights=True, small_scales=True):
    """Build a menu of measured families with identical wire/state contracts.

    No costs are transferred between clock, recording or mixer variants.
    For a given family, use its worst rank at each site across all its
    compatible training observations. New combinations require a holdout.
    """
    if not data:
        raise ValueError("empty training set")
    groups = defaultdict(list)
    reference = None
    for name, steps in data.items():
        if {s[0].tied for s in steps if s} != {0, 1}:
            raise ValueError("need both input classes")
        live.price(steps, worst=True)
        first = steps[0]
        mask = first[0].kernel_mask
        if (
            mask & 31 != 31
            or mask >> 18
            or (mask & 131072 and mask & 64)
            or any(mask & bits not in OPTIONS[k] for k, bits in BITS.items())
        ):
            raise ValueError("unsupported implementation")
        for row in steps:
            if live.summarize(row)["missed"] or len({(w.tied, w.implementation) for w in row}) != 1:
                raise ValueError("inconsistent or late step")
            _check_layout(row)
            signature = tuple(
                (w.key, w.packed, w.payload_bytes, w.groups, w.sm_mhz, w.snapshots) for w in row
            )
            if reference is None:
                reference = signature
            if signature != reference:
                raise ValueError("different hardware, recording or graph")
            groups[mask & SHARED].append((name, row))
    for shared, items in sorted(groups.items()):
        form = tuple(w.fusion for w in items[0][1])
        if any(tuple(w.fusion for w in row) != form for _, row in items):
            raise ValueError("different return kernels")
        observed = {
            key: {row[0].kernel_mask & bits for _, row in items} for key, bits in BITS.items()
        }
        allowed = projection_rules.extract(
            shared, observed, byte_weights=allow_byte_weights, small_scales=small_scales
        )
        for ffn, gdn, sparse in itertools.product(*allowed):
            mask = shared | ffn | gdn | sparse
            prices = []
            sources = []
            for i, w in enumerate(items[0][1]):
                relevant = BITS.get(w.key, 0)
                time, name = max(
                    (row[i].measured_ns, name)
                    for name, row in items
                    if row[i].kernel_mask & relevant == mask & relevant
                )
                prices.append(time)
                sources.append(name)
            yield mask, prices, sources


def search(
    data,
    *,
    guard_ns,
    commit_guard_ns=0,
    allow_byte_weights=True,
    small_scales=True,
    wires=("base", "wide", "compact"),
):
    """Minimize the complete aligned calendar over the eligible family tuples."""
    table = {}
    plans = {}
    for mask, prices, sources in profiles(
        data, allow_byte_weights=allow_byte_weights, small_scales=small_scales
    ):
        # Use an actual recorded group for every price. The selected program
        # changes family only across complete, canonical broadcast boundaries.
        template = data[sources[0]][0]
        for wire in wires:
            period, starts, arms = retime.calendar(
                template, prices, wire=wire, guard_ns=guard_ns, commit_guard_ns=commit_guard_ns
            )
            if period > 16_000_000:
                continue
            key = mask, wire
            table[key] = period
            plans[key] = {"prices": prices, "sources": sources, "releases": starts, "arms": arms}
    if not table:
        raise ValueError("no eligible implementation")
    win = optimize.select(table)
    return {
        **win,
        **plans[win["choice"]],
        "training": sorted(data),
        "guard_ns": guard_ns,
        "commit_guard_ns": commit_guard_ns,
    }


def validate(data, selection, capture):
    """Check the holdout clocks, program and releases, then report timing error."""
    if capture in selection["training"]:
        raise ValueError("holdout is part of training")
    mask, wire = selection["choice"]
    template = data[selection["sources"][0]][0]
    trials = data[capture]
    if {s[0].tied for s in trials if s} != {0, 1}:
        raise ValueError("incomplete holdout")
    for trial in trials:
        stats = live.summarize(trial)
        _check_layout(trial)
        if len({w.tied for w in trial}) != 1:
            raise ValueError("inconsistent input")
        if stats["missed"] or stats["scheduled_ns"] != selection["period_ns"]:
            raise ValueError("late step or wrong period")
        if selection["releases"] != [w.release_ns for w in trial] or selection["arms"] != [
            w.arm_ns for w in trial
        ]:
            raise ValueError("different release or arm")
        for ref, w in zip(template, trial, strict=True):
            if w.implementation != (ref.sm_mhz, mask, ref.snapshots) or (
                w.key,
                w.packed,
                w.payload_bytes,
                w.groups,
                w.fusion,
            ) != (ref.key, ref.packed, ref.payload_bytes, ref.groups, ref.fusion):
                raise ValueError("different graph")
            if w.groups and (
                w.frame_bytes != 1024
                or w.slot_cycles != 17
                or retime.geometry(wire, w.group == 0, w.payload_bytes)
                != (w.lead_cycles, w.drain_cycles, w.join_cycles)
            ):
                raise ValueError("different broadcast reservations")
    # The final receipt is constrained by programmed releases. Separately
    # report the signed within-group errors before guards so the measured
    # period's agreement cannot hide a poor model of individual sites.
    errors = [
        w.measured_ns - p for t in trials for w, p in zip(t, selection["prices"], strict=True)
    ]
    report = retime.report(trials)
    return {
        **report,
        "median_period_error_ns": report["median_tag_ns"] - selection["period_ns"],
        "median_site_error_ns": median(errors),
        "worst_site_overrun_before_guard_ns": max(errors),
        "median_site_absolute_error_ns": median(map(abs, errors)),
        "broadcast_reservation_ns": sum(w.reserved_ns for w in trials[0]),
    }


def optimistic_envelope(data):
    """Mix the fastest observed site from any run and charge only sender slots.

    This deliberately relaxes implementation compatibility and removes
    startup, alignment, guards, lead, drain and join. This is a diagnostic
    on recorded samples, never a schedule or an architectural lower bound.
    """
    rows = [row for steps in data.values() for row in steps]
    if not rows:
        raise ValueError("no measurements")
    shape = [(w.key, w.groups, w.frame_bytes, w.slot_cycles, w.payload_bytes) for w in rows[0]]
    for row in rows:
        if live.summarize(row)["missed"] or shape != [
            (w.key, w.groups, w.frame_bytes, w.slot_cycles, w.payload_bytes) for w in row
        ]:
            raise ValueError("late or incompatible row")
    floor = sum(min(w.measured_ns for w in site) for site in zip(*rows, strict=True))
    slots = sum(live.TICK_NS * 8 * w.groups * w.slot_cycles for w in rows[0])
    return {"steps": len(rows), "sender_slots_ns": slots, "optimistic_ns": floor + slots}


# Fixed training windows precede each independent validation. Keep the early
# holdouts out of later price pools so the sample boundary stays explicit.
INITIAL = (29, 26, 27, 28, 30, 31)
EXPANDED = (*INITIAL, 32, 33, 34)
FINAL = (*EXPANDED, 36, 37, 38, 40, 41)
EXPERIMENTS = {
    "run35": (INITIAL, 1800, ("base", "wide")),
    "run39": (EXPANDED, 1800, ("base", "wide", "compact")),
    "run42": (FINAL, 1800, ("base", "wide", "compact")),
    "run43": (FINAL, 1200, ("base", "wide", "compact")),
    "run45": ((44,), 1800, ("base", "wide", "compact")),
}


def replay(data, capture):
    numbers, guard, wires = EXPERIMENTS[capture]
    training = {f"run{i}": data[f"run{i}"] for i in numbers}
    choice = search(training, guard_ns=guard, wires=wires)
    return choice, validate(data, choice, capture)


if __name__ == "__main__":
    runs = retime.campaigns(DATA)
    for name in EXPERIMENTS:
        selection, actual = replay(runs, name)
        print(name, selection["choice"], selection["candidates"], selection["period_ns"], actual)
    print("Optimistic diagnostic, not built", optimistic_envelope(runs))
