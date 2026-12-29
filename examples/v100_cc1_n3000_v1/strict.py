"""Replay measured CC1 image-specific captures and price observed groups.

All costs are integer nanoseconds from an actual release to the slowest
rank's tag. The incoming return and outgoing broadcast both belong to the
profile. No assumed saving for a paired sender or a fused kernel is used.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

from . import live, pipeline, retime

DATA = Path(__file__).with_name("strict.csv")
TARGET_NS = 2_000_000
FIELDS = {"image_id", "paired", "append_bytes", "variant_id"}
PROJECTIONS = {"ffn_pair": 40, "gdn_project": 30, "sparse_project": 10}


def site(w: live.Window) -> tuple[int, int]:
    """The mask describes the site. The ID distinguishes physical lowerings."""
    if w.site_mask is None or min(w.site_mask, w.kernel_mask) < 0 or w.site_mask & ~w.kernel_mask:
        raise ValueError("missing or inconsistent site mask")
    return w.site_mask, w.variant_id


def shape(row):
    """Require a complete, on-time trace and return its physical price domain."""
    if live.summarize(row)["missed"]:
        raise ValueError("late trial")
    if not row[0].image_id or len({(w.implementation, w.tied) for w in row}) != 1:
        raise ValueError("missing image or mixed implementation")
    if row[0].tied not in (0, 1):
        raise ValueError("missing input class")
    counts = Counter(w.key for w in row)
    if (
        row[0].key != "lookup"
        or row[-1].key != "commit"
        or sum(bool(w.groups) for w in row) != 89
        or any(counts[key] != n for key, n in PROJECTIONS.items())
    ):
        raise ValueError("incomplete CC1 workload")
    for w in row:
        site(w)
        if (
            len(w.ranks_ns) != 8
            or min(w.ranks_ns) <= 0
            or not 0 <= w.dispatch_ns <= w.measured_ns
            or w.sm_mhz <= 0
            or w.snapshots not in (0, 1)
            or min(w.front_end, w.smem_style, w.lead_cycles, w.drain_cycles, w.join_cycles) < 0
        ):
            raise ValueError("invalid rank timing or launch profile")
        if (
            not 0 <= w.groups <= 31
            or w.payload_bytes < 0
            or w.groups != (w.payload_bytes + 1023) // 1024
            or (w.groups == 0) != (w.key in {"normalize", "commit"})
            or (w.groups and (w.frame_bytes != 1024 or w.slot_cycles != 17))
            or (not w.groups and (w.frame_bytes or w.slot_cycles or w.reserved_ns))
        ):
            raise ValueError("inconsistent frame layout")
    return tuple(
        (
            w.key,
            w.fusion,
            w.packed,
            w.sm_mhz,
            w.snapshots,
            w.front_end,
            w.smem_style,
            w.payload_bytes,
            w.frame_bytes,
            w.groups,
            w.slot_cycles,
            w.lead_cycles,
            w.drain_cycles,
            w.join_cycles,
            w.advance_cycles,
            w.prearm_cycles,
            w.delivery,
        )
        for w in row
    )


def campaigns(path: Path = DATA):
    """Load a separate export. A single input class may be viewed but not priced."""
    with path.open(newline="", encoding="utf-8") as source:
        if not FIELDS.issubset(next(csv.reader(source), [])):
            raise ValueError("missing image-specific CSV fields")
    data = retime.campaigns(path)
    if not data:
        raise ValueError("no captures")
    for rows in data.values():
        live.price(rows, worst=True)
        if len({shape(row) for row in rows}) != 1:
            raise ValueError("delivery or framing changed within a campaign")
    return data


def price(training):
    """Per site, map each measured (mask, variant) to (worst time, capture).

    Separate each image, clock, framing and overlap profile. All trials of
    each training capture use one implementation per site. A new variant
    has no entry until measured with both input classes.
    """
    if not training:
        raise ValueError("empty training")
    reference = None
    menus = [{} for _ in range(91)]
    for name, rows in training.items():
        if {row[0].tied for row in rows if row} != {0, 1}:
            raise ValueError("need both dense and tied trials")
        costs = live.price(rows, worst=True)
        for row in rows:
            profile = shape(row)
            if reference is None:
                reference = profile
            if profile != reference:
                raise ValueError("different image, framing, launch or overlap profile")
        for menu, w, cost in zip(menus, rows[0], costs, strict=True):
            key = site(w)
            menu[key] = max(menu.get(key, (0, "")), (cost, name))
    return menus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--capture", action="append", help="limit output to this capture")
    args = parser.parse_args()
    data = campaigns(args.csv)
    for name in args.capture or data:
        rows = data[name]
        print(name, "MEASURED release to final token tag", retime.report(rows))
        print("DERIVED calendar accounting", pipeline.account(rows))


if __name__ == "__main__":
    main()
