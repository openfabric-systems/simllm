"""Replay measured CC1 image-specific captures and price observed groups.

All costs are integer nanoseconds from an actual release to the slowest
rank's tag. The incoming return and outgoing broadcast both belong to the
profile. No assumed saving for a paired sender or a fused kernel is used.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

from . import graph, live, pipeline, retime

DATA = Path(__file__).with_name("strict.csv")
TARGET_NS = 2_000_000
FIELDS = {"image_id", "paired", "append_bytes", "variant_id"}
PROJECTIONS = {"ffn_pair": 40, "gdn_project": 30, "sparse_project": 10}
APPENDED_RETURN = 1 << 44
OCTET = 7 << 32
FOLD_QUARTER = 7 << 41
# Canonical full mixer masks and independent output-layout fields.
# Only the paired return bit and the listed suffix choices can vary.
OCTET_MASKS = {
    "ffn_pair": (41_404_232_270_271, 3 << 40),
    "gdn_project": (105_794_180_645_311, 0),
    "sparse_project": (1_020_535_778_476_479, 7 << 48),
    "vocab_pick": (6_790_755_612_787_135, 0),
}

# These command layouts have separate paired dense and tied observations.
COMMANDS = {9: "forward", 16: "text", 20: "selective", 21: "childinvalidate", 22: "l2children"}
# Run158 starved a source (0x10) despite on-time tags. Preserve the group 5
# reservation from run154, independently of the holdout and the GPU price.
TEXT_SOURCE_NS = 43_938


# The sequential gather, the two-command residual and the merged grid
# have distinct first reads. Only the observed pairs below qualify for
# earlier consumption on the 128-clock image. Each entry names a whole
# producer and a whole reader, including their exact command layouts.
# Each profile records the merged grid, joint sparse reader and root normalization.
PAIRED_ADVANCES = {
    240: ((False, False, False),),
    363: ((False, False, False), (True, False, False), (True, True, False), (True, False, True)),
    432: ((True, False, False), (True, True, False), (True, False, True)),
    560: ((True, False, False), (True, False, True)),
}


def paired_site(i, merged=False, joint=False, root_norm=False):
    if i == 11:
        return 70438009078207, 44
    extra = (1 << 9) | (1 << 14) | (1 << 23) if merged else 0
    if root_norm:
        extra |= 2 << 41
    if i == 89:
        return 6808347798831551, 2091 | extra
    if i % 2 == 0:
        return 58996418314687, 854045 | extra
    if i % 8 == 7:
        if joint:
            return 475178011099583, 68728932879
        return 1038127964520895, 1050671 | extra
    return 123386366689727, 2093 | extra


def qualified_pair(sender, reader=None):
    """Match the ordered producer and reader with their observed release."""
    return any(
        site(sender) == paired_site(sender.group, *profile)
        and (reader is None or site(reader) == paired_site(sender.group + 1, *profile))
        for profile in PAIRED_ADVANCES.get(sender.advance_cycles, ())
    )


def unqualified_wave(w: live.Window) -> bool:
    """Keep new receivers at full return until a measured reader is qualified."""
    if w.image_id == live.TWO_SENDER_IMAGE:
        return (
            (w.group in (8, 12) and w.advance_cycles > 0)
            or (not w.paired and w.key == "sparse_project" and w.advance_cycles > 400)
            or (
                w.paired
                and w.advance_cycles > 0
                and (
                    w.advance_cycles not in PAIRED_ADVANCES
                    or w.front_end != 21
                    or w.sm_mhz != 1380
                    or not qualified_pair(w)
                )
            )
        )
    return w.image_id == live.FOUR_SENDER_IMAGE and (
        (w.advance_cycles > 0 and (w.paired == 1 or w.group in (8, 12)))
        or (w.key == "sparse_project" and w.advance_cycles > 400)
    )


def source_floor_ns(w: live.Window) -> int:
    if (w.image_id, w.front_end, w.group) == (4, 16, 5):
        return TEXT_SOURCE_NS
    return 0


def schedule_floor_ns(w: live.Window) -> int:
    """Source reservation for new schedules, independent of measured GPU time."""
    # Run375 starved an image 8 sender despite all eight tags being on
    # time. Preserve successful observations at their original dates.
    if (w.image_id, w.front_end, w.group) == (live.TWO_SENDER_IMAGE, 21, 5):
        return 43_146
    return source_floor_ns(w)


def lowering(key: str, mask: int, variant: int) -> dict[str, int]:
    """Decode one whole program. A legal field alone carries no measured price."""
    v = variant
    if key == "commit":
        if v not in (0, 1):
            raise ValueError("unknown commit layout")
        return {"commit": v}
    if key not in PROJECTIONS and key != "vocab_pick":
        if v:
            raise ValueError("unexpected variant outside a projection")
        return {}

    if v & FOLD_QUARTER:
        # Each new schedule replaces exactly the two-row folded prefix.
        # Only the original low 32 bits can describe the retained suffix.
        cut = (v & FOLD_QUARTER) >> 41
        parent = v & ~FOLD_QUARTER
        reference, suffix = OCTET_MASKS[key]
        if (
            cut not in range(1, 8)
            or parent >> 32
            or (mask ^ reference) & ~suffix != APPENDED_RETURN
        ):
            raise ValueError("incompatible folded projection cut")
        original = lowering(key, mask, parent)
        if original["leaf"] != 6 or original["phase"] != 2 or not original["delivery"]:
            raise ValueError("folded cut requires the original two-row normalization")
        return dict(original, fold_quarter=cut)

    if v & OCTET:
        # Reuse every original split-program constraint. The time-major
        # lower owns the complete dot and removes the separate root.
        code = (v & OCTET) >> 32
        split = int((code & 3) in (0, 3))
        reference, suffix = OCTET_MASKS[key]
        if (mask ^ reference) & ~(APPENDED_RETURN | suffix) or v & 1 != split:
            raise ValueError("incompatible octet bank or root")
        original = lowering(key, mask, (v & ~OCTET) | 1)
        if (
            original["phase"] != 2 * original["delivery"]
            or any(original.get(k, 0) for k in ("leaf", "up", "stripe", "projection", "ffn_stream"))
            or original.get("axis", 0) > 1
        ):
            raise ValueError("incompatible octet normalization or consumer")
        return dict(original, dot=split, octet=code)

    # Common fields. The compiler emits at most one new tile per site.
    split, up = v & 1, (v >> 7) & 3
    phase = (v >> 10) & 15
    page, stripe, router, lut, block, order = ((v >> shift) & 3 for shift in range(20, 32, 2))
    # The signed paths preserve the FMA order. The first-word path
    # reuses the split kernel's block-width bits for the bank layout.
    signed, post = (v >> 9) & 1, (v >> 14) & 1
    if post and not signed:
        raise ValueError("post-scaling requires the signed bank")
    # Field 2 selects a collector that publishes the residual pairs
    # followed by a single combined normalization and projection grid.
    # The second bit selects one or two rows per warp for this layout.
    combined = signed and stripe == 2
    if signed and (not split or stripe > 2 or router or lut or block):
        raise ValueError("incompatible signed mixer layout")
    leaf = 1 + post + 2 * stripe if signed else 0
    if signed:
        stripe = 0
    gate = (v >> 16) & 7
    axis = gate if key == "gdn_project" else 0
    if axis:
        if axis > 3 or up or mask & ((1 << 40) | (1 << 31) | (1 << 21)):
            raise ValueError("incompatible recurrent projection")
        gate = 0
    mixer, appended = bool(mask & (1 << 45)), bool(mask & APPENDED_RETURN)
    if axis > 1 and not mixer:
        raise ValueError("paired input requires a mixer")
    if combined and (
        mask & (1 << 43) or (appended and phase != 2) or (not appended and not (mask & (1 << 18)))
    ):
        raise ValueError("incompatible normalization and projection grid")
    if up == 3 or (up == 2 and key != "gdn_project") or ((split or up) and not mixer):
        raise ValueError("incompatible mixer")
    if phase > 10 or (phase and not appended) or (appended and (not mixer or mask & (1 << 43))):
        raise ValueError("incompatible return")
    # The permuted Up, query/key projection, vote and KV readers form a
    # single lowering. Its split form records one extra dependent command.
    projection = 0
    readers = 0
    if key == "sparse_project" and (router or lut):
        if (
            (not router and lut & 1)
            or page != 1
            or stripe
            or up
            or signed
            or (v & 127) != 47
            or not mask & (1 << 48)
        ):
            raise ValueError("invalid sparse projection")
        if router == 3:
            projection = 5 + lut
        else:
            readers = int(bool(router) != bool(lut & 2))
            projection = 1 + 2 * (router - 1) + (lut & 1) if router else 0
        router = lut = 0
    if sum(bool(x) for x in (page, stripe, router, lut, block)) > 1:
        raise ValueError("multiple tile changes in one site")
    if (stripe or router or lut or block) and not split:
        raise ValueError("block layout requires the split projection")
    if lut and up != 1:
        raise ValueError("LUT block requires table Up")
    sparse_page = page if key == "sparse_project" else 0
    if sparse_page:
        if sparse_page != 1 or mask & (1 << 50):
            raise ValueError("invalid sparse sector")
        page = 0
    if page and (key != "gdn_project" or page == 3):
        raise ValueError("invalid recurrent output")
    if (
        gate > 6
        or (gate >= 5 and router)
        or ((gate or router or block or order) and key != "ffn_pair")
    ):
        raise ValueError("invalid FFN variant")
    # The 32-thread two-winner election uses the same keys and tie repair.
    pairs = block == 1 and gate == 5 and order == 0
    if pairs:
        block = 0
    if order == 3 or (order and not block) or block == 1 or (block and gate not in (0, 3)):
        raise ValueError("invalid gate block or interleave")
    allowed = 1 | (7 << 7) | (31 << 10) | (7 << 16) | (0xFFF << 20)
    fields = {
        "dot": split,
        "leaf": leaf,
        "up": up,
        "delivery": int(appended),
        "phase": phase,
        "stripe": stripe,
        "lut": lut,
    }

    if key == "gdn_project":
        allowed |= 31 << 1
        state = (v >> 1) & 31
        # A register-only replacement keeps the original page kernel.
        # Codes 18 and 19 have no public page layout or observations.
        if (
            not (1 <= state <= 17 or 20 <= state <= 23)
            or (state >= 10 and page)
            or not mask & (1 << 46)
        ):
            raise ValueError("invalid recurrent state")
        fields.update(state=state - (3 if state >= 20 else 1), page=page, axis=axis)
    elif key == "ffn_pair":
        allowed |= 0x7E | (1 << 19) | (1 << 15) | (7 << 38)
        stream = (v >> 38) & 7
        duo = (v >> 19) & 1
        co_grid, wide, columns = (v >> 1) & 1, (v >> 2) & 1, (v >> 3) & 15
        packed, keyed = (mask >> 40) & 1, (mask >> 41) & 1
        grouped = (v >> 15) & 1
        if (grouped and not duo) or (duo and not wide):
            raise ValueError("paired coefficients require the wide post")
        # Codes 1 and 3 select eight outputs with different decoders.
        # The other codes give literal column widths.
        lookup = columns == 1
        half_pair = columns == 3
        if lookup or half_pair:
            if not (duo and wide and not grouped):
                raise ValueError("invalid eight-column decoder")
            columns = 8
        if columns not in (2, 4, 8) or (wide and columns != 2 and (not duo or grouped)):
            raise ValueError("invalid FFN post layout")
        if (gate or router or block) and (not packed or keyed or co_grid):
            raise ValueError("alternate gate or router requires packed 100 layout")
        if stream:
            if gate != 5 or pairs or not half_pair or not mixer or (stream >= 6 and up):
                raise ValueError("invalid packed FFN scale axis or activation view")
            fields["ffn_stream"] = stream
        fields.update(
            gate=7 if pairs else gate,
            router=router,
            gate_block=1 + 3 * (block - 2) + order if block else 0,
            wide=6
            if half_pair
            else 5
            if lookup
            else 4
            if duo and columns > 2
            else wide + duo + grouped,
            co_grid=co_grid,
            packed=packed,
            keyed=keyed,
            post=columns.bit_length() - 2,
        )
    elif key == "sparse_project":
        allowed |= 0x7E | (7 << 35)
        rank, values = (v >> 1) & 7, (v >> 4) & 3
        separated = (mask >> 49) & 1
        if (
            (v & 64 and rank not in (6, 7))
            or (rank in (6, 7) and not mask & (1 << 48))
            or values > 2
            or (values and not separated)
        ):
            raise ValueError("invalid sparse rank or KV layout")
        # The joint writers and their folds share full FP32 group records.
        # The ordinal selectors write weights for the original striped reader.
        # Codes 5 and 6 pair the interleaved V writer with its exact
        # four-channel or two-channel reader. The ordered keys stay split.
        tail = (v >> 35) & 7
        if tail:
            required = graph.PAIR_UP | graph.SPARSE_PAGE | (1 << 45) | (1 << 47)
            expected = (0, 0) if tail <= 2 else (1, 2)
            if (
                tail > 6
                or mask & required != required
                or mask & (1 << 40)
                or up
                or rank != 7
                or v & 64
                or projection
                or readers
                or sparse_page != 1
                or (separated, values) != expected
            ):
                raise ValueError("incompatible sparse selector, record layout or fold")
            fields["sparse_tail"] = tail
        fields.update(
            rank=(15 - rank if v & 64 else rank),
            values=values,
            split_kv=separated,
            vote=(mask >> 48) & 1,
            sparse_gate=(mask >> 50) & 1,
            sparse_page=sparse_page,
            projection=projection,
            readers=readers,
        )
    else:
        allowed |= 0x3E
        digit, pick = (v >> 1) & 3, (v >> 3) & 7
        if digit not in (1, 2) or pick not in (3, 5, 6):
            raise ValueError("invalid vocabulary layout")
        fields.update(digit=digit - 1, pick=(3, 5, 6).index(pick))
    if v & ~allowed:
        raise ValueError("unknown physical variant bits")
    return fields


def site(w: live.Window) -> tuple[int, int]:
    """The mask describes the site. The ID distinguishes physical lowerings."""
    if w.site_mask is None or min(w.site_mask, w.kernel_mask) < 0 or w.site_mask & ~w.kernel_mask:
        raise ValueError("missing or inconsistent site mask")
    if w.variant_id & (OCTET | FOLD_QUARTER) and (
        not 12 <= w.group <= 89
        or w.fusion != "collect_reduce"
        or w.packed != (7 if w.key == "ffn_pair" else 3)
        or w.snapshots
    ):
        layout = "folded" if w.variant_id & FOLD_QUARTER else "octet"
        raise ValueError(f"{layout} layout requires a complete packed mixer")
    lowering(w.key, w.site_mask, w.variant_id)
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
        mask, _ = site(w)
        if w.image_id in (live.TWO_SENDER_IMAGE, live.FOUR_SENDER_IMAGE):
            if w.paired and not 11 <= w.group <= 88:
                raise ValueError("invalid sum producer")
            if w.image_id == live.TWO_SENDER_IMAGE and w.paired and w.drain_cycles != 755:
                raise ValueError("inconsistent paired drain")
            incoming = bool(w.group and row[w.group - 1].paired)
            if (
                w.image_id == live.TWO_SENDER_IMAGE
                and incoming
                and row[w.group - 1].advance_cycles
                and not qualified_pair(row[w.group - 1], w)
            ):
                raise ValueError("unmeasured reader on advanced paired return")
            if w.paired and not mask & graph.PUSH:
                raise ValueError("paired delivery requires a posted source")
            if incoming != bool(mask & APPENDED_RETURN) or (
                incoming and w.key not in (*PROJECTIONS, "vocab_pick")
            ):
                raise ValueError("incompatible return")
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
            w.kernel_mask,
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
            if any(map(unqualified_wave, row)):
                raise ValueError("unsafe producer advance in training profile")
            if any(w.budget_ns < source_floor_ns(w) for w in row):
                raise ValueError("unqualified source reservation in training profile")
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
