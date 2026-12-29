"""Print a vertical CC1 timetable from one public simLLM CSV trial.

    python vertical_pdf.py graph.csv run62 0 timetable.pdf

Requires Python 3.10+ and ReportLab (pip install reportlab). All calculations
use integer nanoseconds. Vector plots retain individual 6 ns clock edges.
"""

import argparse
import csv
import itertools
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from reportlab.pdfgen.canvas import Canvas

if __package__:
    from . import live
else:
    import live

RANKS = range(8)
TICK = live.TICK_NS
WIDTH, HEIGHT = 792, 1008
LEFT, RIGHT = 36, WIDTH - 36
INK, MUTED, LINE, PALE = "142D43", "435E72", "CCDAE1", "EDF3F6"
GPU, GUARD = "086D74", "CCDDE2"
LEAD, TX, DRAIN, JOIN, SHARED = "43689F", "D77721", "786095", "AD365B", "18394D"
PHASES = ("Lead", "Send phase", "Drain", "Join")
COLORS = (LEAD, TX, DRAIN, JOIN)
REGULAR, BOLD, MONO = "Helvetica", "Helvetica-Bold", "Courier"


def aligned(ns):
    return (ns + TICK - 1) // TICK * TICK


@dataclass(frozen=True)
class Window:
    group: int
    site: str
    release: int
    arm: int
    budget: int
    ranks: tuple[int, ...]
    frames: int
    slot: int
    lead: int
    drain: int
    join: int
    posted: bool
    overlap: int = 0
    prearm: int = 0
    paired: int = 0
    image_id: int = 0

    @classmethod
    def read(cls, row):
        w = live.read_window(row)
        bits = w.kernel_mask if w.site_mask is None else w.site_mask
        return cls(
            w.group,
            w.key,
            w.release_ns,
            w.arm_ns,
            w.budget_ns,
            w.ranks_ns,
            w.groups,
            w.slot_cycles * TICK,
            w.lead_cycles * TICK,
            w.drain_cycles * TICK,
            w.join_cycles * TICK,
            bool(bits & (1 << 23)) and w.key in {"ffn_pair", "gdn_project", "sparse_project"},
            w.overlap_ns,
            w.prearm_ns,
            w.paired,
            w.image_id,
        )

    @property
    def offsets(self):
        return live.sender_offsets_ns(self.frames, self.slot // TICK, self.paired, self.image_id)

    @property
    def phases(self):
        send = self.offsets[-1] + self.slot if self.frames else 0
        return self.lead, send, self.drain, self.join

    @property
    def last(self):
        return self.release + max(self.ranks)

    @property
    def reserved_until(self):
        return self.arm + sum(self.phases)

    @property
    def end(self):
        if self.frames:
            return self.reserved_until - self.overlap
        return aligned(self.release + self.budget)


def read_trial(path, capture, trial):
    with path.open(encoding="utf-8", newline="") as source:
        rows = [
            row
            for row in csv.DictReader(source)
            if row["capture"] == capture and int(row["trial"]) == trial
        ]
    windows = sorted(map(Window.read, rows), key=lambda w: w.group)
    if [w.group for w in windows] != list(range(91)) or sum(bool(w.frames) for w in windows) != 89:
        raise ValueError("Choose one complete 91-group trial with 89 broadcasts")
    if len({w.image_id for w in windows}) != 1:
        raise ValueError("mixed FPGA images within a step")
    start = 0
    for w in windows:
        if w.release != start or w.arm != (aligned(start + w.budget) - w.prearm if w.frames else 0):
            raise ValueError(f"Calendar disagrees with the 6 ns clock at group {w.group}")
        if min(w.prearm, w.overlap) < 0 or (
            w.prearm + w.overlap and w.prearm + w.overlap >= sum(w.phases)
        ):
            raise ValueError("Invalid overlap")
        if min(w.ranks) < 0 or max(w.ranks) > w.budget:
            raise ValueError(f"Group {w.group} falls outside its GPU budget")
        start = w.end
    return windows, rows[0]


def chunks(windows):
    """Break at release boundaries and balance time across detail pages."""
    count = round(windows[-1].end / 560_000)
    count = min(len(windows), max(1, count))
    cuts = [0]
    for k in range(1, count):
        target = k * windows[-1].end / count
        available = range(cuts[-1] + 1, len(windows) - (count - k) + 1)
        cuts.append(min(available, key=lambda i: abs(windows[i].release - target)))
    cuts.append(len(windows))
    return [windows[a:b] for a, b in itertools.pairwise(cuts)]


def rgb(value):
    return tuple(x / 255 for x in bytes.fromhex(value))


def us(value):
    return f"{value / 1000:,.3f}"


def ms(value):
    return f"{value / 1e6:.6f} ms"


class Page:
    """Coordinates are points from the upper left, with text at its baseline."""

    def __init__(self, doc, title, run, total):
        self.doc = doc
        anchor = f"page{doc.getPageNumber()}"
        doc.bookmarkPage(anchor)
        doc.addOutlineEntry(title, anchor)
        self.box(LEFT, 29, 18, 4, GPU)
        self.text(62, 35, "CC1    /    GX28    /    EIGHT RANKS", 9, GPU, BOLD)
        self.text(RIGHT, 35, run, 10, MUTED, BOLD, "right")
        self.text(LEFT, 76, title, 27, INK, BOLD)
        self.box(LEFT, HEIGHT - 53, RIGHT - LEFT, 0.7, LINE)
        self.text(
            LEFT,
            HEIGHT - 31,
            "simLLM     /     V100 + N3000     /     Synthetic CC1 decode step",
            9,
            MUTED,
        )
        self.text(
            RIGHT,
            HEIGHT - 31,
            f"{doc.getPageNumber():02d}    /    {total:02d}",
            10,
            INK,
            BOLD,
            "right",
        )

    def box(self, x, y, width, height, color):
        if width > 0 and height > 0:
            self.doc.setFillColorRGB(*rgb(color))
            self.doc.rect(x, HEIGHT - y - height, width, height, stroke=0, fill=1)

    def text(self, x, y, label, size=10, color=INK, font=REGULAR, align="left"):
        length = self.doc.stringWidth(label, font, size)
        offset = {"left": 0, "center": 0.5, "right": 1}[align] * length
        self.doc.setFillColorRGB(*rgb(color))
        self.doc.setFont(font, size)
        self.doc.drawString(x - offset, HEIGHT - y, label)

    def key(self, x, y, color, label):
        self.box(x, y - 8, 9, 9, color)
        self.text(x + 14, y, label, 10, MUTED)

    def finish(self):
        self.doc.showPage()


def overview(p, windows, meta, source):
    last = windows[-1].last
    longest = sum(max(w.ranks) for w in windows)
    phases = tuple(map(sum, zip(*(w.phases for w in windows))))
    reserved = sum(phases)
    overlap = sum(w.overlap + w.prearm for w in windows)
    remaining = last - longest - reserved + overlap
    slate = "Full" if int(meta["snapshots"]) else "Reduced"
    p.text(
        LEFT,
        100,
        f"40 layers    /    91 groups    /    89 broadcasts    /    {meta['sm_mhz']} MHz GPU clock    /    {slate} recording",
        11,
        MUTED,
    )
    if windows[0].image_id:
        p.text(
            RIGHT, 100, f"Image {windows[0].image_id}    /    2 ms target", 10, MUTED, BOLD, "right"
        )
    p.box(LEFT, 121, RIGHT - LEFT, 80, INK)
    for x, caption, number in [
        (51, "MEASURED LAST TAG", ms(last)),
        (295, "SCHEDULED PERIOD", ms(windows[-1].end)),
        (536, "MINIMUM GPU SLACK", us(min(w.budget - max(w.ranks) for w in windows)) + " µs"),
    ]:
        p.text(x, 148, caption, 9, "CEE4EB", BOLD)
        p.text(x, 180, number, 22, "FFFFFF", BOLD)

    def meter(y, label, value, color):
        p.text(LEFT, y, label, 11)
        p.box(171, y - 8, 201, 8, PALE)
        p.box(171, y - 8, 201 * value / last, 8, color)
        p.text(453, y, us(value), 10.5, INK, MONO, "right")
        p.text(516, y, f"{value / last:.2%}", 10.5, INK, BOLD, "right")

    def section(y, title):
        p.text(LEFT, y, title, 14, INK, BOLD)
        p.text(453, y, "µs", 10, MUTED, BOLD, "right")
        p.text(516, y, "Share", 10, MUTED, BOLD, "right")
        p.box(LEFT, y + 8, 480, 0.7, LINE)

    section(241, "Step time by interval")
    meter(272, "Last GPU in each group", longest, GPU)
    meter(296, "Net broadcast time", reserved - overlap, TX)
    meter(320, "Slack and clock rounding", remaining, GUARD)
    p.text(
        LEFT,
        346,
        f"Gross reservations {us(reserved)} µs ({reserved / last:.2%}) less {us(overlap)} µs of GPU budget overlap.",
        10,
        MUTED,
    )
    section(390, "Measured GPU intervals")
    for i in RANKS:
        meter(420 + i * 23, f"GPU {i}", sum(w.ranks[i] for w in windows), GPU)
    p.text(
        LEFT,
        609,
        "Release to tag includes dispatch, return handling and connected kernels.",
        10,
        MUTED,
    )
    section(654, "Scheduled exchange intervals")
    for i, (label, value, color) in enumerate(zip(PHASES, phases, COLORS)):
        meter(685 + i * 23, label, value, color)
    meter(786, "Each sender, 0 to 7", sum(w.slot * w.frames for w in windows), TX)
    paired = sum(w.paired for w in windows)
    p.text(
        LEFT,
        811,
        f"{paired} paired exchanges append {paired * live.APPEND_BYTES:,} bytes per receiver."
        if paired
        else "Each sender receives one slot per frame group. Its time is included above.",
        10,
        MUTED,
    )

    p.text(555, 241, "Step timeline", 14, INK, BOLD)
    p.text(RIGHT, 241, "ms", 10, MUTED, BOLD, "right")
    p.box(555, 249, 201, 0.7, LINE)
    p.text(601, 271, "GPU", 9, MUTED, BOLD, "center")
    p.text(677, 271, "Exchange", 9, MUTED, BOLD, "center")
    top, bottom = 284, 785
    scale = (bottom - top) / last
    p.box(570, top, 62, bottom - top, PALE)
    p.box(646, top, 62, bottom - top, PALE)
    for w in windows:
        p.box(570, top + w.release * scale, 62, max(w.ranks) * scale, GPU)
        gap = (w.arm + w.prearm if w.frames else min(w.end, last)) - w.last
        p.box(570, top + w.last * scale, 62, gap * scale, GUARD)
        p.box(646, top + w.arm * scale, 62, sum(w.phases) * scale, TX)
    for t in range(0, last - 225_000, 500_000):
        y = top + t * scale
        p.box(708, y, 10, 0.7, MUTED)
        p.text(RIGHT, y + 3, f"{t / 1e6:.1f}", 9, MUTED, MONO, "right")
    p.text(RIGHT, bottom + 3, f"{last / 1e6:.3f}", 9, INK, BOLD, "right")
    p.text(555, 811, "Time increases downward.", 10, MUTED)

    p.box(LEFT, 844, 720, 91, PALE)
    p.text(50, 867, "How to read utilization", 12, INK, BOLD)
    p.text(
        50,
        887,
        "Shares use measured step time. Net broadcast time excludes overlap with aligned GPU budgets. GPU lanes run in parallel.",
        10.5,
    )
    p.text(
        50,
        903,
        "These intervals do not measure GPU core activity, FPGA logic use or physical link throughput.",
        10.5,
    )
    p.text(
        50,
        922,
        f"Source    {source}     /     One trial     /     6 ns FPGA tick     /     GPU lane labels rounded to 0.01 µs",
        9,
        MUTED,
    )
    p.finish()


def exchange_shapes(windows):
    return Counter((w.frames, w.slot, w.paired, *w.phases) for w in windows if w.frames)


def exchange(p, windows, offset=0):
    """Render up to seven distinct reservations at a common scale per page."""
    image_id = windows[0].image_id
    by_shape = exchange_shapes(windows)
    shapes = list(by_shape)[offset : offset + 7]
    p.text(
        LEFT,
        100,
        "Scheduled time runs downward from the FPGA arm. Each column shows one distinct broadcast reservation.",
        11,
        MUTED,
    )
    for x, name, color in zip((36, 122, 259, 350), PHASES, COLORS):
        p.key(x, 134, color, name)
    p.text(RIGHT, 134, "Time from arm in µs", 10, MUTED, BOLD, "right")
    top, bottom = 208, 692
    scale = (bottom - top) / max(sum(s[3:]) for s in by_shape)
    width = 664 / len(shapes)
    for k in range(0, int((bottom - top) / scale), 1000):
        y = top + k * scale
        p.text(60, y + 3, str(k // 1000), 10, MUTED, MONO, "right")
        p.box(68, y, RIGHT - 68, 0.65, LINE)
    for i, shape in enumerate(shapes):
        n, slot, paired, lead, tx, drain, join = shape
        x = 83 + i * width
        pitch = (width - 15) / 8
        center = x + 4 * pitch
        label = f"{n} wave" + ("s" if n != 1 else "") + (" paired" if paired else " serial")
        p.text(center, 163, label, 9, INK, BOLD, "center")
        p.text(
            center,
            178,
            f"{by_shape[shape]} broadcast" + ("s" if by_shape[shape] != 1 else ""),
            9,
            MUTED,
            REGULAR,
            "center",
        )
        for r in RANKS:
            p.text(x + (r + 0.5) * pitch, 201, str(r), 9, MUTED, BOLD, "center")
        p.box(x, top, pitch * 8, lead * scale, LEAD)
        start = top + lead * scale
        for r in RANKS:
            p.box(x + pitch * r, start, pitch - 1, tx * scale, PALE)
        for j, delta in enumerate(live.sender_offsets_ns(n, slot // TICK, paired, image_id)):
            p.box(x + pitch * (j % 8), start + delta * scale, pitch - 1, slot * scale, TX)
        p.box(x, start + tx * scale, pitch * 8, drain * scale, DRAIN)
        p.box(x, start + (tx + drain) * scale, pitch * 8, join * scale, JOIN)
        for row, ns in enumerate((slot, *shape[3:], sum(shape[3:]))):
            p.text(center, 724 + row * 20, us(ns), 11, INK, BOLD if row == 5 else MONO, "center")
    for i, name in enumerate(("Slot", "Lead", "Send", "Drain", "Join", "Total")):
        p.text(LEFT, 724 + i * 20, name, 10, INK, BOLD)
    p.box(LEFT, 811, 720, 0.7, LINE)
    p.box(LEFT, 846, 720, 88, PALE)
    p.text(50, 870, "Sender order", 12, INK, BOLD)
    if any(s[2] for s in shapes):
        stride, starts = live.paired_wave(image_id)
        order = ", ".join(
            "(" + ",".join(str(r) for r in RANKS if starts[r] == t) + ")"
            for t in sorted(set(starts))
        )
        note = f"{stride}-tick paired waves launch {order}. Send includes gaps. Drain covers the appended sum."
    else:
        note = "Eight sender slots run in rank order in each serial wave. Slot is one sender's scheduled width in µs."
    p.text(50, 891, note, 10.5)
    p.text(
        50,
        910,
        "The lead, sender, drain and join intervals come from the schedule. Actual packet arrival times are unavailable in the CSV.",
        10.5,
    )
    p.finish()


def detail(p, rows, previous):
    # Split each reservation at the page boundary and carry its remaining
    # phases to the next page beside the GPU that shares that interval.
    start, end = rows[0].release, rows[-1].end
    p.text(
        LEFT,
        100,
        f"{us(start)} to {us(end)} µs from step start     /     Time increases downward     /     {sum(bool(w.frames) for w in rows)} broadcast starts",
        11,
        MUTED,
    )
    p.key(36, 132, GPU, "Release to tag")
    p.key(148, 132, GUARD, "Unused GPU budget")
    for x, name, color in zip((289, 354, 459, 537), PHASES, COLORS):
        p.key(x, 132, color, name)
    p.key(600, 132, SHARED, "Budget overlap")
    top, bottom = 199, 883
    scale = (bottom - top) / (end - start)
    gx, gp = 224, 25
    fx, fp = 439, 20
    sx, sp = 533, 18
    for x, title in [
        (gx + 4 * gp, "GPU rank and elapsed µs"),
        (fx + 2 * fp, "FPGA phases"),
        (sx + 4 * sp, "Sender rank"),
    ]:
        p.text(x, 165, title, 10.5, INK, BOLD, "center")
    for x, name, align in [
        (LEFT, "ID", "left"),
        (64, "Site", "left"),
        (211, "Release µs", "right"),
        (RIGHT, "Max µs", "right"),
    ]:
        p.text(x, 186, name, 10, MUTED, BOLD, align)
    for rank in RANKS:
        for x, pitch in [(gx, gp), (sx, sp)]:
            p.text(x + (rank + 0.5) * pitch, 186, str(rank), 10, MUTED, BOLD, "center")
    for i, (name, color) in enumerate(zip(("L", "S", "D", "J"), COLORS)):
        p.text(fx + (i + 0.5) * fp, 186, name, 10, color, BOLD, "center")
    p.text(525, 186, "O", 10, SHARED, BOLD, "center")

    for x, pitch, n in [(gx, gp, 8), (fx, fp, 4), (sx, sp, 8)]:
        for rank in range(n):
            p.box(x + rank * pitch + 1, top, pitch - 2, bottom - top, PALE)
    for w in rows:
        p.box(LEFT, top + (w.release - start) * scale, RIGHT - LEFT, 0.55, LINE)

    def reservation(w):
        def span(x, width, ns, duration, color):
            a, b = max(start, ns), min(end, ns + duration)
            p.box(x, top + (a - start) * scale, width, (b - a) * scale, color)

        cursor = w.arm
        for i, duration in enumerate(w.phases):
            span(fx + i * fp + 1, fp - 2, cursor, duration, COLORS[i])
            if i == 1:
                for j, delta in enumerate(w.offsets):
                    x = sx + (j % 8) * sp + 1
                    span(x, sp - 2, cursor + delta, w.slot, TX)
            cursor += duration
        span(522, 6, w.arm, w.prearm, SHARED)
        span(522, 6, w.end, w.overlap, SHARED)

    if previous and previous.overlap:
        reservation(previous)
    for w in rows:
        y = top + (w.release - start) * scale
        # Align each row label to the release, including short startup groups.
        baseline = y + 10
        p.text(LEFT, baseline, f"{w.group:02d}", 9.5, MUTED, MONO)
        p.text(64, baseline, w.site, 9.7, INK, BOLD)
        p.text(211, baseline, us(w.release), 10, INK, MONO, "right")
        p.text(RIGHT, baseline, us(max(w.ranks)), 10, INK, MONO, "right")
        for rank, elapsed in enumerate(w.ranks):
            x = gx + rank * gp + 1
            gap = (w.arm + w.prearm if w.frames else w.end) - w.release - elapsed
            p.box(x, y, gp - 2, elapsed * scale, GPU)
            p.box(x, y + elapsed * scale, gp - 2, gap * scale, GUARD)
            if elapsed * scale >= 8.5:
                label = f"{elapsed / 1000:.2f}"
                size = 7.6 if len(label) <= 5 else 6.6
                p.text(
                    x + (gp - 2) / 2,
                    y + elapsed * scale / 2 + 2.6,
                    label,
                    size,
                    "FFFFFF",
                    BOLD,
                    "center",
                )
        if w.frames:
            gap_start = max(w.release, previous.reserved_until if previous else 0)
            if (w.arm - gap_start) * scale >= 11:
                mid = top + ((w.arm + gap_start) / 2 - start) * scale + 3
                p.text(fx + fp * 2, mid, us(sum(w.phases)) + " µs", 9, INK, BOLD, "center")
                method = "Pair + sum" if w.paired else "Post" if w.posted else "Read"
                units = "frame" if w.frames == 1 else "frames"
                p.text(
                    sx + sp * 4,
                    mid,
                    f"{method}   /   {w.frames} {units} per sender",
                    8.5,
                    INK,
                    REGULAR,
                    "center",
                )
            reservation(w)
        previous = w
    p.box(LEFT, bottom, RIGHT - LEFT, 0.7, LINE)
    p.text(
        LEFT,
        904,
        "Max is the longest measured release-to-tag interval. FPGA labels show the total reservation for each broadcast.",
        10,
        MUTED,
    )
    p.text(
        LEFT,
        923,
        "O marks time shared with an aligned GPU budget. Broadcast tails continue on the next page. See page 2 for slot widths.",
        10,
        MUTED,
    )
    p.finish()


def main():
    parser = argparse.ArgumentParser(description="Draw a vertical eight-rank CC1 timetable.")
    parser.add_argument("csv", type=Path)
    parser.add_argument("capture")
    parser.add_argument("trial", type=int)
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()
    rows, meta = read_trial(args.csv, args.capture, args.trial)
    run = f"{args.capture}    /    trial {args.trial}"
    sections = chunks(rows)
    shape_pages = range(0, len(exchange_shapes(rows)), 7)
    doc = Canvas(str(args.pdf), pagesize=(WIDTH, HEIGHT), pageCompression=1, invariant=1)
    doc.setTitle(f"CC1 timetable for {args.capture}, trial {args.trial}")
    doc.setAuthor("simLLM")

    def page(title):
        return Page(doc, title, run, 1 + len(shape_pages) + len(sections))

    overview(page("Decode timetable and utilization"), rows, meta, args.csv.name)
    for offset in shape_pages:
        exchange(page("Broadcast slots by sender"), rows, offset)
    previous = None
    for section in sections:
        title = f"Groups {section[0].group:02d} to {section[-1].group:02d}"
        detail(page(title), section, previous)
        previous = section[-1]
    doc.save()


if __name__ == "__main__":
    main()
