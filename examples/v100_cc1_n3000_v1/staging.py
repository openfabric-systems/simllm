"""Retime the eight-rank CC1 model with early weight staging.

This is a fixed graph for a 40-layer decode and a default 512-lane mixer. Each timing
change reschedules producers and consumers, including DMA, network issue and
DDR retirement. Multiply packet counts by eight for the symmetric fabric.
Times use 16 ns ticks except where a field explicitly indicates ns.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from math import ceil, isfinite

from .fabric import capacity, cells
from .model import NATIVE, TICK, tree

# Producer ticks for each remote 256 B cell and the final local 1024 B
# stripe in the simulated output projection. PCIe visibility is unverified.
_READY = (
    (183, 185, 185, 183, 183, 183, 184, 184)
    + (183, 183, 184, 184, 184, 183, 185, 183)
    + (184, 184, 184, 185, 269, 276, 299, 301)
    + (301, 302, 299, 300, 301)
)
_PROJECT = "peer1f1p0"
# The receipt calendar names six individual boundary kernels more briefly
# than the PTX model. Keep whichever name the caller supplied in the replay.
_ALIASES = {
    "eight/core/core_lookup": "lookup",
    "res/n1024_0": "normalize",
    "eight/gr/initial": "initial",
    "eight/core/b0": "up",
    "eight/grplus/keep": "keep",
    "eight/core/end32": "commit",
}
_FRAGMENTS = {
    "ffn_pair": ("mov", "reduce_plus288c8_256"),
    "gdn": ("spair32768", "recc5"),
    "sparse": (
        "stwoPipe1664",
        "eight/core/rotaryFull",
        "eight/core/combined",
        "eight/qsa/score_2_128",
        "eight/qsa/wide4_2_128",
        "eight/qsa/last_2_64",
    ),
}
# Only these variants preserve their respective inputs and output shapes.
# They have no fallback price. Giving a price selects that implementation.
_ALTERNATIVES = {
    "spair32768": ("stwoPipe768", "stwoPack768"),
    "stwoPipe1664": ("stwo1664", "stwoPack1664"),
    _PROJECT: ("s2p4096", "peer_rebuilt", "peer4f0p0", "peer4f1p0", "peer8f1p0"),
    "reduce_plus288c8_256": ("pub8all_128",),
}


def _variants(keys, stream):
    selected = {}
    for base, candidates in _ALTERNATIVES.items():
        matches = keys.intersection((base, *candidates))
        if len(matches) > 1:
            raise ValueError(f"multiple prices competing for {base}")
        if matches:
            selected[base] = matches.pop()
    whole = keys.intersection(("gdn_project", "sparse_project"))
    if _PROJECT in selected and whole:
        raise ValueError("projection price overlaps a group")
    if stream and (_PROJECT in selected or whole):
        raise ValueError("replacing projection requires new visibility marks or stream=False")
    if "joint" in keys and "gdn" in keys:
        raise ValueError("joint replaces the complete gdn group")
    return selected


# Simulated work ticks excluding launch.
_WORK = {
    "spair32768": ("GDN inputs", 414),
    "recc5": ("Fused GDN", 380),
    "stwoPipe1664": ("QKV and index", 752),
    "eight/core/rotaryFull": ("RoPE and append", 259),
    "eight/core/combined": ("Score + select", 986),
    "eight/qsa/score_2_128": ("Score and sum", 633),
    "eight/qsa/wide4_2_128": ("Merge tiles", 340),
    "eight/qsa/last_2_64": ("Normalize and gate", 132),
    "mov": ("Fused experts", 933),
    "reduce_plus288c8_256": ("Local partial sum", 225),
    _PROJECT: ("Output projection", 302),
}


@dataclass(frozen=True)
class Event:
    id: int
    site: int
    kind: str
    label: str
    key: str
    start: int
    body: int
    end: int
    bytes: int
    parents: tuple[int, ...]


@dataclass(frozen=True)
class Packet:
    site: int
    id: int
    shift: int
    plane: int
    bytes: int
    wire_payload: int
    offset: int
    issue_ns: int
    deadline: int


@dataclass(frozen=True)
class Site:
    site: int
    begin: int
    end: int


@dataclass(frozen=True)
class Replay:
    events: tuple[Event, ...]
    packets: tuple[Packet, ...]
    sites: tuple[Site, ...]

    @property
    def period_ns(self):
        return self.sites[-1].end * TICK


def _positive(x, label):
    if type(x) not in (int, float) or not isfinite(x) or x <= 0:
        raise ValueError(f"invalid {label} value {x!r}")
    return x


class _Prices:
    """Consume a scalar or one price per occurrence. Reject unused calibration."""

    def __init__(self, prices):
        self.ns = dict(prices or {})
        self.used = Counter()

    def ticks(self, key, default):
        if key not in self.ns:
            return default
        value = self.ns[key]
        if isinstance(value, (list, tuple)):
            if self.used[key] == len(value):
                raise ValueError(f"too few prices for {key}")
            value = value[self.used[key]]
        self.used[key] += 1
        return ceil(_positive(value, key) / TICK)

    def check(self):
        for key, value in self.ns.items():
            if not self.used[key] or (
                isinstance(value, (list, tuple)) and self.used[key] != len(value)
            ):
                raise ValueError(f"unused or overlapping price for {key}")


@cache
def _row(size):
    return tuple((c.shift, c.plane, c.payload, c.offset) for c in cells(size))


_WAVES = tuple(_row(512)[i : i + 4] for i in range(0, 14, 4))


@dataclass(frozen=True)
class Mixer:
    """Unbuilt 200 MHz arithmetic variants. Keep the original reduction order."""

    lanes: int = 512
    rows: int = 768
    split: bool = False

    def __post_init__(self):
        if type(self.lanes) is not int or self.lanes <= 0:
            raise ValueError("positive integer lane count required")
        if type(self.rows) is not int or not 512 <= self.rows < 1024 or self.rows % 8:
            raise ValueError("the leading batch must contain at least 512 rows in sets of eight")
        if type(self.split) is not bool:
            raise ValueError("split must be boolean")

    def down(self, width):
        return tree(4 * width, 2048, 4, self.lanes, 6) + 53

    def part(self, rows, leaves=16):
        return 8 * max(6, ceil(rows * leaves / self.lanes))

    def finish(self, rows):
        # Reuse the 16 leaves already evaluated on the first low multicast.
        return tree(rows, 256, 8, self.lanes, 6) - self.part(rows, 32) + self.part(rows)


def _ticks(cycles):
    return ceil(5 * cycles / TICK)


class _Plan:
    def __init__(
        self,
        release,
        local,
        stream,
        lead,
        ddr,
        flight,
        setup,
        bridge,
        gap,
        gpu,
        receipts,
        fpga,
        ffn_lead,
        down_first,
        prepost,
        ordering,
        mixer,
        gpu_floors,
    ):
        self.gpu_floors = gpu_floors
        self.gpu_index = 0
        self.mixer = mixer
        self.release, self.stream, self.lead = release, stream, lead
        self.ddr, self.flight, self.setup, self.bridge = ddr, flight, setup, bridge
        self.gpu, self.receipts, self.fpga = gpu, receipts, fpga
        self.variants = _variants(gpu.ns.keys() | receipts.ns.keys(), stream)
        self.events: list[Event] = []
        self.packets: list[Packet] = []
        self.sites: list[Site] = []
        self.local, self.gap = local, gap
        self.issue = 0
        self.port = [0] * 4
        self.retire = ()
        self.up_free = None
        self.ffn_lead, self.down_first = ffn_lead, down_first
        self.prepost, self.ordering = prepost, ordering

    def emit(self, kind, label, key, work, *deps, size=0, launch=0, floor=0):
        parents = tuple(sorted(set(deps))) or self.boundary
        start = max(floor, max((self.events[j].end for j in parents), default=0))
        idx = len(self.events)
        body = start + launch
        self.events.append(
            Event(idx, self.site, kind, label, key, start, body, body + work, size, parents)
        )
        return idx

    def kernel(self, key, label, ticks, launch, *deps):
        alias = _ALIASES.get(key)
        if alias and (alias in self.gpu.ns or alias in self.receipts.ns):
            key = alias
        if key in self.receipts.ns:
            ticks = self.receipts.ticks(key, None)
            launch = 0
        else:
            ticks = self.gpu.ticks(key, ticks)
        floor = 0
        if self.gpu_floors is not None:
            if self.gpu_index >= len(self.gpu_floors):
                raise ValueError("too few GPU release floors")
            floor = self.gpu_floors[self.gpu_index]
            self.gpu_index += 1
        idx = self.emit("GPU", label, key, ticks, *self.last_gpu, *deps, launch=launch, floor=floor)
        self.last_gpu = (idx,)
        return idx

    def arithmetic(self, key, label, ticks, *deps):
        kind = "Sigmoid" if key == "sig" else "ASU"
        return self.emit(kind, label, key, self.fpga.ticks(label, ticks), *deps)

    def load(self, label, size, *deps, floor=0):
        # At 200 MHz, 16 setup cycles and at most 14.4 GB/s of Q4 conversion.
        # FP16 router weights bypass conversion.
        rate = self.ddr.delivered_gbps if size == 135168 else self.ddr.effective_gbps
        work = self.fpga.ticks(label, 5 + ceil(size / (Fraction(str(rate)) * TICK)))
        return self.emit("DDR", label, "pre", work, *deps, size=size, floor=floor)

    def transfer(self, label, size, *deps, key="io"):
        work = self.setup + ceil(size / self.bridge)
        if key == "suffix":
            # No second setup. Carry fractional time across the cut only
            # if the second half was already ready before the first drained.
            finish = self.events[self.last_io[0]].end
            ready = max(self.events[j].end for j in deps)
            prefix = size / self.bridge
            carry = ceil(prefix) - prefix if ready < finish else 0
            work = ceil(prefix - carry)
        idx = self.emit("IO", label, key, work, *self.last_io, *deps, size=size)
        self.last_io = (idx,)
        return idx

    def network(self, key, label, packets, *deps):
        # Each packet uses a shared issue slot and a separate plane slot.
        # The issue grid continues across all 82 sites.
        release = max(self.events[j].end for j in deps)
        idx = len(self.events)
        size = end = 0
        for shift, plane, payload, offset in packets:
            earliest = max(release * TICK, self.issue, self.port[plane])
            start = ((earliest + 5) // 6) * 6
            beats = ceil(payload / 64)
            self.issue = start + 6 * (beats + self.gap)
            self.port[plane] = start + 128
            padded = beats * 64
            finish_ps = (start + self.flight) * 1000 + (384 + padded) * 320
            deadline = (finish_ps + 15999) // 16000
            self.packets.append(
                Packet(self.site, idx, shift, plane, payload, padded, offset, start, deadline)
            )
            size += payload
            end = max(end, deadline)
        return self.emit("RNIC", label, key, end - release, *deps, size=size)

    def row(self, label, size, producer):
        return self.network("row", label, _row(size), producer)

    def gather(self, label, size, producer, *, normalize=False):
        upload = self.transfer("Upload slice", size, producer)
        receive = self.row(label, size, upload)
        deps = [receive]
        if normalize:
            deps.append(self.kernel("res/n1024_0", "Normalize", 179, self.local, upload))
        return self.transfer("Publish gather", 8 * size, *deps)

    def gpu_mix(self, producer):
        if self.site == 1 and "inject_dense_post" in self.receipts.ns:
            down = self.kernel("inject_dense_post", "Inject through post", None, 0, producer)
        elif self.site == 1:
            self.kernel("inject", "Inject", 181, NATIVE.ordered, producer)
            self.kernel("ple/single_dense", "PLE gate and conv", 698, self.local)
            down = self.kernel("eight/gr/post", "Norm + dots", 389, self.local)
        elif self.site == 0:
            down = self.kernel("eight/grplus/keep", "Fused GR down", 399, NATIVE.ordered, producer)
        else:
            down = self.kernel("eight/gr/initial", "GR down", 287, NATIVE.ordered, producer)
        low = self.gather("Gather down", 68 if self.site == 0 else 64, down)
        up = self.kernel("eight/core/b0", "GR up", 208, NATIVE.ordered, low)
        # Router projection and GPU publication may start together.
        upload = self.transfer("Upload slice", 512, up)
        receive = self.row("Gather up", 512, upload)
        self.transfer("Publish gather", 4096, receive)
        return receive

    def initial(self):
        dispatch = ()
        if not {"lookup", "eight/core/core_lookup"}.intersection(self.receipts.ns):
            dispatch = (self.emit("Launch", "Dispatch", "launch", NATIVE.first),)
        lookup = self.kernel("eight/core/core_lookup", "Lookup", 169, 0, *dispatch)
        words = self.gather("Gather embeddings", 1024, lookup)
        if "expand_ple" in self.receipts.ns:
            ple = self.kernel("expand_ple", "Expand and PLE", None, 0, words)
        else:
            self.kernel("eight/core/core_expand", "Expand", 115, NATIVE.ordered, words)
            ple = self.kernel("eight/core/ple8", "PLE projection", 464, self.local)
        self.gpu_mix(self.gather("Gather PLE", 2560, ple, normalize=True))

    def final(self):
        if "vocab_pick" in self.receipts.ns:
            winner = self.kernel("vocab_pick", "Vocabulary and local winner", None, 0)
        else:
            for i in range(4):
                self.kernel("digit2_7760", "Vocabulary", 1622, self.local if i else NATIVE.ordered)
            winner = self.kernel("eight/core/tile32", "Local winner", 191, self.local)
        picks = self.gather("Gather picks", 256, winner)
        self.kernel("eight/core/end32", "Commit token", 100, NATIVE.ordered, picks)

    def compute(self, attention):
        # Collapse a measured group to one edge, including all launches.
        name = ("sparse" if self.site % 8 == 6 else "gdn") if attention else "ffn_pair"
        keys = (name,) if name in self.receipts.ns else _FRAGMENTS[name]
        if name == "gdn" and ("joint" in self.gpu.ns or "joint" in self.receipts.ns):
            keys = ("joint",)
        if attention:
            whole = name + "_project"
            keys = (whole,) if whole in self.receipts.ns else (*keys, _PROJECT)
        for i, base in enumerate(keys):
            key = self.variants.get(base, base)
            label, ticks = _WORK.get(base, (base, None))
            if key != base:
                ticks = None
            if key == "joint":
                label = "GDN inputs and recurrence"
            launch = self.release if i == 0 else self.local
            if self.stream and key == _PROJECT:
                cuts = {}
                last = 0
                for mark in sorted(set(_READY)):
                    if not last:
                        idx = self.kernel(key, label, mark, launch)
                    else:
                        idx = self.emit("GPU tail", label, key, mark - last, *self.last_gpu)
                        self.last_gpu = (idx,)
                    cuts[mark] = idx
                    last = mark
                return [cuts[m] for m in _READY]
            idx = self.kernel(key, label, ticks, launch)
            if self.site == 1 and i == 0:
                self.retire = (idx,)
        return [idx] * (29 if attention else 15)

    def scatter(self, sources):
        # One ordered PCIe operation. Carry fractional ticks through
        # successive cells until a later producer stalls the transfer.
        per_peer = (len(sources) - 1) // 7
        joins = []
        cursor = 0
        for i, source in enumerate(sources):
            local = i == len(sources) - 1
            size = 256 * (per_peer if local else 1)
            label = "DMA local" if local else f"DMA cell {i:02}"
            ready = self.events[source].end
            start = max(ready, self.events[self.last_io[0]].end) if self.last_io else ready
            cursor = (start + self.setup if i == 0 else max(cursor, ready)) + size / self.bridge
            idx = self.emit(
                "IO", label, "cell", ceil(cursor) - start, source, *self.last_io, size=size
            )
            self.last_io = (idx,)
            if local:
                joins.append(idx)
            else:
                packet = (i // per_peer + 1, i % 4, 256, i % per_peer * 256)
                joins.append(self.network("cut", f"Scatter cell {i:02}", (packet,), idx))
        return self.arithmetic("asu_tail", "Finish sum", 4, *joins)

    def mix(self, summed, lower, upper):
        acc = self.arithmetic("inject", "Inject local", 5, lower, summed, *self.migration)
        for n, wave in enumerate(_WAVES):
            arrival = self.network("wave", f"Stripe wave {n}", wave, summed)
            acc = self.arithmetic("inject", f"Inject wave {n}", 10 if n < 3 else 5, acc, arrival)
        scale = self.arithmetic("rms", "Norm tree + scale", 42, acc)
        gate = self.site != 79
        spec = self.mixer
        a = self.arithmetic(
            "low", "Down 16 + gate" if gate else "Down 16", _ticks(spec.down(16 + gate)), scale
        )
        first = self.row("Low A", 34 if gate else 32, a)
        b = self.arithmetic("low", "Down 16", _ticks(spec.down(16)), a)
        second = self.row("Low B", 32, b)
        self.retire = lower, upper, a, first, b, second
        early = self.arithmetic(
            "early", "Up A · 16 leaves", _ticks(spec.part(1024)), upper, first, b
        )
        rows, rest = spec.rows, 1024 - spec.rows
        wide = self.arithmetic("up", f"Up finish {rows}", _ticks(spec.finish(rows)), early, second)
        sigmoid = self.arithmetic("sig", "Sigmoid A", _ticks(rows // 8), wide)
        tail = self.arithmetic("up", f"Up finish {rest}", _ticks(spec.finish(rest)), wide)
        drain = self.arithmetic("sig", "Sigmoid B + drain", _ticks(36 + rest // 8), sigmoid, tail)
        if spec.split:
            # Four streams of 128 channels fit in the leading batch. The
            # first half still needs the complete sigmoid drain and can only
            # reuse the dot lanes once the last up rows have finished.
            ready = self.emit("Pipeline", "Sigmoid A drain", "sigmoid_ready", _ticks(36), sigmoid)
            left = self.arithmetic("mix", "Mix first 128", _ticks(18), ready, tail)
            mixed = self.arithmetic("mix", "Mix last 128", _ticks(18), left, drain)
            packets = _row(512)
            groups = (
                (packets[:4], left),
                (packets[4:7], left),
                (packets[7:11], mixed),
                (packets[11:], mixed),
            )
        else:
            mixed = self.arithmetic("mix", "Finish mix", _ticks(18), drain, tail)
            groups = tuple((wave, mixed) for wave in _WAVES)
        self.up_free = mixed
        waves = [
            self.network("mixed", f"Mix wave {n}", wave, producer)
            for n, (wave, producer) in enumerate(groups)
        ]
        return mixed, waves

    def route(self, logits):
        received = self.row("Gather FP32 logits", 128, logits)
        selection = self.arithmetic("top", "Top 8 and softmax", 38, logits, received)
        self.transfer("Publish route", 64, selection)

    def arm(self):
        """Reserve an early GPU launch and wait for the ordered input epoch."""
        previous = next(e for e in reversed(self.events) if e.kind == "GPU")
        busy = []
        for packet in reversed(self.packets):
            if packet.site < previous.site:
                break
            end = packet.issue_ns + 6 * (packet.wire_payload // 64 + self.gap)
            busy.append((packet.issue_ns, end))

        def free(t):
            # The launch takes eleven 6 ns issue slots. Multiples of three
            # 16 ns ticks are the intersection of the two issue grids.
            return all(t * TICK >= end or t * TICK + 66 <= start for start, end in busy)

        start = (self.begin - self.prepost) // 3 * 3
        while start >= previous.end and not free(start):
            start -= 3
        if start < previous.end:
            start = (previous.end + 2) // 3 * 3
            while not free(start):
                start += 3
        arm = self.emit("Arm", "Prepost group", "arm", self.prepost, previous.id, floor=start)
        valid = self.transfer("Ready epoch", 4, *self.boundary, key="epoch")
        if self.ordering:
            valid = self.emit("Ordering", "Ordering delay", "ordered", self.ordering, valid)
        wait = self.events[valid].end - self.events[arm].end
        if wait > 0:
            arm = self.emit("Wait", "Await epoch", "wait", wait, arm)
        self.last_gpu = (arm, valid)

    def ffn_load(self):
        floor = self.begin - self.ffn_lead
        router = next(e for e in reversed(self.events) if e.key == "logits")
        if not self.down_first:
            return self.load("Norm, gate, down", 180224, router.id, floor=floor)
        # One contiguous lower transfer. Down weights use retired storage.
        # The side data may not occupy the router's bank until its last read.
        last = next(e for e in reversed(self.events) if e.kind == "DDR")
        down_ticks = 147456 // 192  # 12 GB/s, omit setup for a conservative floor
        return self.load(
            "Norm, gate, down",
            180224,
            *self.retire,
            last.id,
            floor=max(floor, router.end - down_ticks),
        )

    def layer(self):
        if self.prepost:
            self.arm()
        attention = self.site % 2 == 0
        self.migration = ()
        if self.site == 0:
            router = self.load("Load weights", 135168)
        elif self.site >= 2:
            if attention:
                lower = self.load(
                    "Norm, gate, down", 180224, *self.retire, floor=self.begin - self.lead
                )
            elif self.ffn_lead:
                lower = self.ffn_load()
            else:
                lower = self.load("Norm, gate, down", 180224)
            # The next down bank can fill early. Never reuse the up bank
            # before the preceding mixer releases its last reader.
            prior = ()
            if self.up_free is not None and self.events[lower].end < self.events[self.up_free].end:
                prior = (self.up_free,)
            upper = self.load("Up weights", 147456, lower, *prior)
            if attention:
                router = self.load("Router weights", 135168, upper)
            if self.site == 2:
                self.migration = (self.transfer("Migrate state", 16392),)

        summed = self.scatter(self.compute(attention))
        if self.site < 2:
            stripes = self.row("Multicast stripes", 512, summed)
            publication = self.transfer("Publish sum", 4096, stripes)
            received = self.gpu_mix(publication)
            if attention:
                label = "router_project" if "router_project" in self.fpga.ns else "Project logits"
                self.route(self.arithmetic("logits", label, 108, router, summed, received))
            return

        mixed, waves = self.mix(summed, lower, upper)
        if attention:
            if "router_project" in self.fpga.ns:
                logits = self.arithmetic("logits", "router_project", None, router, *waves)
            else:
                local = self.arithmetic("router", "Logits local", 15, router, mixed)
                early = self.arithmetic("router", "Logits early", 23, waves[0], local)
                logits = self.arithmetic("logits", "Logits finish", 78, *waves, early)
            self.transfer("Early mixed", 4096, *waves)
            self.route(logits)
        else:
            self.transfer("Mixed prefix", 2048, *waves[:2], key="prefix")
            self.transfer("Mixed suffix", 2048, *waves[2:], key="suffix")

    def run(self):
        self.begin = 0
        for site in range(-1, 81):
            self.site = site
            self.boundary = (len(self.events) - 1,) if self.events else ()
            self.last_io = self.last_gpu = ()
            if site == -1:
                self.initial()
            elif site == 80:
                self.final()
            else:
                self.layer()
            end = self.events[-1].end
            self.sites.append(Site(site, self.begin, end))
            self.begin = end
        for source in (self.gpu, self.receipts, self.fpga):
            source.check()
        if self.gpu_floors is not None and self.gpu_index != len(self.gpu_floors):
            raise ValueError("unused GPU release floors")
        return Replay(tuple(self.events), tuple(self.packets), tuple(self.sites))


def replay(
    *,
    release_ns=NATIVE.ordered * TICK,
    local_ns=NATIVE.local * TICK,
    issue_gap=1,
    stream=False,
    lead_ns=3008,
    ffn_lead_ns=0,
    down_first=False,
    prepost_ns=0,
    ordering_ns=0,
    mixer=None,
    gpu_floors_ns=None,
    ddr_gbps=12,
    gpu_ns=None,
    receipt_ns=None,
    fpga_ns=None,
    flight_ns=1030,
    io_setup_ns=256,
    bridge_gbps=6,
):
    """Retime a fixed CC1 placement with 16 ns ticks and four 25 Gb/s planes.

    With prepost_ns, reserve the launch before the site boundary and
    charge a 4-byte epoch plus ordering_ns after it. Supply complete
    group prices from the first valid poll through the final tag.
    ffn_lead_ns lets the next static FFN load overlap the previous site.
    down_first reorders one lower burst at 12 GB/s, assuming independent
    down and router storage. The mixer mapping accepts lanes, rows and
    split (publish the leading 128 channels separately at each site).
    gpu_floors_ns optionally sets one earliest GPU start per group in
    event order. It requires bulk publication and ordinary releases.
    These options are modeling assumptions.

    Set release_ns=1936, stream=True for the simulated early-publication
    scenario. release_ns applies to the 80 attention and FFN starts only.
    local_ns applies to consecutive GPU launches. issue_gap is the number
    of non-payload 6 ns cycles the shared port reserves per packet.
    gpu_ns maps kernel names to work excluding release. receipt_ns replaces
    a kernel or group including all launches, and fpga_ns replaces one
    arithmetic or DDR label or the whole router_project after gather.
    The groups ffn_pair, gdn and sparse include their corresponding
    fragments. gdn_project and sparse_project include the output projection
    too. The remaining receipt groups are expand_ple, inject_dense_post
    and vocab_pick (four vocabulary slices plus local selection). Individual
    GPU aliases are lookup, normalize, initial, up (three occurrences), keep
    and commit. The lookup receipt also replaces the first dispatch.
    Receipt events have body == start because their internal launch
    fraction is unknown. Prices are positive ns scalars or lists in
    occurrence order. A receipt for a local entry must include its local transition.
    Pricing an implementation in _ALTERNATIVES selects it in place of the
    corresponding default. Pricing joint replaces both GDN kernels with one
    launch. Project substitutions require bulk publication (stream=False).
    DDR and PCIe rates are decimal GB/s.
    """
    if type(stream) is not bool:
        raise ValueError("stream must be boolean")
    groups = set(_FRAGMENTS) | {
        "gdn_project",
        "sparse_project",
        "expand_ple",
        "inject_dense_post",
        "vocab_pick",
    }
    if groups.intersection(gpu_ns or {}):
        raise ValueError("group prices require receipt_ns with all launches included")
    if type(issue_gap) is not int or issue_gap < 1:
        raise ValueError("reserve at least one non-payload issue cycle")
    for ns in (
        release_ns,
        local_ns,
        lead_ns,
        flight_ns,
        io_setup_ns,
        ffn_lead_ns,
        prepost_ns,
        ordering_ns,
    ):
        if type(ns) is not int or ns < 0:
            raise ValueError("latencies must be nonnegative integer nanoseconds")
    if type(down_first) is not bool:
        raise ValueError("down_first must be boolean")
    if down_first and (not ffn_lead_ns or ddr_gbps != 12 or "Norm, gate, down" in (fpga_ns or {})):
        raise ValueError("down_first requires an FFN lead and the 12 GB/s lower transfer model")
    if ffn_lead_ns and "router_project" not in (fpga_ns or {}):
        raise ValueError("FFN staging requires the full-input router_project")
    if ordering_ns and not prepost_ns:
        raise ValueError("ordering requires a preposted launch")
    if prepost_ns and (
        prepost_ns < 66
        or not {"gdn_project", "sparse_project", "ffn_pair"}.issubset(receipt_ns or {})
    ):
        raise ValueError("preposting requires 66 ns for issue and complete group prices")
    floors = None
    if gpu_floors_ns is not None:
        if stream or prepost_ns:
            raise ValueError("GPU floors require ordinary bulk releases")
        if any(type(n) is not int or n < 0 for n in gpu_floors_ns):
            raise ValueError("invalid GPU release floor")
        floors = [ceil(n / TICK) for n in gpu_floors_ns]
    ddr = capacity(delivered_gbps=_positive(ddr_gbps, "DDR"))
    bridge = Fraction(str(_positive(bridge_gbps, "PCIe"))) * TICK
    return _Plan(
        ceil(release_ns / TICK),
        ceil(local_ns / TICK),
        stream,
        lead_ns // TICK,
        ddr,
        flight_ns,
        ceil(io_setup_ns / TICK),
        bridge,
        issue_gap,
        _Prices(gpu_ns),
        _Prices(receipt_ns),
        _Prices(fpga_ns),
        ffn_lead_ns // TICK,
        down_first,
        ceil(prepost_ns / TICK),
        ceil(ordering_ns / TICK),
        Mixer(**({} if mixer is None else mixer)),
        floors,
    ).run()
