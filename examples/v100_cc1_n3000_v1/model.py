"""CC1 with eight ranks. Price local graphs, transfers and residual ownership in 16 ns ticks."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from examples.v100_cc1_tpot_v1.prices import Calibration, Dispatch

from .fabric import DDR_AB_ESTIMATE, Resources, capacity, wire_ticks

ROOT = Path(__file__).parent
OBS = json.loads((ROOT / "measurements.json").read_text())
NATIVE = Calibration().policies()["native"]
TICK = 16
# Charge a single incoming release plus one internal transition in this slot.
# The measured service includes both, as well as the final card receipt.
SLOT_NS = math.ceil(OBS["slots"]["low_dec"]["sum40_max8_ns"]["median"] / 40)
LAYER_MEDIANS = json.loads((ROOT / "layer_medians_ns.json").read_text())
LAYER_NS = tuple(math.ceil(p) for p in LAYER_MEDIANS["slots_low_dec"])
GPU = json.loads((ROOT / "gpu.json").read_text())
GPU["router"] = next(q.work * TICK for q in Calibration().menu(32)["router"] if q.name == "fused")


@dataclass(frozen=True)
class Config:
    lanes: int = 512
    mhz: float = 200
    mixer: bool = True
    router: bool = True
    decoders: int = 128
    delivered: float = 24.0
    bridge: float = 6
    io_setup_ns: int = 256
    flight_ns: int = 1030
    scalar: bool = True
    issue_gap: int = 1
    packed: bool = False
    conversion_stages: int = 9
    ffn_ns: int | tuple[int, ...] | None = SLOT_NS
    dispatch: Dispatch = NATIVE
    latency: int = 6
    extra: Resources = field(default_factory=Resources)

    def __post_init__(self):
        if not math.isfinite(self.bridge) or self.bridge <= 0:
            raise ValueError("invalid PCIe service rate")
        for v in (self.io_setup_ns, self.flight_ns, self.conversion_stages):
            if type(v) is not int or v < 0:
                raise ValueError("invalid transport latency")
        if self.lanes not in (256, 512, 1024) or type(self.latency) is not int or self.latency < 1:
            raise ValueError("invalid engine shape")
        if self.ffn_ns is not None:
            prices = self.ffn_ns if isinstance(self.ffn_ns, tuple) else (self.ffn_ns,) * 40
            if len(prices) != 40 or any(
                type(p) is not int or p <= TICK * (NATIVE.ordered + NATIVE.local) for p in prices
            ):
                raise ValueError("supply one or forty FFN prices including both native launches")
        if type(self.issue_gap) is not int or self.issue_gap < 1:
            raise ValueError("reserve at least one non-payload cycle per cell")
        if self.packed and not self.mixer:
            raise ValueError("packed weights require the mixer")
        _ = self.budget

    @cached_property
    def budget(self):
        return capacity(
            self.lanes,
            mixer=self.mixer,
            router=self.router,
            decoders=self.decoders,
            emif=DDR_AB_ESTIMATE if self.mixer or self.router else Resources(),
            other=self.extra,
            freq_mhz=self.mhz,
            fmt="packed" if self.packed else "q20",
            delivered_gbps=self.delivered,
        )

    def cycles(self, n):
        return math.ceil(n * 1000 / (TICK * self.mhz))

    def network(self, size):
        return wire_ticks(
            size,
            serialized=self.scalar,
            padding=self.scalar,
            propagation_ns=self.flight_ns,
            issue_gap=self.issue_gap,
        )

    def transfer(self, size):
        return math.ceil(self.io_setup_ns / TICK) + math.ceil(size / (self.bridge * TICK))

    def load(self, mix, route):
        size = 327680 * mix + 135168 * route
        if not size:
            return 0, 0
        cap = self.budget
        rate = cap.effective_gbps if mix else cap.delivered_gbps
        return size, self.cycles(16) + math.ceil(size / (rate * TICK))


@dataclass(frozen=True)
class Event:
    name: str
    ticks: int
    kind: str
    release: int = 0
    payload: int = 0
    parallel: int = 0
    entries: int = 0

    @property
    def elapsed(self):
        return max(self.ticks + self.release, self.parallel)


# Paired heads and 64 channels per expert per rank. Each tuple is one
# serial fragment. The same output contract permits replacement or fusion.
GDN = ("gdn_input", "gdn_input", "double_gdn", "project")
SPARSE = ("qkv", "rotary", "index", "score", "merge", "gate", "project")
FFN = ("ea64", "plus288c8")


def tree(rows, width, chain, lanes, latency):
    groups = width // chain
    cycles = chain * max(latency, math.ceil(rows * groups / lanes))
    while groups > 1:
        groups //= 2
        cycles += math.ceil(rows * groups / lanes) + latency - 1
    return cycles


class Builder:
    def __init__(self, c, origin, gpu):
        self.c = c
        self.gpu = gpu
        self.events = []
        self.origin = origin

    def add(self, e):
        self.events.append(e)
        self.origin = "local" if e.entries else "ordered"

    def kernels(self, keys):
        for k in keys:
            ns = self.gpu[k]
            if type(ns) is not int or ns <= 0:
                raise ValueError(f"bad kernel time for {k}")
            self.add(
                Event(
                    k, math.ceil(ns / TICK), "gpu", getattr(self.c.dispatch, self.origin), entries=1
                )
            )

    def pair(self, layer_index):
        if self.c.ffn_ns is None:
            self.kernels(FFN)
            return
        # Decompose once at reference prices, then apply this scenario's
        # release policy. No per-kernel measurement is inferred from the pair.
        price = self.c.ffn_ns
        if isinstance(price, tuple):
            price = price[layer_index]
        body = math.ceil(price / TICK) - NATIVE.ordered - NATIVE.local
        cost = getattr(self.c.dispatch, self.origin) + self.c.dispatch.local
        self.add(Event("ffn_pair", body, "gpu", cost, entries=2))

    def io(self, label, size):
        self.add(Event(label, self.c.transfer(size), "io", payload=size))

    def net(self, label, size, parallel=0):
        self.add(Event(label, self.c.network(size), "wire", payload=size, parallel=parallel))

    def gather(self, label, size, normalize=False):
        self.io("upload", size)
        overlap = (
            math.ceil(self.gpu["normalize"] / TICK) + self.c.dispatch.local if normalize else 0
        )
        self.net(label, size, overlap)
        self.io("publish", 8 * size)

    def fpga(self, label, cycles):
        self.add(Event(label, self.c.cycles(cycles), "fpga"))

    def gpu_mix(self, site):
        if site == 1:
            self.kernels(("inject", "convolution"))
        key = {-1: "initial_down", 1: "post_down", 79: "last_down"}.get(site, "down")
        self.kernels((key,))
        self.gather("low", 68 if key == "down" else 64)
        self.kernels(("up",))
        self.gather("mixed", 512)

    def fpga_mix(self, last):
        lanes, lat = self.c.lanes, self.c.latency
        norm = 128 + 13 * lat + 24 + 2 * math.ceil(8192 / lanes)
        self.fpga("rms", norm)
        low = tree(128, 2048, 4, lanes, lat)
        if not last:
            low += tree(4, 2048, 4, 256, lat)
        pipeline = self.c.conversion_stages if self.c.packed else 0
        self.fpga("down_gate", low + 2 * lat + 41 + pipeline)
        self.net("low", 64 if last else 66)
        self.fpga("up_mix", tree(1024, 256, 8, lanes, lat) + 128 + 36 + 3 * lat + pipeline)
        self.net("mixed", 512)

    def fpga_route(self):
        self.fpga("logits", tree(33, 2048, 8, 256, self.c.latency) + 2)
        self.net("routed_logits", 128)
        self.fpga("select", 120)

    def partials(self, attention):
        size = 8192 if attention else 4096
        self.io("partials", size)
        scatter = self.c.network(size // 8) + self.c.network(512) <= self.c.network(size)
        self.net("scatter" if scatter else "direct", size // 8 if scatter else size)
        self.add(Event("sum", 4, "fpga"))
        if scatter:
            self.net("multicast", 512)


@dataclass(frozen=True)
class Section:
    site: int
    events: tuple[Event, ...]
    mixer: bool = False
    router: bool = False
    weights: int = 0
    load_ticks: int = 0

    @property
    def elapsed(self):
        return sum(e.elapsed for e in self.events)


def segment(c, site, owner, local, mix, route, gpu, fragments):
    """A return starts with GPU work. A single weight bank frees at the prior return."""
    b = Builder(c, "local" if local else "ordered", gpu)
    attention = site % 2 == 0
    if attention:
        b.kernels(fragments["sparse" if site % 8 == 6 else "gdn"])
    elif "ffn" in fragments:
        b.kernels(fragments["ffn"])
    else:
        b.pair(site // 2)
    b.partials(attention)
    if owner != mix:
        b.io("migrate", 16392)
    size, load = c.load(mix, route)

    def ready():
        gap = load - sum(e.elapsed for e in b.events)
        if gap > 0:
            b.add(Event("refill_wait", gap, "wait"))

    if mix:
        ready()
        b.fpga_mix(site == 79)
    else:
        b.io("publish_sum", 4096)
        b.gpu_mix(site)
    if route:
        if not mix:
            ready()
        b.fpga_route()
    if mix or route:
        b.io("publish_result", 4096 * mix + 64 * route)
    if attention and not route:
        b.kernels(("router",))
    return Section(site, tuple(b.events), mix, route, size, load)


def solve(c: Config, *, overrides=None, fragments=None):
    """Shortest path over residual owner and whether the next release is local."""
    overrides = overrides or {}
    if not all(type(ns) is int and ns > 0 for ns in overrides.values()):
        raise ValueError("kernel prices must be positive integer nanoseconds")
    if c.ffn_ns is not None and set(FFN).intersection(overrides) and "ffn" not in (fragments or {}):
        raise ValueError("replace the ffn fragment explicitly to override measured pair pricing")
    gpu = GPU | overrides
    parts = {"gdn": GDN, "sparse": SPARSE} | (fragments or {})
    if set(parts) - {"gdn", "sparse", "ffn"} or any(
        not isinstance(v, (list, tuple)) or not v for v in parts.values()
    ):
        raise ValueError("expected nonempty gdn, sparse or ffn kernel sequences")
    for keys in parts.values():
        for key in keys:
            if key not in gpu:
                raise ValueError(f"missing kernel price for {key}")
    b = Builder(c, "first", gpu)
    b.kernels(("lookup",))
    b.gather("embeddings", 1024)
    b.kernels(("expand", "ple"))
    b.gather("ple_gather", 2560, True)
    b.gpu_mix(-1)
    start = Section(-1, tuple(b.events))
    best = {(False, False): (start.elapsed, [start])}
    for i in range(80):
        updated = {}
        for (owner, local), (time, path) in best.items():
            for mix in (False, True) if c.mixer and i >= 2 else (False,):
                for route in (False, True) if c.router and i % 2 == 0 else (False,):
                    s = segment(c, i, owner, local, mix, route, gpu, parts)
                    key = mix, i % 2 == 0 and not route
                    if key not in updated or time + s.elapsed < updated[key][0]:
                        updated[key] = (time + s.elapsed, path + [s])
        best = updated
    _, path = min(best.values(), key=lambda v: v[0])
    b = Builder(c, "ordered", gpu)
    b.kernels(("vocab",) * 4 + ("pick",))
    b.gather("candidates", 256)
    b.kernels(("commit",))
    return path + [Section(80, tuple(b.events))]
