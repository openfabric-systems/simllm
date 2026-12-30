"""CC1 operator and dispatch prices. One timing tick is 16 ns."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from simllm.compute import KernelSpec, ProfileTableProvider
from simllm.compute.v100_timing import CLOCKS, V100TimingProvider
from simllm.compute.volta import V100_STREAM_HMMA_FP16

from .wire import Window

TICK_PS = 16_000
EXAMPLES = Path(__file__).resolve().parent.parent


def ticks(ps: int) -> int:
    if type(ps) is not int or ps < 0:
        raise ValueError("expected nonnegative integer picoseconds")
    return (ps + TICK_PS - 1) // TICK_PS


@dataclass(frozen=True)
class Dispatch:
    """First release, post-network release, consecutive GPU entry, all in ticks."""

    first: int
    ordered: int
    local: int

    def __post_init__(self):
        if any(type(x) is not int or x < 0 for x in (self.first, self.ordered, self.local)):
            raise ValueError("invalid dispatch cost")


ZERO = Dispatch(0, 0, 0)
ORIGINAL = Dispatch(250, 0, 0)


@dataclass(frozen=True)
class Choice:
    """Increment above the first launch of a routing or selection site."""

    name: str
    work: int
    entries: int
    gather: Window | None = None

    def __post_init__(self):
        if self.work <= 0 or self.entries not in (1, 2) or (self.gather and self.entries != 2):
            raise ValueError("invalid implementation")

    def service(self, prices: Dispatch, extra_ps: int) -> int:
        if self.gather is not None:
            return self.work + self.gather.ticks(extra_ps) + prices.ordered
        return self.work + (self.entries - 1) * prices.local


def degrees(ranks: int, family: str) -> tuple[int, ...]:
    """Divisible row partitions within calibrated shape and ownership limits."""
    if ranks not in (32, 128, 512):
        raise ValueError("unsupported rank count")
    rows = {"router": 256, "sparse": 4096}[family]
    limit = 8 if family == "router" else min(ranks // 16, 16)
    return tuple(p for p in (2, 4, 8, 16, 32) if p <= limit and rows % p == 0)


def gather(family: str, owners: int, *, original: bool = False) -> Window:
    if family == "router":
        # Original partitions send rounded FP16 logits. The calibrated
        # projection writes FP32. Each owner keeps its own shared gate.
        return Window("logits", "row", owners, (512 if original else 1024) // owners)
    return Window("scores", "seq", owners, 16_384 // owners)


def reference() -> dict[str, tuple[Choice, ...]]:
    """Original zero-launch PTX anchors. Both reduced local optima are known."""
    return {
        "router": (
            Choice("fused", 405, 1),
            Choice("split", 431, 2),
            Choice("old", 454, 1),
            Choice("rows8", 334, 2, gather("router", 8, original=True)),
            Choice("rows16", 319, 2, gather("router", 16, original=True)),
            Choice("rows32", 344, 2, gather("router", 32, original=True)),
        ),
        "sparse": (
            Choice("fused", 693, 1),
            Choice("split", 659, 2),
            Choice("split_79blocks", 716, 2),
        ),
    }


class Calibration:
    def __init__(self, fixture: str = "dense", percentile: int = 50):
        if fixture not in ("dense", "striped") or percentile not in (50, 95):
            raise ValueError("unsupported fixture or percentile")
        self.provider = V100TimingProvider.load(EXAMPLES / "v100_timing_v1/profile.json")
        measured = ProfileTableProvider.load(EXAMPLES / "v100_cc1_v1/profile.json")

        def window(op: str) -> int:
            name = f"cc1_{fixture}_{op}_p{percentile}"
            spec = KernelSpec(name, 0, 0, CLOCKS)
            return measured.estimate(spec, V100_STREAM_HMMA_FP16).duration_ps

        self.empty = window("empty")
        self.windows = {
            f"{part}_{op}": window(f"{part}_{op}")
            for part in ("router", "sparse")
            for op in ("fused", "split")
        }

        def launch(name: str) -> int:
            return self.provider.launch("native_" + name).duration_ps

        self.gate_ps = sum(
            launch("idle_1_" + k) for k in ("release_push", "push_sent", "sent_entry_est")
        )
        self.gap_ps = launch("chain_128_gap_mean")
        self.bracket_ps = launch("idle_1_bracket")
        self.paired_ps = launch("long_462_gpu_delta")
        # Replace the direct 1 KiB model only in the diagnostic. Charge
        # the difference once per window, retaining permutation spacing.
        self.direct_delta_ps = self.provider.transfer(1).duration_ps - (
            Window("direct", "row", 2, 1024).ticks() * TICK_PS
        )

    def policies(self) -> dict[str, Dispatch]:
        gate = ticks(self.gate_ps)
        gap = ticks(self.gap_ps)
        alignment = self.bracket_ps // 2 + 1_024_000
        low = ticks(max(0, self.gate_ps - alignment))
        high = ticks(self.gate_ps + alignment)
        return {
            "native": Dispatch(gate, gate, gap),
            "gated": Dispatch(gate, gate, gate),
            "marker_delta": Dispatch(gate, gate, ticks((self.paired_ps + 9) // 10)),
            "alignment_low": Dispatch(low, low, gap),
            "alignment_high": Dispatch(high, high, gap),
        }

    def menu(self, ranks: int) -> dict[str, tuple[Choice, ...]]:
        """Remove queue overhead once, then reprice for the selected policy.

        A split measurement already includes its second entry. Attribute
        one local marker gap to that edge. A sharded version replaces it
        with a gather and an ordered release. Use within-sweep differences
        to keep the paired windows' input reuse regime as the level.
        """

        def projection(p: int) -> int:
            return self.provider.projection(256 // p + 1, 2048).duration_ps

        def score(p: int) -> int:
            return self.provider.score(4096 // p).duration_ps

        menu = {}
        for part, component in (("router", projection), ("sparse", score)):
            fused = self.windows[part + "_fused"] - self.empty
            split = self.windows[part + "_split"] - self.empty - self.gap_ps
            options = [Choice("fused", ticks(fused), 1), Choice("split", ticks(split), 2)]
            for owners in degrees(ranks, part):
                work = split + component(owners) - component(1)
                options.append(Choice(f"rows{owners}", ticks(work), 2, gather(part, owners)))
            menu[part] = tuple(options)
        return menu
