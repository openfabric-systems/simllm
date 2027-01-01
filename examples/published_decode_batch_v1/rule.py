"""The rule from measured parts to a decode pass of the published runs, on 72 H100 GPUs.

    python rule.py --rows          # the rows of the public tables that it will read
    python rule.py --checks        # what it says where the answer was public before
    python rule.py rows.json       # the predictions

It was frozen before any time in those tables had been read. Everything that could still be
chosen afterwards is fixed here: which rows, how to get from them to nine nodes and to the
load of the busiest GPU, which parts of a layer run at the same time, and what is left out.
The reasons are in expectations.md, and the numbers below stand in expectations.json too.

All times are microseconds. The program uses the standard library alone.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

Rows = Callable[[str], float]

GPUS, GPUS_IN_A_NODE, LAYERS, DENSE_LAYERS = 72, 8, 61, 3
LENGTH = 2048  # tokens of context in the rows, 2,000 to 2,100 in the run
MTP_REQUESTS, MTP_TOKENS = 128, 1.7  # 70 percent of the second tokens are accepted

# loads.py: the busiest GPU over the mean, the same in DeepEP's own test, and the blocks of
# 128 tokens that the experts of the busiest GPU have to compute.
BUSIEST = {16: 1.2096, 32: 1.1518, 64: 1.1111, 128: 1.0821, 256: 1.0633}
BUSIEST_IN_TEST = {16: 1.2043, 32: 1.1445, 64: 1.1021, 128: 1.0722, 256: 1.0511}
BLOCKS = {16: 4.0, 32: 4.36, 64: 6.33, 128: 10.69, 256: 19.02}
# (blocks, load, tokens of 64 GPUs) of the expert rows between which the rule draws lines.
EXPERT_POINTS = ((4.0, "uniform", 4096), (8.0, "uniform", 8192), (20.23, "power_law_0.6", 8192))

# DeepSeek's published decode trace, 128 tokens in a micro-batch, medians of 114 of them.
# Each number runs from the start of a stage to the start of the next, gaps included.
COMBINE_KERNELS = 39.0  # both kernels of a combine that does not have to wait
CORE_LIKE_DEEPSEEK = {128: 327.0, 256: 583.0}  # from the attention kernel to the output product
ROUTER = 24.0  # the norm after the attention, the gate and the choice of eight experts
NORM = 5.0  # one norm
REST = 5.0  # the last sum of a layer, and the gaps between the stages
# Of an attention without any context, the part before the attention kernel.
BEFORE_THE_KERNEL = 63.0 / 148.0
# The article: the two kernels of a dispatch take 0.06 ms a layer, for two micro-batches.
DISPATCH_KERNELS = 30.0

STEPS = (16, 24, 32, 48, 64, 96, 128, 160, 256)  # tokens of the exchange rows
# DeepEP's own numbers, without NVLink, 128 tokens: 64 and 128 GPUs, read at 72.
README = {"dispatch": 186 + (192 - 186) * 2 / 9, "combine": 353 + (369 - 353) * 2 / 9}


@dataclass(frozen=True)
class Setting:
    """What the rule assumes. The defaults are the prediction, the others are published with it."""

    leaving: float = 71 / 72  # share of the messages that go through the network card
    load: str = "published"  # or "balanced"
    exchange: str = "256"  # experts of the exchange rows, or "readme"
    attention_release: str = "0.5.9"
    experts_release: str = "0.5.6.post2"


PREDICTION = Setting()
OTHERS = {
    "every GPU equally busy": replace(PREDICTION, load="balanced"),
    "NVLink inside the node, as DeepEP has it since 2025-05-23": replace(PREDICTION, leaving=64 / 72),
    "exchange from DeepEP's README": replace(PREDICTION, exchange="readme"),
    "exchange rows with the label 288 experts": replace(PREDICTION, exchange="288"),
    "attention and experts of SGLang 0.5.10": replace(
        PREDICTION, attention_release="0.5.10", experts_release="0.5.10"
    ),
}


def line(x: float, x0: float, y0: float, x1: float, y1: float) -> float:
    return y0 + (x - x0) * (y1 - y0) / (x1 - x0)


def bracket(steps, x: float) -> tuple[int, int]:
    """The two neighbouring steps, and beyond the last one the last two."""

    for low, high in pairwise(steps):
        if x < high:
            return low, high
    return steps[-2], steps[-1]


def leaving_the_node(nodes: int) -> float:
    return (nodes - 1) / nodes


def to_other_share(four: float, eight: float, leaving: float) -> float:
    """A straight line in the share of the messages that go through the network card."""

    return line(leaving, leaving_the_node(4), four, leaving_the_node(8), eight)


def exchange(rows: Rows, what: str, tokens: float, setting: Setting) -> float:
    if setting.exchange == "readme":
        return README[what] * tokens / 128
    low, high = bracket(STEPS, tokens)
    on = {
        nodes: line(
            tokens,
            low,
            rows(f"{what}/{nodes} nodes/{setting.exchange} experts/{low} tokens"),
            high,
            rows(f"{what}/{nodes} nodes/{setting.exchange} experts/{high} tokens"),
        )
        for nodes in (4, 8)
    }
    return to_other_share(on[4], on[8], setting.leaving)


def experts(rows: Rows, blocks: float, setting: Setting) -> float:
    points = [
        (at, rows(f"experts/{setting.experts_release}/{load}/{tokens} tokens"))
        for at, load, tokens in EXPERT_POINTS
    ]
    if blocks <= points[0][0]:
        return points[0][1]
    (x0, y0), (x1, y1) = (points[:2] if blocks < points[1][0] else points[1:])
    return line(blocks, x0, y0, x1, y1)


def matrix(rows: Rows, kind: str, tokens: int, n: int, k: int) -> float:
    return rows(f"matrix/{kind}/{tokens} tokens/{n} from {k}")


@dataclass(frozen=True)
class Parts:
    """One layer with experts, for the tokens that run through it together."""

    prepare: float  # norm and products before the attention kernel
    core: float  # attention kernel to output product
    dispatch: float  # from its first kernel to its last message
    shared: float  # the shared experts
    experts: float  # the routed experts
    combine: float
    router: float = ROUTER
    rest: float = REST

    def one_after_the_other(self) -> float:
        return (
            self.prepare + self.core + self.router + self.dispatch
            + self.shared + self.experts + self.combine + self.rest
        )

    def _while_it_flies(self) -> tuple[float, float]:
        """Dispatch and combine of one batch, with the work of the other one below them."""

        return (
            max(self.dispatch, DISPATCH_KERNELS + self.shared + self.prepare),
            max(self.combine, COMBINE_KERNELS + self.core + self.router),
        )

    def two_batches(self) -> float:
        """One layer in steady state. Each of the two batches has these parts."""

        return 2 * (sum(self._while_it_flies()) + self.experts + self.rest)

    def two_batches_over(self, layers: int) -> float:
        """All layers. The first batch runs its first attention alone, and the second one
        has nothing of the other below its last dispatch and its last combine."""

        dispatch, combine = self._while_it_flies()
        alone = self.prepare + self.core + self.router
        saved = dispatch - max(self.dispatch, DISPATCH_KERNELS + self.shared)
        saved += combine - max(self.combine, COMBINE_KERNELS)
        return layers * self.two_batches() + alone - saved


def attention(rows: Rows, tokens: int, setting: Setting, slow: bool) -> tuple[float, float]:
    """Before and from the attention kernel. The rows lack the first product of the module."""

    def row(length: int) -> float:
        return rows(f"attention/{setting.attention_release}/{tokens} requests/{length} context")

    first = matrix(rows, "fp8_block", tokens, 2048, 7168) * 2112 / 2048
    if tokens <= 128:
        whole = row(LENGTH)
    else:  # no row with this context: the line through the two longest ones
        whole = line(LENGTH, 512, row(512), 1024, row(1024))
    before = BEFORE_THE_KERNEL * (first + row(1))
    core = CORE_LIKE_DEEPSEEK[tokens] if slow else first + whole - before
    return NORM + before, core


def parts(rows: Rows, tokens: int, setting: Setting, slow: bool = False) -> Parts:
    balanced = setting.load == "balanced"
    busiest = 1.0 if balanced else BUSIEST[tokens]
    blocks = 4.0 * -(-tokens * 2 // 128) if balanced else BLOCKS[tokens]
    prepare, core = attention(rows, tokens, setting, slow)
    return Parts(
        prepare=prepare,
        core=core,
        dispatch=exchange(rows, "dispatch", tokens * busiest, setting),
        # The test waits for its own busiest GPU as well, so its rows have that already.
        combine=exchange(rows, "combine", tokens * busiest / BUSIEST_IN_TEST[tokens], setting),
        shared=rows(f"shared experts/{tokens} tokens"),
        experts=experts(rows, blocks, setting),
    )


def dense_layer(rows: Rows, tokens: int, setting: Setting, slow: bool) -> float:
    prepare, core = attention(rows, tokens, setting, slow)
    gate_and_up = matrix(rows, "fp8_block", tokens, 16384, 7168) * 36864 / 16384
    down = matrix(rows, "fp8_block", tokens, 7168, 16384) * 18432 / 16384
    return prepare + core + NORM + gate_and_up + down


def decode_pass(
    rows: Rows, tokens: int, overlap: bool, setting: Setting = PREDICTION, slow: bool = False
) -> float:
    """One pass over all 61 layers with ``tokens`` tokens on each GPU."""

    layers = LAYERS - DENSE_LAYERS
    if overlap:
        sparse = parts(rows, tokens // 2, setting, slow).two_batches_over(layers)
    else:
        sparse = layers * parts(rows, tokens, setting, slow).one_after_the_other()
    vocabulary = matrix(rows, "bfloat16", tokens, 65536, 7168) * 129280 / 65536
    return DENSE_LAYERS * dense_layer(rows, tokens, setting, slow) + sparse + vocabulary


def per_node(tokens: float, microseconds: float) -> float:
    return GPUS_IN_A_NODE * tokens / microseconds * 1e6


def anchors(rows: Rows, setting: Setting = PREDICTION) -> dict:
    """The two published runs and the same without overlap, in tokens per second and node."""

    out = {}
    for name, made, slow in (
        ("standard", 256.0, False),
        ("simulated MTP", MTP_REQUESTS * MTP_TOKENS, True),
    ):
        for overlap in (True, False):
            took = decode_pass(rows, 256, overlap, setting, slow)
            out[f"{name}, {'two batches' if overlap else 'one batch'}"] = {
                "pass_ms": took / 1e3,
                "tokens_per_second_and_node": per_node(made, took),
            }
    return out


def gain(rows: Rows, tokens: int, setting: Setting = PREDICTION, slow: bool = False) -> float:
    """Percent more tokens per second with two overlapping batches than with one."""

    one, two = (decode_pass(rows, tokens, overlap, setting, slow) for overlap in (False, True))
    return 100 * (one / two - 1)


def predictions(rows: Rows) -> dict:
    thirty_two = {
        form: per_node(32, decode_pass(rows, 32, overlap))
        for form, overlap in (("two batches", True), ("one batch", False))
    }
    # The flagship has one batch of 32 and no exchange.
    quiet = parts(rows, 32, PREDICTION)
    flights = (LAYERS - DENSE_LAYERS) * (quiet.dispatch + quiet.combine)
    thirty_two["one batch without any exchange"] = per_node(
        32, decode_pass(rows, 32, False) - flights
    )
    mtp = anchors(rows)["simulated MTP, two batches"]
    return {
        "anchors": anchors(rows),
        "gain_percent": {
            **{f"{tokens} tokens": gain(rows, tokens) for tokens in (32, 64, 128, 256)},
            "simulated MTP": gain(rows, 256, slow=True),
        },
        "parts_us": {
            f"{tokens} tokens": vars(parts(rows, tokens, PREDICTION)) for tokens in (16, 32, 64, 128, 256)
        },
        "other_readings": {
            "256 requests on a node": thirty_two,
            "one token for a request with MTP": per_node(MTP_REQUESTS, mtp["pass_ms"] * 1e3),
        },
        "other_assumptions": {name: anchors(rows, setting) for name, setting in OTHERS.items()},
    }


def rows_needed() -> list[str]:
    """Every key that the predictions ask for."""

    asked: set[str] = set()

    def note(key: str) -> float:
        asked.add(key)
        return float(len(asked))

    predictions(note)
    return sorted(asked)


def checks() -> dict:
    """The form of the rule where the answer was public before the freeze."""

    # DeepSeek's trace: its kernels, and the exchange of DeepEP's README at 128 GPUs.
    deepseek = Parts(
        prepare=68.0, core=327.0, dispatch=192.0, shared=36.0, experts=128.0, combine=369.0
    )
    public = {}
    # DeepEP measured four and eight nodes with NVLink, and eight nodes without it. Without
    # it 63 of 64 messages go through the network card.
    for name, four, eight, without in (
        ("H800 dispatch", 155, 173, 186),
        ("H800 combine", 273, 314, 353),
        ("H20 dispatch", 157, 176, 203),
        ("H20 combine", 280, 318, 351),
    ):
        public[name] = {"rule": to_other_share(four, eight, 63 / 64), "measured": without}
    return {
        "a layer of DeepSeek's trace, for one of its two batches": {
            "rule": deepseek.two_batches() / 2,
            "measured": 711.0,
        },
        **public,
    }


def from_file(path: str) -> Rows:
    table = json.loads(Path(path).read_text(encoding="utf-8"))["rows_us"]
    return table.__getitem__


def main(argv: list[str]) -> None:
    if argv == ["--rows"]:
        answer: object = rows_needed()
    elif argv == ["--checks"]:
        answer = checks()
    else:
        answer = predictions(from_file(argv[0]))
    print(json.dumps(answer, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
