"""The decode of DeepSeek-V3 on H100 or H200 with the exchange between its GPUs.

:class:`DecodeWithExchange` prices a pass from operations that were measured one by one: what a
GPU computes, and the two exchanges of every layer with experts. In the planner it takes the
place of a :class:`~simllm.deploy.service_coverage.ServiceCoverage`. Its rule was frozen in
``examples/decode_exchange_overlap_v1`` before most of its rows were read. It is the same for
both GPUs, and ``examples/h200_decode_exchange_v1`` has what was expected of the rows of H200.

The dispatch takes every token to the GPUs of its eight experts, and the combine brings the
results back. In one batch a GPU waits for both. With two batches it computes for one of them
while the messages of the other fly. Then an exchange costs the longer of its own time and the
work below it. But every layer runs twice, and the weights of the experts are read twice. So
the second batch pays only where the exchange is long enough.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

from simllm.calibration.external_decode_rows import DecodeRows, H100DecodeRows, H200DecodeRows
from simllm.core._wire import _boolean, _integer
from simllm.deploy.estimator import EvidenceClass, TermEstimate, _sha256
from simllm.deploy.service_coverage import PassService, ServiceNotCovered

#: How unevenly the experts are used after their placement, as a relative spread of one expert.
#: The first gives the balancedness of the single steps of SGLang's published run. The second
#: gives the loads that follow from the statistics over that whole run.
SPREAD_OF_STEPS, SPREAD_OF_STATISTICS = 0.119, 0.031

_SPARSE_LAYERS, _DENSE_LAYERS = 58, 3
_EXPERTS_OF_A_TOKEN = 8
_BLOCK = 128  # tokens that the experts' kernel computes at once
#: Microseconds of DeepSeek's published decode trace and of SGLang's article
_NORM, _ROUTER, _LAST_SUM = 5.0, 24.0, 5.0
_DISPATCH_KERNELS, _COMBINE_KERNELS = 30.0, 39.0
_BEFORE_THE_KERNEL = 63 / 148  # of the attention without context
#: Number format, width of the result and of the input
_ATTENTION_IN = ("fp8_block", 2048, 7168)
_DENSE_IN, _DENSE_OUT = ("fp8_block", 16384, 7168), ("fp8_block", 7168, 16384)
_VOCABULARY = ("bfloat16", 65536, 7168)


@dataclass(frozen=True, slots=True)
class _Group:
    """GPUs that share the experts."""

    experts: int  #: on each GPU, with the copies
    largest: float  #: the mean of the largest of so many normal numbers
    rows: tuple[tuple[float, str, int], ...]  #: blocks of the busiest GPU, load and tokens


_FOUR = ((4.0, "uniform", 4096), (8.0, "uniform", 8192), (20.23, "power_law_0.6", 8192))
_GROUPS = {
    16: _Group(16, 1.76599, ((16.0, "uniform", 2048), (21.15, "power_law_0.6", 2048))),
    32: _Group(
        8,
        2.06967,
        ((8.0, "uniform", 4096), (11.61, "power_law_0.6", 2048), (18.47, "power_law_0.6", 4096)),
    ),
    64: _Group(4, 2.34373, _FOUR),
    72: _Group(4, 2.38785, _FOUR),  # 32 experts have a copy
}
_WIDEST_MEASURED = 64


def _line(points: Mapping[float, float], x: float) -> float:
    """A straight line between the two steps around. It goes on beyond the first and the last."""

    steps = tuple(points)
    above = min(max(bisect_right(steps, x), 1), len(steps) - 1)
    low, high = steps[above - 1], steps[above]
    return points[low] + (x - low) * (points[high] - points[low]) / (high - low)


def _busiest(width: int, tokens: float, spread: float) -> float:
    """The tokens of the busiest GPU over the mean, for so many tokens of a GPU.

    Chance decides which experts a token takes. On top of it some experts are used more than
    their placement assumed, and a GPU has the mean of its experts.
    """

    group = _GROUPS[width]
    copies = width * group.experts
    chance = (copies - _EXPERTS_OF_A_TOKEN) / (_EXPERTS_OF_A_TOKEN * (copies - 1)) / tokens
    return 1 + group.largest * math.sqrt(chance + spread**2 / group.experts)


def _overlapped(part: Mapping[str, float]) -> float:
    """All layers with experts, for two batches that compute below each other's messages."""

    other = {"dispatch": part["prepare"], "combine": part["core"] + part["router"]}
    own = {"dispatch": _DISPATCH_KERNELS + part["shared"], "combine": _COMBINE_KERNELS}
    shared = math.fsum(max(part[name], own[name] + other[name]) for name in other)
    # The first batch has run its first attention alone, and nothing is below the last messages.
    alone = math.fsum(max(part[name], own[name]) for name in other)
    return (
        math.fsum(other.values())
        + (2 * _SPARSE_LAYERS - 1) * shared
        + alone
        + 2 * _SPARSE_LAYERS * (part["experts"] + part["rest"])
    )


@dataclass(frozen=True)
class DecodeWithExchange(PassService):
    """A decode pass on 16, 32, 64 or 72 GPUs with the experts spread over them.

    ``rows`` has the single operations of an H100 or of an H200. ``two_batches`` splits the
    requests of a GPU into two halves that overlap. ``nvlink`` says whether messages inside a
    node of eight GPUs stay off the network. ``spread`` is how far the use of an expert is from
    what its placement assumed.

    The pass has no scheduler, no sampling and no multi-token prediction. It answers from 2
    tokens in a batch to the 256 requests with which the attention was measured. Two batches
    may have twice as many, if the products that run with all of them were measured that far,
    as on H200. The context may have twice the longest that was measured for so many requests.
    Everywhere else the pass raises :class:`ServiceNotCovered`.
    """

    rows: DecodeRows
    inventory_sha256: str
    two_batches: bool
    nvlink: bool = True
    spread: float = SPREAD_OF_STEPS

    phase: ClassVar[str] = "decode"
    parallelism: ClassVar[str] = "expert"

    def __post_init__(self) -> None:
        if not isinstance(self.rows, (H100DecodeRows, H200DecodeRows)):
            raise TypeError("decode.rows: expected H100DecodeRows or H200DecodeRows")
        _sha256(self.inventory_sha256, "decode.inventory_sha256")
        _boolean(self.two_batches, "decode.two_batches")
        _boolean(self.nvlink, "decode.nvlink")
        if not (isinstance(self.spread, (int, float)) and 0 <= self.spread < 1):
            raise ValueError("decode.spread: expected a number from 0 to less than 1")

    @property
    def device(self) -> str:
        """The GPU whose operations these are, as the pools of the planner name it."""

        return self.rows.device

    # The parts

    def _exchange(self, what: str, width: int, tokens: float) -> float:
        """Until the last message is there. What leaves the node goes through the network."""

        leaving = 1 - 8 / width if self.nvlink else 1 - 1 / width
        nodes = self.rows.exchange[what]
        return _line({1 - 1 / n: _line(row, tokens) for n, row in nodes.items()}, leaving)

    def _experts(self, width: int, tokens: float) -> float:
        group = _GROUPS[width]
        received = _EXPERTS_OF_A_TOKEN * tokens * _busiest(width, tokens, self.spread)
        # The last block of each expert is half full in the mean.
        blocks = max(float(group.experts), received / _BLOCK + group.experts / 2)
        table = self.rows.experts[min(width, _WIDEST_MEASURED)]
        points = {at: table[load, number] for at, load, number in group.rows}
        return _line(points, max(blocks, min(points)))

    def _product(self, product: tuple[str, int, int], tokens: float, wide: int) -> float:
        """A product with the width `wide`, scaled from the width of its rows."""

        return _line(self.rows.products[product], tokens) * wide / product[1]

    def _attention(self, tokens: float, length: float) -> tuple[float, float]:
        """Up to the attention kernel, with the norm before it, and from the kernel on."""

        empty, whole = (
            _line({n: _line(row, at) for n, row in self.rows.attention.items()}, tokens)
            for at in (1, length)
        )
        first = self._product(_ATTENTION_IN, tokens, 2112)
        before = _BEFORE_THE_KERNEL * (first + empty)
        return _NORM + before, first + whole - before

    def layer_us(self, width: int, tokens: float, length: float) -> dict[str, float]:
        """The parts of a layer with experts, for the tokens of a GPU that go through together."""

        received = tokens * _busiest(width, tokens, self.spread)
        # DeepEP's test waits for a busiest GPU too. Its tokens take their experts at random.
        tested = width if self.nvlink and width < _WIDEST_MEASURED else _WIDEST_MEASURED
        in_the_test = _busiest(tested, tokens, 0)
        prepare, core = self._attention(tokens, length)
        return {
            "prepare": prepare,
            "core": core,
            "router": _ROUTER,
            "dispatch": self._exchange("dispatch", width, received),
            "shared": _line(self.rows.shared_experts, tokens),
            "experts": self._experts(width, tokens),
            "combine": self._exchange("combine", width, received / in_the_test),
            "rest": _LAST_SUM,
        }

    def _dense_layer(self, requests: int, length: int) -> float:
        """A layer without experts. It always runs with all requests of the GPU."""

        return (
            math.fsum(self._attention(requests, length))
            + _NORM
            + self._product(_DENSE_IN, requests, 2 * 18432)
            + self._product(_DENSE_OUT, requests, 7168) * 18432 / 16384
        )

    # The pass

    def _check(self, width: int, batch: int, length: int) -> None:
        """Raise :class:`ServiceNotCovered` with the reason if the rule has no answer."""

        for name, value in (("width", width), ("batch", batch), ("length", length)):
            _integer(value, name, minimum=1)
        if width not in _GROUPS:
            raise ServiceNotCovered(f"width {width} is none of {', '.join(map(str, _GROUPS))}")
        least, batches = (4, 2) if self.two_batches else (2, 1)
        together = max(self.rows.attention)
        # All requests run together only in the products of the other layers and the vocabulary.
        most = min(batches * together, *map(max, self.rows.products.values()))
        if not least <= batch <= most:
            raise ServiceNotCovered(f"batch {batch} is outside {least} to {most}")
        if self.two_batches and batch % 2:
            raise ServiceNotCovered(f"batch {batch} does not split into two equal batches")
        measured = min((n for n in self.rows.attention if n >= batch), default=together)
        longest = 2 * max(self.rows.attention[measured])
        if length > longest:
            raise ServiceNotCovered(
                f"length {length} is beyond {longest}, twice the longest context that was "
                f"measured with {measured} requests"
            )

    def pass_us(self, width: int, batch: int, length: int) -> float:
        """The time between two tokens in microseconds, for ``batch`` requests on each GPU."""

        self._check(width, batch, length)
        if self.two_batches:
            sparse = _overlapped(self.layer_us(width, batch / 2, length))
        else:
            sparse = _SPARSE_LAYERS * math.fsum(self.layer_us(width, batch, length).values())
        vocabulary = self._product(_VOCABULARY, batch, 129280)
        return sparse + _DENSE_LAYERS * self._dense_layer(batch, length) + vocabulary

    def term(self, width: int, batch: int, length: int) -> TermEstimate:
        """The pass as the planner's duration, with its evidence and source."""

        shared = "; the source has the same exchange for H100" if self.device == "h200" else ""
        return TermEstimate(
            duration_ps=round(self.pass_us(width, batch, length) * 1e6),
            evidence=EvidenceClass.MEASURED_EXTERNAL,
            source=(
                f"{self.rows.source}; rows-sha256:{self.rows.sha256}; decode of width {width}, "
                f"batch {batch}, length {length} as the sum of its operations, with the exchange; "
                f"{'two batches that overlap' if self.two_batches else 'one batch'}; "
                f"{'NVLink inside a node' if self.nvlink else 'every message over the network'}; "
                f"spread of the experts {self.spread}{shared}"
            ),
        )


__all__ = ["SPREAD_OF_STATISTICS", "SPREAD_OF_STEPS", "DecodeWithExchange"]
