"""The formulas of the freeze, without repository code.

A layer schedule is a string with one letter per layer: ``d`` for a dense layer and
``r`` for a routed one. A shape is a row of ``expectations.json``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from math import ceil
from typing import Any

FLUID, PACKETS = "rnic-nn-fluid", "rnic-nn"
PROPAGATION_PS = 2_000_000
PAYLOAD_BYTES, HEADER_BYTES = 4_096, 64
#: what a dispatched token brings for each selected expert: a weight and an index
SELECTION_BYTES = 8


# The network


def round_ps(network: str, messages: Sequence[int], gbps: int) -> int:
    """One round, in which the busiest port sends these messages."""

    ps_per_byte = 8_000 // gbps
    if network == FLUID:
        # with more than one message the last share of the rate is rounded up
        return PROPAGATION_PS + sum(messages) * ps_per_byte + (len(messages) > 1)
    packets = sum(ceil(size / PAYLOAD_BYTES) for size in messages)
    last = (messages[-1] - 1) % PAYLOAD_BYTES + 1 + HEADER_BYTES
    whole = PAYLOAD_BYTES + HEADER_BYTES
    return PROPAGATION_PS + (whole * packets + last) * ps_per_byte


@dataclass(frozen=True)
class Collective:
    """One collective of a layer, from the point of view of a rank in it."""

    layer: int
    name: str
    group: int
    payload_bytes: int

    @property
    def rounds(self) -> list[list[int]]:
        """The messages that a rank sends in each round."""

        others = self.group - 1
        if self.name.startswith("all-reduce"):
            return [[self.payload_bytes // self.group]] * (2 * others)
        if self.name in ("dispatch", "combine"):
            return [[self.payload_bytes] * others] if others else []
        return [[self.payload_bytes]] * others

    def duration_ps(self, network: str, gbps: int) -> int:
        return sum(round_ps(network, messages, gbps) for messages in self.rounds)

    @property
    def sent_bytes(self) -> int:
        """What one rank of the group sends."""

        return sum(map(sum, self.rounds))


# What a layer sends


def collectives_of(
    schedule: str,
    form: str,
    *,
    hidden_bytes: int,
    top_k: int,
    tokens: int,
    tp: int,
    dp: int,
    shared: bool,
) -> list[Collective]:
    """The collectives of a step in their order.

    ``form`` is ``reducing`` for an all-to-all that returns sums, ``tensor`` for no
    expert exchange, or the framing of vLLM's default backend: ``none``,
    ``expert-block`` or ``decoder-layer``.
    """

    state, experts = tokens * hidden_bytes, tp * dp
    chunk = state // tp
    found: list[Collective] = []

    def add(layer: int, name: str, group: int, payload: int) -> None:
        if group > 1:
            found.append(Collective(layer, name, group, payload))

    def gather(layer: int, group: int, share: int) -> None:
        selection = share // hidden_bytes * top_k * SELECTION_BYTES
        add(layer, "all-gather", group, share + selection)
        add(layer, "reduce-scatter", group, share)

    split_before = False
    for layer, kind in enumerate(schedule):
        routed = kind == "r"
        if form == "decoder-layer":
            if split_before:
                # a routed layer goes on with its own tokens and needs only the state
                add(layer, "tensor-gather", tp, chunk if routed else 2 * chunk)
            split_before = routed
            if routed:
                add(layer, "tensor-scatter", tp, chunk)
                gather(layer, experts, chunk)
                continue
        add(layer, "all-reduce attention", tp, state)
        if not routed or form in ("tensor", "decoder-layer"):
            add(layer, "all-reduce mlp", tp, state)
        elif form == "reducing":
            add(layer, "dispatch", experts, state * top_k // experts)
            add(layer, "combine", experts, state * top_k // experts)
            if shared:
                add(layer, "all-reduce mlp", tp, state)
        elif form == "none":
            gather(layer, dp, state)
            add(layer, "all-reduce mlp", tp, state)
        else:
            gather(layer, experts, chunk)
            add(layer, "tensor-gather", tp, chunk)
    if split_before:
        add(len(schedule) - 1, "tensor-gather", tp, 2 * chunk)
    return found


def network_ps(collectives: Sequence[Collective], network: str, gbps: int) -> int:
    return sum(one.duration_ps(network, gbps) for one in collectives)


# What a layer computes


@dataclass(frozen=True)
class Shape:
    """One model on one rank."""

    schedule: str
    hidden: int
    heads: int
    kv_heads: int
    head: int
    vocab: int
    dense: int
    expert: int = 0
    top_k: int = 0
    resident: int = 0
    shared: int = 0
    element_bytes: int = 2

    @property
    def layers(self) -> int:
        return len(self.schedule)

    @property
    def attention_parameters(self) -> int:
        """The four projections of one layer."""

        return 2 * self.hidden * self.head * (self.heads + self.kv_heads)

    def mlp_parameters(self, kind: str, experts: int) -> int:
        width = self.dense if kind == "d" else experts * self.expert + self.shared
        return 3 * self.hidden * width

    @property
    def active(self) -> list[int]:
        return [self.mlp_parameters(kind, self.top_k) for kind in self.schedule]

    @property
    def held(self) -> list[int]:
        return [self.mlp_parameters(kind, self.resident) for kind in self.schedule]

    @property
    def weight_bytes(self) -> int:
        parameters = self.layers * self.attention_parameters + sum(self.held)
        return parameters * self.element_bytes

    def work(self, tokens: int, context: int, sampled: int = 1) -> dict[str, tuple[int, int]]:
        """The FLOPs and the bytes of a step with one request, by part."""

        pairs = tokens * (context - tokens) + tokens * tokens // 2
        head = self.hidden * self.vocab
        rest = 2 * tokens * self.layers * self.attention_parameters
        rest += 4 * pairs * self.layers * self.heads * self.head
        rest_bytes = self.layers * self.attention_parameters * self.element_bytes
        rest_bytes += 2 * context * self.layers * self.kv_heads * self.head * self.element_bytes
        return {
            "head": (2 * sampled * head, head * self.element_bytes),
            "rest": (rest, rest_bytes),
            "mlp": (2 * tokens * sum(self.active), sum(self.held) * self.element_bytes),
        }


@dataclass(frozen=True)
class Gpu:
    flops_per_second: int
    bytes_per_second: int
    efficiency: Fraction

    def roofs_ps(self, work: dict[str, tuple[int, int]]) -> tuple[Fraction, Fraction]:
        flops, moved = (sum(part[index] for part in work.values()) for index in (0, 1))
        scale = 10**12 / self.efficiency
        return flops * scale / self.flops_per_second, moved * scale / self.bytes_per_second


def step_ps(shape: Shape, gpu: Gpu, tokens: int, context: int) -> int:
    """The roofline of a step: the longer of the two roofs, in whole picoseconds."""

    return int(max(gpu.roofs_ps(shape.work(tokens, context))))


def layer_ns(
    shape: Shape, gpu: Gpu, tokens: int, context: int, *, head_in_the_last: bool
) -> list[int]:
    """The step divided over its layers by their work on the binding roof.

    The work outside the MLPs is alike in all layers. The LM head is part of it, or it
    belongs to the last layer. The ends of the layers are cut to whole nanoseconds.
    """

    work = shape.work(tokens, context)
    compute, memory = gpu.roofs_ps(work)
    roof = 0 if compute >= memory else 1
    total = int(max(compute, memory))
    parts = shape.active if roof == 0 else shape.held
    alike = work["rest"][roof] + (0 if head_in_the_last else work["head"][roof])
    weights = [
        Fraction(alike, shape.layers) + Fraction(work["mlp"][roof] * part, sum(parts))
        for part in parts
    ]
    if head_in_the_last:
        weights[-1] += work["head"][roof]
    ends, done = [0], Fraction(0)
    for weight in weights:
        done += weight
        ends.append(int(total * done / sum(weights) / 1_000))
    return [end - start for start, end in pairwise(ends)]


# Schedules


def schedule_of(row: dict[str, Any]) -> str:
    """The schedule of a shape from the fields of its configuration."""

    layers = range(row["layers"])
    rule = row["routed_if"]

    def routed(layer: int) -> bool:
        return (
            layer not in rule.get("listed_dense", ())
            and rule.get("first", 0) <= layer <= rule.get("last", layer)
            and (layer + 1) % rule.get("every", 1) == 0
        )

    return "".join("r" if routed(layer) else "d" for layer in layers)
