"""Model passes as sums of parts that the external H200 tables measured apart.

A part depends on some of the numbers that describe a pass and on nothing else. The
attention sees the requests and their length, the experts see the group of GPUs and its
tokens, the other matrix products see the tokens of one GPU, and the product with the
vocabulary sees the requests. So each part has its own axes:

==============  ===========================================================================
``width``       GPUs in the group that shares the model
``batch``       requests in the pass: on each GPU of an expert-parallel group, which has
                requests of its own, or in the whole tensor-parallel group, which shares them
``length``      tokens of context of a decode step, tokens of the prompt of a prefill pass
``tokens``      tokens that one GPU computes: ``batch``, or ``batch * length`` for prefill
``group_tokens``  ``tokens`` on all GPUs of an expert-parallel group together
==============  ===========================================================================

No whole pass was measured. The attention and the experts are rows of the tables. A matrix
product is the database's answer: a row where it has one for the shape, and the database's
own rule between shapes where it has none. The product with the vocabulary needs no row of
the attention, so ``last_batches`` can go further than ``batches``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from simllm.calibration.canonical import canonical_sha256
from simllm.calibration.external_db import (
    ExternalDatabaseGapError,
    ExternalOperationDatabase,
    ExternalQwen32BPassModel,
)

PART_AXES = ("width", "batch", "length", "tokens", "group_tokens")
EXPERT_LOADS = ("power_law_1.01_eplb", "power_law_1.01", "power_law_1.2_eplb", "power_law_1.2")
# Part of every entry key. A change of what a part contains needs another name.
COMPOSITION = "external-pass-parts-v1"
_PICOSECONDS_PER_MILLISECOND = 1_000_000_000
# The largest number of tokens for which the matrix tables have rows.
_MOST_TOKENS = 32768


@dataclass(frozen=True, slots=True)
class PartRow:
    """The service of a part at one place, and the key of what was measured there."""

    place: tuple[int, ...]
    duration_ps: int
    entry_key_sha256: str


@dataclass(frozen=True, slots=True)
class PassPart:
    """One part of a pass over the axes that it depends on.

    ``held_out`` names, axis by axis, the steps that the other rows have to predict. A row
    with such a step is held out, and all others are known. Empty means that no row is.
    """

    name: str
    axes: tuple[str, ...]
    rows: tuple[PartRow, ...]
    held_out: tuple[tuple[int, ...], ...] = ()


class _Terms:
    """A sum of database answers that remembers what was asked."""

    def __init__(self, database: ExternalOperationDatabase, part: str) -> None:
        self.database = database
        self.part = part
        self.milliseconds: list[float] = []
        self.asked: list[list[object]] = []

    def add(self, times: int, latency_ms: float, *what: object) -> None:
        self.milliseconds.append(times * latency_ms)
        self.asked.append([times, *what])

    def row(self, times: int, table: str, *key: object) -> None:
        self.add(times, self.database.served_latency(table, key), table, *key)

    def matrix(self, times: int, tokens: int, n: int, k: int, mode: str = "fp8_block") -> None:
        answer = self.database.query_gemm(m=tokens, n=n, k=k, quant_mode=mode)
        self.add(times, answer.latency_ms, "gemm", mode, tokens, n, k)

    def memory(self, times: int, number_of_bytes: int) -> None:
        answer = self.database.query_memory_operation(number_of_bytes)
        self.add(times, answer, "memory", number_of_bytes)

    def at(self, place: tuple[int, ...]) -> PartRow:
        return PartRow(
            place,
            round(math.fsum(self.milliseconds) * _PICOSECONDS_PER_MILLISECOND),
            canonical_sha256(
                {
                    "composition": COMPOSITION,
                    "database_payload_sha256": self.database.payload_sha256,
                    "part": self.part,
                    "place": list(place),
                    "times_and_operations": self.asked,
                }
            ),
        )


def _steps(values: Iterable[int], name: str) -> tuple[int, ...]:
    steps = tuple(sorted(set(values)))
    if not steps or any(type(step) is not int or step < 1 for step in steps):
        raise ValueError(f"{name}: expected positive integers")
    return steps


def _part(name: str, axes: tuple[str, ...], rows: Iterable[PartRow | None]) -> PassPart:
    return PassPart(name, axes, tuple(row for row in rows if row is not None))


def deepseek_v3_h200_parts(
    database: ExternalOperationDatabase,
    phase: str,
    *,
    widths: Iterable[int],
    batches: Iterable[int],
    lengths: Iterable[int],
    last_batches: Iterable[int] | None = None,
    expert_load: str = "power_law_1.01_eplb",
) -> tuple[PassPart, ...]:
    """The parts of DeepSeek-V3 in FP8 with its experts spread over ``width`` GPUs.

    Every GPU has requests of its own and a whole copy of everything but the 256 experts.
    Three of the 61 layers have a dense network instead of experts. ``expert_load`` names
    how evenly the tokens fall on the GPUs in the expert table, with ``eplb`` after the
    experts were placed by their load. A place for which the tables have no row is left out.
    """

    if phase not in {"decode", "prefill"}:
        raise ValueError(f"phase: expected 'decode' or 'prefill', got {phase!r}")
    if expert_load not in EXPERT_LOADS:
        raise ValueError(f"expert_load: expected one of {EXPERT_LOADS}, got {expert_load!r}")
    width_steps = _steps(widths, "widths")
    batch_steps = _steps(batches, "batches")
    length_steps = _steps(lengths, "lengths")
    last_steps = batch_steps if last_batches is None else _steps(last_batches, "last_batches")
    wide, dense, routed = 7168, 18432, 2048
    token_steps = (
        batch_steps
        if phase == "decode"
        else _steps((b * n for b in batch_steps for n in length_steps), "tokens")
    )
    token_steps = tuple(step for step in token_steps if step <= _MOST_TOKENS)

    def attention(batch: int, length: int) -> PartRow | None:
        terms = _Terms(database, "attention")
        try:
            if phase == "decode":
                terms.row(
                    61, "generation_mla_module", "bfloat16", "fp8_block", 128, batch, length
                )
            else:
                terms.row(
                    61, "context_mla_module", "bfloat16", "bfloat16", "fp8_block", 128,
                    length, batch,
                )
        except ExternalDatabaseGapError:
            return None
        return terms.at((batch, length))

    def experts(width: int, group_tokens: int) -> PartRow | None:
        terms = _Terms(database, "experts")
        try:
            terms.row(
                58, "wideep_moe", "wideep_compute_cutlass", "fp8_block", expert_load, 8, 256,
                wide, routed, 256, 1, width, group_tokens,
            )
        except ExternalDatabaseGapError:
            return None
        return terms.at((width, group_tokens))

    def products(tokens: int) -> PartRow:
        terms = _Terms(database, "tokens")
        terms.memory(1, tokens * wide * 2)
        terms.memory(2 * 61, tokens * 4 * wide * 2)
        terms.matrix(3, tokens, 2 * dense, wide)
        terms.memory(3, tokens * 3 * dense * 2)
        terms.matrix(3, tokens, wide, dense)
        terms.matrix(58, tokens, 256, wide, "bfloat16")
        terms.matrix(58, tokens, 2 * routed, wide)
        terms.memory(58, tokens * 3 * routed * 2)
        terms.matrix(58, tokens, wide, routed)
        return terms.at((tokens,))

    def last(batch: int) -> PartRow:
        terms = _Terms(database, "last token")
        terms.matrix(1, batch, 129280, wide, "bfloat16")
        return terms.at((batch,))

    group_steps = sorted({width * tokens for width in width_steps for tokens in token_steps})
    return (
        _part(
            "attention",
            ("batch", "length"),
            (attention(batch, length) for batch in batch_steps for length in length_steps),
        ),
        _part(
            "experts",
            ("width", "group_tokens"),
            (experts(width, tokens) for width in width_steps for tokens in group_steps),
        ),
        _part("tokens", ("tokens",), map(products, token_steps)),
        _part("last token", ("batch",), map(last, last_steps)),
    )


def qwen3_32b_h200_prefill_parts(
    database: ExternalOperationDatabase,
    *,
    widths: Iterable[int],
    batches: Iterable[int],
    lengths: Iterable[int],
    last_batches: Iterable[int] | None = None,
) -> tuple[PassPart, ...]:
    """The parts of a prefill pass of Qwen3-32B-FP8 on ``width`` tensor-parallel GPUs.

    The operations are those of :class:`ExternalQwen32BPassModel`, in three groups. The
    sums over the GPUs belong to the part that follows the tokens.
    """

    batch_steps = _steps(batches, "batches")
    length_steps = _steps(lengths, "lengths")
    last_steps = batch_steps if last_batches is None else _steps(last_batches, "last_batches")
    attention: list[PartRow] = []
    products: dict[tuple[int, int], PartRow] = {}
    last: list[PartRow] = []
    for width in _steps(widths, "widths"):
        model = ExternalQwen32BPassModel(
            database, tensor_parallel=width, kv_cache_quant_mode="fp8", fmha_quant_mode="fp8"
        )
        for batch in last_steps:
            terms = _Terms(database, "last token")
            terms.matrix(
                1, batch, model._VOCAB_SIZE // width, model._HIDDEN_SIZE, "bfloat16"
            )
            last.append(terms.at((width, batch)))
        for batch in batch_steps:
            for length in length_steps:
                key = ("fp8", "fp8", 8 // width, 128, 0, 64 // width, length, batch)
                try:
                    database.served_latency("context_attention", key)
                except ExternalDatabaseGapError:
                    continue
                terms = _Terms(database, "attention")
                answer = model._context_attention(batch_size=batch, sequence=length, prefix=0)
                terms.add(1, answer.latency_ms, answer.rule, "context_attention", *key)
                attention.append(terms.at((width, batch, length)))
                tokens = batch * length
                if tokens > _MOST_TOKENS or (width, tokens) in products:
                    continue
                terms = _Terms(database, "tokens")
                for entry in model.run_context(batch_size=batch, isl=length).operations:
                    if entry.operation not in {"context_attention", "context_logits_gemm"}:
                        terms.add(1, entry.latency_ms, entry.operation, width, tokens)
                products[width, tokens] = terms.at((width, tokens))
    return (
        _part("attention", ("width", "batch", "length"), attention),
        _part("tokens", ("width", "tokens"), products.values()),
        _part("last token", ("width", "batch"), last),
    )


__all__ = [
    "COMPOSITION",
    "EXPERT_LOADS",
    "PART_AXES",
    "PartRow",
    "PassPart",
    "deepseek_v3_h200_parts",
    "qwen3_32b_h200_prefill_parts",
]
