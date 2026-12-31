"""Normalize observed vLLM KV sidecar rows into core lifecycle operations.

The stock vLLM manager remains the only decision authority. This bridge reads
its append-only observation rows and emits an ordered projection with stable
logical request and pool identities. It neither predicts an allocation nor
changes a cache decision.

The first slice (``simllm-vllm-kv-projection-v1``) sizes one block across all
layers served by a pool without native reference counts or reserve correlation.
The v2 slice (``simllm-vllm-kv-projection-v2``) projects native ``BlockPool``
reference-count and hash-residency transitions (``TOUCH`` vs ``RETAIN``, and
``FREE`` strictly on discarded unhashed blocks) together with pre-decision
``allocate_slots`` reserve attempts, allocation epochs, outcomes, and 1-to-1
preemption / eviction / retry correlations while preserving zero invented
memory-service bytes.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeAlias

from simllm.adapters.vllm.oracle import (
    ORACLE_OBSERVATION_SCHEMA,
    ORACLE_OBSERVATION_SCHEMA_V2,
    ORACLE_OBSERVATION_SCHEMA_V3,
)
from simllm.core import KvCacheAction, KvCacheWork, KvPoolSpec

VLLM_KV_PROJECTION_SCHEMA = "simllm-vllm-kv-projection-v1"
VLLM_KV_PROJECTION_SCHEMA_V2 = "simllm-vllm-kv-projection-v2"
VLLM_KV_PROJECTION_SCHEMA_V3 = "simllm-vllm-kv-projection-v3"

VllmKvOperation: TypeAlias = tuple[str, KvCacheWork]

_EVENT_KINDS = frozenset(
    {"allocation", "eviction", "prefix-hit", "preemption", "release"}
)
_KNOWN_NON_EVENT_KINDS = frozenset(
    {
        "capture-start",
        "dispatch-path-qualified",
        "dispatch-qualified",
        "kv-manager-qualified",
        "plugin-active",
        "request-final-counters",
        "request-mapping",
        "submission-group-start",
        "worker-qualified",
    }
)
_KNOWN_KINDS = _EVENT_KINDS | _KNOWN_NON_EVENT_KINDS

_V2_EVENT_KINDS = frozenset(
    {
        "allocation",
        "eviction",
        "hash-commit",
        "pool-touch",
        "prefix-hit",
        "preemption",
        "release",
        "reserve-attempt",
        "reserve-outcome",
    }
)
_V2_NON_EVENT_KINDS = _KNOWN_NON_EVENT_KINDS | frozenset({"pool-step-snapshot"})
_V2_KNOWN_KINDS = _V2_EVENT_KINDS | _V2_NON_EVENT_KINDS

_V3_EVENT_KINDS = _V2_EVENT_KINDS | frozenset({"slot-write"})
_V3_NON_EVENT_KINDS = _V2_NON_EVENT_KINDS | frozenset({"runner-kv-step"})
_V3_KNOWN_KINDS = _V3_EVENT_KINDS | _V3_NON_EVENT_KINDS


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _nonnegative_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _bool_val(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean")
    return value


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")
    return value


@dataclass(frozen=True)
class VllmKvGeometry:
    """Pinned, aggregate geometry for one uniform vLLM KV block pool."""

    pool_id: str
    block_tokens: int
    capacity_blocks: int
    num_layers: int
    num_kv_heads: int
    head_size: int
    dtype: str
    dtype_bytes: int
    placement_epoch: int = 0

    def __post_init__(self) -> None:
        _text("pool_id", self.pool_id)
        _text("dtype", self.dtype)
        for name in (
            "block_tokens",
            "capacity_blocks",
            "num_layers",
            "num_kv_heads",
            "head_size",
            "dtype_bytes",
        ):
            _positive_int(name, getattr(self, name))
        _nonnegative_int("placement_epoch", self.placement_epoch)

    @property
    def bytes_per_token(self) -> int:
        """Aggregate key and value bytes for one token across all layers."""

        return (
            2
            * self.num_layers
            * self.num_kv_heads
            * self.head_size
            * self.dtype_bytes
        )

    @property
    def block_bytes(self) -> int:
        return self.block_tokens * self.bytes_per_token

    @property
    def pool_spec(self) -> KvPoolSpec:
        return KvPoolSpec(
            pool_id=self.pool_id,
            block_bytes=self.block_bytes,
            block_tokens=self.block_tokens,
            capacity_blocks=self.capacity_blocks,
        )


@dataclass(frozen=True)
class VllmKvReserveDecision:
    """One native ``allocate_slots`` capacity decision and its 1-to-1 joins."""

    attempt_id: int
    attempt_index: int
    allocation_epoch: int
    correlation_id: str
    request_id: str
    request_status: str
    stage: str
    num_new_tokens: int
    num_new_computed_tokens: int
    required_blocks: int
    new_blocks_needed: int
    evictable_prefix_blocks: int
    watermark_blocks: int
    reserved_blocks: int
    available_blocks: int
    free_blocks_before: int
    free_blocks_after: int
    outcome: str
    consequence: str
    preceding_refused_attempt_id: int | None = None
    retry_attempt_id: int | None = None
    reserve_operation_id: str | None = None
    allocate_operation_id: str | None = None
    evict_operation_ids: tuple[str, ...] = ()
    touch_operation_ids: tuple[str, ...] = ()
    hash_commit_operation_ids: tuple[str, ...] = ()
    preempted_request_id: str | None = None
    preemption_operation_id: str | None = None
    preemption_release_operation_ids: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "allocate_operation_id": self.allocate_operation_id,
            "allocation_epoch": self.allocation_epoch,
            "attempt_id": self.attempt_id,
            "attempt_index": self.attempt_index,
            "available_blocks": self.available_blocks,
            "consequence": self.consequence,
            "correlation_id": self.correlation_id,
            "evict_operation_ids": list(self.evict_operation_ids),
            "evictable_prefix_blocks": self.evictable_prefix_blocks,
            "free_blocks_after": self.free_blocks_after,
            "free_blocks_before": self.free_blocks_before,
            "hash_commit_operation_ids": list(self.hash_commit_operation_ids),
            "new_blocks_needed": self.new_blocks_needed,
            "num_new_computed_tokens": self.num_new_computed_tokens,
            "num_new_tokens": self.num_new_tokens,
            "outcome": self.outcome,
            "preceding_refused_attempt_id": self.preceding_refused_attempt_id,
            "preempted_request_id": self.preempted_request_id,
            "preemption_operation_id": self.preemption_operation_id,
            "preemption_release_operation_ids": list(
                self.preemption_release_operation_ids
            ),
            "request_id": self.request_id,
            "request_status": self.request_status,
            "required_blocks": self.required_blocks,
            "reserve_operation_id": self.reserve_operation_id,
            "reserved_blocks": self.reserved_blocks,
            "retry_attempt_id": self.retry_attempt_id,
            "stage": self.stage,
            "touch_operation_ids": list(self.touch_operation_ids),
            "watermark_blocks": self.watermark_blocks,
        }


@dataclass(frozen=True)
class VllmKvProjection:
    """One qualified manager geometry and its ordered read-only projection."""

    geometry: VllmKvGeometry
    operations: tuple[VllmKvOperation, ...]
    source_event_count: int
    schema: str = VLLM_KV_PROJECTION_SCHEMA
    usable_blocks: int | None = None
    reserve_decisions: tuple[VllmKvReserveDecision, ...] = ()
    pool_snapshots: tuple[dict[str, Any], ...] = ()
    runner_kv_steps: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        _nonnegative_int("source_event_count", self.source_event_count)
        if self.schema not in {
            VLLM_KV_PROJECTION_SCHEMA,
            VLLM_KV_PROJECTION_SCHEMA_V2,
            VLLM_KV_PROJECTION_SCHEMA_V3,
        }:
            raise ValueError(f"unsupported KV projection schema {self.schema!r}")
        if self.usable_blocks is not None:
            _positive_int("usable_blocks", self.usable_blocks)
        operation_ids = tuple(operation_id for operation_id, _ in self.operations)
        if len(operation_ids) != len(set(operation_ids)):
            raise ValueError("KV projection operation IDs must be unique")
        if any(
            work.pool_id != self.geometry.pool_id for _, work in self.operations
        ):
            raise ValueError("KV projection contains an operation for another pool")

    @property
    def pool_spec(self) -> KvPoolSpec:
        return self.geometry.pool_spec

    @property
    def usable_pool_spec(self) -> KvPoolSpec:
        if self.usable_blocks is None:
            return self.geometry.pool_spec
        return KvPoolSpec(
            pool_id=self.geometry.pool_id,
            block_bytes=self.geometry.block_bytes,
            block_tokens=self.geometry.block_tokens,
            capacity_blocks=self.usable_blocks,
        )


def _request_mapping(rows: tuple[Mapping[str, Any], ...]) -> dict[str, str]:
    result: dict[str, str] = {}
    logical_ids: set[str] = set()
    for row in rows:
        if row.get("kind") != "request-mapping":
            continue
        mappings = row.get("mappings")
        if not isinstance(mappings, list) or not mappings:
            raise ValueError("request-mapping must contain a nonempty mappings list")
        for value in mappings:
            if not isinstance(value, Mapping):
                raise TypeError("request-mapping entries must be objects")
            internal = _text("internal_request_id", value.get("internal_request_id"))
            logical = _text("request_id", value.get("request_id"))
            if internal in result:
                raise ValueError(f"duplicate internal request ID {internal!r}")
            if logical in logical_ids:
                raise ValueError(f"duplicate logical request ID {logical!r}")
            result[internal] = logical
            logical_ids.add(logical)
    return result


def _blocks(row: Mapping[str, Any], *, row_index: int) -> tuple[str, ...]:
    raw = row.get("block_ids")
    if not isinstance(raw, list):
        raise TypeError(f"sidecar row {row_index} block_ids must be a list")
    blocks = tuple(str(_nonnegative_int("block_id", value)) for value in raw)
    if len(blocks) != len(set(blocks)):
        raise ValueError(f"sidecar row {row_index} repeats a block ID")
    return blocks


def _int_list(row: Mapping[str, Any], field_name: str, *, expected_len: int, row_index: int) -> tuple[int, ...]:
    raw = row.get(field_name)
    if not isinstance(raw, list) or len(raw) != expected_len:
        raise ValueError(
            f"sidecar row {row_index} {field_name} must be a list of length {expected_len}"
        )
    return tuple(_nonnegative_int(field_name, val) for val in raw)


def _bool_list(row: Mapping[str, Any], field_name: str, *, expected_len: int, row_index: int) -> tuple[bool, ...]:
    raw = row.get(field_name)
    if not isinstance(raw, list) or len(raw) != expected_len:
        raise ValueError(
            f"sidecar row {row_index} {field_name} must be a list of length {expected_len}"
        )
    return tuple(_bool_val(field_name, val) for val in raw)


def _event_tokens(
    row: Mapping[str, Any],
    blocks: tuple[str, ...],
    geometry: VllmKvGeometry,
    *,
    kind: object,
    row_index: int,
) -> int:
    tokens = _nonnegative_int("token_count", row.get("token_count"))
    expected = len(blocks) * geometry.block_tokens
    if kind in {"prefix-hit", "pool-touch"}:
        if tokens > expected or (not blocks and tokens):
            raise ValueError(
                f"sidecar row {row_index} prefix hit carries {tokens} tokens "
                f"through {len(blocks)} blocks with capacity {expected}"
            )
        return tokens
    if tokens != expected:
        raise ValueError(
            f"sidecar row {row_index} token_count {tokens} disagrees with "
            f"{len(blocks)} blocks of {geometry.block_tokens} tokens"
        )
    return tokens


def _logical_request_id(
    row: Mapping[str, Any],
    mapping: Mapping[str, str],
    *,
    row_index: int,
    field_name: str = "request_id",
) -> str:
    native = _text(field_name, row.get(field_name))
    if not mapping:
        return native
    logical = mapping.get(native)
    if logical is None:
        raise ValueError(
            f"sidecar row {row_index} names unmapped request {native!r}"
        )
    return logical


def _qualify_manager(
    normalized: tuple[Mapping[str, Any], ...],
    geometry: VllmKvGeometry,
) -> Mapping[str, Any]:
    managers = [
        (index, row)
        for index, row in enumerate(normalized)
        if row.get("kind") == "kv-manager-qualified"
    ]
    if len(managers) != 1:
        raise ValueError("sidecar must contain exactly one KV manager qualification")
    manager_index, manager = managers[0]
    if manager.get("manager_class") != "KVCacheManager":
        raise ValueError("sidecar did not qualify the stock KVCacheManager")
    observed_block_tokens = _positive_int("block_size", manager.get("block_size"))
    observed_capacity = _positive_int("num_blocks", manager.get("num_blocks"))
    observed_tokens = _positive_int("token_capacity", manager.get("token_capacity"))
    if (
        observed_block_tokens != geometry.block_tokens
        or observed_capacity != geometry.capacity_blocks
        or observed_tokens != geometry.block_tokens * geometry.capacity_blocks
    ):
        raise ValueError(
            f"sidecar manager geometry at row {manager_index} disagrees with the pin"
        )
    return manager


def _normalize_vllm_kv_events_v2(
    normalized: tuple[Mapping[str, Any], ...],
    geometry: VllmKvGeometry,
) -> VllmKvProjection:
    for row_index, row in enumerate(normalized):
        if row.get("schema") != ORACLE_OBSERVATION_SCHEMA_V2:
            raise ValueError(
                f"sidecar row {row_index} mixes schema {row.get('schema')!r} into v2 stream"
            )
        kind = row.get("kind")
        if kind not in _V2_KNOWN_KINDS:
            raise ValueError(
                f"sidecar row {row_index} has unknown v2 event kind {kind!r}"
            )

    manager = _qualify_manager(normalized, geometry)
    usable_blocks_raw = manager.get("usable_blocks")
    usable_blocks = (
        _positive_int("usable_blocks", usable_blocks_raw)
        if usable_blocks_raw is not None
        else geometry.capacity_blocks
    )
    if usable_blocks > geometry.capacity_blocks:
        raise ValueError("usable_blocks cannot exceed configured capacity_blocks")

    mapping = _request_mapping(normalized)

    # First pass: index reserve-attempt and reserve-outcome pairs and check R4/R5.
    attempts_by_id: dict[int, dict[str, Any]] = {}
    outcomes_by_id: dict[int, dict[str, Any]] = {}
    last_epoch = 0
    for row_index, row in enumerate(normalized):
        kind = row.get("kind")
        if kind in {
            "allocation",
            "eviction",
            "hash-commit",
            "pool-step-snapshot",
            "pool-touch",
            "prefix-hit",
            "preemption",
            "release",
            "reserve-attempt",
            "reserve-outcome",
        }:
            epoch = _nonnegative_int("allocation_epoch", row.get("allocation_epoch"))
            if epoch < last_epoch:
                raise ValueError(
                    f"sidecar row {row_index} allocation_epoch {epoch} decreased below {last_epoch}"
                )
            last_epoch = epoch

        if kind == "reserve-attempt":
            attempt_id = _positive_int("attempt_id", row.get("attempt_id"))
            if attempt_id in attempts_by_id:
                raise ValueError(f"duplicate reserve attempt_id {attempt_id}")
            attempts_by_id[attempt_id] = {
                "row_index": row_index,
                "row": row,
                "evict_ops": [],
                "touch_ops": [],
                "hash_ops": [],
                "reserve_op": None,
                "allocate_op": None,
                "allocated_count_seen": 0,
                "preempted_req": None,
                "preemption_op": None,
                "preemption_release_ops": [],
                "retry_attempt_id": None,
            }
        elif kind == "reserve-outcome":
            attempt_id = _positive_int("attempt_id", row.get("attempt_id"))
            if attempt_id not in attempts_by_id:
                raise ValueError(
                    f"reserve-outcome at row {row_index} cites unknown attempt_id {attempt_id}"
                )
            if attempt_id in outcomes_by_id:
                raise ValueError(f"duplicate reserve-outcome for attempt_id {attempt_id}")
            outcomes_by_id[attempt_id] = {"row_index": row_index, "row": row}

    if set(attempts_by_id) != set(outcomes_by_id):
        missing = sorted(set(attempts_by_id) - set(outcomes_by_id))
        raise ValueError(f"reserve-attempt rows missing reserve-outcome: {missing}")

    for attempt_id, info in attempts_by_id.items():
        att_row = info["row"]
        out_row = outcomes_by_id[attempt_id]["row"]
        corr = _text("correlation_id", att_row.get("correlation_id"))
        if out_row.get("correlation_id") != corr:
            raise ValueError(
                f"attempt {attempt_id} correlation_id mismatch between attempt and outcome"
            )
        if out_row.get("request_id") != att_row.get("request_id"):
            raise ValueError(
                f"attempt {attempt_id} request_id mismatch between attempt and outcome"
            )
        outcome = _text("outcome", out_row.get("outcome"))
        if outcome not in {"admitted", "refused"}:
            raise ValueError(f"attempt {attempt_id} invalid outcome {outcome!r}")
        alloc_ids = out_row.get("allocated_block_ids")
        if not isinstance(alloc_ids, list):
            raise TypeError(f"attempt {attempt_id} allocated_block_ids must be a list")
        new_needed = _nonnegative_int(
            "new_blocks_needed", att_row.get("new_blocks_needed")
        )
        req_blocks = _nonnegative_int("required_blocks", att_row.get("required_blocks"))
        avail_blocks = int(att_row.get("available_blocks", 0))
        if outcome == "admitted":
            if len(alloc_ids) != new_needed:
                raise ValueError(
                    f"admitted attempt {attempt_id} new_blocks_needed={new_needed} "
                    f"disagrees with {len(alloc_ids)} allocated blocks"
                )
        else:
            if alloc_ids:
                raise ValueError(
                    f"refused attempt {attempt_id} unexpectedly carries allocated blocks"
                )
            if req_blocks <= avail_blocks:
                raise ValueError(
                    f"refused attempt {attempt_id} has required_blocks={req_blocks} "
                    f"<= available_blocks={avail_blocks}"
                )
        preceding = att_row.get("preceding_refused_attempt_id")
        if preceding is not None:
            prec_id = _positive_int("preceding_refused_attempt_id", preceding)
            if prec_id not in attempts_by_id or prec_id >= attempt_id:
                raise ValueError(
                    f"attempt {attempt_id} cites invalid preceding_refused_attempt_id {prec_id}"
                )
            if outcomes_by_id[prec_id]["row"].get("outcome") != "refused":
                raise ValueError(
                    f"attempt {attempt_id} cites non-refused preceding attempt {prec_id}"
                )
            if attempts_by_id[prec_id]["retry_attempt_id"] is None:
                attempts_by_id[prec_id]["retry_attempt_id"] = attempt_id

    next_token: dict[str, int] = {}
    operations: list[VllmKvOperation] = []
    pool_snapshots: list[dict[str, Any]] = []
    source_event_count = 0

    def append_op(
        row_index: int,
        suffix: str,
        action: KvCacheAction,
        *,
        request_id: str | None = None,
        block_ids: tuple[str, ...] = (),
        token_start: int | None = None,
        token_end: int | None = None,
        placement_epoch: int,
        reference_count: int | None = None,
        cause: str | None = None,
        correlation_id: str | None = None,
    ) -> str:
        operation_id = f"vllm-kv-{row_index:06d}-{suffix}"
        operations.append(
            (
                operation_id,
                KvCacheWork(
                    action=action,
                    pool_id=geometry.pool_id,
                    request_id=request_id,
                    block_ids=block_ids,
                    token_start=token_start,
                    token_end=token_end,
                    dtype=geometry.dtype,
                    byte_count=0,
                    placement_epoch=placement_epoch,
                    reference_count=reference_count,
                    cause=cause,
                    correlation_id=correlation_id,
                ),
            )
        )
        return operation_id

    for row_index, row in enumerate(normalized):
        kind = row.get("kind")
        if kind == "pool-step-snapshot":
            snap = row.get("pool_snapshot")
            if isinstance(snap, Mapping):
                pool_snapshots.append(
                    {
                        "allocation_epoch": int(row["allocation_epoch"]),
                        "kind": "step",
                        "row_index": row_index,
                        **{str(k): int(v) for k, v in snap.items()},
                    }
                )
            continue
        if kind not in _V2_EVENT_KINDS:
            continue
        source_event_count += 1
        epoch = _nonnegative_int("allocation_epoch", row.get("allocation_epoch"))

        if kind == "prefix-hit":
            # Prefix lookup is recorded at discovery; BIND_PREFIX + TOUCH/RETAIN
            # are projected when BlockPool.touch commits the prefix on admission.
            blocks = _blocks(row, row_index=row_index)
            _event_tokens(row, blocks, geometry, kind=kind, row_index=row_index)
            continue

        if kind == "reserve-attempt":
            attempt_id = _positive_int("attempt_id", row.get("attempt_id"))
            info = attempts_by_id[attempt_id]
            out_row = outcomes_by_id[attempt_id]["row"]
            request_id = _logical_request_id(row, mapping, row_index=row_index)
            corr = _text("correlation_id", row.get("correlation_id"))
            new_needed = _nonnegative_int(
                "new_blocks_needed", row.get("new_blocks_needed")
            )
            if out_row.get("outcome") == "admitted" and new_needed > 0:
                prefix_tokens = _nonnegative_int(
                    "num_new_computed_tokens", row.get("num_new_computed_tokens")
                )
                start_tok = max(next_token.get(request_id, 0), prefix_tokens)
                end_tok = start_tok + new_needed * geometry.block_tokens
                op_id = append_op(
                    row_index,
                    "reserve",
                    KvCacheAction.RESERVE,
                    request_id=request_id,
                    token_start=start_tok,
                    token_end=end_tok,
                    placement_epoch=epoch,
                    correlation_id=corr,
                )
                info["reserve_op"] = op_id
            continue

        if kind == "reserve-outcome":
            snap = row.get("pool_snapshot")
            if isinstance(snap, Mapping):
                pool_snapshots.append(
                    {
                        "allocation_epoch": epoch,
                        "attempt_id": int(row["attempt_id"]),
                        "kind": "reserve-outcome",
                        "row_index": row_index,
                        **{str(k): int(v) for k, v in snap.items()},
                    }
                )
            continue

        if kind == "pool-touch":
            blocks = _blocks(row, row_index=row_index)
            if not blocks:
                raise ValueError(f"sidecar row {row_index} pool-touch has no blocks")
            tokens = _event_tokens(
                row, blocks, geometry, kind=kind, row_index=row_index
            )
            request_id = _logical_request_id(row, mapping, row_index=row_index)
            corr = _text("correlation_id", row.get("correlation_id"))
            attempt_id = _positive_int("attempt_id", row.get("attempt_id"))
            if attempt_id not in attempts_by_id:
                raise ValueError(
                    f"pool-touch at row {row_index} cites unknown attempt_id {attempt_id}"
                )
            refs_before = _int_list(
                row, "ref_counts_before", expected_len=len(blocks), row_index=row_index
            )
            refs_after = _int_list(
                row, "ref_counts_after", expected_len=len(blocks), row_index=row_index
            )
            hashes_before = _bool_list(
                row, "hashes_before", expected_len=len(blocks), row_index=row_index
            )
            hashes_after = _bool_list(
                row, "hashes_after", expected_len=len(blocks), row_index=row_index
            )
            for idx, (rb, ra, hb, ha) in enumerate(
                zip(refs_before, refs_after, hashes_before, hashes_after, strict=True)
            ):
                if ra != rb + 1:
                    raise ValueError(
                        f"sidecar row {row_index} block {blocks[idx]} invalid touch "
                        f"ref transition {rb} -> {ra}"
                    )
                if not hb or not ha:
                    raise ValueError(
                        f"sidecar row {row_index} block {blocks[idx]} touched without cached hash"
                    )

            bind_ref = refs_before[0] if len(set(refs_before)) == 1 else None
            bind_id = append_op(
                row_index,
                "bind-prefix",
                KvCacheAction.BIND_PREFIX,
                request_id=request_id,
                block_ids=blocks,
                token_start=0,
                token_end=tokens,
                placement_epoch=epoch,
                reference_count=bind_ref,
                correlation_id=corr,
            )
            attempts_by_id[attempt_id]["touch_ops"].append(bind_id)

            # Group contiguous runs by (TOUCH vs RETAIN, ref_after).
            runs: list[tuple[KvCacheAction, int, list[str]]] = []
            for blk_id, rb, ra in zip(blocks, refs_before, refs_after, strict=True):
                action = (
                    KvCacheAction.TOUCH if rb == 0 else KvCacheAction.RETAIN
                )
                if runs and runs[-1][0] is action and runs[-1][1] == ra:
                    runs[-1][2].append(blk_id)
                else:
                    runs.append((action, ra, [blk_id]))

            for run_idx, (action, ra, run_blocks) in enumerate(runs):
                suffix = (
                    f"{action.value}"
                    if len(runs) == 1
                    else f"{action.value}-{run_idx}"
                )
                op_id = append_op(
                    row_index,
                    suffix,
                    action,
                    request_id=request_id,
                    block_ids=tuple(run_blocks),
                    token_start=0,
                    token_end=len(run_blocks) * geometry.block_tokens,
                    placement_epoch=epoch,
                    reference_count=ra,
                    correlation_id=corr,
                )
                attempts_by_id[attempt_id]["touch_ops"].append(op_id)
            next_token[request_id] = max(next_token.get(request_id, 0), tokens)
            continue

        if kind == "eviction":
            blocks = _blocks(row, row_index=row_index)
            if not blocks:
                raise ValueError(f"sidecar row {row_index} eviction has no block")
            tokens = _event_tokens(
                row, blocks, geometry, kind=kind, row_index=row_index
            )
            cause = _text("reason", row.get("reason"))
            refs_before = _int_list(
                row, "ref_counts_before", expected_len=len(blocks), row_index=row_index
            )
            refs_after = _int_list(
                row, "ref_counts_after", expected_len=len(blocks), row_index=row_index
            )
            hashes_before = _bool_list(
                row, "hashes_before", expected_len=len(blocks), row_index=row_index
            )
            hashes_after = _bool_list(
                row, "hashes_after", expected_len=len(blocks), row_index=row_index
            )
            if any(rb != 0 or ra != 0 for rb, ra in zip(refs_before, refs_after, strict=True)):
                raise ValueError(
                    f"sidecar row {row_index} eviction observed nonzero reference count"
                )
            if any(not hb or ha for hb, ha in zip(hashes_before, hashes_after, strict=True)):
                raise ValueError(
                    f"sidecar row {row_index} eviction did not transition hashed -> unhashed"
                )
            attempt_raw = row.get("attempt_id")
            corr_raw = row.get("correlation_id")
            corr = _text("correlation_id", corr_raw) if corr_raw is not None else None
            op_id = append_op(
                row_index,
                "evict",
                KvCacheAction.EVICT,
                block_ids=blocks,
                token_start=0,
                token_end=tokens,
                placement_epoch=epoch,
                reference_count=0,
                cause=cause,
                correlation_id=corr,
            )
            if attempt_raw is not None:
                attempt_id = _positive_int("attempt_id", attempt_raw)
                if attempt_id not in attempts_by_id:
                    raise ValueError(
                        f"eviction at row {row_index} cites unknown attempt_id {attempt_id}"
                    )
                attempts_by_id[attempt_id]["evict_ops"].append(op_id)
            continue

        if kind == "allocation":
            blocks = _blocks(row, row_index=row_index)
            if not blocks:
                raise ValueError(f"sidecar row {row_index} allocation has no block")
            tokens = _event_tokens(
                row, blocks, geometry, kind=kind, row_index=row_index
            )
            request_id = _logical_request_id(row, mapping, row_index=row_index)
            attempt_id = _positive_int("attempt_id", row.get("attempt_id"))
            if attempt_id not in attempts_by_id:
                raise ValueError(
                    f"allocation at row {row_index} cites unknown attempt_id {attempt_id}"
                )
            corr = _text("correlation_id", row.get("correlation_id"))
            refs_before = _int_list(
                row, "ref_counts_before", expected_len=len(blocks), row_index=row_index
            )
            refs_after = _int_list(
                row, "ref_counts_after", expected_len=len(blocks), row_index=row_index
            )
            if any(rb != 0 or ra != 1 for rb, ra in zip(refs_before, refs_after, strict=True)):
                raise ValueError(
                    f"sidecar row {row_index} allocation did not transition ref 0 -> 1"
                )
            token_start = next_token.get(request_id, 0)
            token_end = token_start + tokens
            op_id = append_op(
                row_index,
                "allocate",
                KvCacheAction.ALLOCATE,
                request_id=request_id,
                block_ids=blocks,
                token_start=token_start,
                token_end=token_end,
                placement_epoch=epoch,
                reference_count=1,
                correlation_id=corr,
            )
            next_token[request_id] = token_end
            info = attempts_by_id[attempt_id]
            info["allocate_op"] = op_id
            info["allocated_count_seen"] += len(blocks)
            continue

        if kind == "hash-commit":
            blocks = _blocks(row, row_index=row_index)
            if not blocks:
                raise ValueError(f"sidecar row {row_index} hash-commit has no block")
            tokens = _event_tokens(
                row, blocks, geometry, kind=kind, row_index=row_index
            )
            request_id = _logical_request_id(row, mapping, row_index=row_index)
            refs_after = _int_list(
                row, "ref_counts_after", expected_len=len(blocks), row_index=row_index
            )
            hashes_after = _bool_list(
                row, "hashes_after", expected_len=len(blocks), row_index=row_index
            )
            if any(not ha or ra < 1 for ra, ha in zip(refs_after, hashes_after, strict=True)):
                raise ValueError(
                    f"sidecar row {row_index} hash-commit requires live hashed blocks"
                )
            token_start = _nonnegative_int("token_start", row.get("token_start"))
            token_end = _positive_int("token_end", row.get("token_end"))
            if token_end - token_start != tokens:
                raise ValueError(
                    f"sidecar row {row_index} hash-commit span [{token_start}, {token_end}) "
                    f"disagrees with {tokens} tokens"
                )
            corr_raw = row.get("correlation_id")
            corr = _text("correlation_id", corr_raw) if corr_raw is not None else None
            attempt_raw = row.get("attempt_id")

            # Group by homogeneous ref_after for strict reference_count checking.
            runs_commit: list[tuple[int, list[str]]] = []
            for blk_id, ra in zip(blocks, refs_after, strict=True):
                if runs_commit and runs_commit[-1][0] == ra:
                    runs_commit[-1][1].append(blk_id)
                else:
                    runs_commit.append((ra, [blk_id]))
            cursor = token_start
            for run_idx, (ra, run_blocks) in enumerate(runs_commit):
                span = len(run_blocks) * geometry.block_tokens
                suffix = (
                    "write-commit"
                    if len(runs_commit) == 1
                    else f"write-commit-{run_idx}"
                )
                op_id = append_op(
                    row_index,
                    suffix,
                    KvCacheAction.WRITE,
                    request_id=request_id,
                    block_ids=tuple(run_blocks),
                    token_start=cursor,
                    token_end=cursor + span,
                    placement_epoch=epoch,
                    reference_count=ra,
                    cause="block-hash-commit",
                    correlation_id=corr,
                )
                cursor += span
                if attempt_raw is not None:
                    att_id = _positive_int("attempt_id", attempt_raw)
                    if att_id in attempts_by_id:
                        attempts_by_id[att_id]["hash_ops"].append(op_id)
            continue

        if kind == "release":
            blocks = _blocks(row, row_index=row_index)
            if not blocks:
                raise ValueError(f"sidecar row {row_index} release has no block")
            _event_tokens(row, blocks, geometry, kind=kind, row_index=row_index)
            request_id = _logical_request_id(row, mapping, row_index=row_index)
            corr = _text("correlation_id", row.get("correlation_id"))
            release_cause = _text("release_cause", row.get("release_cause"))
            refs_before = _int_list(
                row, "ref_counts_before", expected_len=len(blocks), row_index=row_index
            )
            refs_after = _int_list(
                row, "ref_counts_after", expected_len=len(blocks), row_index=row_index
            )
            retained_flags = _bool_list(
                row, "retained_in_cache", expected_len=len(blocks), row_index=row_index
            )
            for idx, (rb, ra) in enumerate(zip(refs_before, refs_after, strict=True)):
                if rb < 1 or ra != rb - 1:
                    raise ValueError(
                        f"sidecar row {row_index} block {blocks[idx]} invalid release "
                        f"ref transition {rb} -> {ra}"
                    )

            runs_rel: list[tuple[int, bool, list[str]]] = []
            for blk_id, ra, ret_flag in zip(
                blocks, refs_after, retained_flags, strict=True
            ):
                if (
                    runs_rel
                    and runs_rel[-1][0] == ra
                    and runs_rel[-1][1] is ret_flag
                ):
                    runs_rel[-1][2].append(blk_id)
                else:
                    runs_rel.append((ra, ret_flag, [blk_id]))

            trigger_raw = row.get("trigger_attempt_id")
            trigger_id = (
                _positive_int("trigger_attempt_id", trigger_raw)
                if trigger_raw is not None
                else None
            )
            if trigger_id is not None and trigger_id not in attempts_by_id:
                raise ValueError(
                    f"release at row {row_index} cites unknown trigger_attempt_id {trigger_id}"
                )

            for run_idx, (ra, ret_flag, run_blocks) in enumerate(runs_rel):
                rel_suffix = (
                    "release" if len(runs_rel) == 1 else f"release-{run_idx}"
                )
                span_tokens = len(run_blocks) * geometry.block_tokens
                rel_op_id = append_op(
                    row_index,
                    rel_suffix,
                    KvCacheAction.RELEASE,
                    request_id=request_id,
                    block_ids=tuple(run_blocks),
                    token_start=0,
                    token_end=span_tokens,
                    placement_epoch=epoch,
                    reference_count=ra,
                    cause=release_cause,
                    correlation_id=corr,
                )
                if trigger_id is not None:
                    attempts_by_id[trigger_id]["preemption_release_ops"].append(
                        rel_op_id
                    )
                if ra == 0 and not ret_flag:
                    free_suffix = (
                        "free" if len(runs_rel) == 1 else f"free-{run_idx}"
                    )
                    append_op(
                        row_index,
                        free_suffix,
                        KvCacheAction.FREE,
                        request_id=request_id,
                        block_ids=tuple(run_blocks),
                        token_start=0,
                        token_end=span_tokens,
                        placement_epoch=epoch,
                        reference_count=0,
                        cause="unhashed-block-discard",
                        correlation_id=corr,
                    )

            next_token.pop(request_id, None)
            snap = row.get("pool_snapshot")
            if isinstance(snap, Mapping):
                pool_snapshots.append(
                    {
                        "allocation_epoch": epoch,
                        "kind": "release",
                        "request_id": request_id,
                        "row_index": row_index,
                        **{str(k): int(v) for k, v in snap.items()},
                    }
                )
            continue

        if kind == "preemption":
            blocks = _blocks(row, row_index=row_index)
            tokens = _event_tokens(
                row, blocks, geometry, kind=kind, row_index=row_index
            )
            request_id = _logical_request_id(row, mapping, row_index=row_index)
            cause = _text("reason", row.get("reason"))
            corr = _text("correlation_id", row.get("correlation_id"))
            recomputed_raw = row.get("recomputed_tokens")
            recomputed = (
                _nonnegative_int("recomputed_tokens", recomputed_raw)
                if recomputed_raw is not None
                else tokens
            )
            effective_recompute = recomputed if recomputed > 0 else tokens

            trigger_raw = row.get("trigger_attempt_id")
            if trigger_raw is None:
                raise ValueError(
                    f"preemption at row {row_index} is missing trigger_attempt_id"
                )
            trigger_id = _positive_int("trigger_attempt_id", trigger_raw)
            if trigger_id not in attempts_by_id:
                raise ValueError(
                    f"preemption at row {row_index} cites unknown trigger_attempt_id {trigger_id}"
                )
            if outcomes_by_id[trigger_id]["row"].get("outcome") != "refused":
                raise ValueError(
                    f"preemption at row {row_index} cites admitted attempt {trigger_id}"
                )
            trig_info = attempts_by_id[trigger_id]
            if trig_info["preemption_op"] is not None:
                raise ValueError(
                    f"refused attempt {trigger_id} is claimed by multiple preemptions"
                )
            if trig_info["row"].get("correlation_id") != corr:
                raise ValueError(
                    f"preemption at row {row_index} correlation_id disagrees with trigger attempt {trigger_id}"
                )

            recomp_op_id = append_op(
                row_index,
                "recompute",
                KvCacheAction.RECOMPUTE,
                request_id=request_id,
                token_start=0 if effective_recompute else None,
                token_end=effective_recompute or None,
                placement_epoch=epoch,
                cause=cause,
                correlation_id=corr,
            )
            trig_info["preempted_req"] = request_id
            trig_info["preemption_op"] = recomp_op_id
            next_token[request_id] = 0

    # Assemble 1-to-1 reserve decision records and verify every admitted allocation matched.
    decisions: list[VllmKvReserveDecision] = []
    for attempt_id in sorted(attempts_by_id):
        info = attempts_by_id[attempt_id]
        att_row = info["row"]
        out_row = outcomes_by_id[attempt_id]["row"]
        req_logical = _logical_request_id(
            att_row, mapping, row_index=info["row_index"]
        )
        outcome = _text("outcome", out_row.get("outcome"))
        new_needed = _nonnegative_int(
            "new_blocks_needed", att_row.get("new_blocks_needed")
        )
        if outcome == "admitted":
            if info["allocated_count_seen"] != new_needed:
                raise ValueError(
                    f"admitted attempt {attempt_id} observed {info['allocated_count_seen']} "
                    f"allocated blocks against new_blocks_needed={new_needed}"
                )
            consequence = "allocated" if new_needed > 0 else "in-place-slot"
        else:
            if info["preemption_op"] is not None:
                consequence = "preempted-running"
            else:
                req_status = _text("request_status", att_row.get("request_status"))
                consequence = (
                    "running-exhausted"
                    if req_status == "RUNNING"
                    else "deferred-waiting"
                )

        prec_raw = att_row.get("preceding_refused_attempt_id")
        decisions.append(
            VllmKvReserveDecision(
                attempt_id=attempt_id,
                attempt_index=_nonnegative_int(
                    "attempt_index", att_row.get("attempt_index")
                ),
                allocation_epoch=_nonnegative_int(
                    "allocation_epoch", att_row.get("allocation_epoch")
                ),
                correlation_id=_text("correlation_id", att_row.get("correlation_id")),
                request_id=req_logical,
                request_status=_text(
                    "request_status", att_row.get("request_status")
                ),
                stage=_text("stage", att_row.get("stage")),
                num_new_tokens=_nonnegative_int(
                    "num_new_tokens", att_row.get("num_new_tokens")
                ),
                num_new_computed_tokens=_nonnegative_int(
                    "num_new_computed_tokens",
                    att_row.get("num_new_computed_tokens"),
                ),
                required_blocks=_nonnegative_int(
                    "required_blocks", att_row.get("required_blocks")
                ),
                new_blocks_needed=new_needed,
                evictable_prefix_blocks=_nonnegative_int(
                    "evictable_prefix_blocks",
                    att_row.get("evictable_prefix_blocks"),
                ),
                watermark_blocks=_nonnegative_int(
                    "watermark_blocks", att_row.get("watermark_blocks")
                ),
                reserved_blocks=_nonnegative_int(
                    "reserved_blocks", att_row.get("reserved_blocks")
                ),
                available_blocks=int(att_row.get("available_blocks", 0)),
                free_blocks_before=_nonnegative_int(
                    "free_blocks_before", att_row.get("free_blocks_before")
                ),
                free_blocks_after=_nonnegative_int(
                    "free_blocks_after", out_row.get("free_blocks_after")
                ),
                outcome=outcome,
                consequence=consequence,
                preceding_refused_attempt_id=(
                    _positive_int("preceding_refused_attempt_id", prec_raw)
                    if prec_raw is not None
                    else None
                ),
                retry_attempt_id=info["retry_attempt_id"],
                reserve_operation_id=info["reserve_op"],
                allocate_operation_id=info["allocate_op"],
                evict_operation_ids=tuple(info["evict_ops"]),
                touch_operation_ids=tuple(info["touch_ops"]),
                hash_commit_operation_ids=tuple(info["hash_ops"]),
                preempted_request_id=info["preempted_req"],
                preemption_operation_id=info["preemption_op"],
                preemption_release_operation_ids=tuple(
                    info["preemption_release_ops"]
                ),
            )
        )

    return VllmKvProjection(
        geometry=geometry,
        operations=tuple(operations),
        source_event_count=source_event_count,
        schema=VLLM_KV_PROJECTION_SCHEMA_V2,
        usable_blocks=usable_blocks,
        reserve_decisions=tuple(decisions),
        pool_snapshots=tuple(pool_snapshots),
    )


def _validate_pool_touch_row(
    row: Mapping[str, Any],
    geometry: VllmKvGeometry,
    *,
    row_index: int,
) -> tuple[tuple[str, ...], int, tuple[int, ...], tuple[int, ...]]:
    blocks = _blocks(row, row_index=row_index)
    if not blocks:
        raise ValueError(f"sidecar row {row_index} pool-touch has no blocks")
    tokens = _event_tokens(row, blocks, geometry, kind="pool-touch", row_index=row_index)
    refs_before = _int_list(
        row, "ref_counts_before", expected_len=len(blocks), row_index=row_index
    )
    refs_after = _int_list(
        row, "ref_counts_after", expected_len=len(blocks), row_index=row_index
    )
    hashes_before = _bool_list(
        row, "hashes_before", expected_len=len(blocks), row_index=row_index
    )
    hashes_after = _bool_list(
        row, "hashes_after", expected_len=len(blocks), row_index=row_index
    )
    for idx, (rb, ra, hb, ha) in enumerate(
        zip(refs_before, refs_after, hashes_before, hashes_after, strict=True)
    ):
        if ra != rb + 1:
            raise ValueError(
                f"sidecar row {row_index} block {blocks[idx]} invalid touch "
                f"ref transition {rb} -> {ra}"
            )
        if not hb or not ha:
            raise ValueError(
                f"sidecar row {row_index} block {blocks[idx]} touched without cached hash"
            )
    return blocks, tokens, refs_before, refs_after


@dataclass
class _V3Progress:
    """What the projection of a sidecar has to remember when more rows will follow."""

    #: the position of the next row in the sidecar
    next_row: int = 0
    usable_blocks: int | None = None
    epoch: int = 0
    #: the last attempt and the last model step that were seen
    attempt_id: int = 0
    runner_epoch: int | None = None
    #: per request the token after the ones that have a block
    next_token: dict[str, int] = field(default_factory=dict)
    #: per scheduler pass its writes, until the model step that did them was seen
    open_writes: dict[int, list[tuple[str, int, int]]] = field(default_factory=dict)


def _normalize_vllm_kv_events_v3(
    normalized: tuple[Mapping[str, Any], ...],
    geometry: VllmKvGeometry,
    progress: _V3Progress | None = None,
) -> VllmKvProjection:
    """Project a whole v3 sidecar, or its next rows if ``progress`` says what came before.

    Those next rows must hold whole scheduler passes, since an attempt to reserve blocks is
    projected with its outcome. ``progress`` changes only if all of them are accepted.
    """

    more_follows = progress is not None
    progress = _V3Progress() if progress is None else progress
    first_row = progress.next_row
    for row_index, row in enumerate(normalized, first_row):
        if row.get("schema") != ORACLE_OBSERVATION_SCHEMA_V3:
            raise ValueError(
                f"sidecar row {row_index} mixes schema {row.get('schema')!r} into v3 stream"
            )
        kind = row.get("kind")
        if kind not in _V3_KNOWN_KINDS:
            raise ValueError(
                f"sidecar row {row_index} has unknown v3 event kind {kind!r}"
            )

    if progress.usable_blocks is None:
        manager = _qualify_manager(normalized, geometry)
        usable_blocks_raw = manager.get("usable_blocks")
        usable_blocks = (
            _positive_int("usable_blocks", usable_blocks_raw)
            if usable_blocks_raw is not None
            else geometry.capacity_blocks
        )
        if usable_blocks > geometry.capacity_blocks:
            raise ValueError("usable_blocks cannot exceed configured capacity_blocks")
    elif any(row.get("kind") == "kv-manager-qualified" for row in normalized):
        raise ValueError("a second KV manager started in the middle of a projection")
    else:
        usable_blocks = progress.usable_blocks

    mapping = _request_mapping(normalized)
    if mapping and more_follows:
        raise ValueError(
            "a request-mapping gives requests other names than the engine's, which a "
            "projection of a running engine cannot use"
        )

    attempts_by_id: dict[int, dict[str, Any]] = {}
    outcomes_by_id: dict[int, dict[str, Any]] = {}
    admitted_write_by_epoch_req: dict[tuple[int, str], int] = {}
    preempted_after_admit: set[int] = set()
    runner_steps: list[dict[str, Any]] = []
    runner_by_epoch: dict[int, dict[str, Any]] = {}
    last_epoch = progress.epoch

    for row_index, row in enumerate(normalized, first_row):
        kind = row.get("kind")
        if kind in (_V3_EVENT_KINDS | {"pool-step-snapshot", "runner-kv-step"}):
            epoch = _nonnegative_int("allocation_epoch", row.get("allocation_epoch"))
            if epoch < last_epoch:
                raise ValueError(
                    f"sidecar row {row_index} allocation_epoch {epoch} decreased below {last_epoch}"
                )
            last_epoch = epoch

        if kind == "reserve-attempt":
            attempt_id = _positive_int("attempt_id", row.get("attempt_id"))
            if attempt_id in attempts_by_id or attempt_id <= progress.attempt_id:
                raise ValueError(f"duplicate reserve attempt_id {attempt_id}")
            attempts_by_id[attempt_id] = {
                "row_index": row_index,
                "row": row,
                "evict_ops": [],
                "touch_ops": [],
                "hash_ops": [],
                "reserve_op": None,
                "allocate_op": None,
                "allocated_count_seen": 0,
                "preempted_req": None,
                "preemption_op": None,
                "preemption_release_ops": [],
                "retry_attempt_id": None,
                "pool_touch": None,
                "slot_write": None,
            }
        elif kind == "reserve-outcome":
            attempt_id = _positive_int("attempt_id", row.get("attempt_id"))
            if attempt_id not in attempts_by_id:
                raise ValueError(
                    f"reserve-outcome at row {row_index} cites unknown attempt_id {attempt_id}"
                )
            if attempt_id in outcomes_by_id:
                raise ValueError(f"duplicate reserve-outcome for attempt_id {attempt_id}")
            outcomes_by_id[attempt_id] = {"row_index": row_index, "row": row}
        elif kind == "pool-touch":
            attempt_id = _positive_int("attempt_id", row.get("attempt_id"))
            if attempt_id not in attempts_by_id:
                raise ValueError(
                    f"pool-touch at row {row_index} cites unknown attempt_id {attempt_id}"
                )
            if attempts_by_id[attempt_id]["pool_touch"] is not None:
                raise ValueError(
                    f"duplicate pool-touch for attempt_id {attempt_id}"
                )
            attempts_by_id[attempt_id]["pool_touch"] = (row_index, row)
        elif kind == "slot-write":
            attempt_id = _positive_int("attempt_id", row.get("attempt_id"))
            if attempt_id not in attempts_by_id:
                raise ValueError(
                    f"slot-write at row {row_index} cites unknown attempt_id {attempt_id}"
                )
            if attempts_by_id[attempt_id]["slot_write"] is not None:
                raise ValueError(
                    f"duplicate slot-write for attempt_id {attempt_id}"
                )
            req_logical = _logical_request_id(row, mapping, row_index=row_index)
            epoch_val = _nonnegative_int("allocation_epoch", row.get("allocation_epoch"))
            attempts_by_id[attempt_id]["slot_write"] = (row_index, row)
            admitted_write_by_epoch_req[(epoch_val, req_logical)] = attempt_id
        elif kind == "preemption":
            req_logical = _logical_request_id(row, mapping, row_index=row_index)
            epoch_val = _nonnegative_int("allocation_epoch", row.get("allocation_epoch"))
            prior_att = admitted_write_by_epoch_req.pop((epoch_val, req_logical), None)
            if prior_att is not None:
                preempted_after_admit.add(prior_att)
        elif kind == "runner-kv-step":
            epoch_val = _nonnegative_int("allocation_epoch", row.get("allocation_epoch"))
            if epoch_val in runner_by_epoch or epoch_val == progress.runner_epoch:
                raise ValueError(
                    f"duplicate runner-kv-step for allocation_epoch {epoch_val}"
                )
            num_layers = _positive_int("num_layers", row.get("num_layers"))
            per_layer_bytes = _positive_int(
                "per_layer_token_kv_bytes", row.get("per_layer_token_kv_bytes")
            )
            agg_bytes = _positive_int(
                "aggregate_token_kv_bytes", row.get("aggregate_token_kv_bytes")
            )
            step_idx = _nonnegative_int("step_index", row.get("step_index"))
            if (
                num_layers != geometry.num_layers
                or per_layer_bytes * num_layers != geometry.bytes_per_token
                or agg_bytes != geometry.bytes_per_token
            ):
                raise ValueError(
                    f"runner-kv-step at row {row_index} geometry ({num_layers} layers, "
                    f"{agg_bytes} B/token) disagrees with pinned KV geometry "
                    f"({geometry.num_layers} layers, {geometry.bytes_per_token} B/token)"
                )
            raw_sched = row.get("scheduled")
            if not isinstance(raw_sched, list):
                raise TypeError(f"runner-kv-step at row {row_index} scheduled must be a list")
            mapped_sched: list[dict[str, Any]] = []
            for entry in raw_sched:
                if not isinstance(entry, Mapping):
                    raise TypeError(
                        f"runner-kv-step at row {row_index} scheduled entries must be objects"
                    )
                req_id = _logical_request_id(entry, mapping, row_index=row_index)
                num_new = _positive_int("num_new_tokens", entry.get("num_new_tokens"))
                ctx_len = _positive_int("context_length", entry.get("context_length"))
                num_cached = _nonnegative_int(
                    "num_cached_tokens", entry.get("num_cached_tokens")
                )
                write_bytes = _positive_int("write_bytes", entry.get("write_bytes"))
                if write_bytes != num_new * geometry.bytes_per_token:
                    raise ValueError(
                        f"runner-kv-step at row {row_index} request {req_id!r} "
                        f"write_bytes={write_bytes} disagrees with "
                        f"{num_new} * {geometry.bytes_per_token}"
                    )
                mapped_sched.append(
                    {
                        "context_length": ctx_len,
                        "num_cached_tokens": num_cached,
                        "num_new_tokens": num_new,
                        "phase": _text("phase", entry.get("phase")),
                        "request_id": req_id,
                        "write_bytes": write_bytes,
                    }
                )
            step_record = {
                "aggregate_token_kv_bytes": agg_bytes,
                "allocation_epoch": epoch_val,
                "num_layers": num_layers,
                "per_layer_token_kv_bytes": per_layer_bytes,
                "row_index": row_index,
                "scheduled": mapped_sched,
                "step_index": step_idx,
            }
            runner_steps.append(step_record)
            runner_by_epoch[epoch_val] = step_record

    if set(attempts_by_id) != set(outcomes_by_id):
        missing = sorted(set(attempts_by_id) - set(outcomes_by_id))
        raise ValueError(f"reserve-attempt rows missing reserve-outcome: {missing}")

    surviving_writes_by_epoch = {
        epoch_val: list(writes) for epoch_val, writes in progress.open_writes.items()
    }
    for attempt_id in sorted(attempts_by_id):
        info = attempts_by_id[attempt_id]
        att_row = info["row"]
        out_row = outcomes_by_id[attempt_id]["row"]
        corr = _text("correlation_id", att_row.get("correlation_id"))
        if out_row.get("correlation_id") != corr:
            raise ValueError(
                f"attempt {attempt_id} correlation_id mismatch between attempt and outcome"
            )
        if out_row.get("request_id") != att_row.get("request_id"):
            raise ValueError(
                f"attempt {attempt_id} request_id mismatch between attempt and outcome"
            )
        outcome = _text("outcome", out_row.get("outcome"))
        if outcome not in {"admitted", "refused"}:
            raise ValueError(f"attempt {attempt_id} invalid outcome {outcome!r}")
        alloc_ids = out_row.get("allocated_block_ids")
        if not isinstance(alloc_ids, list):
            raise TypeError(f"attempt {attempt_id} allocated_block_ids must be a list")
        new_needed = _nonnegative_int(
            "new_blocks_needed", att_row.get("new_blocks_needed")
        )
        req_blocks = _nonnegative_int("required_blocks", att_row.get("required_blocks"))
        avail_blocks = int(att_row.get("available_blocks", 0))
        if outcome == "admitted":
            if len(alloc_ids) != new_needed:
                raise ValueError(
                    f"admitted attempt {attempt_id} new_blocks_needed={new_needed} "
                    f"disagrees with {len(alloc_ids)} allocated blocks"
                )
        else:
            if alloc_ids:
                raise ValueError(
                    f"refused attempt {attempt_id} unexpectedly carries allocated blocks"
                )
            if info["slot_write"] is not None:
                raise ValueError(
                    f"refused attempt {attempt_id} unexpectedly carries slot-write"
                )
            if req_blocks <= avail_blocks:
                raise ValueError(
                    f"refused attempt {attempt_id} has required_blocks={req_blocks} "
                    f"<= available_blocks={avail_blocks}"
                )
        preceding = att_row.get("preceding_refused_attempt_id")
        if preceding is not None:
            prec_id = _positive_int("preceding_refused_attempt_id", preceding)
            if prec_id not in attempts_by_id or prec_id >= attempt_id:
                raise ValueError(
                    f"attempt {attempt_id} cites invalid preceding_refused_attempt_id {prec_id}"
                )
            if outcomes_by_id[prec_id]["row"].get("outcome") != "refused":
                raise ValueError(
                    f"attempt {attempt_id} cites non-refused preceding attempt {prec_id}"
                )
            if attempts_by_id[prec_id]["retry_attempt_id"] is None:
                attempts_by_id[prec_id]["retry_attempt_id"] = attempt_id

        if info["slot_write"] is not None and attempt_id not in preempted_after_admit:
            sw_idx, sw_row = info["slot_write"]
            sw_req = _logical_request_id(sw_row, mapping, row_index=sw_idx)
            sw_epoch = _nonnegative_int(
                "allocation_epoch", sw_row.get("allocation_epoch")
            )
            sw_new = _positive_int("num_new_tokens", sw_row.get("num_new_tokens"))
            sw_end = _positive_int("token_end", sw_row.get("token_end"))
            surviving_writes_by_epoch.setdefault(sw_epoch, []).append(
                (sw_req, sw_new, sw_end)
            )

    if runner_steps:
        all_epochs = sorted(set(surviving_writes_by_epoch) | set(runner_by_epoch))
        if more_follows:
            # the model step of the last pass is still to come
            all_epochs = [item for item in all_epochs if item <= max(runner_by_epoch)]
        for epoch_val in all_epochs:
            expected_writes = surviving_writes_by_epoch.pop(epoch_val, [])
            runner_step = runner_by_epoch.get(epoch_val)
            actual_writes = (
                [
                    (
                        entry["request_id"],
                        entry["num_new_tokens"],
                        entry["context_length"],
                    )
                    for entry in runner_step["scheduled"]
                ]
                if runner_step is not None
                else []
            )
            if expected_writes != actual_writes:
                raise ValueError(
                    f"allocation_epoch {epoch_val} slot-write schedule {expected_writes} "
                    f"disagrees with runner-kv-step schedule {actual_writes}"
                )
    if more_follows and len(surviving_writes_by_epoch) > 1:
        raise ValueError(
            f"allocation_epochs {sorted(surviving_writes_by_epoch)} have slot-writes, but no "
            "runner-kv-step followed them"
        )

    next_token = dict(progress.next_token)
    operations: list[VllmKvOperation] = []
    pool_snapshots: list[dict[str, Any]] = []
    source_event_count = 0

    def append_op(
        row_index: int,
        suffix: str,
        action: KvCacheAction,
        *,
        request_id: str | None = None,
        block_ids: tuple[str, ...] = (),
        token_start: int | None = None,
        token_end: int | None = None,
        placement_epoch: int,
        reference_count: int | None = None,
        cause: str | None = None,
        correlation_id: str | None = None,
    ) -> str:
        operation_id = f"vllm-kv-{row_index:06d}-{suffix}"
        operations.append(
            (
                operation_id,
                KvCacheWork(
                    action=action,
                    pool_id=geometry.pool_id,
                    request_id=request_id,
                    block_ids=block_ids,
                    token_start=token_start,
                    token_end=token_end,
                    dtype=geometry.dtype,
                    byte_count=0,
                    placement_epoch=placement_epoch,
                    reference_count=reference_count,
                    cause=cause,
                    correlation_id=correlation_id,
                ),
            )
        )
        return operation_id

    for row_index, row in enumerate(normalized, first_row):
        kind = row.get("kind")
        if kind == "pool-step-snapshot":
            snap = row.get("pool_snapshot")
            if isinstance(snap, Mapping):
                pool_snapshots.append(
                    {
                        "allocation_epoch": int(row["allocation_epoch"]),
                        "kind": "step",
                        "row_index": row_index,
                        **{str(k): int(v) for k, v in snap.items()},
                    }
                )
            continue
        if kind not in _V3_EVENT_KINDS:
            continue
        source_event_count += 1
        epoch = _nonnegative_int("allocation_epoch", row.get("allocation_epoch"))

        if kind == "prefix-hit":
            blocks = _blocks(row, row_index=row_index)
            _event_tokens(row, blocks, geometry, kind=kind, row_index=row_index)
            continue

        if kind == "reserve-attempt":
            attempt_id = _positive_int("attempt_id", row.get("attempt_id"))
            info = attempts_by_id[attempt_id]
            out_row = outcomes_by_id[attempt_id]["row"]
            request_id = _logical_request_id(row, mapping, row_index=row_index)
            corr = _text("correlation_id", row.get("correlation_id"))
            new_needed = _nonnegative_int(
                "new_blocks_needed", row.get("new_blocks_needed")
            )
            if (
                out_row.get("outcome") == "admitted"
                and attempt_id not in preempted_after_admit
            ):
                if info["pool_touch"] is not None:
                    touch_row_idx, touch_row = info["pool_touch"]
                    touch_blocks, touch_tokens, touch_refs_before, _ = (
                        _validate_pool_touch_row(
                            touch_row, geometry, row_index=touch_row_idx
                        )
                    )
                    bind_ref = (
                        touch_refs_before[0]
                        if len(set(touch_refs_before)) == 1
                        else None
                    )
                    bind_id = append_op(
                        touch_row_idx,
                        "bind-prefix",
                        KvCacheAction.BIND_PREFIX,
                        request_id=request_id,
                        block_ids=touch_blocks,
                        token_start=0,
                        token_end=touch_tokens,
                        placement_epoch=epoch,
                        reference_count=bind_ref,
                        correlation_id=corr,
                    )
                    info["touch_ops"].append(bind_id)
                if new_needed > 0:
                    prefix_tokens = _nonnegative_int(
                        "num_new_computed_tokens", row.get("num_new_computed_tokens")
                    )
                    start_tok = max(next_token.get(request_id, 0), prefix_tokens)
                    end_tok = start_tok + new_needed * geometry.block_tokens
                    op_id = append_op(
                        row_index,
                        "reserve",
                        KvCacheAction.RESERVE,
                        request_id=request_id,
                        token_start=start_tok,
                        token_end=end_tok,
                        placement_epoch=epoch,
                        correlation_id=corr,
                    )
                    info["reserve_op"] = op_id
            continue

        if kind == "reserve-outcome":
            snap = row.get("pool_snapshot")
            if isinstance(snap, Mapping):
                pool_snapshots.append(
                    {
                        "allocation_epoch": epoch,
                        "attempt_id": int(row["attempt_id"]),
                        "kind": "reserve-outcome",
                        "row_index": row_index,
                        **{str(k): int(v) for k, v in snap.items()},
                    }
                )
            continue

        if kind == "pool-touch":
            blocks, tokens, refs_before, refs_after = _validate_pool_touch_row(
                row, geometry, row_index=row_index
            )
            request_id = _logical_request_id(row, mapping, row_index=row_index)
            corr = _text("correlation_id", row.get("correlation_id"))
            attempt_id = _positive_int("attempt_id", row.get("attempt_id"))
            if attempt_id in preempted_after_admit:
                continue

            runs: list[tuple[KvCacheAction, int, list[str]]] = []
            for blk_id, rb, ra in zip(blocks, refs_before, refs_after, strict=True):
                action = KvCacheAction.TOUCH if rb == 0 else KvCacheAction.RETAIN
                if runs and runs[-1][0] is action and runs[-1][1] == ra:
                    runs[-1][2].append(blk_id)
                else:
                    runs.append((action, ra, [blk_id]))

            for run_idx, (action, ra, run_blocks) in enumerate(runs):
                suffix = (
                    f"{action.value}"
                    if len(runs) == 1
                    else f"{action.value}-{run_idx}"
                )
                op_id = append_op(
                    row_index,
                    suffix,
                    action,
                    request_id=request_id,
                    block_ids=tuple(run_blocks),
                    token_start=0,
                    token_end=len(run_blocks) * geometry.block_tokens,
                    placement_epoch=epoch,
                    reference_count=ra,
                    correlation_id=corr,
                )
                attempts_by_id[attempt_id]["touch_ops"].append(op_id)
            next_token[request_id] = max(next_token.get(request_id, 0), tokens)
            continue

        if kind == "eviction":
            blocks = _blocks(row, row_index=row_index)
            if not blocks:
                raise ValueError(f"sidecar row {row_index} eviction has no block")
            tokens = _event_tokens(
                row, blocks, geometry, kind=kind, row_index=row_index
            )
            cause = _text("reason", row.get("reason"))
            refs_before = _int_list(
                row, "ref_counts_before", expected_len=len(blocks), row_index=row_index
            )
            refs_after = _int_list(
                row, "ref_counts_after", expected_len=len(blocks), row_index=row_index
            )
            hashes_before = _bool_list(
                row, "hashes_before", expected_len=len(blocks), row_index=row_index
            )
            hashes_after = _bool_list(
                row, "hashes_after", expected_len=len(blocks), row_index=row_index
            )
            if any(
                rb != 0 or ra != 0
                for rb, ra in zip(refs_before, refs_after, strict=True)
            ):
                raise ValueError(
                    f"sidecar row {row_index} eviction observed nonzero reference count"
                )
            if any(
                not hb or ha
                for hb, ha in zip(hashes_before, hashes_after, strict=True)
            ):
                raise ValueError(
                    f"sidecar row {row_index} eviction did not transition hashed -> unhashed"
                )
            attempt_raw = row.get("attempt_id")
            corr_raw = row.get("correlation_id")
            corr = _text("correlation_id", corr_raw) if corr_raw is not None else None
            op_id = append_op(
                row_index,
                "evict",
                KvCacheAction.EVICT,
                block_ids=blocks,
                token_start=0,
                token_end=tokens,
                placement_epoch=epoch,
                reference_count=0,
                cause=cause,
                correlation_id=corr,
            )
            if attempt_raw is not None:
                attempt_id = _positive_int("attempt_id", attempt_raw)
                if attempt_id not in attempts_by_id:
                    raise ValueError(
                        f"eviction at row {row_index} cites unknown attempt_id {attempt_id}"
                    )
                attempts_by_id[attempt_id]["evict_ops"].append(op_id)
            continue

        if kind == "allocation":
            blocks = _blocks(row, row_index=row_index)
            if not blocks:
                raise ValueError(f"sidecar row {row_index} allocation has no block")
            tokens = _event_tokens(
                row, blocks, geometry, kind=kind, row_index=row_index
            )
            request_id = _logical_request_id(row, mapping, row_index=row_index)
            attempt_id = _positive_int("attempt_id", row.get("attempt_id"))
            if attempt_id not in attempts_by_id:
                raise ValueError(
                    f"allocation at row {row_index} cites unknown attempt_id {attempt_id}"
                )
            corr = _text("correlation_id", row.get("correlation_id"))
            refs_before = _int_list(
                row, "ref_counts_before", expected_len=len(blocks), row_index=row_index
            )
            refs_after = _int_list(
                row, "ref_counts_after", expected_len=len(blocks), row_index=row_index
            )
            if any(
                rb != 0 or ra != 1
                for rb, ra in zip(refs_before, refs_after, strict=True)
            ):
                raise ValueError(
                    f"sidecar row {row_index} allocation did not transition ref 0 -> 1"
                )
            info = attempts_by_id[attempt_id]
            info["allocated_count_seen"] += len(blocks)
            if attempt_id in preempted_after_admit:
                continue
            token_start = next_token.get(request_id, 0)
            token_end = token_start + tokens
            op_id = append_op(
                row_index,
                "allocate",
                KvCacheAction.ALLOCATE,
                request_id=request_id,
                block_ids=blocks,
                token_start=token_start,
                token_end=token_end,
                placement_epoch=epoch,
                reference_count=1,
                correlation_id=corr,
            )
            next_token[request_id] = token_end
            info["allocate_op"] = op_id
            continue

        if kind == "hash-commit":
            blocks = _blocks(row, row_index=row_index)
            if not blocks:
                raise ValueError(f"sidecar row {row_index} hash-commit has no block")
            tokens = _event_tokens(
                row, blocks, geometry, kind=kind, row_index=row_index
            )
            refs_after = _int_list(
                row, "ref_counts_after", expected_len=len(blocks), row_index=row_index
            )
            hashes_after = _bool_list(
                row, "hashes_after", expected_len=len(blocks), row_index=row_index
            )
            if any(
                not ha or ra < 1
                for ra, ha in zip(refs_after, hashes_after, strict=True)
            ):
                raise ValueError(
                    f"sidecar row {row_index} hash-commit requires live hashed blocks"
                )
            token_start = _nonnegative_int("token_start", row.get("token_start"))
            token_end = _positive_int("token_end", row.get("token_end"))
            if token_end - token_start != tokens:
                raise ValueError(
                    f"sidecar row {row_index} hash-commit span [{token_start}, {token_end}) "
                    f"disagrees with {tokens} tokens"
                )
            continue

        if kind == "slot-write":
            blocks = _blocks(row, row_index=row_index)
            if not blocks:
                raise ValueError(f"sidecar row {row_index} slot-write has no blocks")
            request_id = _logical_request_id(row, mapping, row_index=row_index)
            attempt_id = _positive_int("attempt_id", row.get("attempt_id"))
            corr = _text("correlation_id", row.get("correlation_id"))
            token_start = _nonnegative_int("token_start", row.get("token_start"))
            token_end = _positive_int("token_end", row.get("token_end"))
            num_new = _positive_int("num_new_tokens", row.get("num_new_tokens"))
            tok_cnt = _positive_int("token_count", row.get("token_count"))
            if (
                token_end <= token_start
                or (token_end - token_start) != num_new
                or tok_cnt != num_new
            ):
                raise ValueError(
                    f"sidecar row {row_index} slot-write interval [{token_start}, {token_end}) "
                    f"disagrees with num_new_tokens={num_new} / token_count={tok_cnt}"
                )
            if token_end > len(blocks) * geometry.block_tokens:
                raise ValueError(
                    f"sidecar row {row_index} slot-write token_end={token_end} exceeds "
                    f"{len(blocks)} active blocks of {geometry.block_tokens} tokens"
                )
            refs_after = _int_list(
                row, "ref_counts_after", expected_len=len(blocks), row_index=row_index
            )
            _bool_list(
                row, "hashes_after", expected_len=len(blocks), row_index=row_index
            )
            if any(ra < 1 for ra in refs_after):
                raise ValueError(
                    f"sidecar row {row_index} slot-write observed unowned block in {refs_after}"
                )
            if attempt_id in preempted_after_admit:
                continue
            write_ref = refs_after[0] if len(set(refs_after)) == 1 else None
            op_id = append_op(
                row_index,
                "slot-write",
                KvCacheAction.WRITE,
                request_id=request_id,
                block_ids=blocks,
                token_start=token_start,
                token_end=token_end,
                placement_epoch=epoch,
                reference_count=write_ref,
                cause="scheduled-slot-write",
                correlation_id=corr,
            )
            attempts_by_id[attempt_id]["hash_ops"].append(op_id)
            continue

        if kind == "release":
            blocks = _blocks(row, row_index=row_index)
            if not blocks:
                raise ValueError(f"sidecar row {row_index} release has no block")
            _event_tokens(row, blocks, geometry, kind=kind, row_index=row_index)
            request_id = _logical_request_id(row, mapping, row_index=row_index)
            corr = _text("correlation_id", row.get("correlation_id"))
            release_cause = _text("release_cause", row.get("release_cause"))
            refs_before = _int_list(
                row, "ref_counts_before", expected_len=len(blocks), row_index=row_index
            )
            refs_after = _int_list(
                row, "ref_counts_after", expected_len=len(blocks), row_index=row_index
            )
            retained_flags = _bool_list(
                row, "retained_in_cache", expected_len=len(blocks), row_index=row_index
            )
            for idx, (rb, ra) in enumerate(zip(refs_before, refs_after, strict=True)):
                if rb < 1 or ra != rb - 1:
                    raise ValueError(
                        f"sidecar row {row_index} block {blocks[idx]} invalid release "
                        f"ref transition {rb} -> {ra}"
                    )

            trigger_raw = row.get("trigger_attempt_id")
            trigger_id = (
                _positive_int("trigger_attempt_id", trigger_raw)
                if trigger_raw is not None
                else None
            )
            if trigger_id is not None and trigger_id not in attempts_by_id:
                raise ValueError(
                    f"release at row {row_index} cites unknown trigger_attempt_id {trigger_id}"
                )

            # Group RELEASE solely by homogeneous post-release reference_count
            # so mixed cached + unhashed single-owner releases emit one RELEASE
            # covering all released blocks followed by FREE on unhashed blocks.
            runs_rel_v3: list[tuple[int, list[tuple[str, bool]]]] = []
            for blk_id, ra, ret_flag in zip(
                blocks, refs_after, retained_flags, strict=True
            ):
                if runs_rel_v3 and runs_rel_v3[-1][0] == ra:
                    runs_rel_v3[-1][1].append((blk_id, ret_flag))
                else:
                    runs_rel_v3.append((ra, [(blk_id, ret_flag)]))

            for run_idx, (ra, entries) in enumerate(runs_rel_v3):
                run_blocks = tuple(blk_id for blk_id, _ in entries)
                rel_suffix = (
                    "release" if len(runs_rel_v3) == 1 else f"release-{run_idx}"
                )
                span_tokens = len(run_blocks) * geometry.block_tokens
                rel_op_id = append_op(
                    row_index,
                    rel_suffix,
                    KvCacheAction.RELEASE,
                    request_id=request_id,
                    block_ids=run_blocks,
                    token_start=0,
                    token_end=span_tokens,
                    placement_epoch=epoch,
                    reference_count=ra,
                    cause=release_cause,
                    correlation_id=corr,
                )
                if trigger_id is not None:
                    attempts_by_id[trigger_id]["preemption_release_ops"].append(
                        rel_op_id
                    )
                discarded = tuple(
                    blk_id for blk_id, ret_flag in entries if ra == 0 and not ret_flag
                )
                if discarded:
                    free_suffix = (
                        "free" if len(runs_rel_v3) == 1 else f"free-{run_idx}"
                    )
                    append_op(
                        row_index,
                        free_suffix,
                        KvCacheAction.FREE,
                        request_id=request_id,
                        block_ids=discarded,
                        token_start=0,
                        token_end=len(discarded) * geometry.block_tokens,
                        placement_epoch=epoch,
                        reference_count=0,
                        cause="unhashed-block-discard",
                        correlation_id=corr,
                    )

            next_token.pop(request_id, None)
            snap = row.get("pool_snapshot")
            if isinstance(snap, Mapping):
                pool_snapshots.append(
                    {
                        "allocation_epoch": epoch,
                        "kind": "release",
                        "request_id": request_id,
                        "row_index": row_index,
                        **{str(k): int(v) for k, v in snap.items()},
                    }
                )
            continue

        if kind == "preemption":
            blocks = _blocks(row, row_index=row_index)
            tokens = _event_tokens(
                row, blocks, geometry, kind=kind, row_index=row_index
            )
            request_id = _logical_request_id(row, mapping, row_index=row_index)
            cause = _text("reason", row.get("reason"))
            corr = _text("correlation_id", row.get("correlation_id"))
            recomputed_raw = row.get("recomputed_tokens")
            recomputed = (
                _nonnegative_int("recomputed_tokens", recomputed_raw)
                if recomputed_raw is not None
                else tokens
            )
            effective_recompute = recomputed if recomputed > 0 else tokens

            trigger_raw = row.get("trigger_attempt_id")
            if trigger_raw is None:
                raise ValueError(
                    f"preemption at row {row_index} is missing trigger_attempt_id"
                )
            trigger_id = _positive_int("trigger_attempt_id", trigger_raw)
            if trigger_id not in attempts_by_id:
                raise ValueError(
                    f"preemption at row {row_index} cites unknown trigger_attempt_id {trigger_id}"
                )
            if outcomes_by_id[trigger_id]["row"].get("outcome") != "refused":
                raise ValueError(
                    f"preemption at row {row_index} cites admitted attempt {trigger_id}"
                )
            trig_info = attempts_by_id[trigger_id]
            if trig_info["preemption_op"] is not None:
                raise ValueError(
                    f"refused attempt {trigger_id} is claimed by multiple preemptions"
                )
            if trig_info["row"].get("correlation_id") != corr:
                raise ValueError(
                    f"preemption at row {row_index} correlation_id disagrees with trigger attempt {trigger_id}"
                )

            recomp_op_id = append_op(
                row_index,
                "recompute",
                KvCacheAction.RECOMPUTE,
                request_id=request_id,
                token_start=0 if effective_recompute else None,
                token_end=effective_recompute or None,
                placement_epoch=epoch,
                cause=cause,
                correlation_id=corr,
            )
            trig_info["preempted_req"] = request_id
            trig_info["preemption_op"] = recomp_op_id
            next_token[request_id] = 0

    decisions: list[VllmKvReserveDecision] = []
    for attempt_id in sorted(attempts_by_id):
        info = attempts_by_id[attempt_id]
        att_row = info["row"]
        out_row = outcomes_by_id[attempt_id]["row"]
        req_logical = _logical_request_id(
            att_row, mapping, row_index=info["row_index"]
        )
        outcome = _text("outcome", out_row.get("outcome"))
        new_needed = _nonnegative_int(
            "new_blocks_needed", att_row.get("new_blocks_needed")
        )
        if outcome == "admitted":
            if info["allocated_count_seen"] != new_needed:
                raise ValueError(
                    f"admitted attempt {attempt_id} observed {info['allocated_count_seen']} "
                    f"allocated blocks against new_blocks_needed={new_needed}"
                )
            consequence = "allocated" if new_needed > 0 else "in-place-slot"
        else:
            if info["preemption_op"] is not None:
                consequence = "preempted-running"
            else:
                req_status = _text("request_status", att_row.get("request_status"))
                consequence = (
                    "running-exhausted"
                    if req_status == "RUNNING"
                    else "deferred-waiting"
                )

        prec_raw = att_row.get("preceding_refused_attempt_id")
        decisions.append(
            VllmKvReserveDecision(
                attempt_id=attempt_id,
                attempt_index=_nonnegative_int(
                    "attempt_index", att_row.get("attempt_index")
                ),
                allocation_epoch=_nonnegative_int(
                    "allocation_epoch", att_row.get("allocation_epoch")
                ),
                correlation_id=_text("correlation_id", att_row.get("correlation_id")),
                request_id=req_logical,
                request_status=_text(
                    "request_status", att_row.get("request_status")
                ),
                stage=_text("stage", att_row.get("stage")),
                num_new_tokens=_nonnegative_int(
                    "num_new_tokens", att_row.get("num_new_tokens")
                ),
                num_new_computed_tokens=_nonnegative_int(
                    "num_new_computed_tokens",
                    att_row.get("num_new_computed_tokens"),
                ),
                required_blocks=_nonnegative_int(
                    "required_blocks", att_row.get("required_blocks")
                ),
                new_blocks_needed=new_needed,
                evictable_prefix_blocks=_nonnegative_int(
                    "evictable_prefix_blocks",
                    att_row.get("evictable_prefix_blocks"),
                ),
                watermark_blocks=_nonnegative_int(
                    "watermark_blocks", att_row.get("watermark_blocks")
                ),
                reserved_blocks=_nonnegative_int(
                    "reserved_blocks", att_row.get("reserved_blocks")
                ),
                available_blocks=int(att_row.get("available_blocks", 0)),
                free_blocks_before=_nonnegative_int(
                    "free_blocks_before", att_row.get("free_blocks_before")
                ),
                free_blocks_after=_nonnegative_int(
                    "free_blocks_after", out_row.get("free_blocks_after")
                ),
                outcome=outcome,
                consequence=consequence,
                preceding_refused_attempt_id=(
                    _positive_int("preceding_refused_attempt_id", prec_raw)
                    if prec_raw is not None
                    else None
                ),
                retry_attempt_id=info["retry_attempt_id"],
                reserve_operation_id=info["reserve_op"],
                allocate_operation_id=info["allocate_op"],
                evict_operation_ids=tuple(info["evict_ops"]),
                touch_operation_ids=tuple(info["touch_ops"]),
                hash_commit_operation_ids=tuple(info["hash_ops"]),
                preempted_request_id=info["preempted_req"],
                preemption_operation_id=info["preemption_op"],
                preemption_release_operation_ids=tuple(
                    info["preemption_release_ops"]
                ),
            )
        )

    projection = VllmKvProjection(
        geometry=geometry,
        operations=tuple(operations),
        source_event_count=source_event_count,
        schema=VLLM_KV_PROJECTION_SCHEMA_V3,
        usable_blocks=usable_blocks,
        reserve_decisions=tuple(decisions),
        pool_snapshots=tuple(pool_snapshots),
        runner_kv_steps=tuple(runner_steps),
    )
    progress.next_row = first_row + len(normalized)
    progress.usable_blocks = usable_blocks
    progress.epoch = last_epoch
    progress.attempt_id = max(attempts_by_id, default=progress.attempt_id)
    progress.runner_epoch = max(runner_by_epoch, default=progress.runner_epoch)
    progress.next_token = next_token
    progress.open_writes = surviving_writes_by_epoch
    return projection


class VllmKvStream:
    """Project a v3 sidecar while its engine is running.

    Each call takes the rows since the last one and returns their operations. They have the
    IDs and the order that :func:`normalize_vllm_kv_events` gives to the finished sidecar.
    """

    def __init__(self, geometry: VllmKvGeometry, *, first_row: int = 0) -> None:
        if not isinstance(geometry, VllmKvGeometry):
            raise TypeError("geometry must be a VllmKvGeometry")
        self.geometry = geometry
        self._progress = _V3Progress(next_row=_nonnegative_int("first_row", first_row))

    def feed(self, rows: Iterable[Mapping[str, Any]]) -> VllmKvProjection:
        """Project the next rows, which must hold whole scheduler passes."""

        return _normalize_vllm_kv_events_v3(tuple(rows), self.geometry, self._progress)


def normalize_vllm_kv_events(
    rows: Iterable[Mapping[str, Any]],
    geometry: VllmKvGeometry,
) -> VllmKvProjection:
    """Project one sidecar into ordered ``KvCacheWork`` operations.

    v1 sidecars keep the exact first-slice projection (no ``RESERVE``, forced
    ``TOUCH`` on prefix hits, forced ``FREE`` on releases, and ``None`` on
    ``reference_count`` / ``correlation_id``). v2 sidecars delegate to the
    native ownership and reserve-correlation normalizer. v3 sidecars extend v2
    with scheduled slot ``WRITE`` operations joined 1-to-1 against
    ``SimModelRunner`` ``runner-kv-step`` observations, ``BIND_PREFIX`` ordered
    ahead of ``RESERVE``, and homogeneous-ref ``RELEASE`` grouping.
    """

    if not isinstance(geometry, VllmKvGeometry):
        raise TypeError("geometry must be a VllmKvGeometry")
    normalized = tuple(rows)
    for row_index, row in enumerate(normalized):
        if not isinstance(row, Mapping):
            raise TypeError(f"sidecar row {row_index} must be an object")

    if normalized and normalized[0].get("schema") == ORACLE_OBSERVATION_SCHEMA_V3:
        return _normalize_vllm_kv_events_v3(normalized, geometry)

    if normalized and normalized[0].get("schema") == ORACLE_OBSERVATION_SCHEMA_V2:
        return _normalize_vllm_kv_events_v2(normalized, geometry)

    for row_index, row in enumerate(normalized):
        if row.get("schema") != ORACLE_OBSERVATION_SCHEMA:
            raise ValueError(
                f"sidecar row {row_index} has unsupported schema "
                f"{row.get('schema')!r}"
            )
        kind = row.get("kind")
        if kind not in _KNOWN_KINDS:
            raise ValueError(
                f"sidecar row {row_index} has unknown event kind {kind!r}; "
                "update the KV normalization bridge before replaying this sidecar"
            )

    _qualify_manager(normalized, geometry)
    mapping = _request_mapping(normalized)
    next_token: dict[str, int] = {}
    operations: list[VllmKvOperation] = []
    source_event_count = 0

    def append(
        row_index: int,
        suffix: str,
        action: KvCacheAction,
        *,
        request_id: str | None = None,
        block_ids: tuple[str, ...] = (),
        token_start: int | None = None,
        token_end: int | None = None,
        cause: str | None = None,
    ) -> None:
        operation_id = f"vllm-kv-{row_index:06d}-{suffix}"
        operations.append(
            (
                operation_id,
                KvCacheWork(
                    action=action,
                    pool_id=geometry.pool_id,
                    request_id=request_id,
                    block_ids=block_ids,
                    token_start=token_start,
                    token_end=token_end,
                    dtype=geometry.dtype,
                    placement_epoch=geometry.placement_epoch,
                    cause=cause,
                ),
            )
        )

    for row_index, row in enumerate(normalized):
        kind = row.get("kind")
        if kind not in _EVENT_KINDS:
            continue
        source_event_count += 1
        blocks = _blocks(row, row_index=row_index)
        tokens = _event_tokens(
            row, blocks, geometry, kind=kind, row_index=row_index
        )

        if kind == "eviction":
            if not blocks:
                raise ValueError(f"sidecar row {row_index} eviction has no block")
            cause = _text("reason", row.get("reason"))
            append(
                row_index,
                "evict",
                KvCacheAction.EVICT,
                block_ids=blocks,
                token_start=0,
                token_end=tokens,
                cause=cause,
            )
            continue

        request_id = _logical_request_id(
            row, mapping, row_index=row_index
        )
        if kind == "prefix-hit":
            if not blocks:
                if tokens != 0:
                    raise AssertionError("zero-block prefix hit carried tokens")
                continue
            append(
                row_index,
                "bind-prefix",
                KvCacheAction.BIND_PREFIX,
                request_id=request_id,
                block_ids=blocks,
                token_start=0,
                token_end=tokens,
            )
            append(
                row_index,
                "touch",
                KvCacheAction.TOUCH,
                request_id=request_id,
                block_ids=blocks,
                token_start=0,
                token_end=tokens,
            )
            next_token[request_id] = max(next_token.get(request_id, 0), tokens)
        elif kind == "allocation":
            if not blocks:
                raise ValueError(f"sidecar row {row_index} allocation has no block")
            token_start = next_token.get(request_id, 0)
            token_end = token_start + tokens
            append(
                row_index,
                "allocate",
                KvCacheAction.ALLOCATE,
                request_id=request_id,
                block_ids=blocks,
                token_start=token_start,
                token_end=token_end,
            )
            next_token[request_id] = token_end
        elif kind == "release":
            if not blocks:
                raise ValueError(f"sidecar row {row_index} release has no block")
            append(
                row_index,
                "release",
                KvCacheAction.RELEASE,
                request_id=request_id,
                block_ids=blocks,
                token_start=0,
                token_end=tokens,
            )
            append(
                row_index,
                "free",
                KvCacheAction.FREE,
                request_id=request_id,
                block_ids=blocks,
                token_start=0,
                token_end=tokens,
                cause="request-release",
            )
            next_token.pop(request_id, None)
        else:
            cause = _text("reason", row.get("reason"))
            append(
                row_index,
                "recompute",
                KvCacheAction.RECOMPUTE,
                request_id=request_id,
                token_start=0 if tokens else None,
                token_end=tokens or None,
                cause=cause,
            )
            next_token[request_id] = 0

    return VllmKvProjection(
        geometry=geometry,
        operations=tuple(operations),
        source_event_count=source_event_count,
    )


def read_vllm_kv_sidecar(
    path: str | Path,
    geometry: VllmKvGeometry,
) -> VllmKvProjection:
    """Read an append-only CPU-oracle JSONL sidecar and normalize it."""

    source = Path(path)
    rows: list[Mapping[str, Any]] = []
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source}:{line_number}: invalid JSON") from exc
            if not isinstance(value, Mapping):
                raise TypeError(f"{source}:{line_number}: sidecar row must be an object")
            rows.append(value)
    return normalize_vllm_kv_events(rows, geometry)


def vllm_kv_projection_to_json(projection: VllmKvProjection) -> dict[str, Any]:
    """Render a KV projection (preserving exact v1 keys on v1 projections)."""

    if not isinstance(projection, VllmKvProjection):
        raise TypeError("projection must be a VllmKvProjection")
    spec = projection.pool_spec
    pool_payload: dict[str, Any] = {
        "pool_id": spec.pool_id,
        "block_bytes": spec.block_bytes,
        "block_tokens": spec.block_tokens,
        "capacity_blocks": spec.capacity_blocks,
        "tier": spec.tier,
        "dtype": projection.geometry.dtype,
        "bytes_per_token": spec.bytes_per_token,
    }
    operations_payload = [
        {
            "operation_id": operation_id,
            "action": work.action.value,
            "pool_id": work.pool_id,
            "request_id": work.request_id,
            "block_ids": list(work.block_ids),
            "token_start": work.token_start,
            "token_end": work.token_end,
            "layer": work.layer,
            "dtype": work.dtype,
            "byte_count": work.byte_count,
            "placement_epoch": work.placement_epoch,
            "reference_count": work.reference_count,
            "cause": work.cause,
            "correlation_id": work.correlation_id,
        }
        for operation_id, work in projection.operations
    ]
    if projection.schema == VLLM_KV_PROJECTION_SCHEMA:
        return {
            "schema": VLLM_KV_PROJECTION_SCHEMA,
            "pool": pool_payload,
            "source_event_count": projection.source_event_count,
            "operations": operations_payload,
        }
    pool_payload["usable_blocks"] = projection.usable_blocks
    payload: dict[str, Any] = {
        "schema": projection.schema,
        "pool": pool_payload,
        "source_event_count": projection.source_event_count,
        "reserve_decisions": [
            decision.to_json() for decision in projection.reserve_decisions
        ],
        "pool_snapshots": [dict(snapshot) for snapshot in projection.pool_snapshots],
        "operations": operations_payload,
    }
    if projection.schema == VLLM_KV_PROJECTION_SCHEMA_V3:
        payload["runner_kv_steps"] = [
            dict(step) for step in projection.runner_kv_steps
        ]
    return payload
