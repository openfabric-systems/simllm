"""Paged-block KV pressure classification and preemption reconciliation (PLAY-9).

Stock vLLM allocates KV capacity in fixed-size blocks (``kv_page_size``) from a
``BlockPool`` that reserves ``reserved_null_blocks`` (one null block in vLLM v1)
and records refcounted ownership separately from zero-refcount cached-block
evictions:

- ``PREFIX_HIT`` reports each ``get_computed_blocks`` lookup. If a waiting
  request's subsequent ``allocate_slots`` call returns ``None`` (admission
  deferral), no blocks are pinned and the lookup repeats on a later step; when
  ``allocate_slots`` succeeds while the request holds zero live blocks (initial
  admission or post-preemption resume), the immediately preceding ``PREFIX_HIT``
  is committed alongside the newly allocated blocks.
- ``RequestOutput.num_cached_tokens`` (``framework_cached_tokens``) reports the
  committed prefix hit of the initial prefill only; post-preemption resume
  prefix hits appear only in the KV event ledger.
- ``RELEASE`` frees all currently pinned blocks of one request (on preemption or
  completion). ``EVICTION`` with ``request_id=None`` evicts an already-released
  cached block from the free pool and does not decrement active pinned blocks a
  second time.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any

from simllm.core._wire import (
    _array,
    _fields,
    _integer,
    _object,
    _optional_string,
    _string,
)
from simllm.preplay.framework_schema import (
    FRAMEWORK_PREPLAY_TRACE_SCHEMA,
    FrameworkPreplayTrace,
    KvEventKind,
    validate_framework_preplay_trace,
)

PRESSURE_RECONCILIATION_SCHEMA = "simllm-preplay-pressure-reconciliation-v1"


class PressureMechanism(str, Enum):
    """Classified KV contention mechanism for a request group at one capacity."""

    TRUE_SCHEDULER_RECOMPUTE = "true-scheduler-recompute"
    ADMISSION_DEFERRAL = "admission-deferral"
    UNCONTENDED = "uncontended"


class PressureDefectCode(str, Enum):
    """Contradictions between reported scheduler counters and the KV ledger."""

    PREEMPTION_COUNTER_MISMATCH = "preemption-counter-mismatch"
    INITIAL_PREFIX_HIT_MISMATCH = "initial-prefix-hit-mismatch"
    MISSING_ALLOCATION = "missing-allocation"
    UNEXPLAINED_BLOCK_SURPLUS = "unexplained-block-surplus"
    ALLOCATION_RELEASE_IMBALANCE = "allocation-release-imbalance"
    NEGATIVE_PINNED_OCCUPANCY = "negative-pinned-occupancy"
    NONZERO_FINAL_OCCUPANCY = "nonzero-final-occupancy"
    USABLE_CAPACITY_OVERRUN = "usable-capacity-overrun"


@dataclass(frozen=True, kw_only=True)
class PressureDefect:
    """One counter-to-event or block-conservation defect."""

    code: PressureDefectCode
    request_id: str | None
    detail: str


@dataclass(frozen=True, kw_only=True)
class RequestPressureReconciliation:
    """Paged-block KV and preemption accounting for one request."""

    request_id: str
    prompt_token_count: int
    output_token_count: int
    forwarded_token_count: int
    logical_slot_tokens: int
    initial_prefix_hit_tokens: int
    resume_prefix_hit_tokens: int
    deferred_prefix_poll_count: int
    allocated_token_count: int
    released_token_count: int
    preemption_event_count: int
    preempted_token_count: int
    declared_cached_tokens: int
    declared_preemption_count: int
    recompute_surplus_tokens: int


@dataclass(frozen=True, kw_only=True)
class PressureRegimeReconciliation:
    """Read-only paged-block pressure classification and reconciliation record."""

    trace_sha256: str
    kv_page_size: int
    kv_token_capacity: int
    reserved_null_blocks: int
    usable_token_capacity: int
    aggregate_logical_slot_tokens: int
    total_allocated_tokens: int
    total_released_tokens: int
    cached_eviction_event_count: int
    cached_evicted_tokens: int
    total_preemption_events: int
    preempted_request_count: int
    peak_live_tokens: int
    final_live_tokens: int
    mechanism: PressureMechanism
    requests: tuple[RequestPressureReconciliation, ...]
    defects: tuple[PressureDefect, ...]
    trace_schema: str = FRAMEWORK_PREPLAY_TRACE_SCHEMA
    schema: str = PRESSURE_RECONCILIATION_SCHEMA

    def __post_init__(self) -> None:
        object.__setattr__(self, "requests", tuple(self.requests))
        object.__setattr__(self, "defects", tuple(self.defects))

    def by_request_id(self, request_id: str) -> RequestPressureReconciliation:
        for item in self.requests:
            if item.request_id == request_id:
                return item
        raise KeyError(f"request ID {request_id!r} not in pressure reconciliation")


@dataclass(frozen=True, kw_only=True)
class PressureCapacityComparison:
    """Paired low-capacity versus high-capacity outcome and preemption check."""

    low_capacity_tokens: int
    high_capacity_tokens: int
    low_mechanism: PressureMechanism
    high_mechanism: PressureMechanism
    low_preemption_events: int
    high_preemption_events: int
    low_recompute_surplus_tokens: int
    high_recompute_surplus_tokens: int
    exact_output_token_parity: bool
    exact_stop_reason_parity: bool
    defect_free: bool


def _ceil_block_tokens(tokens: int, page_size: int) -> int:
    if tokens <= 0:
        return 0
    return ((tokens + page_size - 1) // page_size) * page_size


def validate_pressure_reconciliation(value: PressureRegimeReconciliation) -> None:
    """Validate types, schema tags, capacities, and request uniqueness."""

    if not isinstance(value, PressureRegimeReconciliation):
        raise TypeError("reconciliation: expected PressureRegimeReconciliation")
    if value.schema != PRESSURE_RECONCILIATION_SCHEMA:
        raise ValueError(f"reconciliation.schema: expected {PRESSURE_RECONCILIATION_SCHEMA!r}")
    if value.trace_schema != FRAMEWORK_PREPLAY_TRACE_SCHEMA:
        raise ValueError(
            f"reconciliation.trace_schema: expected {FRAMEWORK_PREPLAY_TRACE_SCHEMA!r}"
        )
    digest = _string(value.trace_sha256, "reconciliation.trace_sha256")
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("reconciliation.trace_sha256: expected 64 lowercase hex digits")
    _integer(value.kv_page_size, "reconciliation.kv_page_size", minimum=1)
    _integer(value.kv_token_capacity, "reconciliation.kv_token_capacity", minimum=1)
    _integer(
        value.reserved_null_blocks,
        "reconciliation.reserved_null_blocks",
        nonnegative=True,
    )
    expected_usable = (
        value.kv_token_capacity - value.reserved_null_blocks * value.kv_page_size
    )
    if expected_usable <= 0 or value.usable_token_capacity != expected_usable:
        raise ValueError(
            "reconciliation.usable_token_capacity: disagrees with "
            "kv_token_capacity - reserved_null_blocks * kv_page_size"
        )
    for field_name in (
        "aggregate_logical_slot_tokens",
        "total_allocated_tokens",
        "total_released_tokens",
        "cached_eviction_event_count",
        "cached_evicted_tokens",
        "total_preemption_events",
        "preempted_request_count",
        "peak_live_tokens",
    ):
        _integer(
            getattr(value, field_name),
            f"reconciliation.{field_name}",
            nonnegative=True,
        )
    _integer(value.final_live_tokens, "reconciliation.final_live_tokens")
    if not isinstance(value.mechanism, PressureMechanism):
        raise TypeError("reconciliation.mechanism: expected PressureMechanism")
    if not isinstance(value.requests, tuple) or not value.requests:
        raise ValueError("reconciliation.requests: expected nonempty tuple")
    seen: set[str] = set()
    for idx, req in enumerate(value.requests):
        path = f"reconciliation.requests[{idx}]"
        if not isinstance(req, RequestPressureReconciliation):
            raise TypeError(f"{path}: expected RequestPressureReconciliation")
        _string(req.request_id, f"{path}.request_id")
        if req.request_id in seen:
            raise ValueError("reconciliation.requests: duplicate request_id")
        seen.add(req.request_id)
        for field_name in (
            "prompt_token_count",
            "output_token_count",
            "forwarded_token_count",
            "logical_slot_tokens",
            "initial_prefix_hit_tokens",
            "resume_prefix_hit_tokens",
            "deferred_prefix_poll_count",
            "allocated_token_count",
            "released_token_count",
            "preemption_event_count",
            "preempted_token_count",
            "declared_cached_tokens",
            "declared_preemption_count",
        ):
            _integer(
                getattr(req, field_name),
                f"{path}.{field_name}",
                nonnegative=True,
            )
        _integer(req.recompute_surplus_tokens, f"{path}.recompute_surplus_tokens")
    for idx, defect in enumerate(value.defects):
        path = f"reconciliation.defects[{idx}]"
        if not isinstance(defect, PressureDefect):
            raise TypeError(f"{path}: expected PressureDefect")
        if not isinstance(defect.code, PressureDefectCode):
            raise TypeError(f"{path}.code: expected PressureDefectCode")
        if defect.request_id is not None:
            _string(defect.request_id, f"{path}.request_id")
        _string(defect.detail, f"{path}.detail")


def reconcile_pressure_capture(
    trace: FrameworkPreplayTrace,
    *,
    trace_sha256: str | None = None,
    group_request_ids: tuple[str, ...] | None = None,
    reserved_null_blocks: int = 1,
) -> PressureRegimeReconciliation:
    """Reconcile paged-block KV events against scheduler counters and classify regime."""

    validate_framework_preplay_trace(trace)
    _integer(reserved_null_blocks, "reserved_null_blocks", nonnegative=True)
    page_size = trace.provenance.kv_page_size
    capacity = trace.provenance.kv_token_capacity
    usable_capacity = capacity - reserved_null_blocks * page_size
    if usable_capacity <= 0:
        raise ValueError(
            f"usable_token_capacity must be positive, got {usable_capacity}"
        )

    by_id = {req.request_id: req for req in trace.requests}
    if group_request_ids is None:
        selected_ids = tuple(req.request_id for req in trace.requests)
    else:
        selected_ids = tuple(group_request_ids)
        if not selected_ids or len(selected_ids) != len(set(selected_ids)):
            raise ValueError("group_request_ids must be nonempty and unique")
        missing = [rid for rid in selected_ids if rid not in by_id]
        if missing:
            raise ValueError(
                f"group_request_ids missing from trace: {missing}"
            )
    selected_set = set(selected_ids)

    resolved_sha = (
        trace_sha256
        if trace_sha256 is not None
        else hashlib.sha256(
            "|".join(
                f"{req.request_id}:{len(req.input_token_ids)}:{req.output_length}"
                for req in trace.requests
            ).encode("utf-8")
        ).hexdigest()
    )

    live_pinned: dict[str, int] = dict.fromkeys(by_id, 0)
    pending_hit: dict[str, int | None] = dict.fromkeys(by_id, None)
    seen_initial_admission: dict[str, bool] = dict.fromkeys(by_id, False)
    initial_hit: dict[str, int] = dict.fromkeys(by_id, 0)
    resume_hit: dict[str, int] = dict.fromkeys(by_id, 0)
    deferred_polls: dict[str, int] = dict.fromkeys(by_id, 0)
    allocated: dict[str, int] = dict.fromkeys(by_id, 0)
    allocation_events: dict[str, int] = dict.fromkeys(by_id, 0)
    released: dict[str, int] = dict.fromkeys(by_id, 0)
    preemptions: dict[str, int] = dict.fromkeys(by_id, 0)
    preempted_tokens: dict[str, int] = dict.fromkeys(by_id, 0)
    eviction_count = 0
    evicted_tokens = 0
    peak_live = 0
    overrun_recorded = False
    defects: list[PressureDefect] = []

    for event in trace.kv_events:
        rid = event.request_id
        if event.kind is KvEventKind.EVICTION:
            eviction_count += 1
            evicted_tokens += event.token_count
            continue
        if rid is None or rid not in by_id:
            continue
        if event.kind is KvEventKind.PREFIX_HIT:
            if pending_hit[rid] is not None:
                deferred_polls[rid] += 1
            pending_hit[rid] = event.token_count
        elif event.kind is KvEventKind.ALLOCATION:
            allocation_events[rid] += 1
            allocated[rid] += event.token_count
            committed_prefix = 0
            if live_pinned[rid] == 0 and pending_hit[rid] is not None:
                committed_prefix = pending_hit[rid] or 0
                pending_hit[rid] = None
                if not seen_initial_admission[rid]:
                    initial_hit[rid] = committed_prefix
                    seen_initial_admission[rid] = True
                else:
                    resume_hit[rid] += committed_prefix
            elif not seen_initial_admission[rid]:
                seen_initial_admission[rid] = True
            live_pinned[rid] += committed_prefix + event.token_count
        elif event.kind is KvEventKind.RELEASE:
            released[rid] += event.token_count
            live_pinned[rid] -= event.token_count
            if live_pinned[rid] < 0:
                defects.append(
                    PressureDefect(
                        code=PressureDefectCode.NEGATIVE_PINNED_OCCUPANCY,
                        request_id=rid,
                        detail=(
                            f"event {event.sequence} drove pinned tokens for "
                            f"{rid!r} to {live_pinned[rid]}"
                        ),
                    )
                )
        elif event.kind is KvEventKind.PREEMPTION:
            preemptions[rid] += 1
            preempted_tokens[rid] += event.token_count

        pool_live = sum(live_pinned.values())
        peak_live = max(peak_live, pool_live)
        if pool_live > usable_capacity and not overrun_recorded:
            overrun_recorded = True
            defects.append(
                PressureDefect(
                    code=PressureDefectCode.USABLE_CAPACITY_OVERRUN,
                    request_id=rid,
                    detail=(
                        f"event {event.sequence} pinned {pool_live} tokens above "
                        f"usable capacity {usable_capacity}"
                    ),
                )
            )

    final_live = sum(live_pinned.values())
    if final_live != 0:
        defects.append(
            PressureDefect(
                code=PressureDefectCode.NONZERO_FINAL_OCCUPANCY,
                request_id=None,
                detail=f"pool ended with {final_live} pinned tokens instead of 0",
            )
        )

    req_rows: list[RequestPressureReconciliation] = []
    for rid in selected_ids:
        src = by_id[rid]
        prompt_len = len(src.input_token_ids)
        out_len = src.output_length
        forwarded = prompt_len + out_len - 1
        logical_slots = _ceil_block_tokens(forwarded, page_size)
        committed_total = allocated[rid] + initial_hit[rid] + resume_hit[rid]
        surplus = committed_total - logical_slots

        if allocation_events[rid] == 0:
            defects.append(
                PressureDefect(
                    code=PressureDefectCode.MISSING_ALLOCATION,
                    request_id=rid,
                    detail=f"request {rid!r} recorded zero allocation events",
                )
            )
        if preemptions[rid] != src.framework_preemption_count:
            defects.append(
                PressureDefect(
                    code=PressureDefectCode.PREEMPTION_COUNTER_MISMATCH,
                    request_id=rid,
                    detail=(
                        f"ledger has {preemptions[rid]} preemption events vs "
                        f"framework_preemption_count={src.framework_preemption_count}"
                    ),
                )
            )
        if initial_hit[rid] != src.framework_cached_tokens:
            defects.append(
                PressureDefect(
                    code=PressureDefectCode.INITIAL_PREFIX_HIT_MISMATCH,
                    request_id=rid,
                    detail=(
                        f"initial committed prefix hit is {initial_hit[rid]} vs "
                        f"framework_cached_tokens={src.framework_cached_tokens}"
                    ),
                )
            )
        if committed_total != released[rid]:
            defects.append(
                PressureDefect(
                    code=PressureDefectCode.ALLOCATION_RELEASE_IMBALANCE,
                    request_id=rid,
                    detail=(
                        f"committed slots {committed_total} != released "
                        f"{released[rid]}"
                    ),
                )
            )
        if preemptions[rid] == 0 and surplus != 0:
            defects.append(
                PressureDefect(
                    code=PressureDefectCode.UNEXPLAINED_BLOCK_SURPLUS,
                    request_id=rid,
                    detail=(
                        f"unpreempted request {rid!r} has slot surplus {surplus}"
                    ),
                )
            )
        elif preemptions[rid] > 0 and surplus <= 0:
            defects.append(
                PressureDefect(
                    code=PressureDefectCode.UNEXPLAINED_BLOCK_SURPLUS,
                    request_id=rid,
                    detail=(
                        f"preempted request {rid!r} lacks positive recompute "
                        f"slot surplus ({surplus})"
                    ),
                )
            )

        req_rows.append(
            RequestPressureReconciliation(
                request_id=rid,
                prompt_token_count=prompt_len,
                output_token_count=out_len,
                forwarded_token_count=forwarded,
                logical_slot_tokens=logical_slots,
                initial_prefix_hit_tokens=initial_hit[rid],
                resume_prefix_hit_tokens=resume_hit[rid],
                deferred_prefix_poll_count=deferred_polls[rid],
                allocated_token_count=allocated[rid],
                released_token_count=released[rid],
                preemption_event_count=preemptions[rid],
                preempted_token_count=preempted_tokens[rid],
                declared_cached_tokens=src.framework_cached_tokens,
                declared_preemption_count=src.framework_preemption_count,
                recompute_surplus_tokens=surplus,
            )
        )

    aggregate_logical = sum(r.logical_slot_tokens for r in req_rows)
    total_preemptions = sum(r.preemption_event_count for r in req_rows)
    preempted_reqs = sum(1 for r in req_rows if r.preemption_event_count > 0)
    if total_preemptions > 0:
        mechanism = PressureMechanism.TRUE_SCHEDULER_RECOMPUTE
    elif aggregate_logical > usable_capacity:
        mechanism = PressureMechanism.ADMISSION_DEFERRAL
    else:
        mechanism = PressureMechanism.UNCONTENDED

    record = PressureRegimeReconciliation(
        trace_sha256=resolved_sha,
        kv_page_size=page_size,
        kv_token_capacity=capacity,
        reserved_null_blocks=reserved_null_blocks,
        usable_token_capacity=usable_capacity,
        aggregate_logical_slot_tokens=aggregate_logical,
        total_allocated_tokens=sum(
            allocated[rid] for rid in selected_ids if rid in selected_set
        ),
        total_released_tokens=sum(
            released[rid] for rid in selected_ids if rid in selected_set
        ),
        cached_eviction_event_count=eviction_count,
        cached_evicted_tokens=evicted_tokens,
        total_preemption_events=total_preemptions,
        preempted_request_count=preempted_reqs,
        peak_live_tokens=peak_live,
        final_live_tokens=final_live,
        mechanism=mechanism,
        requests=tuple(req_rows),
        defects=tuple(defects),
    )
    validate_pressure_reconciliation(record)
    return record


def compare_pressure_capacity_pair(
    low_trace: FrameworkPreplayTrace,
    high_trace: FrameworkPreplayTrace,
    *,
    low_trace_sha256: str | None = None,
    high_trace_sha256: str | None = None,
    group_request_ids: tuple[str, ...] | None = None,
    reserved_null_blocks: int = 1,
) -> PressureCapacityComparison:
    """Compare one request group across low and high KV capacities."""

    low_rec = reconcile_pressure_capture(
        low_trace,
        trace_sha256=low_trace_sha256,
        group_request_ids=group_request_ids,
        reserved_null_blocks=reserved_null_blocks,
    )
    high_rec = reconcile_pressure_capture(
        high_trace,
        trace_sha256=high_trace_sha256,
        group_request_ids=group_request_ids,
        reserved_null_blocks=reserved_null_blocks,
    )
    if low_rec.kv_token_capacity >= high_rec.kv_token_capacity:
        raise ValueError(
            "low_trace kv_token_capacity must be strictly smaller than high_trace"
        )
    low_ids = tuple(r.request_id for r in low_rec.requests)
    high_ids = tuple(r.request_id for r in high_rec.requests)
    if low_ids != high_ids:
        raise ValueError(
            f"low and high capacity request sets differ: {low_ids} vs {high_ids}"
        )
    low_by_id = {r.request_id: r for r in low_trace.requests}
    high_by_id = {r.request_id: r for r in high_trace.requests}
    token_parity = all(
        low_by_id[rid].output_token_ids == high_by_id[rid].output_token_ids
        for rid in low_ids
    )
    stop_parity = all(
        low_by_id[rid].stop_reason == high_by_id[rid].stop_reason
        and low_by_id[rid].matched_stop_string == high_by_id[rid].matched_stop_string
        for rid in low_ids
    )
    return PressureCapacityComparison(
        low_capacity_tokens=low_rec.kv_token_capacity,
        high_capacity_tokens=high_rec.kv_token_capacity,
        low_mechanism=low_rec.mechanism,
        high_mechanism=high_rec.mechanism,
        low_preemption_events=low_rec.total_preemption_events,
        high_preemption_events=high_rec.total_preemption_events,
        low_recompute_surplus_tokens=sum(
            r.recompute_surplus_tokens for r in low_rec.requests
        ),
        high_recompute_surplus_tokens=sum(
            r.recompute_surplus_tokens for r in high_rec.requests
        ),
        exact_output_token_parity=token_parity,
        exact_stop_reason_parity=stop_parity,
        defect_free=(not low_rec.defects and not high_rec.defects),
    )


def pressure_reconciliation_to_json(
    value: PressureRegimeReconciliation,
) -> dict[str, Any]:
    """Serialize one validated pressure reconciliation record to strict JSON."""

    validate_pressure_reconciliation(value)
    return {
        "schema": value.schema,
        "trace_schema": value.trace_schema,
        "trace_sha256": value.trace_sha256,
        "kv_page_size": value.kv_page_size,
        "kv_token_capacity": value.kv_token_capacity,
        "reserved_null_blocks": value.reserved_null_blocks,
        "usable_token_capacity": value.usable_token_capacity,
        "aggregate_logical_slot_tokens": value.aggregate_logical_slot_tokens,
        "total_allocated_tokens": value.total_allocated_tokens,
        "total_released_tokens": value.total_released_tokens,
        "cached_eviction_event_count": value.cached_eviction_event_count,
        "cached_evicted_tokens": value.cached_evicted_tokens,
        "total_preemption_events": value.total_preemption_events,
        "preempted_request_count": value.preempted_request_count,
        "peak_live_tokens": value.peak_live_tokens,
        "final_live_tokens": value.final_live_tokens,
        "mechanism": value.mechanism.value,
        "requests": [
            {
                "request_id": r.request_id,
                "prompt_token_count": r.prompt_token_count,
                "output_token_count": r.output_token_count,
                "forwarded_token_count": r.forwarded_token_count,
                "logical_slot_tokens": r.logical_slot_tokens,
                "initial_prefix_hit_tokens": r.initial_prefix_hit_tokens,
                "resume_prefix_hit_tokens": r.resume_prefix_hit_tokens,
                "deferred_prefix_poll_count": r.deferred_prefix_poll_count,
                "allocated_token_count": r.allocated_token_count,
                "released_token_count": r.released_token_count,
                "preemption_event_count": r.preemption_event_count,
                "preempted_token_count": r.preempted_token_count,
                "declared_cached_tokens": r.declared_cached_tokens,
                "declared_preemption_count": r.declared_preemption_count,
                "recompute_surplus_tokens": r.recompute_surplus_tokens,
            }
            for r in value.requests
        ],
        "defects": [
            {
                "code": d.code.value,
                "request_id": d.request_id,
                "detail": d.detail,
            }
            for d in value.defects
        ],
    }


def pressure_reconciliation_from_json(
    value: object,
) -> PressureRegimeReconciliation:
    """Parse and validate one strict JSON pressure reconciliation record."""

    payload = _object(value, "reconciliation")
    _fields(
        payload,
        "reconciliation",
        required={
            "schema",
            "trace_schema",
            "trace_sha256",
            "kv_page_size",
            "kv_token_capacity",
            "reserved_null_blocks",
            "usable_token_capacity",
            "aggregate_logical_slot_tokens",
            "total_allocated_tokens",
            "total_released_tokens",
            "cached_eviction_event_count",
            "cached_evicted_tokens",
            "total_preemption_events",
            "preempted_request_count",
            "peak_live_tokens",
            "final_live_tokens",
            "mechanism",
            "requests",
            "defects",
        },
    )
    schema = _string(payload["schema"], "reconciliation.schema")
    if schema != PRESSURE_RECONCILIATION_SCHEMA:
        raise ValueError(
            f"reconciliation.schema: expected {PRESSURE_RECONCILIATION_SCHEMA!r}, "
            f"got {schema!r}"
        )
    try:
        mechanism = PressureMechanism(
            _string(payload["mechanism"], "reconciliation.mechanism")
        )
    except ValueError as exc:
        raise ValueError("reconciliation.mechanism: unsupported value") from exc

    requests: list[RequestPressureReconciliation] = []
    for idx, item in enumerate(
        _array(payload["requests"], "reconciliation.requests")
    ):
        path = f"reconciliation.requests[{idx}]"
        req = _object(item, path)
        _fields(
            req,
            path,
            required={
                "request_id",
                "prompt_token_count",
                "output_token_count",
                "forwarded_token_count",
                "logical_slot_tokens",
                "initial_prefix_hit_tokens",
                "resume_prefix_hit_tokens",
                "deferred_prefix_poll_count",
                "allocated_token_count",
                "released_token_count",
                "preemption_event_count",
                "preempted_token_count",
                "declared_cached_tokens",
                "declared_preemption_count",
                "recompute_surplus_tokens",
            },
        )
        requests.append(
            RequestPressureReconciliation(
                request_id=_string(req["request_id"], f"{path}.request_id"),
                prompt_token_count=_integer(
                    req["prompt_token_count"],
                    f"{path}.prompt_token_count",
                    nonnegative=True,
                ),
                output_token_count=_integer(
                    req["output_token_count"],
                    f"{path}.output_token_count",
                    nonnegative=True,
                ),
                forwarded_token_count=_integer(
                    req["forwarded_token_count"],
                    f"{path}.forwarded_token_count",
                    nonnegative=True,
                ),
                logical_slot_tokens=_integer(
                    req["logical_slot_tokens"],
                    f"{path}.logical_slot_tokens",
                    nonnegative=True,
                ),
                initial_prefix_hit_tokens=_integer(
                    req["initial_prefix_hit_tokens"],
                    f"{path}.initial_prefix_hit_tokens",
                    nonnegative=True,
                ),
                resume_prefix_hit_tokens=_integer(
                    req["resume_prefix_hit_tokens"],
                    f"{path}.resume_prefix_hit_tokens",
                    nonnegative=True,
                ),
                deferred_prefix_poll_count=_integer(
                    req["deferred_prefix_poll_count"],
                    f"{path}.deferred_prefix_poll_count",
                    nonnegative=True,
                ),
                allocated_token_count=_integer(
                    req["allocated_token_count"],
                    f"{path}.allocated_token_count",
                    nonnegative=True,
                ),
                released_token_count=_integer(
                    req["released_token_count"],
                    f"{path}.released_token_count",
                    nonnegative=True,
                ),
                preemption_event_count=_integer(
                    req["preemption_event_count"],
                    f"{path}.preemption_event_count",
                    nonnegative=True,
                ),
                preempted_token_count=_integer(
                    req["preempted_token_count"],
                    f"{path}.preempted_token_count",
                    nonnegative=True,
                ),
                declared_cached_tokens=_integer(
                    req["declared_cached_tokens"],
                    f"{path}.declared_cached_tokens",
                    nonnegative=True,
                ),
                declared_preemption_count=_integer(
                    req["declared_preemption_count"],
                    f"{path}.declared_preemption_count",
                    nonnegative=True,
                ),
                recompute_surplus_tokens=_integer(
                    req["recompute_surplus_tokens"],
                    f"{path}.recompute_surplus_tokens",
                ),
            )
        )

    defects: list[PressureDefect] = []
    for idx, item in enumerate(_array(payload["defects"], "reconciliation.defects")):
        path = f"reconciliation.defects[{idx}]"
        obj = _object(item, path)
        _fields(obj, path, required={"code", "request_id", "detail"})
        try:
            code = PressureDefectCode(_string(obj["code"], f"{path}.code"))
        except ValueError as exc:
            raise ValueError(f"{path}.code: unsupported value") from exc
        defects.append(
            PressureDefect(
                code=code,
                request_id=_optional_string(obj["request_id"], f"{path}.request_id"),
                detail=_string(obj["detail"], f"{path}.detail"),
            )
        )

    record = PressureRegimeReconciliation(
        schema=schema,
        trace_schema=_string(payload["trace_schema"], "reconciliation.trace_schema"),
        trace_sha256=_string(payload["trace_sha256"], "reconciliation.trace_sha256"),
        kv_page_size=_integer(
            payload["kv_page_size"], "reconciliation.kv_page_size", minimum=1
        ),
        kv_token_capacity=_integer(
            payload["kv_token_capacity"],
            "reconciliation.kv_token_capacity",
            minimum=1,
        ),
        reserved_null_blocks=_integer(
            payload["reserved_null_blocks"],
            "reconciliation.reserved_null_blocks",
            nonnegative=True,
        ),
        usable_token_capacity=_integer(
            payload["usable_token_capacity"],
            "reconciliation.usable_token_capacity",
            minimum=1,
        ),
        aggregate_logical_slot_tokens=_integer(
            payload["aggregate_logical_slot_tokens"],
            "reconciliation.aggregate_logical_slot_tokens",
            nonnegative=True,
        ),
        total_allocated_tokens=_integer(
            payload["total_allocated_tokens"],
            "reconciliation.total_allocated_tokens",
            nonnegative=True,
        ),
        total_released_tokens=_integer(
            payload["total_released_tokens"],
            "reconciliation.total_released_tokens",
            nonnegative=True,
        ),
        cached_eviction_event_count=_integer(
            payload["cached_eviction_event_count"],
            "reconciliation.cached_eviction_event_count",
            nonnegative=True,
        ),
        cached_evicted_tokens=_integer(
            payload["cached_evicted_tokens"],
            "reconciliation.cached_evicted_tokens",
            nonnegative=True,
        ),
        total_preemption_events=_integer(
            payload["total_preemption_events"],
            "reconciliation.total_preemption_events",
            nonnegative=True,
        ),
        preempted_request_count=_integer(
            payload["preempted_request_count"],
            "reconciliation.preempted_request_count",
            nonnegative=True,
        ),
        peak_live_tokens=_integer(
            payload["peak_live_tokens"],
            "reconciliation.peak_live_tokens",
            nonnegative=True,
        ),
        final_live_tokens=_integer(
            payload["final_live_tokens"], "reconciliation.final_live_tokens"
        ),
        mechanism=mechanism,
        requests=tuple(requests),
        defects=tuple(defects),
    )
    validate_pressure_reconciliation(record)
    return record
