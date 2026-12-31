"""Observation-only vLLM hooks for the CPU framework oracle.

The hooks project decisions made by vLLM's stock CPU worker, routed-expert
capturer, scheduler, KV manager, and block pool. They never replace sampling,
dispatch, scheduling, cache allocation, or eviction policy.
"""

from __future__ import annotations

import inspect
import json
import os
from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar
from pathlib import Path
from typing import Any
from weakref import WeakSet

__all__ = [
    "ORACLE_ENABLE_ENV",
    "ORACLE_KV_DETAIL_ENV",
    "ORACLE_LOG_ENV",
    "ORACLE_OBSERVATION_SCHEMA",
    "ORACLE_OBSERVATION_SCHEMA_V2",
    "ORACLE_OBSERVATION_SCHEMA_V3",
    "ORACLE_SCOPE_ENV",
    "OracleRowFollower",
    "follow_oracle_rows",
    "mark_oracle_capture_start",
    "mark_oracle_request_mapping",
    "mark_oracle_submission_group",
    "oracle_enabled",
    "oracle_kv_detail",
    "register_oracle_hooks",
]

ORACLE_ENABLE_ENV = "SIMLLM_VLLM_ORACLE_CAPTURE"
ORACLE_KV_DETAIL_ENV = "SIMLLM_VLLM_ORACLE_KV_DETAIL"
ORACLE_LOG_ENV = "SIMLLM_VLLM_ORACLE_LOG"
ORACLE_SCOPE_ENV = "SIMLLM_VLLM_ORACLE_SCOPE"
ORACLE_OBSERVATION_SCHEMA = "simllm-vllm-framework-observation-v1"
ORACLE_OBSERVATION_SCHEMA_V2 = "simllm-vllm-framework-observation-v2"
ORACLE_OBSERVATION_SCHEMA_V3 = "simllm-vllm-framework-observation-v3"

_hooks_registered = False
_registered_kv_detail: str | None = None
_worker_qualified = False
_dispatch_qualified = False
_rows_written = 0
_active_dispatch_capturer: Any | None = None
_cpu_layer_ids: dict[int, int] = {}
_active_cpu_layer_id: ContextVar[int | None] = ContextVar(
    "simllm_vllm_cpu_layer_id", default=None
)

# v2 native capacity-decision correlation and BlockPool ownership state.
_v2_sched_epoch = 0
_v2_next_attempt_id = 0
_v2_next_release_seq = 0
_v2_step_attempt_counts: dict[str, int] = {}
_v2_last_refused_by_req: dict[tuple[int, str], int] = {}
_v2_pending_refused_attempt: dict[str, Any] | None = None
_v2_deferred_block_owners: dict[int, tuple[str, int]] = {}
_v2_active_attempt: ContextVar[dict[str, Any] | None] = ContextVar(
    "simllm_vllm_v2_active_attempt", default=None
)
_v2_active_preemption: ContextVar[dict[str, Any] | None] = ContextVar(
    "simllm_vllm_v2_active_preemption", default=None
)
_v2_active_free_request: ContextVar[dict[str, Any] | None] = ContextVar(
    "simllm_vllm_v2_active_free_request", default=None
)


def _reset_v2_state() -> None:
    global _v2_sched_epoch, _v2_next_attempt_id, _v2_next_release_seq
    global _v2_pending_refused_attempt
    _v2_sched_epoch = 0
    _v2_next_attempt_id = 0
    _v2_next_release_seq = 0
    _v2_step_attempt_counts.clear()
    _v2_last_refused_by_req.clear()
    _v2_pending_refused_attempt = None
    _v2_deferred_block_owners.clear()


def oracle_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return whether the vLLM observation plugin was explicitly selected."""

    values = os.environ if env is None else env
    return values.get(ORACLE_ENABLE_ENV, "") == "1"


def oracle_kv_detail(env: Mapping[str, str] | None = None) -> str:
    """Return the selected KV sidecar detail level ('v1' by default, 'v2' or 'v3')."""

    values = os.environ if env is None else env
    detail = values.get(ORACLE_KV_DETAIL_ENV, "v1") or "v1"
    if detail not in {"v1", "v2", "v3"}:
        raise ValueError(
            f"{ORACLE_KV_DETAIL_ENV} must be v1, v2 or v3, got {detail!r}"
        )
    return detail


def _is_v2_detail(env: Mapping[str, str] | None = None) -> bool:
    return oracle_kv_detail(env) in {"v2", "v3"}


def _is_v3_detail(env: Mapping[str, str] | None = None) -> bool:
    return oracle_kv_detail(env) == "v3"


def _active_schema() -> str:
    detail = oracle_kv_detail()
    if detail == "v3":
        return ORACLE_OBSERVATION_SCHEMA_V3
    if detail == "v2":
        return ORACLE_OBSERVATION_SCHEMA_V2
    return ORACLE_OBSERVATION_SCHEMA


def _oracle_scope(env: Mapping[str, str] | None = None) -> str:
    values = os.environ if env is None else env
    scope = values.get(ORACLE_SCOPE_ENV, "full") or "full"
    if scope not in {"full", "kv"}:
        raise ValueError(f"{ORACLE_SCOPE_ENV} must be full or kv, got {scope!r}")
    return scope


def _log_path() -> Path:
    value = os.environ.get(ORACLE_LOG_ENV, "")
    if not value:
        raise RuntimeError(f"{ORACLE_LOG_ENV} must name the oracle sidecar")
    path = Path(value)
    if not path.is_absolute():
        raise RuntimeError(f"{ORACLE_LOG_ENV} must be an absolute path")
    return path


class OracleRowFollower:
    """The rows that the observer writes from now on, for a reader in the same process.

    :meth:`take` returns each row once and as the sidecar has it. ``first_row`` counts the
    rows that this process wrote before.
    """

    def __init__(self) -> None:
        self.first_row = _rows_written
        self._rows: list[dict[str, Any]] = []

    def take(self) -> tuple[dict[str, Any], ...]:
        """Return the rows since the last call."""

        rows, self._rows = tuple(self._rows), []
        return rows


#: a follower gets rows as long as its reader keeps it
_followers: WeakSet[OracleRowFollower] = WeakSet()


def follow_oracle_rows() -> OracleRowFollower:
    """Follow the v3 rows of this process, which its observer must already record."""

    if not oracle_enabled() or not _hooks_registered:
        raise RuntimeError(
            "no KV observer is active in this process: set "
            f"{ORACLE_ENABLE_ENV}=1, {ORACLE_KV_DETAIL_ENV}=v3, {ORACLE_SCOPE_ENV}=kv and "
            f"{ORACLE_LOG_ENV}, and let vLLM load its plugins or call register_oracle_hooks()"
        )
    for detail in (oracle_kv_detail(), _registered_kv_detail):
        if detail != "v3":
            raise RuntimeError(
                f"the KV observer records level {detail}; only {ORACLE_KV_DETAIL_ENV}=v3 has "
                "the tokens that each step writes"
            )
    follower = OracleRowFollower()
    _followers.add(follower)
    return follower


def _emit(kind: str, **fields: Any) -> None:
    global _rows_written
    payload = {
        "schema": _active_schema(),
        "kind": kind,
        **fields,
    }
    encoded = (
        json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    path = _log_path()
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        written = os.write(descriptor, encoded)
        if written != len(encoded):
            raise OSError(f"short oracle sidecar write: {written} of {len(encoded)}")
    finally:
        os.close(descriptor)
    _rows_written += 1
    if _followers:
        row = json.loads(encoded)
        for follower in _followers:
            follower._rows.append(row)


def _request_ids(values: Iterable[str]) -> list[str]:
    normalized = list(values)
    if not normalized or any(
        not isinstance(value, str) or not value for value in normalized
    ):
        raise ValueError("request_ids must contain nonempty strings")
    if len(normalized) != len(set(normalized)):
        raise ValueError("request_ids contain duplicates")
    return normalized


def mark_oracle_capture_start(request_ids: Iterable[str]) -> None:
    """Delimit engine initialization observations from request capture."""

    _emit("capture-start", request_ids=_request_ids(request_ids))


def mark_oracle_submission_group(
    group_index: int, request_ids: Iterable[str]
) -> None:
    """Mark a logical request group before it enters the vLLM engine."""

    if type(group_index) is not int or group_index < 0:
        raise ValueError("group_index must be a nonnegative integer")
    _emit(
        "submission-group-start",
        group_index=group_index,
        request_ids=_request_ids(request_ids),
    )


def mark_oracle_request_mapping(
    group_index: int,
    internal_to_logical: Mapping[str, str],
) -> None:
    """Record the IDs assigned by vLLM to one already-marked group."""

    if type(group_index) is not int or group_index < 0:
        raise ValueError("group_index must be a nonnegative integer")
    mappings = [
        {"internal_request_id": internal, "request_id": logical}
        for internal, logical in internal_to_logical.items()
    ]
    if not mappings:
        raise ValueError("request mapping must not be empty")
    internal_ids = _request_ids(row["internal_request_id"] for row in mappings)
    logical_ids = _request_ids(row["request_id"] for row in mappings)
    _emit(
        "request-mapping",
        group_index=group_index,
        mappings=[
            {"internal_request_id": internal, "request_id": logical}
            for internal, logical in zip(internal_ids, logical_ids, strict=True)
        ],
    )


def _flatten_block_ids(blocks: Any) -> list[int]:
    if blocks is None:
        return []
    get_ids = getattr(blocks, "get_block_ids", None)
    values = get_ids() if callable(get_ids) else blocks
    if values is None:
        return []
    result: list[int] = []
    for group in values:
        result.extend(int(value) for value in group)
    return result


def _flatten_freed_block_ids(blocks: Any) -> list[int]:
    """Return blocks in the order the pinned managers pass them to the pool."""

    if blocks is None:
        return []
    get_ids = getattr(blocks, "get_block_ids", None)
    values = get_ids() if callable(get_ids) else blocks
    if values is None:
        return []
    result: list[int] = []
    for group in values:
        result.extend(int(value) for value in reversed(group))
    return result


def _block_size(manager: Any) -> int:
    groups = manager.kv_cache_config.kv_cache_groups
    sizes = {int(group.kv_cache_spec.block_size) for group in groups}
    if len(sizes) != 1:
        raise RuntimeError(f"framework oracle requires uniform KV block size: {sizes}")
    return sizes.pop()


def _block_is_cached(pool: Any, block: Any) -> bool:
    if getattr(block, "block_hash", None) is not None:
        return True
    by_block = getattr(pool, "cached_block_hashes_by_block", None)
    return bool(isinstance(by_block, Mapping) and by_block.get(int(block.block_id)))


def _pool_occupancy_snapshot(pool: Any) -> dict[str, int] | None:
    blocks = getattr(pool, "blocks", None)
    if not isinstance(blocks, list):
        return None
    caching = bool(getattr(pool, "enable_caching", False))
    live = 0
    reclaimable = 0
    free_unhashed = 0
    for block in blocks:
        if getattr(block, "is_null", False):
            continue
        ref_cnt = int(getattr(block, "ref_cnt", 0))
        if ref_cnt > 0:
            live += 1
        elif caching and _block_is_cached(pool, block):
            reclaimable += 1
        else:
            free_unhashed += 1
    return {
        "free_unhashed_blocks": free_unhashed,
        "live_blocks": live,
        "reclaimable_cached_blocks": reclaimable,
        "usable_blocks": live + reclaimable + free_unhashed,
    }


def _request_status_name(request: Any) -> str:
    status = getattr(request, "status", None)
    if status is None:
        return "UNKNOWN"
    name = getattr(status, "name", None)
    return str(name) if name is not None else str(status)


def _observe_scheduler_schedule(
    original: Callable[..., Any], scheduler: Any, *args: Any, **kwargs: Any
) -> Any:
    global _v2_sched_epoch, _v2_pending_refused_attempt
    if not _is_v2_detail():
        return original(scheduler, *args, **kwargs)
    _v2_sched_epoch += 1
    _v2_step_attempt_counts.clear()
    _v2_pending_refused_attempt = None
    try:
        result = original(scheduler, *args, **kwargs)
    finally:
        _v2_pending_refused_attempt = None
    manager = getattr(scheduler, "kv_cache_manager", None)
    pool = getattr(manager, "block_pool", None)
    snapshot = _pool_occupancy_snapshot(pool)
    if snapshot is not None:
        _emit(
            "pool-step-snapshot",
            allocation_epoch=_v2_sched_epoch,
            pool_snapshot=snapshot,
        )
    return result


def _observe_manager_init(
    original: Callable[..., Any], manager: Any, *args: Any, **kwargs: Any
) -> None:
    original(manager, *args, **kwargs)
    block_size = _block_size(manager)
    num_blocks = int(manager.kv_cache_config.num_blocks)
    if not _is_v2_detail():
        _emit(
            "kv-manager-qualified",
            block_size=block_size,
            manager_class=type(manager).__name__,
            num_blocks=num_blocks,
            token_capacity=block_size * num_blocks,
        )
        return
    _reset_v2_state()
    pool = getattr(manager, "block_pool", None)
    snapshot = _pool_occupancy_snapshot(pool)
    usable_blocks = (
        snapshot["usable_blocks"]
        if snapshot is not None
        else (
            int(pool.get_num_free_blocks())
            if pool is not None and hasattr(pool, "get_num_free_blocks")
            else num_blocks
        )
    )
    _emit(
        "kv-manager-qualified",
        block_size=block_size,
        enable_caching=bool(getattr(manager, "enable_caching", True)),
        manager_class=type(manager).__name__,
        num_blocks=num_blocks,
        token_capacity=block_size * num_blocks,
        usable_blocks=usable_blocks,
        usable_token_capacity=block_size * usable_blocks,
        watermark_blocks=int(getattr(manager, "watermark_blocks", 0)),
    )


def _observe_prefix_hit(
    original: Callable[..., Any], manager: Any, request: Any
) -> Any:
    result = original(manager, request)
    blocks, token_count, _shared_prefix_boundary = result
    block_ids = _flatten_block_ids(blocks)
    if not _is_v2_detail():
        _emit(
            "prefix-hit",
            block_ids=block_ids,
            request_id=str(request.request_id),
            token_count=int(token_count),
        )
        return result
    pool = getattr(manager, "block_pool", None)
    pool_blocks = getattr(pool, "blocks", None)
    refs_at_lookup: list[int] = []
    hashes_at_lookup: list[bool] = []
    if isinstance(pool_blocks, list):
        for bid in block_ids:
            blk = pool_blocks[bid]
            refs_at_lookup.append(int(blk.ref_cnt))
            hashes_at_lookup.append(_block_is_cached(pool, blk))
    _emit(
        "prefix-hit",
        allocation_epoch=_v2_sched_epoch,
        block_ids=block_ids,
        hashes_at_lookup=hashes_at_lookup,
        ref_counts_at_lookup=refs_at_lookup,
        request_id=str(request.request_id),
        token_count=int(token_count),
    )
    return result


_ALLOCATE_SLOTS_SIG = inspect.signature(
    lambda request,
    num_new_tokens,
    num_new_computed_tokens=0,
    new_computed_blocks=None,
    num_lookahead_tokens=0,
    num_external_computed_tokens=0,
    delay_cache_blocks=False,
    num_encoder_tokens=0,
    full_sequence_must_fit=False,
    reserved_blocks=0,
    has_scheduled_reqs=True: None
)


def _pre_reserve_demand(
    manager: Any,
    request: Any,
    bound: Mapping[str, Any],
    *,
    req_status: str,
) -> dict[str, Any]:
    pool = getattr(manager, "block_pool", None)
    coordinator = getattr(manager, "coordinator", None)
    free_blocks_before = (
        int(pool.get_num_free_blocks())
        if pool is not None and hasattr(pool, "get_num_free_blocks")
        else 0
    )
    reserved_blocks = int(bound["reserved_blocks"])
    has_scheduled_reqs = bool(bound["has_scheduled_reqs"])
    watermark_blocks = (
        int(getattr(manager, "watermark_blocks", 0))
        if has_scheduled_reqs and req_status in {"WAITING", "PREEMPTED"}
        else 0
    )
    new_computed_blocks = bound["new_computed_blocks"]
    prefix_block_ids = _flatten_block_ids(new_computed_blocks)
    pool_blocks = getattr(pool, "blocks", None)
    evictable_prefix_blocks = 0
    if isinstance(pool_blocks, list):
        for bid in prefix_block_ids:
            blk = pool_blocks[bid]
            if not getattr(blk, "is_null", False) and int(blk.ref_cnt) == 0:
                evictable_prefix_blocks += 1

    num_new_tokens = int(bound["num_new_tokens"])
    num_new_computed_tokens = int(bound["num_new_computed_tokens"])
    num_lookahead_tokens = int(bound["num_lookahead_tokens"])
    num_external_computed_tokens = int(bound["num_external_computed_tokens"])
    num_encoder_tokens = int(bound["num_encoder_tokens"])

    if coordinator is None or not hasattr(coordinator, "get_num_blocks_to_allocate"):
        block_size = _block_size(manager)
        est_new = -(-max(num_new_tokens, 0) // block_size) if num_new_tokens > 0 else 0
        return {
            "available_blocks": free_blocks_before - reserved_blocks,
            "evictable_prefix_blocks": evictable_prefix_blocks,
            "free_blocks_before": free_blocks_before,
            "new_blocks_needed": est_new,
            "prefix_block_ids": prefix_block_ids,
            "required_blocks": est_new + evictable_prefix_blocks + watermark_blocks,
            "reserved_blocks": reserved_blocks,
            "stage": "slot-allocation",
            "watermark_blocks": watermark_blocks,
        }

    empty_blocks = manager.empty_kv_cache_blocks.blocks
    new_comp_list = (
        new_computed_blocks.blocks
        if new_computed_blocks is not None
        else empty_blocks
    )
    max_model_len = int(manager.max_model_len)
    num_local_computed = (
        int(getattr(request, "num_computed_tokens", 0)) + num_new_computed_tokens
    )
    total_computed = min(
        num_local_computed + num_external_computed_tokens,
        max_model_len,
    )
    req_id = str(request.request_id)

    if bool(bound["full_sequence_must_fit"]):
        full_num_tokens = min(int(request.num_tokens), max_model_len)
        full_alloc = int(
            coordinator.get_num_blocks_to_allocate(
                request_id=req_id,
                num_tokens=full_num_tokens,
                new_computed_blocks=new_comp_list,
                num_encoder_tokens=num_encoder_tokens,
                total_computed_tokens=total_computed,
                num_local_computed_tokens=num_local_computed,
                num_tokens_main_model=full_num_tokens,
                apply_admission_cap=True,
            )
        )
        full_required = full_alloc + watermark_blocks
        if full_required > free_blocks_before:
            return {
                "available_blocks": free_blocks_before,
                "evictable_prefix_blocks": evictable_prefix_blocks,
                "free_blocks_before": free_blocks_before,
                "new_blocks_needed": max(0, full_alloc - evictable_prefix_blocks),
                "prefix_block_ids": prefix_block_ids,
                "required_blocks": full_required,
                "reserved_blocks": reserved_blocks,
                "stage": "full-sequence-admission",
                "watermark_blocks": watermark_blocks,
            }

    num_tokens_main = total_computed + num_new_tokens
    num_tokens_need_slot = min(num_tokens_main + num_lookahead_tokens, max_model_len)
    coord_alloc = int(
        coordinator.get_num_blocks_to_allocate(
            request_id=req_id,
            num_tokens=num_tokens_need_slot,
            new_computed_blocks=new_comp_list,
            num_encoder_tokens=num_encoder_tokens,
            total_computed_tokens=num_local_computed + num_external_computed_tokens,
            num_local_computed_tokens=num_local_computed,
            num_tokens_main_model=num_tokens_main,
        )
    )
    return {
        "available_blocks": free_blocks_before - reserved_blocks,
        "evictable_prefix_blocks": evictable_prefix_blocks,
        "free_blocks_before": free_blocks_before,
        "new_blocks_needed": max(0, coord_alloc - evictable_prefix_blocks),
        "prefix_block_ids": prefix_block_ids,
        "required_blocks": coord_alloc + watermark_blocks,
        "reserved_blocks": reserved_blocks,
        "stage": "slot-allocation",
        "watermark_blocks": watermark_blocks,
    }


def _observe_allocate_slots(
    original: Callable[..., Any],
    manager: Any,
    request: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    global _v2_next_attempt_id, _v2_pending_refused_attempt
    if not _is_v2_detail():
        result = original(manager, request, *args, **kwargs)
        block_ids = _flatten_block_ids(result)
        if block_ids:
            block_size = _block_size(manager)
            _emit(
                "allocation",
                block_ids=block_ids,
                request_id=str(request.request_id),
                token_count=len(block_ids) * block_size,
            )
        return result

    bound_args = _ALLOCATE_SLOTS_SIG.bind(request, *args, **kwargs)
    bound_args.apply_defaults()
    bound = bound_args.arguments

    computed_before = int(getattr(request, "num_computed_tokens", 0))
    _v2_next_attempt_id += 1
    attempt_id = _v2_next_attempt_id
    allocation_epoch = _v2_sched_epoch
    req_id = str(request.request_id)
    req_status = _request_status_name(request)
    attempt_index = _v2_step_attempt_counts.get(req_id, 0)
    _v2_step_attempt_counts[req_id] = attempt_index + 1
    preceding_refused = _v2_last_refused_by_req.get((allocation_epoch, req_id))
    correlation_id = f"vllm:epoch:{allocation_epoch}:attempt:{attempt_id}"
    block_size = _block_size(manager)
    demand = _pre_reserve_demand(manager, request, bound, req_status=req_status)

    _emit(
        "reserve-attempt",
        allocation_epoch=allocation_epoch,
        attempt_id=attempt_id,
        attempt_index=attempt_index,
        available_blocks=demand["available_blocks"],
        correlation_id=correlation_id,
        evictable_prefix_blocks=demand["evictable_prefix_blocks"],
        free_blocks_before=demand["free_blocks_before"],
        new_blocks_needed=demand["new_blocks_needed"],
        num_new_computed_tokens=int(bound["num_new_computed_tokens"]),
        num_new_tokens=int(bound["num_new_tokens"]),
        preceding_refused_attempt_id=preceding_refused,
        prefix_block_ids=demand["prefix_block_ids"],
        request_id=req_id,
        request_status=req_status,
        required_blocks=demand["required_blocks"],
        reserved_blocks=demand["reserved_blocks"],
        stage=demand["stage"],
        watermark_blocks=demand["watermark_blocks"],
    )

    context = {
        "allocation_emitted": False,
        "allocation_epoch": allocation_epoch,
        "attempt_id": attempt_id,
        "block_size": block_size,
        "correlation_id": correlation_id,
        "num_new_computed_tokens": int(bound["num_new_computed_tokens"]),
        "request_id": req_id,
    }
    token = _v2_active_attempt.set(context)
    try:
        result = original(manager, request, *args, **kwargs)
    finally:
        _v2_active_attempt.reset(token)

    allocated_ids = _flatten_block_ids(result)
    pool = getattr(manager, "block_pool", None)
    if allocated_ids and not context["allocation_emitted"]:
        pool_blocks = getattr(pool, "blocks", None)
        refs_after = (
            [int(pool_blocks[bid].ref_cnt) for bid in allocated_ids]
            if isinstance(pool_blocks, list)
            else [1] * len(allocated_ids)
        )
        hashes_after = (
            [_block_is_cached(pool, pool_blocks[bid]) for bid in allocated_ids]
            if isinstance(pool_blocks, list)
            else [False] * len(allocated_ids)
        )
        _emit(
            "allocation",
            allocation_epoch=allocation_epoch,
            attempt_id=attempt_id,
            block_ids=allocated_ids,
            correlation_id=correlation_id,
            hashes_after=hashes_after,
            hashes_before=[False] * len(allocated_ids),
            ref_counts_after=refs_after,
            ref_counts_before=[0] * len(allocated_ids),
            request_id=req_id,
            token_count=len(allocated_ids) * block_size,
        )

    free_blocks_after = (
        int(pool.get_num_free_blocks())
        if pool is not None and hasattr(pool, "get_num_free_blocks")
        else demand["free_blocks_before"]
    )
    outcome = "admitted" if result is not None else "refused"
    if outcome == "admitted" and _is_v3_detail():
        num_new_tokens = int(bound["num_new_tokens"])
        if num_new_tokens > 0:
            try:
                active_block_ids = _flatten_block_ids(manager.get_blocks(req_id))
            except KeyError:
                active_block_ids = list(allocated_ids)
            pool_blocks = getattr(pool, "blocks", None)
            active_refs = (
                [int(pool_blocks[bid].ref_cnt) for bid in active_block_ids]
                if isinstance(pool_blocks, list)
                else [1] * len(active_block_ids)
            )
            active_hashes = (
                [_block_is_cached(pool, pool_blocks[bid]) for bid in active_block_ids]
                if isinstance(pool_blocks, list)
                else [False] * len(active_block_ids)
            )
            write_start = computed_before + int(bound["num_new_computed_tokens"])
            write_end = write_start + num_new_tokens
            _emit(
                "slot-write",
                allocation_epoch=allocation_epoch,
                attempt_id=attempt_id,
                block_ids=active_block_ids,
                correlation_id=correlation_id,
                hashes_after=active_hashes,
                num_new_tokens=num_new_tokens,
                ref_counts_after=active_refs,
                request_id=req_id,
                token_count=num_new_tokens,
                token_end=write_end,
                token_start=write_start,
            )
    if outcome == "refused":
        _v2_last_refused_by_req[(allocation_epoch, req_id)] = attempt_id
        if req_status == "RUNNING":
            _v2_pending_refused_attempt = {
                "allocation_epoch": allocation_epoch,
                "attempt_id": attempt_id,
                "correlation_id": correlation_id,
                "request_id": req_id,
            }
    _emit(
        "reserve-outcome",
        allocated_block_ids=allocated_ids,
        allocation_epoch=allocation_epoch,
        attempt_id=attempt_id,
        correlation_id=correlation_id,
        free_blocks_after=free_blocks_after,
        outcome=outcome,
        pool_snapshot=_pool_occupancy_snapshot(pool),
        request_id=req_id,
        request_status=req_status,
    )
    return result


def _observe_pool_touch(
    original: Callable[..., Any], pool: Any, blocks: Iterable[Any]
) -> Any:
    if not _is_v2_detail():
        return original(pool, blocks)
    block_list = list(blocks)
    non_null = [blk for blk in block_list if not getattr(blk, "is_null", False)]
    refs_before = [int(blk.ref_cnt) for blk in non_null]
    hashes_before = [_block_is_cached(pool, blk) for blk in non_null]
    result = original(pool, block_list)
    if not non_null:
        return result
    refs_after = [int(blk.ref_cnt) for blk in non_null]
    hashes_after = [_block_is_cached(pool, blk) for blk in non_null]
    active = _v2_active_attempt.get()
    block_size = (
        int(active["block_size"])
        if active is not None
        else int(getattr(pool, "hash_block_size", 1))
    )
    computed_tokens = (
        int(active["num_new_computed_tokens"])
        if active is not None and int(active["num_new_computed_tokens"]) > 0
        else len(non_null) * block_size
    )
    _emit(
        "pool-touch",
        allocation_epoch=(
            int(active["allocation_epoch"]) if active is not None else _v2_sched_epoch
        ),
        attempt_id=(int(active["attempt_id"]) if active is not None else None),
        block_ids=[int(blk.block_id) for blk in non_null],
        correlation_id=(active["correlation_id"] if active is not None else None),
        hashes_after=hashes_after,
        hashes_before=hashes_before,
        ref_counts_after=refs_after,
        ref_counts_before=refs_before,
        request_id=(active["request_id"] if active is not None else None),
        token_count=computed_tokens,
    )
    return result


def _observe_get_new_blocks(
    original: Callable[..., Any], pool: Any, num_blocks: int
) -> Any:
    if not _is_v2_detail():
        return original(pool, num_blocks)
    result = original(pool, num_blocks)
    non_null = [blk for blk in result if not getattr(blk, "is_null", False)]
    if not non_null:
        return result
    active = _v2_active_attempt.get()
    if active is not None:
        active["allocation_emitted"] = True
        block_size = int(active["block_size"])
    else:
        block_size = int(getattr(pool, "hash_block_size", 1))
    _emit(
        "allocation",
        allocation_epoch=(
            int(active["allocation_epoch"]) if active is not None else _v2_sched_epoch
        ),
        attempt_id=(int(active["attempt_id"]) if active is not None else None),
        block_ids=[int(blk.block_id) for blk in non_null],
        correlation_id=(active["correlation_id"] if active is not None else None),
        hashes_after=[_block_is_cached(pool, blk) for blk in non_null],
        hashes_before=[False] * len(non_null),
        ref_counts_after=[int(blk.ref_cnt) for blk in non_null],
        ref_counts_before=[0] * len(non_null),
        request_id=(active["request_id"] if active is not None else None),
        token_count=len(non_null) * block_size,
    )
    return result


_CACHE_FULL_BLOCKS_SIG = inspect.signature(
    lambda request,
    blocks,
    num_cached_blocks,
    num_full_blocks,
    block_size,
    kv_cache_group_id,
    block_mask=None: None
)


def _observe_cache_full_blocks(
    original: Callable[..., Any], pool: Any, *args: Any, **kwargs: Any
) -> Any:
    if not _is_v2_detail():
        return original(pool, *args, **kwargs)
    bound_args = _CACHE_FULL_BLOCKS_SIG.bind(*args, **kwargs)
    bound_args.apply_defaults()
    bound = bound_args.arguments
    num_cached = int(bound["num_cached_blocks"])
    num_full = int(bound["num_full_blocks"])
    if num_cached >= num_full:
        return original(pool, *args, **kwargs)
    blocks = bound["blocks"]
    block_mask = bound["block_mask"]
    block_size = int(bound["block_size"])
    request = bound["request"]

    candidates: list[tuple[int, Any, int, bool]] = []
    for offset, blk in enumerate(blocks[num_cached:num_full]):
        if getattr(blk, "is_null", False):
            continue
        if block_mask is not None and not block_mask[offset]:
            continue
        candidates.append(
            (
                num_cached + offset,
                blk,
                int(blk.ref_cnt),
                _block_is_cached(pool, blk),
            )
        )
    result = original(pool, *args, **kwargs)
    committed = [
        (idx, blk, ref_before, hash_before, int(blk.ref_cnt), _block_is_cached(pool, blk))
        for idx, blk, ref_before, hash_before in candidates
        if not hash_before and _block_is_cached(pool, blk)
    ]
    if not committed:
        return result
    active = _v2_active_attempt.get()
    first_idx = committed[0][0]
    last_idx = committed[-1][0]
    _emit(
        "hash-commit",
        allocation_epoch=(
            int(active["allocation_epoch"]) if active is not None else _v2_sched_epoch
        ),
        attempt_id=(int(active["attempt_id"]) if active is not None else None),
        block_ids=[int(entry[1].block_id) for entry in committed],
        block_indices=[entry[0] for entry in committed],
        correlation_id=(active["correlation_id"] if active is not None else None),
        hashes_after=[entry[5] for entry in committed],
        hashes_before=[entry[3] for entry in committed],
        ref_counts_after=[entry[4] for entry in committed],
        ref_counts_before=[entry[2] for entry in committed],
        request_id=str(request.request_id),
        token_count=len(committed) * block_size,
        token_end=(last_idx + 1) * block_size,
        token_start=first_idx * block_size,
    )
    return result


def _observe_pop_blocks_for_free(
    original: Callable[..., Any], manager: Any, request: Any
) -> Any:
    result = original(manager, request)
    if _is_v2_detail() and result:
        req_id = str(request.request_id)
        block_size = _block_size(manager)
        for blk in result:
            if not getattr(blk, "is_null", False):
                _v2_deferred_block_owners[id(blk)] = (req_id, block_size)
    return result


def _observe_free(
    original: Callable[..., Any], manager: Any, request: Any
) -> Any:
    global _v2_next_release_seq
    request_id = str(request.request_id)
    if not _is_v2_detail():
        try:
            block_ids = _flatten_freed_block_ids(manager.get_blocks(request_id))
        except KeyError:
            block_ids = []
        result = original(manager, request)
        if block_ids:
            _emit(
                "release",
                block_ids=block_ids,
                request_id=request_id,
                token_count=len(block_ids) * _block_size(manager),
            )
        return result

    block_size = _block_size(manager)
    preempt = _v2_active_preemption.get()
    if preempt is not None:
        correlation_id = preempt["correlation_id"]
        trigger_attempt_id = preempt["trigger_attempt_id"]
        allocation_epoch = int(preempt["allocation_epoch"])
        release_cause = "preemption-release"
    else:
        _v2_next_release_seq += 1
        allocation_epoch = _v2_sched_epoch
        correlation_id = f"vllm:epoch:{allocation_epoch}:release:{_v2_next_release_seq}"
        trigger_attempt_id = None
        release_cause = "request-release"

    context = {
        "allocation_epoch": allocation_epoch,
        "block_size": block_size,
        "correlation_id": correlation_id,
        "emitted": False,
        "release_cause": release_cause,
        "request_id": request_id,
        "trigger_attempt_id": trigger_attempt_id,
    }
    try:
        fallback_ids = _flatten_freed_block_ids(manager.get_blocks(request_id))
    except KeyError:
        fallback_ids = []
    token = _v2_active_free_request.set(context)
    try:
        result = original(manager, request)
    finally:
        _v2_active_free_request.reset(token)

    if fallback_ids and not context["emitted"]:
        pool = getattr(manager, "block_pool", None)
        pool_blocks = getattr(pool, "blocks", None)
        caching = bool(getattr(pool, "enable_caching", False))
        refs_after = (
            [int(pool_blocks[bid].ref_cnt) for bid in fallback_ids]
            if isinstance(pool_blocks, list)
            else [0] * len(fallback_ids)
        )
        hashes_after = (
            [_block_is_cached(pool, pool_blocks[bid]) for bid in fallback_ids]
            if isinstance(pool_blocks, list)
            else [False] * len(fallback_ids)
        )
        _emit(
            "release",
            allocation_epoch=allocation_epoch,
            block_ids=fallback_ids,
            correlation_id=correlation_id,
            hashes_after=hashes_after,
            hashes_before=hashes_after,
            pool_snapshot=_pool_occupancy_snapshot(pool),
            ref_counts_after=refs_after,
            ref_counts_before=[val + 1 for val in refs_after],
            release_cause=release_cause,
            request_id=request_id,
            retained_in_cache=[bool(caching and h) for h in hashes_after],
            token_count=len(fallback_ids) * block_size,
            trigger_attempt_id=trigger_attempt_id,
        )
    return result


def _observe_free_blocks(
    original: Callable[..., Any], pool: Any, ordered_blocks: Iterable[Any]
) -> Any:
    global _v2_next_release_seq
    if not _is_v2_detail():
        return original(pool, ordered_blocks)
    block_list = list(ordered_blocks)
    non_null = [blk for blk in block_list if not getattr(blk, "is_null", False)]
    refs_before = [int(blk.ref_cnt) for blk in non_null]
    hashes_before = [_block_is_cached(pool, blk) for blk in non_null]
    result = original(pool, block_list)
    if not non_null:
        return result
    refs_after = [int(blk.ref_cnt) for blk in non_null]
    hashes_after = [_block_is_cached(pool, blk) for blk in non_null]
    caching = bool(getattr(pool, "enable_caching", False))
    retained_in_cache = [bool(caching and h) for h in hashes_after]

    active_free = _v2_active_free_request.get()
    if active_free is not None:
        active_free["emitted"] = True
        request_id = active_free["request_id"]
        block_size = int(active_free["block_size"])
        allocation_epoch = int(active_free["allocation_epoch"])
        correlation_id = active_free["correlation_id"]
        trigger_attempt_id = active_free["trigger_attempt_id"]
        release_cause = active_free["release_cause"]
    else:
        owner_info = _v2_deferred_block_owners.get(id(non_null[0]))
        for blk in non_null:
            _v2_deferred_block_owners.pop(id(blk), None)
        if owner_info is None:
            return result
        request_id, block_size = owner_info
        _v2_next_release_seq += 1
        allocation_epoch = _v2_sched_epoch
        correlation_id = f"vllm:epoch:{allocation_epoch}:release:{_v2_next_release_seq}"
        trigger_attempt_id = None
        release_cause = "deferred-request-release"

    _emit(
        "release",
        allocation_epoch=allocation_epoch,
        block_ids=[int(blk.block_id) for blk in non_null],
        correlation_id=correlation_id,
        hashes_after=hashes_after,
        hashes_before=hashes_before,
        pool_snapshot=_pool_occupancy_snapshot(pool),
        ref_counts_after=refs_after,
        ref_counts_before=refs_before,
        release_cause=release_cause,
        request_id=request_id,
        retained_in_cache=retained_in_cache,
        token_count=len(non_null) * block_size,
        trigger_attempt_id=trigger_attempt_id,
    )
    return result


def _observe_eviction(
    original: Callable[..., Any], pool: Any, block: Any
) -> bool:
    block_id = int(block.block_id)
    if not _is_v2_detail():
        result = bool(original(pool, block))
        if result:
            _emit(
                "eviction",
                block_ids=[block_id],
                request_id=None,
                token_count=int(pool.hash_block_size),
                reason="prefix-cache-capacity",
            )
        return result

    ref_before = int(getattr(block, "ref_cnt", 0))
    hash_before = _block_is_cached(pool, block)
    result = bool(original(pool, block))
    if result:
        active = _v2_active_attempt.get()
        block_size = (
            int(active["block_size"])
            if active is not None
            else int(getattr(pool, "hash_block_size", 1))
        )
        _emit(
            "eviction",
            allocation_epoch=(
                int(active["allocation_epoch"])
                if active is not None
                else _v2_sched_epoch
            ),
            attempt_id=(int(active["attempt_id"]) if active is not None else None),
            block_ids=[block_id],
            correlation_id=(
                active["correlation_id"] if active is not None else None
            ),
            evicting_request_id=(
                active["request_id"] if active is not None else None
            ),
            hashes_after=[_block_is_cached(pool, block)],
            hashes_before=[hash_before],
            reason="prefix-cache-capacity",
            ref_counts_after=[int(getattr(block, "ref_cnt", 0))],
            ref_counts_before=[ref_before],
            request_id=None,
            token_count=block_size,
        )
    return result


def _observe_preemption(
    original: Callable[..., Any],
    scheduler: Any,
    request: Any,
    timestamp: float,
    *,
    drop_stale_output: bool = False,
) -> Any:
    global _v2_pending_refused_attempt
    request_id = str(request.request_id)
    try:
        block_ids = _flatten_block_ids(
            scheduler.kv_cache_manager.get_blocks(request_id)
        )
    except KeyError:
        block_ids = []
    block_size = _block_size(scheduler.kv_cache_manager)
    if not _is_v2_detail():
        result = original(
            scheduler,
            request,
            timestamp,
            drop_stale_output=drop_stale_output,
        )
        _emit(
            "preemption",
            block_ids=block_ids,
            request_id=request_id,
            token_count=len(block_ids) * block_size,
            reason="scheduler-recompute",
        )
        return result

    recomputed_tokens = int(
        getattr(request, "num_computed_tokens", len(block_ids) * block_size)
    )
    pending = _v2_pending_refused_attempt
    _v2_pending_refused_attempt = None
    allocation_epoch = (
        int(pending["allocation_epoch"]) if pending is not None else _v2_sched_epoch
    )
    trigger_attempt_id = (
        int(pending["attempt_id"]) if pending is not None else None
    )
    trigger_request_id = (
        str(pending["request_id"]) if pending is not None else None
    )
    correlation_id = (
        str(pending["correlation_id"])
        if pending is not None
        else f"vllm:epoch:{allocation_epoch}:preempt:{request_id}"
    )
    preempt_ctx = {
        "allocation_epoch": allocation_epoch,
        "correlation_id": correlation_id,
        "preempted_request_id": request_id,
        "trigger_attempt_id": trigger_attempt_id,
        "trigger_request_id": trigger_request_id,
    }
    token = _v2_active_preemption.set(preempt_ctx)
    try:
        result = original(
            scheduler,
            request,
            timestamp,
            drop_stale_output=drop_stale_output,
        )
    finally:
        _v2_active_preemption.reset(token)

    _emit(
        "preemption",
        allocation_epoch=allocation_epoch,
        block_ids=block_ids,
        correlation_id=correlation_id,
        reason="scheduler-recompute",
        recomputed_tokens=recomputed_tokens,
        request_id=request_id,
        token_count=len(block_ids) * block_size,
        trigger_attempt_id=trigger_attempt_id,
        trigger_request_id=trigger_request_id,
    )
    return result


def _observe_request_finish(
    original: Callable[..., Any], scheduler: Any, request: Any, *args: Any, **kwargs: Any
) -> Any:
    result = original(scheduler, request, *args, **kwargs)
    _emit(
        "request-final-counters",
        num_preemptions=int(request.num_preemptions),
        request_id=str(request.request_id),
    )
    return result


def _observe_worker_load(
    original: Callable[..., Any], worker: Any, *args: Any, **kwargs: Any
) -> Any:
    global _worker_qualified
    import torch

    cuda_available_before = bool(torch.cuda.is_available())
    cuda_memory_allocated_before = (
        int(torch.cuda.memory_allocated()) if cuda_available_before else 0
    )
    result = original(worker, *args, **kwargs)
    if not _worker_qualified:
        cuda_available_after = bool(torch.cuda.is_available())
        cuda_memory_allocated_after = (
            int(torch.cuda.memory_allocated()) if cuda_available_after else 0
        )
        runner = worker.model_runner
        model = runner.get_model()
        parameter_devices = sorted(
            {str(parameter.device) for parameter in model.parameters()}
        )
        _emit(
            "worker-qualified",
            cuda_available_after=cuda_available_after,
            cuda_available_before=cuda_available_before,
            cuda_memory_allocated_after=cuda_memory_allocated_after,
            cuda_memory_allocated_before=cuda_memory_allocated_before,
            model_class=type(model).__name__,
            model_runner_class=type(runner).__name__,
            parameter_devices=parameter_devices,
            worker_class=type(worker).__name__,
        )
        _worker_qualified = True
    return result


def _observe_dispatch_capture(
    original: Callable[..., Any], capturer: Any, layer_id: int, topk_ids: Any
) -> Any:
    global _dispatch_qualified
    if not _dispatch_qualified:
        _emit(
            "dispatch-qualified",
            capture_class=type(capturer).__name__,
            capture_source="post-selection-router-output",
            selected_experts_unchanged=True,
        )
        _dispatch_qualified = True
    return original(capturer, layer_id, topk_ids)


def _observe_bind_routed_experts_capturer(
    original: Callable[..., Any],
    runner: Any,
    capturer: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Allow vLLM 0.27.1+ CPU monolithic MoE layers observed by _observe_cpu_select."""

    from vllm.model_executor.layers.fused_moe import cpu_fused_moe
    from vllm.model_executor.layers.fused_moe.layer import MoERunner

    cpu_types: tuple[type[Any], ...] = tuple(
        cls
        for cls in (
            getattr(cpu_fused_moe, "CPUFusedMOE", None),
            getattr(cpu_fused_moe, "SGLFusedMOE", None),
        )
        if isinstance(cls, type)
    )
    layers = [
        module
        for module in runner.model.modules()
        if isinstance(module, MoERunner)
    ]
    if (
        cpu_types
        and layers
        and all(
            bool(getattr(module._quant_method, "is_monolithic", False))
            and isinstance(
                getattr(module._quant_method, "cpu_fused_moe", None),
                cpu_types,
            )
            for module in layers
        )
    ):
        return None
    return original(runner, capturer, *args, **kwargs)


def _observe_capturer_init(
    original: Callable[..., Any], runner: Any, *args: Any, **kwargs: Any
) -> Any:
    global _active_dispatch_capturer, _cpu_layer_ids
    result = original(runner, *args, **kwargs)
    from vllm.model_executor.layers.fused_moe.layer import MoERunner

    layers = [
        module for module in runner.model.modules() if isinstance(module, MoERunner)
    ]
    layer_ids = [int(module.layer_id) for module in layers]
    if not layers or len(layer_ids) != len(set(layer_ids)):
        raise RuntimeError("vLLM CPU oracle could not identify unique MoE layers")
    _cpu_layer_ids = {
        id(module.routed_experts): layer_id
        for module, layer_id in zip(layers, layer_ids, strict=True)
    }
    _active_dispatch_capturer = runner.routed_experts_capturer
    _emit(
        "dispatch-path-qualified",
        capture_source="cpu-monolithic-select-experts-return",
        layer_ids=layer_ids,
        selected_experts_unchanged=True,
    )
    return result


def _observe_cpu_moe_call(
    original: Callable[..., Any], cpu_moe: Any, layer: Any, *args: Any, **kwargs: Any
) -> Any:
    if _active_dispatch_capturer is None:
        return original(cpu_moe, layer, *args, **kwargs)
    layer_id = _cpu_layer_ids.get(id(layer))
    if layer_id is None:
        raise RuntimeError("vLLM CPU oracle saw an unmapped routed-expert layer")
    token = _active_cpu_layer_id.set(layer_id)
    try:
        return original(cpu_moe, layer, *args, **kwargs)
    finally:
        _active_cpu_layer_id.reset(token)


def _observe_cpu_select(
    original: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    result = original(*args, **kwargs)
    if not isinstance(result, tuple) or len(result) != 2:
        raise RuntimeError("vLLM CPU select_experts returned an unexpected value")
    if _active_dispatch_capturer is None:
        return result
    layer_id = _active_cpu_layer_id.get()
    if layer_id is None:
        raise RuntimeError("vLLM CPU dispatch capture has no active layer context")
    _active_dispatch_capturer.capture(layer_id, result[1])
    return result


def _observe_runner_model_forward(
    original: Callable[..., Any],
    runner: Any,
    translated: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    result = original(runner, translated, *args, **kwargs)
    if not oracle_enabled() or not _is_v3_detail():
        return result
    record = getattr(translated, "record", None)
    dims = getattr(runner, "dims", None)
    if record is None or dims is None:
        return result
    num_layers = int(dims.num_layers)
    per_layer_token_kv_bytes = (
        2
        * int(dims.num_kv_heads)
        * int(dims.head_size)
        * int(dims.kv_dtype_bytes)
    )
    aggregate_token_kv_bytes = num_layers * per_layer_token_kv_bytes
    scheduled_rows = [
        {
            "context_length": int(row.context_length),
            "num_cached_tokens": int(row.num_cached_tokens),
            "num_new_tokens": int(row.num_new_tokens),
            "phase": str(row.phase.value),
            "request_id": str(row.request_id),
            "write_bytes": int(row.num_new_tokens) * aggregate_token_kv_bytes,
        }
        for row in record.scheduled
    ]
    _emit(
        "runner-kv-step",
        aggregate_token_kv_bytes=aggregate_token_kv_bytes,
        allocation_epoch=_v2_sched_epoch,
        num_layers=num_layers,
        per_layer_token_kv_bytes=per_layer_token_kv_bytes,
        scheduled=scheduled_rows,
        step_index=int(record.step_index),
    )
    return result


def _install_around(owner: Any, name: str, observer: Callable[..., Any]) -> None:
    original = getattr(owner, name)

    def wrapped(instance: Any, *args: Any, **kwargs: Any) -> Any:
        return observer(original, instance, *args, **kwargs)

    wrapped.__name__ = original.__name__
    wrapped.__doc__ = original.__doc__
    setattr(owner, name, wrapped)


def register_oracle_hooks() -> None:
    """vLLM general-plugin entry point, inert unless explicitly enabled."""

    global _hooks_registered, _registered_kv_detail
    if not oracle_enabled():
        return
    scope = _oracle_scope()
    detail = oracle_kv_detail()
    if scope == "full" and (
        os.environ.get("SIMLLM_VLLM_WORKER_MODE") == "skeleton"
        or os.environ.get("SIMLLM_VLLM_MODE") in {"paced", "virtual"}
    ):
        raise RuntimeError("vLLM framework observation and simulation are exclusive")
    if _hooks_registered:
        return
    _log_path().parent.mkdir(parents=True, exist_ok=True)

    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler

    from simllm.adapters.vllm.worker import SimModelRunner

    for owner, name, observer in (
        (KVCacheManager, "__init__", _observe_manager_init),
        (KVCacheManager, "get_computed_blocks", _observe_prefix_hit),
        (KVCacheManager, "allocate_slots", _observe_allocate_slots),
        (KVCacheManager, "free", _observe_free),
        (KVCacheManager, "pop_blocks_for_free", _observe_pop_blocks_for_free),
        (BlockPool, "_maybe_evict_cached_block", _observe_eviction),
        (BlockPool, "touch", _observe_pool_touch),
        (BlockPool, "get_new_blocks", _observe_get_new_blocks),
        (BlockPool, "cache_full_blocks", _observe_cache_full_blocks),
        (BlockPool, "free_blocks", _observe_free_blocks),
        (Scheduler, "schedule", _observe_scheduler_schedule),
        (Scheduler, "_preempt_request", _observe_preemption),
        (Scheduler, "_free_request", _observe_request_finish),
        (SimModelRunner, "_model_forward", _observe_runner_model_forward),
    ):
        _install_around(owner, name, observer)
    if scope == "full":
        from vllm.model_executor.layers.fused_moe import cpu_fused_moe
        from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
            RoutedExpertsCapturer,
        )
        from vllm.v1.worker.cpu_worker import CPUWorker
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner

        full_hooks: list[tuple[Any, str, Callable[..., Any]]] = [
            (CPUWorker, "load_model", _observe_worker_load),
            (GPUModelRunner, "init_routed_experts_capturer", _observe_capturer_init),
            (cpu_fused_moe.CPUFusedMOE, "__call__", _observe_cpu_moe_call),
            (RoutedExpertsCapturer, "capture", _observe_dispatch_capture),
        ]
        if hasattr(GPUModelRunner, "_bind_routed_experts_capturer"):
            full_hooks.append(
                (
                    GPUModelRunner,
                    "_bind_routed_experts_capturer",
                    _observe_bind_routed_experts_capturer,
                )
            )
        if hasattr(cpu_fused_moe, "SGLFusedMOE"):
            full_hooks.append(
                (cpu_fused_moe.SGLFusedMOE, "__call__", _observe_cpu_moe_call)
            )
        for owner, name, observer in full_hooks:
            _install_around(owner, name, observer)
        original_select = cpu_fused_moe.select_experts

        def observed_select(*args: Any, **kwargs: Any) -> Any:
            return _observe_cpu_select(original_select, *args, **kwargs)

        cpu_fused_moe.select_experts = observed_select
    _hooks_registered = True
    _registered_kv_detail = detail
    if detail == "v1":
        if scope == "full":
            _emit("plugin-active", process_id=os.getpid())
        else:
            _emit("plugin-active", process_id=os.getpid(), scope=scope)
    else:
        _emit(
            "plugin-active",
            kv_detail=detail,
            process_id=os.getpid(),
            scope=scope,
        )
