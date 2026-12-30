"""Unit coverage for VLLM-44 reserve correlation and VLLM-47 BlockPool ownership."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from simllm.adapters.vllm import (
    ORACLE_KV_DETAIL_ENV,
    ORACLE_LOG_ENV,
    ORACLE_OBSERVATION_SCHEMA,
    ORACLE_OBSERVATION_SCHEMA_V2,
    VLLM_KV_PROJECTION_SCHEMA,
    VLLM_KV_PROJECTION_SCHEMA_V2,
    VllmKvGeometry,
    normalize_vllm_kv_events,
    oracle_kv_detail,
    vllm_kv_projection_to_json,
)
from simllm.adapters.vllm import oracle as oracle_mod
from simllm.core import KvBlockState, KvCacheAction, KvLifecycleLedger


def _geometry(capacity_blocks: int = 8) -> VllmKvGeometry:
    return VllmKvGeometry(
        pool_id="vllm:kv:rank0",
        block_tokens=16,
        capacity_blocks=capacity_blocks,
        num_layers=4,
        num_kv_heads=2,
        head_size=8,
        dtype="bfloat16",
        dtype_bytes=2,
        placement_epoch=0,
    )


def _v2_row(kind: str, **fields: object) -> dict[str, object]:
    return {"schema": ORACLE_OBSERVATION_SCHEMA_V2, "kind": kind, **fields}


def _shared_live_prefix_v2_sidecar() -> list[dict[str, object]]:
    """Synthetic v2 sidecar exercising exclusive, shared RETAIN, and cached TOUCH."""

    return [
        _v2_row(
            "kv-manager-qualified",
            block_size=16,
            enable_caching=True,
            manager_class="KVCacheManager",
            num_blocks=8,
            token_capacity=128,
            usable_blocks=7,
            usable_token_capacity=112,
            watermark_blocks=0,
        ),
        _v2_row(
            "request-mapping",
            group_index=0,
            mappings=[
                {"internal_request_id": "eng-r0", "request_id": "r0"},
                {"internal_request_id": "eng-r1", "request_id": "r1"},
                {"internal_request_id": "eng-r2", "request_id": "r2"},
            ],
        ),
        # Step 1: r0 allocates [1, 2, 3], hashes [1, 2], leaves [3] unhashed.
        _v2_row(
            "reserve-attempt",
            allocation_epoch=1,
            attempt_id=1,
            attempt_index=0,
            available_blocks=7,
            correlation_id="vllm:epoch:1:attempt:1",
            evictable_prefix_blocks=0,
            free_blocks_before=7,
            new_blocks_needed=3,
            num_new_computed_tokens=0,
            num_new_tokens=36,
            preceding_refused_attempt_id=None,
            prefix_block_ids=[],
            request_id="eng-r0",
            request_status="WAITING",
            required_blocks=3,
            reserved_blocks=0,
            stage="slot-allocation",
            watermark_blocks=0,
        ),
        _v2_row(
            "allocation",
            allocation_epoch=1,
            attempt_id=1,
            block_ids=[1, 2, 3],
            correlation_id="vllm:epoch:1:attempt:1",
            hashes_after=[False, False, False],
            hashes_before=[False, False, False],
            ref_counts_after=[1, 1, 1],
            ref_counts_before=[0, 0, 0],
            request_id="eng-r0",
            token_count=48,
        ),
        _v2_row(
            "hash-commit",
            allocation_epoch=1,
            attempt_id=1,
            block_ids=[1, 2],
            block_indices=[0, 1],
            correlation_id="vllm:epoch:1:attempt:1",
            hashes_after=[True, True],
            hashes_before=[False, False],
            ref_counts_after=[1, 1],
            ref_counts_before=[1, 1],
            request_id="eng-r0",
            token_count=32,
            token_end=32,
            token_start=0,
        ),
        _v2_row(
            "reserve-outcome",
            allocated_block_ids=[1, 2, 3],
            allocation_epoch=1,
            attempt_id=1,
            correlation_id="vllm:epoch:1:attempt:1",
            free_blocks_after=4,
            outcome="admitted",
            pool_snapshot={
                "free_unhashed_blocks": 4,
                "live_blocks": 3,
                "reclaimable_cached_blocks": 0,
                "usable_blocks": 7,
            },
            request_id="eng-r0",
            request_status="WAITING",
        ),
        # Step 2: r1 hits live [1, 2] (ref 1 -> 2, RETAIN) and allocates [4].
        _v2_row(
            "prefix-hit",
            allocation_epoch=2,
            block_ids=[1, 2],
            hashes_at_lookup=[True, True],
            ref_counts_at_lookup=[1, 1],
            request_id="eng-r1",
            token_count=32,
        ),
        _v2_row(
            "reserve-attempt",
            allocation_epoch=2,
            attempt_id=2,
            attempt_index=0,
            available_blocks=4,
            correlation_id="vllm:epoch:2:attempt:2",
            evictable_prefix_blocks=0,
            free_blocks_before=4,
            new_blocks_needed=1,
            num_new_computed_tokens=32,
            num_new_tokens=4,
            preceding_refused_attempt_id=None,
            prefix_block_ids=[1, 2],
            request_id="eng-r1",
            request_status="WAITING",
            required_blocks=1,
            reserved_blocks=0,
            stage="slot-allocation",
            watermark_blocks=0,
        ),
        _v2_row(
            "pool-touch",
            allocation_epoch=2,
            attempt_id=2,
            block_ids=[1, 2],
            correlation_id="vllm:epoch:2:attempt:2",
            hashes_after=[True, True],
            hashes_before=[True, True],
            ref_counts_after=[2, 2],
            ref_counts_before=[1, 1],
            request_id="eng-r1",
            token_count=32,
        ),
        _v2_row(
            "allocation",
            allocation_epoch=2,
            attempt_id=2,
            block_ids=[4],
            correlation_id="vllm:epoch:2:attempt:2",
            hashes_after=[False],
            hashes_before=[False],
            ref_counts_after=[1],
            ref_counts_before=[0],
            request_id="eng-r1",
            token_count=16,
        ),
        _v2_row(
            "reserve-outcome",
            allocated_block_ids=[4],
            allocation_epoch=2,
            attempt_id=2,
            correlation_id="vllm:epoch:2:attempt:2",
            free_blocks_after=3,
            outcome="admitted",
            pool_snapshot={
                "free_unhashed_blocks": 3,
                "live_blocks": 4,
                "reclaimable_cached_blocks": 0,
                "usable_blocks": 7,
            },
            request_id="eng-r1",
            request_status="WAITING",
        ),
        # r1 finishes while r0 is live: [4] -> FREE, [2, 1] -> ref=1 (no FREE).
        _v2_row(
            "release",
            allocation_epoch=2,
            block_ids=[4, 2, 1],
            correlation_id="vllm:epoch:2:release:1",
            hashes_after=[False, True, True],
            hashes_before=[False, True, True],
            pool_snapshot={
                "free_unhashed_blocks": 4,
                "live_blocks": 3,
                "reclaimable_cached_blocks": 0,
                "usable_blocks": 7,
            },
            ref_counts_after=[0, 1, 1],
            ref_counts_before=[1, 2, 2],
            release_cause="request-release",
            request_id="eng-r1",
            retained_in_cache=[False, True, True],
            token_count=48,
            trigger_attempt_id=None,
        ),
        # r0 finishes: [3] -> FREE, [2, 1] -> ref=0 RECLAIMABLE (no FREE).
        _v2_row(
            "release",
            allocation_epoch=3,
            block_ids=[3, 2, 1],
            correlation_id="vllm:epoch:3:release:2",
            hashes_after=[False, True, True],
            hashes_before=[False, True, True],
            pool_snapshot={
                "free_unhashed_blocks": 5,
                "live_blocks": 0,
                "reclaimable_cached_blocks": 2,
                "usable_blocks": 7,
            },
            ref_counts_after=[0, 0, 0],
            ref_counts_before=[1, 1, 1],
            release_cause="request-release",
            request_id="eng-r0",
            retained_in_cache=[False, True, True],
            token_count=48,
            trigger_attempt_id=None,
        ),
        # Step 4: r2 hits released cached [1, 2] (ref 0 -> 1, TOUCH) and allocates [5].
        _v2_row(
            "reserve-attempt",
            allocation_epoch=4,
            attempt_id=3,
            attempt_index=0,
            available_blocks=7,
            correlation_id="vllm:epoch:4:attempt:3",
            evictable_prefix_blocks=2,
            free_blocks_before=7,
            new_blocks_needed=1,
            num_new_computed_tokens=32,
            num_new_tokens=4,
            preceding_refused_attempt_id=None,
            prefix_block_ids=[1, 2],
            request_id="eng-r2",
            request_status="WAITING",
            required_blocks=3,
            reserved_blocks=0,
            stage="slot-allocation",
            watermark_blocks=0,
        ),
        _v2_row(
            "pool-touch",
            allocation_epoch=4,
            attempt_id=3,
            block_ids=[1, 2],
            correlation_id="vllm:epoch:4:attempt:3",
            hashes_after=[True, True],
            hashes_before=[True, True],
            ref_counts_after=[1, 1],
            ref_counts_before=[0, 0],
            request_id="eng-r2",
            token_count=32,
        ),
        _v2_row(
            "allocation",
            allocation_epoch=4,
            attempt_id=3,
            block_ids=[5],
            correlation_id="vllm:epoch:4:attempt:3",
            hashes_after=[False],
            hashes_before=[False],
            ref_counts_after=[1],
            ref_counts_before=[0],
            request_id="eng-r2",
            token_count=16,
        ),
        _v2_row(
            "reserve-outcome",
            allocated_block_ids=[5],
            allocation_epoch=4,
            attempt_id=3,
            correlation_id="vllm:epoch:4:attempt:3",
            free_blocks_after=4,
            outcome="admitted",
            pool_snapshot={
                "free_unhashed_blocks": 4,
                "live_blocks": 3,
                "reclaimable_cached_blocks": 0,
                "usable_blocks": 7,
            },
            request_id="eng-r2",
            request_status="WAITING",
        ),
        _v2_row(
            "release",
            allocation_epoch=4,
            block_ids=[5, 2, 1],
            correlation_id="vllm:epoch:4:release:3",
            hashes_after=[False, True, True],
            hashes_before=[False, True, True],
            pool_snapshot={
                "free_unhashed_blocks": 5,
                "live_blocks": 0,
                "reclaimable_cached_blocks": 2,
                "usable_blocks": 7,
            },
            ref_counts_after=[0, 0, 0],
            ref_counts_before=[1, 1, 1],
            release_cause="request-release",
            request_id="eng-r2",
            retained_in_cache=[False, True, True],
            token_count=48,
            trigger_attempt_id=None,
        ),
    ]


def test_kv_detail_selector_defaults_to_v1_and_rejects_invalid():
    assert oracle_kv_detail({}) == "v1"
    assert oracle_kv_detail({ORACLE_KV_DETAIL_ENV: ""}) == "v1"
    assert oracle_kv_detail({ORACLE_KV_DETAIL_ENV: "v1"}) == "v1"
    assert oracle_kv_detail({ORACLE_KV_DETAIL_ENV: "v2"}) == "v2"
    assert oracle_kv_detail({ORACLE_KV_DETAIL_ENV: "v3"}) == "v3"
    with pytest.raises(ValueError, match="must be v1, v2 or v3"):
        oracle_kv_detail({ORACLE_KV_DETAIL_ENV: "v4"})


def test_v2_projection_replays_cleanly_in_kv_lifecycle_ledger():
    rows = _shared_live_prefix_v2_sidecar()
    projection = normalize_vllm_kv_events(rows, _geometry())

    assert projection.schema == VLLM_KV_PROJECTION_SCHEMA_V2
    assert projection.usable_blocks == 7
    assert len(projection.reserve_decisions) == 3

    ledger = KvLifecycleLedger([projection.usable_pool_spec])
    demands = ledger.consume(projection.operations)
    assert all(demand.byte_count == 0 for demand in demands)

    report = ledger.report().pool("vllm:kv:rank0")
    assert report.live_blocks == 0
    assert report.reserved_blocks == 0
    assert report.reclaimable_blocks == 2
    assert report.free_blocks == 5
    assert report.retained_blocks == 2
    assert report.touched_blocks == 2
    assert report.freed_blocks == 3
    assert report.write_bytes == 0
    assert report.read_bytes == 0
    assert ledger.block_state("vllm:kv:rank0", "1") is KvBlockState.RECLAIMABLE
    assert ledger.block_state("vllm:kv:rank0", "2") is KvBlockState.RECLAIMABLE
    assert ledger.block_state("vllm:kv:rank0", "3") is KvBlockState.FREE

    payload = vllm_kv_projection_to_json(projection)
    assert payload["schema"] == VLLM_KV_PROJECTION_SCHEMA_V2
    assert payload["pool"]["usable_blocks"] == 7
    assert len(payload["reserve_decisions"]) == 3


def test_v2_refused_attempt_joins_one_to_one_with_preemption_and_retry():
    rows = [
        _shared_live_prefix_v2_sidecar()[0],
        _v2_row(
            "request-mapping",
            group_index=0,
            mappings=[
                {"internal_request_id": "eng-a", "request_id": "a"},
                {"internal_request_id": "eng-b", "request_id": "b"},
            ],
        ),
        # Admit b on [1, 2], hashed [1, 2].
        _v2_row(
            "reserve-attempt",
            allocation_epoch=1,
            attempt_id=1,
            attempt_index=0,
            available_blocks=7,
            correlation_id="vllm:epoch:1:attempt:1",
            evictable_prefix_blocks=0,
            free_blocks_before=7,
            new_blocks_needed=2,
            num_new_computed_tokens=0,
            num_new_tokens=32,
            preceding_refused_attempt_id=None,
            prefix_block_ids=[],
            request_id="eng-b",
            request_status="WAITING",
            required_blocks=2,
            reserved_blocks=0,
            stage="slot-allocation",
            watermark_blocks=0,
        ),
        _v2_row(
            "allocation",
            allocation_epoch=1,
            attempt_id=1,
            block_ids=[1, 2],
            correlation_id="vllm:epoch:1:attempt:1",
            hashes_after=[False, False],
            hashes_before=[False, False],
            ref_counts_after=[1, 1],
            ref_counts_before=[0, 0],
            request_id="eng-b",
            token_count=32,
        ),
        _v2_row(
            "hash-commit",
            allocation_epoch=1,
            attempt_id=1,
            block_ids=[1, 2],
            block_indices=[0, 1],
            correlation_id="vllm:epoch:1:attempt:1",
            hashes_after=[True, True],
            hashes_before=[False, False],
            ref_counts_after=[1, 1],
            ref_counts_before=[1, 1],
            request_id="eng-b",
            token_count=32,
            token_end=32,
            token_start=0,
        ),
        _v2_row(
            "reserve-outcome",
            allocated_block_ids=[1, 2],
            allocation_epoch=1,
            attempt_id=1,
            correlation_id="vllm:epoch:1:attempt:1",
            free_blocks_after=0,
            outcome="admitted",
            pool_snapshot=None,
            request_id="eng-b",
            request_status="WAITING",
        ),
        # Step 2: a requests 1 block when 0 free -> refused, preempts b, retries and evicts [2].
        _v2_row(
            "reserve-attempt",
            allocation_epoch=2,
            attempt_id=2,
            attempt_index=0,
            available_blocks=0,
            correlation_id="vllm:epoch:2:attempt:2",
            evictable_prefix_blocks=0,
            free_blocks_before=0,
            new_blocks_needed=1,
            num_new_computed_tokens=0,
            num_new_tokens=1,
            preceding_refused_attempt_id=None,
            prefix_block_ids=[],
            request_id="eng-a",
            request_status="RUNNING",
            required_blocks=1,
            reserved_blocks=0,
            stage="slot-allocation",
            watermark_blocks=0,
        ),
        _v2_row(
            "reserve-outcome",
            allocated_block_ids=[],
            allocation_epoch=2,
            attempt_id=2,
            correlation_id="vllm:epoch:2:attempt:2",
            free_blocks_after=0,
            outcome="refused",
            pool_snapshot=None,
            request_id="eng-a",
            request_status="RUNNING",
        ),
        _v2_row(
            "release",
            allocation_epoch=2,
            block_ids=[2, 1],
            correlation_id="vllm:epoch:2:attempt:2",
            hashes_after=[True, True],
            hashes_before=[True, True],
            pool_snapshot=None,
            ref_counts_after=[0, 0],
            ref_counts_before=[1, 1],
            release_cause="preemption-release",
            request_id="eng-b",
            retained_in_cache=[True, True],
            token_count=32,
            trigger_attempt_id=2,
        ),
        _v2_row(
            "preemption",
            allocation_epoch=2,
            block_ids=[1, 2],
            correlation_id="vllm:epoch:2:attempt:2",
            reason="scheduler-recompute",
            recomputed_tokens=32,
            request_id="eng-b",
            token_count=32,
            trigger_attempt_id=2,
            trigger_request_id="eng-a",
        ),
        _v2_row(
            "reserve-attempt",
            allocation_epoch=2,
            attempt_id=3,
            attempt_index=1,
            available_blocks=2,
            correlation_id="vllm:epoch:2:attempt:3",
            evictable_prefix_blocks=0,
            free_blocks_before=2,
            new_blocks_needed=1,
            num_new_computed_tokens=0,
            num_new_tokens=1,
            preceding_refused_attempt_id=2,
            prefix_block_ids=[],
            request_id="eng-a",
            request_status="RUNNING",
            required_blocks=1,
            reserved_blocks=0,
            stage="slot-allocation",
            watermark_blocks=0,
        ),
        _v2_row(
            "eviction",
            allocation_epoch=2,
            attempt_id=3,
            block_ids=[2],
            correlation_id="vllm:epoch:2:attempt:3",
            evicting_request_id="eng-a",
            hashes_after=[False],
            hashes_before=[True],
            reason="prefix-cache-capacity",
            ref_counts_after=[0],
            ref_counts_before=[0],
            request_id=None,
            token_count=16,
        ),
        _v2_row(
            "allocation",
            allocation_epoch=2,
            attempt_id=3,
            block_ids=[2],
            correlation_id="vllm:epoch:2:attempt:3",
            hashes_after=[False],
            hashes_before=[False],
            ref_counts_after=[1],
            ref_counts_before=[0],
            request_id="eng-a",
            token_count=16,
        ),
        _v2_row(
            "reserve-outcome",
            allocated_block_ids=[2],
            allocation_epoch=2,
            attempt_id=3,
            correlation_id="vllm:epoch:2:attempt:3",
            free_blocks_after=1,
            outcome="admitted",
            pool_snapshot=None,
            request_id="eng-a",
            request_status="RUNNING",
        ),
        _v2_row(
            "release",
            allocation_epoch=3,
            block_ids=[2],
            correlation_id="vllm:epoch:3:release:1",
            hashes_after=[False],
            hashes_before=[False],
            pool_snapshot=None,
            ref_counts_after=[0],
            ref_counts_before=[1],
            release_cause="request-release",
            request_id="eng-a",
            retained_in_cache=[False],
            token_count=16,
            trigger_attempt_id=None,
        ),
    ]
    projection = normalize_vllm_kv_events(rows, _geometry())
    by_attempt = {d.attempt_id: d for d in projection.reserve_decisions}

    refused = by_attempt[2]
    assert refused.outcome == "refused"
    assert refused.consequence == "preempted-running"
    assert refused.preempted_request_id == "b"
    assert refused.preemption_operation_id is not None
    assert refused.retry_attempt_id == 3

    retry = by_attempt[3]
    assert retry.attempt_index == 1
    assert retry.preceding_refused_attempt_id == 2
    assert retry.outcome == "admitted"
    assert len(retry.evict_operation_ids) == 1

    ledger = KvLifecycleLedger([projection.usable_pool_spec])
    ledger.consume(projection.operations)
    report = ledger.report().pool("vllm:kv:rank0")
    assert report.evicted_blocks == 1
    assert report.recomputed_tokens == 32
    assert report.reclaimable_blocks == 1
    assert report.freed_blocks == 1


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (
            lambda rows: rows[8].__setitem__("ref_counts_after", [3, 2]),
            "invalid touch ref transition",
        ),
        (
            lambda rows: rows[7].__setitem__("new_blocks_needed", 2),
            "new_blocks_needed=2 disagrees",
        ),
        (
            lambda rows: rows[6].__setitem__("allocation_epoch", 0),
            "allocation_epoch 0 decreased",
        ),
        (
            lambda rows: rows[7].__setitem__("attempt_id", 1),
            "duplicate reserve attempt_id",
        ),
    ],
)
def test_v2_bridge_refuses_corrupted_ownership_or_correlation(mutate, match):
    rows = [dict(row) for row in _shared_live_prefix_v2_sidecar()]
    mutate(rows)
    with pytest.raises(ValueError, match=match):
        normalize_vllm_kv_events(rows, _geometry())


def test_v2_preemption_rejects_unmatched_or_admitted_trigger():
    rows = [dict(row) for row in _shared_live_prefix_v2_sidecar()[:6]]
    rows.append(
        _v2_row(
            "preemption",
            allocation_epoch=1,
            block_ids=[1, 2],
            correlation_id="vllm:epoch:1:attempt:1",
            reason="scheduler-recompute",
            recomputed_tokens=32,
            request_id="eng-r0",
            token_count=32,
            trigger_attempt_id=1,
            trigger_request_id="eng-r0",
        )
    )
    with pytest.raises(ValueError, match="cites admitted attempt 1"):
        normalize_vllm_kv_events(rows, _geometry())


def test_v1_default_hooks_remain_byte_identical_when_v2_not_selected(
    monkeypatch, tmp_path
):
    path = tmp_path / "v1.jsonl"
    monkeypatch.setenv(ORACLE_LOG_ENV, str(path))
    monkeypatch.delenv(ORACLE_KV_DETAIL_ENV, raising=False)

    spec = SimpleNamespace(block_size=16)
    group = SimpleNamespace(kv_cache_spec=spec)
    config = SimpleNamespace(kv_cache_groups=[group], num_blocks=8)
    cache = SimpleNamespace(kv_cache_config=config)

    oracle_mod._observe_manager_init(lambda _m: None, cache)
    parsed = [json.loads(line) for line in path.read_text().splitlines()]
    assert parsed == [
        {
            "block_size": 16,
            "kind": "kv-manager-qualified",
            "manager_class": "SimpleNamespace",
            "num_blocks": 8,
            "schema": ORACLE_OBSERVATION_SCHEMA,
            "token_capacity": 128,
        }
    ]
    assert VLLM_KV_PROJECTION_SCHEMA == "simllm-vllm-kv-projection-v1"
    assert KvCacheAction.RETAIN.value == "retain"
