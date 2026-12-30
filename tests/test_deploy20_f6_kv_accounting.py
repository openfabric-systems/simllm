"""Unit tests for DEPLOY-20 v3 KV sidecar normalization and F6 KV accounting parity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from simllm.adapters.vllm import (
    ORACLE_OBSERVATION_SCHEMA_V3,
    VLLM_KV_PROJECTION_SCHEMA_V3,
    VllmKvGeometry,
    normalize_vllm_kv_events,
    vllm_kv_projection_to_json,
)
from simllm.backends import DeviceRuntimeStepSink, SerialStepLowererConfig
from simllm.compute import ComputeProvider, DurationEstimate, ModelDims
from simllm.core import (
    BookkeepingScope,
    CreatedObjectKind,
    CreatedObjectRecord,
    CreatedObjectRef,
    KvCacheAction,
    KvLifecycleLedger,
    KvPoolSpec,
    ObjectOwner,
    OperationCorrelation,
    RequestBookkeeper,
    StepResult,
    VirtualClock,
)
from simllm.deploy import (
    EstimateStamp,
    EvidenceClass,
    NamedTermEstimate,
    SurrogateLoopConfig,
    SurrogateQueuePolicy,
    SurrogateRequest,
    SurrogateReserveMode,
    SurrogateServingLoop,
    TermEstimate,
    surrogate_loop_stamp,
)

ROOT = Path(__file__).parents[1]
STUDY_DIR = ROOT / "examples" / "surrogate_f6_kv_accounting_v1"
EXPECTED_FROZEN_SHA256 = (
    "a8e835a7089f7041e6ddebb7f5def5f2d02825779c101c628a46780bc3821e30"
)


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _geometry(capacity_blocks: int = 8) -> VllmKvGeometry:
    return VllmKvGeometry(
        pool_id="conformance:kv",
        block_tokens=16,
        capacity_blocks=capacity_blocks,
        num_layers=24,
        num_kv_heads=8,
        head_size=64,
        dtype="bfloat16",
        dtype_bytes=2,
        placement_epoch=0,
    )


def _v3_row(kind: str, **fields: object) -> dict[str, object]:
    return {"schema": ORACLE_OBSERVATION_SCHEMA_V3, "kind": kind, **fields}


def _f4_one_full_prefix_v3_sidecar() -> list[dict[str, object]]:
    """Synthetic v3 sidecar mirroring f4-one-full-prefix-block (first + repeat)."""

    bytes_per_token = 49_152
    return [
        _v3_row(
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
        _v3_row(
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
            num_new_tokens=17,
            preceding_refused_attempt_id=None,
            prefix_block_ids=[],
            request_id="first",
            request_status="WAITING",
            required_blocks=2,
            reserved_blocks=0,
            stage="slot-allocation",
            watermark_blocks=0,
        ),
        _v3_row(
            "allocation",
            allocation_epoch=1,
            attempt_id=1,
            block_ids=[1, 2],
            correlation_id="vllm:epoch:1:attempt:1",
            hashes_after=[False, False],
            hashes_before=[False, False],
            ref_counts_after=[1, 1],
            ref_counts_before=[0, 0],
            request_id="first",
            token_count=32,
        ),
        _v3_row(
            "hash-commit",
            allocation_epoch=1,
            attempt_id=1,
            block_ids=[1],
            block_indices=[0],
            correlation_id="vllm:epoch:1:attempt:1",
            hashes_after=[True],
            hashes_before=[False],
            ref_counts_after=[1],
            ref_counts_before=[1],
            request_id="first",
            token_count=16,
            token_end=16,
            token_start=0,
        ),
        _v3_row(
            "slot-write",
            allocation_epoch=1,
            attempt_id=1,
            block_ids=[1, 2],
            correlation_id="vllm:epoch:1:attempt:1",
            hashes_after=[True, False],
            num_new_tokens=17,
            ref_counts_after=[1, 1],
            request_id="first",
            token_count=17,
            token_end=17,
            token_start=0,
        ),
        _v3_row(
            "reserve-outcome",
            allocated_block_ids=[1, 2],
            allocation_epoch=1,
            attempt_id=1,
            correlation_id="vllm:epoch:1:attempt:1",
            free_blocks_after=5,
            outcome="admitted",
            pool_snapshot=None,
            request_id="first",
            request_status="WAITING",
        ),
        _v3_row(
            "runner-kv-step",
            aggregate_token_kv_bytes=bytes_per_token,
            allocation_epoch=1,
            num_layers=24,
            per_layer_token_kv_bytes=2048,
            scheduled=[
                {
                    "context_length": 17,
                    "num_cached_tokens": 0,
                    "num_new_tokens": 17,
                    "phase": "prefill",
                    "request_id": "first",
                    "write_bytes": 17 * bytes_per_token,
                }
            ],
            step_index=0,
        ),
        _v3_row(
            "release",
            allocation_epoch=1,
            block_ids=[2, 1],
            correlation_id="vllm:epoch:1:release:1",
            hashes_after=[False, True],
            hashes_before=[False, True],
            pool_snapshot=None,
            ref_counts_after=[0, 0],
            ref_counts_before=[1, 1],
            release_cause="request-release",
            request_id="first",
            retained_in_cache=[False, True],
            token_count=32,
            trigger_attempt_id=None,
        ),
        _v3_row(
            "prefix-hit",
            allocation_epoch=2,
            block_ids=[1],
            hashes_at_lookup=[True],
            ref_counts_at_lookup=[0],
            request_id="repeat",
            token_count=16,
        ),
        _v3_row(
            "reserve-attempt",
            allocation_epoch=2,
            attempt_id=2,
            attempt_index=0,
            available_blocks=6,
            correlation_id="vllm:epoch:2:attempt:2",
            evictable_prefix_blocks=1,
            free_blocks_before=6,
            new_blocks_needed=1,
            num_new_computed_tokens=16,
            num_new_tokens=1,
            preceding_refused_attempt_id=None,
            prefix_block_ids=[1],
            request_id="repeat",
            request_status="WAITING",
            required_blocks=2,
            reserved_blocks=0,
            stage="slot-allocation",
            watermark_blocks=0,
        ),
        _v3_row(
            "pool-touch",
            allocation_epoch=2,
            attempt_id=2,
            block_ids=[1],
            correlation_id="vllm:epoch:2:attempt:2",
            hashes_after=[True],
            hashes_before=[True],
            ref_counts_after=[1],
            ref_counts_before=[0],
            request_id="repeat",
            token_count=16,
        ),
        _v3_row(
            "allocation",
            allocation_epoch=2,
            attempt_id=2,
            block_ids=[2],
            correlation_id="vllm:epoch:2:attempt:2",
            hashes_after=[False],
            hashes_before=[False],
            ref_counts_after=[1],
            ref_counts_before=[0],
            request_id="repeat",
            token_count=16,
        ),
        _v3_row(
            "slot-write",
            allocation_epoch=2,
            attempt_id=2,
            block_ids=[1, 2],
            correlation_id="vllm:epoch:2:attempt:2",
            hashes_after=[True, False],
            num_new_tokens=1,
            ref_counts_after=[1, 1],
            request_id="repeat",
            token_count=1,
            token_end=17,
            token_start=16,
        ),
        _v3_row(
            "reserve-outcome",
            allocated_block_ids=[2],
            allocation_epoch=2,
            attempt_id=2,
            correlation_id="vllm:epoch:2:attempt:2",
            free_blocks_after=5,
            outcome="admitted",
            pool_snapshot=None,
            request_id="repeat",
            request_status="WAITING",
        ),
        _v3_row(
            "runner-kv-step",
            aggregate_token_kv_bytes=bytes_per_token,
            allocation_epoch=2,
            num_layers=24,
            per_layer_token_kv_bytes=2048,
            scheduled=[
                {
                    "context_length": 17,
                    "num_cached_tokens": 16,
                    "num_new_tokens": 1,
                    "phase": "prefill",
                    "request_id": "repeat",
                    "write_bytes": bytes_per_token,
                }
            ],
            step_index=1,
        ),
        _v3_row(
            "release",
            allocation_epoch=2,
            block_ids=[2, 1],
            correlation_id="vllm:epoch:2:release:2",
            hashes_after=[False, True],
            hashes_before=[False, True],
            pool_snapshot=None,
            ref_counts_after=[0, 0],
            ref_counts_before=[1, 1],
            release_cause="request-release",
            request_id="repeat",
            retained_in_cache=[False, True],
            token_count=32,
            trigger_attempt_id=None,
        ),
    ]


class _FixedProvider(ComputeProvider):
    def estimate(self, kernel, gpu):
        del kernel, gpu
        return DurationEstimate(duration_ps=1_000_000, bound="fixed")


def _stamp() -> EstimateStamp:
    return surrogate_loop_stamp(
        EstimateStamp(
            candidate_key="7" * 64,
            terms=(
                NamedTermEstimate(
                    "unit",
                    TermEstimate(1, EvidenceClass.DECLARED, "unit"),
                ),
            ),
        )
    )


def test_frozen_expectations_sha256_and_preserved_chronology() -> None:
    exp_path = STUDY_DIR / "expectations.json"
    assert _lf_sha256(exp_path) == EXPECTED_FROZEN_SHA256
    payload = json.loads(exp_path.read_text(encoding="utf-8"))
    assert payload["task_ids"] == ["DEPLOY-20"]
    assert payload["calibration_claim"] is False
    for rel_path, expected_sha in payload["preserved_chronology_sha256"].items():
        assert _lf_sha256(ROOT / rel_path) == expected_sha


def test_v3_projection_matches_surrogate_f4_one_full_prefix_operation_for_operation() -> None:
    geom = _geometry(8)
    proj = normalize_vllm_kv_events(_f4_one_full_prefix_v3_sidecar(), geom)
    assert proj.schema == VLLM_KV_PROJECTION_SCHEMA_V3
    assert len(proj.runner_kv_steps) == 2

    cfg = SurrogateLoopConfig(
        resolved_max_num_scheduled_tokens=64,
        max_num_seqs=1,
        enable_chunked_prefill=True,
        long_prefill_token_threshold=0,
        max_model_len=128,
        queue_policy=SurrogateQueuePolicy.FCFS,
        scheduler_block_size=16,
        num_kv_blocks=8,
        reserve_mode=SurrogateReserveMode.FULL_ISL,
        watermark=0.0,
        enable_prefix_caching=True,
    )
    shared = tuple(range(32, 48))
    reqs = (
        SurrogateRequest("first", 0, (*shared, 80), 1),
        SurrogateRequest("repeat", 2_000_000, (*shared, 81), 1),
    )
    pool = KvPoolSpec("conformance:kv", geom.block_bytes, 16, 8)
    loop = SurrogateServingLoop(cfg, reqs, pool, _stamp())
    sur = loop.run(
        step_sink=lambda rec: StepResult(
            rec.step_index, 1_000_000, rec.virtual_time_ps + 1_000_000
        )
    )

    live_sig = [
        (w.action.value, w.request_id, w.block_ids, w.token_start, w.token_end)
        for _, w in proj.operations
    ]
    sur_sig = [
        (w.action.value, w.request_id, w.block_ids, w.token_start, w.token_end)
        for _, w in sur.kv_operations
    ]
    assert live_sig == sur_sig

    ledger_live = KvLifecycleLedger([proj.usable_pool_spec])
    ledger_live.consume(proj.operations)
    ledger_sur = KvLifecycleLedger([proj.usable_pool_spec])
    ledger_sur.consume(sur.kv_operations)
    assert ledger_live.report().pool("conformance:kv") == ledger_sur.report().pool(
        "conformance:kv"
    )

    json_payload = vllm_kv_projection_to_json(proj)
    assert json_payload["schema"] == VLLM_KV_PROJECTION_SCHEMA_V3
    assert len(json_payload["runner_kv_steps"]) == 2


def test_device_runtime_step_sink_arrival_bookkeeping_reduces_queue_ttft() -> None:
    dims = ModelDims(
        num_layers=24,
        hidden_size=1024,
        intermediate_size=512,
        num_heads=16,
        num_kv_heads=8,
        head_size=64,
        vocab_size=49155,
        dtype_bytes=2,
    )
    cfg = SurrogateLoopConfig(
        resolved_max_num_scheduled_tokens=16,
        max_num_seqs=2,
        enable_chunked_prefill=True,
        long_prefill_token_threshold=0,
        max_model_len=128,
        queue_policy=SurrogateQueuePolicy.FCFS,
        scheduler_block_size=16,
        num_kv_blocks=128,
        reserve_mode=SurrogateReserveMode.FULL_ISL,
        watermark=0.0,
        enable_prefix_caching=False,
    )
    reqs = (
        SurrogateRequest("r0", 0, tuple(range(32, 43)), 2),
        SurrogateRequest("r1", 0, tuple(range(128, 137)), 2),
        SurrogateRequest("r2", 0, tuple(range(224, 231)), 2),
    )
    pool = KvPoolSpec("conformance:kv", 786_432, 16, 128)
    loop = SurrogateServingLoop(cfg, reqs, pool, _stamp())
    res = loop.run(
        step_sink=lambda rec: StepResult(
            rec.step_index, 1_000_000, rec.virtual_time_ps + 1_000_000
        )
    )

    bk = RequestBookkeeper()
    bk.extend(
        CreatedObjectRecord(
            ref=CreatedObjectRef(CreatedObjectKind.FRAMEWORK_REQUEST, f"req:{r.request_id}"),
            owner=ObjectOwner.FRAMEWORK,
            created_at_ps=r.arrived_at_ps,
            scope=BookkeepingScope(
                correlation=OperationCorrelation(request_ids=(r.request_id,))
            ),
            native_id=r.request_id,
        )
        for r in reqs
    )
    clock = VirtualClock()
    sink = DeviceRuntimeStepSink(
        SerialStepLowererConfig(dims, (0,), provider=_FixedProvider()),
        bookkeeping=bk.snapshot(),
    )
    sink.bind_clock(clock)
    first_queue: dict[str, int] = {}
    for rec in res.records:
        if not rec.scheduled and not rec.preempted_request_ids:
            continue
        if clock.now_ps < rec.virtual_time_ps:
            clock.advance_to(rec.virtual_time_ps)
        step_res = sink(rec, None)
        for rm in step_res.request_metrics:
            if rm.token_index == 1:
                first_queue[rm.request_id] = rm.attribution.queue_ps
        clock.advance_to(max(clock.now_ps, step_res.completed_at_ps))

    by_req = {m.request_id: m for m in sink.latest_request_metrics}
    assert by_req["r0"].ttft_ps == 984_000
    assert by_req["r1"].ttft_ps == 1_984_000
    assert by_req["r2"].ttft_ps == 2_984_000
    assert first_queue == {"r0": 0, "r1": 16_000, "r2": 2_000_000}

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "deploy20_study", STUDY_DIR / "run_study.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rs = mod._load_conformance_runner()
    cfg_json = rs.load_config()
    cells_by_id = {c.cell_id: c for c in rs.frozen_cells(cfg_json)}
    dec_records = rs._decision_records(res.records)
    _, metrics_by_req = mod._price_with_arrival_bookkeeping(
        rs, cells_by_id["f1-budget16-seqs2"], dec_records, cfg_json
    )
    exp = json.loads((STUDY_DIR / "expectations.json").read_text(encoding="utf-8"))
    assert (
        metrics_by_req
        == exp["behavioral_instances"][0]["expected"][
            "arrival_anchored_request_metrics"
        ]
    )


def test_v3_bridge_refuses_runner_mismatch_and_bad_slot_write() -> None:
    geom = _geometry(8)
    bad_runner = [dict(r) for r in _f4_one_full_prefix_v3_sidecar()]
    runner_idx = next(
        i for i, r in enumerate(bad_runner) if r["kind"] == "runner-kv-step"
    )
    sched_copy = [dict(bad_runner[runner_idx]["scheduled"][0], num_new_tokens=9)]  # type: ignore[index]
    bad_runner[runner_idx] = {
        **bad_runner[runner_idx],
        "scheduled": [
            {**sched_copy[0], "write_bytes": 9 * geom.bytes_per_token}
        ],
    }
    with pytest.raises(ValueError, match="disagrees with runner-kv-step schedule"):
        normalize_vllm_kv_events(bad_runner, geom)

    bad_sw = [dict(r) for r in _f4_one_full_prefix_v3_sidecar()]
    sw_idx = next(i for i, r in enumerate(bad_sw) if r["kind"] == "slot-write")
    bad_sw[sw_idx] = {**bad_sw[sw_idx], "ref_counts_after": [1, 0]}
    with pytest.raises(ValueError, match="unowned block"):
        normalize_vllm_kv_events(bad_sw, geom)
    assert KvCacheAction.WRITE.value == "write"


def test_published_deploy20_study_results_record() -> None:
    res_path = STUDY_DIR / "results.json"
    assert res_path.is_file()
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    assert payload["verdict"] == "PASS"
    assert payload["void"] is False
    assert payload["calibration_claim"] is False
    assert payload["expectations_sha256"] == EXPECTED_FROZEN_SHA256
    assert payload["summary"] == {
        "controls_passed": "6/6",
        "exact_oracles_passed": "4/4",
        "fatal_guards_held": "6/6",
        "prospective_behavioral_passed": "4/4",
    }
