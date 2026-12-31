"""Unit tests for DEPLOY-14, DEPLOY-15, DEPLOY-16, and DEPLOY-17 surrogate loop extensions."""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

import pytest

from simllm.core import (
    DeclaredKvHandoffPolicy,
    KvCacheAction,
    KvHandoffGeometry,
    KvPoolSpec,
    StepRecord,
    StepResult,
)
from simllm.deploy import (
    SURROGATE_PD_SESSION_SCHEMA,
    EstimateStamp,
    EvidenceClass,
    NamedTermEstimate,
    SurrogateCacheIdentityConfig,
    SurrogateLoopConfig,
    SurrogatePdSession,
    SurrogatePdSessionConfig,
    SurrogatePriorityExtension,
    SurrogatePriorityExtensionKind,
    SurrogateQueuePolicy,
    SurrogateRequest,
    SurrogateReserveMode,
    SurrogateServingLoop,
    SurrogateWallTimedAdmissionConfig,
    TermEstimate,
    compare_kv_lifecycle_under_block_bijection,
    surrogate_loop_stamp,
    verify_wall_timed_conformance,
)

ROOT = Path(__file__).parents[1]
STUDY_DIR = ROOT / "examples" / "surrogate_loop_extensions_v1"
EXPECTED_FROZEN_SHA256 = (
    "1eba49bbbc481e93be7cb225b533d494183fce7f7f6abd190e7c820e503a8edd"
)


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _stamp() -> EstimateStamp:
    return surrogate_loop_stamp(
        EstimateStamp(
            candidate_key="e" * 64,
            terms=(
                NamedTermEstimate(
                    "unit-step",
                    TermEstimate(1, EvidenceClass.DECLARED, "unit step pricing"),
                ),
            ),
        )
    )


def _pool(blocks: int = 16, pool_id: str = "test:ext:kv") -> KvPoolSpec:
    return KvPoolSpec(
        pool_id=pool_id,
        block_bytes=16 * 128,
        block_tokens=16,
        capacity_blocks=blocks,
    )


def _pricer(latency_ps: int):
    def price(record: StepRecord) -> StepResult:
        return StepResult(
            step_index=record.step_index,
            step_latency_ps=latency_ps,
            completed_at_ps=record.virtual_time_ps + latency_ps,
        )

    return price


def _cfg(**overrides) -> SurrogateLoopConfig:
    base = {
        "resolved_max_num_scheduled_tokens": 64,
        "max_num_seqs": 2,
        "enable_chunked_prefill": True,
        "long_prefill_token_threshold": 0,
        "max_model_len": 128,
        "queue_policy": SurrogateQueuePolicy.FCFS,
        "scheduler_block_size": 16,
        "num_kv_blocks": 16,
        "reserve_mode": SurrogateReserveMode.NONE,
        "watermark": 0.0,
        "enable_prefix_caching": True,
    }
    base.update(overrides)
    return SurrogateLoopConfig(**base)


def test_frozen_expectations_digest_is_intact() -> None:
    assert _lf_sha256(STUDY_DIR / "expectations.json") == EXPECTED_FROZEN_SHA256
    payload = json.loads((STUDY_DIR / "expectations.json").read_text(encoding="utf-8"))
    assert payload["tasks"] == ["DEPLOY-14", "DEPLOY-15", "DEPLOY-16", "DEPLOY-17"]
    assert payload["calibration_claim"] is False


def test_deploy14_multipool_handoff_and_pool_scaling() -> None:
    geom = KvHandoffGeometry(
        num_layers=24, num_kv_heads=8, head_size=64, element_bytes=2
    )
    reqs = tuple(
        SurrogateRequest(f"r{i}", 0, tuple(range(i * 32, i * 32 + 16)), 3)
        for i in range(4)
    )
    makespans: dict[tuple[int, int], int] = {}
    for p_cnt, d_cnt in ((1, 1), (1, 2), (2, 2)):
        sess = SurrogatePdSession(
            SurrogatePdSessionConfig(
                prefill_config=_cfg(max_num_seqs=1),
                decode_config=_cfg(max_num_seqs=1),
                prefill_kv_pool=_pool(16, "pd:p"),
                decode_kv_pool=_pool(16, "pd:d"),
                handoff_geometry=geom,
                handoff_policy=DeclaredKvHandoffPolicy(duration_ps=500_000),
                stamp=_stamp(),
                prefill_engines=p_cnt,
                decode_engines=d_cnt,
            ),
            reqs,
        )
        res = sess.run(
            prefill_step_sink=_pricer(2_000_000),
            decode_step_sink=_pricer(1_000_000),
        )
        assert res.schema == SURROGATE_PD_SESSION_SCHEMA
        assert res.admission_order == ("r0", "r1", "r2", "r3")
        for rr in res.request_results:
            assert rr.timeline.decomposition_total_ps == rr.timeline.ttft_ps
            assert rr.timeline.decode_eligible_at_ps >= rr.timeline.handoff.completed_at_ps
            assert rr.timeline.tpot_ps == Fraction(1_000_000)
        makespans[(p_cnt, d_cnt)] = max(
            rr.timeline.decode_token_completed_at_ps[-1] for rr in res.request_results
        )
    assert makespans == {(1, 1): 14_500_000, (1, 2): 11_500_000, (2, 2): 8_500_000}


def test_deploy15_priority_extensions_and_mandatory_capacity_gate() -> None:
    srp = SurrogatePriorityExtension(
        SurrogatePriorityExtensionKind.SHORTEST_REMAINING_PROMPT
    )
    reqs = (
        SurrogateRequest("r_anchor", 0, tuple(range(15)), 2, priority=0),
        SurrogateRequest("r_over", 1_000_000, tuple(range(100, 148)), 1, priority=-10),
        SurrogateRequest("r_fit", 1_000_000, tuple(range(300, 332)), 1, priority=0),
    )
    res = SurrogateServingLoop(
        _cfg(
            max_num_seqs=2,
            num_kv_blocks=4,
            reserve_mode=SurrogateReserveMode.FULL_ISL,
            priority_extension=srp,
        ),
        reqs,
        _pool(4),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000))
    done = {r.request_id: r.completed_at_ps for r in res.request_results}
    assert done == {"r_anchor": 2_000_000, "r_fit": 2_000_000, "r_over": 3_000_000}

    with pytest.raises(ValueError, match="earliest-deadline-first"):
        SurrogateServingLoop(
            _cfg(),
            (SurrogateRequest("r0", 0, (1, 2), 1, deadline_ps=500),),
            _pool(16),
            _stamp(),
        )


def test_deploy16_cache_salt_isolation_and_block_bijection() -> None:
    prompt = tuple(range(32))
    reqs_diff = (
        SurrogateRequest("a", 0, prompt, 1, cache_salt="tenant-1"),
        SurrogateRequest("b", 2_000_000, prompt, 1, cache_salt="tenant-2"),
        SurrogateRequest("c", 4_000_000, prompt, 1, cache_salt="tenant-1"),
    )
    res_p4 = SurrogateServingLoop(
        _cfg(
            max_num_seqs=1,
            num_kv_blocks=6,
            cache_identity=SurrogateCacheIdentityConfig(
                python_version="3.10",
                pickle_protocol=4,
                hash_implementation="cpython-pickle-sha256",
            ),
        ),
        reqs_diff,
        _pool(6),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000))
    res_can = SurrogateServingLoop(
        _cfg(
            max_num_seqs=1,
            num_kv_blocks=6,
            cache_identity=SurrogateCacheIdentityConfig(
                python_version="3.12",
                pickle_protocol=5,
                hash_implementation="canonical-le64-sha256",
            ),
        ),
        reqs_diff,
        _pool(6),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000))
    assert res_p4.causal_tuple != res_can.causal_tuple
    assert len(res_p4.causal_tuple) == 15
    nonempty = [rec for rec in res_can.records if rec.scheduled]
    assert [rec.scheduled[0].num_cached_tokens for rec in nonempty] == [0, 0, 16]
    assert sum(
        1 for _, w in res_can.kv_operations if w.action is KvCacheAction.BIND_PREFIX
    ) == 1
    bij = compare_kv_lifecycle_under_block_bijection(
        res_p4.kv_operations, res_can.kv_operations, require_bijection=True
    )
    assert bij.bijection_holds

    with pytest.raises(ValueError, match="cache_identity"):
        SurrogateServingLoop(
            _cfg(),
            (SurrogateRequest("x", 0, (1, 2), 1, cache_salt="s"),),
            _pool(16),
            _stamp(),
        )


def test_deploy17_wall_timed_isolation_and_adjacent_step_rule() -> None:
    reqs = (
        SurrogateRequest("r0", 0, tuple(range(16)), 2),
        SurrogateRequest("r1", 1_000_000, tuple(range(32, 48)), 2),
    )
    ref = SurrogateServingLoop(_cfg(max_num_seqs=2), reqs, _pool(16), _stamp()).run(
        step_sink=_pricer(1_000_000)
    )
    readings = iter([100_000, 100_950, 102_100, 103_100, 104_100])
    wall_res = SurrogateServingLoop(
        _cfg(
            max_num_seqs=2,
            wall_timed_admission=SurrogateWallTimedAdmissionConfig(
                step_wall_quantum_ns=1_000,
                wall_clock_ns=lambda: next(readings, 105_000),
                aggregate_batch_size_band=(1, 2),
            ),
        ),
        reqs,
        _pool(16),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000))
    rep = verify_wall_timed_conformance(
        wall_res, ref, aggregate_batch_size_band=(1, 2), require_conformance=True
    )
    assert rep.conforms
    assert rep.max_abs_step_shift == 1
    assert rep.step_conservation_residual_ps == 0

    bad_clock = iter([2_000, 1_999])
    with pytest.raises(ValueError, match="non-monotonic"):
        SurrogateServingLoop(
            _cfg(
                wall_timed_admission=SurrogateWallTimedAdmissionConfig(
                    step_wall_quantum_ns=1_000,
                    wall_clock_ns=lambda: next(bad_clock),
                )
            ),
            reqs,
            _pool(16),
            _stamp(),
        ).run(step_sink=_pricer(1_000_000))
