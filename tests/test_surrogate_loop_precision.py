"""Unit tests for DEPLOY-19 finish-step alignment and DEPLOY-21 native steady-loop acceleration."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from simllm.backends import DeviceRuntimeStepSink, SerialStepLowererConfig
from simllm.compute import ComputeProvider, DurationEstimate, ModelDims
from simllm.core import KvPoolSpec, StepRecord, StepResult, VirtualClock
from simllm.deploy import (
    EstimateStamp,
    EvidenceClass,
    NamedTermEstimate,
    SurrogateLoopConfig,
    SurrogateQueuePolicy,
    SurrogateRequest,
    SurrogateReserveMode,
    SurrogateServingLoop,
    SurrogateStopPolicy,
    TermEstimate,
    native_loop_accel_available,
    surrogate_loop_stamp,
)

ROOT = Path(__file__).parents[1]
CONFORMANCE_RUNNER = ROOT / "examples" / "surrogate_conformance_v1" / "run_study.py"
CONFORMANCE_RECORD = ROOT / "examples" / "surrogate_conformance_v1" / "record.json"
PRECISION_STUDY = ROOT / "examples" / "surrogate_loop_precision_v1"
EXPECTED_FROZEN_SHA256 = (
    "771f4f2e0c9470cb6294563fa6e96a5ec520bc81f29080769d62a4b1c3050143"
)


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _stamp() -> EstimateStamp:
    return surrogate_loop_stamp(
        EstimateStamp(
            candidate_key="5" * 64,
            terms=(
                NamedTermEstimate(
                    "unit-step",
                    TermEstimate(1, EvidenceClass.DECLARED, "unit step pricing"),
                ),
            ),
        )
    )


def _pool(blocks: int = 32) -> KvPoolSpec:
    return KvPoolSpec(
        pool_id="surrogate:precision:kv",
        block_bytes=16 * 128,
        block_tokens=16,
        capacity_blocks=blocks,
    )


def _pricer(latency_ps: int = 1_000_000):
    def price(record: StepRecord) -> StepResult:
        return StepResult(
            step_index=record.step_index,
            step_latency_ps=latency_ps,
            completed_at_ps=record.virtual_time_ps + latency_ps,
        )

    return price


class _UnitProvider(ComputeProvider):
    def estimate(self, kernel, gpu):
        return DurationEstimate(duration_ps=1_000_000, bound="unit-fixed")


_UNIT_DIMS = ModelDims(
    num_layers=2,
    hidden_size=64,
    intermediate_size=128,
    num_heads=4,
    num_kv_heads=4,
    head_size=16,
    vocab_size=256,
    dtype_bytes=2,
)


def test_frozen_expectations_sha256_and_separate_classes() -> None:
    expectations_path = PRECISION_STUDY / "expectations.json"
    assert _lf_sha256(expectations_path) == EXPECTED_FROZEN_SHA256
    payload = json.loads(expectations_path.read_text(encoding="utf-8"))
    assert payload["task_ids"] == ["DEPLOY-19", "DEPLOY-21"]
    assert payload["pre_registered"] is True
    assert payload["calibration_claim"] is False
    for path_str, expected_sha in payload["preserved_chronology_sha256"].items():
        assert _lf_sha256(ROOT / path_str) == expected_sha


def test_deploy19_inter_arrival_gap_carries_finished_ids_to_next_decision_step() -> None:
    cfg = SurrogateLoopConfig(
        resolved_max_num_scheduled_tokens=64,
        max_num_seqs=1,
        enable_chunked_prefill=True,
        long_prefill_token_threshold=0,
        max_model_len=128,
        queue_policy=SurrogateQueuePolicy.FCFS,
        scheduler_block_size=16,
        num_kv_blocks=16,
        reserve_mode=SurrogateReserveMode.FULL_ISL,
        watermark=0.0,
        enable_prefix_caching=True,
    )
    prompt = tuple(range(100, 124))
    requests = (
        SurrogateRequest("first", 0, prompt, 1),
        SurrogateRequest("repeat", 2_000_000, prompt, 1),
        SurrogateRequest("churn", 4_000_000, tuple(range(300, 324)), 1),
    )

    for use_native in (True, False):
        loop = SurrogateServingLoop(cfg, requests, _pool(16), _stamp())
        result = loop.run(step_sink=_pricer(1_000_000), _use_native_accel=use_native)
        # Three decision steps (0 ps, 2_000_000 ps, 4_000_000 ps) plus one terminal drain at 5_000_000 ps.
        assert len(result.records) == 4
        assert [rec.virtual_time_ps for rec in result.records] == [
            0,
            2_000_000,
            4_000_000,
            5_000_000,
        ]
        assert [rec.finished_request_ids for rec in result.records] == [
            [],
            ["first"],
            ["repeat"],
            ["churn"],
        ]
        assert [
            [row.request_id for row in rec.scheduled] for rec in result.records
        ] == [["first"], ["repeat"], ["churn"], []]
        assert result.records[1].scheduled[0].num_cached_tokens == 16
        assert result.records[1].scheduled[0].num_new_tokens == 8


def test_all_20_frozen_f1_f2_f3_f5_cells_match_published_digests_and_c_equals_py() -> None:
    rs = _load_module("_surrogate_conformance_runner_unit", CONFORMANCE_RUNNER)
    cfg = rs.load_config()
    published = json.loads(CONFORMANCE_RECORD.read_text(encoding="utf-8"))
    manifest = {
        row["path"]: row["sha256"] for row in published["evidence_manifest"]
    }

    for cell in rs.frozen_cells(cfg):
        if cell.execution_mode == "one-decision":
            s_res = rs.run_surrogate_cell(cell, cfg)
            steps_b = b"".join(
                rs._canonical_bytes(rs.step_record_to_json(x)) for x in s_res.records
            )
            kv_b = b"".join(
                rs._canonical_bytes(rs._kv_work_json(op)) for op in s_res.kv_operations
            )
            sum_b = rs._canonical_bytes(rs.surrogate_summary(s_res))
            assert hashlib.sha256(steps_b).hexdigest() == manifest[f"cells/{cell.cell_id}/surrogate/steps.jsonl"]
            assert hashlib.sha256(kv_b).hexdigest() == manifest[f"cells/{cell.cell_id}/surrogate/kv_operations.jsonl"]
            assert hashlib.sha256(sum_b).hexdigest() == manifest[f"cells/{cell.cell_id}/surrogate/summary.json"]
            continue

        loop_cfg = rs._surrogate_config(cell, cfg)
        reqs = rs._surrogate_requests(cell, cfg)
        pool = rs._pool_spec(cell, cfg, "conformance:kv")
        stamp = rs._pricing_stamp()
        pricer = rs._fixed_pricer(int(cfg["fixed_engine"]["pricing_step_ps"]))

        loop_py = SurrogateServingLoop(
            loop_cfg, reqs, pool, stamp, kv_dtype=str(cfg["fixed_engine"]["kv_dtype"])
        )
        res_py = loop_py.run(step_sink=pricer, _use_native_accel=False)
        assert loop_py._last_run_used_native_accel is False

        if native_loop_accel_available():
            loop_c = SurrogateServingLoop(
                loop_cfg, reqs, pool, stamp, kv_dtype=str(cfg["fixed_engine"]["kv_dtype"])
            )
            res_c = loop_c.run(step_sink=pricer, _use_native_accel=True)
            assert loop_c._last_run_used_native_accel is True
            assert res_c == res_py
            assert loop_c.free_block_ids == loop_py.free_block_ids

        if cell.family in ("F1", "F2", "F3", "F5"):
            s_res = rs.run_surrogate_cell(cell, cfg)
            steps_b = b"".join(
                rs._canonical_bytes(rs.step_record_to_json(x)) for x in s_res.records
            )
            kv_b = b"".join(
                rs._canonical_bytes(rs._kv_work_json(op)) for op in s_res.kv_operations
            )
            sum_b = rs._canonical_bytes(rs.surrogate_summary(s_res))
            assert hashlib.sha256(steps_b).hexdigest() == manifest[f"cells/{cell.cell_id}/surrogate/steps.jsonl"]
            assert hashlib.sha256(kv_b).hexdigest() == manifest[f"cells/{cell.cell_id}/surrogate/kv_operations.jsonl"]
            assert hashlib.sha256(sum_b).hexdigest() == manifest[f"cells/{cell.cell_id}/surrogate/summary.json"]


@pytest.mark.parametrize("policy", (SurrogateQueuePolicy.FCFS, SurrogateQueuePolicy.PRIORITY))
def test_native_and_python_agree_across_preemption_stop_policy_and_observation_sink(
    policy: SurrogateQueuePolicy,
) -> None:
    if not native_loop_accel_available():
        pytest.skip("native C steady-loop extension unavailable on this host")

    cfg = SurrogateLoopConfig(
        resolved_max_num_scheduled_tokens=32,
        max_num_seqs=2,
        enable_chunked_prefill=True,
        long_prefill_token_threshold=16,
        max_model_len=64,
        queue_policy=policy,
        scheduler_block_size=16,
        num_kv_blocks=4,
        reserve_mode=SurrogateReserveMode.NONE,
        watermark=0.0,
        enable_prefix_caching=True,
    )
    requests = (
        SurrogateRequest(
            "req-a",
            0,
            tuple(range(16)),
            5,
            priority=5,
            stop_policy=SurrogateStopPolicy(
                sampled_token_ids=(11, 12, 99, 14),
                stop_token_ids=(99,),
                default_token_id=7,
            ),
        ),
        SurrogateRequest(
            "req-b",
            0,
            tuple(range(100, 116)),
            4,
            priority=1,
            stop_policy=SurrogateStopPolicy(
                sampled_token_ids=(21, 22, 23, 24),
                eos_token_id=23,
                ignore_eos=False,
                default_token_id=8,
            ),
        ),
        SurrogateRequest(
            "req-c",
            3_000_000,
            tuple(range(16)) + tuple(range(200, 208)),
            2,
            priority=2,
        ),
    )

    lowerer_cfg = SerialStepLowererConfig(_UNIT_DIMS, (0,), provider=_UnitProvider())
    clock_c = VirtualClock(start_ps=0)
    loop_c = SurrogateServingLoop(cfg, requests, _pool(4), _stamp(), clock=clock_c)
    res_c = loop_c.run(
        observation_step_sink=DeviceRuntimeStepSink(lowerer_cfg),
        _use_native_accel=True,
    )

    clock_py = VirtualClock(start_ps=0)
    loop_py = SurrogateServingLoop(cfg, requests, _pool(4), _stamp(), clock=clock_py)
    res_py = loop_py.run(
        observation_step_sink=DeviceRuntimeStepSink(lowerer_cfg),
        _use_native_accel=False,
    )

    assert loop_c._last_run_used_native_accel is True
    assert loop_py._last_run_used_native_accel is False
    assert res_c == res_py
    assert clock_c.now_ps == clock_py.now_ps
    assert loop_c.free_block_ids == loop_py.free_block_ids
    assert loop_c.bookkeeper.snapshot() == loop_py.bookkeeper.snapshot()


def test_native_and_python_refuse_bad_sink_results_identically() -> None:
    if not native_loop_accel_available():
        pytest.skip("native C steady-loop extension unavailable on this host")

    cfg = SurrogateLoopConfig(
        resolved_max_num_scheduled_tokens=16,
        max_num_seqs=1,
        enable_chunked_prefill=True,
        long_prefill_token_threshold=0,
        max_model_len=64,
        queue_policy=SurrogateQueuePolicy.FCFS,
        scheduler_block_size=16,
        num_kv_blocks=8,
        reserve_mode=SurrogateReserveMode.NONE,
        watermark=0.0,
        enable_prefix_caching=False,
    )
    reqs = (SurrogateRequest("r0", 0, (1, 2, 3), 1),)

    for bad_sink, exc_type, pattern in (
        (lambda rec: None, RuntimeError, "no priced StepResult"),
        (
            lambda rec: StepResult(rec.step_index + 1, 10, rec.virtual_time_ps + 10),
            ValueError,
            "belongs to another step",
        ),
        (
            lambda rec: StepResult(rec.step_index, 10, rec.virtual_time_ps + 11),
            ValueError,
            "conserve release plus latency",
        ),
    ):
        for use_native in (True, False):
            loop = SurrogateServingLoop(cfg, reqs, _pool(8), _stamp())
            with pytest.raises(exc_type, match=pattern):
                loop.run(step_sink=bad_sink, _use_native_accel=use_native)
