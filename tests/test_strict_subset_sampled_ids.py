"""Unit tests for CORE-17 strict-subset StepRecord.sampled_request_ids emission."""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

import pytest

from simllm.adapters.sglang.worker import BatchRow, SglStepTranslator
from simllm.adapters.vllm.executor import StepTranslator
from simllm.backends import HtsimRequestMetricReducer, StepLocalityOutcome
from simllm.core import (
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CompletionReducer,
    ComputeWork,
    ExecutionGraph,
    ExecutionOperation,
    OperationCorrelation,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    VirtualClock,
    sampled_request_ids,
    step_record_from_json,
    step_record_to_json,
    step_records_from_jsonl,
    step_records_to_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTATIONS_PATH = (
    REPO_ROOT / "examples" / "strict_subset_sampled_ids_v1" / "expectations.json"
)
EXPECTED_EXPECTATIONS_SHA256 = (
    "662f83cdf6658236a68c489d85b8f0dcec8665e7c4854cd45bdeb766bafdff25"
)
NO_REPLAY_FIXTURE_PATH = (
    REPO_ROOT / "tests" / "fixtures" / "vllm" / "no_replay_r1_p4_steps.jsonl"
)
EXPECTED_NO_REPLAY_SHA256 = (
    "71862c9a49814bef3fc830f647f1b439d9c4d6ad0ef9707be6597528adb1808a"
)


def _reduce_one(
    reducer: CompletionReducer,
    runtime: CoarseDeviceRuntime,
    record: StepRecord,
    *,
    duration_ps: int = 1_000_000,
):
    request_ids = tuple(item.request_id for item in record.scheduled)
    op = ExecutionOperation(
        operation_id=f"op-{record.step_index}",
        rank=0,
        logical_queue="compute",
        work=ComputeWork("step-compute", nominal_duration_ps=duration_ps),
        correlation=OperationCorrelation(request_ids=request_ids),
    )
    graph = ExecutionGraph(
        execution_id=f"graph-{record.step_index}",
        step_index=record.step_index,
        released_at_ps=record.virtual_time_ps,
        operations=(op,),
        completion_operation_ids=(op.operation_id,),
    )
    execution = runtime.execute(graph)
    assert runtime.last_report is not None
    return reducer.reduce(record, graph, execution, runtime.last_report)


def _locality(step_index: int, compute_ps: int = 1_000_000) -> StepLocalityOutcome:
    return StepLocalityOutcome(
        step_index=step_index,
        authority="execution-graph",
        compatibility_fast_path=True,
        total_directed_bytes=0,
        fabric_directed_bytes=0,
        nvlink_directed_bytes=0,
        fabric_segments=0,
        nvlink_segments=0,
        phase_count=1,
        backend_runs=0,
        compute_service_ps=compute_ps,
        nvlink_service_ps=0,
        nvlink_bandwidth_bytes_per_second=1,
        fabric_phase_service_ps=(0,),
        composed_phase_service_ps=(compute_ps,),
    )


def test_core17_frozen_expectations_and_committed_fixture_intact():
    raw = EXPECTATIONS_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED_EXPECTATIONS_SHA256
    payload = json.loads(raw.decode("utf-8"))
    assert payload["task_id"] == "CORE-17"
    assert payload["status"] == "EXPECTATIONS_ONLY"

    fixture_bytes = NO_REPLAY_FIXTURE_PATH.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(fixture_bytes).hexdigest() == EXPECTED_NO_REPLAY_SHA256
    records = step_records_from_jsonl(NO_REPLAY_FIXTURE_PATH)
    raw_lines = [
        json.loads(line)
        for line in fixture_bytes.decode("utf-8").splitlines()
        if line.strip()
    ]
    assert step_records_to_json(records) == raw_lines


def test_vllm_translator_populates_strict_subset_and_preserves_zero_and_all_sample():
    translator = StepTranslator()
    clock = VirtualClock()
    runtime = CoarseDeviceRuntime(CoarseDeviceProfile())
    core_reducer = CompletionReducer(clock)
    htsim_reducer = HtsimRequestMetricReducer({"d0": 0, "p_done": 2_000_000, "p_chunk": 2_000_000})

    #: Step 0: zero-sample chunked prefill (12 of 16 tokens for d0).
    translator.add_new_request("d0", prompt_len=16, num_computed_tokens=0)
    s0 = translator.translate(
        step_index=0,
        virtual_time_ps=clock.now_ps,
        num_scheduled_tokens={"d0": 12},
        num_computed_tokens={"d0": 0},
    )
    assert s0.record.num_sampled == 0
    assert s0.record.sampled_request_ids is None
    assert "sampled_request_ids" not in step_record_to_json(s0.record)
    assert sampled_request_ids(s0.record) == set()
    r0 = _reduce_one(core_reducer, runtime, s0.record)
    assert r0.request_metrics == ()
    assert htsim_reducer.consume(s0.record, r0, _locality(0)) == ()

    #: Step 1: all-sample prefill completion for d0 (4 of 16 tokens).
    translator.update_cached_request("d0", num_computed_tokens=12, num_output_tokens=0)
    s1 = translator.translate(
        step_index=1,
        virtual_time_ps=clock.now_ps,
        num_scheduled_tokens={"d0": 4},
        num_computed_tokens={"d0": 12},
    )
    assert s1.record.num_sampled == 1
    assert s1.record.sampled_request_ids is None
    assert "sampled_request_ids" not in step_record_to_json(s1.record)
    assert sampled_request_ids(s1.record) == {"d0"}
    r1 = _reduce_one(core_reducer, runtime, s1.record)
    assert [m.request_id for m in r1.request_metrics] == ["d0"]
    htsim_reducer.consume(s1.record, r1, _locality(1))

    #: Step 2: 3-role mixed batch (d0 decode + p_done completed prefill + p_chunk mid-chunk).
    translator.update_cached_request("d0", num_computed_tokens=16, num_output_tokens=1)
    translator.add_new_request("p_done", prompt_len=6, num_computed_tokens=0)
    translator.add_new_request("p_chunk", prompt_len=20, num_computed_tokens=0)
    s2 = translator.translate(
        step_index=2,
        virtual_time_ps=clock.now_ps,
        num_scheduled_tokens={"d0": 1, "p_done": 6, "p_chunk": 5},
        num_computed_tokens={"d0": 16, "p_done": 0, "p_chunk": 0},
    )
    assert s2.record.num_sampled == 2
    assert len(s2.record.scheduled) == 3
    assert s2.record.sampled_request_ids == ["d0", "p_done"]
    wire_s2 = step_record_to_json(s2.record)
    assert wire_s2["sampled_request_ids"] == ["d0", "p_done"]
    assert step_record_from_json(wire_s2) == s2.record
    r2 = _reduce_one(core_reducer, runtime, s2.record)
    assert [m.request_id for m in r2.request_metrics] == ["d0", "p_done"]
    htsim_reducer.consume(s2.record, r2, _locality(2))

    #: Step 3: all-sample completion (d0 decode + p_done decode + p_chunk final 15 tokens).
    translator.update_cached_request("d0", num_computed_tokens=17, num_output_tokens=2)
    translator.update_cached_request("p_done", num_computed_tokens=6, num_output_tokens=1)
    translator.update_cached_request("p_chunk", num_computed_tokens=5, num_output_tokens=0)
    s3 = translator.translate(
        step_index=3,
        virtual_time_ps=clock.now_ps,
        num_scheduled_tokens={"d0": 1, "p_done": 1, "p_chunk": 15},
        num_computed_tokens={"d0": 17, "p_done": 6, "p_chunk": 5},
    )
    assert s3.record.num_sampled == 3
    assert s3.record.sampled_request_ids is None
    assert "sampled_request_ids" not in step_record_to_json(s3.record)
    r3 = _reduce_one(core_reducer, runtime, s3.record)
    assert [m.request_id for m in r3.request_metrics] == ["d0", "p_done", "p_chunk"]
    htsim_reducer.consume(s3.record, r3, _locality(3))

    totals = {row.request_id: row for row in htsim_reducer.totals()}
    assert totals["d0"].ttft_ps == 2_000_000
    assert totals["p_done"].ttft_ps == 1_000_000
    assert totals["p_chunk"].ttft_ps == 2_000_000
    assert totals["d0"].tpot_ps == Fraction(1_000_000)
    assert totals["p_done"].tpot_ps == Fraction(1_000_000)


def test_sglang_translator_three_role_mixed_and_legacy_wire_preservation():
    default_tr = SglStepTranslator()
    rows = [
        BatchRow("p_done", is_decode=False, num_new_tokens=6, context_length=6, produces_token=True),
        BatchRow("p_chunk", is_decode=False, num_new_tokens=5, context_length=5, produces_token=False),
        BatchRow("d0", is_decode=True, num_new_tokens=1, context_length=17, produces_token=True),
    ]
    rec = default_tr.translate(step_index=0, virtual_time_ps=0, rows=rows)
    assert rec.num_sampled == 2
    assert rec.sampled_request_ids == ["p_done", "d0"]
    assert sampled_request_ids(rec) == {"p_done", "d0"}

    clock = VirtualClock()
    runtime = CoarseDeviceRuntime(CoarseDeviceProfile())
    core_reducer = CompletionReducer(clock)
    res = _reduce_one(core_reducer, runtime, rec)
    assert [m.request_id for m in res.request_metrics] == ["p_done", "d0"]

    compat_tr = SglStepTranslator(sample_identity=False)
    unchunked = [
        BatchRow("u0", is_decode=False, num_new_tokens=8, context_length=8, produces_token=True),
        BatchRow("u1", is_decode=False, num_new_tokens=8, context_length=8, produces_token=True),
    ]
    legacy_rec = compat_tr.translate(step_index=0, virtual_time_ps=0, rows=unchunked)
    assert legacy_rec.num_sampled is None
    assert legacy_rec.sampled_request_ids is None
    wire = step_record_to_json(legacy_rec)
    assert "num_sampled" not in wire
    assert "sampled_request_ids" not in wire
    assert sampled_request_ids(legacy_rec) == {"u0", "u1"}


def test_core5_reducer_decode_inference_and_refusals_preserved():
    scheduled = [
        ScheduledRequest("d0", RequestPhase.DECODE, 1, context_length=9),
        ScheduledRequest("p0", RequestPhase.PREFILL, 4, context_length=4),
        ScheduledRequest("p1", RequestPhase.PREFILL, 4, context_length=4),
    ]
    #: Unique decode-only inference when sampled_request_ids is omitted.
    decode_only = StepRecord(0, 0, scheduled, num_sampled=1, sampled_request_ids=None)
    assert sampled_request_ids(decode_only) == {"d0"}

    #: R1: ambiguous partial prefill without sampled_request_ids.
    ambiguous = StepRecord(0, 0, scheduled, num_sampled=2, sampled_request_ids=None)
    with pytest.raises(ValueError, match="CORE-17"):
        sampled_request_ids(ambiguous)

    #: R2: unscheduled sampled_request_ids entry.
    with pytest.raises(ValueError, match="unscheduled"):
        sampled_request_ids(
            StepRecord(0, 0, scheduled, num_sampled=1, sampled_request_ids=["ghost"])
        )

    #: R3: duplicate sampled_request_ids entry.
    with pytest.raises(ValueError, match="unique"):
        sampled_request_ids(
            StepRecord(
                0, 0, scheduled, num_sampled=2, sampled_request_ids=["d0", "d0"]
            )
        )

    #: R4: cardinality disagreement with num_sampled.
    with pytest.raises(ValueError, match="cardinality"):
        sampled_request_ids(
            StepRecord(0, 0, scheduled, num_sampled=2, sampled_request_ids=["d0"])
        )
