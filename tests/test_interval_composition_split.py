"""Unit tests for PLAY-15 inter-token decode interval composition splitting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields, replace
from fractions import Fraction
from pathlib import Path

import pytest

from simllm.backends import (
    DecodeIntervalRecord,
    HtsimRequestMetricReducer,
    IntervalStepComposition,
    MediumAttribution,
    RequestLatencyTotals,
    ScheduledStepMember,
    StepLocalityOutcome,
    compare_request_tpot_composition,
)
from simllm.core import (
    LatencyAttribution,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    StepResult,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTATIONS_PATH = (
    REPO_ROOT / "examples" / "interval_composition_split_v1" / "expectations.json"
)
EXPECTED_EXPECTATIONS_SHA256 = (
    "0fd5d36d6ecce696e29b32455fb6ed3d25be9020fdc40672c2f6c69564e246b2"
)


def _record(
    step_index: int,
    virtual_time_ps: int,
    scheduled: list[ScheduledRequest],
    *,
    num_sampled: int | None = None,
    sampled_request_ids: list[str] | None = None,
) -> StepRecord:
    return StepRecord(
        step_index=step_index,
        virtual_time_ps=virtual_time_ps,
        scheduled=scheduled,
        num_sampled=len(scheduled) if num_sampled is None else num_sampled,
        sampled_request_ids=sampled_request_ids,
    )


def _result(step_index: int, virtual_time_ps: int, step_latency_ps: int) -> StepResult:
    return StepResult(
        step_index=step_index,
        step_latency_ps=step_latency_ps,
        completed_at_ps=virtual_time_ps + step_latency_ps,
    )


def _locality(step_index: int, compute_ps: int, fabric_ps: int) -> StepLocalityOutcome:
    return StepLocalityOutcome(
        step_index=step_index,
        authority="execution-graph",
        compatibility_fast_path=True,
        total_directed_bytes=2048,
        fabric_directed_bytes=2048,
        nvlink_directed_bytes=0,
        fabric_segments=1,
        nvlink_segments=0,
        phase_count=2,
        backend_runs=1,
        compute_service_ps=compute_ps,
        nvlink_service_ps=0,
        nvlink_bandwidth_bytes_per_second=1,
        fabric_phase_service_ps=(0, fabric_ps),
        composed_phase_service_ps=(compute_ps, fabric_ps),
    )


def test_play15_frozen_expectations_artifact_is_intact():
    raw = EXPECTATIONS_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED_EXPECTATIONS_SHA256
    payload = json.loads(raw.decode("utf-8"))
    assert payload["task_id"] == "PLAY-15"
    assert payload["status"] == "EXPECTATIONS_ONLY"
    assert payload["denominators"]["cells"] == 9
    assert payload["denominators"]["paired_request_comparisons"] == 24


def test_request_latency_totals_keeps_exact_accepted_schema():
    names = tuple(item.name for item in fields(RequestLatencyTotals))
    assert names == (
        "request_id",
        "arrived_at_ps",
        "first_token_at_ps",
        "last_token_at_ps",
        "token_count",
        "ttft_ps",
        "tpot_ps",
        "ttft_attribution",
        "decode_attribution",
        "ttft_media",
        "decode_media",
    )


def test_reducer_records_decode_intervals_and_isolates_prefill_intrusion():
    #: Fast run (200G analog): r01 has two 2-token decode intervals after prefill.
    fast = HtsimRequestMetricReducer({"r00": 0, "r01": 1_000, "r02": 2_000})
    fast.consume(
        _record(0, 0, [ScheduledRequest("r00", RequestPhase.PREFILL, 19, context_length=19)]),
        _result(0, 0, 500),
        _locality(0, 100, 400),
    )
    fast.consume(
        _record(1, 500, [ScheduledRequest("r00", RequestPhase.DECODE, 1, context_length=20)]),
        _result(1, 500, 600),
        _locality(1, 100, 500),
    )
    #: Step 2 at t=1100 >= 1000: r01 prefills alongside r00 decode (ctx=21).
    fast.consume(
        _record(
            2,
            1_100,
            [
                ScheduledRequest("r00", RequestPhase.DECODE, 1, context_length=21),
                ScheduledRequest("r01", RequestPhase.PREFILL, 15, context_length=15),
            ],
        ),
        _result(2, 1_100, 500),
        _locality(2, 100, 400),
    )
    #: Step 3 at t=1600 < 2000: r01 interval 1 [r00 decode, r01 decode].
    fast.consume(
        _record(
            3,
            1_600,
            [
                ScheduledRequest("r00", RequestPhase.DECODE, 1, context_length=22),
                ScheduledRequest("r01", RequestPhase.DECODE, 1, context_length=16),
            ],
        ),
        _result(3, 1_600, 234),
        _locality(3, 100, 134),
    )
    #: Step 4 at t=1834 < 2000: r01 interval 2 [r00 decode, r01 decode], still before r02!
    fast.consume(
        _record(
            4,
            1_834,
            [
                ScheduledRequest("r00", RequestPhase.DECODE, 1, context_length=23),
                ScheduledRequest("r01", RequestPhase.DECODE, 1, context_length=17),
            ],
        ),
        _result(4, 1_834, 232),
        _locality(4, 100, 132),
    )

    #: Slow run (100G analog): slower prefill lets r02 arrive before r01's 3rd token.
    slow = HtsimRequestMetricReducer({"r00": 0, "r01": 1_000, "r02": 2_000})
    slow.consume(
        _record(0, 0, [ScheduledRequest("r00", RequestPhase.PREFILL, 19, context_length=19)]),
        _result(0, 0, 1_000),
        _locality(0, 100, 900),
    )
    #: Step 1 at t=1000: r01 prefills alongside r00 decode (ctx=20, shifted vs 21 in fast!).
    slow.consume(
        _record(
            1,
            1_000,
            [
                ScheduledRequest("r00", RequestPhase.DECODE, 1, context_length=20),
                ScheduledRequest("r01", RequestPhase.PREFILL, 15, context_length=15),
            ],
        ),
        _result(1, 1_000, 800),
        _locality(1, 100, 700),
    )
    #: Step 2 at t=1800 < 2000: r01 interval 1 [r00 decode, r01 decode] -> cohort matches!
    slow.consume(
        _record(
            2,
            1_800,
            [
                ScheduledRequest("r00", RequestPhase.DECODE, 1, context_length=21),
                ScheduledRequest("r01", RequestPhase.DECODE, 1, context_length=16),
            ],
        ),
        _result(2, 1_800, 272),
        _locality(2, 100, 172),
    )
    #: Step 3 at t=2072 >= 2000: r02's 18-token prefill intrudes into r01 interval 2!
    slow.consume(
        _record(
            3,
            2_072,
            [
                ScheduledRequest("r00", RequestPhase.DECODE, 1, context_length=22),
                ScheduledRequest("r01", RequestPhase.DECODE, 1, context_length=17),
                ScheduledRequest("r02", RequestPhase.PREFILL, 18, context_length=18),
            ],
        ),
        _result(3, 2_072, 952),
        _locality(3, 120, 832),
    )

    fast_totals = {row.request_id: row for row in fast.totals()}["r01"]
    slow_totals = {row.request_id: row for row in slow.totals()}["r01"]
    fast_ivs = fast.decode_intervals()["r01"]
    slow_ivs = slow.decode_intervals()["r01"]

    comparison = compare_request_tpot_composition(
        fast_totals, slow_totals, fast_ivs, slow_ivs
    )
    assert comparison.token_count == 3
    assert comparison.interval_count == 2
    assert comparison.stable_interval_count == 1
    assert comparison.changed_interval_count == 1
    assert comparison.unsplit_tpot_ratio == Fraction(1_224, 466)
    assert comparison.unsplit_tpot_ratio > Fraction(2)
    assert comparison.stable_tpot_ratio == Fraction(272, 234)
    assert Fraction(1) < comparison.stable_tpot_ratio < Fraction(2)
    assert comparison.serialization_span_delta_ps == 38
    assert comparison.coscheduling_span_delta_ps == 720
    assert comparison.serialization_tpot_delta_ps == Fraction(19)
    assert comparison.coscheduling_tpot_delta_ps == Fraction(360)
    assert (
        comparison.reference_tpot_ps
        + comparison.serialization_tpot_delta_ps
        + comparison.coscheduling_tpot_delta_ps
        == comparison.candidate_tpot_ps
    )
    assert comparison.intervals[0].is_composition_stable is True
    assert comparison.intervals[0].is_exact_context_matched is False
    assert comparison.intervals[1].is_composition_stable is False
    assert comparison.intervals[1].candidate.steps[0].has_prefill is True
    assert comparison.intervals[1].candidate.steps[0].total_new_tokens == 20


def test_multi_step_unsampled_interval_and_queue_wait_are_tracked():
    def _build(*, extra_queue_ps: int) -> tuple[RequestLatencyTotals, tuple[DecodeIntervalRecord, ...]]:
        reducer = HtsimRequestMetricReducer({"r0": 0, "r1": 0})
        reducer.consume(
            _record(0, 0, [ScheduledRequest("r0", RequestPhase.PREFILL, 4, context_length=4)]),
            _result(0, 0, 200),
            _locality(0, 50, 150),
        )
        #: Unsampled mid-interval chunk step (e.g. retraction re-prefill chunk).
        reducer.consume(
            _record(
                1,
                200 + extra_queue_ps,
                [
                    ScheduledRequest("r0", RequestPhase.PREFILL, 2, context_length=2),
                    ScheduledRequest("r1", RequestPhase.DECODE, 1, context_length=5),
                ],
                num_sampled=1,
                sampled_request_ids=["r1"],
            ),
            _result(1, 200 + extra_queue_ps, 150),
            _locality(1, 50, 100),
        )
        reducer.consume(
            _record(2, 350 + extra_queue_ps, [ScheduledRequest("r0", RequestPhase.PREFILL, 3, context_length=5)]),
            _result(2, 350 + extra_queue_ps, 180),
            _locality(2, 60, 120),
        )
        totals = {row.request_id: row for row in reducer.totals()}["r0"]
        return totals, reducer.decode_intervals()["r0"]

    ref_totals, ref_ivs = _build(extra_queue_ps=0)
    assert len(ref_ivs) == 1
    assert len(ref_ivs[0].steps) == 2
    assert [step.step_index for step in ref_ivs[0].steps] == [1, 2]

    #: Identical multi-step chain with zero queue wait is composition-stable.
    same_totals, same_ivs = _build(extra_queue_ps=0)
    stable = compare_request_tpot_composition(ref_totals, same_totals, ref_ivs, same_ivs)
    assert stable.stable_interval_count == 1
    assert stable.changed_interval_count == 0
    assert stable.coscheduling_tpot_delta_ps == Fraction(0)

    #: Non-zero scheduler deferral queue wait inside the interval moves it to changed.
    queued_totals, queued_ivs = _build(extra_queue_ps=90)
    queued = compare_request_tpot_composition(ref_totals, queued_totals, ref_ivs, queued_ivs)
    assert queued.stable_interval_count == 0
    assert queued.changed_interval_count == 1
    assert queued.coscheduling_span_delta_ps == 90
    assert queued.coscheduling_tpot_delta_ps == Fraction(90)


def test_refusal_controls_reject_invalid_paired_comparisons():
    reducer_a = HtsimRequestMetricReducer({"r0": 0, "r1": 0})
    reducer_a.consume(
        _record(
            0,
            0,
            [
                ScheduledRequest("r0", RequestPhase.PREFILL, 4, context_length=4),
                ScheduledRequest("r1", RequestPhase.PREFILL, 4, context_length=4),
            ],
        ),
        _result(0, 0, 200),
        _locality(0, 50, 150),
    )
    reducer_a.consume(
        _record(1, 200, [ScheduledRequest("r0", RequestPhase.DECODE, 1, context_length=5)]),
        _result(1, 200, 100),
        _locality(1, 40, 60),
    )
    totals_by_id = {row.request_id: row for row in reducer_a.totals()}
    intervals_by_id = reducer_a.decode_intervals()

    #: R1: mismatched request_id.
    r0_totals = totals_by_id["r0"]
    r0_ivs = intervals_by_id["r0"]
    fake_other = replace(r0_totals, request_id="r9")
    with pytest.raises(ValueError, match="cannot compare different requests"):
        compare_request_tpot_composition(r0_totals, fake_other, r0_ivs, r0_ivs)

    #: R2: mismatched token_count.
    reducer_longer = HtsimRequestMetricReducer({"r0": 0})
    reducer_longer.consume(
        _record(0, 0, [ScheduledRequest("r0", RequestPhase.PREFILL, 4, context_length=4)]),
        _result(0, 0, 200),
        _locality(0, 50, 150),
    )
    reducer_longer.consume(
        _record(1, 200, [ScheduledRequest("r0", RequestPhase.DECODE, 1, context_length=5)]),
        _result(1, 200, 100),
        _locality(1, 40, 60),
    )
    reducer_longer.consume(
        _record(2, 300, [ScheduledRequest("r0", RequestPhase.DECODE, 1, context_length=6)]),
        _result(2, 300, 100),
        _locality(2, 40, 60),
    )
    longer_totals = reducer_longer.totals()[0]
    longer_ivs = reducer_longer.decode_intervals()["r0"]
    with pytest.raises(ValueError, match="token_count differs"):
        compare_request_tpot_composition(r0_totals, longer_totals, r0_ivs, longer_ivs)

    #: R3: single-token request without TPOT.
    r1_totals = totals_by_id["r1"]
    r1_ivs = intervals_by_id["r1"]
    assert r1_totals.tpot_ps is None and r1_ivs == ()
    with pytest.raises(ValueError, match="no inter-token TPOT"):
        compare_request_tpot_composition(r1_totals, r1_totals, r1_ivs, r1_ivs)

    #: R4: corrupted interval span that does not conserve totals.last_token_at_ps.
    corrupted_iv = DecodeIntervalRecord(
        request_id="r0",
        interval_index=1,
        from_token_index=1,
        to_token_index=2,
        started_at_ps=200,
        completed_at_ps=290,
        latency_ps=90,
        attribution=LatencyAttribution(kernel_ps=40, collective_ps=50),
        media=MediumAttribution(kernel_ps=40, fabric_ps=50),
        steps=(
            IntervalStepComposition(
                step_index=1,
                scheduled=(ScheduledStepMember("r0", RequestPhase.DECODE, 1, 5),),
            ),
        ),
    )
    with pytest.raises(ValueError, match="end at 290 ps, expected 300 ps"):
        compare_request_tpot_composition(r0_totals, r0_totals, (corrupted_iv,), r0_ivs)
