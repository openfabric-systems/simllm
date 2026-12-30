"""Unit tests for PLAY-9 paged-block KV pressure classification and reconciliation."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import pytest

from simllm.preplay import (
    ForwardPhase,
    FrameworkPreplayTrace,
    FrameworkRequestTrace,
    FrameworkTraceProvenance,
    KvCacheEvent,
    KvEventKind,
    ObservedLayerDispatch,
    ObservedTokenDispatch,
    PromptFormat,
    SamplingConfig,
    StopReason,
)
from simllm.preplay.pressure import (
    PRESSURE_RECONCILIATION_SCHEMA,
    PressureDefectCode,
    PressureMechanism,
    compare_pressure_capacity_pair,
    pressure_reconciliation_from_json,
    pressure_reconciliation_to_json,
    reconcile_pressure_capture,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTATIONS_PATH = (
    REPO_ROOT
    / "examples"
    / "preplay_pressure_recompute_v1"
    / "expectations.json"
)
EXPECTATIONS_SHA256 = (
    "2165aa67f1894d699e90b71e0b55a05cf3160922da12d861cf89045947ad5fb2"
)


def _provenance(kv_token_capacity: int) -> FrameworkTraceProvenance:
    return FrameworkTraceProvenance(
        model_id="ibm-granite/granite-3.0-1b-a400m-instruct",
        model_revision="ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445",
        model_class="GraniteMoeForCausalLM",
        dtype="float32",
        tokenizer_sha256="a" * 64,
        sampling=SamplingConfig.greedy(),
        capture_host="test-host",
        runner="vllm-cpu",
        framework="vllm",
        framework_version="0.27.1",
        observed_source="6" * 40,
        authored_against_source="5" * 40,
        torch_version="2.13.0+cpu",
        device="cpu",
        torch_num_threads=8,
        engine_seed=173,
        eos_token_id=0,
        top_k=2,
        expert_count=4,
        moe_layer_indices=(0,),
        kv_page_size=16,
        kv_token_capacity=kv_token_capacity,
        dispatch_layer_mapping="framework-layer-id",
    )


def _dispatch_row(phase: ForwardPhase, idx: int, tok: int) -> ObservedTokenDispatch:
    return ObservedTokenDispatch(
        phase=phase,
        token_index=idx,
        token_id=tok,
        routing=(ObservedLayerDispatch(layer_index=0, expert_ids=(0, 1)),),
    )


def _req(
    request_id: str,
    prompt_len: int,
    out_len: int,
    *,
    cached: int = 0,
    preemptions: int = 0,
) -> FrameworkRequestTrace:
    inp = tuple(range(10, 10 + prompt_len))
    out = tuple(range(100, 100 + out_len))
    return FrameworkRequestTrace(
        request_id=request_id,
        prompt_sha256=hashlib.sha256(request_id.encode("utf-8")).hexdigest(),
        prompt_format=PromptFormat.TEXT,
        input_token_ids=inp,
        max_new_tokens=out_len,
        stop_strings=(),
        output_text=request_id,
        output_token_ids=out,
        output_length=out_len,
        stop_reason=StopReason.LENGTH_CAP,
        matched_stop_string=None,
        framework_cached_tokens=cached,
        framework_preemption_count=preemptions,
        prefill_dispatch=tuple(
            _dispatch_row(ForwardPhase.PREFILL, i, t) for i, t in enumerate(inp)
        ),
        decode_dispatch=tuple(
            _dispatch_row(ForwardPhase.DECODE, i, t)
            for i, t in enumerate(out[:-1])
        ),
    )


def _ev(
    seq: int,
    kind: KvEventKind,
    rid: str | None,
    tokens: int,
    blocks: tuple[int, ...] = (),
) -> KvCacheEvent:
    return KvCacheEvent(
        sequence=seq,
        kind=kind,
        request_id=rid,
        framework_step=None,
        token_count=tokens,
        block_ids=blocks,
        reason=(
            "scheduler-recompute"
            if kind is KvEventKind.PREEMPTION
            else ("prefix-cache-capacity" if kind is KvEventKind.EVICTION else None)
        ),
    )


def test_play9_frozen_expectations_and_chronology_digests():
    raw = EXPECTATIONS_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTATIONS_SHA256
    exp = json.loads(raw.decode("utf-8"))
    assert exp["task_id"] == "PLAY-9"
    for rel_path, expected_sha in exp["preserved_chronology_sha256"].items():
        observed = hashlib.sha256(
            (REPO_ROOT / rel_path).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        assert observed == expected_sha


def test_recompute_vs_deferral_vs_uncontended_classification_and_round_trip():
    # Low capacity 80 (usable 64 = 4 blocks): r0 and r1 run, r1 is preempted and resumed with a 16-token resume prefix hit.
    reqs_low = (
        _req("r0", 13, 16, cached=0, preemptions=0),
        _req("r1", 14, 16, cached=0, preemptions=1),
        _req("r2", 14, 16, cached=0, preemptions=0),
        _req("r3", 13, 16, cached=0, preemptions=0),
    )
    events_low = (
        _ev(0, KvEventKind.PREFIX_HIT, "r0", 0),
        _ev(1, KvEventKind.ALLOCATION, "r0", 16, (1,)),
        _ev(2, KvEventKind.PREFIX_HIT, "r1", 0),
        _ev(3, KvEventKind.ALLOCATION, "r1", 16, (2,)),
        _ev(4, KvEventKind.PREFIX_HIT, "r2", 0),
        _ev(5, KvEventKind.ALLOCATION, "r2", 16, (3,)),
        _ev(6, KvEventKind.PREFIX_HIT, "r3", 0),
        _ev(7, KvEventKind.ALLOCATION, "r3", 16, (4,)),
        # r0 expands -> r1 preempted!
        _ev(8, KvEventKind.RELEASE, "r1", 16, (2,)),
        _ev(9, KvEventKind.PREEMPTION, "r1", 16, (2,)),
        _ev(10, KvEventKind.EVICTION, None, 16, (2,)),
        _ev(11, KvEventKind.ALLOCATION, "r0", 16, (2,)),
        _ev(12, KvEventKind.RELEASE, "r0", 32, (2, 1)),
        _ev(13, KvEventKind.ALLOCATION, "r2", 16, (1,)),
        _ev(14, KvEventKind.ALLOCATION, "r3", 16, (2,)),
        _ev(15, KvEventKind.RELEASE, "r2", 32, (1, 3)),
        _ev(16, KvEventKind.RELEASE, "r3", 32, (2, 4)),
        # r1 polls once while deferred, then resumes with a post-preemption 16-token prefix hit + 16-token tail allocation!
        _ev(17, KvEventKind.PREFIX_HIT, "r1", 0),
        _ev(18, KvEventKind.PREFIX_HIT, "r1", 16, (3,)),
        _ev(19, KvEventKind.ALLOCATION, "r1", 16, (4,)),
        _ev(20, KvEventKind.RELEASE, "r1", 32, (4, 3)),
    )
    low_trace = FrameworkPreplayTrace(
        provenance=_provenance(80), requests=reqs_low, kv_events=events_low
    )
    low_rec = reconcile_pressure_capture(low_trace)
    assert not low_rec.defects
    assert low_rec.mechanism is PressureMechanism.TRUE_SCHEDULER_RECOMPUTE
    assert low_rec.total_preemption_events == 1
    assert low_rec.by_request_id("r1").initial_prefix_hit_tokens == 0
    assert low_rec.by_request_id("r1").resume_prefix_hit_tokens == 16
    assert low_rec.by_request_id("r1").deferred_prefix_poll_count == 1
    assert low_rec.by_request_id("r1").recompute_surplus_tokens == 16
    assert low_rec.peak_live_tokens == 64
    assert low_rec.final_live_tokens == 0

    wire = pressure_reconciliation_to_json(low_rec)
    assert wire["schema"] == PRESSURE_RECONCILIATION_SCHEMA
    assert pressure_reconciliation_from_json(json.loads(json.dumps(wire))) == low_rec

    # High capacity 256 (usable 240): 0 preemptions, UNCONTENDED.
    reqs_high = tuple(replace(r, framework_preemption_count=0) for r in reqs_low)
    events_high = (
        _ev(0, KvEventKind.PREFIX_HIT, "r0", 0),
        _ev(1, KvEventKind.ALLOCATION, "r0", 32, (1, 2)),
        _ev(2, KvEventKind.PREFIX_HIT, "r1", 0),
        _ev(3, KvEventKind.ALLOCATION, "r1", 32, (3, 4)),
        _ev(4, KvEventKind.PREFIX_HIT, "r2", 0),
        _ev(5, KvEventKind.ALLOCATION, "r2", 32, (5, 6)),
        _ev(6, KvEventKind.PREFIX_HIT, "r3", 0),
        _ev(7, KvEventKind.ALLOCATION, "r3", 32, (7, 8)),
        _ev(8, KvEventKind.RELEASE, "r0", 32, (2, 1)),
        _ev(9, KvEventKind.RELEASE, "r1", 32, (4, 3)),
        _ev(10, KvEventKind.RELEASE, "r2", 32, (6, 5)),
        _ev(11, KvEventKind.RELEASE, "r3", 32, (8, 7)),
    )
    high_trace = FrameworkPreplayTrace(
        provenance=_provenance(256), requests=reqs_high, kv_events=events_high
    )
    cmp = compare_pressure_capacity_pair(low_trace, high_trace)
    assert cmp.low_mechanism is PressureMechanism.TRUE_SCHEDULER_RECOMPUTE
    assert cmp.high_mechanism is PressureMechanism.UNCONTENDED
    assert cmp.exact_output_token_parity
    assert cmp.exact_stop_reason_parity
    assert cmp.defect_free

    # Admission deferral at 80 (2 waves of 2x32, 0 preemptions): ADMISSION_DEFERRAL.
    events_defer = (
        _ev(0, KvEventKind.PREFIX_HIT, "r0", 0),
        _ev(1, KvEventKind.ALLOCATION, "r0", 32, (1, 2)),
        _ev(2, KvEventKind.PREFIX_HIT, "r1", 0),
        _ev(3, KvEventKind.ALLOCATION, "r1", 32, (3, 4)),
        _ev(4, KvEventKind.PREFIX_HIT, "r2", 0),
        _ev(5, KvEventKind.RELEASE, "r0", 32, (2, 1)),
        _ev(6, KvEventKind.RELEASE, "r1", 32, (4, 3)),
        _ev(7, KvEventKind.PREFIX_HIT, "r2", 0),
        _ev(8, KvEventKind.ALLOCATION, "r2", 32, (1, 2)),
        _ev(9, KvEventKind.PREFIX_HIT, "r3", 0),
        _ev(10, KvEventKind.ALLOCATION, "r3", 32, (3, 4)),
        _ev(11, KvEventKind.RELEASE, "r2", 32, (2, 1)),
        _ev(12, KvEventKind.RELEASE, "r3", 32, (4, 3)),
    )
    defer_trace = FrameworkPreplayTrace(
        provenance=_provenance(80), requests=reqs_high, kv_events=events_defer
    )
    defer_rec = reconcile_pressure_capture(defer_trace)
    assert not defer_rec.defects
    assert defer_rec.mechanism is PressureMechanism.ADMISSION_DEFERRAL
    assert defer_rec.total_preemption_events == 0

    spec = importlib.util.spec_from_file_location(
        "play9_run_study",
        REPO_ROOT / "examples" / "preplay_pressure_recompute_v1" / "run_study.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    runner_controls = mod._evaluate_refusal_controls(low_trace)
    assert len(runner_controls) == 6
    assert all(c["passed"] for c in runner_controls)


def test_defect_and_schema_refusal_controls():
    req = _req("r0", 13, 16, cached=0, preemptions=0)
    clean_events = (
        _ev(0, KvEventKind.PREFIX_HIT, "r0", 0),
        _ev(1, KvEventKind.ALLOCATION, "r0", 32, (1, 2)),
        _ev(2, KvEventKind.RELEASE, "r0", 32, (2, 1)),
    )
    base_trace = FrameworkPreplayTrace(
        provenance=_provenance(80), requests=(req,), kv_events=clean_events
    )

    # R1: counter mismatch
    bad_cnt = FrameworkPreplayTrace(
        provenance=_provenance(80),
        requests=(replace(req, framework_preemption_count=2),),
        kv_events=clean_events,
    )
    codes1 = {d.code for d in reconcile_pressure_capture(bad_cnt).defects}
    assert PressureDefectCode.PREEMPTION_COUNTER_MISMATCH in codes1

    # R2: initial prefix-hit mismatch
    bad_hit = FrameworkPreplayTrace(
        provenance=_provenance(80),
        requests=(replace(req, framework_cached_tokens=16),),
        kv_events=clean_events,
    )
    codes2 = {d.code for d in reconcile_pressure_capture(bad_hit).defects}
    assert PressureDefectCode.INITIAL_PREFIX_HIT_MISMATCH in codes2

    # R3: unexplained surplus without preemption
    surplus_events = (
        _ev(0, KvEventKind.PREFIX_HIT, "r0", 0),
        _ev(1, KvEventKind.ALLOCATION, "r0", 48, (1, 2, 3)),
        _ev(2, KvEventKind.RELEASE, "r0", 48, (3, 2, 1)),
    )
    bad_surplus = FrameworkPreplayTrace(
        provenance=_provenance(80), requests=(req,), kv_events=surplus_events
    )
    codes3 = {d.code for d in reconcile_pressure_capture(bad_surplus).defects}
    assert PressureDefectCode.UNEXPLAINED_BLOCK_SURPLUS in codes3

    # R4: unreleased blocks at quiescence
    leak_events = clean_events[:2]
    bad_leak = FrameworkPreplayTrace(
        provenance=_provenance(80), requests=(req,), kv_events=leak_events
    )
    codes4 = {d.code for d in reconcile_pressure_capture(bad_leak).defects}
    assert PressureDefectCode.NONZERO_FINAL_OCCUPANCY in codes4

    # R5: usable capacity overrun (usable=64, allocating 80)
    overrun_events = (
        _ev(0, KvEventKind.PREFIX_HIT, "r0", 0),
        _ev(1, KvEventKind.ALLOCATION, "r0", 80, (1, 2, 3, 4, 5)),
        _ev(2, KvEventKind.RELEASE, "r0", 80, (5, 4, 3, 2, 1)),
    )
    bad_over = FrameworkPreplayTrace(
        provenance=_provenance(80), requests=(req,), kv_events=overrun_events
    )
    codes5 = {d.code for d in reconcile_pressure_capture(bad_over).defects}
    assert PressureDefectCode.USABLE_CAPACITY_OVERRUN in codes5

    # R6: strict wire schema and comparator mismatched-request rejection
    wire = pressure_reconciliation_to_json(reconcile_pressure_capture(base_trace))
    with pytest.raises(ValueError, match="schema"):
        pressure_reconciliation_from_json({**wire, "schema": "bad"})
    with pytest.raises(ValueError, match="unknown fields"):
        pressure_reconciliation_from_json({**wire, "extra": 1})
    other_high = FrameworkPreplayTrace(
        provenance=_provenance(256),
        requests=(_req("r-other", 13, 16, cached=0, preemptions=0),),
        kv_events=(
            _ev(0, KvEventKind.PREFIX_HIT, "r-other", 0),
            _ev(1, KvEventKind.ALLOCATION, "r-other", 32, (1, 2)),
            _ev(2, KvEventKind.RELEASE, "r-other", 32, (2, 1)),
        ),
    )
    with pytest.raises(ValueError, match="request sets differ"):
        compare_pressure_capacity_pair(base_trace, other_high)
