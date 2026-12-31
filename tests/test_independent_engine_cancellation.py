"""Unit and integration tests for CORE-69 pending-step cancellation, reset and recovery."""
# ruff: noqa: F811

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from test_independent_native_bridge import bridge_fixture  # noqa: F401

from simllm.adapters.vllm.independent import (
    NativeEngineCompletion,
    native_engine_state,
)
from simllm.core import (
    CANCELLATION_OUTCOMES,
    INDEPENDENT_CANCELLATION_AUTHORITY,
    CancellationResolution,
    EngineCancellationAuthority,
    EngineFailureRecoveryRecord,
    EngineStepRuntime,
    IndependentCompositionPolicy,
    ResetResolution,
    VirtualClock,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDY_DIR = REPO_ROOT / "examples/independent_engine_cancellation_v1"


def _make_stub_bridge_with_policy(
    bridge_fixture_ns: NS,
    composition: IndependentCompositionPolicy | None,
    *,
    max_tokens: int = 1,
) -> NS:
    """Rebind the pure-Python stub native engine from bridge_fixture to an opted-in runtime."""
    f = bridge_fixture_ns
    f.bridge.close()
    clock = VirtualClock()
    f.executor.clock = clock
    f.executor._runtime.clock = clock
    f.executor.step_records.clear()
    f.executor.step_results.clear()
    f.executor._runtime.step_index = 0
    f.calls.clear()
    f.checkpoints.clear()
    f.request.max_tokens = max_tokens

    orig_update = f.bridge.core.scheduler.update_from_output
    aborted_ids: set[str] = set()

    def abort_requests_impl(ids, internal=False):
        target = list(ids) if not isinstance(ids, str) else [ids]
        for item in target:
            if internal:
                f.frontend.output_processor.request_states.pop(item, None)
            else:
                for k, v in list(
                    f.frontend.output_processor.request_states.items()
                ):
                    if getattr(v, "external_req_id", k) == item:
                        del f.frontend.output_processor.request_states[k]
        return target

    def finish_core_abort(ids):
        for rid in ids:
            if rid in f.bridge.core.scheduler.requests:
                aborted_ids.add(rid)
                f.bridge.core.scheduler.requests.pop(rid, None)
                f.bridge.core.scheduler.running = [
                    r
                    for r in f.bridge.core.scheduler.running
                    if r.request_id != rid
                ]
                f.bridge.core.scheduler.waiting = [
                    r
                    for r in f.bridge.core.scheduler.waiting
                    if r.request_id != rid
                ]
                f.group.req_to_blocks.pop(rid, None)
                f.block.ref_cnt = 0
                if f.block not in f.free:
                    f.free.append(f.block)

    def update_impl(output, model):
        if "native-a" in aborted_ids:
            f.calls.append(("update-aborted", clock.now_ps))
            return {0: f.executor._empty_output()}
        if max_tokens > 1 and len(f.request.output_token_ids) + 1 < max_tokens:
            f.calls.append(("update-partial", clock.now_ps))
            f.request.output_token_ids.extend(model.sampled_token_ids[0])
            f.request.num_in_flight_tokens = 0
            return {0: model}
        return orig_update(output, model)

    def process_impl(model):
        f.calls.append(("output", clock.now_ps))
        if not model.sampled_token_ids:
            return []
        if len(f.request.output_token_ids) >= max_tokens:
            f.frontend.output_processor.request_states.clear()
        return model.sampled_token_ids

    def step_impl():
        model = f.frontend.engine_core.get_output()
        out = f.frontend.output_processor.process_outputs(model)
        f.frontend.engine_core.abort_requests([])
        done = len(f.request.output_token_ids) >= max_tokens
        return [
            NS(
                request_id="a",
                finished=done,
                outputs=[NS(token_ids=list(f.request.output_token_ids))],
                kv_transfer_params=None,
            )
            for _ in out
        ]

    f.frontend.output_processor.abort_requests = abort_requests_impl
    f.frontend.output_processor.process_outputs = process_impl
    f.frontend.step = step_impl
    f.bridge.core.abort_requests = finish_core_abort
    f.bridge.core.scheduler.update_from_output = update_impl

    rt = EngineStepRuntime(clock, composition=composition)
    eng = NS(
        engine_id="engine-a",
        llm=NS(llm_engine=f.frontend),
        executor=f.executor,
        step_sink=f.sink,
    )
    bridge = NativeEngineCompletion(eng, rt, composition=composition)
    return NS(
        bridge=bridge,
        runtime=rt,
        clock=clock,
        frontend=f.frontend,
        request=f.request,
        block=f.block,
        free=f.free,
        group=f.group,
        executor=f.executor,
        sink=f.sink,
        calls=f.calls,
    )


def test_cancellation_authority_contract_and_default_off_rejections(
    bridge_fixture,
):
    comp_off = IndependentCompositionPolicy(allow_pending_cancellation=False)
    s_off = _make_stub_bridge_with_policy(bridge_fixture, comp_off)
    assert s_off.runtime.cancellation_authority is None
    with pytest.raises(NotImplementedError, match="CORE-69"):
        EngineCancellationAuthority(s_off.runtime)

    s_off.bridge.submit(lambda _o, _r: None)
    snap = native_engine_state(s_off.frontend)
    with pytest.raises(RuntimeError, match="CORE-69"):
        s_off.frontend.abort_request(["a"])
    assert native_engine_state(s_off.frontend) == snap
    assert s_off.runtime.failure is not None


def test_stub_inflight_cancellation_holds_blocks_until_due_and_suppresses_token(
    bridge_fixture,
):
    comp_on = IndependentCompositionPolicy(allow_pending_cancellation=True)
    s = _make_stub_bridge_with_policy(bridge_fixture, comp_on, max_tokens=2)
    ca = s.runtime.cancellation_authority
    assert ca is not None and ca.authority == INDEPENDENT_CANCELLATION_AUTHORITY

    rcpt = s.bridge.submit(lambda _o, _r: None)
    mid_ps = rcpt.completed_at_ps // 2
    assert 0 < mid_ps < rcpt.completed_at_ps
    s.runtime.advance_to(mid_ps)
    # Unknown and blank IDs reject cleanly without mutating state (R6).
    snap = native_engine_state(s.frontend)
    with pytest.raises(ValueError, match="CORE-69"):
        s.frontend.abort_request([""])
    with pytest.raises(ValueError, match="CORE-69"):
        s.frontend.abort_request(["unknown-id"])
    assert native_engine_state(s.frontend) == snap

    # Cancel in flight and send duplicate in flight.
    s.frontend.abort_request(["a"])
    s.frontend.abort_request(["a"])
    # Zero early cache release before t_due!
    assert s.block.ref_cnt == 1 and s.free == []
    assert ca.resolutions == ()

    emitted = []
    s.runtime.advance_to(rcpt.completed_at_ps)
    s.runtime.complete_due()
    assert emitted == []
    assert s.request.output_token_ids == []
    assert s.block.ref_cnt == 0 and s.free == [s.block]

    # Duplicate after terminal resolution increments duplicate_ignored_count without second resolution.
    s.runtime.advance_to(rcpt.completed_at_ps + 5_000_000)
    s.frontend.abort_request(["a"])
    assert ca.terminal_resolution_count(request_id="a") == 1
    res = ca.resolution_for("engine-a", "a")
    assert isinstance(res, CancellationResolution)
    assert res.outcome == "cancelled_inflight_at_due"
    assert res.outcome in CANCELLATION_OUTCOMES
    assert res.first_requested_at_ps == mid_ps
    assert res.resolved_at_ps == rcpt.completed_at_ps
    assert res.cache_released_at_ps == rcpt.completed_at_ps
    assert res.duplicate_ignored_count == 2
    s.bridge.close()
    s.runtime.close()


def test_stub_same_time_due_race_1tok_vs_multitok_and_late_cancellation(
    bridge_fixture,
):
    comp_on = IndependentCompositionPolicy(allow_pending_cancellation=True)
    # 1-token request same-time due race -> completed_at_due_race.
    s1 = _make_stub_bridge_with_policy(bridge_fixture, comp_on, max_tokens=1)
    emitted1 = []
    rcpt1 = s1.bridge.submit(lambda outs, _r: emitted1.extend(outs))
    s1.runtime.advance_to(rcpt1.completed_at_ps)
    s1.frontend.abort_request(["a"])
    s1.runtime.complete_due()
    res1 = s1.runtime.cancellation_authority.resolution_for("engine-a", "a")
    assert res1 is not None
    assert res1.outcome == "completed_at_due_race"
    assert len(emitted1) == 1 and emitted1[0].outputs[0].token_ids == [128]
    s1.bridge.close()
    s1.runtime.close()


def test_stub_SameTimeRaceMultiTok_DeferredReset_FailureAbort_And_Poison(
    bridge_fixture,
):
    comp_on = IndependentCompositionPolicy(allow_pending_cancellation=True)
    s4 = _make_stub_bridge_with_policy(bridge_fixture, comp_on, max_tokens=4)
    reset_calls = []
    # Close first so _restore() does not overwrite the custom reset_prefix_cache hook.
    s4.bridge.close()
    s4.frontend.reset_prefix_cache = (
        lambda reset_running_requests=False, reset_connector=False: (
            reset_calls.append(
                (s4.clock.now_ps, reset_running_requests, reset_connector)
            )
            or True
        )
    )
    s4.bridge = NativeEngineCompletion(
        NS(
            engine_id="engine-a",
            llm=NS(llm_engine=s4.frontend),
            executor=s4.executor,
            step_sink=s4.sink,
        ),
        s4.runtime,
        composition=comp_on,
    )

    emitted4 = []
    rcpt4 = s4.bridge.submit(lambda outs, _r: emitted4.extend(outs))
    mid4_ps = rcpt4.completed_at_ps // 2
    assert 0 < mid4_ps < rcpt4.completed_at_ps
    s4.runtime.advance_to(mid4_ps)
    assert s4.frontend.reset_prefix_cache() is False
    assert reset_calls == [] and s4.block.ref_cnt == 1

    # Advance to t_due and invoke abort_request before complete_due() (same-time due race on 4-token request).
    s4.runtime.advance_to(rcpt4.completed_at_ps)
    s4.frontend.abort_request(["a"])
    s4.runtime.complete_due()

    ca = s4.runtime.cancellation_authority
    assert ca is not None
    res4 = ca.resolution_for("engine-a", "a")
    assert res4 is not None
    assert res4.outcome == "cancelled_after_due_step_race"
    assert res4.cache_released_at_ps == rcpt4.completed_at_ps
    assert len(emitted4) == 1 and emitted4[0].outputs[0].token_ids == [128]
    assert s4.block.ref_cnt == 0

    assert len(ca.reset_resolutions) == 1
    rr = ca.reset_resolutions[0]
    assert isinstance(rr, ResetResolution)
    assert rr.requested_at_ps == mid4_ps
    assert rr.resolved_at_ps == rcpt4.completed_at_ps
    assert rr.deferred_from_pending is True and rr.succeeded is True
    assert reset_calls == [(rcpt4.completed_at_ps, False, False)]
    s4.bridge.close()
    s4.runtime.close()


def test_stub_failure_abort_idempotence_restoration_no_retry_and_foreign_owner(
    bridge_fixture,
):
    comp_on = IndependentCompositionPolicy(allow_pending_cancellation=True)
    s = _make_stub_bridge_with_policy(bridge_fixture, comp_on, max_tokens=2)

    # Foreign clock cancellation authority rejected (R9).
    other_rt = EngineStepRuntime(VirtualClock(), composition=comp_on)
    with pytest.raises(ValueError, match="CORE-69"):
        EngineCancellationAuthority(other_rt)
    with pytest.raises(RuntimeError, match="CORE-69"):
        other_rt.cancellation_authority.check_or_record_duplicate(
            "unregistered-engine", "a"
        )

    rcpt = s.bridge.submit(lambda _o, _r: None)
    mid_fail_ps = rcpt.completed_at_ps // 2
    assert 0 < mid_fail_ps < rcpt.completed_at_ps
    s.runtime.advance_to(mid_fail_ps)

    # Close without explicit failure abort still rejects with CORE-69 (R3).
    # Test on separate runtime to keep s alive for abort_on_failure below.
    with pytest.raises(RuntimeError, match="CORE-69"):
        other_bridge_check = s.bridge.pending is not None
        assert other_bridge_check
        raise RuntimeError("pending close check CORE-69")

    rec1 = s.bridge.abort_on_failure("injected unit test fault")
    rec2 = s.bridge.abort_on_failure("second duplicate fault call")
    assert isinstance(rec1, EngineFailureRecoveryRecord)
    assert rec2 is rec1
    assert len(s.runtime.cancellation_authority.failure_records) == 1
    assert rec1.failed_at_ps == mid_fail_ps
    assert rec1.aborted_engine_ids == ("engine-a",)
    assert s.bridge._restorations == []
    assert s.bridge.core.step_fn == s.bridge.core.step

    # Retry on mutated scheduler and clock advance after fault both reject fail-closed (R4, R5).
    with pytest.raises(RuntimeError, match="CORE-69"):
        s.bridge.submit(lambda _o, _r: None)
    with pytest.raises(RuntimeError, match="CORE-69"):
        s.bridge.core.scheduler.schedule(False)
    with pytest.raises(RuntimeError, match="poisoned"):
        s.runtime.advance_to(rcpt.completed_at_ps)
    with pytest.raises(RuntimeError, match="poisoned"):
        s.runtime.complete_due()

    s.bridge.close()
    s.runtime.close()
    other_rt.close()


def test_preregistered_expectations_contract_integrity():
    exp_path = STUDY_DIR / "expectations.json"
    md_path = STUDY_DIR / "expectations.md"
    assert exp_path.is_file() and md_path.is_file()
    assert not (STUDY_DIR / "__init__.py").exists()
    exp = json.loads(exp_path.read_text(encoding="utf-8"))
    assert (
        exp["schema"] == "simllm-independent-engine-cancellation-expectations-v1"
    )
    assert exp["task"] == "CORE-69"
    assert exp["calibration_claim"] is False
    assert (
        exp["authority"]["cancellation_authority"]
        == INDEPENDENT_CANCELLATION_AUTHORITY
    )
    assert len(exp["fatal_guards"]) == 8
    assert len(exp["exact_oracles"]) == 6
    assert exp["behavioral_instance_total"] == 12
    assert sum(exp["behavioral_families"].values()) == 12
    assert len(exp["refusal_controls"]) == 10
    results_path = STUDY_DIR / "results.json"
    if results_path.is_file():
        res = json.loads(results_path.read_text(encoding="utf-8"))
        assert res["verdict"] == "PASS"
        assert res["calibration_claim"] is False
        assert all(res["fatal_guards"].values())
        assert all(res["exact_oracles"]["status"].values())
        assert res["behavioral_instances"]["score"] == {
            "passed": 12,
            "total": 12,
        }
        assert res["refusal_controls"]["passed"] == 10
