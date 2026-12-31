"""Unit tests for post-arrival server admission control and three-stage queue breakdown (CORE-32)."""

from __future__ import annotations

import pytest

from simllm.core import (
    AdmissionDecision,
    AdmissionRejectionReason,
    BookkeepingScope,
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CompletionReducer,
    ComputeWork,
    CreatedObjectKind,
    CreatedObjectRecord,
    CreatedObjectRef,
    ExecutionGraph,
    ExecutionOperation,
    ObjectOwner,
    OperationCorrelation,
    ProcessingStage,
    RequestBookkeeper,
    RequestPhase,
    RequestRateLimit,
    ScheduledRequest,
    ServerAdmissionPolicy,
    StagePhase,
    StageRecord,
    StepRecord,
    TokenRateLimit,
    VirtualClock,
    bookkeeping_ledger_v3_from_json,
    bookkeeping_ledger_v3_to_json,
    project_request_queue_breakdowns,
)
from simllm.workload import AdmissionMode, RequestAdmissionGate


def _req(
    request_id: str,
    arrived_at_ps: int,
    *,
    prompt_tokens: int | None = None,
) -> CreatedObjectRecord:
    meta = () if prompt_tokens is None else (("prompt_tokens", prompt_tokens),)
    return CreatedObjectRecord(
        ref=CreatedObjectRef(
            CreatedObjectKind.FRAMEWORK_REQUEST,
            f"request:{request_id}",
        ),
        owner=ObjectOwner.FRAMEWORK,
        created_at_ps=arrived_at_ps,
        scope=BookkeepingScope(
            correlation=OperationCorrelation(request_ids=(request_id,))
        ),
        native_id=request_id,
        metadata=meta,
    )


def _run_step(
    reducer: CompletionReducer,
    bookkeeper: RequestBookkeeper,
    step_index: int,
    release_ps: int,
    request_id: str,
    service_ps: int,
) -> None:
    op = ExecutionOperation(
        operation_id=f"c-{step_index}",
        rank=0,
        logical_queue="c0",
        work=ComputeWork("tok", nominal_duration_ps=service_ps),
        correlation=OperationCorrelation(request_ids=(request_id,)),
    )
    rec = StepRecord(
        step_index=step_index,
        virtual_time_ps=release_ps,
        scheduled=[
            ScheduledRequest(
                request_id, RequestPhase.PREFILL, 1, context_length=1
            )
        ],
        num_sampled=1,
        sampled_request_ids=[request_id],
    )
    graph = ExecutionGraph(
        f"exec-{step_index}",
        step_index,
        release_ps,
        (op,),
        (op.operation_id,),
    )
    rt = CoarseDeviceRuntime(CoarseDeviceProfile())
    res = rt.execute(graph, bookkeeping=bookkeeper)
    assert rt.last_report is not None
    reducer.reduce(rec, graph, res, rt.last_report)


def test_disabled_policy_matches_none_byte_for_byte() -> None:
    for mode in (AdmissionMode.ALL_AT_ONCE, AdmissionMode.ARRIVAL_GATED):
        bk_none = RequestBookkeeper()
        bk_dis = RequestBookkeeper()
        for bk in (bk_none, bk_dis):
            bk.extend((_req("r1", 500), _req("r0", 0)))
        clk_none = VirtualClock()
        clk_dis = VirtualClock()
        g_none = RequestAdmissionGate(clk_none, bk_none, mode=mode)
        g_dis = RequestAdmissionGate(
            clk_dis,
            bk_dis,
            mode=mode,
            policy=ServerAdmissionPolicy.disabled(),
        )
        sub_none: list[str] = []
        sub_dis: list[str] = []
        while g_none.has_pending:
            g_none.admit_ready(lambda a, dst=sub_none: dst.append(a.request_id))
            if g_none.has_pending:
                g_none.advance_to_next_arrival()
        while g_dis.has_pending:
            g_dis.admit_ready(lambda a, dst=sub_dis: dst.append(a.request_id))
            if g_dis.has_pending:
                g_dis.advance_to_next_arrival()
        assert sub_none == sub_dis
        assert clk_none.now_ps == clk_dis.now_ps
        assert bookkeeping_ledger_v3_to_json(
            bk_none.snapshot()
        ) == bookkeeping_ledger_v3_to_json(bk_dis.snapshot())


def test_three_stage_queue_decomposition_and_rate_pacing() -> None:
    bk = RequestBookkeeper()
    bk.extend((_req("q0", 0), _req("q1", 0), _req("q2", 200_000)))
    clock = VirtualClock()
    reducer = CompletionReducer(clock, bookkeeping=bk.snapshot())
    policy = ServerAdmissionPolicy(
        request_rate_limit=RequestRateLimit(
            rate_requests_per_second=1_000_000, burst_requests=1
        ),
        max_in_flight_requests=2,
    )
    gate = RequestAdmissionGate(
        clock, bk, mode=AdmissionMode.ARRIVAL_GATED, policy=policy
    )
    waiting: list[str] = []
    step_idx = 0
    while gate.has_pending or waiting:
        gate.admit_ready(lambda a: waiting.append(a.request_id))
        if waiting:
            nxt_req = waiting.pop(0)
            _run_step(reducer, bk, step_idx, clock.now_ps, nxt_req, 500_000)
            gate.complete_requests([nxt_req])
            step_idx += 1
        elif gate.has_pending:
            gate.advance_to_next_event()

    rows = {
        row.request_id: row
        for row in reducer.first_token_queue_breakdowns(bk.snapshot())
    }
    # q0: arrived=0, policy=0, sched=0
    assert rows["q0"].arrival_gate_hold_ps == 0
    assert rows["q0"].policy_queue_ps == 0
    assert rows["q0"].scheduler_queue_ps == 0
    # q1: arrived=0, enters policy at 0, rate-released at 1,000,000 -> scheduled at 1,000,000
    assert rows["q1"].arrival_gate_hold_ps == 0
    assert rows["q1"].policy_queue_ps == 1_000_000
    assert rows["q1"].scheduler_queue_ps == 0
    # q2: arrived=200,000 during q0's 0..500,000 step -> polled at 500,000 (hold=300,000),
    # rate-released at 2,000,000 (policy=1,500,000), scheduled at 2,000,000 (sched=0)
    assert rows["q2"].arrival_gate_hold_ps == 300_000
    assert rows["q2"].policy_queue_ps == 1_500_000
    assert rows["q2"].scheduler_queue_ps == 0
    assert rows["q2"].total_queue_ps == 1_800_000


def test_rejections_bookkeeping_roundtrip_and_transactional_rollback() -> None:
    with pytest.raises(ValueError, match="ARRIVAL_GATED"):
        RequestAdmissionGate(
            VirtualClock(),
            RequestBookkeeper(),
            mode=AdmissionMode.ALL_AT_ONCE,
            policy=ServerAdmissionPolicy(max_in_flight_requests=1),
        )

    bk = RequestBookkeeper()
    bk.extend(
        (
            _req("ok", 0, prompt_tokens=40),
            _req("too_long", 0, prompt_tokens=90),
            _req("wait_to", 0, prompt_tokens=60),
        )
    )
    clock = VirtualClock()
    policy = ServerAdmissionPolicy(
        token_rate_limit=TokenRateLimit(
            rate_tokens_per_second=10_000_000, burst_tokens=80
        ),
        max_prompt_tokens=80,
        max_policy_wait_ps=1_000_000,
    )
    gate = RequestAdmissionGate(
        clock, bk, mode=AdmissionMode.ARRIVAL_GATED, policy=policy
    )

    # Failed callback leaves gate, buckets, and bookkeeper untouched.
    snap_before = bk.snapshot()
    with pytest.raises(RuntimeError, match="boom"):
        gate.admit_ready(lambda _a: (_ for _ in ()).throw(RuntimeError("boom")))
    assert bk.snapshot() == snap_before
    assert gate.in_flight_count == 0
    assert gate.admitted_request_ids == ()

    admitted: list[str] = []
    gate.admit_ready(lambda a: admitted.append(a.request_id))
    assert admitted == ["ok"]
    assert gate.rejected_request_ids == ("too_long",)
    assert gate.advance_to_next_event() == 1_000_000
    gate.admit_ready(lambda a: admitted.append(a.request_id))
    assert gate.rejected_request_ids == ("too_long", "wait_to")
    outcomes = {o.request_id: o for o in gate.outcomes}
    assert outcomes["too_long"].decision is AdmissionDecision.REJECTED
    assert (
        outcomes["too_long"].rejection_reason
        is AdmissionRejectionReason.PROMPT_LIMIT_EXCEEDED
    )
    assert (
        outcomes["wait_to"].rejection_reason
        is AdmissionRejectionReason.POLICY_WAIT_TIMEOUT
    )

    roundtrip = bookkeeping_ledger_v3_from_json(
        bookkeeping_ledger_v3_to_json(bk.snapshot())
    )
    bds = {b.request_id: b for b in project_request_queue_breakdowns(roundtrip)}
    assert bds["wait_to"].policy_queue_ps == 1_000_000
    assert bds["wait_to"].decision is AdmissionDecision.REJECTED

    # Tampering ledger to add SCHEDULER ENTERED on a rejected request fails closed.
    bad_bk = RequestBookkeeper()
    bad_bk.extend(entry.fact for entry in roundtrip.entries)
    bad_bk.append(
        StageRecord(
            stage=ProcessingStage.SCHEDULER,
            phase=StagePhase.ENTERED,
            timestamp_ps=1_000_000,
            scope=BookkeepingScope(
                correlation=OperationCorrelation(request_ids=("wait_to",))
            ),
            object_refs=(
                CreatedObjectRef(
                    CreatedObjectKind.FRAMEWORK_REQUEST, "request:wait_to"
                ),
            ),
        )
    )
    with pytest.raises(ValueError, match="rejected request"):
        project_request_queue_breakdowns(bad_bk.snapshot())
