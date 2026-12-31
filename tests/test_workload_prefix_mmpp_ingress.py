"""Unit tests for SharedPrefixPrompts (WORK-1), MmppArrivals (WORK-2), and ServerIngressCoordinator (WORK-4)."""

from __future__ import annotations

import pytest

from simllm.core import (
    BookkeepingScope,
    CreatedObjectKind,
    CreatedObjectRecord,
    CreatedObjectRef,
    ObjectOwner,
    OperationCorrelation,
    RequestBookkeeper,
    VirtualClock,
    WorkloadLevel,
    bookkeeping_ledger_v3_to_json,
    resolve_precision_config,
)
from simllm.workload import (
    AdmissionMode,
    FixedLengths,
    HashedTokenPrompts,
    MmppArrivals,
    PoissonArrivals,
    RequestAdmissionGate,
    ServerIngressCoordinator,
    ServerIngressMode,
    SharedPrefixPrompts,
    WorkloadSpec,
    realize_generation_requests,
)


def _req(req_id: str, arrived_at_ps: int) -> CreatedObjectRecord:
    return CreatedObjectRecord(
        ref=CreatedObjectRef(
            CreatedObjectKind.FRAMEWORK_REQUEST, f"request:{req_id}"
        ),
        owner=ObjectOwner.FRAMEWORK,
        created_at_ps=arrived_at_ps,
        scope=BookkeepingScope(
            correlation=OperationCorrelation(request_ids=(req_id,))
        ),
        native_id=req_id,
    )


def _lcp(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    count = 0
    for ta, tb in zip(a, b, strict=False):
        if ta != tb:
            break
        count += 1
    return count


def test_shared_prefix_prompts_identity_and_session_structure() -> None:
    ids = tuple(f"req-{i}" for i in range(8))
    arr = PoissonArrivals(10.0, seed=1)
    p_len = FixedLengths(32)
    o_len = FixedLengths(4)
    base_reqs = realize_generation_requests(
        ids,
        arrivals=arr,
        prompt_lengths=p_len,
        output_lengths=o_len,
        prompt_builder=HashedTokenPrompts(vocab_size=1024, seed=9, first_token_id=4),
    )
    zero_reqs = realize_generation_requests(
        ids,
        arrivals=PoissonArrivals(10.0, seed=1),
        prompt_lengths=p_len,
        output_lengths=o_len,
        prompt_builder=SharedPrefixPrompts(
            vocab_size=1024, seed=9, first_token_id=4
        ),
    )
    assert base_reqs == zero_reqs

    builder = SharedPrefixPrompts(
        vocab_size=2048,
        seed=3,
        first_token_id=16,
        num_system_prompts=2,
        system_prefix_tokens=32,
        turns_per_session=3,
        turn_history_tokens=16,
        session_overrides={
            "s0_t0": (0, 0),
            "s0_t1": (0, 1),
            "s0_t2": (0, 2),
            "s1_t0": (1, 0),
            "s2_t0": (2, 0),
        },
    )
    p_s0_t0 = builder("s0_t0", 48, 0)
    p_s0_t1 = builder("s0_t1", 64, 1)
    p_s0_t2 = builder("s0_t2", 80, 2)
    p_s1_t0 = builder("s1_t0", 48, 3)
    p_s2_t0 = builder("s2_t0", 48, 4)

    assert _lcp(p_s0_t0, p_s0_t1) == 48
    assert _lcp(p_s0_t1, p_s0_t2) == 64
    assert _lcp(p_s0_t0, p_s2_t0) == 32
    assert _lcp(p_s0_t0, p_s1_t0) == 0

    with pytest.raises(ValueError, match="shorter than required shared prefix"):
        builder("s0_t2", 60, 2)


def test_mmpp_arrivals_closed_forms_and_precision_routing() -> None:
    mmpp = MmppArrivals(20.0, 180.0, 2.0, 6.0, seed=42)
    assert mmpp.stationary_mean_rate_rps == 60.0
    assert mmpp.asymptotic_idc == 21.0
    hom = MmppArrivals(60.0, 60.0, 2.0, 6.0, seed=42)
    assert hom.stationary_mean_rate_rps == 60.0
    assert hom.asymptotic_idc == 1.0

    spec = WorkloadSpec(
        arrivals=mmpp,
        prompt_lengths=FixedLengths(16),
        output_lengths=FixedLengths(4),
        prompt_builder=SharedPrefixPrompts(1024, system_prefix_tokens=8),
    )
    assert spec.workload_level is WorkloadLevel.POISSON_ARRIVALS
    realized = spec.realize(("a", "b", "c"))
    assert len(realized) == 3
    assert realized[0].arrived_at_ps <= realized[1].arrived_at_ps <= realized[2].arrived_at_ps

    with pytest.raises(ValueError, match="workload"):
        WorkloadSpec(
            arrivals=mmpp,
            prompt_lengths=FixedLengths(16),
            output_lengths=FixedLengths(4),
            precision=resolve_precision_config(workload=WorkloadLevel.FIXED_TRACE),
        )


def test_server_ingress_coordinator_identity_and_simulated_modes() -> None:
    with pytest.raises(ValueError, match="wall-clock sleeps are forbidden"):
        ServerIngressCoordinator(
            VirtualClock(),
            RequestBookkeeper(),
            use_wall_clock_sleep=True,
        )

    # UNGATED_SERVER identity
    bk_gate = RequestBookkeeper()
    bk_coord = RequestBookkeeper()
    for bk in (bk_gate, bk_coord):
        bk.extend((_req("r1", 500), _req("r0", 0)))
    g_Ids: list[str] = []
    c_Ids: list[str] = []
    RequestAdmissionGate(
        VirtualClock(9), bk_gate, mode=AdmissionMode.ALL_AT_ONCE
    ).admit_ready(lambda a: g_Ids.append(a.request_id))
    ServerIngressCoordinator(
        VirtualClock(9), bk_coord, mode=ServerIngressMode.UNGATED_SERVER
    ).admit_ready(lambda a: c_Ids.append(a.request_id))
    assert g_Ids == c_Ids == ["r1", "r0"]
    assert bookkeeping_ledger_v3_to_json(
        bk_gate.snapshot()
    ) == bookkeeping_ledger_v3_to_json(bk_coord.snapshot())

    # SIMULATED_SERVER coordinator vs scheduler separation
    bk_sim = RequestBookkeeper()
    bk_sim.extend((_req("r0", 0), _req("r1", 0), _req("r2", 0)))
    clk = VirtualClock()
    coord = ServerIngressCoordinator(
        clk,
        bk_sim,
        mode=ServerIngressMode.SIMULATED_SERVER,
        per_request_ingress_service_ps=200_000,
        dispatch_quantum_ps=500_000,
    )
    assert coord.ready() == ()
    assert coord.advance_to_next_event() == 500_000
    sub: list[str] = []
    coord.admit_ready(lambda a: sub.append(a.request_id))
    assert sub == ["r0", "r1"]
    assert coord.advance_to_next_event() == 1_000_000
    coord.admit_ready(lambda a: sub.append(a.request_id))
    assert sub == ["r0", "r1", "r2"]

    bds = {
        b.request_id: b
        for b in coord.project_queue_breakdowns(
            {"r0": 500_000, "r1": 1_500_000, "r2": 2_500_000}
        )
    }
    assert bds["r0"].coordinator_queue_ps == 500_000
    assert bds["r0"].framework_scheduler_queue_ps == 0
    assert bds["r1"].coordinator_queue_ps == 500_000
    assert bds["r1"].framework_scheduler_queue_ps == 1_000_000
    assert bds["r2"].coordinator_queue_ps == 1_000_000
    assert bds["r2"].framework_scheduler_queue_ps == 1_500_000
