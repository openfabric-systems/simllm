"""Unit tests for CORE-29 early/background GOAL completion boundaries and CORE-30 async destination-local control."""

from __future__ import annotations

from dataclasses import replace

import pytest

from simllm.core import (
     BookkeepingLedger,
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CollectiveWork,
    CompletionReducer,
    ComputeWork,
    ControlMode,
    ControlWork,
    ExecutionGraph,
    ExecutionOperation,
    OperationCorrelation,
    RequestBookkeeper,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    VirtualClock,
    check_bookkeeping_projection,
    check_completion_event_projection,
)
from simllm.traffic import (
    project_execution_graph_goal,
    verify_execution_goal_projection,
)


def _four_stage_early_graph(
    *,
    completion_ids: tuple[str, ...] = ("fg_ring",),
    released_at_ps: int = 0,
    step_index: int = 0,
) -> ExecutionGraph:
    corr = OperationCorrelation(request_ids=("req-0",), batch_id="b0", layer=0)
    fg0 = ExecutionOperation(
        "fg_compute_r0",
        0,
        "cuda:0:compute",
        ComputeWork("fg_c0", nominal_duration_ps=12_000_000),
        correlation=corr,
    )
    fg4 = ExecutionOperation(
        "fg_compute_r4",
        4,
        "cuda:4:compute",
        ComputeWork("fg_c4", nominal_duration_ps=12_000_000),
        correlation=corr,
    )
    fg_ring = ExecutionOperation(
        "fg_ring",
        0,
        "cuda:0:nccl",
        CollectiveWork("all-reduce", (0, 4), 8_192, "ring"),
        depends_on=("fg_compute_r0", "fg_compute_r4"),
        correlation=corr,
    )
    bg_flush = ExecutionOperation(
        "bg_kv_flush",
        0,
        "cuda:0:nccl:bg",
        CollectiveWork("all-reduce", (0, 4), 16_384, "ring"),
        depends_on=("fg_ring",),
        correlation=corr,
    )
    bg_audit = ExecutionOperation(
        "bg_audit_r0",
        0,
        "cuda:0:compute:bg",
        ComputeWork("bg_audit", nominal_duration_ps=5_000_000),
        depends_on=("bg_kv_flush",),
        correlation=corr,
    )
    return ExecutionGraph(
        execution_id=f"early-step-{step_index}",
        step_index=step_index,
        released_at_ps=released_at_ps,
        operations=(fg0, fg4, fg_ring, bg_flush, bg_audit),
        completion_operation_ids=completion_ids,
    )


def test_core29_separates_foreground_and_background_artifacts_and_preserves_full_terminal() -> None:
    early_graph = _four_stage_early_graph(completion_ids=("fg_ring",))
    early_proj = project_execution_graph_goal(early_graph, num_goal_ranks=8)

    assert len(early_proj.artifacts) == 4
    assert early_proj.completion_artifact_count == 2
    assert early_proj.resolved_completion_artifact_count == 2
    assert early_proj.has_early_completion is True
    assert early_proj.foreground_operation_ids == (
        "fg_compute_r0",
        "fg_compute_r4",
        "fg_ring",
    )
    assert early_proj.background_operation_ids == ("bg_kv_flush", "bg_audit_r0")
    verify_execution_goal_projection(early_graph, early_proj)

    full_graph = _four_stage_early_graph(completion_ids=("bg_audit_r0",))
    omitted_graph = _four_stage_early_graph(completion_ids=())
    full_proj = project_execution_graph_goal(full_graph, num_goal_ranks=8)
    omitted_proj = project_execution_graph_goal(omitted_graph, num_goal_ranks=8)

    assert full_proj.completion_artifact_count is None
    assert omitted_proj.completion_artifact_count is None
    assert full_proj.has_early_completion is False
    assert [a.trace.render() for a in full_proj.artifacts] == [
        a.trace.render() for a in omitted_proj.artifacts
    ]
    assert [a.trace.render() for a in early_proj.artifacts] == [
        a.trace.render() for a in full_proj.artifacts
    ]


def test_core29_rejects_tampered_completion_count_and_mid_stage_background_leak() -> None:
    early_graph = _four_stage_early_graph(completion_ids=("fg_ring",))
    early_proj = project_execution_graph_goal(early_graph, num_goal_ranks=8)

    for bad_count in (1, 3, 4, None, 0, 5):
        with pytest.raises(ValueError, match="completion_artifact_count"):
            verify_execution_goal_projection(
                early_graph,
                replace(early_proj, completion_artifact_count=bad_count),
            )

    # Independent background op in stage 1 (not dominated by fg_ring) must reject.
    leaked = ExecutionGraph(
        "mid-stage-leak",
        0,
        0,
        (
            ExecutionOperation(
                "f0", 0, "c0", ComputeWork("f0", nominal_duration_ps=1_000)
            ),
            ExecutionOperation(
                "bg_early",
                1,
                "c1",
                ComputeWork("bg", nominal_duration_ps=50_000),
                depends_on=("f0",),
            ),
            ExecutionOperation(
                "f1",
                0,
                "c0",
                ComputeWork("f1", nominal_duration_ps=2_000),
                depends_on=("f0",),
            ),
        ),
        ("f1",),
    )
    with pytest.raises(ValueError, match="early completion subset"):
        project_execution_graph_goal(leaked)


def test_core30_async_control_destination_local_readiness_and_reducer_conservation() -> None:
    profile = CoarseDeviceProfile(
        launch_service_ps=1_000,
        control_service_ps=500,
        completion_delivery_ps=200,
    )
    corr = OperationCorrelation(request_ids=("r0",), batch_id="b0", layer=0)
    ops = (
        ExecutionOperation(
            "src_prep",
            0,
            "cuda:0:compute",
            ComputeWork("src_prep", nominal_duration_ps=4_000),
            correlation=corr,
        ),
        ExecutionOperation(
            "dst_local_1",
            1,
            "cuda:1:compute",
            ComputeWork("dst_local_1", nominal_duration_ps=20_000),
            correlation=corr,
        ),
        ExecutionOperation(
            "dst_remote_8",
            8,
            "cuda:8:compute",
            ComputeWork("dst_remote_8", nominal_duration_ps=50_000),
            correlation=corr,
        ),
        ExecutionOperation(
            "async_ctrl",
            0,
            "cuda:0:ctrl",
            ControlWork("notify", (1, 8), 4_096, ControlMode.ASYNCHRONOUS),
            participant_local_depends_on=(
                "src_prep",
                "dst_local_1",
                "dst_remote_8",
            ),
            correlation=corr,
        ),
        ExecutionOperation(
            "src_after",
            0,
            "cuda:0:compute",
            ComputeWork("src_after", nominal_duration_ps=10_000),
            depends_on=("async_ctrl",),
            correlation=corr,
        ),
        ExecutionOperation(
            "dst8_after",
            8,
            "cuda:8:compute",
            ComputeWork("dst8_after", nominal_duration_ps=10_000),
            participant_local_depends_on=("async_ctrl",),
            correlation=corr,
        ),
    )

    # 1. Source logical completion chain ("src_after") does not wait for destinations 1 or 8.
    graph_src = ExecutionGraph("g-src", 0, 0, ops, ("src_after",))
    bk_src = RequestBookkeeper()
    rt_src = CoarseDeviceRuntime(profile)
    res_src = rt_src.execute(graph_src, bookkeeping=bk_src)
    assert rt_src.last_report is not None
    check_completion_event_projection(graph_src, res_src, rt_src.last_report)
    check_bookkeeping_projection(
        bk_src.snapshot(), graph_src, res_src, rt_src.last_report
    )
    assert res_src.completed_at_ps == 15_900
    assert res_src.quiesced_at_ps == 143_520

    clk_src = VirtualClock()
    red_src = CompletionReducer(clk_src)
    rec0 = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[ScheduledRequest("r0", RequestPhase.PREFILL, 4)],
        num_sampled=1,
    )
    step_src = red_src.reduce(rec0, graph_src, res_src, rt_src.last_report)
    assert step_src.request_metrics[0].ttft_ps == 15_900
    assert step_src.request_metrics[0].attribution.total_ps == 15_900

    # 2. Destination-8 participant-local chain ("dst8_after") conserves segment attribution.
    graph_dst = ExecutionGraph("g-dst", 0, 0, ops, ("dst8_after",))
    bk_dst = RequestBookkeeper()
    rt_dst = CoarseDeviceRuntime(profile)
    res_dst = rt_dst.execute(graph_dst, bookkeeping=bk_dst)
    assert rt_dst.last_report is not None
    check_completion_event_projection(graph_dst, res_dst, rt_dst.last_report)
    check_bookkeeping_projection(
        bk_dst.snapshot(), graph_dst, res_dst, rt_dst.last_report
    )
    clk_dst = VirtualClock()
    red_dst = CompletionReducer(clk_dst)
    step_dst = red_dst.reduce(rec0, graph_dst, res_dst, rt_dst.last_report)
    m_dst = step_dst.request_metrics[0]
    assert m_dst.ttft_ps == 143_520
    assert m_dst.attribution.control_ps == 1_000
    assert m_dst.attribution.kernel_ps == 60_400
    assert m_dst.attribution.nic_ps == 82_120
    assert m_dst.attribution.queue_ps == 0
    assert rt_dst.last_report.realized_critical_path_segments == (
        ("dst_remote_8", 8),
        ("async_ctrl", 8),
        ("dst8_after", 8),
    )
    _ = BookkeepingLedger
