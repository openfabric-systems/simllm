from __future__ import annotations

import random

import pytest

from simllm.compute import (
    RNIC_CQ_CONSUMER_IMPLEMENTATION,
    CtaTrace,
    GpuArchitectureProfile,
    GpuCalibrationProfile,
    GpuModelProvenance,
    GpuTask,
    GpuTaskKind,
    KernelLaunch,
    MemoryHierarchyProfile,
    MemorySpace,
    NvlinkProfile,
    PipelineKind,
    PipelineProfile,
    RnicCqConsumerCoupling,
    RnicCqConsumerRequest,
    RnicCqConsumerTaskLink,
    RnicProducerShape,
    SassInstruction,
    SassWarpTrace,
    SmSchedulerModel,
    WarpSchedulerPolicy,
    rnic_cq_consumer_task,
)


def _synthetic_architecture() -> GpuArchitectureProfile:
    profile_id = "rnic-cq-consumer-synthetic-v1"
    return GpuArchitectureProfile(
        profile_id=profile_id,
        gpu_name="rnic-cq-consumer-synthetic",
        sm_count=1,
        warp_size=32,
        scheduler_count_per_sm=1,
        dispatch_width_per_scheduler=1,
        max_blocks_per_sm=16,
        max_warps_per_sm=64,
        max_threads_per_sm=2048,
        max_threads_per_block=1024,
        registers_per_sm=65_536,
        max_registers_per_thread=255,
        register_allocation_granularity_per_warp=1,
        shared_memory_per_sm=64 * 1024,
        max_static_shared_memory_per_block=64 * 1024,
        max_shared_memory_per_block=64 * 1024,
        shared_memory_allocation_granularity=1,
        calibration=GpuCalibrationProfile(
            calibration_id=f"{profile_id}-calibration",
            target_architecture_profile_id=profile_id,
            provenance=GpuModelProvenance(
                source="synthetic BACK-37 unit fixture, no silicon claim",
                version="1",
                gpu="rnic-cq-consumer-synthetic",
                created="2026-12-30",
            ),
            core_clock_hz=1_000_000_000,
            target_memory_clock_hz=None,
            pipelines=(
                PipelineProfile(
                    kind=PipelineKind.ALU,
                    opcodes=("ALU",),
                    latency_cycles=1,
                    issue_width_per_sm=1,
                ),
                PipelineProfile(
                    kind=PipelineKind.LOAD_STORE,
                    opcodes=("LDG", "STG"),
                    latency_cycles=1,
                    issue_width_per_sm=1,
                ),
                PipelineProfile(
                    kind=PipelineKind.CONTROL,
                    opcodes=("CONTROL",),
                    latency_cycles=1,
                    issue_width_per_sm=1,
                ),
            ),
            memory=MemoryHierarchyProfile(
                hbm_latency_cycles=2,
                hbm_bandwidth_bytes_per_cycle=64,
                l2_latency_cycles=1,
                l1_latency_cycles=1,
                shared_latency_cycles=1,
            ),
            nvlink=NvlinkProfile(
                latency_cycles=2,
                bandwidth_bytes_per_cycle=64,
            ),
            copy_engines=(),
            warp_scheduler_policy=WarpSchedulerPolicy.LOOSE_ROUND_ROBIN,
            relative_uncertainty=0.0,
        ),
        aliases=(),
    )


def _background_task(shared_bytes: int) -> GpuTask:
    instructions = (
        SassInstruction(
            opcode="LDG",
            pipeline=PipelineKind.LOAD_STORE,
            memory_space=MemorySpace.HBM,
            requested_bytes=64,
            transacted_bytes=64,
            destination_registers=("r0",),
        ),
        SassInstruction(
            opcode="STG",
            pipeline=PipelineKind.LOAD_STORE,
            memory_space=MemorySpace.NVLINK,
            requested_bytes=64,
            transacted_bytes=64,
            source_registers=("r0",),
        ),
        SassInstruction(
            opcode="ALU",
            pipeline=PipelineKind.ALU,
            repeat=26,
            dependent=True,
        ),
    )
    launch = KernelLaunch(
        implementation_id=f"bg-{shared_bytes}",
        trace_id=f"bg-{shared_bytes}-trace",
        grid_blocks=1,
        threads_per_block=32,
        registers_per_thread=0,
        static_shared_memory_bytes=shared_bytes,
        dynamic_shared_memory_bytes=0,
        cta_traces=(
            CtaTrace(
                trace_class_id=f"bg-{shared_bytes}-cta",
                block_ids=(0,),
                warp_traces=(SassWarpTrace(warp_id=0, instructions=instructions),),
            ),
        ),
    )
    return GpuTask(
        task_id=f"bg-{shared_bytes}",
        kind=GpuTaskKind.NETWORK,
        launch=launch,
    )


@pytest.mark.parametrize(
    "shape",
    (RnicProducerShape.HOST_CPU_DRIVER, RnicProducerShape.CPU_PROXY),
)
def test_non_gpu_cq_consumers_build_no_task_and_draw_zero_random_numbers(
    shape: RnicProducerShape,
) -> None:
    req = RnicCqConsumerRequest(
        task_id=f"cq-{shape.value}",
        producer_shape=shape,
        cqe_count=2,
        cqe_visible_cycle=5,
        submitted_cycle=5,
        eligible_cycle=6,
        baseline_consumption_cycle=21,
        callback_alu_instructions=6,
    )
    rng_before = random.getstate()
    assert rnic_cq_consumer_task(req) is None
    schedule = RnicCqConsumerCoupling(enabled=True).schedule((req,))
    assert random.getstate() == rng_before
    assert schedule.estimate is None
    entry = schedule.entries[0]
    assert entry.consumer_tasks == ()
    assert entry.effective_consumption_cycle == 21


def test_gpu_cq_consumer_task_emits_cqe_loads_callback_alus_flag_store_and_control() -> None:
    req = RnicCqConsumerRequest(
        task_id="cq-gpu",
        producer_shape=RnicProducerShape.GPU_INITIATED,
        cqe_sequences=(10, 11),
        wqe_ids=(3, 4),
        cqe_visible_cycle=4,
        submitted_cycle=5,
        eligible_cycle=6,
        baseline_consumption_cycle=20,
        callback_alu_instructions=2,
    )
    task = rnic_cq_consumer_task(req)
    assert task is not None
    assert task.kind is GpuTaskKind.NETWORK
    assert task.submitted_cycle == 5
    assert task.eligible_cycle == 6
    assert task.launch.implementation_id.startswith(RNIC_CQ_CONSUMER_IMPLEMENTATION)
    instructions = task.launch.cta_traces[0].warp_traces[0].instructions
    assert [inst.opcode for inst in instructions] == [
        "LDG",
        "LDG",
        "ALU",
        "ALU",
        "STG",
        "CONTROL",
    ]
    hbm_bytes = sum(
        inst.transacted_bytes
        for inst in instructions
        if inst.memory_space is MemorySpace.HBM
    )
    assert hbm_bytes == 132


@pytest.mark.parametrize(
    ("cqe_count", "cb_alu", "expected_idle", "expected_half", "expected_sat"),
    (
        (1, 2, 9, 11, 41),
        (1, 6, 13, 19, 45),
        (2, 2, 12, 15, 44),
        (2, 6, 16, 23, 48),
    ),
)
def test_gpu_cq_consumer_coupling_matches_closed_form_across_occupancies(
    cqe_count: int,
    cb_alu: int,
    expected_idle: int,
    expected_half: int,
    expected_sat: int,
) -> None:
    scheduler = SmSchedulerModel(_synthetic_architecture())
    coupling = RnicCqConsumerCoupling(enabled=True, scheduler=scheduler)
    req = RnicCqConsumerRequest(
        task_id=f"cq-{cqe_count}-{cb_alu}",
        producer_shape=RnicProducerShape.GPU_INITIATED,
        cqe_count=cqe_count,
        callback_alu_instructions=cb_alu,
        baseline_consumption_cycle=16,
    )
    for concurrent, expected_completion in (
        ((), expected_idle),
        ((_background_task(32 * 1024),), expected_half),
        ((_background_task(64 * 1024),), expected_sat),
    ):
        rng_before = random.getstate()
        schedule = coupling.schedule((req,), concurrent_tasks=concurrent)
        assert random.getstate() == rng_before
        assert schedule.estimate is not None
        entry = schedule.entries[0]
        assert len(entry.consumer_tasks) == cqe_count
        assert [link.cqe_sequence for link in entry.consumer_tasks] == list(
            range(1, cqe_count + 1)
        )
        assert all(
            link.completed_cycle == expected_completion
            for link in entry.consumer_tasks
        )
        assert entry.effective_consumption_cycle == max(16, expected_completion)


def test_disabled_coupling_bypasses_scheduler_for_gpu_initiated_requests() -> None:
    req = RnicCqConsumerRequest(
        task_id="cq-disabled",
        producer_shape=RnicProducerShape.GPU_INITIATED,
        cqe_count=2,
        baseline_consumption_cycle=16,
        callback_alu_instructions=6,
    )
    schedule = RnicCqConsumerCoupling(enabled=False).schedule((req,))
    assert schedule.estimate is None
    assert schedule.entries[0].consumer_tasks == ()
    assert schedule.entries[0].effective_consumption_cycle == 16


def test_refusal_controls_for_cq_consumer_requests_and_links() -> None:
    req = RnicCqConsumerRequest(
        task_id="cq-needs-sched",
        producer_shape=RnicProducerShape.GPU_INITIATED,
        cqe_count=1,
        baseline_consumption_cycle=16,
    )
    with pytest.raises(ValueError, match="requires a scheduler"):
        RnicCqConsumerCoupling(enabled=True).schedule((req,))

    with pytest.raises(ValueError, match="cqe_visible_cycle"):
        RnicCqConsumerRequest(
            task_id="pre-visible",
            producer_shape=RnicProducerShape.GPU_INITIATED,
            cqe_count=1,
            cqe_visible_cycle=5,
            submitted_cycle=4,
            eligible_cycle=5,
            baseline_consumption_cycle=16,
        )

    with pytest.raises(ValueError, match="only GPU-initiated"):
        RnicCqConsumerTaskLink(
            task_id="bad-shape",
            cqe_sequence=1,
            wqe_id=1,
            producer_shape=RnicProducerShape.CPU_PROXY,
            callback_alu_instructions=2,
            submitted_cycle=0,
            eligible_cycle=0,
            started_cycle=1,
            finished_cycle=2,
            callback_completed_cycle=3,
            completed_cycle=4,
        )

    with pytest.raises(ValueError, match="monotonic"):
        RnicCqConsumerTaskLink(
            task_id="bad-order",
            cqe_sequence=1,
            wqe_id=1,
            producer_shape=RnicProducerShape.GPU_INITIATED,
            callback_alu_instructions=2,
            submitted_cycle=0,
            eligible_cycle=0,
            started_cycle=4,
            finished_cycle=3,
            callback_completed_cycle=5,
            completed_cycle=6,
        )


def test_three_step_runtime_projection_shifts_ttft_and_tpot_by_exact_delay() -> None:
    from examples.rnic_gpu_cq_consumer_v1.run_study import (
        _project_three_step_metrics,
    )

    def _rows(consumed_at_ps: int) -> list[dict[str, str]]:
        return [
            {
                "wqe_id": "1",
                "doorbell_seen_at_ps": "1000",
                "network_accepted_at_ps": "3000",
                "transport_retired_at_ps": "20000",
                "visible_at_ps": "25000",
                "consumed_at_ps": str(consumed_at_ps),
            },
            {
                "wqe_id": "2",
                "doorbell_seen_at_ps": "1000",
                "network_accepted_at_ps": "4000",
                "transport_retired_at_ps": "22000",
                "visible_at_ps": "27000",
                "consumed_at_ps": str(consumed_at_ps),
            },
        ]

    base = _project_three_step_metrics(
        cell_id="base",
        native_rows=_rows(43_000),
        step_compute_ps=100_000,
        prompt_tokens=8,
    )
    shifted = _project_three_step_metrics(
        cell_id="shifted",
        native_rows=_rows(75_000),
        step_compute_ps=100_000,
        prompt_tokens=8,
    )
    assert shifted["ttft_ps"] - base["ttft_ps"] == 32_000
    assert shifted["tpot_ps"] - base["tpot_ps"] == 32_000
    assert [
        s - b
        for s, b in zip(shifted["step_latencies_ps"], base["step_latencies_ps"])
    ] == [32_000, 32_000, 32_000]

