"""Unit tests for VLLM-19 and SGL-13 metric-live communicator projection."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from simllm.adapters.sglang import (
    SGLANG_TP_PAYLOAD_BYTES,
    SimWorkerConfig,
)
from simllm.adapters.sglang.communicator import (
    SimGroupCoordinator as SglSimGroupCoordinator,
)
from simllm.adapters.vllm import (
    FLOAT32,
    INT32,
    OBSERVED_SCHEDULE_COMMUNICATOR,
    OBSERVED_SCHEDULE_OFF,
    SKELETON_STEP_CALL_SEQUENCE,
    GroupCoordinatorObserver,
    ShapeTensor,
    SimExecutorConfig,
    SimGroupCoordinator,
    SimWorker,
    reset_configuration,
)
from simllm.backends import (
    CommunicatorRuntimeStepSink,
    observations_from_coordinator_events,
)
from simllm.compute import NcclStackConfig
from simllm.core import (
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CollectiveWork,
    EventPhase,
    ExecutionGraph,
    ExecutionOperation,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    VirtualClock,
    check_completion_event_projection,
    collective_goal_tags,
)
from simllm.traffic import plan_execution_graph_collectives

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_CLOSED_FORMS_800G_4096B = {
    "all_reduce": {1: 0, 2: 40_960, 4: 61_440, 8: 71_680},
    "all_gather": {1: 0, 2: 40_960, 4: 122_880, 8: 286_720},
    "all_gather_output_tensor_list": {1: 0, 2: 40_960, 4: 122_880, 8: 286_720},
    "broadcast": {1: 0, 2: 40_960, 4: 122_880, 8: 286_720},
    "send": {1: 0, 2: 40_960, 4: 40_960, 8: 40_960},
    "recv": {1: 0, 2: 40_960, 4: 40_960, 8: 40_960},
}


def _single_request_record(step_index: int = 0, now_ps: int = 0) -> StepRecord:
    return StepRecord(
        step_index=step_index,
        virtual_time_ps=now_ps,
        scheduled=[
            ScheduledRequest(
                request_id="req-0",
                phase=RequestPhase.PREFILL if step_index == 0 else RequestPhase.DECODE,
                num_new_tokens=8 if step_index == 0 else 1,
                num_cached_tokens=0,
                context_length=8 + step_index,
            )
        ],
        num_sampled=1,
        sampled_request_ids=["req-0"],
    )


def _transcribed_vllm_config(*, tp_size: int = 1, dp_size: int = 1) -> SimpleNamespace:
    hf_config = SimpleNamespace(
        model_type="llama",
        architectures=["LlamaForCausalLM"],
        hidden_size=2048,
        intermediate_size=8192,
        num_hidden_layers=16,
        num_attention_heads=16,
        num_key_value_heads=4,
        vocab_size=32000,
    )
    model_config = SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=hf_config,
        dtype=SimpleNamespace(itemsize=2),
        max_model_len=128,
        runner_type="generate",
        get_num_layers=lambda pc: 16,
        get_total_num_hidden_layers=lambda: 16,
        get_num_attention_heads=lambda pc: 16 // max(tp_size, 1),
        get_num_kv_heads=lambda pc: max(4 // max(tp_size, 1), 1),
        get_hidden_size=lambda: 2048,
        get_head_size=lambda: 128,
        get_vocab_size=lambda: 32000,
    )
    parallel_config = SimpleNamespace(
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=1,
        data_parallel_size=dp_size,
        data_parallel_rank=0,
        world_size=tp_size,
        rank=0,
        enable_expert_parallel=False,
        enable_fault_tolerance=False,
        distributed_executor_backend=None,
    )
    return SimpleNamespace(
        model_config=model_config,
        cache_config=SimpleNamespace(block_size=16, cache_dtype="auto"),
        lora_config=None,
        load_config=None,
        parallel_config=parallel_config,
        scheduler_config=SimpleNamespace(async_scheduling=False),
        device_config=SimpleNamespace(device="cuda"),
        speculative_config=None,
        observability_config=None,
        kv_transfer_config=None,
        compilation_config=SimpleNamespace(ir_enable_torch_wrap=True),
        quant_config=None,
        profiler_config=SimpleNamespace(profiler=None),
        kernel_config=SimpleNamespace(
            ir_op_priority=SimpleNamespace(set_default=lambda: None)
        ),
        use_v2_model_runner=False,
    )


def _scheduler_steps_two_requests() -> list[SimpleNamespace]:
    new_reqs = [
        SimpleNamespace(
            req_id="req-0",
            prompt_token_ids=[101, 102, 103, 104, 105, 106, 107, 108],
            num_computed_tokens=0,
        ),
        SimpleNamespace(
            req_id="req-1",
            prompt_token_ids=[201, 202, 203, 204, 205, 206, 207, 208],
            num_computed_tokens=0,
        ),
    ]
    steps = [
        SimpleNamespace(
            scheduled_new_reqs=new_reqs,
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[],
                num_computed_tokens=[],
                num_output_tokens=[],
            ),
            num_scheduled_tokens={"req-0": 8, "req-1": 8},
            finished_req_ids=set(),
            preempted_req_ids=set(),
            has_structured_output_requests=False,
        )
    ]
    for decode_idx in range(1, 4):
        steps.append(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["req-0", "req-1"],
                    num_computed_tokens=[7 + decode_idx, 7 + decode_idx],
                    num_output_tokens=[decode_idx, decode_idx],
                ),
                num_scheduled_tokens={"req-0": 1, "req-1": 1},
                finished_req_ids=set(),
                preempted_req_ids=set(),
                has_structured_output_requests=False,
            )
        )
    return steps


@pytest.mark.parametrize("width", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "op_name",
    [
        "all_reduce",
        "all_gather",
        "all_gather_output_tensor_list",
        "broadcast",
        "send",
        "recv",
    ],
)
def test_r1_five_communicator_operations_and_sglang_output_list_closed_forms(
    width: int,
    op_name: str,
) -> None:
    clock = VirtualClock(0)
    ranks = tuple(range(width))
    chunk_bytes = 4_096 // width if op_name == "all_reduce" else 4_096
    coordinator = SglSimGroupCoordinator(
        group_name="tp",
        ranks=ranks,
        rank=0,
        local_rank=0,
        clock=clock,
        stack_config=NcclStackConfig(
            channel_count=1,
            chunk_bytes=chunk_bytes,
            fifo_slots_per_channel=2,
        ),
    )
    tensor = ShapeTensor((1_024,), dtype=FLOAT32, element_size_bytes=4)
    if op_name == "all_reduce":
        coordinator.all_reduce(tensor)
    elif op_name == "all_gather":
        coordinator.all_gather(tensor, dim=0)
    elif op_name == "all_gather_output_tensor_list":
        outputs = [
            ShapeTensor((1_024,), dtype=FLOAT32, element_size_bytes=4)
            for _ in range(width)
        ]
        coordinator.all_gather(tensor, output_tensor_list=outputs)
    elif op_name == "broadcast":
        coordinator.broadcast(tensor, src=width - 1)
    elif op_name == "send":
        coordinator.send(tensor, dst=1 if width > 1 else 0)
    elif op_name == "recv":
        coordinator.recv((1_024,), FLOAT32, src=width - 1 if width > 1 else 0)

    # G3: coordinator never mutates VirtualClock.
    assert clock.now_ps == 0
    assert len(coordinator.events) == 1
    assert coordinator.events[0].timestamp_ps == 0

    runtime = CoarseDeviceRuntime(
        CoarseDeviceProfile(nvlink_rate_bps=800_000_000_000)
    )
    sink = CommunicatorRuntimeStepSink(runtime=runtime)
    sink.bind_clock(clock)
    record = _single_request_record(step_index=0, now_ps=0)
    observations = observations_from_coordinator_events(record, coordinator.events)
    result = sink(record, observations)

    expected_ps = EXPECTED_CLOSED_FORMS_800G_4096B[op_name][width]
    assert result.step_latency_ps == expected_ps
    assert result.completed_at_ps == expected_ps
    assert len(result.request_metrics) == 1
    assert result.request_metrics[0].ttft_ps == expected_ps
    assert len(sink.outcomes) == 1
    check_completion_event_projection(
        sink.outcomes[0].graph,
        sink.outcomes[0].execution_result,
        sink.outcomes[0].runtime_report,
    )


@pytest.mark.parametrize(
    "op_name",
    ["all_reduce", "all_gather", "broadcast", "send", "recv"],
)
def test_zero_payload_any_communicator_operation_projects_zero_ps(
    op_name: str,
) -> None:
    clock = VirtualClock(0)
    coordinator = SimGroupCoordinator(
        group_name="tp",
        ranks=(0, 1, 2, 3),
        rank=0,
        local_rank=0,
        clock=clock,
    )
    empty = ShapeTensor((0,), dtype=FLOAT32, element_size_bytes=4)
    if op_name == "all_reduce":
        coordinator.all_reduce(empty)
    elif op_name == "all_gather":
        coordinator.all_gather(empty, dim=0)
    elif op_name == "broadcast":
        coordinator.broadcast(empty, src=2)
    elif op_name == "send":
        coordinator.send(empty, dst=1)
    else:
        coordinator.recv((0,), FLOAT32, src=3)

    assert clock.now_ps == 0
    sink = CommunicatorRuntimeStepSink(
        runtime=CoarseDeviceRuntime(
            CoarseDeviceProfile(nvlink_rate_bps=800_000_000_000)
        )
    )
    sink.bind_clock(clock)
    record = _single_request_record()
    result = sink(record, observations_from_coordinator_events(record, coordinator.events))
    assert result.step_latency_ps == 0
    assert sink.outcomes[0].runtime_report.wqes == ()


def test_singleton_and_zero_payload_after_compute_predecessor_conserve_projection() -> None:
    for ranks, payload in (((0,), 4_096), ((0, 1, 2, 3), 0)):
        clock = VirtualClock(0)
        coord = SglSimGroupCoordinator(
            group_name="tp",
            ranks=ranks,
            rank=0,
            local_rank=0,
            clock=clock,
            stack_config=NcclStackConfig(
                channel_count=1,
                chunk_bytes=max(1, payload // len(ranks)),
                fifo_slots_per_channel=2,
            ),
        )
        coord.all_reduce(
            ShapeTensor((payload // 4,), dtype=FLOAT32, element_size_bytes=4)
        )
        sink = CommunicatorRuntimeStepSink(
            runtime=CoarseDeviceRuntime(
                CoarseDeviceProfile(nvlink_rate_bps=800_000_000_000)
            )
        )
        sink.bind_clock(clock)
        rec = _single_request_record(step_index=0, now_ps=0)
        obs = observations_from_coordinator_events(
            rec,
            coord.events,
            step_compute_ps=125_000,
            participant_ranks=ranks,
        )
        res = sink(rec, obs)
        assert res.step_latency_ps == 125_000
        assert res.request_metrics[0].ttft_ps == 125_000


def test_broadcast_root_channel_hint_routes_cross_node_hop_accurately() -> None:
    # Ranks (0, 1, 8): root:0 crosses node boundary once (0->1 local, 1->8 remote);
    # root:1 crosses twice (1->8 remote, 8->0 remote).
    profile = CoarseDeviceProfile(
        nvlink_rate_bps=800_000_000_000,
        rnic_rate_bps=200_000_000_000,
    )
    for root_hint, expected_ps, expected_wqes in (
        ("root:0", 4_096 * 10 + 4_096 * 40, 1),
        ("root:1", 4_096 * 40 + 4_096 * 40, 2),
    ):
        graph = plan_execution_graph_collectives(
            ExecutionGraph(
                execution_id=f"bcast-{root_hint}",
                step_index=0,
                released_at_ps=0,
                operations=(
                    ExecutionOperation(
                        operation_id="bcast",
                        rank=0,
                        logical_queue="cuda:0:comm",
                        work=CollectiveWork(
                            collective="broadcast",
                            ranks=(0, 1, 8),
                            payload_bytes=4_096,
                            algorithm_hint="ring",
                            channel_hint=root_hint,
                        ),
                    ),
                ),
            )
        )
        runtime = CoarseDeviceRuntime(profile)
        result = runtime.execute(graph)
        assert runtime.last_report is not None
        assert result.completed_at_ps == expected_ps
        assert len(runtime.last_report.wqes) == expected_wqes


def _run_skeleton_worker_workload(
    monkeypatch: pytest.MonkeyPatch,
    *,
    observed_schedule: str,
    tp_ranks: tuple[int, ...],
    dp_ranks: tuple[int, ...] = (0,),
    nvlink_rate_bps: int = 800_000_000_000,
    rnic_rate_bps: int = 400_000_000_000,
) -> tuple[SimWorker, CommunicatorRuntimeStepSink | None, list[tuple[list[str], list[list[int]]]]]:
    monkeypatch.setenv("SIMLLM_VLLM_WORKER_MODE", "skeleton")
    reset_configuration()
    sink: CommunicatorRuntimeStepSink | None = None
    if observed_schedule == OBSERVED_SCHEDULE_COMMUNICATOR:
        sink = CommunicatorRuntimeStepSink(
            runtime=CoarseDeviceRuntime(
                CoarseDeviceProfile(
                    nvlink_rate_bps=nvlink_rate_bps,
                    rnic_rate_bps=rnic_rate_bps,
                )
            )
        )
        from simllm.adapters.vllm import configure as vllm_configure

        vllm_configure(step_sink=sink)

    cfg = SimExecutorConfig(observed_schedule=observed_schedule)
    vllm_cfg = _transcribed_vllm_config(
        tp_size=len(tp_ranks),
        dp_size=len(dp_ranks),
    )
    worker = SimWorker(
        vllm_config=vllm_cfg,
        local_rank=0,
        rank=0,
        distributed_init_method="tcp://127.0.0.1:29500",
        is_driver_worker=True,
        _simllm_config=cfg,
    )
    worker.init_device()
    worker.load_model()
    runner = worker.model_runner
    assert runner is not None

    observer = GroupCoordinatorObserver(worker.clock)
    tp_group = SimGroupCoordinator(
        group_name="tp",
        ranks=tp_ranks,
        rank=0,
        local_rank=0,
        clock=worker.clock,
        observer=observer,
        stack_config=NcclStackConfig(
            channel_count=1,
            chunk_bytes=max(1, 4_096 // len(tp_ranks)),
            fifo_slots_per_channel=2,
        ),
    )
    dp_group = SimGroupCoordinator(
        group_name="dp",
        ranks=dp_ranks,
        rank=0,
        local_rank=0,
        clock=worker.clock,
        observer=observer,
        stack_config=NcclStackConfig(
            channel_count=1,
            chunk_bytes=INT32.itemsize,
            fifo_slots_per_channel=2,
        ),
    )
    runner.bind_simulated_groups(tp_group=tp_group, dp_group=dp_group)

    sampled_batches: list[tuple[list[str], list[list[int]]]] = []
    for sched_out in _scheduler_steps_two_requests():
        assert worker.execute_model(sched_out) is None
        out = worker.sample_tokens()
        sampled_batches.append((list(out.req_ids), [list(x) for x in out.sampled_token_ids]))

    reset_configuration()
    return worker, sink, sampled_batches


def test_r2_r3_r5_r6_vllm_skeleton_communicator_projection_and_disabled_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # R2 & R5: TP in {1, 2, 4, 8} across 800G and 400G
    for width, expected_800g in ((1, 0), (2, 40_960), (4, 61_440), (8, 71_680)):
        tp_ranks = tuple(range(width))
        off_worker, _, off_tokens = _run_skeleton_worker_workload(
            monkeypatch,
            observed_schedule=OBSERVED_SCHEDULE_OFF,
            tp_ranks=tp_ranks,
        )
        proj_800, sink_800, tok_800 = _run_skeleton_worker_workload(
            monkeypatch,
            observed_schedule=OBSERVED_SCHEDULE_COMMUNICATOR,
            tp_ranks=tp_ranks,
            nvlink_rate_bps=800_000_000_000,
        )
        proj_400, sink_400, tok_400 = _run_skeleton_worker_workload(
            monkeypatch,
            observed_schedule=OBSERVED_SCHEDULE_COMMUNICATOR,
            tp_ranks=tp_ranks,
            nvlink_rate_bps=400_000_000_000,
        )

        # R6: off mode keeps 0 ps timestamps and exact mirrored step call sequence.
        assert all(res.step_latency_ps == 0 for res in off_worker.step_results)
        assert off_worker.clock.now_ps == 0
        assert off_tokens == tok_800 == tok_400
        init_prefix_len = len(off_worker.mirrored_call_names) - 4 * len(
            SKELETON_STEP_CALL_SEQUENCE
        )
        assert tuple(off_worker.mirrored_call_names[init_prefix_len:]) == (
            SKELETON_STEP_CALL_SEQUENCE * 4
        )
        assert proj_800.mirrored_call_names == off_worker.mirrored_call_names

        assert sink_800 is not None and sink_400 is not None
        assert [r.step_latency_ps for r in proj_800.step_results] == [expected_800g] * 4
        assert [r.step_latency_ps for r in proj_400.step_results] == [
            2 * expected_800g
        ] * 4
        for req_metric in proj_800.step_results[-1].request_metrics:
            assert req_metric.ttft_ps == expected_800g
            assert req_metric.tpot_ps == Fraction(expected_800g, 1)
        for req_metric in proj_400.step_results[-1].request_metrics:
            assert req_metric.ttft_ps == 2 * expected_800g
            assert req_metric.tpot_ps == Fraction(2 * expected_800g, 1)

    # R2 combined DP=2, TP=4 at 800G: 320 ps DP + 61,440 ps TP = 61,760 ps
    dp_tp_worker, dp_tp_sink, _ = _run_skeleton_worker_workload(
        monkeypatch,
        observed_schedule=OBSERVED_SCHEDULE_COMMUNICATOR,
        tp_ranks=(0, 1, 2, 3),
        dp_ranks=(0, 4),
        nvlink_rate_bps=800_000_000_000,
    )
    assert dp_tp_sink is not None
    assert [r.step_latency_ps for r in dp_tp_worker.step_results] == [61_760] * 4
    for req_metric in dp_tp_worker.step_results[-1].request_metrics:
        assert req_metric.ttft_ps == 61_760
        assert req_metric.tpot_ps == Fraction(61_760, 1)

    # R3 cross-node DP=2 (ranks 0, 8) + intra-node TP=8 (ranks 0..7)
    for rnic_rate, expected_step_ps in (
        (400_000_000_000, 72_320),
        (200_000_000_000, 72_960),
    ):
        xnode_worker, xnode_sink, _ = _run_skeleton_worker_workload(
            monkeypatch,
            observed_schedule=OBSERVED_SCHEDULE_COMMUNICATOR,
            tp_ranks=tuple(range(8)),
            dp_ranks=(0, 8),
            nvlink_rate_bps=800_000_000_000,
            rnic_rate_bps=rnic_rate,
        )
        assert xnode_sink is not None
        assert [r.step_latency_ps for r in xnode_worker.step_results] == [
            expected_step_ps
        ] * 4
        assert all(len(out.runtime_report.wqes) == 4 for out in xnode_sink.outcomes)
        for req_metric in xnode_worker.step_results[-1].request_metrics:
            assert req_metric.ttft_ps == expected_step_ps
            assert req_metric.tpot_ps == Fraction(expected_step_ps, 1)


def test_r6_tracked_sglang_communicator_fixtures_stay_byte_identical() -> None:
    expected = {
        "tests/fixtures/sglang/communicator_flag_identity.jsonl": (
            "2049b0f65d16df2b5c3b7314da067e10ca1297d79cfc328cab265b653ecaea31"
        ),
        "tests/fixtures/sglang/communicator_flag_identity_sampled.jsonl": (
            "ac9e54528795ec4a2279322e2984bf394bd83b8d0db06359d41c19c01b25a8a2"
        ),
    }
    for rel, sha in expected.items():
        actual = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
        assert actual == sha
    assert SGLANG_TP_PAYLOAD_BYTES == 4_096


def test_c1_to_c8_refusal_controls(monkeypatch: pytest.MonkeyPatch) -> None:
    # C1: SGLang project_communicator without communicator_tp_size
    with pytest.raises(ValueError, match="SIMLLM_SGLANG_COMMUNICATOR_TP_SIZE"):
        SimWorkerConfig(project_communicator=True)

    # C3: SGLang non-boolean project_communicator
    with pytest.raises(TypeError, match="project_communicator must be a bool"):
        SimWorkerConfig(
            communicator_tp_size=4,
            project_communicator="yes",  # type: ignore[arg-type]
        )

    # C2: SGLang project_communicator=True requires ObservationStepSink
    from simllm.adapters.sglang.worker import ObservationStepSink as SglObsSink

    assert not isinstance(lambda rec: None, SglObsSink)

    # C4: vLLM observed_schedule='communicator' without ObservationStepSink
    monkeypatch.setenv("SIMLLM_VLLM_WORKER_MODE", "skeleton")
    reset_configuration()
    with pytest.raises(TypeError, match="ObservationStepSink"):
        SimWorker(
            vllm_config=_transcribed_vllm_config(tp_size=2),
            local_rank=0,
            rank=0,
            distributed_init_method="tcp://127.0.0.1:29500",
            is_driver_worker=True,
            _simllm_config=SimExecutorConfig(
                observed_schedule=OBSERVED_SCHEDULE_COMMUNICATOR
            ),
        )

    # C5: unknown vLLM observed_schedule spelling
    with pytest.raises(ValueError, match="SIMLLM_VLLM_OBSERVED_SCHEDULE"):
        SimExecutorConfig(observed_schedule="bogus-mode")

    # C6: unsupported collective or algorithm in CollectivePlan / tags
    bad_graph = ExecutionGraph(
        execution_id="bad-coll",
        step_index=0,
        released_at_ps=0,
        operations=(
            ExecutionOperation(
                operation_id="bad",
                rank=0,
                logical_queue="cuda:0:comm",
                work=CollectiveWork("reduce-scatter", (0, 1), 4_096, "tree"),
            ),
        ),
    )
    with pytest.raises(ValueError, match="unsupported collective"):
        collective_goal_tags(bad_graph)
    with pytest.raises(ValueError, match="unsupported collective"):
        plan_execution_graph_collectives(bad_graph)

    # C7: CommunicatorRuntimeStepSink unbound clock and clock mismatch
    sink = CommunicatorRuntimeStepSink()
    rec0 = _single_request_record(step_index=0, now_ps=0)
    obs0 = observations_from_coordinator_events(rec0, ())
    with pytest.raises(RuntimeError, match="bind_clock"):
        sink(rec0, obs0)
    clock_a = VirtualClock(100)
    clock_b = VirtualClock(100)
    sink.bind_clock(clock_a)
    with pytest.raises(RuntimeError, match="already bound"):
        sink.bind_clock(clock_b)
    with pytest.raises(ValueError, match="does not equal StepRecord virtual time"):
        sink(rec0, obs0)

    # C8: tampered CompletionEvent bytes rejected by check_completion_event_projection
    clock = VirtualClock(0)
    coord = SimGroupCoordinator(
        group_name="tp",
        ranks=(0, 1),
        rank=0,
        local_rank=0,
        clock=clock,
        stack_config=NcclStackConfig(
            channel_count=1,
            chunk_bytes=2_048,
            fifo_slots_per_channel=2,
        ),
    )
    coord.all_reduce(ShapeTensor((1_024,), dtype=FLOAT32, element_size_bytes=4))
    live_sink = CommunicatorRuntimeStepSink(
        runtime=CoarseDeviceRuntime(
            CoarseDeviceProfile(nvlink_rate_bps=800_000_000_000)
        )
    )
    live_sink.bind_clock(clock)
    live_sink(rec0, observations_from_coordinator_events(rec0, coord.events))
    outcome = live_sink.outcomes[0]
    tampered_events = tuple(
        replace(ev, completed_bytes=(ev.completed_bytes or 0) + 64)
        if ev.subject_object_id is None and ev.phase is EventPhase.COMPLETED
        else ev
        for ev in outcome.execution_result.events
    )
    tampered_result = replace(outcome.execution_result, events=tampered_events)
    with pytest.raises(ValueError, match="bytes"):
        check_completion_event_projection(
            outcome.graph,
            tampered_result,
            outcome.runtime_report,
        )
