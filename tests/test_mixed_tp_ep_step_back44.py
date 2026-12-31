"""Unit tests for BACK-44 intra-node TP + cross-node EP mixed step planning."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from simllm.backends import (
    FlowCompletion,
    HtsimRequestMetricReducer,
    HtsimStepSink,
    HtsimStepSinkConfig,
    RnicRunResult,
    SerialStepLowerer,
    SerialStepLowererConfig,
    attribute_step_detail,
    find_htsim_rnic,
)
from simllm.backends.htsim_nvlink import (
    NvlinkSwitchConfig,
    NvlinkSwitchMode,
    load_nvlink_candidate_profile,
)
from simllm.backends.peer_step import PeerPacketConfig
from simllm.compute import ComputeProvider, DurationEstimate, ModelDims
from simllm.core import (
    CollectiveWork,
    ComputeWork,
    ExecutionGraph,
    ExecutionOperation,
    OperationCorrelation,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
)
from simllm.goal import find_txt2bin
from simllm.placement import (
    FabricLink,
    FabricNodePlacement,
    FabricTopologyManifest,
    GpuFabricPlacement,
    PeerFabric,
    PeerPortPlacement,
    PeerRoute,
    PlacementManifest,
    RankMapper,
    RankPlacement,
)
from simllm.traffic import (
    plan_execution_graph_collectives,
    plan_execution_graph_locality,
    project_execution_graph_goal,
    verify_execution_goal_projection,
)

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "examples/a100_nvlink_packet_v1/candidate-profile-pre-traf70.json"
_NEED_HTSIM = pytest.mark.skipif(
    find_txt2bin() is None or find_htsim_rnic() is None,
    reason="htsim binaries unavailable",
)
NETWORK_PS = 2_500_000


class _FixedCompute(ComputeProvider):
    def __init__(self, duration_ps: int = 24_000) -> None:
        self._duration_ps = duration_ps

    def estimate(self, kernel, gpu):
        return DurationEstimate(duration_ps=self._duration_ps, bound="declared-fixed")


def _moe_dims(num_layers: int = 2) -> ModelDims:
    return ModelDims(
        num_layers=num_layers,
        hidden_size=1024,
        intermediate_size=512,
        num_heads=8,
        num_kv_heads=4,
        head_size=64,
        vocab_size=49152,
        dtype_bytes=2,
        num_experts=32,
        top_k=8,
        moe_intermediate_size=512,
        local_num_experts=8,
    )


def _without_the_simulator(sink: HtsimStepSink) -> HtsimStepSink:
    """Give every network run the time ``NETWORK_PS``, so that the step also runs in CI."""

    def run(plan, goal_path, completion_csv):
        [artifact] = [one for one in plan.artifacts if one.goal_path == goal_path]
        messages = artifact.goal_snapshot.messages if artifact.goal_snapshot else ()
        ends = [(m.source_rank, m.destination_rank, m.tag, m.payload_bytes) for m in messages]
        flows = [
            FlowCompletion(plan.profile, index, *end, 0, NETWORK_PS, NETWORK_PS)
            for index, end in enumerate(ends or [(0, 1, 0, 1)])
        ]
        return RnicRunResult(flows, [], True, NETWORK_PS)

    sink._run_goal = run
    return sink


def _placement(hosts: tuple[str, ...]) -> PlacementManifest:
    counts: dict[str, int] = {}
    rows = []
    for global_rank, host in enumerate(hosts):
        local_rank = counts.get(host, 0)
        counts[host] = local_rank + 1
        rows.append(RankPlacement(global_rank=global_rank, hostname=host, local_rank=local_rank))
    return PlacementManifest(ranks=rows)


def _two_node_peer_config(rate_bytes_per_second: int = 25_000_000_000) -> PeerPacketConfig:
    base = load_nvlink_candidate_profile(PROFILE)
    profile = replace(
        base,
        tx=replace(
            base.tx,
            links_per_peer=1,
            per_link_rate_bytes_per_second=rate_bytes_per_second,
            endpoint_egress_rate_bytes_per_second=100_000_000_000,
            credits_per_destination=256,
        ),
        rx=replace(
            base.rx,
            ingress_rate_bytes_per_second=100_000_000_000,
            buffer_capacity_bytes=65536,
            credit_return_latency_ps=0,
        ),
        switch=NvlinkSwitchConfig(mode=NvlinkSwitchMode.PASS_THROUGH),
    )
    nodes = []
    peer_fabrics = []
    for node_id, pair in (("a", (0, 1)), ("b", (2, 3))):
        r0, r1 = pair
        nodes.append(
            FabricNodePlacement(
                node_id,
                "serving",
                (
                    GpuFabricPlacement(r0, f"gpu{r0}", node_id, f"pcie{r0}", f"nic{r0}"),
                    GpuFabricPlacement(r1, f"gpu{r1}", node_id, f"pcie{r1}", f"nic{r1}"),
                ),
                (),
            )
        )
        p0, p1, link_id = f"{node_id}-p0", f"{node_id}-p1", f"{node_id}-nvlink"
        peer_fabrics.append(
            PeerFabric(
                f"peer-{node_id}",
                node_id,
                (PeerPortPlacement(p0, gpu_rank=r0), PeerPortPlacement(p1, gpu_rank=r1)),
                (FabricLink(link_id, p0, p1, rate_bytes_per_second * 8, 1000),),
                (PeerRoute(r0, r1, ((link_id,),)), PeerRoute(r1, r0, ((link_id,),))),
                switch_input_buffer_bytes=65536,
            )
        )
    manifest = FabricTopologyManifest(nodes=nodes, peer_fabrics=tuple(peer_fabrics))
    return PeerPacketConfig(
        manifest,
        (("peer-a", profile), ("peer-b", profile)),
    )


@pytest.mark.parametrize("tp_ranks", [(0, 1), (2, 3)])
def test_mixed_tp2_ep4_projects_and_classifies_nvlink_tp_with_fabric_ep(tp_ranks):
    dims = _moe_dims(num_layers=2)
    record = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        num_sampled=1,
        scheduled=[ScheduledRequest("req-0", RequestPhase.PREFILL, 1, context_length=1)],
    )
    lowerer = SerialStepLowerer(
        SerialStepLowererConfig(
            dims=dims,
            tp_ranks=tp_ranks,
            ep_ranks=(0, 1, 2, 3),
            provider=_FixedCompute(2_000),
        )
    )
    graph = lowerer.lower(record)
    projection = project_execution_graph_goal(graph)
    verify_execution_goal_projection(graph, projection)
    assert len(projection.artifacts) == 8
    locality = plan_execution_graph_locality(
        graph,
        rank_mapper=RankMapper(_placement(("a", "a", "b", "b"))),
        nvlink_bandwidth_bytes_per_second=450_000_000_000,
    )
    tp_only = [p for p in locality.phases if not p.fabric_segments]
    ep_fabric = [p for p in locality.phases if p.fabric_segments]
    assert len(tp_only) == 4
    assert len(ep_fabric) == 4
    assert sum(p.nvlink_service_ps for p in tp_only) == 12_000


@pytest.mark.parametrize("simulated", [False, pytest.param(True, marks=_NEED_HTSIM)])
@pytest.mark.parametrize("tp_ranks", [(0, 1), (2, 3)])
def test_mixed_tp2_ep4_executes_nvlink_tp_with_fabric_ep(tmp_path, tp_ranks, simulated):
    dims = _moe_dims(num_layers=2)
    record = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        num_sampled=1,
        scheduled=[ScheduledRequest("req-0", RequestPhase.PREFILL, 1, context_length=1)],
    )
    reducer = HtsimRequestMetricReducer({"req-0": 0})
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=tp_ranks,
            ep_ranks=(0, 1, 2, 3),
            dims=dims,
            workdir=tmp_path / f"tp-{tp_ranks[0]}-{tp_ranks[1]}",
            provider=_FixedCompute(2_000),
            placement_manifest=_placement(("a", "a", "b", "b")),
            nvlink_bandwidth_bytes_per_second=450_000_000_000,
            emit_packet_breakdown=True,
            emit_bottleneck_report=True,
        ),
        request_metric_reducer=reducer,
    )
    if not simulated:
        _without_the_simulator(sink)
    result = sink(record)
    assert result is not None
    locality = sink.locality_outcomes[-1]
    detail = attribute_step_detail(result, locality)
    # 2 layers * 2 Ring rounds of 1024 B at 450 GB/s -> 4 * 3000 ps = 12,000 ps NVLink-owned TP.
    assert detail.media.kernel_ps == 2_000
    assert detail.media.nvlink_ps == 12_000
    assert detail.media.fabric_ps > 8_000_000
    assert locality.backend_runs == 4
    assert detail.media.total_ps == result.step_latency_ps
    assert result.request_metrics[0].ttft_ps == result.step_latency_ps

    sink.packet_breakdowns[-1].validate_result(result)
    report = reducer.bottleneck_reports[-1]
    report.validate_result(result)
    classes = {(c.class_name, c.participant_width) for c in report.step.classes}
    assert ("intra-node-collective", 2) in classes
    assert ("fabric", 4) in classes


@_NEED_HTSIM
def test_mixed_tp2_ep4_with_retained_peer_packets_and_all_remote_cross_check(tmp_path):
    dims = _moe_dims(num_layers=2)
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0, 1),
            ep_ranks=(0, 1, 2, 3),
            dims=dims,
            workdir=tmp_path / "peer",
            provider=_FixedCompute(2_000),
            placement_manifest=_placement(("a", "a", "b", "b")),
            peer_packet=_two_node_peer_config(25_000_000_000),
        ),
        request_metric_reducer=HtsimRequestMetricReducer({"req-0": 0}),
    )
    at_ps = 0
    for step_idx, phase in enumerate((RequestPhase.PREFILL, RequestPhase.DECODE)):
        rec = StepRecord(
            step_index=step_idx,
            virtual_time_ps=at_ps,
            num_sampled=1,
            scheduled=[ScheduledRequest("req-0", phase, 1, context_length=step_idx + 1)],
        )
        res = sink(rec)
        assert res is not None
        sink.peer_evidence[-1].validate_result(res)
        at_ps = res.completed_at_ps
    observations = sink.close_peer_packets()
    assert len(observations) == 2

    # All-remote compatibility path + dependency_cross_check="atlahs-goal" also succeeds.
    remote_sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0, 1),
            ep_ranks=(0, 1, 2, 3),
            dims=dims,
            workdir=tmp_path / "remote-cc",
            provider=_FixedCompute(2_000),
            dependency_cross_check="atlahs-goal",
        )
    )
    remote_res = remote_sink(
        StepRecord(
            step_index=0,
            virtual_time_ps=0,
            num_sampled=1,
            scheduled=[ScheduledRequest("req-0", RequestPhase.PREFILL, 1, context_length=1)],
        )
    )
    assert remote_res is not None
    cc = remote_sink.dependency_cross_check_reports[-1]
    assert cc.authority_flow_count == cc.cross_check_flow_count
    assert cc.authority_quiescent and cc.cross_check_quiescent


def _ring_with_late_work(completion: tuple[str, ...], *, late: bool = True) -> ExecutionGraph:
    """Four computations and a ring over their ranks, then work that nothing waits for."""

    before = tuple(
        ExecutionOperation(
            f"kernel-{rank}",
            rank,
            f"cuda:{rank}:compute",
            ComputeWork("kernel", nominal_duration_ps=12_000_000),
        )
        for rank in range(4)
    )
    ring = ExecutionOperation(
        "ring",
        0,
        "cuda:0:nccl",
        CollectiveWork("all-reduce", (0, 1, 2, 3), 9_000, "ring", channel_hint="attention"),
        depends_on=tuple(operation.operation_id for operation in before),
        correlation=OperationCorrelation(layer=0),
    )
    audit = ExecutionOperation(
        "audit",
        0,
        "cuda:0:compute:late",
        ComputeWork("audit", nominal_duration_ps=5_000_000),
        depends_on=("ring",),
    )
    operations = (*before, ring, audit) if late else (*before, ring)
    return ExecutionGraph("early-boundary", 0, 0, operations, completion)


@pytest.mark.parametrize(
    ("hosts", "peers", "ring_ps", "rounds"),
    [
        # 9,000 bytes in four parts at 450 GB/s, rounded up to a nanosecond
        (("a", "a", "a", "a"), False, 6 * 5_000, 6),
        (("a", "a", "b", "b"), False, 6 * NETWORK_PS, 6),
        (("a", "a", "b", "b"), True, 6 * NETWORK_PS, 6),
        # with every rank on its own node, one network run holds the whole ring
        (("a", "b", "c", "d"), False, NETWORK_PS, 1),
    ],
)
def test_an_early_boundary_waits_for_every_round_before_it(
    tmp_path, hosts, peers, ring_ps, rounds
):
    """The projection counts graph artifacts, and a placement may split one into its rounds."""

    record = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        num_sampled=1,
        scheduled=[ScheduledRequest("req-0", RequestPhase.PREFILL, 1, context_length=1)],
    )
    network = (
        {"peer_packet": _two_node_peer_config()}
        if peers
        else {"nvlink_bandwidth_bytes_per_second": 450_000_000_000}
    )

    def run(name: str, graph: ExecutionGraph) -> int:
        sink = _without_the_simulator(
            HtsimStepSink(
                HtsimStepSinkConfig(
                    profile="rnic-nn-fluid",
                    tp_ranks=(0, 1, 2, 3),
                    dims=_moe_dims(num_layers=1),
                    workdir=tmp_path / name,
                    provider=_FixedCompute(2_000),
                    placement_manifest=_placement(hosts),
                    emit_packet_breakdown=True,
                    emit_bottleneck_report=True,
                    **network,
                )
            )
        )
        result = sink.consume_graph(record, graph)
        assert result is not None
        sink.packet_breakdowns[-1].validate_result(result)
        report = sink.bottleneck_reports[-1]
        report.validate_result(result)
        assert {entry.participant_width for entry in report.step.classes} == {None, 4}
        waits_for = sink.locality_outcomes[-1].artifact_count
        assert waits_for == 1 + rounds + (graph.completion_operation_ids == ("audit",))
        return result.step_latency_ps

    alone_ps = run("alone", _ring_with_late_work(("ring",), late=False))
    assert alone_ps == 12_000_000 + ring_ps
    assert run("early", _ring_with_late_work(("ring",))) == alone_ps
    assert run("all", _ring_with_late_work(("audit",))) == alone_ps + 5_000_000


def test_two_site_tp_chain_projects_and_violation_controls_reject():
    # Two consecutive TP collectives on (0, 1) before ep-dispatch on (0, 1, 2, 3) succeed.
    computes = tuple(
        ExecutionOperation(
            f"c-{r}",
            r,
            f"cuda:{r}:compute",
            ComputeWork("k", nominal_duration_ps=1_000),
        )
        for r in range(4)
    )
    tp0 = ExecutionOperation(
        "tp-0",
        0,
        "cuda:0:nccl:tp",
        CollectiveWork("all-reduce", (0, 1), 16, "ring", channel_hint="attention"),
        participant_local_depends_on=("c-0", "c-1"),
        correlation=OperationCorrelation(layer=0),
    )
    tp1 = ExecutionOperation(
        "tp-1",
        0,
        "cuda:0:nccl:tp",
        CollectiveWork("all-reduce", (0, 1), 16, "ring", channel_hint="mlp"),
        participant_local_depends_on=("tp-0",),
        correlation=OperationCorrelation(layer=0),
    )
    ep = ExecutionOperation(
        "ep-0",
        0,
        "cuda:0:nccl:ep",
        CollectiveWork("all-to-allv", (0, 1, 2, 3), 16, "pairwise", channel_hint="dispatch"),
        participant_local_depends_on=("tp-1", "c-2", "c-3"),
        correlation=OperationCorrelation(layer=0),
    )
    valid_graph = plan_execution_graph_collectives(
        ExecutionGraph("two-site", 0, 0, (*computes, tp0, tp1, ep), ("ep-0",))
    )
    projection = project_execution_graph_goal(valid_graph)
    assert [a.operation_ids for a in projection.artifacts] == [
        ("c-0", "c-1", "c-2", "c-3"),
        ("tp-0",),
        ("tp-1",),
        ("ep-0",),
    ]
    two_site_loc = plan_execution_graph_locality(
        valid_graph,
        rank_mapper=RankMapper(_placement(("a", "a", "b", "b"))),
        nvlink_bandwidth_bytes_per_second=450_000_000_000,
    )
    assert len([p for p in two_site_loc.phases if not p.fabric_segments]) == 4
    assert len([p for p in two_site_loc.phases if p.fabric_segments]) == 1

    # R2: Un-dominated non-TP sibling compute (10,000 ps > 1,000 ps) rejects.
    long_c2 = replace(computes[2], work=ComputeWork("k", nominal_duration_ps=10_000))
    ep_after_tp0 = replace(ep, participant_local_depends_on=("tp-0", "c-2", "c-3"))
    undominated = ExecutionGraph(
        "undominated",
        0,
        0,
        (computes[0], computes[1], long_c2, computes[3], tp0, ep_after_tp0),
        ("ep-0",),
    )
    with pytest.raises(ValueError, match="cannot be represented by ordered GOAL artifacts"):
        project_execution_graph_goal(undominated)

    # R3: Rank overlap without dependency rejects.
    overlap_tp = ExecutionOperation(
        "tp-overlap",
        0,
        "cuda:0:nccl:tp",
        CollectiveWork("all-reduce", (0, 1, 2), 24, "ring"),
        participant_local_depends_on=("c-0", "c-1"),
    )
    overlap_graph = ExecutionGraph(
        "overlap", 0, 0, (*computes, overlap_tp, replace(ep, participant_local_depends_on=("tp-overlap", "c-2", "c-3"))), ("ep-0",)
    )
    with pytest.raises(ValueError, match="cannot be represented by ordered GOAL artifacts"):
        project_execution_graph_goal(overlap_graph)

    # R4: Unjoined trailing sibling compute rejects.
    unjoined = ExecutionGraph(
        "unjoined", 0, 0, (computes[0], computes[1], computes[2], tp0), ("tp-0", "c-2")
    )
    with pytest.raises(ValueError, match="cannot be represented by ordered GOAL artifacts"):
        project_execution_graph_goal(unjoined)

    # R5: Non-compute bypassed operation in stage 0 rejects.
    coll_23 = ExecutionOperation(
        "coll-23",
        2,
        "cuda:2:nccl:aux",
        CollectiveWork("all-reduce", (2, 3), 16, "ring"),
    )
    non_compute_stage = ExecutionGraph(
        "non-compute",
        0,
        0,
        (
            computes[0],
            computes[1],
            coll_23,
            tp0,
            replace(ep, participant_local_depends_on=("tp-0", "coll-23")),
        ),
        ("ep-0",),
    )
    with pytest.raises(ValueError, match="cannot be represented by ordered GOAL artifacts"):
        project_execution_graph_goal(non_compute_stage)

    # R6: Subsequent stage touching rank 2 without depending on tp-0 rejects.
    partial_join_c2 = ExecutionOperation(
        "c-2-next",
        2,
        "cuda:2:compute",
        ComputeWork("k", nominal_duration_ps=1_000),
        participant_local_depends_on=("c-2",),
    )
    partial_ep = replace(ep, participant_local_depends_on=("tp-0", "c-2-next", "c-3"))
    partial_join = ExecutionGraph(
        "partial-join", 0, 0, (*computes, tp0, partial_join_c2, partial_ep), ("ep-0",)
    )
    with pytest.raises(ValueError, match="cannot be represented by ordered GOAL artifacts"):
        project_execution_graph_goal(partial_join)


def test_granite_routed_three_steps_lower_and_project_for_mixed_tp2_ep4():
    from simllm.backends.dependency_cross_check import plan_dependency_cross_check
    from simllm.core import RequestBookkeeper
    from simllm.preplay import RequestArrival, join_preplay_arrivals, project_preplay_routing
    from simllm.traffic import ExpertPlacementSnapshot, RoutedMoeSupply, render_step_goal

    trace = ROOT / "examples/preplay_trace_v1/granite_length_cap.jsonl"
    joined = join_preplay_arrivals(
        (RequestArrival(request_id="length-cap", arrived_at_ps=0),),
        trace,
        RequestBookkeeper(),
    )
    routing = project_preplay_routing(joined)
    expert_manifest = PlacementManifest(
        ranks=[
            RankPlacement(
                global_rank=rank,
                hostname="expert-owner",
                local_rank=rank,
                local_expert_ids={layer: list(range(rank * 8, rank * 8 + 8)) for layer in range(24)},
                placement_epoch=0,
            )
            for rank in (0, 1, 2, 3)
        ]
    )
    supply = RoutedMoeSupply(
        engine_rank=0,
        routed_experts=routing,
        placements=(ExpertPlacementSnapshot.from_manifest(expert_manifest, (0, 1, 2, 3)),),
        step_placement_epochs=((0, 0), (1, 0), (2, 0)),
    )
    dims = _moe_dims(num_layers=24)
    lowerer = SerialStepLowerer(
        SerialStepLowererConfig(
            dims=dims,
            tp_ranks=(0, 1),
            ep_ranks=(0, 1, 2, 3),
            provider=_FixedCompute(24_000),
            routed_moe_supply=supply,
        )
    )
    for step_idx in range(3):
        rec = StepRecord(
            step_index=step_idx,
            virtual_time_ps=step_idx * 1_000_000,
            num_sampled=1,
            scheduled=[
                ScheduledRequest("length-cap", RequestPhase.PREFILL, 1, context_length=step_idx + 1)
            ],
        )
        graph = lowerer.lower(rec)
        projection = project_execution_graph_goal(graph)
        verify_execution_goal_projection(graph, projection)
        assert len(projection.artifacts) == 96
        direct = render_step_goal(
            rec,
            dims,
            (0, 1),
            1,
            ep_ranks=(0, 1, 2, 3),
            routed_supply=supply,
        )
        cc_plan = plan_dependency_cross_check(
            graph=graph,
            direct_trace=direct,
            boundary_edges=tuple(b.edge for b in projection.boundaries),
            expected_messages=tuple(m for a in projection.artifacts for m in a.trace.messages),
        )
        assert cc_plan.expected_message_count == len(direct.messages)
        loc = plan_execution_graph_locality(
            graph,
            rank_mapper=RankMapper(_placement(("a", "a", "b", "b"))),
            nvlink_bandwidth_bytes_per_second=450_000_000_000,
        )
        assert len([p for p in loc.phases if not p.fabric_segments]) == 48
        assert len([p for p in loc.phases if p.fabric_segments]) == 48
