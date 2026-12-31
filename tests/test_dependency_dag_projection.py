"""Steps whose operations overlap, one artifact per operation (TRAF-15)."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_peer_packet_step import config as peer_packet_config
from test_session_projection import ObservedSession, fake_child

import simllm.backends.step_sink as step_sink_module
from simllm.backends import (
    HtsimPersistentStepSink,
    HtsimRequestMetricReducer,
    HtsimStepSink,
    HtsimStepSinkConfig,
    SerialStepLowerer,
    SerialStepLowererConfig,
)
from simllm.backends.flow_session import FlowSessionConfig
from simllm.backends.graph_schedule import (
    first_conflict,
    planned_predecessors,
    schedule_artifacts,
    shared_time_ps,
)
from simllm.backends.session_projection import build_session_evidence
from simllm.backends.step_attribution import attribute_step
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
from simllm.core.step_io import step_result_to_json
from simllm.placement import (
    FabricNodePlacement,
    FabricTopologyManifest,
    GpuFabricPlacement,
    NicFabricPlacement,
    declared_manifest,
)
from simllm.traffic import (
    ARTIFACT_ORDERS,
    COLLECTIVE_FIXED_COST_FLOOR_PROFILE,
    MOE_LAYER_ORDERING_SHARED_OVERLAP,
    MOE_LAYER_ORDERING_SPLIT,
    ArtifactOrderError,
    MoeLayerComputeSplit,
    project_execution_graph_goal,
    verify_execution_goal_projection,
)

DEPENDENCIES = {"artifact_order": "dependencies"}
US = 1_000_000
#: what the stubbed network takes for every byte that a rank sends
NETWORK_PS_PER_BYTE = 1_000

DIMS = ModelDims(
    num_layers=2,
    hidden_size=256,
    intermediate_size=512,
    num_heads=4,
    num_kv_heads=4,
    head_size=64,
    vocab_size=1_024,
    dtype_bytes=2,
    num_experts=8,
    top_k=2,
    moe_intermediate_size=512,
)


def graph(*rows, done=(), queues=None):
    """Rows of a kind, a first rank, microseconds or bytes, and predecessors by index.

    ``c`` is a computation, ``r`` a ring all-reduce and ``x`` a pairwise all-to-all.
    A collective also takes the next rank. Operations carry their index as their name,
    and each has its own queue unless ``queues`` says otherwise.
    """

    operations = []
    for index, (kind, rank, size, after) in enumerate(rows):
        if kind == "c":
            work = ComputeWork("kernel", nominal_duration_ps=size * US)
        else:
            collective, hint = {"r": ("all-reduce", "ring"), "x": ("all-to-allv", "pairwise")}[kind]
            work = CollectiveWork(collective, (rank, rank + 1), size, hint, f"channel-{index}")
        operations.append(
            ExecutionOperation(
                str(index),
                rank,
                queues[index] if queues else f"queue-{index}",
                work,
                depends_on=tuple(map(str, after)),
                correlation=OperationCorrelation(request_ids=("r",), batch_id="b", layer=0),
            )
        )
    return ExecutionGraph("graph", 0, 0, tuple(operations), tuple(map(str, done)))


#: a computation beside an exchange, and one more operation that waits for both
AROUND = (("c", 0, 5, ()), ("c", 0, 40, (0,)), ("x", 0, 8_192, (0,)), ("c", 0, 2, (2,)))
JOINED = (*AROUND, ("c", 0, 1, (1, 3)))
#: what the graph lists first is not what it does first
BACKWARD = (("x", 0, 8_192, (2,)), ("c", 1, 3, ()), ("c", 0, 5, (1,)))
#: exact levels: every operation waits for the whole level before
LEVELS = (("c", 0, 5, ()), ("c", 1, 7, ()), ("x", 0, 8_192, (0, 1)), ("c", 0, 2, (2,)))


# The projection


@pytest.mark.parametrize("rows", [LEVELS, LEVELS[:1], (("x", 0, 8_192, ()),)])
def test_exact_levels_are_projected_as_before(rows):
    rows = graph(*rows)
    before, now = (
        project_execution_graph_goal(rows, artifact_order=order) for order in ARTIFACT_ORDERS
    )

    assert now.artifact_predecessors is None
    assert [one.trace.render() for one in now.artifacts] == [
        one.trace.render() for one in before.artifacts
    ]
    assert (now.boundaries, now.serialized_edges) == (before.boundaries, before.serialized_edges)


def test_an_operation_waits_for_its_own_predecessors_only():
    rows = graph(*JOINED)
    with pytest.raises(ArtifactOrderError, match="does not depend on"):
        project_execution_graph_goal(rows)

    projection = project_execution_graph_goal(rows, artifact_order="dependencies")

    assert [one.operation_ids for one in projection.artifacts] == [(str(i),) for i in range(5)]
    assert projection.artifact_predecessors == ((), (0,), (0,), (2,), (1, 3))
    verify_execution_goal_projection(rows, projection)


def test_a_graph_may_list_an_operation_before_its_predecessor():
    rows = graph(*BACKWARD)
    with pytest.raises(ArtifactOrderError, match="forward or non-monotone dependencies"):
        project_execution_graph_goal(rows)

    projection = project_execution_graph_goal(rows, artifact_order="dependencies")

    assert [one.operation_ids for one in projection.artifacts] == [("1",), ("2",), ("0",)]
    assert projection.artifact_predecessors == ((), (0,), (1,))


def test_two_computations_of_one_rank_do_not_share_an_artifact():
    rows = graph(("c", 0, 5, ()), ("c", 0, 7, ()), ("r", 0, 8_192, (0, 1)))
    assert len(project_execution_graph_goal(rows).artifacts) == 2

    projection = project_execution_graph_goal(rows, artifact_order="dependencies")

    assert projection.artifact_predecessors == ((), (), (0, 1))


def test_the_order_of_a_queue_is_a_dependency():
    rows = (("c", 0, 5, ()), ("x", 0, 8_192, ()), ("c", 0, 7, ()))
    projection = project_execution_graph_goal(
        graph(*rows, queues=("compute", "network", "compute")), artifact_order="dependencies"
    )

    assert projection.artifact_predecessors == ((), (), (0,))


def test_what_the_step_waits_for_comes_before_background_work():
    rows = graph(
        ("c", 1, 90, ()), ("x", 2, 4_096, (0,)), ("c", 0, 5, ()), ("r", 4, 4_096, (2,)), done=(3,)
    )
    with pytest.raises(ArtifactOrderError):
        project_execution_graph_goal(rows)

    projection = project_execution_graph_goal(rows, artifact_order="dependencies")

    assert projection.foreground_operation_ids == ("2", "3")
    assert projection.background_operation_ids == ("0", "1")
    assert projection.completion_artifact_count == 2


def test_an_exchange_and_a_computation_of_one_level_get_times_of_their_own():
    rows = graph(("c", 0, 5, ()), ("x", 0, 8_192, (0,)), ("c", 0, 30, (0,)))
    assert len(project_execution_graph_goal(rows).artifacts) == 2

    projection = project_execution_graph_goal(rows, artifact_order="dependencies")

    assert projection.artifact_predecessors == ((), (0,), (0,))


def changed_projection(change):
    projection = project_execution_graph_goal(graph(*JOINED), artifact_order="dependencies")
    waits, artifacts = projection.artifact_predecessors, projection.artifacts
    if change == "missing":
        return replace(projection, artifact_predecessors=(*waits[:4], (3,)))
    if change == "additional":
        return replace(projection, artifact_predecessors=(*waits[:2], (0, 1), *waits[3:]))
    if change == "no row":
        return replace(projection, artifact_predecessors=waits[:4])
    if change == "count":
        return replace(projection, completion_artifact_count=3)
    if change == "together":
        both = replace(
            artifacts[1], operation_ids=(*artifacts[1].operation_ids, *artifacts[3].operation_ids)
        )
        return replace(projection, artifacts=(artifacts[0], both, artifacts[2], artifacts[4]))
    assert change == "order"
    return replace(
        projection,
        artifacts=(artifacts[0], artifacts[2], artifacts[1], *artifacts[3:]),
        artifact_predecessors=((), (0,), (0,), (1,), (2, 3)),
    )


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ("missing", "exactly their direct graph predecessors"),
        ("additional", "exactly their direct graph predecessors"),
        ("no row", "exactly their direct graph predecessors"),
        ("count", "completion_artifact_count"),
        ("together", "one operation each"),
        ("order", "canonical dependency order"),
    ],
)
def test_a_changed_projection_is_refused(change, words):
    with pytest.raises(ValueError, match=words):
        verify_execution_goal_projection(graph(*JOINED), changed_projection(change))


def test_exact_levels_may_not_be_taken_apart():
    chain = graph(("c", 0, 5, ()), ("x", 0, 8_192, (0,)))
    projection = project_execution_graph_goal(chain, artifact_order="dependencies")
    with pytest.raises(ValueError, match="must keep them"):
        verify_execution_goal_projection(
            chain, replace(projection, artifact_predecessors=((), (0,)))
        )


@pytest.mark.parametrize("order", ARTIFACT_ORDERS)
def test_a_boundary_that_some_ranks_have_not_reached_is_refused(order):
    rows = graph(("x", 0, 8_192, ()), ("c", 0, 5, ()))
    later = replace(rows.operations[1], participant_local_depends_on=("0",))
    rows = replace(rows, operations=(rows.operations[0], later), completion_operation_ids=("1",))
    with pytest.raises(ValueError, match="partial participant"):
        project_execution_graph_goal(rows, artifact_order=order)


def test_an_unknown_order_is_refused(tmp_path):
    with pytest.raises(ValueError, match="artifact_order must be one of"):
        project_execution_graph_goal(graph(*LEVELS), artifact_order="levels")
    with pytest.raises(ValueError, match="artifact_order must be one of"):
        config(tmp_path, artifact_order="levels")


# The shared expert beside the exchange


def split(ordering=MOE_LAYER_ORDERING_SHARED_OVERLAP, shared_us=9, post_us=0):
    return MoeLayerComputeSplit(
        ordering=ordering,
        pre_dispatch_ns=6_000,
        routed_expert_ns=4_000,
        shared_expert_ns=1_000 * shared_us,
        post_combine_ns=1_000 * post_us,
    )


def lowered(tp=(0, 1), ep=(0, 1, 2, 3), **options):
    return SerialStepLowerer(
        SerialStepLowererConfig(
            dims=DIMS,
            tp_ranks=tp,
            ep_ranks=ep,
            provider=FixedProvider(),
            **{
                "moe_layer_split": split(post_us=2),
                "allow_overlapping_operations": True,
                **options,
            },
        )
    ).lower(step())


def test_the_shared_expert_leaves_the_exchange_alone():
    overlapping = lowered()
    serial = lowered(moe_layer_split=split(MOE_LAYER_ORDERING_SPLIT, post_us=2))
    by_name = {one.operation_id.split("layer-1:")[-1]: one for one in overlapping.operations}

    def waits_for(name):
        return {
            one.split("layer-1:")[-1] for one in by_name[name].participant_local_depends_on
        }

    assert waits_for("ep-dispatch") == {
        "tp-attention", "rank-2:pre-dispatch", "rank-3:pre-dispatch"
    }
    assert waits_for("rank-0:shared-expert") == {"tp-attention"}
    assert waits_for("rank-2:shared-expert") == {"rank-2:pre-dispatch"}
    assert waits_for("ep-combine") == {f"rank-{rank}:expert-mlp" for rank in range(4)}
    assert waits_for("rank-3:post-combine") == {"ep-combine", "rank-3:shared-expert"}
    assert by_name["rank-3:shared-expert"].logical_queue == "cuda:3:compute:shared"
    # the exchanges and the work of a rank are those of the serial order
    assert [one.work for one in overlapping.operations if isinstance(one.work, CollectiveWork)] == [
        one.work for one in serial.operations if isinstance(one.work, CollectiveWork)
    ]
    for rank in range(4):
        for unit in ("flops", "hbm_bytes", "nominal_duration_ps"):
            overlapping_sum, serial_sum = (
                sum(
                    getattr(one.work, unit)
                    for one in lowered_graph.operations
                    if isinstance(one.work, ComputeWork) and one.rank == rank
                )
                for lowered_graph in (overlapping, serial)
            )
            assert overlapping_sum == serial_sum > 0


def test_a_consumer_has_to_allow_the_overlap():
    with pytest.raises(ValueError, match="cannot overlap.*artifact_order='dependencies'"):
        lowered(allow_overlapping_operations=False)
    with pytest.raises(TypeError, match="allow_overlapping_operations"):
        lowered(allow_overlapping_operations=1)
    serial = split(MOE_LAYER_ORDERING_SPLIT)
    assert lowered(moe_layer_split=serial) == lowered(
        moe_layer_split=serial, allow_overlapping_operations=False
    )


# The step sink


class FixedProvider(ComputeProvider):
    def estimate(self, kernel, gpu):
        return DurationEstimate(duration_ps=20 * US, bound="measured")


def config(tmp_path, **options):
    return HtsimStepSinkConfig(
        **{
            "profile": "rnic-nn-fluid",
            "tp_ranks": (0,),
            "ep_ranks": (0, 1),
            "dims": DIMS,
            "provider": FixedProvider(),
            "workdir": tmp_path,
            **options,
        }
    )


def step(index=0, released_at_ps=0):
    request = ScheduledRequest("r", RequestPhase.PREFILL, 8, context_length=8)
    return StepRecord(index, released_at_ps, [request], num_sampled=1, sampled_request_ids=["r"])


@pytest.fixture
def network(monkeypatch):
    """A network that takes ``NETWORK_PS_PER_BYTE`` for what a rank sends."""

    calls = []

    def run(run_config):
        sent = re.findall(r"send (\d+)b", Path(run_config.goal_bin).read_text(encoding="utf-8"))
        ranks = 2
        duration_ps = NETWORK_PS_PER_BYTE * sum(map(int, sent)) // ranks
        calls.append(duration_ps)
        return SimpleNamespace(
            job_completion_time_ps=lambda: duration_ps, flows=(), quiescent=True
        )

    monkeypatch.setattr(step_sink_module, "to_binary", lambda path: path)
    monkeypatch.setattr(step_sink_module, "run_htsim_rnic", run)
    return calls


def published(sink):
    return (
        sink.outcomes,
        sink.locality_outcomes,
        sink.graph_schedules,
        sink.collective_timing_outcomes,
    )


def times(schedule):
    return {
        name: (start, end)
        for names, start, end in zip(
            schedule.artifact_operation_ids,
            schedule.started_at_ps,
            schedule.completed_at_ps,
            strict=True,
        )
        for name in names
    }


@pytest.mark.parametrize(
    ("beside_us", "step_us", "chain", "kernel_us"),
    [
        # 5 us, the 8.192 us exchange and 2 us run beside the long computation
        (40, 46, ("0", "1", "4"), 46),
        (4, 16.192, ("0", "2", "3", "4"), 8),
    ],
)
def test_the_longest_chain_decides_the_step(
    tmp_path, network, beside_us, step_us, chain, kernel_us
):
    rows = list(JOINED)
    rows[1] = ("c", 0, beside_us, (0,))
    sink = HtsimStepSink(config(tmp_path, **DEPENDENCIES))

    result = sink.consume_graph(step(), graph(*rows))

    [schedule], [locality] = sink.graph_schedules, sink.locality_outcomes
    assert result.step_latency_ps == schedule.step_latency_ps == step_us * US
    assert [schedule.artifact_operation_ids[one] for one in schedule.longest_chain] == [
        (name,) for name in chain
    ]
    assert times(schedule) == {
        "0": (0, 5 * US),
        "1": (5 * US, (5 + beside_us) * US),
        "2": (5 * US, 13.192 * US),
        "3": (13.192 * US, 15.192 * US),
        "4": ((step_us - 1) * US, step_us * US),
    }
    # what the step reports is its longest chain, and it adds up to the step
    assert locality.compute_service_ps == kernel_us * US
    assert locality.artifact_count == len(chain)
    assert sum(locality.composed_phase_service_ps) == result.step_latency_ps
    attribution = attribute_step(result, locality)
    assert attribution.kernel_ps == kernel_us * US
    assert attribution.collective_ps == (step_us - kernel_us) * US
    assert network == [8.192 * US]
    assert schedule.network_overlap_ps == 0
    # the two computations of GPU 0 overlap while the later one runs
    assert schedule.compute_overlap_ps == (((0, 2 * US),) if beside_us == 40 else ())


def test_a_shared_expert_runs_beside_the_exchange(tmp_path, network):
    def run(name, ordering, shared_us, **options):
        sink = HtsimStepSink(
            config(tmp_path / name, moe_layer_split=split(ordering, shared_us), **options)
        )
        reducer = HtsimRequestMetricReducer({"r": 0})
        record = step()
        result = sink(record)
        reducer.consume(record, result, sink.locality_outcomes[0])
        return reducer.totals()[0]

    # 6 us, then dispatch, 4 us and combine, on two layers
    exchange = run("alone", MOE_LAYER_ORDERING_SPLIT, 0).ttft_attribution.collective_ps
    runs = len(network)
    for shared_us in (3, 9, 50):
        serial = run(f"serial-{shared_us}", MOE_LAYER_ORDERING_SPLIT, shared_us)
        beside = run(
            f"beside-{shared_us}", MOE_LAYER_ORDERING_SHARED_OVERLAP, shared_us, **DEPENDENCIES
        )
        routed_ps = 8 * US + exchange
        assert serial.ttft_ps == 12 * US + routed_ps + 2 * shared_us * US
        assert beside.ttft_ps == 12 * US + max(routed_ps, 2 * shared_us * US)
        decided_by_compute = 2 * shared_us * US > routed_ps
        assert beside.ttft_attribution.collective_ps == (0 if decided_by_compute else exchange)
        # both orders run every exchange once
        assert len(network) - runs == 2 * 4
        runs = len(network)


@pytest.mark.parametrize("options", [{}, {"moe_layer_split": split(MOE_LAYER_ORDERING_SPLIT)}])
def test_exact_levels_run_as_before(tmp_path, network, options):
    seen = []
    for name, order in (("default", {}), ("named", {"artifact_order": "causal-levels"}),
                        ("dependencies", DEPENDENCIES)):
        sink = HtsimStepSink(config(tmp_path / name, **options, **order))
        result = sink(step())
        files = {
            path.name: path.read_bytes() for path in sorted((tmp_path / name).glob("*.goal"))
        }
        seen.append((step_result_to_json(result), sink.outcomes, sink.locality_outcomes, files))
        if order == DEPENDENCIES:
            [schedule] = sink.graph_schedules
            assert schedule.step_latency_ps == result.step_latency_ps
            assert schedule.longest_chain == tuple(range(len(schedule.artifact_ids)))
        else:
            assert sink.graph_schedules == []
    assert seen[0] == seen[1] == seen[2]


def test_each_rank_goes_on_from_one_layer_to_the_next(tmp_path, network):
    """After the combine nothing joins the ranks before the next layer."""

    options = {"moe_layer_split": split(MOE_LAYER_ORDERING_SPLIT, 0, post_us=2)}
    with pytest.raises(ArtifactOrderError, match="does not depend on"):
        HtsimStepSink(config(tmp_path / "default", **options))(step())

    result = HtsimStepSink(config(tmp_path / "now", **options, **DEPENDENCIES))(step())

    assert result.step_latency_ps == 24 * US + sum(network)


def test_transfers_may_not_overlap_on_a_port_of_their_own_networks(tmp_path, network):
    crossing = graph(("x", 0, 8_192, ()), ("c", 3, 4, ()), ("r", 1, 8_192, (1,)))
    sink = HtsimStepSink(config(tmp_path, **DEPENDENCIES))
    with pytest.raises(ValueError, match=r"'0' and '2'.*ports of ranks \[1\].*flow_session"):
        sink.consume_graph(step(), crossing)
    assert not any(published(sink))

    apart = graph(("x", 0, 8_192, ()), ("c", 3, 4, ()), ("r", 2, 8_192, (1,)))
    result = sink.consume_graph(step(), apart)
    assert result.step_latency_ps == 12.192 * US
    assert sink.graph_schedules[0].network_overlap_ps == 4.192 * US

    in_turn = graph(("x", 0, 8_192, ()), ("c", 3, 9, ()), ("r", 1, 8_192, (1,)))
    result = sink.consume_graph(step(), in_turn)
    assert result.step_latency_ps == 17.192 * US


def test_rounds_inside_a_node_may_not_overlap_on_a_gpu(tmp_path, network):
    place = {"placement_manifest": declared_manifest(tp=4, gpus_per_node=4)}
    fixed = {"collective_latency_profile": COLLECTIVE_FIXED_COST_FLOOR_PROFILE.profile_id}
    pairs = graph(("r", 0, 65_536, ()), ("r", 2, 131_072, ()))
    in_turn = graph(("r", 0, 65_536, ()), ("r", 2, 131_072, (0,)))
    crossing = graph(("r", 0, 65_536, ()), ("r", 1, 131_072, ()))

    def run(name, rows, **options):
        sink = HtsimStepSink(config(tmp_path / name, **place, **options, **DEPENDENCIES))
        return sink.consume_graph(step(), rows).step_latency_ps, sink

    short_ps, _ = run("short", graph(("r", 0, 65_536, ()),))
    long_ps, _ = run("long", graph(("r", 0, 131_072, ()),))
    assert run("pairs", pairs)[0] == long_ps > short_ps
    assert run("turns", in_turn)[0] == long_ps + short_ps
    with pytest.raises(ValueError, match=r"'0' and '1'.*inside a node.*GPUs \[1\]"):
        run("crossing", crossing)
    assert network == []

    # the fixed cost of a collective is paid once by two that run side by side
    cost_ps = COLLECTIVE_FIXED_COST_FLOOR_PROFILE.base_latency_ps(2)
    endpoint = {**fixed, "collective_endpoint_rate": "declared"}
    side_by_side, sink = run("pairs-charged", pairs, **endpoint)
    assert side_by_side == long_ps + cost_ps
    assert run("turns-charged", in_turn, **endpoint)[0] == long_ps + short_ps + 2 * cost_ps
    assert sum(sink.locality_outcomes[0].base_phase_latency_ps) == cost_ps
    # the record of the costs also has the reduction that the chain leaves out
    [timing] = sink.collective_timing_outcomes
    assert [one.collective_base_latency_ps for one in timing.executed_collectives] == [cost_ps] * 2


def test_the_step_ends_with_its_boundary(tmp_path, network):
    rows = (("c", 0, 5, ()), ("x", 0, 8_192, (0,)), ("c", 0, 30, (0,)))
    sink = HtsimStepSink(config(tmp_path, **DEPENDENCIES))

    early = sink.consume_graph(step(), graph(*rows, done=(1,)))
    late = sink.consume_graph(step(1), replace(graph(*rows), step_index=1))

    assert early.step_latency_ps == 13.192 * US
    assert late.step_latency_ps == 35 * US
    first, second = sink.graph_schedules
    assert times(first) == times(second)
    assert first.completion_artifact_count == 2 and second.completion_artifact_count == 3


def test_prepared_steps_publish_their_schedules_in_order(tmp_path, network):
    options = {"moe_layer_split": split(), **DEPENDENCIES}
    direct = HtsimStepSink(config(tmp_path / "direct", **options))
    records = [step(), step(1, 100 * US)]
    expected = [direct(record) for record in records]
    with HtsimPersistentStepSink(config(tmp_path / "prepared", **options), max_workers=2) as sink:
        sink.prepare(records)
        assert sink.graph_schedules == []
        assert [sink(record) for record in records] == expected
        assert sink.graph_schedules == direct.graph_schedules
        assert [one.step_index for one in sink.graph_schedules] == [0, 1]


@pytest.mark.parametrize(
    ("options", "name"),
    [
        ({"dependency_cross_check": "atlahs-goal"}, "dependency_cross_check"),
        (
            {"collective_registration": "nccl-channel-registration-v1"},
            "collective_registration",
        ),
        ({"emit_packet_breakdown": True}, "emit_packet_breakdown"),
        ({"emit_bottleneck_report": True}, "emit_bottleneck_report"),
    ],
)
def test_options_that_need_one_sequence_of_artifacts_are_refused(tmp_path, options, name):
    config(tmp_path, **options)
    with pytest.raises(ValueError, match=f"does not support {name}.*TRAF-101"):
        config(tmp_path, **options, **DEPENDENCIES)


def test_peer_packets_and_a_shared_network_card_are_refused(tmp_path):
    with_peer_packets = peer_packet_config(tmp_path)
    with pytest.raises(ValueError, match="does not support peer_packet.*TRAF-101"):
        replace(with_peer_packets, **DEPENDENCIES)

    manifest = declared_manifest(tp=2, gpus_per_node=2)
    host = manifest.ranks[0].hostname
    gpus = tuple(GpuFabricPlacement(rank, f"gpu{rank}", host, "pcie", "nic") for rank in (0, 1))
    node = FabricNodePlacement(host, "serving", gpus, (NicFabricPlacement("nic", host, "net", 0),))
    one_card = {
        "placement_manifest": manifest,
        "fabric_manifest": FabricTopologyManifest(nodes=[node], goal_rank_mapping="unique-nic"),
        "goal_rank_mapping": "unique-nic",
    }
    config(tmp_path, **one_card)
    with pytest.raises(ValueError, match="does not support goal_rank_mapping.*TRAF-101"):
        config(tmp_path, **one_card, **DEPENDENCIES)


def test_independent_engines_refuse_overlapping_operations(tmp_path):
    sink = HtsimStepSink(config(tmp_path, **DEPENDENCIES))
    for admit in (
        sink.validate_deferred_mode, lambda: sink.validate_independent_composition(None)
    ):
        with pytest.raises(NotImplementedError, match="TRAF-101"):
            admit()


# One network for the whole step


def session_config(tmp_path, **options):
    return config(
        tmp_path,
        **{
            "profile": "rnic-nn",
            "num_goal_ranks": 4,
            "flow_session": FlowSessionConfig("rnic-nn", 4, 400_000_000_000, "0" * 64, 1),
            **DEPENDENCIES,
            **options,
        },
    )


def test_a_session_runs_overlapping_transfers(monkeypatch, tmp_path):
    round_ps = ObservedSession().durations
    fake_child(monkeypatch, tmp_path)
    crossing = graph(("x", 0, 8_192, ()), ("c", 3, 4, ()), ("r", 1, 8_192, (1,)), ("c", 0, 7, (0,)))
    sink = HtsimStepSink(session_config(tmp_path))

    result = sink.consume_graph(step(0, 3 * US), replace(crossing, released_at_ps=3 * US))

    [schedule], [evidence] = sink.graph_schedules, sink.session_evidence
    assert times(schedule) == {
        "0": (0, round_ps),
        "1": (0, 4 * US),
        "2": (4 * US, 4 * US + 2 * round_ps),
        "3": (round_ps, round_ps + 7 * US),
    }
    assert result.step_latency_ps == schedule.step_latency_ps == round_ps + 7 * US
    evidence.validate_result(result)
    [session] = ObservedSession.created
    assert session.closed and len(session.injections) == 6
    # the second round of the ring follows what its own first round has brought
    assert [
        (one["operation_id"], one["predecessor_sequences"]) for one in session.injections.values()
    ] == [("0", ()), ("0", ()), ("2", ()), ("2", ()), ("2", (3,)), ("2", (4,))]


def test_session_evidence_checks_what_each_artifact_waited_for(monkeypatch, tmp_path):
    fake_child(monkeypatch, tmp_path)
    captured = []

    def build(*arguments, **options):
        captured.append((arguments, options))
        return build_session_evidence(*arguments, **options)

    monkeypatch.setattr("simllm.backends.session_projection.build_session_evidence", build)
    sink = HtsimStepSink(session_config(tmp_path))
    sink.consume_graph(step(), graph(*JOINED))
    [(arguments, options)] = captured
    waits = options.pop("artifact_predecessors")
    assert waits == ((), (0,), (0,), (2,), (1, 3))
    for changed, words in (
        (waits[:4], "artifact count"),
        ((*waits[:3], (1,), waits[4]), "end of its predecessors"),
        ((*waits[:3], (), waits[4]), "end of its predecessors"),
    ):
        with pytest.raises(ValueError, match=words):
            build_session_evidence(*arguments, **options, artifact_predecessors=changed)


# Times and overlaps


def test_every_round_of_an_operation_follows_the_one_before():
    # operation 1 has three rounds, and operation 3 waits for operations 0 and 1
    assert planned_predecessors(((), (0,), (), (0, 1)), (0, 1, 4, 5, 6)) == (
        (), (0,), (1,), (2,), (), (0, 3)
    )


def test_the_chain_ends_with_the_last_artifact_the_step_waits_for():
    waits = ((), (0,), (0,), (1, 2), ())
    assert schedule_artifacts((5, 4, 4, 1, 90), waits, 4) == (
        (0, 5, 5, 9, 0), (5, 9, 9, 10, 90), (0, 1, 3)
    )
    assert schedule_artifacts((5, 4, 6, 1, 90), waits, 4)[2] == (0, 2, 3)
    assert schedule_artifacts((5, 4, 6, 1, 90), waits, 5)[2] == (4,)


@pytest.mark.parametrize(
    ("intervals", "shared"),
    [
        ((), 0),
        (((0, 5), (5, 9)), 0),
        (((0, 5), (3, 9)), 2),
        (((0, 5), (0, 5), (0, 5)), 5),
        (((0, 5), (2, 2)), 0),
        (((0, 10), (2, 4), (6, 8)), 4),
    ],
)
def test_shared_time_counts_every_moment_once(intervals, shared):
    assert shared_time_ps(intervals) == shared


def test_a_conflict_needs_time_and_a_member_in_common():
    assert first_conflict(((0, 0, 5, (0, 1)), (1, 5, 9, (0, 1)))) is None
    assert first_conflict(((0, 0, 5, (0, 1)), (1, 4, 9, (2, 3)))) is None
    assert first_conflict(((0, 0, 5, (0, 1)), (1, 3, 3, (0, 1)))) is None
    assert first_conflict(((7, 4, 9, (1, 2)), (3, 0, 5, (0, 1)))) == (3, 7, (1,))
    # the first one is still active when the third one starts
    assert first_conflict(((0, 0, 9, (0,)), (1, 1, 2, (1,)), (2, 5, 6, (0,)))) == (0, 2, (0,))
