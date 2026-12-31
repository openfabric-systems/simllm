"""Declared collective forms (TRAF-6, TRAF-40) and the collective trace (TRAF-5).

The expected collectives and times are the frozen ones of
``examples/declared_collective_forms_v1``. No test starts the network
simulator: :func:`end_times` executes the rendered text with the closed form of
a message that has its links to itself, and fails when two messages would
share one.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from functools import cache
from importlib import import_module
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest

import simllm.backends.step_sink as step_sink_module
from simllm.adapters.vllm.executor import SEQUENCE_PARALLELISM_BY_ARCHITECTURE
from simllm.adapters.vllm_standin import StandinEngine, small_llama, standin_config, standin_vllm
from simllm.backends import (
    DeviceRuntimeStepSink,
    HtsimStepSink,
    HtsimStepSinkConfig,
    ObservedStepLowerer,
    SerialStepLowerer,
    SerialStepLowererConfig,
    render_step_records_goal,
)
from simllm.backends.rail_topology import HtsimClosProjection
from simllm.calibration.graph_identity import GraphIdentityError, execution_graph_template_record
from simllm.compute import ComputeProvider, DurationEstimate, ModelDims
from simllm.core import (
    CoarseDeviceRuntime,
    CollectiveWork,
    ExecutionGraph,
    ExecutionObservations,
    ExecutionOperation,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    VirtualClock,
    execution_graph_from_json,
    execution_graph_to_json,
)
from simllm.core.authority import work_completed_bytes
from simllm.goal import GoalTrace
from simllm.placement import declared_manifest
from simllm.traffic import (
    B200_NCCL_2_27_LOCAL_PROFILE,
    NCCL_CHANNEL_REGISTRATION_MODEL,
    SUCCESSOR_H200_COLLECTIVE_COMPLETION_ID,
    CollectiveTraceRecord,
    ExpertExchange,
    MoeActivationPrecision,
    SequenceParallelism,
    StepCollectiveForm,
    collective_communicator_id,
    critical_collective_endpoint_bytes,
    gathering_step_collectives,
    plan_execution_graph_collectives,
    project_execution_graph_goal,
    read_collective_trace,
    render_collective_plan,
    render_collective_trace,
    render_step_goal,
    serial_step_collectives,
    step_moe_alltoalls,
    step_tp_allreduces,
    step_trace_records,
    write_collective_trace,
)
from simllm.traffic.collective_plan import (
    collective_tag_count,
    render_collective,
    ring_slice_bytes,
)
from simllm.traffic.patterns import ring_passes

EXPECTED = json.loads(
    (
        Path(__file__).parents[1] / "examples/declared_collective_forms_v1/expectations.json"
    ).read_text(encoding="utf-8")
)
WORKLOAD = EXPECTED["workload"]
ADAPTER = EXPECTED["vllm_adapter"]
LAYERS = WORKLOAD["num_layers"]
CALC_NS = WORKLOAD["layer_calc_ns"]

DENSE = ModelDims(
    num_layers=LAYERS,
    hidden_size=WORKLOAD["hidden_size"],
    intermediate_size=16384,
    num_heads=32,
    num_kv_heads=8,
    head_size=128,
    vocab_size=32000,
    dtype_bytes=WORKLOAD["dtype_bytes"],
)
EXPERTS = replace(
    DENSE,
    num_experts=WORKLOAD["num_experts"],
    top_k=WORKLOAD["top_k"],
    moe_intermediate_size=2048,
    local_num_experts=8,
)

NORMS = StepCollectiveForm(sequence_parallelism=SequenceParallelism.NORM_REGION)
GATHER = StepCollectiveForm(ExpertExchange.ALL_GATHER)
ALL_TO_ALL = StepCollectiveForm(ExpertExchange.ALL_TO_ALL)
REDUCTION = StepCollectiveForm(ExpertExchange.TENSOR_REDUCTION)


class FixedProvider(ComputeProvider):
    """The frozen computation of a step, whatever the kernel."""

    def estimate(self, kernel, gpu):
        return DurationEstimate(LAYERS * CALC_NS * 1000, bound="measured")


def step(tokens=WORKLOAD["tokens_per_engine"], index=0, at=0):
    request = ScheduledRequest("r", RequestPhase.PREFILL, tokens, context_length=tokens)
    return StepRecord(index, at, [request], num_sampled=1, sampled_request_ids=["r"])


def cell_name(cell):
    kind = cell.get("sequence_parallelism", cell.get("tokens"))
    return f"tp{cell['tp']}-dp{cell['dp']}-{kind}" if "dp" in cell else f"tp{cell['tp']}-{kind}"


def groups_of(cell):
    """The tensor-parallel ranks of engine 0 and the expert group."""

    return tuple(range(cell["tp"])), tuple(range(cell["tp"] * cell["dp"]))


def form_of(cell):
    return StepCollectiveForm(ExpertExchange.ALL_GATHER, cell["sequence_parallelism"])


def lowerer_config(cell, **options):
    tp_ranks, ep_ranks = groups_of(cell)
    return SerialStepLowererConfig(
        dims=EXPERTS,
        tp_ranks=tp_ranks,
        ep_ranks=ep_ranks,
        provider=FixedProvider(),
        **{"collective_form": form_of(cell), **options},
    )


def sink_config(folder, tp_ranks, ep_ranks=None, *, gbps=400, dims=EXPERTS, **options):
    return HtsimStepSinkConfig(
        dims=dims,
        tp_ranks=tp_ranks,
        ep_ranks=ep_ranks,
        provider=FixedProvider(),
        linkspeed_bps=gbps * 10**9,
        workdir=folder,
        **{"profile": "rnic-nn-fluid", **options},
    )


FORMS = pytest.mark.parametrize("cell", EXPECTED["all_gather_forms"], ids=cell_name)


def wire_ps(size, gbps, profile):
    """How long a message keeps a link busy."""

    per_byte = 8000 // gbps
    if profile == "rnic-nn-fluid":
        return size * per_byte
    packets, rest = divmod(size, WORKLOAD["payload_mtu_bytes"])
    assert rest == 0
    return packets * WORKLOAD["wire_packet_bytes"] * per_byte


def message_ps(size, gbps, profile):
    # a packet network stores the first packet once on the way
    first = (
        0 if profile == "rnic-nn-fluid" else wire_ps(WORKLOAD["payload_mtu_bytes"], gbps, profile)
    )
    return WORKLOAD["propagation_ps"] + first + wire_ps(size, gbps, profile)


OPERATION = re.compile(
    r"(\w+): (calc|send|recv) (\d+)b?(?: (?:to|from) (\d+) tag (\d+))?(?: cpu \d+)?"
)


def end_times(goal, gbps=400, profile="rnic-nn-fluid"):
    """When every message of a GOAL text ends, by source, destination and tag."""

    operations = {}
    waits = {}
    rank = -1
    for line in goal.splitlines():
        if line.startswith("rank "):
            rank = int(line.split()[1])
        elif match := OPERATION.fullmatch(line):
            label, kind, size, peer, tag = match.groups()
            operations[label] = (rank, kind, int(size), int(peer or 0), int(tag or 0))
        elif " requires " in line:
            label, predecessor = line.split(" requires ")
            waits.setdefault(label, []).append(predecessor)
    sends = {
        (rank, peer, tag): label
        for label, (rank, kind, _, peer, tag) in operations.items()
        if kind == "send"
    }

    @cache
    def start(label):
        return max(map(end, waits.get(label, ())), default=0)

    @cache
    def end(label):
        rank, kind, size, peer, tag = operations[label]
        if kind == "calc":
            return start(label) + 1000 * size
        if kind == "send":
            return start(label) + message_ps(size, gbps, profile)
        return max(start(label), end(sends[peer, rank, tag]))

    for side in (0, 1):
        links = {}
        for name, label in sends.items():
            links.setdefault(name[side], []).append(
                (start(label), wire_ps(operations[label][2], gbps, profile))
            )
        for transfers in links.values():
            for (first, busy), (second, _) in pairwise(sorted(transfers)):
                assert first + busy <= second, "two messages share a link"
    return {name: end(label) for name, label in sends.items()}


@pytest.fixture
def closed_form_network(monkeypatch):
    """Answers the simulator runs of a sink; lists the GOAL texts it got."""

    texts = []

    def run(config):
        texts.append(Path(config.goal_bin).read_text(encoding="utf-8"))
        end = max(end_times(texts[-1], config.linkspeed_bps // 10**9, config.profile).values())
        return SimpleNamespace(job_completion_time_ps=lambda: end, flows=[], quiescent=True)

    monkeypatch.setattr(step_sink_module, "to_binary", lambda path: path)
    monkeypatch.setattr(step_sink_module, "run_htsim_rnic", run)
    return texts


def message_rows(messages):
    return [
        (
            message.operation_id,
            message.source_rank,
            message.destination_rank,
            message.payload_bytes,
            message.tag,
        )
        for message in messages
    ]


# The all-gather exchange and its two kinds of sequence parallelism


@FORMS
def test_a_step_lists_the_frozen_collectives(cell):
    listed = gathering_step_collectives(step(), EXPERTS, *groups_of(cell), form_of(cell))

    def rows(layer, before_compute):
        return [
            {
                "name": item.name,
                "collective": item.work.collective,
                "groups": [list(group) for group in item.work.groups],
                "rounds": collective_tag_count(item.work),
                "bytes_per_round_and_rank": ring_slice_bytes(item.work),
            }
            for item in listed
            if (item.layer, item.before_compute) == (layer, before_compute)
        ]

    for layer in range(LAYERS):
        assert rows(layer, True) == (cell["before_each_layer_but_the_first"] if layer else [])
        assert rows(layer, False) == cell["after_each_layer"] + (
            cell["after_the_last_layer"] if layer == LAYERS - 1 else []
        )


@FORMS
def test_the_direct_render_and_the_graph_send_the_same_messages(cell):
    tp_ranks, ep_ranks = groups_of(cell)
    trace = render_step_goal(
        step(), EXPERTS, tp_ranks, CALC_NS, ep_ranks=ep_ranks, collective_form=form_of(cell)
    )
    assert len(trace.messages) == cell["messages"]
    assert sum(message.payload_bytes for message in trace.messages) == cell["payload_bytes"]
    for gbps in WORKLOAD["rates_gbps"]:
        for profile in WORKLOAD["profiles"]:
            last = max(end_times(trace.render(), gbps, profile).values())
            assert last == cell["completed_ps"][str(gbps)][profile]

    # each member of a group sends to the next one, once in every round
    rounds = {}
    for name, source, destination, _, tag in message_rows(trace.messages):
        rounds.setdefault((name, tag), []).append((source, destination))
    works = {
        f"step-0:layer-{item.layer}:{item.name}": item.work
        for item in gathering_step_collectives(step(), EXPERTS, tp_ranks, ep_ranks, form_of(cell))
    }
    for (name, _), pairs in rounds.items():
        assert sorted(pairs) == sorted(
            (rank, group[(index + 1) % len(group)])
            for group in works[name].groups
            for index, rank in enumerate(group)
        )

    graph = SerialStepLowerer(lowerer_config(cell)).lower(step())
    assert execution_graph_from_json(execution_graph_to_json(graph)) == graph
    projected = [
        row
        for artifact in project_execution_graph_goal(graph).artifacts
        for row in message_rows(artifact.trace.messages)
    ]
    assert sorted(projected) == sorted(message_rows(trace.messages))


@FORMS
def test_the_sink_reports_the_frozen_times(cell, tmp_path, closed_form_network):
    tp_ranks, ep_ranks = groups_of(cell)

    def run(name, **options):
        sink = HtsimStepSink(
            sink_config(
                tmp_path / name, tp_ranks, ep_ranks, collective_form=form_of(cell), **options
            )
        )
        sink(step())
        assert sink.outcomes[-1].routing_mode == "all-gather"
        return sink.outcomes[-1].makespan_ps, sink.locality_outcomes

    for profile, completed in cell["completed_ps"]["400"].items():
        assert run(profile, profile=profile)[0] == completed

    def placed(gpus_per_node):
        return declared_manifest(tp=cell["tp"], dp=cell["dp"], gpus_per_node=gpus_per_node)

    makespan, _ = run("one-gpu-per-node", placement_manifest=placed(1))
    assert makespan == cell["completed_ps"]["400"]["rnic-nn-fluid"]
    if blocks := cell.get("blocks_on_nodes"):
        for gbps, completed in blocks["completed_ps"].items():
            makespan, localities = run(
                f"blocks-{gbps}", gbps=int(gbps), placement_manifest=placed(blocks["gpus_per_node"])
            )
            assert makespan == completed
            assert localities[-1].fabric_directed_bytes == blocks["fabric_bytes"]
            assert localities[-1].nvlink_directed_bytes == blocks["local_bytes"]


def test_a_later_engine_uses_its_own_block():
    collectives = gathering_step_collectives(step(), EXPERTS, (2, 3), range(4), GATHER)
    assert [item.work.groups for item in collectives[:3]] == [
        ((0, 1), (2, 3)),
        ((0, 2), (1, 3)),
        ((0, 2), (1, 3)),
    ]


@pytest.mark.parametrize("kind", ["expert-block", "decoder-layer"])
def test_the_ranks_of_an_engine_share_its_tokens_rounded_up(kind):
    form = replace(GATHER, sequence_parallelism=kind)

    def shares(tokens):
        items = gathering_step_collectives(step(tokens), EXPERTS, (0, 1), range(4), form)
        return [item.work.payload_bytes for item in items if item.work.collective != "all-reduce"]

    assert shares(4) != shares(5) == shares(6)


def test_the_bytes_of_a_dispatched_token_follow_the_declaration():
    def dispatched(form, precision=None):
        items = gathering_step_collectives(step(10), EXPERTS, (0,), (0, 1), form, precision)
        return [item.work.payload_bytes for item in items[:2]]

    vector = WORKLOAD["hidden_size"]
    assert dispatched(GATHER) == [10 * (2 * vector + 64), 10 * 2 * vector]
    assert dispatched(GATHER, MoeActivationPrecision(1, 2)) == [
        10 * (vector + 64),
        10 * 2 * vector,
    ]
    assert dispatched(replace(GATHER, routing_bytes_per_token=0)) == [10 * 2 * vector] * 2


def test_a_step_without_tokens_has_no_collectives():
    assert gathering_step_collectives(StepRecord(0, 0), EXPERTS, (0,), (0, 1), GATHER) == []


# The norm region


@pytest.mark.parametrize("cell", EXPECTED["norm_region"], ids=cell_name)
def test_the_norm_region_pads_the_tokens_and_changes_nothing_else(cell):
    tp_ranks = tuple(range(cell["tp"]))
    trace = render_step_goal(step(cell["tokens"]), DENSE, tp_ranks, CALC_NS, collective_form=NORMS)
    reduced = render_step_goal(step(cell["tokens"]), DENSE, tp_ranks, CALC_NS)
    assert {message.payload_bytes for message in trace.messages} == {
        cell["bytes_per_round_and_rank"]
    }
    assert len(trace.messages) == cell["messages"]
    for gbps, completed in cell["completed_ps"].items():
        for profile, expected in completed.items():
            assert max(end_times(trace.render(), int(gbps), profile).values()) == expected
    # a ring all-reduce already is a reduce-scatter and an all-gather
    whole = cell["tokens"] == cell["padded_tokens"]
    assert (trace.render() == reduced.render()) is whole


def test_the_norm_region_splits_every_reduction_of_the_graph(tmp_path, closed_form_network):
    cell = next(
        cell for cell in EXPECTED["norm_region"] if (cell["tp"], cell["tokens"]) == (4, 515)
    )
    config = sink_config(tmp_path, range(4), dims=DENSE, collective_form=NORMS)
    sink = HtsimStepSink(config)
    sink(step(cell["tokens"]))
    assert sink.outcomes[-1].makespan_ps == cell["completed_ps"]["400"]["rnic-nn-fluid"]
    assert sink.outcomes[-1].routing_mode == "none"
    graph = SerialStepLowerer(
        SerialStepLowererConfig(DENSE, range(4), collective_form=NORMS)
    ).lower(step(cell["tokens"]))
    assert [
        operation.operation_id.split(":", 2)[2]
        for operation in graph.operations
        if isinstance(operation.work, CollectiveWork) and ":layer-1:" in operation.operation_id
    ] == [
        "tp-attention-reduce-scatter",
        "tp-attention-all-gather",
        "tp-mlp-reduce-scatter",
        "tp-mlp-all-gather",
    ]


@pytest.mark.parametrize("width", [2, 4])
@pytest.mark.parametrize("form", [GATHER, ALL_TO_ALL], ids=lambda form: form.expert_exchange.value)
def test_the_norm_region_keeps_the_bytes_beside_an_expert_exchange(width, form):
    def render(form):
        return render_step_goal(
            step(),
            EXPERTS,
            range(width),
            CALC_NS,
            ep_ranks=range(2 * width),
            collective_form=form,
        ).render()

    split = replace(form, sequence_parallelism=SequenceParallelism.NORM_REGION)
    assert render(split) == render(form)


# Declaring what was inferred before


@pytest.mark.parametrize(
    ("form", "declared", "inferred"),
    [
        (ALL_TO_ALL, (0, 1, 2, 3), (0, 1, 2, 3)),
        (REDUCTION, (0, 1), None),
        (REDUCTION, (1, 0), None),
        (REDUCTION, None, None),
    ],
)
def test_a_declaration_of_the_old_forms_changes_nothing(form, declared, inferred):
    def outputs(ep_ranks, collective_form):
        config = SerialStepLowererConfig(
            EXPERTS, (0, 1), ep_ranks=ep_ranks, collective_form=collective_form
        )
        return (
            render_step_goal(
                step(),
                EXPERTS,
                (0, 1),
                CALC_NS,
                ep_ranks=ep_ranks,
                collective_form=collective_form,
            ).render(),
            execution_graph_to_json(SerialStepLowerer(config).lower(step())),
            render_step_records_goal([step()], config).trace.render(),
        )

    assert outputs(declared, form) == outputs(inferred, None)


def test_the_old_forms_keep_their_other_inputs():
    def render(form):
        return render_step_goal(
            step(),
            EXPERTS,
            (0, 1),
            CALC_NS,
            ep_ranks=range(4),
            uniform_tokens_per_rank=WORKLOAD["tokens_per_engine"],
            collective_form=form,
        ).render()

    assert render(ALL_TO_ALL) == render(None)


def test_a_dense_step_may_declare_that_it_has_no_exchange():
    plain = render_step_goal(step(), DENSE, (0, 1), CALC_NS)
    declared = render_step_goal(
        step(), DENSE, (0, 1), CALC_NS, collective_form=StepCollectiveForm()
    )
    assert declared.render() == plain.render()


def test_naive_expert_parallelism_can_charge_each_rank_its_own_experts():
    config = SerialStepLowererConfig(
        EXPERTS,
        (0, 1),
        ep_ranks=(0, 1),
        collective_form=REDUCTION,
        local_experts_by_rank={0: 48, 1: 16},
    )
    graph = SerialStepLowerer(config).lower(step())
    durations = {
        operation.rank: operation.work.nominal_duration_ps
        for operation in graph.operations
        if operation.operation_id.endswith(":compute")
    }
    alone = {
        rank: SerialStepLowerer(
            SerialStepLowererConfig(replace(EXPERTS, local_num_experts=count), (0, 1))
        ).timing(step())
        for rank, count in ((0, 48), (1, 16))
    }
    assert durations == {rank: timing.layer_calc_ns[-1] * 1000 for rank, timing in alone.items()}
    assert durations[0] > durations[1]
    assert not any(
        operation.work.collective == "all-to-allv"
        for operation in graph.operations
        if isinstance(operation.work, CollectiveWork)
    )


# Refusals


def entry_points(tmp_path, dims, tp_ranks, ep_ranks, form):
    return (
        lambda: render_step_goal(
            step(), dims, tp_ranks, CALC_NS, ep_ranks=ep_ranks, collective_form=form
        ),
        lambda: SerialStepLowererConfig(dims, tp_ranks, ep_ranks=ep_ranks, collective_form=form),
        lambda: sink_config(tmp_path, tp_ranks, ep_ranks, dims=dims, collective_form=form),
    )


@pytest.mark.parametrize(
    ("dims", "tp_ranks", "ep_ranks", "form", "message"),
    [
        (EXPERTS, (0, 1), None, StepCollectiveForm(), "needs an expert exchange"),
        (EXPERTS, (0, 1), None, NORMS, "needs an expert exchange"),
        (DENSE, (0, 1), None, REDUCTION, "dense model"),
        (DENSE, (0, 1), (0, 1, 2, 3), ALL_TO_ALL, "dense model"),
        (EXPERTS, (0, 1), (0, 1, 2, 3), REDUCTION, "contradicts a reduction"),
        (EXPERTS, (0, 1), None, ALL_TO_ALL, "needs an expert group"),
        (EXPERTS, (0, 1), None, GATHER, "at least two engines"),
        (EXPERTS, (0, 1), (0, 1), GATHER, "at least two engines"),
        (EXPERTS, (0, 1), (0, 1, 2), GATHER, "whole tensor-parallel blocks"),
        (EXPERTS, (1, 2), (0, 1, 2, 3), GATHER, "whole tensor-parallel blocks"),
        (EXPERTS, (0, 1), (0, 2, 1, 3), GATHER, "whole tensor-parallel blocks"),
        (
            EXPERTS,
            (0,),
            (0, 1),
            replace(GATHER, sequence_parallelism="expert-block"),
            "group of two ranks",
        ),
        (DENSE, (0,), None, NORMS, "group of two ranks"),
    ],
)
def test_a_form_that_contradicts_the_step_is_refused(
    tmp_path, dims, tp_ranks, ep_ranks, form, message
):
    for entry_point in entry_points(tmp_path, dims, tp_ranks, ep_ranks, form):
        with pytest.raises(ValueError, match=message):
            entry_point()


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"sequence_parallelism": "expert-block"}, "TRAF-96"),
        ({"expert_exchange": "all-to-all", "sequence_parallelism": "decoder-layer"}, "TRAF-96"),
        ({"routing_bytes_per_token": 8}, "all-gather exchange"),
        ({"expert_exchange": "all-to-all", "routing_bytes_per_token": 8}, "all-gather exchange"),
        (
            {"expert_exchange": "all-gather-reduce-scatter", "routing_bytes_per_token": -1},
            "nonnegative",
        ),
        (
            {"expert_exchange": "all-gather-reduce-scatter", "routing_bytes_per_token": True},
            "nonnegative",
        ),
        ({"expert_exchange": "broadcast"}, "broadcast"),
        ({"sequence_parallelism": "attention"}, "attention"),
    ],
)
def test_a_form_that_no_step_has_is_refused(fields, message):
    with pytest.raises(ValueError, match=message):
        StepCollectiveForm(**fields)


def test_inputs_that_a_step_with_gathers_does_not_model_are_refused():
    split = SimpleNamespace(resolve_for_step=lambda *_: None)
    render = {
        "routed_supply": object(),
        "uniform_tokens_per_rank": 512,
        "moe_layer_split": split,
    }
    for name, value in render.items():
        with pytest.raises(ValueError, match=f"{name} is not modeled .*TRAF-96"):
            render_step_goal(
                step(),
                EXPERTS,
                (0, 1),
                CALC_NS,
                ep_ranks=range(4),
                collective_form=GATHER,
                **{name: value},
            )

    cell = EXPECTED["all_gather_forms"][3]
    for name, options in {
        "uniform_tokens_per_rank": {"uniform_tokens_per_rank": 512},
        "a_graph_without_its_collective_plan": {"attach_collective_plan": False},
    }.items():
        with pytest.raises(ValueError, match=f"{name} is not modeled .*TRAF-96"):
            lowerer_config(cell, **options)
    with pytest.raises(ValueError, match="an_observed_schedule is not modeled"):
        ObservedStepLowerer(lowerer_config(cell)).lower(step(), ExecutionObservations())


def test_a_sink_with_calibrated_or_packet_level_costs_refuses_gathers(tmp_path):
    from test_mixed_tp_ep_step_back44 import _placement, _two_node_peer_config

    one_node = declared_manifest(tp=2, dp=2)
    for name, options in {
        "collective_latency_profile": {
            "collective_latency_profile": B200_NCCL_2_27_LOCAL_PROFILE,
            "placement_manifest": one_node,
        },
        "collective_floor_calibration": {
            "collective_floor_authority": SUCCESSOR_H200_COLLECTIVE_COMPLETION_ID,
            "collective_floor_dtype": "half",
            "placement_manifest": one_node,
        },
        "collective_registration": {"collective_registration": NCCL_CHANNEL_REGISTRATION_MODEL},
        "peer_packet": {
            "peer_packet": _two_node_peer_config(),
            "placement_manifest": _placement(("a", "a", "b", "b")),
        },
    }.items():
        sink_config(tmp_path, (0, 1), (0, 1, 2, 3), **options)
        with pytest.raises(ValueError, match=f"^{name} is not modeled .*TRAF-96"):
            sink_config(tmp_path, (0, 1), (0, 1, 2, 3), collective_form=GATHER, **options)


# Rings of several groups at once


GROUPS = ((0, 3), (4, 1))


def ring_work(collective, groups=GROUPS, payload=4096):
    return CollectiveWork(
        collective=collective,
        ranks=tuple(rank for group in groups for rank in group),
        payload_bytes=payload,
        algorithm_hint="ring",
        rank_groups=groups if len(groups) > 1 else (),
    )


def one_collective(work, **fields):
    operation = ExecutionOperation("a", work.ranks[0], "q", work)
    return ExecutionGraph("e", 0, 0, (operation,), ("a",), **fields)


@pytest.mark.parametrize("groups", [GROUPS, ((2, 0, 1),)])
@pytest.mark.parametrize("collective", ["all-reduce", "all-gather", "reduce-scatter"])
def test_a_plan_renders_the_rings_that_the_work_describes(collective, groups):
    work = ring_work(collective, groups)
    graph = plan_execution_graph_collectives(one_collective(work))
    assert execution_graph_from_json(execution_graph_to_json(graph)) == graph
    (plan,) = graph.collective_plans
    planned, direct = GoalTrace(5), GoalTrace(5)
    tag = plan.rounds[0].tag
    ends = render_collective_plan(planned, plan)
    assert render_collective(direct, work, tag, operation_id="a") == ends
    assert planned.render() == direct.render()
    assert set(ends) == set(work.ranks)
    width = len(groups[0])
    passes = 2 if collective == "all-reduce" else 1
    assert [round_.tag for round_ in plan.rounds] == list(range(tag, tag + passes * (width - 1)))
    size = 4096 // width if collective == "all-reduce" else 4096
    assert {extent.payload_bytes for extent in plan.extents} == {size}
    assert len(plan.extents) == len(work.ranks) * len(plan.rounds)


def test_the_groups_belong_to_the_identity_of_a_plan():
    def planned(groups):
        return plan_execution_graph_collectives(one_collective(ring_work("all-gather", groups)))

    grouped, whole = planned(GROUPS), planned(((0, 3, 4, 1),))
    regrouped = planned(((0, 3), (1, 4)))
    digests = {graph.collective_plans[0].integrity_sha256 for graph in (grouped, whole, regrouped)}
    assert len(digests) == 3
    # a graph without groups keeps the bytes it had before they existed
    assert "rank_groups" not in json.dumps(execution_graph_to_json(whole))
    swapped = replace(
        grouped,
        collective_plans=(replace(grouped.collective_plans[0], rank_groups=((0, 4), (3, 1))),),
    )
    with pytest.raises(ValueError, match="rank_groups disagrees with semantic work"):
        execution_graph_to_json(swapped)
    merged = replace(
        grouped, collective_plans=(replace(grouped.collective_plans[0], rank_groups=()),)
    )
    with pytest.raises(ValueError, match="rank_groups disagrees with semantic work"):
        execution_graph_to_json(merged)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"rank_groups": ((0, 3, 4, 1),)}, "single group"),
        ({"rank_groups": ((0, 3, 4), (1,))}, "same size"),
        ({"rank_groups": ((4, 1), (0, 3))}, "in their order"),
        ({"rank_groups": [(0, 3), (4, 1)]}, "tuple"),
        ({"rank_groups": ([0, 3], [4, 1])}, "tuple"),
        ({"collective": "broadcast"}, "groups are defined"),
        ({"algorithm_hint": "tree"}, "groups are defined"),
        ({"collective": "all-to-allv", "algorithm_hint": "pairwise"}, "groups are defined"),
    ],
)
def test_malformed_groups_are_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        execution_graph_to_json(one_collective(replace(ring_work("all-gather"), **changes)))


@pytest.mark.parametrize(
    ("groups", "message"),
    [([[0, 1], [2]], "same size"), ([[0], [1]], "same size"), ([[0, 1], [1, 2]], "share a rank")],
)
def test_rings_need_equal_and_disjoint_groups(groups, message):
    with pytest.raises(ValueError, match=message):
        ring_passes(GoalTrace(3), groups, 8, 0, 1)


@pytest.mark.parametrize("collective", ["all-reduce", "all-gather", "reduce-scatter"])
def test_a_graph_without_a_plan_cannot_hold_groups_or_gathers(collective):
    graph = one_collective(ring_work(collective))
    with pytest.raises(ValueError, match="needs its collective plan"):
        CoarseDeviceRuntime().execute(graph)
    with pytest.raises(ValueError, match="needs its collective plan"):
        project_execution_graph_goal(graph)


def test_calibrated_costs_know_one_group_only():
    work = ring_work("all-reduce")
    for cost in (critical_collective_endpoint_bytes, collective_communicator_id):
        cost(replace(work, rank_groups=()))
        with pytest.raises(ValueError, match="several groups at once.*TRAF-96"):
            cost(work)


def test_the_accounts_of_a_graph_count_every_group():
    (operation,) = one_collective(ring_work("all-gather")).operations
    assert work_completed_bytes(operation) == 2 * 4096
    sink = device_sink((0, 1, 2, 3), GATHER, emit_bottleneck_report=True)
    sink(step(), None)
    classes = sink.bottleneck_reports[-1].step.classes
    # every group of the step has two members
    assert {item.participant_width for item in classes if "collective" in item.class_name} == {2}


def test_the_frozen_graph_template_refuses_groups():
    graph = SerialStepLowerer(lowerer_config(EXPECTED["all_gather_forms"][3])).lower(step())
    with pytest.raises(GraphIdentityError, match="several groups at once"):
        execution_graph_template_record(graph)


def test_the_clos_projection_renames_the_ranks_of_every_group():
    graph = SerialStepLowerer(lowerer_config(EXPECTED["all_gather_forms"][3])).lower(step())
    slots = tuple(reversed(range(64)))
    projected = HtsimClosProjection("", slots).project_graph(graph)
    for before, after in zip(graph.operations, projected.operations, strict=True):
        if isinstance(before.work, CollectiveWork):
            assert after.work.groups == tuple(
                tuple(slots[rank] for rank in group) for group in before.work.groups
            )


# The sinks


def device_sink(ep_ranks=None, form=None, *, tp_ranks=(0, 1), **options):
    sink = DeviceRuntimeStepSink(
        SerialStepLowererConfig(
            EXPERTS, tp_ranks, ep_ranks=ep_ranks, provider=FixedProvider(), collective_form=form
        ),
        **options,
    )
    sink.bind_clock(VirtualClock())
    return sink


@FORMS
def test_the_device_runtime_runs_the_rounds_of_a_form(cell):
    tp_ranks, ep_ranks = groups_of(cell)
    sink = device_sink(tp_ranks=tp_ranks)
    sink.bind_expert_exchange(ep_ranks, form_of(cell))
    result = sink(step(), None)
    collectives = gathering_step_collectives(step(), EXPERTS, tp_ranks, ep_ranks, form_of(cell))
    # eight GPUs share a node, whose links carry 112.5 bytes per nanosecond
    rounds_ps = sum(
        collective_tag_count(item.work) * -(-ring_slice_bytes(item.work) * 80 // 9)
        for item in collectives
    )
    assert result.step_latency_ps == LAYERS * CALC_NS * 1000 + rounds_ps


def test_a_sink_adopts_one_form_before_its_first_step(tmp_path, closed_form_network):
    def network_sink(ep_ranks=None, form=None):
        return HtsimStepSink(sink_config(tmp_path, (0, 1), ep_ranks, collective_form=form))

    group = (0, 1, 2, 3)
    block = replace(GATHER, sequence_parallelism="expert-block")
    for build, config_of in (
        (network_sink, lambda sink: sink.config),
        (device_sink, lambda sink: sink.lowerer.config),
    ):
        for sink in (build(), build(group)):
            sink.bind_expert_exchange(list(group), GATHER)
            config = config_of(sink)
            assert (config.ep_ranks, config.collective_form) == (group, GATHER)
            sink.bind_expert_exchange(group, GATHER)
            assert config_of(sink) is config
            for other in ((group, block), ((0, 1, 4, 5), GATHER)):
                with pytest.raises(RuntimeError, match="disagrees with the adapter-derived"):
                    sink.bind_expert_exchange(*other)
            # a group alone means the all-to-all
            with pytest.raises(RuntimeError, match="reducing all-to-all"):
                sink.bind_expert_group(group)
        with pytest.raises(TypeError, match="StepCollectiveForm"):
            build().bind_expert_exchange(group, "all-gather-reduce-scatter")
        declared = build(group, ALL_TO_ALL)
        declared.bind_expert_group(group)
        assert config_of(declared).collective_form == ALL_TO_ALL

        started = build()
        started(*((step(), None) if build is device_sink else (step(),)))
        with pytest.raises(RuntimeError, match="after step execution"):
            started.bind_expert_exchange(group, GATHER)


def test_a_run_of_steps_becomes_one_trace_with_the_form():
    cell = EXPECTED["all_gather_forms"][5]
    config = lowerer_config(cell)
    records = [step(), step(1, index=1, at=5_000_000_000)]
    goal = render_step_records_goal(records, config)
    first, second = goal.blocks
    alone = render_step_goal(
        step(),
        EXPERTS,
        config.tp_ranks,
        CALC_NS,
        ep_ranks=config.ep_ranks,
        collective_form=config.collective_form,
    )
    assert goal.trace.num_ranks == 4
    assert first.message_count == len(alone.messages) == second.message_count
    ends = end_times(goal.trace.render())
    assert (
        max(end for (_, _, tag), end in ends.items() if tag <= first.last_tag)
        == cell["completed_ps"]["400"]["rnic-nn-fluid"]
    )


# The collective trace (TRAF-5)


TRACE = EXPECTED["collective_trace"]


def trace_records():
    return [CollectiveTraceRecord.from_json(row) for row in TRACE["records"]]


def test_the_records_of_a_trace_complete_at_the_frozen_times():
    # record 4 is the all-to-all, whose messages share their links
    records = [record for index, record in enumerate(trace_records()) if index != 4]
    for gbps, completed in TRACE["completed_ps"].items():
        joined = render_collective_trace(records)
        assert joined.trace.num_ranks == TRACE["num_ranks"]
        ends = end_times(joined.trace.render(), int(gbps))
        assert [
            max(
                end
                for (_, _, tag), end in ends.items()
                if segment.first_tag <= tag <= segment.last_tag
            )
            for segment in joined.segments
        ] == [end for index, end in enumerate(completed) if index != 4]


def test_the_all_to_all_of_a_trace_follows_its_table():
    record = trace_records()[4]
    trace = render_collective_trace([record], num_goal_ranks=10).trace
    assert trace.num_ranks == 10
    assert {
        (message.source_rank, message.destination_rank): message.payload_bytes
        for message in trace.messages
    } == {
        (source, destination): count * 8192
        for source, row in zip(record.group_global_ranks, record.send_counts, strict=True)
        for destination, count in zip(record.group_global_ranks, row, strict=True)
        if source != destination
    }
    # the diagonal stays where it is
    kept = [list(row) for row in record.send_counts]
    for index, row in enumerate(kept):
        row[index] += 9
    assert replace(record, send_counts=kept).work == record.work


def test_a_trace_survives_the_file(tmp_path):
    path = write_collective_trace(trace_records(), tmp_path / "new" / "trace.jsonl")
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == (
        TRACE["records"]
    )
    again = read_collective_trace(path)
    assert again == trace_records()
    assert write_collective_trace(again, tmp_path / "again").read_bytes() == path.read_bytes()
    assert b"\r" not in path.read_bytes()


GATHER_RECORD = TRACE["records"][2]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"schema": "simllm-collective-trace-v2"}, "schema must be"),
        ({"schema": None}, "schema must be"),
        ({"op": "BROADCAST"}, "not a collective trace operation"),
        ({"hidden_size": None}, "missing fields .'hidden_size'"),
        ({"bytes": 1}, "unknown fields .'bytes'"),
        ({"group_global_ranks": [0, 1, 1, 3]}, "repeats a rank"),
        ({"group_global_ranks": [0], "send_counts": [1]}, "group of 1 ranks"),
        ({"op": "SEND_RECV", "send_counts": [1]}, "group of 4 ranks"),
        ({"op": "ALL_TO_ALLV", "send_counts": [[0, 1], [1, 0]]}, "4 by 4 table"),
        ({"op": "ALL_TO_ALLV", "send_counts": [[1, 0, 0, 0]] * 4}, None),
        ({"send_counts": [128]}, "one count for each of its 4 ranks"),
        ({"send_counts": [128, 128, 128, 64]}, "TRAF-95"),
        ({"op": "REDUCE_SCATTER", "send_counts": [1, 2, 3, 4]}, "TRAF-95"),
        ({"op": "ALL_REDUCE"}, "one count"),
        ({"send_counts": [128, 128, 128, 0]}, "at least 1"),
        ({"send_counts": [128, 128, 128, 128.0]}, "at least 1"),
        ({"send_counts": "1234"}, "must be a list"),
        ({"layer": -1}, "layer must be"),
        ({"element_bytes": 0}, "element_bytes must be"),
        ({"release_time_ns": True}, "release_time_ns must be"),
        ({"group_type": ""}, "group_type must be"),
        ({"routing_bytes": -1}, "routing_bytes must be"),
    ],
)
def test_a_malformed_record_is_refused_with_its_line(tmp_path, changes, message):
    row = {**GATHER_RECORD, **changes}
    row = {name: value for name, value in row.items() if value is not None}
    path = tmp_path / "trace.jsonl"
    path.write_text(f"{json.dumps(GATHER_RECORD)}\n\n{json.dumps(row)}\n", encoding="utf-8")
    if message is None:
        assert len(read_collective_trace(path)) == 2
        return
    with pytest.raises(ValueError, match=f"trace.jsonl:3: .*{message}"):
        read_collective_trace(path)


def test_an_all_to_all_that_moves_nothing_is_refused():
    row = {**TRACE["records"][4], "send_counts": [[7, 0, 0, 0]] + [[0, 0, 0, 0]] * 3}
    with pytest.raises(ValueError, match="move nothing between ranks"):
        CollectiveTraceRecord.from_json(row)
    with pytest.raises(TypeError, match="must be an object"):
        CollectiveTraceRecord.from_json([row])


def test_a_trace_that_cannot_be_ordered_or_placed_is_refused():
    records = trace_records()
    with pytest.raises(ValueError, match="record 1 is released at 9999 ns, before"):
        render_collective_trace([records[0], replace(records[1], release_time_ns=9_999)])
    with pytest.raises(ValueError, match="cannot contain rank 7"):
        render_collective_trace(records, num_goal_ranks=7)
    with pytest.raises(ValueError, match="at least one record"):
        render_collective_trace([])


def traced_step(collectives, trace, **options):
    """The records of a step, each released when its operation started, in ns."""

    ends = end_times(trace.render())
    starts = {}
    for message in trace.messages:
        name = (message.source_rank, message.destination_rank, message.tag)
        begin = ends[name] - message_ps(message.payload_bytes, 400, "rnic-nn-fluid")
        starts[message.operation_id] = min(starts.get(message.operation_id, begin), begin)
    release = [-(-starts[f"step-0:layer-{item.layer}:{item.name}"] // 1000) for item in collectives]
    records = step_trace_records(step(), collectives, EXPERTS, release, **options)
    return records, max(ends.values())


@FORMS
def test_a_step_written_as_a_trace_sends_the_same_messages(cell, tmp_path):
    tp_ranks, ep_ranks = groups_of(cell)
    form = form_of(cell)
    trace = render_step_goal(
        step(), EXPERTS, tp_ranks, CALC_NS, ep_ranks=ep_ranks, collective_form=form
    )
    collectives = gathering_step_collectives(step(), EXPERTS, tp_ranks, ep_ranks, form)
    records, original = traced_step(collectives, trace, collective_form=form)
    assert len(records) == sum(len(item.work.groups) for item in collectives)
    read = read_collective_trace(write_collective_trace(records, tmp_path / "trace.jsonl"))
    again = render_collective_trace(read).trace

    def rows(trace):
        return sorted(row[1:4] for row in message_rows(trace.messages))

    assert rows(again) == rows(trace)
    delay = max(end_times(again.render()).values()) - original
    low, high = TRACE["round_trip_delay_ps"]
    assert low <= delay <= high


def test_the_old_forms_can_be_written_as_a_trace_too():
    record = step(16)
    precision = MoeActivationPrecision(1, 2)
    collectives = serial_step_collectives(
        step_tp_allreduces(
            record, EXPERTS, (0, 1), ep_ranks=range(4), activation_precision=precision
        ),
        step_moe_alltoalls(record, EXPERTS, range(4), activation_precision=precision),
    )
    records = step_trace_records(
        record, collectives, EXPERTS, [0] * len(collectives), activation_precision=precision
    )
    assert [record.op.value for record in records[:3]] == ["ALL_REDUCE"] + ["ALL_TO_ALLV"] * 2
    assert [record.element_bytes for record in records[:3]] == [2, 1, 2]
    sent = render_collective_trace(records).trace.messages
    direct = render_step_goal(
        record,
        EXPERTS,
        (0, 1),
        CALC_NS,
        ep_ranks=range(4),
        activation_precision=precision,
    ).messages
    assert sorted(row[1:4] for row in message_rows(sent)) == sorted(
        row[1:4] for row in message_rows(direct)
    )


def test_a_step_is_only_written_where_the_counts_are_whole():
    collectives = gathering_step_collectives(step(), EXPERTS, (0,), (0, 1), GATHER)
    with pytest.raises(ValueError, match="no whole number"):
        # not the routing bytes that the step was built with
        step_trace_records(
            step(),
            collectives,
            EXPERTS,
            [0] * len(collectives),
            collective_form=replace(GATHER, routing_bytes_per_token=1),
        )
    with pytest.raises(ValueError, match="1 release times for 6 collectives"):
        step_trace_records(step(), collectives, EXPERTS, [0])


# The vLLM adapter


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.delenv("SIMLLM_VLLM_DP_PEERS", raising=False)
    with standin_vllm() as package:
        yield package


def expert_config(architecture="MixtralForCausalLM", *, tp=1, dp=2, rank=0, **parallel):
    config = standin_config(
        hf_config=small_llama(
            architectures=[architecture],
            num_hidden_layers=ADAPTER["num_layers"],
            num_local_experts=ADAPTER["num_experts"],
            num_experts_per_tok=ADAPTER["top_k"],
        ),
        tensor_parallel_size=tp,
        data_parallel_size=dp,
    )
    for name, value in {
        "enable_expert_parallel": True,
        "all2all_backend": "allgather_reducescatter",
        "data_parallel_rank": rank,
        **parallel,
    }.items():
        setattr(config.parallel_config, name, value)
    return config


def start(adapter, config, sink=None, **settings):
    adapter.reset_configuration()
    adapter.configure(
        config=adapter.SimExecutorConfig(emit_sampled_request_ids=True, **settings),
        step_sink=sink,
    )
    return StandinEngine(config, adapter.SimExecutor)


@pytest.mark.parametrize(
    "cell", ADAPTER["cells"], ids=lambda cell: f"{cell['architecture']}-{cell_name(cell)}"
)
def test_the_adapter_declares_the_form_of_the_default_backend(
    adapter, cell, tmp_path, closed_form_network, monkeypatch
):
    # The geometry of DeepSeek is still refused (VLLM-57). Here its class only says where
    # the tokens are split, and the experts are those of Mixtral.
    fields = import_module("simllm.adapters.vllm.expert_fields").EXPERT_FIELDS_BY_ARCHITECTURE
    monkeypatch.setitem(fields, "DeepseekV2ForCausalLM", fields["MixtralForCausalLM"])
    config = expert_config(
        cell["architecture"], tp=cell["tp"], dp=cell["dp"], rank=cell["data_parallel_rank"]
    )
    dims = replace(
        EXPERTS,
        num_layers=ADAPTER["num_layers"],
        num_experts=ADAPTER["num_experts"],
        top_k=ADAPTER["top_k"],
        local_num_experts=2,
    )
    ranks = tuple(cell["tensor_parallel_ranks"])
    sink = HtsimStepSink(sink_config(tmp_path, ranks, dims=dims, gbps=ADAPTER["rate_gbps"]))
    engine = start(adapter, config, sink, dp_peers="mirror")
    (request,) = ADAPTER["requests"]
    engine.add_request("r", range(3, 3 + request["prompt_tokens"]), request["output_tokens"])
    engine.run_busy_loop()

    form = StepCollectiveForm(ExpertExchange.ALL_GATHER, cell["sequence_parallelism"])
    assert engine.model_executor.collective_form == form
    assert sink.config.collective_form == form
    assert list(sink.config.ep_ranks) == cell["expert_ranks"]
    # the last step only reports that the request has ended
    tokens = [record.total_new_tokens for record in engine.model_executor.step_records]
    assert tokens == [*ADAPTER["tokens_per_step"], 0]
    # the provider's time of a step in whole nanoseconds per layer
    compute_ps = LAYERS * CALC_NS // ADAPTER["num_layers"] * ADAPTER["num_layers"] * 1000
    assert [outcome.makespan_ps - compute_ps for outcome in sink.outcomes] == (
        cell["network_ps_per_step"]
    )

    def sent(trace):
        return [row[1:4] for row in message_rows(trace.messages)]

    executor = engine.model_executor
    assert sent(executor.render_goal_trace().trace) == [
        row
        for record in executor.step_records
        if record.total_new_tokens
        for row in sent(
            render_step_goal(
                record,
                executor.dims,
                ranks,
                CALC_NS,
                ep_ranks=cell["expert_ranks"],
                collective_form=form,
            )
        )
    ]


def test_the_default_backend_is_refused_until_the_peers_are_declared(adapter):
    with pytest.raises(NotImplementedError, match="SIMLLM_VLLM_DP_PEERS=mirror"):
        start(adapter, expert_config())
    engine = start(adapter, expert_config(), dp_peers="mirror")
    assert engine.model_executor.collective_form == GATHER


def test_the_declaration_comes_from_the_environment(adapter):
    read = adapter.SimExecutorConfig.from_env
    assert read({}).dp_peers == "unknown"
    assert read({"SIMLLM_VLLM_DP_PEERS": ""}).dp_peers == "unknown"
    assert read({"SIMLLM_VLLM_DP_PEERS": "Mirror"}).dp_peers == "mirror"
    with pytest.raises(ValueError, match="SIMLLM_VLLM_DP_PEERS"):
        read({"SIMLLM_VLLM_DP_PEERS": "2"})


def test_a_sink_that_cannot_take_the_form_is_refused(adapter):
    class GroupSink:
        bound = None

        def bind_expert_group(self, ep_ranks):
            self.bound = ep_ranks

        def __call__(self, record):
            return None

    sink = GroupSink()
    with pytest.raises(NotImplementedError, match="GroupSink cannot take the allgather"):
        start(adapter, expert_config(), sink, dp_peers="mirror")
    assert sink.bound is None
    # a reducing backend still hands over the group alone
    engine = start(adapter, expert_config(all2all_backend="deepep_high_throughput"), sink)
    assert sink.bound == (0, 1)
    assert engine.model_executor.collective_form is None


def test_every_architecture_of_the_table_has_its_frozen_form(adapter):
    frozen = {
        architecture: form
        for form, architectures in ADAPTER["sequence_parallelism_by_architecture"].items()
        for architecture in architectures
    }
    # classes that were read later join the table, and none of the frozen ones changes
    declared = {name: split.value for name, split in SEQUENCE_PARALLELISM_BY_ARCHITECTURE.items()}
    assert declared.items() >= frozen.items()
    for architecture, split in frozen.items():
        form = adapter.all_gather_form(expert_config(architecture, tp=2))
        assert form == StepCollectiveForm(ExpertExchange.ALL_GATHER, split)
        assert adapter.all_gather_form(expert_config(architecture)) == GATHER
    # vLLM's own resolution of the class wins over the name in the checkpoint
    config = expert_config("MixtralForCausalLM", tp=2)
    config.model_config.architecture = "DeepseekV3ForCausalLM"
    assert adapter.all_gather_form(config).sequence_parallelism is SequenceParallelism.DECODER_LAYER


def test_what_the_all_gather_form_does_not_cover_is_refused(adapter):
    def refused(config, reason):
        with pytest.raises(NotImplementedError, match=f"{reason}.*VLLM-56"):
            adapter.all_gather_form(config)

    refused(expert_config("LlamaForCausalLM", tp=2), "'LlamaForCausalLM'")
    refused(expert_config(prefill_context_parallel_size=2), "prefill context parallelism")
    adapters = expert_config()
    adapters.lora_config = object()
    refused(adapters, "LoRA adapters")
    quantized = expert_config()
    quantized.model_config.hf_config.quantization_config = {"quant_method": "fp8"}
    refused(quantized, "fp8 activations")
    weights_only = expert_config()
    weights_only.model_config.hf_config.quantization_config = {"quant_method": "gptq"}
    assert adapter.all_gather_form(weights_only) == GATHER


def test_experts_without_expert_parallelism_are_flagged(adapter, caplog):
    start(adapter, expert_config(enable_expert_parallel=False))
    assert "VLLM-56" in caplog.text
    caplog.clear()
    start(adapter, expert_config(enable_expert_parallel=False, dp=1, tp=2))
    assert "VLLM-56" not in caplog.text
