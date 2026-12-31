"""Models with dense and routed layers and with shared experts (TRAF-34, VLLM-25, SGL-18)."""

from __future__ import annotations

import dataclasses
import json
from fractions import Fraction
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.mixed_moe_layers_v1 import closed_forms
from simllm.adapters.sglang import model_dims_from_sglang
from simllm.adapters.vllm.schedule import build_granite_execution_observations
from simllm.adapters.vllm_standin import StandinEngine, small_llama, standin_config, standin_vllm
from simllm.backends import SerialStepLowerer, SerialStepLowererConfig
from simllm.calibration.extraction import ModelExtractionError, validate_framework_dims
from simllm.calibration.model_inventory import ModelCheckpointIdentity, ModelGeometry
from simllm.compute import (
    GPU_ENVELOPES,
    MixedModelDims,
    ModelDims,
    RooflineProvider,
    RoutedComputeConfig,
    layer_durations_ps,
    layer_work,
    layers_are_alike,
    reads_as_plain,
    routed_layers,
    shared_expert_width,
    step_kernel,
    with_routed_layers,
)
from simllm.compute.hybrid import HybridModelDims
from simllm.core import RequestPhase, ScheduledRequest, StepRecord
from simllm.preplay import PREPLAY_TRACE_SCHEMA
from simllm.preplay.routing import (
    ForwardPhase,
    RoutedExperts,
    RoutedLayer,
    RoutedRequest,
    RoutedToken,
)
from simllm.traffic import (
    ExpertExchange,
    ExpertPlacementSnapshot,
    MoeLayerComputeSplit,
    MoeMessageGrouping,
    RoutedMoeSupply,
    SequenceParallelism,
    StepCollectiveForm,
    gathering_step_collectives,
    layer_tp_allreduce_sites,
    project_execution_graph_goal,
    render_sequenced_step_goal,
    render_step_goal,
    routed_moe_conservation,
    step_communication_phases,
)

FROZEN = json.loads(
    (Path(__file__).parents[1] / "examples/mixed_moe_layers_v1/expectations.json").read_text(
        encoding="utf-8"
    )
)
GPU = GPU_ENVELOPES["h100"]
SMALL = {
    "num_layers": 4,
    "hidden_size": 64,
    "intermediate_size": 256,
    "num_heads": 4,
    "num_kv_heads": 2,
    "head_size": 16,
    "vocab_size": 128,
    "dtype_bytes": 2,
    "num_experts": 16,
    "top_k": 2,
    "moe_intermediate_size": 128,
    "local_num_experts": 4,
}
NO_EXPERTS = {
    "num_experts": 0, "top_k": 0, "moe_intermediate_size": None, "local_num_experts": 0
}
SCHEDULES = ("drrr", "drdr", "rrdr", "rrdd")
REDUCING = StepCollectiveForm(ExpertExchange.ALL_TO_ALL)
GATHERING = {
    split: StepCollectiveForm(ExpertExchange.ALL_GATHER, split) for split in SequenceParallelism
}


def plain(**changed):
    return ModelDims(**SMALL | changed)


def mixed(schedule="drdr", *, shared=0, **changed):
    """The same model with one letter for each layer, dense or routed."""

    return MixedModelDims(
        **SMALL | {"num_layers": len(schedule)} | changed,
        moe_layers=[layer for layer, kind in enumerate(schedule) if kind == "r"],
        shared_expert_intermediate_size=shared,
    )


def step(tokens=8):
    request = ScheduledRequest("r", RequestPhase.PREFILL, tokens, context_length=tokens)
    return StepRecord(0, 0, [request], num_sampled=1, sampled_request_ids=["r"])


def captured_routing(layers, *, tokens=8, ranks=4):
    """Two experts for every token of these layers, spread in order over the ranks."""

    layers = tuple(layers)
    rows = tuple(
        RoutedToken(
            phase=ForwardPhase.PREFILL,
            token_index=token,
            token_id=token,
            layers=tuple(
                RoutedLayer(layer_index=layer, expert_ids=(token % 16, (token + layer + 1) % 16))
                for layer in layers
            ),
        )
        for token in range(tokens)
    )
    request = RoutedRequest(
        request_id="r", prompt_token_count=tokens, output_token_count=1, tokens=rows
    )
    owners = tuple((layer, one, one * ranks // 16) for layer, one in product(layers, range(16)))
    return RoutedMoeSupply(
        engine_rank=0,
        routed_experts=RoutedExperts(
            trace_schema=PREPLAY_TRACE_SCHEMA,
            trace_sha256="0" * 64,
            expert_count=16,
            top_k=2,
            moe_layer_indices=layers,
            requests=(request,),
        ),
        placements=(ExpertPlacementSnapshot(placement_epoch=0, expert_owners=owners),),
        step_placement_epochs=((0, 0),),
    )


# The geometry


def test_a_layer_counts_the_mlp_of_its_own_kind():
    dims = mixed("drrd", shared=32)
    dense, active, resident = (3 * 64 * width for width in (256, 2 * 128 + 32, 4 * 128 + 32))

    assert dims.layer_mlp_params(dims.top_k) == (dense, active)
    assert dims.mlp_active_params == 2 * dense + 2 * active
    assert dims.mlp_resident_params == 2 * dense + 2 * resident
    assert dims.weight_bytes == 2 * (dims.attention_params + 2 * dense + 2 * resident)
    [mlp] = [
        family
        for family in step_kernel(dims, step(), num_sampled=1).family_kernels
        if family.name == "mlp_gemm"
    ]
    assert (mlp.flops, mlp.bytes_moved) == (2 * 8 * dims.mlp_active_params, 2 * (
        dims.mlp_resident_params
    ))


@pytest.mark.parametrize(("experts", "layers"), [({}, range(4)), (NO_EXPERTS, ())])
def test_a_schedule_of_one_kind_prices_like_the_plain_dims(experts, layers):
    dims = plain(**experts)
    fields = {field.name: getattr(dims, field.name) for field in dataclasses.fields(ModelDims)}
    wrapped = MixedModelDims(**fields, moe_layers=layers)

    assert reads_as_plain(wrapped) and layers_are_alike(wrapped)
    assert routed_layers(wrapped) == routed_layers(dims) == tuple(layers)
    kernels = [step_kernel(one, step(), num_sampled=1) for one in (dims, wrapped)]
    assert kernels[0] == kernels[1]
    assert layer_work(dims, kernels[0]) == layer_work(wrapped, kernels[1])


def test_only_a_model_that_needs_it_gets_the_new_form():
    dims = plain()
    assert with_routed_layers(dims, range(4)) is dims
    assert with_routed_layers(dims, (1, 3), shared_expert_intermediate_size=32) == mixed(shared=32)

    shared = with_routed_layers(dims, range(4), shared_expert_intermediate_size=32)
    assert layers_are_alike(shared) and not reads_as_plain(shared)
    assert (shared_expert_width(shared), shared_expert_width(dims)) == (32, 0)
    # a pipeline stage may hold none of the routed layers
    stage = with_routed_layers(dims, ())
    assert layers_are_alike(stage) and not reads_as_plain(stage)
    assert stage.mlp_active_params == plain(**NO_EXPERTS).mlp_active_params


@pytest.mark.parametrize(
    ("change", "error", "words"),
    [
        ({}, TypeError, "moe_layers"),
        ({"moe_layers": (1, 4)}, ValueError, "outside of the 4"),
        ({"moe_layers": (-1,)}, ValueError, "outside of the 4"),
        ({"moe_layers": (1, 1)}, ValueError, "once"),
        ({"moe_layers": (2, 1)}, ValueError, "ascend"),
        ({"moe_layers": (True,)}, TypeError, "integers"),
        ({"moe_layers": (1,), **NO_EXPERTS}, ValueError, "num_experts"),
        ({"moe_layers": (1,), "shared_expert_intermediate_size": -1}, ValueError, "nonnegative"),
        ({"moe_layers": (1,), "shared_expert_intermediate_size": 1.5}, ValueError, "integer"),
    ],
)
def test_a_schedule_that_says_nothing_is_refused(change, error, words):
    with pytest.raises(error, match=words):
        MixedModelDims(**SMALL | change)


def test_the_layers_share_a_step_by_their_own_work():
    dims = mixed("drdr", shared=32)
    kernel = step_kernel(dims, step(), num_sampled=1)
    work = layer_work(dims, kernel)
    assert [sum(column) for column in zip(*work, strict=True)] == [
        int(kernel.flops), int(kernel.bytes_moved)
    ]
    # the layers differ by their MLPs alone
    active, resident = (dims.layer_mlp_params(experts) for experts in (2, 4))
    assert abs(work[1][0] - work[0][0] - 2 * 8 * (active[1] - active[0])) <= 1
    assert abs(work[1][1] - work[0][1] - 2 * (resident[1] - resident[0])) <= 1

    def durations(bound, head):
        shares = layer_durations_ps(
            dims, kernel, GPU, bound=bound, duration_ps=10**9, head_in_last_layer=head
        )
        assert sum(shares) == 10**9
        return shares

    memory = durations("memory", False)
    assert Fraction(memory[1], memory[0]) == pytest.approx(Fraction(work[1][1], work[0][1]), 1e-6)
    # a table names neither roof, and this short step waits for the weights
    assert durations("measured", False) == memory != durations("compute", False)
    in_the_last = durations("memory", True)
    assert in_the_last[3] - in_the_last[1] > memory[3] - memory[1] == 0


# What the layers send

DENSE = ["tp-attention", "tp-mlp"]
EXCHANGE = ["ep-dispatch", "ep-combine"]


def listed(dims, form, *, tp=2, engines=2):
    """The names of the collectives of every layer."""

    layers = [[] for _ in range(dims.num_layers)]
    for item in gathering_step_collectives(
        step(), dims, range(tp), range(tp * engines), form
    ):
        layers[item.layer].append(item.name)
        if item.name in EXCHANGE:
            kinds = ("all-to-allv", "all-to-allv") if form is REDUCING else (
                "all-gather", "reduce-scatter"
            )
            assert item.work.collective == kinds[EXCHANGE.index(item.name)]
    return layers


@pytest.mark.parametrize("schedule", [*SCHEDULES, "dddr", "rrrr"])
@pytest.mark.parametrize(
    ("form", "shared", "after_the_exchange"),
    [
        (REDUCING, 0, []),
        (REDUCING, 32, ["tp-mlp"]),
        (GATHERING[SequenceParallelism.NONE], 0, ["tp-mlp"]),
        # the partial sums of the shared expert join those of the routed ones
        (GATHERING[SequenceParallelism.NONE], 32, ["tp-mlp"]),
        (GATHERING[SequenceParallelism.EXPERT_BLOCK], 0, ["tp-mlp-all-gather"]),
    ],
)
def test_a_layer_sends_what_its_kind_sends(schedule, form, shared, after_the_exchange):
    kinds = {"d": DENSE, "r": ["tp-attention", *EXCHANGE, *after_the_exchange]}
    assert listed(mixed(schedule, shared=shared), form) == [kinds[kind] for kind in schedule]


def test_whole_decoder_layers_split_the_tokens_of_routed_layers_only():
    routed = ["tp-attention-reduce-scatter", *EXCHANGE]
    form = GATHERING[SequenceParallelism.DECODER_LAYER]
    dims = mixed("drrdr")
    assert listed(dims, form) == [
        DENSE,
        routed,
        ["tp-input-all-gather", *routed],
        ["tp-input-all-gather", *DENSE],
        [*routed, "tp-final-all-gather"],
    ]
    gathers = {
        item.layer: item.work.payload_bytes
        for item in gathering_step_collectives(step(), dims, range(2), range(4), form)
        if item.work.collective == "all-gather" and item.name.startswith("tp")
    }
    # a dense layer and the end of the model also need the residual
    assert gathers[3] == gathers[4] == 2 * gathers[2]
    # and a dense last layer has gathered both already
    assert listed(mixed("rd"), form) == [routed, ["tp-input-all-gather", *DENSE]]


def test_the_sites_of_a_layer_need_its_index_only_where_layers_differ():
    dims = mixed("dr")
    assert layer_tp_allreduce_sites(step(), dims, ep_ranks=range(4), layer=0) == (
        "attention", "mlp"
    )
    assert layer_tp_allreduce_sites(step(), dims, ep_ranks=range(4), layer=1) == ("attention",)
    assert layer_tp_allreduce_sites(step(), plain(), ep_ranks=range(4)) == ("attention",)
    with pytest.raises(ValueError, match="name the layer"):
        layer_tp_allreduce_sites(step(), dims, ep_ranks=range(4))
    for layer in (2, -1, True):
        with pytest.raises(ValueError, match="not one of the 2"):
            layer_tp_allreduce_sites(step(), dims, ep_ranks=range(4), layer=layer)


def in_order(names):
    """The collectives in the order in which a trace first names them."""

    return list(dict.fromkeys(name.partition(":")[2].partition(":round-")[0] for name in names))


@pytest.mark.parametrize("shared", [0, 32])
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_every_view_of_a_step_has_the_same_messages_in_the_same_order(schedule, shared):
    dims = mixed(schedule, shared=shared)
    supply = captured_routing(dims.moe_layers)
    ranks = {"ep_ranks": range(4)}
    expected = [
        f"layer-{layer}:{name}"
        for layer, names in enumerate(listed(dims, REDUCING))
        for name in names
    ]

    def sent(messages):
        return sorted(
            (one.operation_id, one.source_rank, one.destination_rank, one.payload_bytes)
            for one in messages
        )

    direct = render_step_goal(step(), dims, range(2), 5_000, **ranks)
    assert in_order(one.operation_id for one in direct.messages) == expected
    phases = step_communication_phases(step(), dims, range(2), **ranks)
    assert in_order(f"step-0:{one.phase_id}" for one in phases) == expected
    graph = SerialStepLowerer(SerialStepLowererConfig(dims, range(2), **ranks)).lower(step())
    projected = [
        message
        for artifact in project_execution_graph_goal(graph).artifacts
        for message in artifact.trace.messages
    ]
    assert in_order(one.operation_id for one in projected) == expected
    assert sent(projected) == sent(direct.messages)

    captured = render_step_goal(step(), dims, range(2), 5_000, **ranks, routed_supply=supply)
    sequenced = render_sequenced_step_goal(
        step(), dims, range(2), 5_000, **ranks, routed_supply=supply,
        message_grouping=MoeMessageGrouping.PER_EXPERT_GROUP,
    )
    assert in_order(one.operation_id for one in sequenced.messages) == expected
    assert sent(sequenced.messages) == sent(captured.messages)


def test_a_routed_layer_sends_what_it_sends_in_a_fully_routed_stack():
    ranks = {"ep_ranks": range(4)}

    def exchanges(dims):
        supply = captured_routing(routed_layers(dims))
        messages = {}
        for one in render_step_goal(
            step(), dims, range(1), 5_000, **ranks, routed_supply=supply
        ).messages:
            messages.setdefault(one.operation_id, []).append(
                (one.source_rank, one.destination_rank, one.payload_bytes)
            )
        report = routed_moe_conservation(step(), dims, range(4), supply).require_conserved()
        # 8 tokens go to 2 experts of every routed layer and come back
        assert report.step_hop_bound == 8 * 2 * len(routed_layers(dims)) * 2
        return messages

    everywhere = exchanges(plain())
    # every layer of the capture uses other experts
    assert len({str(sent) for name, sent in everywhere.items() if "dispatch" in name}) == 4
    for schedule in SCHEDULES:
        assert exchanges(mixed(schedule)) == {
            name: sent
            for name, sent in everywhere.items()
            if schedule[int(name.split("layer-")[1][0])] == "r"
        }


def test_a_captured_routing_names_the_routed_layers_and_no_others():
    dims = mixed("drdr")
    for layers in ((0, 1, 2, 3), (1,)):
        with pytest.raises(ValueError, match="layers"):
            render_step_goal(
                step(), dims, range(2), 5_000, ep_ranks=range(4),
                routed_supply=captured_routing(layers),
            )


# The graph of a step


def lowered(dims, form, *, tp=2, engines=2, **options):
    config = SerialStepLowererConfig(
        dims, range(tp), ep_ranks=range(tp * engines), collective_form=form, **options
    )
    return SerialStepLowerer(config).lower(step())


@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("form", [REDUCING, GATHERING[SequenceParallelism.NONE]])
@pytest.mark.parametrize(("tp", "engines"), [(1, 4), (2, 2)])
def test_all_engines_run_in_step_past_a_dense_layer(schedule, form, tp, engines):
    """A dense layer has no collective that joins the engines, and the graph still does."""

    dims = mixed(schedule, shared=32)
    graph = lowered(dims, form, tp=tp, engines=engines)
    # the default order refuses ranks that go on alone
    assert len(project_execution_graph_goal(graph).artifacts) > dims.num_layers

    done, stage, previous = {}, set(), set()
    for operation in graph.operations:
        after = {*operation.depends_on, *operation.participant_local_depends_on}
        done[operation.operation_id] = after.union(*(done[name] for name in after))
        if operation.operation_id.endswith(":compute"):
            assert done[operation.operation_id] >= previous
            stage.add(operation.operation_id)
        else:
            assert done[operation.operation_id] >= stage | previous
            previous, stage = previous | stage | {operation.operation_id}, set()
        if len(stage) == tp * engines:
            previous, stage = previous | stage, set()
    ends = {name for name in graph.completion_operation_ids}
    assert ends.union(*(done[name] for name in ends)) == set(done)


def test_plain_dims_wait_for_nothing_new():
    for operation in lowered(plain(), REDUCING).operations:
        assert operation.depends_on == ()
    joined = lowered(mixed("drrr"), REDUCING, tp=1, engines=4).operations
    assert any(operation.depends_on for operation in joined)


@pytest.mark.parametrize("ordering", ["split-around-alltoall", "split-with-shared-overlap"])
def test_a_split_layer_reduces_its_shared_expert_after_the_exchange(ordering):
    """The dims say what a split could only be told by hand, with one flag for all layers."""

    stages = {
        "ordering": ordering, "pre_dispatch_ns": 1_000, "routed_expert_ns": 2_000,
        "shared_expert_ns": 3_000, "post_combine_ns": 4_000,
    }
    split = MoeLayerComputeSplit(**stages)
    by_hand = MoeLayerComputeSplit(**stages, retain_mlp_tp_allreduce=True)

    def renderings(dims, split):
        config = SerialStepLowererConfig(
            dims, range(2), ep_ranks=range(4), moe_layer_split=split,
            allow_overlapping_operations=True,
        )
        operations = SerialStepLowerer(config).lower(step()).operations
        return (
            render_step_goal(
                step(), dims, range(2), 0, ep_ranks=range(4), moe_layer_split=split
            ).render(),
            [
                (one.operation_id, one.depends_on, one.participant_local_depends_on)
                for one in operations
            ],
        )

    shared = with_routed_layers(plain(), range(4), shared_expert_intermediate_size=32)
    assert renderings(shared, split) == renderings(plain(), by_hand)
    assert renderings(shared, split) != renderings(plain(), split)


@pytest.mark.parametrize("breakdown", [False, True])
def test_the_computations_of_a_graph_add_up_to_the_step(breakdown):
    dims = mixed("drrd", shared=32)
    provider = RooflineProvider(efficiency=0.7, enable_layer_breakdown=breakdown)
    graph = lowered(dims, REDUCING, tp=1, engines=2, provider=provider, gpu=GPU)
    works = [
        operation.work
        for operation in graph.operations
        if operation.rank == 0 and operation.operation_id.endswith(":compute")
    ]
    kernel = step_kernel(dims, step(), num_sampled=1)
    total_ps = provider.estimate(kernel, GPU).duration_ps

    assert sum(work.flops for work in works) == int(kernel.flops)
    assert sum(work.hbm_bytes for work in works) == int(kernel.bytes_moved)
    durations = [work.nominal_duration_ps for work in works]
    assert 0 <= total_ps - sum(durations) < 1_000
    assert durations[1] > durations[0]
    # with a breakdown the LM head belongs to the last layer
    assert (durations[3] - durations[0] > 1_000) is breakdown


# What stays refused


def test_what_knows_one_kind_of_layer_only_refuses_the_others():
    split = MoeLayerComputeSplit(
        pre_dispatch_ns=1, routed_expert_ns=1, shared_expert_ns=1, post_combine_ns=1
    )
    ranks = {"ep_ranks": range(4)}
    render_step_goal(step(), plain(), range(1), 5_000, **ranks, moe_layer_split=split)
    with pytest.raises(ValueError, match="TRAF-102"):
        render_step_goal(step(), mixed(), range(1), 5_000, **ranks, moe_layer_split=split)

    def routed_compute(dims):
        return SerialStepLowererConfig(
            dims, range(1), **ranks, routed_compute=RoutedComputeConfig(),
            routed_moe_supply=captured_routing(routed_layers(dims)),
        )

    def granite(dims):
        build_granite_execution_observations(
            step(), dims, range(4), (), RooflineProvider(), GPU, None
        )

    routed_compute(plain())
    with pytest.raises(ValueError, match="batch_slices"):
        granite(plain())
    for dims in (mixed(), mixed("rrrr", shared=32)):
        with pytest.raises(ValueError, match="COMP-94"):
            routed_compute(dims)
        with pytest.raises(ValueError, match="COMP-94"):
            granite(dims)
        with pytest.raises(ValueError, match="already states it"):
            HybridModelDims(dims=dims, linear_attention_layers=0, shared_expert_intermediate_size=8)


def test_a_checkpoint_identity_states_one_kind_of_layer():
    geometry = ModelGeometry(
        layers=4, hidden_size=64, intermediate_size=128, num_heads=4, num_kv_heads=2,
        head_size=16, num_experts=16, top_k=2, vocab_size=128,
    )
    identity = ModelCheckpointIdentity(
        name="small", revision="0" * 40, config_sha256="0" * 64, weight_sha256="0" * 64,
        weight_bytes=1, dtype="bfloat16", quantization="none", geometry=geometry,
    )
    dims = plain(intermediate_size=128, local_num_experts=16)
    validate_framework_dims(dims, identity)
    with pytest.raises(ModelExtractionError, match="COMP-94"):
        validate_framework_dims(with_routed_layers(dims, (1, 3)), identity)


# The readers

#: the fields of four families, and the kinds of their six layers in vLLM and in SGLang
FAMILIES = {
    "qwen2": (
        {
            "architectures": ["Qwen2MoeForCausalLM"], "model_type": "qwen2_moe",
            "num_experts": 16, "num_experts_per_tok": 2, "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 96,
        },
        "rrrrrr",
        "rrrrrr",
    ),
    "qwen3": (
        {
            "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe",
            "num_experts": 16, "num_experts_per_tok": 2, "moe_intermediate_size": 128,
        },
        "rrrrrr",
        "rrrrrr",
    ),
    "glm": (
        {
            "architectures": ["Glm4MoeForCausalLM"], "model_type": "glm4_moe",
            "n_routed_experts": 16, "num_experts_per_tok": 2, "moe_intermediate_size": 128,
            "n_shared_experts": 2, "first_k_dense_replace": 2,
        },
        "ddrrrr",
        "ddrrrr",
    ),
    # vLLM counts the interval from the first layer of the model, SGLang from the first routed one
    "ernie": (
        {
            "architectures": ["Ernie4_5_MoeForCausalLM"], "model_type": "ernie4_5_moe",
            "moe_num_experts": 16, "moe_k": 2, "moe_intermediate_size": 128,
            "moe_num_shared_experts": 1, "moe_layer_start_index": 2, "moe_layer_end_index": 5,
            "moe_layer_interval": 2,
        },
        "dddrdr",
        "ddrdrd",
    ),
}
SHARED = {"qwen2": 96, "qwen3": 0, "glm": 256, "ernie": 128}


def fields_of(family, **changed):
    size = {"num_hidden_layers": 6, "hidden_size": 256, "intermediate_size": 512}
    return vars(small_llama(**size, **FAMILIES[family][0])) | changed


@pytest.fixture
def adapter():
    with standin_vllm() as package:
        yield package


def vllm_config(fields, *, expert_parallel=False, rank=0, **ranks):
    config = standin_config(hf_config=SimpleNamespace(**fields), **ranks)
    config.parallel_config.enable_expert_parallel = expert_parallel
    config.parallel_config.rank = rank
    return config


def kinds_of(dims):
    return "".join("dr"[layer in routed_layers(dims)] for layer in range(dims.num_layers))


@pytest.mark.parametrize("family", FAMILIES)
def test_the_vllm_reader_follows_the_rule_of_the_model_class(adapter, family):
    _, kinds, _ = FAMILIES[family]
    dims = adapter.model_dims_from_vllm_config(vllm_config(fields_of(family)))
    assert kinds_of(dims) == kinds
    assert (dims.num_experts, dims.top_k, dims.local_num_experts) == (16, 2, 16)
    assert (dims.intermediate_size, dims.moe_intermediate_size) == (512, 128)
    assert shared_expert_width(dims) == SHARED[family]
    assert type(dims).__name__ == ("ModelDims" if family == "qwen3" else "MixedModelDims")

    # two tensor ranks share every MLP, unless the ranks of the group own whole experts
    pair = {"tensor_parallel_size": 2}
    halves = adapter.model_dims_from_vllm_config(vllm_config(fields_of(family), **pair))
    assert (halves.intermediate_size, halves.moe_intermediate_size) == (256, 64)
    whole = adapter.model_dims_from_vllm_config(
        vllm_config(fields_of(family), **pair, data_parallel_size=2, expert_parallel=True)
    )
    assert (whole.moe_intermediate_size, whole.local_num_experts) == (128, 4)
    assert kinds_of(halves) == kinds_of(whole) == kinds
    assert shared_expert_width(halves) == shared_expert_width(whole) == SHARED[family] // 2


def test_a_pipeline_stage_reads_its_own_layers(adapter):
    fields = fields_of("glm", num_hidden_layers=6, first_k_dense_replace=4)
    stages = [
        adapter.model_dims_from_vllm_config(
            vllm_config(fields, pipeline_parallel_size=2, rank=rank)
        )
        for rank in (0, 1)
    ]
    assert list(map(kinds_of, stages)) == ["ddd", "drr"]


def test_the_strides_and_lists_of_qwen_name_dense_layers(adapter):
    for changed, kinds in {
        (("decoder_sparse_step", 2),): "drdrdr",
        (("mlp_only_layers", (0, 3)),): "drrdrr",
        (("decoder_sparse_step", 2), ("mlp_only_layers", (3,))): "drdddr",
    }.items():
        for family in ("qwen2", "qwen3"):
            fields = fields_of(family, **dict(changed))
            assert kinds_of(adapter.model_dims_from_vllm_config(vllm_config(fields))) == kinds
            with pytest.raises(NotImplementedError, match="SGL-18"):
                model_dims_from_sglang(sglang_config(fields))


def test_the_interval_of_ernie_ends_at_a_layer(adapter):
    for changed, in_vllm, in_sglang in (
        ({"moe_layer_end_index": 3}, "dddrdd", "ddrddd"),
        ({"moe_layer_end_index": None}, "dddrdr", "ddrdrd"),
        ({"moe_layer_interval": 1, "moe_layer_end_index": 4}, "ddrrrd", "ddrrrd"),
    ):
        fields = fields_of("ernie", **changed)
        assert kinds_of(adapter.model_dims_from_vllm_config(vllm_config(fields))) == in_vllm
        assert kinds_of(model_dims_from_sglang(sglang_config(fields))) == in_sglang
    # only the class of vLLM reads this switch
    fields = fields_of("ernie", use_moe=False)
    assert kinds_of(adapter.model_dims_from_vllm_config(vllm_config(fields))) == "dddddd"


def test_a_declared_placement_gives_experts_to_routed_layers_only(adapter):
    fields = fields_of("glm", n_group=1, topk_group=1)
    ranks = {"tensor_parallel_size": 2, "data_parallel_size": 2, "expert_parallel": True}
    manifest = adapter.declared_manifest_from_vllm_config(vllm_config(fields, **ranks))
    for rank in manifest.ranks:
        assert sorted(rank.local_expert_ids) == [2, 3, 4, 5]
        assert all(len(experts) == 4 for experts in rank.local_expert_ids.values())

    grouped = vllm_config(fields | {"n_group": 4, "topk_group": 2}, **ranks)
    adapter.declared_manifest_from_vllm_config(grouped)
    grouped.parallel_config.expert_placement_strategy = "round_robin"
    with pytest.raises(NotImplementedError, match="4 groups.*VLLM-57"):
        adapter.declared_manifest_from_vllm_config(grouped)


@pytest.mark.parametrize(
    ("fields", "words"),
    [
        ({"architectures": ["DeepseekV2ForCausalLM"], "n_routed_experts": 16}, "DeepseekV2"),
        ({"architectures": ["JambaForCausalLM"], "num_experts": 16}, "JambaForCausalLM"),
        ({"architectures": ["GraniteMoeSharedForCausalLM"], "num_local_experts": 16}, "Shared"),
    ],
)
def test_a_class_that_was_not_read_is_refused(adapter, fields, words):
    with pytest.raises(NotImplementedError, match=f"{words}.*VLLM-57"):
        adapter.model_dims_from_vllm_config(vllm_config(vars(small_llama(**fields))))


def test_a_shared_expert_whose_tokens_are_split_is_refused(adapter):
    fields = fields_of("qwen3", shared_expert_intermediate_size=96)
    alone = adapter.model_dims_from_vllm_config(vllm_config(fields, tensor_parallel_size=2))
    assert shared_expert_width(alone) == 48
    ranks = {"tensor_parallel_size": 2, "data_parallel_size": 2, "expert_parallel": True}
    with pytest.raises(NotImplementedError, match="split the tokens.*VLLM-57"):
        adapter.model_dims_from_vllm_config(vllm_config(fields, **ranks))
    # without a shared expert the split is a known form
    adapter.model_dims_from_vllm_config(vllm_config(fields_of("qwen3"), **ranks))


def test_an_engine_waits_for_the_weights_of_its_routed_layers(adapter):
    """The whole path: a configuration, the adapter's reader, the step and its latency."""

    adapter.configure(
        config=adapter.SimExecutorConfig(gpu="h100", efficiency=0.7, emit_sampled_request_ids=True)
    )
    first_tokens_ps = {}
    for dense in (0, 2, 6):
        config = vllm_config(fields_of("glm", first_k_dense_replace=dense))
        engine = StandinEngine(config, adapter.SimExecutor)
        engine.add_request("r", range(3, 11), 1)
        engine.run_busy_loop()
        # the last step computes nothing: it returns the finished request
        prefill, rest = engine.model_executor.step_results
        weights = adapter.model_dims_from_vllm_config(config).weight_bytes
        assert prefill.step_latency_ps >= weights * 10**12 / GPU.mem_bandwidth
        assert rest.step_latency_ps == 0
        first_tokens_ps[dense] = prefill.step_latency_ps
    assert first_tokens_ps[6] < first_tokens_ps[2] < first_tokens_ps[0]


def sglang_config(fields):
    hf = SimpleNamespace(**fields)
    return SimpleNamespace(
        hf_config=hf,
        hf_text_config=hf,
        num_hidden_layers=hf.num_hidden_layers,
        num_attention_heads=hf.num_attention_heads,
        head_dim=hf.head_dim,
        vocab_size=hf.vocab_size,
        dtype=SimpleNamespace(itemsize=2),
        get_num_kv_heads=lambda tp: hf.num_key_value_heads // tp,
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_the_sglang_reader_follows_the_rule_of_the_model_class(adapter, family):
    _, in_vllm, kinds = FAMILIES[family]
    config = sglang_config(fields_of(family))
    dims = model_dims_from_sglang(config)
    assert kinds_of(dims) == kinds
    assert shared_expert_width(dims) == SHARED[family]

    if kinds == in_vllm:
        other = adapter.model_dims_from_vllm_config(vllm_config(fields_of(family)))
        for name in ("attention_params", "mlp_active_params", "mlp_resident_params"):
            assert getattr(dims, name) == getattr(other, name), name
    for ranks in ({"tp_size": 2}, {"moe_ep_size": 2}, {"moe_dp_size": 2}):
        with pytest.raises(NotImplementedError, match="SGL-18"):
            model_dims_from_sglang(config, **ranks)


# The formulas of the study against its frozen tables


def shape_of(name, *, tp=1, ranks=1, **changed):
    row = FROZEN["shapes"][name]
    config = row["config"]
    fields = {
        "schedule": row["schedule"],
        "hidden": config["hidden_size"],
        "heads": config["num_attention_heads"] // tp,
        "kv_heads": config["num_key_value_heads"] // tp,
        "head": row["head"],
        "vocab": config["vocab_size"],
        "dense": config["intermediate_size"] // tp,
        "expert": row["expert"],
        "top_k": row["top_k"],
        "resident": row["experts"] // ranks,
        "shared": row["shared"] // tp,
    }
    return closed_forms.Shape(**fields | changed)


def test_the_formulas_give_every_frozen_network_time():
    network = FROZEN["network"]
    models = {"glm": "glm-4.5-air", "ernie": "ernie-4.5-21b-a3b"}
    for name, frozen in network["cells"].items():
        model, form, group, tokens, schedule = name.split()
        row = FROZEN["shapes"][models[model]]
        collectives = closed_forms.collectives_of(
            network["schedules"][schedule],
            network["forms"][form]["framing"],
            hidden_bytes=2 * row["config"]["hidden_size"],
            top_k=row["top_k"],
            tokens=int(tokens),
            tp=network["groups"][group]["tensor_ranks"],
            dp=network["groups"][group]["engines"],
            shared=network["forms"][form]["shared_expert"],
        )
        times = [
            closed_forms.network_ps(collectives, profile, gbps)
            for profile, gbps in product(network["networks"], network["link_rates_gbps"])
        ]
        sent = sum(one.sent_bytes for one in collectives)
        assert [len(collectives), sent, *times] == frozen, name


def test_the_formulas_give_every_frozen_step_and_its_layers():
    efficiency = Fraction(str(FROZEN["live"]["efficiency"]))
    gpus = {
        name: closed_forms.Gpu(
            int(GPU_ENVELOPES[name].peak_flops), int(GPU_ENVELOPES[name].mem_bandwidth), efficiency
        )
        for name in ("h100", "b200")
    }
    for name, row in FROZEN["shapes"].items():
        assert closed_forms.schedule_of(row) == row["schedule"], name
        assert shape_of(name).weight_bytes == FROZEN["exact_work"][name]["weight_bytes"], name
    for name, prompts in FROZEN["live"]["engines"].items():
        model, gpu = name.split()
        for prompt, (first_ps, later_ps) in prompts.items():
            steps = [
                closed_forms.step_ps(shape_of(model), gpus[gpu], tokens, int(prompt) + index)
                for index, tokens in enumerate((int(prompt), 1, 1, 1))
            ]
            assert steps[0] == first_ps, name
            assert abs(sum(steps[1:]) / 3 - later_ps) < 1, name
    for name, frozen in FROZEN["layers_of_a_step_ns"]["rows"].items():
        model, phase, priced = name.split()
        tokens = int(phase.partition("-")[2] or 1)
        layers = closed_forms.layer_ns(
            shape_of(model), gpus["h100"], tokens, 4_097 if phase == "decode" else tokens,
            head_in_the_last=priced == "breakdown",
        )
        assert layers == frozen, name
