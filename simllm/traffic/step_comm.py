"""Per-step collective work (TP allreduces, MoE all-to-alls) from a step record.

Maps one :class:`~simllm.core.StepRecord` plus a per-rank
:class:`~simllm.compute.ModelDims` plus GOAL rank groups to the collective
traffic of that engine step.

Tensor parallel (:func:`step_tp_allreduces`): per transformer layer, the ring
allreduces :func:`layer_tp_allreduce_sites` reports for this step. A dense
layer has two (the attention output projection and the MLP output
projection); a layer whose rendered combine all-to-all returns its output has
only the attention one, because that combine already returns finished expert
vectors and no partial sum spans the TP group. The output of a shared expert
is such a partial sum, so a routed layer with one keeps the second reduction
for it. Each allreduce moves

    payload_bytes = record.total_new_tokens * dims.hidden_size * dims.dtype_bytes

which is the activation tensor of every token computed this step. A TP
world of size 1 (or a drain record with zero new tokens) produces no
operations.

Expert parallel (:func:`step_moe_alltoalls`): per routed layer, a dispatch
pairwise all-to-allv (tokens to their experts' owner ranks) followed by a
combine pairwise all-to-allv (expert outputs back). An optional captured
routing supply selects per-token destinations at an explicit placement epoch
and declares the one engine rank that owns this record's tokens. Its absence
uses the first EP rank as the documented single-engine source for a uniform
destination approximation.

This is a deliberately first-order model of step traffic; each
simplification is a numbered task in docs/modules/traffic.md:

- without a declared :class:`~simllm.traffic.StepCollectiveForm` a step has no
  sequence parallelism, and an expert group stands for a reducing all-to-all;
- `render_step_goal` retains the strict serial compatibility schedule;
  `lower_step_observations` instead preserves adapter-observed queues and
  dependency edges; VLLM-22 supplies the accepted Granite MoE producer;
- captured pipeline-stage attribution remains TRAF-8; declared forward
  stages compose through :class:`simllm.traffic.PipelineStepLowerer`;
- the MoE layer is rendered as one calc, then the TP allreduces, then
  dispatch and combine back to back, instead of splitting the layer's
  compute around the all-to-alls: TRAF-9.

Rendering reuses :func:`simllm.traffic.patterns.ring_allreduce` and
:func:`simllm.traffic.patterns.pairwise_all_to_allv` unchanged, so the GOAL
structures are exactly the patterns validated by the M1/M4/M5 studies.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import cache
from typing import Any

from simllm.compute import (
    ModelDims,
    layers_are_alike,
    routed_layers,
    shared_expert_width,
)
from simllm.core import (
    CollectiveWork,
    ComputeWork,
    ExecutionGraph,
    ExecutionObservations,
    ExecutionOperation,
    RequestPhase,
    StepRecord,
    collective_goal_tags,
    execution_graph_from_observations,
    validate_execution_graph,
)
from simllm.core.execution_io import effective_dependency_edges
from simllm.goal import GoalMessage, GoalTrace
from simllm.placement import RankMapper
from simllm.preplay.routing import RoutedToken
from simllm.traffic.collective_form import (
    ExpertExchange,
    SequenceParallelism,
    StepCollective,
    StepCollectiveForm,
    all_gather_collectives,
    split_reductions,
)
from simllm.traffic.collective_plan import (
    collective_plan_by_operation,
    collective_tag_count,
    plan_execution_graph_collectives,
    render_collective,
)
from simllm.traffic.locality import (
    DEFAULT_NVLINK_BANDWIDTH_BYTES_PER_SECOND,
    ClassifiedCommunicationPhase,
    CollectiveCommunicationPhase,
    DirectedCollectiveSegment,
    StepLocalityPlan,
    classify_step_locality,
)
from simllm.traffic.patterns import (
    ordered_pairwise_messages,
    pairwise_all_to_allv_frontiers,
    ring_allreduce,
)
from simllm.traffic.request_fidelity import (
    AggregatePairRow,
    RequestFidelityReport,
    RequestPairRow,
    compare_goal_request_attribution,
)
from simllm.traffic.routed_conservation import (
    ROUTED_EVIDENCE_CAPTURED,
    ROUTED_EVIDENCE_UNIFORM,
    RoutedConservationReport,
    RoutedPhaseTable,
    RoutedTokenOwnership,
    routed_moe_conservation_report,
)
from simllm.traffic.routed_moe import (
    RoutedExpertAssignment,
    RoutedMoeSupply,
    validate_routed_moe_supply,
)

#: the two allreduce sites of one transformer layer, in execution order
TP_ALLREDUCE_SITES = ("attention", "mlp")

#: the sites a layer executes when its combine all-to-all returns the output
EXPERT_PARALLEL_TP_ALLREDUCE_SITES = ("attention",)

#: the two all-to-allv phases of one MoE layer, in execution order
MOE_A2A_PHASES = ("dispatch", "combine")

MOE_LAYER_ORDERING_WHOLE_SERIAL = "whole-layer-serial"
MOE_LAYER_ORDERING_SPLIT = "split-around-alltoall"
MOE_LAYER_ORDERING_SHARED_OVERLAP = "split-with-shared-overlap"
MOE_LAYER_ORDERINGS = (
    MOE_LAYER_ORDERING_WHOLE_SERIAL,
    MOE_LAYER_ORDERING_SPLIT,
    MOE_LAYER_ORDERING_SHARED_OVERLAP,
)


def _require_nonneg_ns(name: str, value: object) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative, got {value}")
    return value


def _expand_layer_ns(
    name: str,
    value: int | Sequence[int],
    num_layers: int,
) -> tuple[int, ...]:
    if isinstance(value, int) and not isinstance(value, bool):
        checked = _require_nonneg_ns(name, value)
        return (checked,) * num_layers
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be an int or sequence of ints")
    items = tuple(_require_nonneg_ns(f"{name}[{i}]", v) for i, v in enumerate(value))
    if len(items) != num_layers:
        raise ValueError(
            f"{name} has length {len(items)}, expected num_layers={num_layers}"
        )
    return items


@dataclass(frozen=True)
class ResolvedMoeLayerComputeSplit:
    """Validated per-layer, per-rank MoE compute split in GOAL nanoseconds."""

    ordering: str
    pre_dispatch_ns: tuple[int, ...]
    routed_expert_by_rank_ns: tuple[dict[int, int], ...]
    shared_expert_ns: tuple[int, ...]
    post_combine_ns: tuple[int, ...]
    retain_mlp_tp_allreduce: bool


@dataclass(frozen=True)
class MoeLayerComputeSplit:
    """Explicit MoE layer compute decomposition around dispatch and combine (TRAF-9).

    ``ordering='whole-layer-serial'`` selects the legacy compatibility ordering
    (one whole-layer calc followed by TP all-reduces and back-to-back dispatch
    and combine). ``'split-around-alltoall'`` places ``pre_dispatch_ns`` and the
    attention TP all-reduce before ``dispatch``, places ``routed_expert_ns``
    (plus ``shared_expert_ns`` sequentially) between ``dispatch`` and
    ``combine``, and places any retained ``mlp`` TP all-reduce and
    ``post_combine_ns`` causally after ``combine``.
    ``'split-with-shared-overlap'`` forks ``shared_expert_ns`` concurrently
    across the ``dispatch -> routed_expert -> combine`` chain and joins both
    branches before any post-combine collective or next-layer compute.
    """

    ordering: str = MOE_LAYER_ORDERING_SPLIT
    pre_dispatch_ns: int | Sequence[int] = 0
    routed_expert_ns: (
        int
        | Sequence[int]
        | Mapping[int, int]
        | Sequence[Mapping[int, int]]
    ) = 0
    shared_expert_ns: int | Sequence[int] = 0
    post_combine_ns: int | Sequence[int] = 0
    retain_mlp_tp_allreduce: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.ordering, str) or not self.ordering.strip():
            raise ValueError("MoeLayerComputeSplit.ordering must be a nonblank string")
        if self.ordering not in MOE_LAYER_ORDERINGS:
            raise ValueError(
                f"ordering must be one of {MOE_LAYER_ORDERINGS}, got {self.ordering!r}"
            )
        if type(self.retain_mlp_tp_allreduce) is not bool:
            raise TypeError("retain_mlp_tp_allreduce must be a bool")
        # Eager scalar/sequence sign checks independent of dims.num_layers
        for field_name in ("pre_dispatch_ns", "shared_expert_ns", "post_combine_ns"):
            val = getattr(self, field_name)
            if isinstance(val, int) and not isinstance(val, bool):
                _require_nonneg_ns(field_name, val)
            elif isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                if not val:
                    raise ValueError(f"{field_name} sequence must not be empty")
                for idx, item in enumerate(val):
                    _require_nonneg_ns(f"{field_name}[{idx}]", item)
            else:
                raise TypeError(f"{field_name} must be an int or sequence of ints")
        if self.ordering == MOE_LAYER_ORDERING_SHARED_OVERLAP:
            s_val = self.shared_expert_ns
            all_zero = (
                s_val == 0
                if isinstance(s_val, int)
                else all(item == 0 for item in s_val)
            )
            if all_zero:
                raise ValueError(
                    "ordering='split-with-shared-overlap' requires positive "
                    "shared_expert_ns on at least one layer"
                )
        r_val = self.routed_expert_ns
        if isinstance(r_val, int) and not isinstance(r_val, bool):
            _require_nonneg_ns("routed_expert_ns", r_val)
        elif isinstance(r_val, Mapping):
            for rank_key, ns_val in r_val.items():
                _require_nonneg_ns(f"routed_expert_ns[{rank_key!r}]", ns_val)
        elif isinstance(r_val, Sequence) and not isinstance(r_val, (str, bytes)):
            if not r_val:
                raise ValueError("routed_expert_ns sequence must not be empty")
            for idx, item in enumerate(r_val):
                if isinstance(item, Mapping):
                    for rank_key, ns_val in item.items():
                        _require_nonneg_ns(
                            f"routed_expert_ns[{idx}][{rank_key!r}]", ns_val
                        )
                else:
                    _require_nonneg_ns(f"routed_expert_ns[{idx}]", item)
        else:
            raise TypeError(
                "routed_expert_ns must be an int, per-rank mapping, or per-layer sequence"
            )

    def resolve_for_step(
        self,
        dims: ModelDims,
        ep_ranks: Sequence[int] | None,
    ) -> ResolvedMoeLayerComputeSplit:
        if dims.num_experts is None or dims.num_experts <= 0:
            raise ValueError(
                "MoeLayerComputeSplit requires MoE ModelDims with num_experts > 0"
            )
        if len(routed_layers(dims)) < dims.num_layers:
            raise ValueError(
                "MoeLayerComputeSplit gives every layer the stages of a routed one; "
                "dims with a dense layer need stages of its own (TRAF-102)"
            )
        ep_tuple = () if ep_ranks is None else tuple(ep_ranks)
        if len(ep_tuple) < 2:
            raise ValueError(
                "MoeLayerComputeSplit requires at least two ep_ranks participants"
            )
        num_layers = dims.num_layers
        pre = _expand_layer_ns("pre_dispatch_ns", self.pre_dispatch_ns, num_layers)
        shared = _expand_layer_ns("shared_expert_ns", self.shared_expert_ns, num_layers)
        post = _expand_layer_ns("post_combine_ns", self.post_combine_ns, num_layers)

        r_val = self.routed_expert_ns
        routed_by_layer: list[dict[int, int]] = []
        if isinstance(r_val, int) and not isinstance(r_val, bool):
            checked = _require_nonneg_ns("routed_expert_ns", r_val)
            for _ in range(num_layers):
                routed_by_layer.append({rank: checked for rank in ep_tuple})
        elif isinstance(r_val, Mapping):
            missing = [rank for rank in ep_tuple if rank not in r_val]
            if missing:
                raise ValueError(
                    f"routed_expert_ns mapping omits active EP ranks {missing}"
                )
            per_rank = {
                rank: _require_nonneg_ns(f"routed_expert_ns[{rank}]", r_val[rank])
                for rank in ep_tuple
            }
            for _ in range(num_layers):
                routed_by_layer.append(dict(per_rank))
        else:
            assert isinstance(r_val, Sequence)
            if all(isinstance(item, Mapping) for item in r_val):
                if len(r_val) != num_layers:
                    raise ValueError(
                        f"routed_expert_ns has length {len(r_val)}, expected "
                        f"num_layers={num_layers}"
                    )
                for layer_idx, mapping in enumerate(r_val):
                    assert isinstance(mapping, Mapping)
                    missing = [rank for rank in ep_tuple if rank not in mapping]
                    if missing:
                        raise ValueError(
                            f"routed_expert_ns[{layer_idx}] omits active EP ranks {missing}"
                        )
                    routed_by_layer.append(
                        {
                            rank: _require_nonneg_ns(
                                f"routed_expert_ns[{layer_idx}][{rank}]",
                                mapping[rank],
                            )
                            for rank in ep_tuple
                        }
                    )
            elif len(r_val) == len(ep_tuple) and len(r_val) != num_layers and all(
                isinstance(item, int) and not isinstance(item, bool) for item in r_val
            ):
                per_rank = {
                    rank: _require_nonneg_ns(f"routed_expert_ns[{idx}]", item)
                    for idx, (rank, item) in enumerate(zip(ep_tuple, r_val, strict=True))
                }
                for _ in range(num_layers):
                    routed_by_layer.append(dict(per_rank))
            else:
                layer_scalars = _expand_layer_ns("routed_expert_ns", r_val, num_layers)  # type: ignore[arg-type]
                for val in layer_scalars:
                    routed_by_layer.append({rank: val for rank in ep_tuple})

        return ResolvedMoeLayerComputeSplit(
            ordering=self.ordering,
            pre_dispatch_ns=pre,
            routed_expert_by_rank_ns=tuple(routed_by_layer),
            shared_expert_ns=shared,
            post_combine_ns=post,
            retain_mlp_tp_allreduce=self.retain_mlp_tp_allreduce,
        )


def renders_expert_combine(
    record: StepRecord,
    dims: ModelDims,
    ep_ranks: Sequence[int] | None,
    *,
    routed_supply: RoutedMoeSupply | None = None,
    activation_precision: MoeActivationPrecision | None = None,
) -> bool:
    """Whether this step renders a combine that returns a routed layer's MLP output.

    This is the single authority for the question, and
    :func:`step_moe_alltoalls` takes its own early exits from it, so the
    combine inventory and the allreduce site inventory cannot disagree about
    whether a layer's output arrives over the fabric.

    False for dims without a routed layer, for an expert-parallel group below two
    ranks, for a zero-new-token drain record, and for the one degenerate case of
    the uniform approximation: when ``total_new_tokens * top_k * hidden_size *
    dtype_bytes`` floors to zero bytes per ordered pair, that approximation
    renders no all-to-all at all, so nothing returns the layer output and the
    reduction stays on the tensor-parallel allreduce. A captured
    ``RoutedMoeSupply`` has no such floor: its messages carry one whole hidden
    vector each, so a routed step with tokens always renders its combine, even
    when every destination is local and the pair table is empty.
    """

    if not isinstance(record, StepRecord):
        raise TypeError("record must be a StepRecord")
    if not isinstance(dims, ModelDims):
        raise TypeError("dims must be ModelDims")
    if activation_precision is not None and not isinstance(
        activation_precision, MoeActivationPrecision
    ):
        raise TypeError("activation_precision must be a MoeActivationPrecision")
    ranks = () if ep_ranks is None else tuple(ep_ranks)
    if not routed_layers(dims) or len(ranks) < 2:
        return False
    if record.total_new_tokens <= 0:
        return False
    if routed_supply is not None:
        return True
    element_width = (
        dims.dtype_bytes
        if activation_precision is None
        else min(
            activation_precision.dispatch_bytes_per_element,
            activation_precision.combine_bytes_per_element,
        )
    )
    per_pair = (
        record.total_new_tokens * dims.top_k * dims.hidden_size * element_width
    ) // len(ranks)
    return per_pair > 0


def layer_tp_allreduce_sites(
    record: StepRecord,
    dims: ModelDims,
    *,
    ep_ranks: Sequence[int] | None = None,
    routed_supply: RoutedMoeSupply | None = None,
    activation_precision: MoeActivationPrecision | None = None,
    layer: int | None = None,
) -> tuple[str, ...]:
    """The tensor-parallel allreduce sites one layer of this step executes.

    ``layer`` may be left out if all layers are dense or all are routed.

    Every layer reduces its MLP output exactly once, and the site rule names
    which mechanism does it. A dense layer reduces twice overall, after the
    attention output projection and after the MLP down projection, because
    both are row-parallel and every rank holds a partial sum. A layer whose
    output arrives through a rendered combine all-to-all reduces once, after
    attention: that combine returns finished expert vectors and the token's
    home rank forms the layer output by a local weighted sum, so no partial
    sum spans the tensor-parallel group and an mlp-site allreduce would be a
    double count.

    The condition is exactly :func:`renders_expert_combine`, so the invariant
    holds for every representable input including the degenerate uniform case
    where the per-pair share floors to zero bytes and no all-to-all is
    rendered at all.

    Declaring the expert-parallel group to a renderer asserts all-to-all
    expert parallelism with a reducing combine, which is a narrower claim than
    expert parallelism. In the pinned vLLM 0.26.0 two conditions must both
    hold. ``model_executor/layers/fused_moe/config.py:1052-1055`` makes
    ``use_all2all_kernels`` require ``use_ep`` AND one of ``dp_size > 1``,
    ``pcp_size > 1`` or sequence parallelism, so a ``tp=8, ep=8, dp=1`` shape
    runs naive expert parallelism with no all-to-all at all. And the selected
    backend must actually reduce: ``config/parallel.py:186`` defaults
    ``all2all_backend`` to ``allgather_reducescatter``, whose prepare-finalize
    returns ``output_is_reduced()`` False
    (``model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py:109``
    and ``:242``), while the deepep, mori, nixl and flashinfer families return
    True. In either non-reducing case
    ``model_executor/layers/fused_moe/runner/moe_runner.py:436-465``
    all-reduces the fused output over the tensor-parallel group, and that
    shape is rendered by NOT declaring the group: two allreduce sites and no
    all-to-all. The vLLM producer classifies both conditions before binding a
    group, and a :class:`StepCollectiveForm` states the exchange outright. The
    allgather and reduce-scatter of the default backend, with or without
    sequence parallelism, have their own inventory in
    :func:`gathering_step_collectives`; this rule does not apply to them.

    A shared expert (:class:`~simllm.compute.MixedModelDims`) is row-parallel
    over the tensor-parallel group whatever the experts do. The reducing
    all-to-all does not carry its output, so the layer all-reduces it on its
    own, after the exchange
    (``model_executor/layers/fused_moe/runner/moe_runner.py:416-433``), and
    keeps both sites.

    An expert-parallel group that leaves ``moe_tp`` above 1 is not expressible
    (TRAF-35) and not guessed here.
    """

    routed = routed_layers(dims)
    if layer is None:
        if not layers_are_alike(dims):
            raise ValueError(
                "dense and routed layers have different allreduce sites; name the layer"
            )
        layer = 0
    elif type(layer) is not int or not 0 <= layer < dims.num_layers:
        raise ValueError(f"layer {layer!r} is not one of the {dims.num_layers} of the model")
    if (
        layer in routed
        and not shared_expert_width(dims)
        and renders_expert_combine(
            record,
            dims,
            ep_ranks,
            routed_supply=routed_supply,
            activation_precision=activation_precision,
        )
    ):
        return EXPERT_PARALLEL_TP_ALLREDUCE_SITES
    return TP_ALLREDUCE_SITES


def _planned_collective_work(
    record: StepRecord,
    dims: ModelDims,
    tp_ranks: Sequence[int],
    ep_ranks: Sequence[int] | None,
    routed_supply: RoutedMoeSupply | None,
    activation_precision: MoeActivationPrecision | None = None,
) -> dict[tuple[str, int, str], tuple[CollectiveWork, int]]:
    """Return traffic-owned collective work indexed by semantic call site."""

    planned: dict[tuple[str, int, str], tuple[CollectiveWork, int]] = {}
    for operation in step_tp_allreduces(
        record,
        dims,
        tp_ranks,
        ep_ranks=ep_ranks,
        routed_supply=routed_supply,
        activation_precision=activation_precision,
    ):
        key = ("tp", operation.layer, operation.site)
        planned[key] = (
            CollectiveWork(
                collective="all-reduce",
                ranks=operation.ranks,
                payload_bytes=operation.payload_bytes,
                algorithm_hint="ring",
                channel_hint=operation.site,
            ),
            0,
        )
    for operation in step_moe_alltoalls(
        record,
        dims,
        ep_ranks if ep_ranks is not None else (),
        routed_supply=routed_supply,
        activation_precision=activation_precision,
    ):
        key = ("moe", operation.layer, operation.phase)
        planned[key] = (
            CollectiveWork(
                collective="all-to-allv",
                ranks=operation.ranks,
                payload_bytes=operation.per_pair_bytes,
                algorithm_hint="pairwise",
                channel_hint=operation.phase,
                pair_payload_bytes=operation.pair_payload_bytes,
                request_pair_payload_bytes=operation.request_pair_payload_bytes,
            ),
            operation.placement_epoch,
        )
    return planned


def _observed_collective_key(
    operation: ExecutionOperation,
    index: int,
) -> tuple[str, int, str]:
    work = operation.work
    assert isinstance(work, CollectiveWork)
    layer = operation.correlation.layer
    if layer is None:
        raise ValueError(
            f"observations.operations[{index}]: collective needs correlation.layer"
        )
    site = work.channel_hint
    if site is None:
        raise ValueError(
            f"observations.operations[{index}]: collective needs a semantic "
            "channel_hint site"
        )
    if work.collective == "all-reduce":
        return ("tp", layer, site)
    if work.collective == "all-to-allv":
        return ("moe", layer, site)
    raise ValueError(
        f"observations.operations[{index}]: unsupported step collective "
        f"{work.collective!r}"
    )


def _validate_observed_collective(
    observed: ExecutionOperation,
    planned: CollectiveWork,
    placement_epoch: int,
    index: int,
) -> None:
    work = observed.work
    assert isinstance(work, CollectiveWork)
    path = f"observations.operations[{index}]"
    if work.ranks != planned.ranks:
        raise ValueError(f"{path}: collective ranks disagree with the step plan")
    if observed.rank not in planned.ranks:
        raise ValueError(f"{path}: collective anchor rank is outside the step plan")
    semantic_pairwise_marker = (
        work.collective == "all-to-allv"
        and work.payload_bytes == 0
        and not work.pair_payload_bytes
    )
    if work.payload_bytes != planned.payload_bytes and not semantic_pairwise_marker:
        raise ValueError(f"{path}: collective payload disagrees with the step plan")
    if work.pair_payload_bytes not in ((), planned.pair_payload_bytes):
        raise ValueError(f"{path}: collective pair payloads disagree with the step plan")
    if work.request_pair_payload_bytes not in ((), planned.request_pair_payload_bytes):
        raise ValueError(
            f"{path}: collective request attribution disagrees with the step plan"
        )
    if work.algorithm_hint not in (None, planned.algorithm_hint):
        raise ValueError(f"{path}: collective algorithm disagrees with the traffic plan")
    if observed.placement_epoch not in (0, placement_epoch):
        raise ValueError(f"{path}: placement epoch disagrees with the traffic plan")


def _observed_microbatch_records(
    record: StepRecord,
    observations: ExecutionObservations,
) -> dict[int | None, StepRecord]:
    """Return the request partition declared by collective correlations."""

    request_ids_by_microbatch: dict[int, tuple[str, ...]] = {}
    saw_unbatched_collective = False
    for index, operation in enumerate(observations.operations):
        if not isinstance(operation.work, CollectiveWork):
            continue
        microbatch = operation.correlation.microbatch
        if microbatch is None:
            saw_unbatched_collective = True
            continue
        if isinstance(microbatch, bool) or not isinstance(microbatch, int):
            raise TypeError(
                f"observations.operations[{index}]: microbatch must be an integer"
            )
        if microbatch < 0:
            raise ValueError(
                f"observations.operations[{index}]: microbatch must be nonnegative"
            )
        request_ids = operation.correlation.request_ids
        if not request_ids:
            raise ValueError(
                f"observations.operations[{index}]: microbatch collective needs "
                "request correlation"
            )
        previous = request_ids_by_microbatch.setdefault(microbatch, request_ids)
        if previous != request_ids:
            raise ValueError(
                f"observations.operations[{index}]: microbatch {microbatch} "
                "request correlation is inconsistent"
            )

    if not request_ids_by_microbatch:
        return {None: record}
    if saw_unbatched_collective:
        raise ValueError("observations mix batched and unbatched collective sites")
    indices = tuple(sorted(request_ids_by_microbatch))
    if indices != tuple(range(len(indices))):
        raise ValueError("observations microbatch indices must be contiguous from zero")

    scheduled_by_id = {
        request.request_id: request for request in record.scheduled
    }
    if len(scheduled_by_id) != len(record.scheduled):
        raise ValueError("record.scheduled contains duplicate request identities")
    flattened = tuple(
        request_id
        for microbatch in indices
        for request_id in request_ids_by_microbatch[microbatch]
    )
    expected = tuple(request.request_id for request in record.scheduled)
    if flattened != expected:
        raise ValueError(
            "observed microbatches must partition scheduled requests in source order"
        )

    records: dict[int | None, StepRecord] = {}
    for microbatch in indices:
        request_ids = request_ids_by_microbatch[microbatch]
        records[microbatch] = StepRecord(
            step_index=record.step_index,
            virtual_time_ps=record.virtual_time_ps,
            scheduled=[scheduled_by_id[request_id] for request_id in request_ids],
        )
    return records


def _planned_collective_instances(
    record: StepRecord,
    dims: ModelDims,
    tp_ranks: Sequence[int],
    ep_ranks: Sequence[int] | None,
    routed_supply: RoutedMoeSupply | None,
    observations: ExecutionObservations,
    activation_precision: MoeActivationPrecision | None = None,
) -> tuple[
    dict[tuple[int | None, str, int, str], tuple[CollectiveWork, int]],
    dict[int | None, StepRecord],
]:
    batch_records = _observed_microbatch_records(record, observations)
    planned: dict[
        tuple[int | None, str, int, str], tuple[CollectiveWork, int]
    ] = {}
    for microbatch, batch_record in batch_records.items():
        for key, value in _planned_collective_work(
            batch_record,
            dims,
            tp_ranks,
            ep_ranks,
            routed_supply,
            activation_precision=activation_precision,
        ).items():
            planned[(microbatch, *key)] = value
    return planned, batch_records


def _aggregate_request_rows(
    rows: Sequence[tuple[str, int, int, int]],
) -> tuple[tuple[int, int, int], ...]:
    totals: dict[tuple[int, int], int] = {}
    for _, source, destination, size in rows:
        pair = (source, destination)
        totals[pair] = totals.get(pair, 0) + size
    return tuple(
        (source, destination, size)
        for (source, destination), size in sorted(totals.items())
    )


def _validate_microbatch_partition(
    record: StepRecord,
    dims: ModelDims,
    tp_ranks: Sequence[int],
    ep_ranks: Sequence[int] | None,
    routed_supply: RoutedMoeSupply | None,
    batch_records: dict[int | None, StepRecord],
    planned: dict[tuple[int | None, str, int, str], tuple[CollectiveWork, int]],
    activation_precision: MoeActivationPrecision | None = None,
) -> None:
    if set(batch_records) == {None}:
        return
    full = _planned_collective_work(
        record,
        dims,
        tp_ranks,
        ep_ranks,
        routed_supply,
        activation_precision=activation_precision,
    )
    microbatches = tuple(sorted(key for key in batch_records if key is not None))
    for semantic_key, (full_work, _) in full.items():
        works = [planned[(microbatch, *semantic_key)][0] for microbatch in microbatches]
        if full_work.pair_payload_bytes:
            request_rows = tuple(
                sorted(
                    row
                    for work in works
                    for row in work.request_pair_payload_bytes
                )
            )
            if request_rows != full_work.request_pair_payload_bytes:
                raise ValueError(
                    f"observed microbatch request partition loses bytes at {semantic_key!r}"
                )
            if _aggregate_request_rows(request_rows) != full_work.pair_payload_bytes:
                raise ValueError(
                    f"observed microbatch aggregate partition loses bytes at {semantic_key!r}"
                )
        elif sum(work.payload_bytes for work in works) != full_work.payload_bytes:
            raise ValueError(
                f"observed microbatch scalar partition loses bytes at {semantic_key!r}"
            )


#: an observation whose all-to-allv sites carry no directed byte table
OBSERVED_NO_BYTE_EVIDENCE = "no-byte-evidence"
#: an observation whose all-to-allv sites all carry a directed byte table
OBSERVED_PAIR_TABLE_EVIDENCE = "observed-pair-table"
#: an observation carrying byte tables on some routed sites and not others
OBSERVED_MIXED_BYTE_EVIDENCE = "mixed"
#: an observation with no routed site at all
OBSERVED_ABSENT_BYTE_EVIDENCE = "absent"


def observed_routed_byte_evidence(observations: ExecutionObservations) -> str:
    """Name what routed byte evidence an observation carries, if any.

    The Granite producer emits zero-byte semantic all-to-allv markers, which
    are a legitimate way to identify a call site without claiming its bytes.
    They are not byte evidence, and naming that explicitly keeps a study from
    citing the marker path as a byte-correctness guard.
    """

    if not isinstance(observations, ExecutionObservations):
        raise TypeError("observations must be ExecutionObservations")
    with_table = 0
    without_table = 0
    for operation in observations.operations:
        work = operation.work
        if not isinstance(work, CollectiveWork) or work.collective != "all-to-allv":
            continue
        if work.pair_payload_bytes or work.request_pair_payload_bytes:
            with_table += 1
        else:
            without_table += 1
    if not with_table and not without_table:
        return OBSERVED_ABSENT_BYTE_EVIDENCE
    if with_table and without_table:
        return OBSERVED_MIXED_BYTE_EVIDENCE
    return (
        OBSERVED_PAIR_TABLE_EVIDENCE if with_table else OBSERVED_NO_BYTE_EVIDENCE
    )


def _routed_phase_tables(
    operations: Sequence[MoeAllToAll],
) -> tuple[RoutedPhaseTable, ...]:
    return tuple(
        RoutedPhaseTable(
            layer=operation.layer,
            phase=operation.phase,
            pair_payload_bytes=operation.pair_payload_bytes,
            request_pair_payload_bytes=operation.request_pair_payload_bytes,
        )
        for operation in operations
    )


def routed_moe_conservation(
    record: StepRecord,
    dims: ModelDims,
    ep_ranks: Sequence[int] | None,
    routed_supply: RoutedMoeSupply | None,
    *,
    activation_precision: MoeActivationPrecision | None = None,
) -> RoutedConservationReport | None:
    """Check the step's routed byte plan against independent token ownership.

    Returns ``None`` when the step plans no MoE traffic. The ownership side is
    built from the record's per-request scheduled token counts, the declared
    engine rank and the model geometry, none of which comes from the per-token
    routing walk that produced the byte table.
    """

    if activation_precision is not None and not isinstance(
        activation_precision, MoeActivationPrecision
    ):
        raise TypeError("activation_precision must be a MoeActivationPrecision")
    ranks = tuple(ep_ranks) if ep_ranks is not None else ()
    if not ranks:
        return None
    operations = step_moe_alltoalls(
        record,
        dims,
        ranks,
        routed_supply=routed_supply,
        activation_precision=activation_precision,
    )
    if not operations:
        return None
    dispatch_elem = (
        dims.dtype_bytes
        if activation_precision is None
        else activation_precision.dispatch_bytes_per_element
    )
    combine_vector_bytes = (
        None
        if activation_precision is None
        else dims.hidden_size * activation_precision.combine_bytes_per_element
    )
    ownership = RoutedTokenOwnership(
        engine_rank=(
            routed_supply.engine_rank if routed_supply is not None else ranks[0]
        ),
        request_token_counts=tuple(
            (request.request_id, request.num_new_tokens)
            for request in record.scheduled
            if request.num_new_tokens > 0
        ),
        num_layers=len(routed_layers(dims)),
        top_k=dims.top_k,
        vector_bytes=dims.hidden_size * dispatch_elem,
        combine_vector_bytes=combine_vector_bytes,
    )
    return routed_moe_conservation_report(
        _routed_phase_tables(operations),
        ownership,
        ranks,
        evidence_mode=(
            ROUTED_EVIDENCE_CAPTURED
            if routed_supply is not None
            else ROUTED_EVIDENCE_UNIFORM
        ),
    )


def lower_step_observations(
    record: StepRecord,
    dims: ModelDims,
    tp_ranks: Sequence[int],
    observations: ExecutionObservations,
    *,
    ep_ranks: Sequence[int] | None = None,
    routed_supply: RoutedMoeSupply | None = None,
    activation_precision: MoeActivationPrecision | None = None,
    attach_collective_plan: bool = True,
) -> ExecutionGraph:
    """Bind adapter-observed ordering to traffic-planned collective work.

    The adapter owns tuple order, logical queues, explicit dependency edges,
    timing gates, priorities, correlations, and the completion frontier. Its
    collective observations identify a semantic call site with
    ``correlation.layer`` and ``CollectiveWork.channel_hint``. The traffic
    planner verifies the observed group and bytes, selects the algorithm, and
    supplies routed pair tables and placement epochs. Compute work passes
    through byte for byte.

    Every collective planned from each observed microbatch must be observed
    exactly once. Repeated semantic sites are legal only across distinct,
    request-partitioned microbatches, whose traffic must recombine to the
    full-step plan exactly.

    An observation may identify a routed call site with a zero-byte semantic
    marker instead of a directed byte table; use
    :func:`observed_routed_byte_evidence` to name which it did. That marker is
    not byte evidence and does not stand in for one, so the full-step routed
    plan always passes through :func:`routed_moe_conservation`, whose ownership
    side is independent of the routing walk that produced the plan.

    The returned standard :class:`ExecutionGraph` leaves realized concurrency to
    :class:`~simllm.core.DeviceRuntime`; this function has no timing or overlap
    parameter.

    ``attach_collective_plan`` defaults to True, so the returned graph carries
    the immutable traffic-owned :class:`~simllm.core.CollectivePlan` for every
    collective and the runtime never reconstructs one. Setting it False is the
    explicit compatibility bypass: the graph then has no plan, serializes to
    the accepted v1 wire form without the ``collective_plans`` field, and the
    runtime falls back to its own semantic expansion.
    """

    if not isinstance(record, StepRecord):
        raise TypeError("record must be a StepRecord")
    if not isinstance(dims, ModelDims):
        raise TypeError("dims must be ModelDims")
    if not isinstance(observations, ExecutionObservations):
        raise TypeError("observations must be ExecutionObservations")
    if not isinstance(observations.operations, tuple):
        raise TypeError("observations.operations must be a tuple")
    if not isinstance(observations.completion_operation_ids, tuple):
        raise TypeError("observations.completion_operation_ids must be a tuple")
    if activation_precision is not None and not isinstance(
        activation_precision, MoeActivationPrecision
    ):
        raise TypeError("activation_precision must be a MoeActivationPrecision")

    planned, batch_records = _planned_collective_instances(
        record,
        dims,
        tp_ranks,
        ep_ranks,
        routed_supply,
        observations,
        activation_precision=activation_precision,
    )
    _validate_microbatch_partition(
        record,
        dims,
        tp_ranks,
        ep_ranks,
        routed_supply,
        batch_records,
        planned,
        activation_precision=activation_precision,
    )
    conservation = routed_moe_conservation(
        record,
        dims,
        ep_ranks,
        routed_supply,
        activation_precision=activation_precision,
    )
    if conservation is not None:
        conservation.require_conserved()
    lowered: list[ExecutionOperation] = []
    observed_keys: set[tuple[int | None, str, int, str]] = set()
    for index, operation in enumerate(observations.operations):
        if not isinstance(operation, ExecutionOperation):
            raise TypeError(
                f"observations.operations[{index}] must be an ExecutionOperation"
            )
        if isinstance(operation.work, ComputeWork):
            lowered.append(operation)
            continue
        if not isinstance(operation.work, CollectiveWork):
            raise TypeError(
                f"observations.operations[{index}]: step lowering supports only "
                "ComputeWork and CollectiveWork"
            )
        key = (
            operation.correlation.microbatch,
            *_observed_collective_key(operation, index),
        )
        if key in observed_keys:
            raise ValueError(
                f"observations.operations[{index}]: duplicate collective site {key!r}"
            )
        try:
            planned_work, placement_epoch = planned[key]
        except KeyError as exc:
            raise ValueError(
                f"observations.operations[{index}]: collective site {key!r} "
                "is absent from the step plan"
            ) from exc
        _validate_observed_collective(
            operation,
            planned_work,
            placement_epoch,
            index,
        )
        lowered.append(
            replace(
                operation,
                work=planned_work,
                placement_epoch=placement_epoch,
            )
        )
        observed_keys.add(key)

    missing = sorted(set(planned) - observed_keys)
    if missing:
        raise ValueError(f"observations: missing planned collective sites {missing!r}")
    graph = execution_graph_from_observations(
        record,
        ExecutionObservations(
            operations=tuple(lowered),
            completion_operation_ids=observations.completion_operation_ids,
        ),
    )
    if not attach_collective_plan:
        return graph
    return plan_execution_graph_collectives(graph)


@dataclass(frozen=True)
class TpAllReduce:
    """One tensor-parallel allreduce of one layer of one step."""

    layer: int
    #: "attention" or "mlp"
    site: str
    ranks: tuple[int, ...]
    payload_bytes: int
    #: whether it follows the expert exchange of its layer, as a shared expert's does
    after_exchange: bool = False


def step_tp_allreduces(
    record: StepRecord,
    dims: ModelDims,
    tp_ranks: Sequence[int],
    *,
    ep_ranks: Sequence[int] | None = None,
    routed_supply: RoutedMoeSupply | None = None,
    retain_mlp_site: bool = False,
    activation_precision: MoeActivationPrecision | None = None,
) -> list[TpAllReduce]:
    """The step's TP collectives, empty when the step produces no traffic.

    Each layer contributes the sites :func:`layer_tp_allreduce_sites` reports
    for it, in execution order, so a layer whose rendered combine all-to-all
    returns its whole output contributes the attention site only.
    Omitting ``ep_ranks`` declares no reducing all-to-all and keeps both
    sites, which is also the correct rendering of naive expert parallelism.
    Pass the same ``routed_supply`` the MoE renderer receives, so both
    inventories answer :func:`renders_expert_combine` identically.

    Empty means either a TP world of size 1 (nothing to reduce across) or a
    record with zero new tokens (a drain record carrying only completions).
    """
    ranks = tuple(tp_ranks)
    if len(ranks) < 2:
        return []
    payload = record.total_new_tokens * dims.hidden_size * dims.dtype_bytes
    if payload <= 0:
        return []
    routed = frozenset(routed_layers(dims))
    # all layers of one kind have the same sites, so one of each kind is asked
    sites = {
        kind: TP_ALLREDUCE_SITES
        if retain_mlp_site
        else layer_tp_allreduce_sites(
            record,
            dims,
            ep_ranks=ep_ranks,
            routed_supply=routed_supply,
            activation_precision=activation_precision,
            layer=layer,
        )
        for kind, layer in {layer in routed: layer for layer in range(dims.num_layers)}.items()
    }
    shared = shared_expert_width(dims) > 0
    return [
        TpAllReduce(
            layer=layer,
            site=site,
            ranks=ranks,
            payload_bytes=payload,
            after_exchange=shared and layer in routed and site == "mlp",
        )
        for layer in range(dims.num_layers)
        for site in sites[layer in routed]
    ]


@dataclass(frozen=True)
class MoeAllToAll:
    """One MoE all-to-allv phase of one layer of one step."""

    layer: int
    #: "dispatch" or "combine"
    phase: str
    ranks: tuple[int, ...]
    #: bytes each rank sends to EACH other rank (uniform routing)
    per_pair_bytes: int
    #: sparse ordered-pair bytes when captured routing is authoritative
    pair_payload_bytes: tuple[tuple[int, int, int], ...] = ()
    #: read-only request partition of the sparse ordered-pair table
    request_pair_payload_bytes: tuple[tuple[str, int, int, int], ...] = ()
    #: expert ownership epoch used to derive the sparse table
    placement_epoch: int = 0


@dataclass(frozen=True)
class MoeActivationPrecision:
    """Element widths for routed dispatch and returned combine activations."""

    dispatch_bytes_per_element: int
    combine_bytes_per_element: int

    def __post_init__(self) -> None:
        for field_name, value in (
            ("dispatch_bytes_per_element", self.dispatch_bytes_per_element),
            ("combine_bytes_per_element", self.combine_bytes_per_element),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer")


class MoeMessageGrouping(str, Enum):
    """Declared coalescing rule for captured MoE message replay."""

    PER_TOKEN = "per-token"
    PER_EXPERT_GROUP = "per-expert-group"


@dataclass(frozen=True)
class RoutedMoeMessage:
    """One request-owned message and its captured routing positions."""

    request_id: str
    source_rank: int
    destination_rank: int
    payload_bytes: int
    routing_ordinals: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("message.request_id: expected a nonblank string")
        for field_name, value in (
            ("source_rank", self.source_rank),
            ("destination_rank", self.destination_rank),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"message.{field_name}: expected a nonnegative integer")
        if self.source_rank == self.destination_rank:
            raise ValueError("message ranks must differ")
        if (
            isinstance(self.payload_bytes, bool)
            or not isinstance(self.payload_bytes, int)
            or self.payload_bytes <= 0
        ):
            raise ValueError("message.payload_bytes: expected a positive integer")
        if not isinstance(self.routing_ordinals, tuple) or not self.routing_ordinals:
            raise ValueError("message.routing_ordinals: expected a nonempty tuple")
        for index, ordinal in enumerate(self.routing_ordinals):
            if not isinstance(ordinal, tuple) or len(ordinal) != 2:
                raise TypeError(
                    f"message.routing_ordinals[{index}]: expected a two-item tuple"
                )
            if any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in ordinal
            ):
                raise ValueError(
                    f"message.routing_ordinals[{index}]: expected nonnegative integers"
                )
        if len(self.routing_ordinals) != len(set(self.routing_ordinals)):
            raise ValueError("message.routing_ordinals: duplicate routing position")


@dataclass(frozen=True)
class MoeMessageSequence:
    """One ordered captured-message phase plus aggregate projections."""

    layer: int
    phase: str
    ranks: tuple[int, ...]
    grouping: MoeMessageGrouping
    messages: tuple[RoutedMoeMessage, ...]
    pair_payload_bytes: tuple[tuple[int, int, int], ...]
    request_pair_payload_bytes: tuple[tuple[str, int, int, int], ...]
    placement_epoch: int

    def __post_init__(self) -> None:
        if self.phase not in MOE_A2A_PHASES:
            raise ValueError("sequence.phase: expected dispatch or combine")
        if not isinstance(self.grouping, MoeMessageGrouping):
            raise TypeError("sequence.grouping: expected MoeMessageGrouping")
        if not self.messages:
            raise ValueError("sequence.messages: expected at least one message")


@dataclass(frozen=True)
class _ScheduledRoutedRequest:
    request_id: str
    tokens: tuple[RoutedToken, ...] = ()
    arena_token_indices: tuple[int, ...] = ()
    phase_token_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class _RoutedMoeDispatchLayer:
    """One layer of ordered dispatch contributions from the engine owner."""

    layer: int
    ranks: tuple[int, ...]
    messages: tuple[RoutedMoeMessage, ...]
    placement_epoch: int
    expert_assignments: tuple[RoutedExpertAssignment, ...] = ()


@dataclass(frozen=True)
class RoutedMoeLayerWork:
    """Compute rows and traffic projected from one selected routed layer."""

    layer: int
    placement_epoch: int
    ranks: tuple[int, ...]
    expert_assignments: tuple[RoutedExpertAssignment, ...]
    dispatch: MoeAllToAll
    combine: MoeAllToAll

    def expert_rows(self, rank: int) -> tuple[tuple[int, int], ...]:
        if rank not in self.ranks:
            raise ValueError("expert owner rank is outside the selected group")
        counts: dict[int, int] = {}
        for assignment in self.expert_assignments:
            if assignment.owner_rank == rank:
                counts[assignment.expert_id] = counts.get(assignment.expert_id, 0) + 1
        return tuple(sorted(counts.items()))


def _scheduled_routed_tokens(
    record: StepRecord,
    supply: RoutedMoeSupply,
) -> tuple[_ScheduledRoutedRequest, ...]:

    request_ids = [request.request_id for request in record.scheduled]
    if len(request_ids) != len(set(request_ids)):
        raise ValueError("record.scheduled: duplicate request identity")
    requests: list[_ScheduledRoutedRequest] = []
    token_count = 0
    for index, scheduled in enumerate(record.scheduled):
        path = f"record.scheduled[{index}]"
        if isinstance(scheduled.num_new_tokens, bool) or not isinstance(
            scheduled.num_new_tokens, int
        ):
            raise TypeError(f"{path}.num_new_tokens: expected an integer")
        if scheduled.num_new_tokens < 0:
            raise ValueError(f"{path}.num_new_tokens: expected a nonnegative integer")
        if isinstance(scheduled.context_length, bool) or not isinstance(
            scheduled.context_length, int
        ):
            raise TypeError(f"{path}.context_length: expected an integer")
        if supply.routed_experts is not None:
            try:
                routed_request = supply.routed_experts.by_request_id(
                    scheduled.request_id
                )
            except KeyError as exc:
                raise ValueError(
                    f"{path}.request_id: absent from routed-experts projection"
                ) from exc
            prompt_token_count = routed_request.prompt_token_count
        else:
            arena = supply.routing_arena
            lifetimes = supply.lifetimes
            assert arena is not None and lifetimes is not None
            try:
                arena_request = arena.by_request_id(scheduled.request_id)
                lifetime = lifetimes.by_request_id(scheduled.request_id)
            except KeyError as exc:
                raise ValueError(
                    f"{path}.request_id: absent from routing arena authority"
                ) from exc
            if lifetime.view.arena_id != arena.arena_id:
                raise ValueError(f"{path}.request_id: lifetime view belongs to another arena")
            prompt_token_count = arena_request.prompt_token_count
        if scheduled.num_new_tokens == 0:
            continue
        if scheduled.phase is RequestPhase.PREFILL:
            end = scheduled.context_length
            start = end - scheduled.num_new_tokens
            captured_count = prompt_token_count
            phase = "prefill"
        elif scheduled.phase is RequestPhase.DECODE:
            start = (
                scheduled.context_length
                - scheduled.num_new_tokens
                - prompt_token_count
            )
            end = start + scheduled.num_new_tokens
            captured_count = (
                len(routed_request.decode_tokens)
                if supply.routed_experts is not None
                else arena_request.decode_token_count
            )
            phase = "decode"
        else:
            raise TypeError(f"{path}.phase: expected RequestPhase")
        if start < 0 or end > captured_count or start >= end:
            raise ValueError(
                f"{path}: {phase} token slice [{start}, {end}) is outside "
                f"captured count {captured_count}"
            )
        if supply.routed_experts is not None:
            phase_tokens = (
                routed_request.prefill_tokens
                if scheduled.phase is RequestPhase.PREFILL
                else routed_request.decode_tokens
            )
            selected = tuple(phase_tokens[start:end])
            arena_indices: tuple[int, ...] = ()
        else:
            selected = ()
            absolute_start = (
                start
                if scheduled.phase is RequestPhase.PREFILL
                else prompt_token_count + start
            )
            absolute_end = absolute_start + scheduled.num_new_tokens
            arena_indices = tuple(range(absolute_start, absolute_end))
        requests.append(
            _ScheduledRoutedRequest(
                request_id=scheduled.request_id,
                tokens=selected,
                arena_token_indices=arena_indices,
                phase_token_indices=tuple(range(start, end)),
            )
        )
        token_count += len(selected) + len(arena_indices)
    if token_count != record.total_new_tokens:
        raise ValueError("record.scheduled: captured token count disagrees with total_new_tokens")
    return tuple(requests)


def _routed_moe_dispatch_layers(
    record: StepRecord,
    dims: ModelDims,
    ranks: tuple[int, ...],
    supply: RoutedMoeSupply,
    *,
    include_expert_assignments: bool = False,
) -> tuple[_RoutedMoeDispatchLayer, ...]:
    """Build the shared ordered authority for captured routed traffic."""

    expected_layers = routed_layers(dims)
    if not expected_layers or len(ranks) < 2 or record.total_new_tokens <= 0:
        return ()
    if len(ranks) != len(set(ranks)):
        raise ValueError("ep_ranks: contains duplicate ranks")
    if any(
        isinstance(rank, bool) or not isinstance(rank, int) or rank < 0
        for rank in ranks
    ):
        raise ValueError("ep_ranks: expected distinct nonnegative integer ranks")
    routing = supply.routed_experts or supply.routing_arena
    assert routing is not None
    authority_name = (
        "routed_experts" if supply.routed_experts is not None else "routing_arena"
    )
    if routing.expert_count != dims.num_experts:
        raise ValueError(
            f"{authority_name}.expert_count: disagrees with model num_experts"
        )
    if routing.top_k != dims.top_k:
        raise ValueError(f"{authority_name}.top_k: disagrees with model top_k")
    if routing.moe_layer_indices != expected_layers:
        raise ValueError(
            f"{authority_name}.moe_layer_indices: disagree with model layers"
        )
    placement = supply.placement_for_step(record.step_index)
    owners = placement.owner_map()
    expected_keys = {
        (layer, expert) for layer in expected_layers for expert in range(dims.num_experts)
    }
    owner_keys = set(owners)
    missing = expected_keys - owner_keys
    extra = owner_keys - expected_keys
    if missing:
        layer, expert = min(missing)
        raise ValueError(
            f"placement epoch {placement.placement_epoch}: missing owner for "
            f"layer {layer} expert {expert}"
        )
    if extra:
        layer, expert = min(extra)
        raise ValueError(
            f"placement epoch {placement.placement_epoch}: unexpected owner for "
            f"layer {layer} expert {expert}"
        )
    invalid_ranks = set(owners.values()) - set(ranks)
    if invalid_ranks:
        raise ValueError(
            "placement snapshot: owner ranks outside ep_ranks: "
            + ", ".join(str(rank) for rank in sorted(invalid_ranks))
        )
    source = supply.engine_rank
    if source not in ranks:
        raise ValueError(f"supply.engine_rank: rank {source} is outside ep_ranks")

    scheduled_requests = _scheduled_routed_tokens(record, supply)
    vector_bytes = dims.hidden_size * dims.dtype_bytes
    layers: list[_RoutedMoeDispatchLayer] = []
    for position, layer in enumerate(expected_layers):
        messages: list[RoutedMoeMessage] = []
        assignments: list[RoutedExpertAssignment] = []
        for scheduled_request in scheduled_requests:
            if supply.routed_experts is not None:
                token_rows = (
                    (token.token_index, token.layers[position].expert_ids)
                    for token in scheduled_request.tokens
                )
            else:
                arena = supply.routing_arena
                lifetimes = supply.lifetimes
                assert arena is not None and lifetimes is not None
                view = lifetimes.by_request_id(scheduled_request.request_id).view
                token_rows = (
                    (
                        phase_token_index,
                        arena.expert_ids_at(
                            view.token_offset,
                            view.token_count,
                            arena_token_index,
                            layer,
                        ),
                    )
                    for phase_token_index, arena_token_index in zip(
                        scheduled_request.phase_token_indices,
                        scheduled_request.arena_token_indices,
                        strict=True,
                    )
                )
            for token_index, expert_ids in token_rows:
                destinations: dict[int, int] = {}
                for top_k_index, expert in enumerate(expert_ids):
                    destination = owners[(layer, expert)]
                    if include_expert_assignments:
                        assignments.append(RoutedExpertAssignment(
                            scheduled_request.request_id, token_index,
                            top_k_index, expert, destination,
                        ))
                    destinations.setdefault(destination, top_k_index)
                for destination, top_k_index in destinations.items():
                    if destination == source:
                        continue
                    messages.append(
                        RoutedMoeMessage(
                            request_id=scheduled_request.request_id,
                            source_rank=source,
                            destination_rank=destination,
                            payload_bytes=vector_bytes,
                            routing_ordinals=((token_index, top_k_index),),
                        )
                    )
        layers.append(
            _RoutedMoeDispatchLayer(
                layer=layer,
                ranks=ranks,
                messages=tuple(messages),
                placement_epoch=placement.placement_epoch,
                expert_assignments=tuple(assignments),
            )
        )
    return tuple(layers)


def _message_request_pairs(
    messages: tuple[RoutedMoeMessage, ...],
) -> tuple[tuple[str, int, int, int], ...]:
    totals: dict[tuple[str, int, int], int] = {}
    for message in messages:
        key = (
            message.request_id,
            message.source_rank,
            message.destination_rank,
        )
        totals[key] = totals.get(key, 0) + message.payload_bytes
    return tuple(
        (request_id, source, destination, size)
        for (request_id, source, destination), size in sorted(totals.items())
    )


def _aggregate_request_pairs(
    entries: tuple[tuple[str, int, int, int], ...],
) -> tuple[tuple[int, int, int], ...]:
    totals: dict[tuple[int, int], int] = {}
    for _, source, destination, size in entries:
        pair = (source, destination)
        totals[pair] = totals.get(pair, 0) + size
    return tuple(
        (source, destination, size)
        for (source, destination), size in sorted(totals.items())
    )


def _transpose_routed_messages(
    messages: tuple[RoutedMoeMessage, ...],
) -> tuple[RoutedMoeMessage, ...]:
    return tuple(
        RoutedMoeMessage(
            request_id=message.request_id,
            source_rank=message.destination_rank,
            destination_rank=message.source_rank,
            payload_bytes=message.payload_bytes,
            routing_ordinals=message.routing_ordinals,
        )
        for message in messages
    )


def _routed_moe_alltoalls_from_layers(
    layers: tuple[_RoutedMoeDispatchLayer, ...],
) -> list[MoeAllToAll]:
    operations: list[MoeAllToAll] = []
    for layer in layers:
        request_dispatch = _message_request_pairs(layer.messages)
        dispatch = _aggregate_request_pairs(request_dispatch)
        request_combine = _message_request_pairs(
            _transpose_routed_messages(layer.messages)
        )
        combine = _aggregate_request_pairs(request_combine)
        operations.extend(
            (
                MoeAllToAll(
                    layer=layer.layer,
                    phase="dispatch",
                    ranks=layer.ranks,
                    per_pair_bytes=0,
                    pair_payload_bytes=dispatch,
                    request_pair_payload_bytes=request_dispatch,
                    placement_epoch=layer.placement_epoch,
                ),
                MoeAllToAll(
                    layer=layer.layer,
                    phase="combine",
                    ranks=layer.ranks,
                    per_pair_bytes=0,
                    pair_payload_bytes=combine,
                    request_pair_payload_bytes=request_combine,
                    placement_epoch=layer.placement_epoch,
                ),
            )
        )
    return operations


def _routed_moe_alltoalls(
    record: StepRecord,
    dims: ModelDims,
    ranks: tuple[int, ...],
    supply: RoutedMoeSupply,
) -> list[MoeAllToAll]:
    return _routed_moe_alltoalls_from_layers(
        _routed_moe_dispatch_layers(record, dims, ranks, supply)
    )


def step_routed_moe_work(
    record: StepRecord,
    dims: ModelDims,
    ep_ranks: Sequence[int],
    supply: RoutedMoeSupply,
    *,
    activation_precision: MoeActivationPrecision | None = None,
) -> tuple[RoutedMoeLayerWork, ...]:
    """Retain local and remote expert rows with their exact traffic projection."""

    if activation_precision is not None and not isinstance(
        activation_precision, MoeActivationPrecision
    ):
        raise TypeError("activation_precision must be a MoeActivationPrecision")
    validate_routed_moe_supply(supply)
    if supply.lifetimes is not None:
        for request in record.scheduled:
            lifetime = supply.lifetimes.by_request_id(request.request_id)
            if request.num_new_tokens and lifetime.view_released:
                raise ValueError("routed compute cannot consume a released routing view")
    layers = _routed_moe_dispatch_layers(
        record, dims, tuple(ep_ranks), supply, include_expert_assignments=True,
    )
    operations = _routed_moe_alltoalls_from_layers(layers)
    if activation_precision is not None:
        operations = _apply_moe_precision(
            operations,
            model_bytes_per_element=dims.dtype_bytes,
            precision=activation_precision,
        )
    return tuple(
        RoutedMoeLayerWork(
            layer.layer, layer.placement_epoch, layer.ranks,
            layer.expert_assignments, operations[2 * index], operations[2 * index + 1],
        )
        for index, layer in enumerate(layers)
    )


_UNIFORM_ROUTING_SCHEMA = "simllm-balanced-uniform-routing-v1"


@cache
def _uniform_destination_permutation(
    *,
    world_size: int,
    token_index: int,
    top_k: int,
) -> tuple[int, ...]:
    """Return a stable balanced destination order for one token position.

    Sliding a ``top_k``-wide window over a permutation makes every destination
    receive exactly ``top_k`` assignments across the source population. The
    salt selection minimizes disagreement with the uniform self-route count,
    which is ``top_k`` assignments across the whole population for one token.
    """

    best: tuple[int, tuple[int, ...]] | None = None
    for salt in range(256):
        prefix = (
            f"{_UNIFORM_ROUTING_SCHEMA}:{world_size}:{token_index}:{salt}:"
        ).encode("ascii")
        permutation = tuple(
            sorted(
                range(world_size),
                key=lambda destination: hashlib.sha256(
                    prefix + str(destination).encode("ascii")
                ).digest(),
            )
        )
        local_assignments = sum(
            permutation[(source_index + top_k_index) % world_size]
            == source_index
            for source_index in range(world_size)
            for top_k_index in range(top_k)
        )
        error = abs(local_assignments - top_k)
        candidate = (error, permutation)
        if best is None or candidate < best:
            best = candidate
        if error == 0:
            return permutation
    assert best is not None
    return best[1]


def _uniform_population_pair_payloads(
    *,
    ranks: tuple[int, ...],
    tokens_per_rank: int,
    top_k: int,
    hidden_size: int,
    precision: MoeActivationPrecision,
) -> tuple[
    tuple[tuple[int, int, int], ...],
    tuple[tuple[int, int, int], ...],
]:
    """Route whole token assignments and aggregate only realized rank pairs."""

    world_size = len(ranks)
    permutations = tuple(
        _uniform_destination_permutation(
            world_size=world_size,
            token_index=token_index,
            top_k=top_k,
        )
        for token_index in range(tokens_per_rank)
    )
    dispatch_vectors: dict[tuple[int, int], int] = {}
    for source_index, source in enumerate(ranks):
        for permutation in permutations:
            destinations = {
                permutation[(source_index + top_k_index) % world_size]
                for top_k_index in range(top_k)
            }
            for destination_index in destinations:
                destination = ranks[destination_index]
                if destination == source:
                    continue
                pair = (source, destination)
                dispatch_vectors[pair] = dispatch_vectors.get(pair, 0) + 1

    dispatch = tuple(
        (
            source,
            destination,
            vectors * hidden_size * precision.dispatch_bytes_per_element,
        )
        for (source, destination), vectors in sorted(dispatch_vectors.items())
    )
    combine = tuple(
        (
            destination,
            source,
            vectors * hidden_size * precision.combine_bytes_per_element,
        )
        for (source, destination), vectors in sorted(dispatch_vectors.items())
    )
    return dispatch, combine


def _scale_pair_payloads(
    entries: tuple[tuple[int, int, int], ...],
    *,
    numerator: int,
    denominator: int,
) -> tuple[tuple[int, int, int], ...]:
    scaled = []
    for source, destination, payload_bytes in entries:
        product = payload_bytes * numerator
        if product % denominator:
            raise ValueError("MoE precision does not preserve whole payload bytes")
        scaled.append((source, destination, product // denominator))
    return tuple(scaled)


def _apply_moe_precision(
    operations: list[MoeAllToAll],
    *,
    model_bytes_per_element: int,
    precision: MoeActivationPrecision,
) -> list[MoeAllToAll]:
    scaled = []
    for operation in operations:
        bytes_per_element = (
            precision.dispatch_bytes_per_element
            if operation.phase == "dispatch"
            else precision.combine_bytes_per_element
        )
        scaled.append(
            replace(
                operation,
                pair_payload_bytes=_scale_pair_payloads(
                    operation.pair_payload_bytes,
                    numerator=bytes_per_element,
                    denominator=model_bytes_per_element,
                ),
                request_pair_payload_bytes=tuple(
                    (
                        request_id,
                        source,
                        destination,
                        payload_bytes * bytes_per_element // model_bytes_per_element,
                    )
                    for request_id, source, destination, payload_bytes in (
                        operation.request_pair_payload_bytes
                    )
                ),
            )
        )
    return scaled


def step_moe_alltoalls(
    record: StepRecord,
    dims: ModelDims,
    ep_ranks: Sequence[int],
    *,
    routed_supply: RoutedMoeSupply | None = None,
    uniform_tokens_per_rank: int | None = None,
    activation_precision: MoeActivationPrecision | None = None,
) -> list[MoeAllToAll]:
    """The step's MoE all-to-alls, empty when the step produces none.

    Per routed layer (:func:`simllm.compute.routed_layers`): a dispatch pairwise
    all-to-allv routing each token's activation to its ``top_k`` experts'
    owner ranks, then a combine pairwise all-to-allv returning the expert
    outputs, both over the expert-parallel group ``ep_ranks`` of W ranks.

    With ``routed_supply``, the scheduled request slices select exact captured
    input tokens owned by ``routed_supply.engine_rank``. The other EP ranks
    own experts but contribute zero scheduled tokens to this isolated engine
    step. Expert ownership at the step's explicit placement epoch maps each
    token to destination ranks. Dispatch deduplicates several selected experts
    on the same destination into one hidden vector, and combine is the exact
    reverse table after owner-side pre-reduction.

    Without a routed supply, the default uniform approximation uses
    ``ep_ranks[0]`` as the one engine rank. It spreads that engine's
    ``total_new_tokens * top_k`` (token, expert) assignments evenly over the W
    expert-owner ranks, so the engine sends

        per_pair_bytes = total_new_tokens * top_k * hidden_size
                         * dtype_bytes // W

    to every other rank in dispatch, and combine transposes those pairs. The
    1/W share routed to the engine rank's resident experts stays local and
    never touches the fabric. The floor division remains part of this explicit
    approximation.

    ``uniform_tokens_per_rank`` selects the full-population variant. Every EP
    rank contributes that many tokens. Each token routes ``top_k`` whole hidden
    vectors through a deterministic balanced assignment matrix, and only the
    distinct destinations those assignments reach become messages. The record's
    token count must equal the declared per-rank count, so the option cannot
    silently change the operating point. It is mutually exclusive with
    captured routing.

    ``activation_precision`` declares dispatch and combine widths separately.
    Its default uses ``dims.dtype_bytes`` in both directions and preserves all
    callers that do not select a directional precision contract.

    Empty means: dims without a routed layer, an EP world smaller than 2, or a
    zero-new-token drain record. The uniform path also returns empty when its
    per-pair share rounds to zero bytes.
    """
    if routed_supply is not None and uniform_tokens_per_rank is not None:
        raise ValueError(
            "uniform_tokens_per_rank is mutually exclusive with routed_supply"
        )
    if uniform_tokens_per_rank is not None:
        if type(uniform_tokens_per_rank) is not int or uniform_tokens_per_rank <= 0:
            raise ValueError("uniform_tokens_per_rank must be a positive integer")
        if record.total_new_tokens != uniform_tokens_per_rank:
            raise ValueError(
                "uniform_tokens_per_rank must equal record.total_new_tokens"
            )
    if activation_precision is None:
        activation_precision = MoeActivationPrecision(
            dispatch_bytes_per_element=dims.dtype_bytes,
            combine_bytes_per_element=dims.dtype_bytes,
        )
    elif not isinstance(activation_precision, MoeActivationPrecision):
        raise TypeError("activation_precision must be a MoeActivationPrecision")
    ranks = tuple(ep_ranks)
    if not renders_expert_combine(
        record,
        dims,
        ranks,
        routed_supply=routed_supply,
        activation_precision=activation_precision,
    ):
        return []
    if routed_supply is not None:
        return _apply_moe_precision(
            _routed_moe_alltoalls(record, dims, ranks, routed_supply),
            model_bytes_per_element=dims.dtype_bytes,
            precision=activation_precision,
        )
    dispatch_per_pair = (
        record.total_new_tokens
        * dims.top_k
        * dims.hidden_size
        * activation_precision.dispatch_bytes_per_element
    ) // len(ranks)
    combine_per_pair = (
        record.total_new_tokens
        * dims.top_k
        * dims.hidden_size
        * activation_precision.combine_bytes_per_element
    ) // len(ranks)
    if uniform_tokens_per_rank is None:
        source = ranks[0]
        dispatch = tuple(
            (source, destination, dispatch_per_pair)
            for destination in ranks
            if destination != source
        )
        combine = tuple(
            (destination, source, combine_per_pair)
            for destination in ranks
            if destination != source
        )
    else:
        dispatch, combine = _uniform_population_pair_payloads(
            ranks=ranks,
            tokens_per_rank=uniform_tokens_per_rank,
            top_k=dims.top_k,
            hidden_size=dims.hidden_size,
            precision=activation_precision,
        )
    return [
        MoeAllToAll(
            layer=layer,
            phase=phase,
            ranks=ranks,
            per_pair_bytes=0,
            pair_payload_bytes=(dispatch if phase == "dispatch" else combine),
        )
        for layer in routed_layers(dims)
        for phase in MOE_A2A_PHASES
    ]


def _in_step_order(
    tp_ops: Iterable[TpAllReduce], exchanges: Iterable[MoeAllToAll | MoeMessageSequence]
) -> list[tuple[Any, int]]:
    """The collectives of a step in their order, each with its index among its kind.

    A layer reduces first and exchanges afterwards (TRAF-9 owns this order).
    Only the reduction of a shared expert follows the exchange.
    """

    reductions = [(operation, index) for index, operation in enumerate(tp_ops)]
    ordered = (
        *(item for item in reductions if not item[0].after_exchange),
        *((operation, index) for index, operation in enumerate(exchanges)),
        *(item for item in reductions if item[0].after_exchange),
    )
    return sorted(ordered, key=lambda item: item[0].layer)


def serial_step_collectives(
    tp_ops: Iterable[TpAllReduce], moe_ops: Iterable[MoeAllToAll]
) -> list[StepCollective]:
    """Merge the all-reduces and all-to-alls of a step into their order."""

    return [
        StepCollective(
            operation.layer,
            f"tp-{operation.site}",
            CollectiveWork(
                collective="all-reduce",
                ranks=operation.ranks,
                payload_bytes=operation.payload_bytes,
                algorithm_hint="ring",
                channel_hint=operation.site,
            ),
        )
        if isinstance(operation, TpAllReduce)
        else StepCollective(
            operation.layer,
            f"ep-{operation.phase}",
            CollectiveWork(
                collective="all-to-allv",
                ranks=operation.ranks,
                payload_bytes=operation.per_pair_bytes,
                algorithm_hint="pairwise",
                channel_hint=operation.phase,
                pair_payload_bytes=tuple(sorted(operation.pair_payload_bytes)),
                request_pair_payload_bytes=tuple(
                    sorted(operation.request_pair_payload_bytes)
                ),
            ),
            placement_epoch=operation.placement_epoch,
        )
        for operation, _ in _in_step_order(tp_ops, moe_ops)
    ]


def gathering_step_collectives(
    record: StepRecord,
    dims: ModelDims,
    tp_ranks: Sequence[int],
    ep_ranks: Sequence[int] | None,
    form: StepCollectiveForm,
    activation_precision: MoeActivationPrecision | None = None,
) -> list[StepCollective]:
    """The collectives of a step whose form has gathers, in execution order.

    ``form`` has passed :meth:`StepCollectiveForm.check`.
    """

    tokens = record.total_new_tokens
    if tokens <= 0:
        return []
    if form.expert_exchange is ExpertExchange.ALL_GATHER:
        precision = activation_precision or MoeActivationPrecision(
            dims.dtype_bytes, dims.dtype_bytes
        )
        collectives = all_gather_collectives(
            dims,
            tp_ranks,
            ep_ranks,
            form,
            tokens=tokens,
            dispatch_bytes_per_element=precision.dispatch_bytes_per_element,
            combine_bytes_per_element=precision.combine_bytes_per_element,
        )
    else:
        group = form.exchange_ranks(ep_ranks) or ()
        collectives = serial_step_collectives(
            step_tp_allreduces(
                record,
                dims,
                tp_ranks,
                ep_ranks=group,
                activation_precision=activation_precision,
            ),
            step_moe_alltoalls(
                record, dims, group, activation_precision=activation_precision
            ),
        )
    if form.sequence_parallelism is SequenceParallelism.NORM_REGION:
        share = -(-tokens // len(tp_ranks))
        collectives = split_reductions(
            collectives, share * dims.hidden_size * dims.dtype_bytes
        )
    return collectives


def _group_routed_messages(
    messages: tuple[RoutedMoeMessage, ...],
    grouping: MoeMessageGrouping,
) -> tuple[RoutedMoeMessage, ...]:
    if grouping is MoeMessageGrouping.PER_TOKEN:
        return messages
    if grouping is not MoeMessageGrouping.PER_EXPERT_GROUP:
        raise TypeError("grouping must be a MoeMessageGrouping")

    order: list[tuple[str, int, int]] = []
    totals: dict[tuple[str, int, int], int] = {}
    ordinals: dict[tuple[str, int, int], list[tuple[int, int]]] = {}
    for message in messages:
        key = (
            message.request_id,
            message.source_rank,
            message.destination_rank,
        )
        if key not in totals:
            order.append(key)
            totals[key] = 0
            ordinals[key] = []
        totals[key] += message.payload_bytes
        ordinals[key].extend(message.routing_ordinals)
    return tuple(
        RoutedMoeMessage(
            request_id=request_id,
            source_rank=source,
            destination_rank=destination,
            payload_bytes=totals[(request_id, source, destination)],
            routing_ordinals=tuple(ordinals[(request_id, source, destination)]),
        )
        for request_id, source, destination in order
    )


def _scale_routed_messages(
    messages: tuple[RoutedMoeMessage, ...],
    *,
    numerator: int,
    denominator: int,
) -> tuple[RoutedMoeMessage, ...]:
    scaled = []
    for message in messages:
        product = message.payload_bytes * numerator
        if product % denominator:
            raise ValueError("MoE precision does not preserve whole payload bytes")
        scaled.append(replace(message, payload_bytes=product // denominator))
    return tuple(scaled)


def step_moe_message_sequences(
    record: StepRecord,
    dims: ModelDims,
    ep_ranks: Sequence[int],
    *,
    routed_supply: RoutedMoeSupply,
    grouping: MoeMessageGrouping,
    activation_precision: MoeActivationPrecision | None = None,
) -> list[MoeMessageSequence]:
    """Derive ordered MoE messages from captured per-token routing.

    The base order is scheduled request, selected token and returned top-k
    position from the declared engine owner. Multiple experts on one
    destination produce one vector transfer for that token at the first
    matching top-k position. ``PER_EXPERT_GROUP`` coalesces a request's
    whole-layer traffic for one ordered pair and keeps the first contributing
    position as its issue position. Combine transposes the dispatch stream
    without claiming a kernel or wire issue order that the capture did not
    observe.
    """

    if not isinstance(grouping, MoeMessageGrouping):
        raise TypeError("grouping must be a MoeMessageGrouping")
    if activation_precision is not None and not isinstance(
        activation_precision, MoeActivationPrecision
    ):
        raise TypeError("activation_precision must be a MoeActivationPrecision")
    ranks = tuple(ep_ranks)
    layers = _routed_moe_dispatch_layers(
        record, dims, ranks, routed_supply
    )
    if not layers:
        return []

    aggregate = _routed_moe_alltoalls_from_layers(layers)
    if activation_precision is not None:
        aggregate = _apply_moe_precision(
            aggregate,
            model_bytes_per_element=dims.dtype_bytes,
            precision=activation_precision,
        )
    aggregate_by_key = {
        (operation.layer, operation.phase): operation for operation in aggregate
    }
    sequences: list[MoeMessageSequence] = []

    for layer in layers:
        dispatch_messages = _group_routed_messages(layer.messages, grouping)
        combine_messages = _group_routed_messages(
            _transpose_routed_messages(layer.messages),
            grouping,
        )
        if activation_precision is not None:
            dispatch_messages = _scale_routed_messages(
                dispatch_messages,
                numerator=activation_precision.dispatch_bytes_per_element,
                denominator=dims.dtype_bytes,
            )
            combine_messages = _scale_routed_messages(
                combine_messages,
                numerator=activation_precision.combine_bytes_per_element,
                denominator=dims.dtype_bytes,
            )
        for phase, messages in (
            ("dispatch", dispatch_messages),
            ("combine", combine_messages),
        ):
            authority = aggregate_by_key[(layer.layer, phase)]
            request_pairs = _message_request_pairs(messages)
            pair_payloads = _aggregate_request_pairs(request_pairs)
            if request_pairs != authority.request_pair_payload_bytes:
                raise AssertionError(
                    f"sequenced {phase} request projection disagrees with aggregate authority"
                )
            if pair_payloads != authority.pair_payload_bytes:
                raise AssertionError(
                    f"sequenced {phase} pair projection disagrees with aggregate authority"
                )
            sequences.append(
                MoeMessageSequence(
                    layer=layer.layer,
                    phase=phase,
                    ranks=ranks,
                    grouping=grouping,
                    messages=messages,
                    pair_payload_bytes=pair_payloads,
                    request_pair_payload_bytes=request_pairs,
                    placement_epoch=layer.placement_epoch,
                )
            )
    return sequences


def _moe_operation_id(record: StepRecord, operation: MoeAllToAll | MoeMessageSequence) -> str:
    return f"step-{record.step_index}:layer-{operation.layer}:ep-{operation.phase}"


def _tp_operation_id(record: StepRecord, operation: TpAllReduce) -> str:
    return f"step-{record.step_index}:layer-{operation.layer}:tp-{operation.site}"


def _compute_operation_id(record: StepRecord, layer: int, rank: int) -> str:
    return f"step-{record.step_index}:layer-{layer}:rank-{rank}:compute"


def _request_partitions(
    operation: MoeAllToAll,
) -> dict[tuple[int, int], tuple[tuple[str, int], ...]]:
    by_pair: dict[tuple[int, int], list[tuple[str, int]]] = {}
    for request_id, source, destination, size in operation.request_pair_payload_bytes:
        by_pair.setdefault((source, destination), []).append((request_id, size))
    return {pair: tuple(sorted(entries)) for pair, entries in by_pair.items()}


def _expected_fidelity_rows(
    record: StepRecord,
    operations: Sequence[MoeAllToAll],
) -> tuple[tuple[RequestPairRow, ...], tuple[AggregatePairRow, ...]]:
    request_rows = []
    aggregate_rows = []
    for operation in operations:
        if not operation.request_pair_payload_bytes:
            continue
        operation_id = _moe_operation_id(record, operation)
        request_rows.extend(
            (operation_id, request_id, source, destination, size)
            for request_id, source, destination, size in (operation.request_pair_payload_bytes)
        )
        aggregate_rows.extend(
            (operation_id, source, destination, size)
            for source, destination, size in operation.pair_payload_bytes
        )
    return tuple(request_rows), tuple(aggregate_rows)


def _compare_operations_to_messages(
    record: StepRecord,
    operations: Sequence[MoeAllToAll],
    messages: Sequence[GoalMessage],
) -> RequestFidelityReport:
    request_rows, aggregate_rows = _expected_fidelity_rows(record, operations)
    return compare_goal_request_attribution(
        request_rows,
        aggregate_rows,
        messages,
    )


def compare_request_moe_fidelity(
    record: StepRecord,
    dims: ModelDims,
    ep_ranks: Sequence[int],
    routed_supply: RoutedMoeSupply,
    messages: Sequence[GoalMessage],
    *,
    activation_precision: MoeActivationPrecision | None = None,
) -> RequestFidelityReport:
    """Compare rendered messages with the scheduled routed-supply authority."""

    operations = step_moe_alltoalls(
        record,
        dims,
        ep_ranks,
        routed_supply=routed_supply,
        activation_precision=activation_precision,
    )
    return _compare_operations_to_messages(record, operations, messages)


def validate_request_moe_fidelity(
    record: StepRecord,
    dims: ModelDims,
    ep_ranks: Sequence[int],
    routed_supply: RoutedMoeSupply,
    messages: Sequence[GoalMessage],
    *,
    activation_precision: MoeActivationPrecision | None = None,
) -> RequestFidelityReport:
    """Fail closed unless every rendered request byte matches captured routing."""

    return compare_request_moe_fidelity(
        record,
        dims,
        ep_ranks,
        routed_supply,
        messages,
        activation_precision=activation_precision,
    ).require_match()


def _render_serial_step(
    trace: GoalTrace,
    record: StepRecord,
    collectives: Sequence[StepCollective],
    layer_calc_ns: Sequence[int],
    participants: Sequence[int],
    base_tag: int,
) -> None:
    """Render the compute and the collectives of a step one after another."""

    frontier: dict[int, str] = {}

    def render(item: StepCollective, tag: int) -> None:
        frontier.update(
            render_collective(
                trace,
                item.work,
                tag,
                frontier,
                operation_id=f"step-{record.step_index}:layer-{item.layer}:{item.name}",
            )
        )

    # the rings take their tags in order, and the all-to-alls take the next ones
    tags = {}
    for ring in (True, False):
        for index, item in enumerate(collectives):
            if (item.work.algorithm_hint == "ring") is ring:
                tags[index] = base_tag
                base_tag += collective_tag_count(item.work)
    stages: dict[tuple[int, bool], list[tuple[StepCollective, int]]] = {}
    for index, item in enumerate(collectives):
        stages.setdefault((item.layer, item.before_compute), []).append((item, tags[index]))
    for layer, duration_ns in enumerate(layer_calc_ns):
        for item, tag in stages.get((layer, True), ()):
            render(item, tag)
        for rank in participants:
            calc = trace.rank(rank).calc(
                duration_ns, operation_id=_compute_operation_id(record, layer, rank)
            )
            if rank in frontier:
                trace.rank(rank).requires(calc, frontier[rank])
            frontier[rank] = calc
        for item, tag in stages.get((layer, False), ()):
            render(item, tag)


def render_step_goal(
    record: StepRecord,
    dims: ModelDims,
    tp_ranks: Sequence[int],
    per_layer_calc_ns: int | Sequence[int],
    *,
    ep_ranks: Sequence[int] | None = None,
    routed_supply: RoutedMoeSupply | None = None,
    uniform_tokens_per_rank: int | None = None,
    activation_precision: MoeActivationPrecision | None = None,
    moe_layer_split: MoeLayerComputeSplit | None = None,
    collective_form: StepCollectiveForm | None = None,
    num_goal_ranks: int | None = None,
    base_tag: int = 1000,
) -> GoalTrace:
    """Render one step as a GOAL program over the TP (and optionally EP) groups.

    Every participating rank executes the serial chain over layers: ``calc``
    of the corresponding ``per_layer_calc_ns`` GOAL units (ns), then the
    layer's allreduce sites in execution order (only when the TP world
    produces collectives), then, in every routed layer and with ``ep_ranks``
    given, the dispatch and combine all-to-allvs over the EP group, and after
    them the reduction of a shared expert; the next layer's
    calc waits for the previous layer's last collective. This is the serial
    compatibility off path; observation-aware execution uses
    :func:`lower_step_observations`. The fixed
    calc/allreduce/dispatch/combine order is TRAF-9. A scalar calc
    repeats on every layer for compatibility; a sequence supplies unequal
    layer costs. Participants are the TP ranks plus, when MoE all-to-alls
    exist, the EP ranks; other ranks below ``num_goal_ranks`` get one
    zero-cost calc so every rank block is populated.

    Tags: allreduce k, counted over the emitted sites in layer-major order,
    takes the disjoint block ``base_tag + k * 2(W-1)`` onward, one tag per
    round; MoE all-to-allvs take one tag each, ``base_tag + tp_tag_slots + j``
    for all-to-all j (two for every routed layer), starting right after the
    allreduce blocks. A layer that emits one site therefore consumes one
    block, so the all-to-all base moves down with the shortened list instead
    of leaving a hole. A model with two sites per layer keeps the historical
    ``layer * 2 + site index`` allocation exactly, and a step without MoE work
    renders byte-identically to the pre-MoE emitter (golden-tested).

    ``collective_form`` declares the expert exchange and sequence parallelism
    (:class:`~simllm.traffic.collective_form.StepCollectiveForm`). Without it, a
    declared ``ep_ranks`` means a reducing all-to-all, as before. All-gathers
    and reduce-scatters take one tag per round, like the all-reduces.

    Raises ``ValueError`` when the step has neither TP collectives nor MoE
    all-to-alls (callers decide what "no network work" means; the
    closed-loop sink returns None so the frontend's own compute estimate
    stands).
    """
    gathers = False
    if collective_form is not None:
        collective_form.check(dims, tp_ranks, ep_ranks)
        collective_form.reject(
            routed_supply=routed_supply,
            uniform_tokens_per_rank=uniform_tokens_per_rank,
            moe_layer_split=moe_layer_split,
        )
        gathers = collective_form.has_gathers
        ep_ranks = collective_form.exchange_ranks(ep_ranks)
    resolved_split: ResolvedMoeLayerComputeSplit | None = None
    if moe_layer_split is not None:
        if not isinstance(moe_layer_split, MoeLayerComputeSplit):
            raise TypeError(
                "moe_layer_split must be a MoeLayerComputeSplit or None"
            )
        resolved_split = moe_layer_split.resolve_for_step(dims, ep_ranks)
    tp_ops: list[TpAllReduce] = []
    moe_ops: list[MoeAllToAll] = []
    if gathers:
        collectives = gathering_step_collectives(
            record, dims, tp_ranks, ep_ranks, collective_form, activation_precision
        )
    else:
        tp_ops = step_tp_allreduces(
            record,
            dims,
            tp_ranks,
            ep_ranks=ep_ranks,
            routed_supply=routed_supply,
            retain_mlp_site=(
                resolved_split.retain_mlp_tp_allreduce
                if resolved_split is not None
                else False
            ),
            activation_precision=activation_precision,
        )
        moe_ops = step_moe_alltoalls(
            record,
            dims,
            ep_ranks if ep_ranks is not None else [],
            routed_supply=routed_supply,
            uniform_tokens_per_rank=uniform_tokens_per_rank,
            activation_precision=activation_precision,
        )
        collectives = serial_step_collectives(tp_ops, moe_ops)
    if not collectives:
        raise ValueError(
            "step has no tensor-parallel collectives and no MoE all-to-alls "
            "to render (TP world < 2 or zero new tokens, and no expert traffic)"
        )
    if isinstance(per_layer_calc_ns, int):
        layer_calc_ns = (per_layer_calc_ns,) * dims.num_layers
    else:
        layer_calc_ns = tuple(per_layer_calc_ns)
    if len(layer_calc_ns) != dims.num_layers:
        raise ValueError(
            f"received {len(layer_calc_ns)} layer calc values for num_layers={dims.num_layers}"
        )
    if any(value < 0 for value in layer_calc_ns):
        raise ValueError("layer calc values must be nonnegative")
    ranks = list(tp_ranks)
    participants = list(
        dict.fromkeys((*ranks, *(rank for item in collectives for rank in item.work.ranks)))
    )
    tag_stride = 2 * (len(ranks) - 1) if tp_ops else 0
    moe_base_tag = base_tag + len(tp_ops) * tag_stride
    tp_by_key = {
        (op.layer, op.site): (index, op) for index, op in enumerate(tp_ops)
    }
    moe_by_key = {(op.layer, op.phase): op for op in moe_ops}
    moe_tag_by_key = {
        (op.layer, op.phase): moe_base_tag + index
        for index, op in enumerate(moe_ops)
    }
    if num_goal_ranks is None:
        num_goal_ranks = max(participants) + 1
    minimum_ranks = max(participants) + 1
    if num_goal_ranks < minimum_ranks:
        raise ValueError(f"num_goal_ranks={num_goal_ranks} cannot contain rank {minimum_ranks - 1}")
    trace = GoalTrace(num_goal_ranks)

    if resolved_split is not None and resolved_split.ordering != MOE_LAYER_ORDERING_WHOLE_SERIAL:
        if not moe_ops:
            raise ValueError(
                "split MoE layer ordering requires active MoE all-to-all operations"
            )
        frontiers: dict[int, tuple[str, ...]] = {}
        ep_participants = tuple(moe_ops[0].ranks)
        for layer in range(dims.num_layers):
            pre_ns = resolved_split.pre_dispatch_ns[layer]
            routed_by_rank = resolved_split.routed_expert_by_rank_ns[layer]
            shared_ns = resolved_split.shared_expert_ns[layer]
            post_ns = resolved_split.post_combine_ns[layer]

            if pre_ns > 0:
                for rank in participants:
                    calc = trace.rank(rank).calc(
                        pre_ns,
                        operation_id=f"{_compute_operation_id(record, layer, rank)}:pre-dispatch",
                    )
                    for pred in frontiers.get(rank, ()):
                        trace.rank(rank).requires(calc, pred)
                    frontiers[rank] = (calc,)

            attn_tp = tp_by_key.get((layer, "attention"))
            if attn_tp is not None:
                op_index, op = attn_tp
                done = ring_allreduce(
                    trace,
                    ranks=list(op.ranks),
                    size_bytes=op.payload_bytes,
                    base_tag=base_tag + op_index * tag_stride,
                    after_multi=frontiers,
                    operation_id=_tp_operation_id(record, op),
                )
                for rank, label in done.items():
                    frontiers[rank] = (label,)

            shared_labels: dict[int, str] = {}
            if (
                resolved_split.ordering == MOE_LAYER_ORDERING_SHARED_OVERLAP
                and shared_ns > 0
            ):
                fork_frontiers = dict(frontiers)
                for rank in ep_participants:
                    s_calc = trace.rank(rank).calc(
                        shared_ns,
                        cpu=1,
                        operation_id=f"{_compute_operation_id(record, layer, rank)}:shared-expert",
                    )
                    for pred in fork_frontiers.get(rank, ()):
                        trace.rank(rank).requires(s_calc, pred)
                    shared_labels[rank] = s_calc

            dispatch_op = moe_by_key.get((layer, "dispatch"))
            if dispatch_op is not None:
                send_bytes = (
                    {
                        (source, destination): size
                        for source, destination, size in dispatch_op.pair_payload_bytes
                    }
                    if dispatch_op.pair_payload_bytes
                    else {
                        (s, d): dispatch_op.per_pair_bytes
                        for s in dispatch_op.ranks
                        for d in dispatch_op.ranks
                        if s != d
                    }
                )
                disp_frontiers = pairwise_all_to_allv_frontiers(
                    trace,
                    ranks=list(dispatch_op.ranks),
                    send_bytes=send_bytes,
                    tag=moe_tag_by_key[(dispatch_op.layer, dispatch_op.phase)],
                    after_multi=frontiers,
                    operation_id=_moe_operation_id(record, dispatch_op),
                    request_send_bytes=(
                        _request_partitions(dispatch_op)
                        if dispatch_op.request_pair_payload_bytes
                        else None
                    ),
                )
                for rank, labels in disp_frontiers.items():
                    frontiers[rank] = labels

            for rank in ep_participants:
                between_ns = routed_by_rank[rank] + (
                    shared_ns
                    if resolved_split.ordering == MOE_LAYER_ORDERING_SPLIT
                    else 0
                )
                if between_ns > 0:
                    e_calc = trace.rank(rank).calc(
                        between_ns,
                        operation_id=f"{_compute_operation_id(record, layer, rank)}:expert-mlp",
                    )
                    for pred in frontiers.get(rank, ()):
                        trace.rank(rank).requires(e_calc, pred)
                    frontiers[rank] = (e_calc,)

            combine_op = moe_by_key.get((layer, "combine"))
            if combine_op is not None:
                send_bytes = (
                    {
                        (source, destination): size
                        for source, destination, size in combine_op.pair_payload_bytes
                    }
                    if combine_op.pair_payload_bytes
                    else {
                        (s, d): combine_op.per_pair_bytes
                        for s in combine_op.ranks
                        for d in combine_op.ranks
                        if s != d
                    }
                )
                comb_frontiers = pairwise_all_to_allv_frontiers(
                    trace,
                    ranks=list(combine_op.ranks),
                    send_bytes=send_bytes,
                    tag=moe_tag_by_key[(combine_op.layer, combine_op.phase)],
                    after_multi=frontiers,
                    operation_id=_moe_operation_id(record, combine_op),
                    request_send_bytes=(
                        _request_partitions(combine_op)
                        if combine_op.request_pair_payload_bytes
                        else None
                    ),
                )
                for rank, labels in comb_frontiers.items():
                    frontiers[rank] = labels

            if shared_labels:
                for rank, s_label in shared_labels.items():
                    frontiers[rank] = tuple(
                        dict.fromkeys((*frontiers.get(rank, ()), s_label))
                    )

            mlp_tp = tp_by_key.get((layer, "mlp"))
            if mlp_tp is not None:
                op_index, op = mlp_tp
                done = ring_allreduce(
                    trace,
                    ranks=list(op.ranks),
                    size_bytes=op.payload_bytes,
                    base_tag=base_tag + op_index * tag_stride,
                    after_multi=frontiers,
                    operation_id=_tp_operation_id(record, op),
                )
                for rank, label in done.items():
                    frontiers[rank] = (label,)

            if post_ns > 0:
                for rank in participants:
                    p_calc = trace.rank(rank).calc(
                        post_ns,
                        operation_id=f"{_compute_operation_id(record, layer, rank)}:post-combine",
                    )
                    for pred in frontiers.get(rank, ()):
                        trace.rank(rank).requires(p_calc, pred)
                    frontiers[rank] = (p_calc,)
    else:
        _render_serial_step(
            trace, record, collectives, layer_calc_ns, participants, base_tag
        )

    used = set(participants)
    for rank in range(num_goal_ranks):
        if rank not in used:
            trace.rank(rank).calc(0)
    if moe_ops and uniform_tokens_per_rank is None:
        report = routed_moe_conservation(
            record,
            dims,
            ep_ranks,
            routed_supply,
            activation_precision=activation_precision,
        )
        if report is not None:
            report.require_conserved()
    if any(operation.request_pair_payload_bytes for operation in moe_ops):
        _compare_operations_to_messages(record, moe_ops, trace.messages).require_match()
    return trace


def render_sequenced_step_goal(
    record: StepRecord,
    dims: ModelDims,
    tp_ranks: Sequence[int],
    per_layer_calc_ns: int | Sequence[int],
    *,
    ep_ranks: Sequence[int],
    routed_supply: RoutedMoeSupply,
    message_grouping: MoeMessageGrouping,
    activation_precision: MoeActivationPrecision | None = None,
    num_goal_ranks: int | None = None,
    base_tag: int = 1000,
) -> GoalTrace:
    """Render the explicit ``captured-message-sequence`` precision level.

    This opt-in entry point preserves the declared engine rank's
    framework-returned routing sequence and the selected grouping rule. The
    established :func:`render_step_goal` aggregate compatibility renderer
    remains the default and has no message-granularity selector.
    """

    tp_ops = step_tp_allreduces(
        record,
        dims,
        tp_ranks,
        ep_ranks=ep_ranks,
        routed_supply=routed_supply,
        activation_precision=activation_precision,
    )
    moe_sequences = step_moe_message_sequences(
        record,
        dims,
        ep_ranks,
        routed_supply=routed_supply,
        grouping=message_grouping,
        activation_precision=activation_precision,
    )
    if not tp_ops and not moe_sequences:
        raise ValueError(
            "step has no tensor-parallel collectives and no sequenced MoE "
            "messages to render"
        )
    if isinstance(per_layer_calc_ns, int):
        layer_calc_ns = (per_layer_calc_ns,) * dims.num_layers
    else:
        layer_calc_ns = tuple(per_layer_calc_ns)
    if len(layer_calc_ns) != dims.num_layers:
        raise ValueError(
            f"received {len(layer_calc_ns)} layer calc values for "
            f"num_layers={dims.num_layers}"
        )
    if any(value < 0 for value in layer_calc_ns):
        raise ValueError("layer calc values must be nonnegative")

    ranks = list(tp_ranks)
    participants = list(ranks)
    if moe_sequences:
        for rank in moe_sequences[0].ranks:
            if rank not in participants:
                participants.append(rank)
    tag_stride = 2 * (len(ranks) - 1) if tp_ops else 0
    moe_base_tag = base_tag + len(tp_ops) * tag_stride
    by_layer: dict[int, list[tuple[Any, int]]] = {}
    for operation, index in _in_step_order(tp_ops, moe_sequences):
        by_layer.setdefault(operation.layer, []).append((operation, index))
    if num_goal_ranks is None:
        num_goal_ranks = max(participants) + 1
    minimum_ranks = max(participants) + 1
    if num_goal_ranks < minimum_ranks:
        raise ValueError(
            f"num_goal_ranks={num_goal_ranks} cannot contain rank "
            f"{minimum_ranks - 1}"
        )
    trace = GoalTrace(num_goal_ranks)

    previous: dict[int, str] = {}
    for layer in range(dims.num_layers):
        calc_done: dict[int, str] = {}
        for rank in participants:
            calc = trace.rank(rank).calc(
                layer_calc_ns[layer],
                operation_id=_compute_operation_id(record, layer, rank),
            )
            if rank in previous:
                trace.rank(rank).requires(calc, previous[rank])
            calc_done[rank] = calc
        previous = {**previous, **calc_done}
        for operation, index in by_layer.get(layer, ()):
            if isinstance(operation, TpAllReduce):
                done = ring_allreduce(
                    trace,
                    ranks=list(operation.ranks),
                    size_bytes=operation.payload_bytes,
                    base_tag=base_tag + index * tag_stride,
                    after=previous,
                    operation_id=_tp_operation_id(record, operation),
                )
            else:
                done = ordered_pairwise_messages(
                    trace,
                    ranks=list(operation.ranks),
                    messages=tuple(
                        (
                            message.request_id,
                            message.source_rank,
                            message.destination_rank,
                            message.payload_bytes,
                        )
                        for message in operation.messages
                    ),
                    tag=moe_base_tag + index,
                    after=previous,
                    operation_id=_moe_operation_id(record, operation),
                )
            previous = {**previous, **done}

    used = set(participants)
    for rank in range(num_goal_ranks):
        if rank not in used:
            trace.rank(rank).calc(0)

    aggregate = step_moe_alltoalls(
        record,
        dims,
        ep_ranks,
        routed_supply=routed_supply,
        activation_precision=activation_precision,
    )
    _compare_operations_to_messages(record, aggregate, trace.messages).require_match()
    for sequence in moe_sequences:
        operation_id = (
            f"step-{record.step_index}:layer-{sequence.layer}:ep-{sequence.phase}"
        )
        rendered = tuple(
            (
                message.request_payload_bytes[0][0],
                message.source_rank,
                message.destination_rank,
                message.payload_bytes,
            )
            for message in trace.messages
            if message.operation_id == operation_id
        )
        expected = tuple(
            (
                message.request_id,
                message.source_rank,
                message.destination_rank,
                message.payload_bytes,
            )
            for message in sequence.messages
        )
        if rendered != expected:
            raise AssertionError(
                f"rendered {sequence.phase} message order disagrees with plan"
            )
    return trace


def _ring_communication_phases(
    operation: TpAllReduce,
    *,
    operation_base_tag: int,
    operation_id: str | None = None,
) -> tuple[CollectiveCommunicationPhase, ...]:
    world = len(operation.ranks)
    chunk = max(1, operation.payload_bytes // world)
    phases = []
    for round_index in range(2 * (world - 1)):
        segments = tuple(
            DirectedCollectiveSegment(
                source_rank=rank,
                destination_rank=operation.ranks[(index + 1) % world],
                payload_bytes=chunk,
                tag=operation_base_tag + round_index,
            )
            for index, rank in enumerate(operation.ranks)
        )
        phases.append(
            CollectiveCommunicationPhase(
                phase_id=(
                    f"layer-{operation.layer}:tp-{operation.site}:"
                    f"round-{round_index}"
                ),
                layer=operation.layer,
                participants=operation.ranks,
                segments=segments,
                operation_id=operation_id,
            )
        )
    return tuple(phases)


def _moe_communication_phase(
    operation: MoeAllToAll,
    *,
    tag: int,
    operation_id: str | None = None,
) -> CollectiveCommunicationPhase:
    request_partitions = _request_partitions(operation)
    if operation.pair_payload_bytes:
        pair_payloads = operation.pair_payload_bytes
    else:
        pair_payloads = tuple(
            (source, destination, operation.per_pair_bytes)
            for source in operation.ranks
            for destination in operation.ranks
            if source != destination
        )
    return CollectiveCommunicationPhase(
        phase_id=f"layer-{operation.layer}:ep-{operation.phase}",
        layer=operation.layer,
        participants=operation.ranks,
        segments=tuple(
            DirectedCollectiveSegment(
                source_rank=source,
                destination_rank=destination,
                payload_bytes=payload_bytes,
                tag=tag,
                request_payload_bytes=request_partitions.get(
                    (source, destination),
                    (),
                ),
            )
            for source, destination, payload_bytes in pair_payloads
            if payload_bytes > 0
        ),
        operation_id=operation_id,
    )


def step_communication_phases(
    record: StepRecord,
    dims: ModelDims,
    tp_ranks: Sequence[int],
    *,
    ep_ranks: Sequence[int] | None = None,
    routed_supply: RoutedMoeSupply | None = None,
    uniform_tokens_per_rank: int | None = None,
    activation_precision: MoeActivationPrecision | None = None,
    base_tag: int = 1000,
) -> tuple[CollectiveCommunicationPhase, ...]:
    """Expand a step into serial phases of positive directed transfers."""

    tp_ops = step_tp_allreduces(
        record,
        dims,
        tp_ranks,
        ep_ranks=ep_ranks,
        routed_supply=routed_supply,
        activation_precision=activation_precision,
    )
    moe_ops = step_moe_alltoalls(
        record,
        dims,
        ep_ranks if ep_ranks is not None else (),
        routed_supply=routed_supply,
        uniform_tokens_per_rank=uniform_tokens_per_rank,
        activation_precision=activation_precision,
    )
    tag_stride = 2 * (len(tuple(tp_ranks)) - 1) if tp_ops else 0
    moe_base_tag = base_tag + len(tp_ops) * tag_stride

    phases: list[CollectiveCommunicationPhase] = []
    for operation, index in _in_step_order(tp_ops, moe_ops):
        if isinstance(operation, TpAllReduce):
            phases.extend(
                _ring_communication_phases(
                    operation, operation_base_tag=base_tag + index * tag_stride
                )
            )
        else:
            phases.append(
                _moe_communication_phase(
                    operation,
                    tag=moe_base_tag + index,
                    operation_id=_moe_operation_id(record, operation),
                )
            )
    return tuple(phases)


def _execution_graph_communication_phases(
    graph: ExecutionGraph,
    *,
    base_tag: int,
) -> tuple[CollectiveCommunicationPhase, ...]:
    """Expand graph-owned collectives without reconstructing step policy."""

    validate_execution_graph(graph)
    if type(base_tag) is not int or base_tag < 0:
        raise ValueError("base_tag must be a nonnegative integer")

    tags = collective_goal_tags(graph, base_tag=base_tag)
    plan_by_operation = collective_plan_by_operation(graph)
    phases: list[CollectiveCommunicationPhase] = []
    for index, operation in enumerate(graph.operations):
        work = operation.work
        if isinstance(work, ComputeWork):
            continue
        if not isinstance(work, CollectiveWork):
            raise TypeError(
                f"graph.operations[{index}] carries unsupported "
                f"{type(work).__name__} in the locality projection"
            )
        layer = operation.correlation.layer
        if layer is None:
            raise ValueError(
                f"graph.operations[{index}] collective needs correlation.layer"
            )
        channel = work.channel_hint
        if channel is None:
            raise ValueError(
                f"graph.operations[{index}] collective needs channel_hint"
            )

        if plan_by_operation:
            plan = plan_by_operation[operation.operation_id]
            site = (
                "tp"
                if plan.algorithm == "ring" and channel not in MOE_A2A_PHASES
                else "ep"
            )
            extents_by_round: dict[int, list] = {}
            for extent in plan.extents:
                extents_by_round.setdefault(extent.round_index, []).append(extent)
            for round_ in plan.rounds:
                extents = extents_by_round.get(round_.round_index, [])
                if not extents:
                    continue
                suffix = (
                    f":round-{round_.round_index}" if len(plan.rounds) > 1 else ""
                )
                phases.append(
                    CollectiveCommunicationPhase(
                        phase_id=f"layer-{layer}:{site}-{channel}{suffix}",
                        layer=layer,
                        participants=plan.rank_order,
                        segments=tuple(
                            DirectedCollectiveSegment(
                                source_rank=extent.source_rank,
                                destination_rank=extent.destination_rank,
                                payload_bytes=extent.payload_bytes,
                                tag=round_.tag,
                                request_payload_bytes=(
                                    extent.request_payload_bytes
                                ),
                            )
                            for extent in extents
                        ),
                        operation_id=operation.operation_id,
                    )
                )
            continue

        operation_tags = tags[operation.operation_id]
        if work.rank_groups:
            raise ValueError(
                f"graph.operations[{index}] runs in several groups at once and "
                "needs its collective plan"
            )
        if work.collective == "all-reduce" and work.algorithm_hint == "ring":
            expected_rounds = 2 * (len(work.ranks) - 1)
            if len(operation_tags) != expected_rounds:
                raise AssertionError("ring tag allocation disagrees with its round count")
            phases.extend(
                _ring_communication_phases(
                    TpAllReduce(
                        layer=layer,
                        site=channel,
                        ranks=work.ranks,
                        payload_bytes=work.payload_bytes,
                    ),
                    operation_base_tag=operation_tags[0],
                    operation_id=operation.operation_id,
                )
            )
            continue

        if work.collective == "all-to-allv" and work.algorithm_hint == "pairwise":
            if len(operation_tags) != 1:
                raise AssertionError("pairwise tag allocation must contain one tag")
            if work.pair_payload_bytes:
                pair_payload_bytes = work.pair_payload_bytes
                per_pair_bytes = 0
            else:
                pair_payload_bytes = ()
                per_pair_bytes = work.payload_bytes
            if not pair_payload_bytes and per_pair_bytes <= 0:
                continue
            phases.append(
                _moe_communication_phase(
                    MoeAllToAll(
                        layer=layer,
                        phase=channel,
                        ranks=work.ranks,
                        per_pair_bytes=per_pair_bytes,
                        pair_payload_bytes=pair_payload_bytes,
                        request_pair_payload_bytes=work.request_pair_payload_bytes,
                        placement_epoch=operation.placement_epoch,
                    ),
                    tag=operation_tags[0],
                    operation_id=operation.operation_id,
                )
            )
            continue

        raise ValueError(
            f"graph.operations[{index}] uses unsupported collective "
            f"{work.collective!r} with algorithm {work.algorithm_hint!r}"
        )
    return tuple(phases)


def plan_execution_graph_locality(
    graph: ExecutionGraph,
    *,
    rank_mapper: RankMapper | None = None,
    nvlink_bandwidth_bytes_per_second: int = (
        DEFAULT_NVLINK_BANDWIDTH_BYTES_PER_SECOND
    ),
    base_tag: int = 1000,
) -> StepLocalityPlan:
    """Project graph-owned collective work into placement service phases.

    Operation order, collective identities, algorithms, payloads and tags all
    come from the validated ``ExecutionGraph``. The placement manifest only
    classifies the resulting directed segments as local or fabric traffic.
    Unsupported work fails during preflight, before any renderer is mutated.
    """

    if rank_mapper is not None and not isinstance(rank_mapper, RankMapper):
        raise TypeError("rank_mapper must be RankMapper or None")
    phases = _execution_graph_communication_phases(graph, base_tag=base_tag)
    if rank_mapper is not None:
        for phase in phases:
            for rank in phase.participants:
                rank_mapper.goal_rank(rank)
    classified = classify_step_locality(
        phases,
        rank_mapper=rank_mapper,
        bandwidth_bytes_per_second=nvlink_bandwidth_bytes_per_second,
    )
    return replace(
        classified,
        graph_execution_id=graph.execution_id,
        dependency_edges=effective_dependency_edges(graph),
    )


def validate_execution_graph_locality_projection(
    graph: ExecutionGraph,
    plan: StepLocalityPlan,
    *,
    rank_mapper: RankMapper | None = None,
    nvlink_bandwidth_bytes_per_second: int = (
        DEFAULT_NVLINK_BANDWIDTH_BYTES_PER_SECOND
    ),
    base_tag: int = 1000,
) -> None:
    """Reject any loss, duplication or mutation in a graph locality plan."""

    if not isinstance(plan, StepLocalityPlan):
        raise TypeError("plan must be a StepLocalityPlan")
    expected = plan_execution_graph_locality(
        graph,
        rank_mapper=rank_mapper,
        nvlink_bandwidth_bytes_per_second=nvlink_bandwidth_bytes_per_second,
        base_tag=base_tag,
    )
    if plan != expected:
        raise ValueError("locality plan does not exactly project the execution graph")


def plan_step_locality(
    record: StepRecord,
    dims: ModelDims,
    tp_ranks: Sequence[int],
    *,
    ep_ranks: Sequence[int] | None = None,
    routed_supply: RoutedMoeSupply | None = None,
    uniform_tokens_per_rank: int | None = None,
    activation_precision: MoeActivationPrecision | None = None,
    rank_mapper: RankMapper | None = None,
    nvlink_bandwidth_bytes_per_second: int = (
        DEFAULT_NVLINK_BANDWIDTH_BYTES_PER_SECOND
    ),
    base_tag: int = 1000,
) -> StepLocalityPlan:
    """Return the placement split before any renderer mutates a GOAL trace."""

    phases = step_communication_phases(
        record,
        dims,
        tp_ranks,
        ep_ranks=ep_ranks,
        routed_supply=routed_supply,
        uniform_tokens_per_rank=uniform_tokens_per_rank,
        activation_precision=activation_precision,
        base_tag=base_tag,
    )
    return classify_step_locality(
        phases,
        rank_mapper=rank_mapper,
        bandwidth_bytes_per_second=nvlink_bandwidth_bytes_per_second,
    )


@dataclass(frozen=True)
class FabricSegmentProjection:
    """One rendered fabric message joined to the semantic segment it carries."""

    phase_index: int
    phase_id: str
    goal_source_rank: int
    goal_destination_rank: int
    rendered_tag: int
    segment: DirectedCollectiveSegment

    @property
    def key(self) -> tuple[int, int, int]:
        """The backend-visible identity ``(goal source, goal destination, tag)``."""

        return (self.goal_source_rank, self.goal_destination_rank, self.rendered_tag)


@dataclass(frozen=True)
class FabricGoalProjection:
    """Step table from ``(goal source, goal destination, rendered tag)`` to segments.

    Segments of one phase share one tag and differ only by their semantic
    ``(source_rank, destination_rank)``. When a GOAL rank mapping lands two or
    more of them on one endpoint pair, the tag alone no longer tells their
    completion rows apart. ``tag_multiplier`` is ``M``, the largest number of
    one phase's fabric segments sharing one GOAL endpoint pair, maximized over
    the step's phases. Every rendered tag is ``tag * M + j``, with ``j`` the
    segment's index among its endpoint pair's segments ordered by
    ``(source_rank, destination_rank)``. Tags already differ between phases,
    so keys stay unique across the step, and ``M = 1`` renders every tag
    unchanged. A duplicate key is fatal.
    """

    tag_multiplier: int
    rows: tuple[FabricSegmentProjection, ...]
    _rows_by_phase: dict = field(
        init=False, repr=False, compare=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "rows", tuple(self.rows))
        if (
            isinstance(self.tag_multiplier, bool)
            or type(self.tag_multiplier) is not int
            or self.tag_multiplier < 1
        ):
            raise ValueError("tag_multiplier must be a positive integer")
        keys: set[tuple[int, int, int]] = set()
        by_phase: dict[str, dict[int, list[FabricSegmentProjection]]] = {}
        for row in self.rows:
            if not isinstance(row, FabricSegmentProjection):
                raise TypeError("projection rows must be FabricSegmentProjection values")
            if not isinstance(row.segment, DirectedCollectiveSegment):
                raise TypeError("projection row segment must be a DirectedCollectiveSegment")
            if row.goal_source_rank == row.goal_destination_rank:
                raise ValueError("GOAL mapping collapsed a cross-node segment")
            index = row.rendered_tag - row.segment.tag * self.tag_multiplier
            if not 0 <= index < self.tag_multiplier:
                raise ValueError("rendered tag disagrees with the collapsed-pair tag rule")
            if row.key in keys:
                raise ValueError(f"fabric GOAL projection contains duplicate key {row.key}")
            keys.add(row.key)
            by_phase.setdefault(row.phase_id, {}).setdefault(row.phase_index, []).append(row)
        object.__setattr__(
            self,
            "_rows_by_phase",
            {
                phase_id: {index: tuple(rows) for index, rows in groups.items()}
                for phase_id, groups in by_phase.items()
            },
        )

    def phase_rows(
        self,
        phase: ClassifiedCommunicationPhase,
    ) -> tuple[FabricSegmentProjection, ...]:
        """Rows of the one step phase whose fabric segments equal ``phase``'s."""

        if not isinstance(phase, ClassifiedCommunicationPhase):
            raise TypeError("phase must be a ClassifiedCommunicationPhase")
        matches = tuple(
            rows
            for rows in self._rows_by_phase.get(phase.phase.phase_id, {}).values()
            if tuple(row.segment for row in rows) == phase.fabric_segments
        )
        if len(matches) != 1:
            raise ValueError(
                "fabric GOAL projection does not cover exactly one matching phase"
            )
        return matches[0]

    def join_completions(
        self,
        completions: Iterable[object],
        *,
        row_indices: Sequence[int] | None = None,
    ) -> tuple[tuple[object, FabricSegmentProjection], ...]:
        """Join backend completion rows to semantic segments exactly once.

        Each completion exposes ``source``, ``destination``, ``tag`` and
        ``payload_bytes``. ``row_indices`` scopes the join to one artifact's
        rows. Every completion must join one scoped segment with an equal
        payload, no key may be joined twice, and every scoped segment must
        receive a completion; any violation is fatal.
        """

        scope = (
            self.rows
            if row_indices is None
            else tuple(self.rows[index] for index in row_indices)
        )
        by_key = {row.key: row for row in scope}
        if len(by_key) != len(scope):
            raise ValueError("fabric GOAL projection scope contains a duplicate key")
        joined: list[tuple[object, FabricSegmentProjection]] = []
        seen: set[tuple[int, int, int]] = set()
        for completion in completions:
            key = (completion.source, completion.destination, completion.tag)
            row = by_key.get(key)
            if row is None:
                raise ValueError(f"completion row {key} joins no fabric segment")
            if key in seen:
                raise ValueError(f"completion rows duplicate projection key {key}")
            if completion.payload_bytes != row.segment.payload_bytes:
                raise ValueError(f"completion row {key} disagrees with its segment payload")
            seen.add(key)
            joined.append((completion, row))
        if len(seen) != len(by_key):
            raise ValueError("fabric segments are missing completion rows")
        return tuple(joined)


def plan_fabric_goal_projection(
    phases: Sequence[ClassifiedCommunicationPhase],
    *,
    rank_mapper: RankMapper | None,
) -> FabricGoalProjection:
    """Assign rendered tags and build the projection table for one step.

    The mapper supplies GOAL endpoints (semantic ranks when it is absent).
    The collapsed-pair tag rule of :class:`FabricGoalProjection` then gives
    every fabric segment of every phase a backend-distinguishable key.
    """

    if rank_mapper is not None and not isinstance(rank_mapper, RankMapper):
        raise TypeError("rank_mapper must be RankMapper or None")
    phases = tuple(phases)
    endpoint_pairs: list[tuple[tuple[int, int], ...]] = []
    multiplier = 1
    for phase in phases:
        if not isinstance(phase, ClassifiedCommunicationPhase):
            raise TypeError("phases must contain ClassifiedCommunicationPhase values")
        pairs = tuple(
            (
                (
                    segment.source_rank
                    if rank_mapper is None
                    else rank_mapper.goal_rank(segment.source_rank)
                ),
                (
                    segment.destination_rank
                    if rank_mapper is None
                    else rank_mapper.goal_rank(segment.destination_rank)
                ),
            )
            for segment in phase.fabric_segments
        )
        counts: dict[tuple[int, int], int] = {}
        for source, destination in pairs:
            if source == destination:
                raise ValueError("GOAL mapping collapsed a cross-node segment")
            counts[(source, destination)] = counts.get((source, destination), 0) + 1
        multiplier = max(multiplier, max(counts.values(), default=1))
        endpoint_pairs.append(pairs)

    rows: list[FabricSegmentProjection] = []
    for phase_index, (phase, pairs) in enumerate(zip(phases, endpoint_pairs, strict=True)):
        segments = phase.fabric_segments
        members: dict[tuple[int, int], list[int]] = {}
        for position, pair in enumerate(pairs):
            members.setdefault(pair, []).append(position)
        index_in_pair: dict[int, int] = {}
        for positions in members.values():
            ordered = sorted(
                positions,
                key=lambda position: (
                    segments[position].source_rank,
                    segments[position].destination_rank,
                    position,
                ),
            )
            for index, position in enumerate(ordered):
                index_in_pair[position] = index
        rows.extend(
            FabricSegmentProjection(
                phase_index=phase_index,
                phase_id=phase.phase.phase_id,
                goal_source_rank=pair[0],
                goal_destination_rank=pair[1],
                rendered_tag=segment.tag * multiplier + index_in_pair[position],
                segment=segment,
            )
            for position, (pair, segment) in enumerate(zip(pairs, segments, strict=True))
        )
    return FabricGoalProjection(tag_multiplier=multiplier, rows=tuple(rows))


def render_fabric_phase_goal(
    phase: ClassifiedCommunicationPhase,
    *,
    rank_mapper: RankMapper | None,
    num_goal_ranks: int | None = None,
    projection: FabricGoalProjection | None = None,
) -> GoalTrace:
    """Render one isolated phase's cross-node segments to the fabric.

    Local analytic service is intentionally outside this GOAL rank space. This
    artifact contains service for one already ordered graph-owned phase. The
    caller must use the plan's effective dependency boundaries when composing
    several phase results. With no placement mapper, semantic ranks are GOAL
    ranks and every segment in the classified phase stays on the fabric.
    ``projection`` is the step's :class:`FabricGoalProjection`, which fixes the
    rendered tags; its absence projects this phase alone.
    """

    if not isinstance(phase, ClassifiedCommunicationPhase):
        raise TypeError("phase must be a ClassifiedCommunicationPhase")
    if not phase.fabric_segments:
        raise ValueError("a fabric phase needs at least one cross-node segment")
    if rank_mapper is not None and not isinstance(rank_mapper, RankMapper):
        raise TypeError("rank_mapper must be RankMapper or None")
    if projection is None:
        projection = plan_fabric_goal_projection((phase,), rank_mapper=rank_mapper)
    elif not isinstance(projection, FabricGoalProjection):
        raise TypeError("projection must be FabricGoalProjection or None")
    endpoint_pairs = tuple(
        (row.goal_source_rank, row.goal_destination_rank, row.segment, row.rendered_tag)
        for row in projection.phase_rows(phase)
    )
    for source, destination, segment, _ in endpoint_pairs:
        expected = (
            (segment.source_rank, segment.destination_rank)
            if rank_mapper is None
            else (
                rank_mapper.goal_rank(segment.source_rank),
                rank_mapper.goal_rank(segment.destination_rank),
            )
        )
        if (source, destination) != expected:
            raise ValueError("fabric GOAL projection disagrees with the rank mapper")
        if source == destination:
            raise ValueError("GOAL mapping collapsed a cross-node segment")
    used_goal_ranks = {
        rank
        for source, destination, _, _ in endpoint_pairs
        for rank in (source, destination)
    }
    minimum_ranks = max(used_goal_ranks) + 1
    if num_goal_ranks is None:
        mapped_ranks = 0 if rank_mapper is None else rank_mapper.num_goal_ranks()
        num_goal_ranks = max(minimum_ranks, mapped_ranks)
    if num_goal_ranks < minimum_ranks:
        raise ValueError(
            f"num_goal_ranks={num_goal_ranks} cannot contain rank {minimum_ranks - 1}"
        )
    trace = GoalTrace(num_goal_ranks)
    for source, destination, segment, rendered_tag in endpoint_pairs:
        send = trace.rank(source).send(
            segment.payload_bytes,
            to=destination,
            tag=rendered_tag,
            operation_id=phase.phase.operation_id,
        )
        receive = trace.rank(destination).recv(
            segment.payload_bytes,
            source=source,
            tag=rendered_tag,
            operation_id=phase.phase.operation_id,
        )
        trace.record_message(
            GoalMessage(
                operation_id=phase.phase.operation_id,
                source_rank=source,
                destination_rank=destination,
                payload_bytes=segment.payload_bytes,
                tag=rendered_tag,
                send_label=send,
                receive_label=receive,
                request_payload_bytes=segment.request_payload_bytes,
            )
        )
    for goal_rank in range(num_goal_ranks):
        if goal_rank not in used_goal_ranks:
            trace.rank(goal_rank).calc(0)
    return trace
