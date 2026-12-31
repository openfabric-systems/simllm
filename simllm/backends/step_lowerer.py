"""Serial ``StepRecord`` to ``ExecutionGraph`` compatibility lowering.

The fallback schedule in this module deliberately matches
``HtsimStepSink`` and ``traffic.render_step_goal``.  It is not a claim about
the concurrency of a real framework.  Adapters that captured a real device
schedule pass framework-neutral :class:`ExecutionObservations` instead, and
those observations become the graph without reconstructing framework policy
from token counts.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from simllm.compute import (
    GPU_ENVELOPES,
    ComputeProvider,
    GpuSpec,
    HostInitiationModel,
    ModelDims,
    RooflineProvider,
    RoutedComputeConfig,
    layer_durations_ps,
    layer_work,
    layers_are_alike,
    reads_as_plain,
    step_kernel,
)
from simllm.core.execution import (
    CollectiveWork,
    ComputeWork,
    ExecutionGraph,
    ExecutionLowerer,
    ExecutionObservations,
    ExecutionOperation,
    KvCacheWork,
    OperationCorrelation,
)
from simllm.core.execution_io import (
    execution_graph_from_observations,
    validate_execution_graph,
)
from simllm.core.step import StepRecord
from simllm.traffic import (
    MOE_LAYER_ORDERING_SHARED_OVERLAP,
    MOE_LAYER_ORDERING_WHOLE_SERIAL,
    MoeActivationPrecision,
    MoeAllToAll,
    MoeLayerComputeSplit,
    RoutedMoeSupply,
    StepCollective,
    StepCollectiveForm,
    TpAllReduce,
    gathering_step_collectives,
    lower_step_observations,
    plan_execution_graph_collectives,
    serial_step_collectives,
    step_moe_alltoalls,
    step_tp_allreduces,
)


@dataclass(frozen=True)
class SerialStepLowererConfig:
    """Framework-neutral inputs for the serial compatibility schedule.

    ``tp_ranks`` and ``ep_ranks`` are semantic global ranks. A later
    backend mapping step may translate them to simulator endpoint ranks.
    ``routed_moe_supply`` optionally replaces the uniform MoE compatibility
    payload with captured ordered-pair sizes and the selected placement epoch.

    ``attach_collective_plan`` defaults to True, which makes the immutable
    traffic-owned ``CollectivePlan`` the physical authority of every lowered
    graph. Setting it False is the explicit compatibility bypass described on
    :class:`SerialStepLowerer`.

    ``collective_form`` declares the expert exchange and sequence parallelism.
    Without it, declared ``ep_ranks`` mean a reducing all-to-all. With a
    reduction over the tensor-parallel group, ``ep_ranks`` may name that group.

    ``allow_overlapping_operations`` states that the consumer of the graph runs
    independent operations at the same time. It admits a shared expert that runs
    beside the exchange of the routed experts.

    ``kv_service_rate_bps`` takes the reads of the KV cache out of the kernels and
    serves them, and the writes, as operations of every layer. It is the memory
    rate of the runtime that executes the graph. Every step then needs its observed
    KV operations; see :mod:`simllm.backends.kv_service`.
    """

    dims: ModelDims
    tp_ranks: Sequence[int]
    ep_ranks: Sequence[int] | None = None
    provider: ComputeProvider = field(default_factory=lambda: RooflineProvider(efficiency=0.7))
    gpu: GpuSpec = GPU_ENVELOPES["b100"]
    host_model: HostInitiationModel = field(default_factory=HostInitiationModel.ideal)
    routed_moe_supply: RoutedMoeSupply | None = None
    moe_activation_precision: MoeActivationPrecision | None = None
    attach_collective_plan: bool = True
    routed_compute: RoutedComputeConfig | None = None
    moe_layer_split: (
        MoeLayerComputeSplit
        | Callable[[StepRecord, SerialStepTiming], MoeLayerComputeSplit]
        | None
    ) = None
    local_experts_by_rank: Mapping[int, int] | None = None
    uniform_tokens_per_rank: int | None = None
    collective_form: StepCollectiveForm | None = None
    allow_overlapping_operations: bool = False
    kv_service_rate_bps: int | None = None

    def __post_init__(self) -> None:
        if type(self.allow_overlapping_operations) is not bool:
            raise TypeError("allow_overlapping_operations must be a bool")
        tp_ranks = tuple(self.tp_ranks)
        ep_ranks = None if self.ep_ranks is None else tuple(self.ep_ranks)
        if not tp_ranks:
            raise ValueError("tp_ranks must contain at least one rank")
        if len(set(tp_ranks)) != len(tp_ranks):
            raise ValueError("tp_ranks must not contain duplicates")
        if any(rank < 0 for rank in tp_ranks):
            raise ValueError("tp_ranks must be non-negative")
        if ep_ranks is not None:
            if len(set(ep_ranks)) != len(ep_ranks):
                raise ValueError("ep_ranks must not contain duplicates")
            if any(rank < 0 for rank in ep_ranks):
                raise ValueError("ep_ranks must be non-negative")
        if self.dims.num_layers <= 0:
            raise ValueError("dims.num_layers must be positive")
        if self.local_experts_by_rank is not None:
            if not isinstance(self.local_experts_by_rank, Mapping):
                raise TypeError(
                    "local_experts_by_rank must be a mapping of rank -> count or None"
                )
            if self.dims.num_experts <= 0:
                raise ValueError(
                    "local_experts_by_rank requires MoE ModelDims (num_experts > 0)"
                )
            if not self.local_experts_by_rank:
                raise ValueError("local_experts_by_rank must not be empty")
            normalized_local: dict[int, int] = {}
            for rank_key, count_val in self.local_experts_by_rank.items():
                if type(rank_key) is not int or rank_key < 0:
                    raise ValueError(
                        f"local_experts_by_rank key must be a non-negative integer, "
                        f"got {rank_key!r}"
                    )
                if (
                    type(count_val) is not int
                    or not 0 <= count_val <= self.dims.num_experts
                ):
                    raise ValueError(
                        f"local_experts_by_rank[{rank_key}] must be in "
                        f"[0, {self.dims.num_experts}], got {count_val!r}"
                    )
                normalized_local[rank_key] = count_val
            required_ranks = list(dict.fromkeys((*tp_ranks, *(ep_ranks or ()))))
            missing = [
                rank for rank in required_ranks if rank not in normalized_local
            ]
            if missing:
                raise ValueError(
                    f"local_experts_by_rank omits active participant ranks {missing}"
                )
            object.__setattr__(
                self, "local_experts_by_rank", dict(normalized_local)
            )
        if self.routed_moe_supply is not None and not isinstance(
            self.routed_moe_supply, RoutedMoeSupply
        ):
            raise TypeError("routed_moe_supply must be RoutedMoeSupply or None")
        if self.uniform_tokens_per_rank is not None:
            if (
                isinstance(self.uniform_tokens_per_rank, bool)
                or type(self.uniform_tokens_per_rank) is not int
                or self.uniform_tokens_per_rank < 1
            ):
                raise ValueError(
                    "uniform_tokens_per_rank must be a positive integer or None"
                )
            if self.routed_moe_supply is not None:
                raise ValueError(
                    "uniform_tokens_per_rank and routed_moe_supply are mutually exclusive"
                )
        if self.moe_activation_precision is not None and not isinstance(
            self.moe_activation_precision, MoeActivationPrecision
        ):
            raise TypeError(
                "moe_activation_precision must be MoeActivationPrecision or None"
            )
        if not isinstance(self.attach_collective_plan, bool):
            raise TypeError("attach_collective_plan must be a bool")
        if self.collective_form is not None:
            if not isinstance(self.collective_form, StepCollectiveForm):
                raise TypeError("collective_form must be a StepCollectiveForm or None")
            self.collective_form.check(self.dims, tp_ranks, ep_ranks)
            self.collective_form.reject(
                routed_moe_supply=self.routed_moe_supply,
                uniform_tokens_per_rank=self.uniform_tokens_per_rank,
                moe_layer_split=self.moe_layer_split,
                routed_compute=self.routed_compute,
                a_graph_without_its_collective_plan=not self.attach_collective_plan,
            )
        if not isinstance(self.host_model, HostInitiationModel):
            raise TypeError("host_model must be a HostInitiationModel")
        self.host_model.validate_device(self.gpu)
        if self.routed_compute is not None and self.moe_layer_split is not None:
            raise ValueError(
                "routed_compute and moe_layer_split are mutually exclusive MoE "
                "compute lowerings"
            )
        if self.moe_layer_split is not None:
            if not isinstance(self.moe_layer_split, MoeLayerComputeSplit) and not callable(
                self.moe_layer_split
            ):
                raise TypeError(
                    "moe_layer_split must be a MoeLayerComputeSplit, callable, or None"
                )
            if isinstance(self.moe_layer_split, MoeLayerComputeSplit):
                self.moe_layer_split.resolve_for_step(self.dims, ep_ranks)
        if self.routed_compute is not None:
            if not isinstance(self.routed_compute, RoutedComputeConfig):
                raise TypeError("routed_compute must be RoutedComputeConfig or None")
            if self.routed_moe_supply is None:
                raise ValueError("routed compute requires one RoutedMoeSupply")
            if ep_ranks is None or len(ep_ranks) < 2:
                raise ValueError("routed compute requires at least two expert-owner ranks")
            if tp_ranks != (self.routed_moe_supply.engine_rank,):
                raise ValueError("routed compute requires TP1 at the token-owning engine")
            if self.dims.num_experts <= 0 or self.dims.defaulted_fields:
                raise ValueError("routed compute requires explicit all-MoE model geometry")
            if not reads_as_plain(self.dims):
                raise ValueError(
                    "routed compute prices routed experts only; a dense layer or a shared "
                    "expert has no group to run in (COMP-94)"
                )
            for name in (
                "num_layers", "hidden_size", "num_heads", "num_kv_heads",
                "head_size", "vocab_size", "dtype_bytes", "num_experts",
                "top_k", "moe_intermediate_size",
            ):
                value = getattr(self.dims, name)
                if type(value) is not int or value <= 0:
                    raise ValueError(f"routed compute requires positive integer {name}")
            if not self.host_model.is_ideal:
                raise ValueError("routed compute currently requires ideal host initiation")
            self.routed_compute.validate_gpu(self.gpu)
        if self.kv_service_rate_bps is not None:
            if type(self.kv_service_rate_bps) is not int or self.kv_service_rate_bps <= 0:
                raise ValueError("kv_service_rate_bps must be a positive integer or None")
            if len(tp_ranks) != 1 or ep_ranks is not None:
                raise ValueError(
                    "kv_service_rate_bps serves the KV cache of one rank; it takes neither "
                    f"tp_ranks={tp_ranks} nor ep_ranks={ep_ranks} (VLLM-58)"
                )
            if self.moe_layer_split is not None or self.routed_compute is not None:
                raise ValueError(
                    "kv_service_rate_bps takes the KV reads out of the one computation of a "
                    "layer; moe_layer_split and routed_compute have several"
                )
        object.__setattr__(self, "tp_ranks", tp_ranks)
        object.__setattr__(self, "ep_ranks", ep_ranks)

    @property
    def exchange_ranks(self) -> Sequence[int] | None:
        """The expert group whose members exchange tokens."""

        form = self.collective_form
        return self.ep_ranks if form is None else form.exchange_ranks(self.ep_ranks)


def adopt_expert_exchange(
    config: Any, ep_ranks: Sequence[int], form: StepCollectiveForm, *, sink: object
) -> Any:
    """Return a sink's configuration with the adapter's expert group and form.

    A sink that already declares both keeps them if they agree. It cannot adopt
    others once it has executed a step.
    """

    if not isinstance(form, StepCollectiveForm):
        raise TypeError("form must be a StepCollectiveForm")
    ranks = tuple(ep_ranks)
    declared = None if config.ep_ranks is None else tuple(config.ep_ranks)
    if declared not in (None, ranks) or config.collective_form not in (None, form):
        raise RuntimeError(
            f"{type(sink).__name__} already declares the expert group {declared} and "
            f"{config.collective_form}, which disagrees with the adapter-derived "
            f"{ranks} and {form}"
        )
    if (declared, config.collective_form) == (ranks, form):
        return config
    if sink.outcomes:
        raise RuntimeError("cannot bind an expert exchange after step execution")
    return replace(config, ep_ranks=ranks, collective_form=form)


@dataclass(frozen=True)
class SerialStepTiming:
    """Compute timing selected while lowering one serial step.

    ``compute_estimate_ps`` keeps the provider's fused estimate plus host
    initiation. ``layer_calc_ns`` is the exact whole-nanosecond sequence
    represented by GOAL and by the graph's compute operations.
    """

    compute_estimate_ps: int
    layer_calc_ns: tuple[int, ...]
    per_layer_calc_ns: int | None
    num_sampled: int
    sample_count_exact: bool
    uncertainty_fraction: float
    host_profile: str = "ideal"
    host_launch_class: str = "none"
    host_launch_count: int = 0
    provider_compute_ps: int = 0
    host_launch_floor_ps: int = 0
    host_launch_floor_lower_ps: int = 0
    host_launch_floor_upper_ps: int = 0
    host_empirical_lower_ps: int = 0
    host_empirical_upper_ps: int = 0
    exposed_host_ps: int = 0
    #: which term set the represented duration: the provider's own bound name
    #: when it survived, or ``host-initiation`` when the launch floor replaced
    #: it. ``HostInitiationModel`` decides this and nothing downstream can
    #: recompute it, so it is carried rather than inferred.
    represented_bound: str = ""


def _execution_id(record: StepRecord) -> str:
    return f"step-{record.step_index}"


def _empty_graph(record: StepRecord) -> ExecutionGraph:
    """Return the graph of a step that computes no token."""

    graph = ExecutionGraph(
        execution_id=_execution_id(record),
        step_index=record.step_index,
        released_at_ps=record.virtual_time_ps,
    )
    validate_execution_graph(graph)
    return graph


def _unique(values: Sequence[int] | Sequence[str]) -> tuple:
    return tuple(dict.fromkeys(values))


def _split_integer(total: int, count: int, index: int) -> int:
    quotient, remainder = divmod(total, count)
    return quotient + (1 if index < remainder else 0)


class SerialStepLowerer(ExecutionLowerer):
    """Lower a step to observed work or to the exact serial fallback.

    Supplying ``observations`` is an explicit choice, including when the
    observation tuple is empty.  With no observations, a non-drain record is
    rendered as one compute operation per participant and layer, followed by
    the same TP and EP collective sequence as the diagnostic GOAL path.

    Every lowered graph carries the traffic-owned ``CollectivePlan`` by
    default, so the runtime schedules declared rounds, tags, chunks and
    directed extents instead of reconstructing them from semantic work.
    ``SerialStepLowererConfig.attach_collective_plan=False`` is the explicit
    bypass and preserves the accepted absent-plan v1 wire form, its serial
    timing and its completion order exactly.
    """

    def __init__(self, config: SerialStepLowererConfig) -> None:
        self.config = config

    def _finish(self, graph: ExecutionGraph) -> ExecutionGraph:
        """Attach the traffic-owned plan unless the bypass was selected."""

        if not self.config.attach_collective_plan:
            return graph
        return plan_execution_graph_collectives(graph)

    @staticmethod
    def _to_goal_layer_calc_ns(
        layer_duration_ps: Sequence[int],
    ) -> tuple[int, ...]:
        """Truncate cumulative layer boundaries to whole GOAL nanoseconds."""

        previous_boundary_ns = 0
        cumulative_ps = 0
        result = []
        for duration_ps in layer_duration_ps:
            cumulative_ps += duration_ps
            boundary_ns = cumulative_ps // 1000
            result.append(boundary_ns - previous_boundary_ns)
            previous_boundary_ns = boundary_ns
        return tuple(result)

    def _timing_for_dims(
        self,
        record: StepRecord,
        dims: ModelDims,
    ) -> SerialStepTiming:
        cfg = self.config
        if cfg.routed_compute is not None:
            raise ValueError("routed service is per rank and operation; consume its graph")
        num_sampled = record.num_sampled
        if num_sampled is None:
            num_sampled = len(record.scheduled)
        kernel = step_kernel(dims, record, num_sampled=num_sampled)
        fused = cfg.provider.estimate(kernel, cfg.gpu)
        represented = cfg.host_model.represented_estimate(fused, cfg.gpu)
        compute_estimate_ps = represented.duration_ps
        estimates = cfg.provider.estimate_layers(
            kernel,
            cfg.gpu,
            dims.num_layers,
        )
        alike = layers_are_alike(dims)
        if estimates is None and alike:
            per_layer_calc_ns = compute_estimate_ps // (
                dims.num_layers * 1000
            )
            layer_calc_ns = (per_layer_calc_ns,) * dims.num_layers
        elif estimates is None:
            layer_calc_ns = self._to_goal_layer_calc_ns(
                layer_durations_ps(
                    dims,
                    kernel,
                    cfg.gpu,
                    bound=fused.bound,
                    duration_ps=compute_estimate_ps,
                    head_in_last_layer=False,
                )
            )
            per_layer_calc_ns = None
        else:
            if len(estimates) != dims.num_layers:
                raise ValueError(
                    "provider layer breakdown length "
                    f"{len(estimates)} does not match "
                    f"num_layers={dims.num_layers}"
                )
            layer_duration_ps = tuple(
                estimate.duration_ps for estimate in estimates
            )
            if any(duration_ps < 0 for duration_ps in layer_duration_ps):
                raise ValueError(
                    "provider layer breakdown durations must be nonnegative"
                )
            if sum(layer_duration_ps) != fused.duration_ps:
                raise ValueError(
                    "provider layer breakdown sum "
                    f"{sum(layer_duration_ps)} ps does not match fused estimate "
                    f"{fused.duration_ps} ps"
                )
            if not alike:
                layer_duration_ps = layer_durations_ps(
                    dims,
                    kernel,
                    cfg.gpu,
                    bound=fused.bound,
                    duration_ps=fused.duration_ps,
                    head_in_last_layer=True,
                )
            layer_calc_ns = self._to_goal_layer_calc_ns(
                (
                    layer_duration_ps[0] + represented.exposed_ps,
                    *layer_duration_ps[1:],
                )
            )
            per_layer_calc_ns = (
                layer_calc_ns[0]
                if all(value == layer_calc_ns[0] for value in layer_calc_ns)
                else None
            )
        if cfg.host_model.is_calibrated:
            target_calc_ns = (compute_estimate_ps + 999) // 1000
            shortfall_ns = target_calc_ns - sum(layer_calc_ns)
            if shortfall_ns < 0:
                raise AssertionError(
                    "calibrated layer timing exceeds its whole-nanosecond enclosure"
                )
            if shortfall_ns:
                layer_calc_ns = (
                    layer_calc_ns[0] + shortfall_ns,
                    *layer_calc_ns[1:],
                )
            per_layer_calc_ns = (
                layer_calc_ns[0]
                if all(value == layer_calc_ns[0] for value in layer_calc_ns)
                else None
            )
        return SerialStepTiming(
            compute_estimate_ps=compute_estimate_ps,
            layer_calc_ns=layer_calc_ns,
            per_layer_calc_ns=per_layer_calc_ns,
            num_sampled=num_sampled,
            sample_count_exact=record.num_sampled is not None,
            uncertainty_fraction=represented.uncertainty_fraction,
            host_profile=cfg.host_model.profile,
            host_launch_class=cfg.host_model.launch_class,
            host_launch_count=cfg.host_model.launch_count,
            provider_compute_ps=represented.provider_duration_ps,
            host_launch_floor_ps=represented.launch_floor_ps,
            host_launch_floor_lower_ps=represented.launch_floor_lower_ps,
            host_launch_floor_upper_ps=represented.launch_floor_upper_ps,
            host_empirical_lower_ps=represented.empirical_lower_ps,
            host_empirical_upper_ps=represented.empirical_upper_ps,
            exposed_host_ps=represented.exposed_ps,
            represented_bound=represented.bound,
        )

    def rank_dims(self) -> dict[int, ModelDims]:
        """Return per-participant ``ModelDims`` under ``local_experts_by_rank``."""

        cfg = self.config
        ranks = tuple(dict.fromkeys((*cfg.tp_ranks, *(cfg.ep_ranks or ()))))
        if cfg.local_experts_by_rank is None:
            return {rank: cfg.dims for rank in ranks}
        return {
            rank: replace(
                cfg.dims, local_num_experts=cfg.local_experts_by_rank[rank]
            )
            for rank in ranks
        }

    def rank_timings(self, record: StepRecord) -> dict[int, SerialStepTiming]:
        """Return per-participant ``SerialStepTiming`` records."""

        return {
            rank: self._timing_for_dims(record, dims)
            for rank, dims in self.rank_dims().items()
        }

    def timing(self, record: StepRecord) -> SerialStepTiming:
        """Return the provider timing used by :meth:`lower`.

        This is the sole serial-fallback quantization path. Consumers that
        report represented compute use this record instead of re-estimating
        or dividing the fused duration independently. When
        ``local_experts_by_rank`` is active, returns the bottleneck rank's
        timing across the participant set.
        """

        cfg = self.config
        if cfg.local_experts_by_rank is None:
            return self._timing_for_dims(record, cfg.dims)
        per_rank = self.rank_timings(record)
        return max(
            per_rank.values(),
            key=lambda item: (sum(item.layer_calc_ns), item.compute_estimate_ps),
        )

    def lower(
        self,
        record: StepRecord,
        observations: ExecutionObservations | None = None,
    ) -> ExecutionGraph:
        execution_id = _execution_id(record)
        if self.config.routed_compute is not None:
            if observations is not None:
                raise ValueError("routed compute conflicts with an observed schedule")
            from simllm.backends.routed_step_lowerer import lower_routed_step
            return self._finish(lower_routed_step(record, self.config))
        if self.config.kv_service_rate_bps is not None:
            return self._finish(self._lower_with_kv(record, observations))
        if observations is not None:
            return self._finish(
                execution_graph_from_observations(
                    record,
                    observations,
                    execution_id=execution_id,
                )
            )

        if record.total_new_tokens <= 0:
            return _empty_graph(record)

        timing = self.timing(record)
        return self._finish(self._lower_serial(record, execution_id, timing))

    def _lower_with_kv(
        self,
        record: StepRecord,
        observations: ExecutionObservations | None,
    ) -> ExecutionGraph:
        """Lower a step whose layers read and write the KV cache on their own."""

        from simllm.backends.kv_service import serve_layer_kv

        if observations is None:
            raise ValueError(
                "kv_service_rate_bps takes the KV reads out of the kernels, so every step "
                "needs its observed KV operations"
            )
        serial = (
            _empty_graph(record)
            if record.total_new_tokens <= 0
            else self._lower_serial(record, _execution_id(record), self.timing(record))
        )
        return serve_layer_kv(serial, record, self.config, observations)

    def lower_with_timing(
        self,
        record: StepRecord,
    ) -> tuple[ExecutionGraph, SerialStepTiming]:
        """Lower once and return the exact timing used by the graph."""

        if self.config.kv_service_rate_bps is not None:
            raise ValueError(
                "kv_service_rate_bps changes the time of the kernels by what is observed, so "
                "a step has no timing of its own"
            )
        execution_id = _execution_id(record)
        timing = self.timing(record)
        if record.total_new_tokens <= 0:
            return _empty_graph(record), timing
        return (
            self._finish(self._lower_serial(record, execution_id, timing)),
            timing,
        )

    def _lower_serial(
        self,
        record: StepRecord,
        execution_id: str,
        timing: SerialStepTiming,
    ) -> ExecutionGraph:
        cfg = self.config
        active_split_spec = (
            cfg.moe_layer_split(record, timing)
            if callable(cfg.moe_layer_split)
            else cfg.moe_layer_split
        )
        if active_split_spec is not None and not isinstance(
            active_split_spec, MoeLayerComputeSplit
        ):
            raise TypeError(
                "moe_layer_split callable must return a MoeLayerComputeSplit"
            )
        ep_ranks = cfg.exchange_ranks
        resolved_split = (
            active_split_spec.resolve_for_step(cfg.dims, ep_ranks)
            if active_split_spec is not None
            else None
        )
        tp_ops: list[TpAllReduce] = []
        moe_ops: list[MoeAllToAll] = []
        if cfg.collective_form is not None and cfg.collective_form.has_gathers:
            collectives = gathering_step_collectives(
                record,
                cfg.dims,
                cfg.tp_ranks,
                ep_ranks,
                cfg.collective_form,
                cfg.moe_activation_precision,
            )
        else:
            tp_ops = step_tp_allreduces(
                record,
                cfg.dims,
                cfg.tp_ranks,
                ep_ranks=ep_ranks,
                routed_supply=cfg.routed_moe_supply,
                retain_mlp_site=(
                    resolved_split.retain_mlp_tp_allreduce
                    if resolved_split is not None
                    else False
                ),
                activation_precision=cfg.moe_activation_precision,
            )
            moe_ops = step_moe_alltoalls(
                record,
                cfg.dims,
                ep_ranks if ep_ranks is not None else (),
                routed_supply=cfg.routed_moe_supply,
                uniform_tokens_per_rank=cfg.uniform_tokens_per_rank,
                activation_precision=cfg.moe_activation_precision,
            )
            collectives = serial_step_collectives(tp_ops, moe_ops)

        participants = _unique(
            (*cfg.tp_ranks, *(rank for item in collectives for rank in item.work.ranks))
        )

        kernel = step_kernel(cfg.dims, record, num_sampled=timing.num_sampled)
        request_ids = tuple(request.request_id for request in record.scheduled)

        tp_by_key = {(op.layer, op.site): op for op in tp_ops}
        moe_by_key = {(op.layer, op.phase): op for op in moe_ops}
        operations: list[ExecutionOperation] = []
        #: the operations that each rank has to finish before it goes on
        tails: dict[int, tuple[str, ...]] = {}
        #: what a mixed stack finishes before anything goes on. All engines run in step, but
        #: a dense layer has no collective that joins them, and in the all-to-all form only
        #: the first engine's reductions are in the graph.
        last_stage: tuple[str, ...] = ()
        in_step = not reads_as_plain(cfg.dims)

        work_of_layers = layer_work(cfg.dims, kernel)

        if (
            resolved_split is not None
            and resolved_split.ordering != MOE_LAYER_ORDERING_WHOLE_SERIAL
        ):
            overlaps = resolved_split.ordering == MOE_LAYER_ORDERING_SHARED_OVERLAP
            if overlaps and not cfg.allow_overlapping_operations:
                raise ValueError(
                    "quiescent SerialStepLowerer artifacts cannot overlap "
                    "shared_expert_ns across multi-artifact dispatch/combine; "
                    "use render_step_goal for continuous-time GOAL overlap, or a step "
                    "sink with artifact_order='dependencies'"
                )
            if not moe_ops:
                raise ValueError(
                    "split MoE layer ordering requires active MoE all-to-all operations"
                )
            ep_participants = tuple(moe_ops[0].ranks)

            def _emit_tp_site(layer_idx: int, site_name: str, corr: OperationCorrelation) -> None:
                tp_op = tp_by_key.get((layer_idx, site_name))
                if tp_op is None:
                    return
                op_id = f"{execution_id}:layer-{layer_idx}:tp-{site_name}"
                operations.append(
                    ExecutionOperation(
                        operation_id=op_id,
                        rank=tp_op.ranks[0],
                        logical_queue=f"cuda:{tp_op.ranks[0]}:nccl:tp",
                        work=CollectiveWork(
                            collective="all-reduce",
                            ranks=tp_op.ranks,
                            payload_bytes=tp_op.payload_bytes,
                            algorithm_hint="ring",
                            channel_hint=site_name,
                        ),
                        correlation=corr,
                        participant_local_depends_on=_unique(
                            tuple(name for rank in tp_op.ranks for name in tails.get(rank, ()))
                        ),
                    )
                )
                for rank in tp_op.ranks:
                    tails[rank] = (op_id,)

            def _emit_ep_phase(layer_idx: int, phase_name: str, corr: OperationCorrelation) -> None:
                moe_op = moe_by_key.get((layer_idx, phase_name))
                if moe_op is None:
                    return
                op_id = f"{execution_id}:layer-{layer_idx}:ep-{phase_name}"
                operations.append(
                    ExecutionOperation(
                        operation_id=op_id,
                        rank=moe_op.ranks[0],
                        logical_queue=f"cuda:{moe_op.ranks[0]}:nccl:ep",
                        work=CollectiveWork(
                            collective="all-to-allv",
                            ranks=moe_op.ranks,
                            payload_bytes=moe_op.per_pair_bytes,
                            algorithm_hint="pairwise",
                            channel_hint=phase_name,
                            pair_payload_bytes=tuple(
                                sorted(moe_op.pair_payload_bytes)
                            ),
                            request_pair_payload_bytes=tuple(
                                sorted(moe_op.request_pair_payload_bytes)
                            ),
                        ),
                        correlation=corr,
                        placement_epoch=moe_op.placement_epoch,
                        participant_local_depends_on=_unique(
                            tuple(name for rank in moe_op.ranks for name in tails.get(rank, ()))
                        ),
                    )
                )
                for rank in moe_op.ranks:
                    tails[rank] = (op_id,)

            def _emit_stage(
                rank: int,
                stage: str,
                duration_ns: int,
                share: tuple[int, int],
                corr: OperationCorrelation,
                *,
                queue: str = "compute",
            ) -> str:
                """Emit one of the computations that split a layer of a rank."""

                op_id = f"{execution_id}:layer-{corr.layer}:rank-{rank}:{stage}"
                flops, hbm_bytes = share
                operations.append(
                    ExecutionOperation(
                        operation_id=op_id,
                        rank=rank,
                        logical_queue=f"cuda:{rank}:{queue}",
                        work=ComputeWork(
                            kernel=kernel.name,
                            config=kernel.config + (("layer", corr.layer), ("stage", stage)),
                            flops=flops,
                            hbm_bytes=hbm_bytes,
                            nominal_duration_ps=duration_ns * 1000,
                            uncertainty_fraction=timing.uncertainty_fraction,
                        ),
                        correlation=corr,
                        participant_local_depends_on=tails.get(rank, ()),
                    )
                )
                return op_id

            for layer in range(cfg.dims.num_layers):
                correlation = OperationCorrelation(
                    request_ids=request_ids,
                    batch_id=execution_id,
                    layer=layer,
                )
                layer_flops, layer_bytes = work_of_layers[layer]
                pre_ns = resolved_split.pre_dispatch_ns[layer]
                routed_by_rank = resolved_split.routed_expert_by_rank_ns[layer]
                shared_ns = resolved_split.shared_expert_ns[layer]
                post_ns = resolved_split.post_combine_ns[layer]
                # The shared expert runs after the routed ones, or beside the exchange.
                inline_ns, beside_ns = (0, shared_ns) if overlaps else (shared_ns, 0)
                has_expert = any(
                    routed_by_rank[rank] + inline_ns > 0 for rank in ep_participants
                )
                shares = {}
                for rank in participants:
                    count = int(pre_ns > 0) + int(post_ns > 0)
                    if rank in ep_participants:
                        count += int(has_expert) + int(beside_ns > 0)
                    count = max(count, 1)
                    shares[rank] = iter(
                        [
                            (
                                _split_integer(layer_flops, count, index),
                                _split_integer(layer_bytes, count, index),
                            )
                            for index in range(count)
                        ]
                    )

                if pre_ns > 0:
                    for rank in participants:
                        share = next(shares[rank])
                        tails[rank] = (
                            _emit_stage(rank, "pre-dispatch", pre_ns, share, correlation),
                        )

                _emit_tp_site(layer, "attention", correlation)
                beside: dict[int, str] = {}
                if beside_ns > 0:
                    for rank in ep_participants:
                        beside[rank] = _emit_stage(
                            rank,
                            "shared-expert",
                            beside_ns,
                            next(shares[rank]),
                            correlation,
                            queue="compute:shared",
                        )
                _emit_ep_phase(layer, "dispatch", correlation)

                if has_expert:
                    for rank in ep_participants:
                        between_ns = routed_by_rank[rank] + inline_ns
                        share = next(shares[rank])
                        tails[rank] = (
                            _emit_stage(rank, "expert-mlp", between_ns, share, correlation),
                        )

                _emit_ep_phase(layer, "combine", correlation)
                for rank, name in beside.items():
                    tails[rank] = (*tails.get(rank, ()), name)
                _emit_tp_site(layer, "mlp", correlation)

                if post_ns > 0:
                    for rank in participants:
                        share = next(shares[rank])
                        tails[rank] = (
                            _emit_stage(rank, "post-combine", post_ns, share, correlation),
                        )
        else:
            per_rank_timing: dict[int, SerialStepTiming] | None = None
            per_rank_work: dict[int, tuple[tuple[int, int], ...]] | None = None
            if cfg.local_experts_by_rank is not None:
                per_rank_timing = {}
                per_rank_work = {}
                for rank in participants:
                    rank_dims = replace(
                        cfg.dims,
                        local_num_experts=cfg.local_experts_by_rank[rank],
                    )
                    rank_timing = self._timing_for_dims(record, rank_dims)
                    rank_kernel = step_kernel(
                        rank_dims, record, num_sampled=rank_timing.num_sampled
                    )
                    per_rank_timing[rank] = rank_timing
                    per_rank_work[rank] = layer_work(rank_dims, rank_kernel)
            stages: dict[tuple[int, bool], list[StepCollective]] = {}
            for item in collectives:
                stages.setdefault((item.layer, item.before_compute), []).append(item)

            def _others(own: tuple[str, ...]) -> tuple[str, ...]:
                """The rest of the last stage, which only a mixed stack waits for."""

                return tuple(name for name in last_stage if name not in own)

            def _emit_collectives(
                items: Sequence[StepCollective], corr: OperationCorrelation
            ) -> None:
                nonlocal last_stage
                for item in items:
                    op_id = f"{execution_id}:layer-{item.layer}:{item.name}"
                    root = item.work.ranks[0]
                    own = _unique(tuple(name for rank in item.work.ranks for name in tails[rank]))
                    operations.append(
                        ExecutionOperation(
                            operation_id=op_id,
                            rank=root,
                            logical_queue=f"cuda:{root}:nccl:{item.name.split('-', 1)[0]}",
                            work=item.work,
                            correlation=corr,
                            placement_epoch=item.placement_epoch,
                            depends_on=_others(own),
                            participant_local_depends_on=own,
                        )
                    )
                    tails.update(dict.fromkeys(item.work.ranks, (op_id,)))
                    if in_step:
                        last_stage = (op_id,)

            for layer in range(cfg.dims.num_layers):
                correlation = OperationCorrelation(
                    request_ids=request_ids,
                    batch_id=execution_id,
                    layer=layer,
                )
                _emit_collectives(stages.get((layer, True), ()), correlation)
                computations = []
                for rank in participants:
                    if per_rank_timing is None or per_rank_work is None:
                        per_layer_duration_ps = timing.layer_calc_ns[layer] * 1000
                        rank_flops, rank_hbm_bytes = work_of_layers[layer]
                        rank_uncertainty = timing.uncertainty_fraction
                    else:
                        per_layer_duration_ps = (
                            per_rank_timing[rank].layer_calc_ns[layer] * 1000
                        )
                        rank_flops, rank_hbm_bytes = per_rank_work[rank][layer]
                        rank_uncertainty = per_rank_timing[
                            rank
                        ].uncertainty_fraction
                    operation_id = f"{execution_id}:layer-{layer}:rank-{rank}:compute"
                    operations.append(
                        ExecutionOperation(
                            operation_id=operation_id,
                            rank=rank,
                            logical_queue=f"cuda:{rank}:compute",
                            work=ComputeWork(
                                kernel=kernel.name,
                                config=kernel.config + (("layer", layer),),
                                flops=rank_flops,
                                hbm_bytes=rank_hbm_bytes,
                                nominal_duration_ps=per_layer_duration_ps,
                                uncertainty_fraction=rank_uncertainty,
                            ),
                            correlation=correlation,
                            depends_on=_others(tails.get(rank, ())),
                            participant_local_depends_on=tails.get(rank, ()),
                        )
                    )
                    tails[rank] = (operation_id,)
                    computations.append(operation_id)
                if in_step:
                    last_stage = tuple(computations)

                _emit_collectives(stages.get((layer, False), ()), correlation)

        completion_ids = _unique(tuple(name for rank in participants for name in tails[rank]))
        graph = ExecutionGraph(
            execution_id=execution_id,
            step_index=record.step_index,
            released_at_ps=record.virtual_time_ps,
            operations=tuple(operations),
            completion_operation_ids=completion_ids,
        )
        validate_execution_graph(graph)
        return graph


class ObservedStepLowerer(ExecutionLowerer):
    """Lower observed step streams, with the serial schedule as the exact off path.

    Supplying observations opts into traffic-side binding of semantic
    collectives while preserving the adapter's queues and dependency edges.
    Omitting observations delegates to :class:`SerialStepLowerer` so accepted
    serial graph and GOAL artifacts are unchanged.

    Both paths carry the traffic-owned ``CollectivePlan`` by default and honour
    ``SerialStepLowererConfig.attach_collective_plan`` as the explicit bypass.
    """

    def __init__(self, config: SerialStepLowererConfig) -> None:
        self.config = config
        self._serial = SerialStepLowerer(config)

    def lower(
        self,
        record: StepRecord,
        observations: ExecutionObservations | None = None,
    ) -> ExecutionGraph:
        cfg = self.config
        if cfg.routed_compute is not None or cfg.kv_service_rate_bps is not None:
            return self._serial.lower(record, observations)
        if observations is None:
            return self._serial.lower(record)
        if any(isinstance(item.work, KvCacheWork) for item in observations.operations):
            raise ValueError(
                "observed KV operations need kv_service_rate_bps; without it the kernels "
                "contain the KV reads"
            )
        if cfg.collective_form is not None:
            cfg.collective_form.reject(an_observed_schedule=observations)
        return lower_step_observations(
            record,
            cfg.dims,
            cfg.tp_ranks,
            observations,
            ep_ranks=cfg.exchange_ranks,
            routed_supply=cfg.routed_moe_supply,
            activation_precision=cfg.moe_activation_precision,
            attach_collective_plan=cfg.attach_collective_plan,
        )
