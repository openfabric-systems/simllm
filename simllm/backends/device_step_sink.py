"""Observation-aware step sink backed by the shared coarse device runtime."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from simllm.backends.kv_service import require_layer_kv_runtime
from simllm.backends.step_lowerer import (
    ObservedStepLowerer,
    SerialStepLowererConfig,
    adopt_expert_exchange,
)
from simllm.calibration.bindings import (
    DEVICE_DISPATCH_CONTEXT_SCHEMA,
    IMPLEMENTATION_SELECTOR_SCHEMA,
    RESOLVED_COLLECTIVE_STAGE_SET_SCHEMA,
    RESOLVED_DEVICE_BINDING_CLOSURE_SCHEMA,
    RESOLVED_OPERATION_BINDING_SET_SCHEMA,
    DeviceDispatchContext,
    ImplementationSelector,
    RankDeviceAssignment,
    ResolvedCollectiveDeviceStageSet,
    ResolvedDeviceBindingClosure,
    ResolvedOperationServiceBindingSet,
    SelectedDeviceModel,
    validate_resolved_binding_closure,
    validate_resolved_operation_bindings,
)
from simllm.calibration.canonical import canonical_sha256
from simllm.calibration.graph_identity import unbound_execution_graph_record
from simllm.calibration.manifests import ManifestError
from simllm.calibration.resolver import OperationServiceResolver
from simllm.calibration.store import ObjectStore, ObjectStoreError
from simllm.compute import (
    BatchKernelService,
    HostInitiationModel,
    IncrementalDeviceService,
)
from simllm.compute.device_model import (
    DEVICE_MODEL_SCHEMA,
    DeviceModel,
    DeviceModelAcceptanceStatus,
)
from simllm.compute.device_model_io import device_model_from_obj
from simllm.core import (
    EXECUTION_GRAPH_SOURCE_SCHEMA,
    BookkeepingLedger,
    CoarseDeviceRuntime,
    CollectiveWork,
    CompletionReducer,
    DeviceModelProvenanceEntry,
    ExecutionGraph,
    ExecutionObservations,
    ExecutionResult,
    KvCacheWork,
    KvPoolSpec,
    KvStatistics,
    PrecisionConfig,
    ProvenanceAcceptanceStatus,
    ProvenanceTargetBasis,
    RequestMetric,
    RunProvenanceRef,
    RunProvenanceV2,
    RuntimeReport,
    StepRecord,
    StepResult,
    VirtualClock,
    compute_level_for_provider,
    dependency_level_for_observations,
    operation_participant_ranks,
    resolve_precision_config,
    rnic_hardware_level_for_authority_mode,
    run_provenance_v2_sha256,
    run_provenance_v2_to_bytes,
    step_result_v3_to_bytes,
    step_result_v3_to_json,
    verify_canonical_run_provenance_v2_bytes,
    with_run_provenance_ref,
    write_run_provenance_v2,
)
from simllm.traffic import ExpertExchange, MoeActivationPrecision, StepCollectiveForm


@dataclass(frozen=True)
class CompactDeviceServiceConfig:
    """Content-addressed live BatchKernelService and provenance configuration."""

    store: ObjectStore
    rank_device_assignments: tuple[RankDeviceAssignment, ...]
    selected_device_models: tuple[SelectedDeviceModel, ...]
    clock_domains_hz_by_device: Mapping[str, Mapping[str, int]] | None = None
    allow_candidate_models: bool = False
    execution_mode: str = "batch"
    precision: PrecisionConfig | None = None
    provenance_output_dir: Path | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.store, ObjectStore):
            raise TypeError("store must be an ObjectStore")
        if type(self.allow_candidate_models) is not bool:
            raise TypeError("allow_candidate_models must be boolean")
        if self.execution_mode not in {"batch", "incremental"}:
            raise ValueError("execution_mode must be 'batch' or 'incremental'")
        if not isinstance(self.rank_device_assignments, tuple):
            raise TypeError("rank_device_assignments must be a tuple")
        if not isinstance(self.selected_device_models, tuple):
            raise TypeError("selected_device_models must be a tuple")
        if not self.rank_device_assignments:
            raise ValueError("rank_device_assignments must not be empty")
        # Validate sorting, uniqueness, and exact device coverage via a probe context.
        DeviceDispatchContext(
            instance_graph_sha256="0" * 64,
            rank_device_assignments=self.rank_device_assignments,
            selected_device_models=self.selected_device_models,
        )


@dataclass(frozen=True)
class CompactDeviceStepProvenanceInput:
    """Content-addressed compact-device closure digests for one lowered step."""

    store: ObjectStore
    dispatch_context_sha256: str
    operation_service_binding_set_sha256: str
    resolved_device_binding_closure_sha256: str
    collective_device_stage_set_sha256: str | None = None
    precision: PrecisionConfig | None = None
    provenance_output_dir: Path | None = None


@dataclass(frozen=True)
class PublishedProvenanceStepBatch:
    """Atomically verified v2 provenance and v3 step result for one live step."""

    provenance: RunProvenanceV2
    provenance_bytes: bytes
    provenance_sha256: str
    provenance_path: Path | None
    step_result: StepResult
    step_result_v3_json: dict[str, Any]
    step_result_v3_bytes: bytes


@dataclass(frozen=True)
class DeviceStepOutcome:
    """Read-only evidence for one call through :class:`DeviceRuntimeStepSink`."""

    record: StepRecord
    observations: ExecutionObservations | None
    graph: ExecutionGraph
    execution_result: ExecutionResult
    runtime_report: RuntimeReport
    step_result: StepResult
    provenance: RunProvenanceV2 | None = None
    published_batch: PublishedProvenanceStepBatch | None = None
    resolved_operation_bindings: ResolvedOperationServiceBindingSet | None = None
    operation_service_binding_set_sha256: str | None = None
    resolved_device_binding_closure_sha256: str | None = None


def bind_live_device_model_provenance(
    *,
    graph: ExecutionGraph,
    observations: ExecutionObservations | None,
    lowerer_config: SerialStepLowererConfig,
    runtime: CoarseDeviceRuntime,
    provenance_input: CompactDeviceStepProvenanceInput,
) -> RunProvenanceV2:
    """Validate compact-device closure in ObjectStore and build RunProvenanceV2."""

    if not isinstance(provenance_input, CompactDeviceStepProvenanceInput):
        raise TypeError(
            "provenance_input must be a CompactDeviceStepProvenanceInput"
        )
    store = provenance_input.store
    if not isinstance(store, ObjectStore):
        raise TypeError("provenance_input.store must be an ObjectStore")

    graph_record = unbound_execution_graph_record(graph)
    instance_graph_sha256 = graph_record.record_id
    try:
        stored_graph = store.read(
            instance_graph_sha256,
            expected_schema=EXECUTION_GRAPH_SOURCE_SCHEMA,
        )
    except (ObjectStoreError, ManifestError, ValueError) as exc:
        raise ValueError(
            f"compact-device provenance requires canonical graph in store: {exc}"
        ) from exc
    if stored_graph.canonical != graph_record.canonical:
        raise ValueError("stored execution graph bytes disagree with live graph")

    try:
        ctx_obj = store.read(
            provenance_input.dispatch_context_sha256,
            expected_schema=DEVICE_DISPATCH_CONTEXT_SCHEMA,
        )
        op_obj = store.read(
            provenance_input.operation_service_binding_set_sha256,
            expected_schema=RESOLVED_OPERATION_BINDING_SET_SCHEMA,
        )
        closure_obj = store.read(
            provenance_input.resolved_device_binding_closure_sha256,
            expected_schema=RESOLVED_DEVICE_BINDING_CLOSURE_SCHEMA,
        )
    except (ObjectStoreError, ManifestError, ValueError) as exc:
        raise ValueError(
            f"missing or corrupted resolved binding record in store: {exc}"
        ) from exc

    dispatch_context = DeviceDispatchContext.from_obj(ctx_obj.value)
    operation_set = ResolvedOperationServiceBindingSet.from_obj(op_obj.value)
    closure = ResolvedDeviceBindingClosure.from_obj(closure_obj.value)

    collective_set: ResolvedCollectiveDeviceStageSet | None = None
    if provenance_input.collective_device_stage_set_sha256 is not None:
        try:
            coll_obj = store.read(
                provenance_input.collective_device_stage_set_sha256,
                expected_schema=RESOLVED_COLLECTIVE_STAGE_SET_SCHEMA,
            )
        except (ObjectStoreError, ManifestError, ValueError) as exc:
            raise ValueError(
                f"missing or corrupted collective stage set in store: {exc}"
            ) from exc
        collective_set = ResolvedCollectiveDeviceStageSet.from_obj(coll_obj.value)

    if closure.instance_graph_sha256 != instance_graph_sha256:
        raise ValueError(
            "resolved binding closure graph digest disagrees with live graph"
        )

    participant_ranks: set[int] = set()
    noncollective_keys: list[tuple[str, str, int]] = []
    op_rank_by_id: dict[str, int] = {}
    has_collectives = False
    for operation in graph.operations:
        participant_ranks.update(operation_participant_ranks(operation))
        if isinstance(operation.work, CollectiveWork):
            has_collectives = True
        else:
            op_rank_by_id[operation.operation_id] = operation.rank
            noncollective_keys.append(
                (instance_graph_sha256, operation.operation_id, 0)
            )
    if has_collectives and collective_set is None:
        raise ValueError(
            "graph contains collective work without a resolved collective stage set"
        )

    dispatch_context.validate_graph_ranks(participant_ranks)
    validate_resolved_operation_bindings(
        operation_set,
        expected_keys=tuple(noncollective_keys),
        operation_rank_by_id=op_rank_by_id,
        dispatch_context=dispatch_context,
    )
    validate_resolved_binding_closure(
        closure=closure,
        operation_set=operation_set,
        operation_set_sha256=provenance_input.operation_service_binding_set_sha256,
        dispatch_context=dispatch_context,
        dispatch_context_sha256=provenance_input.dispatch_context_sha256,
        collective_set=collective_set,
        collective_set_sha256=provenance_input.collective_device_stage_set_sha256,
    )

    device_entries: list[DeviceModelProvenanceEntry] = []
    for selection in dispatch_context.selected_device_models:
        try:
            model_obj = store.read(
                selection.device_model_sha256,
                expected_schema=DEVICE_MODEL_SCHEMA,
            )
        except (ObjectStoreError, ManifestError, ValueError) as exc:
            raise ValueError(
                "selected DeviceModel is unreachable or corrupted in store: "
                f"{exc}"
            ) from exc
        device_model = device_model_from_obj(model_obj.value)
        if device_model.device_model_id != selection.device_model_id:
            raise ValueError(
                "selected device_model_id disagrees with stored DeviceModel"
            )
        if (
            selection.dispatch_signature_sha256
            not in device_model.dispatch_signature_sha256s
        ):
            raise ValueError(
                "selected dispatch_signature_sha256 is not supported by DeviceModel"
            )
        try:
            envelope_obj = store.read(device_model.operating_envelope_sha256)
        except (ObjectStoreError, ManifestError, ValueError) as exc:
            raise ValueError(
                "selected operating-envelope record is unreachable or corrupted "
                f"in store: {exc}"
            ) from exc
        if not envelope_obj.schema:
            raise ValueError("operating-envelope record has empty schema")

        device_entries.append(
            DeviceModelProvenanceEntry(
                device_instance_id=selection.device_instance_id,
                device_model_id=device_model.device_model_id,
                device_model_sha256=selection.device_model_sha256,
                acceptance_status=ProvenanceAcceptanceStatus(
                    device_model.acceptance_status.value
                ),
                target_basis=ProvenanceTargetBasis(
                    device_model.target_basis.value
                ),
                operating_envelope_sha256=device_model.operating_envelope_sha256,
            )
        )

    resolved_precision = resolve_precision_config(
        provenance_input.precision,
        compute=compute_level_for_provider(lowerer_config.provider),
        dependency=dependency_level_for_observations(observations),
        rnic_hardware=rnic_hardware_level_for_authority_mode(
            runtime.authority_mode.value
        ),
        selection_source="DeviceRuntimeStepSink",
    )
    return RunProvenanceV2(
        source_schema=EXECUTION_GRAPH_SOURCE_SCHEMA,
        source_sha256=instance_graph_sha256,
        precision=resolved_precision,
        instance_graph_sha256=instance_graph_sha256,
        resolved_device_binding_closure_sha256=(
            provenance_input.resolved_device_binding_closure_sha256
        ),
        device_models=tuple(device_entries),
    )


class DeviceRuntimeStepSink:
    """Run a framework step through observed lowering and completion reduction.

    This sink owns one persistent runtime and one request-metric history. The
    adapter supplies the same ``VirtualClock`` used to timestamp the
    ``StepRecord``. Observations select traffic binding; ``None`` delegates to
    the serial lowerer through :class:`ObservedStepLowerer`.

    With ``config.kv_service_rate_bps`` the observations are the KV operations of
    every layer instead, and the runtime accounts for them in its one KV pool.
    ``kv_statistics`` then follows that pool from step to step. It reads what the
    runtime did and changes nothing.
    """

    def __init__(
        self,
        config: SerialStepLowererConfig,
        *,
        runtime: CoarseDeviceRuntime | None = None,
        emit_bottleneck_report: bool = False,
        bottleneck_kernel_cells=None,
        provenance_binder: Callable[
            [ExecutionGraph], CompactDeviceStepProvenanceInput
        ]
        | None = None,
        device_service_config: CompactDeviceServiceConfig | None = None,
        on_published_batch: Callable[[PublishedProvenanceStepBatch], None]
        | None = None,
        bookkeeping: BookkeepingLedger | None = None,
        kv_statistics: KvStatistics | None = None,
    ) -> None:
        if not isinstance(config, SerialStepLowererConfig):
            raise TypeError("config must be a SerialStepLowererConfig")
        if runtime is not None and not isinstance(runtime, CoarseDeviceRuntime):
            raise TypeError("runtime must be a CoarseDeviceRuntime")
        if bookkeeping is not None and not isinstance(bookkeeping, BookkeepingLedger):
            raise TypeError("bookkeeping must be a BookkeepingLedger or None")
        if type(emit_bottleneck_report) is not bool:
            raise TypeError("emit_bottleneck_report must be boolean")
        if provenance_binder is not None and not callable(provenance_binder):
            raise TypeError("provenance_binder must be callable or None")
        if device_service_config is not None and not isinstance(
            device_service_config,
            CompactDeviceServiceConfig,
        ):
            raise TypeError(
                "device_service_config must be CompactDeviceServiceConfig or None"
            )
        if provenance_binder is not None and device_service_config is not None:
            raise ValueError(
                "cannot supply both provenance_binder and device_service_config"
            )
        if on_published_batch is not None and not callable(on_published_batch):
            raise TypeError("on_published_batch must be callable or None")
        self.emit_bottleneck_report = emit_bottleneck_report
        self.bottleneck_kernel_cells = bottleneck_kernel_cells
        self.bottleneck_reports = []
        self.provenance_binder = provenance_binder
        self.device_service_config = device_service_config
        self.on_published_batch = on_published_batch
        self._bookkeeping = bookkeeping
        self.lowerer = ObservedStepLowerer(config)
        self.runtime = runtime or CoarseDeviceRuntime()
        self._kv_pool: KvPoolSpec | None = None
        if config.kv_service_rate_bps is not None:
            if device_service_config is not None or provenance_binder is not None:
                raise ValueError(
                    "kv_service_rate_bps takes the KV reads out of the provider's time for a "
                    "layer; device services and their provenance describe whole kernels"
                )
            self._kv_pool = require_layer_kv_runtime(config, self.runtime)
        if kv_statistics is not None:
            if not isinstance(kv_statistics, KvStatistics):
                raise TypeError("kv_statistics must be a KvStatistics or None")
            if self._kv_pool is None:
                raise ValueError(
                    "kv_statistics follows the KV pool of the step sink, and only a sink with "
                    "kv_service_rate_bps has one"
                )
            if kv_statistics.spec != self._kv_pool:
                raise ValueError(
                    f"kv_statistics follows {kv_statistics.spec}, but the step sink serves "
                    f"{self._kv_pool}"
                )
        self._kv_statistics = kv_statistics
        self._loaded_device_models: dict[str, DeviceModel] = {}
        self._loaded_selectors: dict[str, ImplementationSelector] = {}
        if device_service_config is not None:
            self._configure_batch_device_services(device_service_config)
        self._clock: VirtualClock | None = None
        self._reducer: CompletionReducer | None = None
        self._outcomes: list[DeviceStepOutcome] = []

    def _configure_batch_device_services(
        self,
        cfg: CompactDeviceServiceConfig,
    ) -> None:
        store = cfg.store
        explicit_clocks = cfg.clock_domains_hz_by_device or {}
        batch_services_by_device: dict[str, BatchKernelService] = {}
        inc_services_by_device: dict[str, IncrementalDeviceService] = {}

        for selection in cfg.selected_device_models:
            try:
                model_obj = store.read(
                    selection.device_model_sha256,
                    expected_schema=DEVICE_MODEL_SCHEMA,
                )
            except (ObjectStoreError, ManifestError, ValueError) as exc:
                raise ValueError(
                    "selected DeviceModel is unreachable or corrupted in store: "
                    f"{exc}"
                ) from exc
            model = device_model_from_obj(model_obj.value)
            if model.device_model_id != selection.device_model_id:
                raise ValueError(
                    "selected device_model_id disagrees with stored DeviceModel"
                )
            if (
                selection.dispatch_signature_sha256
                not in model.dispatch_signature_sha256s
            ):
                raise ValueError(
                    "selected dispatch_signature_sha256 is not supported by DeviceModel"
                )
            if (
                model.acceptance_status is DeviceModelAcceptanceStatus.CANDIDATE
                and not cfg.allow_candidate_models
            ):
                raise ValueError(
                    f"DeviceModel {model.device_model_id!r} has status 'candidate'; "
                    "pass allow_candidate_models=True to opt in explicitly"
                )
            try:
                envelope_obj = store.read(model.operating_envelope_sha256)
            except (ObjectStoreError, ManifestError, ValueError) as exc:
                raise ValueError(
                    "selected operating-envelope record is unreachable or corrupted "
                    f"in store: {exc}"
                ) from exc
            if not envelope_obj.schema:
                raise ValueError("operating-envelope record has empty schema")

            try:
                sel_obj = store.read(
                    model.implementation_selector_sha256,
                    expected_schema=IMPLEMENTATION_SELECTOR_SCHEMA,
                )
            except (ObjectStoreError, ManifestError, ValueError) as exc:
                raise ValueError(
                    "selected ImplementationSelector is unreachable or corrupted "
                    f"in store: {exc}"
                ) from exc
            selector = ImplementationSelector.from_obj(sel_obj.value)
            if selector.device_kind_id != model.device_kind_id:
                raise ValueError(
                    "ImplementationSelector.device_kind_id disagrees with DeviceModel"
                )

            clocks: dict[str, int] = {}
            env_val = envelope_obj.value
            if isinstance(env_val, Mapping):
                if type(env_val.get("sm_clock_hz")) is int:
                    clocks["sm-clock"] = int(env_val["sm_clock_hz"])
                elif type(env_val.get("sm_clock_mhz")) is int:
                    clocks["sm-clock"] = int(env_val["sm_clock_mhz"]) * 1_000_000
                if type(env_val.get("hbm_clock_hz")) is int:
                    clocks["hbm-clock"] = int(env_val["hbm_clock_hz"])
                elif type(env_val.get("hbm_clock_mhz")) is int:
                    clocks["hbm-clock"] = int(env_val["hbm_clock_mhz"]) * 1_000_000
            if selection.device_instance_id in explicit_clocks:
                clocks.update(explicit_clocks[selection.device_instance_id])

            reg_sha = canonical_sha256(model.resource_registry.to_obj())
            if cfg.execution_mode == "incremental":
                inc_services_by_device[selection.device_instance_id] = (
                    IncrementalDeviceService(
                        model,
                        device_model_sha256=selection.device_model_sha256,
                        registry_sha256=reg_sha,
                        clock_domains_hz=clocks,
                    )
                )
            else:
                batch_services_by_device[selection.device_instance_id] = (
                    BatchKernelService(
                        model,
                        device_model_sha256=selection.device_model_sha256,
                        registry_sha256=reg_sha,
                        clock_domains_hz=clocks,
                    )
                )
            self._loaded_device_models[selection.device_instance_id] = model
            self._loaded_selectors[model.implementation_selector_sha256] = selector

        rank_instances = {
            assignment.rank: assignment.device_instance_id
            for assignment in cfg.rank_device_assignments
        }
        if cfg.execution_mode == "incremental":
            rank_inc_services = {
                assignment.rank: inc_services_by_device[assignment.device_instance_id]
                for assignment in cfg.rank_device_assignments
            }
            self.runtime.bind_incremental_device_services(
                rank_inc_services,
                device_instance_ids=rank_instances,
            )
        else:
            rank_batch_services = {
                assignment.rank: batch_services_by_device[
                    assignment.device_instance_id
                ]
                for assignment in cfg.rank_device_assignments
            }
            self.runtime.bind_batch_kernel_services(
                rank_batch_services,
                device_instance_ids=rank_instances,
            )

    @property
    def latest_request_metrics(self) -> tuple[RequestMetric, ...]:
        """Latest completed request metrics reduced across executed steps."""

        return () if self._reducer is None else self._reducer.latest_request_metrics

    @property
    def clock(self) -> VirtualClock | None:
        """The adapter clock after binding, otherwise ``None``."""

        return self._clock

    @property
    def outcomes(self) -> tuple[DeviceStepOutcome, ...]:
        """Completed calls in submission order."""

        return tuple(self._outcomes)

    @property
    def host_model(self) -> HostInitiationModel:
        """The host model shared by observed and serial lowering."""

        return self.lowerer.config.host_model

    @property
    def kv_pool(self) -> KvPoolSpec | None:
        """The pool whose layers this sink serves; ``None`` if the kernels contain the reads."""

        return self._kv_pool

    @property
    def kv_statistics(self) -> KvStatistics | None:
        """The statistics that follow :attr:`kv_pool`, if this sink got any."""

        return self._kv_statistics

    def kv_blocks(self) -> tuple[int, int]:
        """Return how many blocks of :attr:`kv_pool` are live and how many are reclaimable."""

        ledger = self.runtime.kv_ledger
        if self._kv_pool is None or ledger is None:
            raise RuntimeError("this sink serves no KV pool")
        pool = ledger.report().pool(self._kv_pool.pool_id)
        return pool.live_blocks, pool.reclaimable_blocks

    def bind_clock(self, clock: VirtualClock) -> None:
        """Bind the adapter's sole clock before the first step."""

        if not isinstance(clock, VirtualClock):
            raise TypeError("clock must be a VirtualClock")
        if self._clock is clock:
            return
        if self._clock is not None:
            raise RuntimeError("DeviceRuntimeStepSink is already bound to another clock")
        if self._outcomes:
            raise RuntimeError("cannot bind a clock after step execution")
        self._clock = clock
        self._reducer = CompletionReducer(
            clock,
            bookkeeping=self._bookkeeping,
            emit_bottleneck_report=self.emit_bottleneck_report,
        )
        self.bottleneck_reports = self._reducer.bottleneck_reports

    def bind_expert_group(self, ep_ranks: Sequence[int]) -> None:
        """Adopt the adapter-derived expert-parallel group before any step.

        The adapter binds this only when the active parallel configuration uses
        expert parallelism, so a configuration that declared its own group and
        an adapter that derives the same one agree silently, while a
        disagreement is a hard error rather than a quiet override.
        """

        ranks = tuple(ep_ranks)
        if not ranks:
            raise ValueError("ep_ranks must not be empty")
        form = self.lowerer.config.collective_form
        if form is not None and form.expert_exchange is not ExpertExchange.ALL_TO_ALL:
            raise RuntimeError(
                f"DeviceRuntimeStepSink declares {form}, and an expert group without a "
                "form stands for a reducing all-to-all"
            )
        current = self.lowerer.config.ep_ranks
        if current is not None and tuple(current) != ranks:
            raise RuntimeError(
                "DeviceRuntimeStepSink already declares expert-parallel group "
                f"{tuple(current)}, which disagrees with the adapter-derived "
                f"{ranks}"
            )
        if current is not None:
            return
        if self._outcomes:
            raise RuntimeError("cannot bind an expert group after step execution")
        self.lowerer = ObservedStepLowerer(
            replace(self.lowerer.config, ep_ranks=ranks)
        )

    def bind_expert_exchange(
        self, ep_ranks: Sequence[int], form: StepCollectiveForm
    ) -> None:
        """Adopt the adapter's expert group and collective form before any step."""

        config = adopt_expert_exchange(self.lowerer.config, ep_ranks, form, sink=self)
        if config is not self.lowerer.config:
            self.lowerer = ObservedStepLowerer(config)

    def bind_moe_activation_precision(
        self,
        precision: MoeActivationPrecision,
    ) -> None:
        """Adopt adapter-derived directional MoE widths before any step."""

        if not isinstance(precision, MoeActivationPrecision):
            raise TypeError("precision must be a MoeActivationPrecision")
        current = self.lowerer.config.moe_activation_precision
        if current is not None and current != precision:
            raise RuntimeError(
                "DeviceRuntimeStepSink already declares MoE activation precision "
                f"{current}, which disagrees with the adapter-derived {precision}"
            )
        if current is not None:
            return
        if self._outcomes:
            raise RuntimeError(
                "cannot bind MoE activation precision after step execution"
            )
        self.lowerer = ObservedStepLowerer(
            replace(self.lowerer.config, moe_activation_precision=precision)
        )

    def __call__(
        self,
        record: StepRecord,
        observations: ExecutionObservations | None,
    ) -> StepResult:
        """Lower, execute, and reduce one authoritative step."""

        if not isinstance(record, StepRecord):
            raise TypeError("record must be a StepRecord")
        if observations is not None and not isinstance(
            observations, ExecutionObservations
        ):
            raise TypeError("observations must be ExecutionObservations or None")
        if self._clock is None or self._reducer is None:
            raise RuntimeError("bind_clock() must be called before step execution")
        if self._clock.now_ps != record.virtual_time_ps:
            raise ValueError("bound clock does not equal StepRecord virtual time")

        graph = self.lowerer.lower(record, observations)
        provenance_input: CompactDeviceStepProvenanceInput | None = None
        provenance: RunProvenanceV2 | None = None
        resolved_op_set: ResolvedOperationServiceBindingSet | None = None
        op_set_sha256: str | None = None
        closure_sha256: str | None = None

        if self.device_service_config is not None and graph.operations:
            svc_cfg = self.device_service_config
            store = svc_cfg.store
            graph_rec = unbound_execution_graph_record(graph)
            store.write(graph_rec)
            participant_ranks: set[int] = set()
            for operation in graph.operations:
                participant_ranks.update(operation_participant_ranks(operation))
            active_assignments = tuple(
                assignment
                for assignment in svc_cfg.rank_device_assignments
                if assignment.rank in participant_ranks
            )
            used_devices = {item.device_instance_id for item in active_assignments}
            active_models = tuple(
                selection
                for selection in svc_cfg.selected_device_models
                if selection.device_instance_id in used_devices
            )
            dispatch_ctx = DeviceDispatchContext(
                instance_graph_sha256=graph_rec.record_id,
                rank_device_assignments=active_assignments,
                selected_device_models=active_models,
            )
            ctx_obj = store.write(dispatch_ctx.to_obj())
            resolved_op_set = OperationServiceResolver.resolve(
                graph,
                self._loaded_device_models,
                dispatch_ctx,
                selectors_by_sha256=self._loaded_selectors,
                store=store,
                dispatch_context_sha256=ctx_obj.record_id,
            )
            op_obj = store.write(resolved_op_set.to_obj())
            op_set_sha256 = op_obj.record_id
            closure = ResolvedDeviceBindingClosure(
                instance_graph_sha256=graph_rec.record_id,
                operation_service_binding_set_sha256=op_set_sha256,
                collective_device_stage_set_sha256=None,
            )
            closure_obj = store.write(closure.to_obj())
            closure_sha256 = closure_obj.record_id

            has_collectives = any(
                isinstance(op.work, CollectiveWork) for op in graph.operations
            )
            if not has_collectives:
                provenance_input = CompactDeviceStepProvenanceInput(
                    store=store,
                    dispatch_context_sha256=ctx_obj.record_id,
                    operation_service_binding_set_sha256=op_set_sha256,
                    resolved_device_binding_closure_sha256=closure_sha256,
                    collective_device_stage_set_sha256=None,
                    precision=svc_cfg.precision,
                    provenance_output_dir=svc_cfg.provenance_output_dir,
                )
                provenance = bind_live_device_model_provenance(
                    graph=graph,
                    observations=observations,
                    lowerer_config=self.lowerer.config,
                    runtime=self.runtime,
                    provenance_input=provenance_input,
                )
        elif self.provenance_binder is not None:
            provenance_input = self.provenance_binder(graph)
            provenance = bind_live_device_model_provenance(
                graph=graph,
                observations=observations,
                lowerer_config=self.lowerer.config,
                runtime=self.runtime,
                provenance_input=provenance_input,
            )

        if resolved_op_set is not None:
            execution_result = self.runtime.execute(
                graph,
                resolved_operation_bindings=resolved_op_set,
            )
        else:
            execution_result = self.runtime.execute(graph)
        runtime_report = self.runtime.last_report
        if runtime_report is None:
            raise RuntimeError("device runtime returned no RuntimeReport")
        bottleneck_segments = None
        if self.emit_bottleneck_report:
            from simllm.core.bottleneck import classify_runtime
            bottleneck_segments = classify_runtime(
                graph, runtime_report, self.runtime.selected_critical_visits,
                self.lowerer.config.gpu, kernel_cells=self.bottleneck_kernel_cells,
            )
        step_result = self._reducer.reduce(
            record,
            graph,
            execution_result,
            runtime_report,
            bottleneck_segments=bottleneck_segments,
        )
        if self._kv_statistics is not None:
            self._follow_kv(record, graph, execution_result, step_result)
        published_batch: PublishedProvenanceStepBatch | None = None
        if provenance is not None and provenance_input is not None:
            prov_bytes = run_provenance_v2_to_bytes(provenance)
            prov_sha = run_provenance_v2_sha256(provenance)
            prov_path: Path | None = None
            if provenance_input.provenance_output_dir is not None:
                prov_path = (
                    Path(provenance_input.provenance_output_dir)
                    / f"{prov_sha}.provenance.json"
                )
                if not prov_path.exists():
                    write_run_provenance_v2(provenance, prov_path)
                verify_canonical_run_provenance_v2_bytes(
                    prov_path.read_bytes(),
                    prov_sha,
                )
            else:
                verify_canonical_run_provenance_v2_bytes(prov_bytes, prov_sha)
            step_result = with_run_provenance_ref(
                step_result,
                RunProvenanceRef(sha256=prov_sha),
            )
            v3_json = step_result_v3_to_json(
                step_result,
                provenance_bytes=prov_bytes,
            )
            v3_bytes = step_result_v3_to_bytes(
                step_result,
                provenance_bytes=prov_bytes,
            )
            published_batch = PublishedProvenanceStepBatch(
                provenance=provenance,
                provenance_bytes=prov_bytes,
                provenance_sha256=prov_sha,
                provenance_path=prov_path,
                step_result=step_result,
                step_result_v3_json=v3_json,
                step_result_v3_bytes=v3_bytes,
            )

        self._outcomes.append(
            DeviceStepOutcome(
                record=record,
                observations=observations,
                graph=graph,
                execution_result=execution_result,
                runtime_report=runtime_report,
                step_result=step_result,
                provenance=provenance,
                published_batch=published_batch,
                resolved_operation_bindings=resolved_op_set,
                operation_service_binding_set_sha256=op_set_sha256,
                resolved_device_binding_closure_sha256=closure_sha256,
            )
        )
        if published_batch is not None and self.on_published_batch is not None:
            self.on_published_batch(published_batch)
        return step_result

    def _follow_kv(
        self,
        record: StepRecord,
        graph: ExecutionGraph,
        execution_result: ExecutionResult,
        step_result: StepResult,
    ) -> None:
        """Give the statistics what one step did to the KV pool and to its requests."""

        assert self._kv_statistics is not None and self._kv_pool is not None
        assert self.runtime.last_kv_report is not None
        self._kv_statistics.step(
            (item.work for item in graph.operations if isinstance(item.work, KvCacheWork)),
            self.runtime.last_kv_report.pool(self._kv_pool.pool_id),
            start_ps=graph.released_at_ps,
            end_ps=execution_result.completed_at_ps,
            metrics=step_result.request_metrics,
            finished=record.finished_request_ids,
        )


__all__ = [
    "CompactDeviceServiceConfig",
    "CompactDeviceStepProvenanceInput",
    "DeviceRuntimeStepSink",
    "DeviceStepOutcome",
    "PublishedProvenanceStepBatch",
    "bind_live_device_model_provenance",
]
