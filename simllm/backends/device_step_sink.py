"""Observation-aware step sink backed by the shared coarse device runtime."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from simllm.backends.step_lowerer import ObservedStepLowerer, SerialStepLowererConfig
from simllm.calibration.bindings import (
    DEVICE_DISPATCH_CONTEXT_SCHEMA,
    RESOLVED_COLLECTIVE_STAGE_SET_SCHEMA,
    RESOLVED_DEVICE_BINDING_CLOSURE_SCHEMA,
    RESOLVED_OPERATION_BINDING_SET_SCHEMA,
    DeviceDispatchContext,
    ResolvedCollectiveDeviceStageSet,
    ResolvedDeviceBindingClosure,
    ResolvedOperationServiceBindingSet,
    validate_resolved_binding_closure,
    validate_resolved_operation_bindings,
)
from simllm.calibration.graph_identity import unbound_execution_graph_record
from simllm.calibration.manifests import ManifestError
from simllm.calibration.store import ObjectStore, ObjectStoreError
from simllm.compute import HostInitiationModel
from simllm.compute.device_model import DEVICE_MODEL_SCHEMA
from simllm.compute.device_model_io import device_model_from_obj
from simllm.core import (
    EXECUTION_GRAPH_SOURCE_SCHEMA,
    CoarseDeviceRuntime,
    CollectiveWork,
    CompletionReducer,
    DeviceModelProvenanceEntry,
    ExecutionGraph,
    ExecutionObservations,
    ExecutionResult,
    PrecisionConfig,
    ProvenanceAcceptanceStatus,
    ProvenanceTargetBasis,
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
from simllm.traffic import MoeActivationPrecision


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
        on_published_batch: Callable[[PublishedProvenanceStepBatch], None]
        | None = None,
    ) -> None:
        if not isinstance(config, SerialStepLowererConfig):
            raise TypeError("config must be a SerialStepLowererConfig")
        if runtime is not None and not isinstance(runtime, CoarseDeviceRuntime):
            raise TypeError("runtime must be a CoarseDeviceRuntime")
        if type(emit_bottleneck_report) is not bool:
            raise TypeError("emit_bottleneck_report must be boolean")
        if provenance_binder is not None and not callable(provenance_binder):
            raise TypeError("provenance_binder must be callable or None")
        if on_published_batch is not None and not callable(on_published_batch):
            raise TypeError("on_published_batch must be callable or None")
        self.emit_bottleneck_report = emit_bottleneck_report
        self.bottleneck_kernel_cells = bottleneck_kernel_cells
        self.bottleneck_reports = []
        self.provenance_binder = provenance_binder
        self.on_published_batch = on_published_batch
        self.lowerer = ObservedStepLowerer(config)
        self.runtime = runtime or CoarseDeviceRuntime()
        self._clock: VirtualClock | None = None
        self._reducer: CompletionReducer | None = None
        self._outcomes: list[DeviceStepOutcome] = []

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
        self._reducer = CompletionReducer(clock, emit_bottleneck_report=self.emit_bottleneck_report)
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
        if self.provenance_binder is not None:
            provenance_input = self.provenance_binder(graph)
            provenance = bind_live_device_model_provenance(
                graph=graph,
                observations=observations,
                lowerer_config=self.lowerer.config,
                runtime=self.runtime,
                provenance_input=provenance_input,
            )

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
            )
        )
        if published_batch is not None and self.on_published_batch is not None:
            self.on_published_batch(published_batch)
        return step_result


__all__ = [
    "CompactDeviceStepProvenanceInput",
    "DeviceRuntimeStepSink",
    "DeviceStepOutcome",
    "PublishedProvenanceStepBatch",
    "bind_live_device_model_provenance",
]
