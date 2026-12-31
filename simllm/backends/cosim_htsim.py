"""Persistent HTSIM FlowSession backend and subprocess worker for BRIDGE-2.

Retains one native ``htsim_rnic --flow-session`` child across all incoming
``ExecutionGraph`` frames and steps, lowers dependencies through
``project_execution_graph_goal`` and ``GoalSessionExecutor``, builds checked
``CompletionEvent``, ``RuntimeReport``, and ``RequestBookkeeper`` projections,
reduces ``StepResult`` (strict ``simllm-step-result-v2`` or compact-device
``simllm-run-provenance-v2`` + ``simllm-step-result-v3``), and keeps physical
quiescence separate from logical framework completion.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from simllm.backends.device_step_sink import (
    CompactDeviceServiceConfig,
    CompactDeviceStepProvenanceInput,
    bind_live_device_model_provenance,
)
from simllm.backends.flow_session import FlowSession, FlowSessionConfig
from simllm.backends.goal_session import (
    GoalArtifactResult,
    GoalSessionExecutor,
    GoalTraceSnapshot,
)
from simllm.backends.htsim_rnic import find_htsim_rnic
from simllm.backends.step_attribution import HtsimRequestMetricReducer
from simllm.backends.step_lowerer import ObservedStepLowerer, SerialStepLowererConfig
from simllm.backends.step_sink import (
    GPU_COMPUTE_MEDIUM,
    NVLINK_MEDIUM,
    StepLocalityOutcome,
)
from simllm.calibration.bindings import (
    IMPLEMENTATION_SELECTOR_SCHEMA,
    CollectiveDeviceRankFrontier,
    DeviceDispatchContext,
    ImplementationSelector,
    ResolvedCollectiveDeviceStage,
    ResolvedCollectiveDeviceStageSet,
    ResolvedDeviceBindingClosure,
)
from simllm.calibration.canonical import canonical_sha256
from simllm.calibration.graph_identity import unbound_execution_graph_record
from simllm.calibration.resolver import OperationServiceResolver
from simllm.compute import BatchKernelService, IncrementalDeviceService
from simllm.compute.device_model_io import DEVICE_MODEL_SCHEMA, device_model_from_obj
from simllm.core.authority import class_service_bytes, work_completed_bytes
from simllm.core.bookkeeping import (
    BookkeepingScope,
    CreatedObjectKind,
    CreatedObjectRecord,
    CreatedObjectRef,
    ObjectOwner,
    ProcessingStage,
    RequestBookkeeper,
    StagePhase,
    StageRecord,
)
from simllm.core.clock import VirtualClock
from simllm.core.cosim_session import (
    COSIM_SESSION_SCHEMA,
    CosimBackendExecution,
    CosimQuiesceResult,
    CosimSessionClient,
    CosimSessionError,
    CosimSessionServer,
    CosimStepOutcome,
)
from simllm.core.execution import (
    CollectiveWork,
    CompletionEvent,
    DependencyScope,
    EventPhase,
    ExecutionGraph,
    ExecutionResult,
    ResourceKind,
    ResourceRef,
)
from simllm.core.execution_io import (
    effective_dependency_edges,
    operation_participant_ranks,
)
from simllm.core.precision import RunProvenanceV2, run_provenance_v2_sha256
from simllm.core.runtime import (
    DEFAULT_GPUS_PER_NODE,
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CriticalPathBreakdown,
    QueueVisit,
    RnicAuthorityMode,
    RuntimeOperationRecord,
    RuntimeReport,
    WqeLifecycleProjection,
    _escape_id,
    _operation_object_ref,
)
from simllm.core.step import (
    LatencyAttribution,
    RunProvenanceRef,
    StepRecord,
    StepResult,
    with_run_provenance_ref,
)
from simllm.traffic import (
    DEFAULT_NVLINK_BANDWIDTH_BYTES_PER_SECOND,
    project_execution_graph_goal,
)

NATIVE_COSIM_AUTHORITY = "SimllmNativeRnicSession"


@dataclass(frozen=True)
class HtsimCosimSessionConfig:
    """Configuration for one multi-step persistent HTSIM co-simulator session."""

    session_id: str
    flow_session: FlowSessionConfig
    num_goal_ranks: int | None = None
    base_tag: int = 1000
    request_arrivals_ps: Mapping[str, int] | None = None
    htsim_binary: str | Path | None = None
    lowerer_config: SerialStepLowererConfig | None = None
    compact_device_config: CompactDeviceServiceConfig | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ValueError("session_id must be a nonblank string")
        if not isinstance(self.flow_session, FlowSessionConfig):
            raise TypeError("flow_session must be a FlowSessionConfig")
        if self.num_goal_ranks is not None and self.num_goal_ranks != self.flow_session.node_count:
            raise ValueError("num_goal_ranks must equal flow_session.node_count")
        if self.compact_device_config is not None and self.lowerer_config is None:
            raise ValueError("compact_device_config requires lowerer_config for provenance binding")

    @property
    def resolved_num_goal_ranks(self) -> int:
        return self.num_goal_ranks or self.flow_session.node_count

    @property
    def result_mode(self) -> str:
        return (
            "compact-device-v3"
            if self.compact_device_config is not None
            else "compatibility-v2"
        )


def _gpu_stream_resource(rank: int) -> ResourceRef:
    node = rank // DEFAULT_GPUS_PER_NODE
    local = rank % DEFAULT_GPUS_PER_NODE
    return ResourceRef(ResourceKind.CUDA_STREAM, f"node-{node}:gpu-{local}:stream")


def _nccl_channel_resource(operation_id: str) -> ResourceRef:
    return ResourceRef(ResourceKind.NCCL_CHANNEL, f"nccl:{operation_id}")


class HtsimCosimBackend:
    """Retained multi-step HTSIM ``FlowSession`` backend authority."""

    def __init__(self, config: HtsimCosimSessionConfig) -> None:
        if not isinstance(config, HtsimCosimSessionConfig):
            raise TypeError("config must be an HtsimCosimSessionConfig")
        self.config = config
        binary = (
            Path(config.htsim_binary)
            if config.htsim_binary is not None
            else find_htsim_rnic()
        )
        if binary is None or not Path(binary).is_file():
            raise FileNotFoundError(
                "set SIMLLM_HTSIM_RNIC or htsim_binary to a flow-session-enabled htsim_rnic"
            )
        self._binary = Path(binary)
        self._flow_session = FlowSession(
            config.flow_session,
            (str(self._binary), "--flow-session"),
            session_id=config.session_id,
            time_origin_ps=0,
        )
        self._flow_opened = False
        self._closed = False
        self._arrivals: dict[str, int] = dict(config.request_arrivals_ps or {})
        self._reducer = HtsimRequestMetricReducer(self._arrivals)
        self._committed_step_sequences: set[int] = set()
        self._prior_step_flow_sequences: tuple[int, ...] = ()
        self._last_authority_counters: dict[str, int] = {}
        self._provenance_runtime: CoarseDeviceRuntime | None = None
        self._loaded_selectors: dict[str, ImplementationSelector] = {}
        self._loaded_models: dict[str, Any] = {}
        if config.compact_device_config is not None:
            self._init_compact_device_provenance_runtime(config.compact_device_config)

    @property
    def session_id(self) -> str:
        return self.config.session_id

    @property
    def backend_authority(self) -> str:
        return NATIVE_COSIM_AUTHORITY

    @property
    def effective_hardware_sha256(self) -> str:
        return self.config.flow_session.effective_hardware_sha256

    @property
    def result_mode(self) -> str:
        return self.config.result_mode

    @property
    def flow_session(self) -> FlowSession:
        return self._flow_session

    def _ensure_open(self) -> None:
        if self._closed:
            raise CosimSessionError("HTSIM cosim backend is closed")
        if not self._flow_opened:
            self._flow_session.open()
            self._flow_opened = True

    def _init_compact_device_provenance_runtime(
        self,
        cfg: CompactDeviceServiceConfig,
    ) -> None:
        store = cfg.store
        explicit_clocks = cfg.clock_domains_hz_by_device or {}
        rt = CoarseDeviceRuntime(
            CoarseDeviceProfile(),
            authority_mode=RnicAuthorityMode.BYPASS,
        )
        batch_by_dev: dict[str, BatchKernelService] = {}
        inc_by_dev: dict[str, IncrementalDeviceService] = {}
        for sel in cfg.selected_device_models:
            model_obj = store.read(sel.device_model_sha256, expected_schema=DEVICE_MODEL_SCHEMA)
            model = device_model_from_obj(model_obj.value)
            env_obj = store.read(model.operating_envelope_sha256)
            sel_obj = store.read(
                model.implementation_selector_sha256,
                expected_schema=IMPLEMENTATION_SELECTOR_SCHEMA,
            )
            selector = ImplementationSelector.from_obj(sel_obj.value)
            clocks: dict[str, int] = {}
            if isinstance(env_obj.value, Mapping):
                raw_domains = env_obj.value.get("clock_domains_hz")
                if isinstance(raw_domains, Mapping):
                    for d_key, d_val in raw_domains.items():
                        if isinstance(d_key, str) and type(d_val) is int and d_val > 0:
                            clocks[d_key] = d_val
                for key, val in env_obj.value.items():
                    if key.endswith("_clock_hz") and type(val) is int and val > 0:
                        clocks.setdefault(key[: -len("_hz")].replace("_", "-"), val)
                        clocks.setdefault(key[: -len("_clock_hz")].replace("_", "-"), val)
            if sel.device_instance_id in explicit_clocks:
                clocks.update(explicit_clocks[sel.device_instance_id])
            reg_sha = canonical_sha256(model.resource_registry.to_obj())
            if cfg.execution_mode == "incremental":
                inc_by_dev[sel.device_instance_id] = IncrementalDeviceService(
                    model,
                    device_model_sha256=sel.device_model_sha256,
                    registry_sha256=reg_sha,
                    clock_domains_hz=clocks,
                )
            else:
                batch_by_dev[sel.device_instance_id] = BatchKernelService(
                    model,
                    device_model_sha256=sel.device_model_sha256,
                    registry_sha256=reg_sha,
                    clock_domains_hz=clocks,
                )
            self._loaded_models[sel.device_instance_id] = model
            self._loaded_selectors[model.implementation_selector_sha256] = selector

        rank_instances = {a.rank: a.device_instance_id for a in cfg.rank_device_assignments}
        if cfg.execution_mode == "incremental":
            rt.bind_incremental_device_services(
                {a.rank: inc_by_dev[a.device_instance_id] for a in cfg.rank_device_assignments},
                device_instance_ids=rank_instances,
            )
        else:
            rt.bind_batch_kernel_services(
                {a.rank: batch_by_dev[a.device_instance_id] for a in cfg.rank_device_assignments},
                device_instance_ids=rank_instances,
            )
        self._provenance_runtime = rt

    def _build_compact_provenance(self, graph: ExecutionGraph) -> RunProvenanceV2:
        cfg = self.config.compact_device_config
        lower_cfg = self.config.lowerer_config
        assert cfg is not None and lower_cfg is not None and self._provenance_runtime is not None
        store = cfg.store
        graph_rec = unbound_execution_graph_record(graph)
        store.write(graph_rec)

        participants: set[int] = set()
        for op in graph.operations:
            participants.update(operation_participant_ranks(op))
        active_assign = tuple(
            a for a in cfg.rank_device_assignments if a.rank in participants
        )
        used_devs = {a.device_instance_id for a in active_assign}
        active_models = tuple(
            s for s in cfg.selected_device_models if s.device_instance_id in used_devs
        )
        ctx = DeviceDispatchContext(
            instance_graph_sha256=graph_rec.record_id,
            rank_device_assignments=active_assign,
            selected_device_models=active_models,
        )
        ctx_sha = store.write(ctx.to_obj()).record_id
        models_by_dev = {d: self._loaded_models[d] for d in used_devs}
        op_set = OperationServiceResolver.resolve(
            graph,
            models_by_dev,
            ctx,
            selectors_by_sha256=self._loaded_selectors,
            store=store,
            dispatch_context_sha256=ctx_sha,
        )
        op_sha = store.write(op_set.to_obj()).record_id
        rank_to_dev = {a.rank: a.device_instance_id for a in active_assign}
        dev_to_sel = {s.device_instance_id: s for s in active_models}
        coll_stages: list[ResolvedCollectiveDeviceStage] = []
        coll_frontiers: list[CollectiveDeviceRankFrontier] = []
        for op in graph.operations:
            if not isinstance(op.work, CollectiveWork):
                continue
            plan_sha = canonical_sha256(
                {
                    "instance_graph_sha256": graph_rec.record_id,
                    "collective_operation_id": op.operation_id,
                }
            )
            for rank in sorted(operation_participant_ranks(op)):
                dev_id = rank_to_dev[rank]
                sel_model = dev_to_sel[dev_id]
                dev_model = models_by_dev[dev_id]
                first_entry = dev_model.service_entries[0]
                impl_ref = self._loaded_selectors[
                    dev_model.implementation_selector_sha256
                ].rules[0].implementation_ref
                coll_stages.append(
                    ResolvedCollectiveDeviceStage(
                        instance_graph_sha256=graph_rec.record_id,
                        collective_operation_id=op.operation_id,
                        collective_plan_integrity_sha256=plan_sha,
                        rank=rank,
                        launch_ordinal=0,
                        device_instance_id=dev_id,
                        device_model_sha256=sel_model.device_model_sha256,
                        implementation_ref=impl_ref,
                        shape_vector=first_entry.entry.shape_vector,
                        service_entry_id=first_entry.service_entry_id,
                    )
                )
                coll_frontiers.append(
                    CollectiveDeviceRankFrontier(
                        collective_operation_id=op.operation_id,
                        collective_plan_integrity_sha256=plan_sha,
                        rank=rank,
                        ordered_stage_ordinals=(0,),
                        entry_action_ids=(f"{op.operation_id}:rank-{rank}:entry",),
                        terminal_action_ids=(f"{op.operation_id}:rank-{rank}:terminal",),
                    )
                )

        coll_set_sha: str | None = None
        if coll_stages:
            coll_set = ResolvedCollectiveDeviceStageSet(
                instance_graph_sha256=graph_rec.record_id,
                dispatch_context_sha256=ctx_sha,
                stages=tuple(coll_stages),
                rank_frontiers=tuple(coll_frontiers),
            )
            coll_set_sha = store.write(coll_set.to_obj()).record_id

        closure = ResolvedDeviceBindingClosure(
            instance_graph_sha256=graph_rec.record_id,
            operation_service_binding_set_sha256=op_sha,
            collective_device_stage_set_sha256=coll_set_sha,
        )
        closure_sha = store.write(closure.to_obj()).record_id
        prov_in = CompactDeviceStepProvenanceInput(
            store=store,
            dispatch_context_sha256=ctx_sha,
            operation_service_binding_set_sha256=op_sha,
            resolved_device_binding_closure_sha256=closure_sha,
            collective_device_stage_set_sha256=coll_set_sha,
            precision=cfg.precision,
            provenance_output_dir=cfg.provenance_output_dir,
        )
        return bind_live_device_model_provenance(
            graph=graph,
            observations=None,
            lowerer_config=lower_cfg,
            runtime=self._provenance_runtime,
            provenance_input=prov_in,
        )

    def execute_step(
        self,
        *,
        sequence: int,
        record: StepRecord,
        graph: ExecutionGraph,
        bookkeeper: RequestBookkeeper,
        await_step_quiescence: bool,
        background_flows: Sequence[Mapping[str, Any]] = (),
    ) -> tuple[CosimBackendExecution, RequestBookkeeper]:
        self._ensure_open()

        # Register any newly observed arriving requests at their first scheduled step
        # if not pre-declared in request_arrivals_ps.
        for sched in record.scheduled:
            if sched.request_id not in self._arrivals:
                self._arrivals[sched.request_id] = record.virtual_time_ps
                self._reducer._arrivals[sched.request_id] = record.virtual_time_ps

        projection = project_execution_graph_goal(
            graph,
            num_goal_ranks=self.config.resolved_num_goal_ranks,
            base_tag=self.config.base_tag,
        )
        snapshots = tuple(
            GoalTraceSnapshot.from_trace(art.trace) for art in projection.artifacts
        )

        events_before = len(self._flow_session.events)
        executor = GoalSessionExecutor(self._flow_session, graph.execution_id)
        artifact_results: list[GoalArtifactResult] = []
        offset_ps = 0
        # Carry only completed native sequences into exact-boundary predecessor lists.
        predecessors: tuple[int, ...] = tuple(
            sorted(self._flow_session.completed_sequences)
        )

        fabric_phase_ps: list[int] = []
        composed_phase_ps: list[int] = []
        local_phase_ps: list[int] = []
        base_phase_ps: list[int] = []
        local_phase_medium: list[str] = []
        compute_total_ps = 0
        fabric_total_ps = 0

        for art_idx, (_art, snap) in enumerate(
            zip(projection.artifacts, snapshots, strict=True)
        ):
            artifact_id = f"{graph.execution_id}:artifact-{art_idx:03d}"
            release_ps = graph.released_at_ps + offset_ps
            art_res = executor.run(
                snap,
                artifact_id,
                release_ps,
                predecessor_sequences=predecessors,
            )
            artifact_results.append(art_res)
            predecessors = tuple(
                sorted(set(predecessors) | set(art_res.accepted_sequences))
            )
            dur_ps = art_res.completed_at_ps - release_ps
            offset_ps += dur_ps
            has_msgs = bool(snap.messages)
            composed_phase_ps.append(dur_ps)
            base_phase_ps.append(0)
            if has_msgs:
                fabric_total_ps += dur_ps
                fabric_phase_ps.append(dur_ps)
                local_phase_ps.append(0)
                local_phase_medium.append(NVLINK_MEDIUM)
            else:
                compute_total_ps += dur_ps
                fabric_phase_ps.append(0)
                local_phase_ps.append(dur_ps)
                local_phase_medium.append(GPU_COMPUTE_MEDIUM)

        final_artifact_ps = graph.released_at_ps + offset_ps
        if artifact_results and final_artifact_ps != artifact_results[-1].completed_at_ps:
            raise CosimSessionError("step makespan disagrees with final artifact boundary")
        fg_count = projection.resolved_completion_artifact_count
        completed_at_ps = (
            artifact_results[fg_count - 1].completed_at_ps
            if (artifact_results and fg_count > 0)
            else graph.released_at_ps
        )

        # Optional cross-step unawaited background flows released at the step's logical
        # completion boundary (e.g. asynchronous KV/checkpoint writeback still in flight
        # when await_step_quiescence=False).
        bg_sequences: list[int] = []
        for idx, bg in enumerate(background_flows):
            bg_eligible = max(
                int(bg.get("eligible_at_ps", completed_at_ps)),
                completed_at_ps,
            )
            bg_seq = self._flow_session.inject(
                execution_id=f"{graph.execution_id}:bg",
                operation_id=str(bg.get("operation_id", f"bg-{sequence}-{idx}")),
                flow_id=str(bg.get("flow_id", f"bg-{sequence}-{idx}")),
                source=int(bg["source"]),
                destination=int(bg["destination"]),
                tag=int(bg.get("tag", 900_000 + sequence * 16 + idx)),
                payload_bytes=int(bg["payload_bytes"]),
                eligible_at_ps=bg_eligible,
                predecessor_sequences=predecessors,
            )
            bg_sequences.append(bg_seq)

        if await_step_quiescence:
            q_update = self._flow_session.await_quiescence()
            self._last_authority_counters = dict(q_update.authority_counters)
            quiescent = True
            quiesced_at_ps: int | None = max(
                q_update.event_time_ps, final_artifact_ps
            )
        else:
            if not self._flow_session.pending_sequences:
                q_update = self._flow_session.await_quiescence()
                self._last_authority_counters = dict(q_update.authority_counters)
                quiescent = True
                quiesced_at_ps = max(q_update.event_time_ps, final_artifact_ps)
            else:
                quiescent = False
                quiesced_at_ps = None

        step_native_events = tuple(
            ev
            for ev in self._flow_session.events[events_before:]
            if ev["execution_id"] == graph.execution_id
        )
        execution_result, runtime_report = self._build_checked_core_projections(
            graph=graph,
            snapshots=snapshots,
            artifacts=tuple(artifact_results),
            step_native_events=step_native_events,
            completed_at_ps=completed_at_ps,
            quiesced_at_ps=quiesced_at_ps,
        )
        self._append_step_bookkeeping(
            bookkeeper=bookkeeper,
            graph=graph,
            report=runtime_report,
            result=execution_result,
        )

        # Reduce full StepResult with exact request TTFT/TPOT and conserved attribution.
        fg_snapshots = snapshots[:fg_count]
        fg_projections = projection.artifacts[:fg_count]
        fg_compute_ps = sum(
            local_phase_ps[idx]
            for idx in range(fg_count)
            if local_phase_medium[idx] == GPU_COMPUTE_MEDIUM
        )
        total_fabric_bytes = sum(
            m.payload_bytes for snap in fg_snapshots for m in snap.messages
        )
        total_fabric_segments = sum(len(snap.messages) for snap in fg_snapshots)
        locality = StepLocalityOutcome(
            step_index=record.step_index,
            authority=NATIVE_COSIM_AUTHORITY,
            compatibility_fast_path=False,
            total_directed_bytes=total_fabric_bytes,
            fabric_directed_bytes=total_fabric_bytes,
            nvlink_directed_bytes=0,
            fabric_segments=total_fabric_segments,
            nvlink_segments=0,
            phase_count=len(fg_snapshots),
            backend_runs=sum(1 for snap in fg_snapshots if snap.messages),
            compute_service_ps=fg_compute_ps,
            nvlink_service_ps=0,
            nvlink_bandwidth_bytes_per_second=DEFAULT_NVLINK_BANDWIDTH_BYTES_PER_SECOND,
            fabric_phase_service_ps=tuple(fabric_phase_ps[:fg_count]),
            composed_phase_service_ps=tuple(composed_phase_ps[:fg_count]),
            local_phase_service_ps=tuple(local_phase_ps[:fg_count]),
            base_phase_latency_ps=tuple(base_phase_ps[:fg_count]),
            local_phase_medium=tuple(local_phase_medium[:fg_count]),
            graph_execution_id=graph.execution_id,
            effective_dependency_edge_count=len(effective_dependency_edges(graph)),
            artifact_count=len(fg_snapshots),
            graph_artifact_count=len(projection.artifacts),
            artifact_operation_ids=tuple(art.operation_ids for art in fg_projections),
        )
        base_step = StepResult(
            step_index=record.step_index,
            step_latency_ps=completed_at_ps - graph.released_at_ps,
            completed_at_ps=completed_at_ps,
        )
        req_metrics = self._reducer.consume(record, base_step, locality)
        step_result: StepResult = replace(base_step, request_metrics=req_metrics)

        provenance: RunProvenanceV2 | None = None
        if self.config.compact_device_config is not None:
            provenance = self._build_compact_provenance(graph)
            step_result = with_run_provenance_ref(
                step_result,
                RunProvenanceRef(run_provenance_v2_sha256(provenance)),
            )

        step_accepted = tuple(
            seq_id
            for art_res in artifact_results
            for seq_id in art_res.accepted_sequences
        )
        self._prior_step_flow_sequences = tuple(
            sorted(set(self._prior_step_flow_sequences) | set(step_accepted))
        )
        self._committed_step_sequences.add(sequence)

        counters = dict(self._last_authority_counters)
        counters["cosim_committed_steps"] = len(self._committed_step_sequences)
        counters["cosim_background_injections"] = len(bg_sequences)

        return (
            CosimBackendExecution(
                execution_result=execution_result,
                runtime_report=runtime_report,
                step_result=step_result,
                quiescent=quiescent,
                quiesced_at_ps=quiesced_at_ps,
                pending_native_sequences=self._flow_session.pending_sequences,
                authority_counters=counters,
                provenance=provenance,
            ),
            bookkeeper,
        )

    def _build_checked_core_projections(
        self,
        *,
        graph: ExecutionGraph,
        snapshots: tuple[GoalTraceSnapshot, ...],
        artifacts: tuple[GoalArtifactResult, ...],
        step_native_events: tuple[Mapping[str, Any], ...],
        completed_at_ps: int,
        quiesced_at_ps: int | None,
    ) -> tuple[ExecutionResult, RuntimeReport]:
        operations = {op.operation_id: op for op in graph.operations}
        owned_actions: dict[str, list[Any]] = {name: [] for name in operations}
        native_rows: list[Mapping[str, Any]] = []

        for snap, art in zip(snapshots, artifacts, strict=True):
            expected = {(op.rank, op.label): op for op in snap.operations}
            actions = {(a.rank, a.label): a for a in art.actions}
            if len(actions) != len(art.actions) or actions.keys() != expected.keys():
                raise CosimSessionError("session action inventory is missing or duplicated")
            for key, action in actions.items():
                if action.operation_id != expected[key].operation_id:
                    raise CosimSessionError("action semantic owner changed after planning")
                if action.operation_id is not None:
                    if action.operation_id not in operations:
                        raise CosimSessionError("action names operation outside input graph")
                    owned_actions[action.operation_id].append(action)
            wanted = Counter(
                (m.operation_id, m.source_rank, m.destination_rank, m.payload_bytes, m.tag)
                for m in snap.messages
            )
            observed = Counter(
                (r["operation_id"], r["source"], r["destination"], r["payload_bytes"], r["tag"])
                for r in art.completion_rows
            )
            if wanted != observed:
                raise CosimSessionError("native completions do not conserve planned messages")
            native_rows.extend(art.completion_rows)

        starts: dict[str, int] = {}
        started_at: dict[str, int] = {}
        finishes: dict[str, int] = {}
        part_starts: dict[tuple[str, int], int] = {}
        part_finishes: dict[tuple[str, int], int] = {}

        for name, op in operations.items():
            acts = owned_actions[name]
            ranks = operation_participant_ranks(op)
            if not acts or {a.rank for a in acts} != set(ranks):
                raise CosimSessionError("graph operation lost a participant action frontier")
            starts[name] = min(a.eligible_at_ps for a in acts)
            started_at[name] = min(a.started_at_ps for a in acts)
            finishes[name] = max(a.completed_at_ps for a in acts)
            for rank in ranks:
                sel = [a for a in acts if a.rank == rank]
                part_starts[name, rank] = min(a.eligible_at_ps for a in sel)
                part_finishes[name, rank] = max(a.completed_at_ps for a in sel)

        for edge in effective_dependency_edges(graph):
            if edge.scope is DependencyScope.WHOLE_OPERATION:
                before, after = finishes[edge.predecessor_id], starts[edge.operation_id]
            else:
                assert edge.participant_rank is not None
                before = part_finishes[edge.predecessor_id, edge.participant_rank]
                after = part_starts[edge.operation_id, edge.participant_rank]
            if after < before:
                raise CosimSessionError("session frontier violates effective graph dependency")

        if operations:
            boundary_ids = graph.completion_operation_ids or tuple(operations)
            if max(finishes[name] for name in boundary_ids) != completed_at_ps:
                raise CosimSessionError("graph boundary disagrees with artifact completion")

        events_by_seq: dict[int, dict[str, int]] = {}
        for ev in step_native_events:
            events_by_seq.setdefault(int(ev["sequence"]), {})[str(ev["kind"])] = int(
                ev["timestamp_ps"]
            )

        wqes: list[WqeLifecycleProjection] = []
        visits: list[QueueVisit] = []
        completion_events: list[CompletionEvent] = []
        op_records: list[RuntimeOperationRecord] = []

        ext_counter_by_op: dict[str, int] = Counter()
        for row in sorted(native_rows, key=lambda item: int(item["sequence"])):
            seq_num = int(row["sequence"])
            op_id = str(row["operation_id"])
            ext_idx = ext_counter_by_op[op_id]
            ext_counter_by_op[op_id] += 1
            phases = events_by_seq.get(seq_num, {})
            sub_ps = phases.get("accepted", int(row["start_time_ps"]))
            que_ps = phases.get("queued", sub_ps)
            sta_ps = phases.get("started", int(row["start_time_ps"]))
            fin_ps = phases.get("completed", int(row["completion_time_ps"]))

            esc_exec = _escape_id(graph.execution_id)
            esc_op = _escape_id(op_id)
            wqe_id = f"native-wqe:{esc_exec}:{esc_op}:{ext_idx}"
            src = int(row["source"])
            dst = int(row["destination"])
            sq_id = f"{self.session_id}:rank-{src}:sq-{row['sq_id']}"
            rq_id = f"{self.session_id}:rank-{dst}:rq"
            cq_id = f"{self.session_id}:rank-{src}:cq-{row['cq_id']}"
            qp_id = f"{self.session_id}:rank-{src}:qp-{row['sq_id']}"
            rnic_id = f"{self.session_id}:rank-{src}:rnic"
            payload_b = int(row["payload_bytes"])

            wqe = WqeLifecycleProjection(
                authority=self.backend_authority,
                execution_id=graph.execution_id,
                operation_id=op_id,
                wqe_id=wqe_id,
                native_wqe_id=str(row["wqe_id"]),
                sq_id=sq_id,
                rq_id=rq_id,
                cq_id=cq_id,
                qp_id=qp_id,
                rnic_id=rnic_id,
                source_rank=src,
                destination_rank=dst,
                payload_bytes=payload_b,
                goal_tag=int(row["tag"]),
                extent_index=ext_idx,
                sq_post_sequence=int(row["sq_post_sequence"]),
                cq_post_sequence=int(row["cq_post_sequence"]),
                submitted_at_ps=sub_ps,
                eligible_at_ps=que_ps,
                started_at_ps=sta_ps,
                finished_at_ps=fin_ps,
                completed_at_ps=fin_ps,
                channel_id="default",
                nccl_command_id=f"nccl-cmd:{esc_exec}:{esc_op}",
                doorbell_started_at_ps=sub_ps,
                doorbell_completed_at_ps=que_ps,
                network_eligible_at_ps=que_ps,
                network_started_at_ps=sta_ps,
                network_finished_at_ps=fin_ps,
            )
            wqes.append(wqe)
            nic_res = ResourceRef(ResourceKind.NIC, rnic_id)
            visits.append(
                QueueVisit(
                    execution_id=graph.execution_id,
                    operation_id=op_id,
                    resource=nic_res,
                    submitted_at_ps=sub_ps,
                    eligible_at_ps=que_ps,
                    started_at_ps=sta_ps,
                    finished_at_ps=fin_ps,
                    completed_at_ps=fin_ps,
                    service_bytes=payload_b,
                    subject_object_id=wqe_id,
                    stage="native_rnic_wire",
                )
            )
            for phase_ev, ts_ps, res_ref, b_cnt in (
                (EventPhase.SUBMITTED, sub_ps, ResourceRef(ResourceKind.NIC_SEND_QUEUE, sq_id), None),
                (EventPhase.QUEUED, que_ps, nic_res, None),
                (EventPhase.STARTED, sta_ps, nic_res, None),
                (EventPhase.PROGRESS, fin_ps, nic_res, payload_b),
                (
                    EventPhase.COMPLETED,
                    fin_ps,
                    ResourceRef(ResourceKind.COMPLETION_QUEUE, cq_id),
                    payload_b,
                ),
            ):
                completion_events.append(
                    CompletionEvent(
                        execution_id=graph.execution_id,
                        operation_id=op_id,
                        phase=phase_ev,
                        timestamp_ps=ts_ps,
                        resource=res_ref,
                        completed_bytes=b_cnt,
                        subject_object_id=wqe_id,
                    )
                )

        for op in graph.operations:
            name = op.operation_id
            op_sub = graph.released_at_ps
            op_el = starts[name]
            op_st = started_at[name]
            op_fin = finishes[name]
            op_bytes = work_completed_bytes(op)
            op_visit_bytes = 0 if op_bytes is None else op_bytes
            if isinstance(op.work, CollectiveWork):
                res = _nccl_channel_resource(name)
                stage_name = "collective_channel"
            else:
                res = _gpu_stream_resource(op.rank)
                stage_name = "gpu_compute"

            visits.append(
                QueueVisit(
                    execution_id=graph.execution_id,
                    operation_id=name,
                    resource=res,
                    submitted_at_ps=op_sub,
                    eligible_at_ps=op_el,
                    started_at_ps=op_st,
                    finished_at_ps=op_fin,
                    completed_at_ps=op_fin,
                    service_bytes=op_visit_bytes,
                    subject_object_id=None,
                    stage=stage_name,
                )
            )
            for ph, ts, bc in (
                (EventPhase.SUBMITTED, op_sub, None),
                (EventPhase.QUEUED, op_el, None),
                (EventPhase.STARTED, op_st, None),
                (EventPhase.PROGRESS, op_fin, op_visit_bytes),
                (EventPhase.COMPLETED, op_fin, op_bytes),
            ):
                completion_events.append(
                    CompletionEvent(
                        execution_id=graph.execution_id,
                        operation_id=name,
                        phase=ph,
                        timestamp_ps=ts,
                        resource=res,
                        completed_bytes=bc,
                        subject_object_id=None,
                    )
                )
            op_wait = op_st - op_el
            op_svc = op_fin - op_st
            op_ext = op_el - op_sub
            op_attr = (
                LatencyAttribution(queue_ps=op_wait, collective_ps=op_svc)
                if isinstance(op.work, CollectiveWork)
                else LatencyAttribution(queue_ps=op_wait, kernel_ps=op_svc)
            )
            op_bd = CriticalPathBreakdown(
                launch_queue_ps=0,
                device_queue_ps=op_wait,
                service_ps=op_svc,
                completion_delivery_ps=0,
                external_dependency_ps=op_ext,
                operation_latency_ps=op_fin - op_sub,
                critical_path_queue_ps=op_wait,
            )
            op_records.append(
                RuntimeOperationRecord(
                    operation_id=name,
                    class_label=op.priority,
                    submitted_at_ps=op_sub,
                    eligible_at_ps=op_el,
                    completed_at_ps=op_fin,
                    physical_completed_at_ps=op_fin,
                    participant_completed_at_ps=tuple(
                        (r, part_finishes[name, r])
                        for r in sorted(operation_participant_ranks(op))
                    ),
                    critical_segments=(),
                    breakdown=op_bd,
                    attribution=op_attr,
                    causal_predecessor_id=None,
                    causal_predecessor_completed_at_ps=None,
                    critical_predecessor_id=None,
                    sum_visit_wait_ps=op_wait,
                )
            )

        sorted_events = tuple(
            sorted(completion_events, key=lambda item: item.timestamp_ps)
        )
        exec_res = ExecutionResult(
            execution_id=graph.execution_id,
            completed_at_ps=completed_at_ps,
            events=sorted_events,
            quiesced_at_ps=quiesced_at_ps,
        )
        report = RuntimeReport(
            execution_id=graph.execution_id,
            authority=self.backend_authority,
            operations=tuple(op_records),
            visits=tuple(visits),
            wqes=tuple(wqes),
            sum_visit_wait_ps=sum(v.started_at_ps - v.eligible_at_ps for v in visits),
            critical_path_queue_ps=0,
            realized_critical_path_operation_ids=tuple(op.operation_id for op in graph.operations),
            realized_critical_path_segments=tuple(
                (op.operation_id, finishes[op.operation_id] - starts[op.operation_id])
                for op in graph.operations
            ),
            class_service_bytes=class_service_bytes(graph),
            random_draw_count=0,
        )
        return exec_res, report

    def _append_step_bookkeeping(
        self,
        *,
        bookkeeper: RequestBookkeeper,
        graph: ExecutionGraph,
        report: RuntimeReport,
        result: ExecutionResult,
    ) -> None:
        bookkeeper.register_graph(graph)
        existing = {
            entry.fact.ref.object_id: entry.fact
            for entry in bookkeeper.snapshot().entries
            if isinstance(entry.fact, CreatedObjectRecord)
        }
        additions: list[CreatedObjectRecord] = []

        def add_obj(obj_rec: CreatedObjectRecord) -> None:
            prior = existing.get(obj_rec.ref.object_id)
            if prior is not None:
                if prior.ref != obj_rec.ref or prior.native_id != obj_rec.native_id:
                    raise CosimSessionError(
                        f"object {obj_rec.ref.object_id!r} conflicts with prior ledger entry"
                    )
                return
            existing[obj_rec.ref.object_id] = obj_rec
            additions.append(obj_rec)

        op_by_id = {op.operation_id: op for op in graph.operations}
        esc_exec = _escape_id(graph.execution_id)
        for op in graph.operations:
            if not isinstance(op.work, CollectiveWork):
                continue
            cmd_id = f"nccl-cmd:{esc_exec}:{_escape_id(op.operation_id)}"
            scope = BookkeepingScope(
                correlation=op.correlation,
                step_index=graph.step_index,
                execution_id=graph.execution_id,
                operation_id=op.operation_id,
            )
            add_obj(
                CreatedObjectRecord(
                    ref=CreatedObjectRef(CreatedObjectKind.NCCL_COMMAND, cmd_id),
                    owner=ObjectOwner.NCCL,
                    created_at_ps=graph.released_at_ps,
                    scope=scope,
                    native_id=op.operation_id,
                    parent_refs=(_operation_object_ref(graph.execution_id, op.operation_id),),
                    metadata=(
                        ("channel", op.work.channel_hint or "default"),
                        ("collective", op.work.collective),
                        ("algorithm", op.work.algorithm_hint or "unspecified"),
                    ),
                )
            )

        for wqe in report.wqes:
            op = op_by_id[wqe.operation_id]
            scope = BookkeepingScope(
                correlation=op.correlation,
                step_index=graph.step_index,
                execution_id=graph.execution_id,
                operation_id=op.operation_id,
            )
            sq_ref = CreatedObjectRef(CreatedObjectKind.SEND_QUEUE, wqe.sq_id)
            rq_ref = CreatedObjectRef(CreatedObjectKind.RECEIVE_QUEUE, wqe.rq_id)
            cq_ref = CreatedObjectRef(CreatedObjectKind.COMPLETION_QUEUE, wqe.cq_id)
            qp_ref = CreatedObjectRef(CreatedObjectKind.DCQCN_QP, wqe.qp_id)
            for ref, native_id, q_kind in (
                (sq_ref, wqe.sq_id, "sq"),
                (rq_ref, wqe.rq_id, "rq"),
                (cq_ref, wqe.cq_id, "cq"),
            ):
                add_obj(
                    CreatedObjectRecord(
                        ref=ref,
                        owner=ObjectOwner.NETWORK_BACKEND,
                        created_at_ps=wqe.submitted_at_ps,
                        native_id=native_id,
                        metadata=(
                            ("authority", wqe.authority),
                            ("queue_kind", q_kind),
                        ),
                    )
                )
            add_obj(
                CreatedObjectRecord(
                    ref=qp_ref,
                    owner=ObjectOwner.NETWORK_BACKEND,
                    created_at_ps=wqe.submitted_at_ps,
                    native_id=wqe.qp_id,
                    parent_refs=(sq_ref, rq_ref, cq_ref),
                    metadata=(
                        ("authority", wqe.authority),
                        ("compatibility_qp", True),
                    ),
                )
            )
            parents: list[CreatedObjectRef] = []
            if wqe.nccl_command_id is not None:
                parents.append(
                    CreatedObjectRef(CreatedObjectKind.NCCL_COMMAND, wqe.nccl_command_id)
                )
            parents.extend((sq_ref, rq_ref, cq_ref, qp_ref))
            add_obj(
                CreatedObjectRecord(
                    ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, wqe.wqe_id),
                    owner=ObjectOwner.NETWORK_BACKEND,
                    created_at_ps=wqe.submitted_at_ps,
                    scope=scope,
                    native_id=wqe.native_wqe_id,
                    parent_refs=tuple(parents),
                    metadata=(
                        ("authority", wqe.authority),
                        ("bytes", wqe.payload_bytes),
                        ("channel", wqe.channel_id),
                        ("cq_post_sequence", wqe.cq_post_sequence),
                        ("destination_rank", wqe.destination_rank),
                        ("extent_index", wqe.extent_index),
                        ("goal_tag", wqe.goal_tag),
                        ("graph_operation_id", wqe.operation_id),
                        ("source_rank", wqe.source_rank),
                        ("sq_post_sequence", wqe.sq_post_sequence),
                        ("transport_kind", "compatibility-qp"),
                    ),
                )
            )

        if additions:
            bookkeeper.extend(additions)
        if result.events:
            bookkeeper.extend(result.events)
        bookkeeper.append(
            StageRecord(
                stage=ProcessingStage.COMPLETION,
                phase=StagePhase.COMPLETED,
                timestamp_ps=result.completed_at_ps,
                scope=BookkeepingScope(
                    step_index=graph.step_index,
                    execution_id=graph.execution_id,
                ),
            )
        )

    def quiesce(self) -> CosimQuiesceResult:
        self._ensure_open()
        upd = self._flow_session.await_quiescence()
        self._last_authority_counters = dict(upd.authority_counters)
        return CosimQuiesceResult(
            quiescent=True,
            quiesced_at_ps=upd.event_time_ps,
            last_accepted_native_sequence=self._flow_session.last_accepted_sequence,
            authority_counters=dict(upd.authority_counters),
        )

    def close(self) -> CosimQuiesceResult:
        if self._closed:
            return CosimQuiesceResult(True, 0, 0, {})
        self._closed = True
        if not self._flow_opened:
            return CosimQuiesceResult(True, 0, 0, {})
        drain = self._flow_session.close()
        counters = dict(drain.authority_counters)
        counters["max_sq_high_watermark"] = max(drain.sq_high_watermarks, default=0)
        return CosimQuiesceResult(
            quiescent=True,
            quiesced_at_ps=drain.quiesced_at_ps,
            last_accepted_native_sequence=self._flow_session.last_accepted_sequence,
            authority_counters=counters,
        )

    def abort(self) -> None:
        self._closed = True
        if self._flow_opened:
            self._flow_session.abort()


class HtsimCosimStepSink:
    """Adapter step sink driving an online stateful ``CosimSessionClient``."""

    def __init__(
        self,
        lowerer_config: SerialStepLowererConfig,
        client: CosimSessionClient,
        *,
        await_step_quiescence: bool = True,
    ) -> None:
        self.lowerer = ObservedStepLowerer(lowerer_config)
        self.client = client
        self.await_step_quiescence = await_step_quiescence
        self._clock: VirtualClock | None = None
        self.outcomes: list[CosimStepOutcome] = []

    def bind_clock(self, clock: VirtualClock) -> None:
        if not isinstance(clock, VirtualClock):
            raise TypeError("clock must be a VirtualClock")
        if self._clock is not None and self._clock is not clock:
            raise RuntimeError("HtsimCosimStepSink is already bound to another clock")
        self._clock = clock

    def __call__(self, record: StepRecord, observations: Any = None) -> StepResult:
        if self._clock is not None and self._clock.now_ps != record.virtual_time_ps:
            raise ValueError("bound clock does not equal StepRecord virtual time")
        graph = self.lowerer.lower(record, observations)
        outcome = self.client.execute_step(
            record,
            graph,
            await_step_quiescence=self.await_step_quiescence,
        )
        self.outcomes.append(outcome)
        if self._clock is not None:
            self._clock.advance_to(outcome.step_result.completed_at_ps)
        return outcome.step_result


def _worker_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Out-of-process HTSIM cosim session worker")
    parser.add_argument("--config-json", type=Path, required=True)
    args = parser.parse_args(argv)

    raw = json.loads(args.config_json.read_text(encoding="utf-8"))
    flow_raw = raw["flow_session"]
    flow_cfg = FlowSessionConfig(
        profile=flow_raw["profile"],
        node_count=int(flow_raw["node_count"]),
        link_rate_bps=int(flow_raw["link_rate_bps"]),
        effective_hardware_sha256=flow_raw["effective_hardware_sha256"],
        policy_context_token=int(flow_raw["policy_context_token"]),
        seed=int(flow_raw.get("seed", 1)),
        wall_timeout_s=float(flow_raw.get("wall_timeout_s", 60.0)),
        max_events=int(flow_raw.get("max_events", 1_000_000)),
        simulation_budget_ps=int(flow_raw.get("simulation_budget_ps", 10_000_000_000)),
    )
    arrivals = {str(k): int(v) for k, v in raw.get("request_arrivals_ps", {}).items()}
    cosim_cfg = HtsimCosimSessionConfig(
        session_id=raw["session_id"],
        flow_session=flow_cfg,
        num_goal_ranks=raw.get("num_goal_ranks"),
        base_tag=int(raw.get("base_tag", 1000)),
        request_arrivals_ps=arrivals,
        htsim_binary=raw.get("htsim_binary"),
    )
    backend = HtsimCosimBackend(cosim_cfg)
    server = CosimSessionServer(backend)
    server.serve_streams(sys.stdin.buffer, sys.stdout.buffer)
    return 0


__all__ = [
    "COSIM_SESSION_SCHEMA",
    "NATIVE_COSIM_AUTHORITY",
    "HtsimCosimBackend",
    "HtsimCosimSessionConfig",
    "HtsimCosimStepSink",
]


if __name__ == "__main__":
    raise SystemExit(_worker_main())
