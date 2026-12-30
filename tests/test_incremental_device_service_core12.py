"""Unit tests for CORE-12 IncrementalDeviceService and transactional runtime admission."""

from __future__ import annotations

import dataclasses
import inspect
from pathlib import Path
from typing import Any

import pytest

from simllm.backends import (
    CompactDeviceServiceConfig,
    DeviceRuntimeStepSink,
    SerialStepLowererConfig,
)
from simllm.calibration.bindings import (
    DispatchSignature,
    DispatchTraitValueType,
    ImplementationSelector,
    ImplementationSelectorRule,
    RankDeviceAssignment,
    SelectedDeviceModel,
    TypedDispatchTrait,
)
from simllm.calibration.store import ObjectStore
from simllm.compute import (
    BatchKernelService,
    ComputeProvider,
    DurationEstimate,
    Feasibility,
    IncrementalDeviceService,
    IncrementalDeviceServiceTransaction,
    ModelDims,
    ResolvedDeviceServiceRequest,
    ServiceFact,
    ServiceFactEvent,
    ServiceReleaseMode,
    WorkFinishedEvent,
)
from simllm.compute.device_model import (
    BinaryImplementationRef,
    DeviceModel,
    DeviceModelAcceptanceStatus,
    DeviceModelLimits,
    DeviceModelTargetBasis,
    DeviceResourceAxis,
    DeviceResourceRegistry,
    DeviceResourceVector,
    DeviceServiceEntry,
    DeviceServiceEntryRecord,
    ExactRate,
    ResourceAxisClass,
    ResourceInteractionContract,
    ResourceServiceScope,
    ServiceEntryEvidence,
    ServiceEntrySourceSelection,
    ServiceEpochDefinition,
    ShapeAxis,
    ShapeSchema,
    ShapeVector,
)
from simllm.core import (
    CoarseDeviceRuntime,
    ComputeWork,
    ControlMode,
    ControlWork,
    ExecutionGraph,
    ExecutionObservations,
    ExecutionOperation,
    OperationCorrelation,
    RequestBookkeeper,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    VirtualClock,
    WeightedRoundRobinArbitrationPolicy,
    step_result_to_json,
)

ANCHOR_COMMIT = "807b91c18e677a961630025a0cb31510c5585118"


class _FixedProvider(ComputeProvider):
    precision_compute_level = "fixed"

    def estimate(self, kernel: Any, gpu: Any) -> DurationEstimate:
        tokens = dict(kernel.config)["new_tokens"]
        return DurationEstimate(
            duration_ps={1: 3_000_000, 32: 5_000_000, 64: 8_000_000, 128: 14_000_000}[
                tokens
            ],
            bound="compute" if tokens > 1 else "memory",
        )


def _dims() -> ModelDims:
    return ModelDims(
        num_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=4,
        head_size=16,
        vocab_size=256,
        dtype_bytes=2,
    )


def _build_mech_fixture(
    store: ObjectStore,
    *,
    max_resident_entries: int = 16,
) -> dict[str, Any]:
    sig = DispatchSignature(
        framework_id="vllm",
        framework_version="0.26.0",
        backend_id="cuda",
        backend_version="12.4",
        kernel_library_id="cublaslt",
        kernel_library_version="12.4",
        algorithm_policy_id="deterministic-v1",
        device_isa="sm_90a",
        numeric_traits=(
            TypedDispatchTrait(
                "activation_dtype", DispatchTraitValueType.STRING, "fp16"
            ),
        ),
        layout_traits=(
            TypedDispatchTrait(
                "tensor_layout", DispatchTraitValueType.STRING, "row_major"
            ),
        ),
    )
    sig_sha = store.write(sig.to_obj()).record_id

    impl_ref = BinaryImplementationRef(
        implementation_id="impl-core12-sm90a-v1",
        vendor_id="nvidia",
        device_isa="sm_90a",
        module_sha256="a" * 64,
        function_sha256=None,
        function_symbol="simllm_core12_mech_fp16",
        backend_id="cublaslt",
        algorithm_id="gemm-attn-v1",
        launch_formula_id="tokens-1d-v1",
    )
    selector = ImplementationSelector(
        selector_id="core12-selector-v1",
        device_kind_id="nvidia-gh200-sm90a",
        rules=(
            ImplementationSelectorRule(
                rule_id="rule-mech",
                kernel="mech_kernel",
                match_traits=(),
                semantic_key="compute:mech_kernel",
                shape_schema_id="variant-v1",
                shape_config_keys=("variant_id",),
                implementation_ref=impl_ref,
            ),
            ImplementationSelectorRule(
                rule_id="rule-llm-step",
                kernel="llm_step",
                match_traits=(),
                semantic_key="compute:llm_step",
                shape_schema_id="variant-v1",
                shape_config_keys=("new_tokens",),
                implementation_ref=impl_ref,
            ),
        ),
    )
    selector_sha = store.write(selector.to_obj()).record_id

    envelope_sha = store.write(
        {
            "schema": "simllm-operating-envelope-v1",
            "device_kind_id": "nvidia-gh200-sm90a",
            "envelope_id": "gh200-1ghz",
            "sm_clock_hz": 1_000_000_000,
            "hbm_clock_hz": 1_000_000_000,
        }
    ).record_id

    # 1 GHz sm-clock with rate 1000 cycles/cycle -> 1 unit/ps on sm-cycles
    # wall_ps hbm-bytes with rate 1 byte/ps -> 1 unit/ps on hbm-bytes
    reg = DeviceResourceRegistry(
        device_kind_id="nvidia-gh200-sm90a",
        active_axis_ids=("copy-slot", "hbm-bytes", "sm-ctas", "sm-cycles"),
        axes=(
            DeviceResourceAxis(
                axis_id="copy-slot",
                axis_class=ResourceAxisClass.EXCLUSIVE,
                service_scope=ResourceServiceScope.DEVICE_INTERNAL,
                base_unit="slots",
                clock_domain_id=None,
                capacity_source_id="copy-slot-cap",
                rate=None,
                residency_capacity=None,
                exclusive_capacity=4,
            ),
            DeviceResourceAxis(
                axis_id="hbm-bytes",
                axis_class=ResourceAxisClass.THROUGHPUT,
                service_scope=ResourceServiceScope.DEVICE_INTERNAL,
                base_unit="bytes",
                clock_domain_id=None,
                capacity_source_id="hbm-wall-rate",
                rate=ExactRate(1, 1),
                residency_capacity=None,
                exclusive_capacity=None,
            ),
            DeviceResourceAxis(
                axis_id="sm-ctas",
                axis_class=ResourceAxisClass.RESIDENCY,
                service_scope=ResourceServiceScope.DEVICE_INTERNAL,
                base_unit="ctas",
                clock_domain_id=None,
                capacity_source_id="sm-cta-cap",
                rate=None,
                residency_capacity=100,
                exclusive_capacity=None,
            ),
            DeviceResourceAxis(
                axis_id="sm-cycles",
                axis_class=ResourceAxisClass.THROUGHPUT,
                service_scope=ResourceServiceScope.DEVICE_INTERNAL,
                base_unit="cycles",
                clock_domain_id="sm-clock",
                capacity_source_id="sm-cycle-rate",
                rate=ExactRate(1_000, 1),
                residency_capacity=None,
                exclusive_capacity=None,
            ),
        ),
    )
    reg_sha = store.write(reg.to_obj()).record_id

    def vec(slot: int, hbm: int, ctas: int, cyc: int) -> DeviceResourceVector:
        return DeviceResourceVector(
            registry_sha256=reg_sha,
            device_kind_id="nvidia-gh200-sm90a",
            values=(slot, hbm, ctas, cyc),
            known=(True, True, True, True),
        )

    entries_spec = (
        ("entry-comp-4ms-40cta", 1, (ServiceEpochDefinition(vec(0, 0, 40, 4_000_000), None),), 4_000_000),
        ("entry-comp-2ms-40cta", 2, (ServiceEpochDefinition(vec(0, 0, 40, 2_000_000), None),), 2_000_000),
        ("entry-hbm-2ms-40cta", 3, (ServiceEpochDefinition(vec(0, 2_000_000, 40, 0), None),), 2_000_000),
        ("entry-hbm-1500us-40cta", 4, (ServiceEpochDefinition(vec(0, 1_500_000, 40, 0), None),), 1_500_000),
        ("entry-comp-2ms-64cta", 5, (ServiceEpochDefinition(vec(1, 0, 64, 2_000_000), None),), 2_000_000),
        (
            "entry-2ep-ext-64cta",
            6,
            (
                ServiceEpochDefinition(vec(1, 0, 64, 1_000_000), None),
                ServiceEpochDefinition(vec(1, 1_500_000, 48, 0), None),
            ),
            2_500_000,
        ),
        ("entry-zero-drain-50cta", 7, (ServiceEpochDefinition(vec(0, 0, 50, 0), 0),), 0),
        ("entry-tokens-0032", 32, (ServiceEpochDefinition(vec(1, 1_000_000, 32, 2_000_000), 100_000),), 2_000_000),
        (
            "entry-tokens-0064",
            64,
            (
                ServiceEpochDefinition(vec(1, 2_000_000, 48, 3_000_000), 100_000),
                ServiceEpochDefinition(vec(1, 1_000_000, 40, 2_000_000), 100_000),
            ),
            5_000_000,
        ),
    )

    entries_spec = tuple(sorted(entries_spec, key=lambda item: item[0]))
    svc_entries = tuple(
        DeviceServiceEntryRecord(
            service_entry_id=eid,
            entry=DeviceServiceEntry(
                implementation_id=impl_ref.implementation_id,
                shape_vector=ShapeVector("variant-v1", (vid,)),
                epochs=epochs,
            ),
        )
        for eid, vid, epochs, _ in entries_spec
    )
    svc_evidence = tuple(
        ServiceEntryEvidence(
            service_entry_id=eid,
            source_selection=ServiceEntrySourceSelection.SILICON,
            source_record_sha256s=("1" * 64,),
            residual_record_sha256="2" * 64,
            support_envelope_sha256="3" * 64,
            operating_envelope_sha256=envelope_sha,
            isolated_duration_ps=iso_ps,
            uncertainty_bound=ExactRate(0, 1),
        )
        for eid, _, _, iso_ps in entries_spec
    )

    model = DeviceModel(
        device_model_id="gh200-core12-mech-v1",
        device_kind_id="nvidia-gh200-sm90a",
        acceptance_status=DeviceModelAcceptanceStatus.VALIDATED,
        target_basis=DeviceModelTargetBasis.TARGET_SILICON,
        device_identity_sha256="4" * 64,
        operating_envelope_sha256=envelope_sha,
        support_envelope_sha256="3" * 64,
        evidence_manifest_sha256="5" * 64,
        fit_sha256="6" * 64,
        expectations_commit=ANCHOR_COMMIT,
        dispatch_signature_sha256s=(sig_sha,),
        shape_schemas=(
            ShapeSchema("variant-v1", (ShapeAxis("variant_id", "id", 1, 4096),)),
        ),
        implementation_selector_sha256=selector_sha,
        collective_stage_selector_sha256=None,
        resource_registry=reg,
        interaction_contract=ResourceInteractionContract("independent-resource-v1", ()),
        host_initiation_profile_sha256=None,
        service_entries=svc_entries,
        service_entry_evidence=svc_evidence,
        scalar_profile_table_sha256=None,
        gpu_spec_sha256=None,
        gpu_architecture_profile_sha256=None,
        gpu_device_config_sha256=None,
        validation_record_sha256="7" * 64,
        validation_summary_sha256="8" * 64,
        acceptance_bars_sha256="9" * 64,
        model_limits=DeviceModelLimits(2, 2, 4, 16, 4, max_resident_entries),
    )
    model_sha = store.write(model.to_obj()).record_id
    inc_svc = IncrementalDeviceService(
        model,
        device_model_sha256=model_sha,
        registry_sha256=reg_sha,
        clock_domains_hz={"sm-clock": 1_000_000_000},
    )
    batch_svc = BatchKernelService(
        model,
        device_model_sha256=model_sha,
        registry_sha256=reg_sha,
        clock_domains_hz={"sm-clock": 1_000_000_000},
    )
    return {
        "sig_sha": sig_sha,
        "selector_sha": selector_sha,
        "reg_sha": reg_sha,
        "model_sha": model_sha,
        "model": model,
        "inc_svc": inc_svc,
        "batch_svc": batch_svc,
    }


def test_contract_signatures_and_closed_event_fields(tmp_path: Path) -> None:
    fx = _build_mech_fixture(ObjectStore(tmp_path / "store"))
    inc_svc: IncrementalDeviceService = fx["inc_svc"]

    sig = inspect.signature(inc_svc.begin)
    assert tuple(sig.parameters) == ("snapshot",)

    assert tuple(f.name for f in dataclasses.fields(WorkFinishedEvent)) == (
        "kind",
        "subject_key",
        "epoch_index",
        "at_ps",
    )
    assert tuple(f.name for f in dataclasses.fields(ServiceFactEvent)) == (
        "kind",
        "fact",
    )

    tx = inc_svc.begin(inc_svc.initial_snapshot("node-0:gpu-0"))
    assert isinstance(tx, IncrementalDeviceServiceTransaction)
    for method_name in (
        "admissible",
        "dispatch_granted",
        "peek_next_event_ps",
        "advance",
        "release_held",
        "accounting",
        "prepare",
        "commit",
        "abort",
    ):
        assert callable(getattr(tx, method_name))


def test_mid_epoch_sharing_and_resumable_snapshot_continuity(tmp_path: Path) -> None:
    fx = _build_mech_fixture(ObjectStore(tmp_path / "store"))
    inc_svc: IncrementalDeviceService = fx["inc_svc"]

    tx = inc_svc.begin(inc_svc.initial_snapshot("node-0:gpu-0"))
    r0 = ResolvedDeviceServiceRequest("s0", "entry-comp-4ms-40cta")
    r1 = ResolvedDeviceServiceRequest("s1", "entry-comp-2ms-40cta")

    assert tx.admissible(r0, 0) == Feasibility(True, (), False)
    tx.dispatch_granted(r0, 0, 0)
    assert tx.peek_next_event_ps() == 4_000_000

    assert tx.advance(1_000_000) == ()
    assert tx.admissible(r1, 1_000_000) == Feasibility(True, (), False)
    tx.dispatch_granted(r1, 1, 1_000_000)
    assert tx.peek_next_event_ps() == 5_000_000

    assert tx.advance(2_500_000) == ()
    checkpoint = tx.checkpoint_snapshot()
    assert len(checkpoint.resident_states) == 2
    assert checkpoint.resident_states[0].remaining_demands[3] == ExactRate(2_250_000, 1)
    assert checkpoint.resident_states[1].remaining_demands[3] == ExactRate(1_250_000, 1)

    evs_tail = tx.advance(6_000_000)
    assert len(evs_tail) == 2
    assert isinstance(evs_tail[0], ServiceFactEvent)
    assert isinstance(evs_tail[1], ServiceFactEvent)
    assert (evs_tail[0].fact.subject_key, evs_tail[0].fact.completed_at) == (
        "s1",
        5_000_000,
    )
    assert (evs_tail[1].fact.subject_key, evs_tail[1].fact.completed_at) == (
        "s0",
        6_000_000,
    )
    acc_full = tx.accounting()
    tx.prepare()
    tx.commit()

    # Resume from the nonempty mid-flight snapshot alone
    tx_resumed = inc_svc.begin(checkpoint)
    assert tx_resumed.current_time_ps == 2_500_000
    assert tx_resumed.peek_next_event_ps() == 5_000_000
    evs_resumed = tx_resumed.advance(6_000_000)
    assert evs_resumed == evs_tail
    assert tx_resumed.accounting() == acc_full
    tx_resumed.prepare()
    assert tx_resumed.commit().resident_states == ()


def test_external_frontier_lease_and_event_ordering(tmp_path: Path) -> None:
    fx = _build_mech_fixture(ObjectStore(tmp_path / "store"))
    inc_svc: IncrementalDeviceService = fx["inc_svc"]

    tx = inc_svc.begin(inc_svc.initial_snapshot("node-0:gpu-0"))
    ext_req = ResolvedDeviceServiceRequest(
        "coll-stage-0",
        "entry-2ep-ext-64cta",
        ServiceReleaseMode.EXTERNAL_FRONTIER,
    )
    ord_req = ResolvedDeviceServiceRequest(
        "ord-neighbor",
        "entry-hbm-1500us-40cta",
        ServiceReleaseMode.WORK_FINISH,
    )
    blocked_neighbor = ResolvedDeviceServiceRequest(
        "cta64-neighbor",
        "entry-comp-2ms-64cta",
        ServiceReleaseMode.WORK_FINISH,
    )

    tx.dispatch_granted(ext_req, 0, 0)
    # Epoch 0 finishes at 1,000,000 ps with a ServiceFactEvent
    evs_ep0 = tx.advance(1_000_000)
    assert len(evs_ep0) == 1
    assert isinstance(evs_ep0[0], ServiceFactEvent)
    assert evs_ep0[0].fact.epoch_index == 0
    assert evs_ep0[0].fact.completed_at == 1_000_000

    # Dispatch a 40-CTA neighbor at 1,000,000 ps (64 + 40 > 100 -> blocked!),
    # and dispatch a 0-CTA/32-CTA? Wait: 64 + 40 = 104 > 100, so blocked!
    assert tx.admissible(ord_req, 1_000_000) == Feasibility(
        False, ("sm-ctas",), False
    )

    # Advance to 2,500,000 ps: final epoch emits ONLY WorkFinishedEvent
    evs_ep1 = tx.advance(2_500_000)
    assert evs_ep1 == (
        WorkFinishedEvent(
            subject_key="coll-stage-0",
            epoch_index=1,
            at_ps=2_500_000,
        ),
    )
    assert tx.peek_next_event_ps() is None
    assert tx.has_held_subjects is True
    assert tx.admissible(blocked_neighbor, 2_500_000) == Feasibility(
        False, ("sm-ctas",), False
    )

    # Cannot prepare while held
    with pytest.raises(ValueError, match="not quiescent"):
        tx.prepare()

    # Advance to external traffic terminal 4,000,000 ps and release_held
    assert tx.advance(4_000_000) == ()
    released_fact = tx.release_held("coll-stage-0", 4_000_000)
    assert released_fact == ServiceFact(
        subject_key="coll-stage-0",
        epoch_index=1,
        submitted_at=1_000_000,
        eligible_at=1_000_000,
        started_at=1_000_000,
        work_finished_at=2_500_000,
        finished_at=4_000_000,
        completed_at=4_000_000,
    )
    assert tx.accounting().held_reservation_ps[2] == 64 * 4_000_000

    # Duplicate release rejected
    with pytest.raises(ValueError, match="duplicate release_held"):
        tx.release_held("coll-stage-0", 4_000_000)

    # Neighbor is immediately admissible at 4,000,000 ps
    assert tx.admissible(blocked_neighbor, 4_000_000).feasible is True
    tx.dispatch_granted(blocked_neighbor, 1, 4_000_000)
    evs_nb = tx.advance(6_000_000)
    assert len(evs_nb) == 1
    assert isinstance(evs_nb[0], ServiceFactEvent)
    assert evs_nb[0].fact.completed_at == 6_000_000
    tx.prepare()
    tx.commit()


def test_event_tie_breaking_work_finished_before_service_fact(tmp_path: Path) -> None:
    fx = _build_mech_fixture(ObjectStore(tmp_path / "store"))
    inc_svc: IncrementalDeviceService = fx["inc_svc"]

    # Two simultaneous 2ms tasks finishing at 2,000,000 ps:
    # seq 0 is work-finish, seq 1 is external-frontier -> sorted by (time, seq, epoch, kind)
    tx = inc_svc.begin(inc_svc.initial_snapshot("node-0:gpu-0"))
    tx.dispatch_granted(
        ResolvedDeviceServiceRequest(
            "ext-first",
            "entry-comp-2ms-40cta",
            ServiceReleaseMode.EXTERNAL_FRONTIER,
        ),
        0,
        0,
    )
    tx.dispatch_granted(
        ResolvedDeviceServiceRequest(
            "ord-second",
            "entry-hbm-2ms-40cta",
            ServiceReleaseMode.WORK_FINISH,
        ),
        1,
        0,
    )
    evs = tx.advance(2_000_000)
    assert len(evs) == 2
    assert isinstance(evs[0], WorkFinishedEvent)
    assert isinstance(evs[1], ServiceFactEvent)
    assert evs[0].subject_key == "ext-first"
    assert evs[1].fact.subject_key == "ord-second"


def test_runtime_adoption_order_wrr_rollback_and_async_quiescence(
    tmp_path: Path,
) -> None:
    fx = _build_mech_fixture(ObjectStore(tmp_path / "store"))
    inc_svc: IncrementalDeviceService = fx["inc_svc"]

    wrr = WeightedRoundRobinArbitrationPolicy({1: 2, 2: 1})
    trace_log: list[str] = []
    runtime = CoarseDeviceRuntime(
        arbitration_policy=wrr,
        incremental_device_services={0: inc_svc},
        adoption_observer=trace_log.append,
    )
    bookkeeper = RequestBookkeeper()
    callbacks: list[str] = []

    # op-0 (64 CTAs, [0, 2ms]), op-1 (64 CTAs, ready at 2ms -> [2ms, 4ms]),
    # plus async cross-node ControlWork finishing physical quiescence at > 4ms.
    graph1 = ExecutionGraph(
        execution_id="exec-inc-1",
        step_index=0,
        released_at_ps=0,
        operations=(
            ExecutionOperation(
                operation_id="op-a",
                rank=0,
                logical_queue="cuda:0:stream-0",
                priority=1,
                work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
            ),
            ExecutionOperation(
                operation_id="ctrl-bg",
                rank=0,
                logical_queue="cuda:0:control",
                priority=1,
                work=ControlWork(
                    message="heartbeat",
                    destination_ranks=(8,),
                    payload_bytes=450_000,
                    mode=ControlMode.ASYNCHRONOUS,
                ),
            ),
            ExecutionOperation(
                operation_id="op-b",
                rank=0,
                logical_queue="cuda:0:stream-1",
                priority=2,
                not_before_ps=2_000_000,
                work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
            ),
        ),
        completion_operation_ids=("op-a", "op-b"),
    )
    res1 = runtime.execute(
        graph1,
        resolved_operation_bindings={
            "op-a": "entry-comp-2ms-64cta",
            "op-b": "entry-comp-2ms-64cta",
        },
        bookkeeping=bookkeeper,
        on_event=lambda ev: trace_log.append(f"cb:{ev.operation_id}"),
    )
    assert res1.completed_at_ps == 4_000_000
    assert res1.quiesced_at_ps == 9_000_000
    assert trace_log[:9] == [
        "prepare:device_engine",
        "prepare:arbitration_policy",
        "prepare:runtime_state",
        "prepare:bookkeeping_batch",
        "commit:device_engine",
        "commit:arbitration_policy",
        "commit:runtime_state",
        "commit:bookkeeping_batch",
        "commit:callbacks",
    ]
    assert all(item.startswith("cb:") for item in trace_log[9:])

    saved_credits = runtime.arbitration_policy.remaining_credits  # type: ignore[union-attr]
    saved_snapshots = runtime.device_snapshots
    saved_ledger = bookkeeper.snapshot()
    saved_exec_ids = set(runtime._state.execution_ids)

    # Inject a failure during prepare:bookkeeping_batch and verify full rollback
    def _fail_in_prepare(step: str) -> None:
        if step == "prepare:bookkeeping_batch":
            raise RuntimeError("injected prepare failure")

    graph_fail = ExecutionGraph(
        execution_id="exec-inc-fail",
        step_index=1,
        released_at_ps=4_000_000,
        operations=(
            ExecutionOperation(
                operation_id="op-fail-a",
                rank=0,
                logical_queue="cuda:0:stream-0",
                priority=1,
                work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
            ),
            ExecutionOperation(
                operation_id="op-fail-b",
                rank=0,
                logical_queue="cuda:0:stream-1",
                priority=2,
                work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
            ),
        ),
    )
    with pytest.raises(RuntimeError, match="injected prepare failure"):
        runtime.execute(
            graph_fail,
            resolved_operation_bindings={
                "op-fail-a": "entry-comp-2ms-40cta",
                "op-fail-b": "entry-hbm-2ms-40cta",
            },
            bookkeeping=bookkeeper,
            adoption_observer=_fail_in_prepare,
            on_event=lambda ev: callbacks.append(ev.operation_id),
        )

    assert callbacks == []
    assert runtime.arbitration_policy.remaining_credits == saved_credits  # type: ignore[union-attr]
    assert runtime.device_snapshots == saved_snapshots
    assert bookkeeper.snapshot() == saved_ledger
    assert runtime._state.execution_ids == saved_exec_ids


def test_live_step_sink_incremental_cuts_later_arrival_ttft(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "store")
    fx = _build_mech_fixture(store)

    def _run_sink(mode: str) -> tuple[dict[str, int], dict[str, Any]]:
        cfg = SerialStepLowererConfig(
            dims=_dims(),
            tp_ranks=(0,),
            provider=_FixedProvider(),
        )
        svc_cfg = CompactDeviceServiceConfig(
            store=store,
            rank_device_assignments=(RankDeviceAssignment(0, "node-0:gpu-0"),),
            selected_device_models=(
                SelectedDeviceModel(
                    device_instance_id="node-0:gpu-0",
                    device_model_id="gh200-core12-mech-v1",
                    device_model_sha256=fx["model_sha"],
                    dispatch_signature_sha256=fx["sig_sha"],
                ),
            ),
            execution_mode=mode,
        )
        clock = VirtualClock()
        sink = DeviceRuntimeStepSink(cfg, device_service_config=svc_cfg)
        sink.bind_clock(clock)
        record = StepRecord(
            step_index=0,
            scheduled=(
                ScheduledRequest(
                    "req-0",
                    RequestPhase.PREFILL,
                    num_new_tokens=32,
                    context_length=32,
                ),
                ScheduledRequest(
                    "req-1",
                    RequestPhase.PREFILL,
                    num_new_tokens=32,
                    context_length=32,
                ),
            ),
            virtual_time_ps=0,
        )
        obs = ExecutionObservations(
            operations=(
                ExecutionOperation(
                    operation_id="obs-req-0",
                    rank=0,
                    logical_queue="cuda:0:stream-0",
                    not_before_ps=0,
                    correlation=OperationCorrelation(request_ids=("req-0",)),
                    work=ComputeWork(
                        kernel="mech_kernel",
                        flops=1_000,
                        hbm_bytes=0,
                        config=(("variant_id", 1),),
                    ),
                ),
                ExecutionOperation(
                    operation_id="obs-req-1",
                    rank=0,
                    logical_queue="cuda:0:stream-1",
                    not_before_ps=500_000,
                    correlation=OperationCorrelation(request_ids=("req-1",)),
                    work=ComputeWork(
                        kernel="mech_kernel",
                        flops=0,
                        hbm_bytes=1_000,
                        config=(("variant_id", 4),),
                    ),
                ),
            ),
        )
        res = sink(record, obs)
        ttfts = {m.request_id: m.ttft_ps for m in res.request_metrics if m.ttft_ps is not None}
        pub = sink.outcomes[-1].published_batch
        wire = pub.step_result_v3_json if pub is not None else step_result_to_json(res)
        return ttfts, wire

    batch_ttfts, _ = _run_sink("batch")
    inc_ttfts, _ = _run_sink("incremental")
    assert batch_ttfts == {"req-0": 4_000_000, "req-1": 5_500_000}
    assert inc_ttfts == {"req-0": 4_000_000, "req-1": 2_000_000}
