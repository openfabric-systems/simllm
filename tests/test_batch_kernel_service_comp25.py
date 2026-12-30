"""Unit tests for COMP-25 ImplementationSelector, OperationServiceResolver, and BatchKernelService."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from simllm.backends import (
    CompactDeviceServiceConfig,
    DeviceRuntimeStepSink,
    SerialStepLowerer,
    SerialStepLowererConfig,
)
from simllm.calibration.bindings import (
    IMPLEMENTATION_SELECTOR_SCHEMA,
    DeviceDispatchContext,
    DispatchSignature,
    DispatchTraitValueType,
    ImplementationSelector,
    ImplementationSelectorRule,
    RankDeviceAssignment,
    SelectedDeviceModel,
    TypedDispatchTrait,
    binding_record_from_obj,
)
from simllm.calibration.canonical import canonical_bytes, canonical_sha256
from simllm.calibration.graph_identity import unbound_execution_graph_record
from simllm.calibration.resolver import OperationServiceResolver
from simllm.calibration.store import ObjectStore
from simllm.calibration.validation import CalibrationValidationError, validate_path
from simllm.compute import (
    BatchKernelService,
    BatchKernelServiceResult,
    ComputeProvider,
    DeviceServiceSnapshot,
    DurationEstimate,
    ModelDims,
    ResolvedDeviceServiceRequest,
    RuntimeResidentState,
    ServiceReleaseMode,
    validate_batch_kernel_service_result,
)
from simllm.compute.device_model import (
    SIGNED_128_MAX,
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
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    ComputeWork,
    ExecutionObservations,
    ExecutionOperation,
    IdentityArbitrationPolicy,
    OperationCorrelation,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    StrictPriorityArbitrationPolicy,
    VirtualClock,
    step_result_to_json,
)

PARENT_COMMIT = "1f39cf165d587ca914c0a0b297ae0e347444afdb"


class _FixedProvider(ComputeProvider):
    precision_compute_level = "fixed"

    def estimate(self, kernel, gpu):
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


def _build_fixture(
    store: ObjectStore,
    *,
    status: DeviceModelAcceptanceStatus = DeviceModelAcceptanceStatus.VALIDATED,
) -> tuple[str, str, str, str, DeviceModel, ImplementationSelector]:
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
        implementation_id="impl-llm-step-sm90a-v1",
        vendor_id="nvidia",
        device_isa="sm_90a",
        module_sha256="a" * 64,
        function_sha256=None,
        function_symbol="simllm_fused_transformer_layer_fp16",
        backend_id="cublaslt",
        algorithm_id="gemm-attn-v1",
        launch_formula_id="tokens-1d-v1",
    )
    selector = ImplementationSelector(
        selector_id="hopper-step-selector-v1",
        device_kind_id="nvidia-gh200-sm90a",
        rules=(
            ImplementationSelectorRule(
                rule_id="rule-llm-step",
                kernel="llm_step",
                match_traits=(),
                semantic_key="compute:llm_step",
                shape_schema_id="step-tokens-v1",
                shape_config_keys=("new_tokens",),
                implementation_ref=impl_ref,
            ),
        ),
    )
    sel_sha = store.write(selector.to_obj()).record_id

    envelope_sha = store.write(
        {
            "schema": "simllm-operating-envelope-v1",
            "device_kind_id": "nvidia-gh200-sm90a",
            "envelope_id": "gh200-locked-1500mhz",
            "sm_clock_hz": 1_500_000_000,
            "hbm_clock_hz": 2_619_000_000,
        }
    ).record_id

    reg = DeviceResourceRegistry(
        device_kind_id="nvidia-gh200-sm90a",
        active_axis_ids=("copy-slot", "hbm-bytes", "resident-ctas", "sm-cycles"),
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
                exclusive_capacity=2,
            ),
            DeviceResourceAxis(
                axis_id="hbm-bytes",
                axis_class=ResourceAxisClass.THROUGHPUT,
                service_scope=ResourceServiceScope.DEVICE_INTERNAL,
                base_unit="bytes",
                clock_domain_id=None,
                capacity_source_id="hbm-wall-rate",
                rate=ExactRate(4, 1),
                residency_capacity=None,
                exclusive_capacity=None,
            ),
            DeviceResourceAxis(
                axis_id="resident-ctas",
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
                rate=ExactRate(1, 1),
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
        (
            "entry-tokens-0001",
            1,
            (
                ServiceEpochDefinition(vec(1, 4_600_000, 16, 900), 50_000),
                ServiceEpochDefinition(vec(1, 1_600_000, 24, 1_050), 50_000),
            ),
            1_850_000,
        ),
        (
            "entry-tokens-0032",
            32,
            (ServiceEpochDefinition(vec(1, 4_000_000, 32, 3_000), 100_000),),
            2_000_000,
        ),
        (
            "entry-tokens-0064",
            64,
            (
                ServiceEpochDefinition(vec(1, 8_000_000, 48, 4_800), 100_000),
                ServiceEpochDefinition(vec(1, 4_000_000, 40, 3_000), 100_000),
            ),
            5_200_000,
        ),
        (
            "entry-tokens-0128",
            128,
            (ServiceEpochDefinition(vec(1, 16_000_000, 64, 14_250), 100_000),),
            9_500_000,
        ),
    )
    svc_entries = tuple(
        DeviceServiceEntryRecord(
            service_entry_id=eid,
            entry=DeviceServiceEntry(
                implementation_id=impl_ref.implementation_id,
                shape_vector=ShapeVector("step-tokens-v1", (tok,)),
                epochs=epochs,
            ),
        )
        for eid, tok, epochs, _ in entries_spec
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
            uncertainty_bound=ExactRate(1, 50),
        )
        for eid, _, _, iso_ps in entries_spec
    )
    model = DeviceModel(
        device_model_id="gh200-step-validated-v1",
        device_kind_id="nvidia-gh200-sm90a",
        acceptance_status=status,
        target_basis=DeviceModelTargetBasis.TARGET_SILICON,
        device_identity_sha256="4" * 64,
        operating_envelope_sha256=envelope_sha,
        support_envelope_sha256="3" * 64,
        evidence_manifest_sha256="5" * 64,
        fit_sha256="6" * 64,
        expectations_commit=PARENT_COMMIT,
        dispatch_signature_sha256s=(sig_sha,),
        shape_schemas=(
            ShapeSchema(
                shape_schema_id="step-tokens-v1",
                axes=(
                    ShapeAxis(
                        axis_id="new_tokens",
                        unit="tokens",
                        minimum=1,
                        maximum=4096,
                    ),
                ),
            ),
        ),
        implementation_selector_sha256=sel_sha,
        collective_stage_selector_sha256=None,
        resource_registry=reg,
        interaction_contract=ResourceInteractionContract(
            "independent-resource-v1",
            (),
        ),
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
        model_limits=DeviceModelLimits(
            max_shape_schemas=2,
            max_shape_axes_per_schema=2,
            max_resource_axes=4,
            max_service_entries=8,
            max_epochs_per_entry=4,
            max_resident_entries=16,
        ),
    )
    model_sha = store.write(model.to_obj()).record_id
    return sig_sha, sel_sha, reg_sha, model_sha, model, selector


def test_selector_validates_through_hardware_independent_validator(
    tmp_path: Path,
) -> None:
    store = ObjectStore(tmp_path / "store")
    _, sel_sha, _, _, _, selector = _build_fixture(store)
    assert sel_sha == "128992d07e8b381f4224c0b08fc4c0b6d3f6e0ef9f29967c5493b59ed682dfc5"
    rec_path = tmp_path / "selector.json"
    rec_path.write_bytes(canonical_bytes(selector.to_obj()))
    res = validate_path(rec_path)
    assert res.record_schema == IMPLEMENTATION_SELECTOR_SCHEMA
    assert res.record_sha256 == sel_sha
    assert binding_record_from_obj(selector.to_obj()) == selector

    bad = selector.to_obj()
    bad["expression"] = "lambda x: x"
    bad_path = tmp_path / "bad.json"
    bad_path.write_bytes(canonical_bytes(bad))
    with pytest.raises(CalibrationValidationError, match="unknown fields"):
        validate_path(bad_path)

    bad_expr = selector.to_obj()
    bad_expr["rules"][0]["kernel"] = "eval(kernel)"
    with pytest.raises(ValueError, match="trusted data identifier"):
        ImplementationSelector.from_obj(bad_expr)


def test_core_and_compute_imports_do_not_load_calibration() -> None:
    code = (
        "import sys; import simllm.core; import simllm.compute; "
        "assert 'simllm.calibration' not in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_single_request_prefill_decode_deltas_and_provenance(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "store")
    sig_sha, _, _, model_sha, model, _ = _build_fixture(store)
    assert model_sha == "15284e68e8057acee0b706c7b412bc8b86936c58240a60c7d488bc458af2fd42"

    cfg = SerialStepLowererConfig(_dims(), (0,), provider=_FixedProvider())
    clock_off = VirtualClock()
    sink_off = DeviceRuntimeStepSink(cfg)
    sink_off.bind_clock(clock_off)
    r0_off = sink_off(
        StepRecord(
            0,
            0,
            (
                ScheduledRequest(
                    "req-0",
                    RequestPhase.PREFILL,
                    num_new_tokens=64,
                    context_length=64,
                ),
            ),
        ),
        None,
    )
    r1_off = sink_off(
        StepRecord(
            1,
            clock_off.now_ps,
            (
                ScheduledRequest(
                    "req-0",
                    RequestPhase.DECODE,
                    num_new_tokens=1,
                    context_length=65,
                ),
            ),
        ),
        None,
    )

    svc_cfg = CompactDeviceServiceConfig(
        store=store,
        rank_device_assignments=(RankDeviceAssignment(0, "gpu-0"),),
        selected_device_models=(
            SelectedDeviceModel("gpu-0", model.device_model_id, model_sha, sig_sha),
        ),
    )
    clock_on = VirtualClock()
    sink_on = DeviceRuntimeStepSink(cfg, device_service_config=svc_cfg)
    sink_on.bind_clock(clock_on)
    r0_on = sink_on(
        StepRecord(
            0,
            0,
            (
                ScheduledRequest(
                    "req-0",
                    RequestPhase.PREFILL,
                    num_new_tokens=64,
                    context_length=64,
                ),
            ),
        ),
        None,
    )
    r1_on = sink_on(
        StepRecord(
            1,
            clock_on.now_ps,
            (
                ScheduledRequest(
                    "req-0",
                    RequestPhase.DECODE,
                    num_new_tokens=1,
                    context_length=65,
                ),
            ),
        ),
        None,
    )

    assert r0_off.request_metrics[0].ttft_ps == 8_000_000
    assert r0_on.request_metrics[0].ttft_ps == 10_400_000
    assert r0_on.step_latency_ps - r0_off.step_latency_ps == 2_400_000
    assert r1_off.request_metrics[0].tpot_ps == Fraction(3_000_000, 1)
    assert r1_on.request_metrics[0].tpot_ps == Fraction(3_700_000, 1)

    out0 = sink_on.outcomes[0]
    assert (
        out0.operation_service_binding_set_sha256
        == "d05bc798970a5daf74ab15242ec208d60dab54e56af5ffb1c01882409f8159e1"
    )
    assert (
        out0.resolved_device_binding_closure_sha256
        == "a2a09233fe67106124f25a0d30ef6c08fd6a1685f1c19660dd3d142e32b4c65d"
    )
    assert out0.published_batch is not None
    assert (
        out0.published_batch.provenance_sha256
        == "01e7d7a4ea8d4429eba2e186c32839369e5126743e000f71b8e8a34b3ae821f2"
    )


def test_work_conserving_rational_acceleration_and_refusals(tmp_path: Path) -> None:
    reg = DeviceResourceRegistry(
        device_kind_id="test-dev",
        active_axis_ids=("ctas", "work"),
        axes=(
            DeviceResourceAxis(
                axis_id="ctas",
                axis_class=ResourceAxisClass.RESIDENCY,
                service_scope=ResourceServiceScope.DEVICE_INTERNAL,
                base_unit="ctas",
                clock_domain_id=None,
                capacity_source_id="cta-cap",
                rate=None,
                residency_capacity=100,
                exclusive_capacity=None,
            ),
            DeviceResourceAxis(
                axis_id="work",
                axis_class=ResourceAxisClass.THROUGHPUT,
                service_scope=ResourceServiceScope.DEVICE_INTERNAL,
                base_unit="units",
                clock_domain_id=None,
                capacity_source_id="work-rate",
                rate=ExactRate(3, 1),
                residency_capacity=None,
                exclusive_capacity=None,
            ),
        ),
    )
    reg_sha = canonical_sha256(reg.to_obj())

    def mk_entry(eid: str, tok: int, ctas: int, units: int) -> DeviceServiceEntryRecord:
        return DeviceServiceEntryRecord(
            service_entry_id=eid,
            entry=DeviceServiceEntry(
                implementation_id="impl-1",
                shape_vector=ShapeVector("s-v1", (tok,)),
                epochs=(
                    ServiceEpochDefinition(
                        DeviceResourceVector(
                            reg_sha,
                            "test-dev",
                            (ctas, units),
                            (True, True),
                        ),
                        None,
                    ),
                ),
            ),
        )

    entries = (
        mk_entry("e-1", 1, 10, 1),
        mk_entry("e-4", 4, 10, 4),
        mk_entry("e-5", 5, 10, 5),
        mk_entry("e-over", 99, 120, 1),
    )
    evidence = tuple(
        ServiceEntryEvidence(
            service_entry_id=rec.service_entry_id,
            source_selection=ServiceEntrySourceSelection.SILICON,
            source_record_sha256s=("1" * 64,),
            residual_record_sha256="2" * 64,
            support_envelope_sha256="3" * 64,
            operating_envelope_sha256="4" * 64,
            isolated_duration_ps=1,
            uncertainty_bound=ExactRate(0, 1),
        )
        for rec in entries
    )
    model = DeviceModel(
        device_model_id="m-rational",
        device_kind_id="test-dev",
        acceptance_status=DeviceModelAcceptanceStatus.VALIDATED,
        target_basis=DeviceModelTargetBasis.TARGET_SILICON,
        device_identity_sha256="5" * 64,
        operating_envelope_sha256="4" * 64,
        support_envelope_sha256="3" * 64,
        evidence_manifest_sha256="6" * 64,
        fit_sha256="7" * 64,
        expectations_commit=PARENT_COMMIT,
        dispatch_signature_sha256s=("8" * 64,),
        shape_schemas=(
            ShapeSchema("s-v1", (ShapeAxis("tok", "tokens", 1, 100),)),
        ),
        implementation_selector_sha256="9" * 64,
        collective_stage_selector_sha256=None,
        resource_registry=reg,
        interaction_contract=ResourceInteractionContract("independent-resource-v1", ()),
        host_initiation_profile_sha256=None,
        service_entries=entries,
        service_entry_evidence=evidence,
        scalar_profile_table_sha256=None,
        gpu_spec_sha256=None,
        gpu_architecture_profile_sha256=None,
        gpu_device_config_sha256=None,
        validation_record_sha256="a" * 64,
        validation_summary_sha256="b" * 64,
        acceptance_bars_sha256="c" * 64,
        model_limits=DeviceModelLimits(1, 1, 2, 8, 2, 8),
    )
    model_sha = canonical_sha256(model.to_obj())
    svc = BatchKernelService(
        model,
        device_model_sha256=model_sha,
        registry_sha256=reg_sha,
    )
    snap = svc.initial_snapshot("dev-0")

    res_1_5 = svc.dispatch_batch(
        (
            ResolvedDeviceServiceRequest("short", "e-1"),
            ResolvedDeviceServiceRequest("long", "e-5"),
        ),
        0,
        snap,
    )
    assert [f.work_finished_at for f in res_1_5.service_facts] == [1, 2]

    res_1_4 = svc.dispatch_batch(
        (
            ResolvedDeviceServiceRequest("short", "e-1"),
            ResolvedDeviceServiceRequest("long", "e-4"),
        ),
        0,
        snap,
    )
    assert [f.work_finished_at for f in res_1_4.service_facts] == [1, 2]

    with pytest.raises(ValueError, match="work-finish"):
        svc.dispatch_batch(
            (
                ResolvedDeviceServiceRequest(
                    "s",
                    "e-1",
                    ServiceReleaseMode.EXTERNAL_FRONTIER,
                ),
            ),
            0,
            snap,
        )

    nonempty_snap = DeviceServiceSnapshot(
        device_instance_id="dev-0",
        device_model_sha256=model_sha,
        registry_sha256=reg_sha,
        resident_states=(
            RuntimeResidentState(
                admission_sequence=0,
                subject_key="s0",
                service_entry_id="e-1",
                release_mode=ServiceReleaseMode.WORK_FINISH,
                current_epoch_index=0,
                started_at_ps=0,
                remaining_demands=(ExactRate(0, 1), ExactRate(1, 1)),
            ),
        ),
    )
    with pytest.raises(ValueError, match="empty input resident_states"):
        svc.dispatch_batch((ResolvedDeviceServiceRequest("s", "e-1"),), 0, nonempty_snap)

    with pytest.raises(ValueError, match="exceeds capacity"):
        svc.dispatch_batch((ResolvedDeviceServiceRequest("s", "e-over"),), 0, snap)

    with pytest.raises(ValueError, match="signed 128-bit"):
        svc.dispatch_batch(
            (ResolvedDeviceServiceRequest("s", "e-1"),),
            SIGNED_128_MAX + 1,
            snap,
        )

    corrupted = BatchKernelServiceResult(
        service_facts=res_1_5.service_facts[:1],
        device_accounting=res_1_5.device_accounting,
        next_snapshot=res_1_5.next_snapshot,
    )
    with pytest.raises(ValueError, match="contiguous epoch facts"):
        validate_batch_kernel_service_result(
            corrupted,
            requests=(
                ResolvedDeviceServiceRequest("short", "e-1"),
                ResolvedDeviceServiceRequest("long", "e-5"),
            ),
            common_start_ps=0,
            input_snapshot=snap,
            service=svc,
        )


def test_arbitration_order_and_atomic_rollback_on_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ObjectStore(tmp_path / "store")
    sig_sha, _, reg_sha, model_sha, model, _ = _build_fixture(store)
    svc = BatchKernelService(
        model,
        device_model_sha256=model_sha,
        registry_sha256=reg_sha,
        clock_domains_hz={"sm-clock": 1_500_000_000},
    )
    obs = ExecutionObservations(
        operations=(
            ExecutionOperation(
                operation_id="op-lo",
                rank=0,
                logical_queue="cuda:0:s0",
                priority=5,
                work=ComputeWork(
                    kernel="llm_step",
                    config=(("new_tokens", 128),),
                    flops=100,
                    hbm_bytes=100,
                    nominal_duration_ps=2_000_000,
                ),
                correlation=OperationCorrelation(request_ids=("req-lo",)),
            ),
            ExecutionOperation(
                operation_id="op-hi",
                rank=0,
                logical_queue="cuda:0:s1",
                priority=1,
                work=ComputeWork(
                    kernel="llm_step",
                    config=(("new_tokens", 128),),
                    flops=100,
                    hbm_bytes=100,
                    nominal_duration_ps=3_000_000,
                ),
                correlation=OperationCorrelation(request_ids=("req-hi",)),
            ),
        ),
        completion_operation_ids=("op-lo", "op-hi"),
    )
    rec = StepRecord(
        0,
        0,
        (
            ScheduledRequest(
                "req-lo",
                RequestPhase.PREFILL,
                num_new_tokens=128,
                context_length=128,
            ),
            ScheduledRequest(
                "req-hi",
                RequestPhase.PREFILL,
                num_new_tokens=128,
                context_length=128,
            ),
        ),
    )

    def run_policy(policy):
        rt = CoarseDeviceRuntime(
            CoarseDeviceProfile(),
            arbitration_policy=policy,
        )
        sink = DeviceRuntimeStepSink(
            SerialStepLowererConfig(_dims(), (0,), provider=_FixedProvider()),
            runtime=rt,
            device_service_config=CompactDeviceServiceConfig(
                store=store,
                rank_device_assignments=(RankDeviceAssignment(0, "gpu-0"),),
                selected_device_models=(
                    SelectedDeviceModel(
                        "gpu-0",
                        model.device_model_id,
                        model_sha,
                        sig_sha,
                    ),
                ),
            ),
        )
        clock = VirtualClock()
        sink.bind_clock(clock)
        res = sink(rec, obs)
        return {m.request_id: m.ttft_ps for m in res.request_metrics}

    ttft_id = run_policy(IdentityArbitrationPolicy())
    ttft_pr = run_policy(StrictPriorityArbitrationPolicy())
    assert ttft_id == {"req-lo": 9_500_000, "req-hi": 19_000_000}
    assert ttft_pr == {"req-hi": 9_500_000, "req-lo": 19_000_000}

    # Atomic rollback if BatchKernelService returns a corrupted result
    rt_atomic = CoarseDeviceRuntime(
        batch_kernel_services={0: svc},
        device_instance_ids={0: "gpu-0"},
    )
    lowerer = SerialStepLowerer(
        SerialStepLowererConfig(_dims(), (0,), provider=_FixedProvider())
    )
    g = lowerer.lower(
        StepRecord(
            0,
            0,
            (
                ScheduledRequest(
                    "req-0",
                    RequestPhase.PREFILL,
                    num_new_tokens=64,
                    context_length=64,
                ),
            ),
        )
    )
    ctx = DeviceDispatchContext(
        instance_graph_sha256=unbound_execution_graph_record(g).record_id,
        rank_device_assignments=(RankDeviceAssignment(0, "gpu-0"),),
        selected_device_models=(
            SelectedDeviceModel("gpu-0", model.device_model_id, model_sha, sig_sha),
        ),
    )
    bset = OperationServiceResolver.resolve(g, None, ctx, store=store)
    snap_before = rt_atomic.device_snapshots

    def broken_dispatch(requests, common_start_ps, snapshot):
        good = BatchKernelService.dispatch_batch(svc, requests, common_start_ps, snapshot)
        return replace(
            good,
            device_accounting=replace(
                good.device_accounting,
                released_reservations=(999, 0, 0, 0),
            ),
        )

    monkeypatch.setattr(svc, "dispatch_batch", broken_dispatch)
    with pytest.raises(ValueError, match="conserve"):
        rt_atomic.execute(g, resolved_operation_bindings=bset)
    assert rt_atomic.last_report is None
    assert rt_atomic.last_batch_service_results == ()
    assert rt_atomic.device_snapshots == snap_before


def test_candidate_model_rejected_by_default_and_off_path_identical(
    tmp_path: Path,
) -> None:
    store = ObjectStore(tmp_path / "store")
    sig_sha, _, _, cand_sha, cand_model, _ = _build_fixture(
        store,
        status=DeviceModelAcceptanceStatus.CANDIDATE,
    )
    cfg = SerialStepLowererConfig(_dims(), (0,), provider=_FixedProvider())
    with pytest.raises(ValueError, match="allow_candidate_models=True"):
        DeviceRuntimeStepSink(
            cfg,
            device_service_config=CompactDeviceServiceConfig(
                store=store,
                rank_device_assignments=(RankDeviceAssignment(0, "gpu-0"),),
                selected_device_models=(
                    SelectedDeviceModel(
                        "gpu-0",
                        cand_model.device_model_id,
                        cand_sha,
                        sig_sha,
                    ),
                ),
            ),
        )

    sink_cand = DeviceRuntimeStepSink(
        cfg,
        device_service_config=CompactDeviceServiceConfig(
            store=store,
            rank_device_assignments=(RankDeviceAssignment(0, "gpu-0"),),
            selected_device_models=(
                SelectedDeviceModel(
                    "gpu-0",
                    cand_model.device_model_id,
                    cand_sha,
                    sig_sha,
                ),
            ),
            allow_candidate_models=True,
        ),
    )
    clock_c = VirtualClock()
    sink_cand.bind_clock(clock_c)
    sink_cand(
        StepRecord(
            0,
            0,
            (
                ScheduledRequest(
                    "req-0",
                    RequestPhase.PREFILL,
                    num_new_tokens=64,
                    context_length=64,
                ),
            ),
        ),
        None,
    )
    assert sink_cand.outcomes[0].provenance is not None
    assert (
        sink_cand.outcomes[0].provenance.device_models[0].acceptance_status.value
        == "candidate"
    )

    # Scalar off-path byte identity across fresh sinks
    c1, c2 = VirtualClock(), VirtualClock()
    s1, s2 = DeviceRuntimeStepSink(cfg), DeviceRuntimeStepSink(cfg)
    s1.bind_clock(c1)
    s2.bind_clock(c2)
    step = StepRecord(
        0,
        0,
        (
            ScheduledRequest(
                "req-0",
                RequestPhase.PREFILL,
                num_new_tokens=64,
                context_length=64,
            ),
        ),
    )
    assert step_result_to_json(s1(step, None)) == step_result_to_json(s2(step, None))
