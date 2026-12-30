"""Run the frozen CORE-12 IncrementalDeviceService study."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import inspect
import itertools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = STUDY_DIR.parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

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
    CtaTrace,
    DeviceServiceSnapshot,
    DurationEstimate,
    Feasibility,
    IncrementalDeviceService,
    IncrementalDeviceServiceTransaction,
    KernelLaunch,
    ModelDims,
    PipelineKind,
    ResolvedDeviceServiceRequest,
    SassInstruction,
    SassWarpTrace,
    ServiceFactEvent,
    ServiceReleaseMode,
    SmSchedulerModel,
    WorkFinishedEvent,
    a100_sxm_80gb_seed_profile,
)
from simllm.compute.device_model import (
    SIGNED_128_MAX,
    SIGNED_128_MIN,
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
    StrictPriorityArbitrationPolicy,
    VirtualClock,
    WeightedRoundRobinArbitrationPolicy,
    execution_result_to_json,
    step_result_to_json,
)

EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
FREEZE_COMMIT = "12f736c534f18c4d8c09d2e22fb0baf09c5b6016"
EXPECTATIONS_LF_SHA256 = (
    "924a40fcb4cbe244e0f2d281504205412b0f0526ef881907dd0db273ffc292bb"
)
PARENT_ANCHOR_COMMIT = "807b91c18e677a961630025a0cb31510c5585118"
EVIDENCE_CLASS = "DECLARED_SYNTHETIC"


class _FixedLayerProvider(ComputeProvider):
    precision_compute_level = "fixed"

    def estimate(self, kernel: Any, gpu: Any) -> DurationEstimate:
        tokens = dict(kernel.config)["new_tokens"]
        return DurationEstimate(
            duration_ps={
                1: 3_000_000,
                32: 5_000_000,
                64: 8_000_000,
                128: 14_000_000,
            }[tokens],
            bound="compute" if tokens > 1 else "memory",
        )


def _lf_sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=REPOSITORY_ROOT,
        text=True,
    ).strip()


def _git_blob(commit: str, rel_path: str) -> bytes:
    return subprocess.check_output(
        ["git", "show", f"{commit}:{rel_path}"],
        cwd=REPOSITORY_ROOT,
    )


def _is_ancestor(commit: str) -> bool:
    return (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
            cwd=REPOSITORY_ROOT,
            check=False,
        ).returncode
        == 0
    )


def _is_clean_tracked_worktree() -> bool:
    out = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=REPOSITORY_ROOT,
        text=True,
    )
    return not out.strip()


def _study_dims() -> ModelDims:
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


def _load_mixed_makespan_trace_module() -> Any:
    path = REPOSITORY_ROOT / "examples" / "mixed_makespan_v1" / "run_study.py"
    spec = importlib.util.spec_from_file_location("mixed_makespan_v1_trace_ref", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_canonical_step_fixture(store: ObjectStore) -> dict[str, Any]:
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
    selector_sha = store.write(selector.to_obj()).record_id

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
    entries_spec = tuple(sorted(entries_spec, key=lambda item: item[0]))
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
        acceptance_status=DeviceModelAcceptanceStatus.VALIDATED,
        target_basis=DeviceModelTargetBasis.TARGET_SILICON,
        device_identity_sha256="4" * 64,
        operating_envelope_sha256=envelope_sha,
        support_envelope_sha256="3" * 64,
        evidence_manifest_sha256="5" * 64,
        fit_sha256="6" * 64,
        expectations_commit=PARENT_ANCHOR_COMMIT,
        dispatch_signature_sha256s=(sig_sha,),
        shape_schemas=(
            ShapeSchema("step-tokens-v1", (ShapeAxis("new_tokens", "tokens", 1, 4096),)),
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
        model_limits=DeviceModelLimits(2, 2, 4, 8, 4, 16),
    )
    model_sha = store.write(model.to_obj()).record_id
    return {
        "sig_sha": sig_sha,
        "reg_sha": reg_sha,
        "model_sha": model_sha,
        "model": model,
    }


def _build_incremental_mech_fixture(store: ObjectStore) -> dict[str, Any]:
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
        implementation_id="impl-core12-mech-v1",
        vendor_id="nvidia",
        device_isa="sm_90a",
        module_sha256="b" * 64,
        function_sha256=None,
        function_symbol="simllm_core12_mech_kernel",
        backend_id="cublaslt",
        algorithm_id="mech-v1",
        launch_formula_id="mech-1d-v1",
    )
    selector = ImplementationSelector(
        selector_id="core12-mech-selector-v1",
        device_kind_id="nvidia-gh200-sm90a",
        rules=(
            ImplementationSelectorRule(
                rule_id="rule-mech",
                kernel="mech_kernel",
                match_traits=(),
                semantic_key="compute:mech_kernel",
                shape_schema_id="mech-id-v1",
                shape_config_keys=("variant_id",),
                implementation_ref=impl_ref,
            ),
        ),
    )
    selector_sha = store.write(selector.to_obj()).record_id

    envelope_sha = store.write(
        {
            "schema": "simllm-operating-envelope-v1",
            "device_kind_id": "nvidia-gh200-sm90a",
            "envelope_id": "gh200-1ghz-mech",
            "sm_clock_hz": 1_000_000_000,
            "hbm_clock_hz": 1_000_000_000,
        }
    ).record_id

    # 1 GHz sm-clock with rate 1000 -> 1 unit/ps; hbm-bytes rate 1 -> 1 unit/ps; sm-ctas cap 100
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
        # Trace parity entries (1 GHz = 1000 ps/cycle):
        ("trace-comp-half", 1, (ServiceEpochDefinition(vec(0, 0, 60, 14_000), None),), 14_000),
        ("trace-mem-half", 2, (ServiceEpochDefinition(vec(0, 229_000, 60, 0), None),), 229_000),
        ("trace-mem-zero", 3, (ServiceEpochDefinition(vec(0, 132_000, 40, 0), None),), 132_000),
        ("trace-comp-zero", 4, (ServiceEpochDefinition(vec(0, 0, 40, 7_000), None),), 7_000),
        # Mechanism entries:
        ("mech-comp-4ms-40cta", 5, (ServiceEpochDefinition(vec(0, 0, 40, 4_000_000), None),), 4_000_000),
        ("mech-comp-2ms-40cta", 6, (ServiceEpochDefinition(vec(0, 0, 40, 2_000_000), None),), 2_000_000),
        ("mech-hbm-2ms-40cta", 7, (ServiceEpochDefinition(vec(0, 2_000_000, 40, 0), None),), 2_000_000),
        ("mech-hbm-1500us-40cta", 8, (ServiceEpochDefinition(vec(0, 1_500_000, 40, 0), None),), 1_500_000),
        ("mech-comp-2ms-64cta", 9, (ServiceEpochDefinition(vec(1, 0, 64, 2_000_000), None),), 2_000_000),
        (
            "mech-2ep-ext-64cta",
            10,
            (
                ServiceEpochDefinition(vec(1, 0, 64, 1_000_000), None),
                ServiceEpochDefinition(vec(1, 1_500_000, 48, 0), None),
            ),
            2_500_000,
        ),
        ("mech-zero-drain-50cta", 11, (ServiceEpochDefinition(vec(0, 0, 50, 0), 0),), 0),
        # CTA sweep entries (4ms compute and 2ms HBM across {25, 50, 51, 100} CTAs):
        ("sweep-comp-25cta", 12, (ServiceEpochDefinition(vec(0, 0, 25, 4_000_000), None),), 4_000_000),
        ("sweep-hbm-25cta", 13, (ServiceEpochDefinition(vec(0, 2_000_000, 25, 0), None),), 2_000_000),
        ("sweep-comp-50cta", 14, (ServiceEpochDefinition(vec(0, 0, 50, 4_000_000), None),), 4_000_000),
        ("sweep-hbm-50cta", 15, (ServiceEpochDefinition(vec(0, 2_000_000, 50, 0), None),), 2_000_000),
        ("sweep-comp-51cta", 16, (ServiceEpochDefinition(vec(0, 0, 51, 4_000_000), None),), 4_000_000),
        ("sweep-hbm-51cta", 17, (ServiceEpochDefinition(vec(0, 2_000_000, 51, 0), None),), 2_000_000),
        ("sweep-comp-100cta", 18, (ServiceEpochDefinition(vec(0, 0, 100, 4_000_000), None),), 4_000_000),
        ("sweep-hbm-100cta", 19, (ServiceEpochDefinition(vec(0, 2_000_000, 100, 0), None),), 2_000_000),
    )
    entries_spec = tuple(sorted(entries_spec, key=lambda item: item[0]))
    svc_entries = tuple(
        DeviceServiceEntryRecord(
            service_entry_id=eid,
            entry=DeviceServiceEntry(
                implementation_id=impl_ref.implementation_id,
                shape_vector=ShapeVector("mech-id-v1", (vid,)),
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
        expectations_commit=PARENT_ANCHOR_COMMIT,
        dispatch_signature_sha256s=(sig_sha,),
        shape_schemas=(
            ShapeSchema("mech-id-v1", (ShapeAxis("variant_id", "id", 1, 64),)),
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
        model_limits=DeviceModelLimits(2, 2, 4, 32, 4, 16),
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
        "reg": reg,
        "envelope_sha": envelope_sha,
        "impl_ref": impl_ref,
    }


def _build_over_capacity_entry_service(base_fx: dict[str, Any]) -> IncrementalDeviceService:
    """Build an IncrementalDeviceService whose model has a 120-CTA (>100) entry for R4/R5."""
    reg: DeviceResourceRegistry = base_fx["reg"]
    reg_sha: str = base_fx["reg_sha"]
    impl_ref: BinaryImplementationRef = base_fx["impl_ref"]
    envelope_sha: str = base_fx["envelope_sha"]
    sig_sha: str = base_fx["sig_sha"]
    selector_sha: str = base_fx["selector_sha"]

    over_vec = DeviceResourceVector(
        registry_sha256=reg_sha,
        device_kind_id="nvidia-gh200-sm90a",
        values=(0, 0, 120, 1_000_000),
        known=(True, True, True, True),
    )
    model = DeviceModel(
        device_model_id="gh200-overcap-v1",
        device_kind_id="nvidia-gh200-sm90a",
        acceptance_status=DeviceModelAcceptanceStatus.VALIDATED,
        target_basis=DeviceModelTargetBasis.TARGET_SILICON,
        device_identity_sha256="4" * 64,
        operating_envelope_sha256=envelope_sha,
        support_envelope_sha256="3" * 64,
        evidence_manifest_sha256="5" * 64,
        fit_sha256="6" * 64,
        expectations_commit=PARENT_ANCHOR_COMMIT,
        dispatch_signature_sha256s=(sig_sha,),
        shape_schemas=(
            ShapeSchema("mech-id-v1", (ShapeAxis("variant_id", "id", 1, 64),)),
        ),
        implementation_selector_sha256=selector_sha,
        collective_stage_selector_sha256=None,
        resource_registry=reg,
        interaction_contract=ResourceInteractionContract("independent-resource-v1", ()),
        host_initiation_profile_sha256=None,
        service_entries=(
            DeviceServiceEntryRecord(
                service_entry_id="entry-over-120cta",
                entry=DeviceServiceEntry(
                    implementation_id=impl_ref.implementation_id,
                    shape_vector=ShapeVector("mech-id-v1", (1,)),
                    epochs=(ServiceEpochDefinition(over_vec, None),),
                ),
            ),
        ),
        service_entry_evidence=(
            ServiceEntryEvidence(
                service_entry_id="entry-over-120cta",
                source_selection=ServiceEntrySourceSelection.SILICON,
                source_record_sha256s=("1" * 64,),
                residual_record_sha256="2" * 64,
                support_envelope_sha256="3" * 64,
                operating_envelope_sha256=envelope_sha,
                isolated_duration_ps=1_000_000,
                uncertainty_bound=ExactRate(0, 1),
            ),
        ),
        scalar_profile_table_sha256=None,
        gpu_spec_sha256=None,
        gpu_architecture_profile_sha256=None,
        gpu_device_config_sha256=None,
        validation_record_sha256="7" * 64,
        validation_summary_sha256="8" * 64,
        acceptance_bars_sha256="9" * 64,
        model_limits=DeviceModelLimits(2, 2, 4, 8, 4, 16),
    )
    return IncrementalDeviceService(
        model,
        device_model_sha256="c" * 64,
        registry_sha256=reg_sha,
        clock_domains_hz={"sm-clock": 1_000_000_000},
    )


def _run_two_stream_graph(
    runtime: CoarseDeviceRuntime,
    *,
    execution_id: str,
    entry_s0: str,
    entry_s1: str,
    offset_ps: int,
    s0_hbm: int = 0,
    s1_hbm: int = 0,
) -> dict[str, int]:
    graph = ExecutionGraph(
        execution_id=execution_id,
        step_index=0,
        released_at_ps=0,
        operations=(
            ExecutionOperation(
                operation_id="s0",
                rank=0,
                logical_queue="cuda:0:stream-0",
                not_before_ps=0,
                work=ComputeWork(
                    kernel="mech_kernel",
                    flops=1_000 if s0_hbm == 0 else 0,
                    hbm_bytes=s0_hbm,
                ),
            ),
            ExecutionOperation(
                operation_id="s1",
                rank=0,
                logical_queue="cuda:0:stream-1",
                not_before_ps=offset_ps,
                work=ComputeWork(
                    kernel="mech_kernel",
                    flops=1_000 if s1_hbm == 0 else 0,
                    hbm_bytes=s1_hbm,
                ),
            ),
        ),
    )
    res = runtime.execute(
        graph,
        resolved_operation_bindings={"s0": entry_s0, "s1": entry_s1},
    )
    assert runtime.last_report is not None
    gpu_visits = {
        v.operation_id: v
        for v in runtime.last_report.visits
        if v.resource.resource_id.endswith(":work")
    }
    return {
        "offset_ps": offset_ps,
        "s0_started_ps": gpu_visits["s0"].started_at_ps,
        "s0_completed_ps": gpu_visits["s0"].completed_at_ps,
        "s1_started_ps": gpu_visits["s1"].started_at_ps,
        "s1_completed_ps": gpu_visits["s1"].completed_at_ps,
        "s1_queue_ps": gpu_visits["s1"].queue_wait_ps,
        "makespan_ps": res.completed_at_ps,
    }


def _evaluate_study(output_dir: Path) -> dict[str, Any]:
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    store_dir = output_dir / "scratch_store"
    store_dir.mkdir(parents=True, exist_ok=True)
    store = ObjectStore(store_dir)
    step_fx = _build_canonical_step_fixture(store)
    mech_fx = _build_incremental_mech_fixture(store)
    inc_svc: IncrementalDeviceService = mech_fx["inc_svc"]
    batch_svc: BatchKernelService = mech_fx["batch_svc"]

    # ---- Fatal Guards G1..G6 ----
    head_commit = _git_head()
    ancestor_ok = _is_ancestor(FREEZE_COMMIT)
    frozen_digest = _lf_sha256_bytes(
        _git_blob(FREEZE_COMMIT, "examples/incremental_device_service_v1/expectations.json")
    )
    worktree_digest = _lf_sha256_bytes(EXPECTATIONS_PATH.read_bytes())
    clean_ok = _is_clean_tracked_worktree()
    g1_pass = (
        ancestor_ok
        and frozen_digest == EXPECTATIONS_LF_SHA256
        and worktree_digest == EXPECTATIONS_LF_SHA256
        and clean_ok
    )

    # G2: Scalar off-path, legacy SmSchedulerModel, and COMP-25 BatchKernelService parity
    cfg_tp1 = SerialStepLowererConfig(
        dims=_study_dims(),
        tp_ranks=(0,),
        provider=_FixedLayerProvider(),
    )
    clock_scalar = VirtualClock()
    sink_scalar = DeviceRuntimeStepSink(cfg_tp1)
    sink_scalar.bind_clock(clock_scalar)
    scalar_res = sink_scalar(
        StepRecord(
            step_index=0,
            scheduled=(
                ScheduledRequest(
                    "req-scalar",
                    RequestPhase.PREFILL,
                    num_new_tokens=64,
                    context_length=64,
                ),
            ),
            virtual_time_ps=0,
        ),
        None,
    )
    scalar_json = step_result_to_json(scalar_res)

    arch = a100_sxm_80gb_seed_profile()
    alu_op = arch.pipeline(PipelineKind.ALU).opcodes[0]
    sm_model = SmSchedulerModel(arch)
    launch = KernelLaunch(
        implementation_id="legacy-trace-k0",
        trace_id="trace-0",
        grid_blocks=4,
        threads_per_block=32,
        registers_per_thread=32,
        static_shared_memory_bytes=0,
        dynamic_shared_memory_bytes=0,
        cta_traces=(
            CtaTrace(
                trace_class_id="cta-0",
                block_ids=(0, 1, 2, 3),
                warp_traces=(
                    SassWarpTrace(
                        warp_id=0,
                        instructions=(
                            SassInstruction(opcode=alu_op, pipeline=PipelineKind.ALU),
                        ),
                    ),
                ),
            ),
        ),
    )
    rt_legacy = CoarseDeviceRuntime(
        kernel_services={0: sm_model},
        kernel_launches={"legacy-trace-k0": launch},
    )
    res_legacy = rt_legacy.execute(
        ExecutionGraph(
            execution_id="legacy-sm-0",
            step_index=0,
            released_at_ps=0,
            operations=(
                ExecutionOperation(
                    operation_id="leg-op-0",
                    rank=0,
                    logical_queue="cuda:0:stream-0",
                    work=ComputeWork(kernel="legacy-trace-k0", flops=128, hbm_bytes=0),
                ),
            ),
        )
    )
    legacy_json = execution_result_to_json(res_legacy)

    def _run_step_sink_cell(mode: str, tp_ranks: tuple[int, ...], prefill_tokens: int) -> dict[str, Any]:
        cfg = SerialStepLowererConfig(
            dims=_study_dims(),
            tp_ranks=tp_ranks,
            provider=_FixedLayerProvider(),
        )
        assignments = tuple(
            RankDeviceAssignment(r, f"node-0:gpu-{r}") for r in tp_ranks
        )
        models = tuple(
            SelectedDeviceModel(
                device_instance_id=f"node-0:gpu-{r}",
                device_model_id="gh200-step-validated-v1",
                device_model_sha256=step_fx["model_sha"],
                dispatch_signature_sha256=step_fx["sig_sha"],
            )
            for r in tp_ranks
        )
        svc_cfg = CompactDeviceServiceConfig(
            store=store,
            rank_device_assignments=assignments,
            selected_device_models=models,
            execution_mode=mode,
        )
        clock = VirtualClock()
        sink = DeviceRuntimeStepSink(cfg, device_service_config=svc_cfg)
        sink.bind_clock(clock)
        def _step_wire(res_obj: Any) -> dict[str, Any]:
            pub = sink.outcomes[-1].published_batch
            if pub is not None:
                return pub.step_result_v3_json
            return step_result_to_json(res_obj)

        prefill_res = sink(
            StepRecord(
                step_index=0,
                scheduled=(
                    ScheduledRequest(
                        "req-0",
                        RequestPhase.PREFILL,
                        num_new_tokens=prefill_tokens,
                        context_length=prefill_tokens,
                    ),
                ),
                virtual_time_ps=clock.now_ps,
            ),
            None,
        )
        prefill_wire = _step_wire(prefill_res)
        decode_jsons = []
        tpot_ps_list = []
        for step_idx in (1, 2, 3):
            dec_res = sink(
                StepRecord(
                    step_index=step_idx,
                    scheduled=(
                        ScheduledRequest(
                            "req-0",
                            RequestPhase.DECODE,
                            num_new_tokens=1,
                            context_length=prefill_tokens + step_idx,
                        ),
                    ),
                    virtual_time_ps=clock.now_ps,
                ),
                None,
            )
            decode_jsons.append(_step_wire(dec_res))
            if (
                dec_res.request_metrics
                and dec_res.request_metrics[0].tpot_ps is not None
            ):
                tpot_ps_list.append(int(dec_res.request_metrics[0].tpot_ps))
        return {
            "ttft_ps": prefill_res.request_metrics[0].ttft_ps,
            "tpot_ps": tpot_ps_list,
            "prefill_json": prefill_wire,
            "decode_jsons": decode_jsons,
        }

    batch_64_tp1 = _run_step_sink_cell("batch", (0,), 64)
    g2_pass = (
        scalar_res.step_latency_ps == 8_000_000
        and isinstance(scalar_json, dict)
        and legacy_json["completed_at_ps"] > 0
        and batch_64_tp1["ttft_ps"] == 10_400_000
        and batch_64_tp1["tpot_ps"] == [3_700_000, 3_700_000, 3_700_000]
    )

    # G3: Contract signature & event ordering
    sig_begin = inspect.signature(inc_svc.begin)
    wf_fields = tuple(f.name for f in dataclasses.fields(WorkFinishedEvent))
    sf_fields = tuple(f.name for f in dataclasses.fields(ServiceFactEvent))
    tx_tie = inc_svc.begin(inc_svc.initial_snapshot("node-0:gpu-0"))
    tx_tie.dispatch_granted(
        ResolvedDeviceServiceRequest(
            "tie-ext",
            "mech-comp-2ms-40cta",
            ServiceReleaseMode.EXTERNAL_FRONTIER,
        ),
        0,
        0,
    )
    tx_tie.dispatch_granted(
        ResolvedDeviceServiceRequest(
            "tie-ord",
            "mech-hbm-2ms-40cta",
            ServiceReleaseMode.WORK_FINISH,
        ),
        1,
        0,
    )
    evs_tie = tx_tie.advance(2_000_000)
    g3_pass = (
        tuple(sig_begin.parameters) == ("snapshot",)
        and wf_fields == ("kind", "subject_key", "epoch_index", "at_ps")
        and sf_fields == ("kind", "fact")
        and len(evs_tie) == 2
        and isinstance(evs_tie[0], WorkFinishedEvent)
        and isinstance(evs_tie[1], ServiceFactEvent)
    )
    tx_tie.abort()

    # ---- Exact Oracles E1..E6 ----
    # E1: 11 two-stream 1 GHz trace cells cross-checked against SmSchedulerModel & expectations.json
    trace_mod = _load_mixed_makespan_trace_module()
    sm_trace_model = SmSchedulerModel(
        trace_mod.architecture(
            scheduler_count_per_sm=4,
            load_store_issue_width_per_sm=4,
        )
    )
    half_shared = trace_mod.SHARED_PER_SM // 2
    iso_comp_half_ps = (
        sm_trace_model.estimate(trace_mod.compute_launch(shared_bytes=half_shared)).duration_cycles
        * 1_000
    )
    iso_mem_half_ps = (
        sm_trace_model.estimate(trace_mod.memory_launch(shared_bytes=half_shared)).duration_cycles
        * 1_000
    )
    iso_mem_zero_ps = (
        sm_trace_model.estimate(trace_mod.memory_launch()).duration_cycles * 1_000
    )
    iso_comp_zero_ps = (
        sm_trace_model.estimate(trace_mod.compute_launch()).duration_cycles * 1_000
    )
    assert (iso_comp_half_ps, iso_mem_half_ps, iso_mem_zero_ps, iso_comp_zero_ps) == (
        14_000,
        229_000,
        132_000,
        7_000,
    )

    e1_half_rows = []
    for exp_row in expectations["multi_stream_trace_fixture"][
        "residency_half_comp_then_mem"
    ]:
        off = exp_row["offset_ps"]
        rt_inc = CoarseDeviceRuntime(incremental_device_services={0: inc_svc})
        got = _run_two_stream_graph(
            rt_inc,
            execution_id=f"e1-half-{off}",
            entry_s0="trace-comp-half",
            entry_s1="trace-mem-half",
            offset_ps=off,
            s0_hbm=0,
            s1_hbm=1_000,
        )
        got["evidence_class"] = EVIDENCE_CLASS
        e1_half_rows.append(got)

    e1_backfill_rows = []
    for exp_row in expectations["multi_stream_trace_fixture"][
        "backfill_zero_mem_then_comp"
    ]:
        off = exp_row["offset_ps"]
        rt_inc = CoarseDeviceRuntime(incremental_device_services={0: inc_svc})
        got_inc = _run_two_stream_graph(
            rt_inc,
            execution_id=f"e1-bf-inc-{off}",
            entry_s0="trace-mem-zero",
            entry_s1="trace-comp-zero",
            offset_ps=off,
            s0_hbm=1_000,
            s1_hbm=0,
        )
        rt_bat = CoarseDeviceRuntime(batch_kernel_services={0: batch_svc})
        got_bat = _run_two_stream_graph(
            rt_bat,
            execution_id=f"e1-bf-bat-{off}",
            entry_s0="trace-mem-zero",
            entry_s1="trace-comp-zero",
            offset_ps=off,
            s0_hbm=1_000,
            s1_hbm=0,
        )
        got_inc["batch_comparator_s1_completed_ps"] = got_bat["s1_completed_ps"]
        got_inc["batch_comparator_makespan_ps"] = got_bat["makespan_ps"]
        got_inc["evidence_class"] = EVIDENCE_CLASS
        e1_backfill_rows.append(got_inc)

    e1_pass = all(
        {k: v for k, v in got.items() if k != "evidence_class"} == exp
        for got, exp in zip(
            e1_half_rows,
            expectations["multi_stream_trace_fixture"]["residency_half_comp_then_mem"],
            strict=True,
        )
    ) and all(
        {k: v for k, v in got.items() if k != "evidence_class"} == exp
        for got, exp in zip(
            e1_backfill_rows,
            expectations["multi_stream_trace_fixture"]["backfill_zero_mem_then_comp"],
            strict=True,
        )
    )

    # E2: All 6 COMP-25 single-request cells + simultaneous offset=0 co-runnable tuples
    e2_cells = []
    e2_all_match = True
    for tp_ranks in ((0,), (0, 1)):
        for tok in (32, 64, 128):
            b_cell = _run_step_sink_cell("batch", tp_ranks, tok)
            i_cell = _run_step_sink_cell("incremental", tp_ranks, tok)
            matched = b_cell == i_cell
            e2_all_match = e2_all_match and matched
            e2_cells.append(
                {
                    "tp_width": len(tp_ranks),
                    "prefill_tokens": tok,
                    "ttft_ps": i_cell["ttft_ps"],
                    "tpot_ps": i_cell["tpot_ps"],
                    "matched_batch_bytes_and_timestamps": matched,
                    "evidence_class": EVIDENCE_CLASS,
                }
            )

    simul_reqs = (
        ResolvedDeviceServiceRequest("sim-a", "mech-comp-4ms-40cta"),
        ResolvedDeviceServiceRequest("sim-b", "mech-hbm-2ms-40cta"),
    )
    b_sim = batch_svc.dispatch_batch(
        simul_reqs,
        0,
        batch_svc.initial_snapshot("node-0:gpu-0"),
    )
    tx_sim = inc_svc.begin(inc_svc.initial_snapshot("node-0:gpu-0"))
    tx_sim.dispatch_granted(simul_reqs[0], 0, 0)
    tx_sim.dispatch_granted(simul_reqs[1], 1, 0)
    evs_sim = tx_sim.advance(4_000_000)
    inc_facts_by_subj = {
        ev.fact.subject_key: ev.fact
        for ev in evs_sim
        if isinstance(ev, ServiceFactEvent)
    }
    ordered_inc_facts = (inc_facts_by_subj["sim-a"], inc_facts_by_subj["sim-b"])
    inc_sim_acc = tx_sim.accounting()
    tx_sim.prepare()
    inc_sim_snap = tx_sim.commit()
    e2_pass = (
        e2_all_match
        and ordered_inc_facts == b_sim.service_facts
        and inc_sim_acc == b_sim.device_accounting
        and inc_sim_snap == b_sim.next_snapshot
    )

    # E3: Mid-epoch same-axis sharing and resumable snapshot continuity
    tx_e3 = inc_svc.begin(inc_svc.initial_snapshot("node-0:gpu-0"))
    tx_e3.dispatch_granted(
        ResolvedDeviceServiceRequest("s0", "mech-comp-4ms-40cta"), 0, 0
    )
    tx_e3.advance(1_000_000)
    tx_e3.dispatch_granted(
        ResolvedDeviceServiceRequest("s1", "mech-comp-2ms-40cta"), 1, 1_000_000
    )
    tx_e3.advance(2_500_000)
    snap_e3 = tx_e3.checkpoint_snapshot()
    evs_e3_direct = tx_e3.advance(6_000_000)
    acc_e3_direct = tx_e3.accounting()
    tx_e3.prepare()
    tx_e3.commit()

    tx_e3_resume = inc_svc.begin(snap_e3)
    evs_e3_resume = tx_e3_resume.advance(6_000_000)
    acc_e3_resume = tx_e3_resume.accounting()
    tx_e3_resume.prepare()
    tx_e3_resume.commit()
    direct_completions = {
        ev.fact.subject_key: ev.fact.completed_at
        for ev in evs_e3_direct
        if isinstance(ev, ServiceFactEvent)
    }
    e3_pass = (
        direct_completions == {"s0": 6_000_000, "s1": 5_000_000}
        and evs_e3_resume == evs_e3_direct
        and acc_e3_resume == acc_e3_direct
    )

    # E4: External-frontier lease retention and release_held
    tx_e4 = inc_svc.begin(inc_svc.initial_snapshot("node-0:gpu-0"))
    tx_e4.dispatch_granted(
        ResolvedDeviceServiceRequest(
            "ext-stage",
            "mech-2ep-ext-64cta",
            ServiceReleaseMode.EXTERNAL_FRONTIER,
        ),
        0,
        0,
    )
    evs_e4_1m = tx_e4.advance(1_000_000)
    evs_e4_25m = tx_e4.advance(2_500_000)
    peek_while_held = tx_e4.peek_next_event_ps()
    nb_req = ResolvedDeviceServiceRequest("nb-64", "mech-comp-2ms-64cta")
    blocked_while_held = not tx_e4.admissible(nb_req, 2_500_000).feasible
    tx_e4.advance(4_000_000)
    rel_fact_e4 = tx_e4.release_held("ext-stage", 4_000_000)
    held_ps_after_rel = tx_e4.accounting().held_reservation_ps[2]
    admissible_after_rel = tx_e4.admissible(nb_req, 4_000_000).feasible
    tx_e4.dispatch_granted(nb_req, 1, 4_000_000)
    evs_e4_nb = tx_e4.advance(6_000_000)
    tx_e4.prepare()
    tx_e4.commit()
    e4_pass = (
        len(evs_e4_1m) == 1
        and isinstance(evs_e4_1m[0], ServiceFactEvent)
        and evs_e4_25m
        == (
            WorkFinishedEvent(
                subject_key="ext-stage", epoch_index=1, at_ps=2_500_000
            ),
        )
        and peek_while_held is None
        and blocked_while_held
        and rel_fact_e4.work_finished_at == 2_500_000
        and rel_fact_e4.finished_at == 4_000_000
        and rel_fact_e4.completed_at == 4_000_000
        and held_ps_after_rel == 256_000_000
        and admissible_after_rel
        and len(evs_e4_nb) == 1
        and isinstance(evs_e4_nb[0], ServiceFactEvent)
        and evs_e4_nb[0].fact.started_at == 4_000_000
        and evs_e4_nb[0].fact.completed_at == 6_000_000
    )

    # E5 & E6: Equal-time completion before arbitration + separate async ControlWork quiescence + adoption trace
    adoption_trace: list[str] = []
    wrr_e5 = WeightedRoundRobinArbitrationPolicy({1: 2, 2: 1})
    rt_e5 = CoarseDeviceRuntime(
        arbitration_policy=wrr_e5,
        incremental_device_services={0: inc_svc},
        adoption_observer=adoption_trace.append,
    )
    bk_e5 = RequestBookkeeper()
    res_e5 = rt_e5.execute(
        ExecutionGraph(
            execution_id="e5-quiescence",
            step_index=0,
            released_at_ps=0,
            operations=(
                ExecutionOperation(
                    operation_id="pred-64",
                    rank=0,
                    logical_queue="cuda:0:stream-0",
                    priority=1,
                    work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
                ),
                ExecutionOperation(
                    operation_id="async-ctrl",
                    rank=0,
                    logical_queue="cuda:0:control",
                    priority=1,
                    work=ControlWork(
                        message="bg-sync",
                        destination_ranks=(8,),
                        payload_bytes=450_000,
                        mode=ControlMode.ASYNCHRONOUS,
                    ),
                ),
                ExecutionOperation(
                    operation_id="succ-64",
                    rank=0,
                    logical_queue="cuda:0:stream-1",
                    priority=2,
                    not_before_ps=2_000_000,
                    work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
                ),
            ),
            completion_operation_ids=("pred-64", "succ-64"),
        ),
        resolved_operation_bindings={
            "pred-64": "mech-comp-2ms-64cta",
            "succ-64": "mech-comp-2ms-64cta",
        },
        bookkeeping=bk_e5,
        on_event=lambda ev: adoption_trace.append(f"callback:{ev.operation_id}"),
    )
    assert rt_e5.last_report is not None
    succ_visit = next(
        v
        for v in rt_e5.last_report.visits
        if v.operation_id == "succ-64" and v.resource.resource_id.endswith(":work")
    )
    e5_pass = (
        succ_visit.started_at_ps == 2_000_000
        and succ_visit.completed_at_ps == 4_000_000
        and res_e5.completed_at_ps == 4_000_000
        and res_e5.quiesced_at_ps == 9_000_000
    )
    expected_9_steps = [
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
    e6_pass = adoption_trace[:9] == expected_9_steps and all(
        item.startswith("callback:") for item in adoption_trace[9:]
    )

    # Zero-duration equal-time fixed-point check for G5 + 128-bit bounds
    rt_zero = CoarseDeviceRuntime(incremental_device_services={0: inc_svc})
    res_zero = rt_zero.execute(
        ExecutionGraph(
            execution_id="g5-zero-drain",
            step_index=0,
            released_at_ps=500,
            operations=(
                ExecutionOperation(
                    operation_id="z0",
                    rank=0,
                    logical_queue="cuda:0:stream-0",
                    work=ComputeWork(kernel="mech_kernel", flops=1, hbm_bytes=0),
                ),
                ExecutionOperation(
                    operation_id="z1",
                    rank=0,
                    logical_queue="cuda:0:stream-0",
                    depends_on=("z0",),
                    work=ComputeWork(kernel="mech_kernel", flops=1, hbm_bytes=0),
                ),
                ExecutionOperation(
                    operation_id="z2",
                    rank=0,
                    logical_queue="cuda:0:stream-0",
                    depends_on=("z1",),
                    work=ComputeWork(kernel="mech_kernel", flops=1, hbm_bytes=0),
                ),
            ),
        ),
        resolved_operation_bindings={
            "z0": "mech-zero-drain-50cta",
            "z1": "mech-zero-drain-50cta",
            "z2": "mech-zero-drain-50cta",
        },
    )
    acc_e5 = rt_e5.last_incremental_accountings[0]
    g5_pass = (
        res_zero.completed_at_ps == 500
        and acc_e5.admitted_throughput == acc_e5.served_throughput
        and acc_e5.acquired_reservations == acc_e5.released_reservations
        and all(
            SIGNED_128_MIN <= r.numerator <= SIGNED_128_MAX
            and SIGNED_128_MIN <= r.denominator <= SIGNED_128_MAX
            for r in (*acc_e5.admitted_throughput, *acc_e5.served_throughput)
        )
    )

    # ---- Behavioral Laws B1..B6 ----
    # B1: Later-arrival offset sweep {0, 500k, 1M, 2M, 3M, 4M, 5M} ps
    b1_deltas = (0, 500_000, 1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000)
    b1_rows = []
    b1_pass = True
    for delta in b1_deltas:
        rt_i = CoarseDeviceRuntime(incremental_device_services={0: inc_svc})
        row_i = _run_two_stream_graph(
            rt_i,
            execution_id=f"b1-inc-{delta}",
            entry_s0="mech-comp-4ms-40cta",
            entry_s1="mech-hbm-2ms-40cta",
            offset_ps=delta,
            s0_hbm=0,
            s1_hbm=1_000,
        )
        rt_b = CoarseDeviceRuntime(batch_kernel_services={0: batch_svc})
        row_b = _run_two_stream_graph(
            rt_b,
            execution_id=f"b1-bat-{delta}",
            entry_s0="mech-comp-4ms-40cta",
            entry_s1="mech-hbm-2ms-40cta",
            offset_ps=delta,
            s0_hbm=0,
            s1_hbm=1_000,
        )
        exp_ms = max(4_000_000, delta + 2_000_000)
        ok = row_i["makespan_ps"] == exp_ms and (
            not (0 < delta < 4_000_000)
            or (
                row_b["makespan_ps"] == 6_000_000
                and row_i["makespan_ps"] < row_b["makespan_ps"]
            )
        )
        b1_pass = b1_pass and ok
        b1_rows.append(
            {
                "delta_ps": delta,
                "incremental_makespan_ps": row_i["makespan_ps"],
                "batch_makespan_ps": row_b["makespan_ps"],
                "evidence_class": EVIDENCE_CLASS,
            }
        )

    # B2: CTA demand sweep {25, 50, 51, 100} at offset 500,000 ps
    b2_rows = []
    b2_pass = True
    for cta in (25, 50, 51, 100):
        rt_i = CoarseDeviceRuntime(incremental_device_services={0: inc_svc})
        row_i = _run_two_stream_graph(
            rt_i,
            execution_id=f"b2-cta-{cta}",
            entry_s0=f"sweep-comp-{cta}cta",
            entry_s1=f"sweep-hbm-{cta}cta",
            offset_ps=500_000,
            s0_hbm=0,
            s1_hbm=1_000,
        )
        exp_start = 500_000 if cta <= 50 else 4_000_000
        b2_pass = b2_pass and (row_i["s1_started_ps"] == exp_start)
        b2_rows.append(
            {
                "cta_demand": cta,
                "s1_started_ps": row_i["s1_started_ps"],
                "s1_completed_ps": row_i["s1_completed_ps"],
                "makespan_ps": row_i["makespan_ps"],
                "evidence_class": EVIDENCE_CLASS,
            }
        )

    # B3: Candidate-enumeration permutation invariance under StrictPriorityArbitrationPolicy
    perm_ops = (
        ExecutionOperation(
            operation_id="p-hi",
            rank=0,
            logical_queue="cuda:0:stream-hi",
            priority=1,
            work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
        ),
        ExecutionOperation(
            operation_id="p-mid",
            rank=0,
            logical_queue="cuda:0:stream-mid",
            priority=2,
            work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
        ),
        ExecutionOperation(
            operation_id="p-lo",
            rank=0,
            logical_queue="cuda:0:stream-lo",
            priority=3,
            work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
        ),
    )
    b3_signatures = set()
    for idx, perm in enumerate(itertools.permutations(perm_ops)):
        rt_p = CoarseDeviceRuntime(
            arbitration_policy=StrictPriorityArbitrationPolicy(class_aware=True),
            incremental_device_services={0: inc_svc},
        )
        rt_p.execute(
            ExecutionGraph(
                execution_id=f"b3-perm-{idx}",
                step_index=0,
                released_at_ps=0,
                operations=tuple(perm),
            ),
            resolved_operation_bindings={
                "p-hi": "mech-comp-2ms-64cta",
                "p-mid": "mech-comp-2ms-64cta",
                "p-lo": "mech-comp-2ms-64cta",
            },
        )
        assert rt_p.last_report is not None
        vis = tuple(
            sorted(
                (v.operation_id, v.started_at_ps, v.completed_at_ps)
                for v in rt_p.last_report.visits
                if v.resource.resource_id.endswith(":work")
            )
        )
        b3_signatures.add(vis)
    b3_pass = len(b3_signatures) == 1 and next(iter(b3_signatures)) == (
        ("p-hi", 0, 2_000_000),
        ("p-lo", 4_000_000, 6_000_000),
        ("p-mid", 2_000_000, 4_000_000),
    )

    # B4: Live DeviceRuntimeStepSink(execution_mode='incremental') TTFT gain
    def _run_b4_sink(mode: str) -> dict[str, int]:
        cfg = SerialStepLowererConfig(
            dims=_study_dims(),
            tp_ranks=(0,),
            provider=_FixedLayerProvider(),
        )
        svc_cfg = CompactDeviceServiceConfig(
            store=store,
            rank_device_assignments=(RankDeviceAssignment(0, "node-0:gpu-0"),),
            selected_device_models=(
                SelectedDeviceModel(
                    device_instance_id="node-0:gpu-0",
                    device_model_id="gh200-core12-mech-v1",
                    device_model_sha256=mech_fx["model_sha"],
                    dispatch_signature_sha256=mech_fx["sig_sha"],
                ),
            ),
            execution_mode=mode,
        )
        clock = VirtualClock()
        sink = DeviceRuntimeStepSink(cfg, device_service_config=svc_cfg)
        sink.bind_clock(clock)
        rec = StepRecord(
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
                    operation_id="b4-op-0",
                    rank=0,
                    logical_queue="cuda:0:stream-0",
                    not_before_ps=0,
                    correlation=OperationCorrelation(request_ids=("req-0",)),
                    work=ComputeWork(
                        kernel="mech_kernel",
                        flops=1_000,
                        hbm_bytes=0,
                        config=(("variant_id", 5),),
                    ),
                ),
                ExecutionOperation(
                    operation_id="b4-op-1",
                    rank=0,
                    logical_queue="cuda:0:stream-1",
                    not_before_ps=500_000,
                    correlation=OperationCorrelation(request_ids=("req-1",)),
                    work=ComputeWork(
                        kernel="mech_kernel",
                        flops=0,
                        hbm_bytes=1_000,
                        config=(("variant_id", 8),),
                    ),
                ),
            ),
        )
        res = sink(rec, obs)
        return {
            m.request_id: m.ttft_ps
            for m in res.request_metrics
            if m.ttft_ps is not None
        }

    b4_batch_ttft = _run_b4_sink("batch")
    b4_inc_ttft = _run_b4_sink("incremental")
    b4_pass = b4_batch_ttft == {
        "req-0": 4_000_000,
        "req-1": 5_500_000,
    } and b4_inc_ttft == {
        "req-0": 4_000_000,
        "req-1": 2_000_000,
    }

    # B5: Traffic-first (1,500,000 ps) vs compute-first (4,000,000 ps) external-frontier release
    b5_releases = {}
    for label, traffic_ps in (("traffic_first", 1_500_000), ("compute_first", 4_000_000)):
        rt_b5 = CoarseDeviceRuntime(
            incremental_device_services={0: inc_svc},
            release_modes_by_operation={
                "ext-op": ServiceReleaseMode.EXTERNAL_FRONTIER
            },
            external_release_frontiers_ps={"ext-op": traffic_ps},
        )
        res_b5 = rt_b5.execute(
            ExecutionGraph(
                execution_id=f"b5-{label}",
                step_index=0,
                released_at_ps=0,
                operations=(
                    ExecutionOperation(
                        operation_id="ext-op",
                        rank=0,
                        logical_queue="cuda:0:stream-0",
                        work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
                    ),
                ),
            ),
            resolved_operation_bindings={"ext-op": "mech-2ep-ext-64cta"},
        )
        b5_releases[label] = res_b5.completed_at_ps
    b5_pass = b5_releases == {
        "traffic_first": 2_500_000,
        "compute_first": 4_000_000,
    }

    # B6: Stateful WRR credit progression and abort preservation
    wrr_b6 = WeightedRoundRobinArbitrationPolicy({1: 2, 2: 1})
    rt_b6 = CoarseDeviceRuntime(
        arbitration_policy=wrr_b6,
        incremental_device_services={0: inc_svc},
    )
    rt_b6.execute(
        ExecutionGraph(
            execution_id="b6-step-1",
            step_index=0,
            released_at_ps=0,
            operations=(
                ExecutionOperation(
                    operation_id="w1",
                    rank=0,
                    logical_queue="cuda:0:stream-0",
                    priority=1,
                    work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
                ),
                ExecutionOperation(
                    operation_id="w2",
                    rank=0,
                    logical_queue="cuda:0:stream-1",
                    priority=2,
                    work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
                ),
            ),
        ),
        resolved_operation_bindings={
            "w1": "mech-comp-2ms-64cta",
            "w2": "mech-comp-2ms-64cta",
        },
    )
    credits_after_step1 = rt_b6.arbitration_policy.remaining_credits  # type: ignore[union-attr]
    # Aborted step in between
    try:
        rt_b6.execute(
            ExecutionGraph(
                execution_id="b6-aborted",
                step_index=1,
                released_at_ps=4_000_000,
                operations=(
                    ExecutionOperation(
                        operation_id="wa",
                        rank=0,
                        logical_queue="cuda:0:stream-0",
                        priority=1,
                        work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
                    ),
                    ExecutionOperation(
                        operation_id="wb",
                        rank=0,
                        logical_queue="cuda:0:stream-1",
                        priority=2,
                        work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
                    ),
                ),
            ),
            resolved_operation_bindings={
                "wa": "mech-comp-2ms-64cta",
                "wb": "mech-comp-2ms-64cta",
            },
            adoption_observer=lambda s: (
                (_ for _ in ()).throw(RuntimeError("abort-b6"))
                if s == "prepare:runtime_state"
                else None
            ),
        )
    except RuntimeError:
        pass
    credits_after_abort = rt_b6.arbitration_policy.remaining_credits  # type: ignore[union-attr]
    rt_b6.execute(
        ExecutionGraph(
            execution_id="b6-step-2",
            step_index=2,
            released_at_ps=4_000_000,
            operations=(
                ExecutionOperation(
                    operation_id="w3",
                    rank=0,
                    logical_queue="cuda:0:stream-0",
                    priority=1,
                    work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
                ),
                ExecutionOperation(
                    operation_id="w4",
                    rank=0,
                    logical_queue="cuda:0:stream-1",
                    priority=2,
                    work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
                ),
            ),
        ),
        resolved_operation_bindings={
            "w3": "mech-comp-2ms-64cta",
            "w4": "mech-comp-2ms-64cta",
        },
    )
    credits_after_step2 = rt_b6.arbitration_policy.remaining_credits  # type: ignore[union-attr]
    b6_pass = (
        credits_after_step1 == {1: 1, 2: 0}
        and credits_after_abort == credits_after_step1
        and credits_after_step2 == {1: 0, 2: 0}
        and credits_after_step2 != credits_after_step1
    )

    # ---- Refusal Controls R1..R8 ----
    # R1: Non-monotone advance or mismatched dispatch_granted now_ps rejected
    tx_r1 = inc_svc.begin(inc_svc.initial_snapshot("node-0:gpu-0"))
    tx_r1.advance(1_000)
    r1_nonmono = False
    r1_bad_now = False
    try:
        tx_r1.advance(999)
    except ValueError:
        r1_nonmono = True
    try:
        tx_r1.dispatch_granted(
            ResolvedDeviceServiceRequest("r1-s", "mech-comp-2ms-40cta"), 0, 500
        )
    except ValueError:
        r1_bad_now = True
    tx_r1.abort()
    r1_pass = r1_nonmono and r1_bad_now

    # R2: Illegal release_held calls rejected (work-finish, pre-WorkFinishedEvent, wrong timestamp, duplicate)
    tx_r2 = inc_svc.begin(inc_svc.initial_snapshot("node-0:gpu-0"))
    tx_r2.dispatch_granted(
        ResolvedDeviceServiceRequest(
            "r2-wf", "mech-comp-2ms-40cta", ServiceReleaseMode.WORK_FINISH
        ),
        0,
        0,
    )
    tx_r2.dispatch_granted(
        ResolvedDeviceServiceRequest(
            "r2-ext", "mech-hbm-2ms-40cta", ServiceReleaseMode.EXTERNAL_FRONTIER
        ),
        1,
        0,
    )
    r2_checks = []
    for fn in (
        lambda: tx_r2.release_held("r2-wf", 0),
        lambda: tx_r2.release_held("r2-ext", 0),
    ):
        try:
            fn()
            r2_checks.append(False)
        except ValueError:
            r2_checks.append(True)
    tx_r2.advance(2_000_000)  # r2-wf completes, r2-ext emits WorkFinishedEvent
    try:
        tx_r2.release_held("r2-ext", 3_000_000)  # release_at_ps != current_time_ps
        r2_checks.append(False)
    except ValueError:
        r2_checks.append(True)
    tx_r2.release_held("r2-ext", 2_000_000)
    try:
        tx_r2.release_held("r2-ext", 2_000_000)  # duplicate
        r2_checks.append(False)
    except ValueError:
        r2_checks.append(True)
    tx_r2.abort()
    r2_pass = all(r2_checks)

    # R3: Non-quiescent prepare() rejected (active epoch and unreleased held subject)
    tx_r3 = inc_svc.begin(inc_svc.initial_snapshot("node-0:gpu-0"))
    tx_r3.dispatch_granted(
        ResolvedDeviceServiceRequest(
            "r3-ext", "mech-comp-2ms-40cta", ServiceReleaseMode.EXTERNAL_FRONTIER
        ),
        0,
        0,
    )
    r3_active_rej = False
    r3_held_rej = False
    try:
        tx_r3.prepare()
    except ValueError:
        r3_active_rej = True
    tx_r3.advance(2_000_000)
    try:
        tx_r3.prepare()
    except ValueError:
        r3_held_rej = True
    tx_r3.abort()
    r3_pass = r3_active_rej and r3_held_rej

    # R4: admissible() query purity across feasible, residency-blocked, and over-capacity probes
    over_svc = _build_over_capacity_entry_service(mech_fx)
    tx_r4 = inc_svc.begin(inc_svc.initial_snapshot("node-0:gpu-0"))
    tx_r4.dispatch_granted(
        ResolvedDeviceServiceRequest("r4-active", "mech-comp-2ms-64cta"), 0, 0
    )
    before_acc = tx_r4.accounting()
    before_snap = tx_r4.checkpoint_snapshot()
    before_peek = tx_r4.peek_next_event_ps()
    for _ in range(5):
        f_ok = tx_r4.admissible(
            ResolvedDeviceServiceRequest("r4-fit", "sweep-comp-25cta"), 0
        )
        f_blk = tx_r4.admissible(
            ResolvedDeviceServiceRequest("r4-blk", "mech-comp-2ms-64cta"), 0
        )
        assert f_ok.feasible is True
        assert f_blk == Feasibility(False, ("sm-ctas",), False)
    tx_over = over_svc.begin(over_svc.initial_snapshot("node-0:gpu-0"))
    over_before_acc = tx_over.accounting()
    for _ in range(5):
        f_over = tx_over.admissible(
            ResolvedDeviceServiceRequest("r4-over", "entry-over-120cta"), 0
        )
        assert f_over == Feasibility(False, ("sm-ctas",), False)
    r4_pass = (
        tx_r4.accounting() == before_acc
        and tx_r4.checkpoint_snapshot() == before_snap
        and tx_r4.peek_next_event_ps() == before_peek
        and tx_over.accounting() == over_before_acc
    )
    tx_r4.abort()
    tx_over.abort()

    # Shared baseline runtime + bookkeeper for R5..R8 rollback checks
    def _make_seeded_runtime(
        svc_override: IncrementalDeviceService | None = None,
    ) -> tuple[CoarseDeviceRuntime, RequestBookkeeper, dict[str, Any]]:
        svc = svc_override or inc_svc
        wrr = WeightedRoundRobinArbitrationPolicy({1: 2, 2: 1})
        rt = CoarseDeviceRuntime(
            arbitration_policy=wrr,
            incremental_device_services={0: svc},
        )
        bk = RequestBookkeeper()
        if svc is inc_svc:
            rt.execute(
                ExecutionGraph(
                    execution_id="seed-0",
                    step_index=0,
                    released_at_ps=0,
                    operations=(
                        ExecutionOperation(
                            operation_id="seed-a",
                            rank=0,
                            logical_queue="cuda:0:stream-0",
                            priority=1,
                            work=ComputeWork(
                                kernel="mech_kernel", flops=100, hbm_bytes=0
                            ),
                        ),
                        ExecutionOperation(
                            operation_id="seed-b",
                            rank=0,
                            logical_queue="cuda:0:stream-1",
                            priority=2,
                            work=ComputeWork(
                                kernel="mech_kernel", flops=100, hbm_bytes=0
                            ),
                        ),
                    ),
                ),
                resolved_operation_bindings={
                    "seed-a": "mech-comp-2ms-64cta",
                    "seed-b": "mech-comp-2ms-64cta",
                },
                bookkeeping=bk,
            )
        snap = {
            "snapshots": rt.device_snapshots,
            "credits": rt.arbitration_policy.remaining_credits,  # type: ignore[union-attr]
            "exec_ids": set(rt._state.execution_ids),
            "gpu_avail": dict(rt._state.gpu_available),
            "ledger": bk.snapshot(),
        }
        return rt, bk, snap

    def _unchanged(
        rt: CoarseDeviceRuntime, bk: RequestBookkeeper, snap: dict[str, Any]
    ) -> bool:
        return (
            rt.device_snapshots == snap["snapshots"]
            and rt.arbitration_policy.remaining_credits == snap["credits"]  # type: ignore[union-attr]
            and rt._state.execution_ids == snap["exec_ids"]
            and rt._state.gpu_available == snap["gpu_avail"]
            and bk.snapshot() == snap["ledger"]
        )

    # R5: Missing binding or over-capacity preflight failure rolls back cleanly
    rt_r5, bk_r5, snap_r5 = _make_seeded_runtime()
    cb_r5: list[str] = []
    r5_missing_ok = False
    try:
        rt_r5.execute(
            ExecutionGraph(
                execution_id="r5-missing",
                step_index=1,
                released_at_ps=4_000_000,
                operations=(
                    ExecutionOperation(
                        operation_id="unmapped-op",
                        rank=0,
                        logical_queue="cuda:0:stream-0",
                        work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
                    ),
                ),
            ),
            resolved_operation_bindings={},
            bookkeeping=bk_r5,
            on_event=lambda ev: cb_r5.append(ev.operation_id),
        )
    except ValueError:
        r5_missing_ok = True

    rt_r5b, bk_r5b, snap_r5b = _make_seeded_runtime(over_svc)
    r5_over_ok = False
    try:
        rt_r5b.execute(
            ExecutionGraph(
                execution_id="r5-over",
                step_index=0,
                released_at_ps=0,
                operations=(
                    ExecutionOperation(
                        operation_id="over-op",
                        rank=0,
                        logical_queue="cuda:0:stream-0",
                        work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
                    ),
                ),
            ),
            resolved_operation_bindings={"over-op": "entry-over-120cta"},
            bookkeeping=bk_r5b,
            on_event=lambda ev: cb_r5.append(ev.operation_id),
        )
    except ValueError:
        r5_over_ok = True
    r5_pass = (
        r5_missing_ok
        and r5_over_ok
        and not cb_r5
        and _unchanged(rt_r5, bk_r5, snap_r5)
        and _unchanged(rt_r5b, bk_r5b, snap_r5b)
    )

    # R6: Injected failure during dispatch_granted or advance rolls back all participants
    class _FailingAdvanceService(IncrementalDeviceService):
        def begin(
            self, snapshot: DeviceServiceSnapshot
        ) -> IncrementalDeviceServiceTransaction:
            tx = super().begin(snapshot)
            orig_advance = tx.advance

            def _boom(to_ps: int) -> Any:
                if to_ps > 0:
                    raise RuntimeError("injected-advance-fault")
                return orig_advance(to_ps)

            tx.advance = _boom  # type: ignore[method-assign]
            return tx

    fail_adv_svc = _FailingAdvanceService(
        mech_fx["model"],
        device_model_sha256=mech_fx["model_sha"],
        registry_sha256=mech_fx["reg_sha"],
        clock_domains_hz={"sm-clock": 1_000_000_000},
    )
    rt_r6, bk_r6, snap_r6 = _make_seeded_runtime(fail_adv_svc)
    cb_r6: list[str] = []
    r6_caught = False
    try:
        rt_r6.execute(
            ExecutionGraph(
                execution_id="r6-adv-fail",
                step_index=0,
                released_at_ps=0,
                operations=(
                    ExecutionOperation(
                        operation_id="r6-a",
                        rank=0,
                        logical_queue="cuda:0:stream-0",
                        priority=1,
                        work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
                    ),
                    ExecutionOperation(
                        operation_id="r6-b",
                        rank=0,
                        logical_queue="cuda:0:stream-1",
                        priority=2,
                        work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
                    ),
                ),
            ),
            resolved_operation_bindings={
                "r6-a": "mech-comp-2ms-64cta",
                "r6-b": "mech-comp-2ms-64cta",
            },
            bookkeeping=bk_r6,
            on_event=lambda ev: cb_r6.append(ev.operation_id),
        )
    except RuntimeError:
        r6_caught = True
    r6_pass = r6_caught and not cb_r6 and _unchanged(rt_r6, bk_r6, snap_r6)

    # R7: Prepare failure rolls back all participants
    rt_r7, bk_r7, snap_r7 = _make_seeded_runtime()
    cb_r7: list[str] = []
    r7_caught = False
    try:
        rt_r7.execute(
            ExecutionGraph(
                execution_id="r7-prep-fail",
                step_index=1,
                released_at_ps=4_000_000,
                operations=(
                    ExecutionOperation(
                        operation_id="r7-a",
                        rank=0,
                        logical_queue="cuda:0:stream-0",
                        priority=1,
                        work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
                    ),
                    ExecutionOperation(
                        operation_id="r7-b",
                        rank=0,
                        logical_queue="cuda:0:stream-1",
                        priority=2,
                        work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
                    ),
                ),
            ),
            resolved_operation_bindings={
                "r7-a": "mech-comp-2ms-64cta",
                "r7-b": "mech-comp-2ms-64cta",
            },
            bookkeeping=bk_r7,
            adoption_observer=lambda step: (
                (_ for _ in ()).throw(RuntimeError("injected-prepare-fault"))
                if step == "prepare:bookkeeping_batch"
                else None
            ),
            on_event=lambda ev: cb_r7.append(ev.operation_id),
        )
    except RuntimeError:
        r7_caught = True
    r7_pass = r7_caught and not cb_r7 and _unchanged(rt_r7, bk_r7, snap_r7)

    # R8: Dead-state detection and clean rollback
    class _DeadStateService(IncrementalDeviceService):
        def begin(
            self, snapshot: DeviceServiceSnapshot
        ) -> IncrementalDeviceServiceTransaction:
            tx = super().begin(snapshot)
            tx.admissible = lambda req, now_ps: Feasibility(  # type: ignore[method-assign]
                False, ("sm-ctas",), False
            )
            return tx

    dead_svc = _DeadStateService(
        mech_fx["model"],
        device_model_sha256=mech_fx["model_sha"],
        registry_sha256=mech_fx["reg_sha"],
        clock_domains_hz={"sm-clock": 1_000_000_000},
    )
    rt_r8, bk_r8, snap_r8 = _make_seeded_runtime(dead_svc)
    cb_r8: list[str] = []
    r8_caught = False
    try:
        rt_r8.execute(
            ExecutionGraph(
                execution_id="r8-dead",
                step_index=0,
                released_at_ps=0,
                operations=(
                    ExecutionOperation(
                        operation_id="r8-op",
                        rank=0,
                        logical_queue="cuda:0:stream-0",
                        priority=1,
                        work=ComputeWork(kernel="mech_kernel", flops=100, hbm_bytes=0),
                    ),
                ),
            ),
            resolved_operation_bindings={"r8-op": "mech-comp-2ms-40cta"},
            bookkeeping=bk_r8,
            on_event=lambda ev: cb_r8.append(ev.operation_id),
        )
    except RuntimeError as exc:
        r8_caught = "dead state" in str(exc)
    r8_pass = r8_caught and not cb_r8 and _unchanged(rt_r8, bk_r8, snap_r8)

    g4_pass = e6_pass and r5_pass and r6_pass and r7_pass and r8_pass
    all_evidence_classes = {
        *(row["evidence_class"] for row in e1_half_rows),
        *(row["evidence_class"] for row in e1_backfill_rows),
        *(row["evidence_class"] for row in e2_cells),
        *(row["evidence_class"] for row in b1_rows),
        *(row["evidence_class"] for row in b2_rows),
    }
    g6_pass = all_evidence_classes == {EVIDENCE_CLASS}

    guards = {
        "G1": g1_pass,
        "G2": g2_pass,
        "G3": g3_pass,
        "G4": g4_pass,
        "G5": g5_pass,
        "G6": g6_pass,
    }
    exact_oracles = {
        "E1": e1_pass,
        "E2": e2_pass,
        "E3": e3_pass,
        "E4": e4_pass,
        "E5": e5_pass,
        "E6": e6_pass,
    }
    behavioral_laws = {
        "B1": b1_pass,
        "B2": b2_pass,
        "B3": b3_pass,
        "B4": b4_pass,
        "B5": b5_pass,
        "B6": b6_pass,
    }
    refusal_controls = {
        "R1": r1_pass,
        "R2": r2_pass,
        "R3": r3_pass,
        "R4": r4_pass,
        "R5": r5_pass,
        "R6": r6_pass,
        "R7": r7_pass,
        "R8": r8_pass,
    }

    verdict = (
        "PASS"
        if all(guards.values())
        and all(exact_oracles.values())
        and all(behavioral_laws.values())
        and all(refusal_controls.values())
        else "FAIL"
    )
    return {
        "schema": "simllm-study-results-v1",
        "study_id": "incremental_device_service_v1",
        "task_ids": ["CORE-12"],
        "verdict": verdict,
        "chronology": {
            "freeze_commit": FREEZE_COMMIT,
            "scored_head_commit": head_commit,
            "freeze_is_ancestor": ancestor_ok,
            "expectations_lf_sha256": worktree_digest,
            "clean_tracked_worktree": clean_ok,
        },
        "evidence_class": EVIDENCE_CLASS,
        "summary_counts": {
            "fatal_guards": f"{sum(guards.values())}/{len(guards)}",
            "exact_oracles": f"{sum(exact_oracles.values())}/{len(exact_oracles)}",
            "behavioral_laws": f"{sum(behavioral_laws.values())}/{len(behavioral_laws)}",
            "refusal_controls": f"{sum(refusal_controls.values())}/{len(refusal_controls)}",
        },
        "fatal_guards": guards,
        "exact_oracles": exact_oracles,
        "behavioral_laws": behavioral_laws,
        "refusal_controls": refusal_controls,
        "measurements": {
            "e1_residency_half_comp_then_mem": e1_half_rows,
            "e1_backfill_zero_mem_then_comp": e1_backfill_rows,
            "e2_single_request_cells": e2_cells,
            "e3_mid_epoch_completions_ps": direct_completions,
            "e4_held_reservation_cta_ps": held_ps_after_rel,
            "e5_quiescence_ps": {
                "succ_started_ps": succ_visit.started_at_ps,
                "logical_completed_ps": res_e5.completed_at_ps,
                "physical_quiesced_ps": res_e5.quiesced_at_ps,
            },
            "e6_adoption_order": adoption_trace[:9],
            "b1_offset_sweep": b1_rows,
            "b2_residency_sweep": b2_rows,
            "b4_step_sink_ttft_ps": {
                "batch": b4_batch_ttft,
                "incremental": b4_inc_ttft,
            },
            "b5_external_frontier_release_ps": b5_releases,
            "b6_wrr_credits": {
                "after_step1": credits_after_step1,
                "after_abort": credits_after_abort,
                "after_step2": credits_after_step2,
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="External output directory for scored study artifacts.",
    )
    args = parser.parse_args()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    results = _evaluate_study(out_dir)
    results_path = out_dir / "results.json"
    results_bytes = (json.dumps(results, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    results_path.write_bytes(results_bytes)

    manifest = {
        "schema": "simllm-study-run-manifest-v1",
        "study_id": "incremental_device_service_v1",
        "task_ids": ["CORE-12"],
        "verdict": results["verdict"],
        "freeze_commit": FREEZE_COMMIT,
        "scored_head_commit": results["chronology"]["scored_head_commit"],
        "expectations_lf_sha256": EXPECTATIONS_LF_SHA256,
        "results_sha256": hashlib.sha256(results_bytes).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    counts = results["summary_counts"]
    print(
        f"VERDICT: {results['verdict']} | "
        f"guards={counts['fatal_guards']} | "
        f"exact={counts['exact_oracles']} | "
        f"behavioral={counts['behavioral_laws']} | "
        f"refusals={counts['refusal_controls']}"
    )
    return 0 if results["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
