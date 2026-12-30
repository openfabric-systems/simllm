"""Run the frozen COMP-25 BatchKernelService live step-path study."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = STUDY_DIR.parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from simllm.backends import (
    CompactDeviceServiceConfig,
    CompactDeviceStepProvenanceInput,
    DeviceRuntimeStepSink,
    SerialStepLowererConfig,
    bind_live_device_model_provenance,
)
from simllm.calibration.bindings import (
    DeviceDispatchContext,
    DispatchSignature,
    DispatchTraitValueType,
    ImplementationSelector,
    ImplementationSelectorRule,
    RankDeviceAssignment,
    SelectedDeviceModel,
    TypedDispatchTrait,
)
from simllm.calibration.graph_identity import unbound_execution_graph_record
from simllm.calibration.resolver import OperationServiceResolver
from simllm.calibration.store import ObjectStore
from simllm.calibration.validation import CalibrationValidationError, validate_typed_record
from simllm.compute import (
    BatchKernelService,
    ComputeProvider,
    CtaTrace,
    DeviceServiceSnapshot,
    DurationEstimate,
    KernelLaunch,
    ModelDims,
    PipelineKind,
    ResolvedDeviceServiceRequest,
    RuntimeResidentState,
    SassInstruction,
    SassWarpTrace,
    ServiceReleaseMode,
    SmSchedulerModel,
    a100_sxm_80gb_seed_profile,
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
    ExecutionGraph,
    ExecutionObservations,
    ExecutionOperation,
    IdentityArbitrationPolicy,
    OperationCorrelation,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    StrictPriorityArbitrationPolicy,
    VirtualClock,
    execution_result_to_json,
    step_result_to_json,
)

EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
FREEZE_COMMIT = "4a17fd840f72c5279262757ce9c188f61a364fe5"
EXPECTATIONS_LF_SHA256 = (
    "da4f0278c078cabeafe7bc0ebc9f033e91f68faf88b7aa8a364d8f1831ba8d1b"
)
PARENT_ANCHOR_COMMIT = "1f39cf165d587ca914c0a0b297ae0e347444afdb"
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


def _populate_canonical_step_model(
    store: ObjectStore,
    *,
    acceptance_status: DeviceModelAcceptanceStatus = DeviceModelAcceptanceStatus.VALIDATED,
    sm_clock_hz: int = 1_500_000_000,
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

    envelope_id = (
        "gh200-locked-1500mhz"
        if sm_clock_hz == 1_500_000_000
        else f"gh200-locked-{sm_clock_hz}hz"
    )
    envelope_sha = store.write(
        {
            "schema": "simllm-operating-envelope-v1",
            "device_kind_id": "nvidia-gh200-sm90a",
            "envelope_id": envelope_id,
            "sm_clock_hz": sm_clock_hz,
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
        acceptance_status=acceptance_status,
        target_basis=DeviceModelTargetBasis.TARGET_SILICON,
        device_identity_sha256="4" * 64,
        operating_envelope_sha256=envelope_sha,
        support_envelope_sha256="3" * 64,
        evidence_manifest_sha256="5" * 64,
        fit_sha256="6" * 64,
        expectations_commit=PARENT_ANCHOR_COMMIT,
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
        implementation_selector_sha256=selector_sha,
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
    return {
        "sig_sha": sig_sha,
        "selector_sha": selector_sha,
        "envelope_sha": envelope_sha,
        "reg_sha": reg_sha,
        "model_sha": model_sha,
        "model": model,
        "selector": selector,
        "reg": reg,
        "impl_ref": impl_ref,
    }


def _populate_concurrent_mechanism_model(store: ObjectStore) -> dict[str, Any]:
    base = _populate_canonical_step_model(store)
    reg: DeviceResourceRegistry = base["reg"]
    reg_sha: str = base["reg_sha"]
    envelope_sha: str = base["envelope_sha"]
    sig_sha: str = base["sig_sha"]
    impl_ref: BinaryImplementationRef = base["impl_ref"]

    selector = ImplementationSelector(
        selector_id="hopper-concurrent-selector-v1",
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

    def vec(slot: int, hbm: int, ctas: int, cyc: int) -> DeviceResourceVector:
        return DeviceResourceVector(
            registry_sha256=reg_sha,
            device_kind_id="nvidia-gh200-sm90a",
            values=(slot, hbm, ctas, cyc),
            known=(True, True, True, True),
        )

    # Variant table:
    # 1: compute-only 2,000,000 ps (3,000,000 sm-cycles @ 1.5 GHz = 3/2000 cyc/ps), 24 CTAs, 0 slots
    # 2: hbm-only 2,000,000 ps (8,000,000 hbm-bytes @ 4 B/ps), 24 CTAs, 0 slots
    # 3: residency-64 compute 2,000,000 ps (3,000,000 sm-cycles), 64 CTAs, 1 copy-slot
    # 4: residency-64 compute 3,000,000 ps (4,500,000 sm-cycles), 64 CTAs, 1 copy-slot
    # 5: backfill-32 hbm 1,000,000 ps (4,000,000 hbm-bytes), 32 CTAs, 1 copy-slot
    # 6: zero-demand 2-epoch max(80,100)=100 CTAs, floor 0
    # 7: zero-demand 2-epoch max(80,100)=100 CTAs, floor 250,000 ps/epoch
    # 8: floor-only 1,500,000 ps, 50 CTAs, 0 slots
    # 9: mixed compute+hbm (3,000,000 sm-cycles = 2,000,000 ps; 6,000,000 hbm-bytes = 1,500,000 ps), 24 CTAs
    entries_spec = (
        ("entry-v1-comp-2ms", 1, (ServiceEpochDefinition(vec(0, 0, 24, 3_000), None),), 2_000_000),
        ("entry-v2-hbm-2ms", 2, (ServiceEpochDefinition(vec(0, 8_000_000, 24, 0), None),), 2_000_000),
        ("entry-v3-cta64-2ms", 3, (ServiceEpochDefinition(vec(1, 0, 64, 3_000), None),), 2_000_000),
        ("entry-v4-cta64-3ms", 4, (ServiceEpochDefinition(vec(1, 0, 64, 4_500), None),), 3_000_000),
        ("entry-v5-cta32-hbm-1ms", 5, (ServiceEpochDefinition(vec(1, 4_000_000, 32, 0), None),), 1_000_000),
        (
            "entry-v6-zero-drain",
            6,
            (
                ServiceEpochDefinition(vec(0, 0, 80, 0), 0),
                ServiceEpochDefinition(vec(0, 0, 100, 0), 0),
            ),
            0,
        ),
        (
            "entry-v7-positive-floor",
            7,
            (
                ServiceEpochDefinition(vec(0, 0, 80, 0), 250_000),
                ServiceEpochDefinition(vec(0, 0, 100, 0), 250_000),
            ),
            500_000,
        ),
        ("entry-v8-cta50-floor-1500us", 8, (ServiceEpochDefinition(vec(0, 0, 50, 0), 1_500_000),), 1_500_000),
        ("entry-v9-mixed-2ms", 9, (ServiceEpochDefinition(vec(0, 6_000_000, 24, 3_000), None),), 2_000_000),
    )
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
        device_model_id="gh200-concurrent-mech-v1",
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
            ShapeSchema(
                shape_schema_id="mech-id-v1",
                axes=(ShapeAxis("variant_id", "id", 1, 32),),
            ),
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
        model_limits=DeviceModelLimits(2, 2, 4, 16, 4, 16),
    )
    model_sha = store.write(model.to_obj()).record_id
    svc = BatchKernelService(
        model,
        device_model_sha256=model_sha,
        registry_sha256=reg_sha,
        clock_domains_hz={"sm-clock": 1_500_000_000},
    )
    return {
        "sig_sha": sig_sha,
        "selector_sha": selector_sha,
        "reg_sha": reg_sha,
        "model_sha": model_sha,
        "model": model,
        "service": svc,
    }


def run_study(output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    store_dir = output_dir / "object_store"
    store = ObjectStore(store_dir)
    prov_dir = output_dir / "provenance"
    prov_dir.mkdir(parents=True, exist_ok=True)

    # G1: Freeze chronology & clean worktree
    head_commit = _git_head()
    is_anc = _is_ancestor(FREEZE_COMMIT)
    frozen_blob = _git_blob(
        FREEZE_COMMIT,
        "examples/batch_kernel_service_step_v1/expectations.json",
    )
    worktree_lf_sha = _lf_sha256_bytes(EXPECTATIONS_PATH.read_bytes())
    frozen_lf_sha = _lf_sha256_bytes(frozen_blob)
    clean_tracked = _is_clean_tracked_worktree()
    g1_pass = (
        is_anc
        and worktree_lf_sha == EXPECTATIONS_LF_SHA256
        and frozen_lf_sha == EXPECTATIONS_LF_SHA256
        and clean_tracked
    )

    # Build canonical fixture
    canon = _populate_canonical_step_model(store)
    mech = _populate_concurrent_mechanism_model(store)
    dims = _study_dims()
    profile = CoarseDeviceProfile(nvlink_rate_bps=4_096_000_000_000)

    # E1 & G3: Ten frozen SHA-256 digests + CORE-45 RunProvenanceV2 & StepResult v3
    cfg_tp1 = SerialStepLowererConfig(
        dims=dims,
        tp_ranks=(0,),
        provider=_FixedLayerProvider(),
    )
    svc_cfg_tp1 = CompactDeviceServiceConfig(
        store=store,
        rank_device_assignments=(RankDeviceAssignment(0, "gpu-0"),),
        selected_device_models=(
            SelectedDeviceModel(
                "gpu-0",
                canon["model"].device_model_id,
                canon["model_sha"],
                canon["sig_sha"],
            ),
        ),
        provenance_output_dir=prov_dir,
    )
    clock_e1 = VirtualClock()
    sink_e1 = DeviceRuntimeStepSink(
        cfg_tp1,
        runtime=CoarseDeviceRuntime(profile),
        device_service_config=svc_cfg_tp1,
    )
    sink_e1.bind_clock(clock_e1)
    sink_e1(
        StepRecord(
            0,
            0,
            (ScheduledRequest("req-0", RequestPhase.PREFILL, num_new_tokens=64, context_length=64),),
        ),
        None,
    )
    out_e1 = sink_e1.outcomes[0]
    assert out_e1.published_batch is not None
    g64_sha = unbound_execution_graph_record(out_e1.graph).record_id
    observed_digests = {
        "dispatch_signature_sha256": canon["sig_sha"],
        "implementation_selector_sha256": canon["selector_sha"],
        "operating_envelope_sha256": canon["envelope_sha"],
        "resource_registry_sha256": canon["reg_sha"],
        "device_model_sha256": canon["model_sha"],
        "prefill_64_tp1_graph_sha256": g64_sha,
        "prefill_64_tp1_dispatch_context_sha256": (
            out_e1.resolved_operation_bindings.dispatch_context_sha256
            if out_e1.resolved_operation_bindings is not None
            else ""
        ),
        "prefill_64_tp1_operation_binding_set_sha256": (
            out_e1.operation_service_binding_set_sha256 or ""
        ),
        "prefill_64_tp1_binding_closure_sha256": (
            out_e1.resolved_device_binding_closure_sha256 or ""
        ),
        "prefill_64_tp1_run_provenance_v2_sha256": (
            out_e1.published_batch.provenance_sha256
        ),
    }
    expected_digests = expectations["frozen_digests"]
    e1_pass = observed_digests == expected_digests
    g3_pass = (
        e1_pass
        and validate_typed_record(canon["selector"].to_obj()) == canon["selector"]
        and out_e1.published_batch.provenance_path is not None
        and out_e1.published_batch.provenance_path.is_file()
    )

    # E2 & G2: Single-request prefill + 3-step decode across TP in {1, 2}, p in {32, 64, 128}
    e2_rows: list[dict[str, Any]] = []
    e2_pass = True
    off_path_byte_matches = True
    for cell in expectations["single_request_fixture"]["cells"]:
        tp_ranks = tuple(cell["tp_ranks"])
        p_tok = int(cell["prefill_tokens"])
        low_cfg = SerialStepLowererConfig(
            dims=dims,
            tp_ranks=tp_ranks,
            provider=_FixedLayerProvider(),
        )
        # Two independent scalar off-path runs to verify deterministic byte identity
        off_bytes_runs: list[list[bytes]] = []
        off_reports: list[Any] = []
        scalar_ttft = 0
        scalar_tpot = 0
        scalar_step_lats: list[int] = []
        for _ in range(2):
            c_off = VirtualClock()
            s_off = DeviceRuntimeStepSink(
                low_cfg,
                runtime=CoarseDeviceRuntime(profile),
            )
            s_off.bind_clock(c_off)
            res_p = s_off(
                StepRecord(
                    0,
                    c_off.now_ps,
                    (ScheduledRequest("req-0", RequestPhase.PREFILL, num_new_tokens=p_tok, context_length=p_tok),),
                ),
                None,
            )
            run_bytes = [
                json.dumps(
                    step_result_to_json(res_p),
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ]
            lats = [res_p.step_latency_ps]
            last_tpot = Fraction(0, 1)
            for step_idx in range(1, 4):
                res_d = s_off(
                    StepRecord(
                        step_idx,
                        c_off.now_ps,
                        (
                            ScheduledRequest(
                                "req-0",
                                RequestPhase.DECODE,
                                num_new_tokens=1,
                                context_length=p_tok + step_idx,
                            ),
                        ),
                    ),
                    None,
                )
                run_bytes.append(
                    json.dumps(
                        step_result_to_json(res_d),
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                )
                lats.append(res_d.step_latency_ps)
                assert res_d.request_metrics[0].tpot_ps is not None
                last_tpot = res_d.request_metrics[0].tpot_ps
            off_bytes_runs.append(run_bytes)
            off_reports.append(
                [
                    (
                        o.runtime_report.visits,
                        execution_result_to_json(o.execution_result),
                    )
                    for o in s_off.outcomes
                ]
            )
            assert res_p.request_metrics[0].ttft_ps is not None
            scalar_ttft = res_p.request_metrics[0].ttft_ps
            scalar_tpot = int(last_tpot)
            scalar_step_lats = lats

        if off_bytes_runs[0] != off_bytes_runs[1] or off_reports[0] != off_reports[1]:
            off_path_byte_matches = False

        assignments = tuple(
            RankDeviceAssignment(r, f"gpu-{r}") for r in sorted(tp_ranks)
        )
        models_sel = tuple(
            SelectedDeviceModel(
                f"gpu-{r}",
                canon["model"].device_model_id,
                canon["model_sha"],
                canon["sig_sha"],
            )
            for r in sorted(tp_ranks)
        )
        c_on = VirtualClock()
        s_on = DeviceRuntimeStepSink(
            low_cfg,
            runtime=CoarseDeviceRuntime(profile),
            device_service_config=CompactDeviceServiceConfig(
                store=store,
                rank_device_assignments=assignments,
                selected_device_models=models_sel,
            ),
        )
        s_on.bind_clock(c_on)
        on_p = s_on(
            StepRecord(
                0,
                c_on.now_ps,
                (ScheduledRequest("req-0", RequestPhase.PREFILL, num_new_tokens=p_tok, context_length=p_tok),),
            ),
            None,
        )
        on_lats = [on_p.step_latency_ps]
        on_tpot_frac = Fraction(0, 1)
        for step_idx in range(1, 4):
            on_d = s_on(
                StepRecord(
                    step_idx,
                    c_on.now_ps,
                    (
                        ScheduledRequest(
                            "req-0",
                            RequestPhase.DECODE,
                            num_new_tokens=1,
                            context_length=p_tok + step_idx,
                        ),
                    ),
                ),
                None,
            )
            on_lats.append(on_d.step_latency_ps)
            assert on_d.request_metrics[0].tpot_ps is not None
            on_tpot_frac = on_d.request_metrics[0].tpot_ps

        assert on_p.request_metrics[0].ttft_ps is not None
        batch_ttft = on_p.request_metrics[0].ttft_ps
        batch_tpot = int(on_tpot_frac)
        ttft_delta = batch_ttft - scalar_ttft
        prefill_step_delta = on_lats[0] - scalar_step_lats[0]
        decode_step_deltas = [on_lats[i] - scalar_step_lats[i] for i in range(1, 4)]
        tpot_delta = batch_tpot - scalar_tpot

        cell_ok = (
            scalar_ttft == cell["scalar_ttft_ps"]
            and batch_ttft == cell["batch_ttft_ps"]
            and ttft_delta == cell["signed_ttft_delta_ps"]
            and prefill_step_delta == ttft_delta
            and scalar_tpot == cell["scalar_tpot_ps"]
            and batch_tpot == cell["batch_tpot_ps"]
            and tpot_delta == cell["signed_tpot_delta_ps"]
            and all(d == tpot_delta for d in decode_step_deltas)
        )
        e2_pass = e2_pass and cell_ok
        e2_rows.append(
            {
                "cell_id": cell["cell_id"],
                "evidence_class": EVIDENCE_CLASS,
                "scalar_ttft_ps": scalar_ttft,
                "batch_ttft_ps": batch_ttft,
                "signed_ttft_delta_ps": ttft_delta,
                "prefill_step_latency_delta_ps": prefill_step_delta,
                "scalar_tpot_ps": scalar_tpot,
                "batch_tpot_ps": batch_tpot,
                "signed_tpot_delta_ps": tpot_delta,
                "decode_step_deltas_ps": decode_step_deltas,
                "residual_ps": 0 if cell_ok else abs(ttft_delta - cell["signed_ttft_delta_ps"]),
                "pass": cell_ok,
            }
        )

    # Also verify legacy SmSchedulerModel path in G2
    arch = a100_sxm_80gb_seed_profile()
    sm_sched = SmSchedulerModel(arch)
    alu_opcode = arch.pipeline(PipelineKind.ALU).opcodes[0]
    trace = CtaTrace(
        trace_class_id="cta-0",
        block_ids=(0, 1, 2, 3),
        warp_traces=(
            SassWarpTrace(
                warp_id=0,
                instructions=(
                    SassInstruction(opcode=alu_opcode, pipeline=PipelineKind.ALU),
                ),
            ),
        ),
    )
    launch = KernelLaunch(
        implementation_id="legacy-k",
        trace_id="trace-0",
        grid_blocks=4,
        threads_per_block=32,
        registers_per_thread=32,
        static_shared_memory_bytes=0,
        dynamic_shared_memory_bytes=0,
        cta_traces=(trace,),
    )
    rt_legacy = CoarseDeviceRuntime(
        profile,
        kernel_services={0: sm_sched},
        kernel_launches={"legacy-k": launch},
    )
    g_legacy = ExecutionGraph(
        execution_id="legacy-0",
        step_index=0,
        released_at_ps=0,
        operations=(
            ExecutionOperation(
                operation_id="legacy-op",
                rank=0,
                logical_queue="cuda:0:s0",
                work=ComputeWork(kernel="legacy-k", flops=10, hbm_bytes=0),
            ),
        ),
    )
    legacy_res = rt_legacy.execute(g_legacy)
    g2_pass = (
        off_path_byte_matches
        and legacy_res.completed_at_ps > 0
        and rt_legacy.last_batch_service_results == ()
    )

    # E3: Same-axis sharing vs orthogonal-axis overlap at common_start_ps = 1,000 ps
    mech_svc: BatchKernelService = mech["service"]
    mech_snap = mech_svc.initial_snapshot("gpu-0")
    res_same = mech_svc.dispatch_batch(
        (
            ResolvedDeviceServiceRequest("c0", "entry-v1-comp-2ms"),
            ResolvedDeviceServiceRequest("c1", "entry-v1-comp-2ms"),
        ),
        1_000,
        mech_snap,
    )
    res_ortho = mech_svc.dispatch_batch(
        (
            ResolvedDeviceServiceRequest("c0", "entry-v1-comp-2ms"),
            ResolvedDeviceServiceRequest("m0", "entry-v2-hbm-2ms"),
        ),
        1_000,
        mech_snap,
    )
    e3_pass = (
        [f.completed_at for f in res_same.service_facts] == [4_001_000, 4_001_000]
        and [f.completed_at for f in res_ortho.service_facts] == [2_001_000, 2_001_000]
    )

    # E4: Residency gating (64, 64, 32) CTAs, backfill, held_reservation_ps, and queue_ps/kernel_ps
    res_e4 = mech_svc.dispatch_batch(
        (
            ResolvedDeviceServiceRequest("req_A", "entry-v3-cta64-2ms"),
            ResolvedDeviceServiceRequest("req_B", "entry-v4-cta64-3ms"),
            ResolvedDeviceServiceRequest("req_C", "entry-v5-cta32-hbm-1ms"),
        ),
        0,
        mech_snap,
    )
    # Run same 3 operations through CoarseDeviceRuntime to verify queue_ps/kernel_ps attribution
    g_e4 = ExecutionGraph(
        execution_id="e4-graph",
        step_index=0,
        released_at_ps=0,
        operations=(
            ExecutionOperation(
                "req_A",
                0,
                "cuda:0:s0",
                ComputeWork("mech_kernel", (("variant_id", 3),), 100, 0, 2_000_000),
            ),
            ExecutionOperation(
                "req_B",
                0,
                "cuda:0:s1",
                ComputeWork("mech_kernel", (("variant_id", 4),), 100, 0, 3_000_000),
            ),
            ExecutionOperation(
                "req_C",
                0,
                "cuda:0:s2",
                ComputeWork("mech_kernel", (("variant_id", 5),), 0, 100, 1_000_000),
            ),
        ),
    )
    ctx_e4 = DeviceDispatchContext(
        instance_graph_sha256=unbound_execution_graph_record(g_e4).record_id,
        rank_device_assignments=(RankDeviceAssignment(0, "gpu-0"),),
        selected_device_models=(
            SelectedDeviceModel(
                "gpu-0",
                mech["model"].device_model_id,
                mech["model_sha"],
                mech["sig_sha"],
            ),
        ),
    )
    bset_e4 = OperationServiceResolver.resolve(g_e4, None, ctx_e4, store=store)
    rt_e4 = CoarseDeviceRuntime(
        profile,
        batch_kernel_services={0: mech_svc},
        device_instance_ids={0: "gpu-0"},
    )
    rt_e4.execute(g_e4, resolved_operation_bindings=bset_e4)
    assert rt_e4.last_report is not None
    op_rec_b = {op.operation_id: op for op in rt_e4.last_report.operations}["req_B"]
    e4_pass = (
        [(f.started_at, f.completed_at) for f in res_e4.service_facts]
        == [(0, 2_000_000), (2_000_000, 5_000_000), (0, 1_000_000)]
        and res_e4.device_accounting.acquired_reservations == (3, 0, 160, 0)
        and res_e4.device_accounting.released_reservations == (3, 0, 160, 0)
        and res_e4.device_accounting.held_reservation_ps == (6_000_000, 0, 352_000_000, 0)
        and op_rec_b.attribution.queue_ps == 2_000_000
        and op_rec_b.attribution.kernel_ps == 3_000_000
    )

    # E5: Work-conserving rational mid-epoch acceleration on 3 unit/ps axis
    reg_rat = DeviceResourceRegistry(
        device_kind_id="rat-dev",
        active_axis_ids=("ctas", "work"),
        axes=(
            DeviceResourceAxis(
                "ctas",
                ResourceAxisClass.RESIDENCY,
                ResourceServiceScope.DEVICE_INTERNAL,
                "ctas",
                None,
                "cta-cap",
                None,
                100,
                None,
            ),
            DeviceResourceAxis(
                "work",
                ResourceAxisClass.THROUGHPUT,
                ResourceServiceScope.DEVICE_INTERNAL,
                "units",
                None,
                "work-rate",
                ExactRate(3, 1),
                None,
                None,
            ),
        ),
    )
    reg_rat_sha = store.write(reg_rat.to_obj()).record_id
    rat_entries = tuple(
        DeviceServiceEntryRecord(
            f"rat-{u}",
            DeviceServiceEntry(
                "impl-rat",
                ShapeVector("s-rat", (u,)),
                (
                    ServiceEpochDefinition(
                        DeviceResourceVector(
                            reg_rat_sha,
                            "rat-dev",
                            (10, u),
                            (True, True),
                        ),
                        None,
                    ),
                ),
            ),
        )
        for u in (1, 4, 5)
    )
    rat_ev = tuple(
        ServiceEntryEvidence(
            rec.service_entry_id,
            ServiceEntrySourceSelection.SILICON,
            ("1" * 64,),
            "2" * 64,
            "3" * 64,
            "4" * 64,
            1,
            ExactRate(0, 1),
        )
        for rec in rat_entries
    )
    rat_model = DeviceModel(
        device_model_id="rat-model-v1",
        device_kind_id="rat-dev",
        acceptance_status=DeviceModelAcceptanceStatus.VALIDATED,
        target_basis=DeviceModelTargetBasis.TARGET_SILICON,
        device_identity_sha256="5" * 64,
        operating_envelope_sha256="4" * 64,
        support_envelope_sha256="3" * 64,
        evidence_manifest_sha256="6" * 64,
        fit_sha256="7" * 64,
        expectations_commit=PARENT_ANCHOR_COMMIT,
        dispatch_signature_sha256s=("8" * 64,),
        shape_schemas=(ShapeSchema("s-rat", (ShapeAxis("u", "units", 1, 10),)),),
        implementation_selector_sha256="9" * 64,
        collective_stage_selector_sha256=None,
        resource_registry=reg_rat,
        interaction_contract=ResourceInteractionContract("independent-resource-v1", ()),
        host_initiation_profile_sha256=None,
        service_entries=rat_entries,
        service_entry_evidence=rat_ev,
        scalar_profile_table_sha256=None,
        gpu_spec_sha256=None,
        gpu_architecture_profile_sha256=None,
        gpu_device_config_sha256=None,
        validation_record_sha256="a" * 64,
        validation_summary_sha256="b" * 64,
        acceptance_bars_sha256="c" * 64,
        model_limits=DeviceModelLimits(1, 1, 2, 8, 2, 8),
    )
    rat_model_sha = store.write(rat_model.to_obj()).record_id
    rat_svc = BatchKernelService(
        rat_model,
        device_model_sha256=rat_model_sha,
        registry_sha256=reg_rat_sha,
    )
    rat_snap = rat_svc.initial_snapshot("rat-0")
    r_1_5 = rat_svc.dispatch_batch(
        (
            ResolvedDeviceServiceRequest("s", "rat-1"),
            ResolvedDeviceServiceRequest("l", "rat-5"),
        ),
        0,
        rat_snap,
    )
    r_1_4 = rat_svc.dispatch_batch(
        (
            ResolvedDeviceServiceRequest("s", "rat-1"),
            ResolvedDeviceServiceRequest("l", "rat-4"),
        ),
        0,
        rat_snap,
    )
    e5_pass = (
        [f.work_finished_at for f in r_1_5.service_facts] == [1, 2]
        and [f.work_finished_at for f in r_1_4.service_facts] == [1, 2]
    )

    # E6: Same-time zero-duration two-epoch fixed-point drain at common_start_ps = 500
    res_e6 = mech_svc.dispatch_batch(
        (
            ResolvedDeviceServiceRequest("z0", "entry-v6-zero-drain"),
            ResolvedDeviceServiceRequest("t1", "entry-v8-cta50-floor-1500us"),
        ),
        500,
        mech_snap,
    )
    e6_pass = (
        [(f.subject_key, f.epoch_index, f.started_at, f.completed_at) for f in res_e6.service_facts]
        == [("z0", 0, 500, 500), ("z0", 1, 500, 500), ("t1", 0, 500, 1_500_500)]
        and res_e6.device_accounting.held_reservation_ps == (0, 0, 75_000_000, 0)
    )

    # B1: Clock capacity scaling monotonicity on p=64 TP1
    b1_completions: list[int] = []
    for hz in (750_000_000, 1_500_000_000, 3_000_000_000):
        c_store = ObjectStore(output_dir / f"clock_store_{hz}")
        c_mod = _populate_canonical_step_model(c_store, sm_clock_hz=hz)
        clk = VirtualClock()
        snk = DeviceRuntimeStepSink(
            cfg_tp1,
            runtime=CoarseDeviceRuntime(profile),
            device_service_config=CompactDeviceServiceConfig(
                store=c_store,
                rank_device_assignments=(RankDeviceAssignment(0, "gpu-0"),),
                selected_device_models=(
                    SelectedDeviceModel(
                        "gpu-0",
                        c_mod["model"].device_model_id,
                        c_mod["model_sha"],
                        c_mod["sig_sha"],
                    ),
                ),
            ),
        )
        snk.bind_clock(clk)
        res_b1 = snk(
            StepRecord(0, 0, (ScheduledRequest("req-0", RequestPhase.PREFILL, num_new_tokens=64, context_length=64),)),
            None,
        )
        b1_completions.append(res_b1.step_latency_ps)
    b1_pass = b1_completions == [20_800_000, 10_400_000, 6_000_000]

    # B2: Concurrent width scaling w in {1, 2, 3, 4} vs flat scalar off path
    b2_batch: list[int] = []
    b2_scalar: list[int] = []
    for w in (1, 2, 3, 4):
        ops_w = tuple(
            ExecutionOperation(
                f"w{w}-op{i}",
                0,
                f"cuda:0:s{i}",
                ComputeWork("mech_kernel", (("variant_id", 1),), 100, 0, 2_000_000),
            )
            for i in range(w)
        )
        g_w = ExecutionGraph(f"b2-w{w}", 0, 0, ops_w)
        b2_scalar.append(CoarseDeviceRuntime(profile).execute(g_w).completed_at_ps)
        ctx_w = DeviceDispatchContext(
            unbound_execution_graph_record(g_w).record_id,
            (RankDeviceAssignment(0, "gpu-0"),),
            (
                SelectedDeviceModel(
                    "gpu-0",
                    mech["model"].device_model_id,
                    mech["model_sha"],
                    mech["sig_sha"],
                ),
            ),
        )
        bset_w = OperationServiceResolver.resolve(g_w, None, ctx_w, store=store)
        rt_w = CoarseDeviceRuntime(
            profile,
            batch_kernel_services={0: mech_svc},
            device_instance_ids={0: "gpu-0"},
        )
        b2_batch.append(
            rt_w.execute(g_w, resolved_operation_bindings=bset_w).completed_at_ps
        )
    b2_pass = (
        b2_batch == [2_000_000, 4_000_000, 6_000_000, 8_000_000]
        and b2_scalar == [2_000_000, 2_000_000, 2_000_000, 2_000_000]
    )

    # B3: Mixed-makespan sandwich max(iso) <= T_simul <= sum(iso)
    mix_combos = (
        ("entry-v1-comp-2ms", "entry-v2-hbm-2ms"),
        ("entry-v1-comp-2ms", "entry-v9-mixed-2ms"),
        ("entry-v2-hbm-2ms", "entry-v9-mixed-2ms"),
        ("entry-v1-comp-2ms", "entry-v2-hbm-2ms", "entry-v9-mixed-2ms"),
        ("entry-v3-cta64-2ms", "entry-v4-cta64-3ms", "entry-v5-cta32-hbm-1ms"),
    )
    iso_by_entry: dict[str, int] = {}
    for eid in {e for combo in mix_combos for e in combo}:
        r_iso = mech_svc.dispatch_batch(
            (ResolvedDeviceServiceRequest("iso", eid),),
            0,
            mech_snap,
        )
        iso_by_entry[eid] = r_iso.service_facts[-1].completed_at
    b3_pass = True
    for combo in mix_combos:
        r_mix = mech_svc.dispatch_batch(
            tuple(
                ResolvedDeviceServiceRequest(f"m{i}", eid)
                for i, eid in enumerate(combo)
            ),
            0,
            mech_snap,
        )
        makespan = max(f.completed_at for f in r_mix.service_facts)
        floor_ps = max(iso_by_entry[eid] for eid in combo)
        serial_ps = sum(iso_by_entry[eid] for eid in combo)
        if not (floor_ps <= makespan <= serial_ps):
            b3_pass = False

    # B4: Tuple-order determinism under residency contention
    perm_abc = mech_svc.dispatch_batch(
        (
            ResolvedDeviceServiceRequest("A", "entry-v3-cta64-2ms"),
            ResolvedDeviceServiceRequest("B", "entry-v4-cta64-3ms"),
            ResolvedDeviceServiceRequest("C", "entry-v5-cta32-hbm-1ms"),
        ),
        0,
        mech_snap,
    )
    perm_acb = mech_svc.dispatch_batch(
        (
            ResolvedDeviceServiceRequest("A", "entry-v3-cta64-2ms"),
            ResolvedDeviceServiceRequest("C", "entry-v5-cta32-hbm-1ms"),
            ResolvedDeviceServiceRequest("B", "entry-v4-cta64-3ms"),
        ),
        0,
        mech_snap,
    )
    perm_bac = mech_svc.dispatch_batch(
        (
            ResolvedDeviceServiceRequest("B", "entry-v4-cta64-3ms"),
            ResolvedDeviceServiceRequest("A", "entry-v3-cta64-2ms"),
            ResolvedDeviceServiceRequest("C", "entry-v5-cta32-hbm-1ms"),
        ),
        0,
        mech_snap,
    )
    def _by_subj(res: Any) -> dict[str, tuple[int, int]]:
        return {
            f.subject_key: (f.started_at, f.completed_at)
            for f in res.service_facts
        }

    b4_pass = (
        _by_subj(perm_abc)
        == {"A": (0, 2_000_000), "B": (2_000_000, 5_000_000), "C": (0, 1_000_000)}
        and _by_subj(perm_acb)
        == {"A": (0, 2_000_000), "B": (2_000_000, 5_000_000), "C": (0, 1_000_000)}
        and _by_subj(perm_bac)
        == {"B": (0, 3_000_000), "A": (3_000_000, 5_000_000), "C": (0, 1_000_000)}
    )

    # B5: Positive floor prevents zero-demand bypass (+500,000 ps delay on trailing request)
    res_b5 = mech_svc.dispatch_batch(
        (
            ResolvedDeviceServiceRequest("zf", "entry-v7-positive-floor"),
            ResolvedDeviceServiceRequest("t1", "entry-v8-cta50-floor-1500us"),
        ),
        500,
        mech_snap,
    )
    b5_pass = (
        [(f.subject_key, f.epoch_index, f.started_at, f.completed_at) for f in res_b5.service_facts]
        == [("zf", 0, 500, 250_500), ("zf", 1, 250_500, 500_500), ("t1", 0, 500_500, 2_000_500)]
    )

    # B6: Arbitration policy order propagation through CoarseDeviceRuntime to live TTFT
    obs_b6 = ExecutionObservations(
        operations=(
            ExecutionOperation(
                operation_id="op-lo",
                rank=0,
                logical_queue="cuda:0:s0",
                priority=5,
                work=ComputeWork(
                    "mech_kernel",
                    (("variant_id", 3),),
                    100,
                    0,
                    2_000_000,
                ),
                correlation=OperationCorrelation(request_ids=("req-lo",)),
            ),
            ExecutionOperation(
                operation_id="op-hi",
                rank=0,
                logical_queue="cuda:0:s1",
                priority=1,
                work=ComputeWork(
                    "mech_kernel",
                    (("variant_id", 4),),
                    100,
                    0,
                    3_000_000,
                ),
                correlation=OperationCorrelation(request_ids=("req-hi",)),
            ),
        ),
        completion_operation_ids=("op-lo", "op-hi"),
    )
    rec_b6 = StepRecord(
        0,
        0,
        (
            ScheduledRequest("req-lo", RequestPhase.PREFILL, num_new_tokens=16, context_length=16),
            ScheduledRequest("req-hi", RequestPhase.PREFILL, num_new_tokens=16, context_length=16),
        ),
    )

    def _run_b6(policy):
        rt = CoarseDeviceRuntime(profile, arbitration_policy=policy)
        snk = DeviceRuntimeStepSink(
            cfg_tp1,
            runtime=rt,
            device_service_config=CompactDeviceServiceConfig(
                store=store,
                rank_device_assignments=(RankDeviceAssignment(0, "gpu-0"),),
                selected_device_models=(
                    SelectedDeviceModel(
                        "gpu-0",
                        mech["model"].device_model_id,
                        mech["model_sha"],
                        mech["sig_sha"],
                    ),
                ),
            ),
        )
        clk = VirtualClock()
        snk.bind_clock(clk)
        res = snk(rec_b6, obs_b6)
        return {m.request_id: m.ttft_ps for m in res.request_metrics}

    ttft_identity = _run_b6(IdentityArbitrationPolicy())
    ttft_priority = _run_b6(StrictPriorityArbitrationPolicy())
    b6_pass = (
        ttft_identity == {"req-lo": 2_000_000, "req-hi": 5_000_000}
        and ttft_priority == {"req-lo": 5_000_000, "req-hi": 3_000_000}
    )

    # Refusal controls R1..R8
    # R1: Non-declarative selector rejected
    r1_ok = False
    try:
        bad_sel = canon["selector"].to_obj()
        bad_sel["callback"] = "python:fn"
        validate_typed_record(bad_sel)
    except CalibrationValidationError:
        r1_ok = True

    # R2: Unmatched or ambiguous selector rule rejected
    r2_unmatched = False
    g_unmatched = ExecutionGraph(
        "r2-unmatched",
        0,
        0,
        (
            ExecutionOperation(
                "op0",
                0,
                "cuda:0:s0",
                ComputeWork("unknown_kernel", (("new_tokens", 64),), 10, 10, 100),
            ),
        ),
    )
    ctx_unmatched = DeviceDispatchContext(
        unbound_execution_graph_record(g_unmatched).record_id,
        (RankDeviceAssignment(0, "gpu-0"),),
        (
            SelectedDeviceModel(
                "gpu-0",
                canon["model"].device_model_id,
                canon["model_sha"],
                canon["sig_sha"],
            ),
        ),
    )
    try:
        OperationServiceResolver.resolve(
            g_unmatched,
            None,
            ctx_unmatched,
            store=store,
        )
    except ValueError:
        r2_unmatched = True

    r2_missing_entry = False
    g_missing_entry = ExecutionGraph(
        "r2-missing-entry",
        0,
        0,
        (
            ExecutionOperation(
                "op0",
                0,
                "cuda:0:s0",
                ComputeWork("llm_step", (("new_tokens", 99),), 10, 10, 100),
            ),
        ),
    )
    ctx_missing_entry = DeviceDispatchContext(
        unbound_execution_graph_record(g_missing_entry).record_id,
        (RankDeviceAssignment(0, "gpu-0"),),
        (
            SelectedDeviceModel(
                "gpu-0",
                canon["model"].device_model_id,
                canon["model_sha"],
                canon["sig_sha"],
            ),
        ),
    )
    try:
        OperationServiceResolver.resolve(
            g_missing_entry,
            None,
            ctx_missing_entry,
            store=store,
        )
    except ValueError:
        r2_missing_entry = True
    r2_ok = r2_unmatched and r2_missing_entry

    # R3: external-frontier rejected in batch
    r3_ok = False
    try:
        mech_svc.dispatch_batch(
            (
                ResolvedDeviceServiceRequest(
                    "x",
                    "entry-v1-comp-2ms",
                    ServiceReleaseMode.EXTERNAL_FRONTIER,
                ),
            ),
            0,
            mech_snap,
        )
    except ValueError:
        r3_ok = True

    # R4: nonempty resident_states rejected in v1 batch
    r4_ok = False
    try:
        mech_svc.dispatch_batch(
            (ResolvedDeviceServiceRequest("x", "entry-v1-comp-2ms"),),
            0,
            DeviceServiceSnapshot(
                device_instance_id="gpu-0",
                device_model_sha256=mech["model_sha"],
                registry_sha256=mech["reg_sha"],
                resident_states=(
                    RuntimeResidentState(
                        admission_sequence=0,
                        subject_key="old",
                        service_entry_id="entry-v1-comp-2ms",
                        release_mode=ServiceReleaseMode.WORK_FINISH,
                        current_epoch_index=0,
                        started_at_ps=0,
                        remaining_demands=(
                            ExactRate(0, 1),
                            ExactRate(0, 1),
                            ExactRate(0, 1),
                            ExactRate(1, 1),
                        ),
                    ),
                ),
            ),
        )
    except ValueError:
        r4_ok = True

    # R5: over-capacity lifetime reservation rejected at preflight
    r5_ok = False
    over_entry = DeviceServiceEntryRecord(
        "entry-over-slot",
        DeviceServiceEntry(
            canon["impl_ref"].implementation_id,
            ShapeVector("step-tokens-v1", (256,)),
            (
                ServiceEpochDefinition(
                    DeviceResourceVector(
                        canon["reg_sha"],
                        "nvidia-gh200-sm90a",
                        (3, 0, 10, 100),
                        (True, True, True, True),
                    ),
                    None,
                ),
            ),
        ),
    )
    over_ev = ServiceEntryEvidence(
        "entry-over-slot",
        ServiceEntrySourceSelection.SILICON,
        ("1" * 64,),
        "2" * 64,
        "3" * 64,
        canon["envelope_sha"],
        100,
        ExactRate(0, 1),
    )
    over_model = replace(
        canon["model"],
        service_entries=tuple(
            sorted(
                (*canon["model"].service_entries, over_entry),
                key=lambda r: r.service_entry_id,
            )
        ),
        service_entry_evidence=tuple(
            sorted(
                (*canon["model"].service_entry_evidence, over_ev),
                key=lambda e: e.service_entry_id,
            )
        ),
    )
    over_sha = store.write(over_model.to_obj()).record_id
    over_svc = BatchKernelService(
        over_model,
        device_model_sha256=over_sha,
        registry_sha256=canon["reg_sha"],
        clock_domains_hz={"sm-clock": 1_500_000_000},
    )
    try:
        over_svc.dispatch_batch(
            (ResolvedDeviceServiceRequest("x", "entry-over-slot"),),
            0,
            over_svc.initial_snapshot("gpu-0"),
        )
    except ValueError:
        r5_ok = True

    # R6: Missing clock domain or signed-128 overflow rejected
    r6_clock = False
    try:
        BatchKernelService(
            canon["model"],
            device_model_sha256=canon["model_sha"],
            registry_sha256=canon["reg_sha"],
            clock_domains_hz={},
        )
    except ValueError:
        r6_clock = True
    r6_overflow = False
    try:
        mech_svc.dispatch_batch(
            (ResolvedDeviceServiceRequest("x", "entry-v1-comp-2ms"),),
            SIGNED_128_MAX + 1,
            mech_snap,
        )
    except ValueError:
        r6_overflow = True
    r6_ok = r6_clock and r6_overflow

    # R7: Corrupted BatchKernelServiceResult rolls back atomically on CoarseDeviceRuntime
    rt_r7 = CoarseDeviceRuntime(
        profile,
        batch_kernel_services={0: mech_svc},
        device_instance_ids={0: "gpu-0"},
    )
    snap_r7_before = rt_r7.device_snapshots
    orig_dispatch = mech_svc.dispatch_batch

    def _corrupt_dispatch(requests, common_start_ps, snapshot):
        good = orig_dispatch(requests, common_start_ps, snapshot)
        return replace(
            good,
            device_accounting=replace(
                good.device_accounting,
                served_throughput=(
                    ExactRate(0, 1),
                    ExactRate(0, 1),
                    ExactRate(0, 1),
                    ExactRate(1, 1),
                ),
            ),
        )

    object.__setattr__(mech_svc, "dispatch_batch", _corrupt_dispatch)
    r7_raised = False
    try:
        rt_r7.execute(g_e4, resolved_operation_bindings=bset_e4)
    except ValueError:
        r7_raised = True
    finally:
        object.__setattr__(mech_svc, "dispatch_batch", orig_dispatch)
    r7_ok = (
        r7_raised
        and rt_r7.last_report is None
        and rt_r7.last_batch_service_results == ()
        and rt_r7.device_snapshots == snap_r7_before
    )

    # R8: Candidate model rejected by default + spliced binding set rejected by provenance
    cand_store = ObjectStore(output_dir / "cand_store")
    cand = _populate_canonical_step_model(
        cand_store,
        acceptance_status=DeviceModelAcceptanceStatus.CANDIDATE,
    )
    r8_cand_refused = False
    try:
        DeviceRuntimeStepSink(
            cfg_tp1,
            device_service_config=CompactDeviceServiceConfig(
                store=cand_store,
                rank_device_assignments=(RankDeviceAssignment(0, "gpu-0"),),
                selected_device_models=(
                    SelectedDeviceModel(
                        "gpu-0",
                        cand["model"].device_model_id,
                        cand["model_sha"],
                        cand["sig_sha"],
                    ),
                ),
            ),
        )
    except ValueError:
        r8_cand_refused = True

    r8_splice_refused = False
    try:
        bind_live_device_model_provenance(
            graph=out_e1.graph,
            observations=None,
            lowerer_config=cfg_tp1,
            runtime=CoarseDeviceRuntime(profile),
            provenance_input=CompactDeviceStepProvenanceInput(
                store=store,
                dispatch_context_sha256=observed_digests[
                    "prefill_64_tp1_dispatch_context_sha256"
                ],
                operation_service_binding_set_sha256=bset_e4.dispatch_context_sha256,
                resolved_device_binding_closure_sha256=observed_digests[
                    "prefill_64_tp1_binding_closure_sha256"
                ],
            ),
        )
    except ValueError:
        r8_splice_refused = True
    r8_ok = r8_cand_refused and r8_splice_refused

    g4_pass = (
        res_e4.next_snapshot.resident_states == ()
        and res_e4.device_accounting.served_throughput
        == res_e4.device_accounting.admitted_throughput
        and res_e4.device_accounting.released_reservations
        == res_e4.device_accounting.acquired_reservations
        and r3_ok
        and r4_ok
    )
    g5_pass = e5_pass and r6_ok
    g6_pass = all(row["evidence_class"] == EVIDENCE_CLASS for row in e2_rows)

    guards = {
        "G1": g1_pass,
        "G2": g2_pass,
        "G3": g3_pass,
        "G4": g4_pass,
        "G5": g5_pass,
        "G6": g6_pass,
    }
    exact = {
        "E1": e1_pass,
        "E2": e2_pass,
        "E3": e3_pass,
        "E4": e4_pass,
        "E5": e5_pass,
        "E6": e6_pass,
    }
    behavioral = {
        "B1": b1_pass,
        "B2": b2_pass,
        "B3": b3_pass,
        "B4": b4_pass,
        "B5": b5_pass,
        "B6": b6_pass,
    }
    refusals = {
        "R1": r1_ok,
        "R2": r2_ok,
        "R3": r3_ok,
        "R4": r4_ok,
        "R5": r5_ok,
        "R6": r6_ok,
        "R7": r7_ok,
        "R8": r8_ok,
    }

    if not all(guards.values()):
        verdict = "VOID"
    elif all(exact.values()) and all(behavioral.values()) and all(refusals.values()):
        verdict = "PASS"
    else:
        verdict = "NONVOID"

    summary = {
        "schema": "simllm-study-results-v1",
        "study_id": "batch_kernel_service_step_v1",
        "task_ids": ["COMP-25"],
        "verdict": verdict,
        "freeze_commit": FREEZE_COMMIT,
        "head_commit": head_commit,
        "expectations_lf_sha256": worktree_lf_sha,
        "evidence_class": EVIDENCE_CLASS,
        "counts": {
            "guards": f"{sum(guards.values())}/{len(guards)}",
            "exact": f"{sum(exact.values())}/{len(exact)}",
            "behavioral": f"{sum(behavioral.values())}/{len(behavioral)}",
            "refusals": f"{sum(refusals.values())}/{len(refusals)}",
        },
        "guards": guards,
        "exact_oracles": exact,
        "behavioral_laws": behavioral,
        "refusal_controls": refusals,
        "observed_digests": observed_digests,
        "single_request_cells": e2_rows,
        "sweeps": {
            "clock_scaling_ps": b1_completions,
            "width_scaling_batch_ps": b2_batch,
            "width_scaling_scalar_ps": b2_scalar,
            "arbitration_identity_ttft_ps": ttft_identity,
            "arbitration_priority_ttft_ps": ttft_priority,
        },
    }
    (output_dir / "results.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"VERDICT: {verdict} | "
        f"guards={summary['counts']['guards']} | "
        f"exact={summary['counts']['exact']} | "
        f"behavioral={summary['counts']['behavioral']} | "
        f"refusals={summary['counts']['refusals']}"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = run_study(args.output_dir)
    return 0 if summary["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
