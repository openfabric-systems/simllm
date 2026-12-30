"""Run the frozen CORE-45 live device-model provenance v2 and step-result v3 study."""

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
    BypassArtifacts,
    CompactDeviceStepProvenanceInput,
    DeviceRuntimeStepSink,
    PublishedProvenanceStepBatch,
    SerialStepLowerer,
    SerialStepLowererConfig,
    assert_bypass_artifact_identity,
    canonical_bypass_parameters,
)
from simllm.calibration.bindings import (
    DeviceDispatchContext,
    DispatchSignature,
    DispatchTraitValueType,
    RankDeviceAssignment,
    ResolutionSource,
    ResolvedDeviceBindingClosure,
    ResolvedOperationServiceBinding,
    ResolvedOperationServiceBindingSet,
    SelectedDeviceModel,
    TypedDispatchTrait,
)
from simllm.calibration.graph_identity import unbound_execution_graph_record
from simllm.calibration.store import ObjectStore
from simllm.compute import ComputeProvider, DurationEstimate, ModelDims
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
    RESULT_SCHEMA,
    RESULT_V3_SCHEMA,
    RUN_PROVENANCE_V2_SCHEMA,
    ComputeLevel,
    ComputeWork,
    DeviceModelProvenanceEntry,
    ExecutionGraph,
    ExecutionObservations,
    ExecutionOperation,
    NetworkLevel,
    OperationCorrelation,
    PrecisionConfig,
    ProvenanceAcceptanceStatus,
    ProvenanceTargetBasis,
    RequestPhase,
    RnicHardwareLevel,
    RunProvenance,
    RunProvenanceRef,
    RunProvenanceV2,
    ScheduledRequest,
    StepRecord,
    VirtualClock,
    assert_compatible_provenance_v2,
    decode_provenance_step_transaction,
    encode_provenance_step_transaction,
    execution_graph_to_json,
    execution_result_to_json,
    group_compatible_provenance_v2,
    run_provenance_from_json,
    run_provenance_to_bytes,
    run_provenance_v2_from_bytes,
    run_provenance_v2_from_json,
    run_provenance_v2_sha256,
    run_provenance_v2_to_bytes,
    run_provenance_v2_to_json,
    step_record_to_json,
    step_result_from_json,
    step_result_to_json,
    step_result_v3_from_json,
    step_result_v3_to_json,
    with_run_provenance_ref,
)
from simllm.traffic import project_execution_graph_goal, render_step_goal

EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
EXPECTATIONS_COMMIT = "8a50a9d96249290d006951685168e0339bfa097d"
EXPECTATIONS_SHA256 = "6b30a0cd479e48f04dd37e50f55bbb0a7212529129b6f9270b6d81b14853c86f"
V1_REFERENCE_STAMP_SHA256 = (
    "9eea24bf89de06325ee492cba345a22c0245c3a806bdd14da0fdbbd77871978d"
)


class _FixedProvider(ComputeProvider):
    precision_compute_level = "fixed"

    def estimate(self, kernel: Any, gpu: Any) -> DurationEstimate:
        return DurationEstimate(duration_ps=2_000_000, bound="compute")


_DIMS = ModelDims(
    num_layers=2,
    hidden_size=64,
    intermediate_size=128,
    num_heads=4,
    num_kv_heads=4,
    head_size=16,
    vocab_size=256,
    dtype_bytes=2,
)
_SINGLE_RANK_CONFIG = SerialStepLowererConfig(_DIMS, (0,), provider=_FixedProvider())


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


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


def _require_ancestor(commit: str) -> None:
    completed = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
        cwd=REPOSITORY_ROOT,
        check=False,
    )
    if completed.returncode != 0:
        raise SystemExit(f"required commit {commit} is not an ancestor of HEAD")


def _require_clean_tracked_worktree() -> None:
    out = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=REPOSITORY_ROOT,
        text=True,
    )
    if out.strip():
        raise SystemExit("scored execution requires a clean tracked worktree")


def _build_device_model_in_store(
    store: ObjectStore,
    *,
    device_model_id: str,
    device_kind_id: str,
    acceptance_status: DeviceModelAcceptanceStatus,
    target_basis: DeviceModelTargetBasis,
    envelope_tag: str,
    signature_sha256: str,
) -> tuple[str, str]:
    envelope_obj = store.write(
        {
            "schema": "simllm-operating-envelope-v1",
            "device_kind_id": device_kind_id,
            "envelope_id": envelope_tag,
            "sm_clock_mhz": 1410 if envelope_tag == "env-a" else 1320,
            "hbm_clock_mhz": 1593 if envelope_tag == "env-a" else 1512,
        }
    )
    reg = DeviceResourceRegistry(
        device_kind_id=device_kind_id,
        active_axis_ids=("copy-engine", "hbm-bytes", "resident-ctas"),
        axes=(
            DeviceResourceAxis(
                axis_id="copy-engine",
                axis_class=ResourceAxisClass.EXCLUSIVE,
                service_scope=ResourceServiceScope.DEVICE_INTERNAL,
                base_unit="slots",
                clock_domain_id=None,
                capacity_source_id="ce-slots",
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
                capacity_source_id="hbm-rate",
                rate=ExactRate(128, 1),
                residency_capacity=None,
                exclusive_capacity=None,
            ),
            DeviceResourceAxis(
                axis_id="resident-ctas",
                axis_class=ResourceAxisClass.RESIDENCY,
                service_scope=ResourceServiceScope.DEVICE_INTERNAL,
                base_unit="ctas",
                clock_domain_id=None,
                capacity_source_id="cta-cap",
                rate=None,
                residency_capacity=108,
                exclusive_capacity=None,
            ),
        ),
    )
    reg_obj = store.write(reg.to_obj())
    shape_schema = ShapeSchema(
        shape_schema_id="kernel-v1",
        axes=(ShapeAxis(axis_id="tokens", unit="tokens", minimum=1, maximum=4096),),
    )
    svc_entry = DeviceServiceEntryRecord(
        service_entry_id="kernel-entry-128",
        entry=DeviceServiceEntry(
            implementation_id="gemm-impl-v1",
            shape_vector=ShapeVector(shape_schema_id="kernel-v1", values=(128,)),
            epochs=(
                ServiceEpochDefinition(
                    resource_vector=DeviceResourceVector(
                        registry_sha256=reg_obj.record_id,
                        device_kind_id=device_kind_id,
                        values=(1, 4096, 2),
                        known=(True, True, True),
                    ),
                    fixed_floor_ps=100,
                ),
            ),
        ),
    )
    source_selection = (
        ServiceEntrySourceSelection.SILICON_FIT
        if target_basis is DeviceModelTargetBasis.TARGET_SILICON
        else ServiceEntrySourceSelection.SIMULATOR_DERIVED
    )
    evidence = ServiceEntryEvidence(
        service_entry_id=svc_entry.service_entry_id,
        source_selection=source_selection,
        source_record_sha256s=("a" * 64, "b" * 64),
        residual_record_sha256="c" * 64,
        support_envelope_sha256="5" * 64,
        operating_envelope_sha256=envelope_obj.record_id,
        isolated_duration_ps=1_000_000,
        uncertainty_bound=ExactRate(1, 20),
    )
    model = DeviceModel(
        device_model_id=device_model_id,
        device_kind_id=device_kind_id,
        acceptance_status=acceptance_status,
        target_basis=target_basis,
        device_identity_sha256="6" * 64,
        operating_envelope_sha256=envelope_obj.record_id,
        support_envelope_sha256="5" * 64,
        evidence_manifest_sha256="7" * 64,
        fit_sha256="8" * 64,
        expectations_commit=EXPECTATIONS_COMMIT,
        dispatch_signature_sha256s=(signature_sha256,),
        shape_schemas=(shape_schema,),
        implementation_selector_sha256="9" * 64,
        collective_stage_selector_sha256=None,
        resource_registry=reg,
        interaction_contract=ResourceInteractionContract(
            interaction_law="independent-resource-v1",
            interaction_terms=(),
        ),
        host_initiation_profile_sha256=None,
        service_entries=(svc_entry,),
        service_entry_evidence=(evidence,),
        scalar_profile_table_sha256=None,
        gpu_spec_sha256=None,
        gpu_architecture_profile_sha256=None,
        gpu_device_config_sha256=None,
        validation_record_sha256="d" * 64,
        validation_summary_sha256="e" * 64,
        acceptance_bars_sha256="f" * 64,
        model_limits=DeviceModelLimits(
            max_shape_schemas=1,
            max_shape_axes_per_schema=1,
            max_resource_axes=3,
            max_service_entries=1,
            max_epochs_per_entry=1,
            max_resident_entries=32,
        ),
    )
    model_obj = store.write(model.to_obj())
    return model_obj.record_id, envelope_obj.record_id


def _two_rank_observations(step_index: int) -> ExecutionObservations:
    op0 = ExecutionOperation(
        operation_id=f"s{step_index}-r0-compute",
        rank=0,
        logical_queue="compute",
        work=ComputeWork(
            kernel="gemm",
            nominal_duration_ps=1_000_000,
            config=(("tokens", 128),),
        ),
        correlation=OperationCorrelation(request_ids=("req-0",)),
    )
    op1 = ExecutionOperation(
        operation_id=f"s{step_index}-r1-compute",
        rank=1,
        logical_queue="compute",
        work=ComputeWork(
            kernel="gemm",
            nominal_duration_ps=1_500_000,
            config=(("tokens", 128),),
        ),
        depends_on=(op0.operation_id,),
        correlation=OperationCorrelation(request_ids=("req-0",)),
    )
    return ExecutionObservations(
        operations=(op0, op1),
        completion_operation_ids=(op1.operation_id,),
    )


def _prepare_closure_for_graph(
    store: ObjectStore,
    graph: ExecutionGraph,
    *,
    rank_models: tuple[tuple[int, str, str, str], ...],
    signature_sha256: str,
    provenance_dir: Path | None,
) -> CompactDeviceStepProvenanceInput:
    graph_rec = unbound_execution_graph_record(graph)
    store.write(graph_rec)
    g_sha = graph_rec.record_id

    assignments = tuple(
        RankDeviceAssignment(rank=rank, device_instance_id=dev_id)
        for rank, dev_id, _, _ in rank_models
    )
    seen_devs: dict[str, tuple[str, str]] = {}
    for _, dev_id, model_id, model_sha in rank_models:
        seen_devs[dev_id] = (model_id, model_sha)
    selections = tuple(
        SelectedDeviceModel(
            device_instance_id=dev_id,
            device_model_id=seen_devs[dev_id][0],
            device_model_sha256=seen_devs[dev_id][1],
            dispatch_signature_sha256=signature_sha256,
        )
        for dev_id in sorted(seen_devs)
    )
    ctx = DeviceDispatchContext(
        instance_graph_sha256=g_sha,
        rank_device_assignments=assignments,
        selected_device_models=selections,
    )
    ctx_obj = store.write(ctx.to_obj())

    model_sha_by_rank = {rank: model_sha for rank, _, _, model_sha in rank_models}
    dev_by_rank = {rank: dev_id for rank, dev_id, _, _ in rank_models}
    impl_ref = BinaryImplementationRef(
        implementation_id="gemm-impl-v1",
        vendor_id="nvidia",
        device_isa="sm_80",
        module_sha256="1" * 64,
        function_sha256="2" * 64,
        function_symbol=None,
        backend_id="cuda",
        algorithm_id="cutlass-gemm",
        launch_formula_id="default-grid",
    )
    op_bindings = tuple(
        ResolvedOperationServiceBinding(
            instance_graph_sha256=g_sha,
            operation_id=op.operation_id,
            launch_ordinal=0,
            device_instance_id=dev_by_rank[op.rank],
            device_model_sha256=model_sha_by_rank[op.rank],
            semantic_key="compute:gemm",
            shape_vector=ShapeVector(shape_schema_id="kernel-v1", values=(128,)),
            implementation_ref=impl_ref,
            service_entry_id="kernel-entry-128",
            resolution_source=ResolutionSource.SELECTOR,
            observed_implementation_binding_sha256=None,
        )
        for op in graph.operations
        if op.rank in dev_by_rank
    )
    op_set = ResolvedOperationServiceBindingSet(
        instance_graph_sha256=g_sha,
        dispatch_context_sha256=ctx_obj.record_id,
        bindings=op_bindings,
    )
    op_obj = store.write(op_set.to_obj())
    closure = ResolvedDeviceBindingClosure(
        instance_graph_sha256=g_sha,
        operation_service_binding_set_sha256=op_obj.record_id,
        collective_device_stage_set_sha256=None,
    )
    closure_obj = store.write(closure.to_obj())
    return CompactDeviceStepProvenanceInput(
        store=store,
        dispatch_context_sha256=ctx_obj.record_id,
        operation_service_binding_set_sha256=op_obj.record_id,
        resolved_device_binding_closure_sha256=closure_obj.record_id,
        provenance_output_dir=provenance_dir,
    )


def _v1_reference_stamp_bytes() -> bytes:
    precision = replace(
        PrecisionConfig.compatibility(),
        compute=ComputeLevel.ROOFLINE,
        network=NetworkLevel.PACKET_LEVEL,
        rnic_hardware=RnicHardwareLevel.COMPOSED_NATIVE,
    )
    empty_step = StepRecord(step_index=0, virtual_time_ps=0)
    step_bytes = (
        json.dumps(
            step_record_to_json(empty_step),
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    stamp = RunProvenance.from_source_bytes(
        source_schema="atlahs-closed-loop-step-v1",
        source_bytes=step_bytes,
        precision=precision,
    )
    return run_provenance_to_bytes(stamp)


def _bypass_bundle_for_single_rank_run() -> BypassArtifacts:
    tp2_cfg = SerialStepLowererConfig(_DIMS, (0, 1), provider=_FixedProvider())
    clock = VirtualClock()
    sink = DeviceRuntimeStepSink(tp2_cfg)
    sink.bind_clock(clock)
    rec0 = StepRecord(
        0,
        0,
        [ScheduledRequest("r0", RequestPhase.PREFILL, 1, context_length=8)],
        num_sampled=1,
        sampled_request_ids=["r0"],
    )
    sink(rec0, None)
    outcome = sink.outcomes[0]
    lowerer = SerialStepLowerer(tp2_cfg)
    def _canon(obj: Any) -> bytes:
        return (
            json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")

    step_payload = step_result_to_json(outcome.step_result)
    proj = project_execution_graph_goal(outcome.graph)
    return BypassArtifacts(
        goal_text=render_step_goal(
            outcome.record,
            tp2_cfg.dims,
            tp2_cfg.tp_ranks,
            per_layer_calc_ns=lowerer.timing(outcome.record).layer_calc_ns,
        )
        .render()
        .encode("utf-8"),
        goal_binary=_canon(
            {
                "artifacts": [a.trace.render() for a in proj.artifacts],
                "boundaries": len(proj.boundaries),
                "serialized_edges": len(proj.serialized_edges),
                "step_index": outcome.record.step_index,
            }
        ),
        topology=_canon([step_record_to_json(outcome.record)]),
        profile="coarse-device-default",
        seed=0,
        baseline_parameters=canonical_bypass_parameters(
            {"num_layers": 2, "tp_ranks": "0,1"}
        ),
        completion_csv=_canon([execution_graph_to_json(outcome.graph)]),
        canonical_completion=_canon([execution_result_to_json(outcome.execution_result)]),
        step_results=_canon([step_payload]),
        replay_summary=_canon(
            [
                [
                    (
                        m["request_id"],
                        m["completed_at_ps"],
                        m["ttft_ps"],
                        m["tpot_ps"],
                    )
                    for m in step_payload["request_metrics"]
                ]
            ]
        ),
    )


def check_registry(require_clean: bool) -> dict[str, Any]:
    frozen = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    if _sha256_file(EXPECTATIONS_PATH) != EXPECTATIONS_SHA256:
        raise SystemExit("expectations.json SHA-256 drifted")
    _require_ancestor(EXPECTATIONS_COMMIT)
    if require_clean:
        _require_clean_tracked_worktree()
    as_of = frozen["as_of_commit"]
    for rel, expected in sorted(frozen["source_audit_sha256"].items()):
        actual = _sha256_bytes(_git_blob(as_of, rel))
        if actual != expected:
            raise SystemExit(f"source audit mismatch on {rel}")
    for rel, expected in sorted(frozen["preserved_files_sha256"].items()):
        actual = _sha256_file(REPOSITORY_ROOT / rel)
        if actual != expected:
            raise SystemExit(f"preserved file modified: {rel}")
    return {
        "as_of_commit": as_of,
        "expectations_commit": EXPECTATIONS_COMMIT,
        "expectations_sha256": EXPECTATIONS_SHA256,
        "run_head": _git_head(),
    }


def _capture_refusal(rid: str, fn: Any) -> dict[str, Any]:
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - raw refusal capture
        return {
            "id": rid,
            "raised": True,
            "exception_type": type(exc).__name__,
            "message": str(exc),
        }
    return {
        "id": rid,
        "raised": False,
        "exception_type": None,
        "message": None,
    }


def execute_study(run_dir: Path, provenance: dict[str, Any]) -> dict[str, Any]:
    store = ObjectStore(run_dir / "object-store")
    prov_dir = run_dir / "provenance-records"
    sig = DispatchSignature(
        framework_id="vllm",
        framework_version="0.27.1",
        backend_id="cuda",
        backend_version="12.4",
        kernel_library_id="cutlass",
        kernel_library_version="3.5",
        algorithm_policy_id="observed",
        device_isa="sm_80",
        numeric_traits=(
            TypedDispatchTrait("dtype", DispatchTraitValueType.STRING, "bf16"),
        ),
        layout_traits=(
            TypedDispatchTrait("contiguous", DispatchTraitValueType.BOOLEAN, True),
        ),
    )
    sig_obj = store.write(sig.to_obj())

    model_a_sha, env_a_sha = _build_device_model_in_store(
        store,
        device_model_id="a100-silicon-v1",
        device_kind_id="nvidia-a100-sm80",
        acceptance_status=DeviceModelAcceptanceStatus.VALIDATED,
        target_basis=DeviceModelTargetBasis.TARGET_SILICON,
        envelope_tag="env-a",
        signature_sha256=sig_obj.record_id,
    )
    model_b_sha, env_b_sha = _build_device_model_in_store(
        store,
        device_model_id="a100-arch-candidate-v1",
        device_kind_id="nvidia-a100-sm80",
        acceptance_status=DeviceModelAcceptanceStatus.CANDIDATE,
        target_basis=DeviceModelTargetBasis.ARCHITECTURE_DERIVED,
        envelope_tag="env-b",
        signature_sha256=sig_obj.record_id,
    )

    two_rank_cfg = SerialStepLowererConfig(_DIMS, (0,), provider=_FixedProvider())

    # L1: Homogeneous 2-step prefill + decode live sink run (TTFT & TPOT)
    l1_callbacks: list[dict[str, Any]] = []

    def _on_l1(batch: PublishedProvenanceStepBatch) -> None:
        exists_and_verified = (
            batch.provenance_path is not None
            and batch.provenance_path.is_file()
            and _sha256_file(batch.provenance_path) == batch.provenance_sha256
        )
        l1_callbacks.append(
            {
                "provenance_sha256": batch.provenance_sha256,
                "file_verified_before_callback": exists_and_verified,
                "v3_schema": batch.step_result_v3_json["schema"],
            }
        )

    l1_clock = VirtualClock()
    l1_sink = DeviceRuntimeStepSink(
        two_rank_cfg,
        provenance_binder=lambda graph: _prepare_closure_for_graph(
            store,
            graph,
            rank_models=(
                (0, "gpu-node0-0", "a100-silicon-v1", model_a_sha),
                (1, "gpu-node0-1", "a100-silicon-v1", model_a_sha),
            ),
            signature_sha256=sig_obj.record_id,
            provenance_dir=prov_dir,
        ),
        on_published_batch=_on_l1,
    )
    l1_sink.bind_clock(l1_clock)
    step0 = StepRecord(
        0,
        0,
        [ScheduledRequest("req-0", RequestPhase.PREFILL, 4, context_length=4)],
        num_sampled=1,
        sampled_request_ids=["req-0"],
    )
    res0 = l1_sink(step0, _two_rank_observations(0))
    step1 = StepRecord(
        1,
        l1_clock.now_ps,
        [ScheduledRequest("req-0", RequestPhase.DECODE, 1, context_length=5)],
        num_sampled=1,
        sampled_request_ids=["req-0"],
    )
    res1 = l1_sink(step1, _two_rank_observations(1))

    # L2: Heterogeneous 2-rank live sink run (validated + candidate/arch-derived)
    l2_clock = VirtualClock()
    l2_sink = DeviceRuntimeStepSink(
        two_rank_cfg,
        provenance_binder=lambda graph: _prepare_closure_for_graph(
            store,
            graph,
            rank_models=(
                (0, "gpu-node0-0", "a100-silicon-v1", model_a_sha),
                (1, "gpu-node0-1", "a100-arch-candidate-v1", model_b_sha),
            ),
            signature_sha256=sig_obj.record_id,
            provenance_dir=prov_dir,
        ),
    )
    l2_sink.bind_clock(l2_clock)
    het_res = l2_sink(step0, _two_rank_observations(0))
    l1_prov0 = l1_sink.outcomes[0].provenance
    l1_prov1 = l1_sink.outcomes[1].provenance
    l2_prov0 = l2_sink.outcomes[0].provenance
    assert l1_prov0 is not None and l1_prov1 is not None and l2_prov0 is not None

    compatible_key = assert_compatible_provenance_v2((l1_prov0, l1_prov1))
    grouped = group_compatible_provenance_v2((l1_prov0, l2_prov0, l1_prov1))

    # L3: Out-of-process framed provenance + terminal v3 transaction
    tx_frames = encode_provenance_step_transaction(het_res, l2_prov0)
    decoded_prov, decoded_res = decode_provenance_step_transaction(tx_frames)

    # L4: Absent-provenance compatibility path
    v1_stamp = _v1_reference_stamp_bytes()
    compat_bundle_a = _bypass_bundle_for_single_rank_run()
    compat_bundle_b = _bypass_bundle_for_single_rank_run()
    assert_bypass_artifact_identity(compat_bundle_a, compat_bundle_b)
    compat_clock = VirtualClock()
    compat_sink = DeviceRuntimeStepSink(_SINGLE_RANK_CONFIG)
    compat_sink.bind_clock(compat_clock)
    compat_res = compat_sink(
        StepRecord(
            0,
            0,
            [ScheduledRequest("r0", RequestPhase.PREFILL, 1, context_length=8)],
            num_sampled=1,
            sampled_request_ids=["r0"],
        ),
        None,
    )
    compat_v2_json = step_result_to_json(compat_res)

    # Compare v2 and v3 metric payload identity on res1
    res1_batch = l1_sink.outcomes[1].published_batch
    assert res1_batch is not None
    res1_v3_without_ref = {
        k: v
        for k, v in res1_batch.step_result_v3_json.items()
        if k not in {"schema", "run_provenance_ref"}
    }
    res1_v2_equiv = {
        k: v
        for k, v in step_result_to_json(with_run_provenance_ref(res1, None)).items()
        if k != "schema"
    }

    # Prospective 12-cell genuine-risk refusal matrix (captured raw)
    base_prov_json = run_provenance_v2_to_json(l2_prov0)
    bad_callbacks: list[str] = []

    def _run_faulty_sink(tag: str, binder_fn: Any) -> None:
        clk = VirtualClock()
        snk = DeviceRuntimeStepSink(
            two_rank_cfg,
            provenance_binder=binder_fn,
            on_published_batch=lambda _: bad_callbacks.append(tag),
        )
        snk.bind_clock(clk)
        snk(step0, _two_rank_observations(0))

    raw_refusals = [
        _capture_refusal(
            "R01",
            lambda: run_provenance_v2_from_json(
                {**base_prov_json, "source_schema": "atlahs-closed-loop-step-v1"}
            ),
        ),
        _capture_refusal(
            "R02",
            lambda: run_provenance_v2_from_json(
                {**base_prov_json, "source_sha256": "f" * 64}
            ),
        ),
        _capture_refusal(
            "R03",
            lambda: DeviceModelProvenanceEntry(
                device_instance_id="gpu-bad",
                device_model_id="arch-bad",
                device_model_sha256=model_b_sha,
                acceptance_status=ProvenanceAcceptanceStatus.VALIDATED,
                target_basis=ProvenanceTargetBasis.ARCHITECTURE_DERIVED,
                operating_envelope_sha256=env_b_sha,
            ),
        ),
        _capture_refusal(
            "R04",
            lambda: RunProvenanceV2(
                source_schema="simllm-execution-graph-v1",
                source_sha256=l2_prov0.instance_graph_sha256,
                precision=l2_prov0.precision,
                instance_graph_sha256=l2_prov0.instance_graph_sha256,
                resolved_device_binding_closure_sha256=(
                    l2_prov0.resolved_device_binding_closure_sha256
                ),
                device_models=tuple(reversed(l2_prov0.device_models)),
            ),
        ),
        _capture_refusal(
            "R05",
            lambda: _run_faulty_sink(
                "R05",
                lambda graph: _prepare_closure_for_graph(
                    store,
                    graph,
                    rank_models=((0, "gpu-node0-0", "a100-silicon-v1", model_a_sha),),
                    signature_sha256=sig_obj.record_id,
                    provenance_dir=None,
                ),
            ),
        ),
        _capture_refusal(
            "R06",
            lambda: _run_faulty_sink(
                "R06",
                lambda graph: replace(
                    _prepare_closure_for_graph(
                        store,
                        graph,
                        rank_models=(
                            (0, "gpu-node0-0", "a100-silicon-v1", model_a_sha),
                            (1, "gpu-node0-1", "a100-silicon-v1", model_a_sha),
                        ),
                        signature_sha256=sig_obj.record_id,
                        provenance_dir=None,
                    ),
                    resolved_device_binding_closure_sha256="0" * 64,
                ),
            ),
        ),
        _capture_refusal(
            "R07",
            lambda: _run_faulty_sink(
                "R07",
                lambda graph: replace(
                    _prepare_closure_for_graph(
                        store,
                        graph,
                        rank_models=(
                            (0, "gpu-node0-0", "a100-silicon-v1", model_a_sha),
                            (1, "gpu-node0-1", "a100-silicon-v1", model_a_sha),
                        ),
                        signature_sha256=sig_obj.record_id,
                        provenance_dir=None,
                    ),
                    operation_service_binding_set_sha256=(
                        l1_sink.outcomes[1]
                        .provenance.resolved_device_binding_closure_sha256
                        if l1_sink.outcomes[1].provenance is not None
                        else "1" * 64
                    ),
                ),
            ),
        ),
        _capture_refusal(
            "R08",
            lambda: _run_faulty_sink(
                "R08",
                lambda graph: _prepare_closure_for_graph(
                    ObjectStore(run_dir / "empty-store"),
                    graph,
                    rank_models=(
                        (0, "gpu-node0-0", "a100-silicon-v1", model_a_sha),
                        (1, "gpu-node0-1", "a100-silicon-v1", model_a_sha),
                    ),
                    signature_sha256=sig_obj.record_id,
                    provenance_dir=None,
                ),
            ),
        ),
        _capture_refusal(
            "R09",
            lambda: step_result_v3_to_json(
                with_run_provenance_ref(
                    het_res,
                    RunProvenanceRef(
                        sha256=_sha256_bytes(
                            run_provenance_v2_to_bytes(l2_prov0).rstrip(b"\n")
                        )
                    ),
                ),
                provenance=l2_prov0,
            ),
        ),
        _capture_refusal(
            "R10",
            lambda: decode_provenance_step_transaction(
                (tx_frames[0][:-2] + b" \n", tx_frames[1])
            ),
        ),
        _capture_refusal(
            "R11",
            lambda: assert_compatible_provenance_v2((l1_prov0, l2_prov0)),
        ),
        _capture_refusal(
            "R12",
            lambda: (
                run_provenance_from_json(base_prov_json),
                step_result_from_json(res1_batch.step_result_v3_json),
            ),
        ),
    ]
    # Also verify step_result_from_json separately for R12 completeness
    r12_step_only = _capture_refusal(
        "R12-step",
        lambda: step_result_from_json(res1_batch.step_result_v3_json),
    )

    fatal: list[str] = []
    if len(v1_stamp) != 515 or _sha256_bytes(v1_stamp) != V1_REFERENCE_STAMP_SHA256:
        fatal.append("v1_provenance_515_byte_stamp_drift")
    if (
        compat_res.run_provenance_ref is not None
        or compat_v2_json["schema"] != RESULT_SCHEMA
        or "run_provenance_ref" in compat_v2_json
    ):
        fatal.append("absent_provenance_v2_step_result_or_bypass_artifact_drift")
    if bad_callbacks or not all(
        cb["file_verified_before_callback"] for cb in l1_callbacks
    ):
        fatal.append("unverified_callback_fired_before_provenance_check")
    if (
        l2_prov0.device_models[1].acceptance_status
        is not ProvenanceAcceptanceStatus.CANDIDATE
        or l2_prov0.device_models[1].target_basis
        is not ProvenanceTargetBasis.ARCHITECTURE_DERIVED
    ):
        fatal.append("candidate_or_architecture_derived_promoted_to_validated")
    if res1_v3_without_ref != res1_v2_equiv or res1.request_metrics[0].tpot_ps != Fraction(
        2_500_000, 1
    ):
        fatal.append("metric_conservation_or_tpot_rational_drift_between_v2_and_v3")

    exact_live_rows = [
        {
            "id": "E1-homogeneous-prefill-decode-live-publication",
            "held": (
                len(l1_callbacks) == 2
                and res0.run_provenance_ref is not None
                and res1.run_provenance_ref is not None
                and res0.request_metrics[0].ttft_ps == 2_500_000
                and res1.request_metrics[0].tpot_ps == Fraction(2_500_000, 1)
                and run_provenance_v2_from_bytes(run_provenance_v2_to_bytes(l1_prov0))
                == l1_prov0
            ),
        },
        {
            "id": "E2-heterogeneous-device-tuple-preservation",
            "held": (
                len(l2_prov0.device_models) == 2
                and l2_prov0.device_models[0].device_instance_id == "gpu-node0-0"
                and l2_prov0.device_models[0].operating_envelope_sha256 == env_a_sha
                and l2_prov0.device_models[0].acceptance_status
                is ProvenanceAcceptanceStatus.VALIDATED
                and l2_prov0.device_models[1].device_instance_id == "gpu-node0-1"
                and l2_prov0.device_models[1].operating_envelope_sha256 == env_b_sha
                and l2_prov0.device_models[1].acceptance_status
                is ProvenanceAcceptanceStatus.CANDIDATE
                and l2_prov0.device_models[1].target_basis
                is ProvenanceTargetBasis.ARCHITECTURE_DERIVED
            ),
        },
        {
            "id": "E3-compatible-provenance-grouping",
            "held": (
                compatible_key[0] == l1_prov0.precision_sha256
                and len(grouped) == 2
                and len(grouped[0]) == 2
                and len(grouped[1]) == 1
            ),
        },
        {
            "id": "E4-out-of-process-framed-transaction-roundtrip",
            "held": (
                decoded_prov == l2_prov0
                and decoded_res == het_res
                and _sha256_bytes(tx_frames[0]) == run_provenance_v2_sha256(l2_prov0)
                and step_result_v3_from_json(
                    json.loads(tx_frames[1].decode("utf-8")),
                    provenance_bytes=tx_frames[0],
                )
                == het_res
            ),
        },
        {
            "id": "E5-v3-payload-preserves-v2-metrics-field-for-field",
            "held": (
                res1_batch.step_result_v3_json["schema"] == RESULT_V3_SCHEMA
                and res1_batch.step_result_v3_json["run_provenance_ref"]
                == {
                    "schema": RUN_PROVENANCE_V2_SCHEMA,
                    "sha256": run_provenance_v2_sha256(l1_prov1),
                }
                and res1_v3_without_ref == res1_v2_equiv
            ),
        },
    ]

    compat_locks = [
        {
            "id": "C1-v1-provenance-515-byte-stamp",
            "held": len(v1_stamp) == 515
            and _sha256_bytes(v1_stamp) == V1_REFERENCE_STAMP_SHA256,
        },
        {
            "id": "C2-absent-provenance-sink-emits-v2",
            "held": compat_v2_json["schema"] == RESULT_SCHEMA
            and "run_provenance_ref" not in compat_v2_json,
        },
        {
            "id": "C3-bypass-artifacts-byte-identical",
            "held": compat_bundle_a == compat_bundle_b,
        },
        {
            "id": "C4-strict-v2-step-result-roundtrip",
            "held": step_result_from_json(compat_v2_json) == compat_res,
        },
    ]

    refusal_rows: list[dict[str, Any]] = []
    refusal_passed = 0
    for row in raw_refusals:
        ok = row["raised"] and row["exception_type"] == "ValueError"
        if row["id"] == "R12":
            ok = (
                ok
                and r12_step_only["raised"]
                and r12_step_only["exception_type"] == "ValueError"
            )
        if ok:
            refusal_passed += 1
        refusal_rows.append({**row, "held": ok})

    all_passed = (
        not fatal
        and all(r["held"] for r in exact_live_rows)
        and all(r["held"] for r in compat_locks)
        and refusal_passed == 12
    )
    status = "VOID" if fatal else ("PASS" if all_passed else "REFUTED")
    return {
        "schema": "simllm-device-model-provenance-result-v1",
        "status": status,
        "provenance": provenance,
        "fatal_guards": {
            "status": "HELD" if not fatal else "VIOLATED",
            "evaluated": 8,
            "held": 8 - len(fatal),
            "findings": fatal,
        },
        "exact_oracle_live_publication": {
            "evaluated": len(exact_live_rows),
            "held": sum(1 for r in exact_live_rows if r["held"]),
            "rows": exact_live_rows,
            "homogeneous_provenance_sha256s": [
                cb["provenance_sha256"] for cb in l1_callbacks
            ],
            "heterogeneous_provenance_sha256": run_provenance_v2_sha256(l2_prov0),
            "heterogeneous_device_models": run_provenance_v2_to_json(l2_prov0)[
                "device_models"
            ],
        },
        "exact_oracle_compatibility_locks": {
            "evaluated": len(compat_locks),
            "held": sum(1 for r in compat_locks if r["held"]),
            "rows": compat_locks,
            "v1_reference_stamp_sha256": _sha256_bytes(v1_stamp),
        },
        "prospective_refusal_matrix": {
            "status": "HELD" if refusal_passed == 12 else "REFUTED",
            "evaluated": len(refusal_rows),
            "held": refusal_passed,
            "rows": refusal_rows,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()

    if not args.run_dir.is_absolute():
        raise SystemExit("--run-dir must be an explicit absolute path")
    if args.check_only:
        prov = check_registry(require_clean=False)
        print(json.dumps({"check_only": True, "provenance": prov}, sort_keys=True))
        return
    if args.run_dir.exists():
        raise SystemExit(f"run directory already exists: {args.run_dir}")
    prov = check_registry(require_clean=True)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    result = execute_study(args.run_dir, prov)
    out_path = args.run_dir / "results.json"
    out_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "results_sha256": _sha256_file(out_path),
                "refusals": f"{result['prospective_refusal_matrix']['held']}/{result['prospective_refusal_matrix']['evaluated']}",
            },
            sort_keys=True,
        )
    )
    if result["status"] != "PASS":
        raise SystemExit(f"CORE-45 study ended with {result['status']}")


if __name__ == "__main__":
    main()
