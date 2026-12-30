"""End-to-end and critical-region theoretical closeness and slowdown CI gate.

Verifies closed-form physical and queueing invariants (0 ps, 0 byte, 0 FLOP,
and 0 cycle residuals where analytical closed forms exist, plus tight fairness
and capacity-borrowing bounds) alongside O(N) scaling ratios and C-extension
speedup guards so CI catches both silent fidelity drift and runtime slowdowns.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simllm.backends import (
    DeviceRuntimeStepSink,
    SerialStepLowerer,
    SerialStepLowererConfig,
)
from simllm.backends.htsim_nvlink import (
    NvlinkAlignedOptions,
    NvlinkFifoPlacement,
    NvlinkSwitchArbitration,
    NvlinkSwitchConfig,
    NvlinkSwitchMode,
    NvlinkTransfer,
    load_nvlink_candidate_profile,
)
from simllm.backends.nvlink_runtime import (
    NvlinkCausalEngine,
    NvlinkPhysicalBinding,
)
from simllm.backends.nvswitch import NativeSwitch
from simllm.backends.peer_step import PeerPacketConfig
from simllm.backends.step_attribution import HtsimRequestMetricReducer
from simllm.backends.step_sink import HtsimStepSink, HtsimStepSinkConfig
from simllm.calibration.bindings import (
    DispatchSignature,
    DispatchTraitValueType,
    ImplementationSelector,
    ImplementationSelectorRule,
    TypedDispatchTrait,
)
from simllm.calibration.store import ObjectStore
from simllm.compute import (
    BatchKernelService,
    ComputeProvider,
    DurationEstimate,
    Feasibility,
    IncrementalDeviceService,
    ModelDims,
    ResolvedDeviceServiceRequest,
    ServiceFactEvent,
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
from simllm.compute.exact_work import (
    FLOAT53_EXACT_INT_LIMIT,
    verify_exact_family_work_sum,
)
from simllm.compute.gpu_model import MemorySpace
from simllm.compute.hybrid import HybridModelDims
from simllm.compute.nccl import nccl_ring_allreduce_launch
from simllm.core import (
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CollectiveWork,
    CompletionReducer,
    KvPoolSpec,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    StepResult,
    VirtualClock,
)
from simllm.core.authority import check_completion_event_projection
from simllm.core.runtime import (
    RnicAuthorityMode,
    SemanticWqeSubmission,
    WqeLifecycleProjection,
)
from simllm.deploy import (
    EstimateStamp,
    EvidenceClass,
    NamedTermEstimate,
    SurrogateLoopConfig,
    SurrogateQueuePolicy,
    SurrogateRequest,
    SurrogateReserveMode,
    SurrogateServingLoop,
    SurrogateStopPolicy,
    TermEstimate,
    native_loop_accel_available,
    surrogate_loop_stamp,
)
from simllm.placement import (
    FabricLink,
    FabricNodePlacement,
    FabricTopologyManifest,
    GpuFabricPlacement,
    PeerFabric,
    PeerPortPlacement,
    PeerRoute,
    PlacementManifest,
    RankPlacement,
    dgx_peer_fabric,
)
from simllm.preplay.routing import (
    RoutedExperts,
    RoutedLayer,
    RoutedRequest,
    RoutedToken,
)
from simllm.preplay.schema import PREPLAY_TRACE_SCHEMA, ForwardPhase
from simllm.traffic import (
    MOE_LAYER_ORDERING_SHARED_OVERLAP,
    MOE_LAYER_ORDERING_SPLIT,
    MOE_LAYER_ORDERING_WHOLE_SERIAL,
    ExpertPlacementSnapshot,
    MoeActivationPrecision,
    MoeLayerComputeSplit,
    RoutedMoeSupply,
    project_execution_graph_goal,
    render_step_goal,
)
from simllm.traffic.nccl_program import NcclRingProgram, balanced_channels

PS_PER_SECOND = 1_000_000_000_000
ANCHOR_COMMIT = "807b91c18e677a961630025a0cb31510c5585118"
NVLINK_CANDIDATE_PROFILE = (
    REPO_ROOT / "examples" / "a100_nvlink_packet_v1" / "candidate-profile-pre-traf70.json"
)


@dataclass(frozen=True)
class TheoreticalCheck:
    scope: str
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class PerformanceCheck:
    scope: str
    name: str
    passed: bool
    metric_kind: str
    observed: float
    threshold: float
    small_ms: float
    large_ms: float
    detail: str


class _ConstantStepProvider(ComputeProvider):
    def __init__(self, duration_ps: int) -> None:
        self._duration_ps = duration_ps

    def estimate(self, kernel: Any, gpu: Any) -> DurationEstimate:
        return DurationEstimate(duration_ps=self._duration_ps, bound="compute")


def _ceil_serialize_ps(byte_count: int, rate_bps: int) -> int:
    return (byte_count * 8 * PS_PER_SECOND + rate_bps - 1) // rate_bps


def _find_binary(build_dir: Path, stem: str) -> Path:
    exe = f"{stem}.exe" if os.name == "nt" else stem
    direct = build_dir / exe
    if direct.is_file():
        return direct
    matches = sorted(build_dir.rglob(exe))
    if not matches:
        raise FileNotFoundError(f"missing native executable {exe} under {build_dir}")
    return matches[0]


def _ensure_rnic_build(rnic_build_dir: Path | None, scratch_root: Path) -> Path:
    if rnic_build_dir is not None:
        return rnic_build_dir
    target = scratch_root / "rnic-release"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(REPO_ROOT / "simllm" / "backends" / "rnic"),
            "-B",
            str(target),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DSIMLLM_RNIC_BUILD_TESTS=OFF",
            "-DSIMLLM_RNIC_BUILD_TOOLS=ON",
            "-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["cmake", "--build", str(target), "--config", "Release", "--parallel", "4"],
        check=True,
        capture_output=True,
        text=True,
    )
    return target


def _ensure_nvswitch_lib(nvswitch_lib: Path | None, scratch_root: Path) -> Path:
    lib_name = (
        "simllm_nvswitch.dll"
        if sys.platform == "win32"
        else (
            "libsimllm_nvswitch.dylib"
            if sys.platform == "darwin"
            else "libsimllm_nvswitch.so"
        )
    )
    if nvswitch_lib is not None:
        if nvswitch_lib.is_file():
            return nvswitch_lib
        if nvswitch_lib.is_dir():
            found = sorted(nvswitch_lib.rglob(lib_name))
            if found:
                return found[0]
    target = scratch_root / "nvswitch-release"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(REPO_ROOT / "simllm" / "backends" / "nvswitch"),
            "-B",
            str(target),
            "-DCMAKE_BUILD_TYPE=Release",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["cmake", "--build", str(target), "--config", "Release", "--parallel", "2"],
        check=True,
        capture_output=True,
        text=True,
    )
    matches = sorted(target.rglob(lib_name))
    if not matches:
        raise FileNotFoundError(f"missing {lib_name} under {target}")
    return matches[0]


def _run_native_rnic_probe(
    rnic_build_dir: Path,
    mode: str,
) -> tuple[list[TheoreticalCheck], list[PerformanceCheck]]:
    probe = _find_binary(rnic_build_dir, "simllm_rnic_ci_integrity_probe")
    proc = subprocess.run(
        [str(probe), "--mode", mode],
        check=False,
        capture_output=True,
        text=True,
    )
    if not proc.stdout.strip():
        raise RuntimeError(
            f"simllm_rnic_ci_integrity_probe produced no JSON output: {proc.stderr}"
        )
    payload = json.loads(proc.stdout)
    theo = [
        TheoreticalCheck(
            scope="critical-region-cpp",
            name=row["name"],
            passed=bool(row["passed"]),
            detail=str(row["detail"]),
        )
        for row in payload.get("theoretical_checks", [])
    ]
    perf: list[PerformanceCheck] = []
    for row in payload.get("performance_checks", []):
        perf.append(
            PerformanceCheck(
                scope="perf-cpp",
                name=f"{row['name']}_scaling_4x",
                passed=bool(row["passed"]),
                metric_kind="max_4x_ratio",
                observed=float(row["scaling_ratio_4x"]),
                threshold=float(row["max_scaling_ratio_4x"]),
                small_ms=float(row["small_median_ms"]),
                large_ms=float(row["large_median_ms"]),
                detail=(
                    f"{row['small_units']}->{row['large_units']} units, "
                    f"{float(row['units_per_sec']):.0f} units/s "
                    f"(floor {float(row['min_units_per_sec']):.0f})"
                ),
            )
        )
    return theo, perf


def _check_exact_work_above_float53() -> TheoreticalCheck:
    dense_405b = ModelDims(
        num_layers=126,
        hidden_size=16384,
        intermediate_size=53248,
        num_heads=128,
        num_kv_heads=8,
        head_size=128,
        vocab_size=128256,
        dtype_bytes=2,
    )
    rec = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[
            ScheduledRequest(
                "prefill-64k",
                RequestPhase.PREFILL,
                num_new_tokens=65536,
                context_length=65536,
            )
        ],
        num_sampled=1,
        sampled_request_ids=["prefill-64k"],
    )
    dense_audit = verify_exact_family_work_sum(dense_405b, rec, 1)

    hybrid_dims = HybridModelDims(
        dims=ModelDims(
            num_layers=96,
            hidden_size=8192,
            intermediate_size=28672,
            num_heads=64,
            num_kv_heads=8,
            head_size=128,
            vocab_size=152064,
            dtype_bytes=2,
        ),
        linear_attention_layers=72,
        linear_key_heads=16,
        linear_value_heads=32,
        linear_key_dim=128,
        linear_value_dim=128,
        linear_conv_width=4,
        linear_state_dtype_bytes=4.0,
        attention_output_gate=True,
    )
    hybrid_audit = verify_exact_family_work_sum(hybrid_dims, rec, 1)

    passed = (
        dense_audit.exceeds_float53_flops
        and dense_audit.fused.flops > FLOAT53_EXACT_INT_LIMIT
        and dense_audit.flops_residual == 0
        and dense_audit.bytes_residual == Fraction(0, 1)
        and hybrid_audit.exceeds_float53_flops
        and hybrid_audit.flops_residual == 0
        and hybrid_audit.bytes_residual == Fraction(0, 1)
    )
    detail = (
        f"dense_flops={dense_audit.fused.flops} (>2^53) "
        f"flops_res={dense_audit.flops_residual} bytes_res={dense_audit.bytes_residual}; "
        f"hybrid_flops={hybrid_audit.fused.flops} "
        f"flops_res={hybrid_audit.flops_residual} bytes_res={hybrid_audit.bytes_residual}"
    )
    return TheoreticalCheck(
        scope="critical-region-py",
        name="exact_work_above_2pow53_conservation",
        passed=passed,
        detail=detail,
    )


def _build_waterfill_services(
    store_dir: Path,
    *,
    max_resident: int = 128,
) -> tuple[BatchKernelService, IncrementalDeviceService]:
    store = ObjectStore(store_dir)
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
            TypedDispatchTrait("activation_dtype", DispatchTraitValueType.STRING, "fp16"),
        ),
        layout_traits=(
            TypedDispatchTrait("tensor_layout", DispatchTraitValueType.STRING, "row_major"),
        ),
    )
    sig_sha = store.write(sig.to_obj()).record_id
    impl_ref = BinaryImplementationRef(
        implementation_id="impl-ci-sm90a-v1",
        vendor_id="nvidia",
        device_isa="sm_90a",
        module_sha256="a" * 64,
        function_sha256=None,
        function_symbol="simllm_ci_mech_fp16",
        backend_id="cublaslt",
        algorithm_id="gemm-v1",
        launch_formula_id="tokens-1d-v1",
    )
    selector = ImplementationSelector(
        selector_id="ci-selector-v1",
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
    reg = DeviceResourceRegistry(
        device_kind_id="nvidia-gh200-sm90a",
        active_axis_ids=("hbm-bytes", "sm-ctas", "sm-cycles"),
        axes=(
            DeviceResourceAxis(
                axis_id="hbm-bytes",
                axis_class=ResourceAxisClass.THROUGHPUT,
                service_scope=ResourceServiceScope.DEVICE_INTERNAL,
                base_unit="bytes",
                clock_domain_id=None,
                capacity_source_id="hbm-wall-rate",
                rate=ExactRate(2, 1),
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
                residency_capacity=512,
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

    def vec(hbm: int, ctas: int, cyc: int) -> DeviceResourceVector:
        return DeviceResourceVector(
            registry_sha256=reg_sha,
            device_kind_id="nvidia-gh200-sm90a",
            values=(hbm, ctas, cyc),
            known=(True, True, True),
        )

    # hbm-bytes rate = 2 bytes/ps (2 TB/s): 2,000,000 bytes solo = 1,000,000 ps.
    # Pure orthogonal entries occupy strictly disjoint throughput axes (SM vs HBM).
    entries_raw = (
        ("entry-comp-2ms", 1, (ServiceEpochDefinition(vec(0, 4, 2_000_000), None),), 2_000_000),
        ("entry-hbm-1ms", 2, (ServiceEpochDefinition(vec(2_000_000, 4, 0), None),), 1_000_000),
    )
    svc_entries = tuple(
        DeviceServiceEntryRecord(
            service_entry_id=eid,
            entry=DeviceServiceEntry(
                implementation_id=impl_ref.implementation_id,
                shape_vector=ShapeVector("variant-v1", (vid,)),
                epochs=epochs,
            ),
        )
        for eid, vid, epochs, _ in entries_raw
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
        for eid, _, _, iso_ps in entries_raw
    )
    model = DeviceModel(
        device_model_id="gh200-ci-waterfill-v1",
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
        shape_schemas=(ShapeSchema("variant-v1", (ShapeAxis("variant_id", "id", 1, 64),)),),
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
        model_limits=DeviceModelLimits(2, 2, 4, 8, 3, max_resident),
    )
    model_sha = store.write(model.to_obj()).record_id
    clocks = {"sm-clock": 1_000_000_000}
    return (
        BatchKernelService(
            model,
            device_model_sha256=model_sha,
            registry_sha256=reg_sha,
            clock_domains_hz=clocks,
        ),
        IncrementalDeviceService(
            model,
            device_model_sha256=model_sha,
            registry_sha256=reg_sha,
            clock_domains_hz=clocks,
        ),
    )


def _check_mechanistic_waterfilling(scratch_root: Path) -> TheoreticalCheck:
    batch_svc, inc_svc = _build_waterfill_services(scratch_root / "mech-store")

    # 1. Batch co-dispatch of 2 symmetric 1 ms HBM-bound kernels -> exact 2,000,000 ps each;
    #    plus orthogonal 1 ms HBM kernel + 2 ms SM-bound kernel -> zero interference (1 ms, 2 ms)!
    snap = batch_svc.initial_snapshot("gpu-0")
    co_hbm = batch_svc.dispatch_batch(
        (
            ResolvedDeviceServiceRequest("h0", "entry-hbm-1ms"),
            ResolvedDeviceServiceRequest("h1", "entry-hbm-1ms"),
        ),
        0,
        snap,
    )
    hbm_times = {f.subject_key: f.completed_at for f in co_hbm.service_facts}

    ortho = batch_svc.dispatch_batch(
        (
            ResolvedDeviceServiceRequest("h_solo", "entry-hbm-1ms"),
            ResolvedDeviceServiceRequest("c_solo", "entry-comp-2ms"),
        ),
        0,
        snap,
    )
    ortho_times = {f.subject_key: f.completed_at for f in ortho.service_facts}

    # 2. Piecewise-linear mid-flight preemption in IncrementalDeviceService:
    #    kA starts at t=0 (2,000,000 B @ 2 B/ps -> solo 1,000,000 ps).
    #    At t=500,000 ps (1,000,000 B remaining on kA), kB arrives (2,000,000 B).
    #    On [500,000, 1,500,000], kA and kB share 2 B/ps equally (1 B/ps each) -> kA finishes
    #    at 1,500,000 ps, leaving kB with 1,000,000 B @ full 2 B/ps -> kB finishes at 2,000,000 ps!
    tx = inc_svc.begin(inc_svc.initial_snapshot("gpu-0"))
    req_a = ResolvedDeviceServiceRequest("kA", "entry-hbm-1ms")
    req_b = ResolvedDeviceServiceRequest("kB", "entry-hbm-1ms")
    assert tx.admissible(req_a, 0) == Feasibility(True, (), False)
    tx.dispatch_granted(req_a, 0, 0)
    assert tx.advance(500_000) == ()
    tx.dispatch_granted(req_b, 1, 500_000)
    events = tx.advance(2_500_000)
    tx.prepare()
    tx.commit()
    inc_times = {
        ev.fact.subject_key: ev.fact.completed_at
        for ev in events
        if isinstance(ev, ServiceFactEvent)
    }

    passed = (
        hbm_times == {"h0": 2_000_000, "h1": 2_000_000}
        and ortho_times == {"h_solo": 1_000_000, "c_solo": 2_000_000}
        and inc_times == {"kA": 1_500_000, "kB": 2_000_000}
    )
    detail = (
        f"co_hbm={hbm_times} (0 ps residual), "
        f"orthogonal={ortho_times} (0 ps interference), "
        f"mid_flight_preemption={inc_times} (0 ps residual)"
    )
    return TheoreticalCheck(
        scope="critical-region-py",
        name="mechanistic_device_waterfilling_and_preemption",
        passed=passed,
        detail=detail,
    )


def _check_nccl_ring_and_protocol_laws() -> TheoreticalCheck:
    world_size = 8
    payload_bytes = 16 * 1024 * 1024
    channels = 4
    warps_per_channel = 4
    launch = nccl_ring_allreduce_launch(
        payload_bytes=payload_bytes,
        world_size=world_size,
        channels=channels,
        chunk_bytes=16384,
        warps_per_channel=warps_per_channel,
    )
    nvlink_egress_bytes = 0
    for cta in launch.cta_traces:
        block_mult = len(cta.block_ids)
        for warp in cta.warp_traces:
            for inst in warp.instructions:
                if inst.memory_space is MemorySpace.NVLINK:
                    nvlink_egress_bytes += block_mult * inst.transacted_bytes
    expected_ring_egress = (2 * (world_size - 1) * payload_bytes) // world_size

    # Protocol wire expansion laws across SIMPLE (1/1), LL128 (128/120 = 16/15), LL (8/4 = 2/1).
    prog_payload = 120 * 512  # 61,440 B (divisible by 120 and 16 for exact protocol ratio)
    ranks = (0, 1, 2, 3)
    ch_bytes = balanced_channels(prog_payload, 2)
    prog_simple = NcclRingProgram(prog_payload, ranks, "SIMPLE", ch_bytes, 8)
    prog_read = NcclRingProgram(
        prog_payload, ranks, "SIMPLE", ch_bytes, 8, connection_mode="buffered_read"
    )
    prog_ll128 = NcclRingProgram(prog_payload, ranks, "LL128", ch_bytes, 8)
    prog_ll = NcclRingProgram(prog_payload, ranks, "LL", ch_bytes, 8)
    expected_useful = 2 * (len(ranks) - 1) * prog_payload

    ratio_simple = Fraction(prog_simple.encoded_network_bytes, expected_useful)
    ratio_read = Fraction(prog_read.encoded_network_bytes, expected_useful)
    ratio_ll128 = Fraction(prog_ll128.encoded_network_bytes, expected_useful)
    ratio_ll = Fraction(prog_ll.encoded_network_bytes, expected_useful)

    passed = (
        nvlink_egress_bytes == expected_ring_egress
        and ratio_simple == Fraction(1, 1)
        and ratio_read == Fraction(1, 1)
        and ratio_ll128 == Fraction(16, 15)
        and ratio_ll == Fraction(2, 1)
    )
    detail = (
        f"ring_egress_bytes={nvlink_egress_bytes}/{expected_ring_egress} (0 B residual); "
        f"wire_expansion Simple={ratio_simple}, LL128={ratio_ll128}, LL={ratio_ll}"
    )
    return TheoreticalCheck(
        scope="critical-region-py",
        name="nccl_ring_and_channel_protocol_laws",
        passed=passed,
        detail=detail,
    )


def _check_native_nvswitch_crossbar(nvswitch_lib: Path) -> TheoreticalCheck:
    fabric = dgx_peer_fabric(
        "a100",
        node_id="node-0",
        ranks=tuple(range(8)),
        propagation_delay_ps=1000,
        switch_input_buffer_bytes=65536,
    )
    port_indices = {p.port_id: idx for idx, p in enumerate(fabric.ports)}

    def make_head(token: int, src: int, dst: int, plane: int = 0) -> tuple[int, ...]:
        path = fabric.paths_between(src, dst)[plane * 2]
        assert path.switch_input_port_id is not None
        assert path.switch_output_port_id is not None
        return (
            token,
            port_indices[path.switch_input_port_id],
            port_indices[path.switch_output_port_id],
            0,
            272,
            200_000_000_000,
        )

    # 272 B @ 25 GB/s (200 Gbps) crossbar -> exact 10,880 ps per packet.
    t_pkt = _ceil_serialize_ps(272, 200_000_000_000)
    sw_perm = NativeSwitch(str(nvswitch_lib), fabric, NvlinkSwitchArbitration.IDENTITY)
    perm_heads = (
        make_head(0, 0, 1),
        make_head(1, 2, 3),
        make_head(2, 4, 5),
        make_head(3, 6, 7),
    )
    perm_grants = sw_perm.plan(0, 25_000_000_000, perm_heads, (65536,))
    sw_perm.close()

    # 4-way destination incast (1,2,3,4 -> 0) under ROUND_ROBIN_CANDIDATE:
    # 2 rounds of 4 senders = 8 grants rotating [0,1,2,3,0,1,2,3], completing at 8 * 10,880 ps!
    sw_rr = NativeSwitch(
        str(nvswitch_lib),
        fabric,
        NvlinkSwitchArbitration.ROUND_ROBIN_CANDIDATE,
    )
    incast_heads = tuple(make_head(i, i + 1, 0) for i in range(4))
    grant_order: list[int] = []
    finish_times: list[int] = []
    for step in range(8):
        granted = sw_rr.plan(step * t_pkt, 25_000_000_000, incast_heads, (65536,))
        if len(granted) != 1:
            sw_rr.close()
            return TheoreticalCheck(
                scope="critical-region-py",
                name="native_nvswitch_crossbar_closed_form",
                passed=False,
                detail=f"expected 1 incast grant at step {step}, got {granted}",
            )
        grant_order.append(granted[0][0])
        finish_times.append(granted[0][1])
    sw_rr.close()

    passed = (
        t_pkt == 10_880
        and perm_grants == ((0, 10_880), (1, 10_880), (2, 10_880), (3, 10_880))
        and grant_order == [0, 1, 2, 3, 0, 1, 2, 3]
        and finish_times == [(k + 1) * t_pkt for k in range(8)]
    )
    detail = (
        f"4_disjoint_perm_ps={t_pkt} (0 ps residual); "
        f"4way_incast_8pkt_done_ps={finish_times[-1]} order={grant_order}"
    )
    return TheoreticalCheck(
        scope="critical-region-py",
        name="native_nvswitch_crossbar_closed_form",
        passed=passed,
        detail=detail,
    )


def _surrogate_stamp() -> EstimateStamp:
    return surrogate_loop_stamp(
        EstimateStamp(
            candidate_key="1" * 64,
            terms=(
                NamedTermEstimate(
                    "step-pricing",
                    TermEstimate(1, EvidenceClass.DECLARED, "ci theoretical step pricer"),
                ),
            ),
        )
    )


def _check_surrogate_c_vs_python_and_queueing() -> TheoreticalCheck:
    stamp = _surrogate_stamp()

    def fixed_sink(latency_ps: int):
        def _price(record: StepRecord) -> StepResult:
            return StepResult(
                step_index=record.step_index,
                step_latency_ps=latency_ps,
                completed_at_ps=record.virtual_time_ps + latency_ps,
            )

        return _price

    # 1. Unloaded single request (32 prompt tokens @ chunk budget 16 -> 2 prefill steps,
    #    max_output_tokens = 4 -> 3 decode steps after prefill token = 5 steps * 5 ms = 25 ms).
    cfg_unloaded = SurrogateLoopConfig(
        resolved_max_num_scheduled_tokens=16,
        max_num_seqs=1,
        enable_chunked_prefill=True,
        long_prefill_token_threshold=0,
        max_model_len=128,
        queue_policy=SurrogateQueuePolicy.FCFS,
        scheduler_block_size=16,
        num_kv_blocks=16,
        reserve_mode=SurrogateReserveMode.NONE,
        watermark=0.0,
        enable_prefix_caching=False,
    )
    pool_small = KvPoolSpec("ci:kv:small", 16 * 128, 16, 16)
    req_solo = (
        SurrogateRequest(
            request_id="solo",
            arrived_at_ps=1_000_000,
            prompt_token_ids=tuple(range(32)),
            max_output_tokens=4,
            stop_policy=SurrogateStopPolicy(default_token_id=900),
        ),
    )
    res_unloaded = SurrogateServingLoop(
        cfg_unloaded,
        req_solo,
        pool_small,
        stamp,
    ).run(step_sink=fixed_sink(5_000_000), _use_native_accel=False)
    solo_rr = res_unloaded.request_results[0]
    unloaded_ok = (
        solo_rr.first_released_at_ps == 1_000_000
        and solo_rr.completed_at_ps == 1_000_000 + 5 * 5_000_000
    )

    # 2. Deterministic D/D/1 overload burst: 8 identical requests arriving at t=0,
    #    max_num_seqs=1, each taking 4 steps * 5 ms = 20,000,000 ps.
    dd1_reqs = tuple(
        SurrogateRequest(
            request_id=f"dd1-{k}",
            arrived_at_ps=0,
            prompt_token_ids=tuple(range(100 * k, 100 * k + 16)),
            max_output_tokens=4,
            stop_policy=SurrogateStopPolicy(default_token_id=900 + k),
        )
        for k in range(8)
    )
    res_dd1 = SurrogateServingLoop(
        cfg_unloaded,
        dd1_reqs,
        pool_small,
        stamp,
    ).run(step_sink=fixed_sink(5_000_000), _use_native_accel=False)
    dd1_ok = all(
        rr.first_released_at_ps == idx * 20_000_000
        and rr.completed_at_ps == (idx + 1) * 20_000_000
        for idx, rr in enumerate(res_dd1.request_results)
    )

    # 3. C _loop_accel vs pure-Python bit-identity across 48 mixed prefix-cached + KV-contended
    #    requests (including watermark + preemption pressure).
    cfg_mixed = SurrogateLoopConfig(
        resolved_max_num_scheduled_tokens=32,
        max_num_seqs=6,
        enable_chunked_prefill=True,
        long_prefill_token_threshold=0,
        max_model_len=256,
        queue_policy=SurrogateQueuePolicy.FCFS,
        scheduler_block_size=16,
        num_kv_blocks=24,
        reserve_mode=SurrogateReserveMode.NONE,
        watermark=0.05,
        enable_prefix_caching=True,
    )
    pool_mixed = KvPoolSpec("ci:kv:mixed", 16 * 128, 16, 24)
    shared_prefix = tuple(range(16))
    mixed_reqs = tuple(
        SurrogateRequest(
            request_id=f"mix-{k:02d}",
            arrived_at_ps=(k // 4) * 3_000_000,
            prompt_token_ids=shared_prefix + tuple(range(1000 + 32 * k, 1000 + 32 * k + 24)),
            max_output_tokens=6 + (k % 5),
            stop_policy=SurrogateStopPolicy(default_token_id=2000 + k),
        )
        for k in range(48)
    )

    def token_linear_sink(record: StepRecord) -> StepResult:
        lat = 1_000_000 + 50_000 * record.total_new_tokens
        return StepResult(
            step_index=record.step_index,
            step_latency_ps=lat,
            completed_at_ps=record.virtual_time_ps + lat,
        )

    py_res = SurrogateServingLoop(
        cfg_mixed,
        mixed_reqs,
        pool_mixed,
        stamp,
    ).run(step_sink=token_linear_sink, _use_native_accel=False)

    accel_present = native_loop_accel_available()
    if os.name != "nt" and not accel_present:
        return TheoreticalCheck(
            scope="critical-region-py",
            name="surrogate_loop_c_vs_python_and_queueing_laws",
            passed=False,
            detail="POSIX runner failed to compile or load C _loop_accel extension",
        )

    parity_ok = True
    if accel_present:
        c_loop = SurrogateServingLoop(cfg_mixed, mixed_reqs, pool_mixed, stamp)
        c_res = c_loop.run(step_sink=token_linear_sink, _use_native_accel=True)
        parity_ok = (
            c_loop._last_run_used_native_accel
            and c_res.final_virtual_time_ps == py_res.final_virtual_time_ps
            and c_res.admission_order == py_res.admission_order
            and c_res.request_results == py_res.request_results
            and len(c_res.emissions) == len(py_res.emissions)
        )

    passed = unloaded_ok and dd1_ok and parity_ok
    detail = (
        f"unloaded_done_ps={solo_rr.completed_at_ps} (0 ps res); "
        f"dd1_8req_done_ps={res_dd1.final_virtual_time_ps} (0 ps res); "
        f"c_accel_active={accel_present} parity_48req_steps={len(py_res.emissions)}"
    )
    return TheoreticalCheck(
        scope="critical-region-py",
        name="surrogate_loop_c_vs_python_and_queueing_laws",
        passed=passed,
        detail=detail,
    )


def _check_e2e_dense_tp8_closed_loop() -> TheoreticalCheck:
    dims = ModelDims(
        num_layers=4,
        hidden_size=4096,
        intermediate_size=14336,
        num_heads=32,
        num_kv_heads=8,
        head_size=128,
        vocab_size=32000,
        dtype_bytes=2,
    )
    tp_ranks = tuple(range(8))
    step_compute_ps = 8_000_000  # 2,000,000 ps per layer across 4 layers
    nvlink_rate_bps = 900_000_000_000
    lower_cfg = SerialStepLowererConfig(
        dims=dims,
        tp_ranks=tp_ranks,
        provider=_ConstantStepProvider(step_compute_ps),
    )
    runtime = CoarseDeviceRuntime(
        CoarseDeviceProfile(gpus_per_node=8, nvlink_rate_bps=nvlink_rate_bps),
    )
    sink = DeviceRuntimeStepSink(lower_cfg, runtime=runtime)

    loop_cfg = SurrogateLoopConfig(
        resolved_max_num_scheduled_tokens=32,
        max_num_seqs=2,
        enable_chunked_prefill=True,
        long_prefill_token_threshold=0,
        max_model_len=128,
        queue_policy=SurrogateQueuePolicy.FCFS,
        scheduler_block_size=16,
        num_kv_blocks=16,
        reserve_mode=SurrogateReserveMode.NONE,
        watermark=0.0,
        enable_prefix_caching=False,
    )
    pool = KvPoolSpec("ci:e2e:tp8", 16 * 128, 16, 16)
    reqs = (
        SurrogateRequest(
            request_id="e2e-r0",
            arrived_at_ps=0,
            prompt_token_ids=tuple(range(16)),
            max_output_tokens=3,
            stop_policy=SurrogateStopPolicy(default_token_id=500),
        ),
        SurrogateRequest(
            request_id="e2e-r1",
            arrived_at_ps=0,
            prompt_token_ids=tuple(range(100, 116)),
            max_output_tokens=3,
            stop_policy=SurrogateStopPolicy(default_token_id=501),
        ),
    )
    loop = SurrogateServingLoop(loop_cfg, reqs, pool, _surrogate_stamp())
    loop_res = loop.run(observation_step_sink=sink, _use_native_accel=False)

    # Analytical step latency for N scheduled new tokens on TP=8, L=4:
    # A 0-token post-completion drain step lowers to an empty 0 ps graph; for N > 0,
    # each layer has 1 compute stage (2,000,000 ps) + 2 Ring AllReduces (attention & mlp),
    # each executing 2 * (W - 1) sequential shard hops of B // W bytes on NVLink.
    w_tp = len(tp_ranks)
    step_residuals: list[int] = []
    for outcome in sink.outcomes:
        n_tok = outcome.record.total_new_tokens
        if n_tok == 0:
            expected_step_ps = 0
        else:
            payload = n_tok * dims.hidden_size * dims.dtype_bytes
            shard_ps = _ceil_serialize_ps(payload // w_tp, nvlink_rate_bps)
            one_ar_ps = 2 * (w_tp - 1) * shard_ps
            expected_step_ps = dims.num_layers * (2_000_000 + 2 * one_ar_ps)
        step_residuals.append(outcome.step_result.step_latency_ps - expected_step_ps)
        check_completion_event_projection(
            outcome.graph,
            outcome.execution_result,
            outcome.runtime_report,
        )

    # Both r0 and r1 are co-admitted at t=0 (32 new tokens in step 0 -> prefill finishes at step 0,
    # followed by 2 decode steps of 2 new tokens each -> steps 1 and 2).
    metrics_by_req: dict[str, list[Any]] = {"e2e-r0": [], "e2e-r1": []}
    for outcome in sink.outcomes:
        for m in outcome.step_result.request_metrics:
            metrics_by_req[m.request_id].append(m)

    step0_ps = sink.outcomes[0].step_result.step_latency_ps
    decode_step_ps = sink.outcomes[1].step_result.step_latency_ps
    metrics_ok = all(
        len(rows) == 3
        and all(item.attribution.total_ps == item.latency_ps for item in rows)
        and rows[-1].ttft_ps == step0_ps
        and rows[-1].tpot_ps == Fraction(decode_step_ps, 1)
        and sum(item.attribution.total_ps for item in rows) == step0_ps + 2 * decode_step_ps
        for rows in metrics_by_req.values()
    )

    passed = (
        all(r == 0 for r in step_residuals)
        and metrics_ok
        and loop_res.final_virtual_time_ps == step0_ps + 2 * decode_step_ps
    )
    detail = (
        f"steps={len(sink.outcomes)} max_step_residual_ps={max( abs(x) for x in step_residuals )} "
        f"ttft_ps={step0_ps} tpot_ps={decode_step_ps} total_ps={loop_res.final_virtual_time_ps}"
    )
    return TheoreticalCheck(
        scope="e2e-pipeline",
        name="e2e_dense_tp8_closed_loop_attribution",
        passed=passed,
        detail=detail,
    )


def _check_e2e_moe_overlap_and_precision() -> TheoreticalCheck:
    dims = ModelDims(
        num_layers=4,
        hidden_size=2048,
        intermediate_size=4096,
        num_heads=16,
        num_kv_heads=8,
        head_size=128,
        vocab_size=32000,
        dtype_bytes=2,
        num_experts=16,
        top_k=4,
        moe_intermediate_size=1024,
    )
    record = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[
            ScheduledRequest("moe-r0", RequestPhase.PREFILL, num_new_tokens=64, context_length=64)
        ],
        num_sampled=1,
        sampled_request_ids=["moe-r0"],
    )
    # Per-layer total compute = 10,000,000 ps (10,000 ns):
    # pre_dispatch = 2,000 ns, routed = 4,000 ns, shared = 3,000 ns, post_combine = 1,000 ns.
    provider = _ConstantStepProvider(40_000_000)
    def fresh_runtime() -> CoarseDeviceRuntime:
        return CoarseDeviceRuntime(
            CoarseDeviceProfile(gpus_per_node=8, nvlink_rate_bps=400_000_000_000)
        )

    cfg_serial = SerialStepLowererConfig(
        dims=dims,
        tp_ranks=(0,),
        ep_ranks=(0, 1, 2, 3),
        provider=provider,
        moe_layer_split=MoeLayerComputeSplit(
            ordering=MOE_LAYER_ORDERING_WHOLE_SERIAL,
        ),
    )
    cfg_split = SerialStepLowererConfig(
        dims=dims,
        tp_ranks=(0,),
        ep_ranks=(0, 1, 2, 3),
        provider=provider,
        moe_layer_split=MoeLayerComputeSplit(
            ordering=MOE_LAYER_ORDERING_SPLIT,
            pre_dispatch_ns=2_000,
            routed_expert_ns=4_000,
            shared_expert_ns=3_000,
            post_combine_ns=1_000,
        ),
    )
    g_serial = SerialStepLowerer(cfg_serial).lower(record)
    g_split = SerialStepLowerer(cfg_split).lower(record)
    res_serial = fresh_runtime().execute(g_serial)
    res_split = fresh_runtime().execute(g_split)

    # Continuous-time GOAL shared-expert overlap emits shared_expert_ns on cpu 1
    # while conserving 100% of EP dispatch+combine message bytes.
    goal_serial = render_step_goal(
        record,
        dims,
        (0,),
        40_000,
        ep_ranks=(0, 1, 2, 3),
        moe_layer_split=MoeLayerComputeSplit(ordering=MOE_LAYER_ORDERING_WHOLE_SERIAL),
    )
    goal_overlap = render_step_goal(
        record,
        dims,
        (0,),
        40_000,
        ep_ranks=(0, 1, 2, 3),
        moe_layer_split=MoeLayerComputeSplit(
            ordering=MOE_LAYER_ORDERING_SHARED_OVERLAP,
            pre_dispatch_ns=2_000,
            routed_expert_ns=4_000,
            shared_expert_ns=3_000,
            post_combine_ns=1_000,
        ),
    )
    goal_overlap_text = goal_overlap.render()
    goal_bytes_serial = sum(m.payload_bytes for m in goal_serial.messages)
    goal_bytes_overlap = sum(m.payload_bytes for m in goal_overlap.messages)

    ep_ops = [
        op.work
        for op in g_serial.operations
        if isinstance(op.work, CollectiveWork) and op.work.collective == "all-to-allv"
    ]

    # Directional FP8 dispatch (1 B) + BF16 combine (2 B) vs BF16/BF16 (2 B, 2 B) -> exact 3/4 bytes!
    cfg_fp8_bf16 = SerialStepLowererConfig(
        dims=dims,
        tp_ranks=(0,),
        ep_ranks=(0, 1, 2, 3),
        provider=provider,
        moe_activation_precision=MoeActivationPrecision(
            dispatch_bytes_per_element=1,
            combine_bytes_per_element=2,
        ),
    )
    g_fp8 = SerialStepLowerer(cfg_fp8_bf16).lower(record)
    res_fp8 = fresh_runtime().execute(g_fp8)

    def sum_a2a_bytes(graph: Any) -> int:
        total = 0
        for op in graph.operations:
            if isinstance(op.work, CollectiveWork) and op.work.collective == "all-to-allv":
                total += sum(b for _, _, b in op.work.pair_payload_bytes)
        return total

    bf16_bytes = sum_a2a_bytes(g_serial)
    fp8_bf16_bytes = sum_a2a_bytes(g_fp8)
    byte_ratio = Fraction(fp8_bf16_bytes, bf16_bytes)
    serial_dur_ps = res_serial.completed_at_ps - g_serial.released_at_ps
    split_dur_ps = res_split.completed_at_ps - g_split.released_at_ps
    fp8_dur_ps = res_fp8.completed_at_ps - g_fp8.released_at_ps
    comm_bf16_ps = serial_dur_ps - 40_000_000
    comm_fp8_ps = fp8_dur_ps - 40_000_000
    comm_ratio = Fraction(comm_fp8_ps, comm_bf16_ps)

    # Total EP wire bytes scale by (0.5 + 1.0) / 2 = 3/4.
    # Sender-egress serialized star latency from 1 token-owning engine to W-1=3 expert donors:
    # dispatch serializes 3 outgoing sends on rank 0 egress (3 * 0.5 = 1.5 units), while
    # combine runs 3 donors -> rank 0 in parallel on distinct donor egresses (1 * 1.0 = 1.0 unit),
    # giving exact analytical comm time ratio (1.5 + 1.0) / (3.0 + 1.0) = 5/8!
    passed = (
        len(ep_ops) == 2 * dims.num_layers
        and split_dur_ps == serial_dur_ps
        and goal_bytes_overlap == goal_bytes_serial
        and goal_overlap_text.count("calc 3000 cpu 1\n") >= dims.num_layers
        and byte_ratio == Fraction(3, 4)
        and comm_ratio == Fraction(5, 8)
    )
    detail = (
        f"split_vs_serial_ps={split_dur_ps}/{serial_dur_ps} (0 ps res); "
        f"goal_cpu1_shared_stages={goal_overlap_text.count('calc 3000 cpu 1')}; "
        f"fp8_bf16_bytes={byte_ratio} comm_time_ratio={comm_ratio}"
    )
    return TheoreticalCheck(
        scope="e2e-pipeline",
        name="e2e_moe_shared_overlap_and_precision_laws",
        passed=passed,
        detail=detail,
    )


def _build_peer_fabric(*, switched: bool, ranks: int, rate: int = 25_000_000_000) -> PeerFabric:
    ports: list[PeerPortPlacement] = []
    links: list[FabricLink] = []
    routes: list[PeerRoute] = []
    if switched:
        for r in range(ranks):
            ports.extend(
                (
                    PeerPortPlacement(f"gpu{r}-p", gpu_rank=r),
                    PeerPortPlacement(f"switch-p{r}", switch_id="peer-switch"),
                )
            )
            links.append(FabricLink(f"link{r}", f"gpu{r}-p", f"switch-p{r}", rate * 8, 1000))
        for src in range(ranks):
            for dst in range(ranks):
                if src != dst:
                    routes.append(PeerRoute(src, dst, ((f"link{src}", f"link{dst}"),)))
    else:
        for src in range(ranks):
            for dst in range(src + 1, ranks):
                pa, pb, lid = f"gpu{src}-to{dst}", f"gpu{dst}-to{src}", f"link{src}-{dst}"
                ports.extend(
                    (
                        PeerPortPlacement(pa, gpu_rank=src),
                        PeerPortPlacement(pb, gpu_rank=dst),
                    )
                )
                links.append(FabricLink(lid, pa, pb, rate * 8, 1000))
                routes.extend(
                    (
                        PeerRoute(src, dst, ((lid,),)),
                        PeerRoute(dst, src, ((lid,),)),
                    )
                )
    return PeerFabric(
        "peer-domain",
        "node-0",
        tuple(ports),
        tuple(links),
        tuple(routes),
        switch_input_buffer_bytes=65536,
    )


def _build_nvlink_engine(
    *,
    switched: bool,
    ranks: int,
    native_switch_lib: Path | None = None,
) -> NvlinkCausalEngine:
    base = load_nvlink_candidate_profile(NVLINK_CANDIDATE_PROFILE)
    rate = 25_000_000_000
    prof = replace(
        base,
        tx=replace(
            base.tx,
            links_per_peer=1,
            per_link_rate_bytes_per_second=rate,
            endpoint_egress_rate_bytes_per_second=rate,
            credits_per_destination=256,
        ),
        rx=replace(
            base.rx,
            ingress_rate_bytes_per_second=rate,
            buffer_capacity_bytes=65536,
            credit_return_latency_ps=0,
        ),
        switch=(
            NvlinkSwitchConfig(
                mode=NvlinkSwitchMode.QUEUED,
                fifo_placement=NvlinkFifoPlacement.INPUT,
                service_rate_bytes_per_second=rate,
                buffer_capacity_bytes=65536,
                arbitration="fifo",
                head_of_line_blocking=True,
            )
            if switched
            else NvlinkSwitchConfig(mode=NvlinkSwitchMode.PASS_THROUGH)
        ),
    )
    fab = _build_peer_fabric(switched=switched, ranks=ranks, rate=rate)
    return NvlinkCausalEngine(
        prof,
        NvlinkAlignedOptions(),
        physical=NvlinkPhysicalBinding(fab, 0, 0),
        native_switch_library=str(native_switch_lib) if (switched and native_switch_lib) else None,
    )


def _check_e2e_retained_packet_nvlink(
    scratch_root: Path,
    nvswitch_lib: Path,
) -> TheoreticalCheck:
    donors = 3
    ranks = tuple(range(donors + 1))
    observed_comm: dict[bool, int] = {}
    quiesced_ok = True

    for switched in (False, True):
        eng = _build_nvlink_engine(
            switched=switched,
            ranks=len(ranks),
            native_switch_lib=nvswitch_lib,
        )
        placement = PlacementManifest(
            ranks=[
                RankPlacement(
                    global_rank=r,
                    hostname="node-0",
                    local_rank=r,
                    local_expert_ids={0: [] if r == 0 else [r - 1]},
                )
                for r in ranks
            ]
        )
        node = FabricNodePlacement(
            "node-0",
            "serving",
            tuple(
                GpuFabricPlacement(r, f"gpu{r}", "node-0", f"pcie{r}", f"nic{r}")
                for r in ranks
            ),
            (),
        )
        topology = FabricTopologyManifest(nodes=[node], peer_fabrics=(eng.physical.fabric,))
        tokens = tuple(
            RoutedToken(
                phase=phase,
                token_index=idx,
                token_id=tok,
                layers=(RoutedLayer(layer_index=0, expert_ids=tuple(range(donors))),),
            )
            for phase, idx, tok in (
                (ForwardPhase.PREFILL, 0, 10),
                (ForwardPhase.DECODE, 0, 20),
                (ForwardPhase.DECODE, 1, 21),
            )
        )
        routing = RoutedExperts(
            trace_schema=PREPLAY_TRACE_SCHEMA,
            trace_sha256="a" * 64,
            expert_count=donors,
            top_k=donors,
            moe_layer_indices=(0,),
            requests=(
                RoutedRequest(
                    request_id="peer-star",
                    prompt_token_count=1,
                    output_token_count=3,
                    tokens=tokens,
                ),
            ),
        )
        supply = RoutedMoeSupply(
            engine_rank=0,
            placements=(ExpertPlacementSnapshot.from_manifest(placement, ranks),),
            step_placement_epochs=((0, 0), (1, 0), (2, 0)),
            routed_experts=routing,
        )
        dims = ModelDims(
            num_layers=1,
            hidden_size=512,
            intermediate_size=512,
            num_heads=8,
            num_kv_heads=4,
            head_size=64,
            vocab_size=49152,
            dtype_bytes=2,
            num_experts=donors,
            top_k=donors,
            moe_intermediate_size=512,
        )
        peer_cfg = PeerPacketConfig(
            topology,
            (("peer-domain", eng.profile),),
            native_switch_library=str(nvswitch_lib) if switched else None,
        )
        sink_cfg = HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0,),
            ep_ranks=ranks,
            dims=dims,
            workdir=scratch_root / f"peer-e2e-{int(switched)}",
            placement_manifest=placement,
            provider=_ConstantStepProvider(37_000),
            routed_moe_supply=supply,
            peer_packet=peer_cfg,
        )
        reducer = HtsimRequestMetricReducer({"peer-star": 0})
        sink = HtsimStepSink(sink_cfg, request_metric_reducer=reducer)
        cursor = 0
        for step_idx in range(3):
            phase = RequestPhase.PREFILL if step_idx == 0 else RequestPhase.DECODE
            rec = StepRecord(
                step_index=step_idx,
                virtual_time_ps=cursor,
                num_sampled=1,
                scheduled=[ScheduledRequest("peer-star", phase, 1, context_length=step_idx + 1)],
            )
            res = sink(rec)
            cursor = res.completed_at_ps
        observed_comm[switched] = sink.locality_outcomes[-1].nvlink_service_ps
        drained = sink.close_peer_packets()
        if any(row["has_pending_physical_work"] for row in drained):
            quiesced_ok = False

    passed = (
        observed_comm[False] == 284_880
        and observed_comm[True] == 308_640
        and quiesced_ok
    )
    detail = (
        f"direct_nvlink_comm_ps={observed_comm[False]}/284880 (0 ps res); "
        f"native_switched_comm_ps={observed_comm[True]}/308640 (0 ps res); "
        f"quiesced={quiesced_ok}"
    )
    return TheoreticalCheck(
        scope="e2e-pipeline",
        name="e2e_retained_packet_nvlink_closed_loop",
        passed=passed,
        detail=detail,
    )


class _WqProbeRnicTransaction:
    authority_name = "SimllmNativeRnicSession"
    random_draw_count = 0

    def __init__(self, session: _WqProbeRnicSession) -> None:
        self._session = session
        self._count = 0
        self._prepared = False

    def submit(self, submission: SemanticWqeSubmission) -> WqeLifecycleProjection:
        ordinal = self._session.committed_wqes + self._count + 1
        self._count += 1
        jct_ps = self._session.measure_wqe_jct_ps(submission.payload_bytes)
        offset = submission.eligible_at_ps
        endpoint = f"ci-rnic:rank-{submission.source_rank}"
        esc_exec = submission.execution_id.replace(":", "%3A")
        esc_op = submission.operation_id.replace(":", "%3A")
        return WqeLifecycleProjection(
            authority=self.authority_name,
            execution_id=submission.execution_id,
            operation_id=submission.operation_id,
            wqe_id=f"native-wqe:{esc_exec}:{esc_op}:{submission.extent_index}",
            native_wqe_id=f"ci-rnic:wqe-{ordinal}",
            sq_id=f"{endpoint}:sq",
            rq_id=f"ci-rnic:rank-{submission.destination_rank}:rq",
            cq_id=f"{endpoint}:cq",
            qp_id=f"{endpoint}:qp",
            rnic_id=f"{endpoint}:rnic",
            source_rank=submission.source_rank,
            destination_rank=submission.destination_rank,
            payload_bytes=submission.payload_bytes,
            goal_tag=submission.goal_tag,
            extent_index=submission.extent_index,
            sq_post_sequence=ordinal,
            cq_post_sequence=ordinal,
            submitted_at_ps=submission.submitted_at_ps,
            eligible_at_ps=offset,
            started_at_ps=offset + 3000,
            finished_at_ps=offset + jct_ps,
            completed_at_ps=offset + jct_ps,
            channel_id=submission.channel_id,
            nccl_command_id=submission.nccl_command_id,
            doorbell_started_at_ps=offset,
            doorbell_completed_at_ps=offset + 1000,
            network_eligible_at_ps=offset + 1000,
            network_started_at_ps=offset + 3000,
            network_finished_at_ps=offset + jct_ps,
        )

    def prepare(self) -> None:
        self._prepared = True

    def commit(self) -> None:
        assert self._prepared
        self._session.committed_wqes += self._count

    def abort(self) -> None:
        pass


class _WqProbeRnicSession:
    authority_name = "SimllmNativeRnicSession"

    def __init__(self, wq_probe: Path, link_gbps: int = 400) -> None:
        self._wq_probe = wq_probe
        self._link_gbps = link_gbps
        self.committed_wqes = 0
        self.last_wqe_jct_ps = 0

    def measure_wqe_jct_ps(self, payload_bytes: int) -> int:
        wire_ps = _ceil_serialize_ps(
            max(1, payload_bytes),
            self._link_gbps * 1_000_000_000,
        )
        proc = subprocess.run(
            [
                str(self._wq_probe),
                "--wqes",
                "1",
                "--doorbell-batch",
                "1",
                "--sq-depth",
                "16",
                "--cq-depth",
                "16",
                "--doorbell-service-ps",
                "1000",
                "--fetch-service-ps",
                "2000",
                "--network-latency-ps",
                str(wire_ps),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        row = dict(zip(lines[0].split(","), lines[1].split(","), strict=True))
        jct_ps = int(row["jct_ps"])
        self.last_wqe_jct_ps = jct_ps
        return jct_ps

    def begin_transaction(self) -> _WqProbeRnicTransaction:
        return _WqProbeRnicTransaction(self)


def _check_e2e_goal_to_native_rnic(rnic_build_dir: Path) -> TheoreticalCheck:
    wq_probe = _find_binary(rnic_build_dir, "simllm_rnic_wq_probe")
    dims = ModelDims(
        num_layers=1,
        hidden_size=2048,
        intermediate_size=4096,
        num_heads=16,
        num_kv_heads=8,
        head_size=128,
        vocab_size=32000,
        dtype_bytes=2,
    )
    rec = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[ScheduledRequest("xnode-0", RequestPhase.PREFILL, 16, context_length=16)],
        num_sampled=1,
        sampled_request_ids=["xnode-0"],
    )
    lower_cfg = SerialStepLowererConfig(
        dims=dims,
        tp_ranks=(0, 8),
        provider=_ConstantStepProvider(1_000_000),
    )
    graph = SerialStepLowerer(lower_cfg).lower(rec)
    goal_proj = project_execution_graph_goal(graph)
    goal_has_sends = any("send 32768b " in art.trace.render() for art in goal_proj.artifacts)

    shard_bytes = 32768
    wire_ps = _ceil_serialize_ps(shard_bytes, 400_000_000_000)
    rnic_session = _WqProbeRnicSession(wq_probe, link_gbps=400)
    runtime = CoarseDeviceRuntime(
        CoarseDeviceProfile(rnic_rate_bps=400_000_000_000),
        authority_mode=RnicAuthorityMode.STRUCTURAL,
        native_session=rnic_session,
    )
    exec_res = runtime.execute(graph)
    assert runtime.last_report is not None
    clock = VirtualClock(start_ps=0)
    reducer = CompletionReducer(clock)
    step_res = reducer.reduce(rec, graph, exec_res, runtime.last_report)

    expected_wqe_ps = 1000 + 2000 + wire_ps
    expected_total_ps = 1_000_000 + 4 * expected_wqe_ps
    passed = (
        goal_has_sends
        and rnic_session.last_wqe_jct_ps == expected_wqe_ps
        and rnic_session.committed_wqes == 8
        and step_res.step_latency_ps == expected_total_ps
        and step_res.request_metrics[0].ttft_ps == expected_total_ps
    )
    detail = (
        f"goal_xnode_wqes={rnic_session.committed_wqes}/8 "
        f"wqe_jct_ps={rnic_session.last_wqe_jct_ps}/{expected_wqe_ps} "
        f"ttft_ps={step_res.request_metrics[0].ttft_ps}/{expected_total_ps} (0 ps residual)"
    )
    return TheoreticalCheck(
        scope="e2e-pipeline",
        name="e2e_goal_to_native_rnic_packet_wire",
        passed=passed,
        detail=detail,
    )


def _median_timed_ms(fn: Any, *, warmups: int = 1, repeats: int = 5) -> float:
    for _ in range(warmups):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        gc_was = gc.isenabled()
        if gc_was:
            gc.disable()
        try:
            t0 = time.perf_counter()
            fn()
            t1 = time.perf_counter()
        finally:
            if gc_was:
                gc.enable()
        samples.append((t1 - t0) * 1000.0)
    return max(0.01, statistics.median(samples))


def _bench_c_loop_accel_speedup() -> PerformanceCheck | None:
    if not native_loop_accel_available():
        return None
    stamp = _surrogate_stamp()
    cfg = SurrogateLoopConfig(
        resolved_max_num_scheduled_tokens=64,
        max_num_seqs=16,
        enable_chunked_prefill=True,
        long_prefill_token_threshold=0,
        max_model_len=256,
        queue_policy=SurrogateQueuePolicy.FCFS,
        scheduler_block_size=16,
        num_kv_blocks=256,
        reserve_mode=SurrogateReserveMode.NONE,
        watermark=0.0,
        enable_prefix_caching=True,
    )
    pool = KvPoolSpec("ci:perf:kv", 16 * 128, 16, 256)
    prefix = tuple(range(16))
    reqs = tuple(
        SurrogateRequest(
            request_id=f"perf-{k:03d}",
            arrived_at_ps=(k // 8) * 1_000_000,
            prompt_token_ids=prefix + tuple(range(2000 + 32 * k, 2000 + 32 * k + 32)),
            max_output_tokens=12,
            stop_policy=SurrogateStopPolicy(default_token_id=9000 + k),
        )
        for k in range(192)
    )

    def sink(record: StepRecord) -> StepResult:
        return StepResult(
            step_index=record.step_index,
            step_latency_ps=1_000_000,
            completed_at_ps=record.virtual_time_ps + 1_000_000,
        )

    c_ms = _median_timed_ms(
        lambda: SurrogateServingLoop(cfg, reqs, pool, stamp).run(
            step_sink=sink, _use_native_accel=True
        ),
        warmups=1,
        repeats=5,
    )
    py_ms = _median_timed_ms(
        lambda: SurrogateServingLoop(cfg, reqs, pool, stamp).run(
            step_sink=sink, _use_native_accel=False
        ),
        warmups=1,
        repeats=3,
    )
    speedup = py_ms / c_ms
    min_speedup = 8.0
    return PerformanceCheck(
        scope="perf-py-c",
        name="c_loop_accel_vs_python_speedup",
        passed=(speedup >= min_speedup and c_ms <= 250.0),
        metric_kind="min_speedup_x",
        observed=speedup,
        threshold=min_speedup,
        small_ms=c_ms,
        large_ms=py_ms,
        detail=f"192-req continuous batching: C={c_ms:.2f} ms vs Py={py_ms:.2f} ms ({speedup:.1f}x)",
    )


def _bench_e2e_closed_loop_scaling() -> PerformanceCheck:
    dims = ModelDims(
        num_layers=4,
        hidden_size=4096,
        intermediate_size=14336,
        num_heads=32,
        num_kv_heads=8,
        head_size=128,
        vocab_size=32000,
        dtype_bytes=2,
    )
    lower_cfg = SerialStepLowererConfig(
        dims=dims,
        tp_ranks=(0, 1, 2, 3),
        provider=_ConstantStepProvider(4_000_000),
    )

    def run_steps(step_count: int) -> None:
        clock = VirtualClock(start_ps=0)
        sink = DeviceRuntimeStepSink(lower_cfg)
        sink.bind_clock(clock)
        for s in range(step_count):
            phase = RequestPhase.PREFILL if s == 0 else RequestPhase.DECODE
            rec = StepRecord(
                step_index=s,
                virtual_time_ps=clock.now_ps,
                scheduled=[
                    ScheduledRequest("scale-r0", phase, 16 if s == 0 else 1, context_length=16 + s)
                ],
                num_sampled=1,
                sampled_request_ids=["scale-r0"],
            )
            sink(rec, None)

    small_ms = _median_timed_ms(lambda: run_steps(12), warmups=1, repeats=5)
    large_ms = _median_timed_ms(lambda: run_steps(48), warmups=1, repeats=5)
    ratio = large_ms / small_ms
    max_ratio = 6.5
    max_large_ms = 6000.0
    return PerformanceCheck(
        scope="perf-e2e",
        name="e2e_closed_loop_step_scaling_4x",
        passed=(ratio <= max_ratio and large_ms <= max_large_ms),
        metric_kind="max_4x_ratio",
        observed=ratio,
        threshold=max_ratio,
        small_ms=small_ms,
        large_ms=large_ms,
        detail=(
            f"12->48 TP=4 E2E steps: {small_ms:.2f} ms -> {large_ms:.2f} ms "
            f"(ceiling {max_large_ms:.0f} ms)"
        ),
    )


def _bench_nvlink_packet_calendar_scaling(nvswitch_lib: Path) -> PerformanceCheck:
    def run_transfers(transfer_count: int) -> None:
        eng = _build_nvlink_engine(switched=True, ranks=4, native_switch_lib=nvswitch_lib)
        transfers = tuple(
            NvlinkTransfer(
                extent_id=f"ext-{i}",
                source=i % 4,
                destination=(i + 1) % 4,
                payload_bytes=512,
                released_at_ps=(i // 4) * 5_000,
            )
            for i in range(transfer_count)
        )
        eng.admit(transfers, include_switch=True)
        eng.drain()

    small_ms = _median_timed_ms(lambda: run_transfers(24), warmups=1, repeats=5)
    large_ms = _median_timed_ms(lambda: run_transfers(96), warmups=1, repeats=5)
    ratio = large_ms / small_ms
    max_ratio = 6.5
    return PerformanceCheck(
        scope="perf-backend",
        name="nvlink_packet_calendar_scaling_4x",
        passed=(ratio <= max_ratio and large_ms <= 2500.0),
        metric_kind="max_4x_ratio",
        observed=ratio,
        threshold=max_ratio,
        small_ms=small_ms,
        large_ms=large_ms,
        detail=f"24->96 switched packet transfers: {small_ms:.2f} ms -> {large_ms:.2f} ms",
    )


def _bench_incremental_device_service_scaling(scratch_root: Path) -> PerformanceCheck:
    _, inc_svc = _build_waterfill_services(scratch_root / "perf-mech-store", max_resident=256)

    def run_arrivals(count: int) -> None:
        tx = inc_svc.begin(inc_svc.initial_snapshot("gpu-0"))
        for idx in range(count):
            t_ps = (idx // 2) * 2_100_000 + (idx % 2) * 500_000
            tx.advance(t_ps)
            tx.dispatch_granted(
                ResolvedDeviceServiceRequest(f"s-{idx}", "entry-hbm-1ms"),
                idx,
                t_ps,
            )
        tx.advance((count // 2 + 2) * 2_100_000)
        tx.prepare()
        tx.commit()

    small_ms = _median_timed_ms(lambda: run_arrivals(24), warmups=1, repeats=5)
    large_ms = _median_timed_ms(lambda: run_arrivals(96), warmups=1, repeats=5)
    ratio = large_ms / small_ms
    max_ratio = 7.0
    return PerformanceCheck(
        scope="perf-compute",
        name="incremental_device_service_scaling_4x",
        passed=(ratio <= max_ratio and large_ms <= 2500.0),
        metric_kind="max_4x_ratio",
        observed=ratio,
        threshold=max_ratio,
        small_ms=small_ms,
        large_ms=large_ms,
        detail=f"24->96 overlapping kernel arrivals: {small_ms:.2f} ms -> {large_ms:.2f} ms",
    )


def render_markdown_summary(
    theoretical: list[TheoreticalCheck],
    performance: list[PerformanceCheck],
    overall_passed: bool,
) -> str:
    status_word = "PASS" if overall_passed else "FAIL"
    lines = [
        f"## SimLLM CI Integrity & Performance Report: **{status_word}**",
        "",
    ]
    if theoretical:
        lines.extend(
            [
                "### Theoretical Closeness & E2E Integrity Gates",
                "",
                "| Scope | Gate | Verdict | Theoretical vs Observed Evidence |",
                "| :--- | :--- | :---: | :--- |",
            ]
        )
        for item in theoretical:
            verdict = "PASS" if item.passed else "FAIL"
            lines.append(f"| `{item.scope}` | `{item.name}` | **{verdict}** | {item.detail} |")
        lines.append("")
    if performance:
        lines.extend(
            [
                "### Runtime-Slowdown & Scaling Gates",
                "",
                "| Scope | Gate | Verdict | Metric | Observed | Bound | Timing Detail |",
                "| :--- | :--- | :---: | :--- | :---: | :---: | :--- |",
            ]
        )
        for item in performance:
            verdict = "PASS" if item.passed else "FAIL"
            bound = (
                f">= {item.threshold:.2f}x"
                if item.metric_kind == "min_speedup_x"
                else f"<= {item.threshold:.2f}x"
            )
            obs = f"{item.observed:.2f}x"
            lines.append(
                f"| `{item.scope}` | `{item.name}` | **{verdict}** | "
                f"`{item.metric_kind}` | `{obs}` | `{bound}` | {item.detail} |"
            )
        lines.append("")
    return "\n".join(lines)


def run_suite(
    *,
    mode: str = "all",
    rnic_build_dir: Path | None = None,
    nvswitch_lib: Path | None = None,
) -> dict[str, Any]:
    if mode not in {"all", "integrity", "perf"}:
        raise ValueError(f"unsupported mode: {mode!r}")

    with tempfile.TemporaryDirectory(prefix="simllm-ci-suite-") as tmp:
        scratch = Path(tmp)
        resolved_rnic = _ensure_rnic_build(rnic_build_dir, scratch)
        resolved_nvs = _ensure_nvswitch_lib(nvswitch_lib, scratch)

        cpp_theo, cpp_perf = _run_native_rnic_probe(resolved_rnic, mode)
        theoretical: list[TheoreticalCheck] = list(cpp_theo)
        performance: list[PerformanceCheck] = list(cpp_perf)

        if mode in {"all", "integrity"}:
            theoretical.extend(
                [
                    _check_exact_work_above_float53(),
                    _check_mechanistic_waterfilling(scratch),
                    _check_nccl_ring_and_protocol_laws(),
                    _check_native_nvswitch_crossbar(resolved_nvs),
                    _check_surrogate_c_vs_python_and_queueing(),
                    _check_e2e_dense_tp8_closed_loop(),
                    _check_e2e_moe_overlap_and_precision(),
                    _check_e2e_retained_packet_nvlink(scratch, resolved_nvs),
                    _check_e2e_goal_to_native_rnic(resolved_rnic),
                ]
            )

        if mode in {"all", "perf"}:
            accel_check = _bench_c_loop_accel_speedup()
            if accel_check is not None:
                performance.append(accel_check)
            performance.extend(
                [
                    _bench_e2e_closed_loop_scaling(),
                    _bench_nvlink_packet_calendar_scaling(resolved_nvs),
                    _bench_incremental_device_service_scaling(scratch),
                ]
            )

    overall_passed = all(c.passed for c in theoretical) and all(p.passed for p in performance)
    markdown = render_markdown_summary(theoretical, performance, overall_passed)
    return {
        "schema": "simllm-ci-integrity-and-perf-v1",
        "mode": mode,
        "platform": sys.platform,
        "python_version": sys.version.split()[0],
        "passed": overall_passed,
        "theoretical_check_count": len(theoretical),
        "performance_check_count": len(performance),
        "theoretical_checks": [asdict(c) for c in theoretical],
        "performance_checks": [asdict(p) for p in performance],
        "markdown_summary": markdown,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("all", "integrity", "perf"),
        default="all",
        help="Which subset of CI gates to execute.",
    )
    parser.add_argument(
        "--rnic-build-dir",
        type=Path,
        default=None,
        help="Existing CMake build directory containing simllm_rnic tools.",
    )
    parser.add_argument(
        "--nvswitch-lib",
        type=Path,
        default=None,
        help="Existing compiled libsimllm_nvswitch shared library.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional output path for structured JSON report.",
    )
    parser.add_argument(
        "--summary-md",
        type=Path,
        default=None,
        help="Optional output path for Markdown summary table.",
    )
    args = parser.parse_args(argv)

    if shutil.which("cmake") is None and (
        args.rnic_build_dir is None or args.nvswitch_lib is None
    ):
        print("error: cmake is required when prebuilt native directories are not supplied", file=sys.stderr)
        return 2

    report = run_suite(
        mode=args.mode,
        rnic_build_dir=args.rnic_build_dir,
        nvswitch_lib=args.nvswitch_lib,
    )
    markdown = report["markdown_summary"]

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps({k: v for k, v in report.items() if k != "markdown_summary"}, indent=2)
            + "\n",
            encoding="utf-8",
        )
    if args.summary_md is not None:
        args.summary_md.parent.mkdir(parents=True, exist_ok=True)
        args.summary_md.write_text(markdown + "\n", encoding="utf-8")

    gh_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_summary:
        with Path(gh_summary).open("a", encoding="utf-8") as handle:
            handle.write(markdown + "\n")

    print(markdown)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
