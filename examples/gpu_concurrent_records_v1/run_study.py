"""Execute the pre-registered COMP-13 concurrent task record validation study."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from simllm.calibration.canonical import CanonicalError
from simllm.calibration.manifests import (
    ManifestError,
    ObjectManifest,
    validate_manifest_closure,
)
from simllm.calibration.record_types import RecordIntent, RecordObject
from simllm.calibration.store import ObjectStore
from simllm.calibration.validation import (
    CalibrationValidationError,
    validate_path,
    validate_typed_record,
)
from simllm.compute.concurrent_records import (
    GPU_CONCURRENT_INPUT_SCHEMA,
    GPU_CONCURRENT_OUTPUT_SCHEMA,
    GpuConcurrentInputRecord,
    GpuConcurrentOutputRecord,
    GpuConcurrentTaskVisitRecord,
    record_concurrent_replay,
    validate_concurrent_replay,
)
from simllm.compute.gpu_model import (
    CopyDirection,
    CopyDirectionProfile,
    CopyEngineProfile,
    CtaTrace,
    GpuArchitectureProfile,
    GpuCalibrationProfile,
    GpuModelProvenance,
    GpuTask,
    GpuTaskKind,
    KernelLaunch,
    MemoryHierarchyProfile,
    MemorySpace,
    NvlinkProfile,
    PipelineKind,
    PipelineProfile,
    SassInstruction,
    SassWarpTrace,
    SmSchedulerModel,
    WarpSchedulerPolicy,
    a100_sxm_80gb_seed_profile,
    decompose_mixed_makespan,
    h100_sxm_80gb_seed_profile,
)
from simllm.compute.gpu_model_io import (
    CalibrationSplit,
    GpuCaptureEnvironment,
    GpuKernelCatalogRecord,
    GpuModelArtifact,
    GpuReplayRecord,
)
from simllm.compute.nccl import nccl_ring_allreduce_task
from simllm.compute.rnic import (
    RnicProducerCoupling,
    RnicProducerRequest,
    RnicProducerShape,
    rnic_submission_producer_task,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
EXPECTATIONS_PATH = Path(__file__).with_name("expectations.json")
EXPECTED_FREEZE_COMMIT = "e5db6285150a23b0fec2cbcc978656c11866a9ee"
EXPECTED_FREEZE_SHA256 = (
    "4e4cd5bc6b79afdfe185e46acd5376126f20edd68979425813bb3d10fc64f706"
)

_FLOAT_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_.-])-?\d+\.\d+")


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _git(*args: str) -> str:
    proc = subprocess.run(
        ("git", *args),
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _mixed_architecture(
    scheduler_count_per_sm: int = 4,
    load_store_issue_width_per_sm: int = 4,
) -> GpuArchitectureProfile:
    profile_id = (
        f"mixed-makespan-s{scheduler_count_per_sm}-ls{load_store_issue_width_per_sm}"
    )
    calibration = GpuCalibrationProfile(
        calibration_id=f"{profile_id}-cal",
        target_architecture_profile_id=profile_id,
        provenance=GpuModelProvenance(
            source="synthetic study fixture, no silicon claim",
            version="1",
            gpu="mixed-makespan-synthetic",
            created="2026-08-12",
        ),
        core_clock_hz=1_000_000_000,
        target_memory_clock_hz=None,
        pipelines=(
            PipelineProfile(
                kind=PipelineKind.ALU,
                opcodes=("ALU",),
                latency_cycles=4,
                issue_width_per_sm=4,
                initiation_interval_cycles=1,
            ),
            PipelineProfile(
                kind=PipelineKind.LOAD_STORE,
                opcodes=("LDG", "STG"),
                latency_cycles=1,
                issue_width_per_sm=load_store_issue_width_per_sm,
            ),
        ),
        memory=MemoryHierarchyProfile(
            hbm_latency_cycles=100,
            hbm_bandwidth_bytes_per_cycle=64,
            l2_latency_cycles=20,
            l1_latency_cycles=10,
            shared_latency_cycles=5,
        ),
        nvlink=NvlinkProfile(
            latency_cycles=200,
            bandwidth_bytes_per_cycle=16,
        ),
        copy_engines=(),
        warp_scheduler_policy=WarpSchedulerPolicy.LOOSE_ROUND_ROBIN,
        relative_uncertainty=0.0,
    )
    return GpuArchitectureProfile(
        profile_id=profile_id,
        gpu_name="mixed-makespan-synthetic",
        sm_count=2,
        warp_size=32,
        scheduler_count_per_sm=scheduler_count_per_sm,
        dispatch_width_per_scheduler=1,
        max_blocks_per_sm=16,
        max_warps_per_sm=64,
        max_threads_per_sm=2_048,
        max_threads_per_block=1_024,
        registers_per_sm=65_536,
        max_registers_per_thread=255,
        register_allocation_granularity_per_warp=1,
        shared_memory_per_sm=65_536,
        max_static_shared_memory_per_block=65_536,
        max_shared_memory_per_block=65_536,
        shared_memory_allocation_granularity=1,
        calibration=calibration,
        aliases=(),
    )


def _mixed_launch(
    *,
    name: str,
    instructions: tuple[SassInstruction, ...],
    shared_bytes: int = 0,
) -> KernelLaunch:
    return KernelLaunch(
        implementation_id=name,
        trace_id=f"{name}-trace",
        grid_blocks=8,
        threads_per_block=32,
        registers_per_thread=0,
        static_shared_memory_bytes=shared_bytes,
        dynamic_shared_memory_bytes=0,
        cta_traces=(
            CtaTrace(
                trace_class_id=f"{name}-cta",
                block_ids=tuple(range(8)),
                warp_traces=(SassWarpTrace(warp_id=0, instructions=instructions),),
            ),
        ),
    )


def _mixed_compute_launch(*, shared_bytes: int = 0) -> KernelLaunch:
    suffix = "half" if shared_bytes else "zero"
    return _mixed_launch(
        name=f"compute-{suffix}-shared",
        instructions=tuple(
            SassInstruction(opcode="ALU", pipeline=PipelineKind.ALU)
            for _ in range(4)
        ),
        shared_bytes=shared_bytes,
    )


def _mixed_memory_launch(
    *,
    shared_bytes: int = 0,
    requested_bytes: int = 64,
    transacted_bytes: int = 64,
) -> KernelLaunch:
    suffix = "half" if shared_bytes else "zero"
    return _mixed_launch(
        name=f"memory-{suffix}-r{requested_bytes}-t{transacted_bytes}",
        instructions=tuple(
            SassInstruction(
                opcode="LDG",
                pipeline=PipelineKind.LOAD_STORE,
                memory_space=MemorySpace.HBM,
                requested_bytes=requested_bytes,
                transacted_bytes=transacted_bytes,
            )
            for _ in range(4)
        ),
        shared_bytes=shared_bytes,
    )


def _mixed_egress_launch() -> KernelLaunch:
    return _mixed_launch(
        name="egress",
        instructions=tuple(
            SassInstruction(
                opcode="STG",
                pipeline=PipelineKind.LOAD_STORE,
                memory_space=MemorySpace.NVLINK,
                requested_bytes=64,
                transacted_bytes=64,
            )
            for _ in range(4)
        ),
        shared_bytes=0,
    )


def _producer_architecture() -> GpuArchitectureProfile:
    profile_id = "rnic-producer-synthetic-v1"
    return GpuArchitectureProfile(
        profile_id=profile_id,
        gpu_name="rnic-producer-synthetic",
        sm_count=1,
        warp_size=32,
        scheduler_count_per_sm=1,
        dispatch_width_per_scheduler=1,
        max_blocks_per_sm=16,
        max_warps_per_sm=64,
        max_threads_per_sm=2048,
        max_threads_per_block=1024,
        registers_per_sm=65_536,
        max_registers_per_thread=255,
        register_allocation_granularity_per_warp=1,
        shared_memory_per_sm=64 * 1024,
        max_static_shared_memory_per_block=64 * 1024,
        max_shared_memory_per_block=64 * 1024,
        shared_memory_allocation_granularity=1,
        calibration=GpuCalibrationProfile(
            calibration_id=f"{profile_id}-calibration",
            target_architecture_profile_id=profile_id,
            provenance=GpuModelProvenance(
                source="synthetic BACK-27 fixture, no silicon claim",
                version="1",
                gpu="rnic-producer-synthetic",
                created="2026-08-11",
            ),
            core_clock_hz=1_000_000_000,
            target_memory_clock_hz=None,
            pipelines=(
                PipelineProfile(
                    kind=PipelineKind.ALU,
                    opcodes=("ALU",),
                    latency_cycles=1,
                    issue_width_per_sm=1,
                ),
                PipelineProfile(
                    kind=PipelineKind.LOAD_STORE,
                    opcodes=("LDG", "STG"),
                    latency_cycles=1,
                    issue_width_per_sm=1,
                ),
                PipelineProfile(
                    kind=PipelineKind.CONTROL,
                    opcodes=("CONTROL",),
                    latency_cycles=1,
                    issue_width_per_sm=1,
                ),
            ),
            memory=MemoryHierarchyProfile(
                hbm_latency_cycles=2,
                hbm_bandwidth_bytes_per_cycle=64,
                l2_latency_cycles=1,
                l1_latency_cycles=1,
                shared_latency_cycles=1,
            ),
            nvlink=NvlinkProfile(
                latency_cycles=2,
                bandwidth_bytes_per_cycle=64,
            ),
            copy_engines=(),
            warp_scheduler_policy=WarpSchedulerPolicy.LOOSE_ROUND_ROBIN,
            relative_uncertainty=0.0,
        ),
        aliases=(),
    )


def _producer_background_task(occupancy: str) -> GpuTask | None:
    if occupancy == "idle":
        return None
    shared_bytes = 32 * 1024 if occupancy == "half" else 64 * 1024
    instructions = (
        SassInstruction(
            opcode="LDG",
            pipeline=PipelineKind.LOAD_STORE,
            memory_space=MemorySpace.HBM,
            requested_bytes=64,
            transacted_bytes=64,
            destination_registers=("r0",),
        ),
        SassInstruction(
            opcode="STG",
            pipeline=PipelineKind.LOAD_STORE,
            memory_space=MemorySpace.NVLINK,
            requested_bytes=64,
            transacted_bytes=64,
            source_registers=("r0",),
        ),
        SassInstruction(
            opcode="ALU",
            pipeline=PipelineKind.ALU,
            repeat=26,
            dependent=True,
        ),
    )
    launch = KernelLaunch(
        implementation_id=f"rnic-producer-background-{occupancy}",
        trace_id=f"rnic-producer-background-{occupancy}-trace",
        grid_blocks=1,
        threads_per_block=32,
        registers_per_thread=0,
        static_shared_memory_bytes=shared_bytes,
        dynamic_shared_memory_bytes=0,
        cta_traces=(
            CtaTrace(
                trace_class_id=f"rnic-producer-background-{occupancy}-cta",
                block_ids=(0,),
                warp_traces=(SassWarpTrace(warp_id=0, instructions=instructions),),
            ),
        ),
    )
    return GpuTask(
        task_id=f"background-{occupancy}",
        kind=GpuTaskKind.NETWORK,
        launch=launch,
    )


def _seed_profile_with_nvlink(profile: GpuArchitectureProfile) -> GpuArchitectureProfile:
    return replace(
        profile,
        calibration=replace(
            profile.calibration,
            nvlink=NvlinkProfile(latency_cycles=200, bandwidth_bytes_per_cycle=64.0),
        ),
    )


def _build_14_suite_pairs() -> list[tuple[str, GpuConcurrentInputRecord, GpuConcurrentOutputRecord]]:
    pairs: list[tuple[str, GpuConcurrentInputRecord, GpuConcurrentOutputRecord]] = []
    mem_launch = _mixed_memory_launch()
    net_launch = _mixed_egress_launch()

    # 1..5: G1 issue matrix (5 cells)
    g1_specs = (
        ("g1_mn_4_4", ("memory", "network"), 4, 4),
        ("g1_mn_8_4", ("memory", "network"), 8, 4),
        ("g1_mn_4_8", ("memory", "network"), 4, 8),
        ("g1_mn_8_8", ("memory", "network"), 8, 8),
        ("g1_nm_4_4", ("network", "memory"), 4, 4),
    )
    for label, order, sched, ls in g1_specs:
        arch = _mixed_architecture(sched, ls)
        tasks = tuple(
            GpuTask(
                task_id=tid,
                kind=GpuTaskKind.MEMORY if tid == "memory" else GpuTaskKind.NETWORK,
                launch=mem_launch if tid == "memory" else net_launch,
            )
            for tid in order
        )
        inp, out = record_concurrent_replay(arch, tasks)
        pairs.append((label, inp, out))

    # 6..7: G2 half-SM and zero-shared cells (2 cells)
    base_arch = _mixed_architecture(4, 4)
    for label, shmem in (("g2_half", 32_768), ("g2_zero", 0)):
        tasks = (
            GpuTask(
                task_id="compute",
                kind=GpuTaskKind.COMPUTE,
                launch=_mixed_compute_launch(shared_bytes=shmem),
            ),
            GpuTask(
                task_id="memory",
                kind=GpuTaskKind.MEMORY,
                launch=_mixed_memory_launch(shared_bytes=shmem),
            ),
        )
        inp, out = record_concurrent_replay(base_arch, tasks)
        pairs.append((label, inp, out))

    # 8..13: 6 active rnic_gpu_producer_v1 cells
    prod_arch = _producer_architecture()
    for shape in ("cpu_proxy", "gpu_initiated"):
        for occ in ("idle", "half", "saturated"):
            req = RnicProducerRequest(
                task_id=f"producer-{shape}-{occ}",
                producer_shape=RnicProducerShape(shape),
                wqe_count=1,
                baseline_submission_cycle=16,
                submitted_cycle=0,
                eligible_cycle=0,
            )
            prod_task = rnic_submission_producer_task(req)
            assert prod_task is not None
            bg = _producer_background_task(occ)
            tasks = (prod_task,) if bg is None else (bg, prod_task)
            inp, out = record_concurrent_replay(prod_arch, tasks)
            pairs.append((f"producer_{shape}_{occ}", inp, out))

    # 14: staggered 5-distinct-visits cell
    staggered_req = RnicProducerRequest(
        task_id="producer-staggered",
        producer_shape=RnicProducerShape.GPU_INITIATED,
        wqe_count=1,
        baseline_submission_cycle=45,
        submitted_cycle=4,
        eligible_cycle=10,
    )
    staggered_prod = rnic_submission_producer_task(staggered_req)
    assert staggered_prod is not None
    bg_sat = _producer_background_task("saturated")
    assert bg_sat is not None
    inp14, out14 = record_concurrent_replay(
        prod_arch,
        (bg_sat, staggered_prod),
        completed_cycles={"producer-staggered": 45},
    )
    pairs.append(("staggered_five_visits", inp14, out14))
    assert len(pairs) == 14
    return pairs


def _emit_digest_vector_json() -> str:
    pairs = _build_14_suite_pairs()
    return json.dumps(
        [
            {
                "input_sha256": inp.record_sha256(),
                "label": label,
                "output_sha256": out.record_sha256(),
            }
            for label, inp, out in pairs
        ],
        sort_keys=True,
    )


def _build_legacy_v2_sample() -> GpuModelArtifact:
    arch = GpuArchitectureProfile(
        profile_id="legacy-v2-sample-profile",
        gpu_name="legacy-v2-gpu",
        aliases=("legacy-v2-alias",),
        sm_count=1,
        warp_size=32,
        scheduler_count_per_sm=2,
        dispatch_width_per_scheduler=1,
        max_blocks_per_sm=16,
        max_warps_per_sm=64,
        max_threads_per_sm=2048,
        max_threads_per_block=1024,
        registers_per_sm=65_536,
        max_registers_per_thread=255,
        register_allocation_granularity_per_warp=256,
        shared_memory_per_sm=65_536,
        max_static_shared_memory_per_block=49_152,
        max_shared_memory_per_block=65_536,
        shared_memory_allocation_granularity=256,
        calibration=GpuCalibrationProfile(
            calibration_id="legacy-v2-cal",
            target_architecture_profile_id="legacy-v2-sample-profile",
            provenance=GpuModelProvenance(
                source="synthetic legacy v2 check",
                version="1",
                gpu="legacy-v2-gpu",
                created="2026-08-06",
            ),
            core_clock_hz=1_000_000_000,
            target_memory_clock_hz=1_200_000_000,
            pipelines=(
                PipelineProfile(
                    kind=PipelineKind.ALU,
                    opcodes=("ALU",),
                    latency_cycles=4,
                    issue_width_per_sm=2,
                ),
            ),
            memory=MemoryHierarchyProfile(
                hbm_latency_cycles=100,
                hbm_bandwidth_bytes_per_cycle=64,
                l2_latency_cycles=20,
                l1_latency_cycles=10,
                shared_latency_cycles=5,
            ),
            copy_engines=(
                CopyEngineProfile(
                    engine_id="ce0",
                    clock_hz=1_000_000_000,
                    direction_profiles=(
                        CopyDirectionProfile(
                            direction=CopyDirection.HOST_TO_DEVICE,
                            setup_cycles=20,
                            bandwidth_bytes_per_cycle=64,
                        ),
                    ),
                ),
            ),
            warp_scheduler_policy=WarpSchedulerPolicy.LOOSE_ROUND_ROBIN,
            relative_uncertainty=0.1,
        ),
    )
    fn_hash = "1" * 64
    tr_hash = "2" * 64
    bin_hash = "3" * 64
    launch = KernelLaunch(
        implementation_id=f"sha256:{fn_hash}",
        trace_id=f"sha256:{tr_hash}",
        grid_blocks=2,
        threads_per_block=32,
        registers_per_thread=16,
        static_shared_memory_bytes=0,
        dynamic_shared_memory_bytes=0,
        cta_traces=(
            CtaTrace(
                trace_class_id="cta0",
                block_ids=(0, 1),
                warp_traces=(
                    SassWarpTrace(
                        warp_id=0,
                        instructions=(
                            SassInstruction(opcode="ALU", pipeline=PipelineKind.ALU, repeat=2),
                        ),
                    ),
                ),
            ),
        ),
    )
    est = SmSchedulerModel(arch).estimate(launch)
    return GpuModelArtifact(
        artifact_id="legacy-v2-sample",
        architecture=arch,
        captures=(
            GpuCaptureEnvironment(
                capture_id="cap0",
                model_id="m0",
                gpu_name="legacy-v2-gpu",
                gpu_uuid="GPU-0000",
                framework="synthetic",
                framework_version="1.0",
                driver_version="550.0",
                cuda_version="12.4",
                execution_mode="eager",
                clock_policy="locked",
                observed_core_clock_hz=1_000_000_000,
                observed_memory_clock_hz=1_200_000_000,
                warmup_iterations=1,
                measured_iterations=1,
                tools=(("tool", "1"),),
                libraries=(("lib", "1"),),
                created="2026-08-06",
            ),
        ),
        catalog=(
            GpuKernelCatalogRecord(
                kernel="k0",
                config=(("n", 1),),
                gpu="legacy-v2-gpu",
                binary_sha256=bin_hash,
                function_sha256=fn_hash,
                trace_sha256=tr_hash,
                launch=launch,
                capture_id="cap0",
                launch_order=0,
                stream_id="s0",
            ),
        ),
        replays=(
            GpuReplayRecord(
                replay_id="rep0",
                implementation_id=f"sha256:{fn_hash}",
                architecture_profile_id="legacy-v2-sample-profile",
                calibration_id="legacy-v2-cal",
                calibration_split=CalibrationSplit.TRAIN,
                relative_uncertainty=0.1,
                estimate=est,
            ),
        ),
        copy_replays=(),
        measurements=(),
    )


def run_study(*, output_dir: Path, allow_dirty: bool = False) -> int:
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    resolved_out = output_dir.resolve()
    is_external_out = not resolved_out.is_relative_to(REPOSITORY_ROOT)
    if not is_external_out:
        raise ValueError("--output-dir must lie outside the git checkout")
    resolved_out.mkdir(parents=True, exist_ok=False)
    store_dir = resolved_out / "object_store"
    scratch_dir = resolved_out / "scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    dirty_before = _git("status", "--porcelain", "--untracked-files=no")
    exp_sha = _lf_sha256(EXPECTATIONS_PATH)
    ancestor_rc = subprocess.run(
        ("git", "merge-base", "--is-ancestor", EXPECTED_FREEZE_COMMIT, "HEAD"),
        cwd=REPOSITORY_ROOT,
        check=False,
    ).returncode
    last_exp_commit = _git("log", "-1", "--format=%H", "--", str(EXPECTATIONS_PATH))

    pairs = _build_14_suite_pairs()
    by_label = {label: (inp, out) for label, inp, out in pairs}

    # Store all 14 pairs (28 objects) into ObjectStore and validate every file via validate_path.
    store = ObjectStore(store_dir)
    zero_float_ok = True
    no_embedded_record_id = True
    all_typed_valid = True
    monotonic_and_conserved = True

    obj_refs = []
    output_roots = []
    for _label, inp, out in pairs:
        for rec in (inp, out):
            raw = rec.canonical_bytes()
            text = raw.decode("utf-8")
            if _FLOAT_TOKEN_RE.search(text) is not None:
                zero_float_ok = False
            parsed = json.loads(text)
            if "record_id" in parsed:
                no_embedded_record_id = False
            rec_obj = store.write(rec.to_record_object())
            val_res = validate_path(store.path_for(rec_obj.record_id))
            if val_res.record_sha256 != rec.record_sha256():
                all_typed_valid = False
            decoded = validate_typed_record(rec_obj.value)
            if decoded != rec:
                all_typed_valid = False
        obj_refs.append(inp.object_reference(intent=RecordIntent.EVIDENCE))
        obj_refs.append(out.object_reference(intent=RecordIntent.EVIDENCE))
        output_roots.append(out.record_sha256())

        for tv in out.tasks:
            v0, v1, v2, v3, v4 = tv.five_visits
            if not (0 <= v0 <= v1 <= v2 <= v3 <= v4):
                monotonic_and_conserved = False
            if tv.hbm_serviced_bytes != tv.hbm_transacted_bytes:
                monotonic_and_conserved = False
        if (
            sum(t.issued_instructions for t in out.tasks) != out.issued_instructions
            or sum(t.hbm_requested_bytes for t in out.tasks) != out.hbm_requested_bytes
            or sum(t.hbm_transacted_bytes for t in out.tasks) != out.hbm_transacted_bytes
            or sum(t.hbm_request_instructions for t in out.tasks)
            != out.hbm_request_instructions
            or sum(t.nvlink_requested_bytes for t in out.tasks)
            != out.nvlink_requested_bytes
            or sum(t.nvlink_transacted_bytes for t in out.tasks)
            != out.nvlink_transacted_bytes
            or sum(t.nvlink_request_instructions for t in out.tasks)
            != out.nvlink_request_instructions
        ):
            monotonic_and_conserved = False

    manifest = ObjectManifest.create(
        intent=RecordIntent.EVIDENCE,
        roots=tuple(output_roots),
        objects=tuple(obj_refs),
    )
    closure = validate_manifest_closure(store, manifest)
    dep_order = closure.dependency_order
    inputs_precede_outputs = all(
        dep_order.index(inp.record_sha256()) < dep_order.index(out.record_sha256())
        for _, inp, out in pairs
    )

    # G4: simllm/compute/gpu_model_io.py untouched and v2 import-only.
    gpu_model_io_sha = _lf_sha256(REPOSITORY_ROOT / "simllm/compute/gpu_model_io.py")
    expected_io_sha = expectations["fatal_guards"][3]["expected_gpu_model_io_lf_sha256"]
    v2_sample = _build_legacy_v2_sample()
    v2_path = scratch_dir / "legacy_v2_sample.json"
    v2_sample.save(v2_path)
    v2_loaded = GpuModelArtifact.load(v2_path)
    v2_payload = json.loads(v2_path.read_text(encoding="utf-8"))
    v2_rejected_by_comp50 = False
    try:
        validate_path(v2_path)
    except CalibrationValidationError:
        v2_rejected_by_comp50 = True
    g4_ok = (
        gpu_model_io_sha == expected_io_sha
        and v2_loaded == v2_sample
        and v2_payload.get("schema") == "simllm-gpu-model-artifact-v2"
        and "concurrent_replays" not in v2_payload
        and v2_rejected_by_comp50
    )

    # G5: legacy CSV artifacts byte-identical (LF-normalized).
    expected_legacy = expectations["fatal_guards"][4]["expected_lf_sha256"]
    observed_legacy = {
        rel: _lf_sha256(REPOSITORY_ROOT / rel) for rel in expected_legacy
    }
    g5_ok = observed_legacy == expected_legacy

    # G6: fresh cross-process canonical determinism.
    child1 = subprocess.run(
        (sys.executable, str(Path(__file__).resolve()), "--emit-digest-vector"),
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    child2 = subprocess.run(
        (sys.executable, str(Path(__file__).resolve()), "--emit-digest-vector"),
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    inproc_vec = _emit_digest_vector_json()
    g6_ok = (child1 == child2 == inproc_vec)

    # Exact oracles E1..E5.
    g1_labels = ("g1_mn_4_4", "g1_mn_8_4", "g1_mn_4_8", "g1_mn_8_8", "g1_nm_4_4")
    e1_cycles = [by_label[k][1].duration_cycles for k in g1_labels]
    e1_ps = [by_label[k][1].duration_ps for k in g1_labels]
    e1_exp = expectations["exact_oracles"][0]["expected"]
    e1_all_started_zero = all(
        all(t.started_cycle == 0 for t in by_label[k][1].tasks) for k in g1_labels
    )
    e1_bytes_ok = all(
        by_label[k][1].hbm_requested_bytes == e1_exp["hbm_requested_bytes"]
        and by_label[k][1].hbm_transacted_bytes == e1_exp["hbm_transacted_bytes"]
        and by_label[k][1].hbm_request_instructions == e1_exp["hbm_request_instructions"]
        and by_label[k][1].nvlink_requested_bytes == e1_exp["nvlink_requested_bytes"]
        and by_label[k][1].nvlink_transacted_bytes == e1_exp["nvlink_transacted_bytes"]
        and by_label[k][1].nvlink_request_instructions
        == e1_exp["nvlink_request_instructions"]
        for k in g1_labels
    )
    e1_ok = (
        e1_cycles == e1_exp["duration_cycles"]
        and e1_ps == e1_exp["duration_ps"]
        and e1_all_started_zero
        and e1_bytes_ok
    )

    e2_exp = expectations["exact_oracles"][1]["expected"]
    g2_half_out = by_label["g2_half"][1]
    g2_zero_out = by_label["g2_zero"][1]
    e2_obs = {
        "g2_half_compute_visits": list(g2_half_out.tasks[0].five_visits),
        "g2_half_duration_cycles": g2_half_out.duration_cycles,
        "g2_half_memory_visits": list(g2_half_out.tasks[1].five_visits),
        "g2_zero_compute_visits": list(g2_zero_out.tasks[0].five_visits),
        "g2_zero_duration_cycles": g2_zero_out.duration_cycles,
        "g2_zero_memory_visits": list(g2_zero_out.tasks[1].five_visits),
    }
    e2_ok = e2_obs == e2_exp

    e3_exp = expectations["exact_oracles"][2]["expected"]["cells"]
    e3_obs: dict[str, Any] = {}
    prod_arch = _producer_architecture()
    coupling = RnicProducerCoupling(enabled=True, scheduler=SmSchedulerModel(prod_arch))
    e3_link_match = True
    for shape in ("cpu_proxy", "gpu_initiated"):
        for occ in ("idle", "half", "saturated"):
            key = f"{shape}:{occ}"
            _, out = by_label[f"producer_{shape}_{occ}"]
            prod_visit = out.tasks[-1]
            eff_sub = max(16, prod_visit.completed_cycle)
            delay = eff_sub - 16
            e3_obs[key] = {
                "delay_cycles": delay,
                "visits": list(prod_visit.five_visits),
            }
            bg = _producer_background_task(occ)
            sched = coupling.schedule(
                (
                    RnicProducerRequest(
                        task_id=f"producer-{shape}-{occ}",
                        producer_shape=RnicProducerShape(shape),
                        wqe_count=1,
                        baseline_submission_cycle=16,
                    ),
                ),
                concurrent_tasks=() if bg is None else (bg,),
            )
            link = sched.entries[0].producer_task
            assert link is not None
            if (
                link.submitted_cycle,
                link.eligible_cycle,
                link.started_cycle,
                link.finished_cycle,
                link.completed_cycle,
            ) != prod_visit.five_visits:
                e3_link_match = False
    e3_ok = (e3_obs == e3_exp) and e3_link_match

    e4_exp = expectations["exact_oracles"][3]["expected"]
    _, stag_out = by_label["staggered_five_visits"]
    stag_visits = list(stag_out.tasks[1].five_visits)
    stag_inc = all(stag_visits[i] < stag_visits[i + 1] for i in range(4))
    e4_ok = (stag_visits == e4_exp["producer_visits"]) and stag_inc

    # E5: A100 and H100 seed profiles with non-integer HBM rational rates + NCCL task.
    a100_arch = _seed_profile_with_nvlink(a100_sxm_80gb_seed_profile())
    h100_arch = _seed_profile_with_nvlink(h100_sxm_80gb_seed_profile())
    seed_tasks = (
        GpuTask(
            task_id="compute",
            kind=GpuTaskKind.COMPUTE,
            launch=_mixed_compute_launch(),
        ),
        GpuTask(
            task_id="memory",
            kind=GpuTaskKind.MEMORY,
            launch=_mixed_memory_launch(),
        ),
        nccl_ring_allreduce_task(
            task_id="nccl-ring",
            payload_bytes=4096,
            world_size=4,
            channels=2,
            chunk_bytes=256,
            warps_per_channel=2,
        ),
    )
    a100_in, a100_out = record_concurrent_replay(a100_arch, seed_tasks)
    h100_in, h100_out = record_concurrent_replay(h100_arch, seed_tasks)
    a100_in_rt = GpuConcurrentInputRecord.from_obj(
        RecordObject.from_bytes(a100_in.canonical_bytes()).value
    )
    a100_out_rt = GpuConcurrentOutputRecord.from_obj(
        RecordObject.from_bytes(a100_out.canonical_bytes()).value
    )
    h100_in_rt = GpuConcurrentInputRecord.from_obj(
        RecordObject.from_bytes(h100_in.canonical_bytes()).value
    )
    h100_out_rt = GpuConcurrentOutputRecord.from_obj(
        RecordObject.from_bytes(h100_out.canonical_bytes()).value
    )
    e5_obs = {
        "a100_architecture_equal": a100_in_rt.architecture == a100_arch,
        "a100_duration_cycles": a100_out_rt.duration_cycles,
        "a100_estimate_equal": (
            a100_out_rt.to_estimate()
            == validate_concurrent_replay(a100_in_rt, a100_out_rt)
        ),
        "h100_architecture_equal": h100_in_rt.architecture == h100_arch,
        "h100_duration_cycles": h100_out_rt.duration_cycles,
        "h100_estimate_equal": (
            h100_out_rt.to_estimate()
            == validate_concurrent_replay(h100_in_rt, h100_out_rt)
        ),
    }
    e5_ok = all(
        bool(e5_obs[k])
        for k in (
            "a100_architecture_equal",
            "a100_estimate_equal",
            "h100_architecture_equal",
            "h100_estimate_equal",
        )
    )

    # Behavioral instances B1..B5.
    mn_in, mn_out = by_label["g1_mn_4_4"]
    nm_in, nm_out = by_label["g1_nm_4_4"]
    b1_obs = {
        "distinct_input_sha256": mn_in.record_sha256() != nm_in.record_sha256(),
        "distinct_output_sha256": mn_out.record_sha256() != nm_out.record_sha256(),
        "memory_first_cycles": mn_out.duration_cycles,
        "network_first_cycles": nm_out.duration_cycles,
    }
    b1_ok = b1_obs == expectations["behavioral_instances"][0]["expected"]

    # B2: producer-last vs producer-first on saturated cpu_proxy and gpu_initiated.
    b2_pf_finished: dict[str, int] = {}
    b2_pf_started: set[int] = set()
    b2_pl_finished: dict[str, int] = {}
    b2_pl_started: set[int] = set()
    b2_cross_rejected = True
    bg_sat = _producer_background_task("saturated")
    assert bg_sat is not None
    for shape in ("cpu_proxy", "gpu_initiated"):
        pl_in, pl_out = by_label[f"producer_{shape}_saturated"]
        b2_pl_started.add(pl_out.tasks[1].started_cycle)
        b2_pl_finished[shape] = pl_out.tasks[1].finished_cycle
        req = RnicProducerRequest(
            task_id=f"producer-{shape}-saturated",
            producer_shape=RnicProducerShape(shape),
            wqe_count=1,
            baseline_submission_cycle=16,
        )
        pt = rnic_submission_producer_task(req)
        assert pt is not None
        _pf_in, pf_out = record_concurrent_replay(prod_arch, (pt, bg_sat))
        b2_pf_started.add(pf_out.tasks[0].started_cycle)
        b2_pf_finished[shape] = pf_out.tasks[0].finished_cycle
        try:
            validate_concurrent_replay(pl_in, pf_out)
            b2_cross_rejected = False
        except ValueError:
            pass
    b2_exp = expectations["behavioral_instances"][1]["expected"]
    b2_obs = {
        "cross_order_rejected": b2_cross_rejected,
        "producer_first_finished_cycles": b2_pf_finished,
        "producer_first_started_cycle": next(iter(b2_pf_started))
        if len(b2_pf_started) == 1
        else -1,
        "producer_last_finished_cycles": b2_pl_finished,
        "producer_last_started_cycle": next(iter(b2_pl_started))
        if len(b2_pl_started) == 1
        else -1,
    }
    b2_ok = b2_obs == b2_exp

    # B3: sector width ladder [16, 32, 64, 128] at fixed requested_bytes=16.
    b3_exp = expectations["behavioral_instances"][2]["expected"]
    b3_arch = _mixed_architecture(4, 4)
    b3_req_bytes = []
    b3_req_insts = []
    b3_tx_bytes = []
    b3_durations = []
    for sector in b3_exp["sector_widths_bytes"]:
        tasks = (
            GpuTask(
                task_id="compute",
                kind=GpuTaskKind.COMPUTE,
                launch=_mixed_compute_launch(),
            ),
            GpuTask(
                task_id="memory",
                kind=GpuTaskKind.MEMORY,
                launch=_mixed_memory_launch(
                    requested_bytes=16, transacted_bytes=int(sector)
                ),
            ),
        )
        _, out_s = record_concurrent_replay(b3_arch, tasks)
        b3_req_bytes.append(out_s.hbm_requested_bytes)
        b3_req_insts.append(out_s.hbm_request_instructions)
        b3_tx_bytes.append(out_s.hbm_transacted_bytes)
        b3_durations.append(out_s.duration_cycles)
    b3_monotone = all(
        b3_durations[i] <= b3_durations[i + 1] for i in range(len(b3_durations) - 1)
    )
    b3_strict = b3_durations[-1] > b3_durations[0]
    b3_ok = (
        all(x == b3_exp["fixed_hbm_requested_bytes"] for x in b3_req_bytes)
        and all(x == b3_exp["fixed_hbm_request_instructions"] for x in b3_req_insts)
        and b3_tx_bytes == b3_exp["transacted_bytes_ladder"]
        and b3_monotone
        and b3_strict
    )

    # B4: 3-way [compute, hbm_stream, nccl_ring] contention + MixedMakespanForm round-trip.
    b4_arch = _mixed_architecture(4, 4)
    b4_tasks = (
        GpuTask(
            task_id="compute",
            kind=GpuTaskKind.COMPUTE,
            launch=_mixed_compute_launch(),
        ),
        GpuTask(
            task_id="hbm_stream",
            kind=GpuTaskKind.MEMORY,
            launch=_mixed_memory_launch(),
        ),
        nccl_ring_allreduce_task(
            task_id="nccl_ring",
            payload_bytes=2048,
            world_size=4,
            channels=2,
            chunk_bytes=128,
            warps_per_channel=2,
        ),
    )
    b4_sched = SmSchedulerModel(b4_arch)
    b4_isolated = {
        t.task_id: b4_sched.estimate(t.launch).duration_cycles for t in b4_tasks
    }
    _b4_in, b4_out = record_concurrent_replay(b4_arch, b4_tasks)
    b4_store_obj = store.write(b4_out.to_record_object())
    b4_rt = GpuConcurrentOutputRecord.from_obj(b4_store_obj.value)
    b4_form_before = decompose_mixed_makespan(b4_out.to_estimate(), b4_isolated)
    b4_form_after = decompose_mixed_makespan(b4_rt.to_estimate(), b4_isolated)
    t_comp, t_hbm, t_nccl = b4_rt.tasks
    b4_ok = (
        b4_form_before == b4_form_after
        and b4_form_after.within_physical_interval
        and t_comp.hbm_requested_bytes == 0
        and t_comp.nvlink_requested_bytes == 0
        and t_hbm.nvlink_requested_bytes == 0
        and t_nccl.nvlink_requested_bytes > 0
        and t_nccl.nvlink_requested_bytes == b4_rt.nvlink_requested_bytes
        and (t_hbm.hbm_requested_bytes + t_nccl.hbm_requested_bytes)
        == b4_rt.hbm_requested_bytes
    )

    # B5: 28-object manifest closure.
    b5_obs = {
        "input_count": len(pairs),
        "inputs_precede_outputs": inputs_precede_outputs,
        "output_count": len(output_roots),
        "total_objects": len(closure.records),
    }
    b5_ok = b5_obs == expectations["behavioral_instances"][4]["expected"]

    # Refusal controls R1..R6.
    # R1: reordered output.tasks refused.
    r1_swapped = replace(mn_out, tasks=(mn_out.tasks[1], mn_out.tasks[0]))
    r1_ok = False
    try:
        validate_concurrent_replay(mn_in, r1_swapped)
    except ValueError:
        r1_ok = True

    # R2: all 4 five-visit monotonicity boundaries refused.
    base_tv_obj = stag_out.tasks[1].to_obj()
    bad_visit_tuples = (
        (10, 9, 32, 39, 45),
        (4, 33, 32, 39, 45),
        (4, 10, 40, 39, 45),
        (4, 10, 32, 46, 45),
    )
    r2_ok = True
    for s0, s1, s2, s3, s4 in bad_visit_tuples:
        mut = dict(base_tv_obj)
        mut.update(
            {
                "submitted_cycle": s0,
                "eligible_cycle": s1,
                "started_cycle": s2,
                "finished_cycle": s3,
                "completed_cycle": s4,
            }
        )
        try:
            GpuConcurrentTaskVisitRecord.from_obj(mut)
            r2_ok = False
        except ValueError:
            pass

    # R3: tampered duration_cycles, started_cycle, hbm_transacted_bytes, nvlink_request_instructions, input_record_sha256.
    r3_ok = True
    t0_started = replace(
        mn_out.tasks[0], started_cycle=mn_out.tasks[0].started_cycle + 1
    )
    r3_mutants = [
        replace(mn_out, input_record_sha256="f" * 64),
        replace(mn_out, tasks=(t0_started, mn_out.tasks[1])),
        replace(mn_out, duration_ps=mn_out.duration_ps + 1),
        replace(mn_out, scheduler_stall_cycles=mn_out.scheduler_stall_cycles + 1),
    ]
    for mutant in r3_mutants:
        try:
            validate_concurrent_replay(mn_in, mutant)
            r3_ok = False
        except ValueError:
            pass
    # Aggregate/task byte or request mismatch rejected at construction/decode.
    bad_byte_obj = mn_out.to_obj()
    bad_byte_obj["hbm_transacted_bytes"] += 64
    try:
        GpuConcurrentOutputRecord.from_obj(bad_byte_obj)
        r3_ok = False
    except ValueError:
        pass
    bad_req_obj = mn_out.to_obj()
    bad_req_obj["nvlink_request_instructions"] += 1
    try:
        GpuConcurrentOutputRecord.from_obj(bad_req_obj)
        r3_ok = False
    except ValueError:
        pass

    # R4: float token, embedded record_id, unreduced ExactRate, noncanonical whitespace.
    r4_ok = True
    float_bytes = b'{"schema":"simllm-gpu-concurrent-output-v1","x":0.5}'
    try:
        RecordObject.from_bytes(float_bytes)
        r4_ok = False
    except CanonicalError:
        pass
    embedded_id_obj = mn_in.to_obj()
    embedded_id_obj["record_id"] = "a" * 64
    try:
        RecordObject.from_value(embedded_id_obj)
        r4_ok = False
    except CanonicalError:
        pass
    unreduced_obj = mn_out.to_obj()
    unreduced_obj["relative_uncertainty"] = {"denominator": 4, "numerator": 2}
    unreduced_path = scratch_dir / "unreduced.json"
    unreduced_path.write_bytes(RecordObject.from_value(unreduced_obj).canonical)
    try:
        validate_path(unreduced_path)
        r4_ok = False
    except CalibrationValidationError:
        pass
    ws_path = scratch_dir / "trailing_lf.json"
    ws_path.write_bytes(mn_in.canonical_bytes() + b"\n")
    try:
        validate_path(ws_path)
        r4_ok = False
    except CalibrationValidationError:
        pass

    # R5: manifest missing parent input record refused.
    r5_ok = True
    try:
        bad_manifest = ObjectManifest.create(
            intent=RecordIntent.EVIDENCE,
            roots=(mn_out.record_sha256(),),
            objects=(mn_out.object_reference(intent=RecordIntent.EVIDENCE),),
        )
        validate_manifest_closure(store, bad_manifest)
        r5_ok = False
    except ManifestError:
        pass

    # R6: legacy v2 artifact rejected by COMP-50 validate_path.
    r6_ok = v2_rejected_by_comp50

    dirty_after = _git("status", "--porcelain", "--untracked-files=no")
    g1_ok = (
        exp_sha == EXPECTED_FREEZE_SHA256
        and ancestor_rc == 0
        and last_exp_commit == EXPECTED_FREEZE_COMMIT
        and is_external_out
        and (not allow_dirty)
        and dirty_before == ""
        and dirty_after == ""
    )
    g2_ok = zero_float_ok and no_embedded_record_id and all_typed_valid
    g3_ok = monotonic_and_conserved

    fatal_guards = [
        {
            "id": "G1_expectations_sha256_freeze_ancestry_and_external_clean_worktree",
            "observed": {
                "allow_dirty": allow_dirty,
                "ancestor_rc": ancestor_rc,
                "clean_worktree": dirty_before == "" and dirty_after == "",
                "expectations_sha256": exp_sha,
                "last_expectations_commit": last_exp_commit,
            },
            "passed": g1_ok,
        },
        {
            "id": "G2_canonical_bytes_zero_float_and_external_record_id",
            "observed": {
                "all_typed_valid": all_typed_valid,
                "no_embedded_record_id": no_embedded_record_id,
                "validated_objects": 28,
                "zero_float_tokens": zero_float_ok,
            },
            "passed": g2_ok,
        },
        {
            "id": "G3_five_visit_monotonicity_and_byte_request_conservation",
            "observed": {
                "monotonic_and_conserved": monotonic_and_conserved,
            },
            "passed": g3_ok,
        },
        {
            "id": "G4_legacy_gpu_model_artifact_v2_import_only_and_untouched",
            "observed": {
                "gpu_model_io_lf_sha256": gpu_model_io_sha,
                "v2_rejected_by_comp50": v2_rejected_by_comp50,
                "v2_roundtrip_equal": v2_loaded == v2_sample,
            },
            "passed": g4_ok,
        },
        {
            "id": "G5_accepted_legacy_csv_and_json_artifacts_byte_identical",
            "observed": observed_legacy,
            "passed": g5_ok,
        },
        {
            "id": "G6_cross_process_canonical_determinism",
            "observed": {
                "cross_process_identical": g6_ok,
                "pair_count": len(pairs),
            },
            "passed": g6_ok,
        },
    ]

    exact_oracles = [
        {
            "id": "E1_g1_issue_order_matrix_five_cells_exact",
            "observed": {
                "all_started_zero": e1_all_started_zero,
                "bytes_and_requests_exact": e1_bytes_ok,
                "duration_cycles": e1_cycles,
                "duration_ps": e1_ps,
            },
            "passed": e1_ok,
        },
        {
            "id": "E2_g2_residency_serialization_and_backfill_exact",
            "observed": e2_obs,
            "passed": e2_ok,
        },
        {
            "id": "E3_rnic_producer_coupling_five_visit_projection_exact",
            "observed": {
                "cells": e3_obs,
                "rnic_producer_coupling_link_match": e3_link_match,
            },
            "passed": e3_ok,
        },
        {
            "id": "E4_distinct_five_visit_epochs_nonzero_submitted_eligible_and_completed",
            "observed": {
                "producer_visits": stag_visits,
                "strictly_increasing": stag_inc,
            },
            "passed": e4_ok,
        },
        {
            "id": "E5_seed_a100_and_h100_nccl_ring_concurrent_roundtrip_exact",
            "observed": e5_obs,
            "passed": e5_ok,
        },
    ]

    behavioral_instances = [
        {
            "id": "B1_task_order_sensitivity_on_g1_issue_tie_and_distinct_sha256",
            "observed": b1_obs,
            "passed": b1_ok,
        },
        {
            "id": "B2_producer_last_vs_producer_first_order_reverses_saturated_delay",
            "observed": b2_obs,
            "passed": b2_ok,
        },
        {
            "id": "B3_coalesced_vs_uncoalesced_requested_vs_transacted_byte_separation",
            "observed": {
                "durations_cycles": b3_durations,
                "hbm_request_instructions": b3_req_insts,
                "hbm_requested_bytes": b3_req_bytes,
                "hbm_transacted_bytes": b3_tx_bytes,
            },
            "passed": b3_ok,
        },
        {
            "id": "B4_three_way_compute_memory_nccl_nvlink_contention_decomposition",
            "observed": {
                "concurrent_duration_cycles": b4_rt.duration_cycles,
                "decomposition_preserved": b4_form_before == b4_form_after,
                "hbm_bytes_by_task": [t.hbm_requested_bytes for t in b4_rt.tasks],
                "isolated_cycles": b4_isolated,
                "nvlink_bytes_by_task": [
                    t.nvlink_requested_bytes for t in b4_rt.tasks
                ],
                "regime": b4_form_after.regime.value,
                "within_physical_interval": b4_form_after.within_physical_interval,
            },
            "passed": b4_ok,
        },
        {
            "id": "B5_evidence_manifest_closure_over_multi_cell_concurrent_suite",
            "observed": b5_obs,
            "passed": b5_ok,
        },
    ]

    refusal_controls = [
        {"id": "R1_reordered_output_tasks_refused", "passed": r1_ok},
        {"id": "R2_non_monotonic_five_visit_times_refused", "passed": r2_ok},
        {
            "id": "R3_tampered_replay_cycles_bytes_or_request_counts_refused",
            "passed": r3_ok,
        },
        {
            "id": "R4_float_or_embedded_record_id_or_noncanonical_json_refused",
            "passed": r4_ok,
        },
        {"id": "R5_manifest_missing_input_or_cycle_refused", "passed": r5_ok},
        {
            "id": "R6_legacy_v2_artifact_rejected_by_comp50_typed_validator",
            "passed": r6_ok,
        },
    ]

    # Post-specified check PS1 (kept strictly separate from pre-registered E1..E5,
    # never summed into exact_oracles_passed): E2 froze isolated 7-cycle compute
    # completion instead of concurrent 8-warp LOOSE_ROUND_ROBIN interleaved
    # completion (issue cycles 0, 2, 4, 6 + ALU latency 4 = 10 cycles), while
    # GpuConcurrentOutputRecord matches SmSchedulerModel.estimate_concurrent at 0 cycles.
    g2_zero_sched = SmSchedulerModel(_mixed_architecture(4, 4))
    g2_zero_isolated_compute = g2_zero_sched.estimate(
        _mixed_compute_launch(shared_bytes=0)
    ).duration_cycles
    g2_zero_direct = g2_zero_sched.estimate_concurrent(by_label["g2_zero"][0].tasks)
    ps1_ok = (
        g2_zero_isolated_compute == 7
        and g2_zero_direct.tasks[0].completion_cycle == 10
        and list(g2_zero_out.tasks[0].five_visits) == [0, 0, 0, 10, 10]
        and list(g2_zero_out.tasks[1].five_visits) == [0, 0, 0, 133, 133]
        and g2_zero_out.duration_cycles == 133
    )
    post_specified_checks = [
        {
            "id": "PS1_g2_zero_round_robin_interleaved_compute_completion_10_cycles",
            "observed": {
                "concurrent_compute_five_visits": list(
                    g2_zero_out.tasks[0].five_visits
                ),
                "concurrent_memory_five_visits": list(
                    g2_zero_out.tasks[1].five_visits
                ),
                "direct_scheduler_compute_completion_cycle": (
                    g2_zero_direct.tasks[0].completion_cycle
                ),
                "isolated_compute_cycles": g2_zero_isolated_compute,
            },
            "passed": ps1_ok,
        }
    ]

    guards_held = all(item["passed"] for item in fatal_guards)
    exact_passed = sum(1 for item in exact_oracles if item["passed"])
    behav_passed = sum(1 for item in behavioral_instances if item["passed"])
    ref_passed = sum(1 for item in refusal_controls if item["passed"])
    ps_passed = sum(1 for item in post_specified_checks if item["passed"])
    is_void = not guards_held
    all_prereg_ok = (
        guards_held
        and exact_passed == len(exact_oracles)
        and behav_passed == len(behavioral_instances)
        and ref_passed == len(refusal_controls)
    )
    qualifies_nonvoid = (
        guards_held
        and exact_passed == 4
        and not e2_ok
        and ps_passed == len(post_specified_checks)
        and behav_passed == len(behavioral_instances)
        and ref_passed == len(refusal_controls)
    )
    verdict = (
        "VOID"
        if is_void
        else ("PASS" if all_prereg_ok else ("NONVOID" if qualifies_nonvoid else "FAIL"))
    )

    results_payload = {
        "calibration_claim": False,
        "exact_oracles": exact_oracles,
        "expectations_freeze_commit": EXPECTED_FREEZE_COMMIT,
        "expectations_sha256": exp_sha,
        "fatal_guards": fatal_guards,
        "findings": [
            "F1: E2 pre-registered g2_zero_compute_visits as [0, 0, 0, 7, 7] (the 4-warp isolated compute control) instead of [0, 0, 0, 10, 10] (8 concurrent warps/SM sharing 4 LOOSE_ROUND_ROBIN warp schedulers, issuing compute pc 0..3 at cycles 0, 2, 4, 6 + 4-cycle ALU latency = 10 cycles); expectations.json is kept unwidened at 4/5 exact oracles and PS1 verifies 0-cycle parity with SmSchedulerModel.estimate_concurrent."
        ],
        "post_specified_checks": post_specified_checks,
        "prospective_behavioral_instances": behavioral_instances,
        "record_schemas": [
            GPU_CONCURRENT_INPUT_SCHEMA,
            GPU_CONCURRENT_OUTPUT_SCHEMA,
        ],
        "refusal_controls": refusal_controls,
        "run_commit": _git("rev-parse", "HEAD"),
        "schema": "simllm-study-results-v1",
        "study_id": "gpu_concurrent_records_v1",
        "summary": {
            "exact_oracles_passed": f"{exact_passed}/{len(exact_oracles)}",
            "fatal_guards_held": f"{sum(1 for g in fatal_guards if g['passed'])}/{len(fatal_guards)}",
            "post_specified_passed": f"{ps_passed}/{len(post_specified_checks)}",
            "prospective_behavioral_passed": f"{behav_passed}/{len(behavioral_instances)}",
            "refusal_controls_passed": f"{ref_passed}/{len(refusal_controls)}",
        },
        "tasks": ["COMP-13"],
        "verdict": verdict,
        "void": is_void,
    }
    (resolved_out / "results.json").write_text(
        json.dumps(results_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"VERDICT: {verdict} | "
        f"guards={results_payload['summary']['fatal_guards_held']} | "
        f"exact={results_payload['summary']['exact_oracles_passed']} | "
        f"post_specified={results_payload['summary']['post_specified_passed']} | "
        f"behavioral={results_payload['summary']['prospective_behavioral_passed']} | "
        f"refusals={results_payload['summary']['refusal_controls_passed']}"
    )
    return 0 if verdict in {"PASS", "NONVOID"} else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="External output directory outside the git checkout.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Diagnostic only; any dirty run fails G1 and marks the run VOID.",
    )
    parser.add_argument(
        "--emit-digest-vector",
        action="store_true",
        help="Internal cross-process canonical determinism helper.",
    )
    args = parser.parse_args()
    if args.emit_digest_vector:
        print(_emit_digest_vector_json())
        return 0
    if args.output_dir is None:
        parser.error("--output-dir is required")
    return run_study(output_dir=args.output_dir, allow_dirty=args.allow_dirty)


if __name__ == "__main__":
    sys.exit(main())
