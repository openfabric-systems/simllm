"""Unit tests for COMP-13 narrow content-addressed concurrent GPU task records."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from simllm.calibration import (
    GPU_CONCURRENT_INPUT_SCHEMA,
    GPU_CONCURRENT_OUTPUT_SCHEMA,
    CalibrationValidationError,
    GpuConcurrentInputRecord,
    GpuConcurrentOutputRecord,
    GpuConcurrentTaskVisitRecord,
    record_concurrent_replay,
    validate_concurrent_replay,
    validate_path,
)
from simllm.calibration.canonical import CanonicalError
from simllm.calibration.manifests import (
    ManifestError,
    ObjectManifest,
    validate_manifest_closure,
)
from simllm.calibration.record_types import RecordIntent, RecordObject
from simllm.calibration.store import ObjectStore
from simllm.calibration.validation import validate_typed_record
from simllm.compute.gpu_model import (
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
    WarpSchedulerPolicy,
    a100_sxm_80gb_seed_profile,
)
from simllm.compute.nccl import nccl_ring_allreduce_task

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDY_DIR = REPO_ROOT / "examples" / "gpu_concurrent_records_v1"


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _fixture_architecture() -> GpuArchitectureProfile:
    profile_id = "comp13-unit-test-v1"
    return GpuArchitectureProfile(
        profile_id=profile_id,
        gpu_name="comp13-unit-gpu",
        sm_count=2,
        warp_size=32,
        scheduler_count_per_sm=4,
        dispatch_width_per_scheduler=1,
        max_blocks_per_sm=16,
        max_warps_per_sm=64,
        max_threads_per_sm=2048,
        max_threads_per_block=1024,
        registers_per_sm=65_536,
        max_registers_per_thread=255,
        register_allocation_granularity_per_warp=1,
        shared_memory_per_sm=65_536,
        max_static_shared_memory_per_block=65_536,
        max_shared_memory_per_block=65_536,
        shared_memory_allocation_granularity=1,
        calibration=GpuCalibrationProfile(
            calibration_id=f"{profile_id}-cal",
            target_architecture_profile_id=profile_id,
            provenance=GpuModelProvenance(
                source="unit test fixture",
                version="1",
                gpu="comp13-unit-gpu",
                created="2026-12-30",
            ),
            core_clock_hz=1_000_000_000,
            target_memory_clock_hz=None,
            pipelines=(
                PipelineProfile(
                    kind=PipelineKind.ALU,
                    opcodes=("ALU",),
                    latency_cycles=4,
                    issue_width_per_sm=4,
                ),
                PipelineProfile(
                    kind=PipelineKind.LOAD_STORE,
                    opcodes=("LDG", "STG"),
                    latency_cycles=1,
                    issue_width_per_sm=4,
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
            relative_uncertainty=0.125,
        ),
    )


def _mem_task(
    task_id: str = "memory",
    *,
    space: MemorySpace = MemorySpace.HBM,
    opcode: str = "LDG",
    kind: GpuTaskKind = GpuTaskKind.MEMORY,
    submitted_cycle: int = 0,
    eligible_cycle: int = 0,
) -> GpuTask:
    launch = KernelLaunch(
        implementation_id=f"{task_id}-impl",
        trace_id=f"{task_id}-trace",
        grid_blocks=8,
        threads_per_block=32,
        registers_per_thread=0,
        static_shared_memory_bytes=0,
        dynamic_shared_memory_bytes=0,
        cta_traces=(
            CtaTrace(
                trace_class_id=f"{task_id}-cta",
                block_ids=tuple(range(8)),
                warp_traces=(
                    SassWarpTrace(
                        warp_id=0,
                        instructions=tuple(
                            SassInstruction(
                                opcode=opcode,
                                pipeline=PipelineKind.LOAD_STORE,
                                memory_space=space,
                                requested_bytes=32,
                                transacted_bytes=64,
                            )
                            for _ in range(4)
                        ),
                    ),
                ),
            ),
        ),
    )
    return GpuTask(
        task_id=task_id,
        kind=kind,
        launch=launch,
        submitted_cycle=submitted_cycle,
        eligible_cycle=eligible_cycle,
    )


def test_comp13_expectations_freeze_sha256_and_gpu_model_io_lock() -> None:
    exp_path = STUDY_DIR / "expectations.json"
    assert (
        _lf_sha256(exp_path)
        == "4e4cd5bc6b79afdfe185e46acd5376126f20edd68979425813bb3d10fc64f706"
    )
    assert (
        _lf_sha256(REPO_ROOT / "simllm" / "compute" / "gpu_model_io.py")
        == "0d6f00a766240cab4944e87c1f636e297349f2fa21ed1b4eea796b7f69cb4a8b"
    )


def test_concurrent_records_preserve_task_order_and_five_visits(
    tmp_path: Path,
) -> None:
    arch = _fixture_architecture()
    mem = _mem_task("memory", space=MemorySpace.HBM, opcode="LDG", kind=GpuTaskKind.MEMORY)
    net = _mem_task(
        "network", space=MemorySpace.NVLINK, opcode="STG", kind=GpuTaskKind.NETWORK
    )

    mn_in, mn_out = record_concurrent_replay(arch, (mem, net))
    nm_in, nm_out = record_concurrent_replay(arch, (net, mem))

    assert mn_in.schema == GPU_CONCURRENT_INPUT_SCHEMA
    assert mn_out.schema == GPU_CONCURRENT_OUTPUT_SCHEMA
    assert mn_in.record_sha256() != nm_in.record_sha256()
    assert mn_out.record_sha256() != nm_out.record_sha256()
    assert mn_out.duration_cycles == 329
    assert nm_out.duration_cycles == 328
    assert mn_out.hbm_requested_bytes == 1024
    assert mn_out.hbm_transacted_bytes == 2048
    assert mn_out.hbm_request_instructions == 32
    assert mn_out.nvlink_requested_bytes == 1024
    assert mn_out.nvlink_transacted_bytes == 2048
    assert mn_out.nvlink_request_instructions == 32

    store = ObjectStore(tmp_path / "store")
    in_obj = store.write(mn_in.to_record_object())
    out_obj = store.write(mn_out.to_record_object())
    assert validate_path(store.path_for(in_obj.record_id)).record_sha256 == mn_in.record_sha256()
    assert validate_path(store.path_for(out_obj.record_id)).record_sha256 == mn_out.record_sha256()

    manifest = ObjectManifest.create(
        intent=RecordIntent.EVIDENCE,
        roots=(mn_out.record_sha256(),),
        objects=(mn_in.object_reference(), mn_out.object_reference()),
    )
    closure = validate_manifest_closure(store, manifest)
    assert closure.dependency_order == (mn_in.record_sha256(), mn_out.record_sha256())


def test_staggered_five_visits_and_monotonicity_refusals() -> None:
    arch = _fixture_architecture()
    mem = _mem_task("memory", submitted_cycle=3, eligible_cycle=9)
    inp, out = record_concurrent_replay(
        arch, (mem,), completed_cycles={"memory": 200}
    )
    assert out.tasks[0].five_visits == (3, 9, 9, 141, 200)
    validate_concurrent_replay(inp, out)
    with pytest.raises(ValueError, match="completed_cycle"):
        validate_concurrent_replay(inp, out, allow_post_finish_completion=False)

    base = out.tasks[0].to_obj()
    for bad in (
        {"submitted_cycle": 10, "eligible_cycle": 9},
        {"eligible_cycle": 10, "started_cycle": 9},
        {"started_cycle": 142, "finished_cycle": 141},
        {"finished_cycle": 141, "completed_cycle": 140},
    ):
        payload = dict(base)
        payload.update(bad)
        with pytest.raises(ValueError, match="five queue-visit cycles"):
            GpuConcurrentTaskVisitRecord.from_obj(payload)


def test_seed_a100_non_integer_rate_lossless_roundtrip_and_refusals(
    tmp_path: Path,
) -> None:
    a100 = replace(
        a100_sxm_80gb_seed_profile(),
        calibration=replace(
            a100_sxm_80gb_seed_profile().calibration,
            nvlink=NvlinkProfile(latency_cycles=200, bandwidth_bytes_per_cycle=64.0),
        ),
    )
    task = nccl_ring_allreduce_task(
        task_id="ring",
        payload_bytes=2048,
        world_size=4,
        channels=2,
        chunk_bytes=128,
        warps_per_channel=2,
    )
    inp, out = record_concurrent_replay(a100, (task,))
    decoded_in = validate_typed_record(RecordObject.from_bytes(inp.canonical_bytes()).value)
    decoded_out = validate_typed_record(RecordObject.from_bytes(out.canonical_bytes()).value)
    assert isinstance(decoded_in, GpuConcurrentInputRecord)
    assert isinstance(decoded_out, GpuConcurrentOutputRecord)
    assert decoded_in.architecture == a100
    assert validate_concurrent_replay(decoded_in, decoded_out) == out.to_estimate()

    # Non-canonical float rejected.
    with pytest.raises(CanonicalError):
        RecordObject.from_bytes(b'{"schema":"simllm-gpu-concurrent-input-v1","v":1.25}')

    # Reordered tasks rejected.
    arch2 = _fixture_architecture()
    m1 = _mem_task("t0")
    m2 = _mem_task("t1")
    in2, out2 = record_concurrent_replay(arch2, (m1, m2))
    swapped = replace(out2, tasks=(out2.tasks[1], out2.tasks[0]))
    with pytest.raises(ValueError, match="task order mismatch"):
        validate_concurrent_replay(in2, swapped)

    # Missing parent input in manifest rejected.
    store = ObjectStore(tmp_path / "store2")
    store.write(out2.to_record_object())
    bad_manifest = ObjectManifest.create(
        intent=RecordIntent.EVIDENCE,
        roots=(out2.record_sha256(),),
        objects=(out2.object_reference(),),
    )
    with pytest.raises(ManifestError):
        validate_manifest_closure(store, bad_manifest)

    # Non-canonical JSON file rejected by validate_path.
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(json.dumps(in2.to_obj(), indent=2), encoding="utf-8")
    with pytest.raises(CalibrationValidationError):
        validate_path(bad_file)
