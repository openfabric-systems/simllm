"""Narrow content-addressed COMP-50 input and output records for concurrent GPU tasks.

``simllm-gpu-concurrent-input-v1`` and ``simllm-gpu-concurrent-output-v1`` encode
exact ordered :class:`~simllm.compute.gpu_model.GpuTask` inputs and
:class:`~simllm.compute.gpu_model.GpuConcurrentEstimate` replay outputs as
floating-point-free canonical calibration JSON objects whose content identity is
their external SHA-256 digest.

``simllm-gpu-model-artifact-v2`` remains import-only and untouched.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from simllm.calibration.canonical import canonical_bytes as _encode_canonical_bytes
from simllm.calibration.canonical import canonical_sha256 as _encode_canonical_sha256
from simllm.calibration.manifests import ObjectReference
from simllm.calibration.record_types import RecordIntent, RecordObject
from simllm.compute.device_model import (
    ExactRate,
    _array,
    _bounded_integer,
    _fail,
    _fields,
    _object,
    _optional_string,
    _require_schema,
    _sha256,
    _string,
)
from simllm.compute.device_model_io import exact_rate_from_obj
from simllm.compute.gpu_model import (
    GPU_MODEL_IMPLEMENTATION,
    CopyDirection,
    CopyDirectionProfile,
    CopyEngineProfile,
    CtaTrace,
    GpuArchitectureProfile,
    GpuCalibrationProfile,
    GpuConcurrentEstimate,
    GpuModelProvenance,
    GpuTask,
    GpuTaskEstimate,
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
)
from simllm.compute.provider import PS_PER_SECOND

GPU_CONCURRENT_INPUT_SCHEMA = "simllm-gpu-concurrent-input-v1"
GPU_CONCURRENT_OUTPUT_SCHEMA = "simllm-gpu-concurrent-output-v1"


def _boolean(value: object, path: str) -> bool:
    if type(value) is not bool:
        _fail(path, "expected a boolean")
    return value


def _enum_member(enum_type: type[Any], value: object, path: str) -> Any:
    raw = _string(value, path)
    try:
        return enum_type(raw)
    except ValueError as exc:
        choices = ", ".join(repr(member.value) for member in enum_type)
        _fail(path, f"expected one of {choices}")
        raise AssertionError from exc


def _rate_from_number(
    value: float,
    path: str,
    *,
    positive: bool = False,
) -> ExactRate:
    if type(value) is bool or not isinstance(value, (int, float)):
        _fail(path, "expected a finite number")
    if not math.isfinite(value):
        _fail(path, "must be finite")
    if positive and value <= 0:
        _fail(path, "must be positive")
    if not positive and value < 0:
        _fail(path, "must be nonnegative")
    if type(value) is int:
        return ExactRate(numerator=value, denominator=1)
    numerator, denominator = value.as_integer_ratio()
    return ExactRate(numerator=numerator, denominator=denominator)


def _number_from_rate_obj(
    value: object,
    path: str,
    *,
    positive: bool = False,
) -> int | float:
    rate = exact_rate_from_obj(value, path)
    if positive and rate.numerator <= 0:
        _fail(path, "must be positive")
    number: int | float = (
        rate.numerator
        if rate.denominator == 1
        else rate.numerator / rate.denominator
    )
    roundtripped = _rate_from_number(number, path, positive=positive)
    if roundtripped != rate:
        _fail(
            path,
            "rational is not losslessly representable in IEEE-754 service arithmetic",
        )
    return number


def _cycles_to_ps(cycles: int, clock_hz: int) -> int:
    return (cycles * PS_PER_SECOND + clock_hz - 1) // clock_hz


def _pipeline_to_obj(profile: PipelineProfile) -> dict[str, Any]:
    return {
        "initiation_interval_cycles": profile.initiation_interval_cycles,
        "issue_width_per_sm": profile.issue_width_per_sm,
        "kind": profile.kind.value,
        "latency_cycles": profile.latency_cycles,
        "opcode_latencies": [
            {"latency_cycles": latency, "opcode": opcode}
            for opcode, latency in profile.opcode_latencies
        ],
        "opcodes": list(profile.opcodes),
    }


def _pipeline_from_obj(value: object, path: str) -> PipelineProfile:
    payload = _object(value, path)
    _fields(
        payload,
        path,
        {
            "initiation_interval_cycles",
            "issue_width_per_sm",
            "kind",
            "latency_cycles",
            "opcode_latencies",
            "opcodes",
        },
    )
    opcode_latencies: list[tuple[str, int]] = []
    for index, entry in enumerate(_array(payload["opcode_latencies"], f"{path}.opcode_latencies")):
        epath = f"{path}.opcode_latencies[{index}]"
        eobj = _object(entry, epath)
        _fields(eobj, epath, {"opcode", "latency_cycles"})
        opcode_latencies.append(
            (
                _string(eobj["opcode"], f"{epath}.opcode"),
                _bounded_integer(
                    eobj["latency_cycles"], f"{epath}.latency_cycles", positive=True
                ),
            )
        )
    opcodes = tuple(
        _string(item, f"{path}.opcodes[{idx}]")
        for idx, item in enumerate(_array(payload["opcodes"], f"{path}.opcodes"))
    )
    return PipelineProfile(
        kind=_enum_member(PipelineKind, payload["kind"], f"{path}.kind"),
        opcodes=opcodes,
        latency_cycles=_bounded_integer(
            payload["latency_cycles"], f"{path}.latency_cycles", positive=True
        ),
        issue_width_per_sm=_bounded_integer(
            payload["issue_width_per_sm"], f"{path}.issue_width_per_sm", positive=True
        ),
        initiation_interval_cycles=_bounded_integer(
            payload["initiation_interval_cycles"],
            f"{path}.initiation_interval_cycles",
            positive=True,
        ),
        opcode_latencies=tuple(opcode_latencies),
    )


def _memory_to_obj(memory: MemoryHierarchyProfile) -> dict[str, Any]:
    return {
        "hbm_bandwidth_bytes_per_cycle": _rate_from_number(
            memory.hbm_bandwidth_bytes_per_cycle,
            "memory.hbm_bandwidth_bytes_per_cycle",
            positive=True,
        ).to_obj(),
        "hbm_latency_cycles": memory.hbm_latency_cycles,
        "l1_latency_cycles": memory.l1_latency_cycles,
        "l2_latency_cycles": memory.l2_latency_cycles,
        "shared_latency_cycles": memory.shared_latency_cycles,
    }


def _memory_from_obj(value: object, path: str) -> MemoryHierarchyProfile:
    payload = _object(value, path)
    _fields(
        payload,
        path,
        {
            "hbm_bandwidth_bytes_per_cycle",
            "hbm_latency_cycles",
            "l1_latency_cycles",
            "l2_latency_cycles",
            "shared_latency_cycles",
        },
    )
    return MemoryHierarchyProfile(
        hbm_latency_cycles=_bounded_integer(
            payload["hbm_latency_cycles"],
            f"{path}.hbm_latency_cycles",
            nonnegative=True,
        ),
        hbm_bandwidth_bytes_per_cycle=_number_from_rate_obj(
            payload["hbm_bandwidth_bytes_per_cycle"],
            f"{path}.hbm_bandwidth_bytes_per_cycle",
            positive=True,
        ),
        l2_latency_cycles=_bounded_integer(
            payload["l2_latency_cycles"],
            f"{path}.l2_latency_cycles",
            nonnegative=True,
        ),
        l1_latency_cycles=_bounded_integer(
            payload["l1_latency_cycles"],
            f"{path}.l1_latency_cycles",
            nonnegative=True,
        ),
        shared_latency_cycles=_bounded_integer(
            payload["shared_latency_cycles"],
            f"{path}.shared_latency_cycles",
            nonnegative=True,
        ),
    )


def _nvlink_to_obj(nvlink: NvlinkProfile | None) -> dict[str, Any] | None:
    if nvlink is None:
        return None
    return {
        "bandwidth_bytes_per_cycle": _rate_from_number(
            nvlink.bandwidth_bytes_per_cycle,
            "nvlink.bandwidth_bytes_per_cycle",
            positive=True,
        ).to_obj(),
        "latency_cycles": nvlink.latency_cycles,
    }


def _nvlink_from_obj(value: object, path: str) -> NvlinkProfile | None:
    if value is None:
        return None
    payload = _object(value, path)
    _fields(payload, path, {"bandwidth_bytes_per_cycle", "latency_cycles"})
    return NvlinkProfile(
        latency_cycles=_bounded_integer(
            payload["latency_cycles"], f"{path}.latency_cycles", nonnegative=True
        ),
        bandwidth_bytes_per_cycle=_number_from_rate_obj(
            payload["bandwidth_bytes_per_cycle"],
            f"{path}.bandwidth_bytes_per_cycle",
            positive=True,
        ),
    )


def _copy_engine_to_obj(engine: CopyEngineProfile) -> dict[str, Any]:
    return {
        "clock_hz": engine.clock_hz,
        "direction_profiles": [
            {
                "bandwidth_bytes_per_cycle": _rate_from_number(
                    dp.bandwidth_bytes_per_cycle,
                    "direction_profile.bandwidth_bytes_per_cycle",
                    positive=True,
                ).to_obj(),
                "direction": dp.direction.value,
                "setup_cycles": dp.setup_cycles,
            }
            for dp in engine.direction_profiles
        ],
        "engine_id": engine.engine_id,
    }


def _copy_engine_from_obj(value: object, path: str) -> CopyEngineProfile:
    payload = _object(value, path)
    _fields(payload, path, {"clock_hz", "direction_profiles", "engine_id"})
    directions: list[CopyDirectionProfile] = []
    for index, raw_dp in enumerate(
        _array(payload["direction_profiles"], f"{path}.direction_profiles")
    ):
        dpath = f"{path}.direction_profiles[{index}]"
        dobj = _object(raw_dp, dpath)
        _fields(dobj, dpath, {"bandwidth_bytes_per_cycle", "direction", "setup_cycles"})
        directions.append(
            CopyDirectionProfile(
                direction=_enum_member(
                    CopyDirection, dobj["direction"], f"{dpath}.direction"
                ),
                setup_cycles=_bounded_integer(
                    dobj["setup_cycles"], f"{dpath}.setup_cycles", nonnegative=True
                ),
                bandwidth_bytes_per_cycle=_number_from_rate_obj(
                    dobj["bandwidth_bytes_per_cycle"],
                    f"{dpath}.bandwidth_bytes_per_cycle",
                    positive=True,
                ),
            )
        )
    return CopyEngineProfile(
        engine_id=_string(payload["engine_id"], f"{path}.engine_id"),
        clock_hz=_bounded_integer(
            payload["clock_hz"], f"{path}.clock_hz", positive=True
        ),
        direction_profiles=tuple(directions),
    )


def _architecture_to_obj(arch: GpuArchitectureProfile) -> dict[str, Any]:
    cal = arch.calibration
    prov = cal.provenance
    return {
        "aliases": list(arch.aliases),
        "calibration": {
            "calibration_id": cal.calibration_id,
            "copy_engines": [_copy_engine_to_obj(ce) for ce in cal.copy_engines],
            "core_clock_hz": cal.core_clock_hz,
            "memory": _memory_to_obj(cal.memory),
            "nvlink": _nvlink_to_obj(cal.nvlink),
            "pipelines": [_pipeline_to_obj(p) for p in cal.pipelines],
            "provenance": {
                "created": prov.created,
                "gpu": prov.gpu,
                "references": list(prov.references),
                "source": prov.source,
                "version": prov.version,
            },
            "relative_uncertainty": _rate_from_number(
                cal.relative_uncertainty,
                "calibration.relative_uncertainty",
                positive=False,
            ).to_obj(),
            "target_architecture_profile_id": cal.target_architecture_profile_id,
            "target_memory_clock_hz": cal.target_memory_clock_hz,
            "warp_scheduler_policy": cal.warp_scheduler_policy.value,
        },
        "dispatch_width_per_scheduler": arch.dispatch_width_per_scheduler,
        "gpu_name": arch.gpu_name,
        "max_blocks_per_sm": arch.max_blocks_per_sm,
        "max_registers_per_thread": arch.max_registers_per_thread,
        "max_shared_memory_per_block": arch.max_shared_memory_per_block,
        "max_static_shared_memory_per_block": arch.max_static_shared_memory_per_block,
        "max_threads_per_block": arch.max_threads_per_block,
        "max_threads_per_sm": arch.max_threads_per_sm,
        "max_warps_per_sm": arch.max_warps_per_sm,
        "profile_id": arch.profile_id,
        "register_allocation_granularity_per_warp": (
            arch.register_allocation_granularity_per_warp
        ),
        "registers_per_sm": arch.registers_per_sm,
        "scheduler_count_per_sm": arch.scheduler_count_per_sm,
        "shared_memory_allocation_granularity": (
            arch.shared_memory_allocation_granularity
        ),
        "shared_memory_per_sm": arch.shared_memory_per_sm,
        "sm_count": arch.sm_count,
        "warp_size": arch.warp_size,
    }


def _architecture_from_obj(value: object, path: str) -> GpuArchitectureProfile:
    payload = _object(value, path)
    _fields(
        payload,
        path,
        {
            "aliases",
            "calibration",
            "dispatch_width_per_scheduler",
            "gpu_name",
            "max_blocks_per_sm",
            "max_registers_per_thread",
            "max_shared_memory_per_block",
            "max_static_shared_memory_per_block",
            "max_threads_per_block",
            "max_threads_per_sm",
            "max_warps_per_sm",
            "profile_id",
            "register_allocation_granularity_per_warp",
            "registers_per_sm",
            "scheduler_count_per_sm",
            "shared_memory_allocation_granularity",
            "shared_memory_per_sm",
            "sm_count",
            "warp_size",
        },
    )
    cpath = f"{path}.calibration"
    cal_obj = _object(payload["calibration"], cpath)
    _fields(
        cal_obj,
        cpath,
        {
            "calibration_id",
            "copy_engines",
            "core_clock_hz",
            "memory",
            "nvlink",
            "pipelines",
            "provenance",
            "relative_uncertainty",
            "target_architecture_profile_id",
            "target_memory_clock_hz",
            "warp_scheduler_policy",
        },
    )
    ppath = f"{cpath}.provenance"
    prov_obj = _object(cal_obj["provenance"], ppath)
    _fields(prov_obj, ppath, {"created", "gpu", "references", "source", "version"})
    provenance = GpuModelProvenance(
        source=_string(prov_obj["source"], f"{ppath}.source"),
        version=_string(prov_obj["version"], f"{ppath}.version"),
        gpu=_string(prov_obj["gpu"], f"{ppath}.gpu"),
        created=_string(prov_obj["created"], f"{ppath}.created"),
        references=tuple(
            _string(item, f"{ppath}.references[{idx}]")
            for idx, item in enumerate(
                _array(prov_obj["references"], f"{ppath}.references")
            )
        ),
    )
    raw_target_mem = cal_obj["target_memory_clock_hz"]
    target_mem_hz = (
        None
        if raw_target_mem is None
        else _bounded_integer(
            raw_target_mem, f"{cpath}.target_memory_clock_hz", positive=True
        )
    )
    calibration = GpuCalibrationProfile(
        calibration_id=_string(cal_obj["calibration_id"], f"{cpath}.calibration_id"),
        target_architecture_profile_id=_string(
            cal_obj["target_architecture_profile_id"],
            f"{cpath}.target_architecture_profile_id",
        ),
        provenance=provenance,
        core_clock_hz=_bounded_integer(
            cal_obj["core_clock_hz"], f"{cpath}.core_clock_hz", positive=True
        ),
        target_memory_clock_hz=target_mem_hz,
        pipelines=tuple(
            _pipeline_from_obj(item, f"{cpath}.pipelines[{idx}]")
            for idx, item in enumerate(_array(cal_obj["pipelines"], f"{cpath}.pipelines"))
        ),
        memory=_memory_from_obj(cal_obj["memory"], f"{cpath}.memory"),
        copy_engines=tuple(
            _copy_engine_from_obj(item, f"{cpath}.copy_engines[{idx}]")
            for idx, item in enumerate(
                _array(cal_obj["copy_engines"], f"{cpath}.copy_engines")
            )
        ),
        warp_scheduler_policy=_enum_member(
            WarpSchedulerPolicy,
            cal_obj["warp_scheduler_policy"],
            f"{cpath}.warp_scheduler_policy",
        ),
        relative_uncertainty=float(
            _number_from_rate_obj(
                cal_obj["relative_uncertainty"],
                f"{cpath}.relative_uncertainty",
                positive=False,
            )
        ),
        nvlink=_nvlink_from_obj(cal_obj["nvlink"], f"{cpath}.nvlink"),
    )
    return GpuArchitectureProfile(
        profile_id=_string(payload["profile_id"], f"{path}.profile_id"),
        gpu_name=_string(payload["gpu_name"], f"{path}.gpu_name"),
        aliases=tuple(
            _string(item, f"{path}.aliases[{idx}]")
            for idx, item in enumerate(_array(payload["aliases"], f"{path}.aliases"))
        ),
        sm_count=_bounded_integer(payload["sm_count"], f"{path}.sm_count", positive=True),
        warp_size=_bounded_integer(
            payload["warp_size"], f"{path}.warp_size", positive=True
        ),
        scheduler_count_per_sm=_bounded_integer(
            payload["scheduler_count_per_sm"],
            f"{path}.scheduler_count_per_sm",
            positive=True,
        ),
        dispatch_width_per_scheduler=_bounded_integer(
            payload["dispatch_width_per_scheduler"],
            f"{path}.dispatch_width_per_scheduler",
            positive=True,
        ),
        max_blocks_per_sm=_bounded_integer(
            payload["max_blocks_per_sm"], f"{path}.max_blocks_per_sm", positive=True
        ),
        max_warps_per_sm=_bounded_integer(
            payload["max_warps_per_sm"], f"{path}.max_warps_per_sm", positive=True
        ),
        max_threads_per_sm=_bounded_integer(
            payload["max_threads_per_sm"], f"{path}.max_threads_per_sm", positive=True
        ),
        max_threads_per_block=_bounded_integer(
            payload["max_threads_per_block"],
            f"{path}.max_threads_per_block",
            positive=True,
        ),
        registers_per_sm=_bounded_integer(
            payload["registers_per_sm"], f"{path}.registers_per_sm", positive=True
        ),
        max_registers_per_thread=_bounded_integer(
            payload["max_registers_per_thread"],
            f"{path}.max_registers_per_thread",
            positive=True,
        ),
        register_allocation_granularity_per_warp=_bounded_integer(
            payload["register_allocation_granularity_per_warp"],
            f"{path}.register_allocation_granularity_per_warp",
            positive=True,
        ),
        shared_memory_per_sm=_bounded_integer(
            payload["shared_memory_per_sm"],
            f"{path}.shared_memory_per_sm",
            positive=True,
        ),
        max_static_shared_memory_per_block=_bounded_integer(
            payload["max_static_shared_memory_per_block"],
            f"{path}.max_static_shared_memory_per_block",
            positive=True,
        ),
        max_shared_memory_per_block=_bounded_integer(
            payload["max_shared_memory_per_block"],
            f"{path}.max_shared_memory_per_block",
            positive=True,
        ),
        shared_memory_allocation_granularity=_bounded_integer(
            payload["shared_memory_allocation_granularity"],
            f"{path}.shared_memory_allocation_granularity",
            positive=True,
        ),
        calibration=calibration,
    )


def _instruction_to_obj(inst: SassInstruction) -> dict[str, Any]:
    return {
        "barrier": inst.barrier,
        "dependency_indices": list(inst.dependency_indices),
        "dependent": inst.dependent,
        "destination_registers": list(inst.destination_registers),
        "memory_space": None if inst.memory_space is None else inst.memory_space.value,
        "opcode": inst.opcode,
        "pipeline": inst.pipeline.value,
        "repeat": inst.repeat,
        "requested_bytes": inst.requested_bytes,
        "source_registers": list(inst.source_registers),
        "transacted_bytes": inst.transacted_bytes,
    }


def _instruction_from_obj(value: object, path: str) -> SassInstruction:
    payload = _object(value, path)
    _fields(
        payload,
        path,
        {
            "barrier",
            "dependency_indices",
            "dependent",
            "destination_registers",
            "memory_space",
            "opcode",
            "pipeline",
            "repeat",
            "requested_bytes",
            "source_registers",
            "transacted_bytes",
        },
    )
    raw_ms = _optional_string(payload["memory_space"], f"{path}.memory_space")
    return SassInstruction(
        opcode=_string(payload["opcode"], f"{path}.opcode"),
        pipeline=_enum_member(PipelineKind, payload["pipeline"], f"{path}.pipeline"),
        repeat=_bounded_integer(payload["repeat"], f"{path}.repeat", positive=True),
        dependent=_boolean(payload["dependent"], f"{path}.dependent"),
        dependency_indices=tuple(
            _bounded_integer(
                item, f"{path}.dependency_indices[{idx}]", nonnegative=True
            )
            for idx, item in enumerate(
                _array(payload["dependency_indices"], f"{path}.dependency_indices")
            )
        ),
        source_registers=tuple(
            _string(item, f"{path}.source_registers[{idx}]")
            for idx, item in enumerate(
                _array(payload["source_registers"], f"{path}.source_registers")
            )
        ),
        destination_registers=tuple(
            _string(item, f"{path}.destination_registers[{idx}]")
            for idx, item in enumerate(
                _array(
                    payload["destination_registers"],
                    f"{path}.destination_registers",
                )
            )
        ),
        memory_space=(
            None
            if raw_ms is None
            else _enum_member(MemorySpace, raw_ms, f"{path}.memory_space")
        ),
        requested_bytes=_bounded_integer(
            payload["requested_bytes"], f"{path}.requested_bytes", nonnegative=True
        ),
        transacted_bytes=_bounded_integer(
            payload["transacted_bytes"], f"{path}.transacted_bytes", nonnegative=True
        ),
        barrier=_boolean(payload["barrier"], f"{path}.barrier"),
    )


def _launch_to_obj(launch: KernelLaunch) -> dict[str, Any]:
    return {
        "cluster_blocks": launch.cluster_blocks,
        "cooperative": launch.cooperative,
        "cta_traces": [
            {
                "block_ids": list(cta.block_ids),
                "trace_class_id": cta.trace_class_id,
                "warp_traces": [
                    {
                        "instructions": [
                            _instruction_to_obj(inst) for inst in warp.instructions
                        ],
                        "warp_id": warp.warp_id,
                    }
                    for warp in cta.warp_traces
                ],
            }
            for cta in launch.cta_traces
        ],
        "dynamic_shared_memory_bytes": launch.dynamic_shared_memory_bytes,
        "grid_blocks": launch.grid_blocks,
        "implementation_id": launch.implementation_id,
        "registers_per_thread": launch.registers_per_thread,
        "static_shared_memory_bytes": launch.static_shared_memory_bytes,
        "threads_per_block": launch.threads_per_block,
        "trace_id": launch.trace_id,
    }


def _launch_from_obj(value: object, path: str) -> KernelLaunch:
    payload = _object(value, path)
    _fields(
        payload,
        path,
        {
            "cluster_blocks",
            "cooperative",
            "cta_traces",
            "dynamic_shared_memory_bytes",
            "grid_blocks",
            "implementation_id",
            "registers_per_thread",
            "static_shared_memory_bytes",
            "threads_per_block",
            "trace_id",
        },
    )
    cta_traces: list[CtaTrace] = []
    for cidx, raw_cta in enumerate(_array(payload["cta_traces"], f"{path}.cta_traces")):
        cpath = f"{path}.cta_traces[{cidx}]"
        cobj = _object(raw_cta, cpath)
        _fields(cobj, cpath, {"block_ids", "trace_class_id", "warp_traces"})
        warps: list[SassWarpTrace] = []
        for widx, raw_warp in enumerate(
            _array(cobj["warp_traces"], f"{cpath}.warp_traces")
        ):
            wpath = f"{cpath}.warp_traces[{widx}]"
            wobj = _object(raw_warp, wpath)
            _fields(wobj, wpath, {"instructions", "warp_id"})
            warps.append(
                SassWarpTrace(
                    warp_id=_bounded_integer(
                        wobj["warp_id"], f"{wpath}.warp_id", nonnegative=True
                    ),
                    instructions=tuple(
                        _instruction_from_obj(
                            inst, f"{wpath}.instructions[{iidx}]"
                        )
                        for iidx, inst in enumerate(
                            _array(wobj["instructions"], f"{wpath}.instructions")
                        )
                    ),
                )
            )
        cta_traces.append(
            CtaTrace(
                trace_class_id=_string(
                    cobj["trace_class_id"], f"{cpath}.trace_class_id"
                ),
                block_ids=tuple(
                    _bounded_integer(
                        bid, f"{cpath}.block_ids[{bidx}]", nonnegative=True
                    )
                    for bidx, bid in enumerate(
                        _array(cobj["block_ids"], f"{cpath}.block_ids")
                    )
                ),
                warp_traces=tuple(warps),
            )
        )
    return KernelLaunch(
        implementation_id=_string(
            payload["implementation_id"], f"{path}.implementation_id"
        ),
        trace_id=_string(payload["trace_id"], f"{path}.trace_id"),
        grid_blocks=_bounded_integer(
            payload["grid_blocks"], f"{path}.grid_blocks", positive=True
        ),
        threads_per_block=_bounded_integer(
            payload["threads_per_block"], f"{path}.threads_per_block", positive=True
        ),
        registers_per_thread=_bounded_integer(
            payload["registers_per_thread"],
            f"{path}.registers_per_thread",
            nonnegative=True,
        ),
        static_shared_memory_bytes=_bounded_integer(
            payload["static_shared_memory_bytes"],
            f"{path}.static_shared_memory_bytes",
            nonnegative=True,
        ),
        dynamic_shared_memory_bytes=_bounded_integer(
            payload["dynamic_shared_memory_bytes"],
            f"{path}.dynamic_shared_memory_bytes",
            nonnegative=True,
        ),
        cta_traces=tuple(cta_traces),
        cooperative=_boolean(payload["cooperative"], f"{path}.cooperative"),
        cluster_blocks=_bounded_integer(
            payload["cluster_blocks"], f"{path}.cluster_blocks", positive=True
        ),
    )


def _gpu_task_to_obj(task: GpuTask) -> dict[str, Any]:
    return {
        "eligible_cycle": task.eligible_cycle,
        "kind": task.kind.value,
        "launch": _launch_to_obj(task.launch),
        "submitted_cycle": task.submitted_cycle,
        "task_id": task.task_id,
    }


def _gpu_task_from_obj(value: object, path: str) -> GpuTask:
    payload = _object(value, path)
    _fields(
        payload,
        path,
        {"eligible_cycle", "kind", "launch", "submitted_cycle", "task_id"},
    )
    return GpuTask(
        task_id=_string(payload["task_id"], f"{path}.task_id"),
        kind=_enum_member(GpuTaskKind, payload["kind"], f"{path}.kind"),
        launch=_launch_from_obj(payload["launch"], f"{path}.launch"),
        submitted_cycle=_bounded_integer(
            payload["submitted_cycle"], f"{path}.submitted_cycle", nonnegative=True
        ),
        eligible_cycle=_bounded_integer(
            payload["eligible_cycle"], f"{path}.eligible_cycle", nonnegative=True
        ),
    )


@dataclass(frozen=True, kw_only=True)
class GpuConcurrentInputRecord:
    """Content-addressed COMP-50 input record for an ordered GpuTask tuple.

    ``tasks`` is serialized as an ordered JSON array in exact caller sequence.
    It is never sorted by ``task_id`` or ``kind``, because SM admission and
    warp-scheduler tie-breaking depend on caller submission order.
    """

    architecture: GpuArchitectureProfile
    tasks: tuple[GpuTask, ...]
    schema: str = GPU_CONCURRENT_INPUT_SCHEMA

    def __post_init__(self) -> None:
        _require_schema(
            self.schema, GPU_CONCURRENT_INPUT_SCHEMA, "GpuConcurrentInputRecord.schema"
        )
        if not isinstance(self.architecture, GpuArchitectureProfile):
            _fail(
                "GpuConcurrentInputRecord.architecture",
                "expected a GpuArchitectureProfile",
            )
        if not isinstance(self.tasks, tuple) or not self.tasks:
            _fail("GpuConcurrentInputRecord.tasks", "expected a nonempty tuple")
        seen_ids: set[str] = set()
        scheduler = SmSchedulerModel(self.architecture)
        for index, task in enumerate(self.tasks):
            if not isinstance(task, GpuTask):
                _fail(f"GpuConcurrentInputRecord.tasks[{index}]", "expected a GpuTask")
            if task.task_id in seen_ids:
                _fail(
                    f"GpuConcurrentInputRecord.tasks[{index}].task_id",
                    f"duplicate task_id {task.task_id!r}",
                )
            seen_ids.add(task.task_id)
            scheduler.resident_blocks_per_sm(task.launch)
        # Ensure rates and uncertainty satisfy the ExactRate canonical domain.
        _architecture_to_obj(self.architecture)

    def to_obj(self) -> dict[str, Any]:
        return {
            "architecture": _architecture_to_obj(self.architecture),
            "schema": self.schema,
            "tasks": [_gpu_task_to_obj(task) for task in self.tasks],
        }

    def canonical_bytes(self) -> bytes:
        return _encode_canonical_bytes(self.to_obj())

    def record_sha256(self) -> str:
        return _encode_canonical_sha256(self.to_obj())

    def to_record_object(self) -> RecordObject:
        return RecordObject.from_bytes(
            self.canonical_bytes(),
            expected_schema=GPU_CONCURRENT_INPUT_SCHEMA,
        )

    def object_reference(
        self,
        *,
        intent: RecordIntent = RecordIntent.EVIDENCE,
    ) -> ObjectReference:
        return ObjectReference(
            record_id=self.record_sha256(),
            schema=self.schema,
            intent=intent,
            references=(),
        )

    @classmethod
    def from_obj(
        cls,
        value: object,
        path: str = "record",
    ) -> GpuConcurrentInputRecord:
        payload = _object(value, path)
        _fields(payload, path, {"architecture", "schema", "tasks"})
        _require_schema(
            payload["schema"], GPU_CONCURRENT_INPUT_SCHEMA, f"{path}.schema"
        )
        raw_tasks = _array(payload["tasks"], f"{path}.tasks")
        if not raw_tasks:
            _fail(f"{path}.tasks", "must not be empty")
        return cls(
            architecture=_architecture_from_obj(
                payload["architecture"], f"{path}.architecture"
            ),
            tasks=tuple(
                _gpu_task_from_obj(item, f"{path}.tasks[{idx}]")
                for idx, item in enumerate(raw_tasks)
            ),
        )


@dataclass(frozen=True, kw_only=True)
class GpuConcurrentTaskVisitRecord:
    """Per-task five-visit timing and HBM/NVLink byte/request attribution."""

    task_id: str
    kind: GpuTaskKind
    implementation_id: str
    trace_id: str
    isolated_resident_blocks_per_sm: int
    submitted_cycle: int
    eligible_cycle: int
    started_cycle: int
    finished_cycle: int
    completed_cycle: int
    issued_instructions: int
    hbm_requested_bytes: int
    hbm_transacted_bytes: int
    hbm_serviced_bytes: int
    hbm_request_instructions: int
    nvlink_requested_bytes: int
    nvlink_transacted_bytes: int
    nvlink_request_instructions: int

    def __post_init__(self) -> None:
        for name in ("task_id", "implementation_id", "trace_id"):
            _string(getattr(self, name), f"GpuConcurrentTaskVisitRecord.{name}")
        if not isinstance(self.kind, GpuTaskKind):
            _fail("GpuConcurrentTaskVisitRecord.kind", "expected a GpuTaskKind")
        _bounded_integer(
            self.isolated_resident_blocks_per_sm,
            "GpuConcurrentTaskVisitRecord.isolated_resident_blocks_per_sm",
            positive=True,
        )
        for name in (
            "submitted_cycle",
            "eligible_cycle",
            "started_cycle",
            "finished_cycle",
            "completed_cycle",
            "issued_instructions",
            "hbm_requested_bytes",
            "hbm_transacted_bytes",
            "hbm_serviced_bytes",
            "hbm_request_instructions",
            "nvlink_requested_bytes",
            "nvlink_transacted_bytes",
            "nvlink_request_instructions",
        ):
            _bounded_integer(
                getattr(self, name),
                f"GpuConcurrentTaskVisitRecord.{name}",
                nonnegative=True,
            )
        if not (
            self.submitted_cycle
            <= self.eligible_cycle
            <= self.started_cycle
            <= self.finished_cycle
            <= self.completed_cycle
        ):
            _fail(
                "GpuConcurrentTaskVisitRecord",
                "five queue-visit cycles must satisfy "
                "submitted_cycle <= eligible_cycle <= started_cycle "
                "<= finished_cycle <= completed_cycle",
            )
        if self.hbm_serviced_bytes != self.hbm_transacted_bytes:
            _fail(
                "GpuConcurrentTaskVisitRecord.hbm_serviced_bytes",
                "must equal hbm_transacted_bytes",
            )

    @property
    def five_visits(self) -> tuple[int, int, int, int, int]:
        return (
            self.submitted_cycle,
            self.eligible_cycle,
            self.started_cycle,
            self.finished_cycle,
            self.completed_cycle,
        )

    def to_task_estimate(self) -> GpuTaskEstimate:
        return GpuTaskEstimate(
            task_id=self.task_id,
            kind=self.kind,
            implementation_id=self.implementation_id,
            trace_id=self.trace_id,
            submitted_cycle=self.submitted_cycle,
            eligible_cycle=self.eligible_cycle,
            isolated_resident_blocks_per_sm=self.isolated_resident_blocks_per_sm,
            admitted_cycle=self.started_cycle,
            completion_cycle=self.finished_cycle,
            issued_instructions=self.issued_instructions,
            hbm_requested_bytes=self.hbm_requested_bytes,
            hbm_transacted_bytes=self.hbm_transacted_bytes,
            hbm_request_instructions=self.hbm_request_instructions,
            nvlink_requested_bytes=self.nvlink_requested_bytes,
            nvlink_transacted_bytes=self.nvlink_transacted_bytes,
            nvlink_request_instructions=self.nvlink_request_instructions,
        )

    def to_obj(self) -> dict[str, Any]:
        return {
            "completed_cycle": self.completed_cycle,
            "eligible_cycle": self.eligible_cycle,
            "finished_cycle": self.finished_cycle,
            "hbm_request_instructions": self.hbm_request_instructions,
            "hbm_requested_bytes": self.hbm_requested_bytes,
            "hbm_serviced_bytes": self.hbm_serviced_bytes,
            "hbm_transacted_bytes": self.hbm_transacted_bytes,
            "implementation_id": self.implementation_id,
            "isolated_resident_blocks_per_sm": self.isolated_resident_blocks_per_sm,
            "issued_instructions": self.issued_instructions,
            "kind": self.kind.value,
            "nvlink_request_instructions": self.nvlink_request_instructions,
            "nvlink_requested_bytes": self.nvlink_requested_bytes,
            "nvlink_transacted_bytes": self.nvlink_transacted_bytes,
            "started_cycle": self.started_cycle,
            "submitted_cycle": self.submitted_cycle,
            "task_id": self.task_id,
            "trace_id": self.trace_id,
        }

    @classmethod
    def from_obj(
        cls,
        value: object,
        path: str = "task",
    ) -> GpuConcurrentTaskVisitRecord:
        payload = _object(value, path)
        _fields(
            payload,
            path,
            {
                "completed_cycle",
                "eligible_cycle",
                "finished_cycle",
                "hbm_request_instructions",
                "hbm_requested_bytes",
                "hbm_serviced_bytes",
                "hbm_transacted_bytes",
                "implementation_id",
                "isolated_resident_blocks_per_sm",
                "issued_instructions",
                "kind",
                "nvlink_request_instructions",
                "nvlink_requested_bytes",
                "nvlink_transacted_bytes",
                "started_cycle",
                "submitted_cycle",
                "task_id",
                "trace_id",
            },
        )
        return cls(
            task_id=_string(payload["task_id"], f"{path}.task_id"),
            kind=_enum_member(GpuTaskKind, payload["kind"], f"{path}.kind"),
            implementation_id=_string(
                payload["implementation_id"], f"{path}.implementation_id"
            ),
            trace_id=_string(payload["trace_id"], f"{path}.trace_id"),
            isolated_resident_blocks_per_sm=_bounded_integer(
                payload["isolated_resident_blocks_per_sm"],
                f"{path}.isolated_resident_blocks_per_sm",
                positive=True,
            ),
            submitted_cycle=_bounded_integer(
                payload["submitted_cycle"], f"{path}.submitted_cycle", nonnegative=True
            ),
            eligible_cycle=_bounded_integer(
                payload["eligible_cycle"], f"{path}.eligible_cycle", nonnegative=True
            ),
            started_cycle=_bounded_integer(
                payload["started_cycle"], f"{path}.started_cycle", nonnegative=True
            ),
            finished_cycle=_bounded_integer(
                payload["finished_cycle"], f"{path}.finished_cycle", nonnegative=True
            ),
            completed_cycle=_bounded_integer(
                payload["completed_cycle"], f"{path}.completed_cycle", nonnegative=True
            ),
            issued_instructions=_bounded_integer(
                payload["issued_instructions"],
                f"{path}.issued_instructions",
                nonnegative=True,
            ),
            hbm_requested_bytes=_bounded_integer(
                payload["hbm_requested_bytes"],
                f"{path}.hbm_requested_bytes",
                nonnegative=True,
            ),
            hbm_transacted_bytes=_bounded_integer(
                payload["hbm_transacted_bytes"],
                f"{path}.hbm_transacted_bytes",
                nonnegative=True,
            ),
            hbm_serviced_bytes=_bounded_integer(
                payload["hbm_serviced_bytes"],
                f"{path}.hbm_serviced_bytes",
                nonnegative=True,
            ),
            hbm_request_instructions=_bounded_integer(
                payload["hbm_request_instructions"],
                f"{path}.hbm_request_instructions",
                nonnegative=True,
            ),
            nvlink_requested_bytes=_bounded_integer(
                payload["nvlink_requested_bytes"],
                f"{path}.nvlink_requested_bytes",
                nonnegative=True,
            ),
            nvlink_transacted_bytes=_bounded_integer(
                payload["nvlink_transacted_bytes"],
                f"{path}.nvlink_transacted_bytes",
                nonnegative=True,
            ),
            nvlink_request_instructions=_bounded_integer(
                payload["nvlink_request_instructions"],
                f"{path}.nvlink_request_instructions",
                nonnegative=True,
            ),
        )


@dataclass(frozen=True, kw_only=True)
class GpuConcurrentOutputRecord:
    """Content-addressed COMP-50 output record for GpuConcurrentEstimate."""

    input_record_sha256: str
    model_implementation: str
    architecture_profile_id: str
    calibration_id: str
    duration_cycles: int
    duration_ps: int
    issued_instructions: int
    scheduler_stall_cycles: int
    dependency_stall_cycles: int
    pipeline_stall_cycles: int
    completion_drain_cycles: int
    hbm_requested_bytes: int
    hbm_transacted_bytes: int
    hbm_serviced_bytes: int
    hbm_request_instructions: int
    nvlink_requested_bytes: int
    nvlink_transacted_bytes: int
    nvlink_request_instructions: int
    relative_uncertainty: ExactRate
    tasks: tuple[GpuConcurrentTaskVisitRecord, ...]
    schema: str = GPU_CONCURRENT_OUTPUT_SCHEMA

    def __post_init__(self) -> None:
        _require_schema(
            self.schema,
            GPU_CONCURRENT_OUTPUT_SCHEMA,
            "GpuConcurrentOutputRecord.schema",
        )
        _sha256(
            self.input_record_sha256,
            "GpuConcurrentOutputRecord.input_record_sha256",
        )
        for name in (
            "model_implementation",
            "architecture_profile_id",
            "calibration_id",
        ):
            _string(getattr(self, name), f"GpuConcurrentOutputRecord.{name}")
        if self.model_implementation != GPU_MODEL_IMPLEMENTATION:
            _fail(
                "GpuConcurrentOutputRecord.model_implementation",
                f"expected {GPU_MODEL_IMPLEMENTATION!r}, got {self.model_implementation!r}",
            )
        for name in (
            "duration_cycles",
            "duration_ps",
            "issued_instructions",
            "scheduler_stall_cycles",
            "dependency_stall_cycles",
            "pipeline_stall_cycles",
            "completion_drain_cycles",
            "hbm_requested_bytes",
            "hbm_transacted_bytes",
            "hbm_serviced_bytes",
            "hbm_request_instructions",
            "nvlink_requested_bytes",
            "nvlink_transacted_bytes",
            "nvlink_request_instructions",
        ):
            _bounded_integer(
                getattr(self, name),
                f"GpuConcurrentOutputRecord.{name}",
                nonnegative=True,
            )
        if not isinstance(self.relative_uncertainty, ExactRate):
            _fail(
                "GpuConcurrentOutputRecord.relative_uncertainty",
                "expected an ExactRate",
            )
        _number_from_rate_obj(
            self.relative_uncertainty.to_obj(),
            "GpuConcurrentOutputRecord.relative_uncertainty",
            positive=False,
        )
        if not isinstance(self.tasks, tuple) or not self.tasks:
            _fail("GpuConcurrentOutputRecord.tasks", "expected a nonempty tuple")
        seen_ids: set[str] = set()
        for index, task in enumerate(self.tasks):
            if not isinstance(task, GpuConcurrentTaskVisitRecord):
                _fail(
                    f"GpuConcurrentOutputRecord.tasks[{index}]",
                    "expected a GpuConcurrentTaskVisitRecord",
                )
            if task.task_id in seen_ids:
                _fail(
                    f"GpuConcurrentOutputRecord.tasks[{index}].task_id",
                    f"duplicate task_id {task.task_id!r}",
                )
            seen_ids.add(task.task_id)
        if self.hbm_serviced_bytes != self.hbm_transacted_bytes:
            _fail(
                "GpuConcurrentOutputRecord.hbm_serviced_bytes",
                "must equal hbm_transacted_bytes",
            )
        for attr in (
            "issued_instructions",
            "hbm_requested_bytes",
            "hbm_transacted_bytes",
            "hbm_serviced_bytes",
            "hbm_request_instructions",
            "nvlink_requested_bytes",
            "nvlink_transacted_bytes",
            "nvlink_request_instructions",
        ):
            total = sum(getattr(t, attr) for t in self.tasks)
            if getattr(self, attr) != total:
                _fail(
                    f"GpuConcurrentOutputRecord.{attr}",
                    f"aggregate {getattr(self, attr)} disagrees with per-task sum {total}",
                )
        max_finished = max(t.finished_cycle for t in self.tasks)
        if self.duration_cycles != max_finished:
            _fail(
                "GpuConcurrentOutputRecord.duration_cycles",
                f"duration_cycles {self.duration_cycles} disagrees with max task finished_cycle {max_finished}",
            )

    @classmethod
    def from_estimate(
        cls,
        input_record: GpuConcurrentInputRecord | str,
        estimate: GpuConcurrentEstimate,
        *,
        completed_cycles: Mapping[str, int] | None = None,
    ) -> GpuConcurrentOutputRecord:
        if not isinstance(estimate, GpuConcurrentEstimate):
            raise TypeError("estimate must be a GpuConcurrentEstimate")
        input_sha = (
            input_record.record_sha256()
            if isinstance(input_record, GpuConcurrentInputRecord)
            else _sha256(input_record, "input_record_sha256")
        )
        if completed_cycles is not None:
            unknown = sorted(
                set(completed_cycles) - {task.task_id for task in estimate.tasks}
            )
            if unknown:
                raise ValueError(f"completed_cycles names unknown task IDs {unknown}")
        task_records = tuple(
            GpuConcurrentTaskVisitRecord(
                task_id=task.task_id,
                kind=task.kind,
                implementation_id=task.implementation_id,
                trace_id=task.trace_id,
                isolated_resident_blocks_per_sm=task.isolated_resident_blocks_per_sm,
                submitted_cycle=task.submitted_cycle,
                eligible_cycle=task.eligible_cycle,
                started_cycle=task.admitted_cycle,
                finished_cycle=task.completion_cycle,
                completed_cycle=(
                    completed_cycles[task.task_id]
                    if completed_cycles is not None and task.task_id in completed_cycles
                    else task.completion_cycle
                ),
                issued_instructions=task.issued_instructions,
                hbm_requested_bytes=task.hbm_requested_bytes,
                hbm_transacted_bytes=task.hbm_transacted_bytes,
                hbm_serviced_bytes=task.hbm_serviced_bytes,
                hbm_request_instructions=task.hbm_request_instructions,
                nvlink_requested_bytes=task.nvlink_requested_bytes,
                nvlink_transacted_bytes=task.nvlink_transacted_bytes,
                nvlink_request_instructions=task.nvlink_request_instructions,
            )
            for task in estimate.tasks
        )
        return cls(
            input_record_sha256=input_sha,
            model_implementation=estimate.model_implementation,
            architecture_profile_id=estimate.architecture_profile_id,
            calibration_id=estimate.calibration_id,
            duration_cycles=estimate.duration_cycles,
            duration_ps=estimate.duration_ps,
            issued_instructions=estimate.issued_instructions,
            scheduler_stall_cycles=estimate.scheduler_stall_cycles,
            dependency_stall_cycles=estimate.dependency_stall_cycles,
            pipeline_stall_cycles=estimate.pipeline_stall_cycles,
            completion_drain_cycles=estimate.completion_drain_cycles,
            hbm_requested_bytes=estimate.hbm_requested_bytes,
            hbm_transacted_bytes=estimate.hbm_transacted_bytes,
            hbm_serviced_bytes=estimate.hbm_serviced_bytes,
            hbm_request_instructions=estimate.hbm_request_instructions,
            nvlink_requested_bytes=estimate.nvlink_requested_bytes,
            nvlink_transacted_bytes=estimate.nvlink_transacted_bytes,
            nvlink_request_instructions=estimate.nvlink_request_instructions,
            relative_uncertainty=_rate_from_number(
                estimate.relative_uncertainty,
                "estimate.relative_uncertainty",
                positive=False,
            ),
            tasks=task_records,
        )

    def to_estimate(self) -> GpuConcurrentEstimate:
        uncertainty = float(
            _number_from_rate_obj(
                self.relative_uncertainty.to_obj(),
                "GpuConcurrentOutputRecord.relative_uncertainty",
                positive=False,
            )
        )
        return GpuConcurrentEstimate(
            model_implementation=self.model_implementation,
            architecture_profile_id=self.architecture_profile_id,
            calibration_id=self.calibration_id,
            duration_cycles=self.duration_cycles,
            duration_ps=self.duration_ps,
            issued_instructions=self.issued_instructions,
            scheduler_stall_cycles=self.scheduler_stall_cycles,
            dependency_stall_cycles=self.dependency_stall_cycles,
            pipeline_stall_cycles=self.pipeline_stall_cycles,
            completion_drain_cycles=self.completion_drain_cycles,
            hbm_requested_bytes=self.hbm_requested_bytes,
            hbm_transacted_bytes=self.hbm_transacted_bytes,
            hbm_request_instructions=self.hbm_request_instructions,
            nvlink_requested_bytes=self.nvlink_requested_bytes,
            nvlink_transacted_bytes=self.nvlink_transacted_bytes,
            nvlink_request_instructions=self.nvlink_request_instructions,
            tasks=tuple(t.to_task_estimate() for t in self.tasks),
            relative_uncertainty=uncertainty,
        )

    def to_obj(self) -> dict[str, Any]:
        return {
            "architecture_profile_id": self.architecture_profile_id,
            "calibration_id": self.calibration_id,
            "completion_drain_cycles": self.completion_drain_cycles,
            "dependency_stall_cycles": self.dependency_stall_cycles,
            "duration_cycles": self.duration_cycles,
            "duration_ps": self.duration_ps,
            "hbm_request_instructions": self.hbm_request_instructions,
            "hbm_requested_bytes": self.hbm_requested_bytes,
            "hbm_serviced_bytes": self.hbm_serviced_bytes,
            "hbm_transacted_bytes": self.hbm_transacted_bytes,
            "input_record_sha256": self.input_record_sha256,
            "issued_instructions": self.issued_instructions,
            "model_implementation": self.model_implementation,
            "nvlink_request_instructions": self.nvlink_request_instructions,
            "nvlink_requested_bytes": self.nvlink_requested_bytes,
            "nvlink_transacted_bytes": self.nvlink_transacted_bytes,
            "pipeline_stall_cycles": self.pipeline_stall_cycles,
            "relative_uncertainty": self.relative_uncertainty.to_obj(),
            "scheduler_stall_cycles": self.scheduler_stall_cycles,
            "schema": self.schema,
            "tasks": [task.to_obj() for task in self.tasks],
        }

    def canonical_bytes(self) -> bytes:
        return _encode_canonical_bytes(self.to_obj())

    def record_sha256(self) -> str:
        return _encode_canonical_sha256(self.to_obj())

    def to_record_object(self) -> RecordObject:
        return RecordObject.from_bytes(
            self.canonical_bytes(),
            expected_schema=GPU_CONCURRENT_OUTPUT_SCHEMA,
        )

    def object_reference(
        self,
        *,
        intent: RecordIntent = RecordIntent.EVIDENCE,
    ) -> ObjectReference:
        return ObjectReference(
            record_id=self.record_sha256(),
            schema=self.schema,
            intent=intent,
            references=(self.input_record_sha256,),
        )

    @classmethod
    def from_obj(
        cls,
        value: object,
        path: str = "record",
    ) -> GpuConcurrentOutputRecord:
        payload = _object(value, path)
        _fields(
            payload,
            path,
            {
                "architecture_profile_id",
                "calibration_id",
                "completion_drain_cycles",
                "dependency_stall_cycles",
                "duration_cycles",
                "duration_ps",
                "hbm_request_instructions",
                "hbm_requested_bytes",
                "hbm_serviced_bytes",
                "hbm_transacted_bytes",
                "input_record_sha256",
                "issued_instructions",
                "model_implementation",
                "nvlink_request_instructions",
                "nvlink_requested_bytes",
                "nvlink_transacted_bytes",
                "pipeline_stall_cycles",
                "relative_uncertainty",
                "scheduler_stall_cycles",
                "schema",
                "tasks",
            },
        )
        _require_schema(
            payload["schema"], GPU_CONCURRENT_OUTPUT_SCHEMA, f"{path}.schema"
        )
        raw_tasks = _array(payload["tasks"], f"{path}.tasks")
        if not raw_tasks:
            _fail(f"{path}.tasks", "must not be empty")
        return cls(
            input_record_sha256=_sha256(
                payload["input_record_sha256"], f"{path}.input_record_sha256"
            ),
            model_implementation=_string(
                payload["model_implementation"], f"{path}.model_implementation"
            ),
            architecture_profile_id=_string(
                payload["architecture_profile_id"],
                f"{path}.architecture_profile_id",
            ),
            calibration_id=_string(
                payload["calibration_id"], f"{path}.calibration_id"
            ),
            duration_cycles=_bounded_integer(
                payload["duration_cycles"],
                f"{path}.duration_cycles",
                nonnegative=True,
            ),
            duration_ps=_bounded_integer(
                payload["duration_ps"], f"{path}.duration_ps", nonnegative=True
            ),
            issued_instructions=_bounded_integer(
                payload["issued_instructions"],
                f"{path}.issued_instructions",
                nonnegative=True,
            ),
            scheduler_stall_cycles=_bounded_integer(
                payload["scheduler_stall_cycles"],
                f"{path}.scheduler_stall_cycles",
                nonnegative=True,
            ),
            dependency_stall_cycles=_bounded_integer(
                payload["dependency_stall_cycles"],
                f"{path}.dependency_stall_cycles",
                nonnegative=True,
            ),
            pipeline_stall_cycles=_bounded_integer(
                payload["pipeline_stall_cycles"],
                f"{path}.pipeline_stall_cycles",
                nonnegative=True,
            ),
            completion_drain_cycles=_bounded_integer(
                payload["completion_drain_cycles"],
                f"{path}.completion_drain_cycles",
                nonnegative=True,
            ),
            hbm_requested_bytes=_bounded_integer(
                payload["hbm_requested_bytes"],
                f"{path}.hbm_requested_bytes",
                nonnegative=True,
            ),
            hbm_transacted_bytes=_bounded_integer(
                payload["hbm_transacted_bytes"],
                f"{path}.hbm_transacted_bytes",
                nonnegative=True,
            ),
            hbm_serviced_bytes=_bounded_integer(
                payload["hbm_serviced_bytes"],
                f"{path}.hbm_serviced_bytes",
                nonnegative=True,
            ),
            hbm_request_instructions=_bounded_integer(
                payload["hbm_request_instructions"],
                f"{path}.hbm_request_instructions",
                nonnegative=True,
            ),
            nvlink_requested_bytes=_bounded_integer(
                payload["nvlink_requested_bytes"],
                f"{path}.nvlink_requested_bytes",
                nonnegative=True,
            ),
            nvlink_transacted_bytes=_bounded_integer(
                payload["nvlink_transacted_bytes"],
                f"{path}.nvlink_transacted_bytes",
                nonnegative=True,
            ),
            nvlink_request_instructions=_bounded_integer(
                payload["nvlink_request_instructions"],
                f"{path}.nvlink_request_instructions",
                nonnegative=True,
            ),
            relative_uncertainty=exact_rate_from_obj(
                payload["relative_uncertainty"], f"{path}.relative_uncertainty"
            ),
            tasks=tuple(
                GpuConcurrentTaskVisitRecord.from_obj(
                    item, f"{path}.tasks[{idx}]"
                )
                for idx, item in enumerate(raw_tasks)
            ),
        )


def gpu_concurrent_input_from_obj(value: object) -> GpuConcurrentInputRecord:
    return GpuConcurrentInputRecord.from_obj(value, "record")


def gpu_concurrent_output_from_obj(value: object) -> GpuConcurrentOutputRecord:
    return GpuConcurrentOutputRecord.from_obj(value, "record")


def record_concurrent_replay(
    architecture: GpuArchitectureProfile,
    tasks: Sequence[GpuTask],
    *,
    completed_cycles: Mapping[str, int] | None = None,
) -> tuple[GpuConcurrentInputRecord, GpuConcurrentOutputRecord]:
    """Replay ``tasks`` on ``architecture`` and return content-addressed input/output records."""

    input_record = GpuConcurrentInputRecord(
        architecture=architecture,
        tasks=tuple(tasks),
    )
    estimate = SmSchedulerModel(input_record.architecture).estimate_concurrent(
        input_record.tasks
    )
    output_record = GpuConcurrentOutputRecord.from_estimate(
        input_record,
        estimate,
        completed_cycles=completed_cycles,
    )
    validate_concurrent_replay(
        input_record,
        output_record,
        allow_post_finish_completion=completed_cycles is not None,
    )
    return input_record, output_record


def validate_concurrent_replay(
    input_record: GpuConcurrentInputRecord,
    output_record: GpuConcurrentOutputRecord,
    *,
    allow_post_finish_completion: bool = True,
) -> GpuConcurrentEstimate:
    """Deterministically re-execute ``input_record`` and verify ``output_record``."""

    if not isinstance(input_record, GpuConcurrentInputRecord):
        raise TypeError("input_record must be a GpuConcurrentInputRecord")
    if not isinstance(output_record, GpuConcurrentOutputRecord):
        raise TypeError("output_record must be a GpuConcurrentOutputRecord")

    expected_input_sha = input_record.record_sha256()
    if output_record.input_record_sha256 != expected_input_sha:
        raise ValueError(
            "output_record.input_record_sha256 does not match input_record content hash: "
            f"expected {expected_input_sha}, got {output_record.input_record_sha256}"
        )

    input_order = tuple(task.task_id for task in input_record.tasks)
    output_order = tuple(task.task_id for task in output_record.tasks)
    if output_order != input_order:
        raise ValueError(
            f"concurrent replay task order mismatch: input {input_order}, output {output_order}"
        )

    expected = SmSchedulerModel(input_record.architecture).estimate_concurrent(
        input_record.tasks
    )
    expected_duration_ps = _cycles_to_ps(
        output_record.duration_cycles, input_record.architecture.clock_hz
    )
    if output_record.duration_ps != expected_duration_ps:
        raise ValueError(
            "output_record.duration_ps disagrees with duration_cycles and architecture clock_hz"
        )

    reconstructed = output_record.to_estimate()
    if reconstructed != expected:
        raise ValueError(
            "deterministic concurrent replay mismatch between input_record and output_record"
        )

    for task_visit, exp_task in zip(
        output_record.tasks, expected.tasks, strict=True
    ):
        if not allow_post_finish_completion and (
            task_visit.completed_cycle != task_visit.finished_cycle
        ):
            raise ValueError(
                f"task {task_visit.task_id!r} completed_cycle {task_visit.completed_cycle} "
                f"differs from standalone finished_cycle {task_visit.finished_cycle}"
            )
        if task_visit.started_cycle != exp_task.admitted_cycle:
            raise ValueError(f"task {task_visit.task_id!r} started_cycle mismatch")
        if task_visit.finished_cycle != exp_task.completion_cycle:
            raise ValueError(f"task {task_visit.task_id!r} finished_cycle mismatch")

    return expected


TYPED_RECORD_READERS = {
    GPU_CONCURRENT_INPUT_SCHEMA: gpu_concurrent_input_from_obj,
    GPU_CONCURRENT_OUTPUT_SCHEMA: gpu_concurrent_output_from_obj,
}

__all__ = [
    "GPU_CONCURRENT_INPUT_SCHEMA",
    "GPU_CONCURRENT_OUTPUT_SCHEMA",
    "TYPED_RECORD_READERS",
    "GpuConcurrentInputRecord",
    "GpuConcurrentOutputRecord",
    "GpuConcurrentTaskVisitRecord",
    "gpu_concurrent_input_from_obj",
    "gpu_concurrent_output_from_obj",
    "record_concurrent_replay",
    "validate_concurrent_replay",
]
