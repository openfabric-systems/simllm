"""Run the COMP-49 xPU point-to-point streaming crossbar study (`xpu_streaming_crossbar_v1`).

Evaluates `simllm.compute.crossbar.XpuStreamingCrossbar` composed across
`GpuDevice`, `SmSchedulerModel`, and `CopyEngineServiceModel` against the
frozen expectations in `examples/xpu_streaming_crossbar_v1/expectations.json`.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from simllm.compute import (
    CopyDirection,
    CopyDirectionProfile,
    CopyEngineServiceModel,
    CopyTransfer,
    GpuArchitectureProfile,
    GpuDevice,
    GpuPortCapability,
    GpuPortCeiling,
    GpuPortCeilingProvenance,
    GpuPortReport,
    GpuTask,
    GpuTaskKind,
    PipelineKind,
    PipelineProfile,
    RnicProducerCoupling,
    RnicProducerRequest,
    RnicProducerShape,
    SmSchedulerModel,
    XpuCrossbarApplicability,
    XpuCrossbarConfig,
    XpuCrossbarEvent,
    XpuCrossbarEventPhase,
    XpuHbmAccessDescriptor,
    XpuResourceVectorDescriptor,
    XpuStreamingCrossbar,
    XpuSubsystemEndpoint,
    XpuSubsystemKind,
    default_gpu_device_config,
    nccl_ring_allreduce_launch,
    xpu_crossbar_event_from_json,
    xpu_crossbar_event_to_json,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
EXPECTATIONS_FREEZE_COMMIT = "405d967d5f32fb3c9b81816889c8db87eb4e78cf"
EXPECTED_FROZEN_SHA256 = (
    "c79361f566eb73e880513c9dd6948465b7c4996a536fc436ca12486f37387b1f"
)

HBM_LANE = "hardware_scheduler:sm_scheduler->hbm:hbm0"
PEER_STORE_LANE = (
    "hardware_scheduler:sm_scheduler->scale_up_port:nvlink-peer-store"
)
DECLARED_CREATED = "2026-12-30"


def _sha256_lf_bytes(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _sha256_lf_file(path: Path) -> str:
    return _sha256_lf_bytes(path.read_bytes())


def _load_module(name: str, relative: str) -> Any:
    path = REPO_ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module {relative}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


PORTS_STUDY = _load_module(
    "comp49_gpu_device_ports_v1",
    "examples/gpu_device_ports_v1/run_study.py",
)
MIXED_STUDY = PORTS_STUDY.MIXED_MAKESPAN


def _git_output(*args: str) -> tuple[int, bytes]:
    proc = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    return proc.returncode, proc.stdout


def _device_with_ceilings(
    architecture: GpuArchitectureProfile,
    *,
    ceilings: dict[str, float] | None = None,
    crossbar: XpuCrossbarConfig | None = None,
) -> GpuDevice:
    cfg = default_gpu_device_config(
        architecture,
        capabilities=(GpuPortCapability.CEILING_OVERRIDE,) if ceilings else (),
    )
    if ceilings:
        ports = []
        for port in cfg.ports:
            val = ceilings.get(port.port_id)
            if val is None:
                ports.append(port)
                continue
            clock_hz = (
                architecture.copy_engine(port.copy_engine_id).clock_hz
                if port.copy_engine_id is not None
                else architecture.calibration.core_clock_hz
            )
            ports.append(
                replace(
                    port,
                    declared_ceiling=GpuPortCeiling(
                        bytes_per_cycle=val,
                        clock_hz=clock_hz,
                        provenance=GpuPortCeilingProvenance.MODEL_CONFIGURATION,
                        source="xpu_streaming_crossbar_v1 study fixture",
                        reference="examples/xpu_streaming_crossbar_v1/expectations.md",
                        relative_uncertainty=0.0,
                        created=DECLARED_CREATED,
                    ),
                )
            )
        cfg = replace(cfg, ports=tuple(ports))
    if crossbar is not None:
        cfg = replace(cfg, crossbar=crossbar)
    return GpuDevice(cfg, architecture)


def _full_copy_architecture() -> GpuArchitectureProfile:
    base = PORTS_STUDY.host_architecture()
    ce = base.copy_engines[0]
    full_ce = replace(
        ce,
        direction_profiles=(
            *ce.direction_profiles,
            CopyDirectionProfile(
                direction=CopyDirection.DEVICE_TO_DEVICE,
                setup_cycles=PORTS_STUDY.HOST_SETUP_CYCLES,
                bandwidth_bytes_per_cycle=PORTS_STUDY.HOST_BYTES_PER_CYCLE,
            ),
            CopyDirectionProfile(
                direction=CopyDirection.PEER_TO_PEER,
                setup_cycles=PORTS_STUDY.HOST_SETUP_CYCLES,
                bandwidth_bytes_per_cycle=PORTS_STUDY.HOST_BYTES_PER_CYCLE,
            ),
        ),
    )
    return replace(
        base,
        calibration=replace(base.calibration, copy_engines=(full_ce,)),
    )


def _control_enabled_task_mix_arch() -> GpuArchitectureProfile:
    base = PORTS_STUDY.TASK_MIX.architecture()
    return replace(
        base,
        calibration=replace(
            base.calibration,
            pipelines=(
                *base.pipelines,
                PipelineProfile(
                    kind=PipelineKind.CONTROL,
                    opcodes=("CONTROL",),
                    latency_cycles=1,
                    issue_width_per_sm=4,
                ),
            ),
        ),
    )


def _verify_crossbar_invariants(
    crossbar: XpuStreamingCrossbar,
    *,
    json_sample_limit: int = 32,
) -> bool:
    events = crossbar.events()
    if [ev.event_id for ev in events] != list(range(len(events))):
        return False
    for epoch_events in crossbar.events_by_epoch():
        cycles = [ev.cycle for ev in epoch_events]
        if cycles != sorted(cycles):
            return False
    pushes_by_lane: dict[str, list[XpuCrossbarEvent]] = {}
    consumes_by_lane: dict[str, list[XpuCrossbarEvent]] = {}
    for ev in events:
        if ev.phase is XpuCrossbarEventPhase.PUSH:
            pushes_by_lane.setdefault(ev.lane_id, []).append(ev)
        else:
            consumes_by_lane.setdefault(ev.lane_id, []).append(ev)
            if ev.service_end_cycle is None or ev.completion_cycle is None:
                return False
            if not (
                ev.pushed_cycle
                <= ev.cycle
                <= ev.service_end_cycle
                <= ev.completion_cycle
            ):
                return False
            if ev.lane_wait_cycles != ev.cycle - ev.pushed_cycle:
                return False
    for summary in crossbar.lane_summaries():
        if summary.in_flight_descriptors != 0:
            return False
        if summary.pushed_descriptors != summary.consumed_descriptors:
            return False
        pushes = pushes_by_lane.get(summary.lane_id, [])
        consumes = consumes_by_lane.get(summary.lane_id, [])
        if len(pushes) != summary.pushed_descriptors:
            return False
        if len(consumes) != summary.consumed_descriptors:
            return False
        push_ids = [p.descriptor["descriptor_id"] for p in pushes]
        cons_ids = [c.descriptor["descriptor_id"] for c in consumes]
        if push_ids != cons_ids:
            return False
    for ev in events[:json_sample_limit]:
        if xpu_crossbar_event_from_json(xpu_crossbar_event_to_json(ev)) != ev:
            return False
    return True


def _run_nvidia_baselines_with_active_crossbar(
    out_dir: Path,
) -> tuple[int, dict[str, str], int, bool]:
    recorded_crossbars: list[XpuStreamingCrossbar] = []

    class ActiveCrossbarSmScheduler(SmSchedulerModel):
        def __init__(self, architecture: GpuArchitectureProfile) -> None:
            dev = GpuDevice(default_gpu_device_config(architecture), architecture)
            recorded_crossbars.append(dev.crossbar)
            super().__init__(
                dev.architecture,
                crossbar=dev.crossbar,
                hbm_lane_id=dev._hbm_lane_id,
                peer_store_lane_id=dev._peer_store_lane_id,
                peer_store_port_id=dev._peer_store_port_id,
            )

    class ActiveCrossbarCopyService(CopyEngineServiceModel):
        def __init__(
            self, architecture: GpuArchitectureProfile, engine_id: str
        ) -> None:
            dev = GpuDevice(default_gpu_device_config(architecture), architecture)
            recorded_crossbars.append(dev.crossbar)
            super().__init__(
                dev.architecture,
                engine_id,
                crossbar=dev.crossbar,
                copy_lanes=dev._copy_lanes_by_engine.get(engine_id),
            )

    tm_out = out_dir / "active_crossbar_task_mix"
    sm_out = out_dir / "active_crossbar_service_model"
    tm_out.mkdir(parents=True, exist_ok=True)
    sm_out.mkdir(parents=True, exist_ok=True)

    tm_argv = [
        str(REPO_ROOT / "examples/gpu_task_mix/run_gpu_task_mix.py"),
        "--out",
        str(tm_out),
    ]
    tm_buf = io.StringIO()
    with (
        PORTS_STUDY._rebound(
            (
                (PORTS_STUDY.TASK_MIX, "SmSchedulerModel", ActiveCrossbarSmScheduler),
                (sys, "argv", tm_argv),
            )
        ),
        contextlib.redirect_stdout(tm_buf),
    ):
        tm_rc = PORTS_STUDY.TASK_MIX.main()

    sm_argv = [
        str(REPO_ROOT / "examples/gpu_service_model/run_gpu_service_model.py"),
        "--out",
        str(sm_out / "results.csv"),
    ]
    sm_buf = io.StringIO()
    with (
        PORTS_STUDY._rebound(
            (
                (
                    PORTS_STUDY.SERVICE_MODEL,
                    "SmSchedulerModel",
                    ActiveCrossbarSmScheduler,
                ),
                (
                    PORTS_STUDY.SERVICE_MODEL,
                    "CopyEngineServiceModel",
                    ActiveCrossbarCopyService,
                ),
                (sys, "argv", sm_argv),
            )
        ),
        contextlib.redirect_stdout(sm_buf),
    ):
        PORTS_STUDY.SERVICE_MODEL.main()

    digests = {
        "examples/gpu_service_model/results.csv": _sha256_lf_file(
            sm_out / "results.csv"
        ),
        "examples/gpu_task_mix/diagnostics.csv": _sha256_lf_file(
            tm_out / "diagnostics.csv"
        ),
        "examples/gpu_task_mix/nccl_convergence.csv": _sha256_lf_file(
            tm_out / "nccl_convergence.csv"
        ),
        "examples/gpu_task_mix/results.csv": _sha256_lf_file(tm_out / "results.csv"),
    }
    total_events = sum(len(cb.events()) for cb in recorded_crossbars)
    all_invariants = all(
        _verify_crossbar_invariants(cb, json_sample_limit=4)
        for cb in recorded_crossbars
    )
    return tm_rc, digests, total_events, all_invariants


def _expect_error(
    action: Callable[[], object],
    exc_types: tuple[type[BaseException], ...],
    *substrings: str,
) -> tuple[bool, str]:
    try:
        action()
    except exc_types as exc:
        msg = str(exc)
        return all(sub in msg for sub in substrings), f"{type(exc).__name__}: {msg}"
    except (ValueError, TypeError, KeyError, AssertionError, RuntimeError) as exc:
        return False, f"unexpected {type(exc).__name__}: {exc}"
    return False, "no exception raised"


def evaluate_study(
    output_dir: Path,
    *,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    resolved_out = output_dir.resolve()
    if resolved_out == REPO_ROOT or REPO_ROOT in resolved_out.parents:
        raise ValueError(
            "output_dir must reside outside the repository checkout so execution "
            "leaves the worktree clean"
        )
    resolved_out.mkdir(parents=True, exist_ok=True)

    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    actual_exp_sha = _sha256_lf_file(EXPECTATIONS_PATH)
    oracles = expectations["frozen_crossbar_oracles"]

    # --- Fatal Guards G1..G6 ---
    anc_rc, _ = _git_output(
        "merge-base", "--is-ancestor", EXPECTATIONS_FREEZE_COMMIT, "HEAD"
    )
    show_rc, frozen_exp_bytes = _git_output(
        "show",
        f"{EXPECTATIONS_FREEZE_COMMIT}:examples/xpu_streaming_crossbar_v1/expectations.json",
    )
    g1_passed = (
        actual_exp_sha == EXPECTED_FROZEN_SHA256
        and anc_rc == 0
        and show_rc == 0
        and _sha256_lf_bytes(frozen_exp_bytes) == EXPECTED_FROZEN_SHA256
    )

    ports_check_dir = resolved_out / "gpu_device_ports_v1_check"
    ports_rc = PORTS_STUDY.run_study(ports_check_dir)
    ports_summary = json.loads(
        (ports_check_dir / "summary.json").read_text(encoding="utf-8")
    )
    nvidia_arches = (
        PORTS_STUDY.TASK_MIX.architecture(),
        PORTS_STUDY.SERVICE_MODEL.architecture(),
        MIXED_STUDY.architecture(
            scheduler_count_per_sm=4,
            load_store_issue_width_per_sm=4,
        ),
        PORTS_STUDY.host_architecture(),
    )
    identity_ok = all(
        (dev := GpuDevice(default_gpu_device_config(a), a)).architecture is a
        and dev.crossbar.applicability is XpuCrossbarApplicability.APPLICABLE
        for a in nvidia_arches
    )
    tm_rc, active_digests, active_baseline_events, active_invariants = (
        _run_nvidia_baselines_with_active_crossbar(resolved_out)
    )
    expected_digests: dict[str, str] = oracles["nvidia_baseline_sha256"]
    mm_equal = PORTS_STUDY._mixed_makespan_record(
        composed=True
    ) == PORTS_STUDY._mixed_makespan_record(composed=False)
    g2_passed = (
        ports_rc == 0
        and ports_summary.get("void") is False
        and ports_summary.get("scored_passed") == ports_summary.get("scored_instances")
        and len(GpuPortReport.__dataclass_fields__) == 21
        and identity_ok
        and tm_rc == 0
        and active_digests == expected_digests
        and active_baseline_events > 10_000
        and active_invariants
        and mm_equal
    )

    # G3 + G4 across modes
    crossbar_modes = (
        None,
        XpuCrossbarConfig(enabled=True, record_events=True),
        XpuCrossbarConfig(enabled=True, record_events=False),
        XpuCrossbarConfig(enabled=False),
    )
    ring_arch = PORTS_STUDY.TASK_MIX.architecture(sm_count=2)
    ring_launch_w8 = nccl_ring_allreduce_launch(
        payload_bytes=65_536,
        world_size=2,
        channels=2,
        chunk_bytes=64,
        warps_per_channel=8,
    )
    ring_durations: list[tuple[int, int]] = []
    invariants_all_hold = active_invariants
    for mode in crossbar_modes:
        if mode is None:
            est = SmSchedulerModel(ring_arch).estimate(ring_launch_w8)
        else:
            dev = _device_with_ceilings(ring_arch, crossbar=mode)
            est = dev.sm_scheduler_model().estimate(ring_launch_w8)
            if mode.enabled and mode.record_events:
                invariants_all_hold &= _verify_crossbar_invariants(dev.crossbar)
        ring_durations.append((est.duration_cycles, est.duration_ps))

    copy_arch = _full_copy_architecture()
    copy_durations_by_mode: list[dict[str, tuple[int, int]]] = []
    for mode in crossbar_modes:
        mode_map: dict[str, tuple[int, int]] = {}
        for direction in CopyDirection:
            transfer = CopyTransfer(
                transfer_id=f"g3-{direction.value}",
                direction=direction,
                bytes=4_096,
                source="src",
                destination="dst",
            )
            if mode is None:
                c_est = CopyEngineServiceModel(copy_arch, "ce0").estimate(transfer)
            else:
                c_dev = _device_with_ceilings(copy_arch, crossbar=mode)
                c_est = c_dev.copy_engine_service("ce0").estimate(transfer)
                if mode.enabled and mode.record_events:
                    invariants_all_hold &= _verify_crossbar_invariants(c_dev.crossbar)
            mode_map[direction.value] = (c_est.duration_cycles, c_est.duration_ps)
        copy_durations_by_mode.append(mode_map)

    g3_passed = (
        len(set(ring_durations)) == 1
        and all(m == copy_durations_by_mode[0] for m in copy_durations_by_mode[1:])
    )

    # G5 disabled crossbar
    disabled_dev = _device_with_ceilings(
        PORTS_STUDY.host_architecture(),
        crossbar=XpuCrossbarConfig(enabled=False),
    )
    disabled_jct = PORTS_STUDY.dma_jct_ps(
        disabled_dev, byte_count=4_096, to_device=True
    )
    dis_lane_rej, _ = _expect_error(
        lambda: disabled_dev.crossbar.lane(HBM_LANE),
        (ValueError,),
        "disabled",
    )
    g5_passed = (
        disabled_dev.architecture is disabled_dev.base_architecture
        and disabled_dev.crossbar.applicability
        is XpuCrossbarApplicability.NOT_APPLICABLE
        and disabled_dev.crossbar.events() == ()
        and disabled_jct == 84_000
        and dis_lane_rej
    )

    # --- Exact Oracles E1..E6 ---
    e1_dev = GpuDevice(default_gpu_device_config(ring_arch), ring_arch)
    e1_est = e1_dev.sm_scheduler_model().estimate(ring_launch_w8)
    invariants_all_hold &= _verify_crossbar_invariants(
        e1_dev.crossbar, json_sample_limit=64
    )
    e1_summaries = {s.lane_id: s for s in e1_dev.crossbar.lane_summaries()}
    ring_oracle = oracles["nccl_ring_65536b_w2_c2_k64"]
    e1_observed = {
        "duration_cycles_8warps_16bpc": e1_est.duration_cycles,
        "hbm_descriptors": e1_summaries[HBM_LANE].pushed_descriptors,
        "hbm_transacted_bytes": e1_summaries[HBM_LANE].transacted_bytes,
        "scale_up_descriptors": e1_summaries[PEER_STORE_LANE].pushed_descriptors,
        "scale_up_transacted_bytes": e1_summaries[PEER_STORE_LANE].transacted_bytes,
        "total_events": len(e1_dev.crossbar.events()),
    }
    e1_passed = e1_observed == ring_oracle

    peer_oracle: dict[str, int] = oracles["sm_peer_store_32_cycles"]
    e2_observed: dict[str, dict[str, int]] = {}
    e2_passed = True
    peer_base_arch = PORTS_STUDY.TASK_MIX.architecture(nvlink_bandwidth=16)
    for chunk_bytes in (64, 128):
        for bpc in (16.0, 8.0, 4.0):
            key = f"{chunk_bytes}_{bpc:.1f}"
            ceilings = None if bpc == 16.0 else {"nvlink-peer-store": bpc}
            p_dev = _device_with_ceilings(peer_base_arch, ceilings=ceilings)
            launch = PORTS_STUDY.TASK_MIX.egress_launch(
                warps=8, per_warp=4, chunk_bytes=chunk_bytes
            )
            p_est = p_dev.sm_scheduler_model().estimate(launch)
            invariants_all_hold &= _verify_crossbar_invariants(p_dev.crossbar)
            p_events = p_dev.crossbar.events()
            consume_max_comp = max(
                ev.completion_cycle or 0
                for ev in p_events
                if ev.phase is XpuCrossbarEventPhase.CONSUME
            )
            p_sum = {s.lane_id: s for s in p_dev.crossbar.lane_summaries()}
            e2_observed[key] = {
                "duration_cycles": p_est.duration_cycles,
                "events": len(p_events),
                "hbm_descriptors": p_sum[HBM_LANE].pushed_descriptors,
                "terminal_completion_cycle": consume_max_comp,
            }
            if (
                p_est.duration_cycles != peer_oracle[key]
                or consume_max_comp != peer_oracle[key]
                or len(p_events) != 64
                or p_sum[HBM_LANE].pushed_descriptors != 0
            ):
                e2_passed = False

    e3_passed = True
    e3_hops: dict[str, list[str]] = {}
    expected_subsystems = {
        CopyDirection.HOST_TO_DEVICE: ("pcie_host_port", "copy_engine", "hbm"),
        CopyDirection.DEVICE_TO_HOST: ("hbm", "copy_engine", "pcie_host_port"),
        CopyDirection.PEER_TO_PEER: ("hbm", "copy_engine", "scale_up_port"),
        CopyDirection.DEVICE_TO_DEVICE: ("hbm", "copy_engine", "hbm"),
    }
    for direction, (s0, mid, s2) in expected_subsystems.items():
        c_dev = GpuDevice(default_gpu_device_config(copy_arch), copy_arch)
        c_est = c_dev.copy_engine_service("ce0").estimate(
            CopyTransfer(
                transfer_id=f"e3-{direction.value}",
                direction=direction,
                bytes=4_096,
                source="src",
                destination="dst",
            )
        )
        invariants_all_hold &= _verify_crossbar_invariants(c_dev.crossbar)
        evs = c_dev.crossbar.events()
        e3_hops[direction.value] = [ev.lane_id for ev in evs]
        if (
            len(evs) != 4
            or evs[0].source_subsystem != s0
            or evs[0].destination_subsystem != mid
            or evs[0].cycle != 0
            or evs[1].completion_cycle != oracles["dma_setup_cycles"]
            or evs[2].source_subsystem != mid
            or evs[2].destination_subsystem != s2
            or evs[2].cycle != oracles["dma_setup_cycles"]
            or evs[3].completion_cycle != c_est.duration_cycles
        ):
            e3_passed = False

    e3_runtime_jcts: dict[str, int] = {}
    for (byte_count, bpc), expected_ps in PORTS_STUDY.FROZEN_HOST_JCT_PS.items():
        key = f"{byte_count}_{bpc:.1f}"
        override = None if bpc == PORTS_STUDY.HOST_BYTES_PER_CYCLE else bpc
        h_dev = PORTS_STUDY.host_device(ingress_ceiling=override)
        jct_ps = PORTS_STUDY.dma_jct_ps(h_dev, byte_count=byte_count, to_device=True)
        invariants_all_hold &= _verify_crossbar_invariants(h_dev.crossbar)
        e3_runtime_jcts[key] = jct_ps
        if jct_ps != oracles["dma_host_jct_ps"][key] or jct_ps != expected_ps:
            e3_passed = False
        if len(h_dev.crossbar.events()) != 4:
            e3_passed = False

    e4_passed = (
        tm_rc == 0
        and active_digests == expected_digests
        and active_baseline_events > 10_000
    )

    ctrl_arch = _control_enabled_task_mix_arch()
    e5_observed: dict[str, int] = {}
    for label, shape in (
        ("host_cpu_driver_wqes_4", RnicProducerShape.HOST_CPU_DRIVER),
        ("cpu_proxy_wqes_4", RnicProducerShape.CPU_PROXY),
        ("gpu_initiated_wqes_4", RnicProducerShape.GPU_INITIATED),
    ):
        r_dev = GpuDevice(default_gpu_device_config(ctrl_arch), ctrl_arch)
        coupling = RnicProducerCoupling(
            enabled=True, scheduler=r_dev.sm_scheduler_model()
        )
        coupling.schedule(
            (
                RnicProducerRequest(
                    task_id=f"req-{shape.value}",
                    producer_shape=shape,
                    wqe_count=4,
                    baseline_submission_cycle=20,
                ),
            )
        )
        invariants_all_hold &= _verify_crossbar_invariants(r_dev.crossbar)
        r_sum = {s.lane_id: s for s in r_dev.crossbar.lane_summaries()}
        e5_observed[label] = r_sum[HBM_LANE].pushed_descriptors
    e5_passed = e5_observed == oracles["rnic_producer_hbm_descriptors"]

    rv_dev = GpuDevice(default_gpu_device_config(copy_arch), copy_arch)
    rv_lanes = (
        HBM_LANE,
        "hardware_scheduler:sm_scheduler->copy_engine:ce0",
    )
    rv_roundtrip_ok = True
    rv_count = 0
    for epoch_idx in range(4):
        for lane_id in rv_lanes:
            rv_desc = XpuResourceVectorDescriptor(
                descriptor_id=rv_dev.crossbar.next_descriptor_id("rv"),
                subject_key="op:gemm:rank:0",
                epoch_index=epoch_idx,
                registry_sha256="b" * 64,
                device_kind_id="nvidia-a100-sxm4-80gb",
                values=(1024 * (epoch_idx + 1), 65536, 0, 1),
                known_mask=(True, True, False, True),
            )
            c = epoch_idx * 10
            rv_dev.crossbar.push(lane_id, rv_desc, cycle=c)
            popped = rv_dev.crossbar.consume(
                lane_id,
                cycle=c,
                service_end_cycle=c + 5,
                completion_cycle=c + 5,
            )
            if popped != rv_desc or popped.byte_count != 0:
                rv_roundtrip_ok = False
            rv_count += 1
    invariants_all_hold &= _verify_crossbar_invariants(
        rv_dev.crossbar, json_sample_limit=32
    )
    e6_passed = rv_roundtrip_ok and len(rv_dev.crossbar.events()) == 2 * rv_count

    # --- Prospective Behavioral Instances B1..B6 ---
    # B1: zero cross-lane interference on independent lanes vs positive queueing on shared HBM
    b1_iso_dev = GpuDevice(default_gpu_device_config(peer_base_arch), peer_base_arch)
    peer_launch_64 = PORTS_STUDY.TASK_MIX.egress_launch(
        warps=8, per_warp=4, chunk_bytes=64
    )
    b1_iso_dev.sm_scheduler_model().estimate(peer_launch_64)
    iso_peer_wait = {s.lane_id: s for s in b1_iso_dev.crossbar.lane_summaries()}[
        PEER_STORE_LANE
    ].total_lane_wait_cycles

    full_peer_arch = replace(
        peer_base_arch,
        calibration=replace(
            peer_base_arch.calibration,
            copy_engines=copy_arch.copy_engines,
        ),
    )
    b1_multi_dev = GpuDevice(default_gpu_device_config(full_peer_arch), full_peer_arch)
    # Saturate unrelated copy-engine and HBM lanes with 256 DMA transfers (1,024 events),
    # then run the identical scale-up peer-store workload on the same crossbar.
    for idx in range(256):
        b1_multi_dev.copy_engine_service("ce0").estimate(
            CopyTransfer(
                transfer_id=f"bg-{idx}",
                direction=CopyDirection.HOST_TO_DEVICE,
                bytes=16_384,
                source="host:pinned",
                destination="gpu:0:hbm",
            )
        )
    b1_multi_dev.sm_scheduler_model().estimate(peer_launch_64)
    invariants_all_hold &= _verify_crossbar_invariants(b1_multi_dev.crossbar)
    multi_peer_wait = {s.lane_id: s for s in b1_multi_dev.crossbar.lane_summaries()}[
        PEER_STORE_LANE
    ].total_lane_wait_cycles

    # Also verify concurrent HBM + peer-store with wide (8, 8) issue budget (0 issue contention):
    # peer-store lane wait stays identical to isolated peer-store!
    wide_mm_arch = MIXED_STUDY.architecture(
        scheduler_count_per_sm=8,
        load_store_issue_width_per_sm=8,
    )
    wide_iso_dev = GpuDevice(default_gpu_device_config(wide_mm_arch), wide_mm_arch)
    wide_iso_dev.sm_scheduler_model().estimate(MIXED_STUDY.egress_launch())
    wide_iso_peer_wait = {
        s.lane_id: s for s in wide_iso_dev.crossbar.lane_summaries()
    }[PEER_STORE_LANE].total_lane_wait_cycles

    wide_co_dev = GpuDevice(default_gpu_device_config(wide_mm_arch), wide_mm_arch)
    wide_co_dev.sm_scheduler_model().estimate_concurrent(
        (
            GpuTask(
                task_id="mem",
                kind=GpuTaskKind.MEMORY,
                launch=MIXED_STUDY.memory_launch(),
            ),
            GpuTask(
                task_id="net",
                kind=GpuTaskKind.NETWORK,
                launch=MIXED_STUDY.egress_launch(),
            ),
        )
    )
    invariants_all_hold &= _verify_crossbar_invariants(wide_co_dev.crossbar)
    wide_co_peer_wait = {
        s.lane_id: s for s in wide_co_dev.crossbar.lane_summaries()
    }[PEER_STORE_LANE].total_lane_wait_cycles

    # Contrast: two concurrent tasks targeting the SAME HBM destination strictly increase HBM wait
    wide_hbm_iso_dev = GpuDevice(default_gpu_device_config(wide_mm_arch), wide_mm_arch)
    wide_hbm_iso_dev.sm_scheduler_model().estimate(MIXED_STUDY.memory_launch())
    hbm_single_wait = {
        s.lane_id: s for s in wide_hbm_iso_dev.crossbar.lane_summaries()
    }[HBM_LANE].total_lane_wait_cycles

    wide_hbm_pair_dev = GpuDevice(default_gpu_device_config(wide_mm_arch), wide_mm_arch)
    wide_hbm_pair_dev.sm_scheduler_model().estimate_concurrent(
        (
            GpuTask(
                task_id="mem-a",
                kind=GpuTaskKind.MEMORY,
                launch=MIXED_STUDY.memory_launch(),
            ),
            GpuTask(
                task_id="mem-b",
                kind=GpuTaskKind.MEMORY,
                launch=MIXED_STUDY.memory_launch(),
            ),
        )
    )
    invariants_all_hold &= _verify_crossbar_invariants(wide_hbm_pair_dev.crossbar)
    hbm_double_wait = {
        s.lane_id: s for s in wide_hbm_pair_dev.crossbar.lane_summaries()
    }[HBM_LANE].total_lane_wait_cycles

    b1_passed = (
        iso_peer_wait == multi_peer_wait
        and wide_iso_peer_wait == wide_co_peer_wait
        and hbm_double_wait > 2 * hbm_single_wait
    )

    # B2: ring warp concurrency 1 -> 4 -> 8 reduces makespan while increasing scale-up lane wait
    b2_rows: dict[str, dict[str, int]] = {}
    for warps in (1, 4, 8):
        w_dev = GpuDevice(default_gpu_device_config(ring_arch), ring_arch)
        w_launch = nccl_ring_allreduce_launch(
            payload_bytes=65_536,
            world_size=2,
            channels=2,
            chunk_bytes=64,
            warps_per_channel=warps,
        )
        w_est = w_dev.sm_scheduler_model().estimate(w_launch)
        invariants_all_hold &= _verify_crossbar_invariants(w_dev.crossbar)
        w_peer = {s.lane_id: s for s in w_dev.crossbar.lane_summaries()}[
            PEER_STORE_LANE
        ]
        b2_rows[str(warps)] = {
            "duration_cycles": w_est.duration_cycles,
            "peak_fifo_depth": w_peer.peak_fifo_depth,
            "total_lane_wait_cycles": w_peer.total_lane_wait_cycles,
        }
    b2_passed = (
        b2_rows["1"]["duration_cycles"]
        > b2_rows["4"]["duration_cycles"]
        > b2_rows["8"]["duration_cycles"]
        and b2_rows["1"]["total_lane_wait_cycles"]
        < b2_rows["4"]["total_lane_wait_cycles"]
        < b2_rows["8"]["total_lane_wait_cycles"]
        and b2_rows["1"]["peak_fifo_depth"] < b2_rows["8"]["peak_fifo_depth"]
    )

    # B3: peer ceiling halving ladder 16 -> 8 -> 4 strictly increases scale-up lane wait
    b3_waits: dict[str, list[int]] = {}
    b3_passed = True
    for chunk_bytes in (64, 128):
        waits: list[int] = []
        for bpc in (16.0, 8.0, 4.0):
            ceilings = None if bpc == 16.0 else {"nvlink-peer-store": bpc}
            c_dev = _device_with_ceilings(peer_base_arch, ceilings=ceilings)
            c_dev.sm_scheduler_model().estimate(
                PORTS_STUDY.TASK_MIX.egress_launch(
                    warps=8, per_warp=4, chunk_bytes=chunk_bytes
                )
            )
            waits.append(
                {s.lane_id: s for s in c_dev.crossbar.lane_summaries()}[
                    PEER_STORE_LANE
                ].total_lane_wait_cycles
            )
        b3_waits[str(chunk_bytes)] = waits
        if not (waits[0] < waits[1] < waits[2]):
            b3_passed = False

    # B4: directional host ceiling override widens H2D hop-2 with 0 D2H crossbar drift
    base_host_dev = PORTS_STUDY.host_device(ingress_ceiling=None)
    over_host_dev = PORTS_STUDY.host_device(ingress_ceiling=16.0)
    base_h2d_ps = PORTS_STUDY.dma_jct_ps(base_host_dev, byte_count=4_096, to_device=True)
    over_h2d_ps = PORTS_STUDY.dma_jct_ps(over_host_dev, byte_count=4_096, to_device=True)
    base_h2d_comp = base_host_dev.crossbar.events()[-1].completion_cycle
    over_h2d_comp = over_host_dev.crossbar.events()[-1].completion_cycle

    base_d2h_dev = PORTS_STUDY.host_device(ingress_ceiling=None)
    over_d2h_dev = PORTS_STUDY.host_device(ingress_ceiling=16.0)
    base_d2h_ps = PORTS_STUDY.dma_jct_ps(base_d2h_dev, byte_count=4_096, to_device=False)
    over_d2h_ps = PORTS_STUDY.dma_jct_ps(over_d2h_dev, byte_count=4_096, to_device=False)
    base_d2h_tuples = [
        (ev.lane_id, ev.phase.value, ev.cycle, ev.completion_cycle)
        for ev in base_d2h_dev.crossbar.events()
    ]
    over_d2h_tuples = [
        (ev.lane_id, ev.phase.value, ev.cycle, ev.completion_cycle)
        for ev in over_d2h_dev.crossbar.events()
    ]
    b4_passed = (
        base_h2d_comp == 84
        and over_h2d_comp == 276
        and base_h2d_ps == 84_000
        and over_h2d_ps == 276_000
        and base_d2h_ps == over_d2h_ps == 84_000
        and base_d2h_tuples == over_d2h_tuples
    )

    # B5: concurrent task-order flip reverses cycle-0 lane push and shifts G1 makespan 329 vs 328
    g1_arch = MIXED_STUDY.architecture(
        scheduler_count_per_sm=4,
        load_store_issue_width_per_sm=4,
    )
    mem_task = GpuTask(
        task_id="memory",
        kind=GpuTaskKind.MEMORY,
        launch=MIXED_STUDY.memory_launch(),
    )
    net_task = GpuTask(
        task_id="network",
        kind=GpuTaskKind.NETWORK,
        launch=MIXED_STUDY.egress_launch(),
    )
    mf_dev = GpuDevice(default_gpu_device_config(g1_arch), g1_arch)
    mf_est = mf_dev.sm_scheduler_model().estimate_concurrent((mem_task, net_task))
    invariants_all_hold &= _verify_crossbar_invariants(mf_dev.crossbar)
    mf_c0_hbm = sum(
        1
        for ev in mf_dev.crossbar.events()
        if ev.phase is XpuCrossbarEventPhase.PUSH
        and ev.cycle == 0
        and ev.lane_id == HBM_LANE
    )
    mf_c0_peer = sum(
        1
        for ev in mf_dev.crossbar.events()
        if ev.phase is XpuCrossbarEventPhase.PUSH
        and ev.cycle == 0
        and ev.lane_id == PEER_STORE_LANE
    )

    nf_dev = GpuDevice(default_gpu_device_config(g1_arch), g1_arch)
    nf_est = nf_dev.sm_scheduler_model().estimate_concurrent((net_task, mem_task))
    invariants_all_hold &= _verify_crossbar_invariants(nf_dev.crossbar)
    nf_c0_hbm = sum(
        1
        for ev in nf_dev.crossbar.events()
        if ev.phase is XpuCrossbarEventPhase.PUSH
        and ev.cycle == 0
        and ev.lane_id == HBM_LANE
    )
    nf_c0_peer = sum(
        1
        for ev in nf_dev.crossbar.events()
        if ev.phase is XpuCrossbarEventPhase.PUSH
        and ev.cycle == 0
        and ev.lane_id == PEER_STORE_LANE
    )
    b5_passed = (
        mf_est.duration_cycles == oracles["g1_concurrent_pair_cycles"]["memory_first"]
        and nf_est.duration_cycles
        == oracles["g1_concurrent_pair_cycles"]["network_first"]
        and mf_c0_hbm == 8
        and mf_c0_peer == 0
        and nf_c0_hbm == 0
        and nf_c0_peer == 8
    )

    # B6: quiet counter mode (record_events=False) matches recorded totals with 0 events
    quiet_ring_dev = _device_with_ceilings(
        ring_arch,
        crossbar=XpuCrossbarConfig(enabled=True, record_events=False),
    )
    quiet_ring_est = quiet_ring_dev.sm_scheduler_model().estimate(ring_launch_w8)
    b6_passed = (
        quiet_ring_est.duration_cycles == e1_est.duration_cycles
        and quiet_ring_dev.crossbar.events() == ()
        and quiet_ring_dev.crossbar.lane_summaries()
        == e1_dev.crossbar.lane_summaries()
    )

    # Finalize G4 after every active replay check
    g4_passed = invariants_all_hold

    # --- Refusal Controls R01..R10 ---
    ep_sched = XpuSubsystemEndpoint(
        kind=XpuSubsystemKind.HARDWARE_SCHEDULER, instance_id="sm_scheduler"
    )
    ep_hbm = XpuSubsystemEndpoint(kind=XpuSubsystemKind.HBM, instance_id="hbm0")
    ep_unreg = XpuSubsystemEndpoint(
        kind=XpuSubsystemKind.COPY_ENGINE, instance_id="ce_absent"
    )

    r01_ok, r01_msg = _expect_error(
        lambda: XpuCrossbarConfig(version=99),
        (ValueError,),
        "not supported",
    )
    r02_ok, r02_msg = _expect_error(
        lambda: XpuStreamingCrossbar(
            device_id="self-loop-test",
            endpoints=(ep_hbm,),
            lanes=((ep_hbm, ep_hbm),),
            default_clock_hz=1_000_000_000,
        ),
        (ValueError,),
        "self-loop",
    )
    r03_unreg_ok, _ = _expect_error(
        lambda: XpuStreamingCrossbar(
            device_id="unreg-ep-test",
            endpoints=(ep_sched, ep_hbm),
            lanes=((ep_sched, ep_unreg),),
            default_clock_hz=1_000_000_000,
        ),
        (ValueError,),
        "unregistered subsystem endpoint",
    )
    cb_mini = XpuStreamingCrossbar(
        device_id="mini",
        endpoints=(ep_sched, ep_hbm),
        lanes=((ep_sched, ep_hbm),),
        default_clock_hz=1_000_000_000,
    )
    r03_lane_ok, r03_msg = _expect_error(
        lambda: cb_mini.lane("hardware_scheduler:sm_scheduler->copy_engine:ce0"),
        (KeyError,),
        "declares no lane",
    )

    r04_empty_ok, _ = _expect_error(
        lambda: cb_mini.consume(HBM_LANE, cycle=0),
        (ValueError,),
        "empty crossbar lane",
    )
    sample_hbm = XpuHbmAccessDescriptor(
        descriptor_id="h0",
        task_id="t0",
        sm_id=0,
        block_id=0,
        warp_id=0,
        opcode="LDG",
        requested_bytes=64,
        transacted_bytes=64,
    )
    cb_mini.push(HBM_LANE, sample_hbm, cycle=10)
    r04_acausal_ok, r04_msg = _expect_error(
        lambda: cb_mini.consume(HBM_LANE, cycle=9),
        (ValueError,),
        "acausal",
    )
    r09_ok, r09_msg = _expect_error(
        lambda: cb_mini.push(
            HBM_LANE,
            replace(sample_hbm, descriptor_id="h1"),
            cycle=5,
        ),
        (ValueError,),
        "regresses",
    )
    cb_mini.consume(HBM_LANE, cycle=10)

    r05_ok, r05_msg = _expect_error(
        lambda: disabled_dev.crossbar.push(HBM_LANE, sample_hbm, cycle=0),
        (ValueError,),
        "disabled",
    )
    r06_cfg_ok, r06_msg = _expect_error(
        lambda: XpuCrossbarConfig.from_mapping(
            {"enabled": True, "bandwidth_bytes_per_cycle": 64.0}
        ),
        (ValueError,),
        "calibration or timing",
    )
    r06_kw_ok, _ = _expect_error(
        lambda: XpuCrossbarConfig(latency_cycles=10),  # type: ignore[call-arg]
        (TypeError,),
    )
    r07_mask_ok, _ = _expect_error(
        lambda: XpuResourceVectorDescriptor(
            descriptor_id="rv-bad-len",
            subject_key="op0",
            epoch_index=0,
            registry_sha256="a" * 64,
            device_kind_id="nvidia-a100",
            values=(1, 2),
            known_mask=(True,),
        ),
        (ValueError,),
        "known_mask length",
    )
    r07_neg_ok, _ = _expect_error(
        lambda: XpuResourceVectorDescriptor(
            descriptor_id="rv-neg",
            subject_key="op0",
            epoch_index=0,
            registry_sha256="a" * 64,
            device_kind_id="nvidia-a100",
            values=(-1,),
            known_mask=(True,),
        ),
        (ValueError,),
        "non-negative integer",
    )
    r07_unk_ok, r07_msg = _expect_error(
        lambda: XpuResourceVectorDescriptor(
            descriptor_id="rv-unk-nonzero",
            subject_key="op0",
            epoch_index=0,
            registry_sha256="a" * 64,
            device_kind_id="nvidia-a100",
            values=(0, 7),
            known_mask=(True, False),
        ),
        (ValueError,),
        "canonical 0 placeholder",
    )
    r08_ok, r08_msg = _expect_error(
        lambda: XpuResourceVectorDescriptor(
            descriptor_id="rv-bad-sha",
            subject_key="op0",
            epoch_index=0,
            registry_sha256="NOT_A_SHA256",
            device_kind_id="nvidia-a100",
            values=(1,),
            known_mask=(True,),
        ),
        (ValueError,),
        "64-character lowercase hexadecimal",
    )
    bad_ev_dict = cb_mini.events()[0].to_dict()
    bad_ev_dict["schema"] = "simllm-xpu-crossbar-event-v99"
    r10_schema_ok, r10_msg = _expect_error(
        lambda: xpu_crossbar_event_from_json(json.dumps(bad_ev_dict)),
        (ValueError,),
        "schema",
    )
    bad_ev_neg = cb_mini.events()[0].to_dict()
    bad_ev_neg["cycle"] = -1
    r10_neg_ok, _ = _expect_error(
        lambda: xpu_crossbar_event_from_json(json.dumps(bad_ev_neg)),
        (ValueError,),
        "non-negative integer",
    )

    status_rc, status_out = _git_output("status", "--porcelain")
    g6_passed = status_rc == 0 and (allow_dirty or status_out.strip() == b"")

    fatal_guards = [
        {
            "id": "G1_expectations_sha256_and_freeze_ancestry_verified",
            "observed": {
                "ancestor_rc": anc_rc,
                "expectations_sha256": actual_exp_sha,
            },
            "passed": g1_passed,
        },
        {
            "id": "G2_default_composed_device_preserves_architecture_identity_and_all_accepted_studies",
            "observed": {
                "active_baseline_crossbar_events": active_baseline_events,
                "gpu_device_ports_rc": ports_rc,
                "identity_ok": identity_ok,
                "mixed_makespan_equal": mm_equal,
            },
            "passed": g2_passed,
        },
        {
            "id": "G3_zero_cycle_and_zero_ps_timing_neutrality_across_all_crossbar_modes",
            "observed": {
                "copy_modes_equal": len(copy_durations_by_mode),
                "ring_duration_across_modes": list(ring_durations[0]),
            },
            "passed": g3_passed,
        },
        {
            "id": "G4_per_lane_fifo_push_consume_bijection_and_causal_timestamps_hold",
            "observed": {"all_active_replays_verified": g4_passed},
            "passed": g4_passed,
        },
        {
            "id": "G5_disabled_crossbar_is_not_applicable_emits_zero_events_and_rejects_requests",
            "observed": {
                "disabled_jct_ps": disabled_jct,
                "disabled_lane_rejected": dis_lane_rej,
            },
            "passed": g5_passed,
        },
        {
            "id": "G6_clean_worktree_and_no_writes_outside_output_dir",
            "observed": {
                "allow_dirty": allow_dirty,
                "git_status_clean": status_out.strip() == b"",
            },
            "passed": g6_passed,
        },
    ]

    exact_oracles = [
        {
            "id": "E1_nccl_ring_dual_lane_descriptor_byte_and_cycle_conservation_exact",
            "observed": e1_observed,
            "passed": e1_passed,
        },
        {
            "id": "E2_sm_peer_store_crossbar_cycles_and_terminal_completion_exact",
            "observed": e2_observed,
            "passed": e2_passed,
        },
        {
            "id": "E3_copy_engine_two_hop_crossbar_routing_and_runtime_jct_exact",
            "observed": {
                "hops": e3_hops,
                "runtime_host_jct_ps": e3_runtime_jcts,
            },
            "passed": e3_passed,
        },
        {
            "id": "E4_accepted_nvidia_csv_baselines_reproduce_byte_for_byte_with_active_crossbar",
            "observed": {
                "active_crossbar_events_emitted": active_baseline_events,
                "sha256": active_digests,
            },
            "passed": e4_passed,
        },
        {
            "id": "E5_rnic_submission_producer_crossbar_descriptor_inventory_exact",
            "observed": e5_observed,
            "passed": e5_passed,
        },
        {
            "id": "E6_typed_resource_vector_descriptor_transport_and_json_roundtrip_exact",
            "observed": {
                "descriptors_transported": rv_count,
                "events_emitted": len(rv_dev.crossbar.events()),
            },
            "passed": e6_passed,
        },
    ]

    behavioral_instances = [
        {
            "id": "B1_point_to_point_lanes_exhibit_zero_cross_lane_interference_unlike_shared_destination",
            "observed": {
                "hbm_double_task_wait_cycles": hbm_double_wait,
                "hbm_single_task_wait_cycles": hbm_single_wait,
                "isolated_peer_wait_cycles": iso_peer_wait,
                "peer_wait_after_256_dma_transfers": multi_peer_wait,
                "wide_co_scheduled_peer_wait_cycles": wide_co_peer_wait,
                "wide_isolated_peer_wait_cycles": wide_iso_peer_wait,
            },
            "passed": b1_passed,
        },
        {
            "id": "B2_ring_warp_concurrency_reduces_makespan_while_increasing_scale_up_lane_queue_wait",
            "observed": b2_rows,
            "passed": b2_passed,
        },
        {
            "id": "B3_peer_ceiling_halving_ladder_strictly_increases_scale_up_lane_wait_cycles",
            "observed": b3_waits,
            "passed": b3_passed,
        },
        {
            "id": "B4_directional_host_ceiling_override_widens_h2d_hop_with_zero_d2h_crossbar_drift",
            "observed": {
                "base_d2h_jct_ps": base_d2h_ps,
                "base_h2d_completion_cycle": base_h2d_comp,
                "d2h_crossbar_events_identical": base_d2h_tuples == over_d2h_tuples,
                "over_d2h_jct_ps": over_d2h_ps,
                "over_h2d_completion_cycle": over_h2d_comp,
            },
            "passed": b4_passed,
        },
        {
            "id": "B5_concurrent_task_order_flip_reverses_cycle0_lane_push_and_shifts_g1_makespan_by_1_cycle",
            "observed": {
                "memory_first_c0_hbm_pushes": mf_c0_hbm,
                "memory_first_c0_peer_pushes": mf_c0_peer,
                "memory_first_cycles": mf_est.duration_cycles,
                "network_first_c0_hbm_pushes": nf_c0_hbm,
                "network_first_c0_peer_pushes": nf_c0_peer,
                "network_first_cycles": nf_est.duration_cycles,
            },
            "passed": b5_passed,
        },
        {
            "id": "B6_quiet_counter_mode_matches_recorded_lane_totals_with_zero_retained_events",
            "observed": {
                "quiet_events_retained": len(quiet_ring_dev.crossbar.events()),
                "recorded_events_retained": len(e1_dev.crossbar.events()),
                "summaries_equal": (
                    quiet_ring_dev.crossbar.lane_summaries()
                    == e1_dev.crossbar.lane_summaries()
                ),
            },
            "passed": b6_passed,
        },
    ]

    refusal_controls = [
        {
            "diagnostic": r01_msg,
            "id": "R01_unsupported_crossbar_config_version_rejected",
            "passed": r01_ok,
        },
        {
            "diagnostic": r02_msg,
            "id": "R02_self_loop_single_endpoint_lane_rejected",
            "passed": r02_ok,
        },
        {
            "diagnostic": r03_msg,
            "id": "R03_undeclared_lane_or_unregistered_subsystem_endpoint_rejected",
            "passed": r03_unreg_ok and r03_lane_ok,
        },
        {
            "diagnostic": r04_msg,
            "id": "R04_empty_lane_pop_or_acausal_consume_cycle_rejected",
            "passed": r04_empty_ok and r04_acausal_ok,
        },
        {
            "diagnostic": r05_msg,
            "id": "R05_disabled_crossbar_rejects_lane_push_and_capability_requests",
            "passed": r05_ok,
        },
        {
            "diagnostic": r06_msg,
            "id": "R06_calibration_or_rate_fields_on_crossbar_rejected",
            "passed": r06_cfg_ok and r06_kw_ok,
        },
        {
            "diagnostic": r07_msg,
            "id": "R07_malformed_resource_vector_known_mask_or_negative_demand_rejected",
            "passed": r07_mask_ok and r07_neg_ok and r07_unk_ok,
        },
        {
            "diagnostic": r08_msg,
            "id": "R08_invalid_resource_vector_registry_sha256_rejected",
            "passed": r08_ok,
        },
        {
            "diagnostic": r09_msg,
            "id": "R09_non_monotonic_intra_lane_push_cycle_rejected",
            "passed": r09_ok,
        },
        {
            "diagnostic": r10_msg,
            "id": "R10_malformed_crossbar_event_json_schema_or_negative_field_rejected",
            "passed": r10_schema_ok and r10_neg_ok,
        },
    ]

    _, head_out = _git_output("rev-parse", "HEAD")
    run_commit = head_out.decode("utf-8").strip()
    void = not all(item["passed"] for item in fatal_guards)
    all_scored_pass = (
        not void
        and all(item["passed"] for item in exact_oracles)
        and all(item["passed"] for item in behavioral_instances)
        and all(item["passed"] for item in refusal_controls)
    )
    verdict = "VOID" if void else ("PASS" if all_scored_pass else "FAIL")

    payload: dict[str, Any] = {
        "calibration_claim": False,
        "exact_oracles": exact_oracles,
        "expectations_freeze_commit": EXPECTATIONS_FREEZE_COMMIT,
        "expectations_sha256": actual_exp_sha,
        "fatal_guards": fatal_guards,
        "prospective_behavioral_instances": behavioral_instances,
        "refusal_controls": refusal_controls,
        "ring_dual_lane_summaries": [
            asdict(s) for s in e1_dev.crossbar.lane_summaries()
        ],
        "run_commit": run_commit,
        "schema": "simllm-study-results-v1",
        "study_id": "xpu_streaming_crossbar_v1",
        "summary": {
            "exact_oracles_passed": (
                f"{sum(x['passed'] for x in exact_oracles)}/{len(exact_oracles)}"
            ),
            "fatal_guards_held": (
                f"{sum(x['passed'] for x in fatal_guards)}/{len(fatal_guards)}"
            ),
            "prospective_behavioral_passed": (
                f"{sum(x['passed'] for x in behavioral_instances)}/{len(behavioral_instances)}"
            ),
            "refusal_controls_passed": (
                f"{sum(x['passed'] for x in refusal_controls)}/{len(refusal_controls)}"
            ),
        },
        "tasks": ["COMP-49"],
        "verdict": verdict,
        "void": void,
    }
    (resolved_out / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        "--out",
        dest="output_dir",
        type=Path,
        required=True,
        help="External output directory outside the repository checkout.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow dirty worktree during unit-test invocation only.",
    )
    args = parser.parse_args(argv)
    payload = evaluate_study(args.output_dir, allow_dirty=args.allow_dirty)
    print(
        f"VERDICT: {payload['verdict']} | "
        f"guards={payload['summary']['fatal_guards_held']} | "
        f"exact={payload['summary']['exact_oracles_passed']} | "
        f"behavioral={payload['summary']['prospective_behavioral_passed']} | "
        f"refusals={payload['summary']['refusal_controls_passed']}"
    )
    return 0 if payload["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
