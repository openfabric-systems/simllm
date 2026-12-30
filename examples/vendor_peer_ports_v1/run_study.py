"""Run the COMP-35 vendor peer-port instantiation study (`vendor_peer_ports_v1`).

Evaluates AMD xGMI/RCCL and UALink 1.0 peer-port instantiation behind the
`simllm.compute.gpu_device` port composition boundary against the frozen
expectations in `examples/vendor_peer_ports_v1/expectations.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from simllm.compute import (
    CopyDirection,
    CopyDirectionProfile,
    GpuArchitectureProfile,
    GpuCollectiveProducer,
    GpuDevice,
    GpuDeviceConfig,
    GpuPortApplicability,
    GpuPortCapability,
    GpuPortCeiling,
    GpuPortCeilingProvenance,
    GpuPortConfig,
    GpuPortDirection,
    GpuPortProtocol,
    GpuPortReport,
    GpuPortRole,
    NvlinkProfile,
    declared_ualink_ceiling,
    declared_xgmi_ceiling,
    default_gpu_device_config,
    nccl_ring_allreduce_launch,
    vendor_peer_gpu_device_config,
)
from simllm.core import (
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    DmaWork,
    ExecutionGraph,
    ExecutionOperation,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
EXPECTATIONS_FREEZE_COMMIT = "4b5140289a684f00c04549247edb88faaed5dbd8"
EXPECTED_FROZEN_SHA256 = (
    "3f8314d3bd4a779d134b31dbb183cdba1f1641b78fd56dcdf5996cae24ae2360"
)

CLOCK_1GHZ = 1_000_000_000
PEER_STORE_LATENCY_CYCLES = 200
DECLARED_CREATED = "2026-12-30"
XGMI_VALIDITY_WINDOW = (
    "AMD CDNA2/CDNA3/CDNA4 unidirectional xGMI 16-lane peer-link nameplate ceiling; "
    "no first-party silicon calibration claimed (COMP-35)"
)
UALINK_VALIDITY_WINDOW = (
    "UALink 200G 1.0 unidirectional 200.0 GT/s payload data-rate ceiling "
    "(excluding 212.5 GT/s layer-1/FEC signalling overhead); no silicon claim (COMP-35)"
)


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
    "comp35_gpu_device_ports_v1",
    "examples/gpu_device_ports_v1/run_study.py",
)


def _git_output(*args: str) -> tuple[int, bytes]:
    proc = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    return proc.returncode, proc.stdout


def nvlink_free_peer_store_architecture(*, sm_count: int = 1) -> GpuArchitectureProfile:
    base = PORTS_STUDY.TASK_MIX.architecture(sm_count=sm_count)
    return replace(base, calibration=replace(base.calibration, nvlink=None))


def host_and_p2p_architecture() -> GpuArchitectureProfile:
    base = PORTS_STUDY.host_architecture()
    engine = base.copy_engines[0]
    p2p_engine = replace(
        engine,
        direction_profiles=(
            *engine.direction_profiles,
            CopyDirectionProfile(
                direction=CopyDirection.PEER_TO_PEER,
                setup_cycles=PORTS_STUDY.HOST_SETUP_CYCLES,
                bandwidth_bytes_per_cycle=PORTS_STUDY.HOST_BYTES_PER_CYCLE,
            ),
        ),
    )
    return replace(
        base,
        calibration=replace(
            base.calibration,
            nvlink=None,
            copy_engines=(p2p_engine,),
        ),
    )


def build_xgmi_tier_ceilings(
    *,
    clock_hz: int = CLOCK_1GHZ,
    relative_uncertainty: float = 0.25,
    peer_store_latency_cycles: int | None = PEER_STORE_LATENCY_CYCLES,
) -> dict[str, GpuPortCeiling]:
    tiers = (
        ("mi250x_gcd", 25.0, 16, 4),
        ("mi300x", 32.0, 16, 7),
        ("mi355x", 38.4, 16, 7),
    )
    out: dict[str, GpuPortCeiling] = {}
    for tier_id, gbps, lanes, links in tiers:
        out[tier_id] = declared_xgmi_ceiling(
            signaling_gbps_per_lane=gbps,
            lanes_per_link=lanes,
            peer_links=links,
            clock_hz=clock_hz,
            source=f"AMD {tier_id} unidirectional xGMI nameplate declaration",
            reference="docs/papers/amd-gpu-fabric.md",
            validity_window=XGMI_VALIDITY_WINDOW,
            relative_uncertainty=relative_uncertainty,
            created=DECLARED_CREATED,
            peer_store_latency_cycles=peer_store_latency_cycles,
        )
    return out


def build_ualink_width_ceilings(
    *,
    clock_hz: int = CLOCK_1GHZ,
    relative_uncertainty: float = 0.30,
    peer_store_latency_cycles: int | None = PEER_STORE_LATENCY_CYCLES,
) -> dict[str, GpuPortCeiling]:
    widths = (
        ("ualink_x1", 1),
        ("ualink_x2", 2),
        ("ualink_x4", 4),
        ("ualink_8x4_pod", 32),
    )
    out: dict[str, GpuPortCeiling] = {}
    for width_id, lanes in widths:
        out[width_id] = declared_ualink_ceiling(
            data_rate_gtps_per_lane=200.0,
            lanes=lanes,
            clock_hz=clock_hz,
            source=f"UALink 200G 1.0 {width_id} unidirectional payload ceiling",
            reference="docs/design/packet-device-model.md",
            validity_window=UALINK_VALIDITY_WINDOW,
            relative_uncertainty=relative_uncertainty,
            created=DECLARED_CREATED,
            peer_store_latency_cycles=peer_store_latency_cycles,
        )
    return out


def _custom_vendor_ceiling(
    *,
    bytes_per_cycle: float,
    protocol: GpuPortProtocol,
    relative_uncertainty: float = 0.25,
    peer_store_latency_cycles: int | None = PEER_STORE_LATENCY_CYCLES,
    clock_hz: int = CLOCK_1GHZ,
    provenance: GpuPortCeilingProvenance = GpuPortCeilingProvenance.MODEL_CONFIGURATION,
    reference: str = "",
) -> GpuPortCeiling:
    window = (
        XGMI_VALIDITY_WINDOW
        if protocol is GpuPortProtocol.XGMI
        else UALINK_VALIDITY_WINDOW
    )
    return GpuPortCeiling(
        bytes_per_cycle=bytes_per_cycle,
        clock_hz=clock_hz,
        provenance=provenance,
        source=f"vendor_peer_ports_v1 {protocol.value} study ceiling",
        reference=reference,
        relative_uncertainty=relative_uncertainty,
        created=DECLARED_CREATED,
        validity_window=window,
        peer_store_latency_cycles=peer_store_latency_cycles,
    )


def vendor_peer_store_cycles(
    *,
    protocol: GpuPortProtocol,
    collective_producer: GpuCollectiveProducer,
    ceiling: GpuPortCeiling,
    chunk_bytes: int,
    base_architecture: GpuArchitectureProfile | None = None,
) -> int:
    arch = (
        nvlink_free_peer_store_architecture()
        if base_architecture is None
        else base_architecture
    )
    cfg = vendor_peer_gpu_device_config(
        arch,
        peer_protocol=protocol,
        collective_producer=collective_producer,
        peer_store_ceiling=ceiling,
    )
    device = GpuDevice(cfg, arch)
    launch = PORTS_STUDY.TASK_MIX.egress_launch(
        warps=8,
        per_warp=4,
        chunk_bytes=chunk_bytes,
    )
    return device.sm_scheduler_model().estimate(launch).duration_cycles


def vendor_ring_cycles(
    *,
    protocol: GpuPortProtocol,
    collective_producer: GpuCollectiveProducer,
    bytes_per_cycle: float,
) -> int:
    arch = nvlink_free_peer_store_architecture(sm_count=2)
    ceiling = _custom_vendor_ceiling(
        bytes_per_cycle=bytes_per_cycle,
        protocol=protocol,
        relative_uncertainty=0.25,
    )
    cfg = vendor_peer_gpu_device_config(
        arch,
        peer_protocol=protocol,
        collective_producer=collective_producer,
        peer_store_ceiling=ceiling,
    )
    device = GpuDevice(cfg, arch)
    launch = nccl_ring_allreduce_launch(
        payload_bytes=65_536,
        world_size=2,
        channels=2,
        chunk_bytes=64,
        warps_per_channel=8,
    )
    return device.sm_scheduler_model().estimate(launch).duration_cycles


def runtime_dma_jct_ps(
    device: GpuDevice,
    *,
    byte_count: int,
    direction: CopyDirection,
) -> int:
    profile = CoarseDeviceProfile(
        launch_service_ps=0,
        completion_delivery_ps=0,
        copy_engines=(device.copy_engine_service(PORTS_STUDY.HOST_ENGINE_ID),),
    )
    if direction is CopyDirection.HOST_TO_DEVICE:
        source, destination, label = "host:pinned", "gpu:0:hbm", "h2d"
    elif direction is CopyDirection.DEVICE_TO_HOST:
        source, destination, label = "gpu:0:hbm", "host:pinned", "d2h"
    elif direction is CopyDirection.PEER_TO_PEER:
        source, destination, label = "gpu:0:hbm", "gpu:1:hbm", "p2p"
    else:
        raise ValueError(f"unsupported DMA direction {direction!r}")
    graph = ExecutionGraph(
        f"vendor-peer-ports-{label}-{byte_count}",
        0,
        0,
        (
            ExecutionOperation(
                "copy",
                0,
                "cuda:0:copy",
                DmaWork(f"{label}-{byte_count}", source, destination, byte_count),
            ),
        ),
    )
    result = CoarseDeviceRuntime(profile).execute(graph)
    return result.completed_at_ps - graph.released_at_ps


def _expect_value_error(
    action: Callable[[], object],
    *substrings: str,
) -> tuple[bool, str]:
    try:
        action()
    except ValueError as exc:
        msg = str(exc)
        ok = all(sub in msg for sub in substrings)
        return ok, msg
    except (TypeError, KeyError, AssertionError, RuntimeError) as exc:
        return False, f"unexpected {type(exc).__name__}: {exc}"
    return False, "no ValueError raised"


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

    # --- Fatal Guards G1..G6 ---
    anc_rc, _ = _git_output(
        "merge-base", "--is-ancestor", EXPECTATIONS_FREEZE_COMMIT, "HEAD"
    )
    show_rc, frozen_exp_bytes = _git_output(
        "show",
        f"{EXPECTATIONS_FREEZE_COMMIT}:examples/vendor_peer_ports_v1/expectations.json",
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
    port_reports_header = (
        (ports_check_dir / "port_reports.csv")
        .read_text(encoding="utf-8")
        .splitlines()[0]
        .split(",")
    )
    expected_report_fields = list(GpuPortReport.__dataclass_fields__.keys())
    frozen_baselines: dict[str, str] = expectations["frozen_nvidia_baselines"]
    baseline_checks: dict[str, bool] = {}
    for rel_path, expected_sha in frozen_baselines.items():
        baseline_checks[rel_path] = (
            _sha256_lf_file(REPO_ROOT / rel_path) == expected_sha
        )
    mm_equal = PORTS_STUDY._mixed_makespan_record(
        composed=True
    ) == PORTS_STUDY._mixed_makespan_record(composed=False)
    g2_passed = (
        ports_rc == 0
        and ports_summary.get("void") is False
        and ports_summary.get("scored_passed") == ports_summary.get("scored_instances")
        and port_reports_header == expected_report_fields
        and len(expected_report_fields) == 21
        and all(baseline_checks.values())
        and mm_equal
    )

    nvidia_arches = (
        PORTS_STUDY.TASK_MIX.architecture(),
        PORTS_STUDY.SERVICE_MODEL.architecture(),
        PORTS_STUDY.MIXED_MAKESPAN.architecture(),
        PORTS_STUDY.host_architecture(),
    )
    g3_passed = True
    for arch in nvidia_arches:
        dev = GpuDevice(default_gpu_device_config(arch), arch)
        if dev.architecture is not arch:
            g3_passed = False
        if dev.collective_producer is not GpuCollectiveProducer.NCCL:
            g3_passed = False

    xgmi_ceilings = build_xgmi_tier_ceilings()
    ualink_ceilings = build_ualink_width_ceilings()
    nvlink_free_arch = nvlink_free_peer_store_architecture()
    assert nvlink_free_arch.calibration.nvlink is None

    xgmi_dev = GpuDevice(
        vendor_peer_gpu_device_config(
            nvlink_free_arch,
            peer_protocol=GpuPortProtocol.XGMI,
            collective_producer=GpuCollectiveProducer.RCCL,
            peer_store_ceiling=xgmi_ceilings["mi300x"],
        ),
        nvlink_free_arch,
    )
    ualink_nccl_dev = GpuDevice(
        vendor_peer_gpu_device_config(
            nvlink_free_arch,
            peer_protocol=GpuPortProtocol.UALINK,
            collective_producer=GpuCollectiveProducer.NCCL,
            peer_store_ceiling=ualink_ceilings["ualink_x4"],
        ),
        nvlink_free_arch,
    )
    ualink_rccl_dev = GpuDevice(
        vendor_peer_gpu_device_config(
            nvlink_free_arch,
            peer_protocol=GpuPortProtocol.UALINK,
            collective_producer=GpuCollectiveProducer.RCCL,
            peer_store_ceiling=ualink_ceilings["ualink_x4"],
        ),
        nvlink_free_arch,
    )
    g4_passed = all(
        dev.architecture is not nvlink_free_arch
        and dev.architecture.calibration.nvlink is not None
        and "rescoped by simllm-gpu-device-v1"
        in dev.architecture.calibration.provenance.source
        and "+" in dev.architecture.profile_id
        and len(dev.vendor_port_reports()) == 1
        and bool(dev.vendor_port_reports()[0].ceiling_validity_window)
        for dev in (xgmi_dev, ualink_nccl_dev, ualink_rccl_dev)
    )

    host_p2p_arch = host_and_p2p_architecture()
    disabled_xgmi_dev = GpuDevice(
        GpuDeviceConfig(
            device_id="disabled-xgmi",
            collective_producer=GpuCollectiveProducer.RCCL,
            ports=(
                GpuPortConfig(
                    port_id="xgmi-peer-disabled",
                    protocol=GpuPortProtocol.XGMI,
                    role=GpuPortRole.PEER_LINK,
                    direction=GpuPortDirection.EGRESS,
                    enabled=False,
                    capabilities=(GpuPortCapability.PEER_STORE_EGRESS,),
                ),
            ),
        ),
        host_p2p_arch,
    )
    disabled_ualink_dev = GpuDevice(
        GpuDeviceConfig(
            device_id="disabled-ualink",
            collective_producer=GpuCollectiveProducer.NCCL,
            ports=(
                GpuPortConfig(
                    port_id="ualink-peer-disabled",
                    protocol=GpuPortProtocol.UALINK,
                    role=GpuPortRole.PEER_LINK,
                    direction=GpuPortDirection.EGRESS,
                    enabled=False,
                    capabilities=(GpuPortCapability.PEER_STORE_EGRESS,),
                ),
            ),
        ),
        host_p2p_arch,
    )
    dis_xgmi_rej, _ = _expect_value_error(
        lambda: disabled_xgmi_dev.require_capability(
            "xgmi-peer-disabled", GpuPortCapability.PEER_STORE_EGRESS
        ),
        "xgmi-peer-disabled",
        "disabled",
    )
    dis_ualink_rej, _ = _expect_value_error(
        lambda: disabled_ualink_dev.require_capability(
            "ualink-peer-disabled", GpuPortCapability.PEER_STORE_EGRESS
        ),
        "ualink-peer-disabled",
        "disabled",
    )
    g5_passed = (
        disabled_xgmi_dev.architecture is host_p2p_arch
        and disabled_ualink_dev.architecture is host_p2p_arch
        and disabled_xgmi_dev.port("xgmi-peer-disabled").applicability
        is GpuPortApplicability.NOT_APPLICABLE
        and disabled_xgmi_dev.port("xgmi-peer-disabled").ceiling is None
        and disabled_ualink_dev.port("ualink-peer-disabled").applicability
        is GpuPortApplicability.NOT_APPLICABLE
        and disabled_ualink_dev.port("ualink-peer-disabled").ceiling is None
        and runtime_dma_jct_ps(
            disabled_xgmi_dev,
            byte_count=4_096,
            direction=CopyDirection.HOST_TO_DEVICE,
        )
        == 84_000
        and dis_xgmi_rej
        and dis_ualink_rej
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
            "id": "G2_gpu_device_ports_v1_and_nvidia_baselines_reproduce_byte_for_byte",
            "observed": {
                "baseline_checks": baseline_checks,
                "gpu_device_ports_rc": ports_rc,
                "mixed_makespan_equal": mm_equal,
                "port_report_field_count": len(port_reports_header),
            },
            "passed": g2_passed,
        },
        {
            "id": "G3_default_nvidia_device_preserves_architecture_object_identity_and_nccl",
            "observed": {"architectures_checked": len(nvidia_arches)},
            "passed": g3_passed,
        },
        {
            "id": "G4_xgmi_rccl_and_ualink_devices_instantiate_on_nvlink_free_architecture",
            "observed": {
                "ualink_nccl_profile_id": ualink_nccl_dev.architecture.profile_id,
                "ualink_rccl_profile_id": ualink_rccl_dev.architecture.profile_id,
                "xgmi_profile_id": xgmi_dev.architecture.profile_id,
            },
            "passed": g4_passed,
        },
        {
            "id": "G5_disabled_vendor_peer_ports_stay_inert_and_reject_capability_requests",
            "observed": {
                "disabled_ualink_rejected": dis_ualink_rej,
                "disabled_xgmi_rejected": dis_xgmi_rej,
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

    # --- Exact Oracles E1..E5 ---
    frozen_ceilings = expectations["vendor_unidirectional_ceilings_1ghz"]
    e1_observed: dict[str, dict[str, float]] = {"xgmi": {}, "ualink": {}}
    e1_passed = True
    for tier_id, ceiling in xgmi_ceilings.items():
        exp_row = frozen_ceilings["xgmi"][tier_id]
        e1_observed["xgmi"][tier_id] = {
            "bytes_per_cycle": ceiling.bytes_per_cycle,
            "bytes_per_second": ceiling.bytes_per_second,
        }
        if not (
            math.isclose(
                ceiling.bytes_per_cycle,
                exp_row["bytes_per_cycle"],
                rel_tol=0.0,
                abs_tol=1e-9,
            )
            and math.isclose(
                ceiling.bytes_per_second,
                exp_row["bytes_per_second"],
                rel_tol=0.0,
                abs_tol=1e-3,
            )
        ):
            e1_passed = False
    for width_id, ceiling in ualink_ceilings.items():
        exp_row = frozen_ceilings["ualink"][width_id]
        e1_observed["ualink"][width_id] = {
            "bytes_per_cycle": ceiling.bytes_per_cycle,
            "bytes_per_second": ceiling.bytes_per_second,
        }
        if not (
            math.isclose(
                ceiling.bytes_per_cycle,
                exp_row["bytes_per_cycle"],
                rel_tol=0.0,
                abs_tol=1e-9,
            )
            and math.isclose(
                ceiling.bytes_per_second,
                exp_row["bytes_per_second"],
                rel_tol=0.0,
                abs_tol=1e-3,
            )
        ):
            e1_passed = False

    frozen_sm_cycles: dict[str, int] = expectations["frozen_peer_replay_oracles"][
        "sm_egress_cycles"
    ]
    e2_observed: dict[str, dict[str, int]] = {"xgmi": {}, "ualink": {}}
    e2_passed = True
    for chunk_bytes in (64, 128):
        for bpc in (16.0, 8.0, 4.0):
            key = f"{chunk_bytes}_{bpc:.1f}"
            expected_cyc = frozen_sm_cycles[key]
            xgmi_cyc = vendor_peer_store_cycles(
                protocol=GpuPortProtocol.XGMI,
                collective_producer=GpuCollectiveProducer.RCCL,
                ceiling=_custom_vendor_ceiling(
                    bytes_per_cycle=bpc,
                    protocol=GpuPortProtocol.XGMI,
                ),
                chunk_bytes=chunk_bytes,
            )
            ualink_cyc = vendor_peer_store_cycles(
                protocol=GpuPortProtocol.UALINK,
                collective_producer=GpuCollectiveProducer.NCCL,
                ceiling=_custom_vendor_ceiling(
                    bytes_per_cycle=bpc,
                    protocol=GpuPortProtocol.UALINK,
                ),
                chunk_bytes=chunk_bytes,
            )
            e2_observed["xgmi"][key] = xgmi_cyc
            e2_observed["ualink"][key] = ualink_cyc
            if xgmi_cyc != expected_cyc or ualink_cyc != expected_cyc:
                e2_passed = False

    frozen_host_iso: dict[str, int] = expectations["frozen_peer_replay_oracles"][
        "host_isolation_jct_ps"
    ]
    e3_observed: dict[str, dict[str, int]] = {}
    e3_passed = True
    all_vendor_p2p_cases: list[
        tuple[str, GpuPortProtocol, GpuCollectiveProducer, GpuPortCeiling]
    ] = [
        (f"xgmi_{k}", GpuPortProtocol.XGMI, GpuCollectiveProducer.RCCL, c)
        for k, c in xgmi_ceilings.items()
    ] + [
        (f"ualink_{k}", GpuPortProtocol.UALINK, GpuCollectiveProducer.NCCL, c)
        for k, c in ualink_ceilings.items()
    ]
    for label, proto, producer, p2p_ceiling in all_vendor_p2p_cases:
        dev = GpuDevice(
            vendor_peer_gpu_device_config(
                host_p2p_arch,
                peer_protocol=proto,
                collective_producer=producer,
                peer_copy_ceiling=replace(
                    p2p_ceiling,
                    peer_store_latency_cycles=None,
                ),
                include_peer_store=False,
            ),
            host_p2p_arch,
        )
        row_obs: dict[str, int] = {}
        for size_str, expected_ps in frozen_host_iso.items():
            byte_count = int(size_str)
            h2d_ps = runtime_dma_jct_ps(
                dev, byte_count=byte_count, direction=CopyDirection.HOST_TO_DEVICE
            )
            d2h_ps = runtime_dma_jct_ps(
                dev, byte_count=byte_count, direction=CopyDirection.DEVICE_TO_HOST
            )
            row_obs[f"h2d_{byte_count}"] = h2d_ps
            row_obs[f"d2h_{byte_count}"] = d2h_ps
            if h2d_ps != expected_ps or d2h_ps != expected_ps:
                e3_passed = False
        e3_observed[label] = row_obs

    repro_dir = resolved_out / "nvidia_repro"
    repro_tm = repro_dir / "gpu_task_mix"
    repro_sm = repro_dir / "gpu_service_model"
    repro_tm.mkdir(parents=True, exist_ok=True)
    repro_sm.mkdir(parents=True, exist_ok=True)
    tm_rc, _ = PORTS_STUDY._run_task_mix(repro_tm, ceilings=None)
    PORTS_STUDY._run_service_model(repro_sm / "results.csv")
    repro_digests = {
        "examples/gpu_service_model/results.csv": _sha256_lf_file(
            repro_sm / "results.csv"
        ),
        "examples/gpu_task_mix/diagnostics.csv": _sha256_lf_file(
            repro_tm / "diagnostics.csv"
        ),
        "examples/gpu_task_mix/nccl_convergence.csv": _sha256_lf_file(
            repro_tm / "nccl_convergence.csv"
        ),
        "examples/gpu_task_mix/results.csv": _sha256_lf_file(repro_tm / "results.csv"),
    }
    e4_passed = tm_rc == 0 and repro_digests == frozen_baselines

    measured_base = replace(
        nvlink_free_arch,
        calibration=replace(
            nvlink_free_arch.calibration,
            relative_uncertainty=0.02,
            provenance=replace(
                nvlink_free_arch.calibration.provenance,
                created="2020-01-01",
                references=("base-reference",),
            ),
        ),
    )
    xgmi_prop_dev = GpuDevice(
        vendor_peer_gpu_device_config(
            measured_base,
            peer_protocol=GpuPortProtocol.XGMI,
            collective_producer=GpuCollectiveProducer.RCCL,
            peer_store_ceiling=xgmi_ceilings["mi300x"],
        ),
        measured_base,
    )
    ualink_prop_dev = GpuDevice(
        vendor_peer_gpu_device_config(
            measured_base,
            peer_protocol=GpuPortProtocol.UALINK,
            collective_producer=GpuCollectiveProducer.NCCL,
            peer_store_ceiling=ualink_ceilings["ualink_x4"],
        ),
        measured_base,
    )
    e5_passed = (
        xgmi_prop_dev.architecture.calibration.relative_uncertainty == 0.25
        and xgmi_prop_dev.architecture.calibration.provenance.created
        == DECLARED_CREATED
        and xgmi_prop_dev.architecture.calibration.provenance.references
        == ("base-reference", "docs/papers/amd-gpu-fabric.md")
        and ualink_prop_dev.architecture.calibration.relative_uncertainty == 0.30
        and ualink_prop_dev.architecture.calibration.provenance.created
        == DECLARED_CREATED
        and ualink_prop_dev.architecture.calibration.provenance.references
        == ("base-reference", "docs/design/packet-device-model.md")
        and measured_base.calibration.relative_uncertainty == 0.02
        and measured_base.calibration.provenance.created == "2020-01-01"
        and measured_base.calibration.provenance.references == ("base-reference",)
    )

    exact_oracles = [
        {
            "id": "E1_declared_xgmi_and_ualink_unidirectional_payload_ceilings_exact",
            "observed": e1_observed,
            "passed": e1_passed,
        },
        {
            "id": "E2_sm_peer_store_replay_cycles_on_nvlink_free_base_architecture_exact",
            "observed": e2_observed,
            "passed": e2_passed,
        },
        {
            "id": "E3_host_pcie_dma_direction_isolation_under_vendor_p2p_override_exact",
            "observed": e3_observed,
            "passed": e3_passed,
        },
        {
            "id": "E4_accepted_nvidia_task_mix_and_service_model_artifacts_byte_identical",
            "observed": repro_digests,
            "passed": e4_passed,
        },
        {
            "id": "E5_rescoped_uncertainty_created_and_reference_propagation_exact",
            "observed": {
                "ualink_references": list(
                    ualink_prop_dev.architecture.calibration.provenance.references
                ),
                "ualink_uncertainty": (
                    ualink_prop_dev.architecture.calibration.relative_uncertainty
                ),
                "xgmi_references": list(
                    xgmi_prop_dev.architecture.calibration.provenance.references
                ),
                "xgmi_uncertainty": (
                    xgmi_prop_dev.architecture.calibration.relative_uncertainty
                ),
            },
            "passed": e5_passed,
        },
    ]

    # --- Prospective Behavioral Instances B1..B6 ---
    xgmi_store_ladder = {
        tier_id: vendor_peer_store_cycles(
            protocol=GpuPortProtocol.XGMI,
            collective_producer=GpuCollectiveProducer.RCCL,
            ceiling=xgmi_ceilings[tier_id],
            chunk_bytes=4_096,
        )
        for tier_id in ("mi250x_gcd", "mi300x", "mi355x")
    }
    b1_passed = (
        xgmi_store_ladder["mi250x_gcd"]
        > xgmi_store_ladder["mi300x"]
        > xgmi_store_ladder["mi355x"]
    )

    ualink_store_ladder = {
        width_id: vendor_peer_store_cycles(
            protocol=GpuPortProtocol.UALINK,
            collective_producer=GpuCollectiveProducer.NCCL,
            ceiling=ualink_ceilings[width_id],
            chunk_bytes=4_096,
        )
        for width_id in ("ualink_x1", "ualink_x2", "ualink_x4", "ualink_8x4_pod")
    }
    b2_passed = (
        ualink_store_ladder["ualink_x1"]
        > ualink_store_ladder["ualink_x2"]
        > ualink_store_ladder["ualink_x4"]
        > ualink_store_ladder["ualink_8x4_pod"]
    )

    p2p_dma_jcts: dict[str, dict[str, list[int]]] = {"xgmi": {}, "ualink": {}}
    b3_passed = e3_passed
    for payload in (65_536, 262_144):
        xgmi_jcts: list[int] = []
        for tier_id in ("mi250x_gcd", "mi300x", "mi355x"):
            dev = GpuDevice(
                vendor_peer_gpu_device_config(
                    host_p2p_arch,
                    peer_protocol=GpuPortProtocol.XGMI,
                    collective_producer=GpuCollectiveProducer.RCCL,
                    peer_copy_ceiling=replace(
                        xgmi_ceilings[tier_id], peer_store_latency_cycles=None
                    ),
                    include_peer_store=False,
                ),
                host_p2p_arch,
            )
            xgmi_jcts.append(
                runtime_dma_jct_ps(
                    dev, byte_count=payload, direction=CopyDirection.PEER_TO_PEER
                )
            )
        p2p_dma_jcts["xgmi"][str(payload)] = xgmi_jcts
        if not (xgmi_jcts[0] > xgmi_jcts[1] > xgmi_jcts[2]):
            b3_passed = False

        ualink_jcts: list[int] = []
        for width_id in ("ualink_x1", "ualink_x2", "ualink_x4", "ualink_8x4_pod"):
            dev = GpuDevice(
                vendor_peer_gpu_device_config(
                    host_p2p_arch,
                    peer_protocol=GpuPortProtocol.UALINK,
                    collective_producer=GpuCollectiveProducer.NCCL,
                    peer_copy_ceiling=replace(
                        ualink_ceilings[width_id], peer_store_latency_cycles=None
                    ),
                    include_peer_store=False,
                ),
                host_p2p_arch,
            )
            ualink_jcts.append(
                runtime_dma_jct_ps(
                    dev, byte_count=payload, direction=CopyDirection.PEER_TO_PEER
                )
            )
        p2p_dma_jcts["ualink"][str(payload)] = ualink_jcts
        if not (ualink_jcts[0] > ualink_jcts[1] > ualink_jcts[2] > ualink_jcts[3]):
            b3_passed = False

    ring_low, ring_high = expectations["frozen_peer_replay_oracles"][
        "ring_halved_band_cycles_8bpc"
    ]
    ring_baseline = expectations["frozen_peer_replay_oracles"][
        "ring_baseline_cycles_16bpc"
    ]
    xgmi_ring_8bpc = vendor_ring_cycles(
        protocol=GpuPortProtocol.XGMI,
        collective_producer=GpuCollectiveProducer.RCCL,
        bytes_per_cycle=8.0,
    )
    ualink_ring_8bpc = vendor_ring_cycles(
        protocol=GpuPortProtocol.UALINK,
        collective_producer=GpuCollectiveProducer.NCCL,
        bytes_per_cycle=8.0,
    )
    b4_passed = (
        ring_low <= xgmi_ring_8bpc <= ring_high
        and ring_low <= ualink_ring_8bpc <= ring_high
        and xgmi_ring_8bpc == ualink_ring_8bpc
        and xgmi_ring_8bpc > ring_baseline
    )

    arch_fast_nvlink = replace(
        nvlink_free_arch,
        calibration=replace(
            nvlink_free_arch.calibration,
            nvlink=NvlinkProfile(latency_cycles=5, bandwidth_bytes_per_cycle=900.0),
        ),
    )
    xgmi_on_none = vendor_peer_store_cycles(
        protocol=GpuPortProtocol.XGMI,
        collective_producer=GpuCollectiveProducer.RCCL,
        ceiling=xgmi_ceilings["mi300x"],
        chunk_bytes=4_096,
        base_architecture=nvlink_free_arch,
    )
    xgmi_on_fast = vendor_peer_store_cycles(
        protocol=GpuPortProtocol.XGMI,
        collective_producer=GpuCollectiveProducer.RCCL,
        ceiling=xgmi_ceilings["mi300x"],
        chunk_bytes=4_096,
        base_architecture=arch_fast_nvlink,
    )
    ualink_on_none = vendor_peer_store_cycles(
        protocol=GpuPortProtocol.UALINK,
        collective_producer=GpuCollectiveProducer.NCCL,
        ceiling=ualink_ceilings["ualink_x4"],
        chunk_bytes=4_096,
        base_architecture=nvlink_free_arch,
    )
    ualink_on_fast = vendor_peer_store_cycles(
        protocol=GpuPortProtocol.UALINK,
        collective_producer=GpuCollectiveProducer.NCCL,
        ceiling=ualink_ceilings["ualink_x4"],
        chunk_bytes=4_096,
        base_architecture=arch_fast_nvlink,
    )
    fast_control_dev = GpuDevice(
        default_gpu_device_config(arch_fast_nvlink),
        arch_fast_nvlink,
    )
    fast_nvlink_cycles = (
        fast_control_dev.sm_scheduler_model()
        .estimate(
            PORTS_STUDY.TASK_MIX.egress_launch(warps=8, per_warp=4, chunk_bytes=4_096)
        )
        .duration_cycles
    )
    b5_passed = (
        xgmi_on_none == xgmi_on_fast
        and ualink_on_none == ualink_on_fast
        and xgmi_on_fast > fast_nvlink_cycles
        and ualink_on_fast > fast_nvlink_cycles
    )

    nvlink_default_dev = GpuDevice(
        default_gpu_device_config(PORTS_STUDY.TASK_MIX.architecture()),
        PORTS_STUDY.TASK_MIX.architecture(),
    )
    binding_tuples = [
        (
            nvlink_default_dev.vendor_port_reports()[0].protocol,
            nvlink_default_dev.vendor_port_reports()[0].collective_producer,
        ),
        (
            xgmi_dev.vendor_port_reports()[0].protocol,
            xgmi_dev.vendor_port_reports()[0].collective_producer,
        ),
        (
            ualink_nccl_dev.vendor_port_reports()[0].protocol,
            ualink_nccl_dev.vendor_port_reports()[0].collective_producer,
        ),
        (
            ualink_rccl_dev.vendor_port_reports()[0].protocol,
            ualink_rccl_dev.vendor_port_reports()[0].collective_producer,
        ),
    ]
    b6_passed = binding_tuples == [
        ("nvlink", "nccl"),
        ("xgmi", "rccl"),
        ("ualink", "nccl"),
        ("ualink", "rccl"),
    ] and len(set(binding_tuples)) == 4

    behavioral_instances = [
        {
            "id": "B1_amd_cdna_xgmi_tier_ladder_strictly_reduces_peer_store_cycles",
            "observed": xgmi_store_ladder,
            "passed": b1_passed,
        },
        {
            "id": "B2_ualink_1_0_lane_width_ladder_strictly_reduces_peer_store_cycles",
            "observed": ualink_store_ladder,
            "passed": b2_passed,
        },
        {
            "id": "B3_vendor_p2p_copy_ceiling_ladder_reduces_dma_jct_with_zero_host_drift",
            "observed": p2p_dma_jcts,
            "passed": b3_passed,
        },
        {
            "id": "B4_halved_xgmi_and_ualink_peer_ceilings_enter_frozen_ring_band",
            "observed": {
                "ring_band": [ring_low, ring_high],
                "ualink_8bpc_cycles": ualink_ring_8bpc,
                "xgmi_8bpc_cycles": xgmi_ring_8bpc,
            },
            "passed": b4_passed,
        },
        {
            "id": "B5_vendor_peer_ports_never_borrow_underlying_nvlink_profile_rate",
            "observed": {
                "fast_nvlink_control_cycles": fast_nvlink_cycles,
                "ualink_on_fast_nvlink": ualink_on_fast,
                "ualink_on_nvlink_none": ualink_on_none,
                "xgmi_on_fast_nvlink": xgmi_on_fast,
                "xgmi_on_nvlink_none": xgmi_on_none,
            },
            "passed": b5_passed,
        },
        {
            "id": "B6_collective_producer_binding_distinguishes_rccl_xgmi_nccl_nvlink_and_ualink",
            "observed": {"bindings": [list(item) for item in binding_tuples]},
            "passed": b6_passed,
        },
    ]

    # --- Refusal Controls R01..R12 ---
    r01_ok, r01_msg = _expect_value_error(
        lambda: GpuPortConfig(
            port_id="xgmi-undeclared",
            protocol=GpuPortProtocol.XGMI,
            role=GpuPortRole.PEER_LINK,
            direction=GpuPortDirection.EGRESS,
            capabilities=(GpuPortCapability.PEER_STORE_EGRESS,),
        ),
        "xgmi-undeclared",
        "xGMI",
        "COMP-35",
    )
    r02_ok, r02_msg = _expect_value_error(
        lambda: GpuPortConfig(
            port_id="ualink-undeclared",
            protocol=GpuPortProtocol.UALINK,
            role=GpuPortRole.PEER_LINK,
            direction=GpuPortDirection.EGRESS,
            capabilities=(GpuPortCapability.PEER_STORE_EGRESS,),
        ),
        "ualink-undeclared",
        "UALink",
        "COMP-35",
    )
    r03_builder_ok, _ = _expect_value_error(
        lambda: declared_xgmi_ceiling(
            signaling_gbps_per_lane=32.0,
            lanes_per_link=16,
            peer_links=7,
            clock_hz=CLOCK_1GHZ,
            source="invalid first-party claim",
            validity_window=XGMI_VALIDITY_WINDOW,
            relative_uncertainty=0.05,
            created=DECLARED_CREATED,
            provenance=GpuPortCeilingProvenance.FIRST_PARTY_MEASURED,
        ),
        "first_party_measured",
        "xGMI",
    )
    r03_port_ok, r03_msg = _expect_value_error(
        lambda: GpuPortConfig(
            port_id="xgmi-measured-claim",
            protocol=GpuPortProtocol.XGMI,
            role=GpuPortRole.PEER_LINK,
            direction=GpuPortDirection.EGRESS,
            capabilities=(
                GpuPortCapability.PEER_STORE_EGRESS,
                GpuPortCapability.CEILING_OVERRIDE,
            ),
            declared_ceiling=_custom_vendor_ceiling(
                bytes_per_cycle=448.0,
                protocol=GpuPortProtocol.XGMI,
                provenance=GpuPortCeilingProvenance.FIRST_PARTY_MEASURED,
            ),
        ),
        "xgmi-measured-claim",
        "first-party measured",
        "xGMI",
    )
    r04_builder_ok, _ = _expect_value_error(
        lambda: declared_ualink_ceiling(
            data_rate_gtps_per_lane=200.0,
            lanes=4,
            clock_hz=CLOCK_1GHZ,
            source="invalid first-party claim",
            validity_window=UALINK_VALIDITY_WINDOW,
            relative_uncertainty=0.05,
            created=DECLARED_CREATED,
            provenance=GpuPortCeilingProvenance.FIRST_PARTY_MEASURED,
        ),
        "first_party_measured",
        "UALink",
    )
    r04_port_ok, r04_msg = _expect_value_error(
        lambda: GpuPortConfig(
            port_id="ualink-measured-claim",
            protocol=GpuPortProtocol.UALINK,
            role=GpuPortRole.PEER_LINK,
            direction=GpuPortDirection.EGRESS,
            capabilities=(
                GpuPortCapability.PEER_STORE_EGRESS,
                GpuPortCapability.CEILING_OVERRIDE,
            ),
            declared_ceiling=_custom_vendor_ceiling(
                bytes_per_cycle=100.0,
                protocol=GpuPortProtocol.UALINK,
                provenance=GpuPortCeilingProvenance.FIRST_PARTY_MEASURED,
            ),
        ),
        "ualink-measured-claim",
        "first-party measured",
        "UALink",
    )
    r05_xgmi_ok, _ = _expect_value_error(
        lambda: GpuPortConfig(
            port_id="xgmi-no-window",
            protocol=GpuPortProtocol.XGMI,
            role=GpuPortRole.PEER_LINK,
            direction=GpuPortDirection.EGRESS,
            capabilities=(
                GpuPortCapability.PEER_STORE_EGRESS,
                GpuPortCapability.CEILING_OVERRIDE,
            ),
            declared_ceiling=replace(xgmi_ceilings["mi300x"], validity_window="   "),
        ),
        "xgmi-no-window",
        "validity_window",
    )
    r05_ualink_ok, r05_msg = _expect_value_error(
        lambda: GpuPortConfig(
            port_id="ualink-no-window",
            protocol=GpuPortProtocol.UALINK,
            role=GpuPortRole.PEER_LINK,
            direction=GpuPortDirection.EGRESS,
            capabilities=(
                GpuPortCapability.PEER_STORE_EGRESS,
                GpuPortCapability.CEILING_OVERRIDE,
            ),
            declared_ceiling=replace(ualink_ceilings["ualink_x4"], validity_window=""),
        ),
        "ualink-no-window",
        "validity_window",
    )
    r06_ok, r06_msg = _expect_value_error(
        lambda: declared_xgmi_ceiling(
            signaling_gbps_per_lane=32.0,
            lanes_per_link=16,
            peer_links=7,
            clock_hz=CLOCK_1GHZ,
            source="AMD bidirectional sum trap",
            validity_window=XGMI_VALIDITY_WINDOW,
            relative_uncertainty=0.25,
            created=DECLARED_CREATED,
            directions=2,
        ),
        "directions",
        "bidirectional",
    )
    r07_ok, r07_msg = _expect_value_error(
        lambda: declared_ualink_ceiling(
            data_rate_gtps_per_lane=212.5,
            lanes=4,
            clock_hz=CLOCK_1GHZ,
            source="UALink raw signalling trap",
            validity_window=UALINK_VALIDITY_WINDOW,
            relative_uncertainty=0.30,
            created=DECLARED_CREATED,
        ),
        "212.5",
        "200.0",
    )
    r08_none_ok, _ = _expect_value_error(
        lambda: GpuDeviceConfig(
            device_id="xgmi-default-producer",
            ports=(
                GpuPortConfig(
                    port_id="xgmi-peer-store",
                    protocol=GpuPortProtocol.XGMI,
                    role=GpuPortRole.PEER_LINK,
                    direction=GpuPortDirection.EGRESS,
                    capabilities=(
                        GpuPortCapability.PEER_STORE_EGRESS,
                        GpuPortCapability.CEILING_OVERRIDE,
                    ),
                    declared_ceiling=xgmi_ceilings["mi300x"],
                ),
            ),
        ),
        "xGMI",
        "RCCL",
    )
    r08_nccl_ok, r08_msg = _expect_value_error(
        lambda: vendor_peer_gpu_device_config(
            nvlink_free_arch,
            peer_protocol=GpuPortProtocol.XGMI,
            collective_producer=GpuCollectiveProducer.NCCL,
            peer_store_ceiling=xgmi_ceilings["mi300x"],
        ),
        "xGMI",
        "RCCL",
    )
    r09_ok, r09_msg = _expect_value_error(
        lambda: replace(
            default_gpu_device_config(PORTS_STUDY.TASK_MIX.architecture()),
            collective_producer=GpuCollectiveProducer.RCCL,
        ),
        "NVLink",
        "RCCL",
    )
    r10_ok, r10_msg = _expect_value_error(
        lambda: GpuDeviceConfig(
            device_id="ualink-no-producer",
            ports=(
                GpuPortConfig(
                    port_id="ualink-peer-store",
                    protocol=GpuPortProtocol.UALINK,
                    role=GpuPortRole.PEER_LINK,
                    direction=GpuPortDirection.EGRESS,
                    capabilities=(
                        GpuPortCapability.PEER_STORE_EGRESS,
                        GpuPortCapability.CEILING_OVERRIDE,
                    ),
                    declared_ceiling=ualink_ceilings["ualink_x4"],
                ),
            ),
        ),
        "UALink",
        "collective_producer",
    )
    r11_xgmi_ok, _ = _expect_value_error(
        lambda: GpuPortConfig(
            port_id="xgmi-on-host",
            protocol=GpuPortProtocol.XGMI,
            role=GpuPortRole.HOST_LINK,
            direction=GpuPortDirection.INGRESS,
            capabilities=(
                GpuPortCapability.COPY_ENGINE_TRANSFER,
                GpuPortCapability.CEILING_OVERRIDE,
            ),
            copy_engine_id=PORTS_STUDY.HOST_ENGINE_ID,
            copy_directions=(CopyDirection.HOST_TO_DEVICE,),
            declared_ceiling=xgmi_ceilings["mi300x"],
        ),
        "host_link",
    )
    r11_ualink_ok, r11_msg = _expect_value_error(
        lambda: GpuPortConfig(
            port_id="ualink-on-host",
            protocol=GpuPortProtocol.UALINK,
            role=GpuPortRole.HOST_LINK,
            direction=GpuPortDirection.INGRESS,
            capabilities=(
                GpuPortCapability.COPY_ENGINE_TRANSFER,
                GpuPortCapability.CEILING_OVERRIDE,
            ),
            copy_engine_id=PORTS_STUDY.HOST_ENGINE_ID,
            copy_directions=(CopyDirection.HOST_TO_DEVICE,),
            declared_ceiling=ualink_ceilings["ualink_x4"],
        ),
        "host_link",
    )
    r12_ok, r12_msg = _expect_value_error(
        lambda: GpuDevice(
            vendor_peer_gpu_device_config(
                replace(
                    nvlink_free_arch,
                    calibration=replace(
                        nvlink_free_arch.calibration, relative_uncertainty=0.05
                    ),
                ),
                peer_protocol=GpuPortProtocol.XGMI,
                collective_producer=GpuCollectiveProducer.RCCL,
                peer_store_ceiling=replace(
                    xgmi_ceilings["mi300x"], relative_uncertainty=0.02
                ),
            ),
            replace(
                nvlink_free_arch,
                calibration=replace(
                    nvlink_free_arch.calibration, relative_uncertainty=0.05
                ),
            ),
        ),
        "strictly wider uncertainty",
    )

    refusal_controls = [
        {
            "diagnostic": r01_msg,
            "id": "R01_undeclared_xgmi_port_fails_closed_naming_port_and_comp35",
            "passed": r01_ok,
        },
        {
            "diagnostic": r02_msg,
            "id": "R02_undeclared_ualink_port_fails_closed_naming_port_and_comp35",
            "passed": r02_ok,
        },
        {
            "diagnostic": r03_msg,
            "id": "R03_xgmi_claiming_first_party_measured_provenance_rejected",
            "passed": r03_builder_ok and r03_port_ok,
        },
        {
            "diagnostic": r04_msg,
            "id": "R04_ualink_claiming_first_party_measured_provenance_rejected",
            "passed": r04_builder_ok and r04_port_ok,
        },
        {
            "diagnostic": r05_msg,
            "id": "R05_vendor_peer_port_without_validity_window_rejected",
            "passed": r05_xgmi_ok and r05_ualink_ok,
        },
        {
            "diagnostic": r06_msg,
            "id": "R06_xgmi_bidirectional_sum_directions_2_trap_rejected",
            "passed": r06_ok,
        },
        {
            "diagnostic": r07_msg,
            "id": "R07_ualink_212_5_gtps_raw_signaling_rate_trap_rejected",
            "passed": r07_ok,
        },
        {
            "diagnostic": r08_msg,
            "id": "R08_xgmi_device_without_rccl_collective_producer_rejected",
            "passed": r08_none_ok and r08_nccl_ok,
        },
        {
            "diagnostic": r09_msg,
            "id": "R09_nvlink_device_claiming_rccl_collective_producer_rejected",
            "passed": r09_ok,
        },
        {
            "diagnostic": r10_msg,
            "id": "R10_ualink_device_omitting_explicit_collective_producer_rejected",
            "passed": r10_ok,
        },
        {
            "diagnostic": r11_msg,
            "id": "R11_xgmi_or_ualink_on_host_link_role_rejected",
            "passed": r11_xgmi_ok and r11_ualink_ok,
        },
        {
            "diagnostic": r12_msg,
            "id": "R12_unmeasured_vendor_ceiling_narrowing_measured_uncertainty_rejected",
            "passed": r12_ok,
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

    vendor_reports = [
        asdict(report)
        for dev in (nvlink_default_dev, xgmi_dev, ualink_nccl_dev, ualink_rccl_dev)
        for report in dev.vendor_port_reports()
    ]
    payload: dict[str, Any] = {
        "calibration_claim": False,
        "exact_oracles": exact_oracles,
        "expectations_freeze_commit": EXPECTATIONS_FREEZE_COMMIT,
        "expectations_sha256": actual_exp_sha,
        "fatal_guards": fatal_guards,
        "prospective_behavioral_instances": behavioral_instances,
        "refusal_controls": refusal_controls,
        "run_commit": run_commit,
        "schema": "simllm-study-results-v1",
        "study_id": "vendor_peer_ports_v1",
        "summary": {
            "exact_oracles_passed": f"{sum(x['passed'] for x in exact_oracles)}/{len(exact_oracles)}",
            "fatal_guards_held": f"{sum(x['passed'] for x in fatal_guards)}/{len(fatal_guards)}",
            "prospective_behavioral_passed": (
                f"{sum(x['passed'] for x in behavioral_instances)}/{len(behavioral_instances)}"
            ),
            "refusal_controls_passed": (
                f"{sum(x['passed'] for x in refusal_controls)}/{len(refusal_controls)}"
            ),
        },
        "tasks": ["COMP-35"],
        "vendor_port_reports": vendor_reports,
        "verdict": verdict,
        "void": void,
    }
    results_path = resolved_out / "results.json"
    results_path.write_text(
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
