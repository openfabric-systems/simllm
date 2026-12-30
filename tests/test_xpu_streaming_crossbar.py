"""Unit locks for COMP-49 xPU point-to-point streaming crossbar (`simllm.compute.crossbar`)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from simllm.compute import (
    XPU_CROSSBAR_EVENT_SCHEMA,
    CopyDirection,
    CopyDirectionProfile,
    CopyTransfer,
    GpuDevice,
    GpuPortCapability,
    GpuPortReport,
    RnicProducerCoupling,
    RnicProducerRequest,
    RnicProducerShape,
    XpuCrossbarApplicability,
    XpuCrossbarConfig,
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


def _load_ports_study():
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "comp49_test_ports_study",
        root / "examples" / "gpu_device_ports_v1" / "run_study.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


PORTS_STUDY = _load_ports_study()


def test_default_device_composes_crossbar_and_preserves_architecture_identity():
    arch = PORTS_STUDY.TASK_MIX.architecture()
    dev = GpuDevice(default_gpu_device_config(arch), arch)

    assert dev.architecture is arch
    assert len(GpuPortReport.__dataclass_fields__) == 21
    assert dev.crossbar.enabled is True
    assert dev.crossbar.applicability is XpuCrossbarApplicability.APPLICABLE
    assert "hardware_scheduler:sm_scheduler->hbm:hbm0" in dev.crossbar.lane_ids
    assert (
        "hardware_scheduler:sm_scheduler->scale_up_port:nvlink-peer-store"
        in dev.crossbar.lane_ids
    )


def test_ring_allreduce_streams_dual_lanes_with_exact_conservation():
    arch = PORTS_STUDY.TASK_MIX.architecture(sm_count=2)
    dev = GpuDevice(default_gpu_device_config(arch), arch)
    launch = nccl_ring_allreduce_launch(
        payload_bytes=65_536,
        world_size=2,
        channels=2,
        chunk_bytes=64,
        warps_per_channel=8,
    )

    est = dev.sm_scheduler_model().estimate(launch)
    assert est.duration_cycles == 4_397

    events = dev.crossbar.events()
    assert len(events) == 4_096
    cycles = [ev.cycle for ev in events]
    assert cycles == sorted(cycles)
    summaries = {s.lane_id: s for s in dev.crossbar.lane_summaries()}
    hbm_lane = summaries["hardware_scheduler:sm_scheduler->hbm:hbm0"]
    peer_lane = summaries[
        "hardware_scheduler:sm_scheduler->scale_up_port:nvlink-peer-store"
    ]
    assert hbm_lane.pushed_descriptors == 1_024
    assert hbm_lane.consumed_descriptors == 1_024
    assert hbm_lane.in_flight_descriptors == 0
    assert hbm_lane.transacted_bytes == 65_536
    assert peer_lane.pushed_descriptors == 1_024
    assert peer_lane.consumed_descriptors == 1_024
    assert peer_lane.in_flight_descriptors == 0
    assert peer_lane.transacted_bytes == 65_536

    roundtrip = xpu_crossbar_event_from_json(xpu_crossbar_event_to_json(events[0]))
    assert roundtrip == events[0]
    assert roundtrip.schema == XPU_CROSSBAR_EVENT_SCHEMA


def test_copy_engine_transfers_stream_two_inter_subsystem_hops():
    base = PORTS_STUDY.host_architecture()
    ce = base.copy_engines[0]
    full_ce = replace(
        ce,
        direction_profiles=(
            *ce.direction_profiles,
            CopyDirectionProfile(
                direction=CopyDirection.DEVICE_TO_DEVICE,
                setup_cycles=20,
                bandwidth_bytes_per_cycle=64.0,
            ),
            CopyDirectionProfile(
                direction=CopyDirection.PEER_TO_PEER,
                setup_cycles=20,
                bandwidth_bytes_per_cycle=64.0,
            ),
        ),
    )
    arch = replace(base, calibration=replace(base.calibration, copy_engines=(full_ce,)))
    dev = GpuDevice(default_gpu_device_config(arch), arch)

    est = dev.copy_engine_service("ce0").estimate(
        CopyTransfer(
            transfer_id="t-h2d",
            direction=CopyDirection.HOST_TO_DEVICE,
            bytes=4_096,
            source="host:pinned",
            destination="gpu:0:hbm",
        )
    )
    assert est.duration_cycles == 84
    events = dev.crossbar.events()
    assert len(events) == 4
    assert [ev.phase for ev in events] == [
        XpuCrossbarEventPhase.PUSH,
        XpuCrossbarEventPhase.CONSUME,
        XpuCrossbarEventPhase.PUSH,
        XpuCrossbarEventPhase.CONSUME,
    ]
    assert events[0].source_subsystem == "pcie_host_port"
    assert events[0].destination_subsystem == "copy_engine"
    assert events[2].source_subsystem == "copy_engine"
    assert events[2].destination_subsystem == "hbm"
    assert events[3].completion_cycle == 84


def test_rnic_producer_coupling_records_exact_hbm_descriptors():
    arch = replace(
        PORTS_STUDY.TASK_MIX.architecture(),
        calibration=replace(
            PORTS_STUDY.TASK_MIX.architecture().calibration,
            pipelines=(
                *PORTS_STUDY.TASK_MIX.architecture().pipelines,
                PORTS_STUDY.PipelineProfile(
                    kind=PORTS_STUDY.PipelineKind.CONTROL,
                    opcodes=("CONTROL",),
                    latency_cycles=1,
                    issue_width_per_sm=4,
                ),
            ),
        ),
    )
    dev = GpuDevice(default_gpu_device_config(arch), arch)
    coupling = RnicProducerCoupling(enabled=True, scheduler=dev.sm_scheduler_model())
    coupling.schedule(
        (
            RnicProducerRequest(
                task_id="gpu-init",
                producer_shape=RnicProducerShape.GPU_INITIATED,
                wqe_count=4,
                baseline_submission_cycle=10,
            ),
        )
    )
    hbm = {s.lane_id: s for s in dev.crossbar.lane_summaries()}[
        "hardware_scheduler:sm_scheduler->hbm:hbm0"
    ]
    assert hbm.pushed_descriptors == 5
    assert hbm.consumed_descriptors == 5


def test_disabled_and_quiet_crossbar_modes_and_refusals():
    arch = PORTS_STUDY.TASK_MIX.architecture()
    quiet_cfg = replace(
        default_gpu_device_config(arch),
        crossbar=XpuCrossbarConfig(enabled=True, record_events=False),
    )
    quiet_dev = GpuDevice(quiet_cfg, quiet_dev_arch := arch)
    launch = PORTS_STUDY.TASK_MIX.egress_launch(warps=8, per_warp=4, chunk_bytes=64)
    est_quiet = quiet_dev.sm_scheduler_model().estimate(launch)
    assert est_quiet.duration_cycles == 328
    assert quiet_dev.crossbar.events() == ()
    peer_sum = {s.lane_id: s for s in quiet_dev.crossbar.lane_summaries()}[
        "hardware_scheduler:sm_scheduler->scale_up_port:nvlink-peer-store"
    ]
    assert peer_sum.pushed_descriptors == 32
    assert peer_sum.consumed_descriptors == 32

    dis_cfg = replace(
        default_gpu_device_config(quiet_dev_arch),
        crossbar=XpuCrossbarConfig(enabled=False),
    )
    dis_dev = GpuDevice(dis_cfg, quiet_dev_arch)
    assert dis_dev.crossbar.applicability is XpuCrossbarApplicability.NOT_APPLICABLE
    assert dis_dev.sm_scheduler_model().estimate(launch).duration_cycles == 328
    assert dis_dev.crossbar.events() == ()
    with pytest.raises(ValueError, match="disabled"):
        dis_dev.crossbar.lane("hardware_scheduler:sm_scheduler->hbm:hbm0")

    with pytest.raises(ValueError, match="not supported"):
        XpuCrossbarConfig(version=99)
    with pytest.raises(ValueError, match="calibration or timing"):
        XpuCrossbarConfig.from_mapping({"bandwidth_bytes_per_cycle": 64.0})

    ep = XpuSubsystemEndpoint(kind=XpuSubsystemKind.HBM, instance_id="hbm0")
    with pytest.raises(ValueError, match="self-loop"):
        XpuStreamingCrossbar(
            device_id="bad",
            endpoints=(ep,),
            lanes=((ep, ep),),
            default_clock_hz=1_000_000_000,
        )

    with pytest.raises(ValueError, match="canonical 0 placeholder"):
        XpuResourceVectorDescriptor(
            descriptor_id="rv0",
            subject_key="op0",
            epoch_index=0,
            registry_sha256="a" * 64,
            device_kind_id="nvidia-a100",
            values=(10, 5),
            known_mask=(True, False),
        )

    valid_rv = XpuResourceVectorDescriptor(
        descriptor_id="rv-ok",
        subject_key="op0",
        epoch_index=0,
        registry_sha256="a" * 64,
        device_kind_id="nvidia-a100",
        values=(10, 0),
        known_mask=(True, False),
    )
    dev_rv = GpuDevice(
        default_gpu_device_config(
            quiet_dev_arch, capabilities=(GpuPortCapability.CEILING_OVERRIDE,)
        ),
        quiet_dev_arch,
    )
    lane_id = "hardware_scheduler:sm_scheduler->hbm:hbm0"
    dev_rv.crossbar.push(lane_id, valid_rv, cycle=10)
    with pytest.raises(ValueError, match="regresses"):
        dev_rv.crossbar.push(
            lane_id,
            XpuHbmAccessDescriptor(
                descriptor_id="h1",
                task_id="t0",
                sm_id=0,
                block_id=0,
                warp_id=0,
                opcode="LDG",
                requested_bytes=64,
                transacted_bytes=64,
            ),
            cycle=5,
        )
    with pytest.raises(ValueError, match="acausal"):
        dev_rv.crossbar.consume(lane_id, cycle=9)
    popped = dev_rv.crossbar.consume(lane_id, cycle=10)
    assert popped == valid_rv
    with pytest.raises(ValueError, match="empty crossbar lane"):
        dev_rv.crossbar.consume(lane_id, cycle=10)
