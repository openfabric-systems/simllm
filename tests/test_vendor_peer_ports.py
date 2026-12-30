"""Regression locks for COMP-35 vendor peer-port instantiation (xGMI/RCCL and UALink)."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from simllm.compute import (
    UALINK_1_0_DATA_GTPS,
    UALINK_1_0_SIGNALING_GTPS,
    CopyDirection,
    GpuCollectiveProducer,
    GpuDevice,
    GpuDeviceConfig,
    GpuPortApplicability,
    GpuPortCapability,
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
    vendor_peer_gpu_device_config,
)

ROOT = Path(__file__).resolve().parents[1]
STUDY_PATH = ROOT / "examples" / "vendor_peer_ports_v1" / "run_study.py"
SPEC = importlib.util.spec_from_file_location("vendor_peer_ports_v1_study", STUDY_PATH)
assert SPEC is not None and SPEC.loader is not None
study = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = study
SPEC.loader.exec_module(study)


def test_gpu_port_report_schema_stays_locked_at_21_fields():
    assert len(GpuPortReport.__dataclass_fields__) == 21
    arch = study.PORTS_STUDY.TASK_MIX.architecture()
    dev = GpuDevice(default_gpu_device_config(arch), arch)
    assert dev.architecture is arch
    assert dev.collective_producer is GpuCollectiveProducer.NCCL
    assert len(dev.port_reports()) == len(dev.vendor_port_reports())


def test_declared_xgmi_and_ualink_unidirectional_payload_ceilings():
    xgmi = study.build_xgmi_tier_ceilings()
    assert xgmi["mi250x_gcd"].bytes_per_cycle == pytest.approx(200.0)
    assert xgmi["mi300x"].bytes_per_cycle == pytest.approx(448.0)
    assert xgmi["mi355x"].bytes_per_cycle == pytest.approx(537.6)

    ualink = study.build_ualink_width_ceilings()
    assert UALINK_1_0_DATA_GTPS == 200.0
    assert UALINK_1_0_SIGNALING_GTPS == 212.5
    assert ualink["ualink_x1"].bytes_per_cycle == pytest.approx(25.0)
    assert ualink["ualink_x2"].bytes_per_cycle == pytest.approx(50.0)
    assert ualink["ualink_x4"].bytes_per_cycle == pytest.approx(100.0)
    assert ualink["ualink_8x4_pod"].bytes_per_cycle == pytest.approx(800.0)


def test_xgmi_and_ualink_instantiate_on_nvlink_free_base_and_order_cycles():
    base = study.nvlink_free_peer_store_architecture()
    assert base.calibration.nvlink is None

    xgmi = study.build_xgmi_tier_ceilings()
    cyc_250 = study.vendor_peer_store_cycles(
        protocol=GpuPortProtocol.XGMI,
        collective_producer=GpuCollectiveProducer.RCCL,
        ceiling=xgmi["mi250x_gcd"],
        chunk_bytes=4_096,
    )
    cyc_300 = study.vendor_peer_store_cycles(
        protocol=GpuPortProtocol.XGMI,
        collective_producer=GpuCollectiveProducer.RCCL,
        ceiling=xgmi["mi300x"],
        chunk_bytes=4_096,
    )
    cyc_355 = study.vendor_peer_store_cycles(
        protocol=GpuPortProtocol.XGMI,
        collective_producer=GpuCollectiveProducer.RCCL,
        ceiling=xgmi["mi355x"],
        chunk_bytes=4_096,
    )
    assert cyc_250 > cyc_300 > cyc_355

    ualink = study.build_ualink_width_ceilings()
    u_cycles = [
        study.vendor_peer_store_cycles(
            protocol=GpuPortProtocol.UALINK,
            collective_producer=GpuCollectiveProducer.NCCL,
            ceiling=ualink[k],
            chunk_bytes=4_096,
        )
        for k in ("ualink_x1", "ualink_x2", "ualink_x4", "ualink_8x4_pod")
    ]
    assert u_cycles[0] > u_cycles[1] > u_cycles[2] > u_cycles[3]


def test_vendor_peer_port_never_borrows_underlying_nvlink_profile():
    base_none = study.nvlink_free_peer_store_architecture()
    base_fast = replace(
        base_none,
        calibration=replace(
            base_none.calibration,
            nvlink=NvlinkProfile(latency_cycles=5, bandwidth_bytes_per_cycle=900.0),
        ),
    )
    ceiling = study.build_xgmi_tier_ceilings()["mi300x"]
    assert study.vendor_peer_store_cycles(
        protocol=GpuPortProtocol.XGMI,
        collective_producer=GpuCollectiveProducer.RCCL,
        ceiling=ceiling,
        chunk_bytes=4_096,
        base_architecture=base_none,
    ) == study.vendor_peer_store_cycles(
        protocol=GpuPortProtocol.XGMI,
        collective_producer=GpuCollectiveProducer.RCCL,
        ceiling=ceiling,
        chunk_bytes=4_096,
        base_architecture=base_fast,
    )


def test_vendor_p2p_copy_override_preserves_host_pcie_dma_isolation():
    arch = study.host_and_p2p_architecture()
    xgmi = study.build_xgmi_tier_ceilings()
    dev = GpuDevice(
        vendor_peer_gpu_device_config(
            arch,
            peer_protocol=GpuPortProtocol.XGMI,
            collective_producer=GpuCollectiveProducer.RCCL,
            peer_copy_ceiling=replace(
                xgmi["mi300x"], peer_store_latency_cycles=None
            ),
            include_peer_store=False,
        ),
        arch,
    )
    assert (
        study.runtime_dma_jct_ps(
            dev, byte_count=4_096, direction=CopyDirection.HOST_TO_DEVICE
        )
        == 84_000
    )
    assert (
        study.runtime_dma_jct_ps(
            dev, byte_count=16_384, direction=CopyDirection.DEVICE_TO_HOST
        )
        == 276_000
    )


def test_disabled_vendor_ports_stay_inert_and_reject_capability_requests():
    arch = study.host_and_p2p_architecture()
    dev = GpuDevice(
        GpuDeviceConfig(
            device_id="disabled-ualink",
            collective_producer=GpuCollectiveProducer.NCCL,
            ports=(
                GpuPortConfig(
                    port_id="ualink-disabled",
                    protocol=GpuPortProtocol.UALINK,
                    role=GpuPortRole.PEER_LINK,
                    direction=GpuPortDirection.EGRESS,
                    enabled=False,
                    capabilities=(GpuPortCapability.PEER_STORE_EGRESS,),
                ),
            ),
        ),
        arch,
    )
    assert dev.architecture is arch
    assert dev.port("ualink-disabled").applicability is GpuPortApplicability.NOT_APPLICABLE
    with pytest.raises(ValueError, match="is disabled"):
        dev.require_capability("ualink-disabled", GpuPortCapability.PEER_STORE_EGRESS)


def test_vendor_fail_closed_refusal_controls():
    xgmi = study.build_xgmi_tier_ceilings()["mi300x"]
    ualink = study.build_ualink_width_ceilings()["ualink_x4"]
    base = study.nvlink_free_peer_store_architecture()

    with pytest.raises(ValueError, match="COMP-35"):
        GpuPortConfig(
            port_id="xgmi-missing",
            protocol=GpuPortProtocol.XGMI,
            role=GpuPortRole.PEER_LINK,
            direction=GpuPortDirection.EGRESS,
            capabilities=(GpuPortCapability.PEER_STORE_EGRESS,),
        )
    with pytest.raises(ValueError, match="COMP-35"):
        GpuPortConfig(
            port_id="ualink-missing",
            protocol=GpuPortProtocol.UALINK,
            role=GpuPortRole.PEER_LINK,
            direction=GpuPortDirection.EGRESS,
            capabilities=(GpuPortCapability.PEER_STORE_EGRESS,),
        )
    with pytest.raises(ValueError, match="bidirectional"):
        declared_xgmi_ceiling(
            signaling_gbps_per_lane=32.0,
            lanes_per_link=16,
            peer_links=7,
            clock_hz=study.CLOCK_1GHZ,
            source="trap",
            validity_window=study.XGMI_VALIDITY_WINDOW,
            relative_uncertainty=0.25,
            created=study.DECLARED_CREATED,
            directions=2,
        )
    with pytest.raises(ValueError, match="212.5"):
        declared_ualink_ceiling(
            data_rate_gtps_per_lane=212.5,
            lanes=4,
            clock_hz=study.CLOCK_1GHZ,
            source="trap",
            validity_window=study.UALINK_VALIDITY_WINDOW,
            relative_uncertainty=0.30,
            created=study.DECLARED_CREATED,
        )
    with pytest.raises(ValueError, match="first_party_measured"):
        declared_xgmi_ceiling(
            signaling_gbps_per_lane=32.0,
            lanes_per_link=16,
            peer_links=7,
            clock_hz=study.CLOCK_1GHZ,
            source="measured-trap",
            validity_window=study.XGMI_VALIDITY_WINDOW,
            relative_uncertainty=0.05,
            created=study.DECLARED_CREATED,
            provenance=GpuPortCeilingProvenance.FIRST_PARTY_MEASURED,
        )
    with pytest.raises(ValueError, match="validity_window"):
        GpuPortConfig(
            port_id="ualink-no-window",
            protocol=GpuPortProtocol.UALINK,
            role=GpuPortRole.PEER_LINK,
            direction=GpuPortDirection.EGRESS,
            capabilities=(
                GpuPortCapability.PEER_STORE_EGRESS,
                GpuPortCapability.CEILING_OVERRIDE,
            ),
            declared_ceiling=replace(ualink, validity_window=""),
        )
    with pytest.raises(ValueError, match="RCCL"):
        vendor_peer_gpu_device_config(
            base,
            peer_protocol=GpuPortProtocol.XGMI,
            collective_producer=GpuCollectiveProducer.NCCL,
            peer_store_ceiling=xgmi,
        )
    with pytest.raises(ValueError, match="RCCL"):
        replace(
            default_gpu_device_config(study.PORTS_STUDY.TASK_MIX.architecture()),
            collective_producer=GpuCollectiveProducer.RCCL,
        )
    with pytest.raises(ValueError, match="collective_producer"):
        GpuDeviceConfig(
            device_id="ualink-missing-producer",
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
                    declared_ceiling=ualink,
                ),
            ),
        )
    with pytest.raises(ValueError, match="no base peer-store profile"):
        GpuDevice(
            vendor_peer_gpu_device_config(
                base,
                peer_protocol=GpuPortProtocol.XGMI,
                collective_producer=GpuCollectiveProducer.RCCL,
                peer_store_ceiling=replace(xgmi, peer_store_latency_cycles=None),
            ),
            base,
        )
