"""Unit tests for BACK-47 ncclNet plugin ABI seam and device packet emissions."""

from __future__ import annotations

import pytest

from simllm.compute import (
    NCCL_NET_PACKET_EMISSION_SCHEMA,
    NCCL_NET_PLUGIN_SEAM_SCHEMA,
    CopyDirection,
    GpuPortCapability,
    GpuPortConfig,
    GpuPortDirection,
    GpuPortProtocol,
    GpuPortRole,
    NcclEmissionPortTarget,
    NcclNetDevCommMode,
    NcclNetPacketEmission,
    NcclNetPluginLibrary,
    NcclNetPluginSeam,
    NcclRoute,
    NcclStack,
    NcclStackConfig,
    declared_ualink_ceiling,
    nccl_net_packet_emissions_from_json,
    nccl_net_packet_emissions_to_json,
    nccl_stack_events_to_json,
    ncclAllGather,
    ncclAllReduce,
    ncclBroadcast,
    ncclCommInitRank,
    ncclNetRegMr,
    ncclRecv,
    ncclSend,
    validate_nccl_net_packet_emissions,
)
from simllm.core.clock import VirtualClock


def _nic_port(*, mtu_bytes: int = 1024, enabled: bool = True) -> NcclEmissionPortTarget:
    return NcclEmissionPortTarget(
        port_id="rnic-0:roce0",
        device_kind="rnic",
        protocol="roce_v2",
        mtu_bytes=mtu_bytes,
        enabled=enabled,
        wire_header_bytes=64,
    )


def _gpu_port(
    *,
    protocol: str = "nvlink",
    mtu_bytes: int = 1024,
    enabled: bool = True,
) -> NcclEmissionPortTarget:
    return NcclEmissionPortTarget(
        port_id=f"gpu-0:{protocol}0",
        device_kind="gpu",
        protocol=protocol,
        mtu_bytes=mtu_bytes,
        enabled=enabled,
    )


def test_default_off_path_emits_zero_packet_records_and_preserves_events() -> None:
    clock_off = VirtualClock(start_ps=12_500)
    cfg = NcclStackConfig(channel_count=1, chunk_bytes=1024, fifo_slots_per_channel=2)
    stack_off = NcclStack(clock=clock_off, config=cfg)
    comm_off = ncclCommInitRank(stack_off, nranks=4, communicator_id="c0", rank=0)
    res_off = ncclAllReduce(
        comm_off,
        payload_bytes=4096,
        operation_id="ar-0",
        route=NcclRoute.INTER_NODE,
    )
    assert res_off.packet_emissions == ()
    assert stack_off.packet_emissions == ()
    assert clock_off.now_ps == 12_500

    clock_on = VirtualClock(start_ps=12_500)
    stack_on = NcclStack(clock=clock_on, config=cfg)
    seam = NcclNetPluginSeam(nic_port=_nic_port(mtu_bytes=512), gpu_peer_port=_gpu_port())
    comm_on = ncclCommInitRank(
        stack_on,
        nranks=4,
        communicator_id="c0",
        rank=0,
        plugin_seam=seam,
    )
    res_on = ncclAllReduce(
        comm_on,
        payload_bytes=4096,
        operation_id="ar-0",
        route=NcclRoute.INTER_NODE,
    )
    assert clock_on.now_ps == 12_500
    assert len(stack_on.events) == 106
    assert nccl_stack_events_to_json(stack_on.events) == nccl_stack_events_to_json(
        stack_off.events
    )
    assert len(res_on.packet_emissions) == 6
    assert sum(len(item.attempts) for item in res_on.packet_emissions) == 12
    ledgers = validate_nccl_net_packet_emissions(
        stack_on.packet_emissions,
        stack_events=stack_on.events,
    )
    snap = ledgers["rnic-0:roce0"].snapshot(final=True)
    assert snap.delivered_payload_bytes == 6144


def test_inter_node_allreduce_nic_artifacts_devcomm_and_regmr_binding() -> None:
    clock = VirtualClock(start_ps=500)
    cfg = NcclStackConfig(channel_count=2, chunk_bytes=2048, fifo_slots_per_channel=2)
    stack = NcclStack(clock=clock, config=cfg)
    seam = NcclNetPluginSeam(
        plugin_library=NcclNetPluginLibrary.LIBNCCL_NET,
        dev_comm_mode=NcclNetDevCommMode.SEND_AND_RECV_DEV_COMM,
        nic_port=_nic_port(mtu_bytes=1024),
    )
    assert seam.to_json()["schema"] == NCCL_NET_PLUGIN_SEAM_SCHEMA
    assert NcclNetPluginSeam.from_json(seam.to_json()) == seam

    comm = ncclCommInitRank(
        stack,
        nranks=4,
        communicator_id="comm-inter",
        rank=0,
        require_buffer_registration=True,
        plugin_seam=seam,
    )
    ncclNetRegMr(comm, buffer_id="kv-staging", buffer_bytes=16_384, declared_cost_ps=4000)
    result = ncclAllReduce(
        comm,
        payload_bytes=16_384,
        operation_id="ar-inter",
        route=NcclRoute.INTER_NODE,
        buffer_id="kv-staging",
    )
    assert clock.now_ps == 500
    assert len(result.packet_emissions) == 12
    assert sum(len(e.attempts) for e in result.packet_emissions) == 24
    assert sum(e.payload_bytes for e in result.packet_emissions) == 24_576
    descriptors = {
        e.nic_artifacts.descriptor_id
        for e in result.packet_emissions
        if e.nic_artifacts is not None
    }
    assert len(descriptors) == 12
    for emission in result.packet_emissions:
        assert emission.nic_artifacts is not None
        assert emission.gpu_peer_artifacts is None
        assert emission.nic_artifacts.payload_dma_source == "gpu_fifo_device_offload"
        assert emission.nic_artifacts.registered_buffer_id == "kv-staging"
        assert emission.to_json()["schema"] == NCCL_NET_PACKET_EMISSION_SCHEMA
        assert NcclNetPacketEmission.from_json(emission.to_json()) == emission

    wire_json = nccl_net_packet_emissions_to_json(result.packet_emissions)
    assert nccl_net_packet_emissions_from_json(wire_json) == result.packet_emissions
    validate_nccl_net_packet_emissions(
        result.packet_emissions,
        stack_events=stack.events,
    )


def test_intra_node_gpu_peer_store_across_nvlink_xgmi_and_ualink() -> None:
    ualink_gpu_cfg = GpuPortConfig(
        port_id="gpu-0:ualink0",
        protocol=GpuPortProtocol.UALINK,
        role=GpuPortRole.PEER_LINK,
        direction=GpuPortDirection.EGRESS,
        capabilities=(
            GpuPortCapability.PEER_STORE_EGRESS,
            GpuPortCapability.CEILING_OVERRIDE,
        ),
        declared_ceiling=declared_ualink_ceiling(
            data_rate_gtps_per_lane=200.0,
            lanes=4,
            clock_hz=1_800_000_000,
            source="UALink 1.0 specification",
            validity_window="UALink 1.0 specification envelope",
            relative_uncertainty=0.15,
            created="2026-12-30",
        ),
    )
    cases = [
        (NcclNetPluginLibrary.LIBNCCL_NET, _gpu_port(protocol="nvlink", mtu_bytes=1024)),
        (NcclNetPluginLibrary.LIBRCCL_NET, _gpu_port(protocol="xgmi", mtu_bytes=1024)),
        (
            NcclNetPluginLibrary.LIBNCCL_NET,
            NcclEmissionPortTarget.from_gpu_port(ualink_gpu_cfg, mtu_bytes=1024),
        ),
    ]
    for library, port_target in cases:
        clock = VirtualClock(start_ps=100)
        stack = NcclStack(
            clock=clock,
            config=NcclStackConfig(channel_count=2, chunk_bytes=2048),
        )
        seam = NcclNetPluginSeam(plugin_library=library, gpu_peer_port=port_target)
        comm = ncclCommInitRank(
            stack,
            nranks=4,
            communicator_id="comm-intra",
            rank=1,
            plugin_seam=seam,
        )
        res = ncclAllReduce(
            comm,
            payload_bytes=16_384,
            operation_id="ar-intra",
            route=NcclRoute.INTRA_NODE,
        )
        assert clock.now_ps == 100
        assert len(res.packet_emissions) == 12
        assert sum(len(e.attempts) for e in res.packet_emissions) == 24
        assert sum(
            e.gpu_peer_artifacts.peer_store_bytes
            for e in res.packet_emissions
            if e.gpu_peer_artifacts is not None
        ) == 24_576
        assert all(e.nic_artifacts is None for e in res.packet_emissions)
        assert all(
            e.gpu_peer_artifacts is not None
            and e.gpu_peer_artifacts.transport_protocol == port_target.protocol
            and e.gpu_peer_artifacts.target_peer_rank == 2
            for e in res.packet_emissions
        )
        validate_nccl_net_packet_emissions(
            res.packet_emissions,
            stack_events=stack.events,
        )


def test_non_power_of_two_mtu_segmentation_and_five_operations() -> None:
    clock = VirtualClock()
    stack = NcclStack(
        clock=clock,
        config=NcclStackConfig(channel_count=1, chunk_bytes=4096),
    )
    seam = NcclNetPluginSeam(
        nic_port=_nic_port(mtu_bytes=1500),
        gpu_peer_port=_gpu_port(mtu_bytes=1500),
    )
    comm = ncclCommInitRank(
        stack,
        nranks=4,
        communicator_id="comm-ops",
        rank=3,
        plugin_seam=seam,
    )
    send_res = ncclSend(
        comm,
        payload_bytes=4096,
        peer=0,
        operation_id="send-1500",
        route=NcclRoute.INTER_NODE,
    )
    assert len(send_res.packet_emissions) == 1
    slices = [a.payload_bytes for a in send_res.packet_emissions[0].attempts]
    assert slices == [1500, 1500, 1096]

    # Rank 3 is leaf for root=0 broadcast -> 0 outgoing emissions.
    bcast_leaf = ncclBroadcast(
        comm,
        payload_bytes=4096,
        root=0,
        operation_id="bcast-leaf",
        route=NcclRoute.INTRA_NODE,
    )
    assert bcast_leaf.packet_emissions == ()

    recv_res = ncclRecv(
        comm,
        payload_bytes=4096,
        peer=2,
        operation_id="recv-0",
        route=NcclRoute.INTER_NODE,
    )
    assert recv_res.packet_emissions == ()

    ag_res = ncclAllGather(
        comm,
        payload_bytes=4096,
        operation_id="ag-0",
        route=NcclRoute.INTRA_NODE,
    )
    assert len(ag_res.packet_emissions) == 3
    assert sum(e.payload_bytes for e in ag_res.packet_emissions) == 12_288
    validate_nccl_net_packet_emissions(stack.packet_emissions, stack_events=stack.events)


def test_transactional_refusals_for_absent_disabled_and_malformed_ports() -> None:
    clock = VirtualClock()
    stack = NcclStack(
        clock=clock,
        config=NcclStackConfig(channel_count=1, chunk_bytes=1024),
    )
    gpu_only_seam = NcclNetPluginSeam(gpu_peer_port=_gpu_port(enabled=True), nic_port=None)
    comm = ncclCommInitRank(
        stack,
        nranks=4,
        communicator_id="comm-refuse",
        rank=0,
        plugin_seam=gpu_only_seam,
    )
    before_events = stack.events
    before_snaps = comm.snapshots()

    with pytest.raises(ValueError, match="nic_port is absent"):
        ncclNetRegMr(comm, buffer_id="b0", buffer_bytes=4096)
    assert stack.events == before_events
    assert comm.registered_buffers == {}

    with pytest.raises(ValueError, match="nic_port is absent"):
        ncclAllReduce(
            comm,
            payload_bytes=4096,
            operation_id="ar-fail",
            route=NcclRoute.INTER_NODE,
        )
    assert stack.events == before_events
    assert stack.packet_emissions == ()
    assert comm.snapshots() == before_snaps

    disabled_seam = NcclNetPluginSeam(
        nic_port=_nic_port(enabled=False),
        gpu_peer_port=_gpu_port(enabled=False),
    )
    comm_disabled = ncclCommInitRank(
        stack,
        nranks=4,
        communicator_id="comm-disabled",
        rank=0,
        plugin_seam=disabled_seam,
    )
    events_after_init = stack.events
    with pytest.raises(ValueError, match="disabled nic_port"):
        ncclSend(
            comm_disabled,
            payload_bytes=1024,
            peer=1,
            operation_id="send-fail",
            route=NcclRoute.INTER_NODE,
        )
    with pytest.raises(ValueError, match="disabled gpu_peer_port"):
        ncclSend(
            comm_disabled,
            payload_bytes=1024,
            peer=1,
            operation_id="intra-fail",
            route=NcclRoute.INTRA_NODE,
        )
    assert stack.events == events_after_init
    assert stack.packet_emissions == ()

    with pytest.raises(ValueError, match="missing required ncclNet exports"):
        NcclNetPluginSeam(exported_symbols=("isend", "irecv", "test"))

    with pytest.raises(ValueError, match="incompatible with device_kind"):
        NcclEmissionPortTarget(port_id="bad-0", device_kind="rnic", protocol="nvlink")

    with pytest.raises(ValueError, match="mtu_bytes must be a positive integer"):
        NcclEmissionPortTarget(port_id="bad-1", device_kind="rnic", protocol="roce_v2", mtu_bytes=0)

    host_pcie_port = GpuPortConfig(
        port_id="gpu-0:pcie0",
        protocol=GpuPortProtocol.PCIE,
        role=GpuPortRole.HOST_LINK,
        direction=GpuPortDirection.BIDIRECTIONAL,
        capabilities=(GpuPortCapability.COPY_ENGINE_TRANSFER,),
        copy_engine_id="ce0",
        copy_directions=(CopyDirection.HOST_TO_DEVICE, CopyDirection.DEVICE_TO_HOST),
    )
    with pytest.raises(ValueError, match="cannot carry intra-node collective peer stores"):
        NcclEmissionPortTarget.from_gpu_port(host_pcie_port)
