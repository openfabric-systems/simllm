"""Unit tests for TRAF-93 buffered Simple peer reads on the retained calendar."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from test_peer_packet_runtime import engine, transfer

from simllm.backends.htsim_nvlink import NvlinkOperation, NvlinkPacketDirection, NvlinkTransfer
from simllm.backends.nccl_resources import NcclGpuProfile, NcclGpuResources
from simllm.backends.nccl_runtime import NcclChannelRuntime, NcclExecutionConfig
from simllm.backends.peer_step import PeerPacketConfig
from simllm.backends.step_attribution import HtsimRequestMetricReducer
from simllm.backends.step_sink import HtsimStepSink, HtsimStepSinkConfig
from simllm.compute import ComputeProvider, DurationEstimate, ModelDims
from simllm.compute.gpu_packet_port import GpuPeerPacketSession
from simllm.core import RequestPhase, ScheduledRequest, StepRecord
from simllm.placement import (
    FabricNodePlacement,
    FabricTopologyManifest,
    GpuFabricPlacement,
    PlacementManifest,
    RankPlacement,
)
from simllm.traffic.nccl_program import NcclRingProgram, balanced_channels

ROOT = Path(__file__).resolve().parents[1]


def make_gpu(sms: int = 4, **overrides) -> NcclGpuProfile:
    base = json.loads(
        (ROOT / "examples/nccl_channel_fifo_v1/expectations.json").read_text()
    )["synthetic_gpu"]
    staging = json.loads(
        (ROOT / "examples/nccl_channel_fifo_v1/expectations_shared_staging.json").read_text()
    )
    base["shared_memory_bytes_per_second"] = staging["shared_memory_bytes_per_second"]
    return NcclGpuProfile(available_sms=sms, **{**base, **overrides})


def make_session(width: int = 2, rate: int = 25_000_000_000, *, capture_critical_path: bool = False):
    physical = engine(ranks=width, rate=rate, feed=100_000_000_000)
    profile = replace(
        physical.profile,
        rx=replace(physical.profile.rx, ingress_rate_bytes_per_second=100_000_000_000),
    )
    return GpuPeerPacketSession(
        "simple-read",
        profile,
        physical.physical,
        capture_critical_path=capture_critical_path,
    )


def make_runtime(sms: int = 4, width: int = 2, rate: int = 25_000_000_000, **gpu_overrides):
    return NcclChannelRuntime(make_session(width=width, rate=rate), make_gpu(sms, **gpu_overrides))


class _FixedCompute(ComputeProvider):
    def estimate(self, kernel, gpu):
        return DurationEstimate(duration_ps=200_000, bound="compute")


@pytest.mark.parametrize("payload_bytes", [16, 256, 1024])
@pytest.mark.parametrize("rate", [12_500_000_000, 50_000_000_000])
def test_isolated_gated_read_shifts_responses_and_visibility_by_exact_delay(payload_bytes, rate):
    baseline_request = None
    baseline_response_starts = None
    baseline_visible = None

    for delay_ps in (0, 10_000, 1_000_000):
        session = make_session(width=2, rate=rate)
        read_transfer = NvlinkTransfer(
            extent_id="read-0",
            source=1,
            destination=0,
            payload_bytes=payload_bytes,
            released_at_ps=0,
            operation=NvlinkOperation.PEER_READ,
        )
        session.admit("exec", "op", (read_transfer,))

        def on_request(session=session, delay_ps=delay_ps):
            session.schedule_callback(
                session.now_ps + delay_ps,
                lambda: session.release_response_gate("read-0"),
            )

        session.install_response_gate("read-0", on_request)
        visible_ps = session.advance_until_visible(("read-0",))
        drained = session.drain()

        assert drained.logical_bytes == payload_bytes
        assert drained.request_payload_bytes == 0
        assert drained.response_payload_bytes == payload_bytes

        packets = session.packets
        req = packets[0]
        resps = packets[1:]
        assert req.direction is NvlinkPacketDirection.REQUEST
        assert req.payload_bytes == 0
        assert all(p.direction is NvlinkPacketDirection.RESPONSE for p in resps)
        assert sum(p.payload_bytes for p in resps) == payload_bytes

        req_tuple = (
            req.wire_bytes,
            req.payload_bytes,
            req.released_at_ps,
            req.tx_started_at_ps,
            req.tx_finished_at_ps,
            req.rx_buffer_accepted_at_ps,
            req.rx_started_at_ps,
            req.rx_finished_at_ps,
            req.visible_at_ps,
        )
        resp_starts = tuple(p.tx_started_at_ps for p in resps)

        if delay_ps == 0:
            baseline_request = req_tuple
            baseline_response_starts = resp_starts
            baseline_visible = visible_ps
        else:
            assert req_tuple == baseline_request
            assert resp_starts == tuple(t + delay_ps for t in baseline_response_starts)
            assert visible_ps == baseline_visible + delay_ps


@pytest.mark.parametrize("size", [16, 256, 1024])
def test_remote_owner_memory_visit_requires_no_resident_sender_and_shares_cursor(size):
    durations = {}
    for rate in (50_000_000_000, 100_000_000_000):
        session = make_session(width=2)
        resources = NcclGpuResources(session, make_gpu(memory_bytes_per_second=rate))
        done = []
        resources.service(
            "requester-block",
            "peer_read_source_memory",
            size,
            lambda done=done, session=session: done.append(session.now_ps),
            memory=True,
            target_rank=0,
        )
        session.advance_until(lambda done=done: len(done) == 1)
        expected = (size * 10**12 + rate - 1) // rate
        assert done[0] == expected
        visit, = resources.visits
        assert visit.block_id == "requester-block"
        assert visit.rank == 0
        assert visit.resource == "0:memory"
        durations[rate] = done[0]

    assert abs(2 * durations[100_000_000_000] - durations[50_000_000_000]) <= 1

    # Concurrent local owner memory work shares the same (0, "memory") cursor.
    session = make_session(width=2)
    rate = 50_000_000_000
    resources = NcclGpuResources(session, make_gpu(memory_bytes_per_second=rate))
    finishes = []

    def local_owner_job():
        resources.service(
            "owner-local",
            "local_fifo_store",
            size,
            lambda: (finishes.append(session.now_ps), resources.release("owner-local")),
            memory=True,
        )
        resources.service(
            "requester-block",
            "peer_read_source_memory",
            size,
            lambda: finishes.append(session.now_ps),
            memory=True,
            target_rank=0,
        )

    resources.admit("owner-local", 0, 4, local_owner_job)
    session.advance_until(lambda: len(finishes) == 2)
    single = (size * 10**12 + rate - 1) // rate
    assert sorted(finishes) == [single, 2 * single]
    assert [v.resource for v in resources.visits] == ["0:memory", "0:memory"]
    assert resources.visits[1].started_at_ps == resources.visits[0].finished_at_ps


def test_response_gate_refusals_and_no_clock_reentry():
    session = make_session(width=2)
    write_tx = transfer("write-0", source=0, destination=1, payload=64, release=0)
    read_tx = NvlinkTransfer(
        extent_id="read-0",
        source=1,
        destination=0,
        payload_bytes=64,
        released_at_ps=0,
        operation=NvlinkOperation.PEER_READ,
    )
    session.admit("exec", "op", (write_tx, read_tx))

    with pytest.raises(ValueError, match="peer-read"):
        session.install_response_gate("missing", lambda: None)
    with pytest.raises(ValueError, match="peer-read"):
        session.install_response_gate("write-0", lambda: None)
    with pytest.raises(TypeError, match="callable"):
        session.install_response_gate("read-0", None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="installed gate"):
        session.release_response_gate("read-0")

    reentry_errors = []

    def gate_callback():
        try:
            session.advance_to(session.now_ps + 100)
        except RuntimeError as exc:
            reentry_errors.append(str(exc))
        session.release_response_gate("read-0")

    session.install_response_gate("read-0", gate_callback)
    with pytest.raises(ValueError, match="duplicate"):
        session.install_response_gate("read-0", lambda: None)
    with pytest.raises(ValueError, match="before request visibility"):
        session.release_response_gate("read-0")

    session.advance_until_visible(("write-0", "read-0"))
    assert len(reentry_errors) == 1 and "cannot advance" in reentry_errors[0]
    with pytest.raises(ValueError, match="only release once"):
        session.release_response_gate("read-0")

    # Installing a gate after request visibility rejects explicitly.
    late_session = make_session(width=2)
    late_read = NvlinkTransfer(
        extent_id="late-read",
        source=1,
        destination=0,
        payload_bytes=64,
        released_at_ps=0,
        operation=NvlinkOperation.PEER_READ,
    )
    late_session.admit("exec", "op", (late_read,))
    late_session.advance_until_visible(("late-read",))
    with pytest.raises(ValueError, match="before request visibility"):
        late_session.install_response_gate("late-read", lambda: None)

    # Critical-path capture rejects external service gates and peer reads.
    cp_session = make_session(width=2, capture_critical_path=True)
    with pytest.raises(ValueError, match="external service gate"):
        cp_session.install_response_gate("any", lambda: None)


def test_missing_forward_or_return_route_rejects_peer_read_before_mutation():
    for missing in ((1, 0), (0, 1)):
        base = engine(ranks=2)
        incomplete = replace(
            base.physical.fabric,
            routes=tuple(
                r for r in base.physical.fabric.routes
                if (r.source_rank, r.destination_rank) != missing
            ),
        )
        session = GpuPeerPacketSession(
            "missing-route", base.profile, replace(base.physical, fabric=incomplete)
        )
        before = session.evidence()
        read_tx = NvlinkTransfer(
            extent_id="read-0",
            source=1,
            destination=0,
            payload_bytes=64,
            released_at_ps=0,
            operation=NvlinkOperation.PEER_READ,
        )
        with pytest.raises(ValueError, match="no physical attachment route"):
            session.admit("exec", "op", (read_tx,))
        assert session.evidence() == before


@pytest.mark.parametrize("protocol", ["LL", "LL128"])
@pytest.mark.parametrize("width", [2, 4])
def test_ll_and_ll128_buffered_read_match_buffered_transfers_and_visits(protocol, width):
    write_rt = make_runtime(width=width)
    read_rt = make_runtime(width=width)
    p_write = NcclRingProgram(512, tuple(range(width)), protocol, (256, 256), 4, "buffered")
    p_read = NcclRingProgram(512, tuple(range(width)), protocol, (256, 256), 4, "buffered_read")
    r_write = write_rt.run("exec", "op", p_write)
    r_read = read_rt.run("exec", "op", p_read)

    assert r_read.completed_at_ps == r_write.completed_at_ps
    assert r_read.resource_visits == r_write.resource_visits
    assert r_read.transfer_bindings == r_write.transfer_bindings
    assert r_read.fifo_events == r_write.fifo_events
    assert read_rt.session.packets == write_rt.session.packets
    assert write_rt.session.drain() == read_rt.session.drain()


@pytest.mark.parametrize("width", [2, 4])
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("payload", [64, 4096])
def test_simple_buffered_read_executes_causal_chain_and_conserves_bytes(width, channels, payload):
    rt = make_runtime(width=width, sms=4, rate=25_000_000_000)
    program = NcclRingProgram(
        payload,
        tuple(range(width)),
        "SIMPLE",
        balanced_channels(payload, channels),
        5,
        connection_mode="buffered_read",
    )
    result = rt.run("exec", "allreduce", program)
    result.validate()
    drained = rt.session.drain()

    assert result.useful_network_bytes == 2 * (width - 1) * payload
    assert sum(v.units for v in result.resource_visits if v.kind == "output_store") == width * payload
    assert sum(v.units for v in result.resource_visits if v.kind == "local_fifo_store") == result.protocol_data_bytes
    assert sum(v.units for v in result.resource_visits if v.kind == "peer_read_source_memory") == result.protocol_data_bytes
    assert not any(v.kind == "peer_buffer_load" for v in result.resource_visits)
    assert not any(b.role == "payload" for b in result.transfer_bindings)
    assert drained.request_payload_bytes == result.counter_bytes
    assert drained.response_payload_bytes == result.protocol_data_bytes

    packets_by_extent = {}
    for pkt in rt.session.packets:
        packets_by_extent.setdefault(pkt.extent_id, []).append(pkt)
    bindings_by_extent = {b.extent_id: b for b in result.transfer_bindings}

    # Index tail and head transfers by (connection, sequence).
    tails = {
        (b.connection, b.sequence): packets_by_extent[b.extent_id][-1].visible_at_ps
        for b in result.transfer_bindings if b.role == "tail"
    }
    heads = {
        (b.connection, b.sequence): b.issued_at_ps
        for b in result.transfer_bindings if b.role == "head"
    }
    source_visits = [v for v in result.resource_visits if v.kind == "peer_read_source_memory"]
    read_bindings = [b for b in result.transfer_bindings if b.role == "peer_read"]
    assert len(source_visits) == len(read_bindings)

    for binding in read_bindings:
        assert (binding.buffer_owner_rank, binding.requester_rank) == binding.connection[2:4]
        assert binding.stripe_index is not None
        pkts = packets_by_extent[binding.extent_id]
        req_pkt, resp_pkts = pkts[0], pkts[1:]
        assert req_pkt.direction is NvlinkPacketDirection.REQUEST and req_pkt.payload_bytes == 0
        assert all(p.direction is NvlinkPacketDirection.RESPONSE for p in resp_pkts)
        assert sum(p.payload_bytes for p in resp_pkts) == binding.transfer_bytes

        # Receiver saw tail before issuing peer read.
        tail_vis = tails[(binding.connection, binding.sequence)]
        assert tail_vis <= binding.issued_at_ps

        # Matching owner source-memory visit runs after request visibility and before response TX.
        matching_visits = [
            v for v in source_visits
            if v.block_id == binding.block_id
            and v.rank == binding.buffer_owner_rank
            and v.resource == f"{binding.buffer_owner_rank}:memory"
            and v.units == binding.transfer_bytes
            and v.eligible_at_ps == req_pkt.visible_at_ps
            and v.completed_at_ps <= resp_pkts[0].tx_started_at_ps
        ]
        assert len(matching_visits) >= 1

        # Head return follows response visibility and consumer output work.
        head_issued = heads[(binding.connection, binding.sequence)]
        assert resp_pkts[-1].visible_at_ps < head_issued
    assert set(bindings_by_extent) == {e.transfer.extent_id for e in result.extents}


def test_empty_slices_protocol_switching_slot_reuse_and_placement_immutability():
    # Empty tail ranks on width=4, payload=4 issue zero payload read transfers on empty slices.
    empty_rt = make_runtime(width=4)
    empty_prog = NcclRingProgram(4, (0, 1, 2, 3), "SIMPLE", (4,), 5, connection_mode="buffered_read")
    empty_res = empty_rt.run("empty", "op", empty_prog)
    empty_res.validate()
    read_bindings = [b for b in empty_res.transfer_bindings if b.role == "peer_read"]
    # Only the 1 non-empty chunk across 6 receiving stages (6 * 4 = 24 useful bytes) issues peer reads.
    assert len(read_bindings) == 6
    assert all(b.useful_bytes == 4 for b in read_bindings)
    assert sum(v.units for v in empty_res.resource_visits if v.kind == "peer_read_source_memory") == 24
    empty_rt.session.drain()

    # Switching LL -> SIMPLE -> LL128 on one buffered_read communicator preserves step legality,
    # and subsequent repeated SIMPLE calls wrap and reuse the 8-step FIFO slots cleanly.
    rt = make_runtime(width=2)
    for idx, (proto, warps) in enumerate([("LL", 4), ("SIMPLE", 5), ("LL128", 4), ("SIMPLE", 5), ("SIMPLE", 5)]):
        prog = NcclRingProgram(64, (0, 1), proto, (64,), warps, connection_mode="buffered_read")
        res = rt.run("switch", f"op-{idx}", prog)
        res.validate()

    # Changing communicator placement after admission rejects before mutating connections or packets.
    before_packets = rt.session.packets
    before_steps = {k: (c.producer_step, c.consumer_step, c.returned_head) for k, c in rt.connections.items()}
    with pytest.raises(ValueError, match="connection_mode"):
        rt.run(
            "switch",
            "illegal-mode-change",
            NcclRingProgram(64, (0, 1), "SIMPLE", (64,), 5, connection_mode="buffered"),
        )
    assert rt.session.packets == before_packets
    assert {k: (c.producer_step, c.consumer_step, c.returned_head) for k, c in rt.connections.items()} == before_steps
    rt.session.drain()


@pytest.mark.parametrize("mode", ["buffered", "buffered_read"])
def test_live_serial_graph_ttft_and_tpot_track_collective_plus_fixed_compute(tmp_path, mode):
    width = 2
    ranks = (0, 1)
    session = make_session(width=width, rate=25_000_000_000)
    placement = PlacementManifest(ranks=[RankPlacement(r, "node-0", r) for r in ranks])
    topology = FabricTopologyManifest(
        nodes=[
            FabricNodePlacement(
                "node-0",
                "serving",
                tuple(GpuFabricPlacement(r, f"gpu{r}", "node-0", f"pcie{r}", f"nic{r}") for r in ranks),
                (),
            )
        ],
        peer_fabrics=(session.binding.fabric,),
    )
    nccl_cfg = NcclExecutionConfig(
        make_gpu(sms=4),
        protocol="SIMPLE",
        channels=2,
        warps=5,
        connection_mode=mode,
    )
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=ranks,
            dims=ModelDims(
                num_layers=1,
                hidden_size=256,
                intermediate_size=512,
                num_heads=4,
                num_kv_heads=4,
                head_size=64,
                vocab_size=256,
                dtype_bytes=4,
            ),
            workdir=tmp_path / mode,
            provider=_FixedCompute(),
            placement_manifest=placement,
            peer_packet=PeerPacketConfig(topology, (("peer-domain", session._engine.profile),), nccl=nccl_cfg),
        ),
        request_metric_reducer=HtsimRequestMetricReducer({"req-0": 0}),
    )
    at_ps = 0
    for step_idx, phase in enumerate((RequestPhase.PREFILL, RequestPhase.DECODE)):
        rec = StepRecord(
            step_index=step_idx,
            virtual_time_ps=at_ps,
            num_sampled=1,
            scheduled=[ScheduledRequest("req-0", phase, 1, context_length=step_idx + 1)],
        )
        res = sink(rec)
        ev = sink.peer_evidence[-1]
        ev.validate_result(res)
        comm_ps = sum(a.local_phase.service_ps for a in ev.artifacts if a.local_phase is not None)
        metric = res.request_metrics[0]
        observed = int(metric.ttft_ps if step_idx == 0 else metric.tpot_ps)
        assert observed == comm_ps + 200_000
        at_ps = res.completed_at_ps
    sink.close_peer_packets()
