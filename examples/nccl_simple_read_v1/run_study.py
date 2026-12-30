"""Execute the pre-registered TRAF-93 buffered Simple peer-read study."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from simllm.backends.htsim_nvlink import (
    NvlinkAlignedOptions,
    NvlinkOperation,
    NvlinkPacketDirection,
    NvlinkSwitchConfig,
    NvlinkSwitchMode,
    NvlinkTransfer,
    load_nvlink_candidate_profile,
)
from simllm.backends.nccl_resources import NcclGpuProfile, NcclGpuResources
from simllm.backends.nccl_runtime import NcclChannelRuntime, NcclExecutionConfig
from simllm.backends.nvlink_runtime import NvlinkCausalEngine, NvlinkPhysicalBinding
from simllm.backends.peer_step import PeerPacketConfig
from simllm.backends.step_attribution import HtsimRequestMetricReducer
from simllm.backends.step_sink import HtsimStepSink, HtsimStepSinkConfig
from simllm.compute import ComputeProvider, DurationEstimate, ModelDims
from simllm.compute.gpu_packet_port import GpuPeerPacketSession
from simllm.core import RequestPhase, ScheduledRequest, StepRecord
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
)
from simllm.traffic.nccl_program import NcclRingProgram, balanced_channels

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FREEZE_COMMIT = "a7e5db7d"


def ceil_ps(byte_count: int, rate_bytes_per_second: int) -> int:
    return (byte_count * 10**12 + rate_bytes_per_second - 1) // rate_bytes_per_second


def build_session(
    width: int = 2,
    rate: int = 25_000_000_000,
    *,
    inputs_only: bool = False,
    capture_critical_path: bool = False,
):
    base = load_nvlink_candidate_profile(
        ROOT / "examples/a100_nvlink_packet_v1/candidate-profile-pre-traf70.json"
    )
    profile = replace(
        base,
        tx=replace(
            base.tx,
            links_per_peer=1,
            per_link_rate_bytes_per_second=rate,
            endpoint_egress_rate_bytes_per_second=100_000_000_000,
            credits_per_destination=256,
        ),
        rx=replace(
            base.rx,
            ingress_rate_bytes_per_second=100_000_000_000,
            buffer_capacity_bytes=65536,
            credit_return_latency_ps=0,
        ),
        switch=NvlinkSwitchConfig(mode=NvlinkSwitchMode.PASS_THROUGH),
    )
    ports, links, routes = [], [], []
    for source in range(width):
        for destination in range(source + 1, width):
            a = f"p{source}-{destination}"
            b = f"p{destination}-{source}"
            name = f"l{source}-{destination}"
            ports += [
                PeerPortPlacement(a, gpu_rank=source),
                PeerPortPlacement(b, gpu_rank=destination),
            ]
            links.append(FabricLink(name, a, b, rate * 8, 1000))
            routes += [
                PeerRoute(source, destination, ((name,),)),
                PeerRoute(destination, source, ((name,),)),
            ]
    fabric = PeerFabric(
        "peer-domain",
        "node-0",
        tuple(ports),
        tuple(links),
        tuple(routes),
        switch_input_buffer_bytes=65536,
    )
    binding = NvlinkPhysicalBinding(fabric)
    if inputs_only:
        return profile, binding
    return GpuPeerPacketSession(
        "simple-read",
        profile,
        binding,
        options=NvlinkAlignedOptions(),
        capture_critical_path=capture_critical_path,
    )


def write_csv(output: Path, filename: str, rows: list[dict]) -> None:
    with (output / filename).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_gpu_profile(cfg: dict, sms: int, **overrides) -> NcclGpuProfile:
    gpu_inputs = json.loads((HERE / cfg["gpu_inputs"]).read_text())["synthetic_gpu"]
    shared_inputs = json.loads((HERE / cfg["shared_memory_inputs"]).read_text())
    gpu_inputs["shared_memory_bytes_per_second"] = shared_inputs["shared_memory_bytes_per_second"]
    return NcclGpuProfile(available_sms=sms, **{**gpu_inputs, **overrides})


def read_bounds_ps(
    packets: tuple,
    paths_by_id: dict,
    profile,
    memory_service_ps: int,
) -> tuple[int, int, int]:
    req = packets[0]
    resps = packets[1:]
    req_link = paths_by_id[req.packet_id].path.input_link
    req_serial = max(
        (req.wire_bytes * 8 * 10**12 + req_link.link_rate_bps - 1) // req_link.link_rate_bps,
        ceil_ps(req.wire_bytes, profile.tx.endpoint_egress_rate_bytes_per_second),
    )
    req_prop = req_link.propagation_delay_ps
    req_rx = ceil_ps(req.wire_bytes, profile.rx.ingress_rate_bytes_per_second)

    resp_serial_sum = 0
    resp_prop_sum = 0
    resp_rx_sum = 0
    last_resp_prop = 0
    last_resp_rx = 0
    for pkt in resps:
        link = paths_by_id[pkt.packet_id].path.input_link
        serial = max(
            (pkt.wire_bytes * 8 * 10**12 + link.link_rate_bps - 1) // link.link_rate_bps,
            ceil_ps(pkt.wire_bytes, profile.tx.endpoint_egress_rate_bytes_per_second),
        )
        prop = link.propagation_delay_ps
        rx = ceil_ps(pkt.wire_bytes, profile.rx.ingress_rate_bytes_per_second)
        resp_serial_sum += serial
        resp_prop_sum += prop
        resp_rx_sum += rx
        last_resp_prop = prop
        last_resp_rx = rx

    base_floor = req_serial + req_prop + memory_service_ps + resp_serial_sum + last_resp_prop
    strengthened_floor = base_floor + req_rx + last_resp_rx
    ceiling = (
        req_serial
        + req_prop
        + req_rx
        + memory_service_ps
        + resp_serial_sum
        + resp_prop_sum
        + resp_rx_sum
    )
    return base_floor, strengthened_floor, ceiling


def run_oracle_isolated_gated_read(cfg: dict, output: Path) -> dict:
    rows = []
    exact_pass = 0
    for size, rate in itertools.product(
        cfg["isolated_read_bytes"], cfg["link_rates_bytes_per_second"]
    ):
        baseline_req = None
        baseline_resp_starts = None
        baseline_vis = None
        for delay_ps in cfg["read_service_delays_ps"]:
            session = build_session(2, rate)
            profile = session._engine.profile
            tx = NvlinkTransfer(
                extent_id="isolated-read",
                source=1,
                destination=0,
                payload_bytes=size,
                released_at_ps=0,
                operation=NvlinkOperation.PEER_READ,
            )
            session.admit("oracle-1", "read", (tx,))
            session.install_response_gate(
                "isolated-read",
                lambda session=session, delay_ps=delay_ps: session.schedule_callback(
                    session.now_ps + delay_ps,
                    lambda: session.release_response_gate("isolated-read"),
                ),
            )
            vis_ps = session.advance_until_visible(("isolated-read",))
            drained = session.drain()
            pkts = session.packets
            paths = {p.packet_id: p for p in session.physical_paths}
            req, resps = pkts[0], pkts[1:]
            if (
                req.direction is not NvlinkPacketDirection.REQUEST
                or req.payload_bytes != 0
                or drained.request_payload_bytes != 0
                or drained.response_payload_bytes != size
                or sum(p.payload_bytes for p in resps) != size
            ):
                raise RuntimeError("isolated gated read violated request/response byte accounting")

            base_floor, strengthened_floor, ceiling = read_bounds_ps(
                pkts, paths, profile, delay_ps
            )
            if not (base_floor <= strengthened_floor <= vis_ps <= ceiling):
                raise RuntimeError("isolated gated read violated physical floor or ceiling")

            req_signature = (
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
                baseline_req = req_signature
                baseline_resp_starts = resp_starts
                baseline_vis = vis_ps
                shift_ok = True
            else:
                shift_ok = (
                    req_signature == baseline_req
                    and resp_starts == tuple(t + delay_ps for t in baseline_resp_starts)
                    and vis_ps == baseline_vis + delay_ps
                )
            if not shift_ok:
                raise RuntimeError("isolated gated read failed exact +D response shift oracle")
            exact_pass += 1
            rows.append(
                {
                    "payload_bytes": size,
                    "link_rate_bytes_per_second": rate,
                    "service_delay_ps": delay_ps,
                    "request_visible_ps": req.visible_at_ps,
                    "first_response_tx_started_ps": resps[0].tx_started_at_ps,
                    "last_response_tx_started_ps": resps[-1].tx_started_at_ps,
                    "final_visible_ps": vis_ps,
                    "base_floor_ps": base_floor,
                    "strengthened_floor_ps": strengthened_floor,
                    "isolated_ceiling_ps": ceiling,
                    "response_packets": len(resps),
                    "request_wire_bytes": req.wire_bytes,
                    "response_wire_bytes": sum(p.wire_bytes for p in resps),
                    "exact_oracle_match": shift_ok,
                }
            )
    write_csv(output, "isolated_gated_read.csv", rows)
    return {"oracle_rows": len(rows), "exact_matches": exact_pass}


def run_oracle_remote_memory(cfg: dict, output: Path) -> dict:
    rows = []
    exact_pass = 0
    rates = sorted(cfg["memory_rates_bytes_per_second"])
    if len(rates) != 2 or rates[1] != 2 * rates[0]:
        raise RuntimeError("remote-memory oracle expects a 1x and 2x memory bandwidth pair")

    for size in cfg["isolated_read_bytes"]:
        observed_uncontended = {}
        for rate in rates:
            session = build_session(2)
            resources = NcclGpuResources(
                session, load_gpu_profile(cfg, 4, memory_bytes_per_second=rate)
            )
            done = []
            resources.service(
                "requester-r1",
                "peer_read_source_memory",
                size,
                lambda done=done, session=session: done.append(session.now_ps),
                memory=True,
                target_rank=0,
            )
            session.advance_until(lambda done=done: len(done) == 1)
            expected = ceil_ps(size, rate)
            visit, = resources.visits
            if (
                done[0] != expected
                or visit.rank != 0
                or visit.resource != "0:memory"
                or visit.block_id != "requester-r1"
            ):
                raise RuntimeError("uncontended remote-memory visit failed oracle or attribution")
            observed_uncontended[rate] = done[0]
            exact_pass += 1
            rows.append(
                {
                    "payload_bytes": size,
                    "memory_rate_bytes_per_second": rate,
                    "concurrent_owner_work": False,
                    "remote_started_ps": visit.started_at_ps,
                    "remote_completed_ps": visit.completed_at_ps,
                    "service_ps": visit.completed_at_ps - visit.started_at_ps,
                    "oracle_completion_ps": expected,
                    "owner_rank": visit.rank,
                    "attributed_block_id": visit.block_id,
                }
            )

        # Doubling bandwidth halves service up to integer-picosecond rounding.
        if abs(2 * observed_uncontended[rates[1]] - observed_uncontended[rates[0]]) > 1:
            raise RuntimeError("2x remote-memory bandwidth did not halve service within 1 ps")

        # Concurrent local work on the owner shares the exact (0, "memory") cursor.
        for rate in rates:
            session = build_session(2)
            resources = NcclGpuResources(
                session, load_gpu_profile(cfg, 4, memory_bytes_per_second=rate)
            )
            finishes = []

            def owner_and_remote(resources=resources, session=session, finishes=finishes, size=size):
                resources.service(
                    "owner-local-b0",
                    "local_fifo_store",
                    size,
                    lambda: (finishes.append(session.now_ps), resources.release("owner-local-b0")),
                    memory=True,
                )
                resources.service(
                    "requester-r1",
                    "peer_read_source_memory",
                    size,
                    lambda: finishes.append(session.now_ps),
                    memory=True,
                    target_rank=0,
                )

            resources.admit("owner-local-b0", 0, 4, owner_and_remote)
            session.advance_until(lambda finishes=finishes: len(finishes) == 2)
            single = ceil_ps(size, rate)
            local_visit, remote_visit = resources.visits
            if (
                local_visit.resource != "0:memory"
                or remote_visit.resource != "0:memory"
                or remote_visit.started_at_ps != local_visit.finished_at_ps
                or remote_visit.completed_at_ps != 2 * single
            ):
                raise RuntimeError("concurrent owner and remote visits failed shared cursor oracle")
            exact_pass += 1
            rows.append(
                {
                    "payload_bytes": size,
                    "memory_rate_bytes_per_second": rate,
                    "concurrent_owner_work": True,
                    "remote_started_ps": remote_visit.started_at_ps,
                    "remote_completed_ps": remote_visit.completed_at_ps,
                    "service_ps": remote_visit.completed_at_ps - remote_visit.started_at_ps,
                    "oracle_completion_ps": 2 * single,
                    "owner_rank": remote_visit.rank,
                    "attributed_block_id": remote_visit.block_id,
                }
            )
    write_csv(output, "isolated_remote_memory.csv", rows)
    return {"oracle_rows": len(rows), "exact_matches": exact_pass}


def verify_buffered_read_result(result, session: GpuPeerPacketSession) -> None:
    result.validate()
    width = len(result.program.ranks)
    payload = result.program.payload_bytes
    if sum(v.units for v in result.resource_visits if v.kind == "output_store") != width * payload:
        raise RuntimeError("output_store bytes do not conserve rank-replicated Ring output")
    if result.program.connection_mode != "buffered_read" or result.program.protocol != "SIMPLE":
        return

    local_store_bytes = sum(v.units for v in result.resource_visits if v.kind == "local_fifo_store")
    source_mem_bytes = sum(
        v.units for v in result.resource_visits if v.kind == "peer_read_source_memory"
    )
    if (
        local_store_bytes != result.protocol_data_bytes
        or source_mem_bytes != result.protocol_data_bytes
        or any(v.kind == "peer_buffer_load" for v in result.resource_visits)
        or any(b.role == "payload" for b in result.transfer_bindings)
    ):
        raise RuntimeError("Simple buffered_read violated local store or remote source-memory bytes")

    pkts_by_extent: dict[str, list] = {}
    for pkt in session.packets:
        pkts_by_extent.setdefault(pkt.extent_id, []).append(pkt)
    paths_by_id = {p.packet_id: p for p in session.physical_paths}
    profile = session._engine.profile

    tail_visible = {
        (b.connection, b.sequence): pkts_by_extent[b.extent_id][-1].visible_at_ps
        for b in result.transfer_bindings
        if b.role == "tail"
    }
    tail_issued = {
        (b.connection, b.sequence): b.issued_at_ps
        for b in result.transfer_bindings
        if b.role == "tail"
    }
    head_issued = {
        (b.connection, b.sequence): b.issued_at_ps
        for b in result.transfer_bindings
        if b.role == "head"
    }
    source_visits = [v for v in result.resource_visits if v.kind == "peer_read_source_memory"]
    read_bindings = [b for b in result.transfer_bindings if b.role == "peer_read"]
    if len(source_visits) != len(read_bindings):
        raise RuntimeError("peer_read extents and source-memory visits disagree in count")

    # Local FIFO stores precede tail publication on each sending block.
    for (conn, seq), t_tail in tail_issued.items():
        owner_rank = conn[2]
        channel = conn[1]
        sender_block = f"{result.execution_id}:{result.operation_id}:c{channel}:r{owner_rank}"
        # Every local_fifo_store already completed before fence_and_tail_publication -> tail issue.
        stores = [
            v for v in result.resource_visits
            if v.block_id == sender_block and v.kind == "local_fifo_store" and v.started_at_ps <= t_tail
        ]
        if any(v.completed_at_ps > t_tail for v in stores):
            raise RuntimeError("tail counter issued before an earlier local FIFO store completed")

    used_visit_indices: set[int] = set()
    for binding in read_bindings:
        if (binding.buffer_owner_rank, binding.requester_rank) != binding.connection[2:4]:
            raise RuntimeError("peer_read source binding lost requester or buffer_owner identity")
        if binding.stripe_index is None:
            raise RuntimeError("peer_read source binding lost stripe index")
        pkts = tuple(pkts_by_extent[binding.extent_id])
        req, resps = pkts[0], pkts[1:]
        if (
            req.direction is not NvlinkPacketDirection.REQUEST
            or req.payload_bytes != 0
            or not resps
            or any(p.direction is not NvlinkPacketDirection.RESPONSE for p in resps)
            or sum(p.payload_bytes for p in resps) != binding.transfer_bytes
        ):
            raise RuntimeError("peer_read packet projection violated 0-payload request or 1x data")

        if tail_visible[(binding.connection, binding.sequence)] > binding.issued_at_ps:
            raise RuntimeError("receiver issued peer_read before matching tail became visible")

        match_idx = None
        for idx, visit in enumerate(source_visits):
            if (
                idx not in used_visit_indices
                and visit.block_id == binding.block_id
                and visit.rank == binding.buffer_owner_rank
                and visit.resource == f"{binding.buffer_owner_rank}:memory"
                and visit.units == binding.transfer_bytes
                and visit.eligible_at_ps == req.visible_at_ps
                and visit.completed_at_ps == resps[0].tx_eligible_at_ps
                and visit.completed_at_ps <= resps[0].tx_started_at_ps
            ):
                match_idx = idx
                break
        if match_idx is None:
            raise RuntimeError("peer_read response did not wait for its exact owner-memory visit")
        used_visit_indices.add(match_idx)
        visit = source_visits[match_idx]

        # Physical floor on every nonempty read extent.
        mem_service_ps = visit.finished_at_ps - visit.started_at_ps
        base_floor, strengthened_floor, _ = read_bounds_ps(
            pkts, paths_by_id, profile, mem_service_ps
        )
        realized = resps[-1].visible_at_ps - binding.issued_at_ps
        if realized < strengthened_floor or strengthened_floor < base_floor:
            raise RuntimeError("contended peer_read completed below its physical floor")

        # Consumer compute, output work, and head return follow response visibility.
        if resps[-1].visible_at_ps >= head_issued[(binding.connection, binding.sequence)]:
            raise RuntimeError("consumer returned FIFO head before response visibility and work")


def run_collective_sweep(cfg: dict, output: Path) -> dict:
    rows = []
    by_key = {}
    for width, placement, channels, sms, rate, payload in itertools.product(
        cfg["widths"],
        cfg["placements"],
        cfg["channels"],
        cfg["available_sms"],
        cfg["link_rates_bytes_per_second"],
        cfg["payload_bytes"],
    ):
        session = build_session(width, rate)
        gpu = load_gpu_profile(cfg, sms)
        runtime = NcclChannelRuntime(session, gpu)
        program = NcclRingProgram(
            payload,
            tuple(range(width)),
            "SIMPLE",
            balanced_channels(payload, channels),
            cfg["warps"],
            connection_mode=placement,
        )
        result = runtime.run("study", "allreduce", program)
        verify_buffered_read_result(result, session)
        drained = session.drain()
        if (width, placement, channels, sms, rate, payload) == (
            2,
            "buffered_read",
            2,
            4,
            50_000_000_000,
            4096,
        ):
            (output / "example_simple_read_trace.json").write_text(
                json.dumps(result.summary(), indent=2) + "\n"
            )
        key = (width, placement, channels, sms, rate, payload)
        by_key[key] = result.duration_ps
        rows.append(
            {
                "width": width,
                "placement": placement,
                "channels": channels,
                "available_sms": sms,
                "link_rate_bytes_per_second": rate,
                "payload_bytes": payload,
                "duration_ps": result.duration_ps,
                "useful_network_bytes": result.useful_network_bytes,
                "protocol_data_bytes": result.protocol_data_bytes,
                "counter_bytes": result.counter_bytes,
                "request_payload_bytes": drained.request_payload_bytes,
                "response_payload_bytes": drained.response_payload_bytes,
                "local_fifo_store_bytes": sum(
                    v.units for v in result.resource_visits if v.kind == "local_fifo_store"
                ),
                "peer_read_source_memory_bytes": sum(
                    v.units for v in result.resource_visits if v.kind == "peer_read_source_memory"
                ),
                "peer_buffer_load_bytes": sum(
                    v.units for v in result.resource_visits if v.kind == "peer_buffer_load"
                ),
                "output_store_bytes": sum(
                    v.units for v in result.resource_visits if v.kind == "output_store"
                ),
            }
        )
    write_csv(output, "collectives.csv", rows)

    low_rate, high_rate = sorted(cfg["link_rates_bytes_per_second"])
    low_sms, high_sms = sorted(cfg["available_sms"])
    rate_pairs = 0
    rate_nonincreasing = 0
    for width, placement, channels, sms, payload in itertools.product(
        cfg["widths"],
        cfg["placements"],
        cfg["channels"],
        cfg["available_sms"],
        cfg["payload_bytes"],
    ):
        rate_pairs += 1
        if by_key[(width, placement, channels, sms, high_rate, payload)] <= by_key[
            (width, placement, channels, sms, low_rate, payload)
        ]:
            rate_nonincreasing += 1

    sm_pairs = 0
    sm_nonincreasing = 0
    for width, placement, channels, rate, payload in itertools.product(
        cfg["widths"],
        cfg["placements"],
        cfg["channels"],
        cfg["link_rates_bytes_per_second"],
        cfg["payload_bytes"],
    ):
        sm_pairs += 1
        if by_key[(width, placement, channels, high_sms, rate, payload)] <= by_key[
            (width, placement, channels, low_sms, rate, payload)
        ]:
            sm_nonincreasing += 1

    comparison_rows = []
    for width, channels, sms, rate, payload in itertools.product(
        cfg["widths"],
        cfg["channels"],
        cfg["available_sms"],
        cfg["link_rates_bytes_per_second"],
        cfg["payload_bytes"],
    ):
        w_ps = by_key[(width, "buffered", channels, sms, rate, payload)]
        r_ps = by_key[(width, "buffered_read", channels, sms, rate, payload)]
        comparison_rows.append(
            {
                "width": width,
                "channels": channels,
                "available_sms": sms,
                "link_rate_bytes_per_second": rate,
                "payload_bytes": payload,
                "buffered_write_ps": w_ps,
                "buffered_read_ps": r_ps,
                "read_minus_write_ps": r_ps - w_ps,
                "read_over_write_ratio": round(r_ps / w_ps, 6),
            }
        )
    write_csv(output, "placement_comparison.csv", comparison_rows)
    return {
        "configurations": len(rows),
        "link_rate_monotonic_pairs": f"{rate_nonincreasing}/{rate_pairs}",
        "sm_monotonic_pairs": f"{sm_nonincreasing}/{sm_pairs}",
        "link_rate_all_nonincreasing": rate_nonincreasing == rate_pairs,
        "sm_all_nonincreasing": sm_nonincreasing == sm_pairs,
        "placement_pairs": len(comparison_rows),
    }


class _DeclaredGraphCompute(ComputeProvider):
    def __init__(self, fixed_ps: int) -> None:
        self._fixed_ps = fixed_ps

    def estimate(self, kernel, gpu):
        return DurationEstimate(duration_ps=self._fixed_ps, bound="compute")


def run_live_serial_graph(cfg: dict, output: Path) -> dict:
    fixed_ps = cfg["fixed_graph_compute_ps"]
    rows = []
    for width, placement, channels, sms, rate in itertools.product(
        cfg["widths"],
        cfg["placements"],
        cfg["channels"],
        cfg["available_sms"],
        cfg["link_rates_bytes_per_second"],
    ):
        profile, binding = build_session(width, rate, inputs_only=True)
        ranks = tuple(range(width))
        placement_manifest = PlacementManifest(
            ranks=[RankPlacement(rank, "node-0", rank) for rank in ranks]
        )
        topology = FabricTopologyManifest(
            nodes=[
                FabricNodePlacement(
                    "node-0",
                    "serving",
                    tuple(
                        GpuFabricPlacement(rank, f"gpu{rank}", "node-0", f"pcie{rank}", f"nic{rank}")
                        for rank in ranks
                    ),
                    (),
                )
            ],
            peer_fabrics=(binding.fabric,),
        )
        nccl_cfg = NcclExecutionConfig(
            load_gpu_profile(cfg, sms),
            protocol="SIMPLE",
            channels=channels,
            warps=cfg["warps"],
            connection_mode=placement,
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
                workdir=output / "graphs" / f"w{width}-{placement}-c{channels}-sm{sms}-r{rate}",
                provider=_DeclaredGraphCompute(fixed_ps),
                placement_manifest=placement_manifest,
                peer_packet=PeerPacketConfig(topology, (("peer-domain", profile),), nccl=nccl_cfg),
            ),
            request_metric_reducer=HtsimRequestMetricReducer({"req": 0}),
        )
        at_ps = 0
        for step_idx in range(2):
            phase_enum = RequestPhase.PREFILL if step_idx == 0 else RequestPhase.DECODE
            record = StepRecord(
                step_index=step_idx,
                virtual_time_ps=at_ps,
                num_sampled=1,
                scheduled=[ScheduledRequest("req", phase_enum, 1, context_length=step_idx + 1)],
            )
            step_res = sink(record)
            ev = sink.peer_evidence[-1]
            ev.validate_result(step_res)
            local_phases = [a.local_phase for a in ev.artifacts if a.local_phase is not None]
            if len(local_phases) != 2 or any(p.nccl is None for p in local_phases):
                raise RuntimeError("serial graph step lost an executed NCCL collective phase")
            comm_ps = sum(p.service_ps for p in local_phases)
            metric = step_res.request_metrics[0]
            token_ps = int(metric.ttft_ps if step_idx == 0 else metric.tpot_ps)
            if token_ps != step_res.step_latency_ps or token_ps - comm_ps != fixed_ps:
                raise RuntimeError("serial graph TTFT/TPOT failed communication + 200,000 ps identity")
            rows.append(
                {
                    "width": width,
                    "placement": placement,
                    "channels": channels,
                    "available_sms": sms,
                    "link_rate_bytes_per_second": rate,
                    "phase": "prefill" if step_idx == 0 else "decode",
                    "token_metric_ps": token_ps,
                    "communication_ps": comm_ps,
                    "fixed_compute_ps": token_ps - comm_ps,
                    "completed_at_ps": step_res.completed_at_ps,
                }
            )
            at_ps = step_res.completed_at_ps
        sink.close_peer_packets()

    # Check pairwise delta identity across all prefill rows and all decode rows.
    for phase_name in ("prefill", "decode"):
        phase_rows = [r for r in rows if r["phase"] == phase_name]
        base = phase_rows[0]
        for row in phase_rows[1:]:
            if (row["token_metric_ps"] - base["token_metric_ps"]) != (
                row["communication_ps"] - base["communication_ps"]
            ):
                raise RuntimeError("serial graph token delta disagreed with collective delta")

    write_csv(output, "live_graph.csv", rows)
    return {
        "graph_configurations": len(rows) // 2,
        "step_evaluations": len(rows),
        "fixed_compute_ps": fixed_ps,
        "all_exact_additive": True,
    }


def run_preservation_and_refusal_guards(cfg: dict, output: Path) -> dict:
    checks: dict[str, bool] = {}

    # 5a. Explicit buffered retains default prior writes and timestamps.
    s_default, s_explicit = build_session(4, 50_000_000_000), build_session(4, 50_000_000_000)
    r_default = NcclChannelRuntime(s_default, load_gpu_profile(cfg, 4)).run(
        "pres", "op", NcclRingProgram(4096, (0, 1, 2, 3), "SIMPLE", (2048, 2048), 5)
    )
    r_explicit = NcclChannelRuntime(s_explicit, load_gpu_profile(cfg, 4)).run(
        "pres",
        "op",
        NcclRingProgram(4096, (0, 1, 2, 3), "SIMPLE", (2048, 2048), 5, connection_mode="buffered"),
    )
    if (
        r_default != r_explicit
        or s_default.packets != s_explicit.packets
        or s_default.drain() != s_explicit.drain()
    ):
        raise RuntimeError("explicit buffered diverged from default buffered writes")
    checks["explicit_buffered_write_identity"] = True

    # 5b. LL and LL128 buffered_read execute identical transfers and visits as buffered.
    for proto in ("LL", "LL128"):
        for width in cfg["widths"]:
            sw, sr = build_session(width, 25_000_000_000), build_session(width, 25_000_000_000)
            pw = NcclRingProgram(1024, tuple(range(width)), proto, (512, 512), 4, "buffered")
            pr = NcclRingProgram(1024, tuple(range(width)), proto, (512, 512), 4, "buffered_read")
            rw = NcclChannelRuntime(sw, load_gpu_profile(cfg, 4)).run("ll", "op", pw)
            rr = NcclChannelRuntime(sr, load_gpu_profile(cfg, 4)).run("ll", "op", pr)
            if (
                rr.completed_at_ps != rw.completed_at_ps
                or rr.resource_visits != rw.resource_visits
                or rr.transfer_bindings != rw.transfer_bindings
                or rr.fifo_events != rw.fifo_events
                or sr.packets != sw.packets
                or sr.drain() != sw.drain()
            ):
                raise RuntimeError(f"{proto} buffered_read diverged from buffered")
    checks["ll_ll128_buffered_read_identity"] = True

    # 5c. Existing source-off path preserves direct physical retained packet baseline.
    profile, binding = build_session(2, 25_000_000_000, inputs_only=True)
    ranks = (0, 1)
    placement_manifest = PlacementManifest(ranks=[RankPlacement(r, "node-0", r) for r in ranks])
    topology = FabricTopologyManifest(
        nodes=[
            FabricNodePlacement(
                "node-0",
                "serving",
                tuple(GpuFabricPlacement(r, f"gpu{r}", "node-0", f"pcie{r}", f"nic{r}") for r in ranks),
                (),
            )
        ],
        peer_fabrics=(binding.fabric,),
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
            workdir=output / "graphs" / "source-off-baseline",
            provider=_DeclaredGraphCompute(cfg["fixed_graph_compute_ps"]),
            placement_manifest=placement_manifest,
            peer_packet=PeerPacketConfig(topology, (("peer-domain", profile),), nccl=None),
        ),
        request_metric_reducer=HtsimRequestMetricReducer({"req": 0}),
    )
    step_res = sink(
        StepRecord(
            step_index=0,
            virtual_time_ps=0,
            num_sampled=1,
            scheduled=[ScheduledRequest("req", RequestPhase.PREFILL, 1, context_length=1)],
        )
    )
    ev = sink.peer_evidence[-1]
    ev.validate_result(step_res)
    direct = NvlinkCausalEngine(profile, NvlinkAlignedOptions(), physical=binding)
    for artifact in ev.artifacts:
        if artifact.local_phase is not None:
            direct.advance_to(artifact.local_phase.released_at_ps)
            txs = tuple(e.transfer for e in artifact.local_phase.extents)
            direct.admit(txs, include_switch=False)
            vis = direct.advance_until_visible(tuple(t.extent_id for t in txs))
            if vis != artifact.local_phase.visible_at_ps:
                raise RuntimeError("source-off phase visibility diverged from direct engine")
    closed_obs, = sink.close_peer_packets()
    direct_drained = direct.drain()
    if tuple(closed_obs["packets"]) != tuple(
        json.loads(json.dumps(direct.packets, default=str))
    ) and [p["packet_id"] for p in closed_obs["packets"]] != [p.packet_id for p in direct.packets]:
        raise RuntimeError("source-off packet inventory diverged")
    if closed_obs["drained_result"]["completion_time_ps"] != direct_drained.completion_time_ps:
        raise RuntimeError("source-off drained completion diverged from direct physical baseline")
    checks["source_off_packet_baseline_preserved"] = True

    # Empty slices, repeated slot reuse, and LL -> SIMPLE -> LL128 switching on buffered_read.
    empty_session = build_session(4, 25_000_000_000)
    empty_rt = NcclChannelRuntime(empty_session, load_gpu_profile(cfg, 4))
    empty_res = empty_rt.run(
        "empty", "op", NcclRingProgram(4, (0, 1, 2, 3), "SIMPLE", (4,), 5, "buffered_read")
    )
    verify_buffered_read_result(empty_res, empty_session)
    empty_session.drain()
    checks["empty_slices_no_payload_transfer_or_visit"] = (
        len([b for b in empty_res.transfer_bindings if b.role == "peer_read"]) == 6
    )

    sw_session = build_session(2, 25_000_000_000)
    sw_rt = NcclChannelRuntime(sw_session, load_gpu_profile(cfg, 4))
    for idx, (proto, warps) in enumerate(
        [("LL", 4), ("SIMPLE", 5), ("LL128", 4), ("SIMPLE", 5), ("SIMPLE", 5), ("SIMPLE", 5)]
    ):
        res = sw_rt.run(
            "reuse",
            f"step-{idx}",
            NcclRingProgram(64, (0, 1), proto, (64,), warps, "buffered_read"),
        )
        verify_buffered_read_result(res, sw_session)
    checks["protocol_switching_and_slot_reuse"] = True

    # Refusal checks: placement change, unsupported placement, missing route, duplicate gate,
    # clock reentry, and critical-path capture gate refusal.
    rejected_mode_change = False
    try:
        sw_rt.run("reuse", "bad", NcclRingProgram(64, (0, 1), "SIMPLE", (64,), 5, "buffered"))
    except ValueError:
        rejected_mode_change = True
    sw_session.drain()
    if not rejected_mode_change:
        raise RuntimeError("communicator placement change did not reject")
    checks["reject_communicator_placement_change"] = True

    rejected_unsupported = False
    try:
        NcclRingProgram(64, (0, 1), "SIMPLE", (64,), 5, "direct_read")
    except ValueError:
        rejected_unsupported = True
    if not rejected_unsupported:
        raise RuntimeError("unsupported placement did not reject")
    checks["reject_unsupported_placement"] = True

    _, full_binding = build_session(2, 25_000_000_000, inputs_only=True)
    missing_fabric = replace(
        full_binding.fabric,
        routes=tuple(r for r in full_binding.fabric.routes if (r.source_rank, r.destination_rank) != (0, 1)),
    )
    missing_profile, _ = build_session(2, 25_000_000_000, inputs_only=True)
    missing_session = GpuPeerPacketSession(
        "missing", missing_profile, replace(full_binding, fabric=missing_fabric)
    )
    rejected_missing_route = False
    try:
        missing_session.admit(
            "m",
            "op",
            (
                NvlinkTransfer(
                    extent_id="r",
                    source=1,
                    destination=0,
                    payload_bytes=64,
                    released_at_ps=0,
                    operation=NvlinkOperation.PEER_READ,
                ),
            ),
        )
    except ValueError:
        rejected_missing_route = True
    if not rejected_missing_route:
        raise RuntimeError("missing return route did not reject")
    checks["reject_missing_route"] = True

    gate_session = build_session(2, 25_000_000_000)
    gate_session.admit(
        "g",
        "op",
        (
            NvlinkTransfer(
                extent_id="r0",
                source=1,
                destination=0,
                payload_bytes=64,
                released_at_ps=0,
                operation=NvlinkOperation.PEER_READ,
            ),
        ),
    )
    reentry_blocked = False

    def gate_cb():
        nonlocal reentry_blocked
        try:
            gate_session.advance_to(gate_session.now_ps + 1)
        except RuntimeError:
            reentry_blocked = True
        gate_session.release_response_gate("r0")

    gate_session.install_response_gate("r0", gate_cb)
    dup_rejected = False
    try:
        gate_session.install_response_gate("r0", lambda: None)
    except ValueError:
        dup_rejected = True
    gate_session.advance_until_visible(("r0",))
    gate_session.drain()
    if not (dup_rejected and reentry_blocked):
        raise RuntimeError("duplicate gate or clock reentry did not reject")
    checks["reject_duplicate_gate_and_reentry"] = True

    cp_session = build_session(2, 25_000_000_000, capture_critical_path=True)
    cp_rejected = False
    try:
        cp_session.install_response_gate("r0", lambda: None)
    except ValueError:
        cp_rejected = True
    if not cp_rejected:
        raise RuntimeError("critical-path capture did not reject external service gate")
    checks["reject_critical_path_external_gate"] = True

    if not all(checks.values()):
        raise RuntimeError("one or more fatal or refusal guards failed")
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((HERE / "expectations.json").read_text())
    oracle_1 = run_oracle_isolated_gated_read(cfg, args.output)
    oracle_2 = run_oracle_remote_memory(cfg, args.output)
    collectives = run_collective_sweep(cfg, args.output)
    live_graph = run_live_serial_graph(cfg, args.output)
    guards = run_preservation_and_refusal_guards(cfg, args.output)

    summary = {
        "schema": "simllm-nccl-simple-read-results-v1",
        "expectations_schema": cfg["schema"],
        "expectations_freeze_commit": FREEZE_COMMIT,
        "source_commit": cfg["source_commit"],
        "evidence_class": cfg["evidence_class"],
        "fatal_guards": "valid",
        "guard_checks": guards,
        "isolated_gated_read_oracle": oracle_1,
        "isolated_remote_memory_oracle": oracle_2,
        "collective_sweep": collectives,
        "live_serial_graph": live_graph,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
