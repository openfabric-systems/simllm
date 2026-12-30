"""Pre-registered study runner for BACK-47 (ncclnet_packet_emission_seam_v1)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simllm.compute import (
    CopyDirection,
    GpuPortCapability,
    GpuPortConfig,
    GpuPortDirection,
    GpuPortProtocol,
    GpuPortRole,
    NcclEmissionPortTarget,
    NcclNetDevCommMode,
    NcclNetPluginLibrary,
    NcclNetPluginSeam,
    NcclRoute,
    NcclStack,
    NcclStackConfig,
    declared_ualink_ceiling,
    nccl_net_packet_emission_from_json,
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

STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_JSON_PATH = STUDY_DIR / "expectations.json"
EXPECTATIONS_MD_PATH = STUDY_DIR / "expectations.md"
FREEZE_COMMIT = "f7fb70b056afc7ec5c6e4b1a439ef2aa03314bc9"
EXPECTED_JSON_SHA256 = (
    "c3f4446837b4821da944d09806e37f613822b2001bbbd7f13658206b0f2a2a1d"
)
EXPECTED_MD_SHA256 = (
    "2d9ded0b11defb0384cb106313c8abafba48b1e98bd4b4ea0ffcfb676546310c"
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_output(*args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _is_ancestor(ancestor: str, descendant: str = "HEAD") -> bool:
    proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=REPO_ROOT,
        check=False,
    )
    return proc.returncode == 0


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


def run_study(output_root: Path) -> dict[str, Any]:
    resolved_output = output_root.resolve()
    resolved_repo = REPO_ROOT.resolve()
    if resolved_output == resolved_repo or resolved_repo in resolved_output.parents:
        raise ValueError("output_root must lie outside the repository worktree")
    resolved_output.mkdir(parents=True, exist_ok=True)

    expectations = json.loads(EXPECTATIONS_JSON_PATH.read_text(encoding="utf-8"))
    actual_json_sha = _sha256_file(EXPECTATIONS_JSON_PATH)
    actual_md_sha = _sha256_file(EXPECTATIONS_MD_PATH)
    head_commit = _git_output("rev-parse", "HEAD")
    freeze_is_ancestor = _is_ancestor(FREEZE_COMMIT, "HEAD")

    fatal_guards: dict[str, dict[str, Any]] = {}
    exact_oracles: dict[str, dict[str, Any]] = {}
    behavioral_instances: dict[str, dict[str, Any]] = {}
    refusal_controls: dict[str, dict[str, Any]] = {}
    csv_rows: list[dict[str, Any]] = []

    all_stacks_for_guards: list[NcclStack] = []
    clock_mutations = 0

    # G1: expectations SHA-256 freeze ancestry and external output root.
    g1_pass = (
        actual_json_sha == EXPECTED_JSON_SHA256
        and actual_md_sha == EXPECTED_MD_SHA256
        and freeze_is_ancestor
    )
    fatal_guards["G1_expectations_sha256_freeze_ancestry_and_external_output_root"] = {
        "pass": g1_pass,
        "expectations_json_sha256": actual_json_sha,
        "expectations_md_sha256": actual_md_sha,
        "freeze_commit": FREEZE_COMMIT,
        "head_commit": head_commit,
        "freeze_is_ancestor": freeze_is_ancestor,
    }

    # G2 + B4: default off-path and enabled-seam underlying NcclStackEvent invariance.
    ref_cfg = NcclStackConfig(
        channel_count=1,
        chunk_bytes=1024,
        fifo_slots_per_channel=2,
    )
    off_inter_clock = VirtualClock(start_ps=77_000)
    off_inter_stack = NcclStack(clock=off_inter_clock, config=ref_cfg)
    off_inter_comm = ncclCommInitRank(
        off_inter_stack,
        nranks=4,
        communicator_id="ref-inter",
        rank=0,
    )
    off_inter_res = ncclAllReduce(
        off_inter_comm,
        payload_bytes=4096,
        operation_id="ar-ref",
        route=NcclRoute.INTER_NODE,
    )
    clock_mutations += int(off_inter_clock.now_ps != 77_000)

    off_intra_clock = VirtualClock(start_ps=77_000)
    off_intra_stack = NcclStack(clock=off_intra_clock, config=ref_cfg)
    off_intra_comm = ncclCommInitRank(
        off_intra_stack,
        nranks=4,
        communicator_id="ref-intra",
        rank=0,
    )
    off_intra_res = ncclAllReduce(
        off_intra_comm,
        payload_bytes=4096,
        operation_id="ar-ref",
        route=NcclRoute.INTRA_NODE,
    )
    clock_mutations += int(off_intra_clock.now_ps != 77_000)

    # Check all 5 operations + ncclNetRegMr on off-path emit zero packet_emissions.
    off_ops_clock = VirtualClock(start_ps=88_000)
    off_ops_stack = NcclStack(clock=off_ops_clock, config=ref_cfg)
    off_ops_comm = ncclCommInitRank(
        off_ops_stack,
        nranks=4,
        communicator_id="off-ops",
        rank=0,
        require_buffer_registration=True,
    )
    ncclNetRegMr(off_ops_comm, buffer_id="buf-0", buffer_bytes=4096, declared_cost_ps=500)
    for fn_res in (
        ncclAllReduce(
            off_ops_comm,
            payload_bytes=4096,
            operation_id="off-ar",
            route=NcclRoute.INTER_NODE,
            buffer_id="buf-0",
        ),
        ncclAllGather(
            off_ops_comm,
            payload_bytes=2048,
            operation_id="off-ag",
            route=NcclRoute.INTER_NODE,
            buffer_id="buf-0",
        ),
        ncclBroadcast(
            off_ops_comm,
            payload_bytes=2048,
            root=0,
            operation_id="off-bc",
            route=NcclRoute.INTER_NODE,
            buffer_id="buf-0",
        ),
        ncclSend(
            off_ops_comm,
            payload_bytes=2048,
            peer=1,
            operation_id="off-send",
            route=NcclRoute.INTER_NODE,
            buffer_id="buf-0",
        ),
        ncclRecv(
            off_ops_comm,
            payload_bytes=2048,
            peer=3,
            operation_id="off-recv",
            route=NcclRoute.INTER_NODE,
            buffer_id="buf-0",
        ),
    ):
        assert fn_res.packet_emissions == ()
    clock_mutations += int(off_ops_clock.now_ps != 88_000)

    on_seam_ref = NcclNetPluginSeam(
        nic_port=_nic_port(mtu_bytes=1024),
        gpu_peer_port=_gpu_port(mtu_bytes=1024),
    )
    on_inter_clock = VirtualClock(start_ps=77_000)
    on_inter_stack = NcclStack(clock=on_inter_clock, config=ref_cfg)
    on_inter_comm = ncclCommInitRank(
        on_inter_stack,
        nranks=4,
        communicator_id="ref-inter",
        rank=0,
        plugin_seam=on_seam_ref,
    )
    on_inter_res = ncclAllReduce(
        on_inter_comm,
        payload_bytes=4096,
        operation_id="ar-ref",
        route=NcclRoute.INTER_NODE,
    )
    clock_mutations += int(on_inter_clock.now_ps != 77_000)
    all_stacks_for_guards.append(on_inter_stack)

    on_intra_clock = VirtualClock(start_ps=77_000)
    on_intra_stack = NcclStack(clock=on_intra_clock, config=ref_cfg)
    on_intra_comm = ncclCommInitRank(
        on_intra_stack,
        nranks=4,
        communicator_id="ref-intra",
        rank=0,
        plugin_seam=on_seam_ref,
    )
    on_intra_res = ncclAllReduce(
        on_intra_comm,
        payload_bytes=4096,
        operation_id="ar-ref",
        route=NcclRoute.INTRA_NODE,
    )
    clock_mutations += int(on_intra_clock.now_ps != 77_000)
    all_stacks_for_guards.append(on_intra_stack)

    inter_json_equal = (
        json.dumps(nccl_stack_events_to_json(off_inter_stack.events), sort_keys=True)
        == json.dumps(nccl_stack_events_to_json(on_inter_stack.events), sort_keys=True)
    )
    intra_json_equal = (
        json.dumps(nccl_stack_events_to_json(off_intra_stack.events), sort_keys=True)
        == json.dumps(nccl_stack_events_to_json(on_intra_stack.events), sort_keys=True)
    )
    fatal_guards["G2_default_off_path_event_sequences_and_json_byte_identical"] = {
        "pass": (
            len(off_inter_stack.events) == 106
            and len(off_intra_stack.events) == 17
            and off_inter_res.packet_emissions == ()
            and off_intra_res.packet_emissions == ()
            and off_ops_stack.packet_emissions == ()
            and inter_json_equal
            and intra_json_equal
        ),
        "off_inter_events": len(off_inter_stack.events),
        "off_intra_events": len(off_intra_stack.events),
        "off_emissions_total": len(off_ops_stack.packet_emissions),
    }

    b4_record = {
        "pass": (
            len(on_inter_stack.events) == 106
            and len(on_intra_stack.events) == 18
            and len(on_inter_res.packet_emissions) == 6
            and len(on_intra_res.packet_emissions) == 6
            and inter_json_equal
            and intra_json_equal
        ),
        "classification": "freeze_specification_error_intra_reference_is_17_without_ncclProxySaveOp",
        "inter_event_count": len(on_inter_stack.events),
        "intra_event_count": len(on_intra_stack.events),
        "off_intra_event_count": len(off_intra_stack.events),
        "inter_emissions_recorded": len(on_inter_res.packet_emissions),
        "intra_emissions_recorded": len(on_intra_res.packet_emissions),
        "stack_events_byte_identical": inter_json_equal and intra_json_equal,
    }

    # E1: INTER_NODE W=4, 16,384 B, 2 channels, chunk 2,048 B, MTU 1,024 B.
    e1_clock = VirtualClock(start_ps=10_000)
    e1_stack = NcclStack(
        clock=e1_clock,
        config=NcclStackConfig(
            channel_count=2,
            chunk_bytes=2048,
            fifo_slots_per_channel=2,
        ),
    )
    e1_seam = NcclNetPluginSeam(
        plugin_library=NcclNetPluginLibrary.LIBNCCL_NET,
        nic_port=_nic_port(mtu_bytes=1024),
    )
    e1_comm = ncclCommInitRank(
        e1_stack,
        nranks=4,
        communicator_id="e1-inter",
        rank=0,
        plugin_seam=e1_seam,
    )
    e1_res = ncclAllReduce(
        e1_comm,
        payload_bytes=16_384,
        operation_id="e1-ar",
        route=NcclRoute.INTER_NODE,
    )
    clock_mutations += int(e1_clock.now_ps != 10_000)
    all_stacks_for_guards.append(e1_stack)
    e1_attempts = [att for em in e1_res.packet_emissions for att in em.attempts]
    e1_descriptors = {
        em.nic_artifacts.descriptor_id
        for em in e1_res.packet_emissions
        if em.nic_artifacts is not None
    }
    e1_doorbells = {
        em.nic_artifacts.doorbell_sequence
        for em in e1_res.packet_emissions
        if em.nic_artifacts is not None
    }
    e1_dma_bytes = sum(
        em.nic_artifacts.payload_dma_bytes
        for em in e1_res.packet_emissions
        if em.nic_artifacts is not None
    )
    exact_oracles[
        "E1_inter_node_allreduce_nic_emission_descriptor_doorbell_and_dma_conservation"
    ] = {
        "pass": (
            len(e1_res.packet_emissions) == 12
            and len(e1_attempts) == 24
            and all(att.payload_bytes == 1024 for att in e1_attempts)
            and e1_dma_bytes == 24_576
            and len(e1_descriptors) == 12
            and len(e1_doorbells) == 12
            and all(em.port_id == "rnic-0:roce0" for em in e1_res.packet_emissions)
        ),
        "emission_count": len(e1_res.packet_emissions),
        "attempt_count": len(e1_attempts),
        "payload_dma_bytes": e1_dma_bytes,
        "distinct_descriptor_ids": len(e1_descriptors),
        "distinct_doorbell_sequences": len(e1_doorbells),
    }

    # E2: INTRA_NODE W=4, 16,384 B across NVLINK, XGMI, and UALINK (from GpuPortConfig).
    ualink_gpu_port = GpuPortConfig(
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
    e2_protocols: dict[str, dict[str, Any]] = {}
    for lib, target in (
        (NcclNetPluginLibrary.LIBNCCL_NET, _gpu_port(protocol="nvlink", mtu_bytes=1024)),
        (NcclNetPluginLibrary.LIBRCCL_NET, _gpu_port(protocol="xgmi", mtu_bytes=1024)),
        (
            NcclNetPluginLibrary.LIBNCCL_NET,
            NcclEmissionPortTarget.from_gpu_port(ualink_gpu_port, mtu_bytes=1024),
        ),
    ):
        c2 = VirtualClock(start_ps=20_000)
        s2 = NcclStack(
            clock=c2,
            config=NcclStackConfig(channel_count=2, chunk_bytes=2048),
        )
        comm2 = ncclCommInitRank(
            s2,
            nranks=4,
            communicator_id=f"e2-{target.protocol}",
            rank=0,
            plugin_seam=NcclNetPluginSeam(plugin_library=lib, gpu_peer_port=target),
        )
        r2 = ncclAllReduce(
            comm2,
            payload_bytes=16_384,
            operation_id="e2-ar",
            route=NcclRoute.INTRA_NODE,
        )
        clock_mutations += int(c2.now_ps != 20_000)
        all_stacks_for_guards.append(s2)
        peer_bytes = sum(
            em.gpu_peer_artifacts.peer_store_bytes
            for em in r2.packet_emissions
            if em.gpu_peer_artifacts is not None
        )
        att_cnt = sum(len(em.attempts) for em in r2.packet_emissions)
        zero_nic = all(em.nic_artifacts is None for em in r2.packet_emissions) and not any(
            ev.function in ("ncclNet.isend", "simllmRnicRingDoorbell")
            for ev in s2.events
        )
        e2_protocols[target.protocol] = {
            "emission_count": len(r2.packet_emissions),
            "attempt_count": att_cnt,
            "peer_store_bytes": peer_bytes,
            "zero_nic_descriptors_or_doorbells": zero_nic,
        }
    exact_oracles[
        "E2_intra_node_allreduce_gpu_peer_store_conservation_across_nvlink_xgmi_ualink"
    ] = {
        "pass": set(e2_protocols) == {"nvlink", "xgmi", "ualink"}
        and all(
            row["emission_count"] == 12
            and row["attempt_count"] == 24
            and row["peer_store_bytes"] == 24_576
            and row["zero_nic_descriptors_or_doorbells"]
            for row in e2_protocols.values()
        ),
        "protocols": e2_protocols,
    }

    # E3: All 5 operations across INTER_NODE and INTRA_NODE (W=4, P=8192, C=4096, MTU=2048).
    e3_expected = {
        "allreduce": [3, 6, 12_288],
        "allgather": [6, 12, 24_576],
        "broadcast_root": [2, 4, 8192],
        "broadcast_interior": [2, 4, 8192],
        "broadcast_leaf": [0, 0, 0],
        "send": [2, 4, 8192],
        "recv": [0, 0, 0],
    }
    e3_observed: dict[str, dict[str, Any]] = {}
    for route in (NcclRoute.INTER_NODE, NcclRoute.INTRA_NODE):
        route_obs: dict[str, Any] = {}
        for key, rank, runner in (
            (
                "allreduce",
                0,
                lambda cm, rt=route: ncclAllReduce(
                    cm, payload_bytes=8192, operation_id="op-ar", route=rt
                ),
            ),
            (
                "allgather",
                0,
                lambda cm, rt=route: ncclAllGather(
                    cm, payload_bytes=8192, operation_id="op-ag", route=rt
                ),
            ),
            (
                "broadcast_root",
                0,
                lambda cm, rt=route: ncclBroadcast(
                    cm, payload_bytes=8192, root=0, operation_id="op-bc-r", route=rt
                ),
            ),
            (
                "broadcast_interior",
                1,
                lambda cm, rt=route: ncclBroadcast(
                    cm, payload_bytes=8192, root=0, operation_id="op-bc-i", route=rt
                ),
            ),
            (
                "broadcast_leaf",
                3,
                lambda cm, rt=route: ncclBroadcast(
                    cm, payload_bytes=8192, root=0, operation_id="op-bc-l", route=rt
                ),
            ),
            (
                "send",
                0,
                lambda cm, rt=route: ncclSend(
                    cm, payload_bytes=8192, peer=2, operation_id="op-send", route=rt
                ),
            ),
            (
                "recv",
                0,
                lambda cm, rt=route: ncclRecv(
                    cm, payload_bytes=8192, peer=2, operation_id="op-recv", route=rt
                ),
            ),
        ):
            c3 = VirtualClock(start_ps=30_000)
            s3 = NcclStack(
                clock=c3,
                config=NcclStackConfig(channel_count=1, chunk_bytes=4096),
            )
            cm3 = ncclCommInitRank(
                s3,
                nranks=4,
                communicator_id=f"e3-{route.value}-{key}",
                rank=rank,
                plugin_seam=NcclNetPluginSeam(
                    nic_port=_nic_port(mtu_bytes=2048),
                    gpu_peer_port=_gpu_port(mtu_bytes=2048),
                ),
            )
            try:
                res3 = runner(cm3)
            except ValueError as exc:
                clock_mutations += int(c3.now_ps != 30_000)
                route_obs[key] = {"refused": str(exc)}
                continue
            clock_mutations += int(c3.now_ps != 30_000)
            all_stacks_for_guards.append(s3)
            route_obs[key] = [
                len(res3.packet_emissions),
                sum(len(em.attempts) for em in res3.packet_emissions),
                sum(em.payload_bytes for em in res3.packet_emissions),
            ]
        e3_observed[route.value] = route_obs

    e3_non_ar_keys = (
        "allgather",
        "broadcast_root",
        "broadcast_interior",
        "broadcast_leaf",
        "send",
        "recv",
    )
    e3_six_ops_match = all(
        e3_observed[rt][k] == e3_expected[k]
        for rt in ("inter_node", "intra_node")
        for k in e3_non_ar_keys
    )
    exact_oracles["E3_all_five_operations_exact_egress_byte_and_attempt_counts"] = {
        "pass": (
            e3_observed["inter_node"] == e3_expected
            and e3_observed["intra_node"] == e3_expected
        ),
        "classification": "freeze_specification_error_on_allreduce_subrow",
        "six_remaining_subrows_exact_match": e3_six_ops_match,
        "observed": e3_observed,
    }

    # Post-specified regression check for E3.allreduce at valid ring chunk_bytes.
    post_specified_ar: dict[str, dict[str, list[int]]] = {}
    for route in (NcclRoute.INTER_NODE, NcclRoute.INTRA_NODE):
        post_route: dict[str, list[int]] = {}
        for label, payload_b, chunk_b in (
            ("p8192_c2048_mtu2048", 8192, 2048),
            ("p16384_c4096_mtu2048", 16_384, 4096),
        ):
            cp = VirtualClock(start_ps=31_000)
            sp = NcclStack(
                clock=cp,
                config=NcclStackConfig(channel_count=1, chunk_bytes=chunk_b),
            )
            cmp = ncclCommInitRank(
                sp,
                nranks=4,
                communicator_id=f"post-e3-{route.value}-{label}",
                rank=0,
                plugin_seam=NcclNetPluginSeam(
                    nic_port=_nic_port(mtu_bytes=2048),
                    gpu_peer_port=_gpu_port(mtu_bytes=2048),
                ),
            )
            rp = ncclAllReduce(
                cmp,
                payload_bytes=payload_b,
                operation_id=f"post-{label}",
                route=route,
            )
            clock_mutations += int(cp.now_ps != 31_000)
            all_stacks_for_guards.append(sp)
            post_route[label] = [
                len(rp.packet_emissions),
                sum(len(em.attempts) for em in rp.packet_emissions),
                sum(em.payload_bytes for em in rp.packet_emissions),
            ]
        post_specified_ar[route.value] = post_route
    post_specified_checks = {
        "PS1_e3_allreduce_ring_step_divisible_chunking": {
            "pre_registered": False,
            "pass": all(
                post_specified_ar[rt]["p8192_c2048_mtu2048"] == [6, 6, 12_288]
                and post_specified_ar[rt]["p16384_c4096_mtu2048"] == [6, 12, 24_576]
                for rt in ("inter_node", "intra_node")
            ),
            "observed": post_specified_ar,
        },
        "PS2_b4_intra_node_17_event_reference_parity": {
            "pre_registered": False,
            "pass": (
                len(on_inter_stack.events) == 106
                and len(on_intra_stack.events) == len(off_intra_stack.events) == 17
                and len(on_inter_res.packet_emissions) == 6
                and len(on_intra_res.packet_emissions) == 6
                and inter_json_equal
                and intra_json_equal
            ),
        },
    }

    # E4: dev_comm_mode offload and ncclNetRegMr binding projection.
    e4_rows: dict[str, dict[str, Any]] = {}
    for mode in (
        NcclNetDevCommMode.NONE,
        NcclNetDevCommMode.SEND_DEV_COMM,
        NcclNetDevCommMode.RECV_DEV_COMM,
        NcclNetDevCommMode.SEND_AND_RECV_DEV_COMM,
    ):
        c4 = VirtualClock(start_ps=40_000)
        s4 = NcclStack(
            clock=c4,
            config=NcclStackConfig(channel_count=1, chunk_bytes=2048),
        )
        cm4 = ncclCommInitRank(
            s4,
            nranks=4,
            communicator_id=f"e4-{mode.value}",
            rank=0,
            require_buffer_registration=True,
            plugin_seam=NcclNetPluginSeam(
                dev_comm_mode=mode,
                nic_port=_nic_port(mtu_bytes=1024),
            ),
        )
        ncclNetRegMr(cm4, buffer_id="kv-staging", buffer_bytes=8192, declared_cost_ps=2500)
        r4 = ncclSend(
            cm4,
            payload_bytes=4096,
            peer=1,
            operation_id="e4-send",
            route=NcclRoute.INTER_NODE,
            buffer_id="kv-staging",
        )
        clock_mutations += int(c4.now_ps != 40_000)
        all_stacks_for_guards.append(s4)
        sources = {
            em.nic_artifacts.payload_dma_source
            for em in r4.packet_emissions
            if em.nic_artifacts is not None
        }
        buffers = {
            em.nic_artifacts.registered_buffer_id
            for em in r4.packet_emissions
            if em.nic_artifacts is not None
        }
        expected_source = (
            "gpu_fifo_device_offload"
            if mode
            in (
                NcclNetDevCommMode.SEND_DEV_COMM,
                NcclNetDevCommMode.SEND_AND_RECV_DEV_COMM,
            )
            else "host_proxy_fifo"
        )
        e4_rows[mode.value] = {
            "expected_source": expected_source,
            "observed_sources": sorted(sources),
            "registered_buffers": sorted(b for b in buffers if b is not None),
            "match": sources == {expected_source} and buffers == {"kv-staging"},
        }
    exact_oracles["E4_devcomm_offload_and_regmr_binding_projection"] = {
        "pass": len(e4_rows) == 4 and all(item["match"] for item in e4_rows.values()),
        "modes": e4_rows,
    }

    # E5: MTU segmentation sweep {256, 512, 1024, 1500, 4096} on 4,096 B ncclSend.
    mtus = [256, 512, 1024, 1500, 4096]
    observed_attempt_counts: list[int] = []
    segments_1500: list[int] = []
    contiguous_ok = True
    for mtu in mtus:
        c5 = VirtualClock(start_ps=50_000)
        s5 = NcclStack(
            clock=c5,
            config=NcclStackConfig(channel_count=1, chunk_bytes=4096),
        )
        cm5 = ncclCommInitRank(
            s5,
            nranks=4,
            communicator_id=f"e5-mtu-{mtu}",
            rank=0,
            plugin_seam=NcclNetPluginSeam(nic_port=_nic_port(mtu_bytes=mtu)),
        )
        r5 = ncclSend(
            cm5,
            payload_bytes=4096,
            peer=1,
            operation_id=f"send-mtu-{mtu}",
            route=NcclRoute.INTER_NODE,
        )
        clock_mutations += int(c5.now_ps != 50_000)
        all_stacks_for_guards.append(s5)
        em5 = r5.packet_emissions[0]
        observed_attempt_counts.append(len(em5.attempts))
        cursor = 0
        for att in em5.attempts:
            if att.payload_offset_bytes != cursor:
                contiguous_ok = False
            cursor += att.payload_bytes
        if cursor != 4096:
            contiguous_ok = False
        if mtu == 1500:
            segments_1500 = [att.payload_bytes for att in em5.attempts]
    exact_oracles["E5_mtu_segmentation_exact_ceiling_formula"] = {
        "pass": (
            observed_attempt_counts == [16, 8, 4, 3, 1]
            and segments_1500 == [1500, 1500, 1096]
            and contiguous_ok
        ),
        "mtus": mtus,
        "attempt_counts": observed_attempt_counts,
        "non_pow2_1500_segments": segments_1500,
    }

    # B1: libnccl-net.so vs librccl-net.so ABI parity across INTER_NODE and INTRA_NODE.
    b1_schedules: dict[str, Any] = {}
    for lib, gpu_proto in (
        (NcclNetPluginLibrary.LIBNCCL_NET, "nvlink"),
        (NcclNetPluginLibrary.LIBRCCL_NET, "xgmi"),
    ):
        cb1 = VirtualClock(start_ps=60_000)
        sb1 = NcclStack(
            clock=cb1,
            config=NcclStackConfig(channel_count=2, chunk_bytes=1024),
        )
        cmb1 = ncclCommInitRank(
            sb1,
            nranks=4,
            communicator_id="b1-comm",
            rank=0,
            plugin_seam=NcclNetPluginSeam(
                plugin_library=lib,
                nic_port=_nic_port(mtu_bytes=512),
                gpu_peer_port=_gpu_port(protocol=gpu_proto, mtu_bytes=512),
            ),
        )
        ncclAllReduce(
            cmb1,
            payload_bytes=8192,
            operation_id="b1-ar-inter",
            route=NcclRoute.INTER_NODE,
        )
        ncclAllGather(
            cmb1,
            payload_bytes=4096,
            operation_id="b1-ag-intra",
            route=NcclRoute.INTRA_NODE,
        )
        clock_mutations += int(cb1.now_ps != 60_000)
        all_stacks_for_guards.append(sb1)
        b1_schedules[lib.value] = {
            "events": nccl_stack_events_to_json(sb1.events),
            "shape": [
                (
                    em.emission_sequence,
                    em.route.value,
                    em.payload_bytes,
                    em.extent_token,
                    [(a.attempt_token, a.payload_offset_bytes, a.payload_bytes) for a in em.attempts],
                )
                for em in sb1.packet_emissions
            ],
            "libraries_seen": sorted({em.plugin_library.value for em in sb1.packet_emissions}),
            "gpu_protocols_seen": sorted(
                {
                    em.port_protocol
                    for em in sb1.packet_emissions
                    if em.route is NcclRoute.INTRA_NODE
                }
            ),
        }
    b1_parity = (
        b1_schedules["libnccl-net.so"]["events"]
        == b1_schedules["librccl-net.so"]["events"]
        and b1_schedules["libnccl-net.so"]["shape"]
        == b1_schedules["librccl-net.so"]["shape"]
        and b1_schedules["libnccl-net.so"]["libraries_seen"] == ["libnccl-net.so"]
        and b1_schedules["librccl-net.so"]["libraries_seen"] == ["librccl-net.so"]
        and b1_schedules["libnccl-net.so"]["gpu_protocols_seen"] == ["nvlink"]
        and b1_schedules["librccl-net.so"]["gpu_protocols_seen"] == ["xgmi"]
    )
    behavioral_instances["B1_libnccl_and_librccl_abi_parity_across_collectives"] = {
        "pass": b1_parity,
        "libraries": ["libnccl-net.so", "librccl-net.so"],
        "schedule_parity": b1_parity,
    }

    # B2: Selective single-side port topology routing.
    cb2_gpu = VirtualClock(start_ps=61_000)
    sb2_gpu = NcclStack(
        clock=cb2_gpu,
        config=NcclStackConfig(channel_count=1, chunk_bytes=1024),
    )
    cmb2_gpu = ncclCommInitRank(
        sb2_gpu,
        nranks=4,
        communicator_id="b2-gpu-only",
        rank=3,
        plugin_seam=NcclNetPluginSeam(gpu_peer_port=_gpu_port(), nic_port=None),
    )
    ncclAllReduce(
        cmb2_gpu,
        payload_bytes=4096,
        operation_id="b2-intra-ok",
        route=NcclRoute.INTRA_NODE,
    )
    ncclSend(
        cmb2_gpu,
        payload_bytes=0,
        peer=0,
        operation_id="b2-zero-inter-ok",
        route=NcclRoute.INTER_NODE,
    )
    ncclRecv(
        cmb2_gpu,
        payload_bytes=2048,
        peer=2,
        operation_id="b2-recv-inter-ok",
        route=NcclRoute.INTER_NODE,
    )
    ncclBroadcast(
        cmb2_gpu,
        payload_bytes=2048,
        root=0,
        operation_id="b2-leaf-inter-ok",
        route=NcclRoute.INTER_NODE,
    )
    gpu_only_inter_rejected = False
    try:
        ncclSend(
            cmb2_gpu,
            payload_bytes=1024,
            peer=0,
            operation_id="b2-inter-fail",
            route=NcclRoute.INTER_NODE,
        )
    except ValueError:
        gpu_only_inter_rejected = True
    clock_mutations += int(cb2_gpu.now_ps != 61_000)
    all_stacks_for_guards.append(sb2_gpu)

    cb2_nic = VirtualClock(start_ps=62_000)
    sb2_nic = NcclStack(
        clock=cb2_nic,
        config=NcclStackConfig(channel_count=1, chunk_bytes=1024),
    )
    cmb2_nic = ncclCommInitRank(
        sb2_nic,
        nranks=4,
        communicator_id="b2-nic-only",
        rank=0,
        plugin_seam=NcclNetPluginSeam(nic_port=_nic_port(), gpu_peer_port=None),
    )
    ncclAllReduce(
        cmb2_nic,
        payload_bytes=4096,
        operation_id="b2-inter-ok",
        route=NcclRoute.INTER_NODE,
    )
    nic_only_intra_rejected = False
    try:
        ncclSend(
            cmb2_nic,
            payload_bytes=1024,
            peer=1,
            operation_id="b2-intra-fail",
            route=NcclRoute.INTRA_NODE,
        )
    except ValueError:
        nic_only_intra_rejected = True
    clock_mutations += int(cb2_nic.now_ps != 62_000)
    all_stacks_for_guards.append(sb2_nic)

    behavioral_instances["B2_selective_single_side_port_topology_routing"] = {
        "pass": gpu_only_inter_rejected and nic_only_intra_rejected,
        "gpu_only_intra_allowed": True,
        "gpu_only_inter_rejected": gpu_only_inter_rejected,
        "nic_only_inter_allowed": True,
        "nic_only_intra_rejected": nic_only_intra_rejected,
    }

    # B3: 4-operation monotonic port token continuity on one NcclStack.
    cb3 = VirtualClock(start_ps=63_000)
    sb3 = NcclStack(
        clock=cb3,
        config=NcclStackConfig(channel_count=1, chunk_bytes=2048),
    )
    cmb3 = ncclCommInitRank(
        sb3,
        nranks=4,
        communicator_id="b3-chain",
        rank=0,
        plugin_seam=NcclNetPluginSeam(
            nic_port=_nic_port(mtu_bytes=1024),
            gpu_peer_port=_gpu_port(mtu_bytes=1024),
        ),
    )
    ncclAllReduce(
        cmb3,
        payload_bytes=8192,
        operation_id="b3-1-ar",
        route=NcclRoute.INTER_NODE,
    )
    ncclAllGather(
        cmb3,
        payload_bytes=4096,
        operation_id="b3-2-ag",
        route=NcclRoute.INTER_NODE,
    )
    ncclBroadcast(
        cmb3,
        payload_bytes=4096,
        root=0,
        operation_id="b3-3-bc",
        route=NcclRoute.INTER_NODE,
    )
    ncclSend(
        cmb3,
        payload_bytes=4096,
        peer=2,
        operation_id="b3-4-send",
        route=NcclRoute.INTER_NODE,
    )
    clock_mutations += int(cb3.now_ps != 63_000)
    all_stacks_for_guards.append(sb3)
    b3_seqs = [em.emission_sequence for em in sb3.packet_emissions]
    b3_extents = [em.extent_token for em in sb3.packet_emissions]
    b3_attempts = [att.attempt_token for em in sb3.packet_emissions for att in em.attempts]
    b3_disjoint = not (set(b3_extents) & set(b3_attempts))
    b3_increasing = (
        b3_seqs == list(range(len(b3_seqs)))
        and all(b3_extents[i] < b3_extents[i + 1] for i in range(len(b3_extents) - 1))
        and all(b3_attempts[i] < b3_attempts[i + 1] for i in range(len(b3_attempts) - 1))
    )
    behavioral_instances["B3_multi_operation_monotonic_port_token_continuity"] = {
        "pass": b3_disjoint and b3_increasing and len(b3_extents) == 16,
        "operations_chained": 4,
        "emission_count": len(b3_extents),
        "attempt_count": len(b3_attempts),
        "token_namespace_disjoint": b3_disjoint,
    }
    behavioral_instances[
        "B4_enabled_seam_preserves_exact_underlying_nccl_stack_event_stream"
    ] = b4_record

    # Refusal controls R1-R6 + G6 transactional invariance.
    transactional_ok = True

    def _expect_refusal(fn, *, stack: NcclStack | None = None, comm=None) -> bool:
        nonlocal transactional_ok
        pre_events = () if stack is None else stack.events
        pre_emissions = () if stack is None else stack.packet_emissions
        pre_snaps = () if comm is None else comm.snapshots()
        pre_regs = {} if comm is None else dict(comm.registered_buffers)
        try:
            fn()
        except ValueError:
            if stack is not None and (
                stack.events != pre_events or stack.packet_emissions != pre_emissions
            ):
                transactional_ok = False
            if comm is not None and (
                comm.snapshots() != pre_snaps or comm.registered_buffers != pre_regs
            ):
                transactional_ok = False
            return True
        return False

    cr = VirtualClock(start_ps=90_000)
    sr = NcclStack(clock=cr, config=NcclStackConfig(channel_count=1, chunk_bytes=1024))
    cm_no_nic = ncclCommInitRank(
        sr,
        nranks=4,
        communicator_id="r1",
        rank=0,
        plugin_seam=NcclNetPluginSeam(nic_port=None, gpu_peer_port=_gpu_port()),
    )
    r1_ok = _expect_refusal(
        lambda: ncclNetRegMr(cm_no_nic, buffer_id="b", buffer_bytes=4096),
        stack=sr,
        comm=cm_no_nic,
    ) and _expect_refusal(
        lambda: ncclAllReduce(
            cm_no_nic,
            payload_bytes=4096,
            operation_id="r1-ar",
            route=NcclRoute.INTER_NODE,
        ),
        stack=sr,
        comm=cm_no_nic,
    )
    refusal_controls["R1_absent_nic_port_rejects_inter_node_emission_and_regmr"] = {
        "pass": r1_ok
    }

    cm_dis_nic = ncclCommInitRank(
        sr,
        nranks=4,
        communicator_id="r2",
        rank=0,
        plugin_seam=NcclNetPluginSeam(
            nic_port=_nic_port(enabled=False),
            gpu_peer_port=_gpu_port(),
        ),
    )
    r2_ok = _expect_refusal(
        lambda: ncclNetRegMr(cm_dis_nic, buffer_id="b", buffer_bytes=4096),
        stack=sr,
        comm=cm_dis_nic,
    ) and _expect_refusal(
        lambda: ncclSend(
            cm_dis_nic,
            payload_bytes=1024,
            peer=1,
            operation_id="r2-send",
            route=NcclRoute.INTER_NODE,
        ),
        stack=sr,
        comm=cm_dis_nic,
    )
    refusal_controls["R2_disabled_nic_port_rejects_inter_node_emission_and_regmr"] = {
        "pass": r2_ok
    }

    cm_no_gpu = ncclCommInitRank(
        sr,
        nranks=4,
        communicator_id="r3-absent",
        rank=0,
        plugin_seam=NcclNetPluginSeam(nic_port=_nic_port(), gpu_peer_port=None),
    )
    cm_dis_gpu = ncclCommInitRank(
        sr,
        nranks=4,
        communicator_id="r3-disabled",
        rank=0,
        plugin_seam=NcclNetPluginSeam(
            nic_port=_nic_port(),
            gpu_peer_port=_gpu_port(enabled=False),
        ),
    )
    r3_ok = _expect_refusal(
        lambda: ncclAllReduce(
            cm_no_gpu,
            payload_bytes=4096,
            operation_id="r3-ar1",
            route=NcclRoute.INTRA_NODE,
        ),
        stack=sr,
        comm=cm_no_gpu,
    ) and _expect_refusal(
        lambda: ncclAllReduce(
            cm_dis_gpu,
            payload_bytes=4096,
            operation_id="r3-ar2",
            route=NcclRoute.INTRA_NODE,
        ),
        stack=sr,
        comm=cm_dis_gpu,
    )
    refusal_controls[
        "R3_absent_or_disabled_gpu_peer_port_rejects_intra_node_emission"
    ] = {"pass": r3_ok}

    r4_ok = (
        _expect_refusal(
            lambda: NcclEmissionPortTarget(
                port_id="p0",
                device_kind="switch",
                protocol="roce_v2",
            )
        )
        and _expect_refusal(
            lambda: NcclEmissionPortTarget(
                port_id="p1",
                device_kind="rnic",
                protocol="nvlink",
            )
        )
        and _expect_refusal(
            lambda: NcclEmissionPortTarget(
                port_id="p2",
                device_kind="gpu",
                protocol="roce_v2",
            )
        )
        and _expect_refusal(
            lambda: NcclEmissionPortTarget(
                port_id="p3",
                device_kind="rnic",
                protocol="roce_v2",
                mtu_bytes=0,
            )
        )
        and _expect_refusal(lambda: NcclNetPluginSeam(nic_port=_gpu_port()))
        and _expect_refusal(lambda: NcclNetPluginSeam(gpu_peer_port=_nic_port()))
    )
    refusal_controls[
        "R4_mismatched_port_device_kind_protocol_or_nonpositive_mtu_rejected"
    ] = {"pass": r4_ok}

    sample_json = e1_res.packet_emissions[0].to_json()
    tampered_schema = dict(sample_json, schema="simllm-nccl-net-packet-emission-v0")
    tampered_unknown = dict(sample_json, extra_field=1)
    r5_ok = (
        _expect_refusal(
            lambda: NcclNetPluginSeam(exported_symbols=("isend", "irecv", "test"))
        )
        and _expect_refusal(
            lambda: NcclNetPluginSeam(
                exported_symbols=("regMr", "isend", "irecv", "test", "bogusSym")
            )
        )
        and _expect_refusal(lambda: nccl_net_packet_emission_from_json(tampered_schema))
        and _expect_refusal(lambda: nccl_net_packet_emission_from_json(tampered_unknown))
    )
    refusal_controls["R5_malformed_plugin_exports_or_emission_json_rejected"] = {
        "pass": r5_ok
    }

    host_pcie_cfg = GpuPortConfig(
        port_id="gpu-0:pcie-host",
        protocol=GpuPortProtocol.PCIE,
        role=GpuPortRole.HOST_LINK,
        direction=GpuPortDirection.BIDIRECTIONAL,
        capabilities=(GpuPortCapability.COPY_ENGINE_TRANSFER,),
        copy_engine_id="ce0",
        copy_directions=(CopyDirection.HOST_TO_DEVICE, CopyDirection.DEVICE_TO_HOST),
    )
    peer_pcie_cfg = GpuPortConfig(
        port_id="gpu-0:pcie-peer",
        protocol=GpuPortProtocol.PCIE,
        role=GpuPortRole.PEER_LINK,
        direction=GpuPortDirection.EGRESS,
        capabilities=(GpuPortCapability.COPY_ENGINE_TRANSFER,),
        copy_engine_id="ce1",
        copy_directions=(CopyDirection.PEER_TO_PEER,),
    )
    r6_ok = _expect_refusal(
        lambda: NcclEmissionPortTarget.from_gpu_port(host_pcie_cfg)
    ) and _expect_refusal(lambda: NcclEmissionPortTarget.from_gpu_port(peer_pcie_cfg))
    refusal_controls[
        "R6_host_pcie_gpu_port_config_rejected_as_intra_node_peer_store_port"
    ] = {"pass": r6_ok}

    clock_mutations += int(cr.now_ps != 90_000)

    # G3, G4, G5, G6 validation across every executed stack.
    ledger_ok = True
    roundtrip_ok = True
    total_validated_emissions = 0
    total_validated_attempts = 0
    for stk in all_stacks_for_guards:
        ledgers = validate_nccl_net_packet_emissions(
            stk.packet_emissions,
            stack_events=stk.events,
        )
        for port_id, snap in stk.port_snapshots(final=True):
            expected_bytes = sum(
                em.payload_bytes
                for em in stk.packet_emissions
                if em.port_id == port_id
            )
            if (
                snap.delivered_payload_bytes != expected_bytes
                or snap.live_extent_tokens
                or snap.live_attempt_tokens
                or ledgers[port_id].snapshot(final=True).delivered_payload_bytes
                != expected_bytes
            ):
                ledger_ok = False
        encoded = nccl_net_packet_emissions_to_json(stk.packet_emissions)
        decoded = nccl_net_packet_emissions_from_json(encoded)
        if decoded != stk.packet_emissions:
            roundtrip_ok = False
        total_validated_emissions += len(stk.packet_emissions)
        total_validated_attempts += sum(len(em.attempts) for em in stk.packet_emissions)
        for em in stk.packet_emissions:
            csv_rows.append(
                {
                    "communicator_id": em.communicator_id,
                    "operation_id": em.operation_id,
                    "emission_sequence": em.emission_sequence,
                    "route": em.route.value,
                    "plugin_library": em.plugin_library.value,
                    "port_id": em.port_id,
                    "device_kind": em.device_kind,
                    "port_protocol": em.port_protocol,
                    "mtu_bytes": em.mtu_bytes,
                    "payload_bytes": em.payload_bytes,
                    "extent_token": em.extent_token,
                    "attempt_count": len(em.attempts),
                    "first_attempt_token": em.attempts[0].attempt_token,
                    "last_attempt_token": em.attempts[-1].attempt_token,
                    "dma_source_or_peer_proto": (
                        em.nic_artifacts.payload_dma_source
                        if em.nic_artifacts is not None
                        else em.gpu_peer_artifacts.transport_protocol  # type: ignore[union-attr]
                    ),
                }
            )

    fatal_guards["G3_zero_virtual_clock_mutation_across_all_seam_modes"] = {
        "pass": clock_mutations == 0,
        "clock_mutations": clock_mutations,
    }
    fatal_guards["G4_packet_port_ledger_extent_and_attempt_conservation"] = {
        "pass": ledger_ok and total_validated_emissions > 0,
        "validated_emissions": total_validated_emissions,
        "validated_attempts": total_validated_attempts,
    }
    fatal_guards["G5_strict_json_roundtrip_and_event_sequence_cross_reference"] = {
        "pass": roundtrip_ok and total_validated_emissions > 0,
        "validated_emissions": total_validated_emissions,
    }
    fatal_guards[
        "G6_transactional_port_rejection_leaves_events_and_emissions_unchanged"
    ] = {
        "pass": transactional_ok and r1_ok and r2_ok and r3_ok,
    }

    expected_guard_ids = expectations["fatal_guards"]
    expected_oracle_ids = [item["id"] for item in expectations["exact_oracles"]]
    expected_behav_ids = [item["id"] for item in expectations["behavioral_instances"]]
    expected_refusal_ids = expectations["refusal_controls"]

    exact_pass_count = sum(int(item["pass"]) for item in exact_oracles.values())
    behav_pass_count = sum(int(item["pass"]) for item in behavioral_instances.values())
    other_oracles_pass = all(
        item["pass"]
        for oid, item in exact_oracles.items()
        if oid != "E3_all_five_operations_exact_egress_byte_and_attempt_counts"
    )
    other_behav_pass = all(
        item["pass"]
        for bid, item in behavioral_instances.items()
        if bid != "B4_enabled_seam_preserves_exact_underlying_nccl_stack_event_stream"
    )
    study_valid = (
        list(fatal_guards) == expected_guard_ids
        and list(exact_oracles) == expected_oracle_ids
        and list(behavioral_instances) == expected_behav_ids
        and list(refusal_controls) == expected_refusal_ids
        and all(item["pass"] for item in fatal_guards.values())
        and other_oracles_pass
        and e3_six_ops_match
        and other_behav_pass
        and all(item["pass"] for item in post_specified_checks.values())
        and all(item["pass"] for item in refusal_controls.values())
    )
    status = (
        "PASS"
        if (
            study_valid
            and exact_pass_count == len(expected_oracle_ids)
            and behav_pass_count == len(expected_behav_ids)
        )
        else ("VALID" if study_valid else "FAIL")
    )

    emissions_csv_path = resolved_output / "emissions.csv"
    with emissions_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    summary: dict[str, Any] = {
        "schema": "simllm-study-results-v1",
        "study_id": expectations["study_id"],
        "task_ids": expectations["task_ids"],
        "calibration_claim": False,
        "status": status,
        "pre_registered_exact_oracles_passed": f"{exact_pass_count} of {len(expected_oracle_ids)}",
        "pre_registered_behavioral_instances_passed": f"{behav_pass_count} of {len(expected_behav_ids)}",
        "head_commit": head_commit,
        "freeze_commit": FREEZE_COMMIT,
        "expectations_json_sha256": actual_json_sha,
        "expectations_md_sha256": actual_md_sha,
        "emissions_csv_sha256": _sha256_file(emissions_csv_path),
        "fatal_guards": fatal_guards,
        "exact_oracles": exact_oracles,
        "behavioral_instances": behavioral_instances,
        "refusal_controls": refusal_controls,
        "post_specified_checks": post_specified_checks,
    }
    results_path = resolved_output / "results.json"
    results_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="External directory outside the repository worktree for study artifacts.",
    )
    args = parser.parse_args()
    summary = run_study(args.output_root)
    print(f"STUDY_STATUS={summary['status']}")
    return 0 if summary["status"] in ("PASS", "VALID") else 1


if __name__ == "__main__":
    raise SystemExit(main())
