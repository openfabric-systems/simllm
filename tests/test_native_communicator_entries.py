"""Unit tests for VLLM-20 and SGL-14 native COMP communicator stack entries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from simllm.adapters.sglang import (
    SimGroupCoordinator as SglangSimGroupCoordinator,
)
from simllm.adapters.sglang.communicator import (
    coordinator_event_to_json,
)
from simllm.adapters.vllm import (
    FLOAT32,
    ShapeTensor,
)
from simllm.adapters.vllm import (
    SimGroupCoordinator as VllmSimGroupCoordinator,
)
from simllm.compute import (
    NcclRoute,
    NcclStack,
    NcclStackConfig,
    nccl_stack_events_from_json,
    nccl_stack_events_to_json,
    ncclAllGather,
    ncclAllReduce,
    ncclBroadcast,
    ncclCommInitRank,
    ncclNetRegMr,
    ncclRecv,
    ncclSend,
    validate_nccl_stack_events,
)
from simllm.core import CollectiveWork, VirtualClock

ROOT = Path(__file__).parents[1]
STUDY_DIR = ROOT / "examples" / "native_communicator_entries_v1"
EXPECTED_FROZEN_SHA256 = (
    "1b79719a422cafeaca1e2ab57982721d2d45aafee6ede07c97b07cc281df8559"
)


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_frozen_expectations_sha256() -> None:
    exp_path = STUDY_DIR / "expectations.json"
    assert _lf_sha256(exp_path) == EXPECTED_FROZEN_SHA256
    payload = json.loads(exp_path.read_text(encoding="utf-8"))
    assert payload["task_ids"] == ["VLLM-20", "SGL-14"]
    assert payload["pre_registered"] is True
    assert payload["calibration_claim"] is False


@pytest.mark.parametrize("route", (NcclRoute.INTRA_NODE, NcclRoute.INTER_NODE))
def test_native_comp_entries_zero_and_non_divisible_payloads_conserve_bytes_and_causality(
    route: NcclRoute,
) -> None:
    clock = VirtualClock(start_ps=500_000)
    cfg = NcclStackConfig(
        channel_count=2,
        chunk_bytes=16,
        fifo_slots_per_channel=2,
        warps_per_channel=2,
    )
    stack = NcclStack(clock=clock, config=cfg)
    comm = ncclCommInitRank(stack, nranks=4, communicator_id="tp", rank=1)

    for payload in (0, 1, 7, 10, 13, 65, 1031):
        ag = ncclAllGather(
            comm, payload_bytes=payload, operation_id=f"ag:{payload}", route=route
        )
        assert ag.events[0].function == "ncclAllGather"
        assert ag.plan.wire_bytes == (0 if payload == 0 else 3 * payload)
        assert sum(chunk.byte_count for chunk in ag.plan.chunks) == ag.plan.wire_bytes

        bc = ncclBroadcast(
            comm,
            payload_bytes=payload,
            root=0,
            operation_id=f"bc:{payload}",
            route=route,
        )
        assert bc.events[0].function == "ncclBroadcast"
        assert bc.events[0].receive_peer_rank == 0
        assert bc.events[0].send_peer_rank == 2
        assert bc.plan.wire_bytes == payload
        assert sum(chunk.byte_count for chunk in bc.plan.chunks) == payload

        sd = ncclSend(
            comm,
            payload_bytes=payload,
            peer=3,
            operation_id=f"sd:{payload}",
            route=route,
        )
        assert sd.events[0].function == "ncclSend"
        assert sd.events[0].send_peer_rank == 3
        assert sd.events[0].receive_peer_rank is None
        assert any(ev.function == "runSend" for ev in sd.events)
        assert sum(chunk.byte_count for chunk in sd.plan.chunks) == payload

        rv = ncclRecv(
            comm,
            payload_bytes=payload,
            peer=2,
            operation_id=f"rv:{payload}",
            route=route,
        )
        assert rv.events[0].function == "ncclRecv"
        assert rv.events[0].receive_peer_rank == 2
        assert rv.events[0].send_peer_rank is None
        assert any(ev.function == "runRecv" for ev in rv.events)
        if route is NcclRoute.INTER_NODE and payload > 0:
            funcs = {ev.function for ev in rv.events}
            assert {"recvProxyProgress", "ncclNet.irecv", "wrap_ibv_post_recv"} <= funcs
        assert sum(chunk.byte_count for chunk in rv.plan.chunks) == payload

    validate_nccl_stack_events(stack.events)
    assert nccl_stack_events_from_json(nccl_stack_events_to_json(stack.events)) == stack.events
    assert clock.now_ps == 500_000


@pytest.mark.parametrize("route", (NcclRoute.INTRA_NODE, NcclRoute.INTER_NODE))
def test_broadcast_root_interior_and_leaf_peer_roles(route: NcclRoute) -> None:
    expected_peers = {
        2: (3, None),  # root
        3: (0, 2),  # interior
        0: (1, 3),  # interior
        1: (None, 0),  # leaf
    }
    for rank, (exp_send, exp_recv) in expected_peers.items():
        clock = VirtualClock(start_ps=42_000)
        group = VllmSimGroupCoordinator(
            group_name="tp",
            ranks=(10, 20, 30, 40),
            rank=10 * (rank + 1),
            local_rank=rank,
            clock=clock,
            route=route,
            stack_config=NcclStackConfig(
                channel_count=1,
                chunk_bytes=8,
                fifo_slots_per_channel=2,
            ),
        )
        tensor = ShapeTensor((5,), dtype=FLOAT32, element_size_bytes=4)
        out = group.broadcast(tensor, src=2)
        assert out is tensor
        ev = group.events[0]
        assert ev.stack_disposition == "entered"
        assert ev.stack_events[0].function == "ncclBroadcast"
        assert ev.stack_events[0].send_peer_rank == exp_send
        assert ev.stack_events[0].receive_peer_rank == exp_recv
        validate_nccl_stack_events(group.stack_events)


def test_vllm_and_sglang_native_entries_and_output_list_parity() -> None:
    cfg = NcclStackConfig(
        channel_count=2,
        chunk_bytes=16,
        fifo_slots_per_channel=2,
        warps_per_channel=2,
    )
    vllm = VllmSimGroupCoordinator(
        group_name="tp",
        ranks=(100, 101, 102, 103),
        rank=101,
        local_rank=1,
        clock=VirtualClock(start_ps=99_000),
        route=NcclRoute.INTER_NODE,
        stack_config=cfg,
    )
    sgl = SglangSimGroupCoordinator(
        group_name="tp",
        ranks=(100, 101, 102, 103),
        rank=101,
        local_rank=1,
        clock=VirtualClock(start_ps=99_000),
        route=NcclRoute.INTER_NODE,
        stack_config=cfg,
    )
    # Prime 13-byte payload (unservable by ncclAllReduce ring validator) and 0-byte payload.
    odd = ShapeTensor((13,), element_size_bytes=1)
    zero = ShapeTensor((0, 7), element_size_bytes=2)

    assert vllm.all_gather(odd, dim=0).shape == (52,)
    assert sgl.all_gather(odd, dim=0).shape == (52,)
    assert vllm.broadcast(zero, src=3) is zero
    assert sgl.broadcast(zero, src=3) is zero
    assert vllm.send(odd, dst=0) is None
    assert sgl.send(odd, dst=0) is None
    assert vllm.recv((13,), FLOAT32, src=2).shape == (13,)
    assert sgl.recv((13,), FLOAT32, src=2).shape == (13,)

    assert vllm.events == sgl.events
    assert vllm.stack_events == sgl.stack_events
    assert [ev.stack_events[0].function for ev in vllm.events] == [
        "ncclAllGather",
        "ncclBroadcast",
        "ncclSend",
        "ncclRecv",
    ]
    assert vllm.events[2].work == CollectiveWork("send", (101, 100), 13, "p2p")
    assert vllm.events[3].work == CollectiveWork("recv", (102, 101), 52, "p2p")

    # SGLang output_tensor_list form matches ordinary all_gather native lowering.
    sgl_a = SglangSimGroupCoordinator(
        group_name="tp",
        ranks=(0, 1, 2, 3),
        rank=0,
        local_rank=0,
        clock=VirtualClock(start_ps=77_000),
        stack_config=cfg,
    )
    sgl_b = SglangSimGroupCoordinator(
        group_name="tp",
        ranks=(0, 1, 2, 3),
        rank=0,
        local_rank=0,
        clock=VirtualClock(start_ps=77_000),
        stack_config=cfg,
    )
    sgl_a.all_gather(odd, dim=0)
    parts = [odd.new_empty(odd.shape) for _ in range(4)]
    assert sgl_b.all_gather(odd, dim=0, output_tensor_list=parts) is None
    assert coordinator_event_to_json(sgl_a.events[0]) == coordinator_event_to_json(
        sgl_b.events[0]
    )


def test_compatibility_off_path_preserves_legacy_lowering_and_domain_refusal() -> None:
    compat = SglangSimGroupCoordinator(
        group_name="tp",
        ranks=(0, 1, 2, 3),
        rank=0,
        local_rank=0,
        clock=VirtualClock(start_ps=123_000),
        stack_config=NcclStackConfig(
            channel_count=1,
            chunk_bytes=4,
            fifo_slots_per_channel=2,
        ),
        native_stack_entries=False,
    )
    with pytest.raises(ValueError, match="payload_bytes must divide evenly"):
        compat.all_gather(ShapeTensor((5,), element_size_bytes=2), dim=0)
    assert compat.events == ()

    compat.broadcast(ShapeTensor((0,), element_size_bytes=4), src=0)
    assert compat.events[0].stack_disposition == "zero_payload_bypass"
    assert compat.events[0].stack_events == ()

    tensor = ShapeTensor((4, 8), dtype=FLOAT32, element_size_bytes=4)
    compat.all_gather(tensor, dim=1)
    compat.send(tensor, dst=1)
    compat.recv((4, 8), FLOAT32, src=1)
    assert [ev.stack_events[0].function for ev in compat.events[1:]] == [
        "ncclAllReduce",
        "ncclAllReduce",
        "ncclAllReduce",
    ]


def test_registration_gate_enforced_across_all_five_entries() -> None:
    stack = NcclStack(
        clock=VirtualClock(start_ps=10_000),
        config=NcclStackConfig(channel_count=2, chunk_bytes=4, fifo_slots_per_channel=2),
    )
    comm = ncclCommInitRank(
        stack,
        nranks=2,
        communicator_id="reg-tp",
        rank=0,
        require_buffer_registration=True,
    )
    before = len(stack.events)
    for fn, kwargs in (
        (ncclAllReduce, {"payload_bytes": 16}),
        (ncclAllGather, {"payload_bytes": 7}),
        (ncclBroadcast, {"payload_bytes": 7, "root": 0}),
        (ncclSend, {"payload_bytes": 7, "peer": 1}),
        (ncclRecv, {"payload_bytes": 7, "peer": 1}),
    ):
        with pytest.raises(ValueError, match="requires buffer registration"):
            fn(comm, operation_id="op", route=NcclRoute.INTER_NODE, **kwargs)
        with pytest.raises(ValueError, match="not registered"):
            fn(
                comm,
                operation_id="op",
                route=NcclRoute.INTER_NODE,
                buffer_id="buf0",
                **kwargs,
            )
    assert len(stack.events) == before

    ncclNetRegMr(comm, buffer_id="buf0", buffer_bytes=64, declared_cost_ps=1_000)
    for idx, (fn, kwargs) in enumerate(
        (
            (ncclAllReduce, {"payload_bytes": 16}),
            (ncclAllGather, {"payload_bytes": 7}),
            (ncclBroadcast, {"payload_bytes": 7, "root": 0}),
            (ncclSend, {"payload_bytes": 7, "peer": 1}),
            (ncclRecv, {"payload_bytes": 7, "peer": 1}),
        )
    ):
        res = fn(
            comm,
            operation_id=f"op:{idx}",
            route=NcclRoute.INTER_NODE,
            buffer_id="buf0",
            **kwargs,
        )
        assert res.events
    validate_nccl_stack_events(stack.events)
