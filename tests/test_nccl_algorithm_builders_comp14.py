"""Unit tests for COMP-14 optional NCCL collective algorithm builders."""

from __future__ import annotations

import pytest
from test_gpu_model import nvlink_architecture

from simllm.compute import (
    NCCL_PAIRWISE_ALLTOALL_EGRESS_IMPLEMENTATION,
    NCCL_RING_ALLGATHER_EGRESS_IMPLEMENTATION,
    NCCL_RING_EGRESS_IMPLEMENTATION,
    NCCL_RING_REDUCESCATTER_EGRESS_IMPLEMENTATION,
    NCCL_TREE_ALLREDUCE_EGRESS_IMPLEMENTATION,
    CtaTrace,
    GpuTask,
    GpuTaskKind,
    KernelLaunch,
    PipelineKind,
    SassInstruction,
    SassWarpTrace,
    SmSchedulerModel,
    nccl_allgather_egress_bytes,
    nccl_alltoall_egress_bytes,
    nccl_btree_neighbors,
    nccl_collective_egress_bytes,
    nccl_collective_launch,
    nccl_collective_task,
    nccl_double_binary_tree_neighbors,
    nccl_pairwise_alltoall_launch,
    nccl_reducescatter_egress_bytes,
    nccl_ring_allgather_launch,
    nccl_ring_allreduce_launch,
    nccl_ring_allreduce_task,
    nccl_ring_egress_bytes,
    nccl_ring_reducescatter_launch,
    nccl_tree_allreduce_launch,
    nccl_tree_egress_bytes,
)


def _compute_task(task_id: str = "alu") -> GpuTask:
    ins = tuple(
        SassInstruction(opcode="ALU", pipeline=PipelineKind.ALU) for _ in range(64)
    )
    launch = KernelLaunch(
        implementation_id="alu-2x64",
        trace_id="alu-2x64-trace",
        grid_blocks=2,
        threads_per_block=32,
        registers_per_thread=0,
        static_shared_memory_bytes=0,
        dynamic_shared_memory_bytes=0,
        cta_traces=(
            CtaTrace(
                trace_class_id="alu-cta",
                block_ids=(0, 1),
                warp_traces=(SassWarpTrace(warp_id=0, instructions=ins),),
            ),
        ),
    )
    return GpuTask(task_id=task_id, kind=GpuTaskKind.COMPUTE, launch=launch)


@pytest.mark.parametrize("world_size", (2, 4, 8))
def test_ring_allreduce_selector_and_default_preserve_exact_baseline_identity(world_size):
    model = SmSchedulerModel(nvlink_architecture(sm_count=2))
    direct = nccl_ring_allreduce_launch(
        payload_bytes=65_536,
        world_size=world_size,
        channels=2,
        chunk_bytes=64,
        warps_per_channel=4,
    )
    omitted = nccl_collective_launch(
        payload_bytes=65_536,
        world_size=world_size,
        channels=2,
        chunk_bytes=64,
        warps_per_channel=4,
    )
    explicit = nccl_collective_launch(
        collective="all-reduce",
        algorithm="ring",
        payload_bytes=65_536,
        world_size=world_size,
        channels=2,
        chunk_bytes=64,
        warps_per_channel=4,
    )
    assert omitted == direct
    assert explicit == direct
    assert NCCL_RING_EGRESS_IMPLEMENTATION in explicit.implementation_id
    assert model.estimate(omitted) == model.estimate(direct)
    assert model.estimate(explicit) == model.estimate(direct)

    compute = _compute_task()
    t_direct = nccl_ring_allreduce_task(
        task_id="net",
        payload_bytes=65_536,
        world_size=world_size,
        channels=2,
        chunk_bytes=64,
        warps_per_channel=4,
    )
    t_omitted = nccl_collective_task(
        task_id="net",
        payload_bytes=65_536,
        world_size=world_size,
        channels=2,
        chunk_bytes=64,
        warps_per_channel=4,
    )
    t_explicit = nccl_collective_task(
        task_id="net",
        collective="all-reduce",
        algorithm="ring",
        payload_bytes=65_536,
        world_size=world_size,
        channels=2,
        chunk_bytes=64,
        warps_per_channel=4,
    )
    assert model.estimate_concurrent((t_omitted, compute)) == model.estimate_concurrent(
        (t_direct, compute)
    )
    assert model.estimate_concurrent((compute, t_explicit)) == model.estimate_concurrent(
        (compute, t_direct)
    )


@pytest.mark.parametrize("world_size", (2, 3, 4, 6, 8, 12, 16, 32, 64))
def test_double_binary_tree_topology_and_cluster_byte_conservation(world_size):
    payload = 393_216
    nbrs = {r: nccl_btree_neighbors(world_size, r) for r in range(world_size)}
    seen = {0}
    stack = [0]
    while stack:
        cur = stack.pop()
        for child in nbrs[cur][1:]:
            if child is not None:
                assert nbrs[child][0] == cur
                assert child not in seen
                seen.add(child)
                stack.append(child)
    assert len(seen) == world_size

    # Complementary tree T1 also forms a spanning binary tree over 0..W-1.
    t1_nbrs = {
        r: nccl_double_binary_tree_neighbors(world_size, r)[1] for r in range(world_size)
    }
    roots_t1 = [r for r, (u, _, _) in t1_nbrs.items() if u is None]
    assert roots_t1 == [world_size - 1]

    total_tree = sum(
        nccl_tree_egress_bytes(payload_bytes=payload, world_size=world_size, rank=r)
        for r in range(world_size)
    )
    total_ring = world_size * nccl_ring_egress_bytes(
        payload_bytes=payload, world_size=world_size
    )
    assert total_tree == 2 * (world_size - 1) * payload == total_ring


def test_reducescatter_allgather_tree_and_alltoall_closed_forms_and_estimates():
    model = SmSchedulerModel(nvlink_architecture(sm_count=2))
    payload = 393_216
    for world_size in (2, 4, 8, 16, 32, 64):
        rs_bytes = nccl_reducescatter_egress_bytes(
            payload_bytes=payload, world_size=world_size
        )
        ag_bytes = nccl_allgather_egress_bytes(
            payload_bytes=payload, world_size=world_size
        )
        ar_bytes = nccl_ring_egress_bytes(payload_bytes=payload, world_size=world_size)
        a2a_bytes = nccl_alltoall_egress_bytes(
            payload_bytes=payload, world_size=world_size
        )
        assert rs_bytes == ag_bytes == a2a_bytes == (world_size - 1) * (payload // world_size)
        assert rs_bytes + ag_bytes == ar_bytes

    rs_launch = nccl_collective_launch(
        collective="reduce-scatter",
        algorithm="ring",
        payload_bytes=65_536,
        world_size=4,
        channels=2,
        chunk_bytes=64,
        warps_per_channel=4,
    )
    ag_launch = nccl_collective_launch(
        collective="all-gather",
        algorithm="ring",
        payload_bytes=65_536,
        world_size=4,
        channels=2,
        chunk_bytes=64,
        warps_per_channel=4,
    )
    tree_launch = nccl_collective_launch(
        collective="all-reduce",
        algorithm="tree",
        payload_bytes=65_536,
        world_size=4,
        channels=2,
        chunk_bytes=64,
        warps_per_channel=4,
    )
    a2a_launch = nccl_collective_launch(
        collective="all-to-all",
        algorithm="pairwise",
        payload_bytes=65_536,
        world_size=4,
        channels=2,
        chunk_bytes=64,
        warps_per_channel=4,
    )
    assert NCCL_RING_REDUCESCATTER_EGRESS_IMPLEMENTATION in rs_launch.implementation_id
    assert NCCL_RING_ALLGATHER_EGRESS_IMPLEMENTATION in ag_launch.implementation_id
    assert NCCL_TREE_ALLREDUCE_EGRESS_IMPLEMENTATION in tree_launch.implementation_id
    assert NCCL_PAIRWISE_ALLTOALL_EGRESS_IMPLEMENTATION in a2a_launch.implementation_id
    assert rs_launch == nccl_ring_reducescatter_launch(
        payload_bytes=65_536, world_size=4, channels=2, chunk_bytes=64, warps_per_channel=4
    )
    assert ag_launch == nccl_ring_allgather_launch(
        payload_bytes=65_536, world_size=4, channels=2, chunk_bytes=64, warps_per_channel=4
    )
    assert tree_launch == nccl_tree_allreduce_launch(
        payload_bytes=65_536, world_size=4, channels=2, chunk_bytes=64, warps_per_channel=4
    )
    assert a2a_launch == nccl_pairwise_alltoall_launch(
        payload_bytes=65_536, world_size=4, channels=2, chunk_bytes=64, warps_per_channel=4
    )

    est_rs = model.estimate(rs_launch)
    est_ag = model.estimate(ag_launch)
    est_tree = model.estimate(tree_launch)
    est_a2a = model.estimate(a2a_launch)
    assert est_rs.nvlink_transacted_bytes == est_ag.nvlink_transacted_bytes == 49_152
    assert est_a2a.nvlink_transacted_bytes == 49_152
    assert est_tree.nvlink_transacted_bytes == 131_072
    assert est_rs.duration_cycles == est_ag.duration_cycles < est_tree.duration_cycles


def test_skewed_alltoall_and_refusal_controls():
    model = SmSchedulerModel(nvlink_architecture(sm_count=2))
    low = model.estimate(
        nccl_collective_launch(
            collective="all-to-all",
            algorithm="pairwise",
            payload_bytes=65_536,
            world_size=4,
            channels=2,
            chunk_bytes=64,
            warps_per_channel=4,
            rank=0,
            peer_send_bytes=(49_152, 8_192, 4_096, 4_096),
        )
    )
    uni = model.estimate(
        nccl_collective_launch(
            collective="all-to-all",
            algorithm="pairwise",
            payload_bytes=65_536,
            world_size=4,
            channels=2,
            chunk_bytes=64,
            warps_per_channel=4,
            rank=0,
            peer_send_bytes=(16_384, 16_384, 16_384, 16_384),
        )
    )
    hot = model.estimate(
        nccl_collective_launch(
            collective="all-to-all",
            algorithm="pairwise",
            payload_bytes=65_536,
            world_size=4,
            channels=2,
            chunk_bytes=64,
            warps_per_channel=4,
            rank=0,
            peer_send_bytes=(0, 32_768, 16_384, 16_384),
        )
    )
    assert (low.nvlink_transacted_bytes, uni.nvlink_transacted_bytes, hot.nvlink_transacted_bytes) == (
        16_384,
        49_152,
        65_536,
    )
    assert low.duration_cycles < uni.duration_cycles < hot.duration_cycles

    # R1: Missing explicit algorithm on non-default collectives.
    for coll in ("reduce-scatter", "all-gather", "all-to-all"):
        with pytest.raises(ValueError, match="explicit algorithm selection"):
            nccl_collective_egress_bytes(collective=coll, payload_bytes=65_536, world_size=4)

    # R2: Unsupported collective/algorithm pairs.
    for coll, algo in (
        ("all-reduce", "pairwise"),
        ("all-to-all", "tree"),
        ("reduce-scatter", "tree"),
        ("broadcast", "ring"),
    ):
        with pytest.raises(ValueError, match="unsupported NCCL collective/algorithm"):
            nccl_collective_egress_bytes(
                collective=coll, algorithm=algo, payload_bytes=65_536, world_size=4
            )

    # R4-R6: Divisibility, rank bounds, and malformed peer_send_bytes.
    with pytest.raises(ValueError, match="divide evenly by 2"):
        nccl_tree_egress_bytes(payload_bytes=1_025, world_size=4)
    with pytest.raises(ValueError, match="rank must be an integer"):
        nccl_tree_egress_bytes(payload_bytes=65_536, world_size=4, rank=4)
    with pytest.raises(ValueError, match="rank is required"):
        nccl_alltoall_egress_bytes(
            payload_bytes=65_536,
            world_size=4,
            peer_send_bytes=(16_384, 16_384, 16_384, 16_384),
        )
    with pytest.raises(ValueError, match="positive remote egress"):
        nccl_alltoall_egress_bytes(
            payload_bytes=65_536,
            world_size=4,
            rank=0,
            peer_send_bytes=(65_536, 0, 0, 0),
        )
