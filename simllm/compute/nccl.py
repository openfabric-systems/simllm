"""NCCL-channel kernel builders over the GPU service model.

An NCCL collective on one GPU is a kernel like any other: its channels are
CTAs resident on SMs, its warps issue loads from HBM and stores onto the
NVLink egress serializer, and it competes with compute and memory kernels
for scheduler slots, pipelines and cursors. The builders here emit exactly
that shape so `SmSchedulerModel.estimate_concurrent` can price a network
task next to compute and memory tasks with no special cases.

The default ring builder models the egress half of a ring all-reduce: every
chunk is loaded from HBM and stored to NVLink in program order with
double-buffered registers, across as many channel CTAs and per-channel warps
as the caller declares. Optional explicit algorithm builders (COMP-14) add
double-binary-tree all-reduce, ring reduce-scatter, ring all-gather and
pairwise all-to-all over the same double-buffered channel-CTA execution model
while preserving the ring all-reduce builder as the exact identity baseline.
Ingress service, reduction lanes, per-peer link topology and proxy operations
are deliberately absent and are tracked in docs/modules/compute.md.
"""

from __future__ import annotations

from collections.abc import Sequence

from simllm.compute.gpu_model import (
    CtaTrace,
    GpuTask,
    GpuTaskKind,
    KernelLaunch,
    MemorySpace,
    PipelineKind,
    SassInstruction,
    SassWarpTrace,
)

NCCL_RING_EGRESS_IMPLEMENTATION = "simllm-nccl-ring-egress-v1"
NCCL_TREE_ALLREDUCE_EGRESS_IMPLEMENTATION = "simllm-nccl-tree-allreduce-egress-v1"
NCCL_RING_REDUCESCATTER_EGRESS_IMPLEMENTATION = (
    "simllm-nccl-ring-reducescatter-egress-v1"
)
NCCL_RING_ALLGATHER_EGRESS_IMPLEMENTATION = "simllm-nccl-ring-allgather-egress-v1"
NCCL_PAIRWISE_ALLTOALL_EGRESS_IMPLEMENTATION = (
    "simllm-nccl-pairwise-alltoall-egress-v1"
)

NCCL_SUPPORTED_COLLECTIVE_ALGORITHMS: tuple[tuple[str, str], ...] = (
    ("all-reduce", "ring"),
    ("all-reduce", "tree"),
    ("reduce-scatter", "ring"),
    ("all-gather", "ring"),
    ("all-to-all", "pairwise"),
)


def _build_double_buffered_egress_launch(
    *,
    chunk_count: int,
    channels: int,
    chunk_bytes: int,
    warps_per_channel: int,
    registers_per_thread: int,
    default_name: str,
    implementation_id: str | None,
    trace_id: str | None,
) -> KernelLaunch:
    def load_chunk(buffer_register: str) -> SassInstruction:
        return SassInstruction(
            opcode="LDG",
            pipeline=PipelineKind.LOAD_STORE,
            memory_space=MemorySpace.HBM,
            requested_bytes=chunk_bytes,
            transacted_bytes=chunk_bytes,
            destination_registers=(buffer_register,),
        )

    def store_chunk(buffer_register: str) -> SassInstruction:
        return SassInstruction(
            opcode="STG",
            pipeline=PipelineKind.LOAD_STORE,
            memory_space=MemorySpace.NVLINK,
            requested_bytes=chunk_bytes,
            transacted_bytes=chunk_bytes,
            source_registers=(buffer_register,),
        )

    instructions = [load_chunk(f"r{index}") for index in range(min(2, chunk_count))]
    for chunk_index in range(chunk_count):
        buffer_register = f"r{chunk_index % 2}"
        instructions.append(store_chunk(buffer_register))
        next_chunk = chunk_index + 2
        if next_chunk < chunk_count:
            instructions.append(load_chunk(buffer_register))

    warp_instructions = tuple(instructions)
    return KernelLaunch(
        implementation_id=implementation_id or default_name,
        trace_id=trace_id or f"{default_name}-trace",
        grid_blocks=channels,
        threads_per_block=32 * warps_per_channel,
        registers_per_thread=registers_per_thread,
        static_shared_memory_bytes=0,
        dynamic_shared_memory_bytes=0,
        cta_traces=(
            CtaTrace(
                trace_class_id=f"{default_name}-channel",
                block_ids=tuple(range(channels)),
                warp_traces=tuple(
                    SassWarpTrace(warp_id=warp, instructions=warp_instructions)
                    for warp in range(warps_per_channel)
                ),
            ),
        ),
    )


def _validate_channel_geometry(
    *,
    channels: int,
    chunk_bytes: int,
    warps_per_channel: int,
    registers_per_thread: int,
) -> None:
    _require_positive("chunk_bytes", chunk_bytes)
    _require_positive("channels", channels)
    _require_positive("warps_per_channel", warps_per_channel)
    _require_positive("registers_per_thread", registers_per_thread)
    if registers_per_thread < 2:
        raise ValueError("registers_per_thread must be at least 2 for double buffering")


def _validate_ring_step_chunks(
    *,
    payload_bytes: int,
    world_size: int,
    channels: int,
    chunk_bytes: int,
    warps_per_channel: int,
    registers_per_thread: int,
    collective_label: str,
) -> int:
    _require_positive("payload_bytes", payload_bytes)
    _require_positive("world_size", world_size)
    _validate_channel_geometry(
        channels=channels,
        chunk_bytes=chunk_bytes,
        warps_per_channel=warps_per_channel,
        registers_per_thread=registers_per_thread,
    )
    if world_size < 2:
        raise ValueError(f"world_size must be at least 2 for a {collective_label}")
    lanes = world_size * channels * warps_per_channel
    step_bytes, step_remainder = divmod(payload_bytes, lanes)
    if step_remainder:
        raise ValueError(
            "payload_bytes must divide evenly over world_size * channels * "
            f"warps_per_channel; {payload_bytes} bytes over {lanes} shares "
            f"leaves {step_remainder}"
        )
    chunks_per_step, chunk_remainder = divmod(step_bytes, chunk_bytes)
    if chunk_remainder:
        raise ValueError(
            "per-warp step bytes must divide evenly into chunk_bytes; "
            f"{step_bytes} bytes into {chunk_bytes}-byte chunks leaves "
            f"{chunk_remainder}"
        )
    if chunks_per_step == 0:
        raise ValueError("chunk_bytes exceeds the per-warp step share")
    return chunks_per_step


def nccl_ring_allreduce_launch(
    *,
    payload_bytes: int,
    world_size: int,
    channels: int,
    chunk_bytes: int,
    warps_per_channel: int = 4,
    registers_per_thread: int = 32,
    implementation_id: str | None = None,
    trace_id: str | None = None,
) -> KernelLaunch:
    """Return the per-GPU egress kernel of one ring all-reduce.

    A ring all-reduce over ``world_size`` ranks runs ``2 * (world_size - 1)``
    steps and every rank sends ``payload_bytes / world_size`` bytes per step,
    split evenly over ``channels`` channel CTAs and the warps inside them, in
    ``chunk_bytes`` chunks. Divisibility is enforced so the emitted trace
    carries exactly the closed form
    ``2 * (world_size - 1) * payload_bytes / world_size`` egress bytes.

    Each warp loads a chunk from HBM and stores it onto the NVLink egress
    path, double buffering so a warp's next load does not wait on its own
    previous store data. Warps are the concurrency that lets the link
    saturate: one warp per channel is latency bound by the load-to-store
    chain, which is why real NCCL channels run hundreds of threads.
    """

    chunks_per_step = _validate_ring_step_chunks(
        payload_bytes=payload_bytes,
        world_size=world_size,
        channels=channels,
        chunk_bytes=chunk_bytes,
        warps_per_channel=warps_per_channel,
        registers_per_thread=registers_per_thread,
        collective_label="ring all-reduce",
    )
    steps = 2 * (world_size - 1)
    name = (
        f"{NCCL_RING_EGRESS_IMPLEMENTATION}-{payload_bytes}b-w{world_size}-c{channels}-"
        f"t{warps_per_channel}-k{chunk_bytes}-r{registers_per_thread}"
    )
    return _build_double_buffered_egress_launch(
        chunk_count=steps * chunks_per_step,
        channels=channels,
        chunk_bytes=chunk_bytes,
        warps_per_channel=warps_per_channel,
        registers_per_thread=registers_per_thread,
        default_name=name,
        implementation_id=implementation_id,
        trace_id=trace_id,
    )


def nccl_ring_allreduce_task(
    *,
    task_id: str,
    payload_bytes: int,
    world_size: int,
    channels: int,
    chunk_bytes: int,
    warps_per_channel: int = 4,
    registers_per_thread: int = 32,
) -> GpuTask:
    """Wrap the egress kernel as a network task for concurrent scheduling."""

    return GpuTask(
        task_id=task_id,
        kind=GpuTaskKind.NETWORK,
        launch=nccl_ring_allreduce_launch(
            payload_bytes=payload_bytes,
            world_size=world_size,
            channels=channels,
            chunk_bytes=chunk_bytes,
            warps_per_channel=warps_per_channel,
            registers_per_thread=registers_per_thread,
        ),
    )


def nccl_ring_egress_bytes(*, payload_bytes: int, world_size: int) -> int:
    """Return the exact per-GPU egress byte count of one ring all-reduce."""

    _require_positive("payload_bytes", payload_bytes)
    _require_positive("world_size", world_size)
    if world_size < 2:
        raise ValueError("world_size must be at least 2 for a ring all-reduce")
    per_rank_bytes, remainder = divmod(payload_bytes, world_size)
    if remainder:
        raise ValueError(
            "payload_bytes must divide evenly over world_size before computing "
            "an exact per-GPU egress byte count"
        )
    return 2 * (world_size - 1) * per_rank_bytes


def nccl_btree_neighbors(
    world_size: int,
    rank: int,
) -> tuple[int | None, int | None, int | None]:
    """Return ``(parent, down0, down1)`` in NCCL's in-order binary bit-tree."""

    _require_positive("world_size", world_size)
    if world_size < 2:
        raise ValueError("world_size must be at least 2 for a tree collective")
    _require_rank(rank, world_size)
    if rank == 0:
        child = 1
        while (child << 1) < world_size:
            child <<= 1
        return (None, None, child)
    bit = rank & -rank
    up = (rank ^ bit) | (bit << 1)
    if up >= world_size:
        up = rank ^ bit
    lowbit = bit >> 1
    down0 = None if lowbit == 0 else rank - lowbit
    down1 = None
    probe = bit >> 1
    while probe > 0:
        candidate = rank + probe
        if candidate < world_size:
            down1 = candidate
            break
        probe >>= 1
    return (up, down0, down1)


def nccl_double_binary_tree_neighbors(
    world_size: int,
    rank: int,
) -> tuple[
    tuple[int | None, int | None, int | None],
    tuple[int | None, int | None, int | None],
]:
    """Return ``(tree0_neighbors, tree1_neighbors)`` in NCCL's double binary tree."""

    t0 = nccl_btree_neighbors(world_size, rank)
    if world_size % 2 == 0:
        mirror_rank = world_size - 1 - rank
        t1_raw = nccl_btree_neighbors(world_size, mirror_rank)
        t1 = tuple(None if peer is None else world_size - 1 - peer for peer in t1_raw)
    else:
        mirror_rank = (rank + 1) % world_size
        t1_raw = nccl_btree_neighbors(world_size, mirror_rank)
        t1 = tuple(None if peer is None else (peer - 1) % world_size for peer in t1_raw)
    return (t0, (t1[0], t1[1], t1[2]))


def _double_tree_half_sends(world_size: int, rank: int) -> int:
    t0, t1 = nccl_double_binary_tree_neighbors(world_size, rank)
    return sum(1 for peer in t0 if peer is not None) + sum(
        1 for peer in t1 if peer is not None
    )


def nccl_tree_egress_bytes(
    *,
    payload_bytes: int,
    world_size: int,
    rank: int | None = None,
) -> int:
    """Return per-GPU egress bytes for one double-binary-tree all-reduce."""

    _require_positive("payload_bytes", payload_bytes)
    _require_positive("world_size", world_size)
    if world_size < 2:
        raise ValueError("world_size must be at least 2 for a tree all-reduce")
    half_bytes, remainder = divmod(payload_bytes, 2)
    if remainder:
        raise ValueError(
            "payload_bytes must divide evenly by 2 for a double-binary-tree all-reduce"
        )
    if rank is not None:
        _require_rank(rank, world_size)
        half_sends = _double_tree_half_sends(world_size, rank)
    else:
        half_sends = max(
            _double_tree_half_sends(world_size, candidate)
            for candidate in range(world_size)
        )
    return half_sends * half_bytes


def nccl_tree_allreduce_launch(
    *,
    payload_bytes: int,
    world_size: int,
    channels: int,
    chunk_bytes: int,
    warps_per_channel: int = 4,
    registers_per_thread: int = 32,
    rank: int | None = None,
    implementation_id: str | None = None,
    trace_id: str | None = None,
) -> KernelLaunch:
    """Return the per-GPU egress kernel of one double-binary-tree all-reduce."""

    _validate_channel_geometry(
        channels=channels,
        chunk_bytes=chunk_bytes,
        warps_per_channel=warps_per_channel,
        registers_per_thread=registers_per_thread,
    )
    egress_bytes = nccl_tree_egress_bytes(
        payload_bytes=payload_bytes,
        world_size=world_size,
        rank=rank,
    )
    half_bytes = payload_bytes // 2
    lanes = channels * warps_per_channel
    per_warp_half, half_rem = divmod(half_bytes, lanes)
    if half_rem:
        raise ValueError(
            "half-tree payload_bytes // 2 must divide evenly over channels * "
            f"warps_per_channel; {half_bytes} bytes over {lanes} lanes leaves {half_rem}"
        )
    chunks_per_half, chunk_rem = divmod(per_warp_half, chunk_bytes)
    if chunk_rem or chunks_per_half == 0:
        raise ValueError(
            "per-warp half-tree bytes must divide evenly into chunk_bytes; "
            f"{per_warp_half} bytes into {chunk_bytes}-byte chunks leaves {chunk_rem}"
        )
    half_sends = egress_bytes // half_bytes
    rank_tag = "bottleneck" if rank is None else f"rank{rank}"
    name = (
        f"{NCCL_TREE_ALLREDUCE_EGRESS_IMPLEMENTATION}-{payload_bytes}b-w{world_size}-"
        f"{rank_tag}-c{channels}-t{warps_per_channel}-k{chunk_bytes}-r{registers_per_thread}"
    )
    return _build_double_buffered_egress_launch(
        chunk_count=half_sends * chunks_per_half,
        channels=channels,
        chunk_bytes=chunk_bytes,
        warps_per_channel=warps_per_channel,
        registers_per_thread=registers_per_thread,
        default_name=name,
        implementation_id=implementation_id,
        trace_id=trace_id,
    )


def nccl_tree_allreduce_task(
    *,
    task_id: str,
    payload_bytes: int,
    world_size: int,
    channels: int,
    chunk_bytes: int,
    warps_per_channel: int = 4,
    registers_per_thread: int = 32,
    rank: int | None = None,
) -> GpuTask:
    """Wrap the double-binary-tree all-reduce egress kernel as a network task."""

    return GpuTask(
        task_id=task_id,
        kind=GpuTaskKind.NETWORK,
        launch=nccl_tree_allreduce_launch(
            payload_bytes=payload_bytes,
            world_size=world_size,
            channels=channels,
            chunk_bytes=chunk_bytes,
            warps_per_channel=warps_per_channel,
            registers_per_thread=registers_per_thread,
            rank=rank,
        ),
    )


def nccl_reducescatter_egress_bytes(*, payload_bytes: int, world_size: int) -> int:
    """Return exact per-GPU egress bytes for one ring reduce-scatter."""

    _require_positive("payload_bytes", payload_bytes)
    _require_positive("world_size", world_size)
    if world_size < 2:
        raise ValueError("world_size must be at least 2 for a ring reduce-scatter")
    per_rank_bytes, remainder = divmod(payload_bytes, world_size)
    if remainder:
        raise ValueError(
            "payload_bytes must divide evenly over world_size before computing "
            "an exact per-GPU egress byte count"
        )
    return (world_size - 1) * per_rank_bytes


def nccl_ring_reducescatter_launch(
    *,
    payload_bytes: int,
    world_size: int,
    channels: int,
    chunk_bytes: int,
    warps_per_channel: int = 4,
    registers_per_thread: int = 32,
    implementation_id: str | None = None,
    trace_id: str | None = None,
) -> KernelLaunch:
    """Return the per-GPU egress kernel of one ring reduce-scatter."""

    chunks_per_step = _validate_ring_step_chunks(
        payload_bytes=payload_bytes,
        world_size=world_size,
        channels=channels,
        chunk_bytes=chunk_bytes,
        warps_per_channel=warps_per_channel,
        registers_per_thread=registers_per_thread,
        collective_label="ring reduce-scatter",
    )
    steps = world_size - 1
    name = (
        f"{NCCL_RING_REDUCESCATTER_EGRESS_IMPLEMENTATION}-{payload_bytes}b-w{world_size}-"
        f"c{channels}-t{warps_per_channel}-k{chunk_bytes}-r{registers_per_thread}"
    )
    return _build_double_buffered_egress_launch(
        chunk_count=steps * chunks_per_step,
        channels=channels,
        chunk_bytes=chunk_bytes,
        warps_per_channel=warps_per_channel,
        registers_per_thread=registers_per_thread,
        default_name=name,
        implementation_id=implementation_id,
        trace_id=trace_id,
    )


def nccl_ring_reducescatter_task(
    *,
    task_id: str,
    payload_bytes: int,
    world_size: int,
    channels: int,
    chunk_bytes: int,
    warps_per_channel: int = 4,
    registers_per_thread: int = 32,
) -> GpuTask:
    """Wrap the ring reduce-scatter egress kernel as a network task."""

    return GpuTask(
        task_id=task_id,
        kind=GpuTaskKind.NETWORK,
        launch=nccl_ring_reducescatter_launch(
            payload_bytes=payload_bytes,
            world_size=world_size,
            channels=channels,
            chunk_bytes=chunk_bytes,
            warps_per_channel=warps_per_channel,
            registers_per_thread=registers_per_thread,
        ),
    )


def nccl_allgather_egress_bytes(*, payload_bytes: int, world_size: int) -> int:
    """Return exact per-GPU egress bytes for one ring all-gather."""

    _require_positive("payload_bytes", payload_bytes)
    _require_positive("world_size", world_size)
    if world_size < 2:
        raise ValueError("world_size must be at least 2 for a ring all-gather")
    per_rank_bytes, remainder = divmod(payload_bytes, world_size)
    if remainder:
        raise ValueError(
            "payload_bytes must divide evenly over world_size before computing "
            "an exact per-GPU egress byte count"
        )
    return (world_size - 1) * per_rank_bytes


def nccl_ring_allgather_launch(
    *,
    payload_bytes: int,
    world_size: int,
    channels: int,
    chunk_bytes: int,
    warps_per_channel: int = 4,
    registers_per_thread: int = 32,
    implementation_id: str | None = None,
    trace_id: str | None = None,
) -> KernelLaunch:
    """Return the per-GPU egress kernel of one ring all-gather."""

    chunks_per_step = _validate_ring_step_chunks(
        payload_bytes=payload_bytes,
        world_size=world_size,
        channels=channels,
        chunk_bytes=chunk_bytes,
        warps_per_channel=warps_per_channel,
        registers_per_thread=registers_per_thread,
        collective_label="ring all-gather",
    )
    steps = world_size - 1
    name = (
        f"{NCCL_RING_ALLGATHER_EGRESS_IMPLEMENTATION}-{payload_bytes}b-w{world_size}-"
        f"c{channels}-t{warps_per_channel}-k{chunk_bytes}-r{registers_per_thread}"
    )
    return _build_double_buffered_egress_launch(
        chunk_count=steps * chunks_per_step,
        channels=channels,
        chunk_bytes=chunk_bytes,
        warps_per_channel=warps_per_channel,
        registers_per_thread=registers_per_thread,
        default_name=name,
        implementation_id=implementation_id,
        trace_id=trace_id,
    )


def nccl_ring_allgather_task(
    *,
    task_id: str,
    payload_bytes: int,
    world_size: int,
    channels: int,
    chunk_bytes: int,
    warps_per_channel: int = 4,
    registers_per_thread: int = 32,
) -> GpuTask:
    """Wrap the ring all-gather egress kernel as a network task."""

    return GpuTask(
        task_id=task_id,
        kind=GpuTaskKind.NETWORK,
        launch=nccl_ring_allgather_launch(
            payload_bytes=payload_bytes,
            world_size=world_size,
            channels=channels,
            chunk_bytes=chunk_bytes,
            warps_per_channel=warps_per_channel,
            registers_per_thread=registers_per_thread,
        ),
    )


def nccl_alltoall_egress_bytes(
    *,
    payload_bytes: int,
    world_size: int,
    rank: int | None = None,
    peer_send_bytes: Sequence[int] | None = None,
) -> int:
    """Return exact remote NVLink egress bytes for one pairwise all-to-all."""

    _require_positive("payload_bytes", payload_bytes)
    _require_positive("world_size", world_size)
    if world_size < 2:
        raise ValueError("world_size must be at least 2 for a pairwise all-to-all")
    if peer_send_bytes is None:
        if rank is not None:
            _require_rank(rank, world_size)
        per_peer_bytes, remainder = divmod(payload_bytes, world_size)
        if remainder:
            raise ValueError(
                "payload_bytes must divide evenly over world_size before computing "
                "an exact uniform per-GPU all-to-all egress byte count"
            )
        return (world_size - 1) * per_peer_bytes

    if rank is None:
        raise ValueError("rank is required when peer_send_bytes is provided")
    _require_rank(rank, world_size)
    if isinstance(peer_send_bytes, (str, bytes)) or not isinstance(
        peer_send_bytes, Sequence
    ):
        raise TypeError("peer_send_bytes must be a sequence of nonnegative integers")
    if len(peer_send_bytes) != world_size:
        raise ValueError(
            f"peer_send_bytes length {len(peer_send_bytes)} does not match world_size {world_size}"
        )
    entries: list[int] = []
    for index, value in enumerate(peer_send_bytes):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(
                f"peer_send_bytes[{index}] must be a nonnegative integer"
            )
        entries.append(value)
    if sum(entries) != payload_bytes:
        raise ValueError(
            f"sum(peer_send_bytes) {sum(entries)} does not equal payload_bytes {payload_bytes}"
        )
    remote_bytes = sum(value for index, value in enumerate(entries) if index != rank)
    if remote_bytes <= 0:
        raise ValueError("pairwise all-to-all requires positive remote egress bytes")
    return remote_bytes


def nccl_pairwise_alltoall_launch(
    *,
    payload_bytes: int,
    world_size: int,
    channels: int,
    chunk_bytes: int,
    warps_per_channel: int = 4,
    registers_per_thread: int = 32,
    rank: int | None = None,
    peer_send_bytes: Sequence[int] | None = None,
    implementation_id: str | None = None,
    trace_id: str | None = None,
) -> KernelLaunch:
    """Return the per-GPU remote egress kernel of one pairwise all-to-all."""

    _validate_channel_geometry(
        channels=channels,
        chunk_bytes=chunk_bytes,
        warps_per_channel=warps_per_channel,
        registers_per_thread=registers_per_thread,
    )
    egress_bytes = nccl_alltoall_egress_bytes(
        payload_bytes=payload_bytes,
        world_size=world_size,
        rank=rank,
        peer_send_bytes=peer_send_bytes,
    )
    if peer_send_bytes is None:
        chunks_per_peer = _validate_ring_step_chunks(
            payload_bytes=payload_bytes,
            world_size=world_size,
            channels=channels,
            chunk_bytes=chunk_bytes,
            warps_per_channel=warps_per_channel,
            registers_per_thread=registers_per_thread,
            collective_label="pairwise all-to-all",
        )
        chunk_count = (world_size - 1) * chunks_per_peer
        rank_suffix = "" if rank is None else f"-rank{rank}"
        name = (
            f"{NCCL_PAIRWISE_ALLTOALL_EGRESS_IMPLEMENTATION}-{payload_bytes}b-"
            f"w{world_size}{rank_suffix}-c{channels}-t{warps_per_channel}-"
            f"k{chunk_bytes}-r{registers_per_thread}"
        )
    else:
        lanes = channels * warps_per_channel
        per_warp_bytes, lane_rem = divmod(egress_bytes, lanes)
        if lane_rem:
            raise ValueError(
                "remote all-to-all egress bytes must divide evenly over channels * "
                f"warps_per_channel; {egress_bytes} bytes over {lanes} lanes leaves {lane_rem}"
            )
        chunk_count, chunk_rem = divmod(per_warp_bytes, chunk_bytes)
        if chunk_rem or chunk_count == 0:
            raise ValueError(
                "per-warp remote all-to-all bytes must divide evenly into chunk_bytes; "
                f"{per_warp_bytes} bytes into {chunk_bytes}-byte chunks leaves {chunk_rem}"
            )
        name = (
            f"{NCCL_PAIRWISE_ALLTOALL_EGRESS_IMPLEMENTATION}-{payload_bytes}b-"
            f"egress{egress_bytes}b-w{world_size}-rank{rank}-c{channels}-"
            f"t{warps_per_channel}-k{chunk_bytes}-r{registers_per_thread}"
        )
    return _build_double_buffered_egress_launch(
        chunk_count=chunk_count,
        channels=channels,
        chunk_bytes=chunk_bytes,
        warps_per_channel=warps_per_channel,
        registers_per_thread=registers_per_thread,
        default_name=name,
        implementation_id=implementation_id,
        trace_id=trace_id,
    )


def nccl_pairwise_alltoall_task(
    *,
    task_id: str,
    payload_bytes: int,
    world_size: int,
    channels: int,
    chunk_bytes: int,
    warps_per_channel: int = 4,
    registers_per_thread: int = 32,
    rank: int | None = None,
    peer_send_bytes: Sequence[int] | None = None,
) -> GpuTask:
    """Wrap the pairwise all-to-all egress kernel as a network task."""

    return GpuTask(
        task_id=task_id,
        kind=GpuTaskKind.NETWORK,
        launch=nccl_pairwise_alltoall_launch(
            payload_bytes=payload_bytes,
            world_size=world_size,
            channels=channels,
            chunk_bytes=chunk_bytes,
            warps_per_channel=warps_per_channel,
            registers_per_thread=registers_per_thread,
            rank=rank,
            peer_send_bytes=peer_send_bytes,
        ),
    )


def _resolve_collective_algorithm(
    collective: str,
    algorithm: str | None,
) -> tuple[str, str]:
    if not isinstance(collective, str):
        raise TypeError("collective must be a string")
    if algorithm is None:
        if collective == "all-reduce":
            return ("all-reduce", "ring")
        raise ValueError(
            f"explicit algorithm selection is required for collective {collective!r}"
        )
    if not isinstance(algorithm, str):
        raise TypeError("algorithm must be a string or None")
    pair = (collective, algorithm)
    if pair not in NCCL_SUPPORTED_COLLECTIVE_ALGORITHMS:
        raise ValueError(
            f"unsupported NCCL collective/algorithm selection {pair!r}; "
            f"supported pairs are {NCCL_SUPPORTED_COLLECTIVE_ALGORITHMS!r}"
        )
    return pair


def nccl_collective_egress_bytes(
    *,
    payload_bytes: int,
    world_size: int,
    collective: str = "all-reduce",
    algorithm: str | None = None,
    rank: int | None = None,
    peer_send_bytes: Sequence[int] | None = None,
) -> int:
    """Return exact per-GPU egress bytes for a selected collective and algorithm."""

    resolved = _resolve_collective_algorithm(collective, algorithm)
    if peer_send_bytes is not None and resolved != ("all-to-all", "pairwise"):
        raise ValueError("peer_send_bytes is only supported for pairwise all-to-all")
    if resolved == ("all-reduce", "ring"):
        if rank is not None:
            _require_positive("world_size", world_size)
            if world_size < 2:
                raise ValueError("world_size must be at least 2 for a ring all-reduce")
            _require_rank(rank, world_size)
        return nccl_ring_egress_bytes(
            payload_bytes=payload_bytes,
            world_size=world_size,
        )
    if resolved == ("all-reduce", "tree"):
        return nccl_tree_egress_bytes(
            payload_bytes=payload_bytes,
            world_size=world_size,
            rank=rank,
        )
    if resolved == ("reduce-scatter", "ring"):
        if rank is not None:
            _require_positive("world_size", world_size)
            if world_size < 2:
                raise ValueError("world_size must be at least 2 for a ring reduce-scatter")
            _require_rank(rank, world_size)
        return nccl_reducescatter_egress_bytes(
            payload_bytes=payload_bytes,
            world_size=world_size,
        )
    if resolved == ("all-gather", "ring"):
        if rank is not None:
            _require_positive("world_size", world_size)
            if world_size < 2:
                raise ValueError("world_size must be at least 2 for a ring all-gather")
            _require_rank(rank, world_size)
        return nccl_allgather_egress_bytes(
            payload_bytes=payload_bytes,
            world_size=world_size,
        )
    return nccl_alltoall_egress_bytes(
        payload_bytes=payload_bytes,
        world_size=world_size,
        rank=rank,
        peer_send_bytes=peer_send_bytes,
    )


def nccl_collective_launch(
    *,
    payload_bytes: int,
    world_size: int,
    channels: int,
    chunk_bytes: int,
    collective: str = "all-reduce",
    algorithm: str | None = None,
    warps_per_channel: int = 4,
    registers_per_thread: int = 32,
    rank: int | None = None,
    peer_send_bytes: Sequence[int] | None = None,
    implementation_id: str | None = None,
    trace_id: str | None = None,
) -> KernelLaunch:
    """Return the per-GPU egress kernel for a selected collective and algorithm.

    Selecting or omitting the default ``("all-reduce", "ring")`` path delegates
    directly to :func:`nccl_ring_allreduce_launch` so every accepted ring
    identity, timestamp, counter and concurrent task order is preserved.
    """

    resolved = _resolve_collective_algorithm(collective, algorithm)
    if peer_send_bytes is not None and resolved != ("all-to-all", "pairwise"):
        raise ValueError("peer_send_bytes is only supported for pairwise all-to-all")
    if resolved == ("all-reduce", "ring"):
        if rank is not None:
            _require_positive("world_size", world_size)
            if world_size < 2:
                raise ValueError("world_size must be at least 2 for a ring all-reduce")
            _require_rank(rank, world_size)
        return nccl_ring_allreduce_launch(
            payload_bytes=payload_bytes,
            world_size=world_size,
            channels=channels,
            chunk_bytes=chunk_bytes,
            warps_per_channel=warps_per_channel,
            registers_per_thread=registers_per_thread,
            implementation_id=implementation_id,
            trace_id=trace_id,
        )
    if resolved == ("all-reduce", "tree"):
        return nccl_tree_allreduce_launch(
            payload_bytes=payload_bytes,
            world_size=world_size,
            channels=channels,
            chunk_bytes=chunk_bytes,
            warps_per_channel=warps_per_channel,
            registers_per_thread=registers_per_thread,
            rank=rank,
            implementation_id=implementation_id,
            trace_id=trace_id,
        )
    if resolved == ("reduce-scatter", "ring"):
        if rank is not None:
            _require_positive("world_size", world_size)
            if world_size < 2:
                raise ValueError("world_size must be at least 2 for a ring reduce-scatter")
            _require_rank(rank, world_size)
        return nccl_ring_reducescatter_launch(
            payload_bytes=payload_bytes,
            world_size=world_size,
            channels=channels,
            chunk_bytes=chunk_bytes,
            warps_per_channel=warps_per_channel,
            registers_per_thread=registers_per_thread,
            implementation_id=implementation_id,
            trace_id=trace_id,
        )
    if resolved == ("all-gather", "ring"):
        if rank is not None:
            _require_positive("world_size", world_size)
            if world_size < 2:
                raise ValueError("world_size must be at least 2 for a ring all-gather")
            _require_rank(rank, world_size)
        return nccl_ring_allgather_launch(
            payload_bytes=payload_bytes,
            world_size=world_size,
            channels=channels,
            chunk_bytes=chunk_bytes,
            warps_per_channel=warps_per_channel,
            registers_per_thread=registers_per_thread,
            implementation_id=implementation_id,
            trace_id=trace_id,
        )
    return nccl_pairwise_alltoall_launch(
        payload_bytes=payload_bytes,
        world_size=world_size,
        channels=channels,
        chunk_bytes=chunk_bytes,
        warps_per_channel=warps_per_channel,
        registers_per_thread=registers_per_thread,
        rank=rank,
        peer_send_bytes=peer_send_bytes,
        implementation_id=implementation_id,
        trace_id=trace_id,
    )


def nccl_collective_task(
    *,
    task_id: str,
    payload_bytes: int,
    world_size: int,
    channels: int,
    chunk_bytes: int,
    collective: str = "all-reduce",
    algorithm: str | None = None,
    warps_per_channel: int = 4,
    registers_per_thread: int = 32,
    rank: int | None = None,
    peer_send_bytes: Sequence[int] | None = None,
) -> GpuTask:
    """Wrap a selected collective egress kernel as a network task."""

    return GpuTask(
        task_id=task_id,
        kind=GpuTaskKind.NETWORK,
        launch=nccl_collective_launch(
            payload_bytes=payload_bytes,
            world_size=world_size,
            channels=channels,
            chunk_bytes=chunk_bytes,
            collective=collective,
            algorithm=algorithm,
            warps_per_channel=warps_per_channel,
            registers_per_thread=registers_per_thread,
            rank=rank,
            peer_send_bytes=peer_send_bytes,
        ),
    )


def _require_positive(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _require_rank(rank: object, world_size: int) -> None:
    if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < world_size:
        raise ValueError(
            f"rank must be an integer in [0, {world_size}); got {rank!r}"
        )


__all__ = [
    "NCCL_PAIRWISE_ALLTOALL_EGRESS_IMPLEMENTATION",
    "NCCL_RING_ALLGATHER_EGRESS_IMPLEMENTATION",
    "NCCL_RING_EGRESS_IMPLEMENTATION",
    "NCCL_RING_REDUCESCATTER_EGRESS_IMPLEMENTATION",
    "NCCL_SUPPORTED_COLLECTIVE_ALGORITHMS",
    "NCCL_TREE_ALLREDUCE_EGRESS_IMPLEMENTATION",
    "nccl_allgather_egress_bytes",
    "nccl_alltoall_egress_bytes",
    "nccl_btree_neighbors",
    "nccl_collective_egress_bytes",
    "nccl_collective_launch",
    "nccl_collective_task",
    "nccl_double_binary_tree_neighbors",
    "nccl_pairwise_alltoall_launch",
    "nccl_pairwise_alltoall_task",
    "nccl_reducescatter_egress_bytes",
    "nccl_ring_allgather_launch",
    "nccl_ring_allgather_task",
    "nccl_ring_allreduce_launch",
    "nccl_ring_allreduce_task",
    "nccl_ring_egress_bytes",
    "nccl_ring_reducescatter_launch",
    "nccl_ring_reducescatter_task",
    "nccl_tree_allreduce_launch",
    "nccl_tree_allreduce_task",
    "nccl_tree_egress_bytes",
]
