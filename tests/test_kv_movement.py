"""KV blocks that leave the memory of their GPU: the ledger, the service and the reducer."""

from __future__ import annotations

from dataclasses import replace

import pytest

from simllm.backends import DeviceRuntimeStepSink, SerialStepLowererConfig
from simllm.compute import (
    GPU_ENVELOPES,
    CopyDirection,
    CopyDirectionProfile,
    CopyEngineProfile,
    CopyEngineServiceModel,
    GpuSpec,
    ModelDims,
    RooflineProvider,
)
from simllm.core import (
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CollectiveWork,
    CompletionReducer,
    ComputeWork,
    ControlWork,
    DmaWork,
    EventPhase,
    ExecutionGraph,
    ExecutionObservations,
    ExecutionOperation,
    KvCacheAction,
    KvCacheWork,
    KvLifecycleLedger,
    KvPoolSpec,
    OperationCorrelation,
    RequestBookkeeper,
    RequestPhase,
    ResourceKind,
    ResourceRef,
    RnicAuthorityMode,
    ScheduledRequest,
    StepRecord,
    VirtualClock,
    check_completion_event_projection,
    control_goal_tag_bases,
    operation_participant_ranks,
)
from simllm.core.bottleneck import classify_runtime
from simllm.core.runtime import CONTROL_GOAL_TAG_OFFSET
from tests.test_device_runtime import _architecture, _FakeNativeSession

BLOCK_TOKENS = 4
TOKEN_BYTES = 100
BLOCK_BYTES = BLOCK_TOKENS * TOKEN_BYTES
#: picoseconds per byte of each service
MEMORY, NVLINK, NETWORK, COPY = 1, 10, 100, 1000
DIRECTIONS = tuple(CopyDirection)


def engine(name: str = "copy", *directions: CopyDirection) -> CopyEngineServiceModel:
    profile = CopyEngineProfile(
        engine_id=name,
        clock_hz=10**12 // COPY,
        direction_profiles=tuple(
            CopyDirectionProfile(
                direction=direction, setup_cycles=0, bandwidth_bytes_per_cycle=1.0
            )
            for direction in directions or DIRECTIONS
        ),
    )
    return CopyEngineServiceModel(_architecture((profile,)), name)


def pool(name: str = "gpu", **changes) -> KvPoolSpec:
    fields = {
        "pool_id": name,
        "block_bytes": BLOCK_BYTES,
        "block_tokens": BLOCK_TOKENS,
        "capacity_blocks": 8,
        "tier": "host" if name == "host" else "device",
    }
    return KvPoolSpec(**(fields | changes))


POOLS = (pool(), pool("host"))


def runtime(*, engines=None, pools=POOLS, **changes) -> CoarseDeviceRuntime:
    fields = {
        "hbm_rate_bps": 8 * 10**12 // MEMORY,
        "nvlink_rate_bps": 8 * 10**12 // NVLINK,
        "rnic_rate_bps": 8 * 10**12 // NETWORK,
        "copy_engines": (engine(),) if engines is None else engines,
    }
    own = {
        name: changes.pop(name) for name in ("authority_mode", "native_session") if name in changes
    }
    return CoarseDeviceRuntime(CoarseDeviceProfile(**(fields | changes)), kv_pools=pools, **own)


def kv(action: KvCacheAction, *blocks: str, tokens=None, size=0, to=None, **changes) -> KvCacheWork:
    start, end = (0, tokens) if isinstance(tokens, int) else tokens or (None, None)
    fields = {
        "pool_id": "gpu",
        "request_id": "r",
        "block_ids": blocks,
        "token_start": start,
        "token_end": end,
        "byte_count": size,
        "cause": to,
    }
    return KvCacheWork(action, **(fields | changes))


def op(name: str, work, *after: str, rank: int = 0, **changes) -> ExecutionOperation:
    fields = {"correlation": OperationCorrelation(request_ids=("r",)), "depends_on": after}
    return ExecutionOperation(name, rank, f"queue-{name}", work, **(fields | changes))


def graph(*operations, name="graph", released=0, end=()) -> ExecutionGraph:
    return ExecutionGraph(name, 0, released, operations, completion_operation_ids=end)


def filled(*blocks: str, pool_id: str = "gpu") -> tuple[ExecutionOperation, ...]:
    """Give a request full blocks without any service."""

    return (
        op(f"take-{pool_id}", kv(KvCacheAction.ALLOCATE, *blocks, pool_id=pool_id)),
        op(
            f"fill-{pool_id}",
            kv(KvCacheAction.WRITE, *blocks, tokens=len(blocks) * BLOCK_TOKENS, pool_id=pool_id),
            f"take-{pool_id}",
        ),
    )


def visits(target: CoarseDeviceRuntime, name: str) -> list[tuple]:
    """Return where an operation went after its launch, with the bytes and the times."""

    return [
        (visit.resource.kind, visit.service_bytes, visit.started_at_ps, visit.completed_at_ps)
        for visit in target.last_report.visits
        if visit.operation_id == name and visit.resource.kind is not ResourceKind.HOST_LAUNCH_QUEUE
    ]


# -- the ledger ------------------------------------------------------------


def ledger(*blocks: str, tokens: int, **changes) -> KvLifecycleLedger:
    result = KvLifecycleLedger((pool(**changes), pool("host")))
    result.consume(
        [
            ("take", kv(KvCacheAction.ALLOCATE, *blocks)),
            ("fill", kv(KvCacheAction.WRITE, *blocks, tokens=tokens)),
        ]
    )
    return result


def test_no_kernel_reaches_a_swapped_block_until_it_is_back():
    state = ledger("a", "b", tokens=8)
    out = state.observe(
        kv(KvCacheAction.SWAP, "a", size=BLOCK_BYTES, to="host"), operation_id="out"
    )
    assert (out.source, out.destination, out.tier) == ("device", "host", "host")
    for action in (KvCacheAction.READ, KvCacheAction.WRITE):
        with pytest.raises(ValueError, match="block 'a', which is in 'host' and not in the"):
            state.observe(kv(action, "a", tokens=4, size=BLOCK_BYTES), operation_id="reach")
    state.observe(kv(KvCacheAction.READ, "b", size=BLOCK_BYTES), operation_id="other")
    before = state.report().pools
    back = state.observe(
        kv(KvCacheAction.SWAP, "a", size=BLOCK_BYTES, to="device"), operation_id="back"
    )
    assert (back.source, back.destination, back.tier) == ("host", "device", "device")
    state.observe(kv(KvCacheAction.READ, "a", "b", size=2 * BLOCK_BYTES), operation_id="read")
    # a swapped block keeps its slot, so the counts of blocks never change
    assert state.report().pool("gpu") == replace(
        before[0], swap_bytes=2 * BLOCK_BYTES, read_bytes=3 * BLOCK_BYTES
    )


def test_a_swap_without_bytes_also_takes_its_blocks_away():
    state = ledger("a", tokens=4)
    state.observe(kv(KvCacheAction.SWAP, "a", to="host"), operation_id="out")
    state.observe(kv(KvCacheAction.READ, "a"), operation_id="marker")
    with pytest.raises(ValueError, match="which is in 'host'"):
        state.observe(kv(KvCacheAction.READ, "a", size=BLOCK_BYTES), operation_id="read")


def test_a_new_owner_finds_an_evicted_block_in_the_pools_own_memory():
    state = ledger("a", tokens=4)
    state.consume(
        [
            ("out", kv(KvCacheAction.SWAP, "a", size=BLOCK_BYTES, to="host")),
            ("release", kv(KvCacheAction.RELEASE, "a")),
            ("evict", kv(KvCacheAction.EVICT, "a", to="capacity")),
            ("take", kv(KvCacheAction.ALLOCATE, "a", request_id="s")),
            ("write", kv(KvCacheAction.WRITE, "a", size=BLOCK_BYTES, request_id="s")),
        ]
    )
    assert state.report().pool("gpu").live_blocks == 1


def test_a_refused_batch_leaves_the_place_of_every_block():
    state = ledger("a", tokens=4)
    pending = state.clone()
    pending.observe(kv(KvCacheAction.SWAP, "a", size=BLOCK_BYTES, to="host"), operation_id="out")
    with pytest.raises(ValueError, match="which is in 'host'"):
        pending.observe(kv(KvCacheAction.READ, "a", size=BLOCK_BYTES), operation_id="read")
    state.observe(kv(KvCacheAction.READ, "a", size=BLOCK_BYTES), operation_id="read")


def test_a_swap_takes_all_of_its_blocks_or_nothing():
    state = ledger("a", "b", tokens=6)
    with pytest.raises(ValueError, match="moves 500 bytes, but the blocks it names hold 600"):
        state.observe(kv(KvCacheAction.SWAP, "a", "b", size=500, to="host"), operation_id="out")
    # an engine moves whole blocks, and the last one can have empty slots
    state.clone().observe(
        kv(KvCacheAction.SWAP, "a", "b", size=2 * BLOCK_BYTES, to="host"), operation_id="out"
    )
    state.observe(kv(KvCacheAction.SWAP, "a", "b", size=600, to="host"), operation_id="out")


def test_a_transfer_names_its_target_and_moves_tokens_that_are_there():
    state = ledger("a", "b", tokens=6)
    with pytest.raises(ValueError, match="transfer requires a cause naming where its bytes go"):
        state.observe(kv(KvCacheAction.TRANSFER, "a", size=100), operation_id="copy")
    with pytest.raises(ValueError, match="transfer of 7 tokens exceeds the 6 tokens resident"):
        state.observe(
            kv(KvCacheAction.TRANSFER, "a", "b", tokens=7, size=700, to="gpu:1"),
            operation_id="copy",
        )
    demand = state.observe(
        kv(KvCacheAction.TRANSFER, "a", "b", size=2 * BLOCK_BYTES, to="gpu:1"),
        operation_id="copy",
    )
    assert (demand.source, demand.destination, demand.tier) == ("device", "gpu:1", "device")
    state.observe(kv(KvCacheAction.SWAP, "a", size=BLOCK_BYTES, to="host"), operation_id="out")
    with pytest.raises(ValueError, match=r"different tiers \(device, host\)"):
        state.observe(
            kv(KvCacheAction.TRANSFER, "a", "b", size=2 * BLOCK_BYTES, to="gpu:1"),
            operation_id="copy",
        )


def test_the_ends_of_a_movement_are_not_in_the_printed_form():
    state = ledger("a", tokens=4)
    demand = state.observe(
        kv(KvCacheAction.SWAP, "a", size=BLOCK_BYTES, to="host"), operation_id="out"
    )
    assert repr(demand) == repr(replace(demand, source=None, destination=None))
    marker = ledger("a", tokens=4).observe(
        kv(KvCacheAction.SWAP, "a", to="host"), operation_id="out"
    )
    assert (marker.source, marker.destination, marker.tier) == (None, None, "host")


@pytest.mark.parametrize("action", [KvCacheAction.READ, KvCacheAction.WRITE])
def test_no_layer_reaches_a_swapped_block(action):
    state = KvLifecycleLedger((pool(num_layers=2),))
    layer_bytes = TOKEN_BYTES // 2
    state.consume(
        [
            ("take", kv(KvCacheAction.ALLOCATE, "a")),
            ("fill", kv(KvCacheAction.WRITE, "a", tokens=3)),
            *(
                (
                    f"write {layer}",
                    kv(KvCacheAction.WRITE, "a", tokens=3, size=3 * layer_bytes, layer=layer),
                )
                for layer in range(2)
            ),
        ]
    )
    state.observe(kv(KvCacheAction.SWAP, "a", size=BLOCK_BYTES, to="host"), operation_id="out")
    state.observe(kv(KvCacheAction.WRITE, "a", tokens=(3, 4)), operation_id="commit")
    span = (0, 3) if action is KvCacheAction.READ else (3, 4)
    size = (span[1] - span[0]) * layer_bytes
    with pytest.raises(ValueError, match=f"{action.value} names block 'a', which is in 'host'"):
        state.observe(kv(action, "a", tokens=span, size=size, layer=0), operation_id="layer")


# -- the service -----------------------------------------------------------

COPY_ROUTES = {
    "swap out": ("gpu", KvCacheAction.SWAP, "host", "device", CopyDirection.DEVICE_TO_HOST),
    "store": ("gpu", KvCacheAction.TRANSFER, "host", "device", CopyDirection.DEVICE_TO_HOST),
    "load": ("host", KvCacheAction.TRANSFER, "device", "host", CopyDirection.HOST_TO_DEVICE),
    "within": ("gpu", KvCacheAction.TRANSFER, "gpu:0", "device", CopyDirection.DEVICE_TO_DEVICE),
}


@pytest.mark.parametrize("route", COPY_ROUTES)
def test_a_copy_engine_serves_what_stays_in_the_node_of_its_gpu(route):
    pool_id, action, to, source, direction = COPY_ROUTES[route]
    size = 2 * BLOCK_BYTES

    def play(work) -> CoarseDeviceRuntime:
        engines = (engine("wrong", CopyDirection.PEER_TO_PEER), engine("right", direction))
        target = runtime(engines=engines)
        target.execute(graph(*filled("a", "b", pool_id=pool_id)))
        target.execute(
            graph(
                op("kernel", ComputeWork("k", hbm_bytes=1, nominal_duration_ps=50)),
                op("move", work),
                op("next", ComputeWork("k", hbm_bytes=1, nominal_duration_ps=50), "kernel"),
                name="move",
            )
        )
        return target

    moved = play(kv(action, "a", "b", size=size, to=to, pool_id=pool_id))
    # the copy waits for the kernel that uses the memory, and the next kernel for the copy
    done = 50 + size * COPY
    assert visits(moved, "move") == [
        (ResourceKind.COPY_ENGINE, size, 50, done),
        (ResourceKind.HBM_QUEUE, size, 50, done),
    ]
    assert visits(moved, "next")[0][2:] == (done, done + 50)
    record = moved.last_report.operations[1]
    assert (record.attribution.dma_ps, record.attribution.kv_ps) == (size * COPY, 0)
    # an ordinary copy of the same bytes leaves the same visits
    copied = play(DmaWork("move", source, to, size))
    assert copied.last_report.visits == moved.last_report.visits


@pytest.mark.parametrize(
    ("destination", "kind", "rate", "owner"),
    [(1, ResourceKind.NVLINK, NVLINK, "collective_ps"), (8, ResourceKind.NIC, NETWORK, "nic_ps")],
)
def test_a_transfer_to_another_gpu_is_a_send(destination, kind, rate, owner):
    target = runtime()
    target.execute(graph(*filled("a", "b")))
    size = 2 * BLOCK_BYTES
    result = target.execute(
        graph(
            op("kernel", ComputeWork("k", hbm_bytes=1, nominal_duration_ps=70)),
            op("late", ComputeWork("k", nominal_duration_ps=30), rank=destination),
            op(
                "move",
                kv(KvCacheAction.TRANSFER, "a", "b", size=size, to=f"gpu:{destination}"),
                participant_local_depends_on=("late",),
            ),
            op(
                "arrived",
                ComputeWork("k", nominal_duration_ps=5),
                rank=destination,
                participant_local_depends_on=("move",),
            ),
            name="move",
            released=1000,
        ),
        bookkeeping=RequestBookkeeper(),
    )
    # it starts when both ends are ready and leaves the memory to the kernel
    start, end = 1030, 1030 + size * rate
    assert visits(target, "move") == [(kind, size, start, end)]
    assert visits(target, "kernel")[0][2:] == (1000, 1070)
    assert visits(target, "arrived")[0][2:] == (end, end + 5)
    record = target.last_report.operations[2]
    assert dict(record.participant_completed_at_ps) == {0: end, destination: end}
    assert getattr(record.attribution, owner) == size * rate
    assert record.attribution.kv_ps == record.attribution.dma_ps == 0
    wqes = [(w.source_rank, w.destination_rank, w.payload_bytes) for w in target.last_report.wqes]
    assert wqes == ([(0, 8, size)] if destination == 8 else [])
    done = [
        event.completed_bytes
        for event in result.events
        if event.operation_id == "move"
        and event.phase is EventPhase.COMPLETED
        and event.subject_object_id is None
    ]
    assert done == [size]


def test_a_native_network_carries_a_transfer_to_another_node():
    session = _FakeNativeSession()
    target = runtime(authority_mode=RnicAuthorityMode.STRUCTURAL, native_session=session)
    target.execute(graph(*filled("a", pool_id="host")))
    result = target.execute(
        graph(
            op(
                "move",
                kv(KvCacheAction.TRANSFER, "a", size=BLOCK_BYTES, to="gpu:8", pool_id="host"),
            ),
            name="move",
        )
    )
    # from host memory it takes the network alone, for as long as the session says
    assert [item.payload_bytes for item in session.submissions] == [BLOCK_BYTES]
    assert result.completed_at_ps == 123
    assert visits(target, "move") == [(ResourceKind.NIC, BLOCK_BYTES, 0, 123)]


def test_every_send_of_a_graph_has_its_own_tag():
    target = runtime()
    target.execute(graph(*filled("a")))
    send = kv(KvCacheAction.TRANSFER, "a", size=BLOCK_BYTES, to="gpu:8")
    both = graph(
        op("one", send), op("two", send), op("tell", ControlWork("go", (8, 9), 1)), name="send"
    )
    target.execute(both)
    tags = [wqe.goal_tag for wqe in target.last_report.wqes]
    assert len(set(tags)) == len(tags) == 4
    assert tags[:2] == list(control_goal_tag_bases(both)[:2])
    last = 2**32 - 1 - CONTROL_GOAL_TAG_OFFSET
    for wide in (False, True):
        one = graph(op("one", send), name="send")
        assert control_goal_tag_bases(one, base_tag=last, allow_wide_goal_tags=wide) == (2**32 - 1,)
        with pytest.raises(ValueError, match="exceed 32-bit unsigned tag limit"):
            control_goal_tag_bases(one, base_tag=last + 1, allow_wide_goal_tags=wide)


def test_a_transfer_with_bytes_takes_place_on_two_ranks():
    move = kv(KvCacheAction.TRANSFER, "a", size=BLOCK_BYTES, to=" GPU:9")
    assert operation_participant_ranks(op("move", move)) == (0, 9)
    assert operation_participant_ranks(op("move", replace(move, byte_count=0))) == (0,)
    assert operation_participant_ranks(op("move", replace(move, cause="host"))) == (0,)
    swap = replace(move, action=KvCacheAction.SWAP)
    assert operation_participant_ranks(op("move", swap)) == (0,)


def test_movements_do_not_need_a_memory_rate():
    target = runtime(hbm_rate_bps=0)
    target.execute(graph(*filled("a")))
    result = target.execute(
        graph(op("out", kv(KvCacheAction.SWAP, "a", size=BLOCK_BYTES, to="host")), name="out")
    )
    assert result.completed_at_ps == BLOCK_BYTES * COPY
    with pytest.raises(ValueError, match="declares no HBM rate"):
        target.execute(
            graph(
                op("back", kv(KvCacheAction.SWAP, "a", size=BLOCK_BYTES, to="device")),
                op("read", kv(KvCacheAction.READ, "a", size=BLOCK_BYTES), "back"),
                name="read",
            )
        )


def test_the_bottleneck_report_names_the_link_of_each_movement():
    target = runtime()
    target.execute(graph(*filled("a")))
    moves = {
        "copy": kv(KvCacheAction.SWAP, "a", size=BLOCK_BYTES, to="host"),
        "back": kv(KvCacheAction.SWAP, "a", size=BLOCK_BYTES, to="device"),
        "near": kv(KvCacheAction.TRANSFER, "a", size=BLOCK_BYTES, to="gpu:1"),
        "far": kv(KvCacheAction.TRANSFER, "a", size=BLOCK_BYTES, to="gpu:8"),
        "read": kv(KvCacheAction.READ, "a", size=BLOCK_BYTES),
    }
    order = list(moves)
    work = graph(
        *(op(name, moves[name], *order[max(i - 1, 0) : i]) for i, name in enumerate(order)),
        name="moves",
    )
    target.execute(work)
    found = classify_runtime(
        work, target.last_report, target.selected_critical_visits, GPU_ENVELOPES["h100"]
    )
    shares = {
        name: [(share.class_name, share.span_ps) for share in found[name, 0].classes]
        for name in order
    }
    assert shares == {
        "copy": [("dma", BLOCK_BYTES * COPY)],
        "back": [("dma", BLOCK_BYTES * COPY)],
        "near": [("intra-node-collective", BLOCK_BYTES * NVLINK)],
        "far": [("fabric", BLOCK_BYTES * NETWORK)],
        "read": [("kv", BLOCK_BYTES * MEMORY)],
    }


REFUSED = {
    "a place that nothing reaches": (
        kv(KvCacheAction.SWAP, "a", size=BLOCK_BYTES, to="disk"),
        "KV swap 'move': DMA endpoint 'disk' must identify",
    ),
    "a swap to another GPU": (
        kv(KvCacheAction.SWAP, "a", size=BLOCK_BYTES, to="gpu:1"),
        "a swap moves blocks between its own GPU and host memory",
    ),
    "a swap to where the blocks are": (
        kv(KvCacheAction.SWAP, "a", size=BLOCK_BYTES, to="gpu:0"),
        "names the memory of GPU 0, where its blocks already are",
    ),
    "from host memory to host memory": (
        kv(KvCacheAction.TRANSFER, "h", size=BLOCK_BYTES, to="host:1", pool_id="host"),
        "goes from host memory to host memory",
    ),
    "from host memory to a neighbour": (
        kv(KvCacheAction.TRANSFER, "h", size=BLOCK_BYTES, to="gpu:3", pool_id="host"),
        "goes from host memory to GPU 3 of the same node",
    ),
    "a direction without an engine": (
        kv(KvCacheAction.TRANSFER, "a", size=BLOCK_BYTES, to="device"),
        "KV transfer 'move' has no copy engine supporting device_to_device",
    ),
    "a kernel that reads host memory": (
        kv(KvCacheAction.READ, "h", size=BLOCK_BYTES, pool_id="host"),
        "KV read 'move' names blocks in host memory, which no kernel of this runtime reaches",
    ),
    "blocks of another GPU": (
        kv(KvCacheAction.TRANSFER, "g", size=BLOCK_BYTES, to="host", pool_id="gpu:1"),
        "belongs to rank 0, but its blocks are on GPU 1",
    ),
}


@pytest.mark.parametrize("name", REFUSED)
def test_what_no_service_moves_is_refused_and_nothing_changes(name):
    work, message = REFUSED[name]
    target = runtime(
        engines=(engine("copy", CopyDirection.DEVICE_TO_HOST, CopyDirection.HOST_TO_DEVICE),),
        pools=(pool(), pool("host"), pool("gpu:1", tier="gpu:1")),
    )
    target.execute(
        graph(
            *filled("a"),
            *filled("h", pool_id="host"),
            *filled("g", pool_id="gpu:1"),
        )
    )
    before = (target.last_report, repr(target.kv_ledger.report()), target.bypass_ledger.records)
    refused = graph(op("move", work), name="move")
    with pytest.raises(ValueError, match=message):
        target.execute(refused)
    after = (target.last_report, repr(target.kv_ledger.report()), target.bypass_ledger.records)
    assert after == before
    # the name of a refused execution is free, so the caller can correct it and go on
    correct = replace(work, action=KvCacheAction.READ, byte_count=0)
    target.execute(graph(op("move", correct), name="move"))


@pytest.mark.parametrize("action", [KvCacheAction.SWAP, KvCacheAction.TRANSFER])
def test_without_a_pool_only_a_movement_without_bytes_is_a_marker(action):
    target = runtime(pools=None)
    marker = kv(action, "a", to="gpu:8")
    assert target.execute(graph(op("move", marker), released=7)).completed_at_ps == 7
    assert visits(target, "move") == []
    with pytest.raises(ValueError, match=f"KV {action.name} requires a declared KV pool"):
        target.execute(graph(op("move", replace(marker, byte_count=1)), name="more"))


@pytest.mark.parametrize("action", [KvCacheAction.SWAP, KvCacheAction.TRANSFER])
def test_a_movement_without_bytes_takes_no_time_in_a_pool_either(action):
    target = runtime(engines=())
    target.execute(graph(*filled("a")))
    moved = target.execute(graph(op("move", kv(action, "a", to="gpu:8")), name="move", released=7))
    assert moved.completed_at_ps == 7
    assert visits(target, "move") == []
    assert target.last_kv_report.demand("move").source is None


# -- the reducer -----------------------------------------------------------


def step(name: str = "r") -> StepRecord:
    return StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[ScheduledRequest(name, RequestPhase.PREFILL, 4, 0, 4)],
        num_sampled=1,
        sampled_request_ids=[name],
    )


def waiting_step(launch_ps: int = 0, **changes):
    """A kernel, and after it a write and a release that carry no bytes."""

    target = runtime(launch_service_ps=launch_ps, **changes)
    work = graph(
        op("take", kv(KvCacheAction.ALLOCATE, "a")),
        op("kernel", ComputeWork("k", nominal_duration_ps=1000), "take"),
        op("far", ComputeWork("k", nominal_duration_ps=3000), "take", rank=1),
        op("write", kv(KvCacheAction.WRITE, "a", tokens=4), "kernel"),
        op("release", kv(KvCacheAction.RELEASE, "a"), "write"),
        end=("release",),
    )
    result = target.execute(work)
    return work, result, target.last_report


@pytest.mark.parametrize("launch_ps", [0, 7, 5000])
def test_an_operation_that_only_waits_reaches_the_metrics(launch_ps):
    work, result, report = waiting_step(launch_ps)
    ends = {record.operation_id: record.completed_at_ps for record in report.operations}
    kernel = 2 * launch_ps + 1000
    write = max(kernel, 4 * launch_ps)
    assert (ends["kernel"], ends["write"]) == (kernel, write)
    assert ends["release"] == max(write, 5 * launch_ps) == result.completed_at_ps
    metrics = CompletionReducer(VirtualClock()).reduce(step(), work, result, report)
    assert metrics.step_latency_ps == ends["release"]
    assert metrics.request_metrics[0].ttft_ps == ends["release"]


def _event(result, name, **changes):
    """Change the logical completion of one operation in the stream."""

    events = tuple(
        replace(event, **changes)
        if event.operation_id == name
        and event.phase is EventPhase.COMPLETED
        and event.subject_object_id is None
        else event
        for event in result.events
    )
    return replace(result, events=tuple(sorted(events, key=lambda event: event.timestamp_ps)))


def _record(report, name, **changes):
    return replace(
        report,
        operations=tuple(
            replace(record, **changes) if record.operation_id == name else record
            for record in report.operations
        ),
    )


def test_a_waiting_operation_ends_when_its_wait_ends_and_never_else():
    work, result, report = waiting_step(7)
    check_completion_event_projection(work, result, report)
    end = {record.operation_id: record.completed_at_ps for record in report.operations}["write"]
    for shift in (-1, 1):
        with pytest.raises(ValueError, match="disagrees with the runtime record's"):
            check_completion_event_projection(
                work, _event(result, "write", timestamp_ps=end + shift), report
            )
    # even when the event and the record agree, on whatever time but the right one
    launched = next(v.completed_at_ps for v in report.visits if v.operation_id == "write")
    assert launched < end
    for wrong in (end - 1, end + 1, launched):
        forged = _event(result, "write", timestamp_ps=wrong)
        with pytest.raises(ValueError, match=f"it waits for complete at {end} ps"):
            check_completion_event_projection(
                work, forged, _record(report, "write", completed_at_ps=wrong)
            )
    elsewhere = ResourceRef(ResourceKind.HBM_QUEUE, "node-0:gpu-0:hbm")
    with pytest.raises(ValueError, match="which is not a visit of that operation"):
        check_completion_event_projection(
            work, _event(result, "write", resource=elsewhere), report
        )


def test_the_check_needs_the_end_of_everything_it_waits_for():
    work, result, report = waiting_step()
    others = tuple(record for record in report.operations if record.operation_id != "kernel")
    lost = replace(report, operations=others)
    with pytest.raises(ValueError, match="'write' waits for 'kernel', whose completion the"):
        check_completion_event_projection(work, result, lost)


def test_an_operation_with_bytes_cannot_end_by_waiting():
    target = runtime()
    work = graph(
        op("take", kv(KvCacheAction.ALLOCATE, "a")),
        op("write", kv(KvCacheAction.WRITE, "a", tokens=4, size=BLOCK_BYTES), "take"),
        end=("write",),
    )
    result = target.execute(work)
    report = target.last_report
    launch = next(visit for visit in report.visits if visit.operation_id == "write")
    # with its memory visit gone, the write would look like one that only waits
    bare = replace(
        _record(report, "write", completed_at_ps=launch.completed_at_ps + 1),
        visits=tuple(v for v in report.visits if v.resource.kind is not ResourceKind.HBM_QUEUE),
    )
    forged = _event(
        result, "write", timestamp_ps=launch.completed_at_ps + 1, resource=launch.resource
    )
    with pytest.raises(ValueError, match="which is not a visit of that operation"):
        check_completion_event_projection(work, forged, bare)


def test_a_rank_waits_only_for_its_own_part_of_a_collective():
    target = runtime()
    target.execute(graph(*filled("a")))
    exchange = CollectiveWork(
        "all-to-allv", (0, 1, 2), 0, "pairwise", pair_payload_bytes=((0, 1, 100), (1, 2, 900))
    )
    work = graph(
        op("exchange", exchange),
        op(
            "release",
            kv(KvCacheAction.RELEASE, "a"),
            participant_local_depends_on=("exchange",),
        ),
        name="part",
    )
    result = target.execute(work)
    ends = {record.operation_id: record.completed_at_ps for record in target.last_report.operations}
    assert ends == {"exchange": 900 * NVLINK, "release": 100 * NVLINK}
    check_completion_event_projection(work, result, target.last_report)


# -- a served step ---------------------------------------------------------

DIMS = ModelDims(
    num_layers=2,
    hidden_size=64,
    intermediate_size=128,
    num_heads=4,
    num_kv_heads=2,
    head_size=16,
    vocab_size=256,
    dtype_bytes=2,
)
KV_TOKEN = 2 * 2 * 16 * 2
RATE_BPS = 560_000_000_000


def test_a_swapped_prefix_delays_the_first_token_by_its_copy():
    blocks = tuple("abc")

    def second_turn(swapped: bool) -> tuple[int, int]:
        spec = pool(
            block_bytes=BLOCK_TOKENS * KV_TOKEN * 2, num_layers=2, capacity_blocks=4
        )
        sink = DeviceRuntimeStepSink(
            SerialStepLowererConfig(
                dims=DIMS,
                tp_ranks=(0,),
                provider=RooflineProvider(efficiency=0.7),
                gpu=GpuSpec(name="slow", peak_flops=1e12, mem_bandwidth=1e11),
                kv_service_rate_bps=RATE_BPS,
            ),
            runtime=CoarseDeviceRuntime(
                CoarseDeviceProfile(hbm_rate_bps=RATE_BPS, copy_engines=(engine(),)),
                kv_pools=(spec,),
            ),
        )
        clock = VirtualClock()
        sink.bind_clock(clock)
        count = 0

        def play(name, held, start, end, *pool_works):
            nonlocal count
            works = [*pool_works]
            if name:
                works.append(kv(KvCacheAction.WRITE, *held, tokens=(start, end), request_id=name))
                works += [
                    kv(
                        action,
                        *held[first // BLOCK_TOKENS :],
                        tokens=(first, end),
                        size=(end - first) * KV_TOKEN,
                        request_id=name,
                        layer=layer,
                    )
                    for layer in range(2)
                    for action, first in ((KvCacheAction.WRITE, start), (KvCacheAction.READ, 0))
                ]
            scheduled = []
            if name:
                scheduled = [ScheduledRequest(name, RequestPhase.PREFILL, end - start, start, end)]
            record = StepRecord(
                count,
                clock.now_ps,
                scheduled,
                num_sampled=len(scheduled),
                sampled_request_ids=[name] if name else [],
            )
            operations = tuple(
                ExecutionOperation(f"{count}-{index}", 0, "kv", work)
                for index, work in enumerate(works)
            )
            count += 1
            return sink(record, ExecutionObservations(operations=operations))

        first = blocks[:2]
        play("one", first, 0, 8, kv(KvCacheAction.ALLOCATE, *first, request_id="one"))
        play(None, (), 0, 0, kv(KvCacheAction.RELEASE, *first, request_id="one"))
        size = 8 * KV_TOKEN * 2
        out = 0
        back = []
        if swapped:
            swap = kv(KvCacheAction.SWAP, *first, size=size, to="host", request_id=None)
            out = play(None, (), 0, 0, swap).step_latency_ps
            back = [replace(swap, cause="device")]
        found = play(
            "two",
            blocks,
            8,
            10,
            *back,
            kv(KvCacheAction.BIND_PREFIX, *first, tokens=8, request_id="two"),
            kv(KvCacheAction.TOUCH, *first, request_id="two"),
            kv(KvCacheAction.ALLOCATE, blocks[2], request_id="two"),
        )
        return found.request_metrics[0].ttft_ps, out

    kept, nothing = second_turn(False)
    late, out = second_turn(True)
    assert nothing == 0
    assert late - kept == out == 8 * KV_TOKEN * 2 * COPY
