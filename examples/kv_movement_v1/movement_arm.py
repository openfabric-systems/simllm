"""Run the graphs of this study with one version of the packages and say what happened.

    python movement_arm.py PACKAGES OUT now
    python movement_arm.py PACKAGES OUT before

``PACKAGES`` is the folder that contains ``simllm``. With ``before`` it holds the code of the
baseline commit, and only those parts run that this code can do: the movements of M1, the
graph of the known defect, a swap without a pool, and the graphs that must not change.

This program compares nothing with the frozen numbers. ``run_study.py`` does.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    PACKAGES = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(PACKAGES))

import simllm
from simllm.backends import DeviceRuntimeStepSink, SerialStepLowererConfig
from simllm.compute import (
    GPU_ENVELOPES,
    CopyDirection,
    CopyDirectionProfile,
    CopyEngineProfile,
    CopyEngineServiceModel,
    ModelDims,
    RooflineProvider,
    h100_sxm_80gb_seed_profile,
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
    KvPoolSpec,
    OperationCorrelation,
    RequestPhase,
    ResourceKind,
    ResourceRef,
    ScheduledRequest,
    StepRecord,
    VirtualClock,
    check_completion_event_projection,
)

STUDY = Path(__file__).resolve().parent
EXPECTED = json.loads((STUDY / "expectations.json").read_text(encoding="utf-8"))
INPUTS = EXPECTED["inputs"]
MACHINES = INPUTS["machines"]
LAYERS = INPUTS["kv"]["layers"]
TOKEN_BYTES = INPUTS["kv"]["bytes_per_token"]
BLOCK_TOKENS = INPUTS["kv"]["block_tokens"]
PS = 10**12

ALLOCATE, WRITE, READ, SWAP, TRANSFER, RELEASE, EVICT = (
    KvCacheAction[name]
    for name in ("ALLOCATE", "WRITE", "READ", "SWAP", "TRANSFER", "RELEASE", "EVICT")
)
MOVEMENTS = ("to-host", "from-host", "to-gpu-in-node", "to-gpu-in-other-node")
OUT, IN = CopyDirection.DEVICE_TO_HOST, CopyDirection.HOST_TO_DEVICE
WITHIN = CopyDirection.DEVICE_TO_DEVICE
#: what carries bytes away from the memory of a GPU
LINKS = {
    ResourceKind.COPY_ENGINE,
    ResourceKind.NVLINK,
    ResourceKind.NIC,
    ResourceKind.NIC_SEND_QUEUE,
    ResourceKind.NIC_RECEIVE_QUEUE,
}
Rewrite = Callable[[ExecutionOperation], ExecutionOperation]


# Machines and graphs


def engine(name: str, rate: int, *directions: CopyDirection, setup_ps: int = 0):
    """Return a copy engine whose clock moves one byte per cycle."""

    profile = CopyEngineProfile(
        engine_id=name,
        clock_hz=rate,
        direction_profiles=tuple(
            CopyDirectionProfile(
                direction=direction,
                setup_cycles=-(-setup_ps * rate // PS),
                bandwidth_bytes_per_cycle=1.0,
            )
            for direction in directions
        ),
    )
    gpu = h100_sxm_80gb_seed_profile()
    gpu = replace(gpu, calibration=replace(gpu.calibration, copy_engines=(profile,)))
    return CopyEngineServiceModel(gpu, name)


def host_engine(rates: dict[str, int], name: str = "host", setup_ps: int = 0):
    return engine(name, rates["host"], OUT, IN, setup_ps=setup_ps)


def profile(rates: dict[str, int], engines=None, **changes: int) -> CoarseDeviceProfile:
    if engines is None:
        engines = (host_engine(rates),)
    fields = {
        "hbm_rate_bps": 8 * rates["memory"],
        "nvlink_rate_bps": 8 * rates["nvlink"],
        "rnic_rate_bps": 8 * rates["network"],
        "copy_engines": tuple(engines),
    }
    return CoarseDeviceProfile(**(fields | changes))


def pool(name: str, blocks: int, **changes: Any) -> KvPoolSpec:
    fields = {
        "pool_id": name,
        "block_bytes": BLOCK_TOKENS * TOKEN_BYTES,
        "block_tokens": BLOCK_TOKENS,
        "capacity_blocks": blocks,
        "tier": "host" if name == "host" else "device",
    }
    return KvPoolSpec(**(fields | changes))


def names(prefix: str, tokens: int) -> tuple[str, ...]:
    return tuple(f"{prefix}-{index}" for index in range(-(-tokens // BLOCK_TOKENS)))


def kv(action: KvCacheAction, blocks, *, tokens=None, to=None, size=0, **changes) -> KvCacheWork:
    """Return a KV operation; ``tokens`` is a count from the start or an interval."""

    start, end = (0, tokens) if isinstance(tokens, int) else tokens or (None, None)
    fields = {
        "pool_id": "gpu-0",
        "request_id": "r",
        "block_ids": tuple(blocks),
        "token_start": start,
        "token_end": end,
        "byte_count": size,
        "cause": to,
    }
    return KvCacheWork(action, **(fields | changes))


def op(name: str, work, *after: str, rank: int = 0, request: str = "r") -> ExecutionOperation:
    """Return an operation; each of its ranks waits for its own part of what is before."""

    return ExecutionOperation(
        name,
        rank,
        f"queue-{name}",
        work,
        participant_local_depends_on=after,
        correlation=OperationCorrelation(request_ids=(request,)),
    )


def kernel(duration: int, *, memory: bool = True) -> ComputeWork:
    return ComputeWork("kernel", hbm_bytes=int(memory), nominal_duration_ps=duration)


def is_movement(operation: ExecutionOperation) -> bool:
    work = operation.work
    return (
        isinstance(work, KvCacheWork) and work.action in (SWAP, TRANSFER) and work.byte_count > 0
    )


class Bench:
    """A runtime, and what each movement on it did with its bytes."""

    def __init__(self, runtime: CoarseDeviceRuntime, rewrite: Rewrite | None = None) -> None:
        self.runtime = runtime
        self.rewrite = rewrite or (lambda operation: operation)
        self.steps = 0
        self.visits: list[Any] = []
        self.movements = 0
        self.wrong: list[str] = []
        self.moved: Counter[tuple[str, str]] = Counter()

    def run(self, name: str, operations, *, released: int = 0, end: tuple[str, ...] = ()):
        graph = ExecutionGraph(
            name,
            self.steps,
            released,
            tuple(self.rewrite(operation) for operation in operations),
            completion_operation_ids=end,
        )
        result = self.runtime.execute(graph)
        self.watch(graph, result, self.runtime.last_report)
        return graph, result, self.runtime.last_report

    def watch(self, graph, result, report) -> None:
        self.steps += 1
        self.visits.extend(report.visits)
        for operation in filter(is_movement, graph.operations):
            work, name = operation.work, operation.operation_id
            self.movements += 1
            self.moved[work.pool_id, work.action.value] += work.byte_count
            carried = [visit.service_bytes for visit in on_links(report, name)]
            ended = [
                event.completed_bytes
                for event in result.events
                if event.operation_id == name
                and event.phase is EventPhase.COMPLETED
                and event.subject_object_id is None
            ]
            if not carried == ended == [work.byte_count]:
                self.wrong.append(f"{graph.execution_id} {name}: {carried} {ended}")

    def bytes(self) -> dict[str, Any]:
        counted = {
            (row.pool_id, action): getattr(row, f"{action}_bytes")
            for row in self.runtime.last_kv_report.pools
            for action in ("swap", "transfer")
        }
        return {
            "movements": self.movements,
            "bytes": self.moved.total(),
            "wrong": self.wrong,
            "as_in_the_ledger": {key: size for key, size in counted.items() if size}
            == dict(self.moved),
        }


def on_links(report, name: str) -> list[Any]:
    """Return the visits that take the bytes of an operation over a link."""

    return [
        visit
        for visit in report.visits
        if visit.operation_id == name and visit.resource.kind in LINKS and visit.service_bytes
    ]


def times(report, name: str, since: int = 0) -> list[int]:
    """Return when an operation started, when it left its resources and when it completed.

    A visit without a duration does not count as a start. A send to a card that the runtime
    models has one, its admission to the card that sends.
    """

    record = next(row for row in report.operations if row.operation_id == name)
    served = [
        visit
        for visit in report.visits
        if visit.operation_id == name
        and visit.resource.kind is not ResourceKind.HOST_LAUNCH_QUEUE
        and visit.finished_at_ps > visit.started_at_ps
    ]
    start = min((visit.started_at_ps for visit in served), default=record.eligible_at_ps)
    finish = max((visit.finished_at_ps for visit in served), default=start)
    return [start - since, finish - since, record.completed_at_ps - since]


# M1, single movements


def movement(name: str, rewrite: Rewrite | None = None) -> tuple[Bench, dict[str, list[int]]]:
    cell = EXPECTED["predicted"]["movements"][name]
    rates, tokens = MACHINES[cell["machine"]], cell["tokens"]
    overheads = INPUTS["overheads"] if cell["overheads"] else {}
    costs = {
        key: overheads.get(key, 0) for key in ("launch_service_ps", "completion_delivery_ps")
    }
    blocks, size = names("block", tokens), tokens * TOKEN_BYTES
    works = {
        "allocate": kv(ALLOCATE, blocks),
        "write": kv(WRITE, blocks, tokens=tokens, size=size),
        "to-host": kv(SWAP, blocks, size=size, to="host"),
        "from-host": kv(SWAP, blocks, size=size, to="device"),
        "to-gpu-in-node": kv(TRANSFER, blocks, size=size, to="gpu:1"),
        "to-gpu-in-other-node": kv(TRANSFER, blocks, size=size, to="gpu:8"),
        "release": kv(RELEASE, blocks),
    }
    engines = (host_engine(rates, setup_ps=overheads.get("copy_setup_ps", 0)),)
    bench = Bench(
        CoarseDeviceRuntime(
            profile(rates, engines, **costs), kv_pools=(pool("gpu-0", len(blocks)),)
        ),
        rewrite,
    )
    order = list(works)
    _, _, report = bench.run(
        name,
        [
            op(step, work, *order[max(index - 1, 0) : index])
            for index, (step, work) in enumerate(works.items())
        ],
    )
    return bench, {step: times(report, step) for step in order}


# M2, shared resources


def sharing(name: str, rewrite: Rewrite | None = None) -> tuple[Bench, dict[str, list[int]]]:
    rates = MACHINES["h100"]
    tokens, takes = INPUTS["sharing"]["tokens"], INPUTS["sharing"]["kernel_ps"]
    size = tokens * TOKEN_BYTES
    blocks = {request: names(request, tokens) for request in "abcd"}
    home = {"a": ("gpu-0", 0), "b": ("gpu-0", 0), "c": ("gpu-0", 0), "d": ("gpu-1", 1)}

    def work(action: KvCacheAction, request: str, **more: Any) -> KvCacheWork:
        return kv(action, blocks[request], pool_id=home[request][0], request_id=request, **more)

    def move(name: str, action: KvCacheAction, to: str, *after: str) -> ExecutionOperation:
        request = name[0]
        return op(name, work(action, request, size=size, to=to), *after, rank=home[request][1])

    here = op("kernel", kernel(takes))
    there = op("kernel-1", kernel(takes), rank=1)
    near, far = "gpu:1", "gpu:8"
    cells = {
        "one-engine": [move("a-out", SWAP, "host"), move("b-out", SWAP, "host")],
        "two-engines": [move("a-out", SWAP, "host"), move("b-out", SWAP, "host")],
        "out-and-in": [move("a-out", SWAP, "host"), move("c-in", SWAP, "device")],
        "kernel-and-copy": [here, move("a-out", SWAP, "host")],
        "kernel-without-memory": [
            op("kernel", kernel(takes, memory=False)), move("a-out", SWAP, "host")
        ],
        "copy-within": [move("a-copy", TRANSFER, "device")],
        "send-beside-kernels": [move("a-send", TRANSFER, near), here, there],
        "two-sends": [move("a-send", TRANSFER, near), move("b-send", TRANSFER, near)],
        "two-senders": [move("a-send", TRANSFER, near), move("d-send", TRANSFER, "gpu:2")],
        "two-far-sends": [move("a-send", TRANSFER, far), move("b-send", TRANSFER, far)],
        "two-far-senders": [move("a-send", TRANSFER, far), move("d-send", TRANSFER, far)],
        "two-far-senders-one-receiver": [
            move("a-send", TRANSFER, far), move("d-send", TRANSFER, far)
        ],
        "from-host-memory": [move("c-send", TRANSFER, far)],
        "both-ends-ready": [
            op("kernel", kernel(takes // 2)),
            there,
            move("a-send", TRANSFER, near, "kernel", "kernel-1"),
        ],
    }
    engines = [host_engine(rates), engine("within", rates["memory"] // 2, WITHIN)]
    if name == "two-engines":
        engines.append(host_engine(rates, "host-2"))
    bench = Bench(
        CoarseDeviceRuntime(
            profile(rates, engines),
            kv_pools=(pool("gpu-0", 3 * len(blocks["a"])), pool("gpu-1", len(blocks["d"]))),
            receiver_ingress=name == "two-far-senders-one-receiver",
        ),
        rewrite,
    )
    _, before, _ = bench.run(
        "fill",
        [
            operation
            for request, (_, rank) in home.items()
            for operation in (
                op(f"{request}-take", work(ALLOCATE, request), rank=rank),
                op(
                    f"{request}-fill", work(WRITE, request, tokens=tokens), f"{request}-take",
                    rank=rank,
                ),
            )
        ]
        + [move("c-out", SWAP, "host", "c-fill")],
    )
    # late enough that every link is free again
    released = before.completed_at_ps + PS
    graph, _, report = bench.run(name, cells[name], released=released)
    return bench, {
        operation.operation_id: times(report, operation.operation_id, released)
        for operation in graph.operations
    }


# M3, a handoff


def step_record(index: int, now: int, phase: RequestPhase, new: int, context: int) -> StepRecord:
    return StepRecord(
        index,
        now,
        [ScheduledRequest("r", phase, new, context - new, context)],
        num_sampled=1,
        sampled_request_ids=["r"],
    )


def handoff(where: str) -> tuple[Bench, dict[str, Any]]:
    """Compute the prompt on GPU 0 and the second token on another GPU."""

    rates, there = MACHINES["h100"], {"near": 1, "far": 8}[where]
    tokens, blocks = INPUTS["handoff"]["tokens"], names("block", INPUTS["handoff"]["tokens"])
    size, target = tokens * TOKEN_BYTES, f"gpu-{there}"
    bench = Bench(
        CoarseDeviceRuntime(
            profile(rates), kv_pools=(pool("gpu-0", len(blocks)), pool(target, len(blocks)))
        )
    )
    clock = VirtualClock()
    reducer = CompletionReducer(clock)

    def step(phase: RequestPhase, new: int, context: int, *operations: ExecutionOperation):
        record = step_record(bench.steps, clock.now_ps, phase, new, context)
        end = (operations[-1].operation_id,)
        ran = bench.run(phase.value, operations, released=clock.now_ps, end=end)
        return reducer.reduce(record, *ran).request_metrics[0]

    first = step(
        RequestPhase.PREFILL,
        tokens,
        tokens,
        op("take", kv(ALLOCATE, blocks)),
        op("prefill", kernel(INPUTS["handoff"]["prefill_ps"]), "take"),
        op("filled", kv(WRITE, blocks, tokens=tokens), "prefill"),
    )
    second = step(
        RequestPhase.DECODE,
        1,
        tokens + 1,
        op("take-there", kv(ALLOCATE, blocks, pool_id=target), rank=there),
        op("send", kv(TRANSFER, blocks, size=size, to=f"gpu:{there}"), "take-there"),
        op("arrived", kv(WRITE, blocks, tokens=tokens, pool_id=target), "send", rank=there),
        op("leave", kv(RELEASE, blocks), "send"),
        op(
            "read", kv(READ, blocks, tokens=tokens, size=size, pool_id=target), "arrived",
            rank=there,
        ),
        op("decode", kernel(INPUTS["handoff"]["decode_ps"]), "read", rank=there),
    )
    return bench, {
        "ttft_ps": second.ttft_ps,
        "ttft_after_the_first_step_ps": first.ttft_ps,
        "tpot_ps": str(second.tpot_ps),
        "attribution_of_the_second_step_ps": {
            name: value for name, value in vars(second.attribution).items() if value
        },
    }


# M4, a second turn


def second_turn(name: str, arm: str, link: int | None = None) -> tuple[Bench, dict[str, Any]]:
    """Let a conversation come back whose first turn was kept, computed again or swapped in."""

    cell = INPUTS["restore"][name]
    held, new = cell["held_tokens"], cell["new_tokens"]
    whole, model = INPUTS["kv"], ModelDims(
        num_layers=LAYERS, hidden_size=4096, intermediate_size=14336, num_heads=32,
        num_kv_heads=INPUTS["kv"]["kv_heads"], head_size=INPUTS["kv"]["head_size"],
        vocab_size=128256, dtype_bytes=INPUTS["kv"]["element_bytes"],
    )
    gpu, efficiency = GPU_ENVELOPES[cell["machine"]], 0.7
    rate = round(efficiency * gpu.mem_bandwidth * 8)
    blocks = names("block", held + new + 1)
    link = link or MACHINES[cell["machine"]]["host"]
    sink = DeviceRuntimeStepSink(
        SerialStepLowererConfig(
            dims=model,
            gpu=gpu,
            tp_ranks=(0,),
            provider=RooflineProvider(efficiency=efficiency),
            kv_service_rate_bps=rate,
        ),
        runtime=CoarseDeviceRuntime(
            CoarseDeviceProfile(
                hbm_rate_bps=rate, copy_engines=(host_engine({"host": link}),)
            ),
            kv_pools=(pool("gpu-0", len(blocks) + 1, num_layers=LAYERS),),
        ),
    )
    clock = VirtualClock()
    sink.bind_clock(clock)

    def step(*lifecycle: KvCacheWork, request: str | None = None, start: int = 0, end: int = 0):
        works = list(lifecycle)
        scheduled = []
        if request is not None:
            covered = blocks[: len(names("", end))]
            works.append(kv(WRITE, covered, tokens=(start, end), request_id=request))
            works += [
                kv(
                    action,
                    covered[first // BLOCK_TOKENS :],
                    tokens=(first, end),
                    size=(end - first) * TOKEN_BYTES // LAYERS,
                    request_id=request,
                    layer=layer,
                )
                for layer in range(LAYERS)
                for action, first in ((WRITE, start), (READ, 0))
            ]
            phase = RequestPhase.PREFILL if end - start > 1 else RequestPhase.DECODE
            scheduled = [ScheduledRequest(request, phase, end - start, 0, end)]
        index = len(sink.outcomes)
        return sink(
            StepRecord(
                index,
                clock.now_ps,
                scheduled,
                num_sampled=len(scheduled),
                sampled_request_ids=[item.request_id for item in scheduled],
            ),
            ExecutionObservations(
                operations=tuple(
                    ExecutionOperation(f"{index}-{number}", 0, "kv", work)
                    for number, work in enumerate(works)
                )
            ),
        )

    assert whole["bytes_per_token"] % LAYERS == 0 == held % BLOCK_TOKENS
    first, total = blocks[: held // BLOCK_TOKENS], blocks[: len(names("", held + new))]
    added = total[len(first) :]
    step(kv(ALLOCATE, first, request_id="one"), request="one", end=held)
    step(kv(RELEASE, first, request_id="one"))
    size = held * TOKEN_BYTES
    prepare = {
        "kept": (),
        "again": (kv(EVICT, first, request_id=None, to="capacity"),),
        "swapped": (kv(SWAP, first, size=size, to="host", request_id=None),),
    }[arm]
    prepared = step(*prepare).step_latency_ps
    if arm == "again":
        found = step(
            kv(ALLOCATE, total, request_id="two"), request="two", end=held + new
        )
    else:
        back = [kv(SWAP, first, size=size, to="device", request_id=None)]
        found = step(
            *(back if arm == "swapped" else ()),
            kv(KvCacheAction.BIND_PREFIX, first, tokens=held, request_id="two"),
            kv(KvCacheAction.TOUCH, first, request_id="two"),
            kv(ALLOCATE, added, request_id="two"),
            request="two",
            start=held,
            end=held + new,
        )
    more = blocks[len(total) : len(names("", held + new + 1))]
    after = step(
        *([kv(ALLOCATE, more, request_id="two")] if more else ()),
        request="two",
        start=held + new,
        end=held + new + 1,
    )
    bench = Bench(sink.runtime)
    for outcome in sink.outcomes:
        bench.watch(outcome.graph, outcome.execution_result, outcome.runtime_report)
    return bench, {
        "step_before_ps": prepared,
        "ttft_ps": found.request_metrics[0].ttft_ps,
        "tpot_ps": str(after.request_metrics[0].tpot_ps),
        "steps": len(sink.outcomes),
    }


def restore(name: str, benches: list[Bench]) -> dict[str, Any]:
    predicted = EXPECTED["predicted"]["restore"][name]
    links = {
        "slower_link": predicted["slower_link"]["bytes_per_second"],
        "faster_link": predicted["faster_link"]["bytes_per_second"],
    }
    runs = {arm: second_turn(name, arm) for arm in ("kept", "again", "swapped")} | {
        arm: second_turn(name, "swapped", link) for arm, link in links.items()
    }
    benches += [bench for bench, _ in runs.values()]
    return {arm: answer for arm, (_, answer) in runs.items()}


# M5, two pools


def offload(rewrite: Rewrite | None = None) -> tuple[Bench, list[dict[str, Any]]]:
    rates, sizes = MACHINES["h100"], INPUTS["offload"]
    bench = Bench(
        CoarseDeviceRuntime(
            profile(rates),
            kv_pools=(pool("gpu-0", sizes["device_blocks"]), pool("host", sizes["host_blocks"])),
        ),
        rewrite,
    )
    block = BLOCK_TOKENS * TOKEN_BYTES
    a, b, stored = ("0", "1", "2", "3"), ("4", "5", "6", "7"), ("w", "x", "y", "z")
    whole, half = 4 * BLOCK_TOKENS, 2 * BLOCK_TOKENS

    def host(action: KvCacheAction, blocks, **more: Any) -> KvCacheWork:
        return kv(action, blocks, pool_id="host", request_id="b", **more)

    def of(request: str, action: KvCacheAction, blocks, **more: Any) -> KvCacheWork:
        return kv(action, blocks, request_id=request, **more)

    gone, back = b[2:], a[:2]
    steps = {
        "a and b fill four blocks each": [
            of("a", ALLOCATE, a),
            of("b", ALLOCATE, b),
            of("a", WRITE, a, tokens=whole, size=4 * block),
            of("b", WRITE, b, tokens=whole, size=4 * block),
        ],
        "b is stored and gives its blocks back": [
            host(ALLOCATE, stored),
            of("b", TRANSFER, b, size=4 * block, to="host"),
            host(WRITE, stored, tokens=whole),
            of("b", RELEASE, b),
        ],
        "a takes two of them and fills them": [
            kv(EVICT, gone, request_id=None, to="capacity"),
            of("a", ALLOCATE, gone),
            of("a", WRITE, gone, tokens=(whole, whole + half), size=2 * block),
        ],
        "a ends": [of("a", RELEASE, a + gone)],
        "b finds two blocks, loads the other two and reads all": [
            of("b", KvCacheAction.BIND_PREFIX, b[:2], tokens=half),
            of("b", KvCacheAction.TOUCH, b[:2]),
            kv(EVICT, back, request_id=None, to="capacity"),
            of("b", ALLOCATE, back),
            host(TRANSFER, stored[2:], size=2 * block, to="device"),
            of("b", WRITE, back, tokens=(half, whole)),
            of("b", READ, b[:2] + back, tokens=whole, size=4 * block),
            host(RELEASE, stored),
        ],
    }
    rows, now = [], 0
    for index, (after, works) in enumerate(steps.items()):
        order = [f"{index}-{number}" for number in range(len(works))]
        _, result, _ = bench.run(
            after,
            [
                op(name, work, *order[max(number - 1, 0) : number])
                for number, (name, work) in enumerate(zip(order, works, strict=True))
            ],
            released=now,
        )
        here, there = (bench.runtime.last_kv_report.pool(name) for name in ("gpu-0", "host"))
        rows.append(
            {
                "after": after,
                "device": [here.live_blocks, here.reclaimable_blocks, here.free_blocks],
                "host": [there.live_blocks, there.reclaimable_blocks, there.free_blocks],
                "takes_ps": result.completed_at_ps - now,
                "device_transfer_bytes": here.transfer_bytes,
                "host_transfer_bytes": there.transfer_bytes,
            }
        )
        now = result.completed_at_ps
    return bench, rows


# M7, the same bytes in the operations that the runtime had before


def to_another_gpu(operation: ExecutionOperation) -> bool:
    return is_movement(operation) and operation.work.cause.startswith("gpu:")


def as_dma(operation: ExecutionOperation) -> ExecutionOperation:
    """Put a DMA operation in the place of a movement by a copy engine."""

    if not is_movement(operation) or to_another_gpu(operation):
        return operation
    work = operation.work
    swapped_out = work.action is SWAP and work.cause == "device"
    source = "host" if work.pool_id == "host" or swapped_out else "device"
    return replace(
        operation, work=DmaWork(operation.operation_id, source, work.cause, work.byte_count)
    )


def as_exchange(name: str) -> Rewrite:
    """Put an all-to-all with one pair in the place of one movement to another GPU."""

    def rewrite(operation: ExecutionOperation) -> ExecutionOperation:
        if operation.operation_id != name:
            return operation
        ends = (operation.rank, int(operation.work.cause.removeprefix("gpu:")))
        pairs = ((*ends, operation.work.byte_count),)
        work = CollectiveWork("all-to-allv", ends, 0, "pairwise", pair_payload_bytes=pairs)
        return replace(operation, work=work)

    return rewrite


def same_service() -> dict[str, dict[str, bool]]:
    """Compare every movement of M1, M2 and M5 with the work that it stands for."""

    plays: dict[str, Callable[[Rewrite | None], tuple[Bench, Any]]] = {
        f"{family.__name__} {name}": lambda rewrite, family=family, name=name: family(name, rewrite)
        for family, group in ((movement, "movements"), (sharing, "sharing"))
        for name in EXPECTED["predicted"][group]
    } | {"offload": offload}
    copies, sends = {}, {}
    for name, play in plays.items():
        seen: list[ExecutionOperation] = []

        def look(operation: ExecutionOperation, seen=seen) -> ExecutionOperation:
            seen.append(operation)
            return operation

        bench, _ = play(look)
        if any(is_movement(item) and not to_another_gpu(item) for item in seen):
            copies[name] = play(as_dma)[0].visits == bench.visits
        for item in filter(to_another_gpu, seen):
            twin, _ = play(as_exchange(item.operation_id))
            both = [send_times(one.visits, item.operation_id) for one in (bench, twin)]
            sends[f"{name} {item.operation_id}"] = both[0] == both[1] and len(both[0]) == 1
    return {"copies": copies, "sends": sends}


def send_times(visits, name: str) -> list[tuple[Any, ...]]:
    return [
        (
            visit.resource, visit.service_bytes, visit.started_at_ps, visit.finished_at_ps,
            visit.completed_at_ps,
        )
        for visit in visits
        if visit.operation_id == name and visit.resource.kind in LINKS and visit.service_bytes
    ]


# M8, what the runtime refuses


def refusals() -> dict[str, list[dict[str, Any]]]:
    """Offer every graph that has no service to a runtime with filled pools."""

    rates = MACHINES["h100"]
    size = BLOCK_TOKENS * TOKEN_BYTES
    small = size // 2
    every = [host_engine(rates), engine("within", rates["memory"] // 2, WITHIN)]
    layered = pool("gpu-0", 4, num_layers=LAYERS)

    def offer(work: KvCacheWork, *, pools=None, engines=every, out: str | None = None):
        """Execute ``work`` after a graph that fills one block in each pool."""

        if pools is None:
            pools = (pool("gpu-0", 4), pool("host", 4))
        runtime = CoarseDeviceRuntime(profile(rates, engines), kv_pools=pools or None)
        bench = Bench(runtime)
        fill = []
        for spec in pools:
            whole = {"pool_id": spec.pool_id}
            fill += [
                op(f"take {spec.pool_id}", kv(ALLOCATE, ("x", "y"), **whole)),
                op(
                    f"fill {spec.pool_id}",
                    kv(WRITE, ("x", "y"), tokens=2 * BLOCK_TOKENS, **whole),
                    f"take {spec.pool_id}",
                ),
            ]
            if spec.num_layers:
                fill += [
                    op(
                        f"fill layer {layer}",
                        kv(
                            WRITE, ("x", "y"), tokens=2 * BLOCK_TOKENS, layer=layer,
                            size=2 * size // LAYERS, **whole,
                        ),
                        f"fill {spec.pool_id}",
                    )
                    for layer in range(LAYERS)
                ]
        if out is not None:
            fill.append(op("out", kv(SWAP, (out,), size=size, to="host"), "fill gpu-0"))
        bench.run("fill", fill or [op("nothing", kernel(1))])

        def state() -> tuple[Any, ...]:
            ledger = runtime.kv_ledger
            return (
                runtime.last_report,
                runtime.last_kv_report,
                None if ledger is None else ledger.report(),
                runtime.bypass_ledger.records,
            )

        before = state()
        try:
            bench.run("refused", [op("refused", work)], released=PS)
        except ValueError as error:
            return {"message": str(error), "state_unchanged": state() == before}
        return {"message": None, "state_unchanged": state() == before}

    one = ("x",)
    layer = {"tokens": (0, BLOCK_TOKENS), "size": size // LAYERS, "layer": 0}
    return {
        "a swap without a KV pool": [offer(kv(SWAP, one, size=size, to="host"), pools=())],
        "a transfer without a KV pool": [
            offer(kv(TRANSFER, one, size=size, to=to), pools=()) for to in ("host", "gpu:1")
        ],
        "a transfer that does not say where to": [offer(kv(TRANSFER, one, size=size))],
        "a swap without a copy engine for its direction": [
            offer(kv(SWAP, one, size=size, to="host"), engines=engines)
            for engines in ((), every[1:], [engine("in", rates["host"], IN)])
        ],
        "a swap to a place that no copy engine reaches": [
            offer(kv(SWAP, one, size=size, to="disk"))
        ],
        "a swap to another GPU": [
            offer(kv(SWAP, one, size=size, to=to)) for to in ("gpu:1", "gpu:8")
        ],
        "a transfer from host memory to host memory": [
            offer(kv(TRANSFER, one, size=size, to="host", pool_id="host")),
            offer(kv(TRANSFER, one, size=size, to="host"), out="x"),
        ],
        "a transfer from host memory to another GPU of the node": [
            offer(kv(TRANSFER, one, size=size, to="gpu:1", pool_id="host")),
            offer(kv(TRANSFER, one, size=size, to="gpu:7"), out="x"),
        ],
        "a read of blocks that are in host memory": [
            offer(kv(READ, one, tokens=BLOCK_TOKENS, size=size, pool_id="host")),
            offer(kv(READ, one, tokens=BLOCK_TOKENS, size=size), out="x"),
        ],
        "a layer writes into blocks that are in host memory": [
            offer(kv(WRITE, one, **layer), pools=(layered,), out="x")
        ],
        "one transfer of blocks that are in two places": [
            offer(kv(TRANSFER, ("x", "y"), size=2 * size, to="gpu:8"), out="x")
        ],
        "a swap that moves less than its blocks hold": [
            offer(kv(SWAP, ("x", "y"), size=size + small, to="host"))
        ],
    }


# M9, operations that only wait


def known_defect(launch_ps: int, size: int = 0):
    """Return the four operations that the reducer refused, and what the runtime says of them."""

    blocks = ("x",)
    bench = Bench(
        CoarseDeviceRuntime(
            profile(MACHINES["h100"], launch_service_ps=launch_ps), kv_pools=(pool("gpu-0", 1),)
        )
    )
    ran = bench.run(
        "known defect",
        [
            op("take", kv(ALLOCATE, blocks)),
            op("kernel", kernel(1000), "take"),
            op("write", kv(WRITE, blocks, tokens=BLOCK_TOKENS, size=size), "kernel"),
            op("release", kv(RELEASE, blocks), "write"),
        ],
        end=("release",),
    )
    return step_record(0, 0, RequestPhase.PREFILL, BLOCK_TOKENS, BLOCK_TOKENS), *ran


def refusal(action: Callable[..., Any], *arguments: Any) -> str | None:
    try:
        action(*arguments)
    except ValueError as error:
        return str(error)
    return None


def reduced(record, graph, result, report) -> str | None:
    """Return why the reducer refuses a step, or nothing."""

    return refusal(CompletionReducer(VirtualClock()).reduce, record, graph, result, report)


def forgeries(launch_ps: int) -> dict[str, dict[str, str | None]]:
    """Change what the runtime says of one operation, and let the reducer look at it.

    The answers are those of the reducer and of its check of completion times alone, since
    the reducer has other checks that come first.
    """

    def forge(step, *, by: int = 0, at: int | None = None, resource=None, record: bool = False):
        plan, graph, result, report = step
        true = next(row for row in report.operations if row.operation_id == "write")
        time = true.completed_at_ps + by if at is None else at
        events = [
            replace(event, timestamp_ps=time, resource=resource or event.resource)
            if event.operation_id == "write"
            and event.phase is EventPhase.COMPLETED
            and event.subject_object_id is None
            else event
            for event in result.events
        ]
        events.sort(key=lambda event: event.timestamp_ps)
        if record:
            rows = [
                replace(row, completed_at_ps=time) if row is true else row
                for row in report.operations
            ]
            report = replace(report, operations=tuple(rows))
        result = replace(result, events=tuple(events))
        return {
            "reducer": reduced(plan, graph, result, report),
            "its check of completion times": refusal(
                check_completion_event_projection, graph, result, report
            ),
        }

    waiting = known_defect(launch_ps)
    serving = known_defect(launch_ps, BLOCK_TOKENS * TOKEN_BYTES)
    launch = next(visit for visit in serving[3].visits if visit.operation_id == "write")
    memory = ResourceRef(ResourceKind.HBM_QUEUE, "node-0:gpu-0:hbm")
    assert not any([*forge(waiting).values(), *forge(serving).values()])
    return {
        "a waiting operation ends one picosecond early": forge(waiting, by=-1),
        "a waiting operation ends one picosecond late": forge(waiting, by=1),
        "a waiting operation and its record end one picosecond late": forge(
            waiting, by=1, record=True
        ),
        "a waiting operation ends on a resource that it never used": forge(
            waiting, resource=memory
        ),
        "a write with bytes ends at its launch": forge(
            serving, at=launch.completed_at_ps, resource=launch.resource, record=True
        ),
    }


# M10, what stays


def unchanged() -> dict[str, str]:
    """Return everything that the runtime says of graphs without a movement of KV bytes."""

    rates = MACHINES["h100"]
    size = BLOCK_TOKENS * TOKEN_BYTES
    every = (engine("all", rates["host"], *CopyDirection),)

    def tell(pools, *graphs, **costs: int) -> str:
        bench = Bench(CoarseDeviceRuntime(profile(rates, every, **costs), kv_pools=pools))
        lines = []
        for index, operations in enumerate(graphs):
            _, result, report = bench.run(f"graph {index}", operations, released=index * PS)
            lines += [repr(result), repr(report), repr(bench.runtime.last_kv_report)]
        return "\n".join(lines) + "\n"

    def accesses(layers: int | None) -> list[ExecutionOperation]:
        found = [op("take", kv(ALLOCATE, ("x", "y")))]
        if layers:
            found.append(op("commit", kv(WRITE, ("x", "y"), tokens=20), "take"))
        last, part = found[-1].operation_id, size * 20 // BLOCK_TOKENS // (layers or 1)
        for layer in range(layers or 1):
            label = layer if layers else None
            for action in (WRITE, READ):
                name = f"{action.value}-{layer}"
                found.append(
                    op(name, kv(action, ("x", "y"), tokens=20, size=part, layer=label), last)
                )
                last = name
            found.append(op(f"kernel-{layer}", kernel(10**7), last))
            last = f"kernel-{layer}"
        return [*found, op("free", kv(RELEASE, ("x", "y")), last)]

    others = [
        op("kernel", kernel(10**6)),
        op("copy", DmaWork("copy", "device", "host", size), "kernel"),
        op("tell", ControlWork("go", (1, 8, 9), 64), "kernel"),
        op("reduce", CollectiveWork("all-reduce", (0, 1), size, "ring"), "copy"),
        op("load", DmaWork("load", "host", "device", size), "reduce"),
    ]
    marks = [
        op(f"{action.value}-{index}", kv(action, ("x",), to=to), "kernel")
        for action in (SWAP, TRANSFER)
        for index, to in enumerate(("host", "device", "gpu:1", "gpu:8"))
    ]
    filled = [
        op("take", kv(ALLOCATE, ("x", "y"))),
        op("fill", kv(WRITE, ("x", "y"), tokens=2 * BLOCK_TOKENS), "take"),
    ]
    life = [
        op("free", kv(RELEASE, ("x", "y"))),
        op("bind", kv(KvCacheAction.BIND_PREFIX, ("x",), tokens=BLOCK_TOKENS, request_id="s")),
        op("touch", kv(KvCacheAction.TOUCH, ("x",), request_id="s"), "bind"),
        op("evict", kv(EVICT, ("y",), request_id=None, to="capacity")),
        op("take", kv(ALLOCATE, ("y", "z"), request_id="s"), "evict"),
        op("again", kv(KvCacheAction.RECOMPUTE, (), tokens=8, request_id="s"), "take"),
    ]
    costs = {"launch_service_ps": 2 * 10**6, "completion_delivery_ps": 10**6}
    plain, layered = pool("gpu-0", 4), pool("gpu-0", 4, num_layers=LAYERS)
    return {
        "reads and writes": tell((plain,), accesses(None), others)
        + tell((plain,), accesses(None), others, **costs)
        + tell((layered,), accesses(LAYERS), others),
        "swaps and transfers without bytes": tell(None, [*others, *marks])
        + tell(None, [*others, *marks], **costs)
        + tell((plain,), filled, [*others, *marks])
        + tell((plain,), filled, [*others, *marks], **costs),
        "a pool without swaps and transfers": tell((plain,), filled, life, others)
        + tell((plain,), filled, life, others, **costs),
    }


# Both versions of the packages


def swap_without_pool() -> dict[str, Any]:
    """Offer a swap with bytes to a runtime without a KV pool."""

    bench = Bench(CoarseDeviceRuntime(profile(MACHINES["h100"])))
    swap = kv(SWAP, ("x",), size=BLOCK_TOKENS * TOKEN_BYTES, to="host")
    try:
        _, result, _ = bench.run("no pool", [op("swap", swap)])
    except ValueError as error:
        return {"message": str(error), "takes_ps": None}
    return {"message": None, "takes_ps": result.completed_at_ps}


def common() -> tuple[dict[str, Any], list[Bench]]:
    benches, rows = [], {}
    for name in EXPECTED["predicted"]["movements"]:
        bench, rows[name] = movement(name)
        benches.append(bench)
    return {
        "movements": rows,
        "known_defect": {str(launch): reduced(*known_defect(launch)) for launch in (0, 7)},
        "swap_without_pool": swap_without_pool(),
    }, benches


def new_code(benches: list[Bench]) -> dict[str, Any]:
    """Run what only the packages with this feature can do."""

    predicted = EXPECTED["predicted"]
    shared, handed = {}, {}
    for name in predicted["sharing"]:
        bench, shared[name] = sharing(name)
        benches.append(bench)
    for name in predicted["handoff"]:
        bench, handed[name] = handoff(name)
        benches.append(bench)
    turns = {name: restore(name, benches) for name in predicted["restore"]}
    bench, stored = offload()
    benches.append(bench)
    parts = [bench.bytes() for bench in benches]
    return {
        "sharing": shared,
        "handoff": handed,
        "restore": turns,
        "offload": stored,
        "bytes": {
            "runtimes": len(parts),
            "movements": sum(part["movements"] for part in parts),
            "bytes": sum(part["bytes"] for part in parts),
            "wrong": [line for part in parts for line in part["wrong"]],
            "as_in_the_ledger": all(part["as_in_the_ledger"] for part in parts),
        },
        "same_service": same_service(),
        "refusals": refusals(),
        "forgeries": {str(launch): forgeries(launch) for launch in (0, 7)},
    }


def main() -> None:
    out, lane = Path(sys.argv[2]), sys.argv[3]
    if not Path(simllm.__file__).resolve().is_relative_to(PACKAGES):
        raise RuntimeError(f"simllm comes from {simllm.__file__}")
    out.mkdir(parents=True, exist_ok=True)
    answer, benches = common()
    if lane == "now":
        answer |= new_code(benches)
    for group, text in unchanged().items():
        (out / f"{group}.txt").write_text(text, encoding="utf-8", newline="\n")
    (out / "answer.json").write_text(
        json.dumps(answer, indent=1, sort_keys=True), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
