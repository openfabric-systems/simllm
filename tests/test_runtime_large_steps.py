"""A step with thousands of operations costs what it holds, and gives the same result.

The runtime once worked out the readiness of every waiting operation before every grant,
and the reducer once searched all events for every operation. Both are kept here as the
reference that the present ones must reproduce, in every order that a policy can see.
"""

from __future__ import annotations

import random
from collections import Counter

import pytest

from simllm.compute import (
    CopyDirection,
    CopyDirectionProfile,
    CopyEngineProfile,
    CopyEngineServiceModel,
)
from simllm.core import (
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CollectiveWork,
    CompletionReducer,
    ComputeWork,
    ControlMode,
    ControlWork,
    DmaWork,
    EventPhase,
    ExecutionGraph,
    ExecutionOperation,
    KvCacheAction,
    KvCacheWork,
    KvPoolSpec,
    OperationCorrelation,
    RequestPhase,
    ResourceKind,
    ScheduledRequest,
    StepRecord,
    StrictPriorityArbitrationPolicy,
    VirtualClock,
    WeightedRoundRobinArbitrationPolicy,
)
from tests.test_device_runtime import _architecture, _launch, _RecordingScheduler


class _ReadinessOfAllBeforeEveryGrant(CoarseDeviceRuntime):
    """The loop that the runtime had before it kept a frontier."""

    def _schedule_ready_graph(
        self,
        *,
        graph,
        state,
        wqe_authority,
        staged_policy,
        tags,
        control_bases,
        collective_plans,
        operation_by_id,
        operation_index,
        incoming_edges,
        launch_visits,
        resolved_entry_by_op,
        scheduled,
        all_wqes,
        batch_results,
        pending_kv,
    ):
        unscheduled = {operation.operation_id for operation in graph.operations}
        while unscheduled:
            ready_data = {}
            for operation in graph.operations:
                operation_id = operation.operation_id
                if operation_id not in unscheduled:
                    continue
                edges = tuple(incoming_edges.get(operation_id, ()))
                if any(edge.predecessor_id not in scheduled for edge in edges):
                    continue
                ready_data[operation_id] = self._operation_readiness(
                    operation, launch_visits[operation_id], scheduled, edges
                )
            selected_id = self._select_ready_operation(
                ready_data, operation_by_id, operation_index, policy=staged_policy
            )
            selected = operation_by_id[selected_id]
            if isinstance(selected.work, ComputeWork):
                group_ids = self._compute_group(
                    selected,
                    ready_data,
                    operation_by_id,
                    operation_index,
                    state,
                    policy=staged_policy,
                )
                group = self._schedule_compute_group(
                    graph,
                    tuple(operation_by_id[operation_id] for operation_id in group_ids),
                    ready_data,
                    launch_visits,
                    state,
                    resolved_entry_by_op,
                    batch_results,
                )
                for operation_id, outcome in group.items():
                    scheduled[operation_id] = outcome
                    unscheduled.remove(operation_id)
                continue
            by_rank, causal_witnesses, eligible_at_ps = ready_data[selected_id]
            outcome = self._schedule_noncompute(
                graph,
                selected,
                by_rank,
                causal_witnesses,
                eligible_at_ps,
                launch_visits[selected_id],
                tags,
                collective_plans,
                state,
                wqe_authority,
                control_bases[operation_index[selected_id]],
                pending_kv=pending_kv,
            )
            scheduled[selected_id] = outcome
            unscheduled.remove(selected_id)
            all_wqes.extend(outcome.wqes)


class _PickByPosition:
    """A policy whose grants depend on the order in which the candidates are offered."""

    def __init__(self, seed: int) -> None:
        self.state = seed
        self.offered: list[tuple[str, ...]] = []

    def clone(self) -> _PickByPosition:
        copy = _PickByPosition(self.state)
        copy.offered = list(self.offered)
        return copy

    def select(self, candidates):
        self.offered.append(tuple(candidate.operation_id for candidate in candidates))
        self.state = (self.state * 1_103_515_245 + 12_345) % 2**31
        return candidates[self.state % len(candidates)]


_POLICIES = {
    "none": lambda seed: None,
    "priority": lambda seed: StrictPriorityArbitrationPolicy(),
    "round-robin": lambda seed: WeightedRoundRobinArbitrationPolicy({0: 1, 1: 2, 2: 1}),
    "by-position": _PickByPosition,
}

_REQUESTS = tuple(f"r{index}" for index in range(4))
_KERNELS = ("k0", "k1", "k2")


def _profile(launch_ps: int, delivery_ps: int) -> CoarseDeviceProfile:
    engine = CopyEngineProfile(
        engine_id="copy",
        clock_hz=1_000_000_000,
        direction_profiles=tuple(
            CopyDirectionProfile(
                direction=direction, setup_cycles=0, bandwidth_bytes_per_cycle=1.0
            )
            for direction in CopyDirection
        ),
    )
    return CoarseDeviceProfile(
        launch_service_ps=launch_ps,
        completion_delivery_ps=delivery_ps,
        hbm_rate_bps=8_000_000_000_000,
        copy_engines=(CopyEngineServiceModel(_architecture((engine,)), "copy"),),
    )


def _random_graph(rng: random.Random, size: int) -> ExecutionGraph:
    """Return a graph of every kind of work with random edges, times and labels."""

    crowded = rng.random() < 0.5
    kinds = ("compute", "compute", "dma", "kv", "kv", "control", "ring")
    edges, computes = (0, 0, 1, 2, 3), (0, 1, 8)
    if crowded:
        kinds, edges, computes = (*kinds, *("compute",) * 8), (0, 0, 0, 0, 1), (0,)
    operations: list[ExecutionOperation] = []
    participants: dict[str, tuple[int, ...]] = {}
    kv_tail: str | None = None
    tokens = 0
    kv_place = "device"
    for index in range(size):
        name = f"op-{index}"
        kind = rng.choice(kinds)
        earlier = [operation.operation_id for operation in operations]
        depends_on = set(rng.sample(earlier, min(len(earlier), rng.choice(edges))))
        rank = rng.choice(computes)
        local: tuple[str, ...] = ()
        if kind == "compute":
            work = ComputeWork(
                rng.choice(_KERNELS),
                nominal_duration_ps=rng.choice((100, 100, 250, 1_000)),
                hbm_bytes=rng.choice((0, 0, 64)),
            )
            queue, ranks = f"stream-{index % 3}", (rank,)
        elif kind == "dma":
            rank = 0
            work = DmaWork("load", "host", "gpu:0:hbm", rng.choice((1, 4)))
            queue, ranks = "copy", (rank,)
        elif kind == "control":
            work = ControlWork(
                "note",
                destination_ranks=(16,),
                payload_bytes=rng.choice((64, 4_096)),
                mode=rng.choice((ControlMode.SYNCHRONOUS, ControlMode.ASYNCHRONOUS)),
            )
            queue, ranks = "control", (rank, 16)
        elif kind == "ring":
            rank, ranks = 0, (0, 8)
            work = CollectiveWork("all-reduce", ranks, 100, "ring")
            queue = "nccl"
            local = tuple(
                rng.choice(names)
                for names in (
                    [name for name, held in participants.items() if member in held]
                    for member in ranks
                )
                if names
            )
            local = tuple(name for name in dict.fromkeys(local) if name not in depends_on)
        else:
            rank, ranks, queue = 0, (0,), "kv"
            if kv_tail is None:
                work = KvCacheWork(
                    KvCacheAction.ALLOCATE, "p", request_id="r0", block_ids=("0", "1", "2")
                )
            elif tokens and rng.random() < (0.4 if kv_place == "device" else 0.8):
                depends_on.add(kv_tail)
                # from host memory the blocks can only come back or go to another node
                targets = ("host", "device", "gpu:1", "gpu:8")
                if kv_place == "host":
                    targets = ("gpu:8",)
                action, target = rng.choice(
                    [
                        *((KvCacheAction.TRANSFER, name) for name in targets),
                        (KvCacheAction.SWAP, "host" if kv_place == "device" else "device"),
                    ]
                )
                work = KvCacheWork(
                    action,
                    "p",
                    request_id="r0",
                    block_ids=("0", "1", "2"),
                    byte_count=rng.choice((0, 3 * 8 * 16, 3 * 8 * 16)),
                    cause=target,
                )
                if action is KvCacheAction.SWAP:
                    kv_place = target
                elif work.byte_count and target.startswith("gpu:"):
                    ranks = (0, int(target.removeprefix("gpu:")))
            else:
                depends_on.add(kv_tail)
                write = not tokens or (tokens < 40 and rng.random() < 0.4)
                count = rng.randint(1, 8) if write else rng.randint(1, tokens)
                work = KvCacheWork(
                    KvCacheAction.WRITE if write else KvCacheAction.READ,
                    "p",
                    request_id="r0",
                    block_ids=("0", "1", "2"),
                    token_start=tokens if write else 0,
                    token_end=tokens + count if write else count,
                    # no kernel reaches blocks in host memory
                    byte_count=rng.choice((0, 8 * count)) if kv_place == "device" else 0,
                )
                tokens += count if write else 0
            kv_tail = name
        participants[name] = ranks
        operations.append(
            ExecutionOperation(
                name,
                rank,
                f"{queue}:{rank}",
                work,
                depends_on=tuple(sorted(depends_on)),
                not_before_ps=rng.choice((0, 0, 0, 700, 5_000)),
                priority=rng.randint(0, 2),
                correlation=OperationCorrelation(
                    request_ids=tuple(rng.sample(_REQUESTS, rng.randint(1, len(_REQUESTS))))
                ),
                participant_local_depends_on=local,
            )
        )
    operations.append(
        ExecutionOperation(
            "last",
            0,
            "stream-last:0",
            ComputeWork("k0", nominal_duration_ps=10),
            depends_on=tuple(
                sorted(rng.sample([row.operation_id for row in operations], min(size, 3)))
            ),
            correlation=OperationCorrelation(request_ids=_REQUESTS),
        )
    )
    required: tuple[str, ...] = ()
    if rng.random() < 0.7:
        extra = [row.operation_id for row in operations[:-1]]
        required = (*rng.sample(extra, min(size, rng.randint(0, 5))), "last")
    return ExecutionGraph(
        "step-0", 0, 1_000, tuple(operations), completion_operation_ids=required
    )


def _runtime(cls, rng_seed: int, policy, *, mapped: bool, serial: bool):
    rng = random.Random(rng_seed)
    options = {}
    if mapped:
        options = {
            "kernel_services": {
                rank: _RecordingScheduler(_architecture()) for rank in (0, 1, 8)
            },
            "kernel_launches": {name: _launch(name) for name in _KERNELS},
        }
    return cls(
        _profile(rng.choice((0, 30)), rng.choice((0, 20))),
        kv_pools=[KvPoolSpec("p", 8 * 16, 16, 4)],
        arbitration_policy=policy,
        serial_compute=serial,
        **options,
    )


@pytest.mark.parametrize("policy", _POLICIES)
@pytest.mark.parametrize("compute", ["nominal", "mapped", "serial"])
def test_the_frontier_schedules_every_graph_as_the_full_search_did(policy, compute):
    groups = Counter()
    for seed in range(40):
        rng = random.Random(f"{policy}/{compute}/{seed}")
        graph = _random_graph(rng, rng.randint(1, 40))
        seen = []
        for cls in (CoarseDeviceRuntime, _ReadinessOfAllBeforeEveryGrant):
            runtime = _runtime(
                cls,
                seed,
                _POLICIES[policy](seed),
                mapped=compute == "mapped",
                serial=compute == "serial",
            )
            result = runtime.execute(graph)
            calls = [
                (rank, service.calls) for rank, service in runtime.kernel_services.items()
            ]
            for _, groups_of_rank in calls:
                groups.update(len(group) for group in groups_of_rank)
            seen.append(
                (
                    result,
                    runtime.last_report,
                    runtime.last_kv_report,
                    calls,
                    getattr(runtime.arbitration_policy, "offered", None),
                )
            )
        assert seen[0] == seen[1]
    if compute == "mapped":
        # kernels of one GPU did run together, so the order inside a group counted
        assert max(groups) > 2


def _chained_step(requests: int, layers: int) -> tuple[ExecutionGraph, StepRecord]:
    """Return a step of one KV operation per layer and request, all in one chain."""

    names = tuple(f"r{index}" for index in range(requests))
    operations: list[ExecutionOperation] = []

    def add(name, queue, work, request_ids):
        operations.append(
            ExecutionOperation(
                name,
                0,
                queue,
                work,
                depends_on=(operations[-1].operation_id,) if operations else (),
                correlation=OperationCorrelation(request_ids=request_ids),
            )
        )

    for index, name in enumerate(names):
        blocks = (str(index),)
        add(f"a-{name}", "kv", KvCacheWork(KvCacheAction.ALLOCATE, "p", name, blocks), (name,))
        add(
            f"w-{name}",
            "kv",
            KvCacheWork(KvCacheAction.WRITE, "p", name, blocks, 0, 16),
            (name,),
        )
    for layer in range(layers):
        for index, name in enumerate(names):
            work = KvCacheWork(
                KvCacheAction.READ, "p", name, (str(index),), 0, 16, layer, byte_count=128
            )
            add(f"r-{layer}-{name}", "kv", work, (name,))
        add(f"k-{layer}", "compute", ComputeWork("k0", nominal_duration_ps=50), names)
    graph = ExecutionGraph(
        "step-0",
        0,
        0,
        tuple(operations),
        completion_operation_ids=(operations[-1].operation_id,),
    )
    record = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[ScheduledRequest(name, RequestPhase.DECODE, 1, 16) for name in names],
    )
    return graph, record


def test_the_readiness_of_an_operation_is_worked_out_once():
    worked_out = Counter()

    class Counting(CoarseDeviceRuntime):
        def _operation_readiness(self, operation, *arguments):
            worked_out[operation.operation_id] += 1
            return super()._operation_readiness(operation, *arguments)

    graph, _ = _chained_step(requests=8, layers=6)
    Counting(
        CoarseDeviceProfile(hbm_rate_bps=8_000_000_000_000),
        kv_pools=[KvPoolSpec("p", 8 * 16, 16, 8)],
    ).execute(graph)
    assert worked_out == Counter(row.operation_id for row in graph.operations)


def _metrics_by_search(graph, report, record):
    """Return each request's boundary and visit work by a search of the whole report."""

    order = {row.operation_id: index for index, row in enumerate(graph.operations)}
    completed = {row.operation_id: row.completed_at_ps for row in report.operations}
    required = graph.completion_operation_ids or tuple(order)
    rows = {}
    for request in record.scheduled:
        names = {
            row.operation_id
            for row in graph.operations
            if request.request_id in row.correlation.request_ids
        }
        endpoint = max(
            (name for name in required if name in names),
            key=lambda name: (completed[name], order[name]),
        )
        visits = [visit for visit in report.visits if visit.operation_id in names]
        rows[request.request_id] = (
            completed[endpoint],
            sum(visit.queue_wait_ps for visit in visits),
            sum(visit.service_ps for visit in visits),
            sum(visit.visibility_ps for visit in visits),
            len(visits),
        )
    return rows


def test_the_reducer_gives_every_request_what_a_search_of_the_report_gives():
    boundaries = Counter()
    kv_paths = Counter()
    for seed in range(60):
        rng = random.Random(f"reducer/{seed}")
        graph = _random_graph(rng, rng.randint(1, 40))
        runtime = _runtime(CoarseDeviceRuntime, seed, None, mapped=False, serial=False)
        result = runtime.execute(graph)
        kv_paths.update(_kv_paths(graph, runtime.last_report))
        record = StepRecord(
            step_index=0,
            virtual_time_ps=1_000,
            scheduled=[
                ScheduledRequest(name, RequestPhase.DECODE, 1, 16) for name in _REQUESTS
            ],
        )
        clock = VirtualClock()
        clock.advance_to(1_000)
        step = CompletionReducer(clock).reduce(record, graph, result, runtime.last_report)
        got = {
            metric.request_id: (
                metric.completed_at_ps,
                metric.additive_visit_totals.queue_wait_ps,
                metric.additive_visit_totals.service_ps,
                metric.additive_visit_totals.visibility_ps,
                metric.additive_visit_totals.visit_count,
            )
            for metric in step.request_metrics
        }
        assert got == _metrics_by_search(graph, runtime.last_report, record)
        for metric in step.request_metrics:
            assert metric.attribution.total_ps == metric.completed_at_ps - 1_000
        boundaries[len({row[0] for row in got.values()})] += 1
    # requests of one step did end at different operations
    assert max(boundaries) > 1
    # and the graphs had every way in which a KV operation can take its time
    assert min(kv_paths[name] for name in ("wait", "memory", "copy", "nvlink", "nic")) > 3


def _kv_paths(graph, report):
    """Return which service each KV operation used, or that it only waited."""

    names = {
        ResourceKind.HBM_QUEUE: "memory",
        ResourceKind.COPY_ENGINE: "copy",
        ResourceKind.NVLINK: "nvlink",
        ResourceKind.NIC: "nic",
    }
    completed = {row.operation_id: row.completed_at_ps for row in report.operations}
    for operation in graph.operations:
        if isinstance(operation.work, KvCacheWork):
            visits = [
                visit for visit in report.visits if visit.operation_id == operation.operation_id
            ]
            if operation.work.byte_count:
                # a copy has its engine in front of the memory that it uses
                yield names[visits[1].resource.kind]
            elif completed[operation.operation_id] > visits[0].completed_at_ps:
                yield "wait"


@pytest.mark.parametrize("change", ["missing", "twice", "moved"])
def test_the_reducer_still_needs_one_completion_event_for_every_operation(change, monkeypatch):
    from simllm.core import completion

    graph, record = _chained_step(requests=2, layers=2)
    runtime = CoarseDeviceRuntime(
        CoarseDeviceProfile(hbm_rate_bps=8_000_000_000_000),
        kv_pools=[KvPoolSpec("p", 8 * 16, 16, 8)],
    )
    result = runtime.execute(graph)
    events = list(result.events)
    index = next(
        position
        for position, event in enumerate(events)
        if event.operation_id == "k-0"
        and event.subject_object_id is None
        and event.phase is EventPhase.COMPLETED
    )
    if change == "missing":
        del events[index]
    elif change == "twice":
        events.insert(index, events[index])
    else:
        object.__setattr__(events[index], "timestamp_ps", events[index].timestamp_ps - 1)
        events.sort(key=lambda event: event.timestamp_ps)
    object.__setattr__(result, "events", tuple(events))
    # the join of the whole stream sees it first, so it stands aside here
    monkeypatch.setattr(completion, "check_completion_event_projection", lambda *_: None)
    reducer = CompletionReducer(VirtualClock())
    with pytest.raises(ValueError, match="'k-0' has no unique matching completion event"):
        reducer.reduce(record, graph, result, runtime.last_report)
    assert reducer.clock.now_ps == 0
