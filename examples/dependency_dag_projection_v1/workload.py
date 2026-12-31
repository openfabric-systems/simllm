"""The steps and the graphs of this study."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from closed_forms import PACKETS, PROPAGATION_PS, WORKLOAD, rounds_of

from simllm.backends import (
    FlowSessionConfig,
    HtsimRequestMetricReducer,
    HtsimStepSink,
    HtsimStepSinkConfig,
)
from simllm.compute import ModelDims
from simllm.core import (
    CollectiveWork,
    ComputeWork,
    ExecutionGraph,
    ExecutionOperation,
    OperationCorrelation,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
)
from simllm.traffic import (
    MOE_LAYER_ORDERING_SHARED_OVERLAP,
    MOE_LAYER_ORDERING_SPLIT,
    MoeLayerComputeSplit,
)

DEPENDENCIES = {"artifact_order": "dependencies"}
#: the ranks of the graphs
RANKS = 6
#: seven programs of this study run side by side
WORKERS = max(2, (os.cpu_count() or 2) // 6)
#: the identity that the pinned simulator reports for its card at 400 Gbit/s
CARD_SHA256 = "252f6a502fe8f0ced3b8848a924a03f27a53acaa9123eea4b692ef7e71c668ae"

DIMS = ModelDims(
    num_layers=WORKLOAD["num_layers"],
    hidden_size=WORKLOAD["hidden_size"],
    intermediate_size=2_048,
    num_heads=16,
    num_kv_heads=8,
    head_size=64,
    vocab_size=4_096,
    dtype_bytes=WORKLOAD["dtype_bytes"],
    num_experts=WORKLOAD["num_experts"],
    top_k=WORKLOAD["top_k"],
    moe_intermediate_size=WORKLOAD["moe_intermediate_size"],
)


def session(ranks: int) -> dict[str, Any]:
    """The options that let all transfers of a step share one network at 400 Gbit/s."""

    return {
        "num_goal_ranks": ranks,
        "flow_session": FlowSessionConfig(
            profile=PACKETS,
            node_count=ranks,
            link_rate_bps=400 * 10**9,
            effective_hardware_sha256=CARD_SHA256,
            policy_context_token=9001,
        ),
    }


@dataclass(frozen=True)
class Split:
    """Cut every layer around the exchange, with one of the three frozen shared experts."""

    ordering: str
    place: int

    def __call__(self, record: StepRecord, timing: Any) -> MoeLayerComputeSplit:
        phase = "prefill" if record.total_new_tokens > 1 else "decode"
        return MoeLayerComputeSplit(
            ordering=self.ordering,
            pre_dispatch_ns=WORKLOAD["pre_dispatch_ns"][phase],
            routed_expert_ns=WORKLOAD["routed_expert_ns"][phase],
            shared_expert_ns=WORKLOAD["shared_expert_ns"][phase][self.place],
        )


def one_after_the_other(place: int) -> dict[str, Any]:
    return {"moe_layer_split": Split(MOE_LAYER_ORDERING_SPLIT, place)}


def overlapping(place: int) -> dict[str, Any]:
    return {"moe_layer_split": Split(MOE_LAYER_ORDERING_SHARED_OVERLAP, place), **DEPENDENCIES}


def step(
    phase: str, *, index: int = 0, released_at_ps: int = 0, tokens: int = 0
) -> StepRecord:
    """The prompt of the one request, or its next token."""

    tokens = tokens or WORKLOAD["tokens"][phase]
    kind, length = RequestPhase.PREFILL, tokens
    if phase == "decode":
        kind, length = RequestPhase.DECODE, WORKLOAD["tokens"]["prefill"] + tokens
    request = ScheduledRequest("r", kind, tokens, context_length=length)
    return StepRecord(index, released_at_ps, [request], num_sampled=1, sampled_request_ids=["r"])


def config(
    workdir: Path, network: str, gbps: int, *, width: int = 2, tp: int = 1, **options: Any
) -> HtsimStepSinkConfig:
    return HtsimStepSinkConfig(
        **{
            "dims": DIMS,
            "tp_ranks": range(tp),
            "ep_ranks": range(width),
            "profile": network,
            "linkspeed_bps": gbps * 10**9,
            "workdir": workdir,
            **options,
        }
    )


@dataclass(frozen=True)
class Graph:
    """One graph of the freeze. Its operations carry their index as their name."""

    rows: Sequence[Sequence[Any]]
    completion: Sequence[int] = ()
    #: the queue of every operation; each has its own when this is empty
    queues: Sequence[str] = ()
    #: the predecessors that bind only the ranks which both operations have
    local: Sequence[Iterable[int]] = ()
    #: another order in which the graph lists its operations
    listing: Sequence[int] = ()

    @property
    def queue_names(self) -> list[str]:
        return list(self.queues) or [f"queue-{index}" for index in range(len(self.rows))]

    def build(self) -> ExecutionGraph:
        operations = []
        for index, (kind, rank, size, after, *_) in enumerate(self.rows):
            local = set(self.local[index]) if self.local else set()
            if kind == "c":
                work: Any = ComputeWork("kernel", nominal_duration_ps=1_000 * size)
            else:
                collective = ("all-reduce", "ring") if kind == "r" else ("all-to-allv", "pairwise")
                work = CollectiveWork(
                    collective[0], (rank, rank + 1), size, collective[1], f"channel-{index}"
                )
            operations.append(
                ExecutionOperation(
                    str(index),
                    rank,
                    self.queue_names[index],
                    work,
                    depends_on=tuple(str(one) for one in after if one not in local),
                    correlation=OperationCorrelation(
                        request_ids=("r",), batch_id="graph", layer=0
                    ),
                    participant_local_depends_on=tuple(str(one) for one in after if one in local),
                )
            )
        listing = self.listing or range(len(operations))
        return ExecutionGraph(
            "graph",
            0,
            0,
            tuple(operations[index] for index in listing),
            completion_operation_ids=tuple(map(str, self.completion)),
        )


def with_bystander(graph: ExecutionGraph, rank: int) -> ExecutionGraph:
    """Add an independent computation of 1 ns on a rank that has nothing else to do."""

    work = ComputeWork("bystander", nominal_duration_ps=1_000)
    other = ExecutionOperation("bystander", rank, f"cuda:{rank}:compute", work)
    return replace(graph, operations=(*graph.operations, other))


@dataclass(frozen=True)
class Job:
    """A step, the two steps of a request, or a given graph."""

    network: str
    gbps: int
    phases: tuple[str, ...] = ("prefill",)
    graph: Graph | None = None
    bystander: bool = False
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Ran:
    """What a job reported, or the words of its refusal."""

    results: list[Any]
    localities: list[Any]
    #: empty for a run without the new selection
    schedules: list[Any]
    #: the times and the attribution of the request
    totals: Any
    refusal: str | None
    #: records that the sink published, also when it refused
    published: int
    #: simulator processes that ran
    network_runs: int
    #: whether every step with a schedule kept the sanity bounds
    within_bounds: bool

    @property
    def step_ps(self) -> int:
        return self.results[0].step_latency_ps

    @property
    def times(self) -> list[tuple[int, int]]:
        """The start and the end of every operation of a graph, by its index."""

        [schedule] = self.schedules
        times = {}
        for (name,), start, end in zip(
            schedule.artifact_operation_ids,
            schedule.started_at_ps,
            schedule.completed_at_ps,
            strict=True,
        ):
            times[int(name)] = start, end
        return [times[index] for index in range(len(times))]


def within_bounds(job: Job, result: Any, locality: Any, schedule: Any) -> bool:
    """The sanity bounds of the freeze.

    A step ends no earlier than its longest operation, no earlier than 2 us for each round
    on its longest chain, and no later than the sum of all its operations.
    """

    services = [
        end - start
        for start, end in zip(schedule.started_at_ps, schedule.completed_at_ps, strict=True)
    ]
    rounds = 0
    for index, network_ps in zip(
        schedule.longest_chain, locality.fabric_phase_service_ps, strict=True
    ):
        if network_ps:
            name = schedule.artifact_operation_ids[index][0]
            kind = job.graph.rows[int(name)][0] if job.graph else "x" if ":ep-" in name else "r"
            rounds += rounds_of((kind,))
    awaited = services[: schedule.completion_artifact_count]
    floor_ps = max(*awaited, rounds * PROPAGATION_PS)
    return floor_ps <= result.step_latency_ps <= sum(services)


def run(job: Job) -> Ran:
    """Run a job in a folder of its own."""

    reducer, results, refusal = HtsimRequestMetricReducer({"r": 0}), [], None
    given = job.graph is not None or job.bystander
    with tempfile.TemporaryDirectory() as folder:
        sink = HtsimStepSink(config(Path(folder), job.network, job.gbps, **job.options))
        for index, phase in enumerate(job.phases):
            released_at_ps = results[-1].completed_at_ps if results else 0
            record = step(
                phase,
                index=index,
                released_at_ps=released_at_ps,
                tokens=job.options.get("uniform_tokens_per_rank", 0),
            )
            try:
                if given:
                    graph = job.graph.build() if job.graph else sink._serial_lowerer().lower(record)
                    if job.bystander:
                        graph = with_bystander(graph, job.options["width"])
                    results.append(sink.consume_graph(record, graph))
                else:
                    results.append(sink(record))
                    reducer.consume(record, results[-1], sink.locality_outcomes[-1])
            except ValueError as error:
                refusal = str(error)
                break
        localities, schedules = list(sink.locality_outcomes), list(sink.graph_schedules)
        return Ran(
            results,
            localities,
            schedules,
            None if given or not results else reducer.totals()[0],
            refusal,
            len(sink.outcomes) + len(localities) + len(schedules),
            len(list(Path(folder).glob("*.bin"))),
            not schedules
            or all(
                within_bounds(job, *one)
                for one in zip(results, localities, schedules, strict=True)
            ),
        )


def run_all(jobs: Mapping[Any, Job]) -> dict[Any, Ran]:
    with ProcessPoolExecutor(WORKERS) as pool:
        return dict(zip(jobs, pool.map(run, jobs.values(), chunksize=4), strict=True))
