"""Runtime projection sink for simulated communicator CollectiveWork events.

Both simulated framework communicators (:mod:`simllm.adapters.vllm.communicator`
and :mod:`simllm.adapters.sglang.communicator`) stay strictly zero-time: each
call records an immutable coordinator event carrying semantic
:class:`~simllm.core.CollectiveWork` without mutating :class:`VirtualClock`.

When an adapter opts into metric-live communicator projection
(``observed_schedule="communicator"`` in vLLM or ``project_communicator=True``
in SGLang), :func:`observations_from_coordinator_events` lowers that step's
recorded coordinator events (plus any step-level compute duration) into
:class:`~simllm.core.ExecutionObservations`, and
:class:`CommunicatorRuntimeStepSink` executes the traffic-planned
:class:`~simllm.core.ExecutionGraph` on one
:class:`~simllm.core.CoarseDeviceRuntime` verified by
:func:`~simllm.core.check_completion_event_projection` and reduced to
:class:`~simllm.core.StepResult` and request ``TTFT`` / ``TPOT`` by
:class:`~simllm.core.CompletionReducer`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from simllm.compute import HostInitiationModel
from simllm.core import (
    CoarseDeviceRuntime,
    CollectiveWork,
    CompletionReducer,
    ComputeWork,
    ExecutionGraph,
    ExecutionObservations,
    ExecutionOperation,
    ExecutionResult,
    OperationCorrelation,
    RuntimeReport,
    StepRecord,
    StepResult,
    VirtualClock,
    check_completion_event_projection,
    execution_graph_from_observations,
)
from simllm.traffic import plan_execution_graph_collectives


@runtime_checkable
class CoordinatorWorkEvent(Protocol):
    """Structural contract satisfied by vLLM and SGLang GroupCoordinatorEvent."""

    @property
    def operation_id(self) -> str: ...

    @property
    def group(self) -> str: ...

    @property
    def work(self) -> CollectiveWork: ...


@dataclass(frozen=True)
class CommunicatorStepOutcome:
    """Read-only runtime evidence for one communicator-projected step."""

    record: StepRecord
    observations: ExecutionObservations | None
    graph: ExecutionGraph
    execution_result: ExecutionResult
    runtime_report: RuntimeReport
    step_result: StepResult


def _validate_participant_ranks(ranks: Sequence[int]) -> tuple[int, ...]:
    resolved = tuple(ranks)
    if any(type(rank) is not int or rank < 0 for rank in resolved):
        raise ValueError("participant_ranks must contain nonnegative integers")
    if len(set(resolved)) != len(resolved):
        raise ValueError("participant_ranks must be unique")
    return resolved


def observations_from_coordinator_events(
    record: StepRecord,
    events: Sequence[CoordinatorWorkEvent],
    *,
    step_compute_ps: int = 0,
    participant_ranks: Sequence[int] = (),
) -> ExecutionObservations:
    """Project one step's recorded coordinator events into ExecutionObservations."""

    if not isinstance(record, StepRecord):
        raise TypeError("record must be a StepRecord")
    if isinstance(events, (str, bytes)) or not isinstance(events, Sequence):
        raise TypeError("events must be a sequence of coordinator events")
    if type(step_compute_ps) is not int or step_compute_ps < 0:
        raise ValueError("step_compute_ps must be a nonnegative integer")
    explicit_ranks = _validate_participant_ranks(participant_ranks)

    request_ids = tuple(request.request_id for request in record.scheduled)
    if len(request_ids) != len(set(request_ids)):
        raise ValueError("record.scheduled contains duplicate request IDs")
    if not request_ids:
        return ExecutionObservations(operations=(), completion_operation_ids=())

    event_list = list(events)
    for event in event_list:
        if not isinstance(event, CoordinatorWorkEvent) or not isinstance(
            event.work, CollectiveWork
        ):
            raise TypeError(
                "events must contain GroupCoordinatorEvent-compatible records"
            )

    if explicit_ranks:
        compute_ranks = explicit_ranks
    elif event_list:
        seen_ranks: list[int] = []
        for event in event_list:
            for rank in event.work.ranks:
                if rank not in seen_ranks:
                    seen_ranks.append(rank)
        compute_ranks = tuple(seen_ranks)
    else:
        compute_ranks = (0,)

    batch_id = f"step-{record.step_index}"
    correlation = OperationCorrelation(
        request_ids=request_ids,
        batch_id=batch_id,
    )
    operations: list[ExecutionOperation] = []
    previous_ids: tuple[str, ...] = ()

    if step_compute_ps > 0:
        compute_ids: list[str] = []
        for rank in compute_ranks:
            op_id = f"step-{record.step_index}:rank-{rank}:step-compute"
            operations.append(
                ExecutionOperation(
                    operation_id=op_id,
                    rank=rank,
                    logical_queue=f"cuda:{rank}:compute",
                    work=ComputeWork(
                        kernel="adapter:step-compute",
                        nominal_duration_ps=step_compute_ps,
                    ),
                    correlation=correlation,
                )
            )
            compute_ids.append(op_id)
        previous_ids = tuple(compute_ids)

    for index, event in enumerate(event_list):
        work = event.work
        anchor_rank = work.ranks[0]
        op_id = f"step-{record.step_index}:comm-{index}:{event.operation_id}"
        operations.append(
            ExecutionOperation(
                operation_id=op_id,
                rank=anchor_rank,
                logical_queue=f"cuda:{anchor_rank}:comm:{event.group}",
                work=work,
                depends_on=previous_ids,
                correlation=correlation,
            )
        )
        previous_ids = (op_id,)

    if not operations:
        noop_rank = compute_ranks[0]
        noop_id = f"step-{record.step_index}:rank-{noop_rank}:noop"
        operations.append(
            ExecutionOperation(
                operation_id=noop_id,
                rank=noop_rank,
                logical_queue=f"cuda:{noop_rank}:visibility",
                work=ComputeWork(
                    kernel="adapter:noop",
                    nominal_duration_ps=0,
                ),
                correlation=correlation,
            )
        )
        previous_ids = (noop_id,)

    return ExecutionObservations(
        operations=tuple(operations),
        completion_operation_ids=previous_ids,
    )


class CommunicatorRuntimeStepSink:
    """Single-authority step sink executing planned communicator observations."""

    def __init__(
        self,
        *,
        runtime: CoarseDeviceRuntime | None = None,
        host_model: HostInitiationModel | None = None,
    ) -> None:
        if runtime is not None and not isinstance(runtime, CoarseDeviceRuntime):
            raise TypeError("runtime must be a CoarseDeviceRuntime")
        if host_model is not None and not isinstance(
            host_model, HostInitiationModel
        ):
            raise TypeError("host_model must be a HostInitiationModel")
        self.runtime = runtime or CoarseDeviceRuntime()
        self._host_model = host_model or HostInitiationModel.ideal()
        self._clock: VirtualClock | None = None
        self._reducer: CompletionReducer | None = None
        self._outcomes: list[CommunicatorStepOutcome] = []

    @property
    def clock(self) -> VirtualClock | None:
        return self._clock

    @property
    def host_model(self) -> HostInitiationModel:
        return self._host_model

    @property
    def reducer(self) -> CompletionReducer | None:
        return self._reducer

    @property
    def outcomes(self) -> tuple[CommunicatorStepOutcome, ...]:
        return tuple(self._outcomes)

    def bind_clock(self, clock: VirtualClock) -> None:
        if not isinstance(clock, VirtualClock):
            raise TypeError("clock must be a VirtualClock")
        if self._clock is clock:
            return
        if self._clock is not None:
            raise RuntimeError(
                "CommunicatorRuntimeStepSink is already bound to another clock"
            )
        if self._outcomes:
            raise RuntimeError("cannot bind a clock after step execution")
        self._clock = clock
        self._reducer = CompletionReducer(clock)

    def __call__(
        self,
        record: StepRecord,
        observations: ExecutionObservations | None,
    ) -> StepResult:
        if not isinstance(record, StepRecord):
            raise TypeError("record must be a StepRecord")
        if observations is not None and not isinstance(
            observations, ExecutionObservations
        ):
            raise TypeError("observations must be ExecutionObservations or None")
        if self._clock is None or self._reducer is None:
            raise RuntimeError("bind_clock() must be called before step execution")
        if self._clock.now_ps != record.virtual_time_ps:
            raise ValueError("bound clock does not equal StepRecord virtual time")
        if record.scheduled and observations is None:
            raise ValueError(
                "CommunicatorRuntimeStepSink requires ExecutionObservations "
                "for a scheduled step"
            )

        raw_graph = execution_graph_from_observations(record, observations)
        graph = plan_execution_graph_collectives(
            raw_graph,
            base_tag=self.runtime.profile.goal_base_tag,
        )
        execution_result = self.runtime.execute(graph)
        runtime_report = self.runtime.last_report
        if runtime_report is None:
            raise RuntimeError("device runtime returned no RuntimeReport")
        check_completion_event_projection(
            graph,
            execution_result,
            runtime_report,
        )
        step_result = self._reducer.reduce(
            record,
            graph,
            execution_result,
            runtime_report,
        )
        self._outcomes.append(
            CommunicatorStepOutcome(
                record=record,
                observations=observations,
                graph=graph,
                execution_result=execution_result,
                runtime_report=runtime_report,
                step_result=step_result,
            )
        )
        return step_result


__all__ = [
    "CommunicatorRuntimeStepSink",
    "CommunicatorStepOutcome",
    "CoordinatorWorkEvent",
    "observations_from_coordinator_events",
]
