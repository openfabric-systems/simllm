"""When the artifacts of a step ran, where some of them ran at the same time."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from simllm.backends.step_sink import _PlannedStep


@dataclass(frozen=True)
class StepGraphSchedule:
    """The artifacts of one step, what each waited for, and when it ran.

    Times count from the release of the step. An artifact starts when the last of its
    predecessors has ended, and the operations of one artifact start together. The step
    ends with the last of the first ``completion_artifact_count`` artifacts; later ones
    are background work. ``longest_chain`` holds the artifacts that decide the length of
    the step, each starting when the one before ends.
    """

    step_index: int
    artifact_ids: tuple[str, ...]
    artifact_operation_ids: tuple[tuple[str, ...], ...]
    artifact_predecessors: tuple[tuple[int, ...], ...]
    started_at_ps: tuple[int, ...]
    completed_at_ps: tuple[int, ...]
    completion_artifact_count: int
    longest_chain: tuple[int, ...]
    #: time with two or more transfers on the network
    network_overlap_ps: int = 0
    #: time with two or more computations on one rank, each at its full speed; ranks
    #: without any are left out
    compute_overlap_ps: tuple[tuple[int, int], ...] = ()

    @property
    def step_latency_ps(self) -> int:
        return max(self.completed_at_ps[: self.completion_artifact_count])


def planned_predecessors(
    predecessors: Sequence[Sequence[int]], first_planned: Sequence[int]
) -> tuple[tuple[int, ...], ...]:
    """What each planned artifact waits for, where an operation runs in several rounds.

    ``first_planned[i]`` is the first planned artifact of graph artifact ``i``, and one
    more entry counts them all. The first round waits for the last round of every
    predecessor, and each other round for the one before.
    """

    planned: list[tuple[int, ...]] = []
    for index, earlier in enumerate(predecessors):
        planned.append(tuple(first_planned[before + 1] - 1 for before in earlier))
        rounds = range(first_planned[index] + 1, first_planned[index + 1])
        planned.extend((round_ - 1,) for round_ in rounds)
    return tuple(planned)


def schedule_artifacts(
    durations_ps: Sequence[int],
    predecessors: Sequence[Sequence[int]],
    completion_artifact_count: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return the start and the end of every artifact, and the longest chain."""

    starts: list[int] = []
    ends: list[int] = []
    for duration_ps, earlier in zip(durations_ps, predecessors, strict=True):
        starts.append(max((ends[before] for before in earlier), default=0))
        ends.append(starts[-1] + duration_ps)
    chain = [ends.index(max(ends[:completion_artifact_count]))]
    while predecessors[chain[-1]]:
        start_ps = starts[chain[-1]]
        chain.append(next(one for one in predecessors[chain[-1]] if ends[one] == start_ps))
    return tuple(starts), tuple(ends), tuple(reversed(chain))


def shared_time_ps(intervals: Iterable[tuple[int, int]]) -> int:
    """How long two or more of these intervals hold at the same time."""

    changes = sorted(
        change for start, end in intervals if start < end for change in ((start, 1), (end, -1))
    )
    shared = active = previous = 0
    for at_ps, change in changes:
        if active > 1:
            shared += at_ps - previous
        active += change
        previous = at_ps
    return shared


def first_conflict(
    uses: Iterable[tuple[int, int, int, Collection[int]]],
) -> tuple[int, int, tuple[int, ...]] | None:
    """Find two uses that overlap in time and need the same member.

    A use is an artifact index, a start, an end and the members it needs. Uses that
    only touch do not overlap. The answer is the pair of artifacts and their common
    members.
    """

    active: list[tuple[int, int, frozenset[int]]] = []
    for start_ps, index, end_ps, members in sorted(
        (start_ps, index, end_ps, tuple(members))
        for index, start_ps, end_ps, members in uses
        if start_ps < end_ps
    ):
        needed = frozenset(members)
        active = [use for use in active if use[1] > start_ps]
        for other, _, held in active:
            if held & needed:
                return other, index, tuple(sorted(held & needed))
        active.append((index, end_ps, needed))
    return None


def build_graph_schedule(
    plan: _PlannedStep,
    local_services: Sequence[int],
    fabric_services: Sequence[int],
    composed_services: Sequence[int],
) -> StepGraphSchedule:
    """Lay the executed artifacts of a step out in time.

    Without a flow session every transfer has run on a network of its own. Two of them
    that overlap on a port would each have had it alone, so that step is refused, and
    so are two overlapping rounds inside a node that share a GPU.
    """

    artifacts = plan.artifacts
    predecessors = plan.artifact_predecessors
    if predecessors is None:
        predecessors = tuple((index - 1,) if index else () for index in range(len(artifacts)))
    completion_count = plan.completion_artifact_count or len(artifacts)
    starts, ends, chain = schedule_artifacts(composed_services, predecessors, completion_count)

    assert plan.source_graph is not None and plan.fabric_projection is not None
    rank_of = {operation.operation_id: operation.rank for operation in plan.source_graph.operations}
    phase_of = {phase.phase.phase_id: phase for phase in plan.locality.phases}
    transfers, rounds = [], []
    computations: dict[int, list[tuple[int, int]]] = {}
    for index, artifact in enumerate(artifacts):
        if artifact.collective_operation_id is None:
            for name in artifact.operation_ids:
                computations.setdefault(rank_of[name], []).append((starts[index], ends[index]))
            continue
        begins = starts[index] + (
            artifact.registration_cost_ps
            + artifact.collective_base_latency_ps
            + artifact.aggregate_collective_floor_ps
        )
        rows = [plan.fabric_projection.rows[row] for row in artifact.fabric_projection_rows]
        ports = {rank for row in rows for rank in (row.goal_source_rank, row.goal_destination_rank)}
        transfers.append((index, begins, begins + fabric_services[index], ports))
        phase = phase_of.get(artifact.artifact_id)
        gpus = () if phase is None else [rank for rank, _, _ in phase.nvlink_endpoint_bytes]
        rounds.append((index, begins, begins + local_services[index], gpus))

    def names(first: int, second: int) -> str:
        return (
            f"operations {artifacts[first].collective_operation_id!r} and "
            f"{artifacts[second].collective_operation_id!r}"
        )

    if plan.flow_session is None and (conflict := first_conflict(transfers)) is not None:
        first, second, ranks = conflict
        raise ValueError(
            f"{names(first, second)} transfer at the same time through the ports of ranks "
            f"{list(ranks)}, but each ran on a network of its own; select flow_session to "
            "let them share one"
        )
    if (conflict := first_conflict(rounds)) is not None:
        first, second, ranks = conflict
        raise ValueError(
            f"{names(first, second)} move bytes inside a node at the same time through "
            f"GPUs {list(ranks)}, and no model shares that bandwidth between them"
        )
    return StepGraphSchedule(
        step_index=plan.step_index,
        artifact_ids=tuple(artifact.artifact_id for artifact in artifacts),
        artifact_operation_ids=tuple(artifact.operation_ids for artifact in artifacts),
        artifact_predecessors=predecessors,
        started_at_ps=starts,
        completed_at_ps=ends,
        completion_artifact_count=completion_count,
        longest_chain=chain,
        network_overlap_ps=shared_time_ps((begins, end) for _, begins, end, _ in transfers),
        compute_overlap_ps=tuple(
            (rank, shared)
            for rank, intervals in sorted(computations.items())
            if (shared := shared_time_ps(intervals))
        ),
    )
