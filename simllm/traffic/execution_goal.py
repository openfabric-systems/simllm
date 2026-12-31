"""Render the serial execution-graph subset as a GOAL program."""

from __future__ import annotations

import heapq
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import pairwise

from simllm.core.execution import (
    CollectiveWork,
    ComputeWork,
    DependencyScope,
    EffectiveDependencyEdge,
    ExecutionGraph,
    ExecutionOperation,
)
from simllm.core.execution_io import (
    effective_dependency_edges,
    operation_participant_ranks,
    validate_execution_graph,
)
from simllm.core.runtime import collective_goal_tags
from simllm.goal import (
    GoalDependencyKind,
    GoalDependencyProvenance,
    GoalGraphEdge,
    GoalTrace,
)
from simllm.traffic.collective_plan import (
    collective_plan_by_operation,
    render_collective_plan,
)
from simllm.traffic.patterns import pairwise_all_to_allv, ring_allreduce
from simllm.traffic.request_fidelity import compare_goal_request_attribution

#: How the artifacts of a graph wait for each other. ``causal-levels`` runs the levels
#: of the graph one after the other and refuses a graph that has another order.
#: ``dependencies`` gives every operation of such a graph an artifact of its own.
ARTIFACT_ORDERS = ("causal-levels", "dependencies")

_FORWARD_DEPENDENCY = (
    "graph cannot be represented by ordered GOAL artifacts: "
    "forward or non-monotone dependencies are unsupported"
)


class ArtifactOrderError(ValueError):
    """The causal levels of a graph would order operations that it leaves independent."""


def _is_ring(work: CollectiveWork) -> bool:
    return work.collective == "all-reduce" and work.algorithm_hint == "ring"


def _needs_plan(work: CollectiveWork) -> bool:
    """Whether only the collective plan says how to render the work."""

    return work.algorithm_hint == "ring" and (
        work.collective in ("all-gather", "reduce-scatter") or bool(work.rank_groups)
    )


def _is_pairwise(work: CollectiveWork) -> bool:
    return work.collective == "all-to-allv" and work.algorithm_hint == "pairwise"


def _request_partitions(
    work: CollectiveWork,
) -> dict[tuple[int, int], tuple[tuple[str, int], ...]]:
    by_pair: dict[tuple[int, int], list[tuple[str, int]]] = {}
    for request_id, source, destination, size in work.request_pair_payload_bytes:
        by_pair.setdefault((source, destination), []).append((request_id, size))
    return {pair: tuple(sorted(entries)) for pair, entries in by_pair.items()}


def _operation_ranks(operation: ExecutionOperation) -> set[int]:
    return set(operation_participant_ranks(operation))


def _goal_edge(edge: EffectiveDependencyEdge) -> GoalGraphEdge:
    return GoalGraphEdge(
        predecessor_id=edge.predecessor_id,
        operation_id=edge.operation_id,
        scope=edge.scope.value,
        origin=edge.origin.value,
        participant_rank=edge.participant_rank,
    )


def _requires_artifact_boundary(
    edge: EffectiveDependencyEdge,
    operation_by_id: Mapping[str, ExecutionOperation],
) -> bool:
    predecessor = operation_by_id[edge.predecessor_id]
    operation = operation_by_id[edge.operation_id]
    predecessor_ranks = _operation_ranks(predecessor)
    operation_ranks = _operation_ranks(operation)
    return edge.scope is DependencyScope.WHOLE_OPERATION and (
        len(operation_ranks) != 1 or predecessor_ranks != operation_ranks
    )


def _entry_dependencies_by_rank(
    operation: ExecutionOperation,
    frontiers: dict[str, dict[int, str]],
    edges: tuple[EffectiveDependencyEdge, ...],
) -> dict[int, tuple[tuple[str, GoalDependencyProvenance], ...]]:
    """Return each exact graph edge at its target-rank entry point."""

    target_ranks = _operation_ranks(operation)
    result: dict[int, list[tuple[str, GoalDependencyProvenance]]] = {}
    for edge in edges:
        if edge.operation_id != operation.operation_id:
            continue
        if edge.scope is DependencyScope.WHOLE_OPERATION:
            if len(target_ranks) != 1:
                raise ValueError(
                    f"operation {operation.operation_id!r} has a distributed "
                    "whole-operation edge inside one GOAL artifact"
                )
            rank = next(iter(target_ranks))
        else:
            rank = edge.participant_rank
            if rank is None:
                raise AssertionError("participant-local edge has no participant rank")
        try:
            predecessor_label = frontiers[edge.predecessor_id][rank]
        except KeyError as exc:
            raise ValueError(
                f"operation {operation.operation_id!r} has no rendered rank-{rank} "
                f"frontier for edge from {edge.predecessor_id!r}"
            ) from exc
        result.setdefault(rank, []).append(
            (
                predecessor_label,
                GoalDependencyProvenance(
                    GoalDependencyKind.EXECUTION_GRAPH,
                    operation.operation_id,
                    (_goal_edge(edge),),
                ),
            )
        )
    return {rank: tuple(entries) for rank, entries in result.items()}


def _collective_entry_gates(
    trace: GoalTrace,
    operation: ExecutionOperation,
    dependencies_by_rank: dict[
        int,
        tuple[tuple[str, GoalDependencyProvenance], ...],
    ],
) -> tuple[
    dict[int, str],
    dict[int, GoalDependencyProvenance],
]:
    """Render one rank-local gate before a collective's physical fanout."""

    after: dict[int, str] = {}
    internal_by_rank: dict[int, GoalDependencyProvenance] = {}
    for rank, dependencies in dependencies_by_rank.items():
        gate = trace.rank(rank).calc(0, operation_id=operation.operation_id)
        for predecessor_label, provenance in dependencies:
            trace.rank(rank).requires(
                gate,
                predecessor_label,
                provenance=provenance,
            )
        after[rank] = gate
        internal_by_rank[rank] = GoalDependencyProvenance(
            GoalDependencyKind.COLLECTIVE_INTERNAL,
            operation.operation_id,
        )
    return after, internal_by_rank


def render_serial_execution_graph_goal(
    graph: ExecutionGraph,
    num_goal_ranks: int | None = None,
    base_tag: int = 1000,
    *,
    collective_tags: Mapping[str, tuple[int, ...]] | None = None,
    allow_ring_remainder_chunking: bool = False,
    allow_wide_goal_tags: bool = False,
) -> GoalTrace:
    """Render the validated serial compatibility subset of an execution graph.

    Supported work is per-rank ``ComputeWork``, ring all-reduce and pairwise
    all-to-allv. Participant-local edges preserve independently arriving
    collective ranks. Operation-scoped edges are accepted only when both
    operations have one identical rank; cross-rank completion barriers require
    the stateful resource runtime. Logical KV work, DMA, control work, timing
    gates and other collective algorithms are rejected instead of being
    silently dropped. Sparse pair tables, including an empty semantic
    all-to-allv, retain exact zero-work rank frontiers when a later dependency
    needs them.

    Ring tag blocks are reserved for every layer before pairwise tags are
    assigned.  This matches ``render_step_goal`` even though graph submission
    order interleaves TP and EP operations layer by layer.
    """

    validate_execution_graph(graph)
    if base_tag < 0:
        raise ValueError("base_tag must be non-negative")
    graph_edges = effective_dependency_edges(graph)
    operation_by_id = {
        operation.operation_id: operation for operation in graph.operations
    }
    unsupported_edges = tuple(
        edge
        for edge in graph_edges
        if _requires_artifact_boundary(edge, operation_by_id)
    )
    if unsupported_edges:
        first = unsupported_edges[0]
        raise ValueError(
            "the serial GOAL renderer cannot encode distributed whole-operation "
            f"edge {first.predecessor_id!r} to {first.operation_id!r}; use the "
            "ordered execution-graph projection"
        )
    needed_frontiers = {edge.predecessor_id for edge in graph_edges}
    plan_by_operation = collective_plan_by_operation(graph)

    if type(allow_ring_remainder_chunking) is not bool:
        raise TypeError("allow_ring_remainder_chunking must be a bool")
    if type(allow_wide_goal_tags) is not bool:
        raise TypeError("allow_wide_goal_tags must be a bool")
    used_ranks: set[int] = set()
    expected_tags = collective_goal_tags(
        graph,
        base_tag=base_tag,
        allow_wide_goal_tags=allow_wide_goal_tags,
    )
    if collective_tags is None:
        selected_tags = expected_tags
    else:
        selected_tags = dict(collective_tags)
        if set(selected_tags) != set(expected_tags):
            raise ValueError("collective tag map does not cover the graph exactly")
        for operation_id, tags in selected_tags.items():
            expected_count = len(expected_tags[operation_id])
            if not isinstance(tags, tuple) or len(tags) != expected_count:
                raise ValueError(
                    f"collective tag map for {operation_id!r} has the wrong shape"
                )
            if any(type(tag) is not int or tag < 0 for tag in tags):
                raise ValueError("collective tags must be nonnegative integers")
        flattened = tuple(tag for tags in selected_tags.values() for tag in tags)
        if len(flattened) != len(set(flattened)):
            raise ValueError("collective tag map contains duplicate tags")

    for operation in graph.operations:
        if operation.not_before_ps != 0:
            raise ValueError(f"operation {operation.operation_id!r} has a nonzero timing gate")
        if operation.priority != 0:
            raise ValueError(f"operation {operation.operation_id!r} has a nonzero priority")
        work = operation.work
        if isinstance(work, ComputeWork):
            used_ranks.add(operation.rank)
            continue
        if not isinstance(work, CollectiveWork):
            raise TypeError(
                f"operation {operation.operation_id!r} carries unsupported "
                f"{type(work).__name__} in the serial GOAL renderer"
            )
        used_ranks.update(work.ranks)
        if _needs_plan(work):
            if not plan_by_operation:
                raise ValueError(
                    f"operation {operation.operation_id!r} needs its collective plan"
                )
        elif _is_ring(work):
            pass
        elif _is_pairwise(work):
            if len(work.ranks) < 2:
                raise ValueError(
                    f"operation {operation.operation_id!r} is a single-rank "
                    "pairwise all-to-allv; the serial GOAL renderer rejects it "
                    "instead of silently dropping the collective"
                )
        else:
            raise ValueError(
                f"operation {operation.operation_id!r} uses unsupported collective "
                f"{work.collective!r} with algorithm {work.algorithm_hint!r}"
            )

    minimum_ranks = max(used_ranks, default=0) + 1
    if num_goal_ranks is None:
        num_goal_ranks = minimum_ranks
    if num_goal_ranks < minimum_ranks:
        raise ValueError(f"num_goal_ranks={num_goal_ranks} cannot contain rank {minimum_ranks - 1}")
    trace = GoalTrace(num_goal_ranks)

    frontiers: dict[str, dict[int, str]] = {}
    for operation in graph.operations:
        work = operation.work
        entry_dependencies = _entry_dependencies_by_rank(
            operation,
            frontiers,
            graph_edges,
        )
        if isinstance(work, ComputeWork):
            work.require_executable()
            if work.nominal_duration_ps is None:
                raise ValueError(
                    f"compute operation {operation.operation_id!r} has no nominal duration"
                )
            if work.nominal_duration_ps % 1000:
                raise ValueError(
                    f"compute operation {operation.operation_id!r} duration is not "
                    "representable in whole GOAL nanoseconds"
                )
            calc = trace.rank(operation.rank).calc(
                work.nominal_duration_ps // 1000,
                operation_id=operation.operation_id,
            )
            for predecessor_label, provenance in entry_dependencies.get(
                operation.rank,
                (),
            ):
                trace.rank(operation.rank).requires(
                    calc,
                    predecessor_label,
                    provenance=provenance,
                )
            frontier = {operation.rank: calc}
        elif isinstance(work, CollectiveWork) and plan_by_operation:
            after, after_provenance = _collective_entry_gates(
                trace,
                operation,
                entry_dependencies,
            )
            plan = plan_by_operation[operation.operation_id]
            plan_tags = tuple(round_.tag for round_ in plan.rounds)
            if selected_tags[operation.operation_id] != plan_tags:
                raise ValueError(
                    f"collective tags for {operation.operation_id!r} disagree "
                    "with its immutable plan"
                )
            frontier = render_collective_plan(
                trace,
                after=after,
                plan=plan,
                after_provenance=after_provenance,
                exact_frontier=operation.operation_id in needed_frontiers,
            )
        elif isinstance(work, CollectiveWork) and _is_ring(work):
            after, after_provenance = _collective_entry_gates(
                trace,
                operation,
                entry_dependencies,
            )
            frontier = ring_allreduce(
                trace,
                ranks=list(work.ranks),
                size_bytes=work.payload_bytes,
                base_tag=selected_tags[operation.operation_id][0],
                after=after,
                operation_id=operation.operation_id,
                after_provenance=after_provenance,
                exact_frontier=operation.operation_id in needed_frontiers,
                exact_remainder=allow_ring_remainder_chunking,
            )
        elif isinstance(work, CollectiveWork) and _is_pairwise(work):
            after, after_provenance = _collective_entry_gates(
                trace,
                operation,
                entry_dependencies,
            )
            if work.pair_payload_bytes:
                send_bytes = {
                    (source, destination): payload_bytes
                    for source, destination, payload_bytes in work.pair_payload_bytes
                }
            else:
                send_bytes = {
                    (source, destination): work.payload_bytes
                    for source in work.ranks
                    for destination in work.ranks
                    if source != destination
                }
            frontier = pairwise_all_to_allv(
                trace,
                ranks=list(work.ranks),
                send_bytes=send_bytes,
                tag=selected_tags[operation.operation_id][0],
                after=after,
                operation_id=operation.operation_id,
                after_provenance=after_provenance,
                exact_frontier=operation.operation_id in needed_frontiers,
                request_send_bytes=(
                    _request_partitions(work) if work.request_pair_payload_bytes else None
                ),
            )
        else:
            raise AssertionError("unsupported work passed the renderer preflight")

        frontiers[operation.operation_id] = frontier

    for rank in range(num_goal_ranks):
        if rank not in used_ranks:
            trace.rank(rank).calc(0)
    attributed_operations = [
        operation
        for operation in graph.operations
        if isinstance(operation.work, CollectiveWork) and operation.work.request_pair_payload_bytes
    ]
    if attributed_operations:
        expected_request_rows = tuple(
            (
                operation.operation_id,
                request_id,
                source,
                destination,
                size,
            )
            for operation in attributed_operations
            for request_id, source, destination, size in (operation.work.request_pair_payload_bytes)
        )
        expected_aggregate_rows = tuple(
            (operation.operation_id, source, destination, size)
            for operation in attributed_operations
            for source, destination, size in operation.work.pair_payload_bytes
        )
        compare_goal_request_attribution(
            expected_request_rows,
            expected_aggregate_rows,
            trace.messages,
        ).require_match()
    return trace


@dataclass(frozen=True)
class ExecutionGoalArtifact:
    """One GOAL artifact covering a contiguous graph-operation interval."""

    operation_ids: tuple[str, ...]
    trace: GoalTrace


@dataclass(frozen=True)
class ExecutionGoalArtifactBoundary:
    """One graph edge enforced by ordered execution of two GOAL artifacts."""

    predecessor_artifact_index: int
    operation_artifact_index: int
    edge: GoalGraphEdge


@dataclass(frozen=True)
class ExecutionGoalProjection:
    """A loss-checked ordered-artifact projection of one execution graph.

    ``serialized_edges`` inventories graph edges whose endpoints land in
    different causal-level artifacts. Their original scope remains explicit,
    but the process boundary can strengthen participant-local timing;
    TRAF-16 owns that precision gap. When ``completion_artifact_count`` is set,
    ``artifacts[:completion_artifact_count]`` realize logical framework
    completion while ``artifacts[completion_artifact_count:]`` drain trailing
    background physical work.

    ``artifact_predecessors`` is set where operations overlap. It names, for every
    artifact, the earlier ones it waits for. Without it, each artifact waits for the
    one before.
    """

    execution_id: str
    num_goal_ranks: int
    base_tag: int
    artifacts: tuple[ExecutionGoalArtifact, ...]
    boundaries: tuple[ExecutionGoalArtifactBoundary, ...]
    serialized_edges: tuple[GoalGraphEdge, ...] = ()
    completion_artifact_count: int | None = None
    artifact_predecessors: tuple[tuple[int, ...], ...] | None = None

    @property
    def resolved_completion_artifact_count(self) -> int:
        return (
            len(self.artifacts)
            if self.completion_artifact_count is None
            else self.completion_artifact_count
        )

    @property
    def has_early_completion(self) -> bool:
        return self.resolved_completion_artifact_count < len(self.artifacts)

    @property
    def foreground_artifacts(self) -> tuple[ExecutionGoalArtifact, ...]:
        return self.artifacts[: self.resolved_completion_artifact_count]

    @property
    def background_artifacts(self) -> tuple[ExecutionGoalArtifact, ...]:
        return self.artifacts[self.resolved_completion_artifact_count :]

    @property
    def foreground_operation_ids(self) -> tuple[str, ...]:
        return tuple(
            operation_id
            for artifact in self.foreground_artifacts
            for operation_id in artifact.operation_ids
        )

    @property
    def background_operation_ids(self) -> tuple[str, ...]:
        return tuple(
            operation_id
            for artifact in self.background_artifacts
            for operation_id in artifact.operation_ids
        )


def _artifact_subgraph(
    graph: ExecutionGraph,
    operations: tuple[ExecutionOperation, ...],
) -> ExecutionGraph:
    operation_ids = {operation.operation_id for operation in operations}
    return replace(
        graph,
        operations=tuple(
            replace(
                operation,
                depends_on=tuple(
                    dependency
                    for dependency in operation.depends_on
                    if dependency in operation_ids
                ),
                participant_local_depends_on=tuple(
                    dependency
                    for dependency in operation.participant_local_depends_on
                    if dependency in operation_ids
                ),
            )
            for operation in operations
        ),
        completion_operation_ids=tuple(
            operation_id
            for operation_id in graph.completion_operation_ids
            if operation_id in operation_ids
        ),
        collective_plans=tuple(
            plan
            for plan in graph.collective_plans
            if plan.operation_id in operation_ids
        ),
    )


def _resolve_completion_artifact_count(
    graph: ExecutionGraph,
    edges: tuple[EffectiveDependencyEdge, ...],
    operation_groups: tuple[tuple[ExecutionOperation, ...], ...],
) -> int | None:
    """Resolve an exact foreground artifact prefix or reject widening cuts."""

    if not graph.completion_operation_ids:
        return None
    operation_by_id = {
        operation.operation_id: operation for operation in graph.operations
    }
    incoming: dict[str, list[EffectiveDependencyEdge]] = {
        operation.operation_id: [] for operation in graph.operations
    }
    for edge in edges:
        incoming[edge.operation_id].append(edge)

    Fragment = tuple[str, int]
    ancestors: dict[Fragment, set[Fragment]] = {}
    for operation in graph.operations:
        operation_id = operation.operation_id
        target_ranks = operation_participant_ranks(operation)
        for rank in target_ranks:
            fragment = (operation_id, rank)
            fragment_ancestors: set[Fragment] = set()
            for edge in incoming[operation_id]:
                if (
                    edge.scope is DependencyScope.PARTICIPANT_LOCAL
                    and edge.participant_rank != rank
                ):
                    continue
                predecessor_ranks = operation_participant_ranks(
                    operation_by_id[edge.predecessor_id]
                )
                if edge.scope is DependencyScope.PARTICIPANT_LOCAL:
                    predecessor_ranks = (rank,)
                for predecessor_rank in predecessor_ranks:
                    predecessor = (edge.predecessor_id, predecessor_rank)
                    if predecessor not in ancestors:
                        raise ArtifactOrderError(_FORWARD_DEPENDENCY)
                    fragment_ancestors.add(predecessor)
                    fragment_ancestors.update(ancestors[predecessor])
            ancestors[fragment] = fragment_ancestors

    completed_fragments = {
        (operation_id, rank)
        for operation_id in graph.completion_operation_ids
        for rank in operation_participant_ranks(operation_by_id[operation_id])
    }
    covered = set(completed_fragments)
    for fragment in completed_fragments:
        covered.update(ancestors[fragment])
    if covered == set(ancestors):
        return None

    foreground_op_ids = {operation_id for operation_id, _ in covered}
    for operation_id in foreground_op_ids:
        for rank in operation_participant_ranks(operation_by_id[operation_id]):
            if (operation_id, rank) not in covered:
                raise ValueError(
                    "graph completion boundary is not full terminal quiescence; "
                    "the GOAL projection cannot represent an early completion subset "
                    "with partial participant completion"
                )

    group_by_operation = {
        operation.operation_id: group_index
        for group_index, group in enumerate(operation_groups)
        for operation in group
    }
    cut_count = max(group_by_operation[op_id] for op_id in foreground_op_ids) + 1
    prefix_op_ids = {
        operation.operation_id
        for group in operation_groups[:cut_count]
        for operation in group
    }
    if prefix_op_ids != foreground_op_ids:
        raise ArtifactOrderError(
            "graph completion boundary is not full terminal quiescence; "
            "the GOAL projection cannot represent an early completion subset "
            "that shares an artifact stage with background work"
        )
    return None if cut_count == len(operation_groups) else cut_count


def _logical_completion_ancestors(
    graph: ExecutionGraph,
    edges: tuple[EffectiveDependencyEdge, ...],
) -> dict[str, set[str]]:
    """Return predecessors whose whole logical completion is dominated."""

    operation_by_id = {
        operation.operation_id: operation for operation in graph.operations
    }
    direct_predecessors: dict[str, set[str]] = {
        operation.operation_id: set() for operation in graph.operations
    }
    local_ranks: dict[tuple[str, str], set[int]] = {}
    for edge in edges:
        if edge.scope is DependencyScope.WHOLE_OPERATION:
            direct_predecessors[edge.operation_id].add(edge.predecessor_id)
        elif edge.participant_rank is not None:
            local_ranks.setdefault(
                (edge.predecessor_id, edge.operation_id),
                set(),
            ).add(edge.participant_rank)
    for (predecessor_id, operation_id), ranks in local_ranks.items():
        predecessor_ranks = set(
            operation_participant_ranks(operation_by_id[predecessor_id])
        )
        if predecessor_ranks.issubset(ranks):
            direct_predecessors[operation_id].add(predecessor_id)

    ancestors: dict[str, set[str]] = {}
    for operation in graph.operations:
        operation_ancestors: set[str] = set()
        for predecessor_id in direct_predecessors[operation.operation_id]:
            if predecessor_id not in ancestors:
                raise ArtifactOrderError(_FORWARD_DEPENDENCY)
            operation_ancestors.add(predecessor_id)
            operation_ancestors.update(ancestors[predecessor_id])
        ancestors[operation.operation_id] = operation_ancestors
    return ancestors


def _is_dominated_idle_sibling_compute(
    *,
    group_index: int,
    predecessor: ExecutionOperation,
    operation: ExecutionOperation,
    operation_groups: tuple[tuple[ExecutionOperation, ...], ...],
    ancestors: Mapping[str, set[str]],
    ranks_by_id: Mapping[str, set[int]],
) -> bool:
    """Allow an idle-rank compute sibling dominated by ``operation``'s prerequisites."""

    predecessor_group = operation_groups[group_index]
    if any(
        not isinstance(item.work, ComputeWork) or item.work.nominal_duration_ps is None
        for item in predecessor_group
    ):
        return False
    op_ancestors = ancestors[operation.operation_id]
    required_in_stage = tuple(
        item for item in predecessor_group if item.operation_id in op_ancestors
    )
    if not required_in_stage:
        return False
    assert isinstance(predecessor.work, ComputeWork)
    assert predecessor.work.nominal_duration_ps is not None
    max_required_ps = max(
        int(item.work.nominal_duration_ps)  # type: ignore[union-attr]
        for item in required_in_stage
    )
    if int(predecessor.work.nominal_duration_ps) > max_required_ps:
        return False

    predecessor_ranks = ranks_by_id[predecessor.operation_id]
    join_index: int | None = None
    for candidate_index in range(group_index + 1, len(operation_groups)):
        candidate_group = operation_groups[candidate_index]
        if any(
            bool(predecessor_ranks & ranks_by_id[candidate.operation_id])
            or predecessor.operation_id in ancestors[candidate.operation_id]
            for candidate in candidate_group
        ):
            join_index = candidate_index
            break
    if join_index is None or join_index <= group_index + 1:
        return False

    join_group = operation_groups[join_index]
    prior_ids = {item.operation_id for item in operation_groups[join_index - 1]}
    return all(
        predecessor.operation_id in ancestors[join_op.operation_id]
        and prior_ids.issubset(ancestors[join_op.operation_id])
        for join_op in join_group
    )


def _validate_artifact_ordering(
    graph: ExecutionGraph,
    operation_groups: tuple[tuple[ExecutionOperation, ...], ...],
    edges: tuple[EffectiveDependencyEdge, ...],
) -> None:
    """Require every ordered stage transition to carry a graph barrier."""

    expected_ids = tuple(operation.operation_id for operation in graph.operations)
    grouped_ids = tuple(
        operation.operation_id
        for group in operation_groups
        for operation in group
    )
    if grouped_ids != expected_ids:
        raise ValueError("projection artifacts do not partition graph operations in order")
    if not operation_groups:
        return

    operation_index = {
        operation.operation_id: index for index, operation in enumerate(graph.operations)
    }
    for edge in edges:
        if operation_index[edge.predecessor_id] >= operation_index[edge.operation_id]:
            raise ArtifactOrderError(_FORWARD_DEPENDENCY)
    direct_predecessors: dict[str, set[str]] = {
        operation.operation_id: set() for operation in graph.operations
    }
    for edge in edges:
        direct_predecessors[edge.operation_id].add(edge.predecessor_id)
    ancestors: dict[str, set[str]] = {}
    for operation in graph.operations:
        operation_ancestors: set[str] = set()
        for predecessor_id in direct_predecessors[operation.operation_id]:
            operation_ancestors.add(predecessor_id)
            operation_ancestors.update(ancestors[predecessor_id])
        ancestors[operation.operation_id] = operation_ancestors
    ranks_by_id = {
        operation.operation_id: _operation_ranks(operation)
        for operation in graph.operations
    }

    for group_index, (predecessor_group, operation_group) in enumerate(
        pairwise(operation_groups)
    ):
        for predecessor in predecessor_group:
            for operation in operation_group:
                if (
                    predecessor.operation_id not in ancestors[operation.operation_id]
                    and not _is_dominated_idle_sibling_compute(
                        group_index=group_index,
                        predecessor=predecessor,
                        operation=operation,
                        operation_groups=operation_groups,
                        ancestors=ancestors,
                        ranks_by_id=ranks_by_id,
                    )
                ):
                    raise ArtifactOrderError(
                        "graph cannot be represented by ordered GOAL artifacts: "
                        f"{operation.operation_id!r} does not depend on "
                        f"{predecessor.operation_id!r}"
                    )


def _causal_level_operation_groups(
    graph: ExecutionGraph,
    edges: tuple[EffectiveDependencyEdge, ...],
) -> tuple[tuple[ExecutionOperation, ...], ...]:
    """Partition contiguous operations at every effective dependency level."""

    incoming_edges: dict[str, list[EffectiveDependencyEdge]] = {}
    for edge in edges:
        incoming_edges.setdefault(edge.operation_id, []).append(edge)

    stage_by_operation: dict[str, int] = {}
    previous_stage = 0
    for operation in graph.operations:
        incoming = incoming_edges.get(operation.operation_id, ())
        if any(edge.predecessor_id not in stage_by_operation for edge in incoming):
            raise ArtifactOrderError(_FORWARD_DEPENDENCY)
        stage = max(
            (stage_by_operation[edge.predecessor_id] + 1 for edge in incoming),
            default=previous_stage,
        )
        if stage < previous_stage:
            raise ArtifactOrderError(
                "graph dependencies do not form monotone causal-level artifacts"
            )
        stage_by_operation[operation.operation_id] = stage
        previous_stage = stage

    groups: list[list[ExecutionOperation]] = []
    group_stages: list[int] = []
    for operation in graph.operations:
        stage = stage_by_operation[operation.operation_id]
        if not group_stages or group_stages[-1] != stage:
            groups.append([])
            group_stages.append(stage)
        groups[-1].append(operation)

    operation_groups = tuple(tuple(group) for group in groups)
    _validate_artifact_ordering(graph, operation_groups, edges)
    return operation_groups


@dataclass(frozen=True)
class _ArtifactPlan:
    """Which operations share an artifact, and what every artifact waits for."""

    groups: tuple[tuple[ExecutionOperation, ...], ...]
    completion_artifact_count: int | None
    predecessors: tuple[tuple[int, ...], ...] | None = None


def _plan_causal_levels(
    graph: ExecutionGraph,
    edges: tuple[EffectiveDependencyEdge, ...],
) -> _ArtifactPlan:
    groups = _causal_level_operation_groups(graph, edges)
    return _ArtifactPlan(groups, _resolve_completion_artifact_count(graph, edges, groups))


def _plan_dependencies(
    graph: ExecutionGraph,
    edges: tuple[EffectiveDependencyEdge, ...],
) -> _ArtifactPlan:
    """Give each operation an artifact that waits for its own predecessors only.

    Predecessors come first, and what the step waits for comes before background work.
    Otherwise the artifacts keep the order in which the graph lists its operations.
    """

    index_of = {
        operation.operation_id: index for index, operation in enumerate(graph.operations)
    }
    predecessors: dict[str, set[str]] = {name: set() for name in index_of}
    successors: dict[str, set[str]] = {name: set() for name in index_of}
    for edge in edges:
        predecessors[edge.operation_id].add(edge.predecessor_id)
        successors[edge.predecessor_id].add(edge.operation_id)
    awaited = set(graph.completion_operation_ids or index_of)
    unexplored = list(awaited)
    while unexplored:
        earlier = predecessors[unexplored.pop()] - awaited
        awaited |= earlier
        unexplored.extend(earlier)

    missing = {name: len(earlier) for name, earlier in predecessors.items()}
    ready = [
        (name not in awaited, index_of[name]) for name, count in missing.items() if not count
    ]
    heapq.heapify(ready)
    ordered: list[ExecutionOperation] = []
    while ready:
        operation = graph.operations[heapq.heappop(ready)[1]]
        ordered.append(operation)
        for name in successors[operation.operation_id]:
            missing[name] -= 1
            if not missing[name]:
                heapq.heappush(ready, (name not in awaited, index_of[name]))

    position = {operation.operation_id: index for index, operation in enumerate(ordered)}
    groups = tuple((operation,) for operation in ordered)
    return _ArtifactPlan(
        groups,
        _resolve_completion_artifact_count(
            replace(graph, operations=tuple(ordered)), edges, groups
        ),
        tuple(
            tuple(sorted(position[name] for name in predecessors[operation.operation_id]))
            for operation in ordered
        ),
    )


def _runs_as_one_artifact(group: tuple[ExecutionOperation, ...]) -> bool:
    """Whether a level is one operation, or one computation on each of several ranks."""

    return len(group) == 1 or (
        all(isinstance(operation.work, ComputeWork) for operation in group)
        and len({operation.rank for operation in group}) == len(group)
    )


def _plan_artifacts(
    graph: ExecutionGraph,
    edges: tuple[EffectiveDependencyEdge, ...],
    artifact_order: str,
) -> _ArtifactPlan:
    """Keep the causal levels wherever they are exact."""

    if artifact_order == "causal-levels":
        return _plan_causal_levels(graph, edges)
    try:
        plan = _plan_causal_levels(graph, edges)
    except ArtifactOrderError:
        return _plan_dependencies(graph, edges)
    if all(_runs_as_one_artifact(group) for group in plan.groups):
        return plan
    return _plan_dependencies(graph, edges)


def _trace_inventory(trace: GoalTrace) -> tuple[object, ...]:
    return (
        trace.num_ranks,
        trace.render(),
        trace.operations,
        trace.messages,
        trace.dependencies,
    )


def project_execution_graph_goal(
    graph: ExecutionGraph,
    num_goal_ranks: int | None = None,
    base_tag: int = 1000,
    *,
    allow_ring_remainder_chunking: bool = False,
    allow_wide_goal_tags: bool = False,
    artifact_order: str = "causal-levels",
) -> ExecutionGoalProjection:
    """Project a graph into quiescent-backend causal-level artifacts.

    Each effective graph edge advances its target to a later artifact. This
    keeps inter-operation ordering out of GOAL, whose zero-duration gates are
    not timing neutral in the supported compiler. Truly unrepresentable
    distributed whole-operation edges are registered as required boundaries;
    all other cross-artifact edges retain their graph scope in the serialized
    inventory. The ancestry check rejects a partition that would serialize
    unrelated operations.

    ``artifact_order="dependencies"`` takes those graphs as well. Each of their
    operations becomes one artifact, and ``artifact_predecessors`` names the artifacts
    it waits for. A graph is projected as before when its levels are exact and each of
    them holds one operation, or one computation on each of several ranks.
    """

    if artifact_order not in ARTIFACT_ORDERS:
        raise ValueError(f"artifact_order must be one of {ARTIFACT_ORDERS}")
    validate_execution_graph(graph)
    edges = effective_dependency_edges(graph)
    operation_by_id = {
        operation.operation_id: operation for operation in graph.operations
    }
    plan = _plan_artifacts(graph, edges, artifact_order)

    global_collective_tags = collective_goal_tags(
        graph,
        base_tag=base_tag,
        allow_wide_goal_tags=allow_wide_goal_tags,
    )
    minimum_goal_ranks = max(
        (
            rank
            for operation in graph.operations
            for rank in operation_participant_ranks(operation)
        ),
        default=0,
    ) + 1
    resolved_num_goal_ranks = (
        minimum_goal_ranks if num_goal_ranks is None else num_goal_ranks
    )
    if resolved_num_goal_ranks < minimum_goal_ranks:
        raise ValueError(
            f"num_goal_ranks={resolved_num_goal_ranks} cannot contain rank "
            f"{minimum_goal_ranks - 1}"
        )
    artifacts = tuple(
        ExecutionGoalArtifact(
            tuple(operation.operation_id for operation in operations),
            render_serial_execution_graph_goal(
                _artifact_subgraph(graph, operations),
                num_goal_ranks=resolved_num_goal_ranks,
                base_tag=base_tag,
                collective_tags={
                    operation.operation_id: global_collective_tags[
                        operation.operation_id
                    ]
                    for operation in operations
                    if isinstance(operation.work, CollectiveWork)
                },
                allow_ring_remainder_chunking=allow_ring_remainder_chunking,
                allow_wide_goal_tags=allow_wide_goal_tags,
            ),
        )
        for operations in plan.groups
    )
    artifact_by_operation = {
        operation_id: artifact_index
        for artifact_index, artifact in enumerate(artifacts)
        for operation_id in artifact.operation_ids
    }
    boundaries = tuple(
        ExecutionGoalArtifactBoundary(
            artifact_by_operation[edge.predecessor_id],
            artifact_by_operation[edge.operation_id],
            _goal_edge(edge),
        )
        for edge in edges
        if _requires_artifact_boundary(edge, operation_by_id)
    )
    serialized_edges = tuple(
        _goal_edge(edge)
        for edge in edges
        if artifact_by_operation[edge.predecessor_id]
        != artifact_by_operation[edge.operation_id]
        and not _requires_artifact_boundary(edge, operation_by_id)
    )
    projection = ExecutionGoalProjection(
        graph.execution_id,
        resolved_num_goal_ranks,
        base_tag,
        artifacts,
        boundaries,
        serialized_edges,
        completion_artifact_count=plan.completion_artifact_count,
        artifact_predecessors=plan.predecessors,
    )
    verify_execution_goal_projection(
        graph,
        projection,
        allow_ring_remainder_chunking=allow_ring_remainder_chunking,
        allow_wide_goal_tags=allow_wide_goal_tags,
    )
    return projection


def _edge_tuple(edge: GoalGraphEdge) -> tuple[str, str, str, str, int | None]:
    return (
        edge.predecessor_id,
        edge.operation_id,
        edge.scope,
        edge.origin,
        edge.participant_rank,
    )


def _verify_artifact_predecessors(
    graph: ExecutionGraph,
    edges: tuple[EffectiveDependencyEdge, ...],
    groups: tuple[tuple[ExecutionOperation, ...], ...],
    predecessors: tuple[tuple[int, ...], ...],
) -> _ArtifactPlan:
    """Reject overlapping artifacts that wait for more or for less than the graph says."""

    if any(len(group) != 1 for group in groups):
        raise ValueError("overlapping projection artifacts hold one operation each")
    position = {group[0].operation_id: index for index, group in enumerate(groups)}
    if not len(position) == len(groups) == len(graph.operations):
        raise ValueError("projection artifacts do not cover every graph operation once")
    expected: list[set[int]] = [set() for _ in groups]
    for edge in edges:
        expected[position[edge.operation_id]].add(position[edge.predecessor_id])
    if predecessors != tuple(tuple(sorted(earlier)) for earlier in expected):
        raise ValueError(
            "projection artifacts do not wait for exactly their direct graph predecessors"
        )
    if any(earlier >= index for index, row in enumerate(predecessors) for earlier in row):
        raise ValueError("a projection artifact comes before one of its predecessors")
    plan = _plan_artifacts(graph, edges, "dependencies")
    if plan.predecessors is None:
        raise ValueError(
            "the causal levels of this graph are exact; its projection must keep them"
        )
    if groups != plan.groups:
        raise ValueError("projection artifacts are not in the canonical dependency order")
    return plan


def verify_execution_goal_projection(
    graph: ExecutionGraph,
    projection: ExecutionGoalProjection,
    *,
    allow_ring_remainder_chunking: bool = False,
    allow_wide_goal_tags: bool = False,
) -> None:
    """Reject any lost, invented or unattributed GOAL ordering relation."""

    validate_execution_graph(graph)
    if not isinstance(projection, ExecutionGoalProjection):
        raise TypeError("projection: expected ExecutionGoalProjection")
    if projection.execution_id != graph.execution_id:
        raise ValueError("projection execution identity does not match the graph")
    if type(projection.num_goal_ranks) is not int or projection.num_goal_ranks < 1:
        raise ValueError("projection num_goal_ranks must be a positive integer")
    if type(projection.base_tag) is not int or projection.base_tag < 0:
        raise ValueError("projection base_tag must be a nonnegative integer")

    if projection.completion_artifact_count is not None and (
        type(projection.completion_artifact_count) is not int
        or projection.completion_artifact_count < 1
        or projection.completion_artifact_count > len(projection.artifacts)
    ):
        raise ValueError(
            "projection completion_artifact_count must be None or within 1..len(artifacts)"
        )

    edges = effective_dependency_edges(graph)
    operation_by_id = {
        operation.operation_id: operation for operation in graph.operations
    }
    operation_groups = []
    for artifact in projection.artifacts:
        if not isinstance(artifact, ExecutionGoalArtifact):
            raise TypeError("projection artifact has the wrong type")
        try:
            operation_groups.append(
                tuple(operation_by_id[operation_id] for operation_id in artifact.operation_ids)
            )
        except KeyError as exc:
            raise ValueError("projection artifact cites an unknown graph operation") from exc
    groups = tuple(operation_groups)
    if projection.artifact_predecessors is None:
        _validate_artifact_ordering(graph, groups, edges)
        expected_groups = _causal_level_operation_groups(graph, edges)
        if groups != expected_groups:
            raise ValueError(
                "projection artifacts are not the canonical causal-level partition"
            )
        expected_completion_count = _resolve_completion_artifact_count(
            graph, edges, expected_groups
        )
    else:
        expected_completion_count = _verify_artifact_predecessors(
            graph, edges, groups, projection.artifact_predecessors
        ).completion_artifact_count
    expected_resolved_count = (
        len(groups) if expected_completion_count is None else expected_completion_count
    )
    if projection.resolved_completion_artifact_count != expected_resolved_count:
        raise ValueError(
            "projection completion_artifact_count disagrees with graph completion boundary"
        )

    expected_edges: Counter[tuple[str, str, str, str, int | None]] = Counter()
    effective_by_key: dict[
        tuple[str, str, str, str, int | None], EffectiveDependencyEdge
    ] = {}
    for edge in edges:
        key = _edge_tuple(_goal_edge(edge))
        expected_edges[key] += 1
        # Preserve the first matching occurrence and the separate multiplicity.
        effective_by_key.setdefault(key, edge)
    emitted_edges: Counter[tuple[str, str, str, str, int | None]] = Counter()
    boundary_edges: Counter[tuple[str, str, str, str, int | None]] = Counter()
    serialized_edges: Counter[tuple[str, str, str, str, int | None]] = Counter()
    artifact_by_operation = {
        operation_id: artifact_index
        for artifact_index, artifact in enumerate(projection.artifacts)
        for operation_id in artifact.operation_ids
    }
    global_collective_tags = collective_goal_tags(
        graph,
        base_tag=projection.base_tag,
        allow_wide_goal_tags=allow_wide_goal_tags,
    )
    noncanonical_artifacts = []

    for artifact_index, artifact in enumerate(projection.artifacts):
        operation_by_label = {
            operation.label: operation for operation in artifact.trace.operations
        }
        allowed_operation_ids = set(artifact.operation_ids)
        for operation in artifact.trace.operations:
            if operation.operation_id is None:
                if operation.text != "calc 0":
                    raise ValueError("GOAL operation has no execution-graph owner")
            elif operation.operation_id not in allowed_operation_ids:
                raise ValueError("GOAL operation owner is outside its artifact")
        for message in artifact.trace.messages:
            if message.operation_id not in allowed_operation_ids:
                raise ValueError("GOAL message owner is outside its artifact")
        for dependency in artifact.trace.dependencies:
            provenance = dependency.provenance
            if provenance is None:
                raise ValueError("GOAL dependency has no semantic provenance")
            operation = operation_by_label[dependency.operation_label]
            predecessor = operation_by_label[dependency.predecessor_label]
            if operation.operation_id != provenance.operation_id:
                raise ValueError("GOAL dependency target does not match its semantic owner")
            if provenance.kind is GoalDependencyKind.COLLECTIVE_INTERNAL:
                if predecessor.operation_id != provenance.operation_id:
                    raise ValueError("collective-internal dependency crosses semantic operations")
                continue
            if dependency.relation != "requires":
                raise ValueError("execution-graph ordering must use completion dependency")
            if len(provenance.graph_edges) != 1:
                raise ValueError(
                    "inter-operation GOAL dependency must cite exactly one graph edge"
                )
            edge = provenance.graph_edges[0]
            key = _edge_tuple(edge)
            if key not in expected_edges:
                raise ValueError("GOAL dependency cites an edge absent from the graph")
            if edge.operation_id != operation.operation_id:
                raise ValueError("GOAL dependency cites the wrong target operation")
            if predecessor.operation_id != edge.predecessor_id:
                raise ValueError("GOAL dependency predecessor does not match its graph edge")
            if (
                edge.participant_rank is not None
                and edge.participant_rank != dependency.rank
            ):
                raise ValueError("participant-local edge is rendered on the wrong rank")
            if artifact_by_operation[edge.predecessor_id] != artifact_index:
                raise ValueError("cross-artifact graph edge was emitted inside GOAL")
            emitted_edges[key] += 1

        canonical = render_serial_execution_graph_goal(
            _artifact_subgraph(graph, groups[artifact_index]),
            num_goal_ranks=projection.num_goal_ranks,
            base_tag=projection.base_tag,
            collective_tags={
                operation.operation_id: global_collective_tags[operation.operation_id]
                for operation in groups[artifact_index]
                if isinstance(operation.work, CollectiveWork)
            },
            allow_ring_remainder_chunking=allow_ring_remainder_chunking,
            allow_wide_goal_tags=allow_wide_goal_tags,
        )
        if _trace_inventory(artifact.trace) != _trace_inventory(canonical):
            noncanonical_artifacts.append(artifact_index)

    for boundary in projection.boundaries:
        if not isinstance(boundary, ExecutionGoalArtifactBoundary):
            raise TypeError("projection boundary has the wrong type")
        key = _edge_tuple(boundary.edge)
        if key not in expected_edges:
            raise ValueError("artifact boundary cites an edge absent from the graph")
        expected_predecessor_index = artifact_by_operation[boundary.edge.predecessor_id]
        expected_operation_index = artifact_by_operation[boundary.edge.operation_id]
        if (
            boundary.predecessor_artifact_index != expected_predecessor_index
            or boundary.operation_artifact_index != expected_operation_index
        ):
            raise ValueError("artifact boundary indexes do not match graph operations")
        if expected_predecessor_index >= expected_operation_index:
            raise ValueError("artifact boundary does not advance ordered execution")
        boundary_edges[key] += 1

    for edge in projection.serialized_edges:
        if not isinstance(edge, GoalGraphEdge):
            raise TypeError("serialized projection edge has the wrong type")
        key = _edge_tuple(edge)
        if key not in expected_edges:
            raise ValueError("serialized projection cites an edge absent from the graph")
        if artifact_by_operation[edge.predecessor_id] >= artifact_by_operation[
            edge.operation_id
        ]:
            raise ValueError("serialized projection edge does not advance artifact order")
        effective = effective_by_key[key]
        if _requires_artifact_boundary(effective, operation_by_id):
            raise ValueError(
                "distributed whole-operation edge must form an artifact boundary"
            )
        serialized_edges[key] += 1

    overlap = (
        emitted_edges.keys() & boundary_edges.keys()
        or emitted_edges.keys() & serialized_edges.keys()
        or boundary_edges.keys() & serialized_edges.keys()
    )
    if overlap:
        raise ValueError("graph edge is enforced by multiple projection mechanisms")
    observed_edges = emitted_edges + boundary_edges + serialized_edges
    if observed_edges != expected_edges:
        missing = sorted((expected_edges - observed_edges).elements())
        extra = sorted((observed_edges - expected_edges).elements())
        raise ValueError(f"GOAL projection edge mismatch: missing={missing}, extra={extra}")
    if noncanonical_artifacts:
        raise ValueError(
            "GOAL artifacts differ from their canonical graph projection: "
            f"indexes={noncanonical_artifacts}"
        )

    expected_boundaries = tuple(
        ExecutionGoalArtifactBoundary(
            artifact_by_operation[edge.predecessor_id],
            artifact_by_operation[edge.operation_id],
            _goal_edge(edge),
        )
        for edge in edges
        if _requires_artifact_boundary(edge, operation_by_id)
    )
    if projection.boundaries != expected_boundaries:
        raise ValueError("artifact boundaries are not in canonical graph-edge order")
    expected_serialized_edges = tuple(
        _goal_edge(edge)
        for edge in edges
        if artifact_by_operation[edge.predecessor_id]
        != artifact_by_operation[edge.operation_id]
        and not _requires_artifact_boundary(edge, operation_by_id)
    )
    if projection.serialized_edges != expected_serialized_edges:
        raise ValueError("serialized edges are not in canonical graph-edge order")
