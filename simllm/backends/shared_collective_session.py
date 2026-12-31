"""Shared collective fabric, peer-packet, and registration authorities (CORE-70).

Multiple independent native engines share one persistent timing authority per
enabled shared resource without prepricing contention as an isolated constant.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any
from urllib.parse import quote

from simllm.backends.flow_session import FlowSession, FlowSessionConfig, FlowSessionDrain
from simllm.backends.goal_session import (
    ActionKey,
    GoalActionResult,
    GoalArtifactResult,
    GoalSessionError,
    GoalTraceSnapshot,
    _Action,
    _parse,
)
from simllm.backends.htsim_nvlink import NvlinkTransfer
from simllm.backends.htsim_rnic import FlowCompletion, RnicRunResult
from simllm.backends.nvlink_runtime import NvlinkPhysicalBinding
from simllm.backends.peer_step import PeerPacketConfig, PeerPacketPhaseResult
from simllm.compute.gpu_packet_port import GpuPacketExtent, GpuPeerPacketSession
from simllm.core.clock import VirtualClock
from simllm.core.execution import CollectiveWork
from simllm.placement import PlacementManifest
from simllm.traffic import (
    ClassifiedCommunicationPhase,
    CollectiveRegistrationEvent,
    CollectiveRegistrationIdentity,
    CollectiveRegistrationLedger,
    CollectiveRegistrationModel,
    collective_buffer_id,
    collective_communicator_id,
    resolve_collective_registration,
)

SHARED_COLLECTIVE_FABRIC_AUTHORITY = "simllm-shared-collective-fabric-v1"
SHARED_PEER_PACKET_AUTHORITY = "simllm-shared-peer-packet-v1"
SHARED_REGISTRATION_AUTHORITY = "simllm-shared-collective-registration-v1"
_U32 = (1 << 32) - 1
_U64 = (1 << 64) - 1


class SharedCollectiveRegistrationAuthority:
    """One shared registration ledger with causal visibility across engines."""

    authority = SHARED_REGISTRATION_AUTHORITY

    def __init__(self, model: str | CollectiveRegistrationModel) -> None:
        resolved = resolve_collective_registration(model)
        if resolved is None:
            raise ValueError("shared registration authority requires an active model")
        self.model: CollectiveRegistrationModel = resolved
        self._ledger = CollectiveRegistrationLedger(model=resolved)
        self._clock: VirtualClock | None = None
        self._visible_at_ps: dict[CollectiveRegistrationIdentity, int] = {}
        self._timeline: list[tuple[int, CollectiveRegistrationEvent]] = []
        self._closed = False
        self._poisoned = False

    def bind_clock(self, clock: VirtualClock) -> None:
        if not isinstance(clock, VirtualClock):
            raise TypeError("clock must be a VirtualClock")
        if self._clock is not None and self._clock is not clock:
            raise ValueError("shared registration authority is bound to another clock")
        self._clock = clock

    def _require_live(self) -> None:
        if self._closed or self._poisoned:
            raise RuntimeError("shared registration authority is closed or poisoned")

    def reserve_collective(
        self,
        work: CollectiveWork,
        operation_id: str,
        *,
        step_index: int,
        at_ps: int,
    ) -> tuple[int, int, tuple[CollectiveRegistrationEvent, ...]]:
        """Return ``(wait_ps, charged_ps, new_events)`` with causal visibility.

        ``wait_ps`` is the elapsed time before ``operation_id`` may release its
        collective work (including waiting on an already in-flight registration
        started by a concurrent engine). ``charged_ps`` is the amount newly
        billed to this step (`sum(e.cost_ps for e in new_events)`).
        """
        self._require_live()
        if type(at_ps) is not int or at_ps < 0:
            raise ValueError("at_ps must be a nonnegative integer")
        communicator_id = collective_communicator_id(work)
        buffer_id = collective_buffer_id(
            operation_id, buffer_policy=self.model.buffer_policy
        )
        identities = self._ledger.identities_for(
            communicator_id=communicator_id, buffer_id=buffer_id
        )
        ready_at_ps = at_ps
        for identity in identities:
            existing_vis = self._visible_at_ps.get(identity)
            if existing_vis is not None and existing_vis > ready_at_ps:
                ready_at_ps = existing_vis
        before = len(self._ledger.events)
        charged_ps = self._ledger.charge(
            communicator_id=communicator_id,
            buffer_id=buffer_id,
            operation_id=operation_id,
            step_index=step_index,
        )
        new_events = self._ledger.events[before:]
        cursor = ready_at_ps
        for event in new_events:
            cursor += event.cost_ps
            self._visible_at_ps[event.identity] = cursor
            self._timeline.append((cursor, event))
        return cursor - at_ps, charged_ps, new_events

    def visible_events(
        self, at_ps: int | None = None
    ) -> tuple[CollectiveRegistrationEvent, ...]:
        self._require_live()
        limit = (
            (0 if self._clock is None else self._clock.now_ps)
            if at_ps is None
            else at_ps
        )
        return tuple(event for vis_ps, event in self._timeline if vis_ps <= limit)

    def progress(self, *, through_ps: int | None) -> int | None:
        self._require_live()
        return None

    def on_time_reached(self, at_ps: int) -> None:
        self._require_live()

    def close(self) -> None:
        self._closed = True

    def abort(self) -> None:
        self._poisoned = True


@dataclass
class _IncrementalActionState:
    action: _Action
    dependencies: tuple[ActionKey, ...]
    mapped_rank: int
    mapped_peer: int | None
    mapped_tag: int
    eligible_at_ps: int | None = None
    started_at_ps: int | None = None
    completed_at_ps: int | None = None
    causal_sequences: set[int] = field(default_factory=set)
    sequence: int | None = None


class _IncrementalGoalArtifact:
    """Non-blocking event-driven execution of one engine's GOAL collective artifact."""

    def __init__(
        self,
        *,
        runtime: SharedCollectiveFabricRuntime,
        engine_id: str,
        execution_id: str,
        artifact_id: str,
        snapshot: GoalTraceSnapshot,
        rank_to_endpoint: Mapping[int, int],
        tag_offset: int,
        released_at_ps: int,
        predecessor_sequences: tuple[int, ...],
        on_completed: Callable[[GoalArtifactResult, RnicRunResult], None],
    ) -> None:
        self.runtime = runtime
        self.engine_id = engine_id
        self.execution_id = execution_id
        self.artifact_id = artifact_id
        self.snapshot = snapshot
        self.released_at_ps = released_at_ps
        self.prior = predecessor_sequences
        self._on_completed = on_completed
        self.states: dict[ActionKey, _IncrementalActionState] = {}
        active_ranks = set(rank_to_endpoint)
        for operation in snapshot.operations:
            action = _parse(operation, snapshot.num_ranks)
            if operation.operation_id is None and action.kind == "calc":
                continue
            if operation.rank not in active_ranks:
                raise ValueError(
                    f"GOAL action on rank {operation.rank} is unmapped for {engine_id}"
                )
            mapped_rank = rank_to_endpoint[operation.rank]
            mapped_peer = None
            mapped_tag = 0
            if action.kind != "calc":
                if action.peer is None or action.peer not in active_ranks:
                    raise ValueError(
                        f"GOAL peer {action.peer} is unmapped for {engine_id}"
                    )
                mapped_peer = rank_to_endpoint[action.peer]
                if mapped_peer == mapped_rank:
                    raise ValueError("mapped GOAL endpoints collapse to a self-flow")
                mapped_tag = action.tag + tag_offset
                if not 0 <= mapped_tag <= _U32:
                    raise ValueError("mapped GOAL tag exceeds uint32")
            deps = tuple(
                (dep.rank, dep.predecessor_label)
                for dep in snapshot.dependencies
                if (dep.rank, dep.operation_label) == action.key
            )
            self.states[action.key] = _IncrementalActionState(
                action=action,
                dependencies=deps,
                mapped_rank=mapped_rank,
                mapped_peer=mapped_peer,
                mapped_tag=mapped_tag,
            )
        self.pairs = {
            (msg.source_rank, msg.send_label): (
                msg.destination_rank,
                msg.receive_label,
            )
            for msg in snapshot.messages
        }
        self.cpu_until = dict.fromkeys(active_ranks, released_at_ps)
        self.cpu_ancestry: dict[int, set[int]] = {rank: set() for rank in active_ranks}
        self.flow_sequences: dict[ActionKey, int] = {}
        self.sequence_to_key: dict[int, ActionKey] = {}
        self.physical: dict[int, Mapping[str, Any]] = {}
        self.finished = False

    def next_calc_ps(self) -> int | None:
        if self.finished:
            return None
        times = [
            state.started_at_ps + state.action.duration_ps
            for state in self.states.values()
            if state.action.kind == "calc"
            and state.started_at_ps is not None
            and state.completed_at_ps is None
        ]
        return min(times) if times else None

    def on_flow_completed(self, row: Mapping[str, Any], now_ps: int) -> bool:
        seq = row["sequence"]
        key = self.sequence_to_key.get(seq)
        if key is None:
            return False
        if seq in self.physical:
            raise GoalSessionError("native session repeated a completion row")
        state = self.states[key]
        expected = {
            "execution_id": self.execution_id,
            "operation_id": state.action.operation.operation_id,
            "flow_id": (
                f"{quote(self.engine_id, safe='')}/"
                f"{quote(self.artifact_id, safe='')}/"
                f"{state.action.operation.rank}/{state.action.operation.label}"
            ),
            "source": state.mapped_rank,
            "destination": state.mapped_peer,
            "tag": state.mapped_tag,
            "payload_bytes": state.action.payload_bytes,
            "start_time_ps": state.started_at_ps,
            "sequence": state.sequence,
            "completion_status": "success",
        }
        if any(
            type(row.get(name)) is not type(val) or row.get(name) != val
            for name, val in expected.items()
        ):
            raise GoalSessionError("native completion row disagrees with GOAL action")
        self.runtime._release_envelope(
            (state.mapped_rank, int(state.mapped_peer), state.mapped_tag), seq
        )
        self.physical[seq] = MappingProxyType(dict(row))
        self.advance(now_ps)
        return True

    def advance(self, now_ps: int) -> None:
        if self.finished:
            return
        changed = True
        while changed:
            changed = False
            for state in self.states.values():
                action = state.action
                if state.completed_at_ps is not None:
                    continue
                if (
                    action.kind == "calc"
                    and state.started_at_ps is not None
                    and state.started_at_ps + action.duration_ps <= now_ps
                ):
                    state.completed_at_ps = state.started_at_ps + action.duration_ps
                    changed = True
                if state.started_at_ps is not None:
                    continue
                deps = [self.states[key] for key in state.dependencies]
                if any(dep.completed_at_ps is None for dep in deps):
                    continue
                state.eligible_at_ps = max(
                    [self.released_at_ps]
                    + [int(dep.completed_at_ps) for dep in deps]
                )
                if self.cpu_until[action.operation.rank] > now_ps:
                    continue
                state.started_at_ps = now_ps
                state.causal_sequences = (
                    set(self.prior) | self.cpu_ancestry[action.operation.rank]
                )
                for dep in deps:
                    state.causal_sequences.update(dep.causal_sequences)
                if action.kind == "calc":
                    finish = now_ps + action.duration_ps
                    self.cpu_until[action.operation.rank] = finish
                    self.cpu_ancestry[action.operation.rank] = set(
                        state.causal_sequences
                    )
                elif action.kind == "send":
                    assert state.mapped_peer is not None
                    envelope = (state.mapped_rank, state.mapped_peer, state.mapped_tag)
                    self.runtime._reserve_envelope(envelope)
                    seq = self.runtime._inject_flow(
                        execution_id=self.execution_id,
                        operation_id=str(action.operation.operation_id),
                        flow_id=(
                            f"{quote(self.engine_id, safe='')}/"
                            f"{quote(self.artifact_id, safe='')}/"
                            f"{action.operation.rank}/{action.operation.label}"
                        ),
                        source=state.mapped_rank,
                        destination=state.mapped_peer,
                        tag=state.mapped_tag,
                        payload_bytes=action.payload_bytes,
                        eligible_at_ps=now_ps,
                        predecessor_sequences=tuple(sorted(state.causal_sequences)),
                        envelope=envelope,
                    )
                    state.sequence = seq
                    self.flow_sequences[action.key] = seq
                    self.sequence_to_key[seq] = action.key
                changed = True
            for send_key, recv_key in self.pairs.items():
                send, recv = self.states[send_key], self.states[recv_key]
                if (
                    send.completed_at_ps is not None
                    or recv.started_at_ps is None
                    or send.sequence not in self.physical
                ):
                    continue
                row = self.physical[int(send.sequence)]
                completed = max(int(row["completion_time_ps"]), int(recv.started_at_ps))
                if completed > now_ps:
                    raise GoalSessionError(
                        "physical completion escaped the current frontier"
                    )
                ancestry = (
                    send.causal_sequences
                    | recv.causal_sequences
                    | {int(send.sequence)}
                )
                send.completed_at_ps = recv.completed_at_ps = completed
                send.causal_sequences = set(ancestry)
                recv.causal_sequences = set(ancestry)
                recv.sequence = send.sequence
                changed = True
        if all(state.completed_at_ps is not None for state in self.states.values()):
            self.finished = True
            actions = tuple(
                GoalActionResult(
                    state.action.operation.rank,
                    state.action.operation.label,
                    state.action.operation.operation_id,
                    state.action.kind,
                    int(state.eligible_at_ps or self.released_at_ps),
                    int(state.started_at_ps or self.released_at_ps),
                    int(state.completed_at_ps or self.released_at_ps),
                    tuple(sorted(state.causal_sequences)),
                    state.sequence,
                )
                for state in self.states.values()
            )
            completed_at_ps = max(
                (action.completed_at_ps for action in actions),
                default=self.released_at_ps,
            )
            goal_result = GoalArtifactResult(
                self.execution_id,
                self.artifact_id,
                self.snapshot,
                self.released_at_ps,
                completed_at_ps,
                actions,
                MappingProxyType(dict(self.flow_sequences)),
                tuple(self.physical[s] for s in sorted(self.physical)),
                tuple(
                    sorted(
                        set(self.prior).union(
                            *(s.causal_sequences for s in self.states.values())
                        )
                    )
                ),
            )
            flows = []
            for row in goal_result.completion_rows:
                row_fields = {
                    name: row[name]
                    for name in FlowCompletion.__dataclass_fields__
                    if name in row and name not in {"profile", "flow_id"}
                }
                row_fields["start_time_ps"] -= self.released_at_ps
                row_fields["completion_time_ps"] -= self.released_at_ps
                flows.append(
                    FlowCompletion(
                        self.runtime.config.profile,
                        row["native_flow_id"],
                        **row_fields,
                    )
                )
            rnic_run = RnicRunResult(
                flows, [], True, completed_at_ps - self.released_at_ps
            )
            self._on_completed(goal_result, rnic_run)


class SharedCollectiveFabricRuntime:
    """One persistent native ``FlowSession`` shared across overlapping engines."""

    authority = SHARED_COLLECTIVE_FABRIC_AUTHORITY
    _EPOCH_MAX_FLOWS = 500

    def __init__(
        self,
        config: FlowSessionConfig,
        command: Sequence[str],
        *,
        session_id: str,
        engine_endpoints: Mapping[str, Sequence[int]],
        engine_tag_offsets: Mapping[str, int] | None = None,
        environment: Mapping[str, str] | None = None,
    ) -> None:
        if type(config) is not FlowSessionConfig:
            raise TypeError("config must be FlowSessionConfig")
        self.config = replace(config)
        self.command = tuple(str(x) for x in command)
        if not self.command or any(not x for x in self.command):
            raise ValueError("command must contain nonempty strings")
        if type(session_id) is not str or not session_id.strip():
            raise ValueError("session_id must be nonblank")
        self.session_id = session_id
        if not isinstance(engine_endpoints, Mapping) or not engine_endpoints:
            raise ValueError("engine_endpoints must be a nonempty mapping")
        endpoints: dict[str, tuple[int, ...]] = {}
        for engine_id, values in engine_endpoints.items():
            if type(engine_id) is not str or not engine_id.strip():
                raise ValueError("engine_id must be a nonblank string")
            mapped = tuple(values)
            if len(mapped) < 2 or len(set(mapped)) != len(mapped):
                raise ValueError(
                    f"engine {engine_id!r} requires at least two distinct endpoints"
                )
            if any(
                type(ep) is not int or not 0 <= ep < config.node_count for ep in mapped
            ):
                raise ValueError(
                    f"engine {engine_id!r} endpoint is out of [0, {config.node_count})"
                )
            endpoints[engine_id] = mapped
        self._engine_endpoints = endpoints
        offsets: dict[str, int] = {}
        for engine_id in endpoints:
            raw = 0 if engine_tag_offsets is None else engine_tag_offsets.get(engine_id, 0)
            if type(raw) is not int or not 0 <= raw <= _U32:
                raise ValueError("engine tag offset must be a nonnegative uint32")
            offsets[engine_id] = raw
        self._engine_tag_offsets = offsets
        self._environment = None if environment is None else dict(environment)
        self._clock: VirtualClock | None = None
        self._session: FlowSession | None = None
        self._epoch_index = 0
        self._history_rows: list[Mapping[str, Any]] = []
        self._history_events: list[Mapping[str, Any]] = []
        self._active_artifacts: list[_IncrementalGoalArtifact] = []
        self._active_envelopes: dict[tuple[int, int, int], int] = {}
        self._engine_sequences: dict[str, set[int]] = {k: set() for k in endpoints}
        self._staged_completions: tuple[int, tuple[Mapping[str, Any], ...]] | None = None
        self._drain: FlowSessionDrain | None = None
        self._closed = False
        self._poisoned = False

    def bind_clock(self, clock: VirtualClock) -> None:
        if not isinstance(clock, VirtualClock):
            raise TypeError("clock must be a VirtualClock")
        if self._clock is not None:
            if self._clock is not clock:
                raise ValueError("shared fabric runtime is bound to another clock")
            return
        self._require_live()
        self._clock = clock
        self._session = FlowSession(
            self.config,
            self.command,
            session_id=self.session_id,
            time_origin_ps=clock.now_ps,
            environment=self._environment,
        )
        try:
            self._session.open()
        except BaseException:
            self.abort()
            raise

    def _require_live(self) -> None:
        if self._closed or self._poisoned:
            raise RuntimeError("shared collective fabric runtime is closed or poisoned")

    def validate_engine(self, engine_id: str, tp_ranks: Sequence[int]) -> None:
        self._require_live()
        if engine_id not in self._engine_endpoints:
            raise ValueError(
                f"engine {engine_id!r} is missing from SharedCollectiveFabricRuntime"
            )
        if len(tuple(tp_ranks)) != len(self._engine_endpoints[engine_id]):
            raise ValueError(
                f"engine {engine_id!r} rank width disagrees with shared fabric endpoints"
            )

    def _reserve_envelope(self, envelope: tuple[int, int, int]) -> None:
        if envelope in self._active_envelopes:
            self.abort()
            raise ValueError(
                f"concurrent shared fabric flow tag collision on {envelope}"
            )
        self._active_envelopes[envelope] = -1

    def _release_envelope(self, envelope: tuple[int, int, int], seq: int) -> None:
        current = self._active_envelopes.get(envelope)
        if current == seq:
            del self._active_envelopes[envelope]

    def _inject_flow(
        self,
        *,
        execution_id: str,
        operation_id: str,
        flow_id: str,
        source: int,
        destination: int,
        tag: int,
        payload_bytes: int,
        eligible_at_ps: int,
        predecessor_sequences: tuple[int, ...],
        envelope: tuple[int, int, int],
    ) -> int:
        assert self._session is not None
        try:
            seq = self._session.inject(
                execution_id=execution_id,
                operation_id=operation_id,
                flow_id=flow_id,
                source=source,
                destination=destination,
                tag=tag,
                payload_bytes=payload_bytes,
                eligible_at_ps=eligible_at_ps,
                predecessor_sequences=predecessor_sequences,
            )
        except BaseException:
            self._active_envelopes.pop(envelope, None)
            self.abort()
            raise
        self._active_envelopes[envelope] = seq
        return seq

    def _rotate_quiescent_epoch(self, time_origin_ps: int) -> None:
        """Drain and rotate the framed child at a strictly quiescent boundary.

        ``htsim_rnic --flow-session`` bounds each terminal ``drain`` response
        frame to 1 MiB (~2,100 flow rows). Rotating only when zero artifacts
        and zero native sequences are pending preserves exact physical wire and
        queue state while keeping each verified terminal ``drain`` below 1 MiB.
        """
        assert self._session is not None
        try:
            self._drain = self._session.close()
            self._history_rows.extend(self._session.completion_rows)
            self._history_events.extend(self._session.events)
            for seqs in self._engine_sequences.values():
                seqs.clear()
            self._epoch_index += 1
            next_session = FlowSession(
                self.config,
                self.command,
                session_id=f"{self.session_id}:e{self._epoch_index}",
                time_origin_ps=time_origin_ps,
                environment=self._environment,
            )
            next_session.open()
            self._session = next_session
        except BaseException:
            self.abort()
            raise

    def start_artifact(
        self,
        *,
        engine_id: str,
        tp_ranks: Sequence[int],
        execution_id: str,
        artifact_id: str,
        snapshot: GoalTraceSnapshot,
        released_at_ps: int,
        on_completed: Callable[[GoalArtifactResult, RnicRunResult], None],
    ) -> _IncrementalGoalArtifact:
        self._require_live()
        if self._session is None or self._clock is None:
            raise RuntimeError("shared collective fabric runtime has not been bound")
        self.validate_engine(engine_id, tp_ranks)
        if (
            not self._active_artifacts
            and self._staged_completions is None
            and not self._session.pending_sequences
            and self._session.last_accepted_sequence >= self._EPOCH_MAX_FLOWS
        ):
            self._rotate_quiescent_epoch(released_at_ps)
        rank_map = dict(
            zip(tuple(tp_ranks), self._engine_endpoints[engine_id], strict=True)
        )
        prior = tuple(
            sorted(
                self._engine_sequences[engine_id]
                & set(self._session.completed_sequences)
            )
        )

        def _done(goal_res: GoalArtifactResult, rnic_res: RnicRunResult) -> None:
            self._engine_sequences[engine_id].update(goal_res.accepted_sequences)
            on_completed(goal_res, rnic_res)

        execution = _IncrementalGoalArtifact(
            runtime=self,
            engine_id=engine_id,
            execution_id=f"{engine_id}:{execution_id}",
            artifact_id=artifact_id,
            snapshot=snapshot,
            rank_to_endpoint=rank_map,
            tag_offset=self._engine_tag_offsets[engine_id],
            released_at_ps=released_at_ps,
            predecessor_sequences=prior,
            on_completed=_done,
        )
        self._active_artifacts.append(execution)
        execution.advance(released_at_ps)
        self._prune_finished()
        return execution

    def _prune_finished(self) -> None:
        self._active_artifacts = [
            item for item in self._active_artifacts if not item.finished
        ]

    def _next_calc_ps(self) -> int | None:
        times = [
            t
            for art in self._active_artifacts
            if (t := art.next_calc_ps()) is not None
        ]
        return min(times) if times else None

    def _deliver_completions(
        self, rows: Sequence[Mapping[str, Any]], at_ps: int
    ) -> None:
        for row in rows:
            matched = any(
                art.on_flow_completed(row, at_ps)
                for art in list(self._active_artifacts)
            )
            if not matched:
                raise RuntimeError(
                    "shared fabric received an unowned flow completion"
                )
        self._prune_finished()

    def progress(self, *, through_ps: int | None) -> int | None:
        self._require_live()
        if self._session is None or self._clock is None:
            return None
        next_calc = self._next_calc_ps()
        if self._staged_completions is not None:
            staged_ps, staged_rows = self._staged_completions
            if staged_ps <= self._clock.now_ps:
                self._staged_completions = None
                self._deliver_completions(staged_rows, staged_ps)
                next_calc = self._next_calc_ps()
            else:
                best = (
                    staged_ps
                    if next_calc is None
                    else min(staged_ps, next_calc)
                )
                if through_ps is None or best <= through_ps:
                    return best
                return None
        if next_calc is not None and next_calc <= self._clock.now_ps:
            self.on_time_reached(self._clock.now_ps)
            next_calc = self._next_calc_ps()
        if not self._session.pending_sequences:
            if next_calc is not None and (
                through_ps is None or next_calc <= through_ps
            ):
                return next_calc
            return None
        query_through = through_ps
        if next_calc is not None:
            calc_horizon = next_calc - 1
            query_through = (
                calc_horizon
                if query_through is None
                else min(query_through, calc_horizon)
            )
        floor = self._session.ordinary_injection_floor_ps
        if (
            query_through is not None
            and (
                query_through < self._clock.now_ps
                or (floor is not None and query_through < floor)
            )
        ):
            if next_calc is not None and (
                through_ps is None or next_calc <= through_ps
            ):
                return next_calc
            return None
        try:
            update = self._session.await_completion(
                self._session.pending_sequences, through_ps=query_through
            )
            if update.reason == "completion":
                event_ps = update.event_time_ps
                if event_ps <= self._clock.now_ps:
                    self._deliver_completions(update.completion_rows, event_ps)
                    return self._clock.now_ps
                self._staged_completions = (
                    event_ps,
                    tuple(update.completion_rows),
                )
                return event_ps
            if next_calc is not None and (
                through_ps is None or next_calc <= through_ps
            ):
                return next_calc
            return None
        except BaseException:
            self.abort()
            raise

    def on_time_reached(self, at_ps: int) -> None:
        self._require_live()
        if self._staged_completions is not None:
            staged_ps, staged_rows = self._staged_completions
            if at_ps >= staged_ps:
                self._staged_completions = None
                self._deliver_completions(staged_rows, staged_ps)
        for art in list(self._active_artifacts):
            art.advance(at_ps)
        self._prune_finished()

    @property
    def native_rows(self) -> tuple[Mapping[str, Any], ...]:
        tail = () if self._session is None else self._session.completion_rows
        return tuple(self._history_rows) + tail

    @property
    def native_events(self) -> tuple[Mapping[str, Any], ...]:
        tail = () if self._session is None else self._session.events
        return tuple(self._history_events) + tail

    @property
    def drain_summary(self) -> FlowSessionDrain | None:
        return self._drain

    def close(self) -> None:
        if self._closed:
            return
        self._require_live()
        if self._active_artifacts or (
            self._session is not None and self._session.pending_sequences
        ):
            self.abort()
            raise RuntimeError(
                "cannot close shared collective fabric runtime with pending work"
            )
        if self._session is not None:
            self._drain = self._session.close()
        self._closed = True

    def abort(self) -> None:
        self._poisoned = True
        self._active_artifacts.clear()
        self._staged_completions = None
        if self._session is not None:
            self._session.abort()


class SharedPeerPacketRuntime:
    """One persistent physical ``GpuPeerPacketSession`` map shared across engines."""

    authority = SHARED_PEER_PACKET_AUTHORITY

    def __init__(
        self,
        config: PeerPacketConfig,
        placement: PlacementManifest,
        *,
        engine_ranks: Mapping[str, Sequence[int]],
        capture_critical_path: bool = False,
    ) -> None:
        config.validate_placement(placement)
        self.config = config
        self.placement = placement
        profiles = dict(config.profiles)
        self._sessions = {
            domain.domain_id: GpuPeerPacketSession(
                f"shared-peer:{domain.domain_id}",
                profiles[domain.domain_id],
                NvlinkPhysicalBinding(
                    domain,
                    config.credit_return_processing_ps,
                    config.acknowledgement_processing_ps,
                ),
                options=config.options,
                native_switch_library=config.native_switch_library,
                capture_critical_path=capture_critical_path,
            )
            for domain in config.fabric.peer_fabrics
        }
        self._rank_domain = {
            port.gpu_rank: domain.domain_id
            for domain in config.fabric.peer_fabrics
            for port in domain.ports
            if port.gpu_rank is not None
        }
        if not isinstance(engine_ranks, Mapping) or not engine_ranks:
            raise ValueError("engine_ranks must be a nonempty mapping")
        mapped: dict[str, tuple[int, ...]] = {}
        for engine_id, ranks in engine_ranks.items():
            values = tuple(ranks)
            if len(values) < 2 or len(set(values)) != len(values):
                raise ValueError(
                    f"engine {engine_id!r} requires distinct peer GPU ranks"
                )
            if any(rank not in self._rank_domain for rank in values):
                raise ValueError(
                    f"engine {engine_id!r} rank is absent from peer fabric domains"
                )
            mapped[engine_id] = values
        self._engine_ranks = mapped
        self._clock: VirtualClock | None = None
        self._active_phases = 0
        self._staged_phase_completions: list[
            tuple[int, Callable[[PeerPacketPhaseResult], None], PeerPacketPhaseResult]
        ] = []
        self._evidence: tuple[dict, ...] = ()
        self._closed = False
        self._poisoned = False

    def bind_clock(self, clock: VirtualClock) -> None:
        if not isinstance(clock, VirtualClock):
            raise TypeError("clock must be a VirtualClock")
        if self._clock is not None and self._clock is not clock:
            raise ValueError("shared peer-packet runtime is bound to another clock")
        self._require_live()
        self._clock = clock
        for session in self._sessions.values():
            if session.now_ps < clock.now_ps:
                session.advance_to(clock.now_ps)

    def _require_live(self) -> None:
        if self._closed or self._poisoned:
            raise RuntimeError("shared peer-packet runtime is closed or poisoned")

    def validate_engine(self, engine_id: str, tp_ranks: Sequence[int]) -> None:
        self._require_live()
        if engine_id not in self._engine_ranks:
            raise ValueError(
                f"engine {engine_id!r} is missing from SharedPeerPacketRuntime"
            )
        if len(tuple(tp_ranks)) != len(self._engine_ranks[engine_id]):
            raise ValueError(
                f"engine {engine_id!r} rank width disagrees with shared peer bindings"
            )

    def start_phase(
        self,
        *,
        engine_id: str,
        tp_ranks: Sequence[int],
        execution_id: str,
        phase: ClassifiedCommunicationPhase,
        released_at_ps: int,
        on_completed: Callable[[PeerPacketPhaseResult], None],
    ) -> None:
        self._require_live()
        self.validate_engine(engine_id, tp_ranks)
        rank_map = dict(
            zip(tuple(tp_ranks), self._engine_ranks[engine_id], strict=True)
        )
        for session in self._sessions.values():
            if session.now_ps < released_at_ps:
                session.advance_to(released_at_ps)
        endpoint_count = max(self._rank_domain, default=0) + 1
        groups: dict[str, list[NvlinkTransfer]] = {}
        for idx, segment in enumerate(phase.nvlink_segments):
            src = rank_map[segment.source_rank]
            dst = rank_map[segment.destination_rank]
            domain = self._rank_domain.get(src)
            if domain is None or self._rank_domain.get(dst) != domain:
                raise ValueError("mapped peer segment crosses declared peer domains")
            extent_id = f"{engine_id}:{execution_id}:{phase.phase.phase_id}:extent-{idx}"
            groups.setdefault(domain, []).append(
                NvlinkTransfer(
                    extent_id=extent_id,
                    source=src,
                    destination=dst,
                    payload_bytes=segment.payload_bytes,
                    released_at_ps=released_at_ps,
                    topology_endpoint_count=endpoint_count,
                )
            )
        operation_id = phase.phase.operation_id
        if operation_id is None:
            raise ValueError("peer phase lacks an operation_id")
        scoped_exec = f"{engine_id}:{execution_id}"
        for domain, transfers in groups.items():
            self._sessions[domain].validate_phase(
                scoped_exec, operation_id, transfers, ready_at_ps=released_at_ps
            )
        extents: list[GpuPacketExtent] = []
        remaining: set[str] = set()
        self._active_phases += 1
        for domain, transfers in groups.items():
            admitted = self._sessions[domain].admit(
                scoped_exec, operation_id, transfers
            )
            extents.extend(admitted)
            for ext in admitted:
                remaining.add(ext.transfer.extent_id)
        if not remaining:
            self._active_phases -= 1
            on_completed(
                PeerPacketPhaseResult(phase, released_at_ps, released_at_ps, ())
            )
            return

        def _make_cb(ext_id: str, dom: str) -> Callable[[], None]:
            def _cb() -> None:
                remaining.discard(ext_id)
                if not remaining:
                    vis_ps = self._sessions[dom].now_ps
                    self._staged_phase_completions.append(
                        (
                            vis_ps,
                            on_completed,
                            PeerPacketPhaseResult(
                                phase, released_at_ps, vis_ps, tuple(extents)
                            ),
                        )
                    )

            return _cb

        for domain, transfers in groups.items():
            for tr in transfers:
                self._sessions[domain].on_visible(
                    tr.extent_id, _make_cb(tr.extent_id, domain)
                )

    def _next_event_ps(self) -> int | None:
        candidates = []
        for session in self._sessions.values():
            heap = session._engine._events
            if heap:
                candidates.append(heap[0][0])
        return min(candidates) if candidates else None

    def _deliver_staged(self, through_ps: int) -> None:
        if not self._staged_phase_completions:
            return
        pending: list[
            tuple[int, Callable[[PeerPacketPhaseResult], None], PeerPacketPhaseResult]
        ] = []
        ready: list[
            tuple[int, Callable[[PeerPacketPhaseResult], None], PeerPacketPhaseResult]
        ] = []
        for item in self._staged_phase_completions:
            if item[0] <= through_ps:
                ready.append(item)
            else:
                pending.append(item)
        self._staged_phase_completions = pending
        for _, cb, res in ready:
            self._active_phases -= 1
            cb(res)

    def progress(self, *, through_ps: int | None) -> int | None:
        self._require_live()
        if self._clock is None:
            return None
        now_ps = self._clock.now_ps
        self._deliver_staged(now_ps)
        while not self._staged_phase_completions:
            nxt = self._next_event_ps()
            if nxt is None:
                return None
            if through_ps is not None and nxt > through_ps:
                return None
            step_ps = max(nxt, now_ps)
            for session in self._sessions.values():
                if session.now_ps <= step_ps:
                    session.advance_to(step_ps)
            if step_ps <= now_ps and self._staged_phase_completions:
                self._deliver_staged(now_ps)
        earliest_vis = min(item[0] for item in self._staged_phase_completions)
        if through_ps is not None and earliest_vis > through_ps:
            return None
        return max(earliest_vis, now_ps)

    def on_time_reached(self, at_ps: int) -> None:
        self._require_live()
        for session in self._sessions.values():
            if session.now_ps <= at_ps:
                session.advance_to(at_ps)
        self._deliver_staged(at_ps)

    @property
    def domain_sessions(self) -> tuple[GpuPeerPacketSession, ...]:
        return tuple(self._sessions.values())

    @property
    def close_evidence(self) -> tuple[dict, ...]:
        return self._evidence

    def close(self) -> None:
        if self._closed:
            return
        self._require_live()
        if self._active_phases > 0:
            self.abort()
            raise RuntimeError(
                "cannot close shared peer-packet runtime with active phases"
            )
        for session in self._sessions.values():
            if session.extents:
                session.drain()
            snapshots = session.port_snapshots(final=True)
            if any(
                bool(snap.live_extent_tokens or snap.live_attempt_tokens)
                for _, snap in snapshots
            ):
                raise RuntimeError("shared peer-packet port left active extents")
        self._evidence = tuple(
            session._engine._result(tuple(session._engine._transfers)).__dict__
            if session.extents
            else {"domain_id": session.binding.fabric.domain_id, "extents": 0}
            for session in self._sessions.values()
        )
        self._closed = True

    def abort(self) -> None:
        self._poisoned = True
        self._staged_phase_completions.clear()
        self._active_phases = 0
        at_ps = None if self._clock is None else self._clock.now_ps
        for session in self._sessions.values():
            session.abort(at_ps=at_ps)


__all__ = [
    "SHARED_COLLECTIVE_FABRIC_AUTHORITY",
    "SHARED_PEER_PACKET_AUTHORITY",
    "SHARED_REGISTRATION_AUTHORITY",
    "SharedCollectiveFabricRuntime",
    "SharedCollectiveRegistrationAuthority",
    "SharedPeerPacketRuntime",
]
