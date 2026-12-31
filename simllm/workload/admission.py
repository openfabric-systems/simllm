"""Virtual-time request admission and post-arrival server admission control."""

from __future__ import annotations

import enum
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from simllm.core import (
    BookkeepingScope,
    FrameworkRequestArrival,
    OperationCorrelation,
    ProcessingStage,
    RequestBookkeeper,
    StagePhase,
    StageRecord,
    VirtualClock,
    framework_request_arrivals,
)
from simllm.core.admission_control import (
    PS_PER_SECOND,
    AdmissionDecision,
    AdmissionOutcomeRecord,
    AdmissionRejectionReason,
    ServerAdmissionPolicy,
    extract_bookkeeping_prompt_tokens,
)


class AdmissionMode(str, enum.Enum):
    """Whether request creation time gates framework entry."""

    ALL_AT_ONCE = "all-at-once"
    ARRIVAL_GATED = "arrival-gated"


@dataclass
class _IntegerTokenBucket:
    """Exact integer picosecond token bucket without floating-point drift.

    ``tokens_scaled`` tracks available tokens multiplied by ``PS_PER_SECOND``
    (``10**12``). Over ``dt_ps`` picoseconds, ``dt_ps * rate_per_second``
    scaled units replenish up to ``capacity_scaled = burst * PS_PER_SECOND``.
    """

    rate_per_second: int
    burst: int
    tokens_scaled: int
    last_updated_ps: int

    @classmethod
    def create(cls, rate_per_second: int, burst: int, now_ps: int) -> _IntegerTokenBucket:
        cap = burst * PS_PER_SECOND
        return cls(
            rate_per_second=rate_per_second,
            burst=burst,
            tokens_scaled=cap,
            last_updated_ps=now_ps,
        )

    @property
    def capacity_scaled(self) -> int:
        return self.burst * PS_PER_SECOND

    def available_at(self, now_ps: int) -> int:
        if now_ps < self.last_updated_ps:
            raise ValueError("token bucket queried backward in virtual time")
        dt = now_ps - self.last_updated_ps
        return min(
            self.capacity_scaled,
            self.tokens_scaled + dt * self.rate_per_second,
        )

    def earliest_ready_ps(self, now_ps: int, cost_units: int) -> int | None:
        needed_scaled = cost_units * PS_PER_SECOND
        if needed_scaled > self.capacity_scaled:
            return None
        avail = self.available_at(now_ps)
        if avail >= needed_scaled:
            return now_ps
        deficit = needed_scaled - avail
        wait_ps = (deficit + self.rate_per_second - 1) // self.rate_per_second
        return now_ps + wait_ps

    def consume_at(self, now_ps: int, cost_units: int) -> None:
        needed_scaled = cost_units * PS_PER_SECOND
        avail = self.available_at(now_ps)
        if avail < needed_scaled:
            raise RuntimeError("token bucket underflow on consume")
        self.tokens_scaled = avail - needed_scaled
        self.last_updated_ps = now_ps

    def clone(self) -> _IntegerTokenBucket:
        return _IntegerTokenBucket(
            rate_per_second=self.rate_per_second,
            burst=self.burst,
            tokens_scaled=self.tokens_scaled,
            last_updated_ps=self.last_updated_ps,
        )


@dataclass(frozen=True)
class _DeferredCandidate:
    arrival: FrameworkRequestArrival
    policy_entered_at_ps: int
    defer_until_ps: int
    priority: int
    prompt_tokens: int | None
    deadline_ps: int | None


class RequestAdmissionGate:
    """Release bookkeeping-backed requests to a caller-owned engine loop.

    The gate owns no batching decision. ``admit_ready`` calls the supplied
    framework-entry callback in deterministic arrival/policy order. The caller
    then lets its framework scheduler choose the next batch.

    When ``policy`` is ``None`` or ``policy.is_disabled`` is ``True``, the gate
    executes the exact ``CORE-31`` baseline with zero ``ADMISSION_CONTROL``
    records. When ``policy`` is active (requiring ``ARRIVAL_GATED`` mode),
    arrival-eligible requests pass through post-arrival rejection, rate
    limiting, server concurrency caps, and policy deferral before framework
    scheduler entry.
    """

    def __init__(
        self,
        clock: VirtualClock,
        bookkeeper: RequestBookkeeper,
        *,
        mode: AdmissionMode = AdmissionMode.ALL_AT_ONCE,
        policy: ServerAdmissionPolicy | None = None,
    ) -> None:
        if not isinstance(clock, VirtualClock):
            raise TypeError("clock must be a VirtualClock")
        if not isinstance(bookkeeper, RequestBookkeeper):
            raise TypeError("bookkeeper must be a RequestBookkeeper")
        if not isinstance(mode, AdmissionMode):
            try:
                mode = AdmissionMode(mode)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"unsupported admission mode {mode!r}") from exc
        if policy is not None and not isinstance(policy, ServerAdmissionPolicy):
            raise TypeError("policy must be a ServerAdmissionPolicy or None")

        active_policy = policy is not None and not policy.is_disabled
        if active_policy and mode is not AdmissionMode.ARRIVAL_GATED:
            raise ValueError(
                "active ServerAdmissionPolicy requires mode=AdmissionMode.ARRIVAL_GATED"
            )

        snapshot = bookkeeper.snapshot()
        arrivals = framework_request_arrivals(snapshot)
        if mode is AdmissionMode.ARRIVAL_GATED:
            arrivals = tuple(
                sorted(
                    arrivals,
                    key=lambda arrival: (arrival.arrived_at_ps, arrival.sequence),
                )
            )

        prompt_tokens_map: dict[str, int] = {}
        if active_policy and policy is not None:
            prompt_tokens_map.update(extract_bookkeeping_prompt_tokens(snapshot))
            if policy.prompt_tokens_by_request is not None:
                prompt_tokens_map.update(policy.prompt_tokens_by_request)
            if policy.requires_prompt_tokens:
                missing = [
                    a.request_id
                    for a in arrivals
                    if a.request_id not in prompt_tokens_map
                ]
                if missing:
                    raise ValueError(
                        "ServerAdmissionPolicy requires prompt_tokens for every "
                        f"request, missing: {missing}"
                    )

        self.clock = clock
        self.bookkeeper = bookkeeper
        self.mode = mode
        self.policy = policy
        self._active_policy = active_policy
        self._prompt_tokens = prompt_tokens_map
        self._pending = list(arrivals)
        self._deferred: list[_DeferredCandidate] = []
        self._admitted: list[FrameworkRequestArrival] = []
        self._rejected: list[FrameworkRequestArrival] = []
        self._outcomes: list[AdmissionOutcomeRecord] = []
        self._in_flight_ids: set[str] = set()
        self._completed_ids: set[str] = set()

        init_ps = (
            min((a.arrived_at_ps for a in arrivals), default=clock.now_ps)
            if clock.now_ps == 0
            else clock.now_ps
        )
        init_ps = min(init_ps, clock.now_ps)
        self._req_bucket: _IntegerTokenBucket | None = (
            _IntegerTokenBucket.create(
                policy.request_rate_limit.rate_requests_per_second,
                policy.request_rate_limit.burst_requests,
                init_ps,
            )
            if (active_policy and policy is not None and policy.request_rate_limit is not None)
            else None
        )
        self._tok_bucket: _IntegerTokenBucket | None = (
            _IntegerTokenBucket.create(
                policy.token_rate_limit.rate_tokens_per_second,
                policy.token_rate_limit.burst_tokens,
                init_ps,
            )
            if (active_policy and policy is not None and policy.token_rate_limit is not None)
            else None
        )

    @property
    def has_pending(self) -> bool:
        return bool(self._pending) or bool(self._deferred)

    @property
    def pending_request_ids(self) -> tuple[str, ...]:
        return tuple(a.request_id for a in self._pending) + tuple(
            d.arrival.request_id for d in self._deferred
        )

    @property
    def deferred_request_ids(self) -> tuple[str, ...]:
        return tuple(d.arrival.request_id for d in self._deferred)

    @property
    def admitted_request_ids(self) -> tuple[str, ...]:
        return tuple(arrival.request_id for arrival in self._admitted)

    @property
    def rejected_request_ids(self) -> tuple[str, ...]:
        return tuple(arrival.request_id for arrival in self._rejected)

    @property
    def in_flight_request_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._in_flight_ids))

    @property
    def in_flight_count(self) -> int:
        return len(self._in_flight_ids)

    @property
    def outcomes(self) -> tuple[AdmissionOutcomeRecord, ...]:
        return tuple(self._outcomes)

    @property
    def next_arrival_ps(self) -> int | None:
        if not self._pending:
            return None
        if self.mode is AdmissionMode.ALL_AT_ONCE:
            return self.clock.now_ps
        return self._pending[0].arrived_at_ps

    @property
    def next_event_ps(self) -> int | None:
        """Earliest future virtual timestamp where an external arrival, policy
        release, or policy timeout can fire (ignoring concurrency-blocked slots
        while the server concurrency cap is saturated)."""

        if not self._active_policy:
            return self.next_arrival_ps
        now_ps = self.clock.now_ps
        candidates: list[int] = []
        if self._pending:
            candidates.append(max(now_ps, self._pending[0].arrived_at_ps))
        assert self.policy is not None
        cap_saturated = (
            self.policy.max_in_flight_requests is not None
            and len(self._in_flight_ids) >= self.policy.max_in_flight_requests
        )
        for item in self._deferred:
            if item.deadline_ps is not None:
                candidates.append(max(now_ps, item.deadline_ps))
            if not cap_saturated:
                rel_ps = self._earliest_candidate_release_ps(item, now_ps)
                if rel_ps is not None:
                    candidates.append(max(now_ps, rel_ps))
        return min(candidates) if candidates else None

    def complete_requests(self, request_ids: Iterable[str]) -> None:
        """Release server concurrency slots for finished admitted requests."""

        ids = list(request_ids)
        if len(ids) != len(set(ids)):
            raise ValueError("complete_requests received duplicate request IDs")
        admitted_set = {a.request_id for a in self._admitted}
        for req_id in ids:
            if not isinstance(req_id, str) or not req_id.strip():
                raise ValueError("request_id must be a nonblank string")
            if req_id in self._completed_ids:
                raise ValueError(f"request {req_id!r} completed more than once")
            if req_id not in admitted_set or req_id not in self._in_flight_ids:
                raise ValueError(
                    f"cannot complete non-in-flight request {req_id!r}"
                )
        for req_id in ids:
            self._in_flight_ids.remove(req_id)
            self._completed_ids.add(req_id)

    def _arrival_ready_prefix(self) -> tuple[FrameworkRequestArrival, ...]:
        if self.mode is AdmissionMode.ALL_AT_ONCE:
            return tuple(self._pending)
        count = 0
        for arrival in self._pending:
            if arrival.arrived_at_ps > self.clock.now_ps:
                break
            count += 1
        return tuple(self._pending[:count])

    def _earliest_candidate_release_ps(
        self,
        item: _DeferredCandidate,
        now_ps: int,
        *,
        req_bucket: _IntegerTokenBucket | None = None,
        tok_bucket: _IntegerTokenBucket | None = None,
    ) -> int | None:
        rb = self._req_bucket if req_bucket is None else req_bucket
        tb = self._tok_bucket if tok_bucket is None else tok_bucket
        ready_ps = max(now_ps, item.defer_until_ps)
        if rb is not None:
            r_ps = rb.earliest_ready_ps(now_ps, 1)
            if r_ps is None:
                return None
            ready_ps = max(ready_ps, r_ps)
        if tb is not None:
            assert item.prompt_tokens is not None
            t_ps = tb.earliest_ready_ps(now_ps, item.prompt_tokens)
            if t_ps is None:
                return None
            ready_ps = max(ready_ps, t_ps)
        return ready_ps

    def _is_candidate_admissible_now(
        self,
        item: _DeferredCandidate,
        now_ps: int,
        in_flight_count: int,
        req_bucket: _IntegerTokenBucket | None,
        tok_bucket: _IntegerTokenBucket | None,
    ) -> bool:
        assert self.policy is not None
        if (
            self.policy.max_in_flight_requests is not None
            and in_flight_count >= self.policy.max_in_flight_requests
        ):
            return False
        rel_ps = self._earliest_candidate_release_ps(
            item,
            now_ps,
            req_bucket=req_bucket,
            tok_bucket=tok_bucket,
        )
        return rel_ps is not None and rel_ps <= now_ps

    def _has_actionable_policy_work_now(self) -> bool:
        if self._arrival_ready_prefix():
            return True
        now_ps = self.clock.now_ps
        for item in self._deferred:
            if self._is_candidate_admissible_now(
                item,
                now_ps,
                len(self._in_flight_ids),
                self._req_bucket,
                self._tok_bucket,
            ):
                return True
            if item.deadline_ps is not None and now_ps >= item.deadline_ps:
                return True
        return False

    def ready(self) -> tuple[FrameworkRequestArrival, ...]:
        """Return the next releasable prefix without changing gate state."""

        if not self._active_policy:
            return self._arrival_ready_prefix()

        assert self.policy is not None
        now_ps = self.clock.now_ps
        sim_deferred = list(self._deferred)
        sim_in_flight = len(self._in_flight_ids)
        sim_req_b = None if self._req_bucket is None else self._req_bucket.clone()
        sim_tok_b = None if self._tok_bucket is None else self._tok_bucket.clone()
        releasable: list[FrameworkRequestArrival] = []

        def drain_deferred() -> None:
            nonlocal sim_in_flight
            while True:
                # Retire any timed-out candidates that are not admissible right now.
                kept: list[_DeferredCandidate] = []
                for cand in sim_deferred:
                    admissible = self._is_candidate_admissible_now(
                        cand, now_ps, sim_in_flight, sim_req_b, sim_tok_b
                    )
                    if (
                        not admissible
                        and cand.deadline_ps is not None
                        and now_ps >= cand.deadline_ps
                    ):
                        continue
                    kept.append(cand)
                sim_deferred[:] = kept

                ordered = sorted(
                    enumerate(sim_deferred),
                    key=lambda pair: (
                        pair[1].priority,
                        pair[1].policy_entered_at_ps,
                        pair[1].arrival.sequence,
                    ),
                )
                picked_idx: int | None = None
                for idx, cand in ordered:
                    if self._is_candidate_admissible_now(
                        cand, now_ps, sim_in_flight, sim_req_b, sim_tok_b
                    ):
                        picked_idx = idx
                        break
                if picked_idx is None:
                    break
                chosen = sim_deferred.pop(picked_idx)
                if sim_req_b is not None:
                    sim_req_b.consume_at(now_ps, 1)
                if sim_tok_b is not None:
                    assert chosen.prompt_tokens is not None
                    sim_tok_b.consume_at(now_ps, chosen.prompt_tokens)
                sim_in_flight += 1
                releasable.append(chosen.arrival)

        drain_deferred()
        ready_arrivals = self._arrival_ready_prefix()
        if self.policy.priority_key is not None and ready_arrivals:
            staged_batch: list[_DeferredCandidate] = []
            for arrival in ready_arrivals:
                cand_or_rej = self._build_candidate_or_immediate_rejection(
                    arrival, now_ps
                )
                if isinstance(cand_or_rej, AdmissionRejectionReason):
                    continue
                staged_batch.append(cand_or_rej)
            sim_deferred.extend(staged_batch)
            drain_deferred()
            if (
                self.policy.max_deferred_requests is not None
                and len(sim_deferred) > self.policy.max_deferred_requests
            ):
                del sim_deferred[self.policy.max_deferred_requests :]
            return tuple(releasable)

        for arrival in ready_arrivals:
            cand_or_rej = self._build_candidate_or_immediate_rejection(
                arrival, now_ps
            )
            if isinstance(cand_or_rej, AdmissionRejectionReason):
                continue
            cand = cand_or_rej
            can_bypass_queue = (
                not sim_deferred
                and self._is_candidate_admissible_now(
                    cand, now_ps, sim_in_flight, sim_req_b, sim_tok_b
                )
            )
            if can_bypass_queue:
                if sim_req_b is not None:
                    sim_req_b.consume_at(now_ps, 1)
                if sim_tok_b is not None:
                    assert cand.prompt_tokens is not None
                    sim_tok_b.consume_at(now_ps, cand.prompt_tokens)
                sim_in_flight += 1
                releasable.append(arrival)
            else:
                if (
                    self.policy.max_deferred_requests is not None
                    and len(sim_deferred) >= self.policy.max_deferred_requests
                ):
                    continue
                if (
                    cand.deadline_ps is not None
                    and now_ps >= cand.deadline_ps
                ):
                    continue
                sim_deferred.append(cand)
                drain_deferred()
        return tuple(releasable)

    def _build_candidate_or_immediate_rejection(
        self,
        arrival: FrameworkRequestArrival,
        now_ps: int,
    ) -> _DeferredCandidate | AdmissionRejectionReason:
        assert self.policy is not None
        p_tok = self._prompt_tokens.get(arrival.request_id)
        if (
            self.policy.max_prompt_tokens is not None
            and p_tok is not None
            and p_tok > self.policy.max_prompt_tokens
        ):
            return AdmissionRejectionReason.PROMPT_LIMIT_EXCEEDED
        if (
            self.policy.token_rate_limit is not None
            and p_tok is not None
            and p_tok > self.policy.token_rate_limit.burst_tokens
        ):
            return AdmissionRejectionReason.RATE_BURST_EXCEEDED
        if self.policy.reject_predicate is not None and bool(
            self.policy.reject_predicate(arrival, now_ps)
        ):
            return AdmissionRejectionReason.POLICY_PREDICATE_REJECTED

        defer_ps = now_ps + self.policy.min_deferral_ps
        if self.policy.defer_until_fn is not None:
            custom_defer = self.policy.defer_until_fn(arrival, now_ps)
            if isinstance(custom_defer, bool) or type(custom_defer) is not int:
                raise TypeError("defer_until_fn must return an integer picosecond timestamp")
            if custom_defer < now_ps:
                raise ValueError(
                    f"defer_until_fn returned {custom_defer} ps before policy entry {now_ps} ps"
                )
            defer_ps = max(defer_ps, custom_defer)
        prio = 0
        if self.policy.priority_key is not None:
            prio = self.policy.priority_key(arrival)
            if isinstance(prio, bool) or type(prio) is not int:
                raise TypeError("priority_key must return an integer")
        deadline_ps = (
            None
            if self.policy.max_policy_wait_ps is None
            else now_ps + self.policy.max_policy_wait_ps
        )
        return _DeferredCandidate(
            arrival=arrival,
            policy_entered_at_ps=now_ps,
            defer_until_ps=defer_ps,
            priority=prio,
            prompt_tokens=p_tok,
            deadline_ps=deadline_ps,
        )

    def advance_to_next_arrival(self) -> int:
        """Advance an idle gated loop to its next external arrival or policy event."""

        if self.mode is AdmissionMode.ALL_AT_ONCE:
            raise RuntimeError("all-at-once admission has no future arrival gate")
        if self._active_policy:
            return self.advance_to_next_event()
        if not self._pending:
            raise IndexError("admission gate has no pending requests")
        if self.ready():
            raise RuntimeError("admit ready requests before advancing the clock")
        self.clock.advance_to(self._pending[0].arrived_at_ps)
        return self.clock.now_ps

    def advance_to_next_event(self) -> int:
        """Advance an idle gated loop to the earliest future arrival, rate release, or timeout."""

        if self.mode is AdmissionMode.ALL_AT_ONCE:
            raise RuntimeError("all-at-once admission has no future arrival gate")
        if not self.has_pending:
            raise IndexError("admission gate has no pending requests")
        if not self._active_policy:
            return self.advance_to_next_arrival()
        if self._has_actionable_policy_work_now():
            raise RuntimeError("admit ready requests before advancing the clock")
        nxt = self.next_event_ps
        if nxt is None:
            raise RuntimeError(
                "deferred requests are blocked on in-flight concurrency slots; "
                "complete in-flight requests before advancing an idle clock"
            )
        self.clock.advance_to(nxt)
        return self.clock.now_ps

    def _append_stage(
        self,
        arrival: FrameworkRequestArrival,
        stage: ProcessingStage,
        phase: StagePhase,
        timestamp_ps: int,
    ) -> None:
        self.bookkeeper.append(
            StageRecord(
                stage=stage,
                phase=phase,
                timestamp_ps=timestamp_ps,
                scope=BookkeepingScope(
                    correlation=self._request_correlation(arrival)
                ),
                object_refs=(arrival.request_ref,),
            )
        )

    def _record_rejection(
        self,
        arrival: FrameworkRequestArrival,
        policy_entered_at_ps: int,
        decided_at_ps: int,
        reason: AdmissionRejectionReason,
    ) -> None:
        self._append_stage(
            arrival,
            ProcessingStage.ADMISSION_CONTROL,
            StagePhase.REJECTED,
            decided_at_ps,
        )
        self._rejected.append(arrival)
        self._outcomes.append(
            AdmissionOutcomeRecord(
                request_id=arrival.request_id,
                arrived_at_ps=arrival.arrived_at_ps,
                policy_entered_at_ps=policy_entered_at_ps,
                decided_at_ps=decided_at_ps,
                decision=AdmissionDecision.REJECTED,
                rejection_reason=reason,
                prompt_tokens=self._prompt_tokens.get(arrival.request_id),
            )
        )

    def _commit_policy_handoff(
        self,
        cand: _DeferredCandidate,
        now_ps: int,
        add_request: Callable[[FrameworkRequestArrival], object],
        *,
        prepend_stage_entered: bool = False,
    ) -> None:
        # Call add_request BEFORE mutating token buckets, slots, or bookkeeping so
        # callback exceptions leave all state transactionally untouched (R6 / G6).
        add_request(cand.arrival)
        if prepend_stage_entered:
            self._append_stage(
                cand.arrival,
                ProcessingStage.ADMISSION_CONTROL,
                StagePhase.ENTERED,
                cand.policy_entered_at_ps,
            )
        if self._req_bucket is not None:
            self._req_bucket.consume_at(now_ps, 1)
        if self._tok_bucket is not None:
            assert cand.prompt_tokens is not None
            self._tok_bucket.consume_at(now_ps, cand.prompt_tokens)
        self._append_stage(
            cand.arrival,
            ProcessingStage.ADMISSION_CONTROL,
            StagePhase.COMPLETED,
            now_ps,
        )
        self._append_stage(
            cand.arrival,
            ProcessingStage.SCHEDULER,
            StagePhase.ENTERED,
            now_ps,
        )
        self._in_flight_ids.add(cand.arrival.request_id)
        self._admitted.append(cand.arrival)
        self._outcomes.append(
            AdmissionOutcomeRecord(
                request_id=cand.arrival.request_id,
                arrived_at_ps=cand.arrival.arrived_at_ps,
                policy_entered_at_ps=cand.policy_entered_at_ps,
                decided_at_ps=now_ps,
                decision=AdmissionDecision.ADMITTED,
                rejection_reason=None,
                prompt_tokens=cand.prompt_tokens,
            )
        )

    def _drain_live_deferred(
        self,
        now_ps: int,
        add_request: Callable[[FrameworkRequestArrival], object],
        admitted_out: list[FrameworkRequestArrival],
    ) -> None:
        while True:
            # First retire any timed-out deferred items that are not admissible at now_ps.
            idx = 0
            while idx < len(self._deferred):
                cand = self._deferred[idx]
                admissible = self._is_candidate_admissible_now(
                    cand,
                    now_ps,
                    len(self._in_flight_ids),
                    self._req_bucket,
                    self._tok_bucket,
                )
                if (
                    not admissible
                    and cand.deadline_ps is not None
                    and now_ps >= cand.deadline_ps
                ):
                    self._deferred.pop(idx)
                    self._record_rejection(
                        cand.arrival,
                        cand.policy_entered_at_ps,
                        now_ps,
                        AdmissionRejectionReason.POLICY_WAIT_TIMEOUT,
                    )
                else:
                    idx += 1

            ordered = sorted(
                enumerate(self._deferred),
                key=lambda pair: (
                    pair[1].priority,
                    pair[1].policy_entered_at_ps,
                    pair[1].arrival.sequence,
                ),
            )
            picked_idx: int | None = None
            for cand_idx, cand in ordered:
                if self._is_candidate_admissible_now(
                    cand,
                    now_ps,
                    len(self._in_flight_ids),
                    self._req_bucket,
                    self._tok_bucket,
                ):
                    picked_idx = cand_idx
                    break
            if picked_idx is None:
                break
            chosen = self._deferred[picked_idx]
            self._commit_policy_handoff(chosen, now_ps, add_request)
            self._deferred.pop(picked_idx)
            admitted_out.append(chosen.arrival)

    def admit_ready(
        self,
        add_request: Callable[[FrameworkRequestArrival], object],
    ) -> tuple[FrameworkRequestArrival, ...]:
        """Call ``add_request`` for the ready prefix and commit each handoff."""

        if not callable(add_request):
            raise TypeError("add_request must be callable")

        if not self._active_policy:
            ready = self._arrival_ready_prefix()
            admitted: list[FrameworkRequestArrival] = []
            for arrival in ready:
                add_request(arrival)
                if self.mode is AdmissionMode.ARRIVAL_GATED:
                    self._append_stage(
                        arrival,
                        ProcessingStage.SCHEDULER,
                        StagePhase.ENTERED,
                        self.clock.now_ps,
                    )
                popped = self._pending.pop(0)
                if popped is not arrival:
                    raise RuntimeError("admission pending order changed unexpectedly")
                self._admitted.append(arrival)
                admitted.append(arrival)
            return tuple(admitted)

        assert self.policy is not None
        now_ps = self.clock.now_ps
        admitted_active: list[FrameworkRequestArrival] = []
        self._drain_live_deferred(now_ps, add_request, admitted_active)

        if self.policy.priority_key is not None:
            newly_entered: list[_DeferredCandidate] = []
            while self._pending and self._pending[0].arrived_at_ps <= now_ps:
                arrival = self._pending[0]
                cand_or_rej = self._build_candidate_or_immediate_rejection(
                    arrival, now_ps
                )
                self._pending.pop(0)
                self._append_stage(
                    arrival,
                    ProcessingStage.ADMISSION_CONTROL,
                    StagePhase.ENTERED,
                    now_ps,
                )
                if isinstance(cand_or_rej, AdmissionRejectionReason):
                    self._record_rejection(arrival, now_ps, now_ps, cand_or_rej)
                    continue
                newly_entered.append(cand_or_rej)
            if newly_entered:
                self._deferred.extend(newly_entered)
                self._drain_live_deferred(now_ps, add_request, admitted_active)
                if (
                    self.policy.max_deferred_requests is not None
                    and len(self._deferred) > self.policy.max_deferred_requests
                ):
                    overflow = self._deferred[self.policy.max_deferred_requests :]
                    del self._deferred[self.policy.max_deferred_requests :]
                    for dropped in overflow:
                        self._record_rejection(
                            dropped.arrival,
                            dropped.policy_entered_at_ps,
                            now_ps,
                            AdmissionRejectionReason.DEFERRAL_QUEUE_FULL,
                        )
            return tuple(admitted_active)

        while self._pending and self._pending[0].arrived_at_ps <= now_ps:
            arrival = self._pending[0]
            cand_or_rej = self._build_candidate_or_immediate_rejection(
                arrival, now_ps
            )
            if isinstance(cand_or_rej, AdmissionRejectionReason):
                self._pending.pop(0)
                self._append_stage(
                    arrival,
                    ProcessingStage.ADMISSION_CONTROL,
                    StagePhase.ENTERED,
                    now_ps,
                )
                self._record_rejection(arrival, now_ps, now_ps, cand_or_rej)
                continue

            cand = cand_or_rej
            can_admit_direct = (
                not self._deferred
                and self._is_candidate_admissible_now(
                    cand,
                    now_ps,
                    len(self._in_flight_ids),
                    self._req_bucket,
                    self._tok_bucket,
                )
            )
            if can_admit_direct:
                self._commit_policy_handoff(
                    cand,
                    now_ps,
                    add_request,
                    prepend_stage_entered=True,
                )
                self._pending.pop(0)
                admitted_active.append(arrival)
                continue

            self._pending.pop(0)
            self._append_stage(
                arrival,
                ProcessingStage.ADMISSION_CONTROL,
                StagePhase.ENTERED,
                now_ps,
            )
            if (
                self.policy.max_deferred_requests is not None
                and len(self._deferred) >= self.policy.max_deferred_requests
            ):
                self._record_rejection(
                    arrival,
                    now_ps,
                    now_ps,
                    AdmissionRejectionReason.DEFERRAL_QUEUE_FULL,
                )
                continue
            if cand.deadline_ps is not None and now_ps >= cand.deadline_ps:
                self._record_rejection(
                    arrival,
                    now_ps,
                    now_ps,
                    AdmissionRejectionReason.POLICY_WAIT_TIMEOUT,
                )
                continue
            self._deferred.append(cand)
            self._drain_live_deferred(now_ps, add_request, admitted_active)

        return tuple(admitted_active)

    @staticmethod
    def _request_correlation(
        arrival: FrameworkRequestArrival,
    ) -> OperationCorrelation:
        return OperationCorrelation(request_ids=(arrival.request_id,))


__all__ = ["AdmissionMode", "RequestAdmissionGate"]
