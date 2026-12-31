"""Server-mode virtual-time ingress coordinator without wall-clock sleeps (WORK-4)."""

from __future__ import annotations

import enum
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from simllm.core import (
    BookkeepingLedger,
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
from simllm.workload.admission import AdmissionMode, RequestAdmissionGate

SERVER_INGRESS_COORDINATOR_AUTHORITY = "simllm-server-ingress-coordinator-v1"


def _require_nonneg_int(name: str, value: object) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


class ServerIngressMode(str, enum.Enum):
    """Explicit server ingress coordination modes."""

    UNGATED_SERVER = "ungated-server"
    IN_PROCESS_GATE = "in-process-gate"
    SIMULATED_SERVER = "simulated-server"


@dataclass(frozen=True)
class IngressQueueBreakdown:
    """Separate coordinator vs framework-scheduler queue attribution (WORK-4)."""

    request_id: str
    arrived_at_ps: int
    ingress_started_at_ps: int
    ingress_completed_at_ps: int
    dispatch_eligible_at_ps: int
    scheduler_entered_at_ps: int | None
    first_scheduled_at_ps: int | None
    ingress_backlog_wait_ps: int
    ingress_service_ps: int
    quantum_align_ps: int
    policy_or_poll_hold_ps: int
    coordinator_queue_ps: int
    framework_scheduler_queue_ps: int | None


@dataclass(frozen=True)
class _PlannedIngressItem:
    arrival: FrameworkRequestArrival
    ingress_started_at_ps: int
    ingress_completed_at_ps: int
    dispatch_eligible_at_ps: int


class ServerIngressCoordinator:
    """Map external request injection to simulated virtual time without wall sleeps.

    ``UNGATED_SERVER`` and ``IN_PROCESS_GATE`` are explicit identity modes that
    preserve ``RequestAdmissionGate`` ``ALL_AT_ONCE`` and ``ARRIVAL_GATED``
    baselines byte for byte. ``SIMULATED_SERVER`` models virtual ingress
    serialization, dispatch-quantum alignment, and optional in-flight admission
    caps before ``add_request``, keeping the framework scheduler as the sole
    batching authority and measuring ``coordinator_queue_ps`` separately from
    ``framework_scheduler_queue_ps``.
    """

    def __init__(
        self,
        clock: VirtualClock,
        bookkeeper: RequestBookkeeper,
        *,
        mode: ServerIngressMode = ServerIngressMode.SIMULATED_SERVER,
        per_request_ingress_service_ps: int = 0,
        dispatch_quantum_ps: int = 0,
        max_in_flight_requests: int | None = None,
        policy: Any = None,
        use_wall_clock_sleep: bool = False,
    ) -> None:
        if not isinstance(clock, VirtualClock):
            raise TypeError("clock must be a VirtualClock")
        if not isinstance(bookkeeper, RequestBookkeeper):
            raise TypeError("bookkeeper must be a RequestBookkeeper")
        if not isinstance(mode, ServerIngressMode):
            try:
                mode = ServerIngressMode(mode)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"unsupported server ingress mode {mode!r}"
                ) from exc
        if type(use_wall_clock_sleep) is not bool:
            raise TypeError("use_wall_clock_sleep must be a bool")
        if use_wall_clock_sleep:
            raise ValueError(
                "wall-clock sleeps are forbidden as model time in ServerIngressCoordinator"
            )

        svc_ps = _require_nonneg_int(
            "per_request_ingress_service_ps", per_request_ingress_service_ps
        )
        quant_ps = _require_nonneg_int(
            "dispatch_quantum_ps", dispatch_quantum_ps
        )
        if max_in_flight_requests is not None:
            if isinstance(max_in_flight_requests, bool) or type(
                max_in_flight_requests
            ) is not int:
                raise TypeError("max_in_flight_requests must be an integer or None")
            if max_in_flight_requests <= 0:
                raise ValueError("max_in_flight_requests must be positive")

        if mode in (
            ServerIngressMode.UNGATED_SERVER,
            ServerIngressMode.IN_PROCESS_GATE,
        ) and (svc_ps != 0 or quant_ps != 0 or max_in_flight_requests is not None):
            raise ValueError(
                f"identity mode {mode.value!r} cannot configure simulated ingress "
                "service, quantum, or max_in_flight_requests"
            )
        if mode is ServerIngressMode.UNGATED_SERVER and policy is not None:
            is_dis = getattr(policy, "is_disabled", False)
            if not is_dis:
                raise ValueError(
                    "ungated-server identity mode cannot enable ServerAdmissionPolicy"
                )

        self.clock = clock
        self.bookkeeper = bookkeeper
        self.mode = mode
        self.per_request_ingress_service_ps = svc_ps
        self.dispatch_quantum_ps = quant_ps

        effective_cap = max_in_flight_requests
        if policy is not None:
            pol_cap = getattr(policy, "max_in_flight_requests", None)
            if pol_cap is not None:
                effective_cap = (
                    pol_cap
                    if effective_cap is None
                    else min(effective_cap, pol_cap)
                )
        self.max_in_flight_requests = effective_cap
        self.policy = policy

        self._delegate_gate: RequestAdmissionGate | None = None
        self._planned: list[_PlannedIngressItem] = []
        self._all_planned_by_id: dict[str, _PlannedIngressItem] = {}
        self._admitted: list[FrameworkRequestArrival] = []
        self._admitted_at_ps: dict[str, int] = {}
        self._in_flight_ids: set[str] = set()
        self._completed_ids: set[str] = set()

        if mode is ServerIngressMode.UNGATED_SERVER:
            self._delegate_gate = RequestAdmissionGate(
                clock, bookkeeper, mode=AdmissionMode.ALL_AT_ONCE
            )
        elif mode is ServerIngressMode.IN_PROCESS_GATE:
            kwargs: dict[str, Any] = {"mode": AdmissionMode.ARRIVAL_GATED}
            if policy is not None:
                kwargs["policy"] = policy
            self._delegate_gate = RequestAdmissionGate(
                clock, bookkeeper, **kwargs
            )
        else:
            arrivals = sorted(
                framework_request_arrivals(bookkeeper.snapshot()),
                key=lambda a: (a.arrived_at_ps, a.sequence),
            )
            cursor_ps = 0
            for arrival in arrivals:
                start_ps = max(arrival.arrived_at_ps, cursor_ps)
                done_ps = start_ps + svc_ps
                cursor_ps = done_ps
                if quant_ps > 0:
                    elig_ps = ((done_ps + quant_ps - 1) // quant_ps) * quant_ps
                else:
                    elig_ps = done_ps
                item = _PlannedIngressItem(
                    arrival=arrival,
                    ingress_started_at_ps=start_ps,
                    ingress_completed_at_ps=done_ps,
                    dispatch_eligible_at_ps=elig_ps,
                )
                self._planned.append(item)
                self._all_planned_by_id[arrival.request_id] = item

    @property
    def has_pending(self) -> bool:
        if self._delegate_gate is not None:
            return self._delegate_gate.has_pending
        return bool(self._planned)

    @property
    def pending_request_ids(self) -> tuple[str, ...]:
        if self._delegate_gate is not None:
            return self._delegate_gate.pending_request_ids
        return tuple(p.arrival.request_id for p in self._planned)

    @property
    def admitted_request_ids(self) -> tuple[str, ...]:
        if self._delegate_gate is not None:
            return self._delegate_gate.admitted_request_ids
        return tuple(a.request_id for a in self._admitted)

    @property
    def in_flight_count(self) -> int:
        if self._delegate_gate is not None:
            return int(getattr(self._delegate_gate, "in_flight_count", 0))
        return len(self._in_flight_ids)

    @property
    def next_event_ps(self) -> int | None:
        if self._delegate_gate is not None:
            if hasattr(self._delegate_gate, "next_event_ps"):
                return self._delegate_gate.next_event_ps
            return self._delegate_gate.next_arrival_ps
        if not self._planned:
            return None
        if (
            self.max_in_flight_requests is not None
            and len(self._in_flight_ids) >= self.max_in_flight_requests
        ):
            return None
        return max(self.clock.now_ps, self._planned[0].dispatch_eligible_at_ps)

    def ready(self) -> tuple[FrameworkRequestArrival, ...]:
        if self._delegate_gate is not None:
            return self._delegate_gate.ready()
        now_ps = self.clock.now_ps
        rem_slots = (
            None
            if self.max_in_flight_requests is None
            else max(0, self.max_in_flight_requests - len(self._in_flight_ids))
        )
        out: list[FrameworkRequestArrival] = []
        for item in self._planned:
            if item.dispatch_eligible_at_ps > now_ps:
                break
            if rem_slots is not None and len(out) >= rem_slots:
                break
            out.append(item.arrival)
        return tuple(out)

    def complete_requests(self, request_ids: Iterable[str]) -> None:
        if self._delegate_gate is not None:
            if hasattr(self._delegate_gate, "complete_requests"):
                self._delegate_gate.complete_requests(request_ids)
            return
        ids = list(request_ids)
        if len(ids) != len(set(ids)):
            raise ValueError("complete_requests received duplicate request IDs")
        for req_id in ids:
            if req_id in self._completed_ids:
                raise ValueError(f"request {req_id!r} completed more than once")
            if req_id not in self._in_flight_ids:
                raise ValueError(f"request {req_id!r} is not currently in flight")
        for req_id in ids:
            self._in_flight_ids.remove(req_id)
            self._completed_ids.add(req_id)

    def advance_to_next_event(self) -> int:
        if self._delegate_gate is not None:
            if hasattr(self._delegate_gate, "advance_to_next_event"):
                return self._delegate_gate.advance_to_next_event()
            return self._delegate_gate.advance_to_next_arrival()
        if not self._planned:
            raise IndexError("server ingress coordinator has no pending requests")
        if self.ready():
            raise RuntimeError("admit ready requests before advancing the clock")
        nxt = self.next_event_ps
        if nxt is None:
            raise RuntimeError(
                "pending ingress requests are blocked on in-flight concurrency cap"
            )
        self.clock.advance_to(nxt)
        return self.clock.now_ps

    def admit_ready(
        self,
        add_request: Callable[[FrameworkRequestArrival], object],
    ) -> tuple[FrameworkRequestArrival, ...]:
        if not callable(add_request):
            raise TypeError("add_request must be callable")
        if self._delegate_gate is not None:
            admitted = self._delegate_gate.admit_ready(add_request)
            now_ps = self.clock.now_ps
            for arr in admitted:
                self._admitted_at_ps.setdefault(arr.request_id, now_ps)
            return admitted

        now_ps = self.clock.now_ps
        admitted_out: list[FrameworkRequestArrival] = []
        while self._planned:
            if (
                self.max_in_flight_requests is not None
                and len(self._in_flight_ids) >= self.max_in_flight_requests
            ):
                break
            head = self._planned[0]
            if head.dispatch_eligible_at_ps > now_ps:
                break
            # Transactional: invoke add_request before mutating state or ledger.
            add_request(head.arrival)
            self.bookkeeper.append(
                StageRecord(
                    stage=ProcessingStage.SCHEDULER,
                    phase=StagePhase.ENTERED,
                    timestamp_ps=now_ps,
                    scope=BookkeepingScope(
                        correlation=OperationCorrelation(
                            request_ids=(head.arrival.request_id,)
                        )
                    ),
                    object_refs=(head.arrival.request_ref,),
                )
            )
            self._planned.pop(0)
            self._admitted.append(head.arrival)
            self._admitted_at_ps[head.arrival.request_id] = now_ps
            self._in_flight_ids.add(head.arrival.request_id)
            admitted_out.append(head.arrival)
        return tuple(admitted_out)

    def project_queue_breakdowns(
        self,
        first_scheduled_at_ps: Mapping[str, int] | None = None,
        *,
        ledger: BookkeepingLedger | None = None,
    ) -> tuple[IngressQueueBreakdown, ...]:
        """Project coordinator queue contribution separately from framework scheduler queue."""

        snap = self.bookkeeper.snapshot() if ledger is None else ledger
        arrivals = framework_request_arrivals(snap)
        first_map = dict(first_scheduled_at_ps or {})
        sched_entered: dict[str, int] = dict(self._admitted_at_ps)
        for entry in snap.entries:
            fact = entry.fact
            if (
                isinstance(fact, StageRecord)
                and fact.stage is ProcessingStage.SCHEDULER
                and fact.phase is StagePhase.ENTERED
                and len(fact.scope.correlation.request_ids) == 1
            ):
                sched_entered[fact.scope.correlation.request_ids[0]] = (
                    fact.timestamp_ps
                )

        rows: list[IngressQueueBreakdown] = []
        for arr in arrivals:
            rid = arr.request_id
            f_sched = first_map.get(rid)
            if self.mode is not ServerIngressMode.SIMULATED_SERVER:
                s_ent = sched_entered.get(rid, arr.arrived_at_ps)
                coord_q = s_ent - arr.arrived_at_ps
                fw_q = None if f_sched is None else (f_sched - s_ent)
                rows.append(
                    IngressQueueBreakdown(
                        request_id=rid,
                        arrived_at_ps=arr.arrived_at_ps,
                        ingress_started_at_ps=arr.arrived_at_ps,
                        ingress_completed_at_ps=arr.arrived_at_ps,
                        dispatch_eligible_at_ps=arr.arrived_at_ps,
                        scheduler_entered_at_ps=(
                            s_ent if rid in sched_entered else None
                        ),
                        first_scheduled_at_ps=f_sched,
                        ingress_backlog_wait_ps=0,
                        ingress_service_ps=0,
                        quantum_align_ps=0,
                        policy_or_poll_hold_ps=coord_q,
                        coordinator_queue_ps=coord_q,
                        framework_scheduler_queue_ps=fw_q,
                    )
                )
                continue

            item = self._all_planned_by_id[rid]
            s_ent_opt = sched_entered.get(rid)
            backlog_ps = item.ingress_started_at_ps - arr.arrived_at_ps
            svc_ps = item.ingress_completed_at_ps - item.ingress_started_at_ps
            align_ps = (
                item.dispatch_eligible_at_ps - item.ingress_completed_at_ps
            )
            if s_ent_opt is None:
                hold_ps = 0
                coord_q = backlog_ps + svc_ps + align_ps
                fw_q = None
            else:
                if s_ent_opt < item.dispatch_eligible_at_ps:
                    raise ValueError(
                        f"request {rid!r} entered SCHEDULER before ingress eligibility"
                    )
                hold_ps = s_ent_opt - item.dispatch_eligible_at_ps
                coord_q = s_ent_opt - arr.arrived_at_ps
                if f_sched is None:
                    fw_q = None
                else:
                    if f_sched < s_ent_opt:
                        raise ValueError(
                            f"request {rid!r} scheduled before SCHEDULER entry"
                        )
                    fw_q = f_sched - s_ent_opt
            rows.append(
                IngressQueueBreakdown(
                    request_id=rid,
                    arrived_at_ps=arr.arrived_at_ps,
                    ingress_started_at_ps=item.ingress_started_at_ps,
                    ingress_completed_at_ps=item.ingress_completed_at_ps,
                    dispatch_eligible_at_ps=item.dispatch_eligible_at_ps,
                    scheduler_entered_at_ps=s_ent_opt,
                    first_scheduled_at_ps=f_sched,
                    ingress_backlog_wait_ps=backlog_ps,
                    ingress_service_ps=svc_ps,
                    quantum_align_ps=align_ps,
                    policy_or_poll_hold_ps=hold_ps,
                    coordinator_queue_ps=coord_q,
                    framework_scheduler_queue_ps=fw_q,
                )
            )
        return tuple(rows)


__all__ = [
    "SERVER_INGRESS_COORDINATOR_AUTHORITY",
    "IngressQueueBreakdown",
    "ServerIngressCoordinator",
    "ServerIngressMode",
]
