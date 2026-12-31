"""Optional server and framework admission control contracts (CORE-32).

This module models post-arrival server admission control (rejection, exact
integer picosecond rate limits, concurrency caps, and policy-driven deferral)
and projects the three-way pre-service queue partition separating external
arrival gating, admission-policy deferral, and framework scheduler waiting
without duplicating the framework scheduler.
"""

from __future__ import annotations

import enum
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from simllm.core.bookkeeping import (
    BookkeepingLedger,
    CreatedObjectKind,
    CreatedObjectRecord,
    FrameworkRequestArrival,
    ProcessingStage,
    StagePhase,
    StageRecord,
    framework_request_arrivals,
)
from simllm.core.step import RequestMetric

PS_PER_SECOND = 1_000_000_000_000
SERVER_ADMISSION_CONTROL_AUTHORITY = "simllm-server-admission-control-v1"


def _require_int(name: str, value: object, *, positive: bool = False, nonnegative: bool = False) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


class AdmissionDecision(str, enum.Enum):
    """Terminal server admission decision for an arrival-eligible request."""

    ADMITTED = "admitted"
    REJECTED = "rejected"


class AdmissionRejectionReason(str, enum.Enum):
    """Closed reason vocabulary for server admission-control rejections."""

    PROMPT_LIMIT_EXCEEDED = "prompt_limit_exceeded"
    RATE_BURST_EXCEEDED = "rate_burst_exceeded"
    POLICY_PREDICATE_REJECTED = "policy_predicate_rejected"
    DEFERRAL_QUEUE_FULL = "deferral_queue_full"
    POLICY_WAIT_TIMEOUT = "policy_wait_timeout"


@dataclass(frozen=True)
class RequestRateLimit:
    """Exact integer picosecond token-bucket rate limit on admitted requests."""

    rate_requests_per_second: int
    burst_requests: int = 1

    def __post_init__(self) -> None:
        _require_int(
            "rate_requests_per_second",
            self.rate_requests_per_second,
            positive=True,
        )
        _require_int("burst_requests", self.burst_requests, positive=True)


@dataclass(frozen=True)
class TokenRateLimit:
    """Exact integer picosecond token-bucket rate limit on prompt tokens."""

    rate_tokens_per_second: int
    burst_tokens: int

    def __post_init__(self) -> None:
        _require_int(
            "rate_tokens_per_second",
            self.rate_tokens_per_second,
            positive=True,
        )
        _require_int("burst_tokens", self.burst_tokens, positive=True)


@dataclass(frozen=True)
class ServerAdmissionPolicy:
    """Declarative post-arrival server admission policy before framework entry.

    When all controls are unset (or constructed via :meth:`disabled`),
    ``is_disabled`` is ``True`` and ``RequestAdmissionGate`` preserves the
    arrival-gated baseline byte for byte.
    """

    enabled: bool = True
    request_rate_limit: RequestRateLimit | None = None
    token_rate_limit: TokenRateLimit | None = None
    max_in_flight_requests: int | None = None
    max_prompt_tokens: int | None = None
    max_deferred_requests: int | None = None
    max_policy_wait_ps: int | None = None
    min_deferral_ps: int = 0
    prompt_tokens_by_request: Mapping[str, int] | None = None
    defer_until_fn: Callable[[FrameworkRequestArrival, int], int] | None = None
    priority_key: Callable[[FrameworkRequestArrival], int] | None = None
    reject_predicate: Callable[[FrameworkRequestArrival, int], bool] | None = None

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("enabled must be a bool")
        if self.request_rate_limit is not None and not isinstance(
            self.request_rate_limit, RequestRateLimit
        ):
            raise TypeError("request_rate_limit must be a RequestRateLimit or None")
        if self.token_rate_limit is not None and not isinstance(
            self.token_rate_limit, TokenRateLimit
        ):
            raise TypeError("token_rate_limit must be a TokenRateLimit or None")
        if self.max_in_flight_requests is not None:
            _require_int(
                "max_in_flight_requests",
                self.max_in_flight_requests,
                positive=True,
            )
        if self.max_prompt_tokens is not None:
            _require_int(
                "max_prompt_tokens",
                self.max_prompt_tokens,
                positive=True,
            )
        if self.max_deferred_requests is not None:
            _require_int(
                "max_deferred_requests",
                self.max_deferred_requests,
                nonnegative=True,
            )
        if self.max_policy_wait_ps is not None:
            _require_int(
                "max_policy_wait_ps",
                self.max_policy_wait_ps,
                nonnegative=True,
            )
        _require_int("min_deferral_ps", self.min_deferral_ps, nonnegative=True)
        if self.prompt_tokens_by_request is not None:
            if not isinstance(self.prompt_tokens_by_request, Mapping):
                raise TypeError("prompt_tokens_by_request must be a Mapping or None")
            copied: dict[str, int] = {}
            for req_id, count in self.prompt_tokens_by_request.items():
                if not isinstance(req_id, str) or not req_id.strip():
                    raise ValueError(
                        "prompt_tokens_by_request keys must be nonblank strings"
                    )
                copied[req_id] = _require_int(
                    f"prompt_tokens_by_request[{req_id!r}]",
                    count,
                    nonnegative=True,
                )
            object.__setattr__(self, "prompt_tokens_by_request", copied)
        for attr_name in ("defer_until_fn", "priority_key", "reject_predicate"):
            fn = getattr(self, attr_name)
            if fn is not None and not callable(fn):
                raise TypeError(f"{attr_name} must be callable or None")

    @classmethod
    def disabled(cls) -> ServerAdmissionPolicy:
        """Return an explicit disabled policy preserving the arrival-gated baseline."""

        return cls(enabled=False)

    @property
    def is_disabled(self) -> bool:
        if not self.enabled:
            return True
        return (
            self.request_rate_limit is None
            and self.token_rate_limit is None
            and self.max_in_flight_requests is None
            and self.max_prompt_tokens is None
            and self.max_deferred_requests is None
            and self.max_policy_wait_ps is None
            and self.min_deferral_ps == 0
            and self.defer_until_fn is None
            and self.priority_key is None
            and self.reject_predicate is None
        )

    @property
    def requires_prompt_tokens(self) -> bool:
        return self.max_prompt_tokens is not None or self.token_rate_limit is not None


@dataclass(frozen=True)
class AdmissionOutcomeRecord:
    """Immutable decision record for one arrival-eligible request."""

    request_id: str
    arrived_at_ps: int
    policy_entered_at_ps: int
    decided_at_ps: int
    decision: AdmissionDecision
    rejection_reason: AdmissionRejectionReason | None = None
    prompt_tokens: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be a nonblank string")
        _require_int("arrived_at_ps", self.arrived_at_ps, nonnegative=True)
        _require_int(
            "policy_entered_at_ps", self.policy_entered_at_ps, nonnegative=True
        )
        _require_int("decided_at_ps", self.decided_at_ps, nonnegative=True)
        if self.policy_entered_at_ps < self.arrived_at_ps:
            raise ValueError("policy_entered_at_ps precedes arrived_at_ps")
        if self.decided_at_ps < self.policy_entered_at_ps:
            raise ValueError("decided_at_ps precedes policy_entered_at_ps")
        if not isinstance(self.decision, AdmissionDecision):
            raise TypeError("decision must be an AdmissionDecision")
        if self.decision is AdmissionDecision.ADMITTED:
            if self.rejection_reason is not None:
                raise ValueError("admitted outcome cannot carry rejection_reason")
        else:
            if not isinstance(self.rejection_reason, AdmissionRejectionReason):
                raise ValueError("rejected outcome requires AdmissionRejectionReason")
        if self.prompt_tokens is not None:
            _require_int("prompt_tokens", self.prompt_tokens, nonnegative=True)

    @property
    def arrival_gate_hold_ps(self) -> int:
        return self.policy_entered_at_ps - self.arrived_at_ps

    @property
    def policy_queue_ps(self) -> int:
        return self.decided_at_ps - self.policy_entered_at_ps


@dataclass(frozen=True)
class FirstTokenStepObservation:
    """First-token scheduler and intra-step queue observation from CompletionReducer."""

    request_id: str
    first_scheduled_at_ps: int
    preemption_scheduler_queue_ps: int = 0
    device_critical_queue_ps: int = 0
    first_token_metric: RequestMetric | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be a nonblank string")
        _require_int(
            "first_scheduled_at_ps", self.first_scheduled_at_ps, nonnegative=True
        )
        _require_int(
            "preemption_scheduler_queue_ps",
            self.preemption_scheduler_queue_ps,
            nonnegative=True,
        )
        _require_int(
            "device_critical_queue_ps",
            self.device_critical_queue_ps,
            nonnegative=True,
        )
        if self.first_token_metric is not None and not isinstance(
            self.first_token_metric, RequestMetric
        ):
            raise TypeError("first_token_metric must be a RequestMetric or None")


@dataclass(frozen=True)
class RequestQueueBreakdown:
    """Conserved pre-service queue partition across arrival gate, policy, and scheduler."""

    request_id: str
    arrived_at_ps: int
    policy_entered_at_ps: int | None
    scheduler_entered_at_ps: int | None
    rejected_at_ps: int | None
    first_scheduled_at_ps: int | None
    arrival_gate_hold_ps: int
    policy_queue_ps: int
    initial_scheduler_queue_ps: int | None
    preemption_scheduler_queue_ps: int
    scheduler_queue_ps: int | None
    device_critical_queue_ps: int
    total_queue_ps: int | None

    @property
    def decision(self) -> AdmissionDecision | None:
        if self.rejected_at_ps is not None:
            return AdmissionDecision.REJECTED
        if self.scheduler_entered_at_ps is not None:
            return AdmissionDecision.ADMITTED
        return None


def extract_bookkeeping_prompt_tokens(ledger: BookkeepingLedger) -> dict[str, int]:
    """Extract optional integer prompt_tokens metadata from FRAMEWORK_REQUEST facts."""

    result: dict[str, int] = {}
    for entry in ledger.entries:
        fact = entry.fact
        if (
            not isinstance(fact, CreatedObjectRecord)
            or fact.ref.kind is not CreatedObjectKind.FRAMEWORK_REQUEST
        ):
            continue
        req_ids = fact.scope.correlation.request_ids
        if len(req_ids) != 1:
            continue
        req_id = req_ids[0]
        for key, val in fact.metadata:
            if (
                key in ("prompt_tokens", "num_prompt_tokens", "input_tokens")
                and not isinstance(val, bool)
                and type(val) is int
                and val >= 0
            ):
                result[req_id] = val
                break
    return result


def project_request_queue_breakdowns(
    ledger: BookkeepingLedger,
    observations: Mapping[str, FirstTokenStepObservation] | None = None,
) -> tuple[RequestQueueBreakdown, ...]:
    """Project and validate exact arrival, policy, and scheduler queue intervals.

    Validates monotonic stage transitions on ``ledger`` and, whenever a first-token
    observation with ``first_token_metric`` is supplied, checks exact conservation
    against ``metric.attribution.queue_ps`` at ``0 ps`` residual.
    """

    if not isinstance(ledger, BookkeepingLedger):
        raise TypeError("ledger must be a BookkeepingLedger")
    arrivals = framework_request_arrivals(ledger)
    obs_map = dict(observations or {})
    known_ids = {a.request_id for a in arrivals}
    unknown_obs = sorted(set(obs_map) - known_ids)
    if unknown_obs:
        raise ValueError(
            f"queue breakdown observations name unknown requests: {unknown_obs}"
        )

    adm_entered: dict[str, int] = {}
    adm_completed: dict[str, int] = {}
    adm_rejected: dict[str, int] = {}
    sched_entered: dict[str, int] = {}

    for entry in ledger.entries:
        fact = entry.fact
        if not isinstance(fact, StageRecord):
            continue
        if fact.stage not in (
            ProcessingStage.ADMISSION_CONTROL,
            ProcessingStage.SCHEDULER,
        ):
            continue
        req_ids = fact.scope.correlation.request_ids
        if len(req_ids) != 1 or req_ids[0] not in known_ids:
            raise ValueError(
                f"ledger.entries[{entry.sequence}]: admission/scheduler stage must "
                "correlate to one known framework request"
            )
        req_id = req_ids[0]
        if fact.stage is ProcessingStage.ADMISSION_CONTROL:
            if fact.phase is StagePhase.ENTERED:
                if req_id in adm_entered:
                    raise ValueError(
                        f"request {req_id!r} entered ADMISSION_CONTROL more than once"
                    )
                if (
                    req_id in adm_completed
                    or req_id in adm_rejected
                    or req_id in sched_entered
                ):
                    raise ValueError(
                        f"request {req_id!r} entered ADMISSION_CONTROL after decision"
                    )
                adm_entered[req_id] = fact.timestamp_ps
            elif fact.phase is StagePhase.COMPLETED:
                if req_id not in adm_entered:
                    raise ValueError(
                        f"request {req_id!r} completed ADMISSION_CONTROL before entering"
                    )
                if req_id in adm_completed or req_id in adm_rejected:
                    raise ValueError(
                        f"request {req_id!r} has duplicate ADMISSION_CONTROL decision"
                    )
                if fact.timestamp_ps < adm_entered[req_id]:
                    raise ValueError(
                        f"request {req_id!r} ADMISSION_CONTROL completion predates entry"
                    )
                adm_completed[req_id] = fact.timestamp_ps
            elif fact.phase is StagePhase.REJECTED:
                if req_id not in adm_entered:
                    raise ValueError(
                        f"request {req_id!r} rejected in ADMISSION_CONTROL before entering"
                    )
                if req_id in adm_completed or req_id in adm_rejected:
                    raise ValueError(
                        f"request {req_id!r} has duplicate ADMISSION_CONTROL decision"
                    )
                if fact.timestamp_ps < adm_entered[req_id]:
                    raise ValueError(
                        f"request {req_id!r} ADMISSION_CONTROL rejection predates entry"
                    )
                adm_rejected[req_id] = fact.timestamp_ps
        elif (
            fact.stage is ProcessingStage.SCHEDULER
            and fact.phase is StagePhase.ENTERED
        ):
            if req_id in sched_entered:
                raise ValueError(
                    f"request {req_id!r} entered SCHEDULER more than once"
                )
            if req_id in adm_rejected:
                raise ValueError(
                    f"rejected request {req_id!r} cannot enter SCHEDULER"
                )
            if req_id in adm_entered and req_id not in adm_completed:
                raise ValueError(
                    f"request {req_id!r} entered SCHEDULER before completing "
                    "ADMISSION_CONTROL"
                )
            if req_id in adm_completed and fact.timestamp_ps != adm_completed[req_id]:
                raise ValueError(
                    f"request {req_id!r} SCHEDULER entry timestamp disagrees with "
                    "ADMISSION_CONTROL completion"
                )
            sched_entered[req_id] = fact.timestamp_ps

    rows: list[RequestQueueBreakdown] = []
    for arrival in arrivals:
        req_id = arrival.request_id
        arrived_ps = arrival.arrived_at_ps
        obs = obs_map.get(req_id)

        if req_id in adm_entered:
            pol_enter_ps = adm_entered[req_id]
            if pol_enter_ps < arrived_ps:
                raise ValueError(
                    f"request {req_id!r} ADMISSION_CONTROL entry predates arrival"
                )
            hold_ps = pol_enter_ps - arrived_ps
            if req_id in adm_rejected:
                rej_ps = adm_rejected[req_id]
                if obs is not None:
                    raise ValueError(
                        f"rejected request {req_id!r} cannot appear in scheduled steps"
                    )
                rows.append(
                    RequestQueueBreakdown(
                        request_id=req_id,
                        arrived_at_ps=arrived_ps,
                        policy_entered_at_ps=pol_enter_ps,
                        scheduler_entered_at_ps=None,
                        rejected_at_ps=rej_ps,
                        first_scheduled_at_ps=None,
                        arrival_gate_hold_ps=hold_ps,
                        policy_queue_ps=rej_ps - pol_enter_ps,
                        initial_scheduler_queue_ps=None,
                        preemption_scheduler_queue_ps=0,
                        scheduler_queue_ps=None,
                        device_critical_queue_ps=0,
                        total_queue_ps=None,
                    )
                )
                continue
            if req_id in adm_completed:
                if req_id not in sched_entered:
                    raise ValueError(
                        f"admitted request {req_id!r} missing SCHEDULER entry fact"
                    )
                sch_enter_ps = sched_entered[req_id]
                pol_wait_ps = sch_enter_ps - pol_enter_ps
            else:
                if obs is not None:
                    raise ValueError(
                        f"undecided request {req_id!r} cannot appear in scheduled steps"
                    )
                rows.append(
                    RequestQueueBreakdown(
                        request_id=req_id,
                        arrived_at_ps=arrived_ps,
                        policy_entered_at_ps=pol_enter_ps,
                        scheduler_entered_at_ps=None,
                        rejected_at_ps=None,
                        first_scheduled_at_ps=None,
                        arrival_gate_hold_ps=hold_ps,
                        policy_queue_ps=0,
                        initial_scheduler_queue_ps=None,
                        preemption_scheduler_queue_ps=0,
                        scheduler_queue_ps=None,
                        device_critical_queue_ps=0,
                        total_queue_ps=None,
                    )
                )
                continue
        else:
            # Disabled policy (or legacy ALL_AT_ONCE): zero policy wait.
            if req_id in sched_entered:
                sch_enter_ps = sched_entered[req_id]
                if sch_enter_ps < arrived_ps:
                    raise ValueError(
                        f"request {req_id!r} SCHEDULER entry predates arrival"
                    )
                pol_enter_ps = sch_enter_ps
                hold_ps = sch_enter_ps - arrived_ps
                pol_wait_ps = 0
            elif obs is not None:
                sch_enter_ps = arrived_ps
                pol_enter_ps = arrived_ps
                hold_ps = 0
                pol_wait_ps = 0
            else:
                rows.append(
                    RequestQueueBreakdown(
                        request_id=req_id,
                        arrived_at_ps=arrived_ps,
                        policy_entered_at_ps=None,
                        scheduler_entered_at_ps=None,
                        rejected_at_ps=None,
                        first_scheduled_at_ps=None,
                        arrival_gate_hold_ps=0,
                        policy_queue_ps=0,
                        initial_scheduler_queue_ps=None,
                        preemption_scheduler_queue_ps=0,
                        scheduler_queue_ps=None,
                        device_critical_queue_ps=0,
                        total_queue_ps=None,
                    )
                )
                continue

        if obs is None:
            rows.append(
                RequestQueueBreakdown(
                    request_id=req_id,
                    arrived_at_ps=arrived_ps,
                    policy_entered_at_ps=pol_enter_ps,
                    scheduler_entered_at_ps=sch_enter_ps,
                    rejected_at_ps=None,
                    first_scheduled_at_ps=None,
                    arrival_gate_hold_ps=hold_ps,
                    policy_queue_ps=pol_wait_ps,
                    initial_scheduler_queue_ps=None,
                    preemption_scheduler_queue_ps=0,
                    scheduler_queue_ps=None,
                    device_critical_queue_ps=0,
                    total_queue_ps=None,
                )
            )
            continue

        if obs.first_scheduled_at_ps < sch_enter_ps:
            raise ValueError(
                f"request {req_id!r} scheduled at {obs.first_scheduled_at_ps} ps "
                f"before SCHEDULER entry at {sch_enter_ps} ps"
            )
        init_sched_ps = obs.first_scheduled_at_ps - sch_enter_ps
        sched_ps = init_sched_ps + obs.preemption_scheduler_queue_ps
        total_q_ps = (
            hold_ps + pol_wait_ps + sched_ps + obs.device_critical_queue_ps
        )
        if (
            obs.first_token_metric is not None
            and obs.first_token_metric.attribution.queue_ps != total_q_ps
        ):
            raise ValueError(
                f"request {req_id!r} queue breakdown {total_q_ps} ps disagrees "
                f"with RequestMetric queue_ps "
                f"{obs.first_token_metric.attribution.queue_ps} ps"
            )
        rows.append(
            RequestQueueBreakdown(
                request_id=req_id,
                arrived_at_ps=arrived_ps,
                policy_entered_at_ps=pol_enter_ps,
                scheduler_entered_at_ps=sch_enter_ps,
                rejected_at_ps=None,
                first_scheduled_at_ps=obs.first_scheduled_at_ps,
                arrival_gate_hold_ps=hold_ps,
                policy_queue_ps=pol_wait_ps,
                initial_scheduler_queue_ps=init_sched_ps,
                preemption_scheduler_queue_ps=obs.preemption_scheduler_queue_ps,
                scheduler_queue_ps=sched_ps,
                device_critical_queue_ps=obs.device_critical_queue_ps,
                total_queue_ps=total_q_ps,
            )
        )
    return tuple(rows)


__all__ = [
    "PS_PER_SECOND",
    "SERVER_ADMISSION_CONTROL_AUTHORITY",
    "AdmissionDecision",
    "AdmissionOutcomeRecord",
    "AdmissionRejectionReason",
    "FirstTokenStepObservation",
    "RequestQueueBreakdown",
    "RequestRateLimit",
    "ServerAdmissionPolicy",
    "TokenRateLimit",
    "extract_bookkeeping_prompt_tokens",
    "project_request_queue_breakdowns",
]
