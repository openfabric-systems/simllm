"""One completion authority for independent whole-engine service visits.

The native frontend may prepare one step per engine. This authority advances
the shared clock and permits publication only at that step's due event.
These coarse visits represent declared engine service, not kernel occupancy.
When ``IndependentCompositionPolicy`` is explicitly opted in (CORE-70), a step
may also join shared collective fabric, peer-packet, registration and reducer
authorities dynamically without prepricing shared contention as a constant.
"""

from __future__ import annotations

import time
import weakref
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from simllm.core.clock import VirtualClock
from simllm.core.execution import CompletionEvent, EventPhase, ResourceKind, ResourceRef
from simllm.core.runtime import QueueVisit
from simllm.core.step import StepRecord, StepResult
from simllm.core.value_snapshot import value_snapshot

INDEPENDENT_ENGINE_AUTHORITY = "simllm-independent-engine-completion-v1"
INDEPENDENT_CANCELLATION_AUTHORITY = "simllm-independent-engine-cancellation-v1"
SERIALIZED_ENGINE_AUTHORITY = "simllm-serialized-engine-service-v1"
CANCELLATION_OUTCOMES = (
    "cancelled_before_admission",
    "cancelled_waiting_before_schedule",
    "cancelled_during_handoff",
    "cancelled_inflight_at_due",
    "completed_at_due_race",
    "cancelled_after_due_step_race",
    "late_after_completion",
    "aborted_on_failure",
)
RESET_OPERATIONS = (
    "reset_prefix_cache",
    "reset_mm_cache",
    "reset_encoder_cache",
)
_PS_PER_SECOND = 1_000_000_000_000


@dataclass(frozen=True)
class IndependentCompositionPolicy:
    """Explicit opt-in capabilities beyond CORE-68's isolated single-sequence envelope."""

    allow_shared_collective_fabric: bool = False
    allow_peer_packet: bool = False
    allow_collective_registration: bool = False
    allow_request_metric_reducer: bool = False
    allow_multi_sequence: bool = False
    allow_paced: bool = False
    allow_replay: bool = False
    allow_native_extensions: bool = False
    retain_producer_kv_blocks: bool = False
    allow_pending_cancellation: bool = False
    pace_sleep: Callable[[float], None] | None = field(
        default=None, compare=False, hash=False, repr=False
    )

    def __post_init__(self) -> None:
        for name in (
            "allow_shared_collective_fabric",
            "allow_peer_packet",
            "allow_collective_registration",
            "allow_request_metric_reducer",
            "allow_multi_sequence",
            "allow_paced",
            "allow_replay",
            "allow_native_extensions",
            "retain_producer_kv_blocks",
            "allow_pending_cancellation",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a boolean")
        if self.pace_sleep is not None and not callable(self.pace_sleep):
            raise TypeError("pace_sleep must be callable or None")
        if self.pace_sleep is not None and not self.allow_paced:
            raise ValueError("pace_sleep requires allow_paced=True")


@dataclass(frozen=True)
class CancellationResolution:
    """Exact-once terminal resolution for one request cancellation intent."""

    authority: str
    engine_id: str
    request_id: str
    internal_request_id: str | None
    outcome: str
    first_requested_at_ps: int
    resolved_at_ps: int
    step_index: int | None = None
    cache_released_at_ps: int | None = None
    duplicate_ignored_count: int = 0

    def __post_init__(self) -> None:
        if self.authority != INDEPENDENT_CANCELLATION_AUTHORITY:
            raise ValueError("invalid cancellation resolution authority")
        if not isinstance(self.engine_id, str) or not self.engine_id.strip():
            raise ValueError("engine_id must be a nonblank string")
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be a nonblank string")
        if self.internal_request_id is not None and (
            not isinstance(self.internal_request_id, str)
            or not self.internal_request_id.strip()
        ):
            raise ValueError("internal_request_id must be a nonblank string or None")
        if self.outcome not in CANCELLATION_OUTCOMES:
            raise ValueError(f"unsupported cancellation outcome {self.outcome!r}")
        for name in (
            "first_requested_at_ps",
            "resolved_at_ps",
            "duplicate_ignored_count",
        ):
            val = getattr(self, name)
            if type(val) is not int or val < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.resolved_at_ps < self.first_requested_at_ps:
            raise ValueError("cancellation resolution cannot precede first request")
        if self.step_index is not None and (
            type(self.step_index) is not int or self.step_index < 0
        ):
            raise ValueError("step_index must be a nonnegative integer or None")
        if self.cache_released_at_ps is not None and (
            type(self.cache_released_at_ps) is not int
            or self.cache_released_at_ps < self.first_requested_at_ps
        ):
            raise ValueError("cache_released_at_ps cannot precede cancellation request")


@dataclass(frozen=True)
class ResetResolution:
    """Terminal resolution for one immediate or due-deferred cache reset."""

    authority: str
    engine_id: str
    operation: str
    requested_at_ps: int
    resolved_at_ps: int
    step_index: int | None
    deferred_from_pending: bool
    succeeded: bool
    reset_running_requests: bool = False
    reset_connector: bool = False

    def __post_init__(self) -> None:
        if self.authority != INDEPENDENT_CANCELLATION_AUTHORITY:
            raise ValueError("invalid reset resolution authority")
        if not isinstance(self.engine_id, str) or not self.engine_id.strip():
            raise ValueError("engine_id must be a nonblank string")
        if self.operation not in RESET_OPERATIONS:
            raise ValueError(f"unsupported reset operation {self.operation!r}")
        for name in ("requested_at_ps", "resolved_at_ps"):
            val = getattr(self, name)
            if type(val) is not int or val < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.resolved_at_ps < self.requested_at_ps:
            raise ValueError("reset resolution cannot precede request")
        if self.step_index is not None and (
            type(self.step_index) is not int or self.step_index < 0
        ):
            raise ValueError("step_index must be a nonnegative integer or None")
        for name in (
            "deferred_from_pending",
            "succeeded",
            "reset_running_requests",
            "reset_connector",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a boolean")


@dataclass(frozen=True)
class EngineFailureRecoveryRecord:
    """Single terminal record emitted when pending independent work aborts on failure."""

    authority: str
    failed_at_ps: int
    reason: str
    aborted_engine_ids: tuple[str, ...]
    aborted_step_indices: tuple[tuple[str, int], ...]
    shared_authorities_aborted: int

    def __post_init__(self) -> None:
        if self.authority != INDEPENDENT_CANCELLATION_AUTHORITY:
            raise ValueError("invalid failure recovery authority")
        if type(self.failed_at_ps) is not int or self.failed_at_ps < 0:
            raise ValueError("failed_at_ps must be a nonnegative integer")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a nonblank string")
        if type(self.shared_authorities_aborted) is not int or self.shared_authorities_aborted < 0:
            raise ValueError("shared_authorities_aborted must be a nonnegative integer")


@dataclass
class _StagedCancellation:
    engine_id: str
    request_id: str
    internal_request_id: str | None
    first_requested_at_ps: int
    step_index: int | None
    due_race: bool
    is_scheduled_in_step: bool
    stage_kind: str = "engine_step"
    duplicate_ignored_count: int = 0


@dataclass(frozen=True)
class _StagedReset:
    engine_id: str
    operation: str
    requested_at_ps: int
    step_index: int
    reset_running_requests: bool = False
    reset_connector: bool = False


@dataclass(frozen=True)
class EngineStepReceipt:
    """Read-only identity and timing, with no independently mutable lifecycle."""

    engine_id: str
    step_index: int
    sequence: int
    submitted_at_ps: int
    completed_at_ps: int


@dataclass(frozen=True)
class DynamicEngineStepReceipt:
    """Pending dynamic step identity; ``completed_at_ps`` stays None until due."""

    engine_id: str
    step_index: int
    sequence: int
    submitted_at_ps: int
    completed_at_ps: int | None = None
    resolved_receipt: EngineStepReceipt | None = None


@runtime_checkable
class SharedEngineResourceAuthority(Protocol):
    """One shared resource timing authority bound to the sole engine clock."""

    def bind_clock(self, clock: VirtualClock) -> None: ...

    def progress(self, *, through_ps: int | None) -> int | None: ...

    def on_time_reached(self, at_ps: int) -> None: ...

    def close(self) -> None: ...

    def abort(self) -> None: ...


@runtime_checkable
class DynamicStepDriver(Protocol):
    """Incremental execution-graph driver for one shared-resource engine step."""

    @property
    def is_finished(self) -> bool: ...

    def start(self, at_ps: int) -> None: ...

    def on_time_reached(self, at_ps: int) -> None: ...

    def next_local_event_ps(self) -> int | None: ...

    def build_result(self, completed_at_ps: int) -> StepResult: ...


@dataclass
class _Publication:
    publisher: object
    payload: object
    read_values: Callable[[object], object]
    state: tuple


@dataclass(frozen=True)
class PublicationBinding:
    """Name a prepared projection whose actual values the authority freezes."""

    publisher: object
    payload: object
    read_values: Callable[[object], object]


@dataclass
class _PendingStep:
    receipt: EngineStepReceipt
    receipt_state: tuple
    record: StepRecord
    result: StepResult
    record_state: tuple
    result_state: tuple
    guard: Callable[[], None]
    publish: Callable[[StepResult], None]
    token: object
    publications: tuple[_Publication, ...]
    publishers: list[object] = field(default_factory=list)
    dynamic_receipt: DynamicEngineStepReceipt | None = None
    dynamic_receipt_state: tuple | None = None


@dataclass
class _UnresolvedDynamicStep:
    dynamic_receipt: DynamicEngineStepReceipt
    dynamic_receipt_state: tuple
    record: StepRecord
    record_state: tuple
    driver: DynamicStepDriver
    guard: Callable[[], None]
    publish_dynamic: Callable[[EngineStepReceipt, StepResult], None]
    publications: tuple[_Publication, ...]
    allow_zero_service: bool


class EngineStepRuntime:
    """Own pending engine slots, deterministic due order and completed evidence."""

    authority = INDEPENDENT_ENGINE_AUTHORITY

    def __init__(
        self,
        clock: VirtualClock,
        *,
        composition: IndependentCompositionPolicy | None = None,
        paced: bool = False,
    ):
        if not isinstance(clock, VirtualClock):
            raise TypeError("independent engine completion requires a VirtualClock")
        if composition is not None and not isinstance(
            composition, IndependentCompositionPolicy
        ):
            raise TypeError(
                "composition must be IndependentCompositionPolicy or None"
            )
        if type(paced) is not bool:
            raise TypeError("paced must be a boolean")
        if paced and (composition is None or not composition.allow_paced):
            raise NotImplementedError(
                "independent paced mode requires IndependentCompositionPolicy(allow_paced=True) (CORE-70)"
            )
        owner = getattr(clock, "_engine_step_owner", None)
        if owner is not None and owner() is not None:
            raise ValueError("the clock already has an engine completion authority")
        if len(clock):
            raise ValueError("independent engine completion requires an empty event clock")
        self.clock = clock
        self.composition = composition
        self._paced_active = paced or (
            composition is not None and composition.pace_sleep is not None
        )
        clock._engine_step_owner = weakref.ref(self)
        self._now_ps = clock.now_ps
        self._pending: dict[str, _PendingStep] = {}
        self._dynamic_pending: dict[str, _UnresolvedDynamicStep] = {}
        self._shared_authorities: list[SharedEngineResourceAuthority] = []
        self._used: set[tuple[str, int]] = set()
        self._sequence = 0
        self._events: list[CompletionEvent] = []
        self._visits: list[QueueVisit] = []
        self._results: list[tuple[EngineStepReceipt, StepResult]] = []
        self._retiring: _PendingStep | None = None
        self._failure: str | None = None
        self._closed = False
        self._paced_sleeps_ps: list[int] = []
        self._cancellation_authority: EngineCancellationAuthority | None = None
        if (
            self.composition is not None
            and self.composition.allow_pending_cancellation
        ):
            EngineCancellationAuthority(self)

    @property
    def cancellation_authority(self) -> EngineCancellationAuthority | None:
        return self._cancellation_authority

    def abort_pending_on_failure(self, reason: str) -> EngineFailureRecoveryRecord:
        """Fail-closed pending-step abort; idempotent on repeated invocations."""
        if self._cancellation_authority is None:
            self._reject(
                "pending-step failure abort requires IndependentCompositionPolicy(allow_pending_cancellation=True) (CORE-69)"
            )
        assert self._cancellation_authority is not None
        return self._cancellation_authority.abort_pending_on_failure(reason)

    @property
    def events(self) -> tuple[CompletionEvent, ...]:
        return tuple(self._events)

    @property
    def visits(self) -> tuple[QueueVisit, ...]:
        return tuple(self._visits)

    @property
    def results(self) -> tuple[tuple[EngineStepReceipt, StepResult], ...]:
        return tuple(deepcopy(self._results))

    @property
    def failure(self) -> str | None:
        return self._failure

    @property
    def paced_sleeps_ps(self) -> tuple[int, ...]:
        return tuple(self._paced_sleeps_ps)

    @property
    def total_paced_sleep_ps(self) -> int:
        return sum(self._paced_sleeps_ps)

    @property
    def has_pending_work(self) -> bool:
        self._check_live()
        return bool(self._pending or self._dynamic_pending)

    def register_shared_authority(
        self, authority: SharedEngineResourceAuthority
    ) -> None:
        """Bind one shared collective/peer/registration authority before or during session setup."""
        self._check_action()
        if self.composition is None:
            self._reject(
                "shared resource composition requires IndependentCompositionPolicy (CORE-70)"
            )
        if not isinstance(authority, SharedEngineResourceAuthority):
            raise TypeError(
                "authority must implement SharedEngineResourceAuthority"
            )
        if any(existing is authority for existing in self._shared_authorities):
            return
        authority.bind_clock(self.clock)
        self._shared_authorities.append(authority)

    def pending_for(
        self, engine_id: str
    ) -> EngineStepReceipt | DynamicEngineStepReceipt | None:
        pending = self._pending.get(engine_id)
        if pending is not None:
            return (
                pending.dynamic_receipt
                if pending.dynamic_receipt is not None
                else pending.receipt
            )
        unresolved = self._dynamic_pending.get(engine_id)
        return None if unresolved is None else unresolved.dynamic_receipt

    @property
    def next_completion_ps(self) -> int | None:
        self._check_live()
        return self.clock.peek_next_time()

    @property
    def next_local_deadline_ps(self) -> int | None:
        """Earliest scheduled completion or local dynamic phase timer."""
        self._check_live()
        return self._next_local_deadline_unchecked()

    def _next_local_deadline_unchecked(self) -> int | None:
        candidates: list[int] = []
        due = self.clock.peek_next_time()
        if due is not None:
            candidates.append(due)
        for unresolved in self._dynamic_pending.values():
            local_ev = unresolved.driver.next_local_event_ps()
            if local_ev is not None:
                if type(local_ev) is not int or local_ev < self._now_ps:
                    self._reject("dynamic step driver reported a backward local timer")
                candidates.append(local_ev)
        return min(candidates) if candidates else None

    def invalidate(self, reason: str) -> None:
        """Poison the run after an error; pending native work cannot be retried."""
        if self._failure is None:
            self._failure = reason
        for authority in self._shared_authorities:
            try:
                authority.abort()
            except BaseException:  # noqa: BLE001, S110, keep original failure authoritative.
                pass

    def _reject(self, message: str) -> None:
        self.invalidate(message)
        raise RuntimeError(message)

    def _check_live(self) -> None:
        if self._failure is not None:
            raise RuntimeError("independent engine runtime is poisoned: " + self._failure)
        if self._closed:
            raise RuntimeError("independent engine runtime is closed")
        owner = getattr(self.clock, "_engine_step_owner", None)
        if not callable(owner) or owner() is not self:
            self._reject("engine clock authority was replaced")
        if self.clock.now_ps != self._now_ps:
            self._reject("engine clock advanced outside its completion authority")
        active = [item for item in self._pending.values() if item is not self._retiring]
        for item in self._pending.values():
            try:
                if value_snapshot(item.receipt) != item.receipt_state:
                    self._reject("pending engine receipt values changed")
                if (
                    item.dynamic_receipt is not None
                    and value_snapshot(item.dynamic_receipt)
                    != item.dynamic_receipt_state
                ):
                    self._reject("pending dynamic engine receipt values changed")
            except Exception as error:
                self.invalidate(str(error))
                raise
        for unresolved in self._dynamic_pending.values():
            try:
                if (
                    value_snapshot(unresolved.dynamic_receipt)
                    != unresolved.dynamic_receipt_state
                ):
                    self._reject("pending dynamic engine receipt values changed")
                if value_snapshot(unresolved.record) != unresolved.record_state:
                    self._reject("pending engine receipt, input or price changed")
                for pub in unresolved.publications:
                    if value_snapshot(pub.read_values(pub.payload)) != pub.state:
                        self._reject(
                            "pending engine prepared publication values changed"
                        )
            except Exception as error:
                self.invalidate(str(error))
                raise
        earliest = min((item.receipt.completed_at_ps for item in active), default=None)
        if len(self.clock) != len(active) or self.clock.peek_next_time() != earliest:
            self._reject("engine event queue changed outside its completion authority")

    def _check_action(self) -> None:
        self._check_live()
        if self._retiring is not None:
            self._reject("engine submission or clock movement during retirement is forbidden")

    def _build_publications(
        self, publications: tuple[PublicationBinding, ...]
    ) -> tuple[_Publication, ...]:
        owned_publications: list[_Publication] = []
        for binding in publications:
            if not isinstance(binding, PublicationBinding) or not callable(
                binding.read_values
            ):
                raise TypeError("engine publication requires an explicit value reader")
            if any(item.publisher is binding.publisher for item in owned_publications):
                raise ValueError("engine publisher was bound twice")
            owned_publications.append(
                _Publication(
                    binding.publisher,
                    binding.payload,
                    binding.read_values,
                    value_snapshot(binding.read_values(binding.payload)),
                )
            )
        return tuple(owned_publications)

    def submit(
        self,
        engine_id: str,
        record: StepRecord,
        result: StepResult,
        *,
        guard: Callable[[], None],
        publish: Callable[[StepResult], None],
        publications: tuple[PublicationBinding, ...] = (),
        allow_connector_release_drain: bool = False,
    ) -> EngineStepReceipt:
        """Reserve one free engine slot without publishing its future result."""
        self._check_action()
        try:
            if self.clock.peek_next_time() == self._now_ps:
                raise ValueError("existing due completions must retire before submission")
            if not isinstance(engine_id, str) or not engine_id.strip():
                raise ValueError("engine_id must be a nonblank string")
            if not isinstance(record, StepRecord) or not isinstance(result, StepResult):
                raise TypeError("engine service requires StepRecord and StepResult")
            if engine_id in self._pending or engine_id in self._dynamic_pending:
                raise ValueError("engine already has a pending step")
            key = (engine_id, record.step_index)
            if key in self._used:
                raise ValueError("engine step identity was already submitted")
            if (
                type(record.step_index) is not int
                or record.step_index < 0
                or type(record.virtual_time_ps) is not int
                or record.virtual_time_ps != self._now_ps
            ):
                raise ValueError("step must be released at the current engine clock")
            result.__post_init__()
            if (
                result.step_index != record.step_index
                or result.completed_at_ps != self._now_ps + result.step_latency_ps
            ):
                raise ValueError("engine price disagrees with its input or release")
            if record.scheduled:
                if record.total_new_tokens <= 0 or result.step_latency_ps <= 0:
                    raise ValueError("scheduled engine work must have positive service")
            elif result.step_latency_ps != 0 or not (
                record.finished_request_ids
                or record.preempted_request_ids
                or (
                    allow_connector_release_drain
                    and self.composition is not None
                    and self.composition.retain_producer_kv_blocks
                )
            ):
                raise ValueError("zero-service drain requires native completion identities")
            if not callable(guard) or not callable(publish):
                raise TypeError("engine receipt requires validation and publication callbacks")
            record_state, result_state = value_snapshot(record), value_snapshot(result)
            owned_publications = self._build_publications(publications)
            guard()
            if (
                value_snapshot(record) != record_state
                or value_snapshot(result) != result_state
            ):
                raise ValueError("engine guard changed its input or price")
            receipt = EngineStepReceipt(
                engine_id,
                record.step_index,
                self._sequence,
                self._now_ps,
                result.completed_at_ps,
            )
            pending = _PendingStep(
                receipt,
                value_snapshot(receipt),
                record,
                result,
                record_state,
                result_state,
                guard,
                publish,
                object(),
                owned_publications,
            )
            self._check_values(pending)
            self._check_action()
            self._pending[engine_id] = pending
            self._used.add(key)
            self._sequence += 1
            self.clock.schedule(result.completed_at_ps, pending.token)
            for phase in (EventPhase.SUBMITTED, EventPhase.QUEUED, EventPhase.STARTED):
                self._event(engine_id, record.step_index, phase, self._now_ps)
            return receipt
        except Exception as error:
            self.invalidate(str(error))
            raise

    def submit_dynamic(
        self,
        engine_id: str,
        record: StepRecord,
        *,
        driver: DynamicStepDriver,
        guard: Callable[[], None],
        publish: Callable[[EngineStepReceipt, StepResult], None],
        publications: tuple[PublicationBinding, ...] = (),
        allow_connector_release_drain: bool = False,
    ) -> DynamicEngineStepReceipt:
        """Submit a shared-resource step with no prepriced completion constant."""
        self._check_action()
        try:
            if self.composition is None:
                raise NotImplementedError(
                    "dynamic shared-resource engine completion requires IndependentCompositionPolicy (CORE-70)"
                )
            if self.clock.peek_next_time() == self._now_ps:
                raise ValueError("existing due completions must retire before submission")
            if not isinstance(engine_id, str) or not engine_id.strip():
                raise ValueError("engine_id must be a nonblank string")
            if not isinstance(record, StepRecord):
                raise TypeError("engine service requires StepRecord")
            if not isinstance(driver, DynamicStepDriver):
                raise TypeError("dynamic engine service requires DynamicStepDriver")
            if engine_id in self._pending or engine_id in self._dynamic_pending:
                raise ValueError("engine already has a pending step")
            key = (engine_id, record.step_index)
            if key in self._used:
                raise ValueError("engine step identity was already submitted")
            if (
                type(record.step_index) is not int
                or record.step_index < 0
                or type(record.virtual_time_ps) is not int
                or record.virtual_time_ps != self._now_ps
            ):
                raise ValueError("step must be released at the current engine clock")
            allow_zero = False
            if record.scheduled:
                if record.total_new_tokens <= 0:
                    raise ValueError("scheduled engine work must have positive service")
            else:
                if not (
                    record.finished_request_ids
                    or record.preempted_request_ids
                    or (
                        allow_connector_release_drain
                        and self.composition.retain_producer_kv_blocks
                    )
                ):
                    raise ValueError(
                        "zero-service drain requires native completion identities"
                    )
                allow_zero = True
            if not callable(guard) or not callable(publish):
                raise TypeError(
                    "engine receipt requires validation and publication callbacks"
                )
            record_state = value_snapshot(record)
            owned_publications = self._build_publications(publications)
            guard()
            if value_snapshot(record) != record_state:
                raise ValueError("engine guard changed its input")
            for item in owned_publications:
                if value_snapshot(item.read_values(item.payload)) != item.state:
                    raise ValueError("pending engine prepared publication values changed")
            dyn_receipt = DynamicEngineStepReceipt(
                engine_id=engine_id,
                step_index=record.step_index,
                sequence=self._sequence,
                submitted_at_ps=self._now_ps,
                completed_at_ps=None,
                resolved_receipt=None,
            )
            unresolved = _UnresolvedDynamicStep(
                dynamic_receipt=dyn_receipt,
                dynamic_receipt_state=value_snapshot(dyn_receipt),
                record=record,
                record_state=record_state,
                driver=driver,
                guard=guard,
                publish_dynamic=publish,
                publications=owned_publications,
                allow_zero_service=allow_zero,
            )
            self._used.add(key)
            self._sequence += 1
            for phase in (EventPhase.SUBMITTED, EventPhase.QUEUED, EventPhase.STARTED):
                self._event(engine_id, record.step_index, phase, self._now_ps)
            self._dynamic_pending[engine_id] = unresolved
            driver.start(self._now_ps)
            self._resolve_finished_dynamic_steps()
            return dyn_receipt
        except Exception as error:
            self.invalidate(str(error))
            raise

    def _resolve_finished_dynamic_steps(self) -> None:
        finished_ids = [
            engine_id
            for engine_id, item in sorted(
                self._dynamic_pending.items(),
                key=lambda pair: pair[1].dynamic_receipt.sequence,
            )
            if item.driver.is_finished
        ]
        for engine_id in finished_ids:
            unresolved = self._dynamic_pending.pop(engine_id)
            dyn = unresolved.dynamic_receipt
            if value_snapshot(dyn) != unresolved.dynamic_receipt_state:
                self._reject("pending dynamic engine receipt values changed")
            if value_snapshot(unresolved.record) != unresolved.record_state:
                self._reject("pending engine receipt, input or price changed")
            for pub in unresolved.publications:
                if value_snapshot(pub.read_values(pub.payload)) != pub.state:
                    self._reject("pending engine prepared publication values changed")
            result = unresolved.driver.build_result(self._now_ps)
            if not isinstance(result, StepResult):
                self._reject("dynamic step driver did not return StepResult")
            result.__post_init__()
            latency = self._now_ps - dyn.submitted_at_ps
            if (
                result.step_index != dyn.step_index
                or result.completed_at_ps != self._now_ps
                or result.step_latency_ps != latency
            ):
                self._reject("dynamic engine price disagrees with its realized due time")
            if unresolved.allow_zero_service:
                if latency != 0:
                    self._reject("zero-service drain elapsed nonzero dynamic time")
            elif latency <= 0:
                self._reject("scheduled dynamic engine work must have positive service")
            resolved = EngineStepReceipt(
                engine_id=dyn.engine_id,
                step_index=dyn.step_index,
                sequence=dyn.sequence,
                submitted_at_ps=dyn.submitted_at_ps,
                completed_at_ps=self._now_ps,
            )
            object.__setattr__(dyn, "completed_at_ps", self._now_ps)
            object.__setattr__(dyn, "resolved_receipt", resolved)

            def _publish_bound(
                res: StepResult,
                *,
                _cb: Callable[[EngineStepReceipt, StepResult], None] = unresolved.publish_dynamic,
                _rcpt: EngineStepReceipt = resolved,
            ) -> None:
                _cb(_rcpt, res)

            pending = _PendingStep(
                receipt=resolved,
                receipt_state=value_snapshot(resolved),
                record=unresolved.record,
                result=result,
                record_state=unresolved.record_state,
                result_state=value_snapshot(result),
                guard=unresolved.guard,
                publish=_publish_bound,
                token=object(),
                publications=unresolved.publications,
                dynamic_receipt=dyn,
                dynamic_receipt_state=value_snapshot(dyn),
            )
            self._pending[engine_id] = pending
            self.clock.schedule(self._now_ps, pending.token)

    def _event(
        self, engine_id: str, step_index: int, phase: EventPhase, at_ps: int
    ) -> None:
        self._events.append(
            CompletionEvent(
                execution_id="engine-service:" + engine_id,
                operation_id="step-" + str(step_index),
                phase=phase,
                timestamp_ps=at_ps,
                resource=ResourceRef(ResourceKind.GPU_WORK_QUEUE, engine_id),
            )
        )

    def progress_shared(self, *, external_deadline_ps: int | None = None) -> int | None:
        """Advance zero-delta local transitions and query shared authorities up to horizon - 1."""
        self._check_action()
        if external_deadline_ps is not None and (
            type(external_deadline_ps) is not int or external_deadline_ps <= self._now_ps
        ):
            self._reject("external lookahead deadline must exceed the current clock")
        try:
            for authority in self._shared_authorities:
                authority.on_time_reached(self._now_ps)
            for unresolved in list(self._dynamic_pending.values()):
                unresolved.driver.on_time_reached(self._now_ps)
            self._resolve_finished_dynamic_steps()
            if self.clock.peek_next_time() == self._now_ps:
                return self._now_ps
            candidates: list[int] = []
            local = self._next_local_deadline_unchecked()
            if local is not None:
                if local == self._now_ps:
                    return self._now_ps
                candidates.append(local)
            if external_deadline_ps is not None:
                candidates.append(external_deadline_ps)
            for authority in self._shared_authorities:
                horizon = min(candidates) - 1 if candidates else None
                if horizon is not None and horizon < self._now_ps:
                    return self._now_ps
                discovered = authority.progress(through_ps=horizon)
                if discovered is not None:
                    if type(discovered) is not int or discovered < self._now_ps:
                        self._reject(
                            "shared authority reported an invalid completion time"
                        )
                    if discovered == self._now_ps:
                        authority.on_time_reached(self._now_ps)
                        for unresolved in list(self._dynamic_pending.values()):
                            unresolved.driver.on_time_reached(self._now_ps)
                        self._resolve_finished_dynamic_steps()
                        return self._now_ps
                    candidates.append(discovered)
            return min(candidates) if candidates else None
        except Exception as error:
            self.invalidate(str(error))
            raise

    def advance_to(self, at_ps: int) -> None:
        """Advance to an arrival or deadline, never beyond unfinished work."""
        self._check_action()
        due = self._next_local_deadline_unchecked()
        if (
            type(at_ps) is not int
            or at_ps < self._now_ps
            or (due is not None and at_ps > due)
        ):
            self._reject("engine clock cannot rewind or skip a completion")
        delta_ps = at_ps - self._now_ps
        try:
            self.clock.advance_to(at_ps)
            self._now_ps = at_ps
            if delta_ps > 0 and self._paced_active:
                sleeper = (
                    None if self.composition is None else self.composition.pace_sleep
                ) or time.sleep
                sleeper(delta_ps / _PS_PER_SECOND)
                self._paced_sleeps_ps.append(delta_ps)
            for authority in self._shared_authorities:
                authority.on_time_reached(at_ps)
            for unresolved in list(self._dynamic_pending.values()):
                unresolved.driver.on_time_reached(at_ps)
            self._resolve_finished_dynamic_steps()
        except Exception as error:
            self.invalidate(str(error))
            raise

    def claim_publication(
        self,
        receipt: EngineStepReceipt,
        *,
        publisher: object,
        payload: object,
        record: StepRecord,
        result: StepResult,
    ) -> None:
        """Authorize one owner's projection inside the sole retirement callback."""
        self._check_live()
        pending = self._retiring
        if (
            pending is None
            or pending.receipt is not receipt
            or pending.record is not record
            or pending.result is not result
        ):
            self._reject("publication is outside its owned engine retirement")
        if any(owner is publisher for owner in pending.publishers):
            self._reject("engine owner already published this receipt")
        if not any(
            item.publisher is publisher and item.payload is payload
            for item in pending.publications
        ):
            self._reject(
                "engine publisher or prepared payload is not bound to this receipt"
            )
        try:
            self._check_values(pending)
        except Exception as error:
            self.invalidate(str(error))
            raise
        pending.publishers.append(publisher)

    def complete(
        self, receipt: EngineStepReceipt | DynamicEngineStepReceipt
    ) -> None:
        """Consume exactly the next due receipt and permit native publication."""
        self._check_action()
        target = (
            receipt.resolved_receipt
            if isinstance(receipt, DynamicEngineStepReceipt)
            else receipt
        )
        pending = (
            self._pending.get(target.engine_id)
            if isinstance(target, EngineStepReceipt)
            else None
        )
        if pending is None or pending.receipt is not target:
            self._reject("foreign or already consumed engine receipt")
        if (
            isinstance(receipt, DynamicEngineStepReceipt)
            and pending.dynamic_receipt is not receipt
        ):
            self._reject("foreign or already consumed engine receipt")
        next_pending = min(
            self._pending.values(),
            key=lambda item: (item.receipt.completed_at_ps, item.receipt.sequence),
        )
        if pending is not next_pending or target.completed_at_ps != self._now_ps:
            self._reject("engine retirement is early or out of due order")
        try:
            self._check_values(pending)
            pending.guard()
            self._check_values(pending)
            self._check_action()
            at_ps, token = self.clock.pop_next()
            if token is not pending.token or at_ps != self._now_ps:
                raise ValueError("foreign engine completion event")
            self._retiring = pending
            pending.publish(pending.result)
            self._check_live()
            self._check_values(pending)
            if len(pending.publishers) != len(pending.publications):
                raise ValueError("engine retirement omitted a bound publication")
            resource = ResourceRef(ResourceKind.GPU_WORK_QUEUE, target.engine_id)
            self._visits.append(
                QueueVisit(
                    "engine-service:" + target.engine_id,
                    "step-" + str(target.step_index),
                    resource,
                    target.submitted_at_ps,
                    target.submitted_at_ps,
                    target.submitted_at_ps,
                    at_ps,
                    at_ps,
                    stage="declared-whole-engine-service",
                )
            )
            self._event(target.engine_id, target.step_index, EventPhase.PROGRESS, at_ps)
            self._event(target.engine_id, target.step_index, EventPhase.COMPLETED, at_ps)
            self._results.append((target, deepcopy(pending.result)))
            del self._pending[target.engine_id]
            self._retiring = None
        except Exception as error:
            self.invalidate(str(error))
            raise

    @staticmethod
    def _check_values(pending: _PendingStep) -> None:
        if (
            value_snapshot(pending.receipt) != pending.receipt_state
            or value_snapshot(pending.record) != pending.record_state
            or value_snapshot(pending.result) != pending.result_state
        ):
            raise ValueError("pending engine receipt, input or price changed")
        if (
            pending.dynamic_receipt is not None
            and value_snapshot(pending.dynamic_receipt)
            != pending.dynamic_receipt_state
        ):
            raise ValueError("pending dynamic engine receipt values changed")
        for item in pending.publications:
            if (
                not any(owner is item.publisher for owner in pending.publishers)
                and value_snapshot(item.read_values(item.payload)) != item.state
            ):
                raise ValueError("pending engine prepared publication values changed")

    def complete_due(self) -> tuple[EngineStepReceipt, ...]:
        """Retire all existing same-time completions before new admissions."""
        self._check_action()
        self._resolve_finished_dynamic_steps()
        due = sorted(
            (
                item.receipt
                for item in self._pending.values()
                if item.receipt.completed_at_ps == self._now_ps
            ),
            key=lambda item: item.sequence,
        )
        for receipt in due:
            self.complete(receipt)
        return tuple(due)

    def close(self) -> None:
        if (
            self._failure is not None
            and not self._pending
            and not self._dynamic_pending
            and not len(self.clock)
        ):
            for authority in self._shared_authorities:
                try:
                    authority.abort()
                except BaseException:  # noqa: BLE001, S110
                    pass
            owner = getattr(self.clock, "_engine_step_owner", None)
            if callable(owner) and owner() is self:
                self._closed = True
                del self.clock._engine_step_owner
                return
        self._check_action()
        if self._pending or self._dynamic_pending:
            self._reject("pending engine work cannot be cancelled or reset (CORE-69)")
        failures: list[str] = []
        for authority in self._shared_authorities:
            try:
                authority.close()
            except Exception as error:  # noqa: BLE001
                failures.append(str(error))
        self._closed = True
        del self.clock._engine_step_owner
        if failures:
            self.invalidate("; ".join(failures))
            raise RuntimeError("shared engine resource close failed: " + "; ".join(failures))


class EngineCancellationAuthority:
    """Sole exact-once authority for pending-step cancellation, reset and failure abort."""

    authority = INDEPENDENT_CANCELLATION_AUTHORITY

    def __init__(self, runtime: EngineStepRuntime) -> None:
        if not isinstance(runtime, EngineStepRuntime):
            raise TypeError("EngineCancellationAuthority requires an EngineStepRuntime")
        if (
            runtime.composition is None
            or not runtime.composition.allow_pending_cancellation
        ):
            raise NotImplementedError(
                "pending-step cancellation requires IndependentCompositionPolicy(allow_pending_cancellation=True) (CORE-69)"
            )
        existing = getattr(runtime, "_cancellation_authority", None)
        if existing is not None:
            raise ValueError(
                "engine runtime already has a cancellation authority (CORE-69)"
            )
        self.runtime = runtime
        self.clock = runtime.clock
        runtime._cancellation_authority = self
        self._registered_engines: set[str] = set()
        self._staged_cancellations: dict[tuple[str, str], _StagedCancellation] = {}
        self._resolutions: dict[tuple[str, str], CancellationResolution] = {}
        self._terminal_events: list[tuple[str, str, str, int]] = []
        self._staged_resets: dict[str, list[_StagedReset]] = {}
        self._reset_resolutions: list[ResetResolution] = []
        self._failure_record: EngineFailureRecoveryRecord | None = None

    @property
    def registered_engines(self) -> frozenset[str]:
        return frozenset(self._registered_engines)

    @property
    def resolutions(self) -> tuple[CancellationResolution, ...]:
        return tuple(self._resolutions.values())

    @property
    def reset_resolutions(self) -> tuple[ResetResolution, ...]:
        return tuple(self._reset_resolutions)

    @property
    def failure_records(self) -> tuple[EngineFailureRecoveryRecord, ...]:
        return () if self._failure_record is None else (self._failure_record,)

    def register_engine(self, engine_id: str) -> None:
        if not isinstance(engine_id, str) or not engine_id.strip():
            raise ValueError("engine_id must be a nonblank string (CORE-69)")
        self._registered_engines.add(engine_id)

    def validate_owner(
        self,
        *,
        engine_id: str,
        runtime: EngineStepRuntime,
        clock: VirtualClock,
    ) -> None:
        if runtime is not self.runtime or clock is not self.clock:
            raise RuntimeError(
                "cancellation authority belongs to a foreign runtime or clock (CORE-69)"
            )
        if engine_id not in self._registered_engines:
            raise RuntimeError(
                f"engine {engine_id!r} is not registered with this cancellation authority (CORE-69)"
            )

    def _require_registered(self, engine_id: str) -> None:
        if engine_id not in self._registered_engines:
            raise RuntimeError(
                f"foreign engine {engine_id!r} is not registered with this cancellation authority (CORE-69)"
            )

    @staticmethod
    def validate_request_id(request_id: object) -> str:
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError(
                "cancellation request_id must be a nonblank string (CORE-69)"
            )
        return request_id

    def has_staged_cancellation(self, engine_id: str, request_id: str) -> bool:
        return (engine_id, request_id) in self._staged_cancellations

    def staged_cancellation_for(
        self, engine_id: str, request_id: str
    ) -> _StagedCancellation | None:
        return self._staged_cancellations.get((engine_id, request_id))

    def resolution_for(
        self, engine_id: str, request_id: str
    ) -> CancellationResolution | None:
        return self._resolutions.get((engine_id, request_id))

    def terminal_resolution_count(
        self,
        *,
        engine_id: str | None = None,
        request_id: str | None = None,
    ) -> int:
        return sum(
            1
            for eng, req, _, _ in self._terminal_events
            if (engine_id is None or eng == engine_id)
            and (request_id is None or req == request_id)
        )

    def suppressed_metric_internal_ids(
        self, engine_id: str, step_index: int
    ) -> frozenset[str]:
        """Internal IDs scheduled in ``step_index`` cancelled strictly before ``t_due``."""
        return frozenset(
            item.internal_request_id
            for (eng, _), item in self._staged_cancellations.items()
            if eng == engine_id
            and item.step_index == step_index
            and item.is_scheduled_in_step
            and not item.due_race
            and item.internal_request_id is not None
        )

    def check_or_record_duplicate(
        self, engine_id: str, request_id: str
    ) -> bool:
        """Increment duplicate counter and return True if already staged or resolved."""
        self._require_registered(engine_id)
        self.validate_request_id(request_id)
        key = (engine_id, request_id)
        staged = self._staged_cancellations.get(key)
        if staged is not None:
            staged.duplicate_ignored_count += 1
            return True
        existing = self._resolutions.get(key)
        if existing is not None:
            from dataclasses import replace

            self._resolutions[key] = replace(
                existing,
                duplicate_ignored_count=existing.duplicate_ignored_count + 1,
            )
            return True
        return False

    def stage_cancellation(
        self,
        *,
        engine_id: str,
        request_id: str,
        internal_request_id: str | None,
        step_index: int | None,
        due_race: bool,
        is_scheduled_in_step: bool,
        stage_kind: str = "engine_step",
    ) -> None:
        self._require_registered(engine_id)
        self.validate_request_id(request_id)
        if self.runtime.failure is not None:
            raise RuntimeError(
                "independent engine runtime is poisoned: " + self.runtime.failure
            )
        key = (engine_id, request_id)
        if key in self._staged_cancellations or key in self._resolutions:
            raise RuntimeError("duplicate cancellation reached stage_cancellation")
        self._staged_cancellations[key] = _StagedCancellation(
            engine_id=engine_id,
            request_id=request_id,
            internal_request_id=internal_request_id,
            first_requested_at_ps=self.clock.now_ps,
            step_index=step_index,
            due_race=due_race,
            is_scheduled_in_step=is_scheduled_in_step,
            stage_kind=stage_kind,
            duplicate_ignored_count=0,
        )

    def resolve_immediate(
        self,
        *,
        engine_id: str,
        request_id: str,
        internal_request_id: str | None,
        outcome: str,
        step_index: int | None = None,
        cache_released_at_ps: int | None = None,
    ) -> CancellationResolution:
        self._require_registered(engine_id)
        self.validate_request_id(request_id)
        if self.runtime.failure is not None:
            raise RuntimeError(
                "independent engine runtime is poisoned: " + self.runtime.failure
            )
        key = (engine_id, request_id)
        if key in self._staged_cancellations or key in self._resolutions:
            raise RuntimeError("duplicate cancellation reached resolve_immediate")
        now_ps = self.clock.now_ps
        resolution = CancellationResolution(
            authority=self.authority,
            engine_id=engine_id,
            request_id=request_id,
            internal_request_id=internal_request_id,
            outcome=outcome,
            first_requested_at_ps=now_ps,
            resolved_at_ps=now_ps,
            step_index=step_index,
            cache_released_at_ps=cache_released_at_ps,
            duplicate_ignored_count=0,
        )
        self._resolutions[key] = resolution
        self._terminal_events.append((engine_id, request_id, outcome, now_ps))
        return resolution

    def pop_staged_for_engine(
        self,
        engine_id: str,
        *,
        due_race: bool | None = None,
        stage_kind: str | None = "engine_step",
    ) -> tuple[_StagedCancellation, ...]:
        self._require_registered(engine_id)
        matched_keys = [
            key
            for key, item in self._staged_cancellations.items()
            if key[0] == engine_id
            and (due_race is None or item.due_race is due_race)
            and (stage_kind is None or item.stage_kind == stage_kind)
        ]
        return tuple(self._staged_cancellations.pop(key) for key in matched_keys)

    def commit_staged_resolution(
        self,
        staged: _StagedCancellation,
        *,
        outcome: str,
        resolved_at_ps: int,
        cache_released_at_ps: int | None,
    ) -> CancellationResolution:
        key = (staged.engine_id, staged.request_id)
        if key in self._resolutions:
            raise RuntimeError("staged cancellation was already terminally resolved")
        resolution = CancellationResolution(
            authority=self.authority,
            engine_id=staged.engine_id,
            request_id=staged.request_id,
            internal_request_id=staged.internal_request_id,
            outcome=outcome,
            first_requested_at_ps=staged.first_requested_at_ps,
            resolved_at_ps=resolved_at_ps,
            step_index=staged.step_index,
            cache_released_at_ps=cache_released_at_ps,
            duplicate_ignored_count=staged.duplicate_ignored_count,
        )
        self._resolutions[key] = resolution
        self._terminal_events.append(
            (staged.engine_id, staged.request_id, outcome, resolved_at_ps)
        )
        return resolution

    def stage_reset(
        self,
        *,
        engine_id: str,
        operation: str,
        step_index: int,
        reset_running_requests: bool = False,
        reset_connector: bool = False,
    ) -> None:
        self._require_registered(engine_id)
        if self.runtime.failure is not None:
            raise RuntimeError(
                "independent engine runtime is poisoned: " + self.runtime.failure
            )
        if operation not in RESET_OPERATIONS:
            raise ValueError(f"unsupported reset operation {operation!r}")
        self._staged_resets.setdefault(engine_id, []).append(
            _StagedReset(
                engine_id=engine_id,
                operation=operation,
                requested_at_ps=self.clock.now_ps,
                step_index=step_index,
                reset_running_requests=reset_running_requests,
                reset_connector=reset_connector,
            )
        )

    def pop_staged_resets(self, engine_id: str) -> tuple[_StagedReset, ...]:
        self._require_registered(engine_id)
        items = self._staged_resets.pop(engine_id, [])
        return tuple(items)

    def record_reset_resolution(
        self,
        *,
        engine_id: str,
        operation: str,
        requested_at_ps: int,
        resolved_at_ps: int,
        step_index: int | None,
        deferred_from_pending: bool,
        succeeded: bool,
        reset_running_requests: bool = False,
        reset_connector: bool = False,
    ) -> ResetResolution:
        self._require_registered(engine_id)
        res = ResetResolution(
            authority=self.authority,
            engine_id=engine_id,
            operation=operation,
            requested_at_ps=requested_at_ps,
            resolved_at_ps=resolved_at_ps,
            step_index=step_index,
            deferred_from_pending=deferred_from_pending,
            succeeded=succeeded,
            reset_running_requests=reset_running_requests,
            reset_connector=reset_connector,
        )
        self._reset_resolutions.append(res)
        return res

    def abort_pending_on_failure(self, reason: str) -> EngineFailureRecoveryRecord:
        """Resolve all pending engine receipts once on failure and poison retry."""
        if self._failure_record is not None:
            return self._failure_record
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("failure abort reason must be a nonblank string (CORE-69)")
        now_ps = self.clock.now_ps
        aborted_steps: list[tuple[str, int]] = []
        for engine_id, pending in sorted(self.runtime._pending.items()):
            aborted_steps.append((engine_id, pending.receipt.step_index))
        for engine_id, unresolved in sorted(self.runtime._dynamic_pending.items()):
            aborted_steps.append((engine_id, unresolved.dynamic_receipt.step_index))
        aborted_engines = tuple(sorted({eng for eng, _ in aborted_steps}))

        while len(self.clock):
            self.clock.pop_next()
        self.runtime._pending.clear()
        self.runtime._dynamic_pending.clear()
        self.runtime._retiring = None
        self._staged_resets.clear()

        for key in list(self._staged_cancellations):
            staged = self._staged_cancellations.pop(key)
            self.commit_staged_resolution(
                staged,
                outcome="aborted_on_failure",
                resolved_at_ps=now_ps,
                cache_released_at_ps=None,
            )

        shared_count = len(self.runtime._shared_authorities)
        self.runtime.invalidate(reason)
        self._failure_record = EngineFailureRecoveryRecord(
            authority=self.authority,
            failed_at_ps=now_ps,
            reason=reason,
            aborted_engine_ids=aborted_engines,
            aborted_step_indices=tuple(aborted_steps),
            shared_authorities_aborted=shared_count,
        )
        return self._failure_record
