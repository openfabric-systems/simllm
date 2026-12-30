"""Complete-tuple mechanistic BatchKernelService for compact device models."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Any

from simllm.compute.device_model import (
    SIGNED_128_MAX,
    SIGNED_128_MIN,
    DeviceModel,
    DeviceResourceAxis,
    DeviceResourceRegistry,
    DeviceServiceEntry,
    ExactRate,
    ResourceAxisClass,
    ThroughputRateTimebase,
    _bounded_integer,
    _fail,
    _fields,
    _object,
    _sha256,
    _string,
)

PS_PER_SECOND = 1_000_000_000_000


def _check_tuple(value: object, path: str) -> tuple[Any, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{path}: in-memory contract requires a tuple")
    return value


def _check_signed_128_int(value: int, path: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{path}: expected integer")
    if value < SIGNED_128_MIN or value > SIGNED_128_MAX:
        _fail(path, "outside the signed 128-bit domain")
    return value


def _check_signed_128_fraction(value: Fraction, path: str) -> Fraction:
    _check_signed_128_int(value.numerator, f"{path}.numerator")
    _check_signed_128_int(value.denominator, f"{path}.denominator")
    return value


def _fraction_to_exact_rate(value: Fraction, path: str) -> ExactRate:
    _check_signed_128_fraction(value, path)
    if value.numerator < 0:
        _fail(path, "must be nonnegative")
    return ExactRate(value.numerator, value.denominator)


def _exact_rate_to_fraction(rate: ExactRate, path: str) -> Fraction:
    if not isinstance(rate, ExactRate):
        raise TypeError(f"{path}: expected ExactRate")
    return _check_signed_128_fraction(
        Fraction(rate.numerator, rate.denominator),
        path,
    )


def _compare_fractions_signed_128(lhs: Fraction, rhs: Fraction, path: str) -> int:
    left_cross = _check_signed_128_int(
        lhs.numerator * rhs.denominator,
        f"{path}.left_cross_product",
    )
    right_cross = _check_signed_128_int(
        rhs.numerator * lhs.denominator,
        f"{path}.right_cross_product",
    )
    if left_cross < right_cross:
        return -1
    if left_cross > right_cross:
        return 1
    return 0


class ServiceReleaseMode(str, Enum):
    """Closed reservation release policies for resolved device service requests."""

    WORK_FINISH = "work-finish"
    EXTERNAL_FRONTIER = "external-frontier"


def _release_mode_from_obj(value: object, path: str) -> ServiceReleaseMode:
    raw = _string(value, path)
    try:
        return ServiceReleaseMode(raw)
    except ValueError as exc:
        raise ValueError(
            f"{path}: expected 'work-finish' or 'external-frontier'"
        ) from exc


@dataclass(frozen=True, slots=True)
class ResolvedDeviceServiceRequest:
    """One immutable subject bound to an exact compact device service entry."""

    subject_key: str
    service_entry_id: str
    release_mode: ServiceReleaseMode = ServiceReleaseMode.WORK_FINISH

    def __post_init__(self) -> None:
        _string(self.subject_key, "ResolvedDeviceServiceRequest.subject_key")
        _string(self.service_entry_id, "ResolvedDeviceServiceRequest.service_entry_id")
        if not isinstance(self.release_mode, ServiceReleaseMode):
            raise TypeError(
                "ResolvedDeviceServiceRequest.release_mode: expected ServiceReleaseMode"
            )

    def to_obj(self) -> dict[str, Any]:
        return {
            "subject_key": self.subject_key,
            "service_entry_id": self.service_entry_id,
            "release_mode": self.release_mode.value,
        }

    @classmethod
    def from_obj(
        cls,
        value: object,
        path: str = "resolved_device_service_request",
    ) -> ResolvedDeviceServiceRequest:
        payload = _object(value, path)
        _fields(payload, path, {"subject_key", "service_entry_id", "release_mode"})
        return cls(
            subject_key=_string(payload["subject_key"], f"{path}.subject_key"),
            service_entry_id=_string(
                payload["service_entry_id"], f"{path}.service_entry_id"
            ),
            release_mode=_release_mode_from_obj(
                payload["release_mode"], f"{path}.release_mode"
            ),
        )


@dataclass(frozen=True, slots=True)
class RuntimeResidentState:
    """Resumable per-entry resident state ordered by (admission_sequence, subject_key)."""

    admission_sequence: int
    subject_key: str
    service_entry_id: str
    release_mode: ServiceReleaseMode
    current_epoch_index: int
    started_at_ps: int
    remaining_demands: tuple[ExactRate, ...]

    def __post_init__(self) -> None:
        _bounded_integer(
            self.admission_sequence,
            "RuntimeResidentState.admission_sequence",
            nonnegative=True,
        )
        _string(self.subject_key, "RuntimeResidentState.subject_key")
        _string(self.service_entry_id, "RuntimeResidentState.service_entry_id")
        if not isinstance(self.release_mode, ServiceReleaseMode):
            raise TypeError(
                "RuntimeResidentState.release_mode: expected ServiceReleaseMode"
            )
        _bounded_integer(
            self.current_epoch_index,
            "RuntimeResidentState.current_epoch_index",
            nonnegative=True,
        )
        _bounded_integer(
            self.started_at_ps,
            "RuntimeResidentState.started_at_ps",
            nonnegative=True,
        )
        _check_tuple(self.remaining_demands, "RuntimeResidentState.remaining_demands")
        for index, demand in enumerate(self.remaining_demands):
            if not isinstance(demand, ExactRate):
                raise TypeError(
                    f"RuntimeResidentState.remaining_demands[{index}]: expected ExactRate"
                )

    @property
    def order_key(self) -> tuple[int, str]:
        return self.admission_sequence, self.subject_key

    def to_obj(self) -> dict[str, Any]:
        return {
            "admission_sequence": self.admission_sequence,
            "subject_key": self.subject_key,
            "service_entry_id": self.service_entry_id,
            "release_mode": self.release_mode.value,
            "current_epoch_index": self.current_epoch_index,
            "started_at_ps": self.started_at_ps,
            "remaining_demands": [item.to_obj() for item in self.remaining_demands],
        }


@dataclass(frozen=True, slots=True)
class DeviceServiceSnapshot:
    """Compute-owned immutable snapshot excluding runtime composition cursors."""

    device_instance_id: str
    device_model_sha256: str
    registry_sha256: str
    resident_states: tuple[RuntimeResidentState, ...] = ()

    def __post_init__(self) -> None:
        _string(self.device_instance_id, "DeviceServiceSnapshot.device_instance_id")
        _sha256(self.device_model_sha256, "DeviceServiceSnapshot.device_model_sha256")
        _sha256(self.registry_sha256, "DeviceServiceSnapshot.registry_sha256")
        _check_tuple(self.resident_states, "DeviceServiceSnapshot.resident_states")
        keys: list[tuple[int, str]] = []
        subjects: list[str] = []
        sequences: list[int] = []
        for index, state in enumerate(self.resident_states):
            if not isinstance(state, RuntimeResidentState):
                raise TypeError(
                    f"DeviceServiceSnapshot.resident_states[{index}]: "
                    "expected RuntimeResidentState"
                )
            keys.append(state.order_key)
            subjects.append(state.subject_key)
            sequences.append(state.admission_sequence)
        if len(subjects) != len(set(subjects)):
            _fail(
                "DeviceServiceSnapshot.resident_states",
                "duplicate subject_key is not allowed",
            )
        if len(sequences) != len(set(sequences)):
            _fail(
                "DeviceServiceSnapshot.resident_states",
                "duplicate admission_sequence is not allowed",
            )
        if tuple(keys) != tuple(sorted(keys)):
            _fail(
                "DeviceServiceSnapshot.resident_states",
                "must be sorted by (admission_sequence, subject_key)",
            )

    def to_obj(self) -> dict[str, Any]:
        return {
            "device_instance_id": self.device_instance_id,
            "device_model_sha256": self.device_model_sha256,
            "registry_sha256": self.registry_sha256,
            "resident_states": [state.to_obj() for state in self.resident_states],
        }


@dataclass(frozen=True, slots=True)
class ServiceFact:
    """One externally visible integer-picosecond epoch boundary record."""

    subject_key: str
    epoch_index: int
    submitted_at: int
    eligible_at: int
    started_at: int
    work_finished_at: int
    finished_at: int
    completed_at: int

    def __post_init__(self) -> None:
        _string(self.subject_key, "ServiceFact.subject_key")
        _bounded_integer(self.epoch_index, "ServiceFact.epoch_index", nonnegative=True)
        for name in (
            "submitted_at",
            "eligible_at",
            "started_at",
            "work_finished_at",
            "finished_at",
            "completed_at",
        ):
            _bounded_integer(getattr(self, name), f"ServiceFact.{name}", nonnegative=True)
        if not (
            self.submitted_at
            <= self.eligible_at
            <= self.started_at
            <= self.work_finished_at
            <= self.finished_at
            <= self.completed_at
        ):
            _fail(
                "ServiceFact",
                "timestamps must satisfy submitted_at <= eligible_at <= started_at "
                "<= work_finished_at <= finished_at <= completed_at",
            )

    def to_obj(self) -> dict[str, Any]:
        return {
            "subject_key": self.subject_key,
            "epoch_index": self.epoch_index,
            "submitted_at": self.submitted_at,
            "eligible_at": self.eligible_at,
            "started_at": self.started_at,
            "work_finished_at": self.work_finished_at,
            "finished_at": self.finished_at,
            "completed_at": self.completed_at,
        }


@dataclass(frozen=True, slots=True)
class DeviceAccounting:
    """Aligned exact conservation ledger across all registry resource axes."""

    registry_sha256: str
    admitted_throughput: tuple[ExactRate, ...]
    served_throughput: tuple[ExactRate, ...]
    acquired_reservations: tuple[int, ...]
    released_reservations: tuple[int, ...]
    held_reservation_ps: tuple[int, ...]

    def __post_init__(self) -> None:
        _sha256(self.registry_sha256, "DeviceAccounting.registry_sha256")
        for name in ("admitted_throughput", "served_throughput"):
            vec = _check_tuple(getattr(self, name), f"DeviceAccounting.{name}")
            for index, item in enumerate(vec):
                if not isinstance(item, ExactRate):
                    raise TypeError(
                        f"DeviceAccounting.{name}[{index}]: expected ExactRate"
                    )
        for name in (
            "acquired_reservations",
            "released_reservations",
            "held_reservation_ps",
        ):
            vec = _check_tuple(getattr(self, name), f"DeviceAccounting.{name}")
            for index, item in enumerate(vec):
                _bounded_integer(
                    item,
                    f"DeviceAccounting.{name}[{index}]",
                    nonnegative=True,
                )
        lengths = {
            len(self.admitted_throughput),
            len(self.served_throughput),
            len(self.acquired_reservations),
            len(self.released_reservations),
            len(self.held_reservation_ps),
        }
        if len(lengths) != 1:
            _fail(
                "DeviceAccounting",
                "all accounting vectors must align to one registry axis count",
            )

    def to_obj(self) -> dict[str, Any]:
        return {
            "registry_sha256": self.registry_sha256,
            "admitted_throughput": [item.to_obj() for item in self.admitted_throughput],
            "served_throughput": [item.to_obj() for item in self.served_throughput],
            "acquired_reservations": list(self.acquired_reservations),
            "released_reservations": list(self.released_reservations),
            "held_reservation_ps": list(self.held_reservation_ps),
        }


@dataclass(frozen=True, slots=True)
class BatchKernelServiceResult:
    """Pure output of one complete-tuple BatchKernelService evaluation."""

    service_facts: tuple[ServiceFact, ...]
    device_accounting: DeviceAccounting
    next_snapshot: DeviceServiceSnapshot

    def __post_init__(self) -> None:
        _check_tuple(self.service_facts, "BatchKernelServiceResult.service_facts")
        for index, fact in enumerate(self.service_facts):
            if not isinstance(fact, ServiceFact):
                raise TypeError(
                    f"BatchKernelServiceResult.service_facts[{index}]: expected ServiceFact"
                )
        if not isinstance(self.device_accounting, DeviceAccounting):
            raise TypeError(
                "BatchKernelServiceResult.device_accounting: expected DeviceAccounting"
            )
        if not isinstance(self.next_snapshot, DeviceServiceSnapshot):
            raise TypeError(
                "BatchKernelServiceResult.next_snapshot: expected DeviceServiceSnapshot"
            )

    def to_obj(self) -> dict[str, Any]:
        return {
            "service_facts": [fact.to_obj() for fact in self.service_facts],
            "device_accounting": self.device_accounting.to_obj(),
            "next_snapshot": self.next_snapshot.to_obj(),
        }


@dataclass
class _ActiveBatchResident:
    request_index: int
    subject_key: str
    entry: DeviceServiceEntry
    lifetime_reservations: tuple[int, ...]
    first_started_at: int
    epoch_index: int
    epoch_started_at: int
    remaining: list[Fraction]
    axis_done_at: Fraction
    floor_done_at: Fraction

    @property
    def throughput_exhausted(self) -> bool:
        return all(value.numerator == 0 for value in self.remaining)

    def boundary_ps(self) -> int:
        later = (
            self.axis_done_at
            if _compare_fractions_signed_128(
                self.axis_done_at,
                self.floor_done_at,
                "epoch_boundary",
            )
            >= 0
            else self.floor_done_at
        )
        return _bounded_integer(math.ceil(later), "epoch_boundary_ps", nonnegative=True)


class BatchKernelService:
    """Pure complete-tuple device service evaluator under independent-resource-v1."""

    def __init__(
        self,
        device_model: DeviceModel,
        *,
        device_model_sha256: str,
        registry_sha256: str,
        clock_domains_hz: Mapping[str, int] | None = None,
    ) -> None:
        if not isinstance(device_model, DeviceModel):
            raise TypeError("device_model: expected DeviceModel")
        _sha256(device_model_sha256, "device_model_sha256")
        _sha256(registry_sha256, "registry_sha256")
        device_model.validate_registry_sha256(registry_sha256)
        if (
            device_model.interaction_contract.interaction_law
            != "independent-resource-v1"
            or device_model.interaction_contract.interaction_terms
        ):
            _fail(
                "BatchKernelService.interaction_contract",
                "version 1 accepts only independent-resource-v1 with empty terms",
            )

        self.device_model = device_model
        self.device_model_sha256 = device_model_sha256
        self.registry_sha256 = registry_sha256
        self.registry: DeviceResourceRegistry = device_model.resource_registry
        self._axes: tuple[DeviceResourceAxis, ...] = self.registry.axes
        self._active_axis_mask: tuple[bool, ...] = tuple(
            axis.axis_id in set(self.registry.active_axis_ids) for axis in self._axes
        )
        self._max_resident_entries = device_model.model_limits.max_resident_entries

        clocks: dict[str, int] = {}
        for domain_id, hz in (clock_domains_hz or {}).items():
            _string(domain_id, "clock_domains_hz.key")
            _bounded_integer(hz, f"clock_domains_hz[{domain_id!r}]", positive=True)
            clocks[domain_id] = hz
        self.clock_domains_hz = clocks

        throughput_rates_per_ps: list[Fraction | None] = []
        reservation_capacities: list[int | None] = []
        for axis in self._axes:
            if axis.axis_class is ResourceAxisClass.THROUGHPUT:
                assert axis.rate is not None
                base_rate = _exact_rate_to_fraction(
                    axis.rate,
                    f"axis[{axis.axis_id!r}].rate",
                )
                if axis.throughput_timebase is ThroughputRateTimebase.WALL_PS:
                    rate_per_ps = base_rate
                else:
                    assert axis.clock_domain_id is not None
                    if axis.clock_domain_id not in clocks:
                        _fail(
                            f"axis[{axis.axis_id!r}].clock_domain_id",
                            f"missing clock frequency for domain {axis.clock_domain_id!r}",
                        )
                    rate_per_ps = _check_signed_128_fraction(
                        base_rate * Fraction(clocks[axis.clock_domain_id], PS_PER_SECOND),
                        f"axis[{axis.axis_id!r}].rate_per_ps",
                    )
                throughput_rates_per_ps.append(rate_per_ps)
                reservation_capacities.append(None)
            elif axis.axis_class is ResourceAxisClass.RESIDENCY:
                throughput_rates_per_ps.append(None)
                reservation_capacities.append(axis.residency_capacity)
            else:
                throughput_rates_per_ps.append(None)
                reservation_capacities.append(axis.exclusive_capacity)

        self._throughput_rates_per_ps = tuple(throughput_rates_per_ps)
        self._reservation_capacities = tuple(reservation_capacities)

        entries_by_id: dict[str, DeviceServiceEntry] = {}
        lifetime_by_id: dict[str, tuple[int, ...]] = {}
        for record in device_model.service_entries:
            entry = record.entry
            entries_by_id[record.service_entry_id] = entry
            maxima = [0] * len(self._axes)
            for epoch in entry.epochs:
                for axis_idx, (axis, is_active, val) in enumerate(
                    zip(
                        self._axes,
                        self._active_axis_mask,
                        epoch.resource_vector.values,
                        strict=True,
                    )
                ):
                    if not is_active or val == 0:
                        continue
                    if axis.axis_class is ResourceAxisClass.THROUGHPUT:
                        rate_ps = self._throughput_rates_per_ps[axis_idx]
                        if rate_ps is None or rate_ps.numerator <= 0:
                            _fail(
                                f"axis[{axis.axis_id!r}]",
                                "positive throughput demand requires positive capacity",
                            )
                    else:
                        cap = self._reservation_capacities[axis_idx]
                        if cap is None or cap <= 0:
                            _fail(
                                f"axis[{axis.axis_id!r}]",
                                "positive reservation demand requires positive capacity",
                            )
                        maxima[axis_idx] = max(maxima[axis_idx], val)
            lifetime_by_id[record.service_entry_id] = tuple(maxima)

        self._entries_by_id = entries_by_id
        self._lifetime_reservations_by_id = lifetime_by_id

    def initial_snapshot(self, device_instance_id: str) -> DeviceServiceSnapshot:
        """Construct an empty compute-owned snapshot for one device instance."""

        return DeviceServiceSnapshot(
            device_instance_id=device_instance_id,
            device_model_sha256=self.device_model_sha256,
            registry_sha256=self.registry_sha256,
            resident_states=(),
        )

    def entry_for_id(self, service_entry_id: str) -> DeviceServiceEntry:
        entry = self._entries_by_id.get(service_entry_id)
        if entry is None:
            _fail(
                "service_entry_id",
                f"unknown service entry {service_entry_id!r} in model "
                f"{self.device_model.device_model_id!r}",
            )
        return entry

    def lifetime_reservations_for_id(self, service_entry_id: str) -> tuple[int, ...]:
        self.entry_for_id(service_entry_id)
        return self._lifetime_reservations_by_id[service_entry_id]

    def preflight_request(self, request: ResolvedDeviceServiceRequest) -> None:
        """Reject invalid release modes, unknown entries, or over-capacity maxima."""

        if not isinstance(request, ResolvedDeviceServiceRequest):
            raise TypeError("request: expected ResolvedDeviceServiceRequest")
        if request.release_mode is not ServiceReleaseMode.WORK_FINISH:
            _fail(
                "ResolvedDeviceServiceRequest.release_mode",
                "BatchKernelService accepts only 'work-finish'",
            )
        lifetime = self.lifetime_reservations_for_id(request.service_entry_id)
        for axis_idx, (axis, required) in enumerate(
            zip(self._axes, lifetime, strict=True)
        ):
            if axis.axis_class is ResourceAxisClass.THROUGHPUT:
                continue
            cap = self._reservation_capacities[axis_idx]
            assert cap is not None
            if required > cap:
                _fail(
                    f"ResolvedDeviceServiceRequest({request.subject_key!r})",
                    f"lifetime reservation {required} on axis {axis.axis_id!r} "
                    f"exceeds capacity {cap}",
                )

    def _epoch_throughput_demands(
        self,
        entry: DeviceServiceEntry,
        epoch_index: int,
    ) -> list[Fraction]:
        vec = entry.epochs[epoch_index].resource_vector
        demands: list[Fraction] = []
        for axis, is_active, raw in zip(
            self._axes,
            self._active_axis_mask,
            vec.values,
            strict=True,
        ):
            if is_active and axis.axis_class is ResourceAxisClass.THROUGHPUT and raw > 0:
                demands.append(Fraction(raw, 1))
            else:
                demands.append(Fraction(0, 1))
        return demands

    def dispatch_batch(
        self,
        requests: tuple[ResolvedDeviceServiceRequest, ...],
        common_start_ps: int,
        snapshot: DeviceServiceSnapshot,
    ) -> BatchKernelServiceResult:
        """Purely evaluate one complete co-runnable request tuple."""

        _check_tuple(requests, "dispatch_batch.requests")
        _bounded_integer(common_start_ps, "dispatch_batch.common_start_ps", nonnegative=True)
        if not isinstance(snapshot, DeviceServiceSnapshot):
            raise TypeError("dispatch_batch.snapshot: expected DeviceServiceSnapshot")
        if snapshot.device_model_sha256 != self.device_model_sha256:
            _fail(
                "dispatch_batch.snapshot.device_model_sha256",
                "does not match BatchKernelService device model digest",
            )
        if snapshot.registry_sha256 != self.registry_sha256:
            _fail(
                "dispatch_batch.snapshot.registry_sha256",
                "does not match BatchKernelService registry digest",
            )
        if snapshot.resident_states:
            _fail(
                "dispatch_batch.snapshot.resident_states",
                "version 1 BatchKernelService requires empty input resident_states",
            )

        seen_subjects: set[str] = set()
        for index, request in enumerate(requests):
            if not isinstance(request, ResolvedDeviceServiceRequest):
                raise TypeError(
                    f"dispatch_batch.requests[{index}]: expected ResolvedDeviceServiceRequest"
                )
            if request.subject_key in seen_subjects:
                _fail(
                    "dispatch_batch.requests",
                    f"duplicate subject_key {request.subject_key!r}",
                )
            seen_subjects.add(request.subject_key)
            self.preflight_request(request)

        axis_count = len(self._axes)
        admitted_tp = [Fraction(0, 1) for _ in range(axis_count)]
        served_tp = [Fraction(0, 1) for _ in range(axis_count)]
        acquired_res = [0] * axis_count
        released_res = [0] * axis_count
        held_res_ps = [0] * axis_count
        current_held = [0] * axis_count

        pending: list[tuple[int, ResolvedDeviceServiceRequest, DeviceServiceEntry, tuple[int, ...]]] = [
            (
                idx,
                req,
                self.entry_for_id(req.service_entry_id),
                self.lifetime_reservations_for_id(req.service_entry_id),
            )
            for idx, req in enumerate(requests)
        ]
        active: list[_ActiveBatchResident] = []
        facts_by_request: list[list[ServiceFact]] = [[] for _ in requests]

        t_now = Fraction(common_start_ps, 1)
        while pending or active:
            if t_now.denominator == 1:
                now_int = _bounded_integer(t_now.numerator, "t_now", nonnegative=True)
                progressed = True
                while progressed:
                    progressed = False
                    survivors: list[_ActiveBatchResident] = []
                    for item in active:
                        if item.throughput_exhausted and item.boundary_ps() <= now_int:
                            progressed = True
                            submitted_at = (
                                common_start_ps
                                if item.epoch_index == 0
                                else item.epoch_started_at
                            )
                            eligible_at = submitted_at
                            facts_by_request[item.request_index].append(
                                ServiceFact(
                                    subject_key=item.subject_key,
                                    epoch_index=item.epoch_index,
                                    submitted_at=submitted_at,
                                    eligible_at=eligible_at,
                                    started_at=item.epoch_started_at,
                                    work_finished_at=now_int,
                                    finished_at=now_int,
                                    completed_at=now_int,
                                )
                            )
                            next_epoch_idx = item.epoch_index + 1
                            if next_epoch_idx < len(item.entry.epochs):
                                next_demands = self._epoch_throughput_demands(
                                    item.entry,
                                    next_epoch_idx,
                                )
                                for axis_idx, dem in enumerate(next_demands):
                                    admitted_tp[axis_idx] = _check_signed_128_fraction(
                                        admitted_tp[axis_idx] + dem,
                                        f"admitted_throughput[{axis_idx}]",
                                    )
                                floor_ps = (
                                    item.entry.epochs[next_epoch_idx].fixed_floor_ps or 0
                                )
                                item.epoch_index = next_epoch_idx
                                item.epoch_started_at = now_int
                                item.remaining = next_demands
                                item.axis_done_at = t_now
                                item.floor_done_at = Fraction(
                                    _bounded_integer(
                                        now_int + floor_ps,
                                        "floor_done_at",
                                        nonnegative=True,
                                    ),
                                    1,
                                )
                                survivors.append(item)
                            else:
                                lease_ps = _bounded_integer(
                                    now_int - item.first_started_at,
                                    "lease_duration_ps",
                                    nonnegative=True,
                                )
                                for axis_idx, held_units in enumerate(
                                    item.lifetime_reservations
                                ):
                                    if held_units == 0:
                                        continue
                                    current_held[axis_idx] -= held_units
                                    released_res[axis_idx] = _bounded_integer(
                                        released_res[axis_idx] + held_units,
                                        f"released_reservations[{axis_idx}]",
                                        nonnegative=True,
                                    )
                                    held_res_ps[axis_idx] = _bounded_integer(
                                        held_res_ps[axis_idx] + held_units * lease_ps,
                                        f"held_reservation_ps[{axis_idx}]",
                                        nonnegative=True,
                                    )
                        else:
                            survivors.append(item)
                    active = survivors

                    if pending and len(active) < self._max_resident_entries:
                        remaining_pending: list[
                            tuple[
                                int,
                                ResolvedDeviceServiceRequest,
                                DeviceServiceEntry,
                                tuple[int, ...],
                            ]
                        ] = []
                        for req_idx, req, entry, lifetime in pending:
                            if len(active) < self._max_resident_entries and all(
                                self._reservation_capacities[axis_idx] is None
                                or current_held[axis_idx] + lifetime[axis_idx]
                                <= self._reservation_capacities[axis_idx]  # type: ignore[operator]
                                for axis_idx in range(axis_count)
                            ):
                                progressed = True
                                for axis_idx, held_units in enumerate(lifetime):
                                    if held_units == 0:
                                        continue
                                    current_held[axis_idx] += held_units
                                    acquired_res[axis_idx] = _bounded_integer(
                                        acquired_res[axis_idx] + held_units,
                                        f"acquired_reservations[{axis_idx}]",
                                        nonnegative=True,
                                    )
                                init_demands = self._epoch_throughput_demands(entry, 0)
                                for axis_idx, dem in enumerate(init_demands):
                                    admitted_tp[axis_idx] = _check_signed_128_fraction(
                                        admitted_tp[axis_idx] + dem,
                                        f"admitted_throughput[{axis_idx}]",
                                    )
                                floor_ps = entry.epochs[0].fixed_floor_ps or 0
                                active.append(
                                    _ActiveBatchResident(
                                        request_index=req_idx,
                                        subject_key=req.subject_key,
                                        entry=entry,
                                        lifetime_reservations=lifetime,
                                        first_started_at=now_int,
                                        epoch_index=0,
                                        epoch_started_at=now_int,
                                        remaining=init_demands,
                                        axis_done_at=t_now,
                                        floor_done_at=Fraction(
                                            _bounded_integer(
                                                now_int + floor_ps,
                                                "floor_done_at",
                                                nonnegative=True,
                                            ),
                                            1,
                                        ),
                                    )
                                )
                            else:
                                remaining_pending.append((req_idx, req, entry, lifetime))
                        pending = remaining_pending

            if not active and not pending:
                break
            if not active:
                raise RuntimeError(
                    "BatchKernelService reached dead state with unscheduled requests"
                )

            t_next: Fraction | None = None
            contenders_by_axis: list[list[_ActiveBatchResident]] = [
                [] for _ in range(axis_count)
            ]
            shares_by_axis: list[Fraction | None] = [None] * axis_count

            for axis_idx in range(axis_count):
                rate_ps = self._throughput_rates_per_ps[axis_idx]
                if rate_ps is None:
                    continue
                contenders = [
                    item for item in active if item.remaining[axis_idx].numerator > 0
                ]
                if not contenders:
                    continue
                contenders_by_axis[axis_idx] = contenders
                share = _check_signed_128_fraction(
                    rate_ps / len(contenders),
                    f"axis_share[{axis_idx}]",
                )
                shares_by_axis[axis_idx] = share
                for item in contenders:
                    dt = _check_signed_128_fraction(
                        item.remaining[axis_idx] / share,
                        f"axis_dt[{axis_idx}]",
                    )
                    candidate = _check_signed_128_fraction(
                        t_now + dt,
                        f"axis_t_cand[{axis_idx}]",
                    )
                    if t_next is None or (
                        _compare_fractions_signed_128(candidate, t_next, "t_next_cmp")
                        < 0
                    ):
                        t_next = candidate

            for item in active:
                if item.throughput_exhausted:
                    boundary = Fraction(item.boundary_ps(), 1)
                    if (
                        _compare_fractions_signed_128(boundary, t_now, "boundary_gt_now")
                        > 0
                    ) and (
                        t_next is None
                        or _compare_fractions_signed_128(
                            boundary, t_next, "t_next_boundary_cmp"
                        )
                        < 0
                    ):
                        t_next = boundary

            if t_next is None or (
                _compare_fractions_signed_128(t_next, t_now, "t_next_progress") <= 0
            ):
                raise RuntimeError("BatchKernelService failed to advance virtual time")

            dt = _check_signed_128_fraction(t_next - t_now, "step_dt")
            for axis_idx in range(axis_count):
                contenders = contenders_by_axis[axis_idx]
                if not contenders:
                    continue
                share = shares_by_axis[axis_idx]
                assert share is not None
                consumed = _check_signed_128_fraction(share * dt, f"consumed[{axis_idx}]")
                for item in contenders:
                    was_exhausted = item.throughput_exhausted
                    rem = item.remaining[axis_idx]
                    if _compare_fractions_signed_128(consumed, rem, "consume_cmp") >= 0:
                        served_tp[axis_idx] = _check_signed_128_fraction(
                            served_tp[axis_idx] + rem,
                            f"served_throughput[{axis_idx}]",
                        )
                        item.remaining[axis_idx] = Fraction(0, 1)
                    else:
                        served_tp[axis_idx] = _check_signed_128_fraction(
                            served_tp[axis_idx] + consumed,
                            f"served_throughput[{axis_idx}]",
                        )
                        item.remaining[axis_idx] = _check_signed_128_fraction(
                            rem - consumed,
                            f"remaining[{axis_idx}]",
                        )
                    if not was_exhausted and item.throughput_exhausted:
                        item.axis_done_at = t_next

            t_now = t_next

        ordered_facts = tuple(
            fact for req_facts in facts_by_request for fact in req_facts
        )
        accounting = DeviceAccounting(
            registry_sha256=self.registry_sha256,
            admitted_throughput=tuple(
                _fraction_to_exact_rate(val, f"admitted_throughput[{idx}]")
                for idx, val in enumerate(admitted_tp)
            ),
            served_throughput=tuple(
                _fraction_to_exact_rate(val, f"served_throughput[{idx}]")
                for idx, val in enumerate(served_tp)
            ),
            acquired_reservations=tuple(acquired_res),
            released_reservations=tuple(released_res),
            held_reservation_ps=tuple(held_res_ps),
        )
        next_snapshot = DeviceServiceSnapshot(
            device_instance_id=snapshot.device_instance_id,
            device_model_sha256=snapshot.device_model_sha256,
            registry_sha256=snapshot.registry_sha256,
            resident_states=(),
        )
        result = BatchKernelServiceResult(
            service_facts=ordered_facts,
            device_accounting=accounting,
            next_snapshot=next_snapshot,
        )
        validate_batch_kernel_service_result(
            result,
            requests=requests,
            common_start_ps=common_start_ps,
            input_snapshot=snapshot,
            service=self,
        )
        return result


def validate_batch_kernel_service_result(
    result: BatchKernelServiceResult,
    *,
    requests: tuple[ResolvedDeviceServiceRequest, ...],
    common_start_ps: int,
    input_snapshot: DeviceServiceSnapshot,
    service: BatchKernelService,
) -> None:
    """Validate an entire BatchKernelServiceResult before atomic runtime adoption."""

    if not isinstance(result, BatchKernelServiceResult):
        raise TypeError("result: expected BatchKernelServiceResult")
    _check_tuple(requests, "requests")
    _bounded_integer(common_start_ps, "common_start_ps", nonnegative=True)
    if not isinstance(input_snapshot, DeviceServiceSnapshot):
        raise TypeError("input_snapshot: expected DeviceServiceSnapshot")
    if not isinstance(service, BatchKernelService):
        raise TypeError("service: expected BatchKernelService")

    next_snap = result.next_snapshot
    if (
        next_snap.device_instance_id != input_snapshot.device_instance_id
        or next_snap.device_model_sha256 != input_snapshot.device_model_sha256
        or next_snap.registry_sha256 != input_snapshot.registry_sha256
    ):
        _fail(
            "BatchKernelServiceResult.next_snapshot",
            "device, model, and registry identities must match input_snapshot",
        )
    if input_snapshot.resident_states or next_snap.resident_states:
        _fail(
            "BatchKernelServiceResult.next_snapshot.resident_states",
            "version 1 batch dispatch prohibits resident state leakage",
        )

    expected_facts_count = 0
    expected_admitted_tp = [Fraction(0, 1) for _ in service.registry.axes]
    expected_acquired_res = [0] * len(service.registry.axes)
    for request in requests:
        service.preflight_request(request)
        entry = service.entry_for_id(request.service_entry_id)
        expected_facts_count += len(entry.epochs)
        lifetime = service.lifetime_reservations_for_id(request.service_entry_id)
        for axis_idx, units in enumerate(lifetime):
            expected_acquired_res[axis_idx] = _bounded_integer(
                expected_acquired_res[axis_idx] + units,
                f"expected_acquired_reservations[{axis_idx}]",
                nonnegative=True,
            )
        for epoch_idx in range(len(entry.epochs)):
            for axis_idx, dem in enumerate(
                service._epoch_throughput_demands(entry, epoch_idx)
            ):
                expected_admitted_tp[axis_idx] = _check_signed_128_fraction(
                    expected_admitted_tp[axis_idx] + dem,
                    f"expected_admitted_throughput[{axis_idx}]",
                )

    if len(result.service_facts) != expected_facts_count:
        _fail(
            "BatchKernelServiceResult.service_facts",
            f"expected {expected_facts_count} contiguous epoch facts, "
            f"got {len(result.service_facts)}",
        )

    expected_held_ps = [0] * len(service.registry.axes)
    cursor = 0
    for request in requests:
        entry = service.entry_for_id(request.service_entry_id)
        lifetime = service.lifetime_reservations_for_id(request.service_entry_id)
        epoch_count = len(entry.epochs)
        subject_facts = result.service_facts[cursor : cursor + epoch_count]
        cursor += epoch_count
        prev_finish: int | None = None
        for expected_epoch, fact in enumerate(subject_facts):
            if fact.subject_key != request.subject_key:
                _fail(
                    "BatchKernelServiceResult.service_facts",
                    f"expected subject {request.subject_key!r}, got {fact.subject_key!r}",
                )
            if fact.epoch_index != expected_epoch:
                _fail(
                    "BatchKernelServiceResult.service_facts",
                    f"non-contiguous or reordered epoch index {fact.epoch_index} "
                    f"(expected {expected_epoch})",
                )
            if not (fact.work_finished_at == fact.finished_at == fact.completed_at):
                _fail(
                    "BatchKernelServiceResult.service_facts",
                    "ordinary batch facts require work_finished_at == finished_at == completed_at",
                )
            if expected_epoch == 0:
                if fact.submitted_at != common_start_ps or fact.eligible_at != common_start_ps:
                    _fail(
                        "BatchKernelServiceResult.service_facts",
                        "first epoch requires submitted_at == eligible_at == common_start_ps",
                    )
            else:
                assert prev_finish is not None
                if not (
                    fact.submitted_at == fact.eligible_at == fact.started_at == prev_finish
                ):
                    _fail(
                        "BatchKernelServiceResult.service_facts",
                        "later epoch requires submitted_at == eligible_at == started_at "
                        "== prior work_finished_at",
                    )
            prev_finish = fact.work_finished_at

        first_started = subject_facts[0].started_at
        final_completed = subject_facts[-1].completed_at
        lease_ps = _bounded_integer(
            final_completed - first_started,
            "validated_lease_ps",
            nonnegative=True,
        )
        for axis_idx, units in enumerate(lifetime):
            if units:
                expected_held_ps[axis_idx] = _bounded_integer(
                    expected_held_ps[axis_idx] + units * lease_ps,
                    f"expected_held_reservation_ps[{axis_idx}]",
                    nonnegative=True,
                )

    acc = result.device_accounting
    if acc.registry_sha256 != service.registry_sha256:
        _fail(
            "BatchKernelServiceResult.device_accounting.registry_sha256",
            "does not match service registry digest",
        )
    axis_count = len(service.registry.axes)
    if len(acc.admitted_throughput) != axis_count:
        _fail(
            "BatchKernelServiceResult.device_accounting",
            f"expected {axis_count} aligned axis values",
        )
    for axis_idx, axis in enumerate(service.registry.axes):
        if axis.axis_class is ResourceAxisClass.THROUGHPUT:
            if (
                acc.acquired_reservations[axis_idx] != 0
                or acc.released_reservations[axis_idx] != 0
                or acc.held_reservation_ps[axis_idx] != 0
            ):
                _fail(
                    "BatchKernelServiceResult.device_accounting",
                    f"throughput axis {axis.axis_id!r} must carry zero reservations",
                )
        else:
            zero_rate = ExactRate(0, 1)
            if (
                acc.admitted_throughput[axis_idx] != zero_rate
                or acc.served_throughput[axis_idx] != zero_rate
            ):
                _fail(
                    "BatchKernelServiceResult.device_accounting",
                    f"non-throughput axis {axis.axis_id!r} must carry zero throughput",
                )

    if acc.served_throughput != acc.admitted_throughput:
        _fail(
            "BatchKernelServiceResult.device_accounting",
            "served_throughput does not conserve admitted_throughput",
        )
    expected_rates = tuple(
        _fraction_to_exact_rate(val, f"expected_rate[{idx}]")
        for idx, val in enumerate(expected_admitted_tp)
    )
    if acc.admitted_throughput != expected_rates:
        _fail(
            "BatchKernelServiceResult.device_accounting.admitted_throughput",
            "disagrees with input service entries",
        )
    if acc.released_reservations != acc.acquired_reservations:
        _fail(
            "BatchKernelServiceResult.device_accounting",
            "released_reservations does not conserve acquired_reservations",
        )
    if acc.acquired_reservations != tuple(expected_acquired_res):
        _fail(
            "BatchKernelServiceResult.device_accounting.acquired_reservations",
            "disagrees with input service entries",
        )
    if acc.held_reservation_ps != tuple(expected_held_ps):
        _fail(
            "BatchKernelServiceResult.device_accounting.held_reservation_ps",
            "disagrees with realized lease durations",
        )


__all__ = [
    "BatchKernelService",
    "BatchKernelServiceResult",
    "DeviceAccounting",
    "DeviceServiceSnapshot",
    "ResolvedDeviceServiceRequest",
    "RuntimeResidentState",
    "ServiceFact",
    "ServiceReleaseMode",
    "validate_batch_kernel_service_result",
]
