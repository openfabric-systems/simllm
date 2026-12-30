"""Transactional later-arrival IncrementalDeviceService for compact device models."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, TypeAlias

from simllm.compute.batch_service import (
    PS_PER_SECOND,
    DeviceAccounting,
    DeviceServiceSnapshot,
    ResolvedDeviceServiceRequest,
    RuntimeResidentState,
    ServiceFact,
    ServiceReleaseMode,
    _check_signed_128_fraction,
    _check_tuple,
    _compare_fractions_signed_128,
    _exact_rate_to_fraction,
    _fraction_to_exact_rate,
)
from simllm.compute.device_model import (
    DeviceModel,
    DeviceResourceAxis,
    DeviceResourceRegistry,
    DeviceServiceEntry,
    ExactRate,
    ResourceAxisClass,
    ThroughputRateTimebase,
    _bounded_integer,
    _fail,
    _sha256,
    _string,
)


@dataclass(frozen=True, slots=True)
class Feasibility:
    """Pure admission feasibility result without mutating transaction state."""

    feasible: bool
    blocking_axis_ids: tuple[str, ...] = ()
    resident_limit_reached: bool = False

    def __post_init__(self) -> None:
        if type(self.feasible) is not bool:
            raise TypeError("Feasibility.feasible: expected boolean")
        if type(self.resident_limit_reached) is not bool:
            raise TypeError("Feasibility.resident_limit_reached: expected boolean")
        _check_tuple(self.blocking_axis_ids, "Feasibility.blocking_axis_ids")
        for idx, axis_id in enumerate(self.blocking_axis_ids):
            _string(axis_id, f"Feasibility.blocking_axis_ids[{idx}]")
        if self.feasible and (self.blocking_axis_ids or self.resident_limit_reached):
            _fail(
                "Feasibility",
                "feasible=True cannot carry blocking_axis_ids or resident_limit_reached",
            )
        if not self.feasible and not (
            self.blocking_axis_ids or self.resident_limit_reached
        ):
            _fail(
                "Feasibility",
                "feasible=False requires at least one blocking reason",
            )

    def to_obj(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "blocking_axis_ids": list(self.blocking_axis_ids),
            "resident_limit_reached": self.resident_limit_reached,
        }


@dataclass(frozen=True, slots=True, init=False)
class WorkFinishedEvent:
    """Closed final-epoch work-completion event for external-frontier leases."""

    kind: str
    subject_key: str
    epoch_index: int
    at_ps: int

    def __init__(
        self,
        *,
        subject_key: str,
        epoch_index: int,
        at_ps: int,
        kind: str = "work-finished",
    ) -> None:
        if kind != "work-finished":
            _fail("WorkFinishedEvent.kind", "must equal 'work-finished'")
        _string(subject_key, "WorkFinishedEvent.subject_key")
        _bounded_integer(epoch_index, "WorkFinishedEvent.epoch_index", nonnegative=True)
        _bounded_integer(at_ps, "WorkFinishedEvent.at_ps", nonnegative=True)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "subject_key", subject_key)
        object.__setattr__(self, "epoch_index", epoch_index)
        object.__setattr__(self, "at_ps", at_ps)

    def to_obj(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "subject_key": self.subject_key,
            "epoch_index": self.epoch_index,
            "at_ps": self.at_ps,
        }


@dataclass(frozen=True, slots=True, init=False)
class ServiceFactEvent:
    """Closed epoch completion event wrapping one strict ServiceFact."""

    kind: str
    fact: ServiceFact

    def __init__(
        self,
        *,
        fact: ServiceFact,
        kind: str = "service-fact",
    ) -> None:
        if kind != "service-fact":
            _fail("ServiceFactEvent.kind", "must equal 'service-fact'")
        if not isinstance(fact, ServiceFact):
            raise TypeError("ServiceFactEvent.fact: expected ServiceFact")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "fact", fact)

    def to_obj(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "fact": self.fact.to_obj(),
        }


DeviceServiceEvent: TypeAlias = WorkFinishedEvent | ServiceFactEvent


@dataclass
class _ActiveIncrementalResident:
    admission_sequence: int
    subject_key: str
    service_entry_id: str
    entry: DeviceServiceEntry
    release_mode: ServiceReleaseMode
    lifetime_reservations: tuple[int, ...]
    first_started_at: int
    epoch_index: int
    epoch_started_at: int
    remaining: list[Fraction]
    axis_done_at: Fraction
    floor_done_at: Fraction
    held_after_work_finish: bool = False
    work_finished_at: int | None = None

    @property
    def order_key(self) -> tuple[int, str]:
        return self.admission_sequence, self.subject_key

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

    def clone(self) -> _ActiveIncrementalResident:
        return _ActiveIncrementalResident(
            admission_sequence=self.admission_sequence,
            subject_key=self.subject_key,
            service_entry_id=self.service_entry_id,
            entry=self.entry,
            release_mode=self.release_mode,
            lifetime_reservations=self.lifetime_reservations,
            first_started_at=self.first_started_at,
            epoch_index=self.epoch_index,
            epoch_started_at=self.epoch_started_at,
            remaining=list(self.remaining),
            axis_done_at=self.axis_done_at,
            floor_done_at=self.floor_done_at,
            held_after_work_finish=self.held_after_work_finish,
            work_finished_at=self.work_finished_at,
        )

    def to_resident_state(self) -> RuntimeResidentState:
        return RuntimeResidentState(
            admission_sequence=self.admission_sequence,
            subject_key=self.subject_key,
            service_entry_id=self.service_entry_id,
            release_mode=self.release_mode,
            current_epoch_index=self.epoch_index,
            started_at_ps=self.epoch_started_at,
            remaining_demands=tuple(
                _fraction_to_exact_rate(val, f"remaining_demands[{idx}]")
                for idx, val in enumerate(self.remaining)
            ),
        )


class IncrementalDeviceService:
    """Transactional compact device service engine supporting mid-flight admissions."""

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
                "IncrementalDeviceService.interaction_contract",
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
        """Reject unknown service entries or over-capacity lifetime maxima."""

        if not isinstance(request, ResolvedDeviceServiceRequest):
            raise TypeError("request: expected ResolvedDeviceServiceRequest")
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

    def begin(
        self,
        snapshot: DeviceServiceSnapshot,
    ) -> IncrementalDeviceServiceTransaction:
        """Begin an isolated incremental transaction from ``snapshot`` alone."""

        if not isinstance(snapshot, DeviceServiceSnapshot):
            raise TypeError("begin.snapshot: expected DeviceServiceSnapshot")
        if snapshot.device_model_sha256 != self.device_model_sha256:
            _fail(
                "begin.snapshot.device_model_sha256",
                "does not match IncrementalDeviceService device model digest",
            )
        if snapshot.registry_sha256 != self.registry_sha256:
            _fail(
                "begin.snapshot.registry_sha256",
                "does not match IncrementalDeviceService registry digest",
            )
        return IncrementalDeviceServiceTransaction(self, snapshot)


class IncrementalDeviceServiceTransaction:
    """Isolated transaction supporting pure admissibility and incremental advance."""

    def __init__(
        self,
        service: IncrementalDeviceService,
        snapshot: DeviceServiceSnapshot,
    ) -> None:
        self._service = service
        self._input_snapshot = snapshot
        self._state = "open"
        axis_count = len(service._axes)
        self._admitted_tp: list[Fraction] = [Fraction(0, 1) for _ in range(axis_count)]
        self._served_tp: list[Fraction] = [Fraction(0, 1) for _ in range(axis_count)]
        self._acquired_res: list[int] = [0] * axis_count
        self._released_res: list[int] = [0] * axis_count
        self._held_res_ps: list[int] = [0] * axis_count
        self._current_held: list[int] = [0] * axis_count
        self._residents: list[_ActiveIncrementalResident] = []
        self._seen_subjects: set[str] = set()
        self._seen_sequences: set[int] = set()
        self._released_held_subjects: set[str] = set()
        self._current_time_ps = 0

        if snapshot.resident_states:
            self._rehydrate_from_snapshot(snapshot)

    def _rehydrate_from_snapshot(self, snapshot: DeviceServiceSnapshot) -> None:
        svc = self._service
        axis_count = len(svc._axes)
        if len(snapshot.resident_states) > svc._max_resident_entries:
            _fail(
                "begin.snapshot.resident_states",
                "exceeds device model max_resident_entries",
            )

        target_rem_by_subject: dict[str, list[Fraction]] = {}
        init_rem_by_subject: dict[str, list[Fraction]] = {}

        for state in snapshot.resident_states:
            entry = svc.entry_for_id(state.service_entry_id)
            if state.current_epoch_index >= len(entry.epochs):
                _fail(
                    f"begin.snapshot.resident_states[{state.subject_key!r}]",
                    "current_epoch_index out of range for service entry",
                )
            if len(state.remaining_demands) != axis_count:
                _fail(
                    f"begin.snapshot.resident_states[{state.subject_key!r}]",
                    "remaining_demands must align to registry axes",
                )
            lifetime = svc.lifetime_reservations_for_id(state.service_entry_id)
            for axis_idx, units in enumerate(lifetime):
                if units == 0:
                    continue
                cap = svc._reservation_capacities[axis_idx]
                assert cap is not None
                if self._current_held[axis_idx] + units > cap:
                    _fail(
                        "begin.snapshot.resident_states",
                        f"held reservations exceed capacity on axis "
                        f"{svc._axes[axis_idx].axis_id!r}",
                    )
                self._current_held[axis_idx] += units
                self._acquired_res[axis_idx] = _bounded_integer(
                    self._acquired_res[axis_idx] + units,
                    f"acquired_reservations[{axis_idx}]",
                    nonnegative=True,
                )

            for prior_ep in range(state.current_epoch_index):
                prior_dems = svc._epoch_throughput_demands(entry, prior_ep)
                for axis_idx, dem in enumerate(prior_dems):
                    self._admitted_tp[axis_idx] = _check_signed_128_fraction(
                        self._admitted_tp[axis_idx] + dem,
                        f"admitted_throughput[{axis_idx}]",
                    )
                    self._served_tp[axis_idx] = _check_signed_128_fraction(
                        self._served_tp[axis_idx] + dem,
                        f"served_throughput[{axis_idx}]",
                    )

            epoch_init = svc._epoch_throughput_demands(entry, state.current_epoch_index)
            rem_fracs: list[Fraction] = []
            for axis_idx, (rate_obj, init_dem) in enumerate(
                zip(state.remaining_demands, epoch_init, strict=True)
            ):
                rem_f = _exact_rate_to_fraction(
                    rate_obj,
                    f"remaining_demands[{axis_idx}]",
                )
                if _compare_fractions_signed_128(rem_f, init_dem, "rem_le_init") > 0:
                    _fail(
                        f"begin.snapshot.resident_states[{state.subject_key!r}]",
                        f"remaining demand exceeds epoch demand on axis "
                        f"{svc._axes[axis_idx].axis_id!r}",
                    )
                rem_fracs.append(rem_f)
                self._admitted_tp[axis_idx] = _check_signed_128_fraction(
                    self._admitted_tp[axis_idx] + init_dem,
                    f"admitted_throughput[{axis_idx}]",
                )
                consumed = _check_signed_128_fraction(
                    init_dem - rem_f,
                    f"served_delta[{axis_idx}]",
                )
                self._served_tp[axis_idx] = _check_signed_128_fraction(
                    self._served_tp[axis_idx] + consumed,
                    f"served_throughput[{axis_idx}]",
                )

            target_rem_by_subject[state.subject_key] = rem_fracs
            init_rem_by_subject[state.subject_key] = epoch_init

        inferred_now_ps = self._infer_snapshot_time_ps(
            snapshot.resident_states,
            init_rem_by_subject,
            target_rem_by_subject,
        )
        self._current_time_ps = inferred_now_ps
        now_frac = Fraction(inferred_now_ps, 1)

        for state in snapshot.resident_states:
            entry = svc.entry_for_id(state.service_entry_id)
            lifetime = svc.lifetime_reservations_for_id(state.service_entry_id)
            rem_fracs = list(target_rem_by_subject[state.subject_key])
            floor_ps = entry.epochs[state.current_epoch_index].fixed_floor_ps or 0
            floor_done = Fraction(
                _bounded_integer(
                    state.started_at_ps + floor_ps,
                    "floor_done_at",
                    nonnegative=True,
                ),
                1,
            )
            exhausted = all(val.numerator == 0 for val in rem_fracs)
            is_final = state.current_epoch_index + 1 == len(entry.epochs)
            held_after_finish = (
                exhausted
                and is_final
                and state.release_mode is ServiceReleaseMode.EXTERNAL_FRONTIER
                and inferred_now_ps >= state.started_at_ps + floor_ps
            )
            self._residents.append(
                _ActiveIncrementalResident(
                    admission_sequence=state.admission_sequence,
                    subject_key=state.subject_key,
                    service_entry_id=state.service_entry_id,
                    entry=entry,
                    release_mode=state.release_mode,
                    lifetime_reservations=lifetime,
                    first_started_at=state.started_at_ps,
                    epoch_index=state.current_epoch_index,
                    epoch_started_at=state.started_at_ps,
                    remaining=rem_fracs,
                    axis_done_at=now_frac,
                    floor_done_at=floor_done,
                    held_after_work_finish=held_after_finish,
                    work_finished_at=(
                        inferred_now_ps if held_after_finish else None
                    ),
                )
            )
            self._seen_subjects.add(state.subject_key)
            self._seen_sequences.add(state.admission_sequence)

        self._residents.sort(key=lambda item: item.order_key)

    def _infer_snapshot_time_ps(
        self,
        states: tuple[RuntimeResidentState, ...],
        init_by_subject: Mapping[str, list[Fraction]],
        target_by_subject: Mapping[str, list[Fraction]],
    ) -> int:
        """Recover the exact integer checkpoint timestamp from resident states."""

        svc = self._service
        axis_count = len(svc._axes)
        max_started = max(s.started_at_ps for s in states)
        if all(
            target_by_subject[s.subject_key] == init_by_subject[s.subject_key]
            for s in states
        ):
            return max_started

        # Exact piecewise-linear replay from earliest started_at_ps across current residents.
        sim_rem: dict[str, list[Fraction]] = {}
        by_start: dict[int, list[RuntimeResidentState]] = {}
        for s in states:
            by_start.setdefault(s.started_at_ps, []).append(s)
        starts_sorted = sorted(by_start)
        t_cur = Fraction(starts_sorted[0], 1)

        start_idx = 0
        while True:
            if (
                t_cur.denominator == 1
                and start_idx < len(starts_sorted)
                and t_cur.numerator == starts_sorted[start_idx]
            ):
                for s in by_start[starts_sorted[start_idx]]:
                    sim_rem[s.subject_key] = list(init_by_subject[s.subject_key])
                start_idx += 1

            if (
                len(sim_rem) == len(states)
                and t_cur.denominator == 1
                and t_cur.numerator >= max_started
                and all(
                    sim_rem[s.subject_key] == target_by_subject[s.subject_key]
                    for s in states
                )
            ):
                return t_cur.numerator

            next_start: Fraction | None = (
                Fraction(starts_sorted[start_idx], 1)
                if start_idx < len(starts_sorted)
                else None
            )

            shares: list[Fraction | None] = [None] * axis_count
            contenders_by_axis: list[list[str]] = [[] for _ in range(axis_count)]
            t_next: Fraction | None = next_start

            for axis_idx in range(axis_count):
                rate_ps = svc._throughput_rates_per_ps[axis_idx]
                if rate_ps is None:
                    continue
                contenders = [
                    subj for subj, rem in sim_rem.items() if rem[axis_idx].numerator > 0
                ]
                if not contenders:
                    continue
                contenders_by_axis[axis_idx] = contenders
                share = _check_signed_128_fraction(
                    rate_ps / len(contenders),
                    f"rehydrate_share[{axis_idx}]",
                )
                shares[axis_idx] = share
                for subj in contenders:
                    # Candidate 1: axis exhaustion
                    dt_zero = _check_signed_128_fraction(
                        sim_rem[subj][axis_idx] / share,
                        "rehydrate_dt_zero",
                    )
                    cand_zero = _check_signed_128_fraction(
                        t_cur + dt_zero,
                        "rehydrate_cand_zero",
                    )
                    if t_next is None or (
                        _compare_fractions_signed_128(cand_zero, t_next, "rehydrate_cmp")
                        < 0
                    ):
                        t_next = cand_zero
                    # Candidate 2: hitting exact target remaining on this axis
                    targ = target_by_subject[subj][axis_idx]
                    if (
                        _compare_fractions_signed_128(
                            targ, sim_rem[subj][axis_idx], "rehydrate_targ_cmp"
                        )
                        < 0
                    ):
                        dt_targ = _check_signed_128_fraction(
                            (sim_rem[subj][axis_idx] - targ) / share,
                            "rehydrate_dt_targ",
                        )
                        cand_targ = _check_signed_128_fraction(
                            t_cur + dt_targ,
                            "rehydrate_cand_targ",
                        )
                        if t_next is None or (
                            _compare_fractions_signed_128(
                                cand_targ, t_next, "rehydrate_cmp2"
                            )
                            < 0
                        ):
                            t_next = cand_targ

            if t_next is None or (
                _compare_fractions_signed_128(t_next, t_cur, "rehydrate_prog") <= 0
            ):
                break

            dt = _check_signed_128_fraction(t_next - t_cur, "rehydrate_dt")
            overshot = False
            for axis_idx in range(axis_count):
                contenders = contenders_by_axis[axis_idx]
                if not contenders:
                    continue
                share = shares[axis_idx]
                assert share is not None
                consumed = _check_signed_128_fraction(share * dt, "rehydrate_consumed")
                for subj in contenders:
                    new_val = _check_signed_128_fraction(
                        sim_rem[subj][axis_idx] - consumed,
                        "rehydrate_new_rem",
                    )
                    if new_val.numerator < 0:
                        new_val = Fraction(0, 1)
                    sim_rem[subj][axis_idx] = new_val
                    if (
                        len(sim_rem) == len(states)
                        and _compare_fractions_signed_128(
                            new_val,
                            target_by_subject[subj][axis_idx],
                            "rehydrate_overshoot",
                        )
                        < 0
                    ):
                        overshot = True
            t_cur = t_next
            if overshot:
                break

        # Fallback when an earlier contender exited prior to snapshot: use latest-started entry.
        latest_states = [s for s in states if s.started_at_ps == max_started]
        inferred = max_started
        for s in latest_states:
            for axis_idx in range(axis_count):
                rate_ps = svc._throughput_rates_per_ps[axis_idx]
                if rate_ps is None:
                    continue
                consumed = init_by_subject[s.subject_key][axis_idx] - (
                    target_by_subject[s.subject_key][axis_idx]
                )
                if consumed.numerator > 0:
                    active_cnt = sum(
                        1
                        for item in states
                        if init_by_subject[item.subject_key][axis_idx].numerator > 0
                    )
                    share = rate_ps / max(1, active_cnt)
                    dt_est = math.ceil(consumed / share)
                    inferred = max(inferred, max_started + dt_est)
        return _bounded_integer(inferred, "snapshot_inferred_time_ps", nonnegative=True)

    @property
    def current_time_ps(self) -> int:
        return self._current_time_ps

    @property
    def state(self) -> str:
        return self._state

    @property
    def has_held_subjects(self) -> bool:
        return any(item.held_after_work_finish for item in self._residents)

    @property
    def held_subject_keys(self) -> tuple[str, ...]:
        return tuple(
            item.subject_key
            for item in self._residents
            if item.held_after_work_finish
        )

    @property
    def active_subject_keys(self) -> tuple[str, ...]:
        return tuple(
            item.subject_key
            for item in self._residents
            if not item.held_after_work_finish
        )

    def _require_open(self, method: str) -> None:
        if self._state != "open":
            raise RuntimeError(
                f"IncrementalDeviceServiceTransaction.{method}() requires open "
                f"transaction (state={self._state!r})"
            )

    def admissible(
        self,
        request: ResolvedDeviceServiceRequest,
        now_ps: int,
    ) -> Feasibility:
        """Pure feasibility query without mutating transaction state."""

        self._require_open("admissible")
        if not isinstance(request, ResolvedDeviceServiceRequest):
            raise TypeError("admissible.request: expected ResolvedDeviceServiceRequest")
        _bounded_integer(now_ps, "admissible.now_ps", nonnegative=True)
        if now_ps < self._current_time_ps:
            _fail(
                "admissible.now_ps",
                f"now_ps ({now_ps}) precedes transaction current_time_ps "
                f"({self._current_time_ps})",
            )

        lifetime = self._service.lifetime_reservations_for_id(request.service_entry_id)
        blocking: list[str] = []
        for axis_idx, (axis, required) in enumerate(
            zip(self._service._axes, lifetime, strict=True)
        ):
            if axis.axis_class is ResourceAxisClass.THROUGHPUT or required == 0:
                continue
            cap = self._service._reservation_capacities[axis_idx]
            assert cap is not None
            if self._current_held[axis_idx] + required > cap:
                blocking.append(axis.axis_id)

        limit_reached = len(self._residents) >= self._service._max_resident_entries
        feasible = not blocking and not limit_reached
        return Feasibility(
            feasible=feasible,
            blocking_axis_ids=tuple(blocking),
            resident_limit_reached=limit_reached,
        )

    def dispatch_granted(
        self,
        request: ResolvedDeviceServiceRequest,
        admission_sequence: int,
        now_ps: int,
    ) -> None:
        """Atomically admit and reserve one runtime-granted request at ``now_ps``."""

        self._require_open("dispatch_granted")
        if not isinstance(request, ResolvedDeviceServiceRequest):
            raise TypeError(
                "dispatch_granted.request: expected ResolvedDeviceServiceRequest"
            )
        _bounded_integer(
            admission_sequence,
            "dispatch_granted.admission_sequence",
            nonnegative=True,
        )
        _bounded_integer(now_ps, "dispatch_granted.now_ps", nonnegative=True)
        if now_ps != self._current_time_ps:
            _fail(
                "dispatch_granted.now_ps",
                f"must equal transaction current_time_ps ({self._current_time_ps}), "
                f"got {now_ps}",
            )
        if request.subject_key in self._seen_subjects:
            _fail(
                "dispatch_granted.request.subject_key",
                f"duplicate subject_key {request.subject_key!r}",
            )
        if admission_sequence in self._seen_sequences:
            _fail(
                "dispatch_granted.admission_sequence",
                f"duplicate admission_sequence {admission_sequence}",
            )

        self._service.preflight_request(request)
        feas = self.admissible(request, now_ps)
        if not feas.feasible:
            _fail(
                f"dispatch_granted({request.subject_key!r})",
                f"request is not currently admissible (blocking={feas.blocking_axis_ids}, "
                f"resident_limit_reached={feas.resident_limit_reached})",
            )

        entry = self._service.entry_for_id(request.service_entry_id)
        lifetime = self._service.lifetime_reservations_for_id(request.service_entry_id)
        for axis_idx, units in enumerate(lifetime):
            if units == 0:
                continue
            self._current_held[axis_idx] += units
            self._acquired_res[axis_idx] = _bounded_integer(
                self._acquired_res[axis_idx] + units,
                f"acquired_reservations[{axis_idx}]",
                nonnegative=True,
            )

        init_demands = self._service._epoch_throughput_demands(entry, 0)
        for axis_idx, dem in enumerate(init_demands):
            self._admitted_tp[axis_idx] = _check_signed_128_fraction(
                self._admitted_tp[axis_idx] + dem,
                f"admitted_throughput[{axis_idx}]",
            )

        floor_ps = entry.epochs[0].fixed_floor_ps or 0
        now_frac = Fraction(now_ps, 1)
        self._residents.append(
            _ActiveIncrementalResident(
                admission_sequence=admission_sequence,
                subject_key=request.subject_key,
                service_entry_id=request.service_entry_id,
                entry=entry,
                release_mode=request.release_mode,
                lifetime_reservations=lifetime,
                first_started_at=now_ps,
                epoch_index=0,
                epoch_started_at=now_ps,
                remaining=init_demands,
                axis_done_at=now_frac,
                floor_done_at=Fraction(
                    _bounded_integer(
                        now_ps + floor_ps,
                        "floor_done_at",
                        nonnegative=True,
                    ),
                    1,
                ),
            )
        )
        self._residents.sort(key=lambda item: item.order_key)
        self._seen_subjects.add(request.subject_key)
        self._seen_sequences.add(admission_sequence)

    def peek_next_event_ps(self) -> int | None:
        """Return the earliest future internal epoch event timestamp without mutating."""

        if self._state not in {"open", "prepared", "committed"}:
            raise RuntimeError(
                "peek_next_event_ps() is invalid on an aborted transaction"
            )
        active = [r.clone() for r in self._residents if not r.held_after_work_finish]
        if not active:
            return None

        svc = self._service
        axis_count = len(svc._axes)
        t_now = Fraction(self._current_time_ps, 1)

        while active:
            if t_now.denominator == 1:
                now_int = _bounded_integer(t_now.numerator, "peek_now", nonnegative=True)
                for item in active:
                    if item.throughput_exhausted and item.boundary_ps() <= now_int:
                        return now_int

            t_next: Fraction | None = None
            contenders_by_axis: list[list[_ActiveIncrementalResident]] = [
                [] for _ in range(axis_count)
            ]
            shares_by_axis: list[Fraction | None] = [None] * axis_count

            for axis_idx in range(axis_count):
                rate_ps = svc._throughput_rates_per_ps[axis_idx]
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
                    f"peek_axis_share[{axis_idx}]",
                )
                shares_by_axis[axis_idx] = share
                for item in contenders:
                    dt = _check_signed_128_fraction(
                        item.remaining[axis_idx] / share,
                        f"peek_axis_dt[{axis_idx}]",
                    )
                    candidate = _check_signed_128_fraction(
                        t_now + dt,
                        f"peek_axis_t_cand[{axis_idx}]",
                    )
                    if t_next is None or (
                        _compare_fractions_signed_128(candidate, t_next, "peek_cmp") < 0
                    ):
                        t_next = candidate

            for item in active:
                if item.throughput_exhausted:
                    boundary = Fraction(item.boundary_ps(), 1)
                    if (
                        _compare_fractions_signed_128(boundary, t_now, "peek_b_gt_now")
                        > 0
                    ) and (
                        t_next is None
                        or _compare_fractions_signed_128(
                            boundary, t_next, "peek_b_cmp"
                        )
                        < 0
                    ):
                        t_next = boundary

            if t_next is None or (
                _compare_fractions_signed_128(t_next, t_now, "peek_prog") <= 0
            ):
                raise RuntimeError(
                    "IncrementalDeviceService failed to compute next internal event"
                )

            dt = _check_signed_128_fraction(t_next - t_now, "peek_step_dt")
            for axis_idx in range(axis_count):
                contenders = contenders_by_axis[axis_idx]
                if not contenders:
                    continue
                share = shares_by_axis[axis_idx]
                assert share is not None
                consumed = _check_signed_128_fraction(share * dt, "peek_consumed")
                for item in contenders:
                    was_exhausted = item.throughput_exhausted
                    rem = item.remaining[axis_idx]
                    if _compare_fractions_signed_128(consumed, rem, "peek_rem_cmp") >= 0:
                        item.remaining[axis_idx] = Fraction(0, 1)
                    else:
                        item.remaining[axis_idx] = _check_signed_128_fraction(
                            rem - consumed,
                            "peek_rem_sub",
                        )
                    if not was_exhausted and item.throughput_exhausted:
                        item.axis_done_at = t_next

            t_now = t_next

        return None

    def advance(self, to_ps: int) -> tuple[DeviceServiceEvent, ...]:
        """Advance logical device time monotonically to ``to_ps`` and emit ordered events."""

        self._require_open("advance")
        _bounded_integer(to_ps, "advance.to_ps", nonnegative=True)
        if to_ps < self._current_time_ps:
            _fail(
                "advance.to_ps",
                f"non-monotone advance to {to_ps} < current_time_ps "
                f"({self._current_time_ps})",
            )

        svc = self._service
        axis_count = len(svc._axes)
        t_now = Fraction(self._current_time_ps, 1)
        t_target = Fraction(to_ps, 1)
        emitted: list[tuple[int, int, int, int, DeviceServiceEvent]] = []

        while True:
            if t_now.denominator == 1:
                now_int = _bounded_integer(t_now.numerator, "t_now", nonnegative=True)
                progressed = True
                while progressed:
                    progressed = False
                    survivors: list[_ActiveIncrementalResident] = []
                    for item in self._residents:
                        if item.held_after_work_finish:
                            survivors.append(item)
                            continue
                        if item.throughput_exhausted and item.boundary_ps() <= now_int:
                            progressed = True
                            next_epoch_idx = item.epoch_index + 1
                            is_final_epoch = next_epoch_idx == len(item.entry.epochs)
                            if (
                                is_final_epoch
                                and item.release_mode
                                is ServiceReleaseMode.EXTERNAL_FRONTIER
                            ):
                                item.held_after_work_finish = True
                                item.work_finished_at = now_int
                                emitted.append(
                                    (
                                        now_int,
                                        item.admission_sequence,
                                        item.epoch_index,
                                        0,
                                        WorkFinishedEvent(
                                            subject_key=item.subject_key,
                                            epoch_index=item.epoch_index,
                                            at_ps=now_int,
                                        ),
                                    )
                                )
                                survivors.append(item)
                            else:
                                fact = ServiceFact(
                                    subject_key=item.subject_key,
                                    epoch_index=item.epoch_index,
                                    submitted_at=item.epoch_started_at,
                                    eligible_at=item.epoch_started_at,
                                    started_at=item.epoch_started_at,
                                    work_finished_at=now_int,
                                    finished_at=now_int,
                                    completed_at=now_int,
                                )
                                emitted.append(
                                    (
                                        now_int,
                                        item.admission_sequence,
                                        item.epoch_index,
                                        1,
                                        ServiceFactEvent(fact=fact),
                                    )
                                )
                                if not is_final_epoch:
                                    next_demands = svc._epoch_throughput_demands(
                                        item.entry,
                                        next_epoch_idx,
                                    )
                                    for axis_idx, dem in enumerate(next_demands):
                                        self._admitted_tp[axis_idx] = (
                                            _check_signed_128_fraction(
                                                self._admitted_tp[axis_idx] + dem,
                                                f"admitted_throughput[{axis_idx}]",
                                            )
                                        )
                                    floor_ps = (
                                        item.entry.epochs[next_epoch_idx].fixed_floor_ps
                                        or 0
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
                                        self._current_held[axis_idx] -= held_units
                                        self._released_res[axis_idx] = _bounded_integer(
                                            self._released_res[axis_idx] + held_units,
                                            f"released_reservations[{axis_idx}]",
                                            nonnegative=True,
                                        )
                                        self._held_res_ps[axis_idx] = _bounded_integer(
                                            self._held_res_ps[axis_idx]
                                            + held_units * lease_ps,
                                            f"held_reservation_ps[{axis_idx}]",
                                            nonnegative=True,
                                        )
                        else:
                            survivors.append(item)
                    self._residents = survivors

            if _compare_fractions_signed_128(t_now, t_target, "advance_done_cmp") >= 0:
                break

            active = [r for r in self._residents if not r.held_after_work_finish]
            if not active:
                t_now = t_target
                continue

            t_next: Fraction = t_target
            contenders_by_axis: list[list[_ActiveIncrementalResident]] = [
                [] for _ in range(axis_count)
            ]
            shares_by_axis: list[Fraction | None] = [None] * axis_count

            for axis_idx in range(axis_count):
                rate_ps = svc._throughput_rates_per_ps[axis_idx]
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
                    if (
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
                        and _compare_fractions_signed_128(
                            boundary, t_next, "t_next_boundary_cmp"
                        )
                        < 0
                    ):
                        t_next = boundary

            if _compare_fractions_signed_128(t_next, t_now, "t_next_progress") <= 0:
                raise RuntimeError(
                    "IncrementalDeviceServiceTransaction failed to advance virtual time"
                )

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
                        self._served_tp[axis_idx] = _check_signed_128_fraction(
                            self._served_tp[axis_idx] + rem,
                            f"served_throughput[{axis_idx}]",
                        )
                        item.remaining[axis_idx] = Fraction(0, 1)
                    else:
                        self._served_tp[axis_idx] = _check_signed_128_fraction(
                            self._served_tp[axis_idx] + consumed,
                            f"served_throughput[{axis_idx}]",
                        )
                        item.remaining[axis_idx] = _check_signed_128_fraction(
                            rem - consumed,
                            f"remaining[{axis_idx}]",
                        )
                    if not was_exhausted and item.throughput_exhausted:
                        item.axis_done_at = t_next

            t_now = t_next

        self._current_time_ps = to_ps
        emitted.sort(key=lambda row: row[:4])
        return tuple(row[4] for row in emitted)

    def release_held(
        self,
        subject_key: str,
        release_at_ps: int,
    ) -> ServiceFact:
        """Release one external-frontier held subject at ``release_at_ps == current_time_ps``."""

        self._require_open("release_held")
        _string(subject_key, "release_held.subject_key")
        _bounded_integer(release_at_ps, "release_held.release_at_ps", nonnegative=True)
        if subject_key in self._released_held_subjects:
            _fail(
                "release_held.subject_key",
                f"duplicate release_held call for {subject_key!r}",
            )

        target_idx: int | None = None
        for idx, item in enumerate(self._residents):
            if item.subject_key == subject_key:
                target_idx = idx
                break
        if target_idx is None:
            _fail(
                "release_held.subject_key",
                f"subject {subject_key!r} is not currently resident",
            )

        resident = self._residents[target_idx]
        if resident.release_mode is not ServiceReleaseMode.EXTERNAL_FRONTIER:
            _fail(
                "release_held.subject_key",
                f"subject {subject_key!r} uses release_mode "
                f"{resident.release_mode.value!r}, not 'external-frontier'",
            )
        if not resident.held_after_work_finish or resident.work_finished_at is None:
            _fail(
                "release_held.subject_key",
                f"subject {subject_key!r} has not emitted its final-epoch "
                "WorkFinishedEvent yet",
            )
        if release_at_ps != self._current_time_ps:
            _fail(
                "release_held.release_at_ps",
                f"release_at_ps ({release_at_ps}) must equal transaction "
                f"current_time_ps ({self._current_time_ps})",
            )
        if release_at_ps < resident.work_finished_at:
            _fail(
                "release_held.release_at_ps",
                f"release_at_ps ({release_at_ps}) cannot precede work_finished_at "
                f"({resident.work_finished_at})",
            )

        lease_ps = _bounded_integer(
            release_at_ps - resident.first_started_at,
            "held_lease_duration_ps",
            nonnegative=True,
        )
        for axis_idx, held_units in enumerate(resident.lifetime_reservations):
            if held_units == 0:
                continue
            self._current_held[axis_idx] -= held_units
            self._released_res[axis_idx] = _bounded_integer(
                self._released_res[axis_idx] + held_units,
                f"released_reservations[{axis_idx}]",
                nonnegative=True,
            )
            self._held_res_ps[axis_idx] = _bounded_integer(
                self._held_res_ps[axis_idx] + held_units * lease_ps,
                f"held_reservation_ps[{axis_idx}]",
                nonnegative=True,
            )

        del self._residents[target_idx]
        self._released_held_subjects.add(subject_key)
        return ServiceFact(
            subject_key=subject_key,
            epoch_index=resident.epoch_index,
            submitted_at=resident.epoch_started_at,
            eligible_at=resident.epoch_started_at,
            started_at=resident.epoch_started_at,
            work_finished_at=resident.work_finished_at,
            finished_at=release_at_ps,
            completed_at=release_at_ps,
        )

    def accounting(self) -> DeviceAccounting:
        """Return a read-only DeviceAccounting projection without mutating state."""

        return DeviceAccounting(
            registry_sha256=self._service.registry_sha256,
            admitted_throughput=tuple(
                _fraction_to_exact_rate(val, f"admitted_throughput[{idx}]")
                for idx, val in enumerate(self._admitted_tp)
            ),
            served_throughput=tuple(
                _fraction_to_exact_rate(val, f"served_throughput[{idx}]")
                for idx, val in enumerate(self._served_tp)
            ),
            acquired_reservations=tuple(self._acquired_res),
            released_reservations=tuple(self._released_res),
            held_reservation_ps=tuple(self._held_res_ps),
        )

    def checkpoint_snapshot(self) -> DeviceServiceSnapshot:
        """Return a read-only resumable DeviceServiceSnapshot at current_time_ps."""

        ordered = sorted(self._residents, key=lambda item: item.order_key)
        return DeviceServiceSnapshot(
            device_instance_id=self._input_snapshot.device_instance_id,
            device_model_sha256=self._input_snapshot.device_model_sha256,
            registry_sha256=self._input_snapshot.registry_sha256,
            resident_states=tuple(item.to_resident_state() for item in ordered),
        )

    def prepare(self) -> None:
        """Validate transaction quiescence and resource conservation before commit."""

        self._require_open("prepare")
        if self._residents:
            held = [r.subject_key for r in self._residents if r.held_after_work_finish]
            active = [
                r.subject_key for r in self._residents if not r.held_after_work_finish
            ]
            _fail(
                "IncrementalDeviceServiceTransaction.prepare",
                f"transaction is not quiescent (active={active}, held={held})",
            )
        if any(val != 0 for val in self._current_held):
            _fail(
                "IncrementalDeviceServiceTransaction.prepare",
                "unreleased reservations remain at prepare()",
            )
        acc = self.accounting()
        if acc.served_throughput != acc.admitted_throughput:
            _fail(
                "IncrementalDeviceServiceTransaction.prepare",
                "served_throughput does not conserve admitted_throughput",
            )
        if acc.released_reservations != acc.acquired_reservations:
            _fail(
                "IncrementalDeviceServiceTransaction.prepare",
                "released_reservations does not conserve acquired_reservations",
            )
        for axis_idx, axis in enumerate(self._service._axes):
            if axis.axis_class is ResourceAxisClass.THROUGHPUT:
                if (
                    acc.acquired_reservations[axis_idx] != 0
                    or acc.released_reservations[axis_idx] != 0
                    or acc.held_reservation_ps[axis_idx] != 0
                ):
                    _fail(
                        "IncrementalDeviceServiceTransaction.prepare",
                        f"throughput axis {axis.axis_id!r} carries nonzero reservations",
                    )
            else:
                zero_rate = ExactRate(0, 1)
                if (
                    acc.admitted_throughput[axis_idx] != zero_rate
                    or acc.served_throughput[axis_idx] != zero_rate
                ):
                    _fail(
                        "IncrementalDeviceServiceTransaction.prepare",
                        f"non-throughput axis {axis.axis_id!r} carries nonzero throughput",
                    )
        self._state = "prepared"

    def commit(self) -> DeviceServiceSnapshot:
        """Infallibly commit a prepared quiescent transaction and return next snapshot."""

        if self._state != "prepared":
            raise RuntimeError(
                "IncrementalDeviceServiceTransaction.commit() requires prepare() first "
                f"(state={self._state!r})"
            )
        self._state = "committed"
        return DeviceServiceSnapshot(
            device_instance_id=self._input_snapshot.device_instance_id,
            device_model_sha256=self._input_snapshot.device_model_sha256,
            registry_sha256=self._input_snapshot.registry_sha256,
            resident_states=(),
        )

    def abort(self) -> None:
        """Discard staged transaction state without mutating any external snapshot."""

        if self._state == "committed":
            raise RuntimeError("cannot abort an already committed transaction")
        self._state = "aborted"
        self._residents.clear()


__all__ = [
    "DeviceServiceEvent",
    "Feasibility",
    "IncrementalDeviceService",
    "IncrementalDeviceServiceTransaction",
    "ServiceFactEvent",
    "WorkFinishedEvent",
]
