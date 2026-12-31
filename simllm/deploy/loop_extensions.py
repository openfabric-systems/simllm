"""Opt-in extensions for the framework-free surrogate serving loop.

Implements:
- ``DEPLOY-14``: Multi-pool surrogate session slice beneath ``simllm.core.pd_session``
  with ``RequestAdmissionGate`` as sole external-arrival authority and handoff
  completion as sole decode-eligibility authority.
- ``DEPLOY-15``: Priority-policy extensions behind the scheduler policy seam,
  gating reordering behind mandatory readiness and capacity checks.
- ``DEPLOY-16``: Prefix-salt and interpreter-pinning cache identity modes plus
  1-to-1 block-ID bijection comparison across KV lifecycle streams.
- ``DEPLOY-17``: Optional wall-timed request admission isolated from virtual
  timestamps and ``TTFT``/``TPOT``, checked under the adjacent-step boundary
  rule and aggregate batch-size band.
"""

from __future__ import annotations

import hashlib
import heapq
import pickle
import re
import struct
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import TYPE_CHECKING

from simllm.core import (
    BookkeepingLedger,
    BookkeepingScope,
    CreatedObjectKind,
    CreatedObjectRecord,
    CreatedObjectRef,
    DisaggregatedRequestTimeline,
    KvCacheAction,
    KvCacheWork,
    KvHandoffEvent,
    KvHandoffGeometry,
    KvHandoffPolicy,
    KvPoolSpec,
    ObjectOwner,
    OperationCorrelation,
    RequestBookkeeper,
    RequestPhase,
    ScheduledRequest,
    ServingPoolRole,
    StepRecord,
    StepResult,
    VirtualClock,
)
from simllm.deploy.estimator import EstimateStamp, EstimatorClass
from simllm.deploy.frontier import PointClass
from simllm.workload import AdmissionMode, RequestAdmissionGate

if TYPE_CHECKING:
    from simllm.deploy.loop import (
        LegacyStepSink,
        SurrogateKvOperation,
        SurrogateLoopConfig,
        SurrogateLoopResult,
        SurrogateRequest,
        SurrogateStepEmission,
    )

SURROGATE_PD_SESSION_SCHEMA = "simllm-surrogate-pd-session-v1"
CACHE_HASH_IMPLEMENTATIONS = ("cpython-pickle-sha256", "canonical-le64-sha256")
PD_ROUTING_POLICIES = ("round-robin", "least-loaded")
_PYTHON_VERSION_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?$")


def _nonblank_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    return value


def _exact_int(name: str, value: object, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


# ---------------------------------------------------------------------------
# DEPLOY-15: Priority-policy extensions behind the scheduler policy seam
# ---------------------------------------------------------------------------


class SurrogatePriorityExtensionKind(str, Enum):
    """Opt-in priority extensions beyond pinned native FCFS and PRIORITY."""

    SHORTEST_REMAINING_PROMPT = "shortest-remaining-prompt"
    AGING_PRIORITY = "aging-priority"
    EARLIEST_DEADLINE_FIRST = "earliest-deadline-first"


@dataclass(frozen=True, slots=True)
class SurrogatePriorityExtension:
    """Deterministic scheduler policy extension applied after legality checks."""

    kind: SurrogatePriorityExtensionKind
    aging_quantum_ps: int | None = None
    default_relative_deadline_ps: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, SurrogatePriorityExtensionKind):
            try:
                coerced = SurrogatePriorityExtensionKind(self.kind)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"unsupported priority extension kind {self.kind!r}"
                ) from exc
            object.__setattr__(self, "kind", coerced)

        if self.kind is SurrogatePriorityExtensionKind.AGING_PRIORITY:
            if self.aging_quantum_ps is None:
                raise ValueError(
                    "aging-priority requires a positive aging_quantum_ps"
                )
            _exact_int("aging_quantum_ps", self.aging_quantum_ps, minimum=1)
            if self.default_relative_deadline_ps is not None:
                raise ValueError(
                    "default_relative_deadline_ps is only valid for earliest-deadline-first"
                )
        elif self.kind is SurrogatePriorityExtensionKind.EARLIEST_DEADLINE_FIRST:
            if self.default_relative_deadline_ps is None:
                raise ValueError(
                    "earliest-deadline-first requires a positive default_relative_deadline_ps"
                )
            _exact_int(
                "default_relative_deadline_ps",
                self.default_relative_deadline_ps,
                minimum=1,
            )
            if self.aging_quantum_ps is not None:
                raise ValueError(
                    "aging_quantum_ps is only valid for aging-priority"
                )
        else:
            if (
                self.aging_quantum_ps is not None
                or self.default_relative_deadline_ps is not None
            ):
                raise ValueError(
                    "shortest-remaining-prompt accepts no quantum or deadline parameter"
                )

    def causal_entries(self) -> tuple[tuple[str, str | int], ...]:
        entries: list[tuple[str, str | int]] = [
            ("priority_extension", self.kind.value)
        ]
        if self.aging_quantum_ps is not None:
            entries.append(("aging_quantum_ps", self.aging_quantum_ps))
        if self.default_relative_deadline_ps is not None:
            entries.append(
                ("default_relative_deadline_ps", self.default_relative_deadline_ps)
            )
        return tuple(entries)

    def effective_priority(self, priority: int, arrived_at_ps: int, now_ps: int) -> int:
        assert self.aging_quantum_ps is not None
        age_ps = max(0, now_ps - arrived_at_ps)
        return priority - (age_ps // self.aging_quantum_ps)

    def effective_deadline_ps(
        self, arrived_at_ps: int, explicit_deadline_ps: int | None
    ) -> int:
        if explicit_deadline_ps is not None:
            return explicit_deadline_ps
        assert self.default_relative_deadline_ps is not None
        return arrived_at_ps + self.default_relative_deadline_ps


# ---------------------------------------------------------------------------
# DEPLOY-16: Prefix-salt and interpreter-pinning cache identity
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SurrogateCacheIdentityConfig:
    """Explicit cache-salt and interpreter-pinning provenance for prefix hashes."""

    cache_salt: str | None = None
    python_version: str = field(
        default_factory=lambda: f"{sys.version_info.major}.{sys.version_info.minor}"
    )
    pickle_protocol: int = pickle.HIGHEST_PROTOCOL
    hash_implementation: str = "cpython-pickle-sha256"

    def __post_init__(self) -> None:
        if self.cache_salt is not None:
            _nonblank_str("cache_identity.cache_salt", self.cache_salt)
        if not isinstance(self.python_version, str) or not _PYTHON_VERSION_RE.match(
            self.python_version
        ):
            raise ValueError(
                "cache_identity.python_version must match '<major>.<minor>[.<micro>]'"
            )
        proto = _exact_int(
            "cache_identity.pickle_protocol", self.pickle_protocol, minimum=0
        )
        if proto > pickle.HIGHEST_PROTOCOL:
            raise ValueError(
                f"cache_identity.pickle_protocol {proto} exceeds HIGHEST_PROTOCOL "
                f"{pickle.HIGHEST_PROTOCOL}"
            )
        if self.hash_implementation not in CACHE_HASH_IMPLEMENTATIONS:
            raise ValueError(
                f"cache_identity.hash_implementation must be one of "
                f"{CACHE_HASH_IMPLEMENTATIONS}, got {self.hash_implementation!r}"
            )

    def causal_entries(self) -> tuple[tuple[str, str | int], ...]:
        return (
            ("cache_salt", "" if self.cache_salt is None else self.cache_salt),
            ("cache_python_version", self.python_version),
            ("cache_pickle_protocol", self.pickle_protocol),
            ("cache_hash_implementation", self.hash_implementation),
        )

    def root_digest(self) -> bytes:
        seed = (
            f"simllm-surrogate-prefix-root-v2|"
            f"py={self.python_version}|"
            f"proto={self.pickle_protocol}|"
            f"impl={self.hash_implementation}"
        ).encode()
        return hashlib.sha256(seed).digest()


def compute_pinned_extent_hashes(
    tokens: tuple[int, ...],
    block_size: int,
    identity: SurrogateCacheIdentityConfig,
    *,
    request_cache_salt: str | None = None,
) -> tuple[bytes, ...]:
    """Compute chained full-block hashes under the pinned cache identity."""

    effective_salt = (
        request_cache_salt if request_cache_salt is not None else identity.cache_salt
    )
    salt_bytes = b"" if effective_salt is None else effective_salt.encode()
    has_salt_flag = 1 if effective_salt is not None else 0
    parent = identity.root_digest()
    result: list[bytes] = []
    use_canonical = identity.hash_implementation == "canonical-le64-sha256"
    proto = identity.pickle_protocol

    for start in range(0, len(tokens) - block_size + 1, block_size):
        extent = tuple(tokens[start : start + block_size])
        if use_canonical:
            h = hashlib.sha256()
            h.update(parent)
            h.update(struct.pack("<IB", len(extent), has_salt_flag))
            h.update(struct.pack(f"<{len(extent)}q", *extent))
            h.update(struct.pack("<I", len(salt_bytes)))
            h.update(salt_bytes)
            parent = h.digest()
        else:
            payload = (parent, extent, effective_salt)
            parent = hashlib.sha256(
                pickle.dumps(payload, protocol=proto)
            ).digest()
        result.append(parent)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class BlockBijectionReport:
    """Comparison of two KV lifecycle streams under a single block-ID bijection."""

    bijection_holds: bool
    operation_count_matches: bool
    mapped_block_count: int
    block_map: tuple[tuple[str, str], ...]
    mismatch_reason: str | None = None


def compare_kv_lifecycle_under_block_bijection(
    left_ops: Sequence[SurrogateKvOperation | KvCacheWork],
    right_ops: Sequence[SurrogateKvOperation | KvCacheWork],
    *,
    require_bijection: bool = False,
) -> BlockBijectionReport:
    """Verify two KV streams make identical lifecycle decisions up to block ID renaming."""

    def unwrap(item: SurrogateKvOperation | KvCacheWork) -> KvCacheWork:
        if isinstance(item, KvCacheWork):
            return item
        return item[1]

    left_list = [unwrap(op) for op in left_ops]
    right_list = [unwrap(op) for op in right_ops]
    if len(left_list) != len(right_list):
        report = BlockBijectionReport(
            bijection_holds=False,
            operation_count_matches=False,
            mapped_block_count=0,
            block_map=(),
            mismatch_reason=(
                f"operation count mismatch: {len(left_list)} != {len(right_list)}"
            ),
        )
        if require_bijection:
            raise ValueError(report.mismatch_reason)
        return report

    forward: dict[str, str] = {}
    reverse: dict[str, str] = {}
    for index, (lw, rw) in enumerate(zip(left_list, right_list, strict=True)):
        if (
            lw.action != rw.action
            or lw.pool_id != rw.pool_id
            or lw.request_id != rw.request_id
            or lw.token_start != rw.token_start
            or lw.token_end != rw.token_end
            or lw.dtype != rw.dtype
            or lw.placement_epoch != rw.placement_epoch
            or lw.cause != rw.cause
            or len(lw.block_ids) != len(rw.block_ids)
        ):
            reason = f"metadata or action mismatch at operation index {index}"
            report = BlockBijectionReport(
                bijection_holds=False,
                operation_count_matches=True,
                mapped_block_count=len(forward),
                block_map=tuple(sorted(forward.items())),
                mismatch_reason=reason,
            )
            if require_bijection:
                raise ValueError(reason)
            return report

        for lb, rb in zip(lw.block_ids, rw.block_ids, strict=True):
            existing_r = forward.get(lb)
            existing_l = reverse.get(rb)
            if (existing_r is not None and existing_r != rb) or (
                existing_l is not None and existing_l != lb
            ):
                reason = (
                    f"block bijection violated at operation index {index}: "
                    f"{lb!r} <-> {rb!r}"
                )
                report = BlockBijectionReport(
                    bijection_holds=False,
                    operation_count_matches=True,
                    mapped_block_count=len(forward),
                    block_map=tuple(sorted(forward.items())),
                    mismatch_reason=reason,
                )
                if require_bijection:
                    raise ValueError(reason)
                return report
            forward[lb] = rb
            reverse[rb] = lb

    return BlockBijectionReport(
        bijection_holds=True,
        operation_count_matches=True,
        mapped_block_count=len(forward),
        block_map=tuple(sorted(forward.items())),
        mismatch_reason=None,
    )


# ---------------------------------------------------------------------------
# DEPLOY-17: Optional wall-timed request admission
# ---------------------------------------------------------------------------


def _to_positive_fraction(name: str, value: Fraction | int) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TypeError(f"{name} must be an int or Fraction")
    frac = Fraction(value)
    if frac <= 0:
        raise ValueError(f"{name} must be positive")
    return frac


@dataclass(frozen=True, slots=True)
class SurrogateWallTimedAdmissionConfig:
    """Wall-timed concurrent request admission isolated from virtual time."""

    step_wall_quantum_ns: int
    wall_clock_ns: Callable[[], int] | None = None
    max_adjacent_step_shift: int = 1
    aggregate_batch_size_band: tuple[Fraction | int, Fraction | int] | None = None

    def __post_init__(self) -> None:
        _exact_int("step_wall_quantum_ns", self.step_wall_quantum_ns, minimum=1)
        if self.wall_clock_ns is not None and not callable(self.wall_clock_ns):
            raise TypeError("wall_clock_ns must be callable or None")
        shift = _exact_int(
            "max_adjacent_step_shift", self.max_adjacent_step_shift, minimum=0
        )
        if shift != 1:
            raise ValueError(
                "DEPLOY-17 accepts only the adjacent-step boundary rule "
                "(max_adjacent_step_shift == 1)"
            )
        if self.aggregate_batch_size_band is not None:
            if (
                not isinstance(self.aggregate_batch_size_band, tuple)
                or len(self.aggregate_batch_size_band) != 2
            ):
                raise TypeError(
                    "aggregate_batch_size_band must be a (low, high) 2-tuple"
                )
            low = _to_positive_fraction(
                "aggregate_batch_size_band[0]", self.aggregate_batch_size_band[0]
            )
            high = _to_positive_fraction(
                "aggregate_batch_size_band[1]", self.aggregate_batch_size_band[1]
            )
            if low > high:
                raise ValueError(
                    "aggregate_batch_size_band requires low <= high"
                )
            object.__setattr__(self, "aggregate_batch_size_band", (low, high))

    def clock_fn(self) -> Callable[[], int]:
        return time.monotonic_ns if self.wall_clock_ns is None else self.wall_clock_ns

    def causal_entries(self) -> tuple[tuple[str, str | int], ...]:
        entries: list[tuple[str, str | int]] = [
            ("wall_timed_admission", True),
            ("step_wall_quantum_ns", self.step_wall_quantum_ns),
            ("max_adjacent_step_shift", self.max_adjacent_step_shift),
        ]
        if self.aggregate_batch_size_band is not None:
            low, high = self.aggregate_batch_size_band
            entries.append(("aggregate_batch_band_low", f"{low.numerator}/{low.denominator}"))
            entries.append(("aggregate_batch_band_high", f"{high.numerator}/{high.denominator}"))
        return tuple(entries)


@dataclass(frozen=True, slots=True)
class WallTimedAdmissionObservation:
    """Side-channel wall-clock poll observation isolated from virtual timestamps."""

    request_id: str
    admitted_step_index: int
    wall_target_ns: int
    wall_elapsed_ns: int
    virtual_admitted_at_ps: int


@dataclass(frozen=True, slots=True)
class WallTimedConformanceReport:
    """Result of checking a wall-timed run against the frozen DEPLOY-17 rules."""

    conforms: bool
    max_abs_step_shift: int
    step_shifts_by_request: tuple[tuple[str, int], ...]
    mean_scheduled_batch_size: Fraction
    band_holds: bool
    step_conservation_residual_ps: int
    failure_reason: str | None = None


def _first_scheduled_step_by_request(
    records: Sequence[StepRecord],
) -> dict[str, int]:
    first_step: dict[str, int] = {}
    for rec in records:
        for row in rec.scheduled:
            if row.request_id not in first_step:
                first_step[row.request_id] = rec.step_index
    return first_step


def verify_wall_timed_conformance(
    wall_result: SurrogateLoopResult,
    virtual_reference_result: SurrogateLoopResult,
    *,
    aggregate_batch_size_band: tuple[Fraction | int, Fraction | int] | None = None,
    require_conformance: bool = False,
) -> WallTimedConformanceReport:
    """Verify virtual-clock isolation, adjacent-step rule, and aggregate batch band."""

    conservation_residual = 0
    for rec, res in zip(wall_result.records, wall_result.results, strict=True):
        conservation_residual = max(
            conservation_residual,
            abs(res.completed_at_ps - (rec.virtual_time_ps + res.step_latency_ps)),
        )

    wall_first = _first_scheduled_step_by_request(wall_result.records)
    ref_first = _first_scheduled_step_by_request(virtual_reference_result.records)
    if set(wall_first) != set(ref_first):
        reason = "wall-timed and virtual reference runs scheduled different request sets"
        if require_conformance:
            raise ValueError(reason)
        return WallTimedConformanceReport(
            conforms=False,
            max_abs_step_shift=0,
            step_shifts_by_request=(),
            mean_scheduled_batch_size=Fraction(0),
            band_holds=False,
            step_conservation_residual_ps=conservation_residual,
            failure_reason=reason,
        )

    shifts: list[tuple[str, int]] = []
    max_abs = 0
    for req_id in sorted(ref_first):
        delta = wall_first[req_id] - ref_first[req_id]
        shifts.append((req_id, delta))
        max_abs = max(max_abs, abs(delta))

    nonempty = [rec for rec in wall_result.records if rec.scheduled]
    mean_batch = (
        Fraction(sum(len(rec.scheduled) for rec in nonempty), len(nonempty))
        if nonempty
        else Fraction(0)
    )
    band_holds = True
    if aggregate_batch_size_band is not None:
        low = _to_positive_fraction("band[0]", aggregate_batch_size_band[0])
        high = _to_positive_fraction("band[1]", aggregate_batch_size_band[1])
        if low > high:
            raise ValueError("aggregate_batch_size_band requires low <= high")
        band_holds = low <= mean_batch <= high

    failure_reason: str | None = None
    if conservation_residual != 0:
        failure_reason = (
            f"virtual step conservation residual {conservation_residual} ps != 0"
        )
    elif max_abs > 1:
        failure_reason = (
            f"adjacent-step boundary rule violated: max |step_shift| = {max_abs} > 1"
        )
    elif not band_holds:
        failure_reason = (
            f"aggregate mean batch size {mean_batch} fell outside declared band "
            f"{aggregate_batch_size_band}"
        )

    if failure_reason is not None and require_conformance:
        raise ValueError(failure_reason)

    return WallTimedConformanceReport(
        conforms=failure_reason is None,
        max_abs_step_shift=max_abs,
        step_shifts_by_request=tuple(shifts),
        mean_scheduled_batch_size=mean_batch,
        band_holds=band_holds,
        step_conservation_residual_ps=conservation_residual,
        failure_reason=failure_reason,
    )


# ---------------------------------------------------------------------------
# DEPLOY-14: Multi-pool surrogate session slice beneath pd_session
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SurrogatePdSessionConfig:
    """Configuration for one multi-pool disaggregated surrogate session."""

    prefill_config: SurrogateLoopConfig
    decode_config: SurrogateLoopConfig
    prefill_kv_pool: KvPoolSpec
    decode_kv_pool: KvPoolSpec
    handoff_geometry: KvHandoffGeometry
    handoff_policy: KvHandoffPolicy
    stamp: EstimateStamp
    prefill_engines: int = 1
    decode_engines: int = 1
    routing_policy: str = "round-robin"
    kv_dtype: str = "bfloat16"
    placement_epoch: int = 0

    def __post_init__(self) -> None:
        from simllm.deploy.loop import SurrogateLoopConfig

        if not isinstance(self.prefill_config, SurrogateLoopConfig):
            raise TypeError("prefill_config must be a SurrogateLoopConfig")
        if not isinstance(self.decode_config, SurrogateLoopConfig):
            raise TypeError("decode_config must be a SurrogateLoopConfig")
        if not isinstance(self.prefill_kv_pool, KvPoolSpec):
            raise TypeError("prefill_kv_pool must be a KvPoolSpec")
        if not isinstance(self.decode_kv_pool, KvPoolSpec):
            raise TypeError("decode_kv_pool must be a KvPoolSpec")
        if not isinstance(self.handoff_geometry, KvHandoffGeometry):
            raise TypeError("handoff_geometry must be a KvHandoffGeometry")
        if not isinstance(self.handoff_policy, KvHandoffPolicy):
            raise TypeError("handoff_policy must implement KvHandoffPolicy")
        if not isinstance(self.stamp, EstimateStamp):
            raise TypeError("stamp must be an EstimateStamp")
        self.stamp.__post_init__()
        if self.stamp.estimator_class is not EstimatorClass.ESTIMATE_LOOP:
            raise ValueError("SurrogatePdSession requires an ESTIMATE-LOOP stamp")
        _exact_int("prefill_engines", self.prefill_engines, minimum=1)
        _exact_int("decode_engines", self.decode_engines, minimum=1)
        if self.routing_policy not in PD_ROUTING_POLICIES:
            raise ValueError(
                f"routing_policy must be one of {PD_ROUTING_POLICIES}, "
                f"got {self.routing_policy!r}"
            )
        _nonblank_str("kv_dtype", self.kv_dtype)
        _exact_int("placement_epoch", self.placement_epoch, minimum=0)


@dataclass(frozen=True, slots=True)
class SurrogatePdRequestResult:
    """One request's end-to-end disaggregated surrogate timeline and pool assignment."""

    request_id: str
    timeline: DisaggregatedRequestTimeline
    prefill_engine_id: str
    decode_engine_id: str
    output_token_ids: tuple[int, ...]
    prefill_preemptions: int
    decode_preemptions: int


@dataclass(frozen=True, slots=True)
class SurrogatePdSessionResult:
    """Immutable multi-pool surrogate session record."""

    schema: str
    stamp: EstimateStamp
    point_class: PointClass
    admission_order: tuple[str, ...]
    request_results: tuple[SurrogatePdRequestResult, ...]
    prefill_emissions: tuple[tuple[str, tuple[SurrogateStepEmission, ...]], ...]
    decode_emissions: tuple[tuple[str, tuple[SurrogateStepEmission, ...]], ...]
    final_virtual_time_ps: int
    bookkeeping: BookkeepingLedger


@dataclass(eq=False, slots=True)
class _PdEngineInstance:
    role: ServingPoolRole
    engine_id: str
    config: SurrogateLoopConfig
    kv_pool_obj: object
    waiting: object
    running: list[object] = field(default_factory=list)
    emissions: list[SurrogateStepEmission] = field(default_factory=list)
    pending_finished: list[str] = field(default_factory=list)
    step_index: int = 0
    busy_until_ps: int = 0
    in_flight_step: tuple[list[object], tuple[str, ...], StepResult, list[SurrogateKvOperation]] | None = None


class SurrogatePdSession:
    """Multi-pool framework-free disaggregated session over SurrogateLoopConfig pools."""

    def __init__(
        self,
        config: SurrogatePdSessionConfig,
        workload: Sequence[SurrogateRequest],
        *,
        clock: VirtualClock | None = None,
    ) -> None:
        from simllm.deploy.loop import (
            SurrogateRequest,
            _KvBlockPool,
            _RequestState,
            _WaitingQueue,
        )

        if not isinstance(config, SurrogatePdSessionConfig):
            raise TypeError("config must be a SurrogatePdSessionConfig")
        if not isinstance(workload, Sequence) or isinstance(workload, (str, bytes)):
            raise TypeError("workload must be a sequence of SurrogateRequest rows")
        requests = tuple(workload)
        if not requests:
            raise ValueError("workload must not be empty")
        if any(not isinstance(r, SurrogateRequest) for r in requests):
            raise TypeError("workload must contain SurrogateRequest rows")
        req_ids = tuple(r.request_id for r in requests)
        if len(req_ids) != len(set(req_ids)):
            raise ValueError("workload request IDs must be unique")
        for r in requests:
            if len(r.prompt_token_ids) > config.prefill_config.max_model_len:
                raise ValueError("prompt exceeds prefill_config.max_model_len")
            if len(r.prompt_token_ids) >= config.decode_config.max_model_len:
                raise ValueError("prompt leaves no decode room in decode_config.max_model_len")

        if clock is not None and not isinstance(clock, VirtualClock):
            raise TypeError("clock must be a VirtualClock or None")

        self.config = config
        self.workload = requests
        self.clock = clock or VirtualClock()
        self._bookkeeper = RequestBookkeeper()
        self._bookkeeper.extend(
            CreatedObjectRecord(
                ref=CreatedObjectRef(
                    CreatedObjectKind.FRAMEWORK_REQUEST,
                    f"surrogate-pd-request:{req.request_id}",
                ),
                owner=ObjectOwner.FRAMEWORK,
                created_at_ps=req.arrived_at_ps,
                scope=BookkeepingScope(
                    correlation=OperationCorrelation(request_ids=(req.request_id,))
                ),
                native_id=req.request_id,
            )
            for req in requests
        )
        # Sole external-arrival authority (DEPLOY-14):
        self.admission_gate = RequestAdmissionGate(
            self.clock,
            self._bookkeeper,
            mode=AdmissionMode.ARRIVAL_GATED,
        )

        self._specs = {r.request_id: r for r in requests}
        self._seq_by_id = {r.request_id: idx for idx, r in enumerate(requests)}
        self._prefill_states = {
            r.request_id: _RequestState(r, idx) for idx, r in enumerate(requests)
        }
        self._decode_states = {
            r.request_id: _RequestState(r, idx) for idx, r in enumerate(requests)
        }

        self._prefill_engines: list[_PdEngineInstance] = []
        for idx in range(config.prefill_engines):
            eid = f"prefill-{idx}"
            pspec = KvPoolSpec(
                pool_id=f"{config.prefill_kv_pool.pool_id}:{eid}",
                block_bytes=config.prefill_kv_pool.block_bytes,
                block_tokens=config.prefill_kv_pool.block_tokens,
                capacity_blocks=config.prefill_kv_pool.capacity_blocks,
            )
            self._prefill_engines.append(
                _PdEngineInstance(
                    role=ServingPoolRole.PREFILL,
                    engine_id=eid,
                    config=config.prefill_config,
                    kv_pool_obj=_KvBlockPool(
                        config.prefill_config,
                        pspec,
                        dtype=config.kv_dtype,
                        placement_epoch=config.placement_epoch,
                    ),
                    waiting=_WaitingQueue(config.prefill_config.queue_policy),
                )
            )

        self._decode_engines: list[_PdEngineInstance] = []
        for idx in range(config.decode_engines):
            eid = f"decode-{idx}"
            dspec = KvPoolSpec(
                pool_id=f"{config.decode_kv_pool.pool_id}:{eid}",
                block_bytes=config.decode_kv_pool.block_bytes,
                block_tokens=config.decode_kv_pool.block_tokens,
                capacity_blocks=config.decode_kv_pool.capacity_blocks,
            )
            self._decode_engines.append(
                _PdEngineInstance(
                    role=ServingPoolRole.DECODE,
                    engine_id=eid,
                    config=config.decode_config,
                    kv_pool_obj=_KvBlockPool(
                        config.decode_config,
                        dspec,
                        dtype=config.kv_dtype,
                        placement_epoch=config.placement_epoch,
                    ),
                    waiting=_WaitingQueue(config.decode_config.queue_policy),
                )
            )

        self._admitted_at_ps: dict[str, int] = {}
        self._prefill_eligible_at_ps: dict[str, int] = {}
        self._prefill_completed_at_ps: dict[str, int] = {}
        self._handoffs: dict[str, KvHandoffEvent] = {}
        self._decode_eligible_at_ps: dict[str, int] = {}
        self._decode_token_times: dict[str, list[int]] = {}
        self._prefill_engine_of: dict[str, str] = {}
        self._decode_engine_of: dict[str, str] = {}
        self._finished_order: list[str] = []
        self._prefill_rr = 0
        self._decode_rr = 0
        self._event_seq = 0

    def _select_engine(
        self, engines: list[_PdEngineInstance], *, is_prefill: bool
    ) -> _PdEngineInstance:
        if self.config.routing_policy == "least-loaded":
            return min(
                engines,
                key=lambda eng: (
                    len(eng.running) + len(eng.waiting),  # type: ignore[arg-type]
                    eng.busy_until_ps,
                    eng.engine_id,
                ),
            )
        if is_prefill:
            eng = engines[self._prefill_rr % len(engines)]
            self._prefill_rr += 1
            return eng
        eng = engines[self._decode_rr % len(engines)]
        self._decode_rr += 1
        return eng

    def _append_kv_factory(
        self,
        eng: _PdEngineInstance,
        operations: list[SurrogateKvOperation],
    ) -> Callable[..., None]:
        kv_pool = eng.kv_pool_obj
        pool_id = kv_pool.spec.pool_id  # type: ignore[attr-defined]
        dtype = kv_pool.dtype  # type: ignore[attr-defined]
        epoch = kv_pool.placement_epoch  # type: ignore[attr-defined]

        def append(
            suffix: str,
            action: KvCacheAction,
            *,
            request_id: str | None = None,
            block_ids: tuple[str, ...] = (),
            token_start: int | None = None,
            token_end: int | None = None,
            cause: str | None = None,
        ) -> None:
            op_id = (
                f"surrogate-{eng.engine_id}-kv-"
                f"{eng.step_index:06d}-{len(operations):04d}-{suffix}"
            )
            operations.append(
                (
                    op_id,
                    KvCacheWork(
                        action=action,
                        pool_id=pool_id,
                        request_id=request_id,
                        block_ids=block_ids,
                        token_start=token_start,
                        token_end=token_end,
                        dtype=dtype,
                        placement_epoch=epoch,
                        cause=cause,
                    ),
                )
            )

        return append

    def _start_prefill_step(
        self,
        eng: _PdEngineInstance,
        now_ps: int,
        sink: LegacyStepSink,
    ) -> int | None:
        from simllm.deploy.loop import (
            SurrogateQueuePolicy,
            SurrogateReserveMode,
            _RequestStatus,
            _ScheduledDecision,
        )

        if eng.busy_until_ps > now_ps or eng.in_flight_step is not None:
            return None
        if not (eng.waiting or eng.running):  # type: ignore[truthy-bool]
            return None

        cfg = eng.config
        kv = eng.kv_pool_obj
        operations: list[SurrogateKvOperation] = []
        append = self._append_kv_factory(eng, operations)
        token_budget = cfg.resolved_max_num_scheduled_tokens
        decisions: list[_ScheduledDecision] = []
        preempted: list[str] = []

        idx = 0
        while idx < len(eng.running) and token_budget > 0:
            req = eng.running[idx]
            rem = req.prompt_length - req.computed_tokens  # type: ignore[attr-defined]
            if cfg.long_prefill_token_threshold > 0:
                rem = min(rem, cfg.long_prefill_token_threshold)
            num_new = min(rem, token_budget)
            if num_new <= 0:
                idx += 1
                continue
            target_tokens = req.computed_tokens + num_new  # type: ignore[attr-defined]
            while not kv.can_allocate(  # type: ignore[attr-defined]
                req,
                target_tokens=target_tokens,
                prefix_blocks=(),
                full_sequence_must_fit=False,
                has_scheduled_reqs=True,
            ):
                victim = (
                    eng.running[-1]
                    if cfg.queue_policy is SurrogateQueuePolicy.FCFS
                    else max(
                        eng.running,
                        key=lambda r: (r.priority, r.arrived_at_ps),  # type: ignore[attr-defined]
                    )
                )
                eng.running.remove(victim)
                prior = next((d for d in decisions if d.request is victim), None)
                if prior is not None:
                    decisions.remove(prior)
                    token_budget += prior.num_new_tokens
                    idx -= 1
                computed = victim.computed_tokens  # type: ignore[attr-defined]
                kv.release(victim, append=append, cause="scheduler-recompute")  # type: ignore[attr-defined]
                if computed:
                    append(
                        "recompute",
                        KvCacheAction.RECOMPUTE,
                        request_id=victim.request_id,  # type: ignore[attr-defined]
                        token_start=0,
                        token_end=computed,
                        cause="scheduler-recompute",
                    )
                victim.computed_tokens = 0  # type: ignore[attr-defined]
                victim.cached_tokens = 0  # type: ignore[attr-defined]
                victim.num_preemptions += 1  # type: ignore[attr-defined]
                victim.status = _RequestStatus.PREEMPTED  # type: ignore[attr-defined]
                eng.waiting.prepend(victim)  # type: ignore[attr-defined]
                preempted.append(victim.request_id)  # type: ignore[attr-defined]
                if victim is req:
                    break
            else:
                kv.allocate(  # type: ignore[attr-defined]
                    req,
                    target_tokens=target_tokens,
                    prefix_blocks=(),
                    prefix_tokens=0,
                    append=append,
                )
                decisions.append(
                    _ScheduledDecision(req, req.computed_tokens, num_new)  # type: ignore[arg-type,attr-defined]
                )
                token_budget -= num_new
                idx += 1
                continue
            break

        if not preempted:
            while eng.waiting and token_budget > 0:  # type: ignore[truthy-bool]
                if len(eng.running) >= cfg.max_num_seqs:
                    break
                req = eng.waiting.peek()  # type: ignore[attr-defined]
                p_blocks, p_tokens = kv.prefix_hit(req)  # type: ignore[attr-defined]
                rem = req.prompt_length - p_tokens
                if 0 < cfg.long_prefill_token_threshold < rem:
                    rem = cfg.long_prefill_token_threshold
                if not cfg.enable_chunked_prefill and rem > token_budget:
                    break
                num_new = min(rem, token_budget)
                target_tokens = p_tokens + num_new
                if not kv.can_allocate(  # type: ignore[attr-defined]
                    req,
                    target_tokens=target_tokens,
                    prefix_blocks=p_blocks,
                    full_sequence_must_fit=(
                        cfg.reserve_mode is SurrogateReserveMode.FULL_ISL
                    ),
                    has_scheduled_reqs=bool(eng.running),
                ):
                    break
                eng.waiting.pop()  # type: ignore[attr-defined]
                kv.allocate(  # type: ignore[attr-defined]
                    req,
                    target_tokens=target_tokens,
                    prefix_blocks=p_blocks,
                    prefix_tokens=p_tokens,
                    append=append,
                )
                req.computed_tokens = p_tokens
                req.cached_tokens = p_tokens
                req.status = _RequestStatus.RUNNING
                eng.running.append(req)
                decisions.append(_ScheduledDecision(req, p_tokens, num_new))
                token_budget -= num_new

        if not decisions and not preempted and not eng.pending_finished:
            raise RuntimeError(
                f"{eng.engine_id} made no progress; waiting head cannot be admitted"
            )

        scheduled_rows: list[ScheduledRequest] = []
        sampled_ids: list[str] = []
        for dec in decisions:
            r = dec.request
            ctx = dec.computed_before + dec.num_new_tokens
            cached = 0 if r.cached_reported else r.cached_tokens
            r.cached_reported = True
            scheduled_rows.append(
                ScheduledRequest(
                    request_id=r.request_id,
                    phase=RequestPhase.PREFILL,
                    num_new_tokens=dec.num_new_tokens,
                    num_cached_tokens=cached,
                    context_length=ctx,
                )
            )
            if ctx >= r.prompt_length:
                sampled_ids.append(r.request_id)
            if r.request_id not in self._prefill_eligible_at_ps:
                self._prefill_eligible_at_ps[r.request_id] = now_ps

        record = StepRecord(
            step_index=eng.step_index,
            virtual_time_ps=now_ps,
            scheduled=scheduled_rows,
            preempted_request_ids=sorted(preempted),
            finished_request_ids=sorted(eng.pending_finished),
            num_sampled=len(sampled_ids),
            sampled_request_ids=sampled_ids,
        )
        eng.pending_finished = []
        result = sink(record)
        if result is None or not isinstance(result, StepResult):
            raise RuntimeError("prefill_step_sink must return a priced StepResult")
        if result.step_index != record.step_index or (
            result.completed_at_ps != now_ps + result.step_latency_ps
        ):
            raise ValueError("prefill StepResult failed step conservation")

        eng.busy_until_ps = result.completed_at_ps
        eng.in_flight_step = (decisions, tuple(sampled_ids), result, operations)  # type: ignore[assignment]
        eng.emissions.append(
            self._build_emission(record, tuple(operations), result)
        )
        eng.step_index += 1
        return result.completed_at_ps

    def _start_decode_step(
        self,
        eng: _PdEngineInstance,
        now_ps: int,
        sink: LegacyStepSink,
    ) -> int | None:
        from simllm.deploy.loop import (
            SurrogateQueuePolicy,
            _RequestStatus,
            _ScheduledDecision,
        )

        if eng.busy_until_ps > now_ps or eng.in_flight_step is not None:
            return None
        if not (eng.waiting or eng.running):  # type: ignore[truthy-bool]
            return None

        cfg = eng.config
        kv = eng.kv_pool_obj
        operations: list[SurrogateKvOperation] = []
        append = self._append_kv_factory(eng, operations)
        token_budget = cfg.resolved_max_num_scheduled_tokens
        decisions: list[_ScheduledDecision] = []
        preempted: list[str] = []

        idx = 0
        while idx < len(eng.running) and token_budget > 0:
            req = eng.running[idx]
            target_tokens = req.computed_tokens + 1  # type: ignore[attr-defined]
            while not kv.can_allocate(  # type: ignore[attr-defined]
                req,
                target_tokens=target_tokens,
                prefix_blocks=(),
                full_sequence_must_fit=False,
                has_scheduled_reqs=True,
            ):
                victim = (
                    eng.running[-1]
                    if cfg.queue_policy is SurrogateQueuePolicy.FCFS
                    else max(
                        eng.running,
                        key=lambda r: (r.priority, r.arrived_at_ps),  # type: ignore[attr-defined]
                    )
                )
                eng.running.remove(victim)
                prior = next((d for d in decisions if d.request is victim), None)
                if prior is not None:
                    decisions.remove(prior)
                    token_budget += prior.num_new_tokens
                    idx -= 1
                computed = victim.computed_tokens  # type: ignore[attr-defined]
                kv.release(victim, append=append, cause="scheduler-recompute")  # type: ignore[attr-defined]
                if computed:
                    append(
                        "recompute",
                        KvCacheAction.RECOMPUTE,
                        request_id=victim.request_id,  # type: ignore[attr-defined]
                        token_start=0,
                        token_end=computed,
                        cause="scheduler-recompute",
                    )
                victim.computed_tokens = victim.prompt_length  # type: ignore[attr-defined]
                victim.num_preemptions += 1  # type: ignore[attr-defined]
                victim.status = _RequestStatus.PREEMPTED  # type: ignore[attr-defined]
                eng.waiting.prepend(victim)  # type: ignore[attr-defined]
                preempted.append(victim.request_id)  # type: ignore[attr-defined]
                if victim is req:
                    break
            else:
                kv.allocate(  # type: ignore[attr-defined]
                    req,
                    target_tokens=target_tokens,
                    prefix_blocks=(),
                    prefix_tokens=0,
                    append=append,
                )
                decisions.append(
                    _ScheduledDecision(req, req.computed_tokens, 1)  # type: ignore[arg-type,attr-defined]
                )
                token_budget -= 1
                idx += 1
                continue
            break

        if not preempted:
            while eng.waiting and token_budget > 0:  # type: ignore[truthy-bool]
                if len(eng.running) >= cfg.max_num_seqs:
                    break
                req = eng.waiting.peek()  # type: ignore[attr-defined]
                handoff = self._handoffs.get(req.request_id)
                if handoff is None or now_ps < handoff.completed_at_ps:
                    raise ValueError(
                        f"decode eligibility violated: request {req.request_id!r} "
                        "reached decode before KV handoff completion"
                    )
                base_tokens = req.prompt_length + len(req.output_token_ids)
                target_tokens = base_tokens + 1
                if not kv.can_allocate(  # type: ignore[attr-defined]
                    req,
                    target_tokens=target_tokens,
                    prefix_blocks=(),
                    full_sequence_must_fit=False,
                    has_scheduled_reqs=bool(eng.running),
                ):
                    break
                eng.waiting.pop()  # type: ignore[attr-defined]
                kv.allocate(  # type: ignore[attr-defined]
                    req,
                    target_tokens=target_tokens,
                    prefix_blocks=(),
                    prefix_tokens=0,
                    append=append,
                )
                req.computed_tokens = base_tokens
                req.status = _RequestStatus.RUNNING
                eng.running.append(req)
                decisions.append(_ScheduledDecision(req, base_tokens, 1))
                token_budget -= 1
                if req.request_id not in self._decode_eligible_at_ps:
                    self._decode_eligible_at_ps[req.request_id] = now_ps

        if not decisions and not preempted and not eng.pending_finished:
            raise RuntimeError(
                f"{eng.engine_id} made no progress; decode waiting head cannot fit"
            )

        scheduled_rows = [
            ScheduledRequest(
                request_id=dec.request.request_id,
                phase=RequestPhase.DECODE,
                num_new_tokens=1,
                num_cached_tokens=0,
                context_length=dec.computed_before + 1,
            )
            for dec in decisions
        ]
        sampled_ids = [dec.request.request_id for dec in decisions]
        record = StepRecord(
            step_index=eng.step_index,
            virtual_time_ps=now_ps,
            scheduled=scheduled_rows,
            preempted_request_ids=sorted(preempted),
            finished_request_ids=sorted(eng.pending_finished),
            num_sampled=len(sampled_ids),
            sampled_request_ids=sampled_ids,
        )
        eng.pending_finished = []
        result = sink(record)
        if result is None or not isinstance(result, StepResult):
            raise RuntimeError("decode_step_sink must return a priced StepResult")
        if result.step_index != record.step_index or (
            result.completed_at_ps != now_ps + result.step_latency_ps
        ):
            raise ValueError("decode StepResult failed step conservation")

        eng.busy_until_ps = result.completed_at_ps
        eng.in_flight_step = (decisions, tuple(sampled_ids), result, operations)  # type: ignore[assignment]
        eng.emissions.append(
            self._build_emission(record, tuple(operations), result)
        )
        eng.step_index += 1
        return result.completed_at_ps

    def _build_emission(
        self,
        record: StepRecord,
        kv_operations: tuple[SurrogateKvOperation, ...],
        result: StepResult,
    ) -> SurrogateStepEmission:
        from simllm.deploy.loop import SurrogateStepEmission

        return SurrogateStepEmission(
            record=record,
            kv_operations=kv_operations,
            result=result,
            stamp=self.config.stamp,
        )

    def _push_event(
        self,
        heap: list[tuple[int, int, int, str, object]],
        timestamp_ps: int,
        priority: int,
        kind: str,
        payload: object,
    ) -> None:
        heapq.heappush(heap, (timestamp_ps, priority, self._event_seq, kind, payload))
        self._event_seq += 1

    def run(
        self,
        *,
        prefill_step_sink: LegacyStepSink,
        decode_step_sink: LegacyStepSink,
    ) -> SurrogatePdSessionResult:
        """Execute the multi-pool disaggregated session on one shared VirtualClock."""

        from simllm.deploy.loop import SurrogateStepEmission, _RequestStatus

        if not callable(prefill_step_sink) or not callable(decode_step_sink):
            raise TypeError("prefill_step_sink and decode_step_sink must be callable")

        events: list[tuple[int, int, int, str, object]] = []
        in_flight_handoffs = 0

        def on_external_admit(arrival: object) -> None:
            req_id = getattr(arrival, "request_id", None)
            p_state = self._prefill_states.get(req_id)
            if p_state is None:
                raise ValueError(f"unknown admitted request {req_id!r}")
            self._admitted_at_ps[req_id] = self.clock.now_ps
            eng = self._select_engine(self._prefill_engines, is_prefill=True)
            self._prefill_engine_of[req_id] = eng.engine_id
            p_state.status = _RequestStatus.WAITING
            eng.waiting.add(p_state)  # type: ignore[attr-defined]

        def kick_all_idle(now_ps: int) -> None:
            for peng in self._prefill_engines:
                done_ps = self._start_prefill_step(peng, now_ps, prefill_step_sink)
                if done_ps is not None:
                    self._push_event(events, done_ps, 0, "prefill_done", peng)
            for deng in self._decode_engines:
                done_ps = self._start_decode_step(deng, now_ps, decode_step_sink)
                if done_ps is not None:
                    self._push_event(events, done_ps, 1, "decode_done", deng)

        while True:
            self.admission_gate.admit_ready(on_external_admit)
            kick_all_idle(self.clock.now_ps)

            next_arr = self.admission_gate.next_event_ps
            next_ev = events[0][0] if events else None

            if next_ev is None and next_arr is None:
                if in_flight_handoffs == 0 and all(
                    not (e.waiting or e.running or e.in_flight_step)  # type: ignore[truthy-bool]
                    for e in (*self._prefill_engines, *self._decode_engines)
                ):
                    break
                raise RuntimeError("multi-pool surrogate session stalled with unfinished work")

            if next_ev is not None and (next_arr is None or next_ev <= next_arr):
                ev_time, _prio, _seq, kind, payload = heapq.heappop(events)
                if ev_time < self.clock.now_ps:
                    raise ValueError("session event regressed behind VirtualClock")
                self.clock.advance_to(ev_time)

                if kind == "prefill_done":
                    peng = payload  # type: ignore[assignment]
                    assert isinstance(peng, _PdEngineInstance)
                    assert peng.in_flight_step is not None
                    decisions, sampled_ids, result, operations = peng.in_flight_step
                    peng.in_flight_step = None
                    append = self._append_kv_factory(peng, operations)
                    sampled_set = set(sampled_ids)
                    completed_prefill: list[object] = []
                    for dec in decisions:
                        r = dec.request  # type: ignore[attr-defined]
                        r.computed_tokens += dec.num_new_tokens  # type: ignore[attr-defined]
                        if r.request_id in sampled_set and r.computed_tokens >= r.prompt_length:
                            completed_prefill.append(r)
                    for r in completed_prefill:
                        peng.running.remove(r)
                        peng.kv_pool_obj.release(  # type: ignore[attr-defined]
                            r, append=append, cause="request-release"
                        )
                        r.status = _RequestStatus.FINISHED  # type: ignore[attr-defined]
                        req_id = r.request_id  # type: ignore[attr-defined]
                        peng.pending_finished.append(req_id)
                        self._prefill_completed_at_ps[req_id] = ev_time
                        kv_bytes = self.config.handoff_geometry.bytes_for_prompt(
                            r.prompt_length  # type: ignore[attr-defined]
                        )
                        handoff = self.config.handoff_policy.schedule(
                            submitted_at_ps=ev_time,
                            request_id=req_id,
                            kv_bytes=kv_bytes,
                        )
                        if not isinstance(handoff, KvHandoffEvent):
                            raise TypeError(
                                "handoff_policy.schedule must return a KvHandoffEvent"
                            )
                        if (
                            handoff.submitted_at_ps != ev_time
                            or handoff.completed_at_ps < ev_time
                        ):
                            raise ValueError(
                                "handoff event violated prefill submission timestamp"
                            )
                        self._handoffs[req_id] = handoff
                        in_flight_handoffs += 1
                        self._push_event(
                            events,
                            handoff.completed_at_ps,
                            2,
                            "handoff_done",
                            req_id,
                        )
                    # Refresh last emission with release KV operations if any were appended
                    last_em = peng.emissions[-1]
                    peng.emissions[-1] = SurrogateStepEmission(
                        record=last_em.record,
                        kv_operations=tuple(operations),
                        result=result,
                        stamp=self.config.stamp,
                    )

                elif kind == "handoff_done":
                    req_id = str(payload)
                    in_flight_handoffs -= 1
                    d_state = self._decode_states[req_id]
                    deng = self._select_engine(self._decode_engines, is_prefill=False)
                    self._decode_engine_of[req_id] = deng.engine_id
                    d_state.status = _RequestStatus.WAITING
                    deng.waiting.add(d_state)  # type: ignore[attr-defined]

                elif kind == "decode_done":
                    deng = payload  # type: ignore[assignment]
                    assert isinstance(deng, _PdEngineInstance)
                    assert deng.in_flight_step is not None
                    decisions, sampled_ids, result, operations = deng.in_flight_step
                    deng.in_flight_step = None
                    append = self._append_kv_factory(deng, operations)
                    sampled_set = set(sampled_ids)
                    finished_decode: list[object] = []
                    for dec in decisions:
                        r = dec.request  # type: ignore[attr-defined]
                        r.computed_tokens += dec.num_new_tokens  # type: ignore[attr-defined]
                        if r.request_id not in sampled_set:
                            continue
                        out_idx = len(r.output_token_ids)
                        tok_id = r.spec.stop_policy.token_at(out_idx)
                        r.output_token_ids.append(tok_id)
                        self._decode_token_times.setdefault(r.request_id, []).append(
                            ev_time
                        )
                        if (
                            len(r.output_token_ids) >= r.spec.max_output_tokens
                            or r.spec.stop_policy.stops_on(tok_id)
                            or r.num_tokens >= deng.config.max_model_len
                        ):
                            finished_decode.append(r)
                    for r in finished_decode:
                        deng.running.remove(r)
                        deng.kv_pool_obj.release(  # type: ignore[attr-defined]
                            r, append=append, cause="request-release"
                        )
                        r.status = _RequestStatus.FINISHED  # type: ignore[attr-defined]
                        req_id = r.request_id  # type: ignore[attr-defined]
                        deng.pending_finished.append(req_id)
                        self._finished_order.append(req_id)
                    last_em = deng.emissions[-1]
                    deng.emissions[-1] = SurrogateStepEmission(
                        record=last_em.record,
                        kv_operations=tuple(operations),
                        result=result,
                        stamp=self.config.stamp,
                    )
            else:
                assert next_arr is not None
                self.clock.advance_to(max(self.clock.now_ps, next_arr))

        req_results: list[SurrogatePdRequestResult] = []
        for req_id in self._finished_order:
            p_state = self._prefill_states[req_id]
            d_state = self._decode_states[req_id]
            timeline = DisaggregatedRequestTimeline(
                request_id=req_id,
                admitted_at_ps=self._admitted_at_ps[req_id],
                prefill_eligible_at_ps=self._prefill_eligible_at_ps[req_id],
                prefill_completed_at_ps=self._prefill_completed_at_ps[req_id],
                handoff=self._handoffs[req_id],
                decode_eligible_at_ps=self._decode_eligible_at_ps[req_id],
                decode_token_completed_at_ps=tuple(self._decode_token_times[req_id]),
            )
            req_results.append(
                SurrogatePdRequestResult(
                    request_id=req_id,
                    timeline=timeline,
                    prefill_engine_id=self._prefill_engine_of[req_id],
                    decode_engine_id=self._decode_engine_of[req_id],
                    output_token_ids=tuple(d_state.output_token_ids),
                    prefill_preemptions=p_state.num_preemptions,
                    decode_preemptions=d_state.num_preemptions,
                )
            )

        return SurrogatePdSessionResult(
            schema=SURROGATE_PD_SESSION_SCHEMA,
            stamp=self.config.stamp,
            point_class=PointClass.ESTIMATE_LOOP,
            admission_order=self.admission_gate.admitted_request_ids,
            request_results=tuple(req_results),
            prefill_emissions=tuple(
                (eng.engine_id, tuple(eng.emissions)) for eng in self._prefill_engines
            ),
            decode_emissions=tuple(
                (eng.engine_id, tuple(eng.emissions)) for eng in self._decode_engines
            ),
            final_virtual_time_ps=self.clock.now_ps,
            bookkeeping=self._bookkeeper.snapshot(),
        )


__all__ = [
    "CACHE_HASH_IMPLEMENTATIONS",
    "PD_ROUTING_POLICIES",
    "SURROGATE_PD_SESSION_SCHEMA",
    "BlockBijectionReport",
    "SurrogateCacheIdentityConfig",
    "SurrogatePdRequestResult",
    "SurrogatePdSession",
    "SurrogatePdSessionConfig",
    "SurrogatePdSessionResult",
    "SurrogatePriorityExtension",
    "SurrogatePriorityExtensionKind",
    "SurrogateWallTimedAdmissionConfig",
    "WallTimedAdmissionObservation",
    "WallTimedConformanceReport",
    "compare_kv_lifecycle_under_block_bijection",
    "compute_pinned_extent_hashes",
    "verify_wall_timed_conformance",
]
