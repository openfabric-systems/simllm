"""Per-request TTFT and TPOT attribution for the packet-level step sink.

:class:`~simllm.backends.step_sink.HtsimStepSink` runs the fabric on
``htsim_rnic`` and publishes one whole-step makespan plus, per step, the
ordered service of every artifact it executed. It publishes no per-request
endpoint, so this module does not invent one: every request co-scheduled in a
step is charged that step's whole service, exactly as
``per_request_fidelity_v1`` froze, and the decomposition is of the request's
own elapsed interval rather than a division of the makespan.

The reducer is a read-only projection. Every timestamp it reports comes from
the sink that executed the backend; it introduces no second timing authority
and advances no object. It reuses ``LatencyAttribution`` and ``RequestMetric``
unchanged, and it mirrors :class:`~simllm.core.completion.CompletionReducer`'s
interval rule: a scheduler gap charged to ``queue_ps``, a pending attribution
carried for a co-scheduled request that does not sample this step, and a hard
conservation check on every sampled interval.

Scope: any locality level, including a placement that mixes intra-node NVLink
service with cross-node fabric service. The sink executes artifacts serially
and composes each one as ``fixed + max(local, fabric)``, where fixed terms stay
separately named as semantic base, aggregate floor and one-time registration.
The step's realized interval is the ordered concatenation of one disjoint
subinterval per artifact, and partitioning by artifact is critical-path
selection rather than a sum over concurrent visits. Inside one artifact the
two media compose by maximum: the resource whose own service equals that
maximum decided the finish time and owns the whole realized service, while the
other medium's service is masked, sits off the critical path, and is published
as a work sum under its own name.
:class:`MediumAttribution` keeps the NVLink and fabric components separately
named so no additive TTFT or TPOT decomposition can mix two differently owned
waits, and :class:`~simllm.core.LatencyAttribution` keeps its existing coarse
meaning as their roll-up.

An outcome that carries NVLink work but publishes no per-artifact medium
projection is still refused: the ownership evidence is required, not inferred.
An all-remote outcome without that projection keeps its historical partition
exactly, because there every collective artifact is fabric owned by
construction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction

from simllm.backends.packet_breakdown import (
    PacketStepBreakdown,
    dependency_breakdown,
    sum_breakdowns,
)
from simllm.backends.step_sink import (
    GPU_COMPUTE_MEDIUM,
    LOCAL_SERVICE_MEDIA,
    NVLINK_MEDIUM,
    StepLocalityOutcome,
)
from simllm.core import (
    AdditiveVisitTotals,
    CriticalPathBreakdown,
    LatencyAttribution,
    RequestMetric,
    RequestPhase,
    StepRecord,
    StepResult,
    sampled_request_ids,
)

#: Historical RequestMetric work fields remain empty. Opted-in artifact work
#: totals live in PacketStepBreakdown.runtime_report, separate from request
#: elapsed-time projections and from unobserved per-request resource work.
_NO_VISIT_TOTALS = AdditiveVisitTotals()


def _require_nonnegative_int(name: str, value: object) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


@dataclass(frozen=True)
class MediumAttribution:
    """One realized interval partitioned by the resource that realized it.

    Every component is a disjoint stretch of the same elapsed interval, so the
    partition stays additive along the critical path. ``nvlink_ps`` and
    ``fabric_ps`` are deliberately distinct names: they are differently owned
    waits and are never reported as one interchangeable queue wait.
    """

    #: scheduler gap before the step was released; no resource owns it
    queue_ps: int = 0
    #: GPU compute artifacts
    kernel_ps: int = 0
    #: artifacts whose NVLink endpoint serializer decided the finish time
    nvlink_ps: int = 0
    #: artifacts whose packet-level fabric service decided the finish time
    fabric_ps: int = 0
    #: artifacts where both media realized the same duration, so neither is
    #: uniquely critical; kept out of both single-medium components
    co_critical_ps: int = 0
    #: semantic collective fixed cost; no resource owns it
    collective_base_ps: int = 0
    #: fitted aggregate completion floor; no resource owns it and its measured
    #: source already includes launch and synchronization
    collective_floor_ps: int = 0
    #: one-time channel-and-buffer registration serialized ahead of a collective;
    #: no resource owns it, and it is kept apart from the base so a reader can
    #: tell a per-call fixed cost from a once-per-identity setup cost
    collective_registration_ps: int = 0
    #: steps the sink did not simulate, settled by the adapter's fallback
    control_ps: int = 0

    def __post_init__(self) -> None:
        for name in (
            "queue_ps",
            "kernel_ps",
            "nvlink_ps",
            "fabric_ps",
            "co_critical_ps",
            "collective_base_ps",
            "collective_floor_ps",
            "collective_registration_ps",
            "control_ps",
        ):
            _require_nonnegative_int(name, getattr(self, name))

    @property
    def total_ps(self) -> int:
        """Return the conserved elapsed time represented by this partition."""

        return (
            self.queue_ps
            + self.kernel_ps
            + self.nvlink_ps
            + self.fabric_ps
            + self.co_critical_ps
            + self.collective_base_ps
            + self.collective_floor_ps
            + self.collective_registration_ps
            + self.control_ps
        )

    @property
    def collective_ps(self) -> int:
        """Return the coarse collective roll-up of every communication term."""

        return (
            self.nvlink_ps
            + self.fabric_ps
            + self.co_critical_ps
            + self.collective_base_ps
            + self.collective_floor_ps
            + self.collective_registration_ps
        )

    def __add__(self, other: object) -> MediumAttribution:
        if not isinstance(other, MediumAttribution):
            return NotImplemented
        return MediumAttribution(
            queue_ps=self.queue_ps + other.queue_ps,
            kernel_ps=self.kernel_ps + other.kernel_ps,
            nvlink_ps=self.nvlink_ps + other.nvlink_ps,
            fabric_ps=self.fabric_ps + other.fabric_ps,
            co_critical_ps=self.co_critical_ps + other.co_critical_ps,
            collective_base_ps=self.collective_base_ps + other.collective_base_ps,
            collective_floor_ps=self.collective_floor_ps + other.collective_floor_ps,
            collective_registration_ps=(
                self.collective_registration_ps + other.collective_registration_ps
            ),
            control_ps=self.control_ps + other.control_ps,
        )


@dataclass(frozen=True)
class MaskedMediumService:
    """Service each medium performed off the realized critical path.

    This is an additive work sum, not a latency partition. A masked service ran
    concurrently with the medium that owned its artifact, so it may exceed wall
    time and must never be added to a TTFT, TPOT or JCT decomposition. It has
    no ``total_ps`` for exactly that reason.
    """

    nvlink_ps: int = 0
    fabric_ps: int = 0

    def __post_init__(self) -> None:
        for name in ("nvlink_ps", "fabric_ps"):
            _require_nonnegative_int(name, getattr(self, name))

    def __add__(self, other: object) -> MaskedMediumService:
        if not isinstance(other, MaskedMediumService):
            return NotImplemented
        return MaskedMediumService(
            nvlink_ps=self.nvlink_ps + other.nvlink_ps,
            fabric_ps=self.fabric_ps + other.fabric_ps,
        )


@dataclass(frozen=True)
class StepAttribution:
    """One step's conserved partition in both the coarse and medium views."""

    attribution: LatencyAttribution
    media: MediumAttribution
    masked: MaskedMediumService

    def __post_init__(self) -> None:
        if not isinstance(self.attribution, LatencyAttribution):
            raise TypeError("attribution must be a LatencyAttribution")
        if not isinstance(self.media, MediumAttribution):
            raise TypeError("media must be a MediumAttribution")
        if not isinstance(self.masked, MaskedMediumService):
            raise TypeError("masked must be a MaskedMediumService")
        if self.media.total_ps != self.attribution.total_ps:
            raise ValueError("medium and coarse partitions disagree on the total")
        if self.media.queue_ps != self.attribution.queue_ps:
            raise ValueError("medium and coarse partitions disagree on queue time")
        if self.media.kernel_ps != self.attribution.kernel_ps:
            raise ValueError("medium and coarse partitions disagree on kernel time")
        if self.media.control_ps != self.attribution.control_ps:
            raise ValueError("medium and coarse partitions disagree on control time")
        if self.media.collective_ps != self.attribution.collective_ps:
            raise ValueError(
                "medium components do not roll up to the collective component"
            )


#: component that owns an artifact's realized service. ``unserviced`` is an
#: artifact whose realized service is zero, e.g. an empty collective.
KERNEL_OWNER = "kernel"
NVLINK_OWNER = "nvlink"
FABRIC_OWNER = "fabric"
CO_CRITICAL_OWNER = "co-critical"
UNSERVICED_OWNER = "unserviced"


@dataclass(frozen=True)
class _ArtifactOwnership:
    """One executed artifact resolved into its owner and its masked service."""

    owner: str
    base_ps: int
    floor_ps: int
    registration_ps: int
    owned_ps: int
    #: local service declared for an NVLink-medium artifact, owned or masked
    nvlink_service_ps: int
    masked_nvlink_ps: int
    masked_fabric_ps: int


def _artifact_ownership(
    *,
    index: int,
    composed_ps: int,
    fabric_ps: int,
    local_ps: int,
    base_ps: int,
    floor_ps: int,
    registration_ps: int,
    medium: str,
) -> _ArtifactOwnership:
    """Resolve one artifact's realized service to the resource that decided it."""

    path = f"artifact[{index}]"
    if medium not in LOCAL_SERVICE_MEDIA:
        raise ValueError(f"{path} names an unsupported local service medium: {medium!r}")
    for name, value in (
        ("composed service", composed_ps),
        ("fabric service", fabric_ps),
        ("local service", local_ps),
        ("base latency", base_ps),
        ("aggregate floor", floor_ps),
        ("registration cost", registration_ps),
    ):
        _require_nonnegative_int(f"{path} {name}", value)
    if medium == GPU_COMPUTE_MEDIUM:
        if fabric_ps:
            raise ValueError(f"{path} is compute owned and cannot carry fabric service")
        if base_ps:
            raise ValueError(f"{path} is compute owned and cannot carry a base latency")
        if floor_ps:
            raise ValueError(f"{path} is compute owned and cannot carry an aggregate floor")
        if registration_ps:
            raise ValueError(
                f"{path} is compute owned and cannot carry a registration cost"
            )
    realized_ps = max(local_ps, fabric_ps)
    if composed_ps != registration_ps + base_ps + floor_ps + realized_ps:
        raise ValueError(
            f"{path} composed service disagrees with its base and medium terms "
            "once its registration cost is included"
        )
    nvlink_service_ps = local_ps if medium == NVLINK_MEDIUM else 0
    if realized_ps == 0:
        owner = UNSERVICED_OWNER
    elif medium == GPU_COMPUTE_MEDIUM:
        owner = KERNEL_OWNER
    elif local_ps == fabric_ps:
        #: both media drain together, so neither is uniquely critical
        owner = CO_CRITICAL_OWNER
    elif local_ps > fabric_ps:
        owner = NVLINK_OWNER
    else:
        owner = FABRIC_OWNER
    return _ArtifactOwnership(
        owner=owner,
        base_ps=base_ps,
        floor_ps=floor_ps,
        registration_ps=registration_ps,
        owned_ps=realized_ps,
        nvlink_service_ps=nvlink_service_ps,
        masked_nvlink_ps=local_ps if owner == FABRIC_OWNER else 0,
        masked_fabric_ps=fabric_ps if owner == NVLINK_OWNER else 0,
    )


def _legacy_medium_projection(
    locality: StepLocalityOutcome,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[str, ...]]:
    """Derive the medium projection of an all-remote outcome that omits it.

    An all-remote step charges no NVLink service, so every artifact's local
    term is either kernel service (zero fabric service) or absent (the fabric
    decided the artifact and the base latency is the composed remainder). That
    makes the projection recoverable exactly, which is what keeps a locality
    outcome recorded before this projection existed byte-identical.
    """

    if locality.nvlink_directed_bytes or locality.nvlink_service_ps:
        raise ValueError(
            "request attribution of NVLink service requires the per-artifact "
            "medium projection: publish local_phase_service_ps, "
            "base_phase_latency_ps and local_phase_medium"
        )
    local = []
    base = []
    medium = []
    for composed_ps, fabric_ps in zip(
        locality.composed_phase_service_ps,
        locality.fabric_phase_service_ps,
        strict=True,
    ):
        if fabric_ps:
            local.append(0)
            base.append(composed_ps - fabric_ps)
            medium.append(NVLINK_MEDIUM)
        else:
            #: The one corner where this fallback would disagree with the
            #: sink's own projection is a collective artifact with zero fabric
            #: service and a nonzero base latency: it lands in kernel here and
            #: in collective there. It is unreachable today, because a base
            #: latency requires an explicitly selected collective profile and
            #: no accepted reducer path carries one, and it stays unreachable
            #: as long as an outcome that publishes base latencies also
            #: publishes the medium projection above.
            local.append(composed_ps)
            base.append(0)
            medium.append(GPU_COMPUTE_MEDIUM)
    return tuple(local), tuple(base), tuple(medium)


def attribute_step_detail(
    result: StepResult,
    locality: StepLocalityOutcome | None,
    *,
    packet_breakdown: PacketStepBreakdown | None = None,
) -> StepAttribution:
    """Partition one packet-level step's makespan over its executed artifacts.

    Each executed artifact contributes its semantic base latency to
    ``collective_base_ps`` and its realized service to exactly one resource
    component: the medium whose own service equals the composed maximum. The
    partition is complete and disjoint by construction, so the returned totals
    equal ``result.step_latency_ps`` with no unattributed remainder.

    ``locality is None`` describes a step the sink did not simulate, which the
    adapter settles with its own fallback latency. That latency is charged to
    ``control_ps`` because no artifact accounts for it.
    """

    if not isinstance(result, StepResult):
        raise TypeError("result must be a StepResult")
    if packet_breakdown is not None:
        packet_breakdown.validate_result(result)
        projected = packet_breakdown.detail
        if projected != attribute_step_detail(result, locality):
            raise ValueError("packet segments disagree with the locality projection")
        return projected
    if locality is None:
        return StepAttribution(
            attribution=LatencyAttribution(control_ps=result.step_latency_ps),
            media=MediumAttribution(control_ps=result.step_latency_ps),
            masked=MaskedMediumService(),
        )
    if not isinstance(locality, StepLocalityOutcome):
        raise TypeError("locality must be a StepLocalityOutcome or None")
    if locality.step_index != result.step_index:
        raise ValueError("locality outcome belongs to another step")
    composed = locality.composed_phase_service_ps
    fabric = locality.fabric_phase_service_ps
    if len(composed) != len(fabric):
        raise ValueError("composed and fabric artifact services disagree in length")
    published = (
        locality.local_phase_service_ps,
        locality.base_phase_latency_ps,
        locality.local_phase_medium,
    )
    if any(published):
        local, base, medium = published
        if any(len(entry) != len(composed) for entry in published):
            raise ValueError(
                "the per-artifact medium projection disagrees in length with the "
                "executed artifact services"
            )
    else:
        local, base, medium = _legacy_medium_projection(locality)
    registration = locality.registration_phase_cost_ps
    if registration:
        if not any(published):
            raise ValueError(
                "request attribution of a registration cost requires the "
                "per-artifact medium projection"
            )
        if len(registration) != len(composed):
            raise ValueError(
                "the per-artifact registration projection disagrees in length "
                "with the executed artifact services"
            )
    else:
        registration = (0,) * len(composed)
    floor = locality.collective_floor_phase_ps
    if floor:
        if not any(published):
            raise ValueError(
                "request attribution of an aggregate collective floor requires "
                "the per-artifact medium projection"
            )
        if len(floor) != len(composed):
            raise ValueError(
                "the per-artifact aggregate floor projection disagrees in length "
                "with the executed artifact services"
            )
    else:
        floor = (0,) * len(composed)

    kernel_ps = 0
    nvlink_ps = 0
    fabric_owned_ps = 0
    co_critical_ps = 0
    base_ps = 0
    floor_ps = 0
    registration_ps = 0
    masked_nvlink_ps = 0
    masked_fabric_ps = 0
    declared_nvlink_service_ps = 0
    for index, artifact in enumerate(
        zip(composed, fabric, local, base, floor, registration, medium, strict=True)
    ):
        (
            composed_ps,
            fabric_ps,
            local_ps,
            artifact_base_ps,
            artifact_floor_ps,
            artifact_registration_ps,
            artifact_medium,
        ) = artifact
        ownership = _artifact_ownership(
            index=index,
            composed_ps=composed_ps,
            fabric_ps=fabric_ps,
            local_ps=local_ps,
            base_ps=artifact_base_ps,
            floor_ps=artifact_floor_ps,
            registration_ps=artifact_registration_ps,
            medium=artifact_medium,
        )
        base_ps += ownership.base_ps
        floor_ps += ownership.floor_ps
        registration_ps += ownership.registration_ps
        masked_nvlink_ps += ownership.masked_nvlink_ps
        masked_fabric_ps += ownership.masked_fabric_ps
        declared_nvlink_service_ps += ownership.nvlink_service_ps
        if ownership.owner == KERNEL_OWNER:
            kernel_ps += ownership.owned_ps
        elif ownership.owner == NVLINK_OWNER:
            nvlink_ps += ownership.owned_ps
        elif ownership.owner == FABRIC_OWNER:
            fabric_owned_ps += ownership.owned_ps
        elif ownership.owner == CO_CRITICAL_OWNER:
            co_critical_ps += ownership.owned_ps
    if declared_nvlink_service_ps != locality.nvlink_service_ps:
        raise ValueError(
            "NVLink-owned artifact services do not conserve the step's published "
            "NVLink service"
        )

    attribution = LatencyAttribution(
        kernel_ps=kernel_ps,
        collective_ps=(
            nvlink_ps
            + fabric_owned_ps
            + co_critical_ps
            + base_ps
            + floor_ps
            + registration_ps
        ),
    )
    if attribution.total_ps != result.step_latency_ps:
        raise ValueError(
            "executed artifact services do not conserve the step makespan"
        )
    return StepAttribution(
        attribution=attribution,
        media=MediumAttribution(
            kernel_ps=kernel_ps,
            nvlink_ps=nvlink_ps,
            fabric_ps=fabric_owned_ps,
            co_critical_ps=co_critical_ps,
            collective_base_ps=base_ps,
            collective_floor_ps=floor_ps,
            collective_registration_ps=registration_ps,
        ),
        masked=MaskedMediumService(
            nvlink_ps=masked_nvlink_ps,
            fabric_ps=masked_fabric_ps,
        ),
    )


def attribute_step(
    result: StepResult,
    locality: StepLocalityOutcome | None,
) -> LatencyAttribution:
    """Return only the coarse partition of :func:`attribute_step_detail`."""

    return attribute_step_detail(result, locality).attribution


@dataclass(frozen=True)
class ScheduledStepMember:
    """One scheduled member of a step recorded behind an inter-token interval."""

    request_id: str
    phase: RequestPhase
    num_new_tokens: int
    context_length: int

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("scheduled member request_id must be nonblank")
        if not isinstance(self.phase, RequestPhase):
            raise TypeError("scheduled member phase must be a RequestPhase")
        for name, value in (
            ("num_new_tokens", self.num_new_tokens),
            ("context_length", self.context_length),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"scheduled member {name} must be an integer")
            if value < 0:
                raise ValueError(f"scheduled member {name} must be nonnegative")

    @property
    def cohort_key(self) -> tuple[str, str, int]:
        return (self.request_id, self.phase.value, self.num_new_tokens)

    @property
    def exact_key(self) -> tuple[str, str, int, int]:
        return (
            self.request_id,
            self.phase.value,
            self.num_new_tokens,
            self.context_length,
        )


@dataclass(frozen=True)
class IntervalStepComposition:
    """The scheduled batch composition of one step inside an inter-token span."""

    step_index: int
    scheduled: tuple[ScheduledStepMember, ...]

    def __post_init__(self) -> None:
        if isinstance(self.step_index, bool) or not isinstance(self.step_index, int):
            raise TypeError("step_index must be an integer")
        if self.step_index < 0:
            raise ValueError("step_index must be nonnegative")
        if not isinstance(self.scheduled, tuple) or not self.scheduled:
            raise ValueError("scheduled must be a nonempty tuple of members")
        if any(not isinstance(member, ScheduledStepMember) for member in self.scheduled):
            raise TypeError("scheduled must contain ScheduledStepMember values")

    @property
    def cohort_key(self) -> tuple[tuple[str, str, int], ...]:
        return tuple(member.cohort_key for member in self.scheduled)

    @property
    def exact_key(self) -> tuple[tuple[str, str, int, int], ...]:
        return tuple(member.exact_key for member in self.scheduled)

    @property
    def total_new_tokens(self) -> int:
        return sum(member.num_new_tokens for member in self.scheduled)

    @property
    def has_prefill(self) -> bool:
        return any(member.phase is RequestPhase.PREFILL for member in self.scheduled)


@dataclass(frozen=True)
class DecodeIntervalRecord:
    """One inter-token decode interval together with its scheduled step chain."""

    request_id: str
    interval_index: int
    from_token_index: int
    to_token_index: int
    started_at_ps: int
    completed_at_ps: int
    latency_ps: int
    attribution: LatencyAttribution
    media: MediumAttribution
    steps: tuple[IntervalStepComposition, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be nonblank")
        for name, value in (
            ("interval_index", self.interval_index),
            ("from_token_index", self.from_token_index),
            ("to_token_index", self.to_token_index),
            ("started_at_ps", self.started_at_ps),
            ("completed_at_ps", self.completed_at_ps),
            ("latency_ps", self.latency_ps),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if self.interval_index < 1:
            raise ValueError("interval_index must be at least 1")
        if self.from_token_index != self.interval_index:
            raise ValueError("from_token_index must equal interval_index")
        if self.to_token_index != self.interval_index + 1:
            raise ValueError("to_token_index must equal interval_index + 1")
        if self.started_at_ps < 0 or self.completed_at_ps < self.started_at_ps:
            raise ValueError("decode interval timestamps must be nonnegative and ordered")
        if self.latency_ps != self.completed_at_ps - self.started_at_ps:
            raise ValueError("decode interval latency_ps does not conserve its timestamps")
        if not isinstance(self.attribution, LatencyAttribution):
            raise TypeError("attribution must be a LatencyAttribution")
        if not isinstance(self.media, MediumAttribution):
            raise TypeError("media must be a MediumAttribution")
        if self.attribution.total_ps != self.latency_ps:
            raise ValueError("decode interval attribution does not conserve latency_ps")
        if self.media.total_ps != self.latency_ps:
            raise ValueError("decode interval media does not conserve latency_ps")
        if (
            self.media.queue_ps != self.attribution.queue_ps
            or self.media.kernel_ps != self.attribution.kernel_ps
            or self.media.control_ps != self.attribution.control_ps
            or self.media.collective_ps != self.attribution.collective_ps
        ):
            raise ValueError("decode interval media does not roll up to attribution")
        if not isinstance(self.steps, tuple) or not self.steps:
            raise ValueError("steps must be a nonempty tuple of step compositions")
        for step in self.steps:
            if not isinstance(step, IntervalStepComposition):
                raise TypeError("steps must contain IntervalStepComposition values")
            if all(member.request_id != self.request_id for member in step.scheduled):
                raise ValueError(
                    f"interval step {step.step_index} does not schedule {self.request_id!r}"
                )

    @property
    def cohort_signature(self) -> tuple[tuple[tuple[str, str, int], ...], ...]:
        return tuple(step.cohort_key for step in self.steps)

    @property
    def exact_signature(self) -> tuple[tuple[tuple[str, str, int, int], ...], ...]:
        return tuple(step.exact_key for step in self.steps)


@dataclass(frozen=True)
class PairedDecodeIntervalComparison:
    """Pairwise comparison of one inter-token ordinal across two runs."""

    interval_index: int
    from_token_index: int
    to_token_index: int
    reference: DecodeIntervalRecord
    candidate: DecodeIntervalRecord
    is_composition_stable: bool
    is_exact_context_matched: bool
    latency_delta_ps: int
    latency_ratio: Fraction | None


@dataclass(frozen=True)
class RequestTpotCompositionComparison:
    """TPOT split into composition-stable serialization and co-scheduling terms."""

    request_id: str
    token_count: int
    interval_count: int
    stable_interval_count: int
    changed_interval_count: int
    reference_decode_span_ps: int
    candidate_decode_span_ps: int
    stable_reference_span_ps: int
    stable_candidate_span_ps: int
    changed_reference_span_ps: int
    changed_candidate_span_ps: int
    serialization_span_delta_ps: int
    coscheduling_span_delta_ps: int
    reference_tpot_ps: Fraction
    candidate_tpot_ps: Fraction
    stable_reference_tpot_ps: Fraction | None
    stable_candidate_tpot_ps: Fraction | None
    changed_reference_tpot_ps: Fraction | None
    changed_candidate_tpot_ps: Fraction | None
    serialization_tpot_delta_ps: Fraction
    coscheduling_tpot_delta_ps: Fraction
    unsplit_tpot_ratio: Fraction | None
    stable_tpot_ratio: Fraction | None
    intervals: tuple[PairedDecodeIntervalComparison, ...]

    def __post_init__(self) -> None:
        if self.interval_count <= 0 or self.token_count != self.interval_count + 1:
            raise ValueError("interval_count must equal token_count - 1 and be positive")
        if self.stable_interval_count + self.changed_interval_count != self.interval_count:
            raise ValueError("stable and changed interval counts do not partition intervals")
        if (
            self.stable_reference_span_ps + self.changed_reference_span_ps
            != self.reference_decode_span_ps
        ):
            raise ValueError("reference class spans do not conserve reference decode span")
        if (
            self.stable_candidate_span_ps + self.changed_candidate_span_ps
            != self.candidate_decode_span_ps
        ):
            raise ValueError("candidate class spans do not conserve candidate decode span")
        if (
            self.reference_decode_span_ps
            + self.serialization_span_delta_ps
            + self.coscheduling_span_delta_ps
            != self.candidate_decode_span_ps
        ):
            raise ValueError("span deltas do not conserve candidate decode span")
        if (
            self.reference_tpot_ps
            + self.serialization_tpot_delta_ps
            + self.coscheduling_tpot_delta_ps
            != self.candidate_tpot_ps
        ):
            raise ValueError("TPOT deltas do not conserve candidate TPOT")


def _validate_request_decode_intervals(
    totals: RequestLatencyTotals,
    intervals: Sequence[DecodeIntervalRecord],
    *,
    side: str,
) -> tuple[DecodeIntervalRecord, ...]:
    if not isinstance(totals, RequestLatencyTotals):
        raise TypeError(f"{side} totals must be a RequestLatencyTotals")
    if totals.tpot_ps is None or totals.token_count < 2:
        raise ValueError(
            f"{side} request {totals.request_id!r} has no inter-token TPOT to split"
        )
    records = tuple(intervals)
    expected_count = totals.token_count - 1
    if len(records) != expected_count:
        raise ValueError(
            f"{side} request {totals.request_id!r} interval count {len(records)} "
            f"disagrees with token_count - 1 ({expected_count})"
        )
    cursor_ps = totals.first_token_at_ps
    summed_attribution = LatencyAttribution()
    summed_media = MediumAttribution()
    for expected_index, record in enumerate(records, start=1):
        if not isinstance(record, DecodeIntervalRecord):
            raise TypeError(f"{side} intervals must contain DecodeIntervalRecord values")
        if record.request_id != totals.request_id:
            raise ValueError(
                f"{side} interval belongs to {record.request_id!r}, "
                f"expected {totals.request_id!r}"
            )
        if record.interval_index != expected_index:
            raise ValueError(
                f"{side} interval ordinal {record.interval_index} is out of sequence "
                f"at position {expected_index}"
            )
        if record.started_at_ps != cursor_ps:
            raise ValueError(
                f"{side} interval {expected_index} starts at {record.started_at_ps} ps, "
                f"expected contiguous boundary {cursor_ps} ps"
            )
        cursor_ps = record.completed_at_ps
        summed_attribution = summed_attribution + record.attribution
        summed_media = summed_media + record.media
    if cursor_ps != totals.last_token_at_ps:
        raise ValueError(
            f"{side} intervals end at {cursor_ps} ps, expected {totals.last_token_at_ps} ps"
        )
    if summed_attribution != totals.decode_attribution:
        raise ValueError(
            f"{side} interval attributions do not conserve decode_attribution"
        )
    if summed_media != totals.decode_media:
        raise ValueError(f"{side} interval media do not conserve decode_media")
    return records


def compare_request_tpot_composition(
    reference_totals: RequestLatencyTotals,
    candidate_totals: RequestLatencyTotals,
    reference_intervals: Sequence[DecodeIntervalRecord],
    candidate_intervals: Sequence[DecodeIntervalRecord],
) -> RequestTpotCompositionComparison:
    """Split one request's cross-run TPOT change into serialization and co-scheduling.

    An inter-token ordinal is ``composition_stable`` when both runs execute the
    identical sequence of scheduled batch-work tuples
    ``(request_id, phase, num_new_tokens)`` with zero intra-interval scheduler
    deferral queue wait. Any change in which requests share the step, their
    phases or token counts, step count, or scheduler queue delay places the
    ordinal in the ``composition_changed`` class, whose contribution is isolated
    in ``coscheduling_tpot_delta_ps``.
    """

    if not isinstance(reference_totals, RequestLatencyTotals) or not isinstance(
        candidate_totals, RequestLatencyTotals
    ):
        raise TypeError("reference_totals and candidate_totals must be RequestLatencyTotals")
    if reference_totals.request_id != candidate_totals.request_id:
        raise ValueError(
            f"cannot compare different requests: {reference_totals.request_id!r} "
            f"vs {candidate_totals.request_id!r}"
        )
    if reference_totals.token_count != candidate_totals.token_count:
        raise ValueError(
            f"request {reference_totals.request_id!r} token_count differs across runs: "
            f"{reference_totals.token_count} vs {candidate_totals.token_count}"
        )
    ref_records = _validate_request_decode_intervals(
        reference_totals, reference_intervals, side="reference"
    )
    cand_records = _validate_request_decode_intervals(
        candidate_totals, candidate_intervals, side="candidate"
    )
    assert reference_totals.tpot_ps is not None
    assert candidate_totals.tpot_ps is not None

    paired: list[PairedDecodeIntervalComparison] = []
    stable_count = 0
    changed_count = 0
    stable_ref_span = 0
    stable_cand_span = 0
    changed_ref_span = 0
    changed_cand_span = 0

    for ref_iv, cand_iv in zip(ref_records, cand_records, strict=True):
        zero_queue = ref_iv.attribution.queue_ps == 0 and cand_iv.attribution.queue_ps == 0
        is_stable = zero_queue and ref_iv.cohort_signature == cand_iv.cohort_signature
        is_exact = zero_queue and ref_iv.exact_signature == cand_iv.exact_signature
        delta_ps = cand_iv.latency_ps - ref_iv.latency_ps
        ratio = (
            Fraction(cand_iv.latency_ps, ref_iv.latency_ps)
            if ref_iv.latency_ps > 0
            else None
        )
        if is_stable:
            stable_count += 1
            stable_ref_span += ref_iv.latency_ps
            stable_cand_span += cand_iv.latency_ps
        else:
            changed_count += 1
            changed_ref_span += ref_iv.latency_ps
            changed_cand_span += cand_iv.latency_ps
        paired.append(
            PairedDecodeIntervalComparison(
                interval_index=ref_iv.interval_index,
                from_token_index=ref_iv.from_token_index,
                to_token_index=ref_iv.to_token_index,
                reference=ref_iv,
                candidate=cand_iv,
                is_composition_stable=is_stable,
                is_exact_context_matched=is_exact,
                latency_delta_ps=delta_ps,
                latency_ratio=ratio,
            )
        )

    interval_count = len(paired)
    ref_span = reference_totals.last_token_at_ps - reference_totals.first_token_at_ps
    cand_span = candidate_totals.last_token_at_ps - candidate_totals.first_token_at_ps
    serialization_delta_ps = stable_cand_span - stable_ref_span
    coscheduling_delta_ps = changed_cand_span - changed_ref_span

    return RequestTpotCompositionComparison(
        request_id=reference_totals.request_id,
        token_count=reference_totals.token_count,
        interval_count=interval_count,
        stable_interval_count=stable_count,
        changed_interval_count=changed_count,
        reference_decode_span_ps=ref_span,
        candidate_decode_span_ps=cand_span,
        stable_reference_span_ps=stable_ref_span,
        stable_candidate_span_ps=stable_cand_span,
        changed_reference_span_ps=changed_ref_span,
        changed_candidate_span_ps=changed_cand_span,
        serialization_span_delta_ps=serialization_delta_ps,
        coscheduling_span_delta_ps=coscheduling_delta_ps,
        reference_tpot_ps=reference_totals.tpot_ps,
        candidate_tpot_ps=candidate_totals.tpot_ps,
        stable_reference_tpot_ps=(
            Fraction(stable_ref_span, stable_count) if stable_count else None
        ),
        stable_candidate_tpot_ps=(
            Fraction(stable_cand_span, stable_count) if stable_count else None
        ),
        changed_reference_tpot_ps=(
            Fraction(changed_ref_span, changed_count) if changed_count else None
        ),
        changed_candidate_tpot_ps=(
            Fraction(changed_cand_span, changed_count) if changed_count else None
        ),
        serialization_tpot_delta_ps=Fraction(serialization_delta_ps, interval_count),
        coscheduling_tpot_delta_ps=Fraction(coscheduling_delta_ps, interval_count),
        unsplit_tpot_ratio=(
            candidate_totals.tpot_ps / reference_totals.tpot_ps
            if reference_totals.tpot_ps > 0
            else None
        ),
        stable_tpot_ratio=(
            Fraction(stable_cand_span, stable_ref_span)
            if stable_count and stable_ref_span > 0
            else None
        ),
        intervals=tuple(paired),
    )


@dataclass
class _RequestState:
    arrived_at_ps: int
    accounted_through_ps: int
    first_token_at_ps: int | None = None
    last_token_at_ps: int | None = None
    token_count: int = 0
    inter_token_sum_ps: int = 0
    inter_token_count: int = 0
    pending: LatencyAttribution = field(default_factory=LatencyAttribution)
    pending_media: MediumAttribution = field(default_factory=MediumAttribution)
    pending_steps: tuple[IntervalStepComposition, ...] = ()
    decode_intervals: tuple[DecodeIntervalRecord, ...] = ()
    ttft_attribution: LatencyAttribution = field(default_factory=LatencyAttribution)
    decode_attribution: LatencyAttribution = field(default_factory=LatencyAttribution)
    ttft_media: MediumAttribution = field(default_factory=MediumAttribution)
    decode_media: MediumAttribution = field(default_factory=MediumAttribution)
    latest_metric: RequestMetric | None = None
    pending_breakdown: CriticalPathBreakdown = field(default_factory=sum_breakdowns)
    ttft_breakdown: CriticalPathBreakdown = field(default_factory=sum_breakdowns)
    decode_breakdown: CriticalPathBreakdown = field(default_factory=sum_breakdowns)


@dataclass(frozen=True)
class RequestLatencyTotals:
    """One request's completed TTFT and TPOT with their conserved partitions.

    ``ttft_media`` and ``decode_media`` resolve the same two intervals to the
    resource that realized each stretch, so a reader can separate NVLink from
    fabric time without either component losing its own name.
    """

    request_id: str
    arrived_at_ps: int
    first_token_at_ps: int
    last_token_at_ps: int
    token_count: int
    ttft_ps: int
    tpot_ps: Fraction | None
    ttft_attribution: LatencyAttribution
    decode_attribution: LatencyAttribution
    ttft_media: MediumAttribution
    decode_media: MediumAttribution

    def __post_init__(self) -> None:
        if self.ttft_attribution.total_ps != self.ttft_ps:
            raise ValueError("TTFT attribution does not conserve TTFT")
        expected_decode_ps = self.last_token_at_ps - self.first_token_at_ps
        if self.decode_attribution.total_ps != expected_decode_ps:
            raise ValueError("decode attribution does not conserve the decode span")
        for name, attribution, media in (
            ("TTFT", self.ttft_attribution, self.ttft_media),
            ("decode", self.decode_attribution, self.decode_media),
        ):
            if not isinstance(media, MediumAttribution):
                raise TypeError(f"{name} media must be a MediumAttribution")
            if media.total_ps != attribution.total_ps:
                raise ValueError(
                    f"{name} medium partition does not conserve the {name} span"
                )
            if (
                media.queue_ps != attribution.queue_ps
                or media.kernel_ps != attribution.kernel_ps
                or media.control_ps != attribution.control_ps
                or media.collective_ps != attribution.collective_ps
            ):
                raise ValueError(
                    f"{name} medium components do not roll up to the {name} partition"
                )
        if self.tpot_ps is None:
            if self.token_count != 1:
                raise ValueError("only a single-token request may omit TPOT")
        elif self.tpot_ps * (self.token_count - 1) != expected_decode_ps:
            raise ValueError("TPOT does not reproduce the attributed decode span")


class HtsimRequestMetricReducer:
    """Project packet-level step outcomes into per-request TTFT and TPOT.

    ``arrivals`` are the declared framework-entry timestamps that the admission
    gate released against, so a request's TTFT is queue plus service and never
    starts before the request exists. Feeding the study's own step-completion
    times without those arrivals is what produced negative TTFT in the earlier
    unregistered run.
    """

    def __init__(self, arrivals: Mapping[str, int]) -> None:
        parsed: dict[str, int] = {}
        for request_id, arrived_at_ps in arrivals.items():
            if not isinstance(request_id, str) or not request_id.strip():
                raise ValueError("arrival keys must be nonblank request identities")
            if isinstance(arrived_at_ps, bool) or not isinstance(arrived_at_ps, int):
                raise TypeError(f"arrival {request_id!r} must be an integer")
            if arrived_at_ps < 0:
                raise ValueError(f"arrival {request_id!r} must be nonnegative")
            parsed[request_id] = arrived_at_ps
        self._arrivals = parsed
        self._requests: dict[str, _RequestState] = {}
        self._consumed_step_indices: set[int] = set()
        self._suppressed_requests: set[str] = set()
        self._breakdown_enabled: bool | None = None
        from simllm.core.bottleneck import BottleneckHistory
        self._bottleneck_history = BottleneckHistory()
        self._bottleneck_enabled = None
        self.bottleneck_reports = self._bottleneck_history.reports

    def register_arrival(self, request_id: str, arrived_at_ps: int) -> None:
        """Declare a live framework request's internal ID and arrival before scheduling."""
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("arrival keys must be nonblank request identities")
        if isinstance(arrived_at_ps, bool) or type(arrived_at_ps) is not int:
            raise TypeError(f"arrival {request_id!r} must be an integer")
        if arrived_at_ps < 0:
            raise ValueError(f"arrival {request_id!r} must be nonnegative")
        existing = self._arrivals.get(request_id)
        if existing is not None and existing != arrived_at_ps:
            raise ValueError(f"arrival {request_id!r} was already declared at {existing}")
        self._arrivals[request_id] = arrived_at_ps

    @property
    def latest_request_metrics(self) -> tuple[RequestMetric, ...]:
        """The most recent completed metric for each observed request."""

        return tuple(
            state.latest_metric
            for state in self._requests.values()
            if state.latest_metric is not None
        )

    def totals(self) -> tuple[RequestLatencyTotals, ...]:
        """Completed per-request TTFT and TPOT with their conserved partitions."""

        rows = []
        for request_id, state in self._requests.items():
            if state.first_token_at_ps is None or state.last_token_at_ps is None:
                continue
            rows.append(
                RequestLatencyTotals(
                    request_id=request_id,
                    arrived_at_ps=state.arrived_at_ps,
                    first_token_at_ps=state.first_token_at_ps,
                    last_token_at_ps=state.last_token_at_ps,
                    token_count=state.token_count,
                    ttft_ps=state.first_token_at_ps - state.arrived_at_ps,
                    tpot_ps=(
                        Fraction(state.inter_token_sum_ps, state.inter_token_count)
                        if state.inter_token_count
                        else None
                    ),
                    ttft_attribution=state.ttft_attribution,
                    decode_attribution=state.decode_attribution,
                    ttft_media=state.ttft_media,
                    decode_media=state.decode_media,
                )
            )
        return tuple(rows)

    def critical_path_breakdowns(self) -> dict[str, tuple[CriticalPathBreakdown, CriticalPathBreakdown]]:
        """Completed TTFT and decode partitions, available only when opted in."""
        if not self._breakdown_enabled:
            return {}
        return {
            request_id: (state.ttft_breakdown, state.decode_breakdown)
            for request_id, state in self._requests.items()
            if state.first_token_at_ps is not None
        }

    def decode_intervals(self) -> dict[str, tuple[DecodeIntervalRecord, ...]]:
        """Completed inter-token decode intervals with their step compositions."""

        return {
            request_id: state.decode_intervals
            for request_id, state in self._requests.items()
            if state.first_token_at_ps is not None
        }

    def consume(
        self,
        record: StepRecord,
        result: StepResult,
        locality: StepLocalityOutcome | None,
        *,
        packet_breakdown: PacketStepBreakdown | None = None,
        bottleneck_report=None,
        suppressed_request_ids: frozenset[str] | set[str] = frozenset(),
    ) -> tuple[RequestMetric, ...]:
        """Reduce one executed step and commit its request-metric history."""

        if not isinstance(record, StepRecord):
            raise TypeError("record must be a StepRecord")
        if not isinstance(result, StepResult):
            raise TypeError("result must be a StepResult")
        if result.step_index != record.step_index:
            raise ValueError("StepResult belongs to another StepRecord")
        if record.step_index in self._consumed_step_indices:
            raise ValueError(f"step index has already been reduced: {record.step_index}")
        released_at_ps = record.virtual_time_ps
        if result.completed_at_ps != released_at_ps + result.step_latency_ps:
            raise ValueError("StepResult completion disagrees with its own makespan")
        bottleneck_enabled = bottleneck_report is not None
        if self._bottleneck_enabled is not None and self._bottleneck_enabled != bottleneck_enabled:
            raise ValueError("request history cannot mix enabled and absent bottleneck reports")
        if bottleneck_report is not None:
            bottleneck_report.validate_result(result)
        enabled = packet_breakdown is not None
        if self._breakdown_enabled is not None and enabled != self._breakdown_enabled:
            raise ValueError("request history cannot mix enabled and absent packet breakdowns")
        step = attribute_step_detail(result, locality, packet_breakdown=packet_breakdown)
        step_attribution = step.attribution
        step_media = step.media

        sampled = sampled_request_ids(record)
        states = {
            request_id: replace(state)
            for request_id, state in self._requests.items()
        }
        step_composition = (
            IntervalStepComposition(
                step_index=record.step_index,
                scheduled=tuple(
                    ScheduledStepMember(
                        request_id=member.request_id,
                        phase=member.phase,
                        num_new_tokens=member.num_new_tokens,
                        context_length=member.context_length,
                    )
                    for member in record.scheduled
                ),
            )
            if record.scheduled
            else None
        )
        suppressed = set(self._suppressed_requests) | set(suppressed_request_ids)
        metrics: list[RequestMetric] = []
        for scheduled in record.scheduled:
            assert step_composition is not None
            request_id = scheduled.request_id
            if request_id in suppressed:
                arrived_at_ps = self._arrivals.get(request_id)
                if arrived_at_ps is None:
                    raise ValueError(
                        f"scheduled request {request_id!r} has no declared arrival"
                    )
                if arrived_at_ps > released_at_ps:
                    raise ValueError(
                        f"scheduled request {request_id!r} predates its arrival at "
                        f"{arrived_at_ps} ps"
                    )
                continue
            state = states.get(request_id)
            if state is None:
                arrived_at_ps = self._arrivals.get(request_id)
                if arrived_at_ps is None:
                    raise ValueError(
                        f"scheduled request {request_id!r} has no declared arrival"
                    )
                if arrived_at_ps > released_at_ps:
                    raise ValueError(
                        f"scheduled request {request_id!r} predates its arrival at "
                        f"{arrived_at_ps} ps"
                    )
                state = _RequestState(
                    arrived_at_ps=arrived_at_ps,
                    accounted_through_ps=arrived_at_ps,
                )
                states[request_id] = state
            if released_at_ps < state.accounted_through_ps:
                raise ValueError(f"request {request_id!r} would move backward in time")
            queue_ps = released_at_ps - state.accounted_through_ps
            interval = (
                state.pending + LatencyAttribution(queue_ps=queue_ps) + step_attribution
            )
            interval_media = (
                state.pending_media + MediumAttribution(queue_ps=queue_ps) + step_media
            )
            interval_steps = state.pending_steps + (step_composition,)
            interval_breakdown = sum_breakdowns()
            if packet_breakdown is not None:
                interval_breakdown = sum_breakdowns(
                    state.pending_breakdown, dependency_breakdown(queue_ps),
                    packet_breakdown.breakdown,
                )
                if interval_breakdown.operation_latency_ps != interval.total_ps:
                    raise ValueError("request breakdown does not conserve its interval")
            state.accounted_through_ps = result.completed_at_ps

            if request_id not in sampled:
                state.pending = interval
                state.pending_media = interval_media
                state.pending_steps = interval_steps
                state.pending_breakdown = interval_breakdown
                continue

            if state.first_token_at_ps is None:
                latency_ps = result.completed_at_ps - state.arrived_at_ps
                state.first_token_at_ps = result.completed_at_ps
                state.ttft_attribution = interval
                state.ttft_media = interval_media
                state.ttft_breakdown = interval_breakdown
                ttft_ps = latency_ps
            else:
                assert state.last_token_at_ps is not None
                started_at_ps = state.last_token_at_ps
                latency_ps = result.completed_at_ps - started_at_ps
                ttft_ps = state.first_token_at_ps - state.arrived_at_ps
                state.inter_token_sum_ps += latency_ps
                state.inter_token_count += 1
                state.decode_attribution = state.decode_attribution + interval
                state.decode_media = state.decode_media + interval_media
                state.decode_breakdown = sum_breakdowns(state.decode_breakdown, interval_breakdown)
                state.decode_intervals = state.decode_intervals + (
                    DecodeIntervalRecord(
                        request_id=request_id,
                        interval_index=state.inter_token_count,
                        from_token_index=state.token_count,
                        to_token_index=state.token_count + 1,
                        started_at_ps=started_at_ps,
                        completed_at_ps=result.completed_at_ps,
                        latency_ps=latency_ps,
                        attribution=interval,
                        media=interval_media,
                        steps=interval_steps,
                    ),
                )
            if interval.total_ps != latency_ps:
                raise ValueError(
                    f"request {request_id!r} interval attribution does not conserve "
                    "elapsed time"
                )
            if interval_media.total_ps != latency_ps:
                raise ValueError(
                    f"request {request_id!r} medium partition does not conserve "
                    "elapsed time"
                )
            state.token_count += 1
            state.last_token_at_ps = result.completed_at_ps
            metric = RequestMetric(
                request_id=request_id,
                phase=scheduled.phase,
                token_index=state.token_count,
                completed_at_ps=result.completed_at_ps,
                latency_ps=latency_ps,
                ttft_ps=ttft_ps,
                tpot_ps=(
                    Fraction(state.inter_token_sum_ps, state.inter_token_count)
                    if state.inter_token_count
                    else None
                ),
                attribution=interval,
                additive_visit_totals=_NO_VISIT_TOTALS,
            )
            state.latest_metric = metric
            state.pending = LatencyAttribution()
            state.pending_media = MediumAttribution()
            state.pending_steps = ()
            state.pending_breakdown = sum_breakdowns()
            metrics.append(metric)

        if bottleneck_report is not None:
            self._bottleneck_history.consume(
                record,
                replace(result, request_metrics=tuple(metrics)),
                bottleneck_report.step,
                {
                    s.request_id: bottleneck_report.step
                    for s in record.scheduled
                    if s.request_id not in suppressed
                },
                self._arrivals,
            )
        self._bottleneck_enabled = bottleneck_enabled
        self._breakdown_enabled = enabled
        self._requests = states
        self._suppressed_requests = suppressed
        self._consumed_step_indices.add(record.step_index)
        return tuple(metrics)


DEFAULT_NEAR_CROSSING_FACTOR = Fraction(2, 1)


def _normalize_near_factor(near_factor: object) -> Fraction:
    if isinstance(near_factor, bool) or not isinstance(near_factor, (int, Fraction)):
        raise TypeError("near_factor must be an integer or Fraction")
    factor = (
        near_factor
        if isinstance(near_factor, Fraction)
        else Fraction(near_factor, 1)
    )
    if factor < 1:
        raise ValueError("near_factor must be at least 1")
    return factor


def _resolve_locality_artifact_terms(
    locality: StepLocalityOutcome,
) -> tuple[
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[str, ...],
    tuple[tuple[str, ...], ...],
]:
    composed = locality.composed_phase_service_ps
    fabric = locality.fabric_phase_service_ps
    if len(composed) != len(fabric):
        raise ValueError("composed and fabric artifact services disagree in length")
    published = (
        locality.local_phase_service_ps,
        locality.base_phase_latency_ps,
        locality.local_phase_medium,
    )
    if any(published):
        local, base, medium = published
        if any(len(entry) != len(composed) for entry in published):
            raise ValueError(
                "the per-artifact medium projection disagrees in length with the "
                "executed artifact services"
            )
    else:
        local, base, medium = _legacy_medium_projection(locality)
    registration = locality.registration_phase_cost_ps
    if registration:
        if not any(published):
            raise ValueError(
                "request attribution of a registration cost requires the "
                "per-artifact medium projection"
            )
        if len(registration) != len(composed):
            raise ValueError(
                "the per-artifact registration projection disagrees in length "
                "with the executed artifact services"
            )
    else:
        registration = (0,) * len(composed)
    floor = locality.collective_floor_phase_ps
    if floor:
        if not any(published):
            raise ValueError(
                "request attribution of an aggregate collective floor requires "
                "the per-artifact medium projection"
            )
        if len(floor) != len(composed):
            raise ValueError(
                "the per-artifact aggregate floor projection disagrees in length "
                "with the executed artifact services"
            )
    else:
        floor = (0,) * len(composed)
    operation_ids = locality.artifact_operation_ids
    if operation_ids:
        if len(operation_ids) != len(composed):
            raise ValueError(
                "artifact_operation_ids disagrees in length with the executed "
                "artifact services"
            )
        normalized_ops = tuple(tuple(entry) for entry in operation_ids)
    else:
        normalized_ops = ((),) * len(composed)
    return composed, fabric, local, base, floor, registration, medium, normalized_ops


@dataclass(frozen=True)
class ArtifactCrossingPoint:
    """Read-only per-artifact ownership and media-proximity projection (BACK-45)."""

    artifact_index: int
    operation_ids: tuple[str, ...]
    medium: str
    owner: str
    local_ps: int
    fabric_ps: int
    realized_ps: int
    fixed_ps: int
    composed_ps: int
    masked_nvlink_ps: int
    masked_fabric_ps: int
    is_mixed_media: bool
    dominance_ratio: Fraction | None
    local_over_fabric_ratio: Fraction | None
    is_near_crossing: bool


@dataclass(frozen=True)
class StepCrossingReport:
    """Per-step crossing-boundary summary over all executed serial artifacts."""

    step_index: int
    near_factor: Fraction
    step_attribution: StepAttribution
    artifacts: tuple[ArtifactCrossingPoint, ...]
    mixed_media_count: int
    near_crossing_count: int
    co_critical_count: int
    nvlink_owned_mixed_count: int
    fabric_owned_mixed_count: int
    min_mixed_dominance_ratio: Fraction | None
    max_mixed_dominance_ratio: Fraction | None


@dataclass(frozen=True)
class ArtifactOwnershipFlip:
    """Pairwise per-artifact ownership comparison across two step executions."""

    artifact_index: int
    operation_ids: tuple[str, ...]
    reference_owner: str
    candidate_owner: str
    reference_local_ps: int
    reference_fabric_ps: int
    candidate_local_ps: int
    candidate_fabric_ps: int
    flipped: bool


@dataclass(frozen=True)
class StepOwnershipFlipComparison:
    """Signed step-level media and ownership-flip report across two runs."""

    step_index: int
    near_factor: Fraction
    reference: StepCrossingReport
    candidate: StepCrossingReport
    artifacts: tuple[ArtifactOwnershipFlip, ...]
    flipped_indices: tuple[int, ...]
    flip_counts_by_pair: tuple[tuple[str, str, int], ...]
    nvlink_ps_delta: int
    fabric_ps_delta: int
    co_critical_ps_delta: int
    masked_nvlink_ps_delta: int
    masked_fabric_ps_delta: int
    step_latency_delta_ps: int


def inspect_step_crossing(
    result: StepResult,
    locality: StepLocalityOutcome | None,
    *,
    near_factor: Fraction | int = DEFAULT_NEAR_CROSSING_FACTOR,
) -> StepCrossingReport:
    """Inspect per-artifact media proximity and crossing ownership for one step."""

    factor = _normalize_near_factor(near_factor)
    if locality is None:
        raise ValueError(
            "crossing inspection requires a simulated StepLocalityOutcome"
        )
    step_detail = attribute_step_detail(result, locality)
    (
        composed,
        fabric,
        local,
        base,
        floor,
        registration,
        medium,
        operation_ids,
    ) = _resolve_locality_artifact_terms(locality)

    points: list[ArtifactCrossingPoint] = []
    mixed_ratios: list[Fraction] = []
    near_count = 0
    co_critical_count = 0
    nvlink_mixed_count = 0
    fabric_mixed_count = 0

    for index, entry in enumerate(
        zip(
            composed,
            fabric,
            local,
            base,
            floor,
            registration,
            medium,
            operation_ids,
            strict=True,
        )
    ):
        (
            composed_ps,
            fabric_ps,
            local_ps,
            base_ps,
            floor_ps,
            registration_ps,
            artifact_medium,
            artifact_ops,
        ) = entry
        ownership = _artifact_ownership(
            index=index,
            composed_ps=composed_ps,
            fabric_ps=fabric_ps,
            local_ps=local_ps,
            base_ps=base_ps,
            floor_ps=floor_ps,
            registration_ps=registration_ps,
            medium=artifact_medium,
        )
        is_mixed = (
            artifact_medium == NVLINK_MEDIUM and local_ps > 0 and fabric_ps > 0
        )
        if is_mixed:
            dominance = Fraction(max(local_ps, fabric_ps), min(local_ps, fabric_ps))
            local_over_fabric = Fraction(local_ps, fabric_ps)
            near = dominance <= factor
            mixed_ratios.append(dominance)
            if near:
                near_count += 1
            if ownership.owner == CO_CRITICAL_OWNER:
                co_critical_count += 1
            elif ownership.owner == NVLINK_OWNER:
                nvlink_mixed_count += 1
            elif ownership.owner == FABRIC_OWNER:
                fabric_mixed_count += 1
        else:
            dominance = None
            local_over_fabric = None
            near = False
            if ownership.owner == CO_CRITICAL_OWNER:
                co_critical_count += 1

        points.append(
            ArtifactCrossingPoint(
                artifact_index=index,
                operation_ids=artifact_ops,
                medium=artifact_medium,
                owner=ownership.owner,
                local_ps=local_ps,
                fabric_ps=fabric_ps,
                realized_ps=ownership.owned_ps,
                fixed_ps=ownership.base_ps + ownership.floor_ps + ownership.registration_ps,
                composed_ps=composed_ps,
                masked_nvlink_ps=ownership.masked_nvlink_ps,
                masked_fabric_ps=ownership.masked_fabric_ps,
                is_mixed_media=is_mixed,
                dominance_ratio=dominance,
                local_over_fabric_ratio=local_over_fabric,
                is_near_crossing=near,
            )
        )

    return StepCrossingReport(
        step_index=result.step_index,
        near_factor=factor,
        step_attribution=step_detail,
        artifacts=tuple(points),
        mixed_media_count=len(mixed_ratios),
        near_crossing_count=near_count,
        co_critical_count=co_critical_count,
        nvlink_owned_mixed_count=nvlink_mixed_count,
        fabric_owned_mixed_count=fabric_mixed_count,
        min_mixed_dominance_ratio=min(mixed_ratios) if mixed_ratios else None,
        max_mixed_dominance_ratio=max(mixed_ratios) if mixed_ratios else None,
    )


def compare_step_ownership_flip(
    reference_result: StepResult,
    reference_locality: StepLocalityOutcome | None,
    candidate_result: StepResult,
    candidate_locality: StepLocalityOutcome | None,
    *,
    near_factor: Fraction | int = DEFAULT_NEAR_CROSSING_FACTOR,
) -> StepOwnershipFlipComparison:
    """Compare per-artifact ownership and signed media shifts across two step runs."""

    ref_report = inspect_step_crossing(
        reference_result, reference_locality, near_factor=near_factor
    )
    cand_report = inspect_step_crossing(
        candidate_result, candidate_locality, near_factor=near_factor
    )
    if ref_report.step_index != cand_report.step_index:
        raise ValueError(
            f"reference step_index {ref_report.step_index} disagrees with "
            f"candidate step_index {cand_report.step_index}"
        )
    if len(ref_report.artifacts) != len(cand_report.artifacts):
        raise ValueError(
            f"reference artifact count {len(ref_report.artifacts)} disagrees with "
            f"candidate artifact count {len(cand_report.artifacts)}"
        )

    flips: list[ArtifactOwnershipFlip] = []
    flipped_indices: list[int] = []
    pair_counts: dict[tuple[str, str], int] = {}

    for ref_art, cand_art in zip(
        ref_report.artifacts, cand_report.artifacts, strict=True
    ):
        if ref_art.medium != cand_art.medium:
            raise ValueError(
                f"artifact[{ref_art.artifact_index}] medium changed from "
                f"{ref_art.medium!r} to {cand_art.medium!r}"
            )
        if (
            ref_art.operation_ids
            and cand_art.operation_ids
            and ref_art.operation_ids != cand_art.operation_ids
        ):
            raise ValueError(
                f"artifact[{ref_art.artifact_index}] operation_ids changed from "
                f"{ref_art.operation_ids!r} to {cand_art.operation_ids!r}"
            )
        ops = ref_art.operation_ids or cand_art.operation_ids
        flipped = ref_art.owner != cand_art.owner
        if flipped:
            flipped_indices.append(ref_art.artifact_index)
            pair = (ref_art.owner, cand_art.owner)
            pair_counts[pair] = pair_counts.get(pair, 0) + 1
        flips.append(
            ArtifactOwnershipFlip(
                artifact_index=ref_art.artifact_index,
                operation_ids=ops,
                reference_owner=ref_art.owner,
                candidate_owner=cand_art.owner,
                reference_local_ps=ref_art.local_ps,
                reference_fabric_ps=ref_art.fabric_ps,
                candidate_local_ps=cand_art.local_ps,
                candidate_fabric_ps=cand_art.fabric_ps,
                flipped=flipped,
            )
        )

    ref_media = ref_report.step_attribution.media
    cand_media = cand_report.step_attribution.media
    ref_masked = ref_report.step_attribution.masked
    cand_masked = cand_report.step_attribution.masked

    return StepOwnershipFlipComparison(
        step_index=ref_report.step_index,
        near_factor=ref_report.near_factor,
        reference=ref_report,
        candidate=cand_report,
        artifacts=tuple(flips),
        flipped_indices=tuple(flipped_indices),
        flip_counts_by_pair=tuple(
            (src, dst, count) for (src, dst), count in sorted(pair_counts.items())
        ),
        nvlink_ps_delta=cand_media.nvlink_ps - ref_media.nvlink_ps,
        fabric_ps_delta=cand_media.fabric_ps - ref_media.fabric_ps,
        co_critical_ps_delta=cand_media.co_critical_ps - ref_media.co_critical_ps,
        masked_nvlink_ps_delta=cand_masked.nvlink_ps - ref_masked.nvlink_ps,
        masked_fabric_ps_delta=cand_masked.fabric_ps - ref_masked.fabric_ps,
        step_latency_delta_ps=(
            candidate_result.step_latency_ps - reference_result.step_latency_ps
        ),
    )


__all__ = [
    "CO_CRITICAL_OWNER",
    "DEFAULT_NEAR_CROSSING_FACTOR",
    "FABRIC_OWNER",
    "KERNEL_OWNER",
    "NVLINK_OWNER",
    "UNSERVICED_OWNER",
    "ArtifactCrossingPoint",
    "ArtifactOwnershipFlip",
    "DecodeIntervalRecord",
    "HtsimRequestMetricReducer",
    "IntervalStepComposition",
    "MaskedMediumService",
    "MediumAttribution",
    "PairedDecodeIntervalComparison",
    "RequestLatencyTotals",
    "RequestTpotCompositionComparison",
    "ScheduledStepMember",
    "StepAttribution",
    "StepCrossingReport",
    "StepOwnershipFlipComparison",
    "attribute_step",
    "attribute_step_detail",
    "compare_request_tpot_composition",
    "compare_step_ownership_flip",
    "inspect_step_crossing",
]
