"""Closed-loop step sink: checked graph projections executed by ``htsim_rnic``.

:class:`HtsimStepSink` implements the adapters' step-sink contract (a
callable ``StepRecord -> StepResult | None``): for every scheduler step it
lowers the step once to an authoritative ``ExecutionGraph``, projects its
ordering into GOAL artifacts, executes them on a configured ``htsim_rnic``
profile, and returns the simulated makespan as the step latency. Plugged into
``simllm.adapters.vllm.configure(step_sink=...)`` or
``simllm.adapters.sglang.configure(step_sink=...)`` this closes the loop:
the network's completion time advances the virtual clock the frontend
scheduler sees.

The explicit ``flow_session`` option retains one native backend across a
checked step's ordered GOAL artifacts and publishes its original graph events.
Its absence runs each artifact in an isolated backend process.
:class:`HtsimPersistentStepSink` accelerates a finite replay whose records are
known before the scheduler consumes them by preparing complete step plans in a
local worker pool, then serving their results in record order. The default
configuration isolates artifacts; ``flow_session`` retains state within each
step. Multi-artifact
``rnic-cn`` plans therefore require ``flow_session``; the stateless
``rnic-nn`` profiles remain supported.

A step with no collective work returns ``None``: the TP world has size 1
(or the dims declare no experts, or no EP group is configured) and the
record is a drain record with zero new tokens. ``None`` tells the adapter
that its own compute-only estimate stands, which is exactly right when
there is no network work to simulate. With MoE dims and ``ep_ranks``
configured, the authoritative graph additionally carries the dispatch and
combine all-to-alls of every layer. The legacy direct renderer remains the
byte-locked diagnostic and can be selected as the independent
``atlahs-goal`` dependency cross-check. A cross-check records ordering,
phase-frontier and completion differences without changing the graph-owned
``StepResult``. Active graph-projection artifacts have their own explicitly
accepted manifest.

When ``placement_manifest`` is present, the sink classifies every expanded
directed segment before rendering. Same-node segments become analytic
per-endpoint NVLink service and only cross-node segments reach ``htsim``.
Omitting placement selects all-remote classification. The historical direct
renderer remains available as a diagnostic, but the active sink uses the
checked graph projection. Distributed whole-operation barriers become ordered
artifact boundaries because the pinned GOAL compiler resolves dependency
labels inside one rank block. Dependency cross-check selection stays a
diagnostic switch and never names a fidelity level.

``StepLocalityOutcome`` publishes, for every executed artifact, its analytic
local service, its semantic collective base latency, aggregate floor,
registration cost and the medium that owns the local term. An artifact
composes as registration plus base plus aggregate floor plus the maximum of
its local and fabric service. That projection is the evidence a downstream
reducer needs to charge the artifact to the resource that actually decided
its finish time, rather than refusing every step that carries NVLink work.

An explicit ``collective_latency_profile`` adds one calibrated base latency at
the semantic collective boundary and selects that profile's local endpoint
rate. The default and explicit ``legacy`` selectors retain every historical
artifact and timestamp. The backend remains authoritative for propagation,
wire serialization and contention; the calibrated run record exposes its raw
transport beside the added base and a separately named propagation reference.

``collective_fixed_cost_envelope`` with ``collective_fixed_cost_arm`` is the
same selection expressed as one arm of a named bracket, so a study can run the
``off``, ``lower`` and ``upper`` arms and publish the interval instead of one
silently chosen constant. The two spellings are mutually exclusive, and the
``off`` arm resolves to no profile at all, which is exactly the default path.

An active arm also serves the bytes inside a node at the rate that was fitted with
its fixed cost. ``collective_endpoint_rate="declared"`` keeps
``nvlink_bandwidth_bytes_per_second`` on every arm, so that the arms differ by their
fixed cost alone, and admits the packet-level null network as well. The networks
charge their propagation in every round, a ring all-reduce thus ``2 (W-1)`` times.
``collective_propagation_per_round=True`` books it that way in the ledger and in the
deduction; the default counts it once per collective, as the accepted studies do.

An explicit ``collective_floor_calibration`` replaces the analytic local
serializer of a fully intra-node ring all-reduce with two aggregate measured
halves, reduce-scatter then all-gather. Each half distributes its fitted byte
slope over the ring phases and charges its fitted floor once outside the
local/fabric maximum. Because that complete measured floor already contains
launch and synchronization, and cannot identify a disjoint registration cost,
the selection refuses a semantic base profile, registration charge, non-ideal
host launch model or second NVLink rate. Other collective algorithms and mixed
local/fabric integration fail closed instead of silently transferring the
H200 fit. An out-of-range estimate is also refused before it reaches a
``StepResult`` unless ``acknowledge_collective_floor_transfer=True`` is set;
an accepted transfer is stamped in its timing outcome.

``artifact_order="dependencies"`` also runs graphs whose operations overlap: a shared
expert beside the exchange of the routed experts, or a rank that computes longer than
the tensor-parallel group beside it. Each operation then starts when its own
predecessors have ended, and ``graph_schedules`` says when, and which chain of
operations decided the step. The locality outcome and the request attribution follow
that chain. Two transfers that overlap on a port need ``flow_session``.

The provider object, profile string and placement-manifest presence remain the
operational selectors. ``HtsimStepSinkConfig`` reports the levels they select
in ``selected_precision_levels``, and an explicit ``precision`` surface that
disagrees with any of them is refused during configuration validation, before
the workdir, any GOAL artifact or any backend process exists.

``emit_packet_breakdown=True`` retains executed artifact visits in
``packet_breakdowns``. Each entry projects the runtime's five conserved
segments, CompletionEvent rows and an artifact-level RuntimeReport. Pass it
as ``packet_breakdown=`` to the request reducer, and serialize it beside the
unchanged StepResult with ``packet_step_to_json``. Disabled selection adds
no artifact or serialized result key. Preparation retains this evidence until
the corresponding record is consumed.

Providers may opt into an exact per-layer duration breakdown. The sink checks
that it sums to the fused estimate and emits the unequal layer costs. Existing
providers inherit the optional hook's ``None`` result and retain the historical
even timing split. An optional exact sample count on the record prices
the LM head correctly; its absence retains the historical scheduled-request
approximation.
"""

from __future__ import annotations

import copy
import csv
import hashlib
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import InitVar, asdict, dataclass, field, fields, replace
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

from simllm.backends.dependency_cross_check import (
    DependencyCrossCheckPlan,
    DependencyCrossCheckReport,
    complete_dependency_cross_check,
    plan_dependency_cross_check,
)
from simllm.backends.flow_session import FlowSession, FlowSessionConfig
from simllm.backends.graph_schedule import (
    StepGraphSchedule,
    build_graph_schedule,
    planned_predecessors,
)
from simllm.backends.htsim_rnic import (
    RNIC_PROFILES,
    FlowCompletion,
    HtsimRnicConfig,
    RnicRunResult,
    find_htsim_rnic,
    prepare_htsim_child_lifetime,
    run_htsim_rnic,
)
from simllm.backends.step_lowerer import (
    SerialStepLowerer,
    SerialStepLowererConfig,
    adopt_expert_exchange,
)
from simllm.compute import (
    GPU_ENVELOPES,
    ComputeProvider,
    GpuSpec,
    HostInitiationModel,
    ModelDims,
    RooflineProvider,
)
from simllm.core import (
    CollectiveWork,
    DependencyLevel,
    LocalityLevel,
    PrecisionConfig,
    StepRecord,
    StepResult,
    check_precision_selection,
    compute_level_for_provider,
    locality_level_for_placement,
    network_level_for_profile,
)
from simllm.goal import to_binary
from simllm.placement import FabricTopologyManifest, PlacementManifest, RankMapper
from simllm.placement.mapper import GOAL_RANK_MAPPINGS
from simllm.traffic import (
    ARTIFACT_ORDERS,
    COLLECTIVE_EVIDENCE_CLASSES,
    COLLECTIVE_FIXED_COST_ARMS,
    COLLECTIVE_FLOOR_TRANSFERRED,
    DEFAULT_NVLINK_BANDWIDTH_BYTES_PER_SECOND,
    ClassifiedCommunicationPhase,
    CollectiveCompletionCalibration,
    CollectiveCompletionEstimate,
    CollectiveFixedCostEnvelope,
    CollectiveFloorCalibration,
    CollectiveFloorEstimate,
    CollectiveLatencyProfile,
    CollectiveRegistrationEvent,
    CollectiveRegistrationLedger,
    CollectiveRegistrationModel,
    ExpertExchange,
    FabricGoalProjection,
    MoeActivationPrecision,
    MoeLayerComputeSplit,
    RoutedMoeSupply,
    StepCollectiveForm,
    StepLocalityPlan,
    critical_collective_endpoint_bytes,
    distribute_collective_serialization_ps,
    plan_execution_graph_locality,
    plan_fabric_goal_projection,
    project_execution_graph_goal,
    render_fabric_phase_goal,
    render_step_goal,
    resolve_collective_fixed_cost_envelope,
    resolve_collective_latency_profile,
    resolve_collective_registration,
    resolve_h200_collective_authority,
    validate_execution_graph_locality_projection,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from simllm.backends.goal_session import GoalArtifactResult, GoalTraceSnapshot
    from simllm.backends.packet_breakdown import PacketStepBreakdown
    from simllm.backends.peer_step import PeerPacketConfig, PeerStepEvidence
    from simllm.backends.session_projection import SessionStepEvidence
    from simllm.backends.step_attribution import HtsimRequestMetricReducer
    from simllm.backends.step_lowerer import SerialStepTiming
    from simllm.core import ExecutionGraph

_STATEFUL_MULTI_ARTIFACT_PROFILES = frozenset({"rnic-cn"})
DEPENDENCY_CROSS_CHECK_MODES = ("atlahs-goal",)
#: who sets the rate inside a node while a fixed cost is charged: the profile that was
#: fitted with it, or ``nvlink_bandwidth_bytes_per_second``
COLLECTIVE_ENDPOINT_RATES = ("profile", "declared")
#: the networks whose latency is one propagation reference in every round
_NULL_NETWORK_PROFILES = ("rnic-nn", "rnic-nn-fluid")
_UNIQUE_NIC_PROFILES = ("rnic-nn", "rnic-nn-fluid")
UNIQUE_NIC_SEAMS = (
    "peer_packet",
    "flow_session",
    "dependency_cross_check",
    "topology",
)


class CollectiveFloorTransferError(ValueError):
    """Raised when a transferred aggregate estimate lacks acknowledgement."""


def _require_nonnegative_timing(name: str, value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


@dataclass(frozen=True)
class FabricSegmentCompletion:
    """One backend completion row joined to the semantic segment it carried.

    Start and completion times are relative to the artifact's own backend run,
    exactly as the completion CSV reports them.
    """

    artifact_id: str
    phase_id: str
    source_rank: int
    destination_rank: int
    tag: int
    goal_source_rank: int
    goal_destination_rank: int
    rendered_tag: int
    payload_bytes: int
    start_time_ps: int
    completion_time_ps: int
    fct_ps: int


@dataclass(frozen=True)
class StepFabricJoinOutcome:
    """Every fabric completion row of one unique-nic step, joined through its table."""

    step_index: int
    goal_rank_mapping: str
    tag_multiplier: int
    segments: tuple[FabricSegmentCompletion, ...]


@dataclass
class HtsimStepSinkConfig:
    """One closed-loop deployment under simulation.

    ``tp_ranks`` are semantic global ranks of the tensor-parallel group (e.g.
    ``manifest.group_ranks(0, "tp")`` of a declared manifest under the
    gpu-rank mapping). Locality is classified before the later GOAL endpoint
    projection. ``dims`` is the per-rank sharded geometry the same deployment
    declares. ``ep_ranks`` is the optional expert-parallel
    group: when the dims declare experts (``dims.num_experts > 0``) and
    ``ep_ranks`` are given, the graph includes the per-layer MoE dispatch and
    combine all-to-alls over these ranks; leaving it ``None`` (or using dense
    dims) keeps the legacy direct-renderer diagnostic unchanged.
    ``routed_moe_supply`` optionally replaces uniform pair sizes with captured
    request routing at an explicit expert-placement epoch; its absence retains
    uniform routing. ``topology`` is optional: the null-network profiles
    (``rnic-nn``, ``rnic-nn-fluid``) run on the generated manifold,
    ``rnic-cn`` takes a Clos topology file.
    ``dependency_cross_check="atlahs-goal"`` runs the independently rendered
    direct schedule after the authoritative graph projection and publishes a
    diagnostic report. It never selects the scheduler-visible result.
    ``goal_rank_mapping="unique-nic"`` with ``fabric_manifest`` gives every NIC
    one GOAL rank on the null-network profiles; the peer packet, flow session,
    dependency cross-check and physical topology seams refuse it.
    """

    profile: str
    tp_ranks: Sequence[int]
    dims: ModelDims
    workdir: Path
    ep_ranks: Sequence[int] | None = None
    linkspeed_bps: int = 400_000_000_000
    topology: Path | None = None
    provider: ComputeProvider = field(default_factory=lambda: RooflineProvider(efficiency=0.7))
    gpu: GpuSpec = GPU_ENVELOPES["b100"]
    host_model: HostInitiationModel = field(default_factory=HostInitiationModel.ideal)
    #: one physical authority per checked step; absent preserves the old path
    flow_session: FlowSessionConfig | None = field(default=None, kw_only=True)
    #: retained physical local packet authority; absence preserves analytic timing
    peer_packet: PeerPacketConfig | None = field(default=None, kw_only=True)
    #: read-only runtime visits and conserved breakdown; absent by default
    emit_packet_breakdown: bool = field(default=False, kw_only=True)
    emit_bottleneck_report: bool = field(default=False, kw_only=True)
    bottleneck_kernel_cells: Mapping | None = field(default=None, kw_only=True)
    #: first GOAL tag; each allreduce takes a disjoint 2(W-1)-tag block
    base_tag: int = 1000
    #: explicit GOAL rank count for topology padding; None keeps inferred sizing
    num_goal_ranks: int | None = None
    #: optional captured routing and explicit placement-epoch supply
    routed_moe_supply: RoutedMoeSupply | None = None
    #: optional directional dispatch and combine activation element widths
    moe_activation_precision: MoeActivationPrecision | None = None
    #: regression-only negative control; production runs must retain False
    unsafe_disable_child_lifetime_binding: bool = False
    #: optional physical-placement authority; None is exact all-remote compatibility
    placement_manifest: PlacementManifest | None = None
    #: GOAL endpoint projection; ``gpu-rank`` is the exact default path
    goal_rank_mapping: str = field(default="gpu-rank", kw_only=True)
    #: NIC authority ``unique-nic`` requires; None keeps the default path
    fabric_manifest: FabricTopologyManifest | None = field(default=None, kw_only=True)
    #: declared one-direction flat per-source NVLink rate; analytic, uncalibrated
    nvlink_bandwidth_bytes_per_second: int = (
        DEFAULT_NVLINK_BANDWIDTH_BYTES_PER_SECOND
    )
    #: optional independent dependency executor; a diagnostic, never a seam level
    dependency_cross_check: str | None = None
    #: absolute completion-time difference reported by the selected cross-check
    dependency_cross_check_tolerance_ps: int = 0
    #: optional explicit fidelity surface checked against the legacy spellings
    precision: PrecisionConfig | None = None
    #: calibrated base-latency model; None and ``legacy`` select the exact off path
    collective_latency_profile: str | CollectiveLatencyProfile | None = None
    #: named per-collective fixed-cost bracket; None keeps the unbracketed surface
    collective_fixed_cost_envelope: str | CollectiveFixedCostEnvelope | None = None
    #: which arm of that bracket to charge; ``off`` is the exact default path
    collective_fixed_cost_arm: str = "off"
    #: subtract backend-priced propagation from complete source intercepts (TRAF-37)
    deduplicate_backend_propagation: bool = False
    #: one of ``COLLECTIVE_ENDPOINT_RATES``; ``declared`` keeps the declared rate on
    #: every arm, so that the arms differ by their fixed cost alone
    collective_endpoint_rate: str = field(default="profile", kw_only=True)
    #: book and deduct the propagation in every round that crosses the fabric, as the
    #: network charges it, instead of once per collective
    collective_propagation_per_round: bool = field(default=False, kw_only=True)
    #: one-time channel-and-buffer registration model; None is the exact off path
    collective_registration: str | CollectiveRegistrationModel | None = None
    #: optional aggregate H200 completion authority; None is the exact off path
    collective_floor_calibration: (
        CollectiveFloorCalibration | CollectiveCompletionCalibration | None
    ) = None
    #: explicit named H200 collective authority ID or 'off'; None defers to collective_floor_calibration
    collective_floor_authority: str | None = None
    #: source dtype named explicitly because a byte width cannot distinguish half
    collective_floor_dtype: str | None = None
    #: deliberate acceptance required before a transferred estimate reaches metrics
    acknowledge_collective_floor_transfer: bool = False
    #: optional explicit MoE layer compute/collective split (TRAF-9); None keeps whole-layer serial
    moe_layer_split: (
        MoeLayerComputeSplit
        | Callable[[StepRecord, SerialStepTiming], MoeLayerComputeSplit]
        | None
    ) = None
    #: optional per-rank resident expert counts for uneven or all-owner MoE (PLACE-8)
    local_experts_by_rank: Mapping[int, int] | None = field(
        default=None, kw_only=True
    )
    #: opt-in execution seams enabled under ``goal_rank_mapping='unique-nic'`` (PLACE-10)
    unique_nic_seams: Sequence[str] = field(default=(), kw_only=True)
    #: opt-in strict FabricGoalProjection completion join under ``gpu-rank`` (PLACE-10)
    enforce_fabric_completion_join: bool = field(default=False, kw_only=True)
    #: opt-in full-population uniform MoE token count per EP rank (PLACE-10)
    uniform_tokens_per_rank: int | None = field(default=None, kw_only=True)
    #: declared expert exchange and sequence parallelism; None infers a reducing
    #: all-to-all from ``ep_ranks``
    collective_form: StepCollectiveForm | None = field(default=None, kw_only=True)
    #: one of ``ARTIFACT_ORDERS``; ``dependencies`` also runs graphs whose operations
    #: overlap, each of them as soon as its own predecessors have ended
    artifact_order: str = field(default="causal-levels", kw_only=True)
    #: immutable collective-floor authority resolved during validation, never set by a caller
    resolved_collective_floor_calibration: (
        CollectiveFloorCalibration | CollectiveCompletionCalibration | None
    ) = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )
    #: immutable registration model resolved during validation, never set by a caller
    resolved_collective_registration: CollectiveRegistrationModel | None = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )
    #: immutable envelope resolved during validation, never set by a caller
    resolved_collective_fixed_cost_envelope: CollectiveFixedCostEnvelope | None = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )
    #: immutable profile resolved during validation, never set by a caller
    resolved_collective_latency_profile: CollectiveLatencyProfile | None = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )
    #: evidence class published for this selection, downgraded at the point of use
    resolved_collective_evidence_class: str | None = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )
    #: the seams this configuration selects; set by validation, never by a caller
    selected_precision_levels: dict[str, object] = field(
        init=False,
        repr=False,
        compare=False,
        default_factory=dict,
    )

    def _validate_goal_rank_mapping(self) -> None:
        """Refuse unmodeled ``unique-nic`` seams before any workdir exists."""

        if type(self.enforce_fabric_completion_join) is not bool:
            raise TypeError("enforce_fabric_completion_join must be a boolean")
        if isinstance(self.unique_nic_seams, (str, bytes)) or not isinstance(
            self.unique_nic_seams, Sequence
        ):
            raise TypeError("unique_nic_seams must be a sequence of seam names")
        normalized_seams: list[str] = []
        for seam in self.unique_nic_seams:
            if not isinstance(seam, str) or seam not in UNIQUE_NIC_SEAMS:
                raise ValueError(
                    f"unknown unique_nic_seams entry {seam!r}; expected one of "
                    f"{UNIQUE_NIC_SEAMS}"
                )
            if seam not in normalized_seams:
                normalized_seams.append(seam)
        self.unique_nic_seams = tuple(normalized_seams)

        if self.goal_rank_mapping not in GOAL_RANK_MAPPINGS:
            raise ValueError(f"goal_rank_mapping must be one of {GOAL_RANK_MAPPINGS}")
        if self.fabric_manifest is not None and not isinstance(
            self.fabric_manifest, FabricTopologyManifest
        ):
            raise TypeError("fabric_manifest must be FabricTopologyManifest or None")
        if self.goal_rank_mapping == "gpu-rank":
            if self.unique_nic_seams:
                raise ValueError(
                    "unique_nic_seams requires goal_rank_mapping='unique-nic'"
                )
            if self.fabric_manifest is None:
                return
            if self.fabric_manifest.goal_rank_mapping != "gpu-rank":
                raise ValueError(
                    "fabric_manifest declares unique-nic mapping; select "
                    "goal_rank_mapping='unique-nic'"
                )
            if self.placement_manifest is None:
                raise ValueError("fabric_manifest requires placement_manifest")
            RankMapper(self.placement_manifest, fabric=self.fabric_manifest)
            return
        if self.fabric_manifest is None:
            raise ValueError("goal_rank_mapping='unique-nic' requires fabric_manifest")
        if self.placement_manifest is None:
            raise ValueError("goal_rank_mapping='unique-nic' requires placement_manifest")
        enabled_seams = set(self.unique_nic_seams)
        for name, selected in (
            ("peer_packet", self.peer_packet is not None),
            ("flow_session", self.flow_session is not None),
            ("dependency_cross_check", self.dependency_cross_check is not None),
            ("topology", self.topology is not None),
        ):
            if selected and name not in enabled_seams:
                raise ValueError(
                    f"goal_rank_mapping='unique-nic' with {name} is not modeled; "
                    f"a shared NIC endpoint through the {name} seam remains PLACE-10"
                )
        allowed_profiles = (
            (*_UNIQUE_NIC_PROFILES, "rnic-cn")
            if ("topology" in enabled_seams and self.topology is not None)
            else _UNIQUE_NIC_PROFILES
        )
        if self.profile not in allowed_profiles:
            raise ValueError(
                "goal_rank_mapping='unique-nic' runs on the null-network profiles "
                f"{_UNIQUE_NIC_PROFILES}"
            )
        mapper = RankMapper(
            self.placement_manifest,
            mode="unique-nic",
            fabric=self.fabric_manifest,
        )
        if self.num_goal_ranks is not None and self.num_goal_ranks < mapper.num_goal_ranks():
            raise ValueError(
                f"num_goal_ranks={self.num_goal_ranks} is below the fabric NIC count "
                f"{mapper.num_goal_ranks()}"
            )

    def __post_init__(self) -> None:
        self._validate_goal_rank_mapping()
        if self.peer_packet is not None:
            from simllm.backends.peer_step import PeerPacketConfig
            if not isinstance(self.peer_packet, PeerPacketConfig):
                raise TypeError("peer_packet must be PeerPacketConfig or None")
            self.peer_packet.validate_placement(self.placement_manifest)
            if self.peer_packet.nccl is not None and self.dims.dtype_bytes != 4:
                raise ValueError("NCCL source Ring execution currently requires float32 work")
            if self.flow_session is not None:
                raise ValueError("retained physical wire and local composition remains BACK-72")
            if (self.collective_floor_calibration is not None
                    or self.collective_floor_authority not in (None, "off")
                    or self.collective_latency_profile not in (None, "legacy")
                    or self.collective_fixed_cost_arm != "off"):
                raise ValueError("peer packet service cannot also charge aggregate or calibrated transport timing")
        if self.flow_session is not None:
            if not isinstance(self.flow_session, FlowSessionConfig):
                raise TypeError("flow_session must be FlowSessionConfig or None")
            if (self.flow_session.profile != self.profile
                    or self.flow_session.link_rate_bps != self.linkspeed_bps):
                raise ValueError("flow_session must match the sink profile and link rate")
            if self.num_goal_ranks is not None and self.num_goal_ranks != self.flow_session.node_count:
                raise ValueError("flow_session node count must match num_goal_ranks")
            unique_nic_flow_session = (
                self.goal_rank_mapping == "unique-nic"
                and "flow_session" in self.unique_nic_seams
            )
            if unique_nic_flow_session:
                mapper = RankMapper(
                    self.placement_manifest,
                    mode="unique-nic",
                    fabric=self.fabric_manifest,
                )
                expected_nodes = (
                    self.num_goal_ranks
                    if self.num_goal_ranks is not None
                    else mapper.num_goal_ranks()
                )
                if self.flow_session.node_count != expected_nodes:
                    raise ValueError(
                        f"flow_session node count {self.flow_session.node_count} "
                        f"must match unique-nic GOAL rank count {expected_nodes}"
                    )
            if ((self.placement_manifest is not None and not unique_nic_flow_session)
                    or self.topology is not None
                    or self.dependency_cross_check is not None
                    or self.collective_floor_calibration is not None
                    or self.collective_floor_authority not in (None, "off")
                    or self.collective_registration is not None
                    or self.collective_latency_profile not in (None, "legacy")
                    or self.collective_fixed_cost_arm != "off"
                    or self.emit_packet_breakdown or self.emit_bottleneck_report):
                raise ValueError("flow_session requires the generated all-remote composition; "
                                 "optional composition support remains BACK-72")
            if self.unsafe_disable_child_lifetime_binding:
                raise ValueError("flow_session requires owned child lifetime binding")
        if type(self.emit_bottleneck_report) is not bool:
            raise TypeError("emit_bottleneck_report must be a boolean")
        if type(self.emit_packet_breakdown) is not bool:
            raise TypeError("emit_packet_breakdown must be a boolean")
        if self.profile not in RNIC_PROFILES:
            raise ValueError(f"profile must be one of {RNIC_PROFILES}")
        if not isinstance(self.host_model, HostInitiationModel):
            raise TypeError("host_model must be a HostInitiationModel")
        self.host_model.validate_device(self.gpu)
        if self.routed_moe_supply is not None and not isinstance(
            self.routed_moe_supply, RoutedMoeSupply
        ):
            raise TypeError("routed_moe_supply must be RoutedMoeSupply or None")
        if self.moe_layer_split is not None:
            if not isinstance(self.moe_layer_split, MoeLayerComputeSplit) and not callable(
                self.moe_layer_split
            ):
                raise TypeError(
                    "moe_layer_split must be a MoeLayerComputeSplit, callable, or None"
                )
            if isinstance(self.moe_layer_split, MoeLayerComputeSplit):
                self.moe_layer_split.resolve_for_step(
                    self.dims,
                    self.ep_ranks
                    if self.collective_form is None
                    else self.collective_form.exchange_ranks(self.ep_ranks),
                )
        if self.moe_activation_precision is not None and not isinstance(
            self.moe_activation_precision, MoeActivationPrecision
        ):
            raise TypeError(
                "moe_activation_precision must be MoeActivationPrecision or None"
            )
        if self.local_experts_by_rank is not None or self.uniform_tokens_per_rank is not None:
            SerialStepLowererConfig(
                dims=self.dims,
                tp_ranks=self.tp_ranks,
                ep_ranks=self.ep_ranks,
                provider=self.provider,
                gpu=self.gpu,
                host_model=self.host_model,
                routed_moe_supply=self.routed_moe_supply,
                local_experts_by_rank=self.local_experts_by_rank,
                uniform_tokens_per_rank=self.uniform_tokens_per_rank,
            )
            if self.local_experts_by_rank is not None:
                self.local_experts_by_rank = dict(self.local_experts_by_rank)
        if self.collective_form is not None:
            SerialStepLowererConfig(
                dims=self.dims,
                tp_ranks=self.tp_ranks,
                ep_ranks=self.ep_ranks,
                gpu=self.gpu,
                host_model=self.host_model,
                routed_moe_supply=self.routed_moe_supply,
                moe_layer_split=self.moe_layer_split,
                uniform_tokens_per_rank=self.uniform_tokens_per_rank,
                collective_form=self.collective_form,
            )
        if type(self.unsafe_disable_child_lifetime_binding) is not bool:
            raise TypeError("unsafe_disable_child_lifetime_binding must be a boolean")
        if self.placement_manifest is not None and not isinstance(
            self.placement_manifest,
            PlacementManifest,
        ):
            raise TypeError("placement_manifest must be PlacementManifest or None")
        if (
            type(self.nvlink_bandwidth_bytes_per_second) is not int
            or self.nvlink_bandwidth_bytes_per_second <= 0
        ):
            raise ValueError(
                "nvlink_bandwidth_bytes_per_second must be a positive integer"
            )
        self.resolved_collective_registration = resolve_collective_registration(
            self.collective_registration
        )
        if self.collective_floor_calibration is not None and not isinstance(
            self.collective_floor_calibration,
            (CollectiveFloorCalibration, CollectiveCompletionCalibration),
        ):
            raise TypeError(
                "collective_floor_calibration must be a collective completion "
                "authority or None"
            )
        if self.collective_floor_authority is None:
            self.resolved_collective_floor_calibration = (
                self.collective_floor_calibration
            )
        else:
            resolved_by_id = resolve_h200_collective_authority(
                self.collective_floor_authority
            )
            if resolved_by_id is None:
                if self.collective_floor_calibration is not None:
                    raise ValueError(
                        "collective_floor_authority='off' conflicts with an "
                        "active collective_floor_calibration"
                    )
                self.resolved_collective_floor_calibration = None
            elif self.collective_floor_calibration is not None:
                if (
                    self.collective_floor_calibration.calibration_id
                    != self.collective_floor_authority
                ):
                    raise ValueError(
                        "collective_floor_authority "
                        f"{self.collective_floor_authority!r} disagrees with "
                        "collective_floor_calibration.calibration_id "
                        f"{self.collective_floor_calibration.calibration_id!r}"
                    )
                self.resolved_collective_floor_calibration = (
                    self.collective_floor_calibration
                )
            else:
                self.resolved_collective_floor_calibration = resolved_by_id
        if self.resolved_collective_floor_calibration is None:
            if self.collective_floor_dtype is not None:
                raise ValueError(
                    "collective_floor_dtype requires collective_floor_calibration"
                )
        elif (
            not isinstance(self.collective_floor_dtype, str)
            or not self.collective_floor_dtype.strip()
        ):
            raise ValueError(
                "collective_floor_dtype must name the fitted source dtype"
            )
        if type(self.acknowledge_collective_floor_transfer) is not bool:
            raise TypeError(
                "acknowledge_collective_floor_transfer must be a boolean"
            )
        self.resolved_collective_fixed_cost_envelope = (
            resolve_collective_fixed_cost_envelope(self.collective_fixed_cost_envelope)
        )
        if self.collective_fixed_cost_arm not in COLLECTIVE_FIXED_COST_ARMS:
            raise ValueError(
                "collective_fixed_cost_arm must be one of "
                f"{COLLECTIVE_FIXED_COST_ARMS}"
            )
        if (
            self.resolved_collective_fixed_cost_envelope is None
            and self.collective_fixed_cost_arm != "off"
        ):
            raise ValueError(
                "collective_fixed_cost_arm selects an arm of a named envelope; "
                "set collective_fixed_cost_envelope or keep the arm 'off'"
            )
        if (
            self.resolved_collective_fixed_cost_envelope is not None
            and self.collective_latency_profile is not None
        ):
            raise ValueError(
                "collective_fixed_cost_envelope and collective_latency_profile "
                "are two spellings of the same selection; use exactly one"
            )
        if type(self.deduplicate_backend_propagation) is not bool:
            raise TypeError("deduplicate_backend_propagation must be a bool")
        if self.resolved_collective_fixed_cost_envelope is not None:
            envelope = self.resolved_collective_fixed_cost_envelope
            if (
                self.deduplicate_backend_propagation
                and not envelope.lower_profile.deduplicate_backend_propagation
            ):
                envelope = envelope.with_propagation_deduplication(True)
                self.resolved_collective_fixed_cost_envelope = envelope
            self.resolved_collective_latency_profile = envelope.arm_profile(
                self.collective_fixed_cost_arm
            )
            self.resolved_collective_evidence_class = envelope.arm_evidence_class(
                self.collective_fixed_cost_arm
            )
        else:
            resolved_profile = resolve_collective_latency_profile(
                self.collective_latency_profile
            )
            if (
                resolved_profile is not None
                and self.deduplicate_backend_propagation
                and not resolved_profile.deduplicate_backend_propagation
            ):
                resolved_profile = resolved_profile.with_propagation_deduplication(
                    True
                )
            self.resolved_collective_latency_profile = resolved_profile
            self.resolved_collective_evidence_class = (
                None
                if self.resolved_collective_latency_profile is None
                else self.resolved_collective_latency_profile.evidence_class
            )
        self._validate_fixed_cost_accounting()
        self._validate_artifact_order()
        if (
            self.resolved_collective_floor_calibration is not None
            and self.resolved_collective_latency_profile is not None
        ):
            raise ValueError(
                "aggregate collective-floor calibration already contains the "
                "complete measured fixed floor; disable the CollectiveLatencyProfile "
                "surcharge"
            )
        if (
            self.resolved_collective_floor_calibration is not None
            and self.resolved_collective_registration is not None
        ):
            raise ValueError(
                "aggregate collective-floor calibration already contains timed "
                "collective setup; disable the registration charge"
            )
        if (
            self.resolved_collective_floor_calibration is not None
            and not self.host_model.is_ideal
        ):
            raise ValueError(
                "aggregate collective-floor calibration already contains launch "
                "service; select the ideal host model"
            )
        if (
            self.resolved_collective_floor_calibration is not None
            and self.nvlink_bandwidth_bytes_per_second
            != DEFAULT_NVLINK_BANDWIDTH_BYTES_PER_SECOND
        ):
            raise ValueError(
                "aggregate collective-floor calibration owns local service; do not "
                "also override nvlink_bandwidth_bytes_per_second"
            )
        if (
            self.resolved_collective_latency_profile is not None
            and self.collective_endpoint_rate == "profile"
            and self.nvlink_bandwidth_bytes_per_second
            != DEFAULT_NVLINK_BANDWIDTH_BYTES_PER_SECOND
        ):
            raise ValueError(
                "a calibrated collective_latency_profile owns its bandwidth; "
                "do not also override nvlink_bandwidth_bytes_per_second"
            )
        if (
            self.resolved_collective_latency_profile is not None
            and self.collective_endpoint_rate == "profile"
            and self.profile != "rnic-nn-fluid"
        ):
            raise ValueError(
                "the calibrated collective_latency_profile currently requires "
                "profile='rnic-nn-fluid' so its propagation reference is explicit"
            )
        if self.collective_form is not None:
            self.collective_form.reject(
                peer_packet=self.peer_packet,
                collective_latency_profile=self.resolved_collective_latency_profile,
                collective_floor_calibration=self.resolved_collective_floor_calibration,
                collective_registration=self.resolved_collective_registration,
            )
        if (
            self.dependency_cross_check is not None
            and self.dependency_cross_check not in DEPENDENCY_CROSS_CHECK_MODES
        ):
            raise ValueError(
                "dependency_cross_check must be None or one of "
                f"{DEPENDENCY_CROSS_CHECK_MODES}"
            )
        if (
            self.resolved_collective_latency_profile is not None
            and self.dependency_cross_check is not None
        ):
            raise ValueError(
                "dependency_cross_check does not model the calibrated collective "
                "latency profile; disable one of the two selections"
            )
        if (
            type(self.dependency_cross_check_tolerance_ps) is not int
            or self.dependency_cross_check_tolerance_ps < 0
        ):
            raise ValueError(
                "dependency_cross_check_tolerance_ps must be a nonnegative integer"
            )
        self.selected_precision_levels = check_precision_selection(
            self.precision,
            compute=compute_level_for_provider(self.provider),
            dependency=DependencyLevel.SERIAL,
            locality=(LocalityLevel.PACKET_NVLINK if self.peer_packet is not None
                      else locality_level_for_placement(self.placement_manifest)),
            network=network_level_for_profile(self.profile),
            selection_source="HtsimStepSinkConfig",
        )

    def _validate_artifact_order(self) -> None:
        """Refuse the options that add up a step from one sequence of artifacts."""

        if self.artifact_order not in ARTIFACT_ORDERS:
            raise ValueError(f"artifact_order must be one of {ARTIFACT_ORDERS}")
        if self.artifact_order == "causal-levels":
            return
        one_sequence = {
            "peer_packet": self.peer_packet is not None,
            "dependency_cross_check": self.dependency_cross_check is not None,
            "collective_registration": self.resolved_collective_registration is not None,
            "emit_packet_breakdown": self.emit_packet_breakdown,
            "emit_bottleneck_report": self.emit_bottleneck_report,
            "goal_rank_mapping='unique-nic'": self.goal_rank_mapping != "gpu-rank",
        }
        selected = [name for name, active in one_sequence.items() if active]
        if selected:
            raise ValueError(
                f"artifact_order={self.artifact_order!r} does not support "
                f"{', '.join(selected)}: it adds up a step from one sequence of "
                "artifacts (TRAF-101)"
            )

    def _validate_fixed_cost_accounting(self) -> None:
        """Check who sets the endpoint rate, and how the propagation is counted."""

        if self.collective_endpoint_rate not in COLLECTIVE_ENDPOINT_RATES:
            raise ValueError(
                f"collective_endpoint_rate must be one of {COLLECTIVE_ENDPOINT_RATES}"
            )
        if type(self.collective_propagation_per_round) is not bool:
            raise TypeError("collective_propagation_per_round must be a bool")
        envelope = self.resolved_collective_fixed_cost_envelope
        profile = self.resolved_collective_latency_profile
        declared = self.collective_endpoint_rate == "declared"
        if envelope is None and profile is None:
            if declared or self.collective_propagation_per_round:
                raise ValueError(
                    "collective_endpoint_rate and collective_propagation_per_round "
                    "qualify a fixed cost; set collective_fixed_cost_envelope or "
                    "collective_latency_profile, or keep their defaults"
                )
            return
        if profile is None:
            return
        if not declared:
            if envelope is not None and not envelope.shares_endpoint_rate:
                raise ValueError(
                    f"the arms of envelope {envelope.envelope_id!r} were fitted with "
                    "different endpoint rates; select "
                    "collective_endpoint_rate='declared' so that they differ by their "
                    "fixed cost alone"
                )
            return
        if profile.protocol_models:
            raise ValueError(
                f"profile {profile.profile_id!r} brings a protocol model that owns the "
                "service of its bytes; collective_endpoint_rate='declared' cannot "
                "replace it"
            )
        if self.profile not in _NULL_NETWORK_PROFILES:
            raise ValueError(
                "a fixed cost is charged on top of a null network, whose latency is "
                f"one propagation reference a round; profile must be one of "
                f"{_NULL_NETWORK_PROFILES}, not {self.profile!r}"
            )


@dataclass(frozen=True)
class StepNetworkOutcome:
    """Bookkeeping for one simulated step, kept for reporting."""

    step_index: int
    #: the adapter-equivalent compute-only whole-step estimate, ps
    compute_estimate_ps: int
    #: uniform calc cost handed to GOAL, or None for an unequal breakdown
    per_layer_calc_ns: int | None
    #: simulated makespan of the represented step, ps
    makespan_ps: int
    num_flows: int
    #: emitted GOAL calc units in layer order, ns; empty on legacy construction
    layer_calc_ns: tuple[int, ...] = ()
    #: sample count used for the fused estimate
    num_sampled: int = 0
    #: whether num_sampled came from an exact record field
    sample_count_exact: bool = False
    #: backend quiescence, vacuously true when no fabric backend run is needed
    quiescent: bool = False
    #: realized MoE traffic mode: ``none``, ``uniform``, ``captured`` or, where
    #: every rank receives every token, ``all-gather``
    routing_mode: str = "uniform"
    #: selected expert placement epoch, present only for captured traffic
    placement_epoch: int | None = None
    #: host profile selected by the serial timing authority
    host_profile: str = "ideal"
    #: measured launch class, or ``none`` on the identity path
    host_launch_class: str = "none"
    #: launches represented by the calibrated fixed step cost
    host_launch_count: int = 0
    #: provider service before host composition
    provider_compute_ps: int = 0
    #: point launch-throughput floor before overlap composition
    host_launch_floor_ps: int = 0
    #: empirical launch-floor endpoints from the accepted capture series
    host_launch_floor_lower_ps: int = 0
    host_launch_floor_upper_ps: int = 0
    #: represented-service endpoints after provider composition
    host_empirical_lower_ps: int = 0
    host_empirical_upper_ps: int = 0
    #: point launch demand exposed above provider service
    exposed_host_ps: int = 0
    #: which term set the represented duration: the provider's own bound name
    #: when it survived, or ``host-initiation`` when the launch floor replaced
    #: it. Empty on legacy construction that predates the field.
    represented_bound: str = ""

    def network_share_for(self, num_layers: int) -> float:
        """One minus represented calc time over makespan."""
        if not self.layer_calc_ns:
            if self.per_layer_calc_ns is None:
                raise ValueError("outcome has neither uniform nor ordered layer calcs")
            calc_ps = num_layers * max(self.per_layer_calc_ns, 1) * 1000
            return 1.0 - calc_ps / self.makespan_ps
        if len(self.layer_calc_ns) != num_layers:
            raise ValueError(
                f"outcome has {len(self.layer_calc_ns)} layer calcs, expected {num_layers}"
            )
        calc_ps = sum(max(calc_ns, 1) for calc_ns in self.layer_calc_ns) * 1000
        return 1.0 - calc_ps / self.makespan_ps


#: resource that owns an executed artifact's analytic local service term.
#: ``gpu-compute`` is kernel service on the artifact's own device;
#: ``nvlink`` is the analytic per-endpoint NVLink serializer of a collective
#: phase. The label is required evidence rather than a convenience: the two
#: services share the ``local_service_ps`` field and cannot be told apart from
#: their value.
GPU_COMPUTE_MEDIUM = "gpu-compute"
NVLINK_MEDIUM = "nvlink"
LOCAL_SERVICE_MEDIA = (GPU_COMPUTE_MEDIUM, NVLINK_MEDIUM)


@dataclass(frozen=True)
class StepLocalityOutcome:
    """Locality and graph-projection accounting for one simulated step."""

    step_index: int
    authority: str
    compatibility_fast_path: bool
    total_directed_bytes: int
    fabric_directed_bytes: int
    nvlink_directed_bytes: int
    fabric_segments: int
    nvlink_segments: int
    phase_count: int
    backend_runs: int
    compute_service_ps: int
    nvlink_service_ps: int
    nvlink_bandwidth_bytes_per_second: int
    #: fabric service by executed artifact; zero for analytic-only artifacts
    fabric_phase_service_ps: tuple[int, ...] = ()
    #: max of local and fabric service for each executed artifact
    composed_phase_service_ps: tuple[int, ...] = ()
    #: analytic local service by executed artifact, owned by the medium below
    local_phase_service_ps: tuple[int, ...] = ()
    #: semantic collective fixed cost by executed artifact, owned by no resource
    base_phase_latency_ps: tuple[int, ...] = ()
    #: fitted aggregate completion floor by artifact, empty on the off path
    collective_floor_phase_ps: tuple[int, ...] = ()
    #: one-time registration charged at each artifact; empty on the off path
    registration_phase_cost_ps: tuple[int, ...] = ()
    #: ``LOCAL_SERVICE_MEDIA`` owner of each artifact's local service term
    local_phase_medium: tuple[str, ...] = ()
    #: semantic ordering owner for every active path
    ordering_authority: str = "execution-graph"
    #: graph identity whose checked projection was executed
    graph_execution_id: str | None = None
    #: complete canonical graph-edge inventory size
    effective_dependency_edge_count: int = 0
    #: number of GOAL or analytic artifacts executed in order; where operations
    #: overlap, those on the longest chain, which every tuple by artifact follows
    artifact_count: int = 0
    #: exact graph barrier stages before any collective subphase expansion
    graph_artifact_count: int = 0
    #: graph edges represented by ordered artifact boundaries
    boundary_edge_count: int = 0
    #: other graph edges carried across a boundary and conservatively serialized
    serialized_edge_count: int = 0
    #: semantic operation identities attributed to each executed artifact
    artifact_operation_ids: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class CollectiveArtifactTiming:
    """Read-only calibrated decomposition of one executed graph artifact."""

    artifact_id: str
    operation_ids: tuple[str, ...]
    collective_operation_id: str | None
    participant_count: int | None
    critical_endpoint_bytes: int | None
    local_service_ps: int
    fabric_transport_ps: int
    collective_base_latency_ps: int
    composed_service_ps: int
    #: one-time channel-and-buffer registration serialized ahead of this artifact
    registration_cost_ps: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "operation_ids", tuple(self.operation_ids))
        if not isinstance(self.artifact_id, str) or not self.artifact_id.strip():
            raise ValueError("artifact_id must be a nonblank string")
        if any(
            not isinstance(operation_id, str) or not operation_id.strip()
            for operation_id in self.operation_ids
        ):
            raise ValueError("operation_ids must contain nonblank strings")
        for name in (
            "local_service_ps",
            "fabric_transport_ps",
            "collective_base_latency_ps",
            "composed_service_ps",
            "registration_cost_ps",
        ):
            _require_nonnegative_timing(name, getattr(self, name))
        if self.collective_operation_id is None:
            if self.participant_count is not None or self.critical_endpoint_bytes is not None:
                raise ValueError(
                    "non-collective artifacts cannot carry participant or endpoint fields"
                )
            if self.collective_base_latency_ps:
                raise ValueError("non-collective artifacts cannot carry a base latency")
            if self.registration_cost_ps:
                raise ValueError(
                    "non-collective artifacts cannot carry a registration cost"
                )
        else:
            if (
                not isinstance(self.collective_operation_id, str)
                or not self.collective_operation_id.strip()
            ):
                raise ValueError("collective_operation_id must be a nonblank string")
            if self.collective_operation_id not in self.operation_ids:
                raise ValueError(
                    "collective_operation_id must belong to the artifact operations"
                )
            if type(self.participant_count) is not int or self.participant_count < 2:
                raise ValueError("participant_count must be an integer of at least two")
            _require_nonnegative_timing(
                "critical_endpoint_bytes",
                self.critical_endpoint_bytes,
            )
        expected = (
            self.registration_cost_ps
            + self.collective_base_latency_ps
            + max(self.local_service_ps, self.fabric_transport_ps)
        )
        if self.composed_service_ps != expected:
            raise ValueError("composed service disagrees with its calibrated terms")


@dataclass(frozen=True)
class ExecutedCollectiveFixedCost:
    """Realized fixed cost and point-of-use evidence class for one collective."""

    collective_operation_id: str
    collective: str
    algorithm_hint: str
    participant_count: int
    critical_endpoint_bytes: int
    crosses_fabric: bool
    collective_base_latency_ps: int
    realized_propagation_ps: int
    realized_fixed_cost_ps: int
    realized_bracket_ps: tuple[int, int] | None
    evidence_class: str
    evidence_note: str = ""

    def __post_init__(self) -> None:
        for name in ("collective_operation_id", "collective", "algorithm_hint"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonblank string")
        if type(self.participant_count) is not int or self.participant_count < 2:
            raise ValueError("participant_count must be an integer of at least two")
        _require_nonnegative_timing(
            "critical_endpoint_bytes",
            self.critical_endpoint_bytes,
        )
        if type(self.crosses_fabric) is not bool:
            raise TypeError("crosses_fabric must be a bool")
        for name in (
            "collective_base_latency_ps",
            "realized_propagation_ps",
            "realized_fixed_cost_ps",
        ):
            _require_nonnegative_timing(name, getattr(self, name))
        if not self.crosses_fabric and self.realized_propagation_ps != 0:
            raise ValueError(
                "intra-node collective cannot carry a realized propagation charge"
            )
        if self.critical_endpoint_bytes == 0 and (
            self.collective_base_latency_ps
            or self.realized_propagation_ps
            or self.realized_fixed_cost_ps
        ):
            raise ValueError("empty collective cannot carry a fixed-cost charge")
        if (
            self.realized_fixed_cost_ps
            != self.collective_base_latency_ps + self.realized_propagation_ps
        ):
            raise ValueError(
                "realized_fixed_cost_ps disagrees with base latency plus "
                "realized propagation"
            )
        if self.realized_bracket_ps is not None:
            if (
                not isinstance(self.realized_bracket_ps, (tuple, list))
                or len(self.realized_bracket_ps) != 2
            ):
                raise ValueError("realized_bracket_ps must be a two-item tuple or None")
            low_ps = _require_nonnegative_timing(
                "realized_bracket_ps[0]",
                self.realized_bracket_ps[0],
            )
            high_ps = _require_nonnegative_timing(
                "realized_bracket_ps[1]",
                self.realized_bracket_ps[1],
            )
            if self.critical_endpoint_bytes == 0:
                if (low_ps, high_ps) != (0, 0):
                    raise ValueError(
                        "empty collective realized_bracket_ps must be (0, 0)"
                    )
            elif low_ps >= high_ps:
                raise ValueError(
                    "realized_bracket_ps lower edge must be strictly below upper edge"
                )
            object.__setattr__(self, "realized_bracket_ps", (low_ps, high_ps))
        valid_classes = (*COLLECTIVE_EVIDENCE_CLASSES, "unattributed")
        if self.evidence_class not in valid_classes:
            raise ValueError(
                f"evidence_class must be one of {valid_classes}, "
                f"got {self.evidence_class!r}"
            )
        if not isinstance(self.evidence_note, str):
            raise TypeError("evidence_note must be a string")


@dataclass(frozen=True)
class StepCollectiveTimingOutcome:
    """Calibrated collective terms for one scheduler-visible step."""

    step_index: int
    profile_id: str
    bandwidth_bytes_per_second: int
    participant_latency_ps: tuple[tuple[int, int], ...]
    propagation_reference_ps: int
    artifacts: tuple[CollectiveArtifactTiming, ...]
    #: named bracket the profile was selected from, or None for a bare profile
    envelope_id: str | None = None
    #: which arm of that bracket is charged; set together with ``envelope_id``
    arm: str | None = None
    #: declared evidence class of the charged profile
    evidence_class: str = "unattributed"
    #: per-collective realized fixed cost and point-of-use evidence ledger
    executed_collective_ledger: InitVar[
        tuple[ExecutedCollectiveFixedCost, ...] | None
    ] = None
    #: optional per-width source-transport table when propagation deduplication is active
    deduplicated_transport_ps: InitVar[
        tuple[tuple[int, int], ...] | None
    ] = None
    #: rounds of each collective on the fabric when propagation is booked per round
    rounds_by_collective: InitVar[Mapping[str, int] | None] = None
    #: who set ``bandwidth_bytes_per_second``, one of ``COLLECTIVE_ENDPOINT_RATES``
    rate_authority: InitVar[str] = "profile"

    def __post_init__(
        self,
        executed_collective_ledger: tuple[ExecutedCollectiveFixedCost, ...] | None,
        deduplicated_transport_ps: tuple[tuple[int, int], ...] | None,
        rounds_by_collective: Mapping[str, int] | None,
        rate_authority: str,
    ) -> None:
        if rate_authority not in COLLECTIVE_ENDPOINT_RATES:
            raise ValueError(f"rate_authority must be one of {COLLECTIVE_ENDPOINT_RATES}")
        object.__setattr__(self, "_endpoint_rate", rate_authority)
        object.__setattr__(
            self,
            "participant_latency_ps",
            tuple(tuple(entry) for entry in self.participant_latency_ps),
        )
        object.__setattr__(self, "artifacts", tuple(self.artifacts))
        _require_nonnegative_timing("step_index", self.step_index)
        if not isinstance(self.profile_id, str) or not self.profile_id.strip():
            raise ValueError("profile_id must be a nonblank string")
        if (self.envelope_id is None) != (self.arm is None):
            raise ValueError("envelope_id and arm are reported together or not at all")
        if self.envelope_id is not None:
            if not isinstance(self.envelope_id, str) or not self.envelope_id.strip():
                raise ValueError("envelope_id must be a nonblank string")
            if self.arm not in COLLECTIVE_FIXED_COST_ARMS:
                raise ValueError(f"arm must be one of {COLLECTIVE_FIXED_COST_ARMS}")
        if not isinstance(self.evidence_class, str) or not self.evidence_class.strip():
            raise ValueError("evidence_class must be a nonblank string")
        if (
            type(self.bandwidth_bytes_per_second) is not int
            or self.bandwidth_bytes_per_second <= 0
        ):
            raise ValueError("bandwidth_bytes_per_second must be a positive integer")
        _require_nonnegative_timing(
            "propagation_reference_ps",
            self.propagation_reference_ps,
        )
        latency_by_width: dict[int, int] = {}
        for index, entry in enumerate(self.participant_latency_ps):
            if len(entry) != 2:
                raise ValueError(
                    f"participant_latency_ps[{index}] must be a two-item tuple"
                )
            width, latency_ps = entry
            if type(width) is not int or width < 2:
                raise ValueError("participant latency widths must be at least two")
            _require_nonnegative_timing("participant latency", latency_ps)
            if width in latency_by_width:
                raise ValueError("participant latency widths must be unique")
            latency_by_width[width] = latency_ps
        if tuple(latency_by_width) != tuple(sorted(latency_by_width)):
            raise ValueError("participant latency widths must be increasing")
        transport_by_width: dict[int, int] | None = None
        if deduplicated_transport_ps is not None:
            transport_by_width = {}
            for index, entry in enumerate(deduplicated_transport_ps):
                if len(entry) != 2:
                    raise ValueError(
                        f"deduplicated_transport_ps[{index}] must be a two-item tuple"
                    )
                t_width, t_ps = entry
                if type(t_width) is not int or t_width not in latency_by_width:
                    raise ValueError(
                        "deduplicated_transport_ps widths must match participant_latency_ps"
                    )
                _require_nonnegative_timing("source transport latency", t_ps)
                if t_ps > latency_by_width[t_width]:
                    raise ValueError(
                        "source transport latency cannot exceed participant latency"
                    )
                if t_width in transport_by_width:
                    raise ValueError("deduplicated_transport_ps widths must be unique")
                transport_by_width[t_width] = t_ps
            if set(transport_by_width) != set(latency_by_width):
                raise ValueError(
                    "deduplicated_transport_ps must cover every supported width"
                )
        if any(
            not isinstance(artifact, CollectiveArtifactTiming)
            for artifact in self.artifacts
        ):
            raise TypeError("artifacts must contain CollectiveArtifactTiming values")
        grouped: dict[str, list[CollectiveArtifactTiming]] = {}
        for artifact in self.artifacts:
            if artifact.collective_operation_id is not None:
                grouped.setdefault(artifact.collective_operation_id, []).append(
                    artifact
                )
        if rounds_by_collective is not None:
            rounds_by_collective = dict(rounds_by_collective)
            if set(rounds_by_collective) != set(grouped):
                raise ValueError(
                    "rounds_by_collective must name every executed collective"
                )
            for operation_id, rounds in rounds_by_collective.items():
                if type(rounds) is not int or (rounds > 0) != any(
                    artifact.fabric_transport_ps > 0 for artifact in grouped[operation_id]
                ):
                    raise ValueError(
                        f"collective {operation_id!r} has {rounds!r} rounds on the "
                        "fabric, which disagrees with its executed artifacts"
                    )
        object.__setattr__(self, "_fabric_rounds", rounds_by_collective)

        def propagation_ps(operation_id: str) -> int:
            rounds = 1 if rounds_by_collective is None else rounds_by_collective[operation_id]
            return rounds * self.propagation_reference_ps

        for operation_id, artifacts in grouped.items():
            widths = {artifact.participant_count for artifact in artifacts}
            endpoint_values = {
                artifact.critical_endpoint_bytes for artifact in artifacts
            }
            if len(widths) != 1 or len(endpoint_values) != 1:
                raise ValueError(
                    f"collective {operation_id!r} has inconsistent timing identity"
                )
            width = next(iter(widths))
            endpoint_bytes = next(iter(endpoint_values))
            if width not in latency_by_width:
                raise ValueError(
                    f"collective {operation_id!r} has an unsupported participant count"
                )
            expected_base = latency_by_width[width]
            if transport_by_width is not None and any(
                artifact.fabric_transport_ps > 0 for artifact in artifacts
            ):
                expected_base -= min(
                    transport_by_width[width],
                    propagation_ps(operation_id),
                )
            observed_bases = [
                artifact.collective_base_latency_ps for artifact in artifacts
            ]
            if endpoint_bytes == 0:
                if any(observed_bases):
                    raise ValueError("empty collective received a base latency")
            elif sum(observed_bases) != expected_base or sum(
                base_latency_ps > 0 for base_latency_ps in observed_bases
            ) > 1:
                raise ValueError(
                    f"collective {operation_id!r} did not receive exactly one base latency"
                )
        if executed_collective_ledger is None:
            object.__setattr__(self, "_executed_collectives", ())
        else:
            if not isinstance(executed_collective_ledger, (tuple, list)):
                raise TypeError(
                    "executed_collective_ledger must be a sequence or None"
                )
            ledger = tuple(executed_collective_ledger)
            if any(
                not isinstance(entry, ExecutedCollectiveFixedCost)
                for entry in ledger
            ):
                raise TypeError(
                    "executed_collectives must contain ExecutedCollectiveFixedCost values"
                )
            expected_ids = tuple(grouped)
            observed_ids = tuple(
                entry.collective_operation_id for entry in ledger
            )
            if observed_ids != expected_ids:
                raise ValueError(
                    "executed_collectives operation IDs disagree with executed "
                    "collective artifacts"
                )
            for entry in ledger:
                op_artifacts = grouped[entry.collective_operation_id]
                expected_crosses_fabric = any(
                    item.fabric_transport_ps > 0 for item in op_artifacts
                )
                expected_base_ps = sum(
                    item.collective_base_latency_ps for item in op_artifacts
                )
                expected_prop_ps = (
                    propagation_ps(entry.collective_operation_id)
                    if (expected_crosses_fabric and entry.critical_endpoint_bytes > 0)
                    else 0
                )
                if (
                    entry.participant_count != op_artifacts[0].participant_count
                    or entry.critical_endpoint_bytes
                    != op_artifacts[0].critical_endpoint_bytes
                    or entry.crosses_fabric != expected_crosses_fabric
                    or entry.collective_base_latency_ps != expected_base_ps
                    or entry.realized_propagation_ps != expected_prop_ps
                ):
                    raise ValueError(
                        f"executed_collectives entry {entry.collective_operation_id!r} "
                        "disagrees with its executed artifacts"
                    )
                if (self.envelope_id is None) != (entry.realized_bracket_ps is None):
                    raise ValueError(
                        "executed_collectives realized_bracket_ps presence disagrees "
                        "with envelope_id"
                    )
            object.__setattr__(self, "_executed_collectives", ledger)

    @property
    def executed_collectives(self) -> tuple[ExecutedCollectiveFixedCost, ...]:
        """Return one realized fixed-cost and evidence record per collective."""

        return self._executed_collectives

    @property
    def endpoint_rate(self) -> str:
        """Return who set the endpoint rate, ``profile`` or ``declared``."""

        return self._endpoint_rate

    @property
    def fabric_rounds(self) -> dict[str, int] | None:
        """Return each collective's rounds on the fabric, if propagation counts them."""

        return None if self._fabric_rounds is None else dict(self._fabric_rounds)

    @property
    def count_by_evidence_class(self) -> dict[str, int]:
        """Count executed collectives by their point-of-use evidence class."""

        counts: dict[str, int] = {}
        for entry in self._executed_collectives:
            counts[entry.evidence_class] = counts.get(entry.evidence_class, 0) + 1
        return counts

    @property
    def surcharge_by_evidence_class_ps(self) -> dict[str, int]:
        """Sum charged base-latency surcharges by point-of-use evidence class."""

        totals: dict[str, int] = {}
        for entry in self._executed_collectives:
            totals[entry.evidence_class] = (
                totals.get(entry.evidence_class, 0)
                + entry.collective_base_latency_ps
            )
        return totals

    @property
    def realized_fixed_cost_by_evidence_class_ps(self) -> dict[str, int]:
        """Sum realized fixed costs by point-of-use evidence class."""

        totals: dict[str, int] = {}
        for entry in self._executed_collectives:
            totals[entry.evidence_class] = (
                totals.get(entry.evidence_class, 0) + entry.realized_fixed_cost_ps
            )
        return totals

    def to_locality_record(self) -> dict[str, Any]:
        """Serialize the step outcome with its per-collective evidence ledger.

        A selection that departs from the accepted accounting adds its own key.
        """

        selections: dict[str, Any] = {}
        if self._endpoint_rate != "profile":
            selections["endpoint_rate"] = self._endpoint_rate
        if self._fabric_rounds is not None:
            selections["fabric_rounds"] = dict(self._fabric_rounds)
        return {
            **asdict(self),
            **selections,
            "executed_collectives": [
                asdict(entry) for entry in self._executed_collectives
            ],
            "count_by_evidence_class": self.count_by_evidence_class,
            "surcharge_by_evidence_class_ps": self.surcharge_by_evidence_class_ps,
            "realized_fixed_cost_by_evidence_class_ps": (
                self.realized_fixed_cost_by_evidence_class_ps
            ),
        }


@dataclass(frozen=True)
class CollectiveFloorArtifactTiming:
    """One phase whose local service comes from an aggregate fitted curve."""

    artifact_id: str
    collective_operation_id: str
    semantic_collective: str
    local_service_ps: int
    aggregate_floor_ps: int
    fabric_transport_ps: int
    collective_base_latency_ps: int
    registration_cost_ps: int
    composed_service_ps: int
    estimate: CollectiveFloorEstimate | CollectiveCompletionEstimate

    def __post_init__(self) -> None:
        for name in (
            "artifact_id",
            "collective_operation_id",
            "semantic_collective",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonblank string")
        for name in (
            "local_service_ps",
            "aggregate_floor_ps",
            "fabric_transport_ps",
            "collective_base_latency_ps",
            "registration_cost_ps",
            "composed_service_ps",
        ):
            _require_nonnegative_timing(name, getattr(self, name))
        if not isinstance(
            self.estimate,
            (CollectiveFloorEstimate, CollectiveCompletionEstimate),
        ):
            raise TypeError("estimate must be an aggregate completion estimate")
        if self.semantic_collective != self.estimate.requested_operation:
            raise ValueError("semantic collective disagrees with its fitted estimate")
        if self.collective_base_latency_ps:
            raise ValueError("aggregate floor cannot carry a semantic base surcharge")
        if self.registration_cost_ps:
            raise ValueError("aggregate floor cannot carry a registration surcharge")
        if self.composed_service_ps != self.aggregate_floor_ps + max(
            self.local_service_ps,
            self.fabric_transport_ps,
        ):
            raise ValueError("composed service disagrees with the aggregate authority")


@dataclass(frozen=True)
class StepCollectiveFloorTimingOutcome:
    """Read-only projection of the aggregate authority used for one step."""

    step_index: int
    calibration_id: str
    dtype: str
    input_surface: tuple[str, ...]
    host_launch_floor_ps: int
    artifacts: tuple[CollectiveFloorArtifactTiming, ...]
    transferred_at_use_acknowledged: bool = False

    def __post_init__(self) -> None:
        _require_nonnegative_timing("step_index", self.step_index)
        for name in ("calibration_id", "dtype"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonblank string")
        object.__setattr__(self, "input_surface", tuple(self.input_surface))
        object.__setattr__(self, "artifacts", tuple(self.artifacts))
        if type(self.transferred_at_use_acknowledged) is not bool:
            raise TypeError("transferred_at_use_acknowledged must be a boolean")
        _require_nonnegative_timing(
            "host_launch_floor_ps", self.host_launch_floor_ps
        )
        if self.host_launch_floor_ps:
            raise ValueError("aggregate floor cannot carry a second host launch floor")
        if not self.artifacts:
            raise ValueError("a collective-floor outcome needs fitted artifacts")
        if any(
            not isinstance(artifact, CollectiveFloorArtifactTiming)
            for artifact in self.artifacts
        ):
            raise TypeError(
                "artifacts must contain CollectiveFloorArtifactTiming values"
            )
        if any(
            artifact.estimate.calibration_id != self.calibration_id
            for artifact in self.artifacts
        ):
            raise ValueError("artifact estimates belong to another calibration")
        has_transfer = any(
            artifact.estimate.evidence_class == COLLECTIVE_FLOOR_TRANSFERRED
            for artifact in self.artifacts
        )
        if self.transferred_at_use_acknowledged != has_transfer:
            raise ValueError(
                "transferred-at-use artifacts require an acknowledged outcome stamp"
            )
        grouped: dict[
            tuple[str, str], list[CollectiveFloorArtifactTiming]
        ] = {}
        for artifact in self.artifacts:
            grouped.setdefault(
                (
                    artifact.collective_operation_id,
                    artifact.semantic_collective,
                ),
                [],
            ).append(artifact)
        for identity, phases in grouped.items():
            estimates = {phase.estimate for phase in phases}
            if len(estimates) != 1:
                raise ValueError(
                    f"collective half {identity!r} carries inconsistent estimates"
                )
            estimate = next(iter(estimates))
            if sum(phase.local_service_ps for phase in phases) != (
                estimate.serialization_ps
            ):
                raise ValueError(
                    f"collective half {identity!r} does not conserve serialization"
                )
            if sum(phase.aggregate_floor_ps for phase in phases) != (
                estimate.floor_charge_ps
            ):
                raise ValueError(
                    f"collective half {identity!r} does not charge its floor once"
                )


@dataclass(frozen=True)
class StepCollectiveRegistrationOutcome:
    """What one scheduler-visible step paid to register channels and buffers.

    This is a read-only projection of the sink's single registration ledger. It
    is published only when a registration model is selected, so the off path
    leaves the list empty rather than filling it with zeros.
    """

    step_index: int
    model_id: str
    cost_id: str
    evidence_class: str
    registration_cost_ps: int
    channels_per_communicator: int
    charged_ps: int
    events: tuple[CollectiveRegistrationEvent, ...]
    #: per executed artifact, in artifact order
    artifact_registration_ps: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(
            self,
            "artifact_registration_ps",
            tuple(self.artifact_registration_ps),
        )
        _require_nonnegative_timing("step_index", self.step_index)
        for name in ("model_id", "cost_id", "evidence_class"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonblank string")
        _require_nonnegative_timing("registration_cost_ps", self.registration_cost_ps)
        if (
            type(self.channels_per_communicator) is not int
            or self.channels_per_communicator < 1
        ):
            raise ValueError("channels_per_communicator must be a positive integer")
        _require_nonnegative_timing("charged_ps", self.charged_ps)
        for index, value in enumerate(self.artifact_registration_ps):
            _require_nonnegative_timing(f"artifact_registration_ps[{index}]", value)
        if sum(self.artifact_registration_ps) != self.charged_ps:
            raise ValueError(
                "per-artifact registration does not conserve the ledger charge"
            )
        if sum(event.cost_ps for event in self.events) != self.charged_ps:
            raise ValueError(
                "registration events do not conserve the ledger charge"
            )
        if any(
            event.cost_ps != self.registration_cost_ps for event in self.events
        ):
            raise ValueError("every registration event charges the same declared cost")


@dataclass(frozen=True)
class _PlannedExecutionArtifact:
    """One checked graph-projection artifact executed at an ordered boundary."""

    artifact_id: str
    operation_ids: tuple[str, ...]
    goal_path: Path | None
    completion_csv: Path | None
    local_service_ps: int
    collective_operation_id: str | None = None
    participant_count: int | None = None
    critical_endpoint_bytes: int | None = None
    collective_base_latency_ps: int = 0
    aggregate_collective_floor_ps: int = 0
    collective_floor_semantic: str | None = None
    collective_floor_estimate: (
        CollectiveFloorEstimate | CollectiveCompletionEstimate | None
    ) = None
    registration_cost_ps: int = 0
    goal_snapshot: GoalTraceSnapshot | None = None
    peer_phase: ClassifiedCommunicationPhase | None = None
    #: indexes into the step projection table this artifact's rows must join
    fabric_projection_rows: tuple[int, ...] = ()


@dataclass(frozen=True)
class _CollectiveFloorPhaseTerm:
    """One phase-local projection of an aggregate fitted completion."""

    semantic_collective: str
    local_service_ps: int
    aggregate_floor_ps: int
    estimate: CollectiveFloorEstimate | CollectiveCompletionEstimate


def _ring_collective_floor_terms(
    *,
    work: CollectiveWork,
    phases: tuple[ClassifiedCommunicationPhase, ...],
    calibration: CollectiveFloorCalibration | CollectiveCompletionCalibration,
    dtype: str,
    acknowledge_transfer: bool,
) -> dict[str, _CollectiveFloorPhaseTerm]:
    """Project two aggregate ring halves over their ordered local phases."""

    if (work.collective, work.algorithm_hint) != ("all-reduce", "ring"):
        raise ValueError(
            "aggregate collective-floor calibration supports ring all-reduce only"
        )
    phase_count = len(work.ranks) - 1
    if len(phases) != 2 * phase_count:
        raise ValueError("ring locality phases disagree with the two aggregate halves")
    if any(phase.fabric_segments or not phase.nvlink_segments for phase in phases):
        raise ValueError(
            "aggregate H200 collective-floor calibration requires a fully "
            "intra-node collective; mixed local and fabric integration remains open"
        )
    terms: dict[str, _CollectiveFloorPhaseTerm] = {}
    for half_index, semantic_collective in enumerate(
        ("reduce_scatter", "all_gather")
    ):
        estimate = calibration.estimate(
            dtype=dtype,
            operation=semantic_collective,
            ranks=len(work.ranks),
            message_bytes=work.payload_bytes,
        )
        if (
            estimate.evidence_class == COLLECTIVE_FLOOR_TRANSFERRED
            and not acknowledge_transfer
        ):
            raise CollectiveFloorTransferError(
                "aggregate collective-floor timing refuses transferred-at-use "
                f"estimate for {semantic_collective}, ranks={len(work.ranks)}, "
                f"message_bytes={work.payload_bytes}: {estimate.transfer_reason}. "
                "Pass acknowledge_collective_floor_transfer=True only for a "
                "deliberate transferred run."
            )
        distributed = distribute_collective_serialization_ps(
            estimate.serialization_ps,
            phase_count,
        )
        half_phases = phases[
            half_index * phase_count : (half_index + 1) * phase_count
        ]
        for phase_index, (phase, local_service_ps) in enumerate(
            zip(half_phases, distributed, strict=True)
        ):
            terms[phase.phase.phase_id] = _CollectiveFloorPhaseTerm(
                semantic_collective=semantic_collective,
                local_service_ps=local_service_ps,
                aggregate_floor_ps=(
                    estimate.floor_charge_ps if phase_index == 0 else 0
                ),
                estimate=estimate,
            )
    return terms


@dataclass(frozen=True)
class _PlannedDependencyCrossCheck:
    """One independently rendered schedule selected for diagnostic comparison."""

    comparison: DependencyCrossCheckPlan
    goal_path: Path
    completion_csv: Path
    goal_bytes: int
    goal_sha256: str
    tolerance_ps: int


@dataclass(frozen=True)
class _PlannedStep:
    """Immutable handoff from serial record lowering to one backend worker."""

    step_index: int
    virtual_time_ps: int
    artifacts: tuple[_PlannedExecutionArtifact, ...]
    locality: StepLocalityPlan
    compatibility_fast_path: bool
    compute_in_artifacts: bool
    compute_service_ps: int
    compute_estimate_ps: int
    host_profile: str
    host_launch_class: str
    host_launch_count: int
    provider_compute_ps: int
    host_launch_floor_ps: int
    host_launch_floor_lower_ps: int
    host_launch_floor_upper_ps: int
    host_empirical_lower_ps: int
    host_empirical_upper_ps: int
    exposed_host_ps: int
    represented_bound: str
    num_sampled: int
    sample_count_exact: bool
    per_layer_calc_ns: int | None
    layer_calc_ns: tuple[int, ...]
    routing_mode: str
    placement_epoch: int | None
    profile: str
    linkspeed_bps: int
    topology: Path | None
    unsafe_disable_child_lifetime_binding: bool
    effective_dependency_edge_count: int
    boundary_edge_count: int
    serialized_edge_count: int
    graph_artifact_count: int
    dependency_cross_check: _PlannedDependencyCrossCheck | None
    collective_latency_profile: CollectiveLatencyProfile | None
    collective_fixed_cost_envelope_id: str | None
    collective_fixed_cost_arm: str | None
    collective_evidence_class: str | None
    collective_floor_calibration: (
        CollectiveFloorCalibration | CollectiveCompletionCalibration | None
    )
    collective_floor_transfer_acknowledged: bool
    collective_registration: CollectiveRegistrationModel | None
    registration_events: tuple[CollectiveRegistrationEvent, ...]
    emit_packet_breakdown: bool
    bottleneck_kernel: object = None
    bottleneck_widths: tuple[int, ...] = ()
    flow_session: FlowSessionConfig | None = None
    session_graph: ExecutionGraph | None = None
    peer_graph: ExecutionGraph | None = None
    fabric_projection: FabricGoalProjection | None = None
    goal_rank_mapping: str = "gpu-rank"
    enforce_fabric_completion_join: bool = False
    collective_fixed_cost_envelope: CollectiveFixedCostEnvelope | None = None
    collective_operations: tuple[tuple[str, str, str], ...] = ()
    source_graph: ExecutionGraph | None = None
    completion_artifact_count: int | None = None
    collective_endpoint_rate: str = "profile"
    #: rounds of each collective on the fabric; None books the propagation once
    collective_fabric_rounds: dict[str, int] | None = None
    artifact_order: str = "causal-levels"
    #: what each artifact waits for, where operations overlap; None is one sequence
    artifact_predecessors: tuple[tuple[int, ...], ...] | None = None


@dataclass(frozen=True)
class _SimulatedStep:
    """One unpublished result, safe to retain until its record is consumed."""

    result: StepResult | None
    outcome: StepNetworkOutcome | None
    locality_outcome: StepLocalityOutcome | None
    collective_timing_outcome: StepCollectiveTimingOutcome | None
    collective_floor_timing_outcome: StepCollectiveFloorTimingOutcome | None
    dependency_cross_check_report: DependencyCrossCheckReport | None
    collective_registration_outcome: StepCollectiveRegistrationOutcome | None = None
    packet_breakdown: PacketStepBreakdown | None = None
    bottleneck_report: object = None
    session_evidence: SessionStepEvidence | None = None
    peer_evidence: PeerStepEvidence | None = None


@dataclass(frozen=True)
class _UniqueNicSimulatedStep(_SimulatedStep):
    """A unique-nic step result that also carries its joined completion rows.

    A separate type keeps the default step result's fields exactly as before.
    """

    fabric_join_outcome: StepFabricJoinOutcome | None = None


@dataclass(frozen=True)
class _ScheduledStep(_UniqueNicSimulatedStep):
    """A step result that also says when each of its artifacts ran."""

    graph_schedule: StepGraphSchedule | None = None


@dataclass(frozen=True)
class _PreparedStep:
    """A copied input record joined to its unpublished simulation result."""

    record: StepRecord
    simulation: _SimulatedStep


_DEFERRED_PUBLICATIONS = (
    "outcomes", "locality_outcomes", "collective_timing_outcomes",
    "collective_floor_timing_outcomes", "dependency_cross_check_reports",
    "collective_registration_outcomes", "packet_breakdowns", "bottleneck_reports",
    "session_evidence", "peer_evidence",
)


@dataclass(frozen=True)
class DeferredStepPrice:
    """Private deterministic price, published only by engine retirement."""

    sink: HtsimStepSink
    config: HtsimStepSinkConfig
    provider: ComputeProvider
    record: StepRecord
    simulation: _SimulatedStep
    state: tuple
    record_state: tuple
    simulation_state: tuple
    publications: tuple
    bindings: tuple

    @property
    def result(self) -> StepResult:
        result = self.simulation.result
        if result is None:
            raise RuntimeError("deferred price has no result")
        return result

    def validate(self) -> None:
        from simllm.core.value_snapshot import value_snapshot

        if self.sink.config is not self.config or self.config.provider is not self.provider:
            raise RuntimeError("deferred sink configuration or provider was replaced")
        if self.sink._deferred_bindings() != self.bindings:
            raise RuntimeError("deferred sink source binding changed")
        self.sink.validate_deferred_mode()
        if self.sink._deferred_state() != self.state:
            raise RuntimeError("deferred sink configuration values changed")
        if (value_snapshot(self.record) != self.record_state
                or value_snapshot(self.simulation) != self.simulation_state):
            raise RuntimeError("deferred sink input or prepared payload changed")
        if self.sink._deferred_publications() != self.publications:
            raise RuntimeError("deferred sink published or changed outcomes before completion")


def _join_fabric_completions(
    plan: _PlannedStep,
    artifact: _PlannedExecutionArtifact,
    run: object,
) -> tuple[FabricSegmentCompletion, ...]:
    """Join one artifact's backend rows to its semantic segments exactly once.

    Under ``gpu-rank`` the projection is the identity and backend rows keep
    their historical consumption, so the default path adds no row-identity
    requirement to existing backends or their doubles. Under ``unique-nic``
    several GPUs share one GOAL endpoint, and every typed row must join.
    """

    if plan.goal_rank_mapping == "gpu-rank" and not plan.enforce_fabric_completion_join:
        return ()
    projection = plan.fabric_projection
    flows = tuple(run.flows)
    if (
        projection is None
        or not artifact.fabric_projection_rows
        or not all(isinstance(flow, FlowCompletion) for flow in flows)
    ):
        raise ValueError(
            f"{plan.goal_rank_mapping} completion join requires typed completion "
            "rows joined through the step projection table"
        )
    return tuple(
        FabricSegmentCompletion(
            artifact_id=artifact.artifact_id,
            phase_id=row.phase_id,
            source_rank=row.segment.source_rank,
            destination_rank=row.segment.destination_rank,
            tag=row.segment.tag,
            goal_source_rank=row.goal_source_rank,
            goal_destination_rank=row.goal_destination_rank,
            rendered_tag=row.rendered_tag,
            payload_bytes=row.segment.payload_bytes,
            start_time_ps=flow.start_time_ps,
            completion_time_ps=flow.completion_time_ps,
            fct_ps=flow.fct_ps,
        )
        for flow, row in projection.join_completions(
            flows,
            row_indices=artifact.fabric_projection_rows,
        )
    )


def _session_run(
    plan: _PlannedStep,
    artifact: _PlannedExecutionArtifact,
    executed: GoalArtifactResult,
) -> RnicRunResult | None:
    """The transfers of one session artifact, on a clock that starts with its release."""

    duration = executed.completed_at_ps - executed.released_at_ps
    if artifact.goal_path is None:
        if duration != artifact.local_service_ps:
            raise ValueError("analytic GOAL actions disagree with the planned compute service")
        return None
    flows = []
    for row in executed.completion_rows:
        values = {name: row[name] for name in FlowCompletion.__dataclass_fields__
                  if name in row and name not in {"profile", "flow_id"}}
        values["start_time_ps"] -= executed.released_at_ps
        values["completion_time_ps"] -= executed.released_at_ps
        flows.append(FlowCompletion(plan.profile, row["native_flow_id"], **values))
    return RnicRunResult(flows, [], False, duration)


class HtsimStepSink:
    """Step sink that simulates each step's TP traffic on ``htsim_rnic``."""

    def __init__(self, config: HtsimStepSinkConfig, *,
                 request_metric_reducer: HtsimRequestMetricReducer | None = None) -> None:
        if request_metric_reducer is not None:
            from simllm.backends.step_attribution import HtsimRequestMetricReducer
            if not isinstance(request_metric_reducer, HtsimRequestMetricReducer):
                raise TypeError("request_metric_reducer must be HtsimRequestMetricReducer or None")
        self.config = config
        self._request_metric_reducer = request_metric_reducer
        placement = copy.deepcopy(config.placement_manifest)
        self._rank_mapper = (
            RankMapper(
                placement,
                mode=config.goal_rank_mapping,
                fabric=copy.deepcopy(config.fabric_manifest),
            )
            if placement is not None
            else None
        )
        self._peer_runtime = None
        if config.peer_packet is not None:
            from simllm.backends.peer_step import PeerPacketRuntime
            self._peer_runtime = PeerPacketRuntime(
                config.peer_packet, placement,
                capture_critical_path=config.emit_packet_breakdown or config.emit_bottleneck_report,
            )
        if self._rank_mapper is not None:
            groups = (("tp_ranks", config.tp_ranks),)
            if config.ep_ranks is not None:
                groups += (("ep_ranks", config.ep_ranks),)
            for name, ranks_value in groups:
                ranks = tuple(ranks_value)
                if len(ranks) != len(set(ranks)):
                    raise ValueError(f"{name} must contain distinct ranks")
                for rank in ranks:
                    self._rank_mapper.goal_rank(rank)
        self.config.workdir.mkdir(parents=True, exist_ok=True)
        #: the one registration authority for this deployment; disabled by default
        self._registration_ledger = CollectiveRegistrationLedger(
            model=config.resolved_collective_registration
        )
        #: one entry per simulated (non-None) step, in call order
        self.outcomes: list[StepNetworkOutcome] = []
        #: locality projection for the same simulated steps, in call order
        self.locality_outcomes: list[StepLocalityOutcome] = []
        #: unique-nic completion rows joined to semantic segments, in call order
        self.fabric_join_outcomes: list[StepFabricJoinOutcome] = []
        #: artifact times of the steps run with ``artifact_order="dependencies"``
        self.graph_schedules: list[StepGraphSchedule] = []
        #: selected visits, events and runtime reports; published only on consumption
        self.packet_breakdowns: list[PacketStepBreakdown] = []
        self.bottleneck_reports = []
        self.session_evidence: list[SessionStepEvidence] = []
        self.peer_evidence: list[PeerStepEvidence] = []
        #: calibrated decompositions; deliberately empty on the legacy/off path
        self.collective_timing_outcomes: list[StepCollectiveTimingOutcome] = []
        #: aggregate floor projections; deliberately empty on the exact off path
        self.collective_floor_timing_outcomes: list[
            StepCollectiveFloorTimingOutcome
        ] = []
        #: explicitly selected independent dependency comparisons, in call order
        self.dependency_cross_check_reports: list[DependencyCrossCheckReport] = []
        #: registration ledger projections; deliberately empty on the off path
        self.collective_registration_outcomes: list[
            StepCollectiveRegistrationOutcome
        ] = []

    @property
    def dims(self) -> ModelDims:
        """The per-rank model geometry declared by this sink's configuration."""

        return self.config.dims

    @property
    def host_model(self) -> HostInitiationModel:
        """The one host model applied by this sink's serial lowerer."""

        return self.config.host_model

    def bind_expert_group(self, ep_ranks: Sequence[int]) -> None:
        """Adopt the adapter-derived expert-parallel group before any step."""

        ranks = tuple(ep_ranks)
        if not ranks:
            raise ValueError("ep_ranks must not be empty")
        form = self.config.collective_form
        if form is not None and form.expert_exchange is not ExpertExchange.ALL_TO_ALL:
            raise RuntimeError(
                f"HtsimStepSink declares {form}, and an expert group without a "
                "form stands for a reducing all-to-all"
            )
        current = self.config.ep_ranks
        if current is not None and tuple(current) != ranks:
            raise RuntimeError(
                "HtsimStepSink already declares expert-parallel group "
                f"{tuple(current)}, which disagrees with the adapter-derived "
                f"{ranks}"
            )
        if current is not None:
            return
        if self.outcomes:
            raise RuntimeError("cannot bind an expert group after step execution")
        self.config = replace(self.config, ep_ranks=ranks)

    def bind_expert_exchange(
        self, ep_ranks: Sequence[int], form: StepCollectiveForm
    ) -> None:
        """Adopt the adapter's expert group and collective form before any step."""

        self.config = adopt_expert_exchange(self.config, ep_ranks, form, sink=self)

    def bind_moe_activation_precision(
        self,
        precision: MoeActivationPrecision,
    ) -> None:
        """Adopt adapter-derived directional MoE widths before any step."""

        if not isinstance(precision, MoeActivationPrecision):
            raise TypeError("precision must be a MoeActivationPrecision")
        current = self.config.moe_activation_precision
        if current is not None and current != precision:
            raise RuntimeError(
                "HtsimStepSink already declares MoE activation precision "
                f"{current}, which disagrees with the adapter-derived {precision}"
            )
        if current is not None:
            return
        if self.outcomes:
            raise RuntimeError(
                "cannot bind MoE activation precision after step execution"
            )
        self.config = replace(self.config, moe_activation_precision=precision)

    @property
    def collective_registration_ledger(self) -> CollectiveRegistrationLedger:
        """The one registration authority this sink charges against."""

        return self._registration_ledger

    def rebuild_collective_communicators(self) -> None:
        """Model a destroy-and-init cycle of every communicator seen so far.

        This is the live form of the third re-registration event. The next
        collective on each rebuilt communicator re-registers every channel and
        every buffer, and pays for it. A disabled ledger has nothing to rebuild
        and this is a no-op.
        """

        self._registration_ledger.rebuild_all()

    @staticmethod
    def _num_sampled(record: StepRecord) -> int:
        if record.num_sampled is not None:
            return record.num_sampled
        return len(record.scheduled)

    def _compute_estimate(
        self, record: StepRecord
    ) -> tuple[int, tuple[int, ...] | None]:
        """Return the estimate represented by the serial graph lowerer."""

        timing = self._serial_lowerer().timing(record)
        if timing.per_layer_calc_ns is not None:
            return timing.compute_estimate_ps, None
        return (
            timing.compute_estimate_ps,
            tuple(duration_ns * 1000 for duration_ns in timing.layer_calc_ns),
        )

    def compute_estimate_ps(self, record: StepRecord) -> int:
        """The compute-only whole-step estimate represented by the sink."""
        estimate_ps, _ = self._compute_estimate(record)
        return estimate_ps

    def noncollective_step_latency_ps(self, record: StepRecord) -> int:
        """Authoritative serial-lowerer step duration when no collective runs."""
        timing = self._serial_lowerer().timing(record)
        return sum(max(calc_ns, 1) for calc_ns in timing.layer_calc_ns) * 1000

    def rank_weight_bytes(self) -> dict[int, int]:
        """Per-participant resident weight bytes represented by the sink."""
        return {
            rank: dims.weight_bytes
            for rank, dims in self._serial_lowerer().rank_dims().items()
        }

    def _serial_lowerer(self) -> SerialStepLowerer:
        cfg = self.config
        return SerialStepLowerer(
            SerialStepLowererConfig(
                dims=cfg.dims,
                tp_ranks=cfg.tp_ranks,
                ep_ranks=cfg.ep_ranks,
                provider=cfg.provider,
                gpu=cfg.gpu,
                host_model=cfg.host_model,
                routed_moe_supply=cfg.routed_moe_supply,
                moe_layer_split=cfg.moe_layer_split,
                moe_activation_precision=cfg.moe_activation_precision,
                local_experts_by_rank=cfg.local_experts_by_rank,
                uniform_tokens_per_rank=cfg.uniform_tokens_per_rank,
                collective_form=cfg.collective_form,
                allow_overlapping_operations=cfg.artifact_order == "dependencies",
            )
        )

    def _unique_nic_local_snapshot(
        self,
        operations: tuple,
        *,
        local_service_ps: int,
        node_count: int,
    ) -> GoalTraceSnapshot:
        """Build a NIC-rank local ``calc`` snapshot for ``unique-nic`` FlowSession."""
        from simllm.backends.goal_session import GoalTraceSnapshot
        from simllm.core.execution_io import operation_participant_ranks
        from simllm.goal import GoalTrace

        assert self._rank_mapper is not None
        trace = GoalTrace(node_count)
        if operations and all(
            not isinstance(op.work, CollectiveWork) for op in operations
        ):
            by_goal_rank: dict[int, list] = {}
            for op in operations:
                goal_rank = self._rank_mapper.goal_rank(op.rank)
                by_goal_rank.setdefault(goal_rank, []).append(op)
            for goal_rank in range(node_count):
                group = by_goal_rank.get(goal_rank)
                if not group:
                    trace.rank(goal_rank).calc(0)
                    continue
                best = max(
                    group,
                    key=lambda op: max(op.work.nominal_duration_ps, 1_000),
                )
                dur_ps = max(best.work.nominal_duration_ps, 1_000)
                if dur_ps % 1_000 != 0:
                    raise ValueError(
                        "flow_session compute duration must be whole nanoseconds"
                    )
                trace.rank(goal_rank).calc(
                    dur_ps // 1_000, operation_id=best.operation_id
                )
            return GoalTraceSnapshot.from_trace(trace)

        if local_service_ps <= 0 or local_service_ps % 1_000 != 0:
            raise ValueError(
                "flow_session local collective phase requires positive whole-nanosecond service"
            )
        collective = next(
            op for op in operations if isinstance(op.work, CollectiveWork)
        )
        active = {
            self._rank_mapper.goal_rank(rank)
            for rank in operation_participant_ranks(collective)
        }
        for goal_rank in range(node_count):
            if goal_rank in active:
                trace.rank(goal_rank).calc(
                    local_service_ps // 1_000,
                    operation_id=collective.operation_id,
                )
            else:
                trace.rank(goal_rank).calc(0)
        return GoalTraceSnapshot.from_trace(trace)

    def _project_direct_goal_unique_nic(
        self,
        graph: ExecutionGraph,
        semantic_trace: object,
        fabric_projection: FabricGoalProjection,
        *,
        num_goal_ranks: int | None,
    ) -> object:
        """Project a semantic all-remote direct GOAL trace onto unique-NIC GOAL ranks."""
        from collections import Counter

        from simllm.backends.dependency_cross_check import (
            _message_identity,
            _requires_graph,
        )
        from simllm.goal import GoalMessage, GoalTrace

        assert self._rank_mapper is not None
        op_by_id = {op.operation_id: op for op in graph.operations}
        proj_by_sem_key = {
            (
                row.segment.source_rank,
                row.segment.destination_rank,
                row.segment.tag,
            ): row
            for row in fabric_projection.rows
        }
        if len(proj_by_sem_key) != len(fabric_projection.rows):
            raise ValueError("duplicate semantic (source, destination, tag) in projection")

        resolved_ranks = (
            num_goal_ranks
            if num_goal_ranks is not None
            else self._rank_mapper.num_goal_ranks()
        )
        trace = GoalTrace(resolved_ranks)
        msg_by_send = {
            (m.source_rank, m.send_label): m for m in semantic_trace.messages
        }
        msg_by_recv = {
            (m.destination_rank, m.receive_label): m for m in semantic_trace.messages
        }

        calc_groups: dict[tuple[object, object, int], list] = {}
        calc_order: list[tuple[object, object, int]] = []
        for sem_op in semantic_trace.operations:
            if sem_op.operation_id is None or not sem_op.text.startswith("calc "):
                continue
            graph_op = op_by_id[sem_op.operation_id]
            goal_rank = self._rank_mapper.goal_rank(sem_op.rank)
            stage_key = (
                graph_op.correlation.layer,
                getattr(graph_op.work, "config", ()),
                goal_rank,
            )
            if stage_key not in calc_groups:
                calc_groups[stage_key] = []
                calc_order.append(stage_key)
            calc_groups[stage_key].append(sem_op)

        mapped_label: dict[tuple[int, str], str] = {}
        used_goal_ranks: set[int] = set()
        for stage_key in calc_order:
            _, _, goal_rank = stage_key
            group = calc_groups[stage_key]
            costs = [int(op.text.split()[1]) for op in group]
            best_idx = max(range(len(group)), key=lambda idx: costs[idx])
            nic_label = trace.rank(goal_rank).calc(
                costs[best_idx],
                operation_id=group[best_idx].operation_id,
            )
            used_goal_ranks.add(goal_rank)
            for sem_op in group:
                mapped_label[sem_op.rank, sem_op.label] = nic_label

        for sem_msg in semantic_trace.messages:
            sem_key = (sem_msg.source_rank, sem_msg.destination_rank, sem_msg.tag)
            proj_row = proj_by_sem_key.get(sem_key)
            if proj_row is None or proj_row.segment.payload_bytes != sem_msg.payload_bytes:
                raise ValueError(
                    f"direct GOAL message {sem_key} disagrees with fabric projection"
                )
            send_lbl = trace.rank(proj_row.goal_source_rank).send(
                sem_msg.payload_bytes,
                to=proj_row.goal_destination_rank,
                tag=proj_row.rendered_tag,
                operation_id=sem_msg.operation_id,
            )
            recv_lbl = trace.rank(proj_row.goal_destination_rank).recv(
                sem_msg.payload_bytes,
                source=proj_row.goal_source_rank,
                tag=proj_row.rendered_tag,
                operation_id=sem_msg.operation_id,
            )
            used_goal_ranks.add(proj_row.goal_source_rank)
            used_goal_ranks.add(proj_row.goal_destination_rank)
            mapped_label[sem_msg.source_rank, sem_msg.send_label] = send_lbl
            mapped_label[sem_msg.destination_rank, sem_msg.receive_label] = recv_lbl
            trace.record_message(
                GoalMessage(
                    operation_id=sem_msg.operation_id,
                    source_rank=proj_row.goal_source_rank,
                    destination_rank=proj_row.goal_destination_rank,
                    payload_bytes=sem_msg.payload_bytes,
                    tag=proj_row.rendered_tag,
                    send_label=send_lbl,
                    receive_label=recv_lbl,
                    request_payload_bytes=sem_msg.request_payload_bytes,
                )
            )

        for sem_op in semantic_trace.operations:
            if sem_op.operation_id is None:
                continue
            key = (sem_op.rank, sem_op.label)
            if key not in mapped_label and key not in msg_by_send and key not in msg_by_recv:
                raise ValueError(f"unprojected direct GOAL operation {sem_op!r}")

        seen_deps: set[tuple[int, str, str]] = set()
        for dep in semantic_trace.dependencies:
            if dep.relation != "requires":
                raise ValueError("unique-nic direct GOAL cross-check requires 'requires' edges")
            goal_rank = self._rank_mapper.goal_rank(dep.rank)
            op_lbl = mapped_label[dep.rank, dep.operation_label]
            pred_lbl = mapped_label[dep.rank, dep.predecessor_label]
            if op_lbl == pred_lbl:
                continue
            dep_key = (goal_rank, op_lbl, pred_lbl)
            if dep_key in seen_deps:
                continue
            seen_deps.add(dep_key)
            trace.rank(goal_rank).requires(op_lbl, pred_lbl)

        for goal_rank in range(resolved_ranks):
            if goal_rank not in used_goal_ranks:
                trace.rank(goal_rank).calc(0)

        _requires_graph(trace)
        expected_rendered = Counter(
            (
                locality_op_id,
                row.goal_source_rank,
                row.goal_destination_rank,
                row.segment.payload_bytes,
                row.rendered_tag,
                row.segment.request_payload_bytes,
            )
            for row, locality_op_id in (
                (r, graph_phase_op)
                for r in fabric_projection.rows
                for graph_phase_op in (
                    next(
                        msg.operation_id
                        for msg in semantic_trace.messages
                        if (msg.source_rank, msg.destination_rank, msg.tag)
                        == (
                            r.segment.source_rank,
                            r.segment.destination_rank,
                            r.segment.tag,
                        )
                    ),
                )
            )
        )
        observed_rendered = Counter(_message_identity(m) for m in trace.messages)
        if observed_rendered != expected_rendered:
            raise ValueError(
                "unique-nic projected direct GOAL message inventory disagrees with projection"
            )
        return trace

    def _plan_step(
        self,
        record: StepRecord,
        *,
        defer_registration: bool = False,
        capture_snapshots: bool = False,
        force_peer_phases: bool = False,
        graph_override: ExecutionGraph | None = None,
    ) -> _PlannedStep | None:
        """Lower and render one record without invoking either native tool."""

        cfg = self.config
        lowered_graph, timing = self._serial_lowerer().lower_with_timing(record)
        graph = lowered_graph if graph_override is None else graph_override
        collectives = tuple(
            operation
            for operation in graph.operations
            if isinstance(operation.work, CollectiveWork)
        )
        if not collectives:
            return None
        collective_profile = cfg.resolved_collective_latency_profile
        collective_floor = cfg.resolved_collective_floor_calibration
        effective_nvlink_bandwidth = (
            collective_profile.bandwidth_bytes_per_second
            if (
                collective_profile is not None
                and cfg.collective_endpoint_rate == "profile"
            )
            else cfg.nvlink_bandwidth_bytes_per_second
        )
        collective_timing_parameters: dict[str, tuple[int, int, int]] = {}
        if collective_profile is not None:
            for operation in collectives:
                collective_profile.validate_protocol_work(operation.work, dtype_bytes=cfg.dims.dtype_bytes)
                endpoint_bytes = critical_collective_endpoint_bytes(operation.work)
                participant_count = len(operation.work.ranks)
                if cfg.resolved_collective_fixed_cost_envelope is not None:
                    cfg.resolved_collective_fixed_cost_envelope.require_anchored(
                        participant_count, endpoint_bytes or None
                    )
                calibrated_base_latency_ps = collective_profile.base_latency_ps(
                    participant_count
                )
                if endpoint_bytes:
                    collective_profile.validate_endpoint_bytes(
                        participant_count,
                        endpoint_bytes,
                    )
                    base_latency_ps = calibrated_base_latency_ps
                else:
                    base_latency_ps = 0
                collective_timing_parameters[operation.operation_id] = (
                    participant_count,
                    endpoint_bytes,
                    base_latency_ps,
                )
        moe_operations = tuple(
            operation
            for operation in collectives
            if operation.work.collective == "all-to-allv"
        )
        if (
            cfg.collective_form is not None
            and cfg.collective_form.expert_exchange is ExpertExchange.ALL_GATHER
        ):
            routing_mode = "all-gather"
        elif not moe_operations:
            routing_mode = "none"
        elif cfg.routed_moe_supply is not None:
            routing_mode = "captured"
        else:
            routing_mode = "uniform"
        locality = plan_execution_graph_locality(
            graph,
            rank_mapper=self._rank_mapper,
            nvlink_bandwidth_bytes_per_second=(
                effective_nvlink_bandwidth
            ),
            base_tag=cfg.base_tag,
        )
        validate_execution_graph_locality_projection(
            graph,
            locality,
            rank_mapper=self._rank_mapper,
            nvlink_bandwidth_bytes_per_second=(
                effective_nvlink_bandwidth
            ),
            base_tag=cfg.base_tag,
        )
        fabric_projection = plan_fabric_goal_projection(
            locality.phases,
            rank_mapper=self._rank_mapper,
        )
        protocol_phase_service: dict[str, int] = {}
        if collective_profile is not None and collective_profile.protocol_models:
            for operation in collectives:
                phases = tuple(phase for phase in locality.phases if phase.phase.operation_id == operation.operation_id)
                if len(phases) != 2 * (len(operation.work.ranks) - 1) or any(
                    phase.fabric_segments or not phase.nvlink_segments for phase in phases
                ):
                    raise ValueError("NCCL protocol profiles require a fully local Ring collective")
                service = collective_profile.endpoint_serialization_ps(
                    len(operation.work.ranks), critical_collective_endpoint_bytes(operation.work),
                )
                durations = distribute_collective_serialization_ps(service, len(phases))
                protocol_phase_service.update((phase.phase.phase_id, duration) for phase, duration in zip(phases, durations, strict=True))
        if self._peer_runtime is not None:
            self._peer_runtime.validate_graph(graph, locality)
        projection = project_execution_graph_goal(
            graph,
            # Semantic whole-operation artifacts execute only on the gpu-rank
            # fast path; a NIC-count GOAL width cannot contain semantic ranks.
            num_goal_ranks=(
                cfg.num_goal_ranks if cfg.goal_rank_mapping == "gpu-rank" else None
            ),
            base_tag=cfg.base_tag,
            artifact_order=cfg.artifact_order,
        )
        session_snapshots = ()
        unique_nic_session = (
            cfg.flow_session is not None and cfg.goal_rank_mapping == "unique-nic"
        )
        if (cfg.flow_session is not None and not unique_nic_session) or (
            capture_snapshots and cfg.goal_rank_mapping == "gpu-rank"
        ):
            from simllm.backends.goal_session import GoalTraceSnapshot
            session_snapshots = tuple(GoalTraceSnapshot.from_trace(artifact.trace)
                                      for artifact in projection.artifacts)
        if cfg.flow_session is not None and not unique_nic_session:
            if any(snapshot.num_ranks != cfg.flow_session.node_count for snapshot in session_snapshots):
                raise ValueError("planned GOAL rank count disagrees with the flow session")
            for artifact, snapshot in zip(projection.artifacts, session_snapshots, strict=True):
                owners = {op.operation_id for op in snapshot.operations if op.operation_id is not None}
                if owners != set(artifact.operation_ids):
                    raise ValueError("session snapshot lost its original graph operation inventory")
                if not snapshot.messages and any(
                    isinstance(operation.work, CollectiveWork)
                    for operation in graph.operations if operation.operation_id in owners
                ):
                    raise ValueError("flow_session empty-collective composition remains BACK-72")
        name = f"step-{record.step_index:06d}"
        compatibility_fast_path = self._rank_mapper is None or (
            locality.nvlink_bytes == 0 and self._rank_mapper.mode == "gpu-rank"
        )
        if self._peer_runtime is not None or force_peer_phases:
            compatibility_fast_path = False
        cross_check_trace = None
        cross_check_comparison = None
        if cfg.dependency_cross_check is not None:
            unique_nic_cross_check = (
                cfg.goal_rank_mapping == "unique-nic"
                and "dependency_cross_check" in cfg.unique_nic_seams
            )
            if not compatibility_fast_path and not (
                unique_nic_cross_check and locality.nvlink_bytes == 0
            ):
                raise ValueError(
                    "the atlahs-goal dependency cross-check currently requires "
                    "the all-remote compatibility level; local NVLink segments "
                    "need TRAF-16 participant-frontier comparison"
                )
            active_split = (
                cfg.moe_layer_split(record, timing)
                if callable(cfg.moe_layer_split)
                else cfg.moe_layer_split
            )
            semantic_cross_check_trace = render_step_goal(
                record,
                cfg.dims,
                cfg.tp_ranks,
                timing.layer_calc_ns,
                ep_ranks=cfg.ep_ranks,
                routed_supply=cfg.routed_moe_supply,
                uniform_tokens_per_rank=cfg.uniform_tokens_per_rank,
                moe_layer_split=active_split,
                activation_precision=cfg.moe_activation_precision,
                collective_form=cfg.collective_form,
                num_goal_ranks=(
                    None if unique_nic_cross_check else cfg.num_goal_ranks
                ),
                base_tag=cfg.base_tag,
            )
            cross_check_comparison = plan_dependency_cross_check(
                graph=graph,
                direct_trace=semantic_cross_check_trace,
                boundary_edges=tuple(
                    boundary.edge for boundary in projection.boundaries
                ),
                expected_messages=tuple(
                    message
                    for artifact in projection.artifacts
                    for message in artifact.trace.messages
                ),
            )
            if unique_nic_cross_check:
                cross_check_trace = self._project_direct_goal_unique_nic(
                    graph,
                    semantic_cross_check_trace,
                    fabric_projection,
                    num_goal_ranks=cfg.num_goal_ranks,
                )
                rendered_tags_by_op: dict[str, set[int]] = {}
                for msg in cross_check_trace.messages:
                    if msg.operation_id is not None:
                        rendered_tags_by_op.setdefault(msg.operation_id, set()).add(
                            msg.tag
                        )
                cross_check_comparison = replace(
                    cross_check_comparison,
                    boundary_tags=tuple(
                        (
                            pred_id,
                            op_id,
                            tuple(sorted(rendered_tags_by_op.get(pred_id, ()))),
                            tuple(sorted(rendered_tags_by_op.get(op_id, ()))),
                        )
                        for pred_id, op_id, _, _ in cross_check_comparison.boundary_tags
                    ),
                )
            else:
                cross_check_trace = semantic_cross_check_trace
        collective_fabric_rounds = None
        if collective_profile is not None and cfg.collective_propagation_per_round:
            crossing = Counter(
                phase.phase.operation_id for phase in locality.phases if phase.fabric_segments
            )
            collective_fabric_rounds = {
                operation.operation_id: crossing[operation.operation_id]
                for operation in collectives
            }
            envelope = cfg.resolved_collective_fixed_cost_envelope
            for operation in collectives if envelope is not None else ():
                if collective_fabric_rounds[operation.operation_id]:
                    # raises unless the arms keep their order over these rounds
                    envelope.realized_bracket_ps(
                        len(operation.work.ranks),
                        fabric_rounds=collective_fabric_rounds[operation.operation_id],
                    )
        #: Charge the one registration ledger in graph order, once per semantic
        #: collective, after every projection has validated and before any
        #: artifact is built. The amount is spent on that collective's first
        #: executed artifact, so a collective split into locality phases pays
        #: exactly once.
        registration_by_operation: dict[str, int] = {}
        if defer_registration:
            registration_events = ()
        else:
            registration_before = len(self._registration_ledger.events)
            for operation in collectives:
                registration_by_operation[operation.operation_id] = (
                    self._registration_ledger.charge_collective(
                        operation.work,
                        operation.operation_id,
                        step_index=record.step_index,
                    )
                )
            registration_events = self._registration_ledger.events[registration_before:]
        operation_by_id = {
            operation.operation_id: operation for operation in graph.operations
        }
        phases_by_operation: dict[str, list] = {}
        for phase in locality.phases:
            operation_id = phase.phase.operation_id
            if operation_id is None:
                raise AssertionError("graph locality phase has no operation identity")
            phases_by_operation.setdefault(operation_id, []).append(phase)
        step_phase_index = {id(phase): index for index, phase in enumerate(locality.phases)}
        projection_rows_by_phase: dict[int, list[int]] = {}
        projection_rows_by_operation: dict[str, list[int]] = {}
        for row_index, row in enumerate(fabric_projection.rows):
            projection_rows_by_phase.setdefault(row.phase_index, []).append(row_index)
            projection_rows_by_operation.setdefault(
                locality.phases[row.phase_index].phase.operation_id, []
            ).append(row_index)
        planned_artifacts = []
        first_planned = []
        for artifact_index, artifact in enumerate(projection.artifacts):
            first_planned.append(len(planned_artifacts))
            operations = tuple(
                operation_by_id[operation_id]
                for operation_id in artifact.operation_ids
            )
            if operations and all(
                not isinstance(operation.work, CollectiveWork)
                for operation in operations
            ):
                durations = tuple(
                    operation.work.nominal_duration_ps
                    for operation in operations
                )
                if any(duration is None for duration in durations):
                    raise ValueError("serial compute artifact has no nominal duration")
                local_ps = max(
                    (max(duration, 1_000) for duration in durations),
                    default=0,
                )
                planned_artifacts.append(
                    _PlannedExecutionArtifact(
                        artifact_id=f"graph-artifact-{artifact_index}:compute",
                        operation_ids=artifact.operation_ids,
                        goal_path=None,
                        completion_csv=None,
                        local_service_ps=local_ps,
                        goal_snapshot=(
                            self._unique_nic_local_snapshot(
                                operations,
                                local_service_ps=local_ps,
                                node_count=cfg.flow_session.node_count,
                            )
                            if unique_nic_session
                            else (
                                session_snapshots[artifact_index]
                                if session_snapshots
                                else None
                            )
                        ),
                    )
                )
                continue
            collective_indexes = tuple(
                index
                for index, operation in enumerate(operations)
                if isinstance(operation.work, CollectiveWork)
            )
            if len(collective_indexes) != 1:
                raise ValueError(
                    "serial graph artifact must contain at most one collective"
                )
            collective_index = collective_indexes[0]
            collective = operations[collective_index]
            operation_id = collective.operation_id
            timing_parameters = collective_timing_parameters.get(operation_id)
            classified_phases = tuple(phases_by_operation.pop(operation_id, ()))
            if not classified_phases:
                work = collective.work
                if (
                    work.collective == "all-to-allv"
                    and work.algorithm_hint == "pairwise"
                    and work.payload_bytes == 0
                    and not work.pair_payload_bytes
                    and operations == (collective,)
                ):
                    planned_artifacts.append(
                        _PlannedExecutionArtifact(
                            artifact_id=(
                                f"graph-artifact-{artifact_index}:empty-collective"
                            ),
                            operation_ids=artifact.operation_ids,
                            goal_path=None,
                            completion_csv=None,
                            local_service_ps=0,
                            collective_operation_id=operation_id,
                            participant_count=(
                                timing_parameters[0]
                                if timing_parameters is not None
                                else None
                            ),
                            critical_endpoint_bytes=(
                                timing_parameters[1]
                                if timing_parameters is not None
                                else None
                            ),
                            registration_cost_ps=registration_by_operation.get(
                                operation_id, 0
                            ),
                        )
                    )
                    continue
                raise ValueError("collective artifact has no locality service phase")
            collective_floor_terms = (
                _ring_collective_floor_terms(
                    work=collective.work,
                    phases=classified_phases,
                    calibration=collective_floor,
                    dtype=cfg.collective_floor_dtype or "",
                    acknowledge_transfer=(
                        cfg.acknowledge_collective_floor_transfer
                    ),
                )
                if collective_floor is not None
                else {}
            )
            op_crosses_fabric = any(
                bool(phase.fabric_segments) for phase in classified_phases
            )
            op_base_latency_ps = (
                collective_profile.effective_surcharge_ps(
                    timing_parameters[0],
                    crosses_fabric=op_crosses_fabric,
                    fabric_rounds=(
                        1
                        if collective_fabric_rounds is None
                        else collective_fabric_rounds[operation_id]
                    ),
                )
                if (
                    collective_profile is not None
                    and timing_parameters is not None
                    and timing_parameters[1] > 0
                )
                else 0
            )
            if compatibility_fast_path:
                stem = f"{name}.artifact-{artifact_index:04d}"
                planned_artifacts.append(
                    _PlannedExecutionArtifact(
                        artifact_id=f"graph-artifact-{artifact_index}:collective",
                        operation_ids=artifact.operation_ids,
                        goal_path=artifact.trace.write(
                            cfg.workdir / f"{stem}.goal"
                        ),
                        completion_csv=(
                            cfg.workdir / f"{stem}.{cfg.profile}.csv"
                        ),
                        local_service_ps=0,
                        collective_operation_id=operation_id,
                        participant_count=(
                            timing_parameters[0]
                            if timing_parameters is not None
                            else None
                        ),
                        critical_endpoint_bytes=(
                            timing_parameters[1]
                            if timing_parameters is not None
                            else None
                        ),
                        collective_base_latency_ps=op_base_latency_ps,
                        registration_cost_ps=registration_by_operation.get(
                            operation_id, 0
                        ),
                        goal_snapshot=session_snapshots[artifact_index] if session_snapshots else None,
                        fabric_projection_rows=tuple(
                            projection_rows_by_operation.get(operation_id, ())
                        ),
                    )
                )
                continue
            before_compute = operations[:collective_index]
            if before_compute:
                durations = tuple(
                    operation.work.nominal_duration_ps
                    for operation in before_compute
                )
                if any(duration is None for duration in durations):
                    raise ValueError("serial compute artifact has no nominal duration")
                before_local_ps = max(
                    (max(duration, 1_000) for duration in durations),
                    default=0,
                )
                planned_artifacts.append(
                    _PlannedExecutionArtifact(
                        artifact_id=f"graph-artifact-{artifact_index}:compute-before",
                        operation_ids=tuple(
                            operation.operation_id for operation in before_compute
                        ),
                        goal_path=None,
                        completion_csv=None,
                        local_service_ps=before_local_ps,
                        goal_snapshot=(
                            self._unique_nic_local_snapshot(
                                before_compute,
                                local_service_ps=before_local_ps,
                                node_count=cfg.flow_session.node_count,
                            )
                            if unique_nic_session
                            else None
                        ),
                    )
                )
            if self._peer_runtime is not None and self._peer_runtime.executes_nccl:
                from simllm.backends.peer_step import merge_nccl_phases
                classified_phases = (merge_nccl_phases(classified_phases),)
            for phase_index, phase in enumerate(classified_phases):
                from simllm.backends.goal_session import GoalTraceSnapshot
                collective_floor_term = collective_floor_terms.get(
                    phase.phase.phase_id
                )
                phase_step_index = step_phase_index.get(id(phase))
                phase_goal_ranks = (
                    cfg.flow_session.node_count
                    if (unique_nic_session and cfg.num_goal_ranks is None)
                    else cfg.num_goal_ranks
                )
                trace = (
                    render_fabric_phase_goal(
                        phase,
                        rank_mapper=self._rank_mapper,
                        num_goal_ranks=phase_goal_ranks,
                        projection=(
                            fabric_projection if phase_step_index is not None else None
                        ),
                    )
                    if phase.fabric_segments
                    else None
                )
                stem = (
                    f"{name}.artifact-{artifact_index:04d}."
                    f"phase-{phase_index:04d}"
                )
                phase_local_ps = (
                    protocol_phase_service.get(phase.phase.phase_id, phase.nvlink_service_ps)
                    if collective_floor_term is None
                    else collective_floor_term.local_service_ps
                )
                planned_artifacts.append(
                    _PlannedExecutionArtifact(
                        artifact_id=phase.phase.phase_id,
                        operation_ids=((operation_id,) if (self._peer_runtime is not None or force_peer_phases)
                                       else artifact.operation_ids),
                        goal_path=(
                            trace.write(cfg.workdir / f"{stem}.goal")
                            if trace is not None
                            else None
                        ),
                        completion_csv=(
                            cfg.workdir / f"{stem}.{cfg.profile}.csv"
                            if trace is not None
                            else None
                        ),
                        local_service_ps=phase_local_ps,
                        collective_operation_id=operation_id,
                        participant_count=(
                            timing_parameters[0]
                            if timing_parameters is not None
                            else None
                        ),
                        critical_endpoint_bytes=(
                            timing_parameters[1]
                            if timing_parameters is not None
                            else None
                        ),
                        collective_base_latency_ps=(
                            op_base_latency_ps if phase_index == 0 else 0
                        ),
                        aggregate_collective_floor_ps=(
                            0
                            if collective_floor_term is None
                            else collective_floor_term.aggregate_floor_ps
                        ),
                        collective_floor_semantic=(
                            None
                            if collective_floor_term is None
                            else collective_floor_term.semantic_collective
                        ),
                        collective_floor_estimate=(
                            None
                            if collective_floor_term is None
                            else collective_floor_term.estimate
                        ),
                        registration_cost_ps=(
                            registration_by_operation.get(operation_id, 0)
                            if phase_index == 0
                            else 0
                        ),
                        goal_snapshot=(
                            GoalTraceSnapshot.from_trace(trace)
                            if (
                                self._peer_runtime is not None
                                or capture_snapshots
                                or unique_nic_session
                            )
                            and trace is not None
                            else (
                                self._unique_nic_local_snapshot(
                                    (collective,),
                                    local_service_ps=phase_local_ps,
                                    node_count=cfg.flow_session.node_count,
                                )
                                if unique_nic_session and trace is None
                                else None
                            )
                        ),
                        peer_phase=(phase if (self._peer_runtime is not None or force_peer_phases) else None),
                        fabric_projection_rows=(
                            ()
                            if phase_step_index is None
                            else tuple(projection_rows_by_phase.get(phase_step_index, ()))
                        ),
                    )
                )
            after_compute = operations[collective_index + 1 :]
            if after_compute:
                durations = tuple(
                    operation.work.nominal_duration_ps
                    for operation in after_compute
                )
                if any(duration is None for duration in durations):
                    raise ValueError("serial compute artifact has no nominal duration")
                after_local_ps = max(
                    (max(duration, 1_000) for duration in durations),
                    default=0,
                )
                planned_artifacts.append(
                    _PlannedExecutionArtifact(
                        artifact_id=f"graph-artifact-{artifact_index}:compute-after",
                        operation_ids=tuple(
                            operation.operation_id for operation in after_compute
                        ),
                        goal_path=None,
                        completion_csv=None,
                        local_service_ps=after_local_ps,
                        goal_snapshot=(
                            self._unique_nic_local_snapshot(
                                after_compute,
                                local_service_ps=after_local_ps,
                                node_count=cfg.flow_session.node_count,
                            )
                            if unique_nic_session
                            else None
                        ),
                    )
                )
        if phases_by_operation:
            raise ValueError(
                "locality projection contains collectives absent from GOAL projection"
            )
        # The projection counts graph artifacts. One of them becomes several planned
        # ones where a placement splits a collective into its rounds.
        first_planned.append(len(planned_artifacts))
        completion_artifact_count = (
            None
            if projection.completion_artifact_count is None
            else first_planned[projection.completion_artifact_count]
        )
        planned_cross_check = None
        if cross_check_trace is not None:
            if cross_check_comparison is None:
                raise AssertionError("cross-check trace has no comparison plan")
            cross_check_dir = cfg.workdir / "cross-check"
            cross_check_dir.mkdir(parents=True, exist_ok=True)
            cross_check_goal_path = cross_check_dir / f"{name}.atlahs-goal.goal"
            cross_check_payload = cross_check_trace.render().encode()
            cross_check_trace.write(cross_check_goal_path)
            planned_cross_check = _PlannedDependencyCrossCheck(
                comparison=cross_check_comparison,
                goal_path=cross_check_goal_path,
                completion_csv=(
                    cross_check_dir / f"{name}.atlahs-goal.{cfg.profile}.csv"
                ),
                goal_bytes=len(cross_check_payload),
                goal_sha256=hashlib.sha256(cross_check_payload).hexdigest(),
                tolerance_ps=cfg.dependency_cross_check_tolerance_ps,
            )
        bottleneck_kernel = None
        bottleneck_widths = ()
        if cfg.emit_bottleneck_report:
            from simllm.compute import step_kernel
            from simllm.core.bottleneck import KernelEvidence, join_kernel_cell
            kernel = step_kernel(cfg.dims, record, num_sampled=timing.num_sampled)
            bottleneck_kernel = KernelEvidence.from_kernel(kernel, cfg.gpu)
            bottleneck_kernel = join_kernel_cell(bottleneck_kernel, cfg.bottleneck_kernel_cells)
            work_by_id = {op.operation_id: op.work for op in graph.operations}
            bottleneck_widths = tuple(
                len(work_by_id[a.collective_operation_id].ranks)
                if a.collective_operation_id is not None else 1
                for a in planned_artifacts[:completion_artifact_count]
            )
        return _PlannedStep(
            step_index=record.step_index,
            virtual_time_ps=record.virtual_time_ps,
            artifacts=tuple(planned_artifacts),
            locality=locality,
            compatibility_fast_path=compatibility_fast_path,
            compute_in_artifacts=True,
            compute_service_ps=(
                sum(max(calc_ns, 1) for calc_ns in timing.layer_calc_ns) * 1000
            ),
            compute_estimate_ps=timing.compute_estimate_ps,
            host_profile=timing.host_profile,
            host_launch_class=timing.host_launch_class,
            host_launch_count=timing.host_launch_count,
            provider_compute_ps=timing.provider_compute_ps,
            host_launch_floor_ps=timing.host_launch_floor_ps,
            host_launch_floor_lower_ps=timing.host_launch_floor_lower_ps,
            host_launch_floor_upper_ps=timing.host_launch_floor_upper_ps,
            host_empirical_lower_ps=timing.host_empirical_lower_ps,
            host_empirical_upper_ps=timing.host_empirical_upper_ps,
            exposed_host_ps=timing.exposed_host_ps,
            represented_bound=timing.represented_bound,
            num_sampled=timing.num_sampled,
            sample_count_exact=timing.sample_count_exact,
            per_layer_calc_ns=timing.per_layer_calc_ns,
            layer_calc_ns=timing.layer_calc_ns,
            routing_mode=routing_mode,
            placement_epoch=(
                moe_operations[0].placement_epoch
                if routing_mode == "captured"
                else None
            ),
            profile=cfg.profile,
            linkspeed_bps=cfg.linkspeed_bps,
            topology=cfg.topology,
            unsafe_disable_child_lifetime_binding=(
                cfg.unsafe_disable_child_lifetime_binding
            ),
            effective_dependency_edge_count=len(locality.dependency_edges),
            boundary_edge_count=len(projection.boundaries),
            serialized_edge_count=len(projection.serialized_edges),
            graph_artifact_count=len(projection.artifacts),
            dependency_cross_check=planned_cross_check,
            collective_latency_profile=collective_profile,
            collective_fixed_cost_envelope_id=(
                None
                if cfg.resolved_collective_fixed_cost_envelope is None
                else cfg.resolved_collective_fixed_cost_envelope.envelope_id
            ),
            collective_fixed_cost_arm=(
                None
                if cfg.resolved_collective_fixed_cost_envelope is None
                else cfg.collective_fixed_cost_arm
            ),
            collective_evidence_class=cfg.resolved_collective_evidence_class,
            collective_floor_calibration=collective_floor,
            collective_floor_transfer_acknowledged=(
                cfg.acknowledge_collective_floor_transfer
                and any(
                    artifact.collective_floor_estimate is not None
                    and artifact.collective_floor_estimate.evidence_class
                    == COLLECTIVE_FLOOR_TRANSFERRED
                    for artifact in planned_artifacts
                )
            ),
            collective_registration=cfg.resolved_collective_registration,
            registration_events=registration_events,
            emit_packet_breakdown=cfg.emit_packet_breakdown or cfg.emit_bottleneck_report,
            bottleneck_kernel=bottleneck_kernel,
            bottleneck_widths=bottleneck_widths,
            flow_session=cfg.flow_session,
            session_graph=graph if cfg.flow_session is not None else None,
            peer_graph=graph if self._peer_runtime is not None else None,
            fabric_projection=fabric_projection,
            goal_rank_mapping=cfg.goal_rank_mapping,
            enforce_fabric_completion_join=cfg.enforce_fabric_completion_join,
            collective_fixed_cost_envelope=(
                cfg.resolved_collective_fixed_cost_envelope
            ),
            collective_operations=tuple(
                (
                    operation.operation_id,
                    operation.work.collective,
                    operation.work.algorithm_hint,
                )
                for operation in collectives
            ),
            source_graph=graph,
            completion_artifact_count=completion_artifact_count,
            collective_endpoint_rate=cfg.collective_endpoint_rate,
            collective_fabric_rounds=collective_fabric_rounds,
            artifact_order=cfg.artifact_order,
            artifact_predecessors=(
                None
                if projection.artifact_predecessors is None
                else planned_predecessors(projection.artifact_predecessors, first_planned)
            ),
        )

    def _run_goal(
        self,
        plan: _PlannedStep,
        goal_path: Path,
        completion_csv: Path,
    ):
        goal_bin = to_binary(goal_path)
        return run_htsim_rnic(
            HtsimRnicConfig(
                goal_bin=goal_bin,
                profile=plan.profile,
                linkspeed_bps=plan.linkspeed_bps,
                completion_csv=completion_csv,
                topology=plan.topology,
                unsafe_disable_child_lifetime_binding=(
                    plan.unsafe_disable_child_lifetime_binding
                ),
            )
        )

    def _execute_plan(self, plan: _PlannedStep) -> _SimulatedStep:
        try:
            return self._execute_artifacts(plan)
        except Exception:
            if self._peer_runtime is not None:
                self._peer_runtime.invalidate()
            raise

    def _execute_artifacts(self, plan: _PlannedStep) -> _SimulatedStep:
        """Execute checked artifacts in their authoritative graph order."""

        backend_artifact_count = sum(
            artifact.goal_path is not None for artifact in plan.artifacts
        )
        if (
            plan.profile in _STATEFUL_MULTI_ARTIFACT_PROFILES
            and backend_artifact_count > 1
            and plan.flow_session is None
        ):
            raise RuntimeError(
                f"profile {plan.profile!r} cannot execute an ordered step with "
                f"{backend_artifact_count} GOAL artifacts: each artifact currently "
                "starts a fresh backend process and resets simulator state; use "
                "'rnic-nn' or 'rnic-nn-fluid', or complete BACK-38 "
                "state-preserving artifact execution"
            )

        session_runs, session_evidence = ({}, None)
        if plan.flow_session is not None:
            session_runs, session_evidence = self._run_session_artifacts(plan)

        flow_tails = {}
        fabric_starts = []
        fabric_finishes = []
        fabric_services = []
        composed_services = []
        local_services = []
        peer_boundaries = []
        num_flows = 0
        joined_segments: list[FabricSegmentCompletion] = []
        quiescent = True
        backend_runs = 0
        authority_timing_rows: list[tuple[int, int, int]] = []
        authority_artifact_names: list[str] = []
        authority_artifact_sha256: list[str] = []
        authority_artifact_bytes: list[int] = []
        artifact_offset_ps = 0
        for artifact in plan.artifacts:
            local_service = artifact.local_service_ps
            peer_phase = None
            peer_fabric_rows = ()
            fixed_service = (artifact.registration_cost_ps + artifact.collective_base_latency_ps
                             + artifact.aggregate_collective_floor_ps)
            if self._peer_runtime is not None:
                eligible = plan.virtual_time_ps + artifact_offset_ps + fixed_service
                if artifact.peer_phase is not None:
                    assert plan.peer_graph is not None
                    peer_phase = self._peer_runtime.run_phase(plan.peer_graph.execution_id, artifact.peer_phase, eligible)
                    local_service = peer_phase.service_ps
                else:
                    self._peer_runtime.advance_to(eligible)
            first_start_ps = last_finish_ps = 0
            if artifact.goal_path is None:
                if artifact.completion_csv is not None:
                    raise AssertionError("analytic artifact has a completion path")
                fabric_service_ps = 0
            else:
                if artifact.completion_csv is None:
                    raise AssertionError("GOAL artifact has no completion path")
                if plan.dependency_cross_check is not None:
                    payload = artifact.goal_path.read_bytes()
                    authority_artifact_names.append(artifact.goal_path.name)
                    authority_artifact_sha256.append(
                        hashlib.sha256(payload).hexdigest()
                    )
                    authority_artifact_bytes.append(len(payload))
                run = (session_runs[artifact.artifact_id] if session_evidence is not None else
                       self._run_goal(plan, artifact.goal_path, artifact.completion_csv))
                joined_segments.extend(_join_fabric_completions(plan, artifact, run))
                if self._peer_runtime is not None:
                    from simllm.backends.peer_step import validate_peer_fabric_result
                    if artifact.goal_snapshot is None or artifact.goal_path.read_bytes() != artifact.goal_snapshot.rendered_bytes:
                        raise ValueError("peer phase remote artifact changed after its checked projection")
                    peer_fabric_rows = validate_peer_fabric_result(artifact.goal_snapshot.messages, run, plan.profile)
                    first_start_ps = min(flow.start_time_ps for flow in peer_fabric_rows)
                    last_finish_ps = max(flow.completion_time_ps for flow in peer_fabric_rows)
                fabric_service_ps = run.job_completion_time_ps()
                if plan.emit_packet_breakdown:
                    if not run.quiescent or not run.flows:
                        raise ValueError("packet breakdown requires quiescent completion rows")
                    if any(
                        flow.start_time_ps < 0
                        or flow.completion_time_ps < flow.start_time_ps
                        or flow.fct_ps != flow.completion_time_ps - flow.start_time_ps
                        for flow in run.flows
                    ):
                        raise ValueError("packet breakdown received invalid completion timestamps")
                    if plan.bottleneck_kernel is not None:
                        from simllm.core.bottleneck import FlowTail
                        flow_tails[artifact.artifact_id] = FlowTail(
                            plan.locality.graph_execution_id, artifact.artifact_id,
                            len(run.flows), min(f.fct_ps for f in run.flows),
                            max(f.fct_ps for f in run.flows),
                        )
                    first_start_ps = min(flow.start_time_ps for flow in run.flows)
                    last_finish_ps = max(flow.completion_time_ps for flow in run.flows)
                if plan.dependency_cross_check is not None:
                    authority_timing_rows.extend(
                        (
                            flow.tag,
                            artifact_offset_ps + flow.start_time_ps,
                            artifact_offset_ps + flow.completion_time_ps,
                        )
                        for flow in run.flows
                    )
                num_flows += len(run.flows)
                quiescent = quiescent and run.quiescent
                backend_runs += 1
            fabric_starts.append(first_start_ps)
            fabric_finishes.append(last_finish_ps)
            fabric_services.append(fabric_service_ps)
            local_services.append(local_service)
            composed_services.append(
                artifact.registration_cost_ps
                + artifact.collective_base_latency_ps
                + artifact.aggregate_collective_floor_ps
                + max(local_service, fabric_service_ps)
            )
            if self._peer_runtime is not None:
                from simllm.backends.peer_step import PeerArtifactBoundary
                peer_boundaries.append(PeerArtifactBoundary(
                    artifact.artifact_id, artifact.operation_ids,
                    plan.virtual_time_ps + artifact_offset_ps,
                    plan.virtual_time_ps + artifact_offset_ps + composed_services[-1],
                    local_service, fabric_service_ps, fixed_service, peer_phase,
                    () if artifact.goal_snapshot is None else artifact.goal_snapshot.messages,
                    peer_fabric_rows,
                ))
                self._peer_runtime.advance_to(peer_boundaries[-1].completed_at_ps)
            artifact_offset_ps += composed_services[-1]
        fabric_phase_service_ps = tuple(fabric_services)
        composed_phase_service_ps = tuple(composed_services)
        represented_compute_ps = 0 if plan.compute_in_artifacts else plan.compute_service_ps
        comp_count = (
            len(plan.artifacts)
            if plan.completion_artifact_count is None
            else plan.completion_artifact_count
        )
        #: the artifacts whose services add up to the step: all that it waits for, or
        #: the longest chain of them where they overlap
        reported = tuple(range(comp_count))
        schedule = None
        if plan.artifact_order == "dependencies":
            schedule = build_graph_schedule(
                plan, local_services, fabric_services, composed_services
            )
            if plan.artifact_predecessors is not None:
                reported = schedule.longest_chain
            if session_evidence is not None and [
                (artifact.released_at_ps, artifact.completed_at_ps)
                for artifact in session_evidence.artifacts
            ] != [
                (plan.virtual_time_ps + started, plan.virtual_time_ps + completed)
                for started, completed in zip(
                    schedule.started_at_ps, schedule.completed_at_ps, strict=True
                )
            ]:
                raise ValueError("the native session disagrees with the schedule of its graph")
        makespan_ps = represented_compute_ps + sum(composed_services[i] for i in reported)
        if session_evidence is not None:
            backend_runs = 1
            quiescent = True
        cross_check_report = None
        if plan.dependency_cross_check is not None:
            cross_check = plan.dependency_cross_check
            cross_check_run = self._run_goal(
                plan,
                cross_check.goal_path,
                cross_check.completion_csv,
            )
            if (
                plan.goal_rank_mapping == "unique-nic"
                and plan.fabric_projection is not None
            ):
                plan.fabric_projection.join_completions(cross_check_run.flows)
            cross_check_report = complete_dependency_cross_check(
                cross_check.comparison,
                authority_rows=tuple(authority_timing_rows),
                cross_check_rows=tuple(
                    (
                        flow.tag,
                        flow.start_time_ps,
                        flow.completion_time_ps,
                    )
                    for flow in cross_check_run.flows
                ),
                authority_completion_ps=makespan_ps,
                cross_check_completion_ps=(
                    cross_check_run.job_completion_time_ps()
                ),
                tolerance_ps=cross_check.tolerance_ps,
                authority_artifact_names=tuple(authority_artifact_names),
                authority_artifact_sha256=tuple(authority_artifact_sha256),
                authority_artifact_bytes=tuple(authority_artifact_bytes),
                cross_check_artifact_name=(
                    f"{cross_check.goal_path.parent.name}/"
                    f"{cross_check.goal_path.name}"
                ),
                cross_check_artifact_sha256=cross_check.goal_sha256,
                cross_check_artifact_bytes=cross_check.goal_bytes,
                authority_quiescent=quiescent,
                cross_check_quiescent=cross_check_run.quiescent,
                authority_flow_count=num_flows,
                cross_check_flow_count=len(cross_check_run.flows),
            )
        outcome = StepNetworkOutcome(
            step_index=plan.step_index,
            compute_estimate_ps=plan.compute_estimate_ps,
            num_sampled=plan.num_sampled,
            sample_count_exact=plan.sample_count_exact,
            per_layer_calc_ns=plan.per_layer_calc_ns,
            layer_calc_ns=plan.layer_calc_ns,
            makespan_ps=makespan_ps,
            num_flows=num_flows,
            quiescent=quiescent,
            routing_mode=plan.routing_mode,
            placement_epoch=plan.placement_epoch,
            host_profile=plan.host_profile,
            host_launch_class=plan.host_launch_class,
            host_launch_count=plan.host_launch_count,
            provider_compute_ps=plan.provider_compute_ps,
            host_launch_floor_ps=plan.host_launch_floor_ps,
            host_launch_floor_lower_ps=plan.host_launch_floor_lower_ps,
            host_launch_floor_upper_ps=plan.host_launch_floor_upper_ps,
            host_empirical_lower_ps=plan.host_empirical_lower_ps,
            host_empirical_upper_ps=plan.host_empirical_upper_ps,
            exposed_host_ps=plan.exposed_host_ps,
            represented_bound=plan.represented_bound,
        )
        locality = plan.locality
        fg_artifacts = tuple(plan.artifacts[i] for i in reported)
        fg_fabric_phase_ps = tuple(fabric_phase_service_ps[i] for i in reported)
        fg_composed_phase_ps = tuple(composed_phase_service_ps[i] for i in reported)
        fg_local_services = tuple(local_services[i] for i in reported)
        fg_compute_service_ps = (
            plan.compute_service_ps
            if plan.artifact_predecessors is None
            and (plan.completion_artifact_count is None or not plan.compute_in_artifacts)
            else sum(
                local_service
                for artifact, local_service in zip(
                    fg_artifacts, fg_local_services, strict=True
                )
                if artifact.collective_operation_id is None
            )
        )
        locality_outcome = StepLocalityOutcome(
            step_index=plan.step_index,
            authority=locality.authority,
            compatibility_fast_path=plan.compatibility_fast_path,
            total_directed_bytes=locality.total_directed_bytes,
            fabric_directed_bytes=locality.fabric_bytes,
            nvlink_directed_bytes=locality.nvlink_bytes,
            fabric_segments=locality.fabric_segments,
            nvlink_segments=locality.nvlink_segments,
            phase_count=len(locality.phases),
            backend_runs=backend_runs,
            compute_service_ps=fg_compute_service_ps,
            nvlink_service_ps=sum(
                local_service
                for artifact, local_service in zip(
                    fg_artifacts, fg_local_services, strict=True
                )
                if artifact.collective_operation_id is not None
            ),
            nvlink_bandwidth_bytes_per_second=(
                locality.nvlink_bandwidth_bytes_per_second
            ),
            fabric_phase_service_ps=fg_fabric_phase_ps,
            composed_phase_service_ps=fg_composed_phase_ps,
            local_phase_service_ps=fg_local_services,
            base_phase_latency_ps=tuple(
                artifact.collective_base_latency_ps for artifact in fg_artifacts
            ),
            collective_floor_phase_ps=(
                tuple(
                    artifact.aggregate_collective_floor_ps
                    for artifact in fg_artifacts
                )
                if plan.collective_floor_calibration is not None
                else ()
            ),
            registration_phase_cost_ps=(
                tuple(artifact.registration_cost_ps for artifact in fg_artifacts)
                if plan.collective_registration is not None
                else ()
            ),
            local_phase_medium=tuple(
                NVLINK_MEDIUM
                if artifact.collective_operation_id is not None
                else GPU_COMPUTE_MEDIUM
                for artifact in fg_artifacts
            ),
            ordering_authority="execution-graph",
            graph_execution_id=locality.graph_execution_id,
            effective_dependency_edge_count=(
                plan.effective_dependency_edge_count
            ),
            artifact_count=len(fg_artifacts),
            graph_artifact_count=plan.graph_artifact_count,
            boundary_edge_count=plan.boundary_edge_count,
            serialized_edge_count=plan.serialized_edge_count,
            artifact_operation_ids=tuple(
                artifact.operation_ids for artifact in fg_artifacts
            ),
        )
        collective_timing_outcome = None
        if plan.collective_latency_profile is not None:
            profile = plan.collective_latency_profile
            envelope = plan.collective_fixed_cost_envelope
            arm = plan.collective_fixed_cost_arm
            built_artifacts = tuple(
                CollectiveArtifactTiming(
                    artifact_id=artifact.artifact_id,
                    operation_ids=artifact.operation_ids,
                    collective_operation_id=artifact.collective_operation_id,
                    participant_count=artifact.participant_count,
                    critical_endpoint_bytes=artifact.critical_endpoint_bytes,
                    local_service_ps=artifact.local_service_ps,
                    fabric_transport_ps=fabric_service_ps,
                    collective_base_latency_ps=(
                        artifact.collective_base_latency_ps
                    ),
                    registration_cost_ps=artifact.registration_cost_ps,
                    composed_service_ps=composed_service_ps,
                )
                for artifact, fabric_service_ps, composed_service_ps in zip(
                    plan.artifacts,
                    fabric_phase_service_ps,
                    composed_phase_service_ps,
                    strict=True,
                )
            )
            op_shapes = {
                op_id: (collective_name, algorithm_name)
                for op_id, collective_name, algorithm_name in plan.collective_operations
            }
            grouped_built: dict[str, list[CollectiveArtifactTiming]] = {}
            for item in built_artifacts:
                if item.collective_operation_id is not None:
                    grouped_built.setdefault(
                        item.collective_operation_id, []
                    ).append(item)
            executed_ledger: list[ExecutedCollectiveFixedCost] = []
            for op_id, op_artifacts in grouped_built.items():
                collective_name, algorithm_name = op_shapes[op_id]
                width = op_artifacts[0].participant_count
                endpoint_bytes = op_artifacts[0].critical_endpoint_bytes
                assert width is not None and endpoint_bytes is not None
                crosses_fabric = any(
                    item.fabric_transport_ps > 0 for item in op_artifacts
                )
                fabric_rounds = (
                    1
                    if plan.collective_fabric_rounds is None
                    else plan.collective_fabric_rounds[op_id]
                )
                if endpoint_bytes == 0:
                    base_ps = 0
                    realized_prop_ps = 0
                    realized_fixed_ps = 0
                    bracket_ps = None if envelope is None else (0, 0)
                else:
                    base_ps = sum(
                        item.collective_base_latency_ps for item in op_artifacts
                    )
                    realized_prop_ps = (
                        fabric_rounds * profile.propagation_reference_ps
                        if crosses_fabric
                        else 0
                    )
                    realized_fixed_ps = profile.realized_fixed_cost_ps(
                        width,
                        crosses_fabric=crosses_fabric,
                        fabric_rounds=fabric_rounds,
                    )
                    bracket_ps = (
                        None
                        if envelope is None
                        else envelope.realized_bracket_ps(
                            width,
                            crosses_fabric=crosses_fabric,
                            fabric_rounds=fabric_rounds,
                        )
                    )
                if envelope is not None and arm is not None:
                    ev_class = (
                        envelope.collective_evidence_class(
                            arm,
                            collective=collective_name,
                            algorithm_hint=algorithm_name,
                            crosses_fabric=crosses_fabric,
                        )
                        or "unattributed"
                    )
                    ev_note = envelope.collective_evidence_note(
                        arm,
                        collective=collective_name,
                        algorithm_hint=algorithm_name,
                        crosses_fabric=crosses_fabric,
                    )
                else:
                    ev_class = profile.collective_evidence_class(
                        collective_name,
                        algorithm_name,
                        crosses_fabric=crosses_fabric,
                    )
                    ev_note = profile.collective_evidence_note(
                        collective_name,
                        algorithm_name,
                        crosses_fabric=crosses_fabric,
                    )
                executed_ledger.append(
                    ExecutedCollectiveFixedCost(
                        collective_operation_id=op_id,
                        collective=collective_name,
                        algorithm_hint=algorithm_name,
                        participant_count=width,
                        critical_endpoint_bytes=endpoint_bytes,
                        crosses_fabric=crosses_fabric,
                        collective_base_latency_ps=base_ps,
                        realized_propagation_ps=realized_prop_ps,
                        realized_fixed_cost_ps=realized_fixed_ps,
                        realized_bracket_ps=bracket_ps,
                        evidence_class=ev_class,
                        evidence_note=ev_note,
                    )
                )
            collective_timing_outcome = StepCollectiveTimingOutcome(
                step_index=plan.step_index,
                profile_id=profile.profile_id,
                bandwidth_bytes_per_second=(
                    locality.nvlink_bandwidth_bytes_per_second
                ),
                participant_latency_ps=profile.participant_latency_ps,
                propagation_reference_ps=profile.propagation_reference_ps,
                envelope_id=plan.collective_fixed_cost_envelope_id,
                arm=plan.collective_fixed_cost_arm,
                evidence_class=(
                    plan.collective_evidence_class or profile.evidence_class
                ),
                artifacts=built_artifacts,
                executed_collective_ledger=tuple(executed_ledger),
                deduplicated_transport_ps=(
                    profile.source_transport_ps
                    if profile.deduplicate_backend_propagation
                    else None
                ),
                rounds_by_collective=plan.collective_fabric_rounds,
                rate_authority=plan.collective_endpoint_rate,
            )
        collective_floor_timing_outcome = None
        if plan.collective_floor_calibration is not None:
            calibration = plan.collective_floor_calibration
            fitted_artifacts = tuple(
                CollectiveFloorArtifactTiming(
                    artifact_id=artifact.artifact_id,
                    collective_operation_id=artifact.collective_operation_id or "",
                    semantic_collective=artifact.collective_floor_semantic or "",
                    local_service_ps=artifact.local_service_ps,
                    aggregate_floor_ps=artifact.aggregate_collective_floor_ps,
                    fabric_transport_ps=fabric_service_ps,
                    collective_base_latency_ps=(
                        artifact.collective_base_latency_ps
                    ),
                    registration_cost_ps=artifact.registration_cost_ps,
                    composed_service_ps=composed_service_ps,
                    estimate=artifact.collective_floor_estimate,
                )
                for artifact, fabric_service_ps, composed_service_ps in zip(
                    plan.artifacts,
                    fabric_phase_service_ps,
                    composed_phase_service_ps,
                    strict=True,
                )
                if artifact.collective_floor_estimate is not None
            )
            collective_floor_timing_outcome = StepCollectiveFloorTimingOutcome(
                step_index=plan.step_index,
                calibration_id=calibration.calibration_id,
                dtype=self.config.collective_floor_dtype or "",
                input_surface=calibration.input_surface,
                host_launch_floor_ps=plan.host_launch_floor_ps,
                artifacts=fitted_artifacts,
                transferred_at_use_acknowledged=(
                    plan.collective_floor_transfer_acknowledged
                ),
            )
        registration_outcome = None
        if plan.collective_registration is not None:
            model = plan.collective_registration
            registration_outcome = StepCollectiveRegistrationOutcome(
                step_index=plan.step_index,
                model_id=model.model_id,
                cost_id=model.cost.cost_id,
                evidence_class=model.cost.evidence_class,
                registration_cost_ps=model.cost.registration_cost_ps,
                channels_per_communicator=model.channels_per_communicator,
                charged_ps=sum(
                    event.cost_ps for event in plan.registration_events
                ),
                events=plan.registration_events,
                artifact_registration_ps=tuple(
                    artifact.registration_cost_ps for artifact in plan.artifacts
                ),
            )
        result = StepResult(
            step_index=plan.step_index,
            step_latency_ps=makespan_ps,
            completed_at_ps=plan.virtual_time_ps + makespan_ps,
        )
        if session_evidence is not None:
            session_evidence.validate_result(result)
        peer_evidence = None
        if self._peer_runtime is not None:
            assert plan.peer_graph is not None
            peer_evidence = self._peer_runtime.step_evidence(
                plan.peer_graph,
                tuple(peer_boundaries),
                completion_artifact_count=plan.completion_artifact_count,
            )
            peer_evidence.validate_result(result)
        packet_breakdown = None
        if plan.emit_packet_breakdown:
            from simllm.backends.packet_breakdown import build_packet_breakdown

            packet_breakdown = build_packet_breakdown(
                plan, fabric_services, fabric_starts, fabric_finishes,
                local_services=local_services if self._peer_runtime is not None else None,
            )
            packet_breakdown.validate_result(result)
        bottleneck_report = None
        if plan.bottleneck_kernel is not None:
            from simllm.core.bottleneck import BottleneckReport, classify_segment, combine
            rankings = []
            for segment, width in zip(packet_breakdown.segments, plan.bottleneck_widths, strict=True):
                visits = tuple(v for v in packet_breakdown.visits if v.operation_id == segment.operation_id)
                rankings.append(classify_segment(
                    segment, visits, kernel=plan.bottleneck_kernel, width=width,
                    flow_tail=flow_tails.get(segment.operation_id),
                ))
            bottleneck_report = BottleneckReport(plan.step_index, combine(*rankings))
            bottleneck_report.validate_result(result)
        simulated = _SimulatedStep(
            result=result,
            outcome=outcome,
            locality_outcome=locality_outcome,
            collective_timing_outcome=collective_timing_outcome,
            collective_floor_timing_outcome=collective_floor_timing_outcome,
            dependency_cross_check_report=cross_check_report,
            collective_registration_outcome=registration_outcome,
            packet_breakdown=packet_breakdown,
            bottleneck_report=bottleneck_report,
            session_evidence=session_evidence,
            peer_evidence=peer_evidence,
        )
        if (
            plan.goal_rank_mapping != "gpu-rank"
            or plan.enforce_fabric_completion_join
        ):
            simulated = _UniqueNicSimulatedStep(
                **{item.name: getattr(simulated, item.name) for item in fields(_SimulatedStep)},
                fabric_join_outcome=StepFabricJoinOutcome(
                    step_index=plan.step_index,
                    goal_rank_mapping=plan.goal_rank_mapping,
                    tag_multiplier=(
                        1 if plan.fabric_projection is None
                        else plan.fabric_projection.tag_multiplier
                    ),
                    segments=tuple(joined_segments),
                ),
            )
        if schedule is None:
            return simulated
        return _ScheduledStep(
            **{item.name: getattr(simulated, item.name) for item in fields(simulated)},
            graph_schedule=schedule,
        )

    def _run_session_artifacts(self, plan: _PlannedStep):
        """Execute immutable action graphs without draining between artifacts."""

        from simllm.backends.goal_session import GoalSessionExecutor
        from simllm.backends.session_projection import build_session_evidence

        if plan.flow_session is None or plan.session_graph is None:
            raise ValueError("session execution requires its checked graph and configuration")
        snapshots = tuple(artifact.goal_snapshot for artifact in plan.artifacts)
        if any(snapshot is None for snapshot in snapshots):
            raise ValueError("session artifact has no immutable GOAL snapshot")
        for artifact, snapshot in zip(plan.artifacts, snapshots, strict=True):
            if artifact.goal_path is not None:
                if artifact.goal_path.read_bytes() != snapshot.rendered_bytes:
                    raise ValueError("GOAL artifact changed after session planning")
            elif snapshot.messages:
                raise ValueError("analytic artifact contains unowned physical work")
        binary = find_htsim_rnic()
        if binary is None:
            raise FileNotFoundError("set SIMLLM_HTSIM_RNIC to a native-session-enabled htsim_rnic")
        session = FlowSession(plan.flow_session, (str(binary), "--flow-session"),
                              session_id=f"htsim-step-{plan.step_index}",
                              time_origin_ps=plan.virtual_time_ps)
        actions, runs = [], {}
        offset = 0
        logical_offset = 0
        comp_count = (
            len(plan.artifacts)
            if plan.completion_artifact_count is None
            else plan.completion_artifact_count
        )
        predecessors = ()
        with session:
            executor = GoalSessionExecutor(session, plan.session_graph.execution_id)
            sequence = ()
            if plan.artifact_predecessors is None:
                sequence = enumerate(zip(plan.artifacts, snapshots, strict=True))
            else:
                actions.extend(executor.run_graph(
                    snapshots, [artifact.artifact_id for artifact in plan.artifacts],
                    plan.virtual_time_ps, plan.artifact_predecessors,
                ))
                for artifact, action_result in zip(plan.artifacts, actions, strict=True):
                    run = _session_run(plan, artifact, action_result)
                    if run is not None:
                        runs[artifact.artifact_id] = run
            for art_index, (artifact, snapshot) in sequence:
                fixed = (artifact.registration_cost_ps + artifact.collective_base_latency_ps
                         + artifact.aggregate_collective_floor_ps)
                release = plan.virtual_time_ps + offset + fixed
                action_result = executor.run(snapshot, artifact.artifact_id, release,
                                             predecessor_sequences=predecessors)
                actions.append(action_result)
                predecessors = tuple(sorted(set(predecessors) | set(action_result.accepted_sequences)))
                service = artifact.local_service_ps
                run = _session_run(plan, artifact, action_result)
                if run is not None:
                    runs[artifact.artifact_id] = run
                    service = max(service, run.job_completion_time_ps())
                offset += fixed + service
                if art_index < comp_count:
                    logical_offset = offset
            drain = session.close()
            evidence = build_session_evidence(
                plan.session_graph,
                snapshots,
                tuple(actions),
                session,
                drain,
                completion_artifact_count=plan.completion_artifact_count,
                rank_mapper=self._rank_mapper,
                artifact_operation_ids=tuple(
                    artifact.operation_ids for artifact in plan.artifacts
                ),
                artifact_predecessors=plan.artifact_predecessors,
            )
            if (
                plan.artifact_predecessors is None
                and evidence.execution_result.completed_at_ps
                != plan.virtual_time_ps + logical_offset
            ):
                raise ValueError("session graph completion disagrees with artifact composition")
        for artifact in plan.artifacts:
            if artifact.goal_path is None:
                continue
            if artifact.goal_path.read_bytes() != artifact.goal_snapshot.rendered_bytes:
                raise ValueError("GOAL artifact changed during session execution")
            run = runs[artifact.artifact_id]
            run.quiescent = True
            with artifact.completion_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=tuple(FlowCompletion.__dataclass_fields__),
                                        lineterminator="\n")
                writer.writeheader()
                writer.writerows(asdict(flow) for flow in run.flows)
        return runs, evidence

    def _simulate_step(
        self,
        record: StepRecord,
        *,
        graph_override: ExecutionGraph | None = None,
    ) -> _SimulatedStep:
        plan = self._plan_step(record, graph_override=graph_override)
        if plan is None:
            return _SimulatedStep(
                result=None,
                outcome=None,
                locality_outcome=None,
                collective_timing_outcome=None,
                collective_floor_timing_outcome=None,
                dependency_cross_check_report=None,
            )
        return self._execute_plan(plan)

    def consume_graph(
        self,
        record: StepRecord,
        graph: ExecutionGraph,
    ) -> StepResult | None:
        """Simulate and publish an explicit ExecutionGraph for ``record``."""
        from simllm.core.execution_io import validate_execution_graph

        validate_execution_graph(graph)
        if graph.step_index != record.step_index:
            raise ValueError("graph.step_index disagrees with StepRecord")
        if graph.released_at_ps != record.virtual_time_ps:
            raise ValueError("graph.released_at_ps disagrees with StepRecord")
        return self._publish(
            self._simulate_step(record, graph_override=graph),
            record,
        )

    def _publish(
        self,
        simulation: _SimulatedStep,
        record: StepRecord | None = None,
        *,
        suppressed_request_ids: frozenset[str] = frozenset(),
    ) -> StepResult | None:
        try:
            return self._publish_result(
                simulation,
                record,
                suppressed_request_ids=suppressed_request_ids,
            )
        except Exception:
            if self._peer_runtime is not None:
                self._peer_runtime.invalidate()
            raise

    def _publish_result(
        self,
        simulation: _SimulatedStep,
        record: StepRecord | None = None,
        *,
        suppressed_request_ids: frozenset[str] = frozenset(),
    ) -> StepResult | None:
        result = simulation.result
        if simulation.session_evidence is not None:
            simulation.session_evidence.validate_result(result)
        if simulation.peer_evidence is not None:
            simulation.peer_evidence.validate_result(result)
        if (
            result is not None
            and self._request_metric_reducer is not None
            and (record is None or bool(record.scheduled))
        ):
            if record is None:
                raise ValueError("request metric reduction requires the consumed StepRecord")
            metrics = self._request_metric_reducer.consume(
                record,
                result,
                simulation.locality_outcome,
                packet_breakdown=simulation.packet_breakdown,
                bottleneck_report=simulation.bottleneck_report,
                suppressed_request_ids=suppressed_request_ids,
            )
            result = replace(result, request_metrics=metrics)
        if simulation.session_evidence is not None:
            self.session_evidence.append(simulation.session_evidence)
        if simulation.peer_evidence is not None:
            self.peer_evidence.append(simulation.peer_evidence)
        if simulation.bottleneck_report is not None:
            self.bottleneck_reports.append(simulation.bottleneck_report)
        if simulation.packet_breakdown is not None:
            self.packet_breakdowns.append(simulation.packet_breakdown)
        if simulation.outcome is not None:
            self.outcomes.append(simulation.outcome)
        if simulation.locality_outcome is not None:
            self.locality_outcomes.append(simulation.locality_outcome)
        fabric_join_outcome = getattr(simulation, "fabric_join_outcome", None)
        if fabric_join_outcome is not None:
            self.fabric_join_outcomes.append(fabric_join_outcome)
        graph_schedule = getattr(simulation, "graph_schedule", None)
        if graph_schedule is not None:
            self.graph_schedules.append(graph_schedule)
        if simulation.collective_timing_outcome is not None:
            self.collective_timing_outcomes.append(
                simulation.collective_timing_outcome
            )
        if simulation.collective_floor_timing_outcome is not None:
            self.collective_floor_timing_outcomes.append(
                simulation.collective_floor_timing_outcome
            )
        if simulation.dependency_cross_check_report is not None:
            self.dependency_cross_check_reports.append(
                simulation.dependency_cross_check_report
            )
        if simulation.collective_registration_outcome is not None:
            self.collective_registration_outcomes.append(
                simulation.collective_registration_outcome
            )
        return result

    def __call__(self, record: StepRecord) -> StepResult | None:
        return self._publish(self._simulate_step(record), record)

    def _reject_overlap_in_engines(self) -> None:
        """Independent engines advance one sequence of artifacts."""

        if self.config.artifact_order != "causal-levels":
            raise NotImplementedError(
                "independent engines do not support "
                f"artifact_order={self.config.artifact_order!r} (TRAF-101)"
            )

    def validate_deferred_mode(self) -> None:
        """Admit isolated local service before a native scheduler reserves work."""
        self._reject_overlap_in_engines()
        cfg = self.config
        if (type(self) is not HtsimStepSink or cfg.profile != "rnic-nn-fluid"
                or cfg.placement_manifest is None or self._rank_mapper is None
                or len(set(self._rank_mapper._host_by_rank.values())) != 1
                or cfg.flow_session is not None or cfg.peer_packet is not None
                or cfg.goal_rank_mapping != "gpu-rank"
                or self._peer_runtime is not None or self._request_metric_reducer is not None
                or cfg.resolved_collective_registration is not None
                or cfg.collective_floor_calibration is not None or cfg.dependency_cross_check is not None
                or cfg.emit_packet_breakdown or cfg.emit_bottleneck_report
                or cfg.collective_fixed_cost_envelope != "intra-node-fixed-cost-v1"
                or cfg.collective_fixed_cost_arm not in ("lower", "upper")):
            raise NotImplementedError(
                "independent engine service requires an isolated declared local collective sink; "
                "shared deployment composition remains CORE-70"
            )

    def _deferred_state_values(self) -> tuple:
        """Read the complete current selection before its owner's snapshot."""
        config_values = {field.name: getattr(self.config, field.name)
                         for field in fields(self.config) if field.name != "provider"}
        provider = self.config.provider
        if not hasattr(provider, "__dict__"):
            raise TypeError("deferred compute provider requires explicit value state")
        return (
            config_values,
            type(provider).__module__,
            type(provider).__qualname__,
            vars(provider),
            None if self._rank_mapper is None else vars(self._rank_mapper),
            vars(self._registration_ledger),
        )

    def _deferred_state(self) -> tuple:
        from simllm.core.value_snapshot import value_snapshot

        return value_snapshot(self._deferred_state_values())

    def _deferred_publication_values(self) -> dict[str, object]:
        """Read every current row; a prior row edit must remain observable."""
        return {name: getattr(self, name) for name in _DEFERRED_PUBLICATIONS}

    def _deferred_publications(self) -> tuple:
        from simllm.core.value_snapshot import value_snapshot

        return value_snapshot(self._deferred_publication_values())

    def _deferred_bindings(self) -> tuple:
        bindings = []
        for name in ("_plan_step", "_execute_plan", "_simulate_step", "_publish", "_publish_result",
                     "_deferred_state", "_deferred_publications", "_deferred_bindings",
                     "_deferred_state_values", "_deferred_publication_values",
                     "deferred_publication", "prepare_deferred", "publish_deferred",
                     "validate_deferred_mode"):
            method = getattr(self, name)
            function = getattr(method, "__func__", method)
            bindings.append((getattr(method, "__self__", None), function, getattr(function, "__code__", None)))
        return tuple(bindings)

    def deferred_publication(self, price: DeferredStepPrice):
        """Let the core privately freeze the exact price and its full payload."""
        from simllm.core.engine_steps import PublicationBinding

        if not isinstance(price, DeferredStepPrice) or price.sink is not self:
            raise ValueError("deferred price belongs to another sink")
        price.validate()
        # Capture implementations before submission; an instance shadow cannot
        # replace the authority's reader with a fabricated self-report.
        state_reader = HtsimStepSink._deferred_state_values
        publication_reader = HtsimStepSink._deferred_publication_values
        binding_reader = HtsimStepSink._deferred_bindings

        def actual_values(payload: DeferredStepPrice) -> tuple:
            sink = payload.sink
            # Preserve the state/publication validation order without encoding
            # their snapshots again. The core owns the sole immutable capture.
            return (state_reader(sink), publication_reader(sink),
                    id(sink), id(sink.config), id(sink.config.provider), payload.record, payload.simulation,
                    tuple(tuple(id(part) for part in binding) for binding in binding_reader(sink)))

        return PublicationBinding(self, price, actual_values)

    def prepare_deferred(self, record: StepRecord) -> DeferredStepPrice:
        """Price deterministic local service without publishing any sink row."""
        from simllm.core.value_snapshot import value_snapshot

        self.validate_deferred_mode()
        config, provider = self.config, self.config.provider
        state, publications = self._deferred_state(), self._deferred_publications()
        record_state, bindings = value_snapshot(record), self._deferred_bindings()
        simulation = self._simulate_step(record)
        if simulation.result is None:
            if record.scheduled or not (record.finished_request_ids or record.preempted_request_ids):
                raise ValueError("deferred empty step requires a genuine native completion")
            simulation = replace(simulation, result=StepResult(record.step_index, 0, record.virtual_time_ps))
        price = DeferredStepPrice(self, config, provider, record, simulation, state,
                                   record_state, value_snapshot(simulation), publications, bindings)
        price.validate()
        return price

    def publish_deferred(self, price: DeferredStepPrice, runtime, receipt) -> StepResult:
        """Consume the price only inside its sole core completion callback."""
        try:
            if not isinstance(price, DeferredStepPrice) or price.sink is not self:
                raise ValueError("deferred price belongs to another sink")
            price.validate()
            runtime.claim_publication(receipt, publisher=self, payload=price,
                                      record=price.record, result=price.result)
            result = self._publish(price.simulation, price.record)
            if result is not price.result:
                raise RuntimeError("deferred sink changed its owned result during publication")
            return result
        except Exception as error:
            runtime.invalidate(str(error))
            raise

    def close_peer_packets(self) -> tuple[dict, ...]:
        """Drain retained physical tails after the final consumed logical step."""
        return () if self._peer_runtime is None else self._peer_runtime.close()

    def validate_independent_composition(
        self,
        composition: object,
        *,
        shared_fabric: object = None,
        shared_peer: object = None,
        shared_registration: object = None,
    ) -> None:
        """Validate opted-in CORE-70 sink capabilities before native scheduling."""
        from simllm.backends.shared_collective_session import (
            SharedCollectiveFabricRuntime,
            SharedCollectiveRegistrationAuthority,
            SharedPeerPacketRuntime,
        )
        from simllm.core.engine_steps import IndependentCompositionPolicy

        self._reject_overlap_in_engines()
        if composition is None:
            if (
                shared_fabric is not None
                or shared_peer is not None
                or shared_registration is not None
            ):
                raise NotImplementedError(
                    "independent engine service requires an isolated declared local collective sink; "
                    "shared deployment composition remains CORE-70"
                )
            self.validate_deferred_mode()
            return
        if not isinstance(composition, IndependentCompositionPolicy):
            raise TypeError("composition must be IndependentCompositionPolicy or None")
        cfg = self.config
        if type(self) is not HtsimStepSink:
            raise NotImplementedError(
                "independent engine service requires HtsimStepSink (CORE-70)"
            )
        if cfg.dependency_cross_check is not None or cfg.emit_bottleneck_report:
            raise NotImplementedError(
                "independent engine service excludes diagnostic cross-checks and bottleneck sidecars (CORE-70)"
            )
        if cfg.flow_session is not None:
            raise NotImplementedError(
                "per-step isolated flow_session is excluded in independent mode; "
                "use SharedCollectiveFabricRuntime (CORE-70)"
            )
        if shared_fabric is not None:
            if not composition.allow_shared_collective_fabric:
                raise NotImplementedError(
                    "shared collective fabric requires allow_shared_collective_fabric=True (CORE-70)"
                )
            if not isinstance(shared_fabric, SharedCollectiveFabricRuntime):
                raise TypeError(
                    "shared_fabric must be SharedCollectiveFabricRuntime"
                )
            if (
                cfg.profile != shared_fabric.config.profile
                or cfg.linkspeed_bps != shared_fabric.config.link_rate_bps
            ):
                raise ValueError(
                    "sink profile or linkspeed disagrees with SharedCollectiveFabricRuntime"
                )
        if shared_peer is not None or self._peer_runtime is not None:
            if not composition.allow_peer_packet:
                raise NotImplementedError(
                    "peer-packet composition requires allow_peer_packet=True (CORE-70)"
                )
            if shared_peer is not None and not isinstance(
                shared_peer, SharedPeerPacketRuntime
            ):
                raise TypeError("shared_peer must be SharedPeerPacketRuntime")
            if shared_peer is not None and self._peer_runtime is not None:
                raise ValueError(
                    "cannot enable both private sink peer_packet and SharedPeerPacketRuntime"
                )
        if (
            shared_registration is not None
            or cfg.resolved_collective_registration is not None
        ):
            if not composition.allow_collective_registration:
                raise NotImplementedError(
                    "collective registration requires allow_collective_registration=True (CORE-70)"
                )
            if shared_registration is not None and not isinstance(
                shared_registration, SharedCollectiveRegistrationAuthority
            ):
                raise TypeError(
                    "shared_registration must be SharedCollectiveRegistrationAuthority"
                )
        if (
            self._request_metric_reducer is not None or cfg.emit_packet_breakdown
        ) and not composition.allow_request_metric_reducer:
            raise NotImplementedError(
                "request-metric sink reducer requires allow_request_metric_reducer=True (CORE-70)"
            )
        if (
            shared_fabric is None
            and shared_peer is None
            and self._peer_runtime is None
            and cfg.profile != "rnic-nn-fluid"
        ):
            raise NotImplementedError(
                "packet collective profile in independent mode requires SharedCollectiveFabricRuntime (CORE-70)"
            )

    def _reducer_state_snapshot(
        self,
        *,
        base_arrivals: dict[str, int] | None = None,
        submitted_at_ps: int | None = None,
        scheduled_ids: frozenset[str] = frozenset(),
    ) -> tuple:
        from simllm.core.value_snapshot import value_snapshot

        if self._request_metric_reducer is None:
            return ()
        red = self._request_metric_reducer
        if base_arrivals is None:
            arrivals_view = dict(red._arrivals)
        else:
            for key, expected_ts in base_arrivals.items():
                if red._arrivals.get(key) != expected_ts:
                    return ("corrupted-base-arrivals", dict(red._arrivals))
            for key, actual_ts in red._arrivals.items():
                if key not in base_arrivals and (
                    key in scheduled_ids
                    or (submitted_at_ps is not None and actual_ts < submitted_at_ps)
                ):
                    return ("corrupted-added-arrival", dict(red._arrivals))
            arrivals_view = dict(base_arrivals)
        return value_snapshot(
            (
                arrivals_view,
                sorted(red._consumed_step_indices),
                sorted(getattr(red, "_suppressed_requests", ())),
                red._breakdown_enabled,
                tuple((k, v.accounted_through_ps, v.token_count) for k, v in red._requests.items()),
            )
        )

    def dynamic_publication(self, dynamic_step: DynamicDeferredStep):
        """Freeze sink configuration, publications, and reducer state until due."""
        from simllm.core.engine_steps import PublicationBinding

        if not isinstance(dynamic_step, DynamicDeferredStep) or dynamic_step.sink is not self:
            raise ValueError("dynamic deferred step belongs to another sink")
        dynamic_step.validate()
        state_reader = HtsimStepSink._deferred_state_values
        publication_reader = HtsimStepSink._deferred_publication_values
        reducer_reader = HtsimStepSink._reducer_state_snapshot

        def actual_values(payload: DynamicDeferredStep) -> tuple:
            sink = payload.sink
            return (
                state_reader(sink),
                publication_reader(sink),
                reducer_reader(
                    sink,
                    base_arrivals=payload._submission_arrivals,
                    submitted_at_ps=payload._submitted_at_ps,
                    scheduled_ids=payload._scheduled_ids,
                ),
                id(sink),
                id(sink.config),
                id(sink.config.provider),
                payload.record,
            )

        return PublicationBinding(self, dynamic_step, actual_values)

    def prepare_dynamic_independent(
        self,
        record: StepRecord,
        *,
        engine_id: str,
        composition: object,
        shared_fabric: object = None,
        shared_peer: object = None,
        shared_registration: object = None,
        cancellation_authority: object = None,
        allow_connector_release_drain: bool = False,
    ) -> DynamicDeferredStep:
        """Prepare an incremental shared-resource step without prepricing contention."""
        from simllm.core.value_snapshot import value_snapshot

        self.validate_independent_composition(
            composition,
            shared_fabric=shared_fabric,
            shared_peer=shared_peer,
            shared_registration=shared_registration,
        )
        if shared_fabric is not None:
            shared_fabric.validate_engine(engine_id, self.config.tp_ranks)
        if shared_peer is not None:
            shared_peer.validate_engine(engine_id, self.config.tp_ranks)
        state = self._deferred_state()
        publications = self._deferred_publications()
        submission_arrivals = (
            None
            if self._request_metric_reducer is None
            else dict(self._request_metric_reducer._arrivals)
        )
        scheduled_ids = frozenset(item.request_id for item in record.scheduled)
        reducer_state = self._reducer_state_snapshot(
            base_arrivals=submission_arrivals,
            submitted_at_ps=record.virtual_time_ps,
            scheduled_ids=scheduled_ids,
        )
        record_state = value_snapshot(record)
        bindings = self._deferred_bindings()
        plan = self._plan_step(
            record,
            defer_registration=True,
            capture_snapshots=shared_fabric is not None,
            force_peer_phases=shared_peer is not None,
        )
        if (
            plan is None
            and not record.scheduled
            and not (
                record.finished_request_ids
                or record.preempted_request_ids
                or allow_connector_release_drain
            )
        ):
            raise ValueError(
                "deferred empty step requires a genuine native completion"
            )
        noncollective_ps = (
            self.noncollective_step_latency_ps(record)
            if (plan is None and bool(record.scheduled))
            else 0
        )
        step = DynamicDeferredStep(
            sink=self,
            engine_id=engine_id,
            composition=composition,
            record=record,
            plan=plan,
            noncollective_latency_ps=noncollective_ps,
            shared_fabric=shared_fabric,
            shared_peer=shared_peer,
            shared_registration=shared_registration,
            cancellation_authority=cancellation_authority,
            submission_arrivals=submission_arrivals,
            scheduled_ids=scheduled_ids,
            state=state,
            publications=publications,
            reducer_state=reducer_state,
            record_state=record_state,
            bindings=bindings,
        )
        step.validate()
        return step

    def publish_dynamic_independent(
        self, dynamic_step: DynamicDeferredStep, runtime: object, receipt: object
    ) -> StepResult:
        """Publish realized outcomes and critical-path request metrics at due retirement."""
        try:
            if (
                not isinstance(dynamic_step, DynamicDeferredStep)
                or dynamic_step.sink is not self
            ):
                raise ValueError("dynamic deferred step belongs to another sink")
            dynamic_step.validate()
            expected_result, simulation = dynamic_step.realized_simulation()
            runtime.claim_publication(
                receipt,
                publisher=self,
                payload=dynamic_step,
                record=dynamic_step.record,
                result=expected_result,
            )
            dynamic_step.commit_local_registration()
            published = self._publish(
                simulation,
                dynamic_step.record,
                suppressed_request_ids=dynamic_step._suppressed_metric_ids(),
            )
            if published != expected_result:
                raise RuntimeError(
                    "dynamic deferred sink changed its owned result during publication"
                )
            return published
        except Exception as error:
            runtime.invalidate(str(error))
            raise


class DynamicDeferredStep:
    """Incremental artifact-by-artifact execution of one independent engine step."""

    def __init__(
        self,
        *,
        sink: HtsimStepSink,
        engine_id: str,
        composition: object,
        record: StepRecord,
        plan: _PlannedStep | None,
        noncollective_latency_ps: int,
        shared_fabric: object,
        shared_peer: object,
        shared_registration: object,
        state: tuple,
        publications: tuple,
        reducer_state: tuple,
        record_state: tuple,
        bindings: tuple,
        cancellation_authority: object = None,
        submission_arrivals: dict[str, int] | None = None,
        scheduled_ids: frozenset[str] = frozenset(),
    ) -> None:
        self.sink = sink
        self.config = sink.config
        self.provider = sink.config.provider
        self.engine_id = engine_id
        self.composition = composition
        self.record = record
        self.plan = plan
        self.noncollective_latency_ps = noncollective_latency_ps
        self.shared_fabric = shared_fabric
        self.shared_peer = shared_peer
        self.shared_registration = shared_registration
        self.cancellation_authority = cancellation_authority
        self._submission_arrivals = submission_arrivals
        self._scheduled_ids = scheduled_ids
        self._state = state
        self._publications = publications
        self._reducer_state = reducer_state
        self._record_state = record_state
        self._bindings = bindings
        self._working_ledger = (
            copy.deepcopy(sink._registration_ledger)
            if shared_registration is None
            else None
        )
        self._op_by_id = (
            {}
            if (plan is None or plan.source_graph is None)
            else {op.operation_id: op for op in plan.source_graph.operations}
        )
        self._registered_ops: set[str] = set()
        self._registration_events: list[CollectiveRegistrationEvent] = []
        self._artifact_reg_wait_ps: list[int] = []
        self._artifact_reg_charged_ps: list[int] = []
        self._fabric_starts: list[int] = []
        self._fabric_finishes: list[int] = []
        self._fabric_services: list[int] = []
        self._local_services: list[int] = []
        self._composed_services: list[int] = []
        self._num_flows = 0
        self._backend_runs = 0
        self._started = False
        self._finished = False
        self._submitted_at_ps = record.virtual_time_ps
        self._completed_at_ps: int | None = None
        self._artifact_index = 0
        self._phase_state = "idle"
        self._artifact_started_at_ps = 0
        self._artifact_fixed_ps = 0
        self._artifact_release_ps = 0
        self._local_timer_ps: int | None = None
        self._waiting_fabric = False
        self._waiting_peer = False
        self._current_local_ps = 0
        self._current_fabric_ps = 0
        self._current_first_start_ps = 0
        self._current_last_finish_ps = 0
        self._cached_realized: tuple[StepResult, _SimulatedStep] | None = None

    @property
    def is_finished(self) -> bool:
        return self._finished

    def validate(self) -> None:
        from simllm.core.value_snapshot import value_snapshot

        if (
            self.sink.config is not self.config
            or self.config.provider is not self.provider
        ):
            raise RuntimeError("deferred sink configuration or provider was replaced")
        if self.sink._deferred_bindings() != self._bindings:
            raise RuntimeError("deferred sink source binding changed")
        self.sink.validate_independent_composition(
            self.composition,
            shared_fabric=self.shared_fabric,
            shared_peer=self.shared_peer,
            shared_registration=self.shared_registration,
        )
        if self.sink._deferred_state() != self._state:
            raise RuntimeError("deferred sink configuration values changed")
        if value_snapshot(self.record) != self._record_state:
            raise RuntimeError("deferred sink input changed")
        if self.sink._deferred_publications() != self._publications:
            raise RuntimeError(
                "deferred sink published or changed outcomes before completion"
            )
        if (
            self.sink._reducer_state_snapshot(
                base_arrivals=self._submission_arrivals,
                submitted_at_ps=self._submitted_at_ps,
                scheduled_ids=self._scheduled_ids,
            )
            != self._reducer_state
        ):
            raise RuntimeError(
                "deferred sink request-metric reducer mutated before completion"
            )

    def _suppressed_metric_ids(self) -> frozenset[str]:
        if self.cancellation_authority is None:
            return frozenset()
        return self.cancellation_authority.suppressed_metric_internal_ids(
            self.engine_id, self.record.step_index
        )

    def start(self, at_ps: int) -> None:
        if self._started:
            raise RuntimeError("dynamic deferred step was started twice")
        self._started = True
        self._submitted_at_ps = at_ps
        if self.plan is None:
            if not self.record.scheduled:
                self._finished = True
                self._completed_at_ps = at_ps
                return
            self._phase_state = "noncollective"
            self._local_timer_ps = at_ps + self.noncollective_latency_ps
            self.on_time_reached(at_ps)
            return
        self._begin_artifact(at_ps)
        if (
            self.shared_fabric is None
            and self.shared_peer is None
            and self.shared_registration is None
            and not self._finished
        ):
            cursor_ps = at_ps
            while not self._finished and self._local_timer_ps is not None:
                cursor_ps = self._local_timer_ps
                self.on_time_reached(cursor_ps)
            if self._finished and cursor_ps > at_ps:
                self._finished = False
                self._completed_at_ps = None
                self._phase_state = "local_fast_forwarded"
                self._local_timer_ps = cursor_ps

    def next_local_event_ps(self) -> int | None:
        if self._finished:
            return None
        return self._local_timer_ps

    def _begin_artifact(self, now_ps: int) -> None:
        assert self.plan is not None
        while self._artifact_index < len(self.plan.artifacts):
            artifact = self.plan.artifacts[self._artifact_index]
            self._artifact_started_at_ps = now_ps
            reg_wait_ps = 0
            reg_charged_ps = 0
            op_id = artifact.collective_operation_id
            if op_id is not None and op_id not in self._registered_ops:
                self._registered_ops.add(op_id)
                operation = self._op_by_id.get(op_id)
                if operation is not None and isinstance(operation.work, CollectiveWork):
                    if self.shared_registration is not None:
                        reg_wait_ps, reg_charged_ps, events = (
                            self.shared_registration.reserve_collective(
                                operation.work,
                                op_id,
                                step_index=self.record.step_index,
                                at_ps=now_ps,
                            )
                        )
                        self._registration_events.extend(events)
                    elif (
                        self._working_ledger is not None
                        and self.plan.collective_registration is not None
                    ):
                        before = len(self._working_ledger.events)
                        reg_wait_ps = self._working_ledger.charge_collective(
                            operation.work,
                            op_id,
                            step_index=self.record.step_index,
                        )
                        reg_charged_ps = reg_wait_ps
                        self._registration_events.extend(
                            self._working_ledger.events[before:]
                        )
            self._artifact_reg_wait_ps.append(reg_wait_ps)
            self._artifact_reg_charged_ps.append(reg_charged_ps)
            self._artifact_fixed_ps = (
                reg_wait_ps
                + artifact.collective_base_latency_ps
                + artifact.aggregate_collective_floor_ps
            )
            self._artifact_release_ps = now_ps + self._artifact_fixed_ps
            if self._artifact_release_ps > now_ps:
                self._phase_state = "await_release"
                self._local_timer_ps = self._artifact_release_ps
                return
            if not self._release_artifact_media(now_ps):
                return
            now_ps = self._artifact_started_at_ps + self._composed_services[-1]
        self._finished = True
        self._completed_at_ps = now_ps
        self._local_timer_ps = None

    def _release_artifact_media(self, now_ps: int) -> bool:
        """Launch media at ``now_ps == release_ps``; return True if finished at ``now_ps``."""
        assert self.plan is not None
        artifact = self.plan.artifacts[self._artifact_index]
        self._phase_state = "running_media"
        self._waiting_fabric = False
        self._waiting_peer = False
        self._current_local_ps = artifact.local_service_ps
        self._current_fabric_ps = 0
        self._current_first_start_ps = 0
        self._current_last_finish_ps = 0
        self._local_timer_ps = None

        has_shared_peer = (
            self.shared_peer is not None and artifact.peer_phase is not None
        )
        has_private_peer = (
            self.shared_peer is None
            and self.sink._peer_runtime is not None
            and artifact.peer_phase is not None
        )
        if has_shared_peer:
            self._waiting_peer = True

            def _on_peer(res, *, _idx=self._artifact_index) -> None:
                if self._artifact_index != _idx or not self._waiting_peer:
                    return
                self._waiting_peer = False
                self._current_local_ps = res.service_ps

            self.shared_peer.start_phase(
                engine_id=self.engine_id,
                tp_ranks=self.config.tp_ranks,
                execution_id=f"step-{self.plan.step_index}",
                phase=artifact.peer_phase,
                released_at_ps=now_ps,
                on_completed=_on_peer,
            )
        elif has_private_peer:
            assert self.plan.peer_graph is not None
            peer_res = self.sink._peer_runtime.run_phase(
                self.plan.peer_graph.execution_id, artifact.peer_phase, now_ps
            )
            self._current_local_ps = peer_res.service_ps
            if self._current_local_ps > 0:
                self._local_timer_ps = now_ps + self._current_local_ps
        elif self._current_local_ps > 0:
            self._local_timer_ps = now_ps + self._current_local_ps

        if artifact.goal_path is not None:
            if self.shared_fabric is not None:
                if artifact.goal_snapshot is None:
                    raise ValueError(
                        "shared fabric artifact lacks GoalTraceSnapshot"
                    )
                self._waiting_fabric = True

                def _on_fabric(goal_res, rnic_run, *, _idx=self._artifact_index) -> None:
                    if self._artifact_index != _idx or not self._waiting_fabric:
                        return
                    self._waiting_fabric = False
                    self._current_fabric_ps = rnic_run.job_completion_time_ps()
                    if rnic_run.flows:
                        self._current_first_start_ps = min(
                            f.start_time_ps for f in rnic_run.flows
                        )
                        self._current_last_finish_ps = max(
                            f.completion_time_ps for f in rnic_run.flows
                        )
                    self._num_flows += len(rnic_run.flows)
                    self._backend_runs += 1

                self.shared_fabric.start_artifact(
                    engine_id=self.engine_id,
                    tp_ranks=self.config.tp_ranks,
                    execution_id=f"step-{self.plan.step_index}",
                    artifact_id=artifact.artifact_id,
                    snapshot=artifact.goal_snapshot,
                    released_at_ps=now_ps,
                    on_completed=_on_fabric,
                )
            else:
                run = self.sink._run_goal(
                    self.plan, artifact.goal_path, artifact.completion_csv
                )
                self._current_fabric_ps = run.job_completion_time_ps()
                if run.flows:
                    self._current_first_start_ps = min(
                        f.start_time_ps for f in run.flows
                    )
                    self._current_last_finish_ps = max(
                        f.completion_time_ps for f in run.flows
                    )
                self._num_flows += len(run.flows)
                self._backend_runs += 1
                if self._current_fabric_ps > 0:
                    target = now_ps + self._current_fabric_ps
                    self._local_timer_ps = (
                        target
                        if self._local_timer_ps is None
                        else max(self._local_timer_ps, target)
                    )

        return self._try_complete_current_artifact(now_ps)

    def _try_complete_current_artifact(self, now_ps: int) -> bool:
        if self._waiting_fabric or self._waiting_peer:
            return False
        if self._local_timer_ps is not None and now_ps < self._local_timer_ps:
            return False
        self._local_timer_ps = None
        realized_ps = max(self._current_local_ps, self._current_fabric_ps)
        composed_ps = self._artifact_fixed_ps + realized_ps
        expected_finish = self._artifact_started_at_ps + composed_ps
        if now_ps < expected_finish:
            self._local_timer_ps = expected_finish
            return False
        self._fabric_starts.append(self._current_first_start_ps)
        self._fabric_finishes.append(self._current_last_finish_ps)
        self._fabric_services.append(self._current_fabric_ps)
        self._local_services.append(self._current_local_ps)
        self._composed_services.append(composed_ps)
        self._artifact_index += 1
        self._phase_state = "idle"
        return True

    def on_time_reached(self, at_ps: int) -> None:
        if self._finished:
            return
        if self._phase_state == "local_fast_forwarded":
            if self._local_timer_ps is not None and at_ps >= self._local_timer_ps:
                self._local_timer_ps = None
                self._finished = True
                self._completed_at_ps = at_ps
            return
        if self._phase_state == "noncollective":
            if self._local_timer_ps is not None and at_ps >= self._local_timer_ps:
                self._local_timer_ps = None
                self._finished = True
                self._completed_at_ps = at_ps
            return
        if self._phase_state == "await_release":
            if at_ps >= self._artifact_release_ps:
                self._local_timer_ps = None
                if self._release_artifact_media(at_ps):
                    self._begin_artifact(at_ps)
            return
        if (
            self._phase_state == "running_media"
            and self._try_complete_current_artifact(at_ps)
        ):
            self._begin_artifact(at_ps)

    def build_result(self, completed_at_ps: int) -> StepResult:
        res, _ = self.realized_simulation(completed_at_ps)
        return res

    def commit_local_registration(self) -> None:
        if self._working_ledger is not None:
            self.sink._registration_ledger = self._working_ledger

    def realized_simulation(
        self, completed_at_ps: int | None = None
    ) -> tuple[StepResult, _SimulatedStep]:
        if self._cached_realized is not None:
            return self._cached_realized
        if not self._finished:
            raise RuntimeError("dynamic deferred step has not finished")
        finish_ps = (
            self._completed_at_ps if completed_at_ps is None else completed_at_ps
        )
        assert finish_ps is not None
        makespan_ps = finish_ps - self._submitted_at_ps
        raw_result = StepResult(
            step_index=self.record.step_index,
            step_latency_ps=makespan_ps,
            completed_at_ps=finish_ps,
        )
        if self.plan is None:
            sim = _SimulatedStep(
                result=raw_result,
                outcome=None,
                locality_outcome=None,
                collective_timing_outcome=None,
                collective_floor_timing_outcome=None,
                dependency_cross_check_report=None,
            )
        else:
            plan = replace(
                self.plan,
                registration_events=tuple(self._registration_events),
                artifacts=tuple(
                    replace(art, registration_cost_ps=reg_ps)
                    for art, reg_ps in zip(
                        self.plan.artifacts, self._artifact_reg_wait_ps, strict=True
                    )
                ),
            )
            fabric_phase_service_ps = tuple(self._fabric_services)
            composed_phase_service_ps = tuple(self._composed_services)
            local_services = tuple(self._local_services)
            backend_runs = (
                1
                if (self.shared_fabric is not None and self._backend_runs > 0)
                else self._backend_runs
            )
            outcome = StepNetworkOutcome(
                step_index=plan.step_index,
                compute_estimate_ps=plan.compute_estimate_ps,
                num_sampled=plan.num_sampled,
                sample_count_exact=plan.sample_count_exact,
                per_layer_calc_ns=plan.per_layer_calc_ns,
                layer_calc_ns=plan.layer_calc_ns,
                makespan_ps=makespan_ps,
                num_flows=self._num_flows,
                quiescent=True,
                routing_mode=plan.routing_mode,
                placement_epoch=plan.placement_epoch,
                host_profile=plan.host_profile,
                host_launch_class=plan.host_launch_class,
                host_launch_count=plan.host_launch_count,
                provider_compute_ps=plan.provider_compute_ps,
                host_launch_floor_ps=plan.host_launch_floor_ps,
                host_launch_floor_lower_ps=plan.host_launch_floor_lower_ps,
                host_launch_floor_upper_ps=plan.host_launch_floor_upper_ps,
                host_empirical_lower_ps=plan.host_empirical_lower_ps,
                host_empirical_upper_ps=plan.host_empirical_upper_ps,
                exposed_host_ps=plan.exposed_host_ps,
                represented_bound=plan.represented_bound,
            )
            reg_model = (
                self.shared_registration.model
                if self.shared_registration is not None
                else plan.collective_registration
            )
            locality = plan.locality
            locality_outcome = StepLocalityOutcome(
                step_index=plan.step_index,
                authority=locality.authority,
                compatibility_fast_path=plan.compatibility_fast_path,
                total_directed_bytes=locality.total_directed_bytes,
                fabric_directed_bytes=locality.fabric_bytes,
                nvlink_directed_bytes=locality.nvlink_bytes,
                fabric_segments=locality.fabric_segments,
                nvlink_segments=locality.nvlink_segments,
                phase_count=len(locality.phases),
                backend_runs=backend_runs,
                compute_service_ps=plan.compute_service_ps,
                nvlink_service_ps=sum(
                    loc
                    for art, loc in zip(plan.artifacts, local_services, strict=True)
                    if art.collective_operation_id is not None
                ),
                nvlink_bandwidth_bytes_per_second=(
                    locality.nvlink_bandwidth_bytes_per_second
                ),
                fabric_phase_service_ps=fabric_phase_service_ps,
                composed_phase_service_ps=composed_phase_service_ps,
                local_phase_service_ps=local_services,
                base_phase_latency_ps=tuple(
                    art.collective_base_latency_ps for art in plan.artifacts
                ),
                collective_floor_phase_ps=(
                    tuple(
                        art.aggregate_collective_floor_ps for art in plan.artifacts
                    )
                    if plan.collective_floor_calibration is not None
                    else ()
                ),
                registration_phase_cost_ps=(
                    tuple(art.registration_cost_ps for art in plan.artifacts)
                    if reg_model is not None
                    else ()
                ),
                local_phase_medium=tuple(
                    NVLINK_MEDIUM
                    if art.collective_operation_id is not None
                    else GPU_COMPUTE_MEDIUM
                    for art in plan.artifacts
                ),
                ordering_authority="execution-graph",
                graph_execution_id=locality.graph_execution_id,
                effective_dependency_edge_count=plan.effective_dependency_edge_count,
                artifact_count=len(plan.artifacts),
                graph_artifact_count=plan.graph_artifact_count,
                boundary_edge_count=plan.boundary_edge_count,
                serialized_edge_count=plan.serialized_edge_count,
                artifact_operation_ids=tuple(
                    art.operation_ids for art in plan.artifacts
                ),
            )
            registration_outcome = None
            if reg_model is not None:
                registration_outcome = StepCollectiveRegistrationOutcome(
                    step_index=plan.step_index,
                    model_id=reg_model.model_id,
                    cost_id=reg_model.cost.cost_id,
                    evidence_class=reg_model.cost.evidence_class,
                    registration_cost_ps=reg_model.cost.registration_cost_ps,
                    channels_per_communicator=reg_model.channels_per_communicator,
                    charged_ps=sum(
                        ev.cost_ps for ev in plan.registration_events
                    ),
                    events=plan.registration_events,
                    artifact_registration_ps=tuple(self._artifact_reg_charged_ps),
                )
            packet_breakdown = None
            if plan.emit_packet_breakdown:
                from simllm.backends.packet_breakdown import build_packet_breakdown

                use_local_override = (
                    self.shared_peer is not None
                    or self.sink._peer_runtime is not None
                )
                packet_breakdown = build_packet_breakdown(
                    plan,
                    list(fabric_phase_service_ps),
                    list(self._fabric_starts),
                    list(self._fabric_finishes),
                    local_services=list(local_services)
                    if use_local_override
                    else None,
                )
                packet_breakdown.validate_result(raw_result)
            sim = _SimulatedStep(
                result=raw_result,
                outcome=outcome,
                locality_outcome=locality_outcome,
                collective_timing_outcome=None,
                collective_floor_timing_outcome=None,
                dependency_cross_check_report=None,
                collective_registration_outcome=registration_outcome,
                packet_breakdown=packet_breakdown,
            )
        expected = raw_result
        if (
            self.sink._request_metric_reducer is not None
            and bool(self.record.scheduled)
        ):
            preview_reducer = copy.deepcopy(self.sink._request_metric_reducer)
            metrics = preview_reducer.consume(
                self.record,
                raw_result,
                sim.locality_outcome,
                packet_breakdown=sim.packet_breakdown,
                bottleneck_report=sim.bottleneck_report,
                suppressed_request_ids=self._suppressed_metric_ids(),
            )
            expected = replace(raw_result, request_metrics=metrics)
        self._cached_realized = (expected, sim)
        return self._cached_realized


class HtsimPersistentStepSink(HtsimStepSink):
    """Opt-in prepared replay using a persistent local worker pool.

    ``prepare`` copies and lowers a finite record sequence before the scheduler
    consumes it. Complete checked artifact plans then run concurrently. Calls
    must replay the prepared values in exact order; no prediction, fallback,
    or record substitution is permitted. This pool does not make backend state
    persistent, so the same stateful multi-artifact guard as the base sink
    applies.

    The executor survives across fully consumed batches until ``close``. Use a
    context manager when possible so worker shutdown belongs to the timed
    end-to-end boundary.
    """

    def __init__(self, config: HtsimStepSinkConfig, *, max_workers: int,
                 request_metric_reducer: HtsimRequestMetricReducer | None = None) -> None:
        super().__init__(config, request_metric_reducer=request_metric_reducer)
        if isinstance(max_workers, bool) or not isinstance(max_workers, int):
            raise TypeError("max_workers must be an integer")
        if max_workers <= 0:
            raise ValueError("max_workers must be positive")
        self.max_workers = max_workers
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="simllm-htsim",
        )
        self._prepared: deque[_PreparedStep] = deque()
        self._state_lock = Lock()
        self._preparing = False
        self._closed = False

    @property
    def prepared_steps_remaining(self) -> int:
        with self._state_lock:
            return len(self._prepared)

    def prepare(self, records: Sequence[StepRecord]) -> None:
        """Prepare one finite replay atomically from the caller's perspective."""

        if self._peer_runtime is not None:
            raise ValueError("parallel prepared steps cannot share a retained peer packet calendar")

        if not self.config.unsafe_disable_child_lifetime_binding:
            prepare_htsim_child_lifetime()

        copied_records = tuple(copy.deepcopy(record) for record in records)
        if not copied_records:
            raise ValueError("records must not be empty")
        if any(not isinstance(record, StepRecord) for record in copied_records):
            raise TypeError("records must contain StepRecord values")
        step_indices = [record.step_index for record in copied_records]
        if len(step_indices) != len(set(step_indices)):
            raise ValueError("prepared records must have unique step indices")

        with self._state_lock:
            if self._closed:
                raise RuntimeError("persistent step sink is closed")
            if self._preparing:
                raise RuntimeError("a preparation is already in progress")
            if self._prepared:
                raise RuntimeError("consume the prepared replay before preparing another")
            self._preparing = True

        futures: list[Future[_SimulatedStep] | None] = []
        try:
            plans = tuple(self._plan_step(record) for record in copied_records)
            futures = [
                self._executor.submit(self._execute_plan, plan)
                if plan is not None
                else None
                for plan in plans
            ]
            wait(tuple(future for future in futures if future is not None))
            simulations = tuple(
                future.result()
                if future is not None
                else _SimulatedStep(
                    result=None,
                    outcome=None,
                    locality_outcome=None,
                    collective_timing_outcome=None,
                    collective_floor_timing_outcome=None,
                    dependency_cross_check_report=None,
                )
                for future in futures
            )
        except BaseException:
            submitted = tuple(future for future in futures if future is not None)
            for future in submitted:
                future.cancel()
            wait(submitted)
            with self._state_lock:
                self._preparing = False
            raise

        prepared = deque(
            _PreparedStep(record, simulation)
            for record, simulation in zip(copied_records, simulations, strict=True)
        )
        with self._state_lock:
            self._prepared = prepared
            self._preparing = False

    def __call__(self, record: StepRecord) -> StepResult | None:
        with self._state_lock:
            if self._preparing:
                raise RuntimeError("prepared results are not available yet")
            if not self._prepared:
                raise RuntimeError("prepare records before calling the persistent sink")
            prepared = self._prepared[0]
            if record != prepared.record:
                raise ValueError(
                    "record does not match the next prepared step "
                    f"{prepared.record.step_index}"
                )
            self._prepared.popleft()
            return self._publish(prepared.simulation, record)

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=True, cancel_futures=False)

    def __enter__(self) -> HtsimPersistentStepSink:  # noqa: PYI034 (typing.Self needs 3.11; CI runs 3.10)
        with self._state_lock:
            if self._closed:
                raise RuntimeError("persistent step sink is closed")
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()
