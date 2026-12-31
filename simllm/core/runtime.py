"""Coarse resource runtime for validated :mod:`simllm.core` execution graphs.

The runtime owns inter-operation orchestration, not GPU microarchitecture or
RNIC internals. It delegates traced concurrent kernels and isolated copy
descriptors to :mod:`simllm.compute`. Cross-node semantic sends use exactly one
WQE authority: :class:`AtlahsWqeLedger` in explicit bypass mode, or a supplied
native session in structural mode.
"""

from __future__ import annotations

import copy
import enum
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from simllm.compute import (
        BatchKernelService,
        BatchKernelServiceResult,
        CopyDirection,
        CopyEngineServiceModel,
        DeviceAccounting,
        DeviceServiceEvent,
        DeviceServiceSnapshot,
        IncrementalDeviceService,
        IncrementalDeviceServiceTransaction,
        KernelLaunch,
        ServiceFact,
        ServiceReleaseMode,
        SmSchedulerModel,
    )
    from simllm.placement.manifest import (
        FabricTopologyManifest,
        PlacementManifest,
    )
from simllm.core.authority import (
    check_bookkeeping_projection,
    check_completion_event_projection,
    class_service_bytes,
    work_completed_bytes,
)
from simllm.core.bookkeeping import (
    BookkeepingScope,
    CreatedObjectKind,
    CreatedObjectRecord,
    CreatedObjectRef,
    ObjectOwner,
    ProcessingStage,
    RequestBookkeeper,
    StagePhase,
    StageRecord,
)
from simllm.core.execution import (
    CollectivePlan,
    CollectiveWork,
    CompletionEvent,
    CompletionHandler,
    ComputeWork,
    ControlMode,
    ControlWork,
    DependencyScope,
    DmaWork,
    EffectiveDependencyEdge,
    EventPhase,
    ExecutionGraph,
    ExecutionOperation,
    ExecutionResult,
    KvCacheAction,
    KvCacheWork,
    RegisteredDeviceResourceRef,
    ResourceKind,
    ResourceRef,
    ResourceReference,
)
from simllm.core.execution_io import (
    effective_dependency_edges,
    execution_result_to_json,
    operation_participant_ranks,
    validate_execution_graph,
)
from simllm.core.kv import (
    KvAccountingReport,
    KvLifecycleLedger,
    KvPoolSpec,
    KvServiceDemand,
)
from simllm.core.precision import (
    PrecisionConfig,
    check_precision_selection,
    rnic_hardware_level_for_authority_mode,
)
from simllm.core.step import LatencyAttribution

PS_PER_SECOND = 1_000_000_000_000
DEFAULT_GPUS_PER_NODE = 8
DEFAULT_RNICS_PER_NODE = 8
DEFAULT_RNIC_RATE_BPS = 400_000_000_000
DEFAULT_NVLINK_RATE_BPS = 900_000_000_000
DEFAULT_GOAL_BASE_TAG = 1000
CONTROL_GOAL_TAG_OFFSET = 1_000_000
CONTROL_GOAL_TAG_STRIDE = 1024
MAX_GOAL_TAG = 0xFFFF_FFFF


def _require_int(name: str, value: object, *, positive: bool = False) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if not positive and value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    return value


def serialization_ps(byte_count: int, rate_bps: int) -> int:
    """Return how long a resource of ``rate_bps`` needs for ``byte_count`` bytes."""

    _require_int("byte_count", byte_count)
    _require_int("rate_bps", rate_bps, positive=True)
    numerator = byte_count * 8 * PS_PER_SECOND
    return (numerator + rate_bps - 1) // rate_bps


def _cycles_to_ps(cycles: int, clock_hz: int) -> int:
    numerator = cycles * PS_PER_SECOND
    return (numerator + clock_hz - 1) // clock_hz


def _escape_id(value: str) -> str:
    return value.replace("%", "%25").replace(":", "%3A")


def _operation_object_ref(execution_id: str, operation_id: str) -> CreatedObjectRef:
    return CreatedObjectRef(
        CreatedObjectKind.EXECUTION_OPERATION,
        "execution-operation:"
        f"{_escape_id(execution_id)}:{_escape_id(operation_id)}",
    )


class RnicAuthorityMode(str, enum.Enum):
    """Which sole mutable authority owns SQ, RQ, CQ, and WQE state."""

    BYPASS = "bypass"
    STRUCTURAL = "structural"


@dataclass(frozen=True)
class _PendingKvAccounting:
    """One preflight's KV accounting, held until the whole graph is legal.

    The bytes of an operation are in one of the three mappings, the one of the
    service that moves them.
    """

    ledger: KvLifecycleLedger
    demands: tuple[KvServiceDemand, ...]
    #: reads and writes, which the memory of the GPU serves
    bytes_by_operation: Mapping[str, int]
    #: swaps and transfers that a copy engine of the GPU serves
    copies: Mapping[str, DmaWork]
    #: transfers to another GPU, with the rank that receives them
    sends: Mapping[str, int]


@dataclass(frozen=True)
class CoarseDeviceProfile:
    """Fixed first device profile or manifest-resolved topology plus rates."""

    gpus_per_node: int | None = DEFAULT_GPUS_PER_NODE
    rnics_per_node: int | None = DEFAULT_RNICS_PER_NODE
    rnic_rate_bps: int = DEFAULT_RNIC_RATE_BPS
    nvlink_rate_bps: int = DEFAULT_NVLINK_RATE_BPS
    #: per-GPU HBM rate that serves the reads and writes of KV blocks; zero
    #: keeps that lowering off and leaves them timing-neutral markers
    hbm_rate_bps: int = 0
    launch_service_ps: int = 0
    control_service_ps: int = 0
    nccl_channel_service_ps: int = 0
    completion_delivery_ps: int = 0
    goal_base_tag: int = DEFAULT_GOAL_BASE_TAG
    copy_engines: tuple[CopyEngineServiceModel, ...] = ()
    placement_manifest: PlacementManifest | None = None
    fabric_manifest: FabricTopologyManifest | None = None
    allow_ring_remainder_chunking: bool = False
    allow_wide_goal_tags: bool = False
    _manifest_node_gpu_map: Mapping[int, tuple[int, int]] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _manifest_rnic_id_map: Mapping[int, str] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _manifest_hostname_map: Mapping[int, str] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _manifest_nic_id_map: Mapping[int, str] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        from simllm.compute import CopyEngineServiceModel

        for flag_name in (
            "allow_ring_remainder_chunking",
            "allow_wide_goal_tags",
        ):
            if type(getattr(self, flag_name)) is not bool:
                raise TypeError(f"{flag_name} must be a bool")

        if self.placement_manifest is None and self.fabric_manifest is None:
            if self.gpus_per_node != DEFAULT_GPUS_PER_NODE:
                raise ValueError(
                    "the first coarse profile requires exactly eight GPUs per node"
                )
            if self.rnics_per_node != DEFAULT_RNICS_PER_NODE:
                raise ValueError(
                    "the first coarse profile requires exactly eight RNICs per node"
                )
        elif (self.placement_manifest is None) != (self.fabric_manifest is None):
            raise ValueError(
                "manifest-backed CoarseDeviceProfile requires both "
                "placement_manifest and fabric_manifest"
            )
        else:
            from simllm.placement.manifest import (
                FabricTopologyManifest,
                PlacementManifest,
            )
            from simllm.placement.mapper import RankMapper

            if not isinstance(self.placement_manifest, PlacementManifest):
                raise TypeError("placement_manifest must be a PlacementManifest")
            if not isinstance(self.fabric_manifest, FabricTopologyManifest):
                raise TypeError(
                    "fabric_manifest must be a FabricTopologyManifest"
                )
            placement = copy.deepcopy(self.placement_manifest)
            fabric = copy.deepcopy(self.fabric_manifest)
            if not fabric.nodes:
                raise ValueError("fabric_manifest must contain at least one node")
            seen_nodes: set[str] = set()
            seen_nics: set[str] = set()
            for node in fabric.nodes:
                if node.node_id in seen_nodes:
                    raise ValueError(
                        f"fabric_manifest contains duplicate node_id {node.node_id!r}"
                    )
                seen_nodes.add(node.node_id)
                for nic in node.nics:
                    if nic.nic_id in seen_nics:
                        raise ValueError(
                            f"fabric_manifest contains duplicate nic_id {nic.nic_id!r}"
                        )
                    seen_nics.add(nic.nic_id)
            fabric.validate()
            RankMapper(
                placement,
                mode=fabric.goal_rank_mapping,
                fabric=fabric,
            )
            if self.gpus_per_node is not None:
                _require_int("gpus_per_node", self.gpus_per_node, positive=True)
                if any(len(node.gpus) != self.gpus_per_node for node in fabric.nodes):
                    raise ValueError(
                        "gpus_per_node disagrees with manifest node GPU width"
                    )
            if self.rnics_per_node is not None:
                _require_int("rnics_per_node", self.rnics_per_node, positive=True)
                if any(len(node.nics) != self.rnics_per_node for node in fabric.nodes):
                    raise ValueError(
                        "rnics_per_node disagrees with manifest node NIC width"
                    )
            placement_by_rank = {
                item.global_rank: item for item in placement.ranks
            }
            node_gpu_map: dict[int, tuple[int, int]] = {}
            rnic_id_map: dict[int, str] = {}
            hostname_map: dict[int, str] = {}
            nic_id_map: dict[int, str] = {}
            for node_index, node in enumerate(fabric.nodes):
                local_nic_index = {
                    nic.nic_id: idx for idx, nic in enumerate(node.nics)
                }
                for gpu in node.gpus:
                    rank = gpu.global_rank
                    rp = placement_by_rank[rank]
                    node_gpu_map[rank] = (node_index, rp.local_rank)
                    rnic_id_map[rank] = (
                        f"node-{node_index}:rnic-{local_nic_index[gpu.nic_id]}"
                    )
                    hostname_map[rank] = rp.hostname
                    nic_id_map[rank] = gpu.nic_id
            object.__setattr__(self, "placement_manifest", placement)
            object.__setattr__(self, "fabric_manifest", fabric)
            object.__setattr__(self, "_manifest_node_gpu_map", node_gpu_map)
            object.__setattr__(self, "_manifest_rnic_id_map", rnic_id_map)
            object.__setattr__(self, "_manifest_hostname_map", hostname_map)
            object.__setattr__(self, "_manifest_nic_id_map", nic_id_map)

        for name in ("rnic_rate_bps", "nvlink_rate_bps"):
            _require_int(name, getattr(self, name), positive=True)
        for name in (
            "hbm_rate_bps",
            "launch_service_ps",
            "control_service_ps",
            "nccl_channel_service_ps",
            "completion_delivery_ps",
            "goal_base_tag",
        ):
            _require_int(name, getattr(self, name))
        if self.goal_base_tag > MAX_GOAL_TAG:
            raise ValueError(
                f"goal_base_tag exceeds 32-bit unsigned tag limit {MAX_GOAL_TAG}"
            )
        engines = tuple(self.copy_engines)
        object.__setattr__(self, "copy_engines", engines)
        if any(not isinstance(engine, CopyEngineServiceModel) for engine in engines):
            raise TypeError("copy_engines must contain CopyEngineServiceModel instances")
        engine_ids = [engine.engine_id for engine in engines]
        if len(engine_ids) != len(set(engine_ids)):
            raise ValueError("copy engine IDs must be unique")

    @classmethod
    def from_manifests(
        cls,
        placement_manifest: PlacementManifest,
        fabric_manifest: FabricTopologyManifest,
        *,
        gpus_per_node: int | None = None,
        rnics_per_node: int | None = None,
        rnic_rate_bps: int = DEFAULT_RNIC_RATE_BPS,
        nvlink_rate_bps: int = DEFAULT_NVLINK_RATE_BPS,
        hbm_rate_bps: int = 0,
        launch_service_ps: int = 0,
        control_service_ps: int = 0,
        nccl_channel_service_ps: int = 0,
        completion_delivery_ps: int = 0,
        goal_base_tag: int = DEFAULT_GOAL_BASE_TAG,
        copy_engines: Sequence[CopyEngineServiceModel] = (),
        allow_ring_remainder_chunking: bool = False,
        allow_wide_goal_tags: bool = False,
    ) -> CoarseDeviceProfile:
        """Construct a manifest-resolved profile inferring node widths when uniform."""
        from simllm.placement.manifest import (
            FabricTopologyManifest,
            PlacementManifest,
        )

        if not isinstance(placement_manifest, PlacementManifest):
            raise TypeError("placement_manifest must be a PlacementManifest")
        if not isinstance(fabric_manifest, FabricTopologyManifest):
            raise TypeError("fabric_manifest must be a FabricTopologyManifest")
        resolved_gpus = gpus_per_node
        if resolved_gpus is None and fabric_manifest.nodes:
            gpu_widths = {len(node.gpus) for node in fabric_manifest.nodes}
            if len(gpu_widths) == 1:
                resolved_gpus = next(iter(gpu_widths))
        resolved_rnics = rnics_per_node
        if resolved_rnics is None and fabric_manifest.nodes:
            nic_widths = {len(node.nics) for node in fabric_manifest.nodes}
            if len(nic_widths) == 1:
                resolved_rnics = next(iter(nic_widths))
        return cls(
            gpus_per_node=resolved_gpus,
            rnics_per_node=resolved_rnics,
            rnic_rate_bps=rnic_rate_bps,
            nvlink_rate_bps=nvlink_rate_bps,
            hbm_rate_bps=hbm_rate_bps,
            launch_service_ps=launch_service_ps,
            control_service_ps=control_service_ps,
            nccl_channel_service_ps=nccl_channel_service_ps,
            completion_delivery_ps=completion_delivery_ps,
            goal_base_tag=goal_base_tag,
            copy_engines=tuple(copy_engines),
            placement_manifest=placement_manifest,
            fabric_manifest=fabric_manifest,
            allow_ring_remainder_chunking=allow_ring_remainder_chunking,
            allow_wide_goal_tags=allow_wide_goal_tags,
        )

    @property
    def has_manifests(self) -> bool:
        return self._manifest_node_gpu_map is not None

    @property
    def mapped_ranks(self) -> tuple[int, ...] | None:
        if self._manifest_node_gpu_map is None:
            return None
        return tuple(sorted(self._manifest_node_gpu_map))

    def node_gpu(self, rank: int) -> tuple[int, int]:
        """Return the resolved node and local-GPU affinity for a global rank."""

        _require_int("rank", rank)
        if self._manifest_node_gpu_map is not None:
            resolved = self._manifest_node_gpu_map.get(rank)
            if resolved is None:
                raise ValueError(
                    f"rank {rank} is absent from the configured placement and "
                    "fabric manifests"
                )
            return resolved
        assert self.gpus_per_node is not None
        return divmod(rank, self.gpus_per_node)

    def rnic_id(self, rank: int) -> str:
        _require_int("rank", rank)
        if self._manifest_rnic_id_map is not None:
            resolved = self._manifest_rnic_id_map.get(rank)
            if resolved is None:
                raise ValueError(
                    f"rank {rank} is absent from the configured placement and "
                    "fabric manifests"
                )
            return resolved
        node, gpu = self.node_gpu(rank)
        return f"node-{node}:rnic-{gpu}"

    def manifest_hostname(self, rank: int) -> str:
        """Return the manifest hostname for ``rank`` when manifests are bound."""
        _require_int("rank", rank)
        if self._manifest_hostname_map is None:
            raise ValueError("manifest_hostname requires manifest-backed profile")
        resolved = self._manifest_hostname_map.get(rank)
        if resolved is None:
            raise ValueError(
                f"rank {rank} is absent from the configured placement and "
                "fabric manifests"
            )
        return resolved

    def manifest_nic_id(self, rank: int) -> str:
        """Return the fabric NIC identifier for ``rank`` when manifests are bound."""
        _require_int("rank", rank)
        if self._manifest_nic_id_map is None:
            raise ValueError("manifest_nic_id requires manifest-backed profile")
        resolved = self._manifest_nic_id_map.get(rank)
        if resolved is None:
            raise ValueError(
                f"rank {rank} is absent from the configured placement and "
                "fabric manifests"
            )
        return resolved


@dataclass(frozen=True)
class ArbitrationCandidate:
    """One legal ready candidate at a replaceable policy seam."""

    operation_id: str
    baseline_sequence: int
    eligible_at_ps: int
    class_label: int


@runtime_checkable
class ArbitrationPolicy(Protocol):
    """Select one candidate after mandatory legality and ordering filters."""

    def select(self, candidates: tuple[ArbitrationCandidate, ...]) -> ArbitrationCandidate:
        """Return one member of ``candidates``."""
        ...


@dataclass(frozen=True)
class IdentityArbitrationPolicy:
    """Feature-off policy that ignores class labels and preserves baseline order."""

    def select(self, candidates: tuple[ArbitrationCandidate, ...]) -> ArbitrationCandidate:
        if not candidates:
            raise ValueError("identity arbitration requires at least one candidate")
        return min(candidates, key=lambda item: item.baseline_sequence)


@dataclass(frozen=True)
class StrictPriorityArbitrationPolicy:
    """Class-aware policy that grants the most favored legal candidate first.

    A smaller ``class_label`` is the more favored class, and equal labels fall
    back to the resource's deterministic baseline order.  The policy is a total
    order over any candidate set and holds no state, so repeated grants over a
    shrinking set reproduce that one order exactly.

    ``class_aware=False`` is the explicit identity setting.  It ignores every
    class label and reproduces :class:`IdentityArbitrationPolicy` grant for
    grant, which is what makes a class-label permutation a no-op.
    """

    class_aware: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.class_aware, bool):
            raise TypeError("class_aware must be a bool")

    def select(self, candidates: tuple[ArbitrationCandidate, ...]) -> ArbitrationCandidate:
        if not candidates:
            raise ValueError("strict priority arbitration requires at least one candidate")
        if not self.class_aware:
            return min(candidates, key=lambda item: item.baseline_sequence)
        return min(
            candidates,
            key=lambda item: (item.class_label, item.baseline_sequence),
        )


class WeightedRoundRobinArbitrationPolicy:
    """Class-aware policy that gives each class its weight of grants per round.

    The policy keeps one integer credit per class label and carries it across
    grants, which is what separates a weighted round robin from strict
    priority: a favored class does not starve the others, it only wins more
    often.  One grant is served as follows.

    1. ``present`` is the ascending list of distinct class labels offered.
    2. ``eligible`` is the members of ``present`` with a credit above zero; a
       class seen for the first time starts at its weight.
    3. When ``eligible`` is empty a new round begins: every class in
       ``present`` is refilled to its weight and becomes eligible again.
    4. The winning class is the smallest eligible label, its credit is spent,
       and the grant is the smallest ``baseline_sequence`` inside that class.

    The credit state is scheduling state, not a second authority: it only
    reorders candidates that mandatory legality and ordering filters already
    admitted.  ``class_aware=False`` is the explicit identity setting, which
    ignores labels and credits and reproduces
    :class:`IdentityArbitrationPolicy` grant for grant.
    """

    def __init__(
        self,
        weights: Mapping[int, int] | None = None,
        *,
        default_weight: int = 1,
        class_aware: bool = True,
    ) -> None:
        _require_int("default_weight", default_weight, positive=True)
        if not isinstance(class_aware, bool):
            raise TypeError("class_aware must be a bool")
        resolved: dict[int, int] = {}
        for class_label, weight in dict(weights or {}).items():
            _require_int("class label", class_label)
            _require_int("class weight", weight, positive=True)
            resolved[class_label] = weight
        self._weights = resolved
        self._default_weight = default_weight
        self.class_aware = class_aware
        self._remaining: dict[int, int] = {}

    def weight(self, class_label: int) -> int:
        """Return how many grants per round one class label receives."""

        _require_int("class label", class_label)
        return self._weights.get(class_label, self._default_weight)

    @property
    def remaining_credits(self) -> dict[int, int]:
        """Expose the credit state for audit, never as a second scheduling seam."""

        return dict(self._remaining)

    def clone(self) -> WeightedRoundRobinArbitrationPolicy:
        """Return an isolated credit copy for transactional runtime execution."""

        cloned = WeightedRoundRobinArbitrationPolicy(
            self._weights,
            default_weight=self._default_weight,
            class_aware=self.class_aware,
        )
        cloned._remaining = dict(self._remaining)
        return cloned

    def _adopt_staged(self, staged: WeightedRoundRobinArbitrationPolicy) -> None:
        """Infallibly adopt staged credits in place without breaking caller identity."""

        self._remaining = dict(staged._remaining)

    def select(self, candidates: tuple[ArbitrationCandidate, ...]) -> ArbitrationCandidate:
        if not candidates:
            raise ValueError("weighted round robin requires at least one candidate")
        if not self.class_aware:
            return min(candidates, key=lambda item: item.baseline_sequence)
        present = sorted({item.class_label for item in candidates})
        eligible = [
            class_label
            for class_label in present
            if self._remaining.get(class_label, self.weight(class_label)) > 0
        ]
        if not eligible:
            for class_label in present:
                self._remaining[class_label] = self.weight(class_label)
            eligible = list(present)
        winner = eligible[0]
        self._remaining[winner] = (
            self._remaining.get(winner, self.weight(winner)) - 1
        )
        return min(
            (item for item in candidates if item.class_label == winner),
            key=lambda item: item.baseline_sequence,
        )


@dataclass(frozen=True)
class QueueVisit:
    """One visit using the repository-wide queue timestamp contract."""

    execution_id: str
    operation_id: str
    resource: ResourceReference
    submitted_at_ps: int
    eligible_at_ps: int
    started_at_ps: int
    finished_at_ps: int
    completed_at_ps: int
    service_bytes: int = 0
    subject_object_id: str | None = None
    stage: str | None = None

    def __post_init__(self) -> None:
        _require_text("execution_id", self.execution_id)
        _require_text("operation_id", self.operation_id)
        if not isinstance(self.resource, (ResourceRef, RegisteredDeviceResourceRef)):
            raise TypeError(
                "resource must be a ResourceRef or RegisteredDeviceResourceRef"
            )
        for name in (
            "submitted_at_ps",
            "eligible_at_ps",
            "started_at_ps",
            "finished_at_ps",
            "completed_at_ps",
            "service_bytes",
        ):
            _require_int(name, getattr(self, name))
        if self.subject_object_id is not None:
            _require_text("subject_object_id", self.subject_object_id)
        if self.stage is not None:
            _require_text("stage", self.stage)
        if self.eligible_at_ps < self.submitted_at_ps:
            raise ValueError("queue visit becomes eligible before submission")
        if self.started_at_ps < self.eligible_at_ps:
            raise ValueError("queue visit starts before eligibility")
        if self.finished_at_ps < self.started_at_ps:
            raise ValueError("queue visit finishes before service starts")
        if self.completed_at_ps < self.finished_at_ps:
            raise ValueError("queue visit completes before resource release")

    @property
    def queue_wait_ps(self) -> int:
        return self.started_at_ps - self.eligible_at_ps

    @property
    def service_ps(self) -> int:
        return self.finished_at_ps - self.started_at_ps

    @property
    def visibility_ps(self) -> int:
        return self.completed_at_ps - self.finished_at_ps


@dataclass(frozen=True)
class CriticalPathBreakdown:
    """Selected-path accounting, separate from additive visit work."""

    launch_queue_ps: int
    device_queue_ps: int
    service_ps: int
    completion_delivery_ps: int
    external_dependency_ps: int
    operation_latency_ps: int
    critical_path_queue_ps: int

    def __post_init__(self) -> None:
        for name in (
            "launch_queue_ps",
            "device_queue_ps",
            "service_ps",
            "completion_delivery_ps",
            "external_dependency_ps",
            "operation_latency_ps",
            "critical_path_queue_ps",
        ):
            _require_int(name, getattr(self, name))
        total = (
            self.launch_queue_ps
            + self.device_queue_ps
            + self.service_ps
            + self.completion_delivery_ps
            + self.external_dependency_ps
        )
        if total != self.operation_latency_ps:
            raise ValueError("critical-path breakdown does not conserve operation latency")


@dataclass(frozen=True)
class RuntimeCriticalSegment:
    """One conserved critical-path segment for an operation participant."""

    operation_id: str
    participant_rank: int
    started_at_ps: int
    completed_at_ps: int
    predecessor_operation_id: str | None
    predecessor_participant_rank: int | None
    breakdown: CriticalPathBreakdown
    attribution: LatencyAttribution

    def __post_init__(self) -> None:
        _require_text("operation_id", self.operation_id)
        for name in ("participant_rank", "started_at_ps", "completed_at_ps"):
            _require_int(name, getattr(self, name))
        if self.completed_at_ps < self.started_at_ps:
            raise ValueError("critical segment completes before its causal boundary")
        predecessor_fields = (
            self.predecessor_operation_id,
            self.predecessor_participant_rank,
        )
        if any(value is None for value in predecessor_fields) and any(
            value is not None for value in predecessor_fields
        ):
            raise ValueError("critical segment predecessor identity must be all present")
        if self.predecessor_operation_id is not None:
            _require_text("predecessor_operation_id", self.predecessor_operation_id)
            assert self.predecessor_participant_rank is not None
            _require_int(
                "predecessor_participant_rank",
                self.predecessor_participant_rank,
            )
        if not isinstance(self.breakdown, CriticalPathBreakdown):
            raise TypeError("breakdown must be CriticalPathBreakdown")
        if not isinstance(self.attribution, LatencyAttribution):
            raise TypeError("attribution must be LatencyAttribution")
        latency_ps = self.completed_at_ps - self.started_at_ps
        if self.breakdown.operation_latency_ps != latency_ps:
            raise ValueError("critical segment breakdown does not conserve elapsed time")
        if self.attribution.total_ps != latency_ps:
            raise ValueError("critical segment attribution does not conserve elapsed time")


@dataclass(frozen=True)
class RuntimeOperationRecord:
    """Coarse realized timing for one immutable graph operation.

    The causal predecessor fields retain the exact readiness boundary. The
    critical predecessor is present only when that boundary is the
    predecessor's whole-operation completion and can therefore be added to a
    nonoverlapping critical-path chain.
    """

    operation_id: str
    class_label: int
    submitted_at_ps: int
    eligible_at_ps: int
    completed_at_ps: int
    physical_completed_at_ps: int
    participant_completed_at_ps: tuple[tuple[int, int], ...]
    critical_segments: tuple[RuntimeCriticalSegment, ...]
    breakdown: CriticalPathBreakdown
    attribution: LatencyAttribution
    causal_predecessor_id: str | None
    causal_predecessor_completed_at_ps: int | None
    critical_predecessor_id: str | None
    sum_visit_wait_ps: int


@dataclass(frozen=True)
class SemanticWqeSubmission:
    """Framework-neutral send handed to the selected WQE authority."""

    execution_id: str
    operation_id: str
    source_rank: int
    destination_rank: int
    payload_bytes: int
    goal_tag: int
    extent_index: int
    channel_id: str
    submitted_at_ps: int
    eligible_at_ps: int
    class_label: int = 0
    nccl_command_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("execution_id", "operation_id", "channel_id"):
            _require_text(name, getattr(self, name))
        for name in (
            "source_rank",
            "destination_rank",
            "payload_bytes",
            "goal_tag",
            "extent_index",
            "submitted_at_ps",
            "eligible_at_ps",
        ):
            _require_int(name, getattr(self, name))
        if self.source_rank == self.destination_rank:
            raise ValueError("semantic WQE source and destination must differ")
        if self.eligible_at_ps < self.submitted_at_ps:
            raise ValueError("semantic WQE becomes eligible before submission")
        if self.nccl_command_id is not None:
            _require_text("nccl_command_id", self.nccl_command_id)


@dataclass(frozen=True)
class WqeLifecycleProjection:
    """Loss-checked immutable projection returned by the WQE authority."""

    authority: str
    execution_id: str
    operation_id: str
    wqe_id: str
    native_wqe_id: str
    sq_id: str
    rq_id: str
    cq_id: str
    qp_id: str
    rnic_id: str
    source_rank: int
    destination_rank: int
    payload_bytes: int
    goal_tag: int
    extent_index: int
    sq_post_sequence: int
    cq_post_sequence: int
    submitted_at_ps: int
    eligible_at_ps: int
    started_at_ps: int
    finished_at_ps: int
    completed_at_ps: int
    channel_id: str
    nccl_command_id: str | None = None
    doorbell_started_at_ps: int | None = None
    doorbell_completed_at_ps: int | None = None
    network_eligible_at_ps: int | None = None
    network_started_at_ps: int | None = None
    network_finished_at_ps: int | None = None
    network_accepted_at_ps: int | None = None
    first_packet_at_ps: int | None = None
    last_packet_at_ps: int | None = None
    packet_tx_started_at_ps: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "authority",
            "execution_id",
            "operation_id",
            "wqe_id",
            "native_wqe_id",
            "sq_id",
            "rq_id",
            "cq_id",
            "qp_id",
            "rnic_id",
            "channel_id",
        ):
            _require_text(name, getattr(self, name))
        for name in (
            "source_rank",
            "destination_rank",
            "payload_bytes",
            "goal_tag",
            "extent_index",
            "sq_post_sequence",
            "cq_post_sequence",
            "submitted_at_ps",
            "eligible_at_ps",
            "started_at_ps",
            "finished_at_ps",
            "completed_at_ps",
        ):
            _require_int(name, getattr(self, name))
        if self.sq_post_sequence <= 0 or self.cq_post_sequence <= 0:
            raise ValueError("WQE queue sequences must be positive")
        if self.eligible_at_ps < self.submitted_at_ps:
            raise ValueError("WQE becomes eligible before submission")
        if self.started_at_ps < self.eligible_at_ps:
            raise ValueError("WQE starts before eligibility")
        if self.finished_at_ps < self.started_at_ps:
            raise ValueError("WQE finishes before start")
        if self.completed_at_ps < self.finished_at_ps:
            raise ValueError("WQE completion precedes resource release")
        if self.nccl_command_id is not None:
            _require_text("nccl_command_id", self.nccl_command_id)
        native_stages = (
            self.doorbell_started_at_ps,
            self.doorbell_completed_at_ps,
            self.network_eligible_at_ps,
            self.network_started_at_ps,
            self.network_finished_at_ps,
        )
        if any(value is not None for value in native_stages):
            if any(value is None for value in native_stages):
                raise ValueError("native WQE stage timestamps must be all present")
            for name, value in zip(
                (
                    "doorbell_started_at_ps",
                    "doorbell_completed_at_ps",
                    "network_eligible_at_ps",
                    "network_started_at_ps",
                    "network_finished_at_ps",
                ),
                native_stages,
                strict=True,
            ):
                _require_int(name, value)
            assert self.doorbell_started_at_ps is not None
            assert self.doorbell_completed_at_ps is not None
            assert self.network_eligible_at_ps is not None
            assert self.network_started_at_ps is not None
            assert self.network_finished_at_ps is not None
            if not (
                self.submitted_at_ps
                <= self.doorbell_started_at_ps
                <= self.doorbell_completed_at_ps
                <= self.network_eligible_at_ps
                <= self.network_started_at_ps
                <= self.network_finished_at_ps
                <= self.completed_at_ps
            ):
                raise ValueError("native WQE stage timestamps are not monotonic")
            if (
                self.started_at_ps != self.network_started_at_ps
                or self.finished_at_ps != self.network_finished_at_ps
            ):
                raise ValueError(
                    "WQE start and finish must project the native network stage"
                )
        packet_fields = (
            self.network_accepted_at_ps,
            self.first_packet_at_ps,
            self.last_packet_at_ps,
        )
        if any(value is not None for value in packet_fields) or bool(
            self.packet_tx_started_at_ps
        ):
            if not all(value is not None for value in packet_fields) or not isinstance(
                self.packet_tx_started_at_ps, tuple
            ) or not self.packet_tx_started_at_ps:
                raise ValueError("WQE packet timeline must be all present")
            if any(
                not isinstance(value, int) or isinstance(value, bool)
                for value in self.packet_tx_started_at_ps
            ):
                raise TypeError("WQE packet TX starts must be integers")
            accepted = self.network_accepted_at_ps
            first = self.first_packet_at_ps
            last = self.last_packet_at_ps
            assert accepted is not None
            assert first is not None
            assert last is not None
            if tuple(sorted(self.packet_tx_started_at_ps)) != self.packet_tx_started_at_ps:
                raise ValueError("WQE packet TX starts must be monotonic")
            if (
                first != min(self.packet_tx_started_at_ps)
                or last != max(self.packet_tx_started_at_ps)
            ):
                raise ValueError("WQE packet timeline must derive from TX starts")
            if (
                self.network_eligible_at_ps is None
                or self.network_started_at_ps is None
                or self.network_finished_at_ps is None
                or not (
                    self.network_eligible_at_ps
                    <= accepted
                    <= first
                    <= last
                    <= self.network_finished_at_ps
                )
                or self.network_started_at_ps != first
            ):
                raise ValueError("WQE packet timeline is not monotonic")


@dataclass(frozen=True, kw_only=True)
class ReceiverIngressWqeProjection(WqeLifecycleProjection):
    """One coarse joint reservation, with its source admission boundary."""

    source_ready_at_ps: int
    destination_rnic_id: str

    def __post_init__(self) -> None:
        super().__post_init__()
        _require_int("source_ready_at_ps", self.source_ready_at_ps)
        _require_text("destination_rnic_id", self.destination_rnic_id)
        if not self.eligible_at_ps <= self.source_ready_at_ps <= self.started_at_ps:
            raise ValueError("source readiness must lie between eligibility and grant")
        if self.doorbell_started_at_ps is not None:
            raise ValueError("coarse receiver ingress cannot own a native WQE")


@dataclass(frozen=True)
class WqePortReservation:
    """Read-only endpoint occupancy projected from an authoritative WQE."""

    wqe_id: str
    rnic_id: str
    started_at_ps: int
    finished_at_ps: int
    service_bytes: int


@runtime_checkable
class NativeRnicTransaction(Protocol):
    """Isolated native submission plan with an atomic prepare/commit boundary."""

    @property
    def authority_name(self) -> str:
        """Return the sole session authority represented by this transaction."""
        ...

    @property
    def random_draw_count(self) -> int:
        """Return random draws consumed by this staged transaction."""
        ...

    def submit(self, submission: SemanticWqeSubmission) -> WqeLifecycleProjection:
        """Stage and project one semantic WQE without mutating the session."""
        ...

    def prepare(self) -> None:
        """Validate that the subsequent atomic commit cannot fail."""
        ...

    def commit(self) -> None:
        """Atomically install every staged WQE in the sole native session."""
        ...

    def abort(self) -> None:
        """Discard staged state without changing the sole native session."""
        ...


@runtime_checkable
class NativeRnicSession(Protocol):
    """Structural session seam used by the HTSIM-9 composed native RNIC."""

    @property
    def authority_name(self) -> str:
        """Return the native authority identifier recorded in run evidence."""
        ...

    def begin_transaction(self) -> NativeRnicTransaction:
        """Return isolated state whose prepared commit is atomic and infallible."""
        ...


class AtlahsWqeLedger:
    """Timing-neutral bypass authority for SQ, RQ, CQ, QP, and WQE state."""

    authority_name = "AtlahsWqeLedger"

    def __init__(
        self,
        profile: CoarseDeviceProfile,
        *,
        receiver_ingress: bool = False,
        _available_at_ps: Mapping[str, int] | None = None,
        _receiver_available_at_ps: Mapping[str, int] | None = None,
        _sq_sequences: Mapping[str, int] | None = None,
        _cq_sequences: Mapping[str, int] | None = None,
        _records: Sequence[WqeLifecycleProjection] = (),
    ) -> None:
        if not isinstance(profile, CoarseDeviceProfile):
            raise TypeError("profile must be a CoarseDeviceProfile")
        if type(receiver_ingress) is not bool:
            raise TypeError("receiver_ingress must be a bool")
        self.profile = profile
        self.receiver_ingress = receiver_ingress
        self._available_at_ps = dict(_available_at_ps or {})
        self._receiver_available_at_ps = dict(_receiver_available_at_ps or {})
        self._sq_sequences = dict(_sq_sequences or {})
        self._cq_sequences = dict(_cq_sequences or {})
        self._records = list(_records)

    def clone(self) -> AtlahsWqeLedger:
        """Return an isolated authority copy for transactional execution."""

        return AtlahsWqeLedger(
            self.profile,
            receiver_ingress=self.receiver_ingress,
            _available_at_ps=self._available_at_ps,
            _receiver_available_at_ps=self._receiver_available_at_ps,
            _sq_sequences=self._sq_sequences,
            _cq_sequences=self._cq_sequences,
            _records=self._records,
        )

    @property
    def records(self) -> tuple[WqeLifecycleProjection, ...]:
        return tuple(self._records)

    @property
    def source_port_reservations(self) -> tuple[WqePortReservation, ...]:
        return tuple(
            WqePortReservation(
                row.wqe_id,
                row.rnic_id,
                row.started_at_ps,
                row.finished_at_ps,
                row.payload_bytes,
            )
            for row in self._records
        )

    @property
    def receiver_port_reservations(self) -> tuple[WqePortReservation, ...]:
        return tuple(
            WqePortReservation(
                row.wqe_id,
                row.destination_rnic_id,
                row.started_at_ps,
                row.finished_at_ps,
                row.payload_bytes,
            )
            for row in self._records
            if isinstance(row, ReceiverIngressWqeProjection)
        )

    @staticmethod
    def _byte_ledger(
        reservations: tuple[WqePortReservation, ...],
    ) -> tuple[tuple[str, int], ...]:
        totals: dict[str, int] = defaultdict(int)
        for reservation in reservations:
            totals[reservation.rnic_id] += reservation.service_bytes
        return tuple(sorted(totals.items()))

    @property
    def source_byte_ledger(self) -> tuple[tuple[str, int], ...]:
        return self._byte_ledger(self.source_port_reservations)

    @property
    def receiver_byte_ledger(self) -> tuple[tuple[str, int], ...]:
        return self._byte_ledger(self.receiver_port_reservations)

    @property
    def random_draw_count(self) -> int:
        return 0

    def submit(self, submission: SemanticWqeSubmission) -> WqeLifecycleProjection:
        if not isinstance(submission, SemanticWqeSubmission):
            raise TypeError("submission must be a SemanticWqeSubmission")
        source_node, source_gpu = self.profile.node_gpu(submission.source_rank)
        destination_node, destination_gpu = self.profile.node_gpu(
            submission.destination_rank
        )
        ingress_active = self.receiver_ingress and source_node != destination_node
        rnic_id = self.profile.rnic_id(submission.source_rank)
        sq_id = f"atlahs:node-{source_node}:gpu-{source_gpu}:sq"
        rq_id = f"atlahs:node-{destination_node}:gpu-{destination_gpu}:rq"
        cq_id = f"atlahs:node-{source_node}:gpu-{source_gpu}:cq"
        qp_id = f"atlahs:node-{source_node}:gpu-{source_gpu}:qp"
        sq_sequence = self._sq_sequences.get(sq_id, 0) + 1
        cq_sequence = self._cq_sequences.get(cq_id, 0) + 1
        source_ready_at_ps = max(
            submission.eligible_at_ps,
            self._available_at_ps.get(rnic_id, 0),
        )
        destination_rnic_id = self.profile.rnic_id(submission.destination_rank)
        started_at_ps = source_ready_at_ps
        if ingress_active:
            started_at_ps = max(
                started_at_ps,
                self._receiver_available_at_ps.get(destination_rnic_id, 0),
            )
        finished_at_ps = started_at_ps + serialization_ps(
            submission.payload_bytes,
            self.profile.rnic_rate_bps,
        )
        completed_at_ps = finished_at_ps + self.profile.completion_delivery_ps
        wqe_id = (
            "atlahs-wqe:"
            f"{_escape_id(submission.execution_id)}:"
            f"{_escape_id(submission.operation_id)}:"
            f"{submission.extent_index}"
        )
        projection_type = ReceiverIngressWqeProjection if ingress_active else WqeLifecycleProjection
        ingress_metadata = (
            {"source_ready_at_ps": source_ready_at_ps, "destination_rnic_id": destination_rnic_id}
            if ingress_active
            else {}
        )
        record = projection_type(
            authority=self.authority_name,
            execution_id=submission.execution_id,
            operation_id=submission.operation_id,
            wqe_id=wqe_id,
            native_wqe_id=f"{qp_id}:post-{sq_sequence}",
            sq_id=sq_id,
            rq_id=rq_id,
            cq_id=cq_id,
            qp_id=qp_id,
            rnic_id=rnic_id,
            source_rank=submission.source_rank,
            destination_rank=submission.destination_rank,
            payload_bytes=submission.payload_bytes,
            goal_tag=submission.goal_tag,
            extent_index=submission.extent_index,
            sq_post_sequence=sq_sequence,
            cq_post_sequence=cq_sequence,
            submitted_at_ps=submission.submitted_at_ps,
            eligible_at_ps=submission.eligible_at_ps,
            started_at_ps=started_at_ps,
            finished_at_ps=finished_at_ps,
            completed_at_ps=completed_at_ps,
            channel_id=submission.channel_id,
            nccl_command_id=submission.nccl_command_id,
            **ingress_metadata,
        )
        self._available_at_ps[rnic_id] = finished_at_ps
        if ingress_active:
            self._receiver_available_at_ps[destination_rnic_id] = finished_at_ps
        self._sq_sequences[sq_id] = sq_sequence
        self._cq_sequences[cq_id] = cq_sequence
        self._records.append(record)
        return record


@dataclass(frozen=True)
class RuntimeReport:
    """Diagnostics from the last execution, with reductions kept distinct."""

    execution_id: str
    authority: str
    operations: tuple[RuntimeOperationRecord, ...]
    visits: tuple[QueueVisit, ...]
    wqes: tuple[WqeLifecycleProjection, ...]
    sum_visit_wait_ps: int
    critical_path_queue_ps: int
    realized_critical_path_operation_ids: tuple[str, ...]
    realized_critical_path_segments: tuple[tuple[str, int], ...]
    class_service_bytes: tuple[tuple[int, int], ...]
    random_draw_count: int


@dataclass
class _RuntimeState:
    host_available: dict[int, int] = field(default_factory=dict)
    gpu_available: dict[int, int] = field(default_factory=dict)
    hbm_available: dict[int, int] = field(default_factory=dict)
    copy_available: dict[tuple[int, str], int] = field(default_factory=dict)
    control_available: dict[int, int] = field(default_factory=dict)
    nccl_available: dict[tuple[int, str], int] = field(default_factory=dict)
    nvlink_available: dict[int, int] = field(default_factory=dict)
    device_snapshots: dict[int, DeviceServiceSnapshot] = field(default_factory=dict)
    execution_ids: set[str] = field(default_factory=set)

    def clone(self) -> _RuntimeState:
        return _RuntimeState(
            host_available=dict(self.host_available),
            gpu_available=dict(self.gpu_available),
            hbm_available=dict(self.hbm_available),
            copy_available=dict(self.copy_available),
            control_available=dict(self.control_available),
            nccl_available=dict(self.nccl_available),
            nvlink_available=dict(self.nvlink_available),
            device_snapshots=dict(self.device_snapshots),
            execution_ids=set(self.execution_ids),
        )


@dataclass
class _ScheduledOperation:
    operation: ExecutionOperation
    logical_completed_at_ps: int
    physical_completed_at_ps: int
    participant_completed_at_ps: dict[int, int]
    participant_paths: dict[int, list[QueueVisit]]
    participant_causal_witnesses: dict[int, _CausalWitness | None]
    visits: list[QueueVisit]
    logical_paths: list[list[QueueVisit]]
    eligible_at_ps: int
    critical_predecessor_id: str | None
    critical_predecessor_completed_at_ps: int | None = None
    nccl_command_id: str | None = None
    wqes: list[WqeLifecycleProjection] = field(default_factory=list)


@dataclass
class _InFlightIncrementalOp:
    operation: ExecutionOperation
    rank: int
    eligible_at_ps: int
    causal_witness: _CausalWitness | None
    launch: QueueVisit
    release_mode: ServiceReleaseMode
    facts: list[ServiceFact] = field(default_factory=list)
    work_finished_at_ps: int | None = None


@dataclass(frozen=True)
class _CausalWitness:
    predecessor_id: str
    participant_rank: int
    completed_at_ps: int


_ReadyOperation = tuple[
    dict[int, int],
    dict[int, _CausalWitness | None],
    int,
]


def _select_causal_witness(
    *candidates: tuple[int, _CausalWitness | None],
) -> _CausalWitness | None:
    if not candidates:
        raise ValueError("causal-witness selection requires at least one candidate")
    return max(
        candidates,
        key=lambda candidate: (
            candidate[0],
            candidate[1] is not None,
            -1 if candidate[1] is None else candidate[1].completed_at_ps,
            "" if candidate[1] is None else candidate[1].predecessor_id,
            -1 if candidate[1] is None else candidate[1].participant_rank,
        ),
    )[1]


def _completion_causal_witness(
    completed_at_ps: Mapping[int, int],
    causal_witnesses: Mapping[int, _CausalWitness | None],
) -> _CausalWitness | None:
    if completed_at_ps.keys() != causal_witnesses.keys():
        raise AssertionError("participant completion and causal-witness ranks differ")
    return _select_causal_witness(
        *(
            (completed, causal_witnesses[rank])
            for rank, completed in completed_at_ps.items()
        )
    )


def _logical_completion_participant_rank(outcome: _ScheduledOperation) -> int:
    ranks = tuple(
        rank
        for rank, completed_at_ps in outcome.participant_completed_at_ps.items()
        if completed_at_ps == outcome.logical_completed_at_ps
    )
    if not ranks:
        raise AssertionError("logical completion has no participant segment")
    return max(ranks)


def _logical_path_index(paths: Sequence[Sequence[QueueVisit]]) -> int:
    if not paths or any(not path for path in paths):
        raise ValueError("logical-path selection requires nonempty paths")
    return max(
        range(len(paths)),
        key=lambda index: (
            paths[index][-1].completed_at_ps,
            paths[index][-1].resource.resource_id,
        ),
    )


@dataclass(frozen=True)
class _SemanticSendSchedule:
    visits: tuple[QueueVisit, ...]
    projection: WqeLifecycleProjection | None

    @property
    def completed_at_ps(self) -> int:
        if not self.visits:
            raise RuntimeError("semantic send produced no resource visit")
        return self.visits[-1].completed_at_ps


_DEVICE_ENDPOINT_RE = re.compile(r"^(?:gpu|cuda|rank):(\d+)(?::|$)", re.IGNORECASE)


def _is_host_memory(value: str) -> bool:
    lowered = value.strip().lower()
    return lowered == "host" or lowered.startswith("host:")


def _dma_endpoint(value: str, local_rank: int) -> tuple[str, int | None]:
    lowered = value.strip().lower()
    if _is_host_memory(lowered):
        return "host", None
    match = _DEVICE_ENDPOINT_RE.match(lowered)
    if match is not None:
        return "device", int(match.group(1))
    if lowered in {"device", "hbm", "local", "local:hbm"}:
        return "device", local_rank
    raise ValueError(
        f"DMA endpoint {value!r} must identify host or a gpu/cuda/rank endpoint"
    )


def _dma_endpoints(
    work: DmaWork,
    local_rank: int,
) -> tuple[tuple[str, int | None], tuple[str, int | None]]:
    return (
        _dma_endpoint(work.source, local_rank),
        _dma_endpoint(work.destination, local_rank),
    )


def _dma_direction(work: DmaWork, local_rank: int) -> CopyDirection:
    from simllm.compute import CopyDirection

    (source_kind, source_rank), (destination_kind, destination_rank) = _dma_endpoints(
        work,
        local_rank,
    )
    if source_kind == "host" and destination_kind == "device":
        return CopyDirection.HOST_TO_DEVICE
    if source_kind == "device" and destination_kind == "host":
        return CopyDirection.DEVICE_TO_HOST
    if source_kind == destination_kind == "device":
        if source_rank == destination_rank:
            return CopyDirection.DEVICE_TO_DEVICE
        return CopyDirection.PEER_TO_PEER
    raise ValueError("DMA host-to-host descriptors are outside the device runtime")


def ring_shard_bytes(
    payload_bytes: int,
    world_size: int,
    source_index: int,
    round_index: int,
) -> int:
    """Return exact byte count sent by ``source_index`` in ring round ``round_index``."""

    _require_int("payload_bytes", payload_bytes)
    _require_int("world_size", world_size, positive=True)
    _require_int("source_index", source_index)
    _require_int("round_index", round_index)
    if world_size < 2 or payload_bytes == 0:
        return 0
    quotient, remainder = divmod(payload_bytes, world_size)
    shard = (source_index - round_index) % world_size
    return quotient + (1 if shard < remainder else 0)


#: how often a ring collective of W ranks goes around, W - 1 rounds each time
RING_PASSES = {"all-reduce": 2, "all-gather": 1, "reduce-scatter": 1, "broadcast": 1}


def collective_goal_tags(
    graph: ExecutionGraph,
    *,
    base_tag: int = DEFAULT_GOAL_BASE_TAG,
    allow_wide_goal_tags: bool = False,
) -> dict[str, tuple[int, ...]]:
    """Return collective tags matching the frozen serial GOAL allocation."""

    validate_execution_graph(graph)
    _require_int("base_tag", base_tag)
    if type(allow_wide_goal_tags) is not bool:
        raise TypeError("allow_wide_goal_tags must be a bool")
    if base_tag > MAX_GOAL_TAG:
        raise ValueError(
            f"base_tag exceeds 32-bit unsigned tag limit {MAX_GOAL_TAG}"
        )
    if graph.collective_plans:
        result = {
            plan.operation_id: tuple(round_.tag for round_ in plan.rounds)
            for plan in graph.collective_plans
        }
        allocated_tags = tuple(tag for tags in result.values() for tag in tags)
        if allocated_tags and max(allocated_tags) > MAX_GOAL_TAG:
            raise ValueError(
                f"collective plan tags exceed 32-bit unsigned tag limit {MAX_GOAL_TAG}"
            )
        collective_tag_limit = base_tag + CONTROL_GOAL_TAG_OFFSET
        if (
            not allow_wide_goal_tags
            and allocated_tags
            and max(allocated_tags) >= collective_tag_limit
        ):
            raise ValueError(
                "collective plan tags overlap the control-tag range reserved "
                f"at base + {CONTROL_GOAL_TAG_OFFSET}"
            )
        return result
    next_ring_tag = base_tag
    result: dict[str, tuple[int, ...]] = {}
    pairwise: list[ExecutionOperation] = []
    for operation in graph.operations:
        work = operation.work
        if not isinstance(work, CollectiveWork):
            continue
        if work.collective in RING_PASSES and work.algorithm_hint == "ring":
            width = len(work.groups[0])
            rounds = (
                1
                if width < 2 or work.payload_bytes == 0
                else RING_PASSES[work.collective] * (width - 1)
            )
            result[operation.operation_id] = tuple(
                range(next_ring_tag, next_ring_tag + rounds)
            )
            next_ring_tag += rounds
        elif work.collective in ("send", "recv") and work.algorithm_hint == "p2p":
            if len(work.ranks) not in (1, 2):
                raise ValueError(
                    f"p2p {work.collective} requires one or two participant ranks"
                )
            result[operation.operation_id] = (next_ring_tag,)
            next_ring_tag += 1
        elif work.collective == "all-to-allv" and work.algorithm_hint == "pairwise":
            pairwise.append(operation)
        else:
            raise ValueError(
                f"unsupported collective {work.collective!r} with algorithm "
                f"{work.algorithm_hint!r}"
            )
    for offset, operation in enumerate(pairwise):
        result[operation.operation_id] = (next_ring_tag + offset,)
    allocated_tags = tuple(tag for tags in result.values() for tag in tags)
    if allocated_tags and max(allocated_tags) > MAX_GOAL_TAG:
        raise ValueError(
            f"collective GOAL tags exceed 32-bit unsigned tag limit {MAX_GOAL_TAG}"
        )
    collective_tag_limit = base_tag + CONTROL_GOAL_TAG_OFFSET
    if (
        not allow_wide_goal_tags
        and allocated_tags
        and max(allocated_tags) >= collective_tag_limit
    ):
        raise ValueError(
            "collective GOAL tags overlap the control-tag range reserved at "
            f"base + {CONTROL_GOAL_TAG_OFFSET}"
        )
    return result


def _control_send_count(operation: ExecutionOperation) -> int:
    """Return how many sends of an operation take their GOAL tag from its control block."""

    work = operation.work
    if isinstance(work, ControlWork):
        return len(work.destination_ranks)
    if isinstance(work, KvCacheWork):
        return int(work.action is KvCacheAction.TRANSFER and work.byte_count > 0)
    return 0


def control_goal_tag_bases(
    graph: ExecutionGraph,
    *,
    base_tag: int = DEFAULT_GOAL_BASE_TAG,
    collective_tags: Mapping[str, tuple[int, ...]] | None = None,
    allow_wide_goal_tags: bool = False,
) -> tuple[int, ...]:
    """Return per-operation control GOAL tag base offsets without tag collision.

    A KV transfer to another GPU takes its one tag from the same block.
    """

    validate_execution_graph(graph)
    _require_int("base_tag", base_tag)
    if type(allow_wide_goal_tags) is not bool:
        raise TypeError("allow_wide_goal_tags must be a bool")
    resolved_collective = (
        collective_goal_tags(
            graph,
            base_tag=base_tag,
            allow_wide_goal_tags=allow_wide_goal_tags,
        )
        if collective_tags is None
        else collective_tags
    )
    allocated_collective = tuple(
        tag for tags in resolved_collective.values() for tag in tags
    )
    if not allow_wide_goal_tags:
        region_start = base_tag + CONTROL_GOAL_TAG_OFFSET
        bases: list[int] = []
        for index, operation in enumerate(graph.operations):
            op_base = region_start + index * CONTROL_GOAL_TAG_STRIDE
            send_count = _control_send_count(operation)
            if send_count > CONTROL_GOAL_TAG_STRIDE:
                raise ValueError(
                    "control work supports at most 1024 destinations per "
                    "reserved GOAL-tag block; CORE-16 owns wider allocation"
                )
            if send_count > 0 and op_base + send_count - 1 > MAX_GOAL_TAG:
                raise ValueError(
                    f"control GOAL tags exceed 32-bit unsigned tag limit {MAX_GOAL_TAG}"
                )
            bases.append(op_base)
        return tuple(bases)

    max_collective = max(allocated_collective, default=-1)
    cursor = max(base_tag + CONTROL_GOAL_TAG_OFFSET, max_collective + 1)
    bases = []
    for operation in graph.operations:
        bases.append(cursor)
        send_count = _control_send_count(operation)
        if send_count > 0 and cursor + send_count - 1 > MAX_GOAL_TAG:
            raise ValueError(
                f"control GOAL tags exceed 32-bit unsigned tag limit {MAX_GOAL_TAG}"
            )
        cursor += max(CONTROL_GOAL_TAG_STRIDE, send_count)
    return tuple(bases)


def critical_path_attribution_for_visits(
    operation: ExecutionOperation,
    path: Sequence[QueueVisit],
    segment_start_ps: int,
    operation_completed_at_ps: int,
) -> LatencyAttribution:
    """Attribute one critical-path visit sequence across closed LatencyOwner fields."""

    values = {
        "queue_ps": 0,
        "kv_ps": 0,
        "kernel_ps": 0,
        "dma_ps": 0,
        "collective_ps": 0,
        "nic_ps": 0,
        "control_ps": 0,
    }
    cursor_ps = segment_start_ps
    for visit in path:
        values["queue_ps"] += max(0, visit.eligible_at_ps - cursor_ps)
        values["queue_ps"] += max(
            0,
            visit.started_at_ps - max(visit.eligible_at_ps, cursor_ps),
        )
        if isinstance(visit.resource, RegisteredDeviceResourceRef):
            field_name = visit.resource.latency_owner.value
        else:
            field_name = CoarseDeviceRuntime._attribution_field(
                operation, visit.resource.kind
            )
        values[field_name] += max(
            0,
            visit.finished_at_ps - max(visit.started_at_ps, cursor_ps),
        )
        values[field_name] += max(
            0,
            visit.completed_at_ps - max(visit.finished_at_ps, cursor_ps),
        )
        cursor_ps = max(cursor_ps, visit.completed_at_ps)
    values["queue_ps"] += max(0, operation_completed_at_ps - cursor_ps)
    return LatencyAttribution(**values)


class CoarseDeviceRuntime:
    """Execute graphs on the fixed eight-GPU coarse resource profile."""

    def __init__(
        self,
        profile: CoarseDeviceProfile | None = None,
        *,
        authority_mode: RnicAuthorityMode = RnicAuthorityMode.BYPASS,
        native_session: NativeRnicSession | None = None,
        arbitration_policy: ArbitrationPolicy | None = None,
        kernel_services: Mapping[int, SmSchedulerModel] | None = None,
        kernel_launches: Mapping[str, KernelLaunch] | None = None,
        batch_kernel_services: Mapping[int, BatchKernelService] | None = None,
        incremental_device_services: Mapping[int, IncrementalDeviceService] | None = None,
        device_instance_ids: Mapping[int, str] | None = None,
        resolved_operation_bindings: object | None = None,
        release_modes_by_operation: Mapping[str, ServiceReleaseMode] | None = None,
        external_release_frontiers_ps: Mapping[str, int] | None = None,
        adoption_observer: Callable[[str], None] | None = None,
        kv_pools: Iterable[KvPoolSpec] | None = None,
        precision: PrecisionConfig | None = None,
        receiver_ingress: bool = False,
        serial_compute: bool = False,
    ) -> None:
        from simllm.compute import KernelLaunch, SmSchedulerModel

        self.profile = profile or CoarseDeviceProfile()
        if not isinstance(self.profile, CoarseDeviceProfile):
            raise TypeError("profile must be a CoarseDeviceProfile")
        if not isinstance(authority_mode, RnicAuthorityMode):
            raise TypeError("authority_mode must be a RnicAuthorityMode")
        if type(receiver_ingress) is not bool:
            raise TypeError("receiver_ingress must be a bool")
        if receiver_ingress and authority_mode is not RnicAuthorityMode.BYPASS:
            raise ValueError("receiver_ingress requires the coarse bypass authority")
        self.receiver_ingress = receiver_ingress
        if type(serial_compute) is not bool:
            raise TypeError("serial_compute must be a bool")
        self.serial_compute = serial_compute
        #: explicit run-wide fidelity surface, or None when none was supplied
        self.precision = precision
        #: the one seam this runtime selects; an explicit disagreement is
        #: refused here, before either WQE authority is constructed
        self.selected_precision_levels = check_precision_selection(
            precision,
            rnic_hardware=rnic_hardware_level_for_authority_mode(authority_mode),
            selection_source="CoarseDeviceRuntime",
        )
        if arbitration_policy is not None and not isinstance(
            arbitration_policy,
            ArbitrationPolicy,
        ):
            raise TypeError("arbitration_policy must implement ArbitrationPolicy")
        self.authority_mode = authority_mode
        self.arbitration_policy = arbitration_policy
        self.kernel_services = dict(kernel_services or {})
        self.kernel_launches = dict(kernel_launches or {})
        for rank, service in self.kernel_services.items():
            _require_int("kernel service rank", rank)
            if not isinstance(service, SmSchedulerModel):
                raise TypeError("kernel_services values must be SmSchedulerModel instances")
        for key, launch in self.kernel_launches.items():
            _require_text("kernel launch key", key)
            if not isinstance(launch, KernelLaunch):
                raise TypeError("kernel_launches values must be KernelLaunch records")
        self.batch_kernel_services: dict[int, BatchKernelService] = {}
        self.incremental_device_services: dict[int, IncrementalDeviceService] = {}
        self.device_instance_ids: dict[int, str] = {}
        self.resolved_operation_bindings = resolved_operation_bindings
        if adoption_observer is not None and not callable(adoption_observer):
            raise TypeError("adoption_observer must be callable or None")
        self.adoption_observer = adoption_observer
        self.release_modes_by_operation: dict[str, ServiceReleaseMode] = dict(
            release_modes_by_operation or {}
        )
        self.external_release_frontiers_ps: dict[str, int] = dict(
            external_release_frontiers_ps or {}
        )
        for op_id, frontier_ps in self.external_release_frontiers_ps.items():
            _require_text("external release frontier operation_id", op_id)
            _require_int("external release frontier timestamp", frontier_ps)

        if authority_mode is RnicAuthorityMode.BYPASS:
            if native_session is not None:
                raise ValueError("bypass mode cannot also supply a native RNIC session")
            self._bypass_ledger: AtlahsWqeLedger | None = AtlahsWqeLedger(
                self.profile,
                receiver_ingress=receiver_ingress,
            )
            self._native_session = None
        else:
            if native_session is None:
                raise ValueError("structural mode requires a native RNIC session")
            if not isinstance(native_session, NativeRnicSession):
                raise TypeError("native_session does not implement NativeRnicSession")
            self._bypass_ledger = None
            self._native_session = native_session
        #: sole mutable KV lifecycle authority, or None when no pool is declared
        self._kv_ledger = None if kv_pools is None else KvLifecycleLedger(kv_pools)
        #: accounting validated by the current preflight, adopted only on success
        self._pending_kv: _PendingKvAccounting | None = None
        self._state = _RuntimeState()
        self.last_report: RuntimeReport | None = None
        self.last_batch_service_results: tuple[BatchKernelServiceResult, ...] = ()
        self.last_incremental_accountings: dict[int, DeviceAccounting] = {}
        self.last_incremental_events: dict[int, tuple[DeviceServiceEvent, ...]] = {}
        self.last_adoption_trace: tuple[str, ...] = ()
        self._selected_critical_visits: dict[tuple[str, int], tuple[QueueVisit, ...]] = {}
        #: read-only projection of the KV authority after the last execution
        self.last_kv_report: KvAccountingReport | None = None
        if batch_kernel_services is not None or (
            device_instance_ids is not None and incremental_device_services is None
        ):
            self.bind_batch_kernel_services(
                batch_kernel_services or {},
                device_instance_ids=device_instance_ids,
            )
        if incremental_device_services is not None:
            self.bind_incremental_device_services(
                incremental_device_services,
                device_instance_ids=device_instance_ids,
            )

    def bind_batch_kernel_services(
        self,
        batch_kernel_services: Mapping[int, BatchKernelService],
        *,
        device_instance_ids: Mapping[int, str] | None = None,
    ) -> None:
        """Bind per-rank BatchKernelService engines before step execution."""

        from simllm.compute.batch_service import BatchKernelService

        if self._state.execution_ids:
            raise RuntimeError(
                "cannot bind batch_kernel_services after graph execution"
            )
        services = dict(batch_kernel_services)
        instance_map = dict(device_instance_ids or {})
        for rank, instance_id in instance_map.items():
            _require_int("device instance rank", rank)
            _require_text("device instance ID", instance_id)
            self.profile.node_gpu(rank)
        snapshots: dict[int, DeviceServiceSnapshot] = {}
        for rank, service in services.items():
            _require_int("batch kernel service rank", rank)
            if not isinstance(service, BatchKernelService):
                raise TypeError(
                    "batch_kernel_services values must be BatchKernelService instances"
                )
            if rank in self.kernel_services:
                raise ValueError(
                    f"rank {rank} cannot bind both SmSchedulerModel and BatchKernelService"
                )
            if rank in self.incremental_device_services:
                raise ValueError(
                    f"rank {rank} cannot bind both IncrementalDeviceService and BatchKernelService"
                )
            node, gpu = self.profile.node_gpu(rank)
            instance_id = instance_map.get(rank, f"node-{node}:gpu-{gpu}")
            instance_map[rank] = instance_id
            snapshots[rank] = service.initial_snapshot(instance_id)
        self.batch_kernel_services = services
        merged_instances = dict(self.device_instance_ids)
        merged_instances.update(instance_map)
        self.device_instance_ids = merged_instances
        merged_snaps = dict(self._state.device_snapshots)
        merged_snaps.update(snapshots)
        self._state.device_snapshots = merged_snaps

    def bind_incremental_device_services(
        self,
        incremental_device_services: Mapping[int, IncrementalDeviceService],
        *,
        device_instance_ids: Mapping[int, str] | None = None,
    ) -> None:
        """Bind per-rank IncrementalDeviceService engines before step execution."""

        from simllm.compute.incremental_service import IncrementalDeviceService

        if self._state.execution_ids:
            raise RuntimeError(
                "cannot bind incremental_device_services after graph execution"
            )
        services = dict(incremental_device_services)
        instance_map = dict(device_instance_ids or {})
        for rank, instance_id in instance_map.items():
            _require_int("device instance rank", rank)
            _require_text("device instance ID", instance_id)
            self.profile.node_gpu(rank)
        snapshots: dict[int, DeviceServiceSnapshot] = {}
        for rank, service in services.items():
            _require_int("incremental device service rank", rank)
            if not isinstance(service, IncrementalDeviceService):
                raise TypeError(
                    "incremental_device_services values must be "
                    "IncrementalDeviceService instances"
                )
            if rank in self.kernel_services:
                raise ValueError(
                    f"rank {rank} cannot bind both SmSchedulerModel and "
                    "IncrementalDeviceService"
                )
            if rank in self.batch_kernel_services:
                raise ValueError(
                    f"rank {rank} cannot bind both BatchKernelService and "
                    "IncrementalDeviceService"
                )
            node, gpu = self.profile.node_gpu(rank)
            instance_id = instance_map.get(rank, f"node-{node}:gpu-{gpu}")
            instance_map[rank] = instance_id
            snapshots[rank] = service.initial_snapshot(instance_id)
        self.incremental_device_services = services
        merged_instances = dict(self.device_instance_ids)
        merged_instances.update(instance_map)
        self.device_instance_ids = merged_instances
        merged_snaps = dict(self._state.device_snapshots)
        merged_snaps.update(snapshots)
        self._state.device_snapshots = merged_snaps

    @property
    def device_snapshots(self) -> dict[int, DeviceServiceSnapshot]:
        """Copy the latest committed compute-owned snapshots per rank."""

        return dict(self._state.device_snapshots)

    @property
    def selected_critical_visits(self) -> dict[tuple[str, int], tuple[QueueVisit, ...]]:
        """Copy the last authority-selected paths without changing legacy reports."""
        return dict(self._selected_critical_visits)

    @property
    def kv_ledger(self) -> KvLifecycleLedger | None:
        """Expose the KV authority for audit, never as a second mutable seam."""

        return self._kv_ledger

    @property
    def bypass_ledger(self) -> AtlahsWqeLedger | None:
        """Expose the selected bypass authority for audit, never as a second seam."""

        return self._bypass_ledger

    @property
    def authority_name(self) -> str:
        if self._bypass_ledger is not None:
            return self._bypass_ledger.authority_name
        assert self._native_session is not None
        return self._native_session.authority_name

    def execute(
        self,
        graph: ExecutionGraph,
        *,
        on_event: CompletionHandler | None = None,
        bookkeeping: RequestBookkeeper | None = None,
        resolved_operation_bindings: object | None = None,
        release_modes_by_operation: Mapping[str, ServiceReleaseMode] | None = None,
        external_release_frontiers_ps: Mapping[str, int] | None = None,
        adoption_observer: Callable[[str], None] | None = None,
    ) -> ExecutionResult:
        """Advance ``graph`` to its logical boundary and physical quiescence."""

        from simllm.compute.batch_service import ServiceReleaseMode

        effective_bindings = (
            resolved_operation_bindings
            if resolved_operation_bindings is not None
            else self.resolved_operation_bindings
        )
        eff_release_modes: dict[str, ServiceReleaseMode] = dict(
            self.release_modes_by_operation
        )
        if release_modes_by_operation is not None:
            for op_id, mode in release_modes_by_operation.items():
                _require_text("release mode operation_id", op_id)
                if not isinstance(mode, ServiceReleaseMode):
                    raise TypeError(
                        "release_modes_by_operation values must be ServiceReleaseMode"
                    )
                eff_release_modes[op_id] = mode
        eff_frontiers: dict[str, int] = dict(self.external_release_frontiers_ps)
        if external_release_frontiers_ps is not None:
            for op_id, frontier_ps in external_release_frontiers_ps.items():
                _require_text("external release frontier operation_id", op_id)
                _require_int("external release frontier timestamp", frontier_ps)
                eff_frontiers[op_id] = frontier_ps
        eff_observer = (
            adoption_observer
            if adoption_observer is not None
            else self.adoption_observer
        )
        if eff_observer is not None and not callable(eff_observer):
            raise TypeError("adoption_observer must be callable or None")
        if on_event is not None and not callable(on_event):
            raise TypeError("on_event must be callable")
        if bookkeeping is not None and not isinstance(bookkeeping, RequestBookkeeper):
            raise TypeError("bookkeeping must be a RequestBookkeeper")

        validate_execution_graph(graph)
        if graph.execution_id in self._state.execution_ids:
            raise ValueError(f"execution ID {graph.execution_id!r} was already executed")
        resolved_entry_by_op, pending_kv = self._preflight(
            graph,
            resolved_operation_bindings=effective_bindings,
            release_modes_by_operation=eff_release_modes,
        )

        state = self._state.clone()
        if self.arbitration_policy is None:
            staged_policy: ArbitrationPolicy | None = None
        elif hasattr(self.arbitration_policy, "clone"):
            staged_policy = self.arbitration_policy.clone()  # type: ignore[union-attr]
        else:
            staged_policy = copy.deepcopy(self.arbitration_policy)
        bypass = self._bypass_ledger.clone() if self._bypass_ledger is not None else None
        native_transaction = (
            self._native_session.begin_transaction()
            if self._native_session is not None
            else None
        )
        if native_transaction is not None:
            if not isinstance(native_transaction, NativeRnicTransaction):
                raise TypeError(
                    "native session begin_transaction() must return "
                    "NativeRnicTransaction"
                )
            if native_transaction.authority_name != self.authority_name:
                raise ValueError("native transaction authority does not match its session")
        wqe_authority: AtlahsWqeLedger | NativeRnicTransaction | None = (
            bypass if bypass is not None else native_transaction
        )
        assert wqe_authority is not None
        native_committed = False
        incremental_txs: dict[int, IncrementalDeviceServiceTransaction] = {}
        incremental_committed: set[int] = set()
        inc_events_by_rank: dict[int, list[DeviceServiceEvent]] = {}
        adoption_steps: list[str] = []

        def _mark_step(step_name: str) -> None:
            adoption_steps.append(step_name)
            if eff_observer is not None:
                eff_observer(step_name)

        try:
            tags = collective_goal_tags(
                graph,
                base_tag=self.profile.goal_base_tag,
                allow_wide_goal_tags=self.profile.allow_wide_goal_tags,
            )
            control_bases = control_goal_tag_bases(
                graph,
                base_tag=self.profile.goal_base_tag,
                collective_tags=tags,
                allow_wide_goal_tags=self.profile.allow_wide_goal_tags,
            )
            collective_plans = {
                plan.operation_id: plan for plan in graph.collective_plans
            }
            operation_by_id = {
                operation.operation_id: operation for operation in graph.operations
            }
            operation_index = {
                operation.operation_id: index
                for index, operation in enumerate(graph.operations)
            }
            incoming_edges: dict[str, list[EffectiveDependencyEdge]] = defaultdict(list)
            for edge in effective_dependency_edges(graph):
                incoming_edges[edge.operation_id].append(edge)
            launch_visits = self._schedule_launches(graph, state)
            scheduled: dict[str, _ScheduledOperation] = {}
            all_wqes: list[WqeLifecycleProjection] = []
            batch_results: list[BatchKernelServiceResult] = []

            if self.incremental_device_services:
                for rank, svc in sorted(self.incremental_device_services.items()):
                    incremental_txs[rank] = svc.begin(state.device_snapshots[rank])
                    inc_events_by_rank[rank] = []
                self._schedule_incremental_graph(
                    graph=graph,
                    state=state,
                    wqe_authority=wqe_authority,
                    staged_policy=staged_policy,
                    tags=tags,
                    control_bases=control_bases,
                    collective_plans=collective_plans,
                    operation_by_id=operation_by_id,
                    operation_index=operation_index,
                    incoming_edges=incoming_edges,
                    launch_visits=launch_visits,
                    resolved_entry_by_op=resolved_entry_by_op,
                    eff_release_modes=eff_release_modes,
                    eff_frontiers=eff_frontiers,
                    incremental_txs=incremental_txs,
                    inc_events_by_rank=inc_events_by_rank,
                    scheduled=scheduled,
                    all_wqes=all_wqes,
                    batch_results=batch_results,
                    pending_kv=pending_kv,
                )
            else:
                self._schedule_ready_graph(
                    graph=graph,
                    state=state,
                    wqe_authority=wqe_authority,
                    staged_policy=staged_policy,
                    tags=tags,
                    control_bases=control_bases,
                    collective_plans=collective_plans,
                    operation_by_id=operation_by_id,
                    operation_index=operation_index,
                    incoming_edges=incoming_edges,
                    launch_visits=launch_visits,
                    resolved_entry_by_op=resolved_entry_by_op,
                    scheduled=scheduled,
                    all_wqes=all_wqes,
                    batch_results=batch_results,
                    pending_kv=pending_kv,
                )

            # Prepare Phase: every participant prepares before any live state mutates.
            for rank in sorted(incremental_txs):
                incremental_txs[rank].prepare()
            if native_transaction is not None:
                native_transaction.prepare()
            _mark_step("prepare:device_engine")

            if staged_policy is not None and not isinstance(
                staged_policy, ArbitrationPolicy
            ):
                raise TypeError(
                    "staged arbitration_policy must implement ArbitrationPolicy"
                )
            _mark_step("prepare:arbitration_policy")

            required_ids = graph.completion_operation_ids or tuple(operation_by_id)
            completed_at_ps = max(
                (
                    scheduled[operation_id].logical_completed_at_ps
                    for operation_id in required_ids
                ),
                default=graph.released_at_ps,
            )
            quiesced_at_ps = max(
                (outcome.physical_completed_at_ps for outcome in scheduled.values()),
                default=graph.released_at_ps,
            )
            events = self._completion_events(graph, scheduled, all_wqes)
            result = ExecutionResult(
                execution_id=graph.execution_id,
                completed_at_ps=completed_at_ps,
                events=events,
                quiesced_at_ps=quiesced_at_ps,
            )
            execution_result_to_json(result)
            report = self._runtime_report(
                graph,
                scheduled,
                all_wqes,
                required_ids,
                wqe_authority,
            )
            if self.receiver_ingress:
                check_completion_event_projection(graph, result, report)
            prepared_kv_report = (
                None
                if pending_kv is None
                else pending_kv.ledger.report(pending_kv.demands)
            )
            prepared_critical_visits = {
                (operation_id, rank): tuple(path)
                for operation_id, outcome in scheduled.items()
                for rank, path in outcome.participant_paths.items()
            }
            prepared_inc_accountings = {
                rank: incremental_txs[rank].accounting()
                for rank in sorted(incremental_txs)
            }
            prepared_inc_events = {
                rank: tuple(inc_events_by_rank[rank])
                for rank in sorted(incremental_txs)
            }
            _mark_step("prepare:runtime_state")

            staged_bookkeeper: RequestBookkeeper | None = None
            if bookkeeping is not None:
                staged_bookkeeper = RequestBookkeeper(bookkeeping.snapshot())
                self._append_bookkeeping(
                    staged_bookkeeper,
                    graph,
                    scheduled,
                    all_wqes,
                    events,
                )
                check_bookkeeping_projection(
                    staged_bookkeeper.snapshot(),
                    graph,
                    result,
                    report,
                )
            _mark_step("prepare:bookkeeping_batch")

            # Infallible Adoption Phase:
            # device_engine -> arbitration_policy -> runtime_state -> bookkeeping_batch -> callbacks
            _mark_step("commit:device_engine")
            for rank in sorted(incremental_txs):
                state.device_snapshots[rank] = incremental_txs[rank].commit()
                incremental_committed.add(rank)
            if native_transaction is not None:
                native_transaction.commit()
                native_committed = True

            _mark_step("commit:arbitration_policy")
            if self.arbitration_policy is not None and staged_policy is not None:
                if hasattr(self.arbitration_policy, "_adopt_staged"):
                    self.arbitration_policy._adopt_staged(staged_policy)  # type: ignore[union-attr]
                elif hasattr(self.arbitration_policy, "__dict__") and hasattr(
                    staged_policy, "__dict__"
                ):
                    self.arbitration_policy.__dict__.clear()
                    self.arbitration_policy.__dict__.update(staged_policy.__dict__)
                else:
                    self.arbitration_policy = staged_policy

            _mark_step("commit:runtime_state")
            state.execution_ids.add(graph.execution_id)
            self._state = state
            if bypass is not None:
                self._bypass_ledger = bypass
            self._pending_kv = pending_kv
            if pending_kv is not None:
                self._kv_ledger = pending_kv.ledger
                self.last_kv_report = prepared_kv_report
            self.last_report = report
            self.last_batch_service_results = tuple(batch_results)
            self.last_incremental_accountings = prepared_inc_accountings
            self.last_incremental_events = prepared_inc_events
            self._selected_critical_visits = prepared_critical_visits

            _mark_step("commit:bookkeeping_batch")
            if bookkeeping is not None and staged_bookkeeper is not None:
                bookkeeping._validation_state = staged_bookkeeper._validation_state
                bookkeeping._entries = list(staged_bookkeeper._entries)

            _mark_step("commit:callbacks")
            self.last_adoption_trace = tuple(adoption_steps)
        except BaseException:
            for rank, tx in incremental_txs.items():
                if rank not in incremental_committed:
                    tx.abort()
            if native_transaction is not None and not native_committed:
                native_transaction.abort()
            raise
        if on_event is not None:
            for event in events:
                on_event(event)
        return result

    def _schedule_ready_graph(
        self,
        *,
        graph: ExecutionGraph,
        state: _RuntimeState,
        wqe_authority: AtlahsWqeLedger | NativeRnicTransaction,
        staged_policy: ArbitrationPolicy | None,
        tags: Mapping[str, tuple[int, ...]],
        control_bases: Sequence[int],
        collective_plans: Mapping[str, CollectivePlan],
        operation_by_id: Mapping[str, ExecutionOperation],
        operation_index: Mapping[str, int],
        incoming_edges: Mapping[str, list[EffectiveDependencyEdge]],
        launch_visits: Mapping[str, QueueVisit],
        resolved_entry_by_op: Mapping[str, str],
        scheduled: dict[str, _ScheduledOperation],
        all_wqes: list[WqeLifecycleProjection],
        batch_results: list[BatchKernelServiceResult],
        pending_kv: _PendingKvAccounting | None,
    ) -> None:
        """Schedule a graph grant by grant, always among the operations that are ready.

        What an operation waits for is fixed once its last predecessor has a schedule, so
        its readiness is worked out then and only once. The ready operations keep the
        order of the graph, which is the order that a policy and a compute group see.
        """

        waiting: dict[str, int] = {}
        successors: dict[str, list[str]] = defaultdict(list)
        newly_ready: list[str] = []
        for operation in graph.operations:
            operation_id = operation.operation_id
            predecessors = {
                edge.predecessor_id for edge in incoming_edges.get(operation_id, ())
            }
            if not predecessors:
                newly_ready.append(operation_id)
                continue
            waiting[operation_id] = len(predecessors)
            for predecessor_id in predecessors:
                successors[predecessor_id].append(operation_id)

        ready_data: dict[str, _ReadyOperation] = {}
        remaining = len(graph.operations)
        while remaining:
            if newly_ready:
                for operation_id in newly_ready:
                    ready_data[operation_id] = self._operation_readiness(
                        operation_by_id[operation_id],
                        launch_visits[operation_id],
                        scheduled,
                        tuple(incoming_edges.get(operation_id, ())),
                    )
                newly_ready = []
                ready_data = {
                    operation_id: ready_data[operation_id]
                    for operation_id in sorted(ready_data, key=operation_index.__getitem__)
                }
            if not ready_data:
                raise RuntimeError("validated graph made no scheduling progress")

            selected_id = self._select_ready_operation(
                ready_data,
                operation_by_id,
                operation_index,
                policy=staged_policy,
            )
            selected = operation_by_id[selected_id]
            if isinstance(selected.work, ComputeWork):
                group_ids = self._compute_group(
                    selected,
                    ready_data,
                    operation_by_id,
                    operation_index,
                    state,
                    policy=staged_policy,
                )
                outcomes = self._schedule_compute_group(
                    graph,
                    tuple(operation_by_id[operation_id] for operation_id in group_ids),
                    ready_data,
                    launch_visits,
                    state,
                    resolved_entry_by_op,
                    batch_results,
                )
            else:
                by_rank, causal_witnesses, eligible_at_ps = ready_data[selected_id]
                outcome = self._schedule_noncompute(
                    graph,
                    selected,
                    by_rank,
                    causal_witnesses,
                    eligible_at_ps,
                    launch_visits[selected_id],
                    tags,
                    collective_plans,
                    state,
                    wqe_authority,
                    control_bases[operation_index[selected_id]],
                    pending_kv=pending_kv,
                )
                outcomes = {selected_id: outcome}
                all_wqes.extend(outcome.wqes)

            for operation_id, outcome in outcomes.items():
                scheduled[operation_id] = outcome
                del ready_data[operation_id]
                remaining -= 1
                for successor_id in successors.get(operation_id, ()):
                    waiting[successor_id] -= 1
                    if not waiting[successor_id]:
                        newly_ready.append(successor_id)

    def _schedule_incremental_graph(
        self,
        *,
        graph: ExecutionGraph,
        state: _RuntimeState,
        wqe_authority: AtlahsWqeLedger | NativeRnicTransaction,
        staged_policy: ArbitrationPolicy | None,
        tags: Mapping[str, tuple[int, ...]],
        control_bases: Sequence[int],
        collective_plans: Mapping[str, CollectivePlan],
        operation_by_id: Mapping[str, ExecutionOperation],
        operation_index: Mapping[str, int],
        incoming_edges: Mapping[str, list[EffectiveDependencyEdge]],
        launch_visits: Mapping[str, QueueVisit],
        resolved_entry_by_op: Mapping[str, str],
        eff_release_modes: Mapping[str, ServiceReleaseMode],
        eff_frontiers: Mapping[str, int],
        incremental_txs: Mapping[int, IncrementalDeviceServiceTransaction],
        inc_events_by_rank: dict[int, list[DeviceServiceEvent]],
        scheduled: dict[str, _ScheduledOperation],
        all_wqes: list[WqeLifecycleProjection],
        batch_results: list[BatchKernelServiceResult],
        pending_kv: _PendingKvAccounting | None,
    ) -> None:
        from simllm.compute.batch_service import (
            ResolvedDeviceServiceRequest,
            ServiceReleaseMode,
        )
        from simllm.compute.incremental_service import (
            ServiceFactEvent,
            WorkFinishedEvent,
        )

        unscheduled = {operation.operation_id for operation in graph.operations}
        in_flight: dict[str, _InFlightIncrementalOp] = {}
        next_seq_by_rank: dict[int, int] = {
            rank: max(
                (
                    s.admission_sequence + 1
                    for s in state.device_snapshots[rank].resident_states
                ),
                default=0,
            )
            for rank in incremental_txs
        }
        max_compute_finished_by_rank: dict[int, int] = {}
        uses_hbm_by_rank: dict[int, bool] = {}

        def _finalize_in_flight(op_id: str) -> None:
            infl = in_flight.pop(op_id)
            op = infl.operation
            assert isinstance(op.work, ComputeWork)
            rank = infl.rank
            node, gpu = self.profile.node_gpu(rank)
            op_started = infl.facts[0].started_at
            op_finished = infl.facts[-1].finished_at
            max_compute_finished_by_rank[rank] = max(
                max_compute_finished_by_rank.get(rank, 0),
                op_finished,
            )
            gpu_visit = QueueVisit(
                execution_id=graph.execution_id,
                operation_id=op_id,
                resource=ResourceRef(
                    ResourceKind.GPU_WORK_QUEUE,
                    f"node-{node}:gpu-{gpu}:work",
                ),
                submitted_at_ps=infl.launch.completed_at_ps,
                eligible_at_ps=infl.eligible_at_ps,
                started_at_ps=op_started,
                finished_at_ps=op_finished,
                completed_at_ps=op_finished + self.profile.completion_delivery_ps,
                service_bytes=op.work.hbm_bytes,
            )
            visits = [infl.launch, gpu_visit]
            if op.work.hbm_bytes:
                visits.append(
                    QueueVisit(
                        execution_id=graph.execution_id,
                        operation_id=op_id,
                        resource=ResourceRef(
                            ResourceKind.HBM_QUEUE,
                            f"node-{node}:gpu-{gpu}:hbm",
                        ),
                        submitted_at_ps=infl.launch.completed_at_ps,
                        eligible_at_ps=infl.eligible_at_ps,
                        started_at_ps=op_started,
                        finished_at_ps=op_finished,
                        completed_at_ps=op_finished,
                        service_bytes=op.work.hbm_bytes,
                    )
                )
            logical_completed = gpu_visit.completed_at_ps
            witness = infl.causal_witness
            scheduled[op_id] = _ScheduledOperation(
                operation=op,
                logical_completed_at_ps=logical_completed,
                physical_completed_at_ps=logical_completed,
                participant_completed_at_ps={rank: logical_completed},
                participant_paths={rank: [infl.launch, gpu_visit]},
                participant_causal_witnesses={rank: witness},
                visits=visits,
                logical_paths=[[infl.launch, gpu_visit]],
                eligible_at_ps=infl.eligible_at_ps,
                critical_predecessor_id=(
                    None if witness is None else witness.predecessor_id
                ),
                critical_predecessor_completed_at_ps=(
                    None if witness is None else witness.completed_at_ps
                ),
            )

        t_now = max(
            [
                graph.released_at_ps,
                *(tx.current_time_ps for tx in incremental_txs.values()),
            ]
        )

        while unscheduled or in_flight:
            fixed_point_iters = 0
            while True:
                fixed_point_iters += 1
                if fixed_point_iters > 100_000:
                    raise RuntimeError(
                        "incremental runtime exceeded equal-time fixed-point bound"
                    )

                # 1. Release and publish all device-internal completions at <= t_now FIRST.
                drained = False
                for rank in sorted(incremental_txs):
                    tx = incremental_txs[rank]
                    nxt_ev = tx.peek_next_event_ps()
                    if tx.current_time_ps < t_now or (
                        nxt_ev is not None and nxt_ev <= t_now
                    ):
                        evs = tx.advance(t_now)
                        if evs:
                            drained = True
                            inc_events_by_rank[rank].extend(evs)
                            for ev in evs:
                                if isinstance(ev, ServiceFactEvent):
                                    subj = ev.fact.subject_key
                                    if subj in in_flight:
                                        entry = self.incremental_device_services[
                                            rank
                                        ].entry_for_id(resolved_entry_by_op[subj])
                                        in_flight[subj].facts.append(ev.fact)
                                        if ev.fact.epoch_index + 1 == len(entry.epochs):
                                            _finalize_in_flight(subj)
                                elif isinstance(ev, WorkFinishedEvent):
                                    subj = ev.subject_key
                                    if subj in in_flight:
                                        in_flight[subj].work_finished_at_ps = ev.at_ps

                    for subj in tx.held_subject_keys:
                        infl = in_flight.get(subj)
                        if infl is None or infl.work_finished_at_ps is None:
                            continue
                        ext_frontier = eff_frontiers.get(subj)
                        if ext_frontier is None:
                            continue
                        release_boundary = max(infl.work_finished_at_ps, ext_frontier)
                        if release_boundary <= t_now:
                            if tx.current_time_ps < t_now:
                                evs2 = tx.advance(t_now)
                                if evs2:
                                    inc_events_by_rank[rank].extend(evs2)
                            final_fact = tx.release_held(subj, t_now)
                            inc_events_by_rank[rank].append(
                                ServiceFactEvent(fact=final_fact)
                            )
                            infl.facts.append(final_fact)
                            _finalize_in_flight(subj)
                            drained = True

                if drained:
                    continue

                # 2. Evaluate readiness and admissibility at t_now.
                admissible_ops: dict[str, tuple[_ReadyOperation, int]] = {}
                future_ready_times: list[int] = []

                for operation in graph.operations:
                    op_id = operation.operation_id
                    if op_id not in unscheduled:
                        continue
                    preds = {
                        edge.predecessor_id for edge in incoming_edges[op_id]
                    }
                    if not preds.issubset(scheduled):
                        continue
                    by_rank, witnesses, op_eligible_ps = self._operation_readiness(
                        operation,
                        launch_visits[op_id],
                        scheduled,
                        tuple(incoming_edges[op_id]),
                    )
                    if (
                        isinstance(operation.work, ComputeWork)
                        and operation.rank in incremental_txs
                    ):
                        rank = operation.rank
                        eff_ready_ps = by_rank[rank]
                        if operation.work.hbm_bytes:
                            eff_ready_ps = max(
                                eff_ready_ps, state.hbm_available.get(rank, 0)
                            )
                        if eff_ready_ps > t_now:
                            future_ready_times.append(eff_ready_ps)
                            continue
                        tx = incremental_txs[rank]
                        req = ResolvedDeviceServiceRequest(
                            subject_key=op_id,
                            service_entry_id=resolved_entry_by_op[op_id],
                            release_mode=eff_release_modes.get(
                                op_id, ServiceReleaseMode.WORK_FINISH
                            ),
                        )
                        feas = tx.admissible(req, t_now)
                        serial_blocked = self.serial_compute and bool(
                            tx.active_subject_keys or tx.held_subject_keys
                        )
                        if feas.feasible and not serial_blocked:
                            admissible_ops[op_id] = (
                                (by_rank, witnesses, op_eligible_ps),
                                eff_ready_ps,
                            )
                    elif isinstance(operation.work, ComputeWork):
                        rank = operation.rank
                        eff_ready_ps = max(
                            by_rank[rank],
                            state.gpu_available.get(rank, 0),
                            (
                                state.hbm_available.get(rank, 0)
                                if operation.work.hbm_bytes
                                else 0
                            ),
                        )
                        if eff_ready_ps > t_now:
                            future_ready_times.append(eff_ready_ps)
                        else:
                            admissible_ops[op_id] = (
                                (by_rank, witnesses, op_eligible_ps),
                                eff_ready_ps,
                            )
                    elif op_eligible_ps > t_now:
                        future_ready_times.append(op_eligible_ps)
                    else:
                        admissible_ops[op_id] = (
                            (by_rank, witnesses, op_eligible_ps),
                            op_eligible_ps,
                        )

                if not admissible_ops:
                    break

                earliest_elig = min(item[1] for item in admissible_ops.values())
                candidates = tuple(
                    ArbitrationCandidate(
                        operation_id=op_id,
                        baseline_sequence=operation_index[op_id],
                        eligible_at_ps=admissible_ops[op_id][1],
                        class_label=operation_by_id[op_id].priority,
                    )
                    for op_id in sorted(
                        admissible_ops, key=operation_index.__getitem__
                    )
                    if admissible_ops[op_id][1] == earliest_elig
                )
                selected_id = self._grant(
                    candidates, policy=staged_policy
                ).operation_id
                selected_op = operation_by_id[selected_id]
                (by_rank, witnesses, op_eligible_ps), eff_ready_ps = (
                    admissible_ops[selected_id]
                )

                if (
                    isinstance(selected_op.work, ComputeWork)
                    and selected_op.rank in incremental_txs
                ):
                    rank = selected_op.rank
                    tx = incremental_txs[rank]
                    rel_mode = eff_release_modes.get(
                        selected_id, ServiceReleaseMode.WORK_FINISH
                    )
                    req = ResolvedDeviceServiceRequest(
                        subject_key=selected_id,
                        service_entry_id=resolved_entry_by_op[selected_id],
                        release_mode=rel_mode,
                    )
                    seq = next_seq_by_rank[rank]
                    next_seq_by_rank[rank] = seq + 1
                    tx.dispatch_granted(req, seq, t_now)
                    unscheduled.remove(selected_id)
                    in_flight[selected_id] = _InFlightIncrementalOp(
                        operation=selected_op,
                        rank=rank,
                        eligible_at_ps=eff_ready_ps,
                        causal_witness=witnesses[rank],
                        launch=launch_visits[selected_id],
                        release_mode=rel_mode,
                    )
                    if selected_op.work.hbm_bytes:
                        uses_hbm_by_rank[rank] = True
                    continue

                if isinstance(selected_op.work, ComputeWork):
                    ready_subset = {
                        selected_id: (by_rank, witnesses, op_eligible_ps)
                    }
                    group = self._schedule_compute_group(
                        graph,
                        (selected_op,),
                        ready_subset,
                        launch_visits,
                        state,
                        resolved_entry_by_op,
                        batch_results,
                    )
                    for gid, outcome in group.items():
                        scheduled[gid] = outcome
                        unscheduled.remove(gid)
                    continue

                outcome = self._schedule_noncompute(
                    graph,
                    selected_op,
                    by_rank,
                    witnesses,
                    op_eligible_ps,
                    launch_visits[selected_id],
                    tags,
                    collective_plans,
                    state,
                    wqe_authority,
                    control_bases[operation_index[selected_id]],
                    pending_kv=pending_kv,
                )
                scheduled[selected_id] = outcome
                unscheduled.remove(selected_id)
                all_wqes.extend(outcome.wqes)

            if not unscheduled and not in_flight:
                break

            next_times: list[int] = list(future_ready_times)
            for tx in incremental_txs.values():
                nxt_ev = tx.peek_next_event_ps()
                if nxt_ev is not None:
                    if nxt_ev <= t_now:
                        raise AssertionError("undrained same-time device event")
                    next_times.append(nxt_ev)
                for subj in tx.held_subject_keys:
                    infl = in_flight.get(subj)
                    ext_f = eff_frontiers.get(subj)
                    if (
                        infl is not None
                        and infl.work_finished_at_ps is not None
                        and ext_f is not None
                    ):
                        rel_b = max(infl.work_finished_at_ps, ext_f)
                        if rel_b > t_now:
                            next_times.append(rel_b)

            if not next_times:
                raise RuntimeError(
                    "incremental device runtime reached dead state: pending work "
                    "has neither an admissible candidate nor a future event"
                )
            t_now = min(next_times)

        for rank, finished_ps in max_compute_finished_by_rank.items():
            state.gpu_available[rank] = max(
                state.gpu_available.get(rank, 0), finished_ps
            )
            if uses_hbm_by_rank.get(rank):
                state.hbm_available[rank] = max(
                    state.hbm_available.get(rank, 0), finished_ps
                )

    def _extract_resolved_entry_map(
        self,
        graph: ExecutionGraph,
        resolved_operation_bindings: object | None,
    ) -> dict[str, str]:
        if (
            not self.batch_kernel_services
            and not self.incremental_device_services
            and resolved_operation_bindings is None
        ):
            return {}
        if resolved_operation_bindings is None:
            return {}
        if isinstance(resolved_operation_bindings, Mapping):
            mapped: dict[str, str] = {}
            for op_id, entry_id in resolved_operation_bindings.items():
                _require_text("resolved binding operation_id", op_id)
                _require_text("resolved binding service_entry_id", entry_id)
                mapped[op_id] = entry_id
            return mapped

        bindings = getattr(resolved_operation_bindings, "bindings", None)
        if not isinstance(bindings, tuple):
            raise TypeError(
                "resolved_operation_bindings must expose a tuple .bindings or be a Mapping"
            )
        op_by_id = {op.operation_id: op for op in graph.operations}
        mapped = {}
        for index, binding in enumerate(bindings):
            op_id = getattr(binding, "operation_id", None)
            launch_ordinal = getattr(binding, "launch_ordinal", None)
            device_instance_id = getattr(binding, "device_instance_id", None)
            model_sha = getattr(binding, "device_model_sha256", None)
            entry_id = getattr(binding, "service_entry_id", None)
            _require_text(f"resolved_operation_bindings[{index}].operation_id", op_id)
            _require_text(
                f"resolved_operation_bindings[{index}].service_entry_id",
                entry_id,
            )
            if launch_ordinal != 0:
                raise ValueError(
                    f"resolved_operation_bindings[{index}]: version-1 batch "
                    "runtime supports only launch_ordinal == 0"
                )
            if op_id in mapped:
                raise ValueError(
                    f"duplicate resolved operation binding for {op_id!r}"
                )
            graph_op = op_by_id.get(op_id)
            if graph_op is None:
                raise ValueError(
                    f"resolved operation binding references unknown operation {op_id!r}"
                )
            bound_svc = self.batch_kernel_services.get(
                graph_op.rank
            ) or self.incremental_device_services.get(graph_op.rank)
            if bound_svc is not None:
                expected_instance = self.device_instance_ids[graph_op.rank]
                if device_instance_id != expected_instance:
                    raise ValueError(
                        f"resolved operation binding for {op_id!r} targets "
                        f"{device_instance_id!r}, expected {expected_instance!r}"
                    )
                if model_sha != bound_svc.device_model_sha256:
                    raise ValueError(
                        f"resolved operation binding for {op_id!r} model digest "
                        "disagrees with bound compact device service"
                    )
            mapped[op_id] = entry_id
        return mapped

    def _preflight(
        self,
        graph: ExecutionGraph,
        *,
        resolved_operation_bindings: object | None = None,
        release_modes_by_operation: Mapping[str, ServiceReleaseMode] | None = None,
    ) -> tuple[dict[str, str], _PendingKvAccounting | None]:
        from simllm.compute.batch_service import (
            ResolvedDeviceServiceRequest,
            ServiceReleaseMode,
        )

        eff_modes = release_modes_by_operation or {}
        resolved_entry_by_op = self._extract_resolved_entry_map(
            graph,
            resolved_operation_bindings,
        )
        tags = collective_goal_tags(
            graph,
            base_tag=self.profile.goal_base_tag,
            allow_wide_goal_tags=self.profile.allow_wide_goal_tags,
        )
        control_goal_tag_bases(
            graph,
            base_tag=self.profile.goal_base_tag,
            collective_tags=tags,
            allow_wide_goal_tags=self.profile.allow_wide_goal_tags,
        )
        collective_plans = {
            plan.operation_id: plan for plan in graph.collective_plans
        }
        for operation in graph.operations:
            work = operation.work
            self.profile.node_gpu(operation.rank)
            if isinstance(work, ComputeWork):
                work.require_executable()
                if operation.rank in self.batch_kernel_services:
                    entry_id = resolved_entry_by_op.get(operation.operation_id)
                    if entry_id is None:
                        raise ValueError(
                            f"compute operation {operation.operation_id!r} on batch-served "
                            f"rank {operation.rank} has no resolved service_entry_id"
                        )
                    self.batch_kernel_services[operation.rank].preflight_request(
                        ResolvedDeviceServiceRequest(
                            subject_key=operation.operation_id,
                            service_entry_id=entry_id,
                            release_mode=eff_modes.get(
                                operation.operation_id,
                                ServiceReleaseMode.WORK_FINISH,
                            ),
                        )
                    )
                elif operation.rank in self.incremental_device_services:
                    entry_id = resolved_entry_by_op.get(operation.operation_id)
                    if entry_id is None:
                        raise ValueError(
                            f"compute operation {operation.operation_id!r} on "
                            f"incremental-served rank {operation.rank} has no resolved "
                            "service_entry_id"
                        )
                    self.incremental_device_services[operation.rank].preflight_request(
                        ResolvedDeviceServiceRequest(
                            subject_key=operation.operation_id,
                            service_entry_id=entry_id,
                            release_mode=eff_modes.get(
                                operation.operation_id,
                                ServiceReleaseMode.WORK_FINISH,
                            ),
                        )
                    )
                elif operation.rank in self.kernel_services:
                    self._kernel_launch(operation)
                elif work.nominal_duration_ps is None:
                    raise ValueError(
                        f"compute operation {operation.operation_id!r} needs a nominal "
                        "duration or a mapped concurrent kernel service"
                    )
            elif isinstance(work, DmaWork):
                self._require_copy_engine(
                    f"DMA operation {operation.operation_id!r}", work, operation.rank
                )
            elif isinstance(work, CollectiveWork):
                for rank in work.ranks:
                    self.profile.node_gpu(rank)
                plan = collective_plans.get(operation.operation_id)
                if plan is not None:
                    for extent in plan.extents:
                        self.profile.node_gpu(extent.source_rank)
                        self.profile.node_gpu(extent.destination_rank)
                elif work.rank_groups or (
                    work.algorithm_hint == "ring" and work.collective != "all-reduce"
                ):
                    raise ValueError(
                        f"collective {operation.operation_id!r} needs its collective "
                        "plan: without one this runtime schedules a ring all-reduce "
                        "or a pairwise all-to-allv of one group"
                    )
                elif (
                    work.collective == "all-reduce"
                    and work.algorithm_hint == "ring"
                    and not self.profile.allow_ring_remainder_chunking
                ):
                    rank_count = len(work.ranks)
                    if work.payload_bytes < rank_count:
                        raise ValueError(
                            "ring all-reduce payload must provide at least one byte "
                            "per rank; CORE-16 owns remainder chunking"
                        )
                    if work.payload_bytes % rank_count:
                        raise ValueError(
                            "ring all-reduce payload must divide evenly among ranks; "
                            "CORE-16 owns remainder chunking"
                        )
                if (
                    plan is None
                    and
                    work.collective == "all-to-allv"
                    and work.payload_bytes == 0
                    and not work.pair_payload_bytes
                ):
                    raise ValueError("pairwise all-to-allv requires a nonzero payload")
            elif isinstance(work, ControlWork):
                if (
                    not self.profile.allow_wide_goal_tags
                    and len(work.destination_ranks) > CONTROL_GOAL_TAG_STRIDE
                ):
                    raise ValueError(
                        "control work supports at most 1024 destinations per "
                        "reserved GOAL-tag block; CORE-16 owns wider allocation"
                    )
                for rank in work.destination_ranks:
                    self.profile.node_gpu(rank)
            elif isinstance(work, KvCacheWork):
                if self._kv_ledger is None and work.byte_count > 0:
                    raise ValueError(
                        f"byte-carrying KV {work.action.name} requires a declared KV "
                        "pool; construct the runtime with kv_pools"
                    )
            else:
                raise TypeError(f"unsupported work payload {type(work).__name__}")
        pending_kv = self._account_kv(graph)
        return resolved_entry_by_op, pending_kv

    def _account_kv(self, graph: ExecutionGraph) -> _PendingKvAccounting | None:
        """Replay this graph's KV lifecycle before any resource is scheduled.

        The accounting runs on a clone, so a graph refused here leaves the pool
        exactly as the previous execution left it. Nothing in this method looks
        at a queue: it answers what the cache did, how many bytes that implies
        and which service moves them, and the scheduler decides only when those
        bytes move.
        """

        if self._kv_ledger is None:
            return None
        operations = tuple(
            operation
            for operation in graph.operations
            if isinstance(operation.work, KvCacheWork)
        )
        pending = self._kv_ledger.clone()
        demands = pending.consume(
            (operation.operation_id, operation.work) for operation in operations
        )
        bytes_by_operation: dict[str, int] = {}
        copies: dict[str, DmaWork] = {}
        sends: dict[str, int] = {}
        for operation, demand in zip(operations, demands, strict=True):
            if not demand.byte_count:
                continue
            if demand.source is not None:
                movement = self._kv_movement(operation, demand)
                if isinstance(movement, DmaWork):
                    copies[demand.operation_id] = movement
                else:
                    sends[demand.operation_id] = movement
                continue
            if _is_host_memory(demand.tier):
                raise ValueError(
                    f"KV {demand.action.value} {demand.operation_id!r} names blocks in "
                    "host memory, which no kernel of this runtime reaches"
                )
            if self.profile.hbm_rate_bps == 0:
                raise ValueError(
                    f"KV operation {demand.operation_id!r} moves "
                    f"{demand.byte_count} bytes but the profile declares no HBM "
                    "rate; set hbm_rate_bps to serve it"
                )
            bytes_by_operation[demand.operation_id] = demand.byte_count
        return _PendingKvAccounting(
            ledger=pending,
            demands=demands,
            bytes_by_operation=bytes_by_operation,
            copies=copies,
            sends=sends,
        )

    def _kv_movement(
        self,
        operation: ExecutionOperation,
        demand: KvServiceDemand,
    ) -> DmaWork | int:
        """Choose the service that moves the bytes of a swap or a transfer.

        The place that the bytes leave and the place that they go to decide it.
        Within a GPU, and between it and host memory, a copy engine of that GPU
        moves them, and the result is the descriptor it would get from a DMA
        operation. To another GPU it is a send, and the result is the rank that
        receives. Every other pair of places has no service here.
        """

        assert demand.source is not None and demand.destination is not None
        rank = operation.rank
        name = f"KV {demand.action.value} {demand.operation_id!r}"
        try:
            source, source_rank = _dma_endpoint(demand.source, rank)
            destination, destination_rank = _dma_endpoint(demand.destination, rank)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
        if source_rank not in (None, rank):
            raise ValueError(
                f"{name} belongs to rank {rank}, but its blocks are on GPU {source_rank}"
            )
        if source == destination == "host":
            raise ValueError(
                f"{name} goes from host memory to host memory, which no copy engine "
                "of a GPU and no send moves"
            )
        if destination_rank not in (None, rank):
            assert destination_rank is not None
            if demand.action is KvCacheAction.SWAP:
                raise ValueError(
                    f"{name} goes to GPU {destination_rank}; a swap moves blocks between "
                    "its own GPU and host memory, and a transfer to another GPU"
                )
            node, _ = self.profile.node_gpu(rank)
            destination_node, _ = self.profile.node_gpu(destination_rank)
            if source == "host" and node == destination_node:
                raise ValueError(
                    f"{name} goes from host memory to GPU {destination_rank} of the same "
                    "node, which has to load the blocks with a copy engine of its own"
                )
            return destination_rank
        if demand.action is KvCacheAction.SWAP and source == destination:
            raise ValueError(
                f"{name} names the memory of GPU {rank}, where its blocks already are"
            )
        work = DmaWork(
            descriptor_id=demand.operation_id,
            source=demand.source,
            destination=demand.destination,
            byte_count=demand.byte_count,
        )
        self._require_copy_engine(name, work, rank)
        return work

    def _require_copy_engine(self, name: str, work: DmaWork, rank: int) -> None:
        """Refuse a copy whose ends or whose direction no copy engine serves."""

        direction = _dma_direction(work, rank)
        for endpoint_kind, endpoint_rank in _dma_endpoints(work, rank):
            if endpoint_kind == "device":
                assert endpoint_rank is not None
                self.profile.node_gpu(endpoint_rank)
        if not self._copy_candidates(direction):
            raise ValueError(f"{name} has no copy engine supporting {direction.value}")

    def _schedule_launches(
        self,
        graph: ExecutionGraph,
        state: _RuntimeState,
    ) -> dict[str, QueueVisit]:
        result: dict[str, QueueVisit] = {}
        for operation in graph.operations:
            node, _ = self.profile.node_gpu(operation.rank)
            eligible_at_ps = max(graph.released_at_ps, operation.not_before_ps)
            started_at_ps = max(eligible_at_ps, state.host_available.get(node, 0))
            finished_at_ps = started_at_ps + self.profile.launch_service_ps
            visit = QueueVisit(
                execution_id=graph.execution_id,
                operation_id=operation.operation_id,
                resource=ResourceRef(
                    ResourceKind.HOST_LAUNCH_QUEUE,
                    f"node-{node}:framework-launch",
                ),
                submitted_at_ps=graph.released_at_ps,
                eligible_at_ps=eligible_at_ps,
                started_at_ps=started_at_ps,
                finished_at_ps=finished_at_ps,
                completed_at_ps=finished_at_ps,
            )
            result[operation.operation_id] = visit
            state.host_available[node] = finished_at_ps
        return result

    def _operation_readiness(
        self,
        operation: ExecutionOperation,
        launch: QueueVisit,
        scheduled: Mapping[str, _ScheduledOperation],
        incoming_edges: tuple[EffectiveDependencyEdge, ...],
    ) -> _ReadyOperation:
        ranks = operation_participant_ranks(operation)
        readiness = {rank: launch.completed_at_ps for rank in ranks}
        causal_witnesses: dict[int, _CausalWitness | None] = {
            rank: None for rank in ranks
        }
        for edge in incoming_edges:
            predecessor = scheduled[edge.predecessor_id]
            if edge.scope is DependencyScope.WHOLE_OPERATION:
                completed = predecessor.logical_completed_at_ps
                predecessor_rank = _logical_completion_participant_rank(predecessor)
                constrained_ranks = ranks
            else:
                rank = edge.participant_rank
                if rank is None:
                    raise AssertionError("participant-local edge has no rank")
                completed = predecessor.participant_completed_at_ps[rank]
                predecessor_rank = rank
                constrained_ranks = (rank,)
            witness = _CausalWitness(
                edge.predecessor_id,
                predecessor_rank,
                completed,
            )
            for rank in constrained_ranks:
                previous_witness = causal_witnesses[rank]
                if previous_witness is None:
                    causal_witnesses[rank] = witness
                else:
                    causal_witnesses[rank] = _select_causal_witness(
                        (previous_witness.completed_at_ps, previous_witness),
                        (completed, witness),
                    )
                readiness[rank] = max(readiness[rank], completed)
        return (
            readiness,
            causal_witnesses,
            min(readiness.values()),
        )

    def _select_ready_operation(
        self,
        ready_data: Mapping[str, _ReadyOperation],
        operation_by_id: Mapping[str, ExecutionOperation],
        operation_index: Mapping[str, int],
        *,
        policy: ArbitrationPolicy | None = None,
    ) -> str:
        earliest = min(value[2] for value in ready_data.values())
        candidates = tuple(
            ArbitrationCandidate(
                operation_id=operation_id,
                baseline_sequence=operation_index[operation_id],
                eligible_at_ps=eligible_at_ps,
                class_label=operation_by_id[operation_id].priority,
            )
            for operation_id, (_, _, eligible_at_ps) in ready_data.items()
            if eligible_at_ps == earliest
        )
        return self._grant(candidates, policy=policy).operation_id

    def _grant(
        self,
        candidates: tuple[ArbitrationCandidate, ...],
        *,
        policy: ArbitrationPolicy | None = None,
    ) -> ArbitrationCandidate:
        """Ask the arbitration policy for one grant and refuse an illegal answer."""

        active_policy = (
            policy
            if policy is not None
            else (self.arbitration_policy or IdentityArbitrationPolicy())
        )
        selected = active_policy.select(candidates)
        if selected not in candidates:
            raise ValueError("arbitration policy selected a candidate outside the legal set")
        return selected

    def _arbitrated_order(
        self,
        operation_ids: Sequence[str],
        ready_data: Mapping[str, _ReadyOperation],
        operation_by_id: Mapping[str, ExecutionOperation],
        operation_index: Mapping[str, int],
        *,
        policy: ArbitrationPolicy | None = None,
    ) -> tuple[str, ...]:
        """Order one already-fixed co-runnable set by repeated arbitration.

        Membership is decided before this call; arbitration only decides the
        order in which the members are submitted, one grant at a time, with the
        not-yet-granted members offered in the resource's deterministic
        baseline order.  Under the identity policy every grant is the smallest
        remaining baseline sequence, so the result is exactly the graph order
        this seam produced before the policy reached it.
        """

        remaining = {
            operation_id: ArbitrationCandidate(
                operation_id=operation_id,
                baseline_sequence=operation_index[operation_id],
                eligible_at_ps=ready_data[operation_id][2],
                class_label=operation_by_id[operation_id].priority,
            )
            for operation_id in operation_ids
        }
        order: list[str] = []
        while remaining:
            candidates = tuple(
                remaining[operation_id]
                for operation_id in sorted(remaining, key=operation_index.__getitem__)
            )
            granted = self._grant(candidates, policy=policy)
            del remaining[granted.operation_id]
            order.append(granted.operation_id)
        return tuple(order)

    def _kernel_launch(self, operation: ExecutionOperation) -> KernelLaunch:
        assert isinstance(operation.work, ComputeWork)
        launch = self.kernel_launches.get(operation.operation_id)
        if launch is None:
            launch = self.kernel_launches.get(operation.work.kernel)
        if launch is None:
            raise KeyError(
                f"no KernelLaunch mapping for operation {operation.operation_id!r} "
                f"or kernel {operation.work.kernel!r}"
            )
        return launch

    def _compute_group(
        self,
        selected: ExecutionOperation,
        ready_data: Mapping[str, _ReadyOperation],
        operation_by_id: Mapping[str, ExecutionOperation],
        operation_index: Mapping[str, int],
        state: _RuntimeState,
        *,
        policy: ArbitrationPolicy | None = None,
    ) -> tuple[str, ...]:
        assert isinstance(selected.work, ComputeWork)
        if self.serial_compute:
            return (selected.operation_id,)
        rank = selected.rank
        selected_eligible = ready_data[selected.operation_id][0][rank]
        start = max(selected_eligible, state.gpu_available.get(rank, 0))
        if selected.work.hbm_bytes:
            start = max(start, state.hbm_available.get(rank, 0))
        candidates: list[str] = []
        for operation_id, (by_rank, _, _) in ready_data.items():
            operation = operation_by_id[operation_id]
            if not isinstance(operation.work, ComputeWork) or operation.rank != rank:
                continue
            if by_rank[rank] > start:
                continue
            if operation.work.hbm_bytes and state.hbm_available.get(rank, 0) > start:
                continue
            candidates.append(operation_id)
        return self._arbitrated_order(
            candidates,
            ready_data,
            operation_by_id,
            operation_index,
            policy=policy,
        )

    def _schedule_compute_group(
        self,
        graph: ExecutionGraph,
        operations: tuple[ExecutionOperation, ...],
        ready_data: Mapping[str, _ReadyOperation],
        launches: Mapping[str, QueueVisit],
        state: _RuntimeState,
        resolved_entry_by_op: Mapping[str, str] | None = None,
        batch_results: list[BatchKernelServiceResult] | None = None,
    ) -> dict[str, _ScheduledOperation]:
        from simllm.compute import GpuTask, GpuTaskKind

        rank = operations[0].rank
        if any(operation.rank != rank for operation in operations):
            raise AssertionError("concurrent compute group crossed GPUs")
        eligible = {
            operation.operation_id: ready_data[operation.operation_id][0][rank]
            for operation in operations
        }
        started_at_ps = max(
            max(eligible.values()),
            state.gpu_available.get(rank, 0),
        )
        uses_hbm = any(
            isinstance(operation.work, ComputeWork) and operation.work.hbm_bytes
            for operation in operations
        )
        if uses_hbm:
            started_at_ps = max(started_at_ps, state.hbm_available.get(rank, 0))

        started_by_op: dict[str, int] = {
            operation.operation_id: started_at_ps for operation in operations
        }
        completions: dict[str, int] = {}
        batch_service = self.batch_kernel_services.get(rank)
        service = self.kernel_services.get(rank)
        if batch_service is not None:
            from simllm.compute.batch_service import (
                ResolvedDeviceServiceRequest,
                ServiceReleaseMode,
                validate_batch_kernel_service_result,
            )

            entry_map = resolved_entry_by_op or {}
            requests = tuple(
                ResolvedDeviceServiceRequest(
                    subject_key=operation.operation_id,
                    service_entry_id=entry_map[operation.operation_id],
                    release_mode=ServiceReleaseMode.WORK_FINISH,
                )
                for operation in operations
            )
            snapshot = state.device_snapshots[rank]
            batch_result = batch_service.dispatch_batch(
                requests,
                started_at_ps,
                snapshot,
            )
            validate_batch_kernel_service_result(
                batch_result,
                requests=requests,
                common_start_ps=started_at_ps,
                input_snapshot=snapshot,
                service=batch_service,
            )
            facts_by_subject: dict[str, list[ServiceFact]] = defaultdict(list)
            for fact in batch_result.service_facts:
                facts_by_subject[fact.subject_key].append(fact)
            for operation in operations:
                subject_facts = facts_by_subject[operation.operation_id]
                started_by_op[operation.operation_id] = subject_facts[0].started_at
                completions[operation.operation_id] = subject_facts[-1].finished_at
            state.device_snapshots[rank] = batch_result.next_snapshot
            if batch_results is not None:
                batch_results.append(batch_result)
        elif service is None:
            for operation in operations:
                assert isinstance(operation.work, ComputeWork)
                assert operation.work.nominal_duration_ps is not None
                completions[operation.operation_id] = (
                    started_at_ps + operation.work.nominal_duration_ps
                )
        else:
            tasks = tuple(
                GpuTask(
                    task_id=operation.operation_id,
                    kind=(
                        GpuTaskKind.MEMORY
                        if isinstance(operation.work, ComputeWork)
                        and operation.work.flops == 0
                        and operation.work.hbm_bytes > 0
                        else GpuTaskKind.COMPUTE
                    ),
                    launch=self._kernel_launch(operation),
                )
                for operation in operations
            )
            estimate = service.estimate_concurrent(tasks)
            task_estimates = {task.task_id: task for task in estimate.tasks}
            for operation in operations:
                task = task_estimates[operation.operation_id]
                completions[operation.operation_id] = started_at_ps + _cycles_to_ps(
                    task.completion_cycle,
                    service.architecture.clock_hz,
                )

        batch_finished = max(completions.values())
        state.gpu_available[rank] = batch_finished
        if uses_hbm:
            state.hbm_available[rank] = batch_finished
        node, gpu = self.profile.node_gpu(rank)
        outcomes: dict[str, _ScheduledOperation] = {}
        for operation in operations:
            assert isinstance(operation.work, ComputeWork)
            operation_id = operation.operation_id
            op_started = started_by_op[operation_id]
            completed = completions[operation_id]
            gpu_visit = QueueVisit(
                execution_id=graph.execution_id,
                operation_id=operation_id,
                resource=ResourceRef(
                    ResourceKind.GPU_WORK_QUEUE,
                    f"node-{node}:gpu-{gpu}:work",
                ),
                submitted_at_ps=launches[operation_id].completed_at_ps,
                eligible_at_ps=eligible[operation_id],
                started_at_ps=op_started,
                finished_at_ps=completed,
                completed_at_ps=completed + self.profile.completion_delivery_ps,
                service_bytes=operation.work.hbm_bytes,
            )
            visits = [launches[operation_id], gpu_visit]
            if operation.work.hbm_bytes:
                visits.append(
                    QueueVisit(
                        execution_id=graph.execution_id,
                        operation_id=operation_id,
                        resource=ResourceRef(
                            ResourceKind.HBM_QUEUE,
                            f"node-{node}:gpu-{gpu}:hbm",
                        ),
                        submitted_at_ps=launches[operation_id].completed_at_ps,
                        eligible_at_ps=eligible[operation_id],
                        started_at_ps=op_started,
                        finished_at_ps=completed,
                        completed_at_ps=completed,
                        service_bytes=operation.work.hbm_bytes,
                    )
                )
            logical_completed = gpu_visit.completed_at_ps
            causal_witness = ready_data[operation_id][1][rank]
            outcomes[operation_id] = _ScheduledOperation(
                operation=operation,
                logical_completed_at_ps=logical_completed,
                physical_completed_at_ps=logical_completed,
                participant_completed_at_ps={rank: logical_completed},
                participant_paths={
                    rank: [launches[operation_id], gpu_visit],
                },
                participant_causal_witnesses={rank: causal_witness},
                visits=visits,
                logical_paths=[[launches[operation_id], gpu_visit]],
                eligible_at_ps=eligible[operation_id],
                critical_predecessor_id=(
                    None
                    if causal_witness is None
                    else causal_witness.predecessor_id
                ),
                critical_predecessor_completed_at_ps=(
                    None
                    if causal_witness is None
                    else causal_witness.completed_at_ps
                ),
            )
        return outcomes

    def _copy_candidates(
        self,
        direction: CopyDirection,
    ) -> tuple[CopyEngineServiceModel, ...]:
        return tuple(
            engine
            for engine in self.profile.copy_engines
            if direction in engine.engine.directions
        )

    def _schedule_noncompute(
        self,
        graph: ExecutionGraph,
        operation: ExecutionOperation,
        by_rank: dict[int, int],
        causal_witnesses: dict[int, _CausalWitness | None],
        eligible_at_ps: int,
        launch: QueueVisit,
        tags: Mapping[str, tuple[int, ...]],
        collective_plans: Mapping[str, CollectivePlan],
        state: _RuntimeState,
        wqe_authority: AtlahsWqeLedger | NativeRnicTransaction,
        control_base_tag: int,
        *,
        pending_kv: _PendingKvAccounting | None = None,
    ) -> _ScheduledOperation:
        kv = pending_kv if pending_kv is not None else self._pending_kv
        copy_work: DmaWork | None = None
        if isinstance(operation.work, DmaWork):
            copy_work = operation.work
        elif isinstance(operation.work, KvCacheWork) and kv is not None:
            copy_work = kv.copies.get(operation.operation_id)
        if copy_work is not None:
            causal_witness = _completion_causal_witness(
                by_rank,
                causal_witnesses,
            )
            return self._schedule_dma(
                graph,
                operation,
                copy_work,
                max(by_rank.values()),
                causal_witness,
                launch,
                state,
            )
        if isinstance(operation.work, KvCacheWork):
            demand_bytes = 0
            if kv is not None:
                destination_rank = kv.sends.get(operation.operation_id)
                if destination_rank is not None:
                    return self._schedule_kv_send(
                        graph,
                        operation,
                        destination_rank,
                        by_rank,
                        causal_witnesses,
                        launch,
                        state,
                        wqe_authority,
                        control_base_tag,
                    )
                demand_bytes = kv.bytes_by_operation.get(operation.operation_id, 0)
            if demand_bytes:
                return self._schedule_kv_traffic(
                    graph,
                    operation,
                    by_rank[operation.rank],
                    causal_witnesses[operation.rank],
                    eligible_at_ps,
                    launch,
                    state,
                    demand_bytes,
                )
            completed = max(launch.completed_at_ps, by_rank[operation.rank])
            causal_witness = causal_witnesses[operation.rank]
            return _ScheduledOperation(
                operation=operation,
                logical_completed_at_ps=completed,
                physical_completed_at_ps=completed,
                participant_completed_at_ps={operation.rank: completed},
                participant_paths={operation.rank: [launch]},
                participant_causal_witnesses={operation.rank: causal_witness},
                visits=[launch],
                logical_paths=[[launch]],
                eligible_at_ps=eligible_at_ps,
                critical_predecessor_id=(
                    None
                    if causal_witness is None
                    else causal_witness.predecessor_id
                ),
                critical_predecessor_completed_at_ps=(
                    None
                    if causal_witness is None
                    else causal_witness.completed_at_ps
                ),
            )
        if isinstance(operation.work, ControlWork):
            return self._schedule_control(
                graph,
                operation,
                by_rank,
                causal_witnesses,
                launch,
                state,
                wqe_authority,
                control_base_tag,
            )
        if isinstance(operation.work, CollectiveWork):
            return self._schedule_collective(
                graph,
                operation,
                by_rank,
                causal_witnesses,
                launch,
                tags[operation.operation_id],
                collective_plans.get(operation.operation_id),
                state,
                wqe_authority,
            )
        raise AssertionError("preflight accepted unsupported work")

    def _schedule_kv_traffic(
        self,
        graph: ExecutionGraph,
        operation: ExecutionOperation,
        ready_at_ps: int,
        causal_witness: _CausalWitness | None,
        eligible_at_ps: int,
        launch: QueueVisit,
        state: _RuntimeState,
        demand_bytes: int,
    ) -> _ScheduledOperation:
        """Serve one KV read or write from the rank's HBM queue.

        The byte count is the graph's declared ``KvCacheWork.byte_count``,
        validated by the KV lifecycle ledger and projected into
        ``KvServiceDemand.byte_count`` before resource scheduling. A lifecycle
        stream that the ledger refuses cannot reach a resource. Service is the
        exact serialization of those bytes at the profile's HBM rate, which is
        the floor no memory system beats; the visit is attributed to ``kv_ps``.
        """

        assert isinstance(operation.work, KvCacheWork)
        rank = operation.rank
        node, gpu = self.profile.node_gpu(rank)
        ready_at_ps = max(launch.completed_at_ps, ready_at_ps)
        started_at_ps = max(ready_at_ps, state.hbm_available.get(rank, 0))
        finished_at_ps = started_at_ps + serialization_ps(
            demand_bytes,
            self.profile.hbm_rate_bps,
        )
        completed_at_ps = finished_at_ps + self.profile.completion_delivery_ps
        state.hbm_available[rank] = finished_at_ps
        hbm_visit = QueueVisit(
            execution_id=graph.execution_id,
            operation_id=operation.operation_id,
            resource=ResourceRef(
                ResourceKind.HBM_QUEUE,
                f"node-{node}:gpu-{gpu}:hbm",
            ),
            submitted_at_ps=launch.completed_at_ps,
            eligible_at_ps=ready_at_ps,
            started_at_ps=started_at_ps,
            finished_at_ps=finished_at_ps,
            completed_at_ps=completed_at_ps,
            service_bytes=demand_bytes,
        )
        return _ScheduledOperation(
            operation=operation,
            logical_completed_at_ps=completed_at_ps,
            physical_completed_at_ps=completed_at_ps,
            participant_completed_at_ps={rank: completed_at_ps},
            participant_paths={rank: [launch, hbm_visit]},
            participant_causal_witnesses={rank: causal_witness},
            visits=[launch, hbm_visit],
            logical_paths=[[launch, hbm_visit]],
            eligible_at_ps=eligible_at_ps,
            critical_predecessor_id=(
                None if causal_witness is None else causal_witness.predecessor_id
            ),
            critical_predecessor_completed_at_ps=(
                None if causal_witness is None else causal_witness.completed_at_ps
            ),
        )

    def _schedule_kv_send(
        self,
        graph: ExecutionGraph,
        operation: ExecutionOperation,
        destination_rank: int,
        readiness: dict[int, int],
        causal_witnesses: dict[int, _CausalWitness | None],
        launch: QueueVisit,
        state: _RuntimeState,
        wqe_authority: AtlahsWqeLedger | NativeRnicTransaction,
        goal_tag: int,
    ) -> _ScheduledOperation:
        """Send the blocks of one KV transfer to another GPU.

        It is the send that a collective or a control message uses: the NVLink
        port of this GPU inside a node, one WQE of its rank to another node. It
        starts when both ranks are ready, and both have the blocks at its end.
        """

        work = operation.work
        assert isinstance(work, KvCacheWork)
        eligible_at_ps = max(readiness.values())
        transfer = self._schedule_semantic_send(
            graph=graph,
            operation=operation,
            source_rank=operation.rank,
            destination_rank=destination_rank,
            payload_bytes=work.byte_count,
            goal_tag=goal_tag,
            extent_index=0,
            channel_id="kv:transfer",
            submitted_at_ps=launch.completed_at_ps,
            eligible_at_ps=eligible_at_ps,
            nccl_command_id=None,
            state=state,
            wqe_authority=wqe_authority,
        )
        completed_at_ps = transfer.completed_at_ps
        causal_witness = _completion_causal_witness(readiness, causal_witnesses)
        path = [launch, *transfer.visits]
        return _ScheduledOperation(
            operation=operation,
            logical_completed_at_ps=completed_at_ps,
            physical_completed_at_ps=completed_at_ps,
            participant_completed_at_ps=dict.fromkeys(readiness, completed_at_ps),
            participant_paths={rank: list(path) for rank in readiness},
            participant_causal_witnesses=dict.fromkeys(readiness, causal_witness),
            visits=path,
            logical_paths=[path],
            eligible_at_ps=eligible_at_ps,
            critical_predecessor_id=(
                None if causal_witness is None else causal_witness.predecessor_id
            ),
            critical_predecessor_completed_at_ps=(
                None if causal_witness is None else causal_witness.completed_at_ps
            ),
            wqes=[] if transfer.projection is None else [transfer.projection],
        )

    def _schedule_dma(
        self,
        graph: ExecutionGraph,
        operation: ExecutionOperation,
        work: DmaWork,
        eligible_at_ps: int,
        causal_witness: _CausalWitness | None,
        launch: QueueVisit,
        state: _RuntimeState,
    ) -> _ScheduledOperation:
        """Move bytes with a copy engine of the operation's GPU.

        ``work`` is the operation's own descriptor, or the one of a KV swap or
        transfer that a copy engine serves.
        """

        from simllm.compute import CopyTransfer

        direction = _dma_direction(work, operation.rank)
        candidates = self._copy_candidates(direction)
        transfer = None
        if work.byte_count > 0:
            transfer = CopyTransfer(
                transfer_id=work.descriptor_id,
                direction=direction,
                bytes=work.byte_count,
                source=work.source,
                destination=work.destination,
            )
        choices: list[tuple[int, int, CopyEngineServiceModel, int]] = []
        for index, engine in enumerate(candidates):
            started = max(
                eligible_at_ps,
                state.copy_available.get((operation.rank, engine.engine_id), 0),
                state.hbm_available.get(operation.rank, 0),
            )
            duration = 0 if transfer is None else engine.estimate(transfer).duration_ps
            choices.append((started, index, engine, duration))
        started_at_ps, _, engine, duration_ps = min(choices, key=lambda item: item[:2])
        finished_at_ps = started_at_ps + duration_ps
        completed_at_ps = finished_at_ps + self.profile.completion_delivery_ps
        state.copy_available[(operation.rank, engine.engine_id)] = finished_at_ps
        state.hbm_available[operation.rank] = finished_at_ps
        node, gpu = self.profile.node_gpu(operation.rank)
        copy_visit = QueueVisit(
            execution_id=graph.execution_id,
            operation_id=operation.operation_id,
            resource=ResourceRef(
                ResourceKind.COPY_ENGINE,
                f"node-{node}:gpu-{gpu}:copy:{engine.engine_id}",
            ),
            submitted_at_ps=launch.completed_at_ps,
            eligible_at_ps=eligible_at_ps,
            started_at_ps=started_at_ps,
            finished_at_ps=finished_at_ps,
            completed_at_ps=completed_at_ps,
            service_bytes=work.byte_count,
        )
        hbm_visit = QueueVisit(
            execution_id=graph.execution_id,
            operation_id=operation.operation_id,
            resource=ResourceRef(
                ResourceKind.HBM_QUEUE,
                f"node-{node}:gpu-{gpu}:hbm",
            ),
            submitted_at_ps=launch.completed_at_ps,
            eligible_at_ps=eligible_at_ps,
            started_at_ps=started_at_ps,
            finished_at_ps=finished_at_ps,
            completed_at_ps=finished_at_ps,
            service_bytes=work.byte_count,
        )
        participant_ranks = {operation.rank}
        for endpoint_kind, endpoint_rank in _dma_endpoints(work, operation.rank):
            if endpoint_kind == "device":
                assert endpoint_rank is not None
                participant_ranks.add(endpoint_rank)
        return _ScheduledOperation(
            operation=operation,
            logical_completed_at_ps=completed_at_ps,
            physical_completed_at_ps=completed_at_ps,
            participant_completed_at_ps={
                rank: completed_at_ps for rank in participant_ranks
            },
            participant_paths={
                rank: [launch, copy_visit] for rank in participant_ranks
            },
            participant_causal_witnesses={
                rank: causal_witness for rank in participant_ranks
            },
            visits=[launch, copy_visit, hbm_visit],
            logical_paths=[[launch, copy_visit]],
            eligible_at_ps=eligible_at_ps,
            critical_predecessor_id=(
                None if causal_witness is None else causal_witness.predecessor_id
            ),
            critical_predecessor_completed_at_ps=(
                None if causal_witness is None else causal_witness.completed_at_ps
            ),
        )

    def _schedule_control(
        self,
        graph: ExecutionGraph,
        operation: ExecutionOperation,
        readiness: dict[int, int],
        causal_witnesses: dict[int, _CausalWitness | None],
        launch: QueueVisit,
        state: _RuntimeState,
        wqe_authority: AtlahsWqeLedger | NativeRnicTransaction,
        control_base_tag: int,
    ) -> _ScheduledOperation:
        work = operation.work
        assert isinstance(work, ControlWork)
        rank = operation.rank
        eligible_at_ps = readiness[rank]
        node, gpu = self.profile.node_gpu(rank)
        started_at_ps = max(eligible_at_ps, state.control_available.get(rank, 0))
        finished_at_ps = started_at_ps + self.profile.control_service_ps
        control_visit = QueueVisit(
            execution_id=graph.execution_id,
            operation_id=operation.operation_id,
            resource=ResourceRef(
                ResourceKind.CONTROL_QUEUE,
                f"node-{node}:gpu-{gpu}:control",
            ),
            submitted_at_ps=launch.completed_at_ps,
            eligible_at_ps=eligible_at_ps,
            started_at_ps=started_at_ps,
            finished_at_ps=finished_at_ps,
            completed_at_ps=finished_at_ps,
            service_bytes=work.payload_bytes,
        )
        state.control_available[rank] = finished_at_ps
        visits = [launch, control_visit]
        physical_paths: list[list[QueueVisit]] = [[launch, control_visit]]
        wqes: list[WqeLifecycleProjection] = []
        physical_completed = control_visit.completed_at_ps
        participant_completed = {rank: control_visit.completed_at_ps}
        participant_paths = {rank: [launch, control_visit]}
        participant_segment_witnesses = {rank: causal_witnesses[rank]}
        physical_path_witnesses = [causal_witnesses[rank]]
        for extent_index, destination in enumerate(work.destination_ranks):
            if destination == rank:
                continue
            tag = control_base_tag + extent_index
            transfer = self._schedule_semantic_send(
                graph=graph,
                operation=operation,
                source_rank=rank,
                destination_rank=destination,
                payload_bytes=work.payload_bytes,
                goal_tag=tag,
                extent_index=extent_index,
                channel_id=f"control:{work.message}",
                submitted_at_ps=control_visit.completed_at_ps,
                eligible_at_ps=max(
                    control_visit.completed_at_ps,
                    readiness[destination],
                ),
                nccl_command_id=None,
                state=state,
                wqe_authority=wqe_authority,
            )
            transfer_witness = _select_causal_witness(
                (control_visit.completed_at_ps, causal_witnesses[rank]),
                (readiness[destination], causal_witnesses[destination]),
            )
            visits.extend(transfer.visits)
            physical_paths.append([launch, control_visit, *transfer.visits])
            physical_path_witnesses.append(transfer_witness)
            physical_completed = max(physical_completed, transfer.completed_at_ps)
            prev_dest_completed = participant_completed.get(destination, -1)
            if transfer.completed_at_ps >= prev_dest_completed:
                participant_completed[destination] = transfer.completed_at_ps
                participant_paths[destination] = [
                    launch,
                    control_visit,
                    *transfer.visits,
                ]
                participant_segment_witnesses[destination] = transfer_witness
            if transfer.projection is not None:
                wqes.append(transfer.projection)
        if work.mode is ControlMode.SYNCHRONOUS:
            logical_completed = physical_completed
            logical_paths = physical_paths
            selected_path_index = _logical_path_index(physical_paths)
            causal_witness = physical_path_witnesses[selected_path_index]
        else:
            logical_completed = control_visit.completed_at_ps
            logical_paths = [[launch, control_visit]]
            causal_witness = causal_witnesses[rank]
        participant_completed[rank] = logical_completed
        return _ScheduledOperation(
            operation=operation,
            logical_completed_at_ps=logical_completed,
            physical_completed_at_ps=physical_completed,
            participant_completed_at_ps=participant_completed,
            participant_paths=participant_paths,
            participant_causal_witnesses=participant_segment_witnesses,
            visits=visits,
            logical_paths=logical_paths,
            eligible_at_ps=eligible_at_ps,
            critical_predecessor_id=(
                None if causal_witness is None else causal_witness.predecessor_id
            ),
            critical_predecessor_completed_at_ps=(
                None if causal_witness is None else causal_witness.completed_at_ps
            ),
            wqes=wqes,
        )

    def _schedule_collective(
        self,
        graph: ExecutionGraph,
        operation: ExecutionOperation,
        readiness: dict[int, int],
        causal_witnesses: dict[int, _CausalWitness | None],
        launch: QueueVisit,
        goal_tags: tuple[int, ...],
        plan: CollectivePlan | None,
        state: _RuntimeState,
        wqe_authority: AtlahsWqeLedger | NativeRnicTransaction,
    ) -> _ScheduledOperation:
        work = operation.work
        assert isinstance(work, CollectiveWork)
        if plan is not None:
            return self._schedule_collective_plan(
                graph,
                operation,
                readiness,
                causal_witnesses,
                launch,
                plan,
                state,
                wqe_authority,
            )
        command_id = (
            "nccl-command:"
            f"{_escape_id(graph.execution_id)}:{_escape_id(operation.operation_id)}"
        )
        channel = work.channel_hint or "default"
        visits: list[QueueVisit] = [launch]
        paths: list[list[QueueVisit]] = []
        path_witnesses: list[_CausalWitness | None] = []
        wqes: list[WqeLifecycleProjection] = []
        participant_completed = dict(readiness)
        participant_witnesses = dict(causal_witnesses)
        participant_paths = {rank: [launch] for rank in readiness}
        extent_index = 0

        if work.collective == "all-reduce" and work.algorithm_hint == "ring":
            world = len(work.ranks)
            frontier = {
                rank: max(launch.completed_at_ps, readiness[rank])
                for rank in work.ranks
            }
            frontier_witnesses = dict(causal_witnesses)
            frontier_paths = {rank: [launch] for rank in work.ranks}
            if world >= 2 and work.payload_bytes > 0:
                frontier = dict(readiness)
                for round_index, goal_tag in enumerate(goal_tags):
                    round_records: list[
                        tuple[
                            int,
                            int,
                            _SemanticSendSchedule,
                            list[QueueVisit],
                            _CausalWitness | None,
                        ]
                    ] = []
                    for index, source_rank in enumerate(work.ranks):
                        shard_bytes = (
                            ring_shard_bytes(
                                work.payload_bytes, world, index, round_index
                            )
                            if self.profile.allow_ring_remainder_chunking
                            else work.payload_bytes // world
                        )
                        if shard_bytes == 0:
                            continue
                        destination_rank = work.ranks[(index + 1) % world]
                        channel_visit = self._schedule_nccl_channel(
                            graph,
                            operation,
                            source_rank,
                            channel,
                            launch.completed_at_ps,
                            frontier[source_rank],
                            state,
                        )
                        transfer = self._schedule_semantic_send(
                            graph=graph,
                            operation=operation,
                            source_rank=source_rank,
                            destination_rank=destination_rank,
                            payload_bytes=shard_bytes,
                            goal_tag=goal_tag,
                            extent_index=extent_index,
                            channel_id=f"{channel}:round-{round_index}",
                            submitted_at_ps=channel_visit.completed_at_ps,
                            eligible_at_ps=max(
                                channel_visit.completed_at_ps,
                                frontier[destination_rank],
                            ),
                            nccl_command_id=command_id,
                            state=state,
                            wqe_authority=wqe_authority,
                        )
                        transfer_witness = _select_causal_witness(
                            (
                                channel_visit.completed_at_ps,
                                frontier_witnesses[source_rank],
                            ),
                            (
                                frontier[destination_rank],
                                frontier_witnesses[destination_rank],
                            ),
                        )
                        extent_index += 1
                        visits.append(channel_visit)
                        visits.extend(transfer.visits)
                        source_path = [
                            *frontier_paths[source_rank],
                            channel_visit,
                            *transfer.visits,
                        ]
                        if transfer.projection is not None:
                            wqes.append(transfer.projection)
                        round_records.append(
                            (
                                source_rank,
                                destination_rank,
                                transfer,
                                source_path,
                                transfer_witness,
                            )
                        )
                    next_frontier = dict(frontier)
                    next_frontier_witnesses = dict(frontier_witnesses)
                    next_frontier_paths = dict(frontier_paths)
                    for (
                        source_rank,
                        destination_rank,
                        transfer,
                        source_path,
                        transfer_witness,
                    ) in round_records:
                        for rank in (source_rank, destination_rank):
                            next_frontier_witnesses[rank] = _select_causal_witness(
                                (
                                    next_frontier[rank],
                                    next_frontier_witnesses[rank],
                                ),
                                (transfer.completed_at_ps, transfer_witness),
                            )
                            if transfer.completed_at_ps >= next_frontier[rank]:
                                next_frontier[rank] = transfer.completed_at_ps
                                next_frontier_paths[rank] = source_path
                    frontier = next_frontier
                    frontier_witnesses = next_frontier_witnesses
                    frontier_paths = next_frontier_paths
            participant_completed = frontier
            participant_witnesses = frontier_witnesses
            participant_paths = frontier_paths
            paths = list(frontier_paths.values())
            path_witnesses = list(frontier_witnesses.values())
        elif work.collective == "all-to-allv" and work.algorithm_hint == "pairwise":
            goal_tag = goal_tags[0]
            if work.pair_payload_bytes:
                pair_payloads = work.pair_payload_bytes
            else:
                pair_payloads = tuple(
                    (source_rank, destination_rank, work.payload_bytes)
                    for source_rank in work.ranks
                    for destination_rank in work.ranks
                    if source_rank != destination_rank
                )
            for source_rank, destination_rank, payload_bytes in pair_payloads:
                channel_visit = self._schedule_nccl_channel(
                    graph,
                    operation,
                    source_rank,
                    channel,
                    launch.completed_at_ps,
                    readiness[source_rank],
                    state,
                )
                transfer = self._schedule_semantic_send(
                    graph=graph,
                    operation=operation,
                    source_rank=source_rank,
                    destination_rank=destination_rank,
                    payload_bytes=payload_bytes,
                    goal_tag=goal_tag,
                    extent_index=extent_index,
                    channel_id=channel,
                    submitted_at_ps=channel_visit.completed_at_ps,
                    eligible_at_ps=max(
                        channel_visit.completed_at_ps,
                        readiness[destination_rank],
                    ),
                    nccl_command_id=command_id,
                    state=state,
                    wqe_authority=wqe_authority,
                )
                transfer_witness = _select_causal_witness(
                    (
                        channel_visit.completed_at_ps,
                        causal_witnesses[source_rank],
                    ),
                    (
                        readiness[destination_rank],
                        causal_witnesses[destination_rank],
                    ),
                )
                extent_index += 1
                visits.append(channel_visit)
                visits.extend(transfer.visits)
                paths.append([launch, channel_visit, *transfer.visits])
                path_witnesses.append(transfer_witness)
                if transfer.projection is not None:
                    wqes.append(transfer.projection)
                for rank in (source_rank, destination_rank):
                    participant_witnesses[rank] = _select_causal_witness(
                        (
                            participant_completed[rank],
                            participant_witnesses[rank],
                        ),
                        (transfer.completed_at_ps, transfer_witness),
                    )
                    if transfer.completed_at_ps >= participant_completed[rank]:
                        participant_paths[rank] = [
                            launch,
                            channel_visit,
                            *transfer.visits,
                        ]
                participant_completed[source_rank] = max(
                    participant_completed[source_rank], transfer.completed_at_ps
                )
                participant_completed[destination_rank] = max(
                    participant_completed[destination_rank], transfer.completed_at_ps
                )
        else:
            raise AssertionError("collective tag preflight accepted an unsupported algorithm")

        logical_completed = max(participant_completed.values())
        completion_causal_witness = _completion_causal_witness(
            participant_completed,
            participant_witnesses,
        )
        if not paths:
            paths = [[launch]]
            path_witnesses = [completion_causal_witness]
        selected_path_index = _logical_path_index(paths)
        if paths[selected_path_index][-1].completed_at_ps == logical_completed:
            causal_witness = path_witnesses[selected_path_index]
        else:
            causal_witness = completion_causal_witness
        return _ScheduledOperation(
            operation=operation,
            logical_completed_at_ps=logical_completed,
            physical_completed_at_ps=logical_completed,
            participant_completed_at_ps=participant_completed,
            participant_paths=participant_paths,
            participant_causal_witnesses=participant_witnesses,
            visits=visits,
            logical_paths=paths,
            eligible_at_ps=min(readiness.values()),
            critical_predecessor_id=(
                None if causal_witness is None else causal_witness.predecessor_id
            ),
            critical_predecessor_completed_at_ps=(
                None if causal_witness is None else causal_witness.completed_at_ps
            ),
            nccl_command_id=command_id,
            wqes=wqes,
        )

    def _schedule_collective_plan(
        self,
        graph: ExecutionGraph,
        operation: ExecutionOperation,
        readiness: dict[int, int],
        causal_witnesses: dict[int, _CausalWitness | None],
        launch: QueueVisit,
        plan: CollectivePlan,
        state: _RuntimeState,
        wqe_authority: AtlahsWqeLedger | NativeRnicTransaction,
    ) -> _ScheduledOperation:
        """Schedule only the actions and extents declared by ``plan``."""

        command_id = (
            "nccl-command:"
            f"{_escape_id(graph.execution_id)}:{_escape_id(operation.operation_id)}"
        )
        action_by_id = {action.action_id: action for action in plan.actions}
        round_by_index = {round_.round_index: round_ for round_ in plan.rounds}
        action_completed: dict[str, int] = {}
        action_witnesses: dict[str, _CausalWitness | None] = {}
        action_paths: dict[str, list[QueueVisit]] = {}
        visits: list[QueueVisit] = [launch]
        wqes: list[WqeLifecycleProjection] = []

        def action_ready(
            action_id: str,
        ) -> tuple[int, _CausalWitness | None, list[QueueVisit]]:
            action = action_by_id[action_id]
            candidates = [
                (
                    readiness[action.rank],
                    causal_witnesses[action.rank],
                    [launch],
                )
            ]
            candidates.extend(
                (
                    action_completed[dependency],
                    action_witnesses[dependency],
                    action_paths[dependency],
                )
                for dependency in action.depends_on
            )
            return max(
                candidates,
                key=lambda candidate: (
                    candidate[0],
                    candidate[1] is not None,
                    (
                        -1
                        if candidate[1] is None
                        else candidate[1].completed_at_ps
                    ),
                    (
                        ""
                        if candidate[1] is None
                        else candidate[1].predecessor_id
                    ),
                ),
            )

        for extent_index, extent in enumerate(plan.extents):
            round_ = round_by_index[extent.round_index]
            send_ready, send_witness, send_path = action_ready(
                extent.send_action_id
            )
            receive_ready, receive_witness, _ = action_ready(
                extent.receive_action_id
            )
            channel_visit = self._schedule_nccl_channel(
                graph,
                operation,
                extent.source_rank,
                plan.channel_id,
                launch.completed_at_ps,
                send_ready,
                state,
            )
            transfer = self._schedule_semantic_send(
                graph=graph,
                operation=operation,
                source_rank=extent.source_rank,
                destination_rank=extent.destination_rank,
                payload_bytes=extent.payload_bytes,
                goal_tag=round_.tag,
                extent_index=extent_index,
                channel_id=round_.channel_id,
                submitted_at_ps=channel_visit.completed_at_ps,
                eligible_at_ps=max(
                    channel_visit.completed_at_ps,
                    receive_ready,
                ),
                nccl_command_id=command_id,
                state=state,
                wqe_authority=wqe_authority,
            )
            transfer_witness = _select_causal_witness(
                (channel_visit.completed_at_ps, send_witness),
                (receive_ready, receive_witness),
            )
            path = [*send_path, channel_visit, *transfer.visits]
            visits.append(channel_visit)
            visits.extend(transfer.visits)
            if transfer.projection is not None:
                wqes.append(transfer.projection)
            for action_id in (
                extent.send_action_id,
                extent.receive_action_id,
            ):
                action_completed[action_id] = transfer.completed_at_ps
                action_witnesses[action_id] = transfer_witness
                action_paths[action_id] = path

        participant_completed = {}
        participant_witnesses = {}
        participant_paths = {}
        paths = []
        path_witnesses = []
        for rank, terminal_action_ids in plan.terminal_action_ids:
            candidates = [
                (
                    readiness[rank],
                    causal_witnesses[rank],
                    [launch],
                )
            ]
            candidates.extend(
                (
                    action_completed[action_id],
                    action_witnesses[action_id],
                    action_paths[action_id],
                )
                for action_id in terminal_action_ids
            )
            completed, witness, path = max(
                candidates,
                key=lambda candidate: (
                    candidate[0],
                    candidate[1] is not None,
                    (
                        -1
                        if candidate[1] is None
                        else candidate[1].completed_at_ps
                    ),
                    (
                        ""
                        if candidate[1] is None
                        else candidate[1].predecessor_id
                    ),
                ),
            )
            if path[-1].completed_at_ps < completed:
                node, gpu = self.profile.node_gpu(rank)
                gate_visit = QueueVisit(
                    execution_id=graph.execution_id,
                    operation_id=operation.operation_id,
                    resource=ResourceRef(
                        ResourceKind.NCCL_CHANNEL,
                        f"node-{node}:gpu-{gpu}:nccl:{plan.channel_id}",
                    ),
                    submitted_at_ps=launch.completed_at_ps,
                    eligible_at_ps=completed,
                    started_at_ps=completed,
                    finished_at_ps=completed,
                    completed_at_ps=completed,
                    service_bytes=0,
                )
                visits.append(gate_visit)
                path = [*path, gate_visit]
            participant_completed[rank] = completed
            participant_witnesses[rank] = witness
            participant_paths[rank] = path
            paths.append(path)
            path_witnesses.append(witness)

        logical_completed = max(participant_completed.values())
        completion_causal_witness = _completion_causal_witness(
            participant_completed,
            participant_witnesses,
        )
        selected_path_index = _logical_path_index(paths)
        if paths[selected_path_index][-1].completed_at_ps == logical_completed:
            causal_witness = path_witnesses[selected_path_index]
        else:
            causal_witness = completion_causal_witness
        return _ScheduledOperation(
            operation=operation,
            logical_completed_at_ps=logical_completed,
            physical_completed_at_ps=logical_completed,
            participant_completed_at_ps=participant_completed,
            participant_paths=participant_paths,
            participant_causal_witnesses=participant_witnesses,
            visits=visits,
            logical_paths=paths,
            eligible_at_ps=min(readiness.values()),
            critical_predecessor_id=(
                None if causal_witness is None else causal_witness.predecessor_id
            ),
            critical_predecessor_completed_at_ps=(
                None if causal_witness is None else causal_witness.completed_at_ps
            ),
            nccl_command_id=command_id,
            wqes=wqes,
        )

    def _schedule_nccl_channel(
        self,
        graph: ExecutionGraph,
        operation: ExecutionOperation,
        rank: int,
        channel: str,
        submitted_at_ps: int,
        eligible_at_ps: int,
        state: _RuntimeState,
    ) -> QueueVisit:
        key = (rank, channel)
        started_at_ps = max(eligible_at_ps, state.nccl_available.get(key, 0))
        finished_at_ps = started_at_ps + self.profile.nccl_channel_service_ps
        state.nccl_available[key] = finished_at_ps
        node, gpu = self.profile.node_gpu(rank)
        return QueueVisit(
            execution_id=graph.execution_id,
            operation_id=operation.operation_id,
            resource=ResourceRef(
                ResourceKind.NCCL_CHANNEL,
                f"node-{node}:gpu-{gpu}:nccl:{channel}",
            ),
            submitted_at_ps=submitted_at_ps,
            eligible_at_ps=eligible_at_ps,
            started_at_ps=started_at_ps,
            finished_at_ps=finished_at_ps,
            completed_at_ps=finished_at_ps,
        )

    def _schedule_semantic_send(
        self,
        *,
        graph: ExecutionGraph,
        operation: ExecutionOperation,
        source_rank: int,
        destination_rank: int,
        payload_bytes: int,
        goal_tag: int,
        extent_index: int,
        channel_id: str,
        submitted_at_ps: int,
        eligible_at_ps: int,
        nccl_command_id: str | None,
        state: _RuntimeState,
        wqe_authority: AtlahsWqeLedger | NativeRnicTransaction,
    ) -> _SemanticSendSchedule:
        source_node, source_gpu = self.profile.node_gpu(source_rank)
        destination_node, _ = self.profile.node_gpu(destination_rank)
        if source_node == destination_node:
            started_at_ps = max(
                eligible_at_ps,
                state.nvlink_available.get(source_rank, 0),
            )
            finished_at_ps = started_at_ps + serialization_ps(
                payload_bytes,
                self.profile.nvlink_rate_bps,
            )
            completed_at_ps = finished_at_ps + self.profile.completion_delivery_ps
            state.nvlink_available[source_rank] = finished_at_ps
            return _SemanticSendSchedule(
                visits=(
                    QueueVisit(
                        execution_id=graph.execution_id,
                        operation_id=operation.operation_id,
                        resource=ResourceRef(
                            ResourceKind.NVLINK,
                            f"node-{source_node}:gpu-{source_gpu}:nvlink",
                        ),
                        submitted_at_ps=submitted_at_ps,
                        eligible_at_ps=eligible_at_ps,
                        started_at_ps=started_at_ps,
                        finished_at_ps=finished_at_ps,
                        completed_at_ps=completed_at_ps,
                        service_bytes=payload_bytes,
                    ),
                ),
                projection=None,
            )

        submission = SemanticWqeSubmission(
            execution_id=graph.execution_id,
            operation_id=operation.operation_id,
            source_rank=source_rank,
            destination_rank=destination_rank,
            payload_bytes=payload_bytes,
            goal_tag=goal_tag,
            extent_index=extent_index,
            channel_id=channel_id,
            submitted_at_ps=submitted_at_ps,
            eligible_at_ps=eligible_at_ps,
            class_label=operation.priority,
            nccl_command_id=nccl_command_id,
        )
        projection = wqe_authority.submit(submission)
        self._validate_wqe_projection(submission, projection)
        return _SemanticSendSchedule(
            visits=self._native_wqe_visits(projection),
            projection=projection,
        )

    @staticmethod
    def _native_wqe_visits(
        projection: WqeLifecycleProjection,
    ) -> tuple[QueueVisit, ...]:
        if isinstance(projection, ReceiverIngressWqeProjection):
            return (
                QueueVisit(
                    execution_id=projection.execution_id,
                    operation_id=projection.operation_id,
                    resource=ResourceRef(ResourceKind.NIC_SEND_QUEUE, projection.sq_id),
                    submitted_at_ps=projection.submitted_at_ps,
                    eligible_at_ps=projection.eligible_at_ps,
                    started_at_ps=projection.source_ready_at_ps,
                    finished_at_ps=projection.source_ready_at_ps,
                    completed_at_ps=projection.source_ready_at_ps,
                    subject_object_id=projection.wqe_id,
                    stage="coarse_source_admission",
                ),
                QueueVisit(
                    execution_id=projection.execution_id,
                    operation_id=projection.operation_id,
                    resource=ResourceRef(ResourceKind.NIC_RECEIVE_QUEUE, projection.rq_id),
                    submitted_at_ps=projection.submitted_at_ps,
                    eligible_at_ps=projection.source_ready_at_ps,
                    started_at_ps=projection.started_at_ps,
                    finished_at_ps=projection.finished_at_ps,
                    completed_at_ps=projection.completed_at_ps,
                    service_bytes=projection.payload_bytes,
                    subject_object_id=projection.wqe_id,
                    stage="coarse_receiver_service",
                ),
            )
        if projection.doorbell_started_at_ps is None:
            return (
                QueueVisit(
                    execution_id=projection.execution_id,
                    operation_id=projection.operation_id,
                    resource=ResourceRef(ResourceKind.NIC, projection.rnic_id),
                    submitted_at_ps=projection.submitted_at_ps,
                    eligible_at_ps=projection.eligible_at_ps,
                    started_at_ps=projection.started_at_ps,
                    finished_at_ps=projection.finished_at_ps,
                    completed_at_ps=projection.completed_at_ps,
                    service_bytes=projection.payload_bytes,
                    subject_object_id=projection.wqe_id,
                ),
            )

        assert projection.doorbell_completed_at_ps is not None
        assert projection.network_eligible_at_ps is not None
        assert projection.network_started_at_ps is not None
        assert projection.network_finished_at_ps is not None
        doorbell = QueueVisit(
            execution_id=projection.execution_id,
            operation_id=projection.operation_id,
            resource=ResourceRef(ResourceKind.NIC, projection.rnic_id),
            submitted_at_ps=projection.submitted_at_ps,
            eligible_at_ps=projection.doorbell_started_at_ps,
            started_at_ps=projection.doorbell_started_at_ps,
            finished_at_ps=projection.doorbell_completed_at_ps,
            completed_at_ps=projection.doorbell_completed_at_ps,
            subject_object_id=projection.wqe_id,
            stage="native_doorbell",
        )
        network = QueueVisit(
            execution_id=projection.execution_id,
            operation_id=projection.operation_id,
            resource=ResourceRef(ResourceKind.NIC, projection.rnic_id),
            submitted_at_ps=projection.submitted_at_ps,
            eligible_at_ps=projection.network_eligible_at_ps,
            started_at_ps=projection.network_started_at_ps,
            finished_at_ps=projection.network_finished_at_ps,
            completed_at_ps=projection.completed_at_ps,
            service_bytes=projection.payload_bytes,
            subject_object_id=projection.wqe_id,
            stage="native_network",
        )
        return (doorbell, network)

    def _validate_wqe_projection(
        self,
        submission: SemanticWqeSubmission,
        projection: WqeLifecycleProjection,
    ) -> None:
        if not isinstance(projection, WqeLifecycleProjection):
            raise TypeError("RNIC session must return a WqeLifecycleProjection")
        expected = {
            "execution_id": submission.execution_id,
            "operation_id": submission.operation_id,
            "source_rank": submission.source_rank,
            "destination_rank": submission.destination_rank,
            "payload_bytes": submission.payload_bytes,
            "goal_tag": submission.goal_tag,
            "extent_index": submission.extent_index,
            "channel_id": submission.channel_id,
            "nccl_command_id": submission.nccl_command_id,
        }
        for name, value in expected.items():
            if getattr(projection, name) != value:
                raise ValueError(f"WQE projection {name} disagrees with semantic submission")
        if projection.authority != self.authority_name:
            raise ValueError("WQE projection authority does not match the selected session")
        if projection.submitted_at_ps != submission.submitted_at_ps:
            raise ValueError("WQE projection changed logical submission time")
        if projection.eligible_at_ps != submission.eligible_at_ps:
            raise ValueError("WQE projection changed external eligibility time")
        if isinstance(projection, ReceiverIngressWqeProjection) != self.receiver_ingress:
            raise ValueError("WQE receiver ingress disagrees with the selected authority")
        if isinstance(projection, ReceiverIngressWqeProjection):
            source_node, source_gpu = self.profile.node_gpu(submission.source_rank)
            destination_node, destination_gpu = self.profile.node_gpu(
                submission.destination_rank
            )
            source = f"atlahs:node-{source_node}:gpu-{source_gpu}"
            destination = f"atlahs:node-{destination_node}:gpu-{destination_gpu}"
            identities = {
                "rnic_id": self.profile.rnic_id(submission.source_rank),
                "destination_rnic_id": self.profile.rnic_id(submission.destination_rank),
                "sq_id": f"{source}:sq",
                "rq_id": f"{destination}:rq",
                "cq_id": f"{source}:cq",
                "qp_id": f"{source}:qp",
            }
            for name, expected_identity in identities.items():
                if getattr(projection, name) != expected_identity:
                    raise ValueError(f"WQE receiver ingress {name} disagrees with its endpoint")

    def _completion_events(
        self,
        graph: ExecutionGraph,
        scheduled: Mapping[str, _ScheduledOperation],
        wqes: Sequence[WqeLifecycleProjection],
    ) -> tuple[CompletionEvent, ...]:
        sequenced: list[tuple[int, int, CompletionEvent]] = []
        sequence = 0

        def add(event: CompletionEvent) -> None:
            nonlocal sequence
            sequenced.append((event.timestamp_ps, sequence, event))
            sequence += 1

        for operation in graph.operations:
            outcome = scheduled[operation.operation_id]
            for visit in outcome.visits:
                if visit.subject_object_id is not None:
                    continue
                for phase, timestamp, completed_bytes in (
                    (EventPhase.SUBMITTED, visit.submitted_at_ps, None),
                    (EventPhase.QUEUED, visit.eligible_at_ps, None),
                    (EventPhase.STARTED, visit.started_at_ps, None),
                    (EventPhase.PROGRESS, visit.finished_at_ps, visit.service_bytes),
                ):
                    add(
                        CompletionEvent(
                            execution_id=graph.execution_id,
                            operation_id=operation.operation_id,
                            phase=phase,
                            timestamp_ps=timestamp,
                            resource=visit.resource,
                            completed_bytes=completed_bytes,
                        )
                    )

        for wqe in wqes:
            if isinstance(wqe, ReceiverIngressWqeProjection):
                for visit in self._native_wqe_visits(wqe):
                    for phase, timestamp, completed_bytes in (
                        (EventPhase.SUBMITTED, visit.submitted_at_ps, None),
                        (EventPhase.QUEUED, visit.eligible_at_ps, None),
                        (EventPhase.STARTED, visit.started_at_ps, None),
                        (EventPhase.PROGRESS, visit.finished_at_ps, visit.service_bytes),
                    ):
                        add(
                            CompletionEvent(
                                execution_id=graph.execution_id,
                                operation_id=wqe.operation_id,
                                phase=phase,
                                timestamp_ps=timestamp,
                                resource=visit.resource,
                                completed_bytes=completed_bytes,
                                subject_object_id=wqe.wqe_id,
                            )
                        )
                add(
                    CompletionEvent(
                        execution_id=graph.execution_id,
                        operation_id=wqe.operation_id,
                        phase=EventPhase.COMPLETED,
                        timestamp_ps=wqe.completed_at_ps,
                        resource=ResourceRef(ResourceKind.COMPLETION_QUEUE, wqe.cq_id),
                        completed_bytes=wqe.payload_bytes,
                        subject_object_id=wqe.wqe_id,
                    )
                )
                continue
            queued_at_ps = (
                wqe.network_eligible_at_ps
                if wqe.network_eligible_at_ps is not None
                else wqe.eligible_at_ps
            )
            started_at_ps = (
                wqe.network_started_at_ps
                if wqe.network_started_at_ps is not None
                else wqe.started_at_ps
            )
            finished_at_ps = (
                wqe.network_finished_at_ps
                if wqe.network_finished_at_ps is not None
                else wqe.finished_at_ps
            )
            for phase, timestamp, resource, completed_bytes in (
                (
                    EventPhase.SUBMITTED,
                    wqe.submitted_at_ps,
                    ResourceRef(ResourceKind.NIC_SEND_QUEUE, wqe.sq_id),
                    None,
                ),
                (
                    EventPhase.QUEUED,
                    queued_at_ps,
                    ResourceRef(ResourceKind.NIC, wqe.rnic_id),
                    None,
                ),
                (
                    EventPhase.STARTED,
                    started_at_ps,
                    ResourceRef(ResourceKind.NIC, wqe.rnic_id),
                    None,
                ),
                (
                    EventPhase.PROGRESS,
                    finished_at_ps,
                    ResourceRef(ResourceKind.NIC, wqe.rnic_id),
                    wqe.payload_bytes,
                ),
                (
                    EventPhase.COMPLETED,
                    wqe.completed_at_ps,
                    ResourceRef(ResourceKind.COMPLETION_QUEUE, wqe.cq_id),
                    wqe.payload_bytes,
                ),
            ):
                add(
                    CompletionEvent(
                        execution_id=graph.execution_id,
                        operation_id=wqe.operation_id,
                        phase=phase,
                        timestamp_ps=timestamp,
                        resource=resource,
                        completed_bytes=completed_bytes,
                        subject_object_id=wqe.wqe_id,
                    )
                )

        for operation in graph.operations:
            outcome = scheduled[operation.operation_id]
            final_visit = outcome.logical_paths[
                _logical_path_index(outcome.logical_paths)
            ][-1]
            add(
                CompletionEvent(
                    execution_id=graph.execution_id,
                    operation_id=operation.operation_id,
                    phase=EventPhase.COMPLETED,
                    timestamp_ps=outcome.logical_completed_at_ps,
                    resource=final_visit.resource,
                    completed_bytes=work_completed_bytes(operation),
                )
            )
        sequenced.sort(key=lambda item: (item[0], item[1]))
        return tuple(event for _, _, event in sequenced)

    @staticmethod
    def _critical_path_breakdown(
        operation_id: str,
        path: Sequence[QueueVisit],
        segment_start_ps: int,
        segment_completed_at_ps: int,
    ) -> CriticalPathBreakdown:
        if not path:
            raise ValueError("critical-path accounting requires a nonempty path")
        launch = path[0]
        cursor_ps = segment_start_ps
        launch_wait_ps = max(
            0,
            launch.started_at_ps - max(launch.eligible_at_ps, cursor_ps),
        )
        launch_service_ps = max(
            0,
            launch.finished_at_ps - max(launch.started_at_ps, cursor_ps),
        )
        launch_visibility_ps = max(
            0,
            launch.completed_at_ps - max(launch.finished_at_ps, cursor_ps),
        )
        launch_queue_ps = launch_wait_ps + launch_service_ps + launch_visibility_ps
        cursor_ps = max(cursor_ps, launch.completed_at_ps)

        device_queue_ps = 0
        service_ps = 0
        completion_delivery_ps = 0
        for visit in path[1:]:
            device_queue_ps += max(
                0,
                visit.started_at_ps - max(visit.eligible_at_ps, cursor_ps),
            )
            service_ps += max(
                0,
                visit.finished_at_ps - max(visit.started_at_ps, cursor_ps),
            )
            completion_delivery_ps += max(
                0,
                visit.completed_at_ps - max(visit.finished_at_ps, cursor_ps),
            )
            cursor_ps = max(cursor_ps, visit.completed_at_ps)

        operation_latency_ps = segment_completed_at_ps - segment_start_ps
        covered = (
            launch_queue_ps
            + device_queue_ps
            + service_ps
            + completion_delivery_ps
        )
        external_dependency_ps = operation_latency_ps - covered
        if external_dependency_ps < 0:
            raise ValueError(
                f"operation {operation_id!r} has overlapping visits on its "
                "selected additive critical path"
            )
        return CriticalPathBreakdown(
            launch_queue_ps=launch_queue_ps,
            device_queue_ps=device_queue_ps,
            service_ps=service_ps,
            completion_delivery_ps=completion_delivery_ps,
            external_dependency_ps=external_dependency_ps,
            operation_latency_ps=operation_latency_ps,
            critical_path_queue_ps=launch_wait_ps + device_queue_ps,
        )

    def _runtime_report(
        self,
        graph: ExecutionGraph,
        scheduled: Mapping[str, _ScheduledOperation],
        wqes: Sequence[WqeLifecycleProjection],
        required_ids: tuple[str, ...],
        wqe_authority: AtlahsWqeLedger | NativeRnicTransaction,
    ) -> RuntimeReport:
        operation_records: list[RuntimeOperationRecord] = []
        all_visits: list[QueueVisit] = []
        by_operation_record: dict[str, RuntimeOperationRecord] = {}
        segment_by_key: dict[tuple[str, int], RuntimeCriticalSegment] = {}
        for operation in graph.operations:
            outcome = scheduled[operation.operation_id]
            all_visits.extend(outcome.visits)
            participant_ranks = set(outcome.participant_completed_at_ps)
            if set(outcome.participant_paths) != participant_ranks:
                raise RuntimeError("participant completion and critical paths differ")
            if set(outcome.participant_causal_witnesses) != participant_ranks:
                raise RuntimeError("participant completion and causal witnesses differ")
            critical_segments: list[RuntimeCriticalSegment] = []
            for participant_rank in sorted(participant_ranks):
                participant_path = outcome.participant_paths[participant_rank]
                participant_witness = outcome.participant_causal_witnesses[
                    participant_rank
                ]
                participant_started_at_ps = (
                    graph.released_at_ps
                    if participant_witness is None
                    else participant_witness.completed_at_ps
                )
                participant_completed_at_ps = outcome.participant_completed_at_ps[
                    participant_rank
                ]
                participant_breakdown = self._critical_path_breakdown(
                    operation.operation_id,
                    participant_path,
                    participant_started_at_ps,
                    participant_completed_at_ps,
                )
                participant_attribution = self._critical_path_attribution(
                    operation,
                    participant_path,
                    participant_started_at_ps,
                    participant_completed_at_ps,
                )
                segment = RuntimeCriticalSegment(
                    operation_id=operation.operation_id,
                    participant_rank=participant_rank,
                    started_at_ps=participant_started_at_ps,
                    completed_at_ps=participant_completed_at_ps,
                    predecessor_operation_id=(
                        None
                        if participant_witness is None
                        else participant_witness.predecessor_id
                    ),
                    predecessor_participant_rank=(
                        None
                        if participant_witness is None
                        else participant_witness.participant_rank
                    ),
                    breakdown=participant_breakdown,
                    attribution=participant_attribution,
                )
                key = (operation.operation_id, participant_rank)
                if key in segment_by_key:
                    raise RuntimeError("duplicate participant critical segment")
                segment_by_key[key] = segment
                critical_segments.append(segment)

            # These scalar fields remain compatibility projections. The
            # participant-keyed segments above are the conservation authority.
            path = outcome.logical_paths[_logical_path_index(outcome.logical_paths)]
            causal_predecessor_id = outcome.critical_predecessor_id
            causal_predecessor_completed_at_ps = (
                outcome.critical_predecessor_completed_at_ps
            )
            additive_predecessor_id = None
            if causal_predecessor_id is not None:
                if causal_predecessor_completed_at_ps is None:
                    raise RuntimeError("critical predecessor is missing its causal boundary")
                if (
                    causal_predecessor_completed_at_ps
                    == scheduled[causal_predecessor_id].logical_completed_at_ps
                ):
                    additive_predecessor_id = causal_predecessor_id
            elif causal_predecessor_completed_at_ps is not None:
                raise RuntimeError("causal boundary has no critical predecessor")
            segment_start_ps = (
                causal_predecessor_completed_at_ps
                if additive_predecessor_id is not None
                else graph.released_at_ps
            )
            breakdown = self._critical_path_breakdown(
                operation.operation_id,
                path,
                segment_start_ps,
                outcome.logical_completed_at_ps,
            )
            attribution = self._critical_path_attribution(
                operation,
                path,
                segment_start_ps,
                outcome.logical_completed_at_ps,
            )
            if attribution.total_ps != breakdown.operation_latency_ps:
                raise ValueError(
                    f"operation {operation.operation_id!r} attribution does not "
                    "conserve its critical-path segment"
                )
            record = RuntimeOperationRecord(
                operation_id=operation.operation_id,
                class_label=operation.priority,
                submitted_at_ps=graph.released_at_ps,
                eligible_at_ps=outcome.eligible_at_ps,
                completed_at_ps=outcome.logical_completed_at_ps,
                physical_completed_at_ps=outcome.physical_completed_at_ps,
                participant_completed_at_ps=tuple(
                    sorted(outcome.participant_completed_at_ps.items())
                ),
                critical_segments=tuple(critical_segments),
                breakdown=breakdown,
                attribution=attribution,
                causal_predecessor_id=causal_predecessor_id,
                causal_predecessor_completed_at_ps=(
                    causal_predecessor_completed_at_ps
                ),
                critical_predecessor_id=additive_predecessor_id,
                sum_visit_wait_ps=sum(visit.queue_wait_ps for visit in outcome.visits),
            )
            operation_records.append(record)
            by_operation_record[operation.operation_id] = record

        for segment in segment_by_key.values():
            if segment.predecessor_operation_id is None:
                if segment.started_at_ps != graph.released_at_ps:
                    raise ValueError("root critical segment does not start at graph release")
                continue
            assert segment.predecessor_participant_rank is not None
            predecessor_key = (
                segment.predecessor_operation_id,
                segment.predecessor_participant_rank,
            )
            predecessor = segment_by_key.get(predecessor_key)
            if predecessor is None:
                raise ValueError("critical segment names an unknown predecessor segment")
            if segment.started_at_ps != predecessor.completed_at_ps:
                raise ValueError("critical segment predecessor timestamp disagrees")

        operation_index = {
            operation.operation_id: index for index, operation in enumerate(graph.operations)
        }
        if required_ids:
            endpoint = max(
                required_ids,
                key=lambda operation_id: (
                    scheduled[operation_id].logical_completed_at_ps,
                    operation_index[operation_id],
                ),
            )
            endpoint_record = by_operation_record[endpoint]
            endpoint_segment = max(
                (
                    segment
                    for segment in endpoint_record.critical_segments
                    if segment.completed_at_ps == endpoint_record.completed_at_ps
                ),
                key=lambda segment: segment.participant_rank,
            )
            reverse_segment_chain: list[tuple[str, int]] = []
            seen_segments: set[tuple[str, int]] = set()
            current_key: tuple[str, int] | None = (
                endpoint_segment.operation_id,
                endpoint_segment.participant_rank,
            )
            while current_key is not None:
                if current_key in seen_segments:
                    raise RuntimeError("critical predecessor chain contains a cycle")
                seen_segments.add(current_key)
                reverse_segment_chain.append(current_key)
                current_segment = segment_by_key[current_key]
                if current_segment.predecessor_operation_id is None:
                    current_key = None
                else:
                    assert current_segment.predecessor_participant_rank is not None
                    current_key = (
                        current_segment.predecessor_operation_id,
                        current_segment.predecessor_participant_rank,
                    )
            critical_segment_chain = tuple(reversed(reverse_segment_chain))
        else:
            critical_segment_chain = ()
        critical_chain = tuple(
            operation_id for operation_id, _ in critical_segment_chain
        )
        critical_path_queue_ps = sum(
            segment_by_key[key].breakdown.critical_path_queue_ps
            for key in critical_segment_chain
        )
        if critical_segment_chain:
            chain_latency_ps = sum(
                segment_by_key[key].breakdown.operation_latency_ps
                for key in critical_segment_chain
            )
            endpoint_latency_ps = (
                segment_by_key[critical_segment_chain[-1]].completed_at_ps
                - graph.released_at_ps
            )
            if chain_latency_ps != endpoint_latency_ps:
                raise ValueError(
                    "realized critical-path segments do not conserve graph JCT"
                )
        return RuntimeReport(
            execution_id=graph.execution_id,
            authority=wqe_authority.authority_name,
            operations=tuple(operation_records),
            visits=tuple(all_visits),
            wqes=tuple(wqes),
            sum_visit_wait_ps=sum(visit.queue_wait_ps for visit in all_visits),
            critical_path_queue_ps=critical_path_queue_ps,
            realized_critical_path_operation_ids=critical_chain,
            realized_critical_path_segments=critical_segment_chain,
            class_service_bytes=class_service_bytes(graph),
            random_draw_count=wqe_authority.random_draw_count,
        )

    @staticmethod
    def _attribution_field(
        operation: ExecutionOperation,
        resource_kind: ResourceKind,
    ) -> str:
        if resource_kind in {ResourceKind.HOST_LAUNCH_QUEUE, ResourceKind.CONTROL_QUEUE}:
            return "control_ps"
        if resource_kind is ResourceKind.CUDA_STREAM:
            return "control_ps"
        if resource_kind in {ResourceKind.GPU_WORK_QUEUE, ResourceKind.GPU_SCHEDULER}:
            return "kernel_ps"
        if resource_kind is ResourceKind.HBM_QUEUE:
            if isinstance(operation.work, KvCacheWork):
                return "kv_ps"
            if isinstance(operation.work, DmaWork):
                return "dma_ps"
            if isinstance(operation.work, ComputeWork):
                return "kernel_ps"
            raise ValueError("HBM critical-path visit has no supported semantic owner")
        if resource_kind is ResourceKind.COPY_ENGINE:
            return "dma_ps"
        if resource_kind in {ResourceKind.NCCL_CHANNEL, ResourceKind.NVLINK}:
            return "collective_ps"
        if resource_kind in {
            ResourceKind.NIC_SEND_QUEUE,
            ResourceKind.NIC_RECEIVE_QUEUE,
            ResourceKind.NIC,
            ResourceKind.COMPLETION_QUEUE,
        }:
            return "nic_ps"
        raise ValueError(
            f"resource kind {resource_kind.value!r} has no attribution owner"
        )

    def _critical_path_attribution(
        self,
        operation: ExecutionOperation,
        path: Sequence[QueueVisit],
        segment_start_ps: int,
        operation_completed_at_ps: int,
    ) -> LatencyAttribution:
        return critical_path_attribution_for_visits(
            operation,
            path,
            segment_start_ps,
            operation_completed_at_ps,
        )

    def _validate_bookkeeping_append(
        self,
        bookkeeper: RequestBookkeeper,
        graph: ExecutionGraph,
        scheduled: Mapping[str, _ScheduledOperation],
        wqes: Sequence[WqeLifecycleProjection],
        events: tuple[CompletionEvent, ...],
        result: ExecutionResult,
        report: RuntimeReport,
    ) -> None:
        """Stage the append and join it to the authority before committing.

        The staged copy is discarded either way, so a ledger that disagrees
        with the runtime report aborts the execution before the caller's
        bookkeeper, the runtime state or the WQE authority is mutated.
        """

        staged = RequestBookkeeper(bookkeeper.snapshot())
        self._append_bookkeeping(staged, graph, scheduled, wqes, events)
        check_bookkeeping_projection(staged.snapshot(), graph, result, report)

    def _append_bookkeeping(
        self,
        bookkeeper: RequestBookkeeper,
        graph: ExecutionGraph,
        scheduled: Mapping[str, _ScheduledOperation],
        wqes: Sequence[WqeLifecycleProjection],
        events: tuple[CompletionEvent, ...],
    ) -> None:
        bookkeeper.register_graph(graph)
        object_facts = self._bookkeeping_objects(bookkeeper, graph, scheduled, wqes)
        if object_facts:
            bookkeeper.extend(object_facts)
        if events:
            bookkeeper.extend(events)
        required_ids = graph.completion_operation_ids or tuple(scheduled)
        completed_at_ps = max(
            (scheduled[operation_id].logical_completed_at_ps for operation_id in required_ids),
            default=graph.released_at_ps,
        )
        bookkeeper.append(
            StageRecord(
                stage=ProcessingStage.COMPLETION,
                phase=StagePhase.COMPLETED,
                timestamp_ps=completed_at_ps,
                scope=BookkeepingScope(
                    step_index=graph.step_index,
                    execution_id=graph.execution_id,
                ),
            )
        )

    def _bookkeeping_objects(
        self,
        bookkeeper: RequestBookkeeper,
        graph: ExecutionGraph,
        scheduled: Mapping[str, _ScheduledOperation],
        wqes: Sequence[WqeLifecycleProjection],
    ) -> tuple[CreatedObjectRecord, ...]:
        existing = {
            entry.fact.ref.object_id: entry.fact
            for entry in bookkeeper.snapshot().entries
            if isinstance(entry.fact, CreatedObjectRecord)
        }
        additions: list[CreatedObjectRecord] = []

        def add(record: CreatedObjectRecord) -> None:
            prior = existing.get(record.ref.object_id)
            if prior is not None:
                if prior.ref != record.ref or prior.native_id != record.native_id:
                    raise ValueError(
                        f"runtime object {record.ref.object_id!r} conflicts with bookkeeping"
                    )
                return
            existing[record.ref.object_id] = record
            additions.append(record)

        operation_by_id = {operation.operation_id: operation for operation in graph.operations}
        for operation in graph.operations:
            outcome = scheduled[operation.operation_id]
            if outcome.nccl_command_id is None:
                continue
            scope = BookkeepingScope(
                correlation=operation.correlation,
                step_index=graph.step_index,
                execution_id=graph.execution_id,
                operation_id=operation.operation_id,
            )
            add(
                CreatedObjectRecord(
                    ref=CreatedObjectRef(
                        CreatedObjectKind.NCCL_COMMAND,
                        outcome.nccl_command_id,
                    ),
                    owner=ObjectOwner.NCCL,
                    created_at_ps=graph.released_at_ps,
                    scope=scope,
                    native_id=operation.operation_id,
                    parent_refs=(
                        _operation_object_ref(graph.execution_id, operation.operation_id),
                    ),
                    metadata=(
                        ("channel", operation.work.channel_hint or "default"),
                        ("collective", operation.work.collective),
                        ("algorithm", operation.work.algorithm_hint or "unspecified"),
                    ),
                )
            )

        for wqe in wqes:
            operation = operation_by_id[wqe.operation_id]
            scope = BookkeepingScope(
                correlation=operation.correlation,
                step_index=graph.step_index,
                execution_id=graph.execution_id,
                operation_id=operation.operation_id,
            )
            sq_ref = CreatedObjectRef(CreatedObjectKind.SEND_QUEUE, wqe.sq_id)
            rq_ref = CreatedObjectRef(CreatedObjectKind.RECEIVE_QUEUE, wqe.rq_id)
            cq_ref = CreatedObjectRef(CreatedObjectKind.COMPLETION_QUEUE, wqe.cq_id)
            qp_ref = CreatedObjectRef(CreatedObjectKind.DCQCN_QP, wqe.qp_id)
            for ref, native_id, queue_kind in (
                (sq_ref, wqe.sq_id, "sq"),
                (rq_ref, wqe.rq_id, "rq"),
                (cq_ref, wqe.cq_id, "cq"),
            ):
                add(
                    CreatedObjectRecord(
                        ref=ref,
                        owner=ObjectOwner.NETWORK_BACKEND,
                        created_at_ps=graph.released_at_ps,
                        native_id=native_id,
                        metadata=(
                            ("authority", wqe.authority),
                            ("queue_kind", queue_kind),
                        ),
                    )
                )
            add(
                CreatedObjectRecord(
                    ref=qp_ref,
                    owner=ObjectOwner.NETWORK_BACKEND,
                    created_at_ps=graph.released_at_ps,
                    native_id=wqe.qp_id,
                    parent_refs=(sq_ref, rq_ref, cq_ref),
                    metadata=(
                        ("authority", wqe.authority),
                        ("compatibility_qp", True),
                    ),
                )
            )
            parents: list[CreatedObjectRef] = []
            if wqe.nccl_command_id is not None:
                parents.append(
                    CreatedObjectRef(CreatedObjectKind.NCCL_COMMAND, wqe.nccl_command_id)
                )
            parents.extend((sq_ref, rq_ref, cq_ref, qp_ref))
            add(
                CreatedObjectRecord(
                    ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, wqe.wqe_id),
                    owner=ObjectOwner.NETWORK_BACKEND,
                    created_at_ps=wqe.submitted_at_ps,
                    scope=scope,
                    native_id=wqe.native_wqe_id,
                    parent_refs=tuple(parents),
                    metadata=(
                        ("authority", wqe.authority),
                        ("bytes", wqe.payload_bytes),
                        ("channel", wqe.channel_id),
                        ("cq_post_sequence", wqe.cq_post_sequence),
                        ("destination_rank", wqe.destination_rank),
                        ("extent_index", wqe.extent_index),
                        ("goal_tag", wqe.goal_tag),
                        ("graph_operation_id", wqe.operation_id),
                        ("source_rank", wqe.source_rank),
                        ("sq_post_sequence", wqe.sq_post_sequence),
                        ("transport_kind", "compatibility-qp"),
                    ),
                )
            )
        return tuple(additions)


__all__ = [
    "CONTROL_GOAL_TAG_OFFSET",
    "CONTROL_GOAL_TAG_STRIDE",
    "DEFAULT_GOAL_BASE_TAG",
    "DEFAULT_GPUS_PER_NODE",
    "DEFAULT_NVLINK_RATE_BPS",
    "DEFAULT_RNICS_PER_NODE",
    "DEFAULT_RNIC_RATE_BPS",
    "MAX_GOAL_TAG",
    "ArbitrationCandidate",
    "ArbitrationPolicy",
    "AtlahsWqeLedger",
    "CoarseDeviceProfile",
    "CoarseDeviceRuntime",
    "CriticalPathBreakdown",
    "IdentityArbitrationPolicy",
    "NativeRnicSession",
    "QueueVisit",
    "ReceiverIngressWqeProjection",
    "RnicAuthorityMode",
    "RuntimeOperationRecord",
    "RuntimeReport",
    "SemanticWqeSubmission",
    "StrictPriorityArbitrationPolicy",
    "WeightedRoundRobinArbitrationPolicy",
    "WqeLifecycleProjection",
    "WqePortReservation",
    "collective_goal_tags",
    "control_goal_tag_bases",
    "ring_shard_bytes",
    "serialization_ps",
]
