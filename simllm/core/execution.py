"""Versioned execution and completion contracts for device-level simulation.

``StepRecord`` remains the framework scheduler's semantic decision.  An
``ExecutionLowerer`` turns that decision, plus framework observations such as
KV-cache events and stream ordering, into an ``ExecutionGraph``.  A
``DeviceRuntime`` executes the graph against progressively more detailed
resource models and reports an ``ExecutionResult`` made of
``CompletionEvent`` records.

This module intentionally implements no lowering or scheduling policy.  It
defines the boundary those implementations plug into.  In particular, the
framework declares legal overlap by queue placement and dependency edges; the
runtime decides whether that legal overlap is physically achieved after GPU,
HBM, copy-engine, DMA, NCCL and NIC contention.
"""

from __future__ import annotations

import enum
import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, runtime_checkable

from simllm.core.step import StepRecord

if TYPE_CHECKING:
    from simllm.core.bookkeeping import RequestBookkeeper

#: Versioned wire-format names; execution_io implements the JSON readers and writers.
EXECUTION_GRAPH_SCHEMA = "simllm-execution-graph-v1"
COLLECTIVE_PLAN_SCHEMA = "simllm-collective-plan-v1"
COMPLETION_EVENT_SCHEMA = "simllm-completion-event-v1"
COMPLETION_EVENT_V2_SCHEMA = "simllm-completion-event-v2"
EXECUTION_RESULT_SCHEMA = "simllm-execution-result-v1"
EXECUTION_RESULT_V2_SCHEMA = "simllm-execution-result-v2"
REGISTERED_DEVICE_RESOURCE_KIND = "registered-device"
DEVICE_RESOURCE_REGISTRY_SCHEMA = "simllm-device-resource-registry-v1"

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")

ConfigScalar: TypeAlias = str | int | float | bool


class KvCacheAction(enum.Enum):
    """Logical KV-cache lifecycle events observed from the real framework."""

    RESERVE = "reserve"
    ALLOCATE = "allocate"
    BIND_PREFIX = "bind-prefix"
    TOUCH = "touch"
    READ = "read"
    WRITE = "write"
    RETAIN = "retain"
    RELEASE = "release"
    EVICT = "evict"
    FREE = "free"
    SWAP = "swap"
    TRANSFER = "transfer"
    RECOMPUTE = "recompute"


class ControlMode(enum.Enum):
    """Whether graph progress waits for delivery of a control message."""

    ASYNCHRONOUS = "asynchronous"
    SYNCHRONOUS = "synchronous"


class ResourceKind(enum.Enum):
    """Observable runtime resources, not resource assignments in the graph.

    The device runtime owns mapping and arbitration.  These names let its
    completion stream attribute queueing and service time without leaking a
    backend-specific class into the core contract.
    """

    HOST_LAUNCH_QUEUE = "host-launch-queue"
    CUDA_STREAM = "cuda-stream"
    GPU_WORK_QUEUE = "gpu-work-queue"
    GPU_SCHEDULER = "gpu-scheduler"
    HBM_QUEUE = "hbm-queue"
    COPY_ENGINE = "copy-engine"
    NVLINK = "nvlink"
    NCCL_CHANNEL = "nccl-channel"
    NIC_SEND_QUEUE = "nic-send-queue"
    NIC_RECEIVE_QUEUE = "nic-receive-queue"
    NIC = "nic"
    COMPLETION_QUEUE = "completion-queue"
    CONTROL_QUEUE = "control-queue"


class LatencyOwner(str, enum.Enum):
    """Closed core-owned attribution owners matching LatencyAttribution fields."""

    QUEUE_PS = "queue_ps"
    KV_PS = "kv_ps"
    KERNEL_PS = "kernel_ps"
    DMA_PS = "dma_ps"
    COLLECTIVE_PS = "collective_ps"
    NIC_PS = "nic_ps"
    CONTROL_PS = "control_ps"


class EventPhase(enum.Enum):
    """One observable point in an operation's resource lifecycle."""

    SUBMITTED = "submitted"
    QUEUED = "queued"
    STARTED = "started"
    PROGRESS = "progress"
    COMPLETED = "completed"


class DependencyScope(str, enum.Enum):
    """How one effective graph edge gates its target operation."""

    WHOLE_OPERATION = "whole-operation"
    PARTICIPANT_LOCAL = "participant-local"


class DependencyOrigin(str, enum.Enum):
    """Which authoritative graph rule contributes an effective edge."""

    EXPLICIT = "explicit"
    LOGICAL_QUEUE_FIFO = "logical-queue-fifo"


@dataclass(frozen=True)
class ComputeWork:
    """One compute region, with an explicit structural or executable scope.

    ``nominal_duration_ps`` is supplied by the selected compute provider.
    Shape and demand stay on the record so a higher-fidelity runtime may
    replace or adjust that estimate without changing the graph structure.
    ``logical-operator`` identifies mathematics before a device implementation
    binds it. Unknown demand is ``None``, never a zero-cost assumption.
    Logical regions cannot execute merely because a duration is supplied.
    ``synthetic-operator`` names a separately identified diagnostic binding.
    """

    kernel: str
    config: tuple[tuple[str, ConfigScalar], ...] = ()
    flops: int | None = 0
    hbm_bytes: int | None = 0
    nominal_duration_ps: int | None = None
    uncertainty_fraction: float | None = None
    scope: str = "kernel-region"

    def require_executable(self) -> None:
        """Reject structural work before any service or state is adopted."""
        if self.scope not in {"kernel-region", "synthetic-operator"}:
            raise ValueError("logical-operator work requires an explicit implementation binding")
        if self.flops is None or self.hbm_bytes is None:
            raise ValueError("compute demand is unbound; bind arithmetic and HBM traffic explicitly")


@dataclass(frozen=True)
class KvCacheWork:
    """One explicit logical KV-cache lifecycle operation.

    Block identifiers are strings because vLLM and SGLang use different
    native identifiers.  Adapters normalize them while preserving the
    framework's allocation, prefix binding, eviction and ownership choices.
    Physical reads, writes, swaps and transfers are separate ``DmaWork`` or
    compute operations connected by graph dependencies.
    """

    action: KvCacheAction
    pool_id: str
    request_id: str | None = None
    block_ids: tuple[str, ...] = ()
    token_start: int | None = None
    token_end: int | None = None
    layer: int | None = None
    dtype: str | None = None
    byte_count: int = 0
    placement_epoch: int = 0
    reference_count: int | None = None
    cause: str | None = None
    correlation_id: str | None = None


@dataclass(frozen=True)
class DmaWork:
    """One data-mover descriptor; the runtime selects a physical engine."""

    descriptor_id: str
    source: str
    destination: str
    byte_count: int


@dataclass(frozen=True)
class CollectiveWork:
    """One semantic collective before algorithm and channel expansion.

    ``payload_bytes`` is algorithm-relative, and consumers must branch on
    ``(collective, algorithm_hint)``: a ring all-reduce carries the full
    reduced payload, a ring all-gather the bytes each rank contributes, a ring
    reduce-scatter the bytes each rank keeps, and a pairwise all-to-allv the
    bytes each rank sends to each other rank (one uniform ordered-pair share).

    ``pair_payload_bytes`` is the sparse variable-size form for pairwise
    all-to-allv. Each entry is ``(source_rank, destination_rank, bytes)``;
    omitted pairs carry zero bytes. A nonempty table is authoritative and
    requires ``payload_bytes == 0``. An empty table retains the uniform scalar
    interpretation and its original v1 wire encoding.

    ``request_pair_payload_bytes`` is an optional loss-checked partition of
    that sparse table. Each entry is
    ``(request_id, source_rank, destination_rank, bytes)``. It never replaces
    or changes the aggregate physical service demand; its sums must reproduce
    ``pair_payload_bytes`` exactly.

    ``rank_groups`` lets several disjoint groups of the same size run one ring
    collective side by side, such as the tensor-parallel blocks of all engines
    of a data-parallel deployment. ``ranks`` then lists the groups one after
    another and ``payload_bytes`` counts a single group. An empty tuple means
    one group of all ranks and keeps the original wire encoding.
    """

    collective: str
    ranks: tuple[int, ...]
    payload_bytes: int
    algorithm_hint: str | None = None
    channel_hint: str | None = None
    pair_payload_bytes: tuple[tuple[int, int, int], ...] = ()
    request_pair_payload_bytes: tuple[tuple[str, int, int, int], ...] = ()
    rank_groups: tuple[tuple[int, ...], ...] = ()

    @property
    def groups(self) -> tuple[tuple[int, ...], ...]:
        """Every group that runs the collective: ``rank_groups``, or all ranks."""

        return self.rank_groups or (self.ranks,)


class CollectivePlanActionKind(str, enum.Enum):
    """One endpoint action declared by a traffic-owned collective plan."""

    SEND = "send"
    RECEIVE = "receive"


@dataclass(frozen=True)
class CollectivePlanRound:
    """One declared collective round with its traffic-owned tag and channel."""

    round_index: int
    tag: int
    channel_id: str


@dataclass(frozen=True)
class CollectivePlanAction:
    """One send or receive action and its exact internal predecessors."""

    action_id: str
    rank: int
    kind: CollectivePlanActionKind
    extent_id: str
    depends_on: tuple[str, ...] = ()


@dataclass(frozen=True)
class CollectivePlanExtent:
    """One immutable directed transfer paired to endpoint actions."""

    extent_id: str
    round_index: int
    source_rank: int
    destination_rank: int
    payload_bytes: int
    send_action_id: str
    receive_action_id: str
    request_payload_bytes: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class CollectivePlan:
    """Traffic-owned physical expansion for one semantic graph operation.

    The semantic fields are an immutable join key to ``CollectiveWork``. The
    rounds, endpoint actions and extents are the sole explicit-plan authority
    for rank order, chunks, dependencies, tags and directed traffic. The
    integrity identity detects a partially changed handoff before scheduling.

    ``channel_id`` names the per-rank collective channel the runtime serializes
    an operation's endpoint actions on. Each round carries its own channel
    label for the work-request record, which a multi-round algorithm makes
    distinct from the operation channel.
    """

    operation_id: str
    collective: str
    algorithm: str
    channel_id: str
    rank_order: tuple[int, ...]
    payload_bytes: int
    pair_payload_bytes: tuple[tuple[int, int, int], ...]
    request_pair_payload_bytes: tuple[tuple[str, int, int, int], ...]
    rounds: tuple[CollectivePlanRound, ...]
    actions: tuple[CollectivePlanAction, ...]
    extents: tuple[CollectivePlanExtent, ...]
    entry_action_ids: tuple[tuple[int, tuple[str, ...]], ...]
    terminal_action_ids: tuple[tuple[int, tuple[str, ...]], ...]
    integrity_sha256: str
    rank_groups: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class ControlWork:
    """One local or in-band control message."""

    message: str
    destination_ranks: tuple[int, ...] = ()
    payload_bytes: int = 0
    mode: ControlMode = ControlMode.ASYNCHRONOUS


WorkPayload: TypeAlias = ComputeWork | KvCacheWork | DmaWork | CollectiveWork | ControlWork


@dataclass(frozen=True)
class OperationCorrelation:
    """Stable semantic identities shared by plans, events and metrics.

    One operation may serve several requests in a scheduler batch.  Layer,
    microbatch and iteration are optional because the same graph contract is
    used by serving and future training-plan producers.
    """

    request_ids: tuple[str, ...] = ()
    batch_id: str | None = None
    layer: int | None = None
    microbatch: int | None = None
    iteration: int | None = None


@dataclass(frozen=True)
class ExecutionOperation:
    """One node in an execution graph.

    Operations are submitted in graph order.  A ``logical_queue`` is FIFO;
    operations on different queues may overlap unless a dependency forbids
    it.  The queue name is a framework-level lane such as ``cuda:0:compute``
    or ``cuda:0:nccl``.  It is not a physical resource assignment.
    """

    operation_id: str
    rank: int
    logical_queue: str
    work: WorkPayload
    depends_on: tuple[str, ...] = ()
    not_before_ps: int = 0
    priority: int = 0
    correlation: OperationCorrelation = field(default_factory=OperationCorrelation)
    placement_epoch: int = 0
    participant_local_depends_on: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExecutionObservations:
    """Framework-neutral device work observed for one scheduler step.

    Adapters normalize native cache, stream, event, kernel, collective, DMA
    and control observations into these typed operations.  The core does not
    reconstruct framework policy from token counts.  Tuple order preserves
    observed submission order; dependencies and logical queues preserve the
    framework's concurrency contract.
    """

    operations: tuple[ExecutionOperation, ...] = ()
    completion_operation_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExecutionGraph:
    """Versioned device-level DAG lowered from one scheduler step.

    This passive record has no execution policy.  Its tuple order defines
    FIFO submission order within each logical queue. ``depends_on`` supplies
    operation-completion edges, while ``participant_local_depends_on`` lets
    each rank of a distributed operation wait for the predecessor frontier on
    that same rank. Keeping the two edge kinds separate permits a target to
    carry both semantics without weakening either one.
    """

    execution_id: str
    step_index: int
    released_at_ps: int
    operations: tuple[ExecutionOperation, ...] = ()
    #: operations whose logical completion releases the framework; empty means all
    completion_operation_ids: tuple[str, ...] = ()
    #: optional all-or-nothing physical authority for the graph's collectives
    collective_plans: tuple[CollectivePlan, ...] = ()


@dataclass(frozen=True)
class EffectiveDependencyEdge:
    """One fully expanded ordering edge carried by an execution graph.

    Whole-operation edges gate every target participant on the predecessor's
    logical completion. Participant-local edges are expanded to one record per
    shared rank and gate only that rank on its predecessor frontier.
    """

    predecessor_id: str
    operation_id: str
    scope: DependencyScope
    origin: DependencyOrigin
    participant_rank: int | None = None


@dataclass(frozen=True)
class ResourceRef:
    """One concrete queue or resource selected by a device runtime."""

    kind: ResourceKind
    resource_id: str


def _require_nonblank_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name}: expected string")
    if not value.strip():
        raise ValueError(f"{name}: must not be blank")
    return value


def _require_sha256_str(value: object, name: str) -> str:
    text = _require_nonblank_str(value, name)
    if _SHA256_RE.fullmatch(text) is None:
        raise ValueError(f"{name}: expected 64 lowercase hexadecimal digits")
    return text


@dataclass(frozen=True)
class RegisteredDeviceResourceRef:
    """One concrete registered-device resource projected into v2 runtime records."""

    registry_sha256: str
    device_kind_id: str
    device_instance_id: str
    axis_id: str
    resource_instance_id: str
    latency_owner: LatencyOwner

    def __post_init__(self) -> None:
        _require_sha256_str(
            self.registry_sha256,
            "RegisteredDeviceResourceRef.registry_sha256",
        )
        for field_name in (
            "device_kind_id",
            "device_instance_id",
            "axis_id",
            "resource_instance_id",
        ):
            _require_nonblank_str(
                getattr(self, field_name),
                f"RegisteredDeviceResourceRef.{field_name}",
            )
        if not isinstance(self.latency_owner, LatencyOwner):
            raise TypeError(
                "RegisteredDeviceResourceRef.latency_owner: expected LatencyOwner"
            )


@dataclass(frozen=True)
class RegisteredDeviceRegistryView:
    """Identity-only registry projection so core never parses capacity or demand."""

    registry_sha256: str
    device_kind_id: str
    axis_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_sha256_str(
            self.registry_sha256,
            "RegisteredDeviceRegistryView.registry_sha256",
        )
        _require_nonblank_str(
            self.device_kind_id,
            "RegisteredDeviceRegistryView.device_kind_id",
        )
        if not isinstance(self.axis_ids, tuple) or not self.axis_ids:
            raise ValueError(
                "RegisteredDeviceRegistryView.axis_ids: expected nonempty tuple"
            )
        for index, axis_id in enumerate(self.axis_ids):
            _require_nonblank_str(
                axis_id,
                f"RegisteredDeviceRegistryView.axis_ids[{index}]",
            )
        if tuple(sorted(set(self.axis_ids))) != self.axis_ids:
            raise ValueError(
                "RegisteredDeviceRegistryView.axis_ids: must be sorted and unique"
            )

    @classmethod
    def from_registry_json(
        cls,
        payload: Mapping[str, Any],
        *,
        registry_sha256: str | None = None,
    ) -> RegisteredDeviceRegistryView:
        """Extract identity and axis IDs without parsing capacity or rate fields."""

        if not isinstance(payload, Mapping):
            raise TypeError("resource_registry: expected JSON object")
        if payload.get("schema") != DEVICE_RESOURCE_REGISTRY_SCHEMA:
            raise ValueError(
                f"resource_registry.schema: expected {DEVICE_RESOURCE_REGISTRY_SCHEMA!r}"
            )
        device_kind_id = _require_nonblank_str(
            payload.get("device_kind_id"),
            "resource_registry.device_kind_id",
        )
        raw_axes = payload.get("axes")
        if not isinstance(raw_axes, list) or not raw_axes:
            raise ValueError("resource_registry.axes: expected nonempty array")
        axis_ids: list[str] = []
        for index, entry in enumerate(raw_axes):
            if not isinstance(entry, Mapping):
                raise TypeError(f"resource_registry.axes[{index}]: expected object")
            axis_ids.append(
                _require_nonblank_str(
                    entry.get("axis_id"),
                    f"resource_registry.axes[{index}].axis_id",
                )
            )
        canonical = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        computed_sha = hashlib.sha256(canonical).hexdigest()
        if registry_sha256 is not None:
            expected_sha = _require_sha256_str(registry_sha256, "registry_sha256")
            if expected_sha != computed_sha:
                raise ValueError(
                    "resource_registry: canonical SHA-256 disagrees with supplied registry_sha256"
                )
        return cls(
            registry_sha256=computed_sha,
            device_kind_id=device_kind_id,
            axis_ids=tuple(axis_ids),
        )

    @classmethod
    def from_registry(
        cls,
        registry: Any,
        *,
        registry_sha256: str | None = None,
    ) -> RegisteredDeviceRegistryView:
        """Build an identity view from a registry object without parsing capacities."""

        if isinstance(registry, cls):
            if registry_sha256 is not None and registry.registry_sha256 != registry_sha256:
                raise ValueError("registry_sha256 disagrees with RegisteredDeviceRegistryView")
            return registry
        if isinstance(registry, Mapping):
            return cls.from_registry_json(registry, registry_sha256=registry_sha256)
        to_obj = getattr(registry, "to_obj", None)
        if callable(to_obj):
            return cls.from_registry_json(to_obj(), registry_sha256=registry_sha256)
        raise TypeError(
            "registry must be a RegisteredDeviceRegistryView, Mapping, or expose to_obj()"
        )


ResourceReference: TypeAlias = ResourceRef | RegisteredDeviceResourceRef


@dataclass(frozen=True)
class CompletionEvent:
    """Timestamped evidence of an operation or created object making progress.

    ``subject_object_id`` identifies the finer-grained object when one graph
    operation expands into several runtime objects, e.g. one WQE per rank and
    peer for a collective. Packet identifiers never cross this boundary.
    """

    execution_id: str
    operation_id: str
    phase: EventPhase
    timestamp_ps: int
    resource: ResourceReference | None = None
    completed_bytes: int | None = None
    subject_object_id: str | None = None


@dataclass(frozen=True)
class ExecutionResult:
    """Reached graph boundary plus events observed up to that boundary.

    ``completed_at_ps`` is the framework-visible completion boundary.
    ``quiesced_at_ps`` is present only when every background physical action
    from this graph has also drained.  A stateful runtime may therefore return
    an asynchronous graph with ``quiesced_at_ps=None`` and report later
    resource completions through its event stream.
    """

    execution_id: str
    completed_at_ps: int
    events: tuple[CompletionEvent, ...] = field(default_factory=tuple)
    quiesced_at_ps: int | None = None


CompletionHandler: TypeAlias = Callable[[CompletionEvent], None]


@runtime_checkable
class ExecutionLowerer(Protocol):
    """Translate a framework step and observations into the shared graph."""

    def lower(
        self,
        record: StepRecord,
        observations: ExecutionObservations | None = None,
    ) -> ExecutionGraph:
        """Return the device-level graph for ``record``."""
        ...


@runtime_checkable
class DeviceRuntime(Protocol):
    """Advance a graph to its boundary while streaming resource events."""

    def execute(
        self,
        graph: ExecutionGraph,
        *,
        on_event: CompletionHandler | None = None,
        bookkeeping: RequestBookkeeper | None = None,
    ) -> ExecutionResult:
        """Advance ``graph`` and append runtime facts when requested."""
        ...
