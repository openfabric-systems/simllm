"""Central append-only request and created-object bookkeeping.

The execution graph is immutable plan truth. Framework adapters, lowerers and
device runtimes append frozen facts here as a request moves through the plan
and concrete objects are created. Native handles remain opaque owner data.
Network bookkeeping deliberately stops at WQE completion; packet identities
and packet lifecycle stay private to the selected backend.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TypeAlias

from simllm.core.execution import (
    CompletionEvent,
    ConfigScalar,
    EventPhase,
    ExecutionGraph,
    OperationCorrelation,
    RegisteredDeviceResourceRef,
    ResourceKind,
    ResourceRef,
)

BOOKKEEPING_SCHEMA = "simllm-request-bookkeeping-v1"
BOOKKEEPING_V2_SCHEMA = "simllm-request-bookkeeping-v2"
BOOKKEEPING_V3_SCHEMA = "simllm-request-bookkeeping-v3"


class ProcessingStage(enum.Enum):
    """Stable request-processing stages shared by all producers."""

    REQUEST = "request"
    ADMISSION_CONTROL = "admission-control"
    SCHEDULER = "scheduler"
    FRAMEWORK_MEMORY = "framework-memory"
    EXECUTION = "execution"
    COLLECTIVE = "collective"
    NETWORK = "network"
    COMPLETION = "completion"


class StagePhase(enum.Enum):
    """Whether a request entered, completed, or was rejected at a semantic stage."""

    ENTERED = "entered"
    COMPLETED = "completed"
    REJECTED = "rejected"


class CreatedObjectKind(enum.Enum):
    """Portable identities for objects created while processing requests."""

    FRAMEWORK_REQUEST = "framework-request"
    VRAM_ALLOCATION = "vram-allocation"
    EXECUTION_OPERATION = "execution-operation"
    NCCL_COMMAND = "nccl-command"
    SEND_QUEUE = "send-queue"
    RECEIVE_QUEUE = "receive-queue"
    SHARED_RECEIVE_QUEUE = "shared-receive-queue"
    COMPLETION_QUEUE = "completion-queue"
    NETWORK_WQE = "network-wqe"
    DCQCN_QP = "dcqcn-qp"
    RNIC_CN_LINK_PAIR = "rnic-cn-link-pair"


class ObjectOwner(enum.Enum):
    """Layer that owns the lifetime and meaning of a created object."""

    FRAMEWORK = "framework"
    CORE = "core"
    NCCL = "nccl"
    DEVICE_RUNTIME = "device-runtime"
    NETWORK_BACKEND = "network-backend"


_REUSABLE_OBJECT_KINDS = frozenset(
    {
        CreatedObjectKind.VRAM_ALLOCATION,
        CreatedObjectKind.SEND_QUEUE,
        CreatedObjectKind.RECEIVE_QUEUE,
        CreatedObjectKind.SHARED_RECEIVE_QUEUE,
        CreatedObjectKind.COMPLETION_QUEUE,
        CreatedObjectKind.DCQCN_QP,
        CreatedObjectKind.RNIC_CN_LINK_PAIR,
    }
)

_QUEUE_OR_TRANSPORT_OBJECT_KINDS = frozenset(
    {
        CreatedObjectKind.SEND_QUEUE,
        CreatedObjectKind.RECEIVE_QUEUE,
        CreatedObjectKind.SHARED_RECEIVE_QUEUE,
        CreatedObjectKind.COMPLETION_QUEUE,
        CreatedObjectKind.DCQCN_QP,
        CreatedObjectKind.RNIC_CN_LINK_PAIR,
    }
)


class StructuralWqKind(enum.Enum):
    """Owning RDMA work-queue kind in the structural WQE conservation key."""

    SEND = "send"
    RECEIVE = "receive"
    SHARED_RECEIVE = "shared_receive"


class StructuralWqeOpcode(enum.Enum):
    """Closed RDMA work-queue opcode vocabulary for structural bookkeeping."""

    SEND = "send"
    SEND_WITH_IMM = "send_with_imm"
    RDMA_WRITE = "rdma_write"
    RDMA_READ = "rdma_read"
    ATOMIC_CMP_AND_SWP = "atomic_cmp_and_swp"
    ATOMIC_FETCH_AND_ADD = "atomic_fetch_and_add"
    RECV = "recv"

    @property
    def is_one_sided(self) -> bool:
        return self in {
            StructuralWqeOpcode.RDMA_WRITE,
            StructuralWqeOpcode.RDMA_READ,
            StructuralWqeOpcode.ATOMIC_CMP_AND_SWP,
            StructuralWqeOpcode.ATOMIC_FETCH_AND_ADD,
        }


class StructuralWqeEventKind(enum.Enum):
    """Distinct post-submission lifecycle facts for one structural WQE."""

    TRANSPORT_RETIRED = "transport-retired"
    SQ_RECLAIMED = "sq-reclaimed"
    CQE_VISIBLE = "cqe-visible"
    CQ_POLLED = "cq-polled"


class SqReclaimReason(enum.Enum):
    """Reason a send-queue WQE slot became provider-reclaimable."""

    SIGNALED_CQ_POLL = "signaled_cq_poll"
    LATER_SIGNALED_CQ_POLL = "later_signaled_cq_poll"
    MODELED_DRAIN = "modeled_drain"
    QP_TEARDOWN = "qp_teardown"


class StructuralCompletionStatus(enum.Enum):
    """Terminal transport/CQ status for one structural WQE."""

    SUCCESS = "success"
    TRANSPORT_ERROR = "transport_error"
    NETWORK_REJECTED = "network_rejected"
    RNR_RETRY_EXCEEDED = "rnr_retry_exceeded"
    FLUSH_ERROR = "flush_error"


ObjectMetadata: TypeAlias = tuple[tuple[str, ConfigScalar], ...]


@dataclass(frozen=True)
class CreatedObjectRef:
    """Typed portable identity for one owner-managed object."""

    kind: CreatedObjectKind
    object_id: str


@dataclass(frozen=True)
class BookkeepingScope:
    """Request, step, execution and operation correlation for one fact."""

    correlation: OperationCorrelation = field(default_factory=OperationCorrelation)
    step_index: int | None = None
    execution_id: str | None = None
    operation_id: str | None = None


@dataclass(frozen=True)
class CreatedObjectRecord:
    """Creation and lineage record for one opaque framework/runtime object."""

    ref: CreatedObjectRef
    owner: ObjectOwner
    created_at_ps: int
    scope: BookkeepingScope = field(default_factory=BookkeepingScope)
    native_id: str | None = None
    parent_refs: tuple[CreatedObjectRef, ...] = ()
    metadata: ObjectMetadata = ()


@dataclass(frozen=True)
class StageRecord:
    """One request-processing stage transition."""

    stage: ProcessingStage
    phase: StagePhase
    timestamp_ps: int
    scope: BookkeepingScope
    object_refs: tuple[CreatedObjectRef, ...] = ()


@dataclass(frozen=True)
class StructuralWqeKey:
    """Sole conservation key for one structural WQE across native and core views."""

    session_id: str
    endpoint: int
    wq_kind: StructuralWqKind
    wq_id: int
    post_sequence: int


@dataclass(frozen=True)
class StructuralWqeAliases:
    """Explicit non-key correlation aliases carried alongside a structural WQE."""

    wr_id: int | None = None
    goal_flow_id: int | None = None
    native_wqe_id: int | None = None
    backend_tokens: tuple[str, ...] = ()


@dataclass(frozen=True)
class StructuralWqeRecord:
    """Creation record for one structural send, RQ receive, or SRQ receive WQE."""

    ref: CreatedObjectRef
    key: StructuralWqeKey
    owner: ObjectOwner
    posted_at_ps: int
    opcode: StructuralWqeOpcode
    signaled: bool
    payload_bytes: int
    work_queue_ref: CreatedObjectRef
    completion_queue_ref: CreatedObjectRef
    transport_ref: CreatedObjectRef | None = None
    transport_kind: str = "none"
    destination_endpoint: int | None = None
    qpn: int | None = None
    aliases: StructuralWqeAliases = field(default_factory=StructuralWqeAliases)
    scope: BookkeepingScope = field(default_factory=BookkeepingScope)
    causal_parent_refs: tuple[CreatedObjectRef, ...] = ()
    metadata: ObjectMetadata = ()


@dataclass(frozen=True)
class StructuralWqeLifecycleRecord:
    """One distinct transport-retirement, SQ-reclaim, CQE-visible, or CQ-poll fact."""

    key: StructuralWqeKey
    event_kind: StructuralWqeEventKind
    timestamp_ps: int
    completion_status: StructuralCompletionStatus | None = None
    reclaim_reason: SqReclaimReason | None = None
    reclaimed_by_key: StructuralWqeKey | None = None
    completion_queue_ref: CreatedObjectRef | None = None
    cqe_sequence: int | None = None
    cq_producer_index: int | None = None
    cq_consume_sequence: int | None = None
    completed_bytes: int | None = None


@dataclass(frozen=True)
class StructuralRxMatchRecord:
    """Later 1-to-1 responder match between a two-sided send and an RQ/SRQ receive."""

    send_key: StructuralWqeKey
    receive_key: StructuralWqeKey
    matched_at_ps: int
    matched_qpn: int | None = None
    matched_bytes: int | None = None


@dataclass(frozen=True)
class StructuralWqeStateProjection:
    """Read-only per-key projection of one structural WQE and its lifecycle facts."""

    key: StructuralWqeKey
    record: StructuralWqeRecord
    matched_peer_key: StructuralWqeKey | None = None
    matched_at_ps: int | None = None
    matched_qpn: int | None = None
    matched_bytes: int | None = None
    transport_retired_at_ps: int | None = None
    completion_status: StructuralCompletionStatus | None = None
    cqe_visible_at_ps: int | None = None
    cqe_sequence: int | None = None
    cq_producer_index: int | None = None
    cq_polled_at_ps: int | None = None
    cq_consume_sequence: int | None = None
    sq_reclaimed_at_ps: int | None = None
    reclaim_reason: SqReclaimReason | None = None
    reclaimed_by_key: StructuralWqeKey | None = None


BookkeepingFact: TypeAlias = (
    CreatedObjectRecord
    | StageRecord
    | CompletionEvent
    | StructuralWqeRecord
    | StructuralWqeLifecycleRecord
    | StructuralRxMatchRecord
)


@dataclass(frozen=True)
class BookkeepingEntry:
    """One ledger-assigned sequence number and its immutable fact."""

    sequence: int
    fact: BookkeepingFact


@dataclass(frozen=True)
class FrameworkRequestArrival:
    """Read-only arrival projection for one framework request object."""

    sequence: int
    request_id: str
    arrived_at_ps: int
    request_ref: CreatedObjectRef


@dataclass(frozen=True)
class BookkeepingLedger:
    """Immutable snapshot of all facts known to one bookkeeper."""

    entries: tuple[BookkeepingEntry, ...] = field(default_factory=tuple)


def _require_text(value: object, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path}: must be a nonblank string")
    return value


def _require_integer(value: object, path: str, *, nonnegative: bool = False) -> int:
    if type(value) is not int:
        raise ValueError(f"{path}: must be an integer")
    if nonnegative and value < 0:
        raise ValueError(f"{path}: must be nonnegative")
    return value


def _validate_correlation(value: OperationCorrelation, path: str) -> None:
    if not isinstance(value, OperationCorrelation):
        raise TypeError(f"{path}: expected OperationCorrelation")
    if not isinstance(value.request_ids, tuple):
        raise TypeError(f"{path}.request_ids: in-memory contract requires a tuple")
    for index, request_id in enumerate(value.request_ids):
        _require_text(request_id, f"{path}.request_ids[{index}]")
    if len(value.request_ids) != len(set(value.request_ids)):
        raise ValueError(f"{path}.request_ids: contains duplicate values")
    if value.batch_id is not None:
        _require_text(value.batch_id, f"{path}.batch_id")
    for field_name in ("layer", "microbatch", "iteration"):
        field_value = getattr(value, field_name)
        if field_value is not None:
            _require_integer(field_value, f"{path}.{field_name}", nonnegative=True)


def _validate_scope(value: BookkeepingScope, path: str) -> None:
    if not isinstance(value, BookkeepingScope):
        raise TypeError(f"{path}: expected BookkeepingScope")
    _validate_correlation(value.correlation, f"{path}.correlation")
    if value.step_index is not None:
        _require_integer(value.step_index, f"{path}.step_index", nonnegative=True)
    if value.execution_id is not None:
        _require_text(value.execution_id, f"{path}.execution_id")
    if value.operation_id is not None:
        _require_text(value.operation_id, f"{path}.operation_id")
        if value.execution_id is None:
            raise ValueError(f"{path}.operation_id: requires execution_id")


def _validate_ref(value: CreatedObjectRef, path: str) -> None:
    if not isinstance(value, CreatedObjectRef):
        raise TypeError(f"{path}: expected CreatedObjectRef")
    if not isinstance(value.kind, CreatedObjectKind):
        raise TypeError(f"{path}.kind: expected CreatedObjectKind")
    _require_text(value.object_id, f"{path}.object_id")


def _validate_ref_tuple(values: tuple[CreatedObjectRef, ...], path: str) -> None:
    if not isinstance(values, tuple):
        raise TypeError(f"{path}: in-memory contract requires a tuple")
    for index, value in enumerate(values):
        _validate_ref(value, f"{path}[{index}]")
    if len(values) != len(set(values)):
        raise ValueError(f"{path}: contains duplicate values")


def _validate_metadata(values: ObjectMetadata, path: str) -> None:
    if not isinstance(values, tuple):
        raise TypeError(f"{path}: in-memory contract requires a tuple")
    names: list[str] = []
    for index, entry in enumerate(values):
        entry_path = f"{path}[{index}]"
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError(f"{entry_path}: expected a two-item tuple")
        name = _require_text(entry[0], f"{entry_path}[0]")
        metadata_value = entry[1]
        if (
            isinstance(metadata_value, bool)
            or type(metadata_value) is int
            or isinstance(metadata_value, str)
            or (type(metadata_value) is float and math.isfinite(metadata_value))
        ):
            pass
        else:
            raise ValueError(f"{entry_path}[1]: expected a finite JSON scalar")
        names.append(name)
    if len(names) != len(set(names)):
        raise ValueError(f"{path}: metadata keys must be unique")


def _metadata_dict(values: ObjectMetadata) -> dict[str, ConfigScalar]:
    return dict(values)


def _validate_scope_lineage(
    parents: tuple[CreatedObjectRecord, ...],
    child: BookkeepingScope,
    path: str,
) -> None:
    """Validate causal scope without binding reusable resources to one use."""

    causal_parents = tuple(
        parent for parent in parents if parent.ref.kind not in _REUSABLE_OBJECT_KINDS
    )
    if not causal_parents:
        return

    parent_requests = {
        request_id
        for parent in causal_parents
        for request_id in parent.scope.correlation.request_ids
    }
    child_requests = set(child.correlation.request_ids)
    introduced_requests = sorted(child_requests - parent_requests)
    if introduced_requests:
        raise ValueError(
            f"{path}: child scope introduces request IDs absent from causal parents: "
            f"{introduced_requests}"
        )

    for field_name in ("step_index", "execution_id", "operation_id"):
        parent_values = {
            getattr(parent.scope, field_name)
            for parent in causal_parents
            if getattr(parent.scope, field_name) is not None
        }
        if len(parent_values) > 1:
            raise ValueError(f"{path}: causal parents disagree on {field_name}")
        if parent_values and getattr(child, field_name) != next(iter(parent_values)):
            raise ValueError(f"{path}: child scope does not inherit parent {field_name}")

    for field_name in ("batch_id", "layer", "microbatch", "iteration"):
        parent_values = {
            getattr(parent.scope.correlation, field_name)
            for parent in causal_parents
            if getattr(parent.scope.correlation, field_name) is not None
        }
        if len(parent_values) > 1:
            raise ValueError(f"{path}: causal parents disagree on {field_name}")
        if parent_values and getattr(child.correlation, field_name) != next(iter(parent_values)):
            raise ValueError(f"{path}: child scope does not inherit parent {field_name}")


def _fact_timestamp(fact: BookkeepingFact) -> int:
    if isinstance(fact, CreatedObjectRecord):
        return fact.created_at_ps
    if isinstance(fact, StageRecord):
        return fact.timestamp_ps
    if isinstance(fact, CompletionEvent):
        return fact.timestamp_ps
    if isinstance(fact, StructuralWqeRecord):
        return fact.posted_at_ps
    if isinstance(fact, StructuralWqeLifecycleRecord):
        return fact.timestamp_ps
    if isinstance(fact, StructuralRxMatchRecord):
        return fact.matched_at_ps
    raise TypeError(f"unsupported bookkeeping fact {type(fact).__name__}")


def _fact_scope(fact: BookkeepingFact) -> BookkeepingScope:
    if isinstance(fact, CreatedObjectRecord):
        return fact.scope
    if isinstance(fact, StageRecord):
        return fact.scope
    if isinstance(fact, CompletionEvent):
        return BookkeepingScope(
            execution_id=fact.execution_id,
            operation_id=fact.operation_id,
        )
    if isinstance(fact, StructuralWqeRecord):
        return fact.scope
    if isinstance(fact, (StructuralWqeLifecycleRecord, StructuralRxMatchRecord)):
        return BookkeepingScope()
    raise TypeError(f"unsupported bookkeeping fact {type(fact).__name__}")


def _require_positive_integer(value: object, path: str) -> int:
    parsed = _require_integer(value, path)
    if parsed < 1:
        raise ValueError(f"{path}: must be >= 1")
    return parsed


def _validate_structural_wqe_key(value: StructuralWqeKey, path: str) -> None:
    if not isinstance(value, StructuralWqeKey):
        raise TypeError(f"{path}: expected StructuralWqeKey")
    _require_text(value.session_id, f"{path}.session_id")
    _require_integer(value.endpoint, f"{path}.endpoint", nonnegative=True)
    if not isinstance(value.wq_kind, StructuralWqKind):
        raise TypeError(f"{path}.wq_kind: expected StructuralWqKind")
    _require_positive_integer(value.wq_id, f"{path}.wq_id")
    _require_positive_integer(value.post_sequence, f"{path}.post_sequence")


def _validate_structural_wqe_aliases(value: StructuralWqeAliases, path: str) -> None:
    if not isinstance(value, StructuralWqeAliases):
        raise TypeError(f"{path}: expected StructuralWqeAliases")
    if value.wr_id is not None:
        _require_integer(value.wr_id, f"{path}.wr_id", nonnegative=True)
    if value.goal_flow_id is not None:
        _require_integer(value.goal_flow_id, f"{path}.goal_flow_id", nonnegative=True)
    if value.native_wqe_id is not None:
        _require_positive_integer(value.native_wqe_id, f"{path}.native_wqe_id")
    if not isinstance(value.backend_tokens, tuple):
        raise TypeError(f"{path}.backend_tokens: in-memory contract requires a tuple")
    for index, token in enumerate(value.backend_tokens):
        _require_text(token, f"{path}.backend_tokens[{index}]")
    if len(value.backend_tokens) != len(set(value.backend_tokens)):
        raise ValueError(f"{path}.backend_tokens: contains duplicate values")


def _validate_completion_event(fact: CompletionEvent, path: str) -> None:
    _require_text(fact.execution_id, f"{path}.execution_id")
    _require_text(fact.operation_id, f"{path}.operation_id")
    if not isinstance(fact.phase, EventPhase):
        raise TypeError(f"{path}.phase: expected EventPhase")
    _require_integer(fact.timestamp_ps, f"{path}.timestamp_ps", nonnegative=True)
    if fact.completed_bytes is not None:
        _require_integer(fact.completed_bytes, f"{path}.completed_bytes", nonnegative=True)
    if fact.resource is not None:
        if isinstance(fact.resource, ResourceRef):
            if not isinstance(fact.resource.kind, ResourceKind):
                raise ValueError(f"{path}.resource.kind: expected ResourceKind")  # noqa: TRY004
            _require_text(fact.resource.resource_id, f"{path}.resource.resource_id")
        elif isinstance(fact.resource, RegisteredDeviceResourceRef):
            fact.resource.__post_init__()
        else:
            raise ValueError(
                f"{path}.resource: expected ResourceRef or RegisteredDeviceResourceRef"
            )
    if fact.subject_object_id is not None:
        _require_text(fact.subject_object_id, f"{path}.subject_object_id")


def validate_bookkeeping_ledger(ledger: BookkeepingLedger) -> None:
    """Validate sequence, lineage, WQE context and completion consistency."""

    _validate_bookkeeping_ledger_state(ledger)


def framework_request_arrivals(
    ledger: BookkeepingLedger,
) -> tuple[FrameworkRequestArrival, ...]:
    """Project exact request arrivals from validated framework objects.

    The created-object timestamp is the authority. Metadata fields are not
    consulted because they are descriptive copies of that timestamp.
    Projection order is ledger order; consumers may sort by arrival while
    retaining ``sequence`` as the deterministic tie break.
    """

    validate_bookkeeping_ledger(ledger)
    arrivals: list[FrameworkRequestArrival] = []
    seen_request_ids: set[str] = set()
    for entry in ledger.entries:
        fact = entry.fact
        if not isinstance(fact, CreatedObjectRecord):
            continue
        if fact.ref.kind is not CreatedObjectKind.FRAMEWORK_REQUEST:
            continue
        if fact.owner is not ObjectOwner.FRAMEWORK:
            raise ValueError(
                f"ledger.entries[{entry.sequence}].fact.owner: framework request "
                "must be owned by the framework"
            )
        request_ids = fact.scope.correlation.request_ids
        if len(request_ids) != 1:
            raise ValueError(
                f"ledger.entries[{entry.sequence}].fact.scope.correlation.request_ids: "
                "framework request must name exactly one request"
            )
        request_id = request_ids[0]
        if request_id in seen_request_ids:
            raise ValueError(
                "bookkeeping ledger contains more than one framework request "
                f"object for {request_id!r}"
            )
        seen_request_ids.add(request_id)
        arrivals.append(
            FrameworkRequestArrival(
                sequence=entry.sequence,
                request_id=request_id,
                arrived_at_ps=fact.created_at_ps,
                request_ref=fact.ref,
            )
        )
    return tuple(arrivals)


def structural_wqe_projections(
    ledger: BookkeepingLedger,
) -> tuple[StructuralWqeStateProjection, ...]:
    """Project validated structural WQE state keyed solely by StructuralWqeKey."""

    state = _validate_bookkeeping_ledger_state(ledger)
    ordered_keys: list[StructuralWqeKey] = [
        entry.fact.key
        for entry in ledger.entries
        if isinstance(entry.fact, StructuralWqeRecord)
    ]
    projections: list[StructuralWqeStateProjection] = []
    for key in ordered_keys:
        wqe_state = state.structural_wqe_for_key(key)
        assert wqe_state is not None
        projections.append(
            StructuralWqeStateProjection(
                key=key,
                record=wqe_state.record,
                matched_peer_key=wqe_state.matched_peer_key,
                matched_at_ps=wqe_state.matched_at_ps,
                matched_qpn=wqe_state.matched_qpn,
                matched_bytes=wqe_state.matched_bytes,
                transport_retired_at_ps=wqe_state.transport_retired_at_ps,
                completion_status=wqe_state.completion_status,
                cqe_visible_at_ps=wqe_state.cqe_visible_at_ps,
                cqe_sequence=wqe_state.cqe_sequence,
                cq_producer_index=wqe_state.cq_producer_index,
                cq_polled_at_ps=wqe_state.cq_polled_at_ps,
                cq_consume_sequence=wqe_state.cq_consume_sequence,
                sq_reclaimed_at_ps=wqe_state.sq_reclaimed_at_ps,
                reclaim_reason=wqe_state.reclaim_reason,
                reclaimed_by_key=wqe_state.reclaimed_by_key,
            )
        )
    return tuple(projections)


@dataclass(frozen=True)
class _StructuralWqeLiveState:
    record: StructuralWqeRecord
    last_event_at_ps: int
    matched_peer_key: StructuralWqeKey | None = None
    matched_at_ps: int | None = None
    matched_qpn: int | None = None
    matched_bytes: int | None = None
    transport_retired_at_ps: int | None = None
    completion_status: StructuralCompletionStatus | None = None
    cqe_visible_at_ps: int | None = None
    cqe_sequence: int | None = None
    cq_producer_index: int | None = None
    cq_polled_at_ps: int | None = None
    cq_consume_sequence: int | None = None
    sq_reclaimed_at_ps: int | None = None
    reclaim_reason: SqReclaimReason | None = None
    reclaimed_by_key: StructuralWqeKey | None = None


_WqKeyPrefix: TypeAlias = tuple[str, int, StructuralWqKind, int]


@dataclass
class _BookkeepingValidationState:
    """Root or copy-on-write state consumed by the shared rule engine."""

    base: _BookkeepingValidationState | None = None
    objects: dict[str, CreatedObjectRecord] = field(default_factory=dict)
    subject_timestamps: dict[str, int] = field(default_factory=dict)
    completed_wqes: set[str] = field(default_factory=set)
    registered_resources: dict[tuple[str, str], RegisteredDeviceResourceRef] = field(
        default_factory=dict
    )
    structural_wqes_by_id: dict[str, StructuralWqeKey] = field(default_factory=dict)
    structural_wqe_states: dict[StructuralWqeKey, _StructuralWqeLiveState] = field(
        default_factory=dict
    )
    wq_refs_by_prefix: dict[_WqKeyPrefix, CreatedObjectRef] = field(
        default_factory=dict
    )
    cqe_sequences: set[tuple[str, str, int]] = field(default_factory=set)
    cq_consume_sequences: set[tuple[str, str, int]] = field(default_factory=set)

    def transaction(self) -> _BookkeepingValidationState:
        """Return an isolated batch overlay that can be committed atomically."""

        return _BookkeepingValidationState(base=self)

    def object_for(self, object_id: str) -> CreatedObjectRecord | None:
        record = self.objects.get(object_id)
        if record is not None:
            return record
        if self.base is not None:
            return self.base.object_for(object_id)
        return None

    def structural_key_for_id(self, object_id: str) -> StructuralWqeKey | None:
        key = self.structural_wqes_by_id.get(object_id)
        if key is not None:
            return key
        if self.base is not None:
            return self.base.structural_key_for_id(object_id)
        return None

    def structural_wqe_for_key(
        self, key: StructuralWqeKey
    ) -> _StructuralWqeLiveState | None:
        found = self.structural_wqe_states.get(key)
        if found is not None:
            return found
        if self.base is not None:
            return self.base.structural_wqe_for_key(key)
        return None

    def has_object(self, object_id: str) -> bool:
        return (
            self.object_for(object_id) is not None
            or self.structural_key_for_id(object_id) is not None
        )

    def any_object_ref_and_time(
        self, object_id: str
    ) -> tuple[CreatedObjectRef, int, BookkeepingScope] | None:
        record = self.object_for(object_id)
        if record is not None:
            return (record.ref, record.created_at_ps, record.scope)
        wqe_key = self.structural_key_for_id(object_id)
        if wqe_key is not None:
            wqe_state = self.structural_wqe_for_key(wqe_key)
            assert wqe_state is not None
            return (
                wqe_state.record.ref,
                wqe_state.record.posted_at_ps,
                wqe_state.record.scope,
            )
        return None

    def wq_ref_for_prefix(self, prefix: _WqKeyPrefix) -> CreatedObjectRef | None:
        found = self.wq_refs_by_prefix.get(prefix)
        if found is not None:
            return found
        if self.base is not None:
            return self.base.wq_ref_for_prefix(prefix)
        return None

    def has_cqe_sequence(self, key: tuple[str, str, int]) -> bool:
        if key in self.cqe_sequences:
            return True
        return self.base is not None and self.base.has_cqe_sequence(key)

    def has_cq_consume_sequence(self, key: tuple[str, str, int]) -> bool:
        if key in self.cq_consume_sequences:
            return True
        return self.base is not None and self.base.has_cq_consume_sequence(key)

    def subject_timestamp(self, object_id: str) -> int:
        timestamp = self.subject_timestamps.get(object_id)
        if timestamp is not None:
            return timestamp
        if self.base is not None:
            return self.base.subject_timestamp(object_id)
        return -1

    def wqe_is_completed(self, object_id: str) -> bool:
        if object_id in self.completed_wqes:
            return True
        return self.base is not None and self.base.wqe_is_completed(object_id)

    def registered_resource_for(
        self, key: tuple[str, str]
    ) -> RegisteredDeviceResourceRef | None:
        found = self.registered_resources.get(key)
        if found is not None:
            return found
        if self.base is not None:
            return self.base.registered_resource_for(key)
        return None

    def commit(self) -> None:
        if self.base is None:
            raise RuntimeError("root validation state cannot be committed")
        self.base.objects.update(self.objects)
        self.base.subject_timestamps.update(self.subject_timestamps)
        self.base.completed_wqes.update(self.completed_wqes)
        self.base.registered_resources.update(self.registered_resources)
        self.base.structural_wqes_by_id.update(self.structural_wqes_by_id)
        self.base.structural_wqe_states.update(self.structural_wqe_states)
        self.base.wq_refs_by_prefix.update(self.wq_refs_by_prefix)
        self.base.cqe_sequences.update(self.cqe_sequences)
        self.base.cq_consume_sequences.update(self.cq_consume_sequences)


def _validate_bookkeeping_entry(
    entry: BookkeepingEntry,
    expected_sequence: int,
    state: _BookkeepingValidationState,
) -> None:
    """Apply every per-fact rule against the supplied prior ledger state."""

    path = f"ledger.entries[{expected_sequence}]"
    if not isinstance(entry, BookkeepingEntry):
        raise TypeError(f"{path}: expected BookkeepingEntry")
    _require_integer(entry.sequence, f"{path}.sequence", nonnegative=True)
    if entry.sequence != expected_sequence:
        raise ValueError(f"{path}.sequence: expected contiguous value {expected_sequence}")
    fact = entry.fact
    timestamp = _fact_timestamp(fact)
    _require_integer(timestamp, f"{path}.timestamp_ps", nonnegative=True)

    if isinstance(fact, CreatedObjectRecord):
        _validate_ref(fact.ref, f"{path}.fact.ref")
        if state.has_object(fact.ref.object_id):
            raise ValueError(f"{path}.fact.ref.object_id: duplicate object ID")
        if not isinstance(fact.owner, ObjectOwner):
            raise TypeError(f"{path}.fact.owner: expected ObjectOwner")
        _validate_scope(fact.scope, f"{path}.fact.scope")
        if fact.native_id is not None:
            _require_text(fact.native_id, f"{path}.fact.native_id")
        _validate_ref_tuple(fact.parent_refs, f"{path}.fact.parent_refs")
        if fact.ref in fact.parent_refs:
            raise ValueError(f"{path}.fact.parent_refs: object cannot parent itself")
        parent_records: list[CreatedObjectRecord] = []
        for parent_index, parent in enumerate(fact.parent_refs):
            prior = state.object_for(parent.object_id)
            if prior is None or prior.ref != parent:
                raise ValueError(
                    f"{path}.fact.parent_refs[{parent_index}]: unknown object reference"
                )
            if fact.created_at_ps < prior.created_at_ps:
                raise ValueError(
                    f"{path}.fact.parent_refs[{parent_index}]: child predates parent"
                )
            parent_records.append(prior)
        _validate_scope_lineage(
            tuple(parent_records),
            fact.scope,
            f"{path}.fact.parent_refs",
        )
        _validate_metadata(fact.metadata, f"{path}.fact.metadata")
        if fact.ref.kind is CreatedObjectKind.NETWORK_WQE:
            parent_kinds = [parent.kind for parent in fact.parent_refs]
            for queue_kind, queue_name in (
                (CreatedObjectKind.SEND_QUEUE, "send queue"),
                (CreatedObjectKind.RECEIVE_QUEUE, "receive queue"),
                (CreatedObjectKind.COMPLETION_QUEUE, "completion queue"),
            ):
                if parent_kinds.count(queue_kind) != 1:
                    raise ValueError(
                        f"{path}.fact.parent_refs: WQE requires exactly one {queue_name}"
                    )
            transports = parent_kinds.count(
                CreatedObjectKind.DCQCN_QP
            ) + parent_kinds.count(CreatedObjectKind.RNIC_CN_LINK_PAIR)
            if transports > 1:
                raise ValueError(
                    f"{path}.fact.parent_refs: WQE permits at most one QP or link pair"
                )
            transport_metadata = _metadata_dict(fact.metadata).get("transport_kind")
            if transports == 0 and transport_metadata != "none":
                raise ValueError(
                    f"{path}.fact.metadata: transport-free WQE requires transport_kind=none"
                )
            if transports == 1 and transport_metadata == "none":
                raise ValueError(
                    f"{path}.fact.metadata: physical WQE cannot use transport_kind=none"
                )
        state.objects[fact.ref.object_id] = fact
        return

    if isinstance(fact, StageRecord):
        if not isinstance(fact.stage, ProcessingStage):
            raise TypeError(f"{path}.fact.stage: expected ProcessingStage")
        if not isinstance(fact.phase, StagePhase):
            raise TypeError(f"{path}.fact.phase: expected StagePhase")
        _validate_scope(fact.scope, f"{path}.fact.scope")
        _validate_ref_tuple(fact.object_refs, f"{path}.fact.object_refs")
        referenced_records: list[CreatedObjectRecord] = []
        for ref_index, ref in enumerate(fact.object_refs):
            resolved = state.any_object_ref_and_time(ref.object_id)
            if resolved is None or resolved[0] != ref:
                raise ValueError(
                    f"{path}.fact.object_refs[{ref_index}]: unknown object reference"
                )
            if fact.timestamp_ps < resolved[1]:
                raise ValueError(
                    f"{path}.fact.object_refs[{ref_index}]: stage predates object"
                )
            prior_obj = state.object_for(ref.object_id)
            if prior_obj is not None:
                referenced_records.append(prior_obj)
            else:
                referenced_records.append(
                    CreatedObjectRecord(
                        ref=resolved[0],
                        owner=ObjectOwner.NETWORK_BACKEND,
                        created_at_ps=resolved[1],
                        scope=resolved[2],
                    )
                )
        _validate_scope_lineage(
            tuple(referenced_records),
            fact.scope,
            f"{path}.fact.object_refs",
        )
        return

    if isinstance(fact, StructuralWqeRecord):
        _validate_structural_wqe_record(fact, f"{path}.fact", state)
        return

    if isinstance(fact, StructuralWqeLifecycleRecord):
        _validate_structural_wqe_lifecycle(fact, f"{path}.fact", state)
        return

    if isinstance(fact, StructuralRxMatchRecord):
        _validate_structural_rx_match(fact, f"{path}.fact", state)
        return

    if not isinstance(fact, CompletionEvent):
        raise TypeError(f"{path}.fact: unsupported fact {type(fact).__name__}")
    _validate_completion_event(fact, f"{path}.fact")
    if isinstance(fact.resource, RegisteredDeviceResourceRef):
        instance_key = (
            fact.resource.device_instance_id,
            fact.resource.resource_instance_id,
        )
        prior_resource = state.registered_resource_for(instance_key)
        if prior_resource is not None and prior_resource != fact.resource:
            raise ValueError(
                f"{path}.fact.resource: duplicate (device_instance_id, "
                f"resource_instance_id) {instance_key!r} bound to conflicting "
                "registered resources"
            )
        state.registered_resources[instance_key] = fact.resource
    subject_id = fact.subject_object_id
    if subject_id is None:
        return
    structural_key = state.structural_key_for_id(subject_id)
    if structural_key is not None:
        wqe_state = state.structural_wqe_for_key(structural_key)
        assert wqe_state is not None
        scope = wqe_state.record.scope
        if scope.execution_id is not None and scope.execution_id != fact.execution_id:
            raise ValueError(f"{path}.fact.execution_id: does not match subject scope")
        if scope.operation_id is not None and scope.operation_id != fact.operation_id:
            raise ValueError(f"{path}.fact.operation_id: does not match subject scope")
        if fact.timestamp_ps < wqe_state.record.posted_at_ps:
            raise ValueError(f"{path}.fact.timestamp_ps: completion predates subject")
        prior_timestamp = state.subject_timestamp(subject_id)
        if fact.timestamp_ps < prior_timestamp:
            raise ValueError(
                f"{path}.fact.timestamp_ps: subject timestamps must be nondecreasing"
            )
        state.subject_timestamps[subject_id] = fact.timestamp_ps
        if state.wqe_is_completed(subject_id):
            if fact.phase is EventPhase.COMPLETED:
                raise ValueError(f"{path}.fact: WQE has more than one completion")
            raise ValueError(f"{path}.fact: WQE accepts no events after its completion")
        if fact.phase is EventPhase.COMPLETED:
            requires_cqe = (
                wqe_state.record.signaled
                or (
                    wqe_state.completion_status is not None
                    and wqe_state.completion_status
                    is not StructuralCompletionStatus.SUCCESS
                )
            )
            if not requires_cqe:
                raise ValueError(
                    f"{path}.fact: unsignaled structural WQE cannot emit a "
                    "completion-queue CompletionEvent"
                )
            expected_resource = ResourceRef(
                ResourceKind.COMPLETION_QUEUE,
                wqe_state.record.completion_queue_ref.object_id,
            )
            if fact.resource != expected_resource:
                raise ValueError(
                    f"{path}.fact.resource: WQE completion must name its completion queue"
                )
            state.completed_wqes.add(subject_id)
        return

    subject = state.object_for(subject_id)
    if subject is None:
        raise ValueError(f"{path}.fact.subject_object_id: unknown object ID")
    scope = subject.scope
    if scope.execution_id is not None and scope.execution_id != fact.execution_id:
        raise ValueError(f"{path}.fact.execution_id: does not match subject scope")
    if scope.operation_id is not None and scope.operation_id != fact.operation_id:
        raise ValueError(f"{path}.fact.operation_id: does not match subject scope")
    if fact.timestamp_ps < subject.created_at_ps:
        raise ValueError(f"{path}.fact.timestamp_ps: completion predates subject")
    prior_timestamp = state.subject_timestamp(subject_id)
    if fact.timestamp_ps < prior_timestamp:
        raise ValueError(f"{path}.fact.timestamp_ps: subject timestamps must be nondecreasing")
    state.subject_timestamps[subject_id] = fact.timestamp_ps
    if subject.ref.kind is CreatedObjectKind.NETWORK_WQE:
        if state.wqe_is_completed(subject_id):
            if fact.phase is EventPhase.COMPLETED:
                raise ValueError(f"{path}.fact: WQE has more than one completion")
            raise ValueError(f"{path}.fact: WQE accepts no events after its completion")
        if fact.phase is EventPhase.COMPLETED:
            completion_queues = tuple(
                parent
                for parent in subject.parent_refs
                if parent.kind is CreatedObjectKind.COMPLETION_QUEUE
            )
            expected_resource = ResourceRef(
                ResourceKind.COMPLETION_QUEUE,
                completion_queues[0].object_id,
            )
            if fact.resource != expected_resource:
                raise ValueError(
                    f"{path}.fact.resource: WQE completion must name its completion queue"
                )
            state.completed_wqes.add(subject_id)


def _validate_structural_wqe_record(
    fact: StructuralWqeRecord,
    path: str,
    state: _BookkeepingValidationState,
) -> None:
    from dataclasses import replace

    _ = replace
    _validate_ref(fact.ref, f"{path}.ref")
    if fact.ref.kind is not CreatedObjectKind.NETWORK_WQE:
        raise ValueError(f"{path}.ref.kind: structural WQE must use network-wqe kind")
    if state.has_object(fact.ref.object_id):
        raise ValueError(f"{path}.ref.object_id: duplicate object ID")
    _validate_structural_wqe_key(fact.key, f"{path}.key")
    if state.structural_wqe_for_key(fact.key) is not None:
        raise ValueError(f"{path}.key: duplicate structural WQE conservation key")
    if not isinstance(fact.owner, ObjectOwner):
        raise TypeError(f"{path}.owner: expected ObjectOwner")
    _require_integer(fact.posted_at_ps, f"{path}.posted_at_ps", nonnegative=True)
    if not isinstance(fact.opcode, StructuralWqeOpcode):
        raise TypeError(f"{path}.opcode: expected StructuralWqeOpcode")
    if type(fact.signaled) is not bool:
        raise ValueError(f"{path}.signaled: must be a boolean")
    _require_integer(fact.payload_bytes, f"{path}.payload_bytes", nonnegative=True)
    _validate_ref(fact.work_queue_ref, f"{path}.work_queue_ref")
    _validate_ref(fact.completion_queue_ref, f"{path}.completion_queue_ref")
    if fact.completion_queue_ref.kind is not CreatedObjectKind.COMPLETION_QUEUE:
        raise ValueError(
            f"{path}.completion_queue_ref: structural WQE requires a completion queue"
        )
    wq_obj = state.object_for(fact.work_queue_ref.object_id)
    if wq_obj is None or wq_obj.ref != fact.work_queue_ref:
        raise ValueError(f"{path}.work_queue_ref: unknown queue object reference")
    if fact.posted_at_ps < wq_obj.created_at_ps:
        raise ValueError(f"{path}.work_queue_ref: WQE predates work queue")
    cq_obj = state.object_for(fact.completion_queue_ref.object_id)
    if cq_obj is None or cq_obj.ref != fact.completion_queue_ref:
        raise ValueError(
            f"{path}.completion_queue_ref: unknown completion queue object reference"
        )
    if fact.posted_at_ps < cq_obj.created_at_ps:
        raise ValueError(f"{path}.completion_queue_ref: WQE predates completion queue")

    expected_wq_kind = {
        StructuralWqKind.SEND: CreatedObjectKind.SEND_QUEUE,
        StructuralWqKind.RECEIVE: CreatedObjectKind.RECEIVE_QUEUE,
        StructuralWqKind.SHARED_RECEIVE: CreatedObjectKind.SHARED_RECEIVE_QUEUE,
    }[fact.key.wq_kind]
    if fact.work_queue_ref.kind is not expected_wq_kind:
        raise ValueError(
            f"{path}.work_queue_ref: wq_kind={fact.key.wq_kind.value!r} requires "
            f"{expected_wq_kind.value!r}, got {fact.work_queue_ref.kind.value!r}"
        )

    wq_prefix: _WqKeyPrefix = (
        fact.key.session_id,
        fact.key.endpoint,
        fact.key.wq_kind,
        fact.key.wq_id,
    )
    bound_wq = state.wq_ref_for_prefix(wq_prefix)
    if bound_wq is not None and bound_wq != fact.work_queue_ref:
        raise ValueError(
            f"{path}.work_queue_ref: conservation-key prefix {wq_prefix!r} is "
            f"already bound to {bound_wq!r}"
        )

    _require_text(fact.transport_kind, f"{path}.transport_kind")
    if fact.destination_endpoint is not None:
        _require_integer(
            fact.destination_endpoint, f"{path}.destination_endpoint", nonnegative=True
        )
    if fact.qpn is not None:
        _require_positive_integer(fact.qpn, f"{path}.qpn")

    if fact.key.wq_kind is StructuralWqKind.SEND:
        if fact.opcode is StructuralWqeOpcode.RECV:
            raise ValueError(f"{path}.opcode: send WQE cannot use recv opcode")
    else:
        if fact.opcode is not StructuralWqeOpcode.RECV:
            raise ValueError(f"{path}.opcode: receive WQE requires recv opcode")
        if not fact.signaled:
            raise ValueError(f"{path}.signaled: receive WQE must be signaled")
        if fact.destination_endpoint is not None:
            raise ValueError(
                f"{path}.destination_endpoint: receive WQE cannot declare destination_endpoint"
            )
        if fact.key.wq_kind is StructuralWqKind.SHARED_RECEIVE and (
            fact.transport_ref is not None
            or fact.transport_kind != "none"
            or fact.qpn is not None
        ):
            raise ValueError(
                f"{path}: SRQ receive WQE cannot pre-bind a QP transport or QPN "
                "before RX matching"
            )

    if fact.transport_ref is not None:
        _validate_ref(fact.transport_ref, f"{path}.transport_ref")
        if fact.transport_ref.kind not in {
            CreatedObjectKind.DCQCN_QP,
            CreatedObjectKind.RNIC_CN_LINK_PAIR,
        }:
            raise ValueError(
                f"{path}.transport_ref: expected DCQCN QP or RNIC-CN link pair"
            )
        transport_obj = state.object_for(fact.transport_ref.object_id)
        if transport_obj is None or transport_obj.ref != fact.transport_ref:
            raise ValueError(f"{path}.transport_ref: unknown transport object reference")
        if fact.posted_at_ps < transport_obj.created_at_ps:
            raise ValueError(f"{path}.transport_ref: WQE predates transport object")
        if fact.transport_kind == "none":
            raise ValueError(
                f"{path}.transport_kind: physical transport WQE cannot use transport_kind=none"
            )
    elif fact.transport_kind != "none":
        raise ValueError(
            f"{path}.transport_kind: transport-free WQE requires transport_kind=none"
        )

    _validate_structural_wqe_aliases(fact.aliases, f"{path}.aliases")
    _validate_scope(fact.scope, f"{path}.scope")
    _validate_ref_tuple(fact.causal_parent_refs, f"{path}.causal_parent_refs")
    if fact.ref in fact.causal_parent_refs:
        raise ValueError(f"{path}.causal_parent_refs: WQE cannot parent itself")
    causal_records: list[CreatedObjectRecord] = []
    for index, parent_ref in enumerate(fact.causal_parent_refs):
        if parent_ref.kind in _QUEUE_OR_TRANSPORT_OBJECT_KINDS:
            raise ValueError(
                f"{path}.causal_parent_refs[{index}]: queue and transport references "
                "must use typed structural WQE fields"
            )
        parent_obj = state.object_for(parent_ref.object_id)
        if parent_obj is None or parent_obj.ref != parent_ref:
            raise ValueError(
                f"{path}.causal_parent_refs[{index}]: unknown causal parent reference"
            )
        if fact.posted_at_ps < parent_obj.created_at_ps:
            raise ValueError(
                f"{path}.causal_parent_refs[{index}]: WQE predates causal parent"
            )
        causal_records.append(parent_obj)
    _validate_scope_lineage(
        tuple(causal_records),
        fact.scope,
        f"{path}.causal_parent_refs",
    )
    _validate_metadata(fact.metadata, f"{path}.metadata")

    state.wq_refs_by_prefix[wq_prefix] = fact.work_queue_ref
    state.structural_wqes_by_id[fact.ref.object_id] = fact.key
    state.structural_wqe_states[fact.key] = _StructuralWqeLiveState(
        record=fact,
        last_event_at_ps=fact.posted_at_ps,
    )


def _validate_structural_rx_match(
    fact: StructuralRxMatchRecord,
    path: str,
    state: _BookkeepingValidationState,
) -> None:
    from dataclasses import replace

    _validate_structural_wqe_key(fact.send_key, f"{path}.send_key")
    _validate_structural_wqe_key(fact.receive_key, f"{path}.receive_key")
    _require_integer(fact.matched_at_ps, f"{path}.matched_at_ps", nonnegative=True)
    if fact.send_key.session_id != fact.receive_key.session_id:
        raise ValueError(f"{path}: RX match keys must belong to the same session_id")
    send_state = state.structural_wqe_for_key(fact.send_key)
    if send_state is None:
        raise ValueError(f"{path}.send_key: unknown structural WQE key")
    recv_state = state.structural_wqe_for_key(fact.receive_key)
    if recv_state is None:
        raise ValueError(f"{path}.receive_key: unknown structural WQE key")
    if fact.send_key.wq_kind is not StructuralWqKind.SEND:
        raise ValueError(f"{path}.send_key: RX match send_key must name a send WQE")
    if send_state.record.opcode.is_one_sided:
        raise ValueError(
            f"{path}.send_key: one-sided opcode {send_state.record.opcode.value!r} "
            "cannot match or consume a receive WQE"
        )
    if fact.receive_key.wq_kind not in {
        StructuralWqKind.RECEIVE,
        StructuralWqKind.SHARED_RECEIVE,
    }:
        raise ValueError(
            f"{path}.receive_key: RX match receive_key must name an RQ or SRQ WQE"
        )
    if send_state.matched_peer_key is not None:
        raise ValueError(f"{path}.send_key: send WQE is already RX-matched")
    if recv_state.matched_peer_key is not None:
        raise ValueError(f"{path}.receive_key: receive WQE is already consumed")
    if fact.matched_at_ps < send_state.record.posted_at_ps:
        raise ValueError(f"{path}.matched_at_ps: RX match predates send WQE")
    if fact.matched_at_ps < recv_state.record.posted_at_ps:
        raise ValueError(f"{path}.matched_at_ps: RX match predates receive WQE")
    if recv_state.transport_retired_at_ps is not None:
        raise ValueError(
            f"{path}.receive_key: RX match cannot follow receive transport retirement"
        )
    if (
        send_state.transport_retired_at_ps is not None
        and fact.matched_at_ps > send_state.transport_retired_at_ps
    ):
        raise ValueError(
            f"{path}.matched_at_ps: RX match cannot postdate send transport retirement"
        )
    if (
        send_state.record.destination_endpoint is not None
        and send_state.record.destination_endpoint != fact.receive_key.endpoint
    ):
        raise ValueError(
            f"{path}.receive_key.endpoint: disagrees with send destination_endpoint"
        )
    if fact.matched_qpn is not None:
        _require_positive_integer(fact.matched_qpn, f"{path}.matched_qpn")
        if (
            recv_state.record.qpn is not None
            and recv_state.record.qpn != fact.matched_qpn
        ):
            raise ValueError(f"{path}.matched_qpn: disagrees with receive WQE QPN")
    elif fact.receive_key.wq_kind is StructuralWqKind.SHARED_RECEIVE:
        raise ValueError(f"{path}.matched_qpn: SRQ RX match requires matched_qpn")

    resolved_bytes = send_state.record.payload_bytes
    if fact.matched_bytes is not None:
        _require_integer(fact.matched_bytes, f"{path}.matched_bytes", nonnegative=True)
        if fact.matched_bytes != send_state.record.payload_bytes:
            raise ValueError(
                f"{path}.matched_bytes: disagrees with send WQE payload_bytes"
            )
        resolved_bytes = fact.matched_bytes
    if recv_state.record.payload_bytes < resolved_bytes:
        raise ValueError(
            f"{path}: send payload exceeds posted receive WQE buffer capacity"
        )

    state.structural_wqe_states[fact.send_key] = replace(
        send_state,
        last_event_at_ps=max(send_state.last_event_at_ps, fact.matched_at_ps),
        matched_peer_key=fact.receive_key,
        matched_at_ps=fact.matched_at_ps,
        matched_qpn=fact.matched_qpn,
        matched_bytes=resolved_bytes,
    )
    state.structural_wqe_states[fact.receive_key] = replace(
        recv_state,
        last_event_at_ps=max(recv_state.last_event_at_ps, fact.matched_at_ps),
        matched_peer_key=fact.send_key,
        matched_at_ps=fact.matched_at_ps,
        matched_qpn=fact.matched_qpn,
        matched_bytes=resolved_bytes,
    )


def _validate_structural_wqe_lifecycle(
    fact: StructuralWqeLifecycleRecord,
    path: str,
    state: _BookkeepingValidationState,
) -> None:
    from dataclasses import replace

    _validate_structural_wqe_key(fact.key, f"{path}.key")
    if not isinstance(fact.event_kind, StructuralWqeEventKind):
        raise TypeError(f"{path}.event_kind: expected StructuralWqeEventKind")
    _require_integer(fact.timestamp_ps, f"{path}.timestamp_ps", nonnegative=True)
    wqe_state = state.structural_wqe_for_key(fact.key)
    if wqe_state is None:
        raise ValueError(f"{path}.key: unknown structural WQE key")
    if fact.timestamp_ps < wqe_state.record.posted_at_ps:
        raise ValueError(f"{path}.timestamp_ps: lifecycle event predates WQE post")
    if fact.timestamp_ps < wqe_state.last_event_at_ps:
        raise ValueError(
            f"{path}.timestamp_ps: WQE lifecycle timestamps must be nondecreasing"
        )
    if fact.completed_bytes is not None:
        _require_integer(
            fact.completed_bytes, f"{path}.completed_bytes", nonnegative=True
        )

    if fact.event_kind is StructuralWqeEventKind.TRANSPORT_RETIRED:
        if wqe_state.transport_retired_at_ps is not None:
            raise ValueError(f"{path}: WQE has more than one transport-retired event")
        if not isinstance(fact.completion_status, StructuralCompletionStatus):
            raise ValueError(
                f"{path}.completion_status: transport-retired requires completion_status"
            )
        if any(
            field_val is not None
            for field_val in (
                fact.reclaim_reason,
                fact.reclaimed_by_key,
                fact.completion_queue_ref,
                fact.cqe_sequence,
                fact.cq_producer_index,
                fact.cq_consume_sequence,
            )
        ):
            raise ValueError(
                f"{path}: transport-retired carries forbidden CQ or SQ-reclaim fields"
            )
        if (
            fact.key.wq_kind
            in {StructuralWqKind.RECEIVE, StructuralWqKind.SHARED_RECEIVE}
            and fact.completion_status is StructuralCompletionStatus.SUCCESS
            and wqe_state.matched_peer_key is None
        ):
            raise ValueError(
                f"{path}: receive WQE cannot retire with success before RX matching"
            )
        state.structural_wqe_states[fact.key] = replace(
            wqe_state,
            last_event_at_ps=fact.timestamp_ps,
            transport_retired_at_ps=fact.timestamp_ps,
            completion_status=fact.completion_status,
        )
        return

    if fact.event_kind is StructuralWqeEventKind.CQE_VISIBLE:
        if wqe_state.transport_retired_at_ps is None:
            raise ValueError(
                f"{path}: cqe-visible requires prior transport-retired fact"
            )
        if wqe_state.cqe_visible_at_ps is not None:
            raise ValueError(f"{path}: WQE has more than one cqe-visible event")
        assert wqe_state.completion_status is not None
        if (
            not wqe_state.record.signaled
            and wqe_state.completion_status is StructuralCompletionStatus.SUCCESS
        ):
            raise ValueError(
                f"{path}: unsignaled successful WQE cannot emit cqe-visible"
            )
        if fact.completion_status != wqe_state.completion_status:
            raise ValueError(
                f"{path}.completion_status: must match transport-retired status"
            )
        if fact.completion_queue_ref is None:
            raise ValueError(
                f"{path}.completion_queue_ref: cqe-visible requires completion_queue_ref"
            )
        _validate_ref(fact.completion_queue_ref, f"{path}.completion_queue_ref")
        if fact.completion_queue_ref != wqe_state.record.completion_queue_ref:
            raise ValueError(
                f"{path}.completion_queue_ref: must match WQE completion_queue_ref"
            )
        cqe_seq = _require_positive_integer(fact.cqe_sequence, f"{path}.cqe_sequence")
        _require_integer(
            fact.cq_producer_index, f"{path}.cq_producer_index", nonnegative=True
        )
        if any(
            field_val is not None
            for field_val in (
                fact.reclaim_reason,
                fact.reclaimed_by_key,
                fact.cq_consume_sequence,
            )
        ):
            raise ValueError(
                f"{path}: cqe-visible cannot carry reclaim or consume fields"
            )
        cq_seq_key = (
            fact.key.session_id,
            fact.completion_queue_ref.object_id,
            cqe_seq,
        )
        if state.has_cqe_sequence(cq_seq_key):
            raise ValueError(
                f"{path}.cqe_sequence: duplicate CQE sequence {cqe_seq} on "
                f"{fact.completion_queue_ref.object_id!r}"
            )
        state.cqe_sequences.add(cq_seq_key)
        state.structural_wqe_states[fact.key] = replace(
            wqe_state,
            last_event_at_ps=fact.timestamp_ps,
            cqe_visible_at_ps=fact.timestamp_ps,
            cqe_sequence=cqe_seq,
            cq_producer_index=fact.cq_producer_index,
        )
        return

    if fact.event_kind is StructuralWqeEventKind.CQ_POLLED:
        if wqe_state.cqe_visible_at_ps is None:
            raise ValueError(f"{path}: cq-polled requires prior cqe-visible fact")
        if wqe_state.cq_polled_at_ps is not None:
            raise ValueError(f"{path}: WQE has more than one cq-polled event")
        if fact.completion_queue_ref is None:
            raise ValueError(
                f"{path}.completion_queue_ref: cq-polled requires completion_queue_ref"
            )
        _validate_ref(fact.completion_queue_ref, f"{path}.completion_queue_ref")
        if fact.completion_queue_ref != wqe_state.record.completion_queue_ref:
            raise ValueError(
                f"{path}.completion_queue_ref: must match WQE completion_queue_ref"
            )
        consume_seq = _require_positive_integer(
            fact.cq_consume_sequence, f"{path}.cq_consume_sequence"
        )
        if any(
            field_val is not None
            for field_val in (
                fact.completion_status,
                fact.reclaim_reason,
                fact.reclaimed_by_key,
                fact.cqe_sequence,
                fact.cq_producer_index,
                fact.completed_bytes,
            )
        ):
            raise ValueError(f"{path}: cq-polled carries forbidden auxiliary fields")
        consume_key = (
            fact.key.session_id,
            fact.completion_queue_ref.object_id,
            consume_seq,
        )
        if state.has_cq_consume_sequence(consume_key):
            raise ValueError(
                f"{path}.cq_consume_sequence: duplicate CQ consume sequence "
                f"{consume_seq} on {fact.completion_queue_ref.object_id!r}"
            )
        state.cq_consume_sequences.add(consume_key)
        state.structural_wqe_states[fact.key] = replace(
            wqe_state,
            last_event_at_ps=fact.timestamp_ps,
            cq_polled_at_ps=fact.timestamp_ps,
            cq_consume_sequence=consume_seq,
        )
        return

    if fact.event_kind is StructuralWqeEventKind.SQ_RECLAIMED:
        if fact.key.wq_kind is not StructuralWqKind.SEND:
            raise ValueError(f"{path}: receive WQE cannot emit sq-reclaimed")
        if wqe_state.transport_retired_at_ps is None:
            raise ValueError(
                f"{path}: sq-reclaimed requires prior transport-retired fact"
            )
        if wqe_state.sq_reclaimed_at_ps is not None:
            raise ValueError(f"{path}: WQE has more than one sq-reclaimed event")
        if not isinstance(fact.reclaim_reason, SqReclaimReason):
            raise ValueError(
                f"{path}.reclaim_reason: sq-reclaimed requires SqReclaimReason"
            )
        if any(
            field_val is not None
            for field_val in (
                fact.completion_status,
                fact.completion_queue_ref,
                fact.cqe_sequence,
                fact.cq_producer_index,
                fact.cq_consume_sequence,
                fact.completed_bytes,
            )
        ):
            raise ValueError(f"{path}: sq-reclaimed carries forbidden CQ fields")
        if fact.reclaim_reason is SqReclaimReason.SIGNALED_CQ_POLL:
            if fact.reclaimed_by_key is not None:
                raise ValueError(
                    f"{path}.reclaimed_by_key: must be None for signaled_cq_poll"
                )
            if wqe_state.cq_polled_at_ps is None:
                raise ValueError(
                    f"{path}: signaled_cq_poll reclaim requires prior cq-polled fact"
                )
        elif fact.reclaim_reason is SqReclaimReason.LATER_SIGNALED_CQ_POLL:
            if fact.reclaimed_by_key is None:
                raise ValueError(
                    f"{path}.reclaimed_by_key: later_signaled_cq_poll requires "
                    "reclaimed_by_key"
                )
            _validate_structural_wqe_key(
                fact.reclaimed_by_key, f"{path}.reclaimed_by_key"
            )
            reclaimer = state.structural_wqe_for_key(fact.reclaimed_by_key)
            if reclaimer is None:
                raise ValueError(
                    f"{path}.reclaimed_by_key: unknown structural WQE key"
                )
            same_sq = (
                fact.reclaimed_by_key.session_id == fact.key.session_id
                and fact.reclaimed_by_key.endpoint == fact.key.endpoint
                and fact.reclaimed_by_key.wq_kind is StructuralWqKind.SEND
                and fact.reclaimed_by_key.wq_id == fact.key.wq_id
            )
            if not same_sq or fact.reclaimed_by_key.post_sequence <= fact.key.post_sequence:
                raise ValueError(
                    f"{path}.reclaimed_by_key: must name a later post_sequence on "
                    "the same send queue"
                )
            if (
                reclaimer.cq_polled_at_ps is None
                or fact.timestamp_ps < reclaimer.cq_polled_at_ps
            ):
                raise ValueError(
                    f"{path}.reclaimed_by_key: reclaiming WQE has not yet been polled"
                )
        else:
            if fact.reclaimed_by_key is not None:
                raise ValueError(
                    f"{path}.reclaimed_by_key: must be None for "
                    f"{fact.reclaim_reason.value}"
                )
        state.structural_wqe_states[fact.key] = replace(
            wqe_state,
            last_event_at_ps=fact.timestamp_ps,
            sq_reclaimed_at_ps=fact.timestamp_ps,
            reclaim_reason=fact.reclaim_reason,
            reclaimed_by_key=fact.reclaimed_by_key,
        )
        return


def _validate_bookkeeping_ledger_state(
    ledger: BookkeepingLedger,
) -> _BookkeepingValidationState:
    """Fully validate a ledger and return the resulting incremental state."""

    if not isinstance(ledger, BookkeepingLedger):
        raise TypeError("ledger: expected BookkeepingLedger")
    if not isinstance(ledger.entries, tuple):
        raise TypeError("ledger.entries: in-memory contract requires a tuple")

    state = _BookkeepingValidationState()
    for index, entry in enumerate(ledger.entries):
        _validate_bookkeeping_entry(entry, index, state)
    return state


def _escape_object_id_component(value: str) -> str:
    """Escape the composite-ID separator so distinct pairs never collide."""

    return value.replace("%", "%25").replace(":", "%3A")


class RequestBookkeeper:
    """Mutable append seam with immutable records and atomic validation."""

    def __init__(self, ledger: BookkeepingLedger | None = None) -> None:
        initial = ledger or BookkeepingLedger()
        self._validation_state = _validate_bookkeeping_ledger_state(initial)
        self._entries = list(initial.entries)

    def append(self, fact: BookkeepingFact) -> BookkeepingEntry:
        """Append one fact and return its ledger-assigned entry."""

        return self.extend((fact,))[0]

    def extend(self, facts: Iterable[BookkeepingFact]) -> tuple[BookkeepingEntry, ...]:
        """Atomically append facts after incremental validation."""

        start = len(self._entries)
        additions = tuple(
            BookkeepingEntry(start + offset, fact) for offset, fact in enumerate(facts)
        )
        transaction = self._validation_state.transaction()
        for offset, entry in enumerate(additions):
            _validate_bookkeeping_entry(entry, start + offset, transaction)
        transaction.commit()
        self._entries.extend(additions)
        return additions

    def register_graph(self, graph: ExecutionGraph) -> tuple[BookkeepingEntry, ...]:
        """Append graph and operation facts without mutating the graph."""

        from simllm.core.execution_io import validate_execution_graph

        validate_execution_graph(graph)

        correlations = tuple(
            dict.fromkeys(
                request_id
                for operation in graph.operations
                for request_id in operation.correlation.request_ids
            )
        )
        facts: list[BookkeepingFact] = [
            StageRecord(
                ProcessingStage.EXECUTION,
                StagePhase.ENTERED,
                graph.released_at_ps,
                BookkeepingScope(
                    correlation=OperationCorrelation(request_ids=correlations),
                    step_index=graph.step_index,
                    execution_id=graph.execution_id,
                ),
            )
        ]
        facts.extend(
            CreatedObjectRecord(
                ref=CreatedObjectRef(
                    CreatedObjectKind.EXECUTION_OPERATION,
                    "execution-operation:"
                    f"{_escape_object_id_component(graph.execution_id)}:"
                    f"{_escape_object_id_component(operation.operation_id)}",
                ),
                owner=ObjectOwner.CORE,
                created_at_ps=graph.released_at_ps,
                scope=BookkeepingScope(
                    correlation=operation.correlation,
                    step_index=graph.step_index,
                    execution_id=graph.execution_id,
                    operation_id=operation.operation_id,
                ),
                native_id=operation.operation_id,
            )
            for operation in graph.operations
        )
        return self.extend(facts)

    def snapshot(self) -> BookkeepingLedger:
        """Return an immutable ledger snapshot."""

        return BookkeepingLedger(tuple(self._entries))

    def for_request(self, request_id: str) -> tuple[BookkeepingEntry, ...]:
        """Return facts correlated with one request in append order."""

        _require_text(request_id, "request_id")
        object_scopes: dict[str, BookkeepingScope] = {}
        structural_key_scopes: dict[StructuralWqeKey, BookkeepingScope] = {}
        for entry in self._entries:
            fact = entry.fact
            if isinstance(fact, CreatedObjectRecord):
                object_scopes[fact.ref.object_id] = fact.scope
            elif isinstance(fact, StructuralWqeRecord):
                object_scopes[fact.ref.object_id] = fact.scope
                structural_key_scopes[fact.key] = fact.scope
        # Several operation records may legally share one scope key, e.g. a
        # runtime-appended record next to register_graph's; a subjectless
        # event belongs to every request any of them correlates.
        operation_scopes: dict[tuple[str | None, str | None], list[BookkeepingScope]] = {}
        for entry in self._entries:
            fact = entry.fact
            if (
                isinstance(fact, CreatedObjectRecord)
                and fact.ref.kind is CreatedObjectKind.EXECUTION_OPERATION
            ):
                key = (fact.scope.execution_id, fact.scope.operation_id)
                operation_scopes.setdefault(key, []).append(fact.scope)
        selected: list[BookkeepingEntry] = []
        for entry in self._entries:
            fact = entry.fact
            scopes: tuple[BookkeepingScope, ...] = (_fact_scope(fact),)
            if isinstance(fact, CompletionEvent):
                if fact.subject_object_id is not None:
                    subject_scope = object_scopes.get(fact.subject_object_id)
                    if subject_scope is not None:
                        scopes = (subject_scope,)
                else:
                    matched = operation_scopes.get(
                        (fact.execution_id, fact.operation_id)
                    )
                    if matched:
                        scopes = tuple(matched)
            elif isinstance(fact, StructuralWqeLifecycleRecord):
                key_scope = structural_key_scopes.get(fact.key)
                if key_scope is not None:
                    scopes = (key_scope,)
            elif isinstance(fact, StructuralRxMatchRecord):
                match_scopes = [
                    scope
                    for scope in (
                        structural_key_scopes.get(fact.send_key),
                        structural_key_scopes.get(fact.receive_key),
                    )
                    if scope is not None
                ]
                if match_scopes:
                    scopes = tuple(match_scopes)
            if any(request_id in scope.correlation.request_ids for scope in scopes):
                selected.append(entry)
        return tuple(selected)

    def for_execution(self, execution_id: str) -> tuple[BookkeepingEntry, ...]:
        """Return facts correlated with one execution in append order."""

        _require_text(execution_id, "execution_id")
        structural_exec: dict[StructuralWqeKey, str | None] = {
            entry.fact.key: entry.fact.scope.execution_id
            for entry in self._entries
            if isinstance(entry.fact, StructuralWqeRecord)
        }
        result: list[BookkeepingEntry] = []
        for entry in self._entries:
            fact = entry.fact
            if isinstance(fact, StructuralWqeLifecycleRecord):
                if structural_exec.get(fact.key) == execution_id:
                    result.append(entry)
            elif isinstance(fact, StructuralRxMatchRecord):
                if (
                    structural_exec.get(fact.send_key) == execution_id
                    or structural_exec.get(fact.receive_key) == execution_id
                ):
                    result.append(entry)
            elif _fact_scope(fact).execution_id == execution_id:
                result.append(entry)
        return tuple(result)

    def for_object(
        self,
        ref: CreatedObjectRef,
        *,
        recursive: bool = False,
    ) -> tuple[BookkeepingEntry, ...]:
        """Return direct facts, and optionally all descendant-object facts."""

        _validate_ref(ref, "ref")
        created_refs: set[CreatedObjectRef] = set()
        structural_ref_by_key: dict[StructuralWqeKey, CreatedObjectRef] = {}
        for entry in self._entries:
            fact = entry.fact
            if isinstance(fact, CreatedObjectRecord):
                created_refs.add(fact.ref)
            elif isinstance(fact, StructuralWqeRecord):
                created_refs.add(fact.ref)
                structural_ref_by_key[fact.key] = fact.ref
        if ref not in created_refs:
            return ()
        selected = {ref}
        if recursive:
            changed = True
            while changed:
                changed = False
                for entry in self._entries:
                    fact = entry.fact
                    if isinstance(fact, CreatedObjectRecord):
                        parents = fact.parent_refs
                        candidate = fact.ref
                    elif isinstance(fact, StructuralWqeRecord):
                        parents = (
                            fact.work_queue_ref,
                            fact.completion_queue_ref,
                            *(
                                (fact.transport_ref,)
                                if fact.transport_ref is not None
                                else ()
                            ),
                            *fact.causal_parent_refs,
                        )
                        candidate = fact.ref
                    else:
                        continue
                    if any(parent in selected for parent in parents) and candidate not in selected:
                        selected.add(candidate)
                        changed = True

        result: list[BookkeepingEntry] = []
        selected_ids = {item.object_id for item in selected}
        operation_keys = {
            (entry.fact.scope.execution_id, entry.fact.scope.operation_id)
            for entry in self._entries
            if isinstance(entry.fact, CreatedObjectRecord)
            and entry.fact.ref in selected
            and entry.fact.ref.kind is CreatedObjectKind.EXECUTION_OPERATION
        }
        for entry in self._entries:
            fact = entry.fact
            if isinstance(fact, (CreatedObjectRecord, StructuralWqeRecord)):
                if fact.ref in selected:
                    result.append(entry)
            elif isinstance(fact, StageRecord):
                if any(item in selected for item in fact.object_refs):
                    result.append(entry)
            elif isinstance(fact, StructuralWqeLifecycleRecord):
                if structural_ref_by_key.get(fact.key) in selected:
                    result.append(entry)
            elif isinstance(fact, StructuralRxMatchRecord):
                if (
                    structural_ref_by_key.get(fact.send_key) in selected
                    or structural_ref_by_key.get(fact.receive_key) in selected
                ):
                    result.append(entry)
            elif (
                fact.subject_object_id in selected_ids
                or (fact.execution_id, fact.operation_id) in operation_keys
            ):
                result.append(entry)
        return tuple(result)
