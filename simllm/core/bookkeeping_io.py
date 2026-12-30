"""Strict JSON wire form for central request bookkeeping."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from simllm.core._wire import (
    _array,
    _correlation_from_json,
    _correlation_to_json,
    _enum_value,
    _fail,
    _fields,
    _integer,
    _object,
    _optional_integer,
    _optional_string,
    _scalar,
    _string,
)
from simllm.core.bookkeeping import (
    BOOKKEEPING_SCHEMA,
    BOOKKEEPING_V2_SCHEMA,
    BOOKKEEPING_V3_SCHEMA,
    BookkeepingEntry,
    BookkeepingFact,
    BookkeepingLedger,
    BookkeepingScope,
    CreatedObjectKind,
    CreatedObjectRecord,
    CreatedObjectRef,
    ObjectMetadata,
    ObjectOwner,
    ProcessingStage,
    SqReclaimReason,
    StagePhase,
    StageRecord,
    StructuralCompletionStatus,
    StructuralRxMatchRecord,
    StructuralWqeAliases,
    StructuralWqeEventKind,
    StructuralWqeKey,
    StructuralWqeLifecycleRecord,
    StructuralWqeOpcode,
    StructuralWqeRecord,
    StructuralWqKind,
    validate_bookkeeping_ledger,
)
from simllm.core.execution import (
    CompletionEvent,
    EventPhase,
    RegisteredDeviceRegistryView,
    RegisteredDeviceResourceRef,
    ResourceKind,
    ResourceRef,
)
from simllm.core.execution_io import (
    normalize_registered_device_registries,
    resource_reference_v2_from_json,
    resource_reference_v2_to_json,
)


def _scope_to_json(scope: BookkeepingScope) -> dict[str, Any]:
    return {
        "correlation": _correlation_to_json(scope.correlation),
        "step_index": scope.step_index,
        "execution_id": scope.execution_id,
        "operation_id": scope.operation_id,
    }


def _scope_from_json(value: Any, path: str) -> BookkeepingScope:
    obj = _object(value, path)
    _fields(
        obj,
        path,
        required={"correlation", "step_index", "execution_id", "operation_id"},
    )
    return BookkeepingScope(
        correlation=_correlation_from_json(obj["correlation"], f"{path}.correlation"),
        step_index=_optional_integer(
            obj["step_index"], f"{path}.step_index", nonnegative=True
        ),
        execution_id=_optional_string(obj["execution_id"], f"{path}.execution_id"),
        operation_id=_optional_string(obj["operation_id"], f"{path}.operation_id"),
    )


def _ref_to_json(
    ref: CreatedObjectRef,
    *,
    allow_v3_kinds: bool = False,
    path: str = "ledger.ref",
) -> dict[str, str]:
    if not allow_v3_kinds and ref.kind is CreatedObjectKind.SHARED_RECEIVE_QUEUE:
        _fail(
            path,
            "shared-receive-queue requires simllm-request-bookkeeping-v3",
        )
    return {"kind": ref.kind.value, "object_id": ref.object_id}


def _ref_from_json(
    value: Any,
    path: str,
    *,
    allow_v3_kinds: bool = False,
) -> CreatedObjectRef:
    obj = _object(value, path)
    _fields(obj, path, required={"kind", "object_id"})
    kind = _enum_value(CreatedObjectKind, obj["kind"], f"{path}.kind")
    if not allow_v3_kinds and kind is CreatedObjectKind.SHARED_RECEIVE_QUEUE:
        _fail(
            f"{path}.kind",
            "shared-receive-queue requires simllm-request-bookkeeping-v3",
        )
    return CreatedObjectRef(
        kind=kind,
        object_id=_string(obj["object_id"], f"{path}.object_id"),
    )


def _refs_from_json(
    value: Any,
    path: str,
    *,
    allow_v3_kinds: bool = False,
) -> tuple[CreatedObjectRef, ...]:
    return tuple(
        _ref_from_json(item, f"{path}[{index}]", allow_v3_kinds=allow_v3_kinds)
        for index, item in enumerate(_array(value, path))
    )


def _metadata_to_json(metadata: ObjectMetadata) -> list[list[Any]]:
    return [[name, value] for name, value in metadata]


def _metadata_from_json(value: Any, path: str) -> ObjectMetadata:
    result: list[tuple[str, str | int | float | bool]] = []
    for index, item in enumerate(_array(value, path)):
        item_path = f"{path}[{index}]"
        pair = _array(item, item_path)
        if len(pair) != 2:
            _fail(item_path, "expected a two-item array")
        result.append(
            (
                _string(pair[0], f"{item_path}[0]"),
                _scalar(pair[1], f"{item_path}[1]"),
            )
        )
    return tuple(result)


def _resource_to_json(resource: Any, path: str = "ledger.fact.resource") -> dict[str, str] | None:
    if resource is None:
        return None
    if not isinstance(resource, ResourceRef):
        _fail(
            path,
            "simllm-request-bookkeeping-v1 requires ResourceRef; use "
            "simllm-request-bookkeeping-v2 for RegisteredDeviceResourceRef",
        )
    return {"kind": resource.kind.value, "resource_id": resource.resource_id}


def _resource_from_json(value: Any, path: str) -> ResourceRef | None:
    if value is None:
        return None
    obj = _object(value, path)
    _fields(obj, path, required={"kind", "resource_id"})
    return ResourceRef(
        kind=_enum_value(ResourceKind, obj["kind"], f"{path}.kind"),
        resource_id=_string(obj["resource_id"], f"{path}.resource_id"),
    )


def _fact_to_json(
    fact: BookkeepingFact,
    *,
    allow_v3_kinds: bool = False,
    path: str = "ledger.fact",
) -> dict[str, Any]:
    if isinstance(fact, CreatedObjectRecord):
        return {
            "kind": "object",
            "ref": _ref_to_json(
                fact.ref, allow_v3_kinds=allow_v3_kinds, path=f"{path}.ref"
            ),
            "owner": fact.owner.value,
            "created_at_ps": fact.created_at_ps,
            "scope": _scope_to_json(fact.scope),
            "native_id": fact.native_id,
            "parent_refs": [
                _ref_to_json(
                    ref,
                    allow_v3_kinds=allow_v3_kinds,
                    path=f"{path}.parent_refs[{idx}]",
                )
                for idx, ref in enumerate(fact.parent_refs)
            ],
            "metadata": _metadata_to_json(fact.metadata),
        }
    if isinstance(fact, StageRecord):
        return {
            "kind": "stage",
            "stage": fact.stage.value,
            "phase": fact.phase.value,
            "timestamp_ps": fact.timestamp_ps,
            "scope": _scope_to_json(fact.scope),
            "object_refs": [
                _ref_to_json(
                    ref,
                    allow_v3_kinds=allow_v3_kinds,
                    path=f"{path}.object_refs[{idx}]",
                )
                for idx, ref in enumerate(fact.object_refs)
            ],
        }
    if isinstance(fact, CompletionEvent):
        return {
            "kind": "completion",
            "execution_id": fact.execution_id,
            "operation_id": fact.operation_id,
            "phase": fact.phase.value,
            "timestamp_ps": fact.timestamp_ps,
            "resource": _resource_to_json(fact.resource, path=f"{path}.resource"),
            "completed_bytes": fact.completed_bytes,
            "subject_object_id": fact.subject_object_id,
        }
    if isinstance(
        fact,
        (
            StructuralWqeRecord,
            StructuralWqeLifecycleRecord,
            StructuralRxMatchRecord,
        ),
    ):
        _fail(path, "structural WQE facts require simllm-request-bookkeeping-v3")
    _fail(path, f"unsupported fact {type(fact).__name__}")


def _object_fact_from_json(
    obj: Mapping[str, Any],
    path: str,
    *,
    allow_v3_kinds: bool = False,
) -> CreatedObjectRecord:
    _fields(
        obj,
        path,
        required={
            "kind",
            "ref",
            "owner",
            "created_at_ps",
            "scope",
            "native_id",
            "parent_refs",
            "metadata",
        },
    )
    return CreatedObjectRecord(
        ref=_ref_from_json(obj["ref"], f"{path}.ref", allow_v3_kinds=allow_v3_kinds),
        owner=_enum_value(ObjectOwner, obj["owner"], f"{path}.owner"),
        created_at_ps=_integer(
            obj["created_at_ps"], f"{path}.created_at_ps", nonnegative=True
        ),
        scope=_scope_from_json(obj["scope"], f"{path}.scope"),
        native_id=_optional_string(obj["native_id"], f"{path}.native_id"),
        parent_refs=_refs_from_json(
            obj["parent_refs"], f"{path}.parent_refs", allow_v3_kinds=allow_v3_kinds
        ),
        metadata=_metadata_from_json(obj["metadata"], f"{path}.metadata"),
    )


def _stage_fact_from_json(
    obj: Mapping[str, Any],
    path: str,
    *,
    allow_v3_kinds: bool = False,
) -> StageRecord:
    _fields(
        obj,
        path,
        required={"kind", "stage", "phase", "timestamp_ps", "scope", "object_refs"},
    )
    return StageRecord(
        stage=_enum_value(ProcessingStage, obj["stage"], f"{path}.stage"),
        phase=_enum_value(StagePhase, obj["phase"], f"{path}.phase"),
        timestamp_ps=_integer(
            obj["timestamp_ps"], f"{path}.timestamp_ps", nonnegative=True
        ),
        scope=_scope_from_json(obj["scope"], f"{path}.scope"),
        object_refs=_refs_from_json(
            obj["object_refs"], f"{path}.object_refs", allow_v3_kinds=allow_v3_kinds
        ),
    )


def _completion_fact_from_json(obj: Mapping[str, Any], path: str) -> CompletionEvent:
    _fields(
        obj,
        path,
        required={
            "kind",
            "execution_id",
            "operation_id",
            "phase",
            "timestamp_ps",
            "resource",
            "completed_bytes",
            "subject_object_id",
        },
    )
    return CompletionEvent(
        execution_id=_string(obj["execution_id"], f"{path}.execution_id"),
        operation_id=_string(obj["operation_id"], f"{path}.operation_id"),
        phase=_enum_value(EventPhase, obj["phase"], f"{path}.phase"),
        timestamp_ps=_integer(
            obj["timestamp_ps"], f"{path}.timestamp_ps", nonnegative=True
        ),
        resource=_resource_from_json(obj["resource"], f"{path}.resource"),
        completed_bytes=_optional_integer(
            obj["completed_bytes"], f"{path}.completed_bytes", nonnegative=True
        ),
        subject_object_id=_optional_string(
            obj["subject_object_id"], f"{path}.subject_object_id"
        ),
    )


def _fact_from_json(value: Any, path: str) -> CreatedObjectRecord | StageRecord | CompletionEvent:
    obj = _object(value, path)
    if "kind" not in obj:
        _fail(path, "missing fields ['kind']")
    kind = _string(obj["kind"], f"{path}.kind")
    if kind == "object":
        return _object_fact_from_json(obj, path)
    if kind == "stage":
        return _stage_fact_from_json(obj, path)
    if kind == "completion":
        return _completion_fact_from_json(obj, path)
    _fail(f"{path}.kind", "unknown entry kind; expected one of ['object', 'stage', 'completion']")


def bookkeeping_ledger_to_json(ledger: BookkeepingLedger) -> dict[str, Any]:
    """Return a validated JSON-compatible bookkeeping ledger."""

    validate_bookkeeping_ledger(ledger)
    return {
        "schema": BOOKKEEPING_SCHEMA,
        "entries": [
            {"sequence": entry.sequence, "fact": _fact_to_json(entry.fact)}
            for entry in ledger.entries
        ],
    }


def bookkeeping_ledger_from_json(value: Any) -> BookkeepingLedger:
    """Parse a strict schema-first JSON bookkeeping ledger."""

    obj = _object(value, "ledger")
    _fields(obj, "ledger", required={"schema", "entries"})
    schema = _string(obj["schema"], "ledger.schema")
    if schema != BOOKKEEPING_SCHEMA:
        _fail("ledger.schema", f"expected {BOOKKEEPING_SCHEMA!r}, got {schema!r}")
    entries: list[BookkeepingEntry] = []
    for index, value_entry in enumerate(_array(obj["entries"], "ledger.entries")):
        path = f"ledger.entries[{index}]"
        entry = _object(value_entry, path)
        _fields(entry, path, required={"sequence", "fact"})
        entries.append(
            BookkeepingEntry(
                sequence=_integer(entry["sequence"], f"{path}.sequence", nonnegative=True),
                fact=_fact_from_json(entry["fact"], f"{path}.fact"),
            )
        )
    ledger = BookkeepingLedger(tuple(entries))
    validate_bookkeeping_ledger(ledger)
    return ledger


def _fact_v2_to_json(
    fact: BookkeepingFact,
    *,
    registries: Mapping[str, RegisteredDeviceRegistryView],
    path: str,
) -> dict[str, Any]:
    if isinstance(fact, (CreatedObjectRecord, StageRecord)):
        return _fact_to_json(fact, allow_v3_kinds=False, path=path)
    if isinstance(fact, CompletionEvent):
        return {
            "kind": "completion",
            "execution_id": fact.execution_id,
            "operation_id": fact.operation_id,
            "phase": fact.phase.value,
            "timestamp_ps": fact.timestamp_ps,
            "resource": resource_reference_v2_to_json(
                fact.resource,
                registries=registries,
                path=f"{path}.resource",
            ),
            "completed_bytes": fact.completed_bytes,
            "subject_object_id": fact.subject_object_id,
        }
    if isinstance(
        fact,
        (
            StructuralWqeRecord,
            StructuralWqeLifecycleRecord,
            StructuralRxMatchRecord,
        ),
    ):
        _fail(path, "structural WQE facts require simllm-request-bookkeeping-v3")
    _fail(path, f"unsupported fact {type(fact).__name__}")


def _completion_fact_v2_from_json(
    obj: Mapping[str, Any],
    path: str,
    *,
    registries: Mapping[str, RegisteredDeviceRegistryView],
) -> CompletionEvent:
    _fields(
        obj,
        path,
        required={
            "kind",
            "execution_id",
            "operation_id",
            "phase",
            "timestamp_ps",
            "resource",
            "completed_bytes",
            "subject_object_id",
        },
    )
    return CompletionEvent(
        execution_id=_string(obj["execution_id"], f"{path}.execution_id"),
        operation_id=_string(obj["operation_id"], f"{path}.operation_id"),
        phase=_enum_value(EventPhase, obj["phase"], f"{path}.phase"),
        timestamp_ps=_integer(
            obj["timestamp_ps"], f"{path}.timestamp_ps", nonnegative=True
        ),
        resource=resource_reference_v2_from_json(
            obj["resource"],
            registries=registries,
            path=f"{path}.resource",
        ),
        completed_bytes=_optional_integer(
            obj["completed_bytes"], f"{path}.completed_bytes", nonnegative=True
        ),
        subject_object_id=_optional_string(
            obj["subject_object_id"], f"{path}.subject_object_id"
        ),
    )


def _fact_v2_from_json(
    value: Any,
    path: str,
    *,
    registries: Mapping[str, RegisteredDeviceRegistryView],
) -> CreatedObjectRecord | StageRecord | CompletionEvent:
    obj = _object(value, path)
    if "kind" not in obj:
        _fail(path, "missing fields ['kind']")
    kind = _string(obj["kind"], f"{path}.kind")
    if kind == "object":
        return _object_fact_from_json(obj, path)
    if kind == "stage":
        return _stage_fact_from_json(obj, path)
    if kind == "completion":
        return _completion_fact_v2_from_json(obj, path, registries=registries)
    _fail(
        f"{path}.kind",
        "unknown entry kind; expected one of ['object', 'stage', 'completion']",
    )


def bookkeeping_ledger_v2_to_json(
    ledger: BookkeepingLedger,
    *,
    registries: Mapping[str, Any] | Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Return a validated JSON-compatible v2 bookkeeping ledger."""

    catalog = normalize_registered_device_registries(registries)
    validate_bookkeeping_ledger(ledger)
    for index, entry in enumerate(ledger.entries):
        if isinstance(entry.fact, CompletionEvent) and isinstance(
            entry.fact.resource, RegisteredDeviceResourceRef
        ):
            resource_reference_v2_to_json(
                entry.fact.resource,
                registries=catalog,
                path=f"ledger.entries[{index}].fact.resource",
            )
    return {
        "schema": BOOKKEEPING_V2_SCHEMA,
        "entries": [
            {
                "sequence": entry.sequence,
                "fact": _fact_v2_to_json(
                    entry.fact,
                    registries=catalog,
                    path=f"ledger.entries[{index}].fact",
                ),
            }
            for index, entry in enumerate(ledger.entries)
        ],
    }


def bookkeeping_ledger_v2_from_json(
    value: Any,
    *,
    registries: Mapping[str, Any] | Iterable[Any] | None = None,
) -> BookkeepingLedger:
    """Parse a strict schema-first v2 JSON bookkeeping ledger."""

    catalog = normalize_registered_device_registries(registries)
    obj = _object(value, "ledger")
    _fields(obj, "ledger", required={"schema", "entries"})
    schema = _string(obj["schema"], "ledger.schema")
    if schema != BOOKKEEPING_V2_SCHEMA:
        _fail("ledger.schema", f"expected {BOOKKEEPING_V2_SCHEMA!r}, got {schema!r}")
    entries: list[BookkeepingEntry] = []
    for index, value_entry in enumerate(_array(obj["entries"], "ledger.entries")):
        path = f"ledger.entries[{index}]"
        entry = _object(value_entry, path)
        _fields(entry, path, required={"sequence", "fact"})
        entries.append(
            BookkeepingEntry(
                sequence=_integer(
                    entry["sequence"], f"{path}.sequence", nonnegative=True
                ),
                fact=_fact_v2_from_json(
                    entry["fact"],
                    f"{path}.fact",
                    registries=catalog,
                ),
            )
        )
    ledger = BookkeepingLedger(tuple(entries))
    validate_bookkeeping_ledger(ledger)
    return ledger


def _structural_key_to_json(key: StructuralWqeKey) -> dict[str, Any]:
    return {
        "session_id": key.session_id,
        "endpoint": key.endpoint,
        "wq_kind": key.wq_kind.value,
        "wq_id": key.wq_id,
        "post_sequence": key.post_sequence,
    }


def _structural_key_from_json(value: Any, path: str) -> StructuralWqeKey:
    obj = _object(value, path)
    _fields(
        obj,
        path,
        required={"session_id", "endpoint", "wq_kind", "wq_id", "post_sequence"},
    )
    wq_id = _integer(obj["wq_id"], f"{path}.wq_id", nonnegative=True)
    if wq_id < 1:
        _fail(f"{path}.wq_id", "must be >= 1")
    post_sequence = _integer(
        obj["post_sequence"], f"{path}.post_sequence", nonnegative=True
    )
    if post_sequence < 1:
        _fail(f"{path}.post_sequence", "must be >= 1")
    return StructuralWqeKey(
        session_id=_string(obj["session_id"], f"{path}.session_id"),
        endpoint=_integer(obj["endpoint"], f"{path}.endpoint", nonnegative=True),
        wq_kind=_enum_value(StructuralWqKind, obj["wq_kind"], f"{path}.wq_kind"),
        wq_id=wq_id,
        post_sequence=post_sequence,
    )


def _optional_structural_key_from_json(
    value: Any, path: str
) -> StructuralWqeKey | None:
    if value is None:
        return None
    return _structural_key_from_json(value, path)


def _aliases_to_json(aliases: StructuralWqeAliases) -> dict[str, Any]:
    return {
        "wr_id": aliases.wr_id,
        "goal_flow_id": aliases.goal_flow_id,
        "native_wqe_id": aliases.native_wqe_id,
        "backend_tokens": list(aliases.backend_tokens),
    }


def _aliases_from_json(value: Any, path: str) -> StructuralWqeAliases:
    obj = _object(value, path)
    _fields(
        obj,
        path,
        required={"wr_id", "goal_flow_id", "native_wqe_id", "backend_tokens"},
    )
    native_wqe_id = _optional_integer(
        obj["native_wqe_id"], f"{path}.native_wqe_id", nonnegative=True
    )
    if native_wqe_id is not None and native_wqe_id < 1:
        _fail(f"{path}.native_wqe_id", "must be >= 1")
    tokens = tuple(
        _string(item, f"{path}.backend_tokens[{idx}]")
        for idx, item in enumerate(_array(obj["backend_tokens"], f"{path}.backend_tokens"))
    )
    if len(tokens) != len(set(tokens)):
        _fail(f"{path}.backend_tokens", "contains duplicate values")
    return StructuralWqeAliases(
        wr_id=_optional_integer(obj["wr_id"], f"{path}.wr_id", nonnegative=True),
        goal_flow_id=_optional_integer(
            obj["goal_flow_id"], f"{path}.goal_flow_id", nonnegative=True
        ),
        native_wqe_id=native_wqe_id,
        backend_tokens=tokens,
    )


def _optional_ref_from_json(
    value: Any,
    path: str,
    *,
    allow_v3_kinds: bool,
) -> CreatedObjectRef | None:
    if value is None:
        return None
    return _ref_from_json(value, path, allow_v3_kinds=allow_v3_kinds)


def _boolean_field(value: Any, path: str) -> bool:
    if type(value) is not bool:
        _fail(path, "expected boolean")
    return value


def _wqe_fact_to_json(fact: StructuralWqeRecord, path: str) -> dict[str, Any]:
    return {
        "kind": "wqe",
        "ref": _ref_to_json(fact.ref, allow_v3_kinds=True, path=f"{path}.ref"),
        "key": _structural_key_to_json(fact.key),
        "owner": fact.owner.value,
        "posted_at_ps": fact.posted_at_ps,
        "opcode": fact.opcode.value,
        "signaled": fact.signaled,
        "payload_bytes": fact.payload_bytes,
        "work_queue_ref": _ref_to_json(
            fact.work_queue_ref, allow_v3_kinds=True, path=f"{path}.work_queue_ref"
        ),
        "completion_queue_ref": _ref_to_json(
            fact.completion_queue_ref,
            allow_v3_kinds=True,
            path=f"{path}.completion_queue_ref",
        ),
        "transport_ref": (
            _ref_to_json(
                fact.transport_ref,
                allow_v3_kinds=True,
                path=f"{path}.transport_ref",
            )
            if fact.transport_ref is not None
            else None
        ),
        "transport_kind": fact.transport_kind,
        "destination_endpoint": fact.destination_endpoint,
        "qpn": fact.qpn,
        "aliases": _aliases_to_json(fact.aliases),
        "scope": _scope_to_json(fact.scope),
        "causal_parent_refs": [
            _ref_to_json(
                ref,
                allow_v3_kinds=True,
                path=f"{path}.causal_parent_refs[{idx}]",
            )
            for idx, ref in enumerate(fact.causal_parent_refs)
        ],
        "metadata": _metadata_to_json(fact.metadata),
    }


def _wqe_fact_from_json(obj: Mapping[str, Any], path: str) -> StructuralWqeRecord:
    _fields(
        obj,
        path,
        required={
            "kind",
            "ref",
            "key",
            "owner",
            "posted_at_ps",
            "opcode",
            "signaled",
            "payload_bytes",
            "work_queue_ref",
            "completion_queue_ref",
            "transport_ref",
            "transport_kind",
            "destination_endpoint",
            "qpn",
            "aliases",
            "scope",
            "causal_parent_refs",
            "metadata",
        },
    )
    qpn = _optional_integer(obj["qpn"], f"{path}.qpn", nonnegative=True)
    if qpn is not None and qpn < 1:
        _fail(f"{path}.qpn", "must be >= 1")
    return StructuralWqeRecord(
        ref=_ref_from_json(obj["ref"], f"{path}.ref", allow_v3_kinds=True),
        key=_structural_key_from_json(obj["key"], f"{path}.key"),
        owner=_enum_value(ObjectOwner, obj["owner"], f"{path}.owner"),
        posted_at_ps=_integer(
            obj["posted_at_ps"], f"{path}.posted_at_ps", nonnegative=True
        ),
        opcode=_enum_value(StructuralWqeOpcode, obj["opcode"], f"{path}.opcode"),
        signaled=_boolean_field(obj["signaled"], f"{path}.signaled"),
        payload_bytes=_integer(
            obj["payload_bytes"], f"{path}.payload_bytes", nonnegative=True
        ),
        work_queue_ref=_ref_from_json(
            obj["work_queue_ref"], f"{path}.work_queue_ref", allow_v3_kinds=True
        ),
        completion_queue_ref=_ref_from_json(
            obj["completion_queue_ref"],
            f"{path}.completion_queue_ref",
            allow_v3_kinds=True,
        ),
        transport_ref=_optional_ref_from_json(
            obj["transport_ref"], f"{path}.transport_ref", allow_v3_kinds=True
        ),
        transport_kind=_string(obj["transport_kind"], f"{path}.transport_kind"),
        destination_endpoint=_optional_integer(
            obj["destination_endpoint"],
            f"{path}.destination_endpoint",
            nonnegative=True,
        ),
        qpn=qpn,
        aliases=_aliases_from_json(obj["aliases"], f"{path}.aliases"),
        scope=_scope_from_json(obj["scope"], f"{path}.scope"),
        causal_parent_refs=_refs_from_json(
            obj["causal_parent_refs"],
            f"{path}.causal_parent_refs",
            allow_v3_kinds=True,
        ),
        metadata=_metadata_from_json(obj["metadata"], f"{path}.metadata"),
    )


def _wqe_event_to_json(
    fact: StructuralWqeLifecycleRecord, path: str
) -> dict[str, Any]:
    return {
        "kind": "wqe-event",
        "key": _structural_key_to_json(fact.key),
        "event_kind": fact.event_kind.value,
        "timestamp_ps": fact.timestamp_ps,
        "completion_status": (
            fact.completion_status.value
            if fact.completion_status is not None
            else None
        ),
        "reclaim_reason": (
            fact.reclaim_reason.value if fact.reclaim_reason is not None else None
        ),
        "reclaimed_by_key": (
            _structural_key_to_json(fact.reclaimed_by_key)
            if fact.reclaimed_by_key is not None
            else None
        ),
        "completion_queue_ref": (
            _ref_to_json(
                fact.completion_queue_ref,
                allow_v3_kinds=True,
                path=f"{path}.completion_queue_ref",
            )
            if fact.completion_queue_ref is not None
            else None
        ),
        "cqe_sequence": fact.cqe_sequence,
        "cq_producer_index": fact.cq_producer_index,
        "cq_consume_sequence": fact.cq_consume_sequence,
        "completed_bytes": fact.completed_bytes,
    }


def _wqe_event_from_json(
    obj: Mapping[str, Any], path: str
) -> StructuralWqeLifecycleRecord:
    _fields(
        obj,
        path,
        required={
            "kind",
            "key",
            "event_kind",
            "timestamp_ps",
            "completion_status",
            "reclaim_reason",
            "reclaimed_by_key",
            "completion_queue_ref",
            "cqe_sequence",
            "cq_producer_index",
            "cq_consume_sequence",
            "completed_bytes",
        },
    )
    status_raw = obj["completion_status"]
    completion_status = (
        _enum_value(
            StructuralCompletionStatus,
            status_raw,
            f"{path}.completion_status",
        )
        if status_raw is not None
        else None
    )
    reason_raw = obj["reclaim_reason"]
    reclaim_reason = (
        _enum_value(SqReclaimReason, reason_raw, f"{path}.reclaim_reason")
        if reason_raw is not None
        else None
    )
    cqe_seq = _optional_integer(
        obj["cqe_sequence"], f"{path}.cqe_sequence", nonnegative=True
    )
    if cqe_seq is not None and cqe_seq < 1:
        _fail(f"{path}.cqe_sequence", "must be >= 1")
    consume_seq = _optional_integer(
        obj["cq_consume_sequence"], f"{path}.cq_consume_sequence", nonnegative=True
    )
    if consume_seq is not None and consume_seq < 1:
        _fail(f"{path}.cq_consume_sequence", "must be >= 1")
    return StructuralWqeLifecycleRecord(
        key=_structural_key_from_json(obj["key"], f"{path}.key"),
        event_kind=_enum_value(
            StructuralWqeEventKind, obj["event_kind"], f"{path}.event_kind"
        ),
        timestamp_ps=_integer(
            obj["timestamp_ps"], f"{path}.timestamp_ps", nonnegative=True
        ),
        completion_status=completion_status,
        reclaim_reason=reclaim_reason,
        reclaimed_by_key=_optional_structural_key_from_json(
            obj["reclaimed_by_key"], f"{path}.reclaimed_by_key"
        ),
        completion_queue_ref=_optional_ref_from_json(
            obj["completion_queue_ref"],
            f"{path}.completion_queue_ref",
            allow_v3_kinds=True,
        ),
        cqe_sequence=cqe_seq,
        cq_producer_index=_optional_integer(
            obj["cq_producer_index"], f"{path}.cq_producer_index", nonnegative=True
        ),
        cq_consume_sequence=consume_seq,
        completed_bytes=_optional_integer(
            obj["completed_bytes"], f"{path}.completed_bytes", nonnegative=True
        ),
    )


def _rx_match_to_json(fact: StructuralRxMatchRecord) -> dict[str, Any]:
    return {
        "kind": "wqe-rx-match",
        "send_key": _structural_key_to_json(fact.send_key),
        "receive_key": _structural_key_to_json(fact.receive_key),
        "matched_at_ps": fact.matched_at_ps,
        "matched_qpn": fact.matched_qpn,
        "matched_bytes": fact.matched_bytes,
    }


def _rx_match_from_json(
    obj: Mapping[str, Any], path: str
) -> StructuralRxMatchRecord:
    _fields(
        obj,
        path,
        required={
            "kind",
            "send_key",
            "receive_key",
            "matched_at_ps",
            "matched_qpn",
            "matched_bytes",
        },
    )
    matched_qpn = _optional_integer(
        obj["matched_qpn"], f"{path}.matched_qpn", nonnegative=True
    )
    if matched_qpn is not None and matched_qpn < 1:
        _fail(f"{path}.matched_qpn", "must be >= 1")
    return StructuralRxMatchRecord(
        send_key=_structural_key_from_json(obj["send_key"], f"{path}.send_key"),
        receive_key=_structural_key_from_json(
            obj["receive_key"], f"{path}.receive_key"
        ),
        matched_at_ps=_integer(
            obj["matched_at_ps"], f"{path}.matched_at_ps", nonnegative=True
        ),
        matched_qpn=matched_qpn,
        matched_bytes=_optional_integer(
            obj["matched_bytes"], f"{path}.matched_bytes", nonnegative=True
        ),
    )


def _fact_v3_to_json(
    fact: BookkeepingFact,
    *,
    registries: Mapping[str, RegisteredDeviceRegistryView],
    path: str,
) -> dict[str, Any]:
    if isinstance(fact, (CreatedObjectRecord, StageRecord)):
        return _fact_to_json(fact, allow_v3_kinds=True, path=path)
    if isinstance(fact, CompletionEvent):
        return {
            "kind": "completion",
            "execution_id": fact.execution_id,
            "operation_id": fact.operation_id,
            "phase": fact.phase.value,
            "timestamp_ps": fact.timestamp_ps,
            "resource": resource_reference_v2_to_json(
                fact.resource,
                registries=registries,
                path=f"{path}.resource",
            ),
            "completed_bytes": fact.completed_bytes,
            "subject_object_id": fact.subject_object_id,
        }
    if isinstance(fact, StructuralWqeRecord):
        return _wqe_fact_to_json(fact, path)
    if isinstance(fact, StructuralWqeLifecycleRecord):
        return _wqe_event_to_json(fact, path)
    if isinstance(fact, StructuralRxMatchRecord):
        return _rx_match_to_json(fact)
    _fail(path, f"unsupported fact {type(fact).__name__}")


def _fact_v3_from_json(
    value: Any,
    path: str,
    *,
    registries: Mapping[str, RegisteredDeviceRegistryView],
) -> BookkeepingFact:
    obj = _object(value, path)
    if "kind" not in obj:
        _fail(path, "missing fields ['kind']")
    kind = _string(obj["kind"], f"{path}.kind")
    if kind == "object":
        return _object_fact_from_json(obj, path, allow_v3_kinds=True)
    if kind == "stage":
        return _stage_fact_from_json(obj, path, allow_v3_kinds=True)
    if kind == "completion":
        return _completion_fact_v2_from_json(obj, path, registries=registries)
    if kind == "wqe":
        return _wqe_fact_from_json(obj, path)
    if kind == "wqe-event":
        return _wqe_event_from_json(obj, path)
    if kind == "wqe-rx-match":
        return _rx_match_from_json(obj, path)
    _fail(
        f"{path}.kind",
        "unknown entry kind; expected one of "
        "['object', 'stage', 'completion', 'wqe', 'wqe-event', 'wqe-rx-match']",
    )


def bookkeeping_ledger_v3_to_json(
    ledger: BookkeepingLedger,
    *,
    registries: Mapping[str, Any] | Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Return a validated JSON-compatible v3 structural bookkeeping ledger."""

    catalog = normalize_registered_device_registries(registries)
    validate_bookkeeping_ledger(ledger)
    for index, entry in enumerate(ledger.entries):
        if isinstance(entry.fact, CompletionEvent) and isinstance(
            entry.fact.resource, RegisteredDeviceResourceRef
        ):
            resource_reference_v2_to_json(
                entry.fact.resource,
                registries=catalog,
                path=f"ledger.entries[{index}].fact.resource",
            )
    return {
        "schema": BOOKKEEPING_V3_SCHEMA,
        "entries": [
            {
                "sequence": entry.sequence,
                "fact": _fact_v3_to_json(
                    entry.fact,
                    registries=catalog,
                    path=f"ledger.entries[{index}].fact",
                ),
            }
            for index, entry in enumerate(ledger.entries)
        ],
    }


def bookkeeping_ledger_v3_from_json(
    value: Any,
    *,
    registries: Mapping[str, Any] | Iterable[Any] | None = None,
) -> BookkeepingLedger:
    """Parse a strict schema-first v3 structural JSON bookkeeping ledger."""

    catalog = normalize_registered_device_registries(registries)
    obj = _object(value, "ledger")
    _fields(obj, "ledger", required={"schema", "entries"})
    schema = _string(obj["schema"], "ledger.schema")
    if schema != BOOKKEEPING_V3_SCHEMA:
        _fail("ledger.schema", f"expected {BOOKKEEPING_V3_SCHEMA!r}, got {schema!r}")
    entries: list[BookkeepingEntry] = []
    for index, value_entry in enumerate(_array(obj["entries"], "ledger.entries")):
        path = f"ledger.entries[{index}]"
        entry = _object(value_entry, path)
        _fields(entry, path, required={"sequence", "fact"})
        entries.append(
            BookkeepingEntry(
                sequence=_integer(
                    entry["sequence"], f"{path}.sequence", nonnegative=True
                ),
                fact=_fact_v3_from_json(
                    entry["fact"],
                    f"{path}.fact",
                    registries=catalog,
                ),
            )
        )
    ledger = BookkeepingLedger(tuple(entries))
    validate_bookkeeping_ledger(ledger)
    return ledger
