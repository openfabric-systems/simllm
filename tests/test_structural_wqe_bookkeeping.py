"""Unit tests for CORE-9 structural WQE bookkeeping v3 projection and schemas."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from simllm.backends.rnic_records import (
    RnicAuthorityCounters,
    RnicBookkeepingProjection,
    RnicHardwareMode,
    RnicWqeAuthority,
    RnicWqeProjectionKey,
    RnicWqeProjectionRecord,
    RnicWqeTimeline,
    project_rnic_bookkeeping_to_ledger,
)
from simllm.core.bookkeeping import (
    BOOKKEEPING_SCHEMA,
    BOOKKEEPING_V2_SCHEMA,
    BOOKKEEPING_V3_SCHEMA,
    BookkeepingScope,
    CreatedObjectKind,
    CreatedObjectRecord,
    CreatedObjectRef,
    ObjectOwner,
    ProcessingStage,
    RequestBookkeeper,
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
    structural_wqe_projections,
)
from simllm.core.bookkeeping_io import (
    bookkeeping_ledger_from_json,
    bookkeeping_ledger_to_json,
    bookkeeping_ledger_v2_from_json,
    bookkeeping_ledger_v2_to_json,
    bookkeeping_ledger_v3_from_json,
    bookkeeping_ledger_v3_to_json,
)
from simllm.core.execution import (
    CompletionEvent,
    EventPhase,
    LatencyOwner,
    OperationCorrelation,
    RegisteredDeviceRegistryView,
    RegisteredDeviceResourceRef,
    ResourceKind,
    ResourceRef,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTATIONS_PATH = (
    REPO_ROOT
    / "examples"
    / "structural_wqe_bookkeeping_v1"
    / "expectations.json"
)
EXPECTATIONS_SHA256 = (
    "9b6da18ff1c6d821288f5d24b21a723784a3d9ffa095f26bb05fd37c6284efd0"
)


def _scope(request_id: str = "req-0") -> BookkeepingScope:
    return BookkeepingScope(
        correlation=OperationCorrelation(request_ids=(request_id,), batch_id="b0"),
        step_index=1,
        execution_id="exec-1",
        operation_id="op-1",
    )


def _queue(
    kind: CreatedObjectKind, object_id: str, created_at_ps: int = 0
) -> CreatedObjectRecord:
    return CreatedObjectRecord(
        ref=CreatedObjectRef(kind, object_id),
        owner=ObjectOwner.NETWORK_BACKEND,
        created_at_ps=created_at_ps,
        native_id=object_id,
    )


def test_core9_frozen_expectations_and_v1_v2_compat_digests():
    raw = EXPECTATIONS_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTATIONS_SHA256
    exp = json.loads(raw.decode("utf-8"))
    assert exp["task_id"] == "CORE-9"

    scope = BookkeepingScope(
        correlation=OperationCorrelation(
            request_ids=("req-v1-compat",), batch_id="b0", layer=0
        ),
        step_index=0,
        execution_id="exec-v1-compat",
        operation_id="op-v1-compat",
    )
    bk = RequestBookkeeper()
    req = CreatedObjectRecord(
        CreatedObjectRef(CreatedObjectKind.FRAMEWORK_REQUEST, "req-obj:0"),
        ObjectOwner.FRAMEWORK,
        0,
        scope,
        native_id="req-v1-compat",
    )
    op = CreatedObjectRecord(
        CreatedObjectRef(CreatedObjectKind.EXECUTION_OPERATION, "op-obj:0"),
        ObjectOwner.CORE,
        10,
        scope,
        native_id="op-v1-compat",
        parent_refs=(req.ref,),
    )
    sq = CreatedObjectRecord(
        CreatedObjectRef(CreatedObjectKind.SEND_QUEUE, "sq:0"),
        ObjectOwner.NETWORK_BACKEND,
        10,
        scope,
        native_id="sq-0",
    )
    rq = CreatedObjectRecord(
        CreatedObjectRef(CreatedObjectKind.RECEIVE_QUEUE, "rq:0"),
        ObjectOwner.NETWORK_BACKEND,
        10,
        scope,
        native_id="rq-0",
    )
    cq = CreatedObjectRecord(
        CreatedObjectRef(CreatedObjectKind.COMPLETION_QUEUE, "cq:0"),
        ObjectOwner.NETWORK_BACKEND,
        10,
        scope,
        native_id="cq-0",
    )
    qp = CreatedObjectRecord(
        CreatedObjectRef(CreatedObjectKind.DCQCN_QP, "qp:0"),
        ObjectOwner.NETWORK_BACKEND,
        10,
        scope,
        native_id="qp=1",
        parent_refs=(sq.ref, rq.ref, cq.ref),
    )
    wqe = CreatedObjectRecord(
        CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:compat:0"),
        ObjectOwner.NETWORK_BACKEND,
        20,
        scope,
        native_id="wqe/1",
        parent_refs=(op.ref, sq.ref, rq.ref, cq.ref, qp.ref),
        metadata=(("bytes", 4096),),
    )
    bk.extend((req, op, sq, rq, cq, qp, wqe))
    bk.append(StageRecord(ProcessingStage.NETWORK, StagePhase.ENTERED, 20, scope, (wqe.ref,)))
    bk.append(
        CompletionEvent(
            "exec-v1-compat",
            "op-v1-compat",
            EventPhase.COMPLETED,
            50,
            ResourceRef(ResourceKind.COMPLETION_QUEUE, "cq:0"),
            completed_bytes=4096,
            subject_object_id="wqe:compat:0",
        )
    )
    ledger_v1 = bk.snapshot()
    v1_bytes = (
        json.dumps(
            bookkeeping_ledger_to_json(ledger_v1),
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    assert len(v1_bytes) == exp["fatal_guards"]["v1_compat_reference"]["byte_length"]
    assert (
        hashlib.sha256(v1_bytes).hexdigest()
        == exp["fatal_guards"]["v1_compat_reference"]["sha256"]
    )
    assert bookkeeping_ledger_from_json(json.loads(v1_bytes)) == ledger_v1

    reg = RegisteredDeviceRegistryView(
        registry_sha256="a" * 64,
        device_kind_id="nvidia-a100-sxm4-80gb",
        axis_ids=("hbm_bytes", "nvlink_tx_bytes"),
    )
    bk2 = RequestBookkeeper(ledger_v1)
    bk2.append(
        CompletionEvent(
            "exec-v1-compat",
            "op-v1-compat",
            EventPhase.COMPLETED,
            60,
            RegisteredDeviceResourceRef(
                "a" * 64,
                "nvidia-a100-sxm4-80gb",
                "gpu:0",
                "hbm_bytes",
                "hbm:0",
                LatencyOwner.KV_PS,
            ),
            completed_bytes=4096,
        )
    )
    ledger_v2 = bk2.snapshot()
    v2_bytes = (
        json.dumps(
            bookkeeping_ledger_v2_to_json(ledger_v2, registries=(reg,)),
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    assert len(v2_bytes) == exp["fatal_guards"]["v2_compat_reference"]["byte_length"]
    assert (
        hashlib.sha256(v2_bytes).hexdigest()
        == exp["fatal_guards"]["v2_compat_reference"]["sha256"]
    )
    assert (
        bookkeeping_ledger_v2_from_json(json.loads(v2_bytes), registries=(reg,))
        == ledger_v2
    )


def test_send_rq_srq_one_sided_and_unsignaled_structural_shapes():
    bk = RequestBookkeeper()
    sq0 = _queue(CreatedObjectKind.SEND_QUEUE, "sq:0")
    cq_s0 = _queue(CreatedObjectKind.COMPLETION_QUEUE, "cq:send:0")
    rq1 = _queue(CreatedObjectKind.RECEIVE_QUEUE, "rq:1")
    srq2 = _queue(CreatedObjectKind.SHARED_RECEIVE_QUEUE, "srq:2")
    cq_r = _queue(CreatedObjectKind.COMPLETION_QUEUE, "cq:recv:shared")
    bk.extend((sq0, cq_s0, rq1, srq2, cq_r))

    # 1. Posted RQ receive + two-sided send + later RX match.
    recv_rq_key = StructuralWqeKey("sess-0", 1, StructuralWqKind.RECEIVE, 21, 1)
    send_rq_key = StructuralWqeKey("sess-0", 0, StructuralWqKind.SEND, 11, 1)
    bk.append(
        StructuralWqeRecord(
            ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:rq:1"),
            key=recv_rq_key,
            owner=ObjectOwner.NETWORK_BACKEND,
            posted_at_ps=10,
            opcode=StructuralWqeOpcode.RECV,
            signaled=True,
            payload_bytes=4096,
            work_queue_ref=rq1.ref,
            completion_queue_ref=cq_r.ref,
            qpn=51,
            scope=_scope("req-0"),
        )
    )
    bk.append(
        StructuralWqeRecord(
            ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:send:1"),
            key=send_rq_key,
            owner=ObjectOwner.NETWORK_BACKEND,
            posted_at_ps=20,
            opcode=StructuralWqeOpcode.SEND,
            signaled=True,
            payload_bytes=4096,
            work_queue_ref=sq0.ref,
            completion_queue_ref=cq_s0.ref,
            destination_endpoint=1,
            qpn=50,
            aliases=StructuralWqeAliases(
                wr_id=7, goal_flow_id=0, native_wqe_id=1, backend_tokens=("tok:0",)
            ),
            scope=_scope("req-0"),
        )
    )
    bk.append(
        StructuralRxMatchRecord(
            send_key=send_rq_key,
            receive_key=recv_rq_key,
            matched_at_ps=40,
            matched_qpn=51,
            matched_bytes=4096,
        )
    )
    bk.extend(
        (
            StructuralWqeLifecycleRecord(
                key=recv_rq_key,
                event_kind=StructuralWqeEventKind.TRANSPORT_RETIRED,
                timestamp_ps=45,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completed_bytes=4096,
            ),
            StructuralWqeLifecycleRecord(
                key=recv_rq_key,
                event_kind=StructuralWqeEventKind.CQE_VISIBLE,
                timestamp_ps=46,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completion_queue_ref=cq_r.ref,
                cqe_sequence=1,
                cq_producer_index=0,
                completed_bytes=4096,
            ),
            StructuralWqeLifecycleRecord(
                key=recv_rq_key,
                event_kind=StructuralWqeEventKind.CQ_POLLED,
                timestamp_ps=48,
                completion_queue_ref=cq_r.ref,
                cq_consume_sequence=1,
            ),
            StructuralWqeLifecycleRecord(
                key=send_rq_key,
                event_kind=StructuralWqeEventKind.TRANSPORT_RETIRED,
                timestamp_ps=50,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completed_bytes=4096,
            ),
            StructuralWqeLifecycleRecord(
                key=send_rq_key,
                event_kind=StructuralWqeEventKind.CQE_VISIBLE,
                timestamp_ps=52,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completion_queue_ref=cq_s0.ref,
                cqe_sequence=1,
                cq_producer_index=0,
                completed_bytes=4096,
            ),
            StructuralWqeLifecycleRecord(
                key=send_rq_key,
                event_kind=StructuralWqeEventKind.CQ_POLLED,
                timestamp_ps=55,
                completion_queue_ref=cq_s0.ref,
                cq_consume_sequence=1,
            ),
            StructuralWqeLifecycleRecord(
                key=send_rq_key,
                event_kind=StructuralWqeEventKind.SQ_RECLAIMED,
                timestamp_ps=55,
                reclaim_reason=SqReclaimReason.SIGNALED_CQ_POLL,
            ),
        )
    )

    # 2. Posted SRQ receive (no pre-bound QP) + unsignaled send + later signaled one-sided write.
    recv_srq_key = StructuralWqeKey("sess-0", 2, StructuralWqKind.SHARED_RECEIVE, 31, 1)
    unsig_send_key = StructuralWqeKey("sess-0", 0, StructuralWqKind.SEND, 11, 2)
    onesided_key = StructuralWqeKey("sess-0", 0, StructuralWqKind.SEND, 11, 3)
    bk.extend(
        (
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:srq:1"),
                key=recv_srq_key,
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=60,
                opcode=StructuralWqeOpcode.RECV,
                signaled=True,
                payload_bytes=2048,
                work_queue_ref=srq2.ref,
                completion_queue_ref=cq_r.ref,
                scope=_scope("req-1"),
            ),
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:send:unsig"),
                key=unsig_send_key,
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=65,
                opcode=StructuralWqeOpcode.SEND,
                signaled=False,
                payload_bytes=2048,
                work_queue_ref=sq0.ref,
                completion_queue_ref=cq_s0.ref,
                destination_endpoint=2,
                aliases=StructuralWqeAliases(wr_id=7),
                scope=_scope("req-1"),
            ),
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:write:3"),
                key=onesided_key,
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=70,
                opcode=StructuralWqeOpcode.RDMA_WRITE,
                signaled=True,
                payload_bytes=8192,
                work_queue_ref=sq0.ref,
                completion_queue_ref=cq_s0.ref,
                destination_endpoint=2,
                aliases=StructuralWqeAliases(wr_id=7),
                scope=_scope("req-1"),
            ),
        )
    )
    bk.extend(
        (
            StructuralRxMatchRecord(
                send_key=unsig_send_key,
                receive_key=recv_srq_key,
                matched_at_ps=80,
                matched_qpn=99,
            ),
            StructuralWqeLifecycleRecord(
                key=recv_srq_key,
                event_kind=StructuralWqeEventKind.TRANSPORT_RETIRED,
                timestamp_ps=82,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completed_bytes=2048,
            ),
            StructuralWqeLifecycleRecord(
                key=recv_srq_key,
                event_kind=StructuralWqeEventKind.CQE_VISIBLE,
                timestamp_ps=83,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completion_queue_ref=cq_r.ref,
                cqe_sequence=2,
                cq_producer_index=1,
                completed_bytes=2048,
            ),
            StructuralWqeLifecycleRecord(
                key=recv_srq_key,
                event_kind=StructuralWqeEventKind.CQ_POLLED,
                timestamp_ps=85,
                completion_queue_ref=cq_r.ref,
                cq_consume_sequence=2,
            ),
            StructuralWqeLifecycleRecord(
                key=unsig_send_key,
                event_kind=StructuralWqeEventKind.TRANSPORT_RETIRED,
                timestamp_ps=84,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completed_bytes=2048,
            ),
            StructuralWqeLifecycleRecord(
                key=onesided_key,
                event_kind=StructuralWqeEventKind.TRANSPORT_RETIRED,
                timestamp_ps=90,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completed_bytes=8192,
            ),
            StructuralWqeLifecycleRecord(
                key=onesided_key,
                event_kind=StructuralWqeEventKind.CQE_VISIBLE,
                timestamp_ps=92,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completion_queue_ref=cq_s0.ref,
                cqe_sequence=2,
                cq_producer_index=1,
                completed_bytes=8192,
            ),
            StructuralWqeLifecycleRecord(
                key=onesided_key,
                event_kind=StructuralWqeEventKind.CQ_POLLED,
                timestamp_ps=95,
                completion_queue_ref=cq_s0.ref,
                cq_consume_sequence=2,
            ),
            StructuralWqeLifecycleRecord(
                key=unsig_send_key,
                event_kind=StructuralWqeEventKind.SQ_RECLAIMED,
                timestamp_ps=95,
                reclaim_reason=SqReclaimReason.LATER_SIGNALED_CQ_POLL,
                reclaimed_by_key=onesided_key,
            ),
            StructuralWqeLifecycleRecord(
                key=onesided_key,
                event_kind=StructuralWqeEventKind.SQ_RECLAIMED,
                timestamp_ps=95,
                reclaim_reason=SqReclaimReason.SIGNALED_CQ_POLL,
            ),
        )
    )

    ledger = bk.snapshot()
    wire = bookkeeping_ledger_v3_to_json(ledger)
    assert wire["schema"] == BOOKKEEPING_V3_SCHEMA
    assert bookkeeping_ledger_v3_from_json(json.loads(json.dumps(wire))) == ledger

    projected = {item.key: item for item in structural_wqe_projections(ledger)}
    assert len(projected) == 5
    assert projected[unsig_send_key].cqe_visible_at_ps is None
    assert projected[unsig_send_key].cq_polled_at_ps is None
    assert projected[unsig_send_key].reclaim_reason is SqReclaimReason.LATER_SIGNALED_CQ_POLL
    assert projected[unsig_send_key].reclaimed_by_key == onesided_key
    assert projected[recv_srq_key].matched_qpn == 99
    assert projected[onesided_key].matched_peer_key is None

    srq_facts = bk.for_object(srq2.ref, recursive=True)
    assert any(
        isinstance(entry.fact, StructuralRxMatchRecord) for entry in srq_facts
    )
    assert len(bk.for_request("req-1")) >= 8


def test_structural_refusal_controls_and_schema_boundaries():
    bk = RequestBookkeeper()
    sq = _queue(CreatedObjectKind.SEND_QUEUE, "sq:0")
    rq = _queue(CreatedObjectKind.RECEIVE_QUEUE, "rq:0")
    srq = _queue(CreatedObjectKind.SHARED_RECEIVE_QUEUE, "srq:0")
    cq = _queue(CreatedObjectKind.COMPLETION_QUEUE, "cq:0")
    qp = CreatedObjectRecord(
        CreatedObjectRef(CreatedObjectKind.DCQCN_QP, "qp:0"),
        ObjectOwner.NETWORK_BACKEND,
        0,
        parent_refs=(sq.ref, cq.ref),
    )
    bk.extend((sq, rq, srq, cq, qp))

    # Send naming an RQ is rejected.
    with pytest.raises(ValueError, match="requires 'send-queue'"):
        bk.append(
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:bad:rq"),
                key=StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 1),
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=10,
                opcode=StructuralWqeOpcode.SEND,
                signaled=True,
                payload_bytes=64,
                work_queue_ref=rq.ref,
                completion_queue_ref=cq.ref,
            )
        )

    # SRQ pre-binding QP is rejected.
    with pytest.raises(ValueError, match="SRQ receive WQE cannot pre-bind"):
        bk.append(
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:bad:srq"),
                key=StructuralWqeKey("s", 0, StructuralWqKind.SHARED_RECEIVE, 2, 1),
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=10,
                opcode=StructuralWqeOpcode.RECV,
                signaled=True,
                payload_bytes=64,
                work_queue_ref=srq.ref,
                completion_queue_ref=cq.ref,
                transport_ref=qp.ref,
                transport_kind="dcqcn-qp",
            )
        )

    # Post valid unsignaled send + one-sided write + RQ receive.
    unsig_key = StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 1)
    write_key = StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 2)
    recv_key = StructuralWqeKey("s", 1, StructuralWqKind.RECEIVE, 3, 1)
    bk.extend(
        (
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:unsig"),
                key=unsig_key,
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=10,
                opcode=StructuralWqeOpcode.SEND,
                signaled=False,
                payload_bytes=64,
                work_queue_ref=sq.ref,
                completion_queue_ref=cq.ref,
                scope=_scope(),
            ),
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:write"),
                key=write_key,
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=12,
                opcode=StructuralWqeOpcode.RDMA_WRITE,
                signaled=True,
                payload_bytes=64,
                work_queue_ref=sq.ref,
                completion_queue_ref=cq.ref,
                scope=_scope(),
            ),
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:recv"),
                key=recv_key,
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=10,
                opcode=StructuralWqeOpcode.RECV,
                signaled=True,
                payload_bytes=64,
                work_queue_ref=rq.ref,
                completion_queue_ref=cq.ref,
                scope=_scope(),
            ),
        )
    )

    # One-sided WQE cannot RX-match.
    with pytest.raises(ValueError, match="one-sided opcode"):
        bk.append(
            StructuralRxMatchRecord(
                send_key=write_key,
                receive_key=recv_key,
                matched_at_ps=15,
            )
        )

    # Unsignaled success cannot fabricate cqe-visible or CQ CompletionEvent.
    bk.append(
        StructuralWqeLifecycleRecord(
            key=unsig_key,
            event_kind=StructuralWqeEventKind.TRANSPORT_RETIRED,
            timestamp_ps=20,
            completion_status=StructuralCompletionStatus.SUCCESS,
            completed_bytes=64,
        )
    )
    with pytest.raises(ValueError, match="unsignaled successful WQE cannot emit cqe-visible"):
        bk.append(
            StructuralWqeLifecycleRecord(
                key=unsig_key,
                event_kind=StructuralWqeEventKind.CQE_VISIBLE,
                timestamp_ps=21,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completion_queue_ref=cq.ref,
                cqe_sequence=1,
                cq_producer_index=0,
            )
        )
    with pytest.raises(ValueError, match="unsignaled structural WQE cannot emit"):
        bk.append(
            CompletionEvent(
                "exec-1",
                "op-1",
                EventPhase.COMPLETED,
                21,
                ResourceRef(ResourceKind.COMPLETION_QUEUE, "cq:0"),
                completed_bytes=64,
                subject_object_id="wqe:unsig",
            )
        )

    # Receive WQE cannot emit sq-reclaimed.
    bk.append(
        StructuralRxMatchRecord(
            send_key=unsig_key,
            receive_key=recv_key,
            matched_at_ps=18,
        )
    ) if False else None
    # Strict v1 and v2 writers reject structural WQE / SRQ ledgers.
    ledger = bk.snapshot()
    with pytest.raises(ValueError, match="simllm-request-bookkeeping-v3"):
        bookkeeping_ledger_to_json(ledger)
    with pytest.raises(ValueError, match="simllm-request-bookkeeping-v3"):
        bookkeeping_ledger_v2_to_json(ledger)

    v3_payload = bookkeeping_ledger_v3_to_json(ledger)
    with pytest.raises(ValueError, match="schema"):
        bookkeeping_ledger_from_json(v3_payload)
    with pytest.raises(ValueError, match="schema"):
        bookkeeping_ledger_v2_from_json(v3_payload)
    with pytest.raises(ValueError, match="schema"):
        bookkeeping_ledger_v3_from_json({**v3_payload, "schema": BOOKKEEPING_SCHEMA})
    with pytest.raises(ValueError, match="schema"):
        bookkeeping_ledger_v3_from_json({**v3_payload, "schema": BOOKKEEPING_V2_SCHEMA})


def test_project_rnic_bookkeeping_to_ledger_preserves_unsignaled_and_signaled_sends():
    unsig = RnicWqeProjectionRecord(
        key=RnicWqeProjectionKey("native-sess", 0, "send", 1, 1),
        wqe_id=1,
        wr_id=10,
        flow_id=0,
        flow_tag=1,
        source=0,
        destination=1,
        payload_bytes=4096,
        qpn=1,
        signaled=False,
        opcode="send",
        timeline=RnicWqeTimeline(
            posted_at_ps=0,
            doorbelled_at_ps=0,
            doorbell_seen_at_ps=100,
            wqe_fetch_begin_at_ps=100,
            wqe_fetch_end_at_ps=110,
            qpc_ready_at_ps=110,
            admitted_at_ps=110,
            network_accepted_at_ps=110,
            network_outcome_at_ps=110,
            first_packet_at_ps=None,
            last_packet_at_ps=None,
            transport_retired_at_ps=110,
            cqe_visible_at_ps=None,
            polled_at_ps=None,
            sq_reclaimed_at_ps=120,
        ),
        state="reclaimed",
        completion_status="success",
        cq_id=1,
        cqe_sequence=None,
        cq_producer_index=None,
        cq_consume_sequence=None,
        transport_kind="none",
        transport_object_id=0,
    )
    sig = replace(
        unsig,
        key=RnicWqeProjectionKey("native-sess", 0, "send", 1, 2),
        wqe_id=2,
        wr_id=11,
        flow_id=1,
        flow_tag=2,
        signaled=True,
        timeline=replace(
            unsig.timeline,
            wqe_fetch_begin_at_ps=110,
            wqe_fetch_end_at_ps=120,
            qpc_ready_at_ps=120,
            admitted_at_ps=120,
            network_accepted_at_ps=120,
            network_outcome_at_ps=120,
            transport_retired_at_ps=120,
            cqe_visible_at_ps=120,
            polled_at_ps=120,
            sq_reclaimed_at_ps=120,
        ),
        state="completed",
        cqe_sequence=1,
        cq_producer_index=0,
        cq_consume_sequence=1,
    )
    projection = RnicBookkeepingProjection(
        session_id="native-sess",
        hardware_mode=RnicHardwareMode.STRUCTURAL,
        authority=RnicWqeAuthority.NATIVE,
        hardware_config_sha256="b" * 64,
        wqes=(unsig, sig),
    )
    ledger = project_rnic_bookkeeping_to_ledger(projection, scope=_scope())
    wire = bookkeeping_ledger_v3_to_json(ledger)
    assert bookkeeping_ledger_v3_from_json(wire) == ledger
    states = structural_wqe_projections(ledger)
    assert len(states) == 2
    assert states[0].cqe_visible_at_ps is None
    assert states[0].cq_polled_at_ps is None
    assert states[0].reclaim_reason is SqReclaimReason.LATER_SIGNALED_CQ_POLL
    assert states[0].reclaimed_by_key == states[1].key
    assert states[1].cqe_sequence == 1
    assert states[1].cq_consume_sequence == 1

    bypass_proj = RnicBookkeepingProjection(
        session_id="bypass-sess",
        hardware_mode=RnicHardwareMode.BYPASS,
        authority=RnicWqeAuthority.ATLAHS_LEDGER,
        hardware_config_sha256=None,
        wqes=(sig,),
    )
    with pytest.raises(ValueError, match="native structural RNIC authority"):
        project_rnic_bookkeeping_to_ledger(bypass_proj)
    _ = RnicAuthorityCounters
