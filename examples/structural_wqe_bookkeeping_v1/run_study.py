"""Run the pre-registered CORE-9 structural WQE bookkeeping v3 study."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

from simllm.backends.rnic_records import (
    project_rnic_bookkeeping_to_ledger,
    rnic_bookkeeping_projection_from_json,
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

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
RNIC_SOURCE_DIR = REPO_ROOT / "simllm" / "backends" / "rnic"
FROZEN_EXPECTATIONS_SHA256 = (
    "9b6da18ff1c6d821288f5d24b21a723784a3d9ffa095f26bb05fd37c6284efd0"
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


def _scope(request_id: str, exec_id: str = "exec-0", op_id: str = "op-0") -> BookkeepingScope:
    return BookkeepingScope(
        correlation=OperationCorrelation(request_ids=(request_id,), batch_id="batch-0"),
        step_index=0,
        execution_id=exec_id,
        operation_id=op_id,
    )


def _expect_refusal(fn: Any) -> tuple[bool, str]:
    try:
        fn()
    except ValueError as exc:
        return (True, str(exc))
    except (TypeError, RuntimeError, KeyError) as exc:
        return (False, f"unexpected {type(exc).__name__}: {exc}")
    return (False, "no ValueError raised")


def _evaluate_refusal_matrix() -> dict[str, list[dict[str, Any]]]:
    sq = _queue(CreatedObjectKind.SEND_QUEUE, "sq:0")
    sq_other = _queue(CreatedObjectKind.SEND_QUEUE, "sq:1")
    rq = _queue(CreatedObjectKind.RECEIVE_QUEUE, "rq:0")
    srq = _queue(CreatedObjectKind.SHARED_RECEIVE_QUEUE, "srq:0")
    cq = _queue(CreatedObjectKind.COMPLETION_QUEUE, "cq:0")
    qp = CreatedObjectRecord(
        CreatedObjectRef(CreatedObjectKind.DCQCN_QP, "qp:0"),
        ObjectOwner.NETWORK_BACKEND,
        0,
        parent_refs=(sq.ref, cq.ref),
    )

    def _base_bk() -> RequestBookkeeper:
        bk = RequestBookkeeper()
        bk.extend((sq, sq_other, rq, srq, cq, qp))
        return bk

    families: dict[str, list[dict[str, Any]]] = {
        "R_QUEUE_AND_MATCH_CARDINALITY": [],
        "R_UNSIGNALED_AND_LIFECYCLE_ORDER": [],
        "R_CONSERVATION_KEY_AUTHORITY": [],
        "R_SCHEMA_BOUNDARY": [],
    }

    # Family 1: R_QUEUE_AND_MATCH_CARDINALITY (4 instances)
    def r_send_rq() -> None:
        bk = _base_bk()
        bk.append(
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:bad:1"),
                key=StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 1),
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=10,
                opcode=StructuralWqeOpcode.SEND,
                signaled=True,
                payload_bytes=128,
                work_queue_ref=rq.ref,
                completion_queue_ref=cq.ref,
            )
        )

    def r_srq_prebound() -> None:
        bk = _base_bk()
        bk.append(
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:bad:2"),
                key=StructuralWqeKey("s", 0, StructuralWqKind.SHARED_RECEIVE, 2, 1),
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=10,
                opcode=StructuralWqeOpcode.RECV,
                signaled=True,
                payload_bytes=128,
                work_queue_ref=srq.ref,
                completion_queue_ref=cq.ref,
                transport_ref=qp.ref,
                transport_kind="dcqcn-qp",
            )
        )

    def r_match_onesided() -> None:
        bk = _base_bk()
        w_key = StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 1)
        r_key = StructuralWqeKey("s", 1, StructuralWqKind.RECEIVE, 3, 1)
        bk.extend(
            (
                StructuralWqeRecord(
                    ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:os"),
                    key=w_key,
                    owner=ObjectOwner.NETWORK_BACKEND,
                    posted_at_ps=10,
                    opcode=StructuralWqeOpcode.RDMA_WRITE,
                    signaled=True,
                    payload_bytes=128,
                    work_queue_ref=sq.ref,
                    completion_queue_ref=cq.ref,
                ),
                StructuralWqeRecord(
                    ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:rv"),
                    key=r_key,
                    owner=ObjectOwner.NETWORK_BACKEND,
                    posted_at_ps=10,
                    opcode=StructuralWqeOpcode.RECV,
                    signaled=True,
                    payload_bytes=128,
                    work_queue_ref=rq.ref,
                    completion_queue_ref=cq.ref,
                ),
            )
        )
        bk.append(StructuralRxMatchRecord(w_key, r_key, 20))

    def r_match_dup() -> None:
        bk = _base_bk()
        s1 = StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 1)
        s2 = StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 2)
        r1 = StructuralWqeKey("s", 1, StructuralWqKind.RECEIVE, 3, 1)
        bk.extend(
            (
                StructuralWqeRecord(
                    ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:s1"),
                    key=s1,
                    owner=ObjectOwner.NETWORK_BACKEND,
                    posted_at_ps=10,
                    opcode=StructuralWqeOpcode.SEND,
                    signaled=True,
                    payload_bytes=128,
                    work_queue_ref=sq.ref,
                    completion_queue_ref=cq.ref,
                ),
                StructuralWqeRecord(
                    ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:s2"),
                    key=s2,
                    owner=ObjectOwner.NETWORK_BACKEND,
                    posted_at_ps=12,
                    opcode=StructuralWqeOpcode.SEND,
                    signaled=True,
                    payload_bytes=128,
                    work_queue_ref=sq.ref,
                    completion_queue_ref=cq.ref,
                ),
                StructuralWqeRecord(
                    ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:r1"),
                    key=r1,
                    owner=ObjectOwner.NETWORK_BACKEND,
                    posted_at_ps=10,
                    opcode=StructuralWqeOpcode.RECV,
                    signaled=True,
                    payload_bytes=128,
                    work_queue_ref=rq.ref,
                    completion_queue_ref=cq.ref,
                ),
                StructuralRxMatchRecord(s1, r1, 20),
            )
        )
        bk.append(StructuralRxMatchRecord(s2, r1, 25))

    for case_id, fn in (
        ("R_QUEUE_SEND_WITH_RQ", r_send_rq),
        ("R_QUEUE_SRQ_WITH_PREBOUND_TRANSPORT", r_srq_prebound),
        ("R_MATCH_ONE_SIDED_WQE", r_match_onesided),
        ("R_MATCH_DUPLICATE_CONSUME", r_match_dup),
    ):
        ok, diag = _expect_refusal(fn)
        families["R_QUEUE_AND_MATCH_CARDINALITY"].append(
            {"id": case_id, "passed": ok, "diagnostic": diag}
        )

    # Family 2: R_UNSIGNALED_AND_LIFECYCLE_ORDER (5 instances)
    def r_unsig_cqe() -> None:
        bk = _base_bk()
        k = StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 1)
        bk.extend(
            (
                StructuralWqeRecord(
                    ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:u1"),
                    key=k,
                    owner=ObjectOwner.NETWORK_BACKEND,
                    posted_at_ps=10,
                    opcode=StructuralWqeOpcode.SEND,
                    signaled=False,
                    payload_bytes=128,
                    work_queue_ref=sq.ref,
                    completion_queue_ref=cq.ref,
                ),
                StructuralWqeLifecycleRecord(
                    key=k,
                    event_kind=StructuralWqeEventKind.TRANSPORT_RETIRED,
                    timestamp_ps=20,
                    completion_status=StructuralCompletionStatus.SUCCESS,
                ),
            )
        )
        bk.append(
            StructuralWqeLifecycleRecord(
                key=k,
                event_kind=StructuralWqeEventKind.CQE_VISIBLE,
                timestamp_ps=25,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completion_queue_ref=cq.ref,
                cqe_sequence=1,
                cq_producer_index=0,
            )
        )

    def r_unsig_comp_event() -> None:
        bk = _base_bk()
        k = StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 1)
        bk.append(
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:u2"),
                key=k,
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=10,
                opcode=StructuralWqeOpcode.SEND,
                signaled=False,
                payload_bytes=128,
                work_queue_ref=sq.ref,
                completion_queue_ref=cq.ref,
                scope=_scope("req-u2"),
            )
        )
        bk.append(
            CompletionEvent(
                "exec-0",
                "op-0",
                EventPhase.COMPLETED,
                25,
                ResourceRef(ResourceKind.COMPLETION_QUEUE, "cq:0"),
                completed_bytes=128,
                subject_object_id="wqe:u2",
            )
        )

    def r_poll_no_cqe() -> None:
        bk = _base_bk()
        k = StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 1)
        bk.extend(
            (
                StructuralWqeRecord(
                    ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:p1"),
                    key=k,
                    owner=ObjectOwner.NETWORK_BACKEND,
                    posted_at_ps=10,
                    opcode=StructuralWqeOpcode.SEND,
                    signaled=True,
                    payload_bytes=128,
                    work_queue_ref=sq.ref,
                    completion_queue_ref=cq.ref,
                ),
                StructuralWqeLifecycleRecord(
                    key=k,
                    event_kind=StructuralWqeEventKind.TRANSPORT_RETIRED,
                    timestamp_ps=20,
                    completion_status=StructuralCompletionStatus.SUCCESS,
                ),
            )
        )
        bk.append(
            StructuralWqeLifecycleRecord(
                key=k,
                event_kind=StructuralWqeEventKind.CQ_POLLED,
                timestamp_ps=25,
                completion_queue_ref=cq.ref,
                cq_consume_sequence=1,
            )
        )

    def r_recv_sq_reclaim() -> None:
        bk = _base_bk()
        s_k = StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 1)
        r_k = StructuralWqeKey("s", 1, StructuralWqKind.RECEIVE, 3, 1)
        bk.extend(
            (
                StructuralWqeRecord(
                    ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:rs1"),
                    key=s_k,
                    owner=ObjectOwner.NETWORK_BACKEND,
                    posted_at_ps=10,
                    opcode=StructuralWqeOpcode.SEND,
                    signaled=True,
                    payload_bytes=128,
                    work_queue_ref=sq.ref,
                    completion_queue_ref=cq.ref,
                ),
                StructuralWqeRecord(
                    ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:rr1"),
                    key=r_k,
                    owner=ObjectOwner.NETWORK_BACKEND,
                    posted_at_ps=10,
                    opcode=StructuralWqeOpcode.RECV,
                    signaled=True,
                    payload_bytes=128,
                    work_queue_ref=rq.ref,
                    completion_queue_ref=cq.ref,
                ),
                StructuralRxMatchRecord(s_k, r_k, 15),
                StructuralWqeLifecycleRecord(
                    key=r_k,
                    event_kind=StructuralWqeEventKind.TRANSPORT_RETIRED,
                    timestamp_ps=20,
                    completion_status=StructuralCompletionStatus.SUCCESS,
                ),
            )
        )
        bk.append(
            StructuralWqeLifecycleRecord(
                key=r_k,
                event_kind=StructuralWqeEventKind.SQ_RECLAIMED,
                timestamp_ps=25,
                reclaim_reason=SqReclaimReason.MODELED_DRAIN,
            )
        )

    def r_later_unpolled() -> None:
        bk = _base_bk()
        k1 = StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 1)
        k2 = StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 2)
        bk.extend(
            (
                StructuralWqeRecord(
                    ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:lu1"),
                    key=k1,
                    owner=ObjectOwner.NETWORK_BACKEND,
                    posted_at_ps=10,
                    opcode=StructuralWqeOpcode.SEND,
                    signaled=False,
                    payload_bytes=128,
                    work_queue_ref=sq.ref,
                    completion_queue_ref=cq.ref,
                ),
                StructuralWqeRecord(
                    ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:lu2"),
                    key=k2,
                    owner=ObjectOwner.NETWORK_BACKEND,
                    posted_at_ps=12,
                    opcode=StructuralWqeOpcode.SEND,
                    signaled=True,
                    payload_bytes=128,
                    work_queue_ref=sq.ref,
                    completion_queue_ref=cq.ref,
                ),
                StructuralWqeLifecycleRecord(
                    key=k1,
                    event_kind=StructuralWqeEventKind.TRANSPORT_RETIRED,
                    timestamp_ps=20,
                    completion_status=StructuralCompletionStatus.SUCCESS,
                ),
            )
        )
        bk.append(
            StructuralWqeLifecycleRecord(
                key=k1,
                event_kind=StructuralWqeEventKind.SQ_RECLAIMED,
                timestamp_ps=25,
                reclaim_reason=SqReclaimReason.LATER_SIGNALED_CQ_POLL,
                reclaimed_by_key=k2,
            )
        )

    for case_id, fn in (
        ("R_UNSIG_SUCCESS_CQE_VISIBLE", r_unsig_cqe),
        ("R_UNSIG_COMPLETION_EVENT_ON_CQ", r_unsig_comp_event),
        ("R_POLL_WITHOUT_CQE_VISIBLE", r_poll_no_cqe),
        ("R_RECV_SQ_RECLAIMED", r_recv_sq_reclaim),
        ("R_LATER_SIGNALED_UNPOLLED_OR_EARLIER", r_later_unpolled),
    ):
        ok, diag = _expect_refusal(fn)
        families["R_UNSIGNALED_AND_LIFECYCLE_ORDER"].append(
            {"id": case_id, "passed": ok, "diagnostic": diag}
        )

    # Family 3: R_CONSERVATION_KEY_AUTHORITY (3 instances)
    def r_dup_key() -> None:
        bk = _base_bk()
        k = StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 1)
        bk.append(
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:dk1"),
                key=k,
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=10,
                opcode=StructuralWqeOpcode.SEND,
                signaled=True,
                payload_bytes=128,
                work_queue_ref=sq.ref,
                completion_queue_ref=cq.ref,
                aliases=StructuralWqeAliases(wr_id=100, goal_flow_id=1),
            )
        )
        bk.append(
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:dk2"),
                key=k,
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=12,
                opcode=StructuralWqeOpcode.SEND,
                signaled=True,
                payload_bytes=128,
                work_queue_ref=sq.ref,
                completion_queue_ref=cq.ref,
                aliases=StructuralWqeAliases(wr_id=200, goal_flow_id=2),
            )
        )

    def r_unknown_key_alias() -> None:
        bk = _base_bk()
        k = StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 1)
        bk.append(
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:ak1"),
                key=k,
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=10,
                opcode=StructuralWqeOpcode.SEND,
                signaled=True,
                payload_bytes=128,
                work_queue_ref=sq.ref,
                completion_queue_ref=cq.ref,
                aliases=StructuralWqeAliases(wr_id=99),
            )
        )
        bk.append(
            StructuralWqeLifecycleRecord(
                key=StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 99),
                event_kind=StructuralWqeEventKind.TRANSPORT_RETIRED,
                timestamp_ps=20,
                completion_status=StructuralCompletionStatus.SUCCESS,
            )
        )

    def r_conflict_wq_ref() -> None:
        bk = _base_bk()
        bk.append(
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:cw1"),
                key=StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 1),
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=10,
                opcode=StructuralWqeOpcode.SEND,
                signaled=True,
                payload_bytes=128,
                work_queue_ref=sq.ref,
                completion_queue_ref=cq.ref,
            )
        )
        bk.append(
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:cw2"),
                key=StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 2),
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=12,
                opcode=StructuralWqeOpcode.SEND,
                signaled=True,
                payload_bytes=128,
                work_queue_ref=sq_other.ref,
                completion_queue_ref=cq.ref,
            )
        )

    for case_id, fn in (
        ("R_DUPLICATE_STRUCTURAL_KEY", r_dup_key),
        ("R_UNKNOWN_KEY_DESPITE_WR_ID_ALIAS", r_unknown_key_alias),
        ("R_CONFLICTING_WQ_REF_FOR_KEY_PREFIX", r_conflict_wq_ref),
    ):
        ok, diag = _expect_refusal(fn)
        families["R_CONSERVATION_KEY_AUTHORITY"].append(
            {"id": case_id, "passed": ok, "diagnostic": diag}
        )

    # Family 4: R_SCHEMA_BOUNDARY (4 instances)
    bk_v3 = _base_bk()
    bk_v3.append(
        StructuralWqeRecord(
            ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:sb1"),
            key=StructuralWqeKey("s", 0, StructuralWqKind.SEND, 1, 1),
            owner=ObjectOwner.NETWORK_BACKEND,
            posted_at_ps=10,
            opcode=StructuralWqeOpcode.SEND,
            signaled=True,
            payload_bytes=128,
            work_queue_ref=sq.ref,
            completion_queue_ref=cq.ref,
        )
    )
    ledger_v3 = bk_v3.snapshot()
    v3_json = bookkeeping_ledger_v3_to_json(ledger_v3)

    def r_v1_writer() -> None:
        bookkeeping_ledger_to_json(ledger_v3)

    def r_v2_writer() -> None:
        bookkeeping_ledger_v2_to_json(ledger_v3)

    def r_v1_v2_readers() -> None:
        ok1, _ = _expect_refusal(lambda: bookkeeping_ledger_from_json(v3_json))
        ok2, _ = _expect_refusal(lambda: bookkeeping_ledger_v2_from_json(v3_json))
        srq_as_v1 = {
            "schema": BOOKKEEPING_SCHEMA,
            "entries": [
                {
                    "sequence": 0,
                    "fact": {
                        "kind": "object",
                        "ref": {"kind": "shared-receive-queue", "object_id": "srq:0"},
                        "owner": "network-backend",
                        "created_at_ps": 0,
                        "scope": {
                            "correlation": {"request_ids": []},
                            "step_index": None,
                            "execution_id": None,
                            "operation_id": None,
                        },
                        "native_id": "srq:0",
                        "parent_refs": [],
                        "metadata": [],
                    },
                }
            ],
        }
        ok3, _ = _expect_refusal(lambda: bookkeeping_ledger_from_json(srq_as_v1))
        ok4, _ = _expect_refusal(
            lambda: bookkeeping_ledger_v2_from_json(
                {**srq_as_v1, "schema": BOOKKEEPING_V2_SCHEMA}
            )
        )
        if not (ok1 and ok2 and ok3 and ok4):
            return
        raise ValueError("all v1/v2 reader rejections verified")

    def r_v3_reader_strict() -> None:
        ok1, _ = _expect_refusal(
            lambda: bookkeeping_ledger_v3_from_json(
                {**v3_json, "schema": BOOKKEEPING_SCHEMA}
            )
        )
        ok2, _ = _expect_refusal(
            lambda: bookkeeping_ledger_v3_from_json(
                {**v3_json, "schema": BOOKKEEPING_V2_SCHEMA}
            )
        )
        mutated = json.loads(json.dumps(v3_json))
        mutated["entries"][-1]["fact"]["unexpected_field"] = 1
        ok3, _ = _expect_refusal(lambda: bookkeeping_ledger_v3_from_json(mutated))
        if not (ok1 and ok2 and ok3):
            return
        raise ValueError("all v3 reader rejections verified")

    for case_id, fn in (
        ("R_V1_WRITER_REJECTS_STRUCTURAL", r_v1_writer),
        ("R_V2_WRITER_REJECTS_STRUCTURAL", r_v2_writer),
        ("R_V1_V2_READERS_REJECT_V3_AND_SRQ", r_v1_v2_readers),
        ("R_V3_READER_REJECTS_V1_V2_AND_UNKNOWN_FIELDS", r_v3_reader_strict),
    ):
        ok, diag = _expect_refusal(fn)
        families["R_SCHEMA_BOUNDARY"].append(
            {"id": case_id, "passed": ok, "diagnostic": diag}
        )

    return families


def _build_native_rnic(build_dir: Path) -> tuple[Path, int]:
    subprocess.run(
        [
            "cmake",
            "-S",
            str(RNIC_SOURCE_DIR),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DSIMLLM_RNIC_BUILD_TESTS=ON",
            "-DSIMLLM_RNIC_BUILD_TOOLS=ON",
            "-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON",
        ],
        check=True,
    )
    subprocess.run(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "--parallel",
        ],
        check=True,
    )
    listed = subprocess.run(
        ["ctest", "--test-dir", str(build_dir), "-C", "Release", "-N"],
        check=True,
        capture_output=True,
        text=True,
    )
    match = re.search(r"Total Tests:\s+(\d+)", listed.stdout)
    if match is None or int(match.group(1)) == 0:
        raise RuntimeError("CTest did not discover native RNIC tests")
    total_tests = int(match.group(1))
    subprocess.run(
        [
            "ctest",
            "--test-dir",
            str(build_dir),
            "-C",
            "Release",
            "--output-on-failure",
        ],
        check=True,
    )
    for candidate in (
        build_dir / "simllm_rnic_wq_probe",
        build_dir / "simllm_rnic_wq_probe.exe",
        build_dir / "Release" / "simllm_rnic_wq_probe",
        build_dir / "Release" / "simllm_rnic_wq_probe.exe",
    ):
        if candidate.is_file():
            return (candidate, total_tests)
    raise RuntimeError("simllm_rnic_wq_probe binary not found after build")


def _evaluate_fatal_guards(
    out_dir: Path, expectations: dict[str, Any]
) -> tuple[list[dict[str, Any]], Path]:
    guards: list[dict[str, Any]] = []

    # G1: external output directory + frozen expectations SHA-256.
    resolved_out = out_dir.resolve()
    resolved_repo = REPO_ROOT.resolve()
    outside_repo = not resolved_out.is_relative_to(resolved_repo)
    exp_sha = hashlib.sha256(EXPECTATIONS_PATH.read_bytes()).hexdigest()
    guards.append(
        {
            "id": "G1_provenance_and_external_out_dir",
            "passed": outside_repo and exp_sha == FROZEN_EXPECTATIONS_SHA256,
            "outside_repo": outside_repo,
            "expectations_sha256": exp_sha,
        }
    )

    # G2: closed vocabularies.
    vocabs = expectations["closed_vocabularies"]
    obs_wq = sorted(item.value for item in StructuralWqKind)
    obs_op = sorted(item.value for item in StructuralWqeOpcode)
    obs_one_sided = sorted(
        item.value for item in StructuralWqeOpcode if item.is_one_sided
    )
    obs_events = sorted(item.value for item in StructuralWqeEventKind)
    obs_reasons = sorted(item.value for item in SqReclaimReason)
    obs_statuses = sorted(item.value for item in StructuralCompletionStatus)
    g2_ok = (
        obs_wq == vocabs["wq_kinds"]
        and obs_op == vocabs["opcodes"]
        and obs_one_sided == vocabs["one_sided_opcodes"]
        and obs_events == vocabs["event_kinds"]
        and obs_reasons == vocabs["reclaim_reasons"]
        and obs_statuses == vocabs["completion_statuses"]
        and BOOKKEEPING_V3_SCHEMA == expectations["schemas"]["v3"]
    )
    guards.append(
        {
            "id": "G2_closed_structural_vocabularies",
            "passed": g2_ok,
            "observed": {
                "wq_kinds": obs_wq,
                "opcodes": obs_op,
                "one_sided_opcodes": obs_one_sided,
                "event_kinds": obs_events,
                "reclaim_reasons": obs_reasons,
                "completion_statuses": obs_statuses,
            },
        }
    )

    # G3 & G4: strict v1 and v2 canonical byte-identity guards.
    compat_scope = BookkeepingScope(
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
        compat_scope,
        native_id="req-v1-compat",
    )
    op = CreatedObjectRecord(
        CreatedObjectRef(CreatedObjectKind.EXECUTION_OPERATION, "op-obj:0"),
        ObjectOwner.CORE,
        10,
        compat_scope,
        native_id="op-v1-compat",
        parent_refs=(req.ref,),
    )
    sq = CreatedObjectRecord(
        CreatedObjectRef(CreatedObjectKind.SEND_QUEUE, "sq:0"),
        ObjectOwner.NETWORK_BACKEND,
        10,
        compat_scope,
        native_id="sq-0",
    )
    rq = CreatedObjectRecord(
        CreatedObjectRef(CreatedObjectKind.RECEIVE_QUEUE, "rq:0"),
        ObjectOwner.NETWORK_BACKEND,
        10,
        compat_scope,
        native_id="rq-0",
    )
    cq = CreatedObjectRecord(
        CreatedObjectRef(CreatedObjectKind.COMPLETION_QUEUE, "cq:0"),
        ObjectOwner.NETWORK_BACKEND,
        10,
        compat_scope,
        native_id="cq-0",
    )
    qp = CreatedObjectRecord(
        CreatedObjectRef(CreatedObjectKind.DCQCN_QP, "qp:0"),
        ObjectOwner.NETWORK_BACKEND,
        10,
        compat_scope,
        native_id="qp=1",
        parent_refs=(sq.ref, rq.ref, cq.ref),
    )
    wqe = CreatedObjectRecord(
        CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:compat:0"),
        ObjectOwner.NETWORK_BACKEND,
        20,
        compat_scope,
        native_id="wqe/1",
        parent_refs=(op.ref, sq.ref, rq.ref, cq.ref, qp.ref),
        metadata=(("bytes", 4096),),
    )
    bk.extend((req, op, sq, rq, cq, qp, wqe))
    bk.append(
        StageRecord(
            ProcessingStage.NETWORK, StagePhase.ENTERED, 20, compat_scope, (wqe.ref,)
        )
    )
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
    v1_sha = hashlib.sha256(v1_bytes).hexdigest()
    exp_v1 = expectations["fatal_guards"]["v1_compat_reference"]
    guards.append(
        {
            "id": "G3_v1_canonical_byte_identity",
            "passed": (
                len(v1_bytes) == exp_v1["byte_length"]
                and v1_sha == exp_v1["sha256"]
                and bookkeeping_ledger_from_json(json.loads(v1_bytes)) == ledger_v1
            ),
            "byte_length": len(v1_bytes),
            "sha256": v1_sha,
        }
    )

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
    v2_sha = hashlib.sha256(v2_bytes).hexdigest()
    exp_v2 = expectations["fatal_guards"]["v2_compat_reference"]
    guards.append(
        {
            "id": "G4_v2_canonical_byte_identity",
            "passed": (
                len(v2_bytes) == exp_v2["byte_length"]
                and v2_sha == exp_v2["sha256"]
                and bookkeeping_ledger_v2_from_json(
                    json.loads(v2_bytes), registries=(reg,)
                )
                == ledger_v2
            ),
            "byte_length": len(v2_bytes),
            "sha256": v2_sha,
        }
    )

    # G5: native C++ RNIC build + CTest in external build dir.
    build_dir = resolved_out / "build-rnic"
    probe_path, ctest_count = _build_native_rnic(build_dir)
    guards.append(
        {
            "id": "G5_native_rnic_build_and_ctest",
            "passed": ctest_count > 0 and probe_path.is_file(),
            "ctest_total_tests": ctest_count,
        }
    )
    return (guards, probe_path)


def _evaluate_exact_oracles(
    out_dir: Path, probe_path: Path, expectations: dict[str, Any]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # E1: Send + RQ receive + later RX match & shared CQ across multiple WQs.
    bk1 = RequestBookkeeper()
    sq0 = _queue(CreatedObjectKind.SEND_QUEUE, "sq:0")
    cq_s0 = _queue(CreatedObjectKind.COMPLETION_QUEUE, "cq:send:0")
    rq1 = _queue(CreatedObjectKind.RECEIVE_QUEUE, "rq:1")
    sq1 = _queue(CreatedObjectKind.SEND_QUEUE, "sq:1")
    cq_shared1 = _queue(CreatedObjectKind.COMPLETION_QUEUE, "cq:shared:1")
    bk1.extend((sq0, cq_s0, rq1, sq1, cq_shared1))
    send_k = StructuralWqeKey("sess-rq", 0, StructuralWqKind.SEND, 11, 1)
    recv_k = StructuralWqeKey("sess-rq", 1, StructuralWqKind.RECEIVE, 21, 1)
    send_ep1_k = StructuralWqeKey("sess-rq", 1, StructuralWqKind.SEND, 12, 1)
    bk1.extend(
        (
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:rq:1"),
                key=recv_k,
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=100,
                opcode=StructuralWqeOpcode.RECV,
                signaled=True,
                payload_bytes=4096,
                work_queue_ref=rq1.ref,
                completion_queue_ref=cq_shared1.ref,
                qpn=201,
                scope=_scope("req-e1"),
            ),
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:send:1"),
                key=send_k,
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=120,
                opcode=StructuralWqeOpcode.SEND,
                signaled=True,
                payload_bytes=4096,
                work_queue_ref=sq0.ref,
                completion_queue_ref=cq_s0.ref,
                destination_endpoint=1,
                qpn=101,
                scope=_scope("req-e1"),
            ),
            StructuralRxMatchRecord(send_k, recv_k, 150, matched_qpn=201, matched_bytes=4096),
            StructuralWqeLifecycleRecord(
                recv_k,
                StructuralWqeEventKind.TRANSPORT_RETIRED,
                160,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completed_bytes=4096,
            ),
            StructuralWqeLifecycleRecord(
                recv_k,
                StructuralWqeEventKind.CQE_VISIBLE,
                165,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completion_queue_ref=cq_shared1.ref,
                cqe_sequence=1,
                cq_producer_index=0,
                completed_bytes=4096,
            ),
            StructuralWqeLifecycleRecord(
                recv_k,
                StructuralWqeEventKind.CQ_POLLED,
                170,
                completion_queue_ref=cq_shared1.ref,
                cq_consume_sequence=1,
            ),
            StructuralWqeLifecycleRecord(
                send_k,
                StructuralWqeEventKind.TRANSPORT_RETIRED,
                175,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completed_bytes=4096,
            ),
            StructuralWqeLifecycleRecord(
                send_k,
                StructuralWqeEventKind.CQE_VISIBLE,
                180,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completion_queue_ref=cq_s0.ref,
                cqe_sequence=1,
                cq_producer_index=0,
                completed_bytes=4096,
            ),
            StructuralWqeLifecycleRecord(
                send_k,
                StructuralWqeEventKind.CQ_POLLED,
                185,
                completion_queue_ref=cq_s0.ref,
                cq_consume_sequence=1,
            ),
            StructuralWqeLifecycleRecord(
                send_k,
                StructuralWqeEventKind.SQ_RECLAIMED,
                185,
                reclaim_reason=SqReclaimReason.SIGNALED_CQ_POLL,
            ),
            StructuralWqeRecord(
                ref=CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:send:ep1"),
                key=send_ep1_k,
                owner=ObjectOwner.NETWORK_BACKEND,
                posted_at_ps=190,
                opcode=StructuralWqeOpcode.RDMA_WRITE,
                signaled=True,
                payload_bytes=2048,
                work_queue_ref=sq1.ref,
                completion_queue_ref=cq_shared1.ref,
                destination_endpoint=0,
                scope=_scope("req-e1"),
            ),
            StructuralWqeLifecycleRecord(
                send_ep1_k,
                StructuralWqeEventKind.TRANSPORT_RETIRED,
                210,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completed_bytes=2048,
            ),
            StructuralWqeLifecycleRecord(
                send_ep1_k,
                StructuralWqeEventKind.CQE_VISIBLE,
                215,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completion_queue_ref=cq_shared1.ref,
                cqe_sequence=2,
                cq_producer_index=1,
                completed_bytes=2048,
            ),
            StructuralWqeLifecycleRecord(
                send_ep1_k,
                StructuralWqeEventKind.CQ_POLLED,
                220,
                completion_queue_ref=cq_shared1.ref,
                cq_consume_sequence=2,
            ),
            StructuralWqeLifecycleRecord(
                send_ep1_k,
                StructuralWqeEventKind.SQ_RECLAIMED,
                220,
                reclaim_reason=SqReclaimReason.SIGNALED_CQ_POLL,
            ),
        )
    )
    l1 = bk1.snapshot()
    l1_rt = bookkeeping_ledger_v3_from_json(bookkeeping_ledger_v3_to_json(l1))
    p1 = {item.key: item for item in structural_wqe_projections(l1)}
    rows.append(
        {
            "id": "E1_send_rq_post_and_match",
            "passed": (
                l1_rt == l1
                and p1[send_k].matched_peer_key == recv_k
                and p1[recv_k].matched_peer_key == send_k
                and p1[recv_k].sq_reclaimed_at_ps is None
                and p1[send_k].sq_reclaimed_at_ps == 185
            ),
            "matched_at_ps": p1[send_k].matched_at_ps,
        }
    )
    rows.append(
        {
            "id": "E1_shared_cq_multi_wq",
            "passed": (
                p1[recv_k].cqe_sequence == 1
                and p1[send_ep1_k].cqe_sequence == 2
                and p1[recv_k].record.completion_queue_ref
                == p1[send_ep1_k].record.completion_queue_ref
            ),
            "shared_cq_sequences": [p1[recv_k].cqe_sequence, p1[send_ep1_k].cqe_sequence],
        }
    )

    # E2: SRQ unbound at post time + two senders consuming distinct SRQ posts.
    bk2 = RequestBookkeeper()
    sq_a = _queue(CreatedObjectKind.SEND_QUEUE, "sq:a")
    cq_a = _queue(CreatedObjectKind.COMPLETION_QUEUE, "cq:a")
    sq_b = _queue(CreatedObjectKind.SEND_QUEUE, "sq:b")
    cq_b = _queue(CreatedObjectKind.COMPLETION_QUEUE, "cq:b")
    srq = _queue(CreatedObjectKind.SHARED_RECEIVE_QUEUE, "srq:2")
    cq_srq = _queue(CreatedObjectKind.COMPLETION_QUEUE, "cq:srq:2")
    bk2.extend((sq_a, cq_a, sq_b, cq_b, srq, cq_srq))
    srq_k1 = StructuralWqeKey("sess-srq", 2, StructuralWqKind.SHARED_RECEIVE, 31, 1)
    srq_k2 = StructuralWqeKey("sess-srq", 2, StructuralWqKind.SHARED_RECEIVE, 31, 2)
    snd_a = StructuralWqeKey("sess-srq", 0, StructuralWqKind.SEND, 12, 1)
    snd_b = StructuralWqeKey("sess-srq", 3, StructuralWqKind.SEND, 13, 1)
    bk2.extend(
        (
            StructuralWqeRecord(
                CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:srq:1"),
                srq_k1,
                ObjectOwner.NETWORK_BACKEND,
                100,
                StructuralWqeOpcode.RECV,
                True,
                4096,
                srq.ref,
                cq_srq.ref,
                scope=_scope("req-srq-1"),
            ),
            StructuralWqeRecord(
                CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:srq:2"),
                srq_k2,
                ObjectOwner.NETWORK_BACKEND,
                105,
                StructuralWqeOpcode.RECV,
                True,
                4096,
                srq.ref,
                cq_srq.ref,
                scope=_scope("req-srq-2"),
            ),
            StructuralWqeRecord(
                CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:snd:a"),
                snd_a,
                ObjectOwner.NETWORK_BACKEND,
                150,
                StructuralWqeOpcode.SEND_WITH_IMM,
                True,
                2048,
                sq_a.ref,
                cq_a.ref,
                destination_endpoint=2,
                scope=_scope("req-srq-1"),
            ),
            StructuralWqeRecord(
                CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:snd:b"),
                snd_b,
                ObjectOwner.NETWORK_BACKEND,
                160,
                StructuralWqeOpcode.SEND,
                True,
                1024,
                sq_b.ref,
                cq_b.ref,
                destination_endpoint=2,
                scope=_scope("req-srq-2"),
            ),
            StructuralRxMatchRecord(snd_a, srq_k1, 220, matched_qpn=77, matched_bytes=2048),
            StructuralRxMatchRecord(snd_b, srq_k2, 230, matched_qpn=78, matched_bytes=1024),
            StructuralWqeLifecycleRecord(
                srq_k1,
                StructuralWqeEventKind.TRANSPORT_RETIRED,
                225,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completed_bytes=2048,
            ),
            StructuralWqeLifecycleRecord(
                srq_k1,
                StructuralWqeEventKind.CQE_VISIBLE,
                228,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completion_queue_ref=cq_srq.ref,
                cqe_sequence=1,
                cq_producer_index=0,
                completed_bytes=2048,
            ),
            StructuralWqeLifecycleRecord(
                srq_k1,
                StructuralWqeEventKind.CQ_POLLED,
                235,
                completion_queue_ref=cq_srq.ref,
                cq_consume_sequence=1,
            ),
            StructuralWqeLifecycleRecord(
                srq_k2,
                StructuralWqeEventKind.TRANSPORT_RETIRED,
                240,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completed_bytes=1024,
            ),
            StructuralWqeLifecycleRecord(
                srq_k2,
                StructuralWqeEventKind.CQE_VISIBLE,
                242,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completion_queue_ref=cq_srq.ref,
                cqe_sequence=2,
                cq_producer_index=1,
                completed_bytes=1024,
            ),
            StructuralWqeLifecycleRecord(
                srq_k2,
                StructuralWqeEventKind.CQ_POLLED,
                245,
                completion_queue_ref=cq_srq.ref,
                cq_consume_sequence=2,
            ),
        )
    )
    l2 = bk2.snapshot()
    l2_rt = bookkeeping_ledger_v3_from_json(bookkeeping_ledger_v3_to_json(l2))
    p2 = {item.key: item for item in structural_wqe_projections(l2)}
    rows.append(
        {
            "id": "E2_srq_post_unbound_and_match",
            "passed": (
                l2_rt == l2
                and p2[srq_k1].record.transport_ref is None
                and p2[srq_k1].record.qpn is None
                and p2[srq_k1].matched_qpn == 77
                and len(bk2.for_object(srq.ref, recursive=True)) == 11
            ),
            "matched_qpn": p2[srq_k1].matched_qpn,
        }
    )
    rows.append(
        {
            "id": "E2_srq_two_senders_consume_distinct_posts",
            "passed": (
                p2[srq_k1].matched_peer_key == snd_a
                and p2[srq_k2].matched_peer_key == snd_b
                and p2[srq_k2].matched_qpn == 78
            ),
            "matched_qpns": [p2[srq_k1].matched_qpn, p2[srq_k2].matched_qpn],
        }
    )

    # E3: One-sided RDMA WRITE & RDMA READ with zero receive queues or WQEs.
    bk3 = RequestBookkeeper()
    sq_os = _queue(CreatedObjectKind.SEND_QUEUE, "sq:os:0")
    cq_os = _queue(CreatedObjectKind.COMPLETION_QUEUE, "cq:os:0")
    bk3.extend((sq_os, cq_os))
    wr_k = StructuralWqeKey("sess-onesided", 0, StructuralWqKind.SEND, 13, 1)
    rd_k = StructuralWqeKey("sess-onesided", 0, StructuralWqKind.SEND, 13, 2)
    for seq, key, opcode, nbytes, t0 in (
        (1, wr_k, StructuralWqeOpcode.RDMA_WRITE, 4096, 100),
        (2, rd_k, StructuralWqeOpcode.RDMA_READ, 8192, 200),
    ):
        bk3.extend(
            (
                StructuralWqeRecord(
                    CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, f"wqe:os:{seq}"),
                    key,
                    ObjectOwner.NETWORK_BACKEND,
                    t0,
                    opcode,
                    True,
                    nbytes,
                    sq_os.ref,
                    cq_os.ref,
                    destination_endpoint=1,
                ),
                StructuralWqeLifecycleRecord(
                    key,
                    StructuralWqeEventKind.TRANSPORT_RETIRED,
                    t0 + 40,
                    completion_status=StructuralCompletionStatus.SUCCESS,
                    completed_bytes=nbytes,
                ),
                StructuralWqeLifecycleRecord(
                    key,
                    StructuralWqeEventKind.CQE_VISIBLE,
                    t0 + 45,
                    completion_status=StructuralCompletionStatus.SUCCESS,
                    completion_queue_ref=cq_os.ref,
                    cqe_sequence=seq,
                    cq_producer_index=seq - 1,
                    completed_bytes=nbytes,
                ),
                StructuralWqeLifecycleRecord(
                    key,
                    StructuralWqeEventKind.CQ_POLLED,
                    t0 + 50,
                    completion_queue_ref=cq_os.ref,
                    cq_consume_sequence=seq,
                ),
                StructuralWqeLifecycleRecord(
                    key,
                    StructuralWqeEventKind.SQ_RECLAIMED,
                    t0 + 50,
                    reclaim_reason=SqReclaimReason.SIGNALED_CQ_POLL,
                ),
            )
        )
    l3 = bk3.snapshot()
    l3_rt = bookkeeping_ledger_v3_from_json(bookkeeping_ledger_v3_to_json(l3))
    p3 = {item.key: item for item in structural_wqe_projections(l3)}
    rx_matches_3 = [
        e for e in l3.entries if isinstance(e.fact, StructuralRxMatchRecord)
    ]
    rows.append(
        {
            "id": "E3_one_sided_rdma_write",
            "passed": (
                l3_rt == l3
                and not rx_matches_3
                and p3[wr_k].record.opcode is StructuralWqeOpcode.RDMA_WRITE
                and p3[wr_k].matched_peer_key is None
                and p3[wr_k].sq_reclaimed_at_ps == 150
            ),
            "payload_bytes": p3[wr_k].record.payload_bytes,
        }
    )
    rows.append(
        {
            "id": "E3_one_sided_rdma_read",
            "passed": (
                l3_rt == l3
                and not rx_matches_3
                and p3[rd_k].record.opcode is StructuralWqeOpcode.RDMA_READ
                and p3[rd_k].matched_peer_key is None
                and p3[rd_k].sq_reclaimed_at_ps == 250
            ),
            "payload_bytes": p3[rd_k].record.payload_bytes,
        }
    )

    # E4: Unsignaled later-signaled reclaim, modeled-drain tail, and unsignaled transport_error CQE.
    bk4 = RequestBookkeeper()
    sq_u = _queue(CreatedObjectKind.SEND_QUEUE, "sq:u:0")
    cq_u = _queue(CreatedObjectKind.COMPLETION_QUEUE, "cq:u:0")
    sq_err = _queue(CreatedObjectKind.SEND_QUEUE, "sq:u:err")
    bk4.extend((sq_u, cq_u, sq_err))
    u1 = StructuralWqeKey("sess-unsig", 0, StructuralWqKind.SEND, 14, 1)
    s2 = StructuralWqeKey("sess-unsig", 0, StructuralWqKind.SEND, 14, 2)
    u3 = StructuralWqeKey("sess-unsig", 0, StructuralWqKind.SEND, 14, 3)
    u_err = StructuralWqeKey("sess-unsig", 0, StructuralWqKind.SEND, 15, 1)
    bk4.extend(
        (
            StructuralWqeRecord(
                CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:u:1"),
                u1,
                ObjectOwner.NETWORK_BACKEND,
                100,
                StructuralWqeOpcode.SEND,
                False,
                4096,
                sq_u.ref,
                cq_u.ref,
            ),
            StructuralWqeRecord(
                CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:u:2"),
                s2,
                ObjectOwner.NETWORK_BACKEND,
                110,
                StructuralWqeOpcode.SEND,
                True,
                4096,
                sq_u.ref,
                cq_u.ref,
            ),
            StructuralWqeRecord(
                CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:u:3"),
                u3,
                ObjectOwner.NETWORK_BACKEND,
                120,
                StructuralWqeOpcode.SEND,
                False,
                4096,
                sq_u.ref,
                cq_u.ref,
            ),
            StructuralWqeLifecycleRecord(
                u1,
                StructuralWqeEventKind.TRANSPORT_RETIRED,
                140,
                completion_status=StructuralCompletionStatus.SUCCESS,
            ),
            StructuralWqeLifecycleRecord(
                s2,
                StructuralWqeEventKind.TRANSPORT_RETIRED,
                200,
                completion_status=StructuralCompletionStatus.SUCCESS,
            ),
            StructuralWqeLifecycleRecord(
                s2,
                StructuralWqeEventKind.CQE_VISIBLE,
                205,
                completion_status=StructuralCompletionStatus.SUCCESS,
                completion_queue_ref=cq_u.ref,
                cqe_sequence=1,
                cq_producer_index=0,
            ),
            StructuralWqeLifecycleRecord(
                s2,
                StructuralWqeEventKind.CQ_POLLED,
                210,
                completion_queue_ref=cq_u.ref,
                cq_consume_sequence=1,
            ),
            StructuralWqeLifecycleRecord(
                u1,
                StructuralWqeEventKind.SQ_RECLAIMED,
                210,
                reclaim_reason=SqReclaimReason.LATER_SIGNALED_CQ_POLL,
                reclaimed_by_key=s2,
            ),
            StructuralWqeLifecycleRecord(
                s2,
                StructuralWqeEventKind.SQ_RECLAIMED,
                210,
                reclaim_reason=SqReclaimReason.SIGNALED_CQ_POLL,
            ),
            StructuralWqeLifecycleRecord(
                u3,
                StructuralWqeEventKind.TRANSPORT_RETIRED,
                260,
                completion_status=StructuralCompletionStatus.SUCCESS,
            ),
            StructuralWqeLifecycleRecord(
                u3,
                StructuralWqeEventKind.SQ_RECLAIMED,
                300,
                reclaim_reason=SqReclaimReason.MODELED_DRAIN,
            ),
            StructuralWqeRecord(
                CreatedObjectRef(CreatedObjectKind.NETWORK_WQE, "wqe:u:err"),
                u_err,
                ObjectOwner.NETWORK_BACKEND,
                310,
                StructuralWqeOpcode.SEND,
                False,
                4096,
                sq_err.ref,
                cq_u.ref,
            ),
            StructuralWqeLifecycleRecord(
                u_err,
                StructuralWqeEventKind.TRANSPORT_RETIRED,
                340,
                completion_status=StructuralCompletionStatus.TRANSPORT_ERROR,
            ),
            StructuralWqeLifecycleRecord(
                u_err,
                StructuralWqeEventKind.CQE_VISIBLE,
                345,
                completion_status=StructuralCompletionStatus.TRANSPORT_ERROR,
                completion_queue_ref=cq_u.ref,
                cqe_sequence=2,
                cq_producer_index=1,
            ),
            StructuralWqeLifecycleRecord(
                u_err,
                StructuralWqeEventKind.CQ_POLLED,
                350,
                completion_queue_ref=cq_u.ref,
                cq_consume_sequence=2,
            ),
        )
    )
    l4 = bk4.snapshot()
    l4_rt = bookkeeping_ledger_v3_from_json(bookkeeping_ledger_v3_to_json(l4))
    p4 = {item.key: item for item in structural_wqe_projections(l4)}
    rows.append(
        {
            "id": "E4_unsignaled_later_signaled_reclaim",
            "passed": (
                l4_rt == l4
                and p4[u1].cqe_visible_at_ps is None
                and p4[u1].cq_polled_at_ps is None
                and p4[u1].reclaim_reason is SqReclaimReason.LATER_SIGNALED_CQ_POLL
                and p4[u1].reclaimed_by_key == s2
            ),
            "reclaimed_at_ps": p4[u1].sq_reclaimed_at_ps,
        }
    )
    rows.append(
        {
            "id": "E4_unsignaled_tail_modeled_drain",
            "passed": (
                p4[u3].cqe_visible_at_ps is None
                and p4[u3].cq_polled_at_ps is None
                and p4[u3].reclaim_reason is SqReclaimReason.MODELED_DRAIN
                and p4[u3].sq_reclaimed_at_ps == 300
            ),
            "reclaimed_at_ps": p4[u3].sq_reclaimed_at_ps,
        }
    )
    rows.append(
        {
            "id": "E4_unsignaled_transport_error_emits_mandatory_cqe",
            "passed": (
                not p4[u_err].record.signaled
                and p4[u_err].completion_status
                is StructuralCompletionStatus.TRANSPORT_ERROR
                and p4[u_err].cqe_sequence == 2
                and p4[u_err].cq_consume_sequence == 2
            ),
            "error_cqe_sequence": p4[u_err].cqe_sequence,
        }
    )

    # E5: Conservation key vs explicit aliases + CORE-50 RegisteredDeviceResourceRef in v3.
    def _build_alias_ledger(alias_variant: int) -> Any:
        bk = RequestBookkeeper()
        sq = _queue(CreatedObjectKind.SEND_QUEUE, "sq:alias")
        cq = _queue(CreatedObjectKind.COMPLETION_QUEUE, "cq:alias")
        bk.extend((sq, cq))
        for seq in range(1, 5):
            key = StructuralWqeKey("sess-alias", 0, StructuralWqKind.SEND, 15, seq)
            aliases = (
                StructuralWqeAliases(
                    wr_id=0,
                    goal_flow_id=100 + seq,
                    native_wqe_id=seq,
                    backend_tokens=(f"attempt:{seq}:0", f"attempt:{seq}:1"),
                )
                if alias_variant == 0
                else StructuralWqeAliases(
                    wr_id=9000 + seq,
                    goal_flow_id=None,
                    native_wqe_id=None,
                    backend_tokens=(),
                )
            )
            bk.extend(
                (
                    StructuralWqeRecord(
                        CreatedObjectRef(
                            CreatedObjectKind.NETWORK_WQE, f"wqe:alias:{seq}"
                        ),
                        key,
                        ObjectOwner.NETWORK_BACKEND,
                        seq * 10,
                        StructuralWqeOpcode.SEND,
                        seq == 4,
                        1024,
                        sq.ref,
                        cq.ref,
                        aliases=aliases,
                        scope=_scope("req-alias"),
                    ),
                    StructuralWqeLifecycleRecord(
                        key,
                        StructuralWqeEventKind.TRANSPORT_RETIRED,
                        seq * 10 + 50,
                        completion_status=StructuralCompletionStatus.SUCCESS,
                    ),
                )
            )
        k4 = StructuralWqeKey("sess-alias", 0, StructuralWqKind.SEND, 15, 4)
        bk.extend(
            (
                StructuralWqeLifecycleRecord(
                    k4,
                    StructuralWqeEventKind.CQE_VISIBLE,
                    95,
                    completion_status=StructuralCompletionStatus.SUCCESS,
                    completion_queue_ref=cq.ref,
                    cqe_sequence=1,
                    cq_producer_index=0,
                ),
                StructuralWqeLifecycleRecord(
                    k4,
                    StructuralWqeEventKind.CQ_POLLED,
                    100,
                    completion_queue_ref=cq.ref,
                    cq_consume_sequence=1,
                ),
            )
        )
        for seq in range(1, 5):
            key = StructuralWqeKey("sess-alias", 0, StructuralWqKind.SEND, 15, seq)
            bk.append(
                StructuralWqeLifecycleRecord(
                    key,
                    StructuralWqeEventKind.SQ_RECLAIMED,
                    100,
                    reclaim_reason=(
                        SqReclaimReason.SIGNALED_CQ_POLL
                        if seq == 4
                        else SqReclaimReason.LATER_SIGNALED_CQ_POLL
                    ),
                    reclaimed_by_key=None if seq == 4 else k4,
                )
            )
        return bk

    bk_a0 = _build_alias_ledger(0)
    bk_a1 = _build_alias_ledger(1)
    proj_a0 = structural_wqe_projections(bk_a0.snapshot())
    proj_a1 = structural_wqe_projections(bk_a1.snapshot())
    stripped_a0 = tuple(replace(p, record=replace(p.record, aliases=StructuralWqeAliases())) for p in proj_a0)
    stripped_a1 = tuple(replace(p, record=replace(p.record, aliases=StructuralWqeAliases())) for p in proj_a1)
    rows.append(
        {
            "id": "E5_reused_wr_id_distinct_post_sequence",
            "passed": (
                len(proj_a0) == 4
                and [p.key.post_sequence for p in proj_a0] == [1, 2, 3, 4]
                and all(p.record.aliases.wr_id == 0 for p in proj_a0)
            ),
            "conserved_wqes": len(proj_a0),
        }
    )
    rows.append(
        {
            "id": "E5_alias_invariance_on_key_projection",
            "passed": stripped_a0 == stripped_a1,
            "keys": [p.key.post_sequence for p in proj_a0],
        }
    )

    reg = RegisteredDeviceRegistryView(
        registry_sha256="c" * 64,
        device_kind_id="nvidia-gh200-96gb",
        axis_ids=("hbm_bytes", "pcie_dma_bytes"),
    )
    bk_a0.append(
        CompletionEvent(
            "exec-0",
            "op-0",
            EventPhase.COMPLETED,
            105,
            RegisteredDeviceResourceRef(
                "c" * 64,
                "nvidia-gh200-96gb",
                "gpu:0",
                "pcie_dma_bytes",
                "dma:0",
                LatencyOwner.DMA_PS,
            ),
            completed_bytes=4096,
        )
    )
    l5_v3 = bk_a0.snapshot()
    w5 = bookkeeping_ledger_v3_to_json(l5_v3, registries=(reg,))
    rows.append(
        {
            "id": "E5_v3_with_registered_device_resource",
            "passed": (
                bookkeeping_ledger_v3_from_json(w5, registries=(reg,)) == l5_v3
            ),
            "entry_count": len(l5_v3.entries),
        }
    )

    # E6: Cross-language native C++ simllm_rnic_wq_probe projection.
    native_oracle = expectations["native_rnic_probe_oracle"]
    params = native_oracle["parameters"]
    native_json_path = out_dir.resolve() / "native_wq_8_bookkeeping.json"
    if native_json_path.exists():
        native_json_path.unlink()
    cmd = [
        str(probe_path),
        "--wqes",
        str(params["wqes"]),
        "--doorbell-batch",
        str(params["doorbell_batch"]),
        "--signal-every",
        str(params["signal_every"]),
        "--network-capacity",
        str(params["network_capacity"]),
        "--network-latency-ps",
        str(params["network_latency_ps"]),
        "--doorbell-service-ps",
        str(params["doorbell_service_ps"]),
        "--fetch-service-ps",
        str(params["fetch_service_ps"]),
        "--sq-depth",
        str(params["sq_depth"]),
        "--cq-depth",
        str(params["cq_depth"]),
        "--bookkeeping-out",
        str(native_json_path),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    csv_rows = list(csv.DictReader(io.StringIO(proc.stdout)))
    assert len(csv_rows) == 1
    measured = {k: int(v) for k, v in csv_rows[0].items()}
    exp_cnt = native_oracle["expected_counters"]
    rows.append(
        {
            "id": "E6_native_probe_counters",
            "passed": all(measured[k] == val for k, val in exp_cnt.items()),
            "measured_counters": {k: measured[k] for k in exp_cnt},
        }
    )

    native_raw = json.loads(native_json_path.read_text(encoding="utf-8"))
    native_proj = rnic_bookkeeping_projection_from_json(native_raw)
    native_ledger = project_rnic_bookkeeping_to_ledger(
        native_proj, scope=_scope("req-native-8")
    )
    native_v3_wire = bookkeeping_ledger_v3_to_json(native_ledger)
    native_rt = bookkeeping_ledger_v3_from_json(
        json.loads(json.dumps(native_v3_wire))
    )
    native_states = structural_wqe_projections(native_ledger)
    rq_objects = [
        e
        for e in native_ledger.entries
        if isinstance(e.fact, CreatedObjectRecord)
        and e.fact.ref.kind
        in {
            CreatedObjectKind.RECEIVE_QUEUE,
            CreatedObjectKind.SHARED_RECEIVE_QUEUE,
        }
    ]
    exp_proj = native_oracle["expected_projection_counts"]
    rows.append(
        {
            "id": "E6_native_to_v3_key_conservation",
            "passed": (
                len(native_states) == exp_proj["structural_wqes"]
                and len(rq_objects) == exp_proj["receive_queue_objects"]
                and [s.key.post_sequence for s in native_states]
                == list(range(1, 9))
                and all(s.key.wq_kind is StructuralWqKind.SEND for s in native_states)
            ),
            "structural_wqes": len(native_states),
            "receive_queue_objects": len(rq_objects),
        }
    )

    unsig_states = [
        s
        for s in native_states
        if s.key.post_sequence in exp_proj["unsignaled_post_sequences"]
    ]
    sig_states = [
        s
        for s in native_states
        if s.key.post_sequence in exp_proj["signaled_post_sequences"]
    ]
    rows.append(
        {
            "id": "E6_native_unsignaled_zero_cqe_facts",
            "passed": (
                len(unsig_states) == exp_proj["sq_reclaimed_later_signaled"]
                and all(
                    s.transport_retired_at_ps is not None
                    and s.cqe_visible_at_ps is None
                    and s.cq_polled_at_ps is None
                    and s.reclaim_reason is SqReclaimReason.LATER_SIGNALED_CQ_POLL
                    and s.reclaimed_by_key is not None
                    for s in unsig_states
                )
            ),
            "unsignaled_count": len(unsig_states),
        }
    )
    rows.append(
        {
            "id": "E6_native_signaled_cqe_and_v3_roundtrip",
            "passed": (
                native_rt == native_ledger
                and len(sig_states) == exp_proj["cqe_visible_events"]
                and {str(s.key.post_sequence): s.cq_polled_at_ps for s in sig_states}
                == exp_proj["signaled_polled_at_ps"]
                and [s.cqe_sequence for s in sig_states] == [1, 2]
                and [s.cq_consume_sequence for s in sig_states] == [1, 2]
                and all(
                    s.reclaim_reason is SqReclaimReason.SIGNALED_CQ_POLL
                    for s in sig_states
                )
            ),
            "signaled_polled_at_ps": {
                str(s.key.post_sequence): s.cq_polled_at_ps for s in sig_states
            },
        }
    )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="External output directory outside the repository checkout.",
    )
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))

    # 1. Evaluate scored genuine-risk refusal matrix BEFORE fatal checks.
    refusal_families = _evaluate_refusal_matrix()
    refusal_passed = sum(
        1
        for items in refusal_families.values()
        for item in items
        if item["passed"]
    )
    refusal_total = sum(len(items) for items in refusal_families.values())

    # 2. Evaluate fatal guards (any failure voids the run).
    fatal_guards, probe_path = _evaluate_fatal_guards(out_dir, expectations)
    fatal_passed = sum(1 for item in fatal_guards if item["passed"])
    fatal_total = len(fatal_guards)

    # 3. Evaluate exact-oracle rows.
    exact_rows = _evaluate_exact_oracles(out_dir, probe_path, expectations)
    exact_passed = sum(1 for item in exact_rows if item["passed"])
    exact_total = len(exact_rows)

    expected_row_ids = expectations["exact_oracle_rows"]
    observed_row_ids = [item["id"] for item in exact_rows]
    if observed_row_ids != expected_row_ids:
        raise RuntimeError(
            f"exact-oracle row IDs differ: observed={observed_row_ids}, "
            f"expected={expected_row_ids}"
        )

    outcome = (
        "VOID"
        if fatal_passed != fatal_total
        else (
            "PASS"
            if refusal_passed == refusal_total and exact_passed == exact_total
            else "FAIL"
        )
    )

    payload = {
        "schema": "simllm-structural-wqe-bookkeeping-results-v1",
        "study_id": "structural_wqe_bookkeeping_v1",
        "task_id": "CORE-9",
        "outcome": outcome,
        "pre_registered": True,
        "calibration_claim": False,
        "expectations_sha256": hashlib.sha256(
            EXPECTATIONS_PATH.read_bytes()
        ).hexdigest(),
        "evidence_classes": {
            "scored_refusal_controls": {
                "passed": refusal_passed,
                "total": refusal_total,
                "families": refusal_families,
            },
            "fatal_guards": {
                "passed": fatal_passed,
                "total": fatal_total,
                "guards": fatal_guards,
            },
            "exact_oracle_rows": {
                "passed": exact_passed,
                "total": exact_total,
                "rows": exact_rows,
            },
        },
    }
    results_path = out_dir / "results.json"
    results_bytes = (
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    results_path.write_bytes(results_bytes)
    print(
        f"outcome={outcome} refusals={refusal_passed}/{refusal_total} "
        f"fatal_guards={fatal_passed}/{fatal_total} "
        f"exact_oracles={exact_passed}/{exact_total} "
        f"results_sha256={hashlib.sha256(results_bytes).hexdigest()}"
    )
    if outcome != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
