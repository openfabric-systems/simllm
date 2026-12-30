"""Unit tests for BACK-9 structural RDMA work-queue v2 -> v3 projection."""

from __future__ import annotations

import copy

import pytest

from simllm.backends import (
    RNIC_BOOKKEEPING_V2_SCHEMA,
    project_rnic_bookkeeping_to_ledger,
    rnic_bookkeeping_projection_from_json,
)
from simllm.core.bookkeeping import (
    BOOKKEEPING_V3_SCHEMA,
    SqReclaimReason,
    StructuralCompletionStatus,
    StructuralWqeOpcode,
    StructuralWqKind,
    structural_wqe_projections,
    validate_bookkeeping_ledger,
)
from simllm.core.bookkeeping_io import (
    bookkeeping_ledger_v3_from_json,
    bookkeeping_ledger_v3_to_json,
)

_DIGEST = "a" * 64


def _v2_fixture() -> dict[str, object]:
    return {
        "authority": "SimllmNativeRnicSession",
        "hardware_config_sha256": _DIGEST,
        "hardware_mode": "structural",
        "rx_matches": [
            {
                "matched_at_ps": 1200,
                "matched_bytes": 512,
                "matched_qpn": 301,
                "receive_key": {
                    "endpoint": 1,
                    "post_sequence": 1,
                    "session_id": "back9-unit",
                    "wq_id": 1,
                    "wq_kind": "shared_receive",
                },
                "send_key": {
                    "endpoint": 0,
                    "post_sequence": 2,
                    "session_id": "back9-unit",
                    "wq_id": 1,
                    "wq_kind": "send",
                },
            }
        ],
        "schema": RNIC_BOOKKEEPING_V2_SCHEMA,
        "session_id": "back9-unit",
        "wqes": [
            {
                "completion_status": "success",
                "cq_consume_sequence": 1,
                "cq_id": 20,
                "cq_producer_index": 0,
                "cqe_sequence": 1,
                "destination": 0,
                "fence": False,
                "flow_id": 0,
                "flow_tag": 0,
                "inline_data": False,
                "key": {
                    "endpoint": 1,
                    "post_sequence": 1,
                    "session_id": "back9-unit",
                    "wq_id": 1,
                    "wq_kind": "shared_receive",
                },
                "opcode": "recv",
                "payload_bytes": 4096,
                "qpn": None,
                "reclaimed_by_post_sequence": None,
                "signaled": True,
                "source": 1,
                "sq_reclaim_reason": None,
                "state": "completed",
                "timeline": {
                    "admitted_at_ps": None,
                    "cqe_visible_at_ps": 1250,
                    "derived_start_latency_ps": None,
                    "doorbell_seen_at_ps": None,
                    "doorbelled_at_ps": None,
                    "first_packet_at_ps": None,
                    "ibverbs_entry_at_ps": None,
                    "last_packet_at_ps": None,
                    "matched_at_ps": 1200,
                    "network_accepted_at_ps": None,
                    "network_outcome_at_ps": 1200,
                    "polled_at_ps": 1400,
                    "posted_at_ps": 0,
                    "qpc_ready_at_ps": None,
                    "reclaimed_at_ps": 1400,
                    "sq_reclaimed_at_ps": None,
                    "transport_retired_at_ps": 1200,
                    "wqe_fetch_begin_at_ps": None,
                    "wqe_fetch_end_at_ps": None,
                },
                "transport_kind": "none",
                "transport_object_id": 0,
                "wqe_id": 1,
                "wqebb_count": 1,
                "wr_id": 701,
            },
            {
                "completion_status": "success",
                "cq_consume_sequence": None,
                "cq_id": 10,
                "cq_producer_index": None,
                "cqe_sequence": None,
                "destination": 1,
                "fence": False,
                "flow_id": 11,
                "flow_tag": 0,
                "inline_data": True,
                "key": {
                    "endpoint": 0,
                    "post_sequence": 1,
                    "session_id": "back9-unit",
                    "wq_id": 1,
                    "wq_kind": "send",
                },
                "opcode": "rdma_write",
                "payload_bytes": 128,
                "qpn": 101,
                "reclaimed_by_post_sequence": 2,
                "signaled": False,
                "source": 0,
                "sq_reclaim_reason": "later_signaled_cq_poll",
                "state": "reclaimed",
                "timeline": {
                    "admitted_at_ps": 250,
                    "cqe_visible_at_ps": None,
                    "derived_start_latency_ps": 220,
                    "doorbell_seen_at_ps": 150,
                    "doorbelled_at_ps": 100,
                    "first_packet_at_ps": 300,
                    "ibverbs_entry_at_ps": 80,
                    "last_packet_at_ps": 320,
                    "matched_at_ps": None,
                    "network_accepted_at_ps": 250,
                    "network_outcome_at_ps": 900,
                    "polled_at_ps": None,
                    "posted_at_ps": 100,
                    "qpc_ready_at_ps": 230,
                    "reclaimed_at_ps": 1400,
                    "sq_reclaimed_at_ps": 1400,
                    "transport_retired_at_ps": 900,
                    "wqe_fetch_begin_at_ps": 150,
                    "wqe_fetch_end_at_ps": 210,
                },
                "transport_kind": "none",
                "transport_object_id": 0,
                "wqe_id": 2,
                "wqebb_count": 3,
                "wr_id": 801,
            },
            {
                "completion_status": "success",
                "cq_consume_sequence": 1,
                "cq_id": 10,
                "cq_producer_index": 0,
                "cqe_sequence": 1,
                "destination": 1,
                "fence": True,
                "flow_id": 12,
                "flow_tag": 0,
                "inline_data": False,
                "key": {
                    "endpoint": 0,
                    "post_sequence": 2,
                    "session_id": "back9-unit",
                    "wq_id": 1,
                    "wq_kind": "send",
                },
                "opcode": "send_with_imm",
                "payload_bytes": 512,
                "qpn": 101,
                "reclaimed_by_post_sequence": None,
                "signaled": True,
                "source": 0,
                "sq_reclaim_reason": "signaled_cq_poll",
                "state": "completed",
                "timeline": {
                    "admitted_at_ps": 920,
                    "cqe_visible_at_ps": 1250,
                    "derived_start_latency_ps": 850,
                    "doorbell_seen_at_ps": 150,
                    "doorbelled_at_ps": 100,
                    "first_packet_at_ps": 950,
                    "ibverbs_entry_at_ps": None,
                    "last_packet_at_ps": 1150,
                    "matched_at_ps": 1200,
                    "network_accepted_at_ps": 920,
                    "network_outcome_at_ps": 1200,
                    "polled_at_ps": 1400,
                    "posted_at_ps": 100,
                    "qpc_ready_at_ps": 240,
                    "reclaimed_at_ps": 1400,
                    "sq_reclaimed_at_ps": 1400,
                    "transport_retired_at_ps": 1200,
                    "wqe_fetch_begin_at_ps": 210,
                    "wqe_fetch_end_at_ps": 220,
                },
                "transport_kind": "none",
                "transport_object_id": 0,
                "wqe_id": 3,
                "wqebb_count": 1,
                "wr_id": 802,
            },
            {
                "completion_status": "success",
                "cq_consume_sequence": None,
                "cq_id": 10,
                "cq_producer_index": None,
                "cqe_sequence": None,
                "destination": 1,
                "fence": False,
                "flow_id": 13,
                "flow_tag": 0,
                "inline_data": True,
                "key": {
                    "endpoint": 0,
                    "post_sequence": 1,
                    "session_id": "back9-unit",
                    "wq_id": 2,
                    "wq_kind": "send",
                },
                "opcode": "rdma_write",
                "payload_bytes": 64,
                "qpn": 102,
                "reclaimed_by_post_sequence": None,
                "signaled": False,
                "source": 0,
                "sq_reclaim_reason": "qp_teardown",
                "state": "reclaimed",
                "timeline": {
                    "admitted_at_ps": 1520,
                    "cqe_visible_at_ps": None,
                    "derived_start_latency_ps": None,
                    "doorbell_seen_at_ps": 1510,
                    "doorbelled_at_ps": 1500,
                    "first_packet_at_ps": None,
                    "ibverbs_entry_at_ps": None,
                    "last_packet_at_ps": None,
                    "matched_at_ps": None,
                    "network_accepted_at_ps": 1520,
                    "network_outcome_at_ps": 1600,
                    "polled_at_ps": None,
                    "posted_at_ps": 1500,
                    "qpc_ready_at_ps": None,
                    "reclaimed_at_ps": 1700,
                    "sq_reclaimed_at_ps": 1700,
                    "transport_retired_at_ps": 1600,
                    "wqe_fetch_begin_at_ps": 1510,
                    "wqe_fetch_end_at_ps": 1515,
                },
                "transport_kind": "none",
                "transport_object_id": 0,
                "wqe_id": 4,
                "wqebb_count": 1,
                "wr_id": 901,
            },
        ],
    }


def test_rnic_bookkeeping_v2_reconciles_srq_shared_cq_and_reclaim_reasons():
    projection = rnic_bookkeeping_projection_from_json(_v2_fixture())
    assert projection.schema == RNIC_BOOKKEEPING_V2_SCHEMA
    assert len(projection.wqes) == 4
    assert len(projection.rx_matches) == 1
    assert projection.wqes[1].timeline.derived_start_latency_ps == 220
    assert projection.wqes[2].timeline.ibverbs_entry_at_ps is None
    assert projection.wqes[2].timeline.derived_start_latency_ps == 850

    ledger = project_rnic_bookkeeping_to_ledger(projection)
    validate_bookkeeping_ledger(ledger)
    wire = bookkeeping_ledger_v3_to_json(ledger)
    assert wire["schema"] == BOOKKEEPING_V3_SCHEMA
    assert bookkeeping_ledger_v3_from_json(wire) == ledger

    states = {s.key: s for s in structural_wqe_projections(ledger)}
    assert len(states) == 4
    srq_state = next(
        s for k, s in states.items() if k.wq_kind is StructuralWqKind.SHARED_RECEIVE
    )
    assert srq_state.record.qpn is None
    assert srq_state.matched_qpn == 301
    assert srq_state.matched_bytes == 512
    assert srq_state.completion_status is StructuralCompletionStatus.SUCCESS

    unsig_later = next(
        s
        for k, s in states.items()
        if k.wq_kind is StructuralWqKind.SEND and k.wq_id == 1 and k.post_sequence == 1
    )
    assert unsig_later.record.opcode is StructuralWqeOpcode.RDMA_WRITE
    assert unsig_later.reclaim_reason is SqReclaimReason.LATER_SIGNALED_CQ_POLL
    assert unsig_later.reclaimed_by_key is not None
    assert unsig_later.reclaimed_by_key.post_sequence == 2
    assert unsig_later.cqe_visible_at_ps is None

    unsig_teardown = next(
        s
        for k, s in states.items()
        if k.wq_kind is StructuralWqKind.SEND and k.wq_id == 2
    )
    assert unsig_teardown.reclaim_reason is SqReclaimReason.QP_TEARDOWN


@pytest.mark.parametrize(
    "mutator,match",
    [
        (
            lambda payload: payload["wqes"][0].update(qpn=301),
            "SRQ receive WQE cannot pre-bind QPN",
        ),
        (
            lambda payload: payload["wqes"][1]["timeline"].update(
                ibverbs_entry_at_ps=200
            ),
            "ibverbs_entry_at_ps cannot postdate",
        ),
        (
            lambda payload: payload["wqes"][2]["timeline"].update(
                derived_start_latency_ps=999
            ),
            "derived_start_latency_ps disagrees",
        ),
        (
            lambda payload: payload["rx_matches"][0].update(matched_bytes=9999),
            "payload length mismatch",
        ),
    ],
)
def test_rnic_bookkeeping_v2_rejects_invariant_violations(mutator, match):
    bad = copy.deepcopy(_v2_fixture())
    mutator(bad)
    with pytest.raises(ValueError, match=match):
        rnic_bookkeeping_projection_from_json(bad)
