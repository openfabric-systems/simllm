"""Unit tests for BACK-11 QP lifecycle compatibility migration and expectations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from simllm.backends import (
    project_rnic_bookkeeping_to_ledger,
    rnic_bookkeeping_projection_from_json,
)
from simllm.core.bookkeeping import (
    BOOKKEEPING_V3_SCHEMA,
    structural_wqe_projections,
    validate_bookkeeping_ledger,
)
from simllm.core.bookkeeping_io import (
    bookkeeping_ledger_v3_from_json,
    bookkeeping_ledger_v3_to_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_back11_expectations_and_host_memory_byte_locks_match():
    exp_path = REPO_ROOT / "examples" / "rnic_qp_lifecycle_v1" / "expectations.json"
    exp = json.loads(exp_path.read_text(encoding="utf-8"))
    assert exp["owner"] == "BACK-11"
    assert exp["calibration_claim"] is False

    def _lf_sha256(path: Path) -> str:
        return hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()

    g2 = exp["fatal_guards"]["G2_compatibility_ledger_and_host_memory_byte_locks"]
    hm_h = REPO_ROOT / "simllm" / "backends" / "rnic" / "include" / "simllm" / "rnic" / "host_memory.h"
    hm_cpp = REPO_ROOT / "simllm" / "backends" / "rnic" / "src" / "host_memory.cpp"
    sr_h = REPO_ROOT / "simllm" / "backends" / "rnic" / "include" / "simllm" / "rnic" / "session_record.h"
    assert _lf_sha256(hm_h) == g2["host_memory_h_sha256"]
    assert _lf_sha256(hm_cpp) == g2["host_memory_cpp_sha256"]
    assert _lf_sha256(sr_h) == g2["session_record_h_sha256"]


def test_migrated_qp_compatibility_v1_bookkeeping_projects_to_v3():
    payload = {
        "authority": "SimllmNativeRnicSession",
        "hardware_config_sha256": "b" * 64,
        "hardware_mode": "structural",
        "schema": "simllm-rnic-bookkeeping-v1",
        "session_id": "back11-unit-mig",
        "wqes": [
            {
                "completion_status": "success",
                "cq_consume_sequence": 1,
                "cq_id": 1,
                "cq_producer_index": 0,
                "cqe_sequence": 1,
                "destination": 1,
                "flow_id": 1001,
                "flow_tag": 0,
                "key": {
                    "endpoint": 0,
                    "post_sequence": 1,
                    "session_id": "back11-unit-mig",
                    "wq_id": 1,
                    "wq_kind": "send",
                },
                "opcode": "send",
                "payload_bytes": 1024,
                "qpn": 19,
                "signaled": True,
                "source": 0,
                "state": "completed",
                "timeline": {
                    "admitted_at_ps": 160,
                    "cqe_visible_at_ps": 370,
                    "doorbell_seen_at_ps": 120,
                    "doorbelled_at_ps": 110,
                    "first_packet_at_ps": None,
                    "last_packet_at_ps": None,
                    "network_accepted_at_ps": 160,
                    "network_outcome_at_ps": 360,
                    "polled_at_ps": 400,
                    "posted_at_ps": 100,
                    "qpc_ready_at_ps": 150,
                    "sq_reclaimed_at_ps": 400,
                    "transport_retired_at_ps": 360,
                    "wqe_fetch_begin_at_ps": 130,
                    "wqe_fetch_end_at_ps": 140,
                },
                "transport_kind": "dcqcn",
                "transport_object_id": 1900,
                "wqe_id": 1,
                "wr_id": 501,
            }
        ],
    }
    proj = rnic_bookkeeping_projection_from_json(payload)
    ledger = project_rnic_bookkeeping_to_ledger(proj)
    validate_bookkeeping_ledger(ledger)
    wire = bookkeeping_ledger_v3_to_json(ledger)
    assert wire["schema"] == BOOKKEEPING_V3_SCHEMA
    assert bookkeeping_ledger_v3_from_json(wire) == ledger
    assert len(structural_wqe_projections(ledger)) == 1
