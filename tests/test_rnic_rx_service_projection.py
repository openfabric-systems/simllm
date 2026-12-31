"""Unit and pre-registration checks for BACK-76 declared receive service projection."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from simllm.backends.composed_rnic import (
    TIER_A_RX_SERVICE_OBSERVATION_SCHEMA,
    ComposedRnicObservationError,
    ComposedRnicRxServiceObservations,
    ComposedRnicSession,
    DeclaredRxServiceConfig,
)
from simllm.backends.rnic_records import (
    rnic_session_config_from_json,
    validate_effective_hardware_config,
)
from simllm.core import (
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CompletionReducer,
    ControlMode,
    ControlWork,
    ExecutionGraph,
    ExecutionOperation,
    OperationCorrelation,
    RequestPhase,
    RnicAuthorityMode,
    ScheduledRequest,
    StepRecord,
    VirtualClock,
)
from simllm.core.authority import check_completion_event_projection

ROOT = Path(__file__).resolve().parents[1]
STUDY_DIR = ROOT / "examples" / "rnic_rx_service_projection_v1"
EXPECTED_FROZEN_SHA256 = (
    "2b3a1559a0c5b50dabca29df3693a2410ded84dd60abbbdbe7a9165aa1abf7d9"
)


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _canonical_sha256(value: dict[str, Any]) -> str:
    raw = json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def _effective_v1(receive_service: dict[str, Any] | None) -> dict[str, Any]:
    network: dict[str, Any] = {"enabled": True}
    if receive_service is not None:
        network["receive_service"] = receive_service
    return {
        "dma": {"enabled": False},
        "network": network,
        "qpc": {"enabled": False},
        "schema": "simllm-rnic-effective-hardware-v1",
        "work_queue": {
            "cq_depth": 16,
            "cqe_write_service_ps": 1000,
            "doorbell_service_ps": 1000,
            "scheduler_service_ps": 0,
            "sq_depth": 16,
            "wqe_fetch_service_ps": 0,
        },
    }


def _session_record_dict(
    session_id: str, receive_service: dict[str, Any] | None
) -> dict[str, Any]:
    eff = _effective_v1(receive_service)
    return {
        "authority": "SimllmNativeRnicSession",
        "effective_hardware": eff,
        "hardware_config_sha256": _canonical_sha256(eff),
        "hardware_mode": "structural",
        "schema": "simllm-rnic-session-config-v1",
        "session_id": session_id,
        "transport_policy": "rnic-rx-service-projection",
    }


def _synthetic_rx_cell(
    cell_id: str,
    *,
    beat_bytes: int = 128,
    drain_bps: int = 160_000_000_000,
    last_debit_ps: int = 7500,
) -> dict[str, Any]:
    declared = DeclaredRxServiceConfig(
        beat_bytes=beat_bytes,
        period_ps=5000,
        phase_ps=2500,
        token_capacity_bytes=4224,
        drain_bps=drain_bps,
        ingress_bytes=262016,
    )
    svc_dict = declared.to_effective_hardware_dict()
    sess_cfg = _session_record_dict(cell_id, svc_dict)
    first_rx = 6200
    beats = 2 if beat_bytes == 64 else 1
    first_debit = last_debit_ps - (beats - 1) * 5000
    terminal = last_debit_ps + 1800
    completed = terminal + 1000
    return {
        "cell_family": "rx_serialized",
        "payload_bytes": 21,
        "link_rate_gbps": 200,
        "doorbell_service_ps": 1000,
        "authority": {
            "mode": "structural",
            "native_session_constructed": 1,
            "native_posts": 1,
            "legacy_ledger_constructed": 0,
            "legacy_posts": 0,
            "legacy_mutations": 0,
        },
        "device": {
            "counters": {
                "posted_wqes": 1,
                "network_accepted": 1,
                "network_delivered": 1,
                "network_dropped": 0,
            },
            "has_pending_physical_work": False,
            "occupied_sq_entries": 0,
            "completion_queue_depth": 0,
            "unpublished_wqes": 0,
            "fatal": False,
        },
        "rx_service_evidence": {
            "cell_id": cell_id,
            "mode": "serialized_packet_beats",
            "effective_hardware_sha256": sess_cfg["hardware_config_sha256"],
            "session_config": sess_cfg,
            "declared_service": svc_dict,
            "mtu_bytes": 4096,
            "one_way_wire_ps": 1800,
            "cqe_write_service_ps": 1000,
            "total_service_beat_events": beats,
            "responder_packets_admitted": 1,
            "responder_wire_bytes_admitted": 85,
            "responder_high_watermark_bytes": 85,
            "responder_final_occupancy_bytes": 0,
            "responder_has_pending_service": False,
            "wqe_timelines": [
                {
                    "ordinal": 0,
                    "wqe_id": 1,
                    "first_rx_at_ps": first_rx,
                    "last_rx_at_ps": first_rx,
                    "first_service_debit_ps": first_debit,
                    "last_service_debit_ps": last_debit_ps,
                    "rx_service_drain_span_ps": last_debit_ps - first_rx,
                    "service_beat_events": beats,
                }
            ],
        },
        "port": {
            "issued": [
                {
                    "token": 1,
                    "wqe_id": 1,
                    "accepted_at_ps": 1000,
                    "port_tx_at_ps": 1000,
                    "payload_bytes": 21,
                }
            ],
            "terminals": [
                {
                    "token": 1,
                    "wqe_id": 1,
                    "kind": "delivered",
                    "at_ps": terminal,
                }
            ],
            "live_tokens": [],
            "packet_events": [
                {
                    "attempt_token": 1000001,
                    "extent_token": 1,
                    "wqe_id": 1,
                    "event_kind": "packet_tx_started",
                    "event_time_ps": 1000,
                    "extent_index": 0,
                    "packet_index": 0,
                    "transmission_attempt": 0,
                    "payload_offset_bytes": 0,
                    "payload_bytes": 21,
                    "wire_bytes": 85,
                    "packet_kind": "data",
                },
                {
                    "attempt_token": 1000001,
                    "extent_token": 1,
                    "wqe_id": 1,
                    "event_kind": "packet_tx_finished",
                    "event_time_ps": 4400,
                    "extent_index": 0,
                    "packet_index": 0,
                    "transmission_attempt": 0,
                    "payload_offset_bytes": 0,
                    "payload_bytes": 21,
                    "wire_bytes": 85,
                    "packet_kind": "data",
                },
                {
                    "attempt_token": 1000001,
                    "extent_token": 1,
                    "wqe_id": 1,
                    "event_kind": "packet_rx_arrived",
                    "event_time_ps": first_rx,
                    "extent_index": 0,
                    "packet_index": 0,
                    "transmission_attempt": 0,
                    "payload_offset_bytes": 0,
                    "payload_bytes": 21,
                    "wire_bytes": 85,
                    "packet_kind": "data",
                },
                {
                    "attempt_token": 1000001,
                    "extent_token": 1,
                    "wqe_id": 1,
                    "event_kind": "delivered",
                    "event_time_ps": terminal,
                    "extent_index": 0,
                    "packet_index": 0,
                    "transmission_attempt": 0,
                    "payload_offset_bytes": 0,
                    "payload_bytes": 21,
                    "wire_bytes": 85,
                    "packet_kind": "data",
                },
            ],
        },
        "wqes": [
            {
                "ordinal": 0,
                "wqe_id": 1,
                "eligible_at_ps": 1000,
                "network_accepted_at_ps": 1000,
                "port_tx_at_ps": 1000,
                "terminal_kind": "delivered",
                "terminal_at_ps": terminal,
                "cqe_status": "success",
                "cqe_visible_at_ps": completed,
                "polled_at_ps": completed,
                "first_packet_at_ps": 1000,
                "last_packet_at_ps": 1000,
                "first_rx_at_ps": first_rx,
                "last_rx_at_ps": first_rx,
            }
        ],
        "cqe_order": [1],
        "jct_ps": completed,
    }


def test_declared_rx_service_effective_hardware_sensitivity_and_refusals() -> None:
    absent_eff, absent_sha = validate_effective_hardware_config(_effective_v1(None))
    assert "receive_service" not in absent_eff["network"]

    base = DeclaredRxServiceConfig(
        beat_bytes=64,
        period_ps=5000,
        phase_ps=2500,
        token_capacity_bytes=4224,
        drain_bps=160_000_000_000,
        ingress_bytes=262016,
    )
    variants = [
        base.to_effective_hardware_dict(),
        {**base.to_effective_hardware_dict(), "beat_bytes": 128},
        {**base.to_effective_hardware_dict(), "period_ps": 10000},
        {**base.to_effective_hardware_dict(), "phase_ps": 1250},
        {**base.to_effective_hardware_dict(), "token_capacity_bytes": 128},
        {**base.to_effective_hardware_dict(), "drain_bps": 96_600_000_000},
        {**base.to_effective_hardware_dict(), "ingress_bytes": 16384},
    ]
    digests = {validate_effective_hardware_config(_effective_v1(v))[1] for v in variants}
    assert len(digests) == 7
    assert absent_sha not in digests
    parsed_session = rnic_session_config_from_json(
        _session_record_dict("base-rx", base.to_effective_hardware_dict())
    )
    assert parsed_session.hardware_config_sha256 in digests

    with pytest.raises(ValueError, match="ready_semantics"):
        DeclaredRxServiceConfig(
            beat_bytes=64,
            period_ps=5000,
            phase_ps=2500,
            token_capacity_bytes=4224,
            drain_bps=160_000_000_000,
            ready_semantics="backpressured",
        )
    with pytest.raises(ValueError, match="phase_ps"):
        DeclaredRxServiceConfig(
            beat_bytes=64,
            period_ps=5000,
            phase_ps=5000,
            token_capacity_bytes=4224,
            drain_bps=160_000_000_000,
        )
    disabled_net = _effective_v1(base.to_effective_hardware_dict())
    disabled_net["network"]["enabled"] = False
    with pytest.raises(ValueError, match="requires network.enabled"):
        validate_effective_hardware_config(disabled_net)


def test_rx_service_observations_projection_and_separation_guard() -> None:
    doc = {
        "schema": TIER_A_RX_SERVICE_OBSERVATION_SCHEMA,
        "factory": "htsim",
        "network_abi_version": 2,
        "cells": [
            _synthetic_rx_cell("w64_160g", beat_bytes=64, last_debit_ps=12500),
            _synthetic_rx_cell("w128_160g", beat_bytes=128, last_debit_ps=7500),
        ],
        "hash_records": {
            "absent": _session_record_dict("absent", None),
        },
    }
    parsed = ComposedRnicRxServiceObservations.from_json(doc)
    profile = CoarseDeviceProfile(
        gpus_per_node=8,
        rnics_per_node=8,
        rnic_rate_bps=200_000_000_000,
        nvlink_rate_bps=100_000_000_000,
        launch_service_ps=0,
        control_service_ps=0,
        nccl_channel_service_ps=0,
        completion_delivery_ps=0,
        copy_engines=(),
        goal_base_tag=1000,
    )

    metrics_by_cell: dict[str, tuple[int, int]] = {}
    for cid in ("w64_160g", "w128_160g"):
        cell = parsed.cells[cid]
        clock = VirtualClock(7000)
        reducer = CompletionReducer(clock)
        session = ComposedRnicSession(cell, session_id=cid)
        runtime = CoarseDeviceRuntime(
            profile,
            authority_mode=RnicAuthorityMode.STRUCTURAL,
            native_session=session,
        )
        for step_idx in range(3):
            phase = RequestPhase.PREFILL if step_idx == 0 else RequestPhase.DECODE
            rec = StepRecord(
                step_index=step_idx,
                virtual_time_ps=clock.now_ps,
                scheduled=[ScheduledRequest("req-0", phase, 1)],
                num_sampled=1,
                sampled_request_ids=["req-0"],
            )
            op = ExecutionOperation(
                operation_id="rx-wqe-0",
                rank=0,
                logical_queue="rx-control-0",
                work=ControlWork(
                    message="rx-send-0",
                    destination_ranks=(8,),
                    payload_bytes=21,
                    mode=ControlMode.SYNCHRONOUS,
                ),
                correlation=OperationCorrelation(request_ids=("req-0",)),
            )
            graph = ExecutionGraph(
                execution_id=f"{cid}-step-{step_idx}",
                step_index=step_idx,
                released_at_ps=clock.now_ps,
                operations=(op,),
                completion_operation_ids=("rx-wqe-0",),
            )
            ex = runtime.execute(graph)
            rep = runtime.last_report
            assert rep is not None
            check_completion_event_projection(graph, ex, rep)
            reducer.reduce(rec, graph, ex, rep)
        m = reducer.latest_request_metrics[0]
        assert m.ttft_ps is not None and m.tpot_ps is not None
        metrics_by_cell[cid] = (m.ttft_ps, int(m.tpot_ps))

    assert metrics_by_cell["w128_160g"] == (10300, 10300)
    assert metrics_by_cell["w64_160g"] == (15300, 15300)

    # Conflating component drain with transport delivery fails closed.
    conflated = copy.deepcopy(doc)
    c0 = conflated["cells"][1]
    c0["wqes"][0]["terminal_at_ps"] = 7500
    c0["port"]["terminals"][0]["at_ps"] = 7500
    c0["port"]["packet_events"][-1]["event_time_ps"] = 7500
    with pytest.raises(ComposedRnicObservationError, match="conflates component drain"):
        ComposedRnicRxServiceObservations.from_json(conflated)


def test_rnic_rx_service_projection_frozen_expectations_and_results() -> None:
    exp_path = STUDY_DIR / "expectations.json"
    assert _lf_sha256(exp_path) == EXPECTED_FROZEN_SHA256
    payload = json.loads(exp_path.read_text(encoding="utf-8"))
    assert payload["tasks"] == ["BACK-76"]
    assert len(payload["fatal_guards"]) == 6
    assert len(payload["exact_oracles"]) == 5
    assert len(payload["prospective_behavioral"]) == 4
    assert len(payload["refusal_controls"]) == 8

    res_path = STUDY_DIR / "results.json"
    if not res_path.is_file():
        return
    res = json.loads(res_path.read_text(encoding="utf-8"))
    assert res["verdict"] == "PASS"
    assert res["void"] is False
    assert res["calibration_claim"] is False
    assert res["expectations_sha256"] == EXPECTED_FROZEN_SHA256
    assert res["summary"] == {
        "fatal_guards_held": "6/6",
        "exact_oracles_passed": "5/5",
        "prospective_behavioral_passed": "4/4",
        "refusal_controls_passed": "8/8",
    }
