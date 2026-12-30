"""Unit tests for BACK-51 GPU-to-GPU peer fabric route and DMA observation projection."""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

import pytest

from simllm.backends.composed_rnic import (
    ComposedRnicDmaObservations,
    ComposedRnicObservationError,
    ComposedRnicSession,
)
from simllm.backends.rnic_records import rnic_session_config_from_json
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
from tests.test_rnic_effective_hardware_second_device import (
    _base_v3_second_device,
    _wrap_config,
)


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def _base_v3_gpu_session_config() -> dict[str, Any]:
    return _wrap_config(_base_v3_second_device())


def test_effective_hardware_accepts_optional_active_peer_routes() -> None:
    disabled = _base_v3_gpu_session_config()
    parsed_disabled = rnic_session_config_from_json(disabled)
    assert parsed_disabled.effective_hardware is not None
    assert (
        "peer_route"
        not in parsed_disabled.effective_hardware["dma"]["gpu_devices"][0]
    )

    digests = {parsed_disabled.hardware_config_sha256}
    for route in ("pcie_switch_p2p", "dedicated_scale_up_port"):
        candidate = _base_v3_gpu_session_config()
        candidate["effective_hardware"]["dma"]["gpu_devices"][0][
            "peer_route"
        ] = route
        candidate["hardware_config_sha256"] = _canonical_sha256(
            candidate["effective_hardware"]
        )
        parsed = rnic_session_config_from_json(candidate)
        assert parsed.effective_hardware is not None
        assert (
            parsed.effective_hardware["dma"]["gpu_devices"][0]["peer_route"]
            == route
        )
        digests.add(parsed.hardware_config_sha256)

    assert len(digests) == 3


@pytest.mark.parametrize(
    "bad_route",
    ["disabled", "", "nvlink_mesh", 1, True, None],
)
def test_effective_hardware_rejects_disabled_or_malformed_peer_route(
    bad_route: Any,
) -> None:
    candidate = _base_v3_gpu_session_config()
    candidate["effective_hardware"]["dma"]["gpu_devices"][0][
        "peer_route"
    ] = bad_route
    if isinstance(bad_route, str) and bad_route.isascii():
        candidate["hardware_config_sha256"] = _canonical_sha256(
            candidate["effective_hardware"]
        )
    with pytest.raises((TypeError, ValueError)):
        rnic_session_config_from_json(candidate)


def test_composed_rnic_accepts_gpu_p2p_direct_dma_observation_arm() -> None:
    payload = 4096
    p2p_stage_ps = 75_539
    admit_ps = p2p_stage_ps + 80_811
    wire_done_ps = admit_ps + 81_920
    cqe_done_ps = wire_done_ps + 2_223
    obs_doc = {
        "schema": "simllm-rnic-dma-observations-v1",
        "factory": "htsim",
        "network_abi_version": 1,
        "single_wqe": [
            {
                "cell_family": "dma",
                "payload_bytes": payload,
                "link_rate_gbps": 400,
                "doorbell_service_ps": 0,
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
                "dma_evidence": {
                    "arm": "gpu_p2p_direct",
                    "lane_count": 16,
                    "host_endpoint_id": 4000,
                    "nic_endpoint_id": 4001,
                    "gpu_endpoint_id": 4003,
                    "payload_completer_endpoint_id": 4003,
                    "payload_completer_kind": "gpu",
                    "staging_transfers": 1,
                    "staging_completed_ps": p2p_stage_ps,
                    "staging_link_bytes": 8960,
                    "pcie_transactions": 9,
                    "gpu_completer_useful_bytes": 2 * payload,
                    "gpu_requester_useful_bytes": payload,
                    "nic_requester_useful_bytes": 4568,
                    "host_completer_useful_bytes": 472,
                    "attributed_requester_transactions": 9,
                    "attributed_completer_transactions": 9,
                },
                "port": {
                    "issued": [
                        {
                            "token": 1,
                            "wqe_id": 1,
                            "accepted_at_ps": admit_ps,
                            "port_tx_at_ps": admit_ps,
                            "payload_bytes": payload,
                        }
                    ],
                    "terminals": [
                        {
                            "token": 1,
                            "wqe_id": 1,
                            "kind": "delivered",
                            "at_ps": wire_done_ps,
                        }
                    ],
                    "live_tokens": [],
                },
                "wqes": [
                    {
                        "ordinal": 0,
                        "wqe_id": 1,
                        "eligible_at_ps": admit_ps,
                        "network_accepted_at_ps": admit_ps,
                        "port_tx_at_ps": admit_ps,
                        "terminal_kind": "delivered",
                        "terminal_at_ps": wire_done_ps,
                        "cqe_status": "success",
                        "cqe_visible_at_ps": cqe_done_ps,
                        "polled_at_ps": cqe_done_ps,
                    }
                ],
                "cqe_order": [1],
                "jct_ps": cqe_done_ps,
            }
        ],
        "fifo": [],
    }
    parsed = ComposedRnicDmaObservations.from_json(obs_doc)
    cell = parsed.single_wqe[("gpu_p2p_direct", payload, 16, 400)]

    clock = VirtualClock(5_000)
    reducer = CompletionReducer(clock)
    session = ComposedRnicSession(cell, session_id="p2p-unit")
    runtime = CoarseDeviceRuntime(
        CoarseDeviceProfile(
            gpus_per_node=8,
            rnics_per_node=8,
            rnic_rate_bps=400_000_000_000,
            nvlink_rate_bps=100_000_000_000,
            launch_service_ps=0,
            control_service_ps=0,
            nccl_channel_service_ps=0,
            completion_delivery_ps=0,
            copy_engines=(),
            goal_base_tag=1000,
        ),
        authority_mode=RnicAuthorityMode.STRUCTURAL,
        native_session=session,
    )
    graph = ExecutionGraph(
        execution_id="req-step-0",
        step_index=0,
        released_at_ps=clock.now_ps,
        operations=(
            ExecutionOperation(
                operation_id="op-0",
                rank=0,
                logical_queue="dma-0",
                work=ControlWork(
                    message="send-0",
                    destination_ranks=(8,),
                    payload_bytes=payload,
                    mode=ControlMode.SYNCHRONOUS,
                ),
                correlation=OperationCorrelation(request_ids=("req-0",)),
            ),
        ),
        completion_operation_ids=("op-0",),
    )
    execution = runtime.execute(graph)
    assert runtime.last_report is not None
    step = reducer.reduce(
        StepRecord(
            step_index=0,
            virtual_time_ps=5_000,
            scheduled=[ScheduledRequest("req-0", RequestPhase.PREFILL, 1)],
            num_sampled=1,
            sampled_request_ids=["req-0"],
        ),
        graph,
        execution,
        runtime.last_report,
    )
    assert step.step_latency_ps == cqe_done_ps
    assert reducer.latest_request_metrics[0].ttft_ps == cqe_done_ps

    bad_doc = copy.deepcopy(obs_doc)
    bad_doc["single_wqe"][0]["dma_evidence"][
        "gpu_completer_useful_bytes"
    ] = payload
    with pytest.raises(ComposedRnicObservationError):
        ComposedRnicDmaObservations.from_json(bad_doc)
