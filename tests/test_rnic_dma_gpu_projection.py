from __future__ import annotations

import copy
import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simllm.backends.composed_rnic import (
    TIER_A_DMA_OBSERVATION_SCHEMA,
    ComposedDmaEvidence,
    ComposedRnicCell,
    ComposedRnicDmaObservations,
    ComposedRnicObservationError,
    ComposedRnicObservations,
    ComposedRnicSession,
    ComposedWqeObservation,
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


def _profile(rate_gbps: int) -> CoarseDeviceProfile:
    return CoarseDeviceProfile(
        gpus_per_node=8,
        rnics_per_node=8,
        rnic_rate_bps=rate_gbps * 1_000_000_000,
        nvlink_rate_bps=100_000_000_000,
        launch_service_ps=0,
        control_service_ps=0,
        nccl_channel_service_ps=0,
        completion_delivery_ps=0,
        copy_engines=(),
        goal_base_tag=1000,
    )


def _graph(
    step_index: int,
    release_ps: int,
    payload_bytes: int,
    wqe_count: int,
    request_id: str = "dma-req",
) -> ExecutionGraph:
    correlation = OperationCorrelation(request_ids=(request_id,))
    operations = tuple(
        ExecutionOperation(
            operation_id=f"dma-wqe-{ordinal}",
            rank=0,
            logical_queue=f"dma-control-{ordinal}",
            work=ControlWork(
                message=f"dma-send-{ordinal}",
                destination_ranks=(8,),
                payload_bytes=payload_bytes,
                mode=ControlMode.SYNCHRONOUS,
            ),
            correlation=correlation,
        )
        for ordinal in range(wqe_count)
    )
    return ExecutionGraph(
        execution_id=f"dma-{payload_bytes}-{wqe_count}-step-{step_index}",
        step_index=step_index,
        released_at_ps=release_ps,
        operations=operations,
        completion_operation_ids=(operations[-1].operation_id,),
    )


def _dma_raw_cell(
    arm: str,
    payload_bytes: int = 4096,
    lane_count: int = 16,
    rate_gbps: int = 200,
) -> dict[str, object]:
    staging_ps = 71_094 if arm == "host_bounce" else 0
    admit_ps = 80_811
    eligible_ps = staging_ps + admit_ps
    wire_ps = payload_bytes * 8 * 1000 // rate_gbps
    cqe_ps = 2_223
    terminal_ps = eligible_ps + wire_ps
    completed_ps = terminal_ps + cqe_ps
    is_direct = arm == "gpu_direct"
    return {
        "cell_family": "dma",
        "payload_bytes": payload_bytes,
        "link_rate_gbps": rate_gbps,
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
            "arm": arm,
            "lane_count": lane_count,
            "host_endpoint_id": 4000,
            "nic_endpoint_id": 4001,
            "gpu_endpoint_id": 4002,
            "payload_completer_endpoint_id": 4002 if is_direct else 4000,
            "payload_completer_kind": "gpu" if is_direct else "host",
            "staging_transfers": 0 if is_direct else 1,
            "staging_completed_ps": staging_ps,
            "staging_link_bytes": 0 if is_direct else 4480,
            "pcie_transactions": 10 if is_direct else 11,
            "gpu_completer_useful_bytes": payload_bytes if is_direct else 0,
            "gpu_requester_useful_bytes": 0 if is_direct else payload_bytes,
            "nic_requester_useful_bytes": payload_bytes + 472,
            "host_completer_useful_bytes": 472 if is_direct else 2 * payload_bytes + 472,
            "attributed_requester_transactions": 8 if is_direct else 9,
            "attributed_completer_transactions": 8 if is_direct else 9,
        },
        "port": {
            "issued": [
                {
                    "token": 1,
                    "wqe_id": 1,
                    "accepted_at_ps": eligible_ps,
                    "port_tx_at_ps": eligible_ps,
                    "payload_bytes": payload_bytes,
                }
            ],
            "terminals": [
                {
                    "token": 1,
                    "wqe_id": 1,
                    "kind": "delivered",
                    "at_ps": terminal_ps,
                }
            ],
            "live_tokens": [],
        },
        "wqes": [
            {
                "ordinal": 0,
                "wqe_id": 1,
                "eligible_at_ps": eligible_ps,
                "network_accepted_at_ps": eligible_ps,
                "port_tx_at_ps": eligible_ps,
                "terminal_kind": "delivered",
                "terminal_at_ps": terminal_ps,
                "cqe_status": "success",
                "cqe_visible_at_ps": completed_ps,
                "polled_at_ps": completed_ps,
            }
        ],
        "cqe_order": [1],
        "jct_ps": completed_ps,
    }


def _dma_document() -> dict[str, object]:
    return {
        "schema": TIER_A_DMA_OBSERVATION_SCHEMA,
        "factory": "htsim",
        "network_abi_version": 1,
        "single_wqe": [
            _dma_raw_cell("gpu_direct"),
            _dma_raw_cell("host_bounce"),
        ],
        "fifo": [],
    }


def test_dma_composed_observations_project_two_arm_ttft_and_tpot_delta() -> None:
    observations = ComposedRnicDmaObservations.from_json(_dma_document())
    direct_cell = observations.single_wqe[("gpu_direct", 4096, 16, 200)]
    bounce_cell = observations.single_wqe[("host_bounce", 4096, 16, 200)]

    results = {}
    for arm, cell in (("gpu_direct", direct_cell), ("host_bounce", bounce_cell)):
        clock = VirtualClock(7_000)
        reducer = CompletionReducer(clock)
        session = ComposedRnicSession(cell, session_id=f"dma-{arm}")
        runtime = CoarseDeviceRuntime(
            _profile(cell.link_rate_gbps),
            authority_mode=RnicAuthorityMode.STRUCTURAL,
            native_session=session,
        )
        steps = []
        for step_index in range(3):
            phase = RequestPhase.PREFILL if step_index == 0 else RequestPhase.DECODE
            record = StepRecord(
                step_index=step_index,
                virtual_time_ps=clock.now_ps,
                scheduled=[ScheduledRequest("dma-req", phase, 1)],
                num_sampled=1,
                sampled_request_ids=["dma-req"],
            )
            graph = _graph(step_index, clock.now_ps, 4096, 1)
            execution = runtime.execute(graph)
            assert runtime.last_report is not None
            check_completion_event_projection(graph, execution, runtime.last_report)
            steps.append(reducer.reduce(record, graph, execution, runtime.last_report))
        results[arm] = (steps, reducer.latest_request_metrics[0])

    direct_steps, direct_metric = results["gpu_direct"]
    bounce_steps, bounce_metric = results["host_bounce"]
    assert direct_metric.ttft_ps == 80_811 + 163_840 + 2_223
    assert bounce_metric.ttft_ps == 71_094 + 80_811 + 163_840 + 2_223
    assert bounce_metric.ttft_ps - direct_metric.ttft_ps == 71_094
    assert bounce_metric.tpot_ps == Fraction(bounce_metric.ttft_ps, 1)
    assert direct_metric.tpot_ps == Fraction(direct_metric.ttft_ps, 1)
    assert bounce_metric.tpot_ps - direct_metric.tpot_ps == Fraction(71_094, 1)
    for idx in range(3):
        assert (
            bounce_steps[idx].completed_at_ps - direct_steps[idx].completed_at_ps
            == (idx + 1) * 71_094
        )


def test_dma_and_scalar_family_refusal_controls() -> None:
    # R1: DMA cell with nonzero scalar doorbell service is rejected.
    doc_nonzero_db = _dma_document()
    doc_nonzero_db["single_wqe"][0]["doorbell_service_ps"] = 1000  # type: ignore[index]
    with pytest.raises(ComposedRnicObservationError, match="nonzero scalar doorbell"):
        ComposedRnicDmaObservations.from_json(doc_nonzero_db)

    # R2: DMA cell with zero or pre-staging eligibility is rejected.
    doc_zero_elig = _dma_document()
    wqe0 = doc_zero_elig["single_wqe"][0]["wqes"][0]  # type: ignore[index]
    wqe0["eligible_at_ps"] = 0
    with pytest.raises(ComposedRnicObservationError, match="strictly positive"):
        ComposedRnicDmaObservations.from_json(doc_zero_elig)

    doc_pre_stage = _dma_document()
    bounce_wqe = doc_pre_stage["single_wqe"][1]["wqes"][0]  # type: ignore[index]
    bounce_wqe["eligible_at_ps"] = 71_094
    with pytest.raises(ComposedRnicObservationError, match="follow staging"):
        ComposedRnicDmaObservations.from_json(doc_pre_stage)

    # R3: Scalar family continues to reject positive eligibility when doorbell == 0.
    with pytest.raises(ComposedRnicObservationError, match="disagrees with doorbell"):
        ComposedRnicCell(
            payload_bytes=4096,
            link_rate_gbps=200,
            doorbell_service_ps=0,
            wqes=(
                ComposedWqeObservation(
                    ordinal=0,
                    native_wqe_id=1,
                    eligible_at_ps=80_811,
                    network_started_at_ps=80_811,
                    network_finished_at_ps=244_651,
                    completed_at_ps=246_874,
                ),
            ),
            jct_ps=246_874,
            cell_family="scalar",
        )
    with pytest.raises(ComposedRnicObservationError, match="wrong schema"):
        ComposedRnicObservations.from_json(_dma_document())

    # R5: Endpoint conservation or schema mismatch is rejected.
    doc_bad_schema = _dma_document()
    doc_bad_schema["schema"] = "simllm-rnic-tier-a-observations-v1"
    with pytest.raises(ComposedRnicObservationError, match="wrong schema"):
        ComposedRnicDmaObservations.from_json(doc_bad_schema)

    doc_bad_attr = copy.deepcopy(_dma_document())
    doc_bad_attr["single_wqe"][0]["dma_evidence"][  # type: ignore[index]
        "attributed_completer_transactions"
    ] = 7
    with pytest.raises(ComposedRnicObservationError, match="conserve transactions"):
        ComposedRnicDmaObservations.from_json(doc_bad_attr)

    # R6: Transaction WQE-count or payload mismatch aborts cleanly without commit.
    valid = ComposedRnicDmaObservations.from_json(_dma_document())
    cell = valid.single_wqe[("gpu_direct", 4096, 16, 200)]
    session = ComposedRnicSession(cell, session_id="dma-abort-check")
    runtime = CoarseDeviceRuntime(
        _profile(200),
        authority_mode=RnicAuthorityMode.STRUCTURAL,
        native_session=session,
    )
    with pytest.raises(ValueError, match="submitted more WQEs"):
        runtime.execute(_graph(0, 7_000, 4096, 2))
    assert session.committed_transactions == 0
    assert session.committed_wqes == 0
    with pytest.raises(ValueError, match="semantic payload disagrees"):
        runtime.execute(_graph(0, 7_000, 16384, 1))
    assert session.committed_transactions == 0
    assert session.committed_wqes == 0


def test_dma_evidence_rejects_nonmonotonic_two_wqe_eligibility(tmp_path: Path) -> None:
    evidence = ComposedDmaEvidence(
        arm="gpu_direct",
        lane_count=16,
        host_endpoint_id=4000,
        nic_endpoint_id=4001,
        gpu_endpoint_id=4002,
        payload_completer_endpoint_id=4002,
        payload_completer_kind="gpu",
        staging_transfers=0,
        staging_completed_ps=0,
        staging_link_bytes=0,
        pcie_transactions=18,
        gpu_completer_useful_bytes=8192,
        gpu_requester_useful_bytes=0,
        nic_requester_useful_bytes=9136,
        host_completer_useful_bytes=944,
        attributed_requester_transactions=16,
        attributed_completer_transactions=16,
    )
    with pytest.raises(ComposedRnicObservationError, match="monotonic"):
        ComposedRnicCell(
            payload_bytes=4096,
            link_rate_gbps=200,
            doorbell_service_ps=0,
            wqes=(
                ComposedWqeObservation(0, 1, 90_000, 90_000, 253_840, 256_063),
                ComposedWqeObservation(1, 2, 80_811, 253_840, 417_680, 419_903),
            ),
            jct_ps=419_903,
            cell_family="dma",
            dma_evidence=evidence,
        )

    doc_path = tmp_path / "dma_obs.json"
    doc_path.write_text(json.dumps(_dma_document()), encoding="utf-8")
    loaded = ComposedRnicDmaObservations.read(doc_path)
    assert len(loaded.single_wqe) == 2
