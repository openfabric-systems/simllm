"""Unit tests for TRAF-37 collective backend-propagation deduplication."""

from __future__ import annotations

from dataclasses import asdict, fields
from pathlib import Path

import pytest

from simllm.backends import (
    CollectiveArtifactTiming,
    ExecutedCollectiveFixedCost,
    HtsimStepSink,
    HtsimStepSinkConfig,
    StepCollectiveTimingOutcome,
)
from simllm.compute import ModelDims
from simllm.core import RequestPhase, ScheduledRequest, StepRecord
from simllm.placement import PlacementManifest, RankPlacement
from simllm.traffic import (
    A100_NCCL_2_31_CROSS_NODE_SOCKET_DEDUP_PROFILE,
    A100_NCCL_2_31_CROSS_NODE_SOCKET_PROFILE,
    B200_NCCL_2_27_CROSS_NODE_PROVISIONAL_DEDUP_PROFILE,
    B200_NCCL_2_27_CROSS_NODE_PROVISIONAL_PROFILE,
    B200_NCCL_2_27_LOCAL_DEDUP_PROFILE,
    B200_NCCL_2_27_LOCAL_PROFILE,
    COLLECTIVE_FIXED_COST_FLOOR_DEDUP_PROFILE,
    COLLECTIVE_FIXED_COST_FLOOR_PROFILE,
    CROSS_NODE_COLLECTIVE_FIXED_COST_DEDUP_ENVELOPE,
    INTRA_NODE_COLLECTIVE_FIXED_COST_DEDUP_ENVELOPE,
    INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE,
    CollectiveFixedCostEnvelope,
    CollectiveLatencyProfile,
    resolve_collective_fixed_cost_envelope,
    resolve_collective_latency_profile,
)


def test_source_transport_decomposition_and_uncorrected_baselines() -> None:
    assert B200_NCCL_2_27_LOCAL_PROFILE.source_transport_ps == (
        (2, 3_234_320),
        (4, 9_702_960),
        (8, 22_640_240),
    )
    assert COLLECTIVE_FIXED_COST_FLOOR_PROFILE.source_transport_ps == (
        (2, 0),
        (4, 0),
        (8, 0),
    )
    assert B200_NCCL_2_27_CROSS_NODE_PROVISIONAL_PROFILE.source_transport_ps == (
        (2, 6_000_000),
        (4, 18_000_000),
        (8, 42_000_000),
    )
    assert A100_NCCL_2_31_CROSS_NODE_SOCKET_PROFILE.source_transport_ps == (
        (2, 37_580_800),
    )

    for w, intercept in ((2, 10_722_112), (4, 15_745_167), (8, 30_128_029)):
        assert B200_NCCL_2_27_LOCAL_PROFILE.deducted_propagation_ps(w) == 0
        assert (
            B200_NCCL_2_27_LOCAL_PROFILE.realized_fixed_cost_ps(w, crosses_fabric=True)
            == intercept + 2_000_000
        )
        assert (
            B200_NCCL_2_27_LOCAL_DEDUP_PROFILE.deducted_propagation_ps(
                w, crosses_fabric=True
            )
            == 2_000_000
        )
        assert (
            B200_NCCL_2_27_LOCAL_DEDUP_PROFILE.deducted_propagation_ps(
                w, crosses_fabric=False
            )
            == 0
        )
        assert (
            B200_NCCL_2_27_LOCAL_DEDUP_PROFILE.effective_surcharge_ps(
                w, crosses_fabric=True
            )
            == intercept - 2_000_000
        )
        assert (
            B200_NCCL_2_27_LOCAL_DEDUP_PROFILE.effective_surcharge_ps(
                w, crosses_fabric=False
            )
            == intercept
        )
        assert (
            B200_NCCL_2_27_LOCAL_DEDUP_PROFILE.realized_fixed_cost_ps(
                w, crosses_fabric=True
            )
            == intercept
        )
        assert (
            B200_NCCL_2_27_LOCAL_DEDUP_PROFILE.realized_fixed_cost_ps(
                w, crosses_fabric=False
            )
            == intercept
        )
        assert (
            COLLECTIVE_FIXED_COST_FLOOR_DEDUP_PROFILE.realized_fixed_cost_ps(
                w, crosses_fabric=True
            )
            == 2_000_000
        )

    assert (
        A100_NCCL_2_31_CROSS_NODE_SOCKET_DEDUP_PROFILE.realized_fixed_cost_ps(
            2, crosses_fabric=True
        )
        == 40_140_799
    )
    assert (
        B200_NCCL_2_27_CROSS_NODE_PROVISIONAL_DEDUP_PROFILE.realized_fixed_cost_ps(
            8, crosses_fabric=True
        )
        == 49_487_789
    )


def test_deduplicated_envelopes_and_named_resolvers() -> None:
    assert (
        resolve_collective_latency_profile("b200-nccl-2.27-local-dedup-v1")
        == B200_NCCL_2_27_LOCAL_DEDUP_PROFILE
    )
    assert (
        resolve_collective_fixed_cost_envelope("intra-node-fixed-cost-dedup-v1")
        == INTRA_NODE_COLLECTIVE_FIXED_COST_DEDUP_ENVELOPE
    )
    assert (
        resolve_collective_fixed_cost_envelope(
            "cross-node-fixed-cost-provisional-dedup-v1"
        )
        == CROSS_NODE_COLLECTIVE_FIXED_COST_DEDUP_ENVELOPE
    )

    assert INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE.realized_bracket_ps(
        8, crosses_fabric=True
    ) == (2_000_000, 32_128_029)
    assert INTRA_NODE_COLLECTIVE_FIXED_COST_DEDUP_ENVELOPE.realized_bracket_ps(
        8, crosses_fabric=True
    ) == (2_000_000, 30_128_029)
    assert INTRA_NODE_COLLECTIVE_FIXED_COST_DEDUP_ENVELOPE.realized_bracket_ps(
        8, crosses_fabric=False
    ) == (0, 30_128_029)
    assert CROSS_NODE_COLLECTIVE_FIXED_COST_DEDUP_ENVELOPE.realized_bracket_ps(
        8, crosses_fabric=True
    ) == (30_128_029, 49_487_789)


def test_partial_source_transport_subtracts_only_transport_share() -> None:
    partial = CollectiveLatencyProfile(
        profile_id="partial-transport-test-v1",
        bandwidth_bytes_per_second=70_027_079_100,
        participant_latency_ps=((2, 9_000_000), (4, 14_000_000)),
        source_payload_bytes_min=8,
        source_payload_bytes_max=262_144,
        propagation_reference_ps=2_000_000,
        source_transport_ps=((2, 1_250_000), (4, 3_000_000)),
        deduplicate_backend_propagation=True,
    )
    assert partial.deducted_propagation_ps(2, crosses_fabric=True) == 1_250_000
    assert partial.effective_surcharge_ps(2, crosses_fabric=True) == 7_750_000
    assert partial.realized_fixed_cost_ps(2, crosses_fabric=True) == 9_750_000
    assert partial.deducted_propagation_ps(4, crosses_fabric=True) == 2_000_000
    assert partial.effective_surcharge_ps(4, crosses_fabric=True) == 12_000_000
    assert partial.realized_fixed_cost_ps(4, crosses_fabric=True) == 14_000_000


def test_fail_closed_refusal_controls() -> None:
    # R1: transport exceeding participant_latency_ps or negative
    with pytest.raises(ValueError, match="exceeds participant_latency_ps"):
        CollectiveLatencyProfile(
            profile_id="bad-over",
            bandwidth_bytes_per_second=70_000_000_000,
            participant_latency_ps=((2, 5_000_000),),
            source_payload_bytes_min=8,
            source_payload_bytes_max=4096,
            propagation_reference_ps=2_000_000,
            source_transport_ps=((2, 5_000_001),),
        )
    with pytest.raises(ValueError, match="at least 0"):
        CollectiveLatencyProfile(
            profile_id="bad-neg",
            bandwidth_bytes_per_second=70_000_000_000,
            participant_latency_ps=((2, 5_000_000),),
            source_payload_bytes_min=8,
            source_payload_bytes_max=4096,
            propagation_reference_ps=2_000_000,
            source_transport_ps=((2, -1),),
        )

    # R2: width mismatch or unsorted
    with pytest.raises(ValueError, match="disagree with participant_latency_ps"):
        CollectiveLatencyProfile(
            profile_id="bad-widths",
            bandwidth_bytes_per_second=70_000_000_000,
            participant_latency_ps=((2, 5_000_000), (4, 8_000_000)),
            source_payload_bytes_min=8,
            source_payload_bytes_max=4096,
            propagation_reference_ps=2_000_000,
            source_transport_ps=((2, 1_000_000), (8, 2_000_000)),
        )

    # R3: deduplicate_backend_propagation=True without source_transport_ps
    with pytest.raises(ValueError, match="without declaring source_transport_ps"):
        CollectiveLatencyProfile(
            profile_id="bad-unattributed-dedup",
            bandwidth_bytes_per_second=70_000_000_000,
            participant_latency_ps=((2, 5_000_000),),
            source_payload_bytes_min=8,
            source_payload_bytes_max=4096,
            propagation_reference_ps=2_000_000,
            deduplicate_backend_propagation=True,
        )

    # R4: envelope mixing deduplicated and non-deduplicated arms
    with pytest.raises(ValueError, match="share deduplicate_backend_propagation"):
        CollectiveFixedCostEnvelope(
            envelope_id="bad-mixed-dedup-envelope",
            claim="invalid mixed envelope",
            lower_profile=COLLECTIVE_FIXED_COST_FLOOR_PROFILE,
            upper_profile=B200_NCCL_2_27_LOCAL_DEDUP_PROFILE,
        )

    # R5: non-bool flags
    with pytest.raises(TypeError, match="deduplicate_backend_propagation must be a bool"):
        CollectiveLatencyProfile(
            profile_id="bad-bool",
            bandwidth_bytes_per_second=70_000_000_000,
            participant_latency_ps=((2, 5_000_000),),
            source_payload_bytes_min=8,
            source_payload_bytes_max=4096,
            propagation_reference_ps=2_000_000,
            source_transport_ps=((2, 1_000_000),),
            deduplicate_backend_propagation=1,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="crosses_fabric must be a bool"):
        B200_NCCL_2_27_LOCAL_DEDUP_PROFILE.effective_surcharge_ps(
            8, crosses_fabric=1  # type: ignore[arg-type]
        )

    # R6: StepCollectiveTimingOutcome rejects local deduction when fabric_transport_ps == 0
    local_art = CollectiveArtifactTiming(
        artifact_id="phase-0",
        operation_ids=("op-0",),
        collective_operation_id="op-0",
        participant_count=8,
        critical_endpoint_bytes=7_168,
        local_service_ps=102_361,
        fabric_transport_ps=0,
        collective_base_latency_ps=28_128_029,
        registration_cost_ps=0,
        composed_service_ps=28_230_390,
    )
    with pytest.raises(ValueError, match="did not receive exactly one base latency"):
        StepCollectiveTimingOutcome(
            step_index=0,
            profile_id="b200-nccl-2.27-local-dedup-v1",
            bandwidth_bytes_per_second=70_027_079_100,
            participant_latency_ps=((8, 30_128_029),),
            propagation_reference_ps=2_000_000,
            artifacts=(local_art,),
            deduplicated_transport_ps=((8, 22_640_240),),
        )


def test_step_outcome_initvar_preserves_dataclass_fields_and_asdict(tmp_path: Path) -> None:
    # Intra-node step invokes no fabric binaries, so it runs without external binaries.
    dims = ModelDims(
        num_layers=2,
        hidden_size=1_024,
        intermediate_size=2_048,
        num_heads=16,
        num_kv_heads=8,
        head_size=64,
        vocab_size=32_000,
        dtype_bytes=2,
    )
    manifest = PlacementManifest(
        ranks=[RankPlacement(global_rank=r, hostname="n0", local_rank=r) for r in range(8)]
    )
    rec = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[ScheduledRequest("r0", RequestPhase.DECODE, 1, context_length=8)],
        num_sampled=1,
    )
    sink_v1 = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=tuple(range(8)),
            dims=dims,
            workdir=tmp_path / "v1",
            placement_manifest=manifest,
            collective_fixed_cost_envelope="intra-node-fixed-cost-v1",
            collective_fixed_cost_arm="upper",
        )
    )
    sink_dedup = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=tuple(range(8)),
            dims=dims,
            workdir=tmp_path / "dedup",
            placement_manifest=manifest,
            collective_fixed_cost_envelope="intra-node-fixed-cost-v1",
            collective_fixed_cost_arm="upper",
            deduplicate_backend_propagation=True,
        )
    )
    r_v1 = sink_v1(rec)
    r_dedup = sink_dedup(rec)
    assert r_v1 is not None and r_dedup is not None
    assert r_v1.step_latency_ps == r_dedup.step_latency_ps
    out = sink_dedup.collective_timing_outcomes[-1]
    assert len(fields(StepCollectiveTimingOutcome)) == 9
    assert "deduplicated_transport_ps" not in asdict(out)
    assert all(
        isinstance(e, ExecutedCollectiveFixedCost)
        and e.realized_fixed_cost_ps == 30_128_029
        for e in out.executed_collectives
    )
