"""Unit tests for TRAF-42 locality-aware collective fixed cost and evidence."""

from __future__ import annotations

from dataclasses import asdict, fields
from types import SimpleNamespace

import pytest

import simllm.backends.step_sink as step_sink_module
from simllm.backends import (
    CollectiveArtifactTiming,
    ExecutedCollectiveFixedCost,
    HtsimStepSink,
    HtsimStepSinkConfig,
    StepCollectiveTimingOutcome,
)
from simllm.compute import ComputeProvider, DurationEstimate, ModelDims
from simllm.core import RequestPhase, ScheduledRequest, StepRecord
from simllm.placement import PlacementManifest, RankPlacement
from simllm.traffic import (
    A100_NCCL_2_31_CROSS_NODE_SOCKET_PROFILE,
    B200_NCCL_2_27_CROSS_NODE_PROVISIONAL_PROFILE,
    B200_NCCL_2_27_LOCAL_PROFILE,
    COLLECTIVE_FIXED_COST_FLOOR_PROFILE,
    COLLECTIVE_PROPAGATION_REFERENCE_PS,
    CROSS_NODE_COLLECTIVE_FIXED_COST_ENVELOPE,
    INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE,
    CollectiveLatencyProvenance,
)

FABRIC_SERVICE_PS = 2_500_000


class _FixedProvider(ComputeProvider):
    def estimate(self, kernel, gpu):
        return DurationEstimate(duration_ps=24_000, bound="measured")


def _moe_dims(ep_world: int) -> ModelDims:
    return ModelDims(
        num_layers=24,
        hidden_size=1_024,
        intermediate_size=512,
        num_heads=16,
        num_kv_heads=8,
        head_size=64,
        vocab_size=49_152,
        dtype_bytes=2,
        num_experts=32,
        top_k=8,
        moe_intermediate_size=512,
        local_num_experts=32 // ep_world,
    )


def _dense_dims() -> ModelDims:
    return ModelDims(
        num_layers=24,
        hidden_size=1_024,
        intermediate_size=2_048,
        num_heads=16,
        num_kv_heads=8,
        head_size=64,
        vocab_size=49_152,
        dtype_bytes=2,
    )


def _record(step_index: int = 0, tokens: int = 8) -> StepRecord:
    phase = RequestPhase.PREFILL if tokens > 1 else RequestPhase.DECODE
    return StepRecord(
        step_index=step_index,
        virtual_time_ps=0,
        scheduled=[
            ScheduledRequest(
                request_id="r0",
                phase=phase,
                num_new_tokens=tokens,
                context_length=tokens,
            )
        ],
        num_sampled=1,
    )


def _manifest_1node_8gpu() -> PlacementManifest:
    return PlacementManifest(
        ranks=[
            RankPlacement(global_rank=r, hostname="node-0", local_rank=r)
            for r in range(8)
        ]
    )


def _manifest_2node_4gpu() -> PlacementManifest:
    return PlacementManifest(
        ranks=[
            RankPlacement(
                global_rank=r,
                hostname=f"node-{r // 4}",
                local_rank=r % 4,
            )
            for r in range(8)
        ]
    )


def _stub_backend(monkeypatch) -> list:
    calls = []
    monkeypatch.setattr(step_sink_module, "to_binary", lambda path: path)

    def _run(config):
        calls.append(config.goal_bin)
        return SimpleNamespace(
            job_completion_time_ps=lambda: FABRIC_SERVICE_PS,
            flows=(),
            quiescent=True,
        )

    monkeypatch.setattr(step_sink_module, "run_htsim_rnic", _run)
    return calls


def test_realized_fixed_cost_and_brackets_respect_crosses_fabric():
    intra = INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE
    cross = CROSS_NODE_COLLECTIVE_FIXED_COST_ENVELOPE

    assert intra.realized_bracket_ps(2, crosses_fabric=False) == (0, 10_722_112)
    assert intra.realized_bracket_ps(4, crosses_fabric=False) == (0, 15_745_167)
    assert intra.realized_bracket_ps(8, crosses_fabric=False) == (0, 30_128_029)
    assert intra.realized_bracket_ps(8, crosses_fabric=True) == (
        2_000_000,
        32_128_029,
    )
    assert intra.realized_bracket_ps(8) == (2_000_000, 32_128_029)

    assert cross.realized_bracket_ps(8, crosses_fabric=True) == (
        32_128_029,
        51_487_789,
    )
    assert cross.realized_bracket_ps(8, crosses_fabric=False) == (
        30_128_029,
        49_487_789,
    )
    assert (
        COLLECTIVE_FIXED_COST_FLOOR_PROFILE.realized_fixed_cost_ps(
            8, crosses_fabric=False
        )
        == 0
    )
    assert (
        COLLECTIVE_FIXED_COST_FLOOR_PROFILE.realized_fixed_cost_ps(
            8, crosses_fabric=True
        )
        == COLLECTIVE_PROPAGATION_REFERENCE_PS
    )


def test_per_operation_evidence_class_distinguishes_captured_and_transferred():
    intra = INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE
    cross = CROSS_NODE_COLLECTIVE_FIXED_COST_ENVELOPE
    a100_sock = A100_NCCL_2_31_CROSS_NODE_SOCKET_PROFILE

    assert (
        intra.collective_evidence_class(
            "upper",
            collective="all-reduce",
            algorithm_hint="ring",
            crosses_fabric=False,
        )
        == "calibrated"
    )
    assert (
        intra.collective_evidence_note(
            "upper",
            collective="all-reduce",
            algorithm_hint="ring",
            crosses_fabric=False,
        )
        == ""
    )
    assert (
        intra.collective_evidence_class(
            "upper",
            collective="all-to-allv",
            algorithm_hint="pairwise",
            crosses_fabric=False,
        )
        == "transferred-at-use"
    )
    assert "all-to-allv/pairwise" in intra.collective_evidence_note(
        "upper",
        collective="all-to-allv",
        algorithm_hint="pairwise",
        crosses_fabric=False,
    )
    assert (
        cross.collective_evidence_class(
            "lower",
            collective="all-reduce",
            algorithm_hint="ring",
            crosses_fabric=True,
        )
        == "transferred-at-use"
    )
    assert (
        cross.collective_evidence_class(
            "upper",
            collective="all-reduce",
            algorithm_hint="ring",
            crosses_fabric=True,
        )
        == "provisional-transferred"
    )
    assert (
        intra.collective_evidence_class(
            "off",
            collective="all-reduce",
            algorithm_hint="ring",
            crosses_fabric=False,
        )
        is None
    )

    assert (
        a100_sock.collective_evidence_class(
            "all-reduce", "ring", crosses_fabric=True
        )
        == "calibrated"
    )
    assert (
        a100_sock.collective_evidence_class(
            "all-reduce", "ring", crosses_fabric=False
        )
        == "transferred-at-use"
    )
    assert (
        a100_sock.collective_evidence_class(
            "all-to-allv", "pairwise", crosses_fabric=True
        )
        == "transferred-at-use"
    )


def test_intra_node_moe_step_records_exact_723m_calibrated_and_1446m_transferred(
    tmp_path,
    monkeypatch,
):
    calls = _stub_backend(monkeypatch)
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=tuple(range(8)),
            ep_ranks=tuple(range(8)),
            dims=_moe_dims(8),
            workdir=tmp_path / "intra-moe",
            provider=_FixedProvider(),
            placement_manifest=_manifest_1node_8gpu(),
            collective_fixed_cost_envelope="intra-node-fixed-cost-v1",
            collective_fixed_cost_arm="upper",
        )
    )
    result = sink(_record())
    assert result is not None
    assert calls == []

    outcome = sink.collective_timing_outcomes[0]
    assert len(outcome.executed_collectives) == 72
    assert outcome.count_by_evidence_class == {
        "calibrated": 24,
        "transferred-at-use": 48,
    }
    assert outcome.surcharge_by_evidence_class_ps == {
        "calibrated": 723_072_696,
        "transferred-at-use": 1_446_145_392,
    }
    assert outcome.realized_fixed_cost_by_evidence_class_ps == {
        "calibrated": 723_072_696,
        "transferred-at-use": 1_446_145_392,
    }
    assert all(
        row.realized_propagation_ps == 0
        and row.realized_bracket_ps == (0, 30_128_029)
        and not row.crosses_fabric
        for row in outcome.executed_collectives
    )


def test_mixed_locality_step_splits_local_and_fabric_realized_brackets_in_one_step(
    tmp_path,
    monkeypatch,
):
    from examples.mixed_attribution_v1.run_study import (
        _dims as mixed_dims,
    )
    from examples.mixed_attribution_v1.run_study import (
        _routed_projection,
        _routed_supply,
    )

    calls = _stub_backend(monkeypatch)
    proj = _routed_projection()
    supply = _routed_supply(proj, "node-local-even")
    manifest = PlacementManifest(
        ranks=[
            RankPlacement(
                global_rank=r,
                hostname=("a", "a", "b", "b")[r],
                local_rank=r % 2,
            )
            for r in range(4)
        ]
    )
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0, 1, 2, 3),
            ep_ranks=(0, 1, 2, 3),
            dims=mixed_dims(),
            workdir=tmp_path / "mixed-moe",
            provider=_FixedProvider(),
            placement_manifest=manifest,
            routed_moe_supply=supply,
            collective_fixed_cost_envelope="intra-node-fixed-cost-v1",
            collective_fixed_cost_arm="upper",
        )
    )
    rec = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[
            ScheduledRequest(
                request_id="length-cap",
                phase=RequestPhase.PREFILL,
                num_new_tokens=1,
                context_length=1,
            )
        ],
        num_sampled=1,
    )
    result = sink(rec)
    assert result is not None
    assert len(calls) == 168

    outcome = sink.collective_timing_outcomes[0]
    assert len(outcome.executed_collectives) == 72
    assert outcome.count_by_evidence_class == {"transferred-at-use": 72}
    assert outcome.surcharge_by_evidence_class_ps == {
        "transferred-at-use": 1_133_652_024
    }
    assert outcome.realized_fixed_cost_by_evidence_class_ps == {
        "transferred-at-use": 1_229_652_024
    }
    local_rows = [
        r for r in outcome.executed_collectives if not r.crosses_fabric
    ]
    fabric_rows = [
        r for r in outcome.executed_collectives if r.crosses_fabric
    ]
    assert len(local_rows) == 24 and all(
        r.realized_propagation_ps == 0
        and r.realized_fixed_cost_ps == 15_745_167
        and r.realized_bracket_ps == (0, 15_745_167)
        for r in local_rows
    )
    assert len(fabric_rows) == 48 and all(
        r.realized_propagation_ps == 2_000_000
        and r.realized_fixed_cost_ps == 17_745_167
        and r.realized_bracket_ps == (2_000_000, 17_745_167)
        for r in fabric_rows
    )


def test_asdict_schema_of_step_collective_timing_outcome_stays_locked(
    tmp_path,
    monkeypatch,
):
    _stub_backend(monkeypatch)
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0,),
            ep_ranks=tuple(range(8)),
            dims=_moe_dims(8),
            workdir=tmp_path / "all-remote",
            provider=_FixedProvider(),
            collective_fixed_cost_envelope="cross-node-fixed-cost-provisional-v1",
            collective_fixed_cost_arm="upper",
        )
    )
    sink(_record())
    outcome = sink.collective_timing_outcomes[0]
    assert tuple(f.name for f in fields(StepCollectiveTimingOutcome)) == (
        "step_index",
        "profile_id",
        "bandwidth_bytes_per_second",
        "participant_latency_ps",
        "propagation_reference_ps",
        "artifacts",
        "envelope_id",
        "arm",
        "evidence_class",
    )
    assert tuple(f.name for f in fields(CollectiveArtifactTiming)) == (
        "artifact_id",
        "operation_ids",
        "collective_operation_id",
        "participant_count",
        "critical_endpoint_bytes",
        "local_service_ps",
        "fabric_transport_ps",
        "collective_base_latency_ps",
        "composed_service_ps",
        "registration_cost_ps",
    )
    serialized = asdict(outcome)
    assert "executed_collectives" not in serialized
    locality_rec = outcome.to_locality_record()
    assert len(locality_rec["executed_collectives"]) == 48
    assert locality_rec["count_by_evidence_class"] == {
        "provisional-transferred": 48
    }


def test_refusal_controls_fail_closed():
    with pytest.raises(TypeError, match="crosses_fabric must be a bool"):
        B200_NCCL_2_27_LOCAL_PROFILE.realized_fixed_cost_ps(
            8, crosses_fabric=1  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="crosses_fabric must be a bool"):
        INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE.realized_bracket_ps(
            8, crosses_fabric="no"  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="only a 'calibrated' provenance"):
        CollectiveLatencyProvenance(
            evidence_class="provisional-transferred",
            source="src",
            locator="loc",
            transfer="tr",
            participant_latency_band_ps=((2, 1, 2),),
            captured_collectives=(("all-reduce", "ring"),),
        )
    with pytest.raises(ValueError, match="collective must be a nonblank string"):
        B200_NCCL_2_27_LOCAL_PROFILE.collective_evidence_class(
            " ", "ring", crosses_fabric=False
        )
    with pytest.raises(
        ValueError,
        match="intra-node collective cannot carry a realized propagation charge",
    ):
        ExecutedCollectiveFixedCost(
            collective_operation_id="op-0",
            collective="all-reduce",
            algorithm_hint="ring",
            participant_count=8,
            critical_endpoint_bytes=2048,
            crosses_fabric=False,
            collective_base_latency_ps=30_128_029,
            realized_propagation_ps=2_000_000,
            realized_fixed_cost_ps=32_128_029,
            realized_bracket_ps=(0, 30_128_029),
            evidence_class="calibrated",
        )
    art = CollectiveArtifactTiming(
        artifact_id="a0",
        operation_ids=("op-0",),
        collective_operation_id="op-0",
        participant_count=8,
        critical_endpoint_bytes=2048,
        local_service_ps=10_000,
        fabric_transport_ps=0,
        collective_base_latency_ps=30_128_029,
        composed_service_ps=30_138_029,
    )
    bad_entry = ExecutedCollectiveFixedCost(
        collective_operation_id="op-999",
        collective="all-reduce",
        algorithm_hint="ring",
        participant_count=8,
        critical_endpoint_bytes=2048,
        crosses_fabric=False,
        collective_base_latency_ps=30_128_029,
        realized_propagation_ps=0,
        realized_fixed_cost_ps=30_128_029,
        realized_bracket_ps=None,
        evidence_class="calibrated",
    )
    with pytest.raises(ValueError, match="operation IDs disagree"):
        StepCollectiveTimingOutcome(
            step_index=0,
            profile_id=B200_NCCL_2_27_LOCAL_PROFILE.profile_id,
            bandwidth_bytes_per_second=B200_NCCL_2_27_LOCAL_PROFILE.bandwidth_bytes_per_second,
            participant_latency_ps=B200_NCCL_2_27_LOCAL_PROFILE.participant_latency_ps,
            propagation_reference_ps=COLLECTIVE_PROPAGATION_REFERENCE_PS,
            artifacts=(art,),
            evidence_class="calibrated",
            executed_collective_ledger=(bad_entry,),
        )
    assert B200_NCCL_2_27_CROSS_NODE_PROVISIONAL_PROFILE.evidence_class == (
        "provisional-transferred"
    )
