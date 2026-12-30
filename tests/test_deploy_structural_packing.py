"""Unit tests for DEPLOY-2 structural host packing and candidate manifest rendering."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from simllm.deploy import (
    BUDGET_GPUS_EXCEEDED,
    BUDGET_NODES_EXCEEDED,
    HBM_CAPACITY_EXCEEDED,
    PIPELINE_PARALLEL_UNPRICED,
    STRUCTURAL_PLACEMENT_INFEASIBLE,
    BudgetSpec,
    DeploymentCandidate,
    EnvelopeSpec,
    EstimatorInputs,
    FabricSpec,
    FeasibilityReport,
    ModelRef,
    ModelWork,
    PoolSpec,
    ScanInputs,
    SlaSpec,
    StructuralPlacementError,
    WorkloadPoint,
    candidate_key,
    check_feasibility,
    frontier_record_to_json,
    render_candidate_manifests,
    render_host_packing,
    scan,
    scan_with_placements,
)
from simllm.placement import RankMapper, disaggregated_manifests
from simllm.placement.manifest import PlacementManifest

ROOT = Path(__file__).parents[1]
STUDY_DIR = ROOT / "examples" / "deploy_structural_packing_v1"
EXPECTED_FROZEN_SHA256 = (
    "104db5e9fd00e12133dc327fe234db9ee1427ecae978356079d971f8d76cd8ae"
)


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _make_candidate(
    candidate_id: str,
    pools: tuple[PoolSpec, ...],
    *,
    framework: str = "vllm",
    inter_bps: int = 400_000_000_000,
    max_gpus: int | None = None,
    max_nodes: int | None = None,
) -> DeploymentCandidate:
    return DeploymentCandidate(
        candidate_id=candidate_id,
        model=ModelRef(
            framework=framework,
            model_id="synthetic/deploy2-model",
            inventory_sha256="a" * 64,
        ),
        pools=pools,
        fabric=FabricSpec(
            inter_node_bits_per_second=inter_bps,
            intra_node_bytes_per_second=450_000_000_000,
        ),
        workload=WorkloadPoint(
            arrival_rate_rps=100,
            prompt_tokens=128,
            output_tokens=16,
            kv_context_tokens=1024,
        ),
        sla=SlaSpec(tpot_target_ps=None, ttft_target_ps=None),
        budget=BudgetSpec(max_gpus=max_gpus, max_nodes=max_nodes),
    )


def _sizing(candidate: DeploymentCandidate) -> tuple[dict[str, int], dict[str, int]]:
    static_bytes = {pool.role: 40_000_000_000 for pool in candidate.pools}
    hbm_cap = {pool.device: 192_000_000_000 for pool in candidate.pools}
    return static_bytes, hbm_cap


def test_frozen_expectations_sha256_and_chronology_pins() -> None:
    expectations_path = STUDY_DIR / "expectations.json"
    assert _lf_sha256(expectations_path) == EXPECTED_FROZEN_SHA256
    payload = json.loads(expectations_path.read_text(encoding="utf-8"))
    assert payload["task_ids"] == ["DEPLOY-2"]
    assert payload["pre_registered"] is True
    assert payload["calibration_claim"] is False
    for rel_path, expected_sha in payload["preserved_chronology_sha256"].items():
        assert _lf_sha256(ROOT / rel_path) == expected_sha


def test_disabled_path_preserves_one_engine_per_node_and_report_equality() -> None:
    cand_72 = _make_candidate(
        "nine-node-72gpu",
        (PoolSpec("decode", 1, 72, 8, 1, 9, 1, "h100"),),
        framework="sglang",
        max_gpus=72,
        max_nodes=8,
    )
    static_b, cap_b = _sizing(cand_72)

    off_report = check_feasibility(
        cand_72,
        static_rank_bytes_per_pool=static_b,
        device_hbm_capacity_bytes=cap_b,
    )
    assert off_report == FeasibilityReport(accepted=True, reasons=())
    assert off_report.host_packing is None
    assert off_report.rendered is None

    on_report = check_feasibility(
        cand_72,
        static_rank_bytes_per_pool=static_b,
        device_hbm_capacity_bytes=cap_b,
        structural_rendering=True,
        gpus_per_node=8,
    )
    assert not on_report.accepted
    assert on_report.reasons == (BUDGET_NODES_EXCEEDED,)
    assert on_report.host_packing is not None
    assert on_report.host_packing.total_nodes == 9
    assert on_report.rendered is None


def test_subnode_packing_and_role_isolated_tail_fragmentation() -> None:
    packable = _make_candidate(
        "p8tp2-d4tp4",
        (
            PoolSpec("prefill", 8, 2, 2, 1, 1, 1, "h200"),
            PoolSpec("decode", 4, 4, 4, 1, 1, 1, "h200"),
        ),
        max_gpus=32,
        max_nodes=4,
    )
    static_b, cap_b = _sizing(packable)
    off = check_feasibility(
        packable,
        static_rank_bytes_per_pool=static_b,
        device_hbm_capacity_bytes=cap_b,
        structural_rendering=False,
    )
    assert not off.accepted
    assert off.reasons == (BUDGET_NODES_EXCEEDED,)

    on = check_feasibility(
        packable,
        static_rank_bytes_per_pool=static_b,
        device_hbm_capacity_bytes=cap_b,
        structural_rendering=True,
        gpus_per_node=8,
    )
    assert on.accepted
    assert on.host_packing is not None
    assert on.host_packing.nodes_by_role == {"prefill": 2, "decode": 2}
    assert on.host_packing.total_nodes == 4
    assert on.rendered is not None
    mapper = RankMapper(on.rendered.placement, fabric=on.rendered.fabric)
    for rank in on.rendered.placement.ranks:
        for peer in rank.groups["tp"].global_ranks:
            assert mapper.is_intra_node(rank.global_rank, peer)

    fragmented = _make_candidate(
        "p3tp2-d13tp2",
        (
            PoolSpec("prefill", 3, 2, 2, 1, 1, 1, "h200"),
            PoolSpec("decode", 13, 2, 2, 1, 1, 1, "h200"),
        ),
        max_gpus=32,
        max_nodes=4,
    )
    frag_report = check_feasibility(
        fragmented,
        static_rank_bytes_per_pool=static_b,
        device_hbm_capacity_bytes=cap_b,
        structural_rendering=True,
        gpus_per_node=8,
    )
    assert not frag_report.accepted
    assert frag_report.reasons == (BUDGET_NODES_EXCEEDED,)
    assert frag_report.host_packing is not None
    assert frag_report.host_packing.total_gpus == 32
    assert frag_report.host_packing.nodes_by_role == {"prefill": 1, "decode": 4}
    assert frag_report.host_packing.total_nodes == 5
    assert frag_report.rendered is None


def test_target_448_equivalence_with_disaggregated_manifests(tmp_path: Path) -> None:
    target = _make_candidate(
        "target-16p-40d",
        (
            PoolSpec("prefill", 16, 8, 8, 1, 1, 1, "b100"),
            PoolSpec("decode", 40, 8, 8, 1, 1, 1, "b100"),
        ),
        framework="vllm",
        inter_bps=400_000_000_000,
        max_gpus=448,
        max_nodes=56,
    )
    rendered = render_candidate_manifests(
        target,
        gpus_per_node=8,
        render_physical_topology=True,
    )
    reference = disaggregated_manifests(
        prefill_nodes=16,
        decode_nodes=40,
        gpus_per_node=8,
        framework="vllm",
        render_physical_topology=True,
    )
    assert rendered.candidate_key == candidate_key(target)
    assert rendered.placement == reference.placement
    assert rendered.fabric == reference.fabric

    saved = rendered.placement.save(tmp_path / "placement.json")
    assert PlacementManifest.load(saved) == rendered.placement


def test_scan_with_placements_filters_and_joins_by_candidate_key() -> None:
    c_ok_1 = _make_candidate(
        "one-node-8",
        (PoolSpec("decode", 1, 8, 8, 1, 1, 1, "b100"),),
        max_gpus=8,
        max_nodes=1,
    )
    c_bad_2 = _make_candidate(
        "two-node-16-underbudget",
        (PoolSpec("decode", 1, 16, 8, 1, 2, 1, "b100"),),
        max_gpus=16,
        max_nodes=1,
    )
    c_ok_2 = _make_candidate(
        "four-tp2-one-host",
        (PoolSpec("decode", 4, 2, 2, 1, 1, 1, "b100"),),
        max_gpus=8,
        max_nodes=1,
    )

    est = EstimatorInputs(
        model_work=ModelWork(
            kernel_name="decode_step",
            flops_per_batch_item=8_000_000_000_000,
            static_logical_hbm_bytes=10_000_000_000,
            dynamic_hbm_bytes_per_batch_item=0,
            logical_collective_bytes_per_gpu_per_batch_item=0,
            inventory_sha256="a" * 64,
            source="unit-work",
        ),
        envelopes={
            "b100": EnvelopeSpec(
                device="b100",
                peak_flops_per_second=8_000_000_000_000_000,
                hbm_bytes_per_second=8_000_000_000_000,
                efficiency=1.0,
                source="unit-envelope",
            )
        },
    )
    inputs_on = ScanInputs(
        estimator_inputs=est,
        static_rank_bytes_per_pool={"decode": 10_000_000_000},
        device_hbm_capacity_bytes={"b100": 192_000_000_000},
    )
    record_on, placements = scan_with_placements(
        (c_ok_1, c_bad_2, c_ok_2),
        (1, 4),
        inputs_on,
        structural_rendering=True,
        gpus_per_node=8,
    )
    assert [row.accepted for row in record_on.candidates] == [True, False, True]
    assert record_on.candidates[1].rejection_reasons == (BUDGET_NODES_EXCEEDED,)
    assert [item.candidate_key for item in placements] == [
        candidate_key(c_ok_1),
        candidate_key(c_ok_2),
    ]
    record_off_helper, empty_placements = scan_with_placements(
        (c_ok_1,),
        (1, 4),
        inputs_on,
        structural_rendering=False,
    )
    assert empty_placements == ()
    assert frontier_record_to_json(scan((c_ok_1,), (1, 4), inputs_on)) == (
        frontier_record_to_json(record_off_helper)
    )


def test_structural_infeasibility_and_option_refusals() -> None:
    base = _make_candidate(
        "bad-layout",
        (PoolSpec("decode", 2, 6, 6, 1, 1, 1, "b100"),),
        max_gpus=12,
        max_nodes=2,
    )
    static_b, cap_b = _sizing(base)
    with pytest.raises(StructuralPlacementError):
        render_host_packing(base, gpus_per_node=8)
    with pytest.raises(StructuralPlacementError):
        render_candidate_manifests(base, gpus_per_node=8)

    rep = check_feasibility(
        base,
        static_rank_bytes_per_pool=static_b,
        device_hbm_capacity_bytes=cap_b,
        structural_rendering=True,
        gpus_per_node=8,
    )
    assert not rep.accepted
    assert rep.reasons == (STRUCTURAL_PLACEMENT_INFEASIBLE,)
    assert rep.rendered is None

    all_bad = replace(
        base,
        pools=(PoolSpec("decode", 2, 6, 6, 2, 1, 1, "b100"),),
        budget=BudgetSpec(max_gpus=1, max_nodes=1),
    )
    rep_all = check_feasibility(
        all_bad,
        static_rank_bytes_per_pool={"decode": 192_000_000_000},
        device_hbm_capacity_bytes=cap_b,
        structural_rendering=True,
        gpus_per_node=8,
    )
    assert rep_all.reasons == (
        PIPELINE_PARALLEL_UNPRICED,
        HBM_CAPACITY_EXCEEDED,
        STRUCTURAL_PLACEMENT_INFEASIBLE,
        BUDGET_GPUS_EXCEEDED,
        BUDGET_NODES_EXCEEDED,
    )

    with pytest.raises(ValueError):
        check_feasibility(
            base,
            static_rank_bytes_per_pool=static_b,
            device_hbm_capacity_bytes=cap_b,
            structural_rendering="yes",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        check_feasibility(
            base,
            static_rank_bytes_per_pool=static_b,
            device_hbm_capacity_bytes=cap_b,
            structural_rendering=True,
            gpus_per_node=0,
        )
