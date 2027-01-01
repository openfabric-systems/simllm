# SPDX-FileCopyrightText: Copyright (c) 2026 Yifeng Wang
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for DEPLOY-3, DEPLOY-6, DEPLOY-7, DEPLOY-9, and DEPLOY-10."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from simllm.deploy import (
    BudgetSpec,
    CollectiveProfilePricingConfig,
    DeclaredBatchFamily,
    DeclaredBytePartition,
    DeclaredWidthFamily,
    DeploymentCandidate,
    EnvelopeSpec,
    EstimatorInputs,
    ExternalComparisonSourcePin,
    FabricSpec,
    GeneralizedEnumerationConfig,
    ModelRef,
    ModelWork,
    MultiprocessScanConfig,
    PoolSpec,
    ScanInputs,
    SglangCandidateBuildConfig,
    SglangRoleServerConfig,
    SlaSpec,
    WorkloadPoint,
    attach_display_only_comparisons,
    candidate_from_sglang_inventory,
    candidate_key,
    check_feasibility,
    enumerate_deployment_candidates,
    estimate_decode_step_with_collective_profile,
    frontier_record_to_json,
    load_external_comparison_bundle,
    prepare_comparison_plot_data,
    price_generalized_comparison,
    run_isolated_comparison_pricing,
    scan,
    scan_parallel,
)
from simllm.traffic import (
    A100_NCCL_2_31_CROSS_NODE_SOCKET_DEDUP_PROFILE,
    B200_NCCL_2_27_LOCAL_PROFILE,
    CollectiveLatencyProfile,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SGLANG_INVENTORY_PATH = (
    REPO_ROOT
    / "offline/calibration/model-inventories"
    / "d25471742a987e31d872dc6fbf8c60ee8746ba17eb25e95a245689064ed3a8d7.json"
)
VLLM_INVENTORY_PATH = (
    REPO_ROOT
    / "offline/calibration/model-inventories"
    / "c8832ba8ba21e49517b6b74e89554c2abdb0d9e76530f647a7849f3f8448ec56.json"
)


def test_deploy3_sglang_candidate_construction_and_refusals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An earlier test may have imported SGLang, where it is installed.
    for name in [name for name in sys.modules if name.partition(".")[0] == "sglang"]:
        monkeypatch.delitem(sys.modules, name)

    sgl_inv = json.loads(SGLANG_INVENTORY_PATH.read_text(encoding="utf-8"))
    vllm_inv = json.loads(VLLM_INVENTORY_PATH.read_text(encoding="utf-8"))

    manual = DeploymentCandidate(
        candidate_id="sglang-qwen3-32b-p5x4-d3x4",
        model=ModelRef(
            framework="sglang",
            model_id="Qwen/Qwen3-32B-FP8",
            inventory_sha256=SGLANG_INVENTORY_PATH.stem,
        ),
        pools=(
            PoolSpec("prefill", 5, 4, 4, 1, 1, 1, "h200"),
            PoolSpec("decode", 3, 4, 4, 1, 1, 1, "h200"),
        ),
        fabric=FabricSpec(400_000_000_000, 900_000_000_000),
        workload=WorkloadPoint(None, 4000, 500, 4250),
        sla=SlaSpec(10_000_000_000, 300_000_000_000),
        budget=BudgetSpec(32, None),
    )

    off_cand = candidate_from_sglang_inventory(
        SglangCandidateBuildConfig(enabled=False),
        manual_candidate=manual,
    )
    assert off_cand is manual

    built = candidate_from_sglang_inventory(
        SglangCandidateBuildConfig(
            enabled=True,
            candidate_id="sglang-qwen3-32b-p5x4-d3x4",
            role_configs=(
                {"disaggregation_mode": "prefill", "workers": 5, "tp_size": 4, "device": "h200"},
                {"disaggregation_mode": "decode", "workers": 3, "tp_size": 4, "device": "h200"},
            ),
            fabric=FabricSpec(400_000_000_000, 900_000_000_000),
            workload=WorkloadPoint(None, 4000, 500, 4250),
            sla=SlaSpec(10_000_000_000, 300_000_000_000),
            budget=BudgetSpec(32, None),
        ),
        inventory=sgl_inv,
        expected_inventory_sha256=SGLANG_INVENTORY_PATH.stem,
    )
    assert built == manual
    assert (
        candidate_key(built)
        == "99d573c748646c0e1ae7b78121085e91f86112c3b28b24d08946256bcb2e6d2b"
    )
    assert "sglang" not in sys.modules

    comb = candidate_from_sglang_inventory(
        SglangCandidateBuildConfig(
            enabled=True,
            candidate_id="sglang-qwen3-32b-comb-2x8",
            role_configs=(
                SglangRoleServerConfig(
                    disaggregation_mode="null",
                    workers=2,
                    tp_size=8,
                    device="h200",
                ),
            ),
            fabric=FabricSpec(400_000_000_000, 900_000_000_000),
            workload=WorkloadPoint(10, 4000, 500, 4250),
            sla=SlaSpec(10_000_000_000, 300_000_000_000),
            budget=BudgetSpec(32, 4),
        ),
        inventory=sgl_inv,
    )
    assert (
        candidate_key(comb)
        == "11a3ad25c6d4c579038647d6a71dd55fed09b948feebaccd096da6a15cfb15fa"
    )
    feas = check_feasibility(
        comb,
        static_rank_bytes_per_pool={"combined": 4_000_000_000},
        device_hbm_capacity_bytes={"h200": 141_000_000_000},
        structural_rendering=True,
        gpus_per_node=8,
    )
    assert feas.accepted
    assert feas.host_packing is not None
    assert (feas.host_packing.total_gpus, feas.host_packing.total_nodes) == (16, 2)

    with pytest.raises(ValueError, match="sglang"):
        candidate_from_sglang_inventory(
            SglangCandidateBuildConfig(
                enabled=True,
                candidate_id="bad-fw",
                role_configs=({"disaggregation_mode": "null", "tp_size": 4},),
                fabric=manual.fabric,
                workload=manual.workload,
                sla=manual.sla,
                budget=manual.budget,
            ),
            inventory=vllm_inv,
        )

    with pytest.raises(ValueError, match="scheduler-authority"):
        SglangRoleServerConfig.from_mapping(
            {"disaggregation_mode": "null", "tp_size": 4, "schedule_policy": "lpm"}
        )

    with pytest.raises(ValueError, match="disagrees"):
        candidate_from_sglang_inventory(
            SglangCandidateBuildConfig(
                enabled=True,
                candidate_id="bad-sha",
                role_configs=({"disaggregation_mode": "null", "tp_size": 4},),
                fabric=manual.fabric,
                workload=manual.workload,
                sla=manual.sla,
                budget=manual.budget,
            ),
            inventory=sgl_inv,
            expected_inventory_sha256="0" * 64,
        )


def test_deploy6_collective_profile_pricing_crossover_and_refusals() -> None:
    inv_sha = VLLM_INVENTORY_PATH.stem
    env = EnvelopeSpec(
        device="h200",
        peak_flops_per_second=1_979_000_000_000_000,
        hbm_bytes_per_second=4_800_000_000_000,
        efficiency=1.0,
        source="DECLARED H200 envelope",
    )
    cfg_local = CollectiveProfilePricingConfig(
        enabled=True,
        profile=B200_NCCL_2_27_LOCAL_PROFILE,
        collectives_per_step=128,
        gpus_per_node=8,
    )
    observed: dict[int, tuple[int, int, int]] = {}
    for tp in (2, 4, 8):
        cand = DeploymentCandidate(
            candidate_id=f"qwen32b-d-tp{tp}",
            model=ModelRef("vllm", "Qwen/Qwen3-32B-FP8", inv_sha),
            pools=(PoolSpec("combined", 1, tp, tp, 1, 1, 1, "h200"),),
            fabric=FabricSpec(400_000_000_000, 900_000_000_000),
            workload=WorkloadPoint(None, 4000, 500, 4250),
            sla=SlaSpec(10_000_000_000, 300_000_000_000),
            budget=BudgetSpec(32, None),
        )
        work = ModelWork(
            kernel_name=f"qwen3-32b-decode-tp{tp}",
            flops_per_batch_item=72_875_612_160 // tp,
            static_logical_hbm_bytes=31_983_534_080 // tp,
            dynamic_hbm_bytes_per_batch_item=1_114_112_000 // tp,
            logical_collective_bytes_per_gpu_per_batch_item=1_048_576,
            inventory_sha256=inv_sha,
            source="Qwen3-32B per-rank work",
        )
        est = estimate_decode_step_with_collective_profile(
            cand,
            8,
            EstimatorInputs(model_work=work, envelopes={"h200": env}),
            cfg_local,
        )
        observed[tp] = (
            est.kernel_floor.duration_ps,
            est.intra_floor.duration_ps,
            est.step_ps,
        )
    assert observed[2] == (4_260_044_800, 1_492_221_312, 4_260_044_800)
    assert observed[4] == (2_130_022_400, 2_195_067_776, 2_195_067_776)
    assert observed[8] == (1_065_011_200, 4_066_021_888, 4_066_021_888)

    # Cross-node 1-GPU-per-node TP2 A100 dedup profile
    cand_a100 = DeploymentCandidate(
        candidate_id="a100-2node-tp2",
        model=ModelRef("vllm", "Qwen/Qwen3-32B-FP8", inv_sha),
        pools=(PoolSpec("combined", 1, 2, 2, 1, 1, 1, "h200"),),
        fabric=FabricSpec(400_000_000_000, 900_000_000_000),
        workload=WorkloadPoint(None, 4000, 500, 4250),
        sla=SlaSpec(None, None),
        budget=BudgetSpec(32, None),
    )
    work_tp2 = ModelWork(
        kernel_name="qwen3-32b-decode-tp2",
        flops_per_batch_item=72_875_612_160 // 2,
        static_logical_hbm_bytes=31_983_534_080 // 2,
        dynamic_hbm_bytes_per_batch_item=1_114_112_000 // 2,
        logical_collective_bytes_per_gpu_per_batch_item=1_048_576,
        inventory_sha256=inv_sha,
        source="Qwen3-32B per-rank work",
    )
    est_cross = estimate_decode_step_with_collective_profile(
        cand_a100,
        8,
        EstimatorInputs(model_work=work_tp2, envelopes={"h200": env}),
        CollectiveProfilePricingConfig(
            enabled=True,
            profile=A100_NCCL_2_31_CROSS_NODE_SOCKET_DEDUP_PROFILE,
            collectives_per_step=128,
            gpus_per_node=1,
        ),
    )
    assert est_cross.fabric_floor.duration_ps == 26_915_858_816

    unattributed = CollectiveLatencyProfile(
        profile_id="unattributed-test",
        bandwidth_bytes_per_second=10_000_000_000,
        participant_latency_ps=((2, 1_000_000),),
        source_payload_bytes_min=8,
        source_payload_bytes_max=262_144,
        propagation_reference_ps=0,
        provenance=None,
    )
    with pytest.raises(ValueError, match="provenance"):
        estimate_decode_step_with_collective_profile(
            cand_a100,
            8,
            EstimatorInputs(model_work=work_tp2, envelopes={"h200": env}),
            CollectiveProfilePricingConfig(
                enabled=True,
                profile=unattributed,
                collectives_per_step=128,
            ),
        )


def test_deploy7_multiprocess_scan_byte_identity() -> None:
    inv_sha = "a" * 64
    env = EnvelopeSpec("h200", 1_979_000_000_000_000, 4_800_000_000_000, 1.0, "DECLARED")
    work = ModelWork(
        "synthetic-tp8",
        10_000_000_000,
        4_000_000_000,
        100_000_000,
        65_536,
        inv_sha,
        "DECLARED synthetic work",
    )
    cands = []
    for idx in range(24):
        pp = 2 if idx == 5 else 1
        engines = 10 if idx == 11 else 1
        cands.append(
            DeploymentCandidate(
                candidate_id=f"cand-{idx:03d}",
                model=ModelRef("vllm", "synthetic", inv_sha),
                pools=(PoolSpec("combined", engines, 8, 8 // pp, pp, 1, 1, "h200"),),
                fabric=FabricSpec(400_000_000_000, 900_000_000_000),
                workload=WorkloadPoint(None, 1024, 128, 2048),
                sla=SlaSpec(None, None),
                budget=BudgetSpec(32, None),
            )
        )
    s_inputs = ScanInputs(
        estimator_inputs=EstimatorInputs(model_work=work, envelopes={"h200": env}),
        static_rank_bytes_per_pool={"combined": 4_000_000_000},
        device_hbm_capacity_bytes={"h200": 141_000_000_000},
    )
    batches = (1, 4, 8, 16)
    rec_base = scan(cands, batches, s_inputs)
    rec_off = scan_parallel(
        cands, batches, s_inputs, MultiprocessScanConfig(enabled=False)
    )
    rec_par = scan_parallel(
        cands,
        batches,
        s_inputs,
        MultiprocessScanConfig(
            enabled=True, max_workers=2, chunk_size=5, start_method="spawn"
        ),
    )
    assert frontier_record_to_json(rec_off) == frontier_record_to_json(rec_base)
    assert frontier_record_to_json(rec_par) == frontier_record_to_json(rec_base)


def test_deploy9_enumeration_and_deploy10_isolation() -> None:
    frozen_pairs = enumerate_deployment_candidates(
        GeneralizedEnumerationConfig(enabled=False)
    )
    assert len(frozen_pairs) == 5070
    keys_sha = hashlib.sha256(
        "\n".join(candidate_key(c) for c, _ in frozen_pairs).encode("utf-8")
    ).hexdigest()
    assert (
        keys_sha
        == "cae60877627493e51f6dc8c0bdd757537c1b5e3cced628096379a4ada946e940"
    )

    inv_sha = VLLM_INVENTORY_PATH.stem
    parts = {
        w: DeclaredBytePartition(1, 0, "DECLARED zero-collective")
        for w in (1, 2, 4, 8, 16)
    }
    w_fam = DeclaredWidthFamily(
        (1, 2, 4, 8, 16), "DECLARED extended widths", byte_partitions=parts
    )
    b_fam = DeclaredBatchFamily((1, 8, 32, 64, 128), "DECLARED 5-point batch ladder")

    def _work(phase: str, tp: int) -> ModelWork:
        flops = 72_875_612_160 if phase == "decode" else 221_652_172_144_640
        kv = 1_114_112_000 if phase == "decode" else 917_504_000
        return ModelWork(
            f"qwen3-32b-fp8-{phase}-tp{tp}",
            flops // tp,
            31_983_534_080 // tp,
            kv // tp,
            0,
            inv_sha,
            "Qwen3-32B per-rank work",
        )

    gen_cfg = GeneralizedEnumerationConfig(
        enabled=True,
        prefill_widths=w_fam,
        decode_widths=w_fam,
        decode_batches=b_fam,
    )
    gen_pairs = enumerate_deployment_candidates(gen_cfg, work_lookup=_work)
    assert len(gen_pairs) == 8475
    env = EnvelopeSpec("h200", 1_979_000_000_000_000, 4_800_000_000_000, 1.0, "DECLARED")
    priced = price_generalized_comparison(
        gen_pairs, work_lookup=_work, envelope=env, config=gen_cfg
    )
    assert priced["service_feasible_count"] == 4843
    assert [p["candidate_id"] for p in priced["frontier"]] == [
        "p-tp1-w13-d-tp16-w1-b128",
        "p-tp1-w11-d-tp16-w1-b64",
        "p-tp8-w1-d-tp16-w1-b32",
        "p-tp2-w2-d-tp16-w1-b8",
        "p-tp1-w1-d-tp16-w1-b1",
    ]

    # DEPLOY-10: External display adapters & isolation
    vllm_bytes = json.dumps(
        [
            {"num_gpus": 8, "output_throughput": 6400.0, "mean_tpot_ms": 8.0, "mean_ttft_ms": 140.0, "max_concurrency": 64},
            {"num_gpus": 8, "output_throughput": 9600.0, "mean_tpot_ms": None, "mean_ttft_ms": None, "max_concurrency": 128},
        ]
    ).encode("utf-8")
    pin = ExternalComparisonSourcePin(
        adapter_kind="vllm-benchmark-serving-json-v1",
        tool="vllm-bench",
        tool_version="0.27.1",
        database="h200-sxm-vllm-0.27.1",
        workload_id="qwen3-32b-4k-500",
        prompt_tokens=4000,
        output_tokens=500,
        expected_source_sha256=hashlib.sha256(vllm_bytes).hexdigest(),
    )
    bundle = load_external_comparison_bundle(pin, vllm_bytes)
    assert all(r.evidence_class == "MEASURED-EXTERNAL" for r in bundle.rows)
    assert bundle.rows[1].to_external_anchor().y_only is True

    cand_one = DeploymentCandidate(
        candidate_id="iso-tp8",
        model=ModelRef("vllm", "Qwen/Qwen3-32B-FP8", inv_sha),
        pools=(PoolSpec("combined", 1, 8, 8, 1, 1, 1, "h200"),),
        fabric=FabricSpec(400_000_000_000, 900_000_000_000),
        workload=WorkloadPoint(None, 4000, 500, 4250),
        sla=SlaSpec(None, None),
        budget=BudgetSpec(32, None),
    )
    s_in = ScanInputs(
        estimator_inputs=EstimatorInputs(
            model_work=_work("decode", 8), envelopes={"h200": env}
        ),
        static_rank_bytes_per_pool={"combined": 4_000_000_000},
        device_hbm_capacity_bytes={"h200": 141_000_000_000},
    )
    rec0, rep0 = run_isolated_comparison_pricing([cand_one], [1, 8], s_in, bundles=())
    rec1, rep1 = run_isolated_comparison_pricing(
        [cand_one], [1, 8], s_in, bundles=(bundle,)
    )
    assert len(rec1.anchors) == 2
    assert rep1.intercepted_process_attempts == 0
    assert rep1.external_terms_in_estimator_inputs == 0
    assert rep1.external_terms_in_priced_stamps == 0
    assert rep0.priced_candidates_sha256 == rep1.priced_candidates_sha256
    assert attach_display_only_comparisons(rec0, ()) is rec0

    fc_res = json.loads(
        (REPO_ROOT / "examples/frontier_comparison_v1/results.json").read_text("utf-8")
    )
    p0 = prepare_comparison_plot_data(fc_res, ())
    p0_sha = hashlib.sha256(
        json.dumps(p0, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert (
        p0_sha
        == "ea77362966cdbeda070c114be06a822f510321c5d6818086870cc904acefb90d"
    )
