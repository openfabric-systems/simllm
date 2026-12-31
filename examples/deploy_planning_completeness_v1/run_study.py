# SPDX-FileCopyrightText: Copyright (c) 2026 Yifeng Wang
# SPDX-License-Identifier: Apache-2.0
"""Run or verify the pre-registered DEPLOY-3/6/7/9/10 planning completeness study."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[1]
if os.fspath(REPO_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(REPO_ROOT))

from simllm.calibration import BatchServicePoint
from simllm.deploy import (
    FORBIDDEN_SGLANG_SCHEDULER_FIELDS,
    BudgetSpec,
    CollectiveProfilePricingConfig,
    DeclaredBatchFamily,
    DeclaredBytePartition,
    DeclaredWidthFamily,
    DeploymentCandidate,
    EnvelopeSpec,
    EstimatorInputs,
    EvidenceClass,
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
    prepare_plot_v3,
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

RESULT_SCHEMA = "simllm-deploy-planning-completeness-results-v1"
FREEZE_COMMIT = "60d4d4a363c86d2c754bfe3bf1556f0576c915f9"
FREEZE_EXPECTATIONS_JSON_LF_SHA256 = (
    "1617bc7caba393cf19dd5dfcc2d938cd750cec388452dd20f2fd2ea4b1ac47d4"
)
FREEZE_EXPECTATIONS_MD_LF_SHA256 = (
    "83689aa08650a7636ac1e351639249a23170070f85266d9a07bfad8adccdc7b7"
)

EXPECTATIONS_JSON_PATH = STUDY_DIR / "expectations.json"
EXPECTATIONS_MD_PATH = STUDY_DIR / "expectations.md"
RESULTS_JSON_PATH = STUDY_DIR / "results.json"


def _sha256_raw(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _git_text(args: list[str]) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.rstrip("\r\n")


def _git_blob_lf_sha256(commit: str, rel_path: str) -> str:
    completed = subprocess.run(
        ["git", "show", f"{commit}:{rel_path}"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    return hashlib.sha256(completed.stdout.replace(b"\r\n", b"\n")).hexdigest()


@contextlib.contextmanager
def _forbid_process_creation(counter: list[int]):
    orig_popen = subprocess.Popen
    orig_spawn = getattr(os, "posix_spawn", None)
    orig_mp_start = multiprocessing.Process.start

    def _blocked(*_args: object, **_kwargs: object) -> Any:
        counter[0] += 1
        raise RuntimeError("unexpected subprocess creation on single-process lane")

    subprocess.Popen = _blocked  # type: ignore[assignment]
    if orig_spawn is not None:
        os.posix_spawn = _blocked  # type: ignore[assignment]
    multiprocessing.Process.start = _blocked  # type: ignore[assignment]
    try:
        yield
    finally:
        subprocess.Popen = orig_popen  # type: ignore[assignment]
        if orig_spawn is not None:
            os.posix_spawn = orig_spawn  # type: ignore[assignment]
        multiprocessing.Process.start = orig_mp_start  # type: ignore[assignment]


def _check_freeze_guard() -> dict[str, Any]:
    ancestor_rc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", FREEZE_COMMIT, "HEAD"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
    ).returncode
    touched = [
        line.strip()
        for line in _git_text(
            ["diff-tree", "--no-commit-id", "--name-only", "-r", FREEZE_COMMIT]
        ).splitlines()
        if line.strip()
    ]
    pure_freeze = bool(touched) and all(
        path.startswith("examples/deploy_planning_completeness_v1/")
        for path in touched
    )
    status_lines = [
        line
        for line in _git_text(["status", "--porcelain"]).splitlines()
        if line.strip()
    ]
    worktree_clean = len(status_lines) == 0
    json_worktree_sha = _sha256_lf(EXPECTATIONS_JSON_PATH)
    md_worktree_sha = _sha256_lf(EXPECTATIONS_MD_PATH)
    json_blob_sha = _git_blob_lf_sha256(
        FREEZE_COMMIT,
        "examples/deploy_planning_completeness_v1/expectations.json",
    )
    md_blob_sha = _git_blob_lf_sha256(
        FREEZE_COMMIT,
        "examples/deploy_planning_completeness_v1/expectations.md",
    )
    unchanged = (
        json_worktree_sha == FREEZE_EXPECTATIONS_JSON_LF_SHA256 == json_blob_sha
        and md_worktree_sha == FREEZE_EXPECTATIONS_MD_LF_SHA256 == md_blob_sha
    )
    passed = (
        ancestor_rc == 0 and pure_freeze and worktree_clean and unchanged
    )
    return {
        "passed": passed,
        "freeze_commit": FREEZE_COMMIT,
        "is_ancestor": ancestor_rc == 0,
        "freeze_touched_files": touched,
        "pure_expectations_only_commit": pure_freeze,
        "worktree_clean": worktree_clean,
        "expectations_json_lf_sha256": json_worktree_sha,
        "expectations_md_lf_sha256": md_worktree_sha,
        "unchanged_since_freeze": unchanged,
    }


def _check_locked_digests(expectations: dict[str, Any]) -> dict[str, Any]:
    locked: dict[str, str] = expectations["locked_files_sha256"]
    rows: dict[str, dict[str, Any]] = {}
    all_ok = True
    for rel_path, expected_sha in locked.items():
        full_path = REPO_ROOT / rel_path
        raw_sha = _sha256_raw(full_path)
        if full_path.suffix in {".pdf", ".png"}:
            matched = raw_sha == expected_sha
            obs_sha = raw_sha
        else:
            lf_sha = _sha256_lf(full_path)
            matched = expected_sha in {raw_sha, lf_sha}
            obs_sha = lf_sha if lf_sha == expected_sha else raw_sha
        all_ok &= matched
        rows[rel_path] = {
            "expected_sha256": expected_sha,
            "observed_sha256": obs_sha,
            "matched": matched,
        }
    return {"passed": all_ok, "files": rows}


def _qwen32b_work_derivation(inventory: dict[str, Any]) -> dict[str, int]:
    cases = {c["case_id"]: c for c in inventory["cases"]}
    decode = cases["db-train-b1-c2048"]
    prefill = cases["cp-train-r4-t128"]
    static_bytes = sum(
        p["aggregate_hbm_bytes"]
        for p in decode["kernel_projections"]
        if p["family_id"] != "kv_read"
    )
    decode_fixed_flops = sum(
        p["aggregate_flops"]
        for p in decode["kernel_projections"]
        if p["family_id"] != "attn_score"
    )
    decode_score = next(
        p for p in decode["kernel_projections"] if p["family_id"] == "attn_score"
    )["aggregate_flops"]
    kv_per_token = (
        next(p for p in decode["kernel_projections"] if p["family_id"] == "kv_read")[
            "aggregate_hbm_bytes"
        ]
        // 2048
    )
    decode_flops = decode_fixed_flops + (decode_score // 2048) * 4250
    decode_kv = kv_per_token * 4250

    linear_prefill = (
        sum(
            p["aggregate_flops"]
            for p in prefill["kernel_projections"]
            if p["family_id"] in {"attn_gemm", "mlp_gemm"}
        )
        // 128
    )
    prefill_score_per_pair = next(
        p for p in prefill["kernel_projections"] if p["family_id"] == "attn_score"
    )["aggregate_flops"] // (128 * 128)
    lm_head_per_req = (
        next(p for p in prefill["kernel_projections"] if p["family_id"] == "lm_head")[
            "aggregate_flops"
        ]
        // 4
    )
    prefill_flops = (
        linear_prefill * 3500 + prefill_score_per_pair * (3500**2) + lm_head_per_req
    )
    prefill_kv = kv_per_token * 3500
    return {
        "static_parameter_bytes": static_bytes,
        "decode_flops": decode_flops,
        "decode_kv_bytes": decode_kv,
        "prefill_flops": prefill_flops,
        "prefill_kv_bytes": prefill_kv,
    }


def _h200_envelope(efficiency: Decimal) -> EnvelopeSpec:
    return EnvelopeSpec(
        device="h200",
        peak_flops_per_second=1_979_000_000_000_000,
        hbm_bytes_per_second=4_800_000_000_000,
        efficiency=float(efficiency),
        source=(
            "DECLARED NVIDIA H200 SXM public specification: dense FP8 is "
            "1.979e15 flop/s after removing the documented sparsity factor; "
            "HBM is 4.8e12 byte/s"
        ),
    )


def evaluate_study() -> dict[str, Any]:
    expectations = json.loads(EXPECTATIONS_JSON_PATH.read_text(encoding="utf-8"))
    g1 = _check_freeze_guard()
    g2 = _check_locked_digests(expectations)

    sgl_inv_path = (
        REPO_ROOT
        / "offline/calibration/model-inventories"
        / "d25471742a987e31d872dc6fbf8c60ee8746ba17eb25e95a245689064ed3a8d7.json"
    )
    vllm_inv_path = (
        REPO_ROOT
        / "offline/calibration/model-inventories"
        / "c8832ba8ba21e49517b6b74e89554c2abdb0d9e76530f647a7849f3f8448ec56.json"
    )
    sgl_inv = json.loads(sgl_inv_path.read_text(encoding="utf-8"))
    vllm_inv = json.loads(vllm_inv_path.read_text(encoding="utf-8"))
    deriv = _qwen32b_work_derivation(vllm_inv)
    sgl_deriv = _qwen32b_work_derivation(sgl_inv)

    spawn_counter = [0]

    with _forbid_process_creation(spawn_counter):
        # E1 & E2: DEPLOY-3 SGLang candidate construction
        manual_disagg = DeploymentCandidate(
            candidate_id="sglang-qwen3-32b-p5x4-d3x4",
            model=ModelRef(
                framework="sglang",
                model_id="Qwen/Qwen3-32B-FP8",
                inventory_sha256=sgl_inv_path.stem,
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
            manual_candidate=manual_disagg,
        )
        built_disagg = candidate_from_sglang_inventory(
            SglangCandidateBuildConfig(
                enabled=True,
                candidate_id="sglang-qwen3-32b-p5x4-d3x4",
                role_configs=(
                    {
                        "disaggregation_mode": "prefill",
                        "workers": 5,
                        "tp_size": 4,
                        "device": "h200",
                    },
                    {
                        "disaggregation_mode": "decode",
                        "workers": 3,
                        "tp_size": 4,
                        "device": "h200",
                    },
                ),
                fabric=manual_disagg.fabric,
                workload=manual_disagg.workload,
                sla=manual_disagg.sla,
                budget=manual_disagg.budget,
            ),
            inventory=sgl_inv,
            expected_inventory_sha256=sgl_inv_path.stem,
        )
        e1_key = candidate_key(built_disagg)
        e1_exp = expectations["exact_oracles"][
            "E1_deploy3_sglang_disaggregated_candidate_key"
        ]
        e1_pass = (
            built_disagg == manual_disagg
            and e1_key == e1_exp["candidate_key"]
            and (off_cand is manual_disagg)
        )

        built_comb = candidate_from_sglang_inventory(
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
        e2_key = candidate_key(built_comb)
        e2_feas = check_feasibility(
            built_comb,
            static_rank_bytes_per_pool={"combined": sgl_deriv["static_parameter_bytes"] // 8},
            device_hbm_capacity_bytes={"h200": 141_000_000_000},
            structural_rendering=True,
            gpus_per_node=8,
        )
        e2_exp = expectations["exact_oracles"][
            "E2_deploy3_sglang_combined_candidate_key_and_packing"
        ]
        e2_pass = (
            e2_key == e2_exp["candidate_key"]
            and e2_feas.accepted is True
            and e2_feas.host_packing is not None
            and e2_feas.host_packing.total_gpus == 16
            and e2_feas.host_packing.total_nodes == 2
        )

        # E3: DEPLOY-6 disabled identity on CORE-62 18-point compatibility grid
        core62_exp = json.loads(
            (REPO_ROOT / "examples/deployment_frontier_v1/expectations.json").read_text(
                encoding="utf-8"
            )
        )
        core62_res = json.loads(
            (REPO_ROOT / "examples/deployment_frontier_v1/result.json").read_text(
                encoding="utf-8"
            )
        )
        core62_inv_sha = (
            "ee154ed5f07c104269df9cf60d8730b8c6dced0ccf619fb7ff7146ec2ddfd5a2"
        )
        inv_meta = core62_exp["model_inventory"]
        core62_work = ModelWork(
            kernel_name=inv_meta["unit_id"],
            flops_per_batch_item=inv_meta["flops_per_batch_item"],
            static_logical_hbm_bytes=inv_meta["static_logical_hbm_bytes"],
            dynamic_hbm_bytes_per_batch_item=inv_meta["dynamic_hbm_bytes_per_batch_item"],
            logical_collective_bytes_per_gpu_per_batch_item=inv_meta[
                "network_geometry"
            ]["logical_collective_bytes_per_gpu_per_batch_item"],
            inventory_sha256=core62_inv_sha,
            source=(
                f"{inv_meta['path']} unit:{inv_meta['unit_id']} "
                f"case:{inv_meta['case_id']} rank:{inv_meta['rank_class']}"
            ),
        )
        env_src = (
            f"{core62_exp['gpu_envelopes']['source_path']} "
            f"sha256:{core62_exp['gpu_envelopes']['source_sha256']}"
        )
        core62_envs = {
            dev: EnvelopeSpec(
                device=dev,
                peak_flops_per_second=core62_exp["gpu_envelopes"][dev][
                    "peak_flops_per_second"
                ],
                hbm_bytes_per_second=core62_exp["gpu_envelopes"][dev][
                    "hbm_bytes_per_second"
                ],
                efficiency=core62_exp["gpu_envelopes"]["efficiency"],
                source=env_src,
            )
            for dev in ("b100", "h100")
        }
        oracle_by_cell = {
            (pt["configuration_id"], int(pt["batch_per_gpu"])): int(
                pt["accounting"]["analytical_step_ps"]
            )
            for pt in core62_res["points"]
        }
        core62_errors: list[int] = []
        core62_spots: dict[str, int] = {}
        for cfg_obj in core62_exp["configurations"]:
            width = cfg_obj["gpus_per_node"] * cfg_obj["node_count"]
            c62 = DeploymentCandidate(
                candidate_id=cfg_obj["id"],
                model=ModelRef("sglang", "deepseek-ai/DeepSeek-V3", core62_inv_sha),
                pools=(
                    PoolSpec(
                        "decode",
                        1,
                        width,
                        8,
                        1,
                        max(1, width // 8),
                        1,
                        cfg_obj["gpu"],
                    ),
                ),
                fabric=FabricSpec(400_000_000_000, 100_000_000_000),
                workload=WorkloadPoint(100, 1, 1, 2000),
                sla=SlaSpec(None, None),
                budget=BudgetSpec(width, cfg_obj["node_count"]),
            )
            for b in (1, 2, 4, 8, 16, 32):
                est62 = estimate_decode_step_with_collective_profile(
                    c62,
                    b,
                    EstimatorInputs(model_work=core62_work, envelopes=core62_envs),
                    CollectiveProfilePricingConfig(enabled=False),
                )
                core62_errors.append(
                    abs(est62.analytical_step_ps - oracle_by_cell[(cfg_obj["id"], b)])
                )
                spot_key = f"{cfg_obj['id']}:{b}"
                if spot_key in expectations["exact_oracles"][
                    "E3_deploy6_disabled_core62_reproduction"
                ]["spot_analytical_step_ps"]:
                    core62_spots[spot_key] = est62.analytical_step_ps
        e3_exp = expectations["exact_oracles"]["E3_deploy6_disabled_core62_reproduction"]
        e3_pass = (
            len(core62_errors) == 18
            and max(core62_errors) == 0
            and core62_spots == e3_exp["spot_analytical_step_ps"]
        )

        # E4 & B2: DEPLOY-6 B200_NCCL_2_27_LOCAL_PROFILE crossover at B=8 and B=128
        env_h200_1 = _h200_envelope(Decimal("1.0"))
        b200_local_cfg = CollectiveProfilePricingConfig(
            enabled=True,
            profile=B200_NCCL_2_27_LOCAL_PROFILE,
            collectives_per_step=128,
            gpus_per_node=8,
        )
        e4_obs: dict[str, dict[str, int]] = {}
        b2_base_b8: dict[int, int] = {}
        b2_prof_b8: dict[int, int] = {}
        b2_prof_b128: dict[int, int] = {}
        for tp in (2, 4, 8):
            c_tp = DeploymentCandidate(
                candidate_id=f"qwen32b-local-tp{tp}",
                model=ModelRef("vllm", "Qwen/Qwen3-32B-FP8", vllm_inv_path.stem),
                pools=(PoolSpec("combined", 1, tp, tp, 1, 1, 1, "h200"),),
                fabric=FabricSpec(400_000_000_000, 900_000_000_000),
                workload=WorkloadPoint(None, 4000, 500, 4250),
                sla=SlaSpec(None, None),
                budget=BudgetSpec(32, None),
            )
            w_zero = ModelWork(
                f"qwen32b-dec-zero-tp{tp}",
                deriv["decode_flops"] // tp,
                deriv["static_parameter_bytes"] // tp,
                deriv["decode_kv_bytes"] // tp,
                0,
                vllm_inv_path.stem,
                "Qwen3-32B zero-collective baseline",
            )
            w_64k = ModelWork(
                f"qwen32b-dec-64k-tp{tp}",
                deriv["decode_flops"] // tp,
                deriv["static_parameter_bytes"] // tp,
                deriv["decode_kv_bytes"] // tp,
                1_048_576,  # 128 * 65536 / 8
                vllm_inv_path.stem,
                "Qwen3-32B 64KiB/collective at B=8",
            )
            w_256k_b128 = ModelWork(
                f"qwen32b-dec-256k-tp{tp}",
                deriv["decode_flops"] // tp,
                deriv["static_parameter_bytes"] // tp,
                deriv["decode_kv_bytes"] // tp,
                262_144,  # 128 * 262144 / 128
                vllm_inv_path.stem,
                "Qwen3-32B 256KiB/collective at B=128",
            )
            est_base = estimate_decode_step_with_collective_profile(
                c_tp,
                8,
                EstimatorInputs(model_work=w_zero, envelopes={"h200": env_h200_1}),
                CollectiveProfilePricingConfig(enabled=False),
            )
            est_prof8 = estimate_decode_step_with_collective_profile(
                c_tp,
                8,
                EstimatorInputs(model_work=w_64k, envelopes={"h200": env_h200_1}),
                b200_local_cfg,
            )
            est_prof128 = estimate_decode_step_with_collective_profile(
                c_tp,
                128,
                EstimatorInputs(model_work=w_256k_b128, envelopes={"h200": env_h200_1}),
                b200_local_cfg,
            )
            ep_bytes = (65536 * 2 * (tp - 1)) // tp
            e4_obs[f"tp{tp}"] = {
                "endpoint_bytes": ep_bytes,
                "kernel_floor_ps": est_prof8.kernel_floor.duration_ps,
                "intra_floor_ps": est_prof8.intra_floor.duration_ps,
                "step_ps": est_prof8.step_ps,
            }
            b2_base_b8[tp] = est_base.step_ps
            b2_prof_b8[tp] = est_prof8.step_ps
            b2_prof_b128[tp] = est_prof128.step_ps

        e4_exp = expectations["exact_oracles"][
            "E4_deploy6_b200_local_profile_decode_crossover"
        ]
        e4_pass = all(
            e4_obs[f"tp{tp}"] == e4_exp[f"tp{tp}"] for tp in (2, 4, 8)
        )

        # E5: DEPLOY-6 A100 cross-node dedup profile exact pricing
        c_cross = DeploymentCandidate(
            candidate_id="a100-cross-node-tp2",
            model=ModelRef("vllm", "Qwen/Qwen3-32B-FP8", vllm_inv_path.stem),
            pools=(PoolSpec("combined", 1, 2, 2, 1, 1, 1, "h200"),),
            fabric=FabricSpec(400_000_000_000, 900_000_000_000),
            workload=WorkloadPoint(None, 4000, 500, 4250),
            sla=SlaSpec(None, None),
            budget=BudgetSpec(32, None),
        )
        w_cross = ModelWork(
            "qwen32b-cross-tp2",
            deriv["decode_flops"] // 2,
            deriv["static_parameter_bytes"] // 2,
            deriv["decode_kv_bytes"] // 2,
            1_048_576,
            vllm_inv_path.stem,
            "Qwen3-32B 64KiB/collective at B=8",
        )
        est_e5 = estimate_decode_step_with_collective_profile(
            c_cross,
            8,
            EstimatorInputs(model_work=w_cross, envelopes={"h200": env_h200_1}),
            CollectiveProfilePricingConfig(
                enabled=True,
                profile=A100_NCCL_2_31_CROSS_NODE_SOCKET_DEDUP_PROFILE,
                collectives_per_step=128,
                gpus_per_node=1,
            ),
        )
        e5_exp = expectations["exact_oracles"][
            "E5_deploy6_a100_cross_node_dedup_profile_pricing"
        ]
        e5_pass = est_e5.fabric_floor.duration_ps == e5_exp["fabric_floor_ps"]

        # B1: Framework-neutral SGLang vs vLLM pricing parity with distinct keys
        vllm_disagg = DeploymentCandidate(
            candidate_id="sglang-qwen3-32b-p5x4-d3x4",
            model=ModelRef("vllm", "Qwen/Qwen3-32B-FP8", vllm_inv_path.stem),
            pools=built_disagg.pools,
            fabric=built_disagg.fabric,
            workload=built_disagg.workload,
            sla=built_disagg.sla,
            budget=built_disagg.budget,
        )
        sgl_w4 = ModelWork(
            "qwen32b-sgl-tp4",
            sgl_deriv["decode_flops"] // 4,
            sgl_deriv["static_parameter_bytes"] // 4,
            sgl_deriv["decode_kv_bytes"] // 4,
            0,
            sgl_inv_path.stem,
            "SGLang Qwen3-32B per-rank work",
        )
        vllm_w4 = ModelWork(
            "qwen32b-vllm-tp4",
            deriv["decode_flops"] // 4,
            deriv["static_parameter_bytes"] // 4,
            deriv["decode_kv_bytes"] // 4,
            0,
            vllm_inv_path.stem,
            "vLLM Qwen3-32B per-rank work",
        )
        sgl_step = estimate_decode_step_with_collective_profile(
            built_disagg,
            64,
            EstimatorInputs(model_work=sgl_w4, envelopes={"h200": env_h200_1}),
        )
        vllm_step = estimate_decode_step_with_collective_profile(
            vllm_disagg,
            64,
            EstimatorInputs(model_work=vllm_w4, envelopes={"h200": env_h200_1}),
        )
        b1_pass = (
            candidate_key(built_disagg) != candidate_key(vllm_disagg)
            and (sgl_step.step_ps - vllm_step.step_ps) == 0
        )

        b2_pass = (
            min(b2_base_b8, key=b2_base_b8.get) == 8  # type: ignore[arg-type]
            and min(b2_prof_b8, key=b2_prof_b8.get) == 4  # type: ignore[arg-type]
            and min(b2_prof_b128, key=b2_prof_b128.get) == 8  # type: ignore[arg-type]
        )

        # DEPLOY-7 single-process lane (under process guard!)
        grid_240: list[DeploymentCandidate] = []
        for idx in range(240):
            pp = 2 if idx % 40 == 7 else 1
            engines = 8 if idx % 40 == 19 else 1
            rank_overload = idx % 40 == 31
            cid = f"scan240-{'ovl-' if rank_overload else ''}{idx:03d}"
            grid_240.append(
                DeploymentCandidate(
                    candidate_id=cid,
                    model=ModelRef("vllm", "Qwen/Qwen3-32B-FP8", vllm_inv_path.stem),
                    pools=(
                        PoolSpec("combined", engines, 8, 8 // pp, pp, 1, 1, "h200"),
                    ),
                    fabric=FabricSpec(400_000_000_000, 900_000_000_000),
                    workload=WorkloadPoint(None, 4000, 500, 4250),
                    sla=SlaSpec(None, None),
                    budget=BudgetSpec(32, None),
                )
            )
        w_tp8 = ModelWork(
            "qwen32b-tp8",
            deriv["decode_flops"] // 8,
            deriv["static_parameter_bytes"] // 8,
            deriv["decode_kv_bytes"] // 8,
            65_536,
            vllm_inv_path.stem,
            "Qwen3-32B TP8 scan work",
        )

        def _static_resolver(cand: DeploymentCandidate) -> dict[str, int]:
            if "-ovl-" in cand.candidate_id:
                return {"combined": 200_000_000_000}
            return {"combined": deriv["static_parameter_bytes"] // 8}

        scan240_inputs = ScanInputs(
            estimator_inputs=EstimatorInputs(
                model_work=w_tp8, envelopes={"h200": env_h200_1}
            ),
            static_rank_bytes_per_pool=_static_resolver,
            device_hbm_capacity_bytes={"h200": 141_000_000_000},
        )
        batches_6 = (1, 2, 4, 8, 16, 32)
        rec_base_240 = scan(grid_240, batches_6, scan240_inputs)
        rec_off_240 = scan_parallel(
            grid_240,
            batches_6,
            scan240_inputs,
            MultiprocessScanConfig(enabled=False),
        )
        sha_base_240 = _canonical_sha256(frontier_record_to_json(rec_base_240))
        sha_off_240 = _canonical_sha256(frontier_record_to_json(rec_off_240))

        # E7 & E8 & B4: DEPLOY-9 enumeration
        def _qwen_work_lookup(phase: str, tp: int) -> ModelWork | None:
            if tp not in {1, 2, 4, 8, 16}:
                return None
            flops = deriv["decode_flops"] if phase == "decode" else deriv["prefill_flops"]
            kv = (
                deriv["decode_kv_bytes"]
                if phase == "decode"
                else deriv["prefill_kv_bytes"]
            )
            return ModelWork(
                f"qwen3-32b-fp8-{phase}-tp{tp}",
                flops // tp,
                deriv["static_parameter_bytes"] // tp,
                kv // tp,
                0,
                vllm_inv_path.stem,
                (
                    "Qwen3-32B inventory whole-model logical work divided by the "
                    "tensor-parallel width per rank; FP8 weights use one byte per "
                    "parameter; KV bytes use the frozen workload context"
                ),
            )

        frozen_pairs = enumerate_deployment_candidates(
            GeneralizedEnumerationConfig(enabled=False)
        )
        frozen_keys_sha = hashlib.sha256(
            "\n".join(candidate_key(c) for c, _ in frozen_pairs).encode("utf-8")
        ).hexdigest()
        frozen_arms_sha: dict[str, str] = {}
        frozen_arms_cnt: dict[str, int] = {}
        for arm_str in ("0.6", "0.8", "1.0"):
            arm_priced = price_generalized_comparison(
                frozen_pairs,
                work_lookup=_qwen_work_lookup,
                envelope=_h200_envelope(Decimal(arm_str)),
                config=GeneralizedEnumerationConfig(enabled=False),
            )
            frozen_arms_cnt[arm_str] = arm_priced["frontier_count"]
            frozen_arms_sha[arm_str] = _canonical_sha256(arm_priced["frontier"])

        e7_exp = expectations["exact_oracles"][
            "E7_deploy9_disabled_frozen_comparison_reproduction"
        ]
        e7_pass = (
            len(frozen_pairs) == e7_exp["candidate_count"]
            and frozen_keys_sha == e7_exp["candidate_keys_sha256"]
            and frozen_arms_cnt == e7_exp["frontier_counts"]
            and frozen_arms_sha == e7_exp["frontier_sha256"]
        )

        zero_parts = {
            w: DeclaredBytePartition(1, 0, "DECLARED zero-collective device roofline")
            for w in (1, 2, 4, 8, 16)
        }
        w_fam_1_16 = DeclaredWidthFamily(
            (1, 2, 4, 8, 16),
            "DECLARED Qwen3-32B extended TP1..TP16 family",
            byte_partitions=zero_parts,
        )
        b_fam_5 = DeclaredBatchFamily(
            (1, 8, 32, 64, 128),
            "DECLARED 5-point decode batch family",
        )
        gen_cfg = GeneralizedEnumerationConfig(
            enabled=True,
            prefill_widths=w_fam_1_16,
            decode_widths=w_fam_1_16,
            decode_batches=b_fam_5,
        )
        gen_pairs = enumerate_deployment_candidates(
            gen_cfg, work_lookup=_qwen_work_lookup
        )
        gen_priced = price_generalized_comparison(
            gen_pairs,
            work_lookup=_qwen_work_lookup,
            envelope=env_h200_1,
            config=gen_cfg,
        )
        e8_exp = expectations["exact_oracles"][
            "E8_deploy9_generalized_widths_1_to_16_frontier"
        ]
        e8_ids = [p["candidate_id"] for p in gen_priced["frontier"]]
        e8_steps = [p["decode_step_ps"] for p in gen_priced["frontier"]]
        e8_pass = (
            len(gen_pairs) == e8_exp["candidate_count"]
            and gen_priced["service_feasible_count"] == e8_exp["sla_eligible_count"]
            and e8_ids == e8_exp["frontier_ids"]
            and e8_steps == e8_exp["frontier_decode_step_ps"]
        )

        # B4: Caller-declared non-sorted width/batch order & combined-pool enumeration
        unsorted_w = DeclaredWidthFamily(
            (8, 2, 4), "DECLARED custom order", byte_partitions=zero_parts
        )
        unsorted_b = DeclaredBatchFamily((32, 8, 1), "DECLARED custom batch order")
        comb_cfg = GeneralizedEnumerationConfig(
            enabled=True,
            combined_widths=unsorted_w,
            decode_batches=unsorted_b,
            pool_mode="combined",
            gpu_budget=16,
        )
        comb_pairs = enumerate_deployment_candidates(
            comb_cfg, work_lookup=_qwen_work_lookup
        )
        comb_priced = price_generalized_comparison(
            comb_pairs,
            work_lookup=_qwen_work_lookup,
            envelope=env_h200_1,
            config=comb_cfg,
        )
        first_three_ids = [c.candidate_id for c, _ in comb_pairs[:3]]
        b4_pass = (
            first_three_ids == ["c-tp8-w1-b32", "c-tp8-w1-b8", "c-tp8-w1-b1"]
            and comb_priced["candidate_count"] == len(comb_pairs) > 0
        )

        # E9, E10 & B5: DEPLOY-10 display-only external comparison adapters
        fc_res = json.loads(
            (REPO_ROOT / "examples/frontier_comparison_v1/results.json").read_text(
                encoding="utf-8"
            )
        )
        plot_empty = prepare_comparison_plot_data(fc_res, ())
        plot_empty_sha = _canonical_sha256(plot_empty)
        rec_unmodified = attach_display_only_comparisons(rec_base_240, ())
        e9_exp = expectations["exact_oracles"]["E9_deploy10_zero_adapter_preservation"]
        e9_pass = (
            plot_empty_sha == e9_exp["comparison_plot_data_sha256"]
            and frontier_record_to_json(rec_unmodified)
            == frontier_record_to_json(rec_base_240)
            and _sha256_raw(
                REPO_ROOT
                / "examples/frontier_comparison_v1/figures/frontier-comparison.pdf"
            )
            == expectations["locked_files_sha256"][
                "examples/frontier_comparison_v1/figures/frontier-comparison.pdf"
            ]
            and _sha256_raw(
                REPO_ROOT
                / "examples/frontier_comparison_v1/figures/frontier-comparison.png"
            )
            == expectations["locked_files_sha256"][
                "examples/frontier_comparison_v1/figures/frontier-comparison.png"
            ]
        )

        vllm_bench_bytes = json.dumps(
            {
                "runs": [
                    {
                        "num_gpus": 8,
                        "output_throughput": 6800.0,
                        "mean_tpot_ms": 8.0,
                        "mean_ttft_ms": 145.0,
                        "max_concurrency": 64,
                    },
                    {
                        "num_gpus": 8,
                        "output_throughput": 9200.0,
                        "mean_tpot_ms": None,
                        "mean_ttft_ms": None,
                        "max_concurrency": 128,
                    },
                ]
            },
            sort_keys=True,
        ).encode("utf-8")
        sgl_bench_bytes = (
            json.dumps(
                {
                    "num_gpus": 8,
                    "output_throughput": 7200.0,
                    "mean_tpot_ms": 7.5,
                    "mean_ttft_ms": 132.0,
                    "max_concurrency": 64,
                },
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
        planner_csv_bytes = (
            b"tokens_per_second_per_user,tokens_per_second_per_gpu,ttft_ms,tpot_ms,concurrency,num_gpus\n"
            b"120.5,910.25,150.0,8.3,64,16\n"
            b",1180.0,,,128,16\n"
        )

        b_vllm = load_external_comparison_bundle(
            ExternalComparisonSourcePin(
                adapter_kind="vllm-benchmark-serving-json-v1",
                tool="vllm-benchmark-serving",
                tool_version="0.27.1",
                database="h200-sxm-vllm-0.27.1",
                workload_id="qwen3-32b-4k-500",
                prompt_tokens=4000,
                output_tokens=500,
                expected_source_sha256=hashlib.sha256(vllm_bench_bytes).hexdigest(),
            ),
            vllm_bench_bytes,
        )
        b_sgl = load_external_comparison_bundle(
            ExternalComparisonSourcePin(
                adapter_kind="sglang-bench-serving-jsonl-v1",
                tool="sglang-bench-serving",
                tool_version="0.5.19",
                database="h200-sxm-sglang-0.5.19",
                workload_id="qwen3-32b-4k-500",
                prompt_tokens=4000,
                output_tokens=500,
                expected_source_sha256=hashlib.sha256(sgl_bench_bytes).hexdigest(),
            ),
            sgl_bench_bytes,
        )
        b_csv = load_external_comparison_bundle(
            ExternalComparisonSourcePin(
                adapter_kind="external-planner-csv-v1",
                tool="genai-perf-planner",
                tool_version="25.03",
                database="h200-sxm-genai-perf-25.03",
                workload_id="qwen3-32b-4k-500",
                prompt_tokens=4000,
                output_tokens=500,
                expected_source_sha256=hashlib.sha256(planner_csv_bytes).hexdigest(),
            ),
            planner_csv_bytes,
        )

        iso_cands = grid_240[:6]
        rec_iso_none, rep_none = run_isolated_comparison_pricing(
            iso_cands, (1, 8, 32), scan240_inputs, bundles=()
        )
        rec_iso_all, rep_all = run_isolated_comparison_pricing(
            iso_cands,
            (1, 8, 32),
            scan240_inputs,
            bundles=(b_vllm, b_sgl, b_csv),
        )
        _, rep_perm = run_isolated_comparison_pricing(
            iso_cands,
            (1, 8, 32),
            scan240_inputs,
            bundles=(b_csv, b_vllm),
        )
        all_rows = (*b_vllm.rows, *b_sgl.rows, *b_csv.rows)
        e10_pass = (
            all(r.evidence_class == "MEASURED-EXTERNAL" for r in all_rows)
            and rep_all.intercepted_process_attempts == 0
            and rep_all.external_terms_in_estimator_inputs == 0
            and rep_all.external_terms_in_priced_stamps == 0
            and rep_all.attached_external_rows == 5
            and rep_none.priced_candidates_sha256
            == rep_all.priced_candidates_sha256
            == rep_perm.priced_candidates_sha256
        )

        plot_v3_all = prepare_plot_v3(rec_iso_all)
        plot_v3_none = prepare_plot_v3(rec_iso_none)
        b5_pass = (
            b_vllm.rows[1].to_external_anchor().y_only is True
            and b_csv.rows[1].to_external_anchor().y_only is True
            and plot_v3_all["curves"] == plot_v3_none["curves"]
            and plot_v3_all["y_only_anchor"] is not None
            and "x" not in plot_v3_all["y_only_anchor"]
        )

    single_process_spawns = spawn_counter[0]
    g3_pass = single_process_spawns == 0
    g4_pass = "sglang" not in sys.modules and len(FORBIDDEN_SGLANG_SCHEDULER_FIELDS) >= 8

    # E6 & B3: DEPLOY-7 multiprocess runner (intentionally spawns workers outside G3 guard)
    rec_par_4_17 = scan_parallel(
        grid_240,
        batches_6,
        scan240_inputs,
        MultiprocessScanConfig(
            enabled=True, max_workers=4, chunk_size=17, start_method="spawn"
        ),
    )
    sha_par_4_17 = _canonical_sha256(frontier_record_to_json(rec_par_4_17))
    e6_pass = (
        single_process_spawns == 0
        and sha_base_240 == sha_off_240 == sha_par_4_17
    )

    b3_shas: set[str] = {sha_base_240}
    for workers, csize in ((1, 1), (2, 17), (4, 64)):
        rec_var = scan_parallel(
            grid_240[:40],
            batches_6,
            scan240_inputs,
            MultiprocessScanConfig(
                enabled=True,
                max_workers=workers,
                chunk_size=csize,
                start_method="spawn",
            ),
        )
        b3_shas.add(_canonical_sha256(frontier_record_to_json(rec_var)))
    sha_base_40 = _canonical_sha256(
        frontier_record_to_json(scan(grid_240[:40], batches_6, scan240_inputs))
    )
    b3_shas.discard(sha_base_240)
    b3_pass = b3_shas == {sha_base_40}

    # Refusal controls R1..R12
    def _expect_raises(fn) -> bool:
        try:
            fn()
        except (ValueError, TypeError):
            return True
        return False

    r1 = _expect_raises(
        lambda: candidate_from_sglang_inventory(
            SglangCandidateBuildConfig(
                enabled=True,
                candidate_id="r1",
                role_configs=({"disaggregation_mode": "null", "tp_size": 4},),
                fabric=manual_disagg.fabric,
                workload=manual_disagg.workload,
                sla=manual_disagg.sla,
                budget=manual_disagg.budget,
            ),
            inventory=vllm_inv,
        )
    )
    r2 = _expect_raises(
        lambda: SglangRoleServerConfig.from_mapping(
            {"disaggregation_mode": "null", "tp_size": 4, "chunked_prefill_size": 8192}
        )
    )
    r3 = _expect_raises(
        lambda: candidate_from_sglang_inventory(
            SglangCandidateBuildConfig(
                enabled=True,
                candidate_id="r3",
                role_configs=({"disaggregation_mode": "null", "tp_size": 4},),
                fabric=manual_disagg.fabric,
                workload=manual_disagg.workload,
                sla=manual_disagg.sla,
                budget=manual_disagg.budget,
            ),
            inventory=sgl_inv,
            expected_inventory_sha256="f" * 64,
        )
    )
    unattrib_prof = CollectiveLatencyProfile(
        profile_id="unattrib",
        bandwidth_bytes_per_second=10_000_000_000,
        participant_latency_ps=((2, 1_000_000),),
        source_payload_bytes_min=8,
        source_payload_bytes_max=262_144,
        propagation_reference_ps=0,
        provenance=None,
    )
    r4 = _expect_raises(
        lambda: estimate_decode_step_with_collective_profile(
            c_cross,
            8,
            EstimatorInputs(model_work=w_cross, envelopes={"h200": env_h200_1}),
            CollectiveProfilePricingConfig(
                enabled=True, profile=unattrib_prof, collectives_per_step=128
            ),
        )
    )
    r5 = _expect_raises(
        lambda: estimate_decode_step_with_collective_profile(
            c_cross,
            256,  # 256 * 1_048_576 / 128 = 2_097_152 > 262_144 max envelope
            EstimatorInputs(model_work=w_cross, envelopes={"h200": env_h200_1}),
            b200_local_cfg,
        )
    )
    r6 = (
        _expect_raises(lambda: MultiprocessScanConfig(enabled=True, max_workers=0))
        and _expect_raises(lambda: MultiprocessScanConfig(enabled=True, chunk_size=0))
        and _expect_raises(
            lambda: MultiprocessScanConfig(enabled=True, start_method="invalid-mode")
        )
    )
    r7 = (
        _expect_raises(lambda: DeclaredWidthFamily((2, 2), "dup"))
        and _expect_raises(lambda: DeclaredWidthFamily((2, 4), "   "))
        and _expect_raises(lambda: DeclaredBatchFamily((0, 8), "zero"))
    )
    r8 = _expect_raises(
        lambda: enumerate_deployment_candidates(
            GeneralizedEnumerationConfig(
                enabled=True,
                prefill_widths=DeclaredWidthFamily(
                    (32,),
                    "missing work",
                    byte_partitions={32: DeclaredBytePartition(1, 0, "DECLARED")},
                ),
                decode_widths=w_fam_1_16,
                decode_batches=b_fam_5,
            ),
            work_lookup=_qwen_work_lookup,
        )
    )
    r9 = _expect_raises(
        lambda: enumerate_deployment_candidates(
            GeneralizedEnumerationConfig(
                enabled=True,
                prefill_widths=DeclaredWidthFamily((16,), "missing partition"),
                decode_widths=w_fam_1_16,
                decode_batches=b_fam_5,
            ),
            work_lookup=_qwen_work_lookup,
        )
    )
    r10 = _expect_raises(
        lambda: load_external_comparison_bundle(
            b_vllm.pin, vllm_bench_bytes + b" "
        )
    )
    r11 = _expect_raises(
        lambda: ExternalComparisonSourcePin(
            adapter_kind="external-planner-csv-v1",
            tool="",
            tool_version="1.0",
            database="db",
            workload_id="wl",
            prompt_tokens=100,
            output_tokens=100,
            expected_source_sha256="a" * 64,
        )
    )
    ext_surf = (
        BatchServicePoint(
            batch_size=1,
            duration_ps=1_000_000_000,
            uncertainty_fraction=0.0,
            entry_key_sha256="b" * 64,
            evidence_class="MEASURED-EXTERNAL",
        ),
        BatchServicePoint(
            batch_size=8,
            duration_ps=2_000_000_000,
            uncertainty_fraction=0.0,
            entry_key_sha256="c" * 64,
            evidence_class="MEASURED-EXTERNAL",
        ),
    )
    bad_scan_in = ScanInputs(
        estimator_inputs=EstimatorInputs(
            model_work=w_tp8,
            envelopes={"h200": env_h200_1},
            surfaces=ext_surf,
            surface_evidence=EvidenceClass.MEASURED_EXTERNAL,
        ),
        static_rank_bytes_per_pool=_static_resolver,
        device_hbm_capacity_bytes={"h200": 141_000_000_000},
    )
    r12 = _expect_raises(
        lambda: run_isolated_comparison_pricing(
            iso_cands[:1], (1, 8), bad_scan_in, bundles=(b_vllm,)
        )
    )

    fatal_guards = {
        "G1_pre_implementation_freeze_chronology_and_clean_tree": g1,
        "G2_locked_deploy_and_predecessor_study_digests": g2,
        "G3_zero_subprocess_on_single_process_and_isolated_comparison_lanes": {
            "passed": g3_pass,
            "intercepted_spawns": single_process_spawns,
        },
        "G4_no_sglang_import_or_scheduler_authority_in_simllm_deploy": {
            "passed": g4_pass,
            "sglang_imported": "sglang" in sys.modules,
        },
    }
    exact_oracles = {
        "E1_deploy3_sglang_disaggregated_candidate_key": {
            "passed": e1_pass,
            "candidate_key": e1_key,
        },
        "E2_deploy3_sglang_combined_candidate_key_and_packing": {
            "passed": e2_pass,
            "candidate_key": e2_key,
            "total_gpus": 16,
            "total_nodes": 2,
        },
        "E3_deploy6_disabled_core62_reproduction": {
            "passed": e3_pass,
            "point_count": len(core62_errors),
            "max_abs_error_ps": max(core62_errors),
            "spot_analytical_step_ps": core62_spots,
        },
        "E4_deploy6_b200_local_profile_decode_crossover": {
            "passed": e4_pass,
            "observed": e4_obs,
        },
        "E5_deploy6_a100_cross_node_dedup_profile_pricing": {
            "passed": e5_pass,
            "fabric_floor_ps": est_e5.fabric_floor.duration_ps,
        },
        "E6_deploy7_multiprocess_scan_byte_identity": {
            "passed": e6_pass,
            "frontier_record_sha256": sha_par_4_17,
        },
        "E7_deploy9_disabled_frozen_comparison_reproduction": {
            "passed": e7_pass,
            "candidate_count": len(frozen_pairs),
            "candidate_keys_sha256": frozen_keys_sha,
            "frontier_counts": frozen_arms_cnt,
            "frontier_sha256": frozen_arms_sha,
        },
        "E8_deploy9_generalized_widths_1_to_16_frontier": {
            "passed": e8_pass,
            "candidate_count": len(gen_pairs),
            "sla_eligible_count": gen_priced["service_feasible_count"],
            "frontier_ids": e8_ids,
            "frontier_decode_step_ps": e8_steps,
        },
        "E9_deploy10_zero_adapter_preservation": {
            "passed": e9_pass,
            "comparison_plot_data_sha256": plot_empty_sha,
        },
        "E10_deploy10_multi_adapter_isolation_proof": {
            "passed": e10_pass,
            "priced_candidates_sha256": rep_all.priced_candidates_sha256,
            "attached_external_rows": rep_all.attached_external_rows,
        },
    }
    behavioral_families = {
        "B1_sglang_vs_vllm_framework_neutral_pricing_parity": {
            "passed": b1_pass,
            "step_delta_ps": sgl_step.step_ps - vllm_step.step_ps,
        },
        "B2_collective_profile_flips_small_batch_tp_optimum": {
            "passed": b2_pass,
            "baseline_b8_step_ps": b2_base_b8,
            "profiled_b8_step_ps": b2_prof_b8,
            "profiled_b128_step_ps": b2_prof_b128,
        },
        "B3_multiprocess_chunk_and_worker_order_invariance": {
            "passed": b3_pass,
            "canonical_sha256": sha_base_40,
        },
        "B4_generalized_width_ordering_and_combined_pool_enumeration": {
            "passed": b4_pass,
            "first_three_ids": first_three_ids,
            "combined_candidate_count": len(comb_pairs),
        },
        "B5_external_adapter_overlay_monotonic_and_y_only_preservation": {
            "passed": b5_pass,
        },
    }
    refusal_controls = {
        "R1_deploy3_non_sglang_inventory_rejected": r1,
        "R2_deploy3_scheduler_authority_fields_rejected": r2,
        "R3_deploy3_tampered_inventory_sha256_rejected": r3,
        "R4_deploy6_unattributed_collective_profile_rejected": r4,
        "R5_deploy6_unsupported_participant_width_or_payload_envelope_rejected": r5,
        "R6_deploy7_invalid_worker_or_chunk_config_rejected": r6,
        "R7_deploy9_unioned_or_unsourced_width_family_rejected": r7,
        "R8_deploy9_unavailable_model_work_width_rejected": r8,
        "R9_deploy9_unavailable_network_byte_partition_width_rejected": r9,
        "R10_deploy10_tampered_external_source_bytes_sha256_rejected": r10,
        "R11_deploy10_missing_tool_version_database_or_workload_pin_rejected": r11,
        "R12_deploy10_external_row_injected_into_isolated_pricing_rejected": r12,
    }

    findings: list[str] = []
    for gid, gobj in fatal_guards.items():
        if not gobj["passed"]:
            findings.append(f"FATAL:{gid}")
    for eid, eobj in exact_oracles.items():
        if not eobj["passed"]:
            findings.append(f"ORACLE:{eid}")
    for bid, bobj in behavioral_families.items():
        if not bobj["passed"]:
            findings.append(f"BEHAVIORAL:{bid}")
    for rid, rval in refusal_controls.items():
        if not rval:
            findings.append(f"REFUSAL:{rid}")

    nonvoid = all(g["passed"] for g in fatal_guards.values())
    status = "VOID" if not nonvoid else ("PASS" if not findings else "FAIL")

    return {
        "schema": RESULT_SCHEMA,
        "study_id": "deploy_planning_completeness_v1",
        "tasks": ["DEPLOY-3", "DEPLOY-6", "DEPLOY-7", "DEPLOY-9", "DEPLOY-10"],
        "calibration_claim": False,
        "status": status,
        "nonvoid": nonvoid,
        "findings": findings,
        "summary": {
            "fatal_guards_passed": sum(
                1 for g in fatal_guards.values() if g["passed"]
            ),
            "fatal_guards_total": len(fatal_guards),
            "exact_oracles_passed": sum(
                1 for e in exact_oracles.values() if e["passed"]
            ),
            "exact_oracles_total": len(exact_oracles),
            "behavioral_passed": sum(
                1 for b in behavioral_families.values() if b["passed"]
            ),
            "behavioral_total": len(behavioral_families),
            "refusals_passed": sum(1 for v in refusal_controls.values() if v),
            "refusals_total": len(refusal_controls),
        },
        "fatal_guards": fatal_guards,
        "exact_oracles": exact_oracles,
        "behavioral_families": behavioral_families,
        "refusal_controls": refusal_controls,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="External output directory for scored study artifacts",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Re-run and verify byte-exact match against tracked results.json",
    )
    args = parser.parse_args()

    result = evaluate_study()
    rendered = (
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    ).encode("utf-8")

    args.output_root.mkdir(parents=True, exist_ok=True)
    out_file = args.output_root / "results.json"
    out_file.write_bytes(rendered)

    if args.check:
        tracked = RESULTS_JSON_PATH.read_bytes().replace(b"\r\n", b"\n")
        if rendered != tracked:
            raise SystemExit(
                f"--check mismatch: observed sha256={hashlib.sha256(rendered).hexdigest()} "
                f"!= tracked sha256={hashlib.sha256(tracked).hexdigest()}"
            )
        if result["status"] != "PASS":
            raise SystemExit(f"--check failed with status={result['status']}")
        print("CHECK_OK")
        return

    print(
        json.dumps(
            {
                "status": result["status"],
                "findings": result["findings"],
                "summary": result["summary"],
                "results_sha256": hashlib.sha256(rendered).hexdigest(),
            },
            indent=2,
            sort_keys=True,
        )
    )
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
