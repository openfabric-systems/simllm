"""Run the pre-registered TRAF-41 collective_plan_default_v1 requalification study."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"

EXPECTATIONS_FREEZE_COMMIT = "aec99611f64327d24fd8a81adc33cbbdebaa319a"
EXPECTATIONS_SHA256 = (
    "38f44b7690e3d31bff524fa05a2a42469bfab04fcbf10a95d63f17fcb57f56af"
)


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _git_head(root: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _git_is_ancestor(root: Path, ancestor: str, commit: str) -> bool:
    return (
        subprocess.run(
            ["git", "-C", str(root), "merge-base", "--is-ancestor", ancestor, commit],
            check=False,
            capture_output=True,
            text=True,
        ).returncode
        == 0
    )


def _git_clean(root: Path) -> bool:
    return (
        subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        == ""
    )


def _check_amended_prose() -> tuple[bool, dict[str, bool]]:
    cpd_text = (
        REPOSITORY_ROOT / "examples" / "collective_plan_default_v1" / "RESULTS.md"
    ).read_text(encoding="utf-8")
    csb_text = (
        REPOSITORY_ROOT / "examples" / "composed_step_budget_v1" / "RESULTS.md"
    ).read_text(encoding="utf-8")
    checks = {
        "cpd_has_requalified_400g_ttft_616906560": "616,906,560" in cpd_text,
        "cpd_has_requalified_400g_tpot_127633920": "127,633,920" in cpd_text,
        "cpd_has_requalified_200g_ttft_1134477120": "1,134,477,120" in cpd_text,
        "cpd_has_requalified_200g_tpot_156387840": "156,387,840" in cpd_text,
        "cpd_has_requalified_3024_messages": "3,024" in cpd_text,
        "cpd_has_requalified_74317824_prefill_bytes": "74,317,824" in cpd_text,
        "cpd_has_requalified_4128768_decode_bytes": "4,128,768" in cpd_text,
        "cpd_preserves_dense_196608_and_4730040": (
            "196,608" in cpd_text and "4,730,040" in cpd_text
        ),
        "csb_has_24_allreduce_723072696_counterfactual": (
            "24 * 30,128,029 = 723,072,696" in csb_text
        ),
        "csb_has_24_92_to_37_72_reducing_ep_shares": (
            "37.36 to 37.72 percent" in csb_text and "24.92 percent" in csb_text
        ),
        "csb_preserves_measured_1446145392_floor_table": (
            "| collective floor, DGX B200 NVLink all-reduce transfer | 1,446,145,392 ps |"
            in csb_text
        ),
    }
    return all(checks.values()), checks


def _stale_prose_detector(cpd_text: str, csb_text: str) -> bool:
    """Return True when both texts reflect the TRAF-41 amendments, False if stale."""
    return (
        "| Default | 400 | 616,906,560 | 127,633,920 |" in cpd_text
        and "24 * 30,128,029 = 723,072,696" in csb_text
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--granite-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if not args.output_dir.is_absolute():
        raise SystemExit("--output-dir must be an absolute path")
    if REPOSITORY_ROOT in args.output_dir.resolve().parents or (
        args.output_dir.resolve() == REPOSITORY_ROOT
    ):
        raise SystemExit("--output-dir must be outside the repository")
    if args.output_dir.exists():
        raise SystemExit(f"--output-dir already exists: {args.output_dir}")

    if str(REPOSITORY_ROOT) not in sys.path:
        sys.path.insert(0, str(REPOSITORY_ROOT))

    from examples.collective_plan_default_v1.run_study import (
        GRANITE_LAYERS,
        LIVE_RANKS,
        _dims,
        _graph_transport,
        _lower,
        _step_record,
    )
    from examples.composed_step_budget_v1.check_only import (
        check_arithmetic,
    )
    from examples.composed_step_budget_v1.check_only import (
        load_expectations as load_csb_expectations,
    )
    from simllm.core import CollectiveWork

    clean_before = _git_clean(REPOSITORY_ROOT)
    run_commit = _git_head(REPOSITORY_ROOT)
    exp_sha = _sha256_lf(EXPECTATIONS_PATH)
    freeze_anc = _git_is_ancestor(
        REPOSITORY_ROOT, EXPECTATIONS_FREEZE_COMMIT, run_commit
    )
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))

    args.output_dir.mkdir(parents=True, exist_ok=False)

    # Verify untouched study files and Granite steps.jsonl digest.
    frozen_digests: dict[str, str] = expectations["frozen_file_digests"]
    observed_digests: dict[str, str] = {}
    for key in sorted(frozen_digests):
        if key == "granite_replay_400g_steps_jsonl":
            target_path = args.granite_root / "replay-400g" / "steps.jsonl"
        else:
            target_path = REPOSITORY_ROOT / key
        observed_digests[key] = _sha256_lf(target_path)

    # Run collective_plan_default_v1/run_study.py into output_dir/collective_plan_default_v1.
    cpd_out = args.output_dir / "collective_plan_default_v1"
    cpd_env = dict(os.environ)
    cpd_env["PYTHONPATH"] = str(REPOSITORY_ROOT)
    cpd_env["SIMLLM_WAVE10_RUN_ROOT"] = str(args.output_dir.resolve())
    cpd_proc = subprocess.run(
        [
            sys.executable,
            str(
                REPOSITORY_ROOT
                / "examples"
                / "collective_plan_default_v1"
                / "run_study.py"
            ),
            "--out",
            str(cpd_out),
            "--granite-root",
            str(args.granite_root.resolve()),
        ],
        cwd=REPOSITORY_ROOT,
        env=cpd_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if cpd_proc.returncode != 0:
        raise RuntimeError(
            f"collective_plan_default_v1 failed ({cpd_proc.returncode}):\n"
            f"{cpd_proc.stdout}\n{cpd_proc.stderr}"
        )
    cpd_summary = json.loads((cpd_out / "summary.json").read_text(encoding="utf-8"))

    # Run moe_tp_sites_v1/run_study.py into output_dir/moe_tp_sites_v1.
    mts_out = args.output_dir / "moe_tp_sites_v1"
    mts_proc = subprocess.run(
        [
            sys.executable,
            str(REPOSITORY_ROOT / "examples" / "moe_tp_sites_v1" / "run_study.py"),
            "--out",
            str(mts_out),
        ],
        cwd=REPOSITORY_ROOT,
        env=cpd_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if mts_proc.returncode != 0:
        raise RuntimeError(
            f"moe_tp_sites_v1 failed ({mts_proc.returncode}):\n"
            f"{mts_proc.stdout}\n{mts_proc.stderr}"
        )
    mts_cells = json.loads((mts_out / "cells.json").read_text(encoding="utf-8"))

    # Verify composed_step_budget_v1 frozen arithmetic and measured results.json.
    csb_frozen = load_csb_expectations()
    csb_arith = check_arithmetic(csb_frozen)
    csb_results = json.loads(
        (
            REPOSITORY_ROOT / "examples" / "composed_step_budget_v1" / "results.json"
        ).read_text(encoding="utf-8")
    )

    # Evaluate naive-EP vs dense-TP8 vs tp1-ep8 lowering regimes directly.
    prefill_rec = _step_record(0, 0, 54, prefill=True)
    decode_rec = _step_record(1, 0, 3, prefill=False)
    moe_dims = _dims(GRANITE_LAYERS, moe=True)
    dense_dims = _dims(GRANITE_LAYERS, moe=False)

    naive_prefill_g = _lower(
        prefill_rec, moe_dims, LIVE_RANKS, path="serial", attach=True, ep_ranks=None
    )
    naive_decode_g = _lower(
        decode_rec, moe_dims, LIVE_RANKS, path="serial", attach=True, ep_ranks=None
    )
    dense_prefill_g = _lower(
        prefill_rec, dense_dims, LIVE_RANKS, path="serial", attach=True, ep_ranks=None
    )
    dense_decode_g = _lower(
        decode_rec, dense_dims, LIVE_RANKS, path="serial", attach=True, ep_ranks=None
    )
    tp1_ep8_decode_g = _lower(
        decode_rec, moe_dims, (0,), path="serial", attach=True, ep_ranks=LIVE_RANKS
    )

    naive_pre_t = _graph_transport(naive_prefill_g)
    naive_dec_t = _graph_transport(naive_decode_g)
    dense_pre_t = _graph_transport(dense_prefill_g)
    dense_dec_t = _graph_transport(dense_decode_g)

    naive_collectives = [
        op for op in naive_decode_g.operations if isinstance(op.work, CollectiveWork)
    ]
    dense_collectives = [
        op for op in dense_decode_g.operations if isinstance(op.work, CollectiveWork)
    ]
    tp1_ep8_collectives = [
        op for op in tp1_ep8_decode_g.operations if isinstance(op.work, CollectiveWork)
    ]
    tp1_ep8_tp_count = sum(
        1 for op in tp1_ep8_collectives if op.work.collective == "all-reduce"
    )
    tp1_ep8_moe_count = sum(
        1 for op in tp1_ep8_collectives if op.work.collective == "all-to-allv"
    )

    prose_ok, prose_checks = _check_amended_prose()
    clean_after = _git_clean(REPOSITORY_ROOT)

    # Fatal guards G1..G5
    g1_ok = exp_sha == EXPECTATIONS_SHA256 and freeze_anc
    g2_ok = observed_digests == frozen_digests
    g3_ok = (
        not cpd_summary["void"]
        and cpd_summary["outcome"] == "passed"
        and cpd_summary["passed_family_classes"] == 4
        and cpd_summary["passed_instances"] == 20
        and all(cpd_summary["fatal_guards"].values())
    )
    g4_ok = (
        csb_arith["collective_floor_total_ps"] == 1_446_145_392
        and all(
            v["collective_floor_ps"] == 1_446_145_392
            for v in csb_results["composed_decode_step"].values()
        )
    )
    g5_ok = prose_ok and clean_before and clean_after

    fatal_guards = [
        {
            "id": "G1",
            "name": "G1_expectations_sha256_and_freeze_ancestry_verified",
            "passed": g1_ok,
        },
        {
            "id": "G2",
            "name": "G2_untouched_study_files_and_granite_steps_sha256_verified",
            "passed": g2_ok,
        },
        {
            "id": "G3",
            "name": "G3_collective_plan_default_v1_rerun_passes_all_guards_and_20_of_20_instances",
            "passed": g3_ok,
        },
        {
            "id": "G4",
            "name": "G4_composed_step_budget_check_only_and_1446145392_floor_unchanged",
            "passed": g4_ok,
        },
        {
            "id": "G5",
            "name": "G5_amended_results_prose_reflects_requalified_numbers_and_clean_worktree",
            "observed": prose_checks,
            "passed": g5_ok,
        },
    ]

    # Exact oracles E1..E5
    exp_live = expectations["granite_live_requalified"]
    live_cells = cpd_summary["live_cells"]

    e1_ok = True
    e1_obs: dict[str, Any] = {}
    for rate_str, expected_cell in exp_live["cells"].items():
        for mode in ("default", "bypass"):
            cell = live_cells[f"{mode}.{rate_str}"]
            s0 = cell["steps"][0]
            s1 = cell["steps"][1]
            s2 = cell["steps"][2]
            ok_cell = (
                cell["ttft_ps"] == expected_cell["ttft_ps"]
                and cell["tpot_ps"] == expected_cell["tpot_ps"]
                and s0["tokens"] == exp_live["prefill_tokens"]
                and s0["compute_ps"] == exp_live["prefill_compute_ps"]
                and s0["fabric_bytes"] == exp_live["prefill_fabric_bytes"]
                and s0["nvlink_bytes"] == exp_live["nvlink_bytes"]
                and s0["message_count"] == exp_live["message_count"]
                and s0["floor_ps"] == expected_cell["prefill_floor_ps"]
                and s0["ceiling_ps"] == expected_cell["prefill_ceiling_ps"]
                and (s0["step_latency_ps"] - s0["compute_ps"])
                == expected_cell["prefill_network_ps"]
                and s1["tokens"] == exp_live["decode_tokens"]
                and s1["compute_ps"] == exp_live["decode_compute_ps"]
                and s1["fabric_bytes"] == exp_live["decode_fabric_bytes"]
                and s1["nvlink_bytes"] == exp_live["nvlink_bytes"]
                and s1["message_count"] == exp_live["message_count"]
                and s1["floor_ps"] == expected_cell["decode_floor_ps"]
                and s1["ceiling_ps"] == expected_cell["decode_ceiling_ps"]
                and (s1["step_latency_ps"] - s1["compute_ps"])
                == expected_cell["decode_network_ps"]
                and s2["step_latency_ps"] == s1["step_latency_ps"]
            )
            e1_ok = e1_ok and ok_cell
            e1_obs[f"{mode}.{rate_str}"] = {
                "decode_fabric_bytes": s1["fabric_bytes"],
                "message_count": s0["message_count"],
                "prefill_fabric_bytes": s0["fabric_bytes"],
                "tpot_ps": cell["tpot_ps"],
                "ttft_ps": cell["ttft_ps"],
            }

    stale = exp_live["pre_traf33_stale"]
    e2_ok = (
        stale["message_count"] - live_cells["default.400000000000"]["steps"][0]["message_count"]
        == 24 * 112
        and stale["prefill_fabric_bytes"]
        - live_cells["default.400000000000"]["steps"][0]["fabric_bytes"]
        == 24 * 1_548_288
        and stale["decode_fabric_bytes"]
        - live_cells["default.400000000000"]["steps"][1]["fabric_bytes"]
        == 24 * 86_016
        and stale["400000000000"]["ttft_ps"]
        - live_cells["default.400000000000"]["ttft_ps"]
        == 24 * 3_870_720
        and stale["200000000000"]["ttft_ps"]
        - live_cells["default.200000000000"]["ttft_ps"]
        == 24 * 7_741_440
        and stale["400000000000"]["tpot_ps"]
        - live_cells["default.400000000000"]["tpot_ps"]
        == 24 * 215_040
        and stale["200000000000"]["tpot_ps"]
        - live_cells["default.200000000000"]["tpot_ps"]
        == 24 * 430_080
    )

    exp_dense = expectations["dense_and_naive_controls"]
    absorb_rows = [
        r
        for r in cpd_summary["families"]["perturbation_rejection"]
        if r["family"] == "surrogate-absorbs-rank-order"
    ]
    e3_ok = (
        len(absorb_rows) == 2
        and all(
            r["baseline_bytes"] == exp_dense["surrogate_rank_order_absorption_bytes"]
            and r["absorbed_bytes"] == exp_dense["surrogate_rank_order_absorption_bytes"]
            and r["baseline_completed_at_ps"]
            == exp_dense["surrogate_rank_order_absorption_ps_400g"]
            and r["absorbed_completed_at_ps"]
            == exp_dense["surrogate_rank_order_absorption_ps_400g"]
            for r in absorb_rows
        )
        and cpd_summary["exact_oracles"]["checks"]["legacy_wire_bytes"]
        and cpd_summary["exact_oracles"]["checks"]["legacy_wire_sha256"]
    )

    mts_dense_rows = [r for r in mts_cells if r["kind"] == "dense"]
    e4_ok = (
        len(mts_dense_rows) == 18
        and all(
            r["planned_operations"] == 2 * r["num_layers"] if r["tp_width"] > 1 else r["planned_operations"] == 0
            for r in mts_dense_rows
        )
        and all(
            r["moe_operations"] == 0 and r["moe_pair_bytes"] == 0
            for r in mts_dense_rows
        )
        and g4_ok
    )

    exp_csb = expectations["composed_step_budget_counterfactual"]
    reducing_add_ps = (
        exp_csb["reducing_ep_tp_allreduces"] * exp_csb["width8_base_latency_ps"]
    )
    e5_obs: dict[str, float] = {}
    e5_ok = reducing_add_ps == exp_csb["reducing_ep_counterfactual_addition_ps"]
    for cell_key, expected_share in exp_csb["reducing_ep_shares"].items():
        med_ps = csb_results["composed_decode_step"][cell_key]["median_decode_step_ps"]
        share = reducing_add_ps / med_ps
        e5_obs[cell_key] = share
        e5_ok = e5_ok and (
            med_ps == exp_csb["measured_median_decode_step_ps"][cell_key]
            and math.isclose(share, expected_share, rel_tol=0.0, abs_tol=1e-15)
            and math.isclose(
                share,
                csb_results["composed_decode_step"][cell_key][
                    "half_overlap_counterfactual_share"
                ],
                rel_tol=0.0,
                abs_tol=1e-15,
            )
        )

    exact_oracles = [
        {
            "id": "E1",
            "name": "E1_granite_live_requalified_ttft_tpot_and_transport_exact",
            "observed": e1_obs,
            "passed": e1_ok,
        },
        {
            "id": "E2",
            "name": "E2_pre_vs_post_traf33_delta_equals_24_phantom_allreduces_exact",
            "observed": {
                "decode_bytes_delta": 24 * 86_016,
                "message_delta": 24 * 112,
                "prefill_bytes_delta": 24 * 1_548_288,
                "tpot_400g_delta_ps": 24 * 215_040,
                "ttft_400g_delta_ps": 24 * 3_870_720,
            },
            "passed": e2_ok,
        },
        {
            "id": "E3",
            "name": "E3_collective_plan_default_dense_cells_and_wire_anchor_exact",
            "observed": absorb_rows,
            "passed": e3_ok,
        },
        {
            "id": "E4",
            "name": "E4_moe_tp_sites_dense_cells_and_composed_step_budget_floor_exact",
            "observed": {
                "composed_step_budget_floor_ps": csb_arith["collective_floor_total_ps"],
                "moe_tp_sites_dense_cells": len(mts_dense_rows),
            },
            "passed": e4_ok,
        },
        {
            "id": "E5",
            "name": "E5_composed_step_budget_reducing_ep_counterfactual_shares_exact",
            "observed": {
                "reducing_ep_addition_ps": reducing_add_ps,
                "shares": e5_obs,
            },
            "passed": e5_ok,
        },
    ]

    # Prospective behavioral instances B1..B6
    live_ratios = {r["step"]: r for r in cpd_summary["families"]["live_inverse_rate"]}
    b1_ok = live_ratios["prefill"]["passed"] and math.isclose(
        live_ratios["prefill"]["ratio"], 2.0, rel_tol=0.0, abs_tol=1e-12
    )
    b2_ok = live_ratios["decode"]["passed"] and math.isclose(
        live_ratios["decode"]["ratio"], 2.0, rel_tol=0.0, abs_tol=1e-12
    )
    b3_ok = all(r["passed"] for r in cpd_summary["live_metric_identity_rows"])

    red_pre_tp_bytes = (
        live_cells["default.400000000000"]["steps"][0]["fabric_bytes"] - 37_158_912
    )
    red_dec_tp_bytes = (
        live_cells["default.400000000000"]["steps"][1]["fabric_bytes"] - 2_064_384
    )
    b4_ok = (
        len(naive_collectives) == 48
        and len(dense_collectives) == 48
        and naive_pre_t["message_count"] == 5_376
        and dense_pre_t["message_count"] == 5_376
        and naive_pre_t["fabric_bytes"] == 74_317_824
        and dense_pre_t["fabric_bytes"] == 74_317_824
        and naive_dec_t["fabric_bytes"] == 4_128_768
        and dense_dec_t["fabric_bytes"] == 4_128_768
        and naive_pre_t["fabric_bytes"] == 2 * red_pre_tp_bytes
        and naive_dec_t["fabric_bytes"] == 2 * red_dec_tp_bytes
    )
    b5_ok = len(cpd_summary["physical_bounds_rows"]) == 12 and all(
        r["floor_ps"] < r["step_latency_ps"] < r["ceiling_ps"]
        for r in cpd_summary["physical_bounds_rows"]
    )
    b6_ok = tp1_ep8_tp_count == 0 and tp1_ep8_moe_count == 48

    behavioral_results = [
        {
            "id": "B1",
            "name": "B1_granite_live_200g_to_400g_prefill_network_ratio_is_2x",
            "observed": live_ratios["prefill"],
            "passed": b1_ok,
        },
        {
            "id": "B2",
            "name": "B2_granite_live_200g_to_400g_decode_network_ratio_is_2x",
            "observed": live_ratios["decode"],
            "passed": b2_ok,
        },
        {
            "id": "B3",
            "name": "B3_default_and_bypass_granite_live_metrics_match_at_both_rates",
            "observed": cpd_summary["live_metric_identity_rows"],
            "passed": b3_ok,
        },
        {
            "id": "B4",
            "name": "B4_declaring_reducing_ep_group_halves_tp_allreduce_traffic_vs_naive_ep_and_dense",
            "observed": {
                "dense_decode_tp_bytes": dense_dec_t["fabric_bytes"],
                "dense_prefill_tp_bytes": dense_pre_t["fabric_bytes"],
                "naive_collectives": len(naive_collectives),
                "naive_decode_tp_bytes": naive_dec_t["fabric_bytes"],
                "naive_messages": naive_pre_t["message_count"],
                "naive_prefill_tp_bytes": naive_pre_t["fabric_bytes"],
                "reducing_decode_tp_bytes": red_dec_tp_bytes,
                "reducing_prefill_tp_bytes": red_pre_tp_bytes,
            },
            "passed": b4_ok,
        },
        {
            "id": "B5",
            "name": "B5_granite_live_cells_sit_strictly_inside_transport_floors_and_ceilings",
            "observed": {
                "strict_interior_rows": len(cpd_summary["physical_bounds_rows"])
            },
            "passed": b5_ok,
        },
        {
            "id": "B6",
            "name": "B6_tp1_ep8_composed_budget_geometry_emits_zero_tp_allreduces_and_48_moe_alltoalls",
            "observed": {
                "moe_alltoalls": tp1_ep8_moe_count,
                "tp_allreduces": tp1_ep8_tp_count,
            },
            "passed": b6_ok,
        },
    ]

    # Refusal controls R1..R4
    pert_rows = cpd_summary["families"]["perturbation_rejection"]
    r1_ok = all(
        r["passed"] and r["rejected"]
        for r in pert_rows
        if r["family"] == "plan-tag"
    )
    r2_ok = all(
        r["passed"] and r["rejected"]
        for r in pert_rows
        if r["family"] == "plan-rank-order"
    )

    halved_csb = copy.deepcopy(csb_frozen)
    halved_csb["constants_ps"]["collective_floor_total"] = 723_072_696
    r3_ok = False
    try:
        check_arithmetic(halved_csb)
    except SystemExit as exc:
        if "48 base charges" in str(exc):
            r3_ok = True

    cpd_now = (
        REPOSITORY_ROOT / "examples" / "collective_plan_default_v1" / "RESULTS.md"
    ).read_text(encoding="utf-8")
    csb_now = (
        REPOSITORY_ROOT / "examples" / "composed_step_budget_v1" / "RESULTS.md"
    ).read_text(encoding="utf-8")
    stale_cpd = cpd_now.replace(
        "| Default | 400 | 616,906,560 | 127,633,920 |",
        "| Default | 400 | 709,803,840 | 132,794,880 |",
    )
    stale_csb = csb_now.replace("24 * 30,128,029 = 723,072,696", "STALE_OMITTED")
    r4_ok = (
        _stale_prose_detector(cpd_now, csb_now)
        and not _stale_prose_detector(stale_cpd, csb_now)
        and not _stale_prose_detector(cpd_now, stale_csb)
    )

    refusal_results = [
        {
            "id": "R1",
            "name": "R1_perturbed_plan_tag_rejected_with_zero_wqes",
            "passed": r1_ok,
        },
        {
            "id": "R2",
            "name": "R2_perturbed_semantic_rank_order_rejected_with_zero_wqes",
            "passed": r2_ok,
        },
        {
            "id": "R3",
            "name": "R3_halved_composed_step_budget_floor_rejected_by_check_arithmetic",
            "passed": r3_ok,
        },
        {
            "id": "R4",
            "name": "R4_stale_48_allreduce_granite_live_ttft_or_prose_detected",
            "passed": r4_ok,
        },
    ]

    all_guards = all(g["passed"] for g in fatal_guards)
    all_exact = all(e["passed"] for e in exact_oracles)
    all_behav = all(b["passed"] for b in behavioral_results)
    all_ref = all(r["passed"] for r in refusal_results)
    void = not all_guards
    verdict = (
        "VOID"
        if void
        else ("PASS" if (all_exact and all_behav and all_ref) else "FAIL")
    )

    evidence_classes = {
        "exact_oracles": {
            "passed": sum(1 for e in exact_oracles if e["passed"]),
            "total": len(exact_oracles),
        },
        "fatal_guards": {
            "passed": sum(1 for g in fatal_guards if g["passed"]),
            "total": len(fatal_guards),
        },
        "prospective_behavioral_instances": {
            "passed": sum(1 for b in behavioral_results if b["passed"]),
            "total": len(behavioral_results),
        },
        "refusal_controls": {
            "passed": sum(1 for r in refusal_results if r["passed"]),
            "total": len(refusal_results),
        },
    }

    results_payload = {
        "behavioral_results": behavioral_results,
        "calibration_claim": False,
        "chronology": {
            "expectations_freeze_commit": EXPECTATIONS_FREEZE_COMMIT,
            "expectations_sha256": EXPECTATIONS_SHA256,
            "freeze_is_ancestor": freeze_anc,
            "run_commit": run_commit,
        },
        "evidence_classes": evidence_classes,
        "exact_oracles": exact_oracles,
        "fatal_guards": fatal_guards,
        "refusal_controls": refusal_results,
        "schema": "simllm-study-results-v1",
        "study_id": "collective_plan_default_requal_v1",
        "tasks": ["TRAF-41"],
        "verdict": verdict,
        "void": void,
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(results_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(evidence_classes, indent=2, sort_keys=True))
    print(f"VERDICT: {verdict}")


if __name__ == "__main__":
    main()
