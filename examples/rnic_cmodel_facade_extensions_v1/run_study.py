"""Pre-registered study harness for BACK-63, BACK-65, and BACK-67."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[1]
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
RNIC_SOURCE_DIR = REPO_ROOT / "simllm" / "backends" / "rnic"
EXPECTED_FROZEN_SHA256 = (
    "b9947edca48ff495f56a2c351ddb23ac75e09594e86cdb4e7eca38fbc29e17c6"
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _lf_sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _is_inside_repo(candidate: Path) -> bool:
    resolved = candidate.resolve()
    root = REPO_ROOT.resolve()
    return resolved == root or root in resolved.parents


def _git_output(*args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _check_freeze_ancestry() -> tuple[bool, str]:
    try:
        freeze_commit = _git_output(
            "log",
            "-1",
            "--format=%H",
            "--",
            "examples/rnic_cmodel_facade_extensions_v1/expectations.json",
        )
        if not freeze_commit:
            return False, ""
        anc = subprocess.run(
            ["git", "merge-base", "--is-ancestor", freeze_commit, "HEAD"],
            cwd=REPO_ROOT,
            check=False,
        )
        return anc.returncode == 0, freeze_commit
    except subprocess.CalledProcessError:
        return False, ""


def _exe_name(stem: str) -> str:
    return f"{stem}.exe" if os.name == "nt" else stem


def _find_built_binary(build_dir: Path, stem: str) -> Path:
    exe = _exe_name(stem)
    for candidate in (
        build_dir / exe,
        build_dir / "Release" / exe,
        build_dir / "Debug" / exe,
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"missing built RNIC binary {exe!r} under {build_dir}")


def _build_and_run_ctest(build_dir: Path) -> dict[str, Any]:
    build_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "cmake",
            "-S",
            str(RNIC_SOURCE_DIR),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DSIMLLM_RNIC_BUILD_TESTS=ON",
            "-DSIMLLM_RNIC_BUILD_TOOLS=ON",
            "-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    jobs = str(max(1, os.cpu_count() or 4))
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--config", "Release", "-j", jobs],
        check=True,
        capture_output=True,
        text=True,
    )
    ctest_proc = subprocess.run(
        [
            "ctest",
            "--test-dir",
            str(build_dir),
            "-C",
            "Release",
            "--output-on-failure",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return {
        "ctest_passed": True,
        "ctest_summary_tail": ctest_proc.stdout.strip().splitlines()[-3:],
    }


def _check_dpi_header_contract() -> bool:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            str(REPO_ROOT / "tests" / "test_rnic_cmodel_dpi_contract.py"),
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def run_study(output_dir: Path, *, allow_dirty: bool = False) -> dict[str, Any]:
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    expectations_sha256 = _lf_sha256_file(EXPECTATIONS_PATH)
    external_dir_ok = not _is_inside_repo(output_dir)
    if not external_dir_ok:
        raise ValueError("study --output-dir must lie outside the repository root")
    output_dir.mkdir(parents=True, exist_ok=True)

    git_head = _git_output("rev-parse", "HEAD")
    git_dirty = bool(_git_output("status", "--porcelain"))
    freeze_anc_ok, freeze_commit = _check_freeze_ancestry()
    g1_pass = (
        external_dir_ok
        and expectations_sha256 == EXPECTED_FROZEN_SHA256
        and freeze_anc_ok
        and (allow_dirty or not git_dirty)
    )

    build_dir = output_dir / "cmake_build"
    work_dir = output_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    binary_digests: dict[str, str] = {}
    try:
        ctest_report = _build_and_run_ctest(build_dir)
        probe_bin = _find_built_binary(
            build_dir, "simllm_rnic_cmodel_facade_extensions_probe"
        )
        dpi_c_bin = _find_built_binary(build_dir, "simllm_rnic_dpi_c_test")
        cmodel_bin = _find_built_binary(build_dir, "simllm_rnic_cmodel_test")
        binary_digests = {
            "simllm_rnic_cmodel_facade_extensions_probe_sha256": _sha256_file(
                probe_bin
            ),
            "simllm_rnic_cmodel_test_sha256": _sha256_file(cmodel_bin),
            "simllm_rnic_dpi_c_test_sha256": _sha256_file(dpi_c_bin),
        }
        probe_json = work_dir / "cmodel_facade_extensions_probe.json"
        subprocess.run(
            [
                str(probe_bin),
                "--json-out",
                str(probe_json),
                "--work-dir",
                str(work_dir),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        probe = json.loads(probe_json.read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)
        shutil.rmtree(work_dir, ignore_errors=True)

    dpi_contract_ok = _check_dpi_header_contract()
    pr_g = probe["guards"]
    fatal_guards_passed = {
        "G1_expectations_sha256_freeze_ancestry_and_external_clean_worktree": g1_pass,
        "G2_native_rnic_ctest_including_pure_c11_dpi_driver_clean": bool(
            ctest_report["ctest_passed"]
        ),
        "G3_svh_and_c_header_dpi_signature_and_struct_layout_bijection": bool(
            dpi_contract_ok
            and pr_g["G3_svh_and_c_header_dpi_signature_and_struct_layout_bijection"]
        ),
        "G4_default_flat_profile_sha256_and_slice_c_d_rows_preserved": bool(
            pr_g["G4_default_flat_profile_sha256_and_slice_c_d_rows_preserved"]
        ),
        "G5_zero_late_releases_and_byte_conservation_across_all_cells": bool(
            pr_g["G5_zero_late_releases_and_byte_conservation_across_all_cells"]
        ),
        "G6_host_memory_ledger_and_metadata_accounting_read_only_determinism": bool(
            pr_g["G6_host_memory_ledger_and_metadata_accounting_read_only_determinism"]
        ),
    }

    exp_e = {item["id"]: item["expected"] for item in expectations["exact_oracles"]}
    pr_e = probe["exact_oracles"]

    e1_obs = pr_e["E1_inflight_packet_window_and_named_counter_parity"]
    e1_exp = exp_e["E1_inflight_packet_window_and_named_counter_parity"]
    e2_obs = pr_e["E2_exact_rocev2_per_opcode_and_position_header_table"]
    e2_exp = exp_e["E2_exact_rocev2_per_opcode_and_position_header_table"]
    e3_obs = pr_e["E3_anom02_two_sge_512b_send_segmentation_and_ref5_ref10_zero_gap"]
    e3_exp = exp_e["E3_anom02_two_sge_512b_send_segmentation_and_ref5_ref10_zero_gap"]
    e4_obs = pr_e[
        "E4_host_memory_access_ledger_stage_sequence_and_mtt_mpt_accounting"
    ]
    e4_exp = exp_e[
        "E4_host_memory_access_ledger_stage_sequence_and_mtt_mpt_accounting"
    ]
    e5_obs = pr_e["E5_dpi_trace_replay_roundtrip_with_69_counters_and_exact_headers"]
    e5_exp = exp_e["E5_dpi_trace_replay_roundtrip_with_69_counters_and_exact_headers"]

    exact_oracles_passed = {
        "E1_inflight_packet_window_and_named_counter_parity": bool(
            e1_obs["all_caps_exact"]
            and all(e1_obs[k] == v for k, v in e1_exp.items())
        ),
        "E2_exact_rocev2_per_opcode_and_position_header_table": all(
            e2_obs[k] == v for k, v in e2_exp.items()
        ),
        "E3_anom02_two_sge_512b_send_segmentation_and_ref5_ref10_zero_gap": all(
            e3_obs[k] == v for k, v in e3_exp.items()
        ),
        "E4_host_memory_access_ledger_stage_sequence_and_mtt_mpt_accounting": bool(
            e4_obs["order_and_dpi_parity_exact"]
            and all(e4_obs[k] == v for k, v in e4_exp.items())
        ),
        "E5_dpi_trace_replay_roundtrip_with_69_counters_and_exact_headers": bool(
            e5_obs["replay_status"] == 0
            and all(e5_obs[k] == v for k, v in e5_exp.items())
        ),
    }

    exp_b = {
        item["id"]: item["expected"] for item in expectations["behavioral_instances"]
    }
    pr_b = probe["behavioral_instances"]
    b1_obs = pr_b["B1_inflight_window_axis_sweep_wqes_bytes_packets"]
    b1_exp = exp_b["B1_inflight_window_axis_sweep_wqes_bytes_packets"]
    b2_obs = pr_b["B2_dynamic_per_scenario_set_inflight_limits_parity"]
    b2_exp = exp_b["B2_dynamic_per_scenario_set_inflight_limits_parity"]
    b3_obs = pr_b["B3_mtu_and_opcode_exact_vs_flat_wire_overhead_sweep"]
    b3_exp = exp_b["B3_mtu_and_opcode_exact_vs_flat_wire_overhead_sweep"]
    b4_obs = pr_b["B4_anom02_two_sge_512b_goodput_and_packet_rate_shift"]
    b4_exp = exp_b["B4_anom02_two_sge_512b_goodput_and_packet_rate_shift"]
    b5_obs = pr_b["B5_host_memory_batch_and_page_size_scaling_via_facade_and_dpi"]
    b5_exp = exp_b["B5_host_memory_batch_and_page_size_scaling_via_facade_and_dpi"]
    b6_obs = pr_b["B6_cx5_vs_cx7_exact_header_and_packet_window_4x_scaling"]
    b6_exp = exp_b["B6_cx5_vs_cx7_exact_header_and_packet_window_4x_scaling"]

    lo, hi = b6_exp["scale_ratio_band"]
    behavioral_passed = {
        "B1_inflight_window_axis_sweep_wqes_bytes_packets": bool(
            b1_obs["bounds_held"]
            and b1_obs["strictly_increasing_goodput"]
                == b1_exp["strictly_increasing_goodput"]
            and b1_obs["wqe_caps"] == b1_exp["wqe_caps"]
            and b1_obs["byte_caps"] == b1_exp["byte_caps"]
            and b1_obs["packet_caps"] == b1_exp["packet_caps"]
        ),
        "B2_dynamic_per_scenario_set_inflight_limits_parity": bool(
            b2_obs["cm_peak_inflight_packets"]
                == b2_exp["expected_peak_inflight_packets"]
            and b2_obs["dpi_peak_inflight_packets"]
                == b2_exp["expected_peak_inflight_packets"]
            and b2_obs["fresh_endpoint_span_residual_ps"]
                == b2_exp["fresh_endpoint_span_residual_ps"]
        ),
        "B3_mtu_and_opcode_exact_vs_flat_wire_overhead_sweep": bool(
            b3_obs["wire_bytes_rise_as_mtu_decreases"]
            and all(b3_obs[k] == v for k, v in b3_exp.items())
        ),
        "B4_anom02_two_sge_512b_goodput_and_packet_rate_shift": bool(
            b4_obs["two_sge_send_span_ps"] > b4_obs["control_1sge_send_span_ps"]
            and all(b4_obs[k] == v for k, v in b4_exp.items())
        ),
        "B5_host_memory_batch_and_page_size_scaling_via_facade_and_dpi": bool(
            b5_obs["all_cells_exact"]
            and all(b5_obs[k] == v for k, v in b5_exp.items())
        ),
        "B6_cx5_vs_cx7_exact_header_and_packet_window_4x_scaling": bool(
            b6_obs["cx5_packets"] == b6_obs["cx7_packets"]
            and b6_obs["wire_byte_difference"] == b6_exp["wire_byte_difference"]
            and lo <= b6_obs["scale_ratio"] <= hi
        ),
    }

    refusal_passed = {
        name: bool(probe["refusal_controls"].get(name, False))
        for name in expectations["refusal_controls"]
    }

    void_flag = not all(fatal_guards_passed.values())
    if void_flag:
        verdict = "VOID"
    elif (
        all(exact_oracles_passed.values())
        and all(behavioral_passed.values())
        and all(refusal_passed.values())
    ):
        verdict = "PASS"
    else:
        verdict = "FAIL"

    results = {
        "behavioral_instances": {
            "observed": pr_b,
            "passed": behavioral_passed,
        },
        "calibration_claim": False,
        "exact_oracles": {
            "observed": pr_e,
            "passed": exact_oracles_passed,
        },
        "expectations_sha256": expectations_sha256,
        "fatal_guards": {
            "G1_provenance": {
                "expectations_sha256": expectations_sha256,
                "freeze_ancestry_ok": freeze_anc_ok,
                "freeze_commit": freeze_commit,
                "git_dirty": git_dirty,
                "git_head": git_head,
            },
            "G2_ctest": ctest_report,
            "G3_to_G6_probe": pr_g,
            "passed": fatal_guards_passed,
        },
        "provenance": {
            "binary_digests": binary_digests,
            "expectations_sha256": expectations_sha256,
            "freeze_commit": freeze_commit,
            "git_dirty": git_dirty,
            "git_head": git_head,
        },
        "refusal_controls": refusal_passed,
        "schema": "simllm-rnic-cmodel-facade-extensions-results-v1",
        "study_id": "rnic_cmodel_facade_extensions_v1",
        "summary": {
            "exact_oracles_passed": (
                f"{sum(exact_oracles_passed.values())}/{len(exact_oracles_passed)}"
            ),
            "fatal_guards_held": (
                f"{sum(fatal_guards_passed.values())}/{len(fatal_guards_passed)}"
            ),
            "prospective_behavioral_passed": (
                f"{sum(behavioral_passed.values())}/{len(behavioral_passed)}"
            ),
            "refusal_controls_passed": (
                f"{sum(refusal_passed.values())}/{len(refusal_passed)}"
            ),
        },
        "task_ids": ["BACK-63", "BACK-65", "BACK-67"],
        "verdict": verdict,
        "void": void_flag,
    }

    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(
            {"summary": results["summary"], "verdict": verdict},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="External output directory outside the repository tree.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow dirty git tree for unscored local smoke checks only.",
    )
    args = parser.parse_args(argv)
    results = run_study(args.output_dir, allow_dirty=args.allow_dirty)
    print(
        json.dumps(
            {"summary": results["summary"], "verdict": results["verdict"]},
            sort_keys=True,
        )
    )
    return 0 if results["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
