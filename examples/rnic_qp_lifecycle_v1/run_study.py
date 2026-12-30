"""Pre-registered study harness for BACK-11 QP lifecycle and context placement."""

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

from simllm.backends import (
    project_rnic_bookkeeping_to_ledger,
    rnic_bookkeeping_projection_from_json,
)
from simllm.core.bookkeeping import (
    BOOKKEEPING_V3_SCHEMA,
    structural_wqe_projections,
    validate_bookkeeping_ledger,
)
from simllm.core.bookkeeping_io import (
    bookkeeping_ledger_v3_from_json,
    bookkeeping_ledger_v3_to_json,
)

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[1]
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
RNIC_SOURCE_DIR = REPO_ROOT / "simllm" / "backends" / "rnic"
HOST_MEMORY_H = RNIC_SOURCE_DIR / "include" / "simllm" / "rnic" / "host_memory.h"
HOST_MEMORY_CPP = RNIC_SOURCE_DIR / "src" / "host_memory.cpp"
SESSION_RECORD_H = RNIC_SOURCE_DIR / "include" / "simllm" / "rnic" / "session_record.h"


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


def _verify_migrated_ledger(migrated_v1: dict[str, Any]) -> tuple[bool, bool]:
    proj = rnic_bookkeeping_projection_from_json(migrated_v1)
    v1_ok = len(proj.wqes) == 4 and all(w.qpn == 19 for w in proj.wqes)
    ledger = project_rnic_bookkeeping_to_ledger(proj)
    validate_bookkeeping_ledger(ledger)
    wire = bookkeeping_ledger_v3_to_json(ledger)
    v3_ok = (
        wire["schema"] == BOOKKEEPING_V3_SCHEMA
        and bookkeeping_ledger_v3_from_json(wire) == ledger
        and len(structural_wqe_projections(ledger)) == 4
    )
    return v1_ok, v3_ok


def run_study(output_dir: Path, *, allow_dirty: bool = False) -> dict[str, Any]:
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    expectations_sha256 = _sha256_file(EXPECTATIONS_PATH)
    external_dir_ok = not _is_inside_repo(output_dir)
    if not external_dir_ok:
        raise ValueError("study --output-dir must lie outside the repository root")
    output_dir.mkdir(parents=True, exist_ok=True)

    git_head = _git_output("rev-parse", "HEAD")
    git_dirty = bool(_git_output("status", "--porcelain"))
    g1_pass = external_dir_ok and (allow_dirty or not git_dirty)

    build_dir = output_dir / "cmake_build"
    work_dir = output_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    binary_digests: dict[str, str] = {}
    try:
        ctest_report = _build_and_run_ctest(build_dir)
        test_bin = _find_built_binary(build_dir, "simllm_rnic_qp_lifecycle_test")
        probe_bin = _find_built_binary(build_dir, "simllm_rnic_qp_lifecycle_probe")
        binary_digests = {
            "simllm_rnic_qp_lifecycle_probe_sha256": _sha256_file(probe_bin),
            "simllm_rnic_qp_lifecycle_test_sha256": _sha256_file(test_bin),
        }
        probe_json = work_dir / "qp_lifecycle_probe.json"
        subprocess.run(
            [str(probe_bin), "--json-out", str(probe_json)],
            check=True,
            capture_output=True,
            text=True,
        )
        probe = json.loads(probe_json.read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)

    v1_ok, v3_ok = _verify_migrated_ledger(probe["migrated_bookkeeping_v1"])
    g2_exp = expectations["fatal_guards"][
        "G2_compatibility_ledger_and_host_memory_byte_locks"
    ]
    obs_hm_h = _lf_sha256_file(HOST_MEMORY_H)
    obs_hm_cpp = _lf_sha256_file(HOST_MEMORY_CPP)
    obs_sr_h = _lf_sha256_file(SESSION_RECORD_H)
    g2_pass = (
        obs_hm_h == g2_exp["host_memory_h_sha256"]
        and obs_hm_cpp == g2_exp["host_memory_cpp_sha256"]
        and obs_sr_h == g2_exp["session_record_h_sha256"]
        and v1_ok
        and v3_ok
    )

    fatal_guards_passed = {
        "G1_provenance_and_external_output_dir": g1_pass,
        "G2_compatibility_ledger_and_host_memory_byte_locks": g2_pass,
        "G3_native_rnic_werror_release_ctest": bool(ctest_report["ctest_passed"]),
        "G4_cx7_middle_device_memory_tier_disabled_by_default": bool(
            probe["guards"]["G4_cx7_middle_device_memory_tier_disabled_by_default"]
        ),
        "G5_qpc_fetch_never_takes_mkey_mpt_mtt_translation": bool(
            probe["guards"]["G5_qpc_fetch_never_takes_mkey_mpt_mtt_translation"]
        ),
        "G6_tcp_role_roce_ib_control_only_vs_iwarp_data_transport": bool(
            probe["guards"]["G6_tcp_role_roce_ib_control_only_vs_iwarp_data_transport"]
        ),
    }

    exp_e = expectations["exact_oracles"]
    pr_e = dict(probe["exact_oracles"])
    pr_e["E8"] = {
        **pr_e["E8"],
        "v1_reader_exact_match": v1_ok,
        "v3_ledger_round_trip_exact": v3_ok,
    }
    exact_oracles_passed = {
        "E1_qp_state_machine_and_firmware_command_timeline": pr_e["E1"]
        == exp_e["E1_qp_state_machine_and_firmware_command_timeline"],
        "E2_manual_oob_tcp_vs_rdma_cm_pairing_timelines": pr_e["E2"]
        == exp_e["E2_manual_oob_tcp_vs_rdma_cm_pairing_timelines"],
        "E3_failed_and_timed_out_pairing": pr_e["E3"]
        == exp_e["E3_failed_and_timed_out_pairing"],
        "E4_pd_mr_mpt_mtt_ownership_and_virtual_host_memory": pr_e["E4"]
        == exp_e["E4_pd_mr_mpt_mtt_ownership_and_virtual_host_memory"],
        "E5_separate_qpc_wqe_and_mpt_mtt_cache_locality_and_translation_counts": pr_e[
            "E5"
        ]
        == exp_e[
            "E5_separate_qpc_wqe_and_mpt_mtt_cache_locality_and_translation_counts"
        ],
        "E6_three_tier_hierarchy_cx7_default_vs_device_memory_middle_tier": pr_e["E6"]
        == exp_e["E6_three_tier_hierarchy_cx7_default_vs_device_memory_middle_tier"],
        "E7_shared_hardware_qp_across_dcqcn_rnic_nn_and_rnic_cn_policies": pr_e["E7"]
        == exp_e["E7_shared_hardware_qp_across_dcqcn_rnic_nn_and_rnic_cn_policies"],
        "E8_compatibility_ledger_migration_preserves_v1_and_v2_readers": pr_e["E8"]
        == exp_e["E8_compatibility_ledger_migration_preserves_v1_and_v2_readers"],
    }

    pr_b = probe["behavioral"]
    behavioral_passed = {
        "B1_qpc_thrash_cliff_above_on_die_sram_capacity": bool(
            pr_b["B1_post_warmup_misses_zero_at_or_below_capacity"]
            and pr_b["B1_strict_miss_and_latency_increase_above_capacity"]
        ),
        "B2_mpt_mtt_working_set_page_stride_scaling": bool(
            pr_b["B2_strict_mtt_mpt_pcie_reads_increasing"]
        ),
        "B3_pairing_control_plane_latency_scales_with_control_rtt": bool(
            pr_b["B3_strict_monotonic_both_mechanisms"]
            and pr_b["B3_manual_oob_tcp_faster_than_rdma_cm_at_each_rtt"]
        ),
        "B4_cm_timeout_scales_linearly_with_retry_budget": bool(
            pr_b["B4_exact_linear_retry_timeout_scaling"]
        ),
        "B5_three_tier_sram_lt_device_memory_lt_host_icm_ordering": bool(
            pr_b["B5_strict_three_tier_ordering"]
        ),
        "B6_independent_cache_domains_prevent_cross_eviction": bool(
            pr_b["B6_mr_churn_zero_qpc_evictions"]
            and pr_b["B6_qp_churn_zero_mpt_mtt_evictions"]
        ),
    }

    refusal_passed = {
        name: bool(probe["refusal_controls"].get(name, False))
        for name in expectations["refusal_controls"]
    }

    if not all(fatal_guards_passed.values()):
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
        "fatal_guards": {
            "G2_observed": {
                "host_memory_cpp_sha256": obs_hm_cpp,
                "host_memory_h_sha256": obs_hm_h,
                "session_record_h_sha256": obs_sr_h,
                "v1_reader_exact_match": v1_ok,
                "v3_ledger_round_trip_exact": v3_ok,
            },
            "G3_ctest": ctest_report,
            "passed": fatal_guards_passed,
        },
        "owner": "BACK-11",
        "provenance": {
            "binary_digests": binary_digests,
            "expectations_sha256": expectations_sha256,
            "git_dirty": git_dirty,
            "git_head": git_head,
        },
        "refusal_controls": refusal_passed,
        "schema": "simllm-rnic-qp-lifecycle-results-v1",
        "study": "rnic_qp_lifecycle_v1",
        "summary": {
            "behavioral_instances_passed": sum(behavioral_passed.values()),
            "behavioral_instances_total": len(behavioral_passed),
            "exact_oracles_passed": sum(exact_oracles_passed.values()),
            "exact_oracles_total": len(exact_oracles_passed),
            "fatal_guards_passed": sum(fatal_guards_passed.values()),
            "fatal_guards_total": len(fatal_guards_passed),
            "refusal_controls_passed": sum(refusal_passed.values()),
            "refusal_controls_total": len(refusal_passed),
            "verdict": verdict,
        },
    }

    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(results["summary"], indent=2, sort_keys=True) + "\n",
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
    print(json.dumps(results["summary"], sort_keys=True))
    return 0 if results["summary"]["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
