from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[1]
RNIC_DIR = REPO_ROOT / "simllm/backends/rnic"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _run_cmd(
    cmd: list[str],
    *,
    cwd: Path = REPO_ROOT,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        check=True,
        text=True,
        capture_output=True,
    )


def _find_expectations_freeze_commit() -> tuple[str, dict[str, str]]:
    rel_json = "examples/rnic_cmodel_dpic_replay_v1/expectations.json"
    rel_md = "examples/rnic_cmodel_dpic_replay_v1/expectations.md"
    rel_attr = "examples/rnic_cmodel_dpic_replay_v1/.gitattributes"
    expected_set = {rel_json, rel_md, rel_attr}

    log_proc = _run_cmd(
        ["git", "log", "--format=%H", "--", rel_json, rel_md]
    )
    commits = [c.strip() for c in log_proc.stdout.splitlines() if c.strip()]
    if not commits:
        raise RuntimeError("no commit history found for expectations files")
    freeze_commit = commits[-1]
    touched_proc = _run_cmd(
        [
            "git",
            "diff-tree",
            "--no-commit-id",
            "--name-only",
            "-r",
            freeze_commit,
        ]
    )
    touched = {
        line.strip()
        for line in touched_proc.stdout.splitlines()
        if line.strip()
    }
    if not touched.issubset(expected_set) or rel_json not in touched:
        raise RuntimeError(
            f"freeze commit {freeze_commit} is not expectations-only: {sorted(touched)}"
        )
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", freeze_commit, "HEAD"],
        cwd=str(REPO_ROOT),
        check=True,
    )
    frozen_json = subprocess.run(
        ["git", "show", f"{freeze_commit}:{rel_json}"],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
    ).stdout
    frozen_md = subprocess.run(
        ["git", "show", f"{freeze_commit}:{rel_md}"],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
    ).stdout
    return freeze_commit, {
        "expectations_json_sha256": _sha256_bytes(frozen_json),
        "expectations_md_sha256": _sha256_bytes(frozen_md),
    }


def _find_binary(build_dir: Path, stem: str) -> Path:
    candidates = [
        build_dir / stem,
        build_dir / f"{stem}.exe",
        build_dir / "Release" / stem,
        build_dir / "Release" / f"{stem}.exe",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"built binary not found for {stem}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run pre-registered BACK-59 RNIC C-model DPI-C replay study."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="External output directory outside the repository worktree.",
    )
    parser.add_argument(
        "--keep-build",
        action="store_true",
        help="Retain temporary CMake build artifacts after recording digests.",
    )
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    expectations_path = STUDY_DIR / "expectations.json"
    expectations_md_path = STUDY_DIR / "expectations.md"
    expectations = json.loads(expectations_path.read_text(encoding="utf-8"))

    # G1: Freeze ancestry, expectations SHA-256 lock, clean worktree, external output dir.
    freeze_commit, frozen_hashes = _find_expectations_freeze_commit()
    head_commit = _run_cmd(["git", "rev-parse", "HEAD"]).stdout.strip()
    dirty_lines = [
        ln
        for ln in _run_cmd(["git", "status", "--porcelain"]).stdout.splitlines()
        if ln.strip()
    ]
    current_json_sha = _sha256_file(expectations_path)
    current_md_sha = _sha256_file(expectations_md_path)
    is_external = REPO_ROOT not in out_dir.parents and out_dir != REPO_ROOT
    g1_ok = (
        current_json_sha == frozen_hashes["expectations_json_sha256"]
        and current_md_sha == frozen_hashes["expectations_md_sha256"]
        and len(dirty_lines) == 0
        and is_external
    )

    # G2: Build native RNIC targets with -Werror and run full CTest including C11 DPI driver.
    build_dir = out_dir / "cmake_build"
    scratch_dir = out_dir / "probe_scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    _run_cmd(
        [
            "cmake",
            "-S",
            str(RNIC_DIR),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DSIMLLM_RNIC_BUILD_TESTS=ON",
            "-DSIMLLM_RNIC_BUILD_TOOLS=ON",
            "-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON",
        ]
    )
    _run_cmd(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "--parallel",
            "4",
        ]
    )
    ctest_proc = _run_cmd(
        [
            "ctest",
            "--test-dir",
            str(build_dir),
            "-C",
            "Release",
            "--output-on-failure",
        ]
    )
    g2_ok = "simllm_rnic_dpi_c_test" in ctest_proc.stdout and (
        "0 tests failed" in ctest_proc.stdout
    )

    # G3: SystemVerilog .svh <-> C .h DPI-C signature and zero-padding struct bijection.
    contract_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_rnic_cmodel_dpi_contract.py",
        ],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    g3_ok = contract_proc.returncode == 0

    # Check untouched C-facade source identity against freeze commit for G4.
    rel_c_h = "simllm/backends/rnic/include/simllm/rnic/rnic_cmodel_c.h"
    rel_c_cpp = "simllm/backends/rnic/src/rnic_cmodel_c.cpp"
    frozen_c_h = subprocess.run(
        ["git", "show", f"{freeze_commit}:{rel_c_h}"],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
    ).stdout
    frozen_c_cpp = subprocess.run(
        ["git", "show", f"{freeze_commit}:{rel_c_cpp}"],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
    ).stdout
    facade_sources_untouched = (
        _sha256_bytes(frozen_c_h) == _sha256_file(REPO_ROOT / rel_c_h)
        and _sha256_bytes(frozen_c_cpp) == _sha256_file(REPO_ROOT / rel_c_cpp)
    )

    probe_bin = _find_binary(build_dir, "simllm_rnic_cmodel_dpi_replay_probe")
    c11_test_bin = _find_binary(build_dir, "simllm_rnic_dpi_c_test")
    binary_digests = {
        "simllm_rnic_cmodel_dpi_replay_probe_sha256": _sha256_file(probe_bin),
        "simllm_rnic_dpi_c_test_sha256": _sha256_file(c11_test_bin),
    }

    probe_proc = _run_cmd(
        [str(probe_bin), "--scratch-dir", str(scratch_dir)]
    )
    raw_obs = json.loads(probe_proc.stdout)
    raw_obs_path = out_dir / "raw_observation.json"
    raw_obs_path.write_text(
        json.dumps(raw_obs, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if not args.keep_build:
        shutil.rmtree(build_dir, ignore_errors=True)
        shutil.rmtree(scratch_dir, ignore_errors=True)

    g4_ok = (
        bool(raw_obs["guards"]["abi1_sizes_ok"])
        and bool(raw_obs["guards"]["trace_writer_byte_identical"])
        and facade_sources_untouched
    )
    g5_ok = (
        int(raw_obs["behavioral"]["B1"]["prefix_cuts_passed"]) == 8
        and bool(raw_obs["behavioral"]["B2"]["prefix_byte_exact"])
        and int(raw_obs["behavioral"]["B2"]["trajectory_counter_mismatches"])
        == 0
    )
    g6_ok = bool(raw_obs["guards"]["zero_late_releases_and_conservation_ok"])

    guard_verdicts = {
        "G1_expectations_sha256_freeze_ancestry_and_external_clean_worktree": g1_ok,
        "G2_native_rnic_ctest_including_pure_c11_dpi_driver_clean": g2_ok,
        "G3_svh_and_c_header_dpi_signature_and_struct_layout_bijection": g3_ok,
        "G4_abi1_c_facade_struct_sizes_and_existing_trace_bytes_unchanged": g4_ok,
        "G5_append_only_prefix_extension_identity": g5_ok,
        "G6_zero_late_releases_and_counter_conservation_on_all_replayed_cells": g6_ok,
    }

    e1_obs = raw_obs["exact_oracles"]["E1"]
    e1_exp = expectations["exact_oracles"][0]["expected"]
    e1_ok = all(int(e1_obs[k]) == int(v) for k, v in e1_exp.items())

    e2_obs = raw_obs["exact_oracles"]["E2"]
    e2_exp = expectations["exact_oracles"][1]["expected"]
    e2_ok = (
        int(e2_obs["cx5_first_diff_line"]) == e2_exp["first_diff_line"]
        and int(e2_obs["cx7_first_diff_line"]) == e2_exp["first_diff_line"]
        and int(e2_obs["cx5_tx_packets"]) == e2_exp["tx_packets"]
        and int(e2_obs["cx7_tx_packets"]) == e2_exp["tx_packets"]
        and int(e2_obs["tx_payload_bytes"]) == e2_exp["tx_payload_bytes"]
        and int(e2_obs["tx_wire_bytes"]) == e2_exp["tx_wire_bytes"]
        and int(e2_obs["cqes_polled"]) == e2_exp["cqes_polled"]
        and int(e2_obs["tx_late_releases"]) == e2_exp["tx_late_releases"]
    )

    e3_obs = raw_obs["exact_oracles"]["E3"]
    e3_exp = expectations["exact_oracles"][2]["expected"]
    e3_ok = all(int(e3_obs[k]) == int(v) for k, v in e3_exp.items())

    e4_obs = raw_obs["exact_oracles"]["E4"]
    e4_exp = expectations["exact_oracles"][3]["expected"]
    e4_ok = (
        int(e4_obs["first_diff_line"]) == e4_exp["first_diff_line"]
        and int(e4_obs["per_transaction_counter_mismatches"])
        == e4_exp["per_transaction_counter_mismatches"]
        and int(e4_obs["out_of_sequence"]) >= e4_exp["min_out_of_sequence"]
        and int(e4_obs["tx_packets_retransmitted"])
        >= e4_exp["min_retransmissions"]
        and int(e4_obs["rp_cnp_handled"]) >= e4_exp["min_rp_cnp_handled"]
        and int(e4_obs["rx_pause_ctrl_phy"])
        >= e4_exp["min_rx_pause_ctrl_phy"]
    )

    e5_obs = raw_obs["exact_oracles"]["E5"]
    e5_exp = expectations["exact_oracles"][4]["expected"]
    e5_ok = (
        int(e5_obs["fault_cases_localized_exact"])
        == e5_exp["fault_cases_localized_exact"]
        and int(e5_obs["max_line_offset_error"])
        == e5_exp["max_line_offset_error"]
    )

    exact_verdicts = {
        "E1_abi1_flow_extent_trace_replays_exact_timestamps_and_68_counters": e1_ok,
        "E2_abi2_packetized_tx_trace_replays_exact_timestamps_and_scales_cx5_cx7": e2_ok,
        "E3_serialized_rx_service_trace_replays_exact_beat_deadlines_and_occupancy": e3_ok,
        "E4_full_duplex_rc_nak_recovery_cc_and_pfc_trace_replays_exact_counters": e4_ok,
        "E5_first_differing_line_localization_across_timestamp_field_and_counter_faults": e5_ok,
    }

    b1_obs = raw_obs["behavioral"]["B1"]
    b1_exp = expectations["behavioral_instances"][0]["expected"]
    b1_ok = (
        int(b1_obs["full_trace_lines"]) >= b1_exp["min_full_trace_lines"]
        and int(b1_obs["prefix_cuts_passed"]) == b1_exp["prefix_cut_count"]
    )

    b2_obs = raw_obs["behavioral"]["B2"]
    b2_exp = expectations["behavioral_instances"][1]["expected"]
    b2_ok = (
        bool(b2_obs["prefix_byte_exact"]) == b2_exp["prefix_byte_exact"]
        and int(b2_obs["trajectory_counter_mismatches"])
        == b2_exp["trajectory_counter_mismatches"]
    )

    b3_obs = raw_obs["behavioral"]["B3"]
    b3_exp = expectations["behavioral_instances"][2]["expected"]
    b3_ok = (
        int(b3_obs["matched_counter_names"])
        == b3_exp["matched_counter_names"]
    )

    b4_obs = raw_obs["behavioral"]["B4"]
    b4_exp = expectations["behavioral_instances"][3]["expected"]
    lo_ratio, hi_ratio = b4_exp["per_line_cost_ratio_band"]
    b4_ok = (
        bool(b4_obs["all_clean"])
        and float(b4_obs["total_wall_seconds"])
        <= float(b4_exp["max_total_wall_seconds"])
        and float(lo_ratio)
        <= float(b4_obs["per_line_cost_ratio"])
        <= float(hi_ratio)
    )

    behavioral_verdicts = {
        "B1_prefix_truncation_sweep_preserves_exact_transaction_state": b1_ok,
        "B2_short_run_trace_is_strict_prefix_of_longer_open_loop_arrival_stream": b2_ok,
        "B3_named_dpi_counter_lookup_covers_all_68_counters": b3_ok,
        "B4_replay_throughput_and_linear_scaling_from_c_driver": b4_ok,
    }

    refusal_verdicts = {
        "R1_profile_sha256_mismatch_fails_closed_at_line_1": bool(
            raw_obs["refusals"]["R1"]
        ),
        "R2_malformed_or_unknown_trace_record_fails_closed_at_exact_line": bool(
            raw_obs["refusals"]["R2"]
        ),
        "R3_non_monotonic_timestamp_in_stimulus_trace_fails_closed_at_exact_line": bool(
            raw_obs["refusals"]["R3"]
        ),
        "R4_trace_missing_create_header_fails_closed_at_line_1": bool(
            raw_obs["refusals"]["R4"]
        ),
        "R5_unknown_counter_name_or_null_dpi_handle_fails_closed": bool(
            raw_obs["refusals"]["R5"]
        ),
        "R6_unsupported_rx_or_control_stimulus_matches_recorded_refusal_or_rejects_mismatch": bool(
            raw_obs["refusals"]["R6"]
        ),
    }

    all_guards = all(guard_verdicts.values())
    all_exact = all(exact_verdicts.values())
    all_behav = all(behavioral_verdicts.values())
    all_refusals = all(refusal_verdicts.values())

    if not all_guards:
        study_status = "VOID"
    elif all_exact and all_behav and all_refusals:
        study_status = "PASS"
    else:
        study_status = "FAIL"

    results = {
        "behavioral_verdicts": behavioral_verdicts,
        "binary_digests": binary_digests,
        "calibration_claim": False,
        "exact_oracle_verdicts": exact_verdicts,
        "expectations_freeze_commit": freeze_commit,
        "expectations_json_sha256": current_json_sha,
        "expectations_md_sha256": current_md_sha,
        "fatal_guard_verdicts": guard_verdicts,
        "head_commit": head_commit,
        "raw_observation_sha256": _sha256_file(raw_obs_path),
        "refusal_verdicts": refusal_verdicts,
        "schema": "simllm-study-results-v1",
        "score_summary": {
            "behavioral": f"{sum(behavioral_verdicts.values())}/{len(behavioral_verdicts)}",
            "exact_oracles": f"{sum(exact_verdicts.values())}/{len(exact_verdicts)}",
            "fatal_guards": f"{sum(guard_verdicts.values())}/{len(guard_verdicts)}",
            "refusal_controls": f"{sum(refusal_verdicts.values())}/{len(refusal_verdicts)}",
        },
        "study_id": "rnic_cmodel_dpic_replay_v1",
        "study_status": study_status,
        "task_ids": ["BACK-59"],
    }
    results_path = out_dir / "results.json"
    results_path.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"STUDY_STATUS={study_status}")
    print(json.dumps(results["score_summary"], sort_keys=True))
    return 0 if study_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
