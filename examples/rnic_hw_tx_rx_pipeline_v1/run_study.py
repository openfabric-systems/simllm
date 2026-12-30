"""Pre-registered BACK-12 TX/RX hardware pipelines and fault boundary study."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
RNIC_DIR = REPO_ROOT / "simllm" / "backends" / "rnic"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _probe_binary_path(build_dir: Path) -> Path:
    candidates = [
        build_dir / "simllm_rnic_hw_pipeline_probe",
        build_dir / "simllm_rnic_hw_pipeline_probe.exe",
        build_dir / "Release" / "simllm_rnic_hw_pipeline_probe.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"simllm_rnic_hw_pipeline_probe binary not found under {build_dir}"
    )


def _test_binary_path(build_dir: Path) -> Path:
    candidates = [
        build_dir / "simllm_rnic_hw_pipeline_test",
        build_dir / "simllm_rnic_hw_pipeline_test.exe",
        build_dir / "Release" / "simllm_rnic_hw_pipeline_test.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"simllm_rnic_hw_pipeline_test binary not found under {build_dir}"
    )


def _git_provenance(repo_root: Path) -> tuple[str, bool]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty_out = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return head, bool(dirty_out)


def _is_inside_repo(path: Path, repo_root: Path) -> bool:
    try:
        path.resolve().relative_to(repo_root.resolve())
        return True
    except ValueError:
        return False


def build_and_probe(
    *,
    allow_dirty: bool = False,
    output_dir: Path,
) -> dict[str, Any]:
    """Compile simllm_rnic in Release -Werror, run CTest, and score BACK-12."""
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    exp_sha256 = _sha256(EXPECTATIONS_PATH)
    git_head, git_dirty = _git_provenance(REPO_ROOT)

    resolved_out = output_dir.resolve()
    external_out = not _is_inside_repo(resolved_out, REPO_ROOT)
    g1_ok = external_out and (allow_dirty or not git_dirty)

    # G2: untouched existing TX/RX/CC headers.
    expected_locks = expectations["fatal_guards"]["G2_existing_tx_rx_cc_header_byte_locks"]
    observed_locks = {
        "rnic_cc_h_sha256": _lf_sha256(
            RNIC_DIR / "include" / "simllm" / "rnic" / "rnic_cc.h"
        ),
        "rnic_rx_pipeline_h_sha256": _lf_sha256(
            RNIC_DIR / "include" / "simllm" / "rnic" / "rnic_rx_pipeline.h"
        ),
        "rnic_tx_pipeline_h_sha256": _lf_sha256(
            RNIC_DIR / "include" / "simllm" / "rnic" / "rnic_tx_pipeline.h"
        ),
    }
    g2_ok = observed_locks == expected_locks

    resolved_out.mkdir(parents=True, exist_ok=True)
    tmp_build = Path(
        tempfile.mkdtemp(prefix="back12_cmake_", dir=str(resolved_out))
    )
    try:
        subprocess.run(
            [
                "cmake",
                "-S",
                str(RNIC_DIR),
                "-B",
                str(tmp_build),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DSIMLLM_RNIC_BUILD_TESTS=ON",
                "-DSIMLLM_RNIC_BUILD_TOOLS=ON",
                "-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [
                "cmake",
                "--build",
                str(tmp_build),
                "--config",
                "Release",
                "-j",
                "4",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        ctest_proc = subprocess.run(
            [
                "ctest",
                "--test-dir",
                str(tmp_build),
                "-C",
                "Release",
                "--output-on-failure",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        g3_ok = ctest_proc.returncode == 0
        probe_bin = _probe_binary_path(tmp_build)
        test_bin = _test_binary_path(tmp_build)
        probe_sha256 = _sha256(probe_bin)
        test_sha256 = _sha256(test_bin)
        probe_proc = subprocess.run(
            [str(probe_bin)],
            check=True,
            capture_output=True,
            text=True,
        )
        probe = json.loads(probe_proc.stdout)
    finally:
        shutil.rmtree(tmp_build, ignore_errors=True)

    fatal_guards = {
        "G1_provenance_and_external_output_dir": {
            "external_output_dir": external_out,
            "git_dirty": git_dirty,
            "passed": g1_ok,
        },
        "G2_existing_tx_rx_cc_header_byte_locks": {
            "expected": expected_locks,
            "observed": observed_locks,
            "passed": g2_ok,
        },
        "G3_native_rnic_werror_release_ctest": {
            "ctest_returncode": ctest_proc.returncode,
            "passed": g3_ok,
        },
        "G4_every_loss_reports_location_reason_and_evidence_class": {
            "passed": bool(
                probe["guards"][
                    "G4_every_loss_reports_location_reason_and_evidence_class"
                ]
            ),
            "total_faults_verified": int(
                probe["guards"]["G4_total_faults_verified"]
            ),
        },
        "G5_one_sided_never_consumes_rq_while_send_consumes_one_rq_or_rnrs": {
            "passed": bool(
                probe["guards"][
                    "G5_one_sided_never_consumes_rq_while_send_consumes_one_rq_or_rnrs"
                ]
            ),
        },
        "G6_pfc_xoff_xon_hysteresis_and_quanta_conservation": {
            "passed": bool(
                probe["guards"][
                    "G6_pfc_xoff_xon_hysteresis_and_quanta_conservation"
                ]
            ),
        },
    }

    exp_oracles = expectations["exact_oracles"]
    obs_e = probe["exact_oracles"]

    e8_obs_projected = {
        "dcqcn_off_pfc_off_drops_positive": obs_e["E8"][
            "dcqcn_off_pfc_off_drops_positive"
        ],
        "dcqcn_on_cnp_cuts_positive": obs_e["E8"][
            "dcqcn_on_cnp_cuts_positive"
        ],
        "dcqcn_on_drops": obs_e["E8"]["dcqcn_on_drops"],
        "dcqcn_on_pfc_xoff_frames": obs_e["E8"]["dcqcn_on_pfc_xoff_frames"],
    }

    exact_oracles = {
        "E1_tx_pipeline_stages_opcode_dma_packetization_and_mac_serialization": {
            "expected": exp_oracles[
                "E1_tx_pipeline_stages_opcode_dma_packetization_and_mac_serialization"
            ],
            "observed": obs_e["E1"],
            "passed": obs_e["E1"]
            == exp_oracles[
                "E1_tx_pipeline_stages_opcode_dma_packetization_and_mac_serialization"
            ],
        },
        "E2_multi_qp_round_robin_arbitration_and_dcqcn_rate_gate": {
            "expected": exp_oracles[
                "E2_multi_qp_round_robin_arbitration_and_dcqcn_rate_gate"
            ],
            "observed": obs_e["E2"],
            "passed": obs_e["E2"]
            == exp_oracles[
                "E2_multi_qp_round_robin_arbitration_and_dcqcn_rate_gate"
            ],
        },
        "E3_pfc_per_priority_xoff_xon_hysteresis_refresh_and_headroom_drop": {
            "expected": exp_oracles[
                "E3_pfc_per_priority_xoff_xon_hysteresis_refresh_and_headroom_drop"
            ],
            "observed": obs_e["E3"],
            "passed": obs_e["E3"]
            == exp_oracles[
                "E3_pfc_per_priority_xoff_xon_hysteresis_refresh_and_headroom_drop"
            ],
        },
        "E4_psn_nak_go_back_n_recovery_vs_rto_timeout_and_err_transition": {
            "expected": exp_oracles[
                "E4_psn_nak_go_back_n_recovery_vs_rto_timeout_and_err_transition"
            ],
            "observed": obs_e["E4"],
            "passed": obs_e["E4"]
            == exp_oracles[
                "E4_psn_nak_go_back_n_recovery_vs_rto_timeout_and_err_transition"
            ],
        },
        "E5_rnr_nak_backoff_and_recovery_vs_rnr_exhaustion": {
            "expected": exp_oracles[
                "E5_rnr_nak_backoff_and_recovery_vs_rnr_exhaustion"
            ],
            "observed": obs_e["E5"],
            "passed": obs_e["E5"]
            == exp_oracles[
                "E5_rnr_nak_backoff_and_recovery_vs_rnr_exhaustion"
            ],
        },
        "E6_deterministic_bernoulli_and_burst_fault_injection_across_three_boundaries": {
            "expected": exp_oracles[
                "E6_deterministic_bernoulli_and_burst_fault_injection_across_three_boundaries"
            ],
            "observed": obs_e["E6"],
            "passed": obs_e["E6"]
            == exp_oracles[
                "E6_deterministic_bernoulli_and_burst_fault_injection_across_three_boundaries"
            ],
        },
        "E7_htsim9_pfc_frame_transport_envelope_fidelity": {
            "expected": exp_oracles[
                "E7_htsim9_pfc_frame_transport_envelope_fidelity"
            ],
            "observed": obs_e["E7"],
            "passed": obs_e["E7"]
            == exp_oracles[
                "E7_htsim9_pfc_frame_transport_envelope_fidelity"
            ],
        },
        "E8_dcqcn_calibrated_reaction_before_pfc_threshold_avoids_headroom_drop": {
            "expected": exp_oracles[
                "E8_dcqcn_calibrated_reaction_before_pfc_threshold_avoids_headroom_drop"
            ],
            "observed": obs_e["E8"],
            "passed": e8_obs_projected
            == exp_oracles[
                "E8_dcqcn_calibrated_reaction_before_pfc_threshold_avoids_headroom_drop"
            ],
        },
    }

    obs_b = probe["behavioral_instances"]
    b1_jcts = obs_b["B1_jcts_ps"]
    b1_pass = len(b1_jcts) == 3 and b1_jcts[0] < b1_jcts[1] < b1_jcts[2]

    b2_obs = obs_b["B2"]
    b2_pass = (
        b2_obs["burst_episodes"] < b2_obs["spaced_episodes"]
        and b2_obs["burst_jct_ps"] < b2_obs["spaced_jct_ps"]
    )

    b3_drops = obs_b["B3_headroom_drops"]
    b3_pass = len(b3_drops) == 3 and b3_drops[0] < b3_drops[1] < b3_drops[2]

    b4_ms = obs_b["B4_makespans_ps"]
    b4_pass = (
        len(b4_ms) == 3
        and b4_ms[0] > b4_ms[1] > b4_ms[2]
        and abs((b4_ms[0] / b4_ms[1]) - 2.0) < 0.02
        and abs((b4_ms[1] / b4_ms[2]) - 2.0) < 0.02
    )

    b5_reads = obs_b["B5"]["read_cqes_ps"]
    b5_writes = obs_b["B5"]["write_arrivals_ps"]
    wires = expectations["behavioral_instances"][
        "B5_rdma_read_two_leg_wire_scaling_vs_one_leg_write"
    ]["one_way_wire_delays_ps"]
    b5_read_ok = (
        len(b5_reads) == 3
        and (b5_reads[1] - b5_reads[0]) == 2 * (wires[1] - wires[0])
        and (b5_reads[2] - b5_reads[0]) == 2 * (wires[2] - wires[0])
    )
    b5_write_ok = (
        len(b5_writes) == 3
        and (b5_writes[1] - b5_writes[0]) == (wires[1] - wires[0])
        and (b5_writes[2] - b5_writes[0]) == (wires[2] - wires[0])
    )
    b5_pass = b5_read_ok and b5_write_ok

    b6_obs = obs_b["B6"]
    b6_pass = b6_obs["narrow_band_pause_frames"] > b6_obs["wide_band_pause_frames"]

    behavioral_instances = {
        "B1_completion_latency_increases_with_bernoulli_wire_loss_rate": {
            "jcts_ps": b1_jcts,
            "passed": b1_pass,
        },
        "B2_contiguous_burst_recovers_in_fewer_gbn_episodes_than_spaced_losses": {
            "observed": b2_obs,
            "passed": b2_pass,
        },
        "B3_shrinking_pfc_headroom_increases_overflow_drops": {
            "headroom_drops": b3_drops,
            "passed": b3_pass,
        },
        "B4_multi_qp_round_robin_aggregates_to_mac_line_rate": {
            "makespans_ps": b4_ms,
            "passed": b4_pass,
            "ratio_1_to_2": round(b4_ms[0] / b4_ms[1], 6),
            "ratio_2_to_4": round(b4_ms[1] / b4_ms[2], 6),
        },
        "B5_rdma_read_two_leg_wire_scaling_vs_one_leg_write": {
            "observed": obs_b["B5"],
            "passed": b5_pass,
            "read_delta_equals_twice_wire_delta": b5_read_ok,
            "write_arrival_delta_equals_once_wire_delta": b5_write_ok,
        },
        "B6_wider_pfc_xon_xoff_hysteresis_reduces_pause_oscillations": {
            "observed": b6_obs,
            "passed": b6_pass,
        },
    }

    obs_r = probe["refusal_controls"]
    refusal_controls = {
        name: {"passed": bool(obs_r.get(name, False))}
        for name in expectations["refusal_controls"]
    }

    guards_passed = sum(1 for v in fatal_guards.values() if v["passed"])
    oracles_passed = sum(1 for v in exact_oracles.values() if v["passed"])
    behavioral_passed = sum(
        1 for v in behavioral_instances.values() if v["passed"]
    )
    refusals_passed = sum(1 for v in refusal_controls.values() if v["passed"])

    all_ok = (
        guards_passed == len(fatal_guards)
        and oracles_passed == len(exact_oracles)
        and behavioral_passed == len(behavioral_instances)
        and refusals_passed == len(refusal_controls)
    )
    verdict = "PASS" if all_ok else "FAIL"

    result = {
        "behavioral_instances": behavioral_instances,
        "calibration_claim": False,
        "counts": {
            "behavioral_instances": {
                "passed": behavioral_passed,
                "total": len(behavioral_instances),
            },
            "exact_oracles": {
                "passed": oracles_passed,
                "total": len(exact_oracles),
            },
            "fatal_guards": {
                "passed": guards_passed,
                "total": len(fatal_guards),
            },
            "refusal_controls": {
                "passed": refusals_passed,
                "total": len(refusal_controls),
            },
        },
        "exact_oracles": exact_oracles,
        "fatal_guards": fatal_guards,
        "owner": "BACK-12",
        "provenance": {
            "binaries": {
                "simllm_rnic_hw_pipeline_probe_sha256": probe_sha256,
                "simllm_rnic_hw_pipeline_test_sha256": test_sha256,
            },
            "expectations_json_sha256": exp_sha256,
            "git_dirty": git_dirty,
            "git_head": git_head,
        },
        "refusal_controls": refusal_controls,
        "schema": "simllm-rnic-hw-tx-rx-pipeline-results-v1",
        "study": "rnic_hw_tx_rx_pipeline_v1",
        "verdict": verdict,
    }
    (resolved_out / "results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (resolved_out / "summary.json").write_text(
        json.dumps(
            {
                "counts": result["counts"],
                "owner": "BACK-12",
                "study": "rnic_hw_tx_rx_pipeline_v1",
                "verdict": verdict,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="External directory for BACK-12 scored study artifacts.",
    )
    args = parser.parse_args(argv)
    result = build_and_probe(allow_dirty=False, output_dir=args.output_dir)
    print(json.dumps(result["counts"], sort_keys=True))
    print(f"verdict={result['verdict']}")
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
