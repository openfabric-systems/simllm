"""Pre-registered study runner for BACK-53 (`rnic_subsystem_bus_v1`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = STUDY_DIR.parents[1]
RNIC_SOURCE_DIR = REPOSITORY_ROOT / "simllm" / "backends" / "rnic"
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"

EXPECTED_FREEZE_COMMIT = "4475d8e01907a898b94af5de3214645ef05abb9b"
EXPECTED_FREEZE_SHA256 = (
    "8e67ae88ff9ccf4a692e821ff34c36ad7ef943d97ecef6a1024da8ab3635bd24"
)


def _lf_sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def _lf_sha256(path: Path) -> str:
    return _lf_sha256_bytes(path.read_bytes())


def _git(*args: str) -> str:
    return subprocess.check_output(
        ("git", *args), cwd=REPOSITORY_ROOT, text=True
    ).strip()


def _is_ancestor(ancestor: str, descendant: str = "HEAD") -> bool:
    completed = subprocess.run(
        ("git", "merge-base", "--is-ancestor", ancestor, descendant),
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.returncode == 0


def _find_tool(build_dir: Path, name: str) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    candidates = [
        build_dir / f"{name}{suffix}",
        build_dir / "Release" / f"{name}{suffix}",
        build_dir / "Debug" / f"{name}{suffix}",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"built tool {name} not found under {build_dir}")


def _verify_accepted_rnic_csvs(
    build_dir: Path,
    wq_build_dir: Path,
    expected_digests: dict[str, str],
) -> tuple[bool, dict[str, Any]]:
    details: dict[str, Any] = {}
    all_ok = True

    wq_script = REPOSITORY_ROOT / "examples" / "rnic_wq_v1" / "run_rnic_wq_v1.py"
    wq_proc = subprocess.run(
        (
            sys.executable,
            str(wq_script),
            "--check",
            "--build-dir",
            str(wq_build_dir),
        ),
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    wq_csv = REPOSITORY_ROOT / "examples" / "rnic_wq_v1" / "results.csv"
    wq_sha = _lf_sha256(wq_csv)
    wq_ok = (
        wq_proc.returncode == 0
        and wq_sha == expected_digests["examples/rnic_wq_v1/results.csv"]
    )
    details["examples/rnic_wq_v1/results.csv"] = {
        "check_returncode": wq_proc.returncode,
        "expected_sha256": expected_digests["examples/rnic_wq_v1/results.csv"],
        "observed_sha256": wq_sha,
        "passed": wq_ok,
    }
    all_ok = all_ok and wq_ok

    native_csv_Map = (
        (
            "examples/rnic_device_v1/results.csv",
            "simllm_rnic_device_test",
            "--scalar-csv",
        ),
        (
            "examples/rnic_hostmem_v1/results.csv",
            "simllm_rnic_host_memory_test",
            "--study-csv",
        ),
        (
            "examples/rnic_submission_v1/results.csv",
            "simllm_rnic_submission_test",
            "--study-csv",
        ),
        (
            "examples/rnic_gpu_endpoint_v1/results.csv",
            "simllm_rnic_gpu_device_test",
            "--study-csv",
        ),
    )
    for rel_path, exe_name, flag in native_csv_Map:
        exe = _find_tool(build_dir, exe_name)
        proc = subprocess.run(
            (str(exe), flag),
            cwd=REPOSITORY_ROOT,
            check=False,
            capture_output=True,
        )
        stdout_sha = _lf_sha256_bytes(proc.stdout)
        disk_sha = _lf_sha256(REPOSITORY_ROOT / rel_path)
        expected_sha = expected_digests[rel_path]
        cell_ok = (
            proc.returncode == 0
            and stdout_sha == expected_sha
            and disk_sha == expected_sha
        )
        details[rel_path] = {
            "disk_sha256": disk_sha,
            "expected_sha256": expected_sha,
            "observed_stdout_sha256": stdout_sha,
            "passed": cell_ok,
            "returncode": proc.returncode,
        }
        all_ok = all_ok and cell_ok

    return all_ok, details


def evaluate_probe_payload(
    probe: dict[str, Any],
    expectations: dict[str, Any],
) -> dict[str, dict[str, bool]]:
    """Score exact oracles, behavioral relations, and refusal controls."""
    oracles = expectations["frozen_rnic_bus_oracles"]

    e1_obs = probe["e1_scalar"]
    e1_exp = oracles["e1_scalar_1wqe_32b_flit"]
    e2_obs = probe["e2_pcie_dma"]
    e2_exp = oracles["e2_pcie_dma_2wqe_batch_32b_flit"]
    e3_obs = probe["e3_tracked_hostmem"]
    e3_exp = oracles["e3_tracked_hostmem_1wqe_4096b_32b_flit"]
    e4_obs = probe["e4_packetized_cca"]
    e4_exp = oracles["e4_packetized_cca_3pkt_and_controls_32b_flit"]
    e5_obs = probe["e5_fanout_fanin"]
    e5_exp = oracles["e5_fanout3_fanin2_mesh_3x2_32b_flit"]
    e6_obs = probe["e6_flit_ladder"]
    e6_exp = oracles["e6_hostmem_flit_width_ladder"]

    exact_checks = {
        "E1_scalar_composed_device_qpc_and_cca_crossing_flit_and_link_counts_exact": (
            all(e1_obs[k] == v for k, v in e1_exp.items())
        ),
        "E2_pcie_dma_batched_doorbell_wqe_qpc_cca_cqe_crossing_and_flit_counts_exact": (
            all(e2_obs[k] == v for k, v in e2_exp.items())
        ),
        "E3_tracked_host_memory_qpc_icm_and_mtt_mpt_payload_crossing_and_flit_counts_exact": (
            all(e3_obs[k] == v for k, v in e3_exp.items())
        ),
        "E4_packetized_abiv2_cca_packet_issue_rx_cnp_and_control_crossings_exact": (
            all(e4_obs[k] == v for k, v in e4_exp.items())
        ),
        "E5_qt_signal_slot_fanout_and_fanin_xy_mesh_bijection_and_link_flits_exact": (
            all(e5_obs[k] == v for k, v in e5_exp.items())
        ),
        "E6_flit_width_scaling_and_xy_link_flit_conservation_across_16_32_64_bytes_exact": (
            all(
                all(e6_obs[width][k] == v for k, v in row.items())
                for width, row in e6_exp.items()
            )
            and e6_obs["16"]["done_ps"]
            == e6_obs["32"]["done_ps"]
            == e6_obs["64"]["done_ps"]
        ),
    }

    b1 = probe["b1_qpc_toggle"]
    b2 = probe["b2_progression"]
    b4 = probe["b4_cca_control"]
    b5 = probe["b5_shared_multi_qp"]
    b6 = probe["b6_quiet_mode"]

    behavioral_checks = {
        "B1_disabling_qpc_eliminates_qpc_management_crossings_and_leaves_other_vcs_unchanged": (
            b1["qpc_on_vc1_crossings"] == 2
            and b1["qpc_off_vc1_crossings"] == 0
            and b1["qpc_on_crossings"] - b1["qpc_off_crossings"] == 2
            and b1["qpc_on_vc2_flits"] == b1["qpc_off_vc2_flits"]
            and b1["qpc_on_vc3_flits"] == b1["qpc_off_vc3_flits"]
        ),
        "B2_enabling_pcie_dma_and_host_memory_progressively_activates_dma_and_mtt_crossings": (
            b2["scalar_1wqe_crossings"]
            < b2["pcie_dma_1wqe_crossings"]
            < b2["hostmem_1wqe_crossings"]
            and b2["scalar_1wqe_link_flits"]
            < b2["pcie_dma_1wqe_link_flits"]
            < b2["hostmem_1wqe_link_flits"]
        ),
        "B3_doubling_flit_width_16_to_32_to_64_monotonically_reduces_flits_at_invariant_bytes_and_jct": (
            e6_obs["16"]["injected_flits"]
            > e6_obs["32"]["injected_flits"]
            > e6_obs["64"]["injected_flits"]
            and e6_obs["16"]["link_flits"]
            > e6_obs["32"]["link_flits"]
            > e6_obs["64"]["link_flits"]
            and e6_obs["16"]["injected_bytes"]
            == e6_obs["32"]["injected_bytes"]
            == e6_obs["64"]["injected_bytes"]
            and e6_obs["16"]["done_ps"]
            == e6_obs["32"]["done_ps"]
            == e6_obs["64"]["done_ps"]
        ),
        "B4_cca_cnp_and_pfc_pause_cross_vc0_control_and_stretch_wire_jct_with_zero_bus_delay": (
            b4["rate_cuts"] == 2
            and b4["congested_vc0_crossings"] == 8
            and b4["congested_jct_ps"] > b4["clean_jct_ps"]
            and b4["congested_jct_ps"] == b4["congested_bus_off_jct_ps"]
        ),
        "B5_shared_multi_qp_subsystem_bus_interleaves_crossings_in_strict_global_timestamp_order": (
            b5["crossings"] == 2 * e3_exp["crossings"]
            and b5["events"] == 2 * e3_exp["events"]
            and b5["link_flits"] == 2 * e3_exp["link_flits"]
            and b5["qp1_events"] == e3_exp["events"]
            and b5["qp2_events"] == e3_exp["events"]
            and b5["qp_alternations"] >= 2
        ),
        "B6_quiet_counter_mode_retains_zero_events_with_identical_vc_and_xy_link_totals": (
            b6["quiet_retained_events"] == 0 and b6["counters_match"] is True
        ),
    }

    refusal_by_id = {row["id"]: bool(row["rejected"]) for row in probe["refusals"]}
    refusal_checks = {
        ref_id: refusal_by_id.get(ref_id, False)
        for ref_id in expectations["evidence_classes"]["refusal_controls"]
    }

    return {
        "exact_oracles": exact_checks,
        "prospective_behavioral_instances": behavioral_checks,
        "refusal_controls": refusal_checks,
    }


def run_study(output_dir: Path, *, allow_dirty: bool = False) -> dict[str, Any]:
    resolved_out = output_dir.resolve()
    try:
        resolved_out.relative_to(REPOSITORY_ROOT.resolve())
        inside_repo = True
    except ValueError:
        inside_repo = False
    if inside_repo:
        raise ValueError("--output-dir must reside outside the repository tree")

    resolved_out.mkdir(parents=True, exist_ok=True)
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    observed_exp_sha = _lf_sha256(EXPECTATIONS_PATH)
    freeze_ancestor_ok = _is_ancestor(EXPECTED_FREEZE_COMMIT, "HEAD")
    g1_ok = (
        observed_exp_sha == EXPECTED_FREEZE_SHA256
        and freeze_ancestor_ok
        and expectations["calibration_claim"] is False
    )

    dirty_before = _git("status", "--porcelain")
    if dirty_before and not allow_dirty:
        raise RuntimeError(
            "refusing scored run on dirty worktree; commit changes first"
        )

    build_dir = resolved_out / "build-rnic"
    events_dir = resolved_out / "events"
    wq_build_dir = resolved_out / "build-wq-check"

    cfg_cmd = [
        "cmake",
        "-S",
        str(RNIC_SOURCE_DIR),
        "-B",
        str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSIMLLM_RNIC_BUILD_TESTS=ON",
        "-DSIMLLM_RNIC_BUILD_TOOLS=ON",
        "-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON",
    ]
    cfg_proc = subprocess.run(
        cfg_cmd, check=False, capture_output=True, text=True
    )
    build_proc = subprocess.run(
        ("cmake", "--build", str(build_dir), "--parallel"),
        check=False,
        capture_output=True,
        text=True,
    )
    ctest_proc = subprocess.run(
        ("ctest", "--test-dir", str(build_dir), "--output-on-failure"),
        check=False,
        capture_output=True,
        text=True,
    )
    g2_ok = (
        cfg_proc.returncode == 0
        and build_proc.returncode == 0
        and ctest_proc.returncode == 0
        and "100% tests passed" in ctest_proc.stdout
    )
    if not g2_ok:
        raise RuntimeError(
            f"native RNIC build or ctest failed:\n{cfg_proc.stderr}\n"
            f"{build_proc.stderr}\n{ctest_proc.stdout}\n{ctest_proc.stderr}"
        )

    probe_exe = _find_tool(build_dir, "simllm_rnic_subsystem_bus_probe")
    probe_proc = subprocess.run(
        (str(probe_exe), "--events-dir", str(events_dir)),
        check=True,
        capture_output=True,
        text=True,
    )
    probe_payload = json.loads(probe_proc.stdout)
    (resolved_out / "probe_raw.json").write_text(
        json.dumps(probe_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    g3_info = probe_payload["g3_neutrality"]
    g3_ok = (
        g3_info["scalar_neutral"] is True
        and g3_info["hostmem_neutral"] is True
        and g3_info["packetized_congested_neutral"] is True
    )
    g4_ok, g4_details = _verify_accepted_rnic_csvs(
        build_dir,
        wq_build_dir,
        expectations["frozen_rnic_bus_oracles"]["accepted_rnic_csv_sha256"],
    )
    g5_ok = probe_payload["g5_bijection_all_ok"] is True

    dirty_after = _git("status", "--porcelain")
    g6_ok = (allow_dirty or (dirty_before == "" and dirty_after == "")) and (
        not inside_repo
    )

    fatal_guards = {
        "G1_expectations_sha256_and_freeze_ancestry_verified": g1_ok,
        "G2_native_rnic_ctest_and_werror_build_pass_completely": g2_ok,
        "G3_zero_ps_timing_neutrality_and_effective_hardware_hash_invariance_across_bus_modes": g3_ok,
        "G4_accepted_rnic_study_csvs_reproduce_byte_for_byte_with_active_default_bus": g4_ok,
        "G5_signal_slot_event_bijection_monotonic_timestamps_and_zero_bus_cost_hold": g5_ok,
        "G6_clean_worktree_and_no_writes_outside_output_dir": g6_ok,
    }
    scored = evaluate_probe_payload(probe_payload, expectations)

    expected_classes = expectations["evidence_classes"]
    if list(fatal_guards.keys()) != expected_classes["fatal_guards"]:
        raise AssertionError("fatal guard key list drifted from expectations.json")
    for cls_name in (
        "exact_oracles",
        "prospective_behavioral_instances",
        "refusal_controls",
    ):
        if list(scored[cls_name].keys()) != expected_classes[cls_name]:
            raise AssertionError(
                f"{cls_name} key list drifted from expectations.json"
            )

    fatal_passed = sum(1 for v in fatal_guards.values() if v)
    exact_passed = sum(1 for v in scored["exact_oracles"].values() if v)
    beh_passed = sum(
        1 for v in scored["prospective_behavioral_instances"].values() if v
    )
    ref_passed = sum(1 for v in scored["refusal_controls"].values() if v)

    all_passed = (
        fatal_passed == len(fatal_guards)
        and exact_passed == len(scored["exact_oracles"])
        and beh_passed == len(scored["prospective_behavioral_instances"])
        and ref_passed == len(scored["refusal_controls"])
    )

    result_doc: dict[str, Any] = {
        "accepted_csv_checks": g4_details,
        "calibration_claim": False,
        "evidence_classes": {
            "exact_oracles": scored["exact_oracles"],
            "fatal_guards": fatal_guards,
            "prospective_behavioral_instances": scored[
                "prospective_behavioral_instances"
            ],
            "refusal_controls": scored["refusal_controls"],
        },
        "expectations_sha256": observed_exp_sha,
        "freeze_commit": EXPECTED_FREEZE_COMMIT,
        "head_commit": _git("rev-parse", "HEAD"),
        "probe_observations": probe_payload,
        "schema": "simllm-study-results-v1",
        "study_id": "rnic_subsystem_bus_v1",
        "summary": {
            "exact_oracles_passed": f"{exact_passed}/{len(scored['exact_oracles'])}",
            "fatal_guards_held": f"{fatal_passed}/{len(fatal_guards)}",
            "prospective_behavioral_passed": (
                f"{beh_passed}/{len(scored['prospective_behavioral_instances'])}"
            ),
            "refusal_controls_passed": (
                f"{ref_passed}/{len(scored['refusal_controls'])}"
            ),
        },
        "tasks": ["BACK-53"],
        "verdict": "PASS" if all_passed else "FAIL",
        "void": False,
    }
    results_path = resolved_out / "results.json"
    results_path.write_text(
        json.dumps(result_doc, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result_doc


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run pre-registered BACK-53 RNIC subsystem bus study."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="External directory where build, event JSONs, and results.json are written.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow running on an uncommitted worktree for local pre-commit checks.",
    )
    args = parser.parse_args()
    result = run_study(args.output_dir, allow_dirty=args.allow_dirty)
    print(
        f"rnic_subsystem_bus_v1 verdict={result['verdict']} "
        f"guards={result['summary']['fatal_guards_held']} "
        f"exact={result['summary']['exact_oracles_passed']} "
        f"behavioral={result['summary']['prospective_behavioral_passed']} "
        f"refusals={result['summary']['refusal_controls_passed']}"
    )
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
