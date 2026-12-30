"""Pre-registered study runner for BACK-55 and BACK-56 (`rnic_cmodel_nic_pacer_control_v1`)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = STUDY_DIR.parents[1]
RNIC_SOURCE_DIR = REPOSITORY_ROOT / "simllm" / "backends" / "rnic"
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"

EXPECTED_FREEZE_COMMIT = "26f9d09a403cfcd341541c40ec3d1de6f1ad18b8"
EXPECTED_FREEZE_SHA256 = (
    "06d0c5cdf0baaebf620a6cb30c9b1804631c7bca1e8e8e5d7e7f36dde7187331"
)


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _git(*args: str) -> str:
    return subprocess.check_output(
        ("git", *args), cwd=REPOSITORY_ROOT, text=True
    ).strip()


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


def _run_legacy_probe_checks(cmodel_probe: Path, scratch_dir: Path) -> tuple[bool, list[dict[str, Any]]]:
    checks: list[tuple[str, list[str]]] = [
        (
            "tx_8kib_depth64",
            [
                "--mode",
                "tx",
                "--size-bytes",
                "8192",
                "--depth",
                "64",
                "--messages",
                "64",
                "--replay",
                "--trace-prefix",
                str(scratch_dir / "legacy_tx"),
            ],
        ),
        (
            "gap_8kib_4us",
            [
                "--mode",
                "gap",
                "--size-bytes",
                "8192",
                "--depth",
                "64",
                "--messages",
                "64",
                "--burst-messages",
                "16",
                "--gap-ps",
                "4000000",
                "--replay",
            ],
        ),
        (
            "ud_4qp_12mpps",
            [
                "--mode",
                "ud",
                "--size-bytes",
                "1024",
                "--qps",
                "4",
                "--offered-pps",
                "12000000",
                "--messages",
                "2000",
                "--replay",
            ],
        ),
        (
            "cc_lone_80gbps",
            [
                "--mode",
                "lone",
                "--congestion-control",
                "1",
                "--size-bytes",
                "4096",
                "--depth",
                "64",
                "--offered-bps",
                "80000000000",
                "--messages",
                "128",
                "--replay",
            ],
        ),
    ]
    records: list[dict[str, Any]] = []
    all_ok = True
    for label, args in checks:
        proc = subprocess.run(
            [str(cmodel_probe), *args],
            capture_output=True,
            text=True,
            check=True,
        )
        rows = list(csv.DictReader(io.StringIO(proc.stdout)))
        if len(rows) != 1:
            all_ok = False
            records.append({"cell": label, "ok": False})
            continue
        row = rows[0]
        replay_ok = int(row["replay_identical"]) == 1
        late_ok = int(row["late_releases"]) == 0
        cell_ok = replay_ok and late_ok
        if label == "cc_lone_80gbps":
            cell_ok = cell_ok and int(row["np_cnp_sent"]) == 0 and int(row["np_ecn_marked"]) == 0
        if not cell_ok:
            all_ok = False
        records.append(
            {
                "cell": label,
                "late_releases": int(row["late_releases"]),
                "ok": cell_ok,
                "replay_identical": int(row["replay_identical"]),
            }
        )
    return all_ok, records


def run_study(*, output_dir: Path, allow_dirty: bool = False) -> int:
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    resolved_out = output_dir.resolve()
    is_external_out = not resolved_out.is_relative_to(REPOSITORY_ROOT)
    if not is_external_out:
        raise ValueError("--output-dir must lie outside the git checkout")
    resolved_out.mkdir(parents=True, exist_ok=False)
    build_dir = resolved_out / "build"
    scratch_dir = resolved_out / "scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    dirty_before = _git("status", "--porcelain", "--untracked-files=no")
    exp_sha = _lf_sha256(EXPECTATIONS_PATH)
    ancestor_rc = subprocess.run(
        ("git", "merge-base", "--is-ancestor", EXPECTED_FREEZE_COMMIT, "HEAD"),
        cwd=REPOSITORY_ROOT,
        check=False,
    ).returncode
    last_exp_commit = _git("log", "-1", "--format=%H", "--", str(EXPECTATIONS_PATH))

    # G2: standalone CMake build with -Werror and full ctest suite.
    cfg_rc = subprocess.run(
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
        capture_output=True,
        text=True,
        check=False,
    ).returncode
    bld_rc = (
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--config", "Release", "--parallel", "8"],
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        if cfg_rc == 0
        else 1
    )
    ctest_rc = (
        subprocess.run(
            ["ctest", "--test-dir", str(build_dir), "-C", "Release", "--output-on-failure"],
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        if bld_rc == 0
        else 1
    )
    g2_ok = cfg_rc == 0 and bld_rc == 0 and ctest_rc == 0

    probe_bin = _find_tool(build_dir, "simllm_rnic_nic_pacer_control_probe")
    cmodel_probe = _find_tool(build_dir, "simllm_rnic_cmodel_probe")

    probe_proc = subprocess.run(
        [str(probe_bin), str(scratch_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    probe = json.loads(probe_proc.stdout)
    g6_ok, g6_cells = _run_legacy_probe_checks(cmodel_probe, scratch_dir)

    dirty_after = _git("status", "--porcelain", "--untracked-files=no")
    g1_ok = (
        exp_sha == EXPECTED_FREEZE_SHA256
        and ancestor_rc == 0
        and last_exp_commit == EXPECTED_FREEZE_COMMIT
        and is_external_out
        and (not allow_dirty)
        and dirty_before == ""
        and dirty_after == ""
    )

    g3_ok = (
        int(probe["guards"]["total_late_releases"]) == 0
        and int(probe["guards"]["total_errors"]) == 0
        and bool(probe["guards"]["byte_conservation_ok"])
    )
    g4_ok = bool(probe["guards"]["trace_and_order_determinism_ok"])
    g5_ok = (
        int(probe["abi"]["event_info_bytes"]) == 24
        and bool(probe["abi"]["single_qp_shared_vs_unshared_identical"])
    )
    g6_full_ok = g6_ok and bool(probe["refusals"]["R4"])

    fatal_guards = [
        {
            "id": "G1_expectations_sha256_freeze_ancestry_and_external_clean_worktree",
            "observed": {
                "allow_dirty": allow_dirty,
                "ancestor_rc": ancestor_rc,
                "clean_worktree": dirty_before == "" and dirty_after == "",
                "expectations_sha256": exp_sha,
                "last_expectations_commit": last_exp_commit,
            },
            "passed": g1_ok,
        },
        {
            "id": "G2_native_rnic_ctest_and_anomaly_table_projection_clean",
            "observed": {
                "build_rc": bld_rc,
                "configure_rc": cfg_rc,
                "ctest_rc": ctest_rc,
            },
            "passed": g2_ok,
        },
        {
            "id": "G3_zero_late_releases_and_byte_conservation_across_all_study_cells",
            "observed": probe["guards"],
            "passed": g3_ok,
        },
        {
            "id": "G4_trace_determinism_guard_on_control_events_and_multi_qp_pacer",
            "observed": {
                "trace_and_order_determinism_ok": probe["guards"][
                    "trace_and_order_determinism_ok"
                ]
            },
            "passed": g4_ok,
        },
        {
            "id": "G5_abi1_struct_sizes_and_single_qp_identity_preserved",
            "observed": probe["abi"],
            "passed": g5_ok,
        },
        {
            "id": "G6_existing_slice_b_c_d_probe_modes_preserved",
            "observed": {"legacy_cells": g6_cells},
            "passed": g6_full_ok,
        },
    ]

    # Exact oracles E1..E5.
    e1_obs = probe["e1_profile"]
    e1_exp = expectations["exact_oracles"][0]["expected"]
    e1_ok = (
        int(e1_obs["cx5_rx_pps_per_nic_value"]) == int(e1_exp["cx5_rx_pps_per_nic_value"])
        and bool(e1_obs["cx5_rx_pps_per_nic_declared_in_json"])
        and bool(e1_obs["cx5_ud_calibrated_opaque_in_json"])
        and int(e1_obs["cx7_rx_pps_per_nic_value"]) == int(e1_exp["cx7_rx_pps_per_nic_value"])
        and bool(e1_obs["cx7_rx_pps_per_nic_declared_in_json"])
        and bool(e1_obs["sha256_facade_matches_native"])
    )

    e2_obs = probe["e2_rate_updated"]
    e2_exp = expectations["exact_oracles"][1]["expected"]
    e2_expected_ts = [
        int(e2_exp["first_packet_ps"]) + k * int(e2_exp["inter_packet_ps"])
        for k in range(int(e2_exp["packet_count"]))
    ]
    e2_ok = (
        int(e2_obs["rp_current_rate_bps"]) == int(e2_exp["rate_bps"])
        and int(e2_obs["rp_min_rate_bps"]) == int(e2_exp["rate_bps"])
        and int(e2_obs["rp_cnp_handled"]) == 0
        and int(e2_obs["rp_cnp_ignored"]) == 0
        and e2_obs["packet_timestamps_ps"] == e2_expected_ts
    )

    e3_obs = probe["e3_pfc"]
    e3_exp = expectations["exact_oracles"][2]["expected"]
    e3_res_ts = e3_obs["resumed_packet_timestamps_ps"]
    e3_exp_ts = e3_obs["expired_packet_timestamps_ps"]
    e3_ok = (
        len(e3_res_ts) == 8
        and len(e3_exp_ts) == 8
        and int(e3_res_ts[0]) == int(e3_exp["packet0_ps"])
        and int(e3_res_ts[1]) == int(e3_exp["packet1_ps"])
        and int(e3_res_ts[2]) == int(e3_exp["resumed_packet2_ps"])
        and int(e3_exp_ts[2]) == int(e3_exp["expired_packet2_ps"])
        and int(e3_obs["rx_pause_ctrl_phy"]) == 1
    )

    e4_obs = probe["e4_rx_control_parity"]
    e4_ok = bool(e4_obs["cnp_packet_matches_event"]) and bool(
        e4_obs["pfc_packet_matches_event"]
    )

    e5_obs = probe["e5_closed_form"]
    e5_exp = expectations["exact_oracles"][4]["expected"]
    e5_ok = (
        int(e5_obs["first_packet_ps"]) == int(e5_exp["first_packet_ps"])
        and int(e5_obs["last_packet_ps"]) == int(e5_exp["last_packet_ps"])
        and int(e5_obs["total_packets"]) == int(e5_exp["total_packets"])
        and bool(e5_obs["strict_round_robin"])
        and e5_obs["per_qp_packets"] == [int(e5_exp["per_qp_packets"])] * 5
    )

    exact_oracles = [
        {
            "id": "E1_cx5_rx_pps_per_nic_restated_declared_and_cx7_unchanged",
            "observed": e1_obs,
            "passed": e1_ok,
        },
        {
            "id": "E2_rate_updated_control_event_sets_exact_reaction_rate_and_packet_spacing",
            "observed": e2_obs,
            "passed": e2_ok,
        },
        {
            "id": "E3_pfc_paused_and_resumed_control_events_hold_and_release_exact_timestamps",
            "observed": e3_obs,
            "passed": e3_ok,
        },
        {
            "id": "E4_rx_packet_cnp_and_pfc_control_frames_match_event_entry_point_timestamps",
            "observed": e4_obs,
            "passed": e4_ok,
        },
        {
            "id": "E5_exact_rational_multi_qp_nic_pacer_closed_form_timestamp_and_round_robin",
            "observed": e5_obs,
            "passed": e5_ok,
        },
    ]

    # Prospective behavioral instances B1..B6.
    b1_exp = expectations["behavioral_instances"][0]["expected"]
    b1_rows = {int(r["qps"]): r for r in probe["b1_512b_sweep"]}
    b1_lo_rel, b1_hi_rel = (float(x) for x in b1_exp["per_qp_relative_band"])
    b1_nic_lo, b1_nic_hi = (float(x) for x in b1_exp["nic_bound_aggregate_pps_band"])
    tx_qp = float(b1_exp["tx_pps_per_qp"])
    tx_nic = float(b1_exp["tx_pps_per_nic"])
    b1_ok = True
    for n in b1_exp["per_qp_bound_qps"]:
        row = b1_rows[int(n)]
        if not (b1_lo_rel <= float(row["aggregate_pps"]) / (int(n) * tx_qp) <= b1_hi_rel):
            b1_ok = False
    for n in b1_exp["nic_bound_qps"]:
        row = b1_rows[int(n)]
        if not (b1_nic_lo <= float(row["aggregate_pps"]) <= b1_nic_hi):
            b1_ok = False
        for q_pps in row["per_qp_pps"]:
            if not (
                float(q_pps) < tx_qp
                and b1_lo_rel <= float(q_pps) / (tx_nic / int(n)) <= b1_hi_rel
            ):
                b1_ok = False

    b2_obs = probe["b2_4kib_fair_and_borrow"]
    b2_exp = expectations["behavioral_instances"][1]["expected"]
    eq_lo, eq_hi = (float(x) for x in b2_exp["equal_load_aggregate_goodput_bps_band"])
    qp_lo, qp_hi = (float(x) for x in b2_exp["equal_load_per_qp_goodput_bps_band"])
    sh_lo, sh_hi = (float(x) for x in b2_exp["shared_pacer_solo_tail_goodput_bps_band"])
    st_lo, st_hi = (float(x) for x in b2_exp["static_standin_solo_tail_goodput_bps_band"])
    b2_ok = (
        eq_lo <= float(b2_obs["equal_load_aggregate_goodput_bps"]) <= eq_hi
        and all(qp_lo <= float(v) <= qp_hi for v in b2_obs["equal_load_per_qp_goodput_bps"])
        and sh_lo <= float(b2_obs["shared_pacer_solo_tail_goodput_bps"]) <= sh_hi
        and st_lo <= float(b2_obs["static_standin_solo_tail_goodput_bps"]) <= st_hi
    )

    b3_obs = probe["b3_ud_rx_nic_cap"]
    b3_exp = expectations["behavioral_instances"][2]["expected"]
    rx_lo, rx_hi = (float(x) for x in b3_exp["rx_delivered_pps_band"])
    b3_ok = (
        int(b3_obs["rx_discards_meter"]) == int(b3_exp["rx_discards_meter"])
        and int(b3_obs["rx_out_of_sequence"]) == int(b3_exp["rx_out_of_sequence"])
        and int(b3_obs["rx_discards_rate"]) >= int(b3_exp["min_rx_discards_rate"])
        and rx_lo <= float(b3_obs["rx_delivered_pps"]) <= rx_hi
    )

    b4_obs = probe["b4_selective_cc"]
    b4_exp = expectations["behavioral_instances"][3]["expected"]
    b4_lo, b4_hi = (float(x) for x in b4_exp["aggregate_goodput_bps_band"])
    b4_ok = (
        int(b4_obs["congested_qp0_rate_bps"]) <= int(b4_exp["congested_qp_max_rate_bps"])
        and b4_lo <= float(b4_obs["aggregate_goodput_bps"]) <= b4_hi
        and float(b4_obs["uncongested_over_congested_ratio"])
        >= float(b4_exp["min_uncongested_over_congested_ratio"])
    )

    b5_obs = probe["b5_rate_updated_ladder"]
    b5_exp = expectations["behavioral_instances"][4]["expected"]
    b5_targets = [float(x) for x in b5_exp["rate_ladder_bps"]]
    b5_meas = [float(x) for x in b5_obs["measured_wire_bps"]]
    b5_rlo, b5_rhi = (float(x) for x in b5_exp["relative_band"])
    b5_ok = all(
        b5_meas[i] < b5_meas[i + 1] for i in range(len(b5_meas) - 1)
    ) and all(
        b5_rlo <= m / t <= b5_rhi
        for m, t in zip(b5_meas, b5_targets, strict=True)
    )

    b6_obs = probe["b6_cx7_scaling"]
    b6_exp = expectations["behavioral_instances"][5]["expected"]
    c7_plo, c7_phi = (float(x) for x in b6_exp["cx7_pps_band"])
    c7_glo, c7_ghi = (float(x) for x in b6_exp["cx7_goodput_bps_band"])
    r_lo, r_hi = (float(x) for x in b6_exp["scale_ratio_band"])
    b6_ok = (
        c7_plo <= float(b6_obs["cx7_5qp_512b_pps"]) <= c7_phi
        and c7_glo <= float(b6_obs["cx7_4qp_4kib_goodput_bps"]) <= c7_ghi
        and r_lo <= float(b6_obs["pps_ratio_over_cx5"]) <= r_hi
        and r_lo <= float(b6_obs["goodput_ratio_over_cx5"]) <= r_hi
    )

    behavioral = [
        {
            "id": "B1_multi_qp_512b_tx_pps_per_nic_ceiling_binds_while_per_qp_does_not",
            "observed": probe["b1_512b_sweep"],
            "passed": b1_ok,
        },
        {
            "id": "B2_multi_qp_4kib_wire_bps_per_nic_fair_split_and_idle_capacity_borrowing",
            "observed": b2_obs,
            "passed": b2_ok,
        },
        {
            "id": "B3_multi_qp_ud_rx_pps_per_nic_binds_end_to_end_while_per_qp_tx_and_rx_do_not",
            "observed": b3_obs,
            "passed": b3_ok,
        },
        {
            "id": "B4_per_qp_selective_congestion_control_under_shared_nic_pacer",
            "observed": b4_obs,
            "passed": b4_ok,
        },
        {
            "id": "B5_rate_updated_ladder_monotonically_scales_goodput_on_c_facade",
            "observed": b5_obs,
            "passed": b5_ok,
        },
        {
            "id": "B6_cx7_400g_multi_qp_nic_pacer_scales_4x",
            "observed": b6_obs,
            "passed": b6_ok,
        },
    ]

    refusal_map = [
        ("R1", "R1_rate_updated_refused_without_congestion_control"),
        ("R2", "R2_rate_updated_refuses_zero_or_out_of_bounds_rate"),
        ("R3", "R3_pfc_events_and_packets_refused_when_profile_pfc_disabled"),
        ("R4", "R4_ecn_marked_remains_refused_and_marking_counter_inert"),
        ("R5", "R5_pfc_resumed_rejects_nonzero_duration_and_cnp_packet_refused_without_cc"),
        ("R6", "R6_nic_pacer_rejects_mismatched_profile_or_non_packetized_endpoint"),
    ]
    refusals = [
        {"id": full_id, "passed": bool(probe["refusals"][short_id])}
        for short_id, full_id in refusal_map
    ]

    guards_passed = sum(1 for g in fatal_guards if g["passed"])
    exact_passed = sum(1 for e in exact_oracles if e["passed"])
    beh_passed = sum(1 for b in behavioral if b["passed"])
    ref_passed = sum(1 for r in refusals if r["passed"])
    void = guards_passed != len(fatal_guards)
    verdict = (
        "VOID"
        if void
        else (
            "PASS"
            if (
                exact_passed == len(exact_oracles)
                and beh_passed == len(behavioral)
                and ref_passed == len(refusals)
            )
            else "FAIL"
        )
    )

    payload = {
        "calibration_claim": False,
        "exact_oracles": exact_oracles,
        "expectations_freeze_commit": EXPECTED_FREEZE_COMMIT,
        "expectations_sha256": exp_sha,
        "fatal_guards": fatal_guards,
        "prospective_behavioral_instances": behavioral,
        "refusal_controls": refusals,
        "run_commit": _git("rev-parse", "HEAD"),
        "schema": "simllm-study-results-v1",
        "study_id": "rnic_cmodel_nic_pacer_control_v1",
        "summary": {
            "exact_oracles_passed": f"{exact_passed}/{len(exact_oracles)}",
            "fatal_guards_held": f"{guards_passed}/{len(fatal_guards)}",
            "prospective_behavioral_passed": f"{beh_passed}/{len(behavioral)}",
            "refusal_controls_passed": f"{ref_passed}/{len(refusals)}",
        },
        "tasks": ["BACK-55", "BACK-56"],
        "verdict": verdict,
        "void": void,
    }
    out_file = resolved_out / "results.json"
    out_file.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"VERDICT: {verdict} | "
        f"guards={guards_passed}/{len(fatal_guards)} | "
        f"exact={exact_passed}/{len(exact_oracles)} | "
        f"behavioral={beh_passed}/{len(behavioral)} | "
        f"refusals={ref_passed}/{len(refusals)}"
    )
    return 0 if verdict == "PASS" else 1


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    return run_study(output_dir=args.output_dir, allow_dirty=bool(args.allow_dirty))


if __name__ == "__main__":
    raise SystemExit(main())
