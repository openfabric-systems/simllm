"""Pre-registered study harness for BACK-62, BACK-64, and BACK-66."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[1]
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
FROZEN_CC_CURVES_PATH = REPO_ROOT / "examples" / "rnic_cmodel_cc_v1" / "curves.csv"
RNIC_SOURCE_DIR = REPO_ROOT / "simllm" / "backends" / "rnic"
EXPECTED_FROZEN_SHA256 = (
    "b289d91c087978b7d19dd5c0d98df31d5854e6874a4df5a359d963e6c21d86d5"
)

LOCKED_RNIC_FILES = (
    "simllm/backends/rnic/include/simllm/rnic/host_memory.h",
    "simllm/backends/rnic/src/host_memory.cpp",
    "simllm/backends/rnic/include/simllm/rnic/session_record.h",
    "simllm/backends/rnic/include/simllm/rnic/rnic_tx_pipeline.h",
    "simllm/backends/rnic/include/simllm/rnic/rnic_rx_pipeline.h",
    "simllm/backends/rnic/include/simllm/rnic/rnic_cc.h",
    "simllm/backends/rnic/include/simllm/rnic/work_queue.h",
    "simllm/backends/rnic/src/work_queue.cpp",
    "simllm/backends/rnic/tools/wq_probe.cpp",
)

# Frozen slice-D campaign parameters from examples/rnic_cmodel_cc_v1.
SLICE_D_NP_THRESHOLD_BYTES = 131_008
SLICE_D_CNP_INTERVAL_PS = 3_530_000_000
SLICE_D_ALPHA_INIT_PPM = 500_000
SLICE_D_ALPHA_GAIN_PPM = 3_906
SLICE_D_ALPHA_UPDATE_PS = 50_000_000
SLICE_D_RATE_STEP_BPS = 27_500_000
SLICE_D_RATE_INTERVAL_PS = 1_000_000_000
SLICE_D_RATE_FLOOR_BPS = 1_000_000_000
SLICE_D_INCAST_RUN_PS = 400_000_000_000
SLICE_D_SAMPLE_PS = 5_000_000_000
SLICE_D_QPS = 4
SLICE_D_CAMPAIGN_DRAIN_BPS = 99_400_000_000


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
            "examples/rnic_cmodel_loss_rx_dcqcn_v1/expectations.json",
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


def _check_locked_rnic_files_untouched(ref_commit: str) -> bool:
    if not ref_commit:
        return False
    proc = subprocess.run(
        ["git", "diff", "--name-only", ref_commit, "--", *LOCKED_RNIC_FILES],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and proc.stdout.strip() == ""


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
    listed = subprocess.run(
        ["ctest", "--test-dir", str(build_dir), "-C", "Release", "-N"],
        check=True,
        capture_output=True,
        text=True,
    )
    match = re.search(r"Total Tests:\s+(\d+)", listed.stdout)
    test_count = int(match.group(1)) if match else 0
    has_c11_dpi_driver = "simllm_rnic_dpi_c_test" in listed.stdout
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
        "ctest_passed": test_count >= 17 and has_c11_dpi_driver,
        "ctest_summary_tail": ctest_proc.stdout.strip().splitlines()[-3:],
        "ctest_total_tests": test_count,
        "has_c11_dpi_driver": has_c11_dpi_driver,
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


def _run_cmodel_probe_row(
    probe_bin: Path, mode: str, **options: Any
) -> dict[str, int | str]:
    cmd = [str(probe_bin), "--mode", mode]
    for key, val in options.items():
        if key == "replay":
            if val:
                cmd.append("--replay")
            continue
        cmd.extend(["--" + key.replace("_", "-"), str(val)])
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    rows = list(csv.DictReader(io.StringIO(proc.stdout)))
    if len(rows) != 1:
        raise RuntimeError(f"cmodel_probe returned {len(rows)} rows, expected 1")
    return {
        k: (v if k in ("mode", "profile") else int(v)) for k, v in rows[0].items()
    }


def _load_frozen_cc_rows() -> tuple[
    dict[tuple[int, int, int], dict[str, str]],
    dict[str, str],
    dict[tuple[int, int], dict[str, str]],
]:
    with FROZEN_CC_CURVES_PATH.open("r", encoding="utf-8", newline="") as handle:
        all_rows = list(csv.DictReader(handle))

    incast_ref: dict[tuple[int, int, int], dict[str, str]] = {}
    drain_994_ref: dict[str, str] | None = None
    identity_ref: dict[tuple[int, int], dict[str, str]] = {}

    for row in all_rows:
        kind = row.get("kind", "")
        if kind == "incast":
            key = (
                int(row["egress_buffer_bytes"]),
                int(row["size_bytes"]),
                int(row["senders"]),
            )
            incast_ref[key] = row
        elif (
            kind == "drain_sensitivity"
            and row.get("rx_drain_bps") == str(SLICE_D_CAMPAIGN_DRAIN_BPS)
            and row.get("alpha_init_ppm") == str(SLICE_D_ALPHA_INIT_PPM)
        ):
            drain_994_ref = row
        elif kind == "identity":
            ikey = (int(row["size_bytes"]), int(row["senders"]))
            identity_ref[ikey] = row

    if len(incast_ref) != 8 or drain_994_ref is None or len(identity_ref) != 6:
        raise RuntimeError("frozen examples/rnic_cmodel_cc_v1/curves.csv incomplete")
    return incast_ref, drain_994_ref, identity_ref


def _check_probe_row_health(row: dict[str, int | str]) -> bool:
    return (
        int(row["errors"]) == 0
        and int(row["late_releases"]) == 0
        and int(row.get("rp_cnp_ignored", 0)) == 0
        and int(row["np_ecn_marked"]) == 0
        and int(row["local_ack_timeout_err"]) == 0
        and int(row["rx_discards_rate"]) == 0
    )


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
    locked_files_ok = _check_locked_rnic_files_untouched(freeze_commit)
    g1_pass = (
        external_dir_ok
        and expectations_sha256 == EXPECTED_FROZEN_SHA256
        and freeze_anc_ok
        and (allow_dirty or not git_dirty)
    )

    incast_ref, drain_994_ref, identity_ref = _load_frozen_cc_rows()

    build_dir = output_dir / "cmake_build"
    work_dir = output_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    binary_digests: dict[str, str] = {}
    try:
        ctest_report = _build_and_run_ctest(build_dir)
        loss_probe_bin = _find_built_binary(
            build_dir, "simllm_rnic_cmodel_loss_rx_dcqcn_probe"
        )
        cc_probe_bin = _find_built_binary(build_dir, "simllm_rnic_cmodel_probe")
        dpi_c_bin = _find_built_binary(build_dir, "simllm_rnic_dpi_c_test")
        cmodel_bin = _find_built_binary(build_dir, "simllm_rnic_cmodel_test")
        binary_digests = {
            "simllm_rnic_cmodel_loss_rx_dcqcn_probe_sha256": _sha256_file(
                loss_probe_bin
            ),
            "simllm_rnic_cmodel_probe_sha256": _sha256_file(cc_probe_bin),
            "simllm_rnic_cmodel_test_sha256": _sha256_file(cmodel_bin),
            "simllm_rnic_dpi_c_test_sha256": _sha256_file(dpi_c_bin),
        }

        core_json = work_dir / "core_probe.json"

        def _run_core() -> dict[str, Any]:
            subprocess.run(
                [
                    str(loss_probe_bin),
                    "--mode",
                    "core",
                    "--json-out",
                    str(core_json),
                    "--work-dir",
                    str(work_dir / "core"),
                    "--repo-root",
                    str(REPO_ROOT),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            return json.loads(core_json.read_text(encoding="utf-8"))

        def _run_b4_one(alpha_ppm: int, byte_reset: int) -> dict[str, Any]:
            cell_json = work_dir / f"b4_{alpha_ppm}_{byte_reset}.json"
            subprocess.run(
                [
                    str(loss_probe_bin),
                    "--mode",
                    "b4_cell",
                    "--alpha-init-ppm",
                    str(alpha_ppm),
                    "--byte-reset-bytes",
                    str(byte_reset),
                    "--json-out",
                    str(cell_json),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            return json.loads(cell_json.read_text(encoding="utf-8"))

        def _run_b1_one(
            buf_bytes: int, msg_bytes: int, senders: int, drain_bps: int = 0
        ) -> dict[str, Any]:
            tag = f"b1_{buf_bytes}_{msg_bytes}_{senders}_{drain_bps}"
            opts: dict[str, Any] = {
                "size_bytes": msg_bytes,
                "depth": 1024,
                "messages": 100_000_000,
                "congestion_control": 1,
                "queue_pairs_per_port": SLICE_D_QPS,
                "qps": SLICE_D_QPS,
                "egress_buffer_bytes": buf_bytes,
                "np_threshold_bytes": SLICE_D_NP_THRESHOLD_BYTES,
                "cnp_min_interval_ps": SLICE_D_CNP_INTERVAL_PS,
                "alpha_init_ppm": SLICE_D_ALPHA_INIT_PPM,
                "alpha_gain_ppm": SLICE_D_ALPHA_GAIN_PPM,
                "alpha_update_ps": SLICE_D_ALPHA_UPDATE_PS,
                "rate_step_bps": SLICE_D_RATE_STEP_BPS,
                "rate_interval_ps": SLICE_D_RATE_INTERVAL_PS,
                "rate_floor_bps": SLICE_D_RATE_FLOOR_BPS,
                "senders": senders,
                "run_ps": SLICE_D_INCAST_RUN_PS,
                "sample_interval_ps": SLICE_D_SAMPLE_PS,
                "samples_path": str(work_dir / f"{tag}.csv"),
            }
            if drain_bps > 0:
                opts["rx_drain_bps"] = drain_bps
            row = _run_cmodel_probe_row(cc_probe_bin, "cc", **opts)
            lost = int(row["egress_dropped"]) + int(row["rx_discards_phy"])
            seq_err = int(row["packet_seq_err"])
            ratio = (lost / seq_err) if seq_err > 0 else 0.0
            return {
                "burst_ratio": round(ratio, 6),
                "completions": int(row["completions"]),
                "egress_buffer_bytes": buf_bytes,
                "egress_dropped": int(row["egress_dropped"]),
                "health_ok": _check_probe_row_health(row),
                "packet_seq_err": seq_err,
                "packets_issued": int(row["packets_issued"]),
                "packets_lost": lost,
                "packets_retransmitted": int(row["packets_retransmitted"]),
                "recovery_episodes": int(row["recovery_episodes"]),
                "roce_adp_retrans": int(row["roce_adp_retrans"]),
                "rx_discards_phy": int(row["rx_discards_phy"]),
                "rx_drain_bps": drain_bps,
                "rx_packets_delivered": int(row["rx_packets_delivered"]),
                "senders": senders,
                "size_bytes": msg_bytes,
                "wire_bytes": int(row["wire_bytes"]),
            }

        def _run_identity_one(msg_bytes: int, senders: int) -> dict[str, Any]:
            common = {
                "size_bytes": msg_bytes,
                "depth": 1024,
                "messages": 8,
                "senders": senders,
                "qps": 1,
                "fabric_queue_bytes": 65_536,
            }
            row_c = _run_cmodel_probe_row(cc_probe_bin, "incast", **common)
            row_d = _run_cmodel_probe_row(
                cc_probe_bin,
                "cc",
                congestion_control=0,
                egress_buffer_bytes=0,
                queue_pairs_per_port=0,
                **common,
            )
            c_vs_d_diffs = [
                k for k, v in row_c.items() if k != "mode" and row_d.get(k) != v
            ]
            frozen_row = identity_ref[(msg_bytes, senders)]
            frozen_diffs = [
                k
                for k, v in row_d.items()
                if frozen_row.get(k, "") != "" and str(v) != frozen_row[k]
            ]
            return {
                "c_vs_d_diff_count": len(c_vs_d_diffs),
                "frozen_curves_diff_count": len(frozen_diffs),
                "health_ok": _check_probe_row_health(row_c)
                and _check_probe_row_health(row_d),
                "packet_seq_err": int(row_d["packet_seq_err"]),
                "senders": senders,
                "size_bytes": msg_bytes,
            }

        b1_specs = [
            (buf, sz, snd, 0)
            for buf in (5_200_000, 2_600_000)
            for sz in (65_536, 1_048_576)
            for snd in (2, 3)
        ] + [(5_200_000, 1_048_576, 2, SLICE_D_CAMPAIGN_DRAIN_BPS)]

        b4_specs = [
            (alpha, breset)
            for alpha in (350_000, 500_000)
            for breset in (1_048_576, 2_097_152, 16_777_216)
        ]

        id_specs = [(sz, snd) for sz in (65_536, 1_048_576) for snd in (1, 2, 3)]

        max_workers = min(16, max(2, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            fut_core = pool.submit(_run_core)
            futs_b1 = [pool.submit(_run_b1_one, *sp) for sp in b1_specs]
            futs_b4 = [pool.submit(_run_b4_one, *sp) for sp in b4_specs]
            futs_id = [pool.submit(_run_identity_one, *sp) for sp in id_specs]

            core_probe = fut_core.result()
            b1_cells = [f.result() for f in futs_b1]
            b4_cells = [f.result() for f in futs_b4]
            id_cells = [f.result() for f in futs_id]
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)
        shutil.rmtree(work_dir, ignore_errors=True)

    dpi_contract_ok = _check_dpi_header_contract()

    # Check B1 recovery invariance against frozen examples/rnic_cmodel_cc_v1/curves.csv.
    recovery_keys = (
        "completions",
        "wire_bytes",
        "recovery_episodes",
        "roce_adp_retrans",
        "packets_issued",
        "packets_retransmitted",
        "rx_packets_delivered",
        "egress_dropped",
        "rx_discards_phy",
    )
    b1_recovery_diff_count = 0
    b1_eight_cells = [c for c in b1_cells if c["rx_drain_bps"] == 0]
    b1_drain_cell = next(
        c for c in b1_cells if c["rx_drain_bps"] == SLICE_D_CAMPAIGN_DRAIN_BPS
    )
    for cell in b1_eight_cells:
        ref = incast_ref[
            (cell["egress_buffer_bytes"], cell["size_bytes"], cell["senders"])
        ]
        for rk in recovery_keys:
            if int(ref[rk]) != int(cell[rk]):
                b1_recovery_diff_count += 1
    for rk in recovery_keys:
        if int(drain_994_ref[rk]) != int(b1_drain_cell[rk]):
            b1_recovery_diff_count += 1

    b1_primary_cell = next(
        c
        for c in b1_eight_cells
        if (c["egress_buffer_bytes"], c["size_bytes"], c["senders"])
        == (5_200_000, 1_048_576, 2)
    )
    b1_min_ratio = min(c["burst_ratio"] for c in b1_eight_cells)
    b1_all_positive_seq_err = all(c["packet_seq_err"] > 0 for c in b1_cells)

    identity_off_preserved = all(
        c["c_vs_d_diff_count"] == 0 and c["frozen_curves_diff_count"] == 0
        for c in id_cells
    )

    pr_g = core_probe["guards"]
    all_cells_healthy = (
        bool(pr_g["G5_core_health_ok"])
        and all(c["health_ok"] for c in b1_cells)
        and all(c["health_ok"] for c in b4_cells)
        and all(c["health_ok"] for c in id_cells)
    )

    fatal_guards_passed = {
        "G1_expectations_sha256_freeze_ancestry_and_external_clean_worktree": g1_pass,
        "G2_native_rnic_ctest_including_pure_c11_dpi_driver_clean": bool(
            ctest_report["ctest_passed"]
        ),
        "G3_svh_and_c_header_dpi_signature_and_struct_layout_bijection": bool(
            dpi_contract_ok and pr_g["G3_native_bijection"]
        ),
        "G4_locked_rnic_files_preset_hashes_and_slice_c_identity_off_preserved": bool(
            locked_files_ok
            and pr_g["G4_preset_hashes_unchanged"]
            and identity_off_preserved
        ),
        "G5_zero_late_releases_inert_counters_and_monotonicity_across_all_cells": bool(
            all_cells_healthy
        ),
        "G6_design_doc_external_event_token_table_and_anomaly_projection_intact": bool(
            pr_g["G6_design_doc_contract_ok"]
        ),
    }

    exp_e = {item["id"]: item["expected"] for item in expectations["exact_oracles"]}
    pr_e = core_probe["exact_oracles"]

    e1_obs = pr_e["E1_loss_burst_two_burst_and_span_rollover_oracle"]
    e1_exp = exp_e["E1_loss_burst_two_burst_and_span_rollover_oracle"]
    e2_obs = pr_e["E2_rx_write_requests_opcode_filtering_oracle"]
    e2_exp = exp_e["E2_rx_write_requests_opcode_filtering_oracle"]
    e3_obs = pr_e["E3_ack_msn_aeth_progression_oracle"]
    e3_exp = exp_e["E3_ack_msn_aeth_progression_oracle"]
    e4_obs = pr_e["E4_ack_coalescing_in_place_merge_and_timer_flush_oracle"]
    e4_exp = exp_e["E4_ack_coalescing_in_place_merge_and_timer_flush_oracle"]
    e5_obs = pr_e["E5_send_rq_consumption_and_rnr_nak_oracle"]
    e5_exp = exp_e["E5_send_rq_consumption_and_rnr_nak_oracle"]
    e6_obs = pr_e["E6_staged_dcqcn_dual_gate_and_74_counter_dpi_replay_oracle"]
    e6_exp = exp_e["E6_staged_dcqcn_dual_gate_and_74_counter_dpi_replay_oracle"]

    exact_oracles_passed = {
        "E1_loss_burst_two_burst_and_span_rollover_oracle": bool(
            e1_obs["two_burst_lost_packets"] == e1_exp["two_burst_lost_packets"]
            and e1_obs["two_burst_packet_seq_err"]
            == e1_exp["two_burst_packet_seq_err"]
            and e1_obs["two_burst_recovery_episodes"]
            >= e1_exp["min_two_burst_recovery_episodes"]
            and e1_obs["span_rollover_packet_seq_err"]
            == e1_exp["span_rollover_packet_seq_err"]
        ),
        "E2_rx_write_requests_opcode_filtering_oracle": bool(
            e2_obs["dpi_parity"]
            and all(e2_obs[k] == v for k, v in e2_exp.items())
        ),
        "E3_ack_msn_aeth_progression_oracle": bool(
            e3_obs["dpi_parity"]
            and e3_obs["reply_psn_msn_pairs"] == e3_exp["reply_psn_msn_pairs"]
        ),
        "E4_ack_coalescing_in_place_merge_and_timer_flush_oracle": bool(
            e4_obs["dpi_parity"]
            and e4_obs["suppressed_intermediate"]
            and all(e4_obs[k] == v for k, v in e4_exp.items())
        ),
        "E5_send_rq_consumption_and_rnr_nak_oracle": bool(
            e5_obs["dpi_parity"]
            and e5_obs["exact_intermediate"]
            and all(e5_obs[k] == v for k, v in e5_exp.items())
        ),
        "E6_staged_dcqcn_dual_gate_and_74_counter_dpi_replay_oracle": bool(
            e6_obs["single_gate_holds_verified"]
            and e6_obs["replay_ok"]
            and all(e6_obs[k] == v for k, v in e6_exp.items())
        ),
    }

    exp_b = {
        item["id"]: item["expected"] for item in expectations["behavioral_instances"]
    }
    b1_exp = exp_b["B1_slice_d_incast_loss_burst_ratios_and_recovery_invariance"]
    b2_exp = exp_b["B2_ack_coalescing_window_and_inter_arrival_spacing_sweep"]
    b3_exp = exp_b["B3_responder_rq_credit_and_opcode_mix_sweep"]
    b4_exp = exp_b["B4_staged_dcqcn_campaign_transient_and_byte_gate_binding_sweep"]

    b2_obs = core_probe["behavioral_core"][
        "B2_ack_coalescing_window_and_inter_arrival_spacing_sweep"
    ]
    b3_obs = core_probe["behavioral_core"][
        "B3_responder_rq_credit_and_opcode_mix_sweep"
    ]

    b1_lo, b1_hi = b1_exp["campaign_cell_ratio_band"]
    b1_obs = {
        "all_eight_cells_min_burst_ratio": round(b1_min_ratio, 6),
        "campaign_drain_99p4g_burst_ratio": b1_drain_cell["burst_ratio"],
        "cells": b1_cells,
        "egress_buffers_bytes": [5_200_000, 2_600_000],
        "message_sizes_bytes": [65_536, 1_048_576],
        "primary_campaign_cell_burst_ratio": b1_primary_cell["burst_ratio"],
        "recovery_behavior_diff_count": b1_recovery_diff_count,
        "sender_counts": [2, 3],
    }

    b4_by_key = {
        (int(c["alpha_init_ppm"]), int(c["byte_reset_bytes"])): c for c in b4_cells
    }
    cut_lo, cut_hi = b4_exp["first_cut30_band_ms"]
    rec_lo, rec_hi = b4_exp["recovery95_band_ms"]
    b4_timer_cells_ok = True
    b4_all_cuts_ok = True
    b4_byte_gate_lengthens = True
    for alpha in b4_exp["alpha_init_candidates_ppm"]:
        c_1m = b4_by_key[(alpha, 1_048_576)]
        c_2m = b4_by_key[(alpha, 2_097_152)]
        c_16m = b4_by_key[(alpha, 16_777_216)]
        for c in (c_1m, c_2m, c_16m):
            if not (cut_lo <= float(c["first_cut30_ms"]) <= cut_hi):
                b4_all_cuts_ok = False
        for c in (c_1m, c_2m):
            if not (rec_lo <= float(c["recovery95_after_last_cut_ms"]) <= rec_hi):
                b4_timer_cells_ok = False
        if not (
            float(c_16m["recovery95_after_last_cut_ms"])
            > max(
                float(c_1m["recovery95_after_last_cut_ms"]),
                float(c_2m["recovery95_after_last_cut_ms"]),
            )
        ):
            b4_byte_gate_lengthens = False

    b4_obs = {
        "alpha_init_candidates_ppm": [350_000, 500_000],
        "byte_gate_binding_lengthens_recovery": b4_byte_gate_lengthens,
        "byte_reset_candidates_bytes": [1_048_576, 2_097_152, 16_777_216],
        "cells": b4_cells,
    }

    behavioral_passed = {
        "B1_slice_d_incast_loss_burst_ratios_and_recovery_invariance": bool(
            b1_all_positive_seq_err
            and b1_recovery_diff_count == b1_exp["recovery_behavior_diff_count"]
            and b1_min_ratio >= b1_exp["all_eight_cells_min_burst_ratio"]
            and b1_lo <= b1_primary_cell["burst_ratio"] <= b1_hi
            and b1_lo <= b1_drain_cell["burst_ratio"] <= b1_hi
        ),
        "B2_ack_coalescing_window_and_inter_arrival_spacing_sweep": bool(
            b2_obs["all_invariants_ok"]
            and all(b2_obs[k] == v for k, v in b2_exp.items())
        ),
        "B3_responder_rq_credit_and_opcode_mix_sweep": bool(
            b3_obs["all_cells_exact"]
            and all(b3_obs[k] == v for k, v in b3_exp.items())
        ),
        "B4_staged_dcqcn_campaign_transient_and_byte_gate_binding_sweep": bool(
            b4_all_cuts_ok
            and b4_timer_cells_ok
            and b4_byte_gate_lengthens
            == b4_exp["byte_gate_binding_lengthens_recovery"]
        ),
    }

    observed_behavioral = {
        "B1_slice_d_incast_loss_burst_ratios_and_recovery_invariance": b1_obs,
        "B2_ack_coalescing_window_and_inter_arrival_spacing_sweep": b2_obs,
        "B3_responder_rq_credit_and_opcode_mix_sweep": b3_obs,
        "B4_staged_dcqcn_campaign_transient_and_byte_gate_binding_sweep": b4_obs,
    }

    refusal_passed = {
        name: bool(core_probe["refusal_controls"].get(name, False))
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
            "observed": observed_behavioral,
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
            "G3_to_G6_probe": {
                **pr_g,
                "G3_dpi_header_pytest_ok": dpi_contract_ok,
                "G4_identity_off_cells": id_cells,
                "G4_identity_off_preserved": identity_off_preserved,
                "G4_locked_rnic_files_untouched": locked_files_ok,
            },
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
        "schema": "simllm-rnic-cmodel-loss-rx-dcqcn-results-v1",
        "study_id": "rnic_cmodel_loss_rx_dcqcn_v1",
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
        "task_ids": ["BACK-62", "BACK-64", "BACK-66"],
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
