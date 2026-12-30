"""Pre-registered study harness for BACK-9 structural RDMA work queues."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from simllm.backends import (
    RNIC_BOOKKEEPING_V2_SCHEMA,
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
WORK_QUEUE_H = RNIC_SOURCE_DIR / "include" / "simllm" / "rnic" / "work_queue.h"
WORK_QUEUE_CPP = RNIC_SOURCE_DIR / "src" / "work_queue.cpp"
WQ_PROBE_CPP = RNIC_SOURCE_DIR / "tools" / "wq_probe.cpp"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_inside_repo(candidate: Path) -> bool:
    resolved = candidate.resolve()
    root = REPO_ROOT.resolve()
    return resolved == root or root in resolved.parents


def _git_output(*args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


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
    subprocess.run(cfg_cmd, check=True, capture_output=True, text=True)
    jobs = str(max(1, os.cpu_count() or 4))
    build_cmd = [
        "cmake",
        "--build",
        str(build_dir),
        "--config",
        "Release",
        "-j",
        jobs,
    ]
    subprocess.run(build_cmd, check=True, capture_output=True, text=True)
    ctest_cmd = [
        "ctest",
        "--test-dir",
        str(build_dir),
        "-C",
        "Release",
        "--output-on-failure",
    ]
    ctest_proc = subprocess.run(ctest_cmd, check=True, capture_output=True, text=True)
    return {
        "ctest_passed": True,
        "ctest_summary_tail": ctest_proc.stdout.strip().splitlines()[-3:],
    }


def _run_legacy_wq_probe(
    wq_probe_bin: Path, bookkeeping_out: Path
) -> dict[str, int]:
    proc = subprocess.run(
        [
            str(wq_probe_bin),
            "--wqes",
            "8",
            "--doorbell-batch",
            "4",
            "--signal-every",
            "4",
            "--bookkeeping-out",
            str(bookkeeping_out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = list(csv.DictReader(io.StringIO(proc.stdout)))
    if len(rows) != 1:
        raise RuntimeError(f"expected 1 wq_probe CSV row, got {len(rows)}")
    row = rows[0]
    return {
        "cqes": int(row["cqes"]),
        "delivered": int(row["delivered"]),
        "doorbells": int(row["doorbells"]),
        "jct_ps": int(row["jct_ps"]),
        "posted": int(row["posted"]),
        "reclaimed": int(row["reclaimed"]),
    }


def _reconcile_bookkeeping_projections(
    bk_dir: Path, bk_files: list[str], legacy_v1_path: Path
) -> dict[str, Any]:
    v1_raw = json.loads(legacy_v1_path.read_text(encoding="utf-8"))
    v1_proj = rnic_bookkeeping_projection_from_json(v1_raw)
    v1_ledger = project_rnic_bookkeeping_to_ledger(v1_proj)
    validate_bookkeeping_ledger(v1_ledger)
    v1_wire = bookkeeping_ledger_v3_to_json(v1_ledger)
    if bookkeeping_ledger_v3_from_json(v1_wire) != v1_ledger:
        raise AssertionError("legacy v1 -> v3 ledger round-trip mismatch")

    reconciled_cells: list[dict[str, Any]] = []
    for filename in bk_files:
        cell_path = bk_dir / filename
        raw = json.loads(cell_path.read_text(encoding="utf-8"))
        proj = rnic_bookkeeping_projection_from_json(raw)
        if proj.schema != RNIC_BOOKKEEPING_V2_SCHEMA:
            raise AssertionError(f"{filename}: expected {RNIC_BOOKKEEPING_V2_SCHEMA}")
        ledger = project_rnic_bookkeeping_to_ledger(proj)
        validate_bookkeeping_ledger(ledger)
        wire = bookkeeping_ledger_v3_to_json(ledger)
        if wire["schema"] != BOOKKEEPING_V3_SCHEMA:
            raise AssertionError(f"{filename}: unexpected v3 wire schema")
        round_trip = bookkeeping_ledger_v3_from_json(wire)
        if round_trip != ledger:
            raise AssertionError(f"{filename}: v3 JSON round-trip mismatch")
        states = structural_wqe_projections(ledger)
        if len(states) != len(proj.wqes):
            raise AssertionError(f"{filename}: WQE count conservation mismatch")
        by_key = {state.key: state for state in states}
        for wqe in proj.wqes:
            matching_keys = [
                k
                for k in by_key
                if (
                    k.session_id,
                    k.endpoint,
                    k.wq_kind.value,
                    k.wq_id,
                    k.post_sequence,
                )
                == (
                    wqe.key.session_id,
                    wqe.key.endpoint,
                    wqe.key.wq_kind,
                    wqe.key.wq_id,
                    wqe.key.post_sequence,
                )
            ]
            if len(matching_keys) != 1:
                raise AssertionError(f"{filename}: missing projected key {wqe.key}")
            st = by_key[matching_keys[0]]
            if st.transport_retired_at_ps != wqe.timeline.transport_retired_at_ps:
                raise AssertionError(f"{filename}: retired timestamp mismatch")
            if st.cqe_visible_at_ps != wqe.timeline.cqe_visible_at_ps:
                raise AssertionError(f"{filename}: cqe_visible timestamp mismatch")
            if st.cq_polled_at_ps != wqe.timeline.polled_at_ps:
                raise AssertionError(f"{filename}: polled timestamp mismatch")
            if wqe.key.wq_kind == "send":
                if st.sq_reclaimed_at_ps != wqe.timeline.sq_reclaimed_at_ps:
                    raise AssertionError(f"{filename}: sq_reclaimed timestamp mismatch")
                if (
                    st.reclaim_reason is None
                    or st.reclaim_reason.value != wqe.sq_reclaim_reason
                ):
                    raise AssertionError(f"{filename}: sq_reclaim_reason mismatch")
        reconciled_cells.append(
            {
                "cell_file": filename,
                "ledger_entry_count": len(ledger.entries),
                "rx_match_count": len(proj.rx_matches),
                "session_id": proj.session_id,
                "wqe_count": len(proj.wqes),
            }
        )
    return {
        "all_reconciled": len(reconciled_cells) == len(bk_files) and len(bk_files) > 0,
        "cells": reconciled_cells,
        "legacy_v1_wqe_count": len(v1_proj.wqes),
        "reconciled_v2_file_count": len(reconciled_cells),
    }


def run_study(output_dir: Path, *, allow_dirty: bool = False) -> dict[str, Any]:
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    expectations_sha256 = _sha256_file(EXPECTATIONS_PATH)
    external_dir_ok = not _is_inside_repo(output_dir)
    if not external_dir_ok:
        raise ValueError("study --output-dir must lie outside the repository root")
    output_dir.mkdir(parents=True, exist_ok=True)

    git_head = _git_output("rev-parse", "HEAD")
    git_status = _git_output("status", "--porcelain")
    git_dirty = bool(git_status)
    g1_pass = external_dir_ok and (allow_dirty or not git_dirty)

    build_dir = output_dir / "cmake_build"
    work_dir = output_dir / "work"
    bk_dir = work_dir / "bookkeeping_v2"
    work_dir.mkdir(parents=True, exist_ok=True)
    bk_dir.mkdir(parents=True, exist_ok=True)

    binary_digests: dict[str, str] = {}
    try:
        ctest_report = _build_and_run_ctest(build_dir)
        wq_probe_bin = _find_built_binary(build_dir, "simllm_rnic_wq_probe")
        rdma_test_bin = _find_built_binary(
            build_dir, "simllm_rnic_rdma_work_queue_test"
        )
        rdma_probe_bin = _find_built_binary(
            build_dir, "simllm_rnic_rdma_wq_registry_probe"
        )
        binary_digests = {
            "simllm_rnic_rdma_work_queue_test_sha256": _sha256_file(rdma_test_bin),
            "simllm_rnic_rdma_wq_registry_probe_sha256": _sha256_file(rdma_probe_bin),
            "simllm_rnic_wq_probe_sha256": _sha256_file(wq_probe_bin),
        }
        legacy_v1_bk = work_dir / "legacy_wq_probe_v1.json"
        wq_baseline = _run_legacy_wq_probe(wq_probe_bin, legacy_v1_bk)

        probe_json_path = work_dir / "rdma_wq_registry_probe.json"
        subprocess.run(
            [
                str(rdma_probe_bin),
                "--json-out",
                str(probe_json_path),
                "--bookkeeping-dir",
                str(bk_dir),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        probe = json.loads(probe_json_path.read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)

    g2_exp = expectations["fatal_guards"]["G2_legacy_work_queue_byte_locks"]
    actual_wq_h = _sha256_file(WORK_QUEUE_H)
    actual_wq_cpp = _sha256_file(WORK_QUEUE_CPP)
    actual_wq_probe_cpp = _sha256_file(WQ_PROBE_CPP)
    g2_pass = (
        actual_wq_h == g2_exp["work_queue_h_sha256"]
        and actual_wq_cpp == g2_exp["work_queue_cpp_sha256"]
        and actual_wq_probe_cpp == g2_exp["wq_probe_cpp_sha256"]
        and wq_baseline == g2_exp["wq_probe_baseline"]
    )
    g3_pass = bool(ctest_report["ctest_passed"])
    g4_pass = bool(
        probe["guards"]["G4_no_fabricated_ibverbs_entry_and_first_packet_start"]
    )
    g5_pass = bool(probe["guards"]["G5_standalone_cq_and_ring_conservation"])
    reconcile_report = _reconcile_bookkeeping_projections(
        bk_dir, list(probe["bookkeeping_files"]), legacy_v1_bk
    )
    g6_pass = bool(reconcile_report["all_reconciled"])

    fatal_guards_passed = {
        "G1_provenance_and_external_output_dir": g1_pass,
        "G2_legacy_work_queue_byte_locks": g2_pass,
        "G3_native_rnic_werror_release_ctest": g3_pass,
        "G4_no_fabricated_ibverbs_entry_and_first_packet_start": g4_pass,
        "G5_standalone_cq_and_ring_conservation": g5_pass,
        "G6_exact_public_bookkeeping_v3_reconciliation": g6_pass,
    }

    exp_e = expectations["exact_oracles"]
    pr_e = probe["exact_oracles"]
    exact_oracles_passed = {
        "E1_wqebb_and_inline_encoding": pr_e["E1_rows"]
        == exp_e["E1_wqebb_and_inline_encoding"]["rows"],
        "E2_two_wqs_sharing_one_standalone_cq_and_rq_match": pr_e["E2"]
        == exp_e["E2_two_wqs_sharing_one_standalone_cq_and_rq_match"],
        "E3_srq_dynamic_qp_matching_lwm_and_rnr": pr_e["E3"]
        == exp_e["E3_srq_dynamic_qp_matching_lwm_and_rnr"],
        "E4_fence_serialization_and_start_latency": pr_e["E4"]
        == exp_e["E4_fence_serialization_and_start_latency"],
        "E5_unsignaled_reclaim_three_paths_and_wqebb_wrap": pr_e["E5"]
        == exp_e["E5_unsignaled_reclaim_three_paths_and_wqebb_wrap"],
        "E6_cqe_format_profiles_compression_and_owner_phase_wrap": pr_e["E6"]
        == exp_e["E6_cqe_format_profiles_compression_and_owner_phase_wrap"],
        "E7_cq_moderation_and_completion_channel_arming": pr_e["E7"]
        == exp_e["E7_cq_moderation_and_completion_channel_arming"],
        "E8_wr_chain_prefix_acceptance_and_cq_overrun": pr_e["E8"]
        == exp_e["E8_wr_chain_prefix_acceptance_and_cq_overrun"],
    }

    exp_b = expectations["behavioral_instances"]
    pr_b = probe["behavioral"]
    behavioral_passed = {
        "B1_wqebb_fetch_scaling_with_inline_and_sge_segments": (
            pr_b["B1_monotonic_fetch_ps"]
            is exp_b["B1_wqebb_fetch_scaling_with_inline_and_sge_segments"][
                "monotonic_fetch_ps"
            ]
            and pr_b["B1_zero_payload_dma_across_inline"]
            is exp_b["B1_wqebb_fetch_scaling_with_inline_and_sge_segments"][
                "zero_payload_dma_across_inline"
            ]
        ),
        "B2_inline_vs_sge_small_payload_dma_crossover": (
            pr_b["B2_inline_64b_admitted_less_than_sge_64b"]
            is exp_b["B2_inline_vs_sge_small_payload_dma_crossover"][
                "inline_64b_admitted_less_than_sge_64b"
            ]
        ),
        "B3_shared_cq_cqe_compression_same_sq_vs_alternating_sqs": (
            pr_b["B3_cqe64_same_sq_bytes"]
            == exp_b["B3_shared_cq_cqe_compression_same_sq_vs_alternating_sqs"][
                "cqe64_same_sq_physical_bytes"
            ]
            and pr_b["B3_cqe128_same_sq_bytes"]
            == exp_b["B3_shared_cq_cqe_compression_same_sq_vs_alternating_sqs"][
                "cqe128_same_sq_physical_bytes"
            ]
            and pr_b["B3_alternating_2sq_bytes"]
            == exp_b["B3_shared_cq_cqe_compression_same_sq_vs_alternating_sqs"][
                "alternating_2sq_physical_bytes"
            ]
            and (
                pr_b["B3_cqe64_same_sq_bytes"]
                < pr_b["B3_cqe128_same_sq_bytes"]
                < pr_b["B3_alternating_2sq_bytes"]
            )
        ),
        "B4_fence_latency_increases_monotonically_with_prior_read_rtt": (
            pr_b["B4_strict_fenced_send_admitted_monotonic"]
            is exp_b["B4_fence_latency_increases_monotonically_with_prior_read_rtt"][
                "strict_fenced_send_admitted_monotonic"
            ]
        ),
        "B5_cq_moderation_count_vs_period_crossover": (
            pr_b["B5_burst_fires_on_count_before_period"]
            is exp_b["B5_cq_moderation_count_vs_period_crossover"][
                "burst_fires_on_count_before_period"
            ]
            and pr_b["B5_sparse_fires_on_period_after_first_cqe"]
            is exp_b["B5_cq_moderation_count_vs_period_crossover"][
                "sparse_fires_on_period_after_first_cqe"
            ]
        ),
        "B6_shared_cq_pci_dma_cqe128_vs_cqe64_visibility": (
            pr_b["B6_cqe128_visible_greater_than_cqe64_visible"]
            is exp_b["B6_shared_cq_pci_dma_cqe128_vs_cqe64_visibility"][
                "cqe128_visible_greater_than_cqe64_visible"
            ]
        ),
    }

    refusal_passed = {
        name: bool(probe["refusal_controls"].get(name, False))
        for name in expectations["refusal_controls"]
    }

    all_guards = all(fatal_guards_passed.values())
    all_exact = all(exact_oracles_passed.values())
    all_behavioral = all(behavioral_passed.values())
    all_refusal = all(refusal_passed.values())
    if not all_guards:
        verdict = "VOID"
    elif all_exact and all_behavioral and all_refusal:
        verdict = "PASS"
    else:
        verdict = "FAIL"

    results = {
        "behavioral_instances": {
            "observed": pr_b,
            "passed": behavioral_passed,
        },
        "bookkeeping_v3_reconciliation": reconcile_report,
        "calibration_claim": False,
        "exact_oracles": {
            "observed": pr_e,
            "passed": exact_oracles_passed,
        },
        "fatal_guards": {
            "G2_observed": {
                "work_queue_cpp_sha256": actual_wq_cpp,
                "work_queue_h_sha256": actual_wq_h,
                "wq_probe_baseline": wq_baseline,
                "wq_probe_cpp_sha256": actual_wq_probe_cpp,
            },
            "G3_ctest": ctest_report,
            "passed": fatal_guards_passed,
        },
        "owner": "BACK-9",
        "provenance": {
            "binary_digests": binary_digests,
            "expectations_sha256": expectations_sha256,
            "git_dirty": git_dirty,
            "git_head": git_head,
        },
        "refusal_controls": refusal_passed,
        "schema": "simllm-rdma-work-queue-results-v1",
        "study": "rdma_work_queue_v1",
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
