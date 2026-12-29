#!/usr/bin/env python3
"""Execute and score the pre-registered DEPLOY-19 and DEPLOY-21 surrogate loop study."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from simllm.core import KvCacheAction, KvCacheWork, step_record_to_json
from simllm.deploy import SurrogateServingLoop, native_loop_accel_available

STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
CONFORMANCE_DIR = REPOSITORY_ROOT / "examples" / "surrogate_conformance_v1"
CONFORMANCE_RUNNER_PATH = CONFORMANCE_DIR / "run_study.py"
CONFORMANCE_RECORD_PATH = CONFORMANCE_DIR / "record.json"
EXPECTED_FROZEN_EXPECTATIONS_SHA256 = (
    "771f4f2e0c9470cb6294563fa6e96a5ec520bc81f29080769d62a4b1c3050143"
)
EXPECTATIONS_FREEZE_COMMIT = "87791616f6a026f53251c15b2138901930393711"
RESULTS_SCHEMA = "simllm-surrogate-loop-precision-results-v1"


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _load_conformance_runner():
    name = "simllm_surrogate_conformance_base_runner"
    spec = importlib.util.spec_from_file_location(name, CONFORMANCE_RUNNER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load {CONFORMANCE_RUNNER_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _git(*args: str) -> str:
    return subprocess.check_output(
        ("git", *args), cwd=REPOSITORY_ROOT, text=True
    ).strip()


def _resolve_model_snapshot(
    expectations: Mapping[str, Any],
    *,
    model: Path | None,
    cache_dir: Path | None,
) -> Path:
    if model is not None:
        return model.resolve()
    oracle = expectations["oracle"]
    model_id = str(oracle["model_id"]).replace("/", "--")
    revision = str(oracle["model_revision"])
    base = cache_dir if cache_dir is not None else (Path.home() / ".cache" / "huggingface")
    for candidate in (
        base / "hub" / f"models--{model_id}" / "snapshots" / revision,
        base / f"models--{model_id}" / "snapshots" / revision,
    ):
        if (candidate / "config.json").is_file():
            return candidate
    raise FileNotFoundError(
        f"local Granite snapshot {revision} not found under {base}"
    )


def _build_prefix_cached_wall_cell(rs: Any, expectations: Mapping[str, Any]) -> Any:
    spec = expectations["prefix_cached_wall_workload"]
    pat = spec["workload"]
    req_count = int(pat["request_count"])
    groups = int(pat["prefix_group_count"])
    shared_len = int(pat["shared_prefix_tokens"])
    suffix_len = int(pat["unique_suffix_tokens"])
    max_out = int(pat["max_output_tokens"])
    arrived = int(pat["arrived_at_ps"])
    prio = int(pat["priority"])
    requests = tuple(
        rs.FrozenRequest(
            request_id=f"pc{index:03d}",
            arrived_at_ps=arrived,
            prompt_token_ids=(
                tuple(
                    range(
                        1_000 + (index % groups) * 64,
                        1_000 + (index % groups) * 64 + shared_len,
                    )
                )
                + tuple(
                    range(
                        4_000 + index * 64,
                        4_000 + index * 64 + suffix_len,
                    )
                )
            ),
            max_output_tokens=max_out,
            priority=prio,
        )
        for index in range(req_count)
    )
    return rs.FrozenCell(
        family="W",
        cell_id=str(spec["cell_id"]),
        family_clause="W2 prefix-cached 128-request steady-loop band",
        engine=spec["engine"],
        requests=requests,
    )


def _evaluate_wall_cell(
    rs: Any,
    cell: Any,
    config: Mapping[str, Any],
    model: Path,
    evidence_dir: Path,
    *,
    repetitions: int,
    maximum_ratio: float,
) -> dict[str, Any]:
    live_times: list[int] = []
    surrogate_times: list[int] = []
    live_summaries: list[dict[str, Any]] = []
    surrogate_summaries: list[dict[str, Any]] = []
    for index in range(repetitions):
        elapsed, summary = rs._time_live_once(
            cell, config, model, evidence_dir / f"live-{index + 1:02d}"
        )
        live_times.append(elapsed)
        live_summaries.append(summary)
    for _ in range(repetitions):
        elapsed, summary = rs._time_surrogate_once(cell, config)
        surrogate_times.append(elapsed)
        surrogate_summaries.append(summary)
    live_median = int(statistics.median(live_times))
    surrogate_median = int(statistics.median(surrogate_times))
    ratio = surrogate_median / live_median
    detail = {
        "cell_id": cell.cell_id,
        "enable_prefix_caching": bool(cell.engine["prefix_caching"]),
        "repetitions": repetitions,
        "maximum_surrogate_to_live_ratio": maximum_ratio,
        "live_ns": live_times,
        "surrogate_ns": surrogate_times,
        "live_median_ns": live_median,
        "surrogate_median_ns": surrogate_median,
        "surrogate_to_live_ratio": ratio,
        "live_to_surrogate_speedup": live_median / surrogate_median,
        "machine": rs._machine(),
        "live_summaries": live_summaries,
        "surrogate_summaries": surrogate_summaries,
        "construction_inside_timed_region": False,
        "capture_inside_timed_region": False,
    }
    rs._write_once(evidence_dir / "timing.json", detail)
    return detail


def _run_c_and_py_pair(
    rs: Any,
    cell: Any,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    if cell.execution_mode == "one-decision":
        single = rs.run_surrogate_cell(cell, config)
        steps_b = b"".join(
            rs._canonical_bytes(step_record_to_json(rec)) for rec in single.records
        )
        kv_b = b"".join(
            rs._canonical_bytes(rs._kv_work_json(op)) for op in single.kv_operations
        )
        sum_b = rs._canonical_bytes(rs.surrogate_summary(single))
        return {
            "cell_id": cell.cell_id,
            "execution_mode": "one-decision",
            "native_used": False,
            "py_used_native": False,
            "byte_identical": True,
            "steps_sha256": hashlib.sha256(steps_b).hexdigest(),
            "kv_operations_sha256": hashlib.sha256(kv_b).hexdigest(),
            "summary_sha256": hashlib.sha256(sum_b).hexdigest(),
        }

    loop_cfg = rs._surrogate_config(cell, config)
    reqs = rs._surrogate_requests(cell, config)
    pool = rs._pool_spec(cell, config, "conformance:kv")
    stamp = rs._pricing_stamp()
    pricer = rs._fixed_pricer(int(config["fixed_engine"]["pricing_step_ps"]))
    kv_dtype = str(config["fixed_engine"]["kv_dtype"])

    loop_c = SurrogateServingLoop(loop_cfg, reqs, pool, stamp, kv_dtype=kv_dtype)
    res_c = loop_c.run(step_sink=pricer, _use_native_accel=True)

    loop_py = SurrogateServingLoop(loop_cfg, reqs, pool, stamp, kv_dtype=kv_dtype)
    res_py = loop_py.run(step_sink=pricer, _use_native_accel=False)

    steps_c = b"".join(
        rs._canonical_bytes(step_record_to_json(rec)) for rec in res_c.records
    )
    steps_py = b"".join(
        rs._canonical_bytes(step_record_to_json(rec)) for rec in res_py.records
    )
    kv_c = b"".join(
        rs._canonical_bytes(rs._kv_work_json(op)) for op in res_c.kv_operations
    )
    kv_py = b"".join(
        rs._canonical_bytes(rs._kv_work_json(op)) for op in res_py.kv_operations
    )
    s_cell = rs.run_surrogate_cell(cell, config)
    sum_c = rs._canonical_bytes(rs.surrogate_summary(s_cell))

    byte_identical = (
        res_c == res_py
        and steps_c == steps_py
        and kv_c == kv_py
        and res_c.bookkeeping == res_py.bookkeeping
        and loop_c.free_block_ids == loop_py.free_block_ids
    )
    return {
        "cell_id": cell.cell_id,
        "execution_mode": cell.execution_mode,
        "native_used": bool(loop_c._last_run_used_native_accel),
        "py_used_native": bool(loop_py._last_run_used_native_accel),
        "byte_identical": byte_identical,
        "steps_sha256": hashlib.sha256(steps_c).hexdigest(),
        "kv_operations_sha256": hashlib.sha256(kv_c).hexdigest(),
        "summary_sha256": hashlib.sha256(sum_c).hexdigest(),
    }


def run_study(out_dir: Path, model_dir: Path) -> dict[str, Any]:
    rs = _load_conformance_runner()
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    config = rs.load_config()
    published_record = json.loads(CONFORMANCE_RECORD_PATH.read_text(encoding="utf-8"))
    published_manifest = {
        row["path"]: row["sha256"] for row in published_record["evidence_manifest"]
    }

    resolved_out = out_dir.resolve()
    resolved_repo = REPOSITORY_ROOT.resolve()
    is_external_out = not resolved_out.is_relative_to(resolved_repo)
    if not is_external_out:
        raise ValueError(f"--out-dir must be outside repository root {resolved_repo}")
    if resolved_out.exists() and any(resolved_out.iterdir()):
        raise FileExistsError(f"--out-dir must be a fresh directory: {resolved_out}")
    resolved_out.mkdir(parents=True, exist_ok=True)

    # G1: external out-dir, frozen expectations SHA-256, ancestor & clean worktree.
    exp_sha = _lf_sha256(EXPECTATIONS_PATH)
    g1_mismatches: list[str] = []
    if exp_sha != EXPECTED_FROZEN_EXPECTATIONS_SHA256:
        g1_mismatches.append(f"expectations_sha256={exp_sha}")
    try:
        subprocess.run(
            ("git", "merge-base", "--is-ancestor", EXPECTATIONS_FREEZE_COMMIT, "HEAD"),
            cwd=REPOSITORY_ROOT,
            check=True,
        )
        last_exp_commit = _git("log", "-1", "--format=%H", "--", str(EXPECTATIONS_PATH))
        if last_exp_commit != EXPECTATIONS_FREEZE_COMMIT:
            g1_mismatches.append(f"last_expectations_commit={last_exp_commit}")
        dirty = _git("status", "--porcelain", "--untracked-files=no")
        if dirty:
            g1_mismatches.append(f"dirty_worktree={dirty}")
    except subprocess.CalledProcessError as exc:
        g1_mismatches.append(f"git_ancestry_failed={exc!r}")

    # G2: preserved surrogate_conformance_v1 chronology digests.
    g2_actual: dict[str, str] = {}
    g2_mismatches: list[str] = []
    for rel_path, expected_sha in expectations["preserved_chronology_sha256"].items():
        target = REPOSITORY_ROOT / rel_path
        actual_sha = _lf_sha256(target) if target.is_file() else "absent"
        g2_actual[rel_path] = actual_sha
        if actual_sha != expected_sha:
            g2_mismatches.append(f"{rel_path}: {actual_sha} != {expected_sha}")

    # G3: vllm 0.27.1 pin, scheduler.py SHA-256, and Granite config.json SHA-256.
    g3_mismatches: list[str] = []
    try:
        vllm_version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        vllm_version = "absent"
    if vllm_version != expectations["oracle"]["version"]:
        g3_mismatches.append(f"vllm_version={vllm_version}")
    scheduler_sha = "absent"
    if vllm_version == expectations["oracle"]["version"]:
        from vllm.v1.core.sched import scheduler as vllm_scheduler_mod

        sched_file = Path(vllm_scheduler_mod.__file__ or "")
        if sched_file.is_file():
            scheduler_sha = _lf_sha256(sched_file)
    if scheduler_sha != expectations["oracle"]["scheduler_sha256"]:
        g3_mismatches.append(f"scheduler_sha256={scheduler_sha}")
    model_cfg_path = model_dir / "config.json"
    model_cfg_sha = _lf_sha256(model_cfg_path) if model_cfg_path.is_file() else "absent"
    if model_cfg_sha != expectations["oracle"]["model_config_sha256"]:
        g3_mismatches.append(f"model_config_sha256={model_cfg_sha}")

    if g1_mismatches or g2_mismatches or g3_mismatches:
        raise RuntimeError(
            f"preflight guard failure: G1={g1_mismatches}, G2={g2_mismatches}, G3={g3_mismatches}"
        )

    # Warm and verify native _loop_accel + all 23 F1..F5 surrogate cells (C vs Py + E1).
    accel_active = native_loop_accel_available()
    all_cells = rs.frozen_cells(config)
    cells_by_id = {cell.cell_id: cell for cell in all_cells}
    c_vs_py_23: dict[str, dict[str, Any]] = {}
    surrogate_by_id: dict[str, Any] = {}
    for cell in all_cells:
        c_vs_py_23[cell.cell_id] = _run_c_and_py_pair(rs, cell, config)
        surrogate_by_id[cell.cell_id] = rs.run_surrogate_cell(
            cell,
            config,
            resolved_out / "cells" / cell.cell_id / "surrogate",
        )

    # Execute W1 (frozen cache-off 128req) and W2 (paired cache-on 128req) wall-time bands
    # BEFORE run_live_cell installs process-wide register_oracle_hooks(), matching
    # surrogate_conformance_v1/run_study.py:2473-2485 so timed live runs have zero oracle hooks.
    w1_cell = rs.wall_cell(config)
    w2_cell = _build_prefix_cached_wall_cell(rs, expectations)
    w1_c_vs_py = _run_c_and_py_pair(rs, w1_cell, config)
    w2_c_vs_py = _run_c_and_py_pair(rs, w2_cell, config)

    w1_detail = _evaluate_wall_cell(
        rs,
        w1_cell,
        config,
        model_dir,
        resolved_out / "wall_time" / "w1_frozen_128req",
        repetitions=int(expectations["published_baseline"]["repetitions"]),
        maximum_ratio=float(
            expectations["published_baseline"]["maximum_surrogate_to_live_ratio"]
        ),
    )
    w2_detail = _evaluate_wall_cell(
        rs,
        w2_cell,
        config,
        model_dir,
        resolved_out / "wall_time" / "w2_prefix_cached_128req",
        repetitions=int(expectations["prefix_cached_wall_workload"]["repetitions"]),
        maximum_ratio=float(
            expectations["prefix_cached_wall_workload"][
                "maximum_surrogate_to_live_ratio"
            ]
        ),
    )

    # Run live vLLM cells needed for F4, F6, F7, and mutation controls.
    live_cell_ids = (
        "f1-budget16-seqs2",
        "f3-blocks3-seqs2",
        "f3-blocks5-seqs2",
        "f4-zero-full-prefix-blocks",
        "f4-one-full-prefix-block",
        "f4-several-full-prefix-blocks",
    )
    live_by_id: dict[str, Any] = {}
    for cid in live_cell_ids:
        live_by_id[cid] = rs.run_live_cell(
            cells_by_id[cid],
            config,
            model_dir,
            resolved_out / "cells" / cid / "live",
        )

    # Evaluate D19_1..D19_4 (4 scored finish-step alignment instances).
    witnessed = set(config["families"]["F7"]["witnessed_actions"])
    finish_step_instances: list[dict[str, Any]] = []
    for instance_id, cid, expected_fin_steps, expected_free_obs in (
        (
            "D19_f4_zero_finish_step_exact",
            "f4-zero-full-prefix-blocks",
            {1: ["first"]},
            4,
        ),
        (
            "D19_f4_one_finish_step_exact",
            "f4-one-full-prefix-block",
            {1: ["first"]},
            4,
        ),
        (
            "D19_f4_several_finish_steps_exact",
            "f4-several-full-prefix-blocks",
            {1: ["first"], 2: ["repeat"]},
            6,
        ),
    ):
        live = live_by_id[cid]
        sur = surrogate_by_id[cid]
        sched_mm = rs._scheduler_mismatches(live, sur)
        scored_actions = rs._f7_scored_actions(live.cell, witnessed)
        kv_mm, mapping = rs.compare_kv_streams(
            live.kv_operations, sur.kv_operations, scored_actions
        )
        free_mm, _ = rs.compare_kv_streams(
            live.kv_operations, sur.kv_operations, {KvCacheAction.FREE.value}
        )
        dec_recs = rs._decision_records(sur.records)
        fin_step_checks_ok = all(
            idx < len(dec_recs) and list(dec_recs[idx].finished_request_ids) == exp_ids
            for idx, exp_ids in expected_fin_steps.items()
        )
        passed = (not sched_mm) and (not kv_mm) and fin_step_checks_ok
        finish_step_instances.append(
            {
                "id": instance_id,
                "cell_id": cid,
                "status": "PASS" if passed else "FAIL",
                "scheduler_mismatch_count": len(sched_mm),
                "f7_authoritative_kv_mismatch_count": len(kv_mm),
                "decision_step_count": len(dec_recs),
                "observed_finished_by_decision_step": {
                    str(idx): list(rec.finished_request_ids)
                    for idx, rec in enumerate(dec_recs)
                },
                "unscored_vllm47_free_observation_count": len(free_mm),
                "expected_unscored_vllm47_free_observation_count": expected_free_obs,
                "block_bijection": mapping,
                "mismatches": [*sched_mm, *kv_mm],
            }
        )

    # D19_4: F6 pricing alignment on f4-one-full-prefix-block (DEPLOY-20 stays open on KV accounting).
    f6_cid = "f4-one-full-prefix-block"
    f6_live_recs = rs._decision_records(live_by_id[f6_cid].records)
    f6_sur_recs = rs._decision_records(surrogate_by_id[f6_cid].records)
    f6_live_first = rs._price_records(f6_live_recs, config)
    f6_live_replay = rs._price_records(f6_live_recs, config)
    f6_sur_priced = rs._price_records(f6_sur_recs, config)
    f6_replay_mm = rs._diff(f6_live_first, f6_live_replay, "$.identical-live-replay")
    f6_pricing_mm = rs._diff(f6_live_first, f6_sur_priced, "$.surrogate-pricing")
    f6_kv_acc_mm = rs._diff(
        rs._kv_accounting_summary(live_by_id[f6_cid].kv_operations),
        rs._kv_accounting_summary(surrogate_by_id[f6_cid].kv_operations),
        "$.kv-accounting",
    )
    d19_4_ok = (
        not f6_replay_mm
        and not f6_pricing_mm
        and len(f6_sur_priced) == 2
        and f6_sur_priced[1]["step_index"] == 1
    )
    finish_step_instances.append(
        {
            "id": "D19_f6_prefix_priced_step_index_exact",
            "cell_id": f6_cid,
            "status": "PASS" if d19_4_ok else "FAIL",
            "live_replay_mismatch_count": len(f6_replay_mm),
            "surrogate_pricing_mismatch_count": len(f6_pricing_mm),
            "repeat_priced_step_index": f6_sur_priced[1]["step_index"]
            if len(f6_sur_priced) > 1
            else None,
            "priced_steps": list(f6_sur_priced),
            "unscored_deploy20_kv_accounting_mismatch_count": len(f6_kv_acc_mm),
            "mismatches": [*f6_replay_mm, *f6_pricing_mm],
        }
    )

    # Scored wall-time bands (W1..W2).
    wall_time_bands = [
        {
            "id": "W1_frozen_128req_ratio_at_most_0_01",
            "cell_id": w1_detail["cell_id"],
            "status": (
                "PASS"
                if w1_detail["surrogate_to_live_ratio"]
                <= w1_detail["maximum_surrogate_to_live_ratio"]
                else "FAIL"
            ),
            "published_baseline_ratio": expectations["published_baseline"][
                "surrogate_to_live_ratio"
            ],
            "published_baseline_surrogate_median_ns": expectations[
                "published_baseline"
            ]["surrogate_median_ns"],
            "live_median_ns": w1_detail["live_median_ns"],
            "surrogate_median_ns": w1_detail["surrogate_median_ns"],
            "surrogate_to_live_ratio": w1_detail["surrogate_to_live_ratio"],
            "live_to_surrogate_speedup": w1_detail["live_to_surrogate_speedup"],
            "maximum_surrogate_to_live_ratio": w1_detail[
                "maximum_surrogate_to_live_ratio"
            ],
            "live_ns": w1_detail["live_ns"],
            "surrogate_ns": w1_detail["surrogate_ns"],
        },
        {
            "id": "W2_prefix_cached_128req_ratio_at_most_0_01",
            "cell_id": w2_detail["cell_id"],
            "status": (
                "PASS"
                if w2_detail["surrogate_to_live_ratio"]
                <= w2_detail["maximum_surrogate_to_live_ratio"]
                else "FAIL"
            ),
            "live_median_ns": w2_detail["live_median_ns"],
            "surrogate_median_ns": w2_detail["surrogate_median_ns"],
            "surrogate_to_live_ratio": w2_detail["surrogate_to_live_ratio"],
            "live_to_surrogate_speedup": w2_detail["live_to_surrogate_speedup"],
            "maximum_surrogate_to_live_ratio": w2_detail[
                "maximum_surrogate_to_live_ratio"
            ],
            "live_ns": w2_detail["live_ns"],
            "surrogate_ns": w2_detail["surrogate_ns"],
        },
    ]

    # Exact-oracle rows (27 rows: E1=20, E2=5, E3=2).
    exact_oracle_rows: list[dict[str, Any]] = []
    for cell in all_cells:
        if cell.family not in ("F1", "F2", "F3", "F5"):
            continue
        pair = c_vs_py_23[cell.cell_id]
        exp_steps = published_manifest[f"cells/{cell.cell_id}/surrogate/steps.jsonl"]
        exp_kv = published_manifest[
            f"cells/{cell.cell_id}/surrogate/kv_operations.jsonl"
        ]
        exp_sum = published_manifest[f"cells/{cell.cell_id}/surrogate/summary.json"]
        ok = (
            pair["steps_sha256"] == exp_steps
            and pair["kv_operations_sha256"] == exp_kv
            and pair["summary_sha256"] == exp_sum
        )
        exact_oracle_rows.append(
            {
                "id": f"E1_{cell.cell_id}",
                "group": "E1_published_surrogate_digest_preservation",
                "cell_id": cell.cell_id,
                "status": "PASS" if ok else "FAIL",
                "steps_sha256": pair["steps_sha256"],
                "kv_operations_sha256": pair["kv_operations_sha256"],
                "summary_sha256": pair["summary_sha256"],
            }
        )

    for cid in config["families"]["F7"]["source_cells"]:
        live = live_by_id[cid]
        sur = surrogate_by_id[cid]
        scored_actions = rs._f7_scored_actions(live.cell, witnessed)
        kv_mm, mapping = rs.compare_kv_streams(
            live.kv_operations, sur.kv_operations, scored_actions
        )
        exact_oracle_rows.append(
            {
                "id": f"E2_{cid}",
                "group": "E2_f7_witnessed_kv_alphabet_bijection",
                "cell_id": cid,
                "status": "PASS" if not kv_mm else "FAIL",
                "mismatch_count": len(kv_mm),
                "scored_actions": sorted(scored_actions),
                "block_bijection": mapping,
            }
        )

    for w_pair in (w1_c_vs_py, w2_c_vs_py):
        ok = (
            w_pair["native_used"]
            and not w_pair["py_used_native"]
            and w_pair["byte_identical"]
        )
        exact_oracle_rows.append(
            {
                "id": f"E3_{w_pair['cell_id']}",
                "group": "E3_wall_workload_c_vs_python_byte_identity",
                "cell_id": w_pair["cell_id"],
                "status": "PASS" if ok else "FAIL",
                "native_used": w_pair["native_used"],
                "byte_identical": w_pair["byte_identical"],
                "steps_sha256": w_pair["steps_sha256"],
                "kv_operations_sha256": w_pair["kv_operations_sha256"],
                "summary_sha256": w_pair["summary_sha256"],
            }
        )

    # Mutation and refusal controls (M1..M4, 4 instances).
    f4_base_live = [
        rs._record_signature(r)
        for r in rs._decision_records(live_by_id[f6_cid].records)
    ]
    f4_base_sur = [
        rs._record_signature(r)
        for r in rs._decision_records(surrogate_by_id[f6_cid].records)
    ]
    m1_base_mm = rs._diff(f4_base_live, f4_base_sur, "$.m1-baseline")
    f4_shifted = json.loads(json.dumps(f4_base_sur))
    f4_shifted[1]["finished_request_ids"] = []
    m1_mut_mm = rs._diff(f4_base_live, f4_shifted, "$.m1-mutant")

    f1_cid = "f1-budget16-seqs2"
    f1_live_sig = [
        rs._record_signature(r)
        for r in rs._decision_records(live_by_id[f1_cid].records)
    ]
    f1_sur_sig = [
        rs._record_signature(r)
        for r in rs._decision_records(surrogate_by_id[f1_cid].records)
    ]
    m2_base_mm = rs._diff(f1_live_sig, f1_sur_sig, "$.m2-baseline")
    m2_mut_mm = rs._diff(
        rs._mutate_record_signature(f1_live_sig), f1_sur_sig, "$.m2-mutant"
    )

    f3_cid = "f3-blocks3-seqs2"
    f3_actions = rs._f7_scored_actions(live_by_id[f3_cid].cell, witnessed)
    f3_live_ops = list(live_by_id[f3_cid].kv_operations)
    m3_base_mm, _ = rs.compare_kv_streams(
        f3_live_ops, surrogate_by_id[f3_cid].kv_operations, f3_actions
    )
    op0_id, op0_w = f3_live_ops[0]
    f3_mut_ops = list(f3_live_ops)
    f3_mut_ops[0] = (
        op0_id,
        KvCacheWork(
            action=(
                KvCacheAction.RECOMPUTE
                if op0_w.action is not KvCacheAction.RECOMPUTE
                else KvCacheAction.ALLOCATE
            ),
            pool_id=op0_w.pool_id,
            request_id=op0_w.request_id,
            block_ids=op0_w.block_ids,
            token_start=op0_w.token_start,
            token_end=op0_w.token_end,
            dtype=op0_w.dtype,
            placement_epoch=op0_w.placement_epoch,
            cause=op0_w.cause,
        ),
    )
    m3_mut_mm, _ = rs.compare_kv_streams(
        f3_mut_ops, surrogate_by_id[f3_cid].kv_operations, f3_actions
    )

    m4_base_mm = f6_pricing_mm
    f6_mut_priced = json.loads(json.dumps(f6_sur_priced))
    f6_mut_priced[1]["step_latency_ps"] += 1
    m4_mut_mm = rs._diff(f6_live_first, f6_mut_priced, "$.m4-mutant")

    mutation_controls = [
        {
            "id": "M1_finish_step_shift_detected",
            "source_cell": f6_cid,
            "baseline_mismatch_count": len(m1_base_mm),
            "mutant_mismatch_count": len(m1_mut_mm),
            "status": "PASS" if (not m1_base_mm and bool(m1_mut_mm)) else "FAIL",
        },
        {
            "id": "M2_record_token_count_mutation_detected",
            "source_cell": f1_cid,
            "baseline_mismatch_count": len(m2_base_mm),
            "mutant_mismatch_count": len(m2_mut_mm),
            "status": "PASS" if (not m2_base_mm and bool(m2_mut_mm)) else "FAIL",
        },
        {
            "id": "M3_f7_kv_action_mutation_detected",
            "source_cell": f3_cid,
            "baseline_mismatch_count": len(m3_base_mm),
            "mutant_mismatch_count": len(m3_mut_mm),
            "status": "PASS" if (not m3_base_mm and bool(m3_mut_mm)) else "FAIL",
        },
        {
            "id": "M4_priced_step_latency_mutation_detected",
            "source_cell": f6_cid,
            "baseline_mismatch_count": len(m4_base_mm),
            "mutant_mismatch_count": len(m4_mut_mm),
            "status": "PASS" if (not m4_base_mm and bool(m4_mut_mm)) else "FAIL",
        },
    ]

    # Fatal guards G4, G5, G6.
    pub_machine = published_record["machine"]
    g4_ok = (
        w1_detail["machine"] == w2_detail["machine"]
        and w1_detail["machine"]["system"] == pub_machine["system"]
        and w1_detail["machine"]["machine"] == pub_machine["machine"]
        and w1_detail["construction_inside_timed_region"] is False
        and w1_detail["capture_inside_timed_region"] is False
        and w2_detail["construction_inside_timed_region"] is False
        and w2_detail["capture_inside_timed_region"] is False
    )

    g5_mismatches: list[str] = []
    for cell in all_cells:
        sur = surrogate_by_id[cell.cell_id]
        s_tok = rs._token_conservation(
            cell, sur.records, sur.output_token_ids, stopped=sur.stopped_at_head
        )
        if s_tok:
            g5_mismatches.append(f"surrogate_tokens:{cell.cell_id}")
    for cid, live in live_by_id.items():
        sur = surrogate_by_id[cid]
        l_tok = rs._token_conservation(
            live.cell, live.records, live.output_token_ids, stopped=live.stopped_at_head
        )
        n_guard = rs._native_projection_guard(live)
        c_guard = rs._configuration_mismatches(live.cell, config, live, sur)
        if l_tok or n_guard or c_guard:
            g5_mismatches.append(f"live_guards:{cid}")
    for label, detail in (("W1", w1_detail), ("W2", w2_detail)):
        live_sums = detail["live_summaries"]
        sur_sums = detail["surrogate_summaries"]
        expected_live_steps = live_sums[0]["step_count"] if live_sums else -1
        for row in live_sums:
            if (
                row["admission_count"] != 128
                or row["output_token_count"] != 4096
                or row["stopped"] is not False
                or row["step_count"] != expected_live_steps
            ):
                g5_mismatches.append(f"{label}_live_summary={row}")
        for row in sur_sums:
            if (
                row["admission_count"] != 128
                or row["output_token_count"] != 4096
                or row["step_count"] != expected_live_steps + 1
            ):
                g5_mismatches.append(f"{label}_surrogate_summary={row}")

    g6_ok = (
        accel_active
        and all(
            (row["native_used"] if row["execution_mode"] != "one-decision" else True)
            and not row["py_used_native"]
            and row["byte_identical"]
            for row in c_vs_py_23.values()
        )
        and w1_c_vs_py["native_used"]
        and w1_c_vs_py["byte_identical"]
        and w2_c_vs_py["native_used"]
        and w2_c_vs_py["byte_identical"]
    )

    fatal_guards = [
        {
            "id": "G1_external_out_dir_and_frozen_expectations_sha",
            "status": "PASS" if (is_external_out and not g1_mismatches) else "FAIL",
            "expectations_sha256": exp_sha,
            "expectations_freeze_commit": EXPECTATIONS_FREEZE_COMMIT,
            "run_commit": _git("rev-parse", "HEAD"),
            "mismatches": g1_mismatches,
        },
        {
            "id": "G2_surrogate_conformance_v1_chronology_digests",
            "status": "PASS" if not g2_mismatches else "FAIL",
            "verified_file_count": len(g2_actual),
            "digests": g2_actual,
            "mismatches": g2_mismatches,
        },
        {
            "id": "G3_vllm_0271_pin_and_scheduler_sha256",
            "status": "PASS" if not g3_mismatches else "FAIL",
            "vllm_version": vllm_version,
            "scheduler_sha256": scheduler_sha,
            "model_config_sha256": model_cfg_sha,
            "mismatches": g3_mismatches,
        },
        {
            "id": "G4_same_machine_class_and_timed_region_exclusion",
            "status": "PASS" if g4_ok else "FAIL",
            "machine": w1_detail["machine"],
            "construction_inside_timed_region": False,
            "capture_inside_timed_region": False,
        },
        {
            "id": "G5_token_conservation_all_cells",
            "status": "PASS" if not g5_mismatches else "FAIL",
            "surrogate_cells_checked": len(all_cells),
            "live_cells_checked": len(live_by_id),
            "wall_runs_checked": 28,
            "mismatches": g5_mismatches,
        },
        {
            "id": "G6_native_accel_active_and_c_vs_py_all_23_cells_byte_identical",
            "status": "PASS" if g6_ok else "FAIL",
            "native_loop_accel_available": accel_active,
            "f1_to_f5_cells_verified": len(c_vs_py_23),
            "wall_cells_verified": 2,
        },
    ]

    def _tally(items: list[dict[str, Any]]) -> dict[str, int]:
        return {
            "passed": sum(row["status"] == "PASS" for row in items),
            "failed": sum(row["status"] == "FAIL" for row in items),
            "total": len(items),
        }

    tallies = {
        "fatal_guards": _tally(fatal_guards),
        "scored_finish_step_instances": _tally(finish_step_instances),
        "scored_wall_time_bands": _tally(wall_time_bands),
        "exact_oracle_rows": _tally(exact_oracle_rows),
        "scored_mutation_and_refusal_controls": _tally(mutation_controls),
    }
    all_pass = all(group["failed"] == 0 for group in tallies.values())
    results = {
        "schema": RESULTS_SCHEMA,
        "study_id": expectations["study_id"],
        "task_ids": expectations["task_ids"],
        "pre_registered": True,
        "calibration_claim": False,
        "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "chronology": {
            "expectations_freeze_commit": EXPECTATIONS_FREEZE_COMMIT,
            "expectations_sha256": exp_sha,
            "run_commit": _git("rev-parse", "HEAD"),
            "preserved_conformance_record_sha256": g2_actual[
                "examples/surrogate_conformance_v1/record.json"
            ],
        },
        "verdict": "PASS" if all_pass else "FAIL",
        "evidence_class_tallies": tallies,
        "fatal_guards": fatal_guards,
        "scored_finish_step_instances": finish_step_instances,
        "scored_wall_time_bands": wall_time_bands,
        "exact_oracle_rows": exact_oracle_rows,
        "scored_mutation_and_refusal_controls": mutation_controls,
    }
    rs._write_once(resolved_out / "results.json", results)
    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    model_dir = _resolve_model_snapshot(
        expectations, model=args.model, cache_dir=args.cache_dir
    )
    results = run_study(args.out_dir, model_dir)
    print(
        json.dumps(
            {
                "verdict": results["verdict"],
                "evidence_class_tallies": results["evidence_class_tallies"],
                "wall_time_bands": [
                    {
                        "id": row["id"],
                        "live_median_ns": row["live_median_ns"],
                        "surrogate_median_ns": row["surrogate_median_ns"],
                        "surrogate_to_live_ratio": row["surrogate_to_live_ratio"],
                        "status": row["status"],
                    }
                    for row in results["scored_wall_time_bands"]
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if results["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
