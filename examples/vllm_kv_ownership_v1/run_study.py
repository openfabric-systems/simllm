"""Execute and score the pre-registered VLLM-44 and VLLM-47 study (`vllm_kv_ownership_v1`)."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
EXPECTED_FREEZE_COMMIT = "29891c6061ba05ec86d5046ab2e4ca7c0159b535"
EXPECTED_FREEZE_SHA256 = (
    "09b1c628654b8a06f77a8cf2fad1df08aeb83dfa4a4e8077f09a9365463a9010"
)
EXPECTED_VLLM_VERSION = "0.27.1"
EXPECTED_SCHEDULER_SHA256 = (
    "c67bda2886b52865ddafabaae7d797c359e930752f374421a33e537d94a5f45a"
)
BLOCK_TOKENS = 16


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--worker-cell",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--worker-arm",
        choices=("disabled", "v1", "v2"),
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--worker-max-tokens-cap",
        type=int,
        default=80,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def _run_worker_cell(
    model_path: Path,
    output_dir: Path,
    cell_id: str,
    arm: str,
    *,
    max_tokens_cap: int = 80,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    sidecar_path = output_dir / f"oracle_{arm}.jsonl"
    steps_path = output_dir / f"steps_{arm}.jsonl"

    env_updates = {
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "SIMLLM_VLLM_MODE": "virtual",
        "SIMLLM_VLLM_WORKER_MODE": "skeleton",
        "TOKENIZERS_PARALLELISM": "false",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_CACHE_ROOT": str(output_dir / f"vllm-cache-{arm}"),
        "VLLM_DISABLE_REQUEST_ID_RANDOMIZATION": "1",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_LOGGING_LEVEL": "ERROR",
        "VLLM_TARGET_DEVICE": "cpu",
        "VLLM_USE_V1": "1",
        "VLLM_USE_V2_MODEL_RUNNER": "0",
    }
    if arm == "disabled":
        env_updates.update(
            {
                "SIMLLM_VLLM_ORACLE_CAPTURE": "",
                "SIMLLM_VLLM_ORACLE_KV_DETAIL": "",
                "SIMLLM_VLLM_ORACLE_LOG": "",
                "SIMLLM_VLLM_ORACLE_SCOPE": "",
                "VLLM_PLUGINS": "",
            }
        )
    elif arm == "v1":
        env_updates.update(
            {
                "SIMLLM_VLLM_ORACLE_CAPTURE": "1",
                "SIMLLM_VLLM_ORACLE_KV_DETAIL": "v1",
                "SIMLLM_VLLM_ORACLE_LOG": str(sidecar_path),
                "SIMLLM_VLLM_ORACLE_SCOPE": "kv",
                "VLLM_PLUGINS": "simllm_oracle",
            }
        )
    else:
        env_updates.update(
            {
                "SIMLLM_VLLM_ORACLE_CAPTURE": "1",
                "SIMLLM_VLLM_ORACLE_KV_DETAIL": "v2",
                "SIMLLM_VLLM_ORACLE_LOG": str(sidecar_path),
                "SIMLLM_VLLM_ORACLE_SCOPE": "kv",
                "VLLM_PLUGINS": "simllm_oracle",
            }
        )
    os.environ.update(env_updates)

    import torch
    import vllm.platforms
    from vllm.platforms.cpu import CpuPlatform

    vllm.platforms._current_platform = CpuPlatform()
    from vllm.v1.executor import uniproc_executor

    uniproc_executor.get_ip = lambda: "127.0.0.1"
    uniproc_executor.get_open_port = lambda: 29_517
    from vllm import LLM, SamplingParams
    from vllm.v1.core.sched import scheduler as sched_mod

    from simllm.adapters.vllm import (
        SimExecutorConfig,
        VllmKvGeometry,
        configure,
        latest_worker,
        mark_oracle_capture_start,
        read_vllm_kv_sidecar,
        reset_configuration,
        vllm_kv_projection_to_json,
    )

    scheduler_file = Path(inspect.getsourcefile(sched_mod) or "")
    scheduler_sha = _lf_sha256(scheduler_file)
    vllm_ver = importlib.metadata.version("vllm")
    cuda_before = int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0

    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    cell_cfg = next(c for c in expectations["cells"] if c["cell_id"] == cell_id)
    num_gpu_blocks = int(cell_cfg["num_gpu_blocks_override"])
    regime = str(cell_cfg["workload_regime"])

    reset_configuration()
    configure(
        config=SimExecutorConfig(
            mode="virtual",
            token_id=512,
            step_records_path=str(steps_path),
            emit_sampled_request_ids=True,
        )
    )

    emitted_tokens: dict[str, list[int]] = {}
    live_final_pool: dict[str, int] = {}
    projection_json: dict[str, Any] | None = None
    llm = None
    try:
        llm = LLM(
            model=str(model_path),
            worker_cls="simllm.adapters.vllm.SimWorker",
            enforce_eager=True,
            max_model_len=max_tokens_cap,
            max_num_seqs=4,
            max_num_batched_tokens=max_tokens_cap,
            num_gpu_blocks_override=num_gpu_blocks,
            block_size=BLOCK_TOKENS,
            disable_log_stats=True,
            enable_chunked_prefill=False,
            enable_prefix_caching=True,
            async_scheduling=False,
        )
        worker = latest_worker()
        if worker is None:
            raise RuntimeError("SimWorker was not constructed")

        def add_req(req_id: str, prompt_ids: list[int], max_tokens: int) -> None:
            assigned = llm.llm_engine.add_request(
                req_id,
                {"prompt_token_ids": prompt_ids},
                SamplingParams(
                    temperature=0.0,
                    max_tokens=max_tokens,
                    min_tokens=max_tokens,
                    ignore_eos=True,
                    detokenize=False,
                ),
            )
            if assigned != req_id:
                raise RuntimeError(f"request_id mutated: {assigned!r} != {req_id!r}")

        def drain() -> None:
            while llm.llm_engine.has_unfinished_requests():
                outputs = llm.llm_engine.step()
                for out in outputs:
                    if out.finished:
                        emitted_tokens[out.request_id] = list(
                            out.outputs[0].token_ids
                        )

        def step_once() -> None:
            outputs = llm.llm_engine.step()
            for out in outputs:
                if out.finished:
                    emitted_tokens[out.request_id] = list(out.outputs[0].token_ids)

        shared_prefix = list(range(100, 132))
        if regime == "exclusive_prefix":
            req_ids = ("ex-r0",)
            if arm != "disabled":
                mark_oracle_capture_start(req_ids)
            add_req("ex-r0", shared_prefix + [200, 201, 202, 203], 2)
            drain()
        elif regime == "shared_live_prefix":
            req_ids = ("sh-r0", "sh-r1")
            if arm != "disabled":
                mark_oracle_capture_start(req_ids)
            add_req("sh-r0", shared_prefix + [200, 201, 202, 203], 4)
            step_once()
            add_req("sh-r1", shared_prefix + [300, 301, 302, 303], 2)
            drain()
        elif regime == "released_cached_prefix":
            req_ids = ("rc-r0", "rc-r1", "rc-r2")
            if arm != "disabled":
                mark_oracle_capture_start(req_ids)
            add_req("rc-r0", shared_prefix + [200, 201, 202, 203], 2)
            drain()
            add_req("rc-r1", shared_prefix + [300, 301, 302, 303], 2)
            drain()
            add_req("rc-r2", list(range(500, 564)), 1)
            drain()
        elif regime == "pressure_preemption":
            req_ids = ("pr-r0", "pr-r1", "pr-r2")
            if arm != "disabled":
                mark_oracle_capture_start(req_ids)
            add_req("pr-r0", list(range(400, 428)), 7)
            add_req("pr-r1", list(range(600, 628)), 7)
            add_req("pr-r2", list(range(800, 828)), 7)
            drain()
        else:
            raise ValueError(f"unknown regime {regime!r}")

        # Inspect final live BlockPool directly inside engine_core.
        scheduler_obj = llm.llm_engine.engine_core.engine_core.scheduler
        manager_obj = scheduler_obj.kv_cache_manager
        pool_obj = manager_obj.block_pool
        live_cnt = 0
        reclaimable_cnt = 0
        free_unhashed_cnt = 0
        for blk in pool_obj.blocks:
            if getattr(blk, "is_null", False):
                continue
            has_hash = blk.block_hash is not None or bool(
                pool_obj.cached_block_hashes_by_block.get(int(blk.block_id))
            )
            if int(blk.ref_cnt) > 0:
                live_cnt += 1
            elif pool_obj.enable_caching and has_hash:
                reclaimable_cnt += 1
            else:
                free_unhashed_cnt += 1
        live_final_pool = {
            "free_unhashed_blocks": free_unhashed_cnt,
            "live_blocks": live_cnt,
            "manager_class": type(manager_obj).__name__,
            "pool_class": type(pool_obj).__name__,
            "reclaimable_cached_blocks": reclaimable_cnt,
            "usable_blocks": live_cnt + reclaimable_cnt + free_unhashed_cnt,
        }

        if arm != "disabled":
            dtype_bytes = int(worker.dims.kv_dtype_bytes)
            geometry = VllmKvGeometry(
                pool_id="vllm:kv:rank0",
                block_tokens=BLOCK_TOKENS,
                capacity_blocks=num_gpu_blocks,
                num_layers=worker.dims.num_layers,
                num_kv_heads=worker.dims.num_kv_heads,
                head_size=worker.dims.head_size,
                dtype=str(worker._answers.kv_cache_dtype()),
                dtype_bytes=dtype_bytes,
            )
            projection = read_vllm_kv_sidecar(sidecar_path, geometry)
            projection_json = vllm_kv_projection_to_json(projection)
            _write_json(output_dir / f"kv_projection_{arm}.json", projection_json)

        cuda_after = (
            int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
        )
    finally:
        if llm is not None:
            llm.llm_engine.engine_core.shutdown()
        reset_configuration()

    _write_json(
        output_dir / f"worker_summary_{arm}.json",
        {
            "arm": arm,
            "cell_id": cell_id,
            "cuda_bytes_after": cuda_after,
            "cuda_bytes_before": cuda_before,
            "emitted_tokens": emitted_tokens,
            "live_final_pool": live_final_pool,
            "scheduler_sha256": scheduler_sha,
            "steps_sha256": _lf_sha256(steps_path),
            "vllm_version": vllm_ver,
        },
    )
    return 0


def _spawn_cell(
    model_path: Path,
    cell_dir: Path,
    cell_id: str,
    arm: str,
    *,
    max_tokens_cap: int = 80,
) -> dict[str, Any]:
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    repo_str = str(REPOSITORY_ROOT)
    env["PYTHONPATH"] = (
        repo_str if not existing_pp else repo_str + os.pathsep + existing_pp
    )
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--model",
            str(model_path),
            "--output-dir",
            str(cell_dir),
            "--worker-cell",
            cell_id,
            "--worker-arm",
            arm,
            "--worker-max-tokens-cap",
            str(max_tokens_cap),
        ],
        check=True,
        cwd=str(REPOSITORY_ROOT),
        env=env,
    )
    return json.loads(
        (cell_dir / f"worker_summary_{arm}.json").read_text(encoding="utf-8")
    )


def _strip_pid(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        if item.get("kind") == "plugin-active":
            item.pop("process_id", None)
        cleaned.append(item)
    return cleaned


def _git_head() -> str:
    proc = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _is_ancestor(ancestor: str, descendant: str) -> bool:
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(REPOSITORY_ROOT),
            "merge-base",
            "--is-ancestor",
            ancestor,
            descendant,
        ],
        check=False,
    )
    return proc.returncode == 0


def _run_orchestrator(model_path: Path, output_dir: Path) -> int:
    from simllm.adapters.vllm import (
        ORACLE_KV_DETAIL_ENV,
        VLLM_KV_PROJECTION_SCHEMA,
        VLLM_KV_PROJECTION_SCHEMA_V2,
        VllmKvGeometry,
        normalize_vllm_kv_events,
        oracle_kv_detail,
        read_vllm_kv_sidecar,
    )
    from simllm.core import KvCacheAction, KvCacheWork, KvLifecycleLedger

    if not model_path.is_dir() or not (model_path / "config.json").is_file():
        raise SystemExit("--model must point to a local Granite model snapshot")
    resolved_out = output_dir.resolve()
    if resolved_out.is_relative_to(REPOSITORY_ROOT):
        raise SystemExit("--output-dir must lie outside the git checkout")
    resolved_out.mkdir(parents=True, exist_ok=False)

    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    expectations_sha = _lf_sha256(EXPECTATIONS_PATH)
    head_commit = _git_head()
    freeze_is_ancestor = _is_ancestor(EXPECTED_FREEZE_COMMIT, head_commit)

    cell_records: dict[str, dict[str, Any]] = {}
    for cell in expectations["cells"]:
        cell_id = str(cell["cell_id"])
        cell_dir = resolved_out / "cells" / cell_id
        summaries = {
            arm: _spawn_cell(model_path, cell_dir, cell_id, arm)
            for arm in ("disabled", "v1", "v2")
        }
        # Load v1 and v2 projections in parent process.
        num_gpu_blocks = int(cell["num_gpu_blocks_override"])
        v2_proj_json = json.loads(
            (cell_dir / "kv_projection_v2.json").read_text(encoding="utf-8")
        )
        pool_info = v2_proj_json["pool"]
        dtype_bytes = int(pool_info["bytes_per_token"]) // (2 * 24 * 8 * 64)
        geometry = VllmKvGeometry(
            pool_id=str(pool_info["pool_id"]),
            block_tokens=BLOCK_TOKENS,
            capacity_blocks=num_gpu_blocks,
            num_layers=24,
            num_kv_heads=8,
            head_size=64,
            dtype=str(pool_info["dtype"]),
            dtype_bytes=dtype_bytes,
        )
        proj_v1 = read_vllm_kv_sidecar(cell_dir / "oracle_v1.jsonl", geometry)
        proj_v2 = read_vllm_kv_sidecar(cell_dir / "oracle_v2.jsonl", geometry)

        ledger_full = KvLifecycleLedger([proj_v2.pool_spec])
        demands_full = ledger_full.consume(proj_v2.operations)
        ledger_usable = KvLifecycleLedger([proj_v2.usable_pool_spec])
        demands_usable = ledger_usable.consume(proj_v2.operations)
        acct_usable = ledger_usable.report().pool(geometry.pool_id)

        cell_records[cell_id] = {
            "acct_usable": acct_usable,
            "cell": cell,
            "cell_dir": cell_dir,
            "demands_full": demands_full,
            "demands_usable": demands_usable,
            "geometry": geometry,
            "ledger_full": ledger_full,
            "ledger_usable": ledger_usable,
            "proj_v1": proj_v1,
            "proj_v2": proj_v2,
            "summaries": summaries,
        }

    # Repeat subprocess determinism check for G6 on pressure_preemption_b8.
    repeat_dir = resolved_out / "cells" / "pressure_preemption_b8_repeat"
    _spawn_cell(model_path, repeat_dir, "pressure_preemption_b8", "v2")
    orig_b8_dir = cell_records["pressure_preemption_b8"]["cell_dir"]
    orig_v2_rows = _strip_pid(
        [
            json.loads(line)
            for line in (orig_b8_dir / "oracle_v2.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
    )
    rep_v2_rows = _strip_pid(
        [
            json.loads(line)
            for line in (repeat_dir / "oracle_v2.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
    )
    repeat_proj_identical = (
        _lf_sha256(orig_b8_dir / "kv_projection_v2.json")
        == _lf_sha256(repeat_dir / "kv_projection_v2.json")
    )
    repeat_rows_identical = orig_v2_rows == rep_v2_rows

    # Evaluate Fatal Guards G1..G6.
    g1_ok = (
        expectations_sha == EXPECTED_FREEZE_SHA256
        and freeze_is_ancestor
        and all(
            rec["summaries"][arm]["vllm_version"] == EXPECTED_VLLM_VERSION
            and rec["summaries"][arm]["scheduler_sha256"] == EXPECTED_SCHEDULER_SHA256
            and rec["summaries"][arm]["cuda_bytes_before"] == 0
            and rec["summaries"][arm]["cuda_bytes_after"] == 0
            and rec["summaries"][arm]["live_final_pool"]["manager_class"]
            == "KVCacheManager"
            and rec["summaries"][arm]["live_final_pool"]["pool_class"] == "BlockPool"
            for rec in cell_records.values()
            for arm in ("disabled", "v1", "v2")
        )
    )

    g2_ok = True
    for rec in cell_records.values():
        s_dis = rec["summaries"]["disabled"]
        s_v1 = rec["summaries"]["v1"]
        s_v2 = rec["summaries"]["v2"]
        if not (
            s_dis["steps_sha256"] == s_v1["steps_sha256"] == s_v2["steps_sha256"]
            and s_dis["emitted_tokens"] == s_v1["emitted_tokens"] == s_v2["emitted_tokens"]
        ):
            g2_ok = False
        pv1 = rec["proj_v1"]
        if pv1.schema != VLLM_KV_PROJECTION_SCHEMA:
            g2_ok = False
        for _, work in pv1.operations:
            if (
                work.action is KvCacheAction.RESERVE
                or work.reference_count is not None
                or work.correlation_id is not None
            ):
                g2_ok = False

    g3_ok = True
    for rec in cell_records.values():
        pv2 = rec["proj_v2"]
        if pv2.schema != VLLM_KV_PROJECTION_SCHEMA_V2:
            g3_ok = False
        op_by_id = dict(pv2.operations)
        attempt_ids = [d.attempt_id for d in pv2.reserve_decisions]
        if len(attempt_ids) != len(set(attempt_ids)) or not attempt_ids:
            g3_ok = False
        seen_preempt_ops: set[str] = set()
        for dec in pv2.reserve_decisions:
            if not dec.correlation_id:
                g3_ok = False
            if dec.outcome == "admitted" and dec.new_blocks_needed > 0:
                if (
                    dec.reserve_operation_id not in op_by_id
                    or dec.allocate_operation_id not in op_by_id
                ):
                    g3_ok = False
                else:
                    res_w = op_by_id[dec.reserve_operation_id]
                    all_w = op_by_id[dec.allocate_operation_id]
                    if (
                        res_w.correlation_id != dec.correlation_id
                        or all_w.correlation_id != dec.correlation_id
                        or len(all_w.block_ids) != dec.new_blocks_needed
                    ):
                        g3_ok = False
                for ev_id in dec.evict_operation_ids:
                    if ev_id not in op_by_id or op_by_id[ev_id].correlation_id != dec.correlation_id:
                        g3_ok = False
            if dec.consequence == "preempted-running":
                if (
                    dec.preemption_operation_id is None
                    or dec.preemption_operation_id in seen_preempt_ops
                    or dec.preemption_operation_id not in op_by_id
                ):
                    g3_ok = False
                else:
                    seen_preempt_ops.add(dec.preemption_operation_id)
                    if op_by_id[dec.preemption_operation_id].correlation_id != dec.correlation_id:
                        g3_ok = False

    g4_ok = all(
        rec["acct_usable"].live_blocks == 0
        and rec["acct_usable"].reserved_blocks == 0
        and (
            rec["acct_usable"].live_blocks
            + rec["acct_usable"].reclaimable_blocks
            + rec["acct_usable"].free_blocks
            == rec["acct_usable"].capacity_blocks
        )
        for rec in cell_records.values()
    )

    g5_ok = all(
        rec["acct_usable"].read_bytes == 0
        and rec["acct_usable"].write_bytes == 0
        and all(work.byte_count == 0 for _, work in rec["proj_v2"].operations)
        for rec in cell_records.values()
    )

    g6_ok = repeat_proj_identical and repeat_rows_identical

    fatal_guards = [
        {"id": "G1", "name": "pinned_vllm_source_qualified", "passed": g1_ok},
        {"id": "G2", "name": "oracle_disabled_and_v1_byte_identity", "passed": g2_ok},
        {"id": "G3", "name": "total_one_to_one_reserve_decision_join", "passed": g3_ok},
        {
            "id": "G4",
            "name": "kv_lifecycle_ledger_consumes_all_v2_projections",
            "passed": g4_ok,
        },
        {"id": "G5", "name": "metadata_only_zero_service_bytes", "passed": g5_ok},
        {"id": "G6", "name": "repeat_run_byte_determinism", "passed": g6_ok},
    ]

    # Behavioral instances B1..B10.
    behavioral_results: list[dict[str, Any]] = []

    # B1: exclusive_prefix_b8
    ex_acct = cell_records["exclusive_prefix_b8"]["acct_usable"]
    b1_obs = {
        "allocated_blocks": ex_acct.allocated_blocks,
        "freed_blocks": ex_acct.freed_blocks,
        "reclaimable_blocks": ex_acct.reclaimable_blocks,
        "retained_blocks": ex_acct.retained_blocks,
        "touched_blocks": ex_acct.touched_blocks,
    }
    b1_exp = expectations["behavioral_families"][0]["instances"][0]["expected"]
    behavioral_results.append(
        {"cell_id": "exclusive_prefix_b8", "expected": b1_exp, "id": "B1", "observed": b1_obs, "passed": b1_obs == b1_exp}
    )

    # B2: shared_live_prefix_b8 RETAIN
    sh_rec = cell_records["shared_live_prefix_b8"]
    sh_acct = sh_rec["acct_usable"]
    retain_ops = [
        w for _, w in sh_rec["proj_v2"].operations if w.action is KvCacheAction.RETAIN
    ]
    b2_obs = {
        "retain_reference_count": retain_ops[0].reference_count if retain_ops else None,
        "retained_blocks": sh_acct.retained_blocks,
        "touched_blocks": sh_acct.touched_blocks,
    }
    b2_exp = expectations["behavioral_families"][0]["instances"][1]["expected"]
    behavioral_results.append(
        {"cell_id": "shared_live_prefix_b8", "expected": b2_exp, "id": "B2", "observed": b2_obs, "passed": b2_obs == b2_exp}
    )

    # B3: shared_live_prefix_b8 partial release (ref 2 -> 1 on sh-r1, ref 1 -> 0 on sh-r0)
    sh_r1_shared_rel = [
        w
        for _, w in sh_rec["proj_v2"].operations
        if w.action is KvCacheAction.RELEASE
        and w.request_id == "sh-r1"
        and len(w.block_ids) == 2
    ]
    sh_r0_shared_rel = [
        w
        for _, w in sh_rec["proj_v2"].operations
        if w.action is KvCacheAction.RELEASE
        and w.request_id == "sh-r0"
        and len(w.block_ids) == 2
    ]
    b3_obs = {
        "first_finisher_shared_release_ref_count": (
            sh_r1_shared_rel[0].reference_count if sh_r1_shared_rel else None
        ),
        "freed_blocks": sh_acct.freed_blocks,
        "reclaimable_blocks": sh_acct.reclaimable_blocks,
        "second_finisher_shared_release_ref_count": (
            sh_r0_shared_rel[0].reference_count if sh_r0_shared_rel else None
        ),
    }
    b3_exp = expectations["behavioral_families"][0]["instances"][2]["expected"]
    behavioral_results.append(
        {"cell_id": "shared_live_prefix_b8", "expected": b3_exp, "id": "B3", "observed": b3_obs, "passed": b3_obs == b3_exp}
    )

    # B4: released_cached_prefix_b8 TOUCH on rc-r1
    rc8_rec = cell_records["released_cached_prefix_b8"]
    rc1_touches = [
        w
        for _, w in rc8_rec["proj_v2"].operations
        if w.action is KvCacheAction.TOUCH and w.request_id == "rc-r1"
    ]
    rc1_retains = [
        w
        for _, w in rc8_rec["proj_v2"].operations
        if w.action is KvCacheAction.RETAIN and w.request_id == "rc-r1"
    ]
    b4_obs = {
        "rc_r1_retained_blocks": sum(len(w.block_ids) for w in rc1_retains),
        "rc_r1_touch_reference_count": (
            rc1_touches[0].reference_count if rc1_touches else None
        ),
        "rc_r1_touched_blocks": sum(len(w.block_ids) for w in rc1_touches),
    }
    b4_exp = expectations["behavioral_families"][0]["instances"][3]["expected"]
    behavioral_results.append(
        {"cell_id": "released_cached_prefix_b8", "expected": b4_exp, "id": "B4", "observed": b4_obs, "passed": b4_obs == b4_exp}
    )

    # B5: released_cached_prefix_b8 zero eviction
    rc8_acct = rc8_rec["acct_usable"]
    b5_obs = {
        "evicted_blocks": rc8_acct.evicted_blocks,
        "reclaimable_blocks": rc8_acct.reclaimable_blocks,
    }
    b5_exp = expectations["behavioral_families"][1]["instances"][0]["expected"]
    behavioral_results.append(
        {"cell_id": "released_cached_prefix_b8", "expected": b5_exp, "id": "B5", "observed": b5_obs, "passed": b5_obs == b5_exp}
    )

    # B6: released_cached_prefix_b6 capacity eviction
    rc6_acct = cell_records["released_cached_prefix_b6"]["acct_usable"]
    b6_obs = {
        "evicted_blocks": rc6_acct.evicted_blocks,
        "eviction_cause": (
            rc6_acct.eviction_causes[0][0] if rc6_acct.eviction_causes else None
        ),
        "reclaimable_blocks": rc6_acct.reclaimable_blocks,
    }
    b6_exp = expectations["behavioral_families"][1]["instances"][1]["expected"]
    behavioral_results.append(
        {"cell_id": "released_cached_prefix_b6", "expected": b6_exp, "id": "B6", "observed": b6_obs, "passed": b6_obs == b6_exp}
    )

    # B7: pressure_preemption_b10 zero refusal
    pr10_rec = cell_records["pressure_preemption_b10"]
    pr10_acct = pr10_rec["acct_usable"]
    pr10_decs = pr10_rec["proj_v2"].reserve_decisions
    b7_obs = {
        "preemption_count": sum(
            1 for d in pr10_decs if d.consequence == "preempted-running"
        ),
        "recomputed_tokens": pr10_acct.recomputed_tokens,
        "refused_attempt_count": sum(1 for d in pr10_decs if d.outcome == "refused"),
    }
    b7_exp = expectations["behavioral_families"][2]["instances"][0]["expected"]
    behavioral_results.append(
        {"cell_id": "pressure_preemption_b10", "expected": b7_exp, "id": "B7", "observed": b7_obs, "passed": b7_obs == b7_exp}
    )

    # B8: pressure_preemption_b8 decode refusal, preemption, and retry eviction
    pr8_rec = cell_records["pressure_preemption_b8"]
    pr8_decs = pr8_rec["proj_v2"].reserve_decisions
    pr8_by_id = {d.attempt_id: d for d in pr8_decs}
    preempt_decs = [d for d in pr8_decs if d.consequence == "preempted-running"]
    retry_dec = (
        pr8_by_id.get(preempt_decs[0].retry_attempt_id)
        if preempt_decs and preempt_decs[0].retry_attempt_id is not None
        else None
    )
    b8_obs = {
        "preempted_request_id": (
            preempt_decs[0].preempted_request_id if preempt_decs else None
        ),
        "preempted_running_refusals": len(preempt_decs),
        "retry_attempt_index": retry_dec.attempt_index if retry_dec else None,
        "retry_induced_evictions": (
            len(retry_dec.evict_operation_ids) if retry_dec else None
        ),
        "retry_outcome": retry_dec.outcome if retry_dec else None,
    }
    b8_exp = expectations["behavioral_families"][2]["instances"][1]["expected"]
    behavioral_results.append(
        {"cell_id": "pressure_preemption_b8", "expected": b8_exp, "id": "B8", "observed": b8_obs, "passed": b8_obs == b8_exp}
    )

    # B9: pressure_preemption_b8 waiting deferral and prefix recovery on resume
    deferred_decs = [d for d in pr8_decs if d.consequence == "deferred-waiting"]
    resumed_touches = [
        w
        for _, w in pr8_rec["proj_v2"].operations
        if w.action is KvCacheAction.TOUCH and w.request_id == "pr-r2"
    ]
    completed_cnt = len(pr8_rec["summaries"]["v2"]["emitted_tokens"])
    b9_exp = expectations["behavioral_families"][2]["instances"][2]["expected"]
    b9_obs = {
        "completed_requests": completed_cnt,
        "deferred_waiting_refusals": len(deferred_decs),
        "resumed_prefix_touched_blocks": sum(len(w.block_ids) for w in resumed_touches),
    }
    b9_pass = (
        completed_cnt == b9_exp["completed_requests"]
        and len(deferred_decs) >= b9_exp["deferred_waiting_refusals_min"]
        and b9_obs["resumed_prefix_touched_blocks"]
        >= b9_exp["resumed_prefix_touched_blocks_min"]
    )
    behavioral_results.append(
        {"cell_id": "pressure_preemption_b8", "expected": b9_exp, "id": "B9", "observed": b9_obs, "passed": b9_pass}
    )

    # B10: transactional clone refusal at pre-preemption state of pressure_preemption_b8
    step_ledger = KvLifecycleLedger([pr8_rec["proj_v2"].usable_pool_spec])
    target_preempt_dec = preempt_decs[0]
    pre_release_cutoff = set(target_preempt_dec.preemption_release_operation_ids)
    clone_refusal_raised = False
    parent_state_unchanged = False
    for op_id, work in pr8_rec["proj_v2"].operations:
        if op_id in pre_release_cutoff:
            before_acct = step_ledger.report().pool(pr8_rec["geometry"].pool_id)
            candidate_clone = step_ledger.clone()
            try:
                candidate_clone.observe(
                    KvCacheWork(
                        action=KvCacheAction.RESERVE,
                        pool_id=pr8_rec["geometry"].pool_id,
                        request_id=target_preempt_dec.request_id,
                        token_start=0,
                        token_end=target_preempt_dec.required_blocks * BLOCK_TOKENS,
                        correlation_id=target_preempt_dec.correlation_id,
                    ),
                    operation_id="refused-reserve-check",
                )
            except ValueError:
                clone_refusal_raised = True
            after_acct = step_ledger.report().pool(pr8_rec["geometry"].pool_id)
            parent_state_unchanged = before_acct == after_acct
            break
        step_ledger.observe(work, operation_id=op_id)
    b10_exp = expectations["behavioral_families"][3]["instances"][0]["expected"]
    b10_obs = {
        "clone_refusal_raised": clone_refusal_raised,
        "parent_state_unchanged": parent_state_unchanged,
    }
    behavioral_results.append(
        {"cell_id": "pressure_preemption_b8", "expected": b10_exp, "id": "B10", "observed": b10_obs, "passed": b10_obs == b10_exp}
    )

    # Exact-oracle rows E1..E12.
    exact_results: list[dict[str, Any]] = []
    for idx, cell in enumerate(expectations["cells"], start=1):
        cid = str(cell["cell_id"])
        rec = cell_records[cid]
        live_pool = rec["summaries"]["v2"]["live_final_pool"]
        acct = rec["acct_usable"]
        e_ok = (
            acct.live_blocks == live_pool["live_blocks"]
            and acct.reclaimable_blocks == live_pool["reclaimable_cached_blocks"]
            and acct.free_blocks == live_pool["free_unhashed_blocks"]
        )
        exact_results.append(
            {
                "cell_id": cid,
                "check": "zero_refcount_and_final_cached_block_disagreement_against_live_block_pool",
                "id": f"E{idx}",
                "ledger_final": {
                    "free_blocks": acct.free_blocks,
                    "live_blocks": acct.live_blocks,
                    "reclaimable_blocks": acct.reclaimable_blocks,
                },
                "live_block_pool_final": {
                    "free_unhashed_blocks": live_pool["free_unhashed_blocks"],
                    "live_blocks": live_pool["live_blocks"],
                    "reclaimable_cached_blocks": live_pool["reclaimable_cached_blocks"],
                },
                "passed": e_ok,
            }
        )

    for idx, cell in enumerate(expectations["cells"], start=7):
        cid = str(cell["cell_id"])
        rec = cell_records[cid]
        pv1 = rec["proj_v1"]
        s_dis = rec["summaries"]["disabled"]
        s_v1 = rec["summaries"]["v1"]
        s_v2 = rec["summaries"]["v2"]
        v1_ok = (
            pv1.schema == VLLM_KV_PROJECTION_SCHEMA
            and s_dis["steps_sha256"] == s_v1["steps_sha256"] == s_v2["steps_sha256"]
            and s_dis["emitted_tokens"] == s_v1["emitted_tokens"] == s_v2["emitted_tokens"]
            and all(
                op_id.startswith("vllm-kv-")
                and work.reference_count is None
                and work.correlation_id is None
                for op_id, work in pv1.operations
            )
        )
        exact_results.append(
            {
                "cell_id": cid,
                "check": "v1_projection_and_disabled_step_records_exact_agreement",
                "id": f"E{idx}",
                "passed": v1_ok,
                "v1_operation_count": len(pv1.operations),
            }
        )

    # Refusal controls R1..R6.
    refusal_results: list[dict[str, Any]] = []

    # R1: invalid SIMLLM_VLLM_ORACLE_KV_DETAIL
    r1_ok = False
    try:
        oracle_kv_detail({ORACLE_KV_DETAIL_ENV: "v3"})
    except ValueError:
        r1_ok = True
    refusal_results.append({"id": "R1", "name": "invalid_kv_detail_env_rejected", "passed": r1_ok})

    # Load real v2 sidecar rows from shared_live_prefix_b8 and pressure_preemption_b8 for R2..R5.
    sh_v2_rows = [
        json.loads(line)
        for line in (sh_rec["cell_dir"] / "oracle_v2.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    pr8_v2_rows = [
        json.loads(line)
        for line in (pr8_rec["cell_dir"] / "oracle_v2.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    # R2: corrupted pool-touch ref transition
    r2_rows = [dict(r) for r in sh_v2_rows]
    touch_idx = next(i for i, r in enumerate(r2_rows) if r["kind"] == "pool-touch")
    r2_rows[touch_idx] = {**r2_rows[touch_idx], "ref_counts_after": [5, 5]}
    r2_ok = False
    try:
        normalize_vllm_kv_events(r2_rows, sh_rec["geometry"])
    except ValueError:
        r2_ok = True
    refusal_results.append(
        {"id": "R2", "name": "inconsistent_touch_retain_refcount_transition_rejected", "passed": r2_ok}
    )

    # R3: preemption citing an admitted trigger_attempt_id
    r3_rows = [dict(r) for r in pr8_v2_rows]
    preempt_idx = next(i for i, r in enumerate(r3_rows) if r["kind"] == "preemption")
    admitted_att_id = next(
        r["attempt_id"] for r in r3_rows if r["kind"] == "reserve-outcome" and r["outcome"] == "admitted"
    )
    r3_rows[preempt_idx] = {**r3_rows[preempt_idx], "trigger_attempt_id": admitted_att_id}
    r3_ok = False
    try:
        normalize_vllm_kv_events(r3_rows, pr8_rec["geometry"])
    except ValueError:
        r3_ok = True
    refusal_results.append(
        {"id": "R3", "name": "unmatched_or_admitted_preemption_trigger_attempt_rejected", "passed": r3_ok}
    )

    # R4: duplicate attempt_id / decreasing epoch
    r4_rows = [dict(r) for r in sh_v2_rows]
    att_indices = [i for i, r in enumerate(r4_rows) if r["kind"] == "reserve-attempt"]
    r4_rows[att_indices[1]] = {
        **r4_rows[att_indices[1]],
        "attempt_id": r4_rows[att_indices[0]]["attempt_id"],
    }
    r4_ok = False
    try:
        normalize_vllm_kv_events(r4_rows, sh_rec["geometry"])
    except ValueError:
        r4_ok = True
    refusal_results.append(
        {"id": "R4", "name": "duplicate_attempt_id_or_decreasing_epoch_rejected", "passed": r4_ok}
    )

    # R5: admitted new_blocks_needed mismatch
    r5_rows = [dict(r) for r in sh_v2_rows]
    r5_rows[att_indices[0]] = {**r5_rows[att_indices[0]], "new_blocks_needed": 99}
    r5_ok = False
    try:
        normalize_vllm_kv_events(r5_rows, sh_rec["geometry"])
    except ValueError:
        r5_ok = True
    refusal_results.append(
        {"id": "R5", "name": "admitted_new_blocks_needed_count_mismatch_rejected", "passed": r5_ok}
    )

    # R6: legacy v1 forced-TOUCH / forced-FREE projection of shared_live_prefix_b8 rejected by KvLifecycleLedger
    r6_ok = False
    r6_error = ""
    try:
        KvLifecycleLedger([sh_rec["proj_v1"].pool_spec]).consume(
            sh_rec["proj_v1"].operations
        )
    except ValueError as exc:
        r6_ok = True
        r6_error = str(exc)
    refusal_results.append(
        {
            "error": r6_error,
            "id": "R6",
            "name": "legacy_v1_forced_touch_and_free_rejected_by_kv_lifecycle_ledger_on_shared_live_prefix",
            "passed": r6_ok,
        }
    )

    # Post-specified mechanism confirmation PS1 (kept strictly separate and never
    # summed into the 9/10 prospective denominator): run pressure_preemption_b8 at
    # max_num_batched_tokens=96 (>= 3 * 28 = 84) so all three requests prefill in
    # step 1, pr-r2 reaches 32 tokens and hashes its second block before preemption,
    # and pr-r1's retry induces 1 prefix-cache eviction.
    ps1_dir = resolved_out / "cells" / "postspec_pressure_preemption_b8_cap96"
    ps1_summary = _spawn_cell(
        model_path,
        ps1_dir,
        "pressure_preemption_b8",
        "v2",
        max_tokens_cap=96,
    )
    ps1_proj = read_vllm_kv_sidecar(
        ps1_dir / "oracle_v2.jsonl", pr8_rec["geometry"]
    )
    ps1_ledger = KvLifecycleLedger([ps1_proj.usable_pool_spec])
    ps1_ledger.consume(ps1_proj.operations)
    ps1_acct = ps1_ledger.report().pool(pr8_rec["geometry"].pool_id)
    ps1_by_id = {d.attempt_id: d for d in ps1_proj.reserve_decisions}
    ps1_preempt = [
        d for d in ps1_proj.reserve_decisions if d.consequence == "preempted-running"
    ]
    ps1_retry = (
        ps1_by_id.get(ps1_preempt[0].retry_attempt_id)
        if ps1_preempt and ps1_preempt[0].retry_attempt_id is not None
        else None
    )
    ps1_obs = {
        "ledger_matches_live_pool": (
            ps1_acct.reclaimable_blocks
            == ps1_summary["live_final_pool"]["reclaimable_cached_blocks"]
            and ps1_acct.free_blocks
            == ps1_summary["live_final_pool"]["free_unhashed_blocks"]
            and ps1_acct.live_blocks == 0
        ),
        "preempted_request_id": (
            ps1_preempt[0].preempted_request_id if ps1_preempt else None
        ),
        "recomputed_tokens": ps1_acct.recomputed_tokens,
        "retry_induced_evictions": (
            len(ps1_retry.evict_operation_ids) if ps1_retry else None
        ),
    }
    ps1_ok = (
        ps1_obs["ledger_matches_live_pool"]
        and ps1_obs["preempted_request_id"] == "pr-r2"
        and ps1_obs["recomputed_tokens"] == 32
        and ps1_obs["retry_induced_evictions"] == 1
    )
    post_specified_checks = [
        {
            "cell_id": "postspec_pressure_preemption_b8_cap96",
            "id": "PS1",
            "name": "simultaneous_prefill_batch96_hashes_second_block_and_induces_retry_eviction",
            "observed": ps1_obs,
            "passed": ps1_ok,
            "provenance": "post-specified",
        }
    ]

    fatal_passed = sum(1 for g in fatal_guards if g["passed"])
    beh_passed = sum(1 for b in behavioral_results if b["passed"])
    exact_passed = sum(1 for e in exact_results if e["passed"])
    ref_passed = sum(1 for r in refusal_results if r["passed"])
    post_passed = sum(1 for p in post_specified_checks if p["passed"])

    void = fatal_passed != len(fatal_guards)
    verdict = (
        "VOID"
        if void
        else (
            "PASS"
            if (
                beh_passed == len(behavioral_results)
                and exact_passed == len(exact_results)
                and ref_passed == len(refusal_results)
            )
            else (
                "NONVOID_WITH_HONEST_PRE_SPEC_MISS"
                if (
                    exact_passed == len(exact_results)
                    and ref_passed == len(refusal_results)
                    and post_passed == len(post_specified_checks)
                )
                else "FAIL"
            )
        )
    )

    results_payload = {
        "behavioral_results": behavioral_results,
        "calibration_claim": False,
        "chronology": {
            "expectations_freeze_commit": EXPECTED_FREEZE_COMMIT,
            "expectations_sha256": expectations_sha,
            "freeze_is_ancestor": freeze_is_ancestor,
            "run_commit": head_commit,
        },
        "evidence_classes": {
            "exact_oracles": {
                "passed": exact_passed,
                "total": len(exact_results),
            },
            "fatal_guards": {
                "passed": fatal_passed,
                "total": len(fatal_guards),
            },
            "post_specified_checks": {
                "passed": post_passed,
                "total": len(post_specified_checks),
            },
            "prospective_behavioral_instances": {
                "passed": beh_passed,
                "total": len(behavioral_results),
            },
            "refusal_controls": {
                "passed": ref_passed,
                "total": len(refusal_results),
            },
        },
        "exact_oracles": exact_results,
        "fatal_guards": fatal_guards,
        "post_specified_checks": post_specified_checks,
        "refusal_controls": refusal_results,
        "schema": "simllm-study-results-v1",
        "study_id": "vllm_kv_ownership_v1",
        "tasks": ["VLLM-44", "VLLM-47"],
        "verdict": verdict,
        "void": void,
    }
    _write_json(resolved_out / "results.json", results_payload)
    print(json.dumps(results_payload["evidence_classes"], indent=2, sort_keys=True))
    print("VERDICT:", verdict)
    return 0 if not void and exact_passed == len(exact_results) and ref_passed == len(refusal_results) else 1


def main() -> int:
    args = _parse_args()
    if args.worker_cell is not None:
        if args.worker_arm is None:
            raise SystemExit("--worker-arm required with --worker-cell")
        return _run_worker_cell(
            args.model,
            args.output_dir,
            args.worker_cell,
            args.worker_arm,
            max_tokens_cap=args.worker_max_tokens_cap,
        )
    return _run_orchestrator(args.model, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
