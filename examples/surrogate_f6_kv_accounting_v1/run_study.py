"""Execute and score the pre-registered DEPLOY-20 F6 pricing and KV accounting study."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
CONFORMANCE_DIR = REPOSITORY_ROOT / "examples" / "surrogate_conformance_v1"
CONFORMANCE_RUNNER_PATH = CONFORMANCE_DIR / "run_study.py"
CONFORMANCE_RECORD_PATH = CONFORMANCE_DIR / "record.json"

EXPECTED_FREEZE_COMMIT = "7518354a83289cf98abf96beac6071997b908550"
EXPECTED_FREEZE_SHA256 = (
    "a8e835a7089f7041e6ddebb7f5def5f2d02825779c101c628a46780bc3821e30"
)
FULL_KV_ALPHABET = frozenset(
    {
        "allocate",
        "bind-prefix",
        "evict",
        "free",
        "recompute",
        "release",
        "reserve",
        "retain",
        "touch",
        "write",
    }
)


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _load_conformance_runner():
    name = "simllm_deploy20_conformance_base_runner"
    spec = importlib.util.spec_from_file_location(name, CONFORMANCE_RUNNER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load {CONFORMANCE_RUNNER_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _resolve_model_snapshot(
    expectations: Mapping[str, Any],
    *,
    model: Path | None,
) -> Path:
    if model is not None:
        return model.resolve()
    oracle = expectations["oracle"]
    model_id = str(oracle["model_id"]).replace("/", "--")
    revision = str(oracle["model_revision"])
    hf_env = os.environ.get("HF_HOME", "")
    bases = []
    if hf_env:
        bases.append(Path(hf_env))
    bases.append(Path.home() / ".cache" / "huggingface")
    for base in bases:
        for candidate in (
            base / "hub" / f"models--{model_id}" / "snapshots" / revision,
            base / f"models--{model_id}" / "snapshots" / revision,
        ):
            if (candidate / "config.json").is_file():
                return candidate
    raise FileNotFoundError(
        f"local Granite snapshot {revision} not found; pass --model or set HF_HOME"
    )


def _run_worker_cell(
    model_path: Path,
    arm_dir: Path,
    cell_id: str,
    arm: str,
) -> int:
    arm_dir.mkdir(parents=True, exist_ok=True)
    raw_native_path = arm_dir / "raw_native_steps.jsonl"
    oracle_path = arm_dir / "oracle.jsonl"
    capture_oracle = arm != "disabled"

    env_updates = {
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "SIMLLM_CONFORMANCE_NATIVE_PROBE": str(raw_native_path),
        "SIMLLM_VLLM_MODE": "virtual",
        "SIMLLM_VLLM_ORACLE_CAPTURE": "1" if capture_oracle else "",
        "SIMLLM_VLLM_ORACLE_KV_DETAIL": arm if capture_oracle else "",
        "SIMLLM_VLLM_ORACLE_LOG": str(oracle_path) if capture_oracle else "",
        "SIMLLM_VLLM_ORACLE_SCOPE": "kv" if capture_oracle else "",
        "SIMLLM_VLLM_WORKER_MODE": "skeleton",
        "TOKENIZERS_PARALLELISM": "false",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_CACHE_ROOT": str(arm_dir / "vllm-cache"),
        "VLLM_DISABLE_REQUEST_ID_RANDOMIZATION": "1",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_LOGGING_LEVEL": "ERROR",
        "VLLM_PLUGINS": "",
        "VLLM_TARGET_DEVICE": "cpu",
        "VLLM_USE_V1": "1",
        "VLLM_USE_V2_MODEL_RUNNER": "0",
    }
    os.environ.update(env_updates)

    import torch

    rs = _load_conformance_runner()
    from simllm.adapters.vllm import (
        VllmKvGeometry,
        read_vllm_kv_sidecar,
        reset_configuration,
        vllm_kv_projection_to_json,
    )
    from simllm.core import step_record_to_json

    config = rs.load_config()
    cells_by_id = {c.cell_id: c for c in rs.frozen_cells(config)}
    cell = cells_by_id[cell_id]

    cuda_before = int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
    llm = None
    try:
        llm, worker, sampling_params, _, paired_path = rs._construct_live_engine(
            cell,
            config,
            model_path,
            arm_dir,
            capture=capture_oracle,
        )
        causal_tuple = rs._resolved_tuple(llm, cell)
        admission, outputs, stopped = rs._drive_live(
            llm, worker, sampling_params, cell
        )
        records = tuple(worker.step_records)
        final_time = int(worker.clock.now_ps)

        sched_obj = llm.llm_engine.engine_core.engine_core.scheduler
        mgr_obj = sched_obj.kv_cache_manager
        pool_obj = mgr_obj.block_pool
        live_cnt = 0
        reclaim_cnt = 0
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
                reclaim_cnt += 1
            else:
                free_unhashed_cnt += 1
        live_final_pool = {
            "free_unhashed_blocks": free_unhashed_cnt,
            "live_blocks": live_cnt,
            "manager_class": type(mgr_obj).__name__,
            "pool_class": type(pool_obj).__name__,
            "reclaimable_cached_blocks": reclaim_cnt,
            "usable_blocks": live_cnt + reclaim_cnt + free_unhashed_cnt,
        }
        cuda_after = (
            int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
        )
        llm.llm_engine.engine_core.shutdown()
        llm = None
        reset_configuration()
    finally:
        if llm is not None:
            llm.llm_engine.engine_core.shutdown()
        reset_configuration()

    from vllm.v1.core.sched import scheduler as sched_mod

    scheduler_sha = _lf_sha256(Path(sched_mod.__file__ or ""))
    vllm_ver = importlib.metadata.version("vllm")

    serialized_records = [step_record_to_json(rec) for rec in records]
    steps_bytes = b"".join(rs._canonical_bytes(item) for item in serialized_records)
    steps_sha = hashlib.sha256(steps_bytes).hexdigest()

    if capture_oracle:
        geometry = VllmKvGeometry(
            pool_id="conformance:kv",
            block_tokens=int(config["fixed_engine"]["scheduler_block_size"]),
            capacity_blocks=int(cell.engine["num_kv_blocks"]),
            num_layers=int(config["oracle"]["model_geometry"]["num_layers"]),
            num_kv_heads=int(config["oracle"]["model_geometry"]["num_kv_heads"]),
            head_size=int(config["oracle"]["model_geometry"]["head_size"]),
            dtype=str(config["fixed_engine"]["kv_dtype"]),
            dtype_bytes=int(config["oracle"]["model_geometry"]["dtype_bytes"]),
        )
        projection = read_vllm_kv_sidecar(oracle_path, geometry)
        _write_json(
            arm_dir / "kv_projection.json",
            vllm_kv_projection_to_json(projection),
        )

    _write_json(
        arm_dir / "worker_summary.json",
        {
            "admission_order": list(admission),
            "arm": arm,
            "causal_tuple": dict(causal_tuple),
            "cell_id": cell_id,
            "cuda_bytes_after": cuda_after,
            "cuda_bytes_before": cuda_before,
            "final_virtual_time_ps": final_time,
            "live_final_pool": live_final_pool,
            "output_token_ids": {k: list(v) for k, v in outputs.items()},
            "paired_native": list(rs._read_jsonl(paired_path)) if capture_oracle else [],
            "raw_native": list(rs._read_jsonl(raw_native_path)),
            "records": serialized_records,
            "scheduler_sha256": scheduler_sha,
            "steps_sha256": steps_sha,
            "stopped_at_head": stopped,
            "vllm_version": vllm_ver,
        },
    )
    return 0


def _spawn_worker_cell(
    model_path: Path,
    arm_dir: Path,
    cell_id: str,
    arm: str,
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
            str(arm_dir),
            "--worker-cell",
            cell_id,
            "--worker-arm",
            arm,
        ],
        check=True,
        cwd=str(REPOSITORY_ROOT),
        env=env,
    )
    return json.loads((arm_dir / "worker_summary.json").read_text(encoding="utf-8"))


def _strip_pid(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        if item.get("kind") == "plugin-active":
            item.pop("process_id", None)
        cleaned.append(item)
    return cleaned


def _git(*args: str) -> str:
    return subprocess.check_output(
        ("git", *args), cwd=REPOSITORY_ROOT, text=True
    ).strip()


def _price_with_arrival_bookkeeping(
    rs: Any,
    cell: Any,
    records: Sequence[Any],
    config: Mapping[str, Any],
) -> tuple[tuple[dict[str, Any], ...], dict[str, dict[str, Any]]]:
    from simllm.backends import DeviceRuntimeStepSink
    from simllm.core import VirtualClock, step_result_to_json

    bookkeeper = rs._bookkeeper(cell)
    clock = VirtualClock()
    sink = DeviceRuntimeStepSink(
        rs._pricing_config(config),
        bookkeeping=bookkeeper.snapshot(),
    )
    sink.bind_clock(clock)
    priced_steps: list[dict[str, Any]] = []
    first_token_at_by_req: dict[str, int] = {}
    first_token_queue_by_req: dict[str, int] = {}
    for record in records:
        if clock.now_ps < record.virtual_time_ps:
            clock.advance_to(record.virtual_time_ps)
        if clock.now_ps != record.virtual_time_ps:
            raise ValueError("arrival-anchored pricing clock passed a release timestamp")
        result = sink(record, None)
        for req_m in result.request_metrics:
            if req_m.token_index == 1:
                first_token_at_by_req[req_m.request_id] = req_m.completed_at_ps
                first_token_queue_by_req[req_m.request_id] = req_m.attribution.queue_ps
        priced_steps.append(step_result_to_json(result))
        clock.advance_to(max(clock.now_ps, result.completed_at_ps))
    metrics_by_req = {
        metric.request_id: {
            "first_token_at_ps": first_token_at_by_req[metric.request_id],
            "first_token_queue_ps": first_token_queue_by_req[metric.request_id],
            "last_token_at_ps": metric.completed_at_ps,
            "token_count": metric.token_index,
            "tpot_ps": None if metric.tpot_ps is None else str(metric.tpot_ps),
            "ttft_ps": metric.ttft_ps,
        }
        for metric in sorted(sink.latest_request_metrics, key=lambda m: m.request_id)
    }
    return tuple(priced_steps), metrics_by_req


def _pool_accounting_dict(acct: Any) -> dict[str, Any]:
    return {
        "allocated_blocks": acct.allocated_blocks,
        "capacity_blocks": acct.capacity_blocks,
        "evicted_blocks": acct.evicted_blocks,
        "eviction_causes": [list(pair) for pair in acct.eviction_causes],
        "free_blocks": acct.free_blocks,
        "freed_blocks": acct.freed_blocks,
        "live_blocks": acct.live_blocks,
        "peak_live_blocks": acct.peak_live_blocks,
        "prefix_hit_blocks": acct.prefix_hit_blocks,
        "prefix_hit_tokens": acct.prefix_hit_tokens,
        "read_bytes": acct.read_bytes,
        "reclaimable_blocks": acct.reclaimable_blocks,
        "recomputed_tokens": acct.recomputed_tokens,
        "released_references": acct.released_references,
        "reserved_blocks": acct.reserved_blocks,
        "retained_blocks": acct.retained_blocks,
        "touched_blocks": acct.touched_blocks,
        "write_bytes": acct.write_bytes,
    }


def _run_orchestrator(
    model_path: Path,
    output_dir: Path,
    *,
    allow_dirty: bool,
) -> int:
    from simllm.adapters.vllm import (
        ORACLE_KV_DETAIL_ENV,
        VLLM_KV_PROJECTION_SCHEMA,
        VLLM_KV_PROJECTION_SCHEMA_V2,
        VLLM_KV_PROJECTION_SCHEMA_V3,
        VllmKvGeometry,
        normalize_vllm_kv_events,
        oracle_kv_detail,
        read_vllm_kv_sidecar,
    )
    from simllm.core import (
        KvCacheAction,
        KvCacheWork,
        KvLifecycleLedger,
        KvPoolSpec,
        step_record_from_json,
        step_record_to_json,
    )
    from simllm.deploy import SurrogateServingLoop, native_loop_accel_available

    rs = _load_conformance_runner()
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    config = rs.load_config()
    published_record = json.loads(CONFORMANCE_RECORD_PATH.read_text(encoding="utf-8"))
    published_manifest = {
        row["path"]: row["sha256"] for row in published_record["evidence_manifest"]
    }

    resolved_out = output_dir.resolve()
    is_external_out = not resolved_out.is_relative_to(REPOSITORY_ROOT)
    if not is_external_out:
        raise ValueError("--output-dir must lie outside the git checkout")
    resolved_out.mkdir(parents=True, exist_ok=False)

    dirty_before = _git("status", "--porcelain", "--untracked-files=no")
    exp_sha = _lf_sha256(EXPECTATIONS_PATH)
    ancestor_rc = subprocess.run(
        ("git", "merge-base", "--is-ancestor", EXPECTED_FREEZE_COMMIT, "HEAD"),
        cwd=REPOSITORY_ROOT,
        check=False,
    ).returncode
    last_exp_commit = _git("log", "-1", "--format=%H", "--", str(EXPECTATIONS_PATH))

    # G2: preserved surrogate_conformance_v1 and byte-locked deploy files.
    g2_mismatches: list[str] = []
    for rel_path, expected_sha in expectations["preserved_chronology_sha256"].items():
        target = REPOSITORY_ROOT / rel_path
        actual_sha = _lf_sha256(target) if target.is_file() else "absent"
        if actual_sha != expected_sha:
            g2_mismatches.append(f"{rel_path}: {actual_sha} != {expected_sha}")

    # Verify all 23 frozen F1..F5 surrogate cells (C vs Python + 60 published digests).
    accel_available = native_loop_accel_available()
    all_cells = rs.frozen_cells(config)
    cells_by_id = {cell.cell_id: cell for cell in all_cells}
    surrogate_by_id: dict[str, Any] = {}
    e2_c_vs_py_failures = 0
    e2_digest_failures = 0
    for cell in all_cells:
        s_res = rs.run_surrogate_cell(
            cell,
            config,
            resolved_out / "surrogate" / cell.cell_id,
        )
        surrogate_by_id[cell.cell_id] = s_res
        if cell.execution_mode != "one-decision":
            loop_cfg = rs._surrogate_config(cell, config)
            reqs = rs._surrogate_requests(cell, config)
            pool = rs._pool_spec(cell, config, "conformance:kv")
            stamp = rs._pricing_stamp()
            pricer = rs._fixed_pricer(int(config["fixed_engine"]["pricing_step_ps"]))
            kv_dtype = str(config["fixed_engine"]["kv_dtype"])
            loop_py = SurrogateServingLoop(
                loop_cfg, reqs, pool, stamp, kv_dtype=kv_dtype
            )
            res_py = loop_py.run(step_sink=pricer, _use_native_accel=False)
            if accel_available:
                loop_c = SurrogateServingLoop(
                    loop_cfg, reqs, pool, stamp, kv_dtype=kv_dtype
                )
                res_c = loop_c.run(step_sink=pricer, _use_native_accel=True)
                if res_c != res_py or loop_c.free_block_ids != loop_py.free_block_ids:
                    e2_c_vs_py_failures += 1
        if cell.family in ("F1", "F2", "F3", "F5"):
            steps_b = b"".join(
                rs._canonical_bytes(step_record_to_json(rec)) for rec in s_res.records
            )
            kv_b = b"".join(
                rs._canonical_bytes(rs._kv_work_json(op)) for op in s_res.kv_operations
            )
            sum_b = rs._canonical_bytes(rs.surrogate_summary(s_res))
            if (
                hashlib.sha256(steps_b).hexdigest()
                != published_manifest[f"cells/{cell.cell_id}/surrogate/steps.jsonl"]
                or hashlib.sha256(kv_b).hexdigest()
                != published_manifest[
                    f"cells/{cell.cell_id}/surrogate/kv_operations.jsonl"
                ]
                or hashlib.sha256(sum_b).hexdigest()
                != published_manifest[f"cells/{cell.cell_id}/surrogate/summary.json"]
            ):
                e2_digest_failures += 1

    # Spawn live vLLM worker subprocesses across all 6 study cells x 4 arms.
    study_cell_ids = tuple(expectations["cells"])
    live_cells: dict[str, dict[str, Any]] = {}
    for cid in study_cell_ids:
        cell = cells_by_id[cid]
        geometry = VllmKvGeometry(
            pool_id="conformance:kv",
            block_tokens=int(config["fixed_engine"]["scheduler_block_size"]),
            capacity_blocks=int(cell.engine["num_kv_blocks"]),
            num_layers=int(config["oracle"]["model_geometry"]["num_layers"]),
            num_kv_heads=int(config["oracle"]["model_geometry"]["num_kv_heads"]),
            head_size=int(config["oracle"]["model_geometry"]["head_size"]),
            dtype=str(config["fixed_engine"]["kv_dtype"]),
            dtype_bytes=int(config["oracle"]["model_geometry"]["dtype_bytes"]),
        )
        summaries: dict[str, dict[str, Any]] = {}
        projections: dict[str, Any] = {}
        for arm in ("disabled", "v1", "v2", "v3"):
            arm_dir = resolved_out / "live" / cid / arm
            summaries[arm] = _spawn_worker_cell(model_path, arm_dir, cid, arm)
            if arm != "disabled":
                projections[arm] = read_vllm_kv_sidecar(
                    arm_dir / "oracle.jsonl", geometry
                )
        v3_records = tuple(
            step_record_from_json(item) for item in summaries["v3"]["records"]
        )
        first_release: dict[str, int] = {}
        for rec in v3_records:
            for row in rec.scheduled:
                first_release.setdefault(row.request_id, rec.virtual_time_ps)
        live_v3_result = rs.LiveCellResult(
            cell=cell,
            causal_tuple=summaries["v3"]["causal_tuple"],
            records=v3_records,
            results=(),
            raw_native=tuple(summaries["v3"]["raw_native"]),
            paired_native=tuple(summaries["v3"]["paired_native"]),
            kv_operations=projections["v3"].operations,
            admission_order=tuple(summaries["v3"]["admission_order"]),
            output_token_ids={
                k: tuple(v) for k, v in summaries["v3"]["output_token_ids"].items()
            },
            first_release_ps=first_release,
            final_virtual_time_ps=int(summaries["v3"]["final_virtual_time_ps"]),
            stopped_at_head=bool(summaries["v3"]["stopped_at_head"]),
            evidence_dir=resolved_out / "live" / cid / "v3",
        )
        live_cells[cid] = {
            "cell": cell,
            "geometry": geometry,
            "live_v3_result": live_v3_result,
            "projections": projections,
            "summaries": summaries,
        }

    # Repeat determinism run (G6) on f4-one-full-prefix-block under v3.
    repeat_dir = resolved_out / "live" / "f4-one-full-prefix-block-v3-repeat"
    _spawn_worker_cell(model_path, repeat_dir, "f4-one-full-prefix-block", "v3")
    orig_f4_dir = resolved_out / "live" / "f4-one-full-prefix-block" / "v3"
    orig_v3_rows = _strip_pid(
        [
            json.loads(line)
            for line in (orig_f4_dir / "oracle.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
    )
    rep_v3_rows = _strip_pid(
        [
            json.loads(line)
            for line in (repeat_dir / "oracle.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
    )
    g6_ok = (
        orig_v3_rows == rep_v3_rows
        and _lf_sha256(orig_f4_dir / "kv_projection.json")
        == _lf_sha256(repeat_dir / "kv_projection.json")
    )

    model_cfg_sha = _lf_sha256(model_path / "config.json")
    g3_ok = model_cfg_sha == expectations["oracle"]["model_config_sha256"] and all(
        entry["summaries"][arm]["vllm_version"] == expectations["oracle"]["version"]
        and entry["summaries"][arm]["scheduler_sha256"]
        == expectations["oracle"]["scheduler_sha256"]
        and entry["summaries"][arm]["cuda_bytes_before"] == 0
        and entry["summaries"][arm]["cuda_bytes_after"] == 0
        and entry["summaries"][arm]["live_final_pool"]["manager_class"]
        == "KVCacheManager"
        and entry["summaries"][arm]["live_final_pool"]["pool_class"] == "BlockPool"
        for entry in live_cells.values()
        for arm in ("disabled", "v1", "v2", "v3")
    )

    g4_failures = 0
    for cid, entry in live_cells.items():
        live_v3 = entry["live_v3_result"]
        sur = surrogate_by_id[cid]
        if (
            rs._native_projection_guard(live_v3)
            or rs._configuration_mismatches(entry["cell"], config, live_v3, sur)
            or rs._token_conservation(
                entry["cell"],
                live_v3.records,
                live_v3.output_token_ids,
                stopped=live_v3.stopped_at_head,
            )
            or rs._token_conservation(
                entry["cell"],
                sur.records,
                sur.output_token_ids,
                stopped=sur.stopped_at_head,
            )
        ):
            g4_failures += 1

    # G5 + Ledger reports for live v3 and surrogate across all 6 cells.
    g5_failures = 0
    ledger_reports: dict[str, dict[str, dict[str, Any]]] = {}
    for cid, entry in live_cells.items():
        proj_v3 = entry["projections"]["v3"]
        sur = surrogate_by_id[cid]
        usable_spec = proj_v3.usable_pool_spec
        sur_usable_spec = KvPoolSpec(
            pool_id="conformance:kv",
            block_bytes=entry["geometry"].block_bytes,
            block_tokens=entry["geometry"].block_tokens,
            capacity_blocks=usable_spec.capacity_blocks,
        )
        ledger_live = KvLifecycleLedger([usable_spec])
        ledger_live.consume(proj_v3.operations)
        acct_live = ledger_live.report().pool("conformance:kv")

        ledger_sur = KvLifecycleLedger([sur_usable_spec])
        ledger_sur.consume(sur.kv_operations)
        acct_sur = ledger_sur.report().pool("conformance:kv")

        for acct in (acct_live, acct_sur):
            if (
                acct.live_blocks != 0
                or acct.reserved_blocks != 0
                or (acct.live_blocks + acct.reclaimable_blocks + acct.free_blocks)
                != acct.capacity_blocks
            ):
                g5_failures += 1
        ledger_reports[cid] = {
            "live_v3": _pool_accounting_dict(acct_live),
            "surrogate": _pool_accounting_dict(acct_sur),
        }

    # Exact-oracle rows E1..E4.
    e1_failures = 0
    for entry in live_cells.values():
        sums = entry["summaries"]
        projs = entry["projections"]
        if not (
            sums["disabled"]["steps_sha256"]
            == sums["v1"]["steps_sha256"]
            == sums["v2"]["steps_sha256"]
            == sums["v3"]["steps_sha256"]
            and sums["disabled"]["output_token_ids"]
            == sums["v1"]["output_token_ids"]
            == sums["v2"]["output_token_ids"]
            == sums["v3"]["output_token_ids"]
            and projs["v1"].schema == VLLM_KV_PROJECTION_SCHEMA
            and projs["v2"].schema == VLLM_KV_PROJECTION_SCHEMA_V2
            and projs["v3"].schema == VLLM_KV_PROJECTION_SCHEMA_V3
            and all(
                w.action is not KvCacheAction.RESERVE
                and w.reference_count is None
                and w.correlation_id is None
                for _, w in projs["v1"].operations
            )
        ):
            e1_failures += 1

    e3_failures = 0
    runner_write_bytes_by_cell: dict[str, int] = {}
    bytes_per_tok = int(expectations["oracle"]["kv_bytes_per_token"])
    for cid, entry in live_cells.items():
        proj_v3 = entry["projections"]["v3"]
        write_ops = [
            w for _, w in proj_v3.operations if w.action is KvCacheAction.WRITE
        ]
        runner_rows = [
            sched
            for step in proj_v3.runner_kv_steps
            for sched in step["scheduled"]
        ]
        total_bytes = sum(int(item["write_bytes"]) for item in runner_rows)
        runner_write_bytes_by_cell[cid] = total_bytes
        if len(write_ops) != len(runner_rows):
            e3_failures += 1
            continue
        for w_op, r_row in zip(write_ops, runner_rows, strict=True):
            span = int(w_op.token_end or 0) - int(w_op.token_start or 0)
            if (
                w_op.request_id != r_row["request_id"]
                or span != int(r_row["num_new_tokens"])
                or int(w_op.token_end or 0) != int(r_row["context_length"])
                or int(r_row["write_bytes"]) != span * bytes_per_tok
            ):
                e3_failures += 1

    e4_failures = 0
    for cid, entry in live_cells.items():
        acct_live = ledger_reports[cid]["live_v3"]
        pool_live = entry["summaries"]["v3"]["live_final_pool"]
        if (
            acct_live["live_blocks"] != pool_live["live_blocks"]
            or acct_live["reclaimable_blocks"] != pool_live["reclaimable_cached_blocks"]
            or acct_live["free_blocks"] != pool_live["free_unhashed_blocks"]
            or acct_live["capacity_blocks"] != pool_live["usable_blocks"]
        ):
            e4_failures += 1

    # Evaluate prospective behavioral instances B1..B4.
    live_v3_by_id = {cid: entry["live_v3_result"] for cid, entry in live_cells.items()}
    f6_eval_rows = {
        row["cell_id"]: row
        for row in rs._evaluate_f6(config, live_v3_by_id, surrogate_by_id)
    }

    behavioral_results: list[dict[str, Any]] = []
    for inst in expectations["behavioral_instances"][:3]:
        cid = str(inst["cell_id"])
        exp = inst["expected"]
        f6_row = f6_eval_rows[cid]
        live_dec = rs._decision_records(live_v3_by_id[cid].records)
        sur_dec = rs._decision_records(surrogate_by_id[cid].records)
        live_arr_steps, live_arr_metrics = _price_with_arrival_bookkeeping(
            rs, cells_by_id[cid], live_dec, config
        )
        sur_arr_steps, sur_arr_metrics = _price_with_arrival_bookkeeping(
            rs, cells_by_id[cid], sur_dec, config
        )
        live_kv_acc = rs._kv_accounting_summary(live_v3_by_id[cid].kv_operations)
        sur_kv_acc = rs._kv_accounting_summary(surrogate_by_id[cid].kv_operations)

        passed = (
            f6_row["status"] == "PASS"
            and f6_row["mismatch_count"] == 0
            and live_arr_steps == sur_arr_steps
            and live_arr_metrics == sur_arr_metrics
            and live_arr_metrics == exp["arrival_anchored_request_metrics"]
            and len(live_dec) == len(sur_dec) == int(exp["decision_step_count"])
            and live_kv_acc == sur_kv_acc == exp["kv_accounting"]
            and runner_write_bytes_by_cell[cid]
            == int(exp["runner_aggregate_write_bytes"])
        )
        behavioral_results.append(
            {
                "cell_id": cid,
                "id": inst["id"],
                "observed": {
                    "arrival_anchored_metrics_equal": live_arr_metrics
                    == sur_arr_metrics,
                    "arrival_anchored_request_metrics": sur_arr_metrics,
                    "decision_step_count": len(sur_dec),
                    "f6_clause_mismatch_count": f6_row["mismatch_count"],
                    "f6_clause_status": f6_row["status"],
                    "live_kv_accounting": live_kv_acc,
                    "runner_aggregate_write_bytes": runner_write_bytes_by_cell[cid],
                    "surrogate_kv_accounting": sur_kv_acc,
                },
                "passed": passed,
            }
        )

    # B4: full 10-action compare_kv_streams bijection and KvLifecycleLedger equality across all 6 cells.
    b4_stream_mismatches: dict[str, int] = {}
    b4_bijections: dict[str, dict[str, str]] = {}
    b4_ledger_equal: dict[str, bool] = {}
    for cid in study_cell_ids:
        mm, mapping = rs.compare_kv_streams(
            live_v3_by_id[cid].kv_operations,
            surrogate_by_id[cid].kv_operations,
            set(FULL_KV_ALPHABET),
        )
        b4_stream_mismatches[cid] = len(mm)
        b4_bijections[cid] = mapping
        b4_ledger_equal[cid] = (
            ledger_reports[cid]["live_v3"] == ledger_reports[cid]["surrogate"]
        )
    b4_ok = all(cnt == 0 for cnt in b4_stream_mismatches.values()) and all(
        b4_ledger_equal.values()
    )
    behavioral_results.append(
        {
            "id": expectations["behavioral_instances"][3]["id"],
            "observed": {
                "block_bijections": b4_bijections,
                "full_alphabet_mismatch_counts": b4_stream_mismatches,
                "ledger_reports_equal": b4_ledger_equal,
            },
            "passed": b4_ok,
        }
    )

    # Mutation and refusal controls (M1..M3, R1..R3).
    controls: list[dict[str, Any]] = []

    # M1: record mutation PASS -> FAIL
    src_cid = "f1-budget16-seqs2"
    live_sigs = [
        rs._record_signature(r)
        for r in rs._decision_records(live_v3_by_id[src_cid].records)
    ]
    sur_sigs = [
        rs._record_signature(r)
        for r in rs._decision_records(surrogate_by_id[src_cid].records)
    ]
    m1_base = rs._diff(live_sigs, sur_sigs, "$.record")
    m1_mut = rs._diff(rs._mutate_record_signature(live_sigs), sur_sigs, "$.record")
    controls.append(
        {
            "diagnostic": f"baseline_mismatches={len(m1_base)}, mutant_mismatches={len(m1_mut)}",
            "id": "M1_record_num_new_tokens_corruption_transitions_pass_to_fail",
            "passed": (not m1_base) and bool(m1_mut),
        }
    )

    # M2: KV mutation PASS -> FAIL on BOTH full-alphabet stream comparison and F6 _kv_accounting_summary
    kv_cid = "f4-one-full-prefix-block"
    live_kv_ops = list(live_v3_by_id[kv_cid].kv_operations)
    sur_kv_ops = surrogate_by_id[kv_cid].kv_operations
    m2_base_stream = rs.compare_kv_streams(
        live_kv_ops, sur_kv_ops, set(FULL_KV_ALPHABET)
    )[0]
    m2_base_acc = rs._diff(
        rs._kv_accounting_summary(live_kv_ops),
        rs._kv_accounting_summary(sur_kv_ops),
        "$.kv-accounting",
    )
    op0_id, op0_w = live_kv_ops[0]
    mut_ops = list(live_kv_ops)
    mut_ops[0] = (
        op0_id,
        KvCacheWork(
            action=KvCacheAction.RECOMPUTE,
            pool_id=op0_w.pool_id,
            request_id=op0_w.request_id,
            block_ids=(),
            token_start=0,
            token_end=16,
            dtype=op0_w.dtype,
            placement_epoch=op0_w.placement_epoch,
            cause="scheduler-recompute",
        ),
    )
    m2_mut_stream = rs.compare_kv_streams(
        mut_ops, sur_kv_ops, set(FULL_KV_ALPHABET)
    )[0]
    m2_mut_acc = rs._diff(
        rs._kv_accounting_summary(mut_ops),
        rs._kv_accounting_summary(sur_kv_ops),
        "$.kv-accounting",
    )
    controls.append(
        {
            "diagnostic": (
                f"stream {len(m2_base_stream)}->{len(m2_mut_stream)}, "
                f"accounting {len(m2_base_acc)}->{len(m2_mut_acc)}"
            ),
            "id": "M2_kv_stream_and_accounting_corruption_transitions_pass_to_fail",
            "passed": (
                not m2_base_stream
                and not m2_base_acc
                and bool(m2_mut_stream)
                and bool(m2_mut_acc)
            ),
        }
    )

    # M3: pricing mutation PASS -> FAIL
    priced_live = list(
        rs._price_records(
            rs._decision_records(live_v3_by_id[src_cid].records), config
        )
    )
    priced_sur = list(
        rs._price_records(
            rs._decision_records(surrogate_by_id[src_cid].records), config
        )
    )
    m3_base = rs._diff(priced_live, priced_sur, "$.pricing")
    mut_priced = json.loads(json.dumps(priced_sur))
    mut_priced[0]["step_latency_ps"] += 1
    m3_mut = rs._diff(priced_live, mut_priced, "$.pricing")
    controls.append(
        {
            "diagnostic": f"baseline_mismatches={len(m3_base)}, mutant_mismatches={len(m3_mut)}",
            "id": "M3_pricing_step_latency_corruption_transitions_pass_to_fail",
            "passed": (not m3_base) and bool(m3_mut),
        }
    )

    # R1: runner-kv-step mismatch rejected by v3 bridge
    f4_v3_rows = [
        json.loads(line)
        for line in (orig_f4_dir / "oracle.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    f4_geom = live_cells["f4-one-full-prefix-block"]["geometry"]
    r1_rows = [dict(r) for r in f4_v3_rows]
    r_idx = next(i for i, r in enumerate(r1_rows) if r["kind"] == "runner-kv-step")
    bad_sched = dict(r1_rows[r_idx]["scheduled"][0])
    bad_sched["num_new_tokens"] = int(bad_sched["num_new_tokens"]) + 1
    bad_sched["write_bytes"] = int(bad_sched["num_new_tokens"]) * f4_geom.bytes_per_token
    r1_rows[r_idx] = {**r1_rows[r_idx], "scheduled": [bad_sched]}
    r1_ok = False
    r1_diag = ""
    try:
        normalize_vllm_kv_events(r1_rows, f4_geom)
    except ValueError as exc:
        r1_ok = "disagrees with runner-kv-step schedule" in str(exc)
        r1_diag = f"{type(exc).__name__}: {exc}"
    controls.append(
        {
            "diagnostic": r1_diag,
            "id": "R1_v3_bridge_refuses_runner_kv_step_token_mismatch",
            "passed": r1_ok,
        }
    )

    # R2: slot-write span or unowned block rejected by v3 bridge
    r2_a = [dict(r) for r in f4_v3_rows if r["kind"] != "runner-kv-step"]
    sw_idx_a = next(i for i, r in enumerate(r2_a) if r["kind"] == "slot-write")
    r2_a[sw_idx_a] = {
        **r2_a[sw_idx_a],
        "token_end": 999,
        "num_new_tokens": 999,
        "token_count": 999,
    }
    r2_b = [dict(r) for r in f4_v3_rows]
    sw_idx_b = next(i for i, r in enumerate(r2_b) if r["kind"] == "slot-write")
    r2_b[sw_idx_b] = {
        **r2_b[sw_idx_b],
        "ref_counts_after": [0] * len(r2_b[sw_idx_b]["block_ids"]),
    }
    r2_subs: list[bool] = []
    r2_diags: list[str] = []
    for bad_rows, expected_sub in (
        (r2_a, "exceeds"),
        (r2_b, "unowned block"),
    ):
        try:
            normalize_vllm_kv_events(bad_rows, f4_geom)
        except ValueError as exc:
            r2_subs.append(expected_sub in str(exc))
            r2_diags.append(f"{type(exc).__name__}: {exc}")
        else:
            r2_subs.append(False)
    controls.append(
        {
            "diagnostic": "; ".join(r2_diags),
            "id": "R2_v3_bridge_refuses_slot_write_span_or_unowned_block_corruption",
            "passed": len(r2_subs) == 2 and all(r2_subs),
        }
    )

    # R3: unknown detail selector rejected
    r3_ok = False
    r3_diag = ""
    try:
        oracle_kv_detail({ORACLE_KV_DETAIL_ENV: "v4"})
    except ValueError as exc:
        r3_ok = "must be v1, v2 or v3" in str(exc)
        r3_diag = f"{type(exc).__name__}: {exc}"
    controls.append(
        {
            "diagnostic": r3_diag,
            "id": "R3_oracle_kv_detail_rejects_unknown_selector",
            "passed": r3_ok,
        }
    )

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
            "id": "G2_preserved_surrogate_conformance_and_byte_locked_deploy_sha256",
            "observed": {
                "files_checked": len(expectations["preserved_chronology_sha256"]),
                "mismatches": g2_mismatches,
            },
            "passed": len(g2_mismatches) == 0,
        },
        {
            "id": "G3_pinned_vllm_0271_scheduler_and_granite_model_config_sha256",
            "observed": {
                "cells_x_arms_checked": len(study_cell_ids) * 4,
                "model_config_sha256": model_cfg_sha,
            },
            "passed": g3_ok,
        },
        {
            "id": "G4_native_scheduler_output_and_causal_tuple_conserved_across_all_6_cells",
            "observed": {"cells_checked": len(study_cell_ids), "failures": g4_failures},
            "passed": g4_failures == 0,
        },
        {
            "id": "G5_kv_lifecycle_ledger_consumes_live_v3_and_surrogate_streams_cleanly",
            "observed": {"cells_checked": len(study_cell_ids), "failures": g5_failures},
            "passed": g5_failures == 0,
        },
        {
            "id": "G6_repeat_subprocess_v3_sidecar_and_projection_byte_determinism",
            "observed": {"repeat_cell": "f4-one-full-prefix-block"},
            "passed": g6_ok,
        },
    ]

    exact_oracles = [
        {
            "id": "E1_disabled_v1_v2_v3_step_and_legacy_projection_byte_preservation",
            "observed": {"cells_checked": len(study_cell_ids), "failures": e1_failures},
            "passed": e1_failures == 0,
        },
        {
            "id": "E2_surrogate_c_vs_python_and_published_60_digest_preservation",
            "observed": {
                "c_vs_python_failures": e2_c_vs_py_failures,
                "native_accel_available": accel_available,
                "published_digest_failures": e2_digest_failures,
                "surrogate_cells_checked": len(all_cells),
            },
            "passed": accel_available
            and e2_c_vs_py_failures == 0
            and e2_digest_failures == 0,
        },
        {
            "id": "E3_runner_kv_step_one_to_one_slot_write_and_byte_conservation",
            "observed": {
                "failures": e3_failures,
                "runner_aggregate_write_bytes_by_cell": runner_write_bytes_by_cell,
            },
            "passed": e3_failures == 0,
        },
        {
            "id": "E4_zero_block_and_refcount_residual_against_live_block_pool",
            "observed": {"cells_checked": len(study_cell_ids), "failures": e4_failures},
            "passed": e4_failures == 0,
        },
    ]

    guards_passed = sum(1 for g in fatal_guards if g["passed"])
    exact_passed = sum(1 for e in exact_oracles if e["passed"])
    beh_passed = sum(1 for b in behavioral_results if b["passed"])
    ctrl_passed = sum(1 for c in controls if c["passed"])
    void = guards_passed != len(fatal_guards)
    verdict = (
        "VOID"
        if void
        else (
            "PASS"
            if (
                exact_passed == len(exact_oracles)
                and beh_passed == len(behavioral_results)
                and ctrl_passed == len(controls)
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
        "ledger_reports_by_cell": ledger_reports,
        "mutation_and_refusal_controls": controls,
        "prospective_behavioral_instances": behavioral_results,
        "run_commit": _git("rev-parse", "HEAD"),
        "schema": "simllm-study-results-v1",
        "study_id": "surrogate_f6_kv_accounting_v1",
        "summary": {
            "controls_passed": f"{ctrl_passed}/{len(controls)}",
            "exact_oracles_passed": f"{exact_passed}/{len(exact_oracles)}",
            "fatal_guards_held": f"{guards_passed}/{len(fatal_guards)}",
            "prospective_behavioral_passed": f"{beh_passed}/{len(behavioral_results)}",
        },
        "tasks": ["DEPLOY-20"],
        "verdict": verdict,
        "void": void,
    }
    _write_json(resolved_out / "results.json", payload)
    print(
        f"VERDICT: {verdict} | "
        f"guards={guards_passed}/{len(fatal_guards)} | "
        f"exact={exact_passed}/{len(exact_oracles)} | "
        f"behavioral={beh_passed}/{len(behavioral_results)} | "
        f"controls={ctrl_passed}/{len(controls)}"
    )
    return 0 if verdict == "PASS" else 1


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--worker-cell", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--worker-arm",
        choices=("disabled", "v1", "v2", "v3"),
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    model_path = _resolve_model_snapshot(expectations, model=args.model)
    if args.worker_cell is not None:
        if args.worker_arm is None:
            raise SystemExit("--worker-arm is required with --worker-cell")
        return _run_worker_cell(
            model_path,
            args.output_dir,
            args.worker_cell,
            args.worker_arm,
        )
    return _run_orchestrator(
        model_path,
        args.output_dir,
        allow_dirty=bool(args.allow_dirty),
    )


if __name__ == "__main__":
    raise SystemExit(main())
