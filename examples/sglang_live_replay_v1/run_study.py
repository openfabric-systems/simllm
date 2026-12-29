"""Run the frozen PLAY-16 live in-process SGLang scheduler replay study."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"

FREEZE_COMMIT = "21ac7ae448cf1e77e0742f28e31a05235ae6c101"
EXPECTATIONS_SHA256 = (
    "66fa016c4894ca13475e06b1e9fa5cf893cbfd253c1ab867058a1e8232deb58c"
)
RESULT_SCHEMA = "simllm-sglang-live-replay-result-v1"
MAX_PUMP_STEPS = 256


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _git_head(path: Path = REPOSITORY_ROOT) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=path,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _require_ancestor(commit: str) -> None:
    completed = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
        cwd=REPOSITORY_ROOT,
        check=False,
    )
    if completed.returncode != 0:
        raise SystemExit(f"freeze commit {commit} is not an ancestor of HEAD")


def _require_clean_worktree() -> None:
    completed = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    if completed.stdout.strip():
        raise SystemExit("the scored run requires a clean tracked worktree")


def _fraction_json(value: Fraction) -> dict[str, int]:
    return {"numerator": value.numerator, "denominator": value.denominator}


def check_registry(
    args: argparse.Namespace,
    *,
    require_clean: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate frozen provenance and environment before running live cells."""

    if _sha256(EXPECTATIONS_PATH) != EXPECTATIONS_SHA256:
        raise SystemExit("frozen expectations.json bytes drifted")
    frozen = _load_json(EXPECTATIONS_PATH)
    if frozen.get("schema") != "simllm-sglang-live-replay-expectations-v1":
        raise SystemExit("expectations schema drifted")
    if frozen.get("status") != "EXPECTATIONS_ONLY":
        raise SystemExit("expectations status drifted")
    _require_ancestor(FREEZE_COMMIT)
    if require_clean:
        _require_clean_worktree()
    for path in (args.run_dir, args.model_path, args.sglang_source):
        if not path.is_absolute():
            raise SystemExit(f"runtime path must be absolute: {path}")
    if args.run_dir.exists():
        raise SystemExit(f"run directory already exists: {args.run_dir}")
    if args.run_dir.resolve().is_relative_to(REPOSITORY_ROOT):
        raise SystemExit("run directory must be outside the repository")

    frontend = frozen["frontend"]
    expected_py = tuple(int(part) for part in frontend["python_version"].split("."))
    if sys.version_info[:3] != expected_py:
        raise SystemExit(
            f"Python {frontend['python_version']} required, got {sys.version_info[:3]}"
        )
    if importlib.metadata.version("sglang") != frontend["version"]:
        raise SystemExit("installed SGLang version disagrees with freeze")
    if not args.sglang_source.is_dir() or _git_head(args.sglang_source) != frontend["commit"]:
        raise SystemExit("pinned SGLang source checkout disagrees with freeze")

    model_config = args.model_path / "config.json"
    if not model_config.is_file():
        raise SystemExit(f"cached model config is missing: {model_config}")
    if _sha256(model_config) != frozen["model"]["config_sha256"]:
        raise SystemExit("cached model config SHA-256 disagrees with freeze")

    for trace_info in frozen["traces"].values():
        trace_path = REPOSITORY_ROOT / trace_info["path"]
        if not trace_path.is_file():
            raise SystemExit(f"tracked trace is missing: {trace_path}")
        if _sha256(trace_path) != trace_info["sha256"]:
            raise SystemExit(f"tracked trace SHA-256 drifted: {trace_info['path']}")

    required_env = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "SIMLLM_SGLANG_ENABLE": "1",
    }
    for name, expected in required_env.items():
        if os.environ.get(name) != expected:
            raise SystemExit(f"{name}={expected} is required")

    pythonpath = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if not pythonpath or Path(pythonpath[0]).resolve() != REPOSITORY_ROOT:
        raise SystemExit("PYTHONPATH must begin with the active worktree")

    provenance = {
        "expectations_sha256": EXPECTATIONS_SHA256,
        "freeze_commit": FREEZE_COMMIT,
        "model_config_sha256": frozen["model"]["config_sha256"],
        "python_version": ".".join(map(str, sys.version_info[:3])),
        "run_head": _git_head(),
        "sglang_commit": frontend["commit"],
        "sglang_version": frontend["version"],
        "traces": frozen["traces"],
    }
    return frozen, provenance


def _model_dims(geometry: dict[str, Any]) -> Any:
    from simllm.compute import ModelDims

    return ModelDims(
        num_layers=geometry["num_layers"],
        hidden_size=geometry["hidden_size"],
        intermediate_size=geometry["intermediate_size"],
        num_heads=geometry["num_heads"],
        num_kv_heads=geometry["num_kv_heads"],
        head_size=geometry["head_size"],
        vocab_size=geometry["vocab_size"],
        dtype_bytes=geometry["dtype_bytes"],
        num_experts=geometry["num_experts"],
        top_k=geometry["top_k"],
        moe_intermediate_size=geometry["moe_intermediate_size"],
        local_num_experts=geometry["local_num_experts"],
    )


def _prepare_joined_run(
    arm_dir: Path,
    *,
    trace_path: Path,
    trace_schema: str,
    request_ids: list[str],
    arrivals_ps: dict[str, int],
) -> tuple[Path, dict[str, dict[str, Any]]]:
    from simllm.core import RequestBookkeeper
    from simllm.preplay import (
        RequestArrival,
        join_framework_arrivals,
        join_preplay_arrivals,
        read_replay_oracle_requests,
        write_preplay_replay_run,
    )

    arrivals = tuple(
        RequestArrival(request_id=request_id, arrived_at_ps=int(arrivals_ps[request_id]))
        for request_id in request_ids
    )
    if trace_schema == "simllm-preplay-trace-v1":
        run = join_preplay_arrivals(arrivals, trace_path, RequestBookkeeper())
    else:
        run = join_framework_arrivals(
            arrivals, trace_path, RequestBookkeeper()
        ).run
    replay_path = write_preplay_replay_run(run, arm_dir / "joined-replay.json")
    oracles = read_replay_oracle_requests(trace_path, trace_schema=trace_schema)
    oracle_map = {
        request_id: {
            "input_token_ids": list(oracles[request_id].input_token_ids),
            "output_length": len(oracles[request_id].output_token_ids),
            "output_token_ids": list(oracles[request_id].output_token_ids),
            "stop_reason": oracles[request_id].stop_reason.value,
        }
        for request_id in request_ids
    }
    return replay_path, oracle_map


def _child_live_arm(connection: Any, spec: dict[str, Any]) -> None:
    """Execute one live in-process SGLang Scheduler arm in an isolated process."""

    try:
        from simllm.adapters.sglang import (
            SglangSchedulerPump,
            SglReplayTokenSource,
            SimTpModelWorker,
            SimWorkerConfig,
            build_in_process_scheduler,
            configure,
            install,
            latest_worker,
            reset_configuration,
            tokenized_generate_request,
        )
        from simllm.compute import GPU_ENVELOPES, HostInitiationModel, RooflineProvider
        from simllm.core import VirtualClock, sampled_request_ids

        geometry = spec["geometry"]
        scheduler_cfg = spec["scheduler"]
        arm_dir = Path(spec["arm_dir"])
        arm_dir.mkdir(parents=True, exist_ok=True)
        step_records_path = arm_dir / "step-records.jsonl"

        install()
        reset_configuration()
        dims = _model_dims(geometry)
        provider = RooflineProvider(efficiency=geometry["roofline_efficiency"])
        gpu = GPU_ENVELOPES[geometry["gpu_envelope"]]
        host_model = HostInitiationModel.ideal()
        configure(
            step_sink=None,
            compute_provider=provider,
            gpu=gpu,
            host_model=host_model,
            config=SimWorkerConfig(
                mode="virtual",
                gpu=gpu.name,
                efficiency=geometry["roofline_efficiency"],
                token_id=geometry["fabricated_token_id"],
                model_dims_override=dims,
                step_records_path=step_records_path.as_posix(),
                replay_run_path=spec["replay_run_path"],
            ),
        )
        scheduler = build_in_process_scheduler(
            model_path=spec["model_path"],
            device=scheduler_cfg["device"],
            dtype=scheduler_cfg["dtype"],
            tp_size=scheduler_cfg["tp_size"],
            page_size=scheduler_cfg["page_size"],
            context_length=scheduler_cfg["context_length"],
            max_total_tokens=scheduler_cfg["max_total_tokens"],
            max_prefill_tokens=max(scheduler_cfg["max_total_tokens"], 4096),
            max_running_requests=spec["max_running_requests"],
            chunked_prefill_size=spec["chunked_prefill_size"],
            enable_mixed_chunk=bool(spec["chunked_prefill_size"] > 0),
            random_seed=scheduler_cfg["random_seed"],
        )
        worker = latest_worker()
        if worker is None or not isinstance(worker, SimTpModelWorker):
            raise RuntimeError("SGLang did not construct SimTpModelWorker")
        worker.clock = VirtualClock()
        if type(scheduler).__name__ != "Scheduler":
            raise RuntimeError(f"unexpected scheduler type {type(scheduler).__name__!r}")
        if spec["replay_run_path"] is not None:
            if not isinstance(worker.replay, SglReplayTokenSource):
                raise RuntimeError("SimTpModelWorker did not load SglReplayTokenSource")
        elif worker.replay is not None:
            raise RuntimeError("off-path arm unexpectedly loaded a replay source")

        pump = SglangSchedulerPump(scheduler)
        pending = list(spec["submissions"])
        admitted_ids: set[str] = set()
        step_guard = 0
        while len(admitted_ids) < len(pending) or pump.has_unfinished_requests:
            now_ps = worker.clock.now_ps
            ready = [
                row
                for row in pending
                if row["request_id"] not in admitted_ids and row["arrived_at_ps"] <= now_ps
            ]
            if ready:
                reqs = [
                    tokenized_generate_request(
                        request_id=row["request_id"],
                        input_token_ids=row["input_token_ids"],
                        max_new_tokens=row["max_new_tokens"],
                        tokenizer=getattr(scheduler, "tokenizer", None),
                        stop_token_ids=row.get("stop_token_ids"),
                        return_logprob=bool(row.get("return_logprob", False)),
                    )
                    for row in ready
                ]
                pump.submit(reqs)
                admitted_ids.update(row["request_id"] for row in ready)
            elif not pump.has_unfinished_requests:
                next_arrival = min(
                    row["arrived_at_ps"]
                    for row in pending
                    if row["request_id"] not in admitted_ids
                )
                worker.clock.advance_to(next_arrival)
                continue

            pump.step()
            step_guard += 1
            if step_guard > MAX_PUMP_STEPS:
                raise RuntimeError("SGLang pump exceeded MAX_PUMP_STEPS without draining")

        token_times: dict[str, list[int]] = {
            row["request_id"]: [] for row in pending
        }
        mid_prompt_steps = 0
        mixed_steps = 0
        for record, result in zip(worker.step_records, worker.step_results, strict=True):
            sampled = sampled_request_ids(record)
            if len(sampled) == 0 and len(record.scheduled) > 0:
                mid_prompt_steps += 1
            if 0 < len(sampled) < len(record.scheduled):
                mixed_steps += 1
            for request_id in sampled:
                token_times[request_id].append(result.completed_at_ps)

        arrivals_by_id = {
            row["request_id"]: int(row["arrived_at_ps"]) for row in pending
        }
        metrics: dict[str, dict[str, Any]] = {}
        for request_id, stamps in token_times.items():
            if not stamps:
                raise RuntimeError(f"request {request_id!r} emitted zero sampled tokens")
            ttft_ps = stamps[0] - arrivals_by_id[request_id]
            tpot = (
                Fraction(stamps[-1] - stamps[0], len(stamps) - 1)
                if len(stamps) > 1
                else Fraction(0)
            )
            metrics[request_id] = {
                "arrived_at_ps": arrivals_by_id[request_id],
                "first_token_at_ps": stamps[0],
                "last_token_at_ps": stamps[-1],
                "token_completion_times_ps": stamps,
                "token_count": len(stamps),
                "tpot_ps": _fraction_json(tpot),
                "ttft_ps": ttft_ps,
            }

        completions = {
            row.request_id: {
                "cached_token_count": row.cached_token_count,
                "finish_reason": row.finish_reason,
                "output_token_count": row.output_token_count,
                "retraction_count": row.retraction_count,
            }
            for row in pump.completions
        }
        emitted = {
            request_id: list(tokens) for request_id, tokens in pump.emitted_token_ids
        }
        replay_snapshot = None
        if worker.replay is not None:
            snap = worker.replay.snapshot()
            replay_snapshot = {
                "completed_request_ids": list(snap.completed_request_ids),
                "served_token_ids": {
                    request_id: list(tokens)
                    for request_id, tokens in snap.served_token_ids
                },
                "trace_sha256": worker.replay.trace_sha256,
            }

        connection.send(
            {
                "ok": True,
                "completions": completions,
                "emitted_token_ids": emitted,
                "final_clock_ps": worker.clock.now_ps,
                "has_unfinished_requests": pump.has_unfinished_requests,
                "metrics": metrics,
                "mid_prompt_step_count": mid_prompt_steps,
                "mixed_step_count": mixed_steps,
                "replay_loaded": worker.replay is not None,
                "replay_snapshot": replay_snapshot,
                "scheduler_type": type(scheduler).__name__,
                "step_records_bytes": step_records_path.stat().st_size,
                "step_records_path": step_records_path.as_posix(),
                "step_records_sha256": _sha256(step_records_path),
                "step_results": [
                    {
                        "completed_at_ps": res.completed_at_ps,
                        "step_index": res.step_index,
                        "step_latency_ps": res.step_latency_ps,
                    }
                    for res in worker.step_results
                ],
                "worker_type": type(worker).__name__,
            }
        )
    except Exception as exc:  # noqa: BLE001
        import traceback

        with contextlib.suppress(Exception):
            connection.send(
                {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
    finally:
        with contextlib.suppress(Exception):
            from simllm.adapters.sglang import reset_configuration

            reset_configuration()
        with contextlib.suppress(Exception):
            from sglang.srt.distributed.parallel_state import (
                destroy_distributed_environment,
                destroy_model_parallel,
            )

            destroy_model_parallel()
            destroy_distributed_environment()
        connection.close()


def _invoke_child(spec: dict[str, Any]) -> dict[str, Any]:
    ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_child_live_arm, args=(child_conn, spec))
    process.start()
    child_conn.close()
    try:
        if not parent_conn.poll(180):
            process.terminate()
            process.join(timeout=10)
            raise RuntimeError("isolated SGLang child timed out after 180 seconds")
        outcome = parent_conn.recv()
    finally:
        parent_conn.close()
        process.join(timeout=30)
    return outcome


def _fraction(payload: dict[str, int]) -> Fraction:
    return Fraction(payload["numerator"], payload["denominator"])


def run_study(args: argparse.Namespace) -> dict[str, Any]:
    frozen, provenance = check_registry(args, require_clean=True)
    args.run_dir.mkdir(parents=True, exist_ok=False)

    geometry = frozen["geometry"]
    scheduler_cfg = frozen["scheduler"]
    floor_ps, ceiling_ps = geometry["step_latency_bounds_ps"]
    weight_floor_ps = geometry["weight_floor_ps"]

    fatal_guards: list[dict[str, Any]] = [
        {"family": "G1", "guard_id": "G1:provenance-and-clean-worktree", "held": True}
    ]
    exact_rows: list[dict[str, Any]] = []
    behavioral_rows: list[dict[str, Any]] = []
    refusal_rows: list[dict[str, Any]] = []
    cell_summaries: list[dict[str, Any]] = []

    for cell in frozen["cells"]:
        cell_id = cell["cell_id"]
        cell_dir = args.run_dir / "cells" / cell_id
        trace_info = frozen["traces"][cell["trace_key"]]
        trace_path = REPOSITORY_ROOT / trace_info["path"]
        replay_path, oracle_map = _prepare_joined_run(
            cell_dir,
            trace_path=trace_path,
            trace_schema=trace_info["schema"],
            request_ids=cell["request_ids"],
            arrivals_ps=cell["arrivals_ps"],
        )

        replay_submissions = [
            {
                "arrived_at_ps": int(cell["arrivals_ps"][rid]),
                "input_token_ids": oracle_map[rid]["input_token_ids"],
                "max_new_tokens": oracle_map[rid]["output_length"],
                "request_id": rid,
            }
            for rid in cell["request_ids"]
        ]
        off_submissions = [
            {
                "arrived_at_ps": int(cell["arrivals_ps"][rid]),
                "input_token_ids": oracle_map[rid]["input_token_ids"],
                "max_new_tokens": int(cell["off_path_max_new_tokens"]),
                "request_id": rid,
            }
            for rid in cell["request_ids"]
        ]

        replay_outcome = _invoke_child(
            {
                "arm_dir": (cell_dir / "replay").as_posix(),
                "chunked_prefill_size": cell["chunked_prefill_size"],
                "geometry": geometry,
                "max_running_requests": cell["max_running_requests"],
                "model_path": args.model_path.as_posix(),
                "replay_run_path": replay_path.as_posix(),
                "scheduler": scheduler_cfg,
                "submissions": replay_submissions,
            }
        )
        if not replay_outcome.get("ok"):
            raise RuntimeError(
                f"{cell_id}:replay failed: {replay_outcome.get('error_type')}: "
                f"{replay_outcome.get('message')}\n{replay_outcome.get('traceback')}"
            )

        off_outcome = _invoke_child(
            {
                "arm_dir": (cell_dir / "off_path").as_posix(),
                "chunked_prefill_size": cell["chunked_prefill_size"],
                "geometry": geometry,
                "max_running_requests": cell["max_running_requests"],
                "model_path": args.model_path.as_posix(),
                "replay_run_path": None,
                "scheduler": scheduler_cfg,
                "submissions": off_submissions,
            }
        )
        if not off_outcome.get("ok"):
            raise RuntimeError(
                f"{cell_id}:off_path failed: {off_outcome.get('error_type')}: "
                f"{off_outcome.get('message')}\n{off_outcome.get('traceback')}"
            )

        for arm_name, outcome, expect_replay in (
            ("replay", replay_outcome, True),
            ("off_path", off_outcome, False),
        ):
            latencies = [row["step_latency_ps"] for row in outcome["step_results"]]
            g2_ok = (
                outcome["worker_type"] == "SimTpModelWorker"
                and outcome["scheduler_type"] == "Scheduler"
                and outcome["replay_loaded"] is expect_replay
                and bool(latencies)
                and all(
                    max(floor_ps, weight_floor_ps + 1) <= lat <= ceiling_ps
                    for lat in latencies
                )
            )
            fatal_guards.append(
                {
                    "family": "G2",
                    "guard_id": f"G2:{cell_id}:{arm_name}:seam-and-step-bounds",
                    "held": g2_ok,
                    "max_step_latency_ps": max(latencies) if latencies else 0,
                    "min_step_latency_ps": min(latencies) if latencies else 0,
                    "step_count": len(latencies),
                }
            )
            completions = outcome["completions"]
            g3_ok = (
                not outcome["has_unfinished_requests"]
                and sorted(completions) == sorted(cell["request_ids"])
                and all(
                    completions[rid]["retraction_count"] == 0
                    and completions[rid]["cached_token_count"] == 0
                    for rid in cell["request_ids"]
                )
            )
            fatal_guards.append(
                {
                    "family": "G3",
                    "guard_id": f"G3:{cell_id}:{arm_name}:completion-conservation",
                    "held": g3_ok,
                }
            )

        if cell_id == "v2-batch4-staggered-chunk4":
            g4_ok = (
                replay_outcome["mid_prompt_step_count"] >= 1
                and replay_outcome["mixed_step_count"] >= 1
                and off_outcome["mid_prompt_step_count"] >= 1
                and off_outcome["mixed_step_count"] >= 1
            )
            fatal_guards.append(
                {
                    "family": "G4",
                    "guard_id": f"G4:{cell_id}:chunked-and-mixed-steps",
                    "held": g4_ok,
                    "mid_prompt_step_count": replay_outcome["mid_prompt_step_count"],
                    "mixed_step_count": replay_outcome["mixed_step_count"],
                }
            )

        snap = replay_outcome["replay_snapshot"]
        assert snap is not None
        for rid in cell["request_ids"]:
            oracle = oracle_map[rid]
            comp = replay_outcome["completions"][rid]
            served = snap["served_token_ids"][rid]
            emitted = replay_outcome["emitted_token_ids"][rid]
            e1_pass = (
                comp["finish_reason"] == "length"
                and comp["output_token_count"] == oracle["output_length"]
                and served == oracle["output_token_ids"]
                and emitted == oracle["output_token_ids"]
                and rid in snap["completed_request_ids"]
                and replay_outcome["metrics"][rid]["token_count"]
                == oracle["output_length"]
            )
            exact_rows.append(
                {
                    "cell_id": cell_id,
                    "emitted_token_ids": emitted,
                    "expected_token_ids": oracle["output_token_ids"],
                    "family": "E1",
                    "finish_reason": comp["finish_reason"],
                    "output_token_count": comp["output_token_count"],
                    "passed": e1_pass,
                    "request_id": rid,
                    "row_id": f"E1:{cell_id}:{rid}",
                    "served_token_ids": served,
                }
            )

        if cell["comparison"] == "matched-off-path-byte-identical":
            replay_bytes = Path(replay_outcome["step_records_path"]).read_bytes()
            off_bytes = Path(off_outcome["step_records_path"]).read_bytes()
            expected_off_tokens = {
                rid: [geometry["fabricated_token_id"]]
                * oracle_map[rid]["output_length"]
                for rid in cell["request_ids"]
            }
            e2_pass = (
                replay_bytes == off_bytes
                and replay_outcome["step_records_sha256"]
                == off_outcome["step_records_sha256"]
                and replay_outcome["step_results"] == off_outcome["step_results"]
                and replay_outcome["metrics"] == off_outcome["metrics"]
                and off_outcome["emitted_token_ids"] == expected_off_tokens
            )
            exact_rows.append(
                {
                    "cell_id": cell_id,
                    "family": "E2",
                    "off_path_step_records_sha256": off_outcome["step_records_sha256"],
                    "passed": e2_pass,
                    "replay_step_records_sha256": replay_outcome["step_records_sha256"],
                    "row_id": f"E2:{cell_id}:off-path-record-stream-identity",
                    "step_records_bytes": len(replay_bytes),
                }
            )
        elif cell["comparison"] == "declared-24-vs-joined-20":
            bands = frozen["behavioral_bands"]
            for rid in ("p0", "p1"):
                joined_ttft = replay_outcome["metrics"][rid]["ttft_ps"]
                declared_ttft = off_outcome["metrics"][rid]["ttft_ps"]
                exact_rows.append(
                    {
                        "cell_id": cell_id,
                        "declared_ttft_ps": declared_ttft,
                        "delta_ps": joined_ttft - declared_ttft,
                        "family": "E3",
                        "joined_ttft_ps": joined_ttft,
                        "passed": joined_ttft == declared_ttft,
                        "request_id": rid,
                        "row_id": f"E3:{cell_id}:{rid}:wave1-ttft-invariance",
                    }
                )
            ratio_lo, ratio_hi = bands["B1_wave2_ttft_ratio"]
            delta_lo, delta_hi = bands["B1_wave2_ttft_delta_ps"]
            for rid in ("p2", "p3"):
                joined_ttft = replay_outcome["metrics"][rid]["ttft_ps"]
                declared_ttft = off_outcome["metrics"][rid]["ttft_ps"]
                ratio = joined_ttft / declared_ttft
                delta_ps = declared_ttft - joined_ttft
                passed = (ratio_lo <= ratio <= ratio_hi) and (
                    delta_lo <= delta_ps <= delta_hi
                )
                behavioral_rows.append(
                    {
                        "cell_id": cell_id,
                        "declared_ttft_ps": declared_ttft,
                        "delta_band_ps": [delta_lo, delta_hi],
                        "delta_ps": delta_ps,
                        "family": "B1",
                        "instance_id": f"B1:{cell_id}:{rid}:wave2-ttft-shift",
                        "joined_ttft_ps": joined_ttft,
                        "passed": passed,
                        "ratio": ratio,
                        "ratio_band": [ratio_lo, ratio_hi],
                        "request_id": rid,
                    }
                )

            joined_makespan = replay_outcome["final_clock_ps"]
            declared_makespan = off_outcome["final_clock_ps"]
            makespan_ratio = joined_makespan / declared_makespan
            makespan_delta = declared_makespan - joined_makespan
            m_ratio_lo, m_ratio_hi = bands["B2_makespan_ratio"]
            m_delta_lo, m_delta_hi = bands["B2_makespan_delta_ps"]
            behavioral_rows.append(
                {
                    "cell_id": cell_id,
                    "declared_makespan_ps": declared_makespan,
                    "delta_band_ps": [m_delta_lo, m_delta_hi],
                    "delta_ps": makespan_delta,
                    "family": "B2",
                    "instance_id": f"B2:{cell_id}:makespan-reduction",
                    "joined_makespan_ps": joined_makespan,
                    "passed": (m_ratio_lo <= makespan_ratio <= m_ratio_hi)
                    and (m_delta_lo <= makespan_delta <= m_delta_hi),
                    "ratio": makespan_ratio,
                    "ratio_band": [m_ratio_lo, m_ratio_hi],
                }
            )

            tpot_lo, tpot_hi = bands["B3_tpot_ratio"]
            for rid in cell["request_ids"]:
                joined_tpot = _fraction(replay_outcome["metrics"][rid]["tpot_ps"])
                declared_tpot = _fraction(off_outcome["metrics"][rid]["tpot_ps"])
                tpot_ratio = float(joined_tpot / declared_tpot)
                behavioral_rows.append(
                    {
                        "cell_id": cell_id,
                        "declared_tpot_ps": _fraction_json(declared_tpot),
                        "family": "B3",
                        "instance_id": f"B3:{cell_id}:{rid}:tpot-stability",
                        "joined_tpot_ps": _fraction_json(joined_tpot),
                        "passed": tpot_lo <= tpot_ratio <= tpot_hi,
                        "ratio": tpot_ratio,
                        "ratio_band": [tpot_lo, tpot_hi],
                        "request_id": rid,
                    }
                )

        cell_summaries.append(
            {
                "cell_id": cell_id,
                "chunked_prefill_size": cell["chunked_prefill_size"],
                "comparison": cell["comparison"],
                "max_running_requests": cell["max_running_requests"],
                "off_path": {
                    "final_clock_ps": off_outcome["final_clock_ps"],
                    "metrics": off_outcome["metrics"],
                    "mid_prompt_step_count": off_outcome["mid_prompt_step_count"],
                    "mixed_step_count": off_outcome["mixed_step_count"],
                    "step_count": len(off_outcome["step_results"]),
                    "step_records_bytes": off_outcome["step_records_bytes"],
                    "step_records_sha256": off_outcome["step_records_sha256"],
                },
                "replay": {
                    "final_clock_ps": replay_outcome["final_clock_ps"],
                    "metrics": replay_outcome["metrics"],
                    "mid_prompt_step_count": replay_outcome["mid_prompt_step_count"],
                    "mixed_step_count": replay_outcome["mixed_step_count"],
                    "step_count": len(replay_outcome["step_results"]),
                    "step_records_bytes": replay_outcome["step_records_bytes"],
                    "step_records_sha256": replay_outcome["step_records_sha256"],
                },
            }
        )

    # Four live refusal controls against a real in-process SGLang Scheduler.
    refusal_dir = args.run_dir / "refusals"
    v2_info = frozen["traces"]["v2_sglang_granite_routing"]
    v2_replay_path, v2_oracle = _prepare_joined_run(
        refusal_dir,
        trace_path=REPOSITORY_ROOT / v2_info["path"],
        trace_schema=v2_info["schema"],
        request_ids=["p0"],
        arrivals_ps={"p0": 0},
    )
    p0_input = v2_oracle["p0"]["input_token_ids"]
    refusal_specs = (
        (
            "unknown-request-id",
            "RuntimeError",
            "missing from the joined replay run",
            {
                "arrived_at_ps": 0,
                "input_token_ids": p0_input,
                "max_new_tokens": 20,
                "request_id": "unjoined-request",
            },
        ),
        (
            "mismatched-max-new-tokens",
            "RuntimeError",
            "must enter SGLang with max_new_tokens=20",
            {
                "arrived_at_ps": 0,
                "input_token_ids": p0_input,
                "max_new_tokens": 24,
                "request_id": "p0",
            },
        ),
        (
            "early-stop-token",
            "RuntimeError",
            "hits a stop token before its oracle length",
            {
                "arrived_at_ps": 0,
                "input_token_ids": p0_input,
                "max_new_tokens": 20,
                "request_id": "p0",
                "stop_token_ids": [858],
            },
        ),
        (
            "logprob-refused",
            "NotImplementedError",
            "logprob",
            {
                "arrived_at_ps": 0,
                "input_token_ids": p0_input,
                "max_new_tokens": 20,
                "request_id": "p0",
                "return_logprob": True,
            },
        ),
    )
    for control_id, expected_error, expected_substring, submission in refusal_specs:
        outcome = _invoke_child(
            {
                "arm_dir": (refusal_dir / control_id).as_posix(),
                "chunked_prefill_size": -1,
                "geometry": geometry,
                "max_running_requests": 8,
                "model_path": args.model_path.as_posix(),
                "replay_run_path": v2_replay_path.as_posix(),
                "scheduler": scheduler_cfg,
                "submissions": [submission],
            }
        )
        refused = (
            not outcome.get("ok", False)
            and outcome.get("error_type") == expected_error
            and expected_substring in str(outcome.get("message", ""))
        )
        refusal_rows.append(
            {
                "control_id": control_id,
                "expected_error_type": expected_error,
                "expected_substring": expected_substring,
                "observed_error_type": outcome.get("error_type"),
                "observed_message": outcome.get("message"),
                "passed": refused,
            }
        )

    denominators = frozen["denominators"]
    if len(exact_rows) != denominators["exact_oracle_rows"]:
        raise RuntimeError("exact-oracle denominator drifted")
    if len(behavioral_rows) != denominators["behavioral_instances"]:
        raise RuntimeError("behavioral denominator drifted")
    if len(refusal_rows) != denominators["refusal_controls"]:
        raise RuntimeError("refusal-control denominator drifted")

    all_guards_held = all(row["held"] for row in fatal_guards)
    exact_passed = sum(1 for row in exact_rows if row["passed"])
    behavioral_passed = sum(1 for row in behavioral_rows if row["passed"])
    refusals_passed = sum(1 for row in refusal_rows if row["passed"])

    if not all_guards_held:
        verdict = "VOID"
    elif (
        exact_passed == len(exact_rows)
        and behavioral_passed == len(behavioral_rows)
        and refusals_passed == len(refusal_rows)
    ):
        verdict = "PASS"
    else:
        verdict = "REFUTED"

    result = {
        "behavioral_relations": {
            "families": denominators["behavioral_families"],
            "passed": behavioral_passed,
            "rows": behavioral_rows,
            "total": len(behavioral_rows),
        },
        "cells": cell_summaries,
        "exact_oracle": {
            "passed": exact_passed,
            "rows": exact_rows,
            "total": len(exact_rows),
        },
        "fatal_guards": {
            "all_held": all_guards_held,
            "families": denominators["fatal_guard_families"],
            "held_count": sum(1 for row in fatal_guards if row["held"]),
            "rows": fatal_guards,
            "total": len(fatal_guards),
        },
        "provenance": provenance,
        "refusal_controls": {
            "passed": refusals_passed,
            "rows": refusal_rows,
            "total": len(refusal_rows),
        },
        "schema": RESULT_SCHEMA,
        "task_id": "PLAY-16",
        "verdict": verdict,
    }
    _write_json(args.run_dir / "results.json", result)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--sglang-source", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.check_only:
        _, provenance = check_registry(args, require_clean=False)
        print(json.dumps({"check_only": True, "provenance": provenance}, sort_keys=True))
        return 0
    result = run_study(args)
    print(
        json.dumps(
            {
                "behavioral": (
                    f"{result['behavioral_relations']['passed']}/"
                    f"{result['behavioral_relations']['total']}"
                ),
                "exact_oracle": (
                    f"{result['exact_oracle']['passed']}/"
                    f"{result['exact_oracle']['total']}"
                ),
                "fatal_guards_held": result["fatal_guards"]["all_held"],
                "refusal_controls": (
                    f"{result['refusal_controls']['passed']}/"
                    f"{result['refusal_controls']['total']}"
                ),
                "verdict": result["verdict"],
            },
            sort_keys=True,
        )
    )
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
