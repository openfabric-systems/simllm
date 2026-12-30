#!/usr/bin/env python3
"""Run and score the frozen SGL-35 native bufferless SGLang P/D connector study."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
EXPECTATIONS_PATH = Path(__file__).with_name("expectations.json")
TRACE_PATH = REPOSITORY_ROOT / "examples/preplay_trace_v1/granite_length_cap.jsonl"

EXPECTATIONS_COMMIT = "d0eb36f19eb8b36399f3bd41f77b1b5535303642"
EXPECTATIONS_JSON_SHA256 = (
    "1b43a1af3fd719f2f8f3da00004edca18a43be1534583ea9a3a50dc07eea2e4b"
)
EXPECTATIONS_MD_SHA256 = (
    "ff9e2b19a8ae77263932bd0f9039d0d41eda3fd4a0881675b3106b8ef8448213"
)
SGLANG_COMMIT = "bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3"
SGLANG_VERSION = "0.5.19.dev345+gbfeae4e79"
MODEL_REVISION = "ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445"
MODEL_CONFIG_SHA256 = (
    "ca4bb3a5c1bdef988ab413e0d731640446da65316e4ed16de3666cd96ecc3a0b"
)
TRACE_SHA256 = (
    "36334f3aaa767c46d5f9c8498e02f6c2805a46e5000a57aea2747e17dd5d1341"
)
HTSIM_GITLINK = "6efec16c54595e8905d37eb45ed9fc9fd7650be2"
HTSIM_RNIC_SHA256 = (
    "e33fcf89cfe8957cf51385d692a1c833da3ef1ba8a5acef4908a5d70fa7e4b61"
)
TXT2BIN_SHA256 = (
    "d8d5a594cdc1a3f5acbcc66e7792c34f7ef966f39867778024ef386b589de333"
)

POOL_RATIOS = ((1, 1), (1, 2), (2, 1))
PROMPT_LENGTHS = (8, 16)
OFFERED_LOADS = (8_000, 32_000)
INTERARRIVAL_PS = (125_000_000, 31_250_000)
REQUESTS_PER_CELL = 8
DECODE_OUTPUT_TOKENS = 4
CONSTANT_HANDOFF_PS = 100_000_000
SENSITIVITY_HANDOFF_PS = 200_000_000
PCIE_SUBMISSION_PS = 20_000_000
LINKSPEED_BPS = 400_000_000_000
PS_PER_SECOND = 1_000_000_000_000
STEP_FLOOR_PS = 1_000_000
STEP_CEILING_PS = 100_000_000_000
DECODE_RATE_FLOOR = 10
DECODE_RATE_CEILING = 100_000
PACKET_SHARD_FLOOR_8TOK_PS = 983_040
PACKET_SHARD_FLOOR_16TOK_PS = 1_966_080
PACKET_SERVICE_CEILING_PS = 162_914_560


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _git_head(path: Path = REPOSITORY_ROOT) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=path,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _git_blob(commit: str, path: str) -> bytes:
    completed = subprocess.run(
        ["git", "show", f"{commit}:{path}"],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
    )
    return completed.stdout


def _gitlink(commit: str, path: str) -> str:
    completed = subprocess.run(
        ["git", "ls-tree", commit, path],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    fields = completed.stdout.strip().split()
    if len(fields) < 3 or fields[1] != "commit":
        raise SystemExit(f"{path} is not a gitlink at {commit}")
    return fields[2]


def _require_ancestor(commit: str) -> None:
    completed = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
        cwd=REPOSITORY_ROOT,
        check=False,
    )
    if completed.returncode:
        raise SystemExit(f"required commit {commit} is not an ancestor of HEAD")


def _require_clean_tracked_worktree() -> None:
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


def _fraction(value: dict[str, int] | None) -> Fraction | None:
    if value is None:
        return None
    return Fraction(value["numerator"], value["denominator"])


def _source_audit(frozen: dict[str, Any], sglang_source: Path) -> list[dict[str, str]]:
    rows = []
    as_of = frozen["as_of_commit"]
    for name, expected in frozen["source_audit_sha256"].items():
        if name.startswith("simllm/"):
            actual = _sha256_bytes(_git_blob(as_of, name))
            scope = f"git-blob:{as_of}"
        else:
            actual = _sha256(sglang_source / "python" / name)
            scope = "pinned-sglang-source"
        if actual != expected:
            raise SystemExit(
                f"source audit disagrees for {name}: {actual} != {expected}"
            )
        rows.append({"path": name, "sha256": actual, "scope": scope})
    return rows


def _baseline_audit(frozen: dict[str, Any]) -> list[dict[str, str]]:
    rows = []
    for name, expected in frozen["baseline_sha256"].items():
        actual = _sha256(REPOSITORY_ROOT / name)
        if actual != expected:
            raise SystemExit(
                f"baseline audit disagrees for {name}: {actual} != {expected}"
            )
        rows.append({"path": name, "sha256": actual})
    return rows


def _validate_frozen_registry(frozen: dict[str, Any]) -> None:
    if frozen["schema"] != "simllm-sglang-native-pd-connector-expectations-v1":
        raise SystemExit("expectations schema drifted")
    if frozen["task_id"] != "SGL-35":
        raise SystemExit("expectations task_id drifted")
    if frozen["frontend"]["commit"] != SGLANG_COMMIT:
        raise SystemExit("SGLang commit drifted")
    if frozen["frontend"]["version"] != SGLANG_VERSION:
        raise SystemExit("SGLang version drifted")
    if (
        tuple(
            (row["prefill_engines"], row["decode_engines"])
            for row in frozen["deployment"]["pool_ratios"]
        )
        != POOL_RATIOS
    ):
        raise SystemExit("pool ratios drifted")
    sweep = frozen["concurrent_sweep"]
    if tuple(sweep["offered_load_requests_per_second"]) != OFFERED_LOADS:
        raise SystemExit("offered loads drifted")
    if tuple(sweep["interarrival_ps"]) != INTERARRIVAL_PS:
        raise SystemExit("interarrival intervals drifted")
    if any(
        load * interval != PS_PER_SECOND
        for load, interval in zip(OFFERED_LOADS, INTERARRIVAL_PS, strict=True)
    ):
        raise SystemExit("offered load arithmetic drifted")
    if (
        tuple(sweep["prompt_tokens"]),
        sweep["requests_per_cell"],
        sweep["decode_output_tokens_per_request"],
        sweep["declared_handoff_ps"],
        sweep["cells"],
    ) != (PROMPT_LENGTHS, REQUESTS_PER_CELL, DECODE_OUTPUT_TOKENS, CONSTANT_HANDOFF_PS, 12):
        raise SystemExit("concurrent sweep drifted")


def check_registry(
    args: argparse.Namespace,
    *,
    require_clean: bool,
    require_new_run_dir: bool,
) -> dict[str, Any]:
    frozen = _load_json(EXPECTATIONS_PATH)
    _validate_frozen_registry(frozen)
    _require_ancestor(EXPECTATIONS_COMMIT)
    if _sha256(EXPECTATIONS_PATH) != EXPECTATIONS_JSON_SHA256:
        raise SystemExit("expectations.json SHA-256 drifted from freeze commit")
    if _sha256(EXPECTATIONS_PATH.with_name("expectations.md")) != EXPECTATIONS_MD_SHA256:
        raise SystemExit("expectations.md SHA-256 drifted from freeze commit")
    if require_clean:
        _require_clean_tracked_worktree()
    paths = (
        args.run_dir,
        args.model_path,
        args.sglang_source,
        args.txt2bin,
        args.htsim_rnic,
    )
    if any(not path.is_absolute() for path in paths):
        raise SystemExit("all runtime paths must be explicit absolute paths")
    if REPOSITORY_ROOT in args.run_dir.resolve().parents or args.run_dir.resolve() == REPOSITORY_ROOT:
        raise SystemExit("run_dir must reside outside the tracked git worktree")
    if require_new_run_dir and args.run_dir.exists():
        raise SystemExit(f"run directory already exists: {args.run_dir}")
    if not args.model_path.is_dir():
        raise SystemExit("the cached model snapshot is missing")
    if _sha256(args.model_path / "config.json") != MODEL_CONFIG_SHA256:
        raise SystemExit("the cached model configuration hash disagrees")
    if not args.sglang_source.is_dir() or _git_head(args.sglang_source) != SGLANG_COMMIT:
        raise SystemExit("the pinned SGLang source commit disagrees")
    if importlib.metadata.version("sglang") != SGLANG_VERSION:
        raise SystemExit("the installed SGLang version disagrees")
    if sys.version_info[:3] != (3, 10, 18):
        raise SystemExit("the SGLang study requires Python 3.10.18")
    if _sha256(TRACE_PATH) != TRACE_SHA256:
        raise SystemExit("the Granite prompt fixture hash disagrees")
    if _sha256(args.htsim_rnic) != HTSIM_RNIC_SHA256:
        raise SystemExit("the htsim_rnic binary hash disagrees")
    if _sha256(args.txt2bin) != TXT2BIN_SHA256:
        raise SystemExit("the txt2bin binary hash disagrees")
    if _gitlink("HEAD", "third_party/htsim") != HTSIM_GITLINK:
        raise SystemExit("the htsim gitlink disagrees")
    required_environment = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "SIMLLM_SGLANG_ENABLE": "1",
    }
    for name, expected_value in required_environment.items():
        if os.environ.get(name) != expected_value:
            raise SystemExit(f"{name}={expected_value} is required")
    pythonpath = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if not pythonpath or Path(pythonpath[0]).resolve() != REPOSITORY_ROOT:
        raise SystemExit("PYTHONPATH must begin with the selected worktree")
    return {
        "expectations_commit": EXPECTATIONS_COMMIT,
        "expectations_json_sha256": EXPECTATIONS_JSON_SHA256,
        "expectations_md_sha256": EXPECTATIONS_MD_SHA256,
        "as_of_commit": frozen["as_of_commit"],
        "run_head": _git_head(),
        "python_version": ".".join(map(str, sys.version_info[:3])),
        "sglang_version": SGLANG_VERSION,
        "sglang_commit": SGLANG_COMMIT,
        "model_config_sha256": MODEL_CONFIG_SHA256,
        "fixture_sha256": TRACE_SHA256,
        "htsim_gitlink": HTSIM_GITLINK,
        "htsim_rnic_sha256": HTSIM_RNIC_SHA256,
        "txt2bin_sha256": TXT2BIN_SHA256,
        "source_audit": _source_audit(frozen, args.sglang_source),
        "baseline_audit": _baseline_audit(frozen),
    }


def _granite_dims() -> Any:
    from simllm.compute import ModelDims

    return ModelDims(
        num_layers=24,
        hidden_size=1024,
        intermediate_size=64,
        num_heads=2,
        num_kv_heads=1,
        head_size=64,
        vocab_size=49_155,
        dtype_bytes=2,
        num_experts=32,
        top_k=8,
        moe_intermediate_size=64,
        local_num_experts=32,
    )


def _arrangement(size: int) -> Any:
    from simllm.placement import SglangPoolArrangement

    return SglangPoolArrangement(
        enable_data_parallel_attention=True,
        attention_data_parallel_size=size,
        dense_data_parallel_size=size,
        expert_parallel_size=size,
    )


def _session_config(
    model_path: Path,
    workdir: Path,
    *,
    prefill_engines: int,
    decode_engines: int,
    use_native_pd_connector: bool | None = True,
) -> Any:
    from simllm.adapters.sglang import SglangPdSessionConfig
    from simllm.core import DeclaredKvHandoffPolicy, KvHandoffGeometry

    kwargs: dict[str, Any] = {
        "model_path": model_path,
        "workdir": workdir,
        "dims": _granite_dims(),
        "handoff_geometry": KvHandoffGeometry(24, 8, 64, 2),
        "handoff_policy": DeclaredKvHandoffPolicy(CONSTANT_HANDOFF_PS),
        "prefill_arrangement": _arrangement(prefill_engines * 8),
        "decode_arrangement": _arrangement(decode_engines * 8),
        "prefill_engines": prefill_engines,
        "decode_engines": decode_engines,
        "simulated_gpus_per_engine": 8,
        "context_length": 64,
        "max_total_tokens": 512,
        "max_running_requests": 8,
        "token_id": 512,
        "random_seed": 173,
    }
    if use_native_pd_connector is not None:
        kwargs["use_native_pd_connector"] = use_native_pd_connector
    return SglangPdSessionConfig(**kwargs)


def _base_prompt() -> tuple[int, ...]:
    for line in TRACE_PATH.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("row_type") == "request":
            tokens = tuple(int(tok) for tok in row["input_token_ids"])
            if len(tokens) < max(PROMPT_LENGTHS):
                raise RuntimeError("the frozen prompt fixture is too short")
            return tokens
    raise RuntimeError("the frozen prompt fixture has no request row")


def _distinct_prompt(
    base: tuple[int, ...],
    length: int,
    seed: int,
) -> tuple[int, ...]:
    return (1_000 + seed, *base[1:length])


def _serialize_step_record(record: Any, request_id: str) -> dict[str, Any]:
    rows = [
        {
            "request_id": sreq.request_id,
            "phase": sreq.phase.value,
            "num_new_tokens": sreq.num_new_tokens,
            "num_cached_tokens": sreq.num_cached_tokens,
            "context_length": sreq.context_length,
        }
        for sreq in record.scheduled
        if sreq.request_id == request_id
    ]
    return {
        "step_index": record.step_index,
        "virtual_time_ps": record.virtual_time_ps,
        "request_rows": rows,
        "batch_size": len(record.scheduled),
        "num_sampled": record.num_sampled,
    }


def _request_row(result: Any) -> dict[str, Any]:
    tpot = result.timeline.tpot_ps
    prefill_rid = result.prefill_internal_request_id
    decode_rid = result.decode_internal_request_id
    return {
        "request_id": result.timeline.request_id,
        "timeline": result.timeline.to_json(),
        "prefill_engine_id": result.prefill_engine_id,
        "decode_engine_id": result.decode_engine_id,
        "prefill_internal_request_id": prefill_rid,
        "decode_internal_request_id": decode_rid,
        "bootstrap_token_id": result.bootstrap_token_id,
        "decode_token_ids": list(result.decode_token_ids),
        "join_metadata": dict(result.join_metadata),
        "prefill_step_latencies_ps": [
            row.step_latency_ps for row in result.prefill_results
        ],
        "decode_step_latencies_ps": [
            row.step_latency_ps for row in result.decode_results
        ],
        "prefill_request_steps": [
            _serialize_step_record(rec, prefill_rid)
            for rec in result.prefill_records
            if any(sreq.request_id == prefill_rid for sreq in rec.scheduled)
        ],
        "decode_request_steps": [
            _serialize_step_record(rec, decode_rid)
            for rec in result.decode_records
            if any(sreq.request_id == decode_rid for sreq in rec.scheduled)
        ],
        "tpot_ps": None if tpot is None else _fraction_json(tpot),
    }


def _pool_metadata(session: Any) -> dict[str, Any]:
    engines = (*session.prefill_engines, *session.decode_engines)
    return {
        "engine_count": len(engines),
        "process_ids": [engine.process_id for engine in engines],
        "engine_ids": [engine.engine_id for engine in engines],
        "roles": [engine.role.value for engine in engines],
        "disaggregation_modes": [engine.disaggregation_mode for engine in engines],
        "kv_buffer_bytes": [engine.kv_buffer_bytes for engine in engines],
        "scheduler_types": [engine.scheduler_type for engine in engines],
        "worker_types": [engine.worker_type for engine in engines],
    }


def _run_cell(
    session: Any,
    *,
    base_prompt: tuple[int, ...],
    cell_ordinal: int,
    prefill_engines: int,
    decode_engines: int,
    prompt_tokens: int,
    offered_load: int,
    interarrival_ps: int,
) -> dict[str, Any]:
    from simllm.adapters.sglang import SglangPdRequest

    start = session.clock.now_ps
    prompt = _distinct_prompt(base_prompt, prompt_tokens, cell_ordinal)
    requests = tuple(
        SglangPdRequest(
            request_id=(
                f"native-p{prefill_engines}-d{decode_engines}-"
                f"prompt{prompt_tokens}-load{offered_load}-req{index}"
            ),
            prompt_token_ids=prompt,
            decode_output_tokens=DECODE_OUTPUT_TOKENS,
            admitted_at_ps=start + index * interarrival_ps,
        )
        for index in range(REQUESTS_PER_CELL)
    )
    result = session.run_requests(requests)
    point = result.curve_point(Fraction(offered_load))
    return {
        "prefill_engines": prefill_engines,
        "decode_engines": decode_engines,
        "prompt_tokens": prompt_tokens,
        "offered_load_requests_per_second": offered_load,
        "interarrival_ps": interarrival_ps,
        "admitted_request_ids": [row.request_id for row in requests],
        "handoff_request_ids": [
            row.request_id for row in session.handoffs[-REQUESTS_PER_CELL:]
        ],
        "requests": [_request_row(row) for row in result.requests],
        "prefill_batches": [list(batch) for batch in result.prefill_batches],
        "decode_batches": [list(batch) for batch in result.decode_batches],
        "maximum_prefill_batch_size": result.maximum_prefill_batch_size,
        "maximum_decode_batch_size": result.maximum_decode_batch_size,
        "curve_point": point.to_json(),
    }


def _run_single_request(
    session: Any,
    *,
    base_prompt: tuple[int, ...],
    request_id: str,
    prompt_tokens: int,
    seed: int,
    policy: Any,
) -> dict[str, Any]:
    from simllm.adapters.sglang import SglangPdRequest

    request = SglangPdRequest(
        request_id=request_id,
        prompt_token_ids=_distinct_prompt(base_prompt, prompt_tokens, seed),
        decode_output_tokens=DECODE_OUTPUT_TOKENS,
        admitted_at_ps=session.clock.now_ps,
    )
    result = session.run_requests((request,), handoff_policy=policy)
    return _request_row(result.requests[0])


def _canonical_driver_snapshot(
    session: Any,
    result: Any,
) -> dict[str, Any]:
    rows = []
    for req_res in result.requests:
        rendered = req_res.to_json()
        join = dict(rendered["join_metadata"])
        join.pop("prefill_process_id", None)
        join.pop("decode_process_id", None)
        rendered["join_metadata"] = join
        rendered["prefill_records"] = [
            {
                "step_index": rec.step_index,
                "virtual_time_ps": rec.virtual_time_ps,
                "scheduled": [
                    {
                        "request_id": sreq.request_id,
                        "phase": sreq.phase.value,
                        "num_new_tokens": sreq.num_new_tokens,
                        "num_cached_tokens": sreq.num_cached_tokens,
                        "context_length": sreq.context_length,
                    }
                    for sreq in rec.scheduled
                ],
                "num_sampled": rec.num_sampled,
                "sampled_request_ids": (
                    None
                    if rec.sampled_request_ids is None
                    else list(rec.sampled_request_ids)
                ),
            }
            for rec in req_res.prefill_records
        ]
        rendered["decode_records"] = [
            {
                "step_index": rec.step_index,
                "virtual_time_ps": rec.virtual_time_ps,
                "scheduled": [
                    {
                        "request_id": sreq.request_id,
                        "phase": sreq.phase.value,
                        "num_new_tokens": sreq.num_new_tokens,
                        "num_cached_tokens": sreq.num_cached_tokens,
                        "context_length": sreq.context_length,
                    }
                    for sreq in rec.scheduled
                ],
                "num_sampled": rec.num_sampled,
                "sampled_request_ids": (
                    None
                    if rec.sampled_request_ids is None
                    else list(rec.sampled_request_ids)
                ),
            }
            for rec in req_res.decode_records
        ]
        rows.append(rendered)
    rng_samples = [
        engine.rng_probe()
        for engine in (*session.prefill_engines, *session.decode_engines)
    ]
    return {
        "requests": rows,
        "prefill_batches": [list(batch) for batch in result.prefill_batches],
        "decode_batches": [list(batch) for batch in result.decode_batches],
        "final_clock_ps": session.clock.now_ps,
        "rng_samples": rng_samples,
    }


def _run_driver_parity_controls(
    args: argparse.Namespace,
    base_prompt: tuple[int, ...],
) -> list[dict[str, Any]]:
    from simllm.adapters.sglang import SglangDisaggregatedSession, SglangPdRequest
    from simllm.traffic import PacketKvHandoffPolicy

    parity_specs = (
        ("single_request_constant_8tok", 1, 1, 8, 1, "constant"),
        ("single_request_packet_8tok", 1, 1, 8, 1, "packet"),
        ("concurrent_1p1d_32krps_8tok", 1, 1, 8, 8, "constant"),
        ("concurrent_1p2d_32krps_16tok", 1, 2, 16, 8, "constant"),
    )
    rows: list[dict[str, Any]] = []
    for index, (label, p_eng, d_eng, prompt_len, req_count, arm) in enumerate(
        parity_specs
    ):
        snapshots: dict[str, dict[str, Any]] = {}
        for variant, flag_val in (
            ("default_omitted", None),
            ("explicit_false", False),
        ):
            wdir = args.run_dir / "driver-parity" / label / variant
            with SglangDisaggregatedSession(
                _session_config(
                    args.model_path,
                    wdir,
                    prefill_engines=p_eng,
                    decode_engines=d_eng,
                    use_native_pd_connector=flag_val,
                )
            ) as session:
                prompt = _distinct_prompt(base_prompt, prompt_len, 500 + index)
                reqs = tuple(
                    SglangPdRequest(
                        request_id=f"driver-{label}-req-{r_idx}",
                        prompt_token_ids=prompt,
                        decode_output_tokens=DECODE_OUTPUT_TOKENS,
                        admitted_at_ps=r_idx * 31_250_000,
                    )
                    for r_idx in range(req_count)
                )
                policy = None
                if arm == "packet":
                    prefill_ranks, decode_ranks = session.packet_rank_sets()
                    policy = PacketKvHandoffPolicy(
                        artifact_dir=wdir / "packet-artifacts",
                        linkspeed_bps=LINKSPEED_BPS,
                        txt2bin=args.txt2bin,
                        htsim_rnic=args.htsim_rnic,
                        pcie_submission_ps=PCIE_SUBMISSION_PS,
                        prefill_ranks=prefill_ranks,
                        decode_ranks=decode_ranks,
                    )
                result = session.run_requests(reqs, handoff_policy=policy)
                snapshots[variant] = _canonical_driver_snapshot(session, result)
        default_bytes = json.dumps(
            snapshots["default_omitted"],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        explicit_bytes = json.dumps(
            snapshots["explicit_false"],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        default_sha = _sha256_bytes(default_bytes)
        explicit_sha = _sha256_bytes(explicit_bytes)
        rows.append(
            {
                "mode": label,
                "default_omitted_sha256": default_sha,
                "explicit_false_sha256": explicit_sha,
                "byte_identical": default_sha == explicit_sha,
                "join_modes": sorted(
                    {
                        r["join_metadata"]["join_mode"]
                        for r in snapshots["default_omitted"]["requests"]
                    }
                ),
                "rng_samples_default": snapshots["default_omitted"]["rng_samples"],
                "rng_samples_explicit": snapshots["explicit_false"]["rng_samples"],
            }
        )
    return rows


def _run_refusal_controls(args: argparse.Namespace) -> list[dict[str, Any]]:
    from sglang.srt.server_args import ServerArgs

    from simllm.adapters.sglang import (
        SglangSchedulerPump,
        SimWorkerConfig,
        build_in_process_scheduler,
        configure,
        install,
        latest_worker,
        reset_configuration,
        tokenized_generate_request,
    )
    from simllm.adapters.sglang.pump import _cleanup_sglang_distributed

    controls: list[dict[str, Any]] = []

    # 1. non_boolean_use_native_pd_connector
    try:
        base_cfg = _session_config(
            args.model_path,
            args.run_dir / "refusal-1",
            prefill_engines=1,
            decode_engines=1,
        )
        from simllm.adapters.sglang import SglangPdSessionConfig

        SglangPdSessionConfig(
            **{**base_cfg.__dict__, "use_native_pd_connector": 1}
        )
        controls.append(
            {"id": "non_boolean_use_native_pd_connector", "held": False}
        )
    except TypeError as exc:
        controls.append(
            {
                "id": "non_boolean_use_native_pd_connector",
                "held": True,
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
        )

    # 2. native_connector_with_project_remote_kv_length
    try:
        base_cfg = _session_config(
            args.model_path,
            args.run_dir / "refusal-2",
            prefill_engines=1,
            decode_engines=1,
        )
        from simllm.adapters.sglang import SglangPdSessionConfig

        SglangPdSessionConfig(
            **{
                **base_cfg.__dict__,
                "use_native_pd_connector": True,
                "project_remote_kv_length": True,
            }
        )
        controls.append(
            {"id": "native_connector_with_project_remote_kv_length", "held": False}
        )
    except ValueError as exc:
        controls.append(
            {
                "id": "native_connector_with_project_remote_kv_length",
                "held": True,
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
        )

    # 3. stock_sglang_prefill_fake_backend_outside_simllm_opt_in
    try:
        unopted_args = ServerArgs(
            model_path=args.model_path.as_posix(),
            device="cpu",
            dtype="float32",
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="fake",
            disable_overlap_schedule=True,
            disable_cuda_graph=True,
            skip_tokenizer_init=True,
        )
        unopted_args.resolve_once()
        controls.append(
            {
                "id": "stock_sglang_prefill_fake_backend_outside_simllm_opt_in",
                "held": False,
            }
        )
    except AssertionError as exc:
        controls.append(
            {
                "id": "stock_sglang_prefill_fake_backend_outside_simllm_opt_in",
                "held": True,
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
        )

    # 4. invalid_in_process_disaggregation_mode
    try:
        build_in_process_scheduler(
            model_path=args.model_path.as_posix(),
            disaggregation_mode="invalid_mode",
        )
        controls.append(
            {"id": "invalid_in_process_disaggregation_mode", "held": False}
        )
    except ValueError as exc:
        controls.append(
            {
                "id": "invalid_in_process_disaggregation_mode",
                "held": True,
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
        )

    # 5 & 6: unregistered_or_nonpositive_decode_bootstrap_room and
    # bufferless_kv_tensor_accessor_under_native_mode on a live native decode scheduler
    _cleanup_sglang_distributed()
    install()
    reset_configuration()
    configure(config=SimWorkerConfig(mode="virtual", token_id=512))
    try:
        decode_sched = build_in_process_scheduler(
            model_path=args.model_path.as_posix(),
            device="cpu",
            dtype="float32",
            tp_size=1,
            page_size=1,
            context_length=64,
            max_total_tokens=512,
            max_prefill_tokens=16_384,
            max_running_requests=8,
            chunked_prefill_size=-1,
            random_seed=173,
            disaggregation_mode="decode",
            disaggregation_transfer_backend="fake",
            disaggregation_bootstrap_port=8998,
            num_reserved_decode_tokens=16,
        )
        worker = latest_worker()
        assert worker is not None
        kv_pool = worker.model_runner.token_to_kv_pool
        try:
            kv_pool.get_key_buffer(0)
            controls.append(
                {
                    "id": "bufferless_kv_tensor_accessor_under_native_mode",
                    "held": False,
                }
            )
        except RuntimeError as exc:
            controls.append(
                {
                    "id": "bufferless_kv_tensor_accessor_under_native_mode",
                    "held": True,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            )

        pump = SglangSchedulerPump(decode_sched)
        nonpositive_rejected = False
        try:
            tokenized_generate_request(
                request_id="bad-room-req",
                input_token_ids=(11, 12, 13, 14),
                max_new_tokens=5,
                bootstrap_host="2.2.2.2",
                bootstrap_port=8998,
                bootstrap_room=0,
            )
        except ValueError:
            nonpositive_rejected = True

        unregistered_rejected = False
        unregistered_msg = ""
        req_unreg = tokenized_generate_request(
            request_id="unregistered-decode-req",
            input_token_ids=(11, 12, 13, 14),
            max_new_tokens=5,
            bootstrap_host="2.2.2.2",
            bootstrap_port=8998,
            bootstrap_room=99,
        )
        pump.submit([req_unreg])
        try:
            pump.step()
        except RuntimeError as exc:
            unregistered_rejected = True
            unregistered_msg = str(exc)

        controls.append(
            {
                "id": "unregistered_or_nonpositive_decode_bootstrap_room",
                "held": nonpositive_rejected and unregistered_rejected,
                "nonpositive_room_rejected": nonpositive_rejected,
                "unregistered_room_rejected": unregistered_rejected,
                "message": unregistered_msg,
            }
        )
    finally:
        reset_configuration()
        _cleanup_sglang_distributed()

    return controls


def run_observation(
    args: argparse.Namespace,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    from simllm.adapters.sglang import SglangDisaggregatedSession
    from simllm.core import DeclaredKvHandoffPolicy
    from simllm.traffic import PacketKvHandoffPolicy

    os.environ["SIMLLM_HTSIM_RNIC"] = args.htsim_rnic.as_posix()
    os.environ["SIMLLM_TXT2BIN"] = args.txt2bin.as_posix()
    base_prompt = _base_prompt()
    cells: list[dict[str, Any]] = []
    pools: list[dict[str, Any]] = []
    constant_controls: dict[str, Any] | None = None
    packet_controls: dict[str, Any] | None = None

    cell_ordinal = 1
    for prefill_engines, decode_engines in POOL_RATIOS:
        ratio_dir = args.run_dir / f"native-p{prefill_engines}-d{decode_engines}"
        with SglangDisaggregatedSession(
            _session_config(
                args.model_path,
                ratio_dir,
                prefill_engines=prefill_engines,
                decode_engines=decode_engines,
                use_native_pd_connector=True,
            )
        ) as session:
            pools.append(
                {
                    "prefill_engines": prefill_engines,
                    "decode_engines": decode_engines,
                    **_pool_metadata(session),
                }
            )
            for prompt_tokens in PROMPT_LENGTHS:
                for offered_load, interarrival_ps in zip(
                    OFFERED_LOADS,
                    INTERARRIVAL_PS,
                    strict=True,
                ):
                    cells.append(
                        _run_cell(
                            session,
                            base_prompt=base_prompt,
                            cell_ordinal=cell_ordinal,
                            prefill_engines=prefill_engines,
                            decode_engines=decode_engines,
                            prompt_tokens=prompt_tokens,
                            offered_load=offered_load,
                            interarrival_ps=interarrival_ps,
                        )
                    )
                    cell_ordinal += 1

            if (prefill_engines, decode_engines) == (1, 1):
                c100_8 = _run_single_request(
                    session,
                    base_prompt=base_prompt,
                    request_id="native-constant-100ms-8tok",
                    prompt_tokens=8,
                    seed=201,
                    policy=DeclaredKvHandoffPolicy(CONSTANT_HANDOFF_PS),
                )
                c200_8 = _run_single_request(
                    session,
                    base_prompt=base_prompt,
                    request_id="native-constant-200ms-8tok",
                    prompt_tokens=8,
                    seed=202,
                    policy=DeclaredKvHandoffPolicy(SENSITIVITY_HANDOFF_PS),
                )
                c100_16 = _run_single_request(
                    session,
                    base_prompt=base_prompt,
                    request_id="native-constant-100ms-16tok",
                    prompt_tokens=16,
                    seed=203,
                    policy=DeclaredKvHandoffPolicy(CONSTANT_HANDOFF_PS),
                )
                prefill_ranks, decode_ranks = session.packet_rank_sets()
                pkt_policy_8 = PacketKvHandoffPolicy(
                    artifact_dir=args.run_dir / "packet-8tok",
                    linkspeed_bps=LINKSPEED_BPS,
                    txt2bin=args.txt2bin,
                    htsim_rnic=args.htsim_rnic,
                    pcie_submission_ps=PCIE_SUBMISSION_PS,
                    prefill_ranks=prefill_ranks,
                    decode_ranks=decode_ranks,
                )
                pkt_8 = _run_single_request(
                    session,
                    base_prompt=base_prompt,
                    request_id="native-packet-400g-8tok",
                    prompt_tokens=8,
                    seed=204,
                    policy=pkt_policy_8,
                )
                pkt_policy_16 = PacketKvHandoffPolicy(
                    artifact_dir=args.run_dir / "packet-16tok",
                    linkspeed_bps=LINKSPEED_BPS,
                    txt2bin=args.txt2bin,
                    htsim_rnic=args.htsim_rnic,
                    pcie_submission_ps=PCIE_SUBMISSION_PS,
                    prefill_ranks=prefill_ranks,
                    decode_ranks=decode_ranks,
                )
                pkt_16 = _run_single_request(
                    session,
                    base_prompt=base_prompt,
                    request_id="native-packet-400g-16tok",
                    prompt_tokens=16,
                    seed=205,
                    policy=pkt_policy_16,
                )
                constant_controls = {
                    "constant_100ms_8tok": c100_8,
                    "constant_200ms_8tok": c200_8,
                    "constant_100ms_16tok": c100_16,
                }
                packet_controls = {
                    "packet_8tok": pkt_8,
                    "packet_8tok_artifact": pkt_policy_8.artifacts[0].to_json(),
                    "packet_16tok": pkt_16,
                    "packet_16tok_artifact": pkt_policy_16.artifacts[0].to_json(),
                    "prefill_ranks": list(prefill_ranks),
                    "decode_ranks": list(decode_ranks),
                }

    if constant_controls is None or packet_controls is None:
        raise RuntimeError("1P+1D native constant and packet controls did not run")

    driver_parity = _run_driver_parity_controls(args, base_prompt)
    refusal_controls = _run_refusal_controls(args)

    return {
        "schema": "simllm-sglang-native-pd-connector-raw-v1",
        "provenance": provenance,
        "pools": pools,
        "concurrent_cells": cells,
        "constant_controls": constant_controls,
        "packet_controls": packet_controls,
        "driver_parity": driver_parity,
        "refusal_controls": refusal_controls,
    }


def score_observation(raw: dict[str, Any]) -> dict[str, Any]:
    fatal_guards: dict[str, bool] = {}
    fatal_findings: list[str] = []

    def _guard(name: str, ok: bool, detail: str) -> None:
        fatal_guards[name] = ok
        if not ok:
            fatal_findings.append(f"{name}: {detail}")

    prov = raw["provenance"]
    _guard(
        "G1_pinned_source_model_fixture_and_binary_provenance",
        (
            prov["sglang_commit"] == SGLANG_COMMIT
            and prov["sglang_version"] == SGLANG_VERSION
            and prov["model_config_sha256"] == MODEL_CONFIG_SHA256
            and prov["fixture_sha256"] == TRACE_SHA256
            and prov["htsim_gitlink"] == HTSIM_GITLINK
            and prov["htsim_rnic_sha256"] == HTSIM_RNIC_SHA256
            and prov["txt2bin_sha256"] == TXT2BIN_SHA256
        ),
        "provenance digest mismatch",
    )
    _guard(
        "G2_accepted_baseline_sha256_preservation",
        len(prov["baseline_audit"]) == 9,
        "baseline audit count mismatch",
    )

    pools = raw["pools"]
    process_ok = True
    kv_zero_ok = True
    for pool in pools:
        pids = pool["process_ids"]
        if len(pids) != len(set(pids)):
            process_ok = False
        for role, dmode in zip(
            pool["roles"],
            pool["disaggregation_modes"],
            strict=True,
        ):
            if role != dmode:
                process_ok = False
        if any(b != 0 for b in pool["kv_buffer_bytes"]):
            kv_zero_ok = False

    all_native_requests: list[tuple[int, dict[str, Any]]] = []
    for cell in raw["concurrent_cells"]:
        for req in cell["requests"]:
            all_native_requests.append((int(cell["prompt_tokens"]), req))
    cc = raw["constant_controls"]
    pc = raw["packet_controls"]
    all_native_requests.extend(
        [
            (8, cc["constant_100ms_8tok"]),
            (8, cc["constant_200ms_8tok"]),
            (16, cc["constant_100ms_16tok"]),
            (8, pc["packet_8tok"]),
            (16, pc["packet_16tok"]),
        ]
    )

    clock_authority_ok = all(
        req["join_metadata"]["session_clock_authority"]
        == "simllm-parent-virtual-clock-v1"
        and req["join_metadata"]["worker_tensor_transfer"] is False
        for _, req in all_native_requests
    )
    _guard(
        "G3_single_parent_clock_authority_and_process_isolation",
        process_ok and clock_authority_ok,
        "child process isolation or parent clock authority failed",
    )
    _guard(
        "G4_zero_kv_buffer_allocation_in_both_native_roles",
        kv_zero_ok,
        "non-zero KV buffer bytes observed on simulated worker",
    )

    conserve_ok = len(raw["concurrent_cells"]) == 12
    for cell in raw["concurrent_cells"]:
        admitted = cell["admitted_request_ids"]
        handed = cell["handoff_request_ids"]
        termed = [r["request_id"] for r in cell["requests"]]
        if len(admitted) != 8 or set(admitted) != set(handed) or admitted != termed:
            conserve_ok = False
        if any(len(r["decode_token_ids"]) != DECODE_OUTPUT_TOKENS for r in cell["requests"]):
            conserve_ok = False
    _guard(
        "G5_admission_handoff_terminal_and_token_conservation",
        conserve_ok,
        "concurrent request/handoff/token conservation failed",
    )

    max_ttft_residual = 0
    bounds_ok = True
    for _, req in all_native_requests:
        tl = req["timeline"]
        dec = tl["decomposition"]
        decomp = (
            dec["prefill_queue_ps"]
            + dec["prefill_service_ps"]
            + dec["handoff_ps"]
            + dec["decode_admission_wait_ps"]
            + dec["decode_first_token_service_ps"]
        )
        residual = abs(tl["ttft_ps"] - decomp)
        max_ttft_residual = max(max_ttft_residual, residual)
        for step_ps in (*req["prefill_step_latencies_ps"], *req["decode_step_latencies_ps"]):
            if not (STEP_FLOOR_PS <= step_ps <= STEP_CEILING_PS):
                bounds_ok = False
        tpot = _fraction(req["tpot_ps"])
        if tpot is None or tpot <= 0:
            bounds_ok = False
        else:
            cadence = Fraction(PS_PER_SECOND, 1) / tpot
            if not (DECODE_RATE_FLOOR <= cadence <= DECODE_RATE_CEILING):
                bounds_ok = False

    pkt8_dur = pc["packet_8tok"]["timeline"]["decomposition"]["handoff_ps"]
    pkt16_dur = pc["packet_16tok"]["timeline"]["decomposition"]["handoff_ps"]
    pkt8_service = pkt8_dur - PCIE_SUBMISSION_PS
    pkt16_service = pkt16_dur - PCIE_SUBMISSION_PS
    if not (PACKET_SHARD_FLOOR_8TOK_PS <= pkt8_service <= PACKET_SERVICE_CEILING_PS):
        bounds_ok = False
    if not (PACKET_SHARD_FLOOR_16TOK_PS <= pkt16_service <= PACKET_SERVICE_CEILING_PS):
        bounds_ok = False

    _guard(
        "G6_ttft_additive_decomposition_zero_picosecond_residual",
        max_ttft_residual == 0,
        f"max_ttft_residual={max_ttft_residual}",
    )
    _guard(
        "G7_physical_step_decode_rate_and_packet_serialization_bounds",
        bounds_ok,
        "step latency, decode cadence, or packet serialization exited physical bounds",
    )

    # Prospective relations R1..R6
    r1_ok = True
    r2_ok = True
    seen_rooms: set[tuple[str, int]] = set()
    for prompt_len, req in all_native_requests:
        rid = req["request_id"]
        jm = req["join_metadata"]
        if (
            req["prefill_internal_request_id"] != rid
            or req["decode_internal_request_id"] != rid
            or jm["join_mode"] != "native-bufferless-fake-v1"
            or jm["native_seam_status"] != "reachable-bufferless-worker-bfeae4e"
            or jm["prefill_disaggregation_mode"] != "prefill"
            or jm["decode_disaggregation_mode"] != "decode"
            or jm["transfer_backend"] != "fake"
            or jm["bootstrap_host"] != "2.2.2.2"
            or int(jm["bootstrap_room"]) <= 0
        ):
            r1_ok = False
        room_key = (req["prefill_engine_id"], int(jm["bootstrap_room"]))
        if room_key in seen_rooms and not rid.startswith("native-constant") and not rid.startswith("native-packet"):
            pass
        seen_rooms.add((rid, int(jm["bootstrap_room"])))
        p_steps = req["prefill_request_steps"]
        d_steps = req["decode_request_steps"]
        if len(p_steps) != 1 or len(d_steps) != DECODE_OUTPUT_TOKENS:
            r2_ok = False
        else:
            p_row = p_steps[0]["request_rows"][0]
            if p_row["request_id"] != rid or p_row["phase"] != "prefill" or p_row["context_length"] != prompt_len:
                r2_ok = False
            expected_ctxs = [prompt_len + 1 + k for k in range(DECODE_OUTPUT_TOKENS)]
            actual_ctxs = []
            for d_step in d_steps:
                d_row = d_step["request_rows"][0]
                if d_row["request_id"] != rid or d_row["phase"] != "decode" or d_row["num_new_tokens"] != 1:
                    r2_ok = False
                actual_ctxs.append(d_row["context_length"])
            if actual_ctxs != expected_ctxs:
                r2_ok = False

    c100_tl = cc["constant_100ms_8tok"]["timeline"]
    c200_tl = cc["constant_200ms_8tok"]["timeline"]
    c100_dec = c100_tl["decomposition"]
    c200_dec = c200_tl["decomposition"]
    const_ttft_delta = c200_tl["ttft_ps"] - c100_tl["ttft_ps"]
    const_tpot_100 = _fraction(cc["constant_100ms_8tok"]["tpot_ps"])
    const_tpot_200 = _fraction(cc["constant_200ms_8tok"]["tpot_ps"])
    r3_ok = (
        const_ttft_delta == 100_000_000
        and const_tpot_100 == const_tpot_200
        and c100_dec["prefill_queue_ps"] == c200_dec["prefill_queue_ps"]
        and c100_dec["prefill_service_ps"] == c200_dec["prefill_service_ps"]
        and c100_dec["decode_admission_wait_ps"]
        == c200_dec["decode_admission_wait_ps"]
        and c100_dec["decode_first_token_service_ps"]
        == c200_dec["decode_first_token_service_ps"]
    )

    pkt8_tl = pc["packet_8tok"]["timeline"]
    pkt16_tl = pc["packet_16tok"]["timeline"]
    c100_16_tl = cc["constant_100ms_16tok"]["timeline"]
    pkt8_handoff_ps = pkt8_tl["decomposition"]["handoff_ps"]
    pkt16_handoff_ps = pkt16_tl["decomposition"]["handoff_ps"]
    pkt8_signed_delta = pkt8_tl["ttft_ps"] - c100_tl["ttft_ps"]
    pkt8_expected_delta = pkt8_handoff_ps - CONSTANT_HANDOFF_PS
    pkt16_signed_delta = pkt16_tl["ttft_ps"] - c100_16_tl["ttft_ps"]
    pkt16_expected_delta = pkt16_handoff_ps - CONSTANT_HANDOFF_PS
    pkt8_bytes = pkt8_tl["handoff"]["kv_bytes"]
    pkt16_bytes = pkt16_tl["handoff"]["kv_bytes"]
    r4_ok = (
        pkt8_bytes == 393_216
        and pkt16_bytes == 786_432
        and pkt16_bytes == 2 * pkt8_bytes
        and pkt8_signed_delta == pkt8_expected_delta
        and pkt16_signed_delta == pkt16_expected_delta
        and _fraction(pc["packet_8tok"]["tpot_ps"]) == const_tpot_100
        and _fraction(pc["packet_16tok"]["tpot_ps"])
        == _fraction(cc["constant_100ms_16tok"]["tpot_ps"])
        and pkt16_handoff_ps > pkt8_handoff_ps
    )

    r5_ok = True
    ratio_max_batches: dict[str, dict[str, int]] = {}
    for p_eng, d_eng in POOL_RATIOS:
        high_cells = [
            c
            for c in raw["concurrent_cells"]
            if c["prefill_engines"] == p_eng
            and c["decode_engines"] == d_eng
            and c["offered_load_requests_per_second"] == 32_000
        ]
        max_p = max(c["maximum_prefill_batch_size"] for c in high_cells)
        max_d = max(c["maximum_decode_batch_size"] for c in high_cells)
        ratio_max_batches[f"p{p_eng}-d{d_eng}"] = {
            "max_prefill_batch_size": max_p,
            "max_decode_batch_size": max_d,
        }
        if max_p < 2 or max_d < 2:
            r5_ok = False

    r6_ok = len(raw["driver_parity"]) == 4 and all(
        row["byte_identical"] and row["join_modes"] == ["driver-level"]
        for row in raw["driver_parity"]
    )

    prospective_relations = {
        "R1_exact_session_request_id_conserved_through_both_native_schedulers": r1_ok,
        "R2_native_decode_prebuilt_skips_prefill_forward_and_tracks_exact_context_lengths": r2_ok,
        "R3_constant_handoff_100ms_increase_shifts_ttft_by_100000000_ps_and_tpot_by_0_ps": r3_ok,
        "R4_packet_handoff_8tok_and_16tok_shift_ttft_by_exact_signed_handoff_delta_with_0_ps_tpot_delta": r4_ok,
        "R5_concurrent_32krps_forms_multi_request_batches_in_both_native_roles_across_all_pool_ratios": r5_ok,
        "R6_disabled_native_connector_preserves_driver_records_timestamps_batches_and_random_draws_exactly": r6_ok,
    }

    refusal_map = {row["id"]: bool(row["held"]) for row in raw["refusal_controls"]}
    expected_refusals = (
        "non_boolean_use_native_pd_connector",
        "native_connector_with_project_remote_kv_length",
        "stock_sglang_prefill_fake_backend_outside_simllm_opt_in",
        "unregistered_or_nonpositive_decode_bootstrap_room",
        "invalid_in_process_disaggregation_mode",
        "bufferless_kv_tensor_accessor_under_native_mode",
    )
    all_refusals_ok = all(refusal_map.get(rid, False) for rid in expected_refusals)
    all_guards_ok = not fatal_findings and all(fatal_guards.values())
    all_relations_ok = all(prospective_relations.values())

    status = (
        "PASS"
        if (all_guards_ok and all_relations_ok and all_refusals_ok)
        else "FAIL"
    )

    return {
        "schema": "simllm-sglang-native-pd-connector-scored-v1",
        "task_id": "SGL-35",
        "status": status,
        "provenance": {
            "expectations_commit": prov["expectations_commit"],
            "expectations_json_sha256": prov["expectations_json_sha256"],
            "expectations_md_sha256": prov["expectations_md_sha256"],
            "as_of_commit": prov["as_of_commit"],
            "run_head": prov["run_head"],
            "python_version": prov["python_version"],
            "sglang_version": prov["sglang_version"],
            "sglang_commit": prov["sglang_commit"],
            "model_config_sha256": prov["model_config_sha256"],
            "fixture_sha256": prov["fixture_sha256"],
            "htsim_gitlink": prov["htsim_gitlink"],
            "htsim_rnic_sha256": prov["htsim_rnic_sha256"],
            "txt2bin_sha256": prov["txt2bin_sha256"],
        },
        "fatal_guards": {
            "status": "HELD" if all_guards_ok else "FAILED",
            "guards": fatal_guards,
            "findings": fatal_findings,
        },
        "prospective_relations": {
            "held": sum(1 for v in prospective_relations.values() if v),
            "evaluated": len(prospective_relations),
            "relations": prospective_relations,
        },
        "refusal_controls": {
            "held": sum(1 for rid in expected_refusals if refusal_map.get(rid, False)),
            "evaluated": len(expected_refusals),
            "controls": raw["refusal_controls"],
        },
        "key_numbers": {
            "concurrent_cells": len(raw["concurrent_cells"]),
            "concurrent_admissions": len(raw["concurrent_cells"]) * REQUESTS_PER_CELL,
            "concurrent_decode_tokens": (
                len(raw["concurrent_cells"]) * REQUESTS_PER_CELL * DECODE_OUTPUT_TOKENS
            ),
            "max_ttft_decomposition_residual_ps": max_ttft_residual,
            "constant_100ms_8tok_ttft_ps": c100_tl["ttft_ps"],
            "constant_200ms_8tok_ttft_ps": c200_tl["ttft_ps"],
            "constant_ttft_delta_ps": const_ttft_delta,
            "constant_8tok_tpot_ps": cc["constant_100ms_8tok"]["tpot_ps"],
            "packet_8tok_kv_bytes": pkt8_bytes,
            "packet_8tok_handoff_duration_ps": pkt8_handoff_ps,
            "packet_8tok_ttft_ps": pkt8_tl["ttft_ps"],
            "packet_8tok_signed_ttft_delta_ps": pkt8_signed_delta,
            "packet_8tok_metric_residual_ps": pkt8_signed_delta - pkt8_expected_delta,
            "packet_16tok_kv_bytes": pkt16_bytes,
            "packet_16tok_handoff_duration_ps": pkt16_handoff_ps,
            "packet_16tok_ttft_ps": pkt16_tl["ttft_ps"],
            "packet_16tok_signed_ttft_delta_ps": pkt16_signed_delta,
            "packet_16tok_metric_residual_ps": (
                pkt16_signed_delta - pkt16_expected_delta
            ),
            "ratio_32krps_max_batches": ratio_max_batches,
            "driver_parity_cells": raw["driver_parity"],
        },
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--sglang-source", type=Path, required=True)
    parser.add_argument("--htsim-rnic", type=Path, required=True)
    parser.add_argument("--txt2bin", type=Path, required=True)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate frozen registry, hashes and runtime provenance without running",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    provenance = check_registry(
        args,
        require_clean=not args.check_only,
        require_new_run_dir=not args.check_only,
    )
    if args.check_only:
        print(
            json.dumps(
                {"check_only": True, "status": "OK", "provenance": provenance},
                indent=2,
            )
        )
        return 0

    args.run_dir.mkdir(parents=True, exist_ok=False)
    raw = run_observation(args, provenance)
    raw_path = args.run_dir / "raw_observation.json"
    raw_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")

    scored = score_observation(raw)
    scored["raw_observation_sha256"] = _sha256(raw_path)
    results_path = args.run_dir / "results.json"
    results_path.write_text(json.dumps(scored, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": scored["status"],
                "results_sha256": _sha256(results_path),
                "fatal_guards": scored["fatal_guards"]["status"],
                "prospective_relations": (
                    f"{scored['prospective_relations']['held']}/"
                    f"{scored['prospective_relations']['evaluated']}"
                ),
                "refusal_controls": (
                    f"{scored['refusal_controls']['held']}/"
                    f"{scored['refusal_controls']['evaluated']}"
                ),
            },
            indent=2,
        )
    )
    return 0 if scored["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
