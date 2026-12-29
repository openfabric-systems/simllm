"""Run the frozen SGL-36 SGLang disaggregated load-throughput and load-delay study."""

from __future__ import annotations

import argparse
import concurrent.futures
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

STUDY_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = STUDY_DIR.parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from examples.sglang_pd_load_surface_v1.sglang_service_model import (
    HANDOFF_PS,
    HELD_OUT_LOADS,
    MAX_BATCH_SIZE,
    OFFERED_LOADS,
    OUTPUT_TOKENS,
    POOL_RATIOS,
    PROMPT_LENGTHS,
    PS_PER_SECOND,
    REQUESTS_PER_CELL,
    direction,
    fraction_from_json,
    fraction_json,
    load_surface_points,
    quantile_median_fraction,
    quantile_median_ps,
    quantile_p95_fraction,
    quantile_p95_ps,
)

EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
TRACE_PATH = REPOSITORY_ROOT / "examples/preplay_trace_v1/granite_length_cap.jsonl"
SURFACE_PATH = REPOSITORY_ROOT / "examples/pd_session_load_delay_v1/surface.json"
FORBIDDEN_CANDIDATE_PATH = (
    REPOSITORY_ROOT
    / "examples/hopper_kernel_cycle_candidate_v1/candidate-record.json"
)

EXPECTATIONS_COMMIT = "51994fe995c7a436dfb73b674006f9c0601dc3ad"
EXPECTATIONS_SHA256 = "c1158d1df4023fb9674e1464b9310df007ad2b70cf4c79652017b654dcedfea3"
SURFACE_SHA256 = "26fc547d8b47ccec7108872e05fbedfe71ebb6229b88799ca254089d3f2b6e9d"
SGLANG_COMMIT = "bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3"
SGLANG_VERSION = "0.5.19.dev345+gbfeae4e79"
MODEL_REVISION = "ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445"
MODEL_CONFIG_SHA256 = "ca4bb3a5c1bdef988ab413e0d731640446da65316e4ed16de3666cd96ecc3a0b"
TRACE_SHA256 = "36334f3aaa767c46d5f9c8498e02f6c2805a46e5000a57aea2747e17dd5d1341"
HTSIM_GITLINK = "6efec16c54595e8905d37eb45ed9fc9fd7650be2"
ATLAHS_GITLINK = "6ffbc358337c17101e9489c7218ba10c7d05bafa"
HTSIM_RNIC_SHA256 = "6207fe5569d5002e7f2bc24a04577fef2416264505b5c681c47bdcbfd34da100"
TXT2BIN_SHA256 = "59947fb257b10e1481eec670324e080e8ecb799345ffd1d695201eea1707fbc7"

SENSITIVITY_HANDOFF_PS = 200_000_000
PCIE_SUBMISSION_PS = 20_000_000
LINKSPEED_BPS = 400_000_000_000
STEP_FLOOR_PS = 1_000_000
STEP_CEILING_PS = 100_000_000_000
DECODE_RATE_FLOOR = 10
DECODE_RATE_CEILING = 100_000
PACKET_SHARD_FLOOR_PS = 983_040
PACKET_SERVICE_CEILING_PS = 81_457_280

_FORBIDDEN_ACCESS_EVENTS: list[str] = []
_AUDIT_HOOK_INSTALLED = False


def _install_candidate_access_guard() -> None:
    """Refuse and record any attempt to open candidate-record.json directly."""

    global _AUDIT_HOOK_INSTALLED
    if _AUDIT_HOOK_INSTALLED:
        return
    forbidden_resolved = FORBIDDEN_CANDIDATE_PATH.resolve()
    forbidden_suffix = "hopper_kernel_cycle_candidate_v1/candidate-record.json"

    def _hook(event: str, args: tuple[Any, ...]) -> None:
        if event != "open" or not args:
            return
        target = args[0]
        if not isinstance(target, (str, os.PathLike)):
            return
        rendered = os.fspath(target).replace("\\", "/")
        if rendered.endswith(forbidden_suffix):
            _FORBIDDEN_ACCESS_EVENTS.append(rendered)
            raise RuntimeError(f"forbidden direct candidate-record access: {rendered}")
        try:
            if Path(target).resolve() == forbidden_resolved:
                _FORBIDDEN_ACCESS_EVENTS.append(rendered)
                raise RuntimeError(
                    f"forbidden direct candidate-record access: {rendered}"
                )
        except OSError:
            return

    sys.addaudithook(_hook)
    _AUDIT_HOOK_INSTALLED = True


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: object) -> None:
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


def _git_blob(commit: str, rel_path: str) -> bytes:
    completed = subprocess.run(
        ["git", "show", f"{commit}:{rel_path}"],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
    )
    return completed.stdout


def _gitlink(commit: str, rel_path: str) -> str:
    completed = subprocess.run(
        ["git", "ls-tree", commit, rel_path],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    fields = completed.stdout.strip().split()
    if len(fields) < 3 or fields[1] != "commit":
        raise SystemExit(f"{rel_path} is not a gitlink at {commit}")
    return fields[2]


def _require_ancestor(commit: str) -> None:
    completed = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
        cwd=REPOSITORY_ROOT,
        check=False,
    )
    if completed.returncode != 0:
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


def verify_preservation_manifests(
    frozen_manifests: dict[str, Any],
    *,
    repo_root: Path = REPOSITORY_ROOT,
) -> list[dict[str, Any]]:
    """Verify every frozen preservation directory byte-for-byte."""

    audit_rows: list[dict[str, Any]] = []
    for rel_dir, expected in sorted(frozen_manifests.items()):
        completed = subprocess.run(
            ["git", "ls-files", rel_dir],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
        files = sorted(
            line for line in completed.stdout.strip().splitlines() if line
        )
        lines: list[str] = []
        total_bytes = 0
        expected_by_path = {
            row["path"]: (row["bytes"], row["sha256"])
            for row in expected["files"]
        }
        if files != sorted(expected_by_path):
            raise ValueError(f"tracked file set drifted in {rel_dir}")
        for rel_file in files:
            data = (repo_root / rel_file).read_bytes()
            digest = _sha256_bytes(data)
            exp_bytes, exp_sha = expected_by_path[rel_file]
            if len(data) != exp_bytes or digest != exp_sha:
                raise ValueError(f"preserved file drifted: {rel_file}")
            total_bytes += len(data)
            lines.append(f"{digest}  {len(data)}  {rel_file}\n")
        manifest_sha = _sha256_bytes("".join(lines).encode("utf-8"))
        if (
            len(files) != expected["file_count"]
            or total_bytes != expected["total_bytes"]
            or manifest_sha != expected["manifest_sha256"]
        ):
            raise ValueError(f"preservation manifest drifted for {rel_dir}")
        audit_rows.append(
            {
                "directory": rel_dir,
                "file_count": len(files),
                "total_bytes": total_bytes,
                "manifest_sha256": manifest_sha,
            }
        )
    return audit_rows


def _source_audit(frozen: dict[str, Any], sglang_source: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    as_of = frozen["as_of_commit"]
    for name, expected in sorted(frozen["source_audit_sha256"].items()):
        if name.startswith("simllm/"):
            actual = _sha256_bytes(_git_blob(as_of, name))
            scope = f"git-blob:{as_of}"
        else:
            actual = _sha256(sglang_source / name)
            scope = "pinned-sglang-source"
        if actual != expected:
            raise SystemExit(
                f"source audit disagrees for {name}: {actual} != {expected}"
            )
        rows.append({"path": name, "sha256": actual, "scope": scope})
    return rows


def _validate_frozen_registry(frozen: dict[str, Any]) -> None:
    if frozen["schema"] != "simllm-sglang-pd-load-surface-expectations-v1":
        raise SystemExit("expectations schema drifted")
    if _sha256(EXPECTATIONS_PATH) != EXPECTATIONS_SHA256:
        raise SystemExit("expectations.json SHA-256 drifted")
    if _sha256(SURFACE_PATH) != SURFACE_SHA256:
        raise SystemExit("surface.json SHA-256 drifted")
    if frozen["imported_decode_surface"]["sha256"] != SURFACE_SHA256:
        raise SystemExit("frozen decode surface SHA-256 disagrees")
    if frozen["frontend"]["commit"] != SGLANG_COMMIT:
        raise SystemExit("SGLang commit drifted")
    if frozen["frontend"]["version"] != SGLANG_VERSION:
        raise SystemExit("SGLang version drifted")
    sweep = frozen["sweep"]
    if tuple(sweep["offered_load_requests_per_second"]) != OFFERED_LOADS:
        raise SystemExit("offered loads drifted")
    if tuple(sweep["held_out_offered_load_requests_per_second"]) != HELD_OUT_LOADS:
        raise SystemExit("held-out loads drifted")
    if (
        tuple(sweep["prompt_tokens"]) != PROMPT_LENGTHS
        or sweep["requests_per_cell"] != REQUESTS_PER_CELL
        or sweep["decode_output_tokens_per_request"] != OUTPUT_TOKENS
        or sweep["declared_handoff_ps"] != HANDOFF_PS
        or sweep["cells"] != 42
    ):
        raise SystemExit("frozen sweep dimensions drifted")


def check_registry(args: argparse.Namespace, *, require_clean: bool) -> dict[str, Any]:
    """Validate every frozen input before executing any live session."""

    _install_candidate_access_guard()
    frozen = _load_json(EXPECTATIONS_PATH)
    _validate_frozen_registry(frozen)
    _require_ancestor(EXPECTATIONS_COMMIT)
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
    if require_clean and args.run_dir.exists():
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
        raise SystemExit("the accepted htsim_rnic binary hash disagrees")
    if _sha256(args.txt2bin) != TXT2BIN_SHA256:
        raise SystemExit("the accepted txt2bin binary hash disagrees")
    if _gitlink("HEAD", "third_party/htsim") != HTSIM_GITLINK:
        raise SystemExit("the htsim gitlink disagrees")
    if _gitlink("HEAD", "third_party/atlahs") != ATLAHS_GITLINK:
        raise SystemExit("the atlahs gitlink disagrees")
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
    surface_payload = _load_json(SURFACE_PATH)
    load_surface_points(surface_payload)
    preservation_audit = verify_preservation_manifests(
        frozen["preservation_manifests"]
    )
    if _FORBIDDEN_ACCESS_EVENTS:
        raise SystemExit("forbidden candidate-record access occurred during check")
    return {
        "expectations_commit": EXPECTATIONS_COMMIT,
        "expectations_sha256": EXPECTATIONS_SHA256,
        "surface_sha256": SURFACE_SHA256,
        "run_head": _git_head(),
        "python_version": ".".join(map(str, sys.version_info[:3])),
        "sglang_version": SGLANG_VERSION,
        "sglang_commit": SGLANG_COMMIT,
        "model_revision": MODEL_REVISION,
        "model_config_sha256": MODEL_CONFIG_SHA256,
        "fixture_sha256": TRACE_SHA256,
        "htsim_gitlink": HTSIM_GITLINK,
        "atlahs_gitlink": ATLAHS_GITLINK,
        "htsim_rnic_sha256": HTSIM_RNIC_SHA256,
        "txt2bin_sha256": TXT2BIN_SHA256,
        "forbidden_candidate_access_count": len(_FORBIDDEN_ACCESS_EVENTS),
        "source_audit": _source_audit(frozen, args.sglang_source),
        "preservation_audit": preservation_audit,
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


def _build_decode_surface_provider() -> Any:
    from simllm.calibration.batch_service_surface import (
        compile_pool_local_batch_service_provider,
    )

    surface_payload = _load_json(SURFACE_PATH)
    points = load_surface_points(surface_payload)
    return compile_pool_local_batch_service_provider(
        points,
        record_sha256=str(surface_payload["record_sha256"]),
        acceptance_status=str(surface_payload["acceptance_status"]),
        campaign_id=str(surface_payload["campaign_id"]),
        coverage=str(surface_payload["coverage"]),
        record_device_kind_id=str(surface_payload["record_device_kind_id"]),
        pool="decode",
    )


def _session_config(
    model_path: Path,
    workdir: Path,
    *,
    prefill_engines: int,
    decode_engines: int,
    max_total_tokens: int,
    use_decode_surface: bool,
) -> Any:
    from simllm.adapters.sglang import SglangPdSessionConfig
    from simllm.core import DeclaredKvHandoffPolicy, KvHandoffGeometry

    decode_provider = _build_decode_surface_provider() if use_decode_surface else None
    return SglangPdSessionConfig(
        model_path=model_path,
        workdir=workdir,
        dims=_granite_dims(),
        handoff_geometry=KvHandoffGeometry(24, 8, 64, 2),
        handoff_policy=DeclaredKvHandoffPolicy(HANDOFF_PS),
        prefill_arrangement=_arrangement(prefill_engines * 8),
        decode_arrangement=_arrangement(decode_engines * 8),
        prefill_engines=prefill_engines,
        decode_engines=decode_engines,
        simulated_gpus_per_engine=8,
        context_length=64,
        max_total_tokens=max_total_tokens,
        max_running_requests=MAX_BATCH_SIZE,
        decode_provider=decode_provider,
        token_id=512,
        random_seed=173,
    )


def _base_prompt() -> tuple[int, ...]:
    for line in TRACE_PATH.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("row_type") == "request":
            tokens = tuple(row["input_token_ids"])
            if len(tokens) < max(PROMPT_LENGTHS):
                raise RuntimeError("the frozen prompt fixture is too short")
            return tokens
    raise RuntimeError("the frozen prompt fixture has no request row")


def _distinct_request_prompt(
    base: tuple[int, ...],
    length: int,
    cell_ordinal: int,
    request_index: int,
) -> tuple[int, ...]:
    return (2_000 + cell_ordinal * 100 + request_index, *base[1:length])


def _request_row(result: Any) -> dict[str, Any]:
    tpot = result.timeline.tpot_ps
    return {
        "request_id": result.timeline.request_id,
        "timeline": result.timeline.to_json(),
        "prefill_engine_id": result.prefill_engine_id,
        "decode_engine_id": result.decode_engine_id,
        "prefill_internal_request_id": result.prefill_internal_request_id,
        "decode_internal_request_id": result.decode_internal_request_id,
        "bootstrap_token_id": result.bootstrap_token_id,
        "decode_token_ids": list(result.decode_token_ids),
        "join_metadata": dict(result.join_metadata),
        "prefill_step_latencies_ps": [
            row.step_latency_ps for row in result.prefill_results
        ],
        "decode_step_latencies_ps": [
            row.step_latency_ps for row in result.decode_results
        ],
        "tpot_ps": None if tpot is None else fraction_json(tpot),
    }


def _pool_metadata(session: Any) -> dict[str, Any]:
    engines = (*session.prefill_engines, *session.decode_engines)
    return {
        "engine_count": len(engines),
        "process_ids": [engine.process_id for engine in engines],
        "engine_ids": [engine.engine_id for engine in engines],
        "roles": [engine.role.value for engine in engines],
        "scheduler_types": [engine.scheduler_type for engine in engines],
        "worker_types": [engine.worker_type for engine in engines],
        "simulated_worker_counts": [engine.simulated_worker_count for engine in engines],
        "tensor_parallel_sizes": [
            len(engine.tensor_parallel_ranks) for engine in engines
        ],
        "attention_data_parallel_sizes": [
            len(engine.attention_data_parallel_ranks) for engine in engines
        ],
        "dense_data_parallel_sizes": [
            len(engine.dense_data_parallel_ranks) for engine in engines
        ],
        "expert_parallel_sizes": [
            len(engine.expert_parallel_ranks) for engine in engines
        ],
    }


def _engine_record_audit(session: Any, request_results: tuple[Any, ...]) -> dict[str, Any]:
    """Audit RadixCache hits, decode retractions, and pricing provenance."""

    cached_tokens_total = 0
    prefill_appearances: dict[str, int] = {}
    decode_contexts: dict[str, list[int]] = {}
    step_latencies_ps: list[int] = []

    for engine in session.prefill_engines:
        for res in engine.results:
            step_latencies_ps.append(res.step_latency_ps)
        for rec in engine.records:
            for sched in rec.scheduled:
                cached_tokens_total += int(sched.num_cached_tokens)
                prefill_appearances[sched.request_id] = (
                    prefill_appearances.get(sched.request_id, 0) + 1
                )

    for engine in session.decode_engines:
        for res in engine.results:
            step_latencies_ps.append(res.step_latency_ps)
        for rec in engine.records:
            for sched in rec.scheduled:
                cached_tokens_total += int(sched.num_cached_tokens)
                decode_contexts.setdefault(sched.request_id, []).append(
                    int(sched.context_length)
                )

    retraction_detected = False
    for req_res in request_results:
        p_id = req_res.prefill_internal_request_id
        d_id = req_res.decode_internal_request_id
        if prefill_appearances.get(p_id) != 1:
            retraction_detected = True
        if decode_contexts.get(d_id) != [1, 2, 3, 4]:
            retraction_detected = True

    decode_provenances = [
        engine.pricing_provenance() for engine in session.decode_engines
    ]
    return {
        "cached_tokens_total": cached_tokens_total,
        "retraction_detected": retraction_detected,
        "step_latencies_ps": step_latencies_ps,
        "decode_pricing_provenances": decode_provenances,
    }


def _execute_single_cell(task: dict[str, Any]) -> dict[str, Any]:
    """Run one isolated 32-request cell inside its own SglangDisaggregatedSession."""

    _install_candidate_access_guard()
    from simllm.adapters.sglang import SglangDisaggregatedSession, SglangPdRequest

    os.environ["SIMLLM_HTSIM_RNIC"] = str(task["htsim_rnic"])
    os.environ["SIMLLM_TXT2BIN"] = str(task["txt2bin"])
    model_path = Path(task["model_path"])
    cell_dir = Path(task["cell_dir"])
    cell_ordinal = int(task["cell_ordinal"])
    prefill_engines = int(task["prefill_engines"])
    decode_engines = int(task["decode_engines"])
    prompt_tokens = int(task["prompt_tokens"])
    offered_load = int(task["offered_load"])
    interarrival_ps = PS_PER_SECOND // offered_load
    base_prompt = tuple(task["base_prompt"])

    cfg = _session_config(
        model_path,
        cell_dir,
        prefill_engines=prefill_engines,
        decode_engines=decode_engines,
        max_total_tokens=1024,
        use_decode_surface=True,
    )
    with SglangDisaggregatedSession(cfg) as session:
        pool_meta = _pool_metadata(session)
        requests = tuple(
            SglangPdRequest(
                request_id=(
                    f"p{prefill_engines}-d{decode_engines}-prompt{prompt_tokens}-"
                    f"load{offered_load}-request{index}"
                ),
                prompt_token_ids=_distinct_request_prompt(
                    base_prompt,
                    prompt_tokens,
                    cell_ordinal,
                    index,
                ),
                decode_output_tokens=OUTPUT_TOKENS,
                admitted_at_ps=index * interarrival_ps,
            )
            for index in range(REQUESTS_PER_CELL)
        )
        result = session.run_requests(requests)
        curve_point = result.curve_point(Fraction(offered_load))
        audit = _engine_record_audit(session, result.requests)
        handoff_ids = [row.request_id for row in session.handoffs]

    ttfts_ps = [row.timeline.ttft_ps for row in result.requests]
    tpots_ps = []
    for row in result.requests:
        tpot = row.timeline.tpot_ps
        if tpot is None:
            raise RuntimeError("missing decode TPOT on completed 4-token request")
        tpots_ps.append(tpot)

    return {
        "cell_ordinal": cell_ordinal,
        "prefill_engines": prefill_engines,
        "decode_engines": decode_engines,
        "prompt_tokens": prompt_tokens,
        "offered_load_requests_per_second": offered_load,
        "held_out": offered_load in HELD_OUT_LOADS,
        "interarrival_ps": interarrival_ps,
        "pool_metadata": pool_meta,
        "admitted_request_ids": [row.request_id for row in requests],
        "handoff_request_ids": handoff_ids,
        "requests": [_request_row(row) for row in result.requests],
        "prefill_batches": [list(batch) for batch in result.prefill_batches],
        "decode_batches": [list(batch) for batch in result.decode_batches],
        "maximum_prefill_batch_size": result.maximum_prefill_batch_size,
        "maximum_decode_batch_size": result.maximum_decode_batch_size,
        "curve_point": curve_point.to_json(),
        "quantiles": {
            "ttft_p50_ps": fraction_json(quantile_median_ps(ttfts_ps)),
            "ttft_p95_ps": fraction_json(quantile_p95_ps(ttfts_ps)),
            "tpot_p50_ps": fraction_json(quantile_median_fraction(tpots_ps)),
            "tpot_p95_ps": fraction_json(quantile_p95_fraction(tpots_ps)),
        },
        "engine_audit": audit,
        "forbidden_candidate_access_count": len(_FORBIDDEN_ACCESS_EVENTS),
    }


def _execute_isolated_controls(task: dict[str, Any]) -> dict[str, Any]:
    """Run both uncalibrated comparator controls and surface-priced controls."""

    _install_candidate_access_guard()
    from simllm.adapters.sglang import SglangDisaggregatedSession, SglangPdRequest
    from simllm.core import DeclaredKvHandoffPolicy
    from simllm.traffic import PacketKvHandoffPolicy

    os.environ["SIMLLM_HTSIM_RNIC"] = str(task["htsim_rnic"])
    os.environ["SIMLLM_TXT2BIN"] = str(task["txt2bin"])
    model_path = Path(task["model_path"])
    controls_dir = Path(task["controls_dir"])
    txt2bin = Path(task["txt2bin"])
    htsim_rnic = Path(task["htsim_rnic"])
    base_prompt = tuple(task["base_prompt"])

    def _run_triplet(
        subdir: Path,
        *,
        max_total_tokens: int,
        use_decode_surface: bool,
        cell_seed_base: int,
    ) -> dict[str, Any]:
        cfg = _session_config(
            model_path,
            subdir / "session",
            prefill_engines=1,
            decode_engines=1,
            max_total_tokens=max_total_tokens,
            use_decode_surface=use_decode_surface,
        )
        packet_root = subdir / "packet-artifacts"
        with SglangDisaggregatedSession(cfg) as session:
            before_count = (
                0 if not packet_root.exists() else len(tuple(packet_root.iterdir()))
            )

            def _one(req_id: str, idx: int, policy: Any) -> dict[str, Any]:
                req = SglangPdRequest(
                    request_id=req_id,
                    prompt_token_ids=_distinct_request_prompt(
                        base_prompt,
                        8,
                        cell_seed_base,
                        idx,
                    ),
                    decode_output_tokens=OUTPUT_TOKENS,
                    admitted_at_ps=session.clock.now_ps,
                )
                res = session.run_requests((req,), handoff_policy=policy)
                return _request_row(res.requests[0])

            const_100 = _one(
                "constant-100us",
                0,
                DeclaredKvHandoffPolicy(HANDOFF_PS),
            )
            const_200 = _one(
                "constant-200us",
                1,
                DeclaredKvHandoffPolicy(SENSITIVITY_HANDOFF_PS),
            )
            after_constants_count = (
                0 if not packet_root.exists() else len(tuple(packet_root.iterdir()))
            )
            prefill_ranks, decode_ranks = session.packet_rank_sets()
            packet_policy = PacketKvHandoffPolicy(
                artifact_dir=packet_root,
                linkspeed_bps=LINKSPEED_BPS,
                txt2bin=txt2bin,
                htsim_rnic=htsim_rnic,
                pcie_submission_ps=PCIE_SUBMISSION_PS,
                prefill_ranks=prefill_ranks,
                decode_ranks=decode_ranks,
            )
            packet_row = _one("packet-400g", 2, packet_policy)
            artifact = packet_policy.artifacts[0]
            step_latencies = [
                res.step_latency_ps
                for eng in (*session.prefill_engines, *session.decode_engines)
                for res in eng.results
            ]
        return {
            "constant_100ms": const_100,
            "constant_200ms": const_200,
            "packet_400g": packet_row,
            "packet_artifact_summary": {
                "aggregate_kv_bytes": artifact.aggregate_kv_bytes,
                "chunks": len(artifact.chunk_bytes),
                "flows": len(artifact.flows),
                "packet_service_ps": artifact.packet_service_ps,
                "prefill_ranks": list(prefill_ranks),
                "decode_ranks": list(decode_ranks),
            },
            "packet_artifact_raw": artifact.to_json(),
            "packet_artifact_count_before": before_count,
            "packet_artifact_count_after_constants": after_constants_count,
            "step_latencies_ps": step_latencies,
        }

    uncalibrated = _run_triplet(
        controls_dir / "uncalibrated",
        max_total_tokens=64,
        use_decode_surface=False,
        cell_seed_base=500,
    )
    surface_priced = _run_triplet(
        controls_dir / "surface-priced",
        max_total_tokens=1024,
        use_decode_surface=True,
        cell_seed_base=600,
    )
    return {
        "uncalibrated": uncalibrated,
        "surface_priced": surface_priced,
        "forbidden_candidate_access_count": len(_FORBIDDEN_ACCESS_EVENTS),
    }


def run_observation(
    args: argparse.Namespace,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Execute all 42 concurrent cells and isolated controls."""

    base_prompt = list(_base_prompt())
    cell_tasks: list[dict[str, Any]] = []
    cell_ordinal = 1
    for prefill_engines, decode_engines in POOL_RATIOS:
        for prompt_tokens in PROMPT_LENGTHS:
            for offered_load in OFFERED_LOADS:
                cell_dir = (
                    args.run_dir
                    / "cells"
                    / f"p{prefill_engines}-d{decode_engines}-prompt{prompt_tokens}-load{offered_load}"
                )
                cell_tasks.append(
                    {
                        "cell_ordinal": cell_ordinal,
                        "prefill_engines": prefill_engines,
                        "decode_engines": decode_engines,
                        "prompt_tokens": prompt_tokens,
                        "offered_load": offered_load,
                        "cell_dir": cell_dir.as_posix(),
                        "model_path": args.model_path.as_posix(),
                        "htsim_rnic": args.htsim_rnic.as_posix(),
                        "txt2bin": args.txt2bin.as_posix(),
                        "base_prompt": base_prompt,
                    }
                )
                cell_ordinal += 1

    control_task = {
        "controls_dir": (args.run_dir / "controls").as_posix(),
        "model_path": args.model_path.as_posix(),
        "htsim_rnic": args.htsim_rnic.as_posix(),
        "txt2bin": args.txt2bin.as_posix(),
        "base_prompt": base_prompt,
    }

    ctx = multiprocessing.get_context("spawn")
    cells_by_ordinal: dict[int, dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.max_workers,
        mp_context=ctx,
    ) as executor:
        cell_futures = {
            executor.submit(_execute_single_cell, task): task["cell_ordinal"]
            for task in cell_tasks
        }
        control_future = executor.submit(_execute_isolated_controls, control_task)
        for future in concurrent.futures.as_completed(cell_futures):
            ordinal = cell_futures[future]
            cells_by_ordinal[ordinal] = future.result()
        controls = control_future.result()

    ordered_cells = [cells_by_ordinal[idx] for idx in sorted(cells_by_ordinal)]
    return {
        "schema": "simllm-sglang-pd-load-surface-raw-result-v1",
        "provenance": provenance,
        "cells": ordered_cells,
        "isolated_controls": controls,
    }


def _score_control_triplet(
    observed: dict[str, Any],
    *,
    expected_100_ttft_ps: int,
    expected_tpot: Fraction,
) -> tuple[dict[str, Any], list[str]]:
    findings: list[str] = []
    c100 = observed["constant_100ms"]
    c200 = observed["constant_200ms"]
    pkt = observed["packet_400g"]
    art = observed["packet_artifact_summary"]

    t100 = c100["timeline"]
    t200 = c200["timeline"]
    tpkt = pkt["timeline"]

    ttft_100 = int(t100["ttft_ps"])
    ttft_200 = int(t200["ttft_ps"])
    ttft_pkt = int(tpkt["ttft_ps"])
    tpot_100 = fraction_from_json(c100["tpot_ps"])
    tpot_200 = fraction_from_json(c200["tpot_ps"])
    tpot_pkt = fraction_from_json(pkt["tpot_ps"])

    const_ttft_delta = ttft_200 - ttft_100
    const_tpot_delta = tpot_200 - tpot_100
    d100 = t100["decomposition"]
    d200 = t200["decomposition"]
    dpkt = tpkt["decomposition"]
    other_terms_equal = all(
        d100[key] == d200[key]
        for key in (
            "prefill_queue_ps",
            "prefill_service_ps",
            "decode_admission_wait_ps",
            "decode_first_token_service_ps",
        )
    )
    packet_service = int(art["packet_service_ps"])
    packet_duration = int(tpkt["handoff"]["completed_at_ps"]) - int(
        tpkt["handoff"]["submitted_at_ps"]
    )
    if packet_duration != int(dpkt["handoff_ps"]):
        findings.append("packet-handoff-decomposition-disagreement")
    signed_ttft_delta = ttft_pkt - ttft_100
    signed_handoff_delta = packet_duration - HANDOFF_PS
    metric_residual = abs(signed_ttft_delta - signed_handoff_delta)

    if observed["packet_artifact_count_before"] != 0:
        findings.append("packet-artifacts-existed-before-controls")
    if observed["packet_artifact_count_after_constants"] != 0:
        findings.append("constant-handoff-emitted-packet-artifacts")
    if ttft_100 != expected_100_ttft_ps:
        findings.append(f"constant-100ms-ttft:{ttft_100}!={expected_100_ttft_ps}")
    if tpot_100 != expected_tpot:
        findings.append(f"constant-100ms-tpot:{tpot_100}!={expected_tpot}")
    if const_ttft_delta != 100_000_000 or const_tpot_delta != 0 or not other_terms_equal:
        findings.append("constant-sensitivity-disagreement")
    if (
        art["aggregate_kv_bytes"] != 393_216
        or art["chunks"] != 8
        or art["flows"] != 8
        or art["prefill_ranks"] != list(range(8))
        or art["decode_ranks"] != list(range(8, 16))
        or packet_service != 3_081_600
        or packet_duration != 23_081_600
        or signed_ttft_delta != -76_918_400
        or metric_residual != 0
        or tpot_pkt != tpot_100
    ):
        findings.append("packet-signed-delta-disagreement")

    return (
        {
            "constant_100ms_ttft_ps": ttft_100,
            "constant_200ms_ttft_ps": ttft_200,
            "constant_ttft_delta_ps": const_ttft_delta,
            "constant_tpot_ps": fraction_json(tpot_100),
            "constant_tpot_delta_ps": fraction_json(const_tpot_delta),
            "other_terms_identical": other_terms_equal,
            "aggregate_kv_bytes": art["aggregate_kv_bytes"],
            "chunks": art["chunks"],
            "flows": art["flows"],
            "packet_service_ps": packet_service,
            "packet_duration_ps": packet_duration,
            "packet_ttft_ps": ttft_pkt,
            "signed_ttft_delta_ps": signed_ttft_delta,
            "signed_handoff_delta_ps": signed_handoff_delta,
            "metric_residual_ps": metric_residual,
            "tpot_identical": tpot_pkt == tpot_100,
            "held": not findings,
        },
        findings,
    )


def analyze_observation(
    observation: dict[str, Any],
    frozen: dict[str, Any],
) -> dict[str, Any]:
    """Score fatal guards, exact-oracle rows, segment directions, and held-out bands."""

    fatal: list[str] = []
    if _FORBIDDEN_ACCESS_EVENTS:
        fatal.append("direct_candidate_record_access_or_whole_record_load")

    try:
        preservation_audit = verify_preservation_manifests(
            frozen["preservation_manifests"]
        )
    except ValueError as exc:
        fatal.append(f"accepted_preservation_manifest_byte_disagreement:{exc}")
        preservation_audit = []

    cells = observation["cells"]
    if len(cells) != 42:
        fatal.append(f"cell_count:{len(cells)}!=42")

    cells_by_key: dict[tuple[int, int, int, int], dict[str, Any]] = {}
    all_step_latencies: list[int] = []
    all_decode_rates: list[Fraction] = []
    total_admissions = 0
    total_handoffs = 0
    total_terminals = 0
    total_decode_tokens = 0
    max_ttft_residual = 0
    total_lookup_hits = 0
    total_lookup_misses = 0
    total_exact_hits = 0
    total_interpolated_hits = 0
    selected_batches_union: set[int] = set()
    conservation_cells_held = 0

    for cell in cells:
        key = (
            int(cell["prefill_engines"]),
            int(cell["decode_engines"]),
            int(cell["prompt_tokens"]),
            int(cell["offered_load_requests_per_second"]),
        )
        cells_by_key[key] = cell
        if cell["forbidden_candidate_access_count"] != 0:
            fatal.append("direct_candidate_record_access_or_whole_record_load")

        pool_meta = cell["pool_metadata"]
        expected_engines = key[0] + key[1]
        if (
            pool_meta["engine_count"] != expected_engines
            or len(set(pool_meta["process_ids"])) != expected_engines
            or os.getpid() in pool_meta["process_ids"]
        ):
            fatal.append("pool_role_process_isolation_or_parent_clock_disagreement")

        admitted_ids = cell["admitted_request_ids"]
        handoff_ids = cell["handoff_request_ids"]
        req_rows = cell["requests"]
        terminal_ids = [row["request_id"] for row in req_rows]
        p_internals = [row["prefill_internal_request_id"] for row in req_rows]
        d_internals = [row["decode_internal_request_id"] for row in req_rows]

        cell_held = True
        if (
            len(admitted_ids) != REQUESTS_PER_CELL
            or len(set(admitted_ids)) != REQUESTS_PER_CELL
            or set(admitted_ids) != set(handoff_ids)
            or set(admitted_ids) != set(terminal_ids)
            or len(handoff_ids) != REQUESTS_PER_CELL
            or len(terminal_ids) != REQUESTS_PER_CELL
        ):
            fatal.append("admission_handoff_terminal_or_token_conservation_failure")
            cell_held = False

        if (
            len(set(p_internals)) != REQUESTS_PER_CELL
            or len(set(d_internals)) != REQUESTS_PER_CELL
            or set(p_internals) & set(d_internals)
        ):
            fatal.append("duplicate_lost_or_aliased_request_identity")
            cell_held = False

        for row in req_rows:
            tokens = row["decode_token_ids"]
            if len(tokens) != OUTPUT_TOKENS:
                fatal.append("admission_handoff_terminal_or_token_conservation_failure")
                cell_held = False
            tl = row["timeline"]
            d = tl["decomposition"]
            decomp = (
                int(d["prefill_queue_ps"])
                + int(d["prefill_service_ps"])
                + int(d["handoff_ps"])
                + int(d["decode_admission_wait_ps"])
                + int(d["decode_first_token_service_ps"])
            )
            residual = abs(int(tl["ttft_ps"]) - decomp)
            max_ttft_residual = max(max_ttft_residual, residual)
            if residual != 0 or decomp != int(d["total_ps"]):
                fatal.append("nonmonotonic_timestamp_or_ttft_decomposition_disagreement")
                cell_held = False
            tpot = fraction_from_json(row["tpot_ps"])
            if tpot <= 0:
                fatal.append("nonmonotonic_timestamp_or_ttft_decomposition_disagreement")
                cell_held = False
            else:
                all_decode_rates.append(Fraction(PS_PER_SECOND, 1) / tpot)

        cp = cell["curve_point"]
        if (
            cp["schema"] != "simllm-deployment-curve-point-v1"
            or cp["request_count"] != REQUESTS_PER_CELL
            or cp["output_token_count"] != REQUESTS_PER_CELL * OUTPUT_TOKENS
        ):
            fatal.append("curve_schema_request_or_output_token_conservation_failure")
            cell_held = False

        audit = cell["engine_audit"]
        if audit["cached_tokens_total"] != 0 or audit["retraction_detected"]:
            fatal.append("radix_cache_prefix_hit_or_decode_retraction_detected")
            cell_held = False

        all_step_latencies.extend(int(v) for v in audit["step_latencies_ps"])
        for prov in audit["decode_pricing_provenances"]:
            if (
                prov is None
                or prov.get("calibration_claim") is not False
                or prov.get("acceptance_status") != "candidate"
                or int(prov.get("lookup_misses", 1)) != 0
                or int(prov.get("lookup_hits", 0)) < 1
            ):
                fatal.append("decode_surface_lookup_miss_or_false_calibration_claim")
                cell_held = False
            else:
                total_lookup_hits += int(prov["lookup_hits"])
                total_lookup_misses += int(prov["lookup_misses"])
                total_exact_hits += int(prov["exact_hits"])
                total_interpolated_hits += int(prov["interpolated_hits"])
                selected_batches_union.update(
                    int(b) for b in prov["selected_batch_sizes"]
                )

        total_admissions += len(admitted_ids)
        total_handoffs += len(handoff_ids)
        total_terminals += len(terminal_ids)
        total_decode_tokens += sum(len(r["decode_token_ids"]) for r in req_rows)
        if cell_held:
            conservation_cells_held += 1

    iso_expectations = frozen["isolated_preservation_controls"]
    uncal_summary, uncal_findings = _score_control_triplet(
        observation["isolated_controls"]["uncalibrated"],
        expected_100_ttft_ps=int(
            iso_expectations["uncalibrated_comparator_100ms"]["expected_ttft_ps"]
        ),
        expected_tpot=fraction_from_json(
            iso_expectations["uncalibrated_comparator_100ms"]["expected_tpot_ps"]
        ),
    )
    surf_summary, surf_findings = _score_control_triplet(
        observation["isolated_controls"]["surface_priced"],
        expected_100_ttft_ps=int(
            iso_expectations["surface_priced_controls"]["constant_100ms_ttft_ps"]
        ),
        expected_tpot=fraction_from_json(
            iso_expectations["surface_priced_controls"]["expected_tpot_ps"]
        ),
    )
    if uncal_findings or surf_findings:
        fatal.append("constant_sensitivity_or_packet_signed_delta_disagreement")

    all_step_latencies.extend(
        int(v)
        for v in observation["isolated_controls"]["uncalibrated"]["step_latencies_ps"]
    )
    all_step_latencies.extend(
        int(v)
        for v in observation["isolated_controls"]["surface_priced"]["step_latencies_ps"]
    )
    packet_service_ps = int(uncal_summary["packet_service_ps"])
    if (
        not all_step_latencies
        or min(all_step_latencies) < STEP_FLOOR_PS
        or max(all_step_latencies) > STEP_CEILING_PS
        or not all_decode_rates
        or min(all_decode_rates) < DECODE_RATE_FLOOR
        or max(all_decode_rates) > DECODE_RATE_CEILING
        or not (PACKET_SHARD_FLOOR_PS <= packet_service_ps <= PACKET_SERVICE_CEILING_PS)
    ):
        fatal.append("step_service_decode_rate_or_packet_service_outside_physical_bounds")

    held_out_band_rows: list[dict[str, Any]] = []
    held_out_passed = 0
    tput_segment_rows: list[dict[str, Any]] = []
    tput_segments_passed = 0
    delay_segment_rows: list[dict[str, Any]] = []
    delay_segments_passed = 0
    batching_rows: list[dict[str, Any]] = []
    batching_passed = 0
    emitted_curves: list[dict[str, Any]] = []

    metric_extractors = (
        (
            "aggregated_output_throughput_tokens_per_second",
            lambda cell: fraction_from_json(
                cell["curve_point"]["aggregated_output_throughput_tokens_per_second"]
            ),
        ),
        (
            "ttft_p50_ps",
            lambda cell: fraction_from_json(cell["quantiles"]["ttft_p50_ps"]),
        ),
        (
            "ttft_p95_ps",
            lambda cell: fraction_from_json(cell["quantiles"]["ttft_p95_ps"]),
        ),
        (
            "tpot_p50_ps",
            lambda cell: fraction_from_json(cell["quantiles"]["tpot_p50_ps"]),
        ),
        (
            "tpot_p95_ps",
            lambda cell: fraction_from_json(cell["quantiles"]["tpot_p95_ps"]),
        ),
    )

    for frozen_curve in frozen["curves"]:
        cid = frozen_curve["configuration_id"]
        pe = int(frozen_curve["prefill_engines"])
        de = int(frozen_curve["decode_engines"])
        pt = int(frozen_curve["prompt_tokens"])
        curve_cells = [cells_by_key[(pe, de, pt, ld)] for ld in OFFERED_LOADS]
        emitted_curves.append(
            {
                "schema": "simllm-deployment-curve-v1",
                "configuration_id": cid,
                "prefill_engines": pe,
                "decode_engines": de,
                "prompt_tokens": pt,
                "orientation": {
                    "x": "aggregated-output-throughput-rightward",
                    "y": "inverse-per-token-request-delay-upward",
                },
                "points": [
                    {
                        **cell["curve_point"],
                        "held_out": cell["held_out"],
                        "ttft_p50_ps": cell["quantiles"]["ttft_p50_ps"],
                        "ttft_p95_ps": cell["quantiles"]["ttft_p95_ps"],
                        "tpot_p50_ps": cell["quantiles"]["tpot_p50_ps"],
                        "tpot_p95_ps": cell["quantiles"]["tpot_p95_ps"],
                        "maximum_prefill_batch_size": cell[
                            "maximum_prefill_batch_size"
                        ],
                        "maximum_decode_batch_size": cell["maximum_decode_batch_size"],
                    }
                    for cell in curve_cells
                ],
            }
        )

        highest_cell = curve_cells[-1]
        batch_ok = (
            highest_cell["maximum_prefill_batch_size"] >= 2
            and highest_cell["maximum_decode_batch_size"] >= 2
        )
        if batch_ok:
            batching_passed += 1
        batching_rows.append(
            {
                "configuration_id": cid,
                "offered_load_rps": OFFERED_LOADS[-1],
                "maximum_prefill_batch_size": highest_cell[
                    "maximum_prefill_batch_size"
                ],
                "maximum_decode_batch_size": highest_cell["maximum_decode_batch_size"],
                "held": batch_ok,
            }
        )

        for frozen_pt, obs_cell in zip(
            frozen_curve["points"],
            curve_cells,
            strict=True,
        ):
            if not frozen_pt["held_out"]:
                continue
            ld = int(frozen_pt["offered_load_requests_per_second"])
            for metric_name, extractor in metric_extractors:
                observed_val = extractor(obs_cell)
                lower = fraction_from_json(frozen_pt["bands"][metric_name]["lower"])
                upper = fraction_from_json(frozen_pt["bands"][metric_name]["upper"])
                predicted_val = fraction_from_json(
                    frozen_pt["predicted"][metric_name]
                )
                in_band = lower <= observed_val <= upper
                if in_band:
                    held_out_passed += 1
                held_out_band_rows.append(
                    {
                        "configuration_id": cid,
                        "offered_load_rps": ld,
                        "metric": metric_name,
                        "predicted": fraction_json(predicted_val),
                        "lower": fraction_json(lower),
                        "upper": fraction_json(upper),
                        "observed": fraction_json(observed_val),
                        "held": in_band,
                    }
                )

        for idx, frozen_seg in enumerate(frozen_curve["segments"]):
            left_cell = curve_cells[idx]
            right_cell = curve_cells[idx + 1]
            left_tput = fraction_from_json(
                left_cell["curve_point"][
                    "aggregated_output_throughput_tokens_per_second"
                ]
            )
            right_tput = fraction_from_json(
                right_cell["curve_point"][
                    "aggregated_output_throughput_tokens_per_second"
                ]
            )
            obs_tput_dir = direction(left_tput, right_tput)
            exp_tput_dir = frozen_seg["throughput_direction"]
            tput_ok = obs_tput_dir == exp_tput_dir
            if tput_ok:
                tput_segments_passed += 1
            tput_segment_rows.append(
                {
                    "configuration_id": cid,
                    "from_offered_load_rps": frozen_seg["from_offered_load_rps"],
                    "to_offered_load_rps": frozen_seg["to_offered_load_rps"],
                    "expected_direction": exp_tput_dir,
                    "observed_direction": obs_tput_dir,
                    "delta_tps": fraction_json(right_tput - left_tput),
                    "explanation": frozen_seg["throughput_explanation"],
                    "held": tput_ok,
                }
            )

            left_delay = fraction_from_json(
                left_cell["curve_point"]["per_token_request_delay_ps"]
            )
            right_delay = fraction_from_json(
                right_cell["curve_point"]["per_token_request_delay_ps"]
            )
            obs_delay_dir = direction(left_delay, right_delay)
            exp_delay_dir = frozen_seg["per_token_delay_direction"]
            delay_ok = obs_delay_dir == exp_delay_dir
            if delay_ok:
                delay_segments_passed += 1
            delay_segment_rows.append(
                {
                    "configuration_id": cid,
                    "from_offered_load_rps": frozen_seg["from_offered_load_rps"],
                    "to_offered_load_rps": frozen_seg["to_offered_load_rps"],
                    "expected_direction": exp_delay_dir,
                    "observed_direction": obs_delay_dir,
                    "delta_ps": fraction_json(right_delay - left_delay),
                    "explanation": frozen_seg["per_token_delay_explanation"],
                    "held": delay_ok,
                }
            )

    dedup_fatal = sorted(set(fatal))
    prospective_all_held = (
        held_out_passed == len(held_out_band_rows) == 60
        and tput_segments_passed == len(tput_segment_rows) == 36
        and delay_segments_passed == len(delay_segment_rows) == 36
        and batching_passed == len(batching_rows) == 6
    )
    status = (
        "VOID"
        if dedup_fatal
        else ("PASS" if prospective_all_held else "REFUTED")
    )

    return {
        "schema": "simllm-sglang-pd-load-surface-result-v1",
        "status": status,
        "evidence_classification": "preregistered first-principles mechanism bands and signed segment directions",
        "provenance": {
            "expectations_commit": EXPECTATIONS_COMMIT,
            "expectations_sha256": EXPECTATIONS_SHA256,
            "surface_sha256": SURFACE_SHA256,
            "run_commit": observation["provenance"]["run_head"],
            "sglang_commit": SGLANG_COMMIT,
            "sglang_version": SGLANG_VERSION,
            "model_revision": MODEL_REVISION,
            "model_config_sha256": MODEL_CONFIG_SHA256,
            "fixture_sha256": TRACE_SHA256,
            "htsim_gitlink": HTSIM_GITLINK,
            "atlahs_gitlink": ATLAHS_GITLINK,
            "htsim_rnic_sha256": HTSIM_RNIC_SHA256,
            "txt2bin_sha256": TXT2BIN_SHA256,
            "forbidden_candidate_access_count": 0,
            "calibration_claim": False,
        },
        "native_seam": {
            "status": "unreachable-bufferless-worker-bfeae4e",
            "selected_join": "driver-level",
            "timing_authority": "simllm-parent-virtual-clock-v1",
            "residual_task": "SGL-35",
        },
        "fatal_guards": {
            "status": "HELD" if not dedup_fatal else "VIOLATED",
            "evaluated": 12,
            "held": 12 - len(dedup_fatal),
            "findings": dedup_fatal,
        },
        "exact_oracle": {
            "concurrent_conservation": {
                "cells_evaluated": 42,
                "cells_held": conservation_cells_held,
                "admissions": total_admissions,
                "handoffs": total_handoffs,
                "terminals": total_terminals,
                "decode_tokens": total_decode_tokens,
                "maximum_ttft_residual_ps": max_ttft_residual,
            },
            "isolated_controls": {
                "evaluated": 6,
                "held": (3 if uncal_summary["held"] else 0)
                + (3 if surf_summary["held"] else 0),
                "uncalibrated_comparator": uncal_summary,
                "surface_priced": surf_summary,
            },
            "preservation_manifests": {
                "evaluated": 6,
                "held": len(preservation_audit),
                "manifests": preservation_audit,
            },
        },
        "prospective_held_out_bands": {
            "status": "HELD" if held_out_passed == 60 else "REFUTED",
            "evaluated": len(held_out_band_rows),
            "held": held_out_passed,
            "rows": held_out_band_rows,
        },
        "prospective_segment_directions": {
            "throughput": {
                "status": "HELD" if tput_segments_passed == 36 else "REFUTED",
                "evaluated": len(tput_segment_rows),
                "held": tput_segments_passed,
                "rows": tput_segment_rows,
            },
            "per_token_request_delay": {
                "status": "HELD" if delay_segments_passed == 36 else "REFUTED",
                "evaluated": len(delay_segment_rows),
                "held": delay_segments_passed,
                "rows": delay_segment_rows,
            },
        },
        "prospective_batching_regime": {
            "status": "HELD" if batching_passed == 6 else "REFUTED",
            "evaluated": len(batching_rows),
            "held": batching_passed,
            "rows": batching_rows,
        },
        "pricing_provenance_summary": {
            "schema": "simllm-batch-service-pricing-provenance-v1",
            "acceptance_status": "candidate",
            "calibration_claim": False,
            "record_device_kind_id": "nvidia-gh200-sm90",
            "lookup_hits": total_lookup_hits,
            "lookup_misses": total_lookup_misses,
            "exact_hits": total_exact_hits,
            "interpolated_hits": total_interpolated_hits,
            "selected_batch_sizes": sorted(selected_batches_union),
        },
        "curves": emitted_curves,
        "physical_sanity": {
            "minimum_step_ps": min(all_step_latencies),
            "maximum_step_ps": max(all_step_latencies),
            "minimum_decode_tokens_per_second": fraction_json(min(all_decode_rates)),
            "maximum_decode_tokens_per_second": fraction_json(max(all_decode_rates)),
            "packet_shard_serialization_floor_ps": PACKET_SHARD_FLOOR_PS,
            "packet_service_ps": packet_service_ps,
        },
    }


def run(args: argparse.Namespace) -> None:
    provenance = check_registry(args, require_clean=True)
    frozen = _load_json(EXPECTATIONS_PATH)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    observation = run_observation(args, provenance)
    _write_json(args.run_dir / "raw-observation.json", observation)
    compact = analyze_observation(observation, frozen)
    raw_path = args.run_dir / "raw-result.json"
    _write_json(raw_path, {**observation, "analysis": compact})
    raw_sha = _sha256(raw_path)
    compact["provenance"]["raw_result_sha256"] = raw_sha
    results_path = args.run_dir / "results.json"
    _write_json(results_path, compact)
    print(
        json.dumps(
            {
                "status": compact["status"],
                "raw_result_sha256": raw_sha,
                "results_sha256": _sha256(results_path),
                "held_out_bands": f"{compact['prospective_held_out_bands']['held']}/{compact['prospective_held_out_bands']['evaluated']}",
                "tput_segments": f"{compact['prospective_segment_directions']['throughput']['held']}/{compact['prospective_segment_directions']['throughput']['evaluated']}",
                "delay_segments": f"{compact['prospective_segment_directions']['per_token_request_delay']['held']}/{compact['prospective_segment_directions']['per_token_request_delay']['evaluated']}",
            },
            sort_keys=True,
        )
    )
    if compact["status"] != "PASS":
        raise SystemExit(
            f"SGL-36 study is {compact['status'].lower()}; retained raw evidence is in {raw_path.as_posix()}"
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--sglang-source", type=Path, required=True)
    parser.add_argument("--txt2bin", type=Path, required=True)
    parser.add_argument("--htsim-rnic", type=Path, required=True)
    parser.add_argument("--max-workers", type=int, default=6)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.max_workers < 1:
        raise SystemExit("--max-workers must be positive")
    if args.check_only:
        checked = check_registry(args, require_clean=False)
        print(json.dumps({"check_only": True, "provenance": checked}, sort_keys=True))
        return
    run(args)


if __name__ == "__main__":
    main()
