"""Run the frozen SGL-26 live in-process SGLang nonideal host step study."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.metadata
import json
import math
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

EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
FREEZE_COMMIT = "59e917355dc823b7cb7e9b8a9b8b7111e755e7d9"
REFREEZE_COMMIT = "384f5aac8871dc47071e584913d9aa2f13ffce1b"
EXPECTATIONS_SHA256 = (
    "70cff2baf35a4b1d37ccda59e98a5909bb1e7fcaeae73715d92be4cabae453ab"
)
EXPECTATIONS_SCHEMA = "simllm-sglang-live-host-step-expectations-v1"
RESULT_SCHEMA = "simllm-sglang-live-host-step-result-v1"
MAX_PUMP_STEPS = 128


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


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def fraction_json(value: Fraction) -> dict[str, int]:
    return {"numerator": value.numerator, "denominator": value.denominator}


def fraction_from_json(payload: dict[str, Any]) -> Fraction:
    return Fraction(int(payload["numerator"]), int(payload["denominator"]))


def prompt_token_ids(index: int, prompt_tokens: int) -> tuple[int, ...]:
    return tuple(1000 + 100 * index + step for step in range(prompt_tokens))


# Standard-library-only first-principles derivation for --check-only


def derived_geometry(dims: dict[str, int]) -> dict[str, int]:
    layers = dims["num_layers"]
    hidden = dims["hidden_size"]
    query_dim = dims["num_heads"] * dims["head_size"]
    kv_dim = dims["num_kv_heads"] * dims["head_size"]
    attention_params = layers * (
        hidden * (query_dim + 2 * kv_dim) + query_dim * hidden
    )
    expert_block = 3 * hidden * dims["moe_intermediate_size"] * layers
    mlp_resident_params = expert_block * dims["local_num_experts"]
    mlp_active_params = expert_block * dims["top_k"]
    weight_bytes = (attention_params + mlp_resident_params) * dims["dtype_bytes"]
    lm_head_bytes = hidden * dims["vocab_size"] * dims["dtype_bytes"]
    return {
        "attention_params": attention_params,
        "mlp_resident_params": mlp_resident_params,
        "mlp_active_params": mlp_active_params,
        "weight_bytes": weight_bytes,
        "lm_head_bytes": lm_head_bytes,
        "resident_bytes": weight_bytes + lm_head_bytes,
        "kv_bytes_per_token": (
            2
            * layers
            * dims["num_kv_heads"]
            * dims["head_size"]
            * dims["dtype_bytes"]
        ),
    }


def derived_provider_service_ps(document: dict[str, Any]) -> list[int]:
    dims = document["dims"]
    envelope = document["envelope"]
    geometry = derived_geometry(dims)
    values: list[int] = []
    for shape in document["workload"]["shapes"]:
        flops = (
            2
            * shape["new_tokens"]
            * (geometry["attention_params"] + geometry["mlp_active_params"])
            + 4
            * shape["attention_pairs"]
            * dims["num_layers"]
            * dims["num_heads"]
            * dims["head_size"]
            + 2 * shape["sampled"] * dims["hidden_size"] * dims["vocab_size"]
        )
        moved = (
            geometry["resident_bytes"]
            + shape["kv_tokens"] * geometry["kv_bytes_per_token"]
        )
        seconds = max(
            flops / (envelope["peak_flops"] * envelope["efficiency"]),
            moved / (envelope["mem_bandwidth"] * envelope["efficiency"]),
        )
        values.append(int(seconds * 10**12))
    return values


def derived_enclosures(document: dict[str, Any]) -> dict[str, list[int]]:
    layers = document["dims"]["num_layers"]
    service = derived_provider_service_ps(document)
    enclosures = {
        "ideal": [layers * (value // (layers * 1000)) for value in service]
    }
    for cell in document["cells"]:
        if cell["profile"] == "ideal":
            continue
        floor = cell["launch_floor_ps"]
        enclosures[cell["name"]] = [
            math.ceil(max(value, floor) / 1000) for value in service
        ]
    return enclosures


def check_only(document: dict[str, Any]) -> None:
    if _sha256(EXPECTATIONS_PATH) != EXPECTATIONS_SHA256:
        raise SystemExit("expectations.json SHA-256 drifted")
    if document.get("schema") != EXPECTATIONS_SCHEMA:
        raise SystemExit("expectations schema drifted")
    if document.get("status") != "EXPECTATIONS_ONLY":
        raise SystemExit("expectations status drifted")

    failures: list[str] = []

    def expect(name: str, derived: Any, frozen: Any) -> None:
        if derived != frozen:
            failures.append(f"{name}: derived {derived!r}, frozen {frozen!r}")

    geometry = derived_geometry(document["dims"])
    expect("geometry", geometry, document["geometry"])

    service = derived_provider_service_ps(document)
    expect("provider_service_ps", service, document["provider_service_ps"])

    points = document["points_ps_per_launch"]
    for cell in document["cells"]:
        floor = (
            0
            if cell["profile"] == "ideal"
            else cell["launch_count"] * points[cell["profile"]]
        )
        expect(
            f"cells.{cell['name']}.launch_floor_ps",
            floor,
            cell["launch_floor_ps"],
        )

    enclosures = derived_enclosures(document)
    expect("enclosed_calc_ns", enclosures, document["enclosed_calc_ns"])

    ep8_deltas = {
        name: [
            1000 * (val - base)
            for val, base in zip(vals, enclosures["ideal"], strict=True)
        ]
        for name, vals in enclosures.items()
        if name != "ideal"
    }
    expect(
        "ep8_step_latency_delta_ps",
        ep8_deltas,
        document["ep8_step_latency_delta_ps"],
    )

    ep8_metric_deltas = {
        name: {
            "ttft_delta_ps": deltas[0],
            "tpot_delta_ps": fraction_json(Fraction(sum(deltas[1:]), 3)),
        }
        for name, deltas in ep8_deltas.items()
    }
    expect(
        "ep8_metric_deltas_vs_ideal",
        ep8_metric_deltas,
        document["ep8_metric_deltas_vs_ideal"],
    )

    single_steps = {
        "ideal": list(service),
        **{
            name: [1000 * val for val in vals]
            for name, vals in enclosures.items()
            if name != "ideal"
        },
    }
    expect(
        "single_rank_step_latency_ps",
        single_steps,
        document["single_rank_step_latency_ps"],
    )

    single_metrics = {
        name: {
            "ttft_ps": vals[0],
            "tpot_ps": fraction_json(Fraction(sum(vals[1:]), 3)),
        }
        for name, vals in single_steps.items()
    }
    expect("single_rank_metrics", single_metrics, document["single_rank_metrics"])

    masked = sorted(
        cell["name"]
        for cell in document["cells"]
        if cell["profile"] != "ideal"
        and all(cell["launch_floor_ps"] <= val for val in service)
    )
    expect("masked_cells", masked, sorted(document["masked_cells"]))
    host_bound = sorted(
        cell["name"]
        for cell in document["cells"]
        if cell["profile"] != "ideal"
        and all(cell["launch_floor_ps"] > val for val in service)
    )
    expect("host_bound_cells", host_bound, sorted(document["host_bound_cells"]))

    envelope = document["envelope"]
    compute_floor = int(
        geometry["resident_bytes"]
        / (envelope["mem_bandwidth"] * envelope["efficiency"])
        * 10**12
    )
    expect(
        "physical_bounds_ps.compute_floor_derated_ps",
        compute_floor,
        document["physical_bounds_ps"]["compute_floor_derated_ps"],
    )
    expect(
        "physical_bounds_ps.ep8_step_floor_ps",
        compute_floor + document["physical_bounds_ps"]["fabric_propagation_floor_ps"],
        document["physical_bounds_ps"]["ep8_step_floor_ps"],
    )

    if failures:
        for item in failures:
            print(f"MISMATCH {item}")
        raise SystemExit(1)
    print("check-only: every frozen literal re-derives from the frozen constants")


def _git_head(path: Path = REPOSITORY_ROOT) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=path,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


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


def check_runtime_provenance(
    args: argparse.Namespace,
    document: dict[str, Any],
) -> dict[str, Any]:
    check_only(document)
    _require_ancestor(FREEZE_COMMIT)
    _require_ancestor(REFREEZE_COMMIT)
    _require_clean_worktree()

    for name in ("run_dir", "model_path", "sglang_source", "txt2bin", "htsim_rnic"):
        val = getattr(args, name)
        if val is None or not val.is_absolute():
            raise SystemExit(f"--{name.replace('_', '-')} must be an absolute path")

    if args.run_dir.exists():
        raise SystemExit(f"run directory already exists: {args.run_dir}")
    if args.run_dir.resolve().is_relative_to(REPOSITORY_ROOT):
        raise SystemExit("run directory must be outside the repository")

    frontend = document["frontend"]
    expected_py = tuple(int(p) for p in frontend["python_version"].split("."))
    if sys.version_info[:3] != expected_py:
        raise SystemExit(f"Python {frontend['python_version']} is required")
    if importlib.metadata.version("sglang") != frontend["version"]:
        raise SystemExit("installed SGLang version disagrees with freeze")
    if not args.sglang_source.is_dir() or _git_head(args.sglang_source) != frontend["commit"]:
        raise SystemExit("pinned SGLang source commit disagrees with freeze")

    model_cfg = args.model_path / "config.json"
    if not model_cfg.is_file() or _sha256(model_cfg) != document["model"]["config_sha256"]:
        raise SystemExit("cached Granite config.json SHA-256 disagrees with freeze")

    backend = document["native_backend"]
    if _sha256(args.htsim_rnic) != backend["htsim_rnic_sha256"]:
        raise SystemExit("htsim_rnic SHA-256 disagrees with freeze")
    if _sha256(args.txt2bin) != backend["txt2bin_sha256"]:
        raise SystemExit("txt2bin SHA-256 disagrees with freeze")
    if _gitlink("HEAD", "third_party/htsim") != backend["htsim_gitlink"]:
        raise SystemExit("third_party/htsim gitlink disagrees with freeze")
    if _gitlink("HEAD", "third_party/atlahs") != backend["atlahs_gitlink"]:
        raise SystemExit("third_party/atlahs gitlink disagrees with freeze")

    for env_name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "SIMLLM_SGLANG_ENABLE"):
        if os.environ.get(env_name) != "1":
            raise SystemExit(f"{env_name}=1 is required")

    pythonpath = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if not pythonpath or Path(pythonpath[0]).resolve() != REPOSITORY_ROOT:
        raise SystemExit("PYTHONPATH must begin with the active worktree")

    accepted_lock = document["accepted_live_replay_lock"]
    accepted_results = _load_json(
        REPOSITORY_ROOT / accepted_lock["source_results_path"]
    )
    found_lock = False
    for cell_row in accepted_results["cells"]:
        if cell_row["cell_id"] == accepted_lock["cell_id"]:
            found_lock = True
            off = cell_row["off_path"]
            if (
                off["final_clock_ps"] != accepted_lock["final_clock_ps"]
                or off["metrics"]["p0"]["ttft_ps"] != accepted_lock["ttft_ps"]
                or off["metrics"]["p0"]["tpot_ps"] != accepted_lock["tpot_ps"]
            ):
                raise SystemExit("accepted sglang_live_replay_v1 baseline drifted")
    if not found_lock:
        raise SystemExit("accepted sglang_live_replay_v1 cell missing")

    return {
        "atlahs_gitlink": backend["atlahs_gitlink"],
        "expectations_sha256": EXPECTATIONS_SHA256,
        "freeze_commit": FREEZE_COMMIT,
        "refreeze_commit": REFREEZE_COMMIT,
        "htsim_gitlink": backend["htsim_gitlink"],
        "htsim_rnic_sha256": backend["htsim_rnic_sha256"],
        "model_config_sha256": document["model"]["config_sha256"],
        "model_revision": document["model"]["revision"],
        "python_version": frontend["python_version"],
        "run_head": _git_head(),
        "sglang_commit": frontend["commit"],
        "sglang_version": frontend["version"],
        "txt2bin_sha256": backend["txt2bin_sha256"],
    }


def artifact_digest_summary(workdir: Path) -> dict[str, Any]:
    if not workdir.is_dir():
        return {"artifact_count": 0, "goal_files": 0, "rollup_sha256": _sha256_bytes(b"")}
    rows = sorted(
        (path.relative_to(workdir).as_posix(), _sha256(path))
        for path in workdir.rglob("*")
        if path.is_file()
    )
    joined = "".join(f"{name} {digest}\n" for name, digest in rows)
    return {
        "artifact_count": len(rows),
        "goal_files": sum(name.endswith(".goal") for name, _ in rows),
        "rollup_sha256": _sha256_bytes(joined.encode("utf-8")),
    }


def _execute_live_task(task: dict[str, Any]) -> dict[str, Any]:
    """Run one live in-process SGLang cell inside its own spawned process."""

    import torch

    from simllm.adapters.sglang import (
        SglangSchedulerPump,
        SimTpModelWorker,
        SimWorkerConfig,
        build_in_process_scheduler,
        configure,
        install,
        latest_worker,
        reset_configuration,
        select_sglang_host_model,
        tokenized_generate_request,
    )
    from simllm.backends import (
        HtsimRequestMetricReducer,
        HtsimStepSink,
        HtsimStepSinkConfig,
    )
    from simllm.compute import (
        GPU_ENVELOPES,
        HostInitiationModel,
        ModelDims,
        RooflineProvider,
    )
    from simllm.core import VirtualClock

    os.environ["SIMLLM_HTSIM_RNIC"] = str(task["htsim_rnic"])
    os.environ["SIMLLM_TXT2BIN"] = str(task["txt2bin"])
    torch.set_num_threads(4)

    cell_dir = Path(task["cell_dir"])
    cell_dir.mkdir(parents=True, exist_ok=True)
    step_records_path = cell_dir / "step-records.jsonl"
    sink_workdir = cell_dir / "htsim"

    dims = ModelDims(**task["dims"])
    mode = task["topology"]
    preseam = bool(task.get("preseam_reference", False))

    install()
    reset_configuration()

    if preseam:
        selection = None
        host_model = HostInitiationModel.ideal()
        gpu = GPU_ENVELOPES["b100"]
        provider = RooflineProvider(efficiency=0.7)
        worker_kw = {
            "host_model": host_model,
            "gpu": gpu,
            "compute_provider": provider,
        }
        sink_kw = {
            "host_model": host_model,
            "gpu": gpu,
            "provider": provider,
        }
    else:
        profile = task["profile"]
        launch_count = None if profile == "ideal" else int(task["launch_count"])
        selection = select_sglang_host_model(
            profile,
            launch_count=launch_count,
            provider_envelope="b100",
            efficiency=0.7,
        )
        worker_kw = selection.worker_overrides()
        sink_kw = selection.sink_overrides()

    sink: HtsimStepSink | None = None
    if mode == "ep8_sink":
        sink = HtsimStepSink(
            HtsimStepSinkConfig(
                profile=task["backend_profile"],
                tp_ranks=(0,),
                ep_ranks=tuple(range(int(task["ep_world"]))),
                dims=dims,
                workdir=sink_workdir,
                linkspeed_bps=int(task["linkspeed_bps"]),
                **sink_kw,
            )
        )
    elif mode == "single_rank_sink":
        sink = HtsimStepSink(
            HtsimStepSinkConfig(
                profile=task["backend_profile"],
                tp_ranks=(0,),
                ep_ranks=None,
                dims=dims,
                workdir=sink_workdir,
                linkspeed_bps=int(task["linkspeed_bps"]),
                **sink_kw,
            )
        )
    elif mode == "single_rank_nosink":
        sink = None
    else:
        raise ValueError(f"unsupported topology {mode!r}")

    configure(
        step_sink=sink,
        **worker_kw,
        config=SimWorkerConfig(
            mode="virtual",
            gpu=worker_kw["gpu"].name,
            efficiency=0.7,
            token_id=int(task["fabricated_token_id"]),
            sample_identity=bool(task["sample_identity"]),
            model_dims_override=dims,
            step_records_path=step_records_path.as_posix(),
        ),
    )

    workload = task["workload"]
    scheduler = build_in_process_scheduler(
        model_path=str(task["model_path"]),
        device=workload["device"],
        dtype=workload["dtype"],
        tp_size=int(workload["tp_size"]),
        page_size=int(workload["page_size"]),
        context_length=int(workload["context_length"]),
        max_total_tokens=int(workload["max_total_tokens"]),
        max_prefill_tokens=max(int(workload["max_total_tokens"]), 4096),
        max_running_requests=int(workload["max_running_requests"]),
        chunked_prefill_size=int(workload["chunked_prefill_size"]),
        enable_mixed_chunk=False,
        random_seed=int(workload["random_seed"]),
    )
    worker = latest_worker()
    if worker is None or not isinstance(worker, SimTpModelWorker):
        raise RuntimeError("SGLang did not construct SimTpModelWorker")
    if worker.step_sink is not sink:
        raise RuntimeError("SimTpModelWorker did not bind configured step_sink")
    worker.clock = VirtualClock()

    tree_cache_type = type(getattr(scheduler, "tree_cache", None)).__name__
    pump = SglangSchedulerPump(scheduler)
    request_ids = list(workload["request_ids"])
    prompt_len = int(workload["prompt_tokens"])
    max_new_tokens = int(workload["max_new_tokens"])
    arrived_at_ps = int(workload["arrived_at_ps"])

    reqs = [
        tokenized_generate_request(
            request_id=rid,
            input_token_ids=prompt_token_ids(idx, prompt_len),
            max_new_tokens=max_new_tokens,
            tokenizer=getattr(scheduler, "tokenizer", None),
        )
        for idx, rid in enumerate(request_ids)
    ]
    pump.submit(reqs)

    steps = 0
    while pump.has_unfinished_requests:
        outcome = pump.step()
        if outcome.ran_batch:
            steps += 1
        if steps > MAX_PUMP_STEPS:
            raise RuntimeError("pump exceeded MAX_PUMP_STEPS")

    records = tuple(worker.step_records)
    results = tuple(worker.step_results)
    if len(records) != len(results) or len(records) != steps:
        raise RuntimeError("step record/result cardinality disagrees with ran_batch count")

    arrivals = {rid: arrived_at_ps for rid in request_ids}
    reducer = HtsimRequestMetricReducer(arrivals)
    locality_by_step = (
        {o.step_index: o for o in sink.locality_outcomes}
        if sink is not None
        else {}
    )
    network_by_step = (
        {o.step_index: o for o in sink.outcomes}
        if sink is not None
        else {}
    )

    interval_failures = 0
    makespan_failures = 0
    inactive_failures = 0
    step_rows: list[dict[str, Any]] = []

    for rec, res in zip(records, results, strict=True):
        loc = locality_by_step.get(rec.step_index)
        net = network_by_step.get(rec.step_index)
        if loc is not None:
            fabric_sum = sum(
                composed
                for composed, fabric in zip(
                    loc.composed_phase_service_ps,
                    loc.fabric_phase_service_ps,
                    strict=True,
                )
                if fabric
            )
            if loc.compute_service_ps + fabric_sum != res.step_latency_ps:
                makespan_failures += 1
        emitted_metrics = reducer.consume(rec, res, loc)
        for m in emitted_metrics:
            if m.attribution.total_ps != m.latency_ps:
                interval_failures += 1
            if loc is not None and (
                m.attribution.kv_ps
                or m.attribution.dma_ps
                or m.attribution.nic_ps
                or m.attribution.control_ps
            ):
                inactive_failures += 1
        step_rows.append(
            {
                "completed_at_ps": res.completed_at_ps,
                "enclosed_calc_ns": (
                    sum(net.layer_calc_ns) if net is not None else None
                ),
                "exposed_host_ps": (
                    net.exposed_host_ps if net is not None else None
                ),
                "num_flows": net.num_flows if net is not None else 0,
                "provider_compute_ps": (
                    net.provider_compute_ps if net is not None else None
                ),
                "represented_bound": (
                    net.represented_bound if net is not None else None
                ),
                "step_index": rec.step_index,
                "step_latency_ps": res.step_latency_ps,
                "total_new_tokens": rec.total_new_tokens,
                "virtual_time_ps": rec.virtual_time_ps,
            }
        )

    reduced = {row.request_id: row for row in reducer.totals()}
    reduced_by_id = {
        rid: {
            "first_token_at_ps": r.first_token_at_ps,
            "last_token_at_ps": r.last_token_at_ps,
            "token_count": r.token_count,
            "tpot_ps": None if r.tpot_ps is None else fraction_json(r.tpot_ps),
            "ttft_ps": r.ttft_ps,
        }
        for rid, r in reduced.items()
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

    return {
        "artifact_summary": artifact_digest_summary(sink_workdir),
        "cell_key": task["cell_key"],
        "cell_name": task["cell_name"],
        "completions": completions,
        "conservation": {
            "inactive_component_failures": inactive_failures,
            "interval_failures": interval_failures,
            "makespan_failures": makespan_failures,
        },
        "final_clock_ps": worker.clock.now_ps,
        "gpu_name": worker.sim_gpu.name,
        "host_profile": worker.host_model.profile,
        "launch_count": worker.host_model.launch_count,
        "launch_floor_ps": worker.host_model.launch_floor_ps,
        "provider_envelope": (
            "b100" if selection is None else selection.provider_envelope
        ),
        "reduced_requests": reduced_by_id,
        "scheduler_type": type(scheduler).__name__,
        "sink_outcome_count": 0 if sink is None else len(sink.outcomes),
        "step_count": len(records),
        "step_records_bytes": step_records_path.stat().st_size,
        "step_records_path": step_records_path.as_posix(),
        "step_records_sha256": _sha256(step_records_path),
        "steps": step_rows,
        "topology": mode,
        "transfer_disclosure": (
            None if selection is None else selection.transfer_disclosure
        ),
        "tree_cache_type": tree_cache_type,
        "worker_type": type(worker).__name__,
    }


def _execute_offline_replays(
    ep8_cells: dict[str, dict[str, Any]],
    document: dict[str, Any],
    replay_root: Path,
    *,
    htsim_rnic: Path,
    txt2bin: Path,
) -> dict[str, list[dict[str, Any]]]:
    from simllm.adapters.sglang import select_sglang_host_model
    from simllm.backends import HtsimStepSink, HtsimStepSinkConfig
    from simllm.compute import ModelDims
    from simllm.core import step_records_from_jsonl

    os.environ["SIMLLM_HTSIM_RNIC"] = htsim_rnic.as_posix()
    os.environ["SIMLLM_TXT2BIN"] = txt2bin.as_posix()
    dims = ModelDims(**document["dims"])
    backend = document["native_backend"]
    replays: dict[str, list[dict[str, Any]]] = {}

    for cell in document["cells"]:
        name = cell["name"]
        live_info = ep8_cells[name]
        records = list(step_records_from_jsonl(Path(live_info["step_records_path"])))
        selection = select_sglang_host_model(
            cell["profile"],
            launch_count=None if cell["profile"] == "ideal" else cell["launch_count"],
            provider_envelope="b100",
            efficiency=0.7,
        )
        sink = HtsimStepSink(
            HtsimStepSinkConfig(
                profile=backend["profile"],
                tp_ranks=(0,),
                ep_ranks=tuple(range(int(backend["ep_world"]))),
                dims=dims,
                workdir=replay_root / name,
                linkspeed_bps=int(backend["linkspeed_bps"]),
                **selection.sink_overrides(),
            )
        )
        rows: list[dict[str, Any]] = []
        for rec in records:
            res = sink(rec)
            if res is None:
                raise RuntimeError("ep8 offline replay returned None")
            out = sink.outcomes[-1]
            rows.append(
                {
                    "completed_at_ps": res.completed_at_ps,
                    "enclosed_calc_ns": sum(out.layer_calc_ns),
                    "exposed_host_ps": out.exposed_host_ps,
                    "provider_compute_ps": out.provider_compute_ps,
                    "represented_bound": out.represented_bound,
                    "step_index": rec.step_index,
                    "step_latency_ps": res.step_latency_ps,
                }
            )
        replays[name] = rows
    return replays


def _execute_refusal_controls(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Run all 5 live adapter/worker refusal controls in an isolated process."""

    from simllm.adapters.sglang import (
        SglangSchedulerPump,
        SimWorkerConfig,
        build_in_process_scheduler,
        configure,
        install,
        reset_configuration,
        select_sglang_host_model,
        tokenized_generate_request,
    )
    from simllm.backends import HtsimStepSink, HtsimStepSinkConfig
    from simllm.compute import GPU_ENVELOPES, ModelDims

    os.environ["SIMLLM_HTSIM_RNIC"] = str(task["htsim_rnic"])
    os.environ["SIMLLM_TXT2BIN"] = str(task["txt2bin"])
    dims = ModelDims(**task["dims"])
    root = Path(task["refusals_dir"])
    root.mkdir(parents=True, exist_ok=True)
    model_path = str(task["model_path"])
    rows: list[dict[str, Any]] = []

    def _build_sched() -> Any:
        return build_in_process_scheduler(
            model_path=model_path,
            device="cpu",
            dtype="float32",
            tp_size=1,
            page_size=1,
            context_length=128,
            max_total_tokens=256,
            max_prefill_tokens=4096,
            max_running_requests=4,
            chunked_prefill_size=-1,
            enable_mixed_chunk=False,
            random_seed=173,
        )

    install()
    g440 = select_sglang_host_model("turing-cuda-graph", launch_count=440)
    g123 = select_sglang_host_model("turing-cuda-graph", launch_count=123)
    ideal = select_sglang_host_model("ideal")

    # RF1: worker nonideal, sink ideal
    reset_configuration()
    sink_ideal = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0,),
            ep_ranks=None,
            dims=dims,
            workdir=root / "rf1",
            **ideal.sink_overrides(),
        )
    )
    configure(
        step_sink=sink_ideal,
        **g440.worker_overrides(),
        config=SimWorkerConfig(mode="virtual", gpu=g440.gpu.name, model_dims_override=dims),
    )
    rf1_ok = False
    rf1_err = ""
    try:
        _build_sched()
    except RuntimeError as exc:
        rf1_ok = "same host model" in str(exc)
        rf1_err = f"{type(exc).__name__}: {exc}"
    rows.append({"control_id": "RF1_worker_nonideal_sink_ideal", "passed": rf1_ok, "error": rf1_err})

    # RF2: worker graph440, sink graph123
    reset_configuration()
    sink_123 = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0,),
            ep_ranks=None,
            dims=dims,
            workdir=root / "rf2",
            **g123.sink_overrides(),
        )
    )
    configure(
        step_sink=sink_123,
        **g440.worker_overrides(),
        config=SimWorkerConfig(mode="virtual", gpu=g440.gpu.name, model_dims_override=dims),
    )
    rf2_ok = False
    rf2_err = ""
    try:
        _build_sched()
    except RuntimeError as exc:
        rf2_ok = "same host model" in str(exc)
        rf2_err = f"{type(exc).__name__}: {exc}"
    rows.append({"control_id": "RF2_worker_graph440_sink_graph123", "passed": rf2_ok, "error": rf2_err})

    # RF3: calibrated host model paired with b100 GPU key
    reset_configuration()
    configure(
        step_sink=None,
        host_model=g440.host_model,
        gpu=GPU_ENVELOPES["b100"],
        compute_provider=g440.provider,
        config=SimWorkerConfig(mode="virtual", gpu="b100", model_dims_override=dims),
    )
    rf3_ok = False
    rf3_err = ""
    try:
        _build_sched()
    except ValueError as exc:
        rf3_ok = "gtx1660-ti-sm75" in str(exc)
        rf3_err = f"{type(exc).__name__}: {exc}"
    rows.append({"control_id": "RF3_calibrated_host_wrong_gpu_key", "passed": rf3_ok, "error": rf3_err})

    # RF4: nonideal worker paired with plain callable sink lacking host_model
    reset_configuration()
    configure(
        step_sink=lambda _record: None,
        **g440.worker_overrides(),
        config=SimWorkerConfig(mode="virtual", gpu=g440.gpu.name, model_dims_override=dims),
    )
    rf4_ok = False
    rf4_err = ""
    try:
        _build_sched()
    except RuntimeError as exc:
        rf4_ok = "host-model-aware step sink" in str(exc)
        rf4_err = f"{type(exc).__name__}: {exc}"
    rows.append({"control_id": "RF4_nonideal_worker_unaware_callable_sink", "passed": rf4_ok, "error": rf4_err})

    # RF5: custom sink carrying matching host_model returning None without noncollective_step_latency_ps
    class _IncompleteNonidealSink:
        def __init__(self, hm: Any) -> None:
            self.host_model = hm

        def __call__(self, _record: Any) -> None:
            return None

    reset_configuration()
    configure(
        step_sink=_IncompleteNonidealSink(g440.host_model),
        **g440.worker_overrides(),
        config=SimWorkerConfig(mode="virtual", gpu=g440.gpu.name, model_dims_override=dims),
    )
    rf5_ok = False
    rf5_err = ""
    try:
        sched = _build_sched()
        pump = SglangSchedulerPump(sched)
        pump.submit(
            [
                tokenized_generate_request(
                    request_id="rf5",
                    input_token_ids=prompt_token_ids(0, 8),
                    max_new_tokens=1,
                    tokenizer=getattr(sched, "tokenizer", None),
                )
            ]
        )
        pump.step()
    except RuntimeError as exc:
        rf5_ok = "noncollective_step_latency_ps" in str(exc)
        rf5_err = f"{type(exc).__name__}: {exc}"
    finally:
        reset_configuration()
    rows.append({"control_id": "RF5_nonideal_custom_sink_missing_noncollective_hook", "passed": rf5_ok, "error": rf5_err})

    return rows


def analyze_observation(
    observation: dict[str, Any],
    document: dict[str, Any],
) -> dict[str, Any]:
    fatal: list[str] = []
    ep8_cells = observation["ep8_sink"]
    ep8_ref = observation["ep8_reference_preseam"]
    sr_sink = observation["single_rank_sink"]
    sr_nosink = observation["single_rank_nosink"]
    lock_obs = observation["accepted_live_replay_lock"]
    replays = observation["offline_ep8_replays"]
    refusals = observation["refusal_controls"]

    request_ids = list(document["workload"]["request_ids"])
    max_new = int(document["workload"]["max_new_tokens"])
    bounds = document["physical_bounds_ps"]

    # G2, G4, G5 across all 22 primary live cells
    all_live = [
        *ep8_cells.values(),
        ep8_ref,
        *sr_sink.values(),
        *sr_nosink.values(),
    ]
    for cell_obs in all_live:
        if (
            cell_obs["scheduler_type"] != "Scheduler"
            or cell_obs["worker_type"] != "SimTpModelWorker"
            or cell_obs["tree_cache_type"] not in {"RadixCache", "UnifiedRadixCache"}
            or cell_obs["step_count"] != 4
        ):
            fatal.append("G2_live_scheduler_or_step_count_violation")
        for rid in request_ids:
            comp = cell_obs["completions"].get(rid)
            if (
                comp is None
                or comp["finish_reason"] != "length"
                or comp["output_token_count"] != max_new
                or comp["cached_token_count"] != 0
                or comp["retraction_count"] != 0
            ):
                fatal.append("G2_completion_cache_or_retraction_violation")
        cons = cell_obs["conservation"]
        if any(cons.values()):
            fatal.append("G4_metric_reducer_conservation_violation")
        if cell_obs["host_profile"] != "ideal" and (
            cell_obs["gpu_name"] != document["calibrated_device_key"]
            or cell_obs["provider_envelope"] != "b100"
            or not cell_obs["transfer_disclosure"]
        ):
            fatal.append("G4_hybrid_device_or_disclosure_violation")
        latencies = [int(s["step_latency_ps"]) for s in cell_obs["steps"]]
        if cell_obs["topology"] == "ep8_sink":
            if (
                min(latencies) < bounds["ep8_step_floor_ps"]
                or max(latencies) > bounds["ep8_step_ceiling_ps"]
            ):
                fatal.append("G5_ep8_step_outside_physical_bounds")
            for s in cell_obs["steps"]:
                fabric = int(s["step_latency_ps"]) - 1000 * int(s["enclosed_calc_ns"])
                if fabric < bounds["fabric_propagation_floor_ps"]:
                    fatal.append("G5_fabric_below_propagation_floor")
        else:
            if (
                min(latencies) < bounds["single_rank_step_floor_ps"]
                or max(latencies) > bounds["single_rank_step_ceiling_ps"]
            ):
                fatal.append("G5_single_rank_step_outside_physical_bounds")

    # G3: ideal vs pre-seam reference and accepted v2-batch4-unchunked live lock
    ideal_ep8 = ep8_cells["ideal"]
    if (
        ideal_ep8["step_records_sha256"] != ep8_ref["step_records_sha256"]
        or ideal_ep8["artifact_summary"] != ep8_ref["artifact_summary"]
        or ideal_ep8["steps"] != ep8_ref["steps"]
        or ideal_ep8["reduced_requests"] != ep8_ref["reduced_requests"]
    ):
        fatal.append("G3_ideal_vs_preseam_reference_disagreement")

    expected_lock = document["accepted_live_replay_lock"]
    lock_p0 = lock_obs["reduced_requests"]["p0"]
    if (
        lock_obs["step_count"] != expected_lock["step_count"]
        or lock_obs["step_records_bytes"] != expected_lock["step_records_bytes"]
        or lock_obs["step_records_sha256"] != expected_lock["step_records_sha256"]
        or lock_obs["final_clock_ps"] != expected_lock["final_clock_ps"]
        or lock_p0["ttft_ps"] != expected_lock["ttft_ps"]
        or lock_p0["tpot_ps"] != expected_lock["tpot_ps"]
    ):
        fatal.append("G3_accepted_live_replay_artifact_byte_drift")

    # Exact-oracle scoring (130 rows)
    e1_rows: list[dict[str, Any]] = []
    for cell in document["cells"]:
        name = cell["name"]
        for k, (live_step, rep_step, exp_c) in enumerate(
            zip(
                ep8_cells[name]["steps"],
                replays[name],
                document["provider_service_ps"],
                strict=True,
            )
        ):
            ok = (
                live_step["step_latency_ps"] == rep_step["step_latency_ps"]
                and live_step["completed_at_ps"] == rep_step["completed_at_ps"]
                and live_step["enclosed_calc_ns"] == rep_step["enclosed_calc_ns"]
                and live_step["provider_compute_ps"] == exp_c == rep_step["provider_compute_ps"]
                and live_step["exposed_host_ps"] == rep_step["exposed_host_ps"]
                and live_step["represented_bound"] == rep_step["represented_bound"]
            )
            e1_rows.append(
                {
                    "cell": name,
                    "live_step_latency_ps": live_step["step_latency_ps"],
                    "passed": ok,
                    "provider_compute_ps": live_step["provider_compute_ps"],
                    "replay_step_latency_ps": rep_step["step_latency_ps"],
                    "step_index": k,
                }
            )

    e2_rows: list[dict[str, Any]] = []
    for name, exp_deltas in sorted(document["ep8_step_latency_delta_ps"].items()):
        for k, exp_delta in enumerate(exp_deltas):
            obs_delta = (
                ep8_cells[name]["steps"][k]["step_latency_ps"]
                - ideal_ep8["steps"][k]["step_latency_ps"]
            )
            e2_rows.append(
                {
                    "cell": name,
                    "expected_delta_ps": exp_delta,
                    "observed_delta_ps": obs_delta,
                    "passed": obs_delta == exp_delta,
                    "step_index": k,
                }
            )

    e3_rows: list[dict[str, Any]] = []
    ideal_ttft = ideal_ep8["reduced_requests"]["p0"]["ttft_ps"]
    ideal_tpot = fraction_from_json(ideal_ep8["reduced_requests"]["p0"]["tpot_ps"])
    for name, exp_m in sorted(document["ep8_metric_deltas_vs_ideal"].items()):
        reqs = ep8_cells[name]["reduced_requests"]
        ttft_deltas = {
            reqs[rid]["ttft_ps"] - ideal_ep8["reduced_requests"][rid]["ttft_ps"]
            for rid in request_ids
        }
        tpot_deltas = {
            fraction_from_json(reqs[rid]["tpot_ps"])
            - fraction_from_json(ideal_ep8["reduced_requests"][rid]["tpot_ps"])
            for rid in request_ids
        }
        exp_ttft_d = int(exp_m["ttft_delta_ps"])
        exp_tpot_d = fraction_from_json(exp_m["tpot_delta_ps"])
        ttft_ok = ttft_deltas == {exp_ttft_d} and (
            reqs["p0"]["ttft_ps"] - ideal_ttft == exp_ttft_d
        )
        tpot_ok = tpot_deltas == {exp_tpot_d} and (
            fraction_from_json(reqs["p0"]["tpot_ps"]) - ideal_tpot == exp_tpot_d
        )
        e3_rows.append(
            {
                "cell": name,
                "expected": exp_ttft_d,
                "metric": "ttft_delta_ps",
                "observed": reqs["p0"]["ttft_ps"] - ideal_ttft,
                "passed": ttft_ok,
            }
        )
        e3_rows.append(
            {
                "cell": name,
                "expected": fraction_json(exp_tpot_d),
                "metric": "tpot_delta_ps",
                "observed": fraction_json(
                    fraction_from_json(reqs["p0"]["tpot_ps"]) - ideal_tpot
                ),
                "passed": tpot_ok,
            }
        )

    e4_rows: list[dict[str, Any]] = []
    for topo_name, topo_cells in (
        ("single_rank_sink", sr_sink),
        ("single_rank_nosink", sr_nosink),
    ):
        for cell in document["cells"]:
            name = cell["name"]
            exp_steps = document["single_rank_step_latency_ps"][name]
            for k, exp_lat in enumerate(exp_steps):
                obs_lat = topo_cells[name]["steps"][k]["step_latency_ps"]
                peer_lat = (
                    sr_nosink[name]["steps"][k]["step_latency_ps"]
                    if topo_name == "single_rank_sink"
                    else sr_sink[name]["steps"][k]["step_latency_ps"]
                )
                e4_rows.append(
                    {
                        "cell": name,
                        "expected_step_latency_ps": exp_lat,
                        "observed_step_latency_ps": obs_lat,
                        "passed": obs_lat == exp_lat == peer_lat,
                        "step_index": k,
                        "topology": topo_name,
                    }
                )

    e5_rows: list[dict[str, Any]] = []
    for name in ("ideal", "graph122", "graph123", "graph440", "eager567"):
        exp_sm = document["single_rank_metrics"][name]
        s_req = sr_sink[name]["reduced_requests"]
        n_req = sr_nosink[name]["reduced_requests"]
        ttft_ok = all(
            s_req[rid]["ttft_ps"] == n_req[rid]["ttft_ps"] == exp_sm["ttft_ps"]
            for rid in request_ids
        )
        tpot_ok = all(
            s_req[rid]["tpot_ps"] == n_req[rid]["tpot_ps"] == exp_sm["tpot_ps"]
            for rid in request_ids
        )
        e5_rows.append(
            {
                "cell": name,
                "expected": exp_sm["ttft_ps"],
                "metric": "single_rank_ttft_ps",
                "nosink_observed": n_req["p0"]["ttft_ps"],
                "passed": ttft_ok,
                "sink_observed": s_req["p0"]["ttft_ps"],
            }
        )
        e5_rows.append(
            {
                "cell": name,
                "expected": exp_sm["tpot_ps"],
                "metric": "single_rank_tpot_ps",
                "nosink_observed": n_req["p0"]["tpot_ps"],
                "passed": tpot_ok,
                "sink_observed": s_req["p0"]["tpot_ps"],
            }
        )

    # Behavioral 1-launch crossover (8 instances)
    b1_rows: list[dict[str, Any]] = []
    for masked_name, bound_name in (("graph122", "graph123"), ("eager41", "eager42")):
        m_cell = ep8_cells[masked_name]
        b_cell = ep8_cells[bound_name]
        ttft_inc = (
            b_cell["reduced_requests"]["p0"]["ttft_ps"]
            > m_cell["reduced_requests"]["p0"]["ttft_ps"]
        )
        tpot_inc = fraction_from_json(
            b_cell["reduced_requests"]["p0"]["tpot_ps"]
        ) > fraction_from_json(m_cell["reduced_requests"]["p0"]["tpot_ps"])
        for k in range(4):
            ms = m_cell["steps"][k]
            bs = b_cell["steps"][k]
            ok = (
                ms["exposed_host_ps"] == 0
                and ms["represented_bound"] == "memory"
                and bs["exposed_host_ps"] > 0
                and bs["represented_bound"] == "host-initiation"
                and bs["step_latency_ps"] > ms["step_latency_ps"]
                and ttft_inc
                and tpot_inc
            )
            b1_rows.append(
                {
                    "bound_cell": bound_name,
                    "bound_cell_bound": bs["represented_bound"],
                    "bound_exposed_host_ps": bs["exposed_host_ps"],
                    "masked_bound": ms["represented_bound"],
                    "masked_cell": masked_name,
                    "masked_exposed_host_ps": ms["exposed_host_ps"],
                    "passed": ok,
                    "step_index": k,
                    "tpot_increased": tpot_inc,
                    "ttft_increased": ttft_inc,
                }
            )

    all_exact = [*e1_rows, *e2_rows, *e3_rows, *e4_rows, *e5_rows]
    exact_passed = sum(1 for r in all_exact if r["passed"])
    beh_passed = sum(1 for r in b1_rows if r["passed"])
    refusal_passed = sum(1 for r in refusals if r["passed"])
    dedup_fatal = sorted(set(fatal))

    status = (
        "VOID"
        if dedup_fatal
        else (
            "PASS"
            if (
                exact_passed == len(all_exact) == 130
                and beh_passed == len(b1_rows) == 8
                and refusal_passed == len(refusals) == 5
            )
            else "REFUTED"
        )
    )

    return {
        "accepted_live_replay_lock": {
            "cell_id": expected_lock["cell_id"],
            "final_clock_ps": lock_obs["final_clock_ps"],
            "held": "G3_accepted_live_replay_artifact_byte_drift" not in dedup_fatal,
            "step_count": lock_obs["step_count"],
            "step_records_bytes": lock_obs["step_records_bytes"],
            "step_records_sha256": lock_obs["step_records_sha256"],
            "tpot_ps": lock_p0["tpot_ps"],
            "ttft_ps": lock_p0["ttft_ps"],
        },
        "authority_settlement": document["authority_settlement"],
        "behavioral_relations": {
            "evaluated": len(b1_rows),
            "passed": beh_passed,
            "rows": b1_rows,
            "status": "HELD" if beh_passed == 8 else "REFUTED",
        },
        "calibration_claim": False,
        "cells_summary": {
            "ep8_reference_preseam": {
                "artifact_summary": ep8_ref["artifact_summary"],
                "final_clock_ps": ep8_ref["final_clock_ps"],
                "step_records_sha256": ep8_ref["step_records_sha256"],
                "steps": ep8_ref["steps"],
                "tpot_ps": ep8_ref["reduced_requests"]["p0"]["tpot_ps"],
                "ttft_ps": ep8_ref["reduced_requests"]["p0"]["ttft_ps"],
            },
            "ep8_sink": {
                name: {
                    "artifact_summary": c["artifact_summary"],
                    "final_clock_ps": c["final_clock_ps"],
                    "gpu_name": c["gpu_name"],
                    "host_profile": c["host_profile"],
                    "launch_count": c["launch_count"],
                    "launch_floor_ps": c["launch_floor_ps"],
                    "provider_envelope": c["provider_envelope"],
                    "step_records_sha256": c["step_records_sha256"],
                    "steps": c["steps"],
                    "tpot_ps": c["reduced_requests"]["p0"]["tpot_ps"],
                    "ttft_ps": c["reduced_requests"]["p0"]["ttft_ps"],
                }
                for name, c in sorted(ep8_cells.items())
            },
            "single_rank_nosink": {
                name: {
                    "final_clock_ps": c["final_clock_ps"],
                    "step_latencies_ps": [s["step_latency_ps"] for s in c["steps"]],
                    "tpot_ps": c["reduced_requests"]["p0"]["tpot_ps"],
                    "ttft_ps": c["reduced_requests"]["p0"]["ttft_ps"],
                }
                for name, c in sorted(sr_nosink.items())
            },
            "single_rank_sink": {
                name: {
                    "final_clock_ps": c["final_clock_ps"],
                    "sink_outcome_count": c["sink_outcome_count"],
                    "step_latencies_ps": [s["step_latency_ps"] for s in c["steps"]],
                    "tpot_ps": c["reduced_requests"]["p0"]["tpot_ps"],
                    "ttft_ps": c["reduced_requests"]["p0"]["ttft_ps"],
                }
                for name, c in sorted(sr_sink.items())
            },
        },
        "exact_oracle": {
            "E1_live_vs_offline_replay": {
                "evaluated": len(e1_rows),
                "passed": sum(1 for r in e1_rows if r["passed"]),
                "rows": e1_rows,
            },
            "E2_ep8_step_deltas": {
                "evaluated": len(e2_rows),
                "passed": sum(1 for r in e2_rows if r["passed"]),
                "rows": e2_rows,
            },
            "E3_ep8_ttft_tpot_deltas": {
                "evaluated": len(e3_rows),
                "passed": sum(1 for r in e3_rows if r["passed"]),
                "rows": e3_rows,
            },
            "E4_single_rank_authority_steps": {
                "evaluated": len(e4_rows),
                "passed": sum(1 for r in e4_rows if r["passed"]),
                "rows": e4_rows,
            },
            "E5_single_rank_ttft_tpot": {
                "evaluated": len(e5_rows),
                "passed": sum(1 for r in e5_rows if r["passed"]),
                "rows": e5_rows,
            },
            "evaluated": len(all_exact),
            "passed": exact_passed,
            "status": "HELD" if exact_passed == 130 else "REFUTED",
        },
        "fatal_guards": {
            "evaluated": 5,
            "findings": dedup_fatal,
            "held": 5 - len(dedup_fatal),
            "status": "HELD" if not dedup_fatal else "VIOLATED",
        },
        "provenance": observation["provenance"],
        "refusal_controls": {
            "evaluated": len(refusals),
            "passed": refusal_passed,
            "rows": refusals,
            "status": "HELD" if refusal_passed == 5 else "REFUTED",
        },
        "schema": RESULT_SCHEMA,
        "status": status,
        "study": document["study"],
        "task": document["task"],
    }


def _child_entry(conn: Any, fn_name: str, payload: dict[str, Any]) -> None:
    try:
        fn = (
            _execute_live_task
            if fn_name == "live"
            else _execute_refusal_controls
        )
        conn.send({"ok": True, "result": fn(payload)})
    except BaseException as exc:  # noqa: BLE001
        import traceback

        conn.send(
            {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            }
        )
    finally:
        conn.close()


def _run_isolated_child(fn_name: str, payload: dict[str, Any]) -> Any:
    ctx = multiprocessing.get_context("spawn")
    recv_conn, send_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child_entry, args=(send_conn, fn_name, payload))
    proc.start()
    send_conn.close()
    try:
        msg = recv_conn.recv()
    finally:
        recv_conn.close()
        proc.join(timeout=300)
        if proc.is_alive():
            proc.kill()
            proc.join()
    if not msg.get("ok"):
        raise RuntimeError(f"child {fn_name} failed:\n{msg.get('error')}")
    if proc.exitcode != 0:
        raise RuntimeError(f"child {fn_name} exited with code {proc.exitcode}")
    return msg["result"]


def run_study(args: argparse.Namespace) -> None:
    document = _load_json(EXPECTATIONS_PATH)
    provenance = check_runtime_provenance(args, document)
    args.run_dir.mkdir(parents=True, exist_ok=False)

    backend = document["native_backend"]
    workload = document["workload"]
    tasks: list[dict[str, Any]] = []

    for topo in ("ep8_sink", "single_rank_sink", "single_rank_nosink"):
        for cell in document["cells"]:
            key = f"{topo}:{cell['name']}"
            tasks.append(
                {
                    "backend_profile": backend["profile"],
                    "cell_dir": (args.run_dir / "live" / topo / cell["name"]).as_posix(),
                    "cell_key": key,
                    "cell_name": cell["name"],
                    "dims": document["dims"],
                    "ep_world": backend["ep_world"],
                    "fabricated_token_id": workload["fabricated_token_id"],
                    "htsim_rnic": args.htsim_rnic.as_posix(),
                    "launch_count": cell["launch_count"],
                    "linkspeed_bps": backend["linkspeed_bps"],
                    "model_path": args.model_path.as_posix(),
                    "preseam_reference": False,
                    "profile": cell["profile"],
                    "sample_identity": workload["sample_identity"],
                    "topology": topo,
                    "txt2bin": args.txt2bin.as_posix(),
                    "workload": workload,
                }
            )

    tasks.append(
        {
            "backend_profile": backend["profile"],
            "cell_dir": (args.run_dir / "live" / "ep8_reference_preseam").as_posix(),
            "cell_key": "ep8_reference_preseam",
            "cell_name": "reference-preseam",
            "dims": document["dims"],
            "ep_world": backend["ep_world"],
            "fabricated_token_id": workload["fabricated_token_id"],
            "htsim_rnic": args.htsim_rnic.as_posix(),
            "launch_count": 0,
            "linkspeed_bps": backend["linkspeed_bps"],
            "model_path": args.model_path.as_posix(),
            "preseam_reference": True,
            "profile": "ideal",
            "sample_identity": workload["sample_identity"],
            "topology": "ep8_sink",
            "txt2bin": args.txt2bin.as_posix(),
            "workload": workload,
        }
    )

    lock = document["accepted_live_replay_lock"]
    lock_dims = {**document["dims"], "local_num_experts": lock["local_num_experts"]}
    lock_workload = {**workload, "max_new_tokens": lock["max_new_tokens"]}
    tasks.append(
        {
            "backend_profile": backend["profile"],
            "cell_dir": (args.run_dir / "live" / "accepted_live_replay_lock").as_posix(),
            "cell_key": "accepted_live_replay_lock",
            "cell_name": lock["cell_id"],
            "dims": lock_dims,
            "ep_world": backend["ep_world"],
            "fabricated_token_id": workload["fabricated_token_id"],
            "htsim_rnic": args.htsim_rnic.as_posix(),
            "launch_count": 0,
            "linkspeed_bps": backend["linkspeed_bps"],
            "model_path": args.model_path.as_posix(),
            "preseam_reference": False,
            "profile": "ideal",
            "sample_identity": workload["sample_identity"],
            "topology": "single_rank_nosink",
            "txt2bin": args.txt2bin.as_posix(),
            "workload": lock_workload,
        }
    )

    refusal_task = {
        "dims": document["dims"],
        "htsim_rnic": args.htsim_rnic.as_posix(),
        "model_path": args.model_path.as_posix(),
        "refusals_dir": (args.run_dir / "refusals").as_posix(),
        "txt2bin": args.txt2bin.as_posix(),
    }

    by_key: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.max_workers,
    ) as executor:
        futs = {
            executor.submit(_run_isolated_child, "live", item): item["cell_key"]
            for item in tasks
        }
        refusal_fut = executor.submit(
            _run_isolated_child,
            "refusals",
            refusal_task,
        )
        for fut in concurrent.futures.as_completed(futs):
            by_key[futs[fut]] = fut.result()
        refusals = refusal_fut.result()

    ep8_cells = {
        cell["name"]: by_key[f"ep8_sink:{cell['name']}"]
        for cell in document["cells"]
    }
    sr_sink = {
        cell["name"]: by_key[f"single_rank_sink:{cell['name']}"]
        for cell in document["cells"]
    }
    sr_nosink = {
        cell["name"]: by_key[f"single_rank_nosink:{cell['name']}"]
        for cell in document["cells"]
    }
    replays = _execute_offline_replays(
        ep8_cells,
        document,
        args.run_dir / "offline_replays",
        htsim_rnic=args.htsim_rnic,
        txt2bin=args.txt2bin,
    )

    observation = {
        "accepted_live_replay_lock": by_key["accepted_live_replay_lock"],
        "ep8_reference_preseam": by_key["ep8_reference_preseam"],
        "ep8_sink": ep8_cells,
        "offline_ep8_replays": replays,
        "provenance": provenance,
        "refusal_controls": refusals,
        "single_rank_nosink": sr_nosink,
        "single_rank_sink": sr_sink,
    }
    _write_json(args.run_dir / "raw-observation.json", observation)
    compact = analyze_observation(observation, document)
    raw_path = args.run_dir / "raw-result.json"
    _write_json(raw_path, {**observation, "analysis": compact})
    compact["provenance"]["raw_result_sha256"] = _sha256(raw_path)
    results_path = args.run_dir / "results.json"
    _write_json(results_path, compact)
    print(
        json.dumps(
            {
                "behavioral": f"{compact['behavioral_relations']['passed']}/{compact['behavioral_relations']['evaluated']}",
                "exact_oracle": f"{compact['exact_oracle']['passed']}/{compact['exact_oracle']['evaluated']}",
                "fatal_guards": f"{compact['fatal_guards']['held']}/{compact['fatal_guards']['evaluated']}",
                "refusals": f"{compact['refusal_controls']['passed']}/{compact['refusal_controls']['evaluated']}",
                "results_sha256": _sha256(results_path),
                "status": compact["status"],
            },
            sort_keys=True,
        )
    )
    if compact["status"] != "PASS":
        raise SystemExit(
            f"SGL-26 study finished with status {compact['status']}; see {raw_path.as_posix()}"
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--sglang-source", type=Path)
    parser.add_argument("--txt2bin", type=Path)
    parser.add_argument("--htsim-rnic", type=Path)
    parser.add_argument("--max-workers", type=int, default=8)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    document = _load_json(EXPECTATIONS_PATH)
    if args.check_only:
        check_only(document)
        return
    run_study(args)


if __name__ == "__main__":
    main()
