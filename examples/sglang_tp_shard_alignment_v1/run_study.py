"""Run the pre-registered SGL-27 composed SGLang TP shard alignment study."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"

EXPECTATIONS_FREEZE_COMMIT = "be44aa00ba6a6817d9ed19817894fee83d1859c0"
EXPECTATIONS_SHA256 = (
    "ff15ba81fdd9b275ce9e91902e6fda62d0819fdf43486b6fd7548e6624828356"
)

SGLANG_PINNED_COMMIT = "bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3"
MODEL_ID = "ibm-granite/granite-3.0-1b-a400m-instruct"
MODEL_REVISION = "ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445"

DEFAULT_ROUTING_TRACE = (
    REPOSITORY_ROOT
    / "examples"
    / "sglang_composed_deployment_v1"
    / "fixtures"
    / "routing-trace.jsonl"
)
ROUTING_TRACE_SHA256 = (
    "da0096b696564f365003d11565f4cbc5bed33ab47f7236c52b3ca7c989fd4982"
)

NUM_LAYERS = 24
HIDDEN_SIZE = 1024
INTERMEDIATE_SIZE = 512
NUM_HEADS = 16
NUM_KV_HEADS = 8
HEAD_SIZE = 64
VOCAB_SIZE = 49155
DTYPE_BYTES = 2
NUM_EXPERTS = 32
TOP_K = 8
MOE_INTERMEDIATE_SIZE = 512

ENGINE_RANK = 0
ARRIVAL_SPACING_PS = 1_000_000_000
PROFILE = "rnic-nn-fluid"
ROOFLINE_EFFICIENCY = 0.7
TURING_LAUNCH_COUNT = 440
LINK_400G = 400_000_000_000

SGLANG_DEVICE = "cpu"
SGLANG_DTYPE = "float32"
SGLANG_SEED = 173
SGLANG_PAGE_SIZE = 1
SGLANG_CONTEXT_LENGTH = 512
SGLANG_MAX_TOTAL_TOKENS = 4096
SGLANG_MAX_RUNNING_REQUESTS = 8
SGLANG_CHUNKED_PREFILL_SIZE = -1
TORCH_NUM_THREADS = 2

REQUEST_IDS = ("p0", "p1", "p2", "p3")
PROMPT_TOKENS = 8
MAX_NEW_TOKENS = 12

INTRA_ENVELOPE = "intra-node-fixed-cost-v1"
CROSS_ENVELOPE = "cross-node-fixed-cost-provisional-v1"

ACCEPTED_E2E_STEPS = 26
ACCEPTED_E2E_TTFT_US = {"p0": 270.05, "p1": 358.38, "p2": 483.60, "p3": 421.38}
ACCEPTED_E2E_TPOT_US = {"p0": 262.04, "p1": 268.70, "p2": 244.41, "p3": 214.95}
E2E_TOLERANCE_US = 0.01

PS_PER_US = 1_000_000


def _build_cell_specs() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    cells: dict[str, dict[str, Any]] = {}
    for host in ("ideal", "turing"):
        for arm in ("off", "lower", "upper"):
            cells[f"intra_tp8_ep8_{arm}_{host}"] = {
                "driver": "cohort",
                "tp_size": 8,
                "ep_size": 8,
                "tp_world_priced": 8,
                "ep_world_priced": 8,
                "tp_ranks": tuple(range(8)),
                "ep_ranks": tuple(range(8)),
                "hostnames": ("node-0",) * 8,
                "envelope": INTRA_ENVELOPE,
                "arm": arm,
                "host": host,
                "require_tp_shard_match": True,
            }
    for arm in ("off", "upper"):
        cells[f"intra_tp4_ep4_{arm}_ideal"] = {
            "driver": "cohort",
            "tp_size": 4,
            "ep_size": 4,
            "tp_world_priced": 4,
            "ep_world_priced": 4,
            "tp_ranks": tuple(range(4)),
            "ep_ranks": tuple(range(4)),
            "hostnames": ("node-0",) * 4,
            "envelope": INTRA_ENVELOPE,
            "arm": arm,
            "host": "ideal",
            "require_tp_shard_match": True,
        }
        cells[f"intra_tp2_ep2_{arm}_ideal"] = {
            "driver": "cohort",
            "tp_size": 2,
            "ep_size": 2,
            "tp_world_priced": 2,
            "ep_world_priced": 2,
            "tp_ranks": (0, 1),
            "ep_ranks": (0, 1),
            "hostnames": ("node-0",) * 2,
            "envelope": INTRA_ENVELOPE,
            "arm": arm,
            "host": "ideal",
            "require_tp_shard_match": True,
        }
    cells["intra_tp8_pure_off_ideal"] = {
        "driver": "cohort",
        "tp_size": 8,
        "ep_size": 1,
        "tp_world_priced": 8,
        "ep_world_priced": 1,
        "tp_ranks": tuple(range(8)),
        "ep_ranks": None,
        "hostnames": ("node-0",) * 8,
        "envelope": INTRA_ENVELOPE,
        "arm": "off",
        "host": "ideal",
        "require_tp_shard_match": True,
    }
    for arm in ("off", "lower"):
        cells[f"cross400_tp1_ep8_{arm}_ideal"] = {
            "driver": "cohort",
            "tp_size": 1,
            "ep_size": 1,
            "tp_world_priced": 1,
            "ep_world_priced": 8,
            "tp_ranks": (0,),
            "ep_ranks": tuple(range(8)),
            "hostnames": tuple(f"node-{r}" for r in range(8)),
            "envelope": CROSS_ENVELOPE,
            "arm": arm,
            "host": "ideal",
            "require_tp_shard_match": True,
        }
    cells["single_tp1_ep1_off_ideal"] = {
        "driver": "cohort",
        "tp_size": 1,
        "ep_size": 1,
        "tp_world_priced": 1,
        "ep_world_priced": 1,
        "tp_ranks": (0,),
        "ep_ranks": None,
        "hostnames": ("node-0",),
        "envelope": INTRA_ENVELOPE,
        "arm": "off",
        "host": "ideal",
        "require_tp_shard_match": True,
    }
    cells["compat_cross400_tp1_ep8_off_ideal"] = {
        "driver": "legacy_in_process",
        "tp_size": 1,
        "ep_size": 1,
        "tp_world_priced": 1,
        "ep_world_priced": 8,
        "tp_ranks": (0,),
        "ep_ranks": tuple(range(8)),
        "hostnames": tuple(f"node-{r}" for r in range(8)),
        "envelope": CROSS_ENVELOPE,
        "arm": "off",
        "host": "ideal",
        "require_tp_shard_match": False,
    }
    cells["compat_single_tp1_ep1_off_ideal"] = {
        "driver": "legacy_in_process",
        "tp_size": 1,
        "ep_size": 1,
        "tp_world_priced": 1,
        "ep_world_priced": 1,
        "tp_ranks": (0,),
        "ep_ranks": None,
        "hostnames": ("node-0",),
        "envelope": INTRA_ENVELOPE,
        "arm": "off",
        "host": "ideal",
        "require_tp_shard_match": False,
    }

    diag: dict[str, dict[str, Any]] = {}
    for host in ("ideal", "turing"):
        for arm in ("off", "lower", "upper"):
            diag[f"diag_unaligned_tp1_exec_tp8_priced_{arm}_{host}"] = {
                "driver": "legacy_in_process",
                "tp_size": 1,
                "ep_size": 1,
                "tp_world_priced": 8,
                "ep_world_priced": 8,
                "tp_ranks": tuple(range(8)),
                "ep_ranks": tuple(range(8)),
                "hostnames": ("node-0",) * 8,
                "envelope": INTRA_ENVELOPE,
                "arm": arm,
                "host": host,
                "require_tp_shard_match": False,
            }
    return cells, diag


CELLS, DIAGNOSTIC_CELLS = _build_cell_specs()
ALL_CELLS = {**CELLS, **DIAGNOSTIC_CELLS}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _raw_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_head(root: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _git_is_ancestor(root: Path, ancestor: str, commit: str) -> bool:
    res = subprocess.run(
        ["git", "-C", str(root), "merge-base", "--is-ancestor", ancestor, commit],
        check=False,
        capture_output=True,
        text=True,
    )
    return res.returncode == 0


def _git_clean(root: Path) -> bool:
    out = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return out == ""


def _prompt_token_ids(index: int) -> tuple[int, ...]:
    return tuple(1000 + 100 * index + step for step in range(PROMPT_TOKENS))


def _dims(tp_world: int, ep_world: int) -> Any:
    from simllm.compute import ModelDims

    return ModelDims(
        num_layers=NUM_LAYERS,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=INTERMEDIATE_SIZE // tp_world,
        num_heads=NUM_HEADS // tp_world,
        num_kv_heads=max(NUM_KV_HEADS // tp_world, 1),
        head_size=HEAD_SIZE,
        vocab_size=VOCAB_SIZE,
        dtype_bytes=DTYPE_BYTES,
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        moe_intermediate_size=MOE_INTERMEDIATE_SIZE,
        local_num_experts=NUM_EXPERTS // ep_world,
    )


def _physical_manifest(hostnames: tuple[str, ...]) -> Any:
    from simllm.placement import PlacementManifest, RankPlacement

    counts: dict[str, int] = {}
    ranks = []
    for global_rank, hostname in enumerate(hostnames):
        local_rank = counts.get(hostname, 0)
        counts[hostname] = local_rank + 1
        ranks.append(
            RankPlacement(
                global_rank=global_rank,
                hostname=hostname,
                local_rank=local_rank,
            )
        )
    return PlacementManifest(ranks=ranks)


def _declare_arrivals(bookkeeper: Any) -> dict[str, int]:
    from simllm.core import (
        BookkeepingScope,
        CreatedObjectKind,
        CreatedObjectRecord,
        CreatedObjectRef,
        ObjectOwner,
        OperationCorrelation,
    )

    arrivals = {
        rid: index * ARRIVAL_SPACING_PS for index, rid in enumerate(REQUEST_IDS)
    }
    facts = []
    for rid, arrived_ps in arrivals.items():
        digest = hashlib.sha256(rid.encode("utf-8")).hexdigest()
        facts.append(
            CreatedObjectRecord(
                ref=CreatedObjectRef(
                    kind=CreatedObjectKind.FRAMEWORK_REQUEST,
                    object_id=f"sglang-tp-shard-alignment-v1:{digest}",
                ),
                owner=ObjectOwner.FRAMEWORK,
                created_at_ps=arrived_ps,
                scope=BookkeepingScope(
                    correlation=OperationCorrelation(request_ids=(rid,)),
                ),
                native_id=rid,
                metadata=(
                    ("declared_arrival_ps", arrived_ps),
                    ("declared_max_new_tokens", MAX_NEW_TOKENS),
                ),
            )
        )
    bookkeeper.extend(facts)
    return arrivals


def _media_json(media: Any) -> dict[str, int]:
    return {
        "queue_ps": int(media.queue_ps),
        "kernel_ps": int(media.kernel_ps),
        "nvlink_ps": int(media.nvlink_ps),
        "fabric_ps": int(media.fabric_ps),
        "co_critical_ps": int(media.co_critical_ps),
        "collective_base_ps": int(media.collective_base_ps),
        "control_ps": int(media.control_ps),
        "total_ps": int(media.total_ps),
    }


def _coarse_json(attr: Any) -> dict[str, int]:
    return {
        "queue_ps": int(attr.queue_ps),
        "kv_ps": int(attr.kv_ps),
        "kernel_ps": int(attr.kernel_ps),
        "dma_ps": int(attr.dma_ps),
        "collective_ps": int(attr.collective_ps),
        "nic_ps": int(attr.nic_ps),
        "control_ps": int(attr.control_ps),
        "total_ps": int(attr.total_ps),
    }


def _independent_stdlib_recompute(
    step_rows: list[dict[str, Any]],
    arrivals_ps: dict[str, int],
) -> dict[str, dict[str, Any]]:
    """Independent standard-library recomputation of TTFT, TPOT, and MediumAttribution."""

    media_keys = (
        "queue_ps",
        "kernel_ps",
        "nvlink_ps",
        "fabric_ps",
        "co_critical_ps",
        "collective_base_ps",
        "control_ps",
    )
    active: set[str] = set()
    prev_end_ps: dict[str, int] = {}
    token_counts: dict[str, int] = dict.fromkeys(REQUEST_IDS, 0)
    first_token_ps: dict[str, int] = {}
    last_token_ps: dict[str, int] = {}
    pending_media: dict[str, dict[str, int]] = {
        rid: dict.fromkeys(media_keys, 0) for rid in REQUEST_IDS
    }
    ttft_media: dict[str, dict[str, int]] = {}
    decode_media: dict[str, dict[str, int]] = {
        rid: dict.fromkeys(media_keys, 0) for rid in REQUEST_IDS
    }

    for step in step_rows:
        start_ps = int(step["virtual_time_ps"])
        end_ps = int(step["completed_at_ps"])
        s_media = step["media"]
        scheduled_rids = [r["request_id"] for r in step["scheduled"]]
        sampled_rids = set(step["sampled_request_ids"])

        for rid in scheduled_rids:
            if rid not in active:
                active.add(rid)
                prev_end_ps[rid] = arrivals_ps[rid]

        for rid in list(active):
            if rid in scheduled_rids:
                gap = start_ps - prev_end_ps[rid]
                if gap < 0:
                    raise AssertionError(f"negative queue gap {gap} for {rid}")
                pending_media[rid]["queue_ps"] += gap
                for key in media_keys[1:]:
                    pending_media[rid][key] += int(s_media[key])
                prev_end_ps[rid] = end_ps
                if rid in sampled_rids:
                    token_counts[rid] += 1
                    snap = dict(pending_media[rid])
                    for key in media_keys:
                        pending_media[rid][key] = 0
                    if token_counts[rid] == 1:
                        first_token_ps[rid] = end_ps
                        ttft_media[rid] = snap
                    else:
                        for key, val in snap.items():
                            decode_media[rid][key] += val
                        last_token_ps[rid] = end_ps

    out: dict[str, dict[str, Any]] = {}
    for rid in REQUEST_IDS:
        ttft_ps = first_token_ps[rid] - arrivals_ps[rid]
        decode_span = last_token_ps[rid] - first_token_ps[rid]
        tpot = Fraction(decode_span, token_counts[rid] - 1)
        out[rid] = {
            "ttft_ps": ttft_ps,
            "tpot_num": tpot.numerator,
            "tpot_den": tpot.denominator,
            "ttft_media": {**ttft_media[rid], "total_ps": sum(ttft_media[rid].values())},
            "decode_media": {
                **decode_media[rid],
                "total_ps": sum(decode_media[rid].values()),
            },
        }
    return out


def _tree_digests(directory: Path) -> dict[str, str]:
    if not directory.is_dir():
        return {}
    return {
        str(p.relative_to(directory)).replace("\\", "/"): _raw_sha256(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def _run_child_cell(args: argparse.Namespace, name: str) -> None:
    import torch

    from simllm.adapters.sglang import install
    from simllm.adapters.sglang.host import select_sglang_host_model
    from simllm.adapters.sglang.pump import (
        SglangSchedulerPump,
        SglangTpCohortPump,
        _snapshot_rank,
        build_in_process_scheduler,
        tokenized_generate_request,
    )
    from simllm.adapters.sglang.worker import (
        SimWorkerConfig,
        configure,
        latest_worker,
        reset_configuration,
    )
    from simllm.backends import (
        HtsimRequestMetricReducer,
        HtsimStepSink,
        HtsimStepSinkConfig,
        attribute_step_detail,
    )
    from simllm.compute.transformer import step_kernels
    from simllm.core import RequestBookkeeper, framework_request_arrivals, sampled_request_ids
    from simllm.preplay import project_framework_routing
    from simllm.traffic import (
        ExpertPlacementSnapshot,
        RoutedMoeSupply,
        layer_tp_allreduce_sites,
        step_moe_alltoalls,
        step_tp_allreduces,
    )
    from simllm.workload import AdmissionMode, RequestAdmissionGate

    if args.txt2bin is not None:
        os.environ["SIMLLM_TXT2BIN"] = str(args.txt2bin)
    os.environ["SIMLLM_HTSIM_RNIC"] = str(args.htsim_rnic)
    torch.set_num_threads(TORCH_NUM_THREADS)

    spec = ALL_CELLS[name]
    cell_dir = args.output_dir / "cells" / name
    cell_dir.mkdir(parents=True, exist_ok=False)

    bookkeeper = RequestBookkeeper()
    declared = _declare_arrivals(bookkeeper)
    arrivals = {
        a.request_id: a.arrived_at_ps
        for a in framework_request_arrivals(bookkeeper.snapshot())
    }
    if arrivals != declared:
        raise RuntimeError("arrivals mismatch")

    ep_ranks = spec["ep_ranks"]
    supply = None
    if ep_ranks is not None:
        ep_world = len(ep_ranks)
        routed = project_framework_routing(args.routing_trace)
        placement = ExpertPlacementSnapshot(
            placement_epoch=0,
            expert_owners=tuple(
                (layer, expert, expert % ep_world)
                for layer in range(NUM_LAYERS)
                for expert in range(NUM_EXPERTS)
            ),
        )
        supply = RoutedMoeSupply(
            engine_rank=ENGINE_RANK,
            routed_experts=routed,
            placements=(placement,),
            step_placement_epochs=tuple((step, 0) for step in range(4096)),
        )

    dims = _dims(int(spec["tp_world_priced"]), int(spec["ep_world_priced"]))
    host_key = "ideal" if spec["host"] == "ideal" else "turing-cuda-graph"
    selection = select_sglang_host_model(
        host_key,
        launch_count=None if spec["host"] == "ideal" else TURING_LAUNCH_COUNT,
        efficiency=ROOFLINE_EFFICIENCY,
    )
    htsim_dir = cell_dir / "htsim"
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile=PROFILE,
            tp_ranks=spec["tp_ranks"],
            dims=dims,
            workdir=htsim_dir,
            ep_ranks=ep_ranks,
            linkspeed_bps=LINK_400G,
            routed_moe_supply=supply,
            placement_manifest=_physical_manifest(spec["hostnames"]),
            collective_fixed_cost_envelope=spec["envelope"],
            collective_fixed_cost_arm=spec["arm"],
            **selection.sink_overrides(),
        )
    )

    steps_jsonl = cell_dir / "steps.jsonl"
    reset_configuration()
    install()
    configure(
        step_sink=sink,
        dims=dims,
        config=SimWorkerConfig(
            mode="virtual",
            efficiency=ROOFLINE_EFFICIENCY,
            step_records_path=str(steps_jsonl),
            require_tp_shard_match=bool(spec["require_tp_shard_match"]),
        ),
        **selection.worker_overrides(),
    )

    started = time.time()
    rank_snaps = ()
    consensus_rows: list[dict[str, Any]] = []

    if spec["driver"] == "cohort":
        cohort = SglangTpCohortPump(
            model_path=str(args.granite_model),
            device=SGLANG_DEVICE,
            dtype=SGLANG_DTYPE,
            tp_size=int(spec["tp_size"]),
            ep_size=int(spec["ep_size"]),
            page_size=SGLANG_PAGE_SIZE,
            context_length=SGLANG_CONTEXT_LENGTH,
            max_total_tokens=SGLANG_MAX_TOTAL_TOKENS,
            max_running_requests=SGLANG_MAX_RUNNING_REQUESTS,
            chunked_prefill_size=SGLANG_CHUNKED_PREFILL_SIZE,
            random_seed=SGLANG_SEED,
            torch_num_threads=TORCH_NUM_THREADS,
        )
        try:
            worker = cohort.worker
            gate = RequestAdmissionGate(
                worker.clock,
                bookkeeper,
                mode=AdmissionMode.ARRIVAL_GATED,
            )

            def _submit_cohort(arrival: Any) -> None:
                idx = REQUEST_IDS.index(arrival.request_id)
                cohort.submit(
                    [
                        tokenized_generate_request(
                            request_id=arrival.request_id,
                            input_token_ids=_prompt_token_ids(idx),
                            max_new_tokens=MAX_NEW_TOKENS,
                        )
                    ]
                )

            while gate.has_pending or cohort.has_unfinished_requests:
                gate.admit_ready(_submit_cohort)
                if cohort.has_unfinished_requests:
                    cohort.step()
                elif gate.has_pending:
                    gate.advance_to_next_arrival()

            emitted = dict(cohort.emitted_token_ids)
            completions = list(cohort.completions)
            consensus_rows = [
                {
                    "all_ranks_agreed": c.all_ranks_agreed,
                    "batch_size": c.batch_size,
                    "clock_now_ps": c.clock_now_ps,
                    "forward_mode": c.forward_mode,
                    "output_grew_request_ids": list(c.output_grew_request_ids),
                    "ran_batch": c.ran_batch,
                    "rank_count": c.rank_count,
                    "scheduled_request_ids": list(c.scheduled_request_ids),
                    "step_ordinal": c.step_ordinal,
                }
                for c in cohort.step_consensus
            ]
        finally:
            rank_snaps = cohort.close()
    else:
        scheduler = build_in_process_scheduler(
            model_path=str(args.granite_model),
            device=SGLANG_DEVICE,
            dtype=SGLANG_DTYPE,
            tp_size=int(spec["tp_size"]),
            page_size=SGLANG_PAGE_SIZE,
            context_length=SGLANG_CONTEXT_LENGTH,
            max_total_tokens=SGLANG_MAX_TOTAL_TOKENS,
            max_running_requests=SGLANG_MAX_RUNNING_REQUESTS,
            chunked_prefill_size=SGLANG_CHUNKED_PREFILL_SIZE,
            random_seed=SGLANG_SEED,
        )
        worker_opt = latest_worker()
        if worker_opt is None:
            raise RuntimeError("legacy scheduler did not construct SimTpModelWorker")
        worker = worker_opt
        pump = SglangSchedulerPump(scheduler)
        gate = RequestAdmissionGate(
            worker.clock,
            bookkeeper,
            mode=AdmissionMode.ARRIVAL_GATED,
        )

        def _submit_legacy(arrival: Any) -> None:
            idx = REQUEST_IDS.index(arrival.request_id)
            pump.submit(
                [
                    tokenized_generate_request(
                        request_id=arrival.request_id,
                        input_token_ids=_prompt_token_ids(idx),
                        max_new_tokens=MAX_NEW_TOKENS,
                    )
                ]
            )

        while gate.has_pending or pump.has_unfinished_requests:
            gate.admit_ready(_submit_legacy)
            if pump.has_unfinished_requests:
                pump.step()
            elif gate.has_pending:
                gate.advance_to_next_arrival()

        emitted = dict(pump.emitted_token_ids)
        completions = list(pump.completions)
        rank_snaps = (_snapshot_rank(scheduler, pump, worker),)

    wall_s = round(time.time() - started, 3)

    records = tuple(worker.step_records)
    results = tuple(worker.step_results)
    locality_by_step = {o.step_index: o for o in sink.locality_outcomes}
    collective_by_step = {o.step_index: o for o in sink.collective_timing_outcomes}

    step0_rec = records[0]
    step0_num_sampled = (
        len(step0_rec.scheduled)
        if step0_rec.num_sampled is None
        else int(step0_rec.num_sampled)
    )
    step0_kernels = {
        k.name: int(k.bytes_moved)
        for k in step_kernels(dims, step0_rec, step0_num_sampled)
    }

    reducer = HtsimRequestMetricReducer(arrivals)
    step_rows: list[dict[str, Any]] = []
    conservation_ok = True
    total_backend_runs = 0
    total_directed_bytes = 0
    total_nvlink_bytes = 0
    total_fabric_bytes = 0
    tp_allreduce_counts: set[int] = set()
    moe_alltoall_counts: set[int] = set()
    artifact_counts: set[int] = set()
    surcharge_sums: set[int] = set()
    evidence_counts_step0: dict[str, int] = {}
    surcharge_by_class_step0: dict[str, int] = {}

    for rec, res in zip(records, results, strict=True):
        loc = locality_by_step.get(rec.step_index)
        col = collective_by_step.get(rec.step_index)
        detail = attribute_step_detail(res, loc)
        metrics = reducer.consume(rec, res, loc)

        if detail.attribution.total_ps != res.step_latency_ps:
            conservation_ok = False
        if detail.media.total_ps != res.step_latency_ps:
            conservation_ok = False

        for m in metrics:
            if m.attribution.total_ps != m.latency_ps:
                conservation_ok = False
            if m.attribution.kv_ps or m.attribution.dma_ps or m.attribution.nic_ps:
                conservation_ok = False
            if loc is not None and m.attribution.control_ps != 0:
                conservation_ok = False

        allreduces = step_tp_allreduces(
            rec, dims, spec["tp_ranks"], ep_ranks=ep_ranks, routed_supply=supply
        )
        alltoalls = (
            step_moe_alltoalls(rec, dims, ep_ranks, routed_supply=supply)
            if ep_ranks is not None
            else ()
        )
        sites = layer_tp_allreduce_sites(
            rec, dims, ep_ranks=ep_ranks, routed_supply=supply
        )
        tp_allreduce_counts.add(len(allreduces))
        moe_alltoall_counts.add(len(alltoalls))

        if loc is not None:
            artifact_counts.add(loc.artifact_count)
            total_backend_runs += loc.backend_runs
            total_directed_bytes += loc.total_directed_bytes
            total_nvlink_bytes += loc.nvlink_directed_bytes
            total_fabric_bytes += loc.fabric_directed_bytes
            if sum(loc.composed_phase_service_ps) != res.step_latency_ps:
                conservation_ok = False
        else:
            artifact_counts.add(0)

        if col is not None:
            surcharge_sums.add(
                sum(a.collective_base_latency_ps for a in col.artifacts)
            )
            if rec.step_index == 0:
                if hasattr(col, "count_by_evidence_class"):
                    evidence_counts_step0 = dict(col.count_by_evidence_class)
                    surcharge_by_class_step0 = dict(
                        col.surcharge_by_evidence_class_ps
                    )
                else:
                    for art in col.artifacts:
                        if art.collective_operation_id is None:
                            continue
                        if art.collective_base_latency_ps == 0 and col.arm != "off":
                            continue
                        if spec["envelope"] == INTRA_ENVELOPE and ":tp-" in art.collective_operation_id:
                            ecls = "calibrated"
                        else:
                            ecls = "transferred-at-use"
                        evidence_counts_step0[ecls] = (
                            evidence_counts_step0.get(ecls, 0) + 1
                        )
                        surcharge_by_class_step0[ecls] = (
                            surcharge_by_class_step0.get(ecls, 0)
                            + art.collective_base_latency_ps
                        )

        step_rows.append(
            {
                "attribution": _coarse_json(detail.attribution),
                "completed_at_ps": int(res.completed_at_ps),
                "media": _media_json(detail.media),
                "num_sampled": rec.num_sampled,
                "sampled_request_ids": list(sampled_request_ids(rec)),
                "scheduled": [
                    {
                        "context_length": s.context_length,
                        "num_cached_tokens": s.num_cached_tokens,
                        "num_new_tokens": s.num_new_tokens,
                        "phase": s.phase.value,
                        "request_id": s.request_id,
                    }
                    for s in rec.scheduled
                ],
                "sites": list(sites),
                "step_index": int(rec.step_index),
                "step_latency_ps": int(res.step_latency_ps),
                "virtual_time_ps": int(rec.virtual_time_ps),
            }
        )

    totals = {row.request_id: row for row in reducer.totals()}
    if set(totals) != set(REQUEST_IDS):
        conservation_ok = False

    stdlib_check = _independent_stdlib_recompute(step_rows, arrivals)
    stdlib_exact = True
    requests_out: dict[str, Any] = {}
    for rid in REQUEST_IDS:
        item = totals[rid]
        tpot = item.tpot_ps
        if (
            tpot is None
            or item.token_count != MAX_NEW_TOKENS
            or len(emitted.get(rid, ())) != MAX_NEW_TOKENS
            or item.ttft_attribution.total_ps != item.ttft_ps
            or item.ttft_media.total_ps != item.ttft_ps
            or item.decode_attribution.total_ps
            != item.last_token_at_ps - item.first_token_at_ps
            or item.decode_media.total_ps
            != item.last_token_at_ps - item.first_token_at_ps
        ):
            conservation_ok = False
        ref = stdlib_check[rid]
        if (
            tpot is None
            or item.ttft_ps != ref["ttft_ps"]
            or tpot.numerator != ref["tpot_num"]
            or tpot.denominator != ref["tpot_den"]
            or _media_json(item.ttft_media) != ref["ttft_media"]
            or _media_json(item.decode_media) != ref["decode_media"]
        ):
            stdlib_exact = False
        requests_out[rid] = {
            "decode_media": _media_json(item.decode_media),
            "first_token_ps": int(item.first_token_at_ps),
            "last_token_ps": int(item.last_token_at_ps),
            "output_tokens": int(item.token_count),
            "tpot_den": 1 if tpot is None else int(tpot.denominator),
            "tpot_float_ps": 0.0 if tpot is None else float(tpot),
            "tpot_num": 0 if tpot is None else int(tpot.numerator),
            "ttft_media": _media_json(item.ttft_media),
            "ttft_ps": int(item.ttft_ps),
        }

    if any(
        comp.finish_reason != "length" or comp.output_token_count != MAX_NEW_TOKENS
        for comp in completions
    ) or len(completions) != len(REQUEST_IDS):
        conservation_ok = False

    summary = {
        "artifact_counts": sorted(artifact_counts),
        "backend_runs": total_backend_runs,
        "cell_id": name,
        "consensus_steps": consensus_rows,
        "conservation_ok": conservation_ok,
        "declared_tp_ranks": list(spec["tp_ranks"]),
        "driver": spec["driver"],
        "ep_size": int(spec["ep_size"]),
        "evidence_counts_step0": evidence_counts_step0,
        "fabric_directed_bytes": total_fabric_bytes,
        "htsim_digests": _tree_digests(htsim_dir),
        "max_batch_size": max(len(r["scheduled"]) for r in step_rows),
        "moe_alltoall_counts": sorted(moe_alltoall_counts),
        "nvlink_directed_bytes": total_nvlink_bytes,
        "rank_snapshots": [
            {
                "cached_tokens": [[k, v] for k, v in s.cached_tokens],
                "emitted_token_ids": [[k, list(v)] for k, v in s.emitted_token_ids],
                "executed_tp_size": s.executed_tp_size,
                "final_clock_ps": s.final_clock_ps,
                "intermediate_size": s.intermediate_size,
                "local_num_experts": s.local_num_experts,
                "moe_ep_rank": s.moe_ep_rank,
                "num_heads": s.num_heads,
                "num_kv_heads": s.num_kv_heads,
                "ps_attn_tp_size": s.ps_attn_tp_size,
                "ps_moe_ep_size": s.ps_moe_ep_size,
                "ps_tp_size": s.ps_tp_size,
                "step_count": s.step_count,
                "tp_group_world_size": s.tp_group_world_size,
                "tp_rank": s.tp_rank,
            }
            for s in rank_snaps
        ],
        "requests": requests_out,
        "require_tp_shard_match": bool(spec["require_tp_shard_match"]),
        "stdlib_exact": stdlib_exact,
        "step0_bytes_total": sum(step0_kernels.values()),
        "step0_kernel_bytes": step0_kernels,
        "step0_kernel_ps": int(step_rows[0]["media"]["kernel_ps"]),
        "step0_latency_ps": int(step_rows[0]["step_latency_ps"]),
        "step_count": len(step_rows),
        "step_latencies_ps": [int(r["step_latency_ps"]) for r in step_rows],
        "steps_jsonl_sha256": _raw_sha256(steps_jsonl),
        "summed_ttft_ps": sum(r["ttft_ps"] for r in requests_out.values()),
        "surcharge_by_class_step0": surcharge_by_class_step0,
        "surcharge_sums": sorted(surcharge_sums),
        "total_directed_bytes": total_directed_bytes,
        "tp_allreduce_counts": sorted(tp_allreduce_counts),
        "tp_size": int(spec["tp_size"]),
        "wall_s": wall_s,
    }
    (cell_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _run_refusal_controls(args: argparse.Namespace) -> list[dict[str, Any]]:
    import types

    from simllm.adapters.sglang import (
        SglangTpCohortPump,
        SimWorkerConfig,
        build_in_process_scheduler,
        configure,
        install,
        reset_configuration,
        validate_tp_shard_alignment,
    )
    from simllm.backends import HtsimStepSink, HtsimStepSinkConfig
    from simllm.core import RequestPhase, ScheduledRequest, StepRecord

    d8 = _dims(8, 8)
    d1 = _dims(1, 8)
    mcfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(
            hidden_size=HIDDEN_SIZE,
            intermediate_size=INTERMEDIATE_SIZE,
            num_attention_heads=NUM_HEADS,
            num_key_value_heads=NUM_KV_HEADS,
        ),
        num_attention_heads=NUM_HEADS,
        get_num_kv_heads=lambda tp: max(NUM_KV_HEADS // tp, 1),
    )

    # R1: live in-process scheduler at tp_size=1 with require_tp_shard_match=True
    # and declared tp_ranks=(0..7) must fail closed during worker construction.
    r1_ok = False
    with tempfile.TemporaryDirectory(dir=args.output_dir) as td:
        sink8 = HtsimStepSink(
            HtsimStepSinkConfig(
                profile=PROFILE,
                tp_ranks=tuple(range(8)),
                dims=d8,
                workdir=Path(td) / "r1",
                ep_ranks=tuple(range(8)),
                placement_manifest=_physical_manifest(("node-0",) * 8),
            )
        )
        reset_configuration()
        install()
        configure(
            step_sink=sink8,
            dims=d8,
            config=SimWorkerConfig(mode="virtual", require_tp_shard_match=True),
        )
        try:
            build_in_process_scheduler(
                model_path=str(args.granite_model),
                device=SGLANG_DEVICE,
                dtype=SGLANG_DTYPE,
                tp_size=1,
                page_size=SGLANG_PAGE_SIZE,
                context_length=SGLANG_CONTEXT_LENGTH,
                max_total_tokens=SGLANG_MAX_TOTAL_TOKENS,
                max_running_requests=SGLANG_MAX_RUNNING_REQUESTS,
                chunked_prefill_size=SGLANG_CHUNKED_PREFILL_SIZE,
                random_seed=SGLANG_SEED,
            )
        except ValueError as exc:
            if "disagrees with declared step-sink tp_ranks" in str(exc):
                r1_ok = True
        finally:
            reset_configuration()

    # R2: executed tp_size=8 with tp_ranks=(0,) or tp_ranks=(0, 1, 2, 3) rejected.
    r2_ok = True
    for bad_ranks in ((0,), (0, 1, 2, 3)):
        bad_sink = types.SimpleNamespace(
            config=types.SimpleNamespace(tp_ranks=bad_ranks, dims=d8)
        )
        try:
            validate_tp_shard_alignment(mcfg, 8, d8, bad_sink)
            r2_ok = False
        except ValueError:
            pass

    # R3: executed tp_size=8 with unsharded tp=1 ModelDims (554,047,488 bytes) rejected.
    r3_ok = False
    bad_dims_sink = types.SimpleNamespace(
        config=types.SimpleNamespace(tp_ranks=tuple(range(8)), dims=d1)
    )
    try:
        validate_tp_shard_alignment(mcfg, 8, d1, bad_dims_sink)
    except ValueError as exc:
        if "num_heads=16 disagrees" in str(exc):
            r3_ok = True

    # R4: non-bool require_tp_shard_match and indivisible (tp_size=4, ep_size=3) cohort rejected.
    r4_bool_ok = False
    try:
        SimWorkerConfig(require_tp_shard_match=1)  # type: ignore[arg-type]
    except TypeError:
        r4_bool_ok = True
    r4_div_ok = False
    try:
        SglangTpCohortPump(
            model_path=str(args.granite_model),
            tp_size=4,
            ep_size=3,
        )
    except ValueError as exc:
        if "divisible" in str(exc):
            r4_div_ok = True
    r4_ok = r4_bool_ok and r4_div_ok

    # R5: BACK-44 mismatched tp_ranks=(0, 1) with ep_ranks=(0, 1, 2, 3) still fails closed.
    r5_ok = False
    with tempfile.TemporaryDirectory(dir=args.output_dir) as td:
        sink_b44 = HtsimStepSink(
            HtsimStepSinkConfig(
                profile=PROFILE,
                tp_ranks=(0, 1),
                dims=_dims(2, 4),
                workdir=Path(td) / "r5",
                ep_ranks=(0, 1, 2, 3),
                placement_manifest=_physical_manifest(("node-0",) * 4),
            )
        )
        rec = StepRecord(
            step_index=0,
            virtual_time_ps=0,
            scheduled=[ScheduledRequest("p0", RequestPhase.PREFILL, 8, 0, 8)],
            num_sampled=1,
            sampled_request_ids=["p0"],
        )
        try:
            sink_b44(rec)
        except ValueError as exc:
            if "graph cannot be represented by ordered GOAL artifacts" in str(exc):
                r5_ok = True

    return [
        {
            "id": "R1",
            "name": "R1_require_tp_shard_match_rejects_tp_size_1_with_tp_ranks_8_at_worker_init",
            "passed": r1_ok,
        },
        {
            "id": "R2",
            "name": "R2_require_tp_shard_match_rejects_tp_size_8_with_tp_ranks_1_or_4",
            "passed": r2_ok,
        },
        {
            "id": "R3",
            "name": "R3_require_tp_shard_match_rejects_unsharded_tp1_dims_554047488_on_tp_size_8_worker",
            "passed": r3_ok,
        },
        {
            "id": "R4",
            "name": "R4_non_bool_require_tp_shard_match_or_invalid_cohort_tp_ep_divisibility_rejected",
            "passed": r4_ok,
        },
        {
            "id": "R5",
            "name": "R5_back44_mismatched_tp2_ep4_serial_graph_still_fails_closed",
            "passed": r5_ok,
        },
    ]


def _run_parent(args: argparse.Namespace) -> None:
    if not args.output_dir.is_absolute():
        raise SystemExit("--output-dir must be an absolute path")
    if REPOSITORY_ROOT in args.output_dir.resolve().parents or (
        args.output_dir.resolve() == REPOSITORY_ROOT
    ):
        raise SystemExit("--output-dir must be outside the repository")
    if args.output_dir.exists():
        raise SystemExit(f"--output-dir already exists: {args.output_dir}")

    clean_before = _git_clean(REPOSITORY_ROOT)
    run_commit = _git_head(REPOSITORY_ROOT)
    exp_sha = _sha256(EXPECTATIONS_PATH)
    freeze_anc = _git_is_ancestor(
        REPOSITORY_ROOT, EXPECTATIONS_FREEZE_COMMIT, run_commit
    )
    sglang_head = _git_head(args.sglang_source)
    routing_sha = _sha256(args.routing_trace)

    args.output_dir.mkdir(parents=True, exist_ok=False)

    def _spawn_cell(cell_name: str) -> str:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--granite-model",
            str(args.granite_model),
            "--sglang-source",
            str(args.sglang_source),
            "--htsim-rnic",
            str(args.htsim_rnic),
            "--routing-trace",
            str(args.routing_trace),
            "--output-dir",
            str(args.output_dir),
            "--child-cell",
            cell_name,
        ]
        if args.txt2bin is not None:
            cmd.extend(["--txt2bin", str(args.txt2bin)])
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPOSITORY_ROOT)
        env["CUDA_VISIBLE_DEVICES"] = ""
        subprocess.run(cmd, check=True, env=env)
        return cell_name

    ordered_names = list(ALL_CELLS)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(_spawn_cell, name) for name in ordered_names]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()

    summaries: dict[str, dict[str, Any]] = {}
    for name in ordered_names:
        summaries[name] = json.loads(
            (args.output_dir / "cells" / name / "summary.json").read_text(
                encoding="utf-8"
            )
        )

    refusal_results = _run_refusal_controls(args)
    clean_after = _git_clean(REPOSITORY_ROOT)

    # Fatal guards G1..G6
    aligned_cell_names = [
        k for k, spec in CELLS.items() if spec["require_tp_shard_match"]
    ]
    g1_ok = exp_sha == EXPECTATIONS_SHA256 and freeze_anc
    g2_ok = (
        sglang_head == SGLANG_PINNED_COMMIT
        and (args.granite_model / "config.json").is_file()
        and MODEL_REVISION in str(args.granite_model)
        and routing_sha == ROUTING_TRACE_SHA256
    )
    g3_ok = all(
        len(summaries[c]["rank_snapshots"]) == CELLS[c]["tp_size"]
        and [s["tp_rank"] for s in summaries[c]["rank_snapshots"]]
        == list(range(CELLS[c]["tp_size"]))
        and all(
            s["ps_tp_size"]
            == s["ps_attn_tp_size"]
            == s["tp_group_world_size"]
            == s["executed_tp_size"]
            == CELLS[c]["tp_size"]
            for s in summaries[c]["rank_snapshots"]
        )
        for c in aligned_cell_names
    )
    g4_ok = all(summaries[c]["conservation_ok"] for c in ALL_CELLS)
    intra_names = [
        c
        for c in CELLS
        if c.startswith(("intra_", "single_", "compat_single_"))
    ]
    cross_names = [
        c
        for c in CELLS
        if c.startswith(("cross400_", "compat_cross400_"))
    ]
    g5_ok = all(summaries[c]["backend_runs"] == 0 for c in intra_names) and all(
        summaries[c]["backend_runs"] > 0 and summaries[c]["fabric_directed_bytes"] > 0
        for c in cross_names
    )
    g6_ok = clean_before and clean_after

    fatal_guards = [
        {
            "id": "G1",
            "name": "G1_frozen_expectations_sha256_and_ancestor_verified",
            "passed": g1_ok,
        },
        {
            "id": "G2",
            "name": "G2_pinned_sglang_bfeae4e_and_granite_ffec3c35_and_routing_fixture_sha256_verified",
            "passed": g2_ok,
        },
        {
            "id": "G3",
            "name": "G3_real_multirank_gloo_process_groups_and_stock_schedulers_verified_on_all_ranks",
            "passed": g3_ok,
        },
        {
            "id": "G4",
            "name": "G4_zero_ps_step_and_request_ttft_tpot_medium_conservation_across_all_cells",
            "passed": g4_ok,
        },
        {
            "id": "G5",
            "name": "G5_all_intra_cells_invoke_zero_fabric_runs_and_cross400_cells_invoke_real_htsim_rnic",
            "passed": g5_ok,
        },
        {
            "id": "G6",
            "name": "G6_clean_worktree_and_no_writes_outside_output_dir",
            "passed": g6_ok,
        },
    ]

    # Exact oracles E1..E10
    s_tp8 = summaries["intra_tp8_ep8_off_ideal"]
    s_tp1 = summaries["cross400_tp1_ep8_off_ideal"]
    k8 = s_tp8["step0_kernel_bytes"]
    k1 = s_tp1["step0_kernel_bytes"]
    attn_diff = k1["attn_gemm"] - k8["attn_gemm"]
    kv_diff = k1["kv_read"] - k8["kv_read"]
    tot_diff = s_tp1["step0_bytes_total"] - s_tp8["step0_bytes_total"]

    e1_ok = (
        s_tp8["step0_bytes_total"] == 421_582_848
        and s_tp1["step0_bytes_total"] == 554_047_488
        and attn_diff == 132_120_576
        and kv_diff == 344_064
        and tot_diff == 132_464_640
    )

    obs_e2 = {
        c: summaries[c]["step0_bytes_total"]
        for c in (
            "intra_tp2_ep2_off_ideal",
            "intra_tp4_ep4_off_ideal",
            "intra_tp8_ep8_off_ideal",
            "intra_tp8_pure_off_ideal",
            "single_tp1_ep1_off_ideal",
        )
    }
    e2_ok = obs_e2 == {
        "intra_tp2_ep2_off_ideal": 1_384_323_072,
        "intra_tp4_ep4_off_ideal": 742_496_256,
        "intra_tp8_ep8_off_ideal": 421_582_848,
        "intra_tp8_pure_off_ideal": 2_535_512_064,
        "single_tp1_ep1_off_ideal": 2_667_976_704,
    }

    e3_ok = g3_ok and all(
        len(summaries[c]["declared_tp_ranks"]) == summaries[c]["tp_size"]
        for c in aligned_cell_names
    )

    s_c_compat = summaries["compat_cross400_tp1_ep8_off_ideal"]
    e2e_match = s_tp1["step_count"] == ACCEPTED_E2E_STEPS and all(
        abs(s_tp1["requests"][rid]["ttft_ps"] / PS_PER_US - ACCEPTED_E2E_TTFT_US[rid])
        <= E2E_TOLERANCE_US
        and abs(
            s_tp1["requests"][rid]["tpot_float_ps"] / PS_PER_US
            - ACCEPTED_E2E_TPOT_US[rid]
        )
        <= E2E_TOLERANCE_US
        for rid in REQUEST_IDS
    )
    e4_ok = (
        s_tp1["steps_jsonl_sha256"] == s_c_compat["steps_jsonl_sha256"]
        and s_tp1["htsim_digests"] == s_c_compat["htsim_digests"]
        and s_tp1["requests"] == s_c_compat["requests"]
        and e2e_match
    )

    s_s1 = summaries["single_tp1_ep1_off_ideal"]
    s_s1_compat = summaries["compat_single_tp1_ep1_off_ideal"]
    e5_ok = (
        s_s1["steps_jsonl_sha256"] == s_s1_compat["steps_jsonl_sha256"]
        and s_s1["step_latencies_ps"] == s_s1_compat["step_latencies_ps"]
        and s_s1["requests"] == s_s1_compat["requests"]
    )

    intra8_cells = [c for c in CELLS if c.startswith("intra_tp8_ep8_")]
    s_tp8_up = summaries["intra_tp8_ep8_upper_ideal"]
    e6_ok = (
        all(
            summaries[c]["tp_allreduce_counts"] == [24]
            and summaries[c]["moe_alltoall_counts"] == [48]
            and summaries[c]["artifact_counts"] == [408]
            and summaries[c]["backend_runs"] == 0
            and summaries[c]["total_directed_bytes"] == 87_994_368
            for c in intra8_cells
        )
        and s_tp8_up["surcharge_sums"] == [2_169_218_088]
        and s_tp8_up["evidence_counts_step0"]
        == {"calibrated": 24, "transferred-at-use": 48}
        and s_tp8_up["surcharge_by_class_step0"]
        == {"calibrated": 723_072_696, "transferred-at-use": 1_446_145_392}
    )

    s_tp4 = summaries["intra_tp4_ep4_off_ideal"]
    s_tp2 = summaries["intra_tp2_ep2_off_ideal"]
    s_tp8_pure = summaries["intra_tp8_pure_off_ideal"]
    e7_ok = (
        s_tp4["tp_allreduce_counts"] == [24]
        and s_tp4["moe_alltoall_counts"] == [48]
        and s_tp4["artifact_counts"] == [216]
        and s_tp2["tp_allreduce_counts"] == [24]
        and s_tp2["moe_alltoall_counts"] == [48]
        and s_tp2["artifact_counts"] == [120]
        and s_tp8_pure["tp_allreduce_counts"] == [48]
        and s_tp8_pure["moe_alltoall_counts"] == [0]
        and s_tp8_pure["artifact_counts"] == [696]
    )

    e8_ok = len(CELLS) == 16 and all(summaries[c]["stdlib_exact"] for c in CELLS)

    e9_pairs_ok = True
    e9_step_counts: dict[str, int] = {}
    for host in ("ideal", "turing"):
        for arm in ("off", "lower", "upper"):
            al = summaries[f"intra_tp8_ep8_{arm}_{host}"]
            dg = summaries[f"diag_unaligned_tp1_exec_tp8_priced_{arm}_{host}"]
            e9_step_counts[f"intra_tp8_ep8_{arm}_{host}"] = al["step_count"]
            if (
                al["step_count"] != dg["step_count"]
                or al["step_latencies_ps"] != dg["step_latencies_ps"]
                or al["requests"] != dg["requests"]
            ):
                e9_pairs_ok = False
    e9_ok = e9_pairs_ok and e9_step_counts == {
        "intra_tp8_ep8_off_ideal": 48,
        "intra_tp8_ep8_lower_ideal": 46,
        "intra_tp8_ep8_upper_ideal": 14,
        "intra_tp8_ep8_off_turing": 21,
        "intra_tp8_ep8_lower_turing": 20,
        "intra_tp8_ep8_upper_turing": 14,
    }

    kp8 = s_tp8_pure["step0_kernel_bytes"]
    ks1 = s_s1["step0_kernel_bytes"]
    e10_ok = (
        s_s1["step0_bytes_total"] - s_tp8_pure["step0_bytes_total"] == 132_464_640
        and ks1["attn_gemm"] - kp8["attn_gemm"] == 132_120_576
        and ks1["kv_read"] - kp8["kv_read"] == 344_064
        and ks1["mlp_gemm"] == kp8["mlp_gemm"] == 2_415_919_104
    )

    exact_oracles = [
        {
            "id": "E1",
            "observed": {
                "attn_weight_diff_bytes": attn_diff,
                "kv_diff_bytes": kv_diff,
                "total_diff_bytes": tot_diff,
                "tp1_ep8_bytes": s_tp1["step0_bytes_total"],
                "tp8_ep8_bytes": s_tp8["step0_bytes_total"],
            },
            "passed": e1_ok,
        },
        {"id": "E2", "observed": obs_e2, "passed": e2_ok},
        {
            "id": "E3",
            "observed": {c: summaries[c]["tp_size"] for c in aligned_cell_names},
            "passed": e3_ok,
        },
        {
            "id": "E4",
            "observed": {
                "aligned_steps_sha256": s_tp1["steps_jsonl_sha256"],
                "compat_steps_sha256": s_c_compat["steps_jsonl_sha256"],
                "step_count": s_tp1["step_count"],
            },
            "passed": e4_ok,
        },
        {
            "id": "E5",
            "observed": {
                "aligned_steps_sha256": s_s1["steps_jsonl_sha256"],
                "compat_steps_sha256": s_s1_compat["steps_jsonl_sha256"],
            },
            "passed": e5_ok,
        },
        {
            "id": "E6",
            "observed": {
                "artifacts": s_tp8["artifact_counts"],
                "evidence_counts_step0": s_tp8_up["evidence_counts_step0"],
                "routed_bytes": s_tp8["total_directed_bytes"],
                "surcharge_by_class_step0": s_tp8_up["surcharge_by_class_step0"],
            },
            "passed": e6_ok,
        },
        {
            "id": "E7",
            "observed": {
                "tp2_artifacts": s_tp2["artifact_counts"],
                "tp4_artifacts": s_tp4["artifact_counts"],
                "tp8_pure_artifacts": s_tp8_pure["artifact_counts"],
            },
            "passed": e7_ok,
        },
        {"id": "E8", "observed": {"live_cells_verified": len(CELLS)}, "passed": e8_ok},
        {"id": "E9", "observed": e9_step_counts, "passed": e9_ok},
        {
            "id": "E10",
            "observed": {
                "mlp_gemm_bytes": kp8["mlp_gemm"],
                "pure_tp8_diff_bytes": s_s1["step0_bytes_total"]
                - s_tp8_pure["step0_bytes_total"],
            },
            "passed": e10_ok,
        },
    ]

    # Behavioral instances B1..B6
    s1_step0_compute_ps = int(s_s1["step0_latency_ps"])
    b1_bytes = [
        s_tp8["step0_bytes_total"],
        s_tp4["step0_bytes_total"],
        s_tp2["step0_bytes_total"],
        s_s1["step0_bytes_total"],
    ]
    b1_kps = [
        s_tp8["step0_kernel_ps"],
        s_tp4["step0_kernel_ps"],
        s_tp2["step0_kernel_ps"],
        s1_step0_compute_ps,
    ]
    b1_ok = (
        b1_bytes == [421_582_848, 742_496_256, 1_384_323_072, 2_667_976_704]
        and b1_kps[0] < b1_kps[1] < b1_kps[2] < b1_kps[3]
        and s_s1["step0_bytes_total"] - s_tp8_pure["step0_bytes_total"] == 132_464_640
        and s_tp8_pure["step0_kernel_ps"] < s1_step0_compute_ps
    )

    b2_ok = (
        s_tp1["step0_bytes_total"] - s_tp8["step0_bytes_total"] == 132_464_640
        and s_tp1["step0_kernel_ps"] == 98_937_000
        and s_tp8["step0_kernel_ps"] == 75_283_000
        and s_tp1["step0_kernel_ps"] - s_tp8["step0_kernel_ps"] == 23_654_000
        and s_tp8["requests"]["p0"]["ttft_ps"] < s_tp1["requests"]["p0"]["ttft_ps"]
        and s_tp8["summed_ttft_ps"] < s_tp1["summed_ttft_ps"]
    )

    b3_ok = True
    b3_obs: dict[str, Any] = {}
    for host in ("ideal", "turing"):
        c_off = summaries[f"intra_tp8_ep8_off_{host}"]
        c_low = summaries[f"intra_tp8_ep8_lower_{host}"]
        c_up = summaries[f"intra_tp8_ep8_upper_{host}"]
        steps_seq = [c_off["step_count"], c_low["step_count"], c_up["step_count"]]
        batch_seq = [
            c_off["max_batch_size"],
            c_low["max_batch_size"],
            c_up["max_batch_size"],
        ]
        ttft_seq = [
            c_off["summed_ttft_ps"],
            c_low["summed_ttft_ps"],
            c_up["summed_ttft_ps"],
        ]
        b3_obs[host] = {
            "max_batches": batch_seq,
            "steps": steps_seq,
            "summed_ttft_ps": ttft_seq,
        }
        if not (
            steps_seq[0] >= steps_seq[1] >= steps_seq[2]
            and steps_seq[2] < steps_seq[0]
            and batch_seq[0] <= batch_seq[1] <= batch_seq[2]
            and batch_seq[2] == 4
            and ttft_seq[0] < ttft_seq[1] < ttft_seq[2]
        ):
            b3_ok = False

    b4_ok = True
    b4_obs: dict[str, Any] = {}
    for arm in ("off", "lower", "upper"):
        ci = summaries[f"intra_tp8_ep8_{arm}_ideal"]
        ct = summaries[f"intra_tp8_ep8_{arm}_turing"]
        b4_obs[arm] = {
            "ideal_steps": ci["step_count"],
            "ideal_summed_ttft_ps": ci["summed_ttft_ps"],
            "turing_step0_kernel_ps": ct["step0_kernel_ps"],
            "turing_steps": ct["step_count"],
            "turing_summed_ttft_ps": ct["summed_ttft_ps"],
        }
        if not (
            ct["step_count"] <= ci["step_count"]
            and (arm == "upper" or ct["step_count"] < ci["step_count"])
            and ct["step0_kernel_ps"] == 356_095_000
            and ct["step0_kernel_ps"] > ci["step0_kernel_ps"]
            and ct["summed_ttft_ps"] > ci["summed_ttft_ps"]
        ):
            b4_ok = False

    multirank_cells = [c for c in CELLS if CELLS[c]["tp_size"] > 1]
    b5_ok = True
    for c in multirank_cells:
        snaps = summaries[c]["rank_snapshots"]
        ref0 = snaps[0]
        if not all(row["all_ranks_agreed"] for row in summaries[c]["consensus_steps"]):
            b5_ok = False
        for sr in snaps[1:]:
            if (
                sr["step_count"] != ref0["step_count"]
                or sr["final_clock_ps"] != ref0["final_clock_ps"]
                or sr["emitted_token_ids"] != ref0["emitted_token_ids"]
                or sr["cached_tokens"] != ref0["cached_tokens"]
            ):
                b5_ok = False

    ratio_0ps = (
        summaries["intra_tp8_ep8_off_ideal"]["summed_ttft_ps"]
        / summaries["cross400_tp1_ep8_off_ideal"]["summed_ttft_ps"]
    )
    ratio_30ms = (
        summaries["intra_tp8_ep8_upper_ideal"]["summed_ttft_ps"]
        / summaries["cross400_tp1_ep8_lower_ideal"]["summed_ttft_ps"]
    )
    b6_ok = ratio_0ps < 1.0 < ratio_30ms

    behavioral_results = [
        {
            "family": "BF1_aligned_tp_shard_width_and_byte_scaling",
            "id": "B1",
            "observed": {
                "pure_tp8_bytes": s_tp8_pure["step0_bytes_total"],
                "step0_bytes_ladder": b1_bytes,
                "step0_compute_ps_ladder": b1_kps,
            },
            "passed": b1_ok,
        },
        {
            "family": "BF1_aligned_tp_shard_width_and_byte_scaling",
            "id": "B2",
            "observed": {
                "byte_reduction": s_tp1["step0_bytes_total"]
                - s_tp8["step0_bytes_total"],
                "cross_tp1_p0_ttft_ps": s_tp1["requests"]["p0"]["ttft_ps"],
                "cross_tp1_step0_kernel_ps": s_tp1["step0_kernel_ps"],
                "cross_tp1_summed_ttft_ps": s_tp1["summed_ttft_ps"],
                "intra_tp8_p0_ttft_ps": s_tp8["requests"]["p0"]["ttft_ps"],
                "intra_tp8_step0_kernel_ps": s_tp8["step0_kernel_ps"],
                "intra_tp8_summed_ttft_ps": s_tp8["summed_ttft_ps"],
                "kernel_ps_reduction": s_tp1["step0_kernel_ps"]
                - s_tp8["step0_kernel_ps"],
            },
            "passed": b2_ok,
        },
        {
            "family": "BF2_live_multirank_closed_loop_arm_and_host_feedback",
            "id": "B3",
            "observed": b3_obs,
            "passed": b3_ok,
        },
        {
            "family": "BF2_live_multirank_closed_loop_arm_and_host_feedback",
            "id": "B4",
            "observed": b4_obs,
            "passed": b4_ok,
        },
        {
            "family": "BF3_multirank_consensus_and_constant_matched_locality_bracket",
            "id": "B5",
            "observed": {"multirank_cells_verified": len(multirank_cells)},
            "passed": b5_ok,
        },
        {
            "family": "BF3_multirank_consensus_and_constant_matched_locality_bracket",
            "id": "B6",
            "observed": {
                "constant_0ps_ratio": round(ratio_0ps, 6),
                "constant_30128029ps_ratio": round(ratio_30ms, 6),
            },
            "passed": b6_ok,
        },
    ]

    # Post-specified check PS1 (kept in a separate evidence class, never summed
    # into prospective_behavioral_instances): SerialStepLowerer.timing divides
    # ideal fused compute_estimate_ps across 24 layers in whole GOAL nanoseconds
    # (compute_estimate_ps // (24 * 1000)), giving 24 * (98_937_051 // 24_000) *
    # 1000 == 98_928_000 ps at tp1_ep8 and 24 * (75_282_651 // 24_000) * 1000 ==
    # 75_264_000 ps at tp8_ep8 (-23_664_000 ps), 10 ns from B2's whole-step
    # rounded literals (98_937_000, 75_283_000, -23_654_000).
    expected_tp1_layer_quant_ps = (
        NUM_LAYERS
        * ((554_047_488 * 1_000_000_000_000 // 5_600_000_000_000) // (NUM_LAYERS * 1000))
        * 1000
    )
    expected_tp8_layer_quant_ps = (
        NUM_LAYERS
        * ((421_582_848 * 1_000_000_000_000 // 5_600_000_000_000) // (NUM_LAYERS * 1000))
        * 1000
    )
    ps1_ok = (
        s_tp1["step0_bytes_total"] - s_tp8["step0_bytes_total"] == 132_464_640
        and expected_tp1_layer_quant_ps == 98_928_000
        and expected_tp8_layer_quant_ps == 75_264_000
        and s_tp1["step0_kernel_ps"] == expected_tp1_layer_quant_ps
        and s_tp8["step0_kernel_ps"] == expected_tp8_layer_quant_ps
        and s_tp1["step0_kernel_ps"] - s_tp8["step0_kernel_ps"] == 23_664_000
        and s_tp8["requests"]["p0"]["ttft_ps"] < s_tp1["requests"]["p0"]["ttft_ps"]
        and s_tp8["summed_ttft_ps"] < s_tp1["summed_ttft_ps"]
    )
    post_specified_checks = [
        {
            "id": "PS1",
            "name": "PS1_per_layer_goal_ns_quantized_step0_kernel_ps_and_ttft_ordering_exact",
            "observed": {
                "byte_reduction": s_tp1["step0_bytes_total"]
                - s_tp8["step0_bytes_total"],
                "cross_tp1_p0_ttft_ps": s_tp1["requests"]["p0"]["ttft_ps"],
                "cross_tp1_step0_kernel_ps": s_tp1["step0_kernel_ps"],
                "cross_tp1_summed_ttft_ps": s_tp1["summed_ttft_ps"],
                "intra_tp8_p0_ttft_ps": s_tp8["requests"]["p0"]["ttft_ps"],
                "intra_tp8_step0_kernel_ps": s_tp8["step0_kernel_ps"],
                "intra_tp8_summed_ttft_ps": s_tp8["summed_ttft_ps"],
                "kernel_ps_reduction": s_tp1["step0_kernel_ps"]
                - s_tp8["step0_kernel_ps"],
            },
            "passed": ps1_ok,
            "provenance": "post-specified",
        }
    ]

    all_guards = all(g["passed"] for g in fatal_guards)
    all_exact = all(e["passed"] for e in exact_oracles)
    all_behav = all(b["passed"] for b in behavioral_results)
    all_ref = all(r["passed"] for r in refusal_results)
    void = not all_guards
    verdict = (
        "VOID"
        if void
        else ("PASS" if (all_exact and all_behav and all_ref) else "NONVOID")
    )

    compact_cells = {
        k: {
            "artifact_counts": v["artifact_counts"],
            "backend_runs": v["backend_runs"],
            "ep_size": v["ep_size"],
            "max_batch_size": v["max_batch_size"],
            "requests": {
                rid: {
                    "tpot_float_ps": rv["tpot_float_ps"],
                    "ttft_ps": rv["ttft_ps"],
                }
                for rid, rv in v["requests"].items()
            },
            "require_tp_shard_match": v["require_tp_shard_match"],
            "step0_bytes_total": v["step0_bytes_total"],
            "step0_kernel_bytes": v["step0_kernel_bytes"],
            "step0_kernel_ps": v["step0_kernel_ps"],
            "step_count": v["step_count"],
            "summed_ttft_ps": v["summed_ttft_ps"],
            "total_directed_bytes": v["total_directed_bytes"],
            "tp_size": v["tp_size"],
            "wall_s": v["wall_s"],
        }
        for k, v in summaries.items()
    }

    evidence_classes = {
        "exact_oracles": {
            "passed": sum(1 for e in exact_oracles if e["passed"]),
            "total": len(exact_oracles),
        },
        "fatal_guards": {
            "passed": sum(1 for g in fatal_guards if g["passed"]),
            "total": len(fatal_guards),
        },
        "post_specified_checks": {
            "passed": sum(1 for p in post_specified_checks if p["passed"]),
            "total": len(post_specified_checks),
        },
        "prospective_behavioral_instances": {
            "passed": sum(1 for b in behavioral_results if b["passed"]),
            "total": len(behavioral_results),
        },
        "refusal_controls": {
            "passed": sum(1 for r in refusal_results if r["passed"]),
            "total": len(refusal_results),
        },
    }

    results_payload = {
        "behavioral_results": behavioral_results,
        "calibration_claim": False,
        "cells": compact_cells,
        "chronology": {
            "expectations_freeze_commit": EXPECTATIONS_FREEZE_COMMIT,
            "expectations_sha256": EXPECTATIONS_SHA256,
            "freeze_is_ancestor": freeze_anc,
            "run_commit": run_commit,
            "sglang_observed_commit": sglang_head,
        },
        "evidence_classes": evidence_classes,
        "exact_oracles": exact_oracles,
        "fatal_guards": fatal_guards,
        "post_specified_checks": post_specified_checks,
        "refusal_controls": refusal_results,
        "schema": "simllm-study-results-v1",
        "study_id": "sglang_tp_shard_alignment_v1",
        "tasks": ["SGL-27"],
        "verdict": verdict,
        "void": void,
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(results_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(evidence_classes, indent=2, sort_keys=True))
    print(f"VERDICT: {verdict}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--granite-model", type=Path, required=True)
    parser.add_argument("--sglang-source", type=Path, required=True)
    parser.add_argument("--htsim-rnic", type=Path, required=True)
    parser.add_argument("--txt2bin", type=Path, default=None)
    parser.add_argument(
        "--routing-trace", type=Path, default=DEFAULT_ROUTING_TRACE
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--child-cell", type=str, default=None)
    args = parser.parse_args()

    if args.child_cell is not None:
        _run_child_cell(args, args.child_cell)
    else:
        _run_parent(args)


if __name__ == "__main__":
    main()
