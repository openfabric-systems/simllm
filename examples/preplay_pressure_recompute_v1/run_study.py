"""Run the pre-registered PLAY-9 pressure vs scheduler-recompute CPU oracle study."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
FROZEN_EXPECTATIONS_SHA256 = (
    "2165aa67f1894d699e90b71e0b55a05cf3160922da12d861cf89045947ad5fb2"
)


def _model_source(cache_dir: Path, model_id: str, revision: str) -> Path:
    repo_dir = f"models--{model_id.replace('/', '--')}"
    for candidate in (
        cache_dir / "hub" / repo_dir / "snapshots" / revision,
        cache_dir / repo_dir / "snapshots" / revision,
    ):
        if candidate.is_dir() and (candidate / "config.json").is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"model snapshot {model_id}@{revision} not found under {cache_dir}")


def _git_head(source_dir: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(source_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _run_vllm_child(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(REPO_ROOT))
    from simllm.preplay import FrameworkOracleRequest, PromptFormat, VllmCpuRunner

    spec = json.loads(args.child_spec.read_text(encoding="utf-8"))
    requests = tuple(
        FrameworkOracleRequest(
            request_id=str(item["request_id"]),
            prompt_sha256=str(item["prompt_sha256"]),
            prompt_format=PromptFormat(str(item["prompt_format"])),
            input_token_ids=tuple(int(tok) for tok in item["input_token_ids"]),
            max_new_tokens=int(item["max_new_tokens"]),
            stop_strings=tuple(str(s) for s in item["stop_strings"]),
        )
        for item in spec["requests"]
    )
    cell_dir = args.out_dir.resolve() / str(args.child_cell_name)
    cell_dir.mkdir(parents=True, exist_ok=True)
    runner = VllmCpuRunner(
        model_id=str(spec["model_id"]),
        model_revision=str(spec["model_revision"]),
        model_path=Path(spec["model_path"]),
        tokenizer_sha256=str(spec["tokenizer_sha256"]),
        observed_source=str(spec["observed_source"]),
        authored_against_source=str(spec["authored_against_source"]),
        dtype=str(spec["dtype"]),
        torch_num_threads=8,
        engine_seed=int(spec["engine_seed"]),
    )
    runner.capture_groups(
        (requests,),
        cell_dir / "framework-trace-v2.jsonl",
        kv_token_capacity=int(args.child_capacity),
        context_length=int(spec["context_length"]),
        max_running_requests=int(spec["max_running_requests"]),
        block_size=int(spec["block_size"]),
        overwrite=True,
        observation_path=cell_dir / "vllm-observations.jsonl",
        raw_response_path=cell_dir / "vllm-responses.json",
    )


def _evaluate_refusal_controls(sample_trace: Any) -> list[dict[str, Any]]:
    from simllm.preplay.framework_schema import (
        FrameworkPreplayTrace,
        KvCacheEvent,
        KvEventKind,
    )
    from simllm.preplay.pressure import (
        PressureDefectCode,
        compare_pressure_capacity_pair,
        pressure_reconciliation_from_json,
        pressure_reconciliation_to_json,
        reconcile_pressure_capture,
    )

    controls: list[dict[str, Any]] = []
    req0 = sample_trace.requests[0]

    # R1: preemption counter mismatch
    t_r1 = FrameworkPreplayTrace(
        provenance=sample_trace.provenance,
        requests=(
            replace(req0, framework_preemption_count=req0.framework_preemption_count + 1),
            *sample_trace.requests[1:],
        ),
        kv_events=sample_trace.kv_events,
    )
    rec_r1 = reconcile_pressure_capture(t_r1)
    controls.append(
        {
            "id": "R1_preemption_counter_mismatch_detected",
            "passed": any(
                d.code is PressureDefectCode.PREEMPTION_COUNTER_MISMATCH
                for d in rec_r1.defects
            ),
        }
    )

    # R2: initial prefix hit mismatch
    t_r2 = FrameworkPreplayTrace(
        provenance=sample_trace.provenance,
        requests=(
            replace(req0, framework_cached_tokens=req0.framework_cached_tokens + 16),
            *sample_trace.requests[1:],
        ),
        kv_events=sample_trace.kv_events,
    )
    rec_r2 = reconcile_pressure_capture(t_r2)
    controls.append(
        {
            "id": "R2_initial_prefix_hit_mismatch_detected",
            "passed": any(
                d.code is PressureDefectCode.INITIAL_PREFIX_HIT_MISMATCH
                for d in rec_r2.defects
            ),
        }
    )

    # R3: unexplained surplus without preemption
    unpreempted = next(
        r for r in sample_trace.requests if r.framework_preemption_count == 0
    )
    extra_seq = len(sample_trace.kv_events)
    t_r3 = FrameworkPreplayTrace(
        provenance=sample_trace.provenance,
        requests=sample_trace.requests,
        kv_events=(
            *sample_trace.kv_events,
            KvCacheEvent(
                sequence=extra_seq,
                kind=KvEventKind.ALLOCATION,
                request_id=unpreempted.request_id,
                framework_step=None,
                token_count=16,
                block_ids=(1,),
            ),
            KvCacheEvent(
                sequence=extra_seq + 1,
                kind=KvEventKind.RELEASE,
                request_id=unpreempted.request_id,
                framework_step=None,
                token_count=16,
                block_ids=(1,),
            ),
        ),
    )
    rec_r3 = reconcile_pressure_capture(t_r3)
    controls.append(
        {
            "id": "R3_unexplained_surplus_without_preemption_detected",
            "passed": any(
                d.code is PressureDefectCode.UNEXPLAINED_BLOCK_SURPLUS
                for d in rec_r3.defects
            ),
        }
    )

    # R4: unreleased blocks at quiescence
    without_last_release = tuple(
        KvCacheEvent(
            sequence=idx,
            kind=ev.kind,
            request_id=ev.request_id,
            framework_step=ev.framework_step,
            token_count=ev.token_count,
            block_ids=ev.block_ids,
            token_slot_ids=ev.token_slot_ids,
            reason=ev.reason,
        )
        for idx, ev in enumerate(sample_trace.kv_events[:-1])
    )
    t_r4 = FrameworkPreplayTrace(
        provenance=sample_trace.provenance,
        requests=sample_trace.requests,
        kv_events=without_last_release,
    )
    rec_r4 = reconcile_pressure_capture(t_r4)
    controls.append(
        {
            "id": "R4_unreleased_blocks_at_quiescence_detected",
            "passed": any(
                d.code is PressureDefectCode.NONZERO_FINAL_OCCUPANCY
                for d in rec_r4.defects
            ),
        }
    )

    # R5: capacity overrun
    t_r5 = FrameworkPreplayTrace(
        provenance=sample_trace.provenance,
        requests=sample_trace.requests,
        kv_events=(
            *sample_trace.kv_events,
            KvCacheEvent(
                sequence=extra_seq,
                kind=KvEventKind.ALLOCATION,
                request_id=unpreempted.request_id,
                framework_step=None,
                token_count=sample_trace.provenance.kv_token_capacity + 16,
                block_ids=(1,),
            ),
            KvCacheEvent(
                sequence=extra_seq + 1,
                kind=KvEventKind.RELEASE,
                request_id=unpreempted.request_id,
                framework_step=None,
                token_count=sample_trace.provenance.kv_token_capacity + 16,
                block_ids=(1,),
            ),
        ),
    )
    rec_r5 = reconcile_pressure_capture(t_r5)
    controls.append(
        {
            "id": "R5_capacity_overrun_detected",
            "passed": any(
                d.code is PressureDefectCode.USABLE_CAPACITY_OVERRUN
                for d in rec_r5.defects
            ),
        }
    )

    # R6: strict wire schema & comparator rejections
    clean_wire = pressure_reconciliation_to_json(
        reconcile_pressure_capture(sample_trace)
    )
    r6_ok = True
    for bad in (
        {**clean_wire, "schema": "wrong-schema"},
        {**clean_wire, "unknown_key": 1},
    ):
        try:
            pressure_reconciliation_from_json(bad)
            r6_ok = False
        except ValueError:
            pass
    try:
        compare_pressure_capacity_pair(sample_trace, sample_trace)
        r6_ok = False
    except ValueError:
        pass
    higher_trace = FrameworkPreplayTrace(
        provenance=replace(
            sample_trace.provenance,
            kv_token_capacity=sample_trace.provenance.kv_token_capacity + 64,
        ),
        requests=sample_trace.requests,
        kv_events=sample_trace.kv_events,
    )
    mismatched_high = FrameworkPreplayTrace(
        provenance=higher_trace.provenance,
        requests=(
            replace(req0, request_id=f"{req0.request_id}-mismatch"),
            *higher_trace.requests[1:],
        ),
        kv_events=tuple(
            replace(ev, request_id=f"{req0.request_id}-mismatch")
            if ev.request_id == req0.request_id
            else ev
            for ev in higher_trace.kv_events
        ),
    )
    try:
        compare_pressure_capacity_pair(sample_trace, mismatched_high)
        r6_ok = False
    except ValueError:
        pass
    controls.append(
        {
            "id": "R6_strict_wire_schema_rejection",
            "passed": r6_ok,
        }
    )
    return controls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "huggingface",
    )
    parser.add_argument("--vllm-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--vllm-source", type=Path, default=None)
    parser.add_argument("--child-spec", type=Path, default=None)
    parser.add_argument("--child-capacity", type=int, default=None)
    parser.add_argument("--child-cell-name", type=str, default=None)
    args = parser.parse_args()

    if args.child_spec is not None:
        _run_vllm_child(args)
        return

    sys.path.insert(0, str(REPO_ROOT))
    from simllm.preplay import (
        PreplayRequest,
        PromptFormat,
        SamplingConfig,
        TransformersCpuRunner,
        read_framework_preplay_trace,
        read_preplay_trace,
        write_framework_preplay_trace,
        write_preplay_trace,
    )
    from simllm.preplay.pressure import (
        PressureMechanism,
        compare_pressure_capacity_pair,
        pressure_reconciliation_from_json,
        pressure_reconciliation_to_json,
        reconcile_pressure_capture,
    )

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    model_cfg = expectations["model"]
    caps = expectations["capacities"]
    model_path = _model_source(
        args.cache_dir.resolve(),
        model_cfg["model_id"],
        model_cfg["model_revision"],
    )
    observed_source = (
        _git_head(args.vllm_source.resolve())
        if args.vllm_source is not None
        else "6e448d0ea9bf3d88d898b65449ca6dc2aec170ac"
    )

    # 1. Capture independent TransformersCpuRunner v1 baseline for all 8 requests.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    tf_dir = out_dir / "transformers"
    tf_dir.mkdir(parents=True, exist_ok=True)
    tf_trace_path = tf_dir / "preplay-trace-v1.jsonl"
    all_specs = (
        *expectations["workload_families"]["decode_growth_recompute"],
        *expectations["workload_families"]["admission_deferral_control"],
    )
    tf_runner = TransformersCpuRunner(
        model_id=model_cfg["model_id"],
        revision=model_cfg["model_revision"],
        cache_dir=args.cache_dir.resolve(),
        dtype=model_cfg["dtype"],
        torch_num_threads=8,
    )
    tf_requests = tuple(
        PreplayRequest(
            request_id=str(item["request_id"]),
            prompt=str(item["prompt"]),
            max_new_tokens=int(item["max_new_tokens"]),
            stop_strings=(),
            prompt_format=PromptFormat(str(item["prompt_format"])),
        )
        for item in all_specs
    )
    tf_runner.capture(
        tf_requests,
        tf_trace_path,
        sampling=SamplingConfig.greedy(),
        overwrite=True,
    )
    tf_trace = read_preplay_trace(tf_trace_path)
    tf_by_id = {r.request_id: r for r in tf_trace.requests}

    # 2. Run 4 isolated live VllmCpuRunner child cells.
    cell_traces: dict[str, Any] = {}
    cell_recs: dict[str, Any] = {}
    cell_shas: dict[str, str] = {}
    cell_sidecars: dict[str, list[dict[str, Any]]] = {}

    for family_key, short_name in (
        ("decode_growth_recompute", "recompute"),
        ("admission_deferral_control", "deferral"),
    ):
        family_specs = expectations["workload_families"][family_key]
        child_payload = {
            "model_id": model_cfg["model_id"],
            "model_revision": model_cfg["model_revision"],
            "model_path": str(model_path),
            "tokenizer_sha256": tf_trace.provenance.tokenizer_sha256,
            "observed_source": observed_source,
            "authored_against_source": observed_source,
            "dtype": model_cfg["dtype"],
            "engine_seed": model_cfg["engine_seed"],
            "context_length": model_cfg["context_length"],
            "max_running_requests": model_cfg["max_running_requests"],
            "block_size": model_cfg["block_size"],
            "requests": [
                {
                    "request_id": item["request_id"],
                    "prompt_sha256": tf_by_id[item["request_id"]].prompt_sha256,
                    "prompt_format": item["prompt_format"],
                    "input_token_ids": list(
                        tf_by_id[item["request_id"]].input_token_ids
                    ),
                    "max_new_tokens": item["max_new_tokens"],
                    "stop_strings": [],
                }
                for item in family_specs
            ],
        }
        spec_path = out_dir / f"{short_name}-child-spec.json"
        spec_path.write_text(
            json.dumps(child_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        child_env = dict(os.environ)
        existing_py_path = child_env.get("PYTHONPATH", "")
        child_env["PYTHONPATH"] = (
            f"{REPO_ROOT}{os.pathsep}{existing_py_path}"
            if existing_py_path
            else str(REPO_ROOT)
        )
        for capacity in (
            caps["low_kv_token_capacity"],
            caps["high_kv_token_capacity"],
        ):
            cell_name = f"{short_name}-{capacity}"
            subprocess.run(
                [
                    os.path.abspath(args.vllm_python),
                    str(Path(__file__).resolve()),
                    "--out-dir",
                    str(out_dir),
                    "--child-spec",
                    str(spec_path),
                    "--child-capacity",
                    str(capacity),
                    "--child-cell-name",
                    cell_name,
                ],
                check=True,
                env=child_env,
            )
            trace_file = out_dir / cell_name / "framework-trace-v2.jsonl"
            raw_bytes = trace_file.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            parsed_trace = read_framework_preplay_trace(trace_file)
            rec = reconcile_pressure_capture(
                parsed_trace,
                trace_sha256=sha,
                reserved_null_blocks=model_cfg["reserved_null_blocks"],
            )
            (out_dir / cell_name / "pressure-reconciliation.json").write_text(
                json.dumps(
                    pressure_reconciliation_to_json(rec), indent=2, sort_keys=True
                )
                + "\n",
                encoding="utf-8",
            )
            sidecar_lines = (
                out_dir / cell_name / "vllm-observations.jsonl"
            ).read_text(encoding="utf-8").splitlines()
            cell_traces[cell_name] = parsed_trace
            cell_recs[cell_name] = rec
            cell_shas[cell_name] = sha
            cell_sidecars[cell_name] = [json.loads(line) for line in sidecar_lines]

    rec_low = cell_recs["recompute-80"]
    rec_high = cell_recs["recompute-256"]
    def_low = cell_recs["deferral-80"]
    def_high = cell_recs["deferral-256"]
    cmp_recompute = compare_pressure_capacity_pair(
        cell_traces["recompute-80"],
        cell_traces["recompute-256"],
        low_trace_sha256=cell_shas["recompute-80"],
        high_trace_sha256=cell_shas["recompute-256"],
    )
    cmp_deferral = compare_pressure_capacity_pair(
        cell_traces["deferral-80"],
        cell_traces["deferral-256"],
        low_trace_sha256=cell_shas["deferral-80"],
        high_trace_sha256=cell_shas["deferral-256"],
    )

    # Evaluate scored prospective behavioral instances BEFORE fatal guards.
    behavioral = [
        {
            "id": "B1_recompute_low_has_preemptions",
            "passed": (
                rec_low.total_preemption_events >= 1
                and rec_low.preempted_request_count >= 1
                and rec_low.mechanism
                is PressureMechanism.TRUE_SCHEDULER_RECOMPUTE
            ),
            "preemption_events": rec_low.total_preemption_events,
            "preempted_requests": rec_low.preempted_request_count,
            "mechanism": rec_low.mechanism.value,
        },
        {
            "id": "B2_recompute_low_has_recompute_surplus",
            "passed": all(
                (r.recompute_surplus_tokens >= 16)
                if r.preemption_event_count > 0
                else (r.recompute_surplus_tokens == 0)
                for r in rec_low.requests
            )
            and any(r.recompute_surplus_tokens >= 16 for r in rec_low.requests),
            "surplus_by_request": {
                r.request_id: r.recompute_surplus_tokens for r in rec_low.requests
            },
        },
        {
            "id": "B3_recompute_high_zero_preemptions",
            "passed": (
                rec_high.total_preemption_events == 0
                and all(r.recompute_surplus_tokens == 0 for r in rec_high.requests)
                and rec_high.mechanism is PressureMechanism.UNCONTENDED
            ),
            "preemption_events": rec_high.total_preemption_events,
            "mechanism": rec_high.mechanism.value,
        },
        {
            "id": "B4_deferral_low_zero_preemptions",
            "passed": (
                def_low.total_preemption_events == 0
                and all(r.recompute_surplus_tokens == 0 for r in def_low.requests)
                and def_low.aggregate_logical_slot_tokens
                > def_low.usable_token_capacity
                and def_low.mechanism is PressureMechanism.ADMISSION_DEFERRAL
            ),
            "preemption_events": def_low.total_preemption_events,
            "aggregate_logical_slot_tokens": def_low.aggregate_logical_slot_tokens,
            "usable_token_capacity": def_low.usable_token_capacity,
            "mechanism": def_low.mechanism.value,
        },
        {
            "id": "B5_deferral_high_zero_preemptions",
            "passed": (
                def_high.total_preemption_events == 0
                and def_high.mechanism is PressureMechanism.UNCONTENDED
                and cmp_deferral.exact_output_token_parity
                and cmp_deferral.exact_stop_reason_parity
            ),
            "preemption_events": def_high.total_preemption_events,
            "mechanism": def_high.mechanism.value,
        },
        {
            "id": "B6_paired_low_capacity_separation",
            "passed": (
                rec_low.usable_token_capacity == def_low.usable_token_capacity == 64
                and rec_low.aggregate_logical_slot_tokens
                == def_low.aggregate_logical_slot_tokens
                == 128
                and rec_low.total_preemption_events > def_low.total_preemption_events
                and rec_low.total_allocated_tokens > def_low.total_allocated_tokens
            ),
            "recompute_80_allocated_tokens": rec_low.total_allocated_tokens,
            "deferral_80_allocated_tokens": def_low.total_allocated_tokens,
        },
    ]

    # Evaluate scored refusal and defect-detection controls.
    refusal_controls = _evaluate_refusal_controls(cell_traces["recompute-80"])

    # Evaluate fatal guards (G1..G5).
    exp_sha = hashlib.sha256(EXPECTATIONS_PATH.read_bytes()).hexdigest()
    outside_repo = not out_dir.is_relative_to(REPO_ROOT.resolve())
    chronology_ok = all(
        hashlib.sha256(
            (REPO_ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        == digest
        for rel, digest in expectations["preserved_chronology_sha256"].items()
    )

    qual_ok = True
    for cell_name, rows in cell_sidecars.items():
        workers = [r for r in rows if r.get("kind") == "worker-qualified"]
        managers = [r for r in rows if r.get("kind") == "kv-manager-qualified"]
        expected_cap = int(cell_name.rsplit("-", 1)[1])
        if (
            len(workers) != 1
            or len(managers) != 1
            or workers[0].get("worker_class") != "CPUWorker"
            or workers[0].get("model_runner_class") != "CPUModelRunner"
            or workers[0].get("model_class") != "GraniteMoeForCausalLM"
            or workers[0].get("parameter_devices") != ["cpu"]
            or workers[0].get("cuda_memory_allocated_before") != 0
            or workers[0].get("cuda_memory_allocated_after") != 0
            or managers[0].get("block_size") != 16
            or managers[0].get("token_capacity") != expected_cap
        ):
            qual_ok = False

    tf_rt = out_dir / "transformers" / "roundtrip-v1.jsonl"
    write_preplay_trace(
        tf_rt, tf_trace.provenance, tf_trace.requests, overwrite=True
    )
    roundtrip_ok = tf_rt.read_bytes() == tf_trace_path.read_bytes()
    for cell_name, tr in cell_traces.items():
        orig = (out_dir / cell_name / "framework-trace-v2.jsonl").read_bytes()
        rt_path = out_dir / cell_name / "roundtrip-v2.jsonl"
        write_framework_preplay_trace(rt_path, tr, overwrite=True)
        rec = cell_recs[cell_name]
        rec_rt = pressure_reconciliation_from_json(
            json.loads(json.dumps(pressure_reconciliation_to_json(rec)))
        )
        if rt_path.read_bytes() != orig or rec_rt != rec:
            roundtrip_ok = False

    quiescence_ok = all(
        0 < rec.peak_live_tokens <= rec.usable_token_capacity
        and rec.final_live_tokens == 0
        for rec in cell_recs.values()
    )

    fatal_guards = [
        {
            "id": "G1_provenance_and_external_out_dir",
            "passed": outside_repo and exp_sha == FROZEN_EXPECTATIONS_SHA256,
        },
        {
            "id": "G2_published_64_vs_256_chronology_preserved",
            "passed": chronology_ok,
        },
        {
            "id": "G3_vllm_cpu_runtime_qualification",
            "passed": qual_ok,
        },
        {
            "id": "G4_trace_and_reconciliation_round_trips",
            "passed": roundtrip_ok,
        },
        {
            "id": "G5_pool_occupancy_bounds_and_quiescence",
            "passed": quiescence_ok,
            "peak_live_tokens": {
                k: v.peak_live_tokens for k, v in sorted(cell_recs.items())
            },
        },
    ]

    # Evaluate exact-oracle rows (E1..E3, 16 rows).
    exact_rows: list[dict[str, Any]] = []
    for cell_name, row_id in (
        ("recompute-80", "E1_reconcile_recompute_80"),
        ("recompute-256", "E1_reconcile_recompute_256"),
        ("deferral-80", "E1_reconcile_deferral_80"),
        ("deferral-256", "E1_reconcile_deferral_256"),
    ):
        rec = cell_recs[cell_name]
        exact_rows.append(
            {
                "id": row_id,
                "passed": (
                    not rec.defects
                    and all(
                        r.declared_preemption_count == r.preemption_event_count
                        and r.declared_cached_tokens
                        == r.initial_prefix_hit_tokens
                        for r in rec.requests
                    )
                ),
                "defect_count": len(rec.defects),
                "total_preemption_events": rec.total_preemption_events,
            }
        )

    rec80_by_id = {r.request_id: r for r in cell_traces["recompute-80"].requests}
    rec256_by_id = {r.request_id: r for r in cell_traces["recompute-256"].requests}
    for letter in ("a", "b", "c", "d"):
        rid = f"recompute-{letter}"
        r_lo = rec80_by_id[rid]
        r_hi = rec256_by_id[rid]
        exact_rows.append(
            {
                "id": f"E2_cross_capacity_tokens_recompute_{letter}",
                "passed": (
                    r_lo.output_token_ids == r_hi.output_token_ids
                    and r_lo.output_length == r_hi.output_length == 16
                    and r_lo.stop_reason == r_hi.stop_reason
                    and cmp_recompute.exact_output_token_parity
                ),
                "low_preemptions": r_lo.framework_preemption_count,
                "high_preemptions": r_hi.framework_preemption_count,
            }
        )

    def256_by_id = {r.request_id: r for r in cell_traces["deferral-256"].requests}
    for prefix in ("recompute", "deferral"):
        src_map = rec256_by_id if prefix == "recompute" else def256_by_id
        for letter in ("a", "b", "c", "d"):
            rid = f"{prefix}-{letter}"
            vllm_req = src_map[rid]
            tf_req = tf_by_id[rid]
            exact_rows.append(
                {
                    "id": f"E3_transformers_match_{prefix}_{letter}",
                    "passed": (
                        vllm_req.output_token_ids == tf_req.output_token_ids
                        and vllm_req.stop_reason == tf_req.stop_reason
                    ),
                    "output_length": vllm_req.output_length,
                }
            )

    beh_pass = sum(1 for item in behavioral if item["passed"])
    ref_pass = sum(1 for item in refusal_controls if item["passed"])
    fat_pass = sum(1 for item in fatal_guards if item["passed"])
    ex_pass = sum(1 for item in exact_rows if item["passed"])

    outcome = (
        "VOID"
        if fat_pass != len(fatal_guards)
        else (
            "PASS"
            if beh_pass == len(behavioral)
            and ref_pass == len(refusal_controls)
            and ex_pass == len(exact_rows)
            else "FAIL"
        )
    )

    summary = {
        "schema": "simllm-preplay-pressure-recompute-results-v1",
        "study_id": "preplay_pressure_recompute_v1",
        "task_id": "PLAY-9",
        "outcome": outcome,
        "pre_registered": True,
        "calibration_claim": False,
        "expectations_sha256": exp_sha,
        "cells": {
            name: pressure_reconciliation_to_json(rec)
            for name, rec in sorted(cell_recs.items())
        },
        "evidence_classes": {
            "scored_behavioral_instances": {
                "passed": beh_pass,
                "total": len(behavioral),
                "instances": behavioral,
            },
            "scored_refusal_and_defect_controls": {
                "passed": ref_pass,
                "total": len(refusal_controls),
                "controls": refusal_controls,
            },
            "fatal_guards": {
                "passed": fat_pass,
                "total": len(fatal_guards),
                "guards": fatal_guards,
            },
            "exact_oracle_rows": {
                "passed": ex_pass,
                "total": len(exact_rows),
                "rows": exact_rows,
            },
        },
    }
    results_bytes = (
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    (out_dir / "results.json").write_bytes(results_bytes)
    print(
        f"outcome={outcome} behavioral={beh_pass}/{len(behavioral)} "
        f"refusals={ref_pass}/{len(refusal_controls)} "
        f"fatal_guards={fat_pass}/{len(fatal_guards)} "
        f"exact_oracles={ex_pass}/{len(exact_rows)} "
        f"results_sha256={hashlib.sha256(results_bytes).hexdigest()}"
    )
    if outcome != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
