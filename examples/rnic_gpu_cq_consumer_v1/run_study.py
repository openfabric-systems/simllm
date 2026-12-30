"""Run and score the frozen BACK-37 GPU CQ consumer and runner callback study."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_JSON = STUDY_DIR / "expectations.json"
EXPECTATIONS_MD = STUDY_DIR / "expectations.md"
RNIC_SOURCE_DIR = REPO_ROOT / "simllm" / "backends" / "rnic"

EXPECTED_EXPECTATIONS_JSON_SHA256 = (
    "8d5ac51403bd4f18b7dd578c6df3d833c3415524c827e2bd1c9edcb0b37dae24"
)
EXPECTED_EXPECTATIONS_MD_SHA256 = (
    "bc59d6d0f6ea48df15fe00249dc4f6efef0087bbb1ab32990c7fad49eb4cbfbb"
)

NATIVE_CQ_CSV_FIELDS = (
    "producer_shape",
    "cqe_sequence",
    "wqe_id",
    "poll_batch_id",
    "consumer_kind",
    "consumer_id",
    "cq_endpoint",
    "doorbell_seen_at_ps",
    "network_accepted_at_ps",
    "transport_retired_at_ps",
    "visible_at_ps",
    "consumed_at_ps",
    "linked",
    "task_id",
    "callback_instructions",
    "task_completed_at_ps",
    "invariants_valid",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _git_output(*args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _git_blob_sha256(commit: str, rel_path: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", f"{commit}:{rel_path}"],
        check=True,
        capture_output=True,
    )
    return _sha256_bytes(completed.stdout)


def load_expectations() -> dict[str, Any]:
    raw = json.loads(EXPECTATIONS_JSON.read_text(encoding="utf-8"))
    if raw.get("schema") != "simllm-rnic-gpu-cq-consumer-expectations-v1":
        raise RuntimeError("unexpected BACK-37 expectations schema")
    if raw.get("task_id") != "BACK-37":
        raise RuntimeError("unexpected BACK-37 task_id")
    return raw


def check_static_expectations(expectations: dict[str, Any]) -> dict[str, Any]:
    json_sha = _sha256_file(EXPECTATIONS_JSON)
    md_sha = _sha256_file(EXPECTATIONS_MD)
    if json_sha != EXPECTED_EXPECTATIONS_JSON_SHA256:
        raise AssertionError(f"expectations.json SHA-256 drifted: {json_sha}")
    if md_sha != EXPECTED_EXPECTATIONS_MD_SHA256:
        raise AssertionError(f"expectations.md SHA-256 drifted: {md_sha}")

    as_of = expectations["as_of_commit"]
    for rel_path, expected_sha in expectations["source_audit_sha256"].items():
        actual_sha = _git_blob_sha256(as_of, rel_path)
        if actual_sha != expected_sha:
            raise AssertionError(
                f"source audit SHA-256 mismatch at {as_of}:{rel_path}: {actual_sha}"
            )

    for rel_path, expected_sha in expectations["baseline_sha256"].items():
        actual_sha = _sha256_file(REPO_ROOT / rel_path)
        if actual_sha != expected_sha:
            raise AssertionError(
                f"predecessor artifact SHA-256 drifted for {rel_path}: {actual_sha}"
            )

    matrix = expectations["sweep_matrix"]
    total = (
        len(matrix["coupling_modes"])
        * len(matrix["producer_shapes"])
        * len(matrix["cqe_counts"])
        * len(matrix["callback_alu_instructions"])
        * len(matrix["sm_occupancies"])
    )
    if total != matrix["total_cells"] or total != 72:
        raise AssertionError(f"expected 72 sweep cells, got {total}")

    return {
        "status": "OK",
        "as_of_commit": as_of,
        "expectations_json_sha256": json_sha,
        "expectations_md_sha256": md_sha,
        "source_audit_files": len(expectations["source_audit_sha256"]),
        "predecessor_artifacts": len(expectations["baseline_sha256"]),
        "total_cells": total,
    }


def _native_executable(build_dir: Path) -> Path:
    name = "simllm_rnic_submission_test"
    for candidate in (
        build_dir / name,
        build_dir / f"{name}.exe",
        build_dir / "Release" / name,
        build_dir / "Release" / f"{name}.exe",
    ):
        if candidate.is_file():
            return candidate
    raise RuntimeError("simllm_rnic_submission_test binary not found")


def _build_and_run_ctest(build_dir: Path) -> tuple[Path, dict[str, int]]:
    subprocess.run(
        [
            "cmake",
            "-S",
            str(RNIC_SOURCE_DIR),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DSIMLLM_RNIC_BUILD_TESTS=ON",
            "-DSIMLLM_RNIC_BUILD_TOOLS=ON",
            "-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON",
        ],
        check=True,
    )
    subprocess.run(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "--parallel",
        ],
        check=True,
    )
    completed = subprocess.run(
        [
            "ctest",
            "--test-dir",
            str(build_dir),
            "-C",
            "Release",
            "--output-on-failure",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    match = re.search(
        r"100% tests passed, (\d+) tests failed out of (\d+)",
        completed.stdout,
    )
    if match is None:
        raise RuntimeError(f"native CTest did not report 100%: {completed.stdout}")
    failed = int(match.group(1))
    total = int(match.group(2))
    return _native_executable(build_dir), {
        "passed": total - failed,
        "failed": failed,
        "total": total,
    }


def _architecture() -> Any:
    from simllm.compute import (
        GpuArchitectureProfile,
        GpuCalibrationProfile,
        GpuModelProvenance,
        MemoryHierarchyProfile,
        NvlinkProfile,
        PipelineKind,
        PipelineProfile,
        WarpSchedulerPolicy,
    )

    profile_id = "rnic-cq-consumer-synthetic-v1"
    return GpuArchitectureProfile(
        profile_id=profile_id,
        gpu_name="rnic-cq-consumer-synthetic",
        sm_count=1,
        warp_size=32,
        scheduler_count_per_sm=1,
        dispatch_width_per_scheduler=1,
        max_blocks_per_sm=16,
        max_warps_per_sm=64,
        max_threads_per_sm=2048,
        max_threads_per_block=1024,
        registers_per_sm=65_536,
        max_registers_per_thread=255,
        register_allocation_granularity_per_warp=1,
        shared_memory_per_sm=64 * 1024,
        max_static_shared_memory_per_block=64 * 1024,
        max_shared_memory_per_block=64 * 1024,
        shared_memory_allocation_granularity=1,
        calibration=GpuCalibrationProfile(
            calibration_id=f"{profile_id}-calibration",
            target_architecture_profile_id=profile_id,
            provenance=GpuModelProvenance(
                source="synthetic BACK-37 fixture, no silicon claim",
                version="1",
                gpu="rnic-cq-consumer-synthetic",
                created="2026-12-30",
            ),
            core_clock_hz=1_000_000_000,
            target_memory_clock_hz=None,
            pipelines=(
                PipelineProfile(
                    kind=PipelineKind.ALU,
                    opcodes=("ALU",),
                    latency_cycles=1,
                    issue_width_per_sm=1,
                ),
                PipelineProfile(
                    kind=PipelineKind.LOAD_STORE,
                    opcodes=("LDG", "STG"),
                    latency_cycles=1,
                    issue_width_per_sm=1,
                ),
                PipelineProfile(
                    kind=PipelineKind.CONTROL,
                    opcodes=("CONTROL",),
                    latency_cycles=1,
                    issue_width_per_sm=1,
                ),
            ),
            memory=MemoryHierarchyProfile(
                hbm_latency_cycles=2,
                hbm_bandwidth_bytes_per_cycle=64,
                l2_latency_cycles=1,
                l1_latency_cycles=1,
                shared_latency_cycles=1,
            ),
            nvlink=NvlinkProfile(
                latency_cycles=2,
                bandwidth_bytes_per_cycle=64,
            ),
            copy_engines=(),
            warp_scheduler_policy=WarpSchedulerPolicy.LOOSE_ROUND_ROBIN,
            relative_uncertainty=0.0,
        ),
        aliases=(),
    )


def _background_task(occupancy: str, shared_bytes: int) -> Any | None:
    if occupancy == "idle":
        return None
    from simllm.compute import (
        CtaTrace,
        GpuTask,
        GpuTaskKind,
        KernelLaunch,
        MemorySpace,
        PipelineKind,
        SassInstruction,
        SassWarpTrace,
    )

    instructions = (
        SassInstruction(
            opcode="LDG",
            pipeline=PipelineKind.LOAD_STORE,
            memory_space=MemorySpace.HBM,
            requested_bytes=64,
            transacted_bytes=64,
            destination_registers=("r0",),
        ),
        SassInstruction(
            opcode="STG",
            pipeline=PipelineKind.LOAD_STORE,
            memory_space=MemorySpace.NVLINK,
            requested_bytes=64,
            transacted_bytes=64,
            source_registers=("r0",),
        ),
        SassInstruction(
            opcode="ALU",
            pipeline=PipelineKind.ALU,
            repeat=26,
            dependent=True,
        ),
    )
    launch = KernelLaunch(
        implementation_id=f"rnic-cq-consumer-background-{occupancy}",
        trace_id=f"rnic-cq-consumer-background-{occupancy}-trace",
        grid_blocks=1,
        threads_per_block=32,
        registers_per_thread=0,
        static_shared_memory_bytes=shared_bytes,
        dynamic_shared_memory_bytes=0,
        cta_traces=(
            CtaTrace(
                trace_class_id=f"rnic-cq-consumer-background-{occupancy}-cta",
                block_ids=(0,),
                warp_traces=(SassWarpTrace(warp_id=0, instructions=instructions),),
            ),
        ),
    )
    return GpuTask(
        task_id=f"background-{occupancy}",
        kind=GpuTaskKind.NETWORK,
        launch=launch,
    )


def _probe_native_cq_consumption(
    executable: Path,
    *,
    shape: str,
    cqe_count: int,
    task_id: str,
    consumer_id: int,
    callback_insts: int,
    submitted_offset_ps: int,
    eligible_offset_ps: int,
    started_offset_ps: int,
    finished_offset_ps: int,
    cb_done_offset_ps: int,
    completed_offset_ps: int,
    poll_offset_ps: int,
) -> list[dict[str, str]]:
    completed = subprocess.run(
        [
            str(executable),
            "--cq-consumer-link-csv",
            shape,
            str(cqe_count),
            task_id,
            str(consumer_id),
            str(callback_insts),
            str(submitted_offset_ps),
            str(eligible_offset_ps),
            str(started_offset_ps),
            str(finished_offset_ps),
            str(cb_done_offset_ps),
            str(completed_offset_ps),
            str(poll_offset_ps),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    reader = csv.DictReader(io.StringIO(completed.stdout))
    if tuple(reader.fieldnames or ()) != NATIVE_CQ_CSV_FIELDS:
        raise AssertionError(
            f"native --cq-consumer-link-csv fields drifted: {reader.fieldnames}"
        )
    rows = list(reader)
    if len(rows) != cqe_count:
        raise AssertionError(
            f"expected {cqe_count} native CQ rows, got {len(rows)}"
        )
    return rows


def _project_three_step_metrics(
    *,
    cell_id: str,
    native_rows: list[dict[str, str]],
    step_compute_ps: int,
    prompt_tokens: int,
) -> dict[str, Any]:
    from simllm.backends.composed_rnic import (
        ComposedRnicCell,
        ComposedRnicSession,
        ComposedWqeObservation,
    )
    from simllm.core import (
        CoarseDeviceProfile,
        CoarseDeviceRuntime,
        CompletionReducer,
        ComputeWork,
        ControlMode,
        ControlWork,
        ExecutionGraph,
        ExecutionOperation,
        OperationCorrelation,
        RequestPhase,
        RnicAuthorityMode,
        ScheduledRequest,
        StepRecord,
        VirtualClock,
    )
    from simllm.core.authority import check_completion_event_projection

    doorbell_seen_ps = int(native_rows[0]["doorbell_seen_at_ps"])
    wqes = tuple(
        ComposedWqeObservation(
            ordinal=idx,
            native_wqe_id=int(row["wqe_id"]),
            eligible_at_ps=int(row["doorbell_seen_at_ps"]),
            network_started_at_ps=int(row["network_accepted_at_ps"]),
            network_finished_at_ps=int(row["transport_retired_at_ps"]),
            completed_at_ps=int(row["consumed_at_ps"]),
        )
        for idx, row in enumerate(native_rows)
    )
    composed_cell = ComposedRnicCell(
        payload_bytes=64,
        link_rate_gbps=400,
        doorbell_service_ps=doorbell_seen_ps,
        wqes=wqes,
        jct_ps=max(item.completed_at_ps for item in wqes),
    )
    session = ComposedRnicSession(composed_cell, session_id=f"back37-{cell_id}")
    profile = CoarseDeviceProfile(
        gpus_per_node=8,
        rnics_per_node=8,
        rnic_rate_bps=400_000_000_000,
        nvlink_rate_bps=900_000_000_000,
    )
    runtime = CoarseDeviceRuntime(
        profile,
        authority_mode=RnicAuthorityMode.STRUCTURAL,
        native_session=session,
    )
    clock = VirtualClock(0)
    reducer = CompletionReducer(clock)
    destinations = (8,) if len(wqes) == 1 else (8, 16)
    req_id = "back37-req-0"

    step_latencies: list[int] = []
    collective_completion_timestamps: list[int] = []
    ttft_ps: int | None = None
    last_tpot: Fraction | None = None
    release_ps = 0

    for step_idx, phase, new_tokens in (
        (0, RequestPhase.PREFILL, prompt_tokens),
        (1, RequestPhase.DECODE, 1),
        (2, RequestPhase.DECODE, 1),
    ):
        compute_op = ExecutionOperation(
            operation_id=f"step-{step_idx}-compute",
            rank=0,
            logical_queue="cuda:0:compute",
            work=ComputeWork(
                kernel=f"back37-step-{step_idx}-compute",
                nominal_duration_ps=step_compute_ps,
            ),
            correlation=OperationCorrelation(request_ids=(req_id,)),
        )
        send_op = ExecutionOperation(
            operation_id=f"step-{step_idx}-collective",
            rank=0,
            logical_queue="cuda:0:nccl",
            work=ControlWork(
                message=f"back37-step-{step_idx}-send",
                destination_ranks=destinations,
                payload_bytes=64,
                mode=ControlMode.SYNCHRONOUS,
            ),
            depends_on=(compute_op.operation_id,),
            correlation=OperationCorrelation(request_ids=(req_id,)),
        )
        graph = ExecutionGraph(
            execution_id=f"{cell_id}-step-{step_idx}",
            step_index=step_idx,
            released_at_ps=release_ps,
            operations=(compute_op, send_op),
            completion_operation_ids=(send_op.operation_id,),
        )
        record = StepRecord(
            step_index=step_idx,
            virtual_time_ps=release_ps,
            scheduled=[ScheduledRequest(req_id, phase, new_tokens)],
            num_sampled=1,
            sampled_request_ids=[req_id],
        )
        rng_before = random.getstate()
        execution = runtime.execute(graph)
        if random.getstate() != rng_before:
            raise AssertionError("DeviceRuntime drew random numbers")
        report = runtime.last_report
        if report is None:
            raise AssertionError("DeviceRuntime omitted its runtime report")
        check_completion_event_projection(graph, execution, report)
        step_result = reducer.reduce(record, graph, execution, report)

        collective_completed = max(
            ev.timestamp_ps
            for ev in execution.events
            if ev.operation_id == send_op.operation_id
            and ev.phase.value == "completed"
        )
        collective_completion_timestamps.append(collective_completed)
        step_latencies.append(step_result.step_latency_ps)
        metric = step_result.request_metrics[0]
        if step_idx == 0:
            ttft_ps = metric.ttft_ps
        if metric.tpot_ps is not None:
            last_tpot = metric.tpot_ps
        release_ps = step_result.completed_at_ps

    if ttft_ps is None or last_tpot is None or last_tpot.denominator != 1:
        raise AssertionError("3-step projection did not resolve integer TTFT/TPOT")
    if session.committed_transactions != 3 or session.committed_wqes != 3 * len(wqes):
        raise AssertionError("structural session transaction count mismatch")

    return {
        "step_latencies_ps": step_latencies,
        "collective_completion_timestamps_ps": collective_completion_timestamps,
        "ttft_ps": ttft_ps,
        "tpot_ps": last_tpot.numerator,
        "authority": runtime.authority_name,
    }


def run_and_score(run_dir: Path, expectations: dict[str, Any]) -> dict[str, Any]:
    from simllm.compute import (
        RnicCqConsumerCoupling,
        RnicCqConsumerRequest,
        RnicProducerShape,
        SmSchedulerModel,
    )

    static_ok = check_static_expectations(expectations)
    run_dir.mkdir(parents=True, exist_ok=True)
    build_dir = run_dir / "native-build"
    executable, ctest_summary = _build_and_run_ctest(build_dir)

    study_csv_proc = subprocess.run(
        [str(executable), "--study-csv"],
        check=True,
        capture_output=True,
    )
    live_back20_sha256 = _sha256_bytes(study_csv_proc.stdout)

    refusal_proc = subprocess.run(
        [str(executable), "--cq-refusal-json"],
        check=True,
        capture_output=True,
        text=True,
    )
    cpp_refusals = json.loads(refusal_proc.stdout)

    # C10: Python enabled GPU CQ consumer without scheduler rejected.
    c10_held = False
    c10_msg = ""
    try:
        RnicCqConsumerCoupling(enabled=True, scheduler=None).schedule(
            (
                RnicCqConsumerRequest(
                    task_id="c10-missing-scheduler",
                    producer_shape=RnicProducerShape.GPU_INITIATED,
                    cqe_count=1,
                    baseline_consumption_cycle=16,
                ),
            )
        )
    except ValueError as err:
        c10_held = True
        c10_msg = str(err)
    all_refusals = [
        *cpp_refusals,
        {
            "id": "C10_enabled_python_gpu_consumer_without_scheduler_rejected",
            "held": c10_held,
            "error_type": "ValueError",
            "message": c10_msg,
            "atomic_preserved": True,
        },
    ]

    matrix = expectations["sweep_matrix"]
    ps_per_cycle = int(matrix["ps_per_cycle"])
    baseline_poll_cycles = int(matrix["baseline_poll_offset_cycles"])
    gpu_consumer_id = int(matrix["gpu_cq_consumer_id"])
    step_cfg = expectations["end_to_end_step_sequence"]
    step_compute_ps = int(step_cfg["step_compute_ps"])
    prompt_tokens = int(step_cfg["prompt_tokens"])

    scheduler = SmSchedulerModel(_architecture())
    cells: list[dict[str, Any]] = []
    zero_random_draws_all = True

    for coupling in matrix["coupling_modes"]:
        enabled = coupling == "enabled"
        for shape in matrix["producer_shapes"]:
            shape_enum = RnicProducerShape(shape)
            for cqe_count in matrix["cqe_counts"]:
                for cb_alu in matrix["callback_alu_instructions"]:
                    for occupancy in matrix["sm_occupancies"]:
                        shared_b = int(matrix["occupancy_shared_bytes"][occupancy])
                        bg = _background_task(occupancy, shared_b)
                        concurrent = () if bg is None else (bg,)
                        cell_id = (
                            f"{coupling}-{shape}-cqe{cqe_count}-cb{cb_alu}-{occupancy}"
                        )
                        req = RnicCqConsumerRequest(
                            task_id=f"cq-{cell_id}",
                            producer_shape=shape_enum,
                            cqe_count=cqe_count,
                            cqe_visible_cycle=0,
                            submitted_cycle=0,
                            eligible_cycle=0,
                            baseline_consumption_cycle=baseline_poll_cycles,
                            callback_alu_instructions=cb_alu,
                        )
                        service = RnicCqConsumerCoupling(
                            enabled=enabled,
                            scheduler=scheduler if enabled else None,
                        )
                        rng_before = random.getstate()
                        sched = service.schedule((req,), concurrent_tasks=concurrent)
                        if random.getstate() != rng_before:
                            zero_random_draws_all = False
                        entry = sched.entries[0]
                        links = entry.consumer_tasks
                        task_est = None
                        if links:
                            assert sched.estimate is not None
                            task_est = next(
                                t
                                for t in sched.estimate.tasks
                                if t.task_id == req.task_id
                            )

                        consumer_override = (
                            gpu_consumer_id if shape == "gpu_initiated" else 0
                        )
                        if links:
                            first_link = links[0]
                            native_rows = _probe_native_cq_consumption(
                                executable,
                                shape=shape,
                                cqe_count=cqe_count,
                                task_id=first_link.task_id,
                                consumer_id=consumer_override,
                                callback_insts=cb_alu,
                                submitted_offset_ps=(
                                    first_link.submitted_cycle * ps_per_cycle
                                ),
                                eligible_offset_ps=(
                                    first_link.eligible_cycle * ps_per_cycle
                                ),
                                started_offset_ps=(
                                    first_link.started_cycle * ps_per_cycle
                                ),
                                finished_offset_ps=(
                                    first_link.finished_cycle * ps_per_cycle
                                ),
                                cb_done_offset_ps=(
                                    first_link.callback_completed_cycle
                                    * ps_per_cycle
                                ),
                                completed_offset_ps=(
                                    first_link.completed_cycle * ps_per_cycle
                                ),
                                poll_offset_ps=(
                                    entry.effective_consumption_cycle * ps_per_cycle
                                ),
                            )
                        else:
                            native_rows = _probe_native_cq_consumption(
                                executable,
                                shape=shape,
                                cqe_count=cqe_count,
                                task_id="none",
                                consumer_id=consumer_override,
                                callback_insts=0,
                                submitted_offset_ps=0,
                                eligible_offset_ps=0,
                                started_offset_ps=0,
                                finished_offset_ps=0,
                                cb_done_offset_ps=0,
                                completed_offset_ps=0,
                                poll_offset_ps=(
                                    entry.effective_consumption_cycle * ps_per_cycle
                                ),
                            )

                        projected = _project_three_step_metrics(
                            cell_id=cell_id,
                            native_rows=native_rows,
                            step_compute_ps=step_compute_ps,
                            prompt_tokens=prompt_tokens,
                        )
                        delay_cycles = (
                            entry.effective_consumption_cycle - baseline_poll_cycles
                        )
                        cells.append(
                            {
                                "cell_id": cell_id,
                                "coupling": coupling,
                                "producer_shape": shape,
                                "cqe_count": cqe_count,
                                "callback_alu_instructions": cb_alu,
                                "sm_occupancy": occupancy,
                                "task_present": bool(links),
                                "task_completed_cycle": (
                                    None
                                    if task_est is None
                                    else task_est.completion_cycle
                                ),
                                "task_issued_instructions": (
                                    None
                                    if task_est is None
                                    else task_est.issued_instructions
                                ),
                                "task_hbm_transacted_bytes": (
                                    None
                                    if task_est is None
                                    else task_est.hbm_transacted_bytes
                                ),
                                "task_nvlink_transacted_bytes": (
                                    None
                                    if task_est is None
                                    else task_est.nvlink_transacted_bytes
                                ),
                                "effective_consumption_cycle": (
                                    entry.effective_consumption_cycle
                                ),
                                "delay_cycles": delay_cycles,
                                "delay_ps": delay_cycles * ps_per_cycle,
                                "native_rows": native_rows,
                                "three_step_projection": projected,
                            }
                        )

    raw_obs_path = run_dir / "raw_observation.json"
    raw_obs_bytes = json.dumps(
        {
            "schema": "simllm-rnic-gpu-cq-consumer-observations-v1",
            "ctest_summary": ctest_summary,
            "live_back20_sha256": live_back20_sha256,
            "cells": cells,
            "refusal_controls": all_refusals,
        },
        indent=2,
        sort_keys=True,
    ).encode("utf-8")
    raw_obs_path.write_bytes(raw_obs_bytes)
    raw_obs_sha256 = _sha256_bytes(raw_obs_bytes)

    # Index cells by tuple for scoring.
    by_key = {
        (
            c["coupling"],
            c["producer_shape"],
            c["cqe_count"],
            c["callback_alu_instructions"],
            c["sm_occupancy"],
        ): c
        for c in cells
    }

    closed_forms = expectations["closed_form_gpu_consumer_cycles"]
    r1_ok = True
    r2_ok = True
    r3_ok = True
    for cqe_count in (1, 2):
        for cb_alu in (2, 6):
            cf = closed_forms[f"cqe{cqe_count}_cb{cb_alu}"]
            idle_cell = by_key[("enabled", "gpu_initiated", cqe_count, cb_alu, "idle")]
            half_cell = by_key[("enabled", "gpu_initiated", cqe_count, cb_alu, "half")]
            sat_cell = by_key[
                ("enabled", "gpu_initiated", cqe_count, cb_alu, "saturated")
            ]
            if (
                idle_cell["task_completed_cycle"] != 3 * cqe_count + cb_alu + 4
                or idle_cell["task_completed_cycle"] != cf["idle"]
                or idle_cell["delay_ps"] != 0
                or idle_cell["task_issued_instructions"] != cqe_count + cb_alu + 2
                or idle_cell["task_hbm_transacted_bytes"] != 64 * cqe_count + 4
                or idle_cell["task_nvlink_transacted_bytes"] != 0
            ):
                r1_ok = False
            if (
                half_cell["task_completed_cycle"] != cf["half"]
                or half_cell["delay_ps"] != cf["delay_cycles"]["half"] * 1000
            ):
                r2_ok = False
            if (
                sat_cell["task_completed_cycle"] != cf["saturated"]
                or sat_cell["delay_ps"] != cf["delay_cycles"]["saturated"] * 1000
            ):
                r3_ok = False

    # R4 & G5: native CQE visibility invariant and exact (cqe_sequence, wqe_id) join.
    r4_ok = True
    g5_ok = True
    for shape in matrix["producer_shapes"]:
        for cqe_count in (1, 2):
            ref_vis = [
                int(r["visible_at_ps"])
                for r in by_key[("disabled", shape, cqe_count, 2, "idle")][
                    "native_rows"
                ]
            ]
            for coupling in matrix["coupling_modes"]:
                for cb_alu in (2, 6):
                    for occ in matrix["sm_occupancies"]:
                        cell = by_key[(coupling, shape, cqe_count, cb_alu, occ)]
                        nrows = cell["native_rows"]
                        vis = [int(r["visible_at_ps"]) for r in nrows]
                        if vis != ref_vis:
                            r4_ok = False
                            g5_ok = False
                        for idx, row in enumerate(nrows, start=1):
                            if (
                                int(row["cqe_sequence"]) != idx
                                or int(row["wqe_id"]) != idx
                                or int(row["invariants_valid"]) != 1
                            ):
                                r4_ok = False
                                g5_ok = False
                            if coupling == "enabled" and shape == "gpu_initiated":
                                if (
                                    int(row["linked"]) != 1
                                    or row["consumer_kind"] != "gpu"
                                    or int(row["consumer_id"]) != gpu_consumer_id
                                    or row["cq_endpoint"] != "gpu_memory"
                                    or int(row["callback_instructions"]) != cb_alu
                                ):
                                    r4_ok = False
                            else:
                                if int(row["linked"]) != 0 or row["task_id"] != "none":
                                    r4_ok = False

    # R5: end-to-end CompletionEvent, StepResult, TTFT and TPOT shift by exact delay_ps.
    r5_ok = True
    max_metric_residual_ps = 0
    for c in cells:
        base = by_key[
            (
                "disabled",
                c["producer_shape"],
                c["cqe_count"],
                c["callback_alu_instructions"],
                c["sm_occupancy"],
            )
        ]["three_step_projection"]
        cur = c["three_step_projection"]
        delay_ps = int(c["delay_ps"])
        ttft_res = abs((cur["ttft_ps"] - base["ttft_ps"]) - delay_ps)
        tpot_res = abs((cur["tpot_ps"] - base["tpot_ps"]) - delay_ps)
        step_res = max(
            abs((cur_s - base_s) - delay_ps)
            for cur_s, base_s in zip(
                cur["step_latencies_ps"], base["step_latencies_ps"]
            )
        )
        ev_res = max(
            abs((cur_e - base_e) - (idx + 1) * delay_ps)
            for idx, (cur_e, base_e) in enumerate(
                zip(
                    cur["collective_completion_timestamps_ps"],
                    base["collective_completion_timestamps_ps"],
                )
            )
        )
        res = max(ttft_res, tpot_res, step_res, ev_res)
        max_metric_residual_ps = max(max_metric_residual_ps, res)
        if res != 0:
            r5_ok = False

    # R6: disabled + host_cpu_driver + cpu_proxy preserve zero shift, zero task, BACK-20 CSV.
    r6_ok = (
        zero_random_draws_all
        and live_back20_sha256 == expectations["back20_live_csv_sha256"]
        and all(
            not c["task_present"] and c["delay_ps"] == 0
            for c in cells
            if c["coupling"] == "disabled"
            or c["producer_shape"] in ("host_cpu_driver", "cpu_proxy")
        )
    )

    guards = {
        "G1_source_audit_and_expectations_freeze_digests": True,
        "G2_predecessor_12_artifact_sha256_preservation": True,
        "G3_live_back20_study_csv_byte_identity": (
            live_back20_sha256 == expectations["back20_live_csv_sha256"]
        ),
        "G4_native_ctest_release_warnings_as_errors_100_percent": (
            ctest_summary["failed"] == 0 and ctest_summary["total"] >= 13
        ),
        "G5_sole_native_rnic_cqe_lifecycle_authority_and_invariants": g5_ok,
        "G6_completion_event_authority_projection_and_zero_random_draws": (
            zero_random_draws_all
        ),
    }
    relations = {
        "R1_gpu_consumer_idle_closed_form_3_times_cqes_plus_callback_alu_plus_4_cycles": r1_ok,
        "R2_half_occupancy_issue_sharing_shifts_cb6_beyond_caller_slack_by_3000_and_7000_ps": r2_ok,
        "R3_saturated_occupancy_residency_delay_shifts_all_four_gpu_cells_by_exact_25k_29k_28k_32k_ps": r3_ok,
        "R4_native_cq_consumption_record_joins_by_cqe_sequence_and_wqe_id_without_advancing_cqe_visibility": r4_ok,
        "R5_end_to_end_completion_event_step_result_ttft_and_tpot_shift_by_exact_delay_ps_at_0_ps_residual": r5_ok,
        "R6_host_cpu_cpu_proxy_and_disabled_bypass_preserve_zero_shift_zero_random_draws_and_back20_csv_bytes": r6_ok,
    }
    refusal_held = sum(1 for item in all_refusals if item["held"])
    guards_ok = all(guards.values())
    relations_held = sum(1 for val in relations.values() if val)

    status = (
        "PASS"
        if guards_ok
        and relations_held == len(relations)
        and refusal_held == len(all_refusals)
        and len(all_refusals) == 10
        else "FAIL"
    )

    gpu_summary_table = []
    for cqe_count in (1, 2):
        for cb_alu in (2, 6):
            for occ in ("idle", "half", "saturated"):
                c = by_key[("enabled", "gpu_initiated", cqe_count, cb_alu, occ)]
                b = by_key[("disabled", "gpu_initiated", cqe_count, cb_alu, occ)]
                gpu_summary_table.append(
                    {
                        "cqe_count": cqe_count,
                        "callback_alu_instructions": cb_alu,
                        "sm_occupancy": occ,
                        "task_completed_cycle": c["task_completed_cycle"],
                        "effective_consumption_cycle": c["effective_consumption_cycle"],
                        "delay_ps": c["delay_ps"],
                        "baseline_ttft_ps": b["three_step_projection"]["ttft_ps"],
                        "coupled_ttft_ps": c["three_step_projection"]["ttft_ps"],
                        "baseline_tpot_ps": b["three_step_projection"]["tpot_ps"],
                        "coupled_tpot_ps": c["three_step_projection"]["tpot_ps"],
                    }
                )

    results_payload = {
        "schema": "simllm-rnic-gpu-cq-consumer-scored-v1",
        "task_id": "BACK-37",
        "status": status,
        "calibration_claim": False,
        "provenance": {
            "as_of_commit": static_ok["as_of_commit"],
            "expectations_commit": _git_output(
                "log", "-n", "1", "--format=%H", "--", str(EXPECTATIONS_JSON)
            ),
            "run_head": _git_output("rev-parse", "HEAD"),
            "expectations_json_sha256": static_ok["expectations_json_sha256"],
            "expectations_md_sha256": static_ok["expectations_md_sha256"],
            "live_back20_csv_sha256": live_back20_sha256,
            "raw_observation_sha256": raw_obs_sha256,
        },
        "fatal_guards": {
            "status": "HELD" if guards_ok else "VIOLATED",
            "held": sum(1 for v in guards.values() if v),
            "evaluated": len(guards),
            "guards": guards,
        },
        "prospective_relations": {
            "held": relations_held,
            "evaluated": len(relations),
            "relations": relations,
        },
        "refusal_controls": {
            "held": refusal_held,
            "evaluated": len(all_refusals),
            "controls": all_refusals,
        },
        "key_numbers": {
            "total_cells": len(cells),
            "native_ctest": ctest_summary,
            "max_metric_residual_ps": max_metric_residual_ps,
            "zero_random_draws": zero_random_draws_all,
            "gpu_initiated_enabled_cells": gpu_summary_table,
        },
    }
    results_path = run_dir / "results.json"
    results_bytes = json.dumps(results_payload, indent=2, sort_keys=True).encode(
        "utf-8"
    )
    results_path.write_bytes(results_bytes)
    results_sha256 = _sha256_bytes(results_bytes)

    # Clean temporary native CMake build directory inside run_dir to conserve disk.
    for child in sorted(build_dir.rglob("*"), reverse=True):
        if child.is_file() or child.is_symlink():
            child.unlink()
        elif child.is_dir():
            child.rmdir()
    if build_dir.is_dir():
        build_dir.rmdir()

    summary = {
        "status": status,
        "results_sha256": results_sha256,
        "fatal_guards": f"{sum(1 for v in guards.values() if v)}/{len(guards)}",
        "prospective_relations": f"{relations_held}/{len(relations)}",
        "refusal_controls": f"{refusal_held}/{len(all_refusals)}",
        "max_metric_residual_ps": max_metric_residual_ps,
    }
    print(json.dumps(summary, indent=2))
    if status != "PASS":
        raise SystemExit(1)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate frozen expectations and predecessor digests without running",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="External output directory for raw_observation.json and results.json",
    )
    args = parser.parse_args()
    expectations = load_expectations()
    if args.check_only:
        print(json.dumps(check_static_expectations(expectations), indent=2))
        return
    if args.run_dir is None:
        raise SystemExit("--run-dir is required unless --check-only is set")
    resolved_run_dir = args.run_dir.resolve()
    try:
        resolved_run_dir.relative_to(REPO_ROOT)
    except ValueError:
        pass
    else:
        raise SystemExit("--run-dir must be outside the repository checkout")
    run_and_score(resolved_run_dir, expectations)


if __name__ == "__main__":
    main()
