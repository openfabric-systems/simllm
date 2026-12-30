"""Scored VLLM-19 and SGL-13 study: metric-live communicator runtime projection."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from simllm._local_config import path_from_env

STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_JSON_PATH = STUDY_DIR / "expectations.json"
EXPECTATIONS_MD_PATH = STUDY_DIR / "expectations.md"
FREEZE_COMMIT = "bfd843c1ad14f1791eff6082699ffaf61ea424cf"
FROZEN_EXPECTATIONS_JSON_SHA256 = (
    "f9b1153ab6c289c089fd732119fc558cafdbc84f4c9462b935c17a4a16f02bdc"
)
FROZEN_EXPECTATIONS_MD_SHA256 = (
    "dd3e11fb215f58daf30074aed5cf89f69d026b02f5d40c571f88f4e50c9f8ca7"
)

MODEL_CACHE_REL = (
    Path("hub")
    / "models--ibm-granite--granite-3.0-1b-a400m-instruct"
    / "snapshots"
    / "ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445"
)

PROMPT_TOKENS_0 = [101, 102, 103, 104, 105, 106, 107, 108]
PROMPT_TOKENS_1 = [201, 202, 203, 204, 205, 206, 207, 208]
MAX_NEW_TOKENS = 4


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _git_blob_sha256(rev: str, rel_path: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "show", f"{rev}:{rel_path}"],
        check=True,
        capture_output=True,
    )
    return _sha256_bytes(completed.stdout)


def _resolve_model_path() -> Path:
    hf_home = path_from_env("HF_HOME")
    if hf_home is None:
        raise RuntimeError("HF_HOME must point to the local HuggingFace cache")
    candidate = hf_home / MODEL_CACHE_REL
    if not (candidate / "config.json").is_file():
        raise RuntimeError(f"cached Granite snapshot missing at {candidate}")
    return candidate


def _run_operator_and_refusal_suite() -> dict[str, Any]:
    from simllm.adapters.sglang import SimWorkerConfig
    from simllm.adapters.sglang.communicator import (
        SimGroupCoordinator as SglSimGroupCoordinator,
    )
    from simllm.adapters.vllm import (
        FLOAT32,
        OBSERVED_SCHEDULE_COMMUNICATOR,
        ShapeTensor,
        SimExecutorConfig,
        SimGroupCoordinator,
        SimWorker,
        reset_configuration,
    )
    from simllm.backends import (
        CommunicatorRuntimeStepSink,
        observations_from_coordinator_events,
    )
    from simllm.compute import NcclStackConfig
    from simllm.core import (
        CoarseDeviceProfile,
        CoarseDeviceRuntime,
        CollectiveWork,
        EventPhase,
        ExecutionGraph,
        ExecutionOperation,
        RequestPhase,
        ScheduledRequest,
        StepRecord,
        VirtualClock,
        check_completion_event_projection,
        collective_goal_tags,
    )
    from simllm.traffic import plan_execution_graph_collectives

    rng_before = random.getstate()
    record = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[
            ScheduledRequest(
                request_id="req-0",
                phase=RequestPhase.PREFILL,
                num_new_tokens=8,
                num_cached_tokens=0,
                context_length=8,
            )
        ],
        num_sampled=1,
        sampled_request_ids=["req-0"],
    )

    operator_rows: dict[str, dict[str, int]] = {
        "all_reduce": {},
        "all_gather": {},
        "all_gather_output_tensor_list": {},
        "broadcast": {},
        "send_distinct_peer": {},
        "recv_distinct_peer": {},
    }
    zero_payload_rows: dict[str, int] = {}
    verified_steps = 0
    zero_clock_mutations = True

    for op_key, op_widths in operator_rows.items():
        for width in (1, 2, 4, 8):
            clock = VirtualClock(0)
            chunk = 4_096 // width if op_key == "all_reduce" else 4_096
            coord = SglSimGroupCoordinator(
                group_name="tp",
                ranks=tuple(range(width)),
                rank=0,
                local_rank=0,
                clock=clock,
                stack_config=NcclStackConfig(
                    channel_count=1,
                    chunk_bytes=chunk,
                    fifo_slots_per_channel=2,
                ),
            )
            tensor = ShapeTensor((1_024,), dtype=FLOAT32, element_size_bytes=4)
            if op_key == "all_reduce":
                coord.all_reduce(tensor)
            elif op_key == "all_gather":
                coord.all_gather(tensor, dim=0)
            elif op_key == "all_gather_output_tensor_list":
                outputs = [
                    ShapeTensor((1_024,), dtype=FLOAT32, element_size_bytes=4)
                    for _ in range(width)
                ]
                coord.all_gather(tensor, output_tensor_list=outputs)
            elif op_key == "broadcast":
                coord.broadcast(tensor, src=width - 1)
            elif op_key == "send_distinct_peer":
                coord.send(tensor, dst=1 if width > 1 else 0)
            elif op_key == "recv_distinct_peer":
                coord.recv((1_024,), FLOAT32, src=width - 1 if width > 1 else 0)

            if clock.now_ps != 0 or coord.events[0].timestamp_ps != 0:
                zero_clock_mutations = False
            sink = CommunicatorRuntimeStepSink(
                runtime=CoarseDeviceRuntime(
                    CoarseDeviceProfile(nvlink_rate_bps=800_000_000_000)
                )
            )
            sink.bind_clock(clock)
            res = sink(
                record,
                observations_from_coordinator_events(record, coord.events),
            )
            verified_steps += 1
            op_widths[str(width)] = res.step_latency_ps

    for op_name in ("all_reduce", "all_gather", "broadcast", "send", "recv"):
        clock = VirtualClock(0)
        coord = SimGroupCoordinator(
            group_name="tp",
            ranks=(0, 1, 2, 3),
            rank=0,
            local_rank=0,
            clock=clock,
        )
        empty = ShapeTensor((0,), dtype=FLOAT32, element_size_bytes=4)
        if op_name == "all_reduce":
            coord.all_reduce(empty)
        elif op_name == "all_gather":
            coord.all_gather(empty, dim=0)
        elif op_name == "broadcast":
            coord.broadcast(empty, src=1)
        elif op_name == "send":
            coord.send(empty, dst=1)
        else:
            coord.recv((0,), FLOAT32, src=2)
        if clock.now_ps != 0:
            zero_clock_mutations = False
        sink = CommunicatorRuntimeStepSink(
            runtime=CoarseDeviceRuntime(
                CoarseDeviceProfile(nvlink_rate_bps=800_000_000_000)
            )
        )
        sink.bind_clock(clock)
        res = sink(
            record,
            observations_from_coordinator_events(record, coord.events),
        )
        verified_steps += 1
        zero_payload_rows[op_name] = res.step_latency_ps

    # Refusal controls C1, C3, C4, C5, C6, C7, C8 (C2 is verified in live SGLang subprocess)
    refusals: dict[str, dict[str, Any]] = {}

    def _expect_refusal(key: str, exc_types: tuple[type[BaseException], ...], fn: Any) -> None:
        try:
            fn()
        except exc_types as exc:
            refusals[key] = {
                "passed": True,
                "exception": type(exc).__name__,
                "message": str(exc),
            }
            return
        refusals[key] = {"passed": False, "exception": None, "message": "did not raise"}

    _expect_refusal(
        "C1_sglang_project_communicator_without_communicator_tp_size_rejected",
        (ValueError,),
        lambda: SimWorkerConfig(project_communicator=True),
    )
    _expect_refusal(
        "C3_sglang_non_boolean_project_communicator_rejected",
        (TypeError,),
        lambda: SimWorkerConfig(
            communicator_tp_size=4,
            project_communicator="true",  # type: ignore[arg-type]
        ),
    )

    prev_mode = os.environ.get("SIMLLM_VLLM_WORKER_MODE")
    os.environ["SIMLLM_VLLM_WORKER_MODE"] = "skeleton"
    try:
        reset_configuration()
        from tests.test_communicator_runtime_projection import _transcribed_vllm_config

        _expect_refusal(
            "C4_vllm_communicator_schedule_without_observation_step_sink_rejected",
            (TypeError,),
            lambda: SimWorker(
                vllm_config=_transcribed_vllm_config(tp_size=2),
                local_rank=0,
                rank=0,
                distributed_init_method="tcp://127.0.0.1:29500",
                is_driver_worker=True,
                _simllm_config=SimExecutorConfig(
                    observed_schedule=OBSERVED_SCHEDULE_COMMUNICATOR
                ),
            ),
        )
    finally:
        reset_configuration()
        if prev_mode is None:
            os.environ.pop("SIMLLM_VLLM_WORKER_MODE", None)
        else:
            os.environ["SIMLLM_VLLM_WORKER_MODE"] = prev_mode

    _expect_refusal(
        "C5_unknown_vllm_observed_schedule_spelling_rejected",
        (ValueError,),
        lambda: SimExecutorConfig(observed_schedule="unknown-communicator-mode"),
    )

    bad_graph = ExecutionGraph(
        execution_id="bad-collective",
        step_index=0,
        released_at_ps=0,
        operations=(
            ExecutionOperation(
                operation_id="bad",
                rank=0,
                logical_queue="cuda:0:comm",
                work=CollectiveWork("reduce-scatter", (0, 1), 4_096, "tree"),
            ),
        ),
    )

    def _run_c6() -> None:
        collective_goal_tags(bad_graph)
        plan_execution_graph_collectives(bad_graph)

    _expect_refusal(
        "C6_collective_plan_unsupported_collective_or_algorithm_rejected",
        (ValueError,),
        _run_c6,
    )

    def _run_c7() -> None:
        unbound = CommunicatorRuntimeStepSink()
        obs = observations_from_coordinator_events(record, ())
        try:
            unbound(record, obs)
        except RuntimeError:
            pass
        else:
            raise AssertionError("unbound sink did not raise RuntimeError")
        c1 = VirtualClock(50)
        unbound.bind_clock(c1)
        unbound(record, obs)

    _expect_refusal(
        "C7_communicator_sink_clock_mismatch_or_unbound_clock_rejected",
        (ValueError,),
        _run_c7,
    )

    def _run_c8() -> None:
        c = VirtualClock(0)
        coord = SimGroupCoordinator(
            group_name="tp",
            ranks=(0, 1),
            rank=0,
            local_rank=0,
            clock=c,
            stack_config=NcclStackConfig(
                channel_count=1,
                chunk_bytes=2_048,
                fifo_slots_per_channel=2,
            ),
        )
        coord.all_reduce(ShapeTensor((1_024,), dtype=FLOAT32, element_size_bytes=4))
        s = CommunicatorRuntimeStepSink(
            runtime=CoarseDeviceRuntime(
                CoarseDeviceProfile(nvlink_rate_bps=800_000_000_000)
            )
        )
        s.bind_clock(c)
        s(record, observations_from_coordinator_events(record, coord.events))
        out = s.outcomes[0]
        tampered = replace(
            out.execution_result,
            events=tuple(
                replace(ev, completed_bytes=(ev.completed_bytes or 0) + 128)
                if ev.subject_object_id is None and ev.phase is EventPhase.COMPLETED
                else ev
                for ev in out.execution_result.events
            ),
        )
        check_completion_event_projection(out.graph, tampered, out.runtime_report)

    _expect_refusal(
        "C8_tampered_completion_event_bytes_rejected_by_authority_check",
        (ValueError,),
        _run_c8,
    )

    rng_after = random.getstate()
    return {
        "operator_rows_800g_4096b_ps": operator_rows,
        "zero_payload_rows_ps": zero_payload_rows,
        "verified_projection_steps": verified_steps,
        "zero_coordinator_clock_mutations": zero_clock_mutations,
        "zero_python_random_draws": rng_before == rng_after,
        "refusals": refusals,
    }


def _run_vllm_live_submode(out_path: Path, run_dir: Path) -> None:
    from vllm import LLM, SamplingParams

    from simllm.adapters.vllm import (
        INT32,
        OBSERVED_SCHEDULE_COMMUNICATOR,
        OBSERVED_SCHEDULE_OFF,
        GroupCoordinatorObserver,
        SimExecutorConfig,
        SimGroupCoordinator,
        SimModelRunner,
        configure,
        latest_worker,
        reset_configuration,
    )
    from simllm.backends import CommunicatorRuntimeStepSink
    from simllm.compute import NcclStackConfig
    from simllm.core import (
        CoarseDeviceProfile,
        CoarseDeviceRuntime,
        step_records_to_json,
    )

    model_path = _resolve_model_path()
    vllm_ver = version("vllm")

    def _execute_cell(
        cell_id: str,
        *,
        observed_schedule: str,
        tp_ranks: tuple[int, ...],
        dp_ranks: tuple[int, ...] = (0,),
        nvlink_rate_bps: int = 800_000_000_000,
        rnic_rate_bps: int = 400_000_000_000,
    ) -> dict[str, Any]:
        cell_dir = run_dir / "vllm_cells" / cell_id
        cell_dir.mkdir(parents=True, exist_ok=True)
        steps_jsonl = cell_dir / "steps.jsonl"
        steps_jsonl.unlink(missing_ok=True)

        env_updates = {
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
            "VLLM_USE_V2_MODEL_RUNNER": "0",
            "SIMLLM_VLLM_WORKER_MODE": "skeleton",
            "SIMLLM_VLLM_MODE": "virtual",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": "",
        }
        prev_env = {k: os.environ.get(k) for k in env_updates}
        os.environ.update(env_updates)
        reset_configuration()
        sink: CommunicatorRuntimeStepSink | None = None
        try:
            sim_cfg = SimExecutorConfig(
                mode="virtual",
                step_records_path=str(steps_jsonl),
                observed_schedule=observed_schedule,
            )
            if observed_schedule == OBSERVED_SCHEDULE_COMMUNICATOR:
                sink = CommunicatorRuntimeStepSink(
                    runtime=CoarseDeviceRuntime(
                        CoarseDeviceProfile(
                            nvlink_rate_bps=nvlink_rate_bps,
                            rnic_rate_bps=rnic_rate_bps,
                        )
                    )
                )
                configure(config=sim_cfg, step_sink=sink)
            else:
                configure(config=sim_cfg)

            llm = LLM(
                model=str(model_path),
                worker_cls="simllm.adapters.vllm.SimWorker",
                enforce_eager=True,
                enable_prefix_caching=False,
                max_model_len=64,
                num_gpu_blocks_override=64,
                disable_log_stats=True,
            )
            worker = latest_worker()
            assert worker is not None
            runner = worker.model_runner
            assert isinstance(runner, SimModelRunner)

            observer = GroupCoordinatorObserver(worker.clock)
            tp_group = SimGroupCoordinator(
                group_name="tp",
                ranks=tp_ranks,
                rank=0,
                local_rank=0,
                clock=worker.clock,
                observer=observer,
                stack_config=NcclStackConfig(
                    channel_count=1,
                    chunk_bytes=max(1, 4_096 // len(tp_ranks)),
                    fifo_slots_per_channel=2,
                ),
            )
            dp_group = SimGroupCoordinator(
                group_name="dp",
                ranks=dp_ranks,
                rank=0,
                local_rank=0,
                clock=worker.clock,
                observer=observer,
                stack_config=NcclStackConfig(
                    channel_count=1,
                    chunk_bytes=INT32.itemsize,
                    fifo_slots_per_channel=2,
                ),
            )
            runner.bind_simulated_groups(tp_group=tp_group, dp_group=dp_group)

            outputs = llm.generate(
                [
                    {"prompt_token_ids": list(PROMPT_TOKENS_0)},
                    {"prompt_token_ids": list(PROMPT_TOKENS_1)},
                ],
                SamplingParams(max_tokens=MAX_NEW_TOKENS, ignore_eos=True),
                use_tqdm=False,
            )
            ordered_outputs = [
                {
                    "request_id": str(item.request_id),
                    "prompt_token_ids": list(item.prompt_token_ids or []),
                    "output_token_ids": list(item.outputs[0].token_ids),
                }
                for item in outputs
            ]
            step_latencies = [res.step_latency_ps for res in worker.step_results]
            scheduled_step_latencies = [
                res.step_latency_ps
                for rec, res in zip(
                    worker.step_records, worker.step_results, strict=True
                )
                if rec.scheduled
            ]
            completed_times = [res.completed_at_ps for res in worker.step_results]
            event_timestamps_match_records = True
            events_per_step = 2 if len(dp_ranks) > 1 else 1
            scheduled_idx = 0
            for rec in worker.step_records:
                if not rec.scheduled:
                    continue
                slice_events = runner.coordinator_events[
                    scheduled_idx * events_per_step : (scheduled_idx + 1)
                    * events_per_step
                ]
                scheduled_idx += 1
                if any(ev.timestamp_ps != rec.virtual_time_ps for ev in slice_events):
                    event_timestamps_match_records = False

            def _logical_rid(raw_rid: str) -> str:
                return raw_rid.split("-", 1)[0]

            ttft_by_req: dict[str, int] = {}
            tpot_num_by_req: dict[str, int] = {}
            tpot_den_by_req: dict[str, int] = {}
            wqe_counts: list[int] = []
            if sink is not None:
                for out in sink.outcomes:
                    if out.record.scheduled:
                        wqe_counts.append(len(out.runtime_report.wqes))
                    for m in out.step_result.request_metrics:
                        lrid = _logical_rid(m.request_id)
                        if m.ttft_ps is not None:
                            ttft_by_req[lrid] = m.ttft_ps
                        if m.tpot_ps is not None:
                            frac = Fraction(m.tpot_ps)
                            tpot_num_by_req[lrid] = frac.numerator
                            tpot_den_by_req[lrid] = frac.denominator
            else:
                # Off baseline: derive exact TTFT and TPOT from StepResult timestamps.
                scheduled_steps = [
                    (rec, res)
                    for rec, res in zip(
                        worker.step_records, worker.step_results, strict=True
                    )
                    if rec.scheduled
                ]
                first_at = scheduled_steps[0][1].completed_at_ps
                last_at = scheduled_steps[-1][1].completed_at_ps
                decode_intervals = len(scheduled_steps) - 1
                for req in scheduled_steps[0][0].scheduled:
                    lrid = _logical_rid(req.request_id)
                    ttft_by_req[lrid] = first_at
                    frac = Fraction(last_at - first_at, decode_intervals)
                    tpot_num_by_req[lrid] = frac.numerator
                    tpot_den_by_req[lrid] = frac.denominator

            raw_records_json = step_records_to_json(worker.step_records)
            logical_records_json = []
            for rec_obj in raw_records_json:
                cloned = dict(rec_obj)
                cloned["scheduled"] = [
                    {**item, "request_id": _logical_rid(str(item["request_id"]))}
                    for item in rec_obj.get("scheduled", [])
                ]
                cloned["finished_request_ids"] = [
                    _logical_rid(str(x))
                    for x in rec_obj.get("finished_request_ids", [])
                ]
                cloned["preempted_request_ids"] = [
                    _logical_rid(str(x))
                    for x in rec_obj.get("preempted_request_ids", [])
                ]
                if "sampled_request_ids" in cloned and isinstance(
                    cloned["sampled_request_ids"], list
                ):
                    cloned["sampled_request_ids"] = [
                        _logical_rid(str(x))
                        for x in cloned["sampled_request_ids"]
                    ]
                logical_records_json.append(cloned)

            return {
                "cell_id": cell_id,
                "observed_schedule": observed_schedule,
                "tp_ranks": list(tp_ranks),
                "dp_ranks": list(dp_ranks),
                "nvlink_rate_bps": nvlink_rate_bps,
                "rnic_rate_bps": rnic_rate_bps,
                "step_count": len(worker.step_records),
                "step_latencies_ps": step_latencies,
                "scheduled_step_latencies_ps": scheduled_step_latencies,
                "completed_at_ps": completed_times,
                "final_clock_ps": worker.clock.now_ps,
                "mirrored_call_names": list(worker.mirrored_call_names),
                "step_records_json": raw_records_json,
                "logical_step_records_json": logical_records_json,
                "coordinator_event_count": len(runner.coordinator_events),
                "event_timestamps_match_records": event_timestamps_match_records,
                "outputs": ordered_outputs,
                "ttft_by_req_ps": ttft_by_req,
                "tpot_num_by_req": tpot_num_by_req,
                "tpot_den_by_req": tpot_den_by_req,
                "wqe_counts_per_step": wqe_counts,
                "verified_outcomes": 0 if sink is None else len(sink.outcomes),
            }
        finally:
            reset_configuration()
            for k, v in prev_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    cells: dict[str, Any] = {}
    for width in (1, 2, 4, 8):
        ranks = tuple(range(width))
        cells[f"tp{width}_off"] = _execute_cell(
            f"tp{width}_off",
            observed_schedule=OBSERVED_SCHEDULE_OFF,
            tp_ranks=ranks,
        )
        cells[f"tp{width}_comm_800g"] = _execute_cell(
            f"tp{width}_comm_800g",
            observed_schedule=OBSERVED_SCHEDULE_COMMUNICATOR,
            tp_ranks=ranks,
            nvlink_rate_bps=800_000_000_000,
        )
        cells[f"tp{width}_comm_400g"] = _execute_cell(
            f"tp{width}_comm_400g",
            observed_schedule=OBSERVED_SCHEDULE_COMMUNICATOR,
            tp_ranks=ranks,
            nvlink_rate_bps=400_000_000_000,
        )

    # Repeat TP=4 800G for deterministic repeatability check (G6)
    cells["tp4_comm_800g_repeat"] = _execute_cell(
        "tp4_comm_800g_repeat",
        observed_schedule=OBSERVED_SCHEDULE_COMMUNICATOR,
        tp_ranks=(0, 1, 2, 3),
        nvlink_rate_bps=800_000_000_000,
    )

    # Combined DP=2, TP=4
    cells["dp2_tp4_off"] = _execute_cell(
        "dp2_tp4_off",
        observed_schedule=OBSERVED_SCHEDULE_OFF,
        tp_ranks=(0, 1, 2, 3),
        dp_ranks=(0, 4),
    )
    cells["dp2_tp4_comm_800g"] = _execute_cell(
        "dp2_tp4_comm_800g",
        observed_schedule=OBSERVED_SCHEDULE_COMMUNICATOR,
        tp_ranks=(0, 1, 2, 3),
        dp_ranks=(0, 4),
        nvlink_rate_bps=800_000_000_000,
    )

    # Cross-node DP=2 (ranks 0, 8) + intra-node TP=8 (ranks 0..7)
    for rnic_rate, tag in ((400_000_000_000, "400g"), (200_000_000_000, "200g")):
        cells[f"dp2_tp8_xnode_{tag}"] = _execute_cell(
            f"dp2_tp8_xnode_{tag}",
            observed_schedule=OBSERVED_SCHEDULE_COMMUNICATOR,
            tp_ranks=tuple(range(8)),
            dp_ranks=(0, 8),
            nvlink_rate_bps=800_000_000_000,
            rnic_rate_bps=rnic_rate,
        )

    payload = {
        "vllm_version": vllm_ver,
        "cells": cells,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _run_sglang_live_submode(out_path: Path, run_dir: Path) -> None:
    import sglang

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
    from simllm.adapters.sglang.communicator import coordinator_event_to_json
    from simllm.adapters.sglang.pump import _cleanup_sglang_distributed
    from simllm.backends import CommunicatorRuntimeStepSink
    from simllm.core import (
        CoarseDeviceProfile,
        CoarseDeviceRuntime,
        step_records_to_json,
    )

    model_path = _resolve_model_path()
    install()

    def _execute_sglang_cell(
        cell_id: str,
        *,
        communicator_tp_size: int | None,
        project_communicator: bool,
        nvlink_rate_bps: int = 800_000_000_000,
    ) -> dict[str, Any]:
        cell_dir = run_dir / "sglang_cells" / cell_id
        cell_dir.mkdir(parents=True, exist_ok=True)
        steps_path = cell_dir / "steps.jsonl"
        events_path = cell_dir / "events.jsonl"
        steps_path.unlink(missing_ok=True)
        events_path.unlink(missing_ok=True)

        reset_configuration()
        sink: CommunicatorRuntimeStepSink | None = None
        try:
            cfg = SimWorkerConfig(
                mode="virtual",
                gpu="b100",
                token_id=512,
                step_records_path=str(steps_path),
                communicator_tp_size=communicator_tp_size,
                communicator_events_path=(
                    str(events_path) if communicator_tp_size is not None else None
                ),
                project_communicator=project_communicator,
            )
            if project_communicator:
                sink = CommunicatorRuntimeStepSink(
                    runtime=CoarseDeviceRuntime(
                        CoarseDeviceProfile(nvlink_rate_bps=nvlink_rate_bps)
                    )
                )
                configure(config=cfg, step_sink=sink)
            else:
                configure(config=cfg)

            scheduler = build_in_process_scheduler(
                model_path=str(model_path),
                device="cpu",
                dtype="float32",
                tp_size=1,
                page_size=1,
                context_length=64,
                max_total_tokens=128,
                max_prefill_tokens=128,
                max_running_requests=8,
                chunked_prefill_size=-1,
                enable_mixed_chunk=False,
                random_seed=0,
            )
            worker = latest_worker()
            assert worker is not None

            pump = SglangSchedulerPump(scheduler)
            req0 = tokenized_generate_request(
                request_id="sgl-req-0",
                input_token_ids=PROMPT_TOKENS_0,
                max_new_tokens=MAX_NEW_TOKENS,
            )
            req1 = tokenized_generate_request(
                request_id="sgl-req-1",
                input_token_ids=PROMPT_TOKENS_1,
                max_new_tokens=MAX_NEW_TOKENS,
            )
            pump.submit([req0, req1])

            completions: list[dict[str, Any]] = []
            for _ in range(16):
                outcome = pump.step()
                for comp in outcome.completions:
                    completions.append(
                        {
                            "request_id": comp.request_id,
                            "finish_reason": comp.finish_reason,
                            "output_token_count": comp.output_token_count,
                        }
                    )
                if len(completions) == 2:
                    break
            assert len(completions) == 2, f"expected 2 completions, got {completions}"
            tokens_by_req = {
                rid: list(pump.output_token_ids(rid))
                for rid in ("sgl-req-0", "sgl-req-1")
            }

            event_timestamps_match_records = True
            if communicator_tp_size is not None:
                assert len(worker.coordinator_events) == len(worker.step_records)
                for ev, rec in zip(
                    worker.coordinator_events, worker.step_records, strict=True
                ):
                    if ev.timestamp_ps != rec.virtual_time_ps:
                        event_timestamps_match_records = False

            ttft_by_req: dict[str, int] = {}
            tpot_num_by_req: dict[str, int] = {}
            tpot_den_by_req: dict[str, int] = {}
            if sink is not None:
                for out in sink.outcomes:
                    for m in out.step_result.request_metrics:
                        if m.ttft_ps is not None:
                            ttft_by_req[m.request_id] = m.ttft_ps
                        if m.tpot_ps is not None:
                            frac = Fraction(m.tpot_ps)
                            tpot_num_by_req[m.request_id] = frac.numerator
                            tpot_den_by_req[m.request_id] = frac.denominator
            else:
                first_at = worker.step_results[0].completed_at_ps
                last_at = worker.step_results[-1].completed_at_ps
                decode_intervals = len(worker.step_results) - 1
                for req in worker.step_records[0].scheduled:
                    ttft_by_req[req.request_id] = first_at
                    frac = Fraction(last_at - first_at, decode_intervals)
                    tpot_num_by_req[req.request_id] = frac.numerator
                    tpot_den_by_req[req.request_id] = frac.denominator

            return {
                "cell_id": cell_id,
                "communicator_tp_size": communicator_tp_size,
                "project_communicator": project_communicator,
                "nvlink_rate_bps": nvlink_rate_bps,
                "step_count": len(worker.step_records),
                "step_latencies_ps": [r.step_latency_ps for r in worker.step_results],
                "completed_at_ps": [r.completed_at_ps for r in worker.step_results],
                "final_clock_ps": worker.clock.now_ps,
                "step_records_json": step_records_to_json(worker.step_records),
                "steps_jsonl_sha256": _sha256_file(steps_path),
                "coordinator_events_json": [
                    coordinator_event_to_json(ev) for ev in worker.coordinator_events
                ],
                "event_timestamps_match_records": event_timestamps_match_records,
                "completions": completions,
                "tokens_by_req": tokens_by_req,
                "ttft_by_req_ps": ttft_by_req,
                "tpot_num_by_req": tpot_num_by_req,
                "tpot_den_by_req": tpot_den_by_req,
                "verified_outcomes": 0 if sink is None else len(sink.outcomes),
            }
        finally:
            _cleanup_sglang_distributed()
            reset_configuration()

    # Refusal C2 on real in-process SGLang SimTpModelWorker construction
    c2_refusal: dict[str, Any] = {"passed": False}
    reset_configuration()
    try:
        configure(
            config=SimWorkerConfig(
                communicator_tp_size=4,
                project_communicator=True,
            ),
            step_sink=lambda rec: None,
        )
        try:
            build_in_process_scheduler(
                model_path=str(model_path),
                device="cpu",
                dtype="float32",
                tp_size=1,
                context_length=64,
                max_total_tokens=128,
                max_running_requests=4,
            )
        except TypeError as exc:
            c2_refusal = {
                "passed": True,
                "exception": type(exc).__name__,
                "message": str(exc),
            }
    finally:
        _cleanup_sglang_distributed()
        reset_configuration()

    cells: dict[str, Any] = {}
    cells["comm_unset_off"] = _execute_sglang_cell(
        "comm_unset_off",
        communicator_tp_size=None,
        project_communicator=False,
    )
    for width in (1, 2, 4, 8):
        cells[f"tp{width}_off"] = _execute_sglang_cell(
            f"tp{width}_off",
            communicator_tp_size=width,
            project_communicator=False,
        )
        cells[f"tp{width}_proj_800g"] = _execute_sglang_cell(
            f"tp{width}_proj_800g",
            communicator_tp_size=width,
            project_communicator=True,
            nvlink_rate_bps=800_000_000_000,
        )
        cells[f"tp{width}_proj_400g"] = _execute_sglang_cell(
            f"tp{width}_proj_400g",
            communicator_tp_size=width,
            project_communicator=True,
            nvlink_rate_bps=400_000_000_000,
        )
    cells["tp4_proj_800g_repeat"] = _execute_sglang_cell(
        "tp4_proj_800g_repeat",
        communicator_tp_size=4,
        project_communicator=True,
        nvlink_rate_bps=800_000_000_000,
    )

    payload = {
        "sglang_version": getattr(sglang, "__version__", "unknown"),
        "c2_refusal": c2_refusal,
        "cells": cells,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _score_full_study(
    run_dir: Path,
    *,
    vllm_python: str,
    sglang_python: str,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    expectations = json.loads(EXPECTATIONS_JSON_PATH.read_text())

    vllm_json_path = run_dir / "vllm_live.json"
    sglang_json_path = run_dir / "sglang_live.json"

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPOSITORY_ROOT)

    subprocess.run(
        [
            vllm_python,
            str(Path(__file__).resolve()),
            "--submode",
            "vllm-live",
            "--run-dir",
            str(run_dir),
            "--out",
            str(vllm_json_path),
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            sglang_python,
            str(Path(__file__).resolve()),
            "--submode",
            "sglang-live",
            "--run-dir",
            str(run_dir),
            "--out",
            str(sglang_json_path),
        ],
        check=True,
        env=env,
    )

    op_suite = _run_operator_and_refusal_suite()
    op_suite_repeat = _run_operator_and_refusal_suite()
    vllm_obs = json.loads(vllm_json_path.read_text())
    sglang_obs = json.loads(sglang_json_path.read_text())

    raw_observation = {
        "schema": "simllm-communicator-runtime-projection-raw-v1",
        "freeze_commit": FREEZE_COMMIT,
        "operator_suite": op_suite,
        "vllm_live": vllm_obs,
        "sglang_live": sglang_obs,
    }
    raw_obs_path = run_dir / "raw_observation.json"
    raw_obs_path.write_text(json.dumps(raw_observation, indent=2, sort_keys=True) + "\n")

    # Fatal guards G1..G6
    exp_json_sha = _sha256_file(EXPECTATIONS_JSON_PATH)
    exp_md_sha = _sha256_file(EXPECTATIONS_MD_PATH)
    as_of = expectations["as_of_commit"]
    source_audit_matches = {
        rel: (
            _git_blob_sha256(as_of, rel) == expected
            and _git_blob_sha256(FREEZE_COMMIT, rel) == expected
        )
        for rel, expected in expectations["source_audit_sha256"].items()
    }
    untouched_communicators = (
        _sha256_file(REPOSITORY_ROOT / "simllm/adapters/vllm/communicator.py")
        == expectations["source_audit_sha256"]["simllm/adapters/vllm/communicator.py"]
        and _sha256_file(REPOSITORY_ROOT / "simllm/adapters/sglang/communicator.py")
        == expectations["source_audit_sha256"][
            "simllm/adapters/sglang/communicator.py"
        ]
    )
    g1_pass = (
        exp_json_sha == FROZEN_EXPECTATIONS_JSON_SHA256
        and exp_md_sha == FROZEN_EXPECTATIONS_MD_SHA256
        and all(source_audit_matches.values())
        and untouched_communicators
    )

    baseline_matches = {
        rel: _sha256_file(REPOSITORY_ROOT / rel) == expected
        for rel, expected in expectations["baseline_sha256"].items()
    }
    g2_pass = all(baseline_matches.values())

    v_cells = vllm_obs["cells"]
    s_cells = sglang_obs["cells"]
    g3_pass = (
        bool(op_suite["zero_coordinator_clock_mutations"])
        and all(c["event_timestamps_match_records"] for c in v_cells.values())
        and all(c["event_timestamps_match_records"] for c in s_cells.values())
    )

    total_verified_steps = (
        int(op_suite["verified_projection_steps"])
        + sum(int(c["verified_outcomes"]) for c in v_cells.values())
        + sum(int(c["verified_outcomes"]) for c in s_cells.values())
    )
    g4_pass = (
        int(op_suite["verified_projection_steps"]) == 29
        and all(
            c["verified_outcomes"] == c["step_count"] and c["step_count"] >= 4
            for c in v_cells.values()
            if c["observed_schedule"] == "communicator"
        )
        and all(
            c["verified_outcomes"] == c["step_count"] and c["step_count"] == 4
            for c in s_cells.values()
            if c["project_communicator"]
        )
    )

    vllm_ref_outputs = v_cells["tp1_off"]["outputs"]
    vllm_tokens_conserved = all(
        c["outputs"] == vllm_ref_outputs
        and all(len(o["output_token_ids"]) == MAX_NEW_TOKENS for o in c["outputs"])
        for c in v_cells.values()
    )
    sgl_ref_completions = s_cells["comm_unset_off"]["completions"]
    sgl_ref_tokens = s_cells["comm_unset_off"]["tokens_by_req"]
    sgl_tokens_conserved = all(
        c["completions"] == sgl_ref_completions
        and c["tokens_by_req"] == sgl_ref_tokens
        for c in s_cells.values()
    )
    g5_pass = vllm_tokens_conserved and sgl_tokens_conserved

    g6_pass = (
        bool(op_suite["zero_python_random_draws"])
        and op_suite["operator_rows_800g_4096b_ps"]
        == op_suite_repeat["operator_rows_800g_4096b_ps"]
        and v_cells["tp4_comm_800g"]["step_latencies_ps"]
        == v_cells["tp4_comm_800g_repeat"]["step_latencies_ps"]
        and v_cells["tp4_comm_800g"]["ttft_by_req_ps"]
        == v_cells["tp4_comm_800g_repeat"]["ttft_by_req_ps"]
        and s_cells["tp4_proj_800g"]["step_latencies_ps"]
        == s_cells["tp4_proj_800g_repeat"]["step_latencies_ps"]
        and s_cells["tp4_proj_800g"]["ttft_by_req_ps"]
        == s_cells["tp4_proj_800g_repeat"]["ttft_by_req_ps"]
    )

    fatal_guards = {
        "G1_source_audit_and_expectations_freeze_digests": g1_pass,
        "G2_predecessor_artifact_and_sglang_fixture_sha256_preservation": g2_pass,
        "G3_single_runtime_authority_zero_coordinator_clock_mutation": g3_pass,
        "G4_completion_event_projection_authority_verified_every_step": g4_pass,
        "G5_live_vllm_and_live_sglang_token_and_completion_order_conservation": g5_pass,
        "G6_zero_random_draws_and_deterministic_repeatability": g6_pass,
    }

    # Prospective relations R1..R6
    expected_op_forms = {
        k: v
        for k, v in expectations["operator_closed_forms_800gbps_4096b_ps"].items()
        if k != "zero_payload_any_op"
    }
    r1_pass = (
        op_suite["operator_rows_800g_4096b_ps"] == expected_op_forms
        and all(v == 0 for v in op_suite["zero_payload_rows_ps"].values())
    )

    def _cell_tpot(cell: dict[str, Any], req_id: str) -> Fraction:
        return Fraction(
            int(cell["tpot_num_by_req"][req_id]),
            int(cell["tpot_den_by_req"][req_id]),
        )

    expected_ar_800g = {1: 0, 2: 40_960, 4: 61_440, 8: 71_680}
    r2_checks: list[bool] = []
    for width, delta_ps in expected_ar_800g.items():
        off_c = v_cells[f"tp{width}_off"]
        on_c = v_cells[f"tp{width}_comm_800g"]
        r2_checks.append(off_c["scheduled_step_latencies_ps"] == [0, 0, 0, 0])
        r2_checks.append(on_c["scheduled_step_latencies_ps"] == [delta_ps] * 4)
        for rid in off_c["ttft_by_req_ps"]:
            r2_checks.append(
                on_c["ttft_by_req_ps"][rid] - off_c["ttft_by_req_ps"][rid] == delta_ps
            )
            r2_checks.append(
                _cell_tpot(on_c, rid) - _cell_tpot(off_c, rid)
                == Fraction(delta_ps, 1)
            )
    dp_tp_off = v_cells["dp2_tp4_off"]
    dp_tp_on = v_cells["dp2_tp4_comm_800g"]
    r2_checks.append(dp_tp_on["scheduled_step_latencies_ps"] == [61_760] * 4)
    for rid in dp_tp_off["ttft_by_req_ps"]:
        r2_checks.append(
            dp_tp_on["ttft_by_req_ps"][rid] - dp_tp_off["ttft_by_req_ps"][rid] == 61_760
        )
        r2_checks.append(
            _cell_tpot(dp_tp_on, rid) - _cell_tpot(dp_tp_off, rid)
            == Fraction(61_760, 1)
        )
    r2_pass = all(r2_checks)

    x400 = v_cells["dp2_tp8_xnode_400g"]
    x200 = v_cells["dp2_tp8_xnode_200g"]
    r3_pass = (
        x400["scheduled_step_latencies_ps"] == [72_320] * 4
        and x200["scheduled_step_latencies_ps"] == [72_960] * 4
        and x400["wqe_counts_per_step"] == [4, 4, 4, 4]
        and x200["wqe_counts_per_step"] == [4, 4, 4, 4]
        and (72_960 - 71_680) == 2 * (72_320 - 71_680)
        and all(v == 72_320 for v in x400["ttft_by_req_ps"].values())
        and all(v == 72_960 for v in x200["ttft_by_req_ps"].values())
    )

    r4_checks: list[bool] = []
    for width, delta_ps in expected_ar_800g.items():
        off_s = s_cells[f"tp{width}_off"]
        on_s = s_cells[f"tp{width}_proj_800g"]
        step_diffs = [
            b - a
            for a, b in zip(
                off_s["step_latencies_ps"], on_s["step_latencies_ps"], strict=True
            )
        ]
        r4_checks.append(step_diffs == [delta_ps] * 4)
        for rid in ("sgl-req-0", "sgl-req-1"):
            r4_checks.append(
                on_s["ttft_by_req_ps"][rid] - off_s["ttft_by_req_ps"][rid] == delta_ps
            )
            r4_checks.append(
                _cell_tpot(on_s, rid) - _cell_tpot(off_s, rid)
                == Fraction(delta_ps, 1)
            )
    r4_pass = all(r4_checks)

    r5_checks: list[bool] = []
    for width in (2, 4, 8):
        v_off = v_cells[f"tp{width}_off"]
        v_800 = v_cells[f"tp{width}_comm_800g"]
        v_400 = v_cells[f"tp{width}_comm_400g"]
        for rid in v_off["ttft_by_req_ps"]:
            d800_ttft = v_800["ttft_by_req_ps"][rid] - v_off["ttft_by_req_ps"][rid]
            d400_ttft = v_400["ttft_by_req_ps"][rid] - v_off["ttft_by_req_ps"][rid]
            r5_checks.append(d400_ttft == 2 * d800_ttft and d800_ttft > 0)
            d800_tpot = _cell_tpot(v_800, rid) - _cell_tpot(v_off, rid)
            d400_tpot = _cell_tpot(v_400, rid) - _cell_tpot(v_off, rid)
            r5_checks.append(d400_tpot == 2 * d800_tpot and d800_tpot > 0)

        s_off = s_cells[f"tp{width}_off"]
        s_800 = s_cells[f"tp{width}_proj_800g"]
        s_400 = s_cells[f"tp{width}_proj_400g"]
        for rid in ("sgl-req-0", "sgl-req-1"):
            sd800_ttft = s_800["ttft_by_req_ps"][rid] - s_off["ttft_by_req_ps"][rid]
            sd400_ttft = s_400["ttft_by_req_ps"][rid] - s_off["ttft_by_req_ps"][rid]
            r5_checks.append(sd400_ttft == 2 * sd800_ttft and sd800_ttft > 0)
            sd800_tpot = _cell_tpot(s_800, rid) - _cell_tpot(s_off, rid)
            sd400_tpot = _cell_tpot(s_400, rid) - _cell_tpot(s_off, rid)
            r5_checks.append(sd400_tpot == 2 * sd800_tpot and sd800_tpot > 0)
    r5_pass = all(r5_checks)

    r6_pass = (
        all(
            v_cells[f"tp{w}_off"]["logical_step_records_json"]
            == v_cells["tp1_off"]["logical_step_records_json"]
            and v_cells[f"tp{w}_off"]["mirrored_call_names"]
            == v_cells[f"tp{w}_comm_800g"]["mirrored_call_names"]
            and v_cells[f"tp{w}_off"]["final_clock_ps"] == 0
            for w in (1, 2, 4, 8)
        )
        and all(
            s_cells[f"tp{w}_off"]["steps_jsonl_sha256"]
            == s_cells["comm_unset_off"]["steps_jsonl_sha256"]
            and s_cells[f"tp{w}_off"]["step_latencies_ps"]
            == s_cells["comm_unset_off"]["step_latencies_ps"]
            and s_cells[f"tp{w}_off"]["final_clock_ps"]
            == s_cells["comm_unset_off"]["final_clock_ps"]
            for w in (1, 2, 4, 8)
        )
        and g2_pass
    )

    prospective_relations = {
        "R1_five_communicator_operations_and_sglang_output_list_match_collective_plan_closed_forms_at_0_ps": r1_pass,
        "R2_vllm_skeleton_tp_and_dp_coordinators_shift_ttft_and_tpot_by_exact_positive_signed_step_deltas": r2_pass,
        "R3_vllm_cross_node_dp_plus_intra_node_tp_emits_wqe_projections_and_scales_fabric_leg_2x_on_rate_halving": r3_pass,
        "R4_live_sglang_scheduler_communicator_projection_shifts_ttft_and_tpot_by_exact_tp_allreduce_service_ps": r4_pass,
        "R5_rate_halving_doubles_projected_communicator_ttft_and_tpot_deltas_across_both_frontends": r5_pass,
        "R6_disabled_projection_preserves_vllm13_and_sglang_records_timestamps_tokens_completion_order_and_fixtures": r6_pass,
    }

    all_refusals = dict(op_suite["refusals"])
    all_refusals["C2_sglang_project_communicator_without_observation_step_sink_rejected"] = (
        sglang_obs["c2_refusal"]
    )
    refusal_controls = {
        name: bool(all_refusals.get(name, {}).get("passed", False))
        for name in expectations["refusal_controls"]
    }

    all_passed = (
        all(fatal_guards.values())
        and all(prospective_relations.values())
        and all(refusal_controls.values())
    )

    results = {
        "schema": "simllm-communicator-runtime-projection-results-v1",
        "task_ids": ["VLLM-19", "SGL-13"],
        "status": "PASS" if all_passed else "FAIL",
        "calibration_claim": False,
        "freeze_commit": FREEZE_COMMIT,
        "expectations_json_sha256": exp_json_sha,
        "expectations_md_sha256": exp_md_sha,
        "raw_observation_sha256": _sha256_file(raw_obs_path),
        "versions": {
            "vllm": vllm_obs["vllm_version"],
            "sglang": sglang_obs["sglang_version"],
        },
        "fatal_guards": fatal_guards,
        "prospective_relations": prospective_relations,
        "refusal_controls": refusal_controls,
        "summary": {
            "total_verified_projection_steps": total_verified_steps,
            "operator_rows_800g_4096b_ps": op_suite["operator_rows_800g_4096b_ps"],
            "vllm_tp_step_deltas_800g_ps": {
                str(w): v_cells[f"tp{w}_comm_800g"][
                    "scheduled_step_latencies_ps"
                ][0]
                for w in (1, 2, 4, 8)
            },
            "vllm_dp2_tp4_step_800g_ps": v_cells["dp2_tp4_comm_800g"][
                "scheduled_step_latencies_ps"
            ][0],
            "vllm_dp2_tp8_cross_node_step_ps": {
                "400000000000": v_cells["dp2_tp8_xnode_400g"][
                    "scheduled_step_latencies_ps"
                ][0],
                "200000000000": v_cells["dp2_tp8_xnode_200g"][
                    "scheduled_step_latencies_ps"
                ][0],
            },
            "sglang_baseline_step_latencies_ps": s_cells["comm_unset_off"][
                "step_latencies_ps"
            ],
            "sglang_tp_step_deltas_800g_ps": {
                str(w): (
                    s_cells[f"tp{w}_proj_800g"]["step_latencies_ps"][0]
                    - s_cells[f"tp{w}_off"]["step_latencies_ps"][0]
                )
                for w in (1, 2, 4, 8)
            },
        },
    }
    results_path = run_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--submode",
        choices=("full", "vllm-live", "sglang-live"),
        default="full",
    )
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--vllm-python",
        default=os.environ.get("SIMLLM_VLLM_PYTHON", sys.executable),
    )
    parser.add_argument(
        "--sglang-python",
        default=os.environ.get("SIMLLM_SGLANG_PYTHON", sys.executable),
    )
    args = parser.parse_args()

    if args.run_dir is None:
        data_root = path_from_env("SIMLLM_DATA_ROOT")
        if data_root is None:
            parser.error("--run-dir is required when SIMLLM_DATA_ROOT is unset")
        args.run_dir = data_root / "communicator_runtime_projection_v1" / "run1"

    if args.submode == "vllm-live":
        if args.out is None:
            parser.error("--out is required for --submode vllm-live")
        _run_vllm_live_submode(args.out, args.run_dir)
        return
    if args.submode == "sglang-live":
        if args.out is None:
            parser.error("--out is required for --submode sglang-live")
        _run_sglang_live_submode(args.out, args.run_dir)
        return

    results = _score_full_study(
        args.run_dir,
        vllm_python=args.vllm_python,
        sglang_python=args.sglang_python,
    )
    print(f"STUDY_STATUS={results['status']}")
    print(
        "FATAL_GUARDS="
        + f"{sum(results['fatal_guards'].values())}/{len(results['fatal_guards'])}"
    )
    print(
        "PROSPECTIVE_RELATIONS="
        + f"{sum(results['prospective_relations'].values())}/"
        + f"{len(results['prospective_relations'])}"
    )
    print(
        "REFUSAL_CONTROLS="
        + f"{sum(results['refusal_controls'].values())}/"
        + f"{len(results['refusal_controls'])}"
    )
    if results["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
