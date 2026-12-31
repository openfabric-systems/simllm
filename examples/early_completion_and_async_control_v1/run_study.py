"""Pre-registered CORE-29 and CORE-30 study runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from simllm.backends import (
    ComposedRnicDmaObservations,
    ComposedRnicSession,
    FlowSession,
    FlowSessionConfig,
    HtsimRequestMetricReducer,
    HtsimStepSink,
    HtsimStepSinkConfig,
    find_htsim_rnic,
)
from simllm.backends.composed_rnic import TIER_A_DMA_OBSERVATION_SCHEMA
from simllm.backends.cosim_htsim import (
    HtsimCosimBackend,
    HtsimCosimSessionConfig,
)
from simllm.compute import GPU_ENVELOPES, HostInitiationModel, ModelDims, RooflineProvider
from simllm.core import (
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CollectiveWork,
    CompletionReducer,
    ComputeWork,
    ControlMode,
    ControlWork,
    ExecutionGraph,
    ExecutionOperation,
    OperationCorrelation,
    RequestBookkeeper,
    RequestPhase,
    RnicAuthorityMode,
    ScheduledRequest,
    StepRecord,
    VirtualClock,
    check_bookkeeping_projection,
    check_completion_event_projection,
)
from simllm.core.execution_io import validate_execution_graph
from simllm.traffic import (
    ExecutionGoalArtifact,
    project_execution_graph_goal,
    render_serial_execution_graph_goal,
    verify_execution_goal_projection,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_JSON = STUDY_DIR / "expectations.json"
EXPECTATIONS_MD = STUDY_DIR / "expectations.md"
RESULT_SCHEMA = "simllm-early-completion-and-async-control-results-v1"


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _git_cmd(*args: str, cwd: Path = REPO_ROOT) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _expect_raise(
    exc_type: type[BaseException],
    substr: str,
    fn: Any,
) -> bool:
    try:
        fn()
    except exc_type as exc:
        return substr.lower() in str(exc).lower()
    return False


def _study_dims() -> ModelDims:
    return ModelDims(
        num_layers=2,
        hidden_size=256,
        intermediate_size=1024,
        num_heads=4,
        num_kv_heads=4,
        head_size=64,
        vocab_size=1024,
        dtype_bytes=2,
    )


def _flow_cfg(frozen: dict[str, Any], rate_bps: int) -> FlowSessionConfig:
    backend = frozen["backend"]
    return FlowSessionConfig(
        profile=str(backend["profile"]),
        node_count=8,
        link_rate_bps=rate_bps,
        effective_hardware_sha256=str(backend["effective_hardware_sha256"]),
        policy_context_token=int(backend["policy_context_token"]),
        seed=int(backend["seed"]),
        simulation_budget_ps=int(backend["simulation_budget_ps"]),
    )


def _build_early_graph(
    *,
    exec_id: str,
    step_index: int = 0,
    released_at_ps: int = 0,
    request_id: str = "req-0",
    fg_compute_ps: int = 12_000_000,
    fg_ring_bytes: int = 8_192,
    bg_stages: tuple[tuple[str, int], ...] = (
        ("ring", 16_384),
        ("compute", 5_000_000),
    ),
    completion_ids: tuple[str, ...] = ("fg_ring",),
) -> ExecutionGraph:
    corr = OperationCorrelation(
        request_ids=(request_id,), batch_id=exec_id, layer=0
    )
    ops: list[ExecutionOperation] = [
        ExecutionOperation(
            "fg_compute_r0",
            0,
            "cuda:0:compute",
            ComputeWork("fg_c0", nominal_duration_ps=fg_compute_ps),
            correlation=corr,
        ),
        ExecutionOperation(
            "fg_compute_r4",
            4,
            "cuda:4:compute",
            ComputeWork("fg_c4", nominal_duration_ps=fg_compute_ps),
            correlation=corr,
        ),
        ExecutionOperation(
            "fg_ring",
            0,
            "cuda:0:nccl",
            CollectiveWork(
                "all-reduce",
                (0, 4),
                fg_ring_bytes,
                "ring",
                channel_hint="attention",
            ),
            depends_on=("fg_compute_r0", "fg_compute_r4"),
            correlation=corr,
        ),
    ]
    prev_id = "fg_ring"
    for idx, (kind, val) in enumerate(bg_stages):
        if kind == "ring":
            op_id = "bg_kv_flush" if idx == 0 else f"bg_ring_{idx}"
            ops.append(
                ExecutionOperation(
                    op_id,
                    0,
                    f"cuda:0:nccl:bg-{idx}",
                    CollectiveWork(
                        "all-reduce",
                        (0, 4),
                        val,
                        "ring",
                        channel_hint="mlp" if idx == 0 else f"bg-{idx}",
                    ),
                    depends_on=(prev_id,),
                    correlation=corr,
                )
            )
            prev_id = op_id
        else:
            op_id = "bg_audit_r0" if idx == 1 else f"bg_compute_{idx}"
            ops.append(
                ExecutionOperation(
                    op_id,
                    0,
                    f"cuda:0:compute:bg-{idx}",
                    ComputeWork(op_id, nominal_duration_ps=val),
                    depends_on=(prev_id,),
                    correlation=corr,
                )
            )
            prev_id = op_id
    return ExecutionGraph(
        execution_id=exec_id,
        step_index=step_index,
        released_at_ps=released_at_ps,
        operations=tuple(ops),
        completion_operation_ids=completion_ids,
    )


def _structural_dma_cell(
    payload_bytes: int = 4_096,
    rate_gbps: int = 400,
) -> Any:
    admit_ps = 80_811
    wire_ps = payload_bytes * 8 * 1_000 // rate_gbps
    cqe_ps = 2_223
    terminal_ps = admit_ps + wire_ps
    completed_ps = terminal_ps + cqe_ps
    doc = {
        "schema": TIER_A_DMA_OBSERVATION_SCHEMA,
        "factory": "htsim",
        "network_abi_version": 1,
        "single_wqe": [
            {
                "cell_family": "dma",
                "payload_bytes": payload_bytes,
                "link_rate_gbps": rate_gbps,
                "doorbell_service_ps": 0,
                "authority": {
                    "mode": "structural",
                    "native_session_constructed": 1,
                    "native_posts": 1,
                    "legacy_ledger_constructed": 0,
                    "legacy_posts": 0,
                    "legacy_mutations": 0,
                },
                "device": {
                    "counters": {
                        "posted_wqes": 1,
                        "network_accepted": 1,
                        "network_delivered": 1,
                        "network_dropped": 0,
                    },
                    "has_pending_physical_work": False,
                    "occupied_sq_entries": 0,
                    "completion_queue_depth": 0,
                    "unpublished_wqes": 0,
                    "fatal": False,
                },
                "dma_evidence": {
                    "arm": "gpu_direct",
                    "lane_count": 16,
                    "host_endpoint_id": 4000,
                    "nic_endpoint_id": 4001,
                    "gpu_endpoint_id": 4002,
                    "payload_completer_endpoint_id": 4002,
                    "payload_completer_kind": "gpu",
                    "staging_transfers": 0,
                    "staging_completed_ps": 0,
                    "staging_link_bytes": 0,
                    "pcie_transactions": 10,
                    "gpu_completer_useful_bytes": payload_bytes,
                    "gpu_requester_useful_bytes": 0,
                    "nic_requester_useful_bytes": payload_bytes + 472,
                    "host_completer_useful_bytes": 472,
                    "attributed_requester_transactions": 8,
                    "attributed_completer_transactions": 8,
                },
                "port": {
                    "issued": [
                        {
                            "token": 1,
                            "wqe_id": 1,
                            "accepted_at_ps": admit_ps,
                            "port_tx_at_ps": admit_ps,
                            "payload_bytes": payload_bytes,
                        }
                    ],
                    "terminals": [
                        {
                            "token": 1,
                            "wqe_id": 1,
                            "kind": "delivered",
                            "at_ps": terminal_ps,
                        }
                    ],
                    "live_tokens": [],
                },
                "wqes": [
                    {
                        "ordinal": 0,
                        "wqe_id": 1,
                        "eligible_at_ps": admit_ps,
                        "network_accepted_at_ps": admit_ps,
                        "port_tx_at_ps": admit_ps,
                        "terminal_kind": "delivered",
                        "terminal_at_ps": terminal_ps,
                        "cqe_status": "success",
                        "cqe_visible_at_ps": completed_ps,
                        "polled_at_ps": completed_ps,
                    }
                ],
                "cqe_order": [1],
                "jct_ps": completed_ps,
            }
        ],
        "fifo": [],
    }
    return ComposedRnicDmaObservations.from_json(doc).single_wqe[
        ("gpu_direct", payload_bytes, 16, rate_gbps)
    ]


def run_campaign(output_dir: Path, rnic_bin: Path, txt2bin: Path) -> dict[str, Any]:
    started_wall = time.monotonic()
    if output_dir.exists():
        raise SystemExit(f"output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    os.environ["SIMLLM_HTSIM_RNIC"] = str(rnic_bin)
    os.environ["SIMLLM_TXT2BIN"] = str(txt2bin)

    frozen = json.loads(EXPECTATIONS_JSON.read_text(encoding="utf-8"))
    guards = {
        "projection_verified_count": 0,
        "projection_failures": 0,
        "runtime_conservation_count": 0,
        "runtime_conservation_failures": 0,
        "transactional_refusal_ok": True,
    }

    # --- G1: Pre-registration lineage and hashes ---
    rel_json = "examples/early_completion_and_async_control_v1/expectations.json"
    rel_md = "examples/early_completion_and_async_control_v1/expectations.md"
    rel_attr = "examples/early_completion_and_async_control_v1/.gitattributes"
    commits = _git_cmd("log", "--reverse", "--format=%H", "--", rel_json).splitlines()
    freeze_commit = commits[-1] if commits else ""
    allowed_freeze_files = {rel_json, rel_md, rel_attr}
    all_freeze_commits_pure = bool(commits) and all(
        set(
            _git_cmd(
                "diff-tree", "--no-commit-id", "--name-only", "-r", c
            ).splitlines()
        ).issubset(allowed_freeze_files)
        for c in commits
    )
    head_commit = _git_cmd("rev-parse", "HEAD")
    is_ancestor = (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", freeze_commit, "HEAD"],
            cwd=REPO_ROOT,
            check=False,
        ).returncode
        == 0
        if freeze_commit
        else False
    )
    freeze_files = (
        set(
            _git_cmd(
                "diff-tree", "--no-commit-id", "--name-only", "-r", freeze_commit
            ).splitlines()
        )
        if freeze_commit
        else set()
    )
    json_sha_disk = _sha256_file(EXPECTATIONS_JSON)
    md_sha_disk = _sha256_file(EXPECTATIONS_MD)
    json_sha_git = (
        _sha256_bytes(
            subprocess.run(
                ["git", "cat-file", "-p", f"{freeze_commit}:{rel_json}"],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
            ).stdout
        )
        if freeze_commit
        else ""
    )
    md_sha_git = (
        _sha256_bytes(
            subprocess.run(
                ["git", "cat-file", "-p", f"{freeze_commit}:{rel_md}"],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
            ).stdout
        )
        if freeze_commit
        else ""
    )
    g1_ok = (
        bool(freeze_commit)
        and freeze_commit != head_commit
        and is_ancestor
        and all_freeze_commits_pure
        and freeze_files.issubset(allowed_freeze_files)
        and json_sha_disk == json_sha_git
        and md_sha_disk == md_sha_git
    )

    # --- G2 (part 1) & G3: Tracked digests and pinned native tool identity ---
    dep_mismatches = {
        rel: (exp, _sha256_file(REPO_ROOT / rel))
        for rel, exp in frozen["input_dependencies_sha256"].items()
        if _sha256_file(REPO_ROOT / rel) != exp
    }
    htsim_git = REPO_ROOT / "third_party/htsim/.git"
    htsim_commit = (
        _git_cmd("rev-parse", "HEAD", cwd=REPO_ROOT / "third_party/htsim")
        if htsim_git.exists()
        else _git_cmd("ls-tree", "HEAD", "third_party/htsim").split()[2]
    )
    with FlowSession(
        _flow_cfg(frozen, 400_000_000_000),
        (str(rnic_bin), "--flow-session"),
        session_id="g3-core29-30-handshake",
        time_origin_ps=0,
    ) as probe_sess:
        probe_open = probe_sess is not None

    def _checked_project(graph: ExecutionGraph, num_ranks: int = 8) -> Any:
        proj = project_execution_graph_goal(graph, num_goal_ranks=num_ranks)
        try:
            verify_execution_goal_projection(graph, proj)
            guards["projection_verified_count"] += 1
        except Exception:
            guards["projection_failures"] += 1
            raise
        return proj

    def _checked_coarse_run(
        rt: CoarseDeviceRuntime,
        graph: ExecutionGraph,
        record: StepRecord,
        *,
        clock_start_ps: int = 0,
    ) -> tuple[Any, Any, Any, RequestBookkeeper]:
        bk = RequestBookkeeper()
        res = rt.execute(graph, bookkeeping=bk)
        assert rt.last_report is not None
        rep = rt.last_report
        try:
            check_completion_event_projection(graph, res, rep)
            check_bookkeeping_projection(bk.snapshot(), graph, res, rep)
            clk = VirtualClock(clock_start_ps)
            red = CompletionReducer(clk)
            step_res = red.reduce(record, graph, res, rep)
            for m in step_res.request_metrics:
                if m.attribution.total_ps != m.latency_ps:
                    guards["runtime_conservation_failures"] += 1
            guards["runtime_conservation_count"] += 1
        except Exception:
            guards["runtime_conservation_failures"] += 1
            raise
        return res, rep, step_res, bk

    # --- E1: Omitted and full-terminal GOAL projection byte identity ---
    e1_omitted_g = _build_early_graph(
        exec_id="e1-fg", bg_stages=(), completion_ids=()
    )
    e1_full_g = _build_early_graph(
        exec_id="e1-fg", bg_stages=(), completion_ids=("fg_ring",)
    )
    p_omit = _checked_project(e1_omitted_g, 8)
    p_full = _checked_project(e1_full_g, 8)
    e1_obs = {
        "artifact_count": len(p_full.artifacts),
        "background_operation_ids": list(p_full.background_operation_ids),
        "completion_artifact_count": p_full.completion_artifact_count,
        "goal_traces_byte_identical": (
            [a.trace.render() for a in p_omit.artifacts]
            == [a.trace.render() for a in p_full.artifacts]
        ),
        "has_early_completion": p_full.has_early_completion,
        "resolved_completion_artifact_count": p_full.resolved_completion_artifact_count,
    }
    e1_ok = e1_obs == frozen["exact_oracles"][
        "E1_omitted_and_full_terminal_goal_projection_identity"
    ]

    # --- E2: Early completion separation across GOAL projection, Cosim, and StepSink ---
    def _run_cosim_single(
        label: str,
        graph: ExecutionGraph,
        *,
        rate_bps: int = 400_000_000_000,
    ) -> Any:
        cfg = HtsimCosimSessionConfig(
            session_id=f"cosim-{label}",
            flow_session=_flow_cfg(frozen, rate_bps),
            htsim_binary=rnic_bin,
            num_goal_ranks=8,
            request_arrivals_ps={"req-0": 0},
        )
        backend = HtsimCosimBackend(cfg)
        bk = RequestBookkeeper()
        rec = StepRecord(
            step_index=graph.step_index,
            virtual_time_ps=graph.released_at_ps,
            scheduled=[
                ScheduledRequest(
                    "req-0", RequestPhase.PREFILL, 8, context_length=8
                )
            ],
            num_sampled=1,
        )
        try:
            exec_out, bk = backend.execute_step(
                sequence=1,
                record=rec,
                graph=graph,
                bookkeeper=bk,
                await_step_quiescence=True,
            )
            check_completion_event_projection(
                graph, exec_out.execution_result, exec_out.runtime_report
            )
            check_bookkeeping_projection(
                bk.snapshot(),
                graph,
                exec_out.execution_result,
                exec_out.runtime_report,
            )
            guards["runtime_conservation_count"] += 1
        finally:
            backend.close()
        return exec_out

    def _run_stepsink_single(
        label: str,
        graph: ExecutionGraph,
        *,
        rate_bps: int = 400_000_000_000,
        emit_breakdown: bool = False,
    ) -> tuple[Any, HtsimStepSink]:
        red = HtsimRequestMetricReducer({"req-0": 0})
        sink = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn",
                linkspeed_bps=rate_bps,
                tp_ranks=(0, 4),
                dims=_study_dims(),
                workdir=output_dir / f"work/stepsink_{label}",
                provider=RooflineProvider(efficiency=0.7),
                gpu=GPU_ENVELOPES["b100"],
                host_model=HostInitiationModel.ideal(),
                num_goal_ranks=8,
                flow_session=None if emit_breakdown else _flow_cfg(frozen, rate_bps),
                emit_packet_breakdown=emit_breakdown,
            ),
            request_metric_reducer=red,
        )
        rec = StepRecord(
            step_index=graph.step_index,
            virtual_time_ps=graph.released_at_ps,
            scheduled=[
                ScheduledRequest(
                    "req-0", RequestPhase.PREFILL, 8, context_length=8
                )
            ],
            num_sampled=1,
        )
        step_res = sink.consume_graph(rec, graph)
        return step_res, sink

    e2_early_g = _build_early_graph(
        exec_id="e2-early", completion_ids=("fg_ring",)
    )
    e2_full_g = _build_early_graph(
        exec_id="e2-full", completion_ids=("bg_audit_r0",)
    )
    e2_proj = _checked_project(e2_early_g, 8)
    e2_cosim = _run_cosim_single("e2-early", e2_early_g)
    e2_cosim_full = _run_cosim_single("e2-full", e2_full_g)
    e2_sink_res, _ = _run_stepsink_single("e2-early", e2_early_g)
    assert e2_cosim.quiesced_at_ps is not None
    assert e2_sink_res is not None
    e2_obs = {
        "artifact_count": len(e2_proj.artifacts),
        "background_operation_ids": list(e2_proj.background_operation_ids),
        "completion_artifact_count": e2_proj.completion_artifact_count,
        "cosim_ttft_ps": e2_cosim.step_result.request_metrics[0].ttft_ps,
        "excluded_background_drain_ps": (
            e2_cosim.quiesced_at_ps - e2_cosim.execution_result.completed_at_ps
        ),
        "foreground_operation_ids": list(e2_proj.foreground_operation_ids),
        "full_terminal_completed_at_ps": (
            e2_cosim_full.execution_result.completed_at_ps
        ),
        "has_early_completion": e2_proj.has_early_completion,
        "logical_completed_at_ps": e2_cosim.execution_result.completed_at_ps,
        "physical_quiesced_at_ps": e2_cosim.quiesced_at_ps,
        "resolved_completion_artifact_count": (
            e2_proj.resolved_completion_artifact_count
        ),
        "stepsink_makespan_ps": e2_sink_res.step_latency_ps,
    }
    e2_ok = e2_obs == frozen["exact_oracles"][
        "E2_early_completion_goal_cosim_and_stepsink_separation"
    ]

    # --- E3 + E4 + E5: CoarseDeviceRuntime CORE-30 exact oracles ---
    prof_e3 = CoarseDeviceProfile(
        launch_service_ps=1_000,
        control_service_ps=500,
        completion_delivery_ps=200,
    )
    corr_e3 = OperationCorrelation(request_ids=("req-0",), batch_id="e3", layer=0)
    base_ops_e3 = (
        ExecutionOperation(
            "src_prep",
            0,
            "cuda:0:compute",
            ComputeWork("src_prep", nominal_duration_ps=4_000),
            correlation=corr_e3,
        ),
        ExecutionOperation(
            "dst_local_1",
            1,
            "cuda:1:compute",
            ComputeWork("dst_local_1", nominal_duration_ps=20_000),
            correlation=corr_e3,
        ),
        ExecutionOperation(
            "dst_remote_8",
            8,
            "cuda:8:compute",
            ComputeWork("dst_remote_8", nominal_duration_ps=50_000),
            correlation=corr_e3,
        ),
        ExecutionOperation(
            "async_ctrl",
            0,
            "cuda:0:ctrl",
            ControlWork("notify", (1, 8), 4_096, ControlMode.ASYNCHRONOUS),
            participant_local_depends_on=(
                "src_prep",
                "dst_local_1",
                "dst_remote_8",
            ),
            correlation=corr_e3,
        ),
    )
    rec_e3 = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[
            ScheduledRequest("req-0", RequestPhase.PREFILL, 4, context_length=4)
        ],
        num_sampled=1,
    )
    g_e3 = ExecutionGraph("e3-async-ctrl", 0, 0, base_ops_e3, ("async_ctrl",))
    _, rep_e3, _, _ = _checked_coarse_run(
        CoarseDeviceRuntime(prof_e3), g_e3, rec_e3
    )
    ctrl_rec = next(
        op for op in rep_e3.operations if op.operation_id == "async_ctrl"
    )
    seg_by_rank = {s.participant_rank: s for s in ctrl_rec.critical_segments}
    nvl_visit = next(
        v
        for v in rep_e3.visits
        if v.operation_id == "async_ctrl" and "nvlink" in v.resource.resource_id
    )
    wqe_8 = rep_e3.wqes[0]
    e3_obs = {
        "dest1_completed_at_ps": nvl_visit.completed_at_ps,
        "dest1_eligible_at_ps": nvl_visit.eligible_at_ps,
        "dest1_submitted_at_ps": nvl_visit.submitted_at_ps,
        "dest8_completed_at_ps": wqe_8.completed_at_ps,
        "dest8_eligible_at_ps": wqe_8.eligible_at_ps,
        "dest8_submitted_at_ps": wqe_8.submitted_at_ps,
        "physical_completed_at_ps": ctrl_rec.physical_completed_at_ps,
        "segment_0_predecessor": [
            seg_by_rank[0].predecessor_operation_id,
            seg_by_rank[0].predecessor_participant_rank,
        ],
        "segment_0_started_at_ps": seg_by_rank[0].started_at_ps,
        "segment_1_predecessor": [
            seg_by_rank[1].predecessor_operation_id,
            seg_by_rank[1].predecessor_participant_rank,
        ],
        "segment_1_started_at_ps": seg_by_rank[1].started_at_ps,
        "segment_8_predecessor": [
            seg_by_rank[8].predecessor_operation_id,
            seg_by_rank[8].predecessor_participant_rank,
        ],
        "segment_8_started_at_ps": seg_by_rank[8].started_at_ps,
        "source_logical_completed_at_ps": ctrl_rec.completed_at_ps,
    }
    e3_ok = e3_obs == frozen["exact_oracles"][
        "E3_async_control_destination_local_readiness_and_timelines"
    ]

    ops_e4 = (
        *base_ops_e3,
        ExecutionOperation(
            "src_after",
            0,
            "cuda:0:compute",
            ComputeWork("src_after", nominal_duration_ps=10_000),
            depends_on=("async_ctrl",),
            correlation=corr_e3,
        ),
        ExecutionOperation(
            "dst8_after",
            8,
            "cuda:8:compute",
            ComputeWork("dst8_after", nominal_duration_ps=10_000),
            participant_local_depends_on=("async_ctrl",),
            correlation=corr_e3,
        ),
    )
    res_e4_src, _, step_e4_src, _ = _checked_coarse_run(
        CoarseDeviceRuntime(prof_e3),
        ExecutionGraph("e4-src", 0, 0, ops_e4, ("src_after",)),
        rec_e3,
    )
    _, rep_e4_dst, step_e4_dst, _ = _checked_coarse_run(
        CoarseDeviceRuntime(prof_e3),
        ExecutionGraph("e4-dst", 0, 0, ops_e4, ("dst8_after",)),
        rec_e3,
    )
    m_dst = step_e4_dst.request_metrics[0]
    e4_obs = {
        "dst8_chain_control_ps": m_dst.attribution.control_ps,
        "dst8_chain_kernel_ps": m_dst.attribution.kernel_ps,
        "dst8_chain_nic_ps": m_dst.attribution.nic_ps,
        "dst8_chain_queue_ps": m_dst.attribution.queue_ps,
        "dst8_chain_segments": [
            list(seg) for seg in rep_e4_dst.realized_critical_path_segments
        ],
        "dst8_chain_ttft_ps": m_dst.ttft_ps,
        "src_chain_quiesced_at_ps": res_e4_src.quiesced_at_ps,
        "src_chain_ttft_ps": step_e4_src.request_metrics[0].ttft_ps,
    }
    e4_ok = e4_obs == frozen["exact_oracles"][
        "E4_async_control_downstream_consumer_and_reducer_conservation"
    ]

    # E5: Source-dominated witness flip + sync/non-local-async off-path identity.
    ops_e5_src_dom = (
        ExecutionOperation(
            "src_prep",
            0,
            "cuda:0:compute",
            ComputeWork("src_prep", nominal_duration_ps=39_000),
            correlation=corr_e3,
        ),
        ExecutionOperation(
            "dst_remote_8",
            8,
            "cuda:8:compute",
            ComputeWork("dst_remote_8", nominal_duration_ps=2_000),
            correlation=corr_e3,
        ),
        ExecutionOperation(
            "async_ctrl",
            0,
            "cuda:0:ctrl",
            ControlWork("notify", (8,), 4_096, ControlMode.ASYNCHRONOUS),
            participant_local_depends_on=("src_prep", "dst_remote_8"),
            correlation=corr_e3,
        ),
    )
    _, rep_e5_dom, _, _ = _checked_coarse_run(
        CoarseDeviceRuntime(prof_e3),
        ExecutionGraph("e5-src-dom", 0, 0, ops_e5_src_dom, ("async_ctrl",)),
        rec_e3,
    )
    ctrl_e5 = next(
        op for op in rep_e5_dom.operations if op.operation_id == "async_ctrl"
    )
    seg8_e5 = next(
        s for s in ctrl_e5.critical_segments if s.participant_rank == 8
    )
    wqe_e5 = rep_e5_dom.wqes[0]

    # Synchronous destination-local & non-destination-local async baselines:
    sync_g = ExecutionGraph(
        "e5-sync",
        0,
        0,
        (
            base_ops_e3[0],
            base_ops_e3[2],
            ExecutionOperation(
                "sync_ctrl",
                0,
                "cuda:0:ctrl",
                ControlWork("notify", (8,), 4_096, ControlMode.SYNCHRONOUS),
                participant_local_depends_on=("src_prep", "dst_remote_8"),
                correlation=corr_e3,
            ),
        ),
        ("sync_ctrl",),
    )
    res_sync, rep_sync, step_sync, _ = _checked_coarse_run(
        CoarseDeviceRuntime(prof_e3), sync_g, rec_e3
    )
    sync_ok = (
        res_sync.completed_at_ps == 133_320
        and rep_sync.wqes[0].eligible_at_ps == 51_200
        and step_sync.step_latency_ps == 133_320
    )
    non_local_async_g = ExecutionGraph(
        "e5-nonlocal-async",
        0,
        0,
        (
            base_ops_e3[0],
            ExecutionOperation(
                "async_ctrl_src_only",
                0,
                "cuda:0:ctrl",
                ControlWork("notify", (8,), 4_096, ControlMode.ASYNCHRONOUS),
                participant_local_depends_on=("src_prep",),
                correlation=corr_e3,
            ),
        ),
        ("async_ctrl_src_only",),
    )
    res_nla, rep_nla, step_nla, _ = _checked_coarse_run(
        CoarseDeviceRuntime(prof_e3), non_local_async_g, rec_e3
    )
    nla_ok = (
        res_nla.completed_at_ps == 5_700
        and res_nla.quiesced_at_ps == 87_820
        and rep_nla.wqes[0].eligible_at_ps == 5_700
        and step_nla.step_latency_ps == 5_700
    )
    e5_obs = {
        "non_local_async_control_byte_identical": nla_ok,
        "source_dominated_dest8_completed_at_ps": wqe_e5.completed_at_ps,
        "source_dominated_dest8_eligible_at_ps": wqe_e5.eligible_at_ps,
        "source_dominated_segment_8_predecessor": [
            seg8_e5.predecessor_operation_id,
            seg8_e5.predecessor_participant_rank,
        ],
        "source_dominated_segment_8_started_at_ps": seg8_e5.started_at_ps,
        "sync_control_byte_identical": sync_ok,
    }
    e5_ok = e5_obs == frozen["exact_oracles"][
        "E5_source_dominated_witness_and_off_path_identity"
    ]

    g2_ok = not dep_mismatches and e1_ok and sync_ok and nla_ok

    # --- B1: Background drain payload/depth invariance and rate scaling ---
    b1_payload_rows = {}
    for bg_bytes in (8_192, 32_768, 131_072, 524_288):
        g_bg = _build_early_graph(
            exec_id=f"b1-bg-{bg_bytes}",
            bg_stages=(("ring", bg_bytes),),
            completion_ids=("fg_ring",),
        )
        _checked_project(g_bg, 8)
        out_bg = _run_cosim_single(f"b1-bg-{bg_bytes}", g_bg)
        assert out_bg.quiesced_at_ps is not None
        b1_payload_rows[bg_bytes] = (
            out_bg.step_result.step_latency_ps,
            out_bg.quiesced_at_ps,
        )
    b1_1_ok = (
        len({row[0] for row in b1_payload_rows.values()}) == 1
        and b1_payload_rows[8_192][0] == 16_332_800
        and b1_payload_rows[8_192][1]
        < b1_payload_rows[32_768][1]
        < b1_payload_rows[131_072][1]
        < b1_payload_rows[524_288][1]
    )

    b1_depth_rows = {}
    depth_specs = (
        (),
        (("ring", 16_384),),
        (("ring", 16_384), ("compute", 3_000_000)),
        (("ring", 16_384), ("compute", 3_000_000), ("ring", 16_384)),
    )
    for depth_idx, stages in enumerate(depth_specs):
        g_d = _build_early_graph(
            exec_id=f"b1-depth-{depth_idx}",
            bg_stages=stages,
            completion_ids=("fg_ring",),
        )
        _checked_project(g_d, 8)
        out_d = _run_cosim_single(f"b1-depth-{depth_idx}", g_d)
        assert out_d.quiesced_at_ps is not None
        b1_depth_rows[depth_idx] = (
            out_d.step_result.step_latency_ps,
            out_d.quiesced_at_ps,
        )
    b1_2_ok = (
        all(v[0] == 16_332_800 for v in b1_depth_rows.values())
        and b1_depth_rows[0][1]
        < b1_depth_rows[1][1]
        < b1_depth_rows[2][1]
        < b1_depth_rows[3][1]
    )

    g_200 = _build_early_graph(
        exec_id="b1-rate-200g", completion_ids=("fg_ring",)
    )
    _checked_project(g_200, 8)
    cosim_200 = _run_cosim_single(
        "b1-rate-200g", g_200, rate_bps=200_000_000_000
    )
    sink_200, _ = _run_stepsink_single(
        "b1-rate-200g", g_200, rate_bps=200_000_000_000
    )
    assert cosim_200.quiesced_at_ps is not None and sink_200 is not None
    b1_3_ok = (
        cosim_200.step_result.step_latency_ps == sink_200.step_latency_ps
        and cosim_200.step_result.step_latency_ps
        > e2_cosim.step_result.step_latency_ps
        and (
            cosim_200.quiesced_at_ps - cosim_200.step_result.completed_at_ps
        )
        > (
            e2_cosim.quiesced_at_ps - e2_cosim.step_result.completed_at_ps
        )
    )

    # --- B2: Multi-step Cosim TTFT/TPOT preservation, cut monotonicity, and PacketStepBreakdown ---
    def _run_three_step_cosim(
        label: str, *, with_bg: bool, completion_target: str = "fg_ring"
    ) -> tuple[int, int, list[tuple[int, int]]]:
        cfg = HtsimCosimSessionConfig(
            session_id=f"b2-{label}",
            flow_session=_flow_cfg(frozen, 400_000_000_000),
            htsim_binary=rnic_bin,
            num_goal_ranks=8,
            request_arrivals_ps={"req-b2": 0},
        )
        backend = HtsimCosimBackend(cfg)
        bk = RequestBookkeeper()
        now_ps = 0
        pairs: list[tuple[int, int]] = []
        last_metric = None
        try:
            for s_idx in range(3):
                phase = (
                    RequestPhase.PREFILL if s_idx == 0 else RequestPhase.DECODE
                )
                rec = StepRecord(
                    step_index=s_idx,
                    virtual_time_ps=now_ps,
                    scheduled=[
                        ScheduledRequest(
                            "req-b2",
                            phase,
                            8 if s_idx == 0 else 1,
                            context_length=8 + s_idx,
                        )
                    ],
                    num_sampled=1,
                )
                g_step = _build_early_graph(
                    exec_id=f"b2-{label}-s{s_idx}",
                    step_index=s_idx,
                    released_at_ps=now_ps,
                    request_id="req-b2",
                    fg_compute_ps=12_000_000 if s_idx == 0 else 4_000_000,
                    bg_stages=(
                        (("ring", 16_384), ("compute", 5_000_000))
                        if with_bg
                        else ()
                    ),
                    completion_ids=(completion_target,),
                )
                _checked_project(g_step, 8)
                out, bk = backend.execute_step(
                    sequence=s_idx + 1,
                    record=rec,
                    graph=g_step,
                    bookkeeper=bk,
                    await_step_quiescence=True,
                )
                assert out.quiesced_at_ps is not None
                pairs.append(
                    (out.step_result.completed_at_ps, out.quiesced_at_ps)
                )
                last_metric = out.step_result.request_metrics[0]
                now_ps = out.quiesced_at_ps if not with_bg else out.step_result.completed_at_ps
                # Advance next step release to max(completed_at_ps, quiesced_at_ps) only when testing
                # non-overlapping release, or release at completed_at_ps? Wait: GoalSessionExecutor
                # requires causal monotone release >= completed native sequences when predecessor_sequences
                # includes background sequences! Let us check: if await_step_quiescence=True drained
                # background sequences to out.quiesced_at_ps, releasing step s+1 at out.step_result.completed_at_ps
                # would have release_ps < predecessor completion!
                # Wait: in background-free vs early-completion single-step / per-step latency comparison:
                # step_latency_ps on step s_idx is completed_at_ps - released_at_ps!
                now_ps = out.quiesced_at_ps
        finally:
            backend.close()
        assert last_metric is not None and last_metric.tpot_ps is not None
        return last_metric.ttft_ps, int(last_metric.tpot_ps), pairs

    ttft_ctrl, _, pairs_ctrl = _run_three_step_cosim("ctrl", with_bg=False)
    ttft_early, _, pairs_early = _run_three_step_cosim(
        "early", with_bg=True, completion_target="fg_ring"
    )
    b2_1_ok = (
        ttft_early == ttft_ctrl == 16_332_800
        and all(q > c for c, q in pairs_early)
        and all(q == c for c, q in pairs_ctrl)
        and [
            pairs_early[0][0],
            pairs_early[1][0] - pairs_early[0][1],
            pairs_early[2][0] - pairs_early[1][1],
        ]
        == [
            pairs_ctrl[0][0],
            pairs_ctrl[1][0] - pairs_ctrl[0][1],
            pairs_ctrl[2][0] - pairs_ctrl[1][1],
        ]
    )

    cut_results = {}
    for cut_id in ("fg_ring", "bg_kv_flush", "bg_audit_r0"):
        g_cut = _build_early_graph(
            exec_id=f"b2-cut-{cut_id}", completion_ids=(cut_id,)
        )
        _checked_project(g_cut, 8)
        out_cut = _run_cosim_single(f"b2-cut-{cut_id}", g_cut)
        assert out_cut.quiesced_at_ps is not None
        cut_results[cut_id] = (
            out_cut.step_result.request_metrics[0].ttft_ps,
            out_cut.quiesced_at_ps,
        )
    b2_2_ok = (
        cut_results["fg_ring"][0]
        < cut_results["bg_kv_flush"][0]
        < cut_results["bg_audit_r0"][0]
        and cut_results["fg_ring"][1]
        == cut_results["bg_kv_flush"][1]
        == cut_results["bg_audit_r0"][1]
        == 25_832_000
    )

    res_bd, sink_bd = _run_stepsink_single(
        "b2-breakdown", e2_early_g, emit_breakdown=True
    )
    assert res_bd is not None and len(sink_bd.packet_breakdowns) == 1
    pb = sink_bd.packet_breakdowns[0]
    pb.validate_result(res_bd)
    b2_3_ok = (
        pb.breakdown.operation_latency_ps == res_bd.step_latency_ps == 16_332_800
        and sink_bd.locality_outcomes[0].graph_artifact_count == 4
        and sink_bd.locality_outcomes[0].artifact_count == 2
        and len(sink_bd.locality_outcomes[0].composed_phase_service_ps) == 2
        and sum(sink_bd.locality_outcomes[0].composed_phase_service_ps) == 16_332_800
    )

    # --- B3: CORE-30 destination readiness sweep, witness crossover, and bandwidth scaling ---
    b31_rows = {}
    for dst_dur in (0, 10_000, 40_000, 100_000):
        ops_b31 = [
            ExecutionOperation(
                "src_prep",
                0,
                "cuda:0:compute",
                ComputeWork("src_prep", nominal_duration_ps=4_000),
                correlation=corr_e3,
            )
        ]
        deps = ["src_prep"]
        if dst_dur > 0:
            ops_b31.append(
                ExecutionOperation(
                    "dst_prep",
                    8,
                    "cuda:8:compute",
                    ComputeWork("dst_prep", nominal_duration_ps=dst_dur),
                    correlation=corr_e3,
                )
            )
            deps.append("dst_prep")
        ops_b31.append(
            ExecutionOperation(
                "async_ctrl",
                0,
                "cuda:0:ctrl",
                ControlWork("notify", (8,), 4_096, ControlMode.ASYNCHRONOUS),
                participant_local_depends_on=tuple(deps),
                correlation=corr_e3,
            )
        )
        res_b31, rep_b31, step_b31, _ = _checked_coarse_run(
            CoarseDeviceRuntime(prof_e3),
            ExecutionGraph(
                f"b31-{dst_dur}", 0, 0, tuple(ops_b31), ("async_ctrl",)
            ),
            rec_e3,
        )
        assert res_b31.quiesced_at_ps is not None
        b31_rows[dst_dur] = (
            step_b31.step_latency_ps,
            res_b31.quiesced_at_ps,
            rep_b31.wqes[0].completed_at_ps,
        )
    b3_1_ok = (
        all(v[0] == 5_700 for v in b31_rows.values())
        and b31_rows[0][1]
        < b31_rows[10_000][1]
        < b31_rows[40_000][1]
        < b31_rows[100_000][1]
    )

    b32_witnesses = {}
    for dst_dur in (5_000, 20_000, 40_000, 80_000):
        ops_b32 = (
            ExecutionOperation(
                "src_prep",
                0,
                "cuda:0:compute",
                ComputeWork("src_prep", nominal_duration_ps=29_000),
                correlation=corr_e3,
            ),
            ExecutionOperation(
                "dst_prep",
                8,
                "cuda:8:compute",
                ComputeWork("dst_prep", nominal_duration_ps=dst_dur),
                correlation=corr_e3,
            ),
            ExecutionOperation(
                "async_ctrl",
                0,
                "cuda:0:ctrl",
                ControlWork("notify", (8,), 4_096, ControlMode.ASYNCHRONOUS),
                participant_local_depends_on=("src_prep", "dst_prep"),
                correlation=corr_e3,
            ),
        )
        _, rep_b32, _, _ = _checked_coarse_run(
            CoarseDeviceRuntime(prof_e3),
            ExecutionGraph(f"b32-{dst_dur}", 0, 0, ops_b32, ("async_ctrl",)),
            rec_e3,
        )
        c_rec = next(
            op for op in rep_b32.operations if op.operation_id == "async_ctrl"
        )
        s8 = next(
            s for s in c_rec.critical_segments if s.participant_rank == 8
        )
        b32_witnesses[dst_dur] = (
            s8.predecessor_operation_id,
            s8.predecessor_participant_rank,
        )
    b3_2_ok = (
        b32_witnesses[5_000] == ("src_prep", 0)
        and b32_witnesses[20_000] == ("src_prep", 0)
        and b32_witnesses[40_000] == ("dst_prep", 8)
        and b32_witnesses[80_000] == ("dst_prep", 8)
    )

    b33_wire = {}
    for rate_gbps in (100, 200, 400):
        prof_r = CoarseDeviceProfile(
            rnic_rate_bps=rate_gbps * 1_000_000_000,
            launch_service_ps=0,
            control_service_ps=500,
            completion_delivery_ps=0,
        )
        ops_b33 = (
            ExecutionOperation(
                "dst_prep",
                8,
                "cuda:8:compute",
                ComputeWork("dst_prep", nominal_duration_ps=50_000),
                correlation=corr_e3,
            ),
            ExecutionOperation(
                "async_ctrl",
                0,
                "cuda:0:ctrl",
                ControlWork("notify", (8,), 4_096, ControlMode.ASYNCHRONOUS),
                participant_local_depends_on=("dst_prep",),
                correlation=corr_e3,
            ),
        )
        res_r, rep_r, _, _ = _checked_coarse_run(
            CoarseDeviceRuntime(prof_r),
            ExecutionGraph(f"b33-{rate_gbps}", 0, 0, ops_b33, ("async_ctrl",)),
            rec_e3,
        )
        b33_wire[rate_gbps] = (
            res_r.completed_at_ps,
            rep_r.wqes[0].completed_at_ps - 50_000,
        )
    b3_3_ok = (
        all(v[0] == 500 for v in b33_wire.values())
        and b33_wire[100][1] == 2 * b33_wire[200][1] == 4 * b33_wire[400][1]
    )

    # --- B4: Multi-destination staggered fanout, STRUCTURAL ComposedRnicSession, and sync vs async ---
    prof_b4 = CoarseDeviceProfile(
        launch_service_ps=0,
        control_service_ps=500,
        completion_delivery_ps=0,
    )
    stagger = {1: 10_000, 8: 20_000, 16: 300_000, 24: 600_000}
    ops_b41 = [
        ExecutionOperation(
            f"prep_{r}",
            r,
            f"cuda:{r}:compute",
            ComputeWork(f"prep_{r}", nominal_duration_ps=dur),
            correlation=corr_e3,
        )
        for r, dur in stagger.items()
    ]
    ops_b41.append(
        ExecutionOperation(
            "fanout_ctrl",
            0,
            "cuda:0:ctrl",
            ControlWork(
                "fanout", (1, 8, 16, 24), 4_096, ControlMode.ASYNCHRONOUS
            ),
            participant_local_depends_on=tuple(f"prep_{r}" for r in stagger),
            correlation=corr_e3,
        )
    )
    _, rep_b41, _, _ = _checked_coarse_run(
        CoarseDeviceRuntime(prof_b4),
        ExecutionGraph("b41-fanout", 0, 0, tuple(ops_b41), ("fanout_ctrl",)),
        rec_e3,
    )
    fan_rec = next(
        op for op in rep_b41.operations if op.operation_id == "fanout_ctrl"
    )
    p_comp = dict(fan_rec.participant_completed_at_ps)
    b4_1_ok = (
        p_comp[0] == 500
        and p_comp[1] < stagger[16]
        and p_comp[8] < stagger[16]
        and p_comp[16] < stagger[24]
        and all(p_comp[r] > stagger[r] for r in stagger)
    )

    dma_cell = _structural_dma_cell(payload_bytes=4_096, rate_gbps=400)
    struct_sess = ComposedRnicSession(dma_cell, session_id="core30-struct")
    rt_struct = CoarseDeviceRuntime(
        prof_b4,
        authority_mode=RnicAuthorityMode.STRUCTURAL,
        native_session=struct_sess,
    )
    ops_b42 = (
        ExecutionOperation(
            "dst8_prep",
            8,
            "cuda:8:compute",
            ComputeWork("dst8_prep", nominal_duration_ps=50_000),
            correlation=corr_e3,
        ),
        ExecutionOperation(
            "struct_async_ctrl",
            0,
            "cuda:0:ctrl",
            ControlWork("notify", (8,), 4_096, ControlMode.ASYNCHRONOUS),
            participant_local_depends_on=("dst8_prep",),
            correlation=corr_e3,
        ),
        ExecutionOperation(
            "dst8_post",
            8,
            "cuda:8:compute",
            ComputeWork("dst8_post", nominal_duration_ps=10_000),
            participant_local_depends_on=("struct_async_ctrl",),
            correlation=corr_e3,
        ),
    )
    res_b42, rep_b42, step_b42, _ = _checked_coarse_run(
        rt_struct,
        ExecutionGraph(
            "b42-struct", 0, 0, ops_b42, ("dst8_post",)
        ),
        rec_e3,
    )
    b4_2_ok = (
        len(rep_b42.wqes) == 1
        and rep_b42.wqes[0].eligible_at_ps == 50_000
        and step_b42.request_metrics[0].ttft_ps == res_b42.completed_at_ps
        and res_b42.completed_at_ps > 60_000
    )

    def _mode_pair_graph(mode: ControlMode) -> ExecutionGraph:
        return ExecutionGraph(
            f"b43-{mode.value}",
            0,
            0,
            (
                ExecutionOperation(
                    "dst8_prep",
                    8,
                    "cuda:8:compute",
                    ComputeWork("dst8_prep", nominal_duration_ps=60_000),
                    correlation=corr_e3,
                ),
                ExecutionOperation(
                    "ctrl",
                    0,
                    "cuda:0:ctrl",
                    ControlWork("notify", (8,), 4_096, mode),
                    participant_local_depends_on=("dst8_prep",),
                    correlation=corr_e3,
                ),
                ExecutionOperation(
                    "src_post",
                    0,
                    "cuda:0:compute",
                    ComputeWork("src_post", nominal_duration_ps=10_000),
                    depends_on=("ctrl",),
                    correlation=corr_e3,
                ),
                ExecutionOperation(
                    "dst8_post",
                    8,
                    "cuda:8:compute",
                    ComputeWork("dst8_post", nominal_duration_ps=10_000),
                    participant_local_depends_on=("ctrl",),
                    correlation=corr_e3,
                ),
            ),
            ("src_post",),
        )

    res_async_m, _, step_async_m, _ = _checked_coarse_run(
        CoarseDeviceRuntime(prof_b4),
        _mode_pair_graph(ControlMode.ASYNCHRONOUS),
        rec_e3,
    )
    res_sync_m, _, step_sync_m, _ = _checked_coarse_run(
        CoarseDeviceRuntime(prof_b4),
        _mode_pair_graph(ControlMode.SYNCHRONOUS),
        rec_e3,
    )
    b4_3_ok = (
        step_async_m.step_latency_ps < step_sync_m.step_latency_ps
        and res_async_m.quiesced_at_ps == res_sync_m.quiesced_at_ps
    )

    g3_ok = (
        htsim_commit == frozen["backend"]["source_commit"]
        and probe_open
        and b4_2_ok
    )

    # --- R1..R8: Refusal and corruption controls ---
    refusal_results: dict[str, bool] = {}

    # R1: Same-stage mixed foreground and independent background root rejected.
    g_r1 = ExecutionGraph(
        "r1-mixed-root",
        0,
        0,
        (
            ExecutionOperation(
                "done", 0, "c0", ComputeWork("done", nominal_duration_ps=1_000)
            ),
            ExecutionOperation(
                "background",
                1,
                "c1",
                ComputeWork("bg", nominal_duration_ps=10_000),
            ),
        ),
        ("done",),
    )
    refusal_results[
        "R1_same_stage_mixed_foreground_and_background_root_rejected"
    ] = _expect_raise(
        ValueError,
        "early completion subset",
        lambda: project_execution_graph_goal(g_r1),
    )

    # R2: Partial-participant collective early completion rejected.
    g_r2 = ExecutionGraph(
        "r2-partial-coll",
        0,
        0,
        (
            ExecutionOperation(
                "coll",
                0,
                "nccl",
                CollectiveWork("all-reduce", (0, 1), 4_096, "ring"),
            ),
            ExecutionOperation(
                "target",
                0,
                "c0",
                ComputeWork("t", nominal_duration_ps=1_000),
                participant_local_depends_on=("coll",),
            ),
        ),
        ("target",),
    )
    refusal_results[
        "R2_partial_participant_collective_early_completion_rejected"
    ] = _expect_raise(
        ValueError,
        "early completion subset",
        lambda: project_execution_graph_goal(g_r2),
    )

    # R3: Mid-foreground independent background branch rejected.
    g_r3 = ExecutionGraph(
        "r3-mid-leak",
        0,
        0,
        (
            ExecutionOperation(
                "f0", 0, "c0", ComputeWork("f0", nominal_duration_ps=1_000)
            ),
            ExecutionOperation(
                "bg_mid",
                1,
                "c1",
                ComputeWork("bg", nominal_duration_ps=25_000),
                depends_on=("f0",),
            ),
            ExecutionOperation(
                "f1",
                0,
                "c0",
                ComputeWork("f1", nominal_duration_ps=2_000),
                depends_on=("f0",),
            ),
        ),
        ("f1",),
    )
    refusal_results[
        "R3_mid_foreground_independent_background_branch_rejected"
    ] = _expect_raise(
        ValueError,
        "early completion subset",
        lambda: project_execution_graph_goal(g_r3),
    )

    # R4: Tampered completion_artifact_count rejected by verify_execution_goal_projection.
    refusal_results[
        "R4_tampered_projection_completion_artifact_count_rejected"
    ] = all(
        _expect_raise(
            ValueError,
            "completion_artifact_count",
            lambda c=bad: verify_execution_goal_projection(
                e2_early_g, replace(e2_proj, completion_artifact_count=c)
            ),
        )
        for bad in (1, 3, 4, None, 0, 9)
    )

    # R5: Invented serialization splitting independent roots across two artifacts rejected.
    op_a = ExecutionOperation(
        "first", 0, "c0", ComputeWork("first", nominal_duration_ps=1_000)
    )
    op_b = ExecutionOperation(
        "second", 1, "c1", ComputeWork("second", nominal_duration_ps=10_000)
    )
    g_r5_full = ExecutionGraph("r5-indep", 0, 0, (op_a, op_b))
    p_r5_base = project_execution_graph_goal(g_r5_full)
    p_r5_bad = replace(
        p_r5_base,
        artifacts=(
            ExecutionGoalArtifact(
                ("first",),
                render_serial_execution_graph_goal(
                    ExecutionGraph("r5-indep", 0, 0, (op_a,)), num_goal_ranks=2
                ),
            ),
            ExecutionGoalArtifact(
                ("second",),
                render_serial_execution_graph_goal(
                    ExecutionGraph("r5-indep", 0, 0, (op_b,)), num_goal_ranks=2
                ),
            ),
        ),
        completion_artifact_count=1,
    )
    refusal_results[
        "R5_invented_serialization_for_early_completion_rejected"
    ] = _expect_raise(
        ValueError,
        "does not depend on",
        lambda: verify_execution_goal_projection(
            ExecutionGraph("r5-indep", 0, 0, (op_a, op_b), ("first",)),
            p_r5_bad,
        ),
    )

    # R6: Disjoint participant-local edge on asynchronous ControlWork rejected.
    g_r6 = ExecutionGraph(
        "r6-disjoint",
        0,
        0,
        (
            ExecutionOperation(
                "r2_op",
                2,
                "c2",
                ComputeWork("r2", nominal_duration_ps=1_000),
            ),
            ExecutionOperation(
                "ctrl",
                0,
                "ctrl",
                ControlWork("notify", (1,), 64, ControlMode.ASYNCHRONOUS),
                participant_local_depends_on=("r2_op",),
            ),
        ),
        ("ctrl",),
    )
    refusal_results[
        "R6_disjoint_participant_local_async_control_edge_rejected"
    ] = _expect_raise(
        ValueError,
        "no shared rank",
        lambda: validate_execution_graph(g_r6),
    )

    # R7: Tampered destination RuntimeCriticalSegment rejected by CompletionReducer.
    bad_ctrl_segs = tuple(
        replace(
            s,
            predecessor_operation_id="src_prep",
            predecessor_participant_rank=0,
        )
        if s.participant_rank == 8
        else s
        for s in ctrl_rec.critical_segments
    )
    bad_rep_ops = tuple(
        replace(op, critical_segments=bad_ctrl_segs)
        if op.operation_id == "async_ctrl"
        else op
        for op in rep_e3.operations
    )
    bad_rep = replace(rep_e3, operations=bad_rep_ops)
    res_e3_clean = CoarseDeviceRuntime(prof_e3).execute(g_e3)
    refusal_results[
        "R7_tampered_async_control_destination_segment_rejected"
    ] = _expect_raise(
        ValueError,
        "disagrees",
        lambda: CompletionReducer(VirtualClock()).reduce(
            rec_e3, g_e3, res_e3_clean, bad_rep
        ),
    )

    # R8: Refused CoarseDeviceRuntime execution leaves runtime and bookkeeper unmutated.
    from simllm.placement import declared_manifest, declared_shared_nic_fabric

    pm_r8 = declared_manifest(tp=8, dp=2, nodes=2, gpus_per_node=8)
    fm_r8 = declared_shared_nic_fabric(pm_r8, gpus_per_nic=1)
    prof_r8 = CoarseDeviceProfile.from_manifests(
        pm_r8,
        fm_r8,
        launch_service_ps=1_000,
        control_service_ps=500,
        completion_delivery_ps=200,
    )
    rt_r8 = CoarseDeviceRuntime(prof_r8)
    bk_r8 = RequestBookkeeper()
    rt_r8.execute(g_e3, bookkeeping=bk_r8)
    snap_before = bk_r8.snapshot()
    rep_before = rt_r8.last_report
    exec_ids_before = set(rt_r8._state.execution_ids)
    assert rt_r8.bypass_ledger is not None
    wqe_before = len(rt_r8.bypass_ledger.records)
    g_r8_bad = ExecutionGraph(
        "r8-unmapped-dest",
        1,
        200_000,
        (
            ExecutionOperation(
                "dst_ok",
                1,
                "c1",
                ComputeWork("d1", nominal_duration_ps=1_000),
            ),
            ExecutionOperation(
                "ctrl_bad",
                0,
                "ctrl",
                ControlWork("notify", (1, 99), 64, ControlMode.ASYNCHRONOUS),
                participant_local_depends_on=("dst_ok",),
            ),
        ),
        ("ctrl_bad",),
    )
    r8_raised = _expect_raise(
        ValueError,
        "absent",
        lambda: rt_r8.execute(g_r8_bad, bookkeeping=bk_r8),
    )
    r8_clean = (
        bk_r8.snapshot() == snap_before
        and rt_r8.last_report == rep_before
        and set(rt_r8._state.execution_ids) == exec_ids_before
        and len(rt_r8.bypass_ledger.records) == wqe_before
    )
    if not r8_clean:
        guards["transactional_refusal_ok"] = False
    refusal_results[
        "R8_unmapped_async_control_destination_rolls_back_cleanly"
    ] = r8_raised and r8_clean

    g4_ok = (
        guards["projection_verified_count"] >= 10
        and guards["projection_failures"] == 0
    )
    g5_ok = (
        guards["runtime_conservation_count"] >= 12
        and guards["runtime_conservation_failures"] == 0
    )
    g6_ok = guards["transactional_refusal_ok"]

    fatal_guards = {
        "G1_preregistration_lineage_and_hashes": g1_ok,
        "G2_omitted_full_terminal_and_off_path_preservation": g2_ok,
        "G3_pinned_htsim_rnic_and_native_cmodel_identity": g3_ok,
        "G4_zero_invented_or_lost_goal_dependency_edges": g4_ok,
        "G5_participant_segment_and_reducer_zero_ps_conservation": g5_ok,
        "G6_transactional_no_mutation_on_refusal": g6_ok,
    }
    exact_oracles = {
        "E1_omitted_and_full_terminal_goal_projection_identity": e1_ok,
        "E2_early_completion_goal_cosim_and_stepsink_separation": e2_ok,
        "E3_async_control_destination_local_readiness_and_timelines": e3_ok,
        "E4_async_control_downstream_consumer_and_reducer_conservation": e4_ok,
        "E5_source_dominated_witness_and_off_path_identity": e5_ok,
    }
    behavioral_status = {
        "B1.1_background_payload_sweep_preserves_logical_ttft": b1_1_ok,
        "B1.2_background_stage_depth_sweep_preserves_logical_ttft": b1_2_ok,
        "B1.3_rate_halving_scales_foreground_and_background_in_lockstep": b1_3_ok,
        "B2.1_three_step_cosim_matches_background_free_control_ttft_and_steps": b2_1_ok,
        "B2.2_boundary_cut_progression_monotonically_raises_logical_ttft": b2_2_ok,
        "B2.3_stepsink_packet_breakdown_conserves_early_completion_prefix": b2_3_ok,
        "B3.1_destination_readiness_sweep_leaves_source_completion_invariant": b3_1_ok,
        "B3.2_source_vs_destination_readiness_flips_segment_causal_witness": b3_2_ok,
        "B3.3_rnic_bandwidth_doubling_halves_post_readiness_destination_wire": b3_3_ok,
        "B4.1_four_destination_staggered_fanout_avoids_head_of_line_blocking": b4_1_ok,
        "B4.2_structural_composed_rnic_projects_async_destination_local_wqe": b4_2_ok,
        "B4.3_async_vs_sync_mode_lowers_source_chain_at_equal_quiescence": b4_3_ok,
    }

    all_guards = all(fatal_guards.values())
    all_oracles = all(exact_oracles.values())
    all_behav = all(behavioral_status.values())
    all_refusals = all(refusal_results.values())
    behav_passed = sum(1 for v in behavioral_status.values() if v)
    verdict = (
        "VOID"
        if not all_guards
        else (
            "PASS"
            if (all_oracles and all_behav and all_refusals)
            else "FAIL"
        )
    )
    wall_s = round(time.monotonic() - started_wall, 3)

    shutil.rmtree(output_dir / "work", ignore_errors=True)
    payload = {
        "schema": RESULT_SCHEMA,
        "tasks": ["CORE-29", "CORE-30"],
        "calibration_claim": False,
        "verdict": verdict,
        "provenance": {
            "freeze_commit": freeze_commit,
            "run_head_commit": head_commit,
            "expectations_json_sha256": json_sha_disk,
            "expectations_md_sha256": md_sha_disk,
            "htsim_source_commit": htsim_commit,
            "htsim_rnic_sha256": _sha256_file(rnic_bin),
            "effective_hardware_sha256": frozen["backend"][
                "effective_hardware_sha256"
            ],
            "wall_seconds": wall_s,
        },
        "fatal_guards": fatal_guards,
        "guard_diagnostics": guards,
        "exact_oracles": {
            "status": exact_oracles,
            "observations": {
                "E1_omitted_and_full_terminal_goal_projection_identity": e1_obs,
                "E2_early_completion_goal_cosim_and_stepsink_separation": e2_obs,
                "E3_async_control_destination_local_readiness_and_timelines": e3_obs,
                "E4_async_control_downstream_consumer_and_reducer_conservation": e4_obs,
                "E5_source_dominated_witness_and_off_path_identity": e5_obs,
            },
        },
        "behavioral_instances": {
            "score": {
                "passed": behav_passed,
                "total": len(behavioral_status),
            },
            "status": behavioral_status,
            "observations": {
                "B1_payload_sweep_ps": {
                    str(k): {"logical_ps": v[0], "quiesced_ps": v[1]}
                    for k, v in b1_payload_rows.items()
                },
                "B1_depth_sweep_ps": {
                    str(k): {"logical_ps": v[0], "quiesced_ps": v[1]}
                    for k, v in b1_depth_rows.items()
                },
                "B1_rate_200g_ps": {
                    "cosim_logical_ps": cosim_200.step_result.step_latency_ps,
                    "cosim_quiesced_ps": cosim_200.quiesced_at_ps,
                    "stepsink_makespan_ps": sink_200.step_latency_ps,
                },
                "B2_cut_progression_ps": {
                    k: {"ttft_ps": v[0], "quiesced_ps": v[1]}
                    for k, v in cut_results.items()
                },
                "B2_packet_breakdown": asdict(pb.breakdown),
                "B3_dest_readiness_sweep_ps": {
                    str(k): {
                        "source_step_ps": v[0],
                        "quiesced_ps": v[1],
                        "wqe_completed_ps": v[2],
                    }
                    for k, v in b31_rows.items()
                },
                "B3_witness_crossover": {
                    str(k): list(v) for k, v in b32_witnesses.items()
                },
                "B3_bandwidth_wire_ps": {
                    str(k): {"source_ps": v[0], "dest_post_ready_ps": v[1]}
                    for k, v in b33_wire.items()
                },
                "B4_staggered_fanout_completed_ps": {
                    str(k): v for k, v in sorted(p_comp.items())
                },
                "B4_mode_comparison_ps": {
                    "async_step_ps": step_async_m.step_latency_ps,
                    "async_quiesced_ps": res_async_m.quiesced_at_ps,
                    "sync_step_ps": step_sync_m.step_latency_ps,
                    "sync_quiesced_ps": res_sync_m.quiesced_at_ps,
                },
            },
        },
        "refusal_controls": {
            "passed": sum(1 for v in refusal_results.values() if v),
            "total": len(refusal_results),
            "status": refusal_results,
        },
    }
    _write_json(output_dir / "results.json", payload)
    _write_json(
        output_dir / "summary.json",
        {
            "verdict": verdict,
            "fatal_guards_passed": sum(1 for v in fatal_guards.values() if v),
            "fatal_guards_total": len(fatal_guards),
            "exact_oracles_passed": sum(
                1 for v in exact_oracles.values() if v
            ),
            "exact_oracles_total": len(exact_oracles),
            "behavioral_score": {
                "passed": behav_passed,
                "total": len(behavioral_status),
            },
            "refusal_controls_passed": sum(
                1 for v in refusal_results.values() if v
            ),
            "refusal_controls_total": len(refusal_results),
            "wall_seconds": wall_s,
        },
    )
    if verdict != "PASS":
        raise SystemExit(1)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--htsim-rnic", type=Path, default=None)
    parser.add_argument("--txt2bin", type=Path, default=None)
    args = parser.parse_args(argv)

    rnic = args.htsim_rnic or find_htsim_rnic()
    if rnic is None or not Path(rnic).is_file():
        raise SystemExit(
            "pass --htsim-rnic or set SIMLLM_HTSIM_RNIC to compiled htsim_rnic"
        )
    rnic_path = Path(rnic).resolve()
    txt2bin_path = (
        Path(args.txt2bin).resolve()
        if args.txt2bin is not None
        else (rnic_path.parent.parent / "txt2bin")
    )
    if not txt2bin_path.is_file():
        raise SystemExit(f"missing txt2bin executable: {txt2bin_path}")
    run_campaign(args.output_dir.resolve(), rnic_path, txt2bin_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
