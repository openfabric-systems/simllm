"""Execute the pre-registered CORE-14 and CORE-16 coarse profile and expansion study."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from simllm.compute import (
    CopyDirection,
    CopyDirectionProfile,
    CopyEngineProfile,
    CopyEngineServiceModel,
    GpuArchitectureProfile,
    GpuCalibrationProfile,
    GpuModelProvenance,
    MemoryHierarchyProfile,
    PipelineKind,
    PipelineProfile,
    WarpSchedulerPolicy,
)
from simllm.core import (
    CONTROL_GOAL_TAG_OFFSET,
    CONTROL_GOAL_TAG_STRIDE,
    MAX_GOAL_TAG,
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CollectivePlan,
    CollectivePlanAction,
    CollectivePlanActionKind,
    CollectivePlanExtent,
    CollectivePlanRound,
    CollectiveWork,
    ComputeWork,
    ControlMode,
    ControlWork,
    DmaWork,
    EventPhase,
    ExecutionGraph,
    ExecutionOperation,
    KvBlockState,
    KvCacheAction,
    KvCacheWork,
    KvPoolSpec,
    RequestBookkeeper,
    ResourceKind,
    collective_goal_tags,
    collective_plan_integrity_sha256,
    control_goal_tag_bases,
    execution_result_to_json,
    ring_shard_bytes,
)
from simllm.placement import (
    FabricNodePlacement,
    FabricTopologyManifest,
    GpuFabricPlacement,
    NicFabricPlacement,
    PlacementManifest,
    RankPlacement,
    declared_manifest,
    declared_shared_nic_fabric,
)
from simllm.traffic import (
    plan_execution_graph_collectives,
    project_execution_graph_goal,
)

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[1]
EXPECTATIONS_JSON = STUDY_DIR / "expectations.json"
EXPECTATIONS_MD = STUDY_DIR / "expectations.md"
CORE4_SCRIPT = REPO_ROOT / "examples/core4_runtime/run_study.py"


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _current_rss_bytes() -> int:
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(rss_kb)
    return int(rss_kb) * 1024


def _git_cmd(*args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _git_blob(commit: str, relpath: str) -> bytes:
    proc = subprocess.run(
        ["git", "show", f"{commit}:{relpath}"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    return proc.stdout


def _ideal_copy_engine() -> tuple[GpuArchitectureProfile, CopyEngineServiceModel]:
    engine = CopyEngineProfile(
        engine_id="ideal-copy",
        clock_hz=1_000_000_000,
        direction_profiles=tuple(
            CopyDirectionProfile(
                direction=direction,
                setup_cycles=0,
                bandwidth_bytes_per_cycle=1.0,
            )
            for direction in (
                CopyDirection.HOST_TO_DEVICE,
                CopyDirection.DEVICE_TO_HOST,
                CopyDirection.DEVICE_TO_DEVICE,
                CopyDirection.PEER_TO_PEER,
            )
        ),
    )
    profile_id = "core14-core16-study-gpu"
    calibration = GpuCalibrationProfile(
        calibration_id="core14-core16-study-calibration",
        target_architecture_profile_id=profile_id,
        provenance=GpuModelProvenance(
            source="synthetic ideal study fixture, no silicon claim",
            version="1",
            gpu="synthetic",
            created="2026-08-10",
        ),
        core_clock_hz=1_000_000_000,
        target_memory_clock_hz=None,
        pipelines=(
            PipelineProfile(
                kind=PipelineKind.ALU,
                opcodes=("ALU",),
                latency_cycles=1,
                issue_width_per_sm=4,
            ),
        ),
        memory=MemoryHierarchyProfile(
            hbm_latency_cycles=0,
            hbm_bandwidth_bytes_per_cycle=64,
        ),
        copy_engines=(engine,),
        warp_scheduler_policy=WarpSchedulerPolicy.LOOSE_ROUND_ROBIN,
        relative_uncertainty=0.0,
    )
    arch = GpuArchitectureProfile(
        profile_id=profile_id,
        gpu_name="core14-core16-study-gpu-name",
        sm_count=1,
        warp_size=32,
        scheduler_count_per_sm=4,
        max_blocks_per_sm=16,
        max_warps_per_sm=64,
        max_threads_per_sm=2048,
        max_threads_per_block=1024,
        registers_per_sm=65536,
        max_registers_per_thread=255,
        register_allocation_granularity_per_warp=1,
        shared_memory_per_sm=65536,
        max_static_shared_memory_per_block=49152,
        max_shared_memory_per_block=65536,
        shared_memory_allocation_granularity=1,
        calibration=calibration,
    )
    return arch, CopyEngineServiceModel(arch, "ideal-copy")


_, IDEAL_COPY_SERVICE = _ideal_copy_engine()


def _custom_manifest_pair(
    host_rank_groups: tuple[tuple[str, tuple[int, ...], int], ...],
) -> tuple[PlacementManifest, FabricTopologyManifest]:
    """Build explicit placement and fabric manifests from (host, ranks, gpus_per_nic)."""
    rank_placements: list[RankPlacement] = []
    fabric_nodes: list[FabricNodePlacement] = []
    for host, ranks, gpus_per_nic in host_rank_groups:
        nic_count = len(ranks) // gpus_per_nic
        nic_ids = tuple(f"{host}:nic-{idx}" for idx in range(nic_count))
        gpus: list[GpuFabricPlacement] = []
        for local_idx, global_rank in enumerate(ranks):
            rank_placements.append(
                RankPlacement(
                    global_rank=global_rank,
                    hostname=host,
                    local_rank=local_idx,
                )
            )
            gpus.append(
                GpuFabricPlacement(
                    global_rank=global_rank,
                    gpu_id=f"sim-gpu-{global_rank:04d}",
                    node_id=host,
                    pcie_location=f"{host}/pcie-{local_idx}",
                    nic_id=nic_ids[local_idx // gpus_per_nic],
                )
            )
        nics = tuple(
            NicFabricPlacement(
                nic_id=nic_id,
                node_id=host,
                fabric_location=f"{host}/nic-{idx}",
                affine_gpu_rank=ranks[idx * gpus_per_nic],
            )
            for idx, nic_id in enumerate(nic_ids)
        )
        fabric_nodes.append(
            FabricNodePlacement(
                node_id=host,
                pool_role="declared",
                gpus=tuple(gpus),
                nics=nics,
            )
        )
    rank_placements.sort(key=lambda item: item.global_rank)
    placement = PlacementManifest(ranks=rank_placements, source="declared")
    fabric = FabricTopologyManifest(
        nodes=fabric_nodes,
        goal_rank_mapping="unique-nic",
        source="declared",
    )
    return placement, fabric


def _representative_core4_suite(profile_builder: Any) -> list[tuple[str, str, tuple[Any, ...], int]]:
    """Run representative CORE-4 A, B, C, and D graphs and return serialized evidence."""
    t0 = 5_000
    mib = 1_048_576
    snapshots: list[tuple[str, str, tuple[Any, ...], int]] = []

    # Family A: compute-DMA overlap and HBM serialization
    for dep in (False, True):
        for shared_hbm in (False, True):
            g_a = ExecutionGraph(
                f"a-{dep}-{shared_hbm}",
                0,
                t0,
                (
                    ExecutionOperation(
                        "compute",
                        0,
                        "cuda:0:compute",
                        ComputeWork(
                            "ideal-compute",
                            hbm_bytes=1 if shared_hbm else 0,
                            nominal_duration_ps=10_000_000,
                        ),
                    ),
                    ExecutionOperation(
                        "dma",
                        0,
                        "cuda:0:copy",
                        DmaWork("ideal-dma", "host:pinned", "gpu:0:hbm", 40_000),
                        depends_on=("compute",) if dep else (),
                    ),
                ),
            )
            rt = CoarseDeviceRuntime(profile_builder(400, 0))
            res = rt.execute(g_a)
            assert rt.last_report is not None
            snapshots.append(
                (
                    g_a.execution_id,
                    execution_result_to_json(res),
                    rt.last_report.wqes,
                    rt.last_report.sum_visit_wait_ps,
                )
            )

    # Family B: synchronous and asynchronous control rails across 1 and 8 GPUs at 200/400G
    for active in (1, 8):
        for rate in (200, 400):
            for mode in (ControlMode.SYNCHRONOUS, ControlMode.ASYNCHRONOUS):
                ops = [
                    ExecutionOperation(
                        f"ctrl-{rank}-{seq}",
                        rank,
                        f"lane-{seq}",
                        ControlWork(
                            "rail-control",
                            destination_ranks=(rank + 8,),
                            payload_bytes=mib,
                            mode=mode,
                        ),
                    )
                    for rank in range(active)
                    for seq in range(2)
                ]
                if mode is ControlMode.ASYNCHRONOUS:
                    ops.append(
                        ExecutionOperation(
                            "anchor",
                            1,
                            "compute",
                            ComputeWork("anchor", nominal_duration_ps=10_000_000),
                        )
                    )
                g_b = ExecutionGraph(
                    f"b-{active}-{rate}-{mode.value}", 0, t0, tuple(ops)
                )
                rt = CoarseDeviceRuntime(profile_builder(rate, 0))
                res = rt.execute(g_b)
                assert rt.last_report is not None
                snapshots.append(
                    (
                        g_b.execution_id,
                        execution_result_to_json(res),
                        rt.last_report.wqes,
                        rt.last_report.sum_visit_wait_ps,
                    )
                )

    # Family C/D: launch clipping + cross-node ring all-reduce + pairwise all-to-allv
    g_cd = ExecutionGraph(
        "cd-collective-and-control",
        4,
        t0,
        (
            ExecutionOperation(
                "ring-op",
                0,
                "nccl-ring",
                CollectiveWork("all-reduce", (0, 8), 1024, "ring", "tp"),
            ),
            ExecutionOperation(
                "pairwise-op",
                0,
                "nccl-pairwise",
                CollectiveWork("all-to-allv", (0, 8), 256, "pairwise", "ep"),
                depends_on=("ring-op",),
            ),
            ExecutionOperation(
                "ctrl-op",
                0,
                "ctrl",
                ControlWork("notify", (8, 9), 512, ControlMode.SYNCHRONOUS),
                depends_on=("pairwise-op",),
            ),
        ),
    )
    rt = CoarseDeviceRuntime(profile_builder(400, 10))
    res = rt.execute(g_cd)
    assert rt.last_report is not None
    snapshots.append(
        (
            g_cd.execution_id,
            execution_result_to_json(res),
            rt.last_report.wqes,
            rt.last_report.sum_visit_wait_ps,
        )
    )
    return snapshots


def _expect_raise(
    exc_type: type[BaseException] | tuple[type[BaseException], ...],
    substr: str,
    fn: Any,
) -> bool:
    try:
        fn()
    except exc_type as err:
        return substr in str(err)
    return False


def run_campaign(output_dir: Path) -> dict[str, Any]:
    started_wall = time.monotonic()
    sampled_max_rss = _current_rss_bytes()

    if output_dir.exists():
        raise SystemExit(f"output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    frozen = json.loads(EXPECTATIONS_JSON.read_text(encoding="utf-8"))

    # --- G1: Pre-registration lineage and hashes ---
    rel_json = "examples/coarse_profile_and_expansion_v1/expectations.json"
    rel_md = "examples/coarse_profile_and_expansion_v1/expectations.md"
    rel_attr = "examples/coarse_profile_and_expansion_v1/.gitattributes"
    log_commits = _git_cmd(
        "log", "--reverse", "--format=%H", "--", rel_json
    ).splitlines()
    freeze_commit = log_commits[0] if log_commits else ""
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
                "diff-tree",
                "--no-commit-id",
                "--name-only",
                "-r",
                freeze_commit,
            ).splitlines()
        )
        if freeze_commit
        else set()
    )
    json_sha_disk = _sha256_file(EXPECTATIONS_JSON)
    md_sha_disk = _sha256_file(EXPECTATIONS_MD)
    json_sha_git = (
        _sha256_bytes(_git_blob(freeze_commit, rel_json))
        if freeze_commit
        else ""
    )
    md_sha_git = (
        _sha256_bytes(_git_blob(freeze_commit, rel_md))
        if freeze_commit
        else ""
    )
    g1_ok = (
        bool(freeze_commit)
        and freeze_commit != head_commit
        and is_ancestor
        and freeze_files <= {rel_json, rel_md, rel_attr}
        and rel_json in freeze_files
        and rel_md in freeze_files
        and json_sha_disk == json_sha_git
        and md_sha_disk == md_sha_git
    )

    # --- G2 + E1: CORE-4 baseline preservation and 8x8 manifest + opt-in equivalence ---
    dep_mismatches: dict[str, tuple[str, str]] = {}
    for rel_dep, exp_sha in frozen["input_dependencies_sha256"].items():
        obs_sha = _sha256_file(REPO_ROOT / rel_dep)
        if obs_sha != exp_sha:
            dep_mismatches[rel_dep] = (exp_sha, obs_sha)

    with tempfile.TemporaryDirectory() as td:
        subprocess.run(
            [sys.executable, str(CORE4_SCRIPT), "--output-dir", td],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        core4_summary_sha = _sha256_file(Path(td) / "summary.json")

    p_8x8 = declared_manifest(tp=8, dp=2, nodes=2, gpus_per_node=8)
    f_8x8 = declared_shared_nic_fabric(p_8x8, gpus_per_nic=1)

    base_snaps = _representative_core4_suite(
        lambda rate_gbps, launch_ps: CoarseDeviceProfile(
            rnic_rate_bps=rate_gbps * 1_000_000_000,
            launch_service_ps=launch_ps,
            copy_engines=(IDEAL_COPY_SERVICE,),
        )
    )
    manifest_snaps = _representative_core4_suite(
        lambda rate_gbps, launch_ps: CoarseDeviceProfile.from_manifests(
            p_8x8,
            f_8x8,
            rnic_rate_bps=rate_gbps * 1_000_000_000,
            launch_service_ps=launch_ps,
            copy_engines=(IDEAL_COPY_SERVICE,),
        )
    )
    opt_in_snaps = _representative_core4_suite(
        lambda rate_gbps, launch_ps: CoarseDeviceProfile.from_manifests(
            p_8x8,
            f_8x8,
            rnic_rate_bps=rate_gbps * 1_000_000_000,
            launch_service_ps=launch_ps,
            copy_engines=(IDEAL_COPY_SERVICE,),
            allow_ring_remainder_chunking=True,
            allow_wide_goal_tags=True,
        )
    )

    m_event_diffs = sum(
        1 for b, m in zip(base_snaps, manifest_snaps, strict=True) if b[1] != m[1]
    )
    m_wqe_diffs = sum(
        1 for b, m in zip(base_snaps, manifest_snaps, strict=True) if b[2] != m[2]
    )
    m_ts_res = max(
        abs(b[3] - m[3]) for b, m in zip(base_snaps, manifest_snaps, strict=True)
    )
    o_event_diffs = sum(
        1 for b, o in zip(base_snaps, opt_in_snaps, strict=True) if b[1] != o[1]
    )
    o_wqe_diffs = sum(
        1 for b, o in zip(base_snaps, opt_in_snaps, strict=True) if b[2] != o[2]
    )
    o_tag_diffs = sum(
        1
        for b, o in zip(base_snaps, opt_in_snaps, strict=True)
        if [w.goal_tag for w in b[2]] != [w.goal_tag for w in o[2]]
    )

    e1_exp = frozen["exact_oracles"]["E1_manifest_8x8_and_opt_in_core4_equivalence"]
    e1_obs = {
        "core4_default_summary_sha256": core4_summary_sha,
        "manifest_8x8_event_diffs": m_event_diffs,
        "manifest_8x8_timestamp_residual_ps": m_ts_res,
        "manifest_8x8_wqe_diffs": m_wqe_diffs,
        "opt_in_expansion_event_diffs": o_event_diffs,
        "opt_in_expansion_tag_diffs": o_tag_diffs,
        "opt_in_expansion_wqe_diffs": o_wqe_diffs,
    }
    e1_pass = e1_obs == e1_exp
    g2_ok = not dep_mismatches and e1_pass

    # --- E2: Shared-NIC vs dedicated-NIC 4-GPU manifest contention ---
    def _run_shared_nic_control(
        gpus_per_node: int, gpus_per_nic: int
    ) -> tuple[int, int, int]:
        pm = declared_manifest(
            tp=gpus_per_node, dp=2, nodes=2, gpus_per_node=gpus_per_node
        )
        fm = declared_shared_nic_fabric(pm, gpus_per_nic=gpus_per_nic)
        prof = CoarseDeviceProfile.from_manifests(
            pm,
            fm,
            rnic_rate_bps=400_000_000_000,
            copy_engines=(IDEAL_COPY_SERVICE,),
        )
        ops = tuple(
            ExecutionOperation(
                f"ctrl-{r}",
                r,
                f"lane-{r}",
                ControlWork(
                    "peer-send",
                    destination_ranks=(r + gpus_per_node,),
                    payload_bytes=1_048_576,
                    mode=ControlMode.SYNCHRONOUS,
                ),
            )
            for r in range(gpus_per_node)
        )
        graph = ExecutionGraph(
            f"shared-nic-{gpus_per_node}-{gpus_per_nic}", 0, 5_000, ops
        )
        rt = CoarseDeviceRuntime(prof)
        res = rt.execute(graph)
        assert rt.last_report is not None
        distinct_rnics = len({w.rnic_id for w in rt.last_report.wqes})
        return (
            res.completed_at_ps - 5_000,
            rt.last_report.sum_visit_wait_ps,
            distinct_rnics,
        )

    jct_ded, wait_ded, rnics_ded = _run_shared_nic_control(4, 1)
    jct_s2, wait_s2, rnics_s2 = _run_shared_nic_control(4, 2)
    jct_s4, wait_s4, rnics_s4 = _run_shared_nic_control(4, 4)
    e2_exp = frozen["exact_oracles"][
        "E2_shared_nic_vs_dedicated_nic_manifest_contention"
    ]
    e2_obs = {
        "distinct_source_rnics_dedicated": rnics_ded,
        "distinct_source_rnics_shared_2": rnics_s2,
        "distinct_source_rnics_shared_4": rnics_s4,
        "jct_dedicated_ps": jct_ded,
        "jct_shared_2_ps": jct_s2,
        "jct_shared_4_ps": jct_s4,
        "sum_visit_wait_dedicated_ps": wait_ded,
        "sum_visit_wait_shared_2_ps": wait_s2,
        "sum_visit_wait_shared_4_ps": wait_s4,
    }
    e2_pass = e2_obs == e2_exp

    # --- B1: 8-GPU shared-NIC ratio contention ladder {1, 2, 4, 8} ---
    b1_ladder = [_run_shared_nic_control(8, g) for g in (1, 2, 4, 8)]
    b1_1_ok = (
        b1_ladder[0][0] < b1_ladder[1][0] < b1_ladder[2][0] < b1_ladder[3][0]
    )
    b1_2_ok = (
        b1_ladder[0][1] < b1_ladder[1][1] < b1_ladder[2][1] < b1_ladder[3][1]
    )
    b1_3_ok = [row[2] for row in b1_ladder] == [8, 4, 2, 1]

    # --- E3 + B2: Non-arithmetic rank-to-host locality shift ---
    p_contig, f_contig = _custom_manifest_pair(
        (("host-alpha", (0, 1), 1), ("host-beta", (2, 3), 1))
    )
    p_inter, f_inter = _custom_manifest_pair(
        (("host-alpha", (0, 2), 1), ("host-beta", (1, 3), 1))
    )

    def _run_locality_ring(
        pm: PlacementManifest,
        fm: FabricTopologyManifest,
        ranks: tuple[int, ...],
        payload_bytes: int,
    ) -> tuple[int, int, int, int]:
        prof = CoarseDeviceProfile.from_manifests(
            pm,
            fm,
            rnic_rate_bps=400_000_000_000,
            nvlink_rate_bps=800_000_000_000,
        )
        rt = CoarseDeviceRuntime(prof)
        g = ExecutionGraph(
            "loc-ring",
            0,
            0,
            (
                ExecutionOperation(
                    "ring",
                    ranks[0],
                    "nccl",
                    CollectiveWork(
                        "all-reduce", ranks, payload_bytes, "ring", "tp"
                    ),
                ),
            ),
        )
        res = rt.execute(g)
        assert rt.last_report is not None
        nvlink_visits = sum(
            1
            for v in rt.last_report.visits
            if v.resource.kind is ResourceKind.NVLINK
        )
        total_media_bytes = sum(
            v.service_bytes
            for v in rt.last_report.visits
            if v.resource.kind in (ResourceKind.NVLINK, ResourceKind.NIC)
        )
        return (
            res.completed_at_ps,
            len(rt.last_report.wqes),
            nvlink_visits,
            total_media_bytes,
        )

    c_jct, c_wqe, c_nvl, _ = _run_locality_ring(
        p_contig, f_contig, (0, 1), 2_097_152
    )
    i_jct, i_wqe, i_nvl, _ = _run_locality_ring(
        p_inter, f_inter, (0, 1), 2_097_152
    )
    e3_exp = frozen["exact_oracles"][
        "E3_non_arithmetic_interleaved_rank_manifest_locality"
    ]
    e3_obs = {
        "contiguous_jct_ps": c_jct,
        "contiguous_nvlink_visits": c_nvl,
        "contiguous_wqe_count": c_wqe,
        "interleaved_jct_ps": i_jct,
        "interleaved_nvlink_visits": i_nvl,
        "interleaved_wqe_count": i_wqe,
    }
    e3_pass = e3_obs == e3_exp

    # B2: 4-rank ring (0, 1, 2, 3) across 0, 2, and 4 cross-node ring edges
    p_1node, f_1node = _custom_manifest_pair((("host-solo", (0, 1, 2, 3), 1),))
    p_2node_contig, f_2node_contig = _custom_manifest_pair(
        (("host-a", (0, 1), 1), ("host-b", (2, 3), 1))
    )
    p_2node_alt, f_2node_alt = _custom_manifest_pair(
        (("host-a", (0, 2), 1), ("host-b", (1, 3), 1))
    )
    b2_0 = _run_locality_ring(p_1node, f_1node, (0, 1, 2, 3), 4_194_304)
    b2_2 = _run_locality_ring(
        p_2node_contig, f_2node_contig, (0, 1, 2, 3), 4_194_304
    )
    b2_4 = _run_locality_ring(
        p_2node_alt, f_2node_alt, (0, 1, 2, 3), 4_194_304
    )
    b2_1_ok = b2_0[0] < b2_2[0] < b2_4[0]
    b2_2_ok = [b2_0[1], b2_2[1], b2_4[1]] == [0, 12, 24] and [
        b2_0[2],
        b2_2[2],
        b2_4[2],
    ] == [24, 12, 0]
    b2_3_ok = b2_0[3] == b2_2[3] == b2_4[3] == 2 * 3 * 4_194_304

    # --- E4 + G4 + B3: Exact ring remainder chunking ---
    byte_conservation_ok = True
    p_4x1, f_4x1 = _custom_manifest_pair(
        tuple((f"node-{i}", (i,), 1) for i in range(4))
    )
    prof_4x1 = CoarseDeviceProfile.from_manifests(
        p_4x1,
        f_4x1,
        rnic_rate_bps=8_000_000_000,
        allow_ring_remainder_chunking=True,
    )

    def _run_ring_case(
        prof: CoarseDeviceProfile, ranks: tuple[int, ...], payload_bytes: int
    ) -> tuple[int, int, int, list[list[int]]]:
        nonlocal byte_conservation_ok
        rt = CoarseDeviceRuntime(prof)
        g = ExecutionGraph(
            f"ring-{len(ranks)}-{payload_bytes}",
            0,
            0,
            (
                ExecutionOperation(
                    "ring",
                    ranks[0],
                    "nccl",
                    CollectiveWork(
                        "all-reduce", ranks, payload_bytes, "ring", "tp"
                    ),
                ),
            ),
        )
        res = rt.execute(g)
        assert rt.last_report is not None
        wire_bytes = sum(w.payload_bytes for w in rt.last_report.wqes)
        expected_wire = 2 * (len(ranks) - 1) * payload_bytes
        comp_events = [
            ev
            for ev in res.events
            if ev.operation_id == "ring"
            and ev.phase is EventPhase.COMPLETED
            and ev.subject_object_id is None
        ]
        if (
            wire_bytes != expected_wire
            or len(comp_events) != 1
            or comp_events[0].completed_bytes != payload_bytes
        ):
            byte_conservation_ok = False
        part_ts = [
            [r, ts]
            for r, ts in rt.last_report.operations[0].participant_completed_at_ps
        ]
        return res.completed_at_ps, len(rt.last_report.wqes), wire_bytes, part_ts

    r_b0 = _run_ring_case(prof_4x1, (0, 1, 2, 3), 0)
    r_b1 = _run_ring_case(prof_4x1, (0, 1, 2, 3), 1)
    r_b3 = _run_ring_case(prof_4x1, (0, 1, 2, 3), 3)
    r_b4 = _run_ring_case(prof_4x1, (0, 1, 2, 3), 4)
    r_b7 = _run_ring_case(prof_4x1, (0, 1, 2, 3), 7)
    r_b9 = _run_ring_case(prof_4x1, (0, 1, 2, 3), 9)
    e4_exp = frozen["exact_oracles"][
        "E4_ring_remainder_chunking_exact_conservation_and_makespan"
    ]
    e4_obs = {
        "b0_completed_at_ps": r_b0[0],
        "b0_wire_bytes": r_b0[2],
        "b0_wqe_count": r_b0[1],
        "b1_completed_at_ps": r_b1[0],
        "b1_wire_bytes": r_b1[2],
        "b1_wqe_count": r_b1[1],
        "b3_completed_at_ps": r_b3[0],
        "b3_wire_bytes": r_b3[2],
        "b3_wqe_count": r_b3[1],
        "b4_completed_at_ps": r_b4[0],
        "b4_wire_bytes": r_b4[2],
        "b4_wqe_count": r_b4[1],
        "b7_completed_at_ps": r_b7[0],
        "b7_wire_bytes": r_b7[2],
        "b7_wqe_count": r_b7[1],
        "b9_completed_at_ps": r_b9[0],
        "b9_participant_completed_at_ps": r_b9[3],
        "b9_wire_bytes": r_b9[2],
        "b9_wqe_count": r_b9[1],
    }
    e4_pass = e4_obs == e4_exp

    # B3: Remainder boundary sweeps across W in {3, 5, 8} + GOAL/CollectivePlan parity
    b3_monotone_ok = True
    b3_plateau_ok = True
    b3_step_jump_ok = True
    b3_goal_and_plan_parity_ok = True
    for w in (3, 5, 8):
        p_w, f_w = _custom_manifest_pair(
            tuple((f"node-{i}", (i,), 1) for i in range(w))
        )
        prof_w = CoarseDeviceProfile.from_manifests(
            p_w,
            f_w,
            rnic_rate_bps=8_000_000_000,
            allow_ring_remainder_chunking=True,
        )
        ranks_w = tuple(range(w))
        jcts: dict[int, int] = {}
        for payload in range(3 * w + 2):
            jct_ps, _, _, _ = _run_ring_case(prof_w, ranks_w, payload)
            jcts[payload] = jct_ps
            if payload > 0 and jcts[payload] < jcts[payload - 1]:
                b3_monotone_ok = False
            g_proj = ExecutionGraph(
                f"goal-{w}-{payload}",
                0,
                0,
                (
                    ExecutionOperation(
                        "ring",
                        0,
                        "nccl",
                        CollectiveWork("all-reduce", ranks_w, payload, "ring"),
                    ),
                ),
            )
            proj = project_execution_graph_goal(
                g_proj,
                num_goal_ranks=w,
                allow_ring_remainder_chunking=True,
            )
            goal_msgs = [
                (m.source_rank, m.destination_rank, m.tag, m.payload_bytes)
                for art in proj.artifacts
                for m in art.trace.messages
            ]
            planned = plan_execution_graph_collectives(
                g_proj, allow_ring_remainder_chunking=True
            )
            rt_plan = CoarseDeviceRuntime(prof_w)
            rt_plan.execute(planned)
            rt_unplanned = CoarseDeviceRuntime(prof_w)
            rt_unplanned.execute(g_proj)
            assert rt_plan.last_report is not None
            assert rt_unplanned.last_report is not None
            unplanned_wqes = [
                (wqe.source_rank, wqe.destination_rank, wqe.goal_tag, wqe.payload_bytes)
                for wqe in rt_unplanned.last_report.wqes
            ]
            plan_wqes = [
                (wqe.source_rank, wqe.destination_rank, wqe.goal_tag, wqe.payload_bytes)
                for wqe in rt_plan.last_report.wqes
            ]
            if goal_msgs != unplanned_wqes or plan_wqes != unplanned_wqes:
                b3_goal_and_plan_parity_ok = False
        for k in (0, 1, 2):
            expected_plateau_ps = 2 * (w - 1) * (k + 1) * 1_000
            for payload in range(k * w + 1, (k + 1) * w + 1):
                if jcts[payload] != expected_plateau_ps:
                    b3_plateau_ok = False
            if jcts[k * w + 1] <= jcts[k * w]:
                b3_step_jump_ok = False

    b3_1_ok = b3_monotone_ok
    b3_2_ok = b3_plateau_ok
    b3_3_ok = b3_step_jump_ok
    b3_4_ok = b3_goal_and_plan_parity_ok

    # --- E5 + G5 + B4: Wide GOAL tag allocation & collective overlap avoidance ---
    tag_uniqueness_ok = True
    p_wide = declared_manifest(tp=8, dp=257, nodes=257, gpus_per_node=8)
    f_wide = declared_shared_nic_fabric(p_wide, gpus_per_nic=1)
    prof_wide = CoarseDeviceProfile.from_manifests(
        p_wide,
        f_wide,
        rnic_rate_bps=400_000_000_000,
        allow_ring_remainder_chunking=True,
        allow_wide_goal_tags=True,
    )

    high_rounds = (
        CollectivePlanRound(0, 1_001_500, "tp:round-0"),
        CollectivePlanRound(1, 1_001_501, "tp:round-1"),
    )
    high_extents = (
        CollectivePlanExtent(
            "plan-high:e0", 0, 0, 8, 8, "plan-high:r0:0:s", "plan-high:r0:8:r"
        ),
        CollectivePlanExtent(
            "plan-high:e1", 0, 8, 0, 8, "plan-high:r0:8:s", "plan-high:r0:0:r"
        ),
        CollectivePlanExtent(
            "plan-high:e2", 1, 0, 8, 8, "plan-high:r1:0:s", "plan-high:r1:8:r"
        ),
        CollectivePlanExtent(
            "plan-high:e3", 1, 8, 0, 8, "plan-high:r1:8:s", "plan-high:r1:0:r"
        ),
    )
    high_actions = (
        CollectivePlanAction(
            "plan-high:r0:0:s", 0, CollectivePlanActionKind.SEND, "plan-high:e0"
        ),
        CollectivePlanAction(
            "plan-high:r0:8:r", 8, CollectivePlanActionKind.RECEIVE, "plan-high:e0"
        ),
        CollectivePlanAction(
            "plan-high:r0:8:s", 8, CollectivePlanActionKind.SEND, "plan-high:e1"
        ),
        CollectivePlanAction(
            "plan-high:r0:0:r", 0, CollectivePlanActionKind.RECEIVE, "plan-high:e1"
        ),
        CollectivePlanAction(
            "plan-high:r1:0:s",
            0,
            CollectivePlanActionKind.SEND,
            "plan-high:e2",
            ("plan-high:r0:0:r",),
        ),
        CollectivePlanAction(
            "plan-high:r1:8:r",
            8,
            CollectivePlanActionKind.RECEIVE,
            "plan-high:e2",
            ("plan-high:r0:8:r",),
        ),
        CollectivePlanAction(
            "plan-high:r1:8:s",
            8,
            CollectivePlanActionKind.SEND,
            "plan-high:e3",
            ("plan-high:r0:8:r",),
        ),
        CollectivePlanAction(
            "plan-high:r1:0:r",
            0,
            CollectivePlanActionKind.RECEIVE,
            "plan-high:e3",
            ("plan-high:r0:0:r",),
        ),
    )
    draft_plan = CollectivePlan(
        operation_id="plan-high",
        collective="all-reduce",
        algorithm="ring",
        channel_id="tp",
        rank_order=(0, 8),
        payload_bytes=16,
        pair_payload_bytes=(),
        request_pair_payload_bytes=(),
        rounds=high_rounds,
        actions=high_actions,
        extents=high_extents,
        entry_action_ids=(
            (0, ("plan-high:r0:0:s", "plan-high:r0:0:r")),
            (8, ("plan-high:r0:8:r", "plan-high:r0:8:s")),
        ),
        terminal_action_ids=(
            (0, ("plan-high:r1:0:s", "plan-high:r1:0:r")),
            (8, ("plan-high:r1:8:r", "plan-high:r1:8:s")),
        ),
        integrity_sha256="0" * 64,
    )
    high_plan = replace(
        draft_plan,
        integrity_sha256=collective_plan_integrity_sha256(draft_plan),
    )
    g_e5 = ExecutionGraph(
        "wide-tags-e5",
        0,
        0,
        (
            ExecutionOperation(
                "plan-high",
                0,
                "nccl",
                CollectiveWork("all-reduce", (0, 8), 16, "ring", "tp"),
            ),
            ExecutionOperation(
                "ctrl-1500",
                0,
                "ctrl",
                ControlWork(
                    "fanout-a",
                    destination_ranks=tuple(range(8, 1508)),
                    payload_bytes=64,
                    mode=ControlMode.SYNCHRONOUS,
                ),
                depends_on=("plan-high",),
            ),
            ExecutionOperation(
                "ctrl-2048",
                0,
                "ctrl",
                ControlWork(
                    "fanout-b",
                    destination_ranks=tuple(range(8, 2056)),
                    payload_bytes=64,
                    mode=ControlMode.SYNCHRONOUS,
                ),
                depends_on=("ctrl-1500",),
            ),
        ),
        collective_plans=(high_plan,),
    )
    rt_e5 = CoarseDeviceRuntime(prof_wide)
    rt_e5.execute(g_e5)
    assert rt_e5.last_report is not None
    e5_coll_tags = list(
        collective_goal_tags(g_e5, base_tag=1000, allow_wide_goal_tags=True)[
            "plan-high"
        ]
    )
    e5_bases = control_goal_tag_bases(
        g_e5, base_tag=1000, allow_wide_goal_tags=True
    )
    ctrl_1500_tags = [
        w.goal_tag
        for w in rt_e5.last_report.wqes
        if w.operation_id == "ctrl-1500"
    ]
    ctrl_2048_tags = [
        w.goal_tag
        for w in rt_e5.last_report.wqes
        if w.operation_id == "ctrl-2048"
    ]
    all_ctrl_tags = ctrl_1500_tags + ctrl_2048_tags
    dup_ctrl_tags = len(all_ctrl_tags) - len(set(all_ctrl_tags))
    coll_ctrl_overlap = len(set(e5_coll_tags) & set(all_ctrl_tags))
    distinct_all_tags = len({w.goal_tag for w in rt_e5.last_report.wqes})
    if dup_ctrl_tags != 0 or coll_ctrl_overlap != 0:
        tag_uniqueness_ok = False
    e5_exp = frozen["exact_oracles"][
        "E5_wide_goal_tag_allocation_and_collective_overlap_avoidance"
    ]
    e5_obs = {
        "collective_tags": e5_coll_tags,
        "collective_vs_control_tag_overlap": coll_ctrl_overlap,
        "control_region_start": e5_bases[0],
        "ctrl_1500_first_tag": ctrl_1500_tags[0],
        "ctrl_1500_last_tag": ctrl_1500_tags[-1],
        "ctrl_2048_first_tag": ctrl_2048_tags[0],
        "ctrl_2048_last_tag": ctrl_2048_tags[-1],
        "distinct_goal_tag_count": distinct_all_tags,
        "duplicate_control_tags": dup_ctrl_tags,
        "total_wqe_count": len(rt_e5.last_report.wqes),
    }
    e5_pass = e5_obs == e5_exp

    # B4: Fanout sweep {512, 1024, 1025, 1536, 2048} adjacent to multi-round ring collective
    fanouts = (512, 1024, 1025, 1536, 2048)
    b4_jcts: dict[int, int] = {}
    b4_bounded_identity_ok = True
    for fan in fanouts:
        g_b4 = ExecutionGraph(
            f"b4-fan-{fan}",
            0,
            0,
            (
                ExecutionOperation(
                    "ring-pre",
                    0,
                    "nccl",
                    CollectiveWork("all-reduce", (0, 8, 16, 24), 4096, "ring"),
                ),
                ExecutionOperation(
                    "ctrl-main",
                    0,
                    "ctrl",
                    ControlWork(
                        "fan",
                        destination_ranks=tuple(range(8, 8 + fan)),
                        payload_bytes=4096,
                        mode=ControlMode.SYNCHRONOUS,
                    ),
                    depends_on=("ring-pre",),
                ),
                ExecutionOperation(
                    "ctrl-follow",
                    0,
                    "ctrl",
                    ControlWork(
                        "follow",
                        destination_ranks=(8, 16, 24),
                        payload_bytes=4096,
                        mode=ControlMode.SYNCHRONOUS,
                    ),
                    depends_on=("ctrl-main",),
                ),
            ),
        )
        rt_b4 = CoarseDeviceRuntime(prof_wide)
        res_b4 = rt_b4.execute(g_b4)
        assert rt_b4.last_report is not None
        b4_jcts[fan] = res_b4.completed_at_ps
        c_tags = set(
            collective_goal_tags(g_b4, allow_wide_goal_tags=True)["ring-pre"]
        )
        k_tags = [
            w.goal_tag
            for w in rt_b4.last_report.wqes
            if w.operation_id != "ring-pre"
        ]
        if len(k_tags) != len(set(k_tags)) or (c_tags & set(k_tags)):
            tag_uniqueness_ok = False
        if fan <= CONTROL_GOAL_TAG_STRIDE:
            prof_off = replace(prof_wide, allow_wide_goal_tags=False)
            rt_off = CoarseDeviceRuntime(prof_off)
            res_off = rt_off.execute(g_b4)
            assert rt_off.last_report is not None
            if (
                execution_result_to_json(res_b4)
                != execution_result_to_json(res_off)
                or rt_b4.last_report.wqes != rt_off.last_report.wqes
            ):
                b4_bounded_identity_ok = False

    per_dest_ps = _run_shared_nic_control(4, 1)[0] // 256  # 4096 B at 400G = 81920 ps
    b4_1_ok = (
        b4_jcts[512]
        < b4_jcts[1024]
        < b4_jcts[1025]
        < b4_jcts[1536]
        < b4_jcts[2048]
        and (b4_jcts[1025] - b4_jcts[1024]) == per_dest_ps
    )
    b4_2_ok = b4_bounded_identity_ok
    b4_3_ok = tag_uniqueness_ok
    sampled_max_rss = max(sampled_max_rss, _current_rss_bytes())

    # --- R1..R8 + G3: Refusal controls and preflight immutability ---
    preflight_immutability_ok = True

    r1_ok = _expect_raise(
        ValueError,
        "exactly eight GPUs",
        lambda: CoarseDeviceProfile(gpus_per_node=4),
    ) and _expect_raise(
        ValueError,
        "exactly eight RNICs",
        lambda: CoarseDeviceProfile(rnics_per_node=4),
    )

    def _check_runtime_rejected_unmutated(
        rt: CoarseDeviceRuntime,
        bk: RequestBookkeeper,
        prev_wqe_len: int,
        prev_bk_len: int,
        prev_report: Any,
        graph: ExecutionGraph,
        substr: str,
    ) -> bool:
        nonlocal preflight_immutability_ok
        ok = _expect_raise(
            ValueError,
            substr,
            lambda: rt.execute(graph, bookkeeping=bk),
        )
        assert rt.bypass_ledger is not None
        unmutated = (
            rt.last_report is prev_report
            and len(rt.bypass_ledger.records) == prev_wqe_len
            and len(bk.snapshot().entries) == prev_bk_len
        )
        if not unmutated:
            preflight_immutability_ok = False
        return ok and unmutated

    rt_guard = CoarseDeviceRuntime(
        CoarseDeviceProfile(hbm_rate_bps=64_000_000_000_000),
        kv_pools=[KvPoolSpec("kv:0", 2_097_152, 16, 8)],
    )
    bk_guard = RequestBookkeeper()
    rt_guard.execute(
        ExecutionGraph(
            "seed-ok",
            0,
            0,
            (
                ExecutionOperation(
                    "kv-alloc",
                    0,
                    "kv",
                    KvCacheWork(
                        KvCacheAction.ALLOCATE,
                        "kv:0",
                        request_id="req-seed",
                        block_ids=("b0",),
                    ),
                ),
                ExecutionOperation(
                    "ctrl-seed",
                    0,
                    "ctrl",
                    ControlWork("seed", (8,), 64, ControlMode.SYNCHRONOUS),
                    depends_on=("kv-alloc",),
                ),
            ),
        ),
        bookkeeping=bk_guard,
    )
    assert rt_guard.bypass_ledger is not None
    seed_wqes = len(rt_guard.bypass_ledger.records)
    seed_bk = len(bk_guard.snapshot().entries)
    seed_rep = rt_guard.last_report

    r2_ok = all(
        _check_runtime_rejected_unmutated(
            rt_guard,
            bk_guard,
            seed_wqes,
            seed_bk,
            seed_rep,
            ExecutionGraph(
                f"bad-ring-{bad_b}",
                1,
                0,
                (
                    ExecutionOperation(
                        "ring",
                        0,
                        "nccl",
                        CollectiveWork(
                            "all-reduce", (0, 1, 2, 3), bad_b, "ring"
                        ),
                    ),
                ),
            ),
            "CORE-16",
        )
        for bad_b in (0, 1, 3, 7)
    )

    g_1025 = ExecutionGraph(
        "bad-ctrl-1025",
        1,
        0,
        (
            ExecutionOperation(
                "ctrl",
                0,
                "ctrl",
                ControlWork(
                    "wide",
                    tuple(range(1, 1026)),
                    64,
                    ControlMode.SYNCHRONOUS,
                ),
            ),
        ),
    )
    g_overlap = replace(g_e5, operations=(g_e5.operations[0],))
    r3_ok = _check_runtime_rejected_unmutated(
        rt_guard,
        bk_guard,
        seed_wqes,
        seed_bk,
        seed_rep,
        g_1025,
        "at most 1024 destinations",
    ) and _check_runtime_rejected_unmutated(
        rt_guard,
        bk_guard,
        seed_wqes,
        seed_bk,
        seed_rep,
        g_overlap,
        "overlap the control-tag range",
    )

    assert rt_guard.kv_ledger is not None
    if rt_guard.kv_ledger.block_state("kv:0", "b0") is not KvBlockState.LIVE:
        preflight_immutability_ok = False

    p_small = declared_manifest(tp=4, dp=1, nodes=1, gpus_per_node=4)
    f_small = declared_shared_nic_fabric(p_small, gpus_per_nic=1)
    p_mismatch = declared_manifest(tp=4, dp=2, nodes=2, gpus_per_node=4)
    r4_ok = (
        _expect_raise(
            ValueError,
            "requires both placement_manifest and fabric_manifest",
            lambda: CoarseDeviceProfile(placement_manifest=p_small),
        )
        and _expect_raise(
            ValueError,
            "requires both placement_manifest and fabric_manifest",
            lambda: CoarseDeviceProfile(fabric_manifest=f_small),
        )
        and _expect_raise(
            ValueError,
            "equal the placement rank set",
            lambda: CoarseDeviceProfile.from_manifests(p_mismatch, f_small),
        )
    )

    bad_host_placement = PlacementManifest(
        ranks=[RankPlacement(global_rank=r, hostname="wrong-host", local_rank=r) for r in range(4)],
        source="declared",
    )
    unserved_fabric = FabricTopologyManifest(
        nodes=[
            FabricNodePlacement(
                node_id="node-0",
                pool_role="declared",
                gpus=f_small.nodes[0].gpus,
                nics=(
                    *f_small.nodes[0].nics,
                    NicFabricPlacement(
                        nic_id="node-0:nic-orphan",
                        node_id="node-0",
                        fabric_location="node-0/nic-orphan",
                        affine_gpu_rank=0,
                    ),
                ),
            )
        ],
        goal_rank_mapping="unique-nic",
    )
    r5_ok = _expect_raise(
        ValueError,
        "disagrees with the placement host",
        lambda: CoarseDeviceProfile.from_manifests(bad_host_placement, f_small),
    ) and _expect_raise(
        ValueError,
        "serves no GPU",
        lambda: CoarseDeviceProfile.from_manifests(p_small, unserved_fabric),
    )

    rt_manifest = CoarseDeviceRuntime(
        CoarseDeviceProfile.from_manifests(p_small, f_small)
    )
    bk_manifest = RequestBookkeeper()
    r6_ok = _check_runtime_rejected_unmutated(
        rt_manifest,
        bk_manifest,
        0,
        0,
        None,
        ExecutionGraph(
            "unmapped-rank",
            0,
            0,
            (
                ExecutionOperation(
                    "ctrl",
                    0,
                    "ctrl",
                    ControlWork("bad-dest", (99,), 64, ControlMode.SYNCHRONOUS),
                ),
            ),
        ),
        "absent from the configured placement and fabric manifests",
    )

    prof_near_max = CoarseDeviceProfile.from_manifests(
        p_8x8,
        f_8x8,
        goal_base_tag=MAX_GOAL_TAG - CONTROL_GOAL_TAG_OFFSET - 2,
        allow_wide_goal_tags=True,
    )
    rt_near_max = CoarseDeviceRuntime(prof_near_max)
    bk_near_max = RequestBookkeeper()
    r7_ok = _check_runtime_rejected_unmutated(
        rt_near_max,
        bk_near_max,
        0,
        0,
        None,
        ExecutionGraph(
            "tag-overflow",
            0,
            0,
            (
                ExecutionOperation(
                    "ctrl-ovf",
                    0,
                    "ctrl",
                    ControlWork(
                        "ovf",
                        (8, 9, 10, 11, 12),
                        64,
                        ControlMode.SYNCHRONOUS,
                    ),
                ),
            ),
        ),
        "32-bit unsigned tag limit",
    )

    r8_ok = _expect_raise(
        ValueError,
        "gpus_per_node disagrees with manifest",
        lambda: CoarseDeviceProfile.from_manifests(
            p_small, f_small, gpus_per_node=8
        ),
    ) and _expect_raise(
        ValueError,
        "rnics_per_node disagrees with manifest",
        lambda: CoarseDeviceProfile.from_manifests(
            p_small, f_small, rnics_per_node=8
        ),
    )

    # Extra ring_shard_bytes sanity check
    for w_chk in (2, 3, 4, 7):
        for b_chk in (0, 1, 2, 5, 11, 16):
            for rnd in range(2 * (w_chk - 1)):
                if (
                    sum(
                        ring_shard_bytes(b_chk, w_chk, idx, rnd)
                        for idx in range(w_chk)
                    )
                    != b_chk
                ):
                    byte_conservation_ok = False

    wall_seconds = round(time.monotonic() - started_wall, 3)
    sampled_max_rss = max(sampled_max_rss, _current_rss_bytes())

    g3_ok = preflight_immutability_ok
    g4_ok = byte_conservation_ok
    g5_ok = tag_uniqueness_ok
    g6_ok = (
        wall_seconds <= float(frozen["limits"]["wall_seconds"])
        and sampled_max_rss <= int(frozen["limits"]["max_current_rss_bytes"])
    )

    fatal_guards = {
        "G1_preregistration_lineage_and_hashes": g1_ok,
        "G2_core4_baseline_and_default_off_preservation": g2_ok,
        "G3_preflight_immutability_on_rejected_manifests_and_graphs": g3_ok,
        "G4_ring_remainder_exact_wire_byte_conservation": g4_ok,
        "G5_global_goal_tag_uniqueness_across_collective_and_control": g5_ok,
        "G6_host_wall_and_memory_envelope": g6_ok,
    }
    exact_oracles = {
        "E1_manifest_8x8_and_opt_in_core4_equivalence": {
            "expected": e1_exp,
            "observed": e1_obs,
            "passed": e1_pass,
        },
        "E2_shared_nic_vs_dedicated_nic_manifest_contention": {
            "expected": e2_exp,
            "observed": e2_obs,
            "passed": e2_pass,
        },
        "E3_non_arithmetic_interleaved_rank_manifest_locality": {
            "expected": e3_exp,
            "observed": e3_obs,
            "passed": e3_pass,
        },
        "E4_ring_remainder_chunking_exact_conservation_and_makespan": {
            "expected": e4_exp,
            "observed": e4_obs,
            "passed": e4_pass,
        },
        "E5_wide_goal_tag_allocation_and_collective_overlap_avoidance": {
            "expected": e5_exp,
            "observed": e5_obs,
            "passed": e5_pass,
        },
    }
    behavioral_instances = {
        "B1.1_shared_nic_ladder_makespan_strictly_increases": {
            "jcts_ps": [row[0] for row in b1_ladder],
            "passed": b1_1_ok,
        },
        "B1.2_shared_nic_ladder_queue_wait_strictly_increases": {
            "sum_visit_waits_ps": [row[1] for row in b1_ladder],
            "passed": b1_2_ok,
        },
        "B1.3_shared_nic_ladder_active_source_rnics_halve": {
            "distinct_rnics": [row[2] for row in b1_ladder],
            "passed": b1_3_ok,
        },
        "B2.1_locality_shift_makespan_increases_with_cross_node_edges": {
            "jcts_ps": [b2_0[0], b2_2[0], b2_4[0]],
            "passed": b2_1_ok,
        },
        "B2.2_locality_shift_trades_nvlink_visits_for_rnic_wqes": {
            "nvlink_visits": [b2_0[2], b2_2[2], b2_4[2]],
            "wqe_counts": [b2_0[1], b2_2[1], b2_4[1]],
            "passed": b2_2_ok,
        },
        "B2.3_locality_shift_conserves_total_ring_service_bytes": {
            "total_media_bytes": [b2_0[3], b2_2[3], b2_4[3]],
            "passed": b2_3_ok,
        },
        "B3.1_ring_remainder_sweep_monotone_nondecreasing_makespan": {
            "passed": b3_1_ok,
        },
        "B3.2_ring_remainder_sweep_exact_ceiling_plateaus": {
            "passed": b3_2_ok,
        },
        "B3.3_ring_remainder_sweep_strict_step_increase_at_multiples": {
            "passed": b3_3_ok,
        },
        "B3.4_ring_remainder_runtime_goal_and_collective_plan_parity": {
            "passed": b3_4_ok,
        },
        "B4.1_wide_control_fanout_linear_source_rnic_scaling": {
            "jcts_ps": b4_jcts,
            "passed": b4_1_ok,
        },
        "B4.2_bounded_fanout_wide_opt_in_byte_identical_to_off_path": {
            "passed": b4_2_ok,
        },
        "B4.3_adjacent_collective_and_wide_control_zero_tag_collision": {
            "passed": b4_3_ok,
        },
    }
    refusal_controls = {
        "R1_default_profile_rejects_non_8x8_without_manifests": r1_ok,
        "R2_default_off_path_rejects_zero_subrank_and_nondivisible_ring_payloads": r2_ok,
        "R3_default_off_path_rejects_control_fanout_above_1024_and_collective_tag_overlap": r3_ok,
        "R4_manifest_profile_rejects_missing_half_or_rank_set_mismatch": r4_ok,
        "R5_manifest_profile_rejects_host_disagreement_or_unserved_nic": r5_ok,
        "R6_runtime_preflight_rejects_unmapped_graph_rank_without_state_mutation": r6_ok,
        "R7_wide_goal_tags_reject_uint32_tag_overflow_before_state_mutation": r7_ok,
        "R8_manifest_profile_rejects_inconsistent_explicit_width_knobs": r8_ok,
    }

    guards_passed = sum(1 for v in fatal_guards.values() if v)
    oracles_passed = sum(1 for v in exact_oracles.values() if v["passed"])
    behavioral_passed = sum(
        1 for v in behavioral_instances.values() if v["passed"]
    )
    refusals_passed = sum(1 for v in refusal_controls.values() if v)
    all_ok = (
        guards_passed == len(fatal_guards)
        and oracles_passed == len(exact_oracles)
        and behavioral_passed == len(behavioral_instances)
        and refusals_passed == len(refusal_controls)
    )

    results_payload = {
        "behavioral_instances": behavioral_instances,
        "calibration_claim": False,
        "denominators": {
            "behavioral_instances": {
                "passed": behavioral_passed,
                "total": len(behavioral_instances),
            },
            "exact_oracles": {
                "passed": oracles_passed,
                "total": len(exact_oracles),
            },
            "fatal_guards": {
                "passed": guards_passed,
                "total": len(fatal_guards),
            },
            "refusal_controls": {
                "passed": refusals_passed,
                "total": len(refusal_controls),
            },
        },
        "exact_oracles": exact_oracles,
        "expectations_commit": freeze_commit,
        "expectations_sha256": {
            rel_json: json_sha_disk,
            rel_md: md_sha_disk,
        },
        "fatal_guards": fatal_guards,
        "head_commit": head_commit,
        "host_envelope": {
            "max_current_rss_bytes": sampled_max_rss,
            "wall_seconds": wall_seconds,
        },
        "refusal_controls": refusal_controls,
        "schema": "simllm-coarse-profile-and-expansion-results-v1",
        "tasks": ["CORE-14", "CORE-16"],
        "verdict": "PASS" if all_ok else "FAIL",
    }
    summary_payload = {
        "denominators": results_payload["denominators"],
        "expectations_commit": freeze_commit,
        "head_commit": head_commit,
        "host_envelope": results_payload["host_envelope"],
        "tasks": ["CORE-14", "CORE-16"],
        "verdict": results_payload["verdict"],
    }
    (output_dir / "results.json").write_text(
        json.dumps(results_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    if not all_ok:
        raise SystemExit(
            f"CORE-14/CORE-16 study failed: {json.dumps(summary_payload, sort_keys=True)}"
        )
    return results_payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Fresh external directory for scored study outputs.",
    )
    args = parser.parse_args()
    run_campaign(args.output_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
