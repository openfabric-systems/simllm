"""Execute the pre-registered COMP-14 optional NCCL collective algorithm builders study."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from simllm.compute import (
    NCCL_RING_EGRESS_IMPLEMENTATION,
    CtaTrace,
    GpuArchitectureProfile,
    GpuCalibrationProfile,
    GpuModelProvenance,
    GpuTask,
    GpuTaskKind,
    KernelLaunch,
    MemoryHierarchyProfile,
    MemorySpace,
    NvlinkProfile,
    PipelineKind,
    PipelineProfile,
    SassInstruction,
    SassWarpTrace,
    SmSchedulerModel,
    WarpSchedulerPolicy,
    nccl_allgather_egress_bytes,
    nccl_alltoall_egress_bytes,
    nccl_btree_neighbors,
    nccl_collective_egress_bytes,
    nccl_collective_launch,
    nccl_collective_task,
    nccl_reducescatter_egress_bytes,
    nccl_ring_allreduce_launch,
    nccl_ring_allreduce_task,
    nccl_ring_egress_bytes,
    nccl_tree_egress_bytes,
)

HERE = Path(__file__).resolve().parent
FREEZE_COMMIT = "715e7f54b6be66f9c4133b27d9668634956fc5af"
EXPECTED_JSON_SHA256 = "0d8ece5f95fce6bbdb044be65c397af6e91a9cc4ce313079214c72384316c251"
EXPECTED_MD_SHA256 = "db8de9efe43030f46cd9eee8d2a4c891ab67b5af2d300c109743f2beac50e412"


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def build_architecture(arch_cfg: dict, *, nvlink_bw: float | None = None) -> GpuArchitectureProfile:
    bw = float(arch_cfg["nvlink_bandwidth_bytes_per_cycle"] if nvlink_bw is None else nvlink_bw)
    profile_id = f"comp14-synthetic-nv{bw:g}"
    calibration = GpuCalibrationProfile(
        calibration_id=f"{profile_id}-cal",
        target_architecture_profile_id=profile_id,
        provenance=GpuModelProvenance(
            source="synthetic COMP-14 study fixture, no silicon claim",
            version="1",
            gpu="comp14-synthetic",
            created="2026-12-30",
        ),
        core_clock_hz=int(arch_cfg["clock_mhz"]) * 1_000_000,
        target_memory_clock_hz=None,
        pipelines=(
            PipelineProfile(
                kind=PipelineKind.ALU,
                opcodes=("ALU",),
                latency_cycles=int(arch_cfg["alu_latency_cycles"]),
                issue_width_per_sm=int(arch_cfg["throughput_lanes"]),
                initiation_interval_cycles=1,
            ),
            PipelineProfile(
                kind=PipelineKind.LOAD_STORE,
                opcodes=("LDG", "STG"),
                latency_cycles=int(arch_cfg["load_store_latency_cycles"]),
                issue_width_per_sm=int(arch_cfg["throughput_lanes"]),
            ),
        ),
        memory=MemoryHierarchyProfile(
            hbm_latency_cycles=int(arch_cfg["hbm_latency_cycles"]),
            hbm_bandwidth_bytes_per_cycle=float(arch_cfg["hbm_bandwidth_bytes_per_cycle"]),
            l2_latency_cycles=20,
            l1_latency_cycles=10,
            shared_latency_cycles=5,
        ),
        nvlink=NvlinkProfile(
            latency_cycles=int(arch_cfg["nvlink_latency_cycles"]),
            bandwidth_bytes_per_cycle=bw,
        ),
        copy_engines=(),
        warp_scheduler_policy=WarpSchedulerPolicy.LOOSE_ROUND_ROBIN,
        relative_uncertainty=0.0,
    )
    shared = int(arch_cfg["shared_memory_per_sm_bytes"])
    return GpuArchitectureProfile(
        profile_id=profile_id,
        gpu_name="comp14-synthetic",
        sm_count=int(arch_cfg["sm_count"]),
        warp_size=32,
        scheduler_count_per_sm=int(arch_cfg["issue_budget_per_cycle"]),
        dispatch_width_per_scheduler=1,
        max_blocks_per_sm=int(arch_cfg["max_blocks_per_sm"]),
        max_warps_per_sm=int(arch_cfg["max_warps_per_sm"]),
        max_threads_per_sm=int(arch_cfg["max_warps_per_sm"]) * 32,
        max_threads_per_block=1_024,
        registers_per_sm=int(arch_cfg["max_registers_per_sm"]),
        max_registers_per_thread=int(arch_cfg["max_registers_per_thread"]),
        register_allocation_granularity_per_warp=1,
        shared_memory_per_sm=shared,
        max_static_shared_memory_per_block=shared,
        max_shared_memory_per_block=shared,
        shared_memory_allocation_granularity=1,
        calibration=calibration,
        aliases=(),
    )


def build_compute_task(task_id: str = "compute-bg") -> GpuTask:
    ins = tuple(
        SassInstruction(opcode="ALU", pipeline=PipelineKind.ALU) for _ in range(128)
    )
    launch = KernelLaunch(
        implementation_id="comp14-alu-2x128",
        trace_id="comp14-alu-2x128-trace",
        grid_blocks=2,
        threads_per_block=32,
        registers_per_thread=0,
        static_shared_memory_bytes=0,
        dynamic_shared_memory_bytes=0,
        cta_traces=(
            CtaTrace(
                trace_class_id="comp14-alu-cta",
                block_ids=(0, 1),
                warp_traces=(SassWarpTrace(warp_id=0, instructions=ins),),
            ),
        ),
    )
    return GpuTask(task_id=task_id, kind=GpuTaskKind.COMPUTE, launch=launch)


def build_memory_task(task_id: str = "memory-bg") -> GpuTask:
    ins = tuple(
        SassInstruction(
            opcode="LDG",
            pipeline=PipelineKind.LOAD_STORE,
            memory_space=MemorySpace.HBM,
            requested_bytes=64,
            transacted_bytes=64,
        )
        for _ in range(16)
    )
    launch = KernelLaunch(
        implementation_id="comp14-mem-2x16",
        trace_id="comp14-mem-2x16-trace",
        grid_blocks=2,
        threads_per_block=32,
        registers_per_thread=0,
        static_shared_memory_bytes=0,
        dynamic_shared_memory_bytes=0,
        cta_traces=(
            CtaTrace(
                trace_class_id="comp14-mem-cta",
                block_ids=(0, 1),
                warp_traces=(SassWarpTrace(warp_id=0, instructions=ins),),
            ),
        ),
    )
    return GpuTask(task_id=task_id, kind=GpuTaskKind.MEMORY, launch=launch)


def check_double_buffered_trace(launch: KernelLaunch) -> bool:
    ins = launch.cta_traces[0].warp_traces[0].instructions
    if len(ins) >= 5:
        if [i.opcode for i in ins[:5]] != ["LDG", "LDG", "STG", "LDG", "STG"]:
            return False
        if (
            ins[0].destination_registers != ("r0",)
            or ins[1].destination_registers != ("r1",)
            or ins[2].source_registers != ("r0",)
            or ins[3].destination_registers != ("r0",)
            or ins[4].source_registers != ("r1",)
        ):
            return False
    return True


def write_csv(output: Path, filename: str, rows: list[dict]) -> None:
    with (output / filename).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if lf_sha256(HERE / "expectations.json") != EXPECTED_JSON_SHA256:
        raise RuntimeError("expectations.json drifted from freeze commit")
    if lf_sha256(HERE / "expectations.md") != EXPECTED_MD_SHA256:
        raise RuntimeError("expectations.md drifted from freeze commit")

    cfg = json.loads((HERE / "expectations.json").read_text())
    arch = build_architecture(cfg["architecture"])
    arch_half = build_architecture(
        cfg["architecture"],
        nvlink_bw=float(cfg["architecture"]["nvlink_half_bandwidth_bytes_per_cycle"]),
    )
    model = SmSchedulerModel(arch)
    model_half = SmSchedulerModel(arch_half)
    nvlink_bw = int(cfg["architecture"]["nvlink_bandwidth_bytes_per_cycle"])
    nvlink_lat = int(cfg["architecture"]["nvlink_latency_cycles"])

    guards: dict[str, bool] = {}
    exact: dict[str, bool] = {}
    behavioral: dict[str, bool] = {}
    refusals: dict[str, bool] = {}

    # G1 & E1: Ring baseline identity across 24 isolated cells + 4 concurrent task orders.
    id_cfg = cfg["identity_grid"]
    g1_ok = True
    for payload in id_cfg["payloads_bytes"]:
        for world in id_cfg["world_sizes"]:
            for warps in id_cfg["warps_per_channel"]:
                direct = nccl_ring_allreduce_launch(
                    payload_bytes=payload,
                    world_size=world,
                    channels=id_cfg["channels"],
                    chunk_bytes=id_cfg["chunk_bytes"],
                    warps_per_channel=warps,
                )
                omitted = nccl_collective_launch(
                    payload_bytes=payload,
                    world_size=world,
                    channels=id_cfg["channels"],
                    chunk_bytes=id_cfg["chunk_bytes"],
                    warps_per_channel=warps,
                )
                explicit = nccl_collective_launch(
                    collective="all-reduce",
                    algorithm="ring",
                    payload_bytes=payload,
                    world_size=world,
                    channels=id_cfg["channels"],
                    chunk_bytes=id_cfg["chunk_bytes"],
                    warps_per_channel=warps,
                )
                if not (
                    omitted == direct
                    and explicit == direct
                    and omitted.implementation_id.startswith(NCCL_RING_EGRESS_IMPLEMENTATION)
                    and model.estimate(omitted) == model.estimate(direct)
                    and model.estimate(explicit) == model.estimate(direct)
                ):
                    g1_ok = False

    compute_bg = build_compute_task()
    memory_bg = build_memory_task()
    t_direct = nccl_ring_allreduce_task(
        task_id="ring",
        payload_bytes=65_536,
        world_size=2,
        channels=2,
        chunk_bytes=64,
        warps_per_channel=8,
    )
    t_omitted = nccl_collective_task(
        task_id="ring",
        payload_bytes=65_536,
        world_size=2,
        channels=2,
        chunk_bytes=64,
        warps_per_channel=8,
    )
    t_explicit = nccl_collective_task(
        task_id="ring",
        collective="all-reduce",
        algorithm="ring",
        payload_bytes=65_536,
        world_size=2,
        channels=2,
        chunk_bytes=64,
        warps_per_channel=8,
    )
    for pair_d, pair_o, pair_e in (
        ((t_direct, compute_bg), (t_omitted, compute_bg), (t_explicit, compute_bg)),
        ((compute_bg, t_direct), (compute_bg, t_omitted), (compute_bg, t_explicit)),
        ((t_direct, memory_bg), (t_omitted, memory_bg), (t_explicit, memory_bg)),
        ((memory_bg, t_direct), (memory_bg, t_omitted), (memory_bg, t_explicit)),
    ):
        ed = model.estimate_concurrent(pair_d)
        eo = model.estimate_concurrent(pair_o)
        ee = model.estimate_concurrent(pair_e)
        if not (ed == eo == ee):
            g1_ok = False

    guards["G1"] = g1_ok
    exact["E1"] = g1_ok

    # Width sweep across all 5 builders.
    ws_cfg = cfg["width_sweep"]
    w_payload = int(ws_cfg["payload_bytes"])
    w_channels = int(ws_cfg["channels"])
    w_chunk = int(ws_cfg["chunk_bytes"])
    w_warps = int(ws_cfg["warps_per_channel"])
    widths = [int(w) for w in ws_cfg["world_sizes"]]

    sweep_rows: list[dict] = []
    durations: dict[tuple[str, str], dict[int, int]] = {
        tuple(pair): {} for pair in cfg["supported_pairs"]
    }
    g2_ok = True
    g3_ok = True
    seen_impl_ids: set[str] = set()
    seen_trace_ids: set[str] = set()
    g5_ok = True

    for w in widths:
        impl_this_w: set[str] = set()
        trace_this_w: set[str] = set()
        for coll, algo in cfg["supported_pairs"]:
            exp_bytes = nccl_collective_egress_bytes(
                collective=coll,
                algorithm=algo,
                payload_bytes=w_payload,
                world_size=w,
            )
            launch = nccl_collective_launch(
                collective=coll,
                algorithm=algo,
                payload_bytes=w_payload,
                world_size=w,
                channels=w_channels,
                chunk_bytes=w_chunk,
                warps_per_channel=w_warps,
            )
            impl_this_w.add(launch.implementation_id)
            trace_this_w.add(launch.trace_id)
            seen_impl_ids.add(launch.implementation_id)
            seen_trace_ids.add(launch.trace_id)
            if not check_double_buffered_trace(launch):
                g2_ok = False
            est = model.estimate(launch)
            if not (
                est.hbm_transacted_bytes == exp_bytes
                and est.nvlink_transacted_bytes == exp_bytes
            ):
                g2_ok = False
            lower_bound = (exp_bytes // w_chunk) * math.ceil(w_chunk / nvlink_bw) + nvlink_lat
            if est.duration_cycles < lower_bound:
                g3_ok = False
            durations[(coll, algo)][w] = est.duration_cycles
            sweep_rows.append(
                {
                    "collective": coll,
                    "algorithm": algo,
                    "world_size": w,
                    "payload_bytes": w_payload,
                    "egress_bytes": exp_bytes,
                    "duration_cycles": est.duration_cycles,
                    "duration_ps": est.duration_ps,
                    "lower_bound_cycles": lower_bound,
                }
            )
        # Also verify rank=0 vs rank=1 distinct IDs on tree.
        t_r0 = nccl_collective_launch(
            collective="all-reduce",
            algorithm="tree",
            payload_bytes=w_payload,
            world_size=w,
            channels=w_channels,
            chunk_bytes=w_chunk,
            warps_per_channel=w_warps,
            rank=0,
        )
        t_r1 = nccl_collective_launch(
            collective="all-reduce",
            algorithm="tree",
            payload_bytes=w_payload,
            world_size=w,
            channels=w_channels,
            chunk_bytes=w_chunk,
            warps_per_channel=w_warps,
            rank=1,
        )
        if (
            len(impl_this_w) != 5
            or len(trace_this_w) != 5
            or t_r0.implementation_id == t_r1.implementation_id
            or t_r0.trace_id == t_r1.trace_id
        ):
            g5_ok = False

    guards["G2"] = g2_ok
    guards["G3"] = g3_ok

    # G4 & E3: Spanning binary tree structure + cluster byte conservation + W=2 equivalence.
    g4_ok = True
    e3_ok = True
    for w in [int(x) for x in ws_cfg["tree_conservation_world_sizes"]]:
        nbrs = {r: nccl_btree_neighbors(w, r) for r in range(w)}
        seen = {0}
        stack = [0]
        edge_count = 0
        while stack:
            cur = stack.pop()
            for child in nbrs[cur][1:]:
                if child is not None:
                    edge_count += 1
                    if nbrs[child][0] != cur or child in seen:
                        g4_ok = False
                    seen.add(child)
                    stack.append(child)
        if nbrs[0][0] is not None or len(seen) != w or edge_count != w - 1:
            g4_ok = False

        sum_tree = sum(
            nccl_tree_egress_bytes(payload_bytes=w_payload, world_size=w, rank=r)
            for r in range(w)
        )
        sum_ring = w * nccl_ring_egress_bytes(payload_bytes=w_payload, world_size=w)
        if not (sum_tree == 2 * (w - 1) * w_payload == sum_ring):
            e3_ok = False
        if w == 2:
            if not (
                nccl_tree_egress_bytes(payload_bytes=w_payload, world_size=2, rank=0) == w_payload
                and nccl_tree_egress_bytes(payload_bytes=w_payload, world_size=2, rank=1) == w_payload
                and durations[("all-reduce", "tree")][2] == durations[("all-reduce", "ring")][2]
            ):
                e3_ok = False
        elif w >= 4 and w % 2 == 0 and not (
            nccl_tree_egress_bytes(payload_bytes=w_payload, world_size=w, rank=0) == w_payload
            and nccl_tree_egress_bytes(payload_bytes=w_payload, world_size=w, rank=None)
            == 2 * w_payload
            and nccl_tree_egress_bytes(payload_bytes=w_payload, world_size=w, rank=1)
            == 2 * w_payload
        ):
            e3_ok = False

    guards["G4"] = g4_ok
    guards["G5"] = g5_ok and len(seen_impl_ids) == 5 * len(widths)
    if not all(guards.values()):
        raise RuntimeError(f"fatal guard failure: {guards}")

    # E2: Reduce-scatter + all-gather decomposition.
    exact["E2"] = all(
        nccl_reducescatter_egress_bytes(payload_bytes=w_payload, world_size=w)
        == nccl_allgather_egress_bytes(payload_bytes=w_payload, world_size=w)
        == (w - 1) * (w_payload // w)
        and (
            nccl_reducescatter_egress_bytes(payload_bytes=w_payload, world_size=w)
            + nccl_allgather_egress_bytes(payload_bytes=w_payload, world_size=w)
        )
        == nccl_ring_egress_bytes(payload_bytes=w_payload, world_size=w)
        for w in widths
    )
    exact["E3"] = e3_ok

    # E4: Uniform & skewed pairwise all-to-all egress.
    sk_cfg = cfg["skewed_alltoall"]
    sk_durations: dict[str, int] = {}
    e4_ok = all(
        nccl_alltoall_egress_bytes(payload_bytes=w_payload, world_size=w)
        == (w - 1) * (w_payload // w)
        for w in widths
    )
    for case_name, case_body in sk_cfg["cases"].items():
        peer_tuple = tuple(int(x) for x in case_body["peer_send_bytes"])
        exp_b = int(case_body["expected_egress_bytes"])
        calc_b = nccl_alltoall_egress_bytes(
            payload_bytes=int(sk_cfg["payload_bytes"]),
            world_size=int(sk_cfg["world_size"]),
            rank=int(sk_cfg["rank"]),
            peer_send_bytes=peer_tuple,
        )
        est = model.estimate(
            nccl_collective_launch(
                collective="all-to-all",
                algorithm="pairwise",
                payload_bytes=int(sk_cfg["payload_bytes"]),
                world_size=int(sk_cfg["world_size"]),
                channels=int(sk_cfg["channels"]),
                chunk_bytes=int(sk_cfg["chunk_bytes"]),
                warps_per_channel=int(sk_cfg["warps_per_channel"]),
                rank=int(sk_cfg["rank"]),
                peer_send_bytes=peer_tuple,
            )
        )
        sk_durations[case_name] = est.duration_cycles
        if not (calc_b == exp_b and est.nvlink_transacted_bytes == exp_b):
            e4_ok = False
    uniform_none_est = model.estimate(
        nccl_collective_launch(
            collective="all-to-all",
            algorithm="pairwise",
            payload_bytes=int(sk_cfg["payload_bytes"]),
            world_size=int(sk_cfg["world_size"]),
            channels=int(sk_cfg["channels"]),
            chunk_bytes=int(sk_cfg["chunk_bytes"]),
            warps_per_channel=int(sk_cfg["warps_per_channel"]),
        )
    )
    if sk_durations["uniform_75pct"] != uniform_none_est.duration_cycles:
        e4_ok = False
    exact["E4"] = e4_ok

    # E5: Saturated NVLink serialization slope at W=4, P=393216, warps=8, channels=2, chunk=64.
    exact["E5"] = (
        durations[("all-reduce", "ring")][4] - durations[("reduce-scatter", "ring")][4]
        == 18_432
    )

    # B1: Width-tail scaling across W = 2, 4, 8, 16, 32, 64.
    growing_pairs = (
        ("all-reduce", "ring"),
        ("reduce-scatter", "ring"),
        ("all-gather", "ring"),
        ("all-to-all", "pairwise"),
    )
    tree_w4_plus = [durations[("all-reduce", "tree")][w] for w in widths if w >= 4]
    gaps_w4_plus = [
        durations[("all-reduce", "tree")][w] - durations[("all-reduce", "ring")][w]
        for w in widths
        if w >= 4
    ]
    behavioral["B1"] = (
        all(
            all(durations[pair][w1] < durations[pair][w2] for w1, w2 in itertools.pairwise(widths))
            for pair in growing_pairs
        )
        and len(set(tree_w4_plus)) == 1
        and all(g > 0 for g in gaps_w4_plus)
        and all(g1 > g2 for g1, g2 in itertools.pairwise(gaps_w4_plus))
    )

    # B2: Decomposition launch/drain penalty.
    behavioral["B2"] = all(
        durations[("reduce-scatter", "ring")][w]
        == durations[("all-gather", "ring")][w]
        < durations[("all-reduce", "ring")][w]
        < (
            durations[("reduce-scatter", "ring")][w]
            + durations[("all-gather", "ring")][w]
        )
        for w in widths
    )

    # B3: Intra-collective tree rank asymmetry on W in (4, 8, 16, 64).
    b3_ok = True
    for w in (4, 8, 16, 64):
        d_r0 = model.estimate(
            nccl_collective_launch(
                collective="all-reduce",
                algorithm="tree",
                payload_bytes=w_payload,
                world_size=w,
                channels=w_channels,
                chunk_bytes=w_chunk,
                warps_per_channel=w_warps,
                rank=0,
            )
        ).duration_cycles
        d_r1 = model.estimate(
            nccl_collective_launch(
                collective="all-reduce",
                algorithm="tree",
                payload_bytes=w_payload,
                world_size=w,
                channels=w_channels,
                chunk_bytes=w_chunk,
                warps_per_channel=w_warps,
                rank=1,
            )
        ).duration_cycles
        if not (d_r0 < durations[("all-reduce", "ring")][w] < d_r1):
            b3_ok = False
    behavioral["B3"] = b3_ok

    # B4: Skewed all-to-all load ordering and NVLink bandwidth halving sensitivity.
    b4_bw_ok = True
    for coll, algo in cfg["supported_pairs"]:
        ln = nccl_collective_launch(
            collective=coll,
            algorithm=algo,
            payload_bytes=65_536,
            world_size=4,
            channels=2,
            chunk_bytes=64,
            warps_per_channel=4,
        )
        if not (model_half.estimate(ln).duration_cycles > model.estimate(ln).duration_cycles):
            b4_bw_ok = False
    behavioral["B4"] = (
        sk_durations["high_locality_25pct"]
        < sk_durations["uniform_75pct"]
        < sk_durations["hot_remote_100pct"]
        and b4_bw_ok
    )

    # B5: Warp concurrency convergence across all 4 new builders.
    b5_ok = True
    for coll, algo in (
        ("all-reduce", "tree"),
        ("reduce-scatter", "ring"),
        ("all-gather", "ring"),
        ("all-to-all", "pairwise"),
    ):
        seq = [
            model.estimate(
                nccl_collective_launch(
                    collective=coll,
                    algorithm=algo,
                    payload_bytes=65_536,
                    world_size=4,
                    channels=2,
                    chunk_bytes=64,
                    warps_per_channel=wp,
                )
            ).duration_cycles
            for wp in (1, 2, 4, 8)
        ]
        if not (seq == sorted(seq, reverse=True) and seq[0] > seq[-1]):
            b5_ok = False
    behavioral["B5"] = b5_ok

    # B6: Concurrent compute overlap across all 5 builders.
    iso_compute = model.estimate(compute_bg.launch)
    b6_ok = True
    for coll, algo in cfg["supported_pairs"]:
        net_task = nccl_collective_task(
            task_id=f"{coll}-{algo}",
            collective=coll,
            algorithm=algo,
            payload_bytes=65_536,
            world_size=4,
            channels=2,
            chunk_bytes=64,
            warps_per_channel=4,
        )
        iso_net = model.estimate(net_task.launch)
        conc = model.estimate_concurrent((net_task, compute_bg))
        if not (
            conc.duration_cycles < iso_net.duration_cycles + iso_compute.duration_cycles
            and conc.nvlink_transacted_bytes == iso_net.nvlink_transacted_bytes
            and conc.hbm_transacted_bytes == iso_net.hbm_transacted_bytes
        ):
            b6_ok = False
    behavioral["B6"] = b6_ok

    # Refusal controls R1-R6.
    def rejects(fn) -> bool:
        try:
            fn()
        except ValueError:
            return True
        return False

    refusals["R1"] = all(
        rejects(
            lambda c=c: nccl_collective_launch(
                collective=c,
                algorithm=None,
                payload_bytes=65_536,
                world_size=4,
                channels=2,
                chunk_bytes=64,
            )
        )
        for c in ("reduce-scatter", "all-gather", "all-to-all")
    )
    refusals["R2"] = all(
        rejects(
            lambda c=c, a=a: nccl_collective_launch(
                collective=c,
                algorithm=a,
                payload_bytes=65_536,
                world_size=4,
                channels=2,
                chunk_bytes=64,
            )
        )
        for c, a in (
            ("all-reduce", "pairwise"),
            ("all-to-all", "tree"),
            ("reduce-scatter", "tree"),
            ("broadcast", "ring"),
        )
    )
    refusals["R3"] = (
        rejects(
            lambda: nccl_collective_launch(
                collective="all-reduce",
                algorithm="tree",
                payload_bytes=65_536,
                world_size=1,
                channels=2,
                chunk_bytes=64,
            )
        )
        and rejects(
            lambda: nccl_collective_launch(
                collective="reduce-scatter",
                algorithm="ring",
                payload_bytes=65_536,
                world_size=4,
                channels=2,
                chunk_bytes=64,
                registers_per_thread=1,
            )
        )
        and rejects(
            lambda: nccl_collective_egress_bytes(
                collective="all-gather",
                algorithm="ring",
                payload_bytes=65_536,
                world_size=True,  # type: ignore[arg-type]
            )
        )
    )
    refusals["R4"] = (
        rejects(lambda: nccl_tree_egress_bytes(payload_bytes=1_025, world_size=4))
        and rejects(lambda: nccl_reducescatter_egress_bytes(payload_bytes=1_000, world_size=3))
        and rejects(
            lambda: nccl_collective_launch(
                collective="all-gather",
                algorithm="ring",
                payload_bytes=1_024,
                world_size=4,
                channels=2,
                chunk_bytes=64,
                warps_per_channel=4,
            )
        )
    )
    refusals["R5"] = (
        rejects(lambda: nccl_tree_egress_bytes(payload_bytes=65_536, world_size=4, rank=-1))
        and rejects(lambda: nccl_tree_egress_bytes(payload_bytes=65_536, world_size=4, rank=4))
        and rejects(
            lambda: nccl_tree_egress_bytes(
                payload_bytes=65_536,
                world_size=4,
                rank=True,  # type: ignore[arg-type]
            )
        )
    )
    refusals["R6"] = (
        rejects(
            lambda: nccl_alltoall_egress_bytes(
                payload_bytes=65_536,
                world_size=4,
                peer_send_bytes=(16_384, 16_384, 16_384, 16_384),
            )
        )
        and rejects(
            lambda: nccl_alltoall_egress_bytes(
                payload_bytes=65_536,
                world_size=4,
                rank=0,
                peer_send_bytes=(16_384, 16_384, 16_384),
            )
        )
        and rejects(
            lambda: nccl_alltoall_egress_bytes(
                payload_bytes=65_536,
                world_size=4,
                rank=0,
                peer_send_bytes=(16_384, -1, 16_385, 32_768),
            )
        )
        and rejects(
            lambda: nccl_alltoall_egress_bytes(
                payload_bytes=65_536,
                world_size=4,
                rank=0,
                peer_send_bytes=(16_384, 16_384, 16_384, 0),
            )
        )
        and rejects(
            lambda: nccl_alltoall_egress_bytes(
                payload_bytes=65_536,
                world_size=4,
                rank=0,
                peer_send_bytes=(65_536, 0, 0, 0),
            )
        )
    )

    write_csv(args.output, "width_sweep.csv", sweep_rows)

    verdict = (
        "PASS"
        if all(guards.values())
        and all(exact.values())
        and all(behavioral.values())
        and all(refusals.values())
        else "FAIL"
    )
    results = {
        "schema": "simllm-nccl-algorithm-builders-results-v1",
        "task_id": "COMP-14",
        "expectations_freeze_commit": FREEZE_COMMIT,
        "expectations_json_sha256": EXPECTED_JSON_SHA256,
        "expectations_md_sha256": EXPECTED_MD_SHA256,
        "evidence_class": cfg["evidence_class"],
        "calibration_claim": cfg["calibration_claim"],
        "verdict": verdict,
        "guards": guards,
        "exact_oracles": exact,
        "behavioral_relations": behavioral,
        "refusal_controls": refusals,
        "width_sweep_durations_cycles": {
            f"{coll}:{algo}": durations[(coll, algo)]
            for coll, algo in cfg["supported_pairs"]
        },
        "skewed_alltoall_durations_cycles": sk_durations,
    }
    (args.output / "results.json").write_bytes(
        (json.dumps(results, indent=2) + "\n").encode("utf-8")
    )
    print(
        f"VERDICT: {verdict} | guards={sum(guards.values())}/{len(guards)} | "
        f"exact={sum(exact.values())}/{len(exact)} | "
        f"behavioral={sum(behavioral.values())}/{len(behavioral)} | "
        f"refusals={sum(refusals.values())}/{len(refusals)}"
    )
    if verdict != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
