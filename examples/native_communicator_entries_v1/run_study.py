#!/usr/bin/env python3
"""Execute and score the pre-registered VLLM-20 and SGL-14 native COMP communicator entries study."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from simllm.adapters.sglang import (
    SimGroupCoordinator as SglangSimGroupCoordinator,
)
from simllm.adapters.sglang.communicator import (
    coordinator_event_to_json,
)
from simllm.adapters.sglang.worker import (
    BatchRow,
    SglStepTranslator,
    SimModelRunnerStub,
    SimWorkerConfig,
)
from simllm.adapters.vllm import (
    FLOAT32,
    ShapeTensor,
)
from simllm.adapters.vllm import (
    SimGroupCoordinator as VllmSimGroupCoordinator,
)
from simllm.compute import (
    NcclRoute,
    NcclStack,
    NcclStackConfig,
    nccl_stack_events_from_json,
    nccl_stack_events_to_json,
    ncclAllGather,
    ncclAllReduce,
    ncclBroadcast,
    ncclCommInitRank,
    ncclNetRegMr,
    ncclRecv,
    ncclSend,
    validate_nccl_stack_events,
)
from simllm.core import CollectiveWork, StepRecordStream, VirtualClock

STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
EXPECTED_FROZEN_EXPECTATIONS_SHA256 = (
    "1b79719a422cafeaca1e2ab57982721d2d45aafee6ede07c97b07cc281df8559"
)
EXPECTATIONS_FREEZE_COMMIT = "ac07f4db425ac7cdfb3c2f03bc8209c7bce79703"
RESULTS_SCHEMA = "simllm-native-communicator-entries-results-v1"
FROZEN_FLAG_IDENTITY_FIXTURE = (
    REPOSITORY_ROOT / "tests" / "fixtures" / "sglang" / "communicator_flag_identity.jsonl"
)
FROZEN_SAMPLED_IDENTITY_FIXTURE = (
    REPOSITORY_ROOT
    / "tests"
    / "fixtures"
    / "sglang"
    / "communicator_flag_identity_sampled.jsonl"
)
EXPECTED_REFERENCE_STACK = (
    "ncclAllReduce",
    "ncclEnqueueCheck",
    "scheduleCollTasksToPlan",
    "calcCollChunking",
    "ncclLaunchKernel",
    "ncclKernelMain",
    "runRing",
    "genericOp",
    "genericOp",
    "genericOp",
    "genericOp",
    "genericOp",
    "genericOp",
    "simllmKernelComplete",
)


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _canonical_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def _git(*args: str) -> str:
    return subprocess.check_output(
        ("git", *args), cwd=REPOSITORY_ROOT, text=True
    ).strip()


def _legacy_reference_events_json(
    *,
    is_sglang: bool,
    group_size: int,
    extent: int,
) -> list[dict[str, Any]]:
    clock = VirtualClock(start_ps=123_000)
    cfg = NcclStackConfig(channel_count=1, chunk_bytes=4, fifo_slots_per_channel=2)
    stack = NcclStack(clock=clock, config=cfg)
    comm = ncclCommInitRank(stack, nranks=group_size, communicator_id="tp", rank=0)
    payload_bytes = 16 * extent
    ops = (
        ("all_reduce", "all_gather", "all_gather", "broadcast", "send", "recv")
        if is_sglang
        else ("all_reduce", "all_gather", "broadcast", "send", "recv")
    )
    rows: list[dict[str, Any]] = []
    for seq, op in enumerate(ops):
        op_id = f"tp:{op}:{seq}"
        res = ncclAllReduce(
            comm,
            payload_bytes=payload_bytes,
            operation_id=op_id,
            route=NcclRoute.INTRA_NODE,
        )
        rows.append(
            {
                "group": "tp",
                "operation": op,
                "operation_id": op_id,
                "payload_bytes": payload_bytes,
                "rank": 0,
                "ranks": list(range(group_size)),
                "schema": "simllm-vllm-group-coordinator-event-v1",
                "sequence": seq,
                "stack_disposition": "entered",
                "stack_events": [ev.to_json() for ev in res.events],
                "timestamp_ps": 123_000,
                "work": {
                    "algorithm_hint": "ring",
                    "channel_hint": None,
                    "collective": op.replace("_", "-"),
                    "payload_bytes": payload_bytes,
                    "ranks": list(range(group_size)),
                },
            }
        )
    return rows


def _run_child_vllm_probe(vllm_python: str) -> dict[str, Any]:
    script = """
import json
import torch
import vllm
from simllm.adapters.sglang.communicator import coordinator_event_to_json
from simllm.adapters.vllm import SimGroupCoordinator
from simllm.compute import NcclRoute, NcclStackConfig, validate_nccl_stack_events
from simllm.core import VirtualClock

cfg = NcclStackConfig(channel_count=2, chunk_bytes=16, fifo_slots_per_channel=2, warps_per_channel=2)
clock = VirtualClock(start_ps=321000)
group = SimGroupCoordinator(
    group_name="tp",
    ranks=(0, 1, 2, 3),
    rank=1,
    local_rank=1,
    clock=clock,
    route=NcclRoute.INTER_NODE,
    stack_config=cfg,
)
odd = torch.empty((13,), dtype=torch.bfloat16)
zero = torch.empty((0, 8), dtype=torch.bfloat16)
r_ar = group.all_reduce(torch.empty((16, 4), dtype=torch.float32))
r_ag = group.all_gather(odd, dim=0)
r_bc = group.broadcast(zero, src=2)
r_sd = group.send(odd, dst=3)
r_rv = group.recv(torch.Size((13,)), torch.bfloat16, src=0)
validate_nccl_stack_events(group.stack_events)

compat = SimGroupCoordinator(
    group_name="tp",
    ranks=(0, 1, 2, 3),
    rank=0,
    local_rank=0,
    clock=VirtualClock(start_ps=123000),
    stack_config=NcclStackConfig(channel_count=1, chunk_bytes=4, fifo_slots_per_channel=2),
    native_stack_entries=False,
)
t32 = torch.empty((4, 8), dtype=torch.float32)
compat.all_reduce(t32)
compat.all_gather(t32, dim=1)
compat.broadcast(t32, src=0)
compat.send(t32, dst=1)
compat.recv(torch.Size((4, 8)), torch.float32, src=1)

print(json.dumps({
    "vllm_version": vllm.__version__,
    "torch_version": torch.__version__,
    "native_entry_functions": [ev.stack_events[0].function for ev in group.events],
    "gathered_shape": list(r_ag.shape),
    "recv_shape": list(r_rv.shape),
    "recv_dtype": str(r_rv.dtype),
    "broadcast_identity": r_bc is zero,
    "send_none": r_sd is None,
    "all_reduce_shape": list(r_ar.shape),
    "clock_ps": clock.now_ps,
    "compat_events": [coordinator_event_to_json(ev) for ev in compat.events],
}))
"""
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPOSITORY_ROOT}{os.pathsep}{existing_pp}"
        if existing_pp
        else str(REPOSITORY_ROOT)
    )
    proc = subprocess.run(
        (os.path.abspath(vllm_python), "-c", script),
        cwd=REPOSITORY_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return json.loads(lines[-1])


def _run_child_sglang_probe(sglang_python: str) -> dict[str, Any]:
    script = """
import json
import torch
import sglang
from simllm.adapters.sglang import SimGroupCoordinator
from simllm.adapters.sglang.communicator import coordinator_event_to_json
from simllm.adapters.sglang.worker import SimModelRunnerStub
from simllm.compute import NcclRoute, NcclStackConfig, validate_nccl_stack_events
from simllm.core import VirtualClock

cfg = NcclStackConfig(channel_count=2, chunk_bytes=16, fifo_slots_per_channel=2, warps_per_channel=2)
clock = VirtualClock(start_ps=321000)
group = SimGroupCoordinator(
    group_name="tp",
    ranks=(0, 1, 2, 3),
    rank=1,
    local_rank=1,
    clock=clock,
    route=NcclRoute.INTER_NODE,
    stack_config=cfg,
)
odd = torch.empty((13,), dtype=torch.bfloat16)
zero = torch.empty((0, 8), dtype=torch.bfloat16)
odd_parts = [torch.empty_like(odd) for _ in range(4)]
zero_parts = [torch.empty_like(zero) for _ in range(4)]
r_ag = group.all_gather(odd, dim=0)
r_ag_list = group.all_gather(odd, dim=0, output_tensor_list=odd_parts)
r_ag_zero_list = group.all_gather(zero, dim=1, output_tensor_list=zero_parts)
r_bc = group.broadcast(odd, src=2)
r_sd = group.send(odd, dst=3)
r_rv = group.recv(torch.Size((13,)), torch.bfloat16, src=0)
validate_nccl_stack_events(group.stack_events)

runner = object.__new__(SimModelRunnerStub)
stub_group = SimGroupCoordinator(
    group_name="tp",
    ranks=(0, 1, 2, 3),
    rank=0,
    local_rank=0,
    clock=VirtualClock(start_ps=123000),
    stack_config=NcclStackConfig(channel_count=1, chunk_bytes=1024, fifo_slots_per_channel=2),
)
runner.bind_simulated_tp_group(stub_group)
tp_ev = runner.observe_tp_step()

compat = SimGroupCoordinator(
    group_name="tp",
    ranks=(0, 1, 2, 3),
    rank=0,
    local_rank=0,
    clock=VirtualClock(start_ps=123000),
    stack_config=NcclStackConfig(channel_count=1, chunk_bytes=4, fifo_slots_per_channel=2),
    native_stack_entries=False,
)
t32 = torch.empty((4, 8), dtype=torch.float32)
parts32 = [torch.empty_like(t32) for _ in range(4)]
compat.all_reduce(t32)
compat.all_gather(t32, dim=1)
compat.all_gather(t32, dim=1, output_tensor_list=parts32)
compat.broadcast(t32, src=0)
compat.send(t32, dst=1)
compat.recv(torch.Size((4, 8)), torch.float32, src=1)

print(json.dumps({
    "sglang_version": getattr(sglang, "__version__", "installed"),
    "torch_version": torch.__version__,
    "native_entry_functions": [ev.stack_events[0].function for ev in group.events],
    "gathered_shape": list(r_ag.shape),
    "ag_list_return_none": r_ag_list is None,
    "ag_zero_list_return_none": r_ag_zero_list is None,
    "ag_vs_list_same_stack": [e.function for e in group.events[0].stack_events] == [e.function for e in group.events[1].stack_events],
    "broadcast_identity": r_bc is odd,
    "send_none": r_sd is None,
    "recv_shape": list(r_rv.shape),
    "stub_tp_payload_bytes": tp_ev.payload_bytes,
    "stub_tp_head_fn": tp_ev.stack_events[0].function,
    "clock_ps": clock.now_ps,
    "compat_events": [coordinator_event_to_json(ev) for ev in compat.events],
}))
"""
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPOSITORY_ROOT}{os.pathsep}{existing_pp}"
        if existing_pp
        else str(REPOSITORY_ROOT)
    )
    proc = subprocess.run(
        (os.path.abspath(sglang_python), "-c", script),
        cwd=REPOSITORY_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return json.loads(lines[-1])


def _stream_sglang_step_fixture(
    path: Path,
    *,
    sample_identity: bool,
    bind_tp: bool,
    native_stack_entries: bool,
) -> bytes:
    clock = VirtualClock(start_ps=123_000)
    runner = object.__new__(SimModelRunnerStub)
    env = {} if sample_identity else {"SIMLLM_SGLANG_SAMPLE_IDENTITY": "0"}
    if bind_tp:
        env["SIMLLM_SGLANG_COMMUNICATOR_TP_SIZE"] = "4"
    cfg = SimWorkerConfig.from_env(env)
    if cfg.communicator_tp_size is not None:
        runner.bind_simulated_tp_group(
            SglangSimGroupCoordinator(
                group_name="tp",
                ranks=tuple(range(cfg.communicator_tp_size)),
                rank=0,
                local_rank=0,
                clock=clock,
                stack_config=NcclStackConfig(
                    channel_count=1,
                    chunk_bytes=1_024,
                    fifo_slots_per_channel=2,
                ),
                native_stack_entries=native_stack_entries,
            )
        )
    translator = SglStepTranslator(sample_identity=cfg.sample_identity)
    stream = StepRecordStream(path)
    rows_by_step = (
        [
            BatchRow(
                rid="sgl11-byte",
                is_decode=False,
                num_new_tokens=4,
                context_length=6,
                cached_tokens=2,
            )
        ],
        [
            BatchRow(
                rid="sgl11-byte",
                is_decode=True,
                num_new_tokens=1,
                context_length=7,
            )
        ],
    )
    for step_index, rows in enumerate(rows_by_step):
        rec = translator.translate(
            step_index=step_index,
            virtual_time_ps=clock.now_ps,
            rows=rows,
        )
        runner.observe_tp_step()
        stream.append(rec)
        clock.advance_to(clock.now_ps + 1_000)
    return stream.path.read_bytes().replace(b"\r\n", b"\n")


def run_study(
    out_dir: Path,
    *,
    vllm_python: str,
    sglang_python: str,
) -> dict[str, Any]:
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    resolved_out = out_dir.resolve()
    resolved_repo = REPOSITORY_ROOT.resolve()
    is_external = not resolved_out.is_relative_to(resolved_repo)
    if not is_external:
        raise ValueError(f"--out-dir must be outside repository root {resolved_repo}")
    if resolved_out.exists() and any(resolved_out.iterdir()):
        raise FileExistsError(f"--out-dir must be empty: {resolved_out}")
    resolved_out.mkdir(parents=True, exist_ok=True)

    # G1: external out-dir, frozen expectations SHA-256, ancestry, clean worktree.
    exp_sha = _lf_sha256(EXPECTATIONS_PATH)
    g1_mm: list[str] = []
    if exp_sha != EXPECTED_FROZEN_EXPECTATIONS_SHA256:
        g1_mm.append(f"expectations_sha256={exp_sha}")
    try:
        subprocess.run(
            ("git", "merge-base", "--is-ancestor", EXPECTATIONS_FREEZE_COMMIT, "HEAD"),
            cwd=REPOSITORY_ROOT,
            check=True,
        )
        last_exp = _git("log", "-1", "--format=%H", "--", str(EXPECTATIONS_PATH))
        if last_exp != EXPECTATIONS_FREEZE_COMMIT:
            g1_mm.append(f"last_exp_commit={last_exp}")
        dirty = _git("status", "--porcelain", "--untracked-files=no")
        if dirty:
            g1_mm.append(f"dirty_worktree={dirty}")
    except subprocess.CalledProcessError as exc:
        g1_mm.append(f"git_ancestry={exc!r}")
    if g1_mm:
        raise RuntimeError(f"G1 preflight failed: {g1_mm}")

    validated_stream_count = 0
    zero_clock_drift_ok = True

    def _check_stream(clock: VirtualClock, start_ps: int, events: tuple[Any, ...]) -> bool:
        nonlocal validated_stream_count, zero_clock_drift_ok
        validate_nccl_stack_events(events)
        round_tripped = nccl_stack_events_from_json(nccl_stack_events_to_json(events))
        validated_stream_count += 1
        if clock.now_ps != start_ps or round_tripped != events:
            zero_clock_drift_ok = False
            return False
        return True

    matrix = expectations["domain_extension_matrix"]
    ext_cfg = NcclStackConfig(**matrix["stack_config"])

    # B1: all_gather native ring identity and shape across group_sizes {2,4,8} and routes.
    b1_ok = True
    for gsize in matrix["group_sizes"]:
        for route in (NcclRoute.INTRA_NODE, NcclRoute.INTER_NODE):
            for cls in (VllmSimGroupCoordinator, SglangSimGroupCoordinator):
                clk = VirtualClock(start_ps=123_000)
                grp = cls(
                    group_name="tp",
                    ranks=tuple(range(gsize)),
                    rank=0,
                    local_rank=0,
                    clock=clk,
                    route=route,
                    stack_config=ext_cfg,
                )
                inp = ShapeTensor((4, 8), dtype=FLOAT32, element_size_bytes=4)
                out = grp.all_gather(inp, dim=1)
                ev = grp.events[0]
                if (
                    out.shape != (4, 8 * gsize)
                    or ev.stack_events[0].function != "ncclAllGather"
                    or ev.stack_events[0].send_peer_rank != 1
                    or ev.stack_events[0].receive_peer_rank != gsize - 1
                    or ev.work != CollectiveWork("all-gather", tuple(range(gsize)), 128, "ring")
                    or not _check_stream(clk, 123_000, grp.stack_events)
                ):
                    b1_ok = False

    # B2: SGLang all_gather output_tensor_list native identity.
    b2_ok = True
    for gsize in matrix["group_sizes"]:
        for route in (NcclRoute.INTRA_NODE, NcclRoute.INTER_NODE):
            clk_a = VirtualClock(start_ps=200_000)
            clk_b = VirtualClock(start_ps=200_000)
            g_a = SglangSimGroupCoordinator(
                group_name="tp",
                ranks=tuple(range(gsize)),
                rank=1,
                local_rank=1,
                clock=clk_a,
                route=route,
                stack_config=ext_cfg,
            )
            g_b = SglangSimGroupCoordinator(
                group_name="tp",
                ranks=tuple(range(gsize)),
                rank=1,
                local_rank=1,
                clock=clk_b,
                route=route,
                stack_config=ext_cfg,
            )
            inp = ShapeTensor((3, 5), element_size_bytes=2)
            parts = [inp.new_empty(inp.shape) for _ in range(gsize)]
            res_a = g_a.all_gather(inp, dim=1)
            res_b = g_b.all_gather(inp, dim=1, output_tensor_list=parts)
            if (
                res_a.shape != (3, 5 * gsize)
                or res_b is not None
                or coordinator_event_to_json(g_a.events[0])
                != coordinator_event_to_json(g_b.events[0])
                or g_b.events[0].stack_events[0].function != "ncclAllGather"
                or not _check_stream(clk_a, 200_000, g_a.stack_events)
                or not _check_stream(clk_b, 200_000, g_b.stack_events)
            ):
                b2_ok = False

    # B3: broadcast root, interior, and leaf peer roles across INTRA_NODE and INTER_NODE.
    b3_ok = True
    expected_bc_roles = {2: (3, None), 3: (0, 2), 0: (1, 3), 1: (None, 0)}
    for route in (NcclRoute.INTRA_NODE, NcclRoute.INTER_NODE):
        for r_idx, (exp_send, exp_recv) in expected_bc_roles.items():
            for cls in (VllmSimGroupCoordinator, SglangSimGroupCoordinator):
                clk = VirtualClock(start_ps=300_000)
                grp = cls(
                    group_name="tp",
                    ranks=(10, 20, 30, 40),
                    rank=10 * (r_idx + 1),
                    local_rank=r_idx,
                    clock=clk,
                    route=route,
                    stack_config=ext_cfg,
                )
                inp = ShapeTensor((19,), element_size_bytes=2)
                out = grp.broadcast(inp, src=2)
                head = grp.events[0].stack_events[0]
                if (
                    out is not inp
                    or head.function != "ncclBroadcast"
                    or head.send_peer_rank != exp_send
                    or head.receive_peer_rank != exp_recv
                    or not _check_stream(clk, 300_000, grp.stack_events)
                ):
                    b3_ok = False

    # B4 & B5: send and recv directed P2P identity & send/recv proxy legs.
    b4_ok = True
    b5_ok = True
    for route in (NcclRoute.INTRA_NODE, NcclRoute.INTER_NODE):
        for cls in (VllmSimGroupCoordinator, SglangSimGroupCoordinator):
            clk = VirtualClock(start_ps=400_000)
            grp = cls(
                group_name="pp",
                ranks=(10, 20, 30, 40),
                rank=20,
                local_rank=1,
                clock=clk,
                route=route,
                stack_config=ext_cfg,
            )
            inp = ShapeTensor((75,), element_size_bytes=1)
            sd_out = grp.send(inp, dst=3)
            rv_out = grp.recv((19,), FLOAT32, src=0)
            sd_ev, rv_ev = grp.events
            sd_funcs = {e.function for e in sd_ev.stack_events}
            rv_funcs = {e.function for e in rv_ev.stack_events}
            if (
                sd_out is not None
                or sd_ev.work != CollectiveWork("send", (20, 40), 75, "p2p")
                or sd_ev.stack_events[0].function != "ncclSend"
                or sd_ev.stack_events[0].send_peer_rank != 3
                or sd_ev.stack_events[0].receive_peer_rank is not None
                or not {"scheduleP2pTasksToPlan", "calcP2pChunking", "runSend"} <= sd_funcs
                or (
                    route is NcclRoute.INTER_NODE
                    and not {"sendProxyProgress", "ncclNet.isend", "wrap_ibv_post_send"}
                    <= sd_funcs
                )
            ):
                b4_ok = False
            if (
                rv_out.shape != (19,)
                or rv_ev.work != CollectiveWork("recv", (10, 20), 76, "p2p")
                or rv_ev.stack_events[0].function != "ncclRecv"
                or rv_ev.stack_events[0].receive_peer_rank != 0
                or rv_ev.stack_events[0].send_peer_rank is not None
                or not {"scheduleP2pTasksToPlan", "calcP2pChunking", "runRecv"} <= rv_funcs
                or (
                    route is NcclRoute.INTER_NODE
                    and not {"recvProxyProgress", "ncclNet.irecv", "wrap_ibv_post_recv"}
                    <= rv_funcs
                )
                or not _check_stream(clk, 400_000, grp.stack_events)
            ):
                b5_ok = False

    # B6: zero-payload explicit native representation.
    b6_ok = True
    for route in (NcclRoute.INTRA_NODE, NcclRoute.INTER_NODE):
        clk = VirtualClock(start_ps=500_000)
        grp = SglangSimGroupCoordinator(
            group_name="tp",
            ranks=(0, 1, 2, 3),
            rank=0,
            local_rank=0,
            clock=clk,
            route=route,
            stack_config=ext_cfg,
        )
        z = ShapeTensor((0, 9), element_size_bytes=2)
        z_parts = [z.new_empty(z.shape) for _ in range(4)]
        grp.all_gather(z, dim=1)
        grp.all_gather(z, dim=1, output_tensor_list=z_parts)
        grp.broadcast(z, src=1)
        grp.send(z, dst=2)
        grp.recv((0, 9), FLOAT32, src=3)
        expected_heads = [
            "ncclAllGather",
            "ncclAllGather",
            "ncclBroadcast",
            "ncclSend",
            "ncclRecv",
        ]
        if (
            any(ev.stack_disposition != "entered" for ev in grp.events)
            or any(ev.payload_bytes != 0 for ev in grp.events)
            or [ev.stack_events[0].function for ev in grp.events] != expected_heads
            or any(ev.stack_events[-1].value != 0 for ev in grp.events)
            or not _check_stream(clk, 500_000, grp.stack_events)
        ):
            b6_ok = False

    # B7 & E3: non-divisible payload domain extension and exact wire-byte conservation.
    b7_ok = True
    e3_rows: list[dict[str, Any]] = []
    for route in (NcclRoute.INTRA_NODE, NcclRoute.INTER_NODE):
        stk = NcclStack(clock=VirtualClock(start_ps=600_000), config=ext_cfg)
        cm = ncclCommInitRank(stk, nranks=4, communicator_id="tp", rank=1)
        for pb in matrix["non_divisible_payload_bytes"]:
            r_ag = ncclAllGather(cm, payload_bytes=pb, operation_id=f"ag:{pb}", route=route)
            r_bc = ncclBroadcast(
                cm, payload_bytes=pb, root=0, operation_id=f"bc:{pb}", route=route
            )
            r_sd = ncclSend(
                cm, payload_bytes=pb, peer=3, operation_id=f"sd:{pb}", route=route
            )
            r_rv = ncclRecv(
                cm, payload_bytes=pb, peer=2, operation_id=f"rv:{pb}", route=route
            )
            if (
                sum(c.byte_count for c in r_ag.plan.chunks) != 3 * pb
                or sum(c.byte_count for c in r_bc.plan.chunks) != pb
                or sum(c.byte_count for c in r_sd.plan.chunks) != pb
                or sum(c.byte_count for c in r_rv.plan.chunks) != pb
            ):
                b7_ok = False
        if not _check_stream(stk.clock, 600_000, stk.events):
            b7_ok = False

    for op_name, fn, extra_kw, mult in (
        ("ncclAllGather", ncclAllGather, {}, 3),
        ("ncclBroadcast", ncclBroadcast, {"root": 0}, 1),
        ("ncclSend", ncclSend, {"peer": 2}, 1),
        ("ncclRecv", ncclRecv, {"peer": 3}, 1),
    ):
        stk = NcclStack(clock=VirtualClock(start_ps=610_000), config=ext_cfg)
        cm = ncclCommInitRank(stk, nranks=4, communicator_id="tp", rank=1)
        row_ok = True
        for pb in (0, *matrix["non_divisible_payload_bytes"]):
            res = fn(
                cm,
                payload_bytes=pb,
                operation_id=f"{op_name}:{pb}",
                route=NcclRoute.INTER_NODE,
                **extra_kw,
            )
            exp_wire = 0 if pb == 0 else mult * pb
            if res.plan.wire_bytes != exp_wire or sum(
                c.byte_count for c in res.plan.chunks
            ) != exp_wire:
                row_ok = False
        _check_stream(stk.clock, 610_000, stk.events)
        e3_rows.append(
            {
                "id": f"E3_{op_name}_wire_conservation",
                "group": "E3_native_wire_byte_conservation",
                "status": "PASS" if row_ok else "FAIL",
            }
        )

    # B8: shared vLLM and SGLang event identity across all 5 operations.
    b8_ok = True
    for route in (NcclRoute.INTRA_NODE, NcclRoute.INTER_NODE):
        v_grp = VllmSimGroupCoordinator(
            group_name="tp",
            ranks=(0, 1, 2, 3),
            rank=1,
            local_rank=1,
            clock=VirtualClock(start_ps=700_000),
            route=route,
            stack_config=NcclStackConfig(
                channel_count=1, chunk_bytes=1_024, fifo_slots_per_channel=2
            ),
        )
        s_grp = SglangSimGroupCoordinator(
            group_name="tp",
            ranks=(0, 1, 2, 3),
            rank=1,
            local_rank=1,
            clock=VirtualClock(start_ps=700_000),
            route=route,
            stack_config=NcclStackConfig(
                channel_count=1, chunk_bytes=1_024, fifo_slots_per_channel=2
            ),
        )
        t_ar = ShapeTensor((1, 1_024), dtype=FLOAT32, element_size_bytes=4)
        t_odd = ShapeTensor((13,), element_size_bytes=1)
        t_zero = ShapeTensor((0, 4), element_size_bytes=4)
        for g in (v_grp, s_grp):
            g.all_reduce(t_ar)
            g.all_gather(t_odd, dim=0)
            g.broadcast(t_zero, src=2)
            g.send(t_odd, dst=3)
            g.recv((13,), FLOAT32, src=0)
        if v_grp.events != s_grp.events or v_grp.stack_events != s_grp.stack_events:
            b8_ok = False

    # B9 & B10: live pinned vLLM and pinned SGLang child probes.
    vllm_probe = _run_child_vllm_probe(vllm_python)
    sglang_probe = _run_child_sglang_probe(sglang_python)
    legacy_vllm_4_8 = _legacy_reference_events_json(
        is_sglang=False, group_size=4, extent=8
    )
    legacy_sgl_4_8 = _legacy_reference_events_json(
        is_sglang=True, group_size=4, extent=8
    )
    b9_ok = (
        vllm_probe["vllm_version"] == "0.27.1"
        and vllm_probe["native_entry_functions"]
        == [
            "ncclAllReduce",
            "ncclAllGather",
            "ncclBroadcast",
            "ncclSend",
            "ncclRecv",
        ]
        and vllm_probe["gathered_shape"] == [52]
        and vllm_probe["recv_shape"] == [13]
        and vllm_probe["broadcast_identity"] is True
        and vllm_probe["send_none"] is True
        and vllm_probe["clock_ps"] == 321_000
        and vllm_probe["compat_events"] == legacy_vllm_4_8
    )
    b10_ok = (
        sglang_probe["native_entry_functions"]
        == [
            "ncclAllGather",
            "ncclAllGather",
            "ncclAllGather",
            "ncclBroadcast",
            "ncclSend",
            "ncclRecv",
        ]
        and sglang_probe["gathered_shape"] == [52]
        and sglang_probe["ag_list_return_none"] is True
        and sglang_probe["ag_zero_list_return_none"] is True
        and sglang_probe["ag_vs_list_same_stack"] is True
        and sglang_probe["broadcast_identity"] is True
        and sglang_probe["send_none"] is True
        and sglang_probe["recv_shape"] == [13]
        and sglang_probe["stub_tp_payload_bytes"] == 4_096
        and sglang_probe["stub_tp_head_fn"] == "ncclAllReduce"
        and sglang_probe["clock_ps"] == 321_000
        and sglang_probe["compat_events"] == legacy_sgl_4_8
    )

    # E1: all_reduce reference stack preservation (4 rows).
    e1_rows: list[dict[str, Any]] = []
    for label, cls in (("vllm", VllmSimGroupCoordinator), ("sglang", SglangSimGroupCoordinator)):
        for route in (NcclRoute.INTRA_NODE, NcclRoute.INTER_NODE):
            clk = VirtualClock(start_ps=123_000)
            grp = cls(
                group_name="tp",
                ranks=(0, 1, 2, 3),
                rank=0,
                local_rank=0,
                clock=clk,
                route=route,
                stack_config=NcclStackConfig(
                    channel_count=1, chunk_bytes=1_024, fifo_slots_per_channel=2
                ),
            )
            grp.all_reduce(ShapeTensor((1, 1_024), dtype=FLOAT32, element_size_bytes=4))
            ev = grp.events[0]
            funcs = tuple(item.function for item in ev.stack_events)
            ok = (
                ev.work == CollectiveWork("all-reduce", (0, 1, 2, 3), 4_096, "ring")
                and (
                    funcs == EXPECTED_REFERENCE_STACK
                    if route is NcclRoute.INTRA_NODE
                    else (funcs[0] == "ncclAllReduce" and len(ev.stack_events) > 14)
                )
                and _check_stream(clk, 123_000, grp.stack_events)
            )
            e1_rows.append(
                {
                    "id": f"E1_{label}_{route.value}",
                    "group": "E1_all_reduce_reference_stack_preservation",
                    "status": "PASS" if ok else "FAIL",
                }
            )

    # E2 & G3: compatibility off path JSON digest preservation across (2,4) x (8,16).
    e2_rows: list[dict[str, Any]] = []
    g3_ok = True
    for gsize, ext in ((2, 8), (2, 16), (4, 8), (4, 16)):
        v_c = VllmSimGroupCoordinator(
            group_name="tp",
            ranks=tuple(range(gsize)),
            rank=0,
            local_rank=0,
            clock=VirtualClock(start_ps=123_000),
            stack_config=NcclStackConfig(
                channel_count=1, chunk_bytes=4, fifo_slots_per_channel=2
            ),
            native_stack_entries=False,
        )
        s_c = SglangSimGroupCoordinator(
            group_name="tp",
            ranks=tuple(range(gsize)),
            rank=0,
            local_rank=0,
            clock=VirtualClock(start_ps=123_000),
            stack_config=NcclStackConfig(
                channel_count=1, chunk_bytes=4, fifo_slots_per_channel=2
            ),
            native_stack_entries=False,
        )
        t = ShapeTensor((4, ext), dtype=FLOAT32, element_size_bytes=4)
        parts = [t.new_empty(t.shape) for _ in range(gsize)]
        v_c.all_reduce(t)
        v_c.all_gather(t, dim=1)
        v_c.broadcast(t, src=0)
        v_c.send(t, dst=1)
        v_c.recv((4, ext), FLOAT32, src=1)

        s_c.all_reduce(t)
        s_c.all_gather(t, dim=1)
        s_c.all_gather(t, dim=1, output_tensor_list=parts)
        s_c.broadcast(t, src=0)
        s_c.send(t, dst=1)
        s_c.recv((4, ext), FLOAT32, src=1)

        v_json = [coordinator_event_to_json(ev) for ev in v_c.events]
        s_json = [coordinator_event_to_json(ev) for ev in s_c.events]
        v_exp = _legacy_reference_events_json(
            is_sglang=False, group_size=gsize, extent=ext
        )
        s_exp = _legacy_reference_events_json(
            is_sglang=True, group_size=gsize, extent=ext
        )
        cell_ok = v_json == v_exp and s_json == s_exp
        if not cell_ok:
            g3_ok = False
        e2_rows.append(
            {
                "id": f"E2_compat_g{gsize}_e{ext}",
                "group": "E2_compatibility_off_path_json_digest_preservation",
                "status": "PASS" if cell_ok else "FAIL",
                "vllm_sha256": hashlib.sha256(_canonical_bytes(v_json)).hexdigest(),
                "sglang_sha256": hashlib.sha256(_canonical_bytes(s_json)).hexdigest(),
            }
        )

    # E4: singleton identity bypass (4 rows).
    e4_rows: list[dict[str, Any]] = []
    for label, cls, has_list in (
        ("vllm_native", VllmSimGroupCoordinator, False),
        ("vllm_compat", VllmSimGroupCoordinator, False),
        ("sglang_native", SglangSimGroupCoordinator, True),
        ("sglang_compat", SglangSimGroupCoordinator, True),
    ):
        clk = VirtualClock(start_ps=123_000)
        grp = cls(
            group_name="tp",
            ranks=(0,),
            rank=0,
            local_rank=0,
            clock=clk,
            native_stack_entries=label.endswith("native"),
        )
        t = ShapeTensor((3, 5), dtype=FLOAT32, element_size_bytes=4)
        grp.all_reduce(t)
        grp.all_gather(t, dim=1)
        if has_list:
            grp.all_gather(t, dim=1, output_tensor_list=[t.new_empty(t.shape)])
        grp.broadcast(t, src=0)
        grp.send(t, dst=0)
        grp.recv((3, 5), FLOAT32, src=0)
        ok = (
            grp.stack_events == ()
            and all(ev.stack_disposition == "singleton_bypass" for ev in grp.events)
            and all(ev.stack_events == () for ev in grp.events)
            and clk.now_ps == 123_000
        )
        e4_rows.append(
            {
                "id": f"E4_{label}_singleton",
                "group": "E4_singleton_identity_bypass",
                "status": "PASS" if ok else "FAIL",
            }
        )

    # G4: SGLang frozen step-record fixtures unchanged.
    exp_flag = FROZEN_FLAG_IDENTITY_FIXTURE.read_bytes().replace(b"\r\n", b"\n")
    exp_samp = FROZEN_SAMPLED_IDENTITY_FIXTURE.read_bytes().replace(b"\r\n", b"\n")
    fix_dir = resolved_out / "step_fixtures"
    g4_ok = (
        _stream_sglang_step_fixture(
            fix_dir / "off_legacy.jsonl",
            sample_identity=False,
            bind_tp=False,
            native_stack_entries=True,
        )
        == exp_flag
        and _stream_sglang_step_fixture(
            fix_dir / "on_native_legacy.jsonl",
            sample_identity=False,
            bind_tp=True,
            native_stack_entries=True,
        )
        == exp_flag
        and _stream_sglang_step_fixture(
            fix_dir / "on_compat_legacy.jsonl",
            sample_identity=False,
            bind_tp=True,
            native_stack_entries=False,
        )
        == exp_flag
        and _stream_sglang_step_fixture(
            fix_dir / "off_sampled.jsonl",
            sample_identity=True,
            bind_tp=False,
            native_stack_entries=True,
        )
        == exp_samp
        and _stream_sglang_step_fixture(
            fix_dir / "on_native_sampled.jsonl",
            sample_identity=True,
            bind_tp=True,
            native_stack_entries=True,
        )
        == exp_samp
        and _stream_sglang_step_fixture(
            fix_dir / "on_compat_sampled.jsonl",
            sample_identity=True,
            bind_tp=True,
            native_stack_entries=False,
        )
        == exp_samp
    )

    # G5: signature and annotation audit across vLLM and SGLang coordinators.
    g5_ok = (
        tuple(inspect.signature(VllmSimGroupCoordinator.all_gather).parameters)
        == ("self", "input_", "dim")
        and tuple(inspect.signature(SglangSimGroupCoordinator.all_gather).parameters)
        == ("self", "input_", "dim", "output_tensor_list")
        and str(inspect.signature(SglangSimGroupCoordinator.all_gather))
        == "(self, input_: 'torch.Tensor', dim: 'int' = -1, output_tensor_list: 'Optional[List[torch.Tensor]]' = None) -> 'torch.Tensor'"
        and b9_ok
        and b10_ok
    )

    # R1..R6 and G6.
    def _expect_raises(exc_cls: type[BaseException], fn: Any) -> bool:
        try:
            fn()
        except exc_cls:
            return True
        return False

    r_grp = SglangSimGroupCoordinator(
        group_name="tp",
        ranks=(0, 1),
        rank=0,
        local_rank=0,
        clock=VirtualClock(start_ps=10_000),
    )
    t_small = ShapeTensor((2, 3), element_size_bytes=4)
    r1_ok = (
        _expect_raises(ValueError, lambda: r_grp.broadcast(t_small, src=2))
        and _expect_raises(ValueError, lambda: r_grp.send(t_small, dst=2))
        and _expect_raises(ValueError, lambda: r_grp.recv((2, 3), FLOAT32, src=-1))
        and r_grp.events == ()
    )
    r_grp.send(t_small, dst=1)
    r1_ok = r1_ok and r_grp.events[0].operation_id == "tp:send:0"

    r2_grp = SglangSimGroupCoordinator(
        group_name="tp",
        ranks=(0, 1),
        rank=0,
        local_rank=0,
        clock=VirtualClock(start_ps=10_000),
    )
    r2_ok = (
        _expect_raises(
            ValueError,
            lambda: r2_grp.all_gather(t_small, output_tensor_list=[t_small]),
        )
        and _expect_raises(
            ValueError,
            lambda: r2_grp.all_gather(
                t_small, output_tensor_list=[t_small, ShapeTensor((3, 2))]
            ),
        )
        and r2_grp.events == ()
    )

    r3_grp = VllmSimGroupCoordinator(
        group_name="tp",
        ranks=(0, 1),
        rank=0,
        local_rank=0,
        clock=VirtualClock(start_ps=10_000),
    )
    r3_ok = (
        _expect_raises(ValueError, lambda: r3_grp.all_gather(t_small, dim=2))
        and _expect_raises(TypeError, lambda: r3_grp.all_gather(t_small, dim=True))  # type: ignore[arg-type]
        and r3_grp.events == ()
    )

    r4_stk = NcclStack(clock=VirtualClock(start_ps=10_000), config=ext_cfg)
    r4_cm = ncclCommInitRank(r4_stk, nranks=2, communicator_id="tp", rank=0)
    r4_before = len(r4_stk.events)
    r4_ok = (
        _expect_raises(
            ValueError,
            lambda: ncclAllGather(
                r4_cm, payload_bytes=-1, operation_id="op", route=NcclRoute.INTRA_NODE
            ),
        )
        and _expect_raises(
            TypeError,
            lambda: ncclBroadcast(
                r4_cm,
                payload_bytes=True,  # type: ignore[arg-type]
                root=0,
                operation_id="op",
                route=NcclRoute.INTRA_NODE,
            ),
        )
        and _expect_raises(
            ValueError,
            lambda: ncclSend(
                r4_cm,
                payload_bytes=-5,
                peer=1,
                operation_id="op",
                route=NcclRoute.INTRA_NODE,
            ),
        )
        and _expect_raises(
            ValueError,
            lambda: ncclRecv(
                r4_cm,
                payload_bytes=-5,
                peer=1,
                operation_id="op",
                route=NcclRoute.INTRA_NODE,
            ),
        )
        and len(r4_stk.events) == r4_before
    )

    r5_grp = SglangSimGroupCoordinator(
        group_name="tp",
        ranks=(0, 1, 2, 3),
        rank=0,
        local_rank=0,
        clock=VirtualClock(start_ps=10_000),
        stack_config=NcclStackConfig(channel_count=1, chunk_bytes=1),
        native_stack_entries=False,
    )
    r5_ok = (
        _expect_raises(
            ValueError,
            lambda: r5_grp.all_gather(ShapeTensor((5,), element_size_bytes=2), dim=0),
        )
        and _expect_raises(
            ValueError,
            lambda: r5_grp.send(ShapeTensor((5,), element_size_bytes=2), dst=1),
        )
        and r5_grp.events == ()
    )
    r5_grp.broadcast(ShapeTensor((0,), element_size_bytes=4), src=0)
    r5_ok = (
        r5_ok
        and r5_grp.events[0].operation_id == "tp:broadcast:0"
        and r5_grp.events[0].stack_disposition == "zero_payload_bypass"
    )
    if not r5_ok:
        g3_ok = False

    reg_stk = NcclStack(
        clock=VirtualClock(start_ps=10_000),
        config=NcclStackConfig(channel_count=2, chunk_bytes=4, fifo_slots_per_channel=2),
    )
    reg_cm = ncclCommInitRank(
        reg_stk,
        nranks=2,
        communicator_id="reg",
        rank=0,
        require_buffer_registration=True,
    )
    reg_before = len(reg_stk.events)
    r6_ok = True
    for fn, kw in (
        (ncclAllReduce, {"payload_bytes": 16}),
        (ncclAllGather, {"payload_bytes": 7}),
        (ncclBroadcast, {"payload_bytes": 7, "root": 0}),
        (ncclSend, {"payload_bytes": 7, "peer": 1}),
        (ncclRecv, {"payload_bytes": 7, "peer": 1}),
    ):
        if not _expect_raises(
            ValueError,
            lambda f=fn, k=kw: f(
                reg_cm,
                operation_id="unreg",
                route=NcclRoute.INTER_NODE,
                buffer_id="b0",
                **k,
            ),
        ):
            r6_ok = False
    r6_ok = r6_ok and len(reg_stk.events) == reg_before
    ncclNetRegMr(reg_cm, buffer_id="b0", buffer_bytes=64, declared_cost_ps=1_000)
    g6_ok = r6_ok
    for idx, (fn, kw) in enumerate(
        (
            (ncclAllReduce, {"payload_bytes": 16}),
            (ncclAllGather, {"payload_bytes": 7}),
            (ncclBroadcast, {"payload_bytes": 7, "root": 0}),
            (ncclSend, {"payload_bytes": 7, "peer": 1}),
            (ncclRecv, {"payload_bytes": 7, "peer": 1}),
        )
    ):
        res = fn(
            reg_cm,
            operation_id=f"reg:{idx}",
            route=NcclRoute.INTER_NODE,
            buffer_id="b0",
            **kw,
        )
        if not res.events:
            g6_ok = False
    if not _check_stream(reg_stk.clock, 10_000, reg_stk.events):
        g6_ok = False

    fatal_guards = [
        {
            "id": "G1_external_out_dir_and_frozen_expectations_sha",
            "status": "PASS",
            "expectations_sha256": exp_sha,
            "expectations_freeze_commit": EXPECTATIONS_FREEZE_COMMIT,
            "run_commit": _git("rev-parse", "HEAD"),
        },
        {
            "id": "G2_nccl_event_stream_causality_and_zero_time_clock",
            "status": "PASS" if zero_clock_drift_ok else "FAIL",
            "validated_stream_count": validated_stream_count,
        },
        {
            "id": "G3_compatibility_off_path_byte_and_timestamp_identity",
            "status": "PASS" if g3_ok else "FAIL",
        },
        {
            "id": "G4_frozen_sglang_step_record_fixtures_unchanged",
            "status": "PASS" if g4_ok else "FAIL",
        },
        {
            "id": "G5_pinned_vllm_and_sglang_signature_and_ast_audit",
            "status": "PASS" if g5_ok else "FAIL",
            "vllm_version": vllm_probe["vllm_version"],
            "sglang_version": sglang_probe["sglang_version"],
        },
        {
            "id": "G6_buffer_registration_gate_enforced_across_all_five_entries",
            "status": "PASS" if g6_ok else "FAIL",
        },
    ]

    behavioral_instances = [
        {
            "id": "B1_all_gather_native_ring_identity_and_shape",
            "status": "PASS" if b1_ok else "FAIL",
        },
        {
            "id": "B2_sglang_all_gather_output_list_form_native_identity",
            "status": "PASS" if b2_ok else "FAIL",
        },
        {
            "id": "B3_broadcast_root_interior_leaf_peer_roles",
            "status": "PASS" if b3_ok else "FAIL",
        },
        {
            "id": "B4_send_directed_p2p_identity_and_proxy_leg",
            "status": "PASS" if b4_ok else "FAIL",
        },
        {
            "id": "B5_recv_directed_p2p_identity_and_receive_proxy_leg",
            "status": "PASS" if b5_ok else "FAIL",
        },
        {
            "id": "B6_zero_payload_explicit_native_representation",
            "status": "PASS" if b6_ok else "FAIL",
        },
        {
            "id": "B7_non_divisible_payload_domain_extension_and_byte_conservation",
            "status": "PASS" if b7_ok else "FAIL",
        },
        {
            "id": "B8_shared_vllm_and_sglang_event_identity_across_native_entries",
            "status": "PASS" if b8_ok else "FAIL",
        },
        {
            "id": "B9_live_pinned_vllm_environment_native_and_compat_execution",
            "status": "PASS" if b9_ok else "FAIL",
            "vllm_version": vllm_probe["vllm_version"],
            "native_entry_functions": vllm_probe["native_entry_functions"],
        },
        {
            "id": "B10_live_pinned_sglang_environment_native_output_list_and_compat_execution",
            "status": "PASS" if b10_ok else "FAIL",
            "sglang_version": sglang_probe["sglang_version"],
            "native_entry_functions": sglang_probe["native_entry_functions"],
        },
    ]

    exact_oracle_rows = [*e1_rows, *e2_rows, *e3_rows, *e4_rows]

    refusal_controls = [
        {
            "id": "R1_invalid_peer_or_root_refused_before_consuming_operation_id",
            "status": "PASS" if r1_ok else "FAIL",
        },
        {
            "id": "R2_sglang_output_list_mismatch_refused_before_consuming_operation_id",
            "status": "PASS" if r2_ok else "FAIL",
        },
        {
            "id": "R3_all_gather_invalid_dim_refused_before_consuming_operation_id",
            "status": "PASS" if r3_ok else "FAIL",
        },
        {
            "id": "R4_negative_or_non_int_payload_refused_in_native_entries",
            "status": "PASS" if r4_ok else "FAIL",
        },
        {
            "id": "R5_compatibility_off_path_still_refuses_non_ring_divisible_payload",
            "status": "PASS" if r5_ok else "FAIL",
        },
        {
            "id": "R6_unregistered_buffer_refused_when_registration_gate_enabled",
            "status": "PASS" if r6_ok else "FAIL",
        },
    ]

    def _tally(rows: list[dict[str, Any]]) -> dict[str, int]:
        return {
            "passed": sum(row["status"] == "PASS" for row in rows),
            "failed": sum(row["status"] == "FAIL" for row in rows),
            "total": len(rows),
        }

    tallies = {
        "fatal_guards": _tally(fatal_guards),
        "scored_behavioral_instances": _tally(behavioral_instances),
        "exact_oracle_rows": _tally(exact_oracle_rows),
        "scored_refusal_controls": _tally(refusal_controls),
    }
    all_pass = all(group["failed"] == 0 for group in tallies.values())
    results = {
        "schema": RESULTS_SCHEMA,
        "study_id": expectations["study_id"],
        "task_ids": expectations["task_ids"],
        "pre_registered": True,
        "calibration_claim": False,
        "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "chronology": {
            "expectations_freeze_commit": EXPECTATIONS_FREEZE_COMMIT,
            "expectations_sha256": exp_sha,
            "run_commit": _git("rev-parse", "HEAD"),
        },
        "verdict": "PASS" if all_pass else "FAIL",
        "evidence_class_tallies": tallies,
        "fatal_guards": fatal_guards,
        "scored_behavioral_instances": behavioral_instances,
        "exact_oracle_rows": exact_oracle_rows,
        "scored_refusal_controls": refusal_controls,
    }
    (resolved_out / "results.json").write_bytes(_canonical_bytes(results))
    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--vllm-python", default=sys.executable)
    parser.add_argument("--sglang-python", default=sys.executable)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    results = run_study(
        args.out_dir,
        vllm_python=args.vllm_python,
        sglang_python=args.sglang_python,
    )
    print(
        json.dumps(
            {
                "verdict": results["verdict"],
                "evidence_class_tallies": results["evidence_class_tallies"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if results["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
