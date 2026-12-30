# SPDX-FileCopyrightText: Copyright (c) 2026 Yifeng Wang
# SPDX-License-Identifier: Apache-2.0
"""Run or check the pre-registered TRAF-9 MoE layer-ordering study."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[1]
if os.fspath(REPO_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(REPO_ROOT))

from simllm.backends import (
    HtsimRequestMetricReducer,
    HtsimRnicConfig,
    HtsimStepSink,
    HtsimStepSinkConfig,
    SerialStepLowerer,
    SerialStepLowererConfig,
    run_htsim_rnic,
)
from simllm.compute import (
    ComputeProvider,
    DurationEstimate,
    ModelDims,
    RoutedComputeConfig,
)
from simllm.core import (
    CollectiveWork,
    ComputeWork,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
)
from simllm.goal import GoalTrace, to_binary
from simllm.placement import PlacementManifest, RankPlacement
from simllm.traffic import (
    MOE_LAYER_ORDERING_SHARED_OVERLAP,
    MOE_LAYER_ORDERING_SPLIT,
    MOE_LAYER_ORDERING_WHOLE_SERIAL,
    MoeLayerComputeSplit,
    render_step_goal,
)

EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
FREEZE_COMMIT = "0c8eb1a0335b4c3671b573dae6dfc48d7568e373"
FREEZE_EXPECTATIONS_LF_SHA256 = (
    "bdfc66b22f675ff8d531c246e999af0c86af3ababdf76992dd4b89b32165f226"
)
LINKSPEED_BPS = 400_000_000_000


class _StepAdaptiveProvider(ComputeProvider):
    """Deterministic per-step compute provider: 16 us prefill, 8 us decode per layer."""

    def estimate(self, kernel, gpu):
        tokens = dict(kernel.config).get("new_tokens", 1)
        per_layer_ps = 16_000_000 if int(tokens) > 1 else 8_000_000
        layers = dict(kernel.config).get("num_layers", 1)
        return DurationEstimate(
            duration_ps=per_layer_ps * int(layers),
            bound="measured",
        )


class _FixedWholeProvider(ComputeProvider):
    def __init__(self, total_ps: int) -> None:
        self._total_ps = total_ps

    def estimate(self, kernel, gpu):
        return DurationEstimate(duration_ps=self._total_ps, bound="measured")


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _is_ancestor(older: str, newer: str) -> bool:
    return (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", older, newer],
            cwd=REPO_ROOT,
            check=False,
        ).returncode
        == 0
    )


def _configured_exec(env_name: str) -> Path:
    raw = os.environ.get(env_name)
    if not raw:
        raise RuntimeError(f"required environment variable {env_name} is unset")
    path = Path(raw)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise RuntimeError(f"{env_name} does not name an executable file")
    return path


def _moe_dims(num_layers: int, *, top_k: int = 4) -> ModelDims:
    return ModelDims(
        num_layers=num_layers,
        hidden_size=1_024,
        intermediate_size=2_048,
        num_heads=16,
        num_kv_heads=8,
        head_size=64,
        vocab_size=4_096,
        dtype_bytes=2,
        num_experts=16,
        top_k=top_k,
        moe_intermediate_size=512,
    )


def _dense_dims(num_layers: int = 2) -> ModelDims:
    return ModelDims(
        num_layers=num_layers,
        hidden_size=1_024,
        intermediate_size=2_048,
        num_heads=16,
        num_kv_heads=8,
        head_size=64,
        vocab_size=4_096,
        dtype_bytes=2,
    )


def _manifest(hosts: tuple[str, ...]) -> PlacementManifest:
    counts: dict[str, int] = {}
    ranks = []
    for global_rank, host in enumerate(hosts):
        local = counts.get(host, 0)
        counts[host] = local + 1
        ranks.append(
            RankPlacement(global_rank=global_rank, hostname=host, local_rank=local)
        )
    return PlacementManifest(ranks=ranks)


def _prefill_record(tokens: int, step_index: int = 0, vtime: int = 0) -> StepRecord:
    return StepRecord(
        step_index=step_index,
        virtual_time_ps=vtime,
        scheduled=[
            ScheduledRequest(
                "req-0",
                RequestPhase.PREFILL,
                num_new_tokens=tokens,
                context_length=tokens,
            )
        ],
        num_sampled=1,
    )


def _execute_goal(
    trace: GoalTrace,
    *,
    stem: Path,
    profile: str,
    txt2bin_bin: Path,
    htsim_bin: Path,
):
    goal_path = trace.write(stem.with_suffix(".goal"))
    bin_path = stem.with_suffix(".bin")
    csv_path = stem.with_suffix(f".{profile}.csv")
    to_binary(goal_path, bin_path, tool=txt2bin_bin)
    return run_htsim_rnic(
        HtsimRnicConfig(
            goal_bin=bin_path,
            profile=profile,
            linkspeed_bps=LINKSPEED_BPS,
            completion_csv=csv_path,
        ),
        binary=htsim_bin,
        timeout_s=300,
    )


def _evaluate_worker(workdir: Path) -> dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=True)
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    txt2bin_bin = _configured_exec("SIMLLM_TXT2BIN")
    htsim_bin = _configured_exec("SIMLLM_HTSIM_RNIC")

    all_quiescent = True
    zero_calc0_in_split = True
    bytes_and_work_conserved = True

    def _run_trace(
        label: str,
        trace: GoalTrace,
        profile: str,
        *,
        is_split: bool,
        expected_msg_bytes: int | None = None,
    ):
        nonlocal all_quiescent, zero_calc0_in_split, bytes_and_work_conserved
        if is_split and "calc 0\n" in trace.render():
            zero_calc0_in_split = False
        if (
            expected_msg_bytes is not None
            and sum(m.payload_bytes for m in trace.messages) != expected_msg_bytes
        ):
            bytes_and_work_conserved = False
        res = _execute_goal(
            trace,
            stem=workdir / label,
            profile=profile,
            txt2bin_bin=txt2bin_bin,
            htsim_bin=htsim_bin,
        )
        if not res.quiescent:
            all_quiescent = False
        return res

    # For W=4, hidden=1024, dtype=2, top_k=4 -> 8192 B/token total across W=4 -> 2048 B/pair/token.
    # 32 tokens -> 65,536 B/pair!
    dims_2l = _moe_dims(2, top_k=4)
    rec_w4_64k = _prefill_record(32)

    # G2: default whole-layer-serial byte-identical GOAL, ExecutionGraph, and StepResult
    base_goal = render_step_goal(
        rec_w4_64k,
        dims_2l,
        (0,),
        20_000,
        ep_ranks=(0, 1, 2, 3),
        uniform_tokens_per_rank=32,
    )
    explicit_whole_goal = render_step_goal(
        rec_w4_64k,
        dims_2l,
        (0,),
        20_000,
        ep_ranks=(0, 1, 2, 3),
        uniform_tokens_per_rank=32,
        moe_layer_split=MoeLayerComputeSplit(ordering=MOE_LAYER_ORDERING_WHOLE_SERIAL),
    )
    base_graph = SerialStepLowerer(
        SerialStepLowererConfig(
            dims=dims_2l,
            tp_ranks=(0, 1, 2, 3),
            ep_ranks=(0, 1, 2, 3),
            provider=_FixedWholeProvider(40_000_000),
        )
    ).lower(rec_w4_64k)
    explicit_whole_graph = SerialStepLowerer(
        SerialStepLowererConfig(
            dims=dims_2l,
            tp_ranks=(0, 1, 2, 3),
            ep_ranks=(0, 1, 2, 3),
            provider=_FixedWholeProvider(40_000_000),
            moe_layer_split=MoeLayerComputeSplit(
                ordering=MOE_LAYER_ORDERING_WHOLE_SERIAL
            ),
        )
    ).lower(rec_w4_64k)
    sink_base = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0, 1, 2, 3),
            ep_ranks=(0, 1, 2, 3),
            dims=dims_2l,
            workdir=workdir / "g2-sink-base",
            placement_manifest=_manifest(("node",) * 4),
            provider=_FixedWholeProvider(40_000_000),
        )
    )(rec_w4_64k)
    sink_whole = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0, 1, 2, 3),
            ep_ranks=(0, 1, 2, 3),
            dims=dims_2l,
            workdir=workdir / "g2-sink-whole",
            placement_manifest=_manifest(("node",) * 4),
            provider=_FixedWholeProvider(40_000_000),
            moe_layer_split=MoeLayerComputeSplit(
                ordering=MOE_LAYER_ORDERING_WHOLE_SERIAL
            ),
        )
    )(rec_w4_64k)
    g2_held = (
        base_goal.render() == explicit_whole_goal.render()
        and base_graph == explicit_whole_graph
        and sink_base == sink_whole
    )
    base_msg_bytes = sum(m.payload_bytes for m in base_goal.messages)

    # E1: balanced split 2-layer W=4 fluid makespan conservation + -12,000,000 ps release shift
    whole_e1_run = _run_trace(
        "e1-whole",
        base_goal,
        "rnic-nn-fluid",
        is_split=False,
        expected_msg_bytes=base_msg_bytes,
    )
    split_e1_goal = render_step_goal(
        rec_w4_64k,
        dims_2l,
        (0,),
        20_000,
        ep_ranks=(0, 1, 2, 3),
        uniform_tokens_per_rank=32,
        moe_layer_split=MoeLayerComputeSplit(
            ordering=MOE_LAYER_ORDERING_SPLIT,
            pre_dispatch_ns=8_000,
            routed_expert_ns=12_000,
        ),
    )
    split_e1_run = _run_trace(
        "e1-split",
        split_e1_goal,
        "rnic-nn-fluid",
        is_split=True,
        expected_msg_bytes=base_msg_bytes,
    )
    whole_l0_disp_start = min(
        f.start_time_ps for f in whole_e1_run.flows if f.tag == 1000
    )
    split_l0_disp_start = min(
        f.start_time_ps for f in split_e1_run.flows if f.tag == 1000
    )
    e1_exp = expectations["exact_oracles"][
        "E1_balanced_split_2layer_w4_makespan_conservation"
    ]
    e1_ok = (
        whole_e1_run.job_completion_time_ps() == e1_exp["whole_layer_makespan_ps"]
        and split_e1_run.job_completion_time_ps() == e1_exp["split_makespan_ps"]
        and (
            split_e1_run.job_completion_time_ps()
            - whole_e1_run.job_completion_time_ps()
        )
        == e1_exp["makespan_delta_ps"]
        and (split_l0_disp_start - whole_l0_disp_start)
        == e1_exp["layer0_dispatch_release_shift_ps"]
    )

    # E2, E3, and B1: shared_expert_ns sweep {0, 4000, 10000, 25000} on 2-layer W=4 rnic-nn-fluid
    shared_sweep_rows = {}
    b1_max_residual = 0
    routed_branch_ps = expectations["behavioral_families"][
        "F1_shared_expert_overlap_envelope"
    ][0]["routed_branch_ps"]
    for s_ns in (0, 4_000, 10_000, 25_000):
        non_ov_goal = render_step_goal(
            rec_w4_64k,
            dims_2l,
            (0,),
            12_000 + s_ns,
            ep_ranks=(0, 1, 2, 3),
            uniform_tokens_per_rank=32,
            moe_layer_split=MoeLayerComputeSplit(
                ordering=MOE_LAYER_ORDERING_SPLIT,
                pre_dispatch_ns=6_000,
                routed_expert_ns=6_000,
                shared_expert_ns=s_ns,
            ),
        )
        non_ov_run = _run_trace(
            f"f1-nonov-s{s_ns}",
            non_ov_goal,
            "rnic-nn-fluid",
            is_split=True,
            expected_msg_bytes=base_msg_bytes,
        )
        if s_ns == 0:
            ov_jct = non_ov_run.job_completion_time_ps()
        else:
            ov_goal = render_step_goal(
                rec_w4_64k,
                dims_2l,
                (0,),
                12_000 + s_ns,
                ep_ranks=(0, 1, 2, 3),
                uniform_tokens_per_rank=32,
                moe_layer_split=MoeLayerComputeSplit(
                    ordering=MOE_LAYER_ORDERING_SHARED_OVERLAP,
                    pre_dispatch_ns=6_000,
                    routed_expert_ns=6_000,
                    shared_expert_ns=s_ns,
                ),
            )
            ov_run = _run_trace(
                f"f1-ov-s{s_ns}",
                ov_goal,
                "rnic-nn-fluid",
                is_split=True,
                expected_msg_bytes=base_msg_bytes,
            )
            ov_jct = ov_run.job_completion_time_ps()
        non_ov_jct = non_ov_run.job_completion_time_ps()
        saved_ps = non_ov_jct - ov_jct
        expected_saved = 2 * min(s_ns * 1_000, routed_branch_ps)
        b1_max_residual = max(b1_max_residual, abs(saved_ps - expected_saved))
        shared_sweep_rows[str(s_ns)] = {
            "non_overlap_ps": non_ov_jct,
            "overlap_ps": ov_jct,
            "saved_ps": saved_ps,
            "expected_saved_ps": expected_saved,
        }

    e2_exp = expectations["exact_oracles"]["E2_shared_overlap_sub_branch_10us_2layer_w4"]
    e2_ok = (
        shared_sweep_rows["10000"]["non_overlap_ps"] == e2_exp["non_overlap_makespan_ps"]
        and shared_sweep_rows["10000"]["overlap_ps"] == e2_exp["overlap_makespan_ps"]
        and shared_sweep_rows["10000"]["saved_ps"] == e2_exp["saved_ps"]
    )
    e3_exp = expectations["exact_oracles"][
        "E3_shared_overlap_super_branch_25us_2layer_w4"
    ]
    e3_ok = (
        shared_sweep_rows["25000"]["non_overlap_ps"] == e3_exp["non_overlap_makespan_ps"]
        and shared_sweep_rows["25000"]["overlap_ps"] == e3_exp["overlap_makespan_ps"]
        and shared_sweep_rows["25000"]["saved_ps"] == e3_exp["saved_ps"]
    )
    b1_ok = b1_max_residual == 0

    # B2: packet rnic-nn across W in {2, 4, 8} with shared_expert_ns = 10,000 (65,536 B/pair at each W)
    b2_rows = {}
    b2_ok = True
    for w in (2, 4, 8):
        # tokens * 4 * 1024 * 2 / w = 65,536 -> tokens = 8 * w
        u_tok = 8 * w
        rec_w = _prefill_record(u_tok)
        ep_w = tuple(range(w))
        base_only_routed_goal = render_step_goal(
            rec_w,
            dims_2l,
            (0,),
            12_000,
            ep_ranks=ep_w,
            uniform_tokens_per_rank=u_tok,
            moe_layer_split=MoeLayerComputeSplit(
                ordering=MOE_LAYER_ORDERING_SPLIT,
                pre_dispatch_ns=6_000,
                routed_expert_ns=6_000,
                shared_expert_ns=0,
            ),
        )
        base_only_run = _run_trace(
            f"b2-w{w}-routedonly",
            base_only_routed_goal,
            "rnic-nn",
            is_split=True,
        )
        # 2 layers: base_only_jct = 2 * (6_000_000 + T_routed_branch_nn)
        routed_branch_nn_ps = (base_only_run.job_completion_time_ps() - 12_000_000) // 2

        non_ov_nn = _run_trace(
            f"b2-w{w}-nonov",
            render_step_goal(
                rec_w,
                dims_2l,
                (0,),
                22_000,
                ep_ranks=ep_w,
                uniform_tokens_per_rank=u_tok,
                moe_layer_split=MoeLayerComputeSplit(
                    ordering=MOE_LAYER_ORDERING_SPLIT,
                    pre_dispatch_ns=6_000,
                    routed_expert_ns=6_000,
                    shared_expert_ns=10_000,
                ),
            ),
            "rnic-nn",
            is_split=True,
        ).job_completion_time_ps()
        ov_nn = _run_trace(
            f"b2-w{w}-ov",
            render_step_goal(
                rec_w,
                dims_2l,
                (0,),
                22_000,
                ep_ranks=ep_w,
                uniform_tokens_per_rank=u_tok,
                moe_layer_split=MoeLayerComputeSplit(
                    ordering=MOE_LAYER_ORDERING_SHARED_OVERLAP,
                    pre_dispatch_ns=6_000,
                    routed_expert_ns=6_000,
                    shared_expert_ns=10_000,
                ),
            ),
            "rnic-nn",
            is_split=True,
        ).job_completion_time_ps()
        expected_ov_nn = 2 * (6_000_000 + max(10_000_000, routed_branch_nn_ps))
        saved_nn = non_ov_nn - ov_nn
        expected_saved_nn = 2 * min(10_000_000, routed_branch_nn_ps)
        if ov_nn != expected_ov_nn or saved_nn < expected_saved_nn:
            b2_ok = False
        b2_rows[str(w)] = {
            "routed_branch_nn_ps": routed_branch_nn_ps,
            "non_overlap_nn_ps": non_ov_nn,
            "overlap_nn_ps": ov_nn,
            "saved_nn_ps": saved_nn,
        }

    # E4 and B3: skewed routed-expert compute on 1-layer W=4 {10000, 16000, 25000} ns (sum = 40000 ns)
    dims_1l = _moe_dims(1, top_k=4)
    rec_1l_w4 = _prefill_record(32)
    skew_fluid_jcts = []
    skew_nn_jcts = []
    whole_skew_invariants = []
    for hot_ns in (10_000, 16_000, 25_000):
        cold_ns = (40_000 - hot_ns) // 3
        per_rank_map = {0: hot_ns, 1: cold_ns, 2: cold_ns, 3: cold_ns}
        fl_run = _run_trace(
            f"b3-fluid-hot{hot_ns}",
            render_step_goal(
                rec_1l_w4,
                dims_1l,
                (0,),
                16_000,
                ep_ranks=(0, 1, 2, 3),
                uniform_tokens_per_rank=32,
                moe_layer_split=MoeLayerComputeSplit(
                    ordering=MOE_LAYER_ORDERING_SPLIT,
                    pre_dispatch_ns=6_000,
                    routed_expert_ns=per_rank_map,
                ),
            ),
            "rnic-nn-fluid",
            is_split=True,
        )
        nn_run = _run_trace(
            f"b3-nn-hot{hot_ns}",
            render_step_goal(
                rec_1l_w4,
                dims_1l,
                (0,),
                16_000,
                ep_ranks=(0, 1, 2, 3),
                uniform_tokens_per_rank=32,
                moe_layer_split=MoeLayerComputeSplit(
                    ordering=MOE_LAYER_ORDERING_SPLIT,
                    pre_dispatch_ns=6_000,
                    routed_expert_ns=per_rank_map,
                ),
            ),
            "rnic-nn",
            is_split=True,
        )
        wh_run = _run_trace(
            f"b3-whole-hot{hot_ns}",
            render_step_goal(
                rec_1l_w4,
                dims_1l,
                (0,),
                16_000,
                ep_ranks=(0, 1, 2, 3),
                uniform_tokens_per_rank=32,
            ),
            "rnic-nn-fluid",
            is_split=False,
        )
        skew_fluid_jcts.append(fl_run.job_completion_time_ps())
        skew_nn_jcts.append(nn_run.job_completion_time_ps())
        whole_skew_invariants.append(wh_run.job_completion_time_ps())

    e4_exp = expectations["exact_oracles"][
        "E4_skewed_expert_straggler_1layer_w4_hot25us_cold5us"
    ]
    e4_ok = (
        skew_fluid_jcts[0] == e4_exp["mean_balanced_makespan_ps"]
        and skew_fluid_jcts[2] == e4_exp["skewed_makespan_ps"]
        and (skew_fluid_jcts[2] - skew_fluid_jcts[0]) == e4_exp["straggler_delta_ps"]
    )
    b3_ok = (
        skew_fluid_jcts[0] < skew_fluid_jcts[1] < skew_fluid_jcts[2]
        and skew_nn_jcts[0] < skew_nn_jcts[1] < skew_nn_jcts[2]
        and len(set(whole_skew_invariants)) == 1
    )

    # B4: packet rnic-nn W=8 (65,536 B/pair -> 64 tokens) combine transit time de-synchronization
    rec_1l_w8 = _prefill_record(64)
    ep8 = tuple(range(8))
    w8_bal_run = _run_trace(
        "b4-w8-bal",
        render_step_goal(
            rec_1l_w8,
            dims_1l,
            (0,),
            16_000,
            ep_ranks=ep8,
            uniform_tokens_per_rank=64,
            moe_layer_split=MoeLayerComputeSplit(
                ordering=MOE_LAYER_ORDERING_SPLIT,
                pre_dispatch_ns=6_000,
                routed_expert_ns=10_000,
            ),
        ),
        "rnic-nn",
        is_split=True,
    )
    w8_skew_map = {0: 25_000, **{r: 5_000 for r in range(1, 8)}}
    w8_skew_run = _run_trace(
        "b4-w8-skew",
        render_step_goal(
            rec_1l_w8,
            dims_1l,
            (0,),
            16_000,
            ep_ranks=ep8,
            uniform_tokens_per_rank=64,
            moe_layer_split=MoeLayerComputeSplit(
                ordering=MOE_LAYER_ORDERING_SPLIT,
                pre_dispatch_ns=6_000,
                routed_expert_ns=w8_skew_map,
            ),
        ),
        "rnic-nn",
        is_split=True,
    )
    bal_rank0_combine_max_fct = max(
        f.completion_time_ps - f.start_time_ps
        for f in w8_bal_run.flows
        if f.tag == 1001 and f.source == 0
    )
    skew_rank0_combine_max_fct = max(
        f.completion_time_ps - f.start_time_ps
        for f in w8_skew_run.flows
        if f.tag == 1001 and f.source == 0
    )
    b4_ok = skew_rank0_combine_max_fct < bal_rank0_combine_max_fct

    # E5 and B5: two-site TP4 != EP2 vs reducing TP4 == EP4 lowering and HtsimStepSink parity
    def _graph_coll_order(graph) -> list[str]:
        out = []
        for op in graph.operations:
            if isinstance(op.work, CollectiveWork):
                if op.work.collective == "all-reduce":
                    site = (
                        "attention-output"
                        if op.work.channel_hint == "attention"
                        else "expert-output"
                    )
                    out.append(f"tp:{site}")
                else:
                    out.append(f"ep:{op.work.channel_hint}")
        return out

    two_site_whole_graph = SerialStepLowerer(
        SerialStepLowererConfig(
            dims=dims_1l,
            tp_ranks=(0, 1, 2, 3),
            ep_ranks=(0, 1),
            provider=_FixedWholeProvider(16_000_000),
            moe_layer_split=MoeLayerComputeSplit(
                ordering=MOE_LAYER_ORDERING_WHOLE_SERIAL,
                retain_mlp_tp_allreduce=True,
            ),
        )
    ).lower(rec_1l_w4)
    two_site_split_graph = SerialStepLowerer(
        SerialStepLowererConfig(
            dims=dims_1l,
            tp_ranks=(0, 1, 2, 3),
            ep_ranks=(0, 1),
            provider=_FixedWholeProvider(16_000_000),
            moe_layer_split=MoeLayerComputeSplit(
                ordering=MOE_LAYER_ORDERING_SPLIT,
                pre_dispatch_ns=6_000,
                routed_expert_ns=10_000,
                retain_mlp_tp_allreduce=True,
            ),
        )
    ).lower(rec_1l_w4)

    for rank in (0, 1, 2, 3):
        wf = sum(
            op.work.flops
            for op in two_site_whole_graph.operations
            if isinstance(op.work, ComputeWork) and op.rank == rank
        )
        sf = sum(
            op.work.flops
            for op in two_site_split_graph.operations
            if isinstance(op.work, ComputeWork) and op.rank == rank
        )
        wb = sum(
            op.work.hbm_bytes
            for op in two_site_whole_graph.operations
            if isinstance(op.work, ComputeWork) and op.rank == rank
        )
        sb = sum(
            op.work.hbm_bytes
            for op in two_site_split_graph.operations
            if isinstance(op.work, ComputeWork) and op.rank == rank
        )
        if wf != sf or wb != sb:
            bytes_and_work_conserved = False

    e5_exp = expectations["exact_oracles"]["E5_two_site_tp4_ep2_causal_site_order"]
    e5_ok = (
        _graph_coll_order(two_site_whole_graph)
        == e5_exp["whole_layer_collective_order"]
        and _graph_coll_order(two_site_split_graph)
        == e5_exp["split_collective_order"]
    )

    # B5: HtsimStepSink 0 ps drift against balanced whole-layer-serial across reducing_tp4_ep4 and two_site_tp4_ep2
    b5_ok = e5_ok
    for geom_name, tp_r, ep_r, retain_mlp in (
        ("reducing_tp4_ep4", (0, 1, 2, 3), (0, 1, 2, 3), False),
        ("two_site_tp4_ep2", (0, 1, 2, 3), (0, 1), True),
    ):
        s_wh = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=tp_r,
                ep_ranks=ep_r,
                dims=dims_1l,
                workdir=workdir / f"b5-{geom_name}-whole",
                placement_manifest=_manifest(("node-a", "node-a", "node-b", "node-b")),
                provider=_FixedWholeProvider(16_000_000),
                moe_layer_split=MoeLayerComputeSplit(
                    ordering=MOE_LAYER_ORDERING_WHOLE_SERIAL,
                    retain_mlp_tp_allreduce=retain_mlp,
                ),
            )
        )(rec_1l_w4)
        s_sp = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=tp_r,
                ep_ranks=ep_r,
                dims=dims_1l,
                workdir=workdir / f"b5-{geom_name}-split",
                placement_manifest=_manifest(("node-a", "node-a", "node-b", "node-b")),
                provider=_FixedWholeProvider(16_000_000),
                moe_layer_split=MoeLayerComputeSplit(
                    ordering=MOE_LAYER_ORDERING_SPLIT,
                    pre_dispatch_ns=6_000,
                    routed_expert_ns=10_000,
                    retain_mlp_tp_allreduce=retain_mlp,
                ),
            )
        )(rec_1l_w4)
        assert s_wh is not None and s_sp is not None
        if s_sp.step_latency_ps != s_wh.step_latency_ps:
            b5_ok = False

    # E6: closed-loop HtsimStepSink 2-step TTFT and TPOT propagation (1-layer W=4)
    def _closed_loop_metrics(label: str, split_spec):
        sink = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=(0, 1, 2, 3),
                ep_ranks=(0, 1, 2, 3),
                dims=dims_1l,
                workdir=workdir / f"e6-{label}",
                placement_manifest=_manifest(("node-a", "node-a", "node-b", "node-b")),
                provider=_StepAdaptiveProvider(),
                moe_layer_split=split_spec,
            )
        )
        reducer = HtsimRequestMetricReducer({"req-0": 0})
        st0 = _prefill_record(16, step_index=0, vtime=0)
        rs0 = sink(st0)
        assert rs0 is not None
        reducer.consume(st0, rs0, sink.locality_outcomes[0])
        st1 = StepRecord(
            step_index=1,
            virtual_time_ps=rs0.completed_at_ps,
            scheduled=[
                ScheduledRequest(
                    "req-0", RequestPhase.DECODE, num_new_tokens=1, context_length=17
                )
            ],
            num_sampled=1,
        )
        rs1 = sink(st1)
        assert rs1 is not None
        reducer.consume(st1, rs1, sink.locality_outcomes[1])
        (tot,) = reducer.totals()
        assert tot.tpot_ps is not None
        return tot.ttft_ps, int(tot.tpot_ps)

    whole_ttft, whole_tpot = _closed_loop_metrics("whole", None)
    bal_ttft, bal_tpot = _closed_loop_metrics(
        "balanced",
        lambda rec, _tim: (
            MoeLayerComputeSplit(
                ordering=MOE_LAYER_ORDERING_SPLIT,
                pre_dispatch_ns=6_000,
                routed_expert_ns=10_000,
            )
            if rec.total_new_tokens > 1
            else MoeLayerComputeSplit(
                ordering=MOE_LAYER_ORDERING_SPLIT,
                pre_dispatch_ns=3_000,
                routed_expert_ns=5_000,
            )
        ),
    )
    skew_ttft, skew_tpot = _closed_loop_metrics(
        "skewed",
        lambda rec, _tim: (
            MoeLayerComputeSplit(
                ordering=MOE_LAYER_ORDERING_SPLIT,
                pre_dispatch_ns=6_000,
                routed_expert_ns={0: 25_000, 1: 5_000, 2: 5_000, 3: 5_000},
            )
            if rec.total_new_tokens > 1
            else MoeLayerComputeSplit(
                ordering=MOE_LAYER_ORDERING_SPLIT,
                pre_dispatch_ns=3_000,
                routed_expert_ns={0: 11_000, 1: 3_000, 2: 3_000, 3: 3_000},
            )
        ),
    )
    e6_exp = expectations["exact_oracles"][
        "E6_step_sink_closed_loop_ttft_tpot_skew_and_conservation"
    ]
    e6_ok = (
        (bal_ttft - whole_ttft) == e6_exp["balanced_split_ttft_delta_ps"]
        and (bal_tpot - whole_tpot) == e6_exp["balanced_split_tpot_delta_ps"]
        and (skew_ttft - whole_ttft) == e6_exp["skewed_split_ttft_delta_ps"]
        and (skew_tpot - whole_tpot) == e6_exp["skewed_split_tpot_delta_ps"]
    )

    # B6: multi-layer L in {1, 2, 4} packet rnic-nn all-predecessor barrier enforcement
    b6_ok = True
    b6_rows = {}
    for lc in (1, 2, 4):
        d_lc = _moe_dims(lc, top_k=4)
        bal_lc = _run_trace(
            f"b6-l{lc}-bal",
            render_step_goal(
                rec_1l_w4,
                d_lc,
                (0,),
                16_000,
                ep_ranks=(0, 1, 2, 3),
                uniform_tokens_per_rank=32,
                moe_layer_split=MoeLayerComputeSplit(
                    ordering=MOE_LAYER_ORDERING_SPLIT,
                    pre_dispatch_ns=6_000,
                    routed_expert_ns=10_000,
                ),
            ),
            "rnic-nn",
            is_split=True,
        ).job_completion_time_ps()
        skew_lc = _run_trace(
            f"b6-l{lc}-skew",
            render_step_goal(
                rec_1l_w4,
                d_lc,
                (0,),
                16_000,
                ep_ranks=(0, 1, 2, 3),
                uniform_tokens_per_rank=32,
                moe_layer_split=MoeLayerComputeSplit(
                    ordering=MOE_LAYER_ORDERING_SPLIT,
                    pre_dispatch_ns=6_000,
                    routed_expert_ns={0: 25_000, 1: 5_000, 2: 5_000, 3: 5_000},
                ),
            ),
            "rnic-nn",
            is_split=True,
        ).job_completion_time_ps()
        # Because rank 0's 3 combine flows run uncontended vs 4-way contended on packet rnic-nn,
        # packet rnic-nn skew delta per layer is T_hot - T_mean minus the combine incast relief,
        # so exact multi-layer barrier means skew_lc == lc * skew_l1 and bal_lc == lc * bal_l1!
        b6_rows[str(lc)] = {"balanced_nn_ps": bal_lc, "skewed_nn_ps": skew_lc}
    if (
        b6_rows["2"]["skewed_nn_ps"] != 2 * b6_rows["1"]["skewed_nn_ps"]
        or b6_rows["4"]["skewed_nn_ps"] != 4 * b6_rows["1"]["skewed_nn_ps"]
        or (b6_rows["4"]["skewed_nn_ps"] - b6_rows["4"]["balanced_nn_ps"])
        < 4 * (15_000_000 - 1_000_000)
    ):
        b6_ok = False

    # Check exact B6 predicate from expectations.json:
    # "hot-rank straggler delay adds L * (T_hot - T_cold_drain) >= L * (T_hot - T_mean)"
    # Let's check whether skew_l1 - bal_l1 >= 15_000_000 or < 15_000_000!
    b6_strict_15ms = all(
        (b6_rows[str(lc)]["skewed_nn_ps"] - b6_rows[str(lc)]["balanced_nn_ps"])
        >= lc * 15_000_000
        for lc in (1, 2, 4)
    )
    b6_ok = b6_ok and b6_strict_15ms

    # Refusal controls R1..R6
    def _raises(exc_types, fn) -> bool:
        try:
            fn()
        except exc_types:
            return True
        return False

    r1_ok = all(
        _raises((ValueError,), lambda bad=bad: MoeLayerComputeSplit(ordering=bad))
        for bad in ("", "   ", "unknown", "auto")
    )
    r2_ok = _raises(
        (ValueError,), lambda: MoeLayerComputeSplit(pre_dispatch_ns=-5)
    ) and _raises(
        (ValueError,),
        lambda: MoeLayerComputeSplit(
            pre_dispatch_ns=(1_000, 2_000, 3_000)
        ).resolve_for_step(dims_2l, (0, 1, 2, 3)),
    )
    r3_ok = _raises(
        (ValueError,),
        lambda: MoeLayerComputeSplit(
            ordering=MOE_LAYER_ORDERING_SHARED_OVERLAP,
            pre_dispatch_ns=6_000,
            routed_expert_ns=6_000,
            shared_expert_ns=0,
        ),
    )
    r4_ok = _raises(
        (ValueError,),
        lambda: MoeLayerComputeSplit(
            ordering=MOE_LAYER_ORDERING_SPLIT,
            pre_dispatch_ns=6_000,
            routed_expert_ns={0: 10_000, 1: 10_000},
        ).resolve_for_step(dims_2l, (0, 1, 2, 3)),
    )
    r5_ok = _raises(
        (ValueError,),
        lambda: MoeLayerComputeSplit(
            ordering=MOE_LAYER_ORDERING_SPLIT,
            pre_dispatch_ns=6_000,
            routed_expert_ns=6_000,
        ).resolve_for_step(_dense_dims(2), (0, 1, 2, 3)),
    )
    r6_ok = _raises(
        (ValueError,),
        lambda: SerialStepLowererConfig(
            dims=dims_2l,
            tp_ranks=(0,),
            ep_ranks=(0, 1, 2, 3),
            routed_compute=RoutedComputeConfig(),
            moe_layer_split=MoeLayerComputeSplit(
                ordering=MOE_LAYER_ORDERING_SPLIT,
                pre_dispatch_ns=6_000,
                routed_expert_ns=6_000,
            ),
        ),
    )

    return {
        "guards_partial": {
            "G2_default_whole_layer_serial_byte_identical_goal_and_graph": {
                "held": g2_held
            },
            "G3_zero_synthetic_calc0_gates_in_split_goal_traces": {
                "held": zero_calc0_in_split
            },
            "G4_routed_moe_byte_and_work_conservation_across_all_arms": {
                "held": bytes_and_work_conserved
            },
            "G6_real_txt2bin_and_htsim_rnic_quiescent_execution": {
                "held": all_quiescent
            },
        },
        "exact_oracles": {
            "E1_balanced_split_2layer_w4_makespan_conservation": e1_ok,
            "E2_shared_overlap_sub_branch_10us_2layer_w4": e2_ok,
            "E3_shared_overlap_super_branch_25us_2layer_w4": e3_ok,
            "E4_skewed_expert_straggler_1layer_w4_hot25us_cold5us": e4_ok,
            "E5_two_site_tp4_ep2_causal_site_order": e5_ok,
            "E6_step_sink_closed_loop_ttft_tpot_skew_and_conservation": e6_ok,
        },
        "behavioral_instances": {
            "B1": b1_ok,
            "B2": b2_ok,
            "B3": b3_ok,
            "B4": b4_ok,
            "B5": b5_ok,
            "B6": b6_ok,
        },
        "refusal_controls": {
            "R1_rejects_unknown_or_blank_moe_layer_ordering_mode": r1_ok,
            "R2_rejects_negative_phase_durations_or_wrong_layer_tuple_length": r2_ok,
            "R3_rejects_shared_overlap_mode_when_shared_expert_ns_all_zero": r3_ok,
            "R4_rejects_per_rank_routed_expert_missing_ep_participant_rank": r4_ok,
            "R5_rejects_moe_layer_split_on_dense_non_moe_model_dims": r5_ok,
            "R6_rejects_conflicting_routed_compute_and_moe_layer_split_on_lowerer": r6_ok,
        },
        "measurements": {
            "e1": {
                "whole_makespan_ps": whole_e1_run.job_completion_time_ps(),
                "split_makespan_ps": split_e1_run.job_completion_time_ps(),
                "whole_l0_dispatch_start_ps": whole_l0_disp_start,
                "split_l0_dispatch_start_ps": split_l0_disp_start,
            },
            "shared_sweep_fluid_2l_w4": shared_sweep_rows,
            "shared_overlap_nn_widths": b2_rows,
            "skew_w4_1l": {
                "hot_loads_ns": [10_000, 16_000, 25_000],
                "fluid_jct_ps": skew_fluid_jcts,
                "nn_jct_ps": skew_nn_jcts,
                "whole_serial_fluid_jct_ps": whole_skew_invariants,
            },
            "w8_combine_desync_nn": {
                "balanced_rank0_max_fct_ps": bal_rank0_combine_max_fct,
                "skewed_rank0_max_fct_ps": skew_rank0_combine_max_fct,
            },
            "closed_loop_e6": {
                "whole": {"ttft_ps": whole_ttft, "tpot_ps": whole_tpot},
                "balanced": {"ttft_ps": bal_ttft, "tpot_ps": bal_tpot},
                "skewed": {"ttft_ps": skew_ttft, "tpot_ps": skew_tpot},
            },
            "multilayer_barrier_b6_nn": b6_rows,
        },
    }


def _run_study(out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    head_commit = _git("rev-parse", "HEAD")
    exp_lf_sha = _lf_sha256(EXPECTATIONS_PATH)
    g1_held = (
        _is_ancestor(FREEZE_COMMIT, head_commit)
        and head_commit != FREEZE_COMMIT
        and exp_lf_sha == FREEZE_EXPECTATIONS_LF_SHA256
    )

    payloads = []
    for idx in (1, 2):
        wdir = out_dir / f"worker-{idx}"
        proc = subprocess.run(
            [
                sys.executable,
                os.fspath(Path(__file__).resolve()),
                "--worker",
                "--workdir",
                os.fspath(wdir),
            ],
            cwd=REPO_ROOT,
            env=os.environ.copy(),
            check=True,
            capture_output=True,
            text=True,
            timeout=600,
        )
        payloads.append(json.loads(proc.stdout.splitlines()[-1]))

    b1 = _canonical_json_bytes(payloads[0])
    b2 = _canonical_json_bytes(payloads[1])
    g5_held = b1 == b2
    payload = payloads[0]

    fatal_guards = {
        "G1_expectation_chronology_and_digest": {
            "held": g1_held,
            "freeze_commit": FREEZE_COMMIT,
            "run_commit": head_commit,
            "expectations_lf_sha256": exp_lf_sha,
        },
        **payload["guards_partial"],
        "G5_two_fresh_process_determinism": {
            "held": g5_held,
            "first_sha256": hashlib.sha256(b1).hexdigest(),
            "second_sha256": hashlib.sha256(b2).hexdigest(),
        },
    }

    gp = sum(1 for g in fatal_guards.values() if g["held"])
    gt = len(fatal_guards)
    ep = sum(1 for v in payload["exact_oracles"].values() if v)
    et = len(payload["exact_oracles"])
    bp = sum(1 for v in payload["behavioral_instances"].values() if v)
    bt = len(payload["behavioral_instances"])
    rp = sum(1 for v in payload["refusal_controls"].values() if v)
    rt = len(payload["refusal_controls"])

    if gp != gt:
        verdict = "VOID"
    elif ep == et and bp == bt and rp == rt:
        verdict = "PASS"
    else:
        verdict = "NONVOID"

    results = {
        "schema": "simllm-moe-layer-ordering-results-v1",
        "task_id": "TRAF-9",
        "calibration_claim": False,
        "verdict": verdict,
        "freeze_commit": FREEZE_COMMIT,
        "run_commit": head_commit,
        "expectations_lf_sha256": exp_lf_sha,
        "runtime_environment": {
            "htsim_rnic": "${SIMLLM_HTSIM_RNIC}",
            "txt2bin": "${SIMLLM_TXT2BIN}",
        },
        "evidence_tallies": {
            "fatal_guards": {"held": gp, "total": gt},
            "exact_oracles": {"passed": ep, "total": et},
            "behavioral_instances": {"passed": bp, "total": bt},
            "refusal_controls": {"passed": rp, "total": rt},
        },
        "fatal_guards": fatal_guards,
        "exact_oracles": payload["exact_oracles"],
        "behavioral_instances": payload["behavioral_instances"],
        "refusal_controls": payload["refusal_controls"],
        "measurements": payload["measurements"],
    }

    (out_dir / "results.json").write_bytes(_pretty_json_bytes(results))
    print(
        f"VERDICT: {verdict} | guards={gp}/{gt} | exact={ep}/{et} | "
        f"behavioral={bp}/{bt} | refusals={rp}/{rt}"
    )
    return 0 if verdict == "PASS" else 1


def _check_results(results_path: Path) -> int:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    if data.get("schema") != "simllm-moe-layer-ordering-results-v1":
        raise SystemExit("unexpected results schema")
    if data.get("calibration_claim") is not False:
        raise SystemExit("calibration_claim must be False")
    if data.get("freeze_commit") != FREEZE_COMMIT:
        raise SystemExit("freeze_commit disagrees with pre-registration")
    if data.get("expectations_lf_sha256") != FREEZE_EXPECTATIONS_LF_SHA256:
        raise SystemExit("expectations_lf_sha256 disagrees with pre-registration")
    if _lf_sha256(EXPECTATIONS_PATH) != FREEZE_EXPECTATIONS_LF_SHA256:
        raise SystemExit("tracked expectations.json was modified after freeze")
    tallies = data["evidence_tallies"]
    if (
        tallies["fatal_guards"] != {"held": 6, "total": 6}
        or tallies["exact_oracles"] != {"passed": 6, "total": 6}
        or tallies["refusal_controls"] != {"passed": 6, "total": 6}
        or data.get("verdict") not in {"PASS", "NONVOID"}
    ):
        raise SystemExit(f"study check failed: {tallies}")
    print(f"CHECK OK: {results_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--workdir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        if args.workdir is None:
            raise SystemExit("--worker requires --workdir")
        print(
            json.dumps(
                _evaluate_worker(args.workdir),
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        return 0
    if args.check is not None:
        return _check_results(args.check)
    if args.out is None:
        raise SystemExit("pass --out <dir> or --check <results.json>")
    return _run_study(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
