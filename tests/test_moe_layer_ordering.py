"""Unit tests for TRAF-9 MoE layer compute and collective ordering."""

from __future__ import annotations

from pathlib import Path

import pytest

from simllm.backends import (
    HtsimStepSink,
    HtsimStepSinkConfig,
    SerialStepLowerer,
    SerialStepLowererConfig,
)
from simllm.compute import (
    ComputeProvider,
    DurationEstimate,
    ModelDims,
    RoutedComputeConfig,
)
from simllm.core import CollectiveWork, ComputeWork, RequestPhase, ScheduledRequest, StepRecord
from simllm.placement import PlacementManifest, RankPlacement
from simllm.traffic import (
    MOE_LAYER_ORDERING_SHARED_OVERLAP,
    MOE_LAYER_ORDERING_SPLIT,
    MOE_LAYER_ORDERING_WHOLE_SERIAL,
    MOE_LAYER_ORDERINGS,
    MoeLayerComputeSplit,
    project_execution_graph_goal,
    render_step_goal,
)


class _FixedLayerProvider(ComputeProvider):
    def __init__(self, per_layer_ps: int = 16_000_000) -> None:
        self._per_layer_ps = per_layer_ps

    def estimate(self, kernel, gpu):
        return DurationEstimate(duration_ps=self._per_layer_ps * 2, bound="measured")


def _moe_dims(num_layers: int = 2) -> ModelDims:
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
        top_k=4,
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


def _record(tokens: int = 32, step_index: int = 0, virtual_time_ps: int = 0) -> StepRecord:
    return StepRecord(
        step_index=step_index,
        virtual_time_ps=virtual_time_ps,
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


def test_whole_layer_serial_is_byte_identical_default() -> None:
    assert MOE_LAYER_ORDERINGS == (
        "whole-layer-serial",
        "split-around-alltoall",
        "split-with-shared-overlap",
    )
    dims = _moe_dims(2)
    rec = _record(32)
    default_goal = render_step_goal(
        rec,
        dims,
        (0, 1, 2, 3),
        20_000,
        ep_ranks=(0, 1, 2, 3),
    )
    explicit_whole = render_step_goal(
        rec,
        dims,
        (0, 1, 2, 3),
        20_000,
        ep_ranks=(0, 1, 2, 3),
        moe_layer_split=MoeLayerComputeSplit(ordering=MOE_LAYER_ORDERING_WHOLE_SERIAL),
    )
    assert default_goal.render() == explicit_whole.render()

    base_graph = SerialStepLowerer(
        SerialStepLowererConfig(dims=dims, tp_ranks=(0, 1, 2, 3), ep_ranks=(0, 1, 2, 3))
    ).lower(rec)
    whole_graph = SerialStepLowerer(
        SerialStepLowererConfig(
            dims=dims,
            tp_ranks=(0, 1, 2, 3),
            ep_ranks=(0, 1, 2, 3),
            moe_layer_split=MoeLayerComputeSplit(ordering=MOE_LAYER_ORDERING_WHOLE_SERIAL),
        )
    ).lower(rec)
    assert base_graph == whole_graph


def test_split_goal_emits_zero_calc0_gates_and_conserves_messages() -> None:
    dims = _moe_dims(2)
    rec = _record(32)
    base_trace = render_step_goal(rec, dims, (0,), 20_000, ep_ranks=(0, 1, 2, 3))
    split_trace = render_step_goal(
        rec,
        dims,
        (0,),
        20_000,
        ep_ranks=(0, 1, 2, 3),
        moe_layer_split=MoeLayerComputeSplit(
            ordering=MOE_LAYER_ORDERING_SPLIT,
            pre_dispatch_ns=8_000,
            routed_expert_ns=12_000,
        ),
    )
    overlap_trace = render_step_goal(
        rec,
        dims,
        (0,),
        20_000,
        ep_ranks=(0, 1, 2, 3),
        moe_layer_split=MoeLayerComputeSplit(
            ordering=MOE_LAYER_ORDERING_SHARED_OVERLAP,
            pre_dispatch_ns=6_000,
            routed_expert_ns=6_000,
            shared_expert_ns=8_000,
        ),
    )
    for trace in (split_trace, overlap_trace):
        rendered = trace.render()
        assert "calc 0\n" not in rendered
        assert sum(m.payload_bytes for m in trace.messages) == sum(
            m.payload_bytes for m in base_trace.messages
        )
    assert "calc 8000 cpu 1\n" in overlap_trace.render()
    assert " cpu 1\n" not in split_trace.render()


def test_two_site_tp4_ep2_moves_mlp_allreduce_after_combine_and_projects_cleanly() -> None:
    dims = _moe_dims(1)
    rec = _record(16)
    whole_graph = SerialStepLowerer(
        SerialStepLowererConfig(
            dims=dims,
            tp_ranks=(0, 1, 2, 3),
            ep_ranks=(0, 1),
            moe_layer_split=MoeLayerComputeSplit(
                ordering=MOE_LAYER_ORDERING_WHOLE_SERIAL,
                retain_mlp_tp_allreduce=True,
            ),
        )
    ).lower(rec)
    split_graph = SerialStepLowerer(
        SerialStepLowererConfig(
            dims=dims,
            tp_ranks=(0, 1, 2, 3),
            ep_ranks=(0, 1),
            moe_layer_split=MoeLayerComputeSplit(
                ordering=MOE_LAYER_ORDERING_SPLIT,
                pre_dispatch_ns=6_000,
                routed_expert_ns=10_000,
                retain_mlp_tp_allreduce=True,
            ),
        )
    ).lower(rec)

    def _collective_labels(graph):
        labels = []
        for op in graph.operations:
            if isinstance(op.work, CollectiveWork):
                if op.work.collective == "all-reduce":
                    site = (
                        "attention-output"
                        if op.work.channel_hint == "attention"
                        else "expert-output"
                    )
                    labels.append(f"tp:{site}")
                else:
                    labels.append(f"ep:{op.work.channel_hint}")
        return labels

    assert _collective_labels(whole_graph) == [
        "tp:attention-output",
        "tp:expert-output",
        "ep:dispatch",
        "ep:combine",
    ]
    assert _collective_labels(split_graph) == [
        "tp:attention-output",
        "ep:dispatch",
        "ep:combine",
        "tp:expert-output",
    ]

    # Verify causal-level GOAL projection succeeds and conserves per-rank FLOPs/bytes
    projection = project_execution_graph_goal(split_graph)
    assert len(projection.artifacts) == 6
    for rank in (0, 1, 2, 3):
        whole_flops = sum(
            op.work.flops
            for op in whole_graph.operations
            if isinstance(op.work, ComputeWork) and op.rank == rank
        )
        split_flops = sum(
            op.work.flops
            for op in split_graph.operations
            if isinstance(op.work, ComputeWork) and op.rank == rank
        )
        whole_bytes = sum(
            op.work.hbm_bytes
            for op in whole_graph.operations
            if isinstance(op.work, ComputeWork) and op.rank == rank
        )
        split_bytes = sum(
            op.work.hbm_bytes
            for op in split_graph.operations
            if isinstance(op.work, ComputeWork) and op.rank == rank
        )
        assert split_flops == whole_flops
        assert split_bytes == whole_bytes


def test_step_sink_intra_node_skew_and_refusals(tmp_path: Path) -> None:
    dims = _moe_dims(2)
    hosts = ("node-a",) * 4
    provider = _FixedLayerProvider(16_000_000)

    def _run_sink(label: str, split: MoeLayerComputeSplit | None) -> int:
        sink = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=(0, 1, 2, 3),
                ep_ranks=(0, 1, 2, 3),
                dims=dims,
                workdir=tmp_path / label,
                placement_manifest=_manifest(hosts),
                provider=provider,
                moe_layer_split=split,
            )
        )
        res = sink(_record(16))
        assert res is not None
        return res.step_latency_ps

    whole_ps = _run_sink("whole", None)
    bal_ps = _run_sink(
        "bal",
        MoeLayerComputeSplit(
            ordering=MOE_LAYER_ORDERING_SPLIT,
            pre_dispatch_ns=6_000,
            routed_expert_ns=10_000,
        ),
    )
    skew_ps = _run_sink(
        "skew",
        MoeLayerComputeSplit(
            ordering=MOE_LAYER_ORDERING_SPLIT,
            pre_dispatch_ns=6_000,
            routed_expert_ns={0: 25_000, 1: 5_000, 2: 5_000, 3: 5_000},
        ),
    )
    assert bal_ps == whole_ps
    assert skew_ps - bal_ps == 2 * 15_000_000

    # Refusals R1..R6
    for bad_mode in ("", "unknown", "auto"):
        with pytest.raises(ValueError):
            MoeLayerComputeSplit(ordering=bad_mode)
    with pytest.raises(ValueError):
        MoeLayerComputeSplit(pre_dispatch_ns=-1)
    with pytest.raises(ValueError):
        MoeLayerComputeSplit(pre_dispatch_ns=(1_000, 2_000, 3_000)).resolve_for_step(
            dims, (0, 1, 2, 3)
        )
    with pytest.raises(ValueError, match="positive shared_expert_ns"):
        MoeLayerComputeSplit(
            ordering=MOE_LAYER_ORDERING_SHARED_OVERLAP,
            pre_dispatch_ns=6_000,
            routed_expert_ns=6_000,
            shared_expert_ns=0,
        )
    with pytest.raises(ValueError, match="omits active EP ranks"):
        MoeLayerComputeSplit(
            ordering=MOE_LAYER_ORDERING_SPLIT,
            pre_dispatch_ns=6_000,
            routed_expert_ns={0: 10_000, 1: 10_000},
        ).resolve_for_step(dims, (0, 1, 2, 3))
    with pytest.raises(ValueError, match="num_experts > 0"):
        MoeLayerComputeSplit(
            ordering=MOE_LAYER_ORDERING_SPLIT,
            pre_dispatch_ns=6_000,
            routed_expert_ns=6_000,
        ).resolve_for_step(_dense_dims(2), (0, 1, 2, 3))
    with pytest.raises(ValueError, match="mutually exclusive"):
        SerialStepLowererConfig(
            dims=dims,
            tp_ranks=(0,),
            ep_ranks=(0, 1, 2, 3),
            routed_compute=RoutedComputeConfig(),
            moe_layer_split=MoeLayerComputeSplit(
                ordering=MOE_LAYER_ORDERING_SPLIT,
                pre_dispatch_ns=6_000,
                routed_expert_ns=6_000,
            ),
        )
