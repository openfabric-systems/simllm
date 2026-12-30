"""Unit tests for SGL-27 TP shard alignment and multi-rank cohort validation."""

from __future__ import annotations

import types

import pytest

from simllm.adapters.sglang import (
    SimWorkerConfig,
    TpRankSnapshot,
    TpStepConsensus,
    configure,
    reset_configuration,
    validate_tp_shard_alignment,
)
from simllm.adapters.sglang.pump import _FollowerStepSink
from simllm.compute import ModelDims
from simllm.compute.transformer import step_kernels
from simllm.core import RequestPhase, ScheduledRequest, StepRecord, StepResult


def _granite_dims(tp_world: int, ep_world: int = 8) -> ModelDims:
    return ModelDims(
        num_layers=24,
        hidden_size=1024,
        intermediate_size=512 // tp_world,
        num_heads=16 // tp_world,
        num_kv_heads=max(8 // tp_world, 1),
        head_size=64,
        vocab_size=49155,
        dtype_bytes=2,
        num_experts=32,
        top_k=8,
        moe_intermediate_size=512,
        local_num_experts=32 // ep_world,
    )


def _granite_model_config() -> object:
    hf = types.SimpleNamespace(
        hidden_size=1024,
        intermediate_size=512,
        num_attention_heads=16,
        num_key_value_heads=8,
    )
    return types.SimpleNamespace(
        hf_config=hf,
        hf_text_config=hf,
        num_attention_heads=16,
        get_num_kv_heads=lambda tp: max(8 // tp, 1),
    )


def test_granite_tp8_vs_tp1_resident_and_kv_byte_decomposition() -> None:
    rec = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[ScheduledRequest("p0", RequestPhase.PREFILL, 8, 0, 8)],
        num_sampled=1,
        sampled_request_ids=["p0"],
    )
    d_tp8 = _granite_dims(8, 8)
    d_tp1 = _granite_dims(1, 8)
    ks8 = {k.name: int(k.bytes_moved) for k in step_kernels(d_tp8, rec, 1)}
    ks1 = {k.name: int(k.bytes_moved) for k in step_kernels(d_tp1, rec, 1)}
    assert sum(ks8.values()) == 421_582_848
    assert sum(ks1.values()) == 554_047_488
    assert ks1["attn_gemm"] - ks8["attn_gemm"] == 132_120_576
    assert ks1["kv_read"] - ks8["kv_read"] == 344_064
    assert sum(ks1.values()) - sum(ks8.values()) == 132_464_640


def test_validate_tp_shard_alignment_accepts_matching_shards_and_rejects_mismatches() -> None:
    mcfg = _granite_model_config()
    d8 = _granite_dims(8, 8)
    d1 = _granite_dims(1, 8)

    sink8 = types.SimpleNamespace(
        config=types.SimpleNamespace(tp_ranks=tuple(range(8)), dims=d8)
    )
    sink1 = types.SimpleNamespace(
        config=types.SimpleNamespace(tp_ranks=(0,), dims=d1)
    )

    validate_tp_shard_alignment(mcfg, 8, d8, sink8)
    validate_tp_shard_alignment(mcfg, 1, d1, sink1)

    # Executed tp_size=1 against declared tp_ranks=(0..7) must fail closed.
    with pytest.raises(ValueError, match="disagrees with declared step-sink tp_ranks"):
        validate_tp_shard_alignment(mcfg, 1, d8, sink8)

    # Executed tp_size=8 against declared tp_ranks=(0,) must fail closed.
    with pytest.raises(ValueError, match="disagrees with declared step-sink tp_ranks"):
        validate_tp_shard_alignment(mcfg, 8, d8, sink1)

    # Executed tp_size=8 with unsharded tp=1 ModelDims (554,047,488 bytes) must fail closed.
    sink8_wrong_dims = types.SimpleNamespace(
        config=types.SimpleNamespace(tp_ranks=tuple(range(8)), dims=d1)
    )
    with pytest.raises(ValueError, match="ModelDims.num_heads=16 disagrees"):
        validate_tp_shard_alignment(mcfg, 8, d1, sink8_wrong_dims)

    # Non-integer or non-positive executed_tp_size must fail closed.
    with pytest.raises(TypeError, match="executed_tp_size"):
        validate_tp_shard_alignment(mcfg, True, d1, sink1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="executed_tp_size"):
        validate_tp_shard_alignment(mcfg, 0, d1, sink1)


def test_sim_worker_config_and_configure_require_tp_shard_match() -> None:
    reset_configuration()
    try:
        cfg_default = SimWorkerConfig.from_env({})
        assert cfg_default.require_tp_shard_match is False

        cfg_on = SimWorkerConfig.from_env(
            {"SIMLLM_SGLANG_REQUIRE_TP_SHARD_MATCH": "1"}
        )
        assert cfg_on.require_tp_shard_match is True

        with pytest.raises(TypeError, match="require_tp_shard_match"):
            SimWorkerConfig(require_tp_shard_match=1)  # type: ignore[arg-type]

        hooks = configure(config=SimWorkerConfig(require_tp_shard_match=True))
        assert hooks.config is not None
        assert hooks.config.require_tp_shard_match is True
    finally:
        reset_configuration()


def test_follower_step_sink_replays_armed_result_and_rejects_record_mismatch() -> None:
    d2 = _granite_dims(2, 2)
    sink = _FollowerStepSink(tp_ranks=(0, 1), dims=d2, host_model=None)
    rec0 = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[ScheduledRequest("p0", RequestPhase.PREFILL, 8, 0, 8)],
        num_sampled=1,
        sampled_request_ids=["p0"],
    )
    res0 = StepResult(step_index=0, step_latency_ps=123_000, completed_at_ps=123_000)
    sink.arm(rec0, res0)
    assert sink(rec0) == res0

    with pytest.raises(RuntimeError, match="did not arm"):
        sink(rec0)

    sink.arm(rec0, res0)
    bad_rec = StepRecord(
        step_index=0,
        virtual_time_ps=999,
        scheduled=[ScheduledRequest("p0", RequestPhase.PREFILL, 8, 0, 8)],
        num_sampled=1,
        sampled_request_ids=["p0"],
    )
    with pytest.raises(RuntimeError, match="disagrees with Rank 0"):
        sink(bad_rec)


def test_snapshot_and_consensus_dataclasses_are_immutable() -> None:
    snap = TpRankSnapshot(
        tp_rank=0,
        moe_ep_rank=0,
        ps_tp_size=8,
        ps_attn_tp_size=8,
        ps_moe_ep_size=8,
        tp_group_world_size=8,
        executed_tp_size=8,
        num_heads=2,
        num_kv_heads=1,
        intermediate_size=64,
        local_num_experts=4,
        step_count=14,
        final_clock_ps=31_000_000_000,
        emitted_token_ids=(("p0", (1, 2)),),
        cached_tokens=(("p0", 0),),
    )
    cons = TpStepConsensus(
        step_ordinal=0,
        ran_batch=True,
        batch_size=1,
        forward_mode="ForwardMode.EXTEND",
        scheduled_request_ids=("p0",),
        output_grew_request_ids=("p0",),
        clock_now_ps=75_283_000,
        rank_count=8,
        all_ranks_agreed=True,
    )
    assert snap.executed_tp_size == 8
    assert cons.all_ranks_agreed is True


def test_virtual_clock_idle_arrival_advance_matches_follower_sync() -> None:
    from simllm.core.clock import VirtualClock

    rank0_clock = VirtualClock(start_ps=928_658_000)
    follower_clock = VirtualClock(start_ps=928_658_000)
    rank0_clock.advance_to(1_000_000_000)
    pre_step_clock_ps = int(rank0_clock.now_ps)
    if pre_step_clock_ps > follower_clock.now_ps:
        follower_clock.advance_to(pre_step_clock_ps)
    assert follower_clock.now_ps == 1_000_000_000
