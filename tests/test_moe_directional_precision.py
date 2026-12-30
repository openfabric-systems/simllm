"""Directional MoE dispatch and combine precision propagation (TRAF-75)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from simllm.adapters.sglang import moe_activation_precision_from_sglang
from simllm.adapters.vllm import (
    ExpertGroupStepSink,
    MoePrecisionStepSink,
    moe_activation_precision_from_vllm_config,
)
from simllm.backends import (
    DeviceRuntimeStepSink,
    HtsimStepSink,
    HtsimStepSinkConfig,
    ObservedStepLowerer,
    SerialStepLowerer,
    SerialStepLowererConfig,
)
from simllm.compute import ModelDims, RoutedComputeConfig
from simllm.core import (
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CollectiveWork,
    ComputeWork,
    ExecutionObservations,
    ExecutionOperation,
    OperationCorrelation,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    VirtualClock,
    execution_graph_to_json,
)
from simllm.preplay.routing import (
    PREPLAY_TRACE_SCHEMA,
    ForwardPhase,
    RoutedExperts,
    RoutedLayer,
    RoutedRequest,
    RoutedToken,
)
from simllm.traffic import (
    ROUTED_EVIDENCE_CAPTURED,
    ROUTED_EVIDENCE_UNIFORM,
    ExpertPlacementSnapshot,
    MoeActivationPrecision,
    MoeMessageGrouping,
    RoutedMoeSupply,
    RoutedPhaseTable,
    RoutedTokenOwnership,
    lower_step_observations,
    render_sequenced_step_goal,
    render_step_goal,
    routed_moe_conservation,
    routed_moe_conservation_report,
    step_moe_alltoalls,
    step_moe_message_sequences,
    validate_request_moe_fidelity,
)

EP_RANKS = (0, 8, 16, 24, 32, 40, 48, 56)
TP_RANKS = (0,)

DIMS = ModelDims(
    num_layers=24,
    hidden_size=1024,
    intermediate_size=512,
    num_heads=16,
    num_kv_heads=8,
    head_size=64,
    vocab_size=49155,
    dtype_bytes=2,
    weight_dtype_bytes=1,
    kv_dtype_bytes=2,
    num_experts=32,
    top_k=8,
    moe_intermediate_size=512,
    local_num_experts=4,
)


def _fixture_supply() -> RoutedMoeSupply:
    owners = tuple(
        sorted(
            (layer, expert, EP_RANKS[expert // 4])
            for layer in range(DIMS.num_layers)
            for expert in range(DIMS.num_experts)
        )
    )
    placement = ExpertPlacementSnapshot(placement_epoch=0, expert_owners=owners)

    def make_token(phase: ForwardPhase, tok_idx: int, req_salt: int) -> RoutedToken:
        layers = tuple(
            RoutedLayer(
                layer_index=layer,
                expert_ids=tuple(
                    ((tok_idx * 5 + layer * 3 + req_salt * 7) % 32 + k * 3) % 32
                    for k in range(DIMS.top_k)
                ),
            )
            for layer in range(DIMS.num_layers)
        )
        return RoutedToken(
            phase=phase,
            token_index=tok_idx,
            token_id=100 + tok_idx,
            layers=layers,
        )

    requests = (
        RoutedRequest(
            request_id="req-0",
            prompt_token_count=16,
            output_token_count=4,
            tokens=tuple(make_token(ForwardPhase.PREFILL, i, 0) for i in range(16))
            + tuple(make_token(ForwardPhase.DECODE, i, 10) for i in range(3)),
        ),
        RoutedRequest(
            request_id="req-1",
            prompt_token_count=16,
            output_token_count=4,
            tokens=tuple(make_token(ForwardPhase.PREFILL, i, 1) for i in range(16))
            + tuple(make_token(ForwardPhase.DECODE, i, 11) for i in range(3)),
        ),
    )
    artifact = RoutedExperts(
        trace_schema=PREPLAY_TRACE_SCHEMA,
        trace_sha256="a" * 64,
        expert_count=DIMS.num_experts,
        top_k=DIMS.top_k,
        moe_layer_indices=tuple(range(DIMS.num_layers)),
        requests=requests,
    )
    return RoutedMoeSupply(
        engine_rank=0,
        routed_experts=artifact,
        placements=(placement,),
        step_placement_epochs=((0, 0), (1, 0), (2, 0), (3, 0)),
    )


def _raw_steps() -> list[list[ScheduledRequest]]:
    return [
        [
            ScheduledRequest("req-0", RequestPhase.PREFILL, 16, context_length=16),
            ScheduledRequest("req-1", RequestPhase.PREFILL, 16, context_length=16),
        ],
        [
            ScheduledRequest("req-0", RequestPhase.DECODE, 1, context_length=17),
            ScheduledRequest("req-1", RequestPhase.DECODE, 1, context_length=17),
        ],
        [
            ScheduledRequest("req-0", RequestPhase.DECODE, 1, context_length=18),
            ScheduledRequest("req-1", RequestPhase.DECODE, 1, context_length=18),
        ],
        [
            ScheduledRequest("req-0", RequestPhase.DECODE, 1, context_length=19),
            ScheduledRequest("req-1", RequestPhase.DECODE, 1, context_length=19),
        ],
    ]


def _two_microbatch_dbo_observations(record: StepRecord) -> ExecutionObservations:
    """Build two-microbatch DBO overlapped observations with semantic markers."""

    ops: list[ExecutionOperation] = []
    req_ids = [req.request_id for req in record.scheduled]
    assert len(req_ids) == 2
    comp_prev: dict[int, str] = {}
    comm_prev: str | None = None
    last_combine: dict[int, str] = {}

    for layer in range(DIMS.num_layers):
        for mb, rid in enumerate(req_ids):
            corr = OperationCorrelation(
                request_ids=(rid,),
                batch_id=f"step-{record.step_index}",
                layer=layer,
                microbatch=mb,
            )
            pre_id = f"step-{record.step_index}:l{layer}:mb{mb}:pre"
            pre_deps = []
            if mb in comp_prev:
                pre_deps.append(comp_prev[mb])
            if mb in last_combine:
                pre_deps.append(last_combine[mb])
            ops.append(
                ExecutionOperation(
                    operation_id=pre_id,
                    rank=0,
                    logical_queue="cuda:0:compute",
                    work=ComputeWork(
                        kernel="moe_pre",
                        config=(("layer", layer), ("mb", mb)),
                        flops=1000,
                        hbm_bytes=1000,
                        nominal_duration_ps=500_000,
                    ),
                    depends_on=tuple(pre_deps),
                    correlation=corr,
                )
            )
            comp_prev[mb] = pre_id

            disp_id = f"step-{record.step_index}:l{layer}:mb{mb}:disp"
            disp_deps = [pre_id] + ([comm_prev] if comm_prev is not None else [])
            ops.append(
                ExecutionOperation(
                    operation_id=disp_id,
                    rank=0,
                    logical_queue="cuda:0:nccl:ep",
                    work=CollectiveWork(
                        collective="all-to-allv",
                        ranks=EP_RANKS,
                        payload_bytes=0,
                        channel_hint="dispatch",
                    ),
                    depends_on=tuple(disp_deps),
                    correlation=corr,
                )
            )
            comm_prev = disp_id

            exp_id = f"step-{record.step_index}:l{layer}:mb{mb}:expert"
            ops.append(
                ExecutionOperation(
                    operation_id=exp_id,
                    rank=0,
                    logical_queue="cuda:0:compute",
                    work=ComputeWork(
                        kernel="moe_expert",
                        config=(("layer", layer), ("mb", mb)),
                        flops=1000,
                        hbm_bytes=1000,
                        nominal_duration_ps=500_000,
                    ),
                    depends_on=(comp_prev[mb], disp_id),
                    correlation=corr,
                )
            )
            comp_prev[mb] = exp_id

            comb_id = f"step-{record.step_index}:l{layer}:mb{mb}:comb"
            ops.append(
                ExecutionOperation(
                    operation_id=comb_id,
                    rank=0,
                    logical_queue="cuda:0:nccl:ep",
                    work=CollectiveWork(
                        collective="all-to-allv",
                        ranks=EP_RANKS,
                        payload_bytes=0,
                        channel_hint="combine",
                    ),
                    depends_on=(exp_id, comm_prev),
                    correlation=corr,
                )
            )
            comm_prev = comb_id
            last_combine[mb] = comb_id

    return ExecutionObservations(
        operations=tuple(ops),
        completion_operation_ids=(last_combine[0], last_combine[1]),
    )


def _vllm_cfg(
    *,
    is_moe: bool = True,
    dp_size: int = 8,
    use_ep: bool = True,
    backend: str = "deepep_high_throughput",
    quant_config: object = None,
    hf_quant: object = None,
    dtype_bytes: int = 2,
):
    text = SimpleNamespace(
        model_type="granitemoe" if is_moe else "llama",
        architectures=["GraniteMoeForCausalLM"] if is_moe else ["LlamaForCausalLM"],
        num_local_experts=32 if is_moe else None,
        num_experts_per_tok=8 if is_moe else None,
        quantization_config=hf_quant,
    )
    model_config = SimpleNamespace(
        dtype=SimpleNamespace(itemsize=dtype_bytes),
        hf_text_config=text,
        hf_config=text,
        is_moe=is_moe,
        quantization=None,
    )
    parallel_config = SimpleNamespace(
        data_parallel_size=dp_size,
        prefill_context_parallel_size=1,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        rank=0,
        enable_expert_parallel=use_ep,
        all2all_backend=backend,
    )
    return SimpleNamespace(
        model_config=model_config,
        parallel_config=parallel_config,
        quant_config=quant_config,
    )


def _sglang_cfg(
    *,
    is_moe: bool = True,
    ep_size: int = 8,
    backend: str = "deepep",
    dispatcher_dtype: str = "auto",
    quantization: str | None = "fp8",
    hf_quant: dict | None = None,
    runner_backend: str = "auto",
):
    hf = SimpleNamespace(
        model_type="deepseek_v3" if is_moe else "llama",
        architectures=["DeepseekV3ForCausalLM"] if is_moe else ["LlamaForCausalLM"],
        n_routed_experts=256 if is_moe else None,
        num_experts_per_tok=8 if is_moe else None,
        quantization_config=hf_quant,
    )
    model_config = SimpleNamespace(
        dtype=SimpleNamespace(itemsize=2),
        hf_text_config=hf,
        hf_config=hf,
        quantization=quantization,
    )
    server_args = SimpleNamespace(
        ep_size=ep_size,
        moe_a2a_backend=backend,
        deepep_dispatcher_output_dtype=dispatcher_dtype,
        quantization=quantization,
        moe_runner_backend=runner_backend,
    )
    return model_config, server_args


def test_framework_config_extraction_covers_all_modes_and_refusals() -> None:
    assert moe_activation_precision_from_vllm_config(_vllm_cfg()) == (
        MoeActivationPrecision(2, 2)
    )
    assert moe_activation_precision_from_vllm_config(
        _vllm_cfg(
            hf_quant={"quant_method": "fp8", "weight_block_size": [128, 128]}
        )
    ) == MoeActivationPrecision(1, 2)
    assert moe_activation_precision_from_vllm_config(
        _vllm_cfg(
            backend="mori_high_throughput",
            hf_quant={"quant_method": "fp8", "activation_scheme": "dynamic"},
        )
    ) == MoeActivationPrecision(1, 2)
    assert moe_activation_precision_from_vllm_config(
        _vllm_cfg(
            backend="flashinfer_nvlink_one_sided",
            hf_quant={"quant_method": "mxfp8"},
        )
    ) == MoeActivationPrecision(1, 2)
    # Non-block FP8 on DeepEP HT dispatches BF16 and quantizes post-dispatch.
    assert moe_activation_precision_from_vllm_config(
        _vllm_cfg(
            backend="deepep_high_throughput",
            hf_quant={"quant_method": "fp8", "activation_scheme": "static"},
        )
    ) == MoeActivationPrecision(2, 2)
    assert (
        moe_activation_precision_from_vllm_config(
            _vllm_cfg(backend="allgather_reducescatter")
        )
        is None
    )
    assert (
        moe_activation_precision_from_vllm_config(_vllm_cfg(is_moe=False)) is None
    )
    assert (
        moe_activation_precision_from_vllm_config(
            _vllm_cfg(), directional_enabled=False
        )
        is None
    )
    assert (
        moe_activation_precision_from_vllm_config(
            _vllm_cfg(), env={"SIMLLM_MOE_DIRECTIONAL_PRECISION": "off"}
        )
        is None
    )

    with pytest.raises(NotImplementedError, match="sub-byte"):
        moe_activation_precision_from_vllm_config(
            _vllm_cfg(hf_quant={"quant_method": "nvfp4"})
        )
    with pytest.raises(NotImplementedError, match="VLLM_DEEPEPLL_NVFP4_DISPATCH"):
        moe_activation_precision_from_vllm_config(
            _vllm_cfg(
                backend="deepep_low_latency",
                hf_quant={"quant_method": "fp8", "weight_block_size": [128, 128]},
            ),
            env={"VLLM_DEEPEPLL_NVFP4_DISPATCH": "1"},
        )
    with pytest.raises(NotImplementedError, match="no classified directional"):
        moe_activation_precision_from_vllm_config(
            _vllm_cfg(hf_quant={"quant_method": "fp6"})
        )

    # SGLang DeepEP & MoRI directional extraction
    mc, sa = _sglang_cfg(backend="deepep", quantization="fp8")
    assert moe_activation_precision_from_sglang(mc, sa, env={}) == (
        MoeActivationPrecision(1, 2)
    )
    mc_bf16, sa_bf16 = _sglang_cfg(
        backend="deepep", dispatcher_dtype="bf16", quantization="fp8"
    )
    assert moe_activation_precision_from_sglang(mc_bf16, sa_bf16, env={}) == (
        MoeActivationPrecision(2, 2)
    )
    assert moe_activation_precision_from_sglang(
        mc, sa, env={"SGLANG_DEEPEP_BF16_DISPATCH": "1"}
    ) == MoeActivationPrecision(2, 2)

    mc_mori, sa_mori = _sglang_cfg(backend="mori", quantization="fp8")
    assert moe_activation_precision_from_sglang(mc_mori, sa_mori, env={}) == (
        MoeActivationPrecision(1, 2)
    )
    assert moe_activation_precision_from_sglang(
        mc_mori,
        sa_mori,
        env={"SGLANG_MORI_COMBINE_DTYPE": "fp8"},
    ) == MoeActivationPrecision(1, 1)
    assert moe_activation_precision_from_sglang(
        mc_mori,
        sa_mori,
        env={"SGLANG_MORI_COMBINE_DTYPE": "fp8_direct_cast"},
    ) == MoeActivationPrecision(1, 1)
    assert moe_activation_precision_from_sglang(
        mc_mori,
        sa_mori,
        env={"SGLANG_MORI_FP8_COMB": "1"},
    ) == MoeActivationPrecision(1, 1)
    mc_none, sa_none = _sglang_cfg(backend="none", quantization="fp8")
    assert moe_activation_precision_from_sglang(mc_none, sa_none, env={}) is None
    assert (
        moe_activation_precision_from_sglang(
            mc_mori, sa_mori, env={"SIMLLM_MOE_DIRECTIONAL_PRECISION": "0"}
        )
        is None
    )

    with pytest.raises(NotImplementedError, match="sub-byte"):
        moe_activation_precision_from_sglang(
            *_sglang_cfg(backend="deepep", dispatcher_dtype="nvfp4"),
            env={},
        )
    with pytest.raises(NotImplementedError, match="sub-byte"):
        moe_activation_precision_from_sglang(
            mc_mori,
            sa_mori,
            env={"SGLANG_MORI_COMBINE_DTYPE": "fp4"},
        )
    with pytest.raises(ValueError, match="unrecognized"):
        moe_activation_precision_from_sglang(
            *_sglang_cfg(backend="deepep", dispatcher_dtype="fp6"),
            env={},
        )
    with pytest.raises(ValueError, match="SGLANG_MORI_COMBINE_DTYPE"):
        moe_activation_precision_from_sglang(
            mc_mori,
            sa_mori,
            env={"SGLANG_MORI_COMBINE_DTYPE": "fp6"},
        )


def test_directional_conservation_accepts_scaled_tables_and_rejects_defects() -> None:
    supply = _fixture_supply()
    rec0 = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=_raw_steps()[0],
        num_sampled=2,
    )
    for prec in (
        None,
        MoeActivationPrecision(2, 2),
        MoeActivationPrecision(1, 2),
        MoeActivationPrecision(1, 1),
    ):
        captured_rep = routed_moe_conservation(
            rec0, DIMS, EP_RANKS, supply, activation_precision=prec
        )
        assert captured_rep is not None and captured_rep.conserved
        captured_rep.require_conserved()

        uniform_rep = routed_moe_conservation(
            rec0, DIMS, EP_RANKS, None, activation_precision=prec
        )
        assert uniform_rep is not None and uniform_rep.conserved
        uniform_rep.require_conserved()

    # R4: 1:2 ownership rejects unscaled 1:1 combine bytes
    ownership_1_2 = RoutedTokenOwnership(
        engine_rank=0,
        request_token_counts=(("req-0", 2),),
        num_layers=1,
        top_k=4,
        vector_bytes=1024,
        combine_vector_bytes=2048,
    )
    bad_unscaled_combine = (
        RoutedPhaseTable(
            layer=0,
            phase="dispatch",
            pair_payload_bytes=((0, 8, 1024),),
            request_pair_payload_bytes=(("req-0", 0, 8, 1024),),
        ),
        RoutedPhaseTable(
            layer=0,
            phase="combine",
            pair_payload_bytes=((8, 0, 1024),),
            request_pair_payload_bytes=(("req-0", 8, 0, 1024),),
        ),
    )
    rep_r4 = routed_moe_conservation_report(
        bad_unscaled_combine,
        ownership_1_2,
        EP_RANKS,
        evidence_mode=ROUTED_EVIDENCE_CAPTURED,
    )
    assert "owner-egress" in rep_r4.violations
    assert "transpose-symmetry" in rep_r4.violations

    # R5: non-vector-multiple combine bytes rejected under captured routing
    bad_granularity = (
        RoutedPhaseTable(
            layer=0,
            phase="dispatch",
            pair_payload_bytes=((0, 8, 1500),),
            request_pair_payload_bytes=(("req-0", 0, 8, 1500),),
        ),
        RoutedPhaseTable(
            layer=0,
            phase="combine",
            pair_payload_bytes=((8, 0, 3000),),
            request_pair_payload_bytes=(("req-0", 8, 0, 3000),),
        ),
    )
    rep_r5 = routed_moe_conservation_report(
        bad_granularity,
        ownership_1_2,
        EP_RANKS,
        evidence_mode=ROUTED_EVIDENCE_CAPTURED,
    )
    assert "vector-granularity" in rep_r5.violations

    # Single-engine uniform non-divisible floor edge case
    odd_dims = replace(DIMS, num_layers=1, hidden_size=3, top_k=1)
    odd_rec = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[ScheduledRequest("req-0", RequestPhase.DECODE, 1, context_length=4)],
        num_sampled=1,
    )
    odd_rep = routed_moe_conservation(
        odd_rec,
        odd_dims,
        (0, 8),
        None,
        activation_precision=MoeActivationPrecision(1, 2),
    )
    assert odd_rep is not None and odd_rep.conserved
    bad_odd_uniform = (
        RoutedPhaseTable(layer=0, phase="dispatch", pair_payload_bytes=((0, 8, 1),)),
        RoutedPhaseTable(layer=0, phase="combine", pair_payload_bytes=((8, 0, 1),)),
    )
    bad_odd_rep = routed_moe_conservation_report(
        bad_odd_uniform,
        RoutedTokenOwnership(
            engine_rank=0,
            request_token_counts=(("req-0", 1),),
            num_layers=1,
            top_k=1,
            vector_bytes=3,
            combine_vector_bytes=6,
        ),
        (0, 8),
        evidence_mode=ROUTED_EVIDENCE_UNIFORM,
    )
    assert "owner-egress" in bad_odd_rep.violations
    assert "transpose-symmetry" in bad_odd_rep.violations


def test_baseline_preservation_and_closed_form_ttft_tpot_and_dbo_overlap(
    tmp_path: Path,
) -> None:
    supply = _fixture_supply()
    raw_steps = _raw_steps()

    # Sink protocol bindings & disagreement guards
    dev_sink = DeviceRuntimeStepSink(
        SerialStepLowererConfig(dims=DIMS, tp_ranks=TP_RANKS, routed_moe_supply=supply)
    )
    assert isinstance(dev_sink, ExpertGroupStepSink)
    assert isinstance(dev_sink, MoePrecisionStepSink)
    dev_sink.bind_expert_group(EP_RANKS)
    dev_sink.bind_moe_activation_precision(MoeActivationPrecision(1, 2))
    dev_sink.bind_moe_activation_precision(MoeActivationPrecision(1, 2))
    with pytest.raises(RuntimeError, match="disagrees"):
        dev_sink.bind_moe_activation_precision(MoeActivationPrecision(1, 1))

    htsim_sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=TP_RANKS,
            dims=DIMS,
            workdir=tmp_path / "sink_bind",
            routed_moe_supply=supply,
        )
    )
    assert isinstance(htsim_sink, ExpertGroupStepSink)
    assert isinstance(htsim_sink, MoePrecisionStepSink)
    htsim_sink.bind_expert_group(EP_RANKS)
    htsim_sink.bind_moe_activation_precision(MoeActivationPrecision(1, 2))
    with pytest.raises(RuntimeError, match="disagrees"):
        htsim_sink.bind_moe_activation_precision(MoeActivationPrecision(2, 2))

    # E3: exact baseline graph & GOAL SHA-256 preservation under None and (2, 2)
    rec0 = StepRecord(step_index=0, virtual_time_ps=0, scheduled=raw_steps[0], num_sampled=2)
    for prec in (None, MoeActivationPrecision(2, 2)):
        cfg = SerialStepLowererConfig(
            dims=DIMS,
            tp_ranks=TP_RANKS,
            ep_ranks=EP_RANKS,
            routed_moe_supply=supply,
            moe_activation_precision=prec,
        )
        lowerer = SerialStepLowerer(cfg)
        graph = lowerer.lower(rec0)
        wire = json.dumps(
            execution_graph_to_json(graph), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        assert hashlib.sha256(wire).hexdigest() == (
            "c4e4cdd917f358500b76cda63502dede0e62af62436e3b9deec99fcf41895497"
        )
        goal = render_step_goal(
            rec0,
            DIMS,
            TP_RANKS,
            lowerer.timing(rec0).layer_calc_ns,
            ep_ranks=EP_RANKS,
            routed_supply=supply,
            activation_precision=prec,
        )
        assert hashlib.sha256(goal.render().encode("utf-8")).hexdigest() == (
            "232910adc7f9e7aea44b3435e2384308b1cf987f51d3c61bed4557f42d359844"
        )

    # E4: closed-form TTFT & TPOT across CoarseDeviceRuntime (source-only and receiver_ingress=True)
    expected_rx = {
        None: (393_931_840, 71_199_040),
        MoeActivationPrecision(2, 2): (393_931_840, 71_199_040),
        MoeActivationPrecision(1, 2): (307_874_880, 65_833_280),
        MoeActivationPrecision(1, 1): (221_817_920, 60_467_520),
    }
    expected_src = {
        None: (247_786_560, 62_433_600),
        MoeActivationPrecision(2, 2): (247_786_560, 62_433_600),
        MoeActivationPrecision(1, 2): (161_729_600, 57_067_840),
        MoeActivationPrecision(1, 1): (148_745_280, 56_084_800),
    }
    for rx_enabled, table in ((False, expected_src), (True, expected_rx)):
        for prec, (exp_ttft, exp_tpot) in table.items():
            clock = VirtualClock()
            sink = DeviceRuntimeStepSink(
                SerialStepLowererConfig(
                    dims=DIMS,
                    tp_ranks=TP_RANKS,
                    ep_ranks=EP_RANKS,
                    routed_moe_supply=supply,
                    moe_activation_precision=prec,
                ),
                runtime=CoarseDeviceRuntime(
                    CoarseDeviceProfile(rnic_rate_bps=400_000_000_000),
                    receiver_ingress=rx_enabled,
                ),
            )
            sink.bind_clock(clock)
            for idx, sched in enumerate(raw_steps):
                step = StepRecord(
                    step_index=idx,
                    virtual_time_ps=clock.now_ps,
                    scheduled=sched,
                    num_sampled=2,
                )
                sink(step, None)
            for metric in sink._reducer.latest_request_metrics:
                assert metric.ttft_ps == exp_ttft
                assert metric.tpot_ps == exp_tpot

    # E6 & B6 & R6: ObservedStepLowerer DBO microbatches, lower_routed_step, and sequenced GOAL
    rec1 = StepRecord(step_index=1, virtual_time_ps=0, scheduled=raw_steps[1], num_sampled=2)
    dbo_obs = _two_microbatch_dbo_observations(rec1)
    dbo_latencies: dict[tuple[int, int], int] = {}
    for prec in (
        MoeActivationPrecision(2, 2),
        MoeActivationPrecision(1, 2),
        MoeActivationPrecision(1, 1),
    ):
        cfg = SerialStepLowererConfig(
            dims=DIMS,
            tp_ranks=TP_RANKS,
            ep_ranks=EP_RANKS,
            routed_moe_supply=supply,
            moe_activation_precision=prec,
        )
        dbo_graph = ObservedStepLowerer(cfg).lower(rec1, dbo_obs)
        serial_ops = step_moe_alltoalls(
            rec1, DIMS, EP_RANKS, routed_supply=supply, activation_precision=prec
        )
        exp_disp = sum(
            b for op in serial_ops if op.phase == "dispatch" for _, _, b in op.pair_payload_bytes
        )
        exp_comb = sum(
            b for op in serial_ops if op.phase == "combine" for _, _, b in op.pair_payload_bytes
        )
        got_disp = sum(
            b
            for op in dbo_graph.operations
            if isinstance(op.work, CollectiveWork) and op.work.channel_hint == "dispatch"
            for _, _, b in op.work.pair_payload_bytes
        )
        got_comb = sum(
            b
            for op in dbo_graph.operations
            if isinstance(op.work, CollectiveWork) and op.work.channel_hint == "combine"
            for _, _, b in op.work.pair_payload_bytes
        )
        assert (got_disp, got_comb) == (exp_disp, exp_comb)

        # Compare overlapped DBO latency vs serial equivalent with identical 2*500_000 ps compute per layer
        serial_matched_ops = []
        comp_tail = None
        comm_tail = None
        for op in dbo_obs.operations:
            if isinstance(op.work, ComputeWork):
                deps = tuple(x for x in (comp_tail, comm_tail) if x is not None)
                serial_matched_ops.append(replace(op, depends_on=deps))
                comp_tail = op.operation_id
            else:
                deps = tuple(x for x in (comp_tail, comm_tail) if x is not None)
                serial_matched_ops.append(replace(op, depends_on=deps))
                comm_tail = op.operation_id
        serial_matched_graph = ObservedStepLowerer(cfg).lower(
            rec1,
            ExecutionObservations(
                operations=tuple(serial_matched_ops),
                completion_operation_ids=(comm_tail,),
            ),
        )
        rt_dbo = CoarseDeviceRuntime(
            CoarseDeviceProfile(rnic_rate_bps=400_000_000_000), receiver_ingress=True
        )
        rt_ser = CoarseDeviceRuntime(
            CoarseDeviceProfile(rnic_rate_bps=400_000_000_000), receiver_ingress=True
        )
        lat_dbo = rt_dbo.execute(dbo_graph).completed_at_ps
        lat_ser = rt_ser.execute(serial_matched_graph).completed_at_ps
        assert lat_dbo < lat_ser
        dbo_latencies[
            (prec.dispatch_bytes_per_element, prec.combine_bytes_per_element)
        ] = lat_dbo

        # Routed compute lowering & sequenced GOAL
        rc_cfg = replace(cfg, routed_compute=RoutedComputeConfig())
        rc_graph = SerialStepLowerer(rc_cfg).lower(rec1)
        rc_disp = sum(
            b
            for op in rc_graph.operations
            if isinstance(op.work, CollectiveWork) and op.work.channel_hint == "dispatch"
            for _, _, b in op.work.pair_payload_bytes
        )
        rc_comb = sum(
            b
            for op in rc_graph.operations
            if isinstance(op.work, CollectiveWork) and op.work.channel_hint == "combine"
            for _, _, b in op.work.pair_payload_bytes
        )
        assert (rc_disp, rc_comb) == (exp_disp, exp_comb)

        seqs = step_moe_message_sequences(
            rec1,
            DIMS,
            EP_RANKS,
            routed_supply=supply,
            grouping=MoeMessageGrouping.PER_TOKEN,
            activation_precision=prec,
        )
        assert sum(
            m.payload_bytes for s in seqs if s.phase == "dispatch" for m in s.messages
        ) == exp_disp
        assert sum(
            m.payload_bytes for s in seqs if s.phase == "combine" for m in s.messages
        ) == exp_comb
        seq_trace = render_sequenced_step_goal(
            rec1,
            DIMS,
            TP_RANKS,
            1000,
            ep_ranks=EP_RANKS,
            routed_supply=supply,
            message_grouping=MoeMessageGrouping.PER_EXPERT_GROUP,
            activation_precision=prec,
        )
        validate_request_moe_fidelity(
            rec1,
            DIMS,
            EP_RANKS,
            supply,
            seq_trace.messages,
            activation_precision=prec,
        )

    assert dbo_latencies[(2, 2)] > dbo_latencies[(1, 2)] > dbo_latencies[(1, 1)]

    # R6: stale symmetric 2:2 observed pair table rejected under 1:2 lowering
    sym_ops = step_moe_alltoalls(rec1, DIMS, EP_RANKS, routed_supply=supply)
    stale_obs_ops = []
    for op in sym_ops:
        stale_obs_ops.append(
            ExecutionOperation(
                operation_id=f"stale:l{op.layer}:{op.phase}",
                rank=0,
                logical_queue="cuda:0:nccl:ep",
                work=CollectiveWork(
                    collective="all-to-allv",
                    ranks=EP_RANKS,
                    payload_bytes=0,
                    channel_hint=op.phase,
                    pair_payload_bytes=op.pair_payload_bytes,
                ),
                correlation=OperationCorrelation(
                    request_ids=("req-0", "req-1"),
                    layer=op.layer,
                ),
            )
        )
    stale_obs = ExecutionObservations(
        operations=tuple(stale_obs_ops),
        completion_operation_ids=(stale_obs_ops[-1].operation_id,),
    )
    with pytest.raises(ValueError, match="pair payloads disagree"):
        lower_step_observations(
            rec1,
            DIMS,
            TP_RANKS,
            stale_obs,
            ep_ranks=EP_RANKS,
            routed_supply=supply,
            activation_precision=MoeActivationPrecision(1, 2),
        )
