"""Hybrid (Gated DeltaNet) step pricing, shared experts and storage formats."""

from fractions import Fraction

import pytest

from simllm.compute import ModelDims
from simllm.compute.hybrid import HybridModelDims, hybrid_step_kernel, hybrid_step_kernels
from simllm.compute.hybrid_presets import qwen36_35b_a3b_dims, qwen38_27b_dims
from simllm.compute.quant import (
    KV_FORMATS,
    WEIGHT_FORMATS,
    NumberFormat,
    SideData,
    grouped_format,
    kv_format,
    weight_format,
)
from simllm.compute.transformer import step_kernel, step_kernels
from simllm.core import RequestPhase, ScheduledRequest, StepRecord

BASE = {
    "num_layers": 8,
    "hidden_size": 64,
    "intermediate_size": 256,
    "num_heads": 8,
    "num_kv_heads": 2,
    "head_size": 8,
    "vocab_size": 1000,
    "dtype_bytes": 2,
}
LINEAR = {
    "linear_attention_layers": 6,
    "linear_key_heads": 2,
    "linear_value_heads": 4,
    "linear_key_dim": 8,
    "linear_value_dim": 8,
    "linear_conv_width": 4,
}


def mixed_record() -> StepRecord:
    return StepRecord(step_index=0, virtual_time_ps=0, scheduled=[
        ScheduledRequest("p", RequestPhase.PREFILL, num_new_tokens=64, context_length=64),
        ScheduledRequest("d", RequestPhase.DECODE, num_new_tokens=1, context_length=100),
        ScheduledRequest("e", RequestPhase.DECODE, num_new_tokens=1, context_length=5000),
    ])


# ---- storage formats ----

@pytest.mark.parametrize(
    ("name", "bits"),
    [
        ("bf16", Fraction(16)),
        ("q8_0", Fraction(17, 2)),
        ("q6_k", Fraction(105, 16)),
        ("q4_0", Fraction(9, 2)),
        ("q4_1", Fraction(5)),
        ("q4_k", Fraction(9, 2)),
        ("iq4_xs", Fraction(17, 4)),
        ("mxfp4", Fraction(17, 4)),
        ("nvfp4", Fraction(9, 2)),
        ("int4-g128", Fraction(133, 32)),
    ],
)
def test_weight_format_widths_follow_their_block_layouts(name, bits):
    fmt = weight_format(name)
    assert fmt.bits_per_element == bits
    assert fmt.bytes_per_element == float(bits / 8)


def test_kv_format_widths():
    assert kv_format("fp16").bytes_per_element == 2.0
    assert kv_format("fp8-e4m3").bytes_per_element == 1.0
    assert kv_format("int8-g128").bits_per_element == Fraction(65, 8)
    assert set(KV_FORMATS) >= {"bf16", "fp16", "fp8-e4m3", "fp8-e5m2", "int8-g128"}


def test_format_lookup_and_validation():
    with pytest.raises(KeyError, match="unknown weight format"):
        weight_format("q3_nope")
    with pytest.raises(KeyError, match="unknown KV format"):
        kv_format("q4_k")
    with pytest.raises(ValueError):
        NumberFormat("bad", 0)
    with pytest.raises(ValueError):
        SideData(0, 32)
    custom = grouped_format("int4-g64", 4, 64, 16, 4)
    assert custom.bits_per_element == Fraction(4) + Fraction(20, 64)
    # every listed width is exact in binary floating point
    for fmt in (*WEIGHT_FORMATS.values(), *KV_FORMATS.values()):
        assert Fraction(fmt.bytes_per_element) == fmt.bits_per_element / 8


# ---- hybrid geometry ----

def hybrid(**extra) -> HybridModelDims:
    dims_keys = {"weight_dtype_bytes", "kv_dtype_bytes", "num_experts", "top_k",
                 "moe_intermediate_size"}
    dims = ModelDims(**BASE, **{k: v for k, v in extra.items() if k in dims_keys})
    return HybridModelDims(dims=dims, **{k: v for k, v in extra.items() if k not in dims_keys})


@pytest.mark.parametrize("kv", [None, 1.0, 0.5])
def test_plain_geometry_prices_exactly_as_the_plain_step(kv):
    plain = ModelDims(**BASE, kv_dtype_bytes=kv)
    wrapped = HybridModelDims(dims=plain)
    record = mixed_record()
    assert wrapped.full_attention_layers == 8
    assert wrapped.linear_attention_params == 0
    assert wrapped.linear_state_bytes_per_request == 0
    assert wrapped.weight_bytes == plain.weight_bytes
    fused = hybrid_step_kernel(wrapped, record, num_sampled=1)
    reference = step_kernel(plain, record, num_sampled=1)
    assert fused.flops == reference.flops
    assert fused.bytes_moved == reference.bytes_moved
    assert fused.config == reference.config
    assert fused.request_shapes == reference.request_shapes
    wrapped_families = [(k.name, k.flops, k.bytes_moved, k.config)
            for k in hybrid_step_kernels(wrapped, record, num_sampled=1)]
    plain_families = [(k.name, k.flops, k.bytes_moved, k.config)
              for k in step_kernels(plain, record, num_sampled=1)]
    assert wrapped_families == plain_families


def test_hybrid_layers_price_kv_over_full_attention_only():
    model = hybrid(**LINEAR)
    plain = ModelDims(**BASE)
    record = mixed_record()
    kv_tokens = 64 + 100 + 5000
    families = {k.name: k for k in hybrid_step_kernels(model, record, num_sampled=1)}
    reference = {k.name: k for k in step_kernels(plain, record, num_sampled=1)}
    assert model.full_attention_layers == 2
    assert model.kv_bytes_per_token == 2 * 2 * 2 * 8 * 2
    assert families["kv_read"].bytes_moved == 2 * kv_tokens * 2 * 2 * 8 * 2
    assert families["kv_read"].bytes_moved * 4 == reference["kv_read"].bytes_moved
    assert families["attn_score"].flops * 4 == reference["attn_score"].flops


def test_linear_attention_state_and_projections():
    model = hybrid(**LINEAR)
    qkv = 2 * 2 * 8 + 4 * 8
    value_width = 4 * 8
    per_layer = 64 * (qkv + value_width) + 64 * 2 * 4 + qkv * 4 + value_width * 64
    assert model.linear_attention_params == 6 * per_layer
    recurrent = 4 * 8 * 8 * 4
    conv = qkv * 3 * 2
    assert model.linear_state_bytes_per_request == 6 * (recurrent + conv)
    record = mixed_record()
    linear = {k.name: k for k in hybrid_step_kernels(model, record, num_sampled=1)}["linear_attn"]
    # state: one read and one write per scheduled request, independent of context
    weights = int(model.linear_attention_params * model.dims.weight_element_bytes)
    assert linear.bytes_moved == weights + 2 * 3 * model.linear_state_bytes_per_request
    assert linear.config == (("new_tokens", 66), ("requests", 3))
    assert linear.flops == 2 * 66 * model.linear_attention_params + (
        66 * model.linear_recurrence_flops_per_token
    )


@pytest.mark.parametrize("weight_bytes", [None, 0.5625, 0.51953125])
def test_hybrid_families_sum_to_fused_exactly(weight_bytes):
    from simllm.compute import verify_exact_family_work_sum

    model = hybrid(**LINEAR, weight_dtype_bytes=weight_bytes, kv_dtype_bytes=1.0,
                   attention_output_gate=True)
    record = mixed_record()
    fused = hybrid_step_kernel(model, record, num_sampled=2)
    families = hybrid_step_kernels(model, record, num_sampled=2)
    audit = verify_exact_family_work_sum(model, record, num_sampled=2)
    assert audit.flops_residual == 0
    assert audit.bytes_residual == 0
    assert sum(k.flops for k in families) == fused.flops
    assert sum(k.bytes_moved for k in families) == fused.bytes_moved
    assert fused.family_kernels == tuple(families)
    assert [k.name for k in families] == [
        "attn_gemm", "attn_score", "linear_attn", "mlp_gemm", "lm_head", "kv_read"]
    weights = sum(k.bytes_moved for k in families if k.name in ("attn_gemm", "mlp_gemm"))
    linear = families[2].bytes_moved - 2 * 3 * model.linear_state_bytes_per_request
    assert weights + linear == model.weight_bytes


def test_output_gate_and_shared_expert():
    plain = hybrid()
    gated = hybrid(attention_output_gate=True)
    assert gated.attention_params - plain.attention_params == 8 * 64 * 8 * 8
    moe = {"num_experts": 16, "top_k": 4, "moe_intermediate_size": 32}
    routed = hybrid(**moe)
    shared = hybrid(**moe, shared_expert_intermediate_size=32)
    assert shared.mlp_active_params - routed.mlp_active_params == 3 * 64 * 32 * 8
    assert shared.mlp_resident_params - routed.mlp_resident_params == 3 * 64 * 32 * 8


def test_hybrid_validation():
    with pytest.raises(ValueError, match="linear_attention_layers"):
        hybrid(linear_attention_layers=9)
    with pytest.raises(ValueError, match="positive head"):
        hybrid(linear_attention_layers=2)
    bad = dict(LINEAR, linear_value_heads=3)
    with pytest.raises(ValueError, match="multiple"):
        hybrid(**bad)
    with pytest.raises(ValueError, match="shared_expert"):
        hybrid(shared_expert_intermediate_size=32)


# ---- the two public model geometries ----

def test_qwen38_27b_text_stack():
    dims = qwen38_27b_dims(weight_format="bf16", kv_format="bf16")
    assert (dims.dims.num_layers, dims.full_attention_layers) == (64, 16)
    # 16 layers x K and V x 4 heads x 256 x 2 bytes
    assert dims.kv_bytes_per_token == 65_536
    # 48 layers x (48 value heads x 128 x 128 x 4 B + 10240 channels x 3 x 2 B)
    assert dims.linear_state_bytes_per_request == 48 * (48 * 128 * 128 * 4 + 10_240 * 3 * 2)
    assert dims.mlp_resident_params == 64 * 3 * 5120 * 17408
    # the text stack is below the published total, which adds vision and MTP
    text = (dims.attention_params + dims.linear_attention_params + dims.mlp_resident_params
            + 2 * 248_320 * 5120)
    assert 26.5e9 < text < 27_781_427_952


def test_qwen38_27b_formats_and_sharding():
    fp16 = qwen38_27b_dims(weight_format="fp16", kv_format="fp16", tensor_parallel=4)
    kv8 = qwen38_27b_dims(weight_format="q4_k", kv_format="fp8-e4m3", tensor_parallel=4)
    assert kv8.kv_bytes_per_token * 2 == fp16.kv_bytes_per_token == 16 * 2 * 1 * 256 * 2
    assert kv8.weight_bytes == int(
        (fp16.attention_params + fp16.linear_attention_params + fp16.mlp_resident_params)
        * 0.5625)
    assert fp16.linear_value_heads == 12 and fp16.dims.num_heads == 6
    with pytest.raises(ValueError, match="shard evenly"):
        qwen38_27b_dims(weight_format="fp16", kv_format="fp16", tensor_parallel=5)
    with pytest.raises(KeyError):
        qwen38_27b_dims(weight_format="nope", kv_format="fp16")


def test_qwen36_35b_a3b_text_stack():
    dims = qwen36_35b_a3b_dims(weight_format="bf16", kv_format="bf16")
    assert (dims.dims.num_layers, dims.full_attention_layers) == (40, 10)
    assert dims.kv_bytes_per_token == 10 * 2 * 2 * 256 * 2
    assert dims.mlp_resident_params == 40 * 3 * 2048 * 512 * (256 + 1)
    assert dims.mlp_active_params == 40 * 3 * 2048 * 512 * (8 + 1)
    tp4 = qwen36_35b_a3b_dims(weight_format="q4_k", kv_format="fp16", tensor_parallel=4)
    # two KV heads over four ranks: one replicated head per rank
    assert tp4.dims.num_kv_heads == 1
    assert tp4.dims.moe_intermediate_size == 128
