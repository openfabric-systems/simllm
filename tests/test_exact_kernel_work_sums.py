"""Unit tests for COMP-8 exact integer FLOP and rational byte kernel work conservation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from simllm.compute import (
    FLOAT53_EXACT_INT_LIMIT,
    ModelDims,
    assert_exact_family_work_sum,
    step_kernel,
    verify_exact_family_work_sum,
)
from simllm.compute.hybrid import HybridModelDims, hybrid_step_kernel
from simllm.core import RequestPhase, ScheduledRequest, StepRecord

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTATIONS_PATH = REPO_ROOT / "examples" / "integer_kernel_work_sums_v1" / "expectations.json"
EXPECTATIONS_SHA256 = "b27845d16a5467205659bcc80af561747fb45a17832d941f8c76987d5102269e"


def _super_53_dense_dims() -> ModelDims:
    return ModelDims(
        num_layers=97,
        hidden_size=12289,
        intermediate_size=32769,
        num_heads=95,
        num_kv_heads=15,
        head_size=129,
        vocab_size=128257,
        dtype_bytes=2,
    )


def _super_53_hybrid_dims() -> HybridModelDims:
    base = ModelDims(
        num_layers=80,
        hidden_size=8193,
        intermediate_size=24577,
        num_heads=63,
        num_kv_heads=8,
        head_size=128,
        vocab_size=151937,
        dtype_bytes=2,
        num_experts=128,
        top_k=8,
        moe_intermediate_size=2049,
        local_num_experts=16,
        weight_dtype_bytes=0.51953125,
    )
    return HybridModelDims(
        dims=base,
        linear_attention_layers=60,
        linear_key_heads=16,
        linear_value_heads=32,
        linear_key_dim=128,
        linear_value_dim=128,
        linear_conv_width=4,
        linear_state_dtype_bytes=4.0,
        attention_output_gate=True,
        shared_expert_intermediate_size=2049,
    )


def test_super_2_53_witness_exhibits_float_double_rounding_but_zero_integer_residual():
    dims = _super_53_dense_dims()
    record = StepRecord(
        0,
        0,
        (
            ScheduledRequest("p0", RequestPhase.PREFILL, num_new_tokens=32768, context_length=131072),
            ScheduledRequest("d0", RequestPhase.DECODE, num_new_tokens=1, context_length=4097),
        ),
    )
    audit = verify_exact_family_work_sum(dims, record, num_sampled=3)
    assert audit.exceeds_float53_flops is True
    assert audit.fused.flops == 27_766_778_372_440_836
    assert audit.fused.flops > FLOAT53_EXACT_INT_LIMIT
    assert audit.flops_residual == 0
    assert audit.bytes_residual == Fraction(0)
    assert audit.float_ulp_flops == 4
    # Summing per-family float values double-rounds by +4 FLOPs, whereas single-rounded
    # hybrid_step_kernel(HybridModelDims(dims=dims)) agrees with step_kernel(dims) bit for bit.
    assert audit.float_family_sum_minus_fused == 4
    plain_fused = step_kernel(dims, record, num_sampled=3)
    wrapped_fused = hybrid_step_kernel(HybridModelDims(dims=dims), record, num_sampled=3)
    assert wrapped_fused.flops == plain_fused.flops
    assert wrapped_fused.bytes_moved == plain_fused.bytes_moved


def test_sub_ulp_single_flop_and_fractional_byte_corruptions_are_caught():
    model = _super_53_hybrid_dims()
    record = StepRecord(
        0,
        0,
        (
            ScheduledRequest("p0", RequestPhase.PREFILL, num_new_tokens=65536, context_length=131072),
            ScheduledRequest("d0", RequestPhase.DECODE, num_new_tokens=1, context_length=32769),
        ),
    )
    audit = verify_exact_family_work_sum(model, record, num_sampled=3)
    assert audit.exceeds_float53_flops is True
    assert audit.float_ulp_flops >= 2
    # Above 2**53, distinct integer FLOP counts collapse to one IEEE-754 float.
    assert float(audit.fused.flops + 1) == float(audit.fused.flops + 2)

    for index, fam in enumerate(audit.families):
        if fam.name == "kv_read":
            corrupted_bytes = list(audit.families)
            corrupted_bytes[index] = replace(fam, bytes_moved=fam.bytes_moved + Fraction(1, 8))
            with pytest.raises(ValueError, match="family exact byte sum"):
                assert_exact_family_work_sum(audit.fused, corrupted_bytes)
        else:
            corrupted_flops = list(audit.families)
            corrupted_flops[index] = replace(fam, flops=fam.flops + 1)
            with pytest.raises(ValueError, match=r"residual \+1"):
                assert_exact_family_work_sum(audit.fused, corrupted_flops)


def test_invalid_inputs_are_refused():
    dims = _super_53_dense_dims()
    record = StepRecord(
        0,
        0,
        (ScheduledRequest("d0", RequestPhase.DECODE, num_new_tokens=1, context_length=16),),
    )
    with pytest.raises(ValueError, match="nonnegative"):
        verify_exact_family_work_sum(dims, record, num_sampled=-1)
    with pytest.raises(TypeError, match="num_sampled must be an integer"):
        verify_exact_family_work_sum(dims, record, num_sampled=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ModelDims or HybridModelDims"):
        verify_exact_family_work_sum("bad", record, num_sampled=1)  # type: ignore[arg-type]


def test_comp8_frozen_expectations_and_transformer_hash_lock():
    raw = EXPECTATIONS_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTATIONS_SHA256
    payload = json.loads(raw.decode("utf-8"))
    assert payload["schema"] == "simllm-integer-kernel-work-sums-expectations-v1"
    assert payload["task_id"] == "COMP-8"
    for rel_path, expected_sha in payload["locked_files"].items():
        observed = hashlib.sha256(
            (REPO_ROOT / rel_path).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        assert observed == expected_sha
