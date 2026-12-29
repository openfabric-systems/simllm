"""Exact integer FLOP and rational byte accounting for fused and family step kernels.

Above ``2**53`` FLOPs (reached by a 32k-token prefill chunk on a 100B-class
rank), IEEE-754 double-precision ``float`` spacing exceeds ``1`` FLOP, so
comparing ``sum(k.flops for k in families) == fused.flops`` in ``float`` both
introduces double-rounding false negatives and masks sub-ULP integer defects.
This module projects both :class:`~simllm.compute.transformer.ModelDims` and
:class:`~simllm.compute.hybrid.HybridModelDims` step work in arbitrary-precision
``int`` FLOPs and exact dyadic :class:`~fractions.Fraction` bytes without
modifying ``simllm/compute/transformer.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from simllm.compute.hybrid import HybridModelDims
from simllm.compute.transformer import ModelDims, step_shape
from simllm.core import StepRecord

#: Largest contiguous integer threshold where every integer <= N is exact in IEEE-754 binary64.
FLOAT53_EXACT_INT_LIMIT = 1 << 53


def _validate_num_sampled(num_sampled: int) -> int:
    if isinstance(num_sampled, bool) or not isinstance(num_sampled, int):
        raise TypeError("num_sampled must be an integer")
    if num_sampled < 0:
        raise ValueError("num_sampled must be nonnegative")
    return num_sampled


@dataclass(frozen=True)
class ExactKernelWork:
    """Exact arbitrary-precision work of one fused or family kernel."""

    name: str
    flops: int
    bytes_moved: Fraction
    config: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.flops, bool) or not isinstance(self.flops, int):
            raise TypeError("ExactKernelWork.flops must be an int")
        if self.flops < 0:
            raise ValueError("ExactKernelWork.flops must be nonnegative")
        if not isinstance(self.bytes_moved, Fraction):
            raise TypeError("ExactKernelWork.bytes_moved must be a Fraction")
        if self.bytes_moved < 0:
            raise ValueError("ExactKernelWork.bytes_moved must be nonnegative")


@dataclass(frozen=True)
class ExactWorkSumAudit:
    """Exact integer/Fraction and IEEE-754 float comparison of fused versus family work."""

    fused: ExactKernelWork
    families: tuple[ExactKernelWork, ...]
    flops_residual: int
    bytes_residual: Fraction
    exceeds_float53_flops: bool
    float_ulp_flops: int
    float_family_sum_minus_fused: int


def _float_ulp_at(exact_flops: int) -> int:
    if exact_flops <= FLOAT53_EXACT_INT_LIMIT:
        return 1
    return 1 << (exact_flops.bit_length() - 53)


def exact_step_family_work(
    dims: ModelDims,
    record: StepRecord,
    num_sampled: int,
) -> tuple[ExactKernelWork, ...]:
    """Exact family work tuple for a :class:`ModelDims` step."""

    if not isinstance(dims, ModelDims):
        raise TypeError("dims must be a ModelDims")
    sampled = _validate_num_sampled(num_sampled)
    new_tokens, kv_read_tokens, attention_pairs = step_shape(record)
    attn_weight_bytes = int(dims.attention_params * dims.weight_element_bytes)
    mlp_weight_bytes = dims.weight_bytes - attn_weight_bytes
    kv_bytes = (
        2
        * kv_read_tokens
        * dims.num_layers
        * dims.num_kv_heads
        * dims.head_size
        * Fraction(dims.kv_element_bytes)
    )
    return (
        ExactKernelWork(
            name="attn_gemm",
            flops=2 * new_tokens * dims.attention_params,
            bytes_moved=Fraction(attn_weight_bytes),
            config=(("new_tokens", new_tokens),),
        ),
        ExactKernelWork(
            name="attn_score",
            flops=4 * attention_pairs * dims.num_layers * dims.num_heads * dims.head_size,
            bytes_moved=Fraction(0),
            config=(("new_tokens", new_tokens), ("kv_tokens", kv_read_tokens)),
        ),
        ExactKernelWork(
            name="mlp_gemm",
            flops=2 * new_tokens * dims.mlp_active_params,
            bytes_moved=Fraction(mlp_weight_bytes),
            config=(("new_tokens", new_tokens),),
        ),
        ExactKernelWork(
            name="lm_head",
            flops=2 * sampled * dims.hidden_size * dims.vocab_size,
            bytes_moved=Fraction(dims.lm_head_bytes),
            config=(("sampled", sampled),),
        ),
        ExactKernelWork(
            name="kv_read",
            flops=0,
            bytes_moved=kv_bytes,
            config=(("kv_tokens", kv_read_tokens),),
        ),
    )


def exact_step_kernel_work(
    dims: ModelDims,
    record: StepRecord,
    num_sampled: int,
) -> ExactKernelWork:
    """Exact fused step work for a :class:`ModelDims` step."""

    if not isinstance(dims, ModelDims):
        raise TypeError("dims must be a ModelDims")
    sampled = _validate_num_sampled(num_sampled)
    new_tokens, kv_read_tokens, attention_pairs = step_shape(record)
    dense_flops = 2 * new_tokens * (dims.attention_params + dims.mlp_active_params)
    attn_flops = 4 * attention_pairs * dims.num_layers * dims.num_heads * dims.head_size
    head_flops = 2 * sampled * dims.hidden_size * dims.vocab_size
    kv_bytes = (
        2
        * kv_read_tokens
        * dims.num_layers
        * dims.num_kv_heads
        * dims.head_size
        * Fraction(dims.kv_element_bytes)
    )
    return ExactKernelWork(
        name="llm_step",
        flops=dense_flops + attn_flops + head_flops,
        bytes_moved=Fraction(dims.weight_bytes + dims.lm_head_bytes) + kv_bytes,
        config=(
            ("new_tokens", new_tokens),
            ("sampled", sampled),
            ("kv_tokens", kv_read_tokens),
        ),
    )


def exact_hybrid_family_work(
    hybrid: HybridModelDims,
    record: StepRecord,
    num_sampled: int,
) -> tuple[ExactKernelWork, ...]:
    """Exact family work tuple for a :class:`HybridModelDims` step."""

    if not isinstance(hybrid, HybridModelDims):
        raise TypeError("hybrid must be a HybridModelDims")
    sampled = _validate_num_sampled(num_sampled)
    d = hybrid.dims
    new_tokens, kv_read_tokens, attention_pairs = step_shape(record)
    attn_weight_bytes = int(hybrid.attention_params * d.weight_element_bytes)
    linear_weight_bytes = int(hybrid.linear_attention_params * d.weight_element_bytes)
    mlp_weight_bytes = hybrid.weight_bytes - attn_weight_bytes - linear_weight_bytes
    linear_state_bytes = 2 * len(record.scheduled) * hybrid.linear_state_bytes_per_request
    kv_bytes = (
        2
        * kv_read_tokens
        * hybrid.full_attention_layers
        * d.num_kv_heads
        * d.head_size
        * Fraction(d.kv_element_bytes)
    )
    linear: list[ExactKernelWork] = []
    if hybrid.linear_attention_layers > 0:
        linear.append(
            ExactKernelWork(
                name="linear_attn",
                flops=(
                    2 * new_tokens * hybrid.linear_attention_params
                    + new_tokens * hybrid.linear_recurrence_flops_per_token
                ),
                bytes_moved=Fraction(linear_weight_bytes + linear_state_bytes),
                config=(("new_tokens", new_tokens), ("requests", len(record.scheduled))),
            )
        )
    score_flops = (
        4 * attention_pairs * hybrid.full_attention_layers * d.num_heads * d.head_size
    )
    return (
        ExactKernelWork(
            name="attn_gemm",
            flops=2 * new_tokens * hybrid.attention_params,
            bytes_moved=Fraction(attn_weight_bytes),
            config=(("new_tokens", new_tokens),),
        ),
        ExactKernelWork(
            name="attn_score",
            flops=score_flops,
            bytes_moved=Fraction(0),
            config=(("new_tokens", new_tokens), ("kv_tokens", kv_read_tokens)),
        ),
        *linear,
        ExactKernelWork(
            name="mlp_gemm",
            flops=2 * new_tokens * hybrid.mlp_active_params,
            bytes_moved=Fraction(mlp_weight_bytes),
            config=(("new_tokens", new_tokens),),
        ),
        ExactKernelWork(
            name="lm_head",
            flops=2 * sampled * d.hidden_size * d.vocab_size,
            bytes_moved=Fraction(hybrid.lm_head_bytes),
            config=(("sampled", sampled),),
        ),
        ExactKernelWork(
            name="kv_read",
            flops=0,
            bytes_moved=kv_bytes,
            config=(("kv_tokens", kv_read_tokens),),
        ),
    )


def exact_hybrid_kernel_work(
    hybrid: HybridModelDims,
    record: StepRecord,
    num_sampled: int,
) -> ExactKernelWork:
    """Exact fused step work for a :class:`HybridModelDims` step."""

    if not isinstance(hybrid, HybridModelDims):
        raise TypeError("hybrid must be a HybridModelDims")
    sampled = _validate_num_sampled(num_sampled)
    d = hybrid.dims
    new_tokens, kv_read_tokens, attention_pairs = step_shape(record)
    proj_flops = 2 * new_tokens * (
        hybrid.attention_params
        + hybrid.linear_attention_params
        + hybrid.mlp_active_params
    )
    recurrence_flops = new_tokens * hybrid.linear_recurrence_flops_per_token
    score_flops = (
        4 * attention_pairs * hybrid.full_attention_layers * d.num_heads * d.head_size
    )
    head_flops = 2 * sampled * d.hidden_size * d.vocab_size
    linear_state_bytes = 2 * len(record.scheduled) * hybrid.linear_state_bytes_per_request
    kv_bytes = (
        2
        * kv_read_tokens
        * hybrid.full_attention_layers
        * d.num_kv_heads
        * d.head_size
        * Fraction(d.kv_element_bytes)
    )
    return ExactKernelWork(
        name="llm_step",
        flops=proj_flops + recurrence_flops + score_flops + head_flops,
        bytes_moved=Fraction(
            hybrid.weight_bytes + hybrid.lm_head_bytes + linear_state_bytes
        )
        + kv_bytes,
        config=(
            ("new_tokens", new_tokens),
            ("sampled", sampled),
            ("kv_tokens", kv_read_tokens),
        ),
    )


def assert_exact_family_work_sum(
    fused: ExactKernelWork,
    families: Sequence[ExactKernelWork],
) -> None:
    """Require exact integer FLOP and rational byte conservation across families."""

    family_flops = sum(item.flops for item in families)
    if family_flops != fused.flops:
        residual = family_flops - fused.flops
        raise ValueError(
            f"family integer FLOP sum {family_flops} disagrees with fused {fused.flops} "
            f"(residual {residual:+d})"
        )
    family_bytes = sum((item.bytes_moved for item in families), start=Fraction(0))
    if family_bytes != fused.bytes_moved:
        residual_bytes = family_bytes - fused.bytes_moved
        raise ValueError(
            f"family exact byte sum {family_bytes} disagrees with fused {fused.bytes_moved} "
            f"(residual {residual_bytes})"
        )


def verify_exact_family_work_sum(
    dims: ModelDims | HybridModelDims,
    record: StepRecord,
    num_sampled: int,
) -> ExactWorkSumAudit:
    """Compute, assert, and summarize exact fused-versus-family work conservation."""

    if isinstance(dims, HybridModelDims):
        fused = exact_hybrid_kernel_work(dims, record, num_sampled)
        families = exact_hybrid_family_work(dims, record, num_sampled)
    elif isinstance(dims, ModelDims):
        fused = exact_step_kernel_work(dims, record, num_sampled)
        families = exact_step_family_work(dims, record, num_sampled)
    else:
        raise TypeError("dims must be a ModelDims or HybridModelDims")

    assert_exact_family_work_sum(fused, families)
    float_fused = int(float(fused.flops))
    float_family_acc = 0.0
    for item in families:
        float_family_acc += float(item.flops)
    float_family_sum = int(float_family_acc)
    return ExactWorkSumAudit(
        fused=fused,
        families=families,
        flops_residual=sum(item.flops for item in families) - fused.flops,
        bytes_residual=sum((item.bytes_moved for item in families), start=Fraction(0))
        - fused.bytes_moved,
        exceeds_float53_flops=fused.flops > FLOAT53_EXACT_INT_LIMIT,
        float_ulp_flops=_float_ulp_at(fused.flops),
        float_family_sum_minus_fused=float_family_sum - float_fused,
    )
