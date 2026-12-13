"""Public text-stack geometry of two hybrid Gated DeltaNet models as HybridModelDims.

Both models interleave three Gated DeltaNet (linear-attention) layers with one
gated full-attention layer. The numbers are the published configurations'
text stacks (``Qwen3_5ForConditionalGeneration`` / ``qwen3_5_text`` and the
MoE sibling); the vision encoder and the multi-token-prediction layer are not
part of a text step and are left out.

- ``Qwen/Qwen3.8-27B``: dense, 64 layers (48 linear, 16 full attention),
  hidden 5120, MLP 17408, 24 query and 4 KV heads of 256, linear attention
  with 16 key and 48 value heads of 128, short convolution 4, float32 state,
  output-gated full attention, vocabulary 248320. The same geometry stands in
  ``examples/model_extraction_qwen38_v1`` and the suite
  ``offline/calibration/suites/qwen3.8-27b-text-v1``.
- ``Qwen/Qwen3.6-35B-A3B``: MoE, 40 layers (30 linear, 10 full attention),
  hidden 2048, 16 query and 2 KV heads of 256, linear attention with 16 key
  and 32 value heads of 128, 256 routed experts of 512 with 8 active and one
  shared expert of 512, vocabulary 248320.

The storage formats are required arguments: a preset never picks a
quantization for its caller. ``tensor_parallel`` shards heads and MLP widths
the usual way; KV heads fewer than the ranks are replicated (one per rank).
"""

from __future__ import annotations

from simllm.compute.hybrid import HybridModelDims
from simllm.compute.quant import kv_format as _kv_format
from simllm.compute.quant import weight_format as _weight_format
from simllm.compute.transformer import ModelDims

QWEN38_27B = "Qwen/Qwen3.8-27B"
QWEN36_35B_A3B = "Qwen/Qwen3.6-35B-A3B"


def _shard(name: str, value: int, ranks: int) -> int:
    if value % ranks:
        raise ValueError(f"{name}={value} does not shard evenly over {ranks} ranks")
    return value // ranks


def _kv_heads(value: int, ranks: int) -> int:
    # KV heads shard when they outnumber the ranks and replicate otherwise
    if value >= ranks:
        return _shard("num_kv_heads", value, ranks)
    if ranks % value:
        raise ValueError(f"num_kv_heads={value} cannot replicate evenly over {ranks} ranks")
    return 1


def _check_ranks(tensor_parallel: int) -> None:
    if type(tensor_parallel) is not int or tensor_parallel <= 0:
        raise ValueError("tensor_parallel must be a positive integer")


def qwen38_27b_dims(
    *, weight_format: str, kv_format: str, tensor_parallel: int = 1
) -> HybridModelDims:
    """Per-rank geometry of Qwen3.8-27B's text stack at the named formats."""
    _check_ranks(tensor_parallel)
    tp = tensor_parallel
    dims = ModelDims(
        num_layers=64,
        hidden_size=5120,
        intermediate_size=_shard("intermediate_size", 17408, tp),
        num_heads=_shard("num_heads", 24, tp),
        num_kv_heads=_kv_heads(4, tp),
        head_size=256,
        vocab_size=248320,
        dtype_bytes=2,
        weight_dtype_bytes=_weight_format(weight_format).bytes_per_element,
        kv_dtype_bytes=_kv_format(kv_format).bytes_per_element,
    )
    return HybridModelDims(
        dims=dims,
        linear_attention_layers=48,
        linear_key_heads=_shard("linear_key_heads", 16, tp),
        linear_value_heads=_shard("linear_value_heads", 48, tp),
        linear_key_dim=128,
        linear_value_dim=128,
        linear_conv_width=4,
        linear_state_dtype_bytes=4.0,
        attention_output_gate=True,
    )


def qwen36_35b_a3b_dims(
    *, weight_format: str, kv_format: str, tensor_parallel: int = 1
) -> HybridModelDims:
    """Per-rank geometry of Qwen3.6-35B-A3B's text stack at the named formats.

    Experts are tensor-parallel (each rank holds a slice of every expert), so
    every rank streams a slice of all 256 experts and computes its slice of
    the 8 active ones.
    """
    _check_ranks(tensor_parallel)
    tp = tensor_parallel
    dims = ModelDims(
        num_layers=40,
        hidden_size=2048,
        # ignored for MoE dims; kept at the expert width for readability
        intermediate_size=_shard("moe_intermediate_size", 512, tp),
        num_heads=_shard("num_heads", 16, tp),
        num_kv_heads=_kv_heads(2, tp),
        head_size=256,
        vocab_size=248320,
        dtype_bytes=2,
        weight_dtype_bytes=_weight_format(weight_format).bytes_per_element,
        kv_dtype_bytes=_kv_format(kv_format).bytes_per_element,
        num_experts=256,
        top_k=8,
        moe_intermediate_size=_shard("moe_intermediate_size", 512, tp),
    )
    return HybridModelDims(
        dims=dims,
        shared_expert_intermediate_size=_shard("shared_expert_intermediate_size", 512, tp),
        linear_attention_layers=30,
        linear_key_heads=_shard("linear_key_heads", 16, tp),
        linear_value_heads=_shard("linear_value_heads", 32, tp),
        linear_key_dim=128,
        linear_value_dim=128,
        linear_conv_width=4,
        linear_state_dtype_bytes=4.0,
        attention_output_gate=True,
    )
