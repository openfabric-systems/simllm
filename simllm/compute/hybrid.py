"""Step cost of hybrid models that mix gated delta-rule linear attention with full attention.

:func:`simllm.compute.transformer.step_kernel` charges the KV cache, the
attention projections and the score/value passes over every layer. A hybrid
stack (the Qwen3.5 family's Gated DeltaNet models: three linear-attention
layers to one full-attention layer) keeps a per-token KV cache in its
full-attention layers only; each linear-attention layer keeps instead a fixed
recurrent state per request, read and written once per step whatever the
request's context length. Priced with the plain step, such a model would read
four times its KV bytes and none of its state.

This module prices those models without changing the plain step (whose source
is pinned by the frozen ``decode_hbm_crossover_v1`` study): a
:class:`HybridModelDims` wraps the per-rank :class:`ModelDims` with the
linear-attention geometry, the output-gated query projection and an
always-active shared expert, and :func:`hybrid_step_kernel` /
:func:`hybrid_step_kernels` price one step of it. With no linear layers, no
gate and no shared expert they give the plain step's flops and bytes exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

from simllm.compute.mixed import reads_as_plain
from simllm.compute.provider import KernelRequestShape, KernelSpec
from simllm.compute.transformer import ModelDims, step_shape
from simllm.core import StepRecord


@dataclass(frozen=True)
class HybridModelDims:
    """Per-rank hybrid geometry: a :class:`ModelDims` plus what it cannot say.

    ``linear_attention_layers`` of ``dims.num_layers`` layers are gated
    delta-rule linear attention with ``linear_key_heads`` and
    ``linear_value_heads`` heads per rank of ``linear_key_dim`` and
    ``linear_value_dim``, a depthwise short convolution of
    ``linear_conv_width`` and a recurrent state of
    ``linear_state_dtype_bytes`` per element (float32 in common models). The
    other layers are full attention with ``dims``' heads.
    ``attention_output_gate`` adds the per-head output gate folded into the
    query projection (it then emits twice the query width).
    ``shared_expert_intermediate_size`` adds one always-active shared expert
    per MoE layer, TP-sharded like the routed experts and present on every
    rank; its scalar gate is negligible and left out.
    """

    dims: ModelDims
    linear_attention_layers: int = 0
    linear_key_heads: int = 0
    linear_value_heads: int = 0
    linear_key_dim: int = 0
    linear_value_dim: int = 0
    linear_conv_width: int = 0
    linear_state_dtype_bytes: float = 4.0
    attention_output_gate: bool = False
    shared_expert_intermediate_size: int = 0

    def __post_init__(self) -> None:
        if self.shared_expert_intermediate_size and self.dims.num_experts == 0:
            raise ValueError("shared_expert_intermediate_size needs MoE dims")
        if self.shared_expert_intermediate_size and not reads_as_plain(self.dims):
            raise ValueError(
                "shared_expert_intermediate_size counts in every layer; a geometry with "
                "dense layers or its own shared expert already states it"
            )
        if not 0 <= self.linear_attention_layers <= self.dims.num_layers:
            raise ValueError("linear_attention_layers must lie in [0, num_layers]")
        if self.linear_attention_layers > 0:
            heads = (
                self.linear_key_heads,
                self.linear_value_heads,
                self.linear_key_dim,
                self.linear_value_dim,
            )
            if min(heads) <= 0:
                raise ValueError("linear-attention dims need positive head counts and dims")
            if self.linear_value_heads % self.linear_key_heads:
                raise ValueError("linear_value_heads must be a multiple of linear_key_heads")
            if self.linear_conv_width < 0 or self.linear_state_dtype_bytes <= 0:
                raise ValueError("linear-attention conv width and state width must be valid")

    @property
    def full_attention_layers(self) -> int:
        """Layers that keep a per-token KV cache and attend over it."""
        return self.dims.num_layers - self.linear_attention_layers

    @property
    def attention_params(self) -> int:
        """QKV (with the gate) and output projections on this rank, full-attention layers."""
        d = self.dims
        q_dim = d.num_heads * d.head_size
        kv_dim = d.num_kv_heads * d.head_size
        q_out = 2 * q_dim if self.attention_output_gate else q_dim
        per_layer = d.hidden_size * (q_out + 2 * kv_dim) + q_dim * d.hidden_size
        return per_layer * self.full_attention_layers

    @property
    def linear_qkv_channels(self) -> int:
        """Channels of a linear-attention layer's q, k and v (the convolution's input)."""
        return (
            2 * self.linear_key_heads * self.linear_key_dim
            + self.linear_value_heads * self.linear_value_dim
        )

    @property
    def linear_attention_params(self) -> int:
        """Linear-attention parameters on this rank, all such layers.

        Per layer: the input projection to q, k, v and the output gate z
        (``hidden x (qkv + value width)``), the per-head decay and write
        strength (``hidden x 2 * value heads``), the depthwise short
        convolution (``qkv channels x conv width``) and the output projection
        (``value width x hidden``). Norms and per-head scalars are left out,
        as for full attention.
        """
        if self.linear_attention_layers == 0:
            return 0
        hidden = self.dims.hidden_size
        value_width = self.linear_value_heads * self.linear_value_dim
        per_layer = (
            hidden * (self.linear_qkv_channels + value_width)
            + hidden * 2 * self.linear_value_heads
            + self.linear_qkv_channels * self.linear_conv_width
            + value_width * hidden
        )
        return per_layer * self.linear_attention_layers

    @property
    def linear_state_bytes_per_request(self) -> int:
        """Recurrent and convolution state one request keeps on this rank.

        The recurrent state is ``value heads x key dim x value dim`` at
        ``linear_state_dtype_bytes``; the convolution keeps its last
        ``conv width - 1`` inputs at the activation width.
        """
        if self.linear_attention_layers == 0:
            return 0
        recurrent = (
            self.linear_value_heads
            * self.linear_key_dim
            * self.linear_value_dim
            * self.linear_state_dtype_bytes
        )
        conv = (
            self.linear_qkv_channels
            * max(self.linear_conv_width - 1, 0)
            * self.dims.dtype_bytes
        )
        return int((recurrent + conv) * self.linear_attention_layers)

    @property
    def linear_recurrence_flops_per_token(self) -> int:
        """Delta-rule state arithmetic one new token costs, all such layers.

        Per value head the state is decayed, read with the key, written with
        the corrected value and read with the query: four passes over the
        ``key dim x value dim`` state, one multiply-add per element each
        (8 flops per state element). The convolution adds
        ``2 x qkv channels x conv width``.
        """
        if self.linear_attention_layers == 0:
            return 0
        state = 8 * self.linear_value_heads * self.linear_key_dim * self.linear_value_dim
        conv = 2 * self.linear_qkv_channels * self.linear_conv_width
        return (state + conv) * self.linear_attention_layers

    @property
    def kv_bytes_per_token(self) -> float:
        """KV-cache bytes one context token occupies on this rank."""
        d = self.dims
        return 2 * self.full_attention_layers * d.num_kv_heads * d.head_size * d.kv_element_bytes

    @property
    def mlp_active_params(self) -> int:
        """MLP parameters each new token multiplies against, all layers."""
        shared = 3 * self.dims.hidden_size * self.shared_expert_intermediate_size
        return self.dims.mlp_active_params + shared * self.dims.num_layers

    @property
    def mlp_resident_params(self) -> int:
        """MLP parameters stored (and streamed per step) on this rank."""
        shared = 3 * self.dims.hidden_size * self.shared_expert_intermediate_size
        return self.dims.mlp_resident_params + shared * self.dims.num_layers

    @property
    def weight_bytes(self) -> int:
        params = self.attention_params + self.linear_attention_params + self.mlp_resident_params
        return int(params * self.dims.weight_element_bytes)

    @property
    def lm_head_bytes(self) -> int:
        return self.dims.lm_head_bytes


def _kv_read_bytes(hybrid: HybridModelDims, kv_read_tokens: int) -> float:
    d = hybrid.dims
    return (
        2
        * kv_read_tokens
        * hybrid.full_attention_layers
        * d.num_kv_heads
        * d.head_size
        * d.kv_element_bytes
    )


def _linear_state_bytes(hybrid: HybridModelDims, record: StepRecord) -> int:
    """One read and one write of each scheduled request's linear-attention state."""
    return 2 * len(record.scheduled) * hybrid.linear_state_bytes_per_request


def hybrid_step_kernels(
    hybrid: HybridModelDims, record: StepRecord, num_sampled: int
) -> list[KernelSpec]:
    """The plain step's families over the full-attention layers, plus ``linear_attn``.

    ``attn_gemm``, ``attn_score``, ``mlp_gemm``, ``lm_head`` and ``kv_read``
    as in :func:`simllm.compute.transformer.step_kernels`, with attention
    and the KV over the full-attention layers only; ``linear_attn`` (after
    ``attn_score``, only when the model has linear layers) carries the
    linear projections, the delta-rule arithmetic for every new token and one
    read plus one write of every scheduled request's state
    (``new_tokens``, ``requests``). Weights are counted once; the MLP share
    is the remainder of :attr:`HybridModelDims.weight_bytes`, so fractional
    weight widths cannot lose a rounding unit against the fused total.
    """
    d = hybrid.dims
    new_tokens, kv_read_tokens, attention_pairs = step_shape(record)
    attn_weight_bytes = int(hybrid.attention_params * d.weight_element_bytes)
    linear_weight_bytes = int(hybrid.linear_attention_params * d.weight_element_bytes)
    mlp_weight_bytes = hybrid.weight_bytes - attn_weight_bytes - linear_weight_bytes
    linear: list[KernelSpec] = []
    if hybrid.linear_attention_layers > 0:
        linear.append(
            KernelSpec(
                name="linear_attn",
                flops=float(
                    2 * new_tokens * hybrid.linear_attention_params
                    + new_tokens * hybrid.linear_recurrence_flops_per_token
                ),
                bytes_moved=float(linear_weight_bytes + _linear_state_bytes(hybrid, record)),
                config=(("new_tokens", new_tokens), ("requests", len(record.scheduled))),
            )
        )
    score_flops = (
        4 * attention_pairs * hybrid.full_attention_layers * d.num_heads * d.head_size
    )
    return [
        KernelSpec(
            name="attn_gemm",
            flops=float(2 * new_tokens * hybrid.attention_params),
            bytes_moved=float(attn_weight_bytes),
            config=(("new_tokens", new_tokens),),
        ),
        KernelSpec(
            name="attn_score",
            flops=float(score_flops),
            bytes_moved=0.0,
            config=(("new_tokens", new_tokens), ("kv_tokens", kv_read_tokens)),
        ),
        *linear,
        KernelSpec(
            name="mlp_gemm",
            flops=float(2 * new_tokens * hybrid.mlp_active_params),
            bytes_moved=float(mlp_weight_bytes),
            config=(("new_tokens", new_tokens),),
        ),
        KernelSpec(
            name="lm_head",
            flops=float(2 * num_sampled * d.hidden_size * d.vocab_size),
            bytes_moved=float(hybrid.lm_head_bytes),
            config=(("sampled", num_sampled),),
        ),
        KernelSpec(
            name="kv_read",
            flops=0.0,
            bytes_moved=float(_kv_read_bytes(hybrid, kv_read_tokens)),
            config=(("kv_tokens", kv_read_tokens),),
        ),
    ]


def hybrid_step_kernel(hybrid: HybridModelDims, record: StepRecord, num_sampled: int) -> KernelSpec:
    """One hybrid step as a single fused kernel; its families sum to it in exact integers."""
    d = hybrid.dims
    families = hybrid_step_kernels(hybrid, record, num_sampled)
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
    head_flops = 2 * num_sampled * d.hidden_size * d.vocab_size
    total_bytes = (
        hybrid.weight_bytes
        + hybrid.lm_head_bytes
        + _linear_state_bytes(hybrid, record)
        + _kv_read_bytes(hybrid, kv_read_tokens)
    )
    return KernelSpec(
        name="llm_step",
        flops=float(proj_flops + recurrence_flops + score_flops + head_flops),
        bytes_moved=float(total_bytes),
        config=(
            ("new_tokens", new_tokens),
            ("sampled", num_sampled),
            ("kv_tokens", kv_read_tokens),
        ),
        family_kernels=tuple(families),
        request_shapes=tuple(
            KernelRequestShape(
                num_new_tokens=request.num_new_tokens,
                context_length=request.context_length,
            )
            for request in record.scheduled
        ),
    )
