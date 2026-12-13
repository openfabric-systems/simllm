"""Stage-level byte and FLOP model for 40-layer hybrid Gated DeltaNet + sparse MoE.

Models a 35B-total / 3B-active hybrid architecture interleaving 30 linear
Gated DeltaNet layers and 10 sparse index-scored full-attention layers across
4-stream hyper-connections (HC-4), 256 routed experts (top-8) plus 1 shared
expert, per-layer embeddings (PLE), and 1-layer multi-token prediction (MTP).
Supports symmetric sharding across 8, 16, 32, or 64 ranks under both replicated
and owner-sharded hyper-connection execution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from simllm.compute.provider import GpuSpec
from simllm.compute.quant import weight_format
from simllm.compute.volta import V100_STREAM_HMMA_FP16


def expected_active_experts(
    rows: int,
    num_experts: int = 256,
    top_k: int = 8,
) -> float:
    """Expected distinct routed experts touched by ``rows`` token positions."""
    if rows <= 0:
        return 0.0
    if top_k >= num_experts:
        return float(num_experts)
    miss_prob = (1.0 - (top_k / float(num_experts))) ** rows
    return float(num_experts) * (1.0 - miss_prob)


@dataclass(frozen=True, kw_only=True)
class Qwen4HybridConfig:
    """Architectural dimensions and storage formats for the 40-layer hybrid MoE."""

    num_layers: int = 40
    gdn_layers: int = 30
    sparse_attn_layers: int = 10
    hidden_size: int = 2048
    hc_streams: int = 4
    hc_bottleneck: int = 128
    gdn_key_heads: int = 16
    gdn_value_heads: int = 32
    gdn_head_dim: int = 128
    gdn_conv_width: int = 4
    attn_query_heads: int = 16
    attn_kv_heads: int = 2
    attn_head_dim: int = 256
    sparse_selected_tokens: int = 2048
    index_block_tokens: int = 32
    index_block_bytes: int = 1088  # Q8_0 4-token compressed index key block
    num_routed_experts: int = 256
    top_k: int = 8
    expert_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    vocab_size: int = 248320
    ple_projection_in: int = 10240
    mtp_layers: int = 1
    routed_weight_format: str = "q4_0"
    dense_weight_format: str = "q8_0"
    kv_bytes_per_elem: float = 1.0625  # Q8_0 KV block bytes per element
    activation_bytes: int = 2

    def __post_init__(self) -> None:
        if self.gdn_layers + self.sparse_attn_layers != self.num_layers:
            raise ValueError("gdn_layers + sparse_attn_layers must equal num_layers")
        if self.top_k <= 0 or self.top_k > self.num_routed_experts:
            raise ValueError("top_k must lie in 1..num_routed_experts")


@dataclass(frozen=True, kw_only=True)
class Qwen4StageBreakdown:
    """Per-rank and cluster-wide byte, FLOP, and roofline breakdown for one step."""

    ranks: int
    total_rows: int
    writer_requests: int
    writer_rows: int
    reader_rows: int
    context_tokens: int
    mtp_draft_k: int
    owner_sharded_hc: bool
    active_experts_per_layer: float
    gdn_bytes_per_rank: int
    sparse_attn_bytes_per_rank: int
    routed_moe_bytes_per_rank: int
    shared_moe_bytes_per_rank: int
    hc_ple_bytes_per_rank: int
    head_mtp_bytes_per_rank: int
    total_bytes_per_rank: int
    total_flops_per_rank: int
    hbm_roof_ms: float
    compute_roof_ms: float
    napkin_floor_ms: float


def qwen4_35b_a3b_config(
    *,
    routed_weight_format: str = "q4_0",
    dense_weight_format: str = "q8_0",
    index_q8: bool = True,
) -> Qwen4HybridConfig:
    """Construct the canonical 40-layer 35B-A3B hybrid MoE configuration."""
    return Qwen4HybridConfig(
        routed_weight_format=routed_weight_format,
        dense_weight_format=dense_weight_format,
        index_block_bytes=1088 if index_q8 else 4096,
    )


def qwen4_routed_expert_bytes_per_rank(
    cfg: Qwen4HybridConfig,
    ranks: int,
) -> float:
    """HBM bytes per rank for one active routed expert in one MoE layer."""
    b_routed = weight_format(cfg.routed_weight_format).bytes_per_element
    # Gate + Up + Down = 3 * hidden_size * (expert_intermediate_size / ranks)
    elems_per_expert_rank = (
        3.0 * cfg.hidden_size * (cfg.expert_intermediate_size / float(ranks))
    )
    return elems_per_expert_rank * b_routed


def qwen4_moe_split_duplication_bytes_per_rank(
    cfg: Qwen4HybridConfig,
    *,
    ranks: int,
    subcohort_rows: tuple[int, ...],
) -> int:
    """Extra HBM weight bytes per rank across all layers from splitting rows."""
    if not subcohort_rows:
        raise ValueError("subcohort_rows must be non-empty")
    if any(r < 0 for r in subcohort_rows):
        raise ValueError("subcohort row counts must be nonnegative")
    total_r = sum(subcohort_rows)
    if total_r == 0:
        return 0
    u_merged = expected_active_experts(total_r, cfg.num_routed_experts, cfg.top_k)
    u_split = sum(
        expected_active_experts(r, cfg.num_routed_experts, cfg.top_k)
        for r in subcohort_rows
        if r > 0
    )
    extra_experts = max(0.0, u_split - u_merged)
    per_expert_b = qwen4_routed_expert_bytes_per_rank(cfg, ranks)
    total_layers = cfg.num_layers
    return round(extra_experts * per_expert_b * total_layers)


def analyze_qwen4_stage_roofline(
    cfg: Qwen4HybridConfig,
    *,
    ranks: int = 8,
    writer_requests: int = 0,
    mtp_draft_k: int = 0,
    reader_rows: int = 0,
    context_tokens: int = 131072,
    owner_sharded_hc: bool = True,
    per_rank_gpu: GpuSpec = V100_STREAM_HMMA_FP16,
) -> Qwen4StageBreakdown:
    """Compute per-rank distinct HBM bytes, tensor FLOPs, and roofline floor."""
    if ranks not in (8, 16, 32, 64):
        raise ValueError("ranks must be one of 8, 16, 32, 64")
    if writer_requests < 0 or mtp_draft_k < 0 or reader_rows < 0:
        raise ValueError("request, draft, and reader counts must be nonnegative")
    writer_rows = writer_requests * (1 + mtp_draft_k)
    total_rows = writer_rows + reader_rows
    if total_rows <= 0:
        raise ValueError("total_rows must be positive")

    b_dense = weight_format(cfg.dense_weight_format).bytes_per_element
    b_routed = weight_format(cfg.routed_weight_format).bytes_per_element
    h = cfg.hidden_size

    # 1. GDN linear-attention layers (30 layers):
    # Projections: Q (2048->2048), K (2048->2048), V (2048->4096), Gate (2048->4096),
    # O_proj (4096->2048), sharded 1/ranks, plus FP32 recurrent state per request.
    gdn_proj_elems_rank = (2 * h * h + 3 * h * (2 * h)) / float(ranks)
    gdn_state_elems_rank = (
        (cfg.gdn_value_heads / float(ranks)) * cfg.gdn_head_dim * cfg.gdn_head_dim
    )
    active_seq_count = writer_requests + (max(1, reader_rows // 64) if reader_rows > 0 else 0)
    gdn_state_rw_bytes = round(
        2.0 * (active_seq_count + total_rows * 0.32) * gdn_state_elems_rank * 4.0
    )
    gdn_layer_bytes = round(
        gdn_proj_elems_rank * b_dense
        + gdn_state_rw_bytes
        + total_rows * (6 * h / max(1.0, ranks / 4.0)) * cfg.activation_bytes * 2.0
    )
    gdn_bytes_rank = cfg.gdn_layers * gdn_layer_bytes
    gdn_flops_rank = round(
            cfg.gdn_layers
            * (
                2.0 * total_rows * gdn_proj_elems_rank
                + 4.0 * total_rows * gdn_state_elems_rank
            )
        )

    # 2. Sparse index-scored full-attention layers (10 layers):
    # Query + output gate (2048 -> 2 * 4096) + KV + O_proj (4096 -> 2048), sharded 1/ranks,
    # plus index scan over context_tokens / 32 blocks and selected 2048 KV reads.
    kv_rep_per_rank = max(1.0, cfg.attn_kv_heads / float(ranks))
    qsa_proj_elems_rank = (
        (3.0 * h * (cfg.attn_query_heads * cfg.attn_head_dim)) / float(ranks)
        + 2.0 * h * kv_rep_per_rank * cfg.attn_head_dim
    )
    index_pools = math.ceil(context_tokens / float(cfg.index_block_tokens))
    # Index blocks are sharded across ranks along sequence pools.
    index_scan_bytes_rank = round((index_pools / float(ranks)) * cfg.index_block_bytes * max(1, active_seq_count))
    # With 2 KV heads across >=2 ranks, each rank holds 1 replicated KV head up to 8 ranks
    # (K 256 + V 256 = 512 elems/token/rank), and stripes sequence pools beyond 8 ranks.
    selected_tok = min(context_tokens, cfg.sparse_selected_tokens)
    kv_seq_stripe = min(1.0, 8.0 / float(ranks))
    selected_kv_bytes_rank = round(
        total_rows
        * selected_tok
        * kv_seq_stripe
        * 2.0
        * kv_rep_per_rank
        * cfg.attn_head_dim
        * cfg.activation_bytes
    )
    qsa_bytes_rank = round(
            cfg.sparse_attn_layers
            * (qsa_proj_elems_rank * b_dense + index_scan_bytes_rank + selected_kv_bytes_rank)
        )
    qsa_flops_rank = round(
            cfg.sparse_attn_layers
            * (
                2.0 * total_rows * qsa_proj_elems_rank
                + 4.0
                * total_rows
                * (cfg.attn_query_heads / float(ranks))
                * cfg.attn_head_dim
                * selected_tok
            )
        )

    # 3. Routed + Shared MoE (40 layers):
    u_active = expected_active_experts(total_rows, cfg.num_routed_experts, cfg.top_k)
    per_expert_b = qwen4_routed_expert_bytes_per_rank(cfg, ranks)
    moe_act_bytes_layer = (
        total_rows
        * (cfg.top_k + 1)
        * (2.0 * h + cfg.expert_intermediate_size / float(ranks))
        * cfg.activation_bytes
    )
    routed_moe_bytes_rank = round(cfg.num_layers * (u_active * per_expert_b + moe_act_bytes_layer))
    shared_elems_rank = (
        3.0 * h * (cfg.shared_expert_intermediate_size / float(ranks))
        + h * cfg.num_routed_experts / float(ranks)
    )
    shared_moe_bytes_rank = round(cfg.num_layers * shared_elems_rank * b_dense)
    moe_flops_per_layer_rank = (
        2.0
        * total_rows
        * (cfg.top_k + 1)
        * 3.0
        * h
        * (cfg.expert_intermediate_size / float(ranks))
    )
    moe_flops_rank = round(cfg.num_layers * moe_flops_per_layer_rank)

    # 4. 4-Stream Hyper-Connections (80 sets) + Per-Layer Embeddings (PLE):
    # Replicated HC runs all R rows on every rank; owner-sharded HC runs G = ceil(R / ranks)
    # rows and streams 1/ranks of the HC-4 / PLE projection weights on each owner rank.
    hc_rows = math.ceil(total_rows / float(ranks)) if owner_sharded_hc else total_rows
    hc_weight_scale = (1.0 / float(ranks)) if owner_sharded_hc else 1.0
    hc_set_weight_bytes = (
        (cfg.hc_streams * h * cfg.hc_bottleneck) * 1.0
        + (h * cfg.hc_streams * h) * b_dense
    ) * hc_weight_scale
    ple_weight_bytes = (cfg.ple_projection_in * h * b_dense) * hc_weight_scale
    hc_stream_act_bytes = 3 * hc_rows * cfg.hc_streams * h * cfg.activation_bytes
    hc_ple_bytes_rank = round(80.0 * (hc_set_weight_bytes + hc_stream_act_bytes) + ple_weight_bytes)
    hc_ple_flops_rank = round(
            80.0
            * 2.0
            * hc_rows
            * (cfg.hc_streams * h * cfg.hc_bottleneck + h * cfg.hc_streams * h)
            + 2.0 * hc_rows * cfg.ple_projection_in * h * hc_weight_scale
        )

    # 5. LM Head + Native k-draft MTP (1 MoE + attention layer per draft step on writer_requests):
    lm_head_elems_rank = (h * cfg.vocab_size) / float(ranks)
    lm_head_rows = max(1, writer_rows if writer_rows > 0 else 1)
    head_bytes_rank = lm_head_elems_rank * b_dense
    head_flops_rank = 2.0 * lm_head_rows * lm_head_elems_rank

    mtp_bytes_rank = 0.0
    mtp_flops_rank = 0.0
    if writer_requests > 0 and mtp_draft_k > 0:
        u_mtp = expected_active_experts(writer_requests, cfg.num_routed_experts, cfg.top_k)
        mtp_round_bytes = (
            u_mtp * per_expert_b
            + shared_elems_rank * b_dense
            + qsa_proj_elems_rank * b_dense
            + head_bytes_rank * 0.25  # top-candidate / sharded draft head + projection
        )
        # Distinct MTP weights cached across k rounds + per-round draft state/KV reads
        mtp_bytes_rank = mtp_round_bytes + mtp_draft_k * (
            u_mtp * per_expert_b * 0.35 + selected_kv_bytes_rank / float(max(1, total_rows)) * writer_requests
        )
        mtp_flops_rank = mtp_draft_k * (
            2.0 * writer_requests * (qsa_proj_elems_rank + lm_head_elems_rank * 0.25)
            + 2.0
            * writer_requests
            * (cfg.top_k + 1)
            * 3.0
            * h
            * (cfg.expert_intermediate_size / float(ranks))
        )

    head_mtp_bytes_rank = round(head_bytes_rank + mtp_bytes_rank)
    head_mtp_flops_rank = round(head_flops_rank + mtp_flops_rank)

    total_bytes_rank = (
        gdn_bytes_rank
        + qsa_bytes_rank
        + routed_moe_bytes_rank
        + shared_moe_bytes_rank
        + hc_ple_bytes_rank
        + head_mtp_bytes_rank
    )
    total_flops_rank = (
        gdn_flops_rank
        + qsa_flops_rank
        + moe_flops_rank
        + hc_ple_flops_rank
        + head_mtp_flops_rank
    )

    hbm_roof_ms = (total_bytes_rank / per_rank_gpu.mem_bandwidth) * 1e3
    compute_roof_ms = (total_flops_rank / per_rank_gpu.peak_flops) * 1e3
    # Routed MoE + GDN are HBM-bound while wide prefill projections partially hit tensor roof;
    # overall step floor is bounded below by max(HBM, compute) per stage family.
    stage_floor_s = (
        max(gdn_bytes_rank / per_rank_gpu.mem_bandwidth, gdn_flops_rank / per_rank_gpu.peak_flops)
        + max(qsa_bytes_rank / per_rank_gpu.mem_bandwidth, qsa_flops_rank / per_rank_gpu.peak_flops)
        + max(
            (routed_moe_bytes_rank + shared_moe_bytes_rank) / per_rank_gpu.mem_bandwidth,
            moe_flops_rank / per_rank_gpu.peak_flops,
        )
        + max(
            hc_ple_bytes_rank / per_rank_gpu.mem_bandwidth,
            hc_ple_flops_rank / per_rank_gpu.peak_flops,
        )
        + max(
            head_mtp_bytes_rank / per_rank_gpu.mem_bandwidth,
            head_mtp_flops_rank / per_rank_gpu.peak_flops,
        )
    )
    napkin_floor_ms = max(hbm_roof_ms, compute_roof_ms, stage_floor_s * 1e3)
    void_routed = b_routed  # keep linter happy without dead expression
    _ = void_routed

    return Qwen4StageBreakdown(
        ranks=ranks,
        total_rows=total_rows,
        writer_requests=writer_requests,
        writer_rows=writer_rows,
        reader_rows=reader_rows,
        context_tokens=context_tokens,
        mtp_draft_k=mtp_draft_k,
        owner_sharded_hc=owner_sharded_hc,
        active_experts_per_layer=u_active,
        gdn_bytes_per_rank=gdn_bytes_rank,
        sparse_attn_bytes_per_rank=qsa_bytes_rank,
        routed_moe_bytes_per_rank=routed_moe_bytes_rank,
        shared_moe_bytes_per_rank=shared_moe_bytes_rank,
        hc_ple_bytes_per_rank=hc_ple_bytes_rank,
        head_mtp_bytes_per_rank=head_mtp_bytes_rank,
        total_bytes_per_rank=total_bytes_rank,
        total_flops_per_rank=total_flops_rank,
        hbm_roof_ms=hbm_roof_ms,
        compute_roof_ms=compute_roof_ms,
        napkin_floor_ms=napkin_floor_ms,
    )
