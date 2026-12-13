"""Explicit FP16 Volta nameplate and sustained STREAM/HMMA envelopes."""

from __future__ import annotations

from simllm.compute.provider import GpuSpec

# Dense FP16 tensor arithmetic and HBM ceilings from the Tesla V100 datasheet.
# This profile does not describe native BF16/FP8 or measured sustained service.
V100_PCIE_FP16 = GpuSpec(name="v100-pcie-fp16", peak_flops=112e12, mem_bandwidth=900e9)

# Sustained SM70 tensor-core (HMMA.884 at 1,005 MHz) and STREAM HBM2 envelope
# for multi-rank hybrid stage-overlap and roofline studies.
V100_STREAM_HMMA_FP16 = GpuSpec(
    name="v100-stream-hmma-fp16",
    peak_flops=82.74e12,
    mem_bandwidth=891.6e9,
)


def volta_pooled_spec(
    ranks: int,
    per_rank: GpuSpec = V100_STREAM_HMMA_FP16,
) -> GpuSpec:
    """Aggregate compute and HBM bandwidth envelope across ``ranks`` devices."""
    if type(ranks) is not int or ranks <= 0:
        raise ValueError("ranks must be a positive integer")
    return GpuSpec(
        name=f"{ranks}x-{per_rank.name}",
        peak_flops=per_rank.peak_flops * ranks,
        mem_bandwidth=per_rank.mem_bandwidth * ranks,
    )
