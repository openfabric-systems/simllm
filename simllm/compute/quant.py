"""Storage widths of weight and KV-cache number formats.

The analytical step model (:mod:`simllm.compute.transformer`) prices every
weight element and every KV-cache element at a byte width. A quantized format
stores more than its element bits: block scales, block minimums or zero points
and super-block scales are streamed with the elements and cost HBM bytes too.
This module states each named format as its element width plus its per-group
side data, so the byte width a step pays is exact and its origin is visible.

The widths come from the formats' public definitions (llama.cpp/ggml block
layouts, the OCP Microscaling specification, NVFP4, the common grouped INT4
layout of AWQ/GPTQ checkpoints). A format here is a storage description only:
it says nothing about a kernel's dequantization cost or about model quality.

A mixed recipe (a checkpoint that stores some tensors at a wider format than
the rest) has no single width; describe it by its checkpoint bytes over its
parameter count, or by pricing its tensor groups separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class SideData:
    """``bits`` of side data stored once per ``group_elements`` elements."""

    bits: int
    group_elements: int

    def __post_init__(self) -> None:
        if type(self.bits) is not int or self.bits <= 0:
            raise ValueError("side-data bits must be a positive integer")
        if type(self.group_elements) is not int or self.group_elements <= 0:
            raise ValueError("side-data group must be a positive integer")


@dataclass(frozen=True)
class NumberFormat:
    """One storage format: element bits plus per-group side data.

    ``bits_per_element`` is exact (a :class:`~fractions.Fraction`), so a
    format's width never carries a rounding error into a byte count.
    """

    name: str
    element_bits: int
    side_data: tuple[SideData, ...] = ()
    source: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a number format needs a name")
        if type(self.element_bits) is not int or not 1 <= self.element_bits <= 32:
            raise ValueError("element_bits must be an integer from 1 to 32")

    @property
    def bits_per_element(self) -> Fraction:
        """Element bits plus every group's side data, amortized per element."""
        side = sum((Fraction(s.bits, s.group_elements) for s in self.side_data), Fraction(0))
        return self.element_bits + side

    @property
    def bytes_per_element(self) -> float:
        """The width :class:`~simllm.compute.transformer.ModelDims` takes.

        Every width in the tables below is a dyadic fraction, so the float is
        exact.
        """
        return float(self.bits_per_element / 8)


def grouped_format(
    name: str,
    element_bits: int,
    group_elements: int,
    scale_bits: int,
    zero_bits: int = 0,
) -> NumberFormat:
    """A plain one-level grouped format: one scale (and optional zero) a group."""
    side = [SideData(scale_bits, group_elements)]
    if zero_bits:
        side.append(SideData(zero_bits, group_elements))
    return NumberFormat(name, element_bits, tuple(side), source="grouped")


def _ggml(name: str, element_bits: int, *side: tuple[int, int]) -> NumberFormat:
    return NumberFormat(
        name, element_bits, tuple(SideData(b, g) for b, g in side), source="ggml block layout"
    )


#: Weight storage formats by name. Per-tensor scalars (one FP32 scale for a
#: whole tensor) are left out: they are negligible against any tensor size.
WEIGHT_FORMATS: dict[str, NumberFormat] = {
    f.name: f
    for f in (
        NumberFormat("bf16", 16),
        NumberFormat("fp16", 16),
        NumberFormat("fp8-e4m3", 8, source="per-tensor or per-channel scale"),
        # ggml: 32 int8 values and one fp16 scale
        _ggml("q8_0", 8, (16, 32)),
        # ggml: 256-element super-block, 16 sub-blocks with an int8 scale, one fp16 scale
        _ggml("q6_k", 6, (8, 16), (16, 256)),
        # ggml: 32 4-bit values and one fp16 scale
        _ggml("q4_0", 4, (16, 32)),
        # ggml: 32 4-bit values, one fp16 scale and one fp16 minimum
        _ggml("q4_1", 4, (16, 32), (16, 32)),
        # ggml: 256-element super-block of 8 sub-blocks, a 6-bit scale and a
        # 6-bit minimum per sub-block, fp16 super-scale and super-minimum
        _ggml("q4_k", 4, (12, 32), (32, 256)),
        # ggml: 256-element super-block, 4-bit non-linear codes, a 6-bit scale
        # per 32 and one fp16 super-scale
        _ggml("iq4_xs", 4, (6, 32), (16, 256)),
        # OCP Microscaling: FP4 E2M1 elements, one E8M0 scale per 32
        NumberFormat("mxfp4", 4, (SideData(8, 32),), source="OCP MX v1.0"),
        # NVFP4: FP4 E2M1 elements, one FP8 E4M3 scale per 16
        NumberFormat("nvfp4", 4, (SideData(8, 16),), source="NVFP4"),
        # grouped INT4 as stored by common AWQ/GPTQ checkpoints: fp16 scale
        # and 4-bit zero point per 128
        grouped_format("int4-g128", 4, 128, 16, 4),
    )
}

#: KV-cache storage formats by name.
KV_FORMATS: dict[str, NumberFormat] = {
    f.name: f
    for f in (
        NumberFormat("bf16", 16),
        NumberFormat("fp16", 16),
        NumberFormat("fp8-e4m3", 8, source="per-tensor scale"),
        NumberFormat("fp8-e5m2", 8, source="per-tensor scale"),
        # INT8 with one fp16 scale per 128 elements (for example one per
        # token and head at head size 128)
        grouped_format("int8-g128", 8, 128, 16),
    )
}


def weight_format(name: str) -> NumberFormat:
    """Look up a weight format by name; unknown names raise ``KeyError``."""
    try:
        return WEIGHT_FORMATS[name]
    except KeyError:
        raise KeyError(f"unknown weight format {name!r}; known: {sorted(WEIGHT_FORMATS)}") from None


def kv_format(name: str) -> NumberFormat:
    """Look up a KV-cache format by name; unknown names raise ``KeyError``."""
    try:
        return KV_FORMATS[name]
    except KeyError:
        raise KeyError(f"unknown KV format {name!r}; known: {sorted(KV_FORMATS)}") from None
