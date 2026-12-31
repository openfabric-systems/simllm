"""Model geometry with dense and routed layers, and with shared experts.

:class:`~simllm.compute.transformer.ModelDims` describes a stack whose layers
are all dense or all routed, and its routed layers have nothing but routed
experts. Many released mixtures are different: their first layers are dense, or
every routed layer also has a shared expert that all tokens pass.
:class:`MixedModelDims` adds these two facts. The step kernels, the exact work
and the providers price it like any other geometry, because they only ask for
the MLP parameters of the whole stack.

It is a class of its own because the frozen ``decode_hbm_crossover_v1`` study
pins the source of the plain one.

The functions take both classes. They are the one place that knows which layers
are routed, and how the work of a step is divided over layers that differ.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
from fractions import Fraction
from itertools import accumulate, pairwise

from simllm.compute.provider import GpuSpec, KernelSpec
from simllm.compute.transformer import ModelDims


@dataclass(frozen=True, kw_only=True)
class MixedModelDims(ModelDims):
    """Per-rank geometry with a schedule of routed layers and a shared expert.

    ``moe_layers`` names the routed layers in ascending order, counted from the
    first layer of this rank. It has no default, so nobody gets a schedule
    without asking for one. A pipeline stage of a mixture may hold none. The
    other layers are dense, with ``intermediate_size``.

    ``shared_expert_intermediate_size`` is the width of what every token passes
    in a routed layer beside its ``top_k`` experts, already tensor-parallel
    sharded. Several shared experts count as one with their summed width. Each
    rank holds it, also under expert parallelism.
    """

    moe_layers: tuple[int, ...]
    shared_expert_intermediate_size: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        layers = tuple(self.moe_layers)
        object.__setattr__(self, "moe_layers", layers)
        if any(type(layer) is not int for layer in layers):
            raise TypeError("moe_layers must hold integers")
        if any(not 0 <= layer < self.num_layers for layer in layers):
            raise ValueError(
                f"moe_layers {layers} names a layer outside of the {self.num_layers} of the model"
            )
        if any(left >= right for left, right in pairwise(layers)):
            raise ValueError(f"moe_layers {layers} must ascend and name every layer once")
        shared = self.shared_expert_intermediate_size
        if type(shared) is not int or shared < 0:
            raise ValueError("shared_expert_intermediate_size must be a nonnegative integer")
        if self.num_experts <= 0 and (layers or shared):
            raise ValueError(
                "moe_layers and shared_expert_intermediate_size need a model with experts "
                "(num_experts > 0)"
            )

    def layer_mlp_params(self, experts: int) -> tuple[int, int]:
        """The MLP parameters of a dense layer and of a routed one.

        ``experts`` says how many routed experts of a layer count.
        """

        expert_width = self.moe_intermediate_size or 0
        routed_width = experts * expert_width + self.shared_expert_intermediate_size
        return (
            3 * self.hidden_size * self.intermediate_size,
            3 * self.hidden_size * routed_width,
        )

    def _mlp_params(self, experts: int) -> int:
        dense, routed = self.layer_mlp_params(experts)
        count = len(self.moe_layers)
        return dense * (self.num_layers - count) + routed * count

    @property
    def mlp_active_params(self) -> int:
        """MLP parameters that each new token multiplies against, all layers."""

        return self._mlp_params(self.top_k)

    @property
    def mlp_resident_params(self) -> int:
        """MLP parameters stored (and streamed per step) on this rank."""

        return self._mlp_params(self.resident_experts)


def with_routed_layers(
    dims: ModelDims, moe_layers: Sequence[int], *, shared_expert_intermediate_size: int = 0
) -> ModelDims:
    """``dims`` with this schedule and shared expert, or as they are if they need neither.

    A reader builds the plain geometry first. A stack in which every layer is routed and
    nothing is shared stays plain, so what is priced and rendered for it does not change.
    """

    layers = tuple(moe_layers)
    if layers == tuple(range(dims.num_layers)) and shared_expert_intermediate_size == 0:
        return dims
    return MixedModelDims(
        **{field.name: getattr(dims, field.name) for field in fields(ModelDims)},
        moe_layers=layers,
        shared_expert_intermediate_size=shared_expert_intermediate_size,
    )


def routed_layers(dims: ModelDims) -> tuple[int, ...]:
    """The layers whose MLP is a routed mixture, in ascending order."""

    if isinstance(dims, MixedModelDims):
        return dims.moe_layers
    return tuple(range(dims.num_layers)) if dims.num_experts > 0 else ()


def shared_expert_width(dims: ModelDims) -> int:
    """The width of the shared expert of a routed layer, 0 without one."""

    return dims.shared_expert_intermediate_size if isinstance(dims, MixedModelDims) else 0


def layers_are_alike(dims: ModelDims) -> bool:
    """Whether the layers are all dense or all routed."""

    return len(routed_layers(dims)) in (0, dims.num_layers)


def reads_as_plain(dims: ModelDims) -> bool:
    """Whether the fields of ``ModelDims`` alone describe all layers.

    Code that reads only those fields takes every layer as routed as soon as
    there are experts, and knows no shared one. It must refuse other dims.
    """

    routed = dims.num_layers if dims.num_experts > 0 else 0
    return len(routed_layers(dims)) == routed and not shared_expert_width(dims)


def layer_work(dims: ModelDims, kernel: KernelSpec) -> tuple[tuple[int, int], ...]:
    """The whole FLOPs and bytes of every layer of a step, which add up to its kernel.

    Layers that are alike get equal shares, and the first ones one more if the
    total does not divide. Otherwise a layer gets the MLP work of its own kind.
    The LM head counts as work of all layers.
    """

    totals = int(kernel.flops), int(kernel.bytes_moved)
    if layers_are_alike(dims):
        parts = [
            [total // dims.num_layers + (layer < total % dims.num_layers) for total in totals]
            for layer in range(dims.num_layers)
        ]
        return tuple((flops, moved) for flops, moved in parts)
    flops, moved = (
        _apportion(total, _layer_weights(dims, kernel, roof, head_in_last_layer=False))
        for total, roof in zip(totals, ("flops", "bytes_moved"), strict=True)
    )
    return tuple(zip(flops, moved, strict=True))


def layer_durations_ps(
    dims: ModelDims,
    kernel: KernelSpec,
    gpu: GpuSpec,
    *,
    bound: str,
    duration_ps: int,
    head_in_last_layer: bool,
) -> tuple[int, ...]:
    """Divide the duration of a step over layers that differ.

    A provider prices the step as one kernel and does not see its layers. So
    they share its time by their work on the roof that set it. ``bound`` is the
    provider's name of that roof. A name that says neither ``compute`` nor
    ``memory``, such as that of a measured table, selects the longer roof of
    ``gpu``. The LM head belongs to the last layer or counts as work of all.
    """

    if bound not in ("compute", "memory"):
        compute = Fraction(kernel.flops) / Fraction(gpu.peak_flops)
        memory = Fraction(kernel.bytes_moved) / Fraction(gpu.mem_bandwidth)
        bound = "compute" if compute >= memory else "memory"
    roof = "flops" if bound == "compute" else "bytes_moved"
    weights = _layer_weights(dims, kernel, roof, head_in_last_layer=head_in_last_layer)
    return _apportion(duration_ps, weights)


def _layer_weights(
    dims: ModelDims, kernel: KernelSpec, roof: str, *, head_in_last_layer: bool
) -> list[Fraction]:
    """The exact work of every layer on one roof."""

    assert isinstance(dims, MixedModelDims)
    work = {family.name: Fraction(getattr(family, roof)) for family in kernel.family_kernels}
    mlp = work.pop("mlp_gemm")
    head = work.pop("lm_head") if head_in_last_layer else Fraction(0)
    alike = sum(work.values(), Fraction(0)) / dims.num_layers
    experts = dims.top_k if roof == "flops" else dims.resident_experts
    dense, routed = dims.layer_mlp_params(experts)
    per_parameter = mlp / (dims.mlp_active_params if roof == "flops" else dims.mlp_resident_params)
    kinds = [alike + dense * per_parameter] * dims.num_layers
    for layer in dims.moe_layers:
        kinds[layer] = alike + routed * per_parameter
    kinds[-1] += head
    return kinds


def _apportion(total: int, weights: Sequence[Fraction]) -> tuple[int, ...]:
    """Divide ``total`` by weight into whole parts that add up to it."""

    whole = sum(weights)
    ends = [int(total * done / whole) for done in accumulate(weights)]
    return tuple(end - start for start, end in pairwise((0, *ends)))
