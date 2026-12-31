"""The declared placement that a vLLM configuration implies.

``--tensor-parallel-size``, ``--pipeline-parallel-size`` and the other parallel
flags already say which global ranks exist and how they are grouped. This
module turns the ``VllmConfig`` of an engine into the declared manifest of
:func:`simllm.placement.declared_manifest`, so a caller no longer repeats the
sizes by hand. The one thing the flags do not say is how many GPUs a node
holds: vLLM refuses ``--nnodes`` above one for a custom executor class, so that
number comes from the adapter's own configuration.

vLLM gives every data-parallel engine of a dense model a configuration with one
replica, because those engines never talk to each other. The placement of such
an engine therefore covers that engine alone. The engines of a mixture-of-experts
model share an expert group, keep their replica count, and get the placement of
the whole deployment.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from simllm.adapters.vllm.executor import (
    ModelDims,
    _num_redundant_experts,
    _parallel_size,
    expert_group_ranks,
    model_dims_from_vllm_config,
    routed_layers_of_the_model,
)
from simllm.placement import (
    DeclaredExpertLayout,
    DeclaredExpertMapExceptions,
    PlacementManifest,
    declared_manifest,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from simllm.core import StepSink


@dataclass(frozen=True)
class ExecutorPlacement:
    """Where one executor sits, and the geometry its ranks run.

    ``manifest`` covers every rank of the deployment. ``rank`` is the global
    rank of the executor's first worker, ``tp_ranks`` its tensor-parallel group
    and ``ep_ranks`` its expert-parallel group, ``None`` for a dense model.
    With several pipeline stages, ``rank`` and ``tp_ranks`` are those of the
    first stage and ``dims`` is the geometry of a rank in it.
    """

    manifest: PlacementManifest
    dims: ModelDims
    rank: int
    tp_ranks: tuple[int, ...]
    ep_ranks: tuple[int, ...] | None


def declared_manifest_from_vllm_config(
    vllm_config: VllmConfig,
    *,
    gpus_per_node: int = 8,
) -> PlacementManifest:
    """The declared manifest for the parallel sizes of ``vllm_config``.

    Equal to calling :func:`~simllm.placement.declared_manifest` with the same
    sizes. A mixture-of-experts model adds its expert layout, which the builder
    may refuse for the reasons it documents.
    """

    parallel_config = vllm_config.parallel_config
    context_parallel = _parallel_size(parallel_config, "prefill_context_parallel_size")
    return declared_manifest(
        tp=_parallel_size(parallel_config, "tensor_parallel_size"),
        pp=_parallel_size(parallel_config, "pipeline_parallel_size"),
        dp=_parallel_size(parallel_config, "data_parallel_size"),
        pcp=context_parallel if context_parallel > 1 else None,
        gpus_per_node=gpus_per_node,
        experts=_declared_expert_layout(vllm_config, context_parallel),
    )


def executor_placement(
    vllm_config: VllmConfig,
    *,
    gpus_per_node: int = 8,
) -> ExecutorPlacement:
    """The placement of the engine that owns ``vllm_config``."""

    parallel_config = vllm_config.parallel_config
    manifest = declared_manifest_from_vllm_config(vllm_config, gpus_per_node=gpus_per_node)
    replicas = _parallel_size(parallel_config, "data_parallel_size")
    replica = int(getattr(parallel_config, "data_parallel_rank", 0) or 0)
    if not 0 <= replica < replicas:
        raise ValueError(f"data_parallel_rank {replica} is outside {replicas} replicas")
    rank = replica * (len(manifest.ranks) // replicas)
    return ExecutorPlacement(
        manifest=manifest,
        dims=model_dims_from_vllm_config(vllm_config),
        rank=rank,
        tp_ranks=tuple(manifest.group_ranks(rank, "tp")),
        ep_ranks=expert_group_ranks(vllm_config),
    )


def _declared_expert_layout(
    vllm_config: VllmConfig, context_parallel: int
) -> DeclaredExpertLayout | None:
    moe_layers = routed_layers_of_the_model(vllm_config)
    if not moe_layers:
        return None
    model_config, parallel_config = vllm_config.model_config, vllm_config.parallel_config
    strategy = str(getattr(parallel_config, "expert_placement_strategy", None) or "linear")
    groups = getattr(model_config.hf_text_config, "n_group", None) or 1
    if strategy == "round_robin" and groups > 1:
        raise NotImplementedError(
            f"vLLM keeps a round-robin map for a model with {groups} groups of experts "
            "under some expert backends, and this adapter does not declare it; tracked by "
            "VLLM-57"
        )
    redundant = _num_redundant_experts(parallel_config)
    return DeclaredExpertLayout(
        num_layers=int(model_config.get_total_num_hidden_layers()),
        moe_layers=moe_layers,
        num_experts=model_dims_from_vllm_config(vllm_config).num_experts - redundant,
        placement_strategy=strategy,
        expert_parallel=bool(getattr(parallel_config, "enable_expert_parallel", False)),
        exceptions=DeclaredExpertMapExceptions(
            # With one group of experts the framework replaces a round-robin map
            # by the linear one.
            single_expert_group=True,
            eplb=bool(getattr(parallel_config, "enable_eplb", False)),
        ),
        num_redundant_experts=redundant or None,
        pcp_size=context_parallel,
    )


class StepSinkFromPlacement:
    """A step sink that is built once the engine's placement is known.

    A sink that prices the network needs the ranks, the per-rank geometry and
    the manifest, and all three follow from the flags of an engine that does
    not exist yet when the sink is configured. ``build`` receives the
    :class:`ExecutorPlacement` and returns the sink::

        configure(step_sink=StepSinkFromPlacement(lambda placement: HtsimStepSink(
            HtsimStepSinkConfig(
                dims=placement.dims,
                tp_ranks=placement.tp_ranks,
                placement_manifest=placement.manifest,
                ...,
            ))))

    Every executor calls ``build`` for itself, so two engines never share a
    sink by accident.
    """

    def __init__(self, build: Callable[[ExecutorPlacement], StepSink]) -> None:
        if not callable(build):
            raise TypeError("build must be a callable that takes an ExecutorPlacement")
        self._build = build

    def resolve(self, placement: ExecutorPlacement) -> StepSink:
        """Build the sink for ``placement``."""

        sink = self._build(placement)
        if not callable(sink):
            raise TypeError(
                "the builder of a StepSinkFromPlacement must return a step sink, "
                f"got {type(sink).__name__}"
            )
        return sink

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(
            "this StepSinkFromPlacement has no sink yet: only SimExecutor builds "
            "it, from the configuration of its engine"
        )
