"""Declared placement manifests: what-if placements computed from a layout.

A declared manifest describes a deployment that does not exist yet, so its
group memberships are necessarily computed from the parallel layout rather
than exported from live process groups. This is the one place where that is
correct, and it is worth stating the distinction precisely because the
extraction rule (see :mod:`simllm.placement.manifest`) forbids exactly this
computation for live runs:

- **Extracted** manifests (live runs) must export the *actual*
  ``GroupCoordinator.ranks`` lists, never recompute them from the rank
  formula: external DP, elastic scaling or framework changes silently break
  derived layouts, and the manifest exists to record what really happened.
- **Declared** manifests (this module) have no live deployment to ask; the
  layout formula *is* the specification of the what-if placement being
  simulated. ``source="declared"`` marks the provenance so a consumer can
  always tell which kind it holds.

The layout is the standard DP x PP x TP nesting (TP innermost, matching
vLLM's default group construction)::

    global_rank = (dp_index * PP + pp_index) * TP + tp_index

so a TP group is a block of consecutive ranks, PP peers stride by TP, and
DP peers stride by PP * TP. Ranks fill nodes in global-rank order,
``gpus_per_node`` at a time.

**Declared expert parallelism.** :class:`DeclaredExpertLayout` is the optional
mixture-of-experts (MoE) half of the same what-if statement: which pipeline
stage owns which hidden layers, and which global expert ids of each MoE layer
live on which rank. The rules below are read from the pinned vLLM 0.27.1
package, so a declared manifest and a manifest extracted from that release
describe the same deployment. File names are given relative to the installed
``vllm`` package.

- Rank tensor. ``distributed/parallel_state.py``
  (``initialize_model_parallel``) shapes ``arange(world)`` as
  ``(external DP, DP, PP, PCP, TP)``, so the global rank is
  ``(dp * PP + pp) * TP + tp``. Prefill context parallelism (PCP) is one
  throughout this module, which is why it does not appear in the formula.
- Expert-parallel (EP) group. That same function transposes the DP and PP
  axes and flattens ``DP * PCP * TP``, so for every pipeline index the EP
  group holds the ``DP * TP`` ranks of that stage, ordered data-parallel
  major and tensor-parallel minor, and a member's index inside the group is
  ``dp * TP + tp``. vLLM creates this group for MoE models only, which is why
  the manifest gains it only when an expert layout is declared.
- EP size. With expert parallelism in use the fused MoE layer
  (``model_executor/layers/fused_moe/config.py``) flattens the tensor group
  across data parallel, so ``ep_size = DP * TP`` and the experts are not
  tensor sharded at all.
- Expert map. ``model_executor/layers/fused_moe/expert_map_manager.py``
  (``determine_expert_map``) builds the per-rank expert map from the
  placement strategy. With ``base = num_experts // ep_size`` and
  ``remainder = num_experts % ep_size``, EP rank ``r`` owns ``base + 1``
  experts when ``r < remainder`` and ``base`` otherwise. ``linear`` gives it
  the contiguous block starting at ``r * base + min(r, remainder)``, and
  ``round_robin`` gives it every ``ep_size``-th expert from ``r`` upward,
  ``range(r, num_experts, ep_size)``, which yields the same counts.
  Under ``round_robin`` that ``torch.arange`` raises for an EP rank above
  the expert count, so a layout with ``num_experts < ep_size - 1`` is
  refused; a rank at the expert count owns nothing, as ranks beyond the
  remainder do under ``linear``.
- Pipeline partition. ``distributed/utils.py`` (``get_pp_indices``) splits
  ``L`` hidden layers into ``base = L // PP`` layers per stage and hands the
  ``L mod PP`` remainder to the stages indexed ``-2, -3, ...`` in that order,
  so the last stage never gains a layer and the first gains one only when the
  remainder exceeds ``PP - 2``. Stage ``p`` then owns
  ``[sum(partitions[:p]), sum(partitions[:p + 1]))``. The environment override
  ``VLLM_PP_LAYER_PARTITION`` is deliberately not modeled: a declared layout
  states its own partition through ``num_layers`` and ``pp``.

The ``round_robin`` strategy is the caller's declaration, and
:class:`DeclaredExpertMapExceptions` is how a layout says that the framework
would overrule it. vLLM resolves the strategy in two steps, both in
``model_executor/layers/fused_moe/expert_map_manager.py``:

- ``determine_expert_placement_strategy`` runs only when
  ``moe_parallel_config.use_ep``. It returns ``linear`` when
  ``round_robin_supported`` is false, that is when
  ``num_expert_group is None or num_expert_group <= 1``, or
  ``num_redundant_experts != 0``, or ``enable_eplb``; and it returns ``linear``
  again when ``use_all2all_kernels and not needs_round_robin_routing_tables``.
  In ``config.py`` those two are
  ``use_ep and (dp_size > 1 or pcp_size > 1 or is_sequence_parallel)`` and
  ``use_deepep_ll_kernels or use_nixl_ep_kernels``, so the second fallback
  fires whenever an all-to-all path runs on a backend that is neither
  ``deepep_low_latency`` nor ``nixl_ep``.
- ``ExpertMapManager._determine_placement_strategy`` then runs
  unconditionally and returns ``linear`` when ``ep_size == 1``, which is the
  branch the expert-parallel-disabled layout below shares.

Note that the first condition tests ``num_expert_group is not None and
num_expert_group > 1``, so a model that never sets the field at all, which is
every model outside the grouped-topk family, also falls back.

**Declared expert parallelism off.** ``expert_parallel=False`` states the MoE
deployment vLLM runs when the launcher does not ask for expert parallelism.
``distributed/parallel_state.py`` (``initialize_model_parallel``) still
creates the ``ep`` group, under the single condition
``config.model_config is None or config.model_config.is_moe``, in which the
``enable_expert_parallel`` flag does not appear, so the group and every
member's index in it are exactly what they are with expert parallelism on.
``model_executor/layers/fused_moe/config.py``
(``FusedMoEParallelConfig.make``) then computes
``use_ep = dp_size_ * pcp_size_ * tp_size_ > 1 and enable_expert_parallel``
and, in its ``not use_ep`` branch, keeps the flattened ``tp_size`` and
``tp_rank`` of ``flatten_tp_across_dp_and_pcp`` while setting ``ep_size=1``.
``FusedMoEConfig.__post_init__`` shards ``intermediate_size`` by that
flattened ``DP * TP`` width, and ``determine_expert_map`` returns
``(global_num_experts, None, None)`` at ``ep_size == 1``, so every rank of the
stage holds every expert of every MoE layer it owns. The declared manifest
records that ownership; the tensor shard of each expert is not represented,
because the manifest schema states which global expert ids live on a rank, not
which slice of an expert's weights lives there.

Because ``use_ep`` also tests the flattened width, expert parallelism is off
whenever ``DP * TP`` is one whatever the launcher asks, which is why the two
settings of ``expert_parallel`` build identical manifests at ``ep_size == 1``.

Omitting ``experts`` is the explicit off path. It adds no group, no layer
range and no expert ownership, and every manifest built without it is byte
identical to the pre-expert output. Omitting ``expert_parallel`` and
``exceptions`` is the explicit off path of the two selections above, and a
manifest built without naming them is byte identical to the pre-selection
output.

**Declared SGLang layout.** :func:`declared_sglang_manifest` is the second
declared builder. It answers the same what-if question for a deployment that
runs SGLang instead of vLLM, and it is a separate entry point rather than an
option because the two frameworks disagree about the rank space itself. The
rules below are read from the installed SGLang package at the pinned commit
``bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3``, whose distribution reports
``0.5.6.post3.dev9406+gbfeae4e79``. File names are given relative to the
installed ``sglang/srt`` package. Attention data parallelism, attention and
decode context parallelism, and the elastic expert-parallel joiner offset are
one or zero throughout.

- Rank formula. ``distributed/bootstrap.py`` computes
  ``world_size = tp_size * pp_size`` and ``rank = tp_size * pp_rank + tp_rank``,
  and ``distributed/parallel_state.py`` (``initialize_model_parallel``) refuses
  any other world size. A tensor group is a contiguous block of ``tp`` ranks
  and a pipeline group strides by ``tp``. There is no data-parallel axis in the
  rank space: ``layers/dp_attention.py`` places attention data parallelism
  inside the tensor group, and ``managers/data_parallel_controller.py`` launches
  router-style replicas as separate worlds with their own GPU offset. The
  declared manifest describes one replica, so every rank carries a singleton
  ``dp`` membership.
- MoE sizes. ``initialize_model_parallel`` sets ``moe_ep_size`` from
  ``--ep-size``, ``moe_dp_size`` from ``--moe-dp-size``, and
  ``moe_tp_size = tp // moe_ep_size // moe_dp_size``. ``server_args.py``
  asserts, only when ``moe_dp_size > 1``, that ``tp % moe_dp_size == 0``,
  ``ep_size * moe_dp_size <= tp``, ``pp == 1``, and, when also ``ep_size > 1``,
  ``ep_size * moe_dp_size == tp``. The general divisibility of ``tp`` by
  ``ep_size * moe_dp_size`` is asserted by the framework only for quantized
  models; the declared builder refuses it for every layout, because the group
  formulas cover the tensor group exactly once only when it holds.
- EP group. For the tensor group with base ``b = pp_rank * tp``, each
  ``moe_dp_idx`` and each ``moe_tp_idx``, the group is
  ``range(s, s + ep * moe_tp, moe_tp)`` with
  ``s = b + moe_dp_idx * ep * moe_tp + moe_tp_idx``. A rank's index inside it
  is ``tp_rank % (tp // moe_dp) // moe_tp``, the formula the scheduler launcher
  prints. At ``ep_size == tp`` the group is the tensor group itself.
- MoE tensor group. For each combined ``ep_dp_idx`` in ``range(ep * moe_dp)``,
  the contiguous block ``range(b + ep_dp_idx * moe_tp, b + (ep_dp_idx + 1) *
  moe_tp)``; a rank's index inside it is ``tp_rank % moe_tp``.
- MoE data-parallel group. For each ``idx`` in ``range(moe_tp * ep)``, the
  strided set ``range(b + idx, b + tp + idx, moe_tp * ep)``; a rank's index
  inside it is ``tp_rank // (tp // moe_dp)``.
- Expert map. With the default ``--init-expert-location trivial``,
  ``eplb/expert_location.py`` maps physical expert ``i`` to logical expert
  ``i`` and asserts ``num_experts % ep_size == 0``, and
  ``layers/moe/fused_moe_triton/layer.py`` gives EP rank ``r`` the contiguous
  experts ``[r * L, (r + 1) * L)`` with ``L = num_experts // ep_size``. There
  is no round-robin placement, so the SGLang builder refuses that strategy and
  refuses an expert count the EP size does not divide. Under ``moe_tp > 1``
  every rank of one MoE tensor group owns the same expert ids and holds one
  shard of each; the shard is not represented, which is the gap PLACE-7
  already records for vLLM.
- Pipeline partition. ``distributed/utils.py`` (``get_pp_indices``) gives every
  stage ``base = L // PP`` layers and one extra layer to each of the *last*
  ``L mod PP`` stages, where vLLM hands the remainder to the stages indexed
  ``-2, -3, ...``. This is why a 61-layer model on four stages is partitioned
  differently by the two frameworks. The environment override
  ``SGLANG_PP_LAYER_PARTITION`` is deliberately not modeled, for the same
  reason its vLLM counterpart is not.
- GPU and node placement. ``managers/data_parallel_controller.py`` hosts
  ``pp // nnodes`` pipeline stages per node when ``nnodes <= pp``, and
  otherwise spreads one stage over ``nnodes // pp`` nodes carrying
  ``tp // (nnodes // pp)`` tensor ranks each. In both cases ranks fill nodes in
  global-rank order, ``world // nnodes`` at a time, so the declared builder
  uses that fill and refuses a node count that neither divides nor is divided
  by ``pp``, or that leaves ``tp`` indivisible by ``nnodes // pp``; the second
  refusal is implied by the first together with world divisibility, so it
  needs no branch of its own.
- GPU numbering. That same launcher numbers a rank's GPU
  ``base_gpu_id + (pp_rank % pp_per_node) * tp_per_node +
  (tp_rank % tp_per_node) * gpu_id_step``, where the base term is the
  ``--base-gpu-id`` option plus the replica's own offset. The declared builder
  states the default deployment of one replica, ``--base-gpu-id 0`` and
  ``--gpu-id-step 1``, so the emitted ``local_rank`` equals the launcher's
  ``gpu_id`` only under those defaults. A deployment that offsets or strides
  its GPU ids is PLACE-14.

The group inventory is gated on the declared expert layout. SGLang's
``initialize_model_parallel`` creates the expert-parallel and both MoE side
groups for every world, MoE model or not, while this builder emits ``ep``,
``moe_tp`` and ``moe_dp`` only when ``experts`` is given. That keeps the
expert-free manifest to the memberships a consumer can act on, and it is a
declared-manifest convention rather than a claim about the framework's process
groups. The singleton ``dp`` membership is the same kind of convention: SGLang
builds no data-parallel group over these ranks, so the entry records that this
manifest describes one replica, in the schema's own vocabulary.

The two builders never share an output. :func:`declared_manifest` keeps its
vLLM rank space, its ``ep`` group and its partition exactly as they are, and
:func:`declared_sglang_manifest` writes ``framework="sglang"`` on everything it
emits, so a consumer can always tell which layout rules it is holding.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from simllm.placement.manifest import (
    ExpertTensorShard,
    GroupMembership,
    PlacementManifest,
    RankPlacement,
)

#: Expert placement strategies the pinned vLLM fused MoE layer implements.
DECLARED_EXPERT_PLACEMENT_STRATEGIES = ("linear", "round_robin")

#: All-to-all backends declared by the pinned vLLM 0.27.1 ParallelConfig.
DECLARED_VLLM_ALL2ALL_BACKENDS = (
    "naive",
    "pplx",
    "deepep_high_throughput",
    "deepep_low_latency",
    "deepep_v2",
    "mori_high_throughput",
    "mori_low_latency",
    "nixl_ep",
    "allgather_reducescatter",
    "flashinfer_all2allv",
    "flashinfer_nvlink_two_sided",
    "flashinfer_nvlink_one_sided",
)

#: Backends that supply round-robin routing tables in vLLM FusedMoEParallelConfig.
DECLARED_VLLM_ROUND_ROBIN_ALL2ALL_BACKENDS = (
    "deepep_low_latency",
    "nixl_ep",
)


def _plain_bool(name: str, value: object) -> bool:
    """Return ``value`` as a plain boolean, refusing an integer spelling.

    The layout already refuses ``True`` where a width belongs; this is the
    mirror of that rule. A selection spelled ``1`` is a caller mistake, never
    an enabled flag, because a reader cannot tell it from a count.
    """

    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


def _positive_int(name: str, value: object, *, minimum: int) -> int:
    """Return ``value`` as a plain integer at or above ``minimum``."""

    # Booleans are integers in Python; a layout field spelled True is a
    # caller mistake, never a width of one.
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class DeclaredExpertMapExceptions:
    """The framework-side and model-side rules a declared layout opts into.

    Each field mirrors one condition of the pinned vLLM 0.27.1 source, named
    for the condition rather than for its effect, so a reader can check the
    declaration against the framework instead of against this module.

    The first four are the conditions under which vLLM overrules a declared
    ``round_robin`` map and runs ``linear`` instead:

    - ``single_expert_group`` is ``num_expert_group is None or
      num_expert_group <= 1``. The unset case is included deliberately: the
      source tests ``num_expert_group is not None and num_expert_group > 1``,
      so a model that never sets the field falls back too.
    - ``redundant_experts`` is ``num_redundant_experts != 0``. The layout does
      not represent the extra physical expert copies themselves, only the
      condition; ``layer.py`` permits them under EPLB alone, asserting
      ``num_redundant_experts == 0`` in the ``else`` arm of its ``enable_eplb``
      branch. This module still accepts ``redundant_experts=True`` with
      ``eplb=False``, because each field states one resolver condition and
      ``determine_expert_placement_strategy`` really does test them
      independently. Such a layout describes a map resolution for a
      configuration vLLM refuses to boot, and it is accepted rather than
      refused so that the declared conditions stay a faithful transcript of
      the resolver instead of a second, different rule.
    - ``eplb`` is ``enable_eplb``. It additionally emits the ``eplb`` process
      group and brings the framework's divisibility refusal into scope.
    - ``all2all_without_round_robin`` is
      ``use_all2all_kernels and not needs_round_robin_routing_tables``, folded
      into one boolean because a declared layout states no sequence-parallel
      or prefill-context-parallel width and no all-to-all backend name.

    The last two are model-scoped. Neither is the rule the registry entry
    originally claimed, which was a model that refuses an expert count its
    expert-parallel size does not divide; no model implementation does that.

    - ``model_refuses_tp_above_experts`` is the refusal sixteen sparse-MoE
      blocks under ``model_executor/models`` really raise, among them
      ``qwen3_moe.py``, ``mimo_v2.py``, ``laguna.py``, ``cohere2_moe.py`` and
      ``minimax_m2.py``: ``ValueError`` when ``tp_size > num_experts``, where
      ``tp_size`` is ``get_tensor_model_parallel_world_size()``, the declared
      tensor width rather than the expert-parallel size.
    - ``model_uniform_expert_blocks`` is the silent assumption the
      ``MixtureOfExperts`` bookkeeping of ``deepseek_v2.py``, ``mixtral.py``,
      ``qwen3_moe.py`` and ``transformers/moe.py`` carries,
      ``n_local_physical_experts = n_physical_experts // ep_size`` with
      ``physical_expert_start = ep_rank * n_local_physical_experts``. Nothing
      raises there: with a remainder the model silently disagrees with
      ``determine_expert_map``, which hands ``base + 1`` experts to the ranks
      below it. The declared layout refuses the remainder instead of recording
      ownership such a model would not honor.

    The two remainder refusals are deliberately asymmetric about
    ``expert_parallel``, and the asymmetry follows the source rather than
    taste. ``eplb``'s refusal lives in
    ``model_executor/layers/fused_moe/layer.py`` behind ``if use_ep and ...``,
    so it cannot fire with expert parallelism off, and neither does this
    module's. ``model_uniform_expert_blocks`` is not guarded, because the
    ``MixtureOfExperts`` bookkeeping does not read
    ``moe_parallel_config.ep_size`` at all: it reads the EP process group,
    ``self.ep_size = self.ep_group.size()`` in ``mixtral.py`` and
    ``deepseek_v2.py``. That group is created for every MoE model whatever the
    launcher asks, which is exactly the fact ``expert_parallel=False``
    exists to state, so it keeps its ``DP * TP`` size and the model's uniform
    block arithmetic runs on that size with expert parallelism off as well.
    """

    single_expert_group: bool = False
    redundant_experts: bool = False
    eplb: bool = False
    all2all_without_round_robin: bool = False
    model_uniform_expert_blocks: bool = False
    model_refuses_tp_above_experts: bool = False

    def __post_init__(self) -> None:
        for name in (
            "single_expert_group",
            "redundant_experts",
            "eplb",
            "all2all_without_round_robin",
            "model_uniform_expert_blocks",
            "model_refuses_tp_above_experts",
        ):
            _plain_bool(name, getattr(self, name))

    @property
    def forces_linear(self) -> bool:
        """Return whether any framework condition overrules ``round_robin``.

        The two model-scoped fields are deliberately absent: they add
        refusals, they do not resolve a strategy.
        """

        return (
            self.single_expert_group
            or self.redundant_experts
            or self.eplb
            or self.all2all_without_round_robin
        )


@dataclass(frozen=True)
class DeclaredExpertLayout:
    """The declared MoE half of a what-if placement.

    ``num_layers`` is the hidden-layer count the pipeline partition splits.
    ``moe_layers`` are the ascending layer indices carrying a routed MoE
    block; they are stored as a tuple so the layout stays hashable and
    cannot be mutated after validation. ``num_experts`` is the global expert
    count of one MoE layer, before any expert-parallel split.
    ``placement_strategy`` selects the pinned expert map, and
    ``placement_epoch`` is the expert-placement epoch stamped on every rank,
    so a consumer can join routed traffic to the placement it was routed
    under.

    ``expert_parallel`` is the launcher's ``enable_expert_parallel``. With it
    false every rank of a stage owns every expert of that stage's MoE layers
    and the ``ep`` group is unchanged, which is the deployment described in
    the module docstring. ``exceptions`` is the optional
    :class:`DeclaredExpertMapExceptions`; absent, the declared strategy stands
    exactly as before.

    Both default to the accepted behavior, so a layout written before they
    existed keeps its meaning and its bytes.

    Field-local rules are checked here. The one rule that depends on the
    surrounding parallel layout, ``num_layers >= pp``, is checked by
    :func:`declared_manifest`.
    """

    num_layers: int
    moe_layers: tuple[int, ...]
    num_experts: int
    placement_strategy: str = "linear"
    placement_epoch: int = 0
    expert_parallel: bool = True
    exceptions: DeclaredExpertMapExceptions | None = None
    record_expert_tensor_shard: bool = False
    expert_intermediate_size: int | None = None
    num_redundant_experts: int | None = None
    physical_to_logical_map: (
        Sequence[int]
        | Mapping[int, Sequence[int]]
        | tuple[tuple[int, tuple[int, ...]], ...]
        | None
    ) = None
    num_fused_shared_experts: int = 0
    sp_size: int = 1
    pcp_size: int = 1
    all2all_backend: str | None = None

    def __post_init__(self) -> None:
        _positive_int("num_layers", self.num_layers, minimum=1)
        _positive_int("num_experts", self.num_experts, minimum=1)
        _plain_bool("expert_parallel", self.expert_parallel)
        _plain_bool("record_expert_tensor_shard", self.record_expert_tensor_shard)
        if self.exceptions is not None and not isinstance(
            self.exceptions, DeclaredExpertMapExceptions
        ):
            raise ValueError(
                "exceptions must be a DeclaredExpertMapExceptions or None, "
                f"got {self.exceptions!r}"
            )
        if self.expert_intermediate_size is not None:
            _positive_int(
                "expert_intermediate_size",
                self.expert_intermediate_size,
                minimum=1,
            )
        if self.num_redundant_experts is not None:
            _positive_int(
                "num_redundant_experts",
                self.num_redundant_experts,
                minimum=0,
            )
        _positive_int(
            "num_fused_shared_experts",
            self.num_fused_shared_experts,
            minimum=0,
        )
        _positive_int("sp_size", self.sp_size, minimum=1)
        _positive_int("pcp_size", self.pcp_size, minimum=1)
        if (
            self.all2all_backend is not None
            and self.all2all_backend not in DECLARED_VLLM_ALL2ALL_BACKENDS
        ):
            raise ValueError(
                "all2all_backend must be one of "
                f"{DECLARED_VLLM_ALL2ALL_BACKENDS}, got {self.all2all_backend!r}"
            )
        _positive_int("placement_epoch", self.placement_epoch, minimum=0)
        if self.placement_strategy not in DECLARED_EXPERT_PLACEMENT_STRATEGIES:
            raise ValueError(
                "placement_strategy must be one of "
                f"{DECLARED_EXPERT_PLACEMENT_STRATEGIES}, got "
                f"{self.placement_strategy!r}"
            )
        layers = tuple(self.moe_layers)
        if not layers:
            raise ValueError("moe_layers must name at least one layer")
        previous = -1
        for index, layer in enumerate(layers):
            _positive_int(f"moe_layers[{index}]", layer, minimum=0)
            if layer >= self.num_layers:
                raise ValueError(
                    f"moe_layers[{index}] must be < num_layers "
                    f"{self.num_layers}, got {layer}"
                )
            if layer <= previous:
                raise ValueError(
                    "moe_layers must be strictly ascending, got "
                    f"{layer} after {previous}"
                )
            previous = layer
        object.__setattr__(self, "moe_layers", layers)
        if self.physical_to_logical_map is not None:
            expected_slots = self.num_experts + (self.num_redundant_experts or 0)
            object.__setattr__(
                self,
                "physical_to_logical_map",
                _normalize_physical_to_logical_map(
                    self.physical_to_logical_map,
                    moe_layers=layers,
                    num_experts=self.num_experts,
                    expected_slots=expected_slots,
                ),
            )

    @property
    def emits_tensor_shard(self) -> bool:
        """Whether this layout opts into emitting ``expert_tensor_shard``."""

        return (
            self.record_expert_tensor_shard
            or self.expert_intermediate_size is not None
        )

    @property
    def emits_physical_expert_map(self) -> bool:
        """Whether this layout opts into emitting physical-to-logical slots."""

        return (
            self.num_redundant_experts is not None
            or self.physical_to_logical_map is not None
        )

    def resolve_layer_physical_to_logical(
        self, layer: int, total_physical_slots: int
    ) -> tuple[int, ...]:
        """Return the ``physical_slot -> logical_expert`` vector for one layer."""

        base_slots = self.num_experts + (self.num_redundant_experts or 0)
        if self.physical_to_logical_map is None:
            base_row = tuple(
                slot % self.num_experts for slot in range(base_slots)
            )
        elif (
            self.physical_to_logical_map
            and isinstance(self.physical_to_logical_map[0], tuple)
        ):
            by_layer = dict(self.physical_to_logical_map)  # type: ignore[arg-type]
            base_row = by_layer[layer]
        else:
            base_row = tuple(self.physical_to_logical_map)  # type: ignore[arg-type]
        if total_physical_slots < len(base_row):
            raise ValueError(
                f"total_physical_slots {total_physical_slots} is smaller than "
                f"declared physical map width {len(base_row)}"
            )
        if total_physical_slots == len(base_row):
            return base_row
        extra = tuple(
            offset % self.num_experts
            for offset in range(total_physical_slots - len(base_row))
        )
        return base_row + extra


def _validate_physical_row(
    row: object,
    *,
    label: str,
    num_experts: int,
    expected_slots: int,
) -> tuple[int, ...]:
    if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
        raise TypeError(f"{label} must be a sequence of logical expert ids")
    values = tuple(row)
    if len(values) != expected_slots:
        raise ValueError(
            f"{label} must have length {expected_slots} "
            f"(num_experts + num_redundant_experts), got {len(values)}"
        )
    for idx, logical_id in enumerate(values):
        _positive_int(f"{label}[{idx}]", logical_id, minimum=0)
        if logical_id >= num_experts:
            raise ValueError(
                f"{label}[{idx}] must be < num_experts {num_experts}, "
                f"got {logical_id}"
            )
    missing = sorted(set(range(num_experts)) - set(values))
    if missing:
        raise ValueError(
            f"{label} must cover every logical expert 0..{num_experts - 1}; "
            f"missing {missing[0]}"
        )
    return values


def _normalize_physical_to_logical_map(
    raw: object,
    *,
    moe_layers: tuple[int, ...],
    num_experts: int,
    expected_slots: int,
) -> tuple[int, ...] | tuple[tuple[int, tuple[int, ...]], ...]:
    if isinstance(raw, Mapping):
        normalized: dict[int, tuple[int, ...]] = {}
        for key, row in raw.items():
            layer = _positive_int("physical_to_logical_map layer", key, minimum=0)
            normalized[layer] = _validate_physical_row(
                row,
                label=f"physical_to_logical_map[{layer}]",
                num_experts=num_experts,
                expected_slots=expected_slots,
            )
        missing_layers = [layer for layer in moe_layers if layer not in normalized]
        extra_layers = sorted(set(normalized) - set(moe_layers))
        if missing_layers or extra_layers:
            raise ValueError(
                "physical_to_logical_map layer keys must match moe_layers"
            )
        return tuple((layer, normalized[layer]) for layer in moe_layers)
    if (
        isinstance(raw, tuple)
        and raw
        and all(
            isinstance(item, tuple) and len(item) == 2 for item in raw
        )
    ):
        as_dict = {item[0]: item[1] for item in raw}
        if len(as_dict) != len(raw):
            raise ValueError("physical_to_logical_map contains duplicate layers")
        return _normalize_physical_to_logical_map(
            as_dict,
            moe_layers=moe_layers,
            num_experts=num_experts,
            expected_slots=expected_slots,
        )
    return _validate_physical_row(
        raw,
        label="physical_to_logical_map",
        num_experts=num_experts,
        expected_slots=expected_slots,
    )


def declared_pipeline_partition(num_layers: int, pp: int) -> tuple[tuple[int, int], ...]:
    """Return one ``[start, end)`` layer interval per pipeline stage.

    This is the pinned ``get_pp_indices`` rule of vLLM 0.27.1 with no
    environment override: every stage takes ``num_layers // pp`` layers, then
    the remainder is handed out one layer at a time to the stages indexed
    ``-2, -3, ...`` in that order. A stage with zero layers is refused rather
    than emitted, because a pipeline stage that owns no layer has no work and
    no meaningful expert ownership.
    """

    _positive_int("num_layers", num_layers, minimum=1)
    _positive_int("pp", pp, minimum=1)
    if num_layers < pp:
        raise ValueError(
            f"num_layers must be >= pp {pp} so every stage owns a layer, "
            f"got {num_layers}"
        )
    base, remainder = divmod(num_layers, pp)
    sizes = [base] * pp
    for offset in range(2, remainder + 2):
        sizes[-offset] += 1
    intervals: list[tuple[int, int]] = []
    start = 0
    for size in sizes:
        intervals.append((start, start + size))
        start += size
    return tuple(intervals)


def _check_round_robin_expert_count(num_experts: int, ep_size: int, strategy: str) -> None:
    """Refuse a ``round_robin`` layout the pinned expert map cannot build.

    ``torch.arange(r, num_experts, ep_size)`` raises for every EP rank ``r``
    above ``num_experts``, so the highest rank ``ep_size - 1`` fails whenever
    ``num_experts < ep_size - 1``.
    """

    if strategy == "round_robin" and num_experts < ep_size - 1:
        raise ValueError(
            f"num_experts {num_experts} must be >= ep_size - 1 ({ep_size - 1}) "
            "under round_robin placement"
        )


def declared_resolved_placement_strategy(
    experts: DeclaredExpertLayout,
    ep_size: int,
    *,
    dp_size: int = 1,
) -> str:
    """Return the expert map the framework would really build for a layout.

    This is the single authority for the two-step resolution the pinned vLLM
    0.27.1 ``ExpertMapManager`` performs, and the only place the resolution is
    exposed. Nothing is added to the manifest for it: the manifest schema
    carries no placement-strategy field, adding one would move the bytes of
    every manifest ever emitted, and ``local_expert_ids`` already records the
    map that runs, which is the only thing a consumer can act on. A study that
    wants to report the resolution calls this function.

    A declared ``linear`` is returned unchanged, mirroring the resolver's own
    first line, ``if requested_strategy != "round_robin": return
    requested_strategy``. A declared ``round_robin`` becomes ``linear`` when
    expert parallelism is off or the expert-parallel size is one, which are the
    two ways the framework reaches its ``ep_size == 1`` branch, when
    ``num_redundant_experts > 0``, when any framework condition of
    :class:`DeclaredExpertMapExceptions` holds, or when an explicit
    ``all2all_backend`` runs with ``use_all2all_kernels`` true
    (``dp_size > 1 or pcp_size > 1 or sp_size > 1``) on a backend outside
    ``("deepep_low_latency", "nixl_ep")``.
    """

    if not isinstance(experts, DeclaredExpertLayout):
        raise TypeError("experts must be a DeclaredExpertLayout")
    _positive_int("ep_size", ep_size, minimum=1)
    _positive_int("dp_size", dp_size, minimum=1)
    if experts.placement_strategy != "round_robin":
        return experts.placement_strategy
    if not experts.expert_parallel or ep_size == 1:
        return "linear"
    if (
        experts.num_redundant_experts is not None
        and experts.num_redundant_experts > 0
    ):
        return "linear"
    if experts.exceptions is not None and experts.exceptions.forces_linear:
        return "linear"
    if experts.all2all_backend is not None:
        use_all2all_kernels = (
            dp_size > 1 or experts.pcp_size > 1 or experts.sp_size > 1
        )
        needs_round_robin_tables = (
            use_all2all_kernels
            and experts.all2all_backend
            in DECLARED_VLLM_ROUND_ROBIN_ALL2ALL_BACKENDS
        )
        if use_all2all_kernels and not needs_round_robin_tables:
            return "linear"
    return "round_robin"


def _check_expert_map_exceptions(
    experts: DeclaredExpertLayout, tp: int, ep_size: int
) -> None:
    """Refuse a layout the declared exceptions cannot honor.

    Every refusal here is raised before the first rank is built, so a refusal
    never leaves a half-populated manifest behind.
    """

    exceptions = experts.exceptions
    eplb_enabled = exceptions is not None and exceptions.eplb
    if experts.num_redundant_experts is not None:
        if experts.num_redundant_experts > 0 and not eplb_enabled:
            raise ValueError(
                f"num_redundant_experts {experts.num_redundant_experts} > 0 "
                "requires exceptions.eplb=True"
            )
        if (
            experts.num_redundant_experts == 0
            and exceptions is not None
            and exceptions.redundant_experts
        ):
            raise ValueError(
                "num_redundant_experts 0 contradicts "
                "exceptions.redundant_experts=True"
            )
    if exceptions is None:
        return
    global_num_experts = experts.num_experts + (
        experts.num_redundant_experts or 0
    )
    remainder = global_num_experts % ep_size
    count_label = (
        f"num_experts {experts.num_experts}"
        if experts.num_redundant_experts is None
        else f"global_num_experts {global_num_experts}"
    )
    # The framework's own EPLB refusal is guarded by ``use_ep``, so it cannot
    # fire with expert parallelism off; neither does this one. The
    # uniform-block refusal below is deliberately not guarded, because the
    # model bookkeeping it mirrors reads the EP process group size, which
    # survives the flag. See DeclaredExpertMapExceptions.
    if exceptions.eplb and experts.expert_parallel and remainder:
        raise ValueError(
            f"{count_label} must be divisible by ep_size {ep_size} under eplb"
        )
    if exceptions.model_uniform_expert_blocks and remainder:
        raise ValueError(
            f"{count_label} must be divisible by ep_size {ep_size} under "
            "model_uniform_expert_blocks"
        )
    if exceptions.model_refuses_tp_above_experts and tp > experts.num_experts:
        raise ValueError(
            f"tp {tp} must be <= num_experts {experts.num_experts} under "
            "model_refuses_tp_above_experts"
        )


def declared_local_expert_ids(
    num_experts: int,
    ep_size: int,
    ep_rank: int,
    strategy: str = "linear",
) -> tuple[int, ...]:
    """Return the global expert ids one EP rank owns, in ascending order.

    This is the pinned vLLM expert map, remainder included: EP rank ``r``
    owns ``num_experts // ep_size`` experts, plus one when ``r`` is below
    ``num_experts % ep_size``. ``linear`` hands out that many contiguous
    experts starting at ``r * base + min(r, remainder)``; ``round_robin``
    hands out every ``ep_size``-th expert starting at ``ep_rank``. A
    ``round_robin`` layout whose EP size exceeds the expert count by more than
    one is refused, because the framework's expert map fails for its highest
    ranks.
    """

    _positive_int("num_experts", num_experts, minimum=1)
    _positive_int("ep_size", ep_size, minimum=1)
    _positive_int("ep_rank", ep_rank, minimum=0)
    if ep_rank >= ep_size:
        raise ValueError(f"ep_rank must be < ep_size {ep_size}, got {ep_rank}")
    if strategy not in DECLARED_EXPERT_PLACEMENT_STRATEGIES:
        raise ValueError(
            "placement_strategy must be one of "
            f"{DECLARED_EXPERT_PLACEMENT_STRATEGIES}, got {strategy!r}"
        )
    _check_round_robin_expert_count(num_experts, ep_size, strategy)
    base, remainder = divmod(num_experts, ep_size)
    if strategy == "linear":
        count = base + 1 if ep_rank < remainder else base
        start = ep_rank * base + min(ep_rank, remainder)
        return tuple(range(start, start + count))
    return tuple(range(ep_rank, num_experts, ep_size))


def declared_manifest(
    *,
    tp: int = 1,
    pp: int = 1,
    dp: int = 1,
    pcp: int | None = None,
    nodes: int | None = None,
    gpus_per_node: int = 8,
    hostname_pattern: str = "node-{}",
    framework: str | None = None,
    framework_version: str | None = None,
    experts: DeclaredExpertLayout | None = None,
) -> PlacementManifest:
    """Build a ``source="declared"`` manifest for a DP x PP x (PCP x) TP layout.

    ``nodes`` defaults to the minimum node count that fits the world at
    ``gpus_per_node``; passing it explicitly (e.g. to model an
    under-populated cluster) must still fit the world. Hostnames come from
    ``hostname_pattern.format(node_index)``.

    ``experts`` is the optional declared MoE layout. With it present every
    rank additionally carries an ``ep`` group membership (inserted after
    ``tp``, ``pp`` and ``dp``, or after ``pcp`` when ``pcp > 1``), the
    ``[start, end)`` hidden-layer interval of its pipeline stage, the global
    expert ids it owns in each MoE layer of that interval, and the declared
    placement epoch. With it absent the manifest is exactly the expert-free
    placement, byte for byte.
    """
    for name, value in (("tp", tp), ("pp", pp), ("dp", dp)):
        if type(value) is bool or value < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")
    if pcp is not None:
        _positive_int("pcp", pcp, minimum=1)
    if gpus_per_node < 1:
        raise ValueError(f"gpus_per_node must be >= 1, got {gpus_per_node}")
    if experts is not None and not isinstance(experts, DeclaredExpertLayout):
        raise TypeError("experts must be a DeclaredExpertLayout or None")
    if (
        pcp is not None
        and experts is not None
        and experts.pcp_size != 1
        and experts.pcp_size != pcp
    ):
        raise ValueError(
            f"pcp {pcp} disagrees with experts.pcp_size {experts.pcp_size}"
        )
    effective_pcp = (
        pcp
        if pcp is not None
        else (experts.pcp_size if experts is not None else 1)
    )
    world = tp * effective_pcp * pp * dp
    min_nodes = -(-world // gpus_per_node)
    if nodes is None:
        nodes = min_nodes
    elif nodes < min_nodes:
        raise ValueError(
            f"world size {world} does not fit on {nodes} nodes of {gpus_per_node} GPUs"
        )

    # Resolve everything the expert layout implies before the first rank is
    # built, so a refusal never leaves a half-populated manifest behind.
    stage_intervals: tuple[tuple[int, int], ...] = ()
    stage_moe_layers: tuple[tuple[int, ...], ...] = ()
    ep_size = tp * effective_pcp * dp
    resolved_strategy = "linear"
    owns_every_expert = False
    emits_eplb_group = False
    emits_tensor_shard = False
    shard_count = 1
    part_intermediate: int | None = None
    global_num_experts = 0
    if experts is not None:
        if experts.num_layers < pp:
            raise ValueError(
                f"num_layers must be >= pp {pp} so every stage owns a layer, "
                f"got {experts.num_layers}"
            )
        _check_expert_map_exceptions(experts, tp, ep_size)
        resolved_strategy = declared_resolved_placement_strategy(
            experts, ep_size, dp_size=dp
        )
        global_num_experts = experts.num_experts + (
            experts.num_redundant_experts or 0
        )
        # The arange refusal is checked against the resolved strategy, not the
        # declared one: when the framework falls back to linear it never
        # reaches the arange that fails, so refusing there would reject a
        # layout the framework runs.
        _check_round_robin_expert_count(
            global_num_experts, ep_size, resolved_strategy
        )
        # With expert parallelism off the framework's ep_size is one, so
        # determine_expert_map returns every expert to every rank.
        owns_every_expert = not experts.expert_parallel
        use_ep = ep_size > 1 and experts.expert_parallel
        emits_tensor_shard = experts.emits_tensor_shard
        shard_count = 1 if use_ep else ep_size
        if experts.expert_intermediate_size is not None:
            if experts.expert_intermediate_size % shard_count:
                raise ValueError(
                    f"expert_intermediate_size {experts.expert_intermediate_size} "
                    f"must be divisible by MoE tensor shard count {shard_count}"
                )
            part_intermediate = experts.expert_intermediate_size // shard_count
        emits_eplb_group = (
            experts.exceptions is not None and experts.exceptions.eplb
        )
        stage_intervals = declared_pipeline_partition(experts.num_layers, pp)
        stage_moe_layers = tuple(
            tuple(layer for layer in experts.moe_layers if start <= layer < end)
            for start, end in stage_intervals
        )

    ranks: list[RankPlacement] = []
    for dp_index in range(dp):
        for pp_index in range(pp):
            for pcp_index in range(effective_pcp):
                for tp_index in range(tp):
                    global_rank = (
                        (dp_index * pp + pp_index) * effective_pcp + pcp_index
                    ) * tp + tp_index
                    tp_base = (
                        (dp_index * pp + pp_index) * effective_pcp + pcp_index
                    ) * tp
                    tp_ranks = [tp_base + t for t in range(tp)]
                    pp_ranks = [
                        ((dp_index * pp + p) * effective_pcp + pcp_index) * tp
                        + tp_index
                        for p in range(pp)
                    ]
                    dp_ranks = [
                        ((d * pp + pp_index) * effective_pcp + pcp_index) * tp
                        + tp_index
                        for d in range(dp)
                    ]
                    groups = {
                        "tp": GroupMembership(tp_index, tp_ranks),
                        "pp": GroupMembership(pp_index, pp_ranks),
                        "dp": GroupMembership(dp_index, dp_ranks),
                    }
                    if effective_pcp > 1:
                        pcp_ranks = [
                            ((dp_index * pp + pp_index) * effective_pcp + c) * tp
                            + tp_index
                            for c in range(effective_pcp)
                        ]
                        groups["pcp"] = GroupMembership(pcp_index, pcp_ranks)
                    layer_range: tuple[int, int] | None = None
                    local_expert_ids: dict[int, list[int]] = {}
                    local_physical_map: dict[int, list[tuple[int, int]]] = {}
                    fused_shared: dict[int, list[int]] = {}
                    tensor_shard: ExpertTensorShard | None = None
                    placement_epoch = 0
                    if experts is not None:
                        # The EP group of this rank is its whole pipeline stage
                        # flattened DP-major, PCP-middle, TP-minor.
                        ep_ranks = [
                            ((d * pp + pp_index) * effective_pcp + c) * tp + t
                            for d in range(dp)
                            for c in range(effective_pcp)
                            for t in range(tp)
                        ]
                        ep_rank = (
                            dp_index * effective_pcp + pcp_index
                        ) * tp + tp_index
                        groups["ep"] = GroupMembership(ep_rank, ep_ranks)
                        if emits_eplb_group:
                            groups["eplb"] = GroupMembership(
                                ep_rank, list(ep_ranks)
                            )
                        layer_range = stage_intervals[pp_index]
                        if emits_tensor_shard:
                            shard_rank = 0 if shard_count == 1 else ep_rank
                            tensor_shard = ExpertTensorShard(
                                shard_rank=shard_rank,
                                shard_count=shard_count,
                                intermediate_size_per_partition=part_intermediate,
                            )
                        if experts.emits_physical_expert_map:
                            phys_slots = (
                                list(range(global_num_experts))
                                if owns_every_expert
                                else list(
                                    declared_local_expert_ids(
                                        global_num_experts,
                                        ep_size,
                                        ep_rank,
                                        resolved_strategy,
                                    )
                                )
                            )
                            for layer in stage_moe_layers[pp_index]:
                                layer_map = (
                                    experts.resolve_layer_physical_to_logical(
                                        layer, global_num_experts
                                    )
                                )
                                pairs = [
                                    (slot, layer_map[slot]) for slot in phys_slots
                                ]
                                local_physical_map[layer] = pairs
                                local_expert_ids[layer] = sorted(
                                    {logical for _, logical in pairs}
                                )
                        else:
                            owned = (
                                list(range(experts.num_experts))
                                if owns_every_expert
                                else list(
                                    declared_local_expert_ids(
                                        experts.num_experts,
                                        ep_size,
                                        ep_rank,
                                        resolved_strategy,
                                    )
                                )
                            )
                            local_expert_ids = {
                                layer: list(owned)
                                for layer in stage_moe_layers[pp_index]
                            }
                        if experts.num_fused_shared_experts > 0:
                            shared_ids = list(
                                range(
                                    experts.num_experts,
                                    experts.num_experts
                                    + experts.num_fused_shared_experts,
                                )
                            )
                            fused_shared = {
                                layer: list(shared_ids)
                                for layer in stage_moe_layers[pp_index]
                            }
                        placement_epoch = experts.placement_epoch
                    ranks.append(
                        RankPlacement(
                            global_rank=global_rank,
                            hostname=hostname_pattern.format(
                                global_rank // gpus_per_node
                            ),
                            local_rank=global_rank % gpus_per_node,
                            groups=groups,
                            pipeline_layer_range=layer_range,
                            local_expert_ids=local_expert_ids,
                            placement_epoch=placement_epoch,
                            expert_tensor_shard=tensor_shard,
                            local_physical_expert_map=local_physical_map,
                            fused_shared_expert_ids=fused_shared,
                        )
                    )
    ranks.sort(key=lambda placement: placement.global_rank)
    return PlacementManifest(
        ranks=ranks,
        source="declared",
        framework=framework,
        framework_version=framework_version,
    )


def _parse_sglang_layer_partition(
    layer_partition: Sequence[int] | str,
    *,
    pp: int,
    num_layers: int | None,
) -> tuple[tuple[int, int], ...]:
    if isinstance(layer_partition, str):
        parts_raw = [token.strip() for token in layer_partition.split(",")]
        if not parts_raw or any(not token for token in parts_raw):
            raise ValueError(
                f"invalid SGLANG_PP_LAYER_PARTITION string: {layer_partition!r}"
            )
        try:
            sizes = tuple(int(token) for token in parts_raw)
        except ValueError as exc:
            raise ValueError(
                f"invalid SGLANG_PP_LAYER_PARTITION string: {layer_partition!r}"
            ) from exc
    elif isinstance(layer_partition, Sequence) and not isinstance(
        layer_partition, (bytes, bytearray)
    ):
        sizes = tuple(
            _positive_int(f"layer_partition[{idx}]", item, minimum=1)
            for idx, item in enumerate(layer_partition)
        )
    else:
        raise TypeError(
            "layer_partition must be a comma-separated string or sequence of ints"
        )
    for idx, count in enumerate(sizes):
        if count < 1:
            raise ValueError(
                f"layer_partition[{idx}] must be >= 1, got {count}"
            )
    if len(sizes) != pp:
        raise ValueError(
            f"layer_partition length {len(sizes)} does not match pp {pp}"
        )
    if num_layers is not None and sum(sizes) != num_layers:
        raise ValueError(
            f"layer_partition sum {sum(sizes)} does not match "
            f"num_layers {num_layers}"
        )
    intervals: list[tuple[int, int]] = []
    start = 0
    for count in sizes:
        intervals.append((start, start + count))
        start += count
    return tuple(intervals)


def declared_sglang_pipeline_partition(
    num_layers: int,
    pp: int,
    *,
    layer_partition: Sequence[int] | str | None = None,
) -> tuple[tuple[int, int], ...]:
    """Return one ``[start, end)`` layer interval per SGLang pipeline stage.

    With ``layer_partition`` omitted this is the pinned ``get_pp_indices`` rule
    of SGLang at commit ``bfeae4e7`` with no environment override: every stage
    takes ``num_layers // pp`` layers and each of the last ``num_layers mod pp``
    stages takes one extra layer. With ``layer_partition`` provided (either the
    comma-separated ``SGLANG_PP_LAYER_PARTITION`` string or a sequence of stage
    layer counts), the explicit partition is validated against ``pp`` and
    ``num_layers`` and converted to contiguous ``[start, end)`` intervals.
    """

    _positive_int("num_layers", num_layers, minimum=1)
    _positive_int("pp", pp, minimum=1)
    if num_layers < pp:
        raise ValueError(
            f"num_layers must be >= pp {pp} so every stage owns a layer, "
            f"got {num_layers}"
        )
    if layer_partition is not None:
        return _parse_sglang_layer_partition(
            layer_partition, pp=pp, num_layers=num_layers
        )
    base, remainder = divmod(num_layers, pp)
    without_extra = pp - remainder
    intervals: list[tuple[int, int]] = []
    for stage in range(pp):
        if stage >= without_extra:
            start = stage * (base + 1) - without_extra
            intervals.append((start, start + base + 1))
        else:
            start = stage * base
            intervals.append((start, start + base))
    return tuple(intervals)


def _sglang_node_fill(
    tp: int, pp: int, nodes: int | None, gpus_per_node: int
) -> tuple[int, int]:
    """Resolve the node count and the ranks each node holds, or refuse.

    Ranks fill nodes in global-rank order, ``world // nodes`` at a time, which
    is what the SGLang launcher does in both of its arrangements. ``nodes``
    defaults to the fewest that fit the world at ``gpus_per_node``; the
    launcher's own constraints are then checked against whatever count is in
    force, so an explicit and a defaulted count are refused on the same terms.

    Three refusals cover the four the launcher implies. The fourth, ``tp``
    indivisible by ``nodes // pp`` when one stage spreads over several nodes,
    needs no test of its own because the first two already imply it: above
    ``pp`` the only surviving alternative is ``nodes = pp * k``, and a world of
    ``tp * pp`` divisible by ``pp * k`` forces ``k`` to divide ``tp``. A
    separate branch for it would be code no input can reach.
    """

    world = tp * pp
    if nodes is None:
        nodes = -(-world // gpus_per_node)
    else:
        _positive_int("nodes", nodes, minimum=1)
    if world % nodes:
        raise ValueError(f"nodes {nodes} must divide the world size {world}")
    ranks_per_node = world // nodes
    if ranks_per_node > gpus_per_node:
        raise ValueError(
            f"nodes {nodes} leaves {ranks_per_node} ranks on a node of "
            f"{gpus_per_node} GPUs"
        )
    if pp % nodes and nodes % pp:
        raise ValueError(f"nodes {nodes} must divide or be divided by pp {pp}")
    return nodes, ranks_per_node


def declared_sglang_manifest(
    *,
    tp: int = 1,
    pp: int = 1,
    ep_size: int = 1,
    moe_dp_size: int = 1,
    nodes: int | None = None,
    gpus_per_node: int = 8,
    hostname_pattern: str = "node-{}",
    framework_version: str | None = None,
    experts: DeclaredExpertLayout | None = None,
    attn_dp_size: int = 1,
    attn_cp_size: int = 1,
    decode_cp_size: int = 1,
    pp_layer_partition: Sequence[int] | str | None = None,
    ep_join_rank_offset: int = 0,
    elastic_ep_initial_size: int | None = None,
    base_gpu_id: int = 0,
    gpu_id_step: int = 1,
) -> PlacementManifest:
    """Build a ``source="declared"``, ``framework="sglang"`` manifest.

    The world is ``tp * pp`` with no data-parallel term in the rank space, so
    every rank carries ``tp``, ``pp`` and singleton ``dp`` memberships, in that
    order. Optional SGLang selections add decode context parallelism (``dcp``),
    attention data/context/tensor groups (``attn_dp``, ``attn_cp``,
    ``attn_tp``), ``SGLANG_PP_LAYER_PARTITION`` stage overrides, redundant
    physical experts and non-identity EPLB maps, fused shared experts, the
    elastic EP scale-joiner offset, ``--base-gpu-id`` and ``--gpu-id-step``
    launcher GPU numbering, and ``moe_tp`` expert tensor shards. Omitting every
    new selection preserves prior SGLang manifests byte for byte.
    """

    _positive_int("tp", tp, minimum=1)
    _positive_int("pp", pp, minimum=1)
    _positive_int("ep_size", ep_size, minimum=1)
    _positive_int("moe_dp_size", moe_dp_size, minimum=1)
    _positive_int("gpus_per_node", gpus_per_node, minimum=1)
    _positive_int("attn_dp_size", attn_dp_size, minimum=1)
    _positive_int("attn_cp_size", attn_cp_size, minimum=1)
    _positive_int("decode_cp_size", decode_cp_size, minimum=1)
    _positive_int("ep_join_rank_offset", ep_join_rank_offset, minimum=0)
    if elastic_ep_initial_size is not None:
        _positive_int(
            "elastic_ep_initial_size", elastic_ep_initial_size, minimum=1
        )
    _positive_int("base_gpu_id", base_gpu_id, minimum=0)
    _positive_int("gpu_id_step", gpu_id_step, minimum=1)
    if tp % (ep_size * moe_dp_size):
        raise ValueError(
            f"tp {tp} must be divisible by ep_size * moe_dp_size "
            f"({ep_size * moe_dp_size})"
        )
    if tp % (attn_dp_size * attn_cp_size):
        raise ValueError(
            f"tp {tp} must be divisible by attn_dp_size * attn_cp_size "
            f"({attn_dp_size * attn_cp_size})"
        )
    if attn_cp_size > 1 and attn_cp_size != moe_dp_size and moe_dp_size != 1:
        raise ValueError(
            f"attn_cp_size {attn_cp_size} != moe_dp_size {moe_dp_size} "
            "requires moe_dp_size == 1"
        )
    if tp % decode_cp_size:
        raise ValueError(
            f"tp {tp} must be divisible by decode_cp_size {decode_cp_size}"
        )
    if moe_dp_size > 1:
        if pp > 1:
            raise ValueError(f"moe_dp_size {moe_dp_size} requires pp 1, got pp {pp}")
        if ep_size > 1 and ep_size * moe_dp_size != tp:
            raise ValueError(
                f"moe_dp_size {moe_dp_size} with ep_size {ep_size} requires "
                f"ep_size * moe_dp_size == tp {tp}"
            )
    if ep_join_rank_offset > 0 or elastic_ep_initial_size is not None:
        if elastic_ep_initial_size is None:
            raise ValueError(
                "ep_join_rank_offset > 0 requires elastic_ep_initial_size"
            )
        if pp != 1:
            raise ValueError(
                f"elastic EP requires pp 1, got pp {pp}"
            )
        if moe_dp_size != 1 or attn_cp_size != 1:
            raise ValueError(
                "elastic EP requires moe_dp_size == 1 and attn_cp_size == 1"
            )
        if ep_size != tp:
            raise ValueError(
                f"elastic EP requires ep_size {ep_size} == tp {tp}"
            )
        if ep_join_rank_offset > 0:
            if elastic_ep_initial_size > ep_join_rank_offset:
                raise ValueError(
                    f"elastic_ep_initial_size {elastic_ep_initial_size} cannot "
                    f"exceed ep_join_rank_offset {ep_join_rank_offset}"
                )
        elif elastic_ep_initial_size != tp:
            raise ValueError(
                f"primary elastic_ep_initial_size {elastic_ep_initial_size} "
                f"must equal tp {tp} when ep_join_rank_offset == 0"
            )

    nodes, ranks_per_node = _sglang_node_fill(tp, pp, nodes, gpus_per_node)
    pp_per_node = pp // nodes if nodes <= pp else 1
    tp_per_node = tp if nodes <= pp else tp // (nodes // pp)
    max_gpu_id = (
        base_gpu_id
        + (pp_per_node - 1) * tp_per_node
        + (tp_per_node - 1) * gpu_id_step
    )
    if max_gpu_id >= gpus_per_node:
        raise ValueError(
            f"launcher gpu_id {max_gpu_id} exceeds gpus_per_node {gpus_per_node} "
            f"(base_gpu_id={base_gpu_id}, gpu_id_step={gpu_id_step})"
        )

    moe_tp_size = tp // ep_size // moe_dp_size
    moe_dp_stride = tp // moe_dp_size
    attn_tp_size = tp // attn_cp_size // attn_dp_size
    attn_span = attn_tp_size * attn_cp_size

    # Resolve everything the expert layout implies before the first rank is
    # built, so a refusal never leaves a half-populated manifest behind.
    stage_intervals: tuple[tuple[int, int], ...] = ()
    stage_moe_layers: tuple[tuple[int, ...], ...] = ()
    emits_tensor_shard = False
    part_intermediate: int | None = None
    total_physical_experts = 0
    local_physical_count = 0
    emits_physical_map = False
    if experts is not None:
        if not isinstance(experts, DeclaredExpertLayout):
            raise TypeError("experts must be a DeclaredExpertLayout or None")
        if experts.placement_strategy != "linear":
            raise ValueError(
                "placement_strategy must be 'linear' under the SGLang expert "
                f"map, got {experts.placement_strategy!r}"
            )
        if not experts.expert_parallel:
            raise ValueError(
                "expert_parallel False has no SGLang spelling; declare "
                "ep_size=1 instead"
            )
        if experts.exceptions is not None:
            raise ValueError(
                "exceptions must be None under the SGLang expert map, which "
                "has no round_robin placement to fall back from"
            )
        if (
            experts.pcp_size != 1
            or experts.sp_size != 1
            or experts.all2all_backend is not None
        ):
            raise ValueError(
                "pcp_size, sp_size and all2all_backend are vLLM selections; "
                "declare SGLang attention or decode context parallelism instead"
            )
        base_num_physical_experts = experts.num_experts + (
            experts.num_redundant_experts or 0
        )
        storage_ep_size = (
            elastic_ep_initial_size
            if elastic_ep_initial_size is not None
            else ep_size
        )
        if base_num_physical_experts % storage_ep_size:
            count_name = (
                f"num_experts {experts.num_experts}"
                if experts.num_redundant_experts is None
                else f"num_physical_experts {base_num_physical_experts}"
            )
            raise ValueError(
                f"{count_name} must be divisible by ep_size {storage_ep_size}"
            )
        local_physical_count = base_num_physical_experts // storage_ep_size
        effective_ep_size = (
            max(ep_size, ep_join_rank_offset + tp)
            if elastic_ep_initial_size is not None and ep_join_rank_offset > 0
            else ep_size
        )
        total_physical_experts = local_physical_count * effective_ep_size
        emits_physical_map = (
            experts.emits_physical_expert_map
            or ep_join_rank_offset > 0
            or elastic_ep_initial_size is not None
        )
        if experts.num_layers < pp:
            raise ValueError(
                f"num_layers must be >= pp {pp} so every stage owns a layer, "
                f"got {experts.num_layers}"
            )
        emits_tensor_shard = experts.emits_tensor_shard
        if experts.expert_intermediate_size is not None:
            if experts.expert_intermediate_size % moe_tp_size:
                raise ValueError(
                    f"expert_intermediate_size {experts.expert_intermediate_size} "
                    f"must be divisible by SGLang moe_tp_size {moe_tp_size}"
                )
            part_intermediate = experts.expert_intermediate_size // moe_tp_size
        stage_intervals = declared_sglang_pipeline_partition(
            experts.num_layers, pp, layer_partition=pp_layer_partition
        )
        stage_moe_layers = tuple(
            tuple(layer for layer in experts.moe_layers if start <= layer < end)
            for start, end in stage_intervals
        )
    elif pp_layer_partition is not None:
        stage_intervals = _parse_sglang_layer_partition(
            pp_layer_partition, pp=pp, num_layers=None
        )

    ranks: list[RankPlacement] = []
    for pp_index in range(pp):
        base = pp_index * tp
        for tp_index in range(tp):
            global_rank = base + tp_index
            groups = {
                "tp": GroupMembership(tp_index, [base + t for t in range(tp)]),
                "pp": GroupMembership(pp_index, [p * tp + tp_index for p in range(pp)]),
                # One replica: SGLang's router-style data parallelism launches
                # a separate world, so this rank is its own dp group.
                "dp": GroupMembership(0, [global_rank]),
            }
            if decode_cp_size > 1:
                dcp_block = tp_index // decode_cp_size
                groups["dcp"] = GroupMembership(
                    tp_index % decode_cp_size,
                    list(
                        range(
                            base + dcp_block * decode_cp_size,
                            base + (dcp_block + 1) * decode_cp_size,
                        )
                    ),
                )
            attn_dp_index = tp_index // attn_span
            attn_cp_index = (tp_index // attn_tp_size) % attn_cp_size
            attn_tp_index = tp_index % attn_tp_size
            attn_cp_group: GroupMembership | None = None
            if attn_dp_size > 1:
                attn_dp_offset = tp_index % attn_span
                groups["attn_dp"] = GroupMembership(
                    attn_dp_index,
                    [
                        base + d * attn_span + attn_dp_offset
                        for d in range(attn_dp_size)
                    ],
                )
            if attn_cp_size > 1:
                cp_start = base + attn_dp_index * attn_span + attn_tp_index
                attn_cp_group = GroupMembership(
                    attn_cp_index,
                    list(range(cp_start, cp_start + attn_span, attn_tp_size)),
                )
                groups["attn_cp"] = attn_cp_group
            if attn_dp_size > 1 or attn_cp_size > 1:
                cp_dp_block = tp_index // attn_tp_size
                groups["attn_tp"] = GroupMembership(
                    attn_tp_index,
                    list(
                        range(
                            base + cp_dp_block * attn_tp_size,
                            base + (cp_dp_block + 1) * attn_tp_size,
                        )
                    ),
                )

            layer_range: tuple[int, int] | None = (
                stage_intervals[pp_index] if stage_intervals else None
            )
            local_expert_ids: dict[int, list[int]] = {}
            local_physical_map: dict[int, list[tuple[int, int]]] = {}
            fused_shared: dict[int, list[int]] = {}
            tensor_shard: ExpertTensorShard | None = None
            elastic_ep_rank: int | None = None
            placement_epoch = 0
            if experts is not None:
                moe_dp_index = tp_index // moe_dp_stride
                moe_tp_index = tp_index % moe_tp_size
                ep_rank = tp_index % moe_dp_stride // moe_tp_size
                ep_start = base + moe_dp_index * ep_size * moe_tp_size + moe_tp_index
                groups["ep"] = GroupMembership(
                    ep_rank,
                    list(
                        range(
                            ep_start,
                            ep_start + ep_size * moe_tp_size,
                            moe_tp_size,
                        )
                    ),
                )
                moe_tp_block = tp_index // moe_tp_size
                groups["moe_tp"] = GroupMembership(
                    moe_tp_index,
                    list(
                        range(
                            base + moe_tp_block * moe_tp_size,
                            base + (moe_tp_block + 1) * moe_tp_size,
                        )
                    ),
                )
                if attn_cp_size > moe_dp_size and attn_cp_group is not None:
                    groups["moe_dp"] = GroupMembership(
                        attn_cp_group.rank_in_group,
                        list(attn_cp_group.global_ranks),
                    )
                else:
                    moe_dp_offset = tp_index % moe_dp_stride
                    groups["moe_dp"] = GroupMembership(
                        moe_dp_index,
                        list(
                            range(
                                base + moe_dp_offset,
                                base + tp + moe_dp_offset,
                                moe_dp_stride,
                            )
                        ),
                    )
                if emits_tensor_shard:
                    tensor_shard = ExpertTensorShard(
                        shard_rank=moe_tp_index,
                        shard_count=moe_tp_size,
                        intermediate_size_per_partition=part_intermediate,
                    )
                storage_rank = (
                    ep_join_rank_offset + ep_rank
                    if ep_join_rank_offset > 0
                    else ep_rank
                )
                if ep_join_rank_offset > 0:
                    elastic_ep_rank = storage_rank
                if emits_physical_map:
                    slot_start = storage_rank * local_physical_count
                    phys_slots = list(
                        range(slot_start, slot_start + local_physical_count)
                    )
                    for layer in stage_moe_layers[pp_index]:
                        layer_map = experts.resolve_layer_physical_to_logical(
                            layer, total_physical_experts
                        )
                        pairs = [(slot, layer_map[slot]) for slot in phys_slots]
                        local_physical_map[layer] = pairs
                        local_expert_ids[layer] = sorted(
                            {logical for _, logical in pairs}
                        )
                else:
                    owned = list(
                        declared_local_expert_ids(
                            experts.num_experts, ep_size, ep_rank, "linear"
                        )
                    )
                    local_expert_ids = {
                        layer: list(owned) for layer in stage_moe_layers[pp_index]
                    }
                if experts.num_fused_shared_experts > 0:
                    shared_ids = list(
                        range(
                            experts.num_experts,
                            experts.num_experts
                            + experts.num_fused_shared_experts,
                        )
                    )
                    fused_shared = {
                        layer: list(shared_ids)
                        for layer in stage_moe_layers[pp_index]
                    }
                placement_epoch = experts.placement_epoch
            gpu_id = (
                base_gpu_id
                + (pp_index % pp_per_node) * tp_per_node
                + (tp_index % tp_per_node) * gpu_id_step
            )
            ranks.append(
                RankPlacement(
                    global_rank=global_rank,
                    hostname=hostname_pattern.format(global_rank // ranks_per_node),
                    local_rank=gpu_id,
                    groups=groups,
                    pipeline_layer_range=layer_range,
                    local_expert_ids=local_expert_ids,
                    placement_epoch=placement_epoch,
                    expert_tensor_shard=tensor_shard,
                    local_physical_expert_map=local_physical_map,
                    fused_shared_expert_ids=fused_shared,
                    elastic_ep_rank=elastic_ep_rank,
                )
            )
    ranks.sort(key=lambda placement: placement.global_rank)
    return PlacementManifest(
        ranks=ranks,
        source="declared",
        framework="sglang",
        framework_version=framework_version,
    )


def local_experts_by_rank_from_manifest(
    manifest: PlacementManifest,
    ep_ranks: Sequence[int],
) -> dict[int, int]:
    """Derive per-rank resident expert counts from one manifest's EP group.

    Physical slots take precedence over logical ids when redundant or rebalanced
    physical expert slots are recorded, and any fused shared experts resident on
    the rank are included in its HBM-resident expert count.
    """

    if not isinstance(manifest, PlacementManifest):
        raise TypeError("manifest must be a PlacementManifest")
    ranks = tuple(ep_ranks)
    if not ranks:
        raise ValueError("ep_ranks must not be empty")
    if len(set(ranks)) != len(ranks):
        raise ValueError("ep_ranks must not contain duplicates")
    counts: dict[int, int] = {}
    for rank in ranks:
        _positive_int("ep_rank", rank, minimum=0)
        try:
            placement = manifest.by_rank(rank)
        except KeyError as exc:
            raise ValueError(f"manifest is missing EP rank {rank}") from exc
        if not placement.local_expert_ids and not placement.local_physical_expert_map:
            raise ValueError(f"rank {rank} carries no declared MoE expert ownership")
        layers = sorted(
            set(placement.local_expert_ids)
            | set(placement.local_physical_expert_map)
        )
        per_layer_counts = set()
        for layer in layers:
            routed_count = (
                len(placement.local_physical_expert_map[layer])
                if layer in placement.local_physical_expert_map
                else len(placement.local_expert_ids.get(layer, ()))
            )
            shared_count = len(placement.fused_shared_expert_ids.get(layer, ()))
            per_layer_counts.add(routed_count + shared_count)
        if len(per_layer_counts) != 1:
            raise ValueError(
                f"rank {rank} disagrees on resident expert count across MoE layers"
            )
        counts[rank] = next(iter(per_layer_counts))
    return counts
