"""The declared collective form of an engine step.

A step's network traffic depends on two choices of the serving framework that
token counts do not show: how the tokens reach their experts, and whether the
tensor-parallel ranks split the tokens among themselves. The renderers used to
conclude from the presence of an expert group that a reducing all-to-all is
used. :class:`StepCollectiveForm` states both choices. Leaving the form out
keeps the old conclusion.

The all-gather exchange and the last two kinds of sequence parallelism follow
vLLM 0.27.1, where the all-gather is the default under data parallelism. They
take every engine to run as many tokens as this one (TRAF-95 owns unequal
engines). The rings are the repository's convention, not NCCL's choice.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from enum import Enum

from simllm.compute import ModelDims, routed_layers
from simllm.core import CollectiveWork


class ExpertExchange(str, Enum):
    """How the tokens of a step reach their experts and come back."""

    #: Every rank holds all tokens, and the outputs of its own experts are
    #: reduced over the tensor-parallel group: naive expert parallelism.
    TENSOR_REDUCTION = "tensor-reduction"
    #: A token travels to the owners of its experts, and each owner returns a
    #: finished vector: a reducing all-to-all.
    ALL_TO_ALL = "all-to-all"
    #: Every engine gathers the tokens of all engines, and a reduce-scatter
    #: returns the outputs.
    ALL_GATHER = "all-gather-reduce-scatter"


class SequenceParallelism(str, Enum):
    """Which part of a layer splits the tokens over the tensor-parallel group."""

    NONE = "none"
    #: The norms: every all-reduce becomes a reduce-scatter and an all-gather.
    NORM_REGION = "norm-region"
    #: The expert block, which gathers its output instead of reducing it.
    EXPERT_BLOCK = "expert-block"
    #: Everything from the attention output to the input of the next layer.
    DECODER_LAYER = "decoder-layer"


#: a dispatched token names each selected expert and its weight, 4 bytes each
ROUTING_BYTES_PER_SELECTED_EXPERT = 8


@dataclass(frozen=True)
class StepCollectiveForm:
    """The collectives that a step uses, declared instead of inferred.

    A routed model needs an ``expert_exchange`` and a dense one has none.
    ``routing_bytes_per_token`` travels with every token in the dispatch of the
    all-gather exchange; its default is a weight and an index per selected
    expert.
    """

    expert_exchange: ExpertExchange | None = None
    sequence_parallelism: SequenceParallelism = SequenceParallelism.NONE
    routing_bytes_per_token: int | None = None

    def __post_init__(self) -> None:
        if self.expert_exchange is not None:
            object.__setattr__(self, "expert_exchange", ExpertExchange(self.expert_exchange))
        object.__setattr__(
            self, "sequence_parallelism", SequenceParallelism(self.sequence_parallelism)
        )
        gathers = self.expert_exchange is ExpertExchange.ALL_GATHER
        if not gathers and self.sequence_parallelism in (
            SequenceParallelism.EXPERT_BLOCK,
            SequenceParallelism.DECODER_LAYER,
        ):
            raise ValueError(
                f"sequence parallelism over the {self.sequence_parallelism.value} is "
                "modeled for the all-gather exchange only; TRAF-96 owns the others"
            )
        routing = self.routing_bytes_per_token
        if routing is not None:
            if not gathers:
                raise ValueError("routing bytes belong to the all-gather exchange")
            if type(routing) is not int or routing < 0:
                raise ValueError("routing_bytes_per_token must be a nonnegative integer")

    @property
    def has_gathers(self) -> bool:
        """Whether the step contains all-gathers and reduce-scatters."""

        return (
            self.expert_exchange is ExpertExchange.ALL_GATHER
            or self.sequence_parallelism is not SequenceParallelism.NONE
        )

    def routing_bytes(self, dims: ModelDims) -> int:
        """What travels beside the vector of a token in the all-gather dispatch."""

        if self.routing_bytes_per_token is None:
            return ROUTING_BYTES_PER_SELECTED_EXPERT * dims.top_k
        return self.routing_bytes_per_token

    def exchange_ranks(self, ep_ranks: Sequence[int] | None) -> Sequence[int] | None:
        """The expert group whose members exchange tokens; a reduction has none."""

        return None if self.expert_exchange is ExpertExchange.TENSOR_REDUCTION else ep_ranks

    def check(
        self, dims: ModelDims, tp_ranks: Sequence[int], ep_ranks: Sequence[int] | None
    ) -> None:
        """Refuse a form that contradicts the model or the rank groups."""

        block = tuple(tp_ranks)
        group = () if ep_ranks is None else tuple(ep_ranks)
        exchange = self.expert_exchange
        if exchange is None and dims.num_experts > 0:
            raise ValueError("a model with experts needs an expert exchange in its form")
        if exchange is not None and dims.num_experts <= 0:
            raise ValueError(f"a dense model has no {exchange.value} exchange")
        if exchange is ExpertExchange.TENSOR_REDUCTION and group and set(group) != set(block):
            raise ValueError(
                f"the expert group {group} contradicts a reduction over the "
                f"tensor-parallel group {block}"
            )
        if exchange is ExpertExchange.ALL_TO_ALL and len(group) < 2:
            raise ValueError("the all-to-all exchange needs an expert group of two ranks")
        if exchange is ExpertExchange.ALL_GATHER:
            if len(group) <= len(block):
                raise ValueError(
                    "the all-gather exchange needs an expert group that spans at "
                    "least two engines"
                )
            if len(group) % len(block) or block not in _blocks(group, len(block)):
                raise ValueError(
                    f"the expert group {group} is not made of whole tensor-parallel "
                    f"blocks, one of which is {block}"
                )
        if self.sequence_parallelism is not SequenceParallelism.NONE and len(block) < 2:
            raise ValueError("sequence parallelism needs a tensor-parallel group of two ranks")

    def reject(self, **inputs: object) -> None:
        """Refuse inputs that a step with gathers does not model."""

        used = [
            name for name, value in inputs.items() if value is not None and value is not False
        ]
        if self.has_gathers and used:
            raise ValueError(
                f"{', '.join(used)} is not modeled for a step with all-gathers and "
                "reduce-scatters (TRAF-96)"
            )


@dataclass(frozen=True)
class StepCollective:
    """One collective of a step and its place in the layer.

    ``name`` starts with the group it runs in, ``tp-`` or ``ep-``. A collective
    runs after the computation of its layer unless ``before_compute`` is set.
    """

    layer: int
    name: str
    work: CollectiveWork
    before_compute: bool = False
    placement_epoch: int = 0


def _blocks(ranks: tuple[int, ...], width: int) -> tuple[tuple[int, ...], ...]:
    return tuple(ranks[start : start + width] for start in range(0, len(ranks), width))


def _ring(
    name: str, collective: str, groups: tuple[tuple[int, ...], ...], payload_bytes: int
) -> tuple[str, CollectiveWork]:
    return name, CollectiveWork(
        collective=collective,
        ranks=tuple(rank for group in groups for rank in group),
        payload_bytes=payload_bytes,
        algorithm_hint="ring",
        channel_hint=name.split("-", 1)[1],
        rank_groups=groups if len(groups) > 1 else (),
    )


def all_gather_collectives(
    dims: ModelDims,
    tp_ranks: Sequence[int],
    ep_ranks: Sequence[int],
    form: StepCollectiveForm,
    *,
    tokens: int,
    dispatch_bytes_per_element: int,
    combine_bytes_per_element: int,
) -> list[StepCollective]:
    """The collectives of a step with the all-gather exchange, in order.

    ``ep_ranks`` lists the tensor-parallel block of every engine. Without
    sequence parallelism, rank t of each engine exchanges all tokens with rank
    t of the others. Otherwise all ranks exchange, each with its share of the
    tokens, rounded up. The tensor-parallel collectives cover every engine's
    block, because the engines run in step and share the network.

    A dense layer exchanges nothing and reduces twice over its block. Decoder
    layers split the tokens only if they are routed. The layer after a split
    one gathers the hidden states, and the residual as well if it is dense, as
    the end of the model does. A shared expert adds no collective: its partial
    sums join those of the routed experts before their reduction, or every rank
    computes it whole for its own tokens.
    """

    width = len(tp_ranks)
    blocks = _blocks(tuple(ep_ranks), width)
    share = -(-tokens // width)
    vector_bytes = dims.hidden_size * dims.dtype_bytes
    split = form.sequence_parallelism in (
        SequenceParallelism.EXPERT_BLOCK,
        SequenceParallelism.DECODER_LAYER,
    )
    peers = (tuple(ep_ranks),) if split else tuple(zip(*blocks, strict=True))
    exchanged = share if split else tokens
    exchange = [
        _ring(
            "ep-dispatch",
            "all-gather",
            peers,
            exchanged
            * (dims.hidden_size * dispatch_bytes_per_element + form.routing_bytes(dims)),
        ),
        _ring(
            "ep-combine",
            "reduce-scatter",
            peers,
            exchanged * dims.hidden_size * combine_bytes_per_element,
        ),
    ]

    def tensor(name: str, collective: str, vectors: int) -> tuple[str, CollectiveWork]:
        return _ring(name, collective, blocks, vectors * vector_bytes)

    reductions = (
        [tensor("tp-attention", "all-reduce", tokens), tensor("tp-mlp", "all-reduce", tokens)]
        if width > 1
        else []
    )
    whole_layers = form.sequence_parallelism is SequenceParallelism.DECODER_LAYER
    if whole_layers:
        routed = [tensor("tp-attention-reduce-scatter", "reduce-scatter", share), *exchange]
    elif split:
        routed = [reductions[0], *exchange, tensor("tp-mlp-all-gather", "all-gather", share)]
    else:
        routed = [*reductions[:1], *exchange, *reductions[1:]]

    exchanging = frozenset(routed_layers(dims))
    collectives: list[StepCollective] = []
    for layer in range(dims.num_layers):
        is_routed = layer in exchanging
        if whole_layers and layer - 1 in exchanging:
            vectors = share if is_routed else 2 * share
            gather = tensor("tp-input-all-gather", "all-gather", vectors)
            collectives.append(StepCollective(layer, *gather, before_compute=True))
        collectives.extend(
            StepCollective(layer, *item) for item in (routed if is_routed else reductions)
        )
    if whole_layers and dims.num_layers - 1 in exchanging:
        # the hidden states and the residual are gathered together
        gather = tensor("tp-final-all-gather", "all-gather", 2 * share)
        collectives.append(StepCollective(dims.num_layers - 1, *gather))
    return collectives


def split_reductions(
    collectives: Iterable[StepCollective], share_bytes: int
) -> list[StepCollective]:
    """Replace every all-reduce by a reduce-scatter and an all-gather.

    ``share_bytes`` is what one rank keeps in between.
    """

    result = []
    for item in collectives:
        if item.work.collective != "all-reduce":
            result.append(item)
            continue
        for half in ("reduce-scatter", "all-gather"):
            work = replace(
                item.work,
                collective=half,
                payload_bytes=share_bytes,
                channel_hint=f"{item.work.channel_hint}-{half}",
            )
            result.append(replace(item, name=f"{item.name}-{half}", work=work))
    return result
