"""Which tokens each layer of a KV pool has written, while a step is under way.

A scheduler gives a request its blocks before the model runs, so the pool counts the new
tokens as written from then on. The layers write them later, one after the other, and a
request that shares a block with another one may read it in the same step. This class
keeps what the pool alone cannot say: how far every layer has come.

It holds no block state of its own. The ledger tells it which blocks a request holds in
token order, and it checks every access of a layer against that.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class _Commit:
    """The new tokens of one request, which every layer has to write once."""

    token_start: int
    token_end: int
    #: the next token of each layer
    cursors: list[int]
    #: how many layers have not written all of them
    open_layers: int


class LayerTraffic:
    """Check the reads and writes of single layers against the blocks that requests hold."""

    def __init__(self, num_layers: int, block_tokens: int) -> None:
        self.num_layers = num_layers
        self.block_tokens = block_tokens
        #: per request its blocks from the first token on, and the tokens in them
        self._held: dict[str, tuple[tuple[str, ...], int]] = {}
        self._commits: dict[str, _Commit] = {}
        #: per block that is being written, the tokens that each layer has in it
        self._partial: dict[str, list[int]] = {}

    def clone(self) -> LayerTraffic:
        """Return an independent copy."""

        copy = LayerTraffic(self.num_layers, self.block_tokens)
        copy._held = dict(self._held)
        copy._commits = {
            request_id: _Commit(
                commit.token_start,
                commit.token_end,
                list(commit.cursors),
                commit.open_layers,
            )
            for request_id, commit in self._commits.items()
        }
        copy._partial = {block_id: list(fill) for block_id, fill in self._partial.items()}
        return copy

    def commit(
        self,
        request_id: str,
        block_ids: tuple[str, ...],
        token_start: int,
        token_end: int,
    ) -> None:
        """Take over a request's blocks and the new tokens that its layers will write."""

        if request_id in self._commits:
            raise ValueError(
                f"request {request_id!r} gets new tokens while its layers still write; "
                f"{self._progress(request_id)}"
            )
        if len(block_ids) != -(-token_end // self.block_tokens):
            raise ValueError(
                f"request {request_id!r} holds {len(block_ids)} blocks for {token_end} "
                f"tokens; a pool with layers needs all blocks from the first token on"
            )
        first = token_start // self.block_tokens
        for block_id in block_ids[first:]:
            if block_id in self._partial:
                raise ValueError(
                    f"request {request_id!r} gets new tokens in block {block_id!r}, which "
                    "another request still writes"
                )
        self._held[request_id] = (block_ids, token_end)
        self._commits[request_id] = _Commit(
            token_start,
            token_end,
            [token_start] * self.num_layers,
            self.num_layers,
        )
        for index, block_id in enumerate(block_ids[first:], first):
            before = max(token_start - index * self.block_tokens, 0)
            self._partial[block_id] = [before] * self.num_layers

    def write(
        self,
        request_id: str,
        block_ids: tuple[str, ...],
        token_start: int,
        token_end: int,
        layer: int,
    ) -> None:
        """One layer writes a part of the new tokens."""

        self._require_layer(layer)
        commit = self._commits.get(request_id)
        if commit is None:
            raise ValueError(
                f"layer {layer} writes for request {request_id!r}, which has no new "
                "tokens left to write"
            )
        if token_start != commit.cursors[layer]:
            raise ValueError(
                f"layer {layer} of request {request_id!r} writes from token "
                f"{token_start}, but its next one is {commit.cursors[layer]}"
            )
        if token_end > commit.token_end:
            raise ValueError(
                f"layer {layer} of request {request_id!r} writes up to token {token_end}, "
                f"but the request has only {commit.token_end}"
            )
        self._require_held(request_id, block_ids, token_start, token_end, layer)
        size = self.block_tokens
        for index, block_id in enumerate(block_ids, token_start // size):
            self._partial[block_id][layer] = min(token_end - index * size, size)
        commit.cursors[layer] = token_end
        if token_end < commit.token_end:
            return
        commit.open_layers -= 1
        if commit.open_layers:
            return
        for block_id in self._held[request_id][0][commit.token_start // size :]:
            del self._partial[block_id]
        del self._commits[request_id]

    def read(
        self,
        request_id: str,
        block_ids: tuple[str, ...],
        token_start: int,
        token_end: int,
        layer: int,
    ) -> None:
        """One layer reads tokens that it has written, now or in an earlier step."""

        self._require_layer(layer)
        self._require_held(request_id, block_ids, token_start, token_end, layer)
        partial = self._partial
        if partial.keys().isdisjoint(block_ids):
            return
        size = self.block_tokens
        for index, block_id in enumerate(block_ids, token_start // size):
            fill = partial.get(block_id)
            if fill is not None and fill[layer] < min(token_end - index * size, size):
                raise ValueError(
                    f"layer {layer} of request {request_id!r} reads tokens of block "
                    f"{block_id!r} that this layer has not written yet"
                )

    def release(self, request_id: str) -> None:
        """Forget the blocks of a request that gives some of them back."""

        if request_id in self._commits:
            raise ValueError(
                f"request {request_id!r} releases blocks while its layers still write; "
                f"{self._progress(request_id)}"
            )
        self._held.pop(request_id, None)

    def require_complete(self) -> None:
        """Refuse to end a step in which a layer left out tokens."""

        for request_id in self._commits:
            raise ValueError(
                f"request {request_id!r} has new tokens that not every layer wrote; "
                f"{self._progress(request_id)}"
            )

    def _progress(self, request_id: str) -> str:
        commit = self._commits[request_id]
        layer = min(range(self.num_layers), key=commit.cursors.__getitem__)
        return (
            f"layer {layer} has written up to token {commit.cursors[layer]} of "
            f"{commit.token_end}"
        )

    def _require_layer(self, layer: int) -> None:
        if isinstance(layer, bool) or not isinstance(layer, int):
            raise TypeError("a KV layer must be an integer")
        if not 0 <= layer < self.num_layers:
            raise ValueError(f"the pool has {self.num_layers} layers, so none is {layer}")

    def _require_held(
        self,
        request_id: str,
        block_ids: tuple[str, ...],
        token_start: int,
        token_end: int,
        layer: int,
    ) -> None:
        held = self._held.get(request_id)
        if held is None:
            raise ValueError(
                f"layer {layer} names request {request_id!r}, which holds no blocks"
            )
        blocks, tokens = held
        if token_end > tokens:
            raise ValueError(
                f"layer {layer} of request {request_id!r} goes up to token {token_end}, "
                f"but the request has only {tokens}"
            )
        size = self.block_tokens
        if block_ids != blocks[token_start // size : -(-token_end // size)]:
            raise ValueError(
                f"layer {layer} of request {request_id!r} names other blocks for tokens "
                f"[{token_start}, {token_end}) than the pool gave to it"
            )


__all__ = ["LayerTraffic"]
