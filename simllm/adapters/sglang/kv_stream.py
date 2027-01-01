"""Write down what a live SGLang scheduler does to its KV pool.

A scheduler of SGLang has three objects for its KV cache. The allocator hands out token slots,
or pages of them. The radix tree knows texts whose slots stay filled, and which of them a
running request still needs. The request pool has a row with the slots of every request that
runs. :class:`SglangKvStream` puts itself around the methods with which the scheduler changes
these three. It decides nothing. Every call that changes something becomes one or more
:class:`~simllm.core.KvCacheWork`, and the pages in it are the ones that the objects name:

==========================  ==================================================================
the scheduler               the operations
==========================  ==================================================================
gives a request a row       ``BIND_PREFIX`` for the pages that the tree had for it, and
                            ``TOUCH`` or ``RETAIN`` for each of them
evicts a leaf of the tree   ``EVICT``
places new tokens           ``RESERVE`` and ``ALLOCATE`` for new pages, ``WRITE`` for the
                            tokens
finds computed tokens in    ``RELEASE`` and ``FREE`` for the request's own pages, ``TOUCH`` or
the tree by now             ``RETAIN`` for those of the tree, which it uses from now on
takes a row away            ``RELEASE`` for all pages, and ``FREE`` for those that the tree
                            does not keep
retracts a request          the same, and ``RECOMPUTE`` for its tokens
==========================  ==================================================================

``RETAIN`` is for a page that somebody uses already, and ``TOUCH`` for one that only the tree
had. An operation never covers pages with different numbers of users. Where the pages of a
``WRITE`` or a ``BIND_PREFIX`` have different ones, it names none.

A page has the number that SGLang gives it; page 0 is its padding. ``placement_epoch`` counts
the scheduler passes that led to a step, from 1 on. What happens after a step, when requests
end, keeps the epoch of this step. Nothing says so if a pass finds no slots for a waiting
request; :attr:`SglangKvStream.refused` names it.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any

from simllm.adapters.layer_kv import KvRow
from simllm.core import KvCacheAction, KvCacheWork, KvPoolSpec

__all__ = ["SglangKvStep", "SglangKvStream", "put_around"]


@dataclass
class SglangKvStep:
    """What happened from one step to the next."""

    #: the operations with their names, in their order
    operations: list[tuple[str, KvCacheWork]] = field(default_factory=list)
    #: the tokens that the step computes
    rows: list[KvRow] = field(default_factory=list)


class SglangKvStream:
    """Follow the KV pool of one scheduler, which has not used it yet.

    Whoever owns the stream puts :meth:`plan` around the passes of the scheduler. The stream
    puts itself around everything else.
    """

    def __init__(self, scheduler: Any, pool: KvPoolSpec, dtype: str) -> None:
        self._pool = pool
        self._dtype = dtype
        self._size = pool.block_tokens
        self._names = tuple(map(str, range(pool.capacity_blocks + 1)))
        #: how many requests use a page
        self._users = [0] * len(self._names)
        self._count = 0
        #: the epoch of the last step, and that of the last operation
        self._last_step = self._epoch = 0
        self._in_pass = False
        self._now = SglangKvStep()
        #: the requests that the last pass wanted to add and found no slots for
        self.refused: tuple[str, ...] = ()
        #: the requests of a prefill batch whose new tokens have no pages yet
        self._joining: list[Any] = []
        #: the pages that the allocator gave out and that no request has yet
        self._given: list[int] = []
        #: what comes back to the allocator while one of our methods listens
        self._returned: list[list[int]] | None = None
        #: the requests that a pass has looked up since it put the queue in order
        self._tried: list[Any] = []

        self._allocator = scheduler.token_to_kv_pool_allocator
        self._tree = scheduler.tree_cache
        self._table = scheduler.req_to_token_pool
        for owner, name, hook in (
            (scheduler, "get_new_batch_prefill", self._prefill),
            (scheduler.policy, "calc_priority", self._sort),
            (self._tree, "match_prefix", self._look_up),
            (self._tree, "evict", self._evict),
            (self._tree, "cache_unfinished_req", self._share),
            (self._tree, "cache_finished_req", self._leave),
            (self._tree, "reset", self._flush),
            (self._table, "alloc", self._join),
            (self._allocator, "alloc", self._give),
            (self._allocator, "alloc_extend", self._give),
            (self._allocator, "alloc_decode", self._give),
            (self._allocator, "free", self._take_back),
            (self._allocator, "free_segment", self._take_back),
        ):
            put_around(owner, name, hook)

    # What the observer asks for

    def plan(self, method: Callable[..., Any], *args: Any, **named: Any) -> Any:
        """Let the scheduler make one pass, which returns the batch of the next step."""

        self._in_pass = True
        self.refused = ()
        try:
            plan = method(*args, **named)
            if plan.batch_to_run:
                self._place_joining()
                placed = {row.request_id for row in self._now.rows}
                self._place([req for req in plan.batch_to_run.reqs if req.rid not in placed], 1)
        finally:
            self._in_pass = False
        if self._given:
            raise RuntimeError(f"no request has the pages {self._given} that the allocator gave")
        return plan

    def take(self) -> SglangKvStep:
        """Return what happened since the last call; each step calls once."""

        step, self._now = self._now, SglangKvStep()
        self._last_step = self._epoch
        return step

    @property
    def pending(self) -> bool:
        """Whether something has happened since :meth:`take`."""

        return bool(self._now.operations)

    def pages(self) -> tuple[int, int]:
        """Return how many pages of the engine's own pool requests use, and how many wait."""

        free = self._allocator.available_size() // self._size
        kept = self._tree.evictable_size() // self._size
        return self._pool.capacity_blocks - free - kept, kept

    # Around the scheduler

    def _prefill(self, method: Callable[..., Any], *args: Any, **named: Any) -> Any:
        """The part of a pass that puts a prefill batch together."""

        self._tried.clear()
        plan = method(*args, **named)
        if plan.running_batch.batch_is_full:
            # only a request without room sets this mark after it was looked up
            self.refused = tuple(req.rid for req in self._tried if req.req_pool_idx is None)
        return plan

    def _sort(self, method: Callable[..., Any], *args: Any, **named: Any) -> Any:
        """The policy may look requests up to put the queue in order. That admits none."""

        result = method(*args, **named)
        self._tried.clear()
        return result

    # Around the request pool

    def _join(self, method: Callable[..., Any], reqs: list[Any]) -> Any:
        """The requests of a prefill batch get their rows, and with them what the tree has."""

        new = [req for req in reqs if req.req_pool_idx is None]
        rows = method(reqs)
        self._joining = list(reqs)
        for req in new:
            pages = self._to_pages(req.prefix_indices)
            if pages:
                references = self._same_count(pages)
                self._note(KvCacheAction.BIND_PREFIX, req, pages, references=references)
                self._use(req, pages)
        return rows

    # Around the tree

    def _look_up(self, method: Callable[..., Any], params: Any) -> Any:
        if params.req is not None:
            self._tried.append(params.req)
        return method(params)

    def _evict(self, method: Callable[..., Any], params: Any) -> Any:
        # after the slots of a prefill batch, this makes room for the requests that decode
        if self._given:
            self._place_joining()
        result, returned = self._listen(method, params)
        for pages in returned:
            self._lose(pages, "prefix-cache-capacity")
        return result

    def _share(self, method: Callable[..., Any], req: Any, **named: Any) -> Any:
        """The tree takes over the text of a request that goes on."""

        own = self._pages_of(req)
        result, returned = self._listen(method, req, **named)
        now = self._pages_of(req)
        changed = [index for index, page in enumerate(own) if now[index] != page]
        if changed:
            again = slice(changed[0], changed[-1] + 1)
            if [page for part in returned for page in part] != own[again]:
                raise RuntimeError(
                    f"request {req.rid!r} gave back {returned} in place of {own[again]}"
                )
            self._release(req, own[again], "duplicate-release")
            self._note(KvCacheAction.FREE, req, own[again], references=0, cause="duplicate-discard")
            self._use(req, now[again])
        return result

    def _leave(
        self,
        method: Callable[..., Any],
        req: Any,
        is_insert: bool = True,
        *,
        kv_len_to_handle: int,
        **named: Any,
    ) -> Any:
        """A request gives everything back: it has ended, or it has to start again."""

        pages = self._pages_of(req)
        named["kv_len_to_handle"] = kv_len_to_handle
        result, returned = self._listen(method, req, is_insert=is_insert, **named)
        ended = req.finished_reason is not None or _is_too_long(req)
        self._release(req, pages, "request-release" if ended else "preemption-release")
        back = {page for part in returned for page in part}
        whole = kv_len_to_handle // self._size if is_insert else 0
        again = [page for page in pages[:whole] if page in back]
        rest = [page for page in pages[whole:] if page in back]
        if self._tree.is_chunk_cache():
            again, rest, cause = [], again + rest, "uncached-discard"
        elif is_insert:
            cause = "partial-page-discard"
        else:
            cause = "uncached-discard" if ended else "preemption-discard"
        if len(again) + len(rest) != sum(map(len, returned)):
            raise RuntimeError(f"request {req.rid!r} gives back pages that it did not have")
        for part, why in ((again, "duplicate-discard"), (rest, cause)):
            if part:
                self._note(KvCacheAction.FREE, req, part, references=0, cause=why)
        if not ended:
            span = 0, req.kv_committed_len
            self._note(KvCacheAction.RECOMPUTE, req, (), span, cause="scheduler-recompute")
        return result

    def _flush(self, method: Callable[..., Any]) -> Any:
        """The tree forgets all texts."""

        if not self._tree.is_chunk_cache():
            pages = self._to_pages(self._tree.all_values_flatten())
            if pages:
                self._lose(pages, "prefix-cache-flush")
        return method()

    # Around the allocator

    def _give(self, method: Callable[..., Any], *args: Any, **named: Any) -> Any:
        slots = method(*args, **named)
        if slots is not None:
            size = self._size
            self._given += [slot // size for slot in slots.tolist() if slot % size == 0]
        return slots

    def _take_back(self, method: Callable[..., Any], slots: Any, **named: Any) -> Any:
        returned, self._returned = self._returned, None  # one of these methods calls the other
        try:
            result = method(slots, **named)
        finally:
            self._returned = returned
        if returned is not None:
            returned.append(list(dict.fromkeys(slot // self._size for slot in slots.tolist())))
        return result

    def _listen(
        self, method: Callable[..., Any], *args: Any, **named: Any
    ) -> tuple[Any, list[list[int]]]:
        """Call a method and return also the pages that came back to the allocator in it."""

        self._returned = []
        try:
            result = method(*args, **named)
            return result, self._returned
        finally:
            self._returned = None

    # From pages to operations

    def _to_pages(self, slots: Any) -> list[int]:
        return [slot // self._size for slot in slots[:: self._size].tolist()]

    def _pages_of(self, req: Any) -> list[int]:
        """Return the pages of a request in the order of its tokens."""

        return self._to_pages(self._table.req_to_token[req.req_pool_idx, : req.kv.kv_allocated_len])

    def _place_joining(self) -> None:
        joining, self._joining = self._joining, []
        if joining:
            self._place(joining, None)

    def _place(self, reqs: Iterable[Any], count: int | None) -> None:
        """Write down the new tokens of requests: ``count``, or all that they have not found."""

        size = self._size
        for req in reqs:
            end = req.kv_committed_len
            start = len(req.prefix_indices) if count is None else end - count
            pages = self._pages_of(req)
            first, last = -(-start // size), -(-end // size)
            new = pages[first:last]
            if new:
                given, self._given = self._given[: len(new)], self._given[len(new) :]
                if given != new:
                    raise RuntimeError(
                        f"request {req.rid!r} has the new pages {new}, but the allocator gave "
                        f"{given}"
                    )
                span = first * size, last * size
                self._note(KvCacheAction.RESERVE, req, (), span)
                for page in new:
                    self._users[page] = 1
                self._note(KvCacheAction.ALLOCATE, req, new, span, references=1)
            names = self._note(
                KvCacheAction.WRITE,
                req,
                pages,
                (start, end),
                references=self._same_count(pages),
                cause="scheduled-slot-write",
            )
            self._now.rows.append(KvRow(req.rid, start, end, names))

    def _same_count(self, pages: Iterable[int]) -> int | None:
        counts = {self._users[page] for page in pages}
        return counts.pop() if len(counts) == 1 else None

    def _runs(self, pages: Iterable[int]) -> list[tuple[int, list[int]]]:
        """Cut pages into runs with the same number of users."""

        runs: list[tuple[int, list[int]]] = []
        for page in pages:
            count = self._users[page]
            if not runs or runs[-1][0] != count:
                runs.append((count, []))
            runs[-1][1].append(page)
        return runs

    def _use(self, req: Any, pages: list[int]) -> None:
        for count, run in self._runs(pages):
            for page in run:
                self._users[page] += 1
            action = KvCacheAction.RETAIN if count else KvCacheAction.TOUCH
            self._note(action, req, run, references=count + 1)

    def _release(self, req: Any, pages: list[int], cause: str) -> None:
        for count, run in self._runs(reversed(pages)):
            for page in run:
                self._users[page] -= 1
            self._note(KvCacheAction.RELEASE, req, run, references=count - 1, cause=cause)

    def _lose(self, pages: list[int], cause: str) -> None:
        self._note(KvCacheAction.EVICT, None, pages, references=0, cause=cause)

    def _note(
        self,
        action: KvCacheAction,
        req: Any,
        pages: Iterable[int],
        span: tuple[int, int] | None = None,
        *,
        references: int | None = None,
        cause: str | None = None,
    ) -> tuple[str, ...]:
        """Write down one operation and return the names of its pages.

        Without a span it is about all tokens of its pages.
        """

        names = tuple(map(self._names.__getitem__, pages))
        start, end = span or (0, len(names) * self._size)
        self._epoch = max(self._epoch, self._last_step + self._in_pass)
        self._now.operations.append(
            (
                f"sglang-kv-{self._count:06d}-{action.value}",
                KvCacheWork(
                    action=action,
                    pool_id=self._pool.pool_id,
                    request_id=None if req is None else req.rid,
                    block_ids=names,
                    token_start=start,
                    token_end=end,
                    dtype=self._dtype,
                    placement_epoch=self._epoch,
                    reference_count=references,
                    cause=cause,
                ),
            )
        )
        self._count += 1
        return names


def _is_too_long(req: Any) -> bool:
    """Whether the scheduler gives a request up that finds no slots even without all others.

    It says so before it takes the slots away. Other marks for an end may still come before a
    retraction, and then the request waits again like any other one.
    """

    status = getattr(req.to_finish, "status_code", None)
    return status == HTTPStatus.INTERNAL_SERVER_ERROR


def put_around(owner: Any, name: str, hook: Callable[..., Any]) -> None:
    """Let ``hook`` stand around a method of one object; it gets the method first."""

    method = getattr(owner, name)

    @functools.wraps(method)
    def seen(*args: Any, **named: Any) -> Any:
        return hook(method, *args, **named)

    setattr(owner, name, seen)
