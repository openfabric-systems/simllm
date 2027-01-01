"""A second look at SGLang's own objects, which shares no code with the observer.

The witness patches SGLang's classes before a scheduler exists. After every pass and after
every step it notes the free pages of the allocator, the pages in the radix tree with the locks
of their nodes, and the pages in the row of every request. It also notes what each call to the
allocator gives out or takes back, and every retraction.

The operations of the KV stream come to it as plain rows. It plays them with a page table of
its own, and after each pass and step this table has to agree with what it noted.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any
from unittest import mock

#: the calls with which an allocator gives pages out, and those with which it takes them back
GIVES = ("alloc", "alloc_extend", "alloc_decode")
TAKES = ("free", "free_segment")


@dataclass(frozen=True)
class Look:
    """What SGLang's objects say at one moment."""

    free: frozenset[int]
    #: how often the node of each page in the tree is locked
    locks: dict[int, int] = field(default_factory=dict)
    rows: dict[str, list[int]] = field(default_factory=dict)


class Witness:
    """Play the operations of one scheduler and compare them with its objects."""

    def __init__(self, page_tokens: int, pool_tokens: int) -> None:
        self.size = page_tokens
        pages = frozenset(range(1, pool_tokens // page_tokens + 1))
        # what SGLang does
        self.requests: dict[str, Any] = {}
        self.after_step = Look(pages)
        self.after_pass: Look | None = None
        self.depth = 0
        self.given: list[int] = []
        self.returned: list[list[int]] = []
        self.retracted: list[tuple[str, int]] = []
        # the page table of the operations
        self.epoch = 0
        self.free, self.unused = set(pages), set()
        self.users: dict[int, int] = {}
        self.rows: dict[str, list[int | None]] = {}
        self.allocated: list[int] = []
        self.freed: list[list[int]] = []
        self.recomputed: list[tuple[str, int]] = []
        # what comes of it
        self.compared: Counter[str] = Counter()
        self.differences: list[str] = []

    # SGLang's side

    def patches(self) -> list[Any]:
        """Return the changes to SGLang's classes, which have to start before its scheduler."""

        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

        make_pool, join, leave = (
            BaseTokenToKVPoolAllocator.__init__, ReqToTokenPool.alloc, ReqToTokenPool.free
        )
        make_pass, end_step = Scheduler.get_next_batch_to_run, Scheduler.process_batch_result
        retract = Req.reset_for_retract

        def seen_make_pool(allocator: Any, *args: Any, **named: Any) -> None:
            make_pool(allocator, *args, **named)
            for name in (*GIVES, *TAKES, "free_group_end"):
                setattr(allocator, name, self.around(name, getattr(allocator, name)))

        def seen_join(table: Any, reqs: list[Any]) -> Any:
            rows = join(table, reqs)
            if rows is not None:
                self.requests.update((req.rid, req) for req in reqs)
            return rows

        def seen_leave(table: Any, req: Any) -> Any:
            del self.requests[req.rid]
            return leave(table, req)

        def seen_pass(scheduler: Any, *args: Any, **named: Any) -> Any:
            plan = make_pass(scheduler, *args, **named)
            look = self.look(scheduler)
            if plan.batch_to_run:
                self.after_pass = look
            else:
                self.compared["passes without a step"] += 1
                if look != self.after_step:
                    self.differences.append("a pass without a step changes something")
            return plan

        def seen_end(scheduler: Any, *args: Any, **named: Any) -> Any:
            result = end_step(scheduler, *args, **named)
            self.after_step = self.look(scheduler)
            return result

        def seen_retract(req: Any) -> Any:
            # all its tokens but the last one, which no step has computed yet
            computed = len(req.origin_input_ids) + len(req.output_ids) - 1
            self.retracted.append((req.rid, computed))
            return retract(req)

        return [
            mock.patch.object(BaseTokenToKVPoolAllocator, "__init__", seen_make_pool),
            mock.patch.object(ReqToTokenPool, "alloc", seen_join),
            mock.patch.object(ReqToTokenPool, "free", seen_leave),
            mock.patch.object(Scheduler, "get_next_batch_to_run", seen_pass),
            mock.patch.object(Scheduler, "process_batch_result", seen_end),
            mock.patch.object(Req, "reset_for_retract", seen_retract),
        ]

    def around(self, name: str, method: Callable[..., Any]) -> Callable[..., Any]:
        """Note what a call gives or takes, unless another one of these calls makes it."""

        def seen(*args: Any, **named: Any) -> Any:
            self.depth += 1
            try:
                result = method(*args, **named)
            finally:
                self.depth -= 1
            if self.depth == 0 and name in GIVES and result is not None:
                firsts = (slot for slot in result.tolist() if slot % self.size == 0)
                self.given += self.pages_of(firsts)
            elif self.depth == 0 and name in TAKES:
                pages = self.pages_of((args[0] if args else named["free_index"]).tolist())
                if pages:
                    self.returned.append(pages)
            return result

        return seen

    def pages_of(self, slots: Iterable[int]) -> list[int]:
        """Return the pages of some slots, each of them once and in their order."""

        return list(dict.fromkeys(slot // self.size for slot in slots))

    def look(self, scheduler: Any) -> Look:
        allocator = scheduler.token_to_kv_pool_allocator
        table = scheduler.req_to_token_pool.req_to_token
        core = getattr(scheduler.tree_cache, "tree_core", None)
        nodes = [] if core is None else list(core.root_node.children.values())
        locks: dict[int, int] = {}
        while nodes:
            node = nodes.pop()
            nodes.extend(node.children.values())
            kept = node.component_data[0]
            locks.update(dict.fromkeys(self.whole_pages(kept.value), kept.lock_ref))
        return Look(
            free=frozenset(allocator.free_pages.tolist() + allocator.release_pages.tolist()),
            locks=locks,
            rows={
                name: self.whole_pages(table[req.req_pool_idx, : req.kv.kv_allocated_len])
                for name, req in self.requests.items()
            },
        )

    def whole_pages(self, slots: Any) -> list[int]:
        """Return the pages of a text. Within a page the slots have to follow each other."""

        pages = (slots[:: self.size] // self.size).tolist()
        if self.size > 1:
            wanted = [page * self.size + place for page in pages for place in range(self.size)]
            if slots.tolist() != wanted[: len(slots)]:
                self.differences.append("the slots of a page do not follow each other")
        return pages

    # the operations' side

    def see(self, rows: list[tuple]) -> None:
        """Play the operations that one step brings.

        The first ones come from the end of the step before, whose epoch they have.
        """

        late = [row for row in rows if row[0] <= self.epoch]
        if rows[: len(late)] != late:
            self.differences.append(f"epoch {self.epoch} comes back later")
        self.play(late)
        self.compare("steps", self.after_step)
        new = rows[len(late) :]
        if new:
            self.play(new)
            self.compare("passes", self.after_pass)
            self.epoch = new[-1][0]

    def play(self, rows: list[tuple]) -> None:
        for _, action, request, pages, start, end, _, cause in rows:
            if action == "allocate":
                self.move(action, pages, self.free)
                self.use(request, pages)
                self.allocated += pages
            elif action == "touch":
                self.move(action, pages, self.unused)
                self.use(request, pages)
            elif action == "retain":
                if not all(page in self.users for page in pages):
                    self.differences.append("a retain of a page that nobody uses")
                self.use(request, pages)
            elif action == "release":
                self.let_go(request, pages, leaves=cause != "duplicate-release")
            elif action in ("free", "evict"):
                self.move(action, pages, self.unused)
                self.free.update(pages)
                self.freed.append(list(pages))
            elif action == "recompute":
                self.recomputed.append((request, end - start))

    def move(self, action: str, pages: Iterable[int], place: set[int]) -> None:
        if not place.issuperset(pages):
            self.differences.append(f"{action} of a page that is somewhere else")
        place.difference_update(pages)

    def use(self, request: str, pages: Iterable[int]) -> None:
        """A request gets pages: in the gaps of its row if it has any, otherwise at its end."""

        for page in pages:
            self.users[page] = self.users.get(page, 0) + 1
        row = self.rows.setdefault(request, [])
        gaps = [index for index, page in enumerate(row) if page is None]
        if gaps:
            for index, page in zip(gaps, pages):
                row[index] = page
        else:
            row += pages

    def let_go(self, request: str, pages: Iterable[int], *, leaves: bool) -> None:
        row = self.rows[request]
        places = {page: index for index, page in enumerate(row)}
        for page in pages:
            row[places[page]] = None
            self.users[page] -= 1
            if not self.users[page]:
                del self.users[page]
                self.unused.add(page)
        if leaves and not any(page is not None for page in row):
            del self.rows[request]

    def compare(self, moment: str, look: Look | None) -> None:
        """Hold the page table against SGLang's objects."""

        self.compared[moment] += 1
        if look is None:
            self.differences.append("operations of a pass that nobody saw")
            return
        unlocked = {page for page, locks in look.locks.items() if not locks}
        for what, same in (
            ("the free pages", self.free == look.free),
            ("the pages that nobody uses", self.unused == unlocked),
            (
                "the users of a page",
                all(count == look.locks.get(page, 1) for page, count in self.users.items()),
            ),
            ("the pages of a request", self.rows == look.rows),
        ):
            if not same:
                self.differences.append(f"{what} after {self.compared[moment]} {moment}")

    def answer(self) -> dict[str, Any]:
        return {
            "compared": dict(self.compared),
            "differences": self.differences[:10],
            "pages_given": len(self.given),
            "pages_given_are_those_allocated": self.given == self.allocated,
            "calls_that_give_pages_back": len(self.returned),
            "each_of_them_is_one_operation": self.returned == self.freed,
            "retractions": len(self.retracted),
            "each_of_them_is_one_recompute": self.retracted == self.recomputed,
        }
