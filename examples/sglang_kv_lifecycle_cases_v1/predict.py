"""Compute every number in expectations.json without SGLang and without this repository's code.

    python predict.py

computes all of them again and compares them. A small model of SGLang's scheduler, which
serves who came first, of its radix tree and of its slot allocator plays the requests of a
cell and writes down every KV operation. The requests, the time of a step and what the KV
statistics have to say are those of the study of vLLM, so this model builds on the frozen one
of that study, which also predicts what vLLM does in the new cells.

It leaves out what no cell uses: priorities, looking for the longest prefix first, steps that
overlap, tiers behind the GPU, several ranks and models with more than one kind of KV cache.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType


def _model_of_vllm() -> ModuleType:
    """Load the frozen model of the study of vLLM, which lies beside this one."""

    name = "vllm_kv_lifecycle_cases_v1_predict"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "vllm_kv_lifecycle_cases_v1" / "predict.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


vllm = _model_of_vllm()
ceil_div, digest = vllm.ceil_div, vllm.digest

#: SGLang keeps room for the outputs of the requests that run. It counts on this share of what
#: they may still say, at most so many tokens of one request, and on less after every step.
FIRST_SHARE = 0.7
SMALLEST_SHARE = FIRST_SHARE * 0.14
SHARE_STEP = (FIRST_SHARE - SMALLEST_SHARE) / 600
MOST_OUTPUTS = 4096
#: so many tokens of prompts go into one prefill batch
MOST_PREFILL_TOKENS = 16384
#: a retraction makes room for so many steps of the requests that stay
STEPS_AFTER_RETRACTION = 20


# The cells


def landed() -> dict:
    """Return the frozen numbers of the study of vLLM: its cells, models, GPUs and gaps."""

    path = Path(vllm.__file__).with_name("expectations.json")
    return json.loads(path.read_text(encoding="utf-8"))


def workload_of(frozen: dict, name: str) -> dict:
    """Return the requests of a workload and the limits of the engine that gets them.

    Most workloads are those of a cell of the study of vLLM, some of them with other limits.
    """

    given = dict(frozen["workloads"][name])
    if "like" not in given:
        return given
    cell = landed()["cells"][given.pop("like")]
    engine = cell["engine"]
    budget = engine["budget"] if engine["chunked"] else None
    return {
        "model": cell["model"],
        "gpu": cell["gpu"],
        "pool_tokens": (engine["num_blocks"] - 1) * engine["block_tokens"],
        "keeps_texts": engine["prefix_caching"],
        "max_requests": engine["max_requests"],
        "chunk_tokens": engine["long_prefill_threshold"] or budget,
        "context_length": engine["max_model_len"],
        "requests": cell["workload"],
        **given,
    }


def for_sglang(frozen: dict, name: str) -> dict:
    """Return a cell with the settings of SGLang."""

    cell = frozen["cells"][name]
    work = workload_of(frozen, cell["workload"])
    return {
        "model": work["model"],
        "gpu": work["gpu"],
        "engine": {
            "page_tokens": cell["page_tokens"],
            "pool_tokens": work["pool_tokens"],
            "radix_cache": work["keeps_texts"],
            "max_requests": work["max_requests"],
            "max_prefill_tokens": MOST_PREFILL_TOKENS,
            "chunk_tokens": work["chunk_tokens"],
            "mixed_chunk": cell["mixed_chunk"],
            "context_length": work["context_length"],
        },
        "workload": work["requests"],
    }


def for_vllm(frozen: dict, name: str) -> dict:
    """Return the same cell with the settings of vLLM, and its requests one by one."""

    cell = frozen["cells"][name]
    given, size = frozen["workloads"][cell["workload"]], cell["page_tokens"]
    if given.keys() == {"like"}:
        theirs = landed()["cells"][given["like"]]
        if theirs["engine"]["block_tokens"] != size:
            raise ValueError(f"the study of vLLM has no cell like {name!r}")
        return {key: theirs[key] for key in ("model", "gpu", "engine", "workload")}
    work = workload_of(frozen, cell["workload"])
    return {
        "model": work["model"],
        "gpu": work["gpu"],
        "engine": {
            "block_tokens": size,
            "num_blocks": work["pool_tokens"] // size + 1,
            "budget": work["chunk_tokens"],
            "max_requests": work["max_requests"],
            "prefix_caching": work["keeps_texts"],
            "chunked": True,
            "long_prefill_threshold": 0,
            "max_model_len": work["context_length"],
        },
        "workload": {"kind": "listed", "requests": expand(work["requests"], landed()["gaps"])},
    }


def expand(workload: dict, gaps: list[int]) -> list[dict]:
    """Return the requests of a workload, as the model of vLLM does for its own ones."""

    if workload["kind"] == "waves":
        return _waves(workload)
    return vllm.expand(workload, gaps)


def _waves(workload: dict) -> list[dict]:
    """Some requests arrive at once, and after some time the next ones.

    Those of a wave share the start of their prompts. The private tokens are listed in the
    order of the requests of a wave.
    """

    private, shared = workload["private_tokens"], workload["shared_tokens"]
    size = len(private)
    return [
        {
            "name": f"w{index:02d}",
            "prompt": (vllm.text(1000 + index // size, shared) if shared else [])
            + vllm.text(1500 + index, private[index % size]),
            "outputs": workload["outputs"],
            "at_ps": index // size * workload["gap_ps"],
        }
        for index in range(workload["waves"] * size)
    ]


def common(ours: list[int], theirs: list[int]) -> int:
    """Return how many tokens two texts share from their start."""

    low, high = 0, min(len(ours), len(theirs))
    if ours[:high] == theirs[:high]:
        return high
    while high - low > 1:
        middle = (low + high) // 2
        if ours[low:middle] == theirs[low:middle]:
            low = middle
        else:
            high = middle
    return low


# The pages


class Pages:
    """The pages of a pool, numbered from 1, and what the statistics want to know of them.

    A page is used while a request holds it. After that it is cached until it is given back.
    With ``sorts`` the pages that come back together are put in order first.
    """

    def __init__(self, count: int, size: int, sorts: bool) -> None:
        self.size = size
        self.sorts = sorts
        self.free: deque[int] = deque(range(1, count + 1))
        self.held_back: list[int] | None = None
        self.references = [0] * (count + 1)
        self.tokens = [0] * (count + 1)
        self.allocated_at = [0] * (count + 1)
        self.used_at = [0] * (count + 1)
        self.released_at = [0] * (count + 1)
        self.evicted: list[dict] = []
        self.used = self.cached = self.used_tokens = 0

    def take(self, count: int, now: int) -> tuple[int, ...]:
        if count > len(self.free):
            raise RuntimeError("the pool has no free pages left")
        pages = tuple(self.free.popleft() for _ in range(count))
        for page in pages:
            self.references[page] = 1
            self.tokens[page] = 0
            self.allocated_at[page] = self.used_at[page] = self.released_at[page] = now
        self.used += count
        return pages

    def fill(self, page: int, tokens: int) -> None:
        self.used_tokens += tokens - self.tokens[page]
        self.tokens[page] = tokens

    def hold(self, pages: Iterable[int], now: int) -> None:
        for page in pages:
            if self.references[page] == 0:
                self.cached -= 1
                self.used += 1
                self.used_tokens += self.tokens[page]
            self.references[page] += 1
            self.used_at[page] = now

    def let_go(self, pages: Iterable[int], now: int) -> None:
        for page in pages:
            self.references[page] -= 1
            self.released_at[page] = now
            if self.references[page] == 0:
                self.used -= 1
                self.cached += 1
                self.used_tokens -= self.tokens[page]

    def give_back(self, pages: Iterable[int]) -> None:
        """Free pages that nobody holds.

        Single tokens go to the end of the line. Larger pages go to its front, and the next
        request gets them first.
        """

        pages = list(pages)
        self.cached -= len(pages)
        if self.held_back is not None:
            self.held_back += pages
        elif self.size == 1:
            self.free.extend(pages)
        else:
            self.free.extendleft(reversed(sorted(pages) if self.sorts else pages))

    def hold_back(self) -> None:
        """Collect what is given back while the requests of a step end."""

        self.held_back = []

    def end_of_step(self) -> None:
        pages, self.held_back = self.held_back, None
        self.cached += len(pages)
        self.give_back(pages)

    def evict(self, pages: tuple[int, ...], now: int) -> None:
        for page in pages:
            self.evicted.append(
                {
                    "age": now - self.released_at[page],
                    "idle": now - self.used_at[page],
                    "lifetime": now - self.allocated_at[page],
                }
            )
        self.give_back(pages if self.size == 1 else sorted(pages))

    def occupancy(self) -> tuple[int, int, int]:
        return self.used, self.cached, self.used_tokens


# The radix tree


class Node:
    """A piece of text with its pages. ``used`` orders the nodes by their last lookup."""

    __slots__ = ("children", "key", "locks", "pages", "parent", "used")

    def __init__(
        self, parent: Node | None, key: list[int], pages: tuple[int, ...], used: float
    ) -> None:
        self.parent, self.key, self.pages, self.used = parent, key, pages, used
        self.children: dict[tuple[int, ...], Node] = {}
        self.locks = 0


class Tree:
    """Texts that start alike share the nodes of what they have in common."""

    def __init__(self, size: int, newest_first: bool, by_pages: bool) -> None:
        self.size = size
        self.newest_first, self.by_pages = newest_first, by_pages
        self.ticks = 0
        self.root = Node(None, [], (), 0)
        #: how many tokens are in nodes that no request locks
        self.evictable = 0

    def tick(self) -> int:
        self.ticks += 1
        return self.ticks

    def name(self, text: list[int]) -> tuple[int, ...]:
        """A node finds its child by the first page of the child's text."""

        return tuple(text[: self.size])

    def split(self, node: Node, tokens: int) -> Node:
        """Cut a node in two and return the upper part."""

        pages = tokens // self.size
        upper = Node(node.parent, node.key[:tokens], node.pages[:pages], self.tick())
        upper.locks = node.locks
        upper.parent.children[self.name(upper.key)] = upper
        node.parent, node.key, node.pages = upper, node.key[tokens:], node.pages[pages:]
        node.used = self.tick()
        upper.children[self.name(node.key)] = node
        return upper

    def follow(self, text: list[int], *, insert: bool) -> tuple[Node, int]:
        """Return the node where the known start of a text ends, and how long this start is."""

        node, known = self.root, 0
        while known < len(text):
            child = node.children.get(self.name(text[known : known + self.size]))
            if child is None:
                break
            if insert:
                child.used = self.tick()
            same = common(child.key, text[known : known + len(child.key)])
            same = same // self.size * self.size
            known += same
            if same < len(child.key):
                return self.split(child, same), known
            node = child
        return node, known

    def match(self, text: list[int]) -> tuple[Node, tuple[int, ...]]:
        """Return the last node of the longest known start of a text, and all its pages."""

        text = text[: len(text) // self.size * self.size]
        if not text:
            return self.root, ()
        last, _ = self.follow(text, insert=False)
        node, now, pages = last, float(self.tick()), []
        while node is not None:
            node.used = now
            now -= 0.00001
            pages.append(node.pages)
            node = node.parent
        return last, tuple(page for part in reversed(pages) for page in part)

    def insert(self, text: list[int], pages: tuple[int, ...]) -> int:
        """Add a text of whole pages and return how many of its tokens were known before."""

        self.root.used = self.tick()
        node, known = self.follow(text, insert=True)
        if known < len(text):
            leaf = Node(node, text[known:], pages[known // self.size :], self.tick())
            node.children[self.name(leaf.key)] = leaf
            self.evictable += len(leaf.key)
        return known

    def lock(self, node: Node, by: int) -> None:
        """Lock a node and everything above it for one more request, or for one less."""

        while node is not self.root:
            if not node.locks:
                self.evictable -= len(node.key)
            node.locks += by
            if not node.locks:
                self.evictable += len(node.key)
            node = node.parent

    def cut(self, leaf: Node, kept: int) -> Node:
        """Take the last pages from a leaf."""

        tokens = kept * self.size
        end = Node(None, leaf.key[tokens:], leaf.pages[kept:], leaf.used)
        leaf.key, leaf.pages = leaf.key[:tokens], leaf.pages[:kept]
        self.evictable -= len(end.key)
        return end

    def evict(self, tokens: int) -> list[Node]:
        """Remove leaves that no request locks, the least recently used one first."""

        first = max if self.newest_first else min
        leaves, open_nodes = [], [self.root]
        while open_nodes:
            node = open_nodes.pop()
            open_nodes.extend(node.children.values())
            if not node.children and not node.locks and node is not self.root:
                leaves.append(node)
        gone: list[Node] = []
        while tokens > 0 and leaves:
            node = first(leaves, key=lambda leaf: leaf.used)
            kept = (len(node.key) - tokens) // self.size
            if self.by_pages and kept > 0:
                gone.append(self.cut(node, kept))
                break
            leaves.remove(node)
            gone.append(node)
            tokens -= len(node.key)
            self.evictable -= len(node.key)
            parent = node.parent
            del parent.children[self.name(node.key)]
            if not parent.children and not parent.locks and parent is not self.root:
                leaves.append(parent)
        return gone


# The scheduler


@dataclass(eq=False)
class Request(vllm.Request):
    prompt: int = 0
    pages: tuple[int, ...] = ()
    #: how many of its first tokens are in the tree, and the node where they end
    shared: int = 0
    node: Node | None = None
    ended: bool = False

    __eq__ = object.__eq__
    __hash__ = object.__hash__


@dataclass
class Budget:
    """What one prefill batch may still take."""

    #: tokens that are spoken for, with the outputs to come and without them
    spoken_for: float
    spoken_for_now: float
    prompt: int
    chunk: int | None


Rows = list[tuple[Request, int, int]]


class Engine(vllm.Engine):
    """Play the requests of a cell, one scheduler pass after the other.

    Three wrong variants show what the cells can tell apart. With ``newest_first`` the tree
    evicts first what was looked up last. With ``by_pages`` an eviction takes no more pages of
    a leaf than it needs, as vLLM would. With ``takes_the_last`` a retraction takes the request
    that joined the others last, as vLLM does.
    """

    def __init__(
        self,
        cell: dict,
        requests: list[dict],
        clockwork: vllm.Clockwork,
        *,
        newest_first: bool = False,
        by_pages: bool = False,
        takes_the_last: bool = False,
    ) -> None:
        settings = cell["engine"]
        size = settings["page_tokens"]
        pool = {"block_tokens": size, "num_blocks": 1, "prefix_caching": False}
        super().__init__({"engine": pool}, requests, clockwork)
        self.settings = settings
        # without its radix tree SGLang gives pages back in another way, which sorts them
        self.pool = Pages(settings["pool_tokens"] // size, size, sorts=not settings["radix_cache"])
        self.tree = Tree(size, newest_first, by_pages) if settings["radix_cache"] else None
        self.takes_the_last = takes_the_last
        self.share = FIRST_SHARE
        #: the batch that decodes. Requests that have ended leave it at the next decode pass.
        self.batch: list[Request] = []
        self.full = False
        self.last_prefill: list[Request] = []
        self.chunked: Request | None = None
        self.decoding: set[Request] = set()
        self.epoch = 0
        self.operations: list[tuple] = []
        self.evicted_nodes = 0
        self.computed_twice = 0
        #: what the prefill batches say of themselves: tokens in whole pages, those of requests
        #: that had been retracted once more, and what each request found at first
        self.prefilled = {False: 0, True: 0}
        self.found_at_first: dict[str, int] = {}

    # KV operations

    def note(
        self,
        action: str,
        request: Request | None,
        pages: tuple[int, ...],
        span: tuple[int, int] | None = None,
        references: int | None = None,
        cause: str | None = None,
    ) -> None:
        """Write down one KV operation. Without a span it is about all tokens of its pages."""

        start, end = span or (0, len(pages) * self.size)
        name = None if request is None else request.name
        self.operations.append((self.epoch, action, name, pages, start, end, references, cause))

    def same_count(self, pages: tuple[int, ...]) -> int | None:
        counts = {self.pool.references[page] for page in pages}
        return counts.pop() if len(counts) == 1 else None

    def runs(self, pages: Iterable[int]) -> list[tuple[int, tuple[int, ...]]]:
        """Cut pages into runs with the same number of references."""

        runs: list[tuple[int, list[int]]] = []
        for page in pages:
            count = self.pool.references[page]
            if not runs or runs[-1][0] != count:
                runs.append((count, []))
            runs[-1][1].append(page)
        return [(count, tuple(run)) for count, run in runs]

    def hold(self, request: Request, pages: tuple[int, ...]) -> None:
        for count, run in self.runs(pages):
            self.pool.hold(run, self.now)
            self.note("retain" if count else "touch", request, run, references=count + 1)

    def let_go(self, request: Request, pages: tuple[int, ...], cause: str) -> None:
        for count, run in self.runs(reversed(pages)):
            self.pool.let_go(run, self.now)
            self.note("release", request, run, references=count - 1, cause=cause)

    def free(self, request: Request, pages: tuple[int, ...], cause: str) -> None:
        if pages:
            self.pool.give_back(pages)
            self.note("free", request, pages, references=0, cause=cause)

    def make_room(self, tokens: int) -> None:
        """Evict what is missing for so many free tokens."""

        missing = tokens - len(self.pool.free) * self.size
        if missing <= 0 or self.tree is None:
            return
        for node in self.tree.evict(missing):
            self.evicted_nodes += 1
            self.pool.evict(node.pages, self.now)
            self.note("evict", None, node.pages, references=0, cause="prefix-cache-capacity")

    def place(self, rows: Rows, *, decode: bool) -> None:
        """Give the rows of a batch the pages of their new tokens.

        With pages of several tokens the scheduler wants a page to spare for every request, and
        in a decode batch it wants a page for every request even if none needs one.
        """

        size = self.size
        wanted = 0 if decode and size > 1 else sum(new for _, _, new in rows)
        self.make_room(wanted + (len(rows) * size if size > 1 else 0))
        for request, computed, new in rows:
            first, end = ceil_div(computed, size), ceil_div(computed + new, size)
            if first < end:
                span = first * size, end * size
                self.note("reserve", request, (), span)
                pages = self.pool.take(end - first, self.now)
                self.note("allocate", request, pages, span, 1)
                request.pages += pages
            span = computed, computed + new
            count = self.same_count(request.pages)
            self.note("write", request, request.pages, span, count, "scheduled-slot-write")

    def put_into_tree(self, request: Request) -> None:
        """Let others find what a running request has computed.

        If the tree has some of it by now, the request takes the tree's pages and gives back
        its own.
        """

        if self.tree is None:
            return
        size = self.size
        whole = request.computed // size * size
        text = request.tokens[:whole]
        known = self.tree.insert(text, request.pages[: whole // size])
        node, pages = self.tree.match(text)
        if known > request.shared:
            self.computed_twice += known - request.shared
            again = slice(request.shared // size, known // size)
            own = request.pages[again]
            self.let_go(request, own, "duplicate-release")
            self.free(request, own, "duplicate-discard")
            self.hold(request, pages[again])
            request.pages = pages[: known // size] + request.pages[known // size :]
        self.tree.lock(request.node, -1)
        self.tree.lock(node, 1)
        request.node, request.shared = node, whole

    def leave(self, request: Request, *, ended: bool) -> None:
        """Take all pages from a request. The tree keeps the text of one that has ended."""

        size, pages = self.size, request.pages
        known = whole = request.shared
        if ended and self.tree is not None:
            whole = request.computed // size * size
            known = self.tree.insert(request.tokens[:whole], pages[: whole // size])
            self.computed_twice += known - request.shared
        self.let_go(request, pages, "request-release" if ended else "preemption-release")
        again = pages[request.shared // size : known // size]
        self.free(request, again, "duplicate-discard")
        if self.tree is None:
            cause = "uncached-discard"
        else:
            cause = "partial-page-discard" if ended else "preemption-discard"
            self.tree.lock(request.node, -1)
        self.free(request, pages[whole // size :], cause)
        request.pages, request.shared, request.node = (), 0, None

    # one pass of the scheduler

    def pass_over(self) -> Rows:
        """Decide what the next step computes: a prefill batch if there is one, else a decode."""

        self.epoch = len(self.steps) + 1
        if self.chunked is not None:
            self.put_into_tree(self.chunked)
        last, self.last_prefill = self.last_prefill, []
        kept = [item for item in last if not item.ended and item is not self.chunked]
        if len(kept) < len(last):
            self.full = False
        if kept:
            self.full = self.full and bool(self.batch)
            self.batch = self.batch + kept
        rows = self.prefill()
        if rows:
            self.last_prefill = [request for request, _, _ in rows]
            return rows
        return self.decode()

    def left(self, spoken_for: float) -> float:
        """Return the tokens that are free, or could be after an eviction, for new requests."""

        evictable = self.tree.evictable if self.tree is not None else 0
        return len(self.pool.free) * self.size + evictable - spoken_for

    def charge(self, budget: Budget, request: Request, tokens: int, outputs: int) -> None:
        tokens = ceil_div(tokens, self.size) * self.size
        self.prefilled[request.preemptions > 0] += tokens
        budget.spoken_for += tokens + outputs + self.size
        budget.spoken_for_now += tokens + self.size
        budget.prompt -= tokens
        if budget.chunk is not None:
            budget.chunk -= tokens

    def prefill(self) -> Rows:
        settings, chunked = self.settings, self.chunked
        if chunked is None and (self.full or not self.waiting):
            return []
        room = settings["max_requests"] - max(len(self.batch), len(self.running))
        if chunked is None and room <= 0:
            self.full = True
            return []
        mixed = settings["mixed_chunk"] and settings["chunk_tokens"] is not None
        beside = len(self.batch) if mixed else 0
        to_come = [
            min(item.outputs - item.sampled, MOST_OUTPUTS) * self.share for item in self.batch
        ]
        budget = Budget(
            spoken_for=beside + sum(to_come),
            spoken_for_now=beside,
            prompt=settings["max_prefill_tokens"] - beside,
            chunk=None if settings["chunk_tokens"] is None else settings["chunk_tokens"] - beside,
        )
        rows: Rows = []
        if chunked is not None:
            most = min(budget.chunk, int(self.left(budget.spoken_for)))
            most = most if most > 0 else budget.chunk
            wanted = len(chunked.tokens) - chunked.computed
            new = min(wanted, most)
            rows.append((chunked, chunked.computed, new))
            if new == wanted:
                self.chunked = None
            outputs = min(chunked.outputs, MOST_OUTPUTS) if new == wanted else 0
            self.charge(budget, chunked, new, outputs)
        for request in list(self.waiting):
            if len(rows) >= room:
                self.full = True
            if self.full:
                break
            verdict = self.add(request, rows, budget)
            if verdict == "no token":
                self.full = True
            if verdict != "go on":
                break
        if not rows:
            return []
        self.place(rows, decode=False)
        self.decoding = set()
        if mixed and self.batch:
            more = [(item, item.computed, 1) for item in self.batch if not item.ended]
            if more:
                self.place(more, decode=True)
            self.decoding = {request for request, _, _ in more}
            self.batch = []
            rows += more
        return rows

    def add(self, request: Request, rows: Rows, budget: Budget) -> str:
        """Put a waiting request into the prefill batch if there is room for it."""

        size, tree = self.size, self.tree
        node, pages = None, ()
        if tree is not None:
            node, pages = tree.match(request.tokens[:-1])
        found = len(pages) * size
        wanted = len(request.tokens) - found
        whole = ceil_div(wanted, size) * size
        needed = wanted + min(max(request.outputs - request.sampled, 0), MOST_OUTPUTS) + size
        fits = needed < self.left(budget.spoken_for)
        if fits and budget.chunk is None and rows and whole >= budget.prompt:
            return "other"
        if fits and tree is not None:
            # what this request finds cannot be evicted for it any more
            tree.lock(node, 1)
            fits = needed < self.left(budget.spoken_for)
            if not fits:
                tree.lock(node, -1)
        if not fits:
            self.refusals += 1
            if request.denied_at is None:
                request.denied_at = self.now
            return "no token"
        new, outputs = wanted, min(request.outputs, MOST_OUTPUTS)
        if budget.chunk is not None and whole > budget.chunk:
            new, outputs = budget.chunk // size * size, 0
            if new <= 0:
                if tree is not None:
                    tree.lock(node, -1)
                return "other"
            self.chunked = request
        self.waiting.remove(request)
        self.admit(request, found)
        if pages:
            self.note("bind-prefix", request, pages, references=self.same_count(pages))
            self.hold(request, pages)
        request.node, request.pages, request.shared = node, pages, found
        self.found_at_first.setdefault(request.name, found)
        rows.append((request, found, new))
        self.charge(budget, request, new, outputs)
        if self.left(budget.spoken_for) <= 0 or self.left(budget.spoken_for_now) <= 0:
            return "no token"
        if budget.prompt <= 0 or (budget.chunk is not None and budget.chunk <= 0):
            return "other"
        return "go on"

    def fits(self, batch: list[Request]) -> bool:
        """Say whether every request can have one more token. Evict if that helps."""

        tokens = self.size * sum(item.computed % self.size == 0 for item in batch)
        self.make_room(tokens)
        return len(self.pool.free) * self.size >= tokens

    def decode(self) -> Rows:
        before = len(self.batch)
        self.batch = [item for item in self.batch if not item.ended]
        if not self.batch:
            self.full = False
            return []
        if self.fits(self.batch):
            self.share = max(self.share - SHARE_STEP, SMALLEST_SHARE)
        else:
            self.retract()
        if len(self.batch) < before:
            self.full = False
        rows = [(item, item.computed, 1) for item in self.batch]
        self.place(rows, decode=True)
        self.decoding = set(self.batch)
        return rows

    def retract(self) -> None:
        """Take the pages of the requests with the fewest outputs until the others fit."""

        if not self.takes_the_last:
            self.batch.sort(key=lambda item: (item.sampled, -item.prompt), reverse=True)
        gone = []
        while not gone or not self.fits(self.batch):
            if len(self.batch) == 1:
                raise RuntimeError("the pool is too small for one request")
            victim = self.batch.pop()
            gone.append(victim)
            self.preempt(victim)
            self.make_room(len(self.batch) * STEPS_AFTER_RETRACTION)
        said = sum(item.sampled for item in self.batch) + STEPS_AFTER_RETRACTION * len(self.batch)
        self.share = min(1.0, said / (sum(item.outputs for item in self.batch) + 1))
        self.waiting += gone

    def preempt(self, victim: Request) -> None:
        computed = victim.computed
        self.running.remove(victim)
        self.leave(victim, ended=False)
        self.note("recompute", victim, (), (0, computed), cause="scheduler-recompute")
        victim.preemptions += 1
        victim.lost += computed
        victim.had = max(victim.had, computed)
        if victim.recomputes_since is not None:
            victim.recompute += self.now - victim.recomputes_since
            victim.recomputes_since = None
        victim.denied_at = self.now
        victim.computed = 0

    # one step

    def arrive(self) -> bool:
        waited = len(self.waiting)
        more = super().arrive()
        self.waiting[waited:] = [
            Request(item.name, item.tokens, item.outputs, item.arrived_at, prompt=len(item.tokens))
            for item in self.waiting[waited:]
        ]
        return more

    def advance(self, to: int) -> None:
        if not self.waiting and not self.running:
            # an idle scheduler forgets the last batch and what it had learned of the outputs
            self.batch, self.last_prefill, self.full = [], [], False
            self.share = FIRST_SHARE
        super().advance(to)

    def step(self) -> None:
        if self.first_step_at is None:
            self.first_step_at = self.now
        # a pass may only find out that all requests of the last batch have ended
        rows = self.pass_over() or self.pass_over()
        if not rows:
            raise RuntimeError("a step without tokens")
        rewritten = 0
        for request, computed, new in rows:
            self.schedule.append((len(self.steps), self.now, request.name, computed, new))
            end = computed + new
            for index in range(computed // self.size, ceil_div(end, self.size)):
                self.pool.fill(request.pages[index], min(self.size, end - index * self.size))
            if request.recomputes_since is not None:
                rewritten += max(min(end, request.had) - computed, 0)
            request.computed = end
        self.rewritten += rewritten
        self.rewritten_in_step.append(rewritten)
        self.occupancies.append(self.pool.occupancy()[:2])
        sampling = [item for item, _, _ in rows if item.computed == len(item.tokens)]
        begun = self.now
        ends = begun + self.clockwork.step_ps(
            [(computed, new) for _, computed, new in rows], len(sampling)
        )
        self.advance(ends)
        self.steps.append((begun, ends))
        for request, _, _ in rows:
            if request.recomputes_since is not None and request.computed >= request.had:
                request.recompute += ends - request.recomputes_since
                request.recomputes_since = None
        self.pool.hold_back()
        for request in sampling:
            request.tokens.append(vllm.SAMPLED_TOKEN)
            request.sampled += 1
            request.token_times.append(ends)
            if request.sampled == request.outputs:
                self.finish(request)
            elif request not in self.decoding:
                self.put_into_tree(request)
        self.pool.end_of_step()
        self.used_after.append(self.pool.occupancy()[0])

    def give_back(self, request: Request) -> None:
        request.ended = True
        self.leave(request, ended=True)


def play(cell: dict, constants: dict, **variant: bool) -> Engine:
    """Return the engine after the last request of a cell."""

    gpu = constants["gpus"][cell["gpu"]]
    clockwork = vllm.Clockwork(constants["models"][cell["model"]], gpu, gpu["kv_rate_bps"])
    engine = Engine(cell, expand(cell["workload"], constants["gaps"]), clockwork, **variant)
    engine.run()
    return engine


# Everything that the study compares


def accesses(engine: Engine) -> Iterable[tuple]:
    """Yield the KV accesses of one layer in every step: all writes, and then all reads.

    A request writes its new tokens, and it reads all that it has computed up to them.
    """

    size, of_a_token = engine.size, engine.clockwork.token_bytes_per_layer
    pages = (row[3] for row in engine.operations if row[1] == "write")
    steps: dict[int, list[tuple]] = {}
    for (step, _, name, computed, new), all_pages in zip(engine.schedule, pages, strict=True):
        steps.setdefault(step, []).append((name, computed, computed + new, all_pages))
    for step, rows in steps.items():
        for name, start, end, held in rows:
            written = held[start // size : ceil_div(end, size)]
            yield step, "write", name, written, start, end, (end - start) * of_a_token
        for name, _, end, held in rows:
            yield step, "read", name, held, 0, end, end * of_a_token


def counted(engine: Engine) -> dict[str, int]:
    """Count the operations by what they do and why."""

    counts = Counter((action, cause or "") for _, action, *_, cause in engine.operations)
    return {" ".join(key).strip(): count for key, count in sorted(counts.items())}


def predict(cell: dict, constants: dict) -> dict:
    """Return everything that the study compares for one cell."""

    requests = expand(cell["workload"], constants["gaps"])
    engine = play(cell, constants)
    told = vllm.statistics(engine)
    by_request = told.pop("requests")
    prompt = sum(len(vllm.prompt_tokens(item["prompt"])) for item in requests)
    lost = {item.name: item.preemptions for item in engine.finished}
    return {
        "requests": len(requests),
        "prompt_tokens": prompt,
        "tokens_at_the_end": prompt + sum(item["outputs"] - 1 for item in requests),
        "steps": len(engine.steps),
        "schedule_sha256": digest(engine.schedule),
        "times_sha256": digest(engine.steps),
        "pool_sha256": digest(engine.occupancies),
        "operations": counted(engine),
        "operations_sha256": digest(engine.operations),
        "accesses_sha256": digest(accesses(engine)),
        "computed_twice": engine.computed_twice,
        "statistics": told,
        "requests_sha256": digest((name, *row.values()) for name, row in by_request.items()),
        "engine": {
            "hit_tokens": [engine.found[False][2], engine.found[True][2]],
            "prefill_tokens": [engine.prefilled[False], engine.prefilled[True]],
            "evicted_nodes": engine.evicted_nodes,
            "evicted_tokens": len(engine.pool.evicted) * engine.size,
            "requests_sha256": digest(
                (item["name"], engine.found_at_first[item["name"]], lost[item["name"]])
                for item in requests
            ),
        },
    }


def cells_that_notice(frozen: dict, variant: str) -> list[str]:
    """Return the cells whose KV operations a wrong variant would change."""

    constants = landed()
    return [
        name
        for name, cell in frozen["cells"].items()
        if digest(play(for_sglang(frozen, name), constants, **{variant: True}).operations)
        != cell["predicted"]["operations_sha256"]
    ]


# The direct comparison of both engines

#: vLLM calls a block without a hash what SGLang calls a page that is not full
SAME_CAUSE = {"unhashed-block-discard": "partial-page-discard"}
#: first what requests give back, then what they get
ORDER = ("release", "free", "evict", "recompute", "bind-prefix", "retain", "touch", "reserve")
RANK = {action: rank for rank, action in enumerate((*ORDER, "allocate", "write"))}


def in_one_order(operations: Iterable[tuple]) -> list[tuple]:
    """Sort the operations of each epoch by what they do.

    vLLM gives one request all its blocks before it looks at the next one. SGLang first looks
    all of them up. In all else the order stays as it is.
    """

    rows = [(*row[:-1], SAME_CAUSE.get(row[-1], row[-1])) for row in operations]
    return sorted(rows, key=lambda row: (row[0], RANK[row[1]]))


def by_request(operations: Iterable[tuple], accesses: Iterable[tuple]) -> list[tuple]:
    """Add up what each request gets and gives back, and list what its steps write and read.

    That leaves out which pages these are, who else uses them, and in which step it happens.
    """

    sums: dict[tuple, list[int]] = {}
    for _, action, request, pages, start, end, _, cause in in_one_order(operations):
        if request is not None:
            action = "hold" if action in ("retain", "touch") else action
            row = sums.setdefault((request, action, cause or ""), [0, 0])
            row[0] += len(pages)
            row[1] += end - start
    spans: dict[tuple, list[tuple[int, int]]] = {}
    for _, action, request, _, start, end, _ in accesses:
        spans.setdefault((request, action), []).append((start, end))
    return [
        *((*key, *row) for key, row in sorted(sums.items())),
        *((*key, digest(rows)) for key, rows in sorted(spans.items())),
    ]


def side_by_side(frozen: dict) -> dict[str, dict[str, str]]:
    """Return the digests that the stream of vLLM has to have as well."""

    constants, found = landed(), {"same_stream": {}, "same_requests": {}}
    for kind, names in found.items():
        for name in frozen[kind]:
            engine = play(for_sglang(frozen, name), constants)
            names[name] = digest(
                in_one_order(engine.operations)
                if kind == "same_stream"
                else by_request(engine.operations, accesses(engine))
            )
    return found


def main() -> None:
    """Compute every frozen number again."""

    path = Path(__file__).with_name("expectations.json")
    frozen, constants = json.loads(path.read_text(encoding="utf-8")), landed()
    wrong = [
        name
        for name, cell in frozen["cells"].items()
        if predict(for_sglang(frozen, name), constants) != cell["predicted"]
    ]
    wrong += [
        f"{name} in vLLM"
        for name, predicted in frozen["vllm_cells"].items()
        if vllm.predict(for_vllm(frozen, name), constants) != predicted
    ]
    wrong += [
        variant
        for variant, names in frozen["cells_that_notice"].items()
        if cells_that_notice(frozen, variant) != names
    ]
    wrong += [kind for kind, names in side_by_side(frozen).items() if frozen[kind] != names]
    if wrong:
        raise SystemExit(f"other numbers than the frozen ones: {wrong}")
    print(
        f"{len(frozen['cells'])} cells, {len(frozen['vllm_cells'])} of them also in vLLM: "
        "these are the frozen numbers"
    )


if __name__ == "__main__":
    main()
