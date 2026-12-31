"""Predict schedules, times and KV statistics of a cell, without vLLM and this repository.

A small model of vLLM 0.27.1's first-come-first-served scheduler and of its block pool plays
the requests of a cell. The time of a step comes from the operations and the bytes of a dense
transformer and from two numbers of a GPU. While the cell runs, the model follows every block
and every request, and from that it works out what the KV statistics have to say.

It leaves out what no cell uses: priorities, speculative or asynchronous scheduling,
watermarks, external caches, encoder inputs and more than one group of KV blocks.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

#: The token that every engine is made to return, so that all arms hash the same text.
SAMPLED_TOKEN = 7
PERCENTILES = {"p50": Fraction(1, 2), "p90": Fraction(9, 10), "p99": Fraction(99, 100)}


def ceil_div(value: int, by: int) -> int:
    return -(-value // by)


def digest(rows) -> str:
    """Hash rows in one canonical spelling."""

    total = hashlib.sha256()
    for row in rows:
        line = json.dumps(list(row), separators=(",", ":"), sort_keys=True)
        total.update(line.encode() + b"\n")
    return total.hexdigest()


# The requests of a cell


def prompt_tokens(spec: list) -> list[int]:
    """Expand ``[[first token, count], ...]``; ``["out", count]`` stands for sampled tokens."""

    tokens: list[int] = []
    for start, count in spec:
        if start == "out":
            tokens.extend([SAMPLED_TOKEN] * count)
        else:
            tokens.extend(range(start, start + count))
    return tokens


def text(first: int, count: int) -> list:
    """Return ``count`` tokens that differ from every text with another first token."""

    return [[first, 1]] if count == 1 else [[first, 1], [3000, count - 1]]


def expand(workload: dict, gaps: list[int]) -> list[dict]:
    """Return the requests of a workload in the order in which they are written down.

    A request arrives at ``at_ps``, or ``think_ps`` after the last token of ``after``.
    """

    return {
        "tenants": _tenants,
        "sessions": _sessions,
        "listed": lambda workload, gaps: workload["requests"],
        "bursts": _bursts,
        "groups": _groups,
    }[workload["kind"]](workload, gaps)


def _tenants(workload: dict, gaps: list[int]) -> list[dict]:
    """Tenants take turns, one request at a time; each has a system prompt of its own.

    With ``popular`` every other request comes from tenant 0, and the others share the rest.
    """

    tenants, popular = workload["tenants"], workload.get("popular", False)
    requests = []
    for index in range(tenants * workload["rounds"]):
        tenant = index % tenants
        if popular:
            tenant = 0 if index % 2 == 0 else 1 + index // 2 % (tenants - 1)
        requests.append(
            {
                "name": f"r{index:02d}-t{tenant:02d}",
                "prompt": text(1000 + tenant, workload["system_tokens"])
                + text(1500 + index, workload["user_tokens"]),
                "outputs": workload["outputs"],
                "at_ps": index * workload["gap_ps"],
            }
        )
    return requests


def _sessions(workload: dict, gaps: list[int]) -> list[dict]:
    """Conversations: every turn repeats what was said before and adds a question."""

    requests = []
    for session in range(workload["sessions"]):
        prompt = text(1000 + session, workload["first_tokens"])
        for turn in range(workload["turns"]):
            name = f"s{session:02d}-{turn}"
            request = {"name": name, "prompt": list(prompt), "outputs": workload["outputs"]}
            if turn == 0:
                request["at_ps"] = session * workload["gap_ps"]
            else:
                request["after"] = f"s{session:02d}-{turn - 1}"
                request["think_ps"] = workload["think_ps"]
            requests.append(request)
            prompt += [["out", workload["outputs"]]]
            prompt += text(1500 + session * workload["turns"] + turn, workload["user_tokens"])
    return requests


def _bursts(workload: dict, gaps: list[int]) -> list[dict]:
    """The same requests at the same mean rate, but ``burst`` of them arrive at once."""

    burst = workload["burst"]
    return [
        {
            "name": f"b{index:02d}",
            "prompt": text(1000 + index, workload["prompt_tokens"]),
            "outputs": workload["outputs"],
            "at_ps": index // burst * burst * workload["gap_ps"],
        }
        for index in range(workload["requests"])
    ]


def _groups(workload: dict, gaps: list[int]) -> list[dict]:
    """Requests with random gaps, whose prompts start with the text of one of some groups."""

    requests, at_ps = [], 0
    groups = workload["groups"]
    for index in range(workload["requests"]):
        group = index * 7 % groups if groups else index
        shared = text(1000 + group, workload["shared_tokens"]) if groups else []
        requests.append(
            {
                "name": f"g{index:02d}",
                "prompt": shared + text(1500 + index, workload["private_tokens"]),
                "outputs": workload["outputs"],
                "at_ps": at_ps,
            }
        )
        # the gaps are thousandths of the mean gap
        at_ps += gaps[index % len(gaps)] * (workload["gap_ps"] // 1000)
    return requests


# The time of a step


class Clockwork:
    """Work out the time of a step from its tokens."""

    def __init__(self, model: dict, gpu: dict, kv_rate_bps: int) -> None:
        width, heads = model["hidden_size"], model["num_attention_heads"]
        kv_heads = model["num_key_value_heads"]
        head = model.get("head_dim") or width // heads
        self.layers = model["num_hidden_layers"]
        self.attention_width = heads * head
        projections = 2 * width * heads * head + 2 * width * kv_heads * head
        feed_forward = 3 * width * model["intermediate_size"]
        self.parameters = self.layers * (projections + feed_forward)
        self.output_parameters = width * model["vocab_size"]
        self.element_bytes = 2
        self.token_bytes_per_layer = 2 * kv_heads * head * self.element_bytes
        self.token_bytes = self.token_bytes_per_layer * self.layers
        self.flops = gpu["peak_flops"] * gpu["efficiency"]
        self.bandwidth = gpu["mem_bandwidth"] * gpu["efficiency"]
        self.kv_rate_bps = kv_rate_bps

    def write_ps(self, tokens: int) -> int:
        """Return how long one layer takes to write some tokens of one request."""

        bits = tokens * self.token_bytes_per_layer * 8
        return ceil_div(bits * 10**12, self.kv_rate_bps)

    def step_ps(self, batch: list[tuple[int, int]], sampled: int) -> int:
        """Return the time of a step with ``(computed tokens, new tokens)`` of each request.

        The step either waits for its operations or for the bytes that it reads: the weights
        and the KV cache of every request. The layers share this time equally, each in whole
        nanoseconds. The writes to the KV cache come on top.
        """

        new = sum(count for _, count in batch)
        context = sum(computed + count for computed, count in batch)
        pairs = sum(count * computed + count * count // 2 for computed, count in batch)
        operations = (
            2 * new * self.parameters
            + 4 * pairs * self.layers * self.attention_width
            + 2 * sampled * self.output_parameters
        )
        read_bytes = (
            self.element_bytes * (self.parameters + self.output_parameters)
            + context * self.layers * self.token_bytes_per_layer
        )
        kernel = int(max(operations / self.flops, read_bytes / self.bandwidth) * 10**12)
        layer = kernel // (self.layers * 1000) * 1000
        return self.layers * (layer + sum(self.write_ps(count) for _, count in batch))


# The block pool


class Pool:
    """Block 0 is the null block. The free list is in eviction order."""

    def __init__(
        self, num_blocks: int, block_tokens: int, caching: bool, newest_first: bool = False
    ) -> None:
        self.block_tokens = block_tokens
        self.caching = caching
        self.newest_first = newest_first
        self.free: OrderedDict[int, None] = OrderedDict((i, None) for i in range(1, num_blocks))
        self.references = [0] * num_blocks
        self.key_of: dict[int, str] = {}
        self.cached: dict[str, OrderedDict[int, None]] = {}
        #: tokens that a block holds, whether it is in use or only cached
        self.tokens = [0] * num_blocks
        self.allocated_at = [None] * num_blocks
        self.accesses: list[list[int]] = [[] for _ in range(num_blocks)]
        self.released_at = [0] * num_blocks
        self.evicted: list[dict] = []
        self.engine_events: list[tuple] = []

    def lookup(self, keys: list[str], num_tokens: int) -> list[int]:
        """Return the longest cached run of full blocks that leaves one token to compute."""

        hits: list[int] = []
        for key in keys[: (num_tokens - 1) // self.block_tokens]:
            blocks = self.cached.get(key)
            if not blocks:
                break
            hits.append(next(iter(blocks)))
        return hits

    def evictable(self, blocks: list[int]) -> int:
        return sum(self.references[block] == 0 for block in blocks)

    def touch(self, blocks: list[int], now: int) -> None:
        for block in blocks:
            if self.references[block] == 0:
                del self.free[block]
            self.references[block] += 1
            self.accesses[block].append(now)

    def take(self, count: int, now: int) -> list[int]:
        taken = [self.free.popitem(last=False)[0] for _ in range(count)]
        for block in taken:
            self._forget(block, now)
            self.references[block] = 1
            self.tokens[block] = 0
            self.allocated_at[block] = now
            self.accesses[block] = []
        return taken

    def _forget(self, block: int, now: int) -> None:
        born = self.allocated_at[block]
        key = self.key_of.pop(block, None)
        if born is not None and self.caching:
            last = [*self.accesses[block]][-4:]
            gaps = [after - before for before, after in pairwise(last)]
            idle = now - (last[-1] if last else born)
            self.engine_events.append((now - born, idle, gaps, key is not None))
        if key is None:
            return
        del self.cached[key][block]
        if not self.cached[key]:
            del self.cached[key]
        self.evicted.append(
            {"age": now - self.released_at[block], "idle": idle, "lifetime": now - born}
        )

    def commit(self, block: int, key: str) -> None:
        self.key_of[block] = key
        self.cached.setdefault(key, OrderedDict())[block] = None

    def release(self, blocks: list[int], now: int) -> None:
        """Return one request's blocks, its last block first."""

        front, back = [], []
        for block in reversed(blocks):
            self.references[block] -= 1
            if self.references[block] == 0:
                self.released_at[block] = now
                worthless = self.caching and block not in self.key_of
                (front if worthless or self.newest_first else back).append(block)
        for block in back:
            self.free[block] = None
        for block in reversed(front):
            self.free[block] = None
            self.free.move_to_end(block, last=False)

    def occupancy(self) -> tuple[int, int, int]:
        """Return the blocks in use, the blocks that are only cached, and the tokens in use."""

        used = [block for block, count in enumerate(self.references) if count]
        cached = sum(self.references[block] == 0 for block in self.key_of)
        return len(used), cached, sum(self.tokens[block] for block in used)


# The scheduler


@dataclass
class Request:
    name: str
    tokens: list[int]
    outputs: int
    arrived_at: int
    computed: int = 0
    committed: int = 0
    sampled: int = 0
    blocks: list[int] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)
    token_times: list[int] = field(default_factory=list)
    #: since when it waits for blocks, and whether it lost some before
    denied_at: int | None = None
    refused_wait: int = 0
    preempted_wait: int = 0
    preemptions: int = 0
    #: the tokens that it had when it was preempted, and the ones it had lost in all
    had: int = 0
    lost: int = 0
    recomputes_since: int | None = None
    recompute: int = 0

    def extend_keys(self, block_tokens: int) -> None:
        while (len(self.keys) + 1) * block_tokens <= len(self.tokens):
            start = len(self.keys) * block_tokens
            parent = self.keys[-1] if self.keys else "root"
            block = parent + ":" + ",".join(map(str, self.tokens[start : start + block_tokens]))
            self.keys.append(hashlib.sha256(block.encode()).hexdigest())


class Engine:
    """Play the requests of a cell, one scheduler pass after the other.

    Two wrong variants show what the cells can tell apart. With ``newest_first`` the pool
    evicts the blocks first that came back last. With ``late_releases`` a finished request
    gives its blocks back when the next step starts, and not when its last step ends.
    """

    def __init__(
        self,
        cell: dict,
        requests: list[dict],
        clockwork: Clockwork,
        *,
        newest_first: bool = False,
        late_releases: bool = False,
    ) -> None:
        self.settings = cell["engine"]
        self.clockwork = clockwork
        self.size = self.settings["block_tokens"]
        self.pool = Pool(
            self.settings["num_blocks"], self.size, self.settings["prefix_caching"], newest_first
        )
        self.late_releases = late_releases
        self.held: list[Request] = []
        self.now = 0
        self.first_step_at: int | None = None
        self.order = {item["name"]: index for index, item in enumerate(requests)}
        self.later = [dict(item) for item in requests]
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.finished: list[Request] = []
        self.schedule: list[tuple] = []
        self.steps: list[tuple[int, int]] = []
        self.occupancies: list[tuple[int, int]] = []
        self.used_after: list[int] = []
        self.refusals = 0
        self.blocked = 0
        self.rewritten = 0
        self.refound = 0
        self.rewritten_in_step: list[int] = []
        self.found = {False: [0, 0, 0], True: [0, 0, 0]}
        self.area = [0, 0, 0]
        self.peak_used = 0
        self.peak_empty = 0

    def run(self) -> None:
        while self.arrive():
            self.step()
            if len(self.steps) > 50_000:
                raise RuntimeError("the cell does not end")

    # arrivals

    def arrive(self) -> bool:
        """Take over what has arrived. An idle engine waits for the next arrival."""

        while True:
            due = [item for item in self.later if item.get("at_ps", self.now + 1) <= self.now]
            for item in sorted(due, key=lambda item: (item["at_ps"], self.order[item["name"]])):
                self.later.remove(item)
                self.waiting.append(
                    Request(
                        item["name"], prompt_tokens(item["prompt"]), item["outputs"], item["at_ps"]
                    )
                )
            if self.waiting or self.running:
                return True
            if not self.later:
                return False
            self.advance(min(item["at_ps"] for item in self.later if "at_ps" in item))

    def advance(self, to: int) -> None:
        """Let time pass and add up what the pool holds meanwhile."""

        if self.first_step_at is not None:
            used, cached, tokens = self.pool.occupancy()
            for index, held in enumerate((used, cached, tokens)):
                self.area[index] += held * (to - self.now)
            if to > self.now:
                self.peak_used = max(self.peak_used, used)
                self.peak_empty = max(self.peak_empty, used * self.size - tokens)
            if any(item.denied_at is not None for item in self.waiting):
                self.blocked += to - self.now
        self.now = to

    # one step

    def slots(self, request: Request, new: int, hits: list[int], admission: bool) -> bool:
        pool, size = self.pool, self.size
        total = request.computed + len(hits) * size
        if admission:
            whole = ceil_div(len(request.tokens), size) - len(hits) + pool.evictable(hits)
            if whole > len(pool.free):
                return False
        needed = max(ceil_div(total + new, size) - len(request.blocks) - len(hits), 0)
        if needed + pool.evictable(hits) > len(pool.free):
            return False
        pool.touch(hits, self.now)
        request.blocks.extend(hits)
        request.committed = max(request.committed, len(hits))
        request.blocks.extend(pool.take(needed, self.now))
        if pool.caching:
            full = min(total + new, len(request.tokens)) // size
            for index in range(request.committed, full):
                pool.commit(request.blocks[index], request.keys[index])
            request.committed = max(request.committed, full)
        return True

    def preempt(self, victim: Request) -> None:
        self.pool.release(victim.blocks, self.now)
        victim.preemptions += 1
        victim.lost += victim.computed
        victim.had = max(victim.had, victim.computed)
        if victim.recomputes_since is not None:
            victim.recompute += self.now - victim.recomputes_since
            victim.recomputes_since = None
        victim.denied_at = self.now
        victim.blocks, victim.computed, victim.committed = [], 0, 0
        self.waiting.insert(0, victim)

    def pass_over(self) -> list[tuple[Request, int, int]]:
        """Decide what the next step computes: ``(request, computed tokens, new tokens)``."""

        limit = self.settings["long_prefill_threshold"]
        budget = self.settings["budget"]
        batch: list[tuple[Request, int, int]] = []
        preempted = False
        position = 0
        while position < len(self.running) and budget > 0:
            request = self.running[position]
            new = len(request.tokens) - request.computed
            if 0 < limit < new:
                new = limit
            new = min(new, budget)
            placed = self.slots(request, new, [], False)
            while not placed:
                victim = self.running.pop()
                self.preempt(victim)
                preempted = True
                if victim is request:
                    break
                placed = self.slots(request, new, [], False)
            if not placed:
                break
            batch.append((request, request.computed, new))
            budget -= new
            position += 1
        while (
            not preempted
            and self.waiting
            and budget > 0
            and len(self.running) < self.settings["max_requests"]
        ):
            request = self.waiting[0]
            request.extend_keys(self.size)
            caching = self.pool.caching
            hits = self.pool.lookup(request.keys, len(request.tokens)) if caching else []
            computed = len(hits) * self.size
            new = len(request.tokens) - computed
            if 0 < limit < new:
                new = limit
            if not self.settings["chunked"] and new > budget:
                break
            new = min(new, budget)
            if not self.slots(request, new, hits, True):
                self.refusals += 1
                if request.denied_at is None:
                    request.denied_at = self.now
                break
            self.admit(self.waiting.pop(0), computed)
            batch.append((request, computed, new))
            budget -= new
        return batch

    def admit(self, request: Request, computed: int) -> None:
        self.running.append(request)
        counts = self.found[request.preemptions > 0]
        for index, value in enumerate((1, len(request.tokens), computed)):
            counts[index] += value
        if request.denied_at is not None:
            waited = self.now - request.denied_at
            request.denied_at = None
            if request.preemptions:
                request.preempted_wait += waited
            else:
                request.refused_wait += waited
        if request.preemptions:
            request.recomputes_since = self.now
            self.refound += min(computed, request.had)
            if computed >= request.had:
                request.recomputes_since = None
        request.computed = computed

    def step(self) -> None:
        if self.first_step_at is None:
            self.first_step_at = self.now
        while self.held:
            self.give_back(self.held.pop(0))
        batch = self.pass_over()
        if not batch:
            raise RuntimeError("a step without tokens")
        rewritten = 0
        for request, computed, new in batch:
            self.schedule.append((len(self.steps), self.now, request.name, computed, new))
            for index in range(computed // self.size, ceil_div(computed + new, self.size)):
                self.pool.tokens[request.blocks[index]] = min(
                    self.size, computed + new - index * self.size
                )
            if request.recomputes_since is not None:
                rewritten += max(min(computed + new, request.had) - computed, 0)
            request.computed = computed + new
        self.rewritten += rewritten
        self.rewritten_in_step.append(rewritten)
        used, cached, _ = self.pool.occupancy()
        self.occupancies.append((used, cached))
        sampling = [item for item, _, _ in batch if item.computed == len(item.tokens)]
        begun = self.now
        ends = begun + self.clockwork.step_ps(
            [(computed, new) for _, computed, new in batch], len(sampling)
        )
        self.advance(ends)
        self.steps.append((begun, ends))
        for request, _, _ in batch:
            if request.recomputes_since is not None and request.computed >= request.had:
                request.recompute += ends - request.recomputes_since
                request.recomputes_since = None
        for request in sampling:
            request.tokens.append(SAMPLED_TOKEN)
            request.extend_keys(self.size)
            request.sampled += 1
            request.token_times.append(ends)
            if request.sampled == request.outputs:
                self.finish(request)
        self.used_after.append(self.pool.occupancy()[0])

    def finish(self, request: Request) -> None:
        self.running.remove(request)
        self.finished.append(request)
        if self.late_releases:
            self.held.append(request)
        else:
            self.give_back(request)
        for item in self.later:
            if item.get("after") == request.name:
                item["at_ps"] = self.now + item["think_ps"]

    def give_back(self, request: Request) -> None:
        self.pool.release(request.blocks, self.now)
        request.blocks = []


# What the statistics have to say


def tail(values: list) -> dict | None:
    """Return percentiles by nearest rank: ``p90`` is the smallest value that 90 percent of
    all values do not exceed."""

    if not values:
        return None
    ordered = sorted(values)
    found = {
        name: ordered[ceil_div(share.numerator * len(ordered), share.denominator) - 1]
        for name, share in PERCENTILES.items()
    }
    return {"count": len(ordered), **found, "max": ordered[-1]}


def spelled(value):
    """Spell exact fractions, the whole numbers among them too."""

    if isinstance(value, Fraction):
        return {"numerator": value.numerator, "denominator": value.denominator}
    if isinstance(value, dict):
        return {name: spelled(item) for name, item in value.items()}
    return value


def statistics(engine: Engine) -> dict:
    pool, requests = engine.pool, engine.finished
    used, cached, tokens = engine.area
    slots = used * engine.size
    ttft = {item.name: item.token_times[0] - item.arrived_at for item in requests}
    tpot, gaps = {}, {}
    for item in requests:
        times = item.token_times
        gaps[item.name] = [after - before for before, after in pairwise(times)]
        if gaps[item.name]:
            tpot[item.name] = Fraction(times[-1] - times[0], len(times) - 1)
    waits = [item.refused_wait + item.preempted_wait for item in requests]
    lost = sum(item.lost for item in requests)
    return spelled(
        {
            "started_at_ps": engine.first_step_at,
            "ended_at_ps": engine.steps[-1][1],
            "live_block_ps": used,
            "cached_block_ps": cached,
            "live_token_ps": tokens,
            "peak_live_blocks": engine.peak_used,
            "peak_empty_slots": engine.peak_empty,
            "fragmentation": Fraction(slots - tokens, slots),
            "evicted_blocks": len(pool.evicted),
            "eviction_age_ps": tail([item["age"] for item in pool.evicted]),
            "eviction_idle_ps": tail([item["idle"] for item in pool.evicted]),
            "eviction_lifetime_ps": tail([item["lifetime"] for item in pool.evicted]),
            "written_tokens": sum(new for *_, new in engine.schedule),
            "found_tokens": engine.found[False][2] + engine.found[True][2],
            "preemptions": sum(item.preemptions for item in requests),
            "lost_tokens": lost,
            "rewritten_tokens": engine.rewritten,
            "refound_tokens": engine.refound,
            "missing_tokens": lost - engine.rewritten - engine.refound,
            "refusals": engine.refusals,
            "blocked_ps": engine.blocked,
            "capacity_wait_ps": tail([wait for wait in waits if wait]),
            "ttft_ps": tail(list(ttft.values())),
            "tpot_ps": tail(list(tpot.values())),
            "inter_token_ps": tail([gap for item in gaps.values() for gap in item]),
            "requests": {
                item.name: {
                    "ttft_ps": ttft[item.name],
                    "tpot_ps": tpot.get(item.name),
                    "longest_gap_ps": max(gaps[item.name], default=None),
                    "preemptions": item.preemptions,
                    "lost_tokens": item.lost,
                    "refused_wait_ps": item.refused_wait,
                    "preempted_wait_ps": item.preempted_wait,
                    "recompute_ps": item.recompute,
                }
                for item in sorted(requests, key=lambda item: engine.order[item.name])
            },
        }
    )


def play(cell: dict, constants: dict, **variant: bool) -> Engine:
    """Return the engine after the last request of a cell."""

    gpu = constants["gpus"][cell["gpu"]]
    clockwork = Clockwork(constants["models"][cell["model"]], gpu, gpu["kv_rate_bps"])
    engine = Engine(cell, expand(cell["workload"], constants["gaps"]), clockwork, **variant)
    engine.run()
    return engine


def summary(engine: Engine) -> dict:
    """Return the statistics without the rows of single requests."""

    return {name: value for name, value in statistics(engine).items() if name != "requests"}


def digest_of(statistics: dict) -> str:
    return digest([[statistics]])


def predict(cell: dict, constants: dict) -> dict:
    """Return everything that the study compares for one cell."""

    requests = expand(cell["workload"], constants["gaps"])
    engine = play(cell, constants)
    told = statistics(engine)
    by_request = told.pop("requests")
    events = engine.pool.engine_events
    prompt = sum(len(prompt_tokens(item["prompt"])) for item in requests)
    return {
        "requests": len(requests),
        "prompt_tokens": prompt,
        "steps": len(engine.steps),
        "schedule_sha256": digest(engine.schedule),
        "times_sha256": digest(engine.steps),
        "pool_sha256": digest(engine.occupancies),
        "statistics": told,
        "requests_sha256": digest((name, *row.values()) for name, row in by_request.items()),
        "tokens_at_the_end": prompt + sum(item["outputs"] - 1 for item in requests),
        "statistics_with_late_releases_sha256": digest_of(
            summary(play(cell, constants, late_releases=True))
        ),
        "rewritten_sha256": digest([count] for count in engine.rewritten_in_step),
        "rewritten_bytes_sha256": digest(
            [count * engine.clockwork.token_bytes] for count in engine.rewritten_in_step
        ),
        "engine": {
            "eviction_events": len(events),
            "events_of_blocks_never_cached": sum(not cached for *_, cached in events),
            "eviction_events_sha256": digest(events),
            "admitted": engine.found[False],
            "admitted_after_preemption": engine.found[True],
            "used_blocks_sha256": digest([used] for used in engine.used_after),
        },
    }


def cells_that_notice(frozen: dict, variant: str) -> list[str]:
    """Return the cells whose statistics a wrong variant would change."""

    return [
        name
        for name, cell in frozen["cells"].items()
        if summary(play(cell, frozen, **{variant: True})) != cell["predicted"]["statistics"]
    ]


def main() -> None:
    """Compute every frozen number again."""

    path = Path(__file__).with_name("expectations.json")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    cells = frozen["cells"]
    wrong = [name for name, cell in cells.items() if predict(cell, frozen) != cell["predicted"]]
    for variant, names in frozen["cells_that_notice"].items():
        if names != cells_that_notice(frozen, variant):
            wrong.append(variant)
    if wrong:
        raise SystemExit(f"other numbers than the frozen ones: {wrong}")
    print(f"{len(cells)} cells: these are the frozen numbers")


if __name__ == "__main__":
    main()
