"""Predict every KV read and write of a cell, without vLLM and without this repository.

A small model of vLLM 0.27.1's first-come-first-served scheduler and of its block pool,
written from reading their source, plays a cell step by step. It gives the block table of
every scheduled request, and from that the read and the write of every layer, their bytes
and the time that a memory of a given rate needs for them.

It leaves out what no cell uses: priorities, speculative or asynchronous scheduling,
watermarks, external caches, encoder inputs and more than one group of KV blocks.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

#: The token that every engine is made to return, so that all arms hash the same text.
SAMPLED_TOKEN = 7


def ceil_div(value: int, by: int) -> int:
    return -(-value // by)


def prompt_tokens(spec: list) -> list[int]:
    """Expand ``[[first token, count], ...]``; ``["out", count]`` stands for sampled tokens."""

    tokens: list[int] = []
    for start, count in spec:
        if start == "out":
            tokens.extend([SAMPLED_TOKEN] * count)
        else:
            tokens.extend(range(start, start + count))
    return tokens


class Pool:
    """Block 0 is the null block. The free list is in eviction order."""

    def __init__(self, num_blocks: int, block_tokens: int, caching: bool) -> None:
        self.block_tokens = block_tokens
        self.caching = caching
        self.free: OrderedDict[int, None] = OrderedDict((i, None) for i in range(1, num_blocks))
        self.references = [0] * num_blocks
        self.key_of: dict[int, str] = {}
        self.cached: dict[str, OrderedDict[int, None]] = {}
        self.evicted = 0
        self.allocated = 0
        self.touched = 0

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

    def touch(self, blocks: list[int]) -> None:
        for block in blocks:
            if self.references[block] == 0:
                del self.free[block]
            self.references[block] += 1
        self.touched += len(blocks)

    def take(self, count: int) -> list[int]:
        taken = [self.free.popitem(last=False)[0] for _ in range(count)]
        for block in taken:
            self._forget(block)
            self.references[block] = 1
        self.allocated += count
        return taken

    def _forget(self, block: int) -> None:
        key = self.key_of.pop(block, None)
        if key is not None:
            del self.cached[key][block]
            if not self.cached[key]:
                del self.cached[key]
            self.evicted += 1

    def commit(self, block: int, key: str) -> None:
        self.key_of[block] = key
        self.cached.setdefault(key, OrderedDict())[block] = None

    def release(self, blocks: list[int]) -> None:
        """Return one request's blocks, its last block first."""

        front, back = [], []
        for block in reversed(blocks):
            self.references[block] -= 1
            if self.references[block] == 0:
                (front if self.caching and block not in self.key_of else back).append(block)
        for block in back:
            self.free[block] = None
        for block in reversed(front):
            self.free[block] = None
            self.free.move_to_end(block, last=False)

    def live(self) -> int:
        return sum(count > 0 for count in self.references)

    def reclaimable(self) -> int:
        return sum(self.references[block] == 0 for block in self.key_of)


@dataclass
class Request:
    name: str
    tokens: list[int]
    outputs: int
    computed: int = 0
    committed: int = 0
    sampled: int = 0
    blocks: list[int] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)

    def extend_keys(self, block_tokens: int) -> None:
        while (len(self.keys) + 1) * block_tokens <= len(self.tokens):
            start = len(self.keys) * block_tokens
            parent = self.keys[-1] if self.keys else "root"
            text = parent + ":" + ",".join(map(str, self.tokens[start : start + block_tokens]))
            self.keys.append(hashlib.sha256(text.encode()).hexdigest())


def play(cell: dict) -> dict:
    """Return the steps of a cell and what its block pool did."""

    engine = cell["engine"]
    size = engine["block_tokens"]
    caching = engine["prefix_caching"]
    pool = Pool(engine["num_blocks"], size, caching)
    arrivals = []
    for item in sorted(cell["requests"], key=lambda item: item["before_step"]):
        request = Request(item["name"], prompt_tokens(item["prompt"]), item["outputs"])
        arrivals.append((item["before_step"], request))
    waiting: list[Request] = []
    running: list[Request] = []
    steps: list[dict] = []
    preemptions = 0

    def slots(request: Request, new: int, hits: list[int], admission: bool) -> bool:
        total = request.computed + len(hits) * size
        if admission:
            whole = ceil_div(len(request.tokens), size) - len(hits) + pool.evictable(hits)
            if whole > len(pool.free):
                return False
        needed = max(ceil_div(total + new, size) - len(request.blocks) - len(hits), 0)
        if needed + pool.evictable(hits) > len(pool.free):
            return False
        pool.touch(hits)
        request.blocks.extend(hits)
        request.committed = max(request.committed, len(hits))
        request.blocks.extend(pool.take(needed))
        if caching:
            full = min(total + new, len(request.tokens)) // size
            for index in range(request.committed, full):
                pool.commit(request.blocks[index], request.keys[index])
            request.committed = max(request.committed, full)
        return True

    index = 0
    while True:
        while arrivals and (arrivals[0][0] <= index or not (waiting or running)):
            waiting.append(arrivals.pop(0)[1])
        if not waiting and not running:
            break
        budget = engine["budget"]
        batch: list[tuple[Request, int, int]] = []
        preempted: list[str] = []
        hit_tokens: dict[str, int] = {}
        position = 0
        while position < len(running) and budget > 0:
            request = running[position]
            new = len(request.tokens) - request.computed
            if 0 < engine["long_prefill_threshold"] < new:
                new = engine["long_prefill_threshold"]
            new = min(new, budget)
            placed = slots(request, new, [], False)
            while not placed:
                victim = running.pop()
                pool.release(victim.blocks)
                victim.blocks, victim.computed, victim.committed = [], 0, 0
                waiting.insert(0, victim)
                preempted.append(victim.name)
                preemptions += 1
                if victim is request:
                    break
                placed = slots(request, new, [], False)
            if not placed:
                break
            batch.append((request, request.computed, new))
            budget -= new
            position += 1
        if not preempted:
            while waiting and budget > 0 and len(running) < engine["max_requests"]:
                request = waiting[0]
                request.extend_keys(size)
                hits = pool.lookup(request.keys, len(request.tokens)) if caching else []
                computed = len(hits) * size
                new = len(request.tokens) - computed
                if 0 < engine["long_prefill_threshold"] < new:
                    new = engine["long_prefill_threshold"]
                if not engine["chunked"] and new > budget:
                    break
                new = min(new, budget)
                if not slots(request, new, hits, True):
                    break
                waiting.pop(0)
                running.append(request)
                request.computed = computed
                hit_tokens[request.name] = computed
                batch.append((request, computed, new))
                budget -= new
        step = {
            "scheduled": [
                {
                    "request": request.name,
                    "computed": computed,
                    "new": new,
                    "blocks": list(request.blocks),
                }
                for request, computed, new in batch
            ],
            "hit_tokens": hit_tokens,
            "preempted": preempted,
            "live_blocks": pool.live(),
            "reclaimable_blocks": pool.reclaimable(),
            "sampled": [],
            "finished": [],
        }
        for request, computed, new in batch:
            request.computed = computed + new
        for request, _, _ in batch:
            if request.computed < len(request.tokens):
                continue
            request.tokens.append(SAMPLED_TOKEN)
            request.extend_keys(size)
            request.sampled += 1
            step["sampled"].append(request.name)
            if request.sampled == request.outputs:
                step["finished"].append(request.name)
                pool.release(request.blocks)
                request.blocks = []
        running = [request for request in running if request.name not in step["finished"]]
        steps.append(step)
        index += 1
        if index > 10_000:
            raise RuntimeError("the cell does not end")
    return {
        "steps": steps,
        "allocated_blocks": pool.allocated,
        "touched_blocks": pool.touched,
        "evicted_blocks": pool.evicted,
        "preemptions": preemptions,
        "live_blocks_at_end": pool.live(),
        "reclaimable_blocks_at_end": pool.reclaimable(),
    }


def layer_accesses(cell: dict, steps: list[dict]):
    """Yield ``(step, layer, action, request, first token, end token, blocks)``."""

    size = cell["engine"]["block_tokens"]
    for index, step in enumerate(steps):
        for layer in range(cell["shape"]["layers"]):
            for action in ("write", "read"):
                for item in step["scheduled"]:
                    end = item["computed"] + item["new"]
                    start = item["computed"] if action == "write" else 0
                    blocks = item["blocks"][start // size : ceil_div(end, size)]
                    yield index, layer, action, item["request"], start, end, blocks


def digest(rows) -> str:
    """Hash rows in one canonical spelling."""

    total = hashlib.sha256()
    for row in rows:
        total.update(json.dumps(list(row), separators=(",", ":")).encode() + b"\n")
    return total.hexdigest()


def times(cell: dict, steps: list[dict]) -> dict:
    """Return what the reads and the writes take, and what the writes add to the metrics."""

    shape = cell["shape"]
    token = 2 * shape["kv_heads"] * shape["head_size"] * shape["element_bytes"]
    rate = cell["rate_bps"]

    def service(tokens: int) -> int:
        return ceil_div(tokens * token * 8 * 10**12, rate)

    layers = shape["layers"]
    reads, writes = [], []
    for step in steps:
        items = step["scheduled"]
        writes.append(layers * sum(service(item["new"]) for item in items))
        reads.append(layers * sum(service(item["computed"] + item["new"]) for item in items))
    first_scheduled: dict[str, int] = {}
    tokens_at: dict[str, list[int]] = {}
    for index, step in enumerate(steps):
        for item in step["scheduled"]:
            first_scheduled.setdefault(item["request"], index)
        for name in step["sampled"]:
            tokens_at.setdefault(name, []).append(index)
    ttft, tpot = {}, {}
    for name, at in tokens_at.items():
        ttft[name] = sum(writes[first_scheduled[name] : at[0] + 1])
        if len(at) > 1:
            later = Fraction(sum(writes[at[0] + 1 : at[-1] + 1]), len(at) - 1)
            tpot[name] = str(later)
    return {
        "bytes_per_token_and_layer": token,
        "read_ps": reads,
        "write_ps": writes,
        "ttft_added_ps": ttft,
        "tpot_added_ps": tpot,
    }


def predict(cell: dict) -> dict:
    """Return everything that the study compares for one cell."""

    played = play(cell)
    steps = played.pop("steps")
    timing = times(cell, steps)
    token = timing.pop("bytes_per_token_and_layer") * cell["shape"]["layers"]
    batches = [step["scheduled"] for step in steps]
    new = [sum(item["new"] for item in batch) for batch in batches]
    context = [sum(item["computed"] + item["new"] for item in batch) for batch in batches]
    return {
        "steps": len(steps),
        "requests": [len(batch) for batch in batches],
        "new_tokens": new,
        "context_tokens": context,
        "schedule_sha256": digest(
            (index, item["request"], item["computed"], item["new"])
            for index, batch in enumerate(batches)
            for item in batch
        ),
        "accesses": 2 * cell["shape"]["layers"] * sum(len(batch) for batch in batches),
        "access_sha256": digest(layer_accesses(cell, steps)),
        "write_bytes": [token * tokens for tokens in new],
        "read_bytes": [token * tokens for tokens in context],
        **timing,
        "pool_after_schedule": [
            [step["live_blocks"], step["reclaimable_blocks"]] for step in steps
        ],
        "hit_tokens": sum(sum(step["hit_tokens"].values()) for step in steps),
        **played,
    }


def main() -> None:
    """Compute every frozen number again."""

    path = Path(__file__).with_name("expectations.json")
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    wrong = [name for name, cell in cells.items() if predict(cell) != cell["predicted"]]
    if wrong:
        raise SystemExit(f"other numbers than the frozen ones: {wrong}")
    print(f"{len(cells)} cells: these are the frozen numbers")


if __name__ == "__main__":
    main()
