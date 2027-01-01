"""Give the recorded KV operations of a live engine to a ledger, step by step.

    python ledger_arm.py JOB.json

The ledger comes from the packages of the job, so the same operations can go to the one of an
older commit. If the job asks for it, the ledger first gets some of the steps with one change,
which it has to refuse. Then it gets the step as it was.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

Step = list[tuple[str, Any]]


def steps_of(stream: list[list[Any]]) -> list[Step]:
    """Return the operations of every step, as the packages of the job spell them."""

    from simllm.core import KvCacheAction, KvCacheWork

    def work(told: dict[str, Any]) -> Any:
        told = {**told, "action": KvCacheAction(told["action"])}
        return KvCacheWork(**told | {"block_ids": tuple(told["block_ids"])})

    return [[(name, work(told)) for name, told in step] for step in stream]


class Changes:
    """Change one thing in a step. Each change returns ``None`` if the step has no place for it."""

    def __init__(self) -> None:
        from simllm.core import KvCacheAction

        self.action = KvCacheAction
        #: the pages of each request after the last step
        self.rows: dict[str, tuple[str, ...]] = {}
        #: the requests that have taken pages of the tree for their own ones
        self.exchanged: set[str] = set()

    def all(self) -> dict[str, Callable[[Step], Step | None]]:
        return {
            "a request that gives back pages that it computed twice and takes none for them": (
                self.takes_none
            ),
            "a page that is free before its request has released it": self.free_too_early,
            "an eviction of a page that a request uses": self.evicts_a_used_page,
            "a page that two requests get": self.gives_a_page_twice,
            "a recompute of one token less than its request had, after an exchange of pages": (
                lambda step: self.recompute_of(step, -1)
            ),
            "a recompute of one token more than its request had, after an exchange of pages": (
                lambda step: self.recompute_of(step, 1)
            ),
        }

    def after(self, step: Step) -> None:
        """Remember what the next step can use."""

        for _, work in step:
            if work.action is self.action.WRITE and work.layer is None:
                self.rows[work.request_id] = work.block_ids
            elif work.action is self.action.FREE and work.cause == "duplicate-discard":
                self.exchanged.add(work.request_id)
            elif work.action is self.action.RECOMPUTE or work.cause == "request-release":
                self.exchanged.discard(work.request_id)
                self.rows.pop(work.request_id, None)

    def first(self, step: Step, action: Any, cause: str | None = None) -> int | None:
        for index, (_, work) in enumerate(step):
            if work.action is action and cause in (None, work.cause):
                return index
        return None

    def takes_none(self, step: Step) -> Step | None:
        at = self.first(step, self.action.FREE, "duplicate-discard")
        if at is None:
            return None
        request, missing = step[at][1].request_id, len(step[at][1].block_ids)
        end = at + 1
        while missing:  # the pages of the tree come in one operation for each number of users
            work = step[end][1]
            if work.request_id != request or work.action not in (
                self.action.RETAIN, self.action.TOUCH
            ):
                raise RuntimeError(f"{request} does not take the pages of the tree")
            missing -= len(work.block_ids)
            end += 1
        return step[: at + 1] + step[end:]

    def free_too_early(self, step: Step) -> Step | None:
        at = self.first(step, self.action.FREE)
        if at is None:
            return None
        request = step[at][1].request_id
        release = next(
            index
            for index, (_, work) in enumerate(step)
            if work.action is self.action.RELEASE and work.request_id == request
        )
        return step[:release] + [step[at]] + step[release:at] + step[at + 1 :]

    def evicts_a_used_page(self, step: Step) -> Step | None:
        at = self.first(step, self.action.EVICT)
        return None if at is None else self.with_page(step, at, self.used_page(step, None))

    def gives_a_page_twice(self, step: Step) -> Step | None:
        at = self.first(step, self.action.ALLOCATE)
        if at is None:
            return None
        return self.with_page(step, at, self.used_page(step, step[at][1].request_id))

    def used_page(self, step: Step, but_not_of: str | None) -> str | None:
        """Return a page of a request that keeps its pages in this step."""

        leaving = {work.request_id for _, work in step if work.action is self.action.RELEASE}
        pages = [
            row[-1]
            for request, row in self.rows.items()
            if request not in leaving and request != but_not_of
        ]
        return pages[0] if pages else None

    def with_page(self, step: Step, at: int, page: str | None) -> Step | None:
        """Put another page in the place of the first one of an operation."""

        if page is None:
            return None
        name, work = step[at]
        changed = replace(work, block_ids=(page, *work.block_ids[1:]))
        return [*step[:at], (name, changed), *step[at + 1 :]]

    def recompute_of(self, step: Step, more: int) -> Step | None:
        at = self.first(step, self.action.RECOMPUTE)
        if at is None or step[at][1].request_id not in self.exchanged:
            return None
        name, work = step[at]
        changed = replace(work, token_end=work.token_end + more)
        return [*step[:at], (name, changed), *step[at + 1 :]]


def refused(ledger: Any, step: Step) -> tuple[str | None, Any]:
    """Give a step to a copy of the ledger. Return its words and the copy."""

    copy = ledger.clone()
    try:
        copy.consume(step)
    except ValueError as error:
        return str(error), copy
    return None, copy


def run(job: dict[str, Any]) -> dict[str, Any]:
    sys.path.insert(0, job["packages"])
    import simllm
    from simllm.core import KvLifecycleLedger, KvPoolSpec

    if not Path(simllm.__file__).is_relative_to(job["packages"]):
        raise RuntimeError(f"simllm comes from {simllm.__file__}")
    stream = json.loads(Path(job["stream"]).read_text(encoding="utf-8"))
    steps, pool = steps_of(stream["steps"]), KvPoolSpec(**stream["pool"])
    ledger, changes = KvLifecycleLedger((pool,)), Changes()
    wanted = changes.all() if job["with_changes"] else {}
    found: dict[str, dict[str, Any]] = {}
    for index, step in enumerate(steps):
        for text in [text for text in wanted if text not in found]:
            changed = wanted[text](step)
            if changed is not None:
                before = ledger.report()
                message, _ = refused(ledger, changed)
                found[text] = {
                    "step": index,
                    "message": message,
                    "ledger_unchanged": ledger.report() == before,
                }
        message, after = refused(ledger, step)
        if message is not None:
            lost = [work.request_id for _, work in step if work.action.value == "recompute"]
            return {"refused_at": index, "message": message, "retracts": lost, "changes": found}
        ledger = after
        changes.after(step)
    return {"refused_at": None, "message": None, "steps": len(steps), "changes": found}


def main() -> None:
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    answer = json.dumps(run(job), indent=1, sort_keys=True)
    Path(job["out"]).joinpath("answer.json").write_text(answer, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
