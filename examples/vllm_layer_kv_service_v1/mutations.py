"""Change one thing in the KV operations of a step and see whether the runtime notices."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from simllm.core import KvCacheAction, KvCacheWork

READ, WRITE = KvCacheAction.READ, KvCacheAction.WRITE


class Step:
    """The operations of one step, in their order, for one change."""

    def __init__(self, graph: Any) -> None:
        self.graph = graph
        self.operations = list(graph.operations)
        accesses = [item.work for item in self.operations if self._layer(item) is not None]
        self.requests = list(dict.fromkeys(work.request_id for work in accesses))
        self.last_layer = max(work.layer for work in accesses)

    @staticmethod
    def _layer(operation: Any) -> int | None:
        return operation.work.layer if isinstance(operation.work, KvCacheWork) else None

    def find(self, action: KvCacheAction, layer: int | None, request: str) -> int:
        for index, operation in enumerate(self.operations):
            work = operation.work
            if isinstance(work, KvCacheWork) and (work.action, work.layer, work.request_id) == (
                action,
                layer,
                request,
            ):
                return index
        raise LookupError(f"no {action.value} of {request} in layer {layer}")

    def work(self, action: KvCacheAction, layer: int | None, request: str) -> KvCacheWork:
        return self.operations[self.find(action, layer, request)].work

    def change(
        self, action: KvCacheAction, at: int | None, request: str, /, **changes: Any
    ) -> None:
        index = self.find(action, at, request)
        operation = self.operations[index]
        self.operations[index] = replace(operation, work=replace(operation.work, **changes))

    def changed_graph(self) -> Any:
        """Return the graph of the operations, each after the one before it."""

        chain, before = [], ()
        for operation in self.operations:
            chain.append(replace(operation, participant_local_depends_on=before))
            before = (operation.operation_id,)
        return replace(self.graph, operations=tuple(chain), completion_operation_ids=before)


def _token_bytes(work: KvCacheWork) -> int:
    return work.byte_count // (work.token_end - work.token_start)


def _block_of_another(step: Step) -> None:
    mine, other = step.requests[:2]
    blocks = step.work(READ, 1, mine).block_ids
    foreign = [
        block for block in step.work(READ, 1, other).block_ids if block not in blocks
    ][-1]
    step.change(READ, 1, mine, block_ids=(*blocks[:-1], foreign))


def _blocks_in_the_wrong_order(step: Step) -> None:
    mine = step.requests[0]
    first, second, *rest = step.work(READ, 1, mine).block_ids
    step.change(READ, 1, mine, block_ids=(second, first, *rest))


def _no_write(step: Step) -> None:
    step.operations.pop(step.find(WRITE, 1, step.requests[0]))


def _written_twice(step: Step) -> None:
    index = step.find(WRITE, 1, step.requests[0])
    again = replace(step.operations[index], operation_id="written-again")
    step.operations.insert(index + 1, again)


def _late_write(step: Step) -> None:
    mine = step.requests[0]
    work = step.work(WRITE, 1, mine)
    step.change(
        WRITE,
        1,
        mine,
        token_start=work.token_start + 1,
        byte_count=work.byte_count - _token_bytes(work),
    )


def _read_before_write(step: Step) -> None:
    mine = step.requests[0]
    read = step.operations.pop(step.find(READ, 1, mine))
    step.operations.insert(step.find(WRITE, 1, mine), read)


def _short_read(step: Step) -> None:
    mine = step.requests[0]
    step.change(READ, 1, mine, token_end=step.work(READ, 1, mine).token_end - 1)


def _one_byte_more(step: Step) -> None:
    mine = step.requests[0]
    step.change(READ, 1, mine, byte_count=step.work(READ, 1, mine).byte_count + 1)


def _unknown_layer(step: Step) -> None:
    step.change(READ, step.last_layer, step.requests[0], layer=step.last_layer + 1)


def _long_read(step: Step) -> None:
    mine = step.requests[0]
    work = step.work(READ, 1, mine)
    step.change(
        READ,
        1,
        mine,
        token_end=work.token_end + 1,
        byte_count=work.byte_count + _token_bytes(work),
    )


def _no_allocation(step: Step) -> None:
    step.operations.pop(step.find(KvCacheAction.ALLOCATE, None, step.requests[0]))


MUTATIONS: dict[str, Callable[[Step], None]] = {
    "a read names a block of another request": _block_of_another,
    "a read names two blocks in the wrong order": _blocks_in_the_wrong_order,
    "a layer does not write": _no_write,
    "a layer writes twice": _written_twice,
    "a write starts one token late": _late_write,
    "a layer reads before it writes": _read_before_write,
    "a read ends one token early": _short_read,
    "a read has one byte more": _one_byte_more,
    "a layer that does not exist": _unknown_layer,
    "a read goes past the last written token": _long_read,
    "an allocation is missing": _no_allocation,
}


def refuse_all(graph: Any, runtime: Any, execute: Callable[[Any], Any]) -> dict[str, Any]:
    """Give every changed step to the runtime and return how it refused each."""

    ledger = runtime.kv_ledger
    (pool,) = ledger.pool_ids
    blocks = [str(index) for index in range(1, ledger.spec(pool).capacity_blocks + 1)]

    def state() -> Any:
        return (
            ledger.report(),
            [ledger.block_state(pool, block) for block in blocks],
            runtime.last_report,
        )

    answers = {}
    before = state()
    for name, change in MUTATIONS.items():
        step = Step(graph)
        change(step)
        try:
            execute(step.changed_graph())
        except ValueError as error:
            answers[name] = {
                "message": str(error),
                "ledger_unchanged": runtime.kv_ledger is ledger and state() == before,
            }
        else:
            answers[name] = {"message": None, "ledger_unchanged": False}
    return answers
