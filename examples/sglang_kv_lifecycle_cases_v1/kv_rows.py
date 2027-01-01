"""Turn the KV operations of a step into plain rows, in the same way for both engines."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def numbers(names: Iterable[str]) -> tuple[int, ...]:
    """Return the numbers of some pages."""

    return tuple(map(int, names))


def of_the_pool(works: Iterable[Any]) -> list[tuple]:
    """Return what happens to the pool.

    A row has the epoch, action, request, pages, first and last token, references and cause.
    """

    return [
        (
            work.placement_epoch,
            work.action.value,
            work.request_id,
            numbers(work.block_ids),
            work.token_start,
            work.token_end,
            work.reference_count,
            work.cause,
        )
        for work in works
        if work.layer is None
    ]


def of_the_layers(works: Iterable[Any], step: int) -> dict[int, list[tuple]]:
    """Return what each layer reads and writes.

    A row has the step, action, request, pages, first and last token and the bytes. The pages
    are names here, since most layers only have to be compared.
    """

    layers: dict[int, list[tuple]] = {}
    for work in works:
        if work.layer is not None:
            layers.setdefault(work.layer, []).append(
                (
                    step,
                    work.action.value,
                    work.request_id,
                    work.block_ids,
                    work.token_start,
                    work.token_end,
                    work.byte_count,
                )
            )
    return layers


def of_one_layer(layers: dict[int, list[tuple]], count: int) -> tuple[list[tuple], bool]:
    """Return the rows of the first layer, and whether all of so many layers have the same."""

    first = layers.get(0, [])
    same = sorted(layers) == [*range(count)] and all(rows == first for rows in layers.values())
    return [(*row[:3], numbers(row[3]), *row[4:]) for row in first], same
