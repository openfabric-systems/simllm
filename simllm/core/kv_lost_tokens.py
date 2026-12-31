"""Which tokens the requests of a KV pool have lost and not got back.

A serving framework takes all blocks from one request when its pool is full, and lets the
request start again. The tokens that it had are lost, and they come back in two ways: a
later step computes them once more, or the request finds them in the prefix cache.
:class:`LostTokens` keeps them until then, so the KV ledger can say of every write and every
prefix hit how many lost tokens it brings back.
"""

from __future__ import annotations

#: intervals of tokens ``(first, end)`` in rising order that do not overlap
Spans = tuple[tuple[int, int], ...]


def tokens_in(spans: Spans, start: int, end: int) -> int:
    """Return how many tokens of ``[start, end)`` are in the intervals."""

    return sum(max(min(stop, end) - max(first, start), 0) for first, stop in spans)


class LostTokens:
    """The missing tokens of every request."""

    def __init__(self) -> None:
        self._missing: dict[str, Spans] = {}
        #: how many tokens are missing in all
        self.count = 0

    def clone(self) -> LostTokens:
        """Return an independent copy."""

        copy = LostTokens()
        copy._missing = dict(self._missing)
        copy.count = self.count
        return copy

    def of(self, request_id: str) -> int:
        """Return how many tokens one request misses."""

        return sum(stop - first for first, stop in self._missing.get(request_id, ()))

    def lose(self, request_id: str, start: int, end: int) -> None:
        """Take ``[start, end)`` from a request. What it misses already stays missing once."""

        missing = self._missing.get(request_id, ())
        self.count += end - start - tokens_in(missing, start, end)
        apart = []
        for first, stop in missing:
            if stop < start or first > end:
                apart.append((first, stop))
            else:
                start, end = min(first, start), max(stop, end)
        self._missing[request_id] = tuple(sorted([*apart, (start, end)]))

    def bring_back(self, request_id: str, start: int, end: int) -> Spans:
        """Give a request ``[start, end)`` and return which of these tokens were missing."""

        missing = self._missing.get(request_id)
        if missing is None:
            return ()
        back, rest = [], []
        for first, stop in missing:
            low, high = max(first, start), min(stop, end)
            if low >= high:
                rest.append((first, stop))
                continue
            back.append((low, high))
            rest.extend(span for span in ((first, low), (high, stop)) if span[0] < span[1])
        self.count -= sum(high - low for low, high in back)
        if rest:
            self._missing[request_id] = tuple(rest)
        else:
            del self._missing[request_id]
        return tuple(back)


__all__ = ["LostTokens", "Spans", "tokens_in"]
