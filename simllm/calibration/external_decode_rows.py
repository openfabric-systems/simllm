"""Single operations of a DeepSeek-V3 decode on H100 and on H200, out of NVIDIA's public tables.

Every row is one time in microseconds, and its key says what was measured:

* ``dispatch`` and ``combine``, the two exchanges of a layer with experts, by nodes of eight
  GPUs and by the tokens of a GPU,
* the routed experts of one GPU, by the GPUs that share the experts, by how the tokens are
  spread over them and by the tokens of all GPUs,
* the attention without its first product, by requests and tokens of context,
* the shared experts by tokens,
* matrix products by number format, tokens, and the width of the result and of the input.

The rows are a small part of the tables. This repository has them with the licence and the
notices of their source, for each GPU in a folder whose name is the SHA-256 of their file.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, TypeVar

if TYPE_CHECKING:
    from typing import Self

H100_DECODE_ROWS_SCHEMA = "simllm-h100-decode-rows-v1"
H100_DECODE_ROWS_SHA256 = "cda7740c21e5e687c7737b1b97b7ea231ea23e9f383b7fa445b34dcc34ecb0e7"
H200_DECODE_ROWS_SCHEMA = "simllm-h200-decode-rows-v1"
H200_DECODE_ROWS_SHA256 = "aac16db5481c696b8113864aabdb703b049b8f640e18446512b59a077af8c0f5"

_Rows = TypeVar("_Rows", bound="DecodeRows")


def _number(text: str) -> int:
    return int(text.split()[0])


def _sorted(table: Mapping) -> dict:
    """The same table with its steps in ascending order, on every level."""

    return {
        key: _sorted(table[key]) if isinstance(table[key], Mapping) else table[key]
        for key in sorted(table)
    }


@dataclass(frozen=True)
class DecodeRows:
    """The rows of one GPU by what was measured, each table in ascending order of its steps.

    :class:`H100DecodeRows` and :class:`H200DecodeRows` say which GPU it is.
    """

    #: ``dispatch`` or ``combine``, nodes, tokens of a GPU
    exchange: Mapping[str, Mapping[int, Mapping[int, float]]]
    #: GPUs, then the spread of the tokens and their number on all GPUs
    experts: Mapping[int, Mapping[tuple[str, int], float]]
    #: requests, tokens of context
    attention: Mapping[int, Mapping[int, float]]
    #: tokens
    shared_experts: Mapping[int, float]
    #: number format, width of the result and of the input, then tokens
    products: Mapping[tuple[str, int, int], Mapping[int, float]]
    source: str
    sha256: str

    @classmethod
    def from_rows(cls, rows: Mapping[str, float], *, source: str, sha256: str) -> Self:
        """Sort rows like ``dispatch/8 nodes/128 tokens`` into the tables."""

        exchange: dict = {}
        experts: dict = {}
        attention: dict = {}
        shared: dict = {}
        products: dict = {}
        for key, us in rows.items():
            if not (isinstance(us, float) and math.isfinite(us) and us > 0):
                raise ValueError(f"{key}: expected a positive number of microseconds")
            part, *rest = key.split("/")
            if part in ("dispatch", "combine"):
                nodes, tokens = map(_number, rest)
                exchange.setdefault(part, {}).setdefault(nodes, {})[tokens] = us
            elif part == "experts":
                gpus, load, tokens = rest
                experts.setdefault(_number(gpus), {})[load, _number(tokens)] = us
            elif part == "attention":
                requests, context = map(_number, rest)
                attention.setdefault(requests, {})[context] = us
            elif part == "shared experts":
                shared[_number(rest[0])] = us
            elif part == "matrix":
                kind, tokens, widths = rest
                wide, of = widths.split(" from ")
                products.setdefault((kind, int(wide), int(of)), {})[_number(tokens)] = us
            else:
                raise ValueError(f"{key}: no such part")
        tables = map(_sorted, (exchange, experts, attention, shared, products))
        return cls(*tables, source=source, sha256=sha256)


class H100DecodeRows(DecodeRows):
    """The rows of H100.

    The source has the same exchange for H200, and it does not say which GPU was measured.
    """

    device: ClassVar[str] = "h100"
    schema: ClassVar[str] = H100_DECODE_ROWS_SCHEMA


class H200DecodeRows(DecodeRows):
    """The rows of H200. Its products go on to 512 tokens, and those of H100 end at 256.

    The source has the same exchange for both GPUs, to the last digit. So these times are no
    measurement of H200, and a decode relies on the network to be as fast there as with H100.
    ``examples/h200_decode_exchange_v1`` says how far off that may be.
    """

    device: ClassVar[str] = "h200"
    schema: ClassVar[str] = H200_DECODE_ROWS_SCHEMA


def _folder(sha256: str) -> Path:
    root = Path(__file__).resolve().parents[2]
    return root / "offline/calibration/external-databases" / sha256


def default_h100_decode_rows_dir() -> Path:
    """The folder with the rows of H100 in this repository."""

    return _folder(H100_DECODE_ROWS_SHA256)


def default_h200_decode_rows_dir() -> Path:
    """The folder with the rows of H200 in this repository."""

    return _folder(H200_DECODE_ROWS_SHA256)


def _load(kind: type[_Rows], path: Path) -> _Rows:
    raw = (path / "rows.json").read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    if sha256 != path.name:
        raise ValueError(f"{path.name}: rows.json has the SHA-256 {sha256}")
    payload = json.loads(raw)
    if payload["schema"] != kind.schema:
        raise ValueError(f"{path.name}: unknown schema {payload['schema']!r}")
    return kind.from_rows(payload["rows_us"], source=payload["source"], sha256=sha256)


def load_h100_decode_rows(folder: str | os.PathLike[str] | None = None) -> H100DecodeRows:
    """Read the rows of H100 in this repository, or in another folder with such a name."""

    return _load(H100DecodeRows, default_h100_decode_rows_dir() if folder is None else Path(folder))


def load_h200_decode_rows(folder: str | os.PathLike[str] | None = None) -> H200DecodeRows:
    """Read the rows of H200 in this repository, or in another folder with such a name."""

    return _load(H200DecodeRows, default_h200_decode_rows_dir() if folder is None else Path(folder))


__all__ = [
    "H100_DECODE_ROWS_SCHEMA",
    "H100_DECODE_ROWS_SHA256",
    "H200_DECODE_ROWS_SCHEMA",
    "H200_DECODE_ROWS_SHA256",
    "DecodeRows",
    "H100DecodeRows",
    "H200DecodeRows",
    "default_h100_decode_rows_dir",
    "default_h200_decode_rows_dir",
    "load_h100_decode_rows",
    "load_h200_decode_rows",
]
