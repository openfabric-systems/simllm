"""Take the rows that the rule asks for out of NVIDIA's public H100 tables.

    python -I read_tables.py FOLDER rows.json

FOLDER has the seven files of `tables` in expectations.json, each under its path there. They
lie below ``https://raw.githubusercontent.com/ai-dynamo/aiconfigurator/COMMIT/`` and the
`folder`. The program needs pyarrow. It refuses a file with another hash, and it reads the
frozen list of rows and nothing else.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

EXPECTED = json.loads((Path(__file__).resolve().parent / "expectations.json").read_text("utf-8"))
TABLES = EXPECTED["tables"]
SELECTION = TABLES["selection"]
TO_US = {"us": 1, "ms": 1000}
NOTICE = {
    "copyright": "Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
    "licence": "Apache-2.0",
    "changes": "Single rows of seven tables. Their times were converted to microseconds.",
}
Columns = dict[str, list]


def first_number(text: str) -> int:
    return int(text.split()[0])


def wanted(key: str) -> tuple[str, dict, str, str]:
    """File, values of the key columns, column of the time and its unit for a row of the rule."""

    part, *rest = key.split("/")
    if part in ("dispatch", "combine"):
        how = SELECTION["dispatch, combine"]
        file, found = "exchange", [first_number(text) for text in rest]
        column = how["value"][("dispatch", "combine").index(part)]
    else:
        how, column = SELECTION[part], SELECTION[part]["value"]
        if part == "experts":
            file, found = f"experts/{rest[0]}", [rest[1], first_number(rest[2])]
        elif part == "attention":
            file, found = f"attention/{rest[0]}", [first_number(text) for text in rest[1:]]
        elif part == "shared experts":
            file, found = part, [first_number(rest[0])]
        else:
            n, k = rest[2].split(" from ")
            file, found = part, [rest[0], first_number(rest[1]), int(n), int(k)]
    where = {**how["fixed"], **dict(zip(how["from_the_key"], found, strict=True))}
    return file, where, column, how["unit"]


def picked(columns: Columns, where: dict, column: str, unit: str) -> float:
    """The time of the only row with these values, in microseconds."""

    rows = [
        index
        for index, values in enumerate(zip(*(columns[name] for name in where), strict=True))
        if list(values) == list(where.values())
    ]
    if len(rows) != 1:
        raise ValueError(f"{len(rows)} rows have {where}")
    return float(Decimal(str(columns[column][rows[0]])) * TO_US[unit])


def read(folder: Path, load: Callable[[Path, list[str]], Columns]) -> dict:
    keys = {key: wanted(key) for key in EXPECTED["rows"]}
    tables = {}
    for name, file in TABLES["files"].items():
        path = folder / file["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != file["sha256"]:
            raise ValueError(f"{path} is not the registered file")
        needed: set[str] = set()
        for where_from, where, column, _ in keys.values():
            if where_from == name:
                needed |= {*where, column}
        tables[name] = load(path, sorted(needed))
    return {
        "schema": "simllm-published-decode-batch-rows-v1",
        "source": {name: TABLES[name] for name in ("repository", "commit", "folder")},
        "files_sha256": {name: file["sha256"] for name, file in TABLES["files"].items()},
        **NOTICE,
        "rows_us": {
            key: picked(tables[file], where, column, unit)
            for key, (file, where, column, unit) in keys.items()
        },
    }


def with_pyarrow(path: Path, names: list[str]) -> Columns:
    import pyarrow.parquet

    return pyarrow.parquet.ParquetFile(path).read(columns=names).to_pydict()


def main() -> None:
    folder, output = (Path(argument) for argument in sys.argv[1:])
    found = read(folder, with_pyarrow)
    output.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(len(found["rows_us"]), "rows")


if __name__ == "__main__":
    main()
