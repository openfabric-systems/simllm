"""Take the rows of decode_rule.py out of NVIDIA's public H100 tables.

    python -I read_rows.py FOLDER OUTPUT

FOLDER has five of the seven files that the study of CORE-72 has registered, each under its
path there. They lie below ``https://raw.githubusercontent.com/ai-dynamo/aiconfigurator/`` and
the commit. The program needs pyarrow. It refuses a file with another hash, and it reads the
frozen list of rows and nothing else. They go to ``OUTPUT/DIGEST/rows.json``, and DIGEST is the
SHA-256 of that file.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path

STUDY = Path(__file__).resolve().parent
# Only these two folders of this repository, because -I leaves out the one of this file too.
sys.path[:0] = [str(STUDY), str(STUDY.parent / "published_decode_batch_v1")]

import decode_rule
import read_tables as published

EXPECTED = json.loads((STUDY / "expectations.json").read_text(encoding="utf-8"))
FILES = {name: published.TABLES["files"][name] for name in EXPECTED["tables"]["files"]}


def wanted(key: str) -> tuple[str, dict, str, str]:
    """File, values of the key columns, column of the time and its unit for a row."""

    if not key.startswith("experts/"):
        return published.wanted(decode_rule.name_in_core72(key))
    _, gpus, load, tokens = key.split("/")
    file, where, column, unit = published.wanted(f"experts/0.5.6.post2/{load}/{tokens}")
    return file, {**where, "moe_ep_size": published.first_number(gpus)}, column, unit


def read(folder: Path, load: Callable[[Path, list[str]], published.Columns]) -> dict:
    keys = {key: wanted(key) for part in decode_rule.keys().values() for key in part}
    tables = {}
    for name, file in FILES.items():
        path = folder / file["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != file["sha256"]:
            raise ValueError(f"{path} is not the registered file")
        needed: set[str] = set()
        for where_from, where, column, _ in keys.values():
            if where_from == name:
                needed |= {*where, column}
        tables[name] = load(path, sorted(needed))
    source = {name: published.TABLES[name] for name in ("repository", "commit", "folder")}
    return {
        "schema": "simllm-h100-decode-rows-v1",
        "source": (
            "NVIDIA AIConfigurator h100_sxm at commit "
            f"{source['commit'][:12]}, single operations of SGLang 0.5.6.post2 and 0.5.9"
        ),
        **source,
        "files_sha256": {file["path"]: file["sha256"] for file in FILES.values()},
        **published.NOTICE,
        "changes": "Single rows of five tables. Their times were converted to microseconds.",
        "rows_us": {
            key: published.picked(tables[file], where, column, unit)
            for key, (file, where, column, unit) in keys.items()
        },
    }


def main() -> None:
    folder, output = (Path(argument) for argument in sys.argv[1:])
    found = read(folder, published.with_pyarrow)
    raw = (json.dumps(found, indent=1) + "\n").encode("utf-8")
    place = output / hashlib.sha256(raw).hexdigest()
    place.mkdir(parents=True)
    (place / "rows.json").write_bytes(raw)
    print(len(found["rows_us"]), "rows in", place.name)


if __name__ == "__main__":
    main()
