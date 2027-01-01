"""Take the rows of this study out of NVIDIA's public tables.

    python -I read_gpu_rows.py h100 FOLDER OUTPUT    # OUTPUT/h100_rows.json
    python -I read_gpu_rows.py h200 FOLDER OUTPUT    # OUTPUT/DIGEST/rows.json

FOLDER has the files that tables.json names for the GPU, each under its path there. They
lie below ``https://raw.githubusercontent.com/ai-dynamo/aiconfigurator/`` and the commit. The
program needs pyarrow. It refuses a file with another hash, and it reads the frozen list of
rows and nothing else. DIGEST is the SHA-256 of the file in that folder.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path

STUDY = Path(__file__).resolve().parent
# Only these three folders of this repository, because -I leaves out the one of this file too.
sys.path[:0] = [
    str(STUDY),
    str(STUDY.parent / "decode_exchange_overlap_v1"),
    str(STUDY.parent / "published_decode_batch_v1"),
]

import decode_rule
import h200_rule
import read_tables as published

TABLES = json.loads((STUDY / "tables.json").read_text(encoding="utf-8"))
KEYS = {"h100": h200_rule.h100_keys, "h200": h200_rule.keys}


def wanted(key: str) -> tuple[str, dict, str, str]:
    """Part, values of the key columns, column of the time and its unit for a row."""

    part = key.split("/")[0]
    if part == "experts":
        _, gpus, load, tokens = key.split("/")
        _, where, column, unit = published.wanted(f"experts/0.5.6.post2/{load}/{tokens}")
        return part, {**where, "moe_ep_size": published.first_number(gpus)}, column, unit
    _, where, column, unit = published.wanted(decode_rule.name_in_core72(key))
    return "exchange" if part in decode_rule.MESSAGE_BYTES else part, where, column, unit


def read(gpu: str, folder: Path, load: Callable[[Path, list[str]], published.Columns]) -> dict:
    keys = {key: wanted(key) for part in KEYS[gpu]().values() for key in part}
    source, files = TABLES[gpu], {}
    tables = {}
    for name, file in source["files"].items():
        path = folder / file["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != file["sha256"]:
            raise ValueError(f"{path} is not the registered file")
        files[file["path"]] = file["sha256"]
        needed: set[str] = set()
        for part, where, column, _ in keys.values():
            if part == name:
                needed |= {*where, column}
        tables[name] = load(path, sorted(needed))
    return {
        "schema": f"simllm-{gpu}-decode-rows-v1",
        "source": source["source"],
        "repository": TABLES["repository"],
        "commit": TABLES["commit"],
        "folder": source["folder"],
        "files_sha256": files,
        **published.NOTICE,
        "changes": "Single rows of these tables. Their times were converted to microseconds.",
        "rows_us": {
            key: published.picked(tables[part], where, column, unit)
            for key, (part, where, column, unit) in keys.items()
        },
    }


def main() -> None:
    gpu, *places = sys.argv[1:]
    folder, output = map(Path, places)
    found = read(gpu, folder, published.with_pyarrow)
    raw = (json.dumps(found, indent=1) + "\n").encode("utf-8")
    place = output / hashlib.sha256(raw).hexdigest() if gpu == "h200" else output
    place.mkdir(parents=True, exist_ok=True)
    (place / ("rows.json" if gpu == "h200" else "h100_rows.json")).write_bytes(raw)
    print(len(found["rows_us"]), "rows in", place.name)


if __name__ == "__main__":
    main()
