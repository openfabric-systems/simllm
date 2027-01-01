"""What the source measured of an exchange on H100 and on H200.

    python -I one_node.py FOLDER > one_node.json

This was written after the scored run, and no score depends on it. The exchange of the study has
the same times on both GPUs. A later release has both on one node, where no message takes the
network. FOLDER has the four files of `FILES`, each under its path in the source. The program
needs pyarrow.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from statistics import median

GPUS = ("h100_sxm", "h200_sxm")
STUDIED = "comm/sglang/0.5.6.post2/wideep_deepep_ll_perf.parquet"
ONE_NODE = "comm/sglang/0.5.12/wideep_deepep_ll_perf.parquet"
FILES = {
    f"h100_sxm/{STUDIED}": "49f8bce1866237556aee3d99a52a1a62453499dbc296318900d09937dd8cad3d",
    f"h200_sxm/{STUDIED}": "e3f0e2bde9396aa4a7f521a06766bbbcce648161fab32543e0f1381c1a751f42",
    f"h100_sxm/{ONE_NODE}": "6a280dc2a174e2fa902632efc791caa74db8030c4ddee9eed668eb4acb739476",
    f"h200_sxm/{ONE_NODE}": "72aa9bf9c8bea6822b0990c275e26d183f1a437a750e8bb26d48f397cd14de80",
}
TIMES = {"dispatch": "dispatch_avg_t_us", "combine": "combine_avg_t_us"}
CASE = ("node_num", "hidden_size", "num_topk", "num_experts", "num_token")


def read(folder: Path, name: str) -> list[list[dict]]:
    """The rows of a file on both GPUs."""

    import pyarrow.parquet as pq

    for gpu in GPUS:
        found = hashlib.sha256((folder / gpu / name).read_bytes()).hexdigest()
        if found != FILES[f"{gpu}/{name}"]:
            raise ValueError(f"{gpu}/{name} is not the registered file")
    return [pq.read_table(folder / gpu / name).to_pylist() for gpu in GPUS]


def without_the_name(rows: list[dict]) -> list[tuple]:
    return sorted(
        tuple((column, str(value)) for column, value in row.items() if column != "device")
        for row in rows
    )


def summary(folder: Path) -> dict:
    studied = read(folder, STUDIED)
    h100, h200 = (
        {tuple(row[column] for column in CASE): row for row in rows}
        for rows in read(folder, ONE_NODE)
    )
    assert h100.keys() == h200.keys()
    ours = [case for case in sorted(h100) if case[:4] == (1, 7168, 8, 256)]
    ratios = {
        what: [h200[case][column] / h100[case][column] for case in h100]
        for what, column in TIMES.items()
    }
    return {
        "repository": "https://github.com/ai-dynamo/aiconfigurator",
        "commit": "6cd6f9686ab7de6e8fb28171d6e350ee0aa4ed39",
        "folder": "aic-core/src/aiconfigurator_core/systems/data/",
        "files_sha256": FILES,
        "copyright": "Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. "
        "All rights reserved.",
        "licence": "Apache-2.0",
        "changes": "Single rows of the files of release 0.5.12 and figures worked out from them.",
        "exchange_of_the_study": {
            "rows": len(studied[0]),
            "equal_but_for_the_name_of_the_gpu": without_the_name(studied[0])
            == without_the_name(studied[1]),
            "nodes": sorted({row["node_num"] for row in studied[0]}),
        },
        "one_node": {
            "cases": len(h100),
            "h200_over_h100": {
                what: {
                    "least": round(min(found), 3),
                    "median": round(median(found), 3),
                    "most": round(max(found), 3),
                }
                for what, found in ratios.items()
            },
            "us_with_8_of_256_experts_and_7168_numbers": {
                what: {
                    gpu: {str(case[4]): round(rows[case][column], 3) for case in ours}
                    for gpu, rows in (("h100", h100), ("h200", h200))
                }
                for what, column in TIMES.items()
            },
        },
    }


if __name__ == "__main__":
    print(json.dumps(summary(Path(sys.argv[1])), indent=1))
