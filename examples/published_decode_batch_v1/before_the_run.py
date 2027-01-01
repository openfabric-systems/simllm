"""What the rule says with numbers that were public before the freeze. Nothing here is scored.

    python before_the_run.py

No row of the H100 tables is used. In their place stand
* DeepEP's README for the exchange, in proportion to the tokens,
* DeepSeek's trace for the experts: 128 us for 1,024 tokens on two of them, which are eight
  blocks of 128, in proportion to the blocks,
* the H200 tables of this repository for the attention and the other matrix products.

So this shows what was expected before the tables were read, and how far the rule alone
already leads to the published numbers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parents[1]):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import rule

from simllm.calibration.external_db import ExternalOperationDatabase

BLOCKS_OF_A_ROW = {f"{load}/{tokens} tokens": at for at, load, tokens in rule.EXPERT_POINTS}


def h200_rows():
    database = ExternalOperationDatabase.load()

    def product(tokens: int, n: int, k: int, kind: str = "fp8_block") -> float:
        return 1e3 * database.query_gemm(m=tokens, n=n, k=k, quant_mode=kind).latency_ms

    def attention(tokens: int, length: int) -> float:
        # Its shortest row has three tokens. The rule adds the first product, this module has it.
        key = ("bfloat16", "fp8_block", 128, tokens, 3 if length == 1 else length + 1)
        whole = 1e3 * database.served_latency("generation_mla_module", key)
        return whole - product(tokens, 2048, 7168) * 2112 / 2048

    def row(key: str) -> float:
        part, _, rest = key.partition("/")
        if part == "experts":
            return 128.0 * BLOCKS_OF_A_ROW[rest.partition("/")[2]] / 8
        if part == "attention":
            tokens, length = (int(x.split()[0]) for x in rest.split("/")[1:])
            return attention(tokens, length)
        if part == "shared experts":
            tokens = int(rest.split()[0])
            return product(tokens, 4096, 7168) + product(tokens, 7168, 2048)
        if part == "matrix":
            kind, tokens, shape = rest.split("/")
            n, k = (int(x) for x in shape.split(" from "))
            return product(int(tokens.split()[0]), n, k, kind)
        raise KeyError(key)

    return row


def main() -> None:
    rows, setting = h200_rows(), rule.OTHERS["exchange from DeepEP's README"]
    answer = {
        "anchors": rule.anchors(rows, setting),
        "gain_percent": {
            "256 tokens": rule.gain(rows, 256, setting),
            "simulated MTP": rule.gain(rows, 256, setting, slow=True),
        },
        "parts_us": {f"{tokens} tokens": vars(rule.parts(rows, tokens, setting)) for tokens in (128, 256)},
    }
    print(json.dumps(answer, indent=1))


if __name__ == "__main__":
    main()
