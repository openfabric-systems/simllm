"""The rule of h200_rule.py on two other engines, whose rows of both GPUs were read before it.

    python -I other_engines.py FOLDER          # `other_engines` of expectations.json

FOLDER has the twelve files that tables.json names for the other engines, each under its path
there, in the folders h100_sxm and h200_sxm. The program needs pyarrow. A byte of weights saves
what it saves in the rule, and nothing here is fitted to these rows.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from statistics import median

STUDY = Path(__file__).resolve().parent
sys.path[:0] = [str(STUDY), str(STUDY.parent / "decode_exchange_overlap_v1")]

import decode_rule as decode
import h200_rule as rule

FILES = json.loads((STUDY / "tables.json").read_text(encoding="utf-8"))["other engines"]["files"]
TRT, VLLM = "TensorRT-LLM 1.3.0", "vLLM 0.24.0"
#: with the first product, which is no part of the rows of SGLang
WHOLE_ATTENTION = {
    "FP8": rule.ATTENTION_BYTES + 2112 * decode.WIDE,
    "BF16": 2 * (rule.ATTENTION_BYTES + 2112 * decode.WIDE) - 2 * (2 * 128 * 128 * 512),
}
#: the table of the experts has the tokens that one GPU got by chance
NO_KEY = ("latency", "device", "rank0_num_tokens")
Pairs = dict[tuple, tuple[float, float]]


def pairs(folder: Path, name: str) -> Iterator[tuple[dict, float, float]]:
    """The rows that both GPUs have with the same keys, with the time of each in microseconds."""

    import pyarrow.parquet

    found = []
    for gpu in ("h100_sxm", "h200_sxm"):
        file = FILES[name][gpu]
        path = folder / gpu / file["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != file["sha256"]:
            raise ValueError(f"{path} is not the registered file")
        rows: dict[tuple, tuple[dict, float]] = {}
        for row in pyarrow.parquet.ParquetFile(path).read().to_pylist():
            key = tuple(str(value) for name, value in row.items() if name not in NO_KEY)
            rows.setdefault(key, (row, 1e3 * float(row["latency"])))  # the first one counts
        found.append(rows)
    one, other = found
    for key, (row, us) in one.items():
        if key in other:
            yield row, us, other[key][1]


def products(folder: Path, name: str) -> dict[str, Pairs]:
    """The products of the decode, by tokens, with the same kernel on both GPUs."""

    out: dict[str, Pairs] = {f"{n} from {k}, {kind}": {} for kind, n, k in rule.PRODUCTS}
    for row, h100, h200 in pairs(folder, name):
        one = f"{row['n']} from {row['k']}, {row['gemm_dtype']}"
        tokens = int(row["m"])
        if one in out and tokens in (*decode.PRODUCT_TOKENS, rule.BUSY):
            out[one].setdefault((tokens,), (h100, h200))
    return out


def attentions(folder: Path, name: str) -> dict[str, Pairs]:
    """The whole attention with 128 heads, by requests and tokens of context."""

    out: dict[str, Pairs] = {}
    for row, h100, h200 in pairs(folder, name):
        requests, context = int(row["batch_size"]), int(row["step"])
        if int(row["num_heads"]) != 128 or requests not in decode.POWERS:
            continue
        if 4 <= context and context in decode.contexts(requests):
            weights = "FP8" if row["gemm_type"] == "fp8_block" else "BF16"
            kind = f"{weights} weights, {row['kernel_source']}, {row['kv_cache_dtype']} cache"
            out.setdefault(kind, {})[requests, context] = h100, h200
    return out


def experts(folder: Path, name: str) -> Pairs:
    """The routed experts of 16 to 128 GPUs, without a placement after their load.

    Only the rows for 2, 4 and 8 tokens on all GPUs, where the time does not depend on the
    tokens. With more of them the two GPUs got different tokens by chance.
    """

    out: Pairs = {}
    for row, h100, h200 in pairs(folder, name):
        gpus, tokens = int(row["moe_ep_size"]), int(row["num_tokens"])
        kind = int(row["hidden_size"]), int(row["num_experts"]), row["distribution"]
        few = 16 <= gpus <= 128 and tokens in (2, 4, 8)
        if few and kind == (decode.WIDE, 256, "power_law_1.01"):
            out[gpus, tokens] = h100, h200
    return out


def cached_token_ns(folder: Path, name: str) -> dict[str, list[float]]:
    """What one more token of context takes for each request on H100 and on H200.

    The attention kernel alone, for 64 requests, between 1,024 and 16,384 tokens.
    """

    found: dict[int, dict[int, tuple[float, float]]] = {}
    for row, h100, h200 in pairs(folder, name):
        context = int(row["isl"]) + int(row["step"])
        kind = int(row["batch_size"]), row["kv_cache_dtype"]
        if kind == (64, "bfloat16") and context in (1024, 16384):
            found.setdefault(int(row["num_heads"]), {})[context] = h100, h200
    return {
        f"{heads} heads": [
            round(1e3 * (found[heads][16384][gpu] - found[heads][1024][gpu]) / 15360 / 64, 3)
            for gpu in (0, 1)
        ]
        for heads in (16, 32, 64, 128)
    }


def met(found: Pairs, predicted: dict[tuple, float]) -> dict[str, float]:
    """How well the rule gives the H200 row from the H100 one."""

    errors = sorted(100 * (predicted[key] / h200 - 1) for key, (_, h200) in found.items())
    return {
        "rows": len(errors),
        "median_error_percent": round(median(errors), 1),
        **{
            f"within_{limit}_percent": sum(abs(one) <= limit for one in errors)
            for limit in (5, 10, 15)
        },
    }


def growth(found: Pairs) -> float:
    """How much of the time for the context is left on H200, from 256 tokens to the longest."""

    sums = [0.0, 0.0]
    for requests in (1, 2, 4, 8, 16, 32, 64, 128):
        steps = [n for r, n in found if r == requests and n >= 256]
        for gpu in (0, 1):
            first, last = (found[requests, at(steps)][gpu] for at in (min, max))
            sums[gpu] += last - first
    return round(sums[1] / sums[0], 2)


def check(folder: Path) -> dict:
    h100 = rule.on_h100()
    saved = rule.byte_us(h100) * (1 - rule.H100_MEMORY / rule.H200_MEMORY)
    out: dict[str, dict] = {"products": {}, "attention": {}, "experts": {}}
    for engine, name in ((TRT, "products, TensorRT-LLM"), (VLLM, "products, vLLM")):
        for one, found in products(folder, name).items():
            n, rest = one.split(" from ")
            k, kind = rest.split(", ")
            less = saved * rule.product_bytes((kind, int(n), int(k)))
            busy = found[(rule.BUSY,)][0] / rule.BUSY
            guess = {
                key: min(one_h100, max(one_h100 - less, key[0] * busy))
                for key, (one_h100, _) in found.items()
            }
            few = [a - b for (tokens,), (a, b) in found.items() if tokens <= 128]
            out["products"][f"{engine}, {one}"] = {
                "rule_saves_us": round(less, 1),
                "saved_us_up_to_128_tokens": round(median(few), 1),
                **met(found, guess),
            }
    for engine, name in ((TRT, "attention, TensorRT-LLM"), (VLLM, "attention, vLLM")):
        for kind, found in sorted(attentions(folder, name).items()):
            less = saved * WHOLE_ATTENTION[kind.split()[0]]
            out["attention"][f"{engine}, {kind}"] = {
                "rule_saves_us": round(less, 1),
                "saved_us": round(median(a - b for a, b in found.values()), 1),
                "time_for_the_context_left": growth(found),
                **met(found, {key: a - less for key, (a, _) in found.items()}),
            }
    found = experts(folder, "experts, TensorRT-LLM")
    less = {key: saved * decode.EXPERT_BYTES * 256 / key[0] for key in found}
    out["experts"][TRT] = {
        "rule_saves_us_for_each": round(saved * decode.EXPERT_BYTES, 2),
        "saved_us_for_each": round(
            median((a - b) * key[0] / 256 for key, (a, b) in found.items()), 2
        ),
        **met(found, {key: a - less[key] for key, (a, _) in found.items()}),
    }
    kernel = cached_token_ns(folder, "attention kernel, TensorRT-LLM")
    return {**out, "cached_token_ns_on_h100_and_h200": kernel}


def main() -> None:
    print(json.dumps(check(Path(sys.argv[1])), indent=1))


if __name__ == "__main__":
    main()
