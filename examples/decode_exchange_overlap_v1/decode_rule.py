"""The rule for a decode with its exchange, and what it says before the tables are read.

    python decode_rule.py        # the predictions of expectations.json

The rule takes its times from rows of NVIDIA's H100 tables. The study of CORE-72 published
some of them, and `filled` puts a mechanism in the place of every other one. So this file gives
the predictions now, and the answers of the same rule once all rows are there. expectations.md
explains both. Times are in microseconds. Nothing of the code that will be tested is used here.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path

PUBLISHED = Path(__file__).resolve().parents[1] / "published_decode_batch_v1" / "rows.json"
Rows = Mapping[str, float]

LAYERS, DENSE_LAYERS = 61, 3
WIDE, ROUTED, TOP_K, EXPERTS, BLOCK = 7168, 2048, 8, 256, 128
#: of a token on its way to one of its experts, and of the result on its way back
MESSAGE_BYTES = {"dispatch": WIDE, "combine": 2 * WIDE}
EXPERT_BYTES = 3 * WIDE * ROUTED
MEMORY_BYTES_PER_US, NETWORK_BYTES_PER_US = 3.35e6, 5e4  # an H100 and 400 Gbit/s, full speed
#: DeepSeek's published trace and SGLang's article, as in the study of CORE-72
ROUTER, NORM, REST, DISPATCH_KERNELS, COMBINE_KERNELS = 24.0, 5.0, 5.0, 30.0, 39.0
BEFORE_THE_KERNEL = 63.0 / 148.0

GPUS = (16, 32, 64, 72)
NODES = (2, 4, 8)
EXCHANGE_TOKENS = (2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 256)
PRODUCT_TOKENS = (1, 2, 4, 8, 16, 32, 48, 64, 80, 96, 128, 160, 192, 256)
POWERS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
CONTEXTS = (1, *(2**n for n in range(2, 15)))
LONGEST = {32: 4096, 64: 4096, 128: 2048, 256: 1024}
#: format, width of the result and of the input
ATTENTION_IN = ("fp8_block", 2048, WIDE)
DENSE_IN, DENSE_OUT = ("fp8_block", 16384, WIDE), ("fp8_block", WIDE, 16384)
VOCABULARY = ("bfloat16", 65536, WIDE)
#: for every width the blocks of 128 tokens on its GPU, the load and the tokens of all GPUs
EXPERT_ROWS = {
    16: ((16.0, "uniform", 2048), (21.15, "power_law_0.6", 2048)),
    32: ((8.0, "uniform", 4096), (11.61, "power_law_0.6", 2048), (18.47, "power_law_0.6", 4096)),
    64: ((4.0, "uniform", 4096), (8.0, "uniform", 8192), (20.23, "power_law_0.6", 8192)),
}
#: the rule does not need these. They only test the mechanism
OTHER_EXPERT_ROWS = {
    16: ((16.0, "uniform", 1024), (15.5, "power_law_0.6", 1024)),
    32: ((8.0, "uniform", 2048),),
    64: ((4.0, "uniform", 1024), (4.0, "uniform", 2048), (11.12, "power_law_0.6", 4096)),
    128: (
        (2.0, "uniform", 2048), (4.0, "uniform", 8192), (8.0, "uniform", 16384),
        (12.97, "power_law_0.6", 8192), (25.07, "power_law_0.6", 16384),
    ),
}
#: how unevenly the experts are used after their placement. The first is from the statistics
#: over the whole published run, the second from the single steps of that run
STATISTICS, RUN = 0.031, 0.119
#: the mean of the largest of so many normal numbers
LARGEST_OF = {16: 1.76599, 32: 2.06967, 64: 2.34373, 72: 2.38785}


def line(points: Mapping[float, float], x: float) -> float:
    """A straight line between neighbours. It goes on beyond the first and the last."""

    for low, high in pairwise(points):
        if x < high:
            break
    return points[low] + (x - low) * (points[high] - points[low]) / (high - low)


# The rows


def contexts(requests: int) -> tuple[int, ...]:
    return tuple(n for n in CONTEXTS if n <= LONGEST.get(requests, CONTEXTS[-1]))


def exchange_key(what: str, nodes: int, tokens: int) -> str:
    return f"{what}/{nodes} nodes/{tokens} tokens"


def expert_key(gpus: int, load: str, tokens: int) -> str:
    return f"experts/{gpus} GPUs/{load}/{tokens} tokens"


def attention_key(requests: int, context: int) -> str:
    return f"attention/{requests} requests/{context} context"


def shared_key(tokens: int) -> str:
    return f"shared experts/{tokens} tokens"


def product_key(product: tuple[str, int, int], tokens: int) -> str:
    kind, n, k = product
    return f"matrix/{kind}/{tokens} tokens/{n} from {k}"


def keys() -> dict[str, list[str]]:
    """Every row of this study, by part."""

    return {
        "exchange": [
            exchange_key(what, nodes, t)
            for what in MESSAGE_BYTES for nodes in NODES for t in EXCHANGE_TOKENS
        ],
        "experts": [
            expert_key(gpus, load, tokens)
            for table in (EXPERT_ROWS, OTHER_EXPERT_ROWS)
            for gpus, rows in table.items() for _, load, tokens in rows
        ],
        "attention": [attention_key(r, n) for r in POWERS for n in contexts(r)],
        "shared experts": [shared_key(t) for t in POWERS],
        "matrix": [
            product_key(product, t)
            for product in (ATTENTION_IN, DENSE_IN, DENSE_OUT, VOCABULARY)
            for t in PRODUCT_TOKENS
        ],
    }


def name_in_core72(key: str) -> str:
    """The same row in the study of CORE-72, which had 64 GPUs and several releases."""

    part, rest = key.split("/", 1)
    if part in MESSAGE_BYTES:
        return f"{part}/{rest.replace(' nodes/', ' nodes/256 experts/')}"
    if part == "attention":
        return f"attention/0.5.9/{rest}"
    return key.replace("experts/64 GPUs/", "experts/0.5.6.post2/") if part == "experts" else key


def known() -> dict[str, float]:
    """The rows that the study of CORE-72 has published."""

    public = json.loads(PUBLISHED.read_text(encoding="utf-8"))["rows_us"]
    return {
        key: public[name_in_core72(key)]
        for part in keys().values() for key in part if name_in_core72(key) in public
    }


# What stands in for a row that is not there


def sent(what: str, tokens: float, leaving: float) -> float:
    """The bytes that one GPU sends through its network card."""

    return tokens * TOP_K * MESSAGE_BYTES[what] * leaving


def link(rows: Rows) -> tuple[float, float]:
    """A fixed time and the time of a byte, from all exchange rows, relative errors squared."""

    found = [
        (sent(what, t, 1 - 1 / nodes), rows[key])
        for what in MESSAGE_BYTES for nodes in NODES for t in EXCHANGE_TOKENS
        if (key := exchange_key(what, nodes, t)) in rows
    ]
    one, x, xx = (math.fsum(b**n / us**2 for b, us in found) for n in (0, 1, 2))
    y, xy = (math.fsum(b**n / us for b, us in found) for n in (0, 1))
    return (y * xx - xy * x) / (one * xx - x * x), (xy * one - y * x) / (one * xx - x * x)


def expert_times(rows: Rows) -> tuple[float, float, float]:
    """A fixed time, the weights of one expert and one block, from the two even rows."""

    four, eight = (rows[expert_key(64, "uniform", tokens)] for tokens in (4096, 8192))
    weights = EXPERT_BYTES / MEMORY_BYTES_PER_US
    fixed = four - 4 * weights
    return fixed, weights, (eight - fixed) / 8


def filled(rows: Rows) -> dict[str, float]:
    """The given rows, and a mechanism in the place of each other one."""

    out = dict(rows)
    fixed, byte = link(rows)
    for what in MESSAGE_BYTES:
        for nodes in NODES:
            for t in EXCHANGE_TOKENS:
                took = fixed + byte * sent(what, t, 1 - 1 / nodes)
                out.setdefault(exchange_key(what, nodes, t), took)
    fixed, weights, block = expert_times(rows)
    for table in (EXPERT_ROWS, OTHER_EXPERT_ROWS):
        for gpus, entries in table.items():
            for blocks, load, tokens in entries:
                took = fixed + max(EXPERTS // gpus * weights, blocks * block)
                out.setdefault(expert_key(gpus, load, tokens), took)

    def between(name, steps) -> None:
        there = {t: rows[name(t)] for t in steps if name(t) in rows}
        for t in steps:
            out.setdefault(name(t), line(there, t))

    between(shared_key, POWERS)
    for product in (ATTENTION_IN, DENSE_IN, DENSE_OUT, VOCABULARY):
        between(lambda t, product=product: product_key(product, t), PRODUCT_TOKENS)
    there = {
        r: {n: rows[key] for n in CONTEXTS if (key := attention_key(r, n)) in rows} for r in POWERS
    }
    for r in POWERS:
        for n in contexts(r):
            took = line({q: line(row, n) for q, row in there.items() if row}, r)
            out.setdefault(attention_key(r, n), took)
    return out


# The busiest GPU


def experts_on(gpus: int) -> int:
    """Experts on a GPU. 72 GPUs have 32 copies more than there are experts."""

    return -(-EXPERTS // gpus)


def busiest(gpus: int, tokens: float, spread: float) -> float:
    """Tokens of the busiest GPU over the mean.

    Every token takes eight of the experts by chance. On top of that an expert is used more or
    less than its placement assumed, and a GPU has the mean of its experts.
    """

    copies = experts_on(gpus) * gpus
    chance = (copies - TOP_K) / (TOP_K * (copies - 1)) / tokens
    return 1 + LARGEST_OF[gpus] * math.sqrt(chance + spread**2 / experts_on(gpus))


def blocks_of(gpus: int, tokens: float, spread: float) -> float:
    """Blocks on the busiest GPU. The last one of each expert is half full in the mean."""

    each = experts_on(gpus) / 2
    return max(2 * each, TOP_K * tokens * busiest(gpus, tokens, spread) / BLOCK + each)


# The rule


def leaving(gpus: int, nvlink: bool) -> float:
    """The share of the messages that goes through the network card."""

    return 1 - 8 / gpus if nvlink else 1 - 1 / gpus


def exchange(rows: Rows, what: str, tokens: float, share: float) -> float:
    by_share = {
        1 - 1 / nodes: line(
            {t: rows[exchange_key(what, nodes, t)] for t in EXCHANGE_TOKENS}, tokens
        )
        for nodes in NODES
    }
    return line(by_share, share)


def experts(rows: Rows, gpus: int, blocks: float) -> float:
    like = min(gpus, 64)  # 72 GPUs have four experts on each, as 64 do
    points = {b: rows[expert_key(like, load, tokens)] for b, load, tokens in EXPERT_ROWS[like]}
    return line(points, max(blocks, min(points)))


def product(rows: Rows, one: tuple[str, int, int], tokens: float, wide: int) -> float:
    """A product whose result is `wide` numbers wide, scaled from the width of its row."""

    return line({t: rows[product_key(one, t)] for t in PRODUCT_TOKENS}, tokens) * wide / one[1]


def attention(rows: Rows, tokens: float, context: float) -> tuple[float, float]:
    """Up to the attention kernel, with the norm, and from the kernel on."""

    def module(n: float) -> float:
        by_requests = {
            r: line({c: rows[attention_key(r, c)] for c in contexts(r)}, n) for r in POWERS
        }
        return line(by_requests, tokens)

    first = product(rows, ATTENTION_IN, tokens, 2112)
    before = BEFORE_THE_KERNEL * (first + module(1))
    return NORM + before, first + module(context) - before


def layer(
    rows: Rows, gpus: int, tokens: float, context: float, spread: float, nvlink: bool
) -> dict[str, float]:
    """The parts of a layer with experts, for the tokens that go through it together."""

    load, share = busiest(gpus, tokens, spread), leaving(gpus, nvlink)
    in_the_test = busiest(min(gpus, 64) if nvlink else 64, tokens, 0.0)
    prepare, core = attention(rows, tokens, context)
    return {
        "prepare": prepare,
        "core": core,
        "router": ROUTER,
        "dispatch": exchange(rows, "dispatch", tokens * load, share),
        "shared": line({t: rows[shared_key(t)] for t in POWERS}, tokens),
        "experts": experts(rows, gpus, blocks_of(gpus, tokens, spread)),
        "combine": exchange(rows, "combine", tokens * load / in_the_test, share),
        "rest": REST,
    }


def dense_layer(rows: Rows, tokens: float, context: float) -> float:
    hidden = 18432
    return (
        math.fsum(attention(rows, tokens, context))
        + NORM
        + product(rows, DENSE_IN, tokens, 2 * hidden)
        + product(rows, DENSE_OUT, tokens, WIDE) * hidden / DENSE_OUT[2]
    )


def decode_us(
    rows: Rows,
    gpus: int,
    requests: int,
    two: bool,
    *,
    context: float = 2048,
    spread: float = RUN,
    nvlink: bool = True,
) -> float:
    """A whole pass for the requests of a GPU, in one batch or in two that overlap."""

    layers = LAYERS - DENSE_LAYERS
    p = layer(rows, gpus, requests / 2 if two else requests, context, spread, nvlink)
    if two:
        # What the other batch computes below an exchange, and what an exchange takes by itself
        below = {"dispatch": p["prepare"], "combine": p["core"] + p["router"]}
        own = {"dispatch": DISPATCH_KERNELS + p["shared"], "combine": COMBINE_KERNELS}
        took = {name: max(p[name], own[name] + below[name]) for name in below}
        sparse = 2 * layers * (math.fsum(took.values()) + p["experts"] + p["rest"])
        # The first batch runs its first attention alone, and the last one is alone at the end
        sparse += math.fsum(below.values())
        sparse -= math.fsum(took[name] - max(p[name], own[name]) for name in below)
    else:
        sparse = layers * math.fsum(p.values())
    vocabulary = product(rows, VOCABULARY, requests, 129280)
    return sparse + DENSE_LAYERS * dense_layer(rows, requests, context) + vocabulary


# What can be said before the tables are read


def floor_us(gpus: int, requests: int, two: bool, *, nvlink: bool = True) -> float:
    """What the messages and the weights need at full speed.

    One batch does one after the other. Two batches read all weights with experts twice, and
    their messages can hide all of it.
    """

    layers = LAYERS - DENSE_LAYERS
    share = leaving(gpus, nvlink)
    flown = layers * math.fsum(sent(what, requests, share) for what in MESSAGE_BYTES)
    network = flown / NETWORK_BYTES_PER_US
    weights = layers * (experts_on(gpus) + 1) * EXPERT_BYTES / MEMORY_BYTES_PER_US
    return max(network, 2 * weights) if two else network + weights


def most_requests(gpus: int, context: int = 2100) -> int:
    """How many requests of a GPU fit beside its weights, as an even number.

    The published run gave 83.5 percent of the memory to both. A cached number has two bytes.
    """

    attention_weights = (
        WIDE * 1536 + 1536 * 128 * 192 + WIDE * 576 + 512 * 128 * 256 + 128 * 128 * WIDE
    )
    sparse = LAYERS - DENSE_LAYERS
    weights = (
        LAYERS * attention_weights
        + DENSE_LAYERS * 3 * WIDE * 18432
        + sparse * (1 + experts_on(gpus)) * EXPERT_BYTES
        + sparse * 2 * EXPERTS * WIDE
        + 2 * 2 * 129280 * WIDE
    )
    return int((0.835 * 80 * 2**30 - weights) // (context * LAYERS * 2 * 576)) // 2 * 2


FORMS = {"one batch": False, "two batches": True}


def best(rows: Rows, gpus: int, limit_ms: float) -> tuple[float, int, str]:
    """Tokens per second and GPU, requests and form of the best pass within the limit."""

    return max(
        (requests / us * 1e6, requests, form)
        for requests in range(16, 257, 16) if requests <= most_requests(gpus)
        for form, two in FORMS.items()
        if (us := decode_us(rows, gpus, requests, two)) <= limit_ms * 1e3
    )


def predictions(given: Rows) -> dict:
    rows = filled(given)
    fixed, byte = link(given)
    start, weights, block = expert_times(given)
    batches = (16, 32, 64, 128, 256)

    def table(value, steps=batches) -> dict:
        return {
            f"{gpus} GPUs": {
                form: {str(step): value(gpus, step, two) for step in steps}
                for form, two in FORMS.items()
            }
            for gpus in GPUS
        }

    def ms(*where, **how) -> float:
        return round(decode_us(rows, *where, **how) / 1e3, 2)

    passes = table(ms)
    return {
        "link": {"fixed_us": round(fixed, 2), "gigabytes_per_second": round(1e-3 / byte, 2)},
        "experts_us": {
            "fixed": round(start, 2), "weights": round(weights, 2), "block": round(block, 2)
        },
        "rows_us": {
            part: {key: round(rows[key], 1) for key in names if key not in given}
            for part, names in keys().items()
        },
        "floor_ms": table(lambda *where: round(floor_us(*where) / 1e3, 1)),
        "pass_ms": passes,
        "gain_percent": {
            name: {
                requests: round(100 * (one / found["two batches"][requests] - 1), 1)
                for requests, one in found["one batch"].items()
            }
            for name, found in passes.items()
        },
        "pass_ms_without_nvlink": table(lambda *where: ms(*where, nvlink=False)),
        "pass_ms_of_64_requests_by_context": table(
            lambda gpus, context, two: ms(gpus, 64, two, context=context),
            (512, 1024, 2048, 4096, 8192),
        ),
        "most_requests": {f"{gpus} GPUs": most_requests(gpus) for gpus in GPUS},
        "best": {
            f"{gpus} GPUs": {
                f"{limit} ms": dict(
                    zip(
                        ("tokens_per_second_and_gpu", "requests", "form"),
                        (round(found[0]), *found[1:]),
                    )
                )
                for limit in (50, 100) if (found := best(rows, gpus, limit))
            }
            for gpus in GPUS
        },
        "published_run_tokens_per_second_and_node": {
            form: {
                str(b): round(8e6 * b / decode_us(rows, 72, b, two, nvlink=False))
                for b in (2, 4, 8, 16, 32, 64, 128, 256) if b > 2 or not two
            }
            for form, two in FORMS.items()
        },
    }


def main() -> None:
    print(json.dumps(predictions(known()), indent=1))


if __name__ == "__main__":
    main()
