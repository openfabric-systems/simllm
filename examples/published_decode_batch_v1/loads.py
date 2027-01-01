"""How much more the busiest GPU has to do than the average one, in the published decode runs.

    python -I loads.py attachment_ep_statistics.zip

Every GPU waits in every layer for the last message of an exchange, and that comes from the
busiest GPU. This program works out how busy that one is, from three public sources:

* the expert statistics that SGLang published with the runs (sgl-project/sglang#6017),
* the placement code of the published branch on the day before the article, commit
  6fa2c029c23659615e2757aa6d10ac9d95d28f25: DeepSeek's load balancer over all nine nodes
  (`managers/deepseek_eplb.py`, eight expert groups do not divide by nine nodes) and the
  choice of a copy for every GPU (`managers/expert_location.py`),
* the generators of the measured tables: DeepEP's test draws eight different experts of 256
  for every token, and the uneven rows of the expert table follow a power law.

It prints the constants `loads` of expectations.json. It uses the standard library alone and
reads no measured time.
"""

from __future__ import annotations

import json
import math
import random
import sys
import zipfile
from hashlib import sha256
from pathlib import Path
from statistics import NormalDist, fmean, stdev

STATISTICS = "attachment_ep_statistics/decode_in2000out100.json"
STATISTICS_SHA256 = "f0ff64e2a0f03c92617fc9b34e5cd6a9264e281324f52970d5d42031c81613ec"
GPUS, COPIES_ON_A_GPU, EXPERTS, TOP_K = 72, 4, 256, 8
COPIES = GPUS * COPIES_ON_A_GPU
BLOCK = 128  # tokens in one block of the experts' matrix kernel
TOKENS = (16, 32, 64, 128, 256)
DRAWS = 16  # of the tokens, for each of the 58 layers
SEED = 20270101
NORMAL = NormalDist()


def placed(count: list[int]) -> list[list[int]]:
    """The experts on each GPU: 32 more copies for the busiest, then greedy packing."""

    copies = [1] * EXPERTS
    expert_of = list(range(EXPERTS))
    for _ in range(COPIES - EXPERTS):
        busiest = max(range(EXPERTS), key=lambda e: count[e] / copies[e])
        copies[busiest] += 1
        expert_of.append(busiest)
    weight = [count[e] / copies[e] for e in expert_of]
    load = [0.0] * GPUS
    held: list[list[int]] = [[] for _ in range(GPUS)]
    for copy in sorted(range(COPIES), key=lambda c: -weight[c]):
        gpu = min((g for g in range(GPUS) if len(held[g]) < COPIES_ON_A_GPU), key=load.__getitem__)
        held[gpu].append(expert_of[copy])
        load[gpu] += weight[copy]
    return held


def senders(held: list[list[int]], rng: random.Random) -> list[list[tuple[int, int]]]:
    """For each GPU its copies as (expert, number of GPUs that send their tokens there).

    A GPU takes its own copy if it has one. The others share the copies evenly.
    """

    where: dict[int, list[tuple[int, int]]] = {}
    for gpu, experts in enumerate(held):
        for slot, expert in enumerate(experts):
            where.setdefault(expert, []).append((gpu, slot))
    served = [[(0, 0)] * COPIES_ON_A_GPU for _ in range(GPUS)]
    for expert, copies in where.items():
        owners = {gpu for gpu, _ in copies}
        # Two copies on one GPU: that GPU takes the first of them.
        number = [1 if (gpu, slot) == next(c for c in copies if c[0] == gpu) else 0 for gpu, slot in copies]
        left = GPUS - len(owners)
        number = [n + left // len(copies) for n in number]
        for index in rng.sample(range(len(copies)), left % len(copies)):
            number[index] += 1
        for (gpu, slot), n in zip(copies, number):
            served[gpu][slot] = (expert, n)
    return served


def one_draw(served, share: list[float], tokens: int, rng: random.Random) -> tuple[float, int, float]:
    """Busiest GPU over the mean, the blocks of its experts, and the blocks of a mean GPU."""

    received = []
    for copies in served:
        slots = []
        for expert, gpus in copies:
            tries, q = tokens * gpus, share[expert]
            spread = math.sqrt(tries * q * (1 - q))
            z = NORMAL.inv_cdf(min(max(rng.random(), 1e-12), 1 - 1e-12))
            slots.append(max(0, round(tries * q + spread * z)))
        received.append(slots)
    blocks = [sum(-(-m // BLOCK) for m in slots) for slots in received]
    busiest = max(range(GPUS), key=lambda g: sum(received[g]))
    return sum(received[busiest]) / (tokens * TOP_K), blocks[busiest], fmean(blocks)


def in_the_runs(path: str) -> dict:
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != STATISTICS_SHA256:
        raise SystemExit("this is not the published archive")
    layers = [c for c in json.loads(zipfile.ZipFile(path).read(STATISTICS))["logical_count"] if sum(c)]
    rng = random.Random(SEED)
    prepared = []
    for count in layers:
        total = sum(count)
        prepared.append((senders(placed(count), rng), [TOP_K * c / total for c in count]))
    fixed = [max(sum(n * share[e] for e, n in copies) for copies in served) / TOP_K for served, share in prepared]
    out = {"layers": len(layers), "busiest_by_placement_alone": round(fmean(fixed), 4)}
    for tokens in TOKENS:
        drawn = [one_draw(served, share, tokens, rng) for _ in range(DRAWS) for served, share in prepared]
        out[str(tokens)] = {
            "busiest_over_mean": round(fmean(d[0] for d in drawn), 4),
            "standard_error": round(stdev(d[0] for d in drawn) / math.sqrt(len(drawn)), 4),
            "blocks_of_the_busiest": round(fmean(d[1] for d in drawn), 2),
            "blocks_of_a_mean_gpu": round(fmean(d[2] for d in drawn), 2),
        }
    return out


def in_the_exchange_test(tokens: int, gpus: int = 64) -> float:
    """DeepEP's test: eight different experts of 256 at random, four on each of 64 GPUs.

    The received messages of a GPU have the mean 8 x tokens and a hypergeometric spread. The
    largest of 64 such numbers with a fixed sum lies 2.4075 spreads above the mean.
    """

    local = EXPERTS // gpus
    variance = gpus * tokens * TOP_K * (local / EXPERTS) * (1 - local / EXPERTS) * (EXPERTS - TOP_K) / (EXPERTS - 1)
    step = 0.001
    mean_of_largest = sum(
        x * gpus * NORMAL.pdf(x) * NORMAL.cdf(x) ** (gpus - 1) * step
        for x in (-8 + step * i for i in range(16001))
    )
    return 1 + mean_of_largest * math.sqrt(gpus / (gpus - 1) * variance) / (TOP_K * tokens)


def in_an_uneven_row(alpha: float, tokens: int = 8192, gpus: int = 64, draws: int = 3000) -> dict:
    """A power-law row of the expert table: the GPU with the most tokens, the mean of five draws."""

    rng = random.Random(SEED)
    top, power, local = tokens * 0.8, 1 - alpha, EXPERTS // gpus
    load, blocks = [], []
    for _ in range(draws):
        drawn = [((top**power - 1) * rng.random() + 1) ** (1 / power) for _ in range(EXPERTS)]
        scale = tokens * TOP_K / sum(drawn)
        counts = [round(v * scale) for v in drawn]
        busiest = max((counts[i : i + local] for i in range(0, EXPERTS, local)), key=sum)
        load.append(sum(busiest) / (tokens * TOP_K / gpus))
        blocks.append(sum(-(-m // BLOCK) for m in busiest))
    return {
        "busiest_over_mean": round(fmean(load), 2),
        "blocks_of_the_busiest": round(fmean(blocks), 2),
        "spread_of_a_mean_of_five": round(stdev(blocks) / math.sqrt(5), 2),
    }


def main() -> None:
    print(
        json.dumps(
            {
                "runs": in_the_runs(sys.argv[1]),
                "exchange_test": {str(t): round(in_the_exchange_test(t), 4) for t in TOKENS},
                "uneven_rows": {f"power_law_{a}": in_an_uneven_row(a) for a in (0.6, 0.8)},
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
