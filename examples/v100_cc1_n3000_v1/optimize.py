"""Select admissible CC1 designs with egglog and integer schedule costs."""

from __future__ import annotations

import itertools
import json
import re
from statistics import median

from . import fusion

# Contracts supplied by the menu. They are conditions on a rewrite, not
# general numerical equivalence proofs. A conditional form is not admitted
# merely because it has a simulated price.
ORDINARY, COOPERATIVE, SPECIAL_INPUT = range(3)


def compatible(menu):
    """Extract complete paths through the declared execution contracts."""
    from egglog import bindings

    code = """
(datatype Term (Input i64) (Step i64 Term))
(relation impl (i64 i64 i64))
(relation allowed (i64))
(relation reachable (i64))
(relation usable (i64 i64))
(reachable 0)
(rule ((impl slot op contract) (allowed contract) (reachable slot))
  ((union (Input (+ slot 1)) (Step op (Input slot)))))
(rule ((= v (Input out)) (= v (Step op (Input slot))) (= out (+ slot 1)))
  ((usable slot op) (reachable out)))
"""
    names = []
    code += f"(allowed {ORDINARY})\n"
    for slot, options in enumerate(menu):
        for name, contract in options:
            code += f"(impl {slot} {len(names)} {contract})\n"
            names.append(name)
    code += f"(run {2 * len(menu) + 2})\n(print-function usable {len(names)})"
    result = str(bindings.EGraph().parse_and_run_program(code)[-1])
    rows = [[] for _ in menu]
    for i, j in re.findall(r"\(usable (\d+) (\d+)\) ->", result):
        rows[int(i)].append(names[int(j)])
    if not all(rows):
        raise ValueError("no complete compatible implementation")
    return [sorted(v) for v in rows]


def select(costs):
    """Minimize the replayed objective over compatible tuples. Keep ties stable."""
    from ortools.sat.python import cp_model as cp

    model = cp.CpModel()
    rows = sorted(costs)
    keys = list(zip(*rows, strict=True))
    ids = [sorted(set(col)) for col in keys]
    vars_ = [model.new_int_var(0, len(items) - 1, f"op_{i}") for i, items in enumerate(ids)]
    objective = model.new_int_var(0, len(rows) * max(costs.values()) + len(rows), "cost")
    table = [
        [values.index(x) for x, values in zip(r, ids, strict=True)] + [costs[r] * len(rows) + i]
        for i, r in enumerate(rows)
    ]
    model.add_allowed_assignments([*vars_, objective], table)
    model.minimize(objective)
    solver = cp.CpSolver()
    solver.parameters.num_search_workers = 1
    if solver.solve(model) != cp.OPTIMAL:
        raise RuntimeError("no optimum")
    pick = tuple(items[solver.value(v)] for items, v in zip(ids, vars_, strict=True))
    return {"choice": pick, "period_ns": costs[pick], "candidates": len(rows)}


def screen(*, estimate=True):
    """Decide which unmeasured alternatives warrant a paired capture.

    Work estimates for the dual kernels are optimistic issue savings.
    Their inclusion here carries no credit in the measured price tables.
    """
    menu = [
        [("rsplit4", ORDINARY), ("rsplit2", ORDINARY), ("fuseQ", COOPERATIVE)],
        [("packedTile", ORDINARY), ("fusedTail", ORDINARY), ("adaptive", SPECIAL_INPUT)],
        [("gate576", ORDINARY), ("gateDual", ORDINARY)],
        [
            ("downFast", ORDINARY),
            ("downVec", ORDINARY),
            ("downDual", ORDINARY),
            ("coopPost", COOPERATIVE),
        ],
        [("digit2", ORDINARY), ("digit2x4", ORDINARY)],
    ]
    costs = {}
    base = fusion.measured("plain")

    def shift(cycles, edges=0):
        return cycles * fusion.CYCLE + edges * fusion.GRAPH_NS

    for choice in itertools.product(*compatible(menu)):
        gdn, sparse, gate, down, vocab = choice
        delta = {
            "gdn_project": shift(301 if gdn == "rsplit2" else 0),
            "sparse_project": shift(2476, -1) if sparse == "fusedTail" else 0,
            "ffn_pair": shift(
                (306 if down == "downVec" else 0)
                - int(estimate) * (720 * (gate == "gateDual") + 627 * (down == "downDual"))
            ),
            "vocab_pick": shift(0, -3) if vocab == "digit2x4" and estimate else 0,
        }
        prices = {k: [x + delta.get(k, 0) for x in v] for k, v in base["receipt_ns"].items()}
        costs[choice] = fusion.cal.replay(**(base | {"receipt_ns": prices})).period_ns
    return select(costs)


def search():
    """Reprice the two measured substitutions and replay the complete FPGA grid."""
    menu = [
        [("plain", ORDINARY), ("dual", ORDINARY), ("coopPost", COOPERATIVE)],
        [("plain", ORDINARY), ("dual", ORDINARY)],
        [(n, ORDINARY) for n in (512, 640, 768, 832)],
        [(n, ORDINARY) for n in range(576, 769, 32)],
        [(1, ORDINARY), (8, ORDINARY)],
        [(False, ORDINARY), (True, ORDINARY)],
    ]
    options = compatible(menu)
    costs = {}
    for ffn, vocab in itertools.product(*options[:2]):
        prices = fusion.training_prices(ffn, vocab)
        for shape in itertools.product(*options[2:]):
            params = fusion.design(prices, *shape)
            costs[(ffn, vocab, *shape)] = fusion.cal.replay(**params).period_ns
    return summarize(costs, options[2])


def summarize(costs, limits):
    return {
        "by_lane_cap": {
            limit: select({k: v for k, v in costs.items() if k[2] <= limit}) for limit in limits
        },
        "original_fpga": select({k: v for k, v in costs.items() if k[2:] == (512, 768, 1, False)}),
    }


def challengers():
    """Optimistic proxy only. Use one paired capture for the new GPU groups."""
    menu = [
        [("rsplit4", ORDINARY), ("finiteQ", ORDINARY), ("fuseQ", COOPERATIVE)],
        [("combined", ORDINARY), ("voteCombined", ORDINARY)],
    ]
    prices = fusion.training_prices()
    shifts = {
        # Isolated cooperative-pair delta, before charging the fallback.
        "finiteQ": fusion.probes()["gdn"]["paired_delta_ns"],
        # Optimistic select-only cycle difference on the tied fixture.
        "voteCombined": (5142 - 6238) * fusion.CYCLE,
    }
    costs = {}
    for gdn, sparse in itertools.product(*compatible(menu)):
        adjusted = dict(prices)
        for key, op in (("gdn_project", gdn), ("sparse_project", sparse)):
            adjusted[key] = [x + shifts.get(op, 0) for x in prices[key]]
        params = fusion.design(adjusted, 768, 608, 8, True)
        costs[gdn, sparse] = fusion.cal.replay(**params).period_ns
    return select(costs)


def retime(margin=None):
    """Time both new operators independently and jointly at four lane caps."""
    menu = [
        [("joined", ORDINARY), ("challenge", ORDINARY), ("fuseQ", COOPERATIVE)],
        [("joined", ORDINARY), ("challenge", ORDINARY)],
        [(n, ORDINARY) for n in (512, 640, 768, 832)],
        [(n, ORDINARY) for n in range(576, 769, 32)],
    ]
    options = compatible(menu)
    costs = {}
    for gdn, sparse in itertools.product(*options[:2]):
        prices = fusion.pair_prices(gdn, sparse, margin=margin)
        for lanes, rows in itertools.product(*options[2:]):
            shape = (lanes, rows, 8, True)
            params = fusion.design(prices, *shape)
            costs[(gdn, sparse, *shape)] = fusion.cal.replay(**params).period_ns
        original = (512, 768, 1, False)
        costs[(gdn, sparse, *original)] = fusion.cal.replay(
            **fusion.design(prices, *original)
        ).period_ns
    return summarize(costs, options[2])


def histogram():
    """Minimize the worse of two input distributions, before paying for detection.

    A perfect per-warp decision is an optimistic screening price only.
    Keep the other 81 GPU groups fixed, including the finite GDN fallback.
    """
    (options,) = compatible([[("plain", ORDINARY), ("vote", ORDINARY), ("adaptive", ORDINARY)]])
    # "joined" and "challenge" differ at GDN too. Only the ten sparse
    # sites from these controls enter the sparse price comparison here.
    price = {
        ("tied", mode): fusion.pair_prices(sparse=arm)["sparse_project"]
        for mode, arm in (("plain", "joined"), ("vote", "challenge"))
    }
    for mode in ("plain", "vote"):
        data = [r.durations for r in fusion.trials("dense") if r.arm == mode]
        price["dense", mode] = [
            median(v)
            for slot, v in zip(
                fusion.projection.slots("guard_1280"), zip(*data, strict=True), strict=True
            )
            if slot["key"] == "sparse_project"
        ]
    shared = fusion.pair_prices()
    costs = {}
    for option in options:
        cases = []
        for workload in ("tied", "dense"):
            mode = ("vote" if workload == "tied" else "plain") if option == "adaptive" else option
            p = shared | {"sparse_project": price[workload, mode]}
            cases.append(fusion.cal.replay(**fusion.design(p, 768, 608, 8, True)).period_ns)
        costs[(option,)] = max(cases)
    return select(costs) | {"worst_case_ns": {k[0]: v for k, v in costs.items()}}


def adaptive(margin=None):
    """Optimize the post-test envelope without contributing to the frozen timetable."""
    options = compatible(
        [
            [(n, ORDINARY) for n in (512, 640, 768, 832)],
            [(n, ORDINARY) for n in range(576, 769, 32)],
            [(1, ORDINARY), (8, ORDINARY)],
            [(False, ORDINARY), (True, ORDINARY)],
        ]
    )
    prices = fusion.adaptive_prices(margin=margin)
    costs = {
        shape: fusion.cal.replay(**fusion.design(prices, *shape)).period_ns
        for shape in itertools.product(*options)
    }
    return {cap: select({k: v for k, v in costs.items() if k[0] <= cap}) for cap in options[0]}


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "gpu_screen": screen(),
                "joined": search(),
                "fusion_screen": challengers(),
                "fusion_nominal": retime(),
                "fusion_guard": retime(1280),
                "histogram": histogram(),
                "adaptive_model": adaptive(),
                "adaptive_guard": adaptive(1280),
            },
            indent=2,
        )
    )
