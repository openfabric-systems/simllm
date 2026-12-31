"""Families O1, O2 and O3: steps that the code of the freeze commit runs too.

    python off_path.py CODE_ROOT FOLDER [ARTIFACT_ORDER]

``run_study.py`` starts this with the packages of the freeze commit, with those of
this tree, and twice more with those of this tree and a named order, and compares the
files. Nothing else here may use a name that the freeze commit does not have.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
import tempfile
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from typing import Any

from study_io import EXPECTED

CODE_ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(CODE_ROOT))

from closed_forms import FLUID, PACKETS, WORKLOAD
from workload import (
    WORKERS,
    Graph,
    config,
    one_after_the_other,
    overlapping,
    session,
    step,
)

import simllm
from simllm.backends import HtsimStepSink
from simllm.compute import ModelDims
from simllm.core.step_io import step_result_to_json
from simllm.placement import declared_manifest
from simllm.traffic import (
    CROSS_NODE_COLLECTIVE_FIXED_COST_ENVELOPE,
    INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE,
)

NAMED = {"artifact_order": sys.argv[3]} if len(sys.argv) > 3 else {}
DENSE = ModelDims(
    num_layers=2,
    hidden_size=1_024,
    intermediate_size=4_096,
    num_heads=16,
    num_kv_heads=8,
    head_size=64,
    vocab_size=4_096,
    dtype_bytes=2,
)
#: graphs that run in levels, in the notation of the freeze
IN_LEVELS = {
    "exchange-between-computations": Graph(
        [["c", 0, 5_000, []], ["c", 1, 7_000, []], ["x", 0, 65_536, [0, 1]], ["c", 0, 900, [2]]]
    ),
    "reductions-in-turn": Graph([["r", 0, 65_536, []], ["r", 2, 131_072, [0]]]),
    "background-after-the-boundary": Graph(
        [["c", 0, 5_000, []], ["x", 0, 65_536, [0]], ["c", 0, 90_000, [1]]], completion=[1]
    ),
}


def configurations() -> Iterator[tuple[str, str, int, Graph | None, dict[str, Any]]]:
    """A name, the network, its rate, a given graph or none, and the options."""

    placed = {"placement_manifest": declared_manifest(tp=2, dp=2, gpus_per_node=2)}
    rates, widths = WORKLOAD["link_rates_gbps"], WORKLOAD["expert_widths"]
    layers = {"whole": {}, "split": one_after_the_other(1)}
    for network, gbps, (layer, split) in product((FLUID, PACKETS), rates, layers.items()):
        for width, tp in product(widths, (1, 2)):
            where = {"width": width, "tp": tp}
            name = f"experts-{layer}-{network}-{gbps}-ep{width}-tp{tp}"
            yield name, network, gbps, None, where | split
            if (network, gbps) == (PACKETS, 400):
                yield f"session-{name}", network, gbps, None, where | split | session(width)
        where = {"width": 4, "tp": 2}
        yield f"placed-{layer}-{network}-{gbps}", network, gbps, None, where | placed | split
    for envelope, arm in product(
        (INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE, CROSS_NODE_COLLECTIVE_FIXED_COST_ENVELOPE),
        ("off", "lower", "upper"),
    ):
        charged = {
            "collective_fixed_cost_envelope": envelope.envelope_id,
            "collective_fixed_cost_arm": arm,
            "collective_endpoint_rate": "declared" if arm != "off" else "profile",
        }
        name = f"charged-{envelope.envelope_id}-{arm}"
        yield name, FLUID, 400, None, {"width": 4, "tp": 2} | placed | split | charged
    resident = dict(enumerate([*EXPECTED["uneven"]["experts_on_ranks_0_1_2"], 4]))
    uneven = {"width": 4, "tp": 2, "local_experts_by_rank": resident}
    for network in (FLUID, PACKETS):
        for tp in (2, 4):
            dense = {"dims": DENSE, "tp": tp, "width": 1}
            yield f"dense-{network}-tp{tp}", network, 400, None, dense
        yield f"uneven-{network}", network, 400, None, uneven
        for name, graph in IN_LEVELS.items():
            yield f"graph-{name}-{network}", network, 400, graph, {}


def report(row: tuple[str, str, int, Graph | None, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    """Everything that a prompt and its next token leave behind."""

    name, network, gbps, graph, options = row
    with tempfile.TemporaryDirectory() as folder:
        sink = HtsimStepSink(config(Path(folder), network, gbps, **options, **NAMED))
        first = step("prefill")
        if graph is None:
            results = [sink(first)]
            results.append(sink(step("decode", index=1, released_at_ps=results[0].completed_at_ps)))
        else:
            results = [sink.consume_graph(first, graph.build())]
        return name, {
            "results": list(map(step_result_to_json, results)),
            "outcomes": list(map(dataclasses.asdict, sink.outcomes)),
            "localities": list(map(dataclasses.asdict, sink.locality_outcomes)),
            "timings": [one.to_locality_record() for one in sink.collective_timing_outcomes],
            "session_evidence": list(map(repr, sink.session_evidence)),
            "files": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(Path(folder).iterdir())
            },
        }


def said() -> dict[str, str | None]:
    """What the default order says to the graphs and to the split that it refuses."""

    beside = overlapping(0)
    del beside["artifact_order"]
    steps: dict[str, tuple[Graph | None, dict[str, Any]]] = {"the shared expert": (None, beside)}
    for name, case in EXPECTED["cases"].items():
        steps[name] = Graph(case["operations"], case["completion"]), {}
    for index, frozen in enumerate(EXPECTED["random"]["graphs"]):
        rows = frozen["operations"]
        steps[f"graph-{index:02d}"] = Graph(rows, local=[row[4] for row in rows]), {}
    words = {}
    for name, (graph, options) in steps.items():
        with tempfile.TemporaryDirectory() as folder:
            sink = HtsimStepSink(config(Path(folder), FLUID, 400, **options))
            try:
                sink(step("prefill")) if graph is None else sink.consume_graph(
                    step("prefill"), graph.build()
                )
                words[name] = None
            except KeyError:
                words[name] = "KeyError"
            except ValueError as error:
                words[name] = str(error)
    return words


def main() -> None:
    if not Path(simllm.__file__).resolve().is_relative_to(CODE_ROOT):
        raise RuntimeError(f"{simllm.__file__} is not the code of {CODE_ROOT}")
    target = Path(sys.argv[2])
    target.mkdir(parents=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        texts = dict(pool.map(report, configurations(), chunksize=2))
    for name, value in {**texts, "said": said()}.items():
        text = json.dumps(value, indent=1, sort_keys=True)
        (target / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
