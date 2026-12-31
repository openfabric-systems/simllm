"""Family O1: what the code writes when no collective form is declared.

    python off_path.py CODE_ROOT FOLDER

``run_study.py`` starts this twice, with the packages of this tree and with those
of the freeze commit, and compares the files. Nothing here may use a name that
the freeze commit does not have.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from typing import Any

from study_io import EXPECTED, Unavailable, isolation, write_answer

CODE_ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(CODE_ROOT))
sys.meta_path.insert(0, Unavailable())

import simllm
from simllm.adapters.vllm_standin import StandinEngine, small_llama, standin_config, standin_vllm
from simllm.backends import (
    HtsimStepSink,
    HtsimStepSinkConfig,
    ObservedStepLowerer,
    SerialStepLowerer,
    SerialStepLowererConfig,
)
from simllm.backends.step_goal import render_step_records_goal
from simllm.compute import ModelDims
from simllm.core import ExecutionObservations, RequestPhase, ScheduledRequest, StepRecord
from simllm.core.execution_io import execution_graph_to_json
from simllm.core.step import step_records_to_json
from simllm.core.step_io import step_result_to_json
from simllm.placement import PlacementManifest, RankPlacement, declared_manifest
from simllm.preplay import (
    PREPLAY_TRACE_SCHEMA,
    ForwardPhase,
    RoutedExperts,
    RoutedLayer,
    RoutedRequest,
    RoutedToken,
)
from simllm.traffic import (
    ExpertPlacementSnapshot,
    MoeActivationPrecision,
    MoeLayerComputeSplit,
    RoutedMoeSupply,
    render_step_goal,
)

WORKLOAD = EXPECTED["workload"]
ADAPTER = EXPECTED["vllm_adapter"]
LAYERS = WORKLOAD["num_layers"]
CALC_NS = WORKLOAD["layer_calc_ns"]
DENSE = ModelDims(
    num_layers=LAYERS,
    hidden_size=WORKLOAD["hidden_size"],
    intermediate_size=16384,
    num_heads=32,
    num_kv_heads=8,
    head_size=128,
    vocab_size=32000,
    dtype_bytes=WORKLOAD["dtype_bytes"],
)
EXPERTS = dataclasses.replace(
    DENSE,
    num_experts=WORKLOAD["num_experts"],
    top_k=WORKLOAD["top_k"],
    moe_intermediate_size=2048,
    local_num_experts=8,
)
TOKENS = (1, 5, WORKLOAD["tokens_per_engine"])
CAPTURED_TOKENS = 4


def captured_routing(ranks: range) -> RoutedMoeSupply:
    """A prompt whose experts were recorded, on experts in equal contiguous shares."""

    experts, share = WORKLOAD["num_experts"], WORKLOAD["num_experts"] // len(ranks)
    tokens = tuple(
        RoutedToken(
            phase=ForwardPhase.PREFILL,
            token_index=index,
            token_id=10 + index,
            layers=tuple(
                RoutedLayer(
                    layer_index=layer,
                    expert_ids=tuple(
                        (7 * index + 5 * layer + 11 * pick) % experts
                        for pick in range(WORKLOAD["top_k"])
                    ),
                )
                for layer in range(LAYERS)
            ),
        )
        for index in range(CAPTURED_TOKENS)
    )
    request = RoutedRequest(
        request_id="r",
        prompt_token_count=CAPTURED_TOKENS,
        output_token_count=1,
        tokens=tokens,
    )
    manifest = PlacementManifest(
        ranks=[
            RankPlacement(
                global_rank=rank,
                hostname="node",
                local_rank=rank,
                local_expert_ids={
                    layer: list(range(rank * share, (rank + 1) * share)) for layer in range(LAYERS)
                },
            )
            for rank in ranks
        ]
    )
    return RoutedMoeSupply(
        engine_rank=0,
        routed_experts=RoutedExperts(
            trace_schema=PREPLAY_TRACE_SCHEMA,
            trace_sha256="a" * 64,
            expert_count=experts,
            top_k=WORKLOAD["top_k"],
            moe_layer_indices=tuple(range(LAYERS)),
            requests=(request,),
        ),
        placements=(ExpertPlacementSnapshot.from_manifest(manifest, ranks),),
        step_placement_epochs=((0, 0),),
    )


def step(tokens: int, index: int = 0) -> StepRecord:
    request = ScheduledRequest("r", RequestPhase.PREFILL, tokens, context_length=tokens)
    return StepRecord(index, 0, [request], num_sampled=1, sampled_request_ids=["r"])


def configurations() -> Iterator[tuple[str, dict[str, Any], int]]:
    """Name, inputs of the lowering and tokens of every step that is compared."""

    shapes = {f"dense-tp{width}": (DENSE, width, None) for width in (1, 2, 4, 8)}
    shapes |= {f"reduced-experts-tp{width}": (EXPERTS, width, None) for width in (1, 2, 4)}
    shapes |= {
        f"all-to-all-tp{width}-dp{engines}": (EXPERTS, width, engines)
        for width, engines in ((1, 2), (1, 4), (1, 8), (2, 1), (2, 2), (2, 4), (4, 2))
    }
    for (name, (dims, width, engines)), tokens in product(shapes.items(), TOKENS):
        ep_ranks = None if engines is None else range(width * engines)
        inputs = {"dims": dims, "tp_ranks": range(width), "ep_ranks": ep_ranks}
        yield f"{name}-{tokens}", inputs, tokens
    four = {"dims": EXPERTS, "tp_ranks": range(2), "ep_ranks": range(4)}
    split = MoeLayerComputeSplit(
        pre_dispatch_ns=3000,
        routed_expert_ns={0: 4000, 1: 5000, 2: 6000, 3: 7000},
        shared_expert_ns=500,
        post_combine_ns=100,
        retain_mlp_tp_allreduce=True,
    )
    for name, options in {
        "precision": {"moe_activation_precision": MoeActivationPrecision(1, 4)},
        "declared-tokens": {"uniform_tokens_per_rank": 5},
        "split": {"moe_layer_split": split},
        "captured": {"routed_moe_supply": captured_routing(range(4))},
        "captured-precision": {
            "routed_moe_supply": captured_routing(range(4)),
            "moe_activation_precision": MoeActivationPrecision(1, 4),
        },
        "expert-counts": {"local_experts_by_rank": {0: 40, 1: 8, 2: 8, 3: 8}},
    }.items():
        yield name, four | options, 5 if name == "declared-tokens" else CAPTURED_TOKENS


def text_of(inputs: dict[str, Any], tokens: int) -> str:
    """The GOAL text of the direct render, which has its own names for the inputs."""

    names = {
        "moe_activation_precision": "activation_precision",
        "routed_moe_supply": "routed_supply",
    }
    options = {names.get(name, name): value for name, value in inputs.items()}
    dims, tp_ranks = options.pop("dims"), options.pop("tp_ranks")
    return render_step_goal(step(tokens), dims, tp_ranks, CALC_NS, **options).render()


def renders() -> dict[str, Any]:
    """The direct renders, and the trace of three steps after each other."""

    texts = {}
    for name, inputs, tokens in configurations():
        silent = len(inputs["tp_ranks"]) == 1 and inputs["ep_ranks"] is None
        if silent or name == "expert-counts":  # a trace has one computation for all ranks
            continue
        texts[name] = text_of(inputs, tokens)
        if inputs.keys() == {"dims", "tp_ranks", "ep_ranks"}:
            steps = [step(tokens, index) for index in range(3)]
            texts[f"{name}-three-steps"] = render_step_records_goal(
                steps, SerialStepLowererConfig(**inputs)
            ).trace.render()
    return texts


def graphs() -> dict[str, Any]:
    """The execution graphs with and without their plans, and of the same schedule observed."""

    written = {}
    for name, inputs, tokens in configurations():
        for planned in (True, False):
            config = SerialStepLowererConfig(**inputs, attach_collective_plan=planned)
            graph = SerialStepLowerer(config).lower(step(tokens))
            written[f"{name}-{'planned' if planned else 'bare'}"] = execution_graph_to_json(graph)
        if name not in ("split", "declared-tokens"):  # an observed schedule has no such input
            seen = ExecutionObservations(graph.operations, graph.completion_operation_ids)
            graph = ObservedStepLowerer(config).lower(step(tokens), seen)
            written[f"{name}-observed"] = execution_graph_to_json(graph)
    return written


def fields_of(outcome: Any) -> dict[str, Any]:
    return dataclasses.asdict(outcome) if outcome is not None else None


def sinks() -> dict[str, Any]:
    """What the closed loop reports for each step, on a flat network and on nodes."""

    def run(inputs: dict[str, Any], tokens: int, options: dict[str, Any], workdir: Path):
        sink = HtsimStepSink(HtsimStepSinkConfig(**inputs, **options, workdir=workdir))
        result = sink(step(tokens))
        return {
            "result": None if result is None else step_result_to_json(result),
            "outcomes": [dataclasses.asdict(outcome) for outcome in sink.outcomes],
            "localities": [dataclasses.asdict(outcome) for outcome in sink.locality_outcomes],
        }

    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(8) as pool:
        running = {}
        for name, inputs, tokens in configurations():
            if name == "split":  # the network runs whole levels, and its branches overlap
                continue
            width = len(inputs["tp_ranks"])
            engines = len(inputs["ep_ranks"] or inputs["tp_ranks"]) // width
            nodes = declared_manifest(tp=width, dp=engines, gpus_per_node=width)
            for where, options in {
                "fluid": {"profile": "rnic-nn-fluid"},
                "packets": {"profile": "rnic-nn"},
                "nodes": {"profile": "rnic-nn-fluid", "placement_manifest": nodes},
            }.items():
                label = f"{name}-{where}"
                running[label] = pool.submit(run, inputs, tokens, options, Path(folder) / label)
        return {label: outcome.result() for label, outcome in running.items()}


def adapter_streams() -> dict[str, Any]:
    """The records and results of vLLM configurations that need no declared form."""

    streams = {}
    with standin_vllm() as adapter, tempfile.TemporaryDirectory() as folder:
        for (name, width, engines, backend), on_network in product(
            (
                ("dense", 2, 1, "allgather_reducescatter"),
                ("naive", 2, 1, "allgather_reducescatter"),
                ("reducing", 1, 2, "deepep_high_throughput"),
                ("reducing-tp2", 2, 2, "nixl_ep"),
            ),
            (False, True),
        ):
            experts = {
                "num_local_experts": ADAPTER["num_experts"],
                "num_experts_per_tok": ADAPTER["top_k"],
            }
            config = standin_config(
                hf_config=small_llama(
                    architectures=["LlamaForCausalLM" if name == "dense" else "MixtralForCausalLM"],
                    num_hidden_layers=ADAPTER["num_layers"],
                    **({} if name == "dense" else experts),
                ),
                tensor_parallel_size=width,
                data_parallel_size=engines,
            )
            for key, value in {
                "enable_expert_parallel": name != "dense",
                "data_parallel_rank": 0,
                "all2all_backend": backend,
            }.items():
                setattr(config.parallel_config, key, value)
            sink = HtsimStepSink(
                HtsimStepSinkConfig(
                    dims=DENSE if name == "dense" else EXPERTS,
                    tp_ranks=range(width),
                    profile="rnic-nn-fluid",
                    workdir=Path(folder) / name,
                )
            )
            adapter.reset_configuration()
            adapter.configure(
                config=adapter.SimExecutorConfig(emit_sampled_request_ids=True),
                step_sink=sink if on_network else None,
            )
            engine = StandinEngine(config, adapter.SimExecutor)
            for index, request in enumerate(ADAPTER["requests"]):
                prompt = range(3, 3 + request["prompt_tokens"])
                engine.add_request(f"req-{index}", prompt, request["output_tokens"])
            engine.run_busy_loop()
            executor = engine.model_executor
            streams[f"{name}-{'network' if on_network else 'roofline'}"] = {
                "records": step_records_to_json(executor.step_records),
                "results": [step_result_to_json(result) for result in executor.step_results],
                "outcomes": [dataclasses.asdict(outcome) for outcome in sink.outcomes],
            }
    return streams


def main() -> None:
    if not Path(simllm.__file__).resolve().is_relative_to(CODE_ROOT):
        raise RuntimeError(f"{simllm.__file__} is not the code of {CODE_ROOT}")
    target = Path(sys.argv[2])
    target.mkdir(parents=True)
    for part in (renders, graphs, sinks, adapter_streams):
        for name, value in part().items():
            text = value if isinstance(value, str) else json.dumps(value, indent=1, sort_keys=True)
            path = target / f"{part.__name__}-{name}.txt"
            path.write_text(text, encoding="utf-8", newline="\n")
    write_answer(target, {"isolation": isolation()})


if __name__ == "__main__":
    main()
