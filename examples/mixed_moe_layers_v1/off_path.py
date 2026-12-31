"""The families O1, O2 and O3: what plain geometries leave behind.

    python off_path.py CODE_ROOT FOLDER [mixed]

``run_study.py`` starts this with the packages of the freeze commit, with those of this
tree, and once more with those of this tree and every geometry in the new form, with all
layers routed or none. It compares the files. Nothing else here may use a name that the
freeze commit does not have.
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

CODE_ROOT = Path(sys.argv[1]).resolve()
IN_THE_NEW_FORM = sys.argv[3:] == ["mixed"]
sys.path.insert(0, str(CODE_ROOT))

import simllm
import simllm.compute
from simllm.adapters.vllm_standin import StandinEngine, small_llama, standin_config, standin_vllm
from simllm.backends import (
    HtsimStepSink,
    HtsimStepSinkConfig,
    ObservedStepLowerer,
    SerialStepLowerer,
    SerialStepLowererConfig,
)
from simllm.compute import ModelDims, RooflineProvider, RoutedComputeConfig
from simllm.core import ExecutionObservations, RequestPhase, ScheduledRequest, StepRecord
from simllm.core.execution_io import execution_graph_to_json
from simllm.core.step import step_records_to_json
from simllm.core.step_io import step_result_to_json
from simllm.placement import declared_manifest
from simllm.preplay import PREPLAY_TRACE_SCHEMA
from simllm.preplay.routing import (
    ForwardPhase,
    RoutedExperts,
    RoutedLayer,
    RoutedRequest,
    RoutedToken,
)
from simllm.traffic import (
    ExpertExchange,
    ExpertPlacementSnapshot,
    MoeLayerComputeSplit,
    RoutedMoeSupply,
    SequenceParallelism,
    StepCollectiveForm,
    gathering_step_collectives,
    render_step_goal,
)

LAYERS, EXPERTS, TOP_K, CALC_NS = 3, 32, 4, 5_000
FLUID, PACKETS = "rnic-nn-fluid", "rnic-nn"
Options = dict[str, Any]


def geometry(ep_ranks: range | None, *, dense: bool = False) -> ModelDims:
    experts = {
        "num_experts": EXPERTS,
        "top_k": TOP_K,
        "moe_intermediate_size": 1_024,
        "local_num_experts": EXPERTS // len(ep_ranks or range(1)),
    }
    plain = ModelDims(
        num_layers=LAYERS,
        hidden_size=1_024,
        intermediate_size=4_096,
        num_heads=16,
        num_kv_heads=8,
        head_size=64,
        vocab_size=4_096,
        dtype_bytes=2,
        **({} if dense else experts),
    )
    if not IN_THE_NEW_FORM:
        return plain
    fields = {field.name: getattr(plain, field.name) for field in dataclasses.fields(ModelDims)}
    layers = () if dense else range(LAYERS)
    return simllm.compute.MixedModelDims(**fields, moe_layers=layers)


def step(tokens: int, *, index: int = 0, context: int = 0, released_at_ps: int = 0) -> StepRecord:
    """A whole prompt, or the next token if there is a context."""

    phase = RequestPhase.DECODE if context else RequestPhase.PREFILL
    request = ScheduledRequest("r", phase, tokens, context_length=context or tokens)
    return StepRecord(index, released_at_ps, [request], num_sampled=1, sampled_request_ids=["r"])


def captured_routing(ranks: range, tokens: int) -> RoutedMoeSupply:
    layers, share = range(LAYERS), EXPERTS // len(ranks)

    def experts_of(token: int, layer: int) -> tuple[int, ...]:
        return tuple((7 * token + 5 * layer + 11 * pick) % EXPERTS for pick in range(TOP_K))

    request = RoutedRequest(
        request_id="r",
        prompt_token_count=tokens,
        output_token_count=1,
        tokens=tuple(
            RoutedToken(
                phase=ForwardPhase.PREFILL,
                token_index=token,
                token_id=token,
                layers=tuple(
                    RoutedLayer(layer_index=layer, expert_ids=experts_of(token, layer))
                    for layer in layers
                ),
            )
            for token in range(tokens)
        ),
    )
    owners = tuple((layer, one, one // share) for layer, one in product(layers, range(EXPERTS)))
    return RoutedMoeSupply(
        engine_rank=0,
        routed_experts=RoutedExperts(
            trace_schema=PREPLAY_TRACE_SCHEMA,
            trace_sha256="0" * 64,
            expert_count=EXPERTS,
            top_k=TOP_K,
            moe_layer_indices=tuple(layers),
            requests=(request,),
        ),
        placements=(ExpertPlacementSnapshot(placement_epoch=0, expert_owners=owners),),
        step_placement_epochs=((0, 0),),
    )


def configurations() -> Iterator[tuple[str, dict[str, Any], Options]]:
    """A name, the geometry and ranks of a step, and what else it asks for."""

    for tp in (1, 2, 4):
        yield f"dense-tp{tp}", {"dims": geometry(None, dense=True), "tp_ranks": range(tp)}, {}
        yield f"no-exchange-tp{tp}", {"dims": geometry(None), "tp_ranks": range(tp)}, {}
    gathers = {
        f"gather-{split.value}": {
            "collective_form": StepCollectiveForm(ExpertExchange.ALL_GATHER, split)
        }
        for split in SequenceParallelism
    }
    for tp, engines in ((1, 4), (2, 2), (2, 4), (4, 2)):
        ranks = range(tp * engines)
        inputs = {"dims": geometry(ranks), "tp_ranks": range(tp), "ep_ranks": ranks}
        for name, options in ({"all-to-all": {}} | gathers).items():
            if tp > 1 or name in ("all-to-all", "gather-none"):  # the others split the tokens
                yield f"{name}-tp{tp}-dp{engines}", inputs, options
        captured = {"routed_moe_supply": captured_routing(ranks, 4)}
        yield f"captured-tp{tp}-dp{engines}", inputs, captured
        stages = {
            "pre_dispatch_ns": 3_000, "routed_expert_ns": 4_000, "post_combine_ns": 100,
            "shared_expert_ns": 0,
        }
        split = {"moe_layer_split": MoeLayerComputeSplit(**stages)}
        yield f"split-tp{tp}-dp{engines}", inputs, split
        if tp == 1:
            yield f"routed-compute-dp{engines}", inputs, captured | {
                "routed_compute": RoutedComputeConfig()
            }


def tokens_of(options: Options) -> tuple[int, ...]:
    return (4,) if "routed_moe_supply" in options else (1, 5, 64)


def texts() -> Iterator[tuple[str, str]]:
    """The direct renderings and the inventories, without a lowering."""

    for name, inputs, options in configurations():
        silent = len(inputs["tp_ranks"]) == 1 and "ep_ranks" not in inputs
        if silent or "routed_compute" in options:  # neither is a rendering
            continue
        names = {"routed_moe_supply": "routed_supply"}
        renamed = {names.get(key, key): value for key, value in (inputs | options).items()}
        dims, tp_ranks = renamed.pop("dims"), renamed.pop("tp_ranks")
        for tokens in tokens_of(options):
            goal = render_step_goal(step(tokens), dims, tp_ranks, CALC_NS, **renamed)
            yield f"{name}-{tokens}", goal.render()
            if form := options.get("collective_form"):
                listed = gathering_step_collectives(
                    step(tokens), dims, tp_ranks, inputs["ep_ranks"], form
                )
                yield f"{name}-{tokens}-listed", "\n".join(map(repr, listed))


def graphs() -> Iterator[tuple[str, Any]]:
    """The execution graphs, on their own and as an observed schedule."""

    for name, inputs, options in configurations():
        for broken_down, tokens in product((False, True), tokens_of(options)):
            provider = RooflineProvider(efficiency=0.7, enable_layer_breakdown=broken_down)
            config = SerialStepLowererConfig(**inputs, **options, provider=provider)
            graph = SerialStepLowerer(config).lower(step(tokens))
            label = f"{name}-{tokens}-{'layers' if broken_down else 'whole'}"
            yield label, execution_graph_to_json(graph)
            # what an observed schedule cannot have
            if not {"collective_form", "moe_layer_split", "routed_compute"} & options.keys():
                seen = ExecutionObservations(graph.operations, graph.completion_operation_ids)
                graph = ObservedStepLowerer(config).lower(step(tokens), seen)
                yield f"{label}-observed", execution_graph_to_json(graph)


def on_the_network(job: tuple[str, dict[str, Any], Options, str]) -> tuple[str, Any]:
    """Everything that a prompt and its next token leave behind."""

    name, inputs, options, network = job
    with tempfile.TemporaryDirectory() as folder:
        sink = HtsimStepSink(
            HtsimStepSinkConfig(**inputs, **options, profile=network, workdir=Path(folder))
        )
        tokens = tokens_of(options)[-1]
        results = [sink(step(tokens))]
        if "routed_moe_supply" not in options and results[0] is not None:
            released_at_ps = results[0].completed_at_ps
            following = step(1, index=1, context=tokens + 1, released_at_ps=released_at_ps)
            results.append(sink(following))
        return f"{name}-{network}", {
            "results": [result and step_result_to_json(result) for result in results],
            "outcomes": list(map(dataclasses.asdict, sink.outcomes)),
            "localities": list(map(dataclasses.asdict, sink.locality_outcomes)),
            "timings": [one.to_locality_record() for one in sink.collective_timing_outcomes],
            "files": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(Path(folder).rglob("*"))
                if path.is_file()
            },
        }


def steps() -> Iterator[tuple[str, Any]]:
    jobs = []
    for (name, inputs, options), network in product(configurations(), (FLUID, PACKETS)):
        if "routed_compute" in options:  # the sink has no such option
            continue
        # without a reduction no rank waits for the others at the end of split layers
        order = {"artifact_order": "dependencies"} if "moe_layer_split" in options else {}
        jobs.append((name, inputs, options | order, network))
        if "ep_ranks" in inputs and not options:
            tp, ranks = len(inputs["tp_ranks"]), len(inputs["ep_ranks"])
            nodes = declared_manifest(tp=tp, dp=ranks // tp, gpus_per_node=2)
            jobs.append((f"{name}-nodes", inputs, {"placement_manifest": nodes}, network))
            jobs.append((f"{name}-dataflow", inputs, {"artifact_order": "dependencies"}, network))
    with ProcessPoolExecutor(8) as pool:
        yield from pool.map(on_the_network, jobs)


def streams() -> Iterator[tuple[str, Any]]:
    """The records and results of the stand-in engine, whose adapter reads the geometry."""

    dense, *routed = ("LlamaForCausalLM", "GraniteMoeForCausalLM", "MixtralForCausalLM",
                      "PhiMoEForCausalLM")
    exchanges = ("allgather_reducescatter", "deepep_high_throughput")
    for name, (tp, engines), backend in product(
        (dense, *routed), ((1, 1), (2, 1), (1, 2), (2, 2)), exchanges
    ):
        experts = {"num_local_experts": EXPERTS, "num_experts_per_tok": TOP_K}
        if name == dense:
            experts = {}
        with standin_vllm() as adapter:
            config = standin_config(
                hf_config=small_llama(architectures=[name], num_hidden_layers=LAYERS, **experts),
                tensor_parallel_size=tp,
                data_parallel_size=engines,
            )
            config.parallel_config.enable_expert_parallel = bool(experts)
            config.parallel_config.all2all_backend = backend
            adapter.configure(
                config=adapter.SimExecutorConfig(
                    gpu="h100", emit_sampled_request_ids=True, dp_peers="mirror"
                )
            )
            engine = StandinEngine(config, adapter.SimExecutor)
            for index, tokens in enumerate((64, 5)):
                engine.add_request(str(index), range(3, 3 + tokens), 3)
            engine.run_busy_loop()
            executor = engine.model_executor
            yield f"{name}-tp{tp}-dp{engines}-{backend}", {
                "dims": dataclasses.asdict(adapter.model_dims_from_vllm_config(config)),
                "records": step_records_to_json(executor.step_records),
                "results": [step_result_to_json(result) for result in executor.step_results],
            }


if __name__ == "__main__":
    if not Path(simllm.__file__).resolve().is_relative_to(CODE_ROOT):
        raise RuntimeError(f"{simllm.__file__} is not the code of {CODE_ROOT}")
    target = Path(sys.argv[2])
    target.mkdir(parents=True)
    # the reader of the adapter gives its own geometry
    for part in (texts, graphs, steps) + (() if IN_THE_NEW_FORM else (streams,)):
        for label, value in part():
            text = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
            path = target / f"{part.__name__}-{label}.txt"
            path.write_text(text, encoding="utf-8", newline="\n")
