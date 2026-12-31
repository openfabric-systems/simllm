"""The mandatory lanes of the study: every scored family that needs no vLLM.

    python lanes.py steps|sinks|trace|adapter FOLDER

``run_study.py`` starts each lane in its own process. The process makes vLLM and
torch unavailable before anything else is imported, whatever is installed.
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import Any

from study_io import EXPECTED, REPOSITORY, Unavailable, isolation, verdict, write_answer

if __name__ == "__main__":
    sys.meta_path.insert(0, Unavailable())
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from examples.mixed_tp_ep_step_v1.run_study import build_two_node_peer_config
from simllm.adapters.vllm_standin import StandinEngine, small_llama, standin_config, standin_vllm
from simllm.backends import (
    HtsimStepSink,
    HtsimStepSinkConfig,
    ObservedStepLowerer,
    SerialStepLowerer,
    SerialStepLowererConfig,
)
from simllm.backends.htsim_rnic import HtsimRnicConfig, run_htsim_rnic
from simllm.compute import ComputeProvider, DurationEstimate, ModelDims
from simllm.core import (
    CollectiveWork,
    ExecutionObservations,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
)
from simllm.core.step import step_records_to_json
from simllm.core.step_io import step_result_to_json
from simllm.goal import GoalTrace, to_binary
from simllm.placement import PlacementManifest, RankPlacement, declared_manifest
from simllm.traffic import (
    B200_NCCL_2_27_LOCAL_PROFILE,
    NCCL_CHANNEL_REGISTRATION_MODEL,
    CollectiveTraceRecord,
    ExpertExchange,
    SequenceParallelism,
    StepCollectiveForm,
    gathering_step_collectives,
    project_execution_graph_goal,
    read_collective_trace,
    render_collective_trace,
    render_step_goal,
    serial_step_collectives,
    step_moe_alltoalls,
    step_tp_allreduces,
    step_trace_records,
    write_collective_trace,
)

WORKLOAD = EXPECTED["workload"]
PAIRWISE = EXPECTED["against_the_pairwise_exchange"]
TRACE = EXPECTED["collective_trace"]
ADAPTER = EXPECTED["vllm_adapter"]
LAYERS = WORKLOAD["num_layers"]
CALC_NS = WORKLOAD["layer_calc_ns"]
TOKENS = WORKLOAD["tokens_per_engine"]
NETWORKS = tuple(product(WORKLOAD["rates_gbps"], WORKLOAD["profiles"]))
FLUID = "rnic-nn-fluid"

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
EXPERTS = replace(
    DENSE,
    num_experts=WORKLOAD["num_experts"],
    top_k=WORKLOAD["top_k"],
    moe_intermediate_size=2048,
    local_num_experts=8,
)
NORMS = StepCollectiveForm(sequence_parallelism=SequenceParallelism.NORM_REGION)
REDUCTION = StepCollectiveForm(ExpertExchange.TENSOR_REDUCTION)
ALL_TO_ALL = StepCollectiveForm(ExpertExchange.ALL_TO_ALL)
ALL_GATHER = StepCollectiveForm(ExpertExchange.ALL_GATHER)


def refused(kind: type[Exception], words: Iterable[str], action: Callable[[], Any]) -> bool:
    """The action raises this error, and its message has these words."""

    try:
        action()
    except kind as error:
        return all(word in str(error) for word in words)
    return False


# One step, and the network


class FixedProvider(ComputeProvider):
    """The frozen computation of a step, whatever the kernel."""

    def estimate(self, kernel: Any, gpu: Any) -> DurationEstimate:
        return DurationEstimate(LAYERS * CALC_NS * 1000, bound="measured")


def step(tokens: int = TOKENS) -> StepRecord:
    request = ScheduledRequest("r", RequestPhase.PREFILL, tokens, context_length=tokens)
    return StepRecord(0, 0, [request], num_sampled=1, sampled_request_ids=["r"])


def form_of(cell: dict[str, Any]) -> StepCollectiveForm:
    return StepCollectiveForm(ExpertExchange.ALL_GATHER, cell["sequence_parallelism"])


def ranks_of(cell: dict[str, Any]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The tensor-parallel ranks of engine 0, and the ranks of all engines."""

    return tuple(range(cell["tp"])), tuple(range(cell["tp"] * cell["dp"]))


def name_of(cell: dict[str, Any]) -> str:
    return f"tp{cell['tp']}-dp{cell['dp']}-{cell['sequence_parallelism']}"


def render(tp_ranks, ep_ranks=None, form=None, *, tokens=TOKENS, dims=EXPERTS, **inputs):
    return render_step_goal(
        step(tokens), dims, tp_ranks, CALC_NS, ep_ranks=ep_ranks, collective_form=form, **inputs
    )


def rows_of(messages: Iterable[Any]) -> list[tuple[Any, ...]]:
    return [
        (
            message.operation_id,
            message.source_rank,
            message.destination_rank,
            message.payload_bytes,
            message.tag,
        )
        for message in messages
    ]


@dataclasses.dataclass(frozen=True)
class Simulated:
    completed_ps: int
    flows: list[Any]


def simulate(folder: Path, name: str, trace: GoalTrace, rate_gbps: int, profile: str) -> Simulated:
    goal = trace.write(folder / f"{name}.goal")
    result = run_htsim_rnic(
        HtsimRnicConfig(
            goal_bin=to_binary(goal),
            profile=profile,
            linkspeed_bps=rate_gbps * 10**9,
            completion_csv=goal.with_suffix(".csv"),
        )
    )
    if not result.quiescent:
        raise RuntimeError(f"{name}: the network did not come to rest")
    return Simulated(max(flow.completion_time_ps for flow in result.flows), result.flows)


def in_parallel(jobs: dict[Any, Callable[[], Any]]) -> dict[Any, Any]:
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        futures = {name: pool.submit(job) for name, job in jobs.items()}
        return {name: future.result() for name, future in futures.items()}


def on_networks(folder: Path, traces: dict[str, GoalTrace], networks=NETWORKS) -> dict[Any, int]:
    """The completion of every trace on every network, by name, rate and profile."""

    done = in_parallel(
        {
            (name, rate, profile): lambda job=(f"{name}-{rate}g-{profile}", trace, rate, profile): (
                simulate(folder, *job)
            )
            for name, trace in traces.items()
            for rate, profile in networks
        }
    )
    return {key: simulated.completed_ps for key, simulated in done.items()}


def by_network(done: dict[Any, int], name: str) -> dict[str, dict[str, int]]:
    """The completions of one trace in the layout of the expectations."""

    completed: dict[str, dict[str, int]] = {}
    for (trace, rate, profile), completed_ps in done.items():
        if trace == name:
            completed.setdefault(str(rate), {})[profile] = completed_ps
    return completed


def against(expected: dict[str, dict[str, int]], completed: dict[str, dict[str, int]], name: str):
    """One check for each network that is expected, and none missing."""

    return {
        f"{name}-{rate}g-{profile}": completed.get(rate, {}).get(profile) == completed_ps
        for rate, profiles in expected.items()
        for profile, completed_ps in profiles.items()
    }


# Families E and N, the off path O2, and what a form refuses


def rows_expected(cell: dict[str, Any], layer: int) -> list[tuple[bool, dict[str, Any]]]:
    """The frozen collectives of one layer, and whether they precede its computation."""

    return [
        *((True, row) for row in (cell["before_each_layer_but_the_first"] if layer else [])),
        *((False, row) for row in cell["after_each_layer"]),
        *((False, row) for row in (cell["after_the_last_layer"] if layer == LAYERS - 1 else [])),
    ]


def inventory(cell: dict[str, Any], trace: GoalTrace) -> dict[str, bool]:
    """Family E2: the operations, and who sends what to whom in every round."""

    listed = gathering_step_collectives(step(), EXPERTS, *ranks_of(cell), form_of(cell))
    rounds: dict[tuple[str, int], list[tuple[int, int, int]]] = {}
    for operation, source, destination, size, tag in rows_of(trace.messages):
        rounds.setdefault((operation, tag), []).append((source, destination, size))
    layers = range(LAYERS)
    return {
        "operations": [
            (
                item.layer,
                item.before_compute,
                item.name,
                item.work.collective,
                [list(group) for group in item.work.groups],
            )
            for item in listed
        ]
        == [
            (layer, before, row["name"], row["collective"], row["groups"])
            for layer in layers
            for before, row in rows_expected(cell, layer)
        ],
        "rounds": [(name, sorted(sent)) for (name, _), sent in rounds.items()]
        == [
            (
                f"step-0:layer-{layer}:{row['name']}",
                sorted(
                    (rank, group[(index + 1) % len(group)], row["bytes_per_round_and_rank"])
                    for group in row["groups"]
                    for index, rank in enumerate(group)
                ),
            )
            for layer in layers
            for _, row in rows_expected(cell, layer)
            for _ in range(row["rounds"])
        ],
        "messages": len(trace.messages) == cell["messages"],
        "payload_bytes": sum(message.payload_bytes for message in trace.messages)
        == cell["payload_bytes"],
    }


def naive_experts() -> dict[str, Any]:
    """Family E5."""

    def lowering(dims=EXPERTS, **options):
        return SerialStepLowerer(SerialStepLowererConfig(dims, (0, 1), **options)).lower(step())

    def computation(graph):
        return {
            operation.rank: operation.work.nominal_duration_ps
            for operation in graph.operations
            if not isinstance(operation.work, CollectiveWork)
        }

    owned = {0: 48, 1: 16}
    unequal = lowering(ep_ranks=(0, 1), collective_form=REDUCTION, local_experts_by_rank=owned)
    charged = computation(unequal)
    alone = {
        rank: computation(lowering(replace(EXPERTS, local_num_experts=count)))[rank]
        for rank, count in owned.items()
    }
    return verdict(
        {
            "same_text_as_without_a_group": render((0, 1), (0, 1), REDUCTION).render()
            == render((0, 1)).render(),
            "each_rank_pays_for_its_own_experts": charged == alone and charged[0] > charged[1],
            "no_expert_traffic": {
                operation.work.collective
                for operation in unequal.operations
                if isinstance(operation.work, CollectiveWork)
            }
            == {"all-reduce"},
        },
        last_layer_ps_by_rank=charged,
    )


def declared_as_before() -> dict[str, Any]:
    """Family O2, on the direct render and on the graph."""

    checks = {}
    for name, form, declared, inferred in (
        ("all_to_all", ALL_TO_ALL, (0, 1, 2, 3), (0, 1, 2, 3)),
        ("reduction", REDUCTION, (0, 1), None),
        ("reduction_without_a_group", REDUCTION, None, None),
    ):
        texts, graphs = [], []
        for ep_ranks, collective_form in ((declared, form), (inferred, None)):
            texts.append(render((0, 1), ep_ranks, collective_form).render())
            graphs.append(
                SerialStepLowerer(
                    SerialStepLowererConfig(
                        EXPERTS, (0, 1), ep_ranks=ep_ranks, collective_form=collective_form
                    )
                ).lower(step())
            )
        checks[f"{name}_text"] = texts[0] == texts[1]
        checks[f"{name}_graph"] = graphs[0] == graphs[1]
    return verdict(checks)


def form_refusals(folder: Path) -> dict[str, Any]:
    """R1 to R6."""

    pair, four = (0, 1), (0, 1, 2, 3)
    block = replace(ALL_GATHER, sequence_parallelism="expert-block")

    def contradiction(words, dims, tp_ranks, ep_ranks, form):
        """Every place that takes a form refuses it."""

        return all(
            refused(ValueError, words, action)
            for action in (
                lambda: render(tp_ranks, ep_ranks, form, dims=dims),
                lambda: SerialStepLowererConfig(
                    dims, tp_ranks, ep_ranks=ep_ranks, collective_form=form
                ),
                lambda: sink_config(folder, tp_ranks, ep_ranks, form, dims=dims),
            )
        )

    def unmodeled(name, action):
        return refused(ValueError, [f"{name} is not modeled", "TRAF-96"], action)

    def lowering(**options):
        return SerialStepLowererConfig(
            EXPERTS, pair, ep_ranks=four, collective_form=ALL_GATHER, **options
        )

    def sink(**options):
        return lambda: sink_config(folder, pair, four, ALL_GATHER, **options)

    return {
        "R1": verdict(
            {
                "no_form_at_all": contradiction(
                    ["needs an expert exchange"], EXPERTS, pair, None, StepCollectiveForm()
                ),
                "norm_region_alone": contradiction(
                    ["needs an expert exchange"], EXPERTS, pair, None, NORMS
                ),
            }
        ),
        "R2": verdict(
            {
                name: contradiction(["dense model"], DENSE, pair, four, form)
                for name, form in (
                    ("reduction", REDUCTION),
                    ("all_to_all", ALL_TO_ALL),
                    ("all_gather", ALL_GATHER),
                )
            }
        ),
        "R3": verdict(
            {
                "reduction_with_another_group": contradiction(
                    ["contradicts a reduction"], EXPERTS, pair, four, REDUCTION
                ),
                "all_to_all_without_a_group": contradiction(
                    ["needs an expert group"], EXPERTS, pair, None, ALL_TO_ALL
                ),
                "all_gather_without_a_group": contradiction(
                    ["at least two engines"], EXPERTS, pair, None, ALL_GATHER
                ),
                "all_gather_over_one_engine": contradiction(
                    ["at least two engines"], EXPERTS, pair, pair, ALL_GATHER
                ),
            }
        ),
        "R4": verdict(
            {
                name: contradiction(
                    ["whole tensor-parallel blocks"], EXPERTS, tp_ranks, ep_ranks, ALL_GATHER
                )
                for name, tp_ranks, ep_ranks in (
                    ("a_part_of_a_block", pair, (0, 1, 2)),
                    ("another_block_than_this_engine", (1, 2), four),
                    ("blocks_in_another_order", pair, (0, 2, 1, 3)),
                )
            }
        ),
        "R5": verdict(
            {
                **{
                    f"{kind}_beside_{exchange or 'no_exchange'}": refused(
                        ValueError,
                        ["all-gather exchange only", "TRAF-96"],
                        lambda exchange=exchange, kind=kind: StepCollectiveForm(exchange, kind),
                    )
                    for kind in ("expert-block", "decoder-layer")
                    for exchange in (None, "all-to-all", "tensor-reduction")
                },
                **{
                    f"{form.sequence_parallelism.value}_at_width_1": contradiction(
                        ["group of two ranks"], EXPERTS, (0,), pair, form
                    )
                    for form in (block, replace(block, sequence_parallelism="decoder-layer"))
                },
                "routing_bytes_beside_another_exchange": refused(
                    ValueError,
                    ["all-gather exchange"],
                    lambda: replace(ALL_TO_ALL, routing_bytes_per_token=8),
                ),
            }
        ),
        "R6": verdict(
            {
                "captured_routing": unmodeled(
                    "routed_supply", lambda: render(pair, four, ALL_GATHER, routed_supply=object())
                ),
                "tokens_per_rank": unmodeled(
                    "uniform_tokens_per_rank",
                    lambda: render(pair, four, ALL_GATHER, uniform_tokens_per_rank=TOKENS),
                ),
                "split_computation": unmodeled(
                    "moe_layer_split",
                    lambda: render(pair, four, ALL_GATHER, moe_layer_split=object()),
                ),
                "routed_computation": unmodeled(
                    "routed_compute", lambda: lowering(routed_compute=object())
                ),
                "observed_schedule": unmodeled(
                    "an_observed_schedule",
                    lambda: ObservedStepLowerer(lowering()).lower(step(), ExecutionObservations()),
                ),
                "graph_without_its_plan": unmodeled(
                    "a_graph_without_its_collective_plan",
                    lambda: lowering(attach_collective_plan=False),
                ),
                "calibrated_fixed_costs": unmodeled(
                    "collective_latency_profile",
                    sink(
                        collective_latency_profile=B200_NCCL_2_27_LOCAL_PROFILE,
                        placement_manifest=declared_manifest(tp=2, dp=2),
                    ),
                ),
                "registration": unmodeled(
                    "collective_registration",
                    sink(collective_registration=NCCL_CHANNEL_REGISTRATION_MODEL),
                ),
                "packet_level_node_network": unmodeled(
                    "peer_packet",
                    sink(
                        peer_packet=build_two_node_peer_config(25_000_000_000),
                        placement_manifest=PlacementManifest(
                            ranks=[
                                RankPlacement(
                                    global_rank=r, hostname="ab"[r // 2], local_rank=r % 2
                                )
                                for r in four
                            ]
                        ),
                    ),
                ),
            }
        ),
    }


def steps_lane(folder: Path) -> dict[str, Any]:
    forms = {name_of(cell): cell for cell in EXPECTED["all_gather_forms"]}
    norms = {f"norms-tp{cell['tp']}-{cell['tokens']}": cell for cell in EXPECTED["norm_region"]}
    pairwise = {f"dp{cell['dp']}-tokens{cell['tokens']}": cell for cell in PAIRWISE["cells"]}
    traces = {name: render(*ranks_of(cell), form_of(cell)) for name, cell in forms.items()}
    for name, cell in norms.items():
        width, tokens = range(cell["tp"]), cell["tokens"]
        traces[name] = render(width, form=NORMS, tokens=tokens, dims=DENSE)
        traces[f"{name}-reduced"] = render(width, tokens=tokens, dims=DENSE)
    done = on_networks(folder, traces)

    def exchange(key: str, engines: int, tokens: int) -> GoalTrace:
        """One GPU per engine, and every engine sends in both forms."""

        gathers = key == "all_gather_reduce_scatter_ps"
        inputs = {"form": ALL_GATHER} if gathers else {"uniform_tokens_per_rank": tokens}
        return render((0,), range(engines), tokens=tokens, **inputs)

    exchanges = ("all_gather_reduce_scatter_ps", "all_to_all_ps")
    exchanged = on_networks(
        folder,
        {
            f"{name}-{key}": exchange(key, cell["dp"], cell["tokens"])
            for name, cell in pairwise.items()
            for key in exchanges
        },
        [(rate, PAIRWISE["profile"]) for rate in WORKLOAD["rates_gbps"]],
    )
    dispatched = {
        engines: [
            sum(
                message.payload_bytes
                for message in exchange(key, engines, TOKENS).messages
                if message.operation_id == "step-0:layer-0:ep-dispatch"
            )
            for key in exchanges
        ]
        for engines in (2, 4, 8, 16, 32)
    }

    e1: dict[str, bool] = {}
    e2: dict[str, bool] = {}
    for name, cell in forms.items():
        e1 |= against(cell["completed_ps"], by_network(done, name), name)
        e2 |= {f"{name}-{what}": holds for what, holds in inventory(cell, traces[name]).items()}
    n2: dict[str, bool] = {}
    for name, cell in norms.items():
        n2 |= against(cell["completed_ps"], by_network(done, name), name)
        sizes = {message.payload_bytes for message in traces[name].messages}
        n2[f"{name}-bytes"] = sizes == {cell["bytes_per_round_and_rank"]}
        n2[f"{name}-messages"] = len(traces[name].messages) == cell["messages"]

    n1, n3 = {}, {}
    for width in (2, 4, 8):
        name = f"norms-tp{width}-{TOKENS}"
        listed = gathering_step_collectives(step(), DENSE, range(width), None, NORMS)
        n1[f"tp{width}_text"] = traces[name].render() == traces[f"{name}-reduced"].render()
        n1[f"tp{width}_operations"] = [item.name for item in listed] == [
            f"tp-{site}-{half}"
            for _ in range(LAYERS)
            for site in ("attention", "mlp")
            for half in ("reduce-scatter", "all-gather")
        ]
    for (width, engines), form in product(((2, 2), (4, 2)), (ALL_GATHER, ALL_TO_ALL)):
        ranks = range(width), range(width * engines)
        split = replace(form, sequence_parallelism=SequenceParallelism.NORM_REGION)
        n3[f"tp{width}-dp{engines}-{form.expert_exchange.value}"] = (
            render(*ranks, split).render() == render(*ranks, form).render()
        )

    e6 = {
        f"{name}-{key}-{rate}g": exchanged[f"{name}-{key}", int(rate), PAIRWISE["profile"]]
        == completed_ps
        for name, cell in pairwise.items()
        for key in exchanges
        for rate, completed_ps in cell[key].items()
    }
    return {
        "families": {
            "E1": verdict(e1, completed_ps={name: by_network(done, name) for name in forms}),
            "E2": verdict(
                e2,
                messages={name: len(traces[name].messages) for name in forms},
            ),
            "E5": naive_experts(),
            "E6": verdict(
                e6,
                completed_ps={
                    name: {
                        key: {
                            str(rate): exchanged[f"{name}-{key}", rate, PAIRWISE["profile"]]
                            for rate in WORKLOAD["rates_gbps"]
                        }
                        for key in exchanges
                    }
                    for name in pairwise
                },
                dispatched_bytes_by_engines=dispatched,
            ),
            "N1": verdict(n1),
            "N2": verdict(
                n2,
                completed_ps={name: by_network(done, name) for name in norms},
                reduced_ps={name: by_network(done, f"{name}-reduced") for name in norms},
            ),
            "N3": verdict(n3),
            "O2": declared_as_before(),
        },
        "refusal_controls": form_refusals(folder / "refused"),
        "isolation": isolation(),
    }


# The step sink: families E3, E4 and N4


def sink_config(folder, tp_ranks, ep_ranks=None, form=None, *, rate_gbps=400, **options):
    return HtsimStepSinkConfig(
        **{
            "dims": EXPERTS,
            "tp_ranks": tp_ranks,
            "ep_ranks": ep_ranks,
            "collective_form": form,
            "provider": FixedProvider(),
            "profile": FLUID,
            "linkspeed_bps": rate_gbps * 10**9,
            "workdir": folder,
            **options,
        }
    )


def sinks_lane(folder: Path) -> dict[str, Any]:
    forms = {name_of(cell): cell for cell in EXPECTED["all_gather_forms"]}

    def run(name, *arguments, tokens=TOKENS, **options):
        def job():
            sink = HtsimStepSink(sink_config(folder / name, *arguments, **options))
            sink(step(tokens))
            [outcome], localities = sink.outcomes, sink.locality_outcomes
            return {
                "completed_ps": outcome.makespan_ps,
                "routing_mode": outcome.routing_mode,
                "fabric_bytes": localities[-1].fabric_directed_bytes if localities else None,
                "local_bytes": localities[-1].nvlink_directed_bytes if localities else None,
            }

        return job

    def placed(cell, gpus_per_node):
        manifest = declared_manifest(tp=cell["tp"], dp=cell["dp"], gpus_per_node=gpus_per_node)
        return {"placement_manifest": manifest}

    jobs = {}
    for name, cell in forms.items():
        where = (*ranks_of(cell), form_of(cell))
        for profile in WORKLOAD["profiles"]:
            jobs[name, profile] = run(f"{name}-{profile}", *where, profile=profile)
        for rate in WORKLOAD["rates_gbps"]:
            jobs[name, "spread", rate] = run(
                f"{name}-spread-{rate}g", *where, rate_gbps=rate, **placed(cell, 1)
            )
            if "blocks_on_nodes" in cell:
                together = placed(cell, cell["blocks_on_nodes"]["gpus_per_node"])
                jobs[name, "blocks", rate] = run(
                    f"{name}-blocks-{rate}g", *where, rate_gbps=rate, **together
                )
    split = {f"tp4-{cell['tokens']}": cell for cell in EXPECTED["norm_region"] if cell["tp"] == 4}
    for (name, cell), profile in product(split.items(), WORKLOAD["profiles"]):
        jobs[name, profile] = run(
            f"{name}-{profile}",
            range(4),
            None,
            NORMS,
            tokens=cell["tokens"],
            dims=DENSE,
            profile=profile,
        )
    done = in_parallel(jobs)

    e3, e4, n4 = {}, {}, {}
    for name, cell in forms.items():
        tp_ranks, ep_ranks = ranks_of(cell)
        graph = SerialStepLowerer(
            SerialStepLowererConfig(
                EXPERTS,
                tp_ranks,
                ep_ranks=ep_ranks,
                provider=FixedProvider(),
                collective_form=form_of(cell),
            )
        ).lower(step())
        projected = [
            row
            for artifact in project_execution_graph_goal(graph).artifacts
            for row in rows_of(artifact.trace.messages)
        ]
        direct = rows_of(render(tp_ranks, ep_ranks, form_of(cell)).messages)
        e3[f"{name}-messages"] = sorted(projected) == sorted(direct)
        for profile, completed_ps in cell["completed_ps"]["400"].items():
            seen = done[name, profile]
            e3[f"{name}-{profile}"] = (seen["completed_ps"], seen["routing_mode"]) == (
                completed_ps,
                "all-gather",
            )
        blocks = cell.get("blocks_on_nodes")
        for rate in WORKLOAD["rates_gbps"]:
            spread = done[name, "spread", rate]
            e4[f"{name}-one-gpu-per-node-{rate}g"] = (
                spread["completed_ps"],
                spread["fabric_bytes"],
                spread["local_bytes"],
            ) == (cell["completed_ps"][str(rate)][FLUID], cell["payload_bytes"], 0)
            if blocks:
                together = done[name, "blocks", rate]
                e4[f"{name}-blocks-{rate}g"] = (
                    together["completed_ps"],
                    together["fabric_bytes"],
                    together["local_bytes"],
                ) == (
                    blocks["completed_ps"][str(rate)],
                    blocks["fabric_bytes"],
                    blocks["local_bytes"],
                )
    for name, cell in split.items():
        for profile, completed_ps in cell["completed_ps"]["400"].items():
            n4[f"{name}-{profile}"] = done[name, profile]["completed_ps"] == completed_ps
    return {
        "families": {
            "E3": verdict(e3),
            "E4": verdict(
                e4,
                blocks_on_nodes={
                    name: {
                        "completed_ps": {
                            str(rate): done[name, "blocks", rate]["completed_ps"]
                            for rate in WORKLOAD["rates_gbps"]
                        },
                        "fabric_bytes": done[name, "blocks", 400]["fabric_bytes"],
                        "local_bytes": done[name, "blocks", 400]["local_bytes"],
                    }
                    for name, cell in forms.items()
                    if "blocks_on_nodes" in cell
                },
            ),
            "N4": verdict(n4),
        },
        "refusal_controls": {},
        "isolation": isolation(),
    }


# The collective trace: family T


def segment_ends(segments: Iterable[Any], flows: list[Any], end: str) -> list[int]:
    """The first start or the last completion among the messages of each segment."""

    pick = {"start_time_ps": min, "completion_time_ps": max}[end]
    return [
        pick(getattr(flow, end) for flow in flows if part.first_tag <= flow.tag <= part.last_tag)
        for part in segments
    ]


def old_exchange() -> tuple[list[Any], GoalTrace]:
    """The all-to-all of the full population, two engines of two ranks."""

    ranks = (0, 1), (0, 1, 2, 3)
    return serial_step_collectives(
        step_tp_allreduces(step(), EXPERTS, ranks[0], ep_ranks=ranks[1]),
        step_moe_alltoalls(step(), EXPERTS, ranks[1]),
    ), render(*ranks)


def trace_lane(folder: Path) -> dict[str, Any]:
    records = [CollectiveTraceRecord.from_json(row) for row in TRACE["records"]]
    joined = render_collective_trace(records)
    rounding = TRACE["all_to_all_rounding_ps"]
    t1: dict[str, bool] = {"num_ranks": joined.trace.num_ranks == TRACE["num_ranks"]}
    completed = {}
    for rate, expected in TRACE["completed_ps"].items():
        flows = simulate(
            folder, f"records-{rate}g", joined.trace, int(rate), TRACE["profile"]
        ).flows
        completed[rate] = segment_ends(joined.segments, flows, "completion_time_ps")
        for index, (seen, at) in enumerate(zip(completed[rate], expected, strict=True)):
            late = rounding if records[index].op.value == "ALL_TO_ALLV" else 0
            t1[f"record{index}-{rate}g"] = at <= seen <= at + late

    steps = {}
    for cell in EXPECTED["all_gather_forms"]:
        where, form = ranks_of(cell), form_of(cell)
        listed = gathering_step_collectives(step(), EXPERTS, *where, form)
        steps[name_of(cell)] = (listed, render(*where, form), form)
    steps["tp2-dp2-all-to-all"] = (*old_exchange(), None)

    def there_and_back(name, listed, trace, form):
        """The step on the network, written as a trace, read, and on the network again."""

        original = simulate(folder, name, trace, 400, TRACE["profile"])
        started: dict[str, int] = {}
        names = {message.tag: message.operation_id for message in trace.messages}
        for flow in original.flows:
            operation = names[flow.tag]
            begin = flow.start_time_ps
            started[operation] = min(started.get(operation, begin), begin)
        release_ns = [
            -(-started[f"step-0:layer-{item.layer}:{item.name}"] // 1000) for item in listed
        ]
        written = step_trace_records(step(), listed, EXPERTS, release_ns, collective_form=form)
        path = write_collective_trace(written, folder / f"{name}.jsonl")
        read = read_collective_trace(path)
        again = write_collective_trace(read, folder / f"{name}-again.jsonl")
        back = render_collective_trace(read).trace
        parts = iter(rows_of(back.messages))
        replayed = []
        for item in listed:
            # a record holds one group, so the groups of an operation follow each other
            count = sum(
                message.operation_id == f"step-0:layer-{item.layer}:{item.name}"
                for message in trace.messages
            )
            replayed.append(sorted(next(parts)[1:4] for _ in range(count)))
        sent = [
            sorted(
                row[1:4]
                for row in rows_of(trace.messages)
                if row[0] == f"step-0:layer-{item.layer}:{item.name}"
            )
            for item in listed
        ]
        delay = (
            simulate(folder, f"{name}-again", back, 400, TRACE["profile"]).completed_ps
            - original.completed_ps
        )
        return {
            "same_messages": replayed == sent and next(parts, None) is None,
            "same_records": read == written,
            "same_bytes": again.read_bytes() == path.read_bytes() != b"",
            "delay_ps": delay,
            "records": len(written),
        }

    trips = in_parallel(
        {name: lambda name=name, one=one: there_and_back(name, *one) for name, one in steps.items()}
    )
    low, high = TRACE["round_trip_delay_ps"]
    listed_file = write_collective_trace(records, folder / "records.jsonl")
    lines = [json.loads(line) for line in listed_file.read_text(encoding="utf-8").splitlines()]
    t2, t3 = {}, {"listed_records": lines == TRACE["records"]}
    t3["listed_records_read"] = read_collective_trace(listed_file) == records
    for name, trip in trips.items():
        t2[f"{name}-messages"] = trip["same_messages"]
        t2[f"{name}-delay"] = low <= trip["delay_ps"] <= high
        t3[f"{name}-records"] = trip["same_records"]
        t3[f"{name}-bytes"] = trip["same_bytes"]
    return {
        "families": {
            "T1": verdict(t1, completed_ps=completed),
            "T2": verdict(
                t2,
                delay_ps={name: trip["delay_ps"] for name, trip in trips.items()},
                records={name: trip["records"] for name, trip in trips.items()},
            ),
            "T3": verdict(t3),
        },
        "refusal_controls": trace_refusals(folder / "refused.jsonl"),
        "isolation": isolation(),
    }


def trace_refusals(path: Path) -> dict[str, Any]:
    """R7 and R8, read from a file whose third line is wrong."""

    good = next(row for row in TRACE["records"] if row["op"] == "ALL_GATHER")
    width = len(good["group_global_ranks"])

    def bad(*words, without=(), **changes):
        row = {key: value for key, value in {**good, **changes}.items() if key not in without}
        path.write_text(f"{json.dumps(good)}\n\n{json.dumps(row)}\n", encoding="utf-8")
        return refused(ValueError, [f"{path.name}:3:", *words], lambda: read_collective_trace(path))

    records = [CollectiveTraceRecord.from_json(row) for row in TRACE["records"][:2]]
    early = replace(records[1], release_time_ns=records[0].release_time_ns - 1)
    unequal = [*good["send_counts"][:-1], good["send_counts"][-1] + 1]
    ranks = good["group_global_ranks"]
    return {
        "R7": verdict(
            {
                "schema": bad("schema must be", schema="simllm-collective-trace-v2"),
                "operation": bad("not a collective trace operation", op="BROADCAST"),
                "missing_field": bad("missing fields ['hidden_size']", without=["hidden_size"]),
                "unknown_field": bad("unknown fields ['bytes']", bytes=1),
                "repeated_rank": bad("repeats a rank", group_global_ranks=[*ranks[:-1], ranks[0]]),
                "shape_of_the_table": bad(
                    f"{width} by {width} table",
                    op="ALL_TO_ALLV",
                    send_counts=[[0] * (width - 1)] * width,
                ),
                "release_before_the_previous_one": refused(
                    ValueError,
                    ["record 1", "before"],
                    lambda: render_collective_trace([records[0], early]),
                ),
            }
        ),
        "R8": verdict(
            {
                "gather": bad("TRAF-95", send_counts=unequal),
                "scatter": bad("TRAF-95", op="REDUCE_SCATTER", send_counts=unequal),
            }
        ),
    }


# The vLLM adapter: families V1 and V2


def expert_config(
    architecture="MixtralForCausalLM", *, tp=1, dp=2, rank=0, experts=True, **parallel
):
    model = {"architectures": [architecture], "num_hidden_layers": ADAPTER["num_layers"]}
    if experts:
        model |= {
            "num_local_experts": ADAPTER["num_experts"],
            "num_experts_per_tok": ADAPTER["top_k"],
        }
    config = standin_config(
        hf_config=small_llama(**model), tensor_parallel_size=tp, data_parallel_size=dp
    )
    for name, value in {
        "enable_expert_parallel": experts,
        "all2all_backend": "allgather_reducescatter",
        "data_parallel_rank": rank,
        **parallel,
    }.items():
        setattr(config.parallel_config, name, value)
    return config


def serve(adapter, config, *, sink=None, **settings):
    adapter.reset_configuration()
    adapter.configure(
        config=adapter.SimExecutorConfig(emit_sampled_request_ids=True, **settings),
        step_sink=sink,
    )
    engine = StandinEngine(config, adapter.SimExecutor)
    for index, request in enumerate(ADAPTER["requests"]):
        prompt = range(3, 3 + request["prompt_tokens"])
        engine.add_request(f"req-{index}", prompt, request["output_tokens"])
    engine.run_busy_loop()
    return engine.model_executor


def network_ps(record: StepRecord, sink: HtsimStepSink, outcome: Any) -> int:
    """The part of a step that is not computation, whose time the lowering gives."""

    config = sink.config
    timing = SerialStepLowerer(
        SerialStepLowererConfig(
            config.dims, config.tp_ranks, provider=config.provider, gpu=config.gpu
        )
    ).timing(record)
    return outcome.makespan_ps - 1000 * sum(timing.layer_calc_ns)


def bound_forms(adapter, folder: Path) -> dict[str, Any]:
    """Family V1."""

    checks, observed = {}, {}
    for cell in ADAPTER["cells"]:
        name = f"{cell['architecture']}-{name_of(cell)}"
        ranks = tuple(cell["tensor_parallel_ranks"])
        dims = replace(
            EXPERTS,
            num_layers=ADAPTER["num_layers"],
            num_experts=ADAPTER["num_experts"],
            top_k=ADAPTER["top_k"],
            local_num_experts=ADAPTER["num_experts"] // (cell["tp"] * cell["dp"]),
        )
        sink = HtsimStepSink(
            sink_config(
                folder / name,
                ranks,
                dims=dims,
                profile=ADAPTER["profile"],
                rate_gbps=ADAPTER["rate_gbps"],
            )
        )
        config = expert_config(
            cell["architecture"], tp=cell["tp"], dp=cell["dp"], rank=cell["data_parallel_rank"]
        )
        executor = serve(adapter, config, sink=sink, dp_peers="mirror")
        # the last record only reports that the request has ended
        records = [record for record in executor.step_records if record.total_new_tokens]
        spent = [
            network_ps(record, sink, outcome)
            for record, outcome in zip(records, sink.outcomes, strict=True)
        ]
        bound = sink.config
        checks[f"{name}-ranks"] = list(executor.placement.tp_ranks) == list(ranks)
        checks[f"{name}-group"] = list(bound.ep_ranks) == cell["expert_ranks"]
        checks[f"{name}-form"] = bound.collective_form == executor.collective_form == form_of(cell)
        checks[f"{name}-steps"] = [record.total_new_tokens for record in records] == (
            ADAPTER["tokens_per_step"]
        )
        checks[f"{name}-network"] = spent == cell["network_ps_per_step"]
        observed[name] = spent
    return verdict(checks, network_ps_per_step=observed)


def without_the_setting(adapter) -> dict[str, Any]:
    """Family V2: what the setting does not touch, and what needs it."""

    def streams(config, dp_peers):
        executor = serve(adapter, config, dp_peers=dp_peers)
        return json.dumps(
            [
                step_records_to_json(executor.step_records),
                [step_result_to_json(result) for result in executor.step_results],
            ]
        ), executor.collective_form

    checks = {
        "default_backend_is_refused": refused(
            NotImplementedError,
            ["allgather_reducescatter", "SIMLLM_VLLM_DP_PEERS=mirror"],
            lambda: serve(adapter, expert_config()),
        )
    }
    for name, options in {
        "dense": {"experts": False, "tp": 2, "dp": 1},
        "naive": {"tp": 2, "dp": 1},
        "reducing": {"all2all_backend": "deepep_high_throughput"},
        "reducing_two_ranks": {"tp": 2, "all2all_backend": "nixl_ep"},
    }.items():
        unknown, mirror = (
            streams(expert_config(**options), peers) for peers in ("unknown", "mirror")
        )
        checks[f"{name}_streams"] = unknown == mirror and unknown[1] is None
    return verdict(checks)


def adapter_refusals(adapter) -> dict[str, Any]:
    """R9 and R10."""

    class GroupSink:
        def bind_expert_group(self, ep_ranks):
            raise AssertionError("a group without its form was bound")

        def __call__(self, record):
            return None

    return {
        "R9": verdict(
            {
                "unknown_value": refused(
                    ValueError,
                    ["SIMLLM_VLLM_DP_PEERS"],
                    lambda: adapter.SimExecutorConfig.from_env({"SIMLLM_VLLM_DP_PEERS": "2"}),
                ),
                "sink_without_forms": refused(
                    NotImplementedError,
                    ["GroupSink", "bind_expert_exchange"],
                    lambda: serve(adapter, expert_config(), sink=GroupSink(), dp_peers="mirror"),
                ),
            }
        ),
        "R10": verdict(
            {
                "architecture": refused(
                    NotImplementedError,
                    ["LlamaForCausalLM", "VLLM-56"],
                    lambda: serve(
                        adapter, expert_config("LlamaForCausalLM", tp=2), dp_peers="mirror"
                    ),
                ),
                "prefill_context_parallelism": refused(
                    NotImplementedError,
                    ["prefill context parallelism", "VLLM-56"],
                    lambda: serve(
                        adapter,
                        expert_config(prefill_context_parallel_size=2),
                        dp_peers="mirror",
                    ),
                ),
            }
        ),
    }


def adapter_lane(folder: Path) -> dict[str, Any]:
    with standin_vllm() as adapter:
        families = {"V1": bound_forms(adapter, folder), "V2": without_the_setting(adapter)}
        refusals = adapter_refusals(adapter)
    return {"families": families, "refusal_controls": refusals, "isolation": isolation()}


LANES = {
    "steps": steps_lane,
    "sinks": sinks_lane,
    "trace": trace_lane,
    "adapter": adapter_lane,
}


def main(lanes: dict[str, Any]) -> None:
    lane, folder = sys.argv[1], Path(sys.argv[2])
    folder.mkdir(parents=True)
    write_answer(folder, lanes[lane](folder))


if __name__ == "__main__":
    main(LANES)
