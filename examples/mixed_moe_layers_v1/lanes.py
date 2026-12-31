"""The families that need no framework, in three programs.

    python lanes.py LANE FOLDER

``run_study.py`` starts one program for each lane: ``network`` has the families I and N
and the directions, ``dims`` the family C, and ``adapter`` the family V. Each writes its
verdicts to ``FOLDER/answer.json``.
"""

from __future__ import annotations

import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any

from closed_forms import (
    FLUID,
    PACKETS,
    PROPAGATION_PS,
    Collective,
    collectives_of,
    network_ps,
)
from study_io import EXPECTED, REPOSITORY, verdict, write_answer

sys.path.insert(0, str(REPOSITORY))

from workload import EFFICIENCY, GPUS, SHAPES, WORKERS, dims_of, shape_of, step

from simllm.adapters.vllm_standin import StandinEngine, small_llama, standin_config, standin_vllm
from simllm.backends import (
    HtsimRnicConfig,
    HtsimStepSink,
    HtsimStepSinkConfig,
    SerialStepLowerer,
    SerialStepLowererConfig,
    run_htsim_rnic,
)
from simllm.compute import (
    GPU_ENVELOPES,
    ComputeProvider,
    DurationEstimate,
    ModelDims,
    RooflineProvider,
    step_kernel,
)
from simllm.core import CollectiveWork
from simllm.goal import GoalTrace, to_binary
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
    MoeMessageGrouping,
    RoutedMoeSupply,
    StepCollectiveForm,
    gathering_step_collectives,
    project_execution_graph_goal,
    render_sequenced_step_goal,
    render_step_goal,
    step_communication_phases,
)

Answer = dict[str, Any]
NETWORK = EXPECTED["network"]
FORMS = NETWORK["forms"]
SHORT = {"glm": "glm-4.5-air", "ernie": "ernie-4.5-21b-a3b"}
#: the network columns of the table, in its order
NETWORKS = tuple(product(NETWORK["networks"], NETWORK["link_rates_gbps"]))
CALC_NS = NETWORK["layer_ns"]


# One step of the network table


@dataclass(frozen=True)
class Cell:
    """One step of six layers, in the terms of the frozen table."""

    model: str
    form: str
    group: str
    tokens: int
    schedule: str

    @classmethod
    def named(cls, name: str) -> Cell:
        model, form, group, tokens, schedule = name.split()
        return cls(model, form, group, int(tokens), NETWORK["schedules"][schedule])

    @property
    def tp(self) -> int:
        return NETWORK["groups"][self.group]["tensor_ranks"]

    @property
    def tp_ranks(self) -> range:
        return range(self.tp)

    @property
    def ep_ranks(self) -> range:
        return range(self.tp * NETWORK["groups"][self.group]["engines"])

    @property
    def framing(self) -> str:
        return FORMS[self.form]["framing"]

    @property
    def reducing(self) -> bool:
        return self.framing == "reducing"

    @property
    def calc_ps(self) -> int:
        return 1_000 * CALC_NS * len(self.schedule)

    @property
    def dims(self) -> ModelDims:
        shared = {} if FORMS[self.form]["shared_expert"] else {"shared": 0}
        return dims_of(
            SHORT[self.model],
            shape_of(
                SHORT[self.model],
                tp=self.tp,
                ranks=len(self.ep_ranks),
                schedule=self.schedule,
                **shared,
            ),
        )

    @property
    def exchange(self) -> dict[str, Any]:
        """The expert group and the form, or nothing where every layer is dense."""

        if "r" not in self.schedule:
            return {}
        form = (
            StepCollectiveForm(ExpertExchange.ALL_TO_ALL)
            if self.reducing
            else StepCollectiveForm(ExpertExchange.ALL_GATHER, self.framing)
        )
        return {"ep_ranks": self.ep_ranks, "collective_form": form}

    def collectives(self) -> list[Collective]:
        """What the formulas say that a rank of the first engine takes part in."""

        config = SHAPES[SHORT[self.model]]["config"]
        return collectives_of(
            self.schedule,
            self.framing,
            hidden_bytes=2 * config["hidden_size"],
            top_k=SHAPES[SHORT[self.model]]["top_k"],
            tokens=self.tokens,
            tp=self.tp,
            dp=len(self.ep_ranks) // self.tp,
            shared=FORMS[self.form]["shared_expert"],
        )

    @property
    def routed(self) -> list[int]:
        return [layer for layer, kind in enumerate(self.schedule) if kind == "r"]

    @property
    def ends_with_a_computation(self) -> bool:
        """The last layer has no collective."""

        return self.collectives()[-1].layer < len(self.schedule) - 1

    def all(self, kind: str) -> Cell:
        """The same step with one kind of layer."""

        return replace(self, schedule=kind * len(self.schedule))

    def rules(self) -> list[list[Any]]:
        """The same collectives in the words of an inventory, with their ranks."""

        def ranks(name: str) -> range:
            if self.framing == "none" and name in ("all-gather", "reduce-scatter"):
                return self.ep_ranks[:: self.tp]
            return self.tp_ranks if name.startswith(("all-reduce", "tensor")) else self.ep_ranks

        return [
            [one.layer, WORDS[one.name], list(ranks(one.name)), one.payload_bytes]
            for one in self.collectives()
        ]

    def render(self, **options: Any) -> GoalTrace:
        return render_step_goal(
            step(self.tokens), self.dims, self.tp_ranks, CALC_NS, **self.exchange, **options
        )


class FixedProvider(ComputeProvider):
    """The frozen computation of a step, whatever its kernel."""

    def __init__(self, duration_ps: int) -> None:
        self.duration_ps = duration_ps

    def estimate(self, kernel: Any, gpu: Any) -> DurationEstimate:
        return DurationEstimate(self.duration_ps, bound="measured")


#: the word of an inventory for a collective of the formulas
WORDS = {
    "all-reduce attention": "all-reduce",
    "all-reduce mlp": "all-reduce",
    "tensor-gather": "all-gather",
    "tensor-scatter": "reduce-scatter",
    "all-gather": "all-gather",
    "reduce-scatter": "reduce-scatter",
    "dispatch": "all-to-allv",
    "combine": "all-to-allv",
}


def seen_by_rank_0(layer: int, work: CollectiveWork) -> list[Any]:
    """A collective of an inventory: its layer, its word, its ranks and its bytes."""

    [ranks] = [group for group in work.groups if 0 in group]
    payload = work.payload_bytes
    if work.pair_payload_bytes:
        # rank 0 sends the tokens in a dispatch and gets the outputs in a combine
        [payload] = {size for *pair, size in work.pair_payload_bytes if 0 in pair}
        if len(work.pair_payload_bytes) != len(ranks) - 1:
            raise RuntimeError("an exchange does not reach every other rank")
    return [layer, work.collective, list(ranks), payload]


def rows_of(messages: Iterable[Any]) -> Counter[tuple[Any, ...]]:
    return Counter(
        (one.operation_id, one.source_rank, one.destination_rank, one.payload_bytes)
        for one in messages
    )


def captured_routing(cell: Cell, layers: Iterable[int]) -> RoutedMoeSupply:
    """A routing for these layers, with the experts spread in order over the ranks."""

    dims, layers = cell.dims, tuple(layers)
    tokens = tuple(
        RoutedToken(
            phase=ForwardPhase.PREFILL,
            token_index=token,
            token_id=token,
            layers=tuple(
                RoutedLayer(
                    layer_index=layer,
                    expert_ids=tuple(
                        (7 * token + 13 * place + layer) % dims.num_experts
                        for place in range(dims.top_k)
                    ),
                )
                for layer in layers
            ),
        )
        for token in range(cell.tokens)
    )
    request = RoutedRequest(
        request_id="r", prompt_token_count=cell.tokens, output_token_count=1, tokens=tokens
    )
    owners = tuple(
        (layer, expert, expert // dims.local_num_experts)
        for layer in layers
        for expert in range(dims.num_experts)
    )
    return RoutedMoeSupply(
        engine_rank=0,
        routed_experts=RoutedExperts(
            trace_schema=PREPLAY_TRACE_SCHEMA,
            trace_sha256="0" * 64,
            expert_count=dims.num_experts,
            top_k=dims.top_k,
            moe_layer_indices=layers,
            requests=(request,),
        ),
        placements=(ExpertPlacementSnapshot(placement_epoch=0, expert_owners=owners),),
        step_placement_epochs=((0, 0),),
    )


def in_the_loop_ps(cell: Cell, network: str, gbps: int) -> int:
    """The closed loop: a step from the lowering to the end of its last message."""

    if not cell.collectives():
        return cell.calc_ps
    with tempfile.TemporaryDirectory() as folder:
        sink = HtsimStepSink(
            HtsimStepSinkConfig(
                dims=cell.dims,
                tp_ranks=cell.tp_ranks,
                provider=FixedProvider(cell.calc_ps),
                profile=network,
                linkspeed_bps=gbps * 10**9,
                workdir=Path(folder),
                **cell.exchange,
            )
        )
        return sink(step(cell.tokens)).step_latency_ps


def rendered_directly_ps(cell: Cell, network: str, gbps: int) -> int:
    with tempfile.TemporaryDirectory() as folder:
        goal = cell.render().write(Path(folder) / "step.goal")
        result = run_htsim_rnic(
            HtsimRnicConfig(
                goal_bin=to_binary(goal),
                profile=network,
                linkspeed_bps=gbps * 10**9,
                completion_csv=goal.with_suffix(".csv"),
            )
        )
        return result.job_completion_time_ps()


def loops_of(cell: Cell) -> list[int]:
    """What the network takes in the closed loop, for each column of the table."""

    return [in_the_loop_ps(cell, *where) - cell.calc_ps for where in NETWORKS]


def report(cell: Cell) -> dict[str, Any]:
    """Everything about one cell of the table."""

    record, dims, options = step(cell.tokens), cell.dims, cell.exchange
    listed = gathering_step_collectives(
        record, dims, cell.tp_ranks, options["ep_ranks"], options["collective_form"]
    )
    direct = cell.render()
    graph = SerialStepLowerer(
        SerialStepLowererConfig(
            dims, cell.tp_ranks, provider=FixedProvider(cell.calc_ps), **options
        )
    ).lower(record)
    messages = rows_of(direct.messages)
    same = {
        "serial graph": messages
        == rows_of(
            message
            for artifact in project_execution_graph_goal(graph).artifacts
            for message in artifact.trace.messages
        )
    }
    if cell.reducing:
        same["communication phases"] = messages == Counter(
            (
                f"step-0:{phase.phase_id.partition(':round-')[0]}",
                part.source_rank,
                part.destination_rank,
                part.payload_bytes,
            )
            for phase in step_communication_phases(
                record, dims, cell.tp_ranks, ep_ranks=cell.ep_ranks
            )
            for part in phase.segments
        )
        supply = captured_routing(cell, cell.routed)
        same["sequenced rendering"] = rows_of(
            render_sequenced_step_goal(
                record,
                dims,
                cell.tp_ranks,
                CALC_NS,
                ep_ranks=cell.ep_ranks,
                routed_supply=supply,
                message_grouping=MoeMessageGrouping.PER_EXPERT_GROUP,
            ).messages
        ) == rows_of(cell.render(routed_supply=supply).messages)
    #: what rank 0 sends and what it receives in each collective
    ports: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for message in direct.messages:
        for side, rank in enumerate((message.source_rank, message.destination_rank)):
            if rank == 0:
                ports[message.operation_id][side] += message.payload_bytes
    return {
        "listed": [seen_by_rank_0(item.layer, item.work) for item in listed],
        "same": same,
        "sent": sum(sent for sent, _ in ports.values()),
        "busier_side": sum(map(max, ports.values())),
        "loop_ps": loops_of(cell),
        "direct_ps": [rendered_directly_ps(cell, *where) - cell.calc_ps for where in NETWORKS],
    }


def network_lane() -> Answer:
    cells = {name: Cell.named(name) for name in NETWORK["cells"]}
    uniform = list(dict.fromkeys(cell.all(kind) for cell in cells.values() for kind in "dr"))
    with ProcessPoolExecutor(WORKERS) as pool:
        reports = dict(zip(cells, pool.map(report, cells.values()), strict=True))
        loops = dict(zip(uniform, pool.map(loops_of, uniform), strict=True))
    loops |= {cells[name]: found["loop_ps"] for name, found in reports.items()}

    #: the rows of the table that hold for one of its three columns after the first
    rows = [(cells[name], reports[name], NETWORK["cells"][name]) for name in cells]
    sums, gathers = ([row for row in rows if row[0].reducing is kind] for kind in (True, False))
    every_way = {
        way: all(found["same"].get(way, True) for _, found, _ in rows)
        for way in reports[next(iter(cells))]["same"]
    }
    families = {
        "I1": verdict(
            {
                "collectives": all(
                    found["listed"] == cell.rules() and len(cell.rules()) == frozen[0]
                    for cell, found, frozen in rows
                ),
                "bytes that a rank sends, all-gather": all(
                    found["sent"] == frozen[1] for _, found, frozen in gathers
                ),
                "bytes that a rank sends, all-to-all": all(
                    found["sent"] == frozen[1] for _, found, frozen in sums
                ),
            },
            cells={"all-gather": len(gathers), "all-to-all": len(sums)},
        ),
        "I2": verdict(every_way),
        "N1": verdict(
            {
                f"{network} {gbps}": all(
                    found["loop_ps"][column] == frozen[2 + column] for _, found, frozen in rows
                )
                for column, (network, gbps) in enumerate(NETWORKS)
            }
        ),
    }

    predicted: dict[bool, list[tuple[int, int]]] = {True: [], False: []}
    recorded = []
    for cell, found, frozen in rows:
        for (network, _), got, want in zip(NETWORKS, found["direct_ps"], frozen[2:], strict=True):
            if cell.reducing and network == PACKETS:
                recorded.append(got / want - 1)
            else:
                predicted[cell.ends_with_a_computation].append((got, want))
    families["N2"] = verdict(
        {
            "steps that end with a collective": all(got == want for got, want in predicted[False]),
            "steps that end with a computation": all(got == want for got, want in predicted[True]),
        },
        steps=[len(predicted[False]), len(predicted[True])],
        largest_difference_ps=max(abs(got - want) for got, want in predicted[True]),
        all_to_all_on_rnic_nn=[round(min(recorded), 5), round(max(recorded), 5)],
    )

    column = NETWORKS.index((FLUID, 400))
    checks, factors = {}, {}
    for name, frozen in NETWORK["approximations_rnic_nn_fluid_400"].items():
        form, schedule = name.split()
        cell = Cell.named(f"glm {form} tp2-dp4 64 {schedule}")
        alone = replace(cell, form=form.removesuffix("-shared"))
        mixed, routed, dense = (
            loops[one][column] for one in (cell, alone.all("r"), cell.all("d"))
        )
        checks[name] = [mixed, routed, dense] == list(frozen.values())
        factors[name] = [round(routed / mixed, 3), round(mixed / dense, 3)]
    families["N3"] = verdict(checks, too_long_and_too_short=factors)

    long = [cell for cell in cells.values() if cell.tokens > 1]
    ladders: dict[bool, list[bool]] = {True: [], False: []}
    for first in long:
        if first.model == "glm" and first.schedule == NETWORK["schedules"]["prefix"]:
            alternate, tail, prefix, middle = (
                loops[replace(first, schedule=NETWORK["schedules"][name])]
                for name in ("alternate", "tail", "prefix", "middle")
            )
            for times in zip(alternate, tail, prefix, middle, strict=True):
                ladders[first.framing == "decoder-layer"].append(
                    times[0] < times[1] < times[2] == times[3]
                )
    added = {True: [], False: []}
    for name, cell in cells.items():
        if "-shared" in name:
            with_it, without = (
                Counter(map(repr, reports[one]["listed"]))
                for one in (name, name.replace("-shared", ""))
            )
            reductions = [one for one in cell.rules() if one[1] == "all-reduce"]
            own = [repr(one) for one in reductions if one[0] in cell.routed][::2]
            expected = Counter(own) if cell.reducing else Counter()
            added[cell.reducing].append(with_it - without == expected and not without - with_it)
    slower = [
        mixed > routed
        for name, cell in cells.items()
        if name.startswith(("glm reducing tp4-dp2 1 ", "ernie reducing tp4-dp2 1 "))
        for mixed, routed in zip(loops[cell], loops[cell.all("r")], strict=True)
    ]
    directions = {
        "B1": verdict(
            {"alternate < tail < prefix = middle": all(ladders[False])},
            whole_decoder_layers_do_too=all(ladders[True]),
        ),
        "B2": verdict(
            {"exchange that returns sums": all(added[True]), "default": all(added[False])}
        ),
        "B3": verdict(
            {
                "64 tokens": all(
                    dense < mixed <= routed
                    for cell in long
                    for dense, mixed, routed in zip(
                        loops[cell.all("d")], loops[cell], loops[cell.all("r")], strict=True
                    )
                ),
                "one token": (sum(slower), len(slower)) == (20, 24),
            }
        ),
    }
    bounds = [
        PROPAGATION_PS * sum(len(one.rounds) for one in cell.collectives())
        <= took
        <= network_ps(cell.collectives(), *where)
        for cell, times in loops.items()
        for where, took in zip(NETWORKS, times, strict=True)
    ]
    return {
        "families": families,
        "behavioral_relations": directions,
        "sanity_bounds": {"steps": len(bounds), "outside": bounds.count(False)},
        "after_the_freeze": {
            "I1": verdict(
                {
                    "bytes on the busier side of a port": all(
                        found["busier_side"] == frozen[1] for _, found, frozen in rows
                    )
                }
            ),
            "N2": verdict(
                {
                    "whole nanoseconds": all(
                        got == want // 1_000 * 1_000 for got, want in predicted[True]
                    )
                }
            ),
        },
    }


# The family C


def layers_of_a_step() -> Answer:
    checks = {}
    for name, frozen in EXPECTED["layers_of_a_step_ns"]["rows"].items():
        model, phase, priced = name.split()
        kind, _, count = phase.partition("-")
        record = step(int(count)) if kind == "prefill" else step(1, 4_097)
        dims = dims_of(model, shape_of(model))
        graph = SerialStepLowerer(
            SerialStepLowererConfig(
                dims,
                range(1),
                provider=RooflineProvider(
                    efficiency=EFFICIENCY, enable_layer_breakdown=priced == "breakdown"
                ),
                gpu=GPU_ENVELOPES["h100"],
            )
        ).lower(record)
        works = [operation.work for operation in graph.operations]
        kernel = step_kernel(dims, record, num_sampled=1)
        checks[name] = [work.nominal_duration_ps for work in works] == [
            1_000 * ns for ns in frozen
        ] and [sum(work.flops for work in works), sum(work.hbm_bytes for work in works)] == [
            int(kernel.flops),
            int(kernel.bytes_moved),
        ]
    return verdict(checks)


def dims_lane() -> Answer:
    return {"families": {"C1": layers_of_a_step()}}


# The family V


def adapter_lane() -> Answer:
    """The stand-in engine of the vLLM adapter in front of the simulator."""

    table = EXPECTED["adapter_on_the_network"]
    tp, engines, gbps = table["tensor_ranks"], table["engines"], table["link_rate_gbps"]
    gpu = GPUS[table["gpu"]]
    checks: dict[str, bool] = {}
    inside = []
    for name, row in table["shapes"].items():
        shape = shape_of(name, tp=tp, ranks=tp * engines, schedule=row["schedule"])
        for key, frozen in row["steps"].items():
            backend, network = key.split()
            prompt = table["prompt_tokens"]
            with tempfile.TemporaryDirectory() as folder, standin_vllm() as adapter:
                config = standin_config(
                    hf_config=small_llama(**SHAPES[name]["config"] | row["config"]),
                    tensor_parallel_size=tp,
                    data_parallel_size=engines,
                )
                config.parallel_config.enable_expert_parallel = True
                config.parallel_config.all2all_backend = backend
                sink = HtsimStepSink(
                    HtsimStepSinkConfig(
                        dims=adapter.model_dims_from_vllm_config(config),
                        tp_ranks=range(tp),
                        provider=RooflineProvider(efficiency=EFFICIENCY),
                        gpu=GPU_ENVELOPES[table["gpu"]],
                        profile=network,
                        linkspeed_bps=gbps * 10**9,
                        workdir=Path(folder),
                    )
                )
                adapter.configure(
                    config=adapter.SimExecutorConfig(
                        gpu=table["gpu"],
                        efficiency=EFFICIENCY,
                        emit_sampled_request_ids=True,
                        dp_peers="mirror",
                    ),
                    step_sink=sink,
                )
                engine = StandinEngine(config, adapter.SimExecutor)
                engine.add_request("r", range(3, 3 + prompt), table["output_tokens"])
                engine.run_busy_loop()
            steps = [
                [sum(one.layer_calc_ns), one.makespan_ps - 1_000 * sum(one.layer_calc_ns)]
                for one in sink.outcomes
            ]
            checks[f"{name} {key}"] = steps == frozen
            for (tokens, context), one in zip(((prompt, prompt), (1, prompt + 1)), sink.outcomes):
                collectives = collectives_of(
                    shape.schedule,
                    "reducing" if backend.startswith("deepep") else "none",
                    hidden_bytes=shape.hidden * shape.element_bytes,
                    top_k=shape.top_k,
                    tokens=tokens,
                    tp=tp,
                    dp=engines,
                    shared=True,
                )
                rounds = sum(len(one.rounds) for one in collectives)
                weights_ps = shape.weight_bytes * 10**12 / gpu.bytes_per_second
                roofs = sum(gpu.roofs_ps(shape.work(tokens, context)))
                inside.append(
                    max(weights_ps, PROPAGATION_PS * rounds)
                    <= one.makespan_ps
                    <= roofs + network_ps(collectives, network, gbps)
                )
    return {
        "families": {"V1": verdict(checks)},
        "sanity_bounds": {"steps": len(inside), "outside": inside.count(False)},
    }


LANES = {"network": network_lane, "dims": dims_lane, "adapter": adapter_lane}


if __name__ == "__main__":
    write_answer(Path(sys.argv[2]), LANES[sys.argv[1]]())
