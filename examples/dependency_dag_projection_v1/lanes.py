"""The families, the directions and the refusal controls, in three programs.

    python lanes.py LANE FOLDER

``run_study.py`` starts one program for each lane: ``layers`` has the families L and U
and most directions, ``graphs`` the families D, R, S and N, and ``refusals`` the
controls. Each writes its verdicts to ``FOLDER/answer.json``.
"""

from __future__ import annotations

import sys
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import replace
from functools import partial
from itertools import pairwise, product
from pathlib import Path
from typing import Any

from closed_forms import (
    FLUID,
    PACKETS,
    WORKLOAD,
    dependency_order,
    duration_ps,
    local_round_ps,
    solve,
    solve_packet_by_packet,
    waits_for,
)
from study_io import EXPECTED, REPOSITORY, refused, verdict, write_answer

sys.path.insert(0, str(REPOSITORY))

from workload import (
    DEPENDENCIES,
    DIMS,
    RANKS,
    Graph,
    Job,
    Ran,
    config,
    one_after_the_other,
    overlapping,
    run_all,
    session,
    step,
)

from simllm.backends import (
    HtsimRnicConfig,
    HtsimStepSink,
    NvlinkSwitchConfig,
    NvlinkSwitchMode,
    load_nvlink_candidate_profile,
    run_htsim_rnic,
)
from simllm.backends.peer_step import PeerPacketConfig
from simllm.goal import to_binary
from simllm.placement import (
    FabricLink,
    FabricNodePlacement,
    FabricTopologyManifest,
    GpuFabricPlacement,
    NicFabricPlacement,
    PeerFabric,
    PeerPortPlacement,
    PeerRoute,
    declared_manifest,
)
from simllm.traffic import (
    ARTIFACT_ORDERS,
    INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE,
    MOE_LAYER_ORDERING_SHARED_OVERLAP,
    MoeLayerComputeSplit,
    project_execution_graph_goal,
    render_step_goal,
    verify_execution_goal_projection,
)

Answer = dict[str, Any]
PHASES = ("prefill", "decode")
LAYERS = WORKLOAD["num_layers"]
RATES = WORKLOAD["link_rates_gbps"]
#: one of the three frozen shared experts, from the shortest to the longest
SHARED = range(3)


def bounds_of(ran: dict[Any, Ran]) -> dict[str, Any]:
    """The sanity bounds, for every run of a lane that kept a schedule."""

    kept = [one for one in ran.values() if one.schedules]
    return {
        "steps": sum(len(one.schedules) for one in kept),
        "outside": sum(not one.within_bounds for one in kept),
    }


# Families L and U


Cell = tuple[str, int, int, int]


def cells_of(group: str) -> dict[Cell, dict[str, Any]]:
    """The frozen rows of both phases by network, rate, expert ranks and tensor ranks."""

    cells: dict[Cell, dict[str, Any]] = defaultdict(dict)
    for name, rows in EXPECTED["live"][group].items():
        network, gbps, width, tp, phase = name.split()
        cells[network, int(gbps), int(width[2:]), int(tp[2:])][phase] = rows
    return cells


def late_ps(network: str, width: int) -> int:
    """How much later a step may end when its exchanges have more than two ranks."""

    exchanges = 2 * LAYERS if network == FLUID and width > 2 else 0
    return exchanges * WORKLOAD["all_to_all_rounding_ps"]


def shared_decides(row: list[int]) -> bool:
    """Whether the shared expert takes longer than the exchange beside it."""

    shared_ns, in_turn_ps, beside_ps = row
    return in_turn_ps - beside_ps < 1_000 * LAYERS * shared_ns


def attributed(
    cell: Cell, phase: str, row: list[int], step_ps: int, *, pair_in_one_node: bool
) -> tuple[int, int]:
    """The computation and the collectives on the longest chain of a step."""

    network, gbps, _, tp = cell
    beside_ns = row[0] if shared_decides(row) else WORKLOAD["routed_expert_ns"][phase]
    kernel_ps = 1_000 * LAYERS * (WORKLOAD["pre_dispatch_ns"][phase] + beside_ns)
    if not shared_decides(row):
        return kernel_ps, step_ps - kernel_ps
    # the shared expert hides both exchanges, and the reduction before it stays
    payload = WORKLOAD["tokens"][phase] * WORKLOAD["hidden_size"] * WORKLOAD["dtype_bytes"]
    reduction_ps = 0
    if tp == 2:
        reduction_ps = duration_ps(network, gbps)(("r", 0, payload))
        if pair_in_one_node:
            reduction_ps = 2 * local_round_ps(payload // 2)
    return kernel_ps, LAYERS * reduction_ps


#: the model of ``moe_layer_ordering_v1``, which published direct renderings
DIRECT_DIMS = replace(DIMS, num_experts=16, moe_intermediate_size=512)


def direct_options(network: str, width: int, shared_ns: int) -> dict[str, Any]:
    """The workload of ``moe_layer_ordering_v1``: 32 tokens, or 8 for each rank."""

    split = MoeLayerComputeSplit(
        ordering=MOE_LAYER_ORDERING_SHARED_OVERLAP,
        pre_dispatch_ns=6_000,
        routed_expert_ns=6_000,
        shared_expert_ns=shared_ns,
    )
    return {
        "dims": DIRECT_DIMS,
        "width": width,
        "uniform_tokens_per_rank": 32 if network == FLUID else 8 * width,
        "moe_layer_split": split,
        **DEPENDENCIES,
    }


def rendered_directly_ps(network: str, options: dict[str, Any]) -> int:
    """The same step as one program, with the overlap that the renderer writes."""

    split, tokens = options["moe_layer_split"], options["uniform_tokens_per_rank"]
    trace = render_step_goal(
        step("prefill", tokens=tokens),
        DIRECT_DIMS,
        (0,),
        split.pre_dispatch_ns + split.routed_expert_ns + split.shared_expert_ns,
        ep_ranks=range(options["width"]),
        uniform_tokens_per_rank=tokens,
        moe_layer_split=split,
    )
    with tempfile.TemporaryDirectory() as folder:
        goal = trace.write(Path(folder) / "step.goal")
        rendered = HtsimRnicConfig(
            goal_bin=to_binary(goal, goal.with_suffix(".bin")),
            profile=network,
            linkspeed_bps=400 * 10**9,
            completion_csv=goal.with_suffix(".csv"),
        )
        return run_htsim_rnic(rendered).job_completion_time_ps()


def uneven_jobs() -> Iterator[tuple[Any, Job]]:
    for name, rows in EXPECTED["uneven"]["steps"].items():
        network, gbps, phase = name.split()
        for (experts, *_), order in product(rows, ARTIFACT_ORDERS):
            resident = [*EXPECTED["uneven"]["experts_on_ranks_0_1_2"], experts]
            options = {
                "width": 4,
                "tp": 2,
                "local_experts_by_rank": dict(enumerate(resident)),
                "artifact_order": order,
            }
            yield (name, experts, order), Job(network, int(gbps), (phase,), options=options)


def layers_lane() -> Answer:
    everywhere, placed = cells_of("all_remote"), cells_of("tensor_pair_in_one_node")
    in_one_node = {"placement_manifest": declared_manifest(tp=2, dp=2, gpus_per_node=2)}
    jobs: dict[Any, Job] = {}
    for (group, cells), place in product(
        (("all-remote", everywhere), ("placed", placed)), SHARED
    ):
        for cell in cells:
            network, gbps, width, tp = cell
            where = {"width": width, "tp": tp, **(in_one_node if group == "placed" else {})}
            serial, beside = where | one_after_the_other(place), where | overlapping(place)
            jobs[group, cell, place, "in-turn"] = Job(network, gbps, PHASES, options=serial)
            jobs[group, cell, place, "beside"] = Job(network, gbps, PHASES, options=beside)
            if group == "placed":
                continue
            jobs["bystander", cell, place] = Job(
                network, gbps, PHASES, bystander=True, options=serial | DEPENDENCIES
            )
            if (network, gbps) == (PACKETS, 400):
                jobs["session", cell, place] = Job(
                    network, gbps, PHASES, options=beside | session(width)
                )
    published = {
        (*name.split(), int(shared_ns)): step_ps
        for name, rows in EXPECTED["direct_rendering_published_ps"].items()
        for shared_ns, step_ps in rows.items()
    }
    for network, width, shared_ns in published:
        options = direct_options(network, int(width[2:]), shared_ns)
        jobs["direct", network, width, shared_ns] = Job(network, 400, options=options)
    jobs |= {("uneven", *key): job for key, job in uneven_jobs()}
    ran = run_all(jobs)

    taken, follows, b1, b2, b5 = {}, {}, {}, {}, {}
    for (group, cells), place in product(
        (("all-remote", everywhere), ("placed", placed)), SHARED
    ):
        for cell, phases in cells.items():
            network, _, width, _ = cell
            in_turn, beside = (ran[group, cell, place, how] for how in ("in-turn", "beside"))
            label = f"{group} {' '.join(map(str, cell))} shared-{place}"
            told = (beside.totals.ttft_attribution, beside.totals.decode_attribution)
            told_ps = (beside.totals.ttft_ps, beside.totals.tpot_ps)
            for index, phase in enumerate(PHASES):
                row, exchanges_ps = phases[phase][place], late_ps(network, width)
                serial_ps, beside_ps = (
                    one.results[index].step_latency_ps for one in (in_turn, beside)
                )
                taken[f"{label} {phase}"] = (
                    0 <= serial_ps - row[1] <= exchanges_ps
                    and 0 <= beside_ps - row[2] <= (0 if shared_decides(row) else exchanges_ps)
                    and told_ps[index] == beside_ps
                )
                follows[f"{label} {phase}"] = attributed(
                    cell, phase, row, beside_ps, pair_in_one_node=group == "placed"
                ) == (told[index].kernel_ps, told[index].collective_ps)
            b5[label] = in_turn.network_runs == beside.network_runs > 0
            if group == "all-remote":
                watched = ran["bystander", cell, place]
                b1[label] = watched.results == in_turn.results and all(
                    len(schedule.artifact_ids) > locality.artifact_count
                    and all(len(names) == 1 for names in schedule.artifact_operation_ids)
                    for schedule, locality in zip(
                        watched.schedules, in_turn.localities, strict=True
                    )
                )
    for (network, gbps, width, tp), place in product(everywhere, SHARED):
        if gbps == RATES[0] and tp == 1:
            slow, fast = (
                [one.step_latency_ps for one in ran["all-remote", cell, place, "beside"].results]
                for cell in ((network, rate, width, tp) for rate in RATES)
            )
            b2[f"{network} ep{width} shared-{place}"] = all(
                one == two if place == SHARED[-1] else one > two
                for one, two in zip(slow, fast, strict=True)
            )

    l4, direct_ps = {}, {}
    for key, published_ps in published.items():
        label, job = " ".join(map(str, key)), ("direct", *key)
        direct_ps[label] = {
            "closed_loop": ran[job].step_ps,
            "direct": rendered_directly_ps(key[0], jobs[job].options),
        }
        l4[label] = set(direct_ps[label].values()) == {published_ps}
    l5 = {
        f"{' '.join(map(str, cell))} shared-{place}": one.results
        == ran["all-remote", cell, place, "beside"].results
        for (kind, cell, place, *_), one in ran.items()
        if kind == "session"
    }

    u1, u2, b3, b6, overstated = {}, {}, {}, {}, {}
    for name, rows in EXPECTED["uneven"]["steps"].items():
        network, _, phase = name.split()
        steps = {}
        for experts, step_ps, in_levels_ps in rows:
            now, default = (ran["uneven", name, experts, order] for order in ARTIFACT_ORDERS[::-1])
            label, steps[experts] = f"{name} {experts} experts", now.step_ps
            u1[label] = 0 <= now.step_ps - step_ps <= late_ps(network, 4)
            if experts == 4:
                u2[label] = default.step_ps == now.step_ps
                continue
            u2[label] = "does not depend on" in (default.refusal or "") and not default.published
            ratio = in_levels_ps / now.step_ps
            overstated[label] = round(ratio, 4)
            b6[label] = 1.05 <= round(ratio, 2) <= 1.22
        # the exchange hides the additional work of rank 3 up to this many experts
        hidden = 6 if phase == "prefill" else 5
        beyond = [experts for experts in steps if experts > hidden]
        layer_ps = {
            int(experts): 1_000 * layer_ns
            for experts, layer_ns in EXPECTED["uneven"]["layer_ns_by_experts"][phase].items()
        }
        b3[name] = (
            {step_ps for experts, step_ps in steps.items() if experts <= hidden} == {steps[4]}
            and steps[4] < steps[beyond[0]]
            and all(
                steps[more] - steps[fewer] == LAYERS * (layer_ps[more] - layer_ps[fewer])
                for fewer, more in pairwise(beyond)
            )
        )
    return {
        "families": {
            "L1": verdict({name: ok for name, ok in taken.items() if name.startswith("all")}),
            "L2": verdict(follows),
            "L3": verdict({name: ok for name, ok in taken.items() if name.startswith("placed")}),
            "L4": verdict(l4, step_ps=direct_ps),
            "L5": verdict(l5),
            "U1": verdict(u1),
            "U2": verdict(u2),
        },
        "behavioral_relations": {
            "B1": verdict(b1),
            "B2": verdict(b2),
            "B3": verdict(b3),
            "B5": verdict(b5),
            "B6": verdict(b6, in_levels_over_step=overstated),
        },
        "sanity_bounds": bounds_of(ran),
    }


# Families D, R, S and N


#: a named graph with an exchange and a computation in one exact level, which runs today
MIXED_LEVEL = "collective-and-computation-in-a-level"


def random_graph(frozen: dict[str, Any], *, shared: bool, listing: bool = False) -> Graph:
    """A random graph. The collectives of a pair share a queue, or each has its own."""

    rows, queues = frozen["operations"], []
    for index, row in enumerate(rows):
        if row[0] == "c":
            queues.append(f"stream-{row[1]}-{row[5]}")
        else:
            queues.append(f"pair-{row[1]}" if shared else f"own-{index}")
    order = dependency_order(waits_for(rows, queues), frozen["completion"]) if listing else ()
    return Graph(rows, frozen["completion"], queues, [row[4] for row in rows], order)


def contention_graph(row: dict[str, Any]) -> Graph:
    """Two exchanges on ranks 0 and 1. A computation on rank 2 holds the second one back."""

    exchange, offset_ps = ["x", 0, row["bytes"]], row["second_starts_ps"]
    if not offset_ps:
        return Graph([[*exchange, []], [*exchange, []]])
    return Graph([[*exchange, []], ["c", 2, offset_ps // 1_000, []], [*exchange, [1]]])


def graphs_lane() -> Answer:
    cases = EXPECTED["cases"]
    graphs = EXPECTED["random"]["graphs"]
    contention = EXPECTED["contention"]["rows"]
    inside = EXPECTED["inside_a_node"]
    jobs: dict[Any, Job] = {}
    for name, case in cases.items():
        for key in case["step_ps"]:
            network, gbps = key.split()
            graph = Graph(case["operations"], case["completion"])
            jobs["case", name, key] = Job(network, int(gbps), graph=graph, options=DEPENDENCIES)
            if name == MIXED_LEVEL:
                jobs["in-levels", key] = Job(network, int(gbps), graph=graph)
    for index, frozen in enumerate(graphs):
        shared, own = (random_graph(frozen, shared=one) for one in (True, False))
        listed = random_graph(frozen, shared=True, listing=True)
        for network in (FLUID, PACKETS):
            jobs["shared", index, network] = Job(network, 400, graph=shared, options=DEPENDENCIES)
            jobs["listed", index, network] = Job(network, 400, graph=listed, options=DEPENDENCIES)
            jobs["own", index, network] = Job(network, 400, graph=own, options=DEPENDENCIES)
        jobs["session", index, PACKETS] = Job(
            PACKETS, 400, graph=own, options=DEPENDENCIES | session(RANKS)
        )
    for index, row in enumerate(contention):
        graph = contention_graph(row)
        jobs["contention", index, "session"] = Job(
            PACKETS, 400, graph=graph, options=DEPENDENCIES | session(3)
        )
        jobs["contention", index, "alone"] = Job(PACKETS, 400, graph=graph, options=DEPENDENCIES)
    node = {"tp": 4, "placement_manifest": declared_manifest(tp=4, dp=1, gpus_per_node=4)}
    for (name, case), arm in product(inside["cases"].items(), ("off", "upper")):
        charged = {
            "width": 4,
            "collective_fixed_cost_envelope": INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE.envelope_id,
            "collective_fixed_cost_arm": arm,
            "collective_endpoint_rate": "declared",
        }
        jobs["inside", name, arm] = Job(
            FLUID, 400, graph=Graph(case["operations"]), options=node | charged | DEPENDENCIES
        )
    ran = run_all(jobs)

    d1, d2, d3 = {}, {}, {}
    for name, case in cases.items():
        graph = Graph(case["operations"], case["completion"])
        for key, step_ps in case["step_ps"].items():
            one, (network, gbps) = ran["case", name, key], key.split()
            wanted = solve(graph.rows, graph.queue_names, duration_ps(network, int(gbps)))
            d1[f"{name} {key}"] = one.step_ps == step_ps
            d2[f"{name} {key}"] = one.times == wanted
            if case["completion"]:
                boundary = max(one.times[index][1] for index in case["completion"])
                last = max(end for _, end in one.times)
                d3[f"{name} {key}"] = one.step_ps == boundary < last

    r1, r2, r3, b4, packets, later = {}, {}, {}, {}, {}, {}
    refused_alone = dict.fromkeys((FLUID, PACKETS), 0)
    for index, frozen in enumerate(graphs):
        rows = frozen["operations"]
        shared, own = (random_graph(frozen, shared=one) for one in (True, False))
        for network in (FLUID, PACKETS):
            label, duration = f"{network} graph-{index:02d}", duration_ps(network, 400)
            together, listed = ran["shared", index, network], ran["listed", index, network]
            step_ps, wanted = frozen["shared_queue_ps"], solve(rows, shared.queue_names, duration)
            r1[label] = together.step_ps == step_ps[network] and together.times == wanted
            b4[label] = listed.times == together.times and listed.step_ps == together.step_ps
            alone, marked = ran["own", index, network], frozen["needs_a_session"][network]
            refused_alone[network] += alone.refusal is not None
            r2[label] = (
                "select flow_session" in alone.refusal and not alone.published
                if marked and alone.refusal
                else not marked and alone.step_ps == frozen["own_queue_ps"][network]
            )
        in_session, marked = ran["session", index, PACKETS], frozen["needs_a_session"][PACKETS]
        alone_ps = frozen["own_queue_ps"][PACKETS]
        ceiling_ps = sum(map(duration_ps(PACKETS, 400), rows))
        label = f"graph-{index:02d} {'marked' if marked else 'unmarked'}"
        latest_ps = ceiling_ps if marked else alone_ps
        r3[label] = not in_session.refusal and alone_ps <= in_session.step_ps <= latest_ps
        later[label] = in_session.step_ps - alone_ps
        packets[label] = in_session.times == solve_packet_by_packet(
            rows, own.queue_names, 400, frozen["completion"]
        )
    r2["counts"] = refused_alone == EXPECTED["random"]["need_a_session"]

    s1, s2 = {}, {}
    for index, row in enumerate(contention):
        in_session, alone = (ran["contention", index, how] for how in ("session", "alone"))
        graph = contention_graph(row)
        exchanges = [one for one, given in enumerate(graph.rows) if given[0] == "x"]
        label = f"{row['bytes']} bytes, {row['second_starts_ps']} ps apart"
        ends = [in_session.times[one][1] for one in exchanges]
        s1[label] = sorted(ends) == [row["first_ends_ps"], row["last_ends_ps"]]
        if row["intervals_overlap"]:
            words = alone.refusal or ""
            s2[label] = "transfer at the same time" in words and not alone.published
        else:
            s2[label] = alone.times == in_session.times
        packets[label] = in_session.times == solve_packet_by_packet(
            graph.rows, graph.queue_names, 400
        )

    inside_ps = {
        name: {arm: ran["inside", name, arm].step_ps for arm in ("off", "upper")}
        for name in inside["cases"]
    }
    n1, n2 = (
        {
            name: inside_ps[name][arm] == case["step_ps"][arm]
            for name, case in inside["cases"].items()
        }
        for arm in ("off", "upper")
    )
    for times_paid, (name, both) in enumerate(inside_ps.items(), start=1):
        paid_ps = times_paid * inside["fixed_cost_ps"]
        n2[f"{name} pays {times_paid}"] = both["upper"] - both["off"] == paid_ps
    return {
        "families": {
            "D1": verdict(d1),
            "D2": verdict(d2),
            "D3": verdict(d3),
            "R1": verdict(r1),
            "R2": verdict(r2, refused=refused_alone),
            "R3": verdict(r3, later_than_alone_ps={name: ps for name, ps in later.items() if ps}),
            "S1": verdict(s1),
            "S2": verdict(s2),
            "N1": verdict(n1, step_ps=inside_ps),
            "N2": verdict(n2),
        },
        "behavioral_relations": {"B4": verdict(b4)},
        "after_the_freeze": {
            "packet-by-packet": verdict(packets),
            "one-level-holds-both": verdict(
                {
                    key: ran["in-levels", key].step_ps == step_ps
                    for key, step_ps in cases[MIXED_LEVEL]["step_ps"].items()
                }
            ),
        },
        "sanity_bounds": bounds_of(ran),
    }


# Refusal controls


FORWARD = "forward or non-monotone dependencies are unsupported"
NVLINK_PROFILE = REPOSITORY / "examples/a100_nvlink_packet_v1/candidate-profile-pre-traf70.json"


def pair_in_one_node(network_cards: int, **options: Any) -> tuple[dict[str, Any], Any]:
    """Two tensor ranks in one node, and the fabric of that node."""

    manifest = declared_manifest(tp=2, dp=1, gpus_per_node=2)
    host = manifest.ranks[0].hostname
    gpus = tuple(
        GpuFabricPlacement(rank, f"gpu{rank}", host, f"pcie{rank}", f"nic{rank % network_cards}")
        for rank in range(2)
    )
    cards = tuple(NicFabricPlacement(f"nic{one}", host, "net", one) for one in range(network_cards))
    fabric = FabricTopologyManifest(
        nodes=[FabricNodePlacement(host, "serving", gpus, cards)], **options
    )
    return {"tp": 2, "placement_manifest": manifest}, fabric


def peer_packets() -> dict[str, Any]:
    """The pair with a packet model of its one link."""

    link = FabricLink("link", "port0", "port1", 200 * 10**9, 1_000)
    ports = tuple(PeerPortPlacement(f"port{rank}", gpu_rank=rank) for rank in range(2))
    routes = tuple(PeerRoute(one, 1 - one, (("link",),)) for one in range(2))
    host = declared_manifest(tp=2, dp=1, gpus_per_node=2).ranks[0].hostname
    peers = PeerFabric("peers", host, ports, (link,), routes, switch_input_buffer_bytes=65_536)
    place, fabric = pair_in_one_node(2, peer_fabrics=(peers,))
    known = load_nvlink_candidate_profile(NVLINK_PROFILE)
    profile = replace(
        known,
        tx=replace(known.tx, links_per_peer=1, per_link_rate_bytes_per_second=25 * 10**9),
        rx=replace(known.rx, credit_return_latency_ps=0),
        switch=NvlinkSwitchConfig(mode=NvlinkSwitchMode.PASS_THROUGH),
    )
    return place | {"peer_packet": PeerPacketConfig(fabric, (("peers", profile),))}


def one_card_for_two_gpus() -> dict[str, Any]:
    place, fabric = pair_in_one_node(1, goal_rank_mapping="unique-nic")
    return place | {"goal_rank_mapping": "unique-nic", "fabric_manifest": fabric}


def changed_projections() -> dict[str, tuple[Graph, Callable[[Any], Any], str]]:
    """A graph, how its projection is changed, and what the check says."""

    fork = Graph(EXPECTED["cases"]["branch-around-a-collective"]["operations"])
    chain = Graph([["c", 0, 5_000, []], ["x", 0, 65_536, [0]]])

    def waits(change: Callable[[list[tuple[int, ...]]], Any]) -> Callable[[Any], Any]:
        def changed(one: Any) -> Any:
            rows = list(one.artifact_predecessors)
            change(rows)
            return replace(one, artifact_predecessors=tuple(rows))

        return changed

    def another_order(one: Any) -> Any:
        first, second, third, *rest = one.artifacts
        # the computation beside the exchange and the exchange change places
        return replace(
            one,
            artifacts=(first, third, second, *rest),
            artifact_predecessors=((), (0,), (0,), (1,), (2, 3)),
        )

    def two_together(one: Any) -> Any:
        first, second, third, fourth, last = one.artifacts
        both = replace(second, operation_ids=(*second.operation_ids, *fourth.operation_ids))
        return replace(one, artifacts=(first, both, third, last))

    direct = "exactly their direct graph predecessors"
    return {
        "missing predecessor": (fork, waits(lambda rows: rows.__setitem__(4, (3,))), direct),
        "additional predecessor": (fork, waits(lambda rows: rows.__setitem__(2, (0, 1))), direct),
        "another order": (fork, another_order, "canonical dependency order"),
        "two operations together": (fork, two_together, "one operation each"),
        "another completion count": (
            fork,
            lambda one: replace(one, completion_artifact_count=3),
            "completion_artifact_count",
        ),
        "exact levels taken apart": (
            chain,
            lambda one: replace(one, artifact_predecessors=((), (0,))),
            "must keep them",
        ),
    }


def step_is_refused(
    words: tuple[str, ...],
    graph: Graph | None = None,
    *,
    kind: type[Exception] = ValueError,
    after_its_files: bool = False,
    network: str = FLUID,
    **options: Any,
) -> bool:
    """The step is refused with these words, and nothing of it is published.

    No file is written either, unless the refusal needs the times of the transfers.
    """

    record = step("prefill")
    with tempfile.TemporaryDirectory() as folder:
        sink = HtsimStepSink(config(Path(folder), network, 400, **options))
        run = partial(sink, record)
        if graph is not None:
            run = partial(sink.consume_graph, record, graph.build())
        return (
            refused(words, run, kind)
            and not (sink.outcomes or sink.locality_outcomes or sink.graph_schedules)
            and any(Path(folder).iterdir()) == after_its_files
        )


def refusals_lane() -> Answer:
    unused = Path("unused")
    crossing = Graph([["x", 0, 65_536, []], ["c", 3, 1_000, []], ["r", 1, 65_536, [1]]])
    rounds = Graph([["r", 0, 65_536, []], ["r", 1, 65_536, []]])
    partly = Graph([["x", 0, 65_536, []], ["c", 0, 5_000, [0]]], [1], local=[[], [0]])
    node = {"tp": 4, "placement_manifest": declared_manifest(tp=4, dp=1, gpus_per_node=4)}
    controls: dict[str, dict[str, bool]] = defaultdict(dict)

    for name, case in EXPECTED["cases"].items():
        graph = Graph(case["operations"], case["completion"])
        controls["R1"][name] = step_is_refused((), graph)
    for index, frozen in enumerate(EXPECTED["random"]["graphs"]):
        graph = random_graph(frozen, shared=True)
        controls["R1"][f"graph-{index:02d}"] = step_is_refused((FORWARD,), graph)

    beside = overlapping(0)
    del beside["artifact_order"]
    controls["R2"]["the shared expert"] = step_is_refused(
        ("cannot overlap", "artifact_order='dependencies'"), **beside
    )

    controls["R3"]["a common port"] = step_is_refused(
        ("'0' and '2' transfer at the same time", "ports of ranks [1]", "flow_session"),
        crossing,
        after_its_files=True,
        **DEPENDENCIES,
    )
    controls["R3"]["a common GPU"] = step_is_refused(
        ("'0' and '1' move bytes inside a node at the same time", "GPUs [1]"),
        rounds,
        **node,
        **DEPENDENCIES,
    )

    unknown = ("artifact_order must be one of",)
    levels = {"artifact_order": "levels"}
    controls["R4"] = {
        "the sink": refused(unknown, partial(config, unused, FLUID, 400, **levels)),
        "the projection": refused(
            unknown, partial(project_execution_graph_goal, crossing.build(), **levels)
        ),
    }

    one_sequence: dict[str, dict[str, Any]] = {
        "peer_packet": peer_packets(),
        "dependency_cross_check": {"dependency_cross_check": "atlahs-goal"},
        "collective_registration": {"collective_registration": "nccl-channel-registration-v1"},
        "emit_packet_breakdown": {"emit_packet_breakdown": True},
        "emit_bottleneck_report": {"emit_bottleneck_report": True},
        "goal_rank_mapping": one_card_for_two_gpus(),
    }
    for name, options in one_sequence.items():
        # it is a valid configuration without the new selection
        config(unused, FLUID, 400, **options)
        controls["R5"][name] = refused(
            (f"does not support {name}", "TRAF-101"),
            partial(config, unused, FLUID, 400, **options, **DEPENDENCIES),
        )
    with tempfile.TemporaryDirectory() as folder:
        engine = HtsimStepSink(config(Path(folder), FLUID, 400, **DEPENDENCIES))
    for name, admit in {
        "deferred engine": engine.validate_deferred_mode,
        "composed engines": partial(engine.validate_independent_composition, None),
    }.items():
        controls["R5"][name] = refused(("TRAF-101",), admit, NotImplementedError)

    for order in ARTIFACT_ORDERS:
        controls["R6"][order] = step_is_refused(
            ("partial participant",), partly, artifact_order=order
        )

    for name, (graph, change, words) in changed_projections().items():
        built = graph.build()
        projection = project_execution_graph_goal(built, **DEPENDENCIES)
        verify_execution_goal_projection(built, projection)
        controls["R7"][name] = refused(
            (words,), partial(verify_execution_goal_projection, built, change(projection))
        )

    for order in ARTIFACT_ORDERS:
        controls["R8"][order] = step_is_refused(
            ("'rnic-cn' cannot execute an ordered step with 4 GOAL artifacts",),
            kind=RuntimeError,
            after_its_files=True,
            network="rnic-cn",
            **one_after_the_other(0),
            artifact_order=order,
        )
    return {"refusal_controls": {name: verdict(checks) for name, checks in controls.items()}}


LANES: dict[str, Callable[[], Answer]] = {
    "layers": layers_lane,
    "graphs": graphs_lane,
    "refusals": refusals_lane,
}


if __name__ == "__main__":
    lane, folder = sys.argv[1], Path(sys.argv[2])
    folder.mkdir(parents=True)
    write_answer(folder, LANES[lane]())
