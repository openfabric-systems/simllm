"""Project the fixed declared Clos into htsim's contiguous leaf endpoint slots.

The topology file describes a regular switch graph; GOAL endpoint numbering
encodes its NIC attachments. The semantic execution graph remains unchanged.
The returned graph and completion rows are read-only identity projections.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from simllm.backends.htsim_rnic import FlowCompletion
from simllm.core import CollectiveWork, ComputeWork, ExecutionGraph
from simllm.core.execution_io import validate_execution_graph
from simllm.placement import FabricTopologyManifest
from simllm.traffic.collective_plan import plan_execution_graph_collectives


@dataclass(frozen=True)
class HtsimClosProjection:
    """A validated topology text plus a bijection of semantic ranks to slots."""

    topology_text: str
    endpoint_by_rank: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.endpoint_by_rank) != 64 or any(
            type(rank) is not int for rank in self.endpoint_by_rank
        ) or set(self.endpoint_by_rank) != set(range(64)):
            raise ValueError("endpoint projection must be a bijection of 64 integer ranks")

    def project_graph(self, graph: ExecutionGraph) -> ExecutionGraph:
        """Map supported compute and collective participants, preserving edges."""
        validate_execution_graph(graph)
        mapping = self.endpoint_by_rank
        operations = []
        for operation in graph.operations:
            if operation.rank >= len(mapping):
                raise ValueError("graph rank is outside the fabric")
            work = operation.work
            if isinstance(work, CollectiveWork):
                if any(rank >= len(mapping) for rank in work.ranks):
                    raise ValueError("collective rank is outside the fabric")
                work = replace(
                    work,
                    ranks=tuple(mapping[rank] for rank in work.ranks),
                    rank_groups=tuple(
                        tuple(mapping[rank] for rank in group) for group in work.rank_groups
                    ),
                    pair_payload_bytes=tuple(sorted(
                        (mapping[source], mapping[destination], size)
                        for source, destination, size in work.pair_payload_bytes
                    )),
                    request_pair_payload_bytes=tuple(sorted(
                        (request, mapping[source], mapping[destination], size)
                        for request, source, destination, size in work.request_pair_payload_bytes
                    )),
                )
            elif not isinstance(work, ComputeWork):
                raise TypeError("Clos projection supports only compute and collective work")
            operations.append(replace(operation, rank=mapping[operation.rank], work=work))
        if mapping == tuple(range(64)):
            return graph
        if graph.collective_plans and graph.collective_plans != (
            plan_execution_graph_collectives(replace(graph, collective_plans=())).collective_plans
        ):
            raise ValueError("endpoint projection requires canonical traffic-owned plans")
        projected = replace(graph, operations=tuple(operations), collective_plans=())
        validate_execution_graph(projected)
        if graph.collective_plans:
            projected = plan_execution_graph_collectives(projected)
        return projected

    def semantic_flow(self, flow: FlowCompletion) -> FlowCompletion:
        """Undo endpoint numbering without altering any backend timing or identity."""
        if any(type(rank) is not int or not 0 <= rank < 64 for rank in (flow.source, flow.destination)):
            raise ValueError("completion endpoint is outside the fabric")
        inverse = {endpoint: rank for rank, endpoint in enumerate(self.endpoint_by_rank)}
        return replace(flow, source=inverse[flow.source], destination=inverse[flow.destination])


def project_declared_clos(fabric: FabricTopologyManifest) -> HtsimClosProjection:
    """Render eight leaves with two, four or eight fully connected spines.

    Unsupported topology or nonuniform timing fails before the backend runs.
    Link timing is read from the manifest, not from the fabric variant name.
    The htsim null-network profile bypasses this switch graph; only a physical
    network profile uses the topology text to time traversed links.
    """
    if not isinstance(fabric, FabricTopologyManifest):
        raise TypeError("fabric must be a FabricTopologyManifest")
    fabric.validate()
    leaves = sorted((switch for switch in fabric.switches if switch.tier == 0),
                    key=lambda switch: switch.switch_id)
    spines = sorted((switch for switch in fabric.switches if switch.tier == 1),
                    key=lambda switch: switch.switch_id)
    spine_count = len(spines)
    if len(leaves) != 8 or spine_count not in (2, 4, 8) or len(fabric.switches) != 8 + spine_count:
        raise ValueError("only an eight-leaf Clos with two, four or eight spines is supported")
    nics = {nic.nic_id: nic for node in fabric.nodes for nic in node.nics}
    ranks = {gpu.global_rank: gpu for node in fabric.nodes for gpu in node.gpus}
    if len(nics) != 64 or set(ranks) != set(range(64)) or len(fabric.links) != 64 + 8 * spine_count:
        raise ValueError("the fixed Clos requires 64 affine endpoints and 64+8S links")
    ports = {port.port_id: switch.switch_id for switch in fabric.switches for port in switch.ports}
    leaf_ids = {switch.switch_id for switch in leaves}
    spine_ids = {switch.switch_id for switch in spines}
    spine_pairs = set()
    endpoint_links = 0
    endpoint_timing = set()
    uplink_timing = set()
    for link in fabric.links:
        timing = (link.link_rate_bps, link.propagation_delay_ps)
        if link.endpoint_a in nics or link.endpoint_b in nics:
            endpoint_links += 1
            endpoint_timing.add(timing)
            continue
        uplink_timing.add(timing)
        pair = (ports[link.endpoint_a], ports[link.endpoint_b])
        if pair[0] in spine_ids:
            pair = pair[::-1]
        if pair[0] not in leaf_ids or pair[1] not in spine_ids or pair in spine_pairs:
            raise ValueError("fabric links must connect each leaf to each spine exactly once")
        spine_pairs.add(pair)
    if endpoint_links != 64 or len(spine_pairs) != 8 * spine_count:
        raise ValueError("fixed Clos endpoint or spine wiring is incomplete")
    if len(endpoint_timing) != 1 or len(uplink_timing) != 1:
        raise ValueError("Clos renderer requires uniform endpoint and uniform uplink timing")
    rate, delay = next(iter(endpoint_timing))
    uplink_rate, uplink_delay = next(iter(uplink_timing))
    latency = fabric.switch_latency_ps
    if (latency is None or any(value % 1_000_000_000 for value in (rate, uplink_rate))
            or any(value % 1000 for value in (delay, uplink_delay, latency))):
        raise ValueError("htsim topology needs whole Gbit/s and nanosecond timing")
    slots_by_nic = {}
    for leaf_index, leaf in enumerate(leaves):
        attached = sorted((nic for nic in nics.values() if nic.switch_id == leaf.switch_id),
                          key=lambda nic: nic.switch_port_id)
        if len(attached) != 8:
            raise ValueError("each leaf must have exactly eight NIC endpoints")
        for port_index, nic in enumerate(attached):
            slots_by_nic[nic.nic_id] = 8 * leaf_index + port_index
    if len(slots_by_nic) != 64:
        raise ValueError("all NIC endpoints must attach directly to leaves")
    endpoints = tuple(slots_by_nic[ranks[rank].nic_id] for rank in range(64))
    # htsim's Oversubscribed declares port geometry. The capacity ratio is
    # separately 8*endpoint_rate/(S*uplink_rate), including unequal rates.
    # Omitting the line at S=8 preserves the accepted reference text exactly.
    oversubscription = f"Oversubscribed {8 // spine_count}\n" if spine_count < 8 else ""
    text = (
        "Nodes 64\nTiers 2\nPodsize 64\n\n"
        f"Tier 0\nDownlink_speed_Gbps {rate // 1_000_000_000}\n"
        f"Radix_Down 8\nRadix_Up {spine_count}\n{oversubscription}"
        f"Downlink_Latency_ns {delay // 1000}\n"
        f"Switch_Latency_ns {latency // 1000}\n\n"
        f"Tier 1\nDownlink_speed_Gbps {uplink_rate // 1_000_000_000}\n"
        f"Radix_Down 8\nDownlink_Latency_ns {uplink_delay // 1000}\n"
        f"Switch_Latency_ns {latency // 1000}\n"
    )
    return HtsimClosProjection(text, endpoints)


@dataclass(frozen=True)
class DisaggregatedClosProjection:
    """Two-tier Clos projection for a role-aware disaggregated fabric manifest."""

    topology_text: str
    endpoint_by_rank: tuple[int, ...]
    leaf_count: int
    spine_count: int
    endpoint_rate_bps: int
    uplink_rate_bps: int
    endpoint_delay_ps: int
    uplink_delay_ps: int
    switch_latency_ps: int

    def __post_init__(self) -> None:
        rank_count = self.leaf_count * 8
        if (
            type(self.leaf_count) is not int
            or self.leaf_count < 2
            or type(self.spine_count) is not int
            or self.spine_count not in (2, 4, 8)
        ):
            raise ValueError(
                "disaggregated Clos requires at least two leaves and two, four or eight spines"
            )
        if (
            len(self.endpoint_by_rank) != rank_count
            or any(type(rank) is not int for rank in self.endpoint_by_rank)
            or set(self.endpoint_by_rank) != set(range(rank_count))
        ):
            raise ValueError(
                "disaggregated endpoint projection must be a dense bijection of leaf endpoints"
            )

    def required_ring_wire_capacity_bytes(
        self, max_wire_packet_bytes: int = 4_160
    ) -> int:
        """Minimum rnic-cn Ring-CAM wire capacity required by the Clos BDP check."""
        if type(max_wire_packet_bytes) is not int or max_wire_packet_bytes <= 0:
            raise ValueError("max_wire_packet_bytes must be a positive integer")
        node_count = len(self.endpoint_by_rank)
        q_final = (node_count - 1) * max_wire_packet_bytes
        q_mid = (
            (node_count + self.spine_count - 1) // self.spine_count
        ) * max_wire_packet_bytes
        return q_final + q_mid + max_wire_packet_bytes

    def subcritical_voq_burst_delay_ps(
        self,
        *,
        max_wire_packet_bytes: int = 4_160,
        control_wire_bytes: int = 64,
    ) -> int:
        """Transient eight-rail 1:1 node-handoff VoQ burst delay bound in picoseconds."""
        if (
            isinstance(max_wire_packet_bytes, bool)
            or type(max_wire_packet_bytes) is not int
            or max_wire_packet_bytes <= 0
        ):
            raise ValueError("max_wire_packet_bytes must be a positive integer")
        if (
            isinstance(control_wire_bytes, bool)
            or type(control_wire_bytes) is not int
            or control_wire_bytes <= 0
        ):
            raise ValueError("control_wire_bytes must be a positive integer")
        oversubscription = 8 // self.spine_count
        burst_wire_bytes = (
            10 * oversubscription * max_wire_packet_bytes + 8 * control_wire_bytes
        )
        return (burst_wire_bytes * 8 * 10**12) // self.uplink_rate_bps


def project_disaggregated_clos(
    fabric: FabricTopologyManifest,
    *,
    linkspeed_bps: int | None = None,
) -> DisaggregatedClosProjection:
    """Project an L-leaf, eight-endpoints-per-leaf disaggregated Clos to htsim text."""
    if not isinstance(fabric, FabricTopologyManifest):
        raise TypeError("fabric must be a FabricTopologyManifest")
    fabric.validate()
    if not fabric.physical_rendering_enabled:
        raise ValueError("disaggregated Clos projection requires enabled physical rendering")
    if fabric.goal_rank_mapping != "gpu-rank":
        raise ValueError("disaggregated Clos projection requires gpu-rank GOAL mapping")
    leaves = sorted(
        (switch for switch in fabric.switches if switch.tier == 0),
        key=lambda switch: switch.switch_id,
    )
    spines = sorted(
        (switch for switch in fabric.switches if switch.tier == 1),
        key=lambda switch: switch.switch_id,
    )
    leaf_count = len(leaves)
    spine_count = len(spines)
    if (
        leaf_count < 2
        or spine_count not in (2, 4, 8)
        or len(fabric.switches) != leaf_count + spine_count
    ):
        raise ValueError(
            "disaggregated Clos requires at least two leaves and two, four or eight spines"
        )
    rank_count = leaf_count * 8
    nics = {nic.nic_id: nic for node in fabric.nodes for nic in node.nics}
    ranks = {gpu.global_rank: gpu for node in fabric.nodes for gpu in node.gpus}
    if (
        len(nics) != rank_count
        or set(ranks) != set(range(rank_count))
        or len(fabric.links) != rank_count + leaf_count * spine_count
    ):
        raise ValueError(
            "disaggregated Clos requires 8L affine endpoints and 8L + L*S links"
        )
    ports = {
        port.port_id: switch.switch_id
        for switch in fabric.switches
        for port in switch.ports
    }
    leaf_ids = {switch.switch_id for switch in leaves}
    spine_ids = {switch.switch_id for switch in spines}
    spine_pairs = set()
    endpoint_links = 0
    endpoint_timing = set()
    uplink_timing = set()
    for link in fabric.links:
        timing = (link.link_rate_bps, link.propagation_delay_ps)
        if link.endpoint_a in nics or link.endpoint_b in nics:
            endpoint_links += 1
            endpoint_timing.add(timing)
            continue
        uplink_timing.add(timing)
        pair = (ports[link.endpoint_a], ports[link.endpoint_b])
        if pair[0] in spine_ids:
            pair = pair[::-1]
        if pair[0] not in leaf_ids or pair[1] not in spine_ids or pair in spine_pairs:
            raise ValueError(
                "fabric links must connect each leaf to each spine exactly once"
            )
        spine_pairs.add(pair)
    if endpoint_links != rank_count or len(spine_pairs) != leaf_count * spine_count:
        raise ValueError("disaggregated Clos endpoint or spine wiring is incomplete")
    if len(endpoint_timing) != 1 or len(uplink_timing) != 1:
        raise ValueError(
            "disaggregated Clos requires uniform endpoint and uniform uplink timing"
        )
    rate, delay = next(iter(endpoint_timing))
    uplink_rate, uplink_delay = next(iter(uplink_timing))
    if linkspeed_bps is not None:
        if type(linkspeed_bps) is not int or linkspeed_bps <= 0:
            raise ValueError("linkspeed_bps override must be a positive integer")
        if rate != uplink_rate:
            raise ValueError(
                "linkspeed_bps override requires symmetric manifest endpoint and uplink rates"
            )
        rate = uplink_rate = linkspeed_bps
    latency = fabric.switch_latency_ps
    if (
        latency is None
        or any(value % 1_000_000_000 for value in (rate, uplink_rate))
        or any(value % 1_000 for value in (delay, uplink_delay, latency))
    ):
        raise ValueError("htsim topology needs whole Gbit/s and nanosecond timing")
    slots_by_nic = {}
    for leaf_index, leaf in enumerate(leaves):
        attached = sorted(
            (nic for nic in nics.values() if nic.switch_id == leaf.switch_id),
            key=lambda nic: nic.switch_port_id,
        )
        if len(attached) != 8:
            raise ValueError("each leaf must have exactly eight NIC endpoints")
        for port_index, nic in enumerate(attached):
            slots_by_nic[nic.nic_id] = 8 * leaf_index + port_index
    if len(slots_by_nic) != rank_count:
        raise ValueError("all NIC endpoints must attach directly to leaves")
    endpoints = tuple(slots_by_nic[ranks[rank].nic_id] for rank in range(rank_count))
    oversubscription = f"Oversubscribed {8 // spine_count}\n" if spine_count < 8 else ""
    text = (
        f"Nodes {rank_count}\nTiers 2\nPodsize {rank_count}\n\n"
        f"Tier 0\nDownlink_speed_Gbps {rate // 1_000_000_000}\n"
        f"Radix_Down 8\nRadix_Up {spine_count}\n{oversubscription}"
        f"Downlink_Latency_ns {delay // 1_000}\n"
        f"Switch_Latency_ns {latency // 1_000}\n\n"
        f"Tier 1\nDownlink_speed_Gbps {uplink_rate // 1_000_000_000}\n"
        f"Radix_Down {leaf_count}\nDownlink_Latency_ns {uplink_delay // 1_000}\n"
        f"Switch_Latency_ns {latency // 1_000}\n"
    )
    return DisaggregatedClosProjection(
        topology_text=text,
        endpoint_by_rank=endpoints,
        leaf_count=leaf_count,
        spine_count=spine_count,
        endpoint_rate_bps=rate,
        uplink_rate_bps=uplink_rate,
        endpoint_delay_ps=delay,
        uplink_delay_ps=uplink_delay,
        switch_latency_ps=latency,
    )


@dataclass(frozen=True)
class GeneralClosProjection:
    """Two-tier Clos projection supporting non-64 endpoint counts and ``unique-nic``."""

    topology_text: str
    endpoint_by_goal_rank: tuple[int, ...]
    endpoint_count: int
    leaf_count: int
    endpoints_per_leaf: int
    spine_count: int
    goal_rank_mapping: str
    endpoint_rate_bps: int
    uplink_rate_bps: int
    endpoint_delay_ps: int
    uplink_delay_ps: int
    switch_latency_ps: int

    def __post_init__(self) -> None:
        if (
            type(self.leaf_count) is not int
            or self.leaf_count < 1
            or type(self.endpoints_per_leaf) is not int
            or self.endpoints_per_leaf < 1
            or type(self.spine_count) is not int
            or self.spine_count < 1
        ):
            raise ValueError(
                "general Clos projection requires positive leaf, radix, and spine counts"
            )
        if self.endpoint_count != self.leaf_count * self.endpoints_per_leaf:
            raise ValueError("endpoint_count disagrees with leaf_count * endpoints_per_leaf")
        if self.goal_rank_mapping not in ("gpu-rank", "unique-nic"):
            raise ValueError("goal_rank_mapping must be 'gpu-rank' or 'unique-nic'")
        if (
            len(self.endpoint_by_goal_rank) != self.endpoint_count
            or any(type(slot) is not int for slot in self.endpoint_by_goal_rank)
            or set(self.endpoint_by_goal_rank) != set(range(self.endpoint_count))
        ):
            raise ValueError(
                "endpoint_by_goal_rank must be a dense bijection of Clos leaf endpoints"
            )


def project_physical_clos(
    fabric: FabricTopologyManifest,
    *,
    linkspeed_bps: int | None = None,
) -> GeneralClosProjection:
    """Project a regular two-tier physical Clos manifest to ``htsim`` ``-topo`` text.

    Accepts non-64 endpoint counts (``L >= 1`` leaves, uniform ``R >= 1`` NICs per
    leaf, ``S >= 1`` fully connected spines) under both ``gpu-rank`` and
    ``unique-nic`` GOAL mappings. Disabled physical rendering, asymmetric leaf
    radices, incomplete spine wiring, and non-divisible oversubscription fail
    closed before any backend runs.
    """

    if not isinstance(fabric, FabricTopologyManifest):
        raise TypeError("fabric must be a FabricTopologyManifest")
    fabric.validate()
    if not fabric.physical_rendering_enabled:
        raise ValueError("physical Clos projection requires enabled physical rendering")

    leaves = sorted(
        (switch for switch in fabric.switches if switch.tier == 0),
        key=lambda switch: switch.switch_id,
    )
    spines = sorted(
        (switch for switch in fabric.switches if switch.tier == 1),
        key=lambda switch: switch.switch_id,
    )
    leaf_count = len(leaves)
    spine_count = len(spines)
    if (
        leaf_count < 1
        or spine_count < 1
        or len(fabric.switches) != leaf_count + spine_count
    ):
        raise ValueError(
            "physical Clos projection requires at least one leaf and one spine switch"
        )

    nics = {nic.nic_id: nic for node in fabric.nodes for nic in node.nics}
    endpoint_count = len(nics)
    if endpoint_count < 2 or endpoint_count % leaf_count != 0:
        raise ValueError(
            "physical Clos projection requires at least two NICs divided evenly across leaves"
        )
    endpoints_per_leaf = endpoint_count // leaf_count
    if spine_count < endpoints_per_leaf and endpoints_per_leaf % spine_count != 0:
        raise ValueError(
            "oversubscribed Clos requires spine_count to divide endpoints_per_leaf"
        )
    if spine_count > endpoints_per_leaf:
        raise ValueError(
            "Clos spine_count cannot exceed endpoints_per_leaf in FatTreeCfg"
        )
    if len(fabric.links) != endpoint_count + leaf_count * spine_count:
        raise ValueError(
            "physical Clos requires E endpoint links and L*S leaf-to-spine links"
        )

    ports = {
        port.port_id: switch.switch_id
        for switch in fabric.switches
        for port in switch.ports
    }
    leaf_ids = {switch.switch_id for switch in leaves}
    spine_ids = {switch.switch_id for switch in spines}
    spine_pairs = set()
    endpoint_links = 0
    endpoint_timing = set()
    uplink_timing = set()
    for link in fabric.links:
        timing = (link.link_rate_bps, link.propagation_delay_ps)
        if link.endpoint_a in nics or link.endpoint_b in nics:
            endpoint_links += 1
            endpoint_timing.add(timing)
            continue
        uplink_timing.add(timing)
        pair = (ports[link.endpoint_a], ports[link.endpoint_b])
        if pair[0] in spine_ids:
            pair = pair[::-1]
        if pair[0] not in leaf_ids or pair[1] not in spine_ids or pair in spine_pairs:
            raise ValueError(
                "fabric links must connect each leaf to each spine exactly once"
            )
        spine_pairs.add(pair)
    if endpoint_links != endpoint_count or len(spine_pairs) != leaf_count * spine_count:
        raise ValueError("physical Clos endpoint or spine wiring is incomplete")
    if len(endpoint_timing) != 1 or len(uplink_timing) != 1:
        raise ValueError(
            "physical Clos requires uniform endpoint and uniform uplink timing"
        )
    rate, delay = next(iter(endpoint_timing))
    uplink_rate, uplink_delay = next(iter(uplink_timing))
    if linkspeed_bps is not None:
        if isinstance(linkspeed_bps, bool) or type(linkspeed_bps) is not int or linkspeed_bps <= 0:
            raise ValueError("linkspeed_bps override must be a positive integer")
        if rate != uplink_rate:
            raise ValueError(
                "linkspeed_bps override requires symmetric manifest endpoint and uplink rates"
            )
        rate = uplink_rate = linkspeed_bps
    latency = fabric.switch_latency_ps
    if (
        latency is None
        or any(value % 1_000_000_000 for value in (rate, uplink_rate))
        or any(value % 1_000 for value in (delay, uplink_delay, latency))
    ):
        raise ValueError("htsim topology needs whole Gbit/s and nanosecond timing")

    slots_by_nic: dict[str, int] = {}
    for leaf_index, leaf in enumerate(leaves):
        attached = sorted(
            (nic for nic in nics.values() if nic.switch_id == leaf.switch_id),
            key=lambda nic: nic.switch_port_id or "",
        )
        if len(attached) != endpoints_per_leaf:
            raise ValueError(
                f"each leaf must attach {endpoints_per_leaf} NICs; "
                f"{leaf.switch_id} attaches {len(attached)}"
            )
        for port_index, nic in enumerate(attached):
            slots_by_nic[nic.nic_id] = leaf_index * endpoints_per_leaf + port_index
    if len(slots_by_nic) != endpoint_count:
        raise ValueError("all NIC endpoints must attach directly to leaves")

    if fabric.goal_rank_mapping == "gpu-rank":
        ranks = {gpu.global_rank: gpu for node in fabric.nodes for gpu in node.gpus}
        if len(ranks) != endpoint_count or set(ranks) != set(range(endpoint_count)):
            raise ValueError(
                "gpu-rank Clos projection requires dense global ranks matching NIC count"
            )
        endpoint_by_goal_rank = tuple(
            slots_by_nic[ranks[rank].nic_id] for rank in range(endpoint_count)
        )
    else:
        if any(not node.gpus for node in fabric.nodes):
            raise ValueError("unique-nic Clos projection requires GPUs on every fabric node")
        ordered_nodes = sorted(
            fabric.nodes,
            key=lambda node: min(gpu.global_rank for gpu in node.gpus),
        )
        ordered_nics = [nic for node in ordered_nodes for nic in node.nics]
        endpoint_by_goal_rank = tuple(
            slots_by_nic[nic.nic_id] for nic in ordered_nics
        )

    oversubscription = (
        f"Oversubscribed {endpoints_per_leaf // spine_count}\n"
        if spine_count < endpoints_per_leaf
        else ""
    )
    text = (
        f"Nodes {endpoint_count}\nTiers 2\nPodsize {endpoint_count}\n\n"
        f"Tier 0\nDownlink_speed_Gbps {rate // 1_000_000_000}\n"
        f"Radix_Down {endpoints_per_leaf}\nRadix_Up {spine_count}\n{oversubscription}"
        f"Downlink_Latency_ns {delay // 1_000}\n"
        f"Switch_Latency_ns {latency // 1_000}\n\n"
        f"Tier 1\nDownlink_speed_Gbps {uplink_rate // 1_000_000_000}\n"
        f"Radix_Down {leaf_count}\nDownlink_Latency_ns {uplink_delay // 1_000}\n"
        f"Switch_Latency_ns {latency // 1_000}\n"
    )
    return GeneralClosProjection(
        topology_text=text,
        endpoint_by_goal_rank=endpoint_by_goal_rank,
        endpoint_count=endpoint_count,
        leaf_count=leaf_count,
        endpoints_per_leaf=endpoints_per_leaf,
        spine_count=spine_count,
        goal_rank_mapping=fabric.goal_rank_mapping,
        endpoint_rate_bps=rate,
        uplink_rate_bps=uplink_rate,
        endpoint_delay_ps=delay,
        uplink_delay_ps=uplink_delay,
        switch_latency_ps=latency,
    )
