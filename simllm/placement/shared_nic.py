"""Declared shared-NIC fabric inventory for ``unique-nic`` GOAL-rank mapping.

Several GPUs behind one network interface controller (NIC) share one fabric
endpoint. The builder gives every node of a declared placement
``gpus_per_node // gpus_per_nic`` NICs, named ``"<host>:nic-<j>"``, and pins
the GPU at ``local_rank`` ``l`` to NIC ``l // gpus_per_nic``. Fabric order,
i.e. node order by lowest global rank and then NIC index, is the GOAL rank
order :class:`simllm.placement.RankMapper` assigns under ``unique-nic``.

No switch graph is rendered, so the inventory runs on the null-network
profiles. One NIC per GPU reproduces the identity mapping, which keeps every
GOAL artifact byte identical to ``gpu-rank``.
"""

from __future__ import annotations

from simllm.placement.manifest import (
    FabricLink,
    FabricNodePlacement,
    FabricSwitchPlacement,
    FabricSwitchPort,
    FabricTopologyManifest,
    GpuFabricPlacement,
    NicFabricPlacement,
    PlacementManifest,
    RankPlacement,
)
from simllm.placement.mapper import RankMapper

SHARED_NIC_CLOS_TOPOLOGY_NAME = "simllm-shared-nic-clos-declared-v1"


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _nonnegative_int(name: str, value: object) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def declared_shared_nic_fabric(
    placement: PlacementManifest,
    *,
    gpus_per_nic: int,
    render_physical_topology: bool = False,
    endpoints_per_leaf: int | None = None,
    spine_count: int | None = None,
    link_rate_bps: int = 400_000_000_000,
    uplink_rate_bps: int | None = None,
    link_propagation_delay_ps: int = 1_000_000,
    switch_latency_ps: int = 0,
) -> FabricTopologyManifest:
    """Attach ``gpus_per_nic`` GPUs of every declared node to each of its NICs.

    Every node must declare dense local ranks from zero, and ``gpus_per_nic``
    must divide each node's width. A NIC's ``affine_gpu_rank`` names the
    lowest global rank it serves; the GPU records carry the full affinity.
    The returned manifest declares ``goal_rank_mapping="unique-nic"`` and has
    already been checked against ``placement`` by the mapper.

    When ``render_physical_topology=True``, the declared NICs are additionally
    wired into a regular two-tier Clos switch-and-link graph so physical
    ``-topo`` profiles can execute ``unique-nic`` runs directly.
    """

    if not isinstance(placement, PlacementManifest):
        raise TypeError("placement must be a PlacementManifest")
    if placement.source != "declared":
        raise ValueError("a declared shared-NIC fabric requires a declared placement")
    _positive_int("gpus_per_nic", gpus_per_nic)
    if type(render_physical_topology) is not bool:
        raise TypeError("render_physical_topology must be a boolean")
    if not render_physical_topology and any(
        opt is not None for opt in (endpoints_per_leaf, spine_count, uplink_rate_bps)
    ):
        raise ValueError(
            "endpoints_per_leaf, spine_count, and uplink_rate_bps require "
            "render_physical_topology=True"
        )

    ranks_by_host: dict[str, list[RankPlacement]] = {}
    for rank in sorted(placement.ranks, key=lambda item: item.global_rank):
        ranks_by_host.setdefault(rank.hostname, []).append(rank)
    if not ranks_by_host:
        raise ValueError("placement must contain at least one rank")

    nodes: list[FabricNodePlacement] = []
    for host, host_ranks in ranks_by_host.items():
        ranks = sorted(host_ranks, key=lambda item: item.local_rank)
        width = len(ranks)
        if [rank.local_rank for rank in ranks] != list(range(width)):
            raise ValueError(f"node {host!r} must declare dense local ranks from zero")
        if width % gpus_per_nic:
            raise ValueError(
                f"gpus_per_nic={gpus_per_nic} does not divide the width {width} "
                f"of node {host!r}"
            )
        roles = {rank.pool_role for rank in ranks}
        if len(roles) != 1:
            raise ValueError(f"node {host!r} mixes serving pool roles")
        role = roles.pop()
        nic_ids = tuple(f"{host}:nic-{index}" for index in range(width // gpus_per_nic))
        gpus = tuple(
            GpuFabricPlacement(
                global_rank=rank.global_rank,
                gpu_id=rank.gpu_uuid or f"sim-gpu-{rank.global_rank:04d}",
                node_id=host,
                pcie_location=f"{host}/pcie-{rank.local_rank}",
                nic_id=nic_ids[rank.local_rank // gpus_per_nic],
            )
            for rank in ranks
        )
        nics = tuple(
            NicFabricPlacement(
                nic_id=nic_id,
                node_id=host,
                fabric_location=f"{host}/nic-{index}",
                affine_gpu_rank=ranks[index * gpus_per_nic].global_rank,
            )
            for index, nic_id in enumerate(nic_ids)
        )
        nodes.append(
            FabricNodePlacement(
                node_id=host,
                pool_role=role if role is not None else "declared",
                gpus=gpus,
                nics=nics,
            )
        )

    if not render_physical_topology:
        fabric = FabricTopologyManifest(nodes=nodes, goal_rank_mapping="unique-nic")
        fabric.validate()
        RankMapper(placement, mode="unique-nic", fabric=fabric)
        return fabric

    _positive_int("link_rate_bps", link_rate_bps)
    resolved_uplink_rate = (
        link_rate_bps
        if uplink_rate_bps is None
        else _positive_int("uplink_rate_bps", uplink_rate_bps)
    )
    _positive_int("link_propagation_delay_ps", link_propagation_delay_ps)
    _nonnegative_int("switch_latency_ps", switch_latency_ps)

    all_nics = [nic for node in nodes for nic in node.nics]
    total_nics = len(all_nics)
    if endpoints_per_leaf is None:
        widths = {len(node.nics) for node in nodes}
        if len(widths) != 1:
            raise ValueError(
                "nodes have asymmetric NIC counts; specify endpoints_per_leaf explicitly"
            )
        resolved_epl = next(iter(widths))
    else:
        resolved_epl = _positive_int("endpoints_per_leaf", endpoints_per_leaf)
        if total_nics % resolved_epl != 0:
            raise ValueError(
                f"endpoints_per_leaf={resolved_epl} does not divide total NIC count {total_nics}"
            )
    leaf_count = total_nics // resolved_epl
    resolved_spines = (
        resolved_epl
        if spine_count is None
        else _positive_int("spine_count", spine_count)
    )

    switches: list[FabricSwitchPlacement] = []
    links: list[FabricLink] = []
    nic_binding: dict[str, tuple[str, str, str]] = {}

    for leaf_index in range(leaf_count):
        leaf_id = f"leaf-{leaf_index:03d}"
        ports: list[FabricSwitchPort] = []
        base = leaf_index * resolved_epl
        for local_index in range(resolved_epl):
            global_nic_index = base + local_index
            nic = all_nics[global_nic_index]
            port_id = f"{leaf_id}/endpoint-{local_index:02d}"
            link_id = f"endpoint-link-{global_nic_index:04d}"
            ports.append(FabricSwitchPort(port_id=port_id, switch_id=leaf_id))
            nic_binding[nic.nic_id] = (leaf_id, port_id, link_id)
            links.append(
                FabricLink(
                    link_id=link_id,
                    endpoint_a=nic.nic_id,
                    endpoint_b=port_id,
                    link_rate_bps=link_rate_bps,
                    propagation_delay_ps=link_propagation_delay_ps,
                )
            )
        for spine_index in range(resolved_spines):
            ports.append(
                FabricSwitchPort(
                    port_id=f"{leaf_id}/spine-{spine_index:03d}",
                    switch_id=leaf_id,
                )
            )
        switches.append(
            FabricSwitchPlacement(switch_id=leaf_id, tier=0, ports=tuple(ports))
        )

    for spine_index in range(resolved_spines):
        spine_id = f"spine-{spine_index:03d}"
        spine_ports = tuple(
            FabricSwitchPort(
                port_id=f"{spine_id}/leaf-{leaf_index:03d}",
                switch_id=spine_id,
            )
            for leaf_index in range(leaf_count)
        )
        switches.append(
            FabricSwitchPlacement(switch_id=spine_id, tier=1, ports=spine_ports)
        )
        for leaf_index in range(leaf_count):
            links.append(
                FabricLink(
                    link_id=f"fabric-link-leaf-{leaf_index:03d}-spine-{spine_index:03d}",
                    endpoint_a=f"leaf-{leaf_index:03d}/spine-{spine_index:03d}",
                    endpoint_b=f"{spine_id}/leaf-{leaf_index:03d}",
                    link_rate_bps=resolved_uplink_rate,
                    propagation_delay_ps=link_propagation_delay_ps,
                )
            )

    wired_nodes = [
        FabricNodePlacement(
            node_id=node.node_id,
            pool_role=node.pool_role,
            gpus=node.gpus,
            nics=tuple(
                NicFabricPlacement(
                    nic_id=nic.nic_id,
                    node_id=nic.node_id,
                    fabric_location=nic_binding[nic.nic_id][1],
                    affine_gpu_rank=nic.affine_gpu_rank,
                    switch_id=nic_binding[nic.nic_id][0],
                    switch_port_id=nic_binding[nic.nic_id][1],
                    link_id=nic_binding[nic.nic_id][2],
                )
                for nic in node.nics
            ),
        )
        for node in nodes
    ]
    fabric = FabricTopologyManifest(
        nodes=wired_nodes,
        goal_rank_mapping="unique-nic",
        physical_rendering_enabled=True,
        topology_name=SHARED_NIC_CLOS_TOPOLOGY_NAME,
        evidence_class="declared",
        switch_latency_ps=switch_latency_ps,
        switches=tuple(switches),
        links=tuple(links),
    )
    fabric.validate()
    RankMapper(placement, mode="unique-nic", fabric=fabric)
    return fabric


__all__ = ["declared_shared_nic_fabric"]
