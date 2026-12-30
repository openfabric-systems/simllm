"""Structural host packing and placement/fabric rendering for deployment candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from simllm.placement.disaggregated import (
    DECLARED_CLOS_ENDPOINTS_PER_LEAF,
    DECLARED_CLOS_EVIDENCE_CLASS,
    DECLARED_CLOS_LINK_PROPAGATION_DELAY_PS,
    DECLARED_CLOS_LINK_RATE_BPS,
    DECLARED_CLOS_SPINE_SWITCHES,
    DECLARED_CLOS_SWITCH_LATENCY_PS,
    DECLARED_CLOS_TOPOLOGY_NAME,
    DisaggregatedDeploymentManifests,
)
from simllm.placement.manifest import (
    FabricLink,
    FabricNodePlacement,
    FabricSwitchPlacement,
    FabricSwitchPort,
    FabricTopologyManifest,
    GpuFabricPlacement,
    GroupMembership,
    NicFabricPlacement,
    PlacementManifest,
    RankPlacement,
)
from simllm.placement.mapper import RankMapper

if TYPE_CHECKING:
    from simllm.deploy.candidate import DeploymentCandidate, PoolSpec

STRUCTURAL_PLACEMENT_INFEASIBLE = "structural-placement-infeasible"


class StructuralPlacementError(ValueError):
    """Raised when a candidate pool cannot pack cleanly onto physical hosts."""


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise TypeError(f"{name}: expected an integer")
    if value < 1:
        raise ValueError(f"{name}: must be at least 1")
    return value


def _require_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name}: expected a boolean")
    return value


@dataclass(frozen=True, slots=True)
class PoolHostPacking:
    """Physical host-packing geometry for one declared role pool."""

    role: str
    engines: int
    gpus_per_engine: int
    gpus_per_node: int
    engines_per_node: int | None
    nodes_per_engine: int
    pool_gpus: int
    pool_nodes: int
    tail_node_gpus: int
    effective_dp_per_engine: int
    ep_group_width: int


@dataclass(frozen=True, slots=True)
class RenderedHostPacking:
    """Complete role-isolated physical host packing for one deployment candidate."""

    candidate_key: str
    candidate_id: str
    gpus_per_node: int
    total_gpus: int
    total_nodes: int
    pools: tuple[PoolHostPacking, ...]

    @property
    def nodes_by_role(self) -> dict[str, int]:
        return {pool.role: pool.pool_nodes for pool in self.pools}


@dataclass(frozen=True, slots=True)
class RenderedCandidateManifests:
    """Validated placement and fabric manifests joined to a candidate by SHA-256 key."""

    candidate_key: str
    candidate_id: str
    host_packing: RenderedHostPacking
    placement: PlacementManifest
    fabric: FabricTopologyManifest


def _resolve_pool_packing(pool: PoolSpec, gpus_per_node: int) -> PoolHostPacking:
    width = pool.gpus_per_engine
    tp = pool.tensor_parallel
    pp = pool.pipeline_parallel
    dp = pool.data_parallel
    ep = pool.expert_parallel

    stage_tp_pp = tp * pp
    if width % stage_tp_pp != 0:
        raise StructuralPlacementError(
            f"pool {pool.role!r}: gpus_per_engine ({width}) is not divisible by "
            f"tensor_parallel * pipeline_parallel ({tp} * {pp} = {stage_tp_pp})"
        )
    effective_dp = width // stage_tp_pp
    if width == stage_tp_pp * dp:
        stage_width = tp * dp
        if stage_width % ep != 0:
            raise StructuralPlacementError(
                f"pool {pool.role!r}: expert_parallel ({ep}) does not divide "
                f"stage width tensor_parallel * data_parallel ({stage_width})"
            )
        ep_group_width = ep
    elif dp == 1 and width == stage_tp_pp * ep:
        ep_group_width = tp * ep
    else:
        raise StructuralPlacementError(
            f"pool {pool.role!r}: parallel widths (tp={tp}, pp={pp}, dp={dp}, ep={ep}) "
            f"do not cover gpus_per_engine ({width})"
        )

    pool_gpus = pool.engines * width
    if width <= gpus_per_node:
        if gpus_per_node % width != 0:
            raise StructuralPlacementError(
                f"pool {pool.role!r}: sub-node gpus_per_engine ({width}) does not "
                f"evenly partition gpus_per_node ({gpus_per_node})"
            )
        engines_per_node = gpus_per_node // width
        nodes_per_engine = 1
        pool_nodes = (pool.engines + engines_per_node - 1) // engines_per_node
        rem_engines = pool.engines % engines_per_node
        tail_node_gpus = (
            gpus_per_node if rem_engines == 0 else rem_engines * width
        )
        return PoolHostPacking(
            role=pool.role,
            engines=pool.engines,
            gpus_per_engine=width,
            gpus_per_node=gpus_per_node,
            engines_per_node=engines_per_node,
            nodes_per_engine=nodes_per_engine,
            pool_gpus=pool_gpus,
            pool_nodes=pool_nodes,
            tail_node_gpus=tail_node_gpus,
            effective_dp_per_engine=effective_dp,
            ep_group_width=ep_group_width,
        )

    if width % gpus_per_node != 0:
        raise StructuralPlacementError(
            f"pool {pool.role!r}: multi-node gpus_per_engine ({width}) is not an "
            f"integral multiple of gpus_per_node ({gpus_per_node})"
        )
    nodes_per_engine = width // gpus_per_node
    pool_nodes = pool.engines * nodes_per_engine
    return PoolHostPacking(
        role=pool.role,
        engines=pool.engines,
        gpus_per_engine=width,
        gpus_per_node=gpus_per_node,
        engines_per_node=None,
        nodes_per_engine=nodes_per_engine,
        pool_gpus=pool_gpus,
        pool_nodes=pool_nodes,
        tail_node_gpus=gpus_per_node,
        effective_dp_per_engine=effective_dp,
        ep_group_width=ep_group_width,
    )


def render_host_packing(
    candidate: DeploymentCandidate,
    *,
    gpus_per_node: int = DECLARED_CLOS_ENDPOINTS_PER_LEAF,
) -> RenderedHostPacking:
    """Compute role-isolated physical host packing for one candidate or raise."""

    from simllm.deploy.candidate import DeploymentCandidate as _CandidateCls
    from simllm.deploy.candidate import candidate_key

    if not isinstance(candidate, _CandidateCls):
        raise TypeError("candidate: expected DeploymentCandidate")
    candidate.__post_init__()
    checked_gpn = _require_positive_int(gpus_per_node, "gpus_per_node")

    pool_packings = tuple(
        _resolve_pool_packing(pool, checked_gpn) for pool in candidate.pools
    )
    return RenderedHostPacking(
        candidate_key=candidate_key(candidate),
        candidate_id=candidate.candidate_id,
        gpus_per_node=checked_gpn,
        total_gpus=sum(item.pool_gpus for item in pool_packings),
        total_nodes=sum(item.pool_nodes for item in pool_packings),
        pools=pool_packings,
    )


def _leaf_switch_id(leaf_index: int) -> str:
    return f"leaf-{leaf_index:03d}"


def _spine_switch_id(spine_index: int) -> str:
    return f"spine-{spine_index:03d}"


def _endpoint_port_id(global_rank: int, endpoints_per_leaf: int) -> str:
    leaf_index = global_rank // endpoints_per_leaf
    local_endpoint = global_rank % endpoints_per_leaf
    return f"{_leaf_switch_id(leaf_index)}/endpoint-{local_endpoint:02d}"


def _endpoint_link_id(global_rank: int) -> str:
    return f"endpoint-link-{global_rank:04d}"


def _leaf_spine_port_id(leaf_index: int, spine_index: int) -> str:
    return f"{_leaf_switch_id(leaf_index)}/spine-{spine_index:03d}"


def _spine_leaf_port_id(spine_index: int, leaf_index: int) -> str:
    return f"{_spine_switch_id(spine_index)}/leaf-{leaf_index:03d}"


def _leaf_spine_link_id(leaf_index: int, spine_index: int) -> str:
    return f"fabric-link-leaf-{leaf_index:03d}-spine-{spine_index:03d}"


def _build_clos_graph(
    *,
    rank_count: int,
    endpoints_per_leaf: int,
    link_rate_bps: int,
) -> tuple[tuple[FabricSwitchPlacement, ...], tuple[FabricLink, ...]]:
    leaf_count = (rank_count + endpoints_per_leaf - 1) // endpoints_per_leaf
    switches: list[FabricSwitchPlacement] = []
    links: list[FabricLink] = []

    for leaf_index in range(leaf_count):
        switch_id = _leaf_switch_id(leaf_index)
        first_rank = leaf_index * endpoints_per_leaf
        endpoint_ranks = range(
            first_rank,
            min(first_rank + endpoints_per_leaf, rank_count),
        )
        ports = [
            FabricSwitchPort(
                port_id=_endpoint_port_id(global_rank, endpoints_per_leaf),
                switch_id=switch_id,
            )
            for global_rank in endpoint_ranks
        ]
        ports.extend(
            FabricSwitchPort(
                port_id=_leaf_spine_port_id(leaf_index, spine_index),
                switch_id=switch_id,
            )
            for spine_index in range(DECLARED_CLOS_SPINE_SWITCHES)
        )
        switches.append(
            FabricSwitchPlacement(
                switch_id=switch_id,
                tier=0,
                ports=tuple(ports),
            )
        )

    for spine_index in range(DECLARED_CLOS_SPINE_SWITCHES):
        switch_id = _spine_switch_id(spine_index)
        switches.append(
            FabricSwitchPlacement(
                switch_id=switch_id,
                tier=1,
                ports=tuple(
                    FabricSwitchPort(
                        port_id=_spine_leaf_port_id(spine_index, leaf_index),
                        switch_id=switch_id,
                    )
                    for leaf_index in range(leaf_count)
                ),
            )
        )

    for global_rank in range(rank_count):
        links.append(
            FabricLink(
                link_id=_endpoint_link_id(global_rank),
                endpoint_a=f"sim-nic-{global_rank:04d}",
                endpoint_b=_endpoint_port_id(global_rank, endpoints_per_leaf),
                link_rate_bps=link_rate_bps,
                propagation_delay_ps=DECLARED_CLOS_LINK_PROPAGATION_DELAY_PS,
            )
        )
    for leaf_index in range(leaf_count):
        for spine_index in range(DECLARED_CLOS_SPINE_SWITCHES):
            links.append(
                FabricLink(
                    link_id=_leaf_spine_link_id(leaf_index, spine_index),
                    endpoint_a=_leaf_spine_port_id(leaf_index, spine_index),
                    endpoint_b=_spine_leaf_port_id(spine_index, leaf_index),
                    link_rate_bps=link_rate_bps,
                    propagation_delay_ps=DECLARED_CLOS_LINK_PROPAGATION_DELAY_PS,
                )
            )
    return tuple(switches), tuple(links)


def _pci_bus_id(global_node_index: int, local_rank: int) -> str:
    if global_node_index < 256:
        return f"0000:{global_node_index:02x}:{local_rank:02x}.0"
    domain = global_node_index // 256
    bus = global_node_index % 256
    return f"{domain:04x}:{bus:02x}:{local_rank:02x}.0"


def render_candidate_manifests(
    candidate: DeploymentCandidate,
    *,
    gpus_per_node: int = DECLARED_CLOS_ENDPOINTS_PER_LEAF,
    render_physical_topology: bool = True,
    framework_version: str | None = None,
) -> RenderedCandidateManifests:
    """Render validated PlacementManifest and FabricTopologyManifest for a candidate."""

    _require_bool(render_physical_topology, "render_physical_topology")
    if framework_version is not None and (
        not isinstance(framework_version, str) or not framework_version.strip()
    ):
        raise ValueError("framework_version: expected None or nonblank string")

    packing = render_host_packing(candidate, gpus_per_node=gpus_per_node)
    checked_gpn = packing.gpus_per_node
    link_rate_bps = candidate.fabric.inter_node_bits_per_second

    ranks: list[RankPlacement] = []
    fabric_nodes: list[FabricNodePlacement] = []

    global_rank_offset = 0
    global_node_offset = 0

    for pool, pool_pack in zip(candidate.pools, packing.pools, strict=True):
        role = pool.role
        width = pool.gpus_per_engine
        tp = pool.tensor_parallel
        pp = pool.pipeline_parallel
        effective_dp = pool_pack.effective_dp_per_engine
        ep_width = pool_pack.ep_group_width
        pool_ranks = list(
            range(global_rank_offset, global_rank_offset + pool_pack.pool_gpus)
        )
        total_dp_replicas = pool.engines * effective_dp

        node_gpus: list[list[GpuFabricPlacement]] = [
            [] for _ in range(pool_pack.pool_nodes)
        ]
        node_nics: list[list[NicFabricPlacement]] = [
            [] for _ in range(pool_pack.pool_nodes)
        ]

        for engine_idx in range(pool.engines):
            engine_rank_start = global_rank_offset + engine_idx * width
            for dp_idx in range(effective_dp):
                for pp_idx in range(pp):
                    for tp_idx in range(tp):
                        in_engine = (dp_idx * pp + pp_idx) * tp + tp_idx
                        global_rank = engine_rank_start + in_engine
                        if pool_pack.engines_per_node is not None:
                            role_node_idx = engine_idx // pool_pack.engines_per_node
                            slot_in_node = engine_idx % pool_pack.engines_per_node
                            local_rank = slot_in_node * width + in_engine
                        else:
                            role_node_idx = (
                                engine_idx * pool_pack.nodes_per_engine
                                + in_engine // checked_gpn
                            )
                            local_rank = in_engine % checked_gpn

                        global_node_idx = global_node_offset + role_node_idx
                        node_id = f"{role}-node-{role_node_idx}"
                        gpu_id = f"sim-gpu-{global_rank:04d}"
                        nic_id = f"sim-nic-{global_rank:04d}"

                        tp_base = engine_rank_start + (dp_idx * pp + pp_idx) * tp
                        tp_ranks = [tp_base + t for t in range(tp)]
                        pp_ranks = [
                            engine_rank_start + (dp_idx * pp + p) * tp + tp_idx
                            for p in range(pp)
                        ]
                        dp_global_idx = engine_idx * effective_dp + dp_idx
                        dp_ranks = [
                            global_rank_offset
                            + rep * (pp * tp)
                            + pp_idx * tp
                            + tp_idx
                            for rep in range(total_dp_replicas)
                        ]
                        groups: dict[str, GroupMembership] = {
                            "tp": GroupMembership(tp_idx, tp_ranks),
                            "pp": GroupMembership(pp_idx, pp_ranks),
                            "dp": GroupMembership(dp_global_idx, dp_ranks),
                            "pool": GroupMembership(
                                global_rank - global_rank_offset,
                                pool_ranks,
                            ),
                        }
                        if ep_width > 1:
                            stage_ranks = [
                                engine_rank_start + (d * pp + pp_idx) * tp + t
                                for d in range(effective_dp)
                                for t in range(tp)
                            ]
                            stage_pos = dp_idx * tp + tp_idx
                            ep_block_start = (stage_pos // ep_width) * ep_width
                            ep_ranks = stage_ranks[
                                ep_block_start : ep_block_start + ep_width
                            ]
                            groups["ep"] = GroupMembership(
                                stage_pos - ep_block_start,
                                ep_ranks,
                            )

                        ranks.append(
                            RankPlacement(
                                global_rank=global_rank,
                                hostname=node_id,
                                local_rank=local_rank,
                                gpu_uuid=gpu_id,
                                pci_bus_id=_pci_bus_id(global_node_idx, local_rank),
                                groups=groups,
                                pool_role=role,
                            )
                        )
                        node_gpus[role_node_idx].append(
                            GpuFabricPlacement(
                                global_rank=global_rank,
                                gpu_id=gpu_id,
                                node_id=node_id,
                                pcie_location=f"{node_id}/pcie-{local_rank}",
                                nic_id=nic_id,
                            )
                        )
                        node_nics[role_node_idx].append(
                            NicFabricPlacement(
                                nic_id=nic_id,
                                node_id=node_id,
                                fabric_location=(
                                    _endpoint_port_id(global_rank, checked_gpn)
                                    if render_physical_topology
                                    else (
                                        f"leaf-{global_node_idx // 16}/"
                                        f"port-{global_node_idx % 16:02d}/"
                                        f"nic-{local_rank}"
                                    )
                                ),
                                affine_gpu_rank=global_rank,
                                switch_id=(
                                    _leaf_switch_id(global_rank // checked_gpn)
                                    if render_physical_topology
                                    else None
                                ),
                                switch_port_id=(
                                    _endpoint_port_id(global_rank, checked_gpn)
                                    if render_physical_topology
                                    else None
                                ),
                                link_id=(
                                    _endpoint_link_id(global_rank)
                                    if render_physical_topology
                                    else None
                                ),
                            )
                        )

        for role_node_idx in range(pool_pack.pool_nodes):
            node_id = f"{role}-node-{role_node_idx}"
            fabric_nodes.append(
                FabricNodePlacement(
                    node_id=node_id,
                    pool_role=role,
                    gpus=tuple(node_gpus[role_node_idx]),
                    nics=tuple(node_nics[role_node_idx]),
                )
            )

        global_rank_offset += pool_pack.pool_gpus
        global_node_offset += pool_pack.pool_nodes

    placement = PlacementManifest(
        ranks=sorted(ranks, key=lambda item: item.global_rank),
        source="declared",
        framework=candidate.model.framework,
        framework_version=framework_version,
    )
    if render_physical_topology:
        switches, links = _build_clos_graph(
            rank_count=len(placement.ranks),
            endpoints_per_leaf=checked_gpn,
            link_rate_bps=link_rate_bps,
        )
        if (
            checked_gpn == DECLARED_CLOS_ENDPOINTS_PER_LEAF
            and link_rate_bps == DECLARED_CLOS_LINK_RATE_BPS
        ):
            topology_name = DECLARED_CLOS_TOPOLOGY_NAME
        else:
            rate_tag = (
                f"{link_rate_bps // 1_000_000_000}g"
                if link_rate_bps % 1_000_000_000 == 0
                else f"{link_rate_bps}bps"
            )
            topology_name = (
                f"simllm-deploy-clos-g{checked_gpn}-{rate_tag}-declared-v1"
            )
        fabric = FabricTopologyManifest(
            nodes=fabric_nodes,
            physical_rendering_enabled=True,
            topology_name=topology_name,
            evidence_class=DECLARED_CLOS_EVIDENCE_CLASS,
            switch_latency_ps=DECLARED_CLOS_SWITCH_LATENCY_PS,
            switches=switches,
            links=links,
        )
    else:
        fabric = FabricTopologyManifest(nodes=fabric_nodes)

    DisaggregatedDeploymentManifests(placement=placement, fabric=fabric).validate()
    RankMapper(placement, mode=fabric.goal_rank_mapping, fabric=fabric)

    return RenderedCandidateManifests(
        candidate_key=packing.candidate_key,
        candidate_id=candidate.candidate_id,
        host_packing=packing,
        placement=placement,
        fabric=fabric,
    )


def scan_with_placements(
    candidates: object,
    batches: object,
    inputs: object,
    *,
    structural_rendering: bool = True,
    gpus_per_node: int = DECLARED_CLOS_ENDPOINTS_PER_LEAF,
    render_physical_topology: bool = True,
) -> tuple[object, tuple[RenderedCandidateManifests, ...]]:
    """Price candidates without touching frozen ``simllm/deploy/frontier.py``."""

    from collections.abc import Iterable
    from fractions import Fraction

    from simllm.deploy.candidate import (
        DeploymentCandidate,
        candidate_key,
        check_feasibility,
    )
    from simllm.deploy.estimator import PICOSECONDS_PER_SECOND, estimate_decode_step
    from simllm.deploy.frontier import (
        CandidateFrontier,
        FrontierPoint,
        FrontierRecord,
        PointClass,
        ScanInputs,
        _integer,
    )

    _require_bool(structural_rendering, "structural_rendering")
    checked_gpn = _require_positive_int(gpus_per_node, "gpus_per_node")
    _require_bool(render_physical_topology, "render_physical_topology")
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Iterable):
        raise TypeError("candidates: expected an iterable of DeploymentCandidate")
    if isinstance(batches, (str, bytes)) or not isinstance(batches, Iterable):
        raise TypeError("batches: expected an iterable of positive integers")
    if not isinstance(inputs, ScanInputs):
        raise TypeError("inputs: expected ScanInputs")

    candidate_values = tuple(candidates)
    batch_values = tuple(batches)
    if not candidate_values:
        raise ValueError("candidates: expected at least one candidate")
    if not batch_values:
        raise ValueError("batches: expected at least one batch size")
    inputs.__post_init__()
    configuration_ids: list[str] = []
    for index, candidate in enumerate(candidate_values):
        if not isinstance(candidate, DeploymentCandidate):
            raise TypeError(f"candidates[{index}]: expected DeploymentCandidate")
        candidate.__post_init__()
        configuration_ids.append(candidate.candidate_id)
    if len(configuration_ids) != len(set(configuration_ids)):
        raise ValueError("candidates: contains duplicate candidate ids")
    for index, batch in enumerate(batch_values):
        _integer(batch, f"batches[{index}]", minimum=1)

    candidate_frontiers: list[CandidateFrontier] = []
    rendered_placements: list[RenderedCandidateManifests] = []
    for candidate in candidate_values:
        key = candidate_key(candidate)
        feasibility = check_feasibility(
            candidate,
            static_rank_bytes_per_pool=inputs.resolve_static_rank_bytes(candidate),
            device_hbm_capacity_bytes=inputs.device_hbm_capacity_bytes,
            structural_rendering=structural_rendering,
            gpus_per_node=checked_gpn,
            render_physical_topology=render_physical_topology,
        )
        points: list[FrontierPoint] = []
        if feasibility.accepted:
            if structural_rendering:
                if (
                    feasibility.rendered is None
                    or feasibility.rendered.candidate_key != key
                ):
                    raise RuntimeError(
                        "structural rendering produced no matching manifests"
                    )
                rendered_placements.append(feasibility.rendered)
            for batch in batch_values:
                estimate = estimate_decode_step(
                    candidate,
                    batch,
                    inputs.resolve_estimator(candidate, batch),
                )
                if estimate.step_ps <= 0:
                    raise ValueError(
                        "estimate.step_ps: frontier coordinates require positivity"
                    )
                point_class = (
                    PointClass.SIMULATED
                    if estimate.stamp.consumes_sim_derived
                    else PointClass.ESTIMATE
                )
                x_value = Fraction(PICOSECONDS_PER_SECOND, estimate.step_ps)
                points.append(
                    FrontierPoint(
                        candidate_key=key,
                        configuration_id=candidate.candidate_id,
                        batch_per_gpu=batch,
                        x_tokens_per_second_per_request=x_value,
                        y_tokens_per_second_per_gpu=batch * x_value,
                        point_class=point_class,
                        step_ps=estimate.step_ps,
                        stamp=estimate.stamp,
                    )
                )
        candidate_frontiers.append(
            CandidateFrontier(
                candidate_key=key,
                configuration_id=candidate.candidate_id,
                configuration_label=inputs.configuration_label(candidate),
                accepted=feasibility.accepted,
                rejection_reasons=feasibility.reasons,
                points=tuple(points),
            )
        )
    record = FrontierRecord(
        candidates=tuple(candidate_frontiers),
        anchors=inputs.anchors,
    )
    return record, tuple(rendered_placements)


__all__ = [
    "STRUCTURAL_PLACEMENT_INFEASIBLE",
    "PoolHostPacking",
    "RenderedCandidateManifests",
    "RenderedHostPacking",
    "StructuralPlacementError",
    "render_candidate_manifests",
    "render_host_packing",
    "scan_with_placements",
]
