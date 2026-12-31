"""Placement and fabric mapping: where logical ranks physically live.

Serving frameworks are *topology-light*, not topology-agnostic. Each layer of
the stack knows a different slice of the truth:

=========================  ====================================================
Layer                      What it knows
=========================  ====================================================
Model-parallel framework   Logical ranks, TP/PP/DP/EP groups, weight/expert
                           partitioning
Executor / launcher        Which global rank runs on which host and local GPU
NCCL / cluster runtime     PCIe/NVLink/NIC topology, chosen communication path
                           and collective algorithm
Network simulator          Switches, links, routing, queueing, congestion
                           control
=========================  ====================================================

SimLLM therefore joins two independent descriptions:

- a **placement manifest** (:mod:`simllm.placement.manifest`):
  global rank → node → GPU → model shard → process groups, including
  per-layer local expert ownership and the expert-placement epoch;
- a **fabric topology manifest** (schema pinned in
  :mod:`simllm.placement.manifest`): GPU to PCIe/NVLink to NIC to switch to
  link graph.

The **mapper** (:mod:`simllm.placement.mapper`) resolves every rank in a
collective to a physical endpoint and assigns GOAL ranks for the network
backend.
"""

from simllm.placement.declared import (
    DECLARED_EXPERT_PLACEMENT_STRATEGIES,
    DECLARED_VLLM_ALL2ALL_BACKENDS,
    DECLARED_VLLM_ROUND_ROBIN_ALL2ALL_BACKENDS,
    DeclaredExpertLayout,
    DeclaredExpertMapExceptions,
    declared_local_expert_ids,
    declared_manifest,
    declared_pipeline_partition,
    declared_resolved_placement_strategy,
    declared_sglang_manifest,
    declared_sglang_pipeline_partition,
    local_experts_by_rank_from_manifest,
)
from simllm.placement.dgx import dgx_peer_fabric
from simllm.placement.disaggregated import (
    DECLARED_CLOS_ENDPOINTS_PER_LEAF,
    DECLARED_CLOS_EVIDENCE_CLASS,
    DECLARED_CLOS_LINK_PROPAGATION_DELAY_PS,
    DECLARED_CLOS_LINK_RATE_BPS,
    DECLARED_CLOS_SPINE_SWITCHES,
    DECLARED_CLOS_SWITCH_LATENCY_PS,
    DECLARED_CLOS_TOPOLOGY_NAME,
    DisaggregatedDeploymentManifests,
    disaggregated_manifests,
)
from simllm.placement.manifest import (
    FABRIC_SCHEMA,
    PLACEMENT_SCHEMA,
    ExpertTensorShard,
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
from simllm.placement.nccl_topology import (
    CAPTURED_NIC_SELECTIONS,
    CAPTURED_RDMA_NIC_SELECTIONS,
    NcclTopologyDump,
    captured_fabric_node,
    captured_physical_fabric,
    captured_switched_node,
)
from simllm.placement.nvidia_smi_inventory import (
    InventoryPciDevice,
    NvlinkRemoteGpu,
    captured_switch_ports,
    read_gpu_bus_ids,
    read_gpu_minor_uuids,
    read_inventory_sections,
    read_module_ids,
    read_nvlink_remote_ports,
    read_nvswitch_list,
    read_pci_device_list,
)
from simllm.placement.peer_topology import PeerFabric, PeerPortPlacement, PeerRoute
from simllm.placement.rail import (
    RAIL_FABRIC_VARIANTS,
    declared_pipeline_placement,
    declared_rail_fabric,
)
from simllm.placement.sglang_disaggregated import (
    SglangPoolArrangement,
    sglang_disaggregated_manifests,
)
from simllm.placement.shared_nic import declared_shared_nic_fabric

__all__ = [
    "CAPTURED_NIC_SELECTIONS",
    "CAPTURED_RDMA_NIC_SELECTIONS",
    "DECLARED_CLOS_ENDPOINTS_PER_LEAF",
    "DECLARED_CLOS_EVIDENCE_CLASS",
    "DECLARED_CLOS_LINK_PROPAGATION_DELAY_PS",
    "DECLARED_CLOS_LINK_RATE_BPS",
    "DECLARED_CLOS_SPINE_SWITCHES",
    "DECLARED_CLOS_SWITCH_LATENCY_PS",
    "DECLARED_CLOS_TOPOLOGY_NAME",
    "DECLARED_EXPERT_PLACEMENT_STRATEGIES",
    "DECLARED_VLLM_ALL2ALL_BACKENDS",
    "DECLARED_VLLM_ROUND_ROBIN_ALL2ALL_BACKENDS",
    "FABRIC_SCHEMA",
    "PLACEMENT_SCHEMA",
    "RAIL_FABRIC_VARIANTS",
    "DeclaredExpertLayout",
    "DeclaredExpertMapExceptions",
    "DisaggregatedDeploymentManifests",
    "ExpertTensorShard",
    "FabricLink",
    "FabricNodePlacement",
    "FabricSwitchPlacement",
    "FabricSwitchPort",
    "FabricTopologyManifest",
    "GpuFabricPlacement",
    "GroupMembership",
    "InventoryPciDevice",
    "NcclTopologyDump",
    "NicFabricPlacement",
    "NvlinkRemoteGpu",
    "PeerFabric",
    "PeerPortPlacement",
    "PeerRoute",
    "PlacementManifest",
    "RankMapper",
    "RankPlacement",
    "SglangPoolArrangement",
    "captured_fabric_node",
    "captured_physical_fabric",
    "captured_switch_ports",
    "captured_switched_node",
    "declared_local_expert_ids",
    "declared_manifest",
    "declared_pipeline_partition",
    "declared_pipeline_placement",
    "declared_rail_fabric",
    "declared_resolved_placement_strategy",
    "declared_sglang_manifest",
    "declared_sglang_pipeline_partition",
    "declared_shared_nic_fabric",
    "dgx_peer_fabric",
    "disaggregated_manifests",
    "local_experts_by_rank_from_manifest",
    "read_gpu_bus_ids",
    "read_gpu_minor_uuids",
    "read_inventory_sections",
    "read_module_ids",
    "read_nvlink_remote_ports",
    "read_nvswitch_list",
    "read_pci_device_list",
    "sglang_disaggregated_manifests",
]
