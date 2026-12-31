# Pre-registered expectations: captured NCCL node shapes and unique-NIC execution seams (`PLACE-9`, `PLACE-10`)

## Scope and claim boundary

This freeze pre-registers the prospective qualification for `PLACE-9` and
`PLACE-10` on top of baseline commit `85b3af6e8b04a8b10b0345009b61ae3c2de7a23d`
before any implementation or execution (`calibration_claim: false`).

1. **`PLACE-9` (captured NCCL topology shapes and physical NIC rendering):**
   - Extends `captured_fabric_node` with opt-in `nic_selection`
     (`"strict-numa"` default, `"numa-or-nearest"`, `"explicit"` with
     `nic_by_gpu_dev`), `allow_partial_mesh=False`, and
     `derive_peer_domain_from_lanes=False`.
   - Extends `captured_switched_node` with opt-in `rdma_nic_selection`
     (`"refuse"` default, `"pci-switch-or-numa"`, `"explicit"` with
     `nic_by_gpu_dev`) for PCIe-switched eight-GPU boards exposing GPU Direct
     RDMA NICs.
   - Adds `captured_physical_fabric` to render captured node NIC inventories
     (such as Perlmutter's `200 Gbit/s` Cassini-1 Slingshot ports) into a
     validated physical `FabricTopologyManifest` switch-and-link graph.
2. **`PLACE-10` (`unique-nic` execution seams, non-64 Clos projection,
   `gpu-rank` completion join, and full-population MoE step lowering):**
   - Adds `project_physical_clos` (`GeneralClosProjection`) and optional
     physical Clos rendering on `declared_shared_nic_fabric` for non-64 endpoint
     counts (including shared-NIC `unique-nic` endpoint counts and `PLACE-9`
     captured physical fabrics).
   - Adds opt-in `unique_nic_seams` (`"peer_packet"`, `"flow_session"`,
     `"dependency_cross_check"`, `"topology"`) on `HtsimStepSinkConfig`,
     carrying `FabricGoalProjection` through `FlowSession` (`SessionStepEvidence`),
     `PeerPacketConfig` (`PeerStepEvidence`), `atlahs-goal` dependency
     cross-checking (`DependencyCrossCheckReport`), and physical `-topo` runs
     (`rnic-cn`), while keeping `unique_nic_seams=()` fail-closed so the frozen
     `unique_nic_mapping_v1` Cell `U4` refusals stay exact.
   - Adds opt-in `enforce_fabric_completion_join=False` on `HtsimStepSinkConfig`
     to enforce and publish `StepFabricJoinOutcome` under `goal_rank_mapping="gpu-rank"`.
   - Threads opt-in `uniform_tokens_per_rank: int | None = None` through
     `SerialStepLowererConfig` and `HtsimStepSinkConfig` so full-population
     all-pairs MoE dispatch and combine phases execute directly through the
     lowerer and step sink.

## Swept parameters

The prospective study sweeps three axes across live `htsim_rnic`,
`FlowSession`, and `PeerPacketRuntime` executions:

1. Shared-NIC consolidation `gpus_per_nic` in `{1, 2, 4}` across a two-node,
   16-GPU deployment (`16`, `8`, and `4` GOAL NIC endpoints, collapsing `1`,
   `4`, and `16` concurrent cross-node segments per GOAL endpoint pair).
2. Fabric link rate `linkspeed_bps` in `{200 Gbit/s, 400 Gbit/s}` (matching the
   captured Perlmutter `200 Gbit/s` Slingshot port speed and the `400 Gbit/s`
   reference Clos rate).
3. MoE traffic population and execution seam: one-engine uniform routing vs
   `uniform_tokens_per_rank=8` full-population all-pairs routing across
   isolated `rnic-nn-fluid`, packetized `rnic-nn`, physical Clos `rnic-cn`
   (`-topo`), `FlowSession`, `PeerPacketConfig`, and `atlahs-goal` dependency
   cross-checking.

## Closed-form exact oracles (`E1` through `E8`)

All eight exact-oracle rows require `0 ps` and `0 B` residual:

- **Full-population MoE fluid step makespans (`E1`, `E2`, `E3`, `E4`):**
  On `ModelDims(num_layers=2, hidden_size=1024, intermediate_size=512, num_heads=16, num_kv_heads=8, head_size=64, vocab_size=49152, dtype_bytes=2, num_experts=32, top_k=8, moe_intermediate_size=512, local_num_experts=2)`
  with `8` scheduled decode tokens and `uniform_tokens_per_rank=8` over `16` EP
  ranks on two eight-GPU nodes:
  - Compute service from `RooflineProvider(efficiency=0.7)` on `b100` is
    `layer_calc_ns = (17226, 17226)`, giving `34,452,000 ps`.
  - Each of the four MoE all-to-allv phases routes `16 * 8 * 8 = 1,024`
    assignments with `64` self-routed vectors and `960` remote `2,048 B`
    vectors (`1,966,080 B` total across `238` directed pairs, `127` cross-node
    flows per phase, `508` cross-node flows per step).
  - Peak cross-node bytes on any GOAL NIC endpoint per phase are `88,064 B` at
    `gpus_per_nic=1` (`tag_multiplier=1`), `151,552 B` at `gpus_per_nic=2`
    (`tag_multiplier=4`), and `280,576 B` at `gpus_per_nic=4`
    (`tag_multiplier=16`), dominating analytic local NVLink service on every
    phase.
  - With `2,000,000 ps` `rnic-nn-fluid` propagation and `20 ps/B` at
    `400 Gbit/s`, per-phase fabric durations are `3,761,280 ps`, `5,031,040 ps`,
    and `7,611,520 ps`, yielding exact step makespans:
    - `E1` (`g=1, 400G`): `34,452,000 + 4 * 3,761,280 = 49,497,120 ps`
    - `E2` (`g=2, 400G`): `34,452,000 + 4 * 5,031,040 = 54,576,160 ps`
    - `E3` (`g=4, 400G`): `34,452,000 + 4 * 7,611,520 = 64,898,080 ps`
  - `E4` (`200 Gbit/s`, `40 ps/B`): exact step makespans `[56,542,240, 66,700,320, 87,344,160] ps`
    with exact `2.0000x` serialization doubling after subtracting compute and
    propagation.
- **`E5` (`unique-nic` + `FlowSession` on `rnic-nn`):** Native `--flow-session`
  accepts packetized `rnic-nn` and `rnic-cn` (refusing `rnic-nn-fluid` by
  contract). Running the `1`-layer dense `tp_ranks=(0, 8, 1, 9)` `16`-token
  prefill (`compute_service_ps = 9,552,000 ps`, `12` rounds, `48` `4,096 B`
  cross-node flows, `83,200 ps` `4,160 B` wire slot at `400 Gbit/s`) through
  `FlowSessionConfig(profile="rnic-nn", node_count=16 // g, link_rate_bps=400_000_000_000)`
  with `unique_nic_seams=("flow_session",)` yields exact slot-quantized
  makespans `35,548,800 ps` at `g=1` (`9,552,000 + 12 * 2,166,400`) and
  `36,547,200 ps` at `g=2` (`9,552,000 + 12 * 2,249,600`); running the
  `508`-flow full-population MoE step across `g in {1, 2, 4}` at `400 Gbit/s`
  reproduces the isolated `rnic-nn` step makespans and all `508` joined flow
  intervals to `0 ps` at `backend_runs == 1`.
- **`E6` (`unique-nic` + `dependency_cross_check="atlahs-goal"`):** On a
  two-node, 16-GPU `gpus_per_nic=2` (`8` NICs) deployment with cross-node
  `tp_ranks=(0, 8, 1, 9)`, `1`-layer dense `hidden_size=512, dtype_bytes=2` and
  a `2,048`-token prefill (`payload_bytes=2,097,152 B`, `chunk_bytes=524,288 B`,
  `2` allreduce sites x `6` rounds = `12` rounds, `48` cross-node messages,
  `2` collapsed flows per shared NIC direction -> `1,048,576 B` per NIC per
  round -> `22,971,520 ps` per round at `400 Gbit/s` + `9,924,000 ps` compute),
  `authority_completion_ps == cross_check_completion_ps == 285,582,240 ps` with
  `0` ordering, frontier, or completion disagreements and `48/48` joined flows.
- **`E7` (partial NVLink ring equivalence):** Removing unreferenced diagonal
  NVLinks `(0, 2)` and `(1, 3)` on Perlmutter `nid001056` (`allow_partial_mesh=True`)
  leaves `16` links, `32` ports, and `8` directed routes (`4` lanes per adjacent
  ring edge) and reproduces the complete `4`-lane Perlmutter `tp_ranks=(0, 1, 2, 3)`
  `PeerPacketRuntime` step makespan to `0 ps`.
- **`E8` (`unique-nic` + `peer_packet` conservation):** Two captured 4-GPU
  Perlmutter nodes (`8` GPUs) sharing `2` `200 Gbit/s` Slingshot NICs per node
  (`4` GOAL NICs total) execute local NVLink packet domains and cross-node
  `unique-nic` fabric phases together with `0 ps` step boundary conservation
  residual.

## Prospective behavioral relations, structural guards, and refusals

Evidence classes are scored and reported separately:

- `4` fatal baseline and off-path guards (`8` reference manifest digests, `4`
  default-mapping GOAL digests, `2` predecessor study `--check` reproductions,
  and `1` off-path option default check).
- `5` structural exact cells (`S1` through `S5`).
- `8` closed-form exact-oracle rows (`E1` through `E8`).
- `4` prospective behavioral relation families (`10` parameterized instances,
  `B1` through `B4`).
- `14` fail-closed pre-artifact rejection controls (`R1` through `R14`).
