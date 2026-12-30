# Frozen Pre-Registration: `rnic_subsystem_bus_v1` (`BACK-53`)

## Scope and Hypothesis

`BACK-53` reifies inter-subsystem communication inside `simllm::rnic::RnicDevice`
as a Qt-style signal-slot event bus shaped like a 2D XY-routed NoC
(`simllm-rnic-subsystem-bus-v1`), serving as the RNIC counterpart to the xPU
streaming crossbar (`COMP-49`).

At the top level, `RnicDevice` composes the work-queue core (`queue_core`) with
three pluggable subsystems behind one common interconnect:

1. `queue_core` at canonical tile `(0, 0)`,
2. `pcie_dma` (PCIe engine and DMA controller) at canonical tile `(1, 0)`,
3. `qpc_management` (QPC context and MKey/MPT/MTT translation management) at
   canonical tile `(0, 1)`, and
4. `cca` (congestion-control algorithm, TX packetizer/pacer, and RX notification
   interface) at canonical tile `(1, 1)`.

Each subsystem endpoint declares typed boundary signals (`RnicSignalDecl`) and
slots (`RnicSlotDecl`) keyed by `RnicBusMessageClass`. Composition wires
explicit connections over four deadlock-separated virtual channels
(`vc0_control`, `vc1_context`, `vc2_dma`, `vc3_completion`) and seals the bus
before runtime traffic begins. Every signal-to-slot crossing computes its
dimension-order XY Manhattan path (`|dx| + |dy|` directed inter-tile links,
`flit_count = max(1, ceil_div(transfer_bytes, flit_bytes))` with default
`flit_bytes = 32`), invokes connected slot callbacks in registration order, and
emits paired `signal_emitted` and `slot_invoked` observability records
(`simllm-rnic-bus-event-v1`) on the bus stream (or an attached shared multi-QP
`RnicSubsystemBus`).

By construction for `BACK-53`, the bus is contention-free with zero bus cost
(`arbitration_wait_ps == 0`, `service_delay_ps == 0`,
`delivered_at_ps == emitted_at_ps`), owns zero calibration claims
(`calibration_claim = false`), and preserves every accepted RNIC hardware hash,
WQE timeline, counter block, failure evidence vector, and study CSV byte for
byte under default device construction.

## Frozen Evidence Classes

Evidence classes are scored independently and are never summed into one pooled
pass count.

### 1. Fatal Guards (`G1` through `G6`)

- `G1_expectations_sha256_and_freeze_ancestry_verified`: the pure
  expectations-only commit is a strict git ancestor of `HEAD`, and the frozen
  `expectations.json` digest is verified before execution.
- `G2_native_rnic_ctest_and_werror_build_pass_completely`: `simllm_rnic` builds
  cleanly with `-Wall -Wextra -Wpedantic -Werror` and passes 100% of native
  `ctest` suites including the new subsystem-bus test executable.
- `G3_zero_ps_timing_neutrality_and_effective_hardware_hash_invariance_across_bus_modes`:
  across `enabled` (`record_events = true`), `quiet` (`record_events = false`),
  and `disabled` (`enabled = false`) bus configurations, WQE timelines,
  `WorkQueueCounters`, `RnicNicCounters`, `evidence()`, and
  `effectiveHardwareConfigSha256` match with `0 ps` and `0` byte drift.
- `G4_accepted_rnic_study_csvs_reproduce_byte_for_byte_with_active_default_bus`:
  `rnic_wq_v1`, `rnic_device_v1`, `rnic_hostmem_v1`, `rnic_submission_v1`, and
  `rnic_gpu_endpoint_v1` reproduce their frozen SHA-256 digests byte for byte
  while the default `RnicDevice` signal-slot bus is active.
- `G5_signal_slot_event_bijection_monotonic_timestamps_and_zero_bus_cost_hold`:
  every recorded crossing emits paired `signal_emitted` and `slot_invoked`
  records with contiguous sequences, monotonic `emitted_at_ps`,
  `arbitration_wait_ps == 0`, `service_delay_ps == 0`,
  `delivered_at_ps == emitted_at_ps`, and exact XY link-flit conservation.
- `G6_clean_worktree_and_no_writes_outside_output_dir`: execution leaves `git
  status --porcelain` empty and writes only inside `--output-dir`.

### 2. Exact Oracles (`E1` through `E6`)

- `E1_scalar_composed_device_qpc_and_cca_crossing_flit_and_link_counts_exact`:
  default scalar device (`1` signaled `4096`-byte WQE, `32`-byte flit) wires `4`
  active connections and produces `4` crossings (`8` events), `320` injected
  bytes, `11` injected flits, and `13` directed XY link-flits.
- `E2_pcie_dma_batched_doorbell_wqe_qpc_cca_cqe_crossing_and_flit_counts_exact`:
  PCIe-DMA device (`1` batch of `2` signaled `4096`-byte WQEs, `32`-byte flit)
  wires `11` active connections and produces `17` crossings (`34` events),
  `1,164` injected bytes, `39` injected flits, and `43` directed XY link-flits.
- `E3_tracked_host_memory_qpc_icm_and_mtt_mpt_payload_crossing_and_flit_counts_exact`:
  tracked host-memory + PCIe-DMA device (`1` signaled `4096`-byte WQE,
  `256`-byte QPC ICM, `72`-byte MPT+MTT, `32`-byte flit) wires `19` active
  connections and produces `17` crossings (`34` events), `9,468` injected bytes,
  `300` injected flits, and `324` directed XY link-flits.
- `E4_packetized_abiv2_cca_packet_issue_rx_cnp_and_control_crossings_exact`:
  ABI-v2 packetized TX/RX + CC reaction + PFC device (`1` `12,288`-byte WQE at
  `4096`-byte MTU = `3` packets, `1` congested RX packet raising a CNP, and `4`
  CC/PFC control events) produces `12` crossings (`24` events), `19` injected
  flits, `29` directed XY link-flits, and `9` crossings (`9` flits, `18`
  link-flits) on `vc0_control`.
- `E5_qt_signal_slot_fanout_and_fanin_xy_mesh_bijection_and_link_flits_exact`:
  on a `3x2` custom XY mesh (`32`-byte flit), `1` `64`-byte broadcast signal
  fanning out from `(0, 0)` to `3` slots at `(1, 0)`, `(2, 0)`, and `(2, 1)`
  plus `2` `32`-byte producer signals at `(0, 1)` and `(1, 1)` fanning into
  `(2, 1)` invoke slots in exact registration order `["sub_a", "sub_b", "sub_c"]`
  and record `3` distinct emissions, `5` crossings (`10` events), `256` injected
  bytes, `8` injected flits, and `15` directed XY link-flits.
- `E6_flit_width_scaling_and_xy_link_flit_conservation_across_16_32_64_bytes_exact`:
  sweeping `flit_bytes` over `{16, 32, 64}` on the tracked host-memory stimulus
  preserves `17` crossings and `9,468` injected bytes while yielding exact
  `(injected_flits, link_flits)` pairs `(593, 638)`, `(300, 324)`, and
  `(154, 168)` with `0 ps` WQE completion drift.

### 3. Prospective Behavioral Relations (`B1` through `B6`)

- `B1_disabling_qpc_eliminates_qpc_management_crossings_and_leaves_other_vcs_unchanged`:
  toggling `qpc.enabled` from `true` to `false` drops `qpc_management` crossings
  and `vc1_context` flits to `0` while keeping `vc0_control`, `vc2_dma`, and
  `vc3_completion` counts unchanged.
- `B2_enabling_pcie_dma_and_host_memory_progressively_activates_dma_and_mtt_crossings`:
  progressing from scalar (`4` crossings) to PCIe-DMA (`9` crossings for `1`
  WQE) to PCIe-DMA + tracked host memory (`17` crossings for `1` WQE) strictly
  activates `vc2_dma` and `2`-hop `qpc_management <-> pcie_dma` ICM/MTT traffic.
- `B3_doubling_flit_width_16_to_32_to_64_monotonically_reduces_flits_at_invariant_bytes_and_jct`:
  increasing `flit_bytes` from `16` to `32` to `64` strictly reduces both
  injected flits (`593 > 300 > 154`) and directed link-flits (`638 > 324 > 168`)
  at constant `9,468` bytes and `0 ps` completion-time delta.
- `B4_cca_cnp_and_pfc_pause_cross_vc0_control_and_stretch_wire_jct_with_zero_bus_delay`:
  delivering `CnpReceived` and `PfcPaused`/`PfcResumed` across `cca -> queue_core`
  on `vc0_control` cuts the reaction rate and strictly stretches multi-packet
  wire completion time while every bus event retains `0 ps` arbitration and
  service delay.
- `B5_shared_multi_qp_subsystem_bus_interleaves_crossings_in_strict_global_timestamp_order`:
  composing two QPs (`qpn = 1` and `qpn = 2`) onto one shared `RnicSubsystemBus`
  and one shared `PcieFabric` interleaves both QPs' crossings onto one shared
  event stream in non-decreasing global timestamp order with sum-conserved VC
  and link totals.
- `B6_quiet_counter_mode_retains_zero_events_with_identical_vc_and_xy_link_totals`:
  setting `record_events = false` retains `0` stored `RnicBusEvent` records
  while matching `record_events = true` across every VC and directed XY link
  byte/flit counter.

### 4. Refusal Controls (`R01` through `R10`)

- `R01_unsupported_bus_config_version_rejected`
- `R02_zero_mesh_dimension_or_zero_flit_bytes_rejected`
- `R03_nonzero_arbitration_or_timing_surcharge_field_rejected`
- `R04_duplicate_endpoint_signal_or_slot_declaration_rejected`
- `R05_out_of_bounds_noc_tile_coordinate_rejected`
- `R06_connect_with_undeclared_endpoint_signal_or_slot_rejected`
- `R07_connect_with_mismatched_signal_and_slot_message_class_rejected`
- `R08_duplicate_signal_to_slot_connection_rejected`
- `R09_register_or_connect_after_seal_rejected`
- `R10_emit_before_seal_or_on_disabled_bus_rejected`
