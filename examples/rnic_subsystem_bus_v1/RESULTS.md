# Results: `rnic_subsystem_bus_v1` (`BACK-53`)

## Verdict and Provenance

- **Overall verdict:** `PASS`
- **Task closed:** `BACK-53`
- **Calibration claim:** `false` (`BACK-53` reifies the contention-free `0 ps`
  signal-slot NoC interconnect across RNIC subsystems with zero hardware
  calibration parameters)
- **Expectations freeze commit:** `4475d8e01907a898b94af5de3214645ef05abb9b`
- **Frozen `expectations.json` LF SHA-256:**
  `8e67ae88ff9ccf4a692e821ff34c36ad7ef943d97ecef6a1024da8ab3635bd24`
- **Frozen `expectations.md` LF SHA-256:**
  `946f60016cd5e0bc0e828f38dd6fd09102d5828f2a89ccff50dd0ac9fa4807c7`
- **Implementation commit:** `33478436d337e54cb0ff6ca86faf238da1e02500`
- **Scored execution history:** one external run (`run1`), first and only
  execution; `results.json` LF SHA-256
  `5f2f0ebcbaf7c999bd12cd5256eeb990c1c9124458c1256e7a2d13798bbd0ee5`

## Evidence Summary by Class

Evidence classes are evaluated and reported separately:

| Evidence class | Passed / Total | Status |
|---|---|---|
| Fatal guards (`G1`..`G6`) | `6/6` | Held |
| Exact oracles (`E1`..`E6`) | `6/6` | Passed |
| Prospective behavioral relations (`B1`..`B6`) | `6/6` | Passed |
| Refusal controls (`R01`..`R10`) | `10/10` | Passed |

## 1. Fatal Guards (`6/6`)

| Guard | Result | Evidence |
|---|---|---|
| `G1_expectations_sha256_and_freeze_ancestry_verified` | Held | `4475d8e0` verified as strict ancestor of `33478436`; `expectations.json` SHA-256 matched `8e67ae88...bd24` |
| `G2_native_rnic_ctest_and_werror_build_pass_completely` | Held | `12/12` native `ctest` suites passed (`100% tests passed`) under `-Wall -Wextra -Wpedantic -Werror` |
| `G3_zero_ps_timing_neutrality_and_effective_hardware_hash_invariance_across_bus_modes` | Held | `0 ps` timeline delta, empty failure `evidence()`, and identical `effectiveHardwareConfigSha256` across `enabled`, `quiet` (`record_events = false`), and `disabled` (`enabled = false`) modes on scalar, tracked host-memory, and packetized CC+PFC devices |
| `G4_accepted_rnic_study_csvs_reproduce_byte_for_byte_with_active_default_bus` | Held | `5/5` accepted RNIC baseline CSVs (`rnic_wq_v1`, `rnic_device_v1`, `rnic_hostmem_v1`, `rnic_submission_v1`, `rnic_gpu_endpoint_v1`) matched their frozen SHA-256 digests byte for byte while the default signal-slot bus ran active |
| `G5_signal_slot_event_bijection_monotonic_timestamps_and_zero_bus_cost_hold` | Held | Every crossing across all recorded cells emitted paired `signal_emitted` and `slot_invoked` `simllm-rnic-bus-event-v1` records with contiguous sequences, monotonic `emitted_at_ps`, `0 ps` arbitration and service delay, and exact XY link-flit conservation |
| `G6_clean_worktree_and_no_writes_outside_output_dir` | Held | `git status --porcelain` remained empty before and after execution; all build, event-stream, and result artifacts resided inside the external `--output-dir` |

## 2. Exact Oracles (`6/6`)

| Oracle | Expected | Observed | Status |
|---|---|---|---|
| `E1_scalar_composed_device_qpc_and_cca_crossing_flit_and_link_counts_exact` | `4` connections, `4` crossings (`8` events), `320` B, `11` flits, `13` XY link-flits | `4` connections, `4` crossings (`8` events), `320` B, `11` flits, `13` XY link-flits | Pass |
| `E2_pcie_dma_batched_doorbell_wqe_qpc_cca_cqe_crossing_and_flit_counts_exact` | `11` connections, `17` crossings (`34` events), `1,164` B, `39` flits, `43` XY link-flits | `11` connections, `17` crossings (`34` events), `1,164` B, `39` flits, `43` XY link-flits | Pass |
| `E3_tracked_host_memory_qpc_icm_and_mtt_mpt_payload_crossing_and_flit_counts_exact` | `19` connections, `17` crossings (`34` events), `9,468` B, `300` flits, `324` XY link-flits | `19` connections, `17` crossings (`34` events), `9,468` B, `300` flits, `324` XY link-flits | Pass |
| `E4_packetized_abiv2_cca_packet_issue_rx_cnp_and_control_crossings_exact` | `12` crossings (`24` events), `19` flits, `29` link-flits (`vc0_control`: `9` crossings, `9` flits, `18` link-flits) | `12` crossings (`24` events), `19` flits, `29` link-flits (`vc0_control`: `9` crossings, `9` flits, `18` link-flits; `jct_ps = 2,081,600`) | Pass |
| `E5_qt_signal_slot_fanout_and_fanin_xy_mesh_bijection_and_link_flits_exact` | `3` emissions, `5` crossings (`10` events), order `["sub_a", "sub_b", "sub_c"]`, `2` fan-in invocations, `256` B, `8` flits, `15` link-flits | `3` emissions, `5` crossings (`10` events), order `["sub_a", "sub_b", "sub_c"]`, `2` fan-in invocations, `256` B, `8` flits, `15` link-flits | Pass |
| `E6_flit_width_scaling_and_xy_link_flit_conservation_across_16_32_64_bytes_exact` | `16` B: `(593, 638)`, `32` B: `(300, 324)`, `64` B: `(154, 168)` flits / link-flits at `9,468` B and `0 ps` drift | `16` B: `(593, 638)`, `32` B: `(300, 324)`, `64` B: `(154, 168)` at `9,468` B and identical `done_ps = 83,034` | Pass |

## 3. Prospective Behavioral Relations (`6/6`)

| Relation | Observed behavior | Status |
|---|---|---|
| `B1_disabling_qpc_eliminates_qpc_management_crossings_and_leaves_other_vcs_unchanged` | Disabling `qpc` reduced total crossings from `9` to `7` and `vc1_context` crossings from `2` to `0`, while `vc2_dma` (`4` flits) and `vc3_completion` (`5` flits) stayed invariant | Pass |
| `B2_enabling_pcie_dma_and_host_memory_progressively_activates_dma_and_mtt_crossings` | 1-WQE crossings and XY link-flits progressed strictly from `(4, 13)` (scalar) to `(9, 22)` (PCIe-DMA) to `(17, 324)` (PCIe-DMA + tracked host memory with 2-hop QPC ICM and MPT/MTT reads) | Pass |
| `B3_doubling_flit_width_16_to_32_to_64_monotonically_reduces_flits_at_invariant_bytes_and_jct` | Doubling `flit_bytes` across `16 -> 32 -> 64` strictly reduced injected flits (`593 > 300 > 154`) and directed XY link-flits (`638 > 324 > 168`) at invariant `9,468` B and `83,034 ps` completion | Pass |
| `B4_cca_cnp_and_pfc_pause_cross_vc0_control_and_stretch_wire_jct_with_zero_bus_delay` | Two `CnpReceived` cuts (`rate_cuts = 2`) plus an `800,000 ps` `PfcPaused` event crossed `vc0_control` (`8` `vc0_control` crossings) and stretched 4-packet wire completion from `2,331,200 ps` to `3,392,245 ps`, matching the bus-disabled congested control (`3,392,245 ps`) to `0 ps` | Pass |
| `B5_shared_multi_qp_subsystem_bus_interleaves_crossings_in_strict_global_timestamp_order` | Two QPs (`qpn = 1`, `qpn = 2`) sharing one `RnicSubsystemBus` and one `PcieFabric` interleaved `34 + 34 = 68` events (`34` crossings, `648` link-flits, `3` QP alternations) in non-decreasing global timestamp order | Pass |
| `B6_quiet_counter_mode_retains_zero_events_with_identical_vc_and_xy_link_totals` | Setting `record_events = false` retained `0` stored `RnicBusEvent` objects while matching `record_events = true` across every VC and XY link counter | Pass |

## 4. Refusal Controls (`10/10`)

All ten pre-registered fail-closed controls (`R01` through `R10`) threw their
expected C++ exceptions (`std::invalid_argument` for configuration and wiring
errors `R01`..`R08`; `std::logic_error` for post-seal composition `R09` and
pre-seal or disabled-bus traffic emission `R10`).

## Reproduction

```bash
python examples/rnic_subsystem_bus_v1/run_study.py --output-dir <external-output-dir>
```
