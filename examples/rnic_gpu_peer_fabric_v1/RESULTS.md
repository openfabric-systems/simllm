# RNIC GPU-to-GPU Peer Fabric Leg v1 Results (`BACK-51`)

## Verdict: PASS (`run3`, `calibration_claim: false`)

This study closes `BACK-51` (`model the GPU-to-GPU peer leg over the fabric`) by making the architectural route decision between direct scale-up GPU interconnects (`COMP-34` and `COMP-35`) and GPUDirect PCIe peer-to-peer switch BAR transfers explicit on `GpuFabricConfig::peer_route`, landing two-leg `PcieDirection::DeviceToDevice` (`"device_to_device"`) `PostedWrite` and chronological four-stage `NonPostedRead` (`MRd` + `CplD`) scheduling on `PcieFabric`, projecting non-default `peer_route` values into `renderEffectiveHardwareConfigJson`, and coupling three-device peer staging plus RNIC GPUDirect DMA through `ComposedRnicSession -> CoarseDeviceRuntime (STRUCTURAL) -> CompletionReducer`.

## Pre-Registration and Run Ledger

- **Initial expectations-only freeze commit:** `38aaaefb4b12869b47c13299623c6bc678436c4a`
- **Final pre-implementation, pre-run expectations-only freeze commit:** `51934d35126217501a9d77dcb0785b9797221c1c` (correcting `E4`'s seven-transaction RNIC host-control sum from `676` to `472` useful bytes before any `BACK-51` build or execution)
  - `expectations.json` SHA-256: `24b534205e256a9619a301170951862895aa2fc0f1854616c548060cdb848183`
  - `expectations.md` SHA-256: `8fedfdd41579e09181b010d2eceea4c810ab94a4b234d46252e8b50e157b128e`
- **Portable command:**
  ```bash
  python3 examples/rnic_gpu_peer_fabric_v1/run_study.py --output-root "$SIMLLM_DATA_ROOT/rnic_gpu_peer_fabric_v1"
  ```
- **Complete attempt ledger (all external artifacts retained outside checkout):**
  1. `run1` (`bf94eb03`, probe binary SHA-256 `468362432fd3e394db7727e018ec5251c8bef46ad2ee3d986e5880ee315bb46a`): unscored pre-scoring abort inside `simllm_rnic_gpu_peer_fabric_probe` (`overlapping RNIC host-memory virtual allocations`) before `probe_output.json` was written because `renderRefusalControlsJson` cloned `buildSrcGpuConfig` / `buildDstGpuConfig` onto one shared `VirtualHostMemory` without separating virtual/physical base addresses across the five refusal GPUs. Fixed in `266d2236`.
  2. `run2` (`266d2236`, `probe_output.json` SHA-256 `1a84a184eabfab40bc0855fd5c6e0c01090f2ba0e1e5d8d1c68a75c9a2f86960`): `VOID` on `G5` because `run_study.py` compared `nic.memoryAccesses().size()` (`5` logical single-WQE `HostMemoryAccessRecord` entries: doorbell record, SQ ring, QPC ICM, data region, CQ ring) against `8` (the RNIC's PCIe transaction count including translation reads). Fixed in `de92e5c1`.
  3. `run3` (`de92e5c1`, probe binary SHA-256 `36dbde8c7d38765b2d96edbfc0a7d996f1c56b7ba10a3436810ed2294d359b4d`, `session_record_test` binary SHA-256 `e2430f46567ba8ce58db5a7e1171084ebb822845c049783cc2bf04551c10ef92`, `probe_output.json` SHA-256 `1a84a184eabfab40bc0855fd5c6e0c01090f2ba0e1e5d8d1c68a75c9a2f86960` byte-identical to `run2`, `scored.json` SHA-256 `477db03ab7d77355293324435c0b9df5aa7dbaedb3e8151dbbf8d67eea728ec6`): **PASS** across all evidence classes.

## Evidence Classes (Reported Separately)

### 1. Fatal Guards (`6 / 6` Unscored; All Passed)

| Guard ID | Outcome | Evidence |
|---|---|---|
| `G1_expectations_sha256_freeze_ancestry_and_external_output_root` | PASS | `38aaaefb` and `51934d35` are strict ancestors of `HEAD`; `expectations.json` and `expectations.md` match frozen SHA-256 digests; output root is external |
| `G2_native_rnic_ctest_release_werror_all_green` | PASS | `14 / 14` native Release `-Werror` CTest targets pass (`0` failures) |
| `G3_accepted_rnic_artifacts_and_back50_effective_hardware_digests_byte_identical` | PASS | All `9` tracked RNIC study CSV/JSON digests match byte for byte and live `simllm_rnic_gpu_device_test --study-csv` reproduces `fdd37c933d079aa945b9b626d21545af4acb0852ca2c203b921cc0c780a8eb9e` |
| `G4_zero_host_endpoint_charge_and_100pct_endpoint_conservation_on_peer_transfers` | PASS | Across all `24` isolated peer transfer cells (`12` `PostedWrite` + `12` `NonPostedRead`), `endpointAccounting(4000)` records `0` transactions and `0` bytes, `GPU 4002` requester and `GPU 4003` completer each conserve `100%` of `P`, and `device_to_host.modeled_link_bytes == host_to_device.modeled_link_bytes` |
| `G5_zero_mkey_mpt_mtt_translation_reads_on_gpu_peer_transfers` | PASS | Every `GpuDevice::transfer` emits `0` `QpcIcm` and `0` `MttMpt` transactions and adds `0` entries to RNIC `memoryAccesses()` (`5` single-WQE RNIC records unchanged) |
| `G6_transactional_peer_route_and_endpoint_rejections_leave_fabric_and_registry_unchanged` | PASS | Every refusal control `R1`..`R7` leaves `PcieFabric::generation()`, class and endpoint ledgers, `GpuDevice::transferRecords()`, and `VirtualHostMemory::generation()` unchanged |

### 2. Exact Oracles (`5 / 5` Passed at `0 ps` and `0 byte` Residual)

- **`E1_two_leg_pcie_p2p_posted_write_closed_form` (`12 / 12` cells, `0 ps` max residual):**
  `GPU 4002 -> GPU 4003` `PcieSwitchP2p` `PostedWrite` records `request_direction == "device_to_device"`, `requester_endpoint_id == 4002`, `completer_endpoint_id == 4003`, `completer_kind == "gpu"`, total link bytes `{560, 8960, 35840}` B (`{280, 4480, 17920}` B per direction), and exact completion timestamps `{8888, 128888, 17774, 137774, 75539, 195539, 151076, 271076, 288820, 408820, 577638, 697638}` ps across `P in {256, 4096, 16384}` B x `L in {16, 8}` Gen5 lanes x `sw_ps in {0, 120000}` ps.
- **`E2_two_leg_pcie_p2p_nonposted_read_closed_form` (`12 / 12` cells, `0 ps` max completion and first-ready residual):**
  `GPU 4002 -> GPU 4003` `PcieSwitchP2p` `NonPostedRead` (`max_outstanding_read_requests = 64`) matches `completion_ready_at_ps` `{762, 160762, 1524, 161524}` ps, `completed_at_ps` `{13902, 173902, 27804, 187804, 77506, 235221, 155011, 310441, 296881, 445456, 593761, 730910}` ps, and total link bytes `{1152, 9216, 36864}` B (`{576, 4608, 18432}` B per direction).
- **`E3_per_tlp_switch_pipelining_savings_over_unpipelined_two_hop` (`6 / 6` cells, `0 ps` max residual):**
  At `sw_ps = 0`, single-TLP `256 B` exhibits `0 ps` overlap (`8,888 == 2 * 4,444` ps at x16; `17,774 == 2 * 8,887` ps at x8), whereas per-TLP switch store-and-forward pipelining saves `{66649, 133300, 279930, 559862}` ps across `{4096, 16384}` B x `{16, 8}` Gen5 lanes relative to `2 * T_single_hop`.
- **`E4_three_device_peer_stage_plus_rnic_gpudirect_conservation_and_ttft_projection` (`4 / 4` cells, `0 ps` max residual):**
  On one shared `PcieFabric` (`Host 4000`, `RNIC 4001`, `GPU 4002`, `GPU 4003`) at `400` Gbps, `Host 4000` completes only the `7` RNIC control/metadata/CQE transactions (`472` useful bytes, `0` payload bytes), `GPU 4002` requests `P` bytes (`1` transaction), `GPU 4003` completes `2 * P` bytes (`2` transactions: P2P write + RNIC GPUDirect read), and 3-step `ComposedRnicSession -> CoarseDeviceRuntime (STRUCTURAL) -> CompletionReducer` projects:
  - `4,096 B`, Gen5 x16: `TTFT` / `TPOT` `164,954 -> 240,493 ps` (`+75,539 ps`)
  - `4,096 B`, Gen5 x8: `TTFT` / `TPOT` `247,981 -> 399,057 ps` (`+151,076 ps`)
  - `16,384 B`, Gen5 x16: `TTFT` / `TPOT` `620,948 -> 909,768 ps` (`+288,820 ps`)
  - `16,384 B`, Gen5 x8: `TTFT` / `TPOT` `914,209 -> 1,491,847 ps` (`+577,638 ps`)
- **`E5_effective_hardware_peer_route_projection_and_hash_separation` (PASS):**
  `renderEffectiveHardwareConfigJson` omits `"peer_route"` when `Disabled` (`f499b92a22810804a0dc4a99d5c6aac8776cf7a816bd314bf4291b2059c5b1c2`), emits `"pcie_switch_p2p"` (`d5667c9f5d84e96cd655a179990194de26afc7efc784cc892e60ddcbe4a3b72a`) and `"dedicated_scale_up_port"` (`d02d7acd6f19735d23974552d12177de36aca063204fadab328862b0ab5318f3`) when active, and validates identically in native C++ and Python.

### 3. Prospective Behavioral Instances (`4 / 4` Passed)

- **`B1_outstanding_read_tag_window_ladder_on_d2d_nonposted_read` (PASS):**
  On `4,096 B` (`8-MRd`) `PcieSwitchP2p` `NonPostedRead` (`Gen5 x16`, `sw_ps = 120,000`, `read_ps = 40,000`), varying `max_outstanding_read_requests` across `{1, 2, 64}` strictly decreases completion time (`1,391,216 > 705,511 > 235,221 ps`) and `waits.outstanding_read_ps` (`30,660 > 13,140 > 0 ps`).
- **`B2_switch_and_acs_path_penalties_shift_p2p_completion_monotonically` (PASS):**
  Enabling fixed `switch_path` (`+80,000 ps`) and `acs` redirect (`+150,000 ps`) penalties shifts `4,096 B` `PostedWrite` (`195,539 < 275,539 < 425,539 ps`, `16` occurrences) and `NonPostedRead` (`235,221 < 315,221 < 465,221 ps`, `8` occurrences) monotonically.
- **`B3_concurrent_p2p_and_rnic_dma_contention_on_shared_pcie_links` (PASS):**
  A `16,384 B` `GPU 4002 -> GPU 4003` `PcieSwitchP2p` `PostedWrite` at `t = 0 ps` delays an `RNIC 4001` `4,096 B` WQE posted at `t = 1,000 ps` from `165,954 ps` (`0 ps` link-queue wait) to `453,774 ps` (`287,820 ps` link-queue wait).
- **`B4_pcie_switch_p2p_crossover_against_root_complex_host_bounce` (PASS):**
  At `Gen5 x16` and `400` Gbps, zero-penalty `host_bounce` finishes `4,445 ps` earlier than `gpu_p2p_direct` (`236,048` vs `240,493 ps` at `4,096 B`; `905,323` vs `909,768 ps` at `16,384 B`, matching one `256 B` TLP switch hop), whereas Root Complex host NUMA penalty (`+25,000 ps` on `host_pinned_memory` vs `+2,000 ps` local `switch_path` on `gpu_memory`) flips the ordering so `gpu_p2p_direct` beats `host_bounce` by `41,555 ps` on `TTFT` and `TPOT` at both `4,096 B` (`444,493 < 486,048 ps`) and `16,384 B` (`1,113,768 < 1,155,323 ps`).

### 4. Refusal Controls (`8 / 8` Passed)

- `R1` (`Disabled` default refuses peer device-local transfers), `R2` (`DedicatedScaleUpPort` refuses PCIe peer transfers naming `COMP-34` and `COMP-35`), `R3` (self device-local `peer == 0` and `peer == self` refused under `PcieSwitchP2p`), `R4` (ungranted peer `GpuMemory` refused), `R5` (unattributed and torn-down peer completers refused), `R6` (`DeviceToDevice` rejected on `HostStore`, `HostPinnedMemory`, and `MmioBar`), `R7` (unattributed `(0, 0)` or host-endpoint `DeviceToDevice` rejected), and `R8` (`"disabled"`, `""`, `"nvlink_mesh"`, and `1` rejected in both C++ and Python effective-hardware readers) all passed.
