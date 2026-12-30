# RNIC GPU-to-GPU Peer Fabric Leg v1 Expectations (`BACK-51`)

## Scope and Architectural Route Decision

This pre-registered study qualifies `BACK-51` (`model the GPU-to-GPU peer leg over the fabric`) in `simllm::rnic` and `simllm.backends.rnic_records`.

- **Explicit route boundary (`PcieFabric` vs `COMP-34` / `COMP-35`):**
  1. Direct scale-up GPU interconnects (NVLink, xGMI, UALink) never traverse the PCIe fabric; they are owned by `simllm.compute.gpu_device` and `simllm.compute.gpu_packet_port` (`COMP-34`, `COMP-35`). Declaring `GpuPeerFabricRoute::DedicatedScaleUpPort` on `GpuFabricConfig::peer_route` records that hardware topology in the effective-hardware snapshot while failing closed (`std::invalid_argument`) if any caller attempts to submit a peer device-local transfer onto `PcieFabric`.
  2. Default `GpuPeerFabricRoute::Disabled` remains the identity off-path: any peer device-local transfer continues to fail closed (`std::invalid_argument`), and `renderEffectiveHardwareConfigJson` omits `"peer_route"` so every accepted `BACK-10`, `BACK-19`, `BACK-20`, `BACK-46`, and `BACK-50` artifact and SHA-256 digest stays byte-for-byte identical.
  3. Explicit `GpuPeerFabricRoute::PcieSwitchP2p` models GPUDirect PCIe peer-to-peer BAR transfers across the shared `PcieFabric` under a dedicated direction `PcieDirection::DeviceToDevice` (`"device_to_device"`):
     - **PostedWrite (`MWr`):** Each TLP fragment serializes upstream from the requester endpoint on `DeviceToHost` (`posted_headers`, `posted_data`), traverses the peer device-local `PciePathConfig` (`base_latency_ps` + `switch_path` / `acs` / `gpu_direct` analytical penalties), serializes downstream into the completer endpoint on `HostToDevice` (`posted_headers`, `posted_data`), and becomes visible after `posted_write_visibility_latency_ps`.
     - **NonPostedRead (`MRd` + `CplD`):** Up to `max_outstanding_read_requests` (and `completion_buffer_bytes`) `MRd` fragments pipeline upstream from the requester (`DeviceToHost`), traverse the switch path, and enter the completer (`HostToDevice`); after `read_completion_latency_ps`, each `CplD` packet traverses upstream from the completer (`DeviceToHost`) and downstream into the requester (`HostToDevice`), releasing the outstanding-read tag and completion buffer on final arrival.
     - **Endpoint conservation without touching the host:** `PcieEndpointAttribution{requester_gpu_ep, completer_gpu_ep}` charges `100%` of useful and transferred bytes to the two peer device endpoints while `endpointAccounting(host_endpoint_id)` stays at `0` transactions and `0` bytes.

No silicon calibration claim is made (`calibration_claim: false`).

## Fatal Guards (`G1`..`G6`, Unscored; Any Failure Voids the Run)

- **`G1_expectations_sha256_freeze_ancestry_and_external_output_root`:** An expectations-only commit freezing `.gitattributes`, `expectations.json`, and `expectations.md` is a strict ancestor of `HEAD`, both frozen files match their SHA-256 digests, and `--output-root` is outside the repository tree.
- **`G2_native_rnic_ctest_release_werror_all_green`:** Full Release `-Werror` native `ctest` under `simllm/backends/rnic` passes all tests (`>= 14`).
- **`G3_accepted_rnic_artifacts_and_back50_effective_hardware_digests_byte_identical`:** All `9` tracked RNIC baseline artifacts in `expectations.json:frozen_artifact_sha256` match byte for byte, live `examples/rnic_gpu_endpoint_v1/run_study.py --check` reproduces all `8` rows, and `effectiveHardwareConfigSha256` with `peer_route == Disabled` matches pre-`BACK-51` byte for byte.
- **`G4_zero_host_endpoint_charge_and_100pct_endpoint_conservation_on_peer_transfers`:** Across every isolated GPU-to-GPU P2P cell, `endpointAccounting(4000)` records `0` transactions and `0` bytes in both `requester` and `completer`, `attributedRequesterTransactions == attributedCompleterTransactions == total.transactions`, `attributedUsefulBytes == total.useful_bytes`, and `device_to_host.modeled_link_bytes == host_to_device.modeled_link_bytes`.
- **`G5_zero_mkey_mpt_mtt_translation_reads_on_gpu_peer_transfers`:** Every `GpuDevice::transfer` emits `0` `QpcIcm` and `0` `MttMpt` transactions and `0` RNIC `memoryAccesses()`.
- **`G6_transactional_peer_route_and_endpoint_rejections_leave_fabric_and_registry_unchanged`:** Every refusal control `R1`..`R7` leaves `PcieFabric::generation()`, shared caller clock, class/endpoint counters, and `VirtualHostMemory::generation()` untouched.

## Exact Oracles (`E1`..`E5`, `0 ps` / `0 byte` Residual)

- **`E1_two_leg_pcie_p2p_posted_write_closed_form`:** `12` cells (`P in {256, 4096, 16384}` B x `L in {16, 8}` Gen5 lanes x `sw_ps in {0, 120000}` ps) match `{8888, 128888, 17774, 137774, 75539, 195539, 151076, 271076, 288820, 408820, 577638, 697638}` ps and total link bytes `{560, 8960, 35840}` B (`280`, `4480`, `17920` B per direction) with `request_direction == "device_to_device"`, `requester == 4002`, `completer == 4003`, `completer_kind == "gpu"`.
- **`E2_two_leg_pcie_p2p_nonposted_read_closed_form`:** `12` cells (`P in {512, 4096, 16384}` B x `L in {16, 8}` Gen5 lanes x `(sw_ps, read_ps) in {(0, 0), (120000, 40000)}` ps) match `completion_ready_at_ps` `{762, 160762, 1524, 161524}` ps, `completed_at_ps` `{13902, 173902, 27804, 187804, 77506, 235221, 155011, 310441, 296881, 445456, 593761, 730910}` ps, and total link bytes `{1152, 9216, 36864}` B.
- **`E3_per_tlp_switch_pipelining_savings_over_unpipelined_two_hop`:** At `sw_ps = 0`, single-TLP `256 B` P2P write has `0 ps` overlap (`2 * T_single_hop`), whereas multi-TLP switch pipelining saves `{66649, 133300, 279930, 559862}` ps across `{4096, 16384}` B x `{16, 8}` lanes.
- **`E4_three_device_peer_stage_plus_rnic_gpudirect_conservation_and_ttft_projection`:** Across `4` three-device DMA cells (`GPU 4002 -> GPU 4003` `PcieSwitchP2p` write followed by `RNIC 4001` GPUDirect read from `GPU 4003` at `400` Gbps), Host `4000` serves only `7` control transactions (`676` useful bytes, `0` payload bytes), `GPU 4003` completes `2 * P` useful bytes (`2` transactions), and 3-step `ComposedRnicSession -> CoarseDeviceRuntime (STRUCTURAL) -> CompletionReducer` projects `TTFT(gpu_p2p_direct) - TTFT(gpu_direct) == TPOT(gpu_p2p_direct) - TPOT(gpu_direct) == T_p2p(P, L)` at `0 ps` residual.
- **`E5_effective_hardware_peer_route_projection_and_hash_separation`:** `peer_route` is omitted when `Disabled`, projected when `PcieSwitchP2p` or `DedicatedScaleUpPort`, yields `3` distinct SHA-256 digests, and validates identically in C++ and Python.

## Prospective Behavioral Relations (`B1`..`B4`)

- **`B1_outstanding_read_tag_window_ladder_on_d2d_nonposted_read`:** `max_outstanding_read_requests` `{1, 2, 64}` on `4096 B` `PcieSwitchP2p` `NonPostedRead` (`sw_ps = 120,000`, `read_ps = 40,000` ps) yields `1,391,216 > 705,511 > 235,221` ps and `waits.outstanding_read_ps` `30,660 > 13,140 > 0` ps.
- **`B2_switch_and_acs_path_penalties_shift_p2p_completion_monotonically`:** Fixed `switch_path` (`+80,000 ps`) and `acs` (`+150,000 ps`) penalties strictly shift `4096 B` `PostedWrite` and `NonPostedRead` completion times with `16` and `8` recorded occurrences respectively.
- **`B3_concurrent_p2p_and_rnic_dma_contention_on_shared_pcie_links`:** Concurrent `16,384 B` `GPU 4002 -> GPU 4003` `PcieSwitchP2p` write at `t = 0` delays an `RNIC 4001` `4,096 B` WQE posted at `t = 1,000 ps` with positive `link_queue_ps`.
- **`B4_pcie_switch_p2p_crossover_against_root_complex_host_bounce`:** At Gen5 x16 and `400` Gbps, zero-penalty `host_bounce` finishes `4,445 ps` ahead of `gpu_p2p_direct` (1 fewer `256 B` TLP hop), whereas Root Complex NUMA/DDIO penalties (vs `+25,000 ps` per fragment on `host_pinned_memory` vs `+2,000 ps` per fragment local `switch_path`) flip the ordering so `gpu_p2p_direct` achieves strictly lower `TTFT` and `TPOT` at both `4,096 B` and `16,384 B`.

## Refusal Controls (`R1`..`R8`)

- **`R1`:** Default `Disabled` `peer_route` refuses peer device-local transfers (`std::invalid_argument`).
- **`R2`:** `DedicatedScaleUpPort` `peer_route` refuses peer device-local transfers on `PcieFabric`, naming the dedicated scale-up peer port (`COMP-34` and `COMP-35`) boundary.
- **`R3`:** Self device-local transfer (`peer == 0` or `peer == self.device_owner_id`) is refused even when `peer_route == PcieSwitchP2p`.
- **`R4`:** Ungranted peer `GpuMemory` region is refused under `PcieSwitchP2p`.
- **`R5`:** Detached/torn-down peer GPU completer or unattributed peer owner (`endpoint_id == 0`) is refused under `PcieSwitchP2p`.
- **`R6`:** `PcieDirection::DeviceToDevice` on `PcieOperation::HostStore` or on a `HostPinnedMemory` or `MmioBar` path is refused by `PcieFabric`.
- **`R7`:** `PcieDirection::DeviceToDevice` without endpoint attribution `(0, 0)` or naming `host_endpoint_id` as requester or completer is refused by `PcieFabric`.
- **`R8`:** `"peer_route": "disabled"`, blank, integer, or unknown `peer_route` values in effective-hardware JSON are rejected by both C++ `validateEffectiveHardwareConfigJson` and Python `parse_effective_hardware_json`.
