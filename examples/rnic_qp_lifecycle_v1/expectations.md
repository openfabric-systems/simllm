# BACK-11 QP Lifecycle, RNIC Pairing, and Context Placement: Pre-Registered Expectations

## Scope and Non-Claims

This study (`rnic_qp_lifecycle_v1`) pre-registers the mechanism, closed-form timelines, context-hierarchy invariants, and negative refusal controls for `BACK-11` (`docs/modules/backends.md`):

- Complete verbs Queue Pair (`QP`) state machine (`RESET`, `INIT`, `RTR`, `RTS`, `SQD` `draining` and `drained`, `SQE`, `ERR`, and `TEARDOWN`) with modeled firmware command execution time (`RST2INIT_QP`, `INIT2RTR_QP`, `RTR2RTS_QP`, `RTS2SQD_QP`, `SQD2RTS_QP`, `SQE2RTS_QP`, `2ERR_QP`, `2RST_QP`, `DESTROY_QP`).
- Protection Domain (`PD`), Memory Region (`MR`), Memory Protection Table (`MPT`), and Memory Translation Table (`MTT`) ownership backed by the landed `VirtualHostMemory` model (`QpcIcm`, `SqRing`, `RqRing`, `DataRegion`), guaranteeing that `QPC` fetches never incur per-access `MKey`, `MPT`, `MTT`, or `QueuePageList` translations while `WQE` rings (`QueuePageList`) and `MR` data buffers (`[Mkey, Mpt, Mtt]`) do.
- Explicit two-endpoint RNIC pairing over both manual out-of-band TCP (`manual_oob_tcp`) and Connection Manager (`rdma_cm` or `ib_cm`) control paths, modeling TCP connect, attribute exchange (`QPN`, 24-bit `PSN`, `GID`, `path_mtu_bytes`, `retry_cnt`, `rnr_retry`), CM events, firmware-command time, attribute-mismatch rejections (`CM_REJ`), and deterministic retry-budget timeouts. TCP serves strictly as host control plane on `RoceV2` and `InfiniBand` (`data_transport = "rdma_native_wire"`) and carries RDMA data transport only on `Iwarp` (`data_transport = "iwarp_tcp_stream"`).
- Generic three-tier context placement hierarchy (`on_die_sram`, optional `device_memory`, `host_pinned_memory`) with the CX-7 default keeping `device_memory` disabled (`on_die_sram` internal caches plus host ICM over `PcieFabric`) and modeling `QPC`, `WQE-cache`, and `MTT/MPT` cache locality as three independent LRU domains.
- Shared hardware `QP` objects across `dcqcn`, `rnic-nn`, and `rnic-cn` transport policies via an opaque `QpPolicyContext`, plus compatibility WQE ledger migration preserving strict `v1` and `v3` bookkeeping readers.
- `calibration_claim: false`: all service latencies and cache capacities in this study are synthetic mechanism verification parameters, never silicon calibration claims.

## Fatal Guards (`G1`-`G6`, Unscored)

1. `G1_provenance_and_external_output_dir`: `--output-dir` lies outside the checkout, `git status --porcelain` is empty, and `expectations.json` matches its frozen SHA-256 digest.
2. `G2_compatibility_ledger_and_host_memory_byte_locks`: `host_memory.h` (`895f1b1a...`), `host_memory.cpp` (`c0d41764...`), and `session_record.h` (`fda26b19...`) remain byte-identical, and legacy session/bookkeeping readers continue to accept compatibility records unchanged.
3. `G3_native_rnic_werror_release_ctest`: `simllm_rnic` compiles in `Release` mode with `-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON` and passes every CTest target.
4. `G4_cx7_middle_device_memory_tier_disabled_by_default`: default CX-7 placement keeps `device_memory.enabled == false` with zero middle-tier bytes or hits.
5. `G5_qpc_fetch_never_takes_mkey_mpt_mtt_translation`: every `QpcIcm` fetch through `VirtualHostMemory` records zero `MKey`, `MPT`, `MTT`, and `QueuePageList` translation stages.
6. `G6_tcp_role_roce_ib_control_only_vs_iwarp_data_transport`: `RoceV2` and `InfiniBand` set `tcp_carries_data_plane = false`, while `Iwarp` sets `tcp_carries_data_plane = true`.

## Exact Oracles (`E1`-`E8`)

- `E1`: Full `RESET -> INIT (3000 ps) -> RTR (5000 ps) -> RTS (7000 ps) -> SQD draining (12000 ps) -> SQD drained (13500 ps) -> RTS (16000 ps) -> SQE (18000 ps) -> RTS (21000 ps) -> ERR (24000 ps, 3 flushed WQEs) -> TEARDOWN (27000 ps, 0 live allocations)` timeline at `fw_cmd_service_ps = 2000`.
- `E2`: Two-endpoint pairing timelines at `control_one_way_ps = 5000`, `fw_cmd_service_ps = 2000`, `tcp_attr_serialize_ps = 1000`:
  - `roce_manual_oob_tcp`: parallel `RST2INIT` `[0, 2000]`, TCP 3-way handshake `[0, 15000]`, bidirectional attribute exchange `[15000, 21000]`, parallel `INIT2RTR` + `RTR2RTS` `[21000, 25000]` (`both_rts_at_ps = 25000`, `10` control events, `tcp_carries_data_plane = false`).
  - `roce_rdma_cm`: `addr_resolved (5000) -> route_resolved (10000) -> initiator RST2INIT (12000) -> cm_req (17000) -> responder RST2INIT+INIT2RTR (21000) -> cm_rep (26000) -> initiator INIT2RTR+RTR2RTS (30000) -> cm_rtu (35000) -> responder RTR2RTS + established (37000)`.
  - `iwarp_rdma_cm`: `both_rts_at_ps = 37000` with `data_transport = "iwarp_tcp_stream"` and `tcp_carries_data_plane = true`.
- `E3`: Failed pairing (`path_mtu_bytes` mismatch `4096` vs `2048` rejected via `CM_REJ` at `22000 ps`, leaving `ep0 = "init"`, `ep1 = "reset"`) and unresponsive peer timeout (`cm_retry_timeout_ps = 20000`, `max_cm_retries = 3`, `4` attempts timing out at `12000 + 4 * 20000 = 92000 ps`).
- `E4`: `PD` + `QP` (`QpcIcm`, `SqRing`, `RqRing`) + two `MR`s (`16 KiB` = `4` `4 KiB` MTTs, `32 KiB` = `8` `4 KiB` MTTs) = `5` live `VirtualHostMemory` allocations (`2` MPTs, `12` MTTs), dropping to `4` (`1` MPT, `8` MTTs) after deregistering `MR 1` and `0` (`5` registration, `5` teardown events) after full teardown.
- `E5`: Cold vs warm vs cross-domain churn across independent `QpcCache`, `WqeCache`, and `MptMttCache` (`2` entries each, `20 ps` SRAM hit): cold `QpcIcm` (`[]` stages), `SqRing` (`["queue_page_list"]`), `DataRegion` (`["mkey", "mpt", "mtt"]`); warm `0` extra metadata/ICM PCIe reads; `3`-QP churn evicts `1` QPC entry while causing `0` `MptMttCache` evictions.
- `E6`: CX-7 default (`on_die_sram` = `1`, `device_memory` disabled) vs explicit 3-tier (`device_memory` = `4` at `120 ps`): evicted `QP 1` re-access hits host ICM over PCIe under CX-7 default (`0` middle-tier hits) and hits `device_memory` at `120 ps` (`0` extra host ICM reads) when enabled.
- `E7`: Identical hardware `QP` attributes paired under `dcqcn`, `rnic-nn`, and `rnic-cn` opaque `QpPolicyContext` tokens produce `1` unique canonical hardware QPC SHA-256 across `3` distinct policy tokens, all reaching `RTS` at `25000 ps`.
- `E8`: Migrating a `4`-WQE compatibility ledger preserves `100%` `v1` reader and `v3` `BookkeepingLedger` round-trip equivalence while attaching `QP` lifecycle context (`state = "rts"`).

## Prospective Behavioral Sweeps (`B1`-`B6`) and Refusal Controls (`R1`-`R10`)

Two-axis and multi-point behavioral sweeps test QPC working-set thrash (`N in {2, 4, 8, 16}` over capacity `4`, `B1`), MR `4 KiB` page stride (`{1, 4, 16}` pages over capacity `2`, `B2`), control-plane RTT (`{2000, 10000, 50000} ps` across `manual_oob_tcp` vs `rdma_cm`, `B3`), CM retry budget (`{0, 1, 3, 7}` retries at `15000 ps`, `B4`), strict three-tier latency ordering (`sram < device_memory < host_icm`, `B5`), and cross-domain cache non-interference (`B6`). Ten refusal controls (`R1`-`R10`) verify fail-closed rejection of illegal QP state hops, pre-`RTS` sends, cross-`PD` MR access, live-object `PD` destruction, disabled middle-tier placement, TCP data transport on RoCE/IB, out-of-range 24-bit `PSN` or retry counts, invalid `MTU` or zero `dest_qpn`, `MKey`-bearing `QPC` allocations, and cross-family RoCE-vs-iWARP pairing.
