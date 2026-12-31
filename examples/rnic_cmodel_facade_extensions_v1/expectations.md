# Pre-registered expectations: RNIC golden C-model in-flight packet window, exact RoCEv2 headers, and host-memory access facade (`BACK-63`, `BACK-65`, `BACK-67`)

Study ID: `rnic_cmodel_facade_extensions_v1`
Tasks: `BACK-63`, `BACK-65`, `BACK-67`
Calibration claim: `false` (C-facade and IEEE 1800-2017 SystemVerilog DPI-C boundary extensions for in-flight packet occupancy and limits, opt-in exact per-packet RoCEv2 wire-header accounting plus `ANOM-02` two-SGE `512 B` `SEND` segmentation, and read-only `HostMemoryAccessRecord` ledger iteration plus `MttMpt` and `QpcIcm` metadata transaction accounting; no new silicon campaign is claimed).

## Scope

1. **In-flight packet occupancy and per-scenario window limits (`BACK-63`):** expose `tx_inflight_packets` on `rnic_cm_counter_set` and `rnic_dpi_counter_set` (bringing the named counter table to `69` total counters: `26` device/TX counters plus `43` NIC/RX/CC counters), export `rnic_cm_counter_count`, `rnic_cm_counter_name`, and `rnic_cm_counter` on the C facade in parity with `rnic_dpi_counter_count` and `rnic_dpi_counter_by_name`, and make `(max_inflight_wqes, max_inflight_bytes, max_inflight_packets)` settable per scenario through both `rnic_cm_config` / `rnic_dpi_config` and `rnic_cm_set_inflight_limits` / `rnic_dpi_set_inflight_limits` while keeping default slice-B/C/D rows byte-for-byte unchanged.
2. **Opt-in exact per-packet RoCEv2 header accounting and `ANOM-02` packetizer rule (`BACK-65`):** add `exact_wire_headers` to `RnicHwProfile`, `rnic_cm_profile`, and `rnic_dpi_profile_params` (default `0` or off, preserving the flat `64 B` charge and preset profile hashes). When enabled, charge exact RoCEv2 wire framing (`Ethernet 14 B + IPv4 20 B + UDP 8 B + BTH 12 B + ICRC 4 B + FCS 4 B = 62 B` base, plus `16 B` `RETH` on the first/only `RDMA_WRITE` packet, `8 B` `DETH` on `UD` datagrams, and `4 B` `ImmDt` on the last/only packet with immediate data), and apply the `ANOM-02` packetizer segmentation rule on `2`-SGE `1,024 B` (`2 x 512 B`) RC `SEND` WQEs, closing the `REF-5` and `REF-10` wire-byte gaps to `0 B`.
3. **Read-only host-memory access ledger and metadata transaction accounting (`BACK-67`):** export additive host-memory endpoint creation, data-region WQE posting, read-only indexed iteration over `HostMemoryAccessRecord` (`Mkey`, `Mpt`, `Mtt`, `QueuePageList`, allocation ID, `MKey`, `page_index`, `client_id`, `client_token`, and transaction IDs), and `MttMpt` / `QpcIcm` metadata PCIe transaction accounting across both the C facade and the DPI-C shim.

## Registered evidence classes

All quantitative expectations, fatal guards (`G1..G6`), exact oracles (`E1..E5`), prospective behavioral instances (`B1..B6`), and fail-closed refusal controls (`R1..R8`) are frozen in [expectations.json](expectations.json) prior to implementation and execution, and scored in separate classes without summing across classes.
