# BACK-11 QP Lifecycle, RNIC Pairing, and Context Placement: Results

## Verdict

- **Verdict:** `PASS` (`calibration_claim: false`)
- **Fatal guards:** `6 / 6` passed (`G1`-`G6`)
- **Exact oracles:** `8 / 8` passed (`E1`-`E8`, `0 ps` and `0` count residual on first scored run `run1`)
- **Prospective behavioral instances:** `6 / 6` passed (`B1`-`B6`, scored separately and never summed with guards, exact oracles, or refusal controls)
- **Refusal controls:** `10 / 10` passed (`R1`-`R10`)
- **Task closure:** Closes `BACK-11` in [backends.md](../../docs/modules/backends.md) and [task-ledger.json](../../docs/task-ledger.json).

## Pre-Registration and Run Provenance

1. **Expectations freeze commit (prior to implementation and execution):**
   - Commit: `1a758b37`
   - `expectations.json` SHA-256: `0478d9c1ecfbd7775bf834d9375f29a4af0e103666b18947d32f017bdaccaccd`
   - Both [expectations.json](expectations.json) and [expectations.md](expectations.md) remained byte-identical across implementation and execution (`git diff 1a758b37 -- examples/rnic_qp_lifecycle_v1/expectations.*` empty).
2. **Implementation commit:**
   - `ef35ba5a`: Native C++17 `QpLifecycleSession` (`simllm/rnic/qp_lifecycle.h`, `src/qp_lifecycle.cpp`), native CTest suite (`simllm_rnic_qp_lifecycle_test`), native probe (`simllm_rnic_qp_lifecycle_probe`), Python unit tests (`tests/test_rnic_qp_lifecycle.py`), and study harness (`examples/rnic_qp_lifecycle_v1/run_study.py`).
3. **Run-attempt disclosure (external directory under `$SIMLLM_DATA_ROOT`):**
   - `run1` (at `ef35ba5a474a30e159daf43ea6293f5100a1939b`, `git_dirty: false`, first and only scored run, recorded in [results.json](results.json)): `PASS` across all `6/6` fatal guards, `8/8` exact oracles, `6/6` prospective behavioral instances, and `10/10` refusal controls.
   - Compiled Release `-Werror` binary SHA-256 digests (`run1`, temporary CMake build tree removed after digest capture):
     - `simllm_rnic_qp_lifecycle_test`: `58cfbbc9092ac30a0c4d00b17d2e5f32aae173270f8cc4098798c95578ea2ea0`
     - `simllm_rnic_qp_lifecycle_probe`: `417c3212ce5fd748e78940a5fb0b33a58d465e57bbb0730b881beef8445ec0b4`

Portable invocation:

```bash
source .env.local.sh
PYTHONPATH=. "$SIMLLM_VLLM_PYTHON" -m examples.rnic_qp_lifecycle_v1.run_study \
  --output-dir "$SIMLLM_DATA_ROOT/rnic_qp_lifecycle_v1/run1"
```

## Fatal Guards (`6 / 6` Held, Unscored)

| Guard | Requirement | Observed | Status |
|---|---|---|---|
| `G1` | External `--output-dir`, clean git checkout, frozen `expectations.json` SHA-256 | `git_dirty = false`, `0478d9c1...` verified | Held |
| `G2` | `host_memory.h`, `host_memory.cpp`, and `session_record.h` SHA-256 byte-locks + `v1` and `v3` compatibility ledger round-trip | All 3 SHA-256 digests (`895f1b1a...`, `c0d41764...`, `fda26b19...`) and both `v1` and `v3` checks exact | Held |
| `G3` | Native `simllm_rnic` Release build with `-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON` and full CTest pass | `15 / 15` CTest targets passed (`0.12 s`) | Held |
| `G4` | CX-7 default disables middle `device_memory` tier (`0` capacity, `0` hits) | Verified across every default-profile session | Held |
| `G5` | `QpcIcm` fetch through `VirtualHostMemory` never takes `MKey`, `MPT`, `MTT`, or `QueuePageList` translation stages | `translation_stages == []` on every `QpcIcm` access | Held |
| `G6` | TCP serves strictly as control plane on `RoceV2` and `InfiniBand` and carries RDMA data transport only on `Iwarp` | `tcp_carries_data_plane == false` on RoCEv2/IB, `true` on iWARP | Held |

## Exact Oracles (`8 / 8` Passed)

- **`E1` (QP state machine and firmware command timeline):** `RESET -> INIT (3000 ps, recv=true, send=false) -> RTR (5000 ps) -> RTS (7000 ps, send=true) -> SQD draining (12000 ps) -> SQD drained (13500 ps) -> RTS (16000 ps) -> SQE (18000 ps) -> RTS (21000 ps) -> ERR (24000 ps, 3 flushed WQEs) -> TEARDOWN (27000 ps, 0 live allocations)`.
- **`E2` (Two-endpoint manual out-of-band TCP vs `rdma_cm` pairing):**
  - `roce_manual_oob_tcp`: TCP connected at `15000 ps`, bidirectional attribute exchange at `21000 ps`, both QPs in `RTS` at `25000 ps` (`10` control events, `data_transport = "rdma_native_wire"`, `tcp_carries_data_plane = false`).
  - `roce_rdma_cm`: `["addr_resolved", "route_resolved", "cm_req", "cm_rep", "cm_rtu", "established"]`, initiator `RTS` at `30000 ps`, both `RTS` at `37000 ps` (`tcp_carries_data_plane = false`).
  - `iwarp_rdma_cm`: both `RTS` at `37000 ps` with `data_transport = "iwarp_tcp_stream"` and `tcp_carries_data_plane = true`.
- **`E3` (Failed and timed-out pairing):** `path_mtu_bytes` mismatch (`4096` vs `2048`) rejected via `CM_REJ` at `22000 ps` (`ep0 = "init"`, `ep1 = "reset"`); unresponsive responder timed out after `4` attempts (`max_cm_retries = 3`, `cm_retry_timeout_ps = 20000`) at `92000 ps`.
- **`E4` (`PD`, `MR`, `MPT`, and `MTT` ownership over `VirtualHostMemory`):** `1 QP` (`QpcIcm`, `SqRing`, `RqRing`) + `2 MRs` (`16 KiB` = `4` MTTs, `32 KiB` = `8` MTTs) registered `5` live allocations (`2` MPTs, `12` MTTs), dropped to `4` (`1` MPT, `8` MTTs) on `MR 1` deregistration, and reached `0` (`5` registration, `5` teardown lifecycle events) after `QP` and `MR 2` teardown.
- **`E5` (Independent `QPC`, `WQE-cache`, and `MTT/MPT` cache locality):** Cold `QpcIcm` took `[]` translation stages, cold `SqRing` took `["queue_page_list"]`, cold `DataRegion` took `["mkey", "mpt", "mtt"]`; warm hits took `20 ps` with `0` extra metadata/ICM PCIe reads; `3`-QP churn evicted `1` `QpcCache` entry with `0` `MptMttCache` evictions.
- **`E6` (Three-tier context placement: CX-7 default vs optional `device_memory`):** Evicted `QP 1` re-access hit host ICM over PCIe under CX-7 default (`0` middle-tier hits) and hit `device_memory` at `120 ps` (`0` extra host ICM reads) when `device_memory` was explicitly enabled.
- **`E7` (Shared hardware `QP` across `dcqcn`, `rnic-nn`, and `rnic-cn`):** All three policy bindings shared `1` identical `hardware_qpc_sha256` across `3` distinct opaque `policy_context_token`s and reached `RTS` at `25000 ps`.
- **`E8` (Compatibility ledger migration):** Migrated `4`-WQE compatibility record (`qpn = 19`, `state = "rts"`) passed strict `v1` `rnic_bookkeeping_projection_from_json` and `v3` `BookkeepingLedger` JSON round-trip with zero drift.

## Prospective Behavioral Relations (`6 / 6` Passed) and Refusal Controls (`10 / 10` Passed)

- `B1` (`0` post-warmup misses for `N <= 4` QPs over `4`-entry `QpcCache`, strictly rising misses and latency at `N = 8 < N = 16`), `B2` (`{1, 4, 16}` `4 KiB` MR page-stride `MttMpt` PCIe scaling), `B3` (monotonic control-RTT scaling across `{2000, 10000, 50000} ps` with `manual_oob_tcp < rdma_cm`), `B4` (`+15000 ps` linear CM retry-budget timeout scaling across `{0, 1, 3, 7}`), `B5` (`20 ps < 120 ps < host_icm_ps` three-tier latency ordering), and `B6` (cross-domain `QpcCache` vs `MptMttCache` non-interference) all passed.
- All ten refusal controls (`R1`-`R10`) rejected invalid transitions, pre-`RTS` sends, cross-`PD` or flag-missing MRs, live-object `PD` deallocation, disabled middle-tier placement, TCP data plane on RoCE and IB, out-of-range 24-bit `PSN` or retry counts, invalid `MTU` or zero `dest_qpn`, `MKey` or GPU-memory `QpcIcm` allocations, and cross-family RoCE-vs-iWARP pairing.
