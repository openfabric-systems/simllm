# BACK-9 Structural RDMA Work Queues, Standalone CQs, and Bookkeeping v3 Reconciliation: Results

## Verdict

- **Verdict:** `PASS` (`calibration_claim: false`)
- **Fatal guards:** `6 / 6` passed (`G1`-`G6`)
- **Exact oracles:** `8 / 8` passed (`E1`-`E8`, `0 ps` and `0 byte` residual)
- **Prospective behavioral instances:** `6 / 6` passed (`B1`-`B6`, scored separately and never summed with guards, exact oracles, or refusal controls)
- **Refusal controls:** `10 / 10` passed (`R1`-`R10`)
- **Task closure:** Closes `BACK-9` in [backends.md](../../docs/modules/backends.md) and [task-ledger.json](../../docs/task-ledger.json).

## Pre-Registration and Run Provenance

1. **Expectations freeze commit (prior to implementation and execution):**
   - Commit: `9ecfef96`
   - `expectations.json` SHA-256: `e2da96e3efbd2067436654ddef5a9576a37362fe1058f50e2e8d32001fb146e7`
   - Both [expectations.json](expectations.json) and [expectations.md](expectations.md) remained byte-identical across implementation and all study executions (`git diff 9ecfef96 -- examples/rdma_work_queue_v1/expectations.*` empty).
2. **Implementation commits:**
   - `42c0cfdc`: Native C++17 `RdmaWorkQueueSession` (`simllm/rnic/rdma_work_queue.h`, `src/rdma_work_queue.cpp`), native CTest suite (`simllm_rnic_rdma_work_queue_test`), native probe (`simllm_rnic_rdma_wq_registry_probe`), Python `simllm-rnic-bookkeeping-v2` reader and `project_rnic_bookkeeping_to_ledger` reconciliation into `simllm-request-bookkeeping-v3`, unit tests (`tests/test_rdma_work_queue.py`), and study harness (`examples/rdma_work_queue_v1/run_study.py`).
   - `4164ba34`: Three-line JSON serializer fix in `tools/rdma_wq_registry_probe.cpp` omitting the responder-only `"imm_data"` field when serializing non-responder requester CQEs in `E2` (`cq20_entries[1]`, `wr_id = 3001`), matching the frozen `E2` dictionary shape without altering any native `RdmaWorkQueueSession` timing, CQE bitmask, or state.
3. **Full run-attempt disclosure (external directory under `$SIMLLM_DATA_ROOT`):**
   - `run1` (at `42c0cfdc`, preserved unscored/failed artifact): `6/6` fatal guards, `6/6` behavioral instances, and `10/10` refusal controls passed, while `exact_oracles` scored `7/8` (`FAIL`) solely because `rdma_wq_registry_probe.cpp` emitted `"imm_data": 0` on requester CQE `cq20_entries[1]` (`is_responder: false`, `wr_id: 3001`), whereas frozen `E2` omits `imm_data` on requester CQEs. Every timestamp, CQE sequence, byte count, and all 11 `v2 -> v3` ledger round-trips were already exact in `run1`.
   - `run2` (at `4164ba34a3541f0a5b9786ae890ed67deedfa6b5`, `git_dirty: false`, recorded in [results.json](results.json)): `PASS` across all `6/6` fatal guards, `8/8` exact oracles, `6/6` behavioral instances, and `10/10` refusal controls.
   - Compiled Release `-Werror` binary SHA-256 digests (`run2`, temporary CMake build tree removed after digest capture):
     - `simllm_rnic_wq_probe`: `1bcce2bbc6a60e90ea28220609e5c316a4ff242e65582c05c189de16ba4c2a65`
     - `simllm_rnic_rdma_work_queue_test`: `f3b02b2c647f67b50ed50c0d2712c37c6352ee70ec285aab3ee344754ca6b399`
     - `simllm_rnic_rdma_wq_registry_probe`: `88b9fcd623afb21c77d59122e055a7bdaa7efb4b1a79828ba5d0837d93d01c7e`

 Portable invocation:

```bash
source .env.local.sh
PYTHONPATH=. "$SIMLLM_VLLM_PYTHON" -m examples.rdma_work_queue_v1.run_study \
  --output-dir "$SIMLLM_DATA_ROOT/rdma_work_queue_v1/run2"
```

## Fatal Guards (`6 / 6` Held, Unscored)

| Guard | Requirement | Observed | Status |
|---|---|---|---|
| `G1` | External `--output-dir`, clean git checkout, frozen `expectations.json` SHA-256 | `git_dirty = false`, `e2da96e3...` verified | Held |
| `G2` | Legacy single-SQ `work_queue.{h,cpp}` and `wq_probe.cpp` SHA-256 byte-locks + baseline `posted=8, doorbells=2, delivered=8, cqes=2, reclaimed=8, jct_ps=2040` | All 3 SHA-256 digests (`826caa81...`, `1dd59bb8...`, `06898337...`) and all 6 baseline counters exact | Held |
| `G3` | Native `simllm_rnic` Release build with `-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON` and full CTest pass | `15 / 15` CTest targets passed (`0.11 s`) | Held |
| `G4` | `ibverbs_entry_at_ps` stays `null` unless capture-supplied; `derived_start_latency_ps == first_packet_at_ps - (ibverbs_entry_at_ps ?? posted_at_ps)` | Verified across every WQE in every cell | Held |
| `G5` | Standalone CQ conservation (`title + mini == logical_visible`, `logical_visible - logical_polled == visible_depth <= cq_depth`) and `SQ/RQ/SRQ` ring occupancy conservation | Verified at every cell boundary | Held |
| `G6` | Exact 1-to-1 reconciliation from native `simllm-rnic-bookkeeping-v2` (and legacy `v1`) into `BookkeepingLedger` `simllm-request-bookkeeping-v3` JSON round-trip | `11 / 11` v2 session projections + `1 / 1` legacy v1 projection reconciled with `0` drift | Held |

## Exact Oracles (`8 / 8` Passed)

- **`E1` (`WQEBB` and inline encoding):**
  - `send_zero_0b`: `16 B`, `1 WQEBB`, `wqe_fetch_ps = 100`, `payload_dma_ps = 0`, `admitted_at_ps = 660`.
  - `send_sge_256b_2sge`: `48 B`, `1 WQEBB`, `wqe_fetch_ps = 100`, `payload_dma_ps = 200`, `admitted_at_ps = 860`.
  - `send_inline_32b`: `64 B`, `1 WQEBB`, `wqe_fetch_ps = 100`, `payload_dma_ps = 0`, `admitted_at_ps = 660`.
  - `send_inline_128b` (`SendWithImm`): `160 B`, `3 WQEBBs`, `wqe_fetch_ps = 300`, `payload_dma_ps = 0`, `admitted_at_ps = 860`.
  - `rdma_read_8192b_4sge`: `96 B`, `2 WQEBBs`, `wqe_fetch_ps = 200`, `payload_dma_ps = 0`, `admitted_at_ps = 760`.
  - `atomic_cas_8b`: `64 B`, `1 WQEBB`, `wqe_fetch_ps = 100`, `payload_dma_ps = 0`, `admitted_at_ps = 660`.
- **`E2` (Many-WQ standalone CQ sharing, `RQ` matching, and one-sided no-`RQ`):**
  - Two initiator `SQ`s (`sq_id = 1, 2`, `qpn = 101, 102`) shared standalone `cq_id = 10` (`cqe_sequence = 1, 2`, `visible_at_ps = 1450, 1550`, `valid_byte_count = false`).
  - Responder `RQ` (`rq_id = 1`, `qpn = 201`) and local initiator `SQ` (`sq_id = 3`, `RDMA_WRITE` `wr_id = 3001`) shared standalone `cq_id = 20` (`cqe_sequence = 1, 2, 3` at `visible_at_ps = 1450, 1500, 1550`), recording `rx_match_count = 2`, exact responder `byte_count` (`1024`, `2048`), `imm_data = 0xABCD0001` (`2882338817`) on `wr_id = 9001`, and zero `RQ` consumption on one-sided `RDMA_WRITE`.
- **`E3` (`SRQ` dynamic `QP` matching, low-watermark limit event, and `RNR` on exhaustion):**
  - Unbound `SRQ` receives matched dynamically to `matched_qpns = [302, 301, 302]`; the one-shot `SRQ` low-watermark limit (`lwm_limit = 1`) fired once at `1200 ps`, and a fourth unsignaled `SEND` against the exhausted `SRQ` emitted a mandatory error CQE (`status = "rnr_retry_exceeded"`, `syndrome = 19`).
- **`E4` (Send fence serialization and first-packet start latency):**
  - Unsignaled `RDMA_READ` (`wqe1`, `ibverbs_entry_at_ps = 80`, `posted_at_ps = 100`) admitted at `275 ps`, issued its first packet at `300 ps` (`derived_start_latency_ps = 220 ps`), and retired at `2275 ps`.
  - Fenced `SEND` (`wqe2`, `ibverbs_entry_at_ps = null`, `wqe_fetch_end_at_ps = 350`) waited in `awaiting_fence` until `wqe1` retired at `2275 ps`, admitting at `2300 ps` and issuing its first packet at `2325 ps` (`derived_start_latency_ps = 2225 ps`).
- **`E5` (All three unsignaled `SQ` reclamation rules and `WQEBB` circular ring wrap):**
  - Round 1: `occupied_wqebbs = 4/6` rejected a `3-WQEBB` post with `"sq_full"` before polling, then reclaimed via `["later_signaled_cq_poll", "signaled_cq_poll"]`.
  - Round 2: Two `3-WQEBB` unsignaled posts wrapped cleanly across `6`-slot ring indices `[4, 5, 0]` and `[1, 2, 3]` and reclaimed at `3600 ps` via `drainUnsignaledTail` (`["modeled_drain", "modeled_drain"]`).
  - Round 3: An all-unsignaled tail on `sq_id = 2` reclaimed at `4100 ps` via `teardownSq` (`"qp_teardown"`).
- **`E6` (`64 B` / `128 B` CQE format profiles, mini-CQE compression, and owner-phase wrap):**
  - `8` CQEs wrote `512 B` (`Cqe64`) and `1024 B` (`Cqe128`) uncompressed, compressed to `120 B` (`1` `64 B` title + `7` `8 B` mini-CQEs) for same-`SQ` bursts while remaining `512 B` (`8` titles) under alternating `SQ` completions, and flipped owner phase `[0, 0, 0, 0, 1, 1, 1, 1]` across `cq_depth = 4`.
- **`E7` (CQ moderation and completion-channel arming):**
  - Emitted `3` notifications: `count_threshold` at `3000 ps` (`3` qualifying CQEs), `period_timer` at `10000 ps` (`2` qualifying CQEs), and `solicited_only` `period_timer` at `19000 ps` (`1` qualifying solicited CQE, ignoring `2` prior non-solicited CQEs).
- **`E8` (Verbs `WR` chain prefix acceptance and fatal `CQ` overrun):**
  - `postSendChain` of `5` WRs into `sq_wr_depth = 3` accepted prefix `3` and returned `status = "sq_full"`, `bad_wr_index = 3`; `3` signaled completions into unpolled `cq_depth = 2` raised `cq_overrun_count = 1` and `fatal() == true`.

## Prospective Behavioral Relations (`6 / 6` Passed)

- **`B1`:** Inline `WQEBB` fetch time scaled strictly monotonically (`100 < 200 < 300 < 400 ps`) across `{32, 96, 160, 224} B` with `0 ps` payload DMA across all four points.
- **`B2`:** Small `64 B` inline send admitted strictly earlier than `64 B` pointer/SGE send by eliminating the separate payload DMA stage.
- **`B3`:** Shared-CQ `MiniCqeSameQueue` physical write bytes ordered strictly `120 B (Cqe64 same-SQ) < 184 B (Cqe128 same-SQ) < 512 B (Cqe64 alternating 2-SQ)`.
- **`B4`:** Fenced send admission increased strictly monotonically across prior `RDMA_READ` wire RTTs `{500, 1500, 3000} ps`.
- **`B5`:** Under fixed `(max_count = 3, period = 5000 ps)` moderation, burst completions fired early on count (`3000 ps < 6000 ps`) while sparse completions fired on the moderation timer (`10000 ps`).
- **`B6`:** Binding the shared standalone `CQ` to `PcieFabric` made `4` `128 B` CQEs reach host visibility strictly later than `4` `64 B` CQEs.

## Refusal Controls (`10 / 10` Passed)

All ten negative controls (`R1` duplicate `SQ/RQ/SRQ/CQ` IDs, `R2` unknown or cross-endpoint `CQ` bindings, `R3` oversize or read/atomic inline payloads, `R4` `ibverbs_entry_at_ps > posted_at_ps`, `R5` pre-bound `QPN` or transport on `SRQ` posts, `R6` `drainUnsignaledTail` with in-flight work, `R7` non-quiescent queue teardown with unpolled CQEs, `R8` responder `LocalLengthError` without silent truncation on undersized `RQ` buffer, `R9` invalid CQE format or zero moderation count, and `R10` non-quiescent `renderBookkeepingV2Json`) threw or surfaced explicit error CQEs as specified.
