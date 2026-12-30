# Structural RDMA Work Queue Registry Expectations (BACK-9)

## Scope and Pre-Registration Contract

- **Owner task:** `BACK-9` in `docs/modules/backends.md`
- **Study directory:** `examples/rdma_work_queue_v1`
- **Frozen `expectations.json` SHA-256:** `e2da96e3efbd2067436654ddef5a9576a37362fe1058f50e2e8d32001fb146e7`
- **Calibration claim:** `false` (`calibration_claim: false`; this study qualifies the structural RDMA Work Queue session registry, multi-WQ standalone CQ sharing, RQ/SRQ receive matching, one-sided vs two-sided opcodes, WQEBB and inline WQE encodings, send fences, 64/128-byte CQE format profiles, mini-CQE compression, CQ moderation and completion-channel arming, unsignaled tail drain/teardown reclamation, and exact native-to-public `simllm-request-bookkeeping-v3` reconciliation).

This commit freezes `expectations.json` and `expectations.md` before any `BACK-9` implementation or study harness code is written.

## Evidence Classes (Strictly Separated, Never Summed)

1. **Fatal structural and compatibility guards (`G1`..`G6`, unscored):**
   - `G1_provenance_and_external_output_dir`: study outputs write outside the checkout, `expectations.json` SHA-256 matches `e2da96e3efbd2067436654ddef5a9576a37362fe1058f50e2e8d32001fb146e7`, and `0` random draws occur.
   - `G2_legacy_work_queue_byte_locks`: baseline single-SQ `work_queue.h` (`826caa81...`), `work_queue.cpp` (`1dd59bb8...`), and `wq_probe.cpp` (`06898337...`) stay byte-identical and `simllm_rnic_wq_probe` reproduces `jct_ps = 2040`, `doorbells = 2`, `cqes = 2`, `reclaimed = 8`.
   - `G3_native_rnic_werror_release_ctest`: external `-Werror` Release CMake build of `simllm_rnic` passes `100%` of CTest targets.
   - `G4_no_fabricated_ibverbs_entry_and_first_packet_start`: omitted `ibverbs_entry_at_ps` stays `null` (never fabricated), NIC start is `first_packet_at_ps` (never `posted_at_ps`), and `derived_start_latency_ps` is computed solely as a read-only difference when `first_packet_at_ps` is observed.
   - `G5_standalone_cq_and_ring_conservation`: at quiescence across all non-error runs, `occupied_wr_entries == 0`, `occupied_wqebbs == 0`, `occupied_rq_entries == 0`, `occupied_srq_entries == 0`, `unpolled_cqes == 0`, and `reclaimed_wqes == posted_wqes`.
   - `G6_exact_public_bookkeeping_v3_reconciliation`: every non-error native `simllm-rnic-bookkeeping-v2` projection reconciles 1-to-1 into `BookkeepingLedger` (`simllm-request-bookkeeping-v3`), passes `validate_bookkeeping_ledger` and canonical JSON round-tripping, and preserves every `(session_id, endpoint, wq_kind, wq_id, post_sequence)` key, `wqe-rx-match` link, retirement/CQE/poll/reclaim timestamp, and reclaim reason.

2. **Exact-oracle rows (`E1`..`E8`, unscored closed-form anchors):**
   - `E1_wqebb_and_inline_encoding`: exact 64-byte WQEBB segment counts (`1`, `1`, `1`, `3`, `2`, `1`), WQE fetch durations, and inline-bypass zero-payload-DMA admissions (`660`, `860`, `660`, `860`, `760`, `660` ps) across zero-byte send, 2-SGE send, 32 B inline send, 128 B inline send-with-immediate, 4-SGE RDMA read, and 8 B atomic CAS.
   - `E2_two_wqs_sharing_one_standalone_cq_and_rq_match`: two sender SQs (`SQ 1`, `SQ 2`) sharing standalone `CQ 10` on endpoint `0`, plus responder `RQ 1` and requester one-sided `SQ 3` (`RdmaWrite`, `0` RQ consumption) sharing standalone `CQ 20` on endpoint `1`, with exact `cqe_sequence`, `cq_producer_index`, `is_responder`, `valid_byte_count`, `imm_data`, and visibility timestamps (`1450`, `1550` ps on `CQ 10`; `1450`, `1500`, `1550` ps on `CQ 20`).
   - `E3_srq_dynamic_qp_matching_lwm_and_rnr`: SRQ posted without pre-bound QPNs, matched dynamically to responder QPNs `[302, 301, 302]`, firing `1` SRQ low-watermark event at `1200` ps when remaining depth hits `lwm_limit = 1`, and producing `rnr_retry_exceeded` (`syndrome = 19`) with a mandatory requester error CQE when a fourth unsignaled send arrives against an empty SRQ.
   - `E4_fence_serialization_and_start_latency`: fenced `Send` posted behind an in-flight `RdmaRead` waits in `AwaitingFence` from `fetch_end = 350` ps until `wqe1_retired = 2275` ps (`admitted = 2300` ps), with capture-joined `wqe1_derived_start_latency_ps = 300 - 80 = 220` ps and unjoined `wqe2_ibverbs_entry_at_ps = null` (`2325 - 100 = 2225` ps).
   - `E5_unsignaled_reclaim_three_paths_and_wqebb_wrap`: finite 6-WQEBB circular ring enforcement (`4 + 3 > 6 -> sq_full`), reclamation via `later_signaled_cq_poll`, wrap across slots `[4, 5, 0]` and `[1, 2, 3]`, all-unsignaled tail reclamation via `modeled_drain` at `3600` ps, and quiescent unsignaled tail reclamation via `qp_teardown` at `4100` ps.
   - `E6_cqe_format_profiles_compression_and_owner_phase_wrap`: `64`-byte (`512 B`) vs `128`-byte (`1,024 B`) CQE profiles, same-SQ `MiniCqeSameQueue` compression (`1` title + `7` mini-CQEs = `120 B`) vs alternating-SQ non-compression (`512 B`), and `owner_phase` wrap `[0, 0, 0, 0, 1, 1, 1, 1]` across `cq_depth = 4`.
   - `E7_cq_moderation_and_completion_channel_arming`: `cq_max_count = 3` count-threshold trigger at `3000` ps, `cq_period_ps = 5000` timer trigger at `10000` ps, and `solicited_only = true` filtering firing at `19000` ps (`3` total notifications, one-shot disarm on each trigger).
   - `E8_wr_chain_prefix_acceptance_and_cq_overrun`: `5`-WR chain against `sq_wr_depth = 3` accepts prefix `3` with `bad_wr_index = 3` (`sq_full`), and `3` unpolled visible CQEs against `cq_depth = 2` produce `CqOverrun` (`fatal = true`).

3. **Prospective behavioral instances (`B1`..`B6`, scored):**
   - `B1`..`B6` test monotonic WQEBB fetch scaling with inline segment count (`0` payload DMA), small-payload inline vs SGE admission crossover (`64 B`), `Cqe64` vs `Cqe128` vs alternating-SQ compression byte ordering (`120 < 184 < 512`), fenced send admission scaling with prior `RdmaRead` RTT (`500, 1500, 3000` ps), burst vs sparse CQ moderation crossover, and shared-PCIe-fabric `Cqe128` vs `Cqe64` DMA visibility ordering.

4. **Fail-closed refusal controls (`R1`..`R10`, scored separately):**
   - `10` negative controls covering duplicate queue IDs, unknown/cross-endpoint CQ bindings, illegal inline sizes/opcodes, post-predating `ibverbs_entry_at_ps`, SRQ QPN pre-binding, premature unsignaled drain, non-quiescent teardown, responder RQ length-error detection, invalid CQE format/moderation configs, and non-quiescent/overrun bookkeeping projection rejection.
