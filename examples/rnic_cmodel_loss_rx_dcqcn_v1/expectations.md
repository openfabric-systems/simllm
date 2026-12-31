# Pre-Registered Expectations: RNIC C-Model Loss-Burst Counter, Receive Refinements, and Staged Dual-Gated DCQCN (`rnic_cmodel_loss_rx_dcqcn_v1`)

This document freezes the prospective oracles, multi-axis behavioral sweeps,
fatal guards, and fail-closed refusal controls for closing `BACK-62`,
`BACK-64`, and `BACK-66` on the native RNIC golden C model and its IEEE
1800-2017 SystemVerilog DPI-C boundary before any implementation or execution.
`calibration_claim` is `false`.

## Scope

1. **`BACK-62` (Requester `packet_seq_err` counts loss bursts rather than
   recovery episodes):**
   - Under congestion-controlled fan-in (or explicit requester burst-counting
     selection), `packet_seq_err` increments once when a requester QP enters a
     loss burst rather than once per Go-Back-N recovery episode (where
     out-of-sequence retransmissions open cascading episodes within the same
     loss burst). A burst closes after `512` consecutive in-order delivered
     packets past the burst's high-water issued PSN, or rolls over across
     sustained overload after `2,560` sequence numbers (`2.5 * sq_depth`),
     leaving Go-Back-N retransmission timing, `tx_recovery_episodes`,
     `roce_adp_retrans`, and all slice-C rows (`congestion_control == 0`)
     byte-for-byte unchanged.
2. **`BACK-64` (Opt-in receive-side RTL refinements and external-event token
   documentation):**
   - Behind `rnic_cm_config.receive_refinements` (and runtime
     `rnic_cm_set_rx_refinements` / `rnic_dpi_set_rx_refinements`, default `0`
     preserving all calibrated slice-C and slice-D rows):
     1. `rx_write_requests` increments only on completed `RDMA_WRITE` and
        `RDMA_WRITE_WITH_IMM` messages (`RNIC_CM_RX_REFINE_WRITE_ONLY_COUNTER`).
     2. Responder replies carry the 24-bit RoCEv2 AETH Message Sequence Number
        (`reply_msn` on `rnic_cm_rx_result` and `rnic_dpi_rx_result`, keeping
        `sizeof == 48 B`) advancing by `1` on each completed inbound RC
        request (`RNIC_CM_RX_REFINE_ACK_MSN`).
     3. Responder acknowledgements coalesce in place across bounded runs of `K`
        in-order packets arriving before an earlier pending ACK departs at
        `depart_at_ps = first_arrival_ps + ack_hold_ps`, advertising pending
        departure through `rnic_cm_next_event_ps` and flushing via
        `rnic_cm_progress` (`RNIC_CM_RX_REFINE_ACK_COALESCING`).
     4. Inbound RC `SEND`, `SEND_WITH_IMM`, and `RDMA_WRITE_WITH_IMM` messages
        consume posted responder Receive Queue (`RQ`) credits
        (`rnic_cm_post_recv` / `rnic_dpi_post_recv`), returning
        `RNIC_CM_RX_DISCARDED_RNR` and `RNIC_CM_PACKET_RNR_NAK` when `RQ`
        credits are exhausted while one-sided `RDMA_WRITE` consumes `0` `RQ`
        credits (`RNIC_CM_RX_REFINE_RQ_RNR`).
     5. `docs/design/rnic-cmodel.md` explicitly tables every external event
        kind with its port mode (flow-extent ABI v1, packetized ABI v2, or
        transport control) and token cardinality rule (`1` terminal answer per
        reported token).
3. **`BACK-66` (Reaction-point internal state counters and opt-in 5-stage
   dual-gated DCQCN recovery):**
   - Exposes `roce_slow_restart`, `roce_slow_restart_trans`,
     `rp_target_rate_bps`, `rp_recovery_stage`, and `rp_alpha_updates` by name
     through `rnic_cm_counter` and `rnic_dpi_counter_by_name` (`74` total named
     counters across C and DPI-C).
   - Behind `rnic_cm_config.staged_dcqcn` (`0` default preserving slice-C and
     legacy slice-D rows): implements target-rate capture on congestion
     notification, slow-restart re-arming from uncongested ceiling and floor
     transitions, five fast-recovery rounds that halve the distance to
     `rp_target_rate_bps` (`stages 1..5`), additive increase (`stage 6`), and
     hyper increase (`stage 7`), with each recovery round gated by both the
     timer (`dcqcn_rate_increase_interval_ps`) and the transmitted wire-byte
     counter (`dcqcn_byte_reset`).

## Fatal Guards (`G1`..`G6`)

- `G1_expectations_sha256_freeze_ancestry_and_external_clean_worktree`:
  `expectations.json` SHA-256 matches the untouched freeze commit in `HEAD`
  ancestry, `--output-dir` resolves outside the git checkout, and the
  repository working tree stays clean during scored runs.
- `G2_native_rnic_ctest_including_pure_c11_dpi_driver_clean`: Release and Debug
  CMake builds (`-Wall -Wextra -Wpedantic -Werror` and MSVC warning level 4
  with warnings as errors) and all native RNIC CTests including strict ISO C11
  `simllm_rnic_dpi_c_test` pass.
- `G3_svh_and_c_header_dpi_signature_and_struct_layout_bijection`: `40/40` DPI
  functions and `17/17` zero-padding flat structs match 1-to-1 between
  `rnic_cmodel_dpi.h` and `rnic_cmodel_dpi.svh` (`74` named counters).
- `G4_locked_rnic_files_preset_hashes_and_slice_c_identity_off_preserved`: All
  `9` byte-locked RNIC headers/sources have zero diff, `cx5_100g` and
  `cx7_400g` preset SHA-256 digests are unchanged, and default off-paths
  preserve slice-C and `identity_off` probe outputs byte-for-byte.
- `G5_zero_late_releases_inert_counters_and_monotonicity_across_all_cells`:
  `tx_late_releases == 0`, `rp_cnp_ignored == 0`, inert counters stay `0`, and
  cumulative NIC counters never decrease across any cell.
- `G6_design_doc_external_event_token_table_and_anomaly_projection_intact`:
  `docs/design/rnic-cmodel.md` carries the complete 11-event token-rule table
  and preserves all 19 `ANOM-01`..`ANOM-19` projection rows verbatim.

## Exact Hand-Computed Oracles (`E1`..`E6`)

- `E1_loss_burst_two_burst_and_span_rollover_oracle`: Two loss bursts (`8`
  data drops + `1` replay drop in Burst 1, `512` clean in-order deliveries,
  then `5` drops in Burst 2) yield `packet_seq_err == 2` while
  `tx_recovery_episodes >= 3`; periodic drops every `200 < 512` packets across
  `3,000` PSNs roll over at `2,560` PSNs to `packet_seq_err == 2`.
- `E2_rx_write_requests_opcode_filtering_oracle`: Across `14` completed
  messages (`3` `SEND`, `2` `SEND_WITH_IMM`, `4` `2`-pkt `RDMA_WRITE`, `3`
  `2`-pkt `RDMA_WRITE_WITH_IMM`, `2` `UD_SEND`), refined mode counts
  `rx_write_requests == 7` vs legacy `14`.
- `E3_ack_msn_aeth_progression_oracle`: `8`-packet RC sequence (`3`-pkt msg,
  `2`-pkt msg, duplicate `PSN 2`, out-of-sequence `PSN 7`, recovery `PSN 5`)
  produces `(reply_psn, reply_msn)` = `[(0, 0), (1, 0), (2, 1), (3, 1), (4, 2), (4, 2), (5, 2), (5, 3)]`.
- `E4_ack_coalescing_in_place_merge_and_timer_flush_oracle`: At `K = 4`,
  `H = 2,000,000 ps`, `4` arrivals at `0..1.5 us` emit `1` merged ACK at
  `1.5 us` (`psn = 3, msn = 4`) and `2` arrivals at `2.0..2.5 us` advertise
  `next_event_ps == 4,000,000 ps` and flush `1` merged ACK (`psn = 5, msn = 6`,
  total `tx_packets_phy == 2`, `tx_bytes_phy == 128 B`) at `4.0 us`.
- `E5_send_rq_consumption_and_rnr_nak_oracle`: With `2` posted `RQ` credits,
  `2` `RDMA_WRITE`s consume `0` credits (`rq_available == 2`), `1` `2`-pkt
  `SEND` + `1` `SEND_WITH_IMM` exhaust the `2` credits (`rq_available == 0`),
  the next `SEND` (`PSN 5`) emits `RNIC_CM_PACKET_RNR_NAK` (`reply_psn = 5,
  reply_msn = 4, out_of_sequence = 0`), and replenishing `1` credit allows
  `PSN 5` retry to complete (`msn = 5, rq_available = 0`).
- `E6_staged_dcqcn_dual_gate_and_74_counter_dpi_replay_oracle`: From `80 Gb/s`
  (`alpha_init = alpha_gain = 1,000,000`, `T_gate = 1 ms`, `B_gate = 8,320 B`,
  `R_AI = 1 Gb/s`, `R_HAI = 2 Gb/s`), 1 CNP captures `R_T = 80e9`, cuts
  `R_C = 40e9` (`roce_slow_restart = 1, roce_slow_restart_trans = 1`),
  verifies single-gate blocking on both timer-only and byte-only steps, steps
  through exact fast-recovery rates `[60e9, 70e9, 75e9, 77.5e9, 78.75e9]`
  (`stages 1..5`), additive rounds `6..10` (`stage 6 -> R_T = 85e9`), and
  hyper rounds `11..12` (`stage 7 -> R_T = 87e9, 91e9`), and replays all `74`
  counters through DPI-C with `first_diff_line == 0`.

## Prospective Behavioral Sweeps (`B1`..`B4`)

- `B1_slice_d_incast_loss_burst_ratios_and_recovery_invariance`: `2 x 2 x 2`
  slice-D incast grid (`{5.2 MB, 2.6 MB} x {64 KiB, 1 MiB} x {2, 3} senders`)
  plus the `99.4 Gb/s` campaign-drain cell: `packets_lost / packet_seq_err >= 2.0`
  in all `8` cells, inside `[24.3333, 219.0]` (`3x` of `73`) in both the
  primary `(5.2 MB, 1 MiB, 2)` cell and the `99.4 Gb/s` campaign-drain cell,
  with `0` recovery-behavior differences.
- `B2_ack_coalescing_window_and_inter_arrival_spacing_sweep`: `K in {1, 2, 4, 8}`
  by inter-arrival gap in `{250,000, 3,000,000} ps` at `H = 2,000,000 ps`
  (`64` packets): sub-hold emits `{64, 32, 16, 8}` ACKs; super-hold emits `64`
  ACKs across all `K`.
- `B3_responder_rq_credit_and_opcode_mix_sweep`: `posted_rq_credits in {0, 4, 8, 16}`
  by `write_share in {0%, 50%, 100%}` over `16`-message batches: exact
  conservation of delivered messages, `RNR NAK` count, and `rx_write_requests`.
- `B4_staged_dcqcn_campaign_transient_and_byte_gate_binding_sweep`:
  `alpha_init_ppm in {350,000, 500,000}` by `dcqcn_byte_reset in {1 MiB, 2 MiB, 16 MiB}`
  on contended `cx5_100g` dynamics: first `30%` cut in `[3.0, 39.0] ms` and
  `95%` recovery in `[437.0, 457.0] ms` (`447 +/- 10 ms`) after the last cut at
  `1 MiB` and `2 MiB`, and strictly longer recovery when `16 MiB` binds the
  byte gate.

## Refusal Controls (`R1`..`R8`)

Eight fail-closed C and DPI-C negative controls (`R1`..`R8`) verify rejection
without partial state or counter mutation.
