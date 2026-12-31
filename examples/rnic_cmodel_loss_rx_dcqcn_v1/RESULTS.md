# `rnic_cmodel_loss_rx_dcqcn_v1` Results (`BACK-62`, `BACK-64`, and `BACK-66`)

## Provenance and Pre-Registration

- **Tasks closed:** `BACK-62` (`Completeness; P2; M`), `BACK-64` (`Completeness; P2; M`), and `BACK-66` (`Precision; P2; M`)
- **Calibration claim:** `false` (requester loss-burst `packet_seq_err` counting under congestion-controlled fan-in, opt-in receive-side RTL refinements across C and IEEE 1800-2017 SystemVerilog DPI-C plus external-event token documentation, and named reaction-point state counters plus opt-in five-stage dual-gated DCQCN recovery; evaluated against the existing frozen slice-C/D campaign anchors without claiming a new silicon measurement campaign)
- **Pure expectations-only freeze commit:** `d8897cb708f32cf0fb7d5bdfda620c1fff0013cd` (ancestor of implementation commit `85882fcf` and run commit `93bdd9a3`; touched only `examples/rnic_cmodel_loss_rx_dcqcn_v1/{.gitattributes,expectations.json,expectations.md}`)
- **Frozen `expectations.json` LF-normalized SHA-256:** `b289d91c087978b7d19dd5c0d98df31d5854e6874a4df5a359d963e6c21d86d5`
- **Pre-commit harness verification disclosure:** Before committing `85882fcf`, native unit tests and local scratch runs of `simllm_rnic_cmodel_loss_rx_dcqcn_probe` were used to size the lossless responder ingress headroom (`4 MiB` above the `131,008 B` CNP threshold) and per-QP additive step (`132.5 Mb/s` per `5 ms` = `0.106 Gb/s/ms` host slope across `4` QPs) for the `B4` rate-control transient harness so responder PHY discards would not alias Go-Back-N stalls onto the pure DCQCN timer/byte-gate sweep; the frozen `expectations.json` and `expectations.md` files (`d8897cb7`) were never modified.
- **External run history (all runs preserved untouched outside the checkout):**
  - `run1` (commit `85882fcf`): unscored harness exception (`KeyError: 'rp_cnp_ignored'`) before `results.json` emission because `--mode incast` emits the narrow slice-C CSV header without slice-D congestion-control columns (`rp_cnp_ignored`).
  - `run2` (commit `93bdd9a3ee81799314834e75fc6eba9e7551a24e`, `results.json` SHA-256 `9a94cee75f567006ca20d557a25cec127e6c94a10b4662a2dc6a4d22a3813256`, tracked copy at [`results.json`](results.json)): **`VERDICT: PASS`** (`fatal_guards=6/6`, `exact_oracles=6/6`, `prospective_behavioral=4/4`, `refusal_controls=8/8`, kept in separate evidence classes and never summed; a follow-up `static_cast<std::uint8_t>` in `cmodel_loss_rx_dcqcn_probe.cpp` resolves an MSVC warning-level-4 `C4244` enum-ternary narrowing diagnostic on Windows CI without altering any model logic or observed value).
- **Evaluated binary SHA-256 digests (`run2`):**
  - `simllm_rnic_cmodel_loss_rx_dcqcn_probe`: `96a8d6777ef4b87cbc5be9b8e315c6b93818b85a12b4a55d5e34ce68f942d338`
  - `simllm_rnic_cmodel_probe`: `43669bcd4be44ab7a26037bdeb9925b947a545ab282f370412d121326ccf8649`
  - `simllm_rnic_cmodel_test`: `b62df798506a36eb1edfc63c54a4a42e8686db8a69a1333623526c54c9d15f63`
  - `simllm_rnic_dpi_c_test`: `c2eae7ce9724088a0d63005d93f5ce807ec12f316e4cc878b41400fec797d268`

## Reproduction

```bash
python3 examples/rnic_cmodel_loss_rx_dcqcn_v1/run_study.py --output-dir ../simllm_back62_64_66_repro
```

## Unscored Fatal Guards (`6/6` held)

| Guard ID | Contract | Observed | Held |
|---|---|---|---|
| `G1_expectations_sha256_freeze_ancestry_and_external_clean_worktree` | `expectations.json` LF SHA-256 equals `b289d91c...`, freeze commit `d8897cb7...` is an ancestor of `HEAD` and the last commit touching `expectations.json`, `--output-dir` resolves outside the checkout, and the repository worktree is clean | `freeze_ancestry_ok=true`, `git_dirty=false`, `expectations_sha256=b289d91c...` | `true` |
| `G2_native_rnic_ctest_including_pure_c11_dpi_driver_clean` | Standalone Release CMake build with `-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON` and full `ctest` suite (`17/17` targets including strict ISO C11 `simllm_rnic_dpi_c_test`) pass | `ctest_passed=true` (`17/17` in `0.12 s`) | `true` |
| `G3_svh_and_c_header_dpi_signature_and_struct_layout_bijection` | Exact 1-to-1 bijection across `rnic_cmodel_dpi.svh` and `rnic_cmodel_dpi.h` (`40/40` `extern "C"` functions, `17/17` zero-padding `8`-byte-aligned structs, `74/74` named counters matching `rnic_cm_counter_name` index by index) | `dpi_header_pytest_ok=true`, `G3_native_bijection=true` (`74/74`) | `true` |
| `G4_locked_rnic_files_preset_hashes_and_slice_c_identity_off_preserved` | All `9` byte-locked RNIC headers/sources have `0` diff, `cx5_100g` (`6c0e87b1...`) and `cx7_400g` (`343f4f9a...`) preset SHA-256 digests are unchanged, and all `6` `identity_off` pairs match both `--mode incast` and frozen `examples/rnic_cmodel_cc_v1/curves.csv` rows `36..41` (`0` differing columns) | `locked_files_untouched=true`, `preset_hashes_unchanged=true`, `identity_off_preserved=true` (`0` diffs across all `6` pairs) | `true` |
| `G5_zero_late_releases_inert_counters_and_monotonicity_across_all_cells` | `tx_late_releases == 0`, `rp_cnp_ignored == 0`, inert counters stay `0`, and cumulative NIC counters never regress across all `3,759` core endpoint snapshots plus all `9` `B1`, `6` `B4`, and `6` `identity_off` cells | `G5_core_health_ok=true` (`3,759` checks), all `B1`, `B4`, and `identity_off` cells healthy | `true` |
| `G6_design_doc_external_event_token_table_and_anomaly_projection_intact` | `docs/design/rnic-cmodel.md` carries the complete `11`-event external token-rule table and preserves all `19` `ANOM-01`..`ANOM-19` projection rows verbatim | `G6_design_doc_contract_ok=true` | `true` |

## Exact Deterministic Oracles (`6/6` passed)

| Oracle ID | Frozen Expectation | Observed | Passed |
|---|---|---|---|
| `E1_loss_burst_two_burst_and_span_rollover_oracle` | Two loss bursts (`8` data drops + `1` replay drop in Burst 1, `512` clean in-order deliveries closing the burst, then `5` drops in Burst 2 = `14` lost packets) yield `packet_seq_err == 2` while `tx_recovery_episodes >= 3`; periodic single-packet drops every `200 < 512` packets across `3,000` PSNs roll over at `2,560` PSNs to `packet_seq_err == 2` | `two_burst_lost_packets=14`, `two_burst_packet_seq_err=2`, `two_burst_recovery_episodes=10`, `span_rollover_packet_seq_err=2` | `true` |
| `E2_rx_write_requests_opcode_filtering_oracle` | Delivering `3` `SEND` (`1` pkt), `2` `SEND_WITH_IMM` (`1` pkt), `4` `RDMA_WRITE` (`2` pkts), `3` `RDMA_WRITE_WITH_IMM` (`2` pkts), and `2` `UD_SEND` (`1` pkt) messages (`14` messages, `21` packets): `RNIC_CM_RX_REFINE_WRITE_ONLY_COUNTER` counts `rx_write_requests == 7` vs legacy `14` across C and DPI-C | `refined_rx_write_requests=7`, `legacy_rx_write_requests=14`, `total_packets_delivered=21`, `dpi_parity=true` | `true` |
| `E3_ack_msn_aeth_progression_oracle` | With `RNIC_CM_RX_REFINE_ACK_MSN`, the `8`-packet RC sequence (`3`-pkt msg, `2`-pkt msg, duplicate `PSN 2`, out-of-sequence `PSN 7`, recovery `PSN 5`) emits `(reply_psn, reply_msn)` = `[(0, 0), (1, 0), (2, 1), (3, 1), (4, 2), (4, 2), (5, 2), (5, 3)]` across C and DPI-C | Exact `[(0, 0), (1, 0), (2, 1), (3, 1), (4, 2), (4, 2), (5, 2), (5, 3)]`, `dpi_parity=true` | `true` |
| `E4_ack_coalescing_in_place_merge_and_timer_flush_oracle` | With `K = 4`, `H = 2,000,000 ps`: packets `0..2` suppress replies, packet `3` at `1.5 us` emits `1` merged ACK (`psn = 3, msn = 4`), packets `4..5` at `2.0..2.5 us` advertise `next_event_ps == 4,000,000 ps`, and `progress(4,000,000)` flushes `1` merged ACK (`psn = 5, msn = 6`, `tx_packets_phy == 2`, `tx_bytes_phy == 128 B`) across C and DPI-C | `first_merged=(3, 4)`, `flush_timestamp_ps=4,000,000`, `second_merged=(5, 6)`, `total_tx_packets_phy=2`, `total_tx_bytes_phy=128`, `dpi_parity=true` | `true` |
| `E5_send_rq_consumption_and_rnr_nak_oracle` | With `2` posted `RQ` credits and `RQ_RNR | WRITE_ONLY_COUNTER | ACK_MSN`: `2` `RDMA_WRITE`s consume `0` credits (`rx_write_requests == 2, rq_available == 2`), `2`-pkt `SEND` + `1`-pkt `SEND_WITH_IMM` exhaust the `2` credits (`msn == 4`), next `SEND` (`PSN 5`) emits `RNIC_CM_PACKET_RNR_NAK` (`reply_psn == 5, reply_msn == 4, out_of_sequence == 0`), and posting `1` credit + retrying `PSN 5` completes (`msn == 5, rq_available == 0`) | `final_rx_write_requests=2`, `rnr_reply=(5, 4)`, `out_of_sequence=0`, `final_msn=5`, `final_rq_available=0`, `exact_intermediate=true`, `dpi_parity=true` | `true` |
| `E6_staged_dcqcn_dual_gate_and_74_counter_dpi_replay_oracle` | With `staged_dcqcn=1` from `80 Gb/s`: `1` CNP captures `R_T = 80e9`, cuts `R_C = 40e9` (`roce_slow_restart = 1, roce_slow_restart_trans = 1`), timer-only and byte-only probes hold stage unchanged, `5` fast-recovery rounds reach `[60e9, 70e9, 75e9, 77.5e9, 78.75e9]` (`stages 1..5`), additive rounds `6..10` (`stage 6`) reach `R_T = 85e9`, hyper rounds `11..12` (`stage 7`) reach `R_T = [87e9, 91e9]`, and DPI-C trace replay verifies all `74` counters (`first_diff_line == 0`) | Exact `[60e9, 70e9, 75e9, 77.5e9, 78.75e9]`, `round10=85e9`, `hyper=[87e9, 91e9]`, `slow_restart=(1, 1)`, `total_named_counters=74`, `first_diff_line=0`, `replay_ok=true` | `true` |

## Prospective Behavioral Instances (`4/4` passed)

| Instance ID | Frozen Band / Relation | Observed | Passed |
|---|---|---|---|
| `B1_slice_d_incast_loss_burst_ratios_and_recovery_invariance` | Across `{5.2 MB, 2.6 MB} x {64 KiB, 1 MiB} x {2, 3} senders` (`8` slice-D incast cells) plus the `99.4 Gb/s` campaign-drain anchor: `packets_lost / packet_seq_err >= 2.0` in all `8` cells, inside `[24.3333, 219.0]` (`3x` of `73`) in both the primary `(5.2 MB, 1 MiB, 2)` cell and the `99.4 Gb/s` campaign-drain cell, and `0` recovery-behavior differences vs frozen `examples/rnic_cmodel_cc_v1/curves.csv` | `min_burst_ratio=37.7162` (`>= 2.0`; `[399.64, 4384.49, 41.46, 4384.49, 442.09, 2889.09, 37.72, 2876.40]`), primary cell `41.4593` (`18,325 / 442`), `99.4 Gb/s` cell `124.2078` (`19,128 / 154`), `recovery_behavior_diff_count=0` | `true` |
| `B2_ack_coalescing_window_and_inter_arrival_spacing_sweep` | Across `K in {1, 2, 4, 8}` and inter-arrival gap in `{250,000, 3,000,000} ps` at `ack_hold_ps = 2,000,000 ps` (`64` packets): sub-hold emits `[64, 32, 16, 8]` ACKs, super-hold emits `[64, 64, 64, 64]` ACKs, and final `(reply_psn, reply_msn) == (63, 64)` | `sub_hold=[64, 32, 16, 8]`, `super_hold=[64, 64, 64, 64]`, `final=(63, 64)`, `all_invariants_ok=true` | `true` |
| `B3_responder_rq_credit_and_opcode_mix_sweep` | Across `posted_rq_credits in {0, 4, 8, 16}` and `write_share in {0%, 50%, 100%}` (`16`-message batches): exact delivered-message, `RNR NAK`, and `rx_write_requests` conservation, `out_of_sequence == 0`, and `0` `RNR NAK`s on `100%` `RDMA_WRITE` at `0` `RQ` credits | `all_cells_exact=true`, `out_of_sequence=0`, `write_only_batch_rnr_naks_at_zero_rq=0` | `true` |
| `B4_staged_dcqcn_campaign_transient_and_byte_gate_binding_sweep` | Across `alpha_init_ppm in {350000, 500000}` and `dcqcn_byte_reset in {1 MiB, 2 MiB, 16 MiB}` (`T_gate = 5 ms`, `R_HAI = 0`): at `1 MiB` and `2 MiB`, `first_cut30_ms in [3.0, 39.0]` and `recovery95_after_last_cut_ms in [437.0, 457.0]`; at `16 MiB`, binding byte gate strictly lengthens recovery | `alpha=350000`: `cut=8.7587 ms`, `recovery=444.9987 ms` (`1 MiB` and `2 MiB`) vs `708.8570 ms` (`16 MiB`); `alpha=500000`: `cut=5.2291 ms`, `recovery=444.9983 ms` (`1 MiB` and `2 MiB`) vs `709.1528 ms` (`16 MiB`) | `true` |

## Fail-Closed Refusal Controls (`8/8` passed)

| Refusal ID | Negative Stimulus | Observed | Passed |
|---|---|---|---|
| `R1_set_rx_refinements_refused_without_receive_pipeline` | `set_rx_refinements` on `receive=0` endpoint across C and DPI-C | Returns `RNIC_CM_ERROR_UNSUPPORTED` | `true` |
| `R2_set_rx_refinements_invalid_flags_or_zero_coalesce_window_rejected` | Invalid flag bits (`> 15`) or `ack_coalesce_max_packets == 0` with `ACK_COALESCING` enabled on C and DPI-C | Returns `RNIC_CM_ERROR_ARGUMENT` | `true` |
| `R3_post_recv_refused_without_receive_or_zero_qpn_or_zero_count` | `post_recv` / `rq_available` without `receive=1`, or `qpn == 0`, or `count == 0` across C and DPI-C | Returns `RNIC_CM_ERROR_UNSUPPORTED` / `RNIC_CM_ERROR_ARGUMENT`, `rq_available == 0` | `true` |
| `R4_rx_packet_opcode_invalid_opcode_rejected_without_state_mutation` | Invalid opcode (`99`) or `UD_SEND` opcode on RC packet via `rx_packet_opcode` across C and DPI-C | Returns `RNIC_CM_ERROR_ARGUMENT` with `0` NIC counter mutation | `true` |
| `R5_create_with_staged_dcqcn_without_congestion_control_or_invalid_flag_refused` | `staged_dcqcn=1` with `congestion_control=0`, or `staged_dcqcn=2` on C and DPI-C | Returns `nullptr` | `true` |
| `R6_create_with_receive_refinements_without_receive_or_invalid_bits_refused` | Nonzero `receive_refinements` with `receive=0`, or invalid bitmask `16` on C and DPI-C | Returns `nullptr` | `true` |
| `R7_unknown_or_null_named_counter_rejected_on_c_and_dpi` | Unknown name, empty name, or `nullptr` arguments on `rnic_cm_counter` / `rnic_dpi_counter_by_name`, and out-of-range index `74` | Returns `RNIC_CM_ERROR_ARGUMENT` and `""` at index `74` without mutating output | `true` |
| `R8_external_event_port_mismatch_duplicate_token_and_ecn_mark_refused` | Extent event on packetized port, packet event on flow-extent port, `ECN_MARKED` event, and duplicate terminal token event | Returns `RNIC_CM_ERROR_ARGUMENT` / `RNIC_CM_ERROR_UNSUPPORTED` | `true` |

## Residual Accounting

- `BACK-62`, `BACK-64`, and `BACK-66` close completely with zero newly deferred task IDs.
- Remaining golden-model scope stays in `BACK-57` (bidirectional discard threshold, internal loopback/wire arbiter, and `ANOM-17` PHY stall bursts) and `BACK-58` (joint lone-flow and fan-in ingress drain reconciliation).
