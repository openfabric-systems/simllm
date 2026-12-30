# `rnic_cmodel_dpic_replay_v1` Results (`BACK-59`)

## Provenance and Pre-Registration

- **Task closed:** `BACK-59` (`Completeness; P2; M`: golden C-model RTL reference DPI-C boundary and append-only stimulus trace replay)
- **Calibration claim:** `false` (RTL UVM reference boundary, IEEE 1800-2017 DPI-C package, and transaction-by-transaction trace replay and counter comparator over the existing golden C model; no new silicon campaign is claimed)
- **Pure expectations-only freeze commit:** `e9be1571df378ed5dfb81c7328f716dcbf316714` (ancestor of implementation commit `53880a52` and run commit `887e7fe5b01ba6a82c11c813c2f56b9607074990`; touched only `examples/rnic_cmodel_dpic_replay_v1/.gitattributes`, `expectations.json`, and `expectations.md`)
- **Frozen `expectations.json` SHA-256:** `aad278f52ac3022885bae6d08690fed4fcf28a201c12a66131487043c2dd14a3`
- **Frozen `expectations.md` SHA-256:** `4de3184995701afdae9d417f420141fd3b5154593f675756e252982686a50b48`
- **Built binary SHA-256 digests (`run3`):**
  - `simllm_rnic_cmodel_dpi_replay_probe`: `f0dc1ccfcbc97a21e0e4d82ce9129adb50a4c9d577ef4474a4f707e67e660a4f`
  - `simllm_rnic_dpi_c_test`: `b8d490d0bd145935c45502c5de3083b747b7cef858ae4d0a23a2a32f2c870ce6`
- **External run history (all runs preserved outside the repository worktree):**
  - `run1` (commit `53880a52`): unscored pre-scoring probe abort (`results.json` not emitted) when `E3`'s probe generator posted a second packet past an unserviced `7,500 ps` beat clock without calling `progress(7500)` first.
  - `run2` (commit `26abab56`): unscored pre-scoring probe abort (`results.json` not emitted) when `E3`'s probe generator offered two back-to-back packets on the same timestamp (`0 ps` spacing) against `cx5_100g`'s `9.65 Mpps` NIC packet-rate gate; fixing `E3` (`85 B` two-beat packet at `2,500 ps` with deadlines `12,500` and `17,500 ps`, followed by a `64 B` packet at `202,500 ps`), `E4`'s monotonic `advance_to` clock helper, final-line `at_eof` reporting in `rnic_dpi_replay_step`, and `token_to_wqe_` causality checking in `rnic_cmodel_dpi.cpp` produced `887e7fe5`.
  - `run3` (commit `887e7fe5b01ba6a82c11c813c2f56b9607074990`, `results.json` SHA-256 `72a380d0314fd899f186415386376900fd82e63e52c7ecf63d3bb7bfd2e56d7f`, `raw_observation.json` SHA-256 `8c8e378c20018a84a1d5064c0b5efd308e470d28e87d5fa4e80d4529c2d30518`): **`STUDY_STATUS=PASS`** (`fatal_guards=6/6`, `exact_oracles=5/5`, `behavioral=4/4`, `refusal_controls=6/6`, scored in separate classes without summing across classes).

## Reproduction

```bash
python3 examples/rnic_cmodel_dpic_replay_v1/run_study.py --output-dir ../simllm_back59_repro
```

## Unscored Fatal Guards (`6/6` held)

| Guard ID | Contract | Observed | Held |
|---|---|---|---|
| `G1_expectations_sha256_freeze_ancestry_and_external_clean_worktree` | `expectations.json` and `expectations.md` match pure expectations-only freeze commit `e9be1571...` (ancestor of `HEAD`), clean worktree, external output directory | `freeze_commit=e9be1571...`, `clean_worktree=true`, `external_output_dir=true` | `true` |
| `G2_native_rnic_ctest_including_pure_c11_dpi_driver_clean` | Release CMake build with `-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON` and full `ctest` suite (`14/14` targets including strict ISO C11 `simllm_rnic_dpi_c_test`) pass without a SystemVerilog simulator | `14/14` `ctest` targets passed (`0` warnings, `0` failures) | `true` |
| `G3_svh_and_c_header_dpi_signature_and_struct_layout_bijection` | All `28` `import "DPI-C"` functions and `14` flat `8`-byte-aligned zero-padding structs in `rnic_cmodel_dpi.svh` match `rnic_cmodel_dpi.h` 1-to-1 | `28/28` function signatures and `14/14` struct layouts verified | `true` |
| `G4_abi1_c_facade_struct_sizes_and_existing_trace_bytes_unchanged` | `rnic_cmodel_c.h` and `rnic_cmodel_c.cpp` SHA-256 digests, all ABI v1 struct byte sizes (`72, 24, 48, 48, 72, 80, 208, 352, 368`), and `rnic_cm_trace` bytes remain untouched | `abi1_sizes_ok=true`, `trace_writer_byte_identical=true`, `facade_sources_untouched=true` | `true` |
| `G5_append_only_prefix_extension_identity` | Truncated `K`-line prefixes and open-loop short vs long run traces are byte-exact prefixes that replay to identical transaction-`K` `68`-counter states | `8/8` prefix cuts matched, `183`-line `16`-msg trace is exact byte prefix of `999`-line `64`-msg trace (`0` mismatches) | `true` |
| `G6_zero_late_releases_and_counter_conservation_on_all_replayed_cells` | `tx_late_releases == 0`, monotonic non-decreasing cumulative counters, inert counter invariants (`ANOM-07`, `ANOM-19`), and offered-packet partition hold on every transaction | `zero_late_releases_and_conservation_ok=true` | `true` |

## Exact Deterministic Oracles (`5/5` passed)

| Oracle ID | Frozen Expectation | Observed | Passed |
|---|---|---|---|
| `E1_abi1_flow_extent_trace_replays_exact_timestamps_and_68_counters` | `cx5_100g` ABI v1 (`packetization=0`, `6` WQEs of `8,192 B`) replays with `first_diff_line == 0` and exact `6`-WQE terminal counters | `first_diff_line=0`, `lines_replayed=66`, `posted_wqes=6`, `doorbelled_wqes=6`, `network_delivered=6`, `cqes_polled=6`, `sq_reclaimed_wqes=6` | `true` |
| `E2_abi2_packetized_tx_trace_replays_exact_timestamps_and_scales_cx5_cx7` | `cx5_100g` and `cx7_400g` ABI v2 (`16` WQEs of `8,192 B` = `32` packets) replay with `first_diff_line == 0`, `tx_packets == 32`, `tx_payload_bytes == 131,072`, `tx_wire_bytes == 133,120`, `tx_late_releases == 0` | `cx5_first_diff_line=0`, `cx7_first_diff_line=0`, `tx_packets=32`, `tx_payload_bytes=131,072`, `tx_wire_bytes=133,120`, `cqes_polled=16`, `tx_late_releases=0` | `true` |
| `E3_serialized_rx_service_trace_replays_exact_beat_deadlines_and_occupancy` | `cx5_100g` `rnic_cm_create_with_rx_service` (`beat_bytes=64`, `period_ps=5000`, `phase_ps=2500`) replays from in-trace `rx_service` header alone with `first_diff_line == 0` and deadlines `12,500` and `17,500 ps` | `first_diff_line=0`, `first_deadline_ps=12,500`, `second_deadline_ps=17,500`, `rx_packets_delivered=2`, `final_occupancy_bytes=0` | `true` |
| `E4_full_duplex_rc_nak_recovery_cc_and_pfc_trace_replays_exact_counters` | `pfc_enabled=1` caller-profile trace exercising RC delivery, out-of-sequence NAK, go-back-N retransmission, `CNP`, `RATE_UPDATED` (`20 Gb/s`), and `PFC_PAUSED` plus `PFC_RESUMED` replays with `0` per-transaction `68`-counter mismatches | `first_diff_line=0`, `lines_replayed=43`, `per_transaction_counter_mismatches=0`, `out_of_sequence=1`, `tx_packets_retransmitted=3`, `rp_cnp_handled=1`, `rx_pause_ctrl_phy=1` | `true` |
| `E5_first_differing_line_localization_across_timestamp_field_and_counter_faults` | `6` divergence classes (doorbell timestamp, packet field, CQE `visible_at_ps`, missing packet transition, inline counter assertion, and step-by-step DUT counter comparison), each alone and paired with secondary faults at `L_target + 3`, localize to `first_diff_line == L_target` | `fault_cases_localized_exact=12/12`, `max_line_offset_error=0` | `true` |

## Prospective Behavioral Instances (`4/4` passed)

| Instance ID | Frozen Band or Relation | Observed | Passed |
|---|---|---|---|
| `B1_prefix_truncation_sweep_preserves_exact_transaction_state` | `8` prefix truncations `K in [1, L_full]` of a `64`-message packetized trace (`L_full >= 400`) replay with `first_diff_line == 0` and terminal `68`-counter state identical to transaction `K` of the full trace | `full_trace_lines=1,970`, `prefix_cuts_passed=8/8` | `true` |
| `B2_short_run_trace_is_strict_prefix_of_longer_open_loop_arrival_stream` | Under a `500,000 ps` open-loop posting stream, `16`-message trace (`183` lines) is an exact byte prefix of `64`-message trace (`999` lines) with `0` per-transaction counter trajectory mismatches | `prefix_byte_exact=true`, `short_trace_lines=183`, `long_trace_lines=999`, `trajectory_counter_mismatches=0` | `true` |
| `B3_named_dpi_counter_lookup_covers_all_68_counters` | Querying all `68` canonical counter names (`25` device and TX plus `43` NIC, RX, and CC counters) via `rnic_dpi_counter_by_name` matches struct outputs | `matched_counter_names=68/68` | `true` |
| `B4_replay_throughput_and_linear_scaling_from_c_driver` | `{64, 256, 1024}` packetized messages complete under `2.0 s` total with per-line replay cost ratio (`1024`-msg vs `64`-msg) in `[0.25, 3.0]` | `{1,970, 7,922, 31,730}` lines replayed in `0.0688 s` total (`~595,000` lines per second), `per_line_cost_ratio=1.0473` | `true` |

## Fail-Closed Refusal Controls (`6/6` passed)

| Refusal ID | Negative Stimulus | Observed | Passed |
|---|---|---|---|
| `R1_profile_sha256_mismatch_fails_closed_at_line_1` | `0 create ... sha256=ffff...` mismatched against `cx5_100g` | Fails closed with `RNIC_DPI_DIFF_HEADER` at `first_diff_line = 1` | `true` |
| `R2_malformed_or_unknown_trace_record_fails_closed_at_exact_line` | Unknown trace verb injected at line `3` | Fails closed with `RNIC_CM_ERROR_ARGUMENT`, `RNIC_DPI_DIFF_PARSE`, `first_diff_line = 3` | `true` |
| `R3_non_monotonic_timestamp_in_stimulus_trace_fails_closed_at_exact_line` | Stimulus timestamp regressed (`6000 -> 5999 ps`) at line `4` | Fails closed with `RNIC_DPI_DIFF_TIMESTAMP` at `first_diff_line = 4` | `true` |
| `R4_trace_missing_create_header_fails_closed_at_line_1` | Trace starting with `0 progress changes=0` without `create` | Fails closed with `RNIC_DPI_DIFF_HEADER` at `first_diff_line = 1` | `true` |
| `R5_unknown_counter_name_or_null_dpi_handle_fails_closed` | `rnic_dpi_counter_by_name` called with `NULL` handle or unknown counter name | Returns `RNIC_CM_ERROR_ARGUMENT` without modifying caller output buffer | `true` |
| `R6_unsupported_rx_or_control_stimulus_matches_recorded_refusal_or_rejects_mismatch` | `receive=0` endpoint replaying `rx_packet ... status=unsupported` vs forged `outcome=0` | Recorded refusal replays cleanly; forged delivery fails closed at `first_diff_line = 2` | `true` |

## Residual Accounting

- `BACK-59` closes completely with zero newly deferred task IDs.
- Existing open golden-model tasks remain scoped to their registered items: `BACK-57` (responder discard threshold and internal TX and RX arbiter), `BACK-58` (reaction-point target-rate fast recovery and fan-in loss locus), and `BACK-62` through `BACK-67` (Ollanox RTL contract refinements).
