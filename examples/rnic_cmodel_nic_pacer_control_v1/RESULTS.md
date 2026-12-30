# `rnic_cmodel_nic_pacer_control_v1` Results (`BACK-55` and `BACK-56`)

## Provenance and Pre-Registration

- **Tasks closed:** `BACK-55` (`Completeness; P1; S`, remaining half) and `BACK-56` (`Completeness; P1; M`, remaining half)
- **Calibration claim:** `false` (component-level golden C-model control-facade and multi-QP NIC-pacer closure; no hardware re-fit or serving-framework calibration claim)
- **Pure expectations-only freeze commit:** `26f9d09a403cfcd341541c40ec3d1de6f1ad18b8` (ancestor of run commits `7e8cd8c2`, `ede6600f`, and `8dbc896a`; touched only `examples/rnic_cmodel_nic_pacer_control_v1/{.gitattributes,expectations.json,expectations.md}`)
- **Frozen `expectations.json` LF-normalized SHA-256:** `06d0c5cdf0baaebf620a6cb30c9b1804631c7bca1e8e8e5d7e7f36dde7187331`
- **External run history (all runs preserved untouched outside the checkout):**
  - `run1` (commit `7e8cd8c2a307f25a63904674b7be8402eb65dd10`, `results.json` SHA-256 `f039111044e67c23392e7ef4fa0c371059dd871b65e9b7eeea28a4b753b0df6e`): non-void `FAIL` (`fatal_guards=6/6`, `exact_oracles=4/5`, `prospective_behavioral=6/6`, `refusal_controls=6/6`). On `E3`, both eight-packet pause/resume timestamp vectors matched to the exact picosecond (`[2340000, 2677466, 5000000, 5337466, ...]` and `[2340000, 2677466, 7800000, 8137466, ...]`), while `rnic_cm_nic_counters` reported `rx_pause_ctrl_phy = 0` because `RnicDevice::nicCounters()` omitted copying `requester.rx_pause_ctrl_phy` from `RnicTxPipeline::nicCounters()`.
  - `run2` (commit `ede6600f`, `results.json` SHA-256 `c120a5ad2de5bb6e2505070da4e08bacad25c449a9edcc6b62d9b6f249807cb6`): **`VERDICT: PASS`** after forwarding `requester.rx_pause_ctrl_phy` in `RnicDevice::nicCounters()` (`fatal_guards=6/6`, `exact_oracles=5/5`, `prospective_behavioral=6/6`, `refusal_controls=6/6`).
  - `run3` (commit `8dbc896a`, `results.json` SHA-256 `727690f07a6f101280b33c11c479185a54e8c1ec3f9451cbb776a72713dc9ac8`, tracked copy at [`results.json`](results.json)): **`VERDICT: PASS`**, reproducing `run2` identically on every metric after replacing slash-prefixed scratch filename concatenations in `nic_pacer_control_probe.cpp` with `std::filesystem::path` joins for cross-platform path portability (`fatal_guards=6/6`, `exact_oracles=5/5`, `prospective_behavioral=6/6`, `refusal_controls=6/6`, held in separate evidence classes and never summed).

## Reproduction

```bash
python3 examples/rnic_cmodel_nic_pacer_control_v1/run_study.py --output-dir ../simllm_back55_56_repro
```

## Unscored Fatal Guards (`6/6` held)

| Guard ID | Contract | Observed | Held |
|---|---|---|---|
| `G1_expectations_sha256_freeze_ancestry_and_external_clean_worktree` | `expectations.json` SHA-256 equals `06d0c5cd...`, freeze commit `26f9d09a...` is an ancestor of `HEAD` and the last commit touching `expectations.json`, `--output-dir` is outside the checkout, worktree stays clean before and after | `ancestor_rc=0`, `clean_worktree=true`, `allow_dirty=false`, `last_expectations_commit=26f9d09a...` | `true` |
| `G2_native_rnic_ctest_and_anomaly_table_projection_clean` | Standalone CMake configure/build with `-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON` and full `ctest` suite (`11/11` targets including anomaly-table byte identity) exit `0` | `configure_rc=0`, `build_rc=0`, `ctest_rc=0` | `true` |
| `G3_zero_late_releases_and_byte_conservation_across_all_study_cells` | `tx_late_releases == 0`, zero unexpected CQE errors, and payload/wire byte conservation across every single-QP and multi-QP cell | `total_late_releases=0`, `total_errors=0`, `byte_conservation_ok=true` | `true` |
| `G4_trace_determinism_guard_on_control_events_and_multi_qp_pacer` | Identical stimulus sequences across `RATE_UPDATED`, `PFC_PAUSED`/`PFC_RESUMED`, `PACKET_CNP`/`PACKET_PFC`, and multi-QP `rnic_cm_nic_pacer` cells produce byte-identical traces, and forward `[0..N-1]` vs reverse `[N-1..0]` caller `progress()` polling orders produce identical aggregate packets, timestamps, and per-QP splits | `trace_and_order_determinism_ok=true` | `true` |
| `G5_abi1_struct_sizes_and_single_qp_identity_preserved` | Existing ABI v1 C-facade struct sizes remain unchanged (`sizeof(rnic_cm_event_info) == 24`, `counter_set == 208`, `nic_counter_set == 352`, `profile == 368`) and a 1-QP endpoint on `rnic_cm_nic_pacer` matches unshared `rnic_cm_create` to 0 ps | `event_info_bytes=24`, `single_qp_shared_vs_unshared_identical=true` | `true` |
| `G6_existing_slice_b_c_d_probe_modes_preserved` | Existing `simllm_rnic_cmodel_probe` slice-B, slice-C, and slice-D modes (`tx_8kib_depth64`, `gap_8kib_4us`, `ud_4qp_12mpps`, `cc_lone_80gbps`) pass with `0` late releases and `replay_identical == 1` | `4/4` legacy probe cells `ok=true`, `late_releases=0`, `replay_identical=1` | `true` |

## Exact Deterministic Oracles (`5/5` passed)

| Oracle ID | Frozen Expectation | Observed | Passed |
|---|---|---|---|
| `E1_cx5_rx_pps_per_nic_restated_declared_and_cx7_unchanged` | `kConnectX5_100G` `rx_pps_per_nic = 9,650,000` restated `declared` (UD/TX ceilings remain `calibrated-opaque`), `kConnectX7_400G` `rx_pps_per_nic = 38,600,000` `declared`, C-facade `rnic_cm_profile_sha256` equals native `rnicHwProfileSha256` | `cx5=9,650,000` (`declared`, SHA-256 `6c0e87b1...`), `cx7=38,600,000` (`declared`, SHA-256 `343f4f9a...`), `sha256_facade_matches_native=true` | `true` |
| `E2_rate_updated_control_event_sets_exact_reaction_rate_and_packet_spacing` | `RNIC_CM_EVENT_RATE_UPDATED` (`20 Gb/s`) at `t = 1,000 ps` sets `rp_current_rate_bps = rp_min_rate_bps = 20,000,000,000`, `rp_cnp_handled = 0`, and spaces 8 packets at `2,341,000 + k * 1,664,000 ps` | `[2341000, 4005000, 5669000, 7333000, 8997000, 10661000, 12325000, 13989000] ps`, `rp_current_rate_bps=20,000,000,000`, `rp_cnp_handled=0` | `true` |
| `E3_pfc_paused_and_resumed_control_events_hold_and_release_exact_timestamps` | On `pfc_enabled=1`, `PFC_PAUSED` (`5,000,000 ps`) at `2,800,000 ps` after packets `0, 1` (`2,340,000`, `2,677,466 ps`) holds packet `2` until `5,000,000 ps` with `PFC_RESUMED` (`rx_pause_ctrl_phy = 1`) or `7,800,000 ps` without resume | Resumed packet `2` at `5,000,000 ps`, expired packet `2` at `7,800,000 ps`, `rx_pause_ctrl_phy=1`, `0` late releases | `true` |
| `E4_rx_packet_cnp_and_pfc_control_frames_match_event_entry_point_timestamps` | `rnic_cm_rx_packet` with `RNIC_CM_PACKET_CNP` and `RNIC_CM_PACKET_PFC` produces identical packet-issue timestamps and NIC counters to `rnic_cm_event` | `cnp_packet_matches_event=true` (`73,866,590,942 bps`), `pfc_packet_matches_event=true` | `true` |
| `E5_exact_rational_multi_qp_nic_pacer_closed_form_timestamp_and_round_robin` | `5` QPs x `1,000` messages of `512 B` on one `cx5_100g` `rnic_cm_nic_pacer` emit `5,000` packets in strict round-robin `[0, 1, 2, 3, 4, ...]` from `2,340,000 ps` to `2,340,000 + floor(4,999 * 10^12 / 16,700,000) = 301,681,317 ps` | `first_packet_ps=2,340,000`, `last_packet_ps=301,681,317`, `per_qp_packets=[1000, 1000, 1000, 1000, 1000]`, `strict_round_robin=true` | `true` |

## Prospective Behavioral Instances (`6/6` passed)

| Instance ID | Frozen Band / Relation | Observed | Passed |
|---|---|---|---|
| `B1_multi_qp_512b_tx_pps_per_nic_ceiling_binds_while_per_qp_does_not` | `N in {1, 2, 4}` scales linearly at `N * 3.87 Mpps` within `[0.995, 1.005]`; `N in {5, 8}` saturates at `16.70 Mpps` (`[16.62, 16.78] Mpps`) with each QP strictly below `3.87 Mpps` (`3.34` and `2.0875 Mpps`) | `N=1: 3.870 Mpps`, `N=2: 7.742 Mpps`, `N=4: 15.481 Mpps`; `N=5: 16.700 Mpps` (`3.340 Mpps` per QP), `N=8: 16.700 Mpps` (`2.0875 Mpps` per QP) | `true` |
| `B2_multi_qp_4kib_wire_bps_per_nic_fair_split_and_idle_capacity_borrowing` | Equal-load `4`-QP `4096 B` goodput in `[96.80, 97.30] Gb/s` (`~24.275 Gb/s` per QP within `[0.995, 1.005]`); asymmetric tail (`QP 0` `1,200` msgs, `QP 1..3` `200` msgs) borrows idle NIC capacity in `[96.50, 97.30] Gb/s`, `>= 3.85x` the static `queue_pairs_per_port=4` stand-in | Equal-load `97.100 Gb/s` (`24.275 Gb/s` per QP); shared-pacer solo tail `97.100 Gb/s` vs static stand-in `24.275 Gb/s` (`4.000x`) | `true` |
| `B3_multi_qp_ud_rx_pps_per_nic_binds_end_to_end_while_per_qp_tx_and_rx_do_not` | `3` TX QPs (`3.87 Mpps` each, `11.61 Mpps` aggregate) into `3` UD RX QPs (`6.49 Mpps` per-QP UD ceiling) on one `cx5_100g` NIC bind at `rx_pps_per_nic = 9.65 Mpps` (`[9.55, 9.75] Mpps`) with positive `rx_discards_rate` and `0` meter/sequence drops | Delivered `9.637 Mpps` (`7,470 / 9,000` packets), `rx_discards_rate=1,530`, `rx_discards_meter=0`, `rx_out_of_sequence=0` | `true` |
| `B4_per_qp_selective_congestion_control_under_shared_nic_pacer` | `2` QPs on one `cx5_100g` `RnicNicPacer` at `4096 B`: `24` CNPs on `QP 0` cut `QP 0` below `25 Gb/s` while uncongested `QP 1` fills remaining wire capacity (`[96.50, 97.40] Gb/s` aggregate, `QP 1 / QP 0 > 3.0x`) | `QP 0` rate `1.000 Gb/s` (`15` window packets), `QP 1` `1,467` window packets (`97.80x` ratio), aggregate goodput `97.100 Gb/s` | `true` |
| `B5_rate_updated_ladder_monotonically_scales_goodput_on_c_facade` | `RNIC_CM_EVENT_RATE_UPDATED` at `{10, 25, 50, 80} Gb/s` produces strictly increasing wire issue rates within `[0.99, 1.02]` of each target | `[10.000, 25.000, 50.000, 80.000] Gb/s` (`1.0000x` at every step) | `true` |
| `B6_cx7_400g_multi_qp_nic_pacer_scales_4x` | `cx7_400g` `5`-QP `512 B` (`66.80 Mpps`) and `4`-QP `4096 B` (`388.40 Gb/s`) scale `4.00x` over `cx5_100g` within `[3.99, 4.01]` | `66.800 Mpps` (`4.000x`) and `388.400 Gb/s` (`4.000x`) | `true` |

## Fail-Closed Refusal Controls (`6/6` passed)

| Refusal ID | Negative Stimulus | Observed | Passed |
|---|---|---|---|
| `R1_rate_updated_refused_without_congestion_control` | `RNIC_CM_EVENT_RATE_UPDATED` on `congestion_control=0` endpoint | Returns `RNIC_CM_ERROR_UNSUPPORTED` without mutating state | `true` |
| `R2_rate_updated_refuses_zero_or_out_of_bounds_rate` | `RNIC_CM_EVENT_RATE_UPDATED` with `token = 0`, `< cc_min_rate_bps`, or `> t_eff`-implied wire ceiling | Returns `RNIC_CM_ERROR_ARGUMENT` leaving active rate unchanged | `true` |
| `R3_pfc_events_and_packets_refused_when_profile_pfc_disabled` | `PFC_PAUSED`, `PFC_RESUMED`, and `RNIC_CM_PACKET_PFC` on default `cx5_100g` (`pfc_enabled == 0`) | Returns `RNIC_CM_ERROR_UNSUPPORTED` with `rx_pause_ctrl_phy == 0` | `true` |
| `R4_ecn_marked_remains_refused_and_marking_counter_inert` | `RNIC_CM_EVENT_ECN_MARKED` on congestion-controlled endpoint (`ANOM-07`) | Returns `RNIC_CM_ERROR_UNSUPPORTED` with `np_ecn_marked_roce_packets == 0` | `true` |
| `R5_pfc_resumed_rejects_nonzero_duration_and_cnp_packet_refused_without_cc` | `PFC_RESUMED` with `token != 0` on `pfc_enabled=1`, plus `RNIC_CM_PACKET_CNP` on `congestion_control=0` | Returns `RNIC_CM_ERROR_ARGUMENT` and `RNIC_CM_ERROR_UNSUPPORTED` respectively | `true` |
| `R6_nic_pacer_rejects_mismatched_profile_or_non_packetized_endpoint` | `rnic_cm_create_on_nic` with mismatched profile (`cx7_400g` on `cx5_100g` pacer), `packetization=0`, or `queue_pairs_per_port > 1` | Returns `nullptr` cleanly without attaching to `rnic_cm_nic_pacer` | `true` |

## Residual Accounting

- `BACK-55` and `BACK-56` close completely with zero newly deferred task IDs.
- Existing open golden-model tasks remain scoped to their registered mechanisms: `BACK-57` (responder discard threshold and internal TX/RX arbiter), `BACK-58` (full rate-control surface beyond the landed slice-D reaction/notification blocks), and `BACK-59` (cross-check against `htsim` and silicon).
