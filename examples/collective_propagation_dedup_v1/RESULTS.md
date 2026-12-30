# Collective Backend-Propagation Deduplication (`collective_propagation_dedup_v1`)

## Summary and Task Closure

This study closes `TRAF-37` (`Precision; P1; M`) by identifying the per-width
transport component (`source_transport_ps`) inside each shipped
`CollectiveLatencyProfile` intercept and subtracting only the fluid backend's
already-priced propagation reference (`min(source_transport_ps[W],
propagation_reference_ps)`) when a collective crosses the fabric
(`crosses_fabric = True`) under opt-in propagation deduplication
(`deduplicate_backend_propagation=True` or the named `*-dedup-v1` profiles and
envelopes), while deducting `0 ps` on all-intra-node NVLink collectives
(`crosses_fabric = False`) and keeping every existing `v1` profile and envelope
byte-identical as the explicit accepted baseline. No new hardware calibration
claim is made (`calibration_claim: false`).

## Chronology and Disclosed External Runs

All three external run directories are preserved untouched:

1. **Expectations-only freeze (`e4c86b4cde9ea9ccae320516b8ecfe42a64a4a93`)**:
   [expectations.md](expectations.md) and [expectations.json](expectations.json)
   (LF SHA-256 `34aa0695cfe63201b9cf06e30b25b89af7dc317389222e678eb85383760b1fd8`)
   were committed before any implementation code.
2. **`run1` (pre-scoring harness abort)**: aborted before writing a result
   record because the mixed 2-node cell passed `request_id="req-0"` to
   `mixed_attribution_v1`'s routed projection, which names `"length-cap"`.
3. **`run2` (`VOID` harness check defect)**: executed all cells at `69f2eccf`
   with `6/6` prospective behavioral instances and `6/6` refusal controls
   passing, but failed fatal guard `G2` (`[168]` vs `[96]` GOAL fabric runs on
   `24 * 6 + 24 * 1 = 168` mixed-cell phases) and `E7` (passed `--check` to
   `collective_fixed_cost_locality_v1/run_study.py`, which has no `--check` CLI
   flag). No modeled behavior or expectation file changed.
4. **`run3` (`PASS`, committed in [results.json](results.json))**: evaluated
   `ccabbc9e17e0bb82173058f0266242f9d472005a` against the untouched freeze
   `e4c86b4c` with verdict `PASS`: `6/6` fatal guards, `8/8` exact-oracle rows,
   `6/6` prospective behavioral instances, and `6/6` refusal controls.

## Evidence Classes (Reported Separately, Never Summed)

### 1. Fatal Guards (`6 / 6` Unscored)

| Guard | Status | Evidence |
|---|---|---|
| `G1_expectations_sha256_and_freeze_commit_ancestry_verified` | PASS | `expectations.json` SHA-256 `34aa0695...` and ancestor `e4c86b4c` verified |
| `G2_real_txt2bin_and_htsim_rnic_invocations_match_locality_fabric_counts` | PASS | `[48, 48]` remote, `[0, 0]` intra-node, `[168]` mixed, `[192, 192]` 2-node cross |
| `G3_per_collective_ledger_conserves_surcharge_propagation_and_realized_fixed_cost` | PASS | `realized_fixed_cost_ps == collective_base_latency_ps + realized_propagation_ps` across all 13 cells |
| `G4_step_collective_timing_outcome_dataclass_fields_and_asdict_preserved` | PASS | `9` dataclass fields and `dataclasses.asdict` schema preserved via `InitVar` |
| `G5_closed_loop_request_ttft_and_tpot_attribution_conserved_at_0_ps` | PASS | `0 ps` attribution residual across all 4 closed-loop 4-request runs |
| `G6_worktree_clean_and_no_calibration_claim_asserted` | PASS | Clean git worktree at run time and `calibration_claim: false` |

### 2. Exact-Oracle Rows (`8 / 8`)

| Oracle ID | Status | Frozen Oracle | Observed |
|---|---|---|---|
| `E1_source_transport_decomposition_and_conditional_deduction_exact` | PASS | `floor`: `{0, 0, 0}`; `b200-local`: `{3,234,320, 9,702,960, 22,640,240}`; `b200-cross`: `{6,000,000, 18,000,000, 42,000,000}`; `a100-socket`: `37,580,800` ps | `0 ps` residual on all surcharges and realized fixed costs |
| `E2_deduplicated_intra_and_cross_node_realized_brackets_exact` | PASS | `intra-dedup` fabric `{2: [2,000,000, 10,722,112], 4: [2,000,000, 15,745,167], 8: [2,000,000, 30,128,029]}`; `cross-dedup` `{[10,722,112, 13,487,792], [15,745,167, 24,042,207], [30,128,029, 49,487,789]}` | Exact match across all widths and `crosses_fabric` flags |
| `E3_analytic_fabric_composed_4kib_heldout_predictions_match_capture_model_exact` | PASS | Uncorrected `[12,780,604, 17,832,905, 32,230,390]` vs deduplicated `[10,780,604, 15,832,905, 30,230,390]` ps | `0 ps` residual |
| `E4_all_remote_ep8_48_collectives_save_exact_96000000_ps_on_upper_with_zero_lower_shift` | PASS | `-96,000,000` ps (`48 * 2,000,000`) on `upper` (`1,751,173,920 -> 1,655,173,920` and `1,654,836,000 -> 1,558,836,000` ps); `0 ps` on `lower` | `0 ps` residual |
| `E5_all_intra_node_nvlink_72_collectives_deduct_zero_ps_and_match_v1_exact` | PASS | `[2,356,850,088, 2,279,330,088]` ps and `2,169,218,088` ps fixed cost unchanged | `0 ps` difference |
| `E6_mixed_2node_aabb_deducts_only_48_fabric_collectives_and_preserves_24_local_exact` | PASS | `24` local collectives keep `377,884,008` ps; `48` fabric collectives drop `755,768,016 -> 659,768,016` ps (`1,613,026,744 -> 1,517,026,744` ps) | `0 ps` residual |
| `E7_uncorrected_v1_profiles_envelopes_and_accepted_studies_byte_identical` | PASS | `composed_step_budget_v1`, `collective_latency_floor_v1 --check-only`, and `collective_fixed_cost_locality_v1` latencies preserved | `0 ps` drift across all three accepted baselines |
| `E8_named_dedup_selectors_and_sink_config_flag_produce_identical_outcomes` | PASS | `("intra-node-fixed-cost-dedup-v1", "upper")`, `deduplicate_backend_propagation=True`, and `"b200-nccl-2.27-local-dedup-v1"` agree | `0 ps` difference across remote and mixed cells |

### 3. Prospective Behavioral Instances (`6 / 6`)

| Instance ID | Status | Frozen Expectation | Observed (`run3`) |
|---|---|---|---|
| `B1_live_htsim_4kib_fabric_heldout_completions_pass_bar_and_beat_uncorrected_at_all_widths` | PASS | Deduplicated errors `<= max(1 us, 10%)` and `< uncorrected` at `{2, 4, 8}`, with uncorrected failing `{2, 4}` | Deduplicated errors `284,032`, `311,952`, `38,610` ps (all PASS) vs uncorrected `2,284,032` (FAIL), `1,688,048` (FAIL), `1,961,390` ps |
| `B2_overcount_fraction_drops_from_18_7_12_7_6_6_percent_to_zero_with_monotone_width_order` | PASS | Uncorrected `18.65% > 12.70% > 6.64% -> 0.0%` deduplicated; `W=2 < W=4 < W=8` completion | `0.18653 > 0.12702 > 0.06638 -> 0.0` at all widths; `10,804,032 < 15,868,048 < 30,271,390` ps |
| `B3_topology_stepping_0_48_72_fabric_collectives_scales_deduplicated_savings_monotonically` | PASS | `0 < 96,000,000 < 144,000,000` ps across `all_intra_nvlink -> mixed_aabb -> cross_2node` | `[0, 96,000,000, 144,000,000]` ps |
| `B4_closed_loop_ep8_ttft_and_tpot_drop_on_upper_and_narrow_arm_ratio_envelope_width` | PASS | `upper` `TTFT` and `TPOT` drop with `0 ps` `lower` shift; `ArmRatioEnvelope.width` narrows | `TTFT` width `6.5758 -> 6.2057` (`4,263,762,960 -> 4,023,762,960` ps); `TPOT` width `6.7059 -> 6.3272` (`1,699,591,320 -> 1,603,591,320` ps) |
| `B5_link_rate_400g_to_200g_serialization_delta_invariant_and_ratio_bracketed_between_off_and_uncorrected` | PASS | `T(200G) - T(400G)` equal across `off`, `v1`, `dedup`; `1.0 < ratio_v1 < ratio_dedup < ratio_off` | Identical `+13,762,560` ps increment; `1.0 < 1.008317 < 1.008829 < 1.065947` |
| `B6_partial_source_transport_below_propagation_reference_subtracts_only_transport_share` | PASS | Partial width-2 (`1,250,000` ps transport) saves `1,250,000` ps/collective; width-4 (`3,000,000` ps) caps at `2,000,000` ps | `1,250,000` ps at width 2 and `2,000,000` ps at width 4 |

### 4. Refusal Controls (`6 / 6`)

| Control ID | Status | Verified Failure Mode |
|---|---|---|
| `R1_source_transport_exceeding_participant_latency_or_negative_rejected` | PASS | `source_transport_ps > participant_latency_ps` or `< 0` raises `ValueError` |
| `R2_source_transport_width_mismatch_or_unsorted_widths_rejected` | PASS | Disjoint or unsorted `source_transport_ps` widths raise `ValueError` |
| `R3_deduplicate_backend_propagation_without_declared_source_transport_rejected` | PASS | `deduplicate_backend_propagation=True` with `source_transport_ps=()` raises `ValueError` |
| `R4_envelope_mixing_deduplicated_and_uncorrected_arms_rejected` | PASS | Mixing deduplicated and uncorrected arms in one `CollectiveFixedCostEnvelope` raises `ValueError` |
| `R5_non_bool_deduplicate_or_crosses_fabric_arguments_rejected` | PASS | Non-boolean `deduplicate_backend_propagation` or `crosses_fabric` raises `TypeError` |
| `R6_step_outcome_rejects_local_deduction_or_over_deducted_collective_charge` | PASS | `StepCollectiveTimingOutcome` rejects propagation deduction on local collectives or deductions exceeding `min(source_transport_ps, propagation_reference_ps)` |

## Portable Reproduction

```bash
python examples/collective_propagation_dedup_v1/run_study.py \
  --check examples/collective_propagation_dedup_v1/results.json
```
