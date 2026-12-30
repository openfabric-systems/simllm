# Mixed-Media Ownership Crossing Qualification (`mixed_ownership_crossing_v1`, `BACK-45`)

## Verdict and Provenance

- **Study ID:** `mixed_ownership_crossing_v1`
- **Task closed:** `BACK-45` (`Precision; P1; M` in [backends.md](../../docs/modules/backends.md))
- **Verdict:** **`PASS`** (`void: false`, `calibration_claim: false`)
- **Expectations-only freeze commit:** `0d82519ffac4eaf5fe9651431d7b04fee024d0c2`
- **Frozen `expectations.json` SHA-256:** `9c842ba8d8ea69463609a6c4bcaf4f5059ae00144730d99701516377b0b4da6a`
- **Qualifying implementation commit (`run3`):** `ad4a62559035ce6b59ceea667a816a297e6b5b58`
- **Qualifying `results.json` SHA-256 (`run3`):** `7392ac80396b0aa073b8448dc3d1af4b5b43cecf565ecf4fdc3b4e90c1449e3a`

### Portable Reproduction Command

```bash
SIMLLM_DATA_ROOT="$SIMLLM_DATA_ROOT" \
SIMLLM_HTSIM_RNIC="$SIMLLM_HTSIM_RNIC" \
SIMLLM_TXT2BIN="$SIMLLM_TXT2BIN" \
SIMLLM_LOGGOPSIM="$SIMLLM_LOGGOPSIM" \
PYTHONPATH=. "$SIMLLM_VLLM_PYTHON" \
  examples/mixed_ownership_crossing_v1/run_study.py \
  --output-dir "$SIMLLM_DATA_ROOT/back45-runs/run3"
```

## Complete Execution History

All external run directories under `$SIMLLM_DATA_ROOT/back45-runs/` were preserved untouched without overwriting prior runs or widening any frozen predicate:

1. **`run1` (`dbb33640`):** Aborted before scoring or writing `results.json` with `UnboundLocalError: local variable 'cell_name' referenced before assignment` in `run_study.py` because a `del cell_name` statement sat inside the inner `for step in cell["steps"]:` loop. Fixed in `d001de52`.
2. **`run2` (`d001de52`, `results.json` SHA-256 `37efbd2e8a5a6cd1cc5d2c3a11d730a4029ab09e4d3c9a05a1c6408254c0cd83`):** Held all `8/8` fatal guards (`void: false`), passed all `6/6` exact-oracle rows to `0 ps`, and passed all `6/6` prospective behavioral instances, while `refusal_controls` scored `5/6`. Specifically, `R1` raised `LogGopsimFanInError` with the exact diagnostic `"receiver rank 0 from sources 2, 3"`, but asserted `len(sink_unack.provenance.invocations) == 0` on step 0 of `AABB`, whose artifact `1` (`dispatch`, `0 -> 2, 3`, 1-to-2 fan-out with `fan_in_detected == False`) legally executed one `LogGOPSim` call before artifact `2` (`combine`, `2, 3 -> 0`, 2-to-1 receiver fan-in) was refused pre-invocation.
3. **`run3` (`ad4a62559035ce6b59ceea667a816a297e6b5b58`, `results.json` SHA-256 `7392ac80396b0aa073b8448dc3d1af4b5b43cecf565ecf4fdc3b4e90c1449e3a`):** Updated `R1` in `run_study.py` to check `len(sink_unack.provenance.invocations) == 1` and `all(not inv.fan_in.fan_in_detected for inv in sink_unack.provenance.invocations)`, verifying that `LogGopsimFanInError` aborts before invoking `LogGOPSim` on the fan-in artifact. Scored **`VERDICT: PASS | guards=8/8 | exact=6/6 | behavioral=6/6 | refusals=6/6`**.

## Evidence Summary by Class (Kept Strictly Separate, Never Summed)

### 1. Fatal Guards (`8/8` Held)

| Guard ID | Status | What held |
|---|---|---|
| `G1_expectations_sha256_and_freeze_ancestry_verified` | HELD | `expectations.json` SHA-256 matched `9c842ba8...` and freeze commit `0d82519f...` was verified in `HEAD` ancestry (`ancestor_rc == 0`) |
| `G2_all_intervals_and_steps_conserve_realized_latency_and_rollup` | HELD | Across all `13` cells (`39` steps), per-artifact subintervals, `MediumAttribution`, `LatencyAttribution`, `TTFT` and decode `TPOT` totals conserved realized step latency to `0 ps` (`failures: 0`) |
| `G3_inactive_latency_buckets_are_identically_zero` | HELD | `queue_ps`, `control_ps`, `collective_base_ps`, `collective_floor_ps` and `collective_registration_ps` were `0 ps` across every active step (`failures: 0`) |
| `G4_backend_quiescence_and_three_step_request_completion` | HELD | Every `htsim_rnic` invocation verified physical quiescence and every cell completed all `3` tokens (`failures: 0`, `steps_checked: 39`) |
| `G5_per_artifact_medium_tuples_match_length_and_conserve_nvlink_service` | HELD | Per-artifact medium tuples matched phase counts and summed exactly to `nvlink_service_ps` (`failures: 0`) |
| `G6_far_from_crossing_all_remote_legacy_stripped_byte_identity` | HELD | Stripping the per-artifact medium projection from `all-remote-450` preserved `TTFT`, `TPOT` and attribution dictionaries identically (`3` stripped steps) |
| `G7_far_from_crossing_all_local_cells_invoke_zero_backends` | HELD | `all-local-450` and `all-local-225` executed `0` external backend runs with `0` fabric bytes and `0 ps` fabric latency across all `6` steps |
| `G8_clean_worktree_and_no_writes_outside_output_dir` | HELD | `allow_dirty: false` and `git status --porcelain` clean before and after execution |

### 2. Exact-Oracle Rows (`6/6` Passed)

| Oracle ID | Status | Observed result |
|---|---|---|
| `E1_stdlib_independent_recomputation_across_all_13_cells` | PASS | Independent standard-library recomputation matched `TTFT`, `TPOT`, token count, request media totals, per-artifact owners and masked service across all `13` cells (`0` mismatches) |
| `E2_far_from_crossing_mixed_attribution_v1_five_cells_exact_to_zero_ps` | PASS | All `5` `mixed_attribution_v1` baseline cells reproduced to `0 ps` with `near_crossing_count == 0` (`mixed-450` dominance ratio `51024/125 = 408.192x`, `mixed-225` `25512/125 = 204.096x`) |
| `E3_fluid_near_crossing_three_arm_closed_forms_exact` | PASS | `fluid-aabb-nv25` (`TTFT = 64,004,000 ps`, `fabric_ps = 64,000,000`, `masked.nvlink_ps = 48,000,000`, ratio `4/3`), `fluid-aabb-nv1875` (`TTFT = 64,004,000 ps`, `co_critical_ps = 64,000,000`, `masked = 0`, ratio `1/1`), `fluid-aabb-nv15` (`TTFT = 80,004,000 ps`, `nvlink_ps = 80,000,000`, `masked.fabric_ps = 64,000,000`, ratio `5/4`) |
| `E4_ingress_blind_loggopsim_combine_undercharge_exact` | PASS | `loggopsim-noingress-aabb-nv25` charged `[7,998,000, 4,999,000] x 4` ps across the `8` collectives (`12` `fan_in_detected` invocations across `3` steps), giving `TTFT = 55,996,000 ps` (`fabric_ps = 31,992,000`, `nvlink_ps = 24,000,000`) |
| `E5_local_ingress_aaab_placement_closed_form_exact` | PASS | `fluid-aaab-nv25` charged `12,000,000 ps` local NVLink ingress (`300,000 B` onto rank 0 at `25 GB/s`) versus `5,000,000 ps` single-flow remote fabric (`150,000 B` at `400 Gbit/s` + `2,000,000 ps` propagation), giving `TTFT = 96,004,000 ps` and `masked.fabric_ps = 40,000,000 ps` |
| `E6_inspect_step_crossing_exact_rational_ratios_and_counts` | PASS | `inspect_step_crossing` reported exact `Fraction` dominance ratios `4/3`, `1/1`, `5/4` on the fluid ladder and `25653/25000` (`8,208,960 / 8,000,000 = 1.02612`) on `packet-aabb-nv1875`, with `near_crossing_count == 8` under `near_factor = 2/1` |

### 3. Prospective Behavioral Instances (`6/6` Passed)

| Instance ID | Status | Mechanism and observed ownership flip |
|---|---|---|
| `B1_ingress_aware_fabric_flips_combine_ownership_from_nvlink_to_fabric` | PASS | Replacing ingress-blind `LogGOPSim` (`4,999,000 ps` combine < `6,000,000 ps` local NVLink) with ingress-aware `rnic-nn-fluid` (`8,000,000 ps`) or packetized `rnic-nn` (`8,208,960 ps`) flipped all `4` combine artifacts per step from `nvlink` to `fabric`, dropping request `TTFT.nvlink_ps` from `24,000,000 ps` to `0 ps` |
| `B2_fluid_nvlink_rate_ladder_flips_fabric_to_co_critical_to_nvlink` | PASS | Stepping local NVLink bandwidth `25 -> 18.75 -> 15 GB/s` flipped all `8` mixed collectives per step `fabric -> co-critical` (`+0 ps` step delta, `co_critical_ps = 64,000,000 ps`) and then `co-critical -> nvlink` (`+16,000,000 ps` step delta, `nvlink_ps = 80,000,000 ps`) |
| `B3_packetized_headers_and_slots_break_fluid_tie_toward_fabric_at_nv1875` | PASS | At `18.75 GB/s` (`8,000,000 ps` local NVLink), packetized `rnic-nn` headers and packet-slot serialization (`8,208,960 ps` per collective, `+208,960 ps`) broke the `1/1` fluid `co-critical` tie toward `fabric` across all `8` collectives (`TTFT = 65,675,680 ps`) |
| `B4_packetized_rnic_nn_flips_to_nvlink_and_masks_packetization_overhead_at_nv15` | PASS | At `15 GB/s` (`10,000,000 ps` local NVLink > `8,208,960 ps` packetized fabric), packetized `rnic-nn` flipped all `8` collectives from `fabric` to `nvlink`, matching fluid `TTFT == 80,004,000 ps` identically while hiding the extra `+1,671,680 ps` packetization work inside `masked.fabric_ps` (`65,671,680 > 64,000,000 ps`) |
| `B5_node_consolidation_aabb_to_aaab_flips_ownership_via_matched_receiving_capacity` | PASS | Consolidating ranks from `AABB` (`2+2`) to `AAAB` (`3+1`) at constant `25 GB/s` NVLink and `400 Gbit/s` fabric doubled local endpoint fan-in (`6,000,000 -> 12,000,000 ps`) while halving remote fabric fan-in (`8,000,000 -> 5,000,000 ps`), flipping all `8` collectives from `fabric` to `nvlink` (`TTFT.nvlink_ps = 96,000,000 ps`, `masked.fabric_ps = 40,000,000 ps`) |
| `B6_masked_service_non_additivity_across_crossing_boundary` | PASS | Realized `TTFT` strictly undercut `kernel_ps + raw_nvlink_work_ps + raw_fabric_work_ps` by the exact concurrent losing-medium work sum (`48,000,000`, `64,000,000` or `65,671,680 ps`), except at the exact `fluid-aabb-nv1875` `co-critical` tie where `masked` surplus dropped to `0 ps` because both media saturated simultaneously |

### 4. Refusal Controls (`6/6` Passed)

| Control ID | Status | Verified refusal boundary |
|---|---|---|
| `R1_unacknowledged_loggopsim_fan_in_refused_before_invocation` | PASS | `acknowledge_fan_in=False` raised `LogGopsimFanInError` naming `"receiver rank 0 from sources 2, 3"` before invoking `LogGOPSim` on the fan-in `combine` artifact (`len(invocations) == 1`, `0` fan-in invocations) |
| `R2_near_factor_below_unity_or_non_rational_rejected` | PASS | `inspect_step_crossing` rejected `Fraction(9, 10)` (`ValueError`) and boolean or binary-float `near_factor` (`TypeError`) |
| `R3_unsimulated_none_locality_rejected_by_crossing_inspector` | PASS | `inspect_step_crossing(result, None)` failed closed with `ValueError` |
| `R4_nvlink_outcome_missing_medium_projection_rejected` | PASS | `inspect_step_crossing` refused an NVLink-carrying outcome stripped of `local_phase_service_ps`, `base_phase_latency_ps` and `local_phase_medium` |
| `R5_ownership_flip_comparison_rejects_mismatched_artifact_count_or_operations` | PASS | `compare_step_ownership_flip` rejected both artifact-count mismatches and mutated `artifact_operation_ids` |
| `R6_composed_makespan_disagreement_rejected` | PASS | Corrupting `StepResult.step_latency_ps` relative to `sum(composed_phase_service_ps)` failed closed with `ValueError` |

## Scope Boundary

This study qualifies the mixed-media per-artifact ownership crossing mechanics, exact `co_critical_ps` tie-breaking, matched endpoint egress/ingress capacity accounting across local NVLink and remote fabric (`rnic-nn-fluid` and packetized `rnic-nn` vs ingress-blind `LogGOPSim`), and `inspect_step_crossing` / `compare_step_ownership_flip` inspection while preserving all five far-from-crossing `mixed_attribution_v1` baselines to `0 ps`. It makes no hardware silicon calibration claim (`calibration_claim: false`); simultaneous intra-node tensor-parallel plus cross-node expert-parallel graph planning remains tracked under `BACK-44`.
