# Directional MoE Dispatch and Combine Activation Precision (`moe_directional_precision_v1`)

## Summary and Task Closure

This study closes `TRAF-75` (`Precision; P1; M`) by propagating separate
expert-dispatch and expert-combine element byte widths (`MoeActivationPrecision`)
from pinned `vLLM 0.27.1` and `SGLang bfeae4e` configurations through execution
graphs, directional routed conservation (`RoutedTokenOwnership`), GOAL emission,
`SerialStepLowerer`, `ObservedStepLowerer`, `lower_routed_step`,
`DeviceRuntimeStepSink`, and `HtsimStepSink`, while preserving the symmetric
model-dtype baseline (`None` bypass and `MoeActivationPrecision(2, 2)`) byte for
byte. No hardware calibration claim is made (`calibration_claim: false`).

## Chronology and Disclosed External Runs

All four external run directories are preserved untouched:

1. **Freeze 1 (`8d9497f56281f9f62eb7f4d2827c3f8b7b74ce16`)**:
   [expectations.md](expectations.md) and [expectations.json](expectations.json)
   (LF SHA-256 `40fcfdb450275112e3c7954b4fbbe3dff97334324a85f3c52dfb9be60398cbae`)
   were committed before any implementation code.
2. **`run1` (pre-scoring runner abort)**: aborted in `_run_htsim_chain` before
   writing a result record because `HtsimRequestMetricReducer.totals()` returns
   a tuple of `RequestLatencyTotals` rows rather than a dictionary keyed by
   request ID. Fixed in `44e63dae`.
3. **`run2` (scored against Freeze 1, preserved in [results_v1.json](results_v1.json))**:
   evaluated `44e63daef16379cb21c30c8598d01f1dd2cba3c4` with verdict `NONVOID`
   (`6/6` fatal guards, `6/6` exact-oracle rows, `4/6` prospective behavioral
   instances, `6/6` refusal controls). `B3` (`0.974803` vs `[0.77, 0.85]`) and
   `B4` (`0.949606` vs `[0.55, 0.68]`) refuted Freeze 1's sub-MTU `2`-token
   decode fluid-plus-header approximation because `htsim_rnic` paces every
   single-packet flow (`0 < p_j <= 4,096 B`) at one full `4,160 B` (`83,200 ps`
   at `400 Gbit/s`) MTU slot:
   $$t_j = 2{,}000{,}000 + j \cdot 83{,}200 + (p_j + 64) \cdot 20\text{ ps}$$
   so halving `1,024..4,096 B` payloads keeps packet count `K` invariant (`1`
   packet per active peer) and shrinks only the final store-and-forward hop
   `(p_K + 64) \cdot 20` ps. Freeze 1 and [results_v1.json](results_v1.json) are
   retained unchanged without widening any band.
4. **Freeze 2 (`c27ad762dfc5b253c06206c6811c31465bbb4a13`)**:
   [expectations_v2.md](expectations_v2.md) and
   [expectations_v2.json](expectations_v2.json) (LF SHA-256
   `f61d94b67a41f56a37d2ec42f2d19795cd0134c7cce0f4936b497cba4f62ae28`) were
   committed before constructing or running three untouched decode cells: an
   untouched `B = 1` sub-MTU decode step testing the single-packet pacer formula
   at `0 ps` tolerance (`E7`), and untouched `B = 24` and `B = 32` multi-MTU
   batched decode steps (`B3` and `B4`, `17..25` vectors per peer = `17..50 KiB`
   spanning `5..13` MTU packets).
5. **`run3` (pre-scoring runner abort)**: aborted in
   `_run_single_htsim_decode_step` before writing a result record because
   `SerialStepTiming.layer_calc_ns` is a `24`-tuple of per-layer nanosecond
   integers. Fixed with `sum(layer_calc_ns) * 1000` in `36fbe992`.
6. **`run4` (scored against Freeze 2, committed in [results.json](results.json))**:
   evaluated `36fbe992d61f849364042e28459f346936221647` with verdict `NONVOID`:
   `6/6` fatal guards, `6/6` prospective behavioral instances (including both
   untouched `B = 24` and `B = 32` multi-MTU batched decode cells), `6/6`
   refusal controls, and `6/7` exact-oracle rows (`E1..E6` all `true`; in `E7`,
   all four untouched `B = 1` packet pacer timestamps matched to `0 ps` and
   `25` vectors per peer per layer held identically, while a hand-multiplied
   redundant byte field in `expectations_v2.json` wrote `164 * 25 * 2,048 =
   8,396,800` instead of `24 * 7 * 25 * 2,048 = 168 * 25 * 2,048 = 8,601,600`,
   ledgered honestly as `F1` without editing `expectations_v2.json`, alongside
   post-specified `PS1`).

## Evidence Classes (Reported Separately, Never Summed)

### 1. Fatal Guards (`6 / 6` Unscored)

| Guard | Status | Evidence |
|---|---|---|
| `G1_expectations_v1_and_v2_sha256_and_freeze_commit_ancestry_verified` | PASS | Freeze 1 `8d9497f5` (`40fcfdb4...`) and Freeze 2 `c27ad762` (`f61d94b6...`) both verified as ancestors of `36fbe992` |
| `G2_live_pinned_vllm_and_sglang_subprocesses_execute_cleanly` | PASS | Live subprocesses ran pinned `vLLM 0.27.1` and `SGLang 0.5.19.dev345+gbfeae4e79` |
| `G3_directional_conservation_holds_across_all_captured_batched_and_single_engine_arms` | PASS | `routed_moe_conservation` passed across all captured, uniform, and batched (`B = 1, 2, 24, 32`) arms |
| `G4_all_lowered_execution_graphs_and_collective_plans_validate_cleanly` | PASS | `validate_execution_graph` passed across every lowered step and precision arm |
| `G5_evidence_classes_reported_separately_and_never_summed` | PASS | Four classes reported in separate ledgers and tables |
| `G6_worktree_clean_and_no_calibration_claim_asserted` | PASS | Clean git worktree at run time and `calibration_claim: false` |

### 2. Exact-Oracle Rows (`6 / 7` Pre-Registered Freeze 2; `6 / 6` Freeze 1; `1 / 1` Post-Specified `PS1`)

| Oracle ID | Status | Frozen Oracle | Observed |
|---|---|---|---|
| `E1_vllm_and_sglang_framework_config_directional_precision_extraction_exact` | PASS | `vLLM`: BF16 `(2, 2)`, block-FP8 `(1, 2)`, non-reducing `None`, bypass `None`; `SGLang`: `deepep` FP8 `(1, 2)`, BF16 override `(2, 2)`, `mori` FP8 `(1, 2)`, `mori` FP8 combine `(1, 1)`, `none` or bypass `None` | Exact `9/9` match in live `vLLM 0.27.1` and `SGLang bfeae4e` |
| `E2_routed_and_uniform_directional_byte_tables_and_conservation_exact` | PASS | Dispatch `[8,605,696, 538,624, 536,576, 534,528]` at `2 B` and `[4,302,848, 269,312, 268,288, 267,264]` at `1 B`; combine independent (`2x` under `dir_1_2`, `1x` under `low_1_1`) | `0 B` residual across all 4 steps in both captured and uniform routing |
| `E3_symmetric_bypass_and_explicit_2_2_preserve_baseline_graph_goal_and_packet_timings_exact` | PASS | Step-0 graph SHA-256 `c4e4cdd9...`, GOAL SHA-256 `232910ad...`, and `rnic-nn` latencies `[504,065,600, 176,857,600, 176,939,520, 176,881,600]` ps | Identical digests and `0 ps` difference for both `None` bypass and `sym_2_2` |
| `E4_coarse_device_runtime_source_and_receiver_ingress_ttft_tpot_exact` | PASS | `receiver_ingress=True` `TTFT` `393,931,840 -> 307,874,880 -> 221,817,920` ps and `TPOT` `71,199,040 -> 65,833,280 -> 60,467,520` ps; source-only `TTFT` `247,786,560 -> 161,729,600 -> 148,745,280` ps | `0 ps` residual across all 18 `CoarseDeviceRuntime` timestamps |
| `E5_htsim_rnic_nn_fluid_ttft_tpot_and_86056960_ps_phase_halving_exact` | PASS | `rnic-nn-fluid` `TTFT` `489,931,888 -> 403,874,928 -> 317,817,968` ps (`-86,056,960` ps per halved phase) and mean `TPOT` `167,199,088 -> 161,833,328 -> 156,467,568` ps (`-5,365,760` ps per halved phase) | `0 ps` residual across all steps and phase-halving deltas |
| `E6_observed_dbo_microbatch_routed_compute_and_sequenced_goal_lowering_exact` | PASS | Identical directional `(dispatch, combine)` bytes across `ObservedStepLowerer` two-microbatch DBO, `RoutedComputeConfig`, `step_moe_message_sequences`, and `render_sequenced_step_goal` | Exact byte parity (`(538,624, 538,624)`, `(269,312, 538,624)`, `(269,312, 269,312)`) and validated request fidelity |
| `E7_untouched_b1_sub_mtu_decode_packet_pacer_network_time_exact` | FAIL (`F1`) | `B = 1` packet network times `125,982,720`, `125,491,200`, `124,999,680` ps (`491,520` ps delta) and `per_peer_vectors_each_layer = 25` (`b32` redundant constant written as `8,396,800` / `4,198,400`) | All four untouched `B = 1` timestamps matched to `0 ps` (`125,982,720`, `125,491,200`, `124,999,680`, `491,520` ps) and `25` vectors/peer/layer held; `24 * 7 * 25 * 2,048 = 8,601,600` (`4,300,800` at `1 B`), exposing `164` vs `168` (`24 * 7`) hand-multiplication error in `expectations_v2.json` |
| `PS1_post_specified_b32_factorized_byte_product` (post-specified, unscored) | PASS | `24 * 7 * 25 * 2,048 = 8,601,600` B (`sym_2_2`) and `24 * 7 * 25 * 1,024 = 4,300,800` B (`dir_1_2` dispatch and `low_1_1` dispatch/combine) | `8,601,600` B and `4,300,800` B (`0 B` residual) |

### 3. Prospective Behavioral Instances (`6 / 6` Freeze 2; Retained Freeze 1 `4 / 6` Ledgered Separately)

| Instance ID | Freeze 2 Status | Frozen Band / Relation | Observed (`run4`) | Retained Freeze 1 (`run2`) |
|---|---|---|---|---|
| `B1_packet_rnic_nn_prefill_excess_ratio_fp8_dispatch_bf16_combine_in_band` | PASS | `[0.735, 0.770]` | `0.761939` (`273,049,600 / 358,361,600` ps) | PASS (`0.761939`) |
| `B2_packet_rnic_nn_prefill_excess_ratio_fp8_dispatch_fp8_combine_in_band` | PASS | `[0.490, 0.530]` | `0.523878` (`187,737,600 / 358,361,600` ps) | PASS (`0.523878`) |
| `B3_untouched_multi_mtu_batched_decode_b24_and_b32_excess_ratio_fp8_dispatch_bf16_combine_in_band` | PASS | `[0.730, 0.800]` at both `B = 24` and `B = 32` | `B = 24`: `0.759634`; `B = 32`: `0.769166` | Freeze-1 `2`-token sub-MTU `B3` REFUTED (`0.974803` vs `[0.77, 0.85]`) |
| `B4_untouched_multi_mtu_batched_decode_b24_and_b32_excess_ratio_fp8_dispatch_fp8_combine_in_band` | PASS | `[0.480, 0.580]` at both `B = 24` and `B = 32` | `B = 24`: `0.519268`; `B = 32`: `0.538332` (`7 / 13 = 0.53846` packet ratio) | Freeze-1 `2`-token sub-MTU `B4` REFUTED (`0.949606` vs `[0.55, 0.68]`) |
| `B5_strict_ttft_and_tpot_ordering_and_200g_400g_inverse_rate_scaling_across_chains` | PASS | `bypass == sym_2_2 > dir_1_2 > low_1_1` across all 4 chains; `200G / 400G` prefill excess in `[1.95, 2.05]` | Strict inequality on every chain; `200G / 400G` ratios `2.000000` across all 3 arms | PASS (`2.000000`) |
| `B6_observed_two_microbatch_dbo_overlap_reduces_decode_latency_in_all_three_precisions` | PASS | `T_dbo < T_serial` in all 3 modes and `T_dbo(2,2) > T_dbo(1,2) > T_dbo(1,1)` | `58,977,280 < 69,544,960`, `53,591,040 < 64,158,720`, `53,488,640 < 58,772,480` ps | PASS |

### 4. Refusal Controls (`6 / 6`)

| Control ID | Status | Verified Failure Mode |
|---|---|---|
| `R1_invalid_moe_activation_precision_widths_and_types_rejected` | PASS | Zero, negative, boolean, float widths and non-`MoeActivationPrecision` tuples raise `ValueError` or `TypeError` |
| `R2_sub_byte_nvfp4_and_fp4_framework_moe_configs_rejected_fail_closed` | PASS | `vLLM` `nvfp4` and `SGLang` `SGLANG_MORI_COMBINE_DTYPE=fp4` raise `NotImplementedError` |
| `R3_unknown_framework_moe_dispatch_or_combine_dtype_rejected_fail_closed` | PASS | Unrecognized framework MoE activation/combine dtype strings raise `ValueError` |
| `R4_directional_conservation_rejects_unscaled_1_1_combine_under_1_2_ownership` | PASS | Unscaled `1,024 B` combine under `(1, 2)` ownership flags `owner-egress` and `transpose-symmetry` violations |
| `R5_directional_conservation_rejects_non_vector_multiple_dispatch_or_combine_bytes` | PASS | Non-vector-multiple `(1,500 B, 3,000 B)` payloads under `(1,024 B, 2,048 B)` ownership flag `vector-granularity` |
| `R6_lower_step_observations_rejects_stale_symmetric_observed_pair_table_under_1_2_plan` | PASS | Stale `(2, 2)` observed MoE pair tables against `MoeActivationPrecision(1, 2)` raise `ValueError` |

## Portable Reproduction

```bash
python examples/moe_directional_precision_v1/run_study.py \
  --check examples/moe_directional_precision_v1/results_v1.json
python examples/moe_directional_precision_v1/run_study.py \
  --check examples/moe_directional_precision_v1/results.json
```
