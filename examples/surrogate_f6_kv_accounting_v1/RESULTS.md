# Surrogate F6 pricing and complete 10-action KV-accounting parity (`DEPLOY-20`)

## Provenance and run chronology

- Study ID: `surrogate_f6_kv_accounting_v1`
- Closed task: `DEPLOY-20`
- Calibration claim: `false` (scheduler, `StepResult`, `TTFT`/`TPOT`, and 10-action KV-accounting equivalence between live pinned `vLLM 0.27.1` and `SurrogateServingLoop`; no hardware kernel calibration claim is made)
- Initial expectations freeze commit: `801d7da9ea017141bb15fabaf4bb968a52d0c3b5`
- Pre-run expectations refreeze commit (committed before any implementation commit or study execution after unit-testing `SerialStepLowerer`'s whole-nanosecond 24-layer quantization `24 * (1,000,000 // 24,000) * 1,000 = 984,000 ps` per step): `7518354a83289cf98abf96beac6071997b908550`
- Frozen [expectations.json](expectations.json) LF-normalized SHA-256: `a8e835a7089f7041e6ddebb7f5def5f2d02825779c101c628a46780bc3821e30`
- Qualifying run commit (`run3`): `b56c62aca7b0f3f7b90c8e99ff38155a96fa9217`
- Qualifying [results.json](results.json) LF-normalized SHA-256: `2f114f6aee538b1df31b35fa17543b080fef387d47d7433f3f356ab6500d062a`
- Preserved external run history (retained untouched in sibling external run directories):
  1. `run1` (commit `7d915f7a`): pre-scoring harness `AttributeError` (`RequestMetric` has `completed_at_ps` and `token_index` rather than `first_token_at_ps` / `last_token_at_ps` / `token_count`) after all 25 worker subprocesses completed and before any check was scored or `results.json` written.
  2. `run2` (commit `eb0f7a83`, `results.json` SHA-256 `38109f3c3bf376ee7e38a0b2ac1ed07aaa8e8834c50c4bff99ec3664057f4820`): `VERDICT: FAIL | guards=6/6 | exact=4/4 | behavioral=4/4 | controls=5/6`. Every fatal guard (`6/6`), exact oracle (`4/4`), and prospective behavioral instance (`4/4`) passed; refusal control `R2`'s `slot-write` span-overflow sub-case (`token_end=999`) tripped the preceding `runner-kv-step` cross-check (`ValueError: ... disagrees with runner-kv-step schedule`) before reaching the block-table span guard (`exceeds`).
  3. `run3` (commit `b56c62ac`): isolated `R2`'s span-overflow sub-case from `runner-kv-step` rows so `R1` tests `runner-kv-step` schedule disagreement and `R2` tests direct `slot-write` block-table span overflow and unowned-block rejection; `VERDICT: PASS | guards=6/6 | exact=4/4 | behavioral=4/4 | controls=6/6`, reproducing every `run2` cell observation identically.

## Mechanism summary

- **Opt-in `SIMLLM_VLLM_ORACLE_KV_DETAIL=v3` (`simllm-vllm-framework-observation-v3` -> `simllm-vllm-kv-projection-v3`):** leaves `disabled`, `v1`, and `v2` (`vllm_kv_ownership_v1`) streams byte-identical while adding:
  1. Admitted `allocate_slots` `"slot-write"` spans (`[computed_before + num_new_computed_tokens, + num_new_tokens)`) across active `KVCacheManager.get_blocks(request_id)` blocks, projecting full-table `KvCacheAction.WRITE` operations rather than only `cache_full_blocks` zero-byte boundary commits.
  2. `SimModelRunner._model_forward` `"runner-kv-step"` per-step service verification (`24` Granite layers x `2,048` B = `49,152` B per written token), cross-checked 1-to-1 against surviving admitted `"slot-write"` intervals.
  3. `BIND_PREFIX` emission ahead of `RESERVE` when prefix blocks and new blocks co-occur in one `allocate_slots` admission, and homogeneous post-release `reference_count` `RELEASE` grouping followed by `FREE` strictly on discarded unhashed blocks.
- **Arrival-anchored `DeviceRuntimeStepSink(..., bookkeeping=...)`:** optional `BookkeepingLedger` forwarding into `CompletionReducer` plus `latest_request_metrics`, leaving `bookkeeping=None` release-anchored behavior byte-identical while reducing client-arrival queueing into `TTFT` (`first_token_queue_ps = 2,000,000 ps` on deferred `r2` in `f1-budget16-seqs2`) and preemption into `TPOT` (`2,000,000 ps` on `b` vs `1,000,000 ps` on `a` in `f3-blocks3-seqs2`).

## Fatal guards (`6/6` held, unscored)

| Guard ID | Scope | Observed | Held |
|---|---|---|---|
| `G1_expectations_sha256_freeze_ancestry_and_external_clean_worktree` | Freeze ancestry (`7518354a`), SHA-256, clean worktree, external output directory | `ancestor_rc=0`, `clean_worktree=true` | Yes |
| `G2_preserved_surrogate_conformance_and_byte_locked_deploy_sha256` | `7` `examples/surrogate_conformance_v1/*` files + `estimator.py` + `frontier.py` | `9` files checked, `0` mismatches | Yes |
| `G3_pinned_vllm_0271_scheduler_and_granite_model_config_sha256` | Pinned `vLLM 0.27.1`, `Scheduler` SHA-256, Granite config SHA-256, `0` CUDA bytes | `24` live subprocess runs verified | Yes |
| `G4_native_scheduler_output_and_causal_tuple_conserved_across_all_6_cells` | Direct native `SchedulerOutput`, causal tuple, and token conservation | `6` cells checked, `0` failures | Yes |
| `G5_kv_lifecycle_ledger_consumes_live_v3_and_surrogate_streams_cleanly` | `KvLifecycleLedger` replay on `usable_pool_spec` for live `v3` and surrogate | `6` cells checked, `0` failures | Yes |
| `G6_repeat_subprocess_v3_sidecar_and_projection_byte_determinism` | Fresh subprocess repeat on `f4-one-full-prefix-block` (`v3`) | `0` row or `kv_projection.json` diffs | Yes |

## Exact-oracle rows (`4/4` passed)

| Oracle ID | Scope | Observed | Passed |
|---|---|---|---|
| `E1_disabled_v1_v2_v3_step_and_legacy_projection_byte_preservation` | Identical `steps.jsonl` SHA-256 and output tokens across `disabled`/`v1`/`v2`/`v3`; preserved `v1` and `v2` schemas | `6` cells x `4` arms, `0` failures | Yes |
| `E2_surrogate_c_vs_python_and_published_60_digest_preservation` | All `23` `F1..F5` surrogate cells C-vs-Python parity + `60` published `F1`/`F2`/`F3`/`F5` digests | `23` cells, `0` parity or digest failures | Yes |
| `E3_runner_kv_step_one_to_one_slot_write_and_byte_conservation` | `SimModelRunner` `runner-kv-step` 1-to-1 match and `24`-layer byte conservation (`49,152` B/token) | `1,474,560` / `2,555,904` / `1,769,472` / `884,736` / `4,866,048` / `1,671,168` B (`0` failures) | Yes |
| `E4_zero_block_and_refcount_residual_against_live_block_pool` | Final `KvLifecycleLedger` `live`, `reclaimable`, and `free` counts vs live `BlockPool` | `6` cells, `0` failures | Yes |

## Prospective behavioral instances (`4/4` passed)

| Instance ID | Cell(s) | Observed summary | Passed |
|---|---|---|---|
| `B1_f6_f1_budget16_seqs2_exact_pricing_and_kv_accounting` | `f1-budget16-seqs2` | `F6` mismatch count `0` (`4` decision steps); `TTFT` `984,000` / `1,984,000` / `2,984,000 ps` (`first_token_queue_ps` `0` / `16,000` / `2,000,000 ps`), `TPOT` `1,000,000 ps`; exact `RESERVE`/`ALLOCATE`/`WRITE`/`RELEASE`/`FREE` counts (`3/3/7/3/3`), visits (`0/3/7/3/3`), spans (`48/48/30/48/48`), and `1,474,560` runner write bytes | Yes |
| `B2_f6_f3_blocks3_seqs2_exact_pricing_and_kv_accounting` | `f3-blocks3-seqs2` | `F6` mismatch count `0` (`5` decision steps); `TTFT` `984,000 ps` on `a` and `b`, preemption-widened `TPOT` `2,000,000 ps` on `b` vs `1,000,000 ps` on `a`; exact `RESERVE`/`ALLOCATE`/`WRITE`/`RELEASE`/`FREE`/`RECOMPUTE` counts (`4/4/6/3/3/1`), visits (`0/5/10/5/5/0`), spans (`80/80/52/80/80/16`), and `2,555,904` runner write bytes | Yes |
| `B3_f6_f4_one_full_prefix_block_exact_pricing_and_kv_accounting` | `f4-one-full-prefix-block` | `F6` mismatch count `0` (`2` decision steps, `first_token_at_ps` `984,000` and `2,984,000 ps`, `TTFT` `984,000 ps`); exact `BIND_PREFIX`/`TOUCH`/`RESERVE`/`ALLOCATE`/`WRITE`/`RELEASE`/`FREE` counts (`1/1/2/2/2/2/2`), visits (`1/1/0/3/4/4/2`), spans (`16/16/48/48/18/64/32`), and `884,736` runner write bytes | Yes |
| `B4_full_10_action_stream_bijection_and_ledger_equality_across_6_f6_f7_cells` | All `6` `F6` & `F7` cells | `0` mismatches across the complete `10`-action `KvCacheAction` alphabet under one block-ID bijection per cell, and field-identical `KvLifecycleLedger` `KvPoolAccounting` reports (`allocated`, `evicted`, `freed`, `reclaimable`, `free`, `prefix_hit_tokens`, `recomputed_tokens`, `peak_live_blocks`) | Yes |

## Mutation and refusal controls (`6/6` passed)

| Control ID | Observed diagnostic | Passed |
|---|---|---|
| `M1_record_num_new_tokens_corruption_transitions_pass_to_fail` | `baseline_mismatches=0, mutant_mismatches=2` | Yes |
| `M2_kv_stream_and_accounting_corruption_transitions_pass_to_fail` | `stream 0->2, accounting 0->5` | Yes |
| `M3_pricing_step_latency_corruption_transitions_pass_to_fail` | `baseline_mismatches=0, mutant_mismatches=1` | Yes |
| `R1_v3_bridge_refuses_runner_kv_step_token_mismatch` | `ValueError: allocation_epoch 1 slot-write schedule [('first', 17, 17)] disagrees with runner-kv-step schedule [('first', 18, 17)]` | Yes |
| `R2_v3_bridge_refuses_slot_write_span_or_unowned_block_corruption` | `ValueError: sidecar row 7 slot-write token_end=999 exceeds 2 active blocks of 16 tokens; ValueError: sidecar row 7 slot-write observed unowned block in (0, 0)` | Yes |
| `R3_oracle_kv_detail_rejects_unknown_selector` | `ValueError: SIMLLM_VLLM_ORACLE_KV_DETAIL must be v1, v2 or v3, got 'v4'` | Yes |

## Reproduction

```bash
PYTHONPATH=. python examples/surrogate_f6_kv_accounting_v1/run_study.py \
  --output-dir ../simllm_deploy20_repro
```
