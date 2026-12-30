# Results: Native vLLM KV Reserve Correlation and BlockPool Ownership (`vllm_kv_ownership_v1`)

## Verdict and Closure Summary

- **Verdict**: `NONVOID_WITH_HONEST_PRE_SPEC_MISS` (`void: false`, `calibration_claim: false`)
- **Closed tasks**: `VLLM-44` and `VLLM-47` in [docs/modules/adapters-vllm.md](../../docs/modules/adapters-vllm.md)
- **Frozen expectations commit**: `29891c6061ba05ec86d5046ab2e4ca7c0159b535` (`expectations.json` SHA-256 `09b1c628654b8a06f77a8cf2fad1df08aeb83dfa4a4e8077f09a9365463a9010`, committed before implementation and before any execution)
- **Scored run commit**: `f3521fac80ed71041264b002a1ec3d3cce8e7116` (`results.json` SHA-256 `0af901ff4c572e35802e7ced7c84f9d1c376888e15c2a1fb040deb34ff03e7ba`)

Every clause of `VLLM-44` (pre-decision `allocate_slots` instrumentation across `Scheduler`, `KVCacheManager`, and `BlockPool` with a total 1-to-1 reserve-decision join across admitted, preempting, retry, and waiting-deferred attempts while preserving `v1` and oracle-disabled bytes) and `VLLM-47` (exact pre- and post-transition `BlockPool` reference counts and hash-residency transitions separating `TOUCH` from `RETAIN`, emitting `FREE` strictly for discarded unhashed blocks, and passing transactional `KvLifecycleLedger` replay across exclusive, shared-live, released-cached, and preemption regimes at zero residual against live `BlockPool` state) holds across all six cells. One sub-field of prospective instance `B8` (`retry_induced_evictions`, observed `0` against frozen `1`) missed under the `max_num_batched_tokens = 80` cap and is retained unwidened alongside a strictly separate post-specified mechanism check (`PS1` at `max_num_batched_tokens = 96`). Per-layer service bytes remain under `VLLM-46`, and metric-live `StepResult` integration remains under `VLLM-11`.

## Run Chronology

All external run directories under `${SIMLLM_DATA_ROOT}/vllm44-47-runs/` are preserved untouched:

1. **`run1` (`8872a9dd`)**: Executed after freeze commit `29891c6061ba05ec86d5046ab2e4ca7c0159b535`. Completed the first three cells (`exclusive_prefix_b8`, `shared_live_prefix_b8`, and `released_cached_prefix_b8`, nine isolated subprocesses) and aborted pre-scoring before emitting `results.json` when `released_cached_prefix_b6` (`num_gpu_blocks_override = 6`, `96` total KV slot tokens) started `LLM(...)` with `max_model_len = 128 > 96`, raising stock vLLM `ValueError` in `_check_enough_kv_cache_memory`.
2. **`run2` (`1a2da07ffc01b9df636f456b35930b6e2d39ca17`)**: Lowered the worker harness's `max_model_len` and `max_num_batched_tokens` from `128` to `80` (above the maximum `65`-token sequence across all six cells). Completed all 19 isolated subprocesses non-void (`6/6` fatal guards, `12/12` exact-oracle rows, `6/6` refusal controls, and `9/10` prospective behavioral instances).
3. **`run3` (`f3521fac80ed71041264b002a1ec3d3cce8e7116`)**: Preserved `expectations.json` and the `9/10` prospective score unchanged, and appended one strictly separate post-specified discriminator check (`PS1`, `postspec_pressure_preemption_b8_cap96` at `max_model_len = 96` and `max_num_batched_tokens = 96`) testing the simultaneous-prefill batch-budget explanation for `B8`. Reproduced every prospective, exact-oracle, guard, and refusal outcome identically.

## Separate Evidence Classes

Evidence classes are reported separately and never summed:

| Evidence class | Passed | Total | Provenance | Summary |
|---|---:|---:|---|---|
| Fatal guards (`G1..G6`) | 6 | 6 | Prospective, unscored | Pinned vLLM `0.27.1` source hash (`c67bda28...`) and zero-CUDA qualification (`G1`), disabled and `v1` byte identity (`G2`), total 1-to-1 reserve-decision join (`G3`), clean `KvLifecycleLedger` consumption on all six `v2` cells (`G4`), zero invented memory-service bytes (`G5`), and byte-identical repeat subprocesses (`G6`). |
| Prospective behavioral instances (`B1..B10`) | 9 | 10 | Prospective (`29891c60`) | `B1..B7`, `B9`, and `B10` passed; `B8` matched `4/5` sub-fields and missed `retry_induced_evictions` (`0` observed vs `1` expected under `max_num_batched_tokens = 80`), kept unwidened. |
| Post-specified mechanism checks (`PS1`) | 1 | 1 | Post-specified (`f3521fac`) | Raising `max_num_batched_tokens` to `96 >= 3 * 28 = 84` prefills all three `28`-token prompts in step 1 so `pr-r2` hashes two full blocks (`32` tokens) before preemption, yielding `recomputed_tokens = 32`, `retry_induced_evictions = 1`, and exact `KvLifecycleLedger` parity with live `BlockPool`. |
| Exact-oracle rows (`E1..E12`) | 12 | 12 | Prospective (`29891c60`) | Zero per-operation reference-count discrepancy and zero final live, reclaimable, or free-unhashed block discrepancy against live `BlockPool` (`E1..E6`), plus exact `v1` bridge and oracle-disabled `StepRecord` agreement (`E7..E12`). |
| Refusal and negative controls (`R1..R6`) | 6 | 6 | Prospective (`29891c60`) | Invalid `SIMLLM_VLLM_ORACLE_KV_DETAIL` rejection (`R1`), malformed `TOUCH` or `RETAIN` refcount transition rejection (`R2`), invalid preemption `trigger_attempt_id` rejection (`R3`), duplicate `attempt_id` and decreasing `allocation_epoch` rejection (`R4`), `new_blocks_needed` mismatch rejection (`R5`), and `KvLifecycleLedger` rejection of legacy `v1` forced `TOUCH` and `FREE` on `shared_live_prefix_b8` (`R6`). |

## Cell-by-Cell Oracle Parity (`E1..E12`)

In stock vLLM `0.27.1` `BlockPool.__init__`, block `0` is reserved permanently as `null_block`, leaving `U = num_gpu_blocks - 1` usable blocks. Zero-byte metadata `WRITE` commits on `BlockPool.cache_full_blocks` (`hash_before = False -> hash_after = True`) mark full blocks `content = True` without fabricating memory-service bytes, while `FREE` is emitted strictly when `ref_after == 0` and no cache hash is retained:

| Cell ID | Usable blocks | `KvLifecycleLedger` final (`live`, `reclaimable`, `free`) | Live `BlockPool` final (`live`, `reclaimable_cached`, `free_unhashed`) | `v1` operation count (`E7..E12`) | Parity |
|---|---:|---|---|---:|---|
| `exclusive_prefix_b8` | 7 | `(0, 2, 5)` | `(0, 2, 5)` | 3 | Exact (`0` diff) |
| `shared_live_prefix_b8` | 7 | `(0, 2, 5)` | `(0, 2, 5)` | 8 | Exact (`0` diff) |
| `released_cached_prefix_b8` | 7 | `(0, 6, 1)` | `(0, 6, 1)` | 11 | Exact (`0` diff) |
| `released_cached_prefix_b6` | 5 | `(0, 5, 0)` | `(0, 5, 0)` | 12 | Exact (`0` diff) |
| `pressure_preemption_b10` | 9 | `(0, 6, 3)` | `(0, 6, 3)` | 12 | Exact (`0` diff) |
| `pressure_preemption_b8` | 7 | `(0, 6, 1)` | `(0, 6, 1)` | 20 | Exact (`0` diff) |

## Behavioral Audit and Causal Analysis of `B8`

- **Ownership and reference-count transitions (`BF1`: `B1..B4`, `4/4` passed)**:
  - `B1` (`exclusive_prefix_b8`): `ex-r0` (`36` prompt tokens, `max_tokens = 2`) allocates `3` blocks, hashes `2` full blocks via `cache_full_blocks`, leaves the `6`-token tail unhashed, releases all `3` blocks to `ref = 0`, and emits `FREE` only on the `1` unhashed tail (`reclaimable_blocks = 2`, `freed_blocks = 1`).
  - `B2` and `B3` (`shared_live_prefix_b8`): admitting `sh-r1` while `sh-r0` holds `[1, 2]` live transitions both prefix blocks `1 -> 2` (`retained_blocks = 2`, `retain_reference_count = 2`, `touched_blocks = 0`). When `sh-r1` finishes first, shared blocks release `2 -> 1` without `FREE` (`first_finisher_shared_release_ref_count = 1`) while `sh-r1`'s private tail frees; when `sh-r0` finishes second, shared blocks release `1 -> 0` into `RECLAIMABLE` (`second_finisher_shared_release_ref_count = 0`, `reclaimable_blocks = 2`, `freed_blocks = 2`). Legacy `v1` projection of this same cell fails `KvLifecycleLedger` replay in `R6` with `"bind-prefix names block '1', which holds no reusable content"`.
  - `B4` (`released_cached_prefix_b8`): after `rc-r0` releases `[1, 2]` to `ref = 0` with retained hashes, `rc-r1` revives both blocks `0 -> 1` via `TOUCH` (`rc_r1_touched_blocks = 2`, `rc_r1_touch_reference_count = 1`, `rc_r1_retained_blocks = 0`).
- **Capacity-driven prefix eviction (`BF2`: `B5..B6`, `2/2` passed)**:
  - Under `7` usable blocks (`B5`), `free_block_queue` holds `5` unhashed blocks at the head ahead of `2` cached blocks at the tail, so `rc-r2`'s `4`-block prefill consumes `4` unhashed blocks (`evicted_blocks = 0`, `reclaimable_blocks = 6`).
  - Under `5` usable blocks (`B6`), `free_block_queue` holds `3` unhashed blocks ahead of `2` cached blocks, so `rc-r2`'s `4`-block prefill consumes all `3` unhashed blocks plus `1` cached block, recording `evicted_blocks = 1` with `cause = "prefix-cache-capacity"` joined to `rc-r2`'s reserve attempt (`reclaimable_blocks = 5`).
- **Preemption correlation, retry, waiting deferral, and `B8` (`BF3`: `B7..B9`, `2/3` passed; `BF4`: `B10`, `1/1` passed)**:
  - `B7` (`pressure_preemption_b10`, `9` usable blocks): completes all three concurrent `28`-token requests with `refused_attempt_count = 0`, `preemption_count = 0`, and `recomputed_tokens = 0`.
  - `B8` (`pressure_preemption_b8`, `7` usable blocks): `pr-r1`'s decode growth across the `32 -> 33` boundary hits `available = 0 < required = 1`, recording `preempted_running_refusals = 1` (`consequence = "preempted-running"`), preempting `pr-r2` (`preempted_request_id = "pr-r2"`) with matching `correlation_id`, and succeeding on the immediate retry (`retry_attempt_index = 1`, `retry_outcome = "admitted"`). However, `retry_induced_evictions` observed `0` against frozen `1`.
  - **Mechanism of the `B8` miss (`0` vs `1` retry eviction) and `PS1` confirmation**: `expectations.md` derived `retry_induced_evictions = 1` assuming all three `28`-token prompts (`3 * 28 = 84` tokens) prefilled together in step 1 so `pr-r2` had reached `32` tokens (`2` hashed blocks) when preempted. Setting `max_num_batched_tokens = 80 < 84` in `run2` admitted `pr-r0` and `pr-r1` (`56` tokens) in step 1 and deferred `pr-r2`'s `28`-token prefill to step 2. Consequently, when `pr-r0` and `pr-r1` crossed `32 -> 33` tokens, `pr-r2` was one decode token behind at `31` tokens: block `5` (`0..16`) was full and hashed, while block `6` (`16..31`) was still partial and unhashed. In stock `BlockPool.free_blocks`, unhashed block `6` was prepended to the head of `free_block_queue` and hashed block `5` was appended to the tail, so `pr-r1`'s retry popped unhashed block `6` with `0` cache evictions. Post-specified check `PS1` runs the identical `pressure_preemption_b8` workload at `max_model_len = 96` and `max_num_batched_tokens = 96 >= 84`: all three prompts prefill in step 1, `pr-r2` hashes both blocks before preemption (`recomputed_tokens = 32`), `pr-r1`'s retry evicts `1` cached block (`retry_induced_evictions = 1`), and `KvLifecycleLedger` matches live `BlockPool` state identically.
  - `B9` and `B10`: `pr-r2` records `deferred_waiting_refusals = 1` (`consequence = "deferred-waiting"`) while waiting for `pr-r0` and `pr-r1` to finish, re-admits via `TOUCH` on surviving cached block `5` (`resumed_prefix_touched_blocks = 1`), and all `3` requests complete; replaying `pr-r1`'s refused attempt on a transactional `KvLifecycleLedger.clone()` raises `ValueError` while leaving parent ledger state untouched (`B10`).

## Reproduction Command

```bash
"${SIMLLM_VLLM_PYTHON:?set SIMLLM_VLLM_PYTHON}" \
  examples/vllm_kv_ownership_v1/run_study.py \
  --model "${HF_HOME:?set HF_HOME}/hub/models--ibm-granite--granite-3.0-1b-a400m-instruct/snapshots/ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445" \
  --output-dir "${SIMLLM_DATA_ROOT:?set SIMLLM_DATA_ROOT}/vllm44-47-runs/run3"
```
