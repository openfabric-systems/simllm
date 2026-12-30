# Pre-Registration: Native vLLM KV Reserve Correlation and BlockPool Ownership (`vllm_kv_ownership_v1`)

## Scope and Governing Tasks

This study pre-registers closure evidence for two open `P1; M` precision tasks
in `docs/modules/adapters-vllm.md`:

- **`VLLM-44`**: instrument the owning `Scheduler`, `KVCacheManager`, and
  `BlockPool` objects before every `allocate_slots` capacity check and carry
  `attempt_id`, `attempt_index`, `allocation_epoch`, `outcome`, and native
  `correlation_id` through reserve, prefix bind, touch, and retain, eviction,
  allocation, hash commit, release, and preemption, establishing a total
  one-to-one join for successful and refused attempts (including the exact
  preemption consequence and waiting-queue deferral) without changing the
  first-slice `v1` sidecar or projection or oracle-disabled bytes.
- **`VLLM-47`**: replace the `v1` KV bridge's forced prefix `TOUCH` and
  release-then-`FREE` projection with native `BlockPool` reference counts and
  hash-residency state observed before and after each pool transition,
  emitting exact `reference_count` values, `TOUCH` (`0 -> 1` on reclaimable
  cached blocks) versus `RETAIN` (`k -> k + 1` for `k >= 1` on live blocks),
  `FREE` strictly for discarded unhashed content (`ref_cnt == 0` with no
  retained cache hash), and successful `KvLifecycleLedger` consumption across
  an exclusive prefix, a shared live prefix, and a released cached prefix while
  preserving `v1` and oracle-disabled bytes identically.

Per-layer memory-service bytes (`READ` and `WRITE` byte demand on the
metric-live path) remain explicitly out of scope under `VLLM-46`, and metric
chain integration into `StepResult`, TTFT, and TPOT remains under `VLLM-11`;
`calibration_claim` is `false`.

## Swept Parameters and Cell Matrix

All six cells run in isolated subprocesses against pinned stock vLLM `0.27.1`
(`scheduler.py` SHA-256
`c67bda2886b52865ddafabaae7d797c359e930752f374421a33e537d94a5f45a`) using
`SimWorker` (`SIMLLM_VLLM_WORKER_MODE=skeleton`, `SIMLLM_VLLM_MODE=virtual`,
`VLLM_USE_V2_MODEL_RUNNER=0`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`,
`VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1`), Granite
`ibm-granite/granite-3.0-1b-a400m-instruct` (`ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445`),
`block_size = 16` tokens, `enable_prefix_caching = True`, and
`enable_chunked_prefill = False`. In stock `BlockPool.__init__`, block `0` is
popped permanently as `null_block`, so `num_gpu_blocks_override = B` provides
`U = B - 1` usable pool blocks (`16 * (B - 1)` usable KV slot tokens).

Two parameters are swept:

1. **Workload regime** (`exclusive_prefix`, `shared_live_prefix`,
   `released_cached_prefix`, `pressure_preemption`).
2. **Configured pool capacity** `num_gpu_blocks_override` in `{6, 8, 10}`
   (`5`, `7`, and `9` usable blocks).

| Cell ID | Regime | `num_gpu_blocks` (`usable`) | Request Structure | First-Principles Mechanism Prediction |
|---|---|---:|---|---|
| `exclusive_prefix_b8` | `exclusive_prefix` | `8` (`7`) | `ex-r0`: `36` prompt tokens (`2` full blocks + `4` tail tokens), `max_tokens=2` (`38` final tokens) | Allocates `3` blocks (`ref=1`); `cache_full_blocks` hashes `2` full blocks (`0..32`) and leaves the partial tail block unhashed; completion emits `RELEASE(ref=0)` on all `3` blocks and `FREE(ref=0)` on the `1` unhashed tail only (`freed_blocks=1`, `reclaimable_blocks=2`). |
| `shared_live_prefix_b8` | `shared_live_prefix` | `8` (`7`) | `sh-r0` (`36` prompt, `max_tokens=4`) prefilled at step 0; `sh-r1` (`32` shared prefix + `4` distinct tail, `max_tokens=2`) admitted before step 1 while `sh-r0` is live | `sh-r1` hits `sh-r0`'s `2` live prefix blocks (`ref: 1 -> 2`), emitting `RETAIN(ref=2)` and zero `TOUCH`; `sh-r1` finishes first (`ref: 2 -> 1` on shared blocks with zero `FREE`, `FREE` on `sh-r1`'s private tail); `sh-r0` finishes second (`ref: 1 -> 0` to `RECLAIMABLE` on shared blocks, `FREE` on `sh-r0`'s private tail; `freed_blocks=2`, `reclaimable_blocks=2`). |
| `released_cached_prefix_b8` | `released_cached_prefix` | `8` (`7`) | Sequential `rc-r0` -> `rc-r1` (`32` shared prefix + `4` distinct tail, `max_tokens=2`) -> `rc-r2` (`64` disjoint prompt, `max_tokens=1`) | After `rc-r0` finishes, `[1, 2]` sit at `ref=0` with retained hashes (`RECLAIMABLE`); `rc-r1` transitions them `0 -> 1` via `TOUCH(ref=1)` (zero `RETAIN`); `rc-r2` needs `4` blocks from `5` unhashed + `2` cached free-queue blocks, popping `4` unhashed blocks (`evicted_blocks=0`, final `reclaimable_blocks=6`). |
| `released_cached_prefix_b6` | `released_cached_prefix` | `6` (`5`) | Identical sequential `rc-r0` -> `rc-r1` -> `rc-r2` sequence under `5` usable blocks | After `rc-r1` finishes, `free_block_queue` holds `3` unhashed blocks ahead of `2` cached blocks; `rc-r2`'s `4`-block allocation pops all `3` unhashed blocks plus `1` cached block, forcing `evicted_blocks=1` (`cause="prefix-cache-capacity"`, correlated to `rc-r2`'s reserve attempt) and final `reclaimable_blocks=5`. |
| `pressure_preemption_b10` | `pressure_preemption` | `10` (`9`) | Concurrent `pr-r0`, `pr-r1`, `pr-r2` (`28` distinct prompt tokens each, `max_tokens=7`, crossing `32 -> 33` tokens on decode) | Peak demand is `3 * 3 = 9` blocks `<= 9` usable blocks: `0` refused reserve attempts, `0` preemptions, `0` recomputed tokens. |
| `pressure_preemption_b8` | `pressure_preemption` | `8` (`7`) | Identical `pr-r0`, `pr-r1`, `pr-r2` workload under `7` usable blocks | All `3` requests fit at prefill (`6 <= 7`); crossing `32 -> 33` tokens leaves `pr-r0` taking block `7` (`0` free), `pr-r1`'s reserve attempt is refused (`required=1 > available=0`, `consequence="preempted-running"`), preempting `pr-r2` (`2` hashed blocks freed) with matching `correlation_id`, `pr-r1`'s immediate retry (`attempt_index=1`) succeeds and evicts `1` cached block, `pr-r2` hits at least `1` waiting-queue deferral (`consequence="deferred-waiting"`) while `pr-r0` and `pr-r1` finish, then re-admits via `TOUCH` on its surviving cached block and completes. |

## Evidence Classes (Reported Separately, Never Summed)

1. **Fatal guards (`G1..G6`, unscored)**: Pinned vLLM `0.27.1` source and zero-CUDA
   qualification (`G1`), byte-identical `StepRecord` and token outputs across
   disabled, `v1`, and `v2` arms plus `v1` schema preservation (`G2`), total
   1-to-1 reserve-attempt join across all admitted, preempting, and deferred
   decisions (`G3`), clean `KvLifecycleLedger.consume(...)` execution across
   all 6 `v2` cells (`G4`), zero invented memory-service bytes (`G5`), and
   repeat-subprocess determinism (`G6`). Any guard failure marks the run
   `VOID`.
2. **Prospective behavioral relations (`B1..B10` across 4 families `BF1..BF4`)**:
   Exact ownership counts and reference counts (`B1..B4`), capacity-driven
   prefix-cache eviction (`B5..B6`), capacity-driven reserve refusal,
   preemption retry, and waiting deferral (`B7..B9`), and transactional
   `KvLifecycleLedger.clone()` refusal replay (`B10`).
3. **Exact-oracle rows (`E1..E12`)**: Zero per-operation reference-count and
   final cached-block disagreement against live `BlockPool` state (`E1..E6`),
   and exact `v1` bridge and oracle-disabled agreement across all 6 cells
   (`E7..E12`).
4. **Refusal and negative controls (`R1..R6`)**: Invalid detail selector
   (`R1`), inconsistent `TOUCH` and `RETAIN` reference transition (`R2`), invalid
   preemption `trigger_attempt_id` (`R3`), duplicate `attempt_id` or decreasing
   `allocation_epoch` (`R4`), `new_blocks_needed` vs allocated-block-count
   mismatch (`R5`), and `KvLifecycleLedger` rejection of the legacy `v1`
   forced-`TOUCH` and forced-`FREE` projection on `shared_live_prefix_b8` (`R6`).

## Reproduction Command

```bash
"${SIMLLM_VLLM_PYTHON:?set SIMLLM_VLLM_PYTHON}" \
  examples/vllm_kv_ownership_v1/run_study.py \
  --model "${HF_HOME:?set HF_HOME}/hub/models--ibm-granite--granite-3.0-1b-a400m-instruct/snapshots/ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445" \
  --output-dir "${SIMLLM_DATA_ROOT:?set SIMLLM_DATA_ROOT}/vllm_kv_ownership_v1/run1"
```
