# Surrogate F6 Pricing and Complete KV Accounting Expectations (`surrogate_f6_kv_accounting_v1`, `DEPLOY-20`)

## Scope and Hypothesis

This pre-registered study closes `DEPLOY-20` (`Precision; P1; M` in
`docs/modules/deploy.md`) without mutating any historical artifact of
`examples/surrogate_conformance_v1` or the byte-locked `simllm/deploy/estimator.py`
and `simllm/deploy/frontier.py` surfaces.

In `surrogate_conformance_v1`, family `F6` (`f1-budget16-seqs2`,
`f3-blocks3-seqs2`, and `f4-one-full-prefix-block`) failed on three mechanisms:

1. Decision-step `step_index` drift on `f4-one-full-prefix-block` across an
   inter-arrival gap (subsequently closed by `DEPLOY-19` in
   `surrogate_loop_precision_v1`).
2. `RESERVE` and scheduled-slot `WRITE` accounting present in
   `SurrogateServingLoop` but absent from the legacy `v1` live sidecar.
3. Cache-enabled `FREE` accounting on `f4-one-full-prefix-block`, where the
   legacy `v1` bridge emitted `FREE` on retained cached prefix blocks (`4`
   blocks, `64` tokens) instead of strictly on discarded unhashed blocks (`2`
   blocks, `32` tokens).

Opt-in `SIMLLM_VLLM_ORACLE_KV_DETAIL=v3` (`simllm-vllm-framework-observation-v3`
and `simllm-vllm-kv-projection-v3`) combines `VLLM-44` pre-decision
`allocate_slots` reserve identity, `VLLM-47` native `BlockPool` reference-count
and hash-residency ownership (homogeneous-ref `RELEASE` plus unhashed-only
`FREE`), and model-runner / slot-allocation `WRITE` observation
(`slot-write` joined 1-to-1 against `SimModelRunner._model_forward`
`runner-kv-step` across all `24` Granite layers) while preserving
oracle-disabled, `v1`, and `v2` outputs byte-for-byte.

## Frozen Acceptance Surface (Kept in Strictly Separate Evidence Classes)

### 1. Fatal Guards (`G1`..`G6`)

- `G1`: `expectations.json` matches its frozen SHA-256, the expectations-only
  freeze commit is an ancestor of `HEAD` and is the last commit touching
  `expectations.json`, `--output-dir` lies outside the git checkout, and the
  tracked worktree is clean.
- `G2`: all seven tracked files of `examples/surrogate_conformance_v1` plus
  `simllm/deploy/estimator.py` and `simllm/deploy/frontier.py` match their
  frozen LF-normalized SHA-256 digests byte-for-byte.
- `G3`: live subprocesses execute against pinned `vLLM 0.27.1`, scheduler
  source SHA-256 `c67bda2886b52865ddafabaae7d797c359e930752f374421a33e537d94a5f45a`,
  and local Granite `config.json` SHA-256
  `ca4bb3a5c1bdef988ab413e0d731640446da65316e4ed16de3666cd96ecc3a0b` with zero
  CUDA memory allocated.
- `G4`: across all `6` live cells (`f1-budget16-seqs2`, `f3-blocks3-seqs2`,
  `f3-blocks5-seqs2`, `f4-zero-full-prefix-blocks`, `f4-one-full-prefix-block`,
  `f4-several-full-prefix-blocks`), raw `SchedulerOutput` probes match paired
  step projections, causal tuples match the frozen cell definitions, and tokens
  are conserved on both live and surrogate paths.
- `G5`: `KvLifecycleLedger` transactionally consumes both the live `v3`
  projection and the `SurrogateServingLoop` KV stream on every cell, ending
  with `live_blocks == 0`, `reserved_blocks == 0`, and
  `live_blocks + reclaimable_blocks + free_blocks == capacity_blocks`.
- `G6`: repeating `f4-one-full-prefix-block` in a fresh `v3` subprocess
  reproduces identical sidecar rows (modulo `process_id` on `plugin-active`)
  and byte-identical `v3` KV projection JSON.

### 2. Prospective Behavioral Instances (`B1`..`B4`)

- `B1` (`f1-budget16-seqs2`), `B2` (`f3-blocks3-seqs2`), and `B3`
  (`f4-one-full-prefix-block`): live `v3` and `SurrogateServingLoop` match
  `0` mismatches on:
  - Identical-lowerer `SerialStepLowererConfig` + `DeviceRuntimeStepSink`
    `StepResult` streams (`live_replay == first` and `surrogate_priced == first`).
  - Release-anchored and arrival-anchored (`CompletionReducer` with
    `RequestBookkeeper` arrival records) per-request `TTFT`, `TPOT`,
    `first_token_at_ps`, `last_token_at_ps`, `first_token_queue_ps`, and
    `token_count` to `0 ps`, matching the frozen integer closed forms in
    `expectations.json` (where `SerialStepLowerer` lowers `FixedStepProvider`'s
    `1,000,000 ps` fused step across `24` Granite layers at whole GOAL
    nanoseconds `24 * (1_000_000 // 24_000) * 1,000 = 984,000 ps` per step,
    releasing steps at `1,000,000 ps` intervals).
  - Complete `_kv_accounting_summary` (`action_counts`, `token_spans`, and
    `block_visits`) with zero dropped or filtered actions.
- `B4`: across all `6` `F6` and `F7` cells, ordered `compare_kv_streams` over
  the complete 10-action KV alphabet (`allocate`, `bind-prefix`, `evict`,
  `free`, `recompute`, `release`, `reserve`, `retain`, `touch`, `write`) matches
  at `0` mismatches under one stable block-identity bijection per cell, and
  `KvLifecycleLedger` `KvPoolAccounting` reports match field-for-field between
  live `v3` and `SurrogateServingLoop`.

### 3. Exact-Oracle Rows (`E1`..`E4`)

- `E1`: `disabled`, `v1`, `v2`, and `v3` live runs emit byte-identical
  `StepRecord` JSONL and token outputs across all `6` cells, while `v1` and `v2`
  retain their exact historical projection schemas and invariants.
- `E2`: all `23` frozen `F1`..`F5` surrogate cells remain byte-identical
  between native C acceleration and Python reference execution, and all `60`
  published `F1`, `F2`, `F3`, and `F5` SHA-256 digests match.
- `E3`: `SimModelRunner._model_forward` `runner-kv-step` rows join 1-to-1 with
  every executed `slot-write` across all `6` cells and conserve
  `24 * 2 * 8 * 64 * 2 = 49,152` aggregate KV write bytes per scheduled new
  token (`1,474,560`, `2,555,904`, and `884,736` bytes on the three `F6` cells).
- `E4`: final `KvLifecycleLedger` occupancy on `usable_pool_spec` matches the
  directly inspected live `vLLM` `BlockPool` state (`0` block or refcount
  residual) across all `6` cells.

### 4. Mutation and Refusal Controls (`M1`..`M3`, `R1`..`R3`)

- `M1`: `+1` `num_new_tokens` record mutation transitions `PASS -> FAIL`.
- `M2`: KV action/span mutation transitions both `F6` `_kv_accounting_summary`
  and full-alphabet `compare_kv_streams` from `PASS -> FAIL`.
- `M3`: `+1 ps` `step_latency_ps` pricing mutation transitions `PASS -> FAIL`.
- `R1`: `v3` bridge rejects a `runner-kv-step` token or request mismatch against
  `slot-write`.
- `R2`: `v3` bridge rejects corrupted `slot-write` spans or unmapped blocks.
- `R3`: `oracle_kv_detail` fails closed on unknown detail selectors.
