# Pre-registered expectations: `ESTIMATE-LOOP` multi-pool session, priority extensions, cache identity, and wall-timed admission (`DEPLOY-14`, `DEPLOY-15`, `DEPLOY-16`, `DEPLOY-17`)

## Scope and claim boundary

This expectations-only freeze pre-registers the prospective qualification for
`DEPLOY-14`, `DEPLOY-15`, `DEPLOY-16`, and `DEPLOY-17` on top of baseline commit
`85b3af6e8b04a8b10b0345009b61ae3c2de7a23d` before any implementation or execution
(`calibration_claim: false`).

1. **`DEPLOY-14` (multi-pool surrogate session beneath `pd_session`):**
   - `SurrogatePdSession` and `SurrogatePdSessionConfig` compose `P >= 1`
     prefill surrogate engines and `D >= 1` decode surrogate engines beneath
     `simllm.core.pd_session` (`ServingPoolRole`, `KvHandoffGeometry`,
     `KvHandoffPolicy`, `DeclaredKvHandoffPolicy`, `KvHandoffEvent`, and
     `DisaggregatedRequestTimeline`).
   - `RequestAdmissionGate` (`AdmissionMode.ARRIVAL_GATED`) is the sole
     external-arrival authority, and `handoff.completed_at_ps` is the sole
     decode-eligibility authority.
   - Single-engine `SurrogateServingLoop` remains untouched as the disabled
     off-path, preserving all `60` published `F1`, `F2`, `F3`, and `F5` digests
     and every `F4`, `F6`, and `F7` decision byte for byte.
2. **`DEPLOY-15` (priority-policy extensions behind the scheduler policy seam):**
   - `SurrogatePriorityExtension` adds opt-in deterministic policies beyond
     pinned native `FCFS` and `PRIORITY`: `shortest-remaining-prompt`,
     `aging-priority` (`aging_quantum_ps`), and `earliest-deadline-first`
     (`default_relative_deadline_ps` and optional `SurrogateRequest.deadline_ps`).
   - Mandatory readiness (`RequestAdmissionGate`) and capacity checks
     (`max_num_seqs`, token budget `_waiting_new_tokens`, and KV pool
     `can_allocate` including `FULL_ISL` and watermark) run before any extension
     may reorder candidates.
   - Selecting native `FCFS` or `PRIORITY` (`priority_extension=None`) preserves
     waiting order, preemption victim, timestamps, KV lifecycle, and the
     `11`-field `causal_tuple` byte for byte.
3. **`DEPLOY-16` (prefix-salt and interpreter-pinning cache identity):**
   - `SurrogateCacheIdentityConfig` records `cache_salt`, `python_version`,
     `pickle_protocol`, and `hash_implementation` (`cpython-pickle-sha256` and
     `canonical-le64-sha256`) in `SurrogateLoopConfig.causal_tuple`, isolates
     prefix hashes across distinct tenant salts, and verifies cross-protocol /
     cross-implementation lifecycle equivalence under one stable 1-to-1 block-ID
     bijection (`compare_kv_lifecycle_under_block_bijection`), while preserving
     the salt-free process-local mode identically when `cache_identity=None`.
4. **`DEPLOY-17` (optional wall-timed request admission):**
   - `SurrogateWallTimedAdmissionConfig` gates concurrent request entry on a
     monotonic nanosecond wall clock while keeping `VirtualClock`,
     `StepRecord.virtual_time_ps`, `StepResult`, and request `TTFT`/`TPOT`
     strictly isolated in virtual picoseconds, accepting only the adjacent-step
     boundary rule (`|observed_step - nominal_step| <= 1`) and the declared
     aggregate batch-size band (`verify_wall_timed_conformance`), with
     virtual-time admission as the exact identity off-path.

## Swept parameters

The prospective study sweeps four independent axes:

1. Disaggregated pool topology `(P, D)` across `{1P1D, 1P2D, 1P4D, 2P2D}` and
   KV handoff arm across `off` (`0 ps`), `declared-constant` (`500,000` and
   `2,000,000 ps`), and `packet` (`250,000 ps` submission + `1,000,000 ps`
   service).
2. Queue policy across native `fcfs`, native `priority`,
   `shortest-remaining-prompt`, `aging-priority` with `aging_quantum_ps` in
   `{500,000, 2,000,000, 10,000,000} ps`, and `earliest-deadline-first`.
3. Tenant salt cardinality `K in {1, 2, 4}` and cache identity representation
   across `(python="3.10", protocol=4, cpython-pickle-sha256)`,
   `(python="3.12", protocol=5, cpython-pickle-sha256)`, and
   `(python="3.12", protocol=5, canonical-le64-sha256)`.
4. Wall-timed inter-arrival spacing `{500, 1,000, 2,000} ns` at
   `step_wall_quantum_ns = 1,000 ns` and boundary shift `{0, +1, +2}` steps.

## Closed-form exact oracles (`E1` through `E8`)

All eight exact-oracle rows require `0 ps`, `0 B`, and `0` token residual:

- **`E1` (`DEPLOY-14` three handoff arms on `1P1D`):** For one `16`-token prompt
  with `max_output_tokens=3`, `KvHandoffGeometry(24, 8, 64, 2)` (`49,152 B/tok`,
  `kv_bytes = 786,432 B`), `T_prefill = 2,000,000 ps`, and
  `T_decode = 1,000,000 ps`:
  - `off` (`H = 0`): `TTFT = 3,000,000 ps`, tokens `(3,000,000, 4,000,000, 5,000,000) ps`, `TPOT = 1,000,000 ps`.
  - `declared-constant` (`H = 500,000 ps`): `TTFT = 3,500,000 ps`, tokens `(3,500,000, 4,500,000, 5,500,000) ps`, `TPOT = 1,000,000 ps`.
  - `packet` (`250,000 ps` submission + `1,000,000 ps` service = `1,250,000 ps`):
    `TTFT = 4,250,000 ps`, tokens `(4,250,000, 5,250,000, 6,250,000) ps`,
    `TPOT = 1,000,000 ps`, and `0 ps` `DisaggregatedRequestTimeline`
    decomposition residual across all three arms.
- **`E2` (`DEPLOY-14` multi-pool makespan ladder):** Four `16`-token, `3`-output
  requests arriving at `t = 0` with `max_num_seqs = 1` per engine,
  `T_prefill = 2,000,000 ps`, `H = 500,000 ps`, and `T_decode = 1,000,000 ps`
  complete at exact session makespans `14,500,000 ps` (`1P1D`, sum decode wait
  `6,000,000 ps`), `11,500,000 ps` (`1P2D`, sum decode wait `0 ps`), and
  `8,500,000 ps` (`2P2D`, sum decode wait `2,000,000 ps`).
- **`E3` (`DEPLOY-15` `shortest-remaining-prompt` and capacity-first gate):**
  On `(48, 32, 16)`-token requests at `t = 0` (`max_num_seqs = 1`,
  `1,000,000 ps` per step), `FCFS` serves `[r_long, r_mid, r_short]` (`r_short` at
  `3,000,000 ps`) while `SRP` serves `[r_short, r_mid, r_long]` (`r_short` at
  `1,000,000 ps`). Under `FULL_ISL` with `num_kv_blocks = 4` (`3` usable blocks,
  `max_num_seqs = 2`) where `r_anchor` (`15` tokens, `out=2`, `15 + 1 = 16` tokens) occupies `1` block
  over `[0, 2,000,000] ps`, when `r_over` (`48` tokens = `3` blocks,
  `priority = -10`) and `r_fit` (`32` tokens = `2` blocks, `priority = 0`)
  arrive at `1,000,000 ps`, mandatory `can_allocate` excludes `r_over` before
  reordering, completing `r_anchor` and `r_fit` at `2,000,000 ps` and `r_over`
  at `3,000,000 ps`.
- **`E4` (`DEPLOY-15` `aging-priority` exact crossover):** With `r_anchor`
  holding `max_num_seqs = 1` over `[0, 3,000,000] ps` and
  `aging_quantum_ps = 1,000,000 ps`, `r_starved` (`arr = 0`, `priority = 2`,
  effective priority `2 - 3 = -1` at `3,000,000 ps`) overtakes `r_fresh`
  (`arr = 3,000,000 ps`, `priority = 0`, effective priority `0`), moving
  `r_starved` completion from `5,000,000 ps` (native `PRIORITY`) to
  `4,000,000 ps`.
- **`E5` (`DEPLOY-16` tenant `cache_salt` isolation):** Three sequential
  `32`-token identical-prompt requests record `num_cached_tokens = [0, 16, 16]`
  (`2` `BIND_PREFIX`) under one shared salt, `[0, 0, 0]` (`0` `BIND_PREFIX`)
  under three distinct salts, and `[0, 0, 16]` (`1` `BIND_PREFIX`) under
  `(alpha, beta, alpha)`.
- **`E6` (`DEPLOY-16` interpreter pinning and 1-to-1 block bijection):** Across
  `(py=3.10, proto=4, cpython-pickle-sha256)`, `(py=3.12, proto=5,
  cpython-pickle-sha256)`, and `(py=3.12, proto=5, canonical-le64-sha256)` on a
  `6`-request eviction-bearing workload (`num_kv_blocks = 5`, `4` usable
  blocks), all three `15`-field `causal_tuple`s are distinct, step records match
  with `0` differences, and `compare_kv_lifecycle_under_block_bijection` holds
  1-to-1 across all `4` usable blocks.
- **`E7` (`DEPLOY-17` wall-timed virtual isolation):** Intra-step wall-clock
  jitter (`+350`..`+999 ns` inside `1,000 ns` quanta) and `+50,000,000 ns`
  wall-origin shifts produce `0 ps` residual in every virtual timestamp, `TTFT`,
  and `TPOT`.
- **`E8` (`DEPLOY-17` `+1` adjacent-step boundary conformance):** Shifting one
  boundary arrival `r2` by `+1` step passes `verify_wall_timed_conformance`
  (`max_abs_step_shift == 1`, `band_holds == true`, `0 ps` step conservation
  residual).

## Evidence classes

Reported separately and never summed:

- `4` fatal baseline and off-path byte-identity guards (`G1` through `G4`).
- `8` closed-form exact-oracle rows (`E1` through `E8`).
- `4` prospective behavioral relation families (`10` instances, `B1` through `B4`).
- `12` fail-closed pre-artifact rejection controls (`R1` through `R12`).
