# Surrogate loop finish-step alignment and steady-loop acceleration expectations (DEPLOY-19, DEPLOY-21)

Frozen before editing `simllm/core/step.py`, `simllm/deploy/loop.py`,
`simllm/deploy/_loop_accel.c`, `setup.py`, unit tests, or the study runner, and
before executing any comparative run. Every frozen file in
[surrogate_conformance_v1](../surrogate_conformance_v1/RESULTS.md) is preserved
unchanged and locked by SHA-256.

## Mechanism diagnosis

1. **`DEPLOY-19` (one-decision-step-late `finished_request_ids` across `F4`):**
   - In `F4` (`f4-zero-full-prefix-blocks`, `f4-one-full-prefix-block`,
     `f4-several-full-prefix-blocks`), `first` finishes at `1,000,000 ps` while
     `repeat` arrives at `2,000,000 ps` (and `churn` at `4,000,000 ps`).
   - Live vLLM steps its scheduler only while `waiting` or `running` is
     non-empty (`has_unfinished_requests()`), so `Scheduler.finished_req_ids`
     carries `first` across the `1,000,000 -> 2,000,000 ps` idle arrival gap and
     reports `finished_request_ids = ["first"]` on `repeat`'s prefill decision
     step (`step_index = 1`).
   - `SurrogateServingLoop._admit_or_advance` previously guarded its arrival
     advancement loop with `while not (self.waiting or self.running or
     self._pending_finished):`, emitting a spurious empty completion-drain step
     at `1,000,000 ps` whenever `self._pending_finished` was non-empty during an
     inter-arrival gap. Advancing across idle arrival gaps whenever `waiting`
     and `running` are both empty (while still draining final completions once
     `admission_gate.has_pending` is `False`) aligns `finished_request_ids` and
     `step_index` on all three `F4` cells without altering a single byte of
     `F1`, `F2`, `F3`, `F5`, or the authoritative `F7` alphabet.
2. **`DEPLOY-21` (steady-loop wall-time ratio `0.420713 -> <= 0.01` on `W`):**
   - Steady-loop profiling of `w-largest-frozen-workload` (`128` requests,
     `64` prompt tokens, `32` output tokens, `259` steps, `4,352` scheduled
     request rows, `58.71 ms` published median vs `139.55 ms` live vLLM median)
     shows that `259` Python `step_sink(record)` callbacks already consume
     `~0.89 ms`, leaving `< 0.50 ms` for all `259` scheduling, paged-KV block
     pool, `StepRecord`/`ScheduledRequest` construction, and settlement steps to
     clear `0.01 * 139.55 ms = 1.395 ms`.
   - Replacing the Python steady-loop hot path (`SurrogateServingLoop.run`) with
     a unified CPython C-API steady-loop engine (`simllm.deploy._loop_accel`,
     operating over `@dataclass(slots=True)` `ScheduledRequest` and
     `StepRecord` objects, integer KV ring deques, cached prefix-extent hashes,
     eager per-step `step_sink(record)` invocation, and compact integer KV event
     logging with exact `KvCacheWork` materialization on emission access) keeps
     construction and capture outside the timed region while preserving every
     decision, KV operation, timestamp, and metric byte identically across all
     families (both `enable_prefix_caching=False` and `True`).

## Separate evidence classes (never summed)

### 1. Scored prospective finish-step alignment instances (`D19_*`, `4` instances, `DEPLOY-19`)

- `D19_f4_zero_finish_step_exact`: `f4-zero-full-prefix-blocks` has `0`
  normalized `$.decision_records` mismatches and `0` direct `$.native`
  `SchedulerOutput` mismatches against live vLLM `0.27.1` (including
  `finished_request_ids == ["first"]` on decision step `1`), while retaining
  only the `4` unscored `FREE` observations owned by `VLLM-47`.
- `D19_f4_one_finish_step_exact`: `f4-one-full-prefix-block` has `0`
  `$.decision_records` and `0` `$.native` mismatches against live vLLM `0.27.1`
  (retaining only the `4` unscored `VLLM-47` `FREE` observations).
- `D19_f4_several_finish_steps_exact`: `f4-several-full-prefix-blocks` has `0`
  `$.decision_records` and `0` `$.native` mismatches across both inter-arrival
  boundaries (`finished_request_ids == ["first"]` on decision step `1` and
  `["repeat"]` on decision step `2`, retaining only the `6` unscored `VLLM-47`
  `FREE` observations).
- `D19_f6_prefix_priced_step_index_exact`: `f4-one-full-prefix-block` priced
  through `DeviceRuntimeStepSink` (`F6`) matches `live_replay` with `0`
  `$.surrogate-pricing` mismatches (`step_index == 1`, exact TTFT and TPOT),
  leaving `DEPLOY-20` open solely on `VLLM-44`/`46`/`47` `RESERVE`/`WRITE`/`FREE`
  KV-accounting parity.

### 2. Scored prospective steady-loop wall-time bands (`W1..W2`, `2` instances over `7` repetitions each, `DEPLOY-21`)

- `W1_frozen_128req_ratio_at_most_0_01`: on the frozen `128`-request
  `w-largest-frozen-workload` (`enable_prefix_caching=False`), `7` live vLLM
  `0.27.1` runs and `7` `SurrogateServingLoop.run()` runs (construction and
  capture outside both timed regions, on the same disclosed Linux `x86_64` host
  and `vllm 0.27.1` pin) achieve `median(surrogate_ns) / median(live_ns) <= 0.01`.
- `W2_prefix_cached_128req_ratio_at_most_0_01`: on a paired `128`-request
  `w-prefix-cached-128req` workload (`enable_prefix_caching=True`, `16` groups
  sharing `32`-token two-block prefixes plus `32`-token unique suffixes and `32`
  output tokens), `7` live vLLM `0.27.1` runs and `7` `SurrogateServingLoop.run()`
  runs likewise achieve `median(surrogate_ns) / median(live_ns) <= 0.01`.

### 3. Exact-oracle byte-preservation rows (`27` rows, unscored exact oracle)

- `E1` (`20` rows): all `20` frozen passing cells across `F1` (`4`), `F2` (`8`),
  `F3` (`4`), and `F5` (`4`) reproduce their published SHA-256 digests in
  `examples/surrogate_conformance_v1/record.json` (`steps.jsonl`,
  `kv_operations.jsonl`, and `summary.json`) byte for byte.
- `E2` (`5` rows): all `5` frozen `F7` cells (`f3-blocks3-seqs2`,
  `f3-blocks5-seqs2`, and the three `F4` cells) match live vLLM `0.27.1` with
  `0` mismatches on the authoritative `F7` KV alphabet under one stable block
  bijection.
- `E3` (`2` rows): on both `128`-request wall-time workloads (`W1` cache-off and
  `W2` cache-on), the native `_loop_accel` steady-loop engine matches the
  pure-Python reference loop byte for byte across `steps.jsonl`,
  `kv_operations.jsonl`, `summary.json`, and `bookkeeping`.

### 4. Scored mutation and refusal controls (`M1..M4`, `4` instances)

- `M1..M4`: shifting `finished_request_ids` by one decision step on `F4`,
  mutating scheduled token counts on `F1`, mutating a witnessed `F7` KV action
  on `f3-blocks3-seqs2`, and mutating priced `step_latency_ps` by `+1 ps` on
  `F6` each transition from `0` mismatches (`PASS`) to `>= 1` mismatch (`FAIL`).

### 5. Fatal chronology, pin, and equivalence guards (`G1..G6`, `6` guards, unscored)

- `G1..G6`: external `--out-dir` and frozen `expectations.json` SHA-256;
  byte-identical `examples/surrogate_conformance_v1/` chronology digests; exact
  `vllm 0.27.1` version, `scheduler.py` SHA-256, and Granite `config.json`
  SHA-256; identical machine class and exclusion of construction/capture from
  timed regions; exact token conservation across all live and surrogate cells;
  and active `_loop_accel` execution with `23/23` `F1..F5` C-vs-Python
  byte-identical summaries.
