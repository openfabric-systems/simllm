# Surrogate loop finish-step alignment and steady-loop acceleration results (DEPLOY-19, DEPLOY-21)

- **Verdict:** `PASS` (`run2`; `calibration_claim: false`, `pre_registered: true`)
- **Expectations freeze commit:** `87791616f6a026f53251c15b2138901930393711`
  (`expectations.json` SHA-256
  `771f4f2e0c9470cb6294563fa6e96a5ec520bc81f29080769d62a4b1c3050143`)
- **Run commit:** `e873f0c93c60b00663bd822b3ea2d2f3bf5d26eb`
- **Published `results.json` SHA-256:**
  `2513475276ee1e9a2b650d4a613bd7e49fda73fbbffd9f0501f818de83fcbb14`
- **Preserved baseline record:** every file in
  [surrogate_conformance_v1](../surrogate_conformance_v1/RESULTS.md) remains
  byte-identical (`record.json` SHA-256
  `42aa5c6cf723f11412a96f9d803f55ea4992072e86ce30611bcff013053ece22`).

## Run chronology and pre-scoring disclosure

1. `87791616f6a026f53251c15b2138901930393711`: froze `expectations.json`,
   `expectations.md`, and `.gitattributes` before editing implementation, unit
   tests, or `run_study.py`.
2. `5d5664e97c3111f06df789f9ef7c3f024cc91f38`: implemented inter-arrival
   finish-step alignment in `SurrogateServingLoop._admit_or_advance`
   (`DEPLOY-19`), the CPython C-API steady-loop engine
   `simllm.deploy._loop_accel` (`DEPLOY-21`), unit tests, and `run_study.py`.
3. **`run1` (pre-scoring harness ordering abort, preserved untouched in an
   external run directory):** `run_study.py` invoked `run_live_cell` (which
   installs process-wide `register_oracle_hooks()` on `KVCacheManager.__init__`)
   before `_evaluate_wall_cell(..., capture=False)`. The first `W1` engine
   construction therefore raised
   `RuntimeError: SIMLLM_VLLM_ORACLE_LOG must name the oracle sidecar` before
   any timed wall-time run or scoring calculation executed.
4. `e873f0c93c60b00663bd822b3ea2d2f3bf5d26eb`: reordered `W1` and `W2`
   capture-free wall-time benchmarking ahead of `run_live_cell` (matching
   `surrogate_conformance_v1/run_study.py:2473-2485`), leaving all scheduling,
   C steady-loop, and expectation files unchanged.
5. **`run2` (scored execution):** completed cleanly with `PASS` across all five
   separate evidence classes.

## Evidence classes (kept strictly separate, never summed)

### 1. Scored prospective finish-step alignment instances (`4/4` `PASS`, `DEPLOY-19`)

| Instance | Cell | Scheduler mismatches | Authoritative `F7` KV mismatches | Decision-step `finished_request_ids` | Unscored `VLLM-47` `FREE` observations | Status |
|---|---|---:|---:|---|---:|---|
| `D19_f4_zero_finish_step_exact` | `f4-zero-full-prefix-blocks` | `0` | `0` | step `0`: `[]`, step `1`: `["first"]` | `4` | `PASS` |
| `D19_f4_one_finish_step_exact` | `f4-one-full-prefix-block` | `0` | `0` | step `0`: `[]`, step `1`: `["first"]` | `4` | `PASS` |
| `D19_f4_several_finish_steps_exact` | `f4-several-full-prefix-blocks` | `0` | `0` | step `0`: `[]`, step `1`: `["first"]`, step `2`: `["repeat"]` | `6` | `PASS` |
| `D19_f6_prefix_priced_step_index_exact` | `f4-one-full-prefix-block` (`F6`) | `0` (`$.surrogate-pricing`) | n/a | `repeat` priced at `step_index == 1` (`ttft_ps = 1,000,000`) | `8` (`DEPLOY-20` `$.kv-accounting`) | `PASS` |

Advancing `SurrogateServingLoop._admit_or_advance` across idle inter-arrival
gaps whenever `waiting` and `running` are both empty (while still draining final
completions once `admission_gate.has_pending` is `False`) eliminates the
spurious intermediate completion-drain step at `1,000,000 ps` and `3,000,000 ps`
and aligns `finished_request_ids` and `step_index` with live vLLM `0.27.1`. Full
`F4` certification on `FREE` remains owned by `VLLM-47`, and `DEPLOY-20` remains
open solely on `VLLM-44`/`46`/`47` `RESERVE`/`WRITE`/`FREE` KV-accounting parity
in `F6`.

### 2. Scored prospective steady-loop wall-time bands (`2/2` `PASS` over `7` repetitions each, `DEPLOY-21`)

| Band | Cell | Prefix caching | Published surrogate median (`ns`) | Published ratio | New live median (`ns`) | New surrogate median (`ns`) | New ratio (`<= 0.01`) | Live-to-surrogate speedup | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `W1_frozen_128req_ratio_at_most_0_01` | `w-largest-frozen-workload` | `False` | `58,711,515` | `0.420713` | `131,936,292` | `762,786` | `0.005781` | `172.97x` | `PASS` |
| `W2_prefix_cached_128req_ratio_at_most_0_01` | `w-prefix-cached-128req` | `True` | n/a | n/a | `137,016,641` | `856,273` | `0.006249` | `160.02x` | `PASS` |

Both `128`-request workloads execute `7` capture-free live vLLM `0.27.1` runs
and `7` `SurrogateServingLoop.run()` runs on the same Linux `x86_64` host and
`vllm 0.27.1` pin (`scheduler.py` SHA-256
`c67bda2886b52865ddafabaae7d797c359e930752f374421a33e537d94a5f45a`), keeping
engine construction and sidecar capture strictly outside both timed regions.

### 3. Exact-oracle byte-preservation rows (`27/27` `PASS`, unscored exact-oracle class)

- `E1` (`20/20` `PASS`): all `20` frozen passing cells across `F1` (`4`), `F2`
  (`8`), `F3` (`4`), and `F5` (`4`) reproduce their published `steps.jsonl`,
  `kv_operations.jsonl`, and `summary.json` SHA-256 digests (`60` digests) in
  `examples/surrogate_conformance_v1/record.json` byte for byte.
- `E2` (`5/5` `PASS`): all `5` frozen `F7` cells (`f3-blocks3-seqs2`,
  `f3-blocks5-seqs2`, and the three `F4` cells) match live vLLM `0.27.1` with
  `0` mismatches on the authoritative `F7` KV alphabet under one stable block
  bijection.
- `E3` (`2/2` `PASS`): on both `128`-request wall-time workloads (`W1` cache-off
  and `W2` cache-on), the native `_loop_accel` C steady-loop engine matches the
  pure-Python reference loop (`_use_native_accel=False`) byte for byte across
  `steps.jsonl`, `kv_operations.jsonl`, `summary.json`, `bookkeeping`, and
  `free_block_ids`.

### 4. Scored mutation and refusal controls (`4/4` `PASS`)

- `M1_finish_step_shift_detected`: `0 -> 2` mismatches on
  `f4-one-full-prefix-block` (`PASS`).
- `M2_record_token_count_mutation_detected`: `0 -> 2` mismatches on
  `f1-budget16-seqs2` (`PASS`).
- `M3_f7_kv_action_mutation_detected`: `0 -> 1` mismatch on `f3-blocks3-seqs2`
  (`PASS`).
- `M4_priced_step_latency_mutation_detected`: `0 -> 1` mismatch on
  `f4-one-full-prefix-block` (`PASS`).

### 5. Fatal chronology, pin, and equivalence guards (`6/6` `PASS`, unscored)

- `G1..G6` all hold: external `--out-dir` and frozen `expectations.json`
  ancestry/SHA-256 (`G1`), `7/7` preserved `surrogate_conformance_v1` file
  digests (`G2`), exact `vllm 0.27.1` / `scheduler.py` / Granite `config.json`
  pins (`G3`), same Linux `x86_64` machine class and exclusion of construction
  and capture from timed regions (`G4`), exact token conservation across all
  `23` surrogate cells, `6` live cells, and `28` wall-time runs (`G5`), and
  active `_loop_accel` execution with `23/23` `F1..F5` plus `2/2` `W1..W2`
  C-versus-Python byte identity (`G6`).
