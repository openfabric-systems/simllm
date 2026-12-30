# Pre-play pressure vs scheduler-recompute results (PLAY-9)

**PASS on `run4` (first scored evaluation after pre-scoring launcher and vLLM 0.27.1 CPU hook fixes; `0` expectation edits)**

- Expectations-only freeze commit: `16b5179b04fa33d1aef3298d323d3942418caa86`
  (`expectations.json` SHA-256 `2165aa67f1894d699e90b71e0b55a05cf3160922da12d861cf89045947ad5fb2`)
- Implementation commit: `166d07d1`, followed by pre-scoring launcher/hook commits
  `9b925cc5` (`os.path.abspath` so `Path.resolve()` does not strip the child
  `venv` symlink), `729cc999` (`_observe_bind_routed_experts_capturer` allowing
  vLLM `0.27.1` CPU monolithic `CPUFusedMOE` layers observed by
  `_observe_cpu_select` while retaining stock refusal for non-CPU monolithic
  kernels), and `3b598263` (`write_preplay_trace` argument signature in `G4`)
- Scored `results.json` SHA-256:
  `244813238f459fcf3b19c63508933a0cf2e84593db1f53cd0ed7f2d928289887`
- Calibration claim: `false` (CPU framework scheduling and paged-KV oracle)
- Preserved historical chronology:
  [framework_oracle_v1/RESULTS.md](../framework_oracle_v1/RESULTS.md)
  (`b2c0fc0ee490ed687b0bc9a4d7b3bd4ebd5576bcf3ee5e4d89baa98ce50cd2db`) and
  [framework_oracle_v1/expectations.md](../framework_oracle_v1/expectations.md)
  (`615ff6d4a49343cc176a25692f8dd004a285c420b193695c670cd7505cbc0ad2`) byte-locked

## Attempt ledger

All external run directories are preserved untouched:

1. `run1` (`166d07d1`): pre-scoring child-interpreter abort (`0` `VllmCpuRunner`
   cells executed; `args.vllm_python.resolve()` followed the virtualenv symlink to
   the base system Python and raised `ModuleNotFoundError: No module named 'vllm'`).
2. `run2` (`9b925cc5`): pre-scoring engine initialization refusal (`0` requests
   executed; upstream vLLM `0.27.1` added `GPUModelRunner._bind_routed_experts_capturer`,
   which rejected monolithic `CPUFusedMOE` before `_observe_capturer_init` ran).
3. `run3` (`729cc999`): all four live `VllmCpuRunner` cells completed and wrote
   identical `pressure-reconciliation.json` payloads to `run4`, then `G4` raised
   `TypeError` before `results.json` because `write_preplay_trace` takes
   `(path, provenance, requests)`.
4. `run4` (`3b598263`): complete scored execution (`outcome=PASS`), recorded in
   [results.json](results.json).

## Why the first `64` vs `256` workload did not preempt, and what separates the two regimes

In vLLM v1 (`block_size = 16`, `1` reserved null block so `usable_tokens =
kv_token_capacity - 16`), prompts exceeding one block (`>= 17` tokens) demand `2`
blocks (`32` slot-tokens) at initial `Scheduler.waiting` admission. When free
blocks cannot satisfy admission, `Scheduler.schedule()` leaves waiting requests in
`Scheduler.waiting` (`admission-deferral`, `0` calls to `_preempt_request`). True
scheduler recompute (`true-scheduler-recompute`) occurs when `4` concurrent
requests each fit in `1` block at prefill admission (`13..14` prompt tokens,
filling all `4` usable blocks at `kv_token_capacity = 80`) and then cross token
`16 -> 17` into block `2` during decode (`max_new_tokens = 16`), forcing
`Scheduler._preempt_request` to evict running victims and later re-prefill them.

| Cell | Configured / usable KV tokens | Aggregate logical slot-tokens | Total allocated / released tokens | Preempted requests / events | Recompute surplus tokens | Deferred prefix polls | Peak / final live tokens | Classified mechanism |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `recompute-80` | `80` / `64` | `128` | `160` / `160` | `2` / `2` (`recompute-c`, `recompute-d`) | `+32` (`+16` each on `c`, `d`) | `12` (`11` on `c`, `1` on `d`) | `64` / `0` | `true-scheduler-recompute` |
| `recompute-256` | `256` / `240` | `128` | `128` / `128` | `0` / `0` | `0` | `0` | `128` / `0` | `uncontended` |
| `deferral-80` | `80` / `64` | `128` | `128` / `128` | `0` / `0` | `0` | `8` (`7` on `c`, `1` on `d`) | `64` / `0` | `admission-deferral` |
| `deferral-256` | `256` / `240` | `128` | `128` / `128` | `0` / `0` | `0` | `0` | `128` / `0` | `uncontended` |

## Separate evidence classes (never summed)

### 1. Scored prospective behavioral instances (`6/6` passed)

- `B1_recompute_low_has_preemptions`: PASS (`2` preemption events across
  `recompute-c` and `recompute-d`, `mechanism = "true-scheduler-recompute"`).
- `B2_recompute_low_has_recompute_surplus`: PASS (`recompute-a: 0`,
  `recompute-b: 0`, `recompute-c: 16`, `recompute-d: 16`).
- `B3_recompute_high_zero_preemptions`: PASS (`0` preemption events, `0`
  recompute surplus across all `4` requests, `mechanism = "uncontended"`).
- `B4_deferral_low_zero_preemptions`: PASS (`0` preemption events, `0` recompute
  surplus, `128 > 64` usable slot-tokens served in two waves with `8` deferred
  waiting-queue polls, `mechanism = "admission-deferral"`).
- `B5_deferral_high_zero_preemptions`: PASS (`0` preemption events,
  `mechanism = "uncontended"`, exact output-token and `length-cap` parity with
  `deferral-80`).
- `B6_paired_low_capacity_separation`: PASS (at identical `64`-token usable pool
  capacity and `128`-token logical slot demand, `recompute-80` allocates `160`
  slot-tokens with `2` preemptions vs `deferral-80`'s `128` slot-tokens with `0`
  preemptions).

### 2. Fatal structural, qualification, and chronology guards (`5/5` passed, unscored)

- `G1_provenance_and_external_out_dir`: PASS (external output root and frozen
  `expectations.json` SHA-256 verified).
- `G2_published_64_vs_256_chronology_preserved`: PASS (published
  `framework_oracle_v1` `RESULTS.md` and `expectations.md` digests exact).
- `G3_vllm_cpu_runtime_qualification`: PASS (`CPUWorker`, `CPUModelRunner`,
  `GraniteMoeForCausalLM` on `["cpu"]`, `0` CUDA bytes before and after load,
  `block_size = 16`, exact `80` and `256` token capacities across all `4` cells).
- `G4_trace_and_reconciliation_round_trips`: PASS (byte-identical `v1` and `v2`
  trace round-trips and lossless `simllm-preplay-pressure-reconciliation-v1`
  wire round-trips).
- `G5_pool_occupancy_bounds_and_quiescence`: PASS (`peak_live_tokens = 64 <= 64`
  in both `80`-token cells, `128 <= 240` in both `256`-token cells, and
  `final_live_tokens == 0` in all `4` cells).

### 3. Exact-oracle reconciliation and cross-runner determinism rows (`16/16` passed, unscored)

- `E1` (`4/4` cells): `0` counter-to-event or block-conservation defects across
  `recompute-80`, `recompute-256`, `deferral-80`, and `deferral-256`
  (`declared_preemption_count == preemption_event_count` and
  `declared_cached_tokens == initial_prefix_hit_tokens` on all `16` request rows).
- `E2` (`4/4` requests): `recompute-a..d` emit bit-identical `16`-token greedy
  outputs and `length-cap` stop reasons at `80` tokens (with preemption and
  re-prefill) and `256` tokens (uncontended).
- `E3` (`8/8` requests): all `8` requests (`recompute-a..d` and `deferral-a..d`)
  match the independent `TransformersCpuRunner` `simllm-preplay-trace-v1` capture
  token for token.

### 4. Scored refusal and defect-detection controls (`6/6` passed)

- `R1..R5` (`5/5`): synthetic corruptions of preemption counters, initial
  prefix-hit counts, unexplained block surplus without preemption, unreleased
  blocks at quiescence, and usable-capacity overrun each emit their exact
  `PressureDefectCode`.
- `R6` (`1/1`): strict `simllm-preplay-pressure-reconciliation-v1` JSON reader and
  `compare_pressure_capacity_pair` reject bad schemas, unknown fields,
  non-increasing capacity pairs, and mismatched request sets with `ValueError`.

## Reproduction

```bash
PYTHONPATH=. "$SIMLLM_VLLM_PYTHON" examples/preplay_pressure_recompute_v1/run_study.py \
  --out-dir "$SIMLLM_DATA_ROOT/play9-verify" \
  --cache-dir "$HF_HOME" \
  --vllm-python "$SIMLLM_VLLM_PYTHON"
```
