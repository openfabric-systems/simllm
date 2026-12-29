# Live SGLang sampled-row rule confirmation v1: pre-registered expectations (SGL-22)

Status: **EXPECTATIONS_ONLY** (committed before `run_study.py` exists).

## Claim and identifying observables

`SGL-12` added `_extend_row_produces_token`, `observe_schedule_batch`, and
`SglStepTranslator(sample_identity=True)` so emitted `StepRecord` instances
stamp `num_sampled` and `sampled_request_ids`. Before `SGL-22`, that rule had
been verified against source transcription and stub batches rather than by
observing a running SGLang `Scheduler`'s own per-step consumption of
`next_token_ids` in `process_batch_result`.

This study drives a real in-process SGLang `Scheduler` at pinned commit
`bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3` across five isolated live cells:

1. **`C1_chunked_prefill_extend`**: `chunked_prefill_size = 4`,
   `enable_mixed_chunk = False`, prompts of `12` and `10` tokens (`3` chunks
   each, exercising `inflight_middle_chunks > 0` steps with `num_sampled == 0`).
2. **`C2_mixed_extend_and_decode`**: `chunked_prefill_size = 4`,
   `enable_mixed_chunk = True`, staggered arrivals (`0`, `250 us`, `650 us`) so
   multi-chunk prefill requests execute inside `MIXED` batches alongside one or
   two actively decoding requests (`0 < num_sampled < len(scheduled)` on middle
   chunks and `num_sampled == len(scheduled)` on final chunks).
3. **`C3_decode_retraction_and_reprefill`**: `max_total_tokens = 84`,
   `chunked_prefill_size = 16`, two concurrent `8`-prompt, `36`-output requests
   whose `88`-token joint KV demand exceeds the `84`-token pool mid-decode,
   triggering SGLang's real `retract_decode` path followed by multi-chunk
   re-prefill (`16 + 16 + 11` tokens) and completion of the retracted request.
4. **`C4a_unchunked_sampled_on`** and **`C4b_unchunked_compat_off`**: paired
   live runs on an identical four-request unchunked workload with
   `sample_identity = True` versus `sample_identity = False`
   (`SIMLLM_SGLANG_SAMPLE_IDENTITY=0`).

On every executed step of `C1`, `C2`, `C3`, and `C4a`, the driver snapshots
`len(req.output_ids)` across all tracked `Req` objects immediately before
`run_batch` and immediately after `process_batch_result`, recording the exact
ordered tuple `grew_rids` of requests whose `output_ids` grew on that step.

## Evidence classes (evaluated separately, never summed)

### Fatal guards (`5` guards, `G1..G5`, unscored)

- **G1 (Provenance):** `expectations.json` SHA-256, freeze-commit ancestry,
  clean worktree, pinned SGLang commit and package version, Python `3.10.18`,
  and model `config.json` SHA-256 match.
- **G2 (In-process authority):** every cell runs in a fresh spawned process with
  `SimTpModelWorker`, `RadixCache` or `UnifiedRadixCache`, and
  `batch_runs == len(records) == len(results)`.
- **G3 (Regime reachability):** `C1` reaches `>= 4` mid-prompt unsampled rows
  and `>= 4` zero-sampled steps; `C2` reaches `>= 6` `MIXED` steps and `>= 4`
  partial-sample `MIXED` steps; `C3` triggers `>= 1` real decode retraction and
  `>= 2` post-retraction unsampled re-prefill chunks.
- **G4 (Completion discipline):** all `15` request-cell completions finish with
  reason `length` and `output_token_count == declared_max_new_tokens` (`0`
  aborts).
- **G5 (Attribution conservation):** `0` interval or inactive-component
  conservation failures across all `174` reduced token intervals.

### Scored exact-oracle relations (`12` rows across `3` families, `E1..E3`)

- **E1 (`4` rows, exact per-step `output_ids` growth agreement across `C1`, `C2`, `C3`, `C4a`):**
  On every executed scheduler step of each cell,
  `tuple(record.sampled_request_ids) == grew_rids`,
  `record.num_sampled == len(grew_rids)`,
  `sampled_request_ids(record) == grew_rids`, every growing request's
  `len(req.output_ids)` delta equals `1`, and `0` unscheduled requests grow.
- **E2 (`4` rows, cumulative sampled count and stdlib `Fraction` metric agreement across `C1`, `C2`, `C3`, `C4a`):**
  For every request in each cell (including the retracted-and-reprefilled
  request in `C3`), the number of steps naming the request in
  `record.sampled_request_ids` equals its final `len(req.output_ids)`,
  `PumpCompletion.output_token_count`, streamed `len(pump.output_token_ids(rid))`,
  and `HtsimRequestMetricReducer` `token_count`, and stdlib `Fraction`
  recomputation matches reducer TTFT, TPOT, and seven-component attributions to
  `0` ps.
- **E3 (`4` rows, unchanged compatibility stream on `C4b` versus `C4a`):**
  - `E3_compat_fields_absent`: every JSONL row of `C4b_unchunked_compat_off`
    omits `"num_sampled"` and `"sampled_request_ids"` (`None` in memory).
  - `E3_compat_wire_projection_exact`: stripping `"num_sampled"` and
    `"sampled_request_ids"` from `C4a_unchunked_sampled_on` JSONL rows matches
    `C4b_unchunked_compat_off` on every step.
  - `E3_compat_step_results_exact`: `C4a` and `C4b` emit identical
    `(step_index, step_latency_ps, completed_at_ps)` tuples (`0` ps delta).
  - `E3_compat_request_metrics_exact`: `C4a` and `C4b` produce identical
    per-request TTFT, TPOT, and seven-component attributions across `u0..u3`.

### Scored behavioral relations (`4` instances across `2` families, `B1..B2`)

- **B1 (`2` instances, `C1` and `C2` chunked TTFT placement):** for every
  multi-chunk prefill request in `C1` (`c0`, `c1`) and `C2` (`m0`, `m1`, `m2`),
  `first_token_at_ps` is strictly greater than its first scheduled chunk's
  completion timestamp and equals its final prefill chunk's completion
  timestamp.
- **B2 (`2` instances, `C3` decode retraction ordering):** in `C3`, the
  retracted request finishes strictly after the unretracted survivor (`1`
  instance) and carries strictly higher `tpot_ps` than the unretracted survivor
  (`1` instance) while both deliver all `36` output tokens.

### Scored refusal controls (`3` controls, `R1..R3`)

- **R1 (`R1_compat_off_refuses_chunked_prefill`):** live
  `build_in_process_scheduler(..., chunked_prefill_size=4)` with
  `sample_identity=False` raises `RuntimeError` via `chunked_prefill_refusal`.
- **R2 (`R2_non_bool_sample_identity_refused`):**
  `SimWorkerConfig(sample_identity=1)` raises `TypeError`.
- **R3 (`R3_ambiguous_partial_num_sampled_without_ids_refused`):**
  `sampled_request_ids` refuses a partial `num_sampled` with absent
  `sampled_request_ids` when scheduled rows are not uniquely decode rows.
