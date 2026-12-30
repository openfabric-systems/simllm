# Strict-Subset Sampled Request Identities Study Results (`CORE-17`)

## Provenance and verdict

- **Task closed:** `CORE-17`
- **Verdict:** **PASS** on `run2`
- **Expectations freeze commit:** `0a1b2b0f3315b63c151826855a519801000516d3`
  (`expectations.json` SHA-256
  `662f83cdf6658236a68c489d85b8f0dcec8665e7c4854cd45bdeb766bafdff25`)
- **Implementation commits:** `51bba3f0f79f8f84b5c8efe27dab64012b7cdc3d` and
  `8c57a344` (making the study runner's `CoreConstantStepSink` idempotent under
  `ObservationStepSink.bind_clock`)
- **Pre-scoring run history:** `run1` exited before Cell 1 executed any step
  because `_StepRuntime.__init__` automatically invokes `bind_clock` on sinks
  matching the `ObservationStepSink` protocol and `_run_vllm_cell` called
  `sink.bind_clock(worker.clock)` a second time (`RuntimeError: sink clock
  already bound`). `run1` produced no cell outputs or scores and is preserved
  untouched; `8c57a344` made `bind_clock` idempotent for the same `VirtualClock`
  and accepted optional `observations`, leaving `expectations.json` unchanged.
- **Scored result artifact (`run2`):** `results.json` (SHA-256
  `5a9a6cd66ae53b9c3eecbe5c31198b490a3806c8dbd41ae5081d0e22bef8ac14`)
- **Execution environment:** live vLLM `0.27.1` (`SimWorker`), live SGLang
  `0.5.19.dev345+gbfeae4e79` at pinned commit
  `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3` (`SimTpModelWorker` +
  `SglangSchedulerPump`), pinned `ibm-granite/granite-3.0-1b-a400m-instruct`
  snapshot `ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445` (`config.json` SHA-256
  `ca4bb3a5c1bdef988ab413e0d731640446da65316e4ed16de3666cd96ecc3a0b`).
- **Portable reproduction command:**

```bash
PYTHONPATH=. "$SIMLLM_VLLM_PYTHON" \
  examples/strict_subset_sampled_ids_v1/run_study.py \
  --cache-dir "$HF_HOME" \
  --vllm-python "$SIMLLM_VLLM_PYTHON" \
  --sglang-python "$SIMLLM_SGLANG_PYTHON" \
  --sglang-source "$SIMLLM_SGLANG_SOURCE" \
  --run-dir "$SIMLLM_RUN_DIR"
```

## Summary of evidence classes (kept strictly separate)

Counts from different evidence classes are never summed:

- **Fatal-unscored guards:** `5` declared, **`5` held** (`0` violated; run not
  void).
- **Scored exact-oracle relations:** **`12` of `12` passed** across `5` live
  framework cells (`C1`, `C2`, `C3`, `C4a`, `C4b`), `33` executed scheduler
  steps, both `CompletionReducer` (`CORE-5`) and `HtsimRequestMetricReducer`,
  JSONL wire round-trips, synthetic wire decode-only/zero-sample/all-sample/
  legacy records, and the committed `no_replay_r1_p4_steps.jsonl` fixture lock.
- **Scored prospective behavioral relations:** **`4` of `4` instances passed**
  across `2` families (`B1` `2,000,000 ps` chunked-prefill TTFT deferral and
  `B2` three-role step token progression `{d0: 3, p_done: 1, p_chunk: 0}` in
  both vLLM and SGLang).
- **Scored refusal controls:** **`4` of `4` passed** (`R1`..`R4`).

## Step-by-step live trace across the three-role mixed batch (`C1` vLLM vs `C3` SGLang)

Under `1,000,000 ps` (`1.0 us`) constant step service and a `12`-token chunk
budget, `d0` (`16` prompt, `6` output) arrives at `0 ps`, and `p_done` (`6`
prompt, `4` output) plus `p_chunk` (`20` prompt, `4` output) arrive at
`2,500,000 ps` (`2.5 us`):

| Step | Virtual window (us) | `C1` vLLM scheduled `(id, phase, new, ctx)` | `C1` wire `sampled_request_ids` | `C3` SGLang `ForwardMode` & scheduled `(id, phase, new, ctx)` | `C3` wire `sampled_request_ids` | Framework grew set |
|---:|---|---|---|---|---|---|
| 0 | `0.0 -> 1.0` | `(d0, prefill, 12, 12)` | omitted (`num_sampled=0`) | `EXTEND`: `(d0, prefill, 12, 12)` | `[]` | `{}` |
| 1 | `1.0 -> 2.0` | `(d0, prefill, 4, 16)` | omitted (`num_sampled=1`) | `EXTEND`: `(d0, prefill, 4, 16)` | `["d0"]` | `{"d0"}` |
| 2 | `2.0 -> 3.0` | `(d0, decode, 1, 17)` | omitted (`num_sampled=1`) | `DECODE`: `(d0, decode, 1, 17)` | `["d0"]` | `{"d0"}` |
| **3** | **`3.0 -> 4.0`** | **`(d0, decode, 1, 18), (p_done, prefill, 6, 6), (p_chunk, prefill, 5, 5)`** | **`["d0", "p_done"]`** | **`MIXED`: `(p_done, prefill, 6, 6), (p_chunk, prefill, 5, 5), (d0, decode, 1, 18)`** | **`["p_done", "d0"]`** | **`{"d0", "p_done"}`** |
| **4** | **`4.0 -> 5.0`** | **`(d0, decode, 1, 19), (p_done, decode, 1, 7), (p_chunk, prefill, 10, 15)`** | **`["d0", "p_done"]`** | **`MIXED`: `(p_chunk, prefill, 10, 15), (p_done, decode, 1, 7), (d0, decode, 1, 19)`** | **`["p_done", "d0"]`** | **`{"d0", "p_done"}`** |
| 5 | `5.0 -> 6.0` | `(d0, decode, 1, 20), (p_done, decode, 1, 8), (p_chunk, prefill, 5, 20)` | omitted (`num_sampled=3`) | `MIXED`: `(p_chunk, prefill, 5, 20), (p_done, decode, 1, 8), (d0, decode, 1, 20)` | `["p_chunk", "p_done", "d0"]` | `{"d0", "p_done", "p_chunk"}` |
| 6 | `6.0 -> 7.0` | `(d0, decode, 1, 21), (p_done, decode, 1, 9), (p_chunk, decode, 1, 21)` | omitted (`num_sampled=3`) | `DECODE`: `(p_chunk, decode, 1, 21), (p_done, decode, 1, 9), (d0, decode, 1, 21)` | `["p_chunk", "p_done", "d0"]` | `{"d0", "p_done", "p_chunk"}` |
| 7 | `7.0 -> 8.0` | `(p_chunk, decode, 1, 22)` | omitted (`num_sampled=1`) | `DECODE`: `(p_chunk, decode, 1, 22)` | `["p_chunk"]` | `{"p_chunk"}` |
| 8 | `8.0 -> 9.0` | `(p_chunk, decode, 1, 23)` | omitted (`num_sampled=1`) | `DECODE`: `(p_chunk, decode, 1, 23)` | `["p_chunk"]` | `{"p_chunk"}` |

Step 3 exercises all three batch roles simultaneously (`decode` + `completed
prefill` + `incomplete chunked prefill`, `num_sampled = 2 > len(decode_ids) = 1`).
Both `CompletionReducer` and `HtsimRequestMetricReducer` produce identical
per-request metrics across `C1`, `C2`, and `C3` with `0 ps` conservation
residual:

- `d0`: `TTFT = 2,000,000 ps` (`0 ps` queue + `2,000,000 ps` 2-chunk prefill),
  `TPOT = 1,000,000 ps`, `6` tokens.
- `p_done`: `TTFT = 1,500,000 ps` (`500,000 ps` arrival queue + `1,000,000 ps`
  1-step prefill), `TPOT = 1,000,000 ps`, `4` tokens.
- `p_chunk`: `TTFT = 3,500,000 ps` (`500,000 ps` arrival queue + `3,000,000 ps`
  3-chunk prefill), `TPOT = 1,000,000 ps`, `4` tokens.

## Wire compatibility

- In `C1` and `C4a` (default `emit_sampled_request_ids=False`),
  `"sampled_request_ids"` is omitted on every zero-sample (`num_sampled == 0`)
  and all-sample (`num_sampled == len(scheduled)`) JSONL line, preserving
  unchunked and committed `no_replay_r1_p4_steps.jsonl` wire bytes identically.
- In `C4b` (`sample_identity=False`), SGLang's legacy wire record omits both
  `"num_sampled"` and `"sampled_request_ids"`.
- In `CompletionReducer`, synthetic wire records with omitted
  `sampled_request_ids` still resolve decode-only partial counts (`E9`),
  zero-sample (`E10`), all-sample and legacy (`E11`), and fail closed on
  ambiguous partial prefills or invalid identity lists (`R1`..`R4`).
