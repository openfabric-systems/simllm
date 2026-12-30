# Live SGLang sampled-row rule confirmation v1: results (SGL-22)

Status: **PASS** (`SGL-22` closed).

## Chronology and frozen provenance

- Baseline `as_of_commit`: `52a91ebbe22b1d1850136106431e1ceb639cde54`
- Expectations-only freeze commit:
  `65d9f3eddc6b30b388806a49ac034bbd73f06e19` (`expectations.json` SHA-256
  `637dd1e50a5e6430632274f3d1aff7a0392962894e4c46d69f9b4d390d993f21`)
- Implementation commits:
  - `2bd62f86b104b8d64ae3e54d10fa8eb9f41e5511`: added
    `PumpStepOutcome.output_grew_request_ids` to `SglangSchedulerPump.step()`,
    unit tests, and `run_study.py`.
  - `FAIL` `run1` (`results.json` SHA-256
    `62486140f93d817fe5260a8ddf422e6d3c4ca430ec8704f6d0bce91a2d51d380`,
    preserved unchanged): held `5/5` fatal guards, `4/4` behavioral relations,
    `3/3` refusal controls, and `8/12` exact-oracle rows; the `4` failing rows
    occurred solely because `run_study.py` wrapped `simllm.core.sampled_request_ids`'s
    `set[str]` return value in `list(...)` and compared Python hash-iteration
    order against batch order, while `StepRecord.sampled_request_ids` and
    `PumpStepOutcome.output_grew_request_ids` already matched SGLang's
    `Req.output_ids` growth in exact batch order on `100%` of steps.
  - `d7424951`: compared `sampled_request_ids(rec)` as a `set[str]` alongside
    the ordered `list(rec.sampled_request_ids) == grew_list` check, with
    `expectations.json` untouched.
- Scored `run2` (`results.json` SHA-256
  `d648d7995e856d8203a37657b6e1da2ed407395b0c43fd257ab7e479dea84bd0`):
  **PASS** (`run2` reproduced every cell trajectory, step timestamp, and
  request attribution identically).

## Evidence summary by class (never summed)

| Evidence class | Held | Evaluated | Verdict |
|---|---:|---:|---|
| Fatal structural, reachability, and conservation guards (`G1..G5`) | 5 | 5 | HELD |
| Scored exact-oracle per-step `output_ids`, cumulative-count, and compatibility rows (`E1..E3`) | 12 | 12 | HELD |
| Scored prospective behavioral TTFT-placement and retraction-ordering instances (`B1..B2`) | 4 | 4 | HELD |
| Scored refusal controls (`R1..R3`) | 3 | 3 | HELD |

## Cell summary

| Cell | `chunked_prefill_size` | `enable_mixed_chunk` | `max_total_tokens` | `sample_identity` | Steps | Mid-prompt unsampled rows | `MIXED` steps (partial-sample) | Retractions (post-retract unsampled chunks) | Step mismatches |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| `C1_chunked_prefill_extend` | `4` | `false` | `512` | `true` | `11` | `4` | `0` (`0`) | `0` (`0`) | `0` |
| `C2_mixed_extend_and_decode` | `4` | `true` | `512` | `true` | `17` | `8` | `9` (`7`) | `0` (`0`) | `0` |
| `C3_decode_retraction_and_reprefill` | `16` | `false` | `84` | `true` | `40` | `2` | `0` (`0`) | `1` (`2`) | `0` |
| `C4a_unchunked_sampled_on` | `-1` | `false` | `512` | `true` | `16` | `0` | `0` (`0`) | `0` (`0`) | `0` |
| `C4b_unchunked_compat_off` | `-1` | `false` | `512` | `false` | `16` | `0` | `0` (`0`) | `0` (`0`) | `0` |

## Key findings

1. **Exact per-step agreement across chunked prefill, `MIXED` batches, and decode retraction (`E1`, `E2`):**
   - Across all `84` executed steps of `C1`, `C2`, `C3`, and `C4a`,
     `StepRecord.sampled_request_ids`, `StepRecord.num_sampled`,
     `sampled_request_ids(record)`, and `PumpStepOutcome.output_grew_request_ids`
     matched SGLang's own per-step `Req.output_ids` growth in
     `process_batch_result` with `0` mismatches (`0` unscheduled growths and
     every growing request advancing by `1` token).
   - In `C1` (`4` zero-sampled `EXTEND` steps) and `C2` (`9` `MIXED` steps, `7`
     with `0 < num_sampled < len(scheduled)`), every multi-chunk prefill
     request placed its `first_token_at_ps` on its final prefill chunk rather
     than its first chunk (`B1`, `2/2`).
   - In `C3`, tightening `max_total_tokens` to `84` triggered SGLang's real
     `retract_decode` path (`#retracted_reqs: 1, #new_tokens_gained: 34`): the
     retracted request preserved its `35` generated tokens, re-prefilled `43`
     tokens across `16 + 16 + 11` chunks (`2` zero-sampled middle chunks
     followed by `1` final sampling chunk), and finished at `3,971.350 us`
     after the survivor (`3,673.810 us`) with higher TPOT (`107.814 us` vs
     `102.139 us`, `B2` `2/2`) and exact cumulative sampled-step count `36 ==
     len(req.output_ids)`.
2. **Unchanged `sample_identity=False` compatibility stream (`E3`, `R1..R3`):**
   - Every JSONL row of `C4b_unchunked_compat_off` omitted `"num_sampled"` and
     `"sampled_request_ids"` (`None` in memory), matched `C4a`'s field-stripped
     JSONL rows across all `16` steps, and produced identical `StepResult`
     timestamps and `HtsimRequestMetricReducer` attributions, while enabling
     chunked prefill with `sample_identity=False` raised `RuntimeError` via
     `chunked_prefill_refusal` before any step executed (`3/3` refusals).
