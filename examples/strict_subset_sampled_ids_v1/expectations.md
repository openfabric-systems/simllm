# Strict-Subset Sampled Request Identities Expectations (`CORE-17`)

This file and `expectations.json` are frozen before any library implementation
or study execution for `CORE-17`.

## Problem and acceptance contract

`simllm.core.sampled_request_ids` and `CompletionReducer` (`CORE-5`) accept an
explicit `StepRecord.sampled_request_ids`, infer the scheduled decode subset
when an omitted list's `num_sampled` coincides with `len(decode_ids)`, preserve
the legacy all-scheduled reading when `num_sampled is None`, and refuse any
ambiguous partial prefill count (`0 < num_sampled < len(scheduled)` with
`num_sampled != len(decode_ids)` and `sampled_request_ids is None`).

In SGLang, `SglStepTranslator` defaults `sample_identity=True` (`SGL-12`), which
populates `num_sampled` and `sampled_request_ids` while retaining
`sample_identity=False` for the absent-count legacy wire shape. In vLLM,
however, `SimExecutorConfig.emit_sampled_request_ids` defaults to `False` and
`StepTranslator.translate` emitted `num_sampled = sum(produces_token)` with
`sampled_request_ids = None` even when `0 < num_sampled < len(scheduled)`. Under
vLLM v1's chunked prefill, any step combining a decode request, a completed
prefill request, and an incomplete mid-prompt chunked prefill has
`0 < num_sampled < len(scheduled)` with `num_sampled > len(decode_ids)`, causing
default vLLM step streams to fail closed at `CompletionReducer` and
`HtsimRequestMetricReducer`.

`CORE-17` closes that gap: vLLM's `StepTranslator` populates
`StepRecord.sampled_request_ids` automatically whenever
`0 < num_sampled < len(scheduled)` (or when `emit_sampled_request_ids=True`),
while keeping `sampled_request_ids = None` (omitted on the JSON wire) on
zero-sample (`num_sampled == 0`) and all-sample (`num_sampled == len(scheduled)`)
steps when `emit_sampled_request_ids=False`.

## Experimental matrix (`5` live framework cells, constant `1,000,000 ps` step service)

Using pinned `ibm-granite/granite-3.0-1b-a400m-instruct`
(`ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445`), constant `1,000,000 ps` (`1.0 us`)
single-operation `CoarseDeviceRuntime` + `CompletionReducer` (`CORE-5`) step
service, and synthetic non-EOS token prompts (`ignore_eos=True`):

1. `C1_vllm_three_role_default`: live in-process vLLM `0.27.1` (`SimWorker`,
   default `emit_sampled_request_ids=False`, `enable_chunked_prefill=True`,
   `max_num_batched_tokens=12`) on `d0` (`16` prompt, `6` output at `0 ps`),
   `p_done` (`6` prompt, `4` output at `2,500,000 ps`), and `p_chunk` (`20`
   prompt, `4` output at `2,500,000 ps`). Step 0 realizes zero-sample
   (`12/16` of `d0`, `num_sampled == 0`), Steps 1-2 realize all-sample, Step 3
   realizes all three roles simultaneously (`d0` decode `1` + `p_done`
   completed prefill `6/6` + `p_chunk` chunked prefill `5/20`,
   `num_sampled == 2 < 3`), Step 4 realizes decode-plus-chunked-prefill
   (`num_sampled == 2 < 3`), and Step 5+ realize all-sample completion and
   decode.
2. `C2_vllm_three_role_opt_in`: identical vLLM run with
   `emit_sampled_request_ids=True`.
3. `C3_sglang_three_role_default`: live in-process SGLang (`bfeae4e7`,
   `SimTpModelWorker` + `SglangSchedulerPump`, default `sample_identity=True`,
   `chunked_prefill_size=12`, `enable_mixed_chunk=True`,
   `disable_radix_cache=True`) on the identical three requests and arrival
   timestamps.
4. `C4a_vllm_unchunked_all_sample_wire`: live unchunked vLLM
   (`enable_chunked_prefill=False`, default `emit_sampled_request_ids=False`) on
   `u0, u1` (`8` prompt, `3` output at `0 ps`).
5. `C4b_sglang_unchunked_legacy_wire`: live unchunked SGLang
   (`chunked_prefill_size=-1`, `sample_identity=False`) on `u0, u1`.

## Evidence classes (kept strictly separate)

### Fatal-unscored guards (`5`)

- `G1_pinned_frameworks_and_model`: vLLM `0.27.1`, SGLang `0.5.19*` at commit
  `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3`, and Granite `config.json` SHA-256
  `ca4bb3a5c1bdef988ab413e0d731640446da65316e4ed16de3666cd96ecc3a0b`.
- `G2_vllm_three_role_step_realized`: `C1` realizes at least one step carrying a
  decode member, a completed-prefill member, and an unsampled chunked-prefill
  member simultaneously (`0 < num_sampled < len(scheduled)` and
  `num_sampled > len(decode_ids)`).
- `G3_sglang_three_role_step_realized`: `C3` realizes at least one `MIXED` step
  carrying a decode member, a completed-prefill member, and an unsampled
  chunked-prefill member simultaneously.
- `G4_zero_and_all_sample_steps_realized_in_c1`: `C1` realizes at least one
  non-empty zero-sample step (`num_sampled == 0`) and at least four non-empty
  all-sample steps (`num_sampled == len(scheduled)`).
- `G5_all_requests_completed_exact_lengths`: every request across `C1..C4b`
  completes with its exact declared output token count.

### Scored exact-oracle relations (`12`)

- `E1_c1_vllm_mask_matches_engine_outputs`: on every step of `C1`,
  `sampled_request_ids(record)` equals the exact set of requests whose live vLLM
  `RequestOutput` grew by one token, and on every strict-subset step
  `record.sampled_request_ids` preserves `record.scheduled` order.
- `E2_c1_vllm_zero_and_all_sample_omit_wire_field`: in `C1`'s serialized
  `steps.jsonl`, `"sampled_request_ids"` is present if and only if
  `0 < num_sampled < len(scheduled)`, and absent on every `num_sampled == 0` and
  `num_sampled == len(scheduled)` line.
- `E3_c2_vllm_opt_in_emits_all_and_matches_c1_metrics`: in `C2`,
  `"sampled_request_ids"` is present on every `steps.jsonl` line (including `[]`
  on zero-sample), and `CompletionReducer` produces identical per-request
  `RequestMetric` histories to `C1`.
- `E4_c3_sglang_mask_matches_scheduler_outputs`: on every step of `C3`,
  `sampled_request_ids(record)` equals `set(outcome.output_grew_request_ids)` and
  `record.sampled_request_ids` preserves `record.scheduled` order.
- `E5_cross_framework_exact_ttft_and_tpot_agreement`: across `C1` (vLLM default),
  `C2` (vLLM opt-in), and `C3` (SGLang default), both `CompletionReducer` and
  `HtsimRequestMetricReducer` produce `TTFT(d0) = 2,000,000 ps`,
  `TTFT(p_done) = 1,500,000 ps`, `TTFT(p_chunk) = 3,500,000 ps`, and
  `TPOT = 1,000,000 ps` for all three requests with `0 ps` conservation
  residual.
- `E6_c4a_vllm_unchunked_wire_omits_sampled_ids`: every non-empty line in `C4a`'s
  `steps.jsonl` carries `"num_sampled"` equal to `len(scheduled)` and omits
  `"sampled_request_ids"`.
- `E7_c4b_sglang_legacy_wire_omits_both_fields`: every line in `C4b`'s
  `steps.jsonl` omits both `"num_sampled"` and `"sampled_request_ids"` and
  resolves through `sampled_request_ids(record)` to the full scheduled set.
- `E8_json_wire_roundtrip_preserves_all_five_cells`: reading every cell's
  `steps.jsonl` via `step_records_from_jsonl` and re-serializing via
  `step_records_to_json` reproduces every line byte-for-byte.
- `E9_reducer_decode_only_unique_inference_preserved`: a wire record with
  `sampled_request_ids=None` and `0 < num_sampled == len(decode_ids) < len(scheduled)`
  still resolves `sampled_request_ids(record) == decode_ids` and reduces
  without error in `CompletionReducer`.
- `E10_reducer_zero_sample_wire_record_preserved`: a wire record with
  `sampled_request_ids=None` and `num_sampled == 0` resolves to `set()` and
  emits zero `RequestMetric`s while carrying pending attribution into the next
  sampled step.
- `E11_reducer_all_sample_and_legacy_wire_records_preserved`: wire records with
  `sampled_request_ids=None` and either `num_sampled == len(scheduled)` or
  `num_sampled is None` both resolve to `set(scheduled_ids)` with identical
  `CompletionReducer` metrics.
- `E12_committed_no_replay_fixture_unchanged`: re-reading
  `tests/fixtures/vllm/no_replay_r1_p4_steps.jsonl` preserves its SHA-256
  `71862c9a49814bef3fc830f647f1b439d9c4d6ad0ef9707be6597528adb1808a` and
  re-serializes identically.

### Scored behavioral relations (`2` families, `4` instances)

- `B1_chunked_prefill_defers_ttft_beyond_completed_cohort_peer` (`2` instances:
  `C1` vLLM and `C3` SGLang): for `p_done` and `p_chunk` admitted at the
  identical timestamp `2,500,000 ps`, `TTFT(p_chunk) - TTFT(p_done) == 2,000,000 ps`
  (`2` extra chunk steps), whereas an all-scheduled misattribution would assign
  both `1,500,000 ps` on Step 3.
- `B2_strict_subset_step_advances_decode_without_spurious_token` (`2` instances:
  `C1` vLLM and `C3` SGLang): on the 3-role mixed Step 3, `d0`'s cumulative
  token count advances from `2` to `3`, `p_done` reaches token `1`, and
  `p_chunk` remains at `0` emitted tokens until Step 5.

### Refusal controls (`4`)

- `R1_ambiguous_partial_prefill_without_ids_refused`
- `R2_unscheduled_sampled_request_id_refused`
- `R3_duplicate_sampled_request_id_refused`
- `R4_sampled_cardinality_disagreement_refused`
