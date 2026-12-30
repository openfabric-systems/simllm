# Live in-process SGLang scheduler replay results (PLAY-16)

Contract: [expectations.md](expectations.md) and [expectations.json](expectations.json),
frozen in commit `21ac7ae448cf1e77e0742f28e31a05235ae6c101` (`expectations.json`
SHA-256 `66fa016c4894ca13475e06b1e9fa5cf893cbfd253c1ab867058a1e8232deb58c`) before
any `simllm-preplay-trace-v2` oracle support in `SglReplayTokenSource`, before
`SglangSchedulerPump` detokenizer token-ID collection, and before any live run.

## Chronology

1. Expectations-only commit `21ac7ae448cf1e77e0742f28e31a05235ae6c101` froze the
   four live cells, physical step bounds, 18 exact-oracle rows, 7 prospective
   behavioral relations across 3 families, and 4 live refusal controls.
2. Implementation commit `e82f47e60df188640c953ab23c68b3a6f0d12a99` switched
   `SglReplayTokenSource` to `read_replay_oracle_requests` so it validates both
   `simllm-preplay-trace-v1` and `simllm-preplay-trace-v2`, added
   `read_output_token_ids` and cumulative `output_token_ids` tracking on
   `SglangSchedulerPump`, and implemented `run_study.py`.
3. `run1` failed before constructing `Scheduler` or observing any step because
   `simllm.adapters.sglang.configure` takes no `clock` keyword argument;
   commit `eee948addb8eac9948f889e8dde1ae0c0436cd5d` fixed that call signature
   without touching expectations.
4. `run2` (retained external `results.json` SHA-256
   `32c2e62cf63ef65aafbce64289915fb95815316ce0663704f8f7e21e22c59e48`) executed
   all cells and passed `18/18` exact-oracle rows, `7/7` behavioral relations,
   and `4/4` refusal controls, but was classified `VOID` by fatal guard `G4`:
   in `v2-batch4-staggered-chunk4`, SGLang ran `4` mid-prompt extend steps and
   `0` `MIXED` steps (`27` steps total) because `ServerArgs.enable_mixed_chunk`
   defaults to `False` at pinned commit `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3`
   unless explicitly set.
5. Commit `87aec2e0` added `enable_mixed_chunk: bool = False` to
   `build_in_process_scheduler` (preserving default callers unchanged) and
   enabled it when `chunked_prefill_size > 0` in `run_study.py`. Neither
   `expectations.md` nor `expectations.json` was modified.
6. `run3` (tracked [results.json](results.json), SHA-256
   `0a38e457bde7e69003dc3d5a64145281000e5d32dc2f7f0ea2dc9d64f996bc32`) completed
   with verdict `PASS`.

## Headline (evidence classes kept strictly separate, never summed)

- Fatal guards: `18/18` held across `4` guard families (`verdict: PASS`, not
  void).
- Exact-oracle rows: `18/18` passed (`13` live request-completion rows, `3`
  matched-length off-path byte-identity rows, `2` Wave-1 TTFT invariance rows).
- Prospective behavioral relations: `7/7` passed across `3` families (`B1`,
  `B2`, `B3`).
- Live refusal controls: `4/4` passed against a real in-process `Scheduler`.

## Exact-oracle and mixed-chunk findings

Across all four cells (`v1-single`, `v2-batch4-unchunked`,
`v2-batch4-staggered-chunk4`, and `v2-cap2-declared24-vs-joined20` joined arm),
every one of the `13` replayed requests reached SGLang's own terminal
`PumpCompletion` with `finish_reason == "length"`, `retraction_count == 0`,
`cached_token_count == 0`, and `output_token_count` equal to the oracle length
(`1` for `length-cap`, `20` for each of `p0..p3`). Both
`worker.replay.snapshot().served_token_ids` and the `Scheduler`'s own
detokenizer `BatchTokenIDOutput.output_ids` channel (`pump.emitted_token_ids`)
agreed token-for-token with the joined oracle on all `241` served tokens.

In `v2-batch4-staggered-chunk4` (`chunked_prefill_size=4`,
`enable_mixed_chunk=True`, arrivals at `0`, `0.6`, `1.2`, and `1.8 ms`), the
live `Scheduler` executed `35` steps including `1` pure mid-prompt step (`p0`'s
first 4-token chunk, `num_sampled=0`) and `13` `MIXED` steps where SGLang packed
active decode tokens alongside partial prompt chunks within the 4-token budget
(including step 4, a three-request `MIXED` batch scheduling `p1`'s final 2-token
extend chunk, `p2`'s initial 1-token mid-prompt chunk, and `p0` decode with
`num_sampled=2` and `sampled_request_ids=["p1", "p0"]`). `SglReplayTokenSource`
emitted the fallback token `512` on every mid-prompt row without advancing its
oracle index, SGLang discarded those mid-prompt slots in
`process_batch_result_prefill`, and every request still finished with its exact
20-token oracle sequence.

| Cell | Steps (`replay` / `off_path`) | `step-records.jsonl` bytes | `replay` vs `off_path` SHA-256 | Step latency span (ps) |
|:---|---:|---:|:---|---:|
| `v1-single` | `1 / 1` | `327` | identical (`6b66af9c...`) | `476,547,291` |
| `v2-batch4-unchunked` | `20 / 20` | `13,195` | identical (`ede0e1c2...`) | `476,635,062` to `477,302,125` |
| `v2-batch4-staggered-chunk4` | `35 / 35` | `18,915` | identical (`63918fb6...`) | `476,389,302` to `477,302,125` |
| `v2-cap2-declared24-vs-joined20` | `40 / 48` | `16,584 / 19,928` | distinct (`40` vs `48` steps) | `476,494,628` to `476,898,377` |

In all three matched-length cells (`E2`), disabling `replay_run_path` produced a
byte-identical `step-records.jsonl` stream and `0 ps` difference on every
`StepResult`, `TTFT`, and `TPOT`, while emitting `(512,) * L` on the detokenizer
channel.

## Behavioral queue-release response (`v2-cap2-declared24-vs-joined20`)

Under `max_running_requests=2`, Wave-1 requests `p0` and `p1` kept identical
TTFTs to the picosecond (`476,494,628 ps`, `0 ps` delta, `E3`). Pinning their
oracle length (`20` versus declared `24`) freed both running slots four decode
steps earlier (`step 20` versus `step 24`):

| Instance | Metric | Frozen band | Observed | Verdict |
|:---|:---|:---|---:|:---|
| `B1:p2` | `TTFT_joined / TTFT_declared` (`delta_ps`) | `[0.835, 0.845]` (`[1.890e9, 1.925e9] ps`) | `0.839938` (`1,907,488,181 ps`) | PASS |
| `B1:p3` | `TTFT_joined / TTFT_declared` (`delta_ps`) | `[0.835, 0.845]` (`[1.890e9, 1.925e9] ps`) | `0.839938` (`1,907,488,181 ps`) | PASS |
| `B2:makespan` | `makespan_joined / makespan_declared` (`delta_ps`) | `[0.828, 0.838]` (`[3.780e9, 3.850e9] ps`) | `0.833272` (`3,814,976,362 ps`) | PASS |
| `B3:p0..p3` | `TPOT_joined / TPOT_declared` (each of 4 requests) | `[0.999, 1.001]` | `0.999926` (`476.670` vs `476.705 us`) | PASS (`4/4`) |

All four live refusal controls (`unknown-request-id`,
`mismatched-max-new-tokens`, `early-stop-token` at output positions `[2, 12]`,
and `logprob-refused`) failed closed with their frozen exception types and
messages when driven through the live `Scheduler`.

## Scope and limitations

`PLAY-16` closes: `SglReplayTokenSource` is now live-qualified under a real
in-process SGLang `Scheduler` across both `v1` and `v2` pre-play trace schemas,
chunked and `MIXED` batches, and capacity-queued admission, with an exact
byte-identical `replay_run_path=None` off path. Step durations use the analytic
`b100` `0.7` roofline envelope (`476.39` to `477.30 us`, above the `320.86 us`
HBM resident-weight floor) and make no silicon kernel calibration claim; live
per-step confirmation of the transcribed sampled-row rule including decode
retraction remains `SGL-22`.
