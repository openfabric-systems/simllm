# Live in-process SGLang scheduler replay expectations (PLAY-16)

Status: frozen before implementation of `simllm-preplay-trace-v2` oracle loading
in `SglReplayTokenSource`, before `SglangSchedulerPump` detokenizer token-ID
collection, and before any live run of this study.

## Question and scope

`PLAY-7` landed `SglReplayTokenSource`, its refusal boundaries, and its
fabricated-token off path (`replay_run_path=None`), all tested against stub
`ScheduleBatch` objects. This study drives `SglReplayTokenSource` through a real
in-process `sglang.srt.managers.scheduler.Scheduler` stepped by
`SglangSchedulerPump` over both supported pre-play trace schemas
(`simllm-preplay-trace-v1` and `simllm-preplay-trace-v2`), across single-request,
batched, staggered arrival-gated chunked-prefill (`MIXED`), and capacity-queued
regimes.

This study claims framework-level replay fidelity and off-path record-stream
identity on the bufferless simulated worker (`SimTpModelWorker`) at pinned
SGLang commit `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3`
(`0.5.19.dev345+gbfeae4e79`). It makes no silicon kernel-timing calibration
claim.

## Pinned inputs and geometry

- Pinned SGLang commit: `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3`
  (`sglang == 0.5.19.dev345+gbfeae4e79`, Python `3.10.18`).
- Pinned model snapshot: `ibm-granite/granite-3.0-1b-a400m-instruct` revision
  `ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445` (`config.json` SHA-256
  `ca4bb3a5c1bdef988ab413e0d731640446da65316e4ed16de3666cd96ecc3a0b`).
- Tracked `v1` trace: `examples/preplay_trace_v1/granite_length_cap.jsonl`
  (SHA-256 `36334f3aaa767c46d5f9c8498e02f6c2805a46e5000a57aea2747e17dd5d1341`,
  request `length-cap`, 10 prompt tokens, 1 oracle output token `[38]`).
- Tracked `v2` SGLang trace:
  `examples/sglang_composed_deployment_v1/fixtures/routing-trace.jsonl`
  (SHA-256 `da0096b696564f365003d11565f4cbc5bed33ab47f7236c52b3ca7c989fd4982`,
  requests `p0`, `p1`, `p2`, `p3`, 8 disjoint prompt tokens each, 20 oracle
  output tokens each).
- Simulated worker envelope: single-rank BF16 Granite 3.0 1B A400M geometry
  (`num_layers=24`, `hidden_size=1024`, `intermediate_size=512`, `num_heads=16`,
  `num_kv_heads=8`, `head_size=64`, `vocab_size=49155`, `dtype_bytes=2`,
  `num_experts=32`, `top_k=8`, `moe_intermediate_size=512`,
  `local_num_experts=32`), `GPU_ENVELOPES["b100"]` (`8.0 TB/s` HBM, `0.7`
  roofline efficiency -> `5.6 TB/s` effective), ideal host initiation, no
  external network sink, fabricated off-path `token_id=512`.
- Scheduler settings: `device="cpu"`, `dtype="float32"`, `tp_size=1`,
  `page_size=1`, `context_length=256`, `max_total_tokens=512`,
  `random_seed=173`.

## Frozen cell sweep

1. `v1-single`: `length-cap` from the `v1` trace joined at `0 ps`,
   `max_running_requests=8`, `chunked_prefill_size=-1`, paired across `replay`
   (`replay_run_path` set, `max_new_tokens=1`) and `off_path`
   (`replay_run_path=None`, `max_new_tokens=1`).
2. `v2-batch4-unchunked`: `p0..p3` from the `v2` SGLang trace joined at `0 ps`,
   `max_running_requests=8`, `chunked_prefill_size=-1`, paired across `replay`
   (`max_new_tokens=20`) and `off_path` (`replay_run_path=None`,
   `max_new_tokens=20`).
3. `v2-batch4-staggered-chunk4`: `p0..p3` from the `v2` SGLang trace joined at
   `0`, `600,000,000`, `1,200,000,000`, and `1,800,000,000 ps`,
   `max_running_requests=8`, `chunked_prefill_size=4` (splitting every 8-token
   prompt into two 4-token extend chunks and overlapping later chunks with
   active decodes in `MIXED` steps), paired across `replay` (`max_new_tokens=20`)
   and `off_path` (`replay_run_path=None`, `max_new_tokens=20`).
4. `v2-cap2-declared24-vs-joined20`: `p0..p3` arriving at `0 ps` under
   `max_running_requests=2`, `chunked_prefill_size=-1`, comparing `joined`
   (`replay_run_path` set, oracle `max_new_tokens=20`) against `declared`
   (`replay_run_path=None`, workload-declared `max_new_tokens=24`).

## Evidence classes (strictly separated, never summed)

### 1. Fatal guards (unscored; any failure voids the run)

- `G1` (provenance and cleanliness): clean tracked worktree, freeze commit is an
  ancestor of `HEAD`, `expectations.json` SHA-256 matches, pinned SGLang commit
  and version match, Python is `3.10.18`, offline environment variables
  (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `SIMLLM_SGLANG_ENABLE=1`) are
  active, and model config plus both tracked trace SHA-256 digests match.
- `G2` (live seam reachability and physical step bounds): every live run
  constructs SGLang's real `Scheduler` and `SimTpModelWorker`, `worker.replay`
  is `SglReplayTokenSource` in replay arms and `None` in off-path arms, and
  every settled step latency lies strictly inside `[400,000,000, 600,000,000] ps`
  (above the model-independent `2,566,914,048 / 8.0e12 s = 320,864,256 ps` HBM
  resident-weight floor on `b100`).
- `G3` (completion conservation): every submitted request produces exactly one
  terminal `PumpCompletion` with `retraction_count == 0`,
  `cached_token_count == 0`, and `pump.has_unfinished_requests == False`.
- `G4` (chunked and mixed execution): in `v2-batch4-staggered-chunk4`, the real
  `Scheduler` executes at least one mid-prompt step with `num_sampled == 0` and
  at least one `MIXED` step with `0 < num_sampled < len(record.scheduled)`.

### 2. Exact-oracle rows (`18` rows)

- `E1` (`13` live replay request rows: `1` in `v1-single`, `4` in
  `v2-batch4-unchunked`, `4` in `v2-batch4-staggered-chunk4`, `4` in
  `v2-cap2-declared24-vs-joined20` joined arm): `finish_reason == "length"`,
  `output_token_count == oracle.output_length`, worker replay snapshot
  `served_token_ids == oracle.output_token_ids`, scheduler detokenizer stream
  `output_token_ids == oracle.output_token_ids`, and request ID recorded in
  `completed_request_ids`.
- `E2` (`3` matched-length off-path byte-identity rows: `v1-single`,
  `v2-batch4-unchunked`, `v2-batch4-staggered-chunk4`): with
  `replay_run_path=None` and equal `max_new_tokens`, the streamed
  `step-records.jsonl` file is byte-identical (`SHA-256` and raw bytes) to the
  replay arm, every `StepResult` (`step_index`, `step_latency_ps`,
  `completed_at_ps`) and per-request `TTFT` and `TPOT` agree to `0 ps`, and the
  scheduler detokenizer stream emits `(512,) * oracle.output_length`.
- `E3` (`2` first-wave TTFT invariance rows in
  `v2-cap2-declared24-vs-joined20` for `p0` and `p1`):
  `TTFT_joined(r) - TTFT_declared(r) == 0 ps`.

### 3. Prospective behavioral relations (`7` instances across `3` families)

In `v2-cap2-declared24-vs-joined20`, each step streams `2,566,914,048` resident
weight bytes plus `100,663,296` LM-head bytes (`2,667,577,344` bytes ->
`476,353,097 ps` base at `5.6 TB/s`, plus `49,152` KV bytes per context token =
`8,777.14 ps/token`). Under `max_running_requests=2`, `p0` and `p1` occupy both
slots for `20` steps (`1` prefill + `19` decode steps) in `joined` versus `24`
steps (`1` prefill + `23` decode steps) in `declared`, so `p2` and `p3` emit
their first token at step `21` versus step `25`, and total makespan spans `40`
steps versus `48` steps:

- `B1` (`2` instances, `p2` and `p3` queue-release TTFT shift):
  `TTFT_joined(r) / TTFT_declared(r)` lies inside `[0.835, 0.845]` (first-order
  step ratio `21 / 25 = 0.8400`) and `TTFT_declared(r) - TTFT_joined(r)` lies
  inside `[1,890,000,000, 1,925,000,000] ps`.
- `B2` (`1` instance, capacity-queued makespan ratio):
  `makespan_joined / makespan_declared` lies inside `[0.828, 0.838]`
  (first-order step ratio `40 / 48 = 0.8333`) and
  `makespan_declared - makespan_joined` lies inside
  `[3,780,000,000, 3,850,000,000] ps`.
- `B3` (`4` instances, `p0..p3` resident-weight-dominated TPOT stability):
  `TPOT_joined(r) / TPOT_declared(r)` lies inside `[0.999, 1.001]` for each of
  `p0`, `p1`, `p2`, and `p3`.

### 4. Live refusal controls (`4` negative controls, kept separate)

Driven through a real in-process `Scheduler` with `SglReplayTokenSource`
configured:

- `R1` (`unknown-request-id`): unjoined `rid` raises `RuntimeError` before any
  token is served.
- `R2` (`mismatched-max-new-tokens`): `p0` submitted with `max_new_tokens=24`
  instead of `20` raises `RuntimeError`.
- `R3` (`early-stop-token`): `p0` submitted with `stop_token_ids=[858]` raises
  `RuntimeError`.
- `R4` (`logprob-refused`): `p0` submitted with `return_logprob=True` raises
  `NotImplementedError`.
