# Independent native engine pending-step cancellation, reset, and failure recovery expectations

This expectations-only contract precedes the implementation and first execution
of `CORE-69` (`examples/independent_engine_cancellation_v1`). Its source base is
`f1775d08105e45923320ba2bcbec9f21ced804ff`; `CORE-68`
(`examples/independent_engine_completion_v1`), `CORE-71`
(`examples/shared_kv_handoff_v1`), and `CORE-70`
(`examples/independent_shared_composition_v1`) are completed prerequisites. The
expectations commit must be recorded before any implementation or study
execution commit. No GPU or model weights are allocated, and
`calibration_claim` is `false`.

## Physical model and preservation boundary

Under `CORE-68` and `CORE-70`, an independent native engine step reserves native
`vLLM 0.27.1` scheduler work at submission `t_sub` and holds its physical price,
cache reservation, and sampled output private until `EngineStepRuntime` retires
the due event at `t_due`. By default (`composition=None` or
`allow_pending_cancellation=False`), calling `abort_request`, `abort_requests`,
`reset_prefix_cache`, `reset_mm_cache`, `reset_encoder_cache`, `sleep`,
`shutdown`, or `close` while a step is pending fails closed with a `(CORE-69)`
rejection before mutating native request or cache ownership.

`CORE-69` introduces one sole `EngineCancellationAuthority`
(`simllm-independent-engine-cancellation-v1`), opted into via
`IndependentCompositionPolicy(allow_pending_cancellation=True)`, that resolves
pending-step request cancellations, cache resets, same-time due races, and
runtime failure aborts **exactly once** without early cache release, leaked
pending work, duplicate completion events, or retries over partially mutated
scheduler state:

1. **In-flight request cancellation without early `BlockPool` release:**
   While an engine step `[t_sub, t_due)` is executing on simulated hardware or
   shared collective/peer fabrics, its scheduled requests' `BlockPool` blocks
   are physically pinned by the in-flight kernel and collective execution. If a
   cancellation arrives at `t_cancel` in `[t_sub, t_due)` for an in-flight
   scheduled request, `EngineCancellationAuthority` stages an immutable
   cancellation intent without calling `Scheduler._free_request` early
   (`BlockPool` `ref_cnt >= 1`, `free_block_queue` unchanged throughout
   `[t_sub, t_due)`). At due retirement `t_due`, the committed physical step
   retires its `StepResult` once, the authority aborts the cancelled request
   before `Scheduler.update_from_output` emits its post-cancel token (so
   co-batched surviving requests under `max_num_seqs >= 2` receive their tokens
   normally while the cancelled request emits zero post-cancel tokens and frees
   its `BlockPool` blocks at exact `t_due`), and records one terminal
   cancellation resolution. Waiting requests not scheduled in the active step or
   in-flight handoffs before decode admission resolve without leaking blocks or
   releasing in-flight producer DMA buffers prior to `KvHandoffJoin`.
2. **Exact-once resolution across duplicate, same-time due-race, and late
   cancellations:**
   - Duplicate cancellations on the same request (while staged in flight or
     after retirement) increment `duplicate_ignored_count` and never emit a
     second `CompletionEvent`, cache free, or `RequestMetric` row.
   - Same-time completion race (`t_cancel == t_due` invoked before
     `complete_due()`): per `EngineStepRuntime`'s deterministic due-first
     retirement order, the already-due physical step at `t_due` retires first. If
     that due step finishes the request's final token, the race resolves once as
     `completed_at_due_race` with `0` duplicate completions; if the request still
     had remaining decode tokens, the due step's token completes once at `t_due`
     and the request immediately aborts at `t_due` before the next step is
     scheduled (`cancelled_after_due_step_race`).
   - Late cancellation (`t_cancel > t_done` after natural completion) resolves
     once as `late_after_completion` with `0` state or metric mutations.
3. **Deferred cache reset at the due step boundary:**
   Invoking `reset_prefix_cache`, `reset_mm_cache`, or `reset_encoder_cache`
   while a step `[t_sub, t_due)` is pending stages the reset intent on
   `EngineCancellationAuthority` without preempting or freeing in-flight
   `BlockPool` blocks before `t_due`. Immediately upon due retirement at
   `t_due`, the authority executes the staged reset atomically (`resolved_at_ps
   == t_due`) and records its boolean outcome.
4. **Fail-closed runtime failure abort and clean fresh-session recovery (zero
   retry on partially mutated scheduler state):**
   When an engine step or shared resource encounters a runtime fault or explicit
   pending-step abort during `[t_sub, t_due)`, `EngineCancellationAuthority`
   resolves the pending receipt once as `aborted_on_failure` at `now_ps`, aborts
   and drains all attached shared authorities (`0` leaked native child PIDs, `0`
   active `PacketPortLedger` extents), restores monkeypatched frontend/core
   bindings, and permanently marks the mutated scheduler instance terminal so
   any retry or step resubmission on that instance is refused fail-closed.
   Constructing a fresh engine or `VllmDisaggregatedSession` in the same process
   recovers cleanly with `0 ps` drift.

## Evidence classes

Fatal guards (`8`), exact closed-form oracles (`6`), prospective behavioral
instances (`12` across `4` families), and refusal/corruption controls (`10`) are
kept in strictly separate classes. Guards, exact oracles, and refusal controls
never inflate the behavioral denominator, and any fatal guard violation makes
the run `VOID` with a null behavioral score.

### Fatal guards (`G1`-`G8`)

- `G1`: Pre-registration commit is an ancestor of `HEAD`, and `expectations.json`
  and `expectations.md` match their frozen git blobs by SHA-256.
- `G2`: All seven tracked prerequisite artifacts (`CORE-68`, `CORE-70`,
  `CORE-71`, and prompt trace) match their frozen SHA-256 digests, and
  `composition=None` plus `allow_pending_cancellation=False` preserve `CORE-68`
  `(CORE-69)` rejections and serialized/independent baseline outputs exactly.
- `G3`: Live runs execute real in-process `vLLM 0.27.1` (`InprocClient`, Granite
  `config.json` SHA-256
  `ca4bb3a5c1bdef988ab413e0d731640446da65316e4ed16de3666cd96ecc3a0b`) with
  `CUDA` uninitialized and real `htsim_rnic --flow-session` reporting effective
  hardware SHA-256
  `252f6a502fe8f0ced3b8848a924a03f27a53acaa9123eea4b692ef7e71c668ae` at pinned
  backend commit `6efec16c54595e8905d37eb45ed9fc9fd7650be2`.
- `G4`: `EngineStepRuntime` is the sole public clock writer; zero premature
  `StepResult`, `StepNetworkOutcome`, or token publications occur before `t_due`.
- `G5`: Zero early `BlockPool` releases occur during `[t_sub, t_due)` across all
  in-flight cancellation and reset cells (`ref_cnt >= 1`, absent from
  `free_block_queue` until `t_due` or `C_join`), and `0` non-null `BlockPool`
  blocks remain referenced at clean session teardown.
- `G6`: Every cancellation, reset, and failure-abort intent resolves at most
  once terminally, with `0` duplicate `CompletionEvent`, `StepResult`, or
  `RequestMetric` completions.
- `G7`: Partially mutated native scheduler state after a runtime fault or
  step-level failure abort is never retried; all native child processes (`0`
  live children) and `PacketPortLedger` extents (`0` active extents) clean up
  deterministically, and frontend/core method bindings restore cleanly.
- `G8`: Entire campaign finishes within `600 s` wall time and `16 GiB` RSS.

### Exact closed-form oracles (`E1`-`E6`)

- `E1` (compatibility baseline): `2P2D` Granite `TP=8` (`2` simultaneous
  `8`-token requests, `4` decode tokens, `100 us` handoff) yields
  `prefill = 95,424,000 ps`, `decode = 77,952,000 ps`, `TTFT = 273,376,000 ps`,
  `TPOT = 77,952,000 ps`, and makespan `507,232,000 ps` at `0 ps` residual.
- `E2` (in-flight decode cancellation and zero early cache release): On `1P1D`
  Granite `TP=8` (`max_num_seqs = 1`, `num_gpu_blocks_override = 2` on decode,
  `100 us` handoff, `r0` and `r1` admitted at `t = 0` with `8` prompt and `4`
  target decode tokens), cancelling `r0` at `220,000,000 ps` inside Decode Step
  0 `[195,424,000, 273,376,000)` holds block `1` at `ref_cnt == 1` until
  `273,376,000 ps` (`early_cache_releases = 0`), emits `0` decode tokens for
  `r0`, admits `r1` on decode at exact `290,848,000 ps`, and reduces `r1` `TTFT`
  (`585,184,000 -> 368,800,000 ps`) and session makespan
  (`819,040,000 -> 602,656,000 ps`) by exact `216,384,000 ps`.
- `E3` (same-time due race, duplicate cancellation, and late cancellation
  exact-once): Three repeated cancellations on `r0` (`220,000,000`,
  `250,000,000`, `300,000,000 ps`) produce `1` terminal resolution at
  `273,376,000 ps` and `2` ignored duplicates; same-time race at
  `now_ps == 273,376,000` before `complete_due()` yields
  `completed_at_due_race` (`1` token, `0` duplicate completions) for a
  `1`-token request and `cancelled_after_due_step_race` (`1` token, `1` decode
  step executed, cache released at `273,376,000 ps`) for a `4`-token request;
  late cancellation at `600,000,000 ps > 507,232,000 ps` yields
  `late_after_completion` with `0` state mutations.
- `E4` (co-batched `max_num_seqs = 2` selective cancellation): On `1P1D` Granite
  `TP=8` (`max_num_seqs = 2`, `r0` and `r1` co-batched into `114,936,000 ps`
  prefill, `100,000,000 ps` handoff, and `80,664,000 ps` Decode Step 0
  `[214,936,000, 295,600,000)`), cancelling `r0` at `250,000,000 ps` preserves
  `r1` `TTFT = 295,600,000 ps`, emits `0` tokens for `r0`, frees `r0`'s block at
  `295,600,000 ps`, drops `r1`'s remaining `3` decode steps from `80,664,000` to
  `77,952,000 ps` (`TPOT = 77,952,000 ps`), and reduces makespan from
  `537,592,000` to `529,456,000 ps` (exact `8,136,000 ps` reduction).
- `E5` (deferred `reset_prefix_cache` at due boundary): After `r0` (`16` tokens)
  populates `1` prefix-cached block at `114,936,000 ps` and `r1` (`16` distinct
  tokens) enters Step 1 `[114,936,000, 229,872,000)`, calling
  `reset_prefix_cache()` at `150,000,000 ps` causes `0` early cache releases,
  resolves `True` at exact `229,872,000 ps`, and forces subsequent matching
  `16`-token `r2` to compute all `16` tokens (`114,936,000 ps`).
- `E6` (pending failure abort and fresh-session recovery): Aborting a pending
  step on an injected fault at `40,000,000 ps` inside `[0, 95,424,000)` records
  `1` terminal failure record, leaves `0` live child PIDs and `0` active
  `PacketPortLedger` extents, restores native bindings cleanly, rejects any
  retry on the mutated scheduler instance, and allows a fresh session in the
  same process to reproduce `E1` (`273,376,000` and `507,232,000 ps`) at `0 ps`
  residual.

### Prospective behavioral families (`12` instances)

- `B1` (`4` instances, cancellation timing x target decode length sweep on
  `1P1D` queued `TTFT` and makespan): Sweeping `r0` cancellation across
  in-flight Decode Steps `{0, 1, 2, uncancelled}` and `r0_max_tokens in {4, 6}`:
  - `B1.1` (`r0_max_tokens = 4`): Earlier cancellation strictly reduces queued
    `r1` `TTFT` and makespan (`T(step0) < T(step1) < T(step2) < T(uncancelled)`).
  - `B1.2` (`r0_max_tokens = 6`): Earlier cancellation strictly reduces queued
    `r1` `TTFT` and makespan (`T(step0) < T(step1) < T(step2) < T(uncancelled)`).
  - `B1.3`: Mid-Step-0 cancellation saves strictly larger queued `r1` `TTFT` at
    `r0_max_tokens = 6` than at `r0_max_tokens = 4`.
  - `B1.4`: Two distinct cancellation timestamps strictly inside the same
    in-flight Decode Step 0 (`205,000,000` vs `260,000,000 ps`) produce
    identical physical step retirement and `BlockPool` release timestamp
    `273,376,000 ps`.
- `B2` (`3` instances, in-flight packetized KV handoff + producer retention
  cancellation across link rate `{200G, 400G}` and prompt length `{8, 16}`):
  - `B2.1`: Cancelling `r0` during `(C_p, C_join)` under
    `retain_producer_kv_blocks=True` retains producer block `1` until `C_join`
    (`0` early DMA buffer release), suppresses `r0` decode execution (`0` decode
    steps), and admits waiting `r1` to prefill at `C_join`.
  - `B2.2`: `200G` in-flight handoff cancellation holds the retained producer
    block strictly longer (`C_join(200G) > C_join(400G)`) than `400G`.
  - `B2.3`: `16`-token in-flight handoff cancellation holds the retained
    producer block strictly longer than `8`-token cancellation while eliminating
    `r0` decode service for queued `r1`.
- `B3` (`3` instances, multi-sequence batch width `{2, 4}` selective
  cancellation and deferred prefix-cache reset sweep):
  - `B3.1`: Under `max_num_seqs = 4` (`4` co-batched requests `r0..r3`),
    cancelling `3` requests mid-Decode-Step-0 lowers the surviving request's
    subsequent decode step duration strictly below cancelling `2` requests,
    which is strictly below cancelling `0` requests
    (`77,952,000 < 80,664,000 < 85,392,000 ps`).
  - `B3.2`: Deferred `reset_prefix_cache()` staged mid-step increases subsequent
    matching-prompt prefill scheduled tokens and step latency relative to the
    unreset prefix-hit control (`T_reset > T_prefix_hit`).
  - `B3.3`: Deferred `reset_prefix_cache(reset_running_requests=True)` staged
    during an in-flight multi-step request preempts cleanly at `t_due` (never
    before `t_due`) and increases total request completion time via recompute
    prefill (`T_reset_running > T_no_reset`) with `0` leaked blocks.
- `B4` (`2` instances, shared collective fabric dynamic cancellation and
  post-failure recovery):
  - `B4.1`: On `SharedCollectiveFabricRuntime` (`htsim_rnic --flow-session`,
    `load = 2` co-resident `TP=4` engines `e0, e1`), cancelling `e1`'s request
    during Step 0 strictly reduces `e0`'s Step 1 (`TPOT`) relative to
    unaborted `2`-engine contention (`TPOT_e1_cancelled < TPOT_contended`).
  - `B4.2`: After an injected mid-step dynamic failure aborts and tears down a
    shared `FlowSession` runtime cleanly (`0` leaked children), a fresh
    replacement shared-fabric session reproduces isolated and contended
    latencies to `0 ps`.

### Refusal and corruption controls (`R1`-`R10`)

All ten controls (`R1`-`R10` in `expectations.json`) must fail closed without
leaking native child processes or corrupting published `StepResult` /
`RequestMetric` ledgers.
