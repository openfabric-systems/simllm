# Independent native engine pending-step cancellation, reset, and failure recovery results

## Provenance and run verdict

- **Task:** `CORE-69`
- **Authority:** `simllm-independent-engine-cancellation-v1` (`EngineCancellationAuthority`, opted into via `IndependentCompositionPolicy(allow_pending_cancellation=True)`)
- **Pre-registration expectations-only freeze commit:** `8bafa2d819bf1d20346504af9ba51c29fe4d0925` (`expectations.json` SHA-256 `55fba7dd850db59937a603772fc1c2443217c04e8c9818414730b574bc5f173a`, `expectations.md` SHA-256 `b5721b162a686c592a9e4a2f695e44a011c08a2e690dd9941df46c08fc6c6f69`)
- **Scored implementation commit (`run6`):** `2a157dc169954b887c83bf3c5dc60dc3df304690`
- **Native runtime environment:** in-process `vLLM 0.27.1` (`InprocClient`, Granite `ibm-granite/granite-3.0-1b-a400m-instruct` revision `ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445`, `config.json` SHA-256 `ca4bb3a5c1bdef988ab413e0d731640446da65316e4ed16de3666cd96ecc3a0b`, `CUDA` uninitialized) paired with compiled `htsim_rnic --flow-session` at pinned `third_party/htsim` commit `6efec16c54595e8905d37eb45ed9fc9fd7650be2` (effective hardware SHA-256 `252f6a502fe8f0ced3b8848a924a03f27a53acaa9123eea4b692ef7e71c668ae`)
- **Calibration claim:** `false`
- **Run verdict (`run6`):** **`PASS`** (`325.336 s <= 600 s` wall time, `1,593,368,576 B <= 16 GiB` peak RSS, `0` leaked child processes)

## Execution disclosure (`run1` through `run6`)

All intermediate attempts were preserved under external run directories without modifying `expectations.json` or `expectations.md`:

1. **`run1` (`83eec444`, pre-scoring harness abort):** `_prompt_tokens(16, offset=16)` requested `32` tokens from the frozen `22`-token Granite prompt trace (`IndexError`). Fixed in `bbd20359` by deriving `p16_alt` deterministically from `p16`.
2. **`run2` (`bbd20359`, pre-scoring harness abort):** `vLLM 0.27.1` refused `max_model_len = 64` when `num_gpu_blocks_override = 2` (`1` usable `16`-token block `< 64`). Fixed in `5dbfe2ba` by matching `max_model_len = 32` (`num_gpu_blocks_override = 3`, `1` null block + `2` usable `16`-token blocks) on tight two-request capacity cells.
3. **`run3` (`5dbfe2ba`, interrupted pre-scoring timeout):** Exceeded the `600 s` wall-time budget because `DynamicDeferredStep` stepped through `~450` local causal-level artifacts per step (`~1,800` `EngineStepRuntime._check_live` `value_snapshot` walks per step) even on engine-local `rnic-nn-fluid` where `shared_fabric`, `shared_peer`, and `shared_registration` were all `None`. Fixed in `0afd2a4d` by fast-forwarding purely engine-local `DynamicDeferredStep` artifact chains to their single local step timer while keeping shared-authority stepping unchanged.
4. **`run4` (`0afd2a4d`, pre-scoring `R10` harness abort at `431 s`):** `R10` attempted `req_obj.output_token_ids.append(999)` on `vLLM 0.27.1`'s immutable `ConstantList` (`TypeError`). Fixed in `55520079` to mutate `req_obj.num_computed_tokens += 1` outside `EngineCancellationAuthority`.
5. **`run5` (`55520079`, scored `FAIL` at `10/12` behavioral instances in `454.16 s`, with `8/8` fatal guards, `6/6` exact oracles, and `10/10` refusal controls passing):** Exposed two harness fixture specifications in `run_study.py`:
   - `B3.2` reused `E5`'s single-block `16`-token prompt (`len == block_size == 16`), for which `vLLM` v1 prefix caching never caches the final prompt token (`max_cache_hit_length = 15 < 16`, yielding `0` cached blocks even without reset).
   - `B4.1` submitted `("e0", "e1")` with identical single-MTU decode rhythms, so `htsim_rnic` FIFO queueing placed `e0` ahead of `e1` and phase-shifted `e1` by exact `83,200 ps` (`1` packet serialization) without colliding on `e0`'s Step 1.
6. **`run6` (`2a157dc1`, scored `PASS` in `325.336 s`):** Kept `E5` untouched on its frozen `16`-token oracle, evaluated `B3.2` on a two-block `32`-token matching prompt (`1` full cached `16`-token prefix block + `16` suffix tokens), and evaluated `B4` on a two-layer `100 Gbit/s` shared-fabric pair where `e1` (`32`-token chunked prefill at `max_num_batched_tokens = 16`, submitted ahead of `e0`) contends with `e0`'s Step 1 unless cancelled during Step 0.

## Evidence summary (strictly separate denominators)

| Evidence class | Passed | Total | Outcome |
|---|---:|---:|---|
| Fatal guards (`G1`-`G8`) | 8 | 8 | Held (`0` early `BlockPool` releases, `0` leaked blocks, `0` premature publications across `291` pre-due checks, `0` duplicate completions or metrics, `0` leaked child PIDs) |
| Exact closed-form oracles (`E1`-`E6`) | 6 | 6 | Exact at `0 ps` and `0` token/count residual |
| Prospective behavioral instances (`B1`-`B4`) | 12 | 12 | `12/12` across `4` families |
| Refusal and corruption controls (`R1`-`R10`) | 10 | 10 | All `10` fail closed without state corruption or child leaks |

## Exact closed-form oracle verification (`6/6`)

- **`E1` (compatibility baseline):** `2P2D` Granite `TP=8` (`8` prompt, `4` decode tokens, `100 us` handoff) matched `prefill = 95,424,000 ps`, `decode = 77,952,000 ps`, `TTFT = 273,376,000 ps`, `TPOT = 77,952,000 ps`, and makespan `507,232,000 ps` across serialized, default independent, and `allow_pending_cancellation=True` sessions at `0 ps` residual.
- **`E2` (in-flight decode cancellation without early cache release):** Cancelling `r0` at `220,000,000 ps` inside Decode Step 0 `[195,424,000, 273,376,000)` preserved `r0`'s `BlockPool` reservation until `273,376,000 ps` (`early_cache_releases = 0`), emitted `0` decode tokens for `r0`, admitted `r1` to decode at `290,848,000 ps`, and reduced `r1` `TTFT` (`585,184,000 -> 368,800,000 ps`) and session makespan (`819,040,000 -> 602,656,000 ps`) by exact `216,384,000 ps`.
- **`E3` (due race, duplicate cancellation, and late cancellation exact-once):** Three duplicate cancellations (`220, 250, 300 ms`) produced `1` terminal resolution at `273,376,000 ps` and `2` ignored duplicates; same-time race at `273,376,000 ps` before `complete_due()` yielded `completed_at_due_race` (`1` token, `0` duplicates) for a `1`-token request and `cancelled_after_due_step_race` (`1` token, `1` decode step, cache released at `273,376,000 ps`) for a `4`-token request; late cancellation at `600,000,000 ps` resolved as `late_after_completion` with `0` state mutations.
- **`E4` (co-batched `max_num_seqs = 2` selective cancellation):** Cancelling `r0` at `250,000,000 ps` inside co-batched Decode Step 0 `[214,936,000, 295,600,000)` preserved `r1` `TTFT = 295,600,000 ps`, emitted `0` decode tokens for `r0`, freed `r0`'s block at `295,600,000 ps`, lowered `r1`'s remaining three decode steps from `80,664,000` to `77,952,000 ps`, and cut makespan from `537,592,000` to `529,456,000 ps` (`-8,136,000 ps`).
- **`E5` (deferred `reset_prefix_cache` at due boundary):** Calling `reset_prefix_cache()` at `150,000,000 ps` during Step 1 `[114,936,000, 229,872,000)` caused `0` early cache releases, resolved `True` at exact `229,872,000 ps`, and scheduled all `16` tokens (`114,936,000 ps`) on subsequent `r2`.
- **`E6` (pending failure abort and fresh-session recovery):** Aborting a `2P2D` `SharedKvHandoffRuntime` + `SharedPeerPacketRuntime` session on an injected fault at `40,000,000 ps` recorded `1` terminal failure record, left `0` live child PIDs and `0` active `PacketPortLedger` extents, restored method bindings cleanly, refused retry on the mutated scheduler, and reproduced `E1` (`273,376,000` and `507,232,000 ps`) in a fresh session at `0 ps` drift.

## Prospective behavioral verification (`12/12`)

- **`B1` (`4/4`):** Sweeping `r0` cancellation across Decode Steps `{0, 1, 2, uncancelled}` strictly ordered queued `r1` `TTFT` and makespan at both `max_tokens = 4` (`368,800,000 < 429,280,000 < 507,232,000 < 585,184,000 ps`) and `max_tokens = 6` (`368,800,000 < 429,280,000 < 507,232,000 < 741,136,000 ps`), saved strictly more queued `TTFT` for `6` tokens (`372,336,000 ps`) than `4` tokens (`216,384,000 ps`), and converged `205 ms` and `260 ms` intra-step cancellations to identical due retirement `273,376,000 ps`.
- **`B2` (`3/3`):** Cancelling `r0` during packetized KV handoff `(C_p, C_join)` under `retain_producer_kv_blocks=True` retained producer DMA blocks until `C_join` (`118,505,600 ps` at `8` tok `400G`, `119,587,200 ps` at `8` tok `200G`, `141,096,000 ps` at `16` tok `200G`), suppressed `r0` decode execution (`0` decode steps), and cut `16`-token `200G` makespan from `530,976,000` to `438,144,000 ps`.
- **`B3` (`3/3`):** Under `max_num_seqs = 4`, cancelling `{3, 2, 0}` co-batched requests mid-Decode-Step-0 ordered Step 1 decode latency `(77,952,000 < 80,664,000 < 85,392,000) ps`; mid-step `reset_prefix_cache()` increased `32`-token matching prefill work from `16` tokens (`114,936,000 ps`) to `32` tokens (`153,912,000 ps`); mid-step `reset_prefix_cache(reset_running_requests=True)` preempted cleanly at `t_due` (`0` early releases) and raised completion time from `348,864,000` to `390,528,000 ps` via recompute prefill.
- **`B4` (`2/2`):** On `SharedCollectiveFabricRuntime` (`htsim_rnic --flow-session`, `100 Gbit/s`, `TP=4`), cancelling `e1`'s `32`-token chunked prefill during Step 0 preserved Step 0 contention (`e0` `TTFT = 101,028,200 ps`) while eliminating `e1`'s Step 1 contention and lowering `e0` `TPOT` from `80,744,040` to `80,456,320 ps` (makespan `195,195,320 -> 181,484,520 ps`); post-fault teardown left `0` live child PIDs and fresh replacement sessions reproduced isolated (`86,726,400` / `79,845,120 ps`) and contended (`101,028,200` / `80,744,040 ps`) latencies to `0 ps`.

## Refusal and corruption controls (`10/10`)

All ten controls (`R1`-`R10`) failed closed: default `composition=None` (`R1`), `allow_pending_cancellation=False` (`R2`), and un-aborted pending `close` or `shutdown` (`R3`) preserved explicit `(CORE-69)` rejections; post-fault scheduler retry (`R4`) and unrecovered runtime `advance_to` or `complete_due` (`R5`) refused fail-closed; unknown or blank request cancellation (`R6`) and pending `sleep()` (`R7`) rejected without cache mutation; duplicate failure aborts remained idempotent (`R8`); foreign-engine or foreign-clock registrations rejected (`R9`); and unauthorized external scheduler tampering (`num_computed_tokens`) poisoned pending retirement (`R10`).
