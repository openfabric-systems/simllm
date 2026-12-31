# Shared-prefix prompts, MMPP bursty arrivals, and server-mode ingress coordination expectations

This expectations-only contract precedes implementation and execution of
`WORK-1`, `WORK-2`, and `WORK-4` (`examples/workload_prefix_mmpp_ingress_v1`).
Its source base is `9cfb9d9ee8fb208c4b6685d0f16cc9034bfcd290`, and
`calibration_claim` is `false`.

## Physical model and preservation boundary

1. **`WORK-1` (`SharedPrefixPrompts` system-prompt pools and multi-turn
   sessions):**
   - Implements `PromptBuilder` emitting deterministic integer token-ID tuples
     in `[first_token_id, vocab_size)` with zero RNG version drift.
   - When `system_prefix_tokens == 0` and `turns_per_session == 1`
     (`turn_history_tokens == 0`), `SharedPrefixPrompts` delegates to the exact
     `HashedTokenPrompts` key schedule, preserving unshared synthetic prompts
     byte for byte.
   - With `num_system_prompts >= 1`, `system_prefix_tokens > 0`,
     `turns_per_session >= 1`, and `turn_history_tokens >= 0`, session
     `s = ordinal // turns_per_session` selects pool
     `p = s % num_system_prompts` (or hashed pool assignment), prepends the
     `system_prefix_tokens`-token pool prefix `P(p)`, appends cumulative
     session turn blocks `H(s, 0) .. H(s, t)` across turn `t = ordinal % turns_per_session`,
     and fills any remaining tokens with request-private suffix tokens. Prompts
     shorter than their required shared prefix fail closed.
2. **`WORK-2` (`MmppArrivals` two-state Markov-modulated Poisson process):**
   - Models a continuous-time two-state Markov chain `(low_rate_rps, high_rate_rps, low_to_high_rate_hz, high_to_low_rate_hz)`
     with exact jump-and-hold exponential holding times, declaring
     `precision_workload_level = WorkloadLevel.POISSON_ARRIVALS`.
   - Stationary rate is
     `lambda_eff = (q_HL * lambda_L + q_LH * lambda_H) / (q_LH + q_HL)` and
     asymptotic count index of dispersion (Fano factor) is
     `I(inf) = 1 + 2 * (lambda_H - lambda_L)^2 * q_LH * q_HL / ((q_LH + q_HL)^3 * lambda_eff)`,
     reducing to `I(inf) = 1.0` when `lambda_L == lambda_H`.
3. **`WORK-4` (`ServerIngressCoordinator` virtual-time server ingress without
   wall-clock sleeps):**
   - Maps external request arrivals onto simulated virtual time without calling
     `time.sleep` or using wall-clock delays as model time.
   - Explicit identity modes `ServerIngressMode.UNGATED_SERVER` and
     `ServerIngressMode.IN_PROCESS_GATE` preserve `ALL_AT_ONCE` and
     `ARRIVAL_GATED` baselines byte for byte (`coordinator_queue_ps = 0`).
   - `ServerIngressMode.SIMULATED_SERVER` models deterministic ingress
     deserialization (`per_request_ingress_service_ps`) and dispatch cadence
     alignment (`dispatch_quantum_ps`) on `VirtualClock` before framework
     `add_request`, keeping the framework scheduler as sole batching authority
     and separating `coordinator_queue_ps = scheduler_entered_at_ps - arrived_at_ps`
     from `framework_scheduler_queue_ps = first_scheduled_at_ps - scheduler_entered_at_ps`
     at `0 ps` conservation residual.

## Evidence classes

Fatal guards (`6`), exact closed-form oracles (`5`), prospective behavioral
instances (`9` across `3` families), and refusal/corruption controls (`8`) are
reported in strictly separate denominators.

### Fatal guards (`G1`-`G6`)

- `G1`: Pure pre-registration commit is an ancestor of `HEAD`, touched only
  `examples/workload_prefix_mmpp_ingress_v1/{.gitattributes,expectations.json,expectations.md}`,
  and matches disk SHA-256 digests.
- `G2`: Tracked baseline study digests match `input_dependencies_sha256`, and
  `SharedPrefixPrompts` zero-prefix, `UNGATED_SERVER`, and `IN_PROCESS_GATE`
  identity paths match their baselines byte for byte.
- `G3`: Live `vLLM 0.27.1` runs execute stock `LLM` (`SimWorker`) for both
  `enable_prefix_caching=True` block reuse (`WORK-1`) and `SIMULATED_SERVER`
  scheduler queueing (`WORK-4`) without harness batching.
- `G4`: Intercepting `time.sleep` across all `ServerIngressCoordinator` runs
  observes `0` wall-clock sleep calls while simulated virtual ingress delays
  span multiple microseconds to milliseconds.
- `G5`: Every completed first-token request conserves
  `coordinator_queue_ps + framework_scheduler_queue_ps + service_ps == ttft_ps`
  at `0 ps` residual.
- `G6`: Every refused parameter, callback exception, or premature clock advance
  leaves `VirtualClock` and `RequestBookkeeper` unmutated.

### Exact closed-form oracles (`E1`-`E5`)

- `E1`: Zero-prefix `SharedPrefixPrompts` matches `HashedTokenPrompts` byte for
  byte across `16` realized `GenerationRequest` rows.
- `E2`: On live `vLLM 0.27.1` (`enable_prefix_caching=True`, `block_size=16`),
  a 2-pool `32`-token system prefix plus 3-turn `16`-token turn growth schedules
  exact `(48, 16, 16, 48, 16)` new prefill tokens across
  `(s0_t0, s0_t1, s0_t2, s1_t0, s2_t0)`.
- `E3`: `MmppArrivals(20.0, 180.0, 2.0, 6.0)` has exact closed-form
  `stationary_mean_rate_rps = 60.0` and `asymptotic_idc = 21.0`, while
  homogeneous `MmppArrivals(60.0, 60.0, 2.0, 6.0)` has exact `60.0` and `1.0`.
- `E4`: `ServerIngressCoordinator` in `UNGATED_SERVER` and `IN_PROCESS_GATE`
  modes matches `RequestAdmissionGate` `ALL_AT_ONCE` and live-`vLLM`
  `ARRIVAL_GATED` byte for byte.
- `E5`: Live `vLLM 0.27.1` (`max_num_seqs = 2`, `1,000,000 ps` per step) under
  `SIMULATED_SERVER` (`per_request_ingress_service_ps = 150,000`,
  `dispatch_quantum_ps = 500,000`) splits equal `2,500,000 ps` `TTFT` on `r2`
  and `r3` into `(coordinator=500,000, scheduler=1,000,000)` on `r2` versus
  `(coordinator=1,500,000, scheduler=0)` on `r3` with `0` `time.sleep` calls.

### Prospective behavioral families (`9` instances)

- `B1` (`3` instances): Increasing `num_system_prompts` `{1, 2, 4, 8}` on live
  `vLLM` (`enable_prefix_caching=True`) monotonically increases total uncached
  prefill tokens and sum `TTFT` (`B1.1`); multi-turn sessions (`turns = 4`)
  monotonically increase cached prefix hit ratio across turn index `0 -> 3`
  (`B1.2`); and sweeping `system_prefix_tokens` `{0, 16, 32, 48}` monotonically
  reduces follower uncached prefill tokens on live `vLLM` (`B1.3`).
- `B2` (`3` instances): Large-sample `MmppArrivals` (`N = 20,000`) empirical
  mean rate and count dispersion track `stationary_mean_rate_rps = 60.0` (within
  `5%`) and strictly increase empirical window IDC across burst contrast ratios
  `{1:1, 3:1, 9:1}` at fixed `60.0 req/s` (`B2.1`); driving fixed-mean
  `60.0 req/s` arrivals into a deterministic `12,000,000,000 ps` (`83.3 req/s`
  capacity) server strictly increases mean and p95 queue wait across
  `{1:1, 3:1, 9:1}` (`B2.2`); and halving MMPP modulation frequencies
  `(q_LH, q_HL)` at fixed stationary share and rates lengthens burst persistence
  and strictly increases queue wait (`B2.3`).
- `B3` (`3` instances): Sweeping `per_request_ingress_service_ps`
  `{0, 100_000, 300_000} ps` strictly increases `coordinator_queue_ps` on a
  burst while wall-clock runtime stays under `5 s` with `0` sleeps (`B3.1`);
  sweeping `dispatch_quantum_ps` `{0, 250_000, 1_000_000} ps` monotonically
  increases quantum alignment wait in `coordinator_queue_ps` separately from
  `framework_scheduler_queue_ps` (`B3.2`); and composing `ServerIngressCoordinator`
  with `ServerAdmissionPolicy(max_in_flight_requests=2)` on live `vLLM`
  (`max_num_seqs = 1`) separates ingress serialization, policy deferral, and
  `vLLM` scheduler waiting with `0 ps` `TTFT` residual (`B3.3`).

### Refusal and corruption controls (`R1`-`R8`)

All eight controls (`R1`-`R8` in `expectations.json`) fail closed without
mutating `VirtualClock` or `RequestBookkeeper`.
