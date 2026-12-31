# simllm.workload

Request generation as a queueing model: when requests arrive and what they
look like. Prefix-hit probability, cache-miss re-prefill traffic and vRAM
pressure must be emergent from the workload, never assumed, so prompts are
synthetic token-ID sequences with controllable shared-prefix structure.

## Interface

- `PoissonArrivals(rate_rps, seed)`: open-loop Poisson arrivals, reproducible
  by seed; `times(n)` or infinite iteration.
- `MmppArrivals(low_rate_rps, high_rate_rps, low_to_high_hz, high_to_low_hz, seed, initial_state)`
  (WORK-2): two-state continuous-time Markov-modulated Poisson arrival process
  (`simllm-mmpp-arrivals-v1`) simulated via exact competing exponential clocks
  with closed-form `stationary_mean_rate_rps` and `asymptotic_idc`, declaring
  `precision_workload_level = WorkloadLevel.POISSON_ARRIVALS`.
- `TraceArrivals(path)`: replay absolute arrival times from a file.
- `FixedLengths` / `LogNormalLengths(mean, sigma, seed)` / `TraceLengths`:
  request length samplers (token or byte counts), reproducible by seed.
- `RequestAdmissionGate(clock, bookkeeper, mode, policy)`: expose framework requests
  in bookkeeping order. `ARRIVAL_GATED` withholds the next request until its
  creation timestamp is eligible on the shared virtual clock, and an optional
  `ServerAdmissionPolicy` (CORE-32) evaluates post-arrival rejections, integer
  picosecond request/token rate buckets, concurrency caps and policy deferral
  while keeping `ServerAdmissionPolicy.disabled()` byte-identical to `policy=None`;
  `ALL_AT_ONCE` is the default identity mode and exposes every request without
  advancing time or mutating bookkeeping. The supplied framework callback
  remains the only handoff into `add_request`.
- `ServerIngressCoordinator(clock, bookkeeper, mode, max_inflight_injections)`
  + `ServerIngressMode` + `IngressQueueBreakdown` (WORK-4): server-mode ingress
  coordinator (`simllm-server-ingress-coordinator-v1`) mapping external request
  arrivals onto the shared virtual clock without wall-clock `time.sleep`,
  retaining `UNGATED_SERVER` and `IN_PROCESS_GATE` as byte-identical delegation
  modes to `RequestAdmissionGate`, preserving framework scheduler authority, and
  partitioning pre-first-token wait into `coordinator_queue_ps` and
  `framework_scheduler_queue_ps` (`0 ps` conservation residual).
- `realize_generation_requests(...)`: freeze caller IDs, arrival providers,
  prompt/output length providers, and a prompt builder into immutable
  `GenerationRequest` rows. Arrival seconds use decimal round-half-up to
  integer picoseconds; ties retain caller order and the first Poisson arrival
  is not shifted.
- `HashedTokenPrompts(vocab_size, seed, first_token_id)`: deterministic private
  synthetic prompts for length/load studies without shared prefixes.
- `SharedPrefixPrompts(vocab_size, seed, first_token_id, system_pool_size, system_prefix_tokens, session_count, turn_history_tokens)`
  (WORK-1): deterministic shared-prefix prompt builder
  (`simllm-shared-prefix-prompts-v1`) composing system-prompt pools and
  cumulative multi-turn session token-ID histories while delegating byte for
  byte to `HashedTokenPrompts` when both prefix axes are disabled.
- `reduce_transport_observations(requests, observations)`: validate one
  streamed-token observation per request and report client-observed TTFT,
  exact TPOT, and submission lateness. These `ObservedRequestTiming` rows are
  external evidence and never replace core `RequestMetric` values.

## Status

Arrival processes, bursty MMPP arrivals, length distributions, shared-prefix
prompt builders, and virtual-time server ingress coordination are all
implemented and tested (lengths landed with M1). WORK-3 is complete: the opt-in
in-process gate consumes framework-request creation timestamps while leaving
batching to the framework (`8/8` genuine-risk arrival and offered-load
instances, byte-identical `ALL_AT_ONCE`; see
[the WORK-3 results](../../examples/arrival_admission_v1/RESULTS.md)). WORK-1,
WORK-2, and WORK-4 are complete: `SharedPrefixPrompts`, `MmppArrivals`, and
`ServerIngressCoordinator` passed all `6/6` fatal guards (`0` `time.sleep`
calls, `0 ps` ingress queue conservation), `5/5` exact oracles (`0` token/ps
residual including exact live `vLLM 0.27.1` `BlockPool` multi-turn prefix-cache
hits and `21.0` closed-form MMPP IDC), `9/9` prospective behavioral instances,
and `8/8` refusal controls; see
[the WORK-1, WORK-2, and WORK-4 results](../../examples/workload_prefix_mmpp_ingress_v1/RESULTS.md).

The deterministic generation-request seam is also implemented and tested
without a framework dependency. The SGLang client maps it to native streaming
payloads and preserves the distinction between logical arrival, actual client
submission, and token visibility. The frozen study is void because its short
length-trace guard contradicted the established `TraceLengths` cycling
contract; its matching workload and timing rows remain diagnostic only. See
[the SGLang MoE workload results](../../examples/sglang_moe_workload_v1/RESULTS.md).

## Open tasks

None currently.
