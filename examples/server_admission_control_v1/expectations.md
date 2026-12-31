# Server and framework admission control after arrival eligibility expectations

This expectations-only contract precedes implementation and execution of
`CORE-32` (`examples/server_admission_control_v1`). Its source base is
`9cfb9d9ee8fb208c4b6685d0f16cc9034bfcd290`, and `calibration_claim` is `false`.

## Physical model and preservation boundary

1. **Three-stage pre-service queue separation without duplicating the framework
   scheduler (`CORE-32`):**
   - Each bookkeeping-backed request `r` has exact creation timestamp
     `arrived_at_ps` (`CreatedObjectKind.FRAMEWORK_REQUEST`).
   - **Disabled policy identity:** When `policy` is `None` or
     `ServerAdmissionPolicy.disabled()`, `RequestAdmissionGate` preserves both
     `AdmissionMode.ALL_AT_ONCE` and `AdmissionMode.ARRIVAL_GATED` byte for
     byte (`0` `ProcessingStage.ADMISSION_CONTROL` facts, identical
     `ProcessingStage.SCHEDULER` entry facts, identical `StepRecord` stream,
     and `policy_queue_ps = 0` on every request).
   - **Active post-arrival admission control:** When `mode` is
     `AdmissionMode.ARRIVAL_GATED` and `policy` is active:
     1. **Arrival gating (`arrival_gate_hold_ps`):** Requests with
        `arrived_at_ps > clock.now_ps` remain outside the server admission
        controller. Upon intake at `policy_entered_at_ps = clock.now_ps >= arrived_at_ps`,
        `arrival_gate_hold_ps = policy_entered_at_ps - arrived_at_ps`, and
        `RequestAdmissionGate` appends
        `StageRecord(ProcessingStage.ADMISSION_CONTROL, StagePhase.ENTERED, policy_entered_at_ps, ...)`.
     2. **Admission rejection, rate limiting, concurrency caps, and policy
        deferral (`policy_queue_ps`):** After intake, the policy evaluates
        immediate rejection (`max_prompt_tokens`, `reject_predicate`, and
        `max_deferred_requests` tail-drop when an arrival cannot be admitted
        immediately), policy-wait timeout (`max_policy_wait_ps`), exact integer
        picosecond token-bucket rate limits (`RequestRateLimit` and
        `TokenRateLimit`), in-flight server concurrency caps
        (`max_in_flight_requests`, released on `complete_requests`), and
        explicit deferral or priority ordering (`min_deferral_ps`,
        `defer_until_fn`, `priority_key`).
        - Admitted requests invoke `add_request` at `scheduler_entered_at_ps`
          and append `StageRecord(ProcessingStage.ADMISSION_CONTROL, StagePhase.COMPLETED, scheduler_entered_at_ps, ...)`
          followed by `StageRecord(ProcessingStage.SCHEDULER, StagePhase.ENTERED, scheduler_entered_at_ps, ...)`,
          giving `policy_queue_ps = scheduler_entered_at_ps - policy_entered_at_ps`.
        - Rejected requests never invoke `add_request`, never emit
          `ProcessingStage.SCHEDULER`, consume `0` concurrency slots and `0`
          rate-bucket tokens, and append
          `StageRecord(ProcessingStage.ADMISSION_CONTROL, StagePhase.REJECTED, rejected_at_ps, ...)`,
          giving `policy_queue_ps = rejected_at_ps - policy_entered_at_ps`.
     3. **Framework scheduler queue (`scheduler_queue_ps`):** Once admitted via
        `add_request`, the real framework scheduler (such as live `vLLM`
        `LLMEngine`) remains the sole batching authority. Wait inside the
        framework waiting queue before first step release
        (`initial_scheduler_queue_ps = first_scheduled_at_ps - scheduler_entered_at_ps`)
        plus any inter-step preemption gaps (`preemption_scheduler_queue_ps`)
        gives `scheduler_queue_ps`, satisfying exact conservation
        `arrival_gate_hold_ps + policy_queue_ps + scheduler_queue_ps + device_critical_queue_ps == metric.attribution.queue_ps`
        for every completed first-token `RequestMetric`.

## Evidence classes

Fatal guards (`6`), exact closed-form oracles (`5`), prospective behavioral
instances (`12` across `4` families), and refusal/corruption controls (`8`) are
reported in strictly separate denominators.

### Fatal guards (`G1`-`G6`)

- `G1`: Pure pre-registration commit is an ancestor of `HEAD`, touched only
  `examples/server_admission_control_v1/{.gitattributes,expectations.json,expectations.md}`,
  and matches disk SHA-256 digests.
- `G2`: Tracked baseline study and fixture digests match
  `input_dependencies_sha256`, and `ServerAdmissionPolicy.disabled()` matches
  `policy=None` byte for byte across `ALL_AT_ONCE` and `ARRIVAL_GATED`.
- `G3`: Live `vLLM 0.27.1` cells execute stock `LLM` (`SimWorker`,
  `max_num_seqs = 2`) with zero harness batch selection; admitted requests call
  `add_request` once and rejected requests call `add_request` zero times.
- `G4`: Every completed first-token `RequestMetric` conserves
  `arrival_gate_hold_ps + policy_queue_ps + scheduler_queue_ps + device_critical_queue_ps == metric.attribution.queue_ps`
  and `queue_ps + service_ps == ttft_ps` at `0 ps` residual.
- `G5`: Rejected requests leak `0` concurrency slots, `0` rate-limiter tokens,
  and `0` `SCHEDULER` facts, and round-trip cleanly through `bookkeeping_io`.
- `G6`: Every refused configuration, callback failure, or completion error
  leaves clock, ledger, token buckets, and in-flight slots unmutated.

### Exact closed-form oracles (`E1`-`E5`)

- `E1`: Disabled policy on live `vLLM` (`max_num_seqs = 2`, `1,000,000 ps` per
  step, `offset = 750,000 ps`, `{r0, r1, r2, r3}`) matches `policy=None` byte
  for byte with `policy_queue_ps = 0` on all 4 requests.
- `E2`: Live `vLLM` (`max_num_seqs = 2`) with `max_in_flight_requests = 3` at
  `offset = 750,000 ps` produces simultaneously distinct non-zero components on
  `r3`: `arrival_gate_hold_ps = 250,000 ps`, `policy_queue_ps = 1,000,000 ps`,
  and `scheduler_queue_ps = 1,000,000 ps` (`ttft_ps = 3,250,000 ps`), while
  `r2` incurs `policy_queue_ps = 0 ps` and `scheduler_queue_ps = 1,000,000 ps`.
- `E3`: Integer picosecond `RequestRateLimit(rate_requests_per_second=1_000_000, burst_requests=2)`
  on 4 `t = 0` arrivals (`100,000 ps` serial steps) admits `q0, q1` at `0 ps`
  (`q1` incurs `100,000 ps` `scheduler_queue_ps`) and paces `q2, q3` at exact
  `1,000,000` and `2,000,000 ps` `policy_queue_ps` (`0 ps` `scheduler_queue_ps`).
- `E4`: `TokenRateLimit(10_000_000 tok/s, burst=100)` with `max_prompt_tokens=80`,
  `max_deferred_requests=2`, and `max_policy_wait_ps=5,000,000` admits `t0`
  (`60` tok) at `0 ps`, rejects `t_big` (`90` tok, `prompt_limit_exceeded`) at
  `0 ps`, admits `t1` (`60` tok) at `2,000,000 ps`, rejects `t_drop` (`50` tok,
  `deferral_queue_full`) at `0 ps`, and retires `t2` (`60` tok,
  `policy_wait_timeout`) at `5,000,000 ps`.
- `E5`: Priority ordering plus `defer_until_ps = 3,000,000` on `held` under
  `max_in_flight_requests = 1` admits `("high", "low", "held")` at `0`,
  `1,000,000`, and `3,000,000 ps` with `0 ps` `scheduler_queue_ps`.

### Prospective behavioral families (`12` instances)

- `B1` (`3` instances): Live `vLLM` `max_in_flight_requests` sweep `4 -> 3 -> 2`
  shifts wait from `scheduler_queue_ps` to `policy_queue_ps` at invariant `TTFT`
  (`B1.1`), `max_in_flight_requests = 1 < max_num_seqs` serializes followers
  behind `r0` (`4,000,000 ps`) with `scheduler_queue_ps = 0` (`B1.2`), and
  staggering `offset` `750,000 -> 1,250,000 ps` moves `arrival_gate_hold_ps`
  independently of `policy_queue_ps` and `scheduler_queue_ps` (`B1.3`).
- `B2` (`3` instances): Doubling request rate `{0.5M, 1M, 2M} req/s` halves
  post-burst `policy_queue_ps` slope (`B2.1`), increasing burst `{1, 2, 4}`
  grows the zero-wait prefix and lowers mean `policy_queue_ps` (`B2.2`), and
  `TokenRateLimit` scales `policy_queue_ps` linearly with prompt tokens
  `{20, 40, 80}` (`B2.3`).
- `B3` (`3` instances): Injecting `{0, 4, 16}` rejected arrivals leaves live
  `vLLM` admitted request metrics `0 ps` invariant (`B3.1`), sweeping
  `max_deferred_requests` `{0, 1, 2, 4}` trades immediate tail-drop rejections
  against completions (`B3.2`), and sweeping `max_policy_wait_ps`
  `{0.5, 1.5, 3.5} us` monotonically expands admitted completions within the
  wait cap (`B3.3`).
- `B4` (`3` instances): Sweeping `min_deferral_ps` `{0, 0.5, 1.5} us` shifts
  `policy_queue_ps` and `TTFT` 1-for-1 at `0 ps` `scheduler_queue_ps` (`B4.1`),
  policy priority strictly lowers high-priority tail `TTFT` below FIFO (`B4.2`),
  and composing `RequestRateLimit` with `max_in_flight_requests` switches
  cleanly between rate-bound and concurrency-bound regimes (`B4.3`).

### Refusal and corruption controls (`R1`-`R8`)

All eight controls (`R1`-`R8` in `expectations.json`) fail closed without
mutating `VirtualClock`, `RequestBookkeeper`, rate buckets, or in-flight slots.
