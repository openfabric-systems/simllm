# Server and framework admission control after arrival eligibility results

`CORE-32` is complete (`calibration_claim: false`). `ServerAdmissionPolicy`
(`simllm-server-admission-control-v1`), `RequestAdmissionGate(..., policy=...)`,
`ProcessingStage.ADMISSION_CONTROL`, `StagePhase.REJECTED`,
`project_request_queue_breakdowns`, and
`CompletionReducer.first_token_queue_breakdowns` now model post-arrival server
and framework admission control (prompt-limit, burst-limit, predicate,
deferral-queue tail-drop, and policy-wait-timeout rejections; exact integer
picosecond `RequestRateLimit` and `TokenRateLimit` token buckets; in-flight
server concurrency caps via `complete_requests`; and policy-driven deferral and
priority ordering) without duplicating the framework scheduler. Disabled policy
selection (`policy=None` or `ServerAdmissionPolicy.disabled()`) preserves both
`ALL_AT_ONCE` and `ARRIVAL_GATED` baselines byte for byte, while active policy
execution partitions every completed first-token queue interval into distinct,
conserved `arrival_gate_hold_ps`, `policy_queue_ps`, `scheduler_queue_ps`, and
`device_critical_queue_ps` components at `0 ps` residual.

The study verdict is `PASS` in `9.247 s` wall time against untouched pure
pre-registration commit `c7081fa063401bcc32ca28468164cd271a3693bc`. The four
evidence classes are reported in strictly separate denominators:

- Fatal guards: `6/6` passed (`G1` through `G6`, unscored).
- Exact closed-form oracles: `5/5` passed (`E1` through `E5`, `0 ps` residual, unscored).
- Prospective behavioral instances: `12/12` passed across `4/4` genuine-risk families (`B1` through `B4`).
- Refusal and corruption controls: `8/8` passed (`R1` through `R8`, unscored).

## Pre-registration lineage and run chronology

1. Pure expectations-only freeze commit
   `c7081fa063401bcc32ca28468164cd271a3693bc` committed
   `examples/server_admission_control_v1/{.gitattributes,expectations.json,expectations.md}`
   (`expectations.json` SHA-256
   `e7acdb7a1d5db55556e060d2dcd5e3c937db9b035be7d7ff147e6adf9398358b`;
   `expectations.md` SHA-256
   `286c62b99a86ff639b3d5aeb012664224deb0d7d32d6406b479d75f22927538f`) on
   source base `9cfb9d9ee8fb208c4b6685d0f16cc9034bfcd290` before any
   implementation or execution.
2. Initial implementation and study runner landed at `1c5df134`, followed by a
   runner import fix (`c71dd92b`) before any run directory existed.
3. Pre-scoring abort `run1` in `$SIMLLM_DATA_ROOT/core32-runs` wrote no
   `results.json` or `summary.json`: `_CoreMetricSink.__call__` omitted the
   optional `observations` argument passed by `SimExecutor.settle(record, observations)`.
   Commit `11e7901c42f0bd630e46ecc76045b83120c098ca` added
   `_observations: Any = None` to `_CoreMetricSink.__call__` without touching
   `expectations.json`, `expectations.md`, or library code.
4. First scored run `run2` (`$SIMLLM_DATA_ROOT/core32-runs/run2/summary.json`,
   SHA-256 `7717615d66b56d3a9aa02e284c6a29076aa5f01d6f9d90a48d3f9ecaa177403a`;
   `results.json`, SHA-256
   `0d8195d60b1b19cd98c994f274ae726ca9b1df3f82271032b735b4273eedafe0`)
   completed in `9.247 s` across live in-process `vLLM 0.27.1` (`SimWorker`,
   `max_num_seqs = 2`) and core server sweeps with verdict `PASS` (`6/6` fatal
   guards, `5/5` exact oracles, `12/12` behavioral instances, `8/8` refusal
   controls, and `134` verified `0 ps` four-term queue-conservation rows).

## Exact closed-form oracles (`5/5`, unscored)

| Oracle | Scope | Expected | Observed (`run2`) | Residual |
|---|---|---|---|---|
| `E1` | Live `vLLM 0.27.1` (`max_num_seqs = 2`, `offset = 750,000 ps`) `ServerAdmissionPolicy.disabled()` vs `policy=None` | Byte-identical ledger and step stream; `policy_queue_ps = 0` on `r0..r3`; `TTFT = {1.0, 1.25, 2.25, 3.25} us` | Byte-identical ledger and step stream; exact match on all 16 cell integers | `0 ps`, `0 B` |
| `E2` | Live `vLLM 0.27.1` (`max_num_seqs = 2`, `max_in_flight_requests = 3`, `offset = 750,000 ps`) | `r2`: `(hold=250,000, policy=0, sched=1,000,000, ttft=2,250,000)`; `r3`: `(hold=250,000, policy=1,000,000, sched=1,000,000, ttft=3,250,000)` | Exact match on all 4 requests (`r0..r3`) | `0 ps` |
| `E3` | Exact integer `RequestRateLimit(1,000,000 req/s, burst=2)` on 4 `t = 0` arrivals (`100,000 ps` serial steps) | `q0`: `(0, 0, 0, 100,000)`; `q1`: `(0, 0, 100,000, 200,000)`; `q2`: `(0, 1,000,000, 0, 1,100,000)`; `q3`: `(0, 2,000,000, 0, 2,100,000)` | Exact match on all 4 requests | `0 ps` |
| `E4` | `TokenRateLimit(10,000,000 tok/s, burst=100)`, `max_prompt_tokens=80`, `max_deferred_requests=2`, `max_policy_wait_ps=5,000,000` | `t0` admitted `0 ps`; `t_big` rejected `0 ps` (`prompt_limit_exceeded`); `t1` admitted `2,000,000 ps`; `t_drop` rejected `0 ps` (`deferral_queue_full`); `t2` rejected `5,000,000 ps` (`policy_wait_timeout`) | Exact match on all 5 outcomes, timestamps, and reasons | `0 ps` |
| `E5` | Priority ordering plus `defer_until_ps = 3,000,000` on `held` under `max_in_flight_requests = 1` | Order `["high", "low", "held"]` with `policy_queue_ps = {0, 1,000,000, 3,000,000} ps` and `scheduler_queue_ps = 0` | Exact match on order, queue breakdown, and `TTFT` | `0 ps` |

## Prospective behavioral families (`12/12` across `4/4` families)

- `B1` (`3/3` passed): Across live `vLLM 0.27.1` (`max_num_seqs = 2`), sweeping
  `max_in_flight_requests` across `{4, 3, 2}` (`B1.1`) shifted follower wait
  monotonically out of `scheduler_queue_ps` (`3,000,000 -> 2,000,000 -> 0 ps`)
  and into `policy_queue_ps` (`0 -> 1,000,000 -> 3,000,000 ps`) while keeping
  every request's `TTFT` and replayed token tuple `0 ps` invariant. Setting
  `max_in_flight_requests = 1 < max_num_seqs` (`B1.2`) serialized `r1..r3`
  behind `r0`'s 4-step `4,000,000 ps` completion (`policy_queue_ps = {3, 4, 5} us`,
  `scheduler_queue_ps = 0`). Staggering arrival offset `750,000 -> 1,250,000 ps`
  under `max_in_flight_requests = 3` (`B1.3`) shifted `arrival_gate_hold_ps` by
  exact `+500,000 ps` (`250,000 -> 750,000 ps`) while preserving `r3`'s
  `policy_queue_ps = 1,000,000 ps` and `scheduler_queue_ps = 1,000,000 ps`.
- `B2` (`3/3` passed): Doubling `rate_requests_per_second` across
  `{500,000, 1,000,000, 2,000,000} req/s` (`B2.1`) halved the post-burst
  `policy_queue_ps` slope (`2,000,000 -> 1,000,000 -> 500,000 ps/req`).
  Sweeping `burst_requests` across `{1, 2, 4}` (`B2.2`) expanded the zero-wait
  admitted prefix (`1 -> 2 -> 4`) and strictly reduced mean `policy_queue_ps`.
  Prompt-token rate limiting (`B2.3`) scaled follower `policy_queue_ps` linearly
  across `{20, 40, 80}` tokens (`2,000,000 -> 4,000,000 -> 8,000,000 ps`) at
  `scheduler_queue_ps = 0`.
- `B3` (`3/3` passed): Injecting `{0, 4, 16}` over-limit rejected arrivals
  alongside live `vLLM` traffic (`B3.1`) left every admitted request's three-way
  queue breakdown, `TTFT`, and tokens `0 ps` invariant. Sweeping
  `max_deferred_requests` across `{0, 1, 2, 4}` on a 6-request burst (`B3.2`)
  traded `(admitted, rejected)` cleanly across `{(1, 5), (2, 4), (3, 3), (5, 1)}`.
  Sweeping `max_policy_wait_ps` across `{500,000, 1,500,000, 3,500,000} ps`
  (`B3.3`) grew admitted completions across `{1, 2, 4}` with every admitted
  request bounded inside `policy_queue_ps <= max_policy_wait_ps`.
- `B4` (`3/3` passed): Sweeping `min_deferral_ps` across `{0, 500,000, 1,500,000} ps`
  (`B4.1`) shifted `policy_queue_ps` and `TTFT` 1-for-1 at `0 ps`
  `arrival_gate_hold_ps` and `scheduler_queue_ps`. Policy priority ordering
  (`B4.2`) cut tail high-priority request `p3`'s `TTFT` from `4,000,000 ps`
  (FIFO) to `1,000,000 ps` at conserved `4,000,000 ps` cohort completion.
  Composing `RequestRateLimit(1,000,000 req/s, burst=1)` with
  `max_in_flight_requests = 1` (`B4.3`) bound `c1`'s wait to `1,000,000 ps`
  (rate-bound) at `300,000 ps` service and `2,500,000 ps` (concurrency-bound) at
  `2,500,000 ps` service.

## Fatal guards (`6/6`) and refusal controls (`8/8`)

All `6/6` fatal guards (`G1` lineage/hash integrity, `G2` baseline digest and
disabled-policy byte-identity, `G3` live `vLLM 0.27.1` scheduler authority with
zero duplicate or rejected handoffs, `G4` `134/134` verified `0 ps` four-term
queue-conservation rows, `G5` zero slot/token/scheduler leakage on rejections
plus `v3` JSON round-trips, and `G6` transactional refusal invariance) and all
`8/8` refusal controls (`R1` through `R8`) passed.
