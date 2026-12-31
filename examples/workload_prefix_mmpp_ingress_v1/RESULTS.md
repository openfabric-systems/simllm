# Shared-prefix prompts, MMPP bursty arrivals, and server-mode ingress coordination results

`WORK-1`, `WORK-2`, and `WORK-4` are complete (`calibration_claim: false`),
closing all remaining open tasks in `simllm.workload`. `SharedPrefixPrompts`
(`simllm-shared-prefix-prompts-v1`) emits deterministic system-prompt pool and
multi-turn session token-ID prefixes while preserving `HashedTokenPrompts` byte
for byte on its zero-prefix off path (`WORK-1`). `MmppArrivals`
(`simllm-mmpp-arrivals-v1`) simulates a two-state continuous-time
Markov-modulated Poisson process via exact competing exponential clocks with
closed-form stationary rate and asymptotic count dispersion (`WORK-2`).
`ServerIngressCoordinator` (`simllm-server-ingress-coordinator-v1`) maps
external request arrivals onto simulated virtual time without wall-clock sleeps,
retaining `UNGATED_SERVER` and `IN_PROCESS_GATE` as byte-identical baselines
while separating `coordinator_queue_ps` from `framework_scheduler_queue_ps` on
live `vLLM 0.27.1` (`WORK-4`).

The study verdict is `PASS` on first execution `run1` in `12.354 s` wall time
against untouched pure pre-registration commit
`9fbf1d686fc6309b0d6d0082efd2f00fa5a697e5`. The four evidence classes are
reported in strictly separate denominators:

- Fatal guards: `6/6` passed (`G1` through `G6`, unscored).
- Exact closed-form oracles: `5/5` passed (`E1` through `E5`, `0 ps` and `0` token residual, unscored).
- Prospective behavioral instances: `9/9` passed across `3/3` genuine-risk families (`B1` through `B3`).
- Refusal and corruption controls: `8/8` passed (`R1` through `R8`, unscored).

## Pre-registration lineage and run chronology

1. Pure expectations-only freeze commit
   `9fbf1d686fc6309b0d6d0082efd2f00fa5a697e5` committed
   `examples/workload_prefix_mmpp_ingress_v1/{.gitattributes,expectations.json,expectations.md}`
   (`expectations.json` SHA-256
   `11a7477b0aaa0d9998abc8daf5241bc64bf8b653aa5e4ca7c9de41d2feabc24b`;
   `expectations.md` SHA-256
   `6a9af280b47998f3e30c1c7e4b9ccf463b32efa537aff5f0c5e937be33e59bf9`) on
   source base `9cfb9d9ee8fb208c4b6685d0f16cc9034bfcd290` before any
   implementation or execution.
2. Implementation, unit tests, and the study runner landed at
   `836a774c92c0465b22cdee4fcf209ee5b55d88e5`.
3. First external scored run `run1`
   (`$SIMLLM_DATA_ROOT/work1_2_4-runs/run1/summary.json`, SHA-256
   `4dd47c3fa8242e1555508bf6d92df7d5e6fa5666d295c3bbc6f00cd28d9f6535`;
   `results.json`, SHA-256
   `91b775078c3df2a06df53cb6de156893127837955050ab40405bf1978f142538`)
   passed on the first execution in `12.354 s` across live `vLLM 0.27.1`
   (`SimWorker`) and MMPP/ingress sweeps with zero pre-scoring aborts and `0`
   `time.sleep` invocations.

## Exact closed-form oracles (`5/5`, unscored)

| Oracle | Scope | Expected | Observed (`run1`) | Residual |
|---|---|---|---|---|
| `E1` | Zero-prefix `SharedPrefixPrompts` vs `HashedTokenPrompts` across `16` requests | Byte-identical `GenerationRequest` tuple | `byte_identical_to_hashed_token_prompts = true`, `16` requests | `0` tokens |
| `E2` | Live `vLLM 0.27.1` (`enable_prefix_caching=True`, `block_size=16`) 2-pool `32`-tok system + 3-turn `16`-tok session growth | LCP `(48, 64, 32)` and scheduled new tokens `{s0_t0: 48, s0_t1: 16, s0_t2: 16, s1_t0: 48, s2_t0: 16}` | Exact match on all 3 LCPs and all 5 live `vLLM` `ScheduledRequest.num_new_tokens` values | `0` tokens |
| `E3` | `MmppArrivals(20, 180, 2, 6)` and homogeneous `(60, 60, 2, 6)` closed forms | Stationary rate `60.0 req/s`; asymptotic IDC `21.0` and `1.0` | Exact `60.0` and `21.0`; homogeneous `60.0` and `1.0` | `0.0` |
| `E4` | `ServerIngressCoordinator` `UNGATED_SERVER` and live-`vLLM` `IN_PROCESS_GATE` identity modes | Byte-identical bookkeeping ledgers, order, and `steps.jsonl` streams | Exact byte identity across both modes | `0 B` |
| `E5` | Live `vLLM 0.27.1` (`max_num_seqs = 2`) `SIMULATED_SERVER` (`service = 150,000`, `quantum = 500,000`) | `r0, r1`: `(500k, 0, 1500k)`; `r2`: `(500k, 1000k, 2500k)`; `r3`: `(1500k, 0, 2500k)`; `0` sleeps | Exact match on all 12 integers and `wall_sleep_calls = 0` | `0 ps` |

## Prospective behavioral families (`9/9` across `3/3` families)

- `B1` (`3/3` passed): On live `vLLM 0.27.1` (`enable_prefix_caching=True`),
  sweeping `num_system_prompts` across `{1, 2, 4, 8}` (`B1.1`) strictly
  increased uncached scheduled prefill tokens (`288 < 320 < 384 < 512`) and sum
  `TTFT`. Across a 4-turn session of lengths `(32, 48, 64, 80)` (`B1.2`), the
  live cached prefix hit ratio climbed strictly (`0.0 < 0.666667 < 0.75 < 0.8`).
  Sweeping `system_prefix_tokens` across `{0, 16, 32, 48}` (`B1.3`) cut follower
  scheduled tokens strictly (`64 > 48 > 32 > 16`).
- `B2` (`3/3` passed): Across `N = 20,000` samples at fixed stationary mean
  `60.0 req/s` (`B2.1`), empirical rates stayed within `1.6%` (`60.15`, `59.93`,
  `60.91 req/s`) while 5-second empirical count IDC rose strictly across
  contrast `{1:1, 3:1, 9:1}` (`0.8426 < 6.2509 < 20.2272`). Driving fixed-mean
  `60.0 req/s` streams into a deterministic `12 ms` (`83.33 req/s`) FCFS server
  (`B2.2`) amplified mean wait (`17.01 < 99.06 < 278.67 ms`) and p95 wait
  (`56.16 < 401.36 < 945.72 ms`). Slowing modulation `(q_LH, q_HL)` across
  `{(8, 24), (2, 6), (0.5, 1.5)} Hz` at fixed `60.0 req/s` (`B2.3`) raised mean
  queue wait monotonically (`103.25 < 291.52 < 859.72 ms`).
- `B3` (`3/3` passed): Sweeping `per_request_ingress_service_ps` across
  `{0, 100,000, 300,000} ps` (`B3.1`) scaled sum `coordinator_queue_ps`
  (`0 < 3,600,000 < 10,800,000 ps`) in `< 0.01 s` wall time with `0`
  `time.sleep` calls. Sweeping `dispatch_quantum_ps` across
  `{0, 250,000, 1,000,000} ps` (`B3.2`) grew sum quantum-alignment wait
  (`0 < 500,000 < 3,000,000 ps`). Pairing `SIMULATED_SERVER`
  (`service = 200,000 ps`, `max_in_flight_requests = 2`) with live `vLLM`
  (`max_num_seqs = 1`, `B3.3`) separated `(coordinator, scheduler)` wait into
  `(200,000, 0)`, `(1,200,000, 1,000,000)`, and `(2,200,000, 1,000,000) ps`
  across `r0, r1, r2` at `0 ps` `TTFT` residual.

## Fatal guards (`6/6`) and refusal controls (`8/8`)

All `6/6` fatal guards (`G1` lineage/hash integrity, `G2` baseline digests and
three identity modes, `G3` live `vLLM 0.27.1` scheduler and `BlockPool`
authority, `G4` `0` `time.sleep` calls across all coordinator runs, `G5` `11/11`
verified `0 ps` coordinator-plus-scheduler conservation rows, and `G6`
transactional refusal invariance) and all `8/8` refusal controls (`R1` through
`R8`) passed.
