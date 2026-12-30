# Results: `incremental_device_service_v1` (`CORE-12`)

## Verdict and Provenance

- **Verdict**: **`PASS`** (`guards = 6/6`, `exact = 6/6`, `behavioral = 6/6`, `refusals = 8/8`)
- **Task closed**: `CORE-12`
- **Pre-registration freeze commit**: `12f736c534f18c4d8c09d2e22fb0baf09c5b6016`
- **Scored head commit**: `6e0abf8360976e6b2ec143ffd039d9e1c5c324f3`
- **`expectations.json` LF SHA-256**: `924a40fcb4cbe244e0f2d281504205412b0f0526ef881907dd0db273ffc292bb`
- **`results.json` SHA-256**: `740cad13166b1ca616d83468e56fe4346e91bdd14856847f0d55463d44f5f276`
- **Evidence class**: `DECLARED_SYNTHETIC` (strictly isolated; zero cross-class pooling)
- **Reproduction command**:
  `PYTHONPATH=. python examples/incremental_device_service_v1/run_study.py --output-dir "$SIMLLM_DATA_ROOT/core12-runs/run5"`

## Run Disclosure

All external run directories under `$SIMLLM_DATA_ROOT/core12-runs` were preserved untouched:

1. `run1` (`8ef1e104`): pre-scoring harness constructor abort (`CtaTrace` missing `trace_class_id` and `block_ids` in `G2`) before writing `results.json`.
2. `run2` (`fbc41a18`): pre-scoring harness abort in `R2` (`r2-ext` used same-axis `mech-comp-2ms-40cta` alongside `r2-wf`, sharing `sm-cycles` to `4,000,000 ps` instead of orthogonal `2,000,000 ps`) before writing `results.json`.
3. `run3` (`2dc7a227`): pre-scoring harness abort in `R4` (`40`-CTA probe alongside `64`-CTA active resident exceeded `100`-CTA capacity; updated feasible probe to `25`-CTA `sweep-comp-25cta`) before writing `results.json`.
4. `run4` (`4d1a7c9c`): scored `FAIL` (`guards = 6/6`, `exact = 6/6`, `behavioral = 5/6`, `refusals = 8/8`) because `run_study.py`'s `B6` step-1 check compared `WeightedRoundRobinArbitrationPolicy.remaining_credits` against `{1: 1}` instead of `{1: 1, 2: 0}` after both `w1` (class `1`) and `w2` (class `2`) were granted in `b6-step-1`. `expectations.json` was untouched.
5. `run5` (`6e0abf83`): scored **`PASS`** (`guards = 6/6`, `exact = 6/6`, `behavioral = 6/6`, `refusals = 8/8`).

## Summary of Scored Oracles and Behavioral Laws

### 1. Reproducible Two-Stream `1 GHz` Trace Offset and Residency Sweep (`E1`, `0 ps` residual)

Cross-checked against the `1 GHz` (`1,000 ps` per cycle) `SmSchedulerModel` trace fixture (`comp_half = 14,000 ps`, `mem_half = 229,000 ps`, `mem_zero = 132,000 ps`, `comp_zero = 7,000 ps`):

| Regime | Offset (`ps`) | `s0` Start / End (`ps`) | `s1` Start / End (`ps`) | `s1` Queue (`ps`) | Incremental Makespan (`ps`) | Batch Comparator Makespan (`ps`) |
|---|---:|---:|---:|---:|---:|---:|
| Half-SM residency | `0` | `0 / 14,000` | `14,000 / 243,000` | `14,000` | `243,000` | `243,000` |
| Half-SM residency | `4,000` | `0 / 14,000` | `14,000 / 243,000` | `10,000` | `243,000` | `243,000` |
| Half-SM residency | `7,000` | `0 / 14,000` | `14,000 / 243,000` | `7,000` | `243,000` | `243,000` |
| Half-SM residency | `14,000` | `0 / 14,000` | `14,000 / 243,000` | `0` | `243,000` | `243,000` |
| Half-SM residency | `20,000` | `0 / 14,000` | `20,000 / 249,000` | `0` | `249,000` | `249,000` |
| Zero-shared backfill | `0` | `0 / 132,000` | `0 / 7,000` | `0` | `132,000` | `132,000` |
| Zero-shared backfill | `4,000` | `0 / 132,000` | `4,000 / 11,000` | `0` | `132,000` | `139,000` |
| Zero-shared backfill | `20,000` | `0 / 132,000` | `20,000 / 27,000` | `0` | `132,000` | `139,000` |
| Zero-shared backfill | `60,000` | `0 / 132,000` | `60,000 / 67,000` | `0` | `132,000` | `139,000` |
| Zero-shared backfill | `132,000` | `0 / 132,000` | `132,000 / 139,000` | `0` | `139,000` | `139,000` |
| Zero-shared backfill | `150,000` | `0 / 132,000` | `150,000 / 157,000` | `0` | `157,000` | `157,000` |

At `offset = 4,000 ps`, incremental admission eliminates the `+128,000 ps` false batch barrier on `s1` (`11,000 ps` vs `139,000 ps`) while preserving `0 ps` parity on every residency-blocked and post-completion cell.

### 2. Baseline Equivalence, Mid-Epoch Sharing, Lease Retention, and Adoption Order (`E2`..`E6`)

- **`E2` (`0 ps` baseline equivalence)**: Across all six `COMP-25` `(TP1/TP2, 32/64/128-token)` prefill + 3-step decode cells and simultaneous `offset = 0` co-runnable tuples, `IncrementalDeviceService` matches `BatchKernelService` `ServiceFact` records, `DeviceAccounting`, `TTFT`, `TPOT`, and canonical `StepResult` wire outputs to `0 ps`.
- **`E3` (mid-epoch sharing & resumable `DeviceServiceSnapshot`)**: A `2,000,000 ps` `sm-cycles` task admitted at `1,000,000 ps` alongside an active `4,000,000 ps` `sm-cycles` task completes at `(6,000,000, 5,000,000) ps`; checkpointing a nonempty `DeviceServiceSnapshot` at `2,500,000 ps` into a fresh `IncrementalDeviceService.begin(snapshot)` reproduces `(6,000,000, 5,000,000) ps` and `DeviceAccounting` to `0 ps`.
- **`E4` (`external-frontier` lease retention & `release_held`)**: A 2-epoch `64`-CTA `external-frontier` stage emits `ServiceFactEvent` at `1,000,000 ps` and only `WorkFinishedEvent` at `2,500,000 ps`, holds `64` CTAs with `peek_next_event_ps() == None` until `release_held` at `4,000,000 ps` (`held_reservation_ps = 256,000,000` CTA-ps), and immediately admits a waiting `64`-CTA neighbor at `4,000,000 ps`.
- **`E5` & `E6` (equal-time completion before arbitration, separate async network quiescence, and fixed adoption order)**: Device completion at `2,000,000 ps` releases `64` CTAs before successor arbitration (`completed_at_ps = 4,000,000 ps`) while background asynchronous `ControlWork` drains separately to `quiesced_at_ps = 9,000,000 ps`, and every participant prepares before committing in exact order `device_engine -> arbitration_policy -> runtime_state -> bookkeeping_batch -> callbacks`.

### 3. Behavioral Sweeps and Transactional Refusals (`B1`..`B6`, `R1`..`R8`)

- **`B1`**: Offset sweep `{0, 0.5, 1, 2, 3, 4, 5} ms` realizes exact makespan `max(4,000,000, delta + 2,000,000) ps`, beating the `6,000,000 ps` batch barrier across all `0 < delta < 4,000,000 ps`.
- **`B2`**: CTA demand sweep `{25, 50, 51, 100}` at `500,000 ps` offset transitions sharply from immediate admission (`500,000 ps` for `25` and `50` CTAs) to residency-gated admission (`4,000,000 ps` for `51` and `100` CTAs).
- **`B3`**: Permuting all `3! = 6` arrival declarations under `StrictPriorityArbitrationPolicy` produces identical per-subject admission and completion timestamps `((p-hi, 0, 2 ms), (p-mid, 2 ms, 4 ms), (p-lo, 4 ms, 6 ms))`.
- **`B4`**: Live `DeviceRuntimeStepSink(execution_mode='incremental')` cuts staggered `req-1` `TTFT` from `5,500,000 ps` (`batch`) to `2,000,000 ps` while preserving `req-0` `TTFT` at `4,000,000 ps`.
- **`B5`**: Traffic-first (`1,500,000 ps`) vs compute-first (`4,000,000 ps`) `external-frontier` release realizes `max(2,500,000, traffic_terminal_at)` = `{2,500,000, 4,000,000} ps`.
- **`B6` & `R1`..`R8`**: `WeightedRoundRobinArbitrationPolicy` credits advance across committed executions (`{1: 1, 2: 0} -> {1: 0, 2: 0}`) and remain unchanged across an aborted execution; non-monotone `advance`, mismatched `dispatch_granted` `now_ps`, illegal `release_held`, non-quiescent `prepare`, `admissible` purity, preflight/advance/prepare fault injection, and dead-state rollback all pass `8/8` with zero callbacks and zero live-participant mutation.
