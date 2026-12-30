# Pre-Registered Expectations: `incremental_device_service_v1` (`CORE-12`)

## Scope and Chronology

This document freezes the pre-implementation expectations for **`CORE-12`**:
transactional later-arrival kernel admission into an active device engine via
`IncrementalDeviceService` and `IncrementalDeviceServiceTransaction`, paired
with `CoarseDeviceRuntime` and `DeviceRuntimeStepSink` (`execution_mode`
`"incremental"`) while preserving the scalar, legacy `SmSchedulerModel`, and
`COMP-25` complete-tuple `BatchKernelService` paths byte-for-byte.

All expectations in `expectations.json` and this file are authored and
committed before any `CORE-12` implementation code or scored execution exists.
Every mechanism cell in this study carries evidence class
`DECLARED_SYNTHETIC`; distinct evidence classes are never pooled or summed.

## Reproducible Multi-Stream Trace Sweep (`E1`)

Anchored to the reproducible two-stream `1 GHz` (`1,000 ps` per cycle) trace
fixture (`comp_half = 14,000 ps`, `mem_half = 229,000 ps` at half-SM shared
memory; `mem_zero = 132,000 ps`, `comp_zero = 7,000 ps` at zero shared memory):

1. **Half-SM residency-saturated regime (`residency_half_comp_then_mem`)**:
   - Offsets `{0, 4,000, 7,000, 14,000} ps` all gate stream 1 admission until
     `14,000 ps` (`queue_ps` `{14,000, 10,000, 7,000, 0} ps`) and complete at
     `243,000 ps`; offset `20,000 ps` admits at `20,000 ps` and completes at
     `249,000 ps`.
2. **Zero-shared backfill regime (`backfill_zero_mem_then_comp`)**:
   - Offsets `{0, 4,000, 20,000, 60,000} ps` admit stream 1 immediately into
     the active engine at `offset_ps` (`completed_at = offset_ps + 7,000 ps`,
     step makespan `132,000 ps`), eliminating the `+128,000 ps` false batch wait
     (`11,000 ps` vs `139,000 ps` at `offset = 4,000 ps`), while offsets
     `{132,000, 150,000} ps` complete at `{139,000, 157,000} ps`.

## Fatal Guards, Oracles, Behavioral Laws, and Refusals

- **Fatal guards (`G1`..`G6`)**:
  - **G1**: Freeze commit ancestry, LF-normalized `expectations.json` digest match, and clean tracked worktree.
  - **G2**: Scalar off-path, legacy `SmSchedulerModel`, and `COMP-25` `BatchKernelService` byte identity.
  - **G3**: Exact `IncrementalDeviceService.begin(snapshot)` signature and `(time, admission_sequence, epoch_index, kind)` event ordering (`work-finished` before `service-fact`).
  - **G4**: All-participant `prepare` before fixed infallible adoption (`device_engine -> arbitration_policy -> runtime_state -> bookkeeping_batch -> callbacks`) and zero-mutation rollback on pre-adoption failure.
  - **G5**: Device-internal completion drain before readiness and arbitration at equal timestamps, finite fixed-point closure, and signed 128-bit `DeviceAccounting` conservation.
  - **G6**: Strict `DECLARED_SYNTHETIC` evidence-class isolation.
- **Exact oracles (`E1`..`E6`)**:
  - **E1**: `0 ps` match across all 11 two-stream arrival-offset and residency cells against `SmSchedulerModel` trace replay.
  - **E2**: `0 ps` and byte-exact equivalence with `COMP-25` `BatchKernelService` across all 6 single-request `(TP1/TP2, 32/64/128-token)` prefill + decode cells and all simultaneous `offset = 0` tuples.
  - **E3**: Mid-epoch same-axis sharing (`4,000,000 ps` task at `0 ps` + `2,000,000 ps` task at `1,000,000 ps` -> completions at `6,000,000` and `5,000,000 ps`) and nonempty resumable `DeviceServiceSnapshot` continuity at `2,500,000 ps`.
  - **E4**: `external-frontier` final-epoch `WorkFinishedEvent` at `2,500,000 ps`, `peek_next_event_ps() == None` external wait while holding `64` CTAs, `release_held` at `4,000,000 ps` (`held_reservation_ps = 256,000,000` CTA-ps), and immediate neighbor admission at `4,000,000 ps`.
  - **E5**: Equal-time device release at `2,000,000 ps` before successor arbitration (`completed_at = 4,000,000 ps`) with independent background asynchronous `ControlWork` physical quiescence at `9,000,000 ps`.
  - **E6**: Direct hook verification of the 9-step prepare-then-adopt sequence.
- **Behavioral laws (`B1`..`B6`)**:
  - **B1**: Arrival-offset sweep `max(4,000,000, delta + 2,000,000) ps` vs batch `6,000,000 ps`.
  - **B2**: CTA demand sweep `{25, 50, 51, 100}` sharp residency threshold at `51` CTAs.
  - **B3**: Candidate-enumeration permutation invariance under `StrictPriorityArbitrationPolicy`.
  - **B4**: Live `DeviceRuntimeStepSink(execution_mode='incremental')` cutting mid-batch `req-1` `TTFT` from `5,500,000 ps` to `2,000,000 ps`.
  - **B5**: Traffic-first (`1,500,000 ps`) vs compute-first (`4,000,000 ps`) `external-frontier` release `max(work_finished_at, traffic_terminal_at)`.
  - **B6**: Stateful `WeightedRoundRobinArbitrationPolicy` credit progression across committed steps and exact credit preservation across an aborted step.
- **Refusal controls (`R1`..`R8`)**:
  - **R1**: Non-monotone `advance` or mismatched `dispatch_granted` `now_ps` rejected.
  - **R2**: Illegal `release_held` calls (`work-finish`, pre-`WorkFinishedEvent`, wrong timestamp, duplicate release) rejected.
  - **R3**: Non-quiescent `prepare()` rejected.
  - **R4**: `admissible()` query purity verified across feasible, blocked, and over-capacity probes.
  - **R5**: Resolution / preflight failure rolls back all participants with zero callbacks.
  - **R6**: Dispatch / advance failure rolls back all participants with zero callbacks.
  - **R7**: `prepare()` failure rolls back all participants (including stateful WRR credits and `RequestBookkeeper`) with zero callbacks.
  - **R8**: Unadmissible pending work with no future event and no held wait raises `RuntimeError` dead state and rolls back cleanly.
