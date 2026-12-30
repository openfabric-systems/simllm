# Communicator Runtime Projection v1 Results (`VLLM-19` and `SGL-13`)

## Status and Provenance

- **Outcome:** **`PASS`** (`6/6` fatal guards, `6/6` prospective relations, `8/8` refusal controls, `0 ps` quantitative residual across `113` verified projection steps; `calibration_claim: false`).
- **Closed tasks:** `VLLM-19` (`docs/modules/adapters-vllm.md`) and `SGL-13` (`docs/modules/adapters-sglang.md`).
- **Expectations-only freeze commit:** `bfd843c1ad14f1791eff6082699ffaf61ea424cf`
  - `expectations.json` SHA-256: `f9b1153ab6c289c089fd732119fc558cafdbc84f4c9462b935c17a4a16f02bdc`
  - `expectations.md` SHA-256: `dd3e11fb215f58daf30074aed5cf89f69d026b02f5d40c571f88f4e50c9f8ca7`
- **Implementation and pre-scoring execution disclosure:**
  - `87af0a9fc85e498c3760974a926f2299407fcdcb`: initial `CollectivePlan`, `CommunicatorRuntimeStepSink`, vLLM `OBSERVED_SCHEDULE_COMMUNICATOR`, SGLang `SimWorkerConfig.project_communicator`, unit tests, and study runner.
  - Preserved unscored pre-scoring `run1`: aborted before SGLang forward execution on `SglangSchedulerPump.enqueue` versus `SglangSchedulerPump.submit`; fixed in `8cd5131dae46fdf4fd0a3b7ca44d9499e7e40980`.
  - Preserved unscored pre-scoring `run2`: aborted on the second in-process SGLang cell because `sglang`'s global `_TP` process group remained initialized from the first cell; fixed in `b0638255fe0eb99cb9a203dc597326f2bfe868f6` by calling `_cleanup_sglang_distributed()` in `finally:`.
  - Preserved unscored pre-scoring `run3`: `check_completion_event_projection` (`G4`) surfaced a real `CoarseDeviceRuntime._schedule_collective_plan` edge case where a zero-extent `CollectivePlan` (`W = 1` or `payload_bytes == 0`) following a positive-duration `ComputeWork` predecessor (`952,989,257 ps`) had no visit completing at the predecessor readiness timestamp; fixed and regression-tested in `1a282b1101435001a647921949f6ee39379337a7`.
  - Preserved unscored pre-scoring `run4`: all `17` live vLLM and `14` live SGLang cells finished execution, and the scorer raised `KeyError` joining `vLLM 0.27.1`'s fresh per-engine `-<8hex>` request-ID suffixes across separate `LLM` instances; fixed in `e4825b57e1489fc599732bd2b98fbf227e0e8949` using the `CORE-58` logical-ID projection.
  - First scored execution `run5` (unwidened against freeze `bfd843c1`):
    - `results.json` SHA-256: `adf2fa36d2e042759e335f4918ed689a57c56b178132ee36cf7137bceca0e7f0`
    - `raw_observation.json` SHA-256: `e87135d9d35ef58723257db5655835baf4d560f15ba751118c9383202a4f48b4`
    - Executed against pinned `vLLM 0.27.1` and `SGLang 0.5.19.dev345+gbfeae4e79`.

## Single-Authority Architecture

Both `simllm/adapters/vllm/communicator.py` (`4c4651a2fdc0...`) and
`simllm/adapters/sglang/communicator.py` (`6014b13a42d1...`) remain byte-for-byte
unchanged from their frozen `VLLM-14`, `VLLM-20`, `SGL-11`, and `SGL-14` digests:
`SimGroupCoordinator` never mutates `VirtualClock` or prices communication in
parallel with `CoarseDeviceRuntime`.

Instead, `collective_goal_tags` and `plan_execution_graph_collectives` expand
every coordinator `CollectiveWork` (`all-reduce` including singleton and
zero-byte forms, `all-gather`, `broadcast`, `send`, and `recv`) into
traffic-owned `CollectivePlan` instances; `observations_from_coordinator_events`
lowers each step's recorded `GroupCoordinatorEvent` sequence (plus optional
step-level provider compute) into `ExecutionObservations`; and
`CommunicatorRuntimeStepSink` executes the planned `ExecutionGraph` on one
`CoarseDeviceRuntime`, verifies `check_completion_event_projection` on every
step, and reduces completions into `StepResult`, `TTFT`, and `TPOT` via
`CompletionReducer`.

## Scored Results (`run5`)

### Operator Closed Forms (`R1`, `800 Gbit/s`, `4,096 B`)

| Operation | `W = 1` (ps) | `W = 2` (ps) | `W = 4` (ps) | `W = 8` (ps) | Residual (ps) |
|---|---:|---:|---:|---:|---:|
| `all_reduce` (`ring`) | `0` | `40,960` | `61,440` | `71,680` | `0` |
| `all_gather` (2-arg `ring`) | `0` | `40,960` | `122,880` | `286,720` | `0` |
| `all_gather` (SGLang `output_tensor_list`) | `0` | `40,960` | `122,880` | `286,720` | `0` |
| `broadcast` (`ring` from `src`) | `0` | `40,960` | `122,880` | `286,720` | `0` |
| `send` (`p2p` distinct peer) | `0` | `40,960` | `40,960` | `40,960` | `0` |
| `recv` (`p2p` distinct peer) | `0` | `40,960` | `40,960` | `40,960` | `0` |
| Zero-byte payload (all 5 ops, `W = 4`) | `0` | `0` | `0` | `0` | `0` |

### Live `vLLM 0.27.1` (`SimWorker` Skeleton) and Live `SGLang bfeae4e79` (`Scheduler` + `SimTpModelWorker`) (`R2`..`R6`)

On the frozen `2`-request Granite MoE workload (`8` prompt tokens, `4` generated
tokens):

- **`R2` (live vLLM TP and DP+TP signed `TTFT` and `TPOT` shifts):**
  `observed_schedule="off"` keeps `0 ps` across all `4` scheduled steps, while
  `observed_schedule="communicator"` at `800 Gbit/s` shifts step latency,
  request `TTFT`, and exact rational `TPOT` by `+0`, `+40,960`, `+61,440`, and
  `+71,680 ps` for `TP in {1, 2, 4, 8}`, and by `+61,760 ps` (`320 ps` `(4, 2)`
  `INT32` DP coordination `all_reduce` + `61,440 ps` `4,096 B` TP `all_reduce`)
  under combined `DP=2, TP=4` (`0 ps` residual).
- **`R3` (cross-node DP WQE projection + `2.0x` fabric scaling):**
  Under `DP=2, TP=8` (`dp_ranks=(0, 8)` across nodes, `tp_ranks=(0..7)`
  intra-node at `800 Gbit/s`), every scheduled step emits `4` RNIC WQE
  projections and shifts step latency, `TTFT`, and `TPOT` from `72,320 ps` at
  `400 Gbit/s` (`640 + 71,680`) to `72,960 ps` at `200 Gbit/s`
  (`1,280 + 71,680`, exact `2.0x` fabric-leg scaling).
- **`R4` (live SGLang signed `TTFT` and `TPOT` shifts):**
  With `project_communicator=False`, all `5` baseline cells (`comm_unset_off`
  and `tp{1,2,4,8}_off`) produce identical step latencies
  `[952_989_257, 953_024_365, 953_059_474, 953_094_582] ps` and identical
  `steps.jsonl` SHA-256 digests. Enabling `project_communicator=True` at
  `800 Gbit/s` shifts every step's `StepResult.step_latency_ps`, request `TTFT`,
  and request `TPOT` by exact `+0`, `+40,960`, `+61,440`, and `+71,680 ps` for
  `communicator_tp_size in {1, 2, 4, 8}` (`0 ps` residual).
- **`R5` (cross-frontend rate-halving linearity):**
  Halving `nvlink_rate_bps` from `800` to `400 Gbit/s` doubles the projected
  communicator `TTFT` and `TPOT` deltas by exact `2.0x` (`+81,920`, `+122,880`,
  and `+143,360 ps`) in both live vLLM and live SGLang.
- **`R6` (disabled compatibility preservation):**
  Disabled runs preserve `StepRecord` projections, `MirroredCall` sequences,
  zero-time `GroupCoordinatorEvent` timestamps, generated token sequences,
  completion order, and tracked SGLang fixture digests (`2049b0f6...`,
  `ac9e5452...`) byte for byte.

### Fatal Guards and Refusal Controls

All `6/6` fatal guards (`G1`..`G6`, covering `113` `check_completion_event_projection`-verified
steps and zero `SimGroupCoordinator` clock mutations) and all `8/8` refusal
controls (`C1`..`C8`) passed. Calibrated Python dispatch and synchronization
call surcharges remain owned by `VLLM-48` and `SGL-15` (`calibration_claim: false`).

## Reproduction

```bash
python examples/communicator_runtime_projection_v1/run_study.py \
  --run-dir "${SIMLLM_DATA_ROOT:?set SIMLLM_DATA_ROOT}/communicator_runtime_projection_v1/repro"
```
