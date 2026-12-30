# Communicator Runtime Projection v1 Expectations (`VLLM-19` and `SGL-13`)

This expectations-only freeze predates `CollectivePlan` expansion for
`all-gather`, `broadcast`, `send` and `recv`, `CommunicatorRuntimeStepSink`,
vLLM `OBSERVED_SCHEDULE_COMMUNICATOR`, SGLang
`SimWorkerConfig.project_communicator`, unit tests, the study runner and every
scored execution. Accepted `VLLM-13`, `VLLM-14`, `VLLM-20`, `SGL-11` and
`SGL-14` artifacts and tracked SGLang JSONL fixtures remain read-only
baselines.

## Question

Can every `CollectiveWork` emitted by the simulated vLLM and SGLang
`SimGroupCoordinator` surfaces (`all_reduce`, `all_gather` including SGLang's
`output_tensor_list` overload, `broadcast`, `send`, and `recv`) project through
the single `CoarseDeviceRuntime` (`CORE-4`) and `CompletionReducer` (`CORE-5`)
authority into `CompletionEvent`, `StepResult`, `TTFT`, and `TPOT` with exact
closed-form signed deltas, while keeping `SimGroupCoordinator` itself strictly
zero-time and preserving every accepted `VLLM-13` and SGLang worker timestamp,
token, record byte, sidecar event, and completion order when projection is
disabled?

## Single Timing Authority Contract

`SimGroupCoordinator` never advances `VirtualClock` or computes communication
durations in parallel with the device runtime. Each coordinator call records its
immutable `GroupCoordinatorEvent` at the step's starting `clock.now_ps`. When
communicator runtime projection is enabled (`observed_schedule="communicator"`
in vLLM or `project_communicator=True` in SGLang), the step's recorded
`GroupCoordinatorEvent.work` payloads lower to `ExecutionOperation` nodes with
traffic-owned `CollectivePlan` instances, execute on one `CoarseDeviceRuntime`
(verified by `check_completion_event_projection`), reduce to `StepResult` via
`CompletionReducer`, and advance the adapter's sole `VirtualClock` once at step
settlement.

## Frozen Closed Forms and Fixed-Workload Signed Relations

For link serialization $\tau(B, R) = \lceil 8 B \cdot 10^{12} / R \rceil$ ps
with zero launch, channel, and delivery surcharges:

- **`R1` (all five coordinator operations + SGLang `output_tensor_list`):**
  At $R_{\text{nv}} = 800\text{ Gbit/s}$ ($10\text{ ps/byte}$) and $P = 4,096\text{ B}$ across
  $W \in \{1, 2, 4, 8\}$:
  - `all_reduce` (`ring`): $2(W - 1)\tau(P / W, R) \in \{0, 40\,960, 61\,440, 71\,680\}\text{ ps}$;
  - `all_gather` (2-arg and 3-arg `output_tensor_list`, `ring`, per-rank slice $P$):
    $(W - 1)\tau(P, R) \in \{0, 40\,960, 122\,880, 286\,720\}\text{ ps}$;
  - `broadcast` (pipelined `ring` from `src`):
    $(W - 1)\tau(P, R) \in \{0, 40\,960, 122\,880, 286\,720\}\text{ ps}$;
  - `send` and `recv` (`p2p` to distinct peer): $\tau(P, R) = 40\,960\text{ ps}$
    for $W \ge 2$ (`0 ps` for singleton or zero-byte payloads).
- **`R2` (vLLM skeleton TP and DP+TP signed `TTFT` and `TPOT` shifts):**
  On the fixed `2`-request workload (`8` prompt tokens, `4` generated tokens)
  under `SimWorker` skeleton mode at $800\text{ Gbit/s}$, enabling
  `observed_schedule="communicator"` shifts per-step latency, single-step
  prefill `TTFT`, and decode `TPOT` from `0 ps` (`off`) by exact
  `+40,960 ps` ($W = 2$), `+61,440 ps` ($W = 4$), and `+71,680 ps` ($W = 8$),
  and by `+61,760 ps` under combined `DP=2, TP=4` (`+320 ps` `(4, 2)` `INT32`
  DP coordination `all_reduce` + `+61,440 ps` `4,096 B` TP `all_reduce`) at
  `0 ps` quantitative band residual.
- **`R3` (cross-node DP WQE projection + `2x` fabric scaling):**
  Under `DP=2, TP=8` (`dp_ranks=(0, 8)` across nodes, `tp_ranks=(0..7)`
  intra-node at `800 Gbit/s`), the cross-node DP `all_reduce` emits `4` RNIC
  WQE projections per step and shifts step latency, `TTFT`, and `TPOT` from
  `72,320 ps` at `400 Gbit/s` (`640 ps` fabric + `71,680 ps` NVLink) to
  `72,960 ps` at `200 Gbit/s` (`1,280 ps` fabric + `71,680 ps` NVLink, exact
  `2.0x` fabric-leg scaling).
- **`R4` (live SGLang `Scheduler` + `SimTpModelWorker` signed `TTFT` and `TPOT` shifts):**
  Driving the fixed `2`-request Granite MoE workload through a live in-process
  SGLang `Scheduler` and `SimTpModelWorker` (`communicator_tp_size in {2, 4, 8}`,
  `project_communicator=True`) shifts every step's `StepResult.step_latency_ps`,
  request `TTFT`, and request `TPOT` above the `project_communicator=False`
  provider baseline by the exact `4,096 B` TP `all_reduce` service (`+40,960`,
  `+61,440`, and `+71,680 ps` at `800 Gbit/s`, `0 ps` residual).
- **`R5` (cross-frontend rate-halving linearity):**
  Halving `nvlink_rate_bps` from `800` to `400 Gbit/s` doubles the projected
  communicator `TTFT` and `TPOT` deltas by exact `2.0x` (`0 ps` residual) in
  both vLLM (`SimWorker`) and live SGLang (`SimTpModelWorker`).
- **`R6` (exact disabled compatibility preservation):**
  With `observed_schedule="off"` in vLLM and `project_communicator=False` in
  SGLang, every `StepRecord`, `StepResult`, `MirroredCall`,
  `GroupCoordinatorEvent`, token sequence, completion order, and tracked SGLang
  fixture digest (`2049b0f6...`, `ac9e5452...`) is preserved byte for byte.

## Fatal Guards and Refusal Controls

Six fatal guards enforce freeze and predecessor digests, zero coordinator clock
mutation, per-step `check_completion_event_projection` verification, live token
and completion-order conservation across both frontends, and deterministic
zero-random-draw execution. Eight refusal controls verify fail-closed rejection
of misconfigured flags, missing observation sinks, unbound or mismatched clocks,
unsupported collective plans, and tampered `CompletionEvent` byte counts
(`calibration_claim: false`).
