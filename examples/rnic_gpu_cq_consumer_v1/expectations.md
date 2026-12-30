# RNIC GPU CQ consumer and runner callback coupling v1 expectations

This is the expectations-only freeze for `BACK-37`. It predates the native
`RnicCqConsumerTaskLink` projection, linked `pollCompletionQueue` validation,
Python `RnicCqConsumerCoupling` and callback task builder, `DeviceRuntime`
projection to `CompletionEvent`, `StepResult`, `TTFT` and `TPOT`, unit tests,
study harness and every scored run. Accepted `BACK-20` and `BACK-27` artifacts
remain read-only baselines.

## Question

Can GPU-owned completion-queue polling and its model-runner callback execute as
explicitly submitted work on `SmSchedulerModel`, join back to
`RnicCqConsumptionRecord` by stable `(cqe_sequence, wqe_id)` identity without
advancing CQE visibility or WQE state independently of the native RNIC
authority, project the resulting completion timing end to end into
`CompletionEvent`, `StepResult`, `TTFT` and `TPOT`, and preserve every
`BACK-20` row, predecessor byte and random draw under `host_cpu_driver`,
`cpu_proxy` and the explicit caller-timestamp bypass?

## Ownership boundary and single CQE lifecycle authority

From `BACK-20`, the three submission profiles establish distinct CQ consumers:

- `host_cpu_driver`: `cq_consumer` is `HostCpuDriver` on host pinned memory;
- `cpu_proxy`: `descriptor_writer` is `Gpu`, while `cq_consumer` is `CpuProxy`
  on host pinned memory;
- `gpu_initiated`: both `producer` and `cq_consumer` are `Gpu` (`cq_endpoint ==
  GpuMemory`, configured consumer ID `7303`).

Only `gpu_initiated` owns a GPU CQ consumer. The native C++ RNIC remains the
sole mutable authority for WQE state, `cqe_visible_at_ps`, `cq_` occupancy and
SQ reclamation. Compute schedules the GPU CQ-poll + runner-callback task only
after the native RNIC publishes CQE visibility (`submitted_at_ps >=
cqe.visible_at_ps`), and linked `pollCompletionQueue` validates every
`RnicCqConsumerTaskLink` against the live visible `CompletionEntry` before
mutating CQ, WQE or ledger state.

## Frozen 72-cell matrix and closed-form relations

The study crosses `coupling in {disabled, enabled}`,
`producer_shape in {host_cpu_driver, cpu_proxy, gpu_initiated}`,
`cqe_count in {1, 2}`, `callback_alu_instructions in {2, 6}`, and
`sm_occupancy in {idle, half, saturated}` (`72` cells total) on the synthetic
`1 GHz` (`1,000` ps per cycle) `SmSchedulerModel` fixture inherited from
`BACK-27` (`H = 32` cycles background kernel completion, `16` cycles baseline
caller poll offset after CQE visibility).

For `gpu_initiated` with `coupling == enabled`, the GPU consumer task issues
`cqe_count` dependent `64`-byte HBM `LDG` CQE reads, `callback_alu_instructions`
dependent `ALU` callback instructions, one `4`-byte HBM `STG` callback
completion-flag write, and one ordered `CONTROL` release instruction
(`cqe_count + callback_alu_instructions + 2` instructions and `64 * cqe_count +
4` HBM bytes, `0` NVLink bytes):

- `R1` (idle closed form): `C_idle = 3 * cqe_count + callback_alu + 4` cycles
  (`9`, `13`, `12` and `16` cycles across `(1,2)`, `(1,6)`, `(2,2)` and
  `(2,6)`), all within the `16`-cycle caller slack (`0` ps shift).
- `R2` (half-occupancy issue sharing): `C_half` equals `11`, `19`, `15` and
  `23` cycles, pushing `(1, 6)` and `(2, 6)` past the `16`-cycle caller slack
  by exactly `+3,000` ps and `+7,000` ps.
- `R3` (saturated residency delay): full-SM residency delays admission until
  cycle `32`, so `C_saturated = 32 + C_idle` (`41`, `45`, `44` and `48`
  cycles), shifting consumption past the `16`-cycle baseline by `+25,000`,
  `+29,000`, `+28,000` and `+32,000` ps.
- `R4` (stable CQE join and authority preservation): every native
  `RnicCqConsumptionRecord` carries the exact `(cqe_sequence, wqe_id)` link,
  configured GPU consumer `7303`, monotonic timestamps beginning at or after
  `visible_at_ps`, and unchanged `visible_at_ps` across all `72` cells.
- `R5` (end-to-end metric projection): projecting one 3-step request (`1`
  prefill + `2` decode steps) through `DeviceRuntime` (`RnicAuthorityMode.STRUCTURAL`)
  shifts every step's collective `CompletionEvent`, `StepResult.step_latency_ps`,
  request `TTFT` and request `TPOT` by the exact per-step CQ consumption delay
  at `0` ps residual.
- `R6` (disabled and non-GPU consumer preservation): all `36` `disabled` cells
  and all `24` `enabled` `host_cpu_driver` and `cpu_proxy` cells invoke no GPU
  consumer task, draw zero random numbers, shift timestamps by `0` ps, and
  reproduce the accepted `BACK-20` study CSV (`8f74c6fd...`) and all `12`
  frozen predecessor artifacts byte for byte.

## Fatal guards and refusal controls

Six fatal guards enforce freeze digests, `12` predecessor SHA-256 locks, live
`BACK-20` CSV regeneration, `100%` `-Werror` Release CTest execution, native
RNIC CQE authority invariants, and `CompletionEvent` authority checks. Ten
directed C++ and Python refusal controls verify atomic rejection of host-CPU
and CPU-proxy GPU consumer links, wrong GPU consumer IDs, `cqe_sequence` or
`wqe_id` mismatches, pre-visibility consumption attempts, non-monotonic
timestamps, duplicate `(task_id, cqe_sequence)` links (both public path and
fault-injected invariant validation), link-count mismatches against visible
CQEs, and missing Python schedulers. This synthetic mechanism qualification
makes no silicon calibration claim (`calibration_claim: false`).
