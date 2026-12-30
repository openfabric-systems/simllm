# RNIC GPU CQ Consumer and Runner Callback Coupling v1 (`BACK-37`)

## Summary

**Status: `PASS` (`run1`, first execution, non-void, `calibration_claim: false`).**

This study closes `BACK-37` by connecting GPU-owned completion-queue polling and
its model-runner callback (`RnicProducerShape::GpuInitiated`) to explicitly
submitted work on `SmSchedulerModel`, joining compute-owned consumption timing
back to native `RnicCqConsumptionRecord` (`kRnicCqConsumptionRecordVersion = 2`)
by stable `(cqe_sequence, wqe_id)` identity without advancing CQE visibility or
WQE state independently of the native C++ RNIC authority, and projecting the
resulting completion timestamps through `CoarseDeviceRuntime`
(`RnicAuthorityMode.STRUCTURAL` `ComposedRnicSession`) into `CompletionEvent`,
`StepResult`, `TTFT`, and `TPOT` at `0 ps` residual across all `72` sweep cells.

Key surfaces delivered:

1. **Native C++ RNIC CQ-consumer projection (`simllm/backends/rnic`):**
   `RnicCqConsumerTaskLink`, `RnicCqConsumptionRecord` v2 (`poll_batch_id` and
   `std::optional<RnicCqConsumerTaskLink>`), `validateRnicCqConsumerTaskLink`,
   atomic linked `WorkQueue::pollCompletionQueue` and
   `RnicDevice::pollCompletionQueue` overloads (previewing visible CQEs and
   validating shape ownership, consumer ID, `(cqe_sequence, wqe_id)` identity,
   post-visibility monotonicity, and cross-poll-batch uniqueness before mutating
   any queue, timestamp, or ledger state), and defensive ledger invariants in
   `WorkQueue::validateInvariants()`.
2. **Compute-owned GPU CQ-poll and callback scheduling (`simllm.compute.rnic`):**
   `RNIC_CQ_CONSUMER_IMPLEMENTATION = "simllm-rnic-cq-consumer-v1"`,
   `RnicCqConsumerRequest`, `RnicCqConsumerTaskLink`,
   `RnicCqConsumptionScheduleEntry`, `RnicCqConsumerSchedule`,
   `RnicCqConsumerCoupling`, and `rnic_cq_consumer_task`. Only
   `RnicProducerShape.GPU_INITIATED` with `enabled=True` constructs and
   schedules the `1`-CTA `32`-thread `GpuTaskKind.NETWORK` trace (`cqe_count`
   dependent `64 B` HBM `LDG` CQE reads, `callback_alu_instructions` dependent
   `ALU` callback instructions, one `4 B` HBM `STG` callback flag write, and one
   ordered `CONTROL` release); `HOST_CPU_DRIVER`, `CPU_PROXY`, and
   `enabled=False` construct no GPU task, invoke no scheduler, draw zero random
   numbers, and preserve caller deadlines byte for byte.

## Chronology and Provenance

| Artifact / Commit | Digest / Hash | Notes |
|---|---|---|
| Base commit (`as_of_commit`) | `6ffd4e8ea4fd994c9a4d24accdfa39645662f088` | `12 / 12` audited C++ and Python source SHA-256 digests verified |
| Pure expectations-only freeze commit | `f85530e9cc2edd0e06cfaa60cbdbe9304de2bc7f` | `expectations.json`, `expectations.md`, `.gitattributes` only |
| `expectations.json` SHA-256 | `8d5ac51403bd4f18b7dd578c6df3d833c3415524c827e2bd1c9edcb0b37dae24` | Verified unchanged in `G1` |
| `expectations.md` SHA-256 | `bc59d6d0f6ea48df15fe00249dc4f6efef0087bbb1ab32990c7fad49eb4cbfbb` | Verified unchanged in `G1` |
| Implementation commit (`run_head`) | `97f45b5aa2d4208ead9c2791ac24d62815b2562a` | Native C++ + Python coupling + unit tests + study runner |
| Live regenerated `BACK-20` `--study-csv` | `8f74c6fd92d012f2c70c1c2b09d6f49a4d99bcc35fd418a239f7b577777edbc7` | Byte-identical to `examples/rnic_submission_v1/results.csv` (`G3`) |
| Scored `run1` (`raw_observation.json`) | `a2ac5c34c7cf5695371371fa973bba4797b7c81448b84ef7decd43765fcb0d05` | Clean external first execution (`0` pre-scoring aborts) |
| Scored `run1` (`results.json`) | `eb3175f947c18a86e81e15b99633ada9f950bd3db4e48ba8583fe49d8708ddef` | `status: "PASS"` |

## Evidence Classes (Kept Separate, Never Summed)

- **Fatal guards:** `6 / 6` held (`HELD`, `13 / 13` Release `-Werror` native CTest executables passing, `12 / 12` frozen predecessor artifacts unchanged, live `BACK-20` CSV byte-identical, `0` random draws).
- **Prospective closed-form and behavioral relations:** `6 / 6` held (`R1` through `R6`, `72` sweep cells, `max_metric_residual_ps == 0`).
- **Refusal controls:** `10 / 10` held (`C1` through `C10`, atomic CQ occupancy and ledger preservation on every rejected call).

## Enabled `gpu_initiated` Closed-Form and End-to-End Metric Table (`12` Active GPU Cells)

Baseline caller poll offset is `16` cycles (`16,000 ps`) after native CQE
visibility on the `1 GHz` (`1,000 ps/cycle`) synthetic `SmSchedulerModel`
fixture (`H = 32` cycles background kernel completion, `100,000 ps` per-step
compute across `1` prefill + `2` decode steps):

| `cqe_count` | `callback_alu` | `sm_occupancy` | Task Cycles (`SmSchedulerModel`) | Effective Poll Cycle | Net Delay (ps) | Baseline `TTFT` / `TPOT` (ps) | Coupled `TTFT` / `TPOT` (ps) | Metric Residual (ps) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `1` | `2` | `idle` | `9` | `16` | `0` | `130,289` | `130,289` | `0` |
| `1` | `2` | `half` | `11` | `16` | `0` | `130,289` | `130,289` | `0` |
| `1` | `2` | `saturated` | `41` | `41` | `+25,000` | `130,289` | `155,289` | `0` |
| `1` | `6` | `idle` | `13` | `16` | `0` | `130,289` | `130,289` | `0` |
| `1` | `6` | `half` | `19` | `19` | `+3,000` | `130,289` | `133,289` | `0` |
| `1` | `6` | `saturated` | `45` | `45` | `+29,000` | `130,289` | `159,289` | `0` |
| `2` | `2` | `idle` | `12` | `16` | `0` | `143,306` | `143,306` | `0` |
| `2` | `2` | `half` | `15` | `16` | `0` | `143,306` | `143,306` | `0` |
| `2` | `2` | `saturated` | `44` | `44` | `+28,000` | `143,306` | `171,306` | `0` |
| `2` | `6` | `idle` | `16` | `16` | `0` | `143,306` | `143,306` | `0` |
| `2` | `6` | `half` | `23` | `23` | `+7,000` | `143,306` | `150,306` | `0` |
| `2` | `6` | `saturated` | `48` | `48` | `+32,000` | `143,306` | `175,306` | `0` |

All remaining `60` cells (`36` `coupling == disabled` cells and `24`
`coupling == enabled` `host_cpu_driver` and `cpu_proxy` cells) constructed zero
GPU CQ-consumer tasks, drew zero random numbers, left native `visible_at_ps`
unchanged (`25,083 ps` for CQE 1 and `27,306 ps` for CQE 2 on `gpu_initiated`),
and shifted `CompletionEvent`, `StepResult.step_latency_ps`, `TTFT`, and `TPOT`
by `0 ps`.

## Refusal Controls (`10 / 10` Held)

- **`C1` / `C2`:** `HostCpuDriver` and `CpuProxy` atomically reject GPU CQ
  consumer task links (`std::invalid_argument`) while preserving visible CQEs
  and an empty consumption ledger.
- **`C3`:** Wrong GPU consumer owner ID (`9999 != 7303`) rejected atomically.
- **`C4` / `C5`:** Mismatched `cqe_sequence` (`99 != 1`) and mismatched `wqe_id`
  (`99 != 1`) against the head visible `CompletionEntry` rejected atomically.
- **`C6`:** Pre-visibility task submission (`submitted_at_ps < visible_at_ps`)
  rejected atomically.
- **`C7`:** Non-monotonic task-link timestamps (`started_at_ps > finished_at_ps`)
  rejected atomically.
- **`C8`:** Reusing a linked `task_id` across distinct `pollCompletionQueue`
  batches rejected atomically on the public path (`std::invalid_argument`), and
  fault-injected cross-poll-batch task reuse rejected by
  `validateInvariants()` (`std::logic_error`).
- **`C9`:** Link-count mismatch against visible polled CQEs (`max_entries = 2`
  with `2` visible CQEs and `1` link) rejected atomically.
- **`C10`:** Enabled Python `RnicCqConsumerCoupling` without a
  `SmSchedulerModel` raises `ValueError` for `GPU_INITIATED` requests.

## Reproduction

```bash
PYTHONPATH=. python3 examples/rnic_gpu_cq_consumer_v1/run_study.py \
  --run-dir "${SIMLLM_DATA_ROOT}/rnic_gpu_cq_consumer_v1/run"
```
