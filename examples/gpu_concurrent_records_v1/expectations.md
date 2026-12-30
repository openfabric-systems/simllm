# `gpu_concurrent_records_v1` Pre-Registered Expectations (`COMP-13`)

## Scope and Non-Claims

This study pre-registers the validation gates, deterministic exact oracles,
prospective behavioral instances, and fail-closed refusal controls for
`COMP-13` (`Completeness; P1; M` in [`docs/modules/compute.md`](../../docs/modules/compute.md)):

1. Add narrow, content-addressed `COMP-50` canonical input and output records
   (`simllm-gpu-concurrent-input-v1` and `simllm-gpu-concurrent-output-v1`) for
   `GpuTask` tuples and `GpuConcurrentEstimate` outputs on `SmSchedulerModel`.
2. Preserve exact caller task order (never canonical-sorting tasks by kind or
   identifier), all five queue-visit cycle timestamps (`submitted_cycle`,
   `eligible_cycle`, `started_cycle`, `finished_cycle`, `completed_cycle`),
   requested and transacted HBM and NVLink bytes, HBM and NVLink request
   instruction counts, and deterministic replay validation.
3. Keep `simllm-gpu-model-artifact-v2` (`simllm/compute/gpu_model_io.py`)
   import-only and untouched byte for byte, and keep every accepted legacy study
   artifact byte-identical.

`calibration_claim` is `false`: this study validates the offline `COMP-50`
concurrent record grammar, content addressing, and deterministic replay
verification; it makes no silicon timing fit or serving TTFT/TPOT calibration
claim.

## Evidence Classes (Kept Strictly Separate, Never Summed)

- **Unscored fatal guards (`G1`..`G6`):** freeze commit ancestry and SHA-256
  lock, external clean-worktree execution, zero floating-point tokens and
  external `record_id` content identity under `simllm.calibration.canonical`,
  five-visit monotonicity and per-task-to-aggregate byte/request conservation,
  untouched `simllm/compute/gpu_model_io.py` (`0d6f00a7...`), byte-identical
  accepted legacy CSV artifacts, and cross-process canonical byte determinism.
- **Exact deterministic oracles (`E1`..`E5`):** exact integer cycle, picosecond,
  byte, request-instruction, and five-visit reproduction across the 5 `G1`
  issue-order cells, 2 `G2` residency/backfill cells, 6 `rnic_gpu_producer_v1`
  coupling cells, a strictly staggered 5-epoch (`4 < 10 < 32 < 39 < 45`) cell,
  and built-in `A100`/`H100` seed profiles with `NCCL` ring tasks.
- **Prospective behavioral instances (`B1`..`B5`):** `+1`-cycle `G1` task-order
  sensitivity with distinct input/output SHA-256s (`B1`), `+20/+23` vs `0`
  producer-last vs producer-first delay reversal and cross-order rejection
  (`B2`), requested-vs-transacted HBM byte separation across `16..128 B` sector
  widths (`B3`), 3-way `[compute, hbm_stream, nccl_ring]` HBM/NVLink attribution
  and `MixedMakespanForm` round-trip (`B4`), and 28-object `ObjectStore` +
  `ObjectManifest` (`RecordIntent.EVIDENCE`) dependency closure (`B5`).
- **Refusal controls (`R1`..`R6`):** task-order permutation refusal, all 4
  adjacent five-visit monotonicity boundary refusals, tampered cycle, byte, count,
  or digest replay refusal, float, embedded `record_id`, unreduced `ExactRate`,
  or non-canonical JSON refusal, broken manifest parent-input closure refusal, and
  `simllm-gpu-model-artifact-v2` rejection at the `COMP-50` canonical validator.
