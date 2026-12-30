# `gpu_concurrent_records_v1` Results (`COMP-13`)

## Provenance and Pre-Registration

- **Task closed:** `COMP-13` (`Completeness; P1; M` in [`docs/modules/compute.md`](../../docs/modules/compute.md))
- **Calibration claim:** `false` (offline `COMP-50` canonical concurrent task and estimate record schemas, content addressing, and deterministic replay verification; zero silicon timing fit or serving TTFT or TPOT claim)
- **Expectations-only freeze commits:** `e5db6285150a23b0fec2cbcc978656c11866a9ee` (froze `.gitattributes`, `expectations.json`, and `expectations.md` before any implementation existed) and pre-implementation prose fix `52d127fa` (removed a backtick-adjacent slash in `expectations.md` before implementation commit `fd07f2d3` and before any study execution; `expectations.json` untouched at `e5db6285...`)
- **Frozen `expectations.json` LF-normalized SHA-256:** `4e4cd5bc6b79afdfe185e46acd5376126f20edd68979425813bb3d10fc64f706` (unwidened and unedited across all runs)
- **External run history (all external run directories preserved untouched outside the checkout):**
  - `run1` (commit `fd07f2d3`, `results.json` SHA-256 `4a1eb03e4910e2c9a465a03a525d9ddb67cff07a4ee37d805bde2ae70bcfc391`): `fatal_guards=6/6`, `exact_oracles=4/5`, `prospective_behavioral=5/5`, `refusal_controls=6/6`. Exposed Finding `F1` on one sub-field of `E2`: `g2_zero_compute_visits` observed `[0, 0, 0, 10, 10]` against the pre-registered `[0, 0, 0, 7, 7]` (see Finding `F1` below).
  - `run2` (commit `8ac9cb50`, `results.json` SHA-256 `cf968d7869551d5e387ec597d27ff1ce0d1408e4d052b5de6ac7a0661061e56e`, tracked copy at [`results.json`](results.json)): **`VERDICT: NONVOID`**, keeping `expectations.json` unwidened (`exact_oracles=4/5` with `F1` ledgered on `E2`, plus `post_specified=1/1` on `PS1` in a separate class never summed, `fatal_guards=6/6`, `prospective_behavioral=5/5`, `refusal_controls=6/6`).

## Reproduction

```bash
python3 examples/gpu_concurrent_records_v1/run_study.py --output-dir ../simllm_comp13_repro
```

## Unscored Fatal Guards (`6/6` held)

| Guard ID | Contract | Observed | Held |
|---|---|---|---|
| `G1_expectations_sha256_freeze_ancestry_and_external_clean_worktree` | `expectations.json` SHA-256 equals `4e4cd5bc...`, freeze commit `e5db6285...` is an ancestor of `HEAD` and the last commit touching `expectations.json`, `--output-dir` lies outside the checkout, worktree is clean before and after | `ancestor_rc=0`, `clean_worktree=true`, `allow_dirty=false`, `last_expectations_commit=e5db6285...` | `true` |
| `G2_canonical_bytes_zero_float_and_external_record_id` | All `28` `simllm-gpu-concurrent-input-v1` and `simllm-gpu-concurrent-output-v1` objects validate via `RecordObject.from_bytes`, `validate_typed_record`, and `validate_path` with zero floating-point tokens and external `record_id` digests | `validated_objects=28`, `zero_float_tokens=true`, `no_embedded_record_id=true`, `all_typed_valid=true` | `true` |
| `G3_five_visit_monotonicity_and_byte_request_conservation` | Every task satisfies `0 <= submitted_cycle <= eligible_cycle <= started_cycle <= finished_cycle <= completed_cycle`, `hbm_serviced_bytes == hbm_transacted_bytes`, and exact per-task-to-aggregate conservation of issued instructions, HBM bytes and requests, and NVLink bytes and requests | `monotonic_and_conserved=true` across all `14` suite pairs | `true` |
| `G4_legacy_gpu_model_artifact_v2_import_only_and_untouched` | `simllm/compute/gpu_model_io.py` retains LF SHA-256 `0d6f00a7...`, `GpuModelArtifact` v2 round-trips unchanged, and `simllm.calibration.validation.validate_path` rejects v2 outside `COMP-50` bundles | `gpu_model_io_lf_sha256=0d6f00a7...`, `v2_roundtrip_equal=true`, `v2_rejected_by_comp50=true` | `true` |
| `G5_accepted_legacy_csv_and_json_artifacts_byte_identical` | Accepted legacy artifacts (`gpu_service_model`, `gpu_task_mix`, `rnic_gpu_producer_v1`) match their frozen LF SHA-256 digests byte for byte | `5/5` legacy CSV digests exact | `true` |
| `G6_cross_process_canonical_determinism` | Two fresh child Python processes and the in-process runner emit identical input and output SHA-256 vectors across all `14` pairs | `cross_process_identical=true`, `pair_count=14` | `true` |

## Pre-Registered Exact Deterministic Oracles (`4/5` passed; `F1` ledgered on `E2`)

| Oracle ID | Pre-Registered Expectation | Observed | Passed |
|---|---|---|---|
| `E1_g1_issue_order_matrix_five_cells_exact` | 5 `mixed_makespan_v1` `G1` cells match `duration_cycles = [329, 329, 329, 328, 328]`, `duration_ps = [329000, 329000, 329000, 328000, 328000]`, HBM `2048 B` (`32` requests), NVLink `2048 B` (`32` requests), `started_cycle == 0` | `[329, 329, 329, 328, 328]` cycles, `[329000, 329000, 329000, 328000, 328000] ps`, HBM and NVLink bytes and requests exact | `true` |
| `E2_g2_residency_serialization_and_backfill_exact` | `G2_half`: compute `[0,0,0,14,14]`, memory `[0,0,14,243,243]` (`243` cycles); `G2_zero`: compute `[0,0,0,7,7]`, memory `[0,0,0,133,133]` (`133` cycles) | `G2_half` `[0,0,0,14,14]` and `[0,0,14,243,243]` (`243` cycles); `G2_zero` memory `[0,0,0,133,133]` (`133` cycles) and compute `[0,0,0,10,10]` (Finding `F1`) | `false` |
| `E3_rnic_producer_coupling_five_visit_projection_exact` | All 6 active `rnic_gpu_producer_v1` cells match `RnicProducerCoupling` five-visit tuples and delays (`0, 0, +20` on `cpu_proxy`; `0, 0, +23` on `gpu_initiated`) | All 6 five-visit tuples and delays exact; `rnic_producer_coupling_link_match=true` | `true` |
| `E4_distinct_five_visit_epochs_nonzero_submitted_eligible_and_completed` | Staggered `gpu_initiated` producer behind full-SM background preserves five strictly increasing visits `[4, 10, 32, 39, 45]` | `producer_visits=[4, 10, 32, 39, 45]`, `strictly_increasing=true` | `true` |
| `E5_seed_a100_and_h100_nccl_ring_concurrent_roundtrip_exact` | Built-in `A100` (`1590002985131393 / 1099511627776` B per cycle) and `H100` (`7441139299090101 / 4398046511104` B per cycle) seed profiles with `NCCL` ring tasks round-trip losslessly with `decoded_architecture == original_architecture` and `0`-cycle replay parity | `a100_architecture_equal=true` (`3193` cycles), `h100_architecture_equal=true` (`3223` cycles), both estimates equal | `true` |

### Finding `F1` and Post-Specified Check (`1/1` passed, kept in a separate register)

In `E2`, `expectations.json` pre-registered `g2_zero_compute_visits` as `[0, 0, 0, 7, 7]` by substituting `mixed_makespan_v1`'s isolated single-task constant `FROZEN_ZERO_COMPUTE_ISOLATED_CYCLES = 7` (4 compute warps per SM alone across 4 warp schedulers: issue cycles `0..3` plus 4-cycle ALU latency = `7`). When `compute` (`shared_bytes = 0`, 4 warps per SM) co-resides at cycle `0` with `memory` (`shared_bytes = 0`, 4 warps per SM), 8 resident warps share the SM's 4 `LOOSE_ROUND_ROBIN` warp schedulers, so `compute` warps issue `pc 0..3` on even cycles `0, 2, 4, 6` while `memory` warps issue on odd cycles `1, 3, 5, 7`; `compute`'s final ALU instruction completes at `6 + 4 = 10` cycles (`[0, 0, 0, 10, 10]`). Rather than editing `expectations.json` post-run, `E2` remains `4/5` in the pre-registered exact-oracle register and `PS1` verifies `0`-cycle parity against `SmSchedulerModel.estimate_concurrent` separately:

| Post-Specified ID | Contract | Observed | Passed |
|---|---|---|---|
| `PS1_g2_zero_round_robin_interleaved_compute_completion_10_cycles` | Isolated `compute` duration is `7` cycles, direct `SmSchedulerModel.estimate_concurrent` `g2_zero` compute completion is `10` cycles, and `GpuConcurrentOutputRecord` records `[0, 0, 0, 10, 10]` and `[0, 0, 0, 133, 133]` (`133` cycles total) | `isolated_compute_cycles=7`, `direct_scheduler_compute_completion_cycle=10`, `concurrent_compute_five_visits=[0, 0, 0, 10, 10]` | `true` |

## Prospective Behavioral Instances (`5/5` passed)

| Instance ID | Pre-Registered Relation | Observed | Passed |
|---|---|---|---|
| `B1_task_order_sensitivity_on_g1_issue_tie_and_distinct_sha256` | `[memory, network]` vs `[network, memory]` on `(4, 4)` produces distinct `input_record_sha256` and `output_record_sha256` digests and `+1` cycle makespan (`329` vs `328`) | `distinct_input_sha256=true`, `distinct_output_sha256=true`, `329` vs `328` cycles | `true` |
| `B2_producer_last_vs_producer_first_order_reverses_saturated_delay` | Saturated `[background, producer]` starts at `32` and finishes at `36` (`cpu_proxy`, `+20` delay) and `39` (`gpu_initiated`, `+23` delay); `[producer, background]` starts at `0` and finishes at `4` and `7` (`0` delay); cross-order replay validation is rejected | `32 -> 36, 39` vs `0 -> 4, 7`, `cross_order_rejected=true` | `true` |
| `B3_coalesced_vs_uncoalesced_requested_vs_transacted_byte_separation` | Sector widths `[16, 32, 64, 128] B` at fixed `requested_bytes=16 B` (`32` loads) hold `hbm_requested_bytes = 512` and `hbm_request_instructions = 32` while `hbm_transacted_bytes` scales `[512, 1024, 2048, 4096]` and duration grows monotonically | `requested=[512, 512, 512, 512]`, `requests=[32, 32, 32, 32]`, `transacted=[512, 1024, 2048, 4096]`, `durations=[129, 129, 134, 165]` cycles | `true` |
| `B4_three_way_compute_memory_nccl_nvlink_contention_decomposition` | 3-way `[compute, hbm_stream, nccl_ring]` replay stays within `[max(isolated), sum(isolated)]`, attributes all `1,536 B` NVLink traffic to `nccl_ring`, sums HBM traffic across `hbm_stream + nccl_ring`, and preserves `MixedMakespanForm` across `ObjectStore` round-trip | `concurrent=371` cycles inside `[370, 509]`, `hbm=[0, 2048, 1536]`, `nvlink=[0, 0, 1536]`, `decomposition_preserved=true` | `true` |
| `B5_evidence_manifest_closure_over_multi_cell_concurrent_suite` | `28` canonical `RecordObject`s (`14` input + `14` output) pass `validate_manifest_closure` (`RecordIntent.EVIDENCE`) with every input ordered before its dependent output in `dependency_order` | `total_objects=28`, `input_count=14`, `output_count=14`, `inputs_precede_outputs=true` | `true` |

## Fail-Closed Refusal Controls (`6/6` passed)

| Refusal ID | Negative Stimulus | Observed | Passed |
|---|---|---|---|
| `R1_reordered_output_tasks_refused` | Permuting `output.tasks` relative to `input.tasks` | `validate_concurrent_replay` raises `ValueError` (`task order mismatch`) | `true` |
| `R2_non_monotonic_five_visit_times_refused` | Violating any of the 4 adjacent inequalities in `submitted <= eligible <= started <= finished <= completed` | `GpuConcurrentTaskVisitRecord.from_obj` raises `ValueError` on all 4 boundaries | `true` |
| `R3_tampered_replay_cycles_bytes_or_request_counts_refused` | Mutating `input_record_sha256`, `started_cycle`, `duration_ps`, `scheduler_stall_cycles`, `hbm_transacted_bytes`, or `nvlink_request_instructions` | Rejected by `GpuConcurrentOutputRecord.from_obj` or `validate_concurrent_replay` | `true` |
| `R4_float_or_embedded_record_id_or_noncanonical_json_refused` | Injecting binary float token `0.5`, embedded `record_id`, unreduced `ExactRate(2, 4)`, or trailing newline | Rejected by `RecordObject` or `validate_path` | `true` |
| `R5_manifest_missing_input_or_cycle_refused` | `ObjectManifest` referencing an output root without its parent `input_record_sha256` | Rejected by `validate_manifest_closure` (`ManifestError`) | `true` |
| `R6_legacy_v2_artifact_rejected_by_comp50_typed_validator` | Passing `simllm-gpu-model-artifact-v2` to `simllm.calibration.validation.validate_path` | Raises `CalibrationValidationError`, keeping `v2` import-only | `true` |

## Residual Accounting

- `COMP-13` closes completely with zero newly deferred task IDs. `COMP-50` continues to own the full offline calibration compiler, doctor, and release-packaging bundle workflow.
