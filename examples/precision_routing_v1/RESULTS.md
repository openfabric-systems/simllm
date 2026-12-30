# Precision routing v1 results (CORE-44)

Status: **PASS** (`CORE-44` closed).

## Chronology and frozen provenance

- Baseline `as_of_commit`: `3ace7def91c017908e579e90ab4aa48a535535ab`
- Expectations-only freeze commit:
  `eb63d2a989affb012795d368f9315bfc2c043a23` (`expectations.json` SHA-256
  `0a06f31a61f7fe9e89fe103aef739caff8448da6da8104d1b7b095c1417c0f8b`)
- Implementation commits:
  - `8d01bae8a94a89fddc21f4d9bcd5200e74a23411`: routed workload and framework
    seam spellings through `PrecisionConfig`, added `WorkloadSpec`,
    `RecordedStepSource`, `workload_level_for_sources`,
    `framework_level_for_surface`, `observe_component_precision`, and
    `resolve_precision_from_components`.
  - `2f5cc60007f72e1c6ce920bcd8a287af7b05d5dc`: let `HtsimStepSink` resolve
    `SIMLLM_HTSIM_RNIC` and `SIMLLM_TXT2BIN` from environment variables after
    `run1` exited before scoring on constructor keyword names (`run1` is
    retained unchanged).
- Scored `run2` (`results.json` SHA-256
  `015eb4cc256ea658e5134d0c601c2cc8f9e22a0699c31dee04c8c64999b52cf1`):
  **PASS** (`native_htsim_exercised: true`).

## Evidence summary by class (never summed)

| Evidence class | Held | Evaluated | Verdict |
|---|---:|---:|---|
| Fatal structural and byte-compatibility guards (`G1..G3`) | 3 | 3 | HELD |
| Exact-oracle component-derived provenance stamps (`T1..T4`, `0` explicit seam names) | 4 | 4 | HELD |
| Scored genuine-risk refusal families (`R_WORK_MIX` `3/3`, `R_SEAM_CONFLICT` `12/12`, `R_COMP_CONFLICT` `3/3`) | 18 | 18 | HELD |

## Observable workload and framework selectors and zero-override derivation

1. **Combined workload selector (`WorkloadSpec` and `workload_level_for_sources`):**
   - `TraceArrivals` paired with deterministic lengths (`FixedLengths`,
     `TraceLengths`) resolved to `WorkloadLevel.FIXED_TRACE`, while
     `PoissonArrivals` paired with `FixedLengths`, `TraceLengths`, or
     `LogNormalLengths` resolved to `WorkloadLevel.POISSON_ARRIVALS` (`5/5`
     declared legal cells), and caller-defined undeclared arrival or length
     sources resolved to `{}` (`2/2` partial-view cells).
   - All three stochastic-with-deterministic-trace combinations (`R_WORK_MIX`,
     `3/3`) raised `ValueError` with the exact frozen diagnostic rather than
     stamping sampled lengths as `'fixed-trace'`.
   - All four explicit workload disagreements (`WorkloadSpec` and
     `realize_generation_requests` across `'fixed-trace'` versus
     `'poisson-arrivals'`) raised `ValueError` with the exact
     `check_precision_selection` diagnostic before drawing from
     `PoissonArrivals` or `LogNormalLengths` (`rng_preserved_on_refusal: true`).
2. **Framework entry-point selectors (`RecordedStepSource`, `SimExecutor`, `SimWorker`, `SimTpModelWorker`, `SimWorkerConfig`, `sglang.plugin`):**
   - All four agreeing diagonal cells (`RecordedStepSource` -> `recorded-steps`,
     `SimExecutor` -> `executor-rpc`, `SimWorker` -> `model-runner`,
     `SimWorkerConfig` -> `model-runner`) accepted, while all eight off-diagonal
     seam disagreements raised `ValueError` with the exact
     `check_precision_selection` diagnostic before opening any JSONL file or
     spawning workers (`R_SEAM_CONFLICT` `12/12` combined with the `4` workload
     disagreements).
   - `SimExecutorConfig().selected_precision_levels()` retained its exact
     two-seam dictionary (`{"request_outcome": "fabricated", "dependency": "serial"}`),
     and `SimWorkerConfig` kept `precision_framework_level` out of
     `dataclasses.asdict`.
3. **Complete eight-seam derivation from run components (`T1..T4` and `R_COMP_CONFLICT`):**
   - `resolve_precision_from_components` derived all four complete eight-seam
     configurations purely from component tuples with zero explicit seam
     arguments, matching every frozen canonical JSON, `precision_sha256`, byte
     length, and `RunProvenance` SHA-256 to the byte:
     - `T1_recorded_structural`: `515` bytes, SHA-256
       `9eea24bf89de06325ee492cba345a22c0245c3a806bdd14da0fdbbd77871978d`
       (reproducing the `precision_surface_v1` reference stamp identically).
     - `T2_vllm_executor_full`: `559` bytes, SHA-256
       `b53e54b5fa052a6603855a494722aea481fdd10096932c0ed19dec4d536941cf`.
     - `T3_vllm_worker_fluid`: `525` bytes, SHA-256
       `8591bbc69f7d7d283320eac6e9acaa2ecf5eca7f1f5c0512a90eb35af9f1c71f`.
     - `T4_sglang_worker_loggopsim` (joining the tracked v2 SGLang framework
       trace through `SglReplayTokenSource` -> `framework-cpu-oracle`): `532`
       bytes, SHA-256
       `6b81690b04bd5fa38c815a29abb2e6635071a83f59c49baccacc670f3a5b176c`.
   - All three component-composition conflicts (`R_COMP_CONFLICT`, `3/3`:
     dual framework surfaces, dual contradicting `WorkloadSpec` objects, and
     fluid sink plus structural `CoarseDeviceRuntime`) raised `ValueError` with
     the exact frozen diagnostics.
4. **Byte-identity compatibility (`G3`):**
   - `WorkloadSpec.realize` produced identical `GenerationRequest` tuples to
     `realize_generation_requests` across deterministic and seeded
     Poisson/lognormal workloads.
   - `RecordedStepSource` produced identical `StepRecord` sequences to
     `step_records_from_jsonl` with zero `"precision"` field in `STEP_SCHEMA`.
   - Native `HtsimStepSink` runs with `precision=None` versus component-derived
     `PrecisionConfig` satisfied `assert_bypass_artifact_identity` across every
     GOAL, command-argument, completion, and `StepResult` byte class.
