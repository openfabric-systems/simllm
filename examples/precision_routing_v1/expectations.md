# Precision routing v1 expectations (CORE-44)

Frozen before modifying `simllm/core/precision.py`, `simllm/core/step.py`,
`simllm/workload/`, `simllm/adapters/vllm/`, or `simllm/adapters/sglang/`,
before writing the study runner or tests, and before executing any run. Every
digest and diagnostic in `expectations.json` is derived from the frozen
`simllm-precision-config-v1` and `simllm-run-provenance-v1` canonical rules
using standard-library SHA-256 and JSON serialization only.

## Claim boundary and source audit

`CORE-36` (`examples/precision_surface_v1`) introduced the eight-seam
`PrecisionConfig` contract (`workload`, `request_outcome`, `framework`,
`compute`, `dependency`, `locality`, `network`, `rnic_hardware`) and routed the
six seams that already had an observable component spelling, leaving two seams
registered as `CORE-44` (`docs/modules/core.md:1678-1685`):

1. **Workload seam:** callers construct arrival sources (`TraceArrivals`,
   `PoissonArrivals` in `simllm/workload/arrivals.py`) and length samplers
   (`FixedLengths`, `LogNormalLengths`, `TraceLengths` in
   `simllm/workload/lengths.py`) separately, with no combined selector object.
2. **Framework seam:** recorded replay (`step_records_from_jsonl` in
   `simllm/core/step.py`), vLLM executor RPC (`SimExecutor` in
   `simllm/adapters/vllm/executor.py`), the vLLM model-runner skeleton
   (`SimWorker` / `SimModelRunner` under `SIMLLM_VLLM_WORKER_MODE=skeleton` in
   `simllm/adapters/vllm/worker.py`), and the SGLang model-runner replacement
   (`SimTpModelWorker`, `SimModelRunnerStub`, `SimWorkerConfig`, and
   `simllm/adapters/sglang/plugin.py` under `SIMLLM_SGLANG_ENABLE=1`) expose no
   observable `FrameworkLevel` selector, so a run cannot derive `workload` or
   `framework` from its own components and must pass both levels by hand.

 Note why `SimExecutorConfig.selected_precision_levels()` itself omits
`framework`: `SimExecutorConfig` is shared between `SimExecutor`
(`executor-rpc`) and `SimWorker` (`model-runner`), and
`tests/test_precision_surface.py:704-729` locks its two-seam dictionary
(`request_outcome` and `dependency`). The framework selector belongs on the
entry-point surfaces themselves, leaving `SimExecutorConfig` unchanged.

## Frozen observable selectors and component-composition contract

1. **Workload source attributes and `WorkloadSpec` (`simllm.workload`, `simllm.core.precision`):**
   - `WORKLOAD_ARRIVAL_LEVEL_ATTRIBUTE = "precision_workload_level"`:
     `TraceArrivals` declares `WorkloadLevel.FIXED_TRACE`; `PoissonArrivals`
     declares `WorkloadLevel.POISSON_ARRIVALS`; caller-defined arrival objects
     that omit the attribute resolve to `None`.
   - `WORKLOAD_LENGTH_MODE_ATTRIBUTE = "precision_length_mode"`:
     `FixedLengths` and `TraceLengths` declare `"deterministic"`;
     `LogNormalLengths` declares `"sampled"`; caller-defined length objects
     that omit the attribute resolve to `None`.
   - `workload_level_for_sources(arrivals, prompt_lengths=None, output_lengths=None)`:
     - `TraceArrivals` paired with deterministic prompt and output lengths
       (`FixedLengths` or `TraceLengths`) resolves to
       `WorkloadLevel.FIXED_TRACE`.
     - `TraceArrivals` paired with any `"sampled"` length source
       (`LogNormalLengths`) raises `ValueError` with the exact diagnostic:
       `workload: deterministic 'fixed-trace' arrivals cannot combine with sampled length distributions; use deterministic lengths or 'poisson-arrivals'`.
     - `PoissonArrivals` paired with deterministic or sampled length sources
       (`FixedLengths`, `TraceLengths`, `LogNormalLengths`) resolves to
       `WorkloadLevel.POISSON_ARRIVALS`, matching `docs/README_PRO.md:261`
       (`Poisson arrivals, lognormal or trace lengths`).
     - Any tuple with an undeclared custom arrival or length source returns
       `None`, neither claiming nor refusing an unobserved seam.
   - `WorkloadSpec` combines `arrivals`, `prompt_lengths`, `output_lengths`,
     optional `prompt_builder`, and optional `precision: PrecisionConfig | None`,
     validates `selected_precision_levels` through
     `check_precision_selection(..., selection_source="WorkloadSpec")`, and
     realizes requests identically to `realize_generation_requests`.
   - `realize_generation_requests` accepts optional keyword-only
     `precision: PrecisionConfig | None = None` and checks it through
     `check_precision_selection(..., selection_source="realize_generation_requests")`
     before drawing from `arrivals` or `lengths` (so a refused call leaves RNG
     state untouched).

2. **Framework entry-point attributes (`simllm.core.step`, `simllm.adapters.vllm`, `simllm.adapters.sglang`):**
   - `FRAMEWORK_LEVEL_ATTRIBUTE = "precision_framework_level"` and
     `framework_level_for_surface(surface) -> FrameworkLevel | None`.
   - `RecordedStepSource` (`simllm/core/step.py`) declares
     `FrameworkLevel.RECORDED_STEPS` and checks optional `precision` through
     `check_precision_selection(..., selection_source="RecordedStepSource")`
     before opening a path; `step_records_from_jsonl` likewise accepts optional
     `precision` (`selection_source="step_records_from_jsonl"`).
   - `SimExecutor` declares `FrameworkLevel.EXECUTOR_RPC` and routes optional
     `precision` (direct or via `configure(precision=...)`) through
     `check_precision_selection(..., selection_source="SimExecutor")`.
   - `SimWorker` and `SimModelRunner` declare `FrameworkLevel.MODEL_RUNNER` and
     route optional `precision` through
     `check_precision_selection(..., selection_source="SimWorker")`.
   - `SimWorkerConfig`, `SimTpModelWorker`, and `SimModelRunnerStub` declare
     `FrameworkLevel.MODEL_RUNNER` (`selection_source="SimWorkerConfig"` or
     `"SimTpModelWorker"`), `SglReplayTokenSource` exposes
     `RequestOutcomeLevel.PREPLAY_ORACLE` on v1 traces and
     `RequestOutcomeLevel.FRAMEWORK_CPU_ORACLE` on v2 framework-oracle traces,
     and `simllm.adapters.sglang.plugin.selected_plugin_precision_levels`
     resolves `SIMLLM_SGLANG_ENABLE=1` to `FrameworkLevel.MODEL_RUNNER` and
     `SIMLLM_SGLANG_ORACLE_CAPTURE=1` to
     `RequestOutcomeLevel.FRAMEWORK_CPU_ORACLE` (`selection_source="sglang.plugin"`).

3. **Run-level derivation from components (`observe_component_precision`, `resolve_precision_from_components`):**
   - Given a run's own component objects (`WorkloadSpec`, framework entry
     surface, step-sink config or compute provider, and runtime or RNIC config),
     `resolve_precision_from_components(*components, precision=None)` derives
     every observed seam without explicit `workload=` or `framework=` keyword
     overrides, refuses cross-component seam conflicts (`ValueError`), refuses
     component-versus-`PrecisionConfig` conflicts (`ValueError`), and completes
     any genuinely absent seam via `resolve_precision_config`.

## Evidence classes (strictly separate, never summed)

### 1. Fatal structural and byte-compatibility guards (unscored; any failure voids the run)

- `G1`: clean repository provenance and zero output inside the repository tree
  during `--run`.
- `G2`: all legal acceptances across the workload combination matrix (`7` legal
  cells including `2` undeclared partial-view cells returning `{}`), the
  framework entry-point diagonal (`4` legal cells), and SGLang plugin gating
  (`inactive`, `SIMLLM_SGLANG_ENABLE=1`, `SIMLLM_SGLANG_ORACLE_CAPTURE=1`).
- `G3`: exact byte-identity of every migrated spelling when `precision=None`
  versus an agreeing `PrecisionConfig`:
  - `WorkloadSpec.realize` and `realize_generation_requests` emit identical
    `GenerationRequest` tuples across deterministic and seeded Poisson/lognormal
    workloads (`0` token, timestamp, or RNG-draw difference).
  - `RecordedStepSource` and `step_records_from_jsonl` emit identical
    `StepRecord` streams (`step_record_to_json` bytes unchanged, no `"precision"`
    field in `STEP_SCHEMA`).
  - `SimExecutorConfig().selected_precision_levels()` retains its exact two-key
    dict (`{"request_outcome": "fabricated", "dependency": "serial"}`), and
    `BypassArtifacts` across `HtsimStepSink`, `HtsimRnicConfig`, and
    `CoarseDeviceRuntime` remain byte-identical under component-derived
    `PrecisionConfig`.
  - The frozen 515-byte `precision_surface_v1` provenance stamp
    (`9eea24bf89de06325ee492cba345a22c0245c3a806bdd14da0fdbbd77871978d`) is
    reproduced identically.

### 2. Exact-oracle component-derived stamp rows (`4` rows, unscored exact oracle)

- `T1_recorded_structural`, `T2_vllm_executor_full`, `T3_vllm_worker_fluid`, and
  `T4_sglang_worker_loggopsim`: `resolve_precision_from_components` derives all
  eight seams solely from the run's component objects (`0` explicit seam names)
  and matches the frozen `PrecisionConfig` JSON, `precision_sha256`, byte length
  (`515`, `559`, `525`, `532` bytes), and `RunProvenance` SHA-256 in
  `expectations.json` to the byte.

### 3. Scored genuine-risk refusal families (`18` instances across `3` families, evaluated before fatal oracle checks)

A permissive selector or router that failed to reject incompatible combinations
or seam disagreements would accept these cells and reach the observation point
without tripping `G1..G3`:

- **Family `R_WORK_MIX` (`3` instances):** `TraceArrivals` paired with
  `(LogNormalLengths, LogNormalLengths)`, `(FixedLengths, LogNormalLengths)`, or
  `(LogNormalLengths, FixedLengths)` raises `ValueError` with the exact frozen
  diagnostic rather than stamping stochastic lengths as `'fixed-trace'`.
- **Family `R_SEAM_CONFLICT` (`12` instances):** `4` workload disagreements
  (`WorkloadSpec` and `realize_generation_requests` across `'fixed-trace'` vs
  `'poisson-arrivals'`, leaving RNG state un-advanced and opening zero files)
  plus `8` off-diagonal framework disagreements across `RecordedStepSource`,
  `SimExecutor`, `SimWorker`, and `SimWorkerConfig` raise `ValueError` with the
  exact frozen `check_precision_selection` diagnostic before touching disk or
  spawning workers.
- **Family `R_COMP_CONFLICT` (`3` instances):** `resolve_precision_from_components`
  refuses (a) two framework surfaces in one run (`RecordedStepSource` +
  `SimExecutor`), (b) two contradicting `WorkloadSpec` objects in one run
  (`fixed-trace` + `poisson-arrivals`), and (c) `HtsimStepSinkConfig(profile="rnic-nn-fluid")`
  composed with structural `CoarseDeviceRuntime` (the `precision_surface_v1`
  cross-seam rule reached purely via component derivation).

## Physical sanity

As in `examples/precision_surface_v1`, `CORE-44` routes and validates existing
seam selections without changing any modeled service time, queue discipline,
packet schedule, or byte count. First-principles timing floors and ceilings are
therefore not applicable; the fatal `BypassArtifacts` and `GenerationRequest`
byte-identity guards verify that zero modeled timings or request plans moved.
