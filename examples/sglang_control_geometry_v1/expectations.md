# SGLang control-cell geometry alignment v1: pre-registered expectations (SGL-25)

Status: **EXPECTATIONS_ONLY** (committed before `configure(..., dims=...)` and
`run_study.py` exist).

## Claim and identifying observables

In `examples/sglang_end_to_end_v1`, the four `HtsimStepSink` cells (`ep8-400g`,
`ep8-200g`, `ep8-100g`, `ep4-400g`) price compute on the declared 2-byte
per-rank MoE geometry (`local_num_experts = 4` at `EP=8`, `553,654,272` resident
weight bytes including the LM head; `local_num_experts = 8` at `EP=4`,
`855,644,160` resident weight bytes). Its sink-free `control-nosink` cell passes
`step_sink=None` with no worker geometry hook, so `SimTpModelWorker` falls back
to `model_dims_from_sglang`, which sees the CPU smoke runner's
`dtype="float32"` (`dtype_bytes = 4`) and all `32` experts resident
(`5,335,166,976` resident weight bytes). That `9.636x` resident-weight gap
inflates each sink-free step from `98.94 us` to `952.85 us`, collapsing the
control cell to `16` scheduler steps (`15.255 ms` makespan) below `ep8-100g`
(`21` steps) and inverting the direction of removing fabric latency.

`SGL-25` adds an explicit `dims: ModelDims | None = None` override hook to
`simllm.adapters.sglang.worker.configure` (cleared by `reset_configuration` and
checked for consistency against `SimWorkerConfig.model_dims_override` and any
`step_sink` that exposes `.dims`) so sink-free control cells and sink cells can
declare and report identical per-rank `ModelDims` and resident weight bytes
while preserving all accepted sink-cell behavior and artifacts byte for byte.

## Frozen setup

- Baseline repository commit: `0e68b7d3e809c545900e31d9928aa3654e8d6df9`
- Pinned SGLang commit: `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3`
  (`0.5.19.dev345+gbfeae4e79`, Python `3.10.18`)
- Model snapshot: `ibm-granite/granite-3.0-1b-a400m-instruct` at
  `ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445` (`config.json` SHA-256
  `ca4bb3a5c1bdef988ab413e0d731640446da65316e4ed16de3666cd96ecc3a0b`)
- Routing authority:
  `examples/sglang_composed_deployment_v1/fixtures/routing-trace.jsonl`
  (`simllm-preplay-trace-v2`, SHA-256
  `da0096b696564f365003d11565f4cbc5bed33ab47f7236c52b3ca7c989fd4982`)
- Workload and compute envelope: identical to `examples/sglang_end_to_end_v1`
  (`p0..p3`, `8` prompt tokens each, `12` generated tokens, `1 ms` arrival
  spacing, `chunked_prefill_size = -1`, `RooflineProvider(0.7)` on
  `GPU_ENVELOPES["b100"]`, `HostInitiationModel.ideal()`, `rnic-nn-fluid`).

## Evidence classes (evaluated separately, never summed)

### Fatal guards (`6` guards, `G1..G6`, unscored)

- **G1 (Provenance and accepted-study lock):** `expectations.json` SHA-256,
  freeze-commit ancestry, clean worktree, pinned SGLang commit and package
  version, model `config.json` SHA-256, routing-trace SHA-256, and all three
  tracked `examples/sglang_end_to_end_v1` file SHA-256 digests match.
- **G2 (In-process closed-loop authority):** every live cell runs in a fresh
  spawned process with `SimTpModelWorker`, `RadixCache` or `UnifiedRadixCache`,
  `worker.step_sink is sink`, and `batch_runs == len(records) == len(results)`.
- **G3 (Workload completion discipline):** `0` mid-prompt extend rows and `0`
  retractions across all `10` cells, and all `40` request-cell rows finish with
  reason `length` at `12` output tokens.
- **G4 (Attribution conservation):** `0` makespan, interval, inactive-component,
  or artifact-partition conservation failures across all `480` reduced token
  intervals.
- **G5 (Captured routing on sink cells):** every simulated step across all `6`
  sink cells reports `routing_mode == "captured"`, `placement_epoch == 0`,
  `quiescent == True`, and `0` NVLink bytes.
- **G6 (First-principles step-0 compute bounds):** `control-ep8-matched` step-0
  latency lies in `[60,000,000, 200,000,000]` ps and `control-ep4-matched`
  step-0 latency lies in `[90,000,000, 250,000,000]` ps.

### Scored exact-oracle relations (`14` rows, `E1..E4`)

- **E1 (`4` rows, per-rank geometry and resident-byte identity):**
  - `ep8-400g`, `ep8-200g`, and `ep8-100g` each report
    `worker.dims == sink.dims == control_ep8_matched.worker_dims` with
    `resident_weight_bytes == 553,654,272` (`3` rows).
  - `ep4-400g` reports
    `worker.dims == sink.dims == control_ep4_matched.worker_dims` with
    `resident_weight_bytes == 855,644,160` (`1` row).
- **E2 (`4` rows, analytical control trajectory and stdlib metric oracle):**
  - `control-ep8-matched` matches the first-principles discrete-event prediction
    (`43` steps, `4,256,961,444` ps makespan, `98,937,051` ps step-0).
  - `control-ep4-matched` matches the first-principles prediction (`32` steps,
    `4,895,082,776` ps makespan, `152,863,817` ps step-0).
  - `control-unoverridden-baseline` matches the unoverridden `float32` 32-expert
    reader fallback (`5,335,166,976` resident weight bytes, `16` steps,
    `15,254,709,386` ps makespan, `952,848,822` ps step-0).
  - Independent stdlib `Fraction` recomputation equals
    `HtsimRequestMetricReducer` across all `40` request-cell rows (`0`
    mismatches).
- **E3 (`3` rows, byte-identical sink and config-override preservation):**
  - `ep8-400g` (`configure(..., dims=_dims(8))`) versus `ep8-400g-legacy`
    (`configure(...)` with `dims=None`): byte-identical `steps.jsonl`, all
    `1,248` `.goal` files, all `1,248` completion `.csv` files, and identical
    `StepResult` and request-metric tuples.
  - `ep4-400g` (`configure(..., dims=_dims(4))`) versus `ep4-400g-legacy`
    (`configure(...)` with `dims=None`): byte-identical `steps.jsonl`, all
    `1,152` `.goal` files, all `1,152` completion `.csv` files, and identical
    `StepResult` and request-metric tuples.
  - `control-ep8-matched` (`configure(dims=_dims(8))`) versus
    `control-ep8-config-override`
    (`SimWorkerConfig(model_dims_override=_dims(8))`): byte-identical
    `steps.jsonl` and identical `StepResult` and request-metric tuples.
- **E4 (`3` rows, accepted sink-cell summary and step-0 compute alignment):**
  - `(ep8-400g, ep8-200g, ep8-100g)` reproduce `(26, 24, 21)` scheduler steps,
    `(1248, 1152, 1008)` `htsim_rnic` runs, `35,696,640` routed bytes, and
    `17,848,320` peak rank egress.
  - `ep4-400g` reproduces `24` scheduler steps, `1,152` `htsim_rnic` runs,
    `20,668,416` routed bytes, and `10,334,208` peak rank egress.
  - On step 0 (`p0` 8-token prefill), `ep8-400g` and `control-ep8-matched` agree
    on `compute_estimate_ps == 98,937,051` ps (with `|compute_service_ps -
    98,937,051| <= 24,000` ps from 24-layer integer-nanosecond GOAL `calc`
    tokens), and `ep4-400g` and `control-ep4-matched` agree on
    `compute_estimate_ps == 152,863,817` ps (`|compute_service_ps - 152,863,817|
    <= 24,000` ps).

### Scored behavioral relations (`12` instances across `4` families, `B1..B4`)

- **B1 (`6` instances, `EP=8` zero-fabric control joins the bandwidth ladder):**
  - `steps(ep8-100g) < steps(ep8-200g) < steps(ep8-400g) < steps(control-ep8-matched)` (`1` instance).
  - `makespan(control-ep8-matched) < makespan(ep8-400g) < makespan(ep8-200g) < makespan(ep8-100g)` (`1` instance).
  - For each request `p0..p3`, `ttft(control-ep8-matched) < ttft(ep8-400g)` and
    `tpot(control-ep8-matched) < tpot(ep8-400g)` (`4` instances).
- **B2 (`2` instances, `EP=4` zero-fabric control bounds the `EP=4` sink cell):**
  - `steps(ep4-400g) < steps(control-ep4-matched)` and
    `makespan(control-ep4-matched) < makespan(ep4-400g)` (`1` instance).
  - Across all four requests `p0..p3`,
    `ttft(control-ep4-matched) < ttft(ep4-400g)` and
    `tpot(control-ep4-matched) < tpot(ep4-400g)` (`1` instance).
- **B3 (`2` instances, matched-control EP-width compute scaling):**
  - `step0_ps(control-ep4-matched) / step0_ps(control-ep8-matched)` lies in
    `[1.45, 1.65]` (first-principles prediction `1.54506`, `1` instance).
  - `makespan(control-ep8-matched) < makespan(control-ep4-matched)` (`1`
    instance).
- **B4 (`2` instances, removal of the `9.64x` unoverridden-control inversion):**
  - `step0_ps(control-unoverridden-baseline) / step0_ps(control-ep8-matched)`
    lies in `[9.50, 9.75]` (first-principles prediction `9.63086`, `1`
    instance).
  - `steps(control-unoverridden-baseline) < steps(ep8-100g)` while
    `steps(control-ep8-matched) > steps(ep8-400g)` (`1` instance).

### Scored refusal and reset controls (`4` controls, `R1..R4`)

- **R1 (`R1_non_model_dims_hook`):** `configure(dims="invalid")` raises
  `TypeError` before mutating `_HOOKS.dims`.
- **R2 (`R2_hook_vs_config_conflict`):** disagreeing `configure(dims=_dims(8))`
  and `SimWorkerConfig(model_dims_override=_dims(4))` raises `ValueError` at
  worker resolution before running any step.
- **R3 (`R3_hook_vs_sink_conflict`):** disagreeing explicit
  `configure(dims=_dims(4))` and `HtsimStepSink` configured with `_dims(8)`
  raises `ValueError` at worker construction before running any step.
- **R4 (`R4_reset_clears_dims_hook`):** calling `reset_configuration()` after
  `configure(dims=_dims(8))` clears `_HOOKS.dims` to `None`, and a live worker
  constructed immediately afterwards reverts to `5,335,166,976` resident weight
  bytes.
