# SGLang control-cell geometry alignment v1: results (SGL-25)

Status: **PASS** (`SGL-25` closed).

## Chronology and frozen provenance

- Baseline `as_of_commit`: `0e68b7d3e809c545900e31d9928aa3654e8d6df9`
- Expectations-only freeze commit:
  `e842fdd5a203fe9df821876c789bbf6745a0c8bb` (`expectations.json` SHA-256
  `96cc4fa8c1a4fd5a6bb7eca5b0827613d6345018380a70998fc7d1b1417dcb30`)
- Implementation commits:
  - `388e73b9e23d68ed10d1347489f547b7410781d9`: added
    `configure(..., dims: ModelDims | None = None)`, `HtsimStepSink.dims`,
    `_resolve_dims_override` hook/config/sink consistency checks,
    `reset_configuration()` cleanup, unit tests, and `run_study.py`.
  - `2e9af41d` and `5f316ea2`: resolved two pre-scoring exits (`run1` read
    `retraction_count` from `pump` instead of `pump.completions`, and `run2`
    imported an editable checkout before `REPOSITORY_ROOT` was prepended to
    `sys.path`; both `run1` and `run2` exited before scoring and are preserved
    unchanged).
  - `VOID` `run3` (`results.json` SHA-256
    `da1e94d1ef60667ec7a5808742a9d761b001468455a8d4dd676aa93c95403edf`,
    preserved unchanged): held `14/14` exact-oracle rows, `12/12` behavioral
    instances, `4/4` refusal controls, and `5/6` fatal guards; `G4` flagged
    `control_ps` as an inactive bucket on the four sink-free control cells
    where `attribute_step(result, None)` assigns step latency to `control_ps`.
  - `77961438`: updated `G4`'s inactive-bucket predicate to check
    `(kv_ps, kernel_ps, dma_ps, collective_ps, nic_ps)` when `locality is None`
    and `(kv_ps, dma_ps, nic_ps, control_ps)` when `locality is not None`, with
    `expectations.json` untouched.
- Scored `run4` (`results.json` SHA-256
  `66e3ea4c391a2265389b5eb96bf413582e0b6df7b7ca7093e3aec193590467e5`):
  **PASS** (`run4` reproduced every `run3` cell makespan and request metric
  identically).

## Evidence summary by class (never summed)

| Evidence class | Held | Evaluated | Verdict |
|---|---:|---:|---|
| Fatal structural, provenance, and conservation guards (`G1..G6`) | 6 | 6 | HELD |
| Scored exact-oracle geometry, trajectory, and artifact-preservation rows (`E1..E4`) | 14 | 14 | HELD |
| Scored prospective behavioral ordering and scaling instances (`B1..B4`) | 12 | 12 | HELD |
| Scored refusal and reset controls (`R1..R4`) | 4 | 4 | HELD |

## Cell summary

| Cell | `configure` geometry mode | Per-rank resident weight bytes | Scheduler steps | `htsim_rnic` runs | Step-0 latency (`ps`) | Makespan (`ps`) |
|---|---|---:|---:|---:|---:|---:|
| `control-ep8-matched` | `configure(dims=_dims(8))` | `553,654,272` | `43` | `0` | `98,937,051` | `4,256,961,444` |
| `control-ep8-config-override` | `SimWorkerConfig(model_dims_override=_dims(8))` | `553,654,272` | `43` | `0` | `98,937,051` | `4,256,961,444` |
| `ep8-400g` | `configure(step_sink=sink, dims=_dims(8))` | `553,654,272` | `26` | `1,248` | `270,048,688` | `5,785,853,758` |
| `ep8-200g` | `configure(step_sink=sink, dims=_dims(8))` | `553,654,272` | `24` | `1,152` | `345,169,328` | `6,110,098,476` |
| `ep8-100g` | `configure(step_sink=sink, dims=_dims(8))` | `553,654,272` | `21` | `1,008` | `495,410,608` | `6,953,396,006` |
| `ep8-400g-legacy` | `configure(step_sink=sink)` (`dims=None`) | `5,335,166,976` (worker fallback; sink prices `553,654,272`) | `26` | `1,248` | `270,048,688` | `5,785,853,758` |
| `control-ep4-matched` | `configure(dims=_dims(4))` | `855,644,160` | `32` | `0` | `152,863,817` | `4,895,082,776` |
| `ep4-400g` | `configure(step_sink=sink, dims=_dims(4))` | `855,644,160` | `24` | `1,152` | `292,519,408` | `6,389,801,392` |
| `ep4-400g-legacy` | `configure(step_sink=sink)` (`dims=None`) | `5,335,166,976` (worker fallback; sink prices `855,644,160`) | `24` | `1,152` | `292,519,408` | `6,389,801,392` |
| `control-unoverridden-baseline` | `configure()` (`dims=None`) | `5,335,166,976` | `16` | `0` | `952,848,822` | `15,254,709,386` |

## Key findings

1. **Exact per-rank geometry and resident-weight alignment (`E1`, `E2`, `E4`):**
   - `ep8-400g`, `ep8-200g`, `ep8-100g`, and `control-ep8-matched` report
     identical `worker.dims` (`dtype_bytes = 2`, `local_num_experts = 4`,
     `weight_bytes = 452,984,832`, `lm_head_bytes = 100,669,440`,
     `resident_weight_bytes = 553,654,272`), and `ep4-400g` and
     `control-ep4-matched` report identical `worker.dims`
     (`local_num_experts = 8`, `resident_weight_bytes = 855,644,160`).
   - Step-0 (`p0` 8-token prefill) `compute_estimate_ps` on `ep8-400g`
     (`98,937,051` ps) and `ep4-400g` (`152,863,817` ps) equals
     `control-ep8-matched` and `control-ep4-matched` step-0 latency to `0` ps,
     with `|compute_service_ps - compute_estimate_ps|` equal to `9,051` ps on
     `EP=8` and `5,817` ps on `EP=4` (`<= 24,000` ps from 24-layer integer-ns
     GOAL `calc` tokens).
2. **Closed-loop fabric-removal monotonicity restored (`B1..B4`):**
   - Removing fabric serialization and propagation on matched `553,654,272`-byte
     `EP=8` geometry extends the bandwidth ladder monotonically from
     `21 -> 24 -> 26 -> 43` scheduler steps and reduces makespan from
     `6.953 ms -> 6.110 ms -> 5.786 ms -> 4.257 ms`, cutting `p0..p3` TTFT and
     TPOT strictly below `ep8-400g` on every request (`98.94..187.73 us` vs
     `270.05..483.60 us` TTFT).
   - On `EP=4` (`855,644,160` bytes), `control-ep4-matched` similarly advances
     from `24 -> 32` steps and cuts makespan from `6.390 ms` to `4.895 ms`,
     with step-0 compute ratio `152,863,817 / 98,937,051 = 1.545061` inside
     `[1.45, 1.65]`, whereas the unoverridden `float32` 32-expert fallback sits
     at `9.630859x` (`16` steps, `15.255 ms`).
3. **Accepted sink-cell artifacts preserved byte for byte (`G1`, `E3`, `E4`):**
   - All three tracked `examples/sglang_end_to_end_v1` files retained their
     frozen SHA-256 digests untouched.
   - `ep8-400g` versus `ep8-400g-legacy` (`1,248` `.goal` and `1,248` `.csv`
     files) and `ep4-400g` versus `ep4-400g-legacy` (`1,152` `.goal` and `1,152`
     `.csv` files) produced byte-identical `steps.jsonl`, GOAL traces,
     completion CSVs, `StepResult` sequences, and request attributions, as did
     `configure(dims=_dims(8))` versus
     `SimWorkerConfig(model_dims_override=_dims(8))`.
4. **Seam consistency and reset safety (`R1..R4`):**
   - Non-`ModelDims` `configure(dims=...)` values raise `TypeError` without
     mutating `_HOOKS.dims`, disagreeing `configure(dims=...)` versus
     `SimWorkerConfig.model_dims_override` or `step_sink.dims` raise
     `ValueError` before executing any step, and `reset_configuration()` clears
     `_HOOKS.dims` cleanly back to the `5,335,166,976`-byte reader fallback.
