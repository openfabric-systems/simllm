# Live in-process SGLang nonideal host step cost results (SGL-26)

Status: **PASS** (`SGL-26` closed; `calibration_claim: false`, disclosed three-source device hybrid).

## Chronology and frozen provenance

- Baseline `as_of_commit`: `3ace7def91c017908e579e90ab4aa48a535535ab`
- Initial expectations-only freeze commit:
  `59e917355dc823b7cb7e9b8a9b8b7111e755e7d9` (`expectations.json` SHA-256
  `a6179bc5ea290f71c1f7fb65e10682b1daf73174c6d72c3a3e543fe056b5a677`)
- Implementation and live-runner commits:
  - `fe0881b73bf7f2526cd74ea4149d060a39183b7c`: settled whole-nanosecond
    noncollective step authority via `HtsimStepSink.noncollective_step_latency_ps`
    and `SimTpModelWorker._settle`, and added the live runner and unit tests.
  - `54d200c18c43f264c3b79a289cf47cc7c0ec81db` and
    `48639b51076332d14c684e3e44743a16b2626fc9`: switched to
    `HtsimRequestMetricReducer.totals()` after `run1` and isolated each live
    SGLang `Scheduler` cell in a fresh spawned OS process after `run2` hit
    SGLang's global `_TP is None` model-parallel guard under worker reuse. Both
    pre-scoring run directories are retained unchanged.
- Retained `VOID` `run3` (`results.json` SHA-256
  `522ab08fa0c2d54034cd2a4454d404c78dfd99f2edec5ea9034a07ef50e7853f`):
  passed `130/130` exact-oracle rows, `8/8` behavioral crossover instances,
  `5/5` live refusal controls, and the accepted `sglang_live_replay_v1`
  byte-identity lock, but voided (`2/5` fatal guards) on three author
  guard-predicate defects:
  1. `ep8_step_floor_ps` was typed as `300,000,000` ps instead of the derived
     compute-plus-propagation floor `98,866,834 + 96,000,000 = 194,866,834` ps
     (`ideal` and masked decode steps measure `250,218,288` to `250,304,288` ps).
  2. Pinned SGLang `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3` instantiates
     `UnifiedRadixCache` as `scheduler.tree_cache`.
  3. The `G4` locality-absent attribution guard checked inactive fields without
     conditioning on `locality is not None`.
- Post-specified expectations-only guard-floor refreeze commit:
  `384f5aac8871dc47071e584913d9aa2f13ffce1b` (`expectations.json` SHA-256
  `70cff2baf35a4b1d37ccda59e98a5909bb1e7fcaeae73715d92be4cabae453ab`; zero
  scored exact-oracle, behavioral, or refusal expectations changed).
- Guard-alignment and scored-run commit:
  `e57a32bd15bb41eb18f3a64eddb5f42972de72d1`
- Scored `run4` (`results.json` SHA-256
  `d5bf29a1019691ffa13fb0b0d8cef49346d9beefa64ed8bd2770324c956e2dfa`):
  **PASS**, reproducing every `run3` cell measurement and exact-oracle value
  identically.

## Evidence summary by class (never summed)

| Evidence class | Held | Evaluated | Verdict |
|---|---:|---:|---|
| Fatal structural, conservation and compatibility guards (`G1..G5`, post-specified floor refreeze on `G5`/`G2`/`G4`) | 5 | 5 | HELD |
| Exact-oracle rows (`E1..E5`: live vs offline replay, `EP=8` step/TTFT/TPOT deltas, single-rank sink vs sink-free authority) | 130 | 130 | HELD |
| Behavioral 1-launch regime-crossover instances (`B1` `122` vs `123` CUDA-graph launches, `B2` `41` vs `42` eager launches across `4` steps) | 8 | 8 | HELD |
| Prospective fail-closed refusal controls (`RF1..RF5`) | 5 | 5 | HELD |

## Live topologies, noncollective authority settlement and regime crossover

1. **Live vs offline replay exactness on `EP=8` (`E1..E3`, `64/64` exact rows):**
   Across all seven host selections (`ideal`, `graph122`, `graph123`,
   `graph440`, `eager41`, `eager42`, `eager567`) driven through a real stock
   SGLang `Scheduler` (`0.5.19.dev345+gbfeae4e79`) and `SimTpModelWorker` via
   `SglangSchedulerPump`, every live `StepResult` matched standalone offline
   `HtsimStepSink` replay of the cell's emitted `step-records.jsonl` to `0` ps
   (`28/28` steps). Step latencies and reduced TTFT/TPOT shifted relative to
   `ideal` (`TTFT = 635,545,968` ps, `TPOT = 250,258,288` ps) by the exact
   frozen integer deltas (`24/24` step deltas, `12/12` TTFT/TPOT deltas):
   - Masked cells `graph122` (`98,735,332` ps floor) and `eager41`
     (`96,934,455` ps floor) remained memory-bound on every step (`0` ps exposed
     host cost), shifting steps `0..3` only by the deterministic `+4,000`,
     `+15,000`, `+2,000`, `+14,000` ps whole-nanosecond ceiling versus `ideal`'s
     per-layer truncation (`TTFT = 635,549,968` ps,
     `TPOT = 750,805,864 / 3` ps).
   - One additional launch flipped every step to `host-initiation`: `graph123`
     (`99,544,638` ps floor) exposed `396,936`, `361,827`, `326,718`, and
     `291,610` ps of host cost (`TTFT = 635,946,968` ps,
     `TPOT = 250,595,288` ps), and `eager42` (`99,298,710` ps floor) exposed
     `151,008`, `115,899`, `80,790`, and `45,682` ps (`TTFT = 635,700,968` ps,
     `TPOT = 250,349,288` ps), satisfying all `8/8` behavioral crossover
     instances (`B1`, `B2`).
   - Full transferred launch counts moved `graph440` (`356,094,640` ps floor) to
     `TTFT = 892,496,968` ps and `TPOT = 507,145,288` ps, and `eager567`
     (`1,340,532,585` ps floor) to `TTFT = 1,876,934,968` ps and
     `TPOT = 1,491,583,288` ps.
2. **Authoritative whole-nanosecond settlement on collective-free steps (`E4..E5`, `66/66` exact rows):**
   When `HtsimStepSink._plan_step` returns `None` on every step of a single-rank
   run (`tp_ranks=(0,)`, `ep_ranks=None`), `SimTpModelWorker._settle` queries
   `HtsimStepSink.noncollective_step_latency_ps(record)`, which returns the
   serial lowerer's whole-nanosecond enclosed compute duration
   `1000 * ceil(max(C, N * g) / 1000)`, and applies the identical enclosure on
   calibrated sink-free runs (`step_sink=None`). Across all seven host cells,
   `single_rank_sink` and `single_rank_nosink` agreed to `0` ps on all `28`
   paired steps, `7` TTFT values, and `7` TPOT values (`99,148,000` to
   `99,254,000` ps on masked `graph122`/`eager41`; `99,545,000` ps on
   `graph123`; `356,095,000` ps on `graph440`; `99,299,000` ps on `eager42`;
   `1,340,533,000` ps on `eager567`), removing the pre-change sub-nanosecond
   divergence (`360` ps on `graph440`, `415` ps on `eager567`).
3. **Ideal off-path preservation (`G3`):**
   On `ideal`, `single_rank_sink` and `single_rank_nosink` retained the exact
   un-enclosed provider durations (`99,147,702`, `99,182,811`, `99,217,920`,
   `99,253,028` ps; `final_clock_ps = 396,801,461`). The `ep8_sink` `ideal` cell
   reproduced the pre-seam reference `step-records.jsonl`
   (`f4db704e80020b2dca71027215a406e0957c071ca1d0d4f3b84360405f5c62e4`) and 576
   GOAL/outcome artifacts (`972086f294e7b742f77fc3b7244ca16ed5cf27c88178e0bac4d9b6bc1a47b142`)
   byte for byte, and the accepted `sglang_live_replay_v1` `v2-batch4-unchunked`
   control retained SHA-256
   `ede0e1c2cdde192110925b5eaa5d42bba0a56e7eb1aceeb9cceaa4e9e48c3058` (`13,195`
   bytes, `20` steps, `TTFT = 476,635,062` ps,
   `TPOT = 9,062,736,815 / 19` ps).

## Prospective refusal controls (`5/5` held)

| ID | Fault injected | Observed exception | Verdict |
|---|---|---|---|
| `RF1` | Nonideal worker (`graph440`) paired with `ideal` sink | `RuntimeError` | HELD |
| `RF2` | Worker (`graph440`) paired with mismatched nonideal sink (`graph123`) | `RuntimeError` | HELD |
| `RF3` | Calibrated Turing host profile paired with `GpuSpec(name="b100")` | `ValueError` | HELD |
| `RF4` | Nonideal worker paired with host-unaware plain callable sink | `RuntimeError` | HELD |
| `RF5` | Nonideal custom sink returning `None` without `noncollective_step_latency_ps` | `RuntimeError` | HELD |

## Honest scope and remaining residuals

Every enabled cell transfers GTX 1660 Ti per-launch slopes and static vLLM
launch counts onto B100 compute geometry (`calibration_claim: false`). Measuring
SGLang's own per-step physical launch count remains `SGL-24`, native target-GPU
compute calibration remains `COMP-1` and `SGL-10`, and end-to-end control
geometry alignment remains `SGL-25` and `SGL-27`.
