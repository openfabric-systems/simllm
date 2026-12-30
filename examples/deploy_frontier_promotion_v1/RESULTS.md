# Wave P-4 Frontier Promotion Protocol Qualification (`DEPLOY-8`)

## Provenance and Pre-Registration

- **Task closed:** `DEPLOY-8` (`Completeness; P1; L`)
- **Expectations-only freeze commit:** `d3d72563a30671a9aa7e3d2afc59626d05e44bac`
- **Tracked `expectations.json` LF SHA-256:** `55c8205caf641b897d2d7dd21a0e00918f9131d1bb8657232442060b49368d50`
- **Scored run commit (`run2`):** `cf76f2c016502d847422a6d377213a0217e1136d`
- **Calibration claim:** `false` (structural five-way promotion contract joining, wire round-trips, closed-form intra-node vs Clos fabric promotion arithmetic, and fail-closed cross-record validation; `DEPLOY-25` owns the three-rung estimate-versus-simulation-versus-measurement residual attribution campaign)
- **Verdict:** **`NONVOID`** (unwidened `expectations.json`)

Evidence tallies are kept strictly separated by class and never summed into a combined score:

| Evidence class | Tally | Status |
|---|---:|---|
| Fatal guards (`G1..G6`, unscored) | `6 / 6` | Held |
| Exact-oracle rows (`E1..E6`) | `6 / 6` | Passed (`0 ps` residual) |
| Prospective behavioral instances (`B1..B6` across `F1..F3`) | `5 / 6` | Unwidened (`F1` ledgered on `B5`) |
| Post-specified regression checks (`PS1`) | `1 / 1` | Passed (`100 Gbit/s` strict `5 < 6` Pareto pruning) |
| Refusal controls (`R1..R8`) | `8 / 8` | Passed |

## Disclosure of All Execution Attempts

Both external run directories are preserved untouched outside the repository under `SIMLLM_DATA_ROOT`:

1. **`run1` (`f01e3251`, pre-scoring harness abort, no `results.json`):** Completed all `HtsimStepSink` sweeps in `worker-1` and raised `AttributeError: 'PromotedSimulationRecord' object has no attribute 'simulated_y_tokens_per_gpu'` at `run_study.py:634` (`simulated_y_tokens_per_second_per_gpu` typo). Fixed in commit `cf76f2c0`.
2. **`run2` (`cf76f2c0`, scored `NONVOID`: `guards=6/6`, `exact=6/6`, `behavioral=5/6`, `refusals=8/8`):** Tracked in `results.json` with `expectations.json` untouched at freeze digest `55c8205caf641b897d2d7dd21a0e00918f9131d1bb8657232442060b49368d50`.
   - **Finding `F1` on `B5` (planning-rung coordinate tie at `400 Gbit/s` vs `100 Gbit/s` strict pruning):** `B5` checked three clauses on `(batch-tp8-400g, batch-tp16-400g) x {1, 8, 32}`: (i) exact Pareto-front equality `tuple(p.frontier_point for p in prom_par) == pareto_front(all_points)`, (ii) identical `promotion_record_sha256` digests on every shared point, and (iii) `len(prom_par) < len(prom_all)`. Clauses (i) and (ii) held (`6/6` digests exact), while clause (iii) evaluated `6 < 6` (`False`) because at `400 Gbit/s`, `batch-tp16-400g`'s planning-rung `ideal_fabric` (`20,971,520 ps` at `B = 32`) sits below the memory `kernel_floor` (`52,000,000 ps`), giving `batch-tp8-400g` and `batch-tp16-400g` tied planning-rung coordinates (`21`, `28`, and `52 ms`) that `pareto_front` preserves by contract (`pareto_front` retains coordinate ties). Once promoted to packet `rnic-nn` at `400 Gbit/s`, `batch-tp16-400g` takes `272,366,400`, `287,968,000`, and `341,920,000 ps` (`9.91x` slower at `B = 8` than `batch-tp8-400g`'s `29,064,000 ps`), illustrating directly why `DEPLOY-8` promotion to structural simulation breaks false planning-rung coordinate ties. Post-specified regression `PS1` (`tests/test_deploy_frontier_promotion.py::test_ps1_strict_pareto_pruning_at_100g`) confirms `len(prom_par) == 5 < 6` at `100 Gbit/s` where `TP16` `B = 32` is planning-dominated (`83,886,080 > 52,000,000 ps`).

## Mechanism Summary

`simllm.deploy.promotion` (`DEPLOYMENT_PROMOTION_RECORD_SCHEMA = "simllm-deployment-promotion-record-v1"`) defines the Wave P-4 promotion protocol without modifying byte-locked `simllm/deploy/estimator.py` or `simllm/deploy/frontier.py` (`G3`):

- **`PromotedFrontierPoint`** validates a five-way `candidate_key` join across:
  1. `DeploymentCandidate` (`simllm-deployment-candidate-v1`),
  2. `FrontierPoint` and `EstimateStamp` (`ESTIMATE` or `ESTIMATE-LOOP`),
  3. `DEPLOY-2`'s `RenderedCandidateManifests` (`RenderedHostPacking`, `PlacementManifest`, and `FabricTopologyManifest` validated through `DisaggregatedDeploymentManifests` and `RankMapper`),
  4. `PromotedExecutionRecord` (`ExecutionGraph` validated and content-addressed by `execution_graph_sha256`, with operation participant ranks verified inside the role pool's isolated global rank slice), and
  5. `PromotedSimulationRecord` (1-to-1 `execution_id` and `step_index` join carrying `StepResult` + `step_result_sha256`, optional `ExecutionResult` + `execution_result_sha256`, optional `RunProvenance` / `RunProvenanceV2` + `run_provenance_sha256`, simulated rational `x` and `y` frontier coordinates, and exact rational `estimate_to_simulation_step_ratio`).
- **`scan_with_promotion(..., promote=False)`** (the default) delegates directly to `scan(...)` with zero runner invocations and byte-identical `FrontierRecord` JSON (`G2`).
- **`promote_surrogate_loop(...)`** joins multi-step `SurrogateServingLoop` (`ESTIMATE-LOOP`) emissions (including zero-token drain steps) and `CoarseDeviceRuntime` `ExecutionResult`s to the candidate's structural manifests (`B6`).

## Measured Exact Oracles and Behavioral Sweeps (`run2`)

### Exact Oracles (`E1..E6`)

| ID | Observable | Expected | Measured (`run2`) | Residual |
|---|---|---:|---:|---:|
| `E1` | `1`-host intra-node `B = 8` promoted `step_ps` (`TP2` / `TP4` / `TP8`, est `28,000,000 ps`) | `28,584,000` / `28,888,000` / `29,064,000 ps` | `28,584,000` / `28,888,000` / `29,064,000 ps` | `0 ps` |
| `E2` | `2`-host `TP16` `B = 8` `rnic-nn-fluid` promoted `step_ps` (`100G` / `200G` / `400G`) | `307,321,600` / `287,660,800` / `277,830,400 ps` | `307,321,600` / `287,660,800` / `277,830,400 ps` | `0 ps` |
| `E3` | `2`-host `TP16` `B = 8` packet `rnic-nn` promoted `step_ps` (`100G` / `200G` / `400G`) | `347,872,000` / `307,936,000` / `287,968,000 ps` | `347,872,000` / `307,936,000` / `287,968,000 ps` | `0 ps` |
| `E4` | Packet `rnic-nn` minus fluid `rnic-nn-fluid` `TP16` `B = 8` overhead (`100G` / `200G` / `400G`) | `40,550,400` / `20,275,200` / `10,137,600 ps` | `40,550,400` / `20,275,200` / `10,137,600 ps` | `0 ps` |
| `E5` | Disaggregated `1P(TP4) + 1D(TP8)` rank isolation across `2` hosts (`prefill` / `decode`) | `[0..3]` / `[4..11]` (`2` execs, `2` sims) | `[0..3]` (`28,873,816 ps`) / `[4..11]` (`37,175,040 ps`) | `0` |
| `E6` | Exact rational `estimate_to_simulation_step_ratio` (`TP8` `B=8` / `TP16` `B=8` `400G` `nn`) | `29,064,000 / 28,000,000` & `287,968,000 / 28,000,000` | Exact `Fraction` equality (`x_est / x_sim == y_est / y_sim`) | `0` |

### Behavioral Families (`F1..F3`)

- **`B1` (`PASS`):** `2`-host `TP16` promoted `step_latency_ps` drops strictly with Clos link rate on both `rnic-nn-fluid` (`307.32 -> 287.66 -> 277.83 ms`) and packet `rnic-nn` (`347.87 -> 307.94 -> 287.97 ms`), while `1`-host `TP8` stays invariant at `29,064,000 ps` with `0` `htsim_rnic` invocations across all three rates.
- **`B2` (`PASS`):** At `400 Gbit/s` and `B = 8` on `8`-GPU hosts, promoted `step_latency_ps` increases strictly across intra-node widths (`28.584 < 28.888 < 29.064 ms`) and jumps to `287.968 ms` across the `2`-host Clos boundary at `TP16`.
- **`B3` (`PASS`):** Across `B in {1, 8, 32}` on promoted `TP8` (`21.168 -> 29.064 -> 56.088 ms`) and `TP16` (`272.366 -> 287.968 -> 341.920 ms`), simulated `y` (`tokens/s/GPU`) grows strictly monotonically while simulated `x` (`tokens/s/request`) decreases strictly monotonically.
- **`B4` (`PASS`):** Packet `rnic-nn` overhead above `rnic-nn-fluid` on `2`-host `TP16` (`40.5504 -> 20.2752 -> 10.1376 ms`) is strictly positive and scales in exact `2:1` inverse proportion to `{100, 200, 400}` Gbit/s.
- **`B5` (`REFUTED` -> `F1` + `PS1`):** Exact Pareto-order equality and `6/6` `promotion_record_sha256` digest parity hold; `400 Gbit/s` planning-rung coordinate tie (`6 == 6`) ledgered above and complemented by `PS1` (`5 < 6` at `100 Gbit/s`).
- **`B6` (`PASS`):** `SurrogateServingLoop` (`ESTIMATE-LOOP`) + `CoarseDeviceRuntime` promotes all `4` emitted steps (`1` prefill, `2` decode, `1` drain) with paired `ExecutionGraph` and `ExecutionResult` digests under one `candidate_key`.

## Reproduction

```bash
PYTHONPATH=. python examples/deploy_frontier_promotion_v1/run_study.py --check examples/deploy_frontier_promotion_v1/results.json
```
