# MoE Layer Operation Ordering Qualification (`TRAF-9`)

## Provenance and Pre-Registration

- **Task closed:** `TRAF-9` (`Precision; P1; M`)
- **Expectations-only freeze commit:** `0c8eb1a0335b4c3671b573dae6dfc48d7568e373`
- **Tracked `expectations.json` LF SHA-256:** `bdfc66b22f675ff8d531c246e999af0c86af3ababdf76992dd4b89b32165f226`
- **Scored run commit (`run3`):** `b6be3d0ca627787d9aae90fce5c1b6a2537c6b94`
- **Calibration claim:** `false` (deterministic GOAL, ExecutionGraph, and `htsim_rnic` schedule-ordering qualification; no silicon calibration numbers are claimed)
- **Verdict:** **`PASS`**

Evidence tallies are kept strictly separated by class and never summed into a combined score:

| Evidence class | Tally | Status |
|---|---:|---|
| Fatal guards (`G1..G6`, unscored) | `6 / 6` | Held |
| Exact-oracle rows (`E1..E6`) | `6 / 6` | Passed (`0 ps` residual) |
| Prospective behavioral instances (`B1..B6` across `F1..F3`) | `6 / 6` | Passed |
| Refusal controls (`R1..R6`) | `6 / 6` | Passed |

## Disclosure of All Execution Attempts

All three external run directories are preserved untouched outside the repository under `SIMLLM_DATA_ROOT`:

1. **`run1` (pre-scoring harness abort, no `results.json`):** `examples/moe_layer_ordering_v1/run_study.py` initially omitted `uniform_tokens_per_rank` on direct `render_step_goal` calls, causing `step_moe_alltoalls` to emit single-engine `source == 0` dispatch (`0 -> 1..W-1`) and combine (`1..W-1 -> 0`) flows, which raised `ValueError: max() arg is an empty sequence` when reading `source == 0` combine flows on `W = 8`. Fixed in commit `289b7075` by supplying symmetric `uniform_tokens_per_rank` (`32` on `W = 4`, `64` on `W = 8`, `8 * W` across the `65,536 B` per pair width sweep).
2. **`run2` (`289b7075`, scored `NONVOID`: `guards=6/6`, `exact=4/6`, `behavioral=3/6`, `refusals=6/6`):** Preserved untouched. Exposed two bugs without modifying `expectations.json`:
   - **Implementation defect in `render_step_goal` (`E2`, `E3`, `B1`, `B2`):** In `split-with-shared-overlap`, `trace.rank(rank).calc(shared_ns)` omitted `cpu=1`, defaulting to `cpu 0`. Because ATLAHS/LogGOPSim/htsim maintains one `nexto[host][cpu]` availability clock per rank and CPU resource, placing both `shared-expert` and `routed-expert` `calc` operations on `cpu 0` serialized them onto one compute queue (`saved_ps == 0` across all fluid points). Pinning the concurrent shared-expert stream to `cpu=1` (`calc <ns> cpu 1`) assigns `shared-expert` to the secondary compute stream while `routed-expert` executes on `cpu 0`, matching `max_element(nexto[host])` across streams.
   - **Harness assertion defect on `B6`:** In `run2`, packet `rnic-nn` multi-layer execution already satisfied the pre-registered `B6` inequality `(skew_L - bal_L) >= L * 15,000,000 ps` at every depth (`15,000,000`, `30,083,200`, and `60,249,600 ps` for `L = 1, 2, 4`), exceeding `L * 15,000,000 ps` by `(L - 1) * 83,200 ps` (`83.2 ns` per inter-layer boundary, equal to one `4,160 B` wire-packet serialization time at `400 Gbit/s` between hot rank 0's local `send` completion and cold ranks `1..3`'s `recv` completion before layer `l + 1` `pre-dispatch`). Commit `b6be3d0c` removed the spurious `skew_L == L * skew_1` check so `run_study.py` evaluates the exact frozen `B6` inequality.
3. **`run3` (`b6be3d0c`, scored `PASS`: `guards=6/6`, `exact=6/6`, `behavioral=6/6`, `refusals=6/6`):** Tracked in `results.json` with `expectations.json` untouched at freeze digest `bdfc66b22f675ff8d531c246e999af0c86af3ababdf76992dd4b89b32165f226`.

## Mechanism Summary

`MoeLayerComputeSplit` (`simllm.traffic.step_comm`) replaces the fixed single-`calc` whole-layer serial sequence with three explicit MoE layer orderings across `render_step_goal`, `SerialStepLowerer`, and `HtsimStepSink`:

- `whole-layer-serial` (default): byte-identical to the historical `calc -> TP all-reduces -> dispatch -> combine` order (`G2` verified across rendered GOAL text, `ExecutionGraph`, and `StepResult`).
- `split-around-alltoall`: splits each MoE layer into `pre-dispatch` (attention + router), attention `TP` all-reduce, `dispatch` `all-to-allv`, per-rank `routed-expert` (+ non-overlapped `shared-expert`) MLP compute, `combine` `all-to-allv`, optional `mlp`-site `TP` all-reduce when `TP != EP` (`retain_mlp_tp_allreduce=True`), and `post-combine`. Multi-predecessor `requires` edges (`after_multi` and `pairwise_all_to_allv_frontiers`) enforce all-rank arrival barriers with zero `calc 0` synthetic join gates (`G3`, avoiding `htsim_rnic`'s `1,000 ps` `calc 0` floor).
- `split-with-shared-overlap` (direct GOAL continuous-time stream model): forks `shared-expert` onto `cpu 1` immediately after attention (or attention `TP` all-reduce) in parallel with `dispatch -> routed-expert (cpu 0) -> combine`, joining both `cpu 1` and all `combine` frontiers before any post-combine work or next-layer `pre-dispatch`.

## Measured Exact Oracles and Behavioral Sweeps (`run3`)

### Exact Oracles (`E1..E6`)

| ID | Observable | Expected | Measured (`run3`) | Residual |
|---|---|---:|---:|---:|
| `E1` | `2`-layer `W=4` balanced fluid makespan (`whole` vs `split`) & `L0` dispatch shift | `63,728,644 ps` / `-12,000,000 ps` | `63,728,644 ps` / `-12,000,000 ps` | `0 ps` |
| `E2` | `2`-layer `W=4` fluid sub-branch shared overlap (`shared=10,000 ns`) | `67,728,644 -> 47,728,644 ps` (`saved 20,000,000 ps`) | `67,728,644 -> 47,728,644 ps` (`saved 20,000,000 ps`) | `0 ps` |
| `E3` | `2`-layer `W=4` fluid super-branch shared overlap (`shared=25,000 ns`) | `97,728,644 -> 62,000,000 ps` (`saved 35,728,644 ps`) | `97,728,644 -> 62,000,000 ps` (`saved 35,728,644 ps`) | `0 ps` |
| `E4` | `1`-layer `W=4` skewed expert straggler (`hot=25 us`, `cold=5 us` vs mean `10 us`) | `27,864,322 -> 42,864,322 ps` (`+15,000,000 ps`) | `27,864,322 -> 42,864,322 ps` (`+15,000,000 ps`) | `0 ps` |
| `E5` | Two-site `TP=4, EP=2` collective causal site order (`whole` vs `split`) | `[tp:attention-output, ep:dispatch, ep:combine, tp:expert-output]` | Exact match | `0` |
| `E6` | Closed-loop `2`-step `HtsimStepSink` `TTFT` / `TPOT` deltas (balanced & skewed) | `balanced: +0 / +0 ps`; `skewed: +15,000,000 / +6,000,000 ps` | `35,604,480 -> 50,604,480 ps` / `24,225,280 -> 30,225,280 ps` | `0 ps` |

### Behavioral Families (`F1..F3`)

- **`F1` (`B1`, `B2` - shared-expert overlap envelope):**
  - `B1` (`rnic-nn-fluid`, `W = 4`, `shared_expert_ns in {0, 4,000, 10,000, 25,000}`): measured 2-layer savings are `0`, `8,000,000`, `20,000,000`, and `35,728,644 ps`, matching `2 * min(T_shared, 17,864,322 ps)` to `0 ps` at all four points.
  - `B2` (packet `rnic-nn`, `W in {2, 4, 8}`, `65,536 B` per pair, `shared_expert_ns = 10,000`): routed branch times are `11,497,600`, `18,153,600`, and `29,656,960 ps`; overlapping `shared-expert` reduces 2-layer JCT from `54,995,200 -> 34,995,200`, `68,307,200 -> 48,307,200`, and `91,313,920 -> 71,313,920 ps` (`saved = 20,000,000 ps` at every width, `0 ps` residual against `2 * (T_pre + max(T_shared, T_routed_branch))`).
- **`F2` (`B3`, `B4` - expert load skew and combine de-synchronization):**
  - `B3` (`W = 4`, mean-conserving `hot_ns in {10,000, 16,000, 25,000}`): `split-around-alltoall` grows strictly monotonically on both `rnic-nn-fluid` (`27,864,322 -> 33,864,322 -> 42,864,322 ps`) and packet `rnic-nn` (`28,153,600 -> 34,153,600 -> 43,153,600 ps`), while `whole-layer-serial` remains invariant at `27,864,322 ps`.
  - `B4` (`W = 8` packet `rnic-nn`, `65,536 B` per pair = `16` packets/flow): staggering combine sender releases under expert skew (`hot = 25,000 ns`, `cold = 5,000 ns`) drops hot-rank combine flow transit time (`completion - start`) from `11,817,600 ps` (synchronous `7:1` receiver incast) to `11,776,640 ps` (`-40,960 ps`).
- **`F3` (`B5`, `B6` - lowering and multi-layer barrier consistency):**
  - `B5`: across both `reducing_tp4_ep4` (`1` TP site/layer) and `two_site_tp4_ep2` (`2` TP sites/layer), `SerialStepLowerer` and `HtsimStepSink` conserve per-rank FLOPs and HBM bytes exactly and match balanced `whole-layer-serial` step latency to `0 ps`.
  - `B6` (`L in {1, 2, 4}` packet `rnic-nn`): balanced makespans scale linearly (`28,153,600`, `56,307,200`, `112,614,400 ps`) while skewed makespans (`43,153,600`, `86,390,400`, `172,864,000 ps`) enforce full all-predecessor barriers at every layer boundary (`+15,000,000`, `+30,083,200`, `+60,249,600 ps >= 15,000,000 * L ps`).

## Reproduction

```bash
PYTHONPATH=. python examples/moe_layer_ordering_v1/run_study.py --check examples/moe_layer_ordering_v1/results.json
```
