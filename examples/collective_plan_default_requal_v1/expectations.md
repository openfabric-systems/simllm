# Pre-Registration: Post-TRAF-33 Requalification of `collective_plan_default_v1` and `composed_step_budget_v1` Counterfactual Amendment (`collective_plan_default_requal_v1`)

## Governing Task and Closure Scope

This expectations-only freeze precedes all execution and report amendments for
`TRAF-41` (`Completeness; P1; M`) in `docs/modules/traffic.md`:

1. **Rerun and requalify the Granite live cells of `examples/collective_plan_default_v1`**:
   those cells declare one 8-rank cross-node group `(0, 8, 16, 24, 32, 40, 48, 56)`
   as both `tp_ranks` and `ep_ranks` over expert-parallel Granite dimensions
   (`24` layers, `local_num_experts = 4` of `32`). Prior to `TRAF-33`, each
   layer emitted two tensor-parallel ring all-reduces (`attention` and `mlp`)
   alongside two MoE pairwise all-to-alls (`dispatch` and `combine`), yielding
   `96` collectives and `5,712` directed messages (`709,803,840 ps` TTFT and
   `132,794,880 ps` TPOT at `400 Gbit/s`). After `TRAF-33`, the reducing combine
   suppresses the phantom `mlp`-site all-reduce, leaving `24` TP ring
   all-reduces plus `48` MoE all-to-alls (`72` collectives and `3,024` directed
   messages).
2. **Amend the counterfactual prose in `examples/composed_step_budget_v1/RESULTS.md`**:
   under a declared reducing all-to-all group on the mission `a-ep8`
   expert-parallel geometry (`local_num_experts = 4` of `32`), adding a
   `24`-layer model's tensor-parallel all-reduces adds
   `24 * 30,128,029 = 723,072,696 ps` (`37.36%` to `37.72%` of the graph
   composed decode step and `24.92%` of the eager composed decode step), whereas
   the `48 * 30,128,029 = 1,446,145,392 ps` addition applies only under naive
   expert parallelism where no reducing all-to-all group is declared. That
   study's measured `1,446,145,392 ps` collective floor (`48` MoE all-to-alls at
   `tp_ranks = (0,)`) is untouched and must never be halved.
3. **Preserve dense cells byte-identical across both studies**: every dense cell
   of `examples/collective_plan_default_v1` (including the `196,608`-byte /
   `4,730,040 ps` rank-order absorption control and the `559`-byte absent-plan
   wire anchor `f4a5a70f5bd4a0c2fed874baa88f3035266a54f386a59927e115872c2bcff0a3`)
   and `examples/moe_tp_sites_v1`, plus all frozen code and result files of
   `examples/composed_step_budget_v1` (`expectations.json`, `expectations.md`,
   `results.json`, `check_only.py`, and `run_study.py`), must remain exact.

No hardware calibration claim is made (`calibration_claim: false`).

## Swept Parameters and Closed-Form Predictions

The study sweeps link rate `rnic_rate_bps in {200, 400} Gbit/s`, lowering mode
`attach_collective_plan in {True, False}`, and parallelism regime
(`routed_ep_reducing`, `routed_ep_naive`, `dense_tp8`, and `tp1_ep8` composed
budget geometry):

- **Directed messages per Granite live step (`routed_ep_reducing`)**:
  `24 * (14 * 8) + 48 * 7 = 2,688 + 336 = 3,024` (reduced by `2,688` from `5,712`).
- **Fabric bytes (`0` NVLink bytes on `(0, 8, 16, 24, 32, 40, 48, 56)`)**:
  - `54`-token prefill: `24 * 1,548,288 + 48 * 774,144 = 74,317,824` bytes
    (reduced by `37,158,912` bytes from `111,476,736`).
  - `3`-token decode: `24 * 86,016 + 48 * 43,008 = 4,128,768` bytes
    (reduced by `2,064,384` bytes from `6,193,152`).
- **Exact closed-form Granite live latencies, floors, and ceilings**:
  - `400 Gbit/s` (`20 ps/byte`, `default` and `bypass` equal):
    - Prefill (`TTFT`): `99,336,000 + 517,570,560 = 616,906,560 ps`
      (floor `563,822,400 ps`, ceiling `1,588,716,480 ps`; `-92,897,280 ps` vs stale).
    - Decode (`TPOT`): `98,880,000 + 28,753,920 = 127,633,920 ps`
      (floor `124,684,800 ps`, ceiling `184,479,360 ps`; `-5,160,960 ps` vs stale).
  - `200 Gbit/s` (`40 ps/byte`, `default` and `bypass` equal):
    - Prefill (`TTFT`): `99,336,000 + 1,035,141,120 = 1,134,477,120 ps`
      (floor `1,028,308,800 ps`, ceiling `3,075,072,960 ps`; `-185,794,560 ps` vs stale).
    - Decode (`TPOT`): `98,880,000 + 57,507,840 = 156,387,840 ps`
      (floor `150,489,600 ps`, ceiling `267,054,720 ps`; `-10,321,920 ps` vs stale).
  - Inverse-rate network ratios (`200 Gbit/s` over `400 Gbit/s`): `2.0000` on
    both prefill and decode, inside `[1.95, 2.05]`.

## Evidence Classes (Reported Strictly Separately, Never Summed)

1. **Fatal guards (`G1..G5`, unscored)**: Frozen `expectations.json` SHA-256 and
   ancestry (`G1`), byte-identity of all untouched `collective_plan_default_v1`
   and `composed_step_budget_v1` files plus the Granite `steps.jsonl` fixture
   (`G2`), full `examples/collective_plan_default_v1/run_study.py` execution
   passing all fatal guards and `20/20` scored instances (`G3`),
   `examples/composed_step_budget_v1/check_only.py` arithmetic verification with
   `collective_floor_ps == 1,446,145,392` unchanged (`G4`), and amended report
   prose consistency plus clean worktree (`G5`).
2. **Exact-oracle rows (`E1..E5`)**: Exact `0 ps` and `0`-byte match on all
   requalified Granite live cells (`E1`), exact equality between the
   pre-vs-post `TRAF-33` reduction and `24` removed ring all-reduces (`E2`),
   exact preservation of `collective_plan_default_v1` dense cells and the
   `559`-byte wire anchor (`E3`), exact preservation of `moe_tp_sites_v1` dense
   rows and `composed_step_budget_v1`'s `1,446,145,392 ps` floor (`E4`), and
   exact `723,072,696 ps` reducing-EP counterfactual shares (`E5`).
3. **Prospective behavioral instances (`B1..B6`)**: `2.0x` prefill and decode
   inverse-rate scaling (`B1`, `B2`), default-vs-bypass live metric equality
   (`B3`), `2:1` TP all-reduce traffic ratio between naive-EP/dense (`48` sites)
   and reducing-EP (`24` sites) (`B4`), strict transport floor/ceiling
   containment across all `12` Granite live steps (`B5`), and `0` TP all-reduces
   plus `48` MoE all-to-alls on `composed_step_budget_v1`'s `tp_ranks = (0,)`
   geometry (`B6`).
4. **Refusal controls (`R1..R4`)**: Plan-tag perturbation refusal (`R1`),
   semantic rank-order perturbation refusal (`R2`), `check_arithmetic` rejection
   of a halved `composed_step_budget_v1` measured floor (`R3`), and stale-number
   detector rejection (`R4`).

## Reproduction

```bash
python3 examples/collective_plan_default_requal_v1/run_study.py \
  --granite-root "${SIMLLM_DATA_ROOT:?set SIMLLM_DATA_ROOT}/exp-runs/moe-e2e" \
  --output-dir "${SIMLLM_DATA_ROOT:?set SIMLLM_DATA_ROOT}/traf41_runs/run1"
```
