# Results: Post-TRAF-33 Requalification of `collective_plan_default_v1` and `composed_step_budget_v1` Counterfactual Amendment (`collective_plan_default_requal_v1`)

## Verdict and Provenance

- **Verdict**: `PASS` (`void: false`, `calibration_claim: false`)
- **Governing task**: `TRAF-41` (`Completeness; P1; M`) in `docs/modules/traffic.md`
- **Pre-registration freeze commit**: `aec99611f64327d24fd8a81adc33cbbdebaa319a`
  (committed before implementation and before `run1`)
- **Frozen `expectations.json` SHA-256**:
  `38f44b7690e3d31bff524fa05a2a42469bfab04fcbf10a95d63f17fcb57f56af`
- **Scored execution (`run1`)**: commit `db5e30ef26133ebcb52ab212df2568a0c2a8df29`,
  tracked `results.json` SHA-256
  `fce6ce3d80907b22869c76056b88cb6a7bbdc46e8c6855695a396413a8ece41b`

`run1` was the first and only scored run; zero failed or void runs occurred.

## Evidence Classes (Reported Strictly Separately, Never Summed)

| Evidence class | Passed / Total | Status |
|---|---:|---|
| Fatal guards (`G1..G5`, unscored) | `5 / 5` | Held |
| Exact-oracle rows (`E1..E5`) | `5 / 5` | Pass |
| Prospective behavioral instances (`B1..B6`) | `6 / 6` | Pass |
| Refusal controls (`R1..R4`) | `4 / 4` | Pass |

### 1. Fatal Guards (`G1..G5`, `5/5` Held, Unscored)

- **`G1`**: `expectations.json` matched frozen SHA-256
  `38f44b7690e3d31bff524fa05a2a42469bfab04fcbf10a95d63f17fcb57f56af`, and
  freeze commit `aec99611f64327d24fd8a81adc33cbbdebaa319a` was verified as an
  ancestor of `run_commit`.
- **`G2`**: All untouched `examples/collective_plan_default_v1` and
  `examples/composed_step_budget_v1` files (`expectations.md`,
  `refreeze_expectations.md`, `run_study.py`, `expectations.json`,
  `results.json`, and `check_only.py`) plus the Granite `replay-400g/steps.jsonl`
  input (`824cd9557293328bb42b593ac893b6a067302e545b087c9219195ccb8031d755`)
  matched their frozen SHA-256 digests byte for byte.
- **`G3`**: Full execution of `examples/collective_plan_default_v1/run_study.py`
  completed with `void == false`, `outcome == "passed"`, `3/3` fatal-guard
  groups held, `4/4` scored families, and `20/20` scored instances.
- **`G4`**: `examples/composed_step_budget_v1/check_only.py`'s
  `check_arithmetic` confirmed `collective_floor_total_ps == 1,446,145,392` and
  verified that every `composed_decode_step` cell in `results.json` retains its
  measured `1,446,145,392 ps` (`48` MoE all-to-alls at `tp_ranks = (0,)`) floor.
- **`G5`**: Both amended `RESULTS.md` files carried the requalified figures and
  the git worktree remained clean before and after execution.

### 2. Exact-Oracle Rows (`E1..E5`, `5/5` Pass)

- **`E1` (Requalified Granite live cells at `0 ps` and `0` bytes)**:
  - `3,024` directed messages per step (`2,688` TP ring all-reduces across `24`
    attention sites + `336` single-source uniform MoE all-to-alls across `48`
    phases), `74,317,824` prefill fabric bytes (`54` tokens), `4,128,768` decode
    fabric bytes (`3` tokens), `0` NVLink bytes.
  - `400 Gbit/s` (`default` and `bypass` identical): `TTFT = 616,906,560 ps`
    (compute `99,336,000 ps`, network `517,570,560 ps`, floor `563,822,400 ps`,
    ceiling `1,588,716,480 ps`), `TPOT = 127,633,920 ps` (compute `98,880,000 ps`,
    network `28,753,920 ps`, floor `124,684,800 ps`, ceiling `184,479,360 ps`).
  - `200 Gbit/s` (`default` and `bypass` identical): `TTFT = 1,134,477,120 ps`
    (network `1,035,141,120 ps`, floor `1,028,308,800 ps`, ceiling
    `3,075,072,960 ps`), `TPOT = 156,387,840 ps` (network `57,507,840 ps`, floor
    `150,489,600 ps`, ceiling `267,054,720 ps`).
- **`E2` (Exact `24`-all-reduce delta against pre-`TRAF-33` stale values)**:
  message count dropped by `24 * 112 = 2,688` (`5,712 -> 3,024`), prefill bytes
  dropped by `24 * 1,548,288 = 37,158,912` (`111,476,736 -> 74,317,824`), decode
  bytes dropped by `24 * 86,016 = 2,064,384` (`6,193,152 -> 4,128,768`), `400 Gbit/s`
  `TTFT` dropped by `24 * 3,870,720 = 92,897,280 ps` (`709,803,840 -> 616,906,560`),
  and `400 Gbit/s` `TPOT` dropped by `24 * 215,040 = 5,160,960 ps`
  (`132,794,880 -> 127,633,920`).
- **`E3` (`collective_plan_default_v1` dense cells and wire anchor)**: both
  `serial` and `observed` bypass rank-order absorption cells reproduced `196,608`
  bytes and `4,730,040 ps` at `400 Gbit/s`, and the `559`-byte absent-plan v1
  wire JSON matched SHA-256
  `f4a5a70f5bd4a0c2fed874baa88f3035266a54f386a59927e115872c2bcff0a3`.
- **`E4` (`moe_tp_sites_v1` dense cells and `composed_step_budget_v1` floor)**:
  all `18` dense rows of `examples/moe_tp_sites_v1/run_study.py` passed (`72/72`
  cells overall) and `composed_step_budget_v1`'s `1,446,145,392 ps` measured
  floor remained exact.
- **`E5` (`composed_step_budget_v1` reducing-EP counterfactual shares)**:
  `24 * 30,128,029 = 723,072,696 ps` equaled `37.7238%` of `on-graph440-400g`
  (`1,916,754,360 ps`), `37.3629%` of `on-graph440-200g` (`1,935,268,280 ps`),
  and `24.9233%` of `on-eager567-400g` (`2,901,192,360 ps`).

### 3. Prospective Behavioral Instances (`B1..B6`, `6/6` Pass)

- **`B1`, `B2`**: `200 Gbit/s` over `400 Gbit/s` Granite live network ratios
  measured `2.0000` on prefill (`1,035,141,120 / 517,570,560`) and `2.0000` on
  decode (`57,507,840 / 28,753,920`), inside `[1.95, 2.05]`.
- **`B3`**: `default` and `bypass` modes produced identical `TTFT`, `TPOT`, and
  per-step latencies at both `200` and `400 Gbit/s`.
- **`B4`**: Declaring `ep_ranks = LIVE_RANKS` (`routed_ep_reducing`) halved TP
  all-reduce traffic (`37,158,912` prefill / `2,064,384` decode bytes across `24`
  sites) relative to both `routed_ep_naive` (`ep_ranks = None`) and `dense_tp8`
  (`74,317,824` prefill / `4,128,768` decode bytes across `48` sites, `5,376`
  messages).
- **`B5`**: All `12` Granite live cell steps (`2` modes x `2` rates x `3` steps)
  landed strictly inside their transport-aware `(floor_ps, ceiling_ps)` bounds.
- **`B6`**: Lowering the `composed_step_budget_v1` `tp_ranks = (0,), ep_ranks = LIVE_RANKS`
  geometry emitted `0` TP all-reduces and `48` MoE pairwise all-to-alls.

### 4. Refusal Controls (`R1..R4`, `4/4` Pass)

- **`R1`, `R2`**: Plan-tag and semantic rank-order perturbations on both
  `serial` and `observed` default-lowered graphs were rejected with `0`
  submitted WQEs.
- **`R3`**: Mutating `composed_step_budget_v1`'s `collective_floor_total` to
  `723,072,696 ps` (halving the measured `48`-all-to-all floor) was rejected by
  `check_arithmetic` (`"frozen collective floor total is not 48 base charges"`).
- **`R4`**: Reverting either amended report to the pre-`TRAF-33` `48`-all-reduce
  Granite live table or omitting the `723,072,696 ps` reducing-EP counterfactual
  was rejected by `_stale_prose_detector`.

## Reproduction

```bash
python3 examples/collective_plan_default_requal_v1/run_study.py \
  --granite-root "${SIMLLM_DATA_ROOT:?set SIMLLM_DATA_ROOT}/exp-runs/moe-e2e" \
  --output-dir "${SIMLLM_DATA_ROOT:?set SIMLLM_DATA_ROOT}/traf41_runs/repro"
```
