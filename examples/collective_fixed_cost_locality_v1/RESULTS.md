# Locality-Aware Collective Fixed Cost and Per-Collective Evidence (`collective_fixed_cost_locality_v1`)

## Verdict and Scope

- **Verdict**: `PASS` (`void: false`, `run1`, closing `TRAF-42`)
- **Calibration claim**: `false` (this study closes the locality-aware collective fixed-cost and per-collective evidence record surface registered by `TRAF-42`; `TRAF-36` and `TRAF-39` continue to own cross-node and `ALL-TO-ALLV` intercept capture)
- **Pre-registration chronology**:
  - Initial expectations-only commits: `faaef294bfeb379ff9b12fea8673356f47f86216` and `12513756a233eb1e799b9a783d0fa81923690c8b`
  - Final pre-implementation, pre-run expectations-only freeze commit: `ba2b03ca313ba712d5de51c5264f6b30d96738d6`
  - Frozen `expectations.json` SHA-256: `ae070a1f3f008f02da18cc061183d3ce56bca9ecacf8c16a91d511a980ddb09f`
  - Implementation and scored run commit (`run1`): `bd739b29d9e698767f298d70cf99939e3ddd9fb1` (`freeze_is_ancestor: true`)
  - Scored `results.json` SHA-256: `7de27cbbccd0d9a7025ca69668bc2c562b98148d9fe1c6a5cd06eaec159c358a`
- **Execution history**: `run1` was the first and only scored run; zero failed, void, or pre-scoring external runs occurred.

## Portable Reproduction

```bash
source .env.local.sh
PYTHONPATH=. "$SIMLLM_VLLM_PYTHON" examples/collective_fixed_cost_locality_v1/run_study.py \
  --output-dir "$SIMLLM_DATA_ROOT/collective_fixed_cost_locality_v1/run1" \
  --txt2bin "$SIMLLM_TXT2BIN" \
  --htsim-rnic "$SIMLLM_HTSIM_BUILD/datacenter/htsim_rnic"
```

## Evidence Classes (Kept Strictly Separate, Never Summed)

| Evidence class | Passed | Total | Notes |
|---|---:|---:|---|
| Fatal guards (`G1..G6`) | 6 | 6 | Unscored structural and chronology gates |
| Exact-oracle rows (`E1..E12`) | 12 | 12 | Picosecond-exact brackets, evidence partitions, and byte-identity locks |
| Prospective behavioral instances (`B1..B6` across `BF1..BF3`) | 6 | 6 | Locality-aware floor, per-collective evidence split, and mixed-locality bandwidth response |
| Refusal controls (`R1..R6`) | 6 | 6 | Fail-closed input, ledger-consistency, and downgrade-only provenance rejections |

## Fatal Guards (`6/6`)

- `G1`: `expectations.json` matches SHA-256 `ae070a1f3f008f02da18cc061183d3ce56bca9ecacf8c16a91d511a980ddb09f` and `ba2b03ca313ba712d5de51c5264f6b30d96738d6` is a strict ancestor of `bd739b29d9e698767f298d70cf99939e3ddd9fb1`.
- `G2`: every fabric-crossing cell executed real `txt2bin` and `htsim_rnic` runs (`48` runs/step on `all_remote_compat`, `192` runs/step on `cross_2node_tp4_ep4`, `96` runs/step on `mixed_aabb_node_local_even`), while every `all_intra_nvlink` cell executed `0` fabric runs.
- `G3`: `StepCollectiveTimingOutcome.executed_collectives` carries one `ExecutedCollectiveFixedCost` record per executed semantic collective (`72` on `24`-layer `TP` + reducing-`EP` MoE steps, `48` on `24`-layer dense `TP` steps), with summed `surcharge_ps` equal to `outcome.base_latency_ps` at `0` ps residual on every step.
- `G4`: `dataclasses.fields(StepCollectiveTimingOutcome)`, `dataclasses.asdict(outcome)`, and `_DEFERRED_PUBLICATIONS` remain unchanged (`executed_collective_ledger` is an `InitVar`, exposed via `.executed_collectives` and `.to_locality_record()`).
- `G5`: per-step `StepAttribution.total_ps` and per-request closed-loop `TTFT` and `TPOT` conserve component attributions at `0` ps residual across all `12` closed-loop cells and `21` two-step cells.
- `G6`: clean worktree verified before and after execution with zero writes outside `--output-dir`.

## Exact-Oracle Rows (`12/12`)

- `E1`: `intra-node-fixed-cost-v1` `realized_bracket_ps(width, crosses_fabric=...)` returns `{2: (0, 10,722,112), 4: (0, 15,745,167), 8: (0, 30,128,029)}` ps for `crosses_fabric=False` and `{2: (2,000,000, 12,722,112), 4: (2,000,000, 17,745,167), 8: (2,000,000, 32,128,029)}` ps for `crosses_fabric=True`.
- `E2`: `cross-node-fixed-cost-provisional-v1` `realized_bracket_ps(width, crosses_fabric=...)` returns `{2: (10,722,112, 13,487,792), 4: (15,745,167, 24,042,207), 8: (30,128,029, 49,487,789)}` ps for `crosses_fabric=False` and `{2: (12,722,112, 15,487,792), 4: (17,745,167, 26,042,207), 8: (32,128,029, 51,487,789)}` ps for `crosses_fabric=True`.
- `E3`: on `all_intra_nvlink` `TP8` + reducing-`EP8` MoE (`intra-node-fixed-cost-v1`, `upper`), `outcome.executed_collectives` partitions automatically into `24` `calibrated` `all-reduce`s (`723,072,696` ps surcharge and realized fixed cost) and `48` `transferred-at-use` `all-to-allv`s (`1,446,145,392` ps surcharge and realized fixed cost), summing to `2,169,218,088` ps with `0` ps propagation reference.
- `E4`: on `all_intra_nvlink` dense `TP8` (`intra-node-fixed-cost-v1`, `upper`), all `48` executed `all-reduce`s carry `collective_evidence_class == "calibrated"` (`1,446,145,392` ps total).
- `E5`: on `all_intra_nvlink` MoE (`intra-node-fixed-cost-v1`, `lower`), all `72` executed collectives carry `structural-floor` with `0` ps surcharge and `0` ps realized fixed cost, while local NVLink service reflects the resolved profile's `70,027,079,100` bytes/s endpoint rate (`88,752,000` ps prefill and `11,184,000` ps decode vs `13,920,000` ps and `1,872,000` ps at the `450` GB/s `off` arm).
- `E6`: on `mixed_aabb_node_local_even` (`2` nodes x `2` GPUs, `tp_ranks == ep_ranks == (0, 1, 2, 3)` with `node-local-even` expert routing under `intra-node-fixed-cost-v1`, `upper`), the `24` node-local even-layer `all-to-allv`s carry `crosses_fabric=False`, `realized_fixed_cost_ps=15,745,167`, and `realized_bracket_ps=(0, 15,745,167)`, while the `24` cross-node `all-reduce`s and `24` cross-node odd-layer `all-to-allv`s carry `crosses_fabric=True`, `realized_fixed_cost_ps=17,745,167`, and `realized_bracket_ps=(2,000,000, 17,745,167)` (`1,133,652,024` ps surcharge; `1,229,652,024` ps realized fixed cost).
- `E7`: on `cross_2node_tp4_ep4` (`2` nodes x `2` GPUs, uniform routing under `intra-node-fixed-cost-v1`, `upper`), all `72` executed collectives cross the fabric (`transferred-at-use`, `1,133,652,024` ps surcharge, `1,277,652,024` ps realized fixed cost including `72 * 2,000,000 = 144,000,000` ps propagation).
- `E8`: on `all_remote_compat` (`TP=1, EP=8`), `off`, `lower`, and default (`None`) produce identical step latencies (`305,028,528` ps prefill, `208,690,608` ps decode), identical GOAL digests, and `48` `transferred-at-use` fabric `all-to-allv`s (`1,446,145,392` ps surcharge, `1,542,145,392` ps realized fixed cost) on `upper`.
- `E9`: bare `collective_latency_profile="b200-nccl-2.27-local-v1"`, `("intra-node-fixed-cost-v1", "upper")`, and `("cross-node-fixed-cost-provisional-v1", "lower")` produce identical step latencies and identical per-collective `collective_evidence_class` across `all_intra_nvlink` (`2,356,850,088` and `2,279,330,088` ps), `mixed_aabb_node_local_even` (`1,613,026,744` ps), and `all_remote_compat` (`1,751,173,920` and `1,654,836,000` ps).
- `E10`: `a100-nccl-2.31-cross-node-socket-v1` reports `calibrated` on cross-node Ring `all-reduce` (`crosses_fabric=True`) and `transferred-at-use` on `all-to-allv` or intra-node (`crosses_fabric=False`) collectives, with widths `{2, 4}` realizing `39,405,600` and `50,516,600` ps on fabric vs `37,405,600` and `48,516,600` ps locally.
- `E11`: replaying the accepted all-remote `collective_fixed_cost_envelope_v1` `ep8-400g` cells matches `examples/collective_fixed_cost_envelope_v1/results-summary.json` (SHA-256 `6dc3e8b0b323502210e5889432d9c92a003bc1370ab624da5a8d1a073eb0e893`) at `0` ps step-latency residual with identical GOAL artifact SHA-256 digests.
- `E12`: updated `COLLECTIVE_FIXED_COST_FLOOR_PROFILE.provenance.transfer` and `INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE.claim` explicitly distinguish `0` ps realized fixed cost on all-intra-node paths from the `2,000,000` ps fabric propagation floor on fabric-crossing collectives.

## Prospective Behavioral Relations (`6/6` Instances Across `3` Families)

- `BF1` (`B1`, `B2`): on `all_intra_nvlink`, the `off` arm realizes `193,333.33` ps/collective on prefill and `26,000.0` ps/collective on decode (strictly below the `2,000,000` ps fabric propagation reference, whereas `all_remote_compat` `off` realizes `4,293,761.0` and `2,286,721.0` ps/collective), and closed-loop `mean_ttft_ps` orders strictly on `all_intra_nvlink` (`261,396,000 < 375,600,000 < 5,798,645,220 < 9,283,402,020` ps across `off < lower < intra-upper < cross-upper`) while tying `off == lower` (`648,399,480 == 648,399,480 < 4,263,762,960 < 6,586,934,160` ps) on `all_remote_compat`.
- `BF2` (`B3`, `B4`): switching `all_intra_nvlink` (`intra-node-fixed-cost-v1`, `upper`) from dense `TP8` to `TP8` + reducing-`EP8` MoE moves the `transferred-at-use` share of the surcharge from `0.0` (`0 / 1,446,145,392` ps) to `0.666667` (`1,446,145,392 / 2,169,218,088` ps), while stepping topology across `all_intra_nvlink -> mixed_aabb_node_local_even -> cross_2node_tp4_ep4` moves fabric-crossing collective counts strictly (`0 < 48 < 72`), realized propagation-reference sums strictly (`0 < 96,000,000 < 144,000,000` ps), and `calibrated` counts (`24 > 0 == 0`).
- `BF3` (`B5`, `B6`): halving fabric link speed from `400` Gbit/s to `200` Gbit/s on `mixed_aabb_node_local_even` (`intra-node-fixed-cost-v1`, `upper`) increases total step latency (`1,613,026,744 -> 1,616,385,464` ps) while leaving the `24` node-local even-layer `all-to-allv` collectives' NVLink service (`2,532,000` ps) and realized fixed cost (`377,884,008` ps) invariant to `0` ps; on `all_intra_nvlink` vs `all_remote_compat` closed-loop decode `mean_tpot_ps`, removing the spurious `72 * 2,000,000 = 144,000,000` ps local propagation floor raises the constant-matched `intra-upper` ratio from `1.602582` (`pre-TRAF-42` synthetic local floor) to `1.708966` with local realized bracket `(0, 30,128,029)` ps.

## Refusal Controls (`6/6`)

- `R1`: non-`bool` `crosses_fabric` arguments (`1`, `0`, `"true"`, `None`) raise `TypeError` on both `CollectiveLatencyProfile.realized_fixed_cost_ps` and `CollectiveFixedCostEnvelope.realized_bracket_ps`.
- `R2`: malformed `captured_collectives` (empty tuple, unknown operation or algorithm, non-`bool` `captured_crosses_fabric`, or pairing `captured_collectives` without `captured_crosses_fabric`) raise `ValueError` or `TypeError` at `CollectiveLatencyProvenance` construction.
- `R3`: invalid `operation`, `algorithm`, or non-`bool` `crosses_fabric` inputs to `collective_evidence_class` and `collective_evidence_note` fail closed before returning a classification.
- `R4`: `ExecutedCollectiveFixedCost` rejects records whose `realized_fixed_cost_ps` disagrees with `surcharge_ps + (propagation_reference_ps if crosses_fabric else 0)` or whose `realized_bracket_ps` violates `lower <= upper`.
- `R5`: `StepCollectiveTimingOutcome` rejects any `executed_collective_ledger` whose summed `surcharge_ps` disagrees with `base_latency_ps` or whose entry count disagrees with `collective_count` when populated.
- `R6`: `CollectiveFixedCostEnvelope` continues to refuse upgrading a `transferred-at-use`, `provisional-transferred`, or `structural-floor` profile to `calibrated` at point of use.
