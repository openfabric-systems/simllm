# Declared MoE dimensions, SGLang layout variants, and uneven/all-owner consumer completeness

## Outcome

What ran: `examples/declared_moe_sglang_completeness_v1`, the pre-registered
qualification closing PLACE-8, PLACE-14, and PLACE-15 on implementation commit
`ccbc9bf0` (initial implementation `50815b53`, harness fixes `80633b4f` and
`8abfcbbb`, and SGLang oracle `--check` tag-distance normalization `ccbc9bf0`),
tested against the expectations-only freeze commit `67bb4b53` and pre-run cell
C6 arithmetic amendment `ac177a5c`.

What came out: `PASS` on `run5` (reproduced identically by `run5-check` with
`--check`, tracked `results.json` LF SHA-256
`330fbd587210c0414a0ebff5125e55d03e293d89cb46d89e9a72837ab35f6b28`), with zero
findings (`findings == []`). Every evidence class held separately:

- `7/7` scored prospective consumer rows (`C7`, rows 1 through 7) passed across
  live `htsim_rnic` (`rnic-nn-fluid` at `400 Gbit/s`), `ExpertPlacementSnapshot`,
  `SerialStepLowerer` / `HtsimStepSink`, the vLLM Granite execution schedule,
  offline calibration extraction, and `ExternalOperationDatabase`.
- `6/6` structural exact cells (`C1` through `C6`) matched every frozen field,
  including executable oracle agreement against the pinned installed SGLang
  package's `get_pp_indices` under `SGLANG_PP_LAYER_PARTITION` (`0.5.19.dev345+gbfeae4e79`).
- `17/17` rejection controls (`C8`) failed closed with explicit diagnostics
  naming the offending field or invariant.
- `1/1` fatal off-path default guard (`11/11` sub-assertions) confirmed that
  omitting the opt-in fields leaves `RankPlacement` serialization unchanged.
- `5/5` reference placement manifest digests (`m4_tp8`, `m5_tp1_dp8`,
  `rail_pp8`, `width_tp64`, `worked_example_tp4_pp2_dp2`) remained byte-for-byte
  identical.
- `3/3` prior placement study `--check` reproductions
  (`declared_expert_placement_v1`, `sglang_declared_layout_v1`, and
  `declared_expert_variants_v1`) passed.

What it changes for the project: PLACE-8, PLACE-14, and PLACE-15 close. Declared
placements now carry explicit optional expert tensor shard slices
(`ExpertTensorShard`), EPLB redundant physical expert slots and
physical-to-logical maps across rebalancing epochs, `sp_size`, `pcp_size`, and
`all2all_backend` widths on vLLM layouts (`pcp` rank groups included when
`pcp > 1`), and all pinned SGLang layout variants (`attn_dp_size`,
`attn_cp_size`, `decode_cp_size`, `pp_layer_partition`, redundant physical
experts and non-identity EPLB maps, `num_fused_shared_experts`,
`ep_join_rank_offset` with `elastic_ep_initial_size`, `base_gpu_id`,
`gpu_id_step`, and `moe_tp` tensor shards). Downstream consumers now accept
uneven per-rank expert counts (`local_experts_by_rank_from_manifest` into
`SerialStepLowererConfig`, `HtsimStepSinkConfig`, Granite schedule observations,
calibration extraction, and `ExternalOperationDatabase.query_moe`) and
multi-owner `expert_parallel=False` / `moe_tp > 1` manifests (`multi_owner`
projection policies on `ExpertPlacementSnapshot.from_manifest` plus
`all_owners_from_manifest`), without mutating any default path or historical
manifest digest.

## Provenance and run ledger

- Freeze commit (`expectations.json` LF SHA-256
  `8ce9ba45849a0f084c584543bedd813f7ef36366bede2f50f327e32b76285e53`,
  `expectations.md` LF SHA-256
  `d3560dbfa826842387851c99e49b39314a013872fd13a4c6ada9c7f5fd22be1a`):
  `67bb4b5379ffdfce4a6508617dbaafcacc68da79`. Neither file was edited after
  `67bb4b53`.
- Pre-run amendment commit (`expectations-amendment-2026-12-31.json` LF SHA-256
  `e81fdfad6bdd107b8c9ea390bbb0187dc316b39989c893093a818f9388018e57`):
  `ac177a5c1c2d51866b1fe74b0bccc4de925453a3`, committed before any study run to
  correct the hand-computed literal in
  `c6_sglang_eplb_shared_elastic_and_gpu_ids.gpu_numbering.local_ranks_node_0`
  from `[1, 3, 2, 4]` to `[1, 3, 3, 5]` under SGLang's formula
  `base_gpu_id + (pp_rank % pp_per_node) * tp_per_node + (tp_rank % tp_per_node) * gpu_id_step`
  at `tp=2, pp=2, nodes=1, base_gpu_id=1, gpu_id_step=2` (`pp_rank=1` adds
  `1 * 2 = 2` to `base_gpu_id=1`, yielding `[3, 5]` on stage 1).
- Run history (all runs disclosed):
  - `run1` (pre-scoring abort): `ImportError` in `run_c7` importing a
    non-existent `LayerRoutedExperts` symbol instead of `RoutedExperts`,
    `RoutedRequest`, `RoutedToken`, and `RoutedLayer`; fixed in `80633b4f`.
  - `run2` (pre-scoring abort): a stale scratch `txt2bin` binary exited with
    signal `-11`; switched `SIMLLM_TXT2BIN` to the htsim submodule's compiled
    `txt2bin`.
  - `run3` (pre-scoring abort): `TypeError` in `run_c7` constructing the routed
    decode `StepRecord` without `virtual_time_ps=0`; fixed in `8abfcbbb`.
  - `run4` (`VOID`, output `results.json` SHA-256
    `740fa10e6c9abefc92548ec2fef8dca286f1d1cffae981b661ee30885121679b`):
    produced the exact same `C1` through `C8` observations and passed `7/7`
    scored prospective rows, `6/6` structural exact cells, `17/17` rejection
    controls, `5/5` compatibility digests, and `place3_study_check`, while
    marking `place13_study_check` and `place7_11_study_check` false because
    `examples/sglang_declared_layout_v1/run_study.py:comparable` compared raw
    `setuptools_scm` tag-distance version strings (`0.5.19.dev345+gbfeae4e79` vs
    `0.5.6.post3.dev9406+gbfeae4e79`) even when `version_suffix_matches` had
    already verified the identical pinned commit suffix `+gbfeae4e79`. Commit
    `ccbc9bf0` normalized `comparable()` when `version_suffix_matches` is true.
  - `run5` and `run5-check` (`PASS`, `findings == []`, tracked `results.json` LF
    SHA-256 `330fbd587210c0414a0ebff5125e55d03e293d89cb46d89e9a72837ab35f6b28`):
    all cells, fatal guards, and nested `--check` studies reproduced cleanly.

## Evidence summary

Counts from separate evidence classes are reported independently and never
summed into one headline denominator (`calibration_claim: false`).

| Evidence class | Result | Scope |
|---|---|---|
| Scored prospective consumer rows (`C7`) | `7/7` passed | Live uneven-ownership makespan (`448,764,528 ps`), `+13,488,000 ps` straggler delta over floor-divided `3`-expert shortcut (`435,276,528 ps`), exact `3,472,883,712 B` cluster weight conservation (`+452,984,832 B` over floor shortcut), `0`-message local-or-lowest all-owner routing across `768` pairs, `242,664,000 ps` (`1/8` tensor-sharded) vs `620,136,000 ps` (unsharded) `expert_parallel=False` step latency, uneven Granite schedule (`4` vs `3` experts), and calibration remainder preservation (`extraction.py` and `ExternalOperationDatabase.query_moe`) |
| Structural exact cells (`C1` to `C6`) | `6/6` exact | Expert tensor shards (`vLLM` `EP` off `8`-way `256`, `EP` on `1`-way `2048`, `SGLang` `moe_tp=4` `512`), EPLB redundant slots (`30 + 2 = 32` over `EP=8`) at epochs `0` and `3`, `sp_size`/`pcp_size`/`all2all_backend` resolution and `pcp` groups, `SGLang` `attn_dp`/`attn_cp`/`dcp` groups and `moe_dp == attn_cp` sharing, `SGLANG_PP_LAYER_PARTITION` override (`3/3` shapes exact against installed SGLang `get_pp_indices`), and fused shared experts, elastic `ep_join_rank_offset`, and `[1, 3, 3, 5]` launcher `gpu_id` numbering |
| Rejection controls (`C8`) | `17/17` refused | Indivisible `expert_intermediate_size`, redundant experts without `eplb`, indivisible `global_num_experts` under `eplb`, missing logical expert coverage in `physical_to_logical_map`, invalid `pcp_size=0`, `bool` `sp_size=True`, unknown `all2all_backend`, indivisible SGLang `attn_dp_size * attn_cp_size` and `decode_cp_size`, conflicting `attn_cp_size != moe_dp_size`, wrong `pp_layer_partition` stage count or layer sum, `ep_join_rank_offset` without `elastic_ep_initial_size`, `gpu_id >= gpus_per_node`, and default consumer refusals on multi-owner snapshots, uneven Granite schedules, and uneven calibration extraction |
| Fatal off-path default guard | `1/1` (`11/11` fields) | Default `DeclaredExpertLayout`, `RankPlacement`, `declared_manifest`, and `declared_sglang_manifest` omit all new optional JSON keys |
| Fatal reference manifest digests | `5/5` byte-identical | `m4_tp8` (`5,698 B`), `m5_tp1_dp8` (`5,698 B`), `rail_pp8` (`52,310 B`), `width_tp64` (`102,050 B`), `worked_example_tp4_pp2_dp2` (`10,832 B`) |
| Fatal prior placement study `--check` runs | `3/3` reproduced | `declared_expert_placement_v1` (PLACE-3), `sglang_declared_layout_v1` (PLACE-13), `declared_expert_variants_v1` (PLACE-7 and PLACE-11) |

## Scored consumer cells and physical sanity (`C7`)

- **Uneven expert ownership on live `HtsimStepSink` (`30` experts over `EP=8`,
  `decode8x2048` on `rnic-nn-fluid` at `400 Gbit/s`):**
  `declared_manifest(tp=1, dp=8, experts=DeclaredExpertLayout(num_layers=24, moe_layers=range(24), num_experts=30))`
  places `4` experts (`452,984,832 B` resident weights, `10,111 ns` per-layer
  compute) on ranks `0..5` and `3` experts (`377,487,360 B` resident weights,
  `9,549 ns` per-layer compute) on ranks `6..7`. Passing
  `local_experts_by_rank_from_manifest(manifest, layer_group="moe")` to
  `HtsimStepSinkConfig` conserves all `30` experts across the cluster:
  `6 * 452,984,832 + 2 * 377,487,360 = 3,472,883,712 B`, recovering the
  `452,984,832 B` (`6` remainder experts) silently dropped by the floor-divided
  `3`-expert-per-rank shortcut (`8 * 377,487,360 = 3,019,898,880 B`). Because
  each MoE layer's combine barrier waits for the `4`-expert ranks, the simulated
  step makespan is `448,764,528 ps` vs `435,276,528 ps` on the floor shortcut,
  an exact `+13,488,000 ps` (`24 * (10,111 - 9,549) = 13,488 ns`) shift.
- **All-owner projection and sharded vs unsharded `expert_parallel=False`
  compute:** With `expert_parallel=False` on `tp=1, dp=8` (`32` experts, `24`
  layers), `ExpertPlacementSnapshot.all_owners_from_manifest` retains all `8`
  owners on every one of the `768` `(layer, expert)` pairs while the opt-in
  `multi_owner="local-or-lowest"` policy resolves every expert to `local_rank=3`,
  producing `0` cross-rank routed network messages on decode. Recording the
  `1/8` expert tensor shard (`ExpertTensorShard(shard_rank=r, shard_count=8, intermediate_size_per_partition=256)`
  from `expert_intermediate_size=2048`) yields `242,664,000 ps` noncollective
  step duration vs `620,136,000 ps` when all `32` experts are held unsharded on
  every rank.
- **Granite schedule and calibration consumers:** Opting into
  `local_experts_by_rank` on `build_granite_execution_observations` prices rank
  `0` at `4` resident experts and rank `7` at `3` resident experts while keeping
  the default uniform check fail-closed. In `simllm/calibration/extraction.py`,
  `uneven_expert_ownership=True` emits `4` resident experts on bottleneck ranks
  (`expert_rank=0`) and `3` on tail ranks (`expert_rank=7`), and
  `ExternalOperationDatabase.query_moe(..., uneven_expert_ownership=True)` uses
  `ceil(30 / 8) = 4` bottleneck experts per rank, matching `local_num_experts=4`
  and strictly exceeding the default floor-divided `3`-expert query while
  leaving default `aiconfigurator_core` parity bit-identical.

## Reproduction

```bash
source .env.local.sh
PYTHONPATH=. python examples/declared_moe_sglang_completeness_v1/run_study.py --output-root <fresh-run-dir>
PYTHONPATH=. python examples/declared_moe_sglang_completeness_v1/run_study.py --check --output-root <fresh-check-dir>
```

`SIMLLM_HTSIM_RNIC` and `SIMLLM_TXT2BIN` select the native `htsim_rnic` and
`txt2bin` binaries used by `C7` and the nested PLACE-3, PLACE-13, and
PLACE-7/11 `--check` runs, and `SIMLLM_SGLANG_ENV` selects the Python
environment with the pinned SGLang commit `bfeae4e7` installed for `C5` and
`place13_study_check`.
