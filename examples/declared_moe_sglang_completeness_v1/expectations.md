# Pre-Registered Expectations: PLACE-8, PLACE-14, and PLACE-15

## Scope and Governing Question

Can SimLLM represent the remaining declared mixture-of-experts (MoE) dimensions
in `DeclaredExpertLayout` and `RankPlacement` (`PLACE-15`), the remaining
opt-in layout mechanisms of the pinned SGLang `bfeae4e7` runtime in
`declared_sglang_manifest` (`PLACE-14`), and the explicit uneven-ownership and
all-owner consumer projections across `ExpertPlacementSnapshot`,
`HtsimStepSink`, the vLLM Granite execution schedule, and the calibration
extraction and external database surfaces (`PLACE-8`), while keeping every
option-absent manifest, prior qualification study, and default refusal byte
identical?

## Baseline and Fatal Compatibility Identities

1. **Five locked vLLM reference manifest digests:** `worked_example_tp4_pp2_dp2`,
   `m4_tp8`, `rail_pp8`, `m5_tp1_dp8`, and `width_tp64` must keep their frozen
   byte lengths and SHA-256 digests without a single byte of drift.
2. **Three prior placement qualification harnesses:** driving `--check` on
   `examples/declared_expert_placement_v1/run_study.py`,
   `examples/sglang_declared_layout_v1/run_study.py`, and
   `examples/declared_expert_variants_v1/run_study.py` must reproduce their
   tracked `results.json` summaries.
3. **Option-absent fail-closed defaults:** omitting the new opt-in fields must
   leave every existing `RankPlacement` serialization unchanged and retain the
   default multi-owner snapshot refusal, the default uniform Granite schedule
   check, the default extraction divisibility refusal, and the default
   external-database floor-division formula.

## Structural Exact Guards and Executable Framework Oracle

- **Cell C1 (`PLACE-15` and `PLACE-14`, expert tensor shard):** opting into
  `record_expert_tensor_shard` or `expert_intermediate_size` emits
  `RankPlacement.expert_tensor_shard` with `(shard_rank, shard_count)` and
  optional `intermediate_size_per_partition`, matching vLLM's flattened
  `DP * PCP * TP` partition when `use_ep` is false (`shard_count = 1` when
  `use_ep` is true) and SGLang's `moe_tp = tp // ep_size // moe_dp_size`
  partition inside each MoE tensor group.
- **Cell C2 (`PLACE-15`, EPLB redundant physical experts and rebalancing
  epochs):** declaring `num_redundant_experts` and an optional
  `physical_to_logical_map` evaluates EPLB divisibility on
  `global_num_experts = num_experts + num_redundant_experts` (`30 + 2 = 32`
  divisible by `ep_size = 8`), downgrades a declared `round_robin` strategy to
  `linear`, emits `local_physical_expert_map` alongside `local_expert_ids`, and
  advances `placement_epoch` across rebalancing maps.
- **Cell C3 (`PLACE-15`, explicit `sp_size`, `pcp_size`, and
  `all2all_backend`):** `declared_resolved_placement_strategy` derives
  `use_all2all_kernels = use_ep and (dp > 1 or pcp_size > 1 or sp_size > 1)`
  and `needs_round_robin_routing_tables` from `deepep_low_latency` and
  `nixl_ep`, and `declared_manifest` emits the `(dp, pp, pcp, tp)` rank space
  and `pcp` membership when `pcp > 1`.
- **Cell C4 (`PLACE-14`, SGLang attention DP, attention CP, and decode CP):**
  `declared_sglang_manifest` emits `attn_dp`, `attn_cp`, `attn_tp`, and `dcp`
  memberships when opted in, and shares `attn_cp` onto `moe_dp` when
  `attn_cp_size > moe_dp_size`, matching `initialize_model_parallel` in the
  pinned SGLang package.
- **Cell C5 (`PLACE-14`, `SGLANG_PP_LAYER_PARTITION` override and framework
  oracle):** `declared_sglang_pipeline_partition` and
  `declared_sglang_manifest` honor explicit pipeline layer partitions and agree
  stage for stage with `sglang.srt.distributed.utils.get_pp_indices` executed
  in `SIMLLM_SGLANG_ENV` with `SGLANG_PP_LAYER_PARTITION` set.
- **Cell C6 (`PLACE-14`, SGLang EPLB maps, fused shared experts, elastic EP
  joiner offset, and launcher GPU IDs):** `declared_sglang_manifest` supports
  non-identity EPLB maps, redundant physical copies, `num_fused_shared_experts`
  (`fused_shared_expert_ids`), `ep_join_rank_offset` with
  `elastic_ep_initial_size`, and `base_gpu_id` plus `gpu_id_step` launcher GPU
  numbering.

## Scored Prospective Behavioral and Theoretical-Closeness Rows (`PLACE-8`)

Cell C7 scores `7` prospective quantitative predictions across the consumers:

1. **Live uneven-ownership `HtsimStepSink` makespan (`decode8x2048`, `W = 8`,
   `30` experts on `rnic-nn-fluid` at `400 Gbit/s`):** ranks `0..5` own `4`
   experts (`452,984,832` weight bytes, `10,111` ns per layer) and ranks
   `6..7` own `3` experts (`377,487,360` weight bytes, `9,549` ns per layer),
   yielding exact step makespan `448,764,528` ps.
2. **Makespan separation against the floor-divided `3`-expert shortcut:**
   floor-dividing `30 // 8 = 3` across all `8` ranks under-predicts makespan at
   `435,276,528` ps; the uneven projection restores the exact
   `13,488,000` ps (`24 * 562,000` ps) bottleneck compute difference.
3. **Cluster HBM weight-byte conservation across uneven EP ranks:** summing
   per-rank resident weight bytes across the `8` ranks conserves
   `3,472,883,712` bytes (`6 * 452,984,832 + 2 * 377,487,360`), recovering the
   `452,984,832` bytes (`6` remainder experts across `24` layers) silently lost
   by floor division (`3,019,898,880` bytes).
4. **All-owner `ExpertPlacementSnapshot` (`local-or-lowest`) zero-fabric
   routing:** projecting an `expert_parallel=False` `8`-rank manifest for
   `engine_rank = 3` maps all `768` `(layer, expert)` pairs to local owner `3`
   and emits `0` cross-rank MoE dispatch or combine messages.
5. **All-owner sharded vs unsharded noncollective step latency:** sharding
   `moe_intermediate_size` across `DP * TP = 8` on an all-owner rank yields
   `242,664,000` ps (`24 * 10,111,000` ps), whereas an unsharded `ep_size = 1`
   full replica yields `620,136,000` ps (`24 * 25,839,000` ps).
6. **Granite vLLM uneven execution schedule:** opting into uneven expert
   ownership on `30` experts across `8` ranks builds a valid
   `ExecutionObservations` schedule whose rank `0` expert compute operations
   stream `4` resident experts while rank `7` streams `3` resident experts.
7. **Calibration extraction and `ExternalOperationDatabase` remainder
   preservation:** opting into uneven expert ownership in calibration
   extraction prices `4` resident experts on remainder-bearing ranks and `3` on
   tail ranks instead of refusing `30 % 8 != 0`, and opting into
   `uneven_expert_ownership=True` in `ExternalOperationDatabase` prices
   `ceil(30 / 8) = 4` experts (`sol_mem` strictly above the `3`-expert floor
   default).

## Rejection Control Family

Cell C8 verifies `17` fail-closed `ValueError` and `ModelExtractionError`
controls covering indivisible tensor shards, invalid EPLB redundant expert
configurations, incomplete `physical_to_logical_map` tables, invalid widths and
backend names, illegal SGLang parallel combinations, out-of-range launcher GPU
IDs, and the three preserved default consumer refusals.
