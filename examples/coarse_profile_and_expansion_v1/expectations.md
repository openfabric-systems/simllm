# Frozen expectations: Manifest-backed CoarseDeviceProfile and exact collective/control expansion (CORE-14, CORE-16)

This document pre-registers the expectations, exact closed-form oracles,
prospective behavioral sweeps, fatal guards, and fail-closed refusal controls
for tasks `CORE-14` and `CORE-16` as of commit
`a3381ac228bf255572d9064d7af9df3cb38f5f94`. No calibration claim against target
GPU or RNIC silicon is made (`"calibration_claim": false`); this study freezes
deterministic coarse-runtime topology resolution, exact ring remainder byte
conservation, and collision-free wide GOAL tag allocation.

## 1. Scope and preserved off-paths

1. **Manifest-backed `CoarseDeviceProfile` (`CORE-14`):**
   - Default `CoarseDeviceProfile()` keeps the fixed eight-GPU, eight-RNIC
     arithmetic rank mapping (`divmod(rank, 8)`) as its explicit off-path and
     continues to reject `gpus_per_node != 8` or `rnics_per_node != 8` when no
     manifests are bound.
   - Binding repository `PlacementManifest` and `FabricTopologyManifest`
     instances (`CoarseDeviceProfile.from_manifests(...)` or manifest fields on
     `CoarseDeviceProfile`) resolves each rank's physical node index, local GPU
     index, and shared or dedicated RNIC endpoint from the validated manifest
     pair, rejecting incomplete, mismatched, or unserved mappings before any
     runtime state, WQE ledger, or bookkeeping authority mutates.
   - Enabling manifest discovery on the equivalent eight-GPU, eight-RNIC
     two-node inventory must preserve every accepted `CORE-4` event, WQE,
     queue visit, byte count, and timestamp at zero residual.

2. **Exact ring remainder chunking and wide GOAL tag allocation (`CORE-16`):**
   - Default `allow_ring_remainder_chunking=False` and
     `allow_wide_goal_tags=False` preserve every existing rejection (`0`,
     sub-rank, and non-divisible ring payloads; `ControlWork` fanout above
     `1,024`; collective tags reaching `base_tag + 1,000,000`).
   - With `allow_ring_remainder_chunking=True`, a ring `all-reduce` of payload
     `B >= 0` across `W >= 2` ranks partitions the logical buffer into `W`
     shards (`q, r = divmod(B, W)`, shard `s` carrying `q + 1` bytes for
     `s < r` and `q` bytes otherwise) and advances shard `s = (i - t) % W`
     from rank index `i` to `(i + 1) % W` in round `t` (`0 <= t < 2 * (W - 1)`),
     skipping zero-byte links when `B < W` so total physical wire bytes equal
     `2 * (W - 1) * B` with zero lost or fabricated bytes.
   - With `allow_wide_goal_tags=True`, the control GOAL tag region begins at
     `max(base_tag + 1_000_000, max_collective_tag + 1)` and assigns each
     graph operation `j` a prefix-summed stride of
     `max(1024, len(destination_ranks))` for `ControlWork` (`1024` otherwise),
     keeping bounded-fanout non-overlapping baselines byte-identical while
     preventing tag collisions above `1,024` control destinations or above
     `1,000,000` collective tags and failing closed on 32-bit unsigned tag
     overflow (`> 4,294,967,295`).

## 2. Fatal guards (`6` guards)

- `G1_preregistration_lineage_and_hashes`: Freeze commit precedes `HEAD`,
  touches only `.gitattributes`, `expectations.json`, and `expectations.md`
  under this study directory, and matches on-disk SHA-256 digests.
- `G2_core4_baseline_and_default_off_preservation`: Tracked `CORE-4` files match
  their pre-registered SHA-256 digests, and executing `CORE-4` reproduces
  `summary.json` digest
  `5800bdb7bb0325adcab85e322d4ef0c7b45f051ff788501c7c1e0673230675ed` identically.
- `G3_preflight_immutability_on_rejected_manifests_and_graphs`: Every rejected
  profile or graph leaves `CoarseDeviceRuntime.last_report`,
  `AtlahsWqeLedger.records`, `KvLifecycleLedger`, and `RequestBookkeeper`
  completely unmutated.
- `G4_ring_remainder_exact_wire_byte_conservation`: Across every tested ring
  `all-reduce` `(W, B)` pair with `W >= 2`, summed physical transfer bytes
  equal `2 * (W - 1) * B` and logical completion `completed_bytes` equals `B`.
- `G5_global_goal_tag_uniqueness_across_collective_and_control`: Across every
  multi-operation graph mixing collective and wide control operations, the set
  of collective GOAL tags and the set of control WQE GOAL tags are disjoint and
  every control WQE within an execution carries a distinct 32-bit GOAL tag.
- `G6_host_wall_and_memory_envelope`: Total study wall time stays within `120`
  seconds and peak RSS stays within `4` GiB.

## 3. Exact closed-form oracles (`5` oracles)

- `E1_manifest_8x8_and_opt_in_core4_equivalence`: Replays all `CORE-4`
  families (`A`, `B`, `C`, `D`) under default `CoarseDeviceProfile()`, under
  manifest-backed `8x8` discovery, and under manifest-backed `8x8` plus
  `allow_ring_remainder_chunking=True` and `allow_wide_goal_tags=True`,
  requiring `0` event differences, `0` WQE differences, `0` tag differences,
  and `0 ps` timestamp residual.
- `E2_shared_nic_vs_dedicated_nic_manifest_contention`: Two 4-GPU nodes sending
  four concurrent `1 MiB` (`1,048,576 B`) synchronous control messages at
  `400 Gbit/s` (`20,971,520 ps` per serialization) under `gpus_per_nic` in
  `{1, 2, 4}` produce exact JCTs `(20,971,520, 41,943,040, 83,886,080) ps`,
  summed queue waits `(0, 41,943,040, 125,829,120) ps`, and distinct source
  RNIC counts `(4, 2, 1)`.
- `E3_non_arithmetic_interleaved_rank_manifest_locality`: Two-rank `2 MiB` ring
  `all-reduce` over ranks `(0, 1)` at `800 Gbit/s` NVLink (`10,485,760 ps` per
  `1 MiB` chunk) and `400 Gbit/s` RNIC (`20,971,520 ps` per `1 MiB` chunk)
  achieves `20,971,520 ps` with `0` WQEs and `4` NVLink visits under contiguous
  placement (`0, 1` on `host-alpha`) versus `41,943,040 ps` with `4` WQEs and
  `0` NVLink visits under interleaved placement (`0, 2` on `host-alpha`,
  `1, 3` on `host-beta`).
- `E4_ring_remainder_chunking_exact_conservation_and_makespan`: Four-node
  (`W = 4`, `6` rounds) ring `all-reduce` at `8 Gbit/s` (`1,000 ps/B`) across
  `B in {0, 1, 3, 4, 7, 9}` yields exact WQE counts `(0, 6, 18, 24, 24, 24)`,
  wire byte totals `(0, 6, 18, 24, 42, 54)`, makespans
  `(0, 6000, 6000, 6000, 12000, 18000) ps`, and for `B = 9` (`shards [3,2,2,2]`)
  the exact wave-shifted per-participant completion vector
  `((0, 17000), (1, 18000), (2, 18000), (3, 17000))`.
- `E5_wide_goal_tag_allocation_and_collective_overlap_avoidance`: On a
  `2,056`-rank manifest (`base_tag = 1000`), a collective plan occupying tags
  `(1001500, 1001501)` followed by synchronous control fanouts of `1,500` and
  `2,048` cross-node destinations shifts `control_region_start` to `1001502`,
  allocates `[1002526 .. 1004025]` and `[1004026 .. 1006073]`, emits `3,552`
  WQEs across `3,550` distinct tags, and achieves `0` tag collisions.

## 4. Prospective behavioral sweeps (`4` families, `13` instances)

- `B1_shared_nic_ratio_contention_ladder` (`3` instances): Varying
  `gpus_per_nic` across `{1, 2, 4, 8}` on an 8-GPU-per-node manifest strictly
  increases concurrent cross-node control makespan, strictly increases summed
  NIC queue wait, and halves active source RNIC endpoints at each step.
- `B2_manifest_locality_shift_sweep` (`3` instances): Varying cross-node ring
  neighbor crossings across `{0, 2, 4}` on a 4-rank manifest monotonically
  increases ring `all-reduce` JCT, increases RNIC WQE count `(0 < 12 < 24)`,
  and decreases NVLink visit count `(24 > 12 > 0)` while conserving total
  service bytes.
- `B3_ring_remainder_boundary_step_sweep` (`4` instances): Sweeping ring
  payload `B` across remainder boundaries `k * W - 1`, `k * W`, `k * W + 1` for
  `W in {3, 5, 8}` produces monotonically non-decreasing makespan, flat ceiling
  plateaus on `[k * W + 1, (k + 1) * W]` at `2 * (W - 1) * (k + 1)` single-byte
  slots, strict step increases at `k * W -> k * W + 1`, and exact agreement
  between `CoarseDeviceRuntime` WQE tags/bytes and GOAL projection messages.
- `B4_wide_control_fanout_and_adjacent_collective_sweep` (`3` instances):
  Sweeping control destination fanout across `{512, 1024, 1025, 1536, 2048}`
  adjacent to multi-round ring collectives scales source RNIC serialization
  linearly with cross-node destination count, preserves bounded-fanout
  (`<= 1024`) tag identity with the fixed-stride formula, and maintains zero
  tag overlap across interleaved collective and control operations.

## 5. Refusal controls (`8` controls)

- `R1_default_profile_rejects_non_8x8_without_manifests`
- `R2_default_off_path_rejects_zero_subrank_and_nondivisible_ring_payloads`
- `R3_default_off_path_rejects_control_fanout_above_1024_and_collective_tag_overlap`
- `R4_manifest_profile_rejects_missing_half_or_rank_set_mismatch`
- `R5_manifest_profile_rejects_host_disagreement_or_unserved_nic`
- `R6_runtime_preflight_rejects_unmapped_graph_rank_without_state_mutation`
- `R7_wide_goal_tags_reject_uint32_tag_overflow_before_state_mutation`
- `R8_manifest_profile_rejects_inconsistent_explicit_width_knobs`
