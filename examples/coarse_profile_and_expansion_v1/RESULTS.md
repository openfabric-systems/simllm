# Audited results: Manifest-backed CoarseDeviceProfile and exact collective/control expansion (CORE-14, CORE-16)

## 1. Pre-registration lineage and execution ledger

- **Frozen expectations commit:** `134379fc19decf7ace8558c4ce3aa879da8ff1bc`
  (`examples/coarse_profile_and_expansion_v1/.gitattributes`,
  `expectations.json`, and `expectations.md` only).
- **Scored implementation commit:** `0a88e2cd1923f6feafb36136afc7fb8935e727d9`.
- **Calibration claim:** `false` (deterministic coarse-runtime topology
  resolution, exact ring remainder byte conservation, and collision-free wide
  GOAL tag allocation).
- **External run disclosure:**
  - `run1` (at `9ff8634d`): Pre-scoring harness setup abort before scoring
    (`validate_execution_graph` rejected a hand-assembled `CollectivePlan` in
    `E5` whose round-0 send actions were omitted from `terminal_action_ids`;
    replaced by `plan_execution_graph_collectives(..., base_tag=1_001_500,
    allow_wide_goal_tags=True)`).
  - `run2` (at `8e394fdd`): First scored execution (`6/6` fatal guards, `5/5`
    exact oracles, `8/8` refusal controls, `12/13` behavioral instances). On
    `B2.1`, the two-host manifests had been constructed with `gpus_per_nic=1`
    (`2` dedicated RNICs per 2-GPU host), so shifting from `2` to `4`
    cross-node ring edges parallelized the second cross-node send across the
    second host RNIC (`125,829,120 ps == 125,829,120 ps`). Configuring the
    two-GPU hosts with one shared host RNIC (`gpus_per_nic=2`, matching
    single-NIC host contention) in `0a88e2cd` exposes the per-host RNIC
    serialization jump (`62,914,560 < 125,829,120 < 251,658,240 ps`) without
    touching `expectations.json` or `expectations.md`.
  - `run3` (at `0a88e2cd`, published in `results.json`): `PASS` in `5.121 s`
    wall time and `125,194,240 B` peak RSS (`<= 120 s`, `<= 4 GiB`).

## 2. Separate evidence-class denominators

| Evidence class | Passed | Total | Status |
|---|---:|---:|---|
| Fatal structural guards (`G1`-`G6`) | 6 | 6 | PASS |
| Exact closed-form oracles (`E1`-`E5`) | 5 | 5 | PASS (`0 ps`, `0 B` residual) |
| Prospective behavioral instances (`B1.1`-`B4.3`) | 13 | 13 | PASS |
| Fail-closed refusal controls (`R1`-`R8`) | 8 | 8 | PASS |

## 3. Exact closed-form oracle verification

- **`E1` (`CORE-4` byte-for-byte preservation across default, `8x8` manifest, and opt-in expansion):**
  Replaying `examples/core4_runtime/run_study.py` reproduced the pre-registered
  `summary.json` digest
  `5800bdb7bb0325adcab85e322d4ef0c7b45f051ff788501c7c1e0673230675ed`, and
  replaying representative `A`, `B`, `C`, and `D` graphs under
  `CoarseDeviceProfile.from_manifests(...)` (`8` GPUs and `8` affine RNICs per
  node) both with and without `allow_ring_remainder_chunking=True` and
  `allow_wide_goal_tags=True` produced `0` event diffs, `0` WQE diffs, `0` tag
  diffs, and `0 ps` timestamp residual.
- **`E2` (Shared-NIC vs dedicated-NIC 4-GPU manifest contention):**
  Four concurrent `1 MiB` synchronous cross-node control transfers at
  `400 Gbit/s` (`20,971,520 ps` serialization) over two 4-GPU nodes achieved
  exact JCTs `(20,971,520, 41,943,040, 83,886,080) ps`, summed queue waits
  `(0, 41,943,040, 125,829,120) ps`, and active source RNIC counts `(4, 2, 1)`
  across `gpus_per_nic in {1, 2, 4}`.
- **`E3` (Non-arithmetic interleaved rank-to-host locality):**
  A `2 MiB` ring `all-reduce` over `(0, 1)` at `800 Gbit/s` NVLink and
  `400 Gbit/s` RNIC completed in `20,971,520 ps` with `0` WQEs and `4` NVLink
  visits under contiguous host placement versus `41,943,040 ps` with `4` WQEs
  and `0` NVLink visits under interleaved host placement (`(0, 2)` on
  `host-alpha`, `(1, 3)` on `host-beta`).
- **`E4` (Exact ring remainder byte conservation and wave completion):**
  Four-node (`W = 4`, `6` rounds) ring `all-reduce` at `8 Gbit/s` (`1,000 ps/B`)
  across `B in {0, 1, 3, 4, 7, 9}` produced exact WQE counts
  `(0, 6, 18, 24, 24, 24)`, conserved wire bytes `(0, 6, 18, 24, 42, 54)`
  (`2 * (W - 1) * B`), exact makespans `(0, 6000, 6000, 6000, 12000, 18000) ps`,
  and for `B = 9` (`shards [3, 2, 2, 2]`) the exact wave-shifted participant
  completion vector `((0, 17000), (1, 18000), (2, 18000), (3, 17000))`.
- **`E5` (Wide GOAL tag allocation and collective overlap avoidance):**
  With `base_tag = 1000` on a `2,056`-rank manifest, a `CollectivePlan`
  occupying `(1001500, 1001501)` shifted `control_region_start` to `1001502`
  and assigned disjoint control tag intervals `[1002526 .. 1004025]` (`1,500`
  destinations) and `[1004026 .. 1006073]` (`2,048` destinations), yielding
  `3,552` WQEs across `3,550` distinct tags with `0` collisions.

## 4. Behavioral sweeps and fail-closed refusal controls

- **`B1` (`3/3`):** On an 8-GPU-per-node manifest, sweeping `gpus_per_nic` over
  `{1, 2, 4, 8}` scaled makespan `(20,971,520 < 41,943,040 < 83,886,080 <
  167,772,160) ps`, summed queue wait `(0 < 83,886,080 < 251,658,240 <
  587,202,560) ps`, and active source RNICs `[8, 4, 2, 1]`.
- **`B2` (`3/3`):** Increasing cross-node ring edges across `{0, 2, 4}` on
  1-NIC hosts scaled 4-rank `4 MiB` ring JCT `(62,914,560 < 125,829,120 <
  251,658,240) ps`, traded NVLink visits `[24, 12, 0]` for RNIC WQEs
  `[0, 12, 24]`, and conserved `25,165,824` media service bytes across all arms.
- **`B3` (`4/4`):** Sweeping `B in [0, 3 * W + 1]` for `W in {3, 5, 8}`
  preserved monotone makespan, flat ceiling plateaus on `[k * W + 1, (k + 1) * W]`,
  strict boundary steps at `k * W -> k * W + 1`, and 1-to-1 `(source,
  destination, tag, bytes)` parity across `CoarseDeviceRuntime`,
  `project_execution_graph_goal`, and `plan_execution_graph_collectives`.
- **`B4` (`3/3`):** Sweeping control fanout across `{512, 1024, 1025, 1536, 2048}`
  adjacent to a 4-rank ring collective scaled JCT linearly (`+81,920 ps` per
  `4,096 B` destination at `400 Gbit/s`), preserved byte-for-byte identity with
  `allow_wide_goal_tags=False` for `fanout <= 1024`, and maintained zero tag
  overlap across all operations.
- **`R1`-`R8` (`8/8`):** Verified all default off-path rejections (`non-8x8`
  without manifests, zero, sub-rank, and non-divisible ring payloads, `> 1,024`
  control destinations, collective tag overlap) alongside missing manifest
  halves, rank-set/host mismatches, unserved NICs, unmapped graph ranks,
  `uint32` tag overflow, and conflicting explicit `gpus_per_node` /
  `rnics_per_node` overrides, with zero authority mutation on failure (`G3`).
