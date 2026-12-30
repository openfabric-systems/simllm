# Optional NCCL collective algorithm builders over the GPU service model (COMP-14)

This expectations-only freeze precedes the COMP-14 implementation and its first
study execution. All evaluations run on a declared synthetic GPU architecture
profile (`calibration_claim: false`,
`evidence_class: "declared_model_not_hardware_measurement"`).

## Scope and physical closed forms

`simllm.compute.nccl` models each collective on one GPU as a double-buffered
channel-CTA kernel (`LDG` from `MemorySpace.HBM` followed by `STG` to
`MemorySpace.NVLINK`) scheduled on `SmSchedulerModel` alongside compute and
memory tasks. COMP-14 adds optional algorithm builders for tree all-reduce,
reduce-scatter, all-gather and all-to-all behind an explicit `(collective,
algorithm)` selector while keeping ring all-reduce as the exact identity
baseline:

1. **Ring all-reduce (`collective="all-reduce"`, `algorithm=None` or `"ring"`):**
   Delegates directly to `nccl_ring_allreduce_launch`,
   `nccl_ring_allreduce_task` and `nccl_ring_egress_bytes`. Per-rank egress is
   `B_ring_ar(P, W) = 2 * (W - 1) * (P // W)` bytes, preserving
   `simllm-nccl-ring-egress-v1` identities, timestamps, counters and concurrent
   task ordering identically.
2. **Double-binary-tree all-reduce (`collective="all-reduce"`, `algorithm="tree"`):**
   Models NCCL's complementary double binary tree (`ncclGetBtree` over `0 .. W-1`
   paired with its mirror `r -> W - 1 - r` for even `W` and `r -> (r + 1) % W`
   for odd `W`), splitting `P` into two halves of `P // 2` bytes across `T_0`
   and `T_1`. Each rank `r` transmits `deg_T0(r) + deg_T1(r)` half-payloads
   (one upward reduce send if `parent(r)` exists plus one downward broadcast
   send per child):
   `B_tree_ar(P, W, r) = (deg_T0(r) + deg_T1(r)) * (P // 2)`.
   When `rank is None`, the builder emits the bottleneck rank
   `max_r B_tree_ar(P, W, r)` (`P` at `W = 2`, `3 * P // 2` at `W = 3`, and
   constant `2 * P` for every `W >= 4`). Cluster-wide egress across all `W`
   ranks satisfies exact conservation with ring all-reduce:
   `sum_{r=0}^{W-1} B_tree_ar(P, W, r) = 2 * (W - 1) * P = W * B_ring_ar(P, W)`.
3. **Ring reduce-scatter (`collective="reduce-scatter"`, `algorithm="ring"`):**
   For full per-rank input buffer `P`, runs `W - 1` ring steps of `P // W`
   bytes: `B_rs(P, W) = (W - 1) * (P // W)`.
4. **Ring all-gather (`collective="all-gather"`, `algorithm="ring"`):**
   For full per-rank gathered output buffer `P` (`P // W` input slice per rank),
   runs `W - 1` ring forwarding steps of `P // W` bytes:
   `B_ag(P, W) = (W - 1) * (P // W)`. Together,
   `B_rs(P, W) + B_ag(P, W) = B_ring_ar(P, W)`.
5. **Pairwise all-to-all (`collective="all-to-all"`, `algorithm="pairwise"`):**
   For full per-rank send buffer `P`, uniform routing transmits `P // W` bytes
   to each of the `W - 1` remote peers (`B_a2a(P, W) = (W - 1) * (P // W)`),
   excluding the on-rank self-slice. When explicit `peer_send_bytes` of length
   `W` and `rank` are supplied (`sum(peer_send_bytes) == P`), remote NVLink
   egress is `sum_{j != rank} peer_send_bytes[j]`.

## Fatal guards (`G1`-`G5`, unscored)

- `G1`: Omitting `collective`/`algorithm` or passing
  `collective="all-reduce", algorithm="ring"` produces object-equal
  `KernelLaunch` and `GpuTask` instances and identical isolated and concurrent
  `SmSchedulerModel` estimates (`0`-cycle and `0`-byte difference across all 24
  identity-grid configurations and 4 concurrent task-order controls).
- `G2`: Every emitted kernel across all 5 builders satisfies double-buffered
  register order (`LDG`, `LDG`, `STG`, `LDG`, `STG`, ... for `chunk_count >= 2`)
  and conserves `estimate.hbm_transacted_bytes == estimate.nvlink_transacted_bytes == expected_egress_bytes`.
- `G3`: Every isolated estimate satisfies the single-server NVLink egress lower
  bound `duration_cycles >= (egress_bytes // chunk_bytes) * ceil(chunk_bytes / nvlink_bw) + nvlink_latency_cycles`.
- `G4`: `ncclGetBtree` over every `W` in `(2, 3, 4, 6, 8, 12, 16, 32, 64)` forms
  a valid loop-free spanning binary tree rooted at rank `0` with `W - 1`
  reciprocal parent-child edges.
- `G5`: Distinct `(collective, algorithm, rank)` selections produce distinct
  `implementation_id` and `trace_id` strings while keeping the ring baseline
  prefix `simllm-nccl-ring-egress-v1` untouched.

## Exact oracles (`E1`-`E5`, `0` byte / `0` cycle residual)

- `E1` (Ring baseline identity): Across all `24` `(P, W, warps)` cells in
  `{65536, 131072} x {2, 4, 8} x {1, 2, 4, 8}` and `4` concurrent two-task
  schedules (`[ring, compute]`, `[compute, ring]`, `[ring, memory]`,
  `[memory, ring]`), selector-omitted and explicit `"ring"` estimates match
  `nccl_ring_allreduce_launch` / `nccl_ring_allreduce_task` on every cycle
  timestamp (`submitted`, `eligible`, `started`, `finished`, `completed`),
  counter and task order at `0` residual.
- `E2` (Reduce-scatter + all-gather byte decomposition): Across
  `W in (2, 4, 8, 16, 32, 64)` at `P = 393,216` B,
  `B_rs(P, W) == B_ag(P, W) == (W - 1) * (P // W)` and
  `B_rs(P, W) + B_ag(P, W) == B_ring_ar(P, W)` with `0`-byte residual in both
  helper closed forms and `SmSchedulerModel` transacted HBM/NVLink counters.
- `E3` (Double-binary-tree cluster conservation and `W = 2` equivalence):
  Across `W in (2, 3, 4, 6, 8, 12, 16, 32, 64)` at `P = 393,216` B,
  `sum_{r=0}^{W-1} B_tree_ar(P, W, r) == 2 * (W - 1) * P == W * B_ring_ar(P, W)`.
  At `W = 2`, `B_tree_ar(P, 2, 0) == B_tree_ar(P, 2, 1) == P` and
  `duration_cycles(tree, W=2) == duration_cycles(ring, W=2)` to `0` cycles.
  For every `W in (4, 6, 8, 12, 16, 32, 64)`, `B_tree_ar(P, W, rank=0) == P`
  and `B_tree_ar(P, W, rank=None) == B_tree_ar(P, W, rank=1) == 2 * P`.
- `E4` (Uniform and skewed pairwise all-to-all egress): Across
  `W in (2, 4, 8, 16, 32, 64)` at `P = 393,216` B, uniform `B_a2a(P, W) == (W - 1) * (P // W)`.
  On `W = 4, P = 65,536` B, explicit `peer_send_bytes` for `25%`, `75%` and
  `100%` remote fractions transact exact `16,384`, `49,152` and `65,536` B on
  NVLink, with `uniform_75pct` matching `peer_send_bytes=None` to `0` cycles.
- `E5` (Saturated NVLink serialization slope): At `warps_per_channel = 8`,
  `channels = 2`, `chunk_bytes = 64`, `P = 393,216` B, `W = 4`, doubling the
  per-rank egress from `reduce-scatter` (`294,912` B, `4,608` chunks) to
  `ring all-reduce` (`589,824` B, `9,216` chunks) at `16` B/cycle (`4`
  cycles/chunk) shifts `SmSchedulerModel` `duration_cycles` by the exact NVLink
  serialization delta `4,608 * 4 = 18,432` cycles (`0`-cycle residual) once the
  pipeline is egress-saturated.

## Prospective behavioral relations (`B1`-`B6`)

- `B1` (Width-tail scaling `W = 2 -> 4 -> 8 -> 16 -> 32 -> 64` at fixed
  `P = 393,216` B): `duration_cycles` for `ring all-reduce`, `reduce-scatter`,
  `all-gather` and uniform `all-to-all` strictly increases across every width
  step (`2 < 4 < 8 < 16 < 32 < 64`), whereas bottleneck `tree all-reduce`
  (`rank=None`) remains strictly constant (`0`-cycle change across
  `4, 8, 16, 32, 64`), and the tree-minus-ring cycle gap strictly shrinks across
  `4 > 8 > 16 > 32 > 64`.
- `B2` (Decomposition launch/drain penalty): For every
  `W in (2, 4, 8, 16, 32, 64)`,
  `duration_cycles(rs, W) == duration_cycles(ag, W) < duration_cycles(ring_ar, W)`,
  and two sequential kernels `duration_cycles(rs, W) + duration_cycles(ag, W)`
  strictly exceed single-kernel `duration_cycles(ring_ar, W)` while transacting
  identical total bytes.
- `B3` (Intra-collective tree rank asymmetry): For every `W in (4, 8, 16, 64)`,
  `duration_cycles(tree_ar, rank=0) < duration_cycles(ring_ar) < duration_cycles(tree_ar, rank=1)`.
- `B4` (Skewed all-to-all load and NVLink bandwidth sensitivity): On `W = 4,
  P = 65,536` B,
  `duration_cycles(high_locality_25pct) < duration_cycles(uniform_75pct) < duration_cycles(hot_remote_100pct)`,
  and halving `nvlink_bandwidth_bytes_per_cycle` (`16 -> 8`) strictly increases
  `duration_cycles` for all 5 builders.
- `B5` (Warp concurrency convergence): Across `warps_per_channel in (1, 2, 4, 8)`
  on `W = 4, P = 65,536` B, `duration_cycles` is monotonically non-increasing
  (`w=1 > w=8`) for all 4 new builders (`tree_ar`, `rs`, `ag`, `a2a`).
- `B6` (Concurrent compute overlap on `SmSchedulerModel`): Co-scheduling an ALU
  compute task alongside each of the 5 builders (`sm_count = 2`, `channels = 2`,
  `warps_per_channel = 4`, `registers_per_thread = 32`) overlaps compute under
  NVLink drain (`concurrent.duration_cycles < net.duration_cycles + compute.duration_cycles`)
  while conserving `100%` of HBM and NVLink bytes.

## Refusal controls (`R1`-`R6`)

- `R1`: Passing `algorithm=None` for `"reduce-scatter"`, `"all-gather"` or
  `"all-to-all"` rejects with `ValueError`.
- `R2`: Unknown collective or unsupported `(collective, algorithm)` pair
  (`("all-reduce", "pairwise")`, `("all-to-all", "tree")`,
  `("reduce-scatter", "tree")`, `("broadcast", "ring")`) rejects with
  `ValueError`.
- `R3`: Invalid `world_size < 2`, `registers_per_thread < 2`, non-positive or
  boolean integer parameters reject across all builders.
- `R4`: Non-divisible byte shapes (`payload_bytes % 2 != 0` for tree,
  `payload_bytes % world_size != 0` for ring/all-to-all, or per-warp share not
  divisible by `chunk_bytes`) reject with `ValueError`.
- `R5`: Out-of-range or boolean `rank` (`rank = -1`, `rank = W`, `rank = True`)
  rejects with `ValueError`.
- `R6`: Malformed `peer_send_bytes` on `all-to-all` (`rank=None`, wrong length,
  negative entry, sum mismatch with `payload_bytes`, or zero remote egress)
  rejects with `ValueError`.
