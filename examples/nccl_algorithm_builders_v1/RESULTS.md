# Optional NCCL collective algorithm builders over the GPU service model (COMP-14)

## Provenance and run ledger

- Task closed: `COMP-14`
- Expectations freeze commit: `715e7f54b6be66f9c4133b27d9668634956fc5af`
- Frozen `expectations.json` LF SHA-256:
  `0d8ece5f95fce6bbdb044be65c397af6e91a9cc4ce313079214c72384316c251`
- Frozen `expectations.md` LF SHA-256:
  `db8de9efe43030f46cd9eee8d2a4c891ab67b5af2d300c109743f2beac50e412`
- Evidence class: `declared_model_not_hardware_measurement`
  (`calibration_claim: false`)
- Scored implementation commit: `ac11b7b7535e8047784c3e1f5280418cd339da94`
- External run directory variable: `SIMLLM_DATA_ROOT` (`comp14-runs/run1`,
  first and only execution, preserved untouched)
- Scored `run1/results.json` SHA-256:
  `5eab0ba2e22af755ddb3c76de0f208803691b513bf37c85b30a3c9cd7685a944`
- Scored `run1/width_sweep.csv` SHA-256:
  `b854c031d54920283955b4ec2ae5159d440da36a0514f7a525d777be6c97a2bb`

## Mechanism summary

`simllm.compute.nccl` models each collective on one GPU as a double-buffered
channel-CTA kernel (`LDG` from `MemorySpace.HBM` followed by `STG` to
`MemorySpace.NVLINK`) scheduled on `SmSchedulerModel` alongside compute and
memory tasks. `COMP-14` adds explicit `(collective, algorithm)` selection
(`nccl_collective_launch`, `nccl_collective_task`,
`nccl_collective_egress_bytes`) plus dedicated builders:

1. **Ring all-reduce (`collective="all-reduce"`, `algorithm=None` or `"ring"`):**
   Delegates directly to `nccl_ring_allreduce_launch`,
   `nccl_ring_allreduce_task` and `nccl_ring_egress_bytes`
   (`2 * (W - 1) * (P // W)` bytes), preserving `simllm-nccl-ring-egress-v1`
   identities, timestamps, counters and concurrent task ordering identically.
2. **Double-binary-tree all-reduce (`collective="all-reduce"`,
   `algorithm="tree"`):**
   Implements NCCL's `ncclGetBtree` in-order bit-tree (`nccl_btree_neighbors`)
   paired with its mirror tree (`nccl_double_binary_tree_neighbors`,
   `r -> W - 1 - r` for even `W` and `r -> (r + 1) % W` for odd `W`), splitting
   `P` into `P // 2` halves per tree. Each rank `r` transmits
   `(deg_T0(r) + deg_T1(r)) * (P // 2)` bytes; `rank=None` emits the bottleneck
   rank `max_r` (`P` at `W = 2`, `3 * P // 2` at `W = 3`, and `2 * P` for every
   `W >= 4`).
3. **Ring reduce-scatter (`collective="reduce-scatter"`, `algorithm="ring"`):**
   `(W - 1) * (P // W)` bytes across `W - 1` ring steps.
4. **Ring all-gather (`collective="all-gather"`, `algorithm="ring"`):**
   `(W - 1) * (P // W)` bytes across `W - 1` ring steps, satisfying
   `B_rs(P, W) + B_ag(P, W) == B_ring_ar(P, W)`.
5. **Pairwise all-to-all (`collective="all-to-all"`, `algorithm="pairwise"`):**
   `(W - 1) * (P // W)` remote bytes under uniform routing, or
   `sum_{j != rank} peer_send_bytes[j]` when explicit `peer_send_bytes` and
   `rank` are supplied.

## Separate evidence ledgers

Evidence classes are reported separately and never summed into one denominator.

### Unscored fatal guards (`5/5` held)

| Guard | Requirement | Outcome |
|---|---|---|
| `G1` | Default-omitted and explicit `("all-reduce", "ring")` selectors produce object-equal `KernelLaunch`/`GpuTask` and `0`-cycle/`0`-byte differences across `24` isolated cells and `4` concurrent task orders | Held |
| `G2` | Double-buffered `LDG, LDG, STG, LDG, STG` register trace and `hbm_transacted_bytes == nvlink_transacted_bytes == expected_egress_bytes` hold across all `30` width-sweep kernels | Held |
| `G3` | `duration_cycles >= (egress_bytes // chunk_bytes) * ceil(chunk_bytes / nvlink_bw) + nvlink_latency_cycles` holds on every isolated run | Held |
| `G4` | `nccl_btree_neighbors` forms a loop-free spanning binary tree rooted at rank `0` with `W - 1` reciprocal edges across `W in (2, 3, 4, 6, 8, 12, 16, 32, 64)` | Held |
| `G5` | Distinct `(collective, algorithm, world_size, rank)` builders emit distinct `implementation_id` and `trace_id` values while preserving `simllm-nccl-ring-egress-v1` | Held |

### Exact oracles (`5/5` passed at `0` residual)

| Oracle | Configuration | Predicted closed form | Measured (`run1`) | Residual |
|---|---|---|---|---|
| `E1` | `24` `(P, W, warps)` cells + `4` concurrent `[ring, compute/memory]` orders | Identical `submitted`, `eligible`, `started`, `finished`, `completed` timestamps and byte counters to `nccl_ring_allreduce_*` | `24/24` isolated and `4/4` concurrent estimates object-equal | `0 cycles / 0 B` |
| `E2` | `W in (2, 4, 8, 16, 32, 64)` at `P = 393,216` B | `B_rs == B_ag == (W - 1) * (P // W)` and `B_rs + B_ag == B_ring_ar` | `196,608` (`W=2`) up to `387,072` B (`W=64`), summing to `393,216 .. 774,144` B | `0 B` |
| `E3` | `W in (2, 3, 4, 6, 8, 12, 16, 32, 64)` at `P = 393,216` B | `sum_r B_tree_ar(P, W, r) == 2 * (W - 1) * P == W * B_ring_ar`; `duration(tree, W=2) == duration(ring, W=2)`; `rank=0 -> P`, `rank=1/None -> 2 * P` (`W >= 4` even) | Exact cluster sums `786,432 .. 49,545,216` B; `W=2` both `24,877` cycles; `W >= 4` bottleneck `49,453` cycles (`786,432` B) | `0 cycles / 0 B` |
| `E4` | Uniform `W = 2..64` + skewed `W = 4, P = 65,536` B (`25%`, `75%`, `100%` remote) | `16,384`, `49,152`, `65,536` B NVLink egress; `uniform_75pct` matches `peer_send_bytes=None` | `16,384` (`1,895` cyc), `49,152` (`5,159` cyc == `5,159` cyc `None`), `65,536` (`6,791` cyc) | `0 cycles / 0 B` |
| `E5` | Saturated NVLink slope at `W = 4, P = 393,216` B, `warps = 8`, `16` B/cycle | `duration(ring_ar) - duration(rs) == 4,608 * 4 == 18,432` cycles | `37,165 - 18,733 = 18,432` cycles | `0 cycles` |

### Prospective behavioral relations (`6/6` passed)

| Relation | Prediction | Measured (`run1`, cycles) | Verdict |
|---|---|---|---|
| `B1` | Width-tail `W = 2..64`: `ring_ar`, `rs`, `ag`, `a2a` strictly climb; bottleneck `tree_ar` stays flat across `4..64`; `tree - ring` gap strictly shrinks | `ring_ar`: `24,877 -> 37,165 -> 43,309 -> 46,381 -> 47,917 -> 48,685`; `rs`/`ag`/`a2a`: `12,589 -> 18,733 -> 21,805 -> 23,341 -> 24,109 -> 24,493`; `tree_ar`: `49,453` across `4..64`; gap `12,288 -> 6,144 -> 3,072 -> 1,536 -> 768` | PASS |
| `B2` | `duration(rs) == duration(ag) < duration(ring_ar) < duration(rs) + duration(ag)` across `W = 2..64` | Holds at every `W` (e.g. `W = 8`: `21,805 < 43,309 < 43,610`, `+301`-cycle second-kernel drain overhead) | PASS |
| `B3` | Tree rank asymmetry `duration(tree, rank=0) < duration(ring) < duration(tree, rank=1)` across `W in (4, 8, 16, 64)` | `24,877 < {37,165, 43,309, 46,381, 48,685} < 49,453` cycles | PASS |
| `B4` | Skewed `all-to-all` `25% < 75% < 100%` remote and NVLink `16 -> 8` B/cycle halving slowdown across all `5` builders | Skewed: `1,895 < 5,159 < 6,791` cycles; all `5/5` builders strictly slower at `8` B/cycle | PASS |
| `B5` | Warp concurrency `warps_per_channel in (1, 2, 4, 8)` monotonically non-increasing (`w=1 > w=8`) across all `4` new builders | Holds across `tree_ar`, `rs`, `ag`, `a2a` | PASS |
| `B6` | Co-scheduled ALU task overlaps under NVLink drain (`concurrent < net + compute`) with `100%` byte conservation across all `5` builders | Holds across all `5/5` builders | PASS |

### Refusal controls (`6/6` passed)

| Control | Perturbation | Outcome |
|---|---|---|
| `R1` | `algorithm=None` on `"reduce-scatter"`, `"all-gather"` or `"all-to-all"` | Rejected (`ValueError`) |
| `R2` | Unsupported `(collective, algorithm)` pairs (`("all-reduce", "pairwise")`, `("all-to-all", "tree")`, `("reduce-scatter", "tree")`, `("broadcast", "ring")`) | Rejected (`ValueError`) |
| `R3` | `world_size < 2`, `registers_per_thread < 2` or boolean `world_size` | Rejected (`ValueError`) |
| `R4` | Non-divisible `payload_bytes` or per-warp chunk shares | Rejected (`ValueError`) |
| `R5` | Out-of-range or boolean `rank` (`-1`, `W`, `True`) | Rejected (`ValueError`) |
| `R6` | Malformed `peer_send_bytes` (`rank=None`, wrong length, negative entry, sum mismatch, or zero remote bytes) | Rejected (`ValueError`) |

## Limitations and non-claims

- As with `nccl_ring_allreduce_launch`, these builders model the per-GPU HBM
  load and NVLink egress half over `SmSchedulerModel` on a declared architecture
  (`calibration_claim: false`); receiving-HBM ingress, reduction ALU lanes,
  per-peer multi-link topology and CPU proxy service remain `COMP-31` and
  `COMP-15`.
