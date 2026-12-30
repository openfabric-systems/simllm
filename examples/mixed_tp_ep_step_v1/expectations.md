# Intra-node tensor parallelism with cross-node expert parallelism (BACK-44)

This expectations-only freeze precedes the BACK-44 implementation and its first
study execution. All timing rates in this study are declared analytic or
declared packet-domain inputs (`calibration_claim: false`).

## Mechanism and causal-level ordering invariant

In a mixed deployment with intra-node tensor parallelism `S_TP` properly
contained inside a multi-node expert-parallel group `S_EP` (`S_TP < S_EP`, for
example `tp_ranks=(0, 1)` on node `a` and `ep_ranks=(0, 1, 2, 3)` across nodes
`a` and `b`), each transformer layer emits:

1. Per-rank compute `layer-l:rank-r:compute` for every `r` in `S_EP`.
2. One or more intra-node tensor-parallel Ring all-reduces on `S_TP`, depending
   only on `{rank-r:compute : r in S_TP}`.
3. Cross-node expert-parallel dispatch and combine pairwise all-to-allvs on
   `S_EP`, depending on both the last tensor-parallel collective on `S_TP` and
   `{rank-r:compute : r in S_EP \ S_TP}`.

Previously, `_validate_artifact_ordering` required every operation in causal
stage `G_{k+1}` to have every operation in `G_k` as an ancestor, rejecting
`tp-attention` because non-TP ranks `r in S_EP \ S_TP` do not participate in
`tp-attention`.

Sequential causal-level artifacts `G_0, ..., G_{m-1}` preserve exact DAG
makespan (`0 ps` distortion) and invent zero rank-local order when any pair
`(u in G_k, v in G_{k+1})` with `u not in ancestors[v]` satisfies all three
conditions:

- **C1 (Pure compute stage):** Every operation `w` in `G_k` is an executable
  `ComputeWork` with a declared `nominal_duration_ps`.
- **C2 (Duration dominance):** `v` depends on at least one `p` in
  `G_k & ancestors[v]`, and `u.work.nominal_duration_ps <= max(p.work.nominal_duration_ps for p in G_k & ancestors[v])`,
  so `u` finishes no later than `G_k`'s required barrier for `v` and adds
  `0 ps` to `G_k`'s makespan.
- **C3 (Strict rank idleness until common synchronization join):** `R(u)` is
  disjoint from `R(z)` for every operation `z` in intermediate stages
  `G_{k+1}, ..., G_{j-1}` up to the earliest subsequent stage `G_j` (`j > k + 1`)
  touching `R(u)` or depending on `u`, and every operation `w` in `G_j` has
  both `u` and every operation of `G_{j-1}` in `ancestors[w]`.

Any graph violating C1, C2 or C3 (such as serializing independent operations,
bypassing a longer non-TP compute branch that overlaps the TP collective,
sharing a rank without a dependency, or leaving a trailing unjoined branch)
must continue to reject before writing any GOAL artifact.

## Physical bounds and closed-form oracles

For a 24-layer MoE model (`hidden_size = 1024`, `dtype_bytes = 2`,
`2,048` B per token, reducing expert combine so one `tp-attention` Ring
all-reduce is emitted per layer) with `compute_estimate_ps = 24,000 ps`
(`1,000 ps` per layer):

- At `W_TP` intra-node TP ranks on one node, each layer's Ring all-reduce runs
  `2 * (W_TP - 1)` rounds of `chunk_bytes = (N * 2048) // W_TP` bytes per
  directed intra-node hop, with zero cross-node fabric segments
  (`fabric_service_ps = 0`). Each round is `"nvlink"`-owned with analytic
  service `ceil(chunk_bytes * 10^9 / R_nvlink) * 1000` ps.
- On two-node `AABB` (`hosts = ("a", "a", "b", "b")`) with the tracked Granite
  capture (`granite_length_cap.jsonl`, standard uniform expert ownership
  `[8r, 8r+8)`), all 24 layers across the first three tokens route at least one
  expert to node `b` (`ranks {2, 3}`), so all 48 EP phases (`24` dispatch +
  `24` combine) cross the fabric (`> 2,000,000 ps` propagation floor per phase
  versus `<= 10,000 ps` masked intra-node `0 <-> 1` EP share) and are 100%
  `"fabric"`-owned.

### Fatal guards (`G1`-`G6`, unscored)

- `G1`: Single-parallelism and equal-group graphs (`TP=2` dense, `TP=4` dense,
  `EP=4` MoE with `tp_ranks=(0,)` across `AABB`/`AAAA`/`ABCD`, `EP=8` MoE with
  `tp_ranks=(0,)`, and equal-group `tp_ranks=ep_ranks=(0, 1, 2, 3)`) produce
  identical `ExecutionGoalProjection` objects, GOAL strings, tags, messages and
  `StepResult` latencies as the strict all-pairs ancestry check.
- `G2`: Every step and request interval conserves realized latency at `0 ps`
  (`attribution.total_ps == media.total_ps == step_latency_ps`,
  `ttft_media.total_ps == ttft_ps`, `decode_media.total_ps == decode_attribution.total_ps`).
- `G3`: Medium buckets roll up to coarse `collective_ps` (`nvlink_ps + fabric_ps + co_critical_ps + collective_base_ps == collective_ps`),
  and inactive buckets (`kv_ps`, `dma_ps`, `nic_ps`, `control_ps`) remain `0`.
- `G4`: `verify_execution_goal_projection` and
  `validate_execution_graph_locality_projection` pass on every cell, and every
  executed fabric backend run reaches verified quiescence.
- `G5`: All-local `AAAA` runs `0` fabric backend processes (`fabric_ps == 0`,
  `96` NVLink-owned phase artifacts); all-remote `ABCD` and `placement_manifest=None`
  charge `0` NVLink bytes/time and pass `dependency_cross_check="atlahs-goal"`
  with matching physical message and flow inventories.
- `G6`: Enabling `emit_packet_breakdown=True` and `emit_bottleneck_report=True`
  on mixed `tp_ranks=(0, 1), ep_ranks=(0, 1, 2, 3)` (`AABB`) conserves
  `step_latency_ps` at `0 ps`, and enabling `PeerPacketConfig` over two
  two-GPU NVLink domains (`peer-a`, `peer-b`) validates `PeerStepEvidence`
  through `TTFT` and `TPOT` at `0 ps` residual.

### Exact oracles (`E1`-`E6`, `0 ps` residual)

- `E1` (`TP=2` node `a` + `EP=4` `AABB`, `1` token/step, `450 GB/s` NVLink,
  `400 Gbit/s` fabric, `3` captured Granite steps): each step executes `24`
  `"kernel"` artifacts (`24,000 ps`), `48` `"nvlink"`-owned TP Ring artifacts
  (`48 * 3,000 = 144,000 ps`), and `48` `"fabric"`-owned EP artifacts
  (`backend_runs == 48`). Against the `ep4_only_aabb` (`tp_ranks=(0,)`) control,
  every step satisfies `fabric_ps(TP2+EP4) == fabric_ps(EP4-only)` and
  `step_latency_ps(TP2+EP4) - step_latency_ps(EP4-only) == 144,000 ps`.
- `E2` (`TP=2` node `a` + `EP=4` `AABB`, `1` token/step, `225 GB/s` NVLink):
  `nvlink_ps == 48 * 5,000 = 240,000 ps` per step; `TTFT` and `TPOT` each
  increase by exact `+96,000 ps` over `450 GB/s` while `fabric_ps` changes by
  `0 ps`.
- `E3` (Node-`b` TP subgroup symmetry, `tp_ranks=(2, 3)` + `ep_ranks=(0, 1, 2, 3)`
  on `AABB` at `450` and `225 GB/s`): `nvlink_ps`, `fabric_ps`, `step_latency_ps`,
  `TTFT` and `TPOT` match `tp_ranks=(0, 1)` to `0 ps`.
- `E4` (`TP=4` node `a` `tp_ranks=(0, 1, 2, 3)` + `EP=8` `ep_ranks=0..7` across
  two four-GPU nodes `AAAA_BBBB`, `1` token/step, uniform MoE routing):
  `144` `"nvlink"`-owned TP Ring artifacts (`24 * 6` rounds of `512` B/hop)
  total `288,000 ps` at `450 GB/s` and `432,000 ps` at `225 GB/s` (exact
  `+144,000 ps` shift), while `48` `"fabric"`-owned EP artifacts match
  `ep8_only` `fabric_ps` to `0 ps`.
- `E5` (Two-token step scaling on `TP=2` node `a` + `EP=4` `AABB`, `N = 2`
  tokens -> `4,096` B TP payload -> `2,048` B/hop): `nvlink_ps == 240,000 ps`
  at `450 GB/s` and `480,000 ps` at `225 GB/s` (`+240,000 ps` exact doubling,
  `0 ps` `fabric_ps` delta).
- `E6` (Multi-collective intra-node TP chain: two consecutive TP Ring
  all-reduces `tp-attention` -> `tp-mlp` on `(0, 1)` before `ep-dispatch` on
  `(0, 1, 2, 3)`): projects `5` causal stages per layer (`120` graph stages)
  with `96` `"nvlink"`-owned TP Ring artifacts (`288,000 ps` at `450 GB/s`) and
  `48` `"fabric"`-owned EP artifacts.

### Prospective behavioral relations (`B1`-`B6`)

- `B1` (NVLink bandwidth isolation): Halving `nvlink_bandwidth_bytes_per_second`
  (`450 -> 225 GB/s`) on `TP2+EP4` (`AABB`) and `TP4+EP8` (`AAAA_BBBB`) strictly
  increases `TTFT`, `TPOT` and `nvlink_ps` with `0 ps` change in `fabric_ps`.
- `B2` (Fabric bandwidth isolation): Halving `linkspeed_bps` (`400 -> 200 Gbit/s`)
  on `TP2+EP4` (`AABB`) and `TP4+EP8` (`AAAA_BBBB`) strictly increases `TTFT`,
  `TPOT` and `fabric_ps` with `0 ps` change in `nvlink_ps`.
- `B3` (Locality placement ladder on `TP2+EP4` at `450 GB/s` NVLink, `400 Gbit/s`
  fabric): `nvlink_directed_bytes(AAAA) > nvlink_directed_bytes(AABB) > nvlink_directed_bytes(ABCD) == 0`,
  `fabric_directed_bytes(ABCD) > fabric_directed_bytes(AABB) > fabric_directed_bytes(AAAA) == 0`,
  and `TTFT(AAAA) < TTFT(AABB) < TTFT(ABCD)` (with the same strict order on `TPOT`).
- `B4` (Intra-node TP width ladder at fixed `EP=8` on `AAAA_BBBB`):
  `TTFT(EP8-only) < TTFT(TP2+EP8) < TTFT(TP4+EP8)` with `nvlink_ps` strictly
  increasing (`0 < 144,000 < 288,000 ps` at `450 GB/s`) and `fabric_ps`
  invariant across all three widths.
- `B5` (Bottleneck report class separation): On `TP2+EP4` (`AABB`) with
  `emit_bottleneck_report=True`, `BottleneckReport` ranks `("fabric", 4)` above
  `("intra-node-collective", 2)` and kernel compute on both `TTFT` and `TPOT`,
  conserving `100%` of each span.
- `B6` (Retained physical peer-packet NVLink + fabric execution): On `TP2+EP4`
  (`AABB`) with `PeerPacketConfig` over two two-GPU direct NVLink domains,
  raising physical NVLink per-link rate from `12.5` to `50` GB/s strictly
  reduces `TTFT` and `TPOT` while preserving identical remote fabric flow
  completions.

### Refusal controls (`R1`-`R6`, pre-artifact fail-closed rejections)

- `R1`: Serializing two independent compute operations on disjoint ranks with
  no downstream join rejects with `"graph cannot be represented by ordered GOAL artifacts"`.
- `R2`: Non-TP sibling compute strictly longer than TP prerequisite compute
  (`10,000 ps > 1,000 ps` on rank `2`) rejects rather than inventing `+9,000 ps`
  false serial wait.
- `R3`: Stage-`k` operation sharing a participant rank with stage-`k+1` without
  an ancestry edge rejects.
- `R4`: Unjoined trailing sibling compute on rank `2` alongside `tp-attention`
  on `(0, 1)` rejects.
- `R5`: Non-compute (`CollectiveWork`) bypassed operation in stage `k` rejects.
- `R6`: Subsequent stage touching rank `2` without also depending on the
  preceding subgroup stage `G_{j-1}` rejects.
