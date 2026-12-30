# Intra-node tensor parallelism with cross-node expert parallelism (BACK-44)

## Provenance and run ledger

- Task closed: `BACK-44`
- Expectations freeze commit: `9b8e3993da49120e102a6ea0d5fa0d982b3b61c3`
- Frozen `expectations.json` LF SHA-256:
  `253249b14a2ae6cb8be95119fc81b527dcec496b1e201956b0073a9b966321ee`
- Frozen `expectations.md` LF SHA-256:
  `b1f92c80432d61afe3a2c030f2409f517bae4fe01576ff8713b298f077a86de5`
- Evidence class: `declared_model_not_hardware_measurement`
  (`calibration_claim: false`)
- Scored implementation commit: `30bfc681e41816492e7a814a737846b11680044a`
- External run directory variable: `SIMLLM_DATA_ROOT` (`back44-runs/run1`,
  `back44-runs/run2`, `back44-runs/run3`, all preserved untouched)
- Scored `run3/results.json` SHA-256:
  `68b673b9b4a7fd4680e11e4b96a7f7a914a1f355644fc1488f205c973f28a943`
- Scored `run3/cells.csv` SHA-256:
  `b7e8219e9d9491d1413466802b7a5097edba141342bf1f191bfd1e2008dcc522`

### Complete run disclosure

1. `run1` (`c6e9fd78c9e4886da0e8f09abb5c678a0ecab188`, `VOID` before scoring):
   After completing the first seven mixed-locality `HtsimStepSink` cells on the
   captured Granite trace, `tp2a_ep4_abcd_450_400` (`dependency_cross_check="atlahs-goal"`)
   aborted in `simllm.backends.dependency_cross_check._boundary_ordering_comparison`
   on `step-0:layer-2:ep-dispatch` (`rank 1`). On Granite layer 2, the captured
   token selects experts only on ranks `{0, 2, 3}` and zero experts on `rank 1`,
   so `render_step_goal` legitimately emits zero GOAL operations on `rank 1` for
   that sparse `all-to-allv`, whereas `_boundary_ordering_comparison` required
   every declared collective participant rank to own at least one direct-GOAL
   label. Fixed in `4b6bf39976ad2c9936f69ed913710de06514753d` by computing
   `_silent_collective_ranks` from `CollectiveWork.pair_payload_bytes` (while
   keeping missing active ranks fatal).
2. `run2` (`4b6bf39976ad2c9936f69ed913710de06514753d`, `VOID` before scoring):
   All 18 live `HtsimStepSink` cells (including both captured-Granite
   `dependency_cross_check="atlahs-goal"` cells and both retained
   `PeerPacketConfig` physical NVLink cells) and all six fatal guards `G1`-`G6`
   completed, then the synthetic `E6` two-site TP fixture failed in
   `plan_execution_graph_locality` because `run_study.py` omitted
   `OperationCorrelation(layer=layer)` on its hand-constructed `two_site_ops`.
   Fixed in `30bfc681e41816492e7a814a737846b11680044a` with zero changes to
   `expectations.json` or `expectations.md`.
3. `run3` (`30bfc681e41816492e7a814a737846b11680044a`, `PASS`):
   Completed cleanly across all 18 live `HtsimStepSink` cells, holding `6/6`
   unscored fatal guards, `6/6` exact-oracle rows at `0 ps` residual, `6/6`
   prospective behavioral relations, and `6/6` pre-artifact refusal controls.

## Mechanism summary

1. **Dominated idle-rank sibling compute in `_validate_artifact_ordering`
   (`simllm/traffic/execution_goal.py`):**
   In a mixed deployment with intra-node tensor parallelism `S_TP` properly
   contained inside cross-node expert parallelism `S_EP` (`S_TP < S_EP`, such as
   `tp_ranks=(0, 1)` on node `a` and `ep_ranks=(0, 1, 2, 3)` across nodes `a`
   and `b`), causal stage `G_k` contains per-rank layer compute on `S_EP`,
   `G_{k+1}` (and any further intra-node TP stages) runs on `S_TP`, and the
   subsequent `ep-dispatch` stage `G_j` (`j > k + 1`) synchronizes `S_EP`.
   `_is_dominated_idle_sibling_compute` permits `(u in G_k, v in G_{k+1})`
   without `u in ancestors[v]` if and only if: (C1) every operation in `G_k` is
   executable `ComputeWork` with declared `nominal_duration_ps`, (C2) `v`
   depends on at least one `p in G_k` with `u.nominal_duration_ps <= max(p.nominal_duration_ps)`,
   and (C3) `R(u)` is disjoint from every intermediate stage `G_{k+1} .. G_{j-1}`
   until a common join stage `G_j` whose operations depend on both `u` and all
   of `G_{j-1}`. This preserves exact DAG makespan (`0 ps` distortion) while
   keeping single-parallelism and equal-group projections byte-identical and
   rejecting any C1, C2 or C3 violation before writing GOAL artifacts.
2. **Whole-nanosecond LogGOPSim driver summary alignment in mixed peer-packet +
   fabric execution (`simllm/backends/peer_step.py`):**
   `htsim_rnic` reports exact picosecond flow completions in its completion CSV
   (for example `2,163,840 ps`) while LogGOPSim's stdout host summary truncates
   to whole nanoseconds (`2,163,000 ps`). `validate_peer_fabric_result` now
   checks `(max_completion_ps // 1000) * 1000 <= run.goal_completion_time_ps < 2**64`
   while `run.job_completion_time_ps()` continues to charge the exact picosecond
   maximum.
3. **Silent zero-byte rank handling in `plan_dependency_cross_check`
   (`simllm/backends/dependency_cross_check.py`):**
   Sparse `CollectiveWork.pair_payload_bytes` collectives allow declared
   participants with zero sent and zero received bytes on a layer to have no
   emitted send/receive labels in `render_step_goal`, while still rejecting any
   missing active participant rank.

## Separate evidence ledgers

Evidence classes are reported separately and never summed into a single
headline denominator.

### Unscored fatal guards (`6/6` held)

| Guard | Requirement | Outcome |
|---|---|---|
| `G1` | Single-parallelism (`TP=2`, `TP=4`, `EP=4`, `EP=8`) and equal-group (`TP=EP=4`) graphs satisfy strict all-pairs stage ancestry unchanged | Held |
| `G2` | `attribution.total_ps == media.total_ps == step_latency_ps` and request `TTFT`/`decode` totals conserve `0 ps` across every step and cell | Held |
| `G3` | `nvlink_ps + fabric_ps + co_critical_ps + collective_base_ps == collective_ps`, and inactive `kv_ps`, `dma_ps`, `nic_ps`, `control_ps` equal `0` | Held |
| `G4` | `verify_execution_goal_projection`, locality partition conservation and `htsim_rnic` verified quiescence hold on every cell | Held |
| `G5` | All-local `AAAA` runs `0` fabric processes (`fabric_ps == 0`, `120` artifacts); all-remote `ABCD` and `placement_manifest=None` charge `0` NVLink bytes/ps and pass `dependency_cross_check="atlahs-goal"` with matching flow counts | Held |
| `G6` | `emit_packet_breakdown=True`, `emit_bottleneck_report=True` and two-domain `PeerPacketConfig` (`peer-a`, `peer-b`) validate `PeerStepEvidence` and drain cleanly (`2/2` domain observations per cell) | Held |

### Exact oracles (`6/6` passed at `0 ps` residual)

| Oracle | Configuration | Predicted closed form | Measured (`run3`) | Residual |
|---|---|---|---|---|
| `E1` | `TP=2` `(0, 1)` + `EP=4` `(0..3)` on `AABB`, `450 GB/s` NVLink, `400G` fabric, `3` Granite steps vs `EP=4`-only | `kernel_ps = 24,000`, `nvlink_ps = 144,000` (`48 * 3,000`), `backend_runs = 48`, `artifact_count = 120`, `graph_artifact_count = 96`, `fabric_ps` shift `0`, step/TTFT delta `+144,000 ps` | `TTFT` `99,936,320` vs `99,792,320 ps` (`+144,000 ps`); `ttft_nvlink_ps = 144,000`; `ttft_fabric_ps = 99,768,320` (`+0 ps`) | `0 ps` |
| `E2` | `TP=2` `(0, 1)` + `EP=4` on `AABB`, `225 GB/s` vs `450 GB/s` NVLink | `nvlink_ps = 240,000` (`48 * 5,000`), `+96,000 ps` `TTFT`/`TPOT` shift, `0 ps` `fabric_ps` shift | `TTFT` `100,032,320 - 99,936,320 = +96,000 ps`; `TPOT` `99,868,480 - 99,772,480 = +96,000 ps`; `ttft_fabric_ps = 99,768,320` | `0 ps` |
| `E3` | Node-`b` subgroup `tp_ranks=(2, 3)` + `EP=4` on `AABB` at `450` and `225 GB/s` | Exact `0 ps` symmetry with `tp_ranks=(0, 1)` across `nvlink_ps`, `fabric_ps`, `TTFT` and `TPOT` | `450 GB/s`: `TTFT = 99,936,320`, `TPOT = 99,772,480`; `225 GB/s`: `TTFT = 100,032,320`, `TPOT = 99,868,480` | `0 ps` |
| `E4` | `TP=4` `(0..3)` + `EP=8` `(0..7)` on `AAAA_BBBB` at `450` and `225 GB/s` vs `EP=8`-only | `216` artifacts; `nvlink_ps = 288,000` (`450G`) and `432,000` (`225G`, `+144,000 ps`); `fabric_ps = 103,864,320` (`+0 ps`) | `TTFT`: `EP8 = 103,888,320`, `TP4@450G = 104,176,320` (`+288,000`), `TP4@225G = 104,320,320` (`+144,000`) | `0 ps` |
| `E5` | `2`-token step scaling on `TP=2` + `EP=4` `AABB` (`2,048` B/hop) at `450` and `225 GB/s` | `nvlink_ps = 240,000` (`450G`) and `480,000` (`225G`, `+240,000 ps`), `0 ps` `fabric_ps` shift | `TTFT` `112,232,640 - 111,992,640 = +240,000 ps`; `ttft_fabric_ps = 111,728,640` on both | `0 ps` |
| `E6` | Two-site intra-node TP chain (`tp-attention -> tp-mlp` on `(0, 1)` before `ep-dispatch` on `(0..3)`, `24` layers) | `120` graph stages (`5/layer`), `96` local TP Ring phases (`288,000 ps` at `450G`), `48` cross-node EP phases | `120` artifacts, `96` TP-only phases (`288,000 ps`), `48` fabric EP phases | `0 ps` |

### Prospective behavioral relations (`6/6` passed)

| Relation | Prediction | Measured (`run3`) | Verdict |
|---|---|---|---|
| `B1` | Halving NVLink (`450 -> 225 GB/s`) increases `TTFT` and `TPOT` on `TP2+EP4` and `TP4+EP8` with `0 ps` `fabric_ps` change | `TP2+EP4`: `99,936,320 -> 100,032,320 ps` (`fabric_ps = 99,768,320`); `TP4+EP8`: `104,176,320 -> 104,320,320 ps` (`fabric_ps = 103,864,320`) | PASS |
| `B2` | Halving fabric (`400 -> 200 Gbit/s`) increases `TTFT` and `TPOT` on `TP2+EP4` and `TP4+EP8` with `0 ps` `nvlink_ps` change | `TP2+EP4`: `99,936,320 -> 103,704,640 ps` (`nvlink_ps = 144,000`); `TP4+EP8`: `104,176,320 -> 112,040,640 ps` (`nvlink_ps = 288,000`) | PASS |
| `B3` | Placement ladder `AAAA < AABB < ABCD` on `TTFT`/`TPOT`, inverse order on NVLink vs fabric bytes | `TTFT`: `800,000 < 99,936,320 < 198,495,718 ps`; `TPOT`: `800,000 < 99,772,480 < 198,495,718 ps` | PASS |
| `B4` | Intra-node TP width ladder at fixed `EP=8` (`EP8-only < TP2+EP8 < TP4+EP8`) with invariant `fabric_ps` | `TTFT`/`TPOT`: `103,888,320 < 104,032,320 < 104,176,320 ps`; `nvlink_ps`: `0 < 144,000 < 288,000 ps`; `fabric_ps = 103,864,320 ps` | PASS |
| `B5` | `BottleneckReport` ranks `("fabric", 4)` above `("intra-node-collective", 2)` on both `TTFT` and `TPOT` | Top-2 classes are `[("fabric", 4), ("intra-node-collective", 2)]` on both `TTFT` and `TPOT`, conserving `100%` of span | PASS |
| `B6` | Retained `PeerPacketConfig` (`12.5 -> 50 GB/s` per NVLink lane) lowers `TTFT`/`TPOT` with identical `96` fabric flow phases | `TTFT`: `104,148,800 -> 101,015,360 ps` (`-3,133,440 ps`); `TPOT`: `103,903,040 -> 100,769,600 ps`; `96/96` fabric flow tuples identical | PASS |

### Pre-artifact refusal controls (`6/6` passed)

| Control | Perturbation | Outcome |
|---|---|---|
| `R1` | Independent disjoint-rank compute serialized without a join | Rejected (`ValueError: graph cannot be represented by ordered GOAL artifacts`) |
| `R2` | Non-TP sibling compute longer than TP prerequisite (`10,000 ps > 1,000 ps`) | Rejected (`ValueError: graph cannot be represented by ordered GOAL artifacts`) |
| `R3` | Overlapping rank (`(0, 1, 2)`) in `G_{k+1}` without dependency on `rank-2:compute` | Rejected (`ValueError: graph cannot be represented by ordered GOAL artifacts`) |
| `R4` | Trailing unjoined non-TP compute alongside `tp-attention` | Rejected (`ValueError: graph cannot be represented by ordered GOAL artifacts`) |
| `R5` | Non-compute (`CollectiveWork`) bypassed operation in stage `G_k` | Rejected (`ValueError: graph cannot be represented by ordered GOAL artifacts`) |
| `R6` | Subsequent stage touching `rank 2` without depending on preceding subgroup stage `tp-0` | Rejected (`ValueError: graph cannot be represented by ordered GOAL artifacts`) |

## Limitations and non-claims

- All NVLink, fabric and kernel rates in this study are declared parameters
  (`calibration_claim: false`); hardware NVLink and cross-node collective
  calibration remains owned by the silicon calibration tasks in
  `docs/modules/traffic.md` and `docs/modules/compute.md`.
- Non-compute concurrent overlap across disjoint subgroup collectives (for
  example running two independent subgroup collectives in parallel within one
  step stage) remains intentionally rejected by C1 and C3 until concurrent
  multi-communicator collective scheduling is modeled.
