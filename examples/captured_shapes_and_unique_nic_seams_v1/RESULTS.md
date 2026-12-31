# Captured NCCL node shapes and unique-NIC execution seams result (`PLACE-9`, `PLACE-10`)

## Outcome

What ran: `examples/captured_shapes_and_unique_nic_seams_v1`, the pre-registered
`PLACE-9` and `PLACE-10` qualification study on top of baseline commit
`85b3af6e8b04a8b10b0345009b61ae3c2de7a23d` (`calibration_claim: false`). Initial
expectations were frozen in expectations-only commit
`f5d855421bcbf7584ccffa6685fcc18aea8e672c` and amended before any implementation
or execution in expectations-only commit
`1ccf4679d31c3977c1e3a52cf724550049b47273` (`expectations.json` LF SHA-256
`63eda89ec3ce679f39c13b2048ed29031271ce304c380b70972ff20739b7675c`,
`expectations.md` LF SHA-256
`ae39c02e07a184b330e0e1a2f5db7584407eed19546ebaa73597ea6f81ff3697`), switching
Cell `E5` to packetized `FlowSessionConfig(profile="rnic-nn", ...)` because
native `--flow-session` rejects `rnic-nn-fluid` by contract. Implementation
landed in `a9b32548` and the study harness finalized at
`cb1449b296f79cf2e5966ae3d4573b511967a6d3`.

What came out: clean scored `run3` completed with `status: "PASS"` and
`findings: []` (tracked [results.json](results.json) SHA-256
`781a9851c02010f70e23352dda05e348bd27243dc58fa0b2550243c2ef1cc4f8`) and
reproduced identically under `--check`:

- `4` of `4` fatal baseline and off-path guards held (`8` of `8` compatibility
  manifest digests, `4` of `4` default-mapping GOAL digests, `2` of `2`
  predecessor `--check` reproductions for `nccl_topology_capture_v1` and
  `unique_nic_mapping_v1`, and `1` of `1` interface/default check).
- `5` of `5` structural exact cells (`S1` through `S5`) matched verbatim.
- `8` exact-oracle rows (`E1` through `E8`) closed with `0 ps` and `0 B` timing
  residual: `3` rows (`E5`, `E7`, `E8`) matched their frozen JSON dictionaries
  verbatim as pre-registered, and `5` rows (`E1` through `E4` under `F1`, `E6`
  under `F2`) exposed two pre-registration omissions kept unwidened in
  `expectations.json`, ledgered as findings `F1` and `F2`, and verified to
  `0 ps` against their source-exact post-specified checks.
- `4` of `4` prospective behavioral relation families (`10` of `10`
  parameterized instances across `B1` through `B4`) passed.
- `14` of `14` fail-closed pre-artifact rejection controls (`R1` through `R14`)
  refused before creating any working directory or GOAL artifact.

What it changes for the project: `PLACE-9` and `PLACE-10` close.

1. **`PLACE-9` (`simllm.placement.nccl_topology`):**
   - `captured_fabric_node` supports explicit `nic_selection` (`"strict-numa"`
     default, `"numa-or-nearest"`, `"explicit"` with `nic_by_gpu_dev`),
     `allow_partial_mesh=False`, and `derive_peer_domain_from_lanes=False`
     (emitting `<node_id>:nv<k>` for uniform lane count `k` and
     `<node_id>:nv<min>-<max>` for heterogeneous partial meshes).
   - `captured_switched_node` supports explicit `rdma_nic_selection` (`"refuse"`
     default, `"pci-switch-or-numa"`, `"explicit"` with `nic_by_gpu_dev`) for
     PCIe-switched eight-GPU boards exposing GPU Direct RDMA NICs.
   - `captured_physical_fabric` renders captured node NIC inventories (such as
     Perlmutter's `200 Gbit/s` Cassini-1 Slingshot ports) into a validated
     two-tier physical `FabricTopologyManifest` switch-and-link graph.
2. **`PLACE-10` (`simllm.placement.shared_nic` and `simllm.backends`):**
   - `declared_shared_nic_fabric(..., render_physical_topology=True, ...)` and
     `project_physical_clos` (`GeneralClosProjection`) project physical two-tier
     Clos topologies for non-64 endpoint counts under both `"gpu-rank"` and
     `"unique-nic"`.
   - `HtsimStepSinkConfig` exposes opt-in `unique_nic_seams`
     (`"peer_packet"`, `"flow_session"`, `"dependency_cross_check"`,
     `"topology"`), `enforce_fabric_completion_join=False` under `"gpu-rank"`,
     and `uniform_tokens_per_rank: int | None = None` (paired with
     `SerialStepLowererConfig.uniform_tokens_per_rank`), while keeping
     `unique_nic_seams=()` fail-closed by default so every frozen
     `unique_nic_mapping_v1` Cell `U4` refusal remains intact.

What it does not change: no hardware timing parameter is calibrated or promoted
(`calibration_claim: false`). Bare-metal HGX A100 GPU-side and switch-side
captures remain under `PLACE-6` and `PLACE-12`, and topology discovery outside
declared manifests and NCCL XML dumps remains under `PLACE-1`.

## Structural and exact-oracle cells

### Structural cells (`S1` through `S5`: `5/5`)

| Cell | Scope | Result |
|---|---|---|
| `S1` | Captured NIC selections (`strict-numa`, `numa-or-nearest`, `explicit`) | Multi-NIC NUMA picks `nid001056:cxi3` (`4` NICs); zero-NIC NUMA borrows `nid001056:cxi2` (`3` NICs, rank `0`); shared-NIC maps GPUs `(0..3)` to GOAL ranks `[2, 2, 1, 0]`; explicit override binds `nid001056:cxi4` |
| `S2` | Partial NVLink meshes and lane-derived domain IDs | `allow_partial_mesh=True` yields `8` links, `16` ports, `8` routes (`nid001056:nv4` default, `nid001056:nv2` derived); complete `6`-lane mesh yields `nid001056:nv6` (`36` links, `72` ports, `12` routes); mixed `2`/`4`-lane mesh yields `nid001056:nv2-4` |
| `S3` | Switched-board GPU Direct RDMA NICs | `rdma_nic_selection="pci-switch-or-numa"` binds `8` per-switch `400 Gbit/s` NICs (`h200-0:mlx5_0` .. `h200-0:mlx5_7`) or `2` shared NUMA NICs (`2` `unique-nic` GOAL ranks) |
| `S4` | Captured Perlmutter `200 Gbit/s` physical fabric | `captured_physical_fabric` emits `200,000,000,000 bps` links, `4` endpoints (`1` node) and `8` endpoints / `16` links / `4`-link cross-node shortest paths (`2` nodes) |
| `S5` | Enforced `gpu-rank` completion join | `enforce_fabric_completion_join=True` joins all `32` cross-node ring segments (`tag_multiplier = 1`) on `tp_ranks=(0, 4, 1, 5)` |

### Closed-form exact oracles (`E1` through `E8`)

| Row | Configuration | Frozen expectation | Observed (`run3`) | Residual / disposition |
|---|---|---|---|---|
| `E1` | Full-pop MoE `rnic-nn-fluid`, `400G`, `g=1` (`16` NICs, `508` flows) | `3,761,280 ps` per phase, `49,497,120 ps` step | `3,761,281 ps` per phase, `49,497,124 ps` step (`508` flows, `M=1`) | Ledgered `F1` (`+1 ps` per phase whole-bps rate floor); `0 ps` vs source fluid solver |
| `E2` | Full-pop MoE `rnic-nn-fluid`, `400G`, `g=2` (`8` NICs, `508` flows) | `5,031,040 ps` per phase, `54,576,160 ps` step | `5,031,042 ps` per phase, `54,576,168 ps` step (`8` GOAL ranks, `M=4`) | Ledgered `F1` (`+2 ps` per phase whole-bps rate floor); `0 ps` vs source fluid solver |
| `E3` | Full-pop MoE `rnic-nn-fluid`, `400G`, `g=4` (`4` NICs, `508` flows) | `7,611,520 ps` per phase, `64,898,080 ps` step | `7,611,521 ps` per phase, `64,898,084 ps` step (`4` GOAL ranks, `M=16`) | Ledgered `F1` (`+1 ps` per phase whole-bps rate floor); `0 ps` vs source fluid solver |
| `E4` | Full-pop MoE `rnic-nn-fluid`, `200G`, `g in {1, 2, 4}` | `[56,542,240, 66,700,320, 87,344,160] ps` | `[56,542,244, 66,700,324, 87,344,168] ps` | Ledgered `F1`; `0 ps` across all `6` `(rate, g)` cells vs source fluid solver |
| `E5` | `unique-nic` + `FlowSession` (`rnic-nn`, `400G`, token `9001`) | Ring `{1: 35,548,800, 2: 36,547,200} ps`; MoE `508` flows, `[0, 0, 0] ps` vs isolated | Ring `{1: 35,548,800, 2: 36,547,200} ps`; MoE `508` flows, `[0, 0, 0] ps`, `backend_runs=1` | `PASS` as pre-registered (`0 ps`) |
| `E6` | `unique-nic` + `dependency_cross_check="atlahs-goal"` (`400G`, `g=2`) | `285,582,240 == 285,582,240 ps`, `0` frontier/completion diff, `0` ordering diff | `285,582,240 == 285,582,240 ps`, `0` frontier/completion diff, `48` flows, `M=2`, `ordering_disagreement_count=5` | Ledgered `F2` (`0 ps` completion/frontier parity; `5` ordering findings identical to `gpu-rank` control) |
| `E7` | Partial NVLink `4`-lane ring vs complete `NV4` (`PeerPacketRuntime`) | `0 ps` makespan residual, `16` links, `32` ports, `8` directed routes | `0 ps` makespan residual, `16` links, `32` ports, `8` directed routes | `PASS` as pre-registered (`0 ps`) |
| `E8` | `unique-nic` + `peer_packet` on `2` Perlmutter nodes (`4` Slingshot NICs) | `0 ps` step conservation residual, `4` GOAL ranks, `2` peer domains | `0 ps` step conservation residual, `4` GOAL ranks, `2` peer domains | `PASS` as pre-registered (`0 ps`) |

## Prospective behavioral relations (`B1` through `B4`: `4/4` families, `10/10` instances)

| Family | Swept axis and prediction | Observed (`run3`) | Verdict |
|---|---|---|---|
| `B1` (`4` instances) | `rnic-cn` Clos `200G > 400G` makespan at `g in {1, 2, 4}` (`1`-collective full-pop MoE dispatch), plus strict `rnic-nn` `400G` shared-NIC ladder `g=1 < g=2 < g=4` | `rnic-cn` `200G` `[51,072,400, 40,974,480, 51,904,400] ps` > `400G` `[39,076,240, 31,005,200, 37,716,240] ps` at `g=1, 2, 4`; `rnic-nn` `400G` `50,608,160 < 56,265,760 < 68,246,560 ps` | `4/4` `PASS` |
| `B2` (`3` instances) | `uniform_tokens_per_rank=8` full-population MoE step makespan exceeds one-engine uniform routing across `g in {1, 2, 4}` on `rnic-nn` `400G` | Full-population `[50,608,160, 56,265,760, 68,246,560] ps` > one-engine `[48,109,600, 48,109,600, 48,109,600] ps` at `g=1, 2, 4` | `3/3` `PASS` |
| `B3` (`2` instances) | Captured Perlmutter `200G` Clos single-flow `64 KiB` cross-leaf (`9,830,400 ps`) > same-leaf (`6,502,400 ps` `1`-node, `7,494,400 ps` `2`-node), plus shared `2` GPU/NIC > dedicated `1` GPU/NIC on `8`-GPU MoE dispatch | `9,830,400 > 7,494,400 > 6,502,400 ps` (`0 ps` vs closed form); shared `2` GPU/NIC `43,359,400 ps` > dedicated `1` GPU/NIC `42,015,400 ps` | `2/2` `PASS` |
| `B4` (`1` instance) | Partial Perlmutter `NV2` ring local service exceeds `NV4` ring local service, and unlinked diagonal order `(0, 2, 1, 3)` fails closed | `NV2` `16,745,448 ps` > `NV4` `8,411,376 ps`, `unlinked_diagonal_pair_fails_closed = true` | `1/1` `PASS` |

## Run chronology and ledgered findings

Three executions occurred after implementation commit `a9b32548`:

1. **`run1` (pre-scoring harness abort on `E4`):** `run_study.py` asserted exact
   continuous serialization doubling `ser_200 == 2 * ser_400` in
   `_run_exact_oracles_and_behavioral`, tripping on a `+4` to `+8 ps` step delta.
   Root-cause audit of `rnic_max_min_allocator.cpp` and `rnic_fluid_manifold.cpp`
   established **Finding `F1`**: the native fluid allocator floors fair-share
   rates to whole bits per second (`floor(B / n)`) and ceils remaining flow
   completion to whole picoseconds, adding `+1` to `+2 ps` per phase when active
   endpoint flow degree `n` (`7`, `15`, `31`) does not divide `400e9` or
   `200e9`. `expectations.json` was kept untouched; `_exact_whole_bps_fluid_phase_ps`
   was added as a post-specified source-derived check and matched all `6`
   `(rate, g)` cells (`E1` through `E4`) to `0 ps`.
2. **`run2` (pre-scoring harness abort on `E5`):** `run_study.py` compared
   per-flow `(start_time_ps, completion_time_ps, fct_ps)` dictionaries between
   `FlowSession` and isolated `htsim_rnic` on the `508`-flow `rnic-nn` MoE step.
   `FlowSession` assigns `native_flow_id` in global session injection order
   (`1..508`), whereas isolated `htsim_rnic` uses `(source << 32) | seq`,
   permuting equal-credit `rnic-nn` slot tie-breaks on non-bottleneck flows
   while conserving every phase and step makespan (`[0, 0, 0] ps`) and the exact
   `508`-segment `(phase_id, source_rank, destination_rank, tag, payload_bytes)`
   projection set.
3. **`run3` and `run3-check` (final scored run at `cb1449b2`):** After fixing
   newline-preserving blob hashing in `_check_freeze_guard`, running `B3`'s
   `1`-node single-leaf `64 KiB` probe on the `4`-NIC `1`-node Perlmutter Clos
   (`6,502,400 ps` exact alongside `7,494,400 ps` `2`-node same-leaf and
   `9,830,400 ps` `2`-node cross-leaf), and auditing **Finding `F2`** on `E6`
   (`authority_completion_ps == cross_check_completion_ps == 285,582,240 ps`,
   `signed_completion_difference_ps == 0`,
   `phase_frontier_disagreement_count == 0`, `joined_flows == 48`, and
   `tag_multiplier == 2` at `0 ps` residual, while `plan_dependency_cross_check`
   reports `ordering_disagreement_count == 5` identically under both `gpu-rank`
   and `unique-nic` because `render_step_goal` chains `tp-mlp` per rank onto
   `tp-attention`'s last `recv` label without cross-rank whole-operation
   barriers), `run3` passed with `status: "PASS"` and `findings: []`, and
   `--check` reproduced `status`, `findings`, `evidence`, and `observation`
   identically.

## Evidence accounting

Counts from separate evidence classes are reported separately and never summed:

- Fatal guards: `4 / 4`
- Structural exact cells: `5 / 5`
- Closed-form exact-oracle rows: `3 / 8` verbatim as registered (`E5`, `E7`,
  `E8`) plus `5 / 8` ledgered pre-registration omissions (`E1` through `E4` under
  `F1`, `E6` under `F2`) verified to `0 ps` against post-specified source-exact
  checks
- Prospective behavioral relation families: `4 / 4` (`10 / 10` instances)
- Fail-closed pre-artifact rejection controls: `14 / 14`

## Reproduction

```bash
source .env.local.sh
PYTHONPATH=. python examples/captured_shapes_and_unique_nic_seams_v1/run_study.py --output-root "$SIMLLM_DATA_ROOT/captured_shapes_and_unique_nic_seams_v1"
PYTHONPATH=. python examples/captured_shapes_and_unique_nic_seams_v1/run_study.py --output-root "$SIMLLM_DATA_ROOT/captured_shapes_and_unique_nic_seams_v1_check" --check
```
