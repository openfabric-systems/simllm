# Target-topology packet KV handoff expectations

This is the expectations-only freeze for TRAF-64 (and the remaining closure
clause of TRAF-61). It precedes the target-topology packet handoff extension,
the 448-endpoint Clos projector, the study harness, every generated Group
Operation Assembly Language (GOAL), topology and backend artifact, and every
scored execution.

## Question

Does the disaggregated serving session qualify its packet-rendered key-value
cache handoff on PLACE-5's fixed 448-rank physical target topology (`16`
prefill nodes plus `40` decode nodes of `8` GPUs and `8` affine NICs each across
`56` leaf switches, `8` spine switches and `896` links), deriving source and
destination ranks, per-rail chunks, resolved four-link physical paths and the
projected `ns-tm3` two-tier Clos topology directly from the role-aware
placement and fabric manifests while preserving exact byte, endpoint, PCIe
ordering, last-arrival TTFT and decode TPOT semantics plus byte-for-byte
compatibility on the bounded TRAF-62 packet cell and the constant and off arms?

## Frozen runtime and source identity

The run uses the repository's Python `3.10.18` environment with pinned `vLLM`
`0.27.1`, the pinned `third_party/htsim` gitlink
`6efec16c54595e8905d37eb45ed9fc9fd7650be2`, the pinned `third_party/atlahs`
gitlink `6ffbc358337c17101e9489c7218ba10c7d05bafa`, and the pre-built native
`htsim_rnic` and `txt2bin` executables whose SHA-256 digests are locked in
`expectations.json`. No network access or model weight download is permitted
(`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
`VLLM_ENABLE_V1_MULTIPROCESSING=0`, `CUDA_VISIBLE_DEVICES=""`).

`expectations.json` locks the pre-change SHA-256 digests of the core, adapter,
backend, GOAL, placement and traffic modules at `as_of_commit`
`d3be7d521e2127fd7454ba7447f668a7b10825f0`, together with every tracked file in
`examples/pd_session_v1`, `examples/pd_session_fabric_handoff_v1` and
`examples/disaggregated_target_topology_v1`. Any input, gitlink or baseline
digest mismatch is fatal.

## Target placement, resolved paths and Clos projection

The target deployment manifests come from
`disaggregated_manifests(prefill_nodes=16, decode_nodes=40, render_physical_topology=True)`:

- `448` dense global ranks, `448` GPUs and `448` GPU-affine NICs (`128`
  prefill ranks `0..127` on `prefill-node-0..15` attached to `leaf-000..015`,
  and `320` decode ranks `128..447` on `decode-node-0..39` attached to
  `leaf-016..055`);
- `56` Tier-0 leaf switches (`8` downlinks, `8` uplinks each), `8` Tier-1 spine
  switches (`56` downlinks each), and `896` physical links (`448` endpoint links
  plus `448` leaf-spine links), with `1,000,000 ps` per-link propagation delay
  and `0 ps` switch latency.

Given a role-validated `(prefill_node_id, decode_node_id)` pair in the
deployment manifests, the handoff policy derives the eight ordered source ranks
and eight ordered destination ranks from the manifest's `pool_role`,
`local_rank` (`0..7`) and `tp` group memberships rather than caller-supplied
bounded intervals. It renders a `448`-rank `GoalTrace`, resolves every rendered
shard message through `deployment.fabric.resolve_goal_paths(trace)` to verify a
four-link cross-leaf physical path (`4,000,000 ps` aggregate forward
propagation and bottleneck capacity equal to the configured link rate), and
projects the `FabricTopologyManifest` into an explicit two-tier Clos `.topo`
file (`Nodes 448`, `Tiers 2`, `Podsize 448`, `Tier 0` `Radix_Down 8` /
`Radix_Up 8`, `Tier 1` `Radix_Down 56`, `Downlink_Latency_ns 1000`,
`Switch_Latency_ns 0`) passed to `htsim_rnic`.

On the `448`-node physical `rnic-cn` profile (`ns-tm3` switch model,
`-rnic_cn_prbs_seed 1`, `-goal_rank_mapping gpu-rank`, `-nodes 448`), the
backend's bandwidth-delay-product Ring-CAM check requires ring wire capacity
`W >= ((448 - 1) + ceil(448 / 8)) * 4160 + 4160 = 2,096,640` bytes; the target
arm configures `-rnic_cn_ring_capacity_bytes 4194304` (`4 MiB`), above that
exact threshold and independent of context length or link rate.

## Swept parameters and study arms

The Granite KV geometry (`24` layers, `8` KV heads, head size `64`, `2`-byte
elements) gives `49,152` bytes per prompt token (`393,216` aggregate bytes =
`8 x 49,152` bytes at `8` tokens; `786,432` aggregate bytes = `8 x 98,304`
bytes at `16` tokens). The declared PCIe submission delay is `20,000,000 ps`
charged once per request before any shard send becomes eligible, and the
constant comparator is `100,000,000 ps`.

Three orthogonal parameters are swept on the live `VllmDisaggregatedSession`
under the physical `rnic-cn` `448`-rank Clos arm (`8` primary cells):

1. Prompt context length: `{8, 16}` tokens.
2. Physical Clos link bandwidth: `{200,000,000,000, 400,000,000,000}` bit/s
   (`200` and `400` Gbit/s applied both to `-linkspeed_bps` and to both tiers
   of the projected `target-clos.topo`).
3. Role-derived target node pair:
   - `origin`: `("prefill-node-0", "decode-node-0")` -> global ranks `0..7`
     (`leaf-000`) to `128..135` (`leaf-016`), pairs `(0, 128)..(7, 135)`.
   - `boundary`: `("prefill-node-15", "decode-node-39")` -> global ranks
     `120..127` (`leaf-015`) to `440..447` (`leaf-055`), pairs
     `(120, 440)..(127, 447)`, exercising the upper rank boundary `447` of the
     `448`-rank fabric.

In addition, four `448`-rank target-path `rnic-nn` cells (`{8, 16}` tokens x
`{200, 400}` Gbit/s on `origin`, using the resolved `4,000,000 ps` four-hop
forward propagation via `-rnic_nn_propagation_ps 4000000`) anchor the ideal
four-hop manifold against both the physical `rnic-cn` Clos arm and the bounded
two-microsecond TRAF-62 `rnic-nn` cells.

Compatibility and control arms in the same live session:

- `off` (`0 ps`) and `declared-constant` (`100,000,000 ps`) at `{8, 16}` tokens
  (`4` control cells, zero backend runs and zero packet artifacts);
- bounded TRAF-62 `rnic-nn` (`deployment=None`, pairs `(0, 8)..(7, 15)` at
  `{8, 16}` tokens and `{200, 400}` Gbit/s, `4` regression cells) verifying
  byte-for-byte schema and exact timestamp preservation of the bounded path.

## Exact closed forms and physical bounds

1. **Live metric conservation (12 target packet exact-oracle rows: 8 `rnic-cn`
   plus 4 target `rnic-nn`):** for every target packet cell with complete
   handoff duration `P = completed_at_ps - submitted_at_ps = 20,000,000 +
   packet_service_ps` and `C = 100,000,000 ps`,
   `packet_ttft_ps - constant_ttft_ps == P - C` with `0 ps` residual, while
   decode `tpot_ps` (`77,952,000 ps` at `8` tokens, `77,976,000 ps` at `16`
   tokens) and `decode_token_ids` match the constant control exactly.
2. **Exact four-hop propagation shift on target `rnic-nn` (4 exact-oracle
   rows):** on the unloaded `448`-rank layout with resolved four-link
   propagation `4,000,000 ps`, each target `rnic-nn` cell's `packet_service_ps`
   exceeds the corresponding bounded TRAF-62 `rnic-nn` cell (`2,000,000 ps`
   propagation) by exactly `+2,000,000 ps` (`6,163,200`, `5,081,600`,
   `8,160,000` and `6,080,000 ps`).
3. **Bounded TRAF-62 and constant/off regression controls (8 exact-oracle
   rows):** the four bounded `deployment=None` cells reproduce
   `pd_session_fabric_handoff_v1` (`4,163,200`, `3,081,600`, `6,160,000` and
   `4,080,000 ps` packet service) to `0 ps`, and the four constant/off cells
   reproduce `pd_session_v1` (`273,376,000` and `292,912,000 ps` constant TTFT;
   `173,376,000` and `192,912,000 ps` off TTFT) to `0 ps`.
4. **First-principles physical bounds on target `rnic-cn` packet service:**
   - *Four-hop data-arrival floor:* `4,000,000 ps + chunk_bytes * 8 * 10^12 /
     R`, giving `5,966,080 ps` (`8` tok, `200G`), `4,983,040 ps` (`8` tok,
     `400G`), `7,932,160 ps` (`16` tok, `200G`) and `5,966,080 ps` (`16` tok,
     `400G`).
   - *Sender-visible `rnic-cn` ceiling:* in `rnic-cn`, completion includes the
     `448`-node Ring-CAM resequencing window `Delta_ring(448, R) = ((447 + 56) *
     4160 * 8 * 10^12) / R` (`83,699,200 ps` at `200G`; `41,849,600 ps` at
     `400G`), in-band declaration/grant (`10,000,000 ps` control deadline),
     four-hop round-trip propagation and paced serialization. The declared
     closed-form ceiling `Delta_ring(448, R) + aggregate_kv_bytes * 8 * 10^12 /
     R + 50,000,000 ps` gives `149,427,840 ps` (`8` tok, `200G`),
     `99,713,920 ps` (`8` tok, `400G`), `165,156,480 ps` (`16` tok, `200G`) and
     `107,578,240 ps` (`16` tok, `400G`). Every target `rnic-cn` cell must lie
     inside `[floor, ceiling]`.

## Scored behavioral relations and fatal-unscored guards

Scored behavioral families (`3` families, `12` genuine-risk instances total,
never summed with exact-oracle or guard counts):

1. `bandwidth-reduction-increases-clos-service` (`4` instances across `2`
   prompts x `2` node pairs on physical `rnic-cn`): `service(200G) >
   service(400G)` and `ttft(200G) - ttft(400G) == service(200G) -
   service(400G) > 0`.
2. `context-doubling-increases-clos-service` (`4` instances across `2`
   bandwidths x `2` node pairs on physical `rnic-cn`): `service(16) >
   service(8)`.
3. `physical-clos-exceeds-ideal-4hop-manifold` (`4` instances across `2`
   prompts x `2` bandwidths on `origin`): `service_cn > service_nn_4hop`,
   reflecting in-band control reservation, `0.9x` PRBS pacing, `448`-node
   Ring-CAM resequencing and ACK return atop the same four-link forward path.

All conservation, provenance, gitlink, binary, baseline-digest, role-derivation,
`448`-rank topology, four-link path-resolution, `[RNIC manifest]
topology=.../target-clos.topo switch=ns-tm3`, PCIe-ordering, quiescence,
disabled-arm non-emission, bounded-schema byte-identity and physical-bound
checks are **fatal and unscored**: any single violation marks the study `VOID`.

## Scope and task closure

A clean `PASS` qualifies the packet KV handoff on PLACE-5's fixed `448`-rank
physical target topology and closes both TRAF-64 and TRAF-61. It does not claim
hardware NIC/switch calibration against silicon, live `56`-engine host process
retention (CORE-52), or kernel-cycle lookup pricing (CORE-53).
