# `ncclNet` Plugin ABI Seam and Device-Facing Packet-Emission Contract Results (`ncclnet_packet_emission_seam_v1`)

The reviewed study state is `VALID` (`4 of 5` pre-registered exact oracles,
`3 of 4` pre-registered behavioral instances, `6 of 6` fatal guards, and
`6 of 6` refusal controls, plus `2 of 2` post-specified regression checks
correcting two specification errors in the freeze without widening or altering
the frozen expectation files). Every device emission on both sides of the
`ncclNet` / `rccl-net` plugin boundary carries per-port `extent_token` and
per-packet `attempt_token` identities verified by `PacketPortLedger`, every
absent or disabled device port fails closed transactionally, and the default
zero-time `NcclStack` path (`plugin_seam=None`) stays byte-identical. This
closes **`BACK-47`**, while **`COMP-15`** retains calibrated service timing,
the receive leg, GPU-initiated rings, and runtime metric projection.

`calibration_claim` is `false`.

## Freeze Integrity and Chronology

The expectations-only commit `f7fb70b056afc7ec5c6e4b1a439ef2aa03314bc9` preceded
the mechanism commit `703e5b6edc69a777c4e8a60ffe17be3c223526b4` and all study
executions. Both `expectations.json`
(`c3f4446837b4821da944d09806e37f613822b2001bbbd7f13658206b0f2a2a1d`) and
`expectations.md`
(`2d9ded0b11defb0384cb106313c8abafba48b1e98bd4b4ea0ffcfb676546310c`) stayed
byte-identical throughout.

| Event | Commit | Artifact SHA-256 | Reviewed state | Finding |
|---|---|---|---|---|
| expectations-only freeze | `f7fb70b056afc7ec5c6e4b1a439ef2aa03314bc9` | `expectations.json`: `c3f4446837b4821da944d09806e37f613822b2001bbbd7f13658206b0f2a2a1d` | frozen | Froze `G1`-`G6`, `E1`-`E5`, `B1`-`B4`, and `R1`-`R6` before mechanism or test edits. |
| mechanism and harness | `703e5b6edc69a777c4e8a60ffe17be3c223526b4` | none (aborted in `E3`) | pre-scoring abort (`run1`) | Raised `ValueError` in `_validated_ring_layout` on frozen `E3.allreduce` (`W=4`, `P=8,192 B`, `chunk_bytes=4,096 B`) because per-step ring share `P / W = 2,048 B` is smaller than `chunk_bytes = 4,096 B`. |
| non-fatal `E3` refusal capture | `289078377b6d11f2e65d425f1633e4fae5f41fe2` | `results.json`: `b5ec8319438012d203070c8c433ec485024f9c47fef1154771ec9da7705677d1`; `emissions.csv`: `d62d443e235924795c46b86c1a2575facfa3fab091cf2830bced5e3d4822a8e1` | `VOID` (`run2`) | Completed all cells and exposed two harness bugs (`B4` inserted ahead of `B1` in dict key order; `B3` runner checked `13` instead of `6 + 6 + 2 + 2 = 16` chained extents) plus the frozen `18`- vs `17`-event count on the reference `INTRA_NODE` stack (`INTRA_NODE` never emits `ncclProxySaveOp`). |
| runner ordering and reference-count alignment | `7dbdc32f89f9fa23a23f03428df4cc676cea8f67` | `results.json`: `03c0bf9ad5c92f2a6c172affa3c456e3a15d428e16f98409f5f9c704b33fa056`; `emissions.csv`: `d62d443e235924795c46b86c1a2575facfa3fab091cf2830bced5e3d4822a8e1` | `VALID` (`run3`) | Byte-identical `emissions.csv` to `run2` (`d62d443e...`); zero mechanism bytes changed. |

Reproduction command (with `SIMLLM_DATA_ROOT` pointing outside the checkout):

```bash
"$SIMLLM_VLLM_PYTHON" examples/ncclnet_packet_emission_seam_v1/run_study.py \
  --output-root "$SIMLLM_DATA_ROOT/ncclnet_packet_emission_seam_v1/run3"
```

## Unscored Fatal Guards (`6 of 6`)

- `G1_expectations_sha256_freeze_ancestry_and_external_output_root`: PASS
  (`f7fb70b0...` is an ancestor of `HEAD`, frozen digests match, external output
  root enforced).
- `G2_default_off_path_event_sequences_and_json_byte_identical`: PASS (`106`
  `INTER_NODE` and `17` `INTRA_NODE` reference events, `0` emissions across all
  five operations and `ncclNetRegMr` when `plugin_seam=None`, JSON streams
  byte-identical).
- `G3_zero_virtual_clock_mutation_across_all_seam_modes`: PASS (`0` clock
  mutations across every off-path, active-seam, and refused call).
- `G4_packet_port_ledger_extent_and_attempt_conservation`: PASS (`197` emitted
  extents and `380` packet attempts admitted, observed through
  `packet_tx_started -> packet_tx_finished -> packet_rx_arrived -> delivered`,
  and retired cleanly in `PacketPortLedger.snapshot(final=True)` with `0` live
  tokens and exact payload byte totals).
- `G5_strict_json_roundtrip_and_event_sequence_cross_reference`: PASS (`197/197`
  `simllm-nccl-net-packet-emission-v1` records round-trip losslessly and link to
  exact `ncclNet.isend`, `wrap_ibv_post_send`, `simllmRnicRingDoorbell`, or
  `genericOp` sequence indices in `stack.events`).
- `G6_transactional_port_rejection_leaves_events_and_emissions_unchanged`: PASS.

## Scored Pre-Registered Exact Oracles (`4 of 5`)

| Oracle ID | Pre-registered result | Observed evidence |
|---|---|---|
| `E1_inter_node_allreduce_nic_emission_descriptor_doorbell_and_dma_conservation` | PASS | `12` NIC emissions on `rnic-0:roce0`, `24` packet attempts of `1,024 B`, `24,576 B` total `payload_dma_bytes`, `12` distinct `descriptor_id`s, and `12` distinct `simllmRnicRingDoorbell` sequence links. |
| `E2_intra_node_allreduce_gpu_peer_store_conservation_across_nvlink_xgmi_ualink` | PASS | Across `nvlink` (`libnccl-net.so`), `xgmi` (`librccl-net.so`), and `ualink` (`NcclEmissionPortTarget.from_gpu_port`), each run emits `12` GPU peer-store extents, `24` attempts, and `24,576 B` `peer_store_bytes` with `0` NIC descriptors or doorbells. |
| `E3_all_five_operations_exact_egress_byte_and_attempt_counts` | REFUTED (specification error on `allreduce` sub-row; `6 of 7` sub-rows PASS on both routes) | `allgather` (`[6, 12, 24576]`), `broadcast_root` (`[2, 4, 8192]`), `broadcast_interior` (`[2, 4, 8192]`), `broadcast_leaf` (`[0, 0, 0]`), `send` (`[2, 4, 8192]`), and `recv` (`[0, 0, 0]`) match on both `INTER_NODE` and `INTRA_NODE`; see ledgered freeze error and `PS1` below. |
| `E4_devcomm_offload_and_regmr_binding_projection` | PASS | `sendDevComm` and `sendDevComm+recvDevComm` stamp `gpu_fifo_device_offload`; `none` and `recvDevComm` stamp `host_proxy_fifo`; all four carry `registered_buffer_id == "kv-staging"`. |
| `E5_mtu_segmentation_exact_ceiling_formula` | PASS | `4,096 B` `ncclSend` across MTUs `{256, 512, 1024, 1500, 4096}` B emits `{16, 8, 4, 3, 1}` attempts with contiguous offsets summing to `4,096 B` (`1500 + 1500 + 1096 B` at `1,500 B` MTU). |

## Scored Pre-Registered Behavioral Instances (`3 of 4`)

| Behavioral ID | Pre-registered result | Observed evidence |
|---|---|---|
| `B1_libnccl_and_librccl_abi_parity_across_collectives` | PASS | `libnccl-net.so` and `librccl-net.so` emit identical `NcclStackEvent` streams and extent/attempt schedules while preserving distinct plugin library and peer protocol (`nvlink` vs `xgmi`) provenance. |
| `B2_selective_single_side_port_topology_routing` | PASS | GPU-only seam executes `INTRA_NODE` collectives plus zero-emission `INTER_NODE` calls (`payload_bytes=0`, `ncclRecv`, broadcast leaf) and rejects positive-byte `INTER_NODE` sends; NIC-only seam symmetrically executes `INTER_NODE` and rejects positive-byte `INTRA_NODE` peer stores. |
| `B3_multi_operation_monotonic_port_token_continuity` | PASS | Chained `ncclAllReduce -> ncclAllGather -> ncclBroadcast -> ncclSend` emits `16` extents and `32` attempts with strictly increasing `emission_sequence`, `extent_token`, and `attempt_token` and disjoint extent/attempt token sets. |
| `B4_enabled_seam_preserves_exact_underlying_nccl_stack_event_stream` | REFUTED (specification error on frozen `intra_event_count: 18` vs `17`; byte-for-byte invariance holds) | `nccl_stack_events_to_json(stack.events)` is byte-identical between `plugin_seam=None` and enabled `plugin_seam` on both `INTER_NODE` (`106` events) and `INTRA_NODE` (`17` events), with `6` emissions recorded on each route; see `PS2` below. |

## Refusal Controls (`6 of 6`)

All six fail-closed refusal controls (`R1` absent NIC port on `INTER_NODE` and
`ncclNetRegMr`, `R2` disabled NIC port, `R3` absent or disabled GPU peer port on
`INTRA_NODE`, `R4` mismatched `device_kind` / `protocol` / `mtu_bytes <= 0`,
`R5` missing or unknown `ncclNet` symbol exports and tampered emission JSON, and
`R6` host-link or peer-link `PCIE` `GpuPortConfig` rejected as an intra-node
collective peer-store port) raised `ValueError` and left stack events, emissions,
registrations, and channel FIFO counters unchanged.

## Ledgered Freeze Specification Errors and Post-Specified Checks (`2 of 2`)

1. **`E3.allreduce` (`PS1_e3_allreduce_ring_step_divisible_chunking`: PASS,
   post-specified).** In `E3`, the freeze chose `W = 4`, `payload_bytes = 8,192 B`,
   and `chunk_bytes = 4,096 B` and wrote `allreduce: [3, 6, 12288]` by dividing
   `wire_bytes = 12,288 B` by `4,096 B`. In a `W = 4` ring all-reduce, each of the
   `2(W - 1) = 6` causal ring steps transfers `P / W = 2,048 B`, which cannot
   coalesce across ring steps into three `4,096 B` extents and is rejected by
   `_validated_ring_layout` when `chunk_bytes > P / W`. Post-specified check
   `PS1` verifies `ncclAllReduce` on both `INTER_NODE` and `INTRA_NODE` at
   `(P = 8,192 B, chunk_bytes = 2,048 B, mtu_bytes = 2,048 B) -> [6, 6, 12288]`
   and `(P = 16,384 B, chunk_bytes = 4,096 B, mtu_bytes = 2,048 B) -> [6, 12, 24576]`.
2. **`B4.intra_event_count` (`PS2_b4_intra_node_17_event_reference_parity`: PASS,
   post-specified).** `B4` stated `18` events for the reference `W = 4`,
   `4,096 B` `INTRA_NODE` `ncclAllReduce` by counting `ncclProxySaveOp`, which
   only `INTER_NODE` emits; the unmodified baseline (`plugin_seam=None`, locked
   by `tests/test_nccl_stack.py`) emits `17` events (`3` init + `4` plan + `3`
   launch + `6` `genericOp` + `1` completion), and enabling `plugin_seam`
   reproduces all `17` events byte for byte (`stack_events_byte_identical: true`).
