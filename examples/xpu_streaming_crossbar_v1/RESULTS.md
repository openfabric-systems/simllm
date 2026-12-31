# xPU streaming crossbar v1: results against pre-registered expectations

Study `xpu_streaming_crossbar_v1` closing `COMP-49`. Pre-registered in
expectations-only commit **`405d967d5f32fb3c9b81816889c8db87eb4e78cf`**
([expectations.md](expectations.md), [expectations.json](expectations.json)
SHA-256
`c79361f566eb73e880513c9dd6948465b7c4996a536fc436ca12486f37387b1f`), which
landed before `simllm/compute/crossbar.py`, before the device-wiring changes,
before the study runner, and before any execution.

**Verdict (`run4`): `PASS` (`void: false`, `calibration_claim: false`). All
`6/6` fatal guards held. In separate, unsummed evidence classes: `6/6`
exact-oracle rows passed, `6/6` prospective behavioral instances passed, and
`10/10` refusal controls passed.**

## Summary

`simllm.compute.crossbar.XpuStreamingCrossbar` reifies the xPU device's
inter-subsystem communication as contention-free, point-to-point streaming FIFO
lanes across the five xPU subsystem classes (`hardware_scheduler`, `hbm`,
`copy_engine`, `pcie_host_port`, and `scale_up_port`). Unlike the RNIC's
NoC-like signal-slot bus (`BACK-53`), the GPU model has no shared bus and no
NoC arbitration: each `(source_endpoint -> destination_endpoint)` pair owns a
dedicated FIFO lane, producers push typed work descriptors
(`XpuHbmAccessDescriptor`, `XpuPeerStoreDescriptor`, `XpuCopySegmentDescriptor`,
and `XpuResourceVectorDescriptor`), destinations consume them in strict FIFO
order, and every crossing emits paired `push` and `consume` records under
`simllm-xpu-crossbar-event-v1` (or updates per-lane summaries with zero
retained event objects in quiet counter mode).

The crossbar adds zero cycles and zero picoseconds of interconnect latency and
owns no calibration coefficients, resource registries, or service-model fits.
When enabled by default on `GpuDevice`, replaying the accepted `gpu_task_mix`
and `gpu_service_model` suites emits `78,872` verified crossbar events while
reproducing every accepted CSV artifact byte for byte.

## Chronology and full run disclosure

Every external run directory under `$SIMLLM_DATA_ROOT` was preserved untouched.
No literal or band in `expectations.json` or `expectations.md` was edited after
the freeze commit.

| Stage or run | Commit | Outcome and disclosure |
|---|---|---|
| Expectations freeze | `405d967d5f32fb3c9b81816889c8db87eb4e78cf` | Pure expectations-only commit (`expectations.json` SHA-256 `c79361f566eb73e880513c9dd6948465b7c4996a536fc436ca12486f37387b1f`). |
| Implementation and runner | `1bed9fcd3468352401c48a3179267403025359c9` | Landed `simllm/compute/crossbar.py`, `GpuDevice.crossbar` wiring across `SmSchedulerModel` and `CopyEngineServiceModel`, `run_study.py`, and unit tests. |
| `run1` | `1bed9fcd3468352401c48a3179267403025359c9` | Pre-scoring harness abort before `results.json`: `run_study.py` passed positional arguments to keyword-only `MIXED_MAKESPAN.architecture(...)`. Fixed in `a9eb3d9a0c055968f2123f0585bec2d2e14d09d4`. |
| `run2` | `a9eb3d9a0c055968f2123f0585bec2d2e14d09d4` | Pre-scoring harness abort before `results.json`: `run_study.py` called `TASK_MIX.run_study` rather than `TASK_MIX.main()` with rebound `sys.argv`. Fixed in `a27b06834e3c537efeaec508f7baa26ee811d0b6`. |
| `run3` | `a27b06834e3c537efeaec508f7baa26ee811d0b6` | `VOID` (`results.json` SHA-256 `12a2b8c15eea87940574efc6ffbc7df07d68d7f97ee8510d7b214d419fb97fa8`, preserved untouched): `6/6` exact-oracle rows, `6/6` prospective behavioral instances, and `10/10` refusal controls passed, while `G2` and `G4` failed (`4/6` guards) because `_verify_crossbar_invariants` checked monotonic `ev.cycle` across the concatenation of multiple independent local-cycle-0 `estimate(...)` replay epochs on one shared `GpuDevice`. |
| Epoch-partition guard fix | `3d10eeed1ff11f7c62885181982f85c09ec341de` | Added `XpuStreamingCrossbar.events_by_epoch()` and verified per-epoch cycle monotonicity alongside cross-epoch contiguous sequence numbering. |
| `run4` (published) | `3d10eeed1ff11f7c62885181982f85c09ec341de` | **`PASS`** ([results.json](results.json) SHA-256 `0169e3754bd6c2929386a5c2b26fd98ba1170c7e0cd39b1edd41c26affdfc1f7`): `6/6` fatal guards, `6/6` exact-oracle rows, `6/6` prospective behavioral instances, and `10/10` refusal controls, reproducing every raw observation of `run3`. |

Portable reproduction command:

```bash
PYTHONPATH=. SIMLLM_DATA_ROOT="$SIMLLM_DATA_ROOT" \
  python examples/xpu_streaming_crossbar_v1/run_study.py \
  --output-dir "$SIMLLM_DATA_ROOT/run4"
```

## Fatal guards (unscored; `6/6` held)

| Guard | Result | Observed evidence |
|---|---|---|
| `G1_expectations_sha256_and_freeze_ancestry_verified` | Held | `expectations_sha256` matches frozen digest; `git merge-base --is-ancestor 405d967d... HEAD` exit code `0`. |
| `G2_default_composed_device_preserves_architecture_identity_and_all_accepted_studies` | Held | `device.architecture is base_architecture` (`identity_ok: true`), `gpu_device_ports_v1` exit code `0` (`54/54` guards, `11/11` scored), `mixed_makespan_v1` exact, and `78,872` active crossbar events verified. |
| `G3_zero_cycle_and_zero_ps_timing_neutrality_across_all_crossbar_modes` | Held | Disabled, quiet-counter, and full-event crossbar modes produce identical `[4397, 4397000]` ring `(cycles, duration_ps)` and identical timing across all `4` copy directions. |
| `G4_per_lane_fifo_push_consume_bijection_and_causal_timestamps_hold` | Held | Contiguous `0..N-1` sequence IDs, per-epoch monotonic event cycles, per-lane FIFO `push`/`consume` bijection, `consume_cycle >= push_cycle`, and zero residual in-flight descriptors at quiescence across all active replays. |
| `G5_disabled_crossbar_is_not_applicable_emits_zero_events_and_rejects_requests` | Held | `XpuCrossbarConfig(enabled=False)` reports `applicability == "not_applicable"`, emits `0` events, preserves `disabled_jct_ps == 84,000`, and raises `ValueError` on direct lane access. |
| `G6_clean_worktree_and_no_writes_outside_output_dir` | Held | `--allow-dirty` off; `git status --porcelain` clean before and after execution. |

## Exact-oracle rows (`6/6` passed)

| ID | Result | Observed quantities |
|---|---|---|
| `E1_nccl_ring_dual_lane_descriptor_byte_and_cycle_conservation_exact` | Pass | 8-warp `nccl_ring_step` (`16 B/cycle`) finishes in `4,397` cycles and emits `4,096` events: `1,024` HBM descriptors (`65,536` B, peak FIFO depth `28`, total wait `448` cycles) and `1,024` scale-up descriptors (`65,536` B, peak FIFO depth `225`, total wait `460,288` cycles). |
| `E2_sm_peer_store_crossbar_cycles_and_terminal_completion_exact` | Pass | 6-cell `(64 B, 128 B) x (16.0, 8.0, 4.0 B/cycle)` grid emits `64` scale-up events and `0` HBM descriptors per cell with exact terminal cycles `328`, `456`, `712` (`64 B`) and `456`, `712`, `1,224` (`128 B`). |
| `E3_copy_engine_two_hop_crossbar_routing_and_runtime_jct_exact` | Pass | All four `CopyDirection` routes traverse exact two-hop `source -> copy_engine:ce0 -> destination` lane sequences; `CoarseDeviceRuntime` host-copy JCTs match `84,000`, `148,000`, `276,000` ps (`4,096 B`) and `276,000`, `532,000`, `1,044,000` ps (`16,384 B`). |
| `E4_accepted_nvidia_csv_baselines_reproduce_byte_for_byte_with_active_crossbar` | Pass | `78,872` active crossbar events emitted while all four tracked `gpu_service_model` and `gpu_task_mix` CSV SHA-256 digests reproduce byte for byte. |
| `E5_rnic_submission_producer_crossbar_descriptor_inventory_exact` | Pass | 4-WQE RNIC producer sweep traverses `0` host-port descriptors (`host_cpu_driver`), `4` descriptors (`cpu_proxy`), and `5` descriptors (`gpu_initiated`, 4 WQE ring writes plus 1 doorbell write). |
| `E6_typed_resource_vector_descriptor_transport_and_json_roundtrip_exact` | Pass | `8` `XpuResourceVectorDescriptor` transfers emit `16` events conserving `registry_sha256`, `known_mask`, and `values` with lossless canonical JSON round-trip and zero crossbar-owned calibration state. |

## Prospective behavioral instances (`6/6` passed)

| ID | Result | Physical and queueing mechanism verified |
|---|---|---|
| `B1_point_to_point_lanes_exhibit_zero_cross_lane_interference_unlike_shared_destination` | Pass | Dedicated point-to-point lanes isolate non-overlapping destinations: peer-store scale-up wait stays `1,872` cycles before and after `256` H2D DMA transfers (`0` cross-lane residual) and `1,936` cycles isolated vs co-scheduled with an HBM task on a dual-SM wide-issue device, whereas two concurrent HBM tasks sharing `hardware_scheduler -> hbm` raise HBM lane wait `448 -> 1,920` cycles (`> 2 * 448`). |
| `B2_ring_warp_concurrency_reduces_makespan_while_increasing_scale_up_lane_queue_wait` | Pass | Raising ring warps per channel `1 -> 4 -> 8` cuts makespan `26,327 -> 6,791 -> 4,397` cycles while strictly increasing scale-up lane peak FIFO depth `3 -> 12 -> 225` and total lane wait `4,608 -> 23,040 -> 460,288` cycles. |
| `B3_peer_ceiling_halving_ladder_strictly_increases_scale_up_lane_wait_cycles` | Pass | Halving scale-up ceiling `16 -> 8 -> 4 B/cycle` increases total scale-up lane wait `1,872 -> 3,856 -> 7,824` cycles at `64 B` and `3,856 -> 7,824 -> 15,760` cycles at `128 B`. |
| `B4_directional_host_ceiling_override_widens_h2d_hop_with_zero_d2h_crossbar_drift` | Pass | Overriding `host_ingress_bytes_per_cycle` (`64 -> 16`) widens H2D terminal completion `84 -> 276` cycles while keeping D2H JCT at `84,000 ps` and D2H crossbar event streams byte-identical. |
| `B5_concurrent_task_order_flip_reverses_cycle0_lane_push_and_shifts_g1_makespan_by_1_cycle` | Pass | `[memory, network]` pushes `(8, 0)` `(hbm, peer)` descriptors at cycle `0` (`329` cycles), whereas `[network, memory]` pushes `(0, 8)` at cycle `0` (`328` cycles), exposing the 1-cycle issue-arbitration asymmetry on the crossbar lanes. |
| `B6_quiet_counter_mode_matches_recorded_lane_totals_with_zero_retained_events` | Pass | `record_events=False` retains `0` event objects vs `4,096` when enabled while producing identical `XpuCrossbarLaneSummary` counts, bytes, peak FIFO depths, and wait-cycle totals. |

## Refusal controls (`10/10` passed)

All ten negative controls (`R01`..`R10`) failed closed with actionable
`ValueError` or `KeyError` diagnostics and zero partial state mutation:
unsupported config version (`R01`), self-loop lane (`R02`), undeclared lane
(`R03`), acausal consume cycle / empty lane pop (`R04`), disabled crossbar lane
push (`R05`), crossbar-owned calibration/rate parameter (`R06`), non-zero value
on an unknown resource-vector mask bit (`R07`), malformed `registry_sha256`
(`R08`), non-monotonic intra-lane push cycle (`R09`), and malformed event
schema (`R10`).

## Scope and boundaries

This study makes no silicon timing claim (`calibration_claim: false`). The xPU
crossbar is contention-free by architectural design; port ceilings remain
declared or unmeasured until `COMP-41`, host-port packet vocabulary binding
remains `COMP-40`, and the RNIC NoC-like signal-slot event bus remains
`BACK-53`.
