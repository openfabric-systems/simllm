# Buffered Simple peer reads on the retained physical calendar

**Verdict: PASS (`run1`, first scored execution against pre-registered freeze `a7e5db7d`, `summary.json` SHA-256 `5eab15c1f0092aa3a84207763a63727d642fa3889d52cb30905802c7064788e7`).**

The source-ordered NCCL Ring path now executes `connection_mode="buffered_read"` on the single retained `NvlinkCausalEngine` and `GpuPeerPacketSession` calendar, closing **TRAF-93**. For `LL` and `LL128`, `buffered_read` preserves receiver-side peer writes (`PEER_WRITE`) and matches `connection_mode="buffered"` byte for byte across packets, timestamps, FIFO events and GPU resource visits. For `SIMPLE`, every useful sending stripe stores into the sender's own local HBM FIFO (`local_fifo_store`), completes before `fence_and_tail_publication` and the 8-byte `tail` counter, and waits for the matching receiver to observe `tail` visibility before issuing a `PEER_READ` extent (`source=requester`, `destination=buffer_owner`).

Each `PEER_READ` extent installs a response gate on `NvlinkCausalEngine` at admission before request visibility. The physical calendar delivers the zero-payload request packet (`packet_kind="other_control"`) to the data-owning GPU; only at request visibility does the owner's global-memory visit (`peer_read_source_memory`, attributed to the requesting block on `f"{owner_rank}:memory"` without requiring a resident sender block) become eligible. Response packet transmission (`packet_kind="data"`, carrying useful bytes once) waits for that memory visit to release the gate once, consumer `reduce_pack` / `pack_copy` and `output_store` wait for response visibility, and the 8-byte `head` counter returns FIFO capacity only after required responses and output work finish.

All cycle, memory and transport parameters in this study are declared synthetic inputs (`evidence_class="declared_model_not_hardware_measurement"`, `calibration_claim: false`), pinned to NCCL commit `7b83616df3ae082a1f32bb74c27458bfe8153a13`. Physical cost identification and untouched hardware accuracy validation remain owned by **TRAF-94** and **TRAF-43**; wider registered/direct-read, proxy, switched-fabric and RCCL branches remain explicit **TRAF-54** work.

## Evidence summary by class

Evidence classes are reported separately and never summed into one combined denominator:

| Evidence class | Scope | Frozen relation and observed outcome |
|---|---:|---|
| Fatal and refusal guards | `10/10` guard families + all `96` collective and `64` step runs | `VALID`: byte and output conservation, request/service/response/head causal order, physical floors, single-release pre-visibility gates without clock reentry, empty-slice zero-payload/zero-visit progress (`payload=4` on 4 ranks), repeated 8-step slot reuse and `LL -> SIMPLE -> LL128` switching on one read-capable communicator, communicator placement immutability, explicit `buffered` and `LL`/`LL128` write identity, unchanged `nccl=None` source-off packet baseline, and explicit refusals on unsupported placement, missing forward/return routes, duplicate gates and packet-only critical-path external gates. |
| Oracle 1: isolated gated read | `18/18` exact rows | Across `isolated_read_bytes` in `{16, 256, 1024}`, `link_rates_bytes_per_second` in `{12.5, 50}` GB/s and `read_service_delays_ps` in `{0, 10,000, 1,000,000}` ps, adding `D` ps shifts every response packet `tx_started_at_ps` and final extent visibility by exact `+D` (`0 ps` residual) while keeping request timestamps and bytes identical and satisfying `strengthened_floor_ps <= final_visible_ps <= isolated_ceiling_ps`. |
| Oracle 2: isolated remote-memory visit | `12/12` exact rows | Across `{16, 256, 1024}` bytes and `{50, 100}` GB/s (`6` uncontended rows with zero resident blocks on owner rank `0` plus `6` rows contending with local `0:memory` work), uncontended service matches `ceil(bytes * 10^12 / rate)` (`320 -> 160`, `5,120 -> 2,560`, `20,480 -> 10,240 ps`, exact `2x` halving) and concurrent local owner work serializes on the shared `0:memory` cursor (`2 * ceil(bytes * 10^12 / rate)`). |
| Behavioral sweep: Simple Ring collectives | `96` configurations (`48/48` link-rate pairs, `48/48` SM pairs) | Across widths `{2, 4}`, placements `{"buffered", "buffered_read"}`, channels `{1, 2}`, available SMs `{1, 4}`, link rates `{12.5, 50}` GB/s and payloads `{64, 4096, 16384}` B (`warps=5`), raising link rate from `12.5` to `50` GB/s never increases duration (`48/48`) and raising available SMs from `1` to `4` never increases duration (`48/48`). |
| Live serial-graph token metrics | `32` graph configurations (`64/64` prefill and decode steps) | Driving `HtsimStepSink` with `fixed_graph_compute_ps = 200,000 ps` across widths `{2, 4}`, both placements, channels `{1, 2}`, SMs `{1, 4}` and link rates `{12.5, 50}` GB/s yields `TTFT == communication_ps + 200,000 ps` (`32/32`) and `TPOT == communication_ps + 200,000 ps` (`32/32`), so every pairwise metric delta equals the exact collective duration delta (`0 ps` residual). |

## Exact oracle verification

### Oracle 1: isolated gated peer read (`isolated_gated_read.csv`)

Each read emits one 16-byte header-only `REQUEST` packet (`0` payload bytes) from rank `1` to rank `0` and `1` (`16` or `256` B) or `4` (`1,024` B) `RESPONSE` packets from rank `0` to rank `1`:

| Payload (B) | Link rate (GB/s) | Service delay `D` (ps) | Request visible (ps) | First response TX start (ps) | Last response TX start (ps) | Final visible (ps) | Strengthened floor (ps) | Isolated ceiling (ps) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 12.5 | 0 | 2,440 | 2,440 | 2,440 | 6,320 | 6,320 | 6,320 |
| 16 | 12.5 | 10,000 | 2,440 | 12,440 | 12,440 | 16,320 | 16,320 | 16,320 |
| 16 | 12.5 | 1,000,000 | 2,440 | 1,002,440 | 1,002,440 | 1,006,320 | 1,006,320 | 1,006,320 |
| 256 | 50.0 | 0 | 1,480 | 1,480 | 1,480 | 10,640 | 10,640 | 10,640 |
| 256 | 50.0 | 10,000 | 1,480 | 11,480 | 11,480 | 20,640 | 20,640 | 20,640 |
| 256 | 50.0 | 1,000,000 | 1,480 | 1,001,480 | 1,001,480 | 1,010,640 | 1,010,640 | 1,010,640 |
| 1,024 | 12.5 | 0 | 2,440 | 2,440 | 67,720 | 93,200 | 93,200 | 104,360 |
| 1,024 | 12.5 | 10,000 | 2,440 | 12,440 | 77,720 | 103,200 | 103,200 | 114,360 |
| 1,024 | 12.5 | 1,000,000 | 2,440 | 1,002,440 | 1,067,720 | 1,093,200 | 1,093,200 | 1,104,360 |
| 1,024 | 50.0 | 0 | 1,480 | 1,480 | 17,800 | 26,960 | 26,960 | 38,120 |
| 1,024 | 50.0 | 10,000 | 1,480 | 11,480 | 27,800 | 36,960 | 36,960 | 48,120 |
| 1,024 | 50.0 | 1,000,000 | 1,480 | 1,001,480 | 1,017,800 | 1,026,960 | 1,026,960 | 1,038,120 |

For single-response reads (`16` and `256` B), `strengthened_floor_ps` and `isolated_ceiling_ps` coincide and equal the realized visibility timestamp across all delays. For four-packet `1,024`-byte reads, overlapping response propagation and 100 GB/s receiver ingress place `final_visible_ps` right at `strengthened_floor_ps` (`11,160 ps` below the unpipelined sum ceiling `isolated_ceiling_ps`).

### Oracle 2: owner-attributed remote global-memory service (`isolated_remote_memory.csv`)

Every remote visit runs on `(0, "memory")` with `visit.rank == 0` and `visit.block_id == "requester-r1"`:

- Uncontended (`0` resident blocks on rank `0`): `(16, 256, 1024)` B take `(320, 5120, 20480)` ps at `50` GB/s and `(160, 2560, 10240)` ps at `100` GB/s (`0 ps` rounding residual).
- Concurrent with an equal-sized local `local_fifo_store` on rank `0`: the remote visit starts at `local_visit.finished_at_ps` (`320`, `5,120`, `20,480 ps` at `50` GB/s; `160`, `2,560`, `10,240 ps` at `100` GB/s) and completes at `2 * single_service_ps` (`640`, `10,240`, `40,960 ps` at `50` GB/s; `320`, `5,120`, `20,480 ps` at `100` GB/s).

## Collective placement comparison and live token metrics

Across the `48` matched Simple Ring pairs in `placement_comparison.csv`, `buffered_read` over `buffered` duration ratios span `0.983578` to `1.143364` (`-15,920` to `+318,960 ps`), confirming the pre-registered expectation that neither placement dominates universally:

- At `(width=2, channels=2, sms=4, link_rate=12.5 GB/s, payload=4,096 B)`, `buffered_read` finishes in `953,520 ps` versus `969,440 ps` for `buffered` (`-15,920 ps`, ratio `0.983578`): fast 100 GB/s sender-local FIFO stores allow 8-byte `tail` publication to cross the 12.5 GB/s link without waiting for multi-stripe peer-write serialization, letting two resident channels stagger request and response traffic across the full-duplex link.
- In the remaining `47` pairs, the explicit read-request hop and post-arrival owner-memory service add `+7,360` to `+318,960 ps` (`1.008813x` to `1.143364x`).
- Increasing link rate (`12.5 -> 50` GB/s) reduces or preserves collective completion in `48/48` pairs (up to `1.930x` speedup at `width=2, buffered, channels=2, sms=4, payload=16,384 B`). Increasing available SMs (`1 -> 4`) reduces or preserves completion in `48/48` pairs (`1.000x` on single-channel runs that need one SM per rank; `1.448x` to `1.908x` on two-channel runs that serialize waves on `1` SM).

In the `32` live `HtsimStepSink` configurations (`live_graph.csv`), `TTFT` and `TPOT` span `1,444,960` to `4,896,640 ps` (`1,244,960` to `4,696,640 ps` executed two-collective communication plus exact `200,000 ps` fixed synthetic compute on every prefill and decode step).

## Chronology and reproduction

| Artifact or commit | Identity and role |
|---|---|
| `a7e5db7d` | Pre-registration freeze commit (`examples/nccl_simple_read_v1/expectations.json` and `expectations.md`) preceding implementation and execution. |
| `36c8e383` | Implementation commit (`NvlinkCausalEngine` response gate, `GpuPeerPacketSession` zero-payload control projection, `NcclGpuResources` `target_rank` memory visits, `NcclChannelRuntime` `buffered_read` Simple execution, unit tests and `run_study.py`). |
| `run1` (`summary.json`) | First and only external scored execution (`5eab15c1f0092aa3a84207763a63727d642fa3889d52cb30905802c7064788e7`); zero retries or post-run edits. |

Reproduce into an external output directory outside the checkout:

```bash
PYTHONPATH=. python examples/nccl_simple_read_v1/run_study.py --output "$SIMLLM_SIMPLE_READ_OUT"
```
