# `ncclNet` Plugin ABI Seam and Device-Facing Packet-Emission Contract Expectations (`ncclnet_packet_emission_seam_v1`)

## Scope and Pre-Registration Status

This pre-registration freezes the acceptance contract, exact conservation equations,
and fail-closed refusal controls for **`BACK-47`** (`docs/modules/backends.md`)
before any mechanism or test edits exist on the branch:

- Name the mirrored NCCL/RCCL communication-stack boundary in
  `simllm.compute.nccl_stack` as the `ncclNet`-shaped plugin ABI seam
  (`libnccl-net.so` for NVIDIA NCCL and `librccl-net.so` for AMD RCCL, exporting
  `regMr`, `isend`, `irecv`, and `test`, with optional device offload requested
  via `*sendDevComm` / `*recvDevComm`).
- Register the device-facing packet-emission half on both sides of the boundary:
  1. **Toward the NIC (`NcclRoute.INTER_NODE`, `ncclNet.isend`):** the WQE / TX
     descriptor identity, the `simllmRnicRingDoorbell` event link, and the
     payload DMA byte count and DMA source (`host_proxy_fifo` vs
     `gpu_fifo_device_offload` under `sendDevComm`), plus any registered
     `ncclNetRegMr` `buffer_id`.
  2. **Toward the GPU (`NcclRoute.INTRA_NODE`, `genericOp`):** the intra-node
     peer stores (`store_count`, `peer_store_bytes`, `target_peer_rank`, and
     peer transport protocol `nvlink`, `xgmi`, or `ualink`, interoperable with
     `GpuPortConfig`).
- Every emission carries the `extent_token` and per-packet `attempt_token`
  identities of the target device port (`port_id`, `device_kind`, `protocol`),
  validated against `simllm.core.packet_port.PacketPortLedger`.
- Any call that would emit onto an absent (`None`) or disabled (`enabled=False`)
  device port is rejected transactionally (`ValueError`) rather than silently
  dropped, leaving `stack.events`, `stack.packet_emissions`, and channel FIFO
  counters unchanged.
- The default zero-time skeleton (`plugin_seam=None`) remains the exact off path
  with frozen call sequences and `nccl_stack_events_to_json` outputs
  byte-identical and `VirtualClock.now_ps` unmutated. `COMP-15` retains
  calibrated service, the receive leg, and metric projection.

`calibration_claim` is `false`.

## Exact Conservation Formulas

For communicator world size $W \ge 2$, payload size $P > 0$, chunk quantum $C$,
and port MTU $M$:

- Per-rank outgoing wire bytes:
  - `ncclAllReduce`: $B_{\text{AR}} = 2 (W - 1) \lfloor P / W \rfloor + \text{remainder\_slice}$ (`2 (W - 1) (P / W)` when $W \mid P$)
  - `ncclAllGather`: $B_{\text{AG}} = (W - 1) P$
  - `ncclBroadcast`: $P$ on root and interior ranks, $0$ on the leaf rank at distance $W - 1$
  - `ncclSend`: $P$
  - `ncclRecv`: $0$ outgoing send emissions
- Each emitted chunk of $b \le C$ bytes creates one port extent (`extent_token`)
  segmented into $K = \lceil b / M \rceil$ contiguous packet attempts
  (`attempt_token != extent_token`) whose payload slices partition $[0, b)$
  exactly ($\sum_{j=0}^{K-1} \text{payload\_bytes}_j = b$).

## Evidence Classes

1. **Fatal Guards (`G1`-`G6`, unscored):** Freeze SHA-256 ancestry and external
   output root; byte-identical `plugin_seam=None` off-path event sequences across
   all 5 operations and `ncclNetRegMr`; `0 ps` `VirtualClock` mutation across all
   modes; `PacketPortLedger` conservation on every target port; strict JSON
   round-trip and `stack.events` sequence cross-reference; transactional refusal
   invariance.
2. **Exact Oracles (`E1`-`E5`):** `12`-extent / `24`-attempt / `24,576 B`
   `INTER_NODE` NIC descriptor+doorbell+DMA conservation (`E1`); `NVLINK`,
   `XGMI`, and `UALINK` `INTRA_NODE` GPU peer-store conservation (`E2`); all 5
   operations exact egress counts (`E3`); `*sendDevComm` / `*recvDevComm` and
   `ncclNetRegMr` provenance projection (`E4`); and $\lceil 4096 / M \rceil$
   MTU segmentation across $\{256, 512, 1024, 1500, 4096\}$ B (`E5`).
3. **Behavioral Instances (`B1`-`B4`):** `libnccl-net.so` vs `librccl-net.so`
   schedule parity (`B1`); single-side GPU-only vs NIC-only port topology
   enforcement (`B2`); 4-operation monotonic port token continuity (`B3`); and
   byte-identical underlying `NcclStackEvent` streams when `plugin_seam` is
   enabled (`B4`).
4. **Refusal Controls (`R1`-`R6`):** Absent NIC port (`R1`), disabled NIC port
   (`R2`), absent/disabled GPU peer port (`R3`), mismatched `device_kind` /
   protocol / `mtu_bytes <= 0` (`R4`), missing required `ncclNet` exports or
   malformed emission JSON (`R5`), and host-only `PCIE` `GpuPortConfig` rejected
   as an intra-node GPU peer-store port (`R6`).
