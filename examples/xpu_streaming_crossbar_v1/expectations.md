# Pre-Registration: xPU Point-to-Point Streaming Crossbar (`xpu_streaming_crossbar_v1`)

## Governing Task and Closure Scope

This expectations-only commit freezes all parameters, closed-form invariants,
behavioral predictions, and fail-closed refusal controls before implementing or
executing `COMP-49` (`Completeness; P1; M`) in `docs/modules/compute.md`:

1. Reify inter-subsystem communication inside `GpuDevice` as a contention-free
   streaming crossbar (`simllm.compute.crossbar.XpuStreamingCrossbar`) linking
   the five xPU subsystem kinds declared in `README.md`:
   `hardware_scheduler`, `hbm`, `copy_engine`, `pcie_host_port`, and
   `scale_up_port`.
2. Model every directed subsystem pair as an independent point-to-point FIFO
   lane (`XpuCrossbarLane`) with zero shared bus and zero NoC arbitration:
   a producer pushes typed immutable work descriptors (`XpuHbmAccessDescriptor`,
   `XpuPeerStoreDescriptor`, `XpuCopySegmentDescriptor`, or
   `XpuResourceVectorDescriptor`) into its dedicated lane and the destination
   consumes them from the far end in strict FIFO order, emitting paired `push`
   and `consume` `XpuCrossbarEvent` records (`simllm-xpu-crossbar-event-v1`).
3. Own zero calibration coefficients, resource registries, or service-model
   fits: the crossbar adds `0` cycles and `0` picoseconds to every replay, and
   default `GpuDevice` composition reproduces every accepted `gpu_task_mix`,
   `gpu_service_model`, `mixed_makespan_v1`, and `gpu_device_ports_v1` baseline
   byte for byte while preserving `device.architecture is base_architecture`.

No silicon calibration claim is made (`calibration_claim: false`).

## Swept Parameters (Two Independent Axes)

1. **Subsystem traffic topology (`6` families)**:
   - Isolated SM HBM load/store replay (`hardware_scheduler -> hbm`).
   - Isolated SM peer-store egress replay (`32` stores of `{64, 128}` B on
     `hardware_scheduler -> scale_up_port`).
   - Dual-lane NCCL ring all-reduce replay (`65,536` B, `world_size=2`,
     `channels=2`, `chunk_bytes=64`, `warps_per_channel` in `{1, 4, 8}`,
     streaming concurrently over `hardware_scheduler -> hbm` and
     `hardware_scheduler -> scale_up_port`).
   - Concurrent multi-task scheduling (`compute + memory + network` tasks and
     `RnicProducerCoupling` across `host_cpu_driver`, `cpu_proxy`, and
     `gpu_initiated` shapes).
   - Two-hop copy-engine DMA across all four `CopyDirection`s (`HOST_TO_DEVICE`,
     `DEVICE_TO_HOST`, `PEER_TO_PEER`, `DEVICE_TO_DEVICE`) over `{4096, 16384}` B
     through `CoarseDeviceRuntime`.
   - Typed `XpuResourceVectorDescriptor` transport across active and unknown-mask
     resource axes.
2. **Crossbar composition mode and destination port ceiling**:
   - Crossbar mode: `enabled=True, record_events=True` (default),
     `enabled=True, record_events=False` (quiet counter mode), and
     `enabled=False` (inert `NOT_APPLICABLE` module).
   - Destination port ceilings: host `{64.0, 32.0, 16.0}` B/cycle and scale-up
     peer `{16.0, 8.0, 4.0}` B/cycle.

## Evidence Classes (Reported Strictly Separately, Never Summed)

- **Fatal guards (`G1..G6`, unscored)**: freeze SHA-256 and ancestry (`G1`);
  default `GpuDevice` byte-identity across all accepted studies and
  `architecture` object identity (`G2`); `0`-cycle and `0`-ps timing neutrality
  across all crossbar modes (`G3`); per-lane FIFO `push`/`consume` bijection,
  zero residual in-flight descriptors, and causal timestamps (`G4`); disabled
  crossbar inertness and request rejection (`G5`); clean worktree (`G6`).
- **Exact-oracle rows (`E1..E6`)**: `1,024` HBM + `1,024` scale-up descriptors
  (`4,096` events, `65,536` B each, `4,397` cycles) on the C3 ring launch (`E1`);
  `6/6` peer-store cycle rows matching terminal `consume` completion (`E2`);
  2-hop DMA crossbar routing across all 4 `CopyDirection`s and exact `84,000` to
  `1,044,000` ps `CoarseDeviceRuntime` JCTs (`E3`); LF-normalized SHA-256 locks
  on all 4 NVIDIA CSV baselines (`E4`); exact `0`, `4`, and `5` HBM descriptor
  counts for `RnicProducerCoupling` at `wqe_count=4` (`E5`); lossless
  `XpuResourceVectorDescriptor` transport and JSON round-trip (`E6`).
- **Prospective behavioral instances (`B1..B6`)**: `0`-cycle cross-lane
  interference vs positive same-destination queueing (`B1`); ring warp
  concurrency `1 -> 4 -> 8` cutting makespan while strictly increasing scale-up
  lane queue wait and peak FIFO depth (`B2`); peer ceiling `16 -> 8 -> 4`
  B/cycle strictly increasing scale-up lane wait (`B3`); H2D ceiling override
  isolating D2H crossbar hops at `0` ps drift (`B4`); concurrent `G1` task-order
  flip reversing cycle-0 lane push and shifting makespan `329` vs `328` cycles
  (`B5`); quiet counter mode matching recorded totals with `0` buffered events
  (`B6`).
- **Refusal controls (`R01..R10`)**: bad config version, self-loop lane,
  undeclared lane/endpoint, empty or acausal consume, disabled crossbar push,
  calibration/rate parameter injection, malformed resource-vector mask or
  `registry_sha256`, non-monotonic intra-lane push cycle, and invalid event JSON.

## Reproduction

```bash
python3 examples/xpu_streaming_crossbar_v1/run_study.py \
  --output-dir "${SIMLLM_DATA_ROOT:?set SIMLLM_DATA_ROOT}/comp49_runs/run1"
```
