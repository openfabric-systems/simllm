# Pre-Registration: Vendor Peer-Port Instantiation for AMD xGMI/RCCL and UALink (`vendor_peer_ports_v1`)

## Governing Task and Closure Scope

This expectations-only freeze precedes all implementation and study execution for
`COMP-35` (`Completeness; P1; M`) in `docs/modules/compute.md`:

1. Instantiate vendor peer ports on `GpuDevice` for `GpuPortProtocol.XGMI` (AMD
   Infinity Fabric) and `GpuPortProtocol.UALINK` (UALink 200G 1.0) behind the
   existing `COMP-34` port composition boundary without altering `GpuPortReport`
   or any accepted NVIDIA artifact.
2. Add explicit collective-stack producer identity (`GpuCollectiveProducer.NCCL`
   and `GpuCollectiveProducer.RCCL`), requiring `RCCL` on `XGMI` devices,
   requiring `NCCL` on `NVLINK` devices, and requiring an explicit declaration on
   `UALINK` devices.
3. Enforce fail-closed configuration on both protocols:
   - An enabled `XGMI` or `UALINK` port must supply an explicit
     `declared_ceiling` carrying non-empty provenance, `validity_window`,
     `relative_uncertainty`, and `created` date; omitting `declared_ceiling` or
     `validity_window`, or claiming `FIRST_PARTY_MEASURED` /
     `CALIBRATION_DERIVED` provenance where no first-party measurement exists,
     fails closed during configuration with a diagnostic naming the port and
     protocol.
   - Unit-checked builders `declared_xgmi_ceiling` and `declared_ualink_ceiling`
     derive unidirectional per-device payload ceilings and reject the two
     documented nameplate traps: AMD's `directions = 2` bidirectional-sum
     convention (`docs/papers/amd-gpu-fabric.md`) and UALink 1.0's `212.5 GT/s`
     raw layer-1/FEC signalling rate passed in place of its `200.0 GT/s` payload
     data rate (`docs/design/packet-device-model.md`).
   - An `XGMI` or `UALINK` `PEER_STORE_EGRESS` port with a valid
     `declared_ceiling` instantiates the derived peer-store egress cursor slot
     even when the base architecture carries `calibration.nvlink = None`, and
     never borrows an underlying `NvlinkProfile` rate when one is present.

No silicon calibration claim is made (`calibration_claim: false`).

## Swept Parameters and Closed-Form Predictions

1. **Vendor protocol and tier / lane width**:
   - AMD `XGMI` + `RCCL` (`16` lanes/link, unidirectional `directions = 1`):
     `mi250x_gcd` (`25.0` Gbps x `4` peer links = `200.0 GB/s`), `mi300x`
     (`32.0` Gbps x `7` peer links = `448.0 GB/s`), `mi355x` (`38.4` Gbps x `7`
     peer links = `537.6 GB/s`).
   - UALink 1.0 `UALINK` (`200.0` GT/s payload data rate = `25.0 GB/s` per lane
     unidirectional): `ualink_x1` (`25.0 GB/s`), `ualink_x2` (`50.0 GB/s`),
     `ualink_x4` (`100.0 GB/s`), `ualink_8x4_pod` (`800.0 GB/s`).
2. **Transfer payload / chunk size and mechanism**:
   - SM peer-store egress (`32` stores of `{64, 128, 4096}` bytes on an
     `nvlink = None` base architecture) and `nccl_ring_allreduce_launch`
     (`65,536` bytes, `2` SMs, `8.0` bpc halved ceiling -> `[8,392, 8,493]`
     cycles).
   - Copy-engine P2P DMA (`CoarseDeviceRuntime`, `gpu:0:hbm -> gpu:1:hbm` over
     `{65536, 262144}` bytes) with concurrent verification of `0 ps` drift on
     host `PCIE` `HOST_TO_DEVICE` and `DEVICE_TO_HOST` (`84,000 ps` at `4,096` B,
     `276,000 ps` at `16,384` B).

## Evidence Classes (Reported Strictly Separately, Never Summed)

- **Fatal guards (`G1..G6`, unscored)**: freeze SHA-256 and ancestry (`G1`),
  byte-for-byte reproduction of `gpu_device_ports_v1` and all accepted NVIDIA
  `gpu_task_mix`, `gpu_service_model`, and `mixed_makespan_v1` baselines (`G2`),
  default NVIDIA object-identity and `NCCL` producer preservation (`G3`),
  `nvlink = None` instantiation and renamed profile provenance for `XGMI` with
  `RCCL` and `UALINK` (`G4`), disabled-port inertness and capability rejection (`G5`),
  and clean worktree (`G6`).
- **Exact-oracle rows (`E1..E5`)**: unidirectional payload ceilings (`E1`),
  `6/6` exact SM peer-store cycle rows (`E2`), `0 ps` host PCIe isolation (`E3`),
  exact NVIDIA baseline SHA-256s (`E4`), and uncertainty/date/reference
  propagation (`E5`).
- **Prospective behavioral instances (`B1..B6`)**: AMD CDNA tier cycle ordering
  (`B1`), UALink lane-width cycle ordering (`B2`), P2P copy-engine DMA JCT
  ordering with zero host drift (`B3`), halved-ceiling ring band containment
  (`B4`), non-borrowing of underlying `NvlinkProfile` (`B5`), and
  `RCCL` and `NCCL` producer binding discrimination (`B6`).
- **Refusal controls (`R01..R12`)**: undeclared `XGMI` and `UALINK` ports,
  `FIRST_PARTY_MEASURED` claims, missing `validity_window`, AMD `directions = 2`
  bidirectional trap, UALink `212.5 GT/s` raw signalling-rate trap, mismatched
  or omitted `collective_producer`, host-role misuse, and uncertainty narrowing.

## Reproduction

```bash
python3 examples/vendor_peer_ports_v1/run_study.py \
  --output-dir "${SIMLLM_DATA_ROOT:?set SIMLLM_DATA_ROOT}/comp35_runs/run1"
```
