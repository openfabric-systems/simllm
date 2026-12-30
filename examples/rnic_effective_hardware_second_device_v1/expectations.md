# Pre-Registration: Second-Device and Endpoint-Identity Effective-Hardware Snapshot (`rnic_effective_hardware_second_device_v1`)

## Governing Task and Closure Scope

This expectations-only record precedes all implementation and parity execution for
`BACK-50` (`Completeness; P1; M`) in `docs/modules/backends.md`:

1. Project `PcieFabricConfig::host_endpoint_id`,
   `RnicDmaConfig::fabric_endpoint_id`, `RnicHostMemoryConfig::peer_read_grants`,
   and shared-fabric `GpuDevice` compositions (`GpuDeviceConfig`: `gpu_id`,
   `requester_id`, `endpoint_id`, `ordering_domain`, `memory` regions,
   `memory_scope`, and `peer_read_grants`) into
   `renderEffectiveHardwareConfigJson(const RnicDevice&)` and
   `effectiveHardwareConfigSha256(const RnicDevice&)`.
2. Extend both the native C++ reader (`validateRnicSessionConfigRecord` in
   `simllm/backends/rnic/src/session_record.cpp`) and the Python reader
   (`rnic_session_config_from_json` in `simllm/backends/rnic_records.py`) with
   identical acceptance and rejection semantics over every added key.
3. Keep every added key strictly shape-dependent so any unattributed
   single-device configuration (`host_endpoint_id == 0`,
   `fabric_endpoint_id == 0`, empty `peer_read_grants`, and zero shared-fabric
   `GpuDevice` attachments) emits byte-for-byte identical JSON and SHA-256
   digests to the frozen `v1`, `v2`, `v3`, and `bypass` baselines, and preserves
   all `100` rejection-corpus rows (`N001..N100`) of `examples/rnic_records_v3`.

No hardware timing calibration claim is made (`calibration_claim: false`).

## Shape-Dependent Canonical Projection Contract

Within the existing `simllm-rnic-effective-hardware-v1`, `v2`, and `v3` schemas,
four shape-dependent fields are emitted only when active:

- `dma.fabric.host_endpoint_id`: emitted only when `host_endpoint_id != 0`
  (positive `uint64`). An explicit `0` in JSON is rejected.
- `dma.fabric_endpoint_id`: emitted only when `fabric_endpoint_id != 0`
  (positive `uint64`). Requires `dma.fabric.host_endpoint_id` to be present and
  `dma.fabric_endpoint_id != dma.fabric.host_endpoint_id`; when present alongside
  `host_memory`, `host_memory.allocations` cannot own `"gpu_memory"` regions.
- `host_memory.peer_read_grants`: emitted only when non-empty as a strictly
  ascending array of unique positive `uint64` device-owner IDs excluding
  `host_memory.device_owner_id`. An empty array `[]` in JSON is rejected.
- `dma.gpu_devices`: emitted only when `dma.fabric_scope == "shared"` and one or
  more `GpuDevice` instances are currently attached to the RNIC's shared
  `PcieFabric` (`dma.fabric.host_endpoint_id` required). Ordered strictly
  ascending by `endpoint_id`, each element contains:
  - `endpoint_id`: positive `uint64`, distinct from `host_endpoint_id`,
    `dma.fabric_endpoint_id`, and every other GPU's `endpoint_id`.
  - `gpu_id`: positive `uint64`.
  - `memory`: `{"enabled": false}` when disabled, or when enabled:
    `{"allocations": [...], "device_owner_id": <uint64>, "enabled": true, "memory_scope": "owned"|"shared", "registry": {...}}`
    plus optional `"peer_read_grants": [...]` when non-empty. Every GPU
    allocation must be a `"data_region"` with `"owner_kind": "memory_region"`,
    `device_owner_id == memory.device_owner_id`, `owner_id == mkey`, valid
    enabled `path_id` endpoint match, and aligned unique pages; when
    `memory_scope == "shared"`, RNIC `host_memory` must be enabled with an
    identical `registry`, disjoint `device_owner_id`, and disjoint
    `allocation_id`s across the shared `VirtualHostMemory`.
  - `ordering_domain`: positive `uint64`, distinct from the RNIC's submission
    and completion ordering domains and every other GPU's `ordering_domain`.
  - `requester_id`: positive `uint32`.

## Evidence Classes (Reported Strictly Separately, Never Summed)

1. **Fatal guards (`G1..G6`, unscored)**: Frozen expectations SHA-256 and git
   ancestry (`G1`), byte-identity of all `6` frozen unattributed `v1`/`v2`/`v3`
   and `bypass` digests (`G2`), preservation of all `100` `rnic_records_v3`
   rejection rows (`G3`), native + Python acceptance and recursive Python
   freezing across all `8` valid attributed / shared-GPU base fixtures (`G4`),
   native CTest + `examples/rnic_gpu_endpoint_v1/run_study.py --check` (`G5`),
   and clean worktree with zero writes outside `--output-dir` (`G6`).
2. **Prospective behavioral instances (`B1..B7` across `BF1..BF3`)**: Endpoint
   identity hash discrimination across `host_endpoint_id`, `fabric_endpoint_id`,
   and GPU `endpoint_id` (`B1..B3`), WQE-legality `peer_read_grants` hash
   discrimination on the `BACK-46` `host_bounce` and `gpu_direct` configurations
   plus grant-set permutation invariance (`B4..B5`), and full `GpuDeviceConfig`
   field-mutation census, two-GPU attachment-order canonicalization, and GPU
   teardown detachment (`B6..B7`).
3. **Exact-oracle rows (`E1..E4`)**: Exact SHA-256 match on all `6` frozen
   unattributed records (`E1`), `100/100` zero-diff parity on the frozen
   `rnic_records_v3` corpus (`E2`), exact field-by-field native-to-Python
   round-trip across `8` valid second-device / attributed fixtures (`E3`), and
   exact `BACK-46` `host_bounce` vs `gpu_direct` granted/ungranted projection
   fields (`E4`).
4. **Prospective malformed-block rejection parity (`M01..M30`)**: `30` distinct
   canonical JSON mutations targeting every new attribution, peer-grant, and
   `dma.gpu_devices` validation rule, scored on exact native-and-Python
   rejection (`A_native(M) == 0` and `A_python(M) == 0`).

## Reproduction Command

```bash
python3 examples/rnic_effective_hardware_second_device_v1/run_study.py \
  --output-dir "${SIMLLM_DATA_ROOT:?set SIMLLM_DATA_ROOT}/back50_runs/run1"
```
