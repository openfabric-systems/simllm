# Registered device resource reference v2 expectations (CORE-50)

Frozen before modifying `simllm/core/execution.py`, `simllm/core/execution_io.py`,
`simllm/core/bookkeeping.py`, `simllm/core/bookkeeping_io.py`,
`simllm/core/authority.py`, `simllm/core/runtime.py`, or `simllm/core/__init__.py`,
before writing the study runner or tests, and before executing any run. Every
digest and attribution integer in `expectations.json` is derived from the frozen
`docs/modules/core.md:158-212` and `1701-1711` wire specification using
standard-library SHA-256 and integer arithmetic only.

## Frozen contract (`CORE-50`)

1. **Closed vocabularies (`ResourceKind` and `LatencyOwner`):**
   - `ResourceKind` stays closed at its exact 13 enum values (`host-launch-queue`
     through `control-queue`). `"registered-device"` is a v2 wire union
     discriminator, never a `ResourceKind` member.
   - `LatencyOwner` is a closed core-owned enum whose wire values are the exact
     seven `LatencyAttribution` fields: `queue_ps`, `kv_ps`, `kernel_ps`,
     `dma_ps`, `collective_ps`, `nic_ps`, and `control_ps`.
2. **Closed in-memory union (`ResourceReference = ResourceRef | RegisteredDeviceResourceRef`):**
   - `RegisteredDeviceResourceRef` carries exactly `registry_sha256`,
     `device_kind_id`, `device_instance_id`, `axis_id`, `resource_instance_id`,
     and `latency_owner`.
   - `CompletionEvent.resource` accepts `ResourceReference | None`; `QueueVisit.resource`
     accepts `ResourceReference`; bare axis IDs, base units, or capacity strings
     are rejected at construction and on wire decode.
   - Within one run (`ExecutionResult`, `RuntimeReport`, or `BookkeepingLedger`),
     each `(device_instance_id, resource_instance_id)` tuple uniquely identifies
     one concrete registered resource (`(registry_sha256, device_kind_id, axis_id, latency_owner)`).
3. **Core-side registry resolution without demand or capacity parsing:**
   - Core validates `registry_sha256`, `device_kind_id`, and `axis_id` against a
     supplied `RegisteredDeviceRegistryView` catalog (or canonical
     `simllm-device-resource-registry-v1` identity projection carrying only
     `registry_sha256`, `device_kind_id`, and `axis_ids`) without parsing
     compute-owned `rate`, `residency_capacity`, `exclusive_capacity`,
     `base_unit`, or `DeviceResourceVector` demand/capacity schemas.
4. **Strict v2 wire family and v1 preservation:**
   - `simllm-completion-event-v2`, `simllm-execution-result-v2` (containing only
     v2 completion events), and `simllm-request-bookkeeping-v2` emit and parse
     the v2 resource union:
     - legacy `ResourceRef`: `{"kind": <ResourceKind>, "resource_id": <string>}`
     - `RegisteredDeviceResourceRef`: `{"kind": "registered-device", "registry_sha256": ..., "device_kind_id": ..., "device_instance_id": ..., "axis_id": ..., "resource_instance_id": ..., "latency_owner": ...}` with no extra or missing member.
   - Unknown registries, mismatched device kinds, unregistered axes, conflicting
     `(device_instance_id, resource_instance_id)` tuples, and unknown latency
     owners are rejected before publishing any v2 projection.
   - Strict v1 readers and writers (`simllm-completion-event-v1`,
     `simllm-execution-result-v1`, `simllm-request-bookkeeping-v1`) reject
     `RegisteredDeviceResourceRef`, `"registered-device"`, and v2 schemas, and
     retain byte-identical canonical v1 outputs.

## Evidence classes (strictly separate, never summed)

### 1. Fatal structural and v1 compatibility guards (`G1..G4`, unscored; any failure voids the run)

- `G1`: clean provenance and external output directory outside the checkout.
- `G2`: `ResourceKind` (13 members) and `LatencyOwner` (7 members) remain closed.
- `G3`: strict v1 `CompletionEvent` (`257` bytes, SHA-256
  `ca230cdc5fae0a95a575aca42b26acae10b6597856255ad72b0c1ed5cb29d16d`),
  `ExecutionResult` (`389` bytes, SHA-256
  `fb1c09e88fb6501a87b34916e49dd0bae577ae14a75bc8773bc4097192d6c398`), and
  `BookkeepingLedger` canonical bytes remain unchanged.
- `G4`: `RegisteredDeviceRegistryView` validates A100
  (`daf9af4c6ea8b4f6b12955cdaef15e87106fd05834463040f196949a7ef77674`) and
  GH200 (`d9dceb799b765a1041d9e134a5a2f2aff73c080c6bfc24677191d58802003818`)
  without invoking compute demand or capacity parsers.

### 2. Exact-oracle v2 round-trip, CORE-8 projection and 7-owner attribution rows (`14` rows, unscored exact oracle)

- `E1` (`3` rows): deterministic v2 JSON round-trips for
  `simllm-completion-event-v2`, `simllm-execution-result-v2`, and
  `simllm-request-bookkeeping-v2` mixing legacy `ResourceRef` and heterogeneous
  A100 + GH200 `RegisteredDeviceResourceRef` events.
- `E2` (`4` rows): two-step (`prefill` + `decode`) execution pipeline carrying
  registered-device `QueueVisit`s (`kv_ps`, `dma_ps`, `kernel_ps`,
  `collective_ps`) through `check_completion_event_projection` (`CORE-8`),
  `check_bookkeeping_projection` (`CORE-8`), v2 JSON round-trip, and
  `CompletionReducer.reduce`, matching frozen `TTFT = 3,400,000` ps,
  `TPOT = 1,950,000` ps, and exact per-step `LatencyAttribution` at `0` ps
  residual.
- `E3` (`7` rows): critical-path visit attribution across all seven
  `LatencyOwner` values on a fixed `[0, 1,700,000]` ps segment (`600,000` ps
  wait, `900,000` ps service, `200,000` ps visibility), conserving `1,700,000`
  ps on every owner.

### 3. Scored genuine-risk refusal matrix (`16` instances across `4` families, evaluated before fatal checks)

- `R_AXIS_AS_QUEUE` (`4` instances): bare axis ID, base unit, capacity source
  string, and wire axis-as-kind discriminator rejected as queue resources.
- `R_REGISTRY_LOOKUP` (`5` instances): missing registry catalog, unknown
  `registry_sha256`, mismatched `device_kind_id`, unregistered `axis_id`, and
  conflicting `(device_instance_id, resource_instance_id)` rebinding within one
  run rejected with `ValueError`.
- `R_SCHEMA_BOUNDARY` (`4` instances): v1 writers fed
  `RegisteredDeviceResourceRef`, v1 readers fed `"registered-device"`, v1
  readers fed v2 schemas, and v2 readers fed v1 top-level or nested v1 event
  schemas rejected with `ValueError`.
- `R_WIRE_FIELDS` (`3` instances): unknown `latency_owner`, blank device or
  resource instance IDs, and extra or missing members on `"registered-device"`
  wire objects rejected with `ValueError`.
