# Registered device resource reference v2 results (CORE-50)

Status: **PASS** (`CORE-50` closed).

## Chronology and frozen provenance

- Baseline `as_of_commit`: `0e68b7d3e809c545900e31d9928aa3654e8d6df9`
- Expectations-only freeze commit:
  `9021f04effd81d44cdb47caa5f7a131f14221f66` (`expectations.json` SHA-256
  `81aa9266550c5f3c332eb873094d5beb8940781df56ef17a41a575d030fe5d9a`)
- Implementation and scored-run commit:
  `59b8ea457ae94162b8da87286a24c171fe658a63`
- Scored `run1` (`results.json` SHA-256
  `4faf57a1d0825650a28124c3d431d76c1ef7168d45217df6399827e177d077a5`):
  **PASS**.

## Evidence summary by class (never summed)

| Evidence class | Held | Evaluated | Verdict |
|---|---:|---:|---|
| Fatal structural and v1 compatibility guards (`G1..G4`) | 4 | 4 | HELD |
| Exact-oracle v2 round-trips, CORE-8 projection and 7-owner attribution rows (`E1..E3`) | 14 | 14 | HELD |
| Scored genuine-risk refusal families (`R_AXIS_AS_QUEUE` `4/4`, `R_REGISTRY_LOOKUP` `5/5`, `R_SCHEMA_BOUNDARY` `4/4`, `R_WIRE_FIELDS` `3/3`) | 16 | 16 | HELD |

## Closed union, CORE-8 projection and 7-owner attribution

1. **Closed vocabularies and strict v2 wire union (`G2`, `E1`, `3/3` exact rows):**
   `ResourceKind` remained closed at its 13 legacy members (`"registered-device"`
   did not enter `ResourceKind`), and `LatencyOwner` closed at the exact seven
   `LatencyAttribution` fields (`queue_ps`, `kv_ps`, `kernel_ps`, `dma_ps`,
   `collective_ps`, `nic_ps`, `control_ps`). `simllm-completion-event-v2`,
   `simllm-execution-result-v2`, and `simllm-request-bookkeeping-v2` round-tripped
   mixed legacy `ResourceRef` and heterogeneous A100
   (`daf9af4c6ea8b4f6b12955cdaef15e87106fd05834463040f196949a7ef77674`) plus
   GH200 (`d9dceb799b765a1041d9e134a5a2f2aff73c080c6bfc24677191d58802003818`)
   `RegisteredDeviceResourceRef` visits losslessly while `RegisteredDeviceRegistryView`
   validated registry SHA-256, device kind, and axis membership without parsing
   compute-owned demand or capacity fields (`G4`).
2. **End-to-end CORE-8 projection and latency attribution (`E2`, `E3`, `11/11` exact rows):**
   - Across the two-step (`prefill` + `decode`) registered-device pipeline (`E2`,
     `4/4`), `QueueVisit` projections over `hbm-bytes` (`kv_ps`),
     `copy-ce-bytes` (`dma_ps`), `sm-cycles` (`kernel_ps`),
     `nvlink-peer-bytes` (`collective_ps`), `hbm3-bytes` (`kv_ps`), and
     `sm90-cycles` (`kernel_ps`) passed `check_completion_event_projection` and
     `check_bookkeeping_projection`, round-tripped through
     `simllm-execution-result-v2` and `simllm-request-bookkeeping-v2`, and
     reduced through `CompletionReducer` to exact `TTFT = 3,400,000` ps and
     `TPOT = 1,950,000` ps at `0` ps conservation residual.
   - Across all seven `LatencyOwner` members (`E3`, `7/7`),
     `critical_path_attribution_for_visits` assigned `[0, 600,000]` ps wait to
     `queue_ps` and `1,100,000` ps service plus visibility to the exact named
     owner, conserving `1,700,000` ps on every row.
3. **Strict v1 byte preservation and refusal isolation (`G3`, `R_*`, `16/16` scored refusals):**
   - Canonical `simllm-completion-event-v1` (`257` bytes, SHA-256
     `ca230cdc5fae0a95a575aca42b26acae10b6597856255ad72b0c1ed5cb29d16d`),
     `simllm-execution-result-v1` (`389` bytes, SHA-256
     `fb1c09e88fb6501a87b34916e49dd0bae577ae14a75bc8773bc4097192d6c398`), and
     `simllm-request-bookkeeping-v1` bytes stayed unchanged.
   - Bare service-axis strings, base-unit strings, capacity-source strings, and
     axis-as-kind wire objects (`R_AXIS_AS_QUEUE` `4/4`), missing/unknown
     registries, mismatched device kinds, unregistered axes, and conflicting
     `(device_instance_id, resource_instance_id)` tuples in one run
     (`R_REGISTRY_LOOKUP` `5/5`), v1/v2 cross-version reads and writes including
     nested v1 events inside v2 execution results (`R_SCHEMA_BOUNDARY` `4/4`),
     and malformed `latency_owner`, blank instance IDs, or extra/missing wire
     members (`R_WIRE_FIELDS` `3/3`) were all rejected before publication.
