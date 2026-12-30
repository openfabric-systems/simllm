# Live device-model provenance v2 and step-result v3 results

Status: **PASS** (`CORE-45` closed).

## Chronology and frozen provenance

- Baseline `as_of_commit`: `3ace7def91c017908e579e90ab4aa48a535535ab`
- Expectations-only freeze commit: `8a50a9d96249290d006951685168e0339bfa097d`
  (`expectations.json` SHA-256
  `6b30a0cd479e48f04dd37e50f55bbb0a7212529129b6f9270b6d81b14853c86f`)
- Implementation and scored-run commit:
  `bf41c8181813dbba7d5d29a5b997b76185912a1d` (isolating `run_provenance_ref` on
  `ProvenanceStepResult(StepResult)` after initial implementation
  `1768efe24bdc5717df3273b2b9ace8af19268f3b` so base `StepResult` preserves its
  five frozen dataclass fields under `dataclasses.asdict` and `value_snapshot`)
- Scored result (`results.json` SHA-256
  `8ff85ee095b29178b49045a304d9f7c3b2443779c7cb56fa66f9811ef619cad1`)

## Evidence summary by class

| Evidence class | Held | Evaluated | Verdict |
|---|---:|---:|---|
| Fatal structural and compatibility guards | 8 | 8 | HELD |
| Exact-oracle live publication and transaction rows | 5 | 5 | HELD |
| Exact-oracle byte-compatibility locks | 4 | 4 | HELD |
| Prospective genuine-risk refusal matrix (`R01..R12`) | 12 | 12 | HELD |

## Live publication, heterogeneous tuples and framed transactions

1. **Homogeneous 2-rank prefill and decode live sink (`E1`):**
   `DeviceRuntimeStepSink` validated the unbound `simllm-execution-graph-v1`
   record, `DeviceDispatchContext`, `ResolvedOperationServiceBindingSet`,
   `ResolvedDeviceBindingClosure`, and both selected `DeviceModel` and
   operating-envelope records inside `ObjectStore` before executing the step or
   reducing TTFT (`2,500,000` ps) and TPOT (`Fraction(2,500,000, 1)` ps). Both
   canonical newline-terminated `simllm-run-provenance-v2` records
   (`5398eb598812809f4e256a0540d2b5703a445c4afbf2195806c058b2c7e7a053` and
   `f346ccbeb4081ddaec4a4d80e92e20e143dde7e91d877218d9e04bc337462b57`) were
   persisted and digest-verified on disk before the publication callback fired.
2. **Heterogeneous multi-device tuple preservation and grouping (`E2`, `E3`):**
   `gpu-node0-0` selected `a100-silicon-v1` (`validated`, `target-silicon`,
   envelope `498b12bb12be97b6a6d0d3ba914b01eb926f476db5cbf02399fa12b5cd0be719`)
   while `gpu-node0-1` selected `a100-arch-candidate-v1` (`candidate`,
   `architecture-derived`, envelope
   `e70ecec66a6743443cba619cfcc1e5e986295e0b0686d3150430344e81521453`). The
   emitted v2 provenance record
   (`5c01390fd42e320280a14d5685134c4454fe76f721d3b7bf0ce1c4df718cd451`) retained
   both entries in canonical `device_instance_id` order without promoting the
   candidate device. `group_compatible_provenance_v2` partitioned mixed
   homogeneous and heterogeneous runs into two exact compatibility groups while
   `assert_compatible_provenance_v2` rejected ungrouped cross-envelope
   aggregation (`R11`).
3. **Out-of-process framed transaction (`E4`) and v2/v3 metric identity (`E5`):**
   `encode_provenance_step_transaction` emitted the canonical
   `simllm-run-provenance-v2` frame ahead of the terminal
   `simllm-step-result-v3` frame; `decode_provenance_step_transaction` verified
   the provenance SHA-256 (including terminal LF) before publishing either
   object, and every metric, rational TPOT and conserved attribution field
   matched the v2 representation field for field.
4. **Compatibility locks (`C1..C4`):** the 515-byte `simllm-run-provenance-v1`
   reference stamp retained SHA-256
   `9eea24bf89de06325ee492cba345a22c0245c3a806bdd14da0fdbbd77871978d`, the
   default absent-provenance `DeviceRuntimeStepSink` continued to emit strict
   `simllm-step-result-v2`, `BypassArtifacts` remained byte-identical, and both
   strict legacy readers rejected v2/v3 payloads (`R12`).

## Prospective refusal matrix (`12/12` held)

| ID | Fault injected | Observed exception | Verdict |
|---|---|---|---|
| `R01` | Non-graph `source_schema` on v2 provenance | `ValueError` | HELD |
| `R02` | `source_sha256 != instance_graph_sha256` | `ValueError` | HELD |
| `R03` | `architecture-derived` marked `validated` | `ValueError` | HELD |
| `R04` | Unsorted or duplicate `device_instance_id` | `ValueError` | HELD |
| `R05` | Incomplete device selection for graph rank (0 callbacks) | `ValueError` | HELD |
| `R06` | Missing `ResolvedDeviceBindingClosure` in store (0 callbacks) | `ValueError` | HELD |
| `R07` | Spliced binding record in closure (0 callbacks) | `ValueError` | HELD |
| `R08` | Unreachable `DeviceModel` or envelope in store (0 callbacks) | `ValueError` | HELD |
| `R09` | No-newline-hashed `run_provenance_ref` on v3 step result | `ValueError` | HELD |
| `R10` | Tampered provenance frame in out-of-process transaction | `ValueError` | HELD |
| `R11` | Ungrouped cross-envelope provenance aggregation | `ValueError` | HELD |
| `R12` | Strict v1/v2 readers fed v2 provenance and v3 step result | `ValueError` | HELD |
