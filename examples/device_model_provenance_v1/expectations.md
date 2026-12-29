# Live device-model provenance v2 and step-result v3 expectations

Status: expectations only. This freeze predates the `simllm-run-provenance-v2`
and `simllm-step-result-v3` codecs, the live compact-device provenance binder on
`DeviceRuntimeStepSink`, the out-of-process framed provenance-and-result
transaction validator, the cross-envelope aggregator check, unit tests and
every scored run.

## Question

Can a live device-runtime sink run bind every selected compact `DeviceModel`
(model ID, model SHA-256, acceptance status, target basis and operating-envelope
SHA-256) plus the graph-total `simllm-resolved-device-binding-closure-v1` digest
to the canonical unbound `simllm-execution-graph-v1` identity and complete
`PrecisionConfig`, publish canonical newline-terminated
`simllm-run-provenance-v2` bytes and a verified `simllm-step-result-v3`
reference atomically before any callback or TTFT/TPOT publication, preserve
heterogeneous multi-device selections across aggregation, and leave strict v1
provenance, strict v2 step results and every absent-provenance compatibility
byte unchanged?

## Frozen wire contracts and byte conventions

1. **`simllm-run-provenance-v2`:**
   - Required top-level members: `schema` (`simllm-run-provenance-v2`),
     `source_schema` (`simllm-execution-graph-v1`), `source_sha256`,
     `precision` (`simllm-precision-config-v1`), `precision_sha256`,
     `instance_graph_sha256`, `resolved_device_binding_closure_sha256` and
     `device_models`.
   - `source_sha256` must equal `instance_graph_sha256`; two distinct source
     identities reject the record.
   - `device_models` is a non-empty array of strict objects, unique and sorted
     by `device_instance_id`. Each entry carries `device_instance_id`,
     `device_model_id`, `device_model_sha256`, `acceptance_status`
     (`candidate` or `validated`), `target_basis` (`target-silicon` or
     `architecture-derived`) and `operating_envelope_sha256`. Any entry pairing
     `architecture-derived` with `validated` is rejected.
   - Canonical byte serialization follows the core v1-family convention:
     compact sorted UTF-8 JSON (`separators=(",", ":")`, `ensure_ascii=True`,
     `allow_nan=False`) followed by exact one LF byte (`0x0a`), never the
     offline calibration writer's no-newline convention.
2. **`simllm-step-result-v3`:**
   - Preserves every `simllm-step-result-v2` field (`step_index`,
     `step_latency_ps`, `completed_at_ps`, `request_metrics` with exact
     rational `tpot_ps` and conserved `attribution`, and
     `additive_visit_totals`) identically, and adds exact one required
     `run_provenance_ref` object with `schema="simllm-run-provenance-v2"` and
     `sha256` equal to the lowercase hexadecimal SHA-256 of the complete
     serialized v2 provenance record including its terminal LF.
   - Empty, dangling or no-newline-hashed `run_provenance_ref` payloads are
     rejected.
   - Strict `run_provenance_from_json` remains v1-only, strict
     `step_result_from_json` remains v2-only, and any run with no live
     compact-device provenance continues to emit `simllm-step-result-v2`
     byte-for-byte.

## Live publication, heterogeneous tuples and framed transactions

- **L1 (Homogeneous live sink):** a 2-rank live step through
  `DeviceRuntimeStepSink` with a compact-device provenance binder verifies
  rank-to-device totality, `DeviceDispatchContext`,
  `ResolvedOperationServiceBindingSet`, optional
  `ResolvedCollectiveDeviceStageSet`, `ResolvedDeviceBindingClosure`, and both
  selected `DeviceModel` and operating-envelope records inside the
  content-addressed `ObjectStore` before publishing TTFT or TPOT. The canonical
  provenance record is persisted and digest-verified in the prepared outcome
  batch before any publication callback executes.
- **L2 (Heterogeneous live sink and cross-envelope aggregation):** `gpu-node0-0`
  selects a `validated` `target-silicon` model under envelope A while
  `gpu-node0-1` selects a `candidate` `architecture-derived` model under
  envelope B. Both entries survive in canonical `device_instance_id` order
  without promoting the candidate device. Explicit grouping partitions runs by
  compatible `(precision_sha256, device_models)` tuple, while ungrouped
  cross-envelope aggregation raises `ValueError`.
- **L3 (Out-of-process framed transaction):** the sender transmits the
  canonical `simllm-run-provenance-v2` frame before the terminal
  `simllm-step-result-v3` frame; the receiver recomputes the provenance SHA-256
  and publishes both objects only when the digest matches.
- **L4 (Absent-provenance compatibility lock):** running `DeviceRuntimeStepSink`
  with no compact-device provenance binder emits `simllm-step-result-v2` and
  reproduces the accepted `BypassArtifacts` and 515-byte
  `simllm-run-provenance-v1` stamp
  (`9eea24bf89de06325ee492cba345a22c0245c3a806bdd14da0fdbbd77871978d`)
  byte-for-byte.

## Prospective refusal matrix (`12` genuine-risk instances)

Each refusal cell is recorded from the raw call outcome before checking message
details or exact-oracle rows; if any refusal silently succeeds or fires a
publication callback, that cell fails:

| ID | Fault injected | Required outcome |
|---|---|---|
| `R01` | `source_schema` on v2 provenance is not `simllm-execution-graph-v1` | `ValueError` |
| `R02` | `source_sha256` disagrees with `instance_graph_sha256` | `ValueError` |
| `R03` | `architecture-derived` model stamped as `validated` | `ValueError` |
| `R04` | Duplicate or unsorted `device_instance_id` in `device_models` | `ValueError` |
| `R05` | Graph rank assigned to a device missing from model selection | `ValueError`, 0 callbacks |
| `R06` | Missing `ResolvedDeviceBindingClosure` digest or missing store object | `ValueError`, 0 callbacks |
| `R07` | Cross-graph or cross-model splice in resolved binding closure | `ValueError`, 0 callbacks |
| `R08` | Missing or corrupted `DeviceModel` or operating-envelope store object | `ValueError`, 0 callbacks |
| `R09` | Dangling or no-LF-hashed `run_provenance_ref` on `simllm-step-result-v3` | `ValueError` |
| `R10` | Out-of-process transaction missing or tampering with provenance frame | `ValueError`, 0 published objects |
| `R11` | Cross-envelope aggregation without explicit compatible-tuple grouping | `ValueError` |
| `R12` | Strict v1 provenance reader or strict v2 result reader given v2/v3 wire | `ValueError` on both |

## Decision rule

All `8` fatal guards (clean worktree, ancestor order, byte-identical preserved
`precision_surface_v1` files, unchanged 515-byte v1 provenance stamp, unchanged
absent-provenance v2 `StepResult` and `BypassArtifacts` bytes, zero premature
callbacks, zero candidate promotion, and zero metric/TPOT drift between v2 and
v3) must hold (`VOID` otherwise). Closure requires `5/5` live exact-oracle
publication checks, `4/4` compatibility locks and `12/12` prospective refusal
instances (`PASS`).
