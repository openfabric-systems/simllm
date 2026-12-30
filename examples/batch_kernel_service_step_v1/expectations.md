# Pre-Registered Expectations: `batch_kernel_service_step_v1` (`COMP-25`)

## Scope and Chronology

This document freezes the pre-implementation expectations for **`COMP-25`**:
connecting the device-model-owned declarative `ImplementationSelector`,
`OperationServiceResolver`, and complete-tuple `BatchKernelService` to the live
`CoarseDeviceRuntime` and `DeviceRuntimeStepSink` production step path, while
letting `CORE-45` consume the resolved binding closure digest into
`RunProvenanceV2` and `StepResult` v3 and preserving the explicit scalar and
legacy off paths byte-for-byte.

All expectations in `expectations.json` and this file are authored and
committed before any `COMP-25` implementation commit or scored study execution
exists. Prior to committing implementation code or running `run1`, a pure
expectations-only amendment over base freeze
`d822f8b2fd49bbadd2a650eab437f29f12afa510` aligned the synthetic `sm-cycles`
counts (`900`, `1,050`, `3,000`, `4,800`, `3,000`, `14,250` cycles at
`1.5 GHz = 3 / 2000` cycles per picosecond) with the unchanged picosecond TTFT
and TPOT targets below, removing a `10^3` nanosecond-versus-picosecond unit
slip in the authored model digest. Every mechanism cell in this study carries
evidence class `DECLARED_SYNTHETIC`; distinct evidence classes are never pooled
or summed.

## Frozen Content-Addressed Digests (`E1`)

Anchored at `1f39cf165d587ca914c0a0b297ae0e347444afdb` with `ModelDims`
(`num_layers=2`, `hidden_size=64`, `intermediate_size=128`, `num_heads=4`,
`num_kv_heads=4`, `head_size=16`, `vocab_size=256`, `dtype_bytes=2`) and
`sm_clock_hz = 1,500,000,000` (`1.5 GHz`, i.e. `3 / 2000` cycles per
picosecond) alongside `hbm-bytes` wall rate `4` bytes per picosecond,
`resident-ctas` capacity `100`, and `copy-slot` exclusive capacity `2`:

- `dispatch_signature_sha256`: `d562037770109bb4a8bcc4b120b447314fa5953c53b9e5a9bf3fc7fff6ba6a6f`
- `implementation_selector_sha256`: `128992d07e8b381f4224c0b08fc4c0b6d3f6e0ef9f29967c5493b59ed682dfc5`
- `operating_envelope_sha256`: `f7129a66dd5925350a81e292cfb6ee3e74c928a608c3fb30a06e7282cbb516e7`
- `resource_registry_sha256`: `428436e1b9071840e72149c9b1314fe5419cec28bf7289b2307a874b6b59f833`
- `device_model_sha256`: `15284e68e8057acee0b706c7b412bc8b86936c58240a60c7d488bc458af2fd42`
- `prefill_64_tp1_graph_sha256`: `8cbc4087a0c43c753425364ea2cbe3b09f9ad20dad5a2583f816f54a2a3fe32c`
- `prefill_64_tp1_dispatch_context_sha256`: `2771c48748eab2164250c939a8c5f49fa8b703ec0a95bb31298b3eb06d321ba8`
- `prefill_64_tp1_operation_binding_set_sha256`: `d05bc798970a5daf74ab15242ec208d60dab54e56af5ffb1c01882409f8159e1`
- `prefill_64_tp1_binding_closure_sha256`: `a2a09233fe67106124f25a0d30ef6c08fd6a1685f1c19660dd3d142e32b4c65d`
- `prefill_64_tp1_run_provenance_v2_sha256`: `01e7d7a4ea8d4429eba2e186c32839369e5126743e000f71b8e8a34b3ae821f2`

## Single-Request No-Contention Prefill and Decode Fixture (`E2`)

Across `TP in {1, 2}` (`nvlink_rate_bps = 4,096,000,000,000`) and prefill
lengths `{32, 64, 128}` followed by three 1-token decode steps:

| Cell | Scalar TTFT (`ps`) | Batch TTFT (`ps`) | Signed TTFT Delta (`ps`) | Scalar TPOT (`ps`) | Batch TPOT (`ps`) | Signed TPOT Delta (`ps`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tp1-p32` | `5,000,000` | `4,000,000` | `-1,000,000` | `3,000,000` | `3,700,000` | `+700,000` |
| `tp1-p64` | `8,000,000` | `10,400,000` | `+2,400,000` | `3,000,000` | `3,700,000` | `+700,000` |
| `tp1-p128` | `14,000,000` | `19,000,000` | `+5,000,000` | `3,000,000` | `3,700,000` | `+700,000` |
| `tp2-p32` | `5,032,000` | `4,032,000` | `-1,000,000` | `3,001,000` | `3,701,000` | `+700,000` |
| `tp2-p64` | `8,064,000` | `10,464,000` | `+2,400,000` | `3,001,000` | `3,701,000` | `+700,000` |
| `tp2-p128` | `14,128,000` | `19,128,000` | `+5,000,000` | `3,001,000` | `3,701,000` | `+700,000` |

In every cell, the critical-path device-service delta equals the `StepResult`
latency delta and signed TTFT delta to `0 ps`, and the 3-step decode TPOT delta
equals the per-step selected service delta to `0 ps`.

## Fatal Guards, Oracles, Behavioral Laws, and Refusals

- **Fatal guards (`G1`..`G6`)**:
  - **G1**: Freeze commit ancestry, LF-normalized `expectations.json` digest match, and clean tracked worktree.
  - **G2**: Scalar and legacy `SmSchedulerModel` off-path byte identity across service calls, cursors, visits, reports, timestamps, TTFT, TPOT, and serialized `StepResult` JSON bytes.
  - **G3**: Declarative-only `ImplementationSelector`, total immutable `ResolvedOperationServiceBindingSet` in graph tuple order, and `CORE-45` `RunProvenanceV2` / `StepResult` v3 closure agreement.
  - **G4**: Pure `BatchKernelService.dispatch_batch` execution (`work-finish` only, empty input and output `resident_states`, and exact `DeviceAccounting` throughput and reservation conservation).
  - **G5**: Signed 128-bit domain enforcement and exact rational progression with one ceiling per externally visible epoch boundary.
  - **G6**: Strict `DECLARED_SYNTHETIC` evidence-class isolation.
- **Exact oracles (`E1`..`E6`)**:
  - **E1**: Exact match on all 10 pre-registered SHA-256 digests.
  - **E2**: Exact `0 ps` residual on all 6 `(TP, prefill_tokens)` prefill TTFT deltas and 3-step decode TPOT deltas.
  - **E3**: Same-axis `sm-cycles` contention (`4,000,000 ps` makespan, finishing at `4,001,000 ps` from `common_start_ps = 1,000 ps`) vs orthogonal `sm-cycles` + `hbm-bytes` overlap (`2,000,000 ps` makespan, finishing at `2,001,000 ps`).
  - **E4**: 100-CTA residency gating with tuple-order backfill `(64, 64, 32)` CTAs, yielding `completed_at = (2,000,000, 5,000,000, 1,000,000) ps`, `req_B` `queue_ps = 2,000,000 ps` and `kernel_ps = 3,000,000 ps`, and `held_reservation_ps = (6,000,000, 0, 352,000,000, 0)`.
  - **E5**: Work-conserving mid-epoch rational rate acceleration on a `3` unit per picosecond axis: demands `(1, 5)` finish at `(1, 2) ps` and demands `(1, 4)` finish at `(1, 2) ps`.
  - **E6**: Same-time zero-duration two-epoch fixed-point drain at `common_start_ps = 500 ps`, releasing `max(80, 100) = 100` CTAs immediately so a trailing `50`-CTA `1,500,000 ps` request admits at `500 ps` and finishes at `1,500,500 ps`.
- **Behavioral laws (`B1`..`B6`)**:
  - **B1**: Monotonic `sm_clock_hz` scaling and compute-to-HBM crossover (`20,800,000 > 10,400,000 > 6,000,000 ps` across `{750 MHz, 1.5 GHz, 3.0 GHz}`).
  - **B2**: Linear width contention scaling `2,000,000 * w ps` for `w in {1, 2, 3, 4}` vs flat `2,000,000 ps` scalar off path.
  - **B3**: Mixed-makespan sandwich `max(isolated) <= T_simultaneous <= sum(isolated)` across 2-task and 3-task mixes.
  - **B4**: Deterministic tuple-order admission shifts across `(A, B, C)`, `(A, C, B)`, and `(B, A, C)` permutations.
  - **B5**: Positive `fixed_floor_ps = 250,000 ps` per epoch prevents zero-demand bypass and delays a trailing residency-gated request by `+500,000 ps`.
  - **B6**: Switching `CoarseDeviceRuntime` from `IdentityArbitrationPolicy` to `StrictPriorityArbitrationPolicy` flips `(TTFT_lo, TTFT_hi)` from `(2,000,000, 5,000,000) ps` to `(5,000,000, 3,000,000) ps`.
- **Refusal controls (`R1`..`R8`)**:
  - **R1**: Non-declarative selector field or untrusted expression string rejected.
  - **R2**: Unmatched, ambiguous, or missing-entry operation rejected by `OperationServiceResolver.resolve`.
  - **R3**: `release_mode='external-frontier'` rejected in `BatchKernelService.dispatch_batch`.
  - **R4**: Nonempty `snapshot.resident_states` rejected in v1 `BatchKernelService.dispatch_batch`.
  - **R5**: Over-capacity lifetime residency or exclusive demand rejected at preflight.
  - **R6**: Unmapped `DEVICE_CYCLE` `clock_domain_id` or signed 128-bit overflow rejected.
  - **R7**: Corrupted `BatchKernelServiceResult` rejected before adoption with zero mutation to live `CoarseDeviceRuntime` state.
  - **R8**: Candidate `DeviceModel` rejected by default without `allow_candidate_models=True`, and spliced `operation_service_binding_set_sha256` rejected by `bind_live_device_model_provenance`.
