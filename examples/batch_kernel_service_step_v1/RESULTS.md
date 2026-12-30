# Results: `batch_kernel_service_step_v1` (`COMP-25`)

## Verdict and Summary

- **Verdict**: `PASS`
- **Task closed**: `COMP-25`
- **Evidence class**: `DECLARED_SYNTHETIC` (`mixing_forbidden: true`)
- **Fatal guards**: `6/6`
- **Exact analytical oracles**: `6/6` (`0 ps` residual)
- **Prospective behavioral laws**: `6/6`
- **Refusal controls**: `8/8`

`COMP-25` connects the compact-device declarative `ImplementationSelector`
(`simllm-implementation-selector-v1`), `OperationServiceResolver`, and
complete-tuple mechanistic `BatchKernelService` to `CoarseDeviceRuntime` and
`DeviceRuntimeStepSink`, while feeding the content-addressed
`ResolvedOperationServiceBindingSet` and `ResolvedDeviceBindingClosure` digests
directly into `CORE-45`'s `RunProvenanceV2` and `StepResult` v3 publication and
preserving the scalar and legacy `SmSchedulerModel` off paths byte-for-byte.

## Chronology and Run Ledger

1. **Base freeze (`d822f8b2fd49bbadd2a650eab437f29f12afa510`)** and
   **pre-implementation unit-alignment amendment
   (`4a17fd840f72c5279262757ce9c188f61a364fe5`)**: both committed before any
   `COMP-25` implementation commit or study run existed. The amendment aligned
   the synthetic `sm-cycles` counts (`900`, `1,050`, `3,000`, `4,800`, `3,000`,
   `14,250` cycles at `1.5 GHz`, i.e. `3` cycles per `2,000 ps`) to the
   unchanged pre-registered picosecond `TTFT` and `TPOT` expectations and
   recorded the `3.0 GHz` epoch-0 `hbm-bytes` crossover at `6,000,000 ps`
   (`expectations.json` LF SHA-256
   `da4f0278c078cabeafe7bc0ebc9f033e91f68faf88b7aa8a364d8f1831ba8d1b`).
2. **Pre-scoring harness aborts (preserved untouched in the external run directory)**:
   - `run1`: aborted before `results.json` at line 856 (`PipelineKind.FP32`
     attribute typo in the `G2` legacy `SmSchedulerModel` smoke check; fixed to
     `PipelineKind.ALU` in `466183cb`).
   - `run2`: aborted before `results.json` at line 854 (`SassWarpTrace` and
     `KernelLaunch` keyword signature mismatch in the `G2` legacy check; fixed
     in `01a1c23e`).
   - `run3`: aborted before `results.json` at line 890 (`FFMA` versus the seed
     profile's normalized ALU opcode table in `G2`; fixed to read
     `arch.pipeline(PipelineKind.ALU).opcodes[0]` in `291c00ea`).
3. **Scored execution (`run4` at `291c00eadea5efd2996cd8876b943aecd3992c37`)**:
   completed cleanly on the first scored run with `PASS` (`6/6` guards, `6/6`
   exact oracles, `6/6` behavioral laws, `8/8` refusals).

## Exact Digest Verification (`E1`, `G3`)

All ten pre-registered canonical SHA-256 digests matched byte-for-byte:

| Artifact | Canonical SHA-256 |
| --- | --- |
| `DispatchSignature` | `d562037770109bb4a8bcc4b120b447314fa5953c53b9e5a9bf3fc7fff6ba6a6f` |
| `ImplementationSelector` | `128992d07e8b381f4224c0b08fc4c0b6d3f6e0ef9f29967c5493b59ed682dfc5` |
| `OperatingEnvelope` | `f7129a66dd5925350a81e292cfb6ee3e74c928a608c3fb30a06e7282cbb516e7` |
| `DeviceResourceRegistry` | `428436e1b9071840e72149c9b1314fe5419cec28bf7289b2307a874b6b59f833` |
| `DeviceModel` | `15284e68e8057acee0b706c7b412bc8b86936c58240a60c7d488bc458af2fd42` |
| Unbound `64`-token `TP1` `ExecutionGraph` | `8cbc4087a0c43c753425364ea2cbe3b09f9ad20dad5a2583f816f54a2a3fe32c` |
| `DeviceDispatchContext` | `2771c48748eab2164250c939a8c5f49fa8b703ec0a95bb31298b3eb06d321ba8` |
| `ResolvedOperationServiceBindingSet` | `d05bc798970a5daf74ab15242ec208d60dab54e56af5ffb1c01882409f8159e1` |
| `ResolvedDeviceBindingClosure` | `a2a09233fe67106124f25a0d30ef6c08fd6a1685f1c19660dd3d142e32b4c65d` |
| `RunProvenanceV2` (`StepResult` v3 reference) | `01e7d7a4ea8d4429eba2e186c32839369e5126743e000f71b8e8a34b3ae821f2` |

## Single-Request Before-and-After TTFT and TPOT (`E2`, `G2`)

| Cell | Scalar TTFT (`ps`) | Batch TTFT (`ps`) | Signed TTFT Delta (`ps`) | Prefill Step Delta (`ps`) | Scalar TPOT (`ps`) | Batch TPOT (`ps`) | Signed TPOT Delta (`ps`) | Residual (`ps`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tp1-p32` | `5,000,000` | `4,000,000` | `-1,000,000` | `-1,000,000` | `3,000,000` | `3,700,000` | `+700,000` | `0` |
| `tp1-p64` | `8,000,000` | `10,400,000` | `+2,400,000` | `+2,400,000` | `3,000,000` | `3,700,000` | `+700,000` | `0` |
| `tp1-p128` | `14,000,000` | `19,000,000` | `+5,000,000` | `+5,000,000` | `3,000,000` | `3,700,000` | `+700,000` | `0` |
| `tp2-p32` | `5,032,000` | `4,032,000` | `-1,000,000` | `-1,000,000` | `3,001,000` | `3,701,000` | `+700,000` | `0` |
| `tp2-p64` | `8,064,000` | `10,464,000` | `+2,400,000` | `+2,400,000` | `3,001,000` | `3,701,000` | `+700,000` | `0` |
| `tp2-p128` | `14,128,000` | `19,128,000` | `+5,000,000` | `+5,000,000` | `3,001,000` | `3,701,000` | `+700,000` | `0` |

## Co-Runnable Service Mechanics, Behavioral Sweeps, and Refusals (`E3`..`E6`, `B1`..`B6`, `R1`..`R8`)

- **E3 (Same-axis sharing vs orthogonal overlap)**: from `common_start_ps = 1,000 ps`, two co-runnable `2,000,000 ps` `sm-cycles` tasks finish at `4,001,000 ps` (`4,000,000 ps` makespan), while pairing `sm-cycles` with orthogonal `hbm-bytes` finishes at `2,001,000 ps` (`2,000,000 ps` makespan).
- **E4 (Residency gating, backfill, and `held_reservation_ps`)**: submitting `(64, 64, 32)` CTAs against `100`-CTA capacity admits `req_A` and backfills `req_C` at `0 ps`, holds `req_B` until `2,000,000 ps` (`completed_at = 5,000,000 ps`, `queue_ps = 2,000,000 ps`, `kernel_ps = 3,000,000 ps`), and conserves `held_reservation_ps = (6,000,000, 0, 352,000,000, 0)`.
- **E5 (Work-conserving rational acceleration)**: on a `3` unit per picosecond axis, demands `(1, 5)` and `(1, 4)` both finish at `work_finished_at = (1, 2) ps` (`2/3` and `2` ps exact; `2/3` and `5/3` ps exact) with zero capacity lost to intermediate rounding.
- **E6 & B5 (Same-time zero-duration drain vs positive floor)**: two zero-demand zero-floor epochs reserving `max(80, 100) = 100` CTAs drain and release at `500 ps` so a trailing `50`-CTA request starts at `500 ps` (`1,500,500 ps` finish), whereas `fixed_floor_ps = 250,000 ps` per epoch holds residency to `500,500 ps` and finishes the trailing request at `2,000,500 ps` (`+500,000 ps`).
- **B1..B4 & B6**: `sm_clock_hz` scaling produced `[20,800,000, 10,400,000, 6,000,000] ps`; width scaling `w in {1..4}` produced `[2,000,000, 4,000,000, 6,000,000, 8,000,000] ps` vs `[2,000,000, 2,000,000, 2,000,000, 2,000,000] ps` scalar; all 2-task and 3-task mixes stayed inside `[max(isolated), sum(isolated)]`; tuple permutations deterministically shifted `t = 0` grants; and switching `CoarseDeviceRuntime` from `IdentityArbitrationPolicy` to `StrictPriorityArbitrationPolicy` flipped `(TTFT_lo, TTFT_hi)` from `(2,000,000, 5,000,000) ps` to `(5,000,000, 3,000,000) ps`.
- **R1..R8**: all eight refusal controls rejected invalid selectors, unmatched or missing entries, `external-frontier` batch requests, nonempty v1 `resident_states`, over-capacity lifetime maxima, missing clock domains and signed-128 overflow, corrupted `BatchKernelServiceResult` adoption (leaving runtime state untouched), unopted `candidate` models, and spliced provenance closures.

## Remaining Residuals

- `COMP-6`: observed physical implementation bindings and captured shapes from target runs.
- `CORE-12`: incremental `IncrementalDeviceService` transactions for later-arrival admission into an active device engine and `external-frontier` collective rank leases (`CORE-26`).
