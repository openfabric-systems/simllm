# Online stateful co-simulator session expectations (BRIDGE-2)

This expectations-only freeze precedes implementation and execution of the
`simllm-cosim-session-v1` online stateful co-simulator client, server, and
persistent HTSIM flow-session backend integration for `BRIDGE-2`. No hardware
calibration claim is made; all compute durations are declared model or
compact-device inputs paired with the native C++17 RNIC and packet-fabric
authority.

## Protocol and authority contract

1. **Framing**: `simllm-cosim-session-v1` uses 4-byte big-endian unsigned
   length-prefixed canonical UTF-8 JSON frames (sorted keys, compact `,` and
   `:` separators, no NaN or floating-point timestamps, maximum 1,048,576 bytes
   per frame).
2. **Handshake (`open` to `open_ack`)**: binds one persistent backend authority
   (`SimllmNativeRnicSession` over one `htsim_rnic --flow-session` child) for
   the entire multi-step session, reporting `session_id`,
   `backend_authority`, `effective_hardware_sha256`, `result_mode`
   (`compatibility-v2` or `compact-device-v3`), and initial `ledger_cursor = 0`.
3. **Contiguous step execution (`execute_step`)**: each step request carries a
   contiguous 1-based `sequence`, canonical `ExecutionGraph`, source
   `StepRecord`, `starting_cursor`, and boolean `await_step_quiescence`.
4. **Incremental event and bookkeeping publication (`step_events`)**: carries
   canonical `CompletionEvent` records and the exact incremental append batch of
   `BookkeepingEntry` facts (`starting_cursor + 1` through `ending_cursor`)
   covering object, stage, and completion facts checked against the runtime
   report via `check_bookkeeping_projection` and
   `check_completion_event_projection`.
5. **Provenance-before-terminal rule (`step_provenance` then `step_terminal`)**:
   when a compact device model is active, the server emits canonical single-LF
   `simllm-run-provenance-v2` in `step_provenance` immediately before
   `step_terminal`, which carries `simllm-step-result-v3` and its verified
   `run_provenance_ref`. Compatibility sessions emit no provenance frame and
   carry strict `simllm-step-result-v2`. Every `step_terminal` reports
   `ExecutionResult`, `starting_cursor`, `ending_cursor`, and physical
   quiescence (`quiescent`, `quiesced_at_ps`, `pending_native_sequences`)
   separately from logical framework `completed_at_ps`.
6. **Fail-closed validation**: sequence gaps, duplicate sequences, cursor
   disagreements, `ExecutionGraph` versus `StepRecord` identity mismatches,
   timestamp regressions, and provenance hash mismatches are rejected before
   advancing the committed cursor or publishing a `StepResult`.

## Pre-registered exact oracles and prospective relations

- **Exact ideal multi-step oracles (`rnic-nn`, 8 nodes, `tp_ranks = [0, 4]`,
  2 layers, 32 us declared compute per step, 3 steps per session)**:
  with `q(R) = 4160 * 8 * 10^12 / R` ps and
  `F(B, R) = (B / 4096 + 1) * q(R) + 2,000,000` ps, all 12 steps across
  `{200, 400}` Gbit/s and batch `{16, 32}` match `32,000,000 + 8 * F(B, R)` to
  **0 ps** (`50,662,400`, `51,993,600`, `49,331,200`, and `49,996,800` ps),
  reproduce per-step `HtsimStepSink(flow_session=...)` `StepResult` JSON byte
  for byte while spawning only **1** native child process across all 3 steps
  (48 contiguous native sequences `1..48`), halve wire serialization under rate
  doubling, and add `8 * q(R)` under batch doubling.
- **Physical multi-step retention (`rnic-cn`)**: all 12 live steps satisfy
  their additive physical floor `32,000,000 + 8 * (B * 8 * 10^12 / R + 4,000,000)`
  ps and exceed the matched ideal latency while keeping post-completion physical
  drain excluded from TTFT and TPOT.
- **Cross-step unquiesced background discrimination (`rnic-cn`, 2 nodes)**:
  when Step 0 completes logically (`await_step_quiescence = false`) while a
  1 MiB background transfer remains in flight on the retained session, Step 0
  publishes `quiesced_at_ps = null` (`quiescent = false`), and Step 1 released
  at Step 0's exact `completed_at_ps` observes strictly higher step latency and
  source send-queue high-water mark `>= 2` compared with `1` in a diagnostic
  fresh-session reset arm, before final session `quiesce` proves
  `session_quiesced_at_ps >= step1_completed_at_ps`.
- **Compact-device v3 transaction and off-path neutrality**: compact-device
  sessions pass atomic `decode_provenance_step_transaction` on every step and
  reconstruct the full `BookkeepingLedger` solely from incremental framed
  batches; disabled diagnostic (`HtsimStepSink`) and `BRIDGE-1` prepared
  (`HtsimPersistentStepSink`) modes preserve accepted bytes and timestamps.
