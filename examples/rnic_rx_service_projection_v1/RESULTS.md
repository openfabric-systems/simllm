# Results: Declared Receive Service Framework Projection (`BACK-76`)

## Verdict and Provenance

- **Verdict:** `PASS` (`void = false`, `calibration_claim = false`)
- **Closed task:** `BACK-76`
- **Pre-registration freeze commit:** `1648e456e01eefcecadc9c509c376f42aa454613`
  ([expectations.json](expectations.json) SHA-256
  `2b3a1559a0c5b50dabca29df3693a2410ded84dd60abbbdbe7a9165aa1abf7d9`;
  [expectations.md](expectations.md) SHA-256
  `d03366e4a61b213ccd28666e0143b8b31dd79c492c7a43b927d38ad3d336e8c1`,
  both zero-diff post-freeze)
- **Evaluated implementation commit:** `2c0d66cfd722371432c910e1b22f925c1e9e39e4`
- **Published artifact:** [results.json](results.json) (LF SHA-256
  `450e23113d434da223d3db749e7a73392722079420ddf630431d6f1c08bf04f1`;
  native `observations.json` SHA-256
  `4833ce3cfcefd9982fc32d47cd1255dbfed255179d20096972c945f6999f1d42`)
- **Rubric summary:** `fatal_guards_held = 6/6`, `exact_oracles_passed = 5/5`,
  `prospective_behavioral_passed = 4/4`, `refusal_controls_passed = 8/8`
- **Native `-Werror` CTest:** `17/17` passed in Release and `17/17` passed in Debug

## Chronology Disclosure

Five external runs were executed under an out-of-tree output directory without
modifying the frozen `expectations.json` or `expectations.md`:

1. `run1` failed during C++ compilation of `rx_service_projection_probe.cpp`
   (`WqeOpcode::RdmaWrite` vs single-SQ `WqeOpcode::Send`), fixed in `29e17793`.
2. `run2` compiled cleanly in Release and Debug (`17/17` CTests passing) and
   stopped in `run_study.py` when invoking `--write-study-csv` instead of
   `--study-csv` stdout capture on `simllm_rnic_host_memory_test`, fixed in
   `9fa0226e`.
3. `run3` stopped on `KeyError: 'configs'` when reading
   `simllm_rnic_session_record_test --study-json` (`hash_rows` and
   `valid_fixtures`), fixed in `41aa8cc1`.
4. `run4` stopped on `check_observations()` positional vs keyword
   `bypass_binary_hashes` argument in `run_study.py`; direct testing of the
   compiled probe also caught that `current_responder_service_bytes` needed to
   gate on `RnicRxServiceMode::SerializedPacketBeats` so `Fluid` control cells do
   not count fluid occupancy decay as beat debits, fixed in `2c0d66cf`.
5. `run5` executed cleanly end-to-end from scratch and produced `VERDICT: PASS`
   across every pre-registered gate, oracle, sweep, and refusal control.

## Summary of Scored Evidence

### Fatal Guards (`G1` to `G6`: `6/6`)

- **`G1` & `G2`:** Pre-registration hashes and commit ancestry verified on a
  clean worktree with out-of-tree build and output roots; standalone Release and
  Debug `-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON` builds and all `17/17` native
  CTests passed.
- **`G3`:** Zero diff across all nine byte-locked RNIC headers, sources, and
  probes; byte-identical regeneration of `rnic_hostmem_v1`,
  `rnic_submission_v1`, and `rnic_gpu_endpoint_v1` CSVs; preserved
  `rnic_session_records_v1` SHA-256 digests; and `100%` pass on `rnic_live_v1`
  Tier B and Tier C acceptance checks.
- **`G4`:** Exact 1-to-1 C++ (`session_record.cpp`) and Python
  (`simllm/backends/rnic_records.py`) canonical JSON acceptance, rejection, and
  SHA-256 digest parity across `v1` and `v3` effective-hardware schemas.
- **`G5` & `G6`:** Sole retained native authority (`SimllmNativeRnicSession`,
  `RnicAuthorityMode.STRUCTURAL`, `legacy_ledger_constructed == 0`,
  `random_draws == 0`), verified `check_completion_event_projection` on every
  step, full requester and responder quiescence, and strict causal separation
  `0 < rx_service_drain_span_ps < last_service_debit_ps < terminal_at_ps < completed_at_ps <= step_latency_ps < step_completed_at_ps`
  across every active WQE and step.

### Exact Oracles (`E1` to `E5`: `5/5`)

- **`E1` (Absent-selection byte-identity):** Both disabled-receive and `Fluid`
  receive configurations omit `network.receive_service`, produce identical
  canonical SHA-256 digest
  `ac1891fff47ddc117195c5ea34e4b52a3ee8fdaedd61c6422fd85c5ce6c62de2`, and yield
  identical packet traces, WQE timelines, `StepResult`, `TTFT`, and `TPOT`
  (`max_metric_delta_ps == 0`) across `200` and `400 Gb/s` and
  `D in {0, 1000} ps`.
- **`E2` (7-point effective-hardware hash sensitivity):** Varying `beat_bytes`,
  `period_ps`, `phase_ps`, `token_capacity_bytes`, `drain_bps`, and
  `ingress_bytes` individually around the baseline `SerializedPacketBeats`
  record yields `7` pairwise-distinct SHA-256 digests (`8` with the `Fluid`
  control) identically in C++ and Python.
- **`E3` (Single `85 B` wire packet `2 x 3` closed-form oracle):** Exact match on
  every timestamp and request metric:

| Width (B) | Drain rate (Gb/s) | Beats | `first_rx` (ps) | `rx_drain_span` (ps) | `last_debit` (ps) | `terminal` (ps) | `completed` / `TTFT` / `TPOT` (ps) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 40.0 | 2 | 6200 | 16300 | 22500 | 24300 | 25300 |
| 64 | 96.6 | 2 | 6200 | 11300 | 17500 | 19300 | 20300 |
| 64 | 160.0 | 2 | 6200 | 6300 | 12500 | 14300 | 15300 |
| 128 | 40.0 | 1 | 6200 | 16300 | 22500 | 24300 | 25300 |
| 128 | 96.6 | 1 | 6200 | 6300 | 12500 | 14300 | 15300 |
| 128 | 160.0 | 1 | 6200 | 1300 | 7500 | 9300 | 10300 |

- **`E4` (Token-capacity binding separation):** On a `4032 B` payload (`4096 B`
  wire packet, `32` beats at `W = 128 B`, `R = 160 Gb/s`), reducing
  `token_capacity_bytes` from `4224 B` to `128 B` shifts `last_service_debit_ps`
  from `367500` to `482500 ps` and shifts request `TTFT` and `TPOT` from
  `370300` to `485300 ps` (`+115000 ps`, exact `23` clocks at `5000 ps`).
- **`E5` (2-WQE FIFO decomposition and head-of-line receive queuing):** Across
  two back-to-back `16`-packet WQEs (`payload = 336 B`, `mtu = 21 B`), WQE 1
  arrives at `first_rx = 60600 ps` while WQE 0 is still draining (`82500 ps` at
  `W = 128`, `162500 ps` at `W = 64`), delaying WQE 1's first beat to `87500 ps`
  (`W = 128`, `completed = 165300 ps`) and `167500 ps` (`W = 64`,
  `completed = 325300 ps`) while preserving exact 4-term additive decomposition
  on every WQE.

### Prospective Behavioral Sweeps (`B1` to `B4`: `4/4`)

- **`B1` (`2 x 3` width by rate `16`-packet request sweep):**

| Width (B) | `40.0 Gb/s` `TTFT` and `TPOT` (ps) | `96.6 Gb/s` `TTFT` and `TPOT` (ps) | `160.0 Gb/s` `TTFT` and `TPOT` (ps) |
|---:|---:|---:|---:|
| 64 (`32` beats) | 280300 | 170300 | 165300 |
| 128 (`16` beats) | 280300 | 120300 | 85300 |

  At `40 Gb/s` (below the `68 Gb/s` `W = 64` geometric ceiling), both widths are
  token-rate bound and produce identical `280300 ps` `TTFT` and `TPOT`; at
  `96.6` and `160 Gb/s`, widening from `64` to `128 B` raises the geometric
  ceiling from `68` to `136 Gb/s` and lowers `TTFT` and `TPOT` by `50000` and
  `80000 ps`.
- **`B2` (`2 x 2` period by width `16`-packet sweep):** Doubling `period_ps`
  from `5000` to `10000 ps` at `160 Gb/s` shifts `(W=64, W=128)` `TTFT` and
  `TPOT` from `(165300, 85300) ps` to `(325300, 165300) ps`, with exact
  iso-ceiling equivalence (`165300 ps`) between `(T=10000, W=128)` and
  `(T=5000, W=64)`.
- **`B3` (Sub-period phase alignment sweep):** Sweeping
  `phase_ps in {1250, 2500, 3750, 0} ps` at `period_ps = 5000 ps` shifts request
  `TTFT` and `TPOT` in exact `1250 ps` steps (`9050, 10300, 11550, 12800 ps`).
- **`B4` (4-step 2-request mixed prefill and decode session):** With per-step
  compute `[20000, 23000, 8000, 8000] ps` and 2-WQE FIFO `16`-packet transfers,
  `req-a` `(TTFT, TPOT)` advances from `(134400, 127400) ps` (`Fluid`) to
  `(185300, 178300) ps` (`W = 128, 160 Gb/s`) to `(345300, 338300) ps`
  (`W = 64, 160 Gb/s`), and `req-b` advances from `(137400, 122400) ps` to
  `(188300, 173300) ps` to `(348300, 333300) ps`.

### Refusal Controls (`R1` to `R8`: `8/8`)

All eight fail-closed refusal controls passed across C++ and Python: unsupported
`ready_semantics` (`R1`), `"fluid"` mode or disabled network carrying
`receive_service` (`R2`), invalid geometry and 64-bit credit overflow (`R3`),
native `RnicDevice` ABI-v1 or unpacketized receive service (`R4`), tampered
observations conflating component drain with transport delivery or carrying
mismatched SHA-256 digests (`R5`), non-native authority or unquiesced responder
state (`R6`), mismatched `ComposedRnicSession` WQE submissions aborting with `0`
committed transactions (`R7`), and malformed canonical JSON fields or unsorted
C++ object keys (`R8`).

## Scope and Non-Claims

Declared receive service geometry (`SerializedPacketBeats` under
`ready_semantics = "continuously_ready"`) is an explicit structural contract,
not a hardware silicon calibration claim (`calibration_claim = false`), and does
not replace the measured ConnectX-5 fluid ingress baseline (`BACK-54` and
`BACK-60`) or CX-7 hardware capture (`BACK-13` to `BACK-15`).
