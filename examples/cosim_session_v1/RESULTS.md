# Online Stateful Co-Simulator Session (`cosim_session_v1`, `BRIDGE-2`)

## Verdict: PASS (6 of 6 Fatal Guards, 6 of 6 Prospective Relations, 8 of 8 Refusal Controls)

`BRIDGE-2` closes with a full `PASS`. The online stateful co-simulator protocol
(`simllm-cosim-session-v1`), client (`CosimSessionClient`), stream server
(`CosimSessionServer`), retained HTSIM backend (`HtsimCosimBackend`), adapter
step sink (`HtsimCosimStepSink`), and out-of-process stdio worker
(`python -m simllm.backends.cosim_htsim`) retain a single native
`htsim_rnic --flow-session` child across incoming `ExecutionGraph` frames and
scheduler steps, preserve `0 ps` analytical parity on ideal `rnic-nn` steps,
capture cross-step unquiesced queue contention on physical `rnic-cn` steps,
publish `simllm-run-provenance-v2` ahead of `simllm-step-result-v3` on
compact-device sessions, and fail closed before advancing sequence or
bookkeeping cursors on every malformed or inconsistent frame.

## Provenance and Pre-Registration Audit

| Artifact | Value |
| :--- | :--- |
| Freeze commit (expectations only) | `635582b53f80abdb6c82620f9379d4b5cc9779a5` |
| Scored head commit | `0dfd98c4702cf6ff23a6bf6621e46100a42a066e` |
| `expectations.json` LF SHA-256 | `892234dde953a2c2312121246fd6ad0f2d2dfa9808fedcbae5137c56d74ab97f` |
| `expectations.md` LF SHA-256 | `bba220a18d6a04c3516b3091c18ebfdf9a60ba1a2b9cd33248f7c9f551c4e1a6` |
| Composed `htsim_rnic` binary SHA-256 | `d78fde35664a35742f9269af79ae2f7caacbe21a0600f6771fc9d44b5417d18a` |
| Effective hardware snapshot SHA-256 | `252f6a502fe8f0ced3b8848a924a03f27a53acaa9123eea4b692ef7e71c668ae` |
| Scored `results.json` LF SHA-256 | `b4e3643b69c803b0244418d27653703cfa178f41927113c8142d76ca74417a37` |

Execution log disclosure: external directory `run1` (at commit `6ed04f47`) and
`run2` (at commit `3855dee4`) raised harness `ValueError` and `TypeError`
exceptions in `examples/cosim_session_v1/run_study.py` before reaching scoring
or writing `results.json` (positional `ScheduledRequest` arguments in the
refusal-control fixture and `HtsimPersistentStepSink.prepare` invocation in the
off-path control). Both unscored directories were preserved untouched outside
the repository, zero lines of `simllm` or `expectations.json` /
`expectations.md` changed after `6ed04f47`, and `run3` (at `0dfd98c4`) is the
first and only scored execution.

## Population 1: Multi-Step Ideal `rnic-nn` Closed-Form and Per-Step Session Parity

Across all four cells (`200 Gbps` and `400 Gbps`, batch `16` and `32`, three
consecutive steps per session, `48` contiguous native posts on one persistent
out-of-process `simllm.backends.cosim_htsim` worker), every step matches both
its analytical closed form (`32,000,000 ps` compute plus `8` serialized ring
phases at `2,000,000 ps` link propagation plus wire serialization) and the
per-step `BACK-38` `HtsimStepSink(flow_session=...)` reference to `0 ps` and
byte-identical `simllm-step-result-v2` JSON:

| Cell | Steps | Native Posts | Closed-Form Oracle (ps) | Observed `step_latency_ps` (ps) | Residual (ps) | Per-Step `BACK-38` Byte Match |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| `rnic-nn-R200000000000-B16` | `0..2` | `48` | `50,662,400` | `50,662,400` | `0` | `true` (`3/3`) |
| `rnic-nn-R200000000000-B32` | `0..2` | `48` | `51,993,600` | `51,993,600` | `0` | `true` (`3/3`) |
| `rnic-nn-R400000000000-B16` | `0..2` | `48` | `49,331,200` | `49,331,200` | `0` | `true` (`3/3`) |
| `rnic-nn-R400000000000-B32` | `0..2` | `48` | `49,996,800` | `49,996,800` | `0` | `true` (`3/3`) |

Exact scaling relations:

- Bandwidth doubling (`200 Gbps -> 400 Gbps`) halves wire serialization after
  subtracting fixed `48,000,000 ps` compute plus propagation:
  `2,662,400 ps -> 1,331,200 ps` (`B=16`) and `3,993,600 ps -> 1,996,800 ps`
  (`B=32`).
- Batch doubling (`16 -> 32`) adds exact `8 * q_ps(R)`:
  `+1,331,200 ps = 8 * 166,400 ps` at `200 Gbps` and
  `+665,600 ps = 8 * 83,200 ps` at `400 Gbps`.

## Population 2a: Multi-Step Physical `rnic-cn` Composed RNIC Sessions

Each 3-step physical `rnic-cn` session runs on one retained native child with
incremental bookkeeping cursor progression `0 -> 158 -> 308 -> 458`,
strictly exceeds both the physical additive floor and the matched ideal
`rnic-nn` cell, and separates logical step completion (`completed_at_ps`) from
physical fabric quiescence (`quiesced_at_ps >= completed_at_ps`):

| Cell | Step 0 `step_latency_ps` / `quiesced_at_ps` (ps) | Step 1 `step_latency_ps` / `TPOT` (ps) | Step 2 `step_latency_ps` / Cumulative `TPOT` (ps) | Ledger Cursors |
| :--- | ---: | ---: | ---: | :---: |
| `R200000000000_B16` | `90,742,400` / `94,586,240` | `90,752,000` / `90,752,000` | `90,752,000` / `90,752,000` | `0 -> 158 -> 308 -> 458` |
| `R200000000000_B32` | `92,044,800` / `95,882,240` | `92,032,000` / `92,032,000` | `92,713,600` / `92,372,800` | `0 -> 158 -> 308 -> 458` |
| `R400000000000_B16` | `77,507,200` / `77,507,200` | `77,520,000` / `77,520,000` | `77,920,000` / `77,720,000` | `0 -> 158 -> 308 -> 458` |
| `R400000000000_B32` | `78,326,400` / `78,326,400` | `78,416,000` / `78,416,000` (`quiesced 160,661,120`) | `78,320,000` / `78,368,000` | `0 -> 158 -> 308 -> 458` |

## Population 2b: Cross-Step Unquiesced Background Contention (`rnic-cn`)

When Step 0 completes logically with `await_step_quiescence=False` while a
`1 MiB` (`1,048,576 B`) background transfer remains in flight on `rank 0 -> rank 1`,
Step 0 reports `quiescent=false` and `quiesced_at_ps=null`, and Step 1's
successor transfer queues behind the retained in-flight send queue
(`retained_sq_high_watermark = 2` vs `1` on a fresh per-step session):

| Case | Step 0 Logical Finish (ps) | Step 0 Quiescent | Retained Step 1 Latency (ps) | Fresh Reset Step 1 Latency (ps) | Retained vs Fresh SQ High-Watermark | Terminal Session Quiescence (ps) |
| :--- | ---: | :---: | ---: | ---: | :---: | ---: |
| `retention-R200000000000-S8192` | `6,678,400` | `false` (`null`) | `52,777,600` | `6,848,000` | `2` vs `1` | `63,290,240` |
| `retention-R200000000000-S16384` | `6,678,400` | `false` (`null`) | `53,776,000` | `7,180,800` | `2` vs `1` | `64,298,240` |
| `retention-R400000000000-S8192` | `5,843,200` | `false` (`null`) | `29,145,600` | `5,923,200` | `2` vs `1` | `38,901,120` |
| `retention-R400000000000-S16384` | `5,843,200` | `false` (`null`) | `29,392,000` | `6,096,000` | `2` vs `1` | `39,157,120` |

## Population 3 & 4: Compact-Device `v2`/`v3` Publication, Refusal Controls, and Off-Paths

- **Compact-device provenance `v2` + terminal `v3` (`2/2` sessions pass):**
  Both `200 Gbps` and `400 Gbps` compact-device sessions emit the exact wire
  sequence `open_ack -> (step_events -> step_provenance -> step_terminal) x 3 -> close_ack`,
  verify canonical `simllm-run-provenance-v2` SHA-256 digests before decoding
  `simllm-step-result-v3`, and reconstruct all `458` `BookkeepingLedger` entries
  on the client byte-for-byte identical to the server ledger.
- **Fail-closed refusal controls (`8/8` pass):** Sequence gap (`1 -> 2`),
  duplicate sequence (`1 -> 1`), starting bookkeeping cursor mismatch,
  `StepRecord.step_index != ExecutionGraph.step_index`,
  `StepRecord.virtual_time_ps != ExecutionGraph.released_at_ps`, release
  timestamp regression, tampered `step_provenance` SHA-256 digest, and
  non-canonical or oversized (`> 1 MiB`) wire frames are all rejected before
  mutating the committed ledger cursor or publishing a `StepResult`.
- **Diagnostic and `BRIDGE-1` prepared off-paths (`2/2` pass):** Both
  `rnic-nn` (`49,331,200 ps`) and `rnic-nn-fluid` (`48,655,360 ps`) preserve
  byte-identical `StepResult` outputs between diagnostic `HtsimStepSink` and
  prepared `HtsimPersistentStepSink`.

## Reproduction

```bash
python examples/cosim_session_v1/run_study.py --out <external-study-dir>/check --check-only
SIMLLM_HTSIM_RNIC=<path-to-htsim_rnic> SIMLLM_TXT2BIN=<path-to-txt2bin> \
  python examples/cosim_session_v1/run_study.py --out <external-study-dir>/run
```
