# SGLang disaggregated load-throughput and load-delay surface results (SGL-36, SGL-33)

Contract: [expectations.md](expectations.md),
[expectations.json](expectations.json), and
[sglang_service_model.py](sglang_service_model.py), frozen in commit
`51994fe995c7a436dfb73b674006f9c0601dc3ad` (`expectations.json` SHA-256
`c1158d1df4023fb9674e1464b9310df007ad2b70cf4c79654dcedfea3`) before writing the
live runner, before executing any surface-priced SGLang disaggregated session,
and without accessing `candidate-record.json`.

## Chronology

1. Expectations-only commit `51994fe995c7a436dfb73b674006f9c0601dc3ad` froze the
   zero-parameter first-principles SGLang `Scheduler` + parent `VirtualClock`
   discrete-event predictor (`sglang_service_model.py`), the `42`-cell sweep
   (`3` pool ratios `1+1`, `1+2`, `2+1` x `2` prompt lengths `8`, `16` x `7`
   offered loads `50`, `150`, `250`, `500`, `1000`, `2000`, `4000` requests/s,
   with `250` and `2000` requests/s held out), `60` prospective held-out bands,
   `36` throughput segment directions, `36` per-token delay segment directions,
   `6` saturation batching predictions, `6` isolated constant/packet handoff
   controls, and `6` byte-exact preservation manifests.
2. Implementation commit `2c3467b60831e2a0353c81de6fe260bb0d377872` added
   [run_study.py](run_study.py) and
   `tests/test_sglang_pd_load_surface.py`.
3. `run1` executed all `42` concurrent cells (`1,344` requests) and `6` isolated
   controls cleanly, then raised `KeyError: 'prefill_queue_ps'` on the first
   request row of `analyze_observation` before scoring any cell or writing
   `raw-result.json` or `results.json` because
   `DisaggregatedRequestTimeline.to_json()` nests decomposition terms under
   `timeline["decomposition"]` and stores handoff endpoints
   `completed_at_ps - submitted_at_ps` rather than `handoff["duration_ps"]`. The
   `run1` directory was preserved untouched.
4. Commit `3ee427685ed0ec22b3fa02cf2108a550fccbb4e1` fixed those three JSON wire
   keys in `run_study.py`, persisted `raw-observation.json` prior to
   `analyze_observation`, and added an end-to-end wire-schema unit test without
   modifying `expectations.md`, `expectations.json`, or
   `sglang_service_model.py`.
5. `run2` (tracked [results.json](results.json), SHA-256
   `9bb8450125ccb70502f3d7424b4783a4b091eced0f514353c7fbf469128d1304`, external
   `raw-result.json` SHA-256
   `1cbc1975a09a15fed5e49d2d32232b06e9916cb8bb8acdfb92cb77c9ea675633`) completed
   with verdict `PASS`.

## Headline (evidence classes kept strictly separate, never summed)

- Fatal guards: `12/12` held (`status: HELD`, zero findings,
  `forbidden_candidate_access_count == 0`, `calibration_claim == false`).
- Exact-oracle rows:
  - Concurrent conservation: `42/42` cells conserved (`1,344` admissions,
    `1,344` KV handoffs, `1,344` terminal completions, `5,376` decode tokens,
    `0 ps` maximum TTFT decomposition residual, `0` `RadixCache` prefix hits,
    `0` decode retractions).
  - Isolated handoff controls: `6/6` held (`3/3` uncalibrated comparator
    reproducing `264,304,000 ps` TTFT, `76,800,000 ps` TPOT, `+100,000,000 ps`
    constant sensitivity, and `-76,918,400 ps` 400G packet signed delta at
    `0 ps` residual; `3/3` surface-priced controls reproducing
    `1,299,616,000 ps` TTFT, `1,112,112,000 ps` TPOT, `+100,000,000 ps`
    constant sensitivity, and `-76,918,400 ps` 400G packet signed delta at
    `0 ps` residual).
  - Preservation manifests: `6/6` accepted study directories byte-identical to
    their frozen SHA-256 rollups (`pd_session_v1`, `pd_session_concurrent_v1`,
    `pd_session_fabric_handoff_v1`, `pd_session_load_delay_v1`,
    `pd_session_batching_service_v1`, `sglang_pd_session_v1`).
- Prospective first-principles mechanism predictions:
  - Held-out quantitative bands (`250` and `2,000` requests/s across `6`
    configurations x `5` metrics: aggregated output throughput, median TTFT,
    p95 TTFT, median TPOT, p95 TPOT): `60/60` held (`status: HELD`).
  - Throughput segment directions (`6` curves x `6` load intervals from `50` to
    `4,000` requests/s): `36/36` held (`increase` in every interval of every
    configuration, resolving the `2/6` uncalibrated roofline-bootstrap drops
    observed in `sglang_pd_session_v1`).
  - Per-token request-delay segment directions (`6` curves x `6` load
    intervals): `36/36` held (`flat` on the `50 -> 150` requests/s zero-queue
    interval where `20 ms` and `6.667 ms` interarrivals exceed each request's
    `~4.64 ms` isolated sojourn, followed by `increase` on all five higher
    intervals `150 -> 250 -> 500 -> 1000 -> 2000 -> 4000` requests/s once active
    requests overlap in the decode pool).
  - Saturation multi-request batching (`4,000` requests/s): `6/6` held
    (prefill max batch sizes `8, 8, 8, 8, 5, 6` and decode max batch size `8`
    across all six configurations).

## Observed curve endpoints and physical surface summary

Pricing decode on the content-addressed Hopper batch-service surface
(`examples/pd_session_load_delay_v1/surface.json`, SHA-256 `26fc547d...`,
`acceptance_status: "candidate"`, `record_device_kind_id: "nvidia-gh200-sm90"`,
`calibration_claim: false`) yielded `2,926` live decode lookup hits (`2,550`
exact hits at batch sizes `{1, 8}` and `376` piecewise-linear interpolated hits
across batch sizes `{2, 3, 4, 5, 6, 7}`), with `0` comparator fallback misses:

| Configuration | `50` rps throughput (tok/s) | `50` rps delay/tok (ms) | `4,000` rps throughput (tok/s) | `4,000` rps delay/tok (ms) | Max prefill / decode batch |
|:---|---:|---:|---:|---:|:---|
| `sglang-p1-d1-prompt8` | `204.919` | `1.159` | `3,123.852` | `5.575` | `8 / 8` |
| `sglang-p1-d1-prompt16` | `204.915` | `1.162` | `3,094.269` | `5.673` | `8 / 8` |
| `sglang-p1-d2-prompt8` | `204.785` | `1.261` | `2,963.415` | `7.069` | `8 / 8` |
| `sglang-p1-d2-prompt16` | `204.781` | `1.264` | `2,936.777` | `7.167` | `8 / 8` |
| `sglang-p2-d1-prompt8` | `204.871` | `1.196` | `3,507.128` | `5.298` | `5 / 8` |
| `sglang-p2-d1-prompt16` | `204.851` | `1.211` | `3,354.975` | `5.712` | `6 / 8` |

Every step duration (`76.800 ms` minimum in the uncalibrated control;
`87.504 ms` to `2,051.723 ms` across surface-priced prefill and decode steps),
per-request decode rate (`107.200` to `899.190` tokens/s on surface-priced cells),
and 400G packet KV handoff service (`3.0816 ms` over `8` shards = `393,216`
bytes, above the `0.98304 ms` single-shard serialization floor) landed strictly
inside the frozen physical bounds.

## Scope and remaining residuals

- `SGL-36` and `SGL-33` close: the SGLang disaggregated session now has an
  identified, zero-fitted-parameter load-throughput and load-delay surface over
  the `50..4,000` requests/s sweep with `60/60` held-out bands and `72/72`
  explained segment directions passing, while keeping `sglang_pd_session_v1` and
  every vLLM P/D artifact byte-identical.
- The imported Hopper batch-service surface remains explicitly stamped
  `acceptance_status: "candidate"` (`calibration_claim: false`); target-native
  Granite silicon campaign completion stays owned by `COMP-72`, the bufferless
  native SGLang P/D connector seam stays owned by `SGL-35`, and the `CORE-54`
  DeepSeek flagship decode calibration gap stays owned by `COMP-76` and
  `CORE-66`.
