# SGLang disaggregated load-throughput and load-delay surface expectations

Status: expectations only. This freeze predates the `SGL-36` study runner,
unit tests, generated results and every surface-priced concurrent SGLang
session execution. Zero observed SGLang curve values and zero fitted parameters
entered the predictor (`sglang_service_model.py`) or `expectations.json`.

## Question

What is the physical steady-state load-throughput and load-delay surface of the
process-isolated disaggregated SGLang serving session (`SglangDisaggregatedSession`)
when decode steps are priced by the field-addressed Hopper CUDA-graph Granite
batch-service surface (`examples/pd_session_load_delay_v1/surface.json`) rather
than the uncalibrated eight-request roofline grid of `SGL-33`, and does the
resulting surface resolve the finite-sample nonmonotonicity of
`sglang-p1-d2-prompt8` and `sglang-p2-d1-prompt16` while preserving every
accepted constant-handoff, packet-handoff and uncalibrated comparator record?

## Clean exposure boundary and imported decode surface

This freeze never opens, scans or decodes
`examples/hopper_kernel_cycle_candidate_v1/candidate-record.json`. It consumes
only the committed two-point Granite projection at
`examples/pd_session_load_delay_v1/surface.json` (SHA-256
`26fc547d8b47ccec7108872e05fbedfe71ebb6229b88799ca254089d3f2b6e9d`), which
carries `acceptance_status="candidate"`, `calibration_claim=false`,
`whole_record_loaded=false`, `held_out_batch_32_decoded_or_captured=false` and
`deepseek_row_decoded_or_captured_by_successful_reader=false`.

| Batch | Prior KV/req | Total service (ps) | Service/request (ps) | CV (ppm) | Evidence | Key SHA-256 |
|---:|---:|---:|---:|---:|---|---|
| 1 | 16 | 1,110,576,000 | 1,110,576,000 | 4,232 | MEASURED calibration | `d8fdebd7051f530bed3232cfeb2e3d5c87a1ab9a22fe68db9cca51436853a502` |
| 8 | 16 | 1,892,831,500 | 236,603,937.5 | 1,538 | MEASURED calibration | `38978457b27e56dbc0e9ffbe2385b7d53538a2515c826284be4d6d414520c830` |

Interior decode batch sizes `2..7` use the landed
`compile_pool_local_batch_service_provider` binding over `ProfileTableProvider`
(power-law interpolation linear in `log(batch_size)` and `log(duration_ps)`
with minimum 15 percent interpolation uncertainty). No calibration claim is
made from candidate-status evidence (`calibration_claim=false`). Prefill steps
keep `RooflineProvider(efficiency=0.7)` over the static 8-way per-rank Granite
geometry (`421,533,696` static weight and LM-head bytes plus `6,144` KV bytes
per context token), and both roles price their 48-phase MoE all-to-allv
collectives through `HtsimStepSink` (`rnic-nn-fluid` at 400 Gbit/s across nodes
and 450 GB/s intra-node NVLink).

## Frozen runtime identity and steady-state sweep

- Frontend: stock SGLang `0.5.19.dev345+gbfeae4e79` at pinned commit
  `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3` on Python `3.10.18` (`cpu`,
  `float32`, offline model resolution, `chunked_prefill_size=-1`).
- Model and prompt fixture: cached `ibm-granite/granite-3.0-1b-a400m-instruct`
  revision `ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445` (`config.json` SHA-256
  `ca4bb3a5c1bdef988ab413e0d731640446da65316e4ed16de3666cd96ecc3a0b`) and
  `examples/preplay_trace_v1/granite_length_cap.jsonl` (SHA-256
  `36334f3aaa767c46d5f9c8498e02f6c2805a46e5000a57aea2747e17dd5d1341`).
- Submodules and native tools: `third_party/htsim` gitlink
  `6efec16c54595e8905d37eb45ed9fc9fd7650be2`, `third_party/atlahs` gitlink
  `6ffbc358337c17101e9489c7218ba10c7d05bafa`, `htsim_rnic` SHA-256
  `6207fe5569d5002e7f2bc24a04577fef2416264505b5c681c47bdcbfd34da100` and
  `txt2bin` SHA-256
  `59947fb257b10e1481eec670324e080e8ecb799345ffd1d695201eea1707fbc7`.
- Arrangements and pool capacities: pool ratios `1:1`, `1:2` and `2:1`
  (`prefill_engines:decode_engines`), each engine projecting an 8-GPU node
  with data-parallel attention enabled (`attn_dp = dense_dp = ep = 8 * engines`),
  `context_length=64`, `max_total_tokens=1024` (removing the `max_total_tokens=64`
  cap that truncated 16-token prefill batches at 3 in `SGL-33`) and
  `max_running_requests=8`.
- Load sweep: `7` offered loads `50, 150, 250, 500, 1,000, 2,000, 4,000`
  requests/s across prompt lengths `8` and `16` (`42` cells, `32` requests per
  cell = `1,344` requests, `4` decode tokens per request = `5,376` decode
  tokens, `100,000,000` ps declared handoff).
- Cell isolation and prefix hygiene: each cell runs in one fresh
  `SglangDisaggregatedSession` so deferred `running_batch` cleanup and round-robin
  engine cursors never leak across cells. Token `0` of request `index` in cell
  `cell_ordinal` is `2000 + cell_ordinal * 100 + index`, keeping stock
  `RadixCache` enabled while guaranteeing zero prefix-cache hits.
- Held-out split: offered loads `250` and `2,000` requests/s are held out
  across all six `(pool_ratio, prompt_tokens)` configurations (`12` held-out
  cells, `60` prospective quantitative band checks across throughput, median
  TTFT, p95 TTFT, median TPOT and p95 TPOT).

## First-principles mechanism and signed segment directions

Unlike an independent-server `D/D/c` approximation, `SglangDisaggregatedSession`
advances one parent `VirtualClock` in round-robin order across active
`(*prefill_engines, *decode_engines)`, and stock SGLang
(`chunked_prefill_size=-1`) pauses `running_batch` to admit newly handed-off
decode requests in a separate `EXTEND` step while deferring finished-request
removal from `running_batch.reqs` until the next decode `update_running_batch`
pass. Modeling those exact static rules alongside the 24-layer `1,000` ps
GOAL quantization and 48-phase MoE collective durations yields two clean
prospective direction laws across all six configurations:

1. **Aggregated output throughput (`36` segments across `6` curves): strictly
   `increase` on every segment (`36/36`).** Below `150` RPS, isolated batch-1
   completions scale with arrival rate. Across `150 -> 1,000` RPS, rising
   decode batch occupancy exploits the `4.69x` per-request Hopper CUDA-graph
   batching gain (`1.111` ms at `b=1` to `1.893` ms at `b=8`), overcoming the
   finite-sample `8`-request roofline boundary dip that affected
   `sglang-p1-d2-prompt8` and `sglang-p2-d1-prompt16` in `SGL-33`. Above the
   saturation knee, tighter interarrival spacing compresses the 32-request
   admission window relative to the saturated `b=8` drain tail.
2. **Mean per-token request delay (`36` segments across `6` curves): `flat` on
   `50 -> 150` RPS (`6` segments) and `increase` across `150 -> 4,000` RPS
   (`30` segments).** Single-request residency (`4.638` to `5.057` ms) is
   strictly below the `6.667` ms interarrival interval at `150` RPS, so every
   request at `50` and `150` RPS executes in complete isolation with `0` ps
   queue wait and identical batch-1 service (`0` ps delay delta). From `250`
   RPS (`4.000` ms interarrival) upward, requests overlap across round-robin
   engine steps, non-mixed `EXTEND` admissions pause `running_batch`, total step
   time `S(b)` grows with `b`, and post-knee backlog accumulates behind
   `max_running_requests=8`.

| Configuration | 50->150 | 150->250 | 250->500 | 500->1K | 1K->2K | 2K->4K |
|---|---|---|---|---|---|---|
| Throughput (all 6 curves) | increase | increase | increase | increase | increase | increase |
| Per-token delay (all 6 curves) | flat | increase | increase | increase | increase | increase |

## Frozen held-out quantitative bands

Exact rational picosecond and token-per-second bounds live in
`expectations.json` under `curves[*].points[*].bands`. Each inclusive band
encloses the lower/central/upper decode-surface perturbation hull (`3 * CV` at
measured endpoints, `15%` at power-law interpolated batch sizes `2..7`), plus
or minus 2.5 percent clock and quantization margin and one amortized single-request decode
phase share (`decode_step(b=1) / 8`) on latency quantiles (`p50` is exact
midpoint of 32 sorted requests; `p95` is nearest-rank index 30 of 32). Summary
values below render throughput in output tokens/s and latencies in milliseconds:

| Configuration | Held-out load (RPS) | Throughput (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | TPOT p95 (ms) |
|---|---:|---|---|---|---|---|
| `sglang-p1-d1-prompt8` | 250 | 983.536 [956.270, 1011.606] | 2.772 [2.485, 2.990] | 3.358 [3.084, 3.680] | 1.584 [0.971, 1.983] | 1.657 [1.327, 1.983] |
| `sglang-p1-d1-prompt8` | 2,000 | 3008.419 [2753.971, 3304.550] | 14.282 [12.230, 16.370] | 23.897 [20.702, 27.142] | 1.912 [1.629, 2.180] | 3.014 [2.554, 3.486] |
| `sglang-p1-d1-prompt16` | 250 | 980.579 [956.065, 1008.554] | 2.737 [2.424, 3.026] | 3.373 [3.143, 3.608] | 1.589 [0.975, 1.987] | 1.661 [1.331, 1.987] |
| `sglang-p1-d1-prompt16` | 2,000 | 2986.203 [2734.866, 3272.257] | 14.643 [12.606, 16.695] | 24.214 [21.084, 27.466] | 1.883 [1.633, 2.180] | 3.083 [2.618, 3.561] |
| `sglang-p1-d2-prompt8` | 250 | 950.439 [914.430, 974.908] | 4.537 [3.860, 4.802] | 5.732 [5.437, 7.206] | 3.521 [3.051, 4.018] | 3.595 [3.092, 4.298] |
| `sglang-p1-d2-prompt8` | 2,000 | 2815.873 [2688.079, 3018.159] | 11.164 [9.638, 12.919] | 25.270 [22.910, 26.053] | 4.022 [3.716, 4.468] | 7.108 [6.301, 7.437] |
| `sglang-p1-d2-prompt16` | 250 | 947.677 [917.302, 980.510] | 4.450 [3.804, 4.714] | 5.855 [5.509, 7.394] | 3.529 [3.059, 4.031] | 3.604 [3.104, 4.310] |
| `sglang-p1-d2-prompt16` | 2,000 | 2791.814 [2663.450, 2996.345] | 11.488 [9.918, 12.796] | 25.661 [23.219, 26.455] | 4.055 [3.728, 4.468] | 7.234 [6.401, 7.567] |
| `sglang-p2-d1-prompt8` | 250 | 981.871 [953.705, 1008.246] | 2.896 [2.646, 3.114] | 3.523 [2.846, 3.750] | 1.633 [1.375, 2.033] | 1.706 [1.386, 2.033] |
| `sglang-p2-d1-prompt8` | 2,000 | 3303.622 [3181.366, 3459.907] | 13.850 [12.786, 14.608] | 20.530 [19.144, 21.604] | 1.905 [1.718, 2.147] | 3.911 [3.468, 4.321] |
| `sglang-p2-d1-prompt16` | 250 | 980.180 [949.594, 1009.150] | 2.959 [2.742, 3.774] | 3.549 [3.305, 4.295] | 1.727 [1.396, 2.055] | 1.727 [1.406, 2.294] |
| `sglang-p2-d1-prompt16` | 2,000 | 3167.040 [3026.048, 3313.883] | 15.271 [14.156, 16.672] | 22.201 [20.773, 23.667] | 1.905 [1.695, 2.116] | 4.456 [4.040, 4.966] |

## Exact conservation, comparator reproduction and preservation locks

1. **Concurrent conservation (`42` cells):** every cell conserves `32` unique
   admissions, `32` handoffs, `32` terminals and `128` ordered decode tokens
   (`1,344` requests and `5,376` decode tokens total), `0` ps TTFT additive
   decomposition residual, `0` radix-cache hits, `0` decode retractions, `0`
   decode-surface lookup misses and `calibration_claim=false`. At `4,000` RPS,
   all `6` curves must form genuine multi-request batches in both prefill and
   decode pools.
2. **Live isolated comparator and handoff controls (`6` exact-oracle rows):**
   - Uncalibrated comparator (`RooflineProvider(0.7)` on both pools,
     `max_total_tokens=64`, `1:1`, `8` prompt tokens): `100,000,000` ps
     constant handoff reproduces `TTFT = 264,304,000` ps and
     `TPOT = 76,800,000` ps; `200,000,000` ps constant handoff shifts TTFT by
     `+100,000,000` ps and TPOT by `0` ps; `400` Gbit/s `TRAF-62` packet
     handoff (`393,216` KV bytes, `8` chunks, `20,000,000` ps PCIe submission)
     reproduces `packet_service_ps = 3,081,600`, `packet_ttft_ps = 187,385,600`,
     signed delta `-76,918,400` ps (`0` ps residual) and `0` ps TPOT delta.
   - Surface-priced isolated `1:1` `8`-token controls (`max_total_tokens=1024`):
     `100,000,000` ps constant handoff yields `TTFT = 1,299,616,000` ps and
     `TPOT = 1,112,112,000` ps; `200,000,000` ps constant handoff yields
     `TTFT = 1,399,616,000` ps (`+100,000,000` ps TTFT, `0` ps TPOT); `400`
     Gbit/s packet handoff yields `TTFT = 1,222,697,600` ps (`-76,918,400` ps
     signed delta, `0` ps residual, `0` ps TPOT delta).
3. **Byte-level preservation manifests (`6` frozen directories):** any byte or
   file-count change in `examples/sglang_pd_session_v1` (`6` files, `67,537`
   bytes, manifest `c7441ac807609312535968785aab2f860c4deff49eb54eb8e7ce78da9ad54c42`),
   `examples/pd_session_v1` (`6` files, `61,248` bytes, manifest
   `f08e5971a8859952f77c2cd93cdeb2e8bb2f1279b4cd660482a0a31f17c96cf4`),
   `examples/pd_session_concurrent_v1` (`9` files, `56,495` bytes, manifest
   `4291bf0401a7d405ce36588b9108db301c6959b5e2252fb83cbceda118ce04a8`),
   `examples/pd_session_fabric_handoff_v1` (`8` files, `44,219` bytes, manifest
   `cf8c1f1b3424b6d4b3ffe4d010162d08ebddaeef857dfbb2e55cbe996c4e3273`),
   `examples/pd_session_load_delay_v1` (`17` files, `279,928` bytes, manifest
   `e5a70d9177951ba1d4fbdadc4da56b7b96488d00447cfafb60d0fe5499bea622`) or
   `examples/pd_session_batching_service_v1` (`18` files, `441,047` bytes,
   manifest `5003aad0d4bf0f2c2aa56ec61ff2f2c531e6563fca00616f4c4344bd503479d0`)
   is a fatal guard failure.

## Decision rule

All `12` fatal guards must hold before any metric is read (`VOID` otherwise).
Every exact-oracle conservation, comparator and preservation check must hold
with zero residual, every one of the `72` curve segments (`36` throughput, `36`
per-token delay) must match its frozen signed direction, all `6` curves must
exhibit multi-request prefill and decode batching at `4,000` RPS, and all `60`
held-out quantitative metrics across `250` and `2,000` RPS must fall inside
their frozen inclusive rational bands (`PASS` vs `REFUTED`). No band or signed
direction may be modified after observation.
