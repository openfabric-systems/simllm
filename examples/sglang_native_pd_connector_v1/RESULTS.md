# Bufferless Native SGLang P/D Connector v1 (`SGL-35`)

## Summary

**Status: `PASS` (`run2`, non-void, `calibration_claim: false`).**

This study closes `SGL-35` by making pinned SGLang (`0.5.19.dev345+gbfeae4e79`,
commit `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3`) native prefill-decode
disaggregation (`DisaggregationMode.PREFILL` and `DisaggregationMode.DECODE`)
reachable on CPU under the bufferless `SimTpModelWorker` / `SimModelRunnerStub`
without allocating KV tensors or introducing a second timing authority.

With `SglangPdSessionConfig(use_native_pd_connector=True)`:

1. `SimModelRunnerStub.initialize` resolves `kv_cache_dtype_str` via SGLang's
   `configure_kv_cache_dtype()`, sizes decode `ReqToTokenPool` with
   `disaggregation_decode_extra_slots` and `context_len + 4`, and exposes
   metadata-only `head_num`, `get_contiguous_buf_infos() -> ([], [], [])`, and
   `maybe_get_custom_mem_pool() -> None` on `_SimKVCache` while retaining zero
   allocated KV buffer bytes and raising `RuntimeError("SimModelRunnerStub owns
   no KV buffers")` on any tensor-buffer access.
2. `build_in_process_scheduler` applies a scope-limited prefill-only fake
   transfer-backend allowance around `ServerArgs`, `publish(...)`, and
   `Scheduler(...)` construction so `DisaggregationMode.PREFILL` constructs
   stock `FakeKVManager` and `FakeKVSender` while global SGLang
   `ServerArgs.resolve_once()` outside the opt-in still rejects `"fake"` on a
   prefill server.
3. `SglangSchedulerPump` unrolls stock `event_loop_normal_disagg_prefill` and
   `event_loop_normal_disagg_decode`, seeding registered
   `DisaggHandoffMetadata` into `scheduler.disagg_metadata_buffers` when the
   native decode preallocation queue pops a preallocated request so stock
   `_commit_transfer_to_req` and `prepare_for_prebuilt` populate prompt KV
   indices and the first prefill-sampled token without a prefill forward on the
   decode worker.
4. `SglangDisaggregatedSession` remains the sole virtual-clock and KV-handoff
   timing authority (`constant` or `htsim_rnic` packet handoff), conserving the
   exact session `request_id` across both stock native schedulers
   (`join_mode == "native-sglang-pd-connector"`) while keeping the default
   `use_native_pd_connector=False` path byte-identical.

## Chronology and Provenance

| Artifact / Commit | Digest / Hash | Notes |
|---|---|---|
| Base commit (`as_of_commit`) | `f3d3a7342b60170dedfd5670bb8c658321a256ac` | Pinned `main` baseline at freeze |
| Pure expectations-only freeze commit | `d0eb36f19eb8b36399f3bd41f77b1b5535303642` | `expectations.json`, `expectations.md`, `.gitattributes` only |
| `expectations.json` SHA-256 | `1b43a1af3fd719f2f8f3da00004edca18a43be1534583ea9a3a50dc07eea2e4b` | Verified unchanged in `G1` |
| `expectations.md` SHA-256 | `ff9e2b19a8ae77263932bd0f9039d0d41eda3fd4a0881675b3106b8ef8448213` | Verified unchanged in `G1` |
| Adapter + study implementation commit | `13ba791c78bfa10714e9c281853160e46b59d23d` | Bufferless native P/D connector + unit tests + study runner |
| Pre-scoring `run1` (`raw_observation.json`) | `495c290979c4bbf09c647213971b18350f0e2015ce64932810cac31438af4530` | Preserved unscored in external run directory; completed 100% of live observations, then hit a nested `tl["decomposition"]` key lookup error in `score_observation` before emitting `results.json` |
| Scorer key-lookup fix commit (`run_head`) | `b5b878cd6332c52fe7c93fcbb425fb728cc1912a` | Scorer-only JSON path lookup fix (`tl["decomposition"][...]`); zero adapter or expectation edits |
| Scored `run2` (`raw_observation.json`) | `567f5a2c554d64d66f5f1a93fc3be57ea443b5e5c82ed22355c3224f8c3afaf4` | Clean external run under `SIMLLM_DATA_ROOT` |
| Scored `run2` (`results.json`) | `72299101ae9383254dc383562dcb69819321e6131b5ec8cdb7ab295737c19aa5` | `status: "PASS"` |
| Pinned SGLang commit | `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3` | `0.5.19.dev345+gbfeae4e79` on Python `3.10.18` |
| Granite MoE `config.json` SHA-256 | `ca4bb3a5c1bdef988ab413e0d731640446da65316e4ed16de3666cd96ecc3a0b` | `ibm-granite/granite-3.0-1b-a400m-instruct` |
| `third_party/htsim` gitlink / `htsim_rnic` / `txt2bin` | `6efec16c54595e8905d37eb45ed9fc9fd7650be2` / `e33fcf89...` / `d8d5a594...` | Live packet KV handoff engine |

## Evidence Classes (Kept Separate, Never Summed)

- **Fatal guards:** `7 / 7` held (`HELD`, `findings: []`).
- **Prospective behavioral and closed-form relations:** `6 / 6` held (`R1` through `R6`).
- **Refusal controls:** `6 / 6` held (`non_boolean_use_native_pd_connector`,
  `native_connector_with_project_remote_kv_length`,
  `stock_sglang_prefill_fake_backend_outside_simllm_opt_in`,
  `invalid_in_process_disaggregation_mode`,
  `bufferless_kv_tensor_accessor_under_native_mode`,
  `unregistered_or_nonpositive_decode_bootstrap_room`).

## Fatal Guards (`7 / 7` Held)

1. **`G1_pinned_source_model_fixture_and_binary_provenance`:** Verified exact
   freeze SHA-256 digests, SGLang commit `bfeae4e79...`, Granite model digest,
   fixture digest `36334f3a...`, and `htsim_rnic` / `txt2bin` digests.
2. **`G2_accepted_baseline_sha256_preservation`:** Verified all three accepted
   SGLang disaggregated baselines (`examples/sglang_pd_session_v1/expectations.json`,
   `examples/sglang_pd_load_surface_v1/expectations.json`, and
   `examples/sglang_decode_shape_v1/expectations.json`) remained byte-identical.
3. **`G3_single_parent_clock_authority_and_process_isolation`:** Every prefill
   and decode engine ran in its own spawned child `pid` distinct from the
   parent driver process under one parent virtual clock.
4. **`G4_zero_kv_buffer_allocation_in_both_native_roles`:** Every native
   `DisaggregationMode.PREFILL` and `DisaggregationMode.DECODE` worker reported
   `kv_buffer_bytes == 0` and empty contiguous buffer descriptors.
5. **`G5_admission_handoff_terminal_and_token_conservation`:** Across all `12`
   concurrent sweep cells, `96 / 96` admitted requests completed one prefill,
   one KV handoff, and `4` decode tokens (`384` decode tokens total) with zero
   drops or stalled queues.
6. **`G6_ttft_additive_decomposition_zero_picosecond_residual`:** Every request
   across single-request, packet, and `12`-cell concurrent sweeps satisfied
   `ttft_ps == prefill_queue_ps + prefill_service_ps + handoff_ps + decode_admission_wait_ps + decode_first_token_service_ps`
   with `max_ttft_decomposition_residual_ps == 0`.
7. **`G7_physical_step_decode_rate_and_packet_serialization_bounds`:** Every
   step latency, token rate, and packet handoff duration exceeded its physical
   wire serialization lower bound.

## Prospective Relations (`6 / 6` Held)

### `R1` and `R2`: Native Identity Conservation and Prebuilt Decode Context Lengths

Across single-request and `96`-admission concurrent sweeps, stock SGLang
`DisaggregationMode.PREFILL` and `DisaggregationMode.DECODE` schedulers
conserved the exact session `request_id` (`prefill_request_id == request_id`
and `decode_request_id == request_id`) without driver-level ID renaming. On the
decode side, stock `prepare_for_prebuilt` scheduled zero `RequestPhase.PREFILL`
steps and exactly `4` `RequestPhase.DECODE` steps per request at prompt-inclusive
`context_length = [L + 1, L + 2, L + 3, L + 4]` (`[9, 10, 11, 12]` for `L = 8`
and `[17, 18, 19, 20]` for `L = 16`), emitting `5` total tokens (`1`
prefill-bootstrapped token + `4` decode tokens).

### `R3` and `R4`: Constant and Live `htsim_rnic` Packet Handoff Shifts (`1P1D`)

| Policy / Prompt Tokens | KV Handoff Bytes | Handoff Duration (ps) | `TTFT` (ps) | Signed `TTFT` Delta vs `100 ms` Constant (ps) | `TPOT` (ps) | Residual (ps) |
|---|---:|---:|---:|---:|---:|---:|
| `constant` (`100 ms`), `L = 8` | `393,216` | `100,000,000` | `264,304,000` | `0` (reference) | `76,800,000` | `0` |
| `constant` (`200 ms`), `L = 8` | `393,216` | `200,000,000` | `364,304,000` | `+100,000,000` | `76,800,000` | `0` |
| `packet` (`htsim_rnic` `400G`), `L = 8` | `393,216` | `23,081,600` | `187,385,600` | `-76,918,400` | `76,800,000` | `0` |
| `constant` (`100 ms`), `L = 16` | `786,432` | `100,000,000` | `276,592,000` | `0` (reference) | `76,800,000` | `0` |
| `packet` (`htsim_rnic` `400G`), `L = 16` | `786,432` | `24,080,000` | `200,672,000` | `-75,920,000` | `76,800,000` | `0` |

Doubling `L` from `8` to `16` tokens doubles Granite's `24`-layer KV payload
(`393,216 B -> 786,432 B`), increases packet handoff duration on `htsim_rnic`
from `23,081,600 ps` to `24,080,000 ps` (`+998,400 ps`), shifts `TTFT` by the
exact signed handoff difference (`0 ps` residual), and leaves post-handoff
decode `TPOT` unchanged at `76,800,000 ps` (`0 ps` delta).

### `R5`: Concurrent Multi-Request Batching Across Pool Ratios (`12` Cells, `96` Requests)

Across `pool_ratio in {(1, 1), (1, 2), (2, 1)}` x `arrival_rate in {200, 32000} req/s`
x `prompt_tokens in {8, 16}` (`8` requests per cell):

- At `32,000 req/s`, both native roles formed multi-request batches (`> 1`) in
  every pool ratio:
  - `1P1D`: `max_prefill_batch_size = 4`, `max_decode_batch_size = 8`;
  - `1P2D`: `max_prefill_batch_size = 4`, `max_decode_batch_size = 4`;
  - `2P1D`: `max_prefill_batch_size = 4`, `max_decode_batch_size = 8`.

### `R6`: Byte-Identical `use_native_pd_connector=False` Driver-Level Parity

Across all four parity controls (`single_request_constant_8tok`,
`single_request_packet_8tok`, `concurrent_1p1d_32krps_8tok`, and
`concurrent_1p2d_32krps_16tok`), `use_native_pd_connector=False` matched the
omitted default byte-for-byte (`628601f7...`, `7049b88c...`, `d9c3a776...`, and
`99e9e878...`), retained `join_mode == "driver-level"`, and produced identical
post-run Python `random` and `torch` RNG samples (`0` extra random draws).

## Reproduction

```bash
PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SIMLLM_SGLANG_ENABLE=1 \
"${SIMLLM_SGLANG_ENV}/bin/python" \
  examples/sglang_native_pd_connector_v1/run_study.py \
  --run-dir "${SIMLLM_DATA_ROOT}/sglang_native_pd_connector_v1/run" \
  --model-path "${SIMLLM_GRANITE_SNAPSHOT}" \
  --sglang-source "${SIMLLM_SGLANG_SOURCE}" \
  --htsim-rnic "${SIMLLM_HTSIM_BUILD}/datacenter/htsim_rnic" \
  --txt2bin "${SIMLLM_TXT2BIN}"
```
