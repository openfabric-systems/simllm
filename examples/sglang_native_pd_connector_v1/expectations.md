# SGLang native bufferless prefill-decode connector expectations

This is the expectations-only freeze for `SGL-35`. It predates the native
connector registration seam, unrolled native scheduler pump paths, opt-in
session flag, unit tests, study harness, generated results and every scored
run. Accepted `SGL-33` driver-level results and all prior SGLang and vLLM
baselines remain read-only.

## Question

Can separate stock SGLang schedulers execute their native
`DisaggregationMode.PREFILL` and `DisaggregationMode.DECODE` event-loop bodies
on CPU against the bufferless simulated worker with zero GPU, zero key-value
tensor allocation and zero second timing authority, conserving one exact
session request identity through both stock schedulers while reproducing the
accepted constant and packet `CORE-51` time-to-first-token and
time-per-output-token relations, and preserving every driver-level join record,
timestamp, batch and random draw when disabled?

## Frozen source and runtime identity

The frontend is SGLang `0.5.19.dev345+gbfeae4e79` at commit
`bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3` on Python `3.10.18`. The model is
the cached `ibm-granite/granite-3.0-1b-a400m-instruct` snapshot at revision
`ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445`. Execution uses CPU, float32,
offline resolution and `SimTpModelWorker`. Network downloads are forbidden.

## Native seam design without tensors or a second clock

Two narrow metadata seams make SGLang's stock native disaggregation queues
reachable without a fork or real key-value buffers:

1. `SimModelRunnerStub.initialize` resolves `kv_cache_dtype_str` through
   `configure_kv_cache_dtype`, sizes decode's `ReqToTokenPool` to include
   `disaggregation_decode_extra_slots`, and exposes metadata-only accessors on
   `_SimKVCache` (`head_num`, empty `get_contiguous_buf_infos` triples and
   `maybe_get_custom_mem_pool` returning `None`) while keeping `mem_usage == 0`,
   `get_kv_size_bytes() == (0, 0)` and raising `RuntimeError` on every buffer
   accessor (`get_key_buffer`, `get_value_buffer`, `get_kv_buffer`,
   `set_kv_buffer`).
2. Under an explicit opt-in scope inside `build_in_process_scheduler`,
   `disaggregation_mode="prefill"` permits `disaggregation_transfer_backend="fake"`
   so both roles construct stock `FakeKVManager`, `FakeKVSender` and
   `FakeKVReceiver` with `FAKE_BOOTSTRAP_HOST` (`2.2.2.2`) and no RDMA library
   or NIC. Outside that opt-in scope, stock `ServerArgs` validation remains
   untouched and still rejects `fake` on prefill.

`SglangSchedulerPump.step` unrolls `event_loop_normal_disagg_prefill` when the
scheduler runs in `DisaggregationMode.PREFILL` and
`event_loop_normal_disagg_decode` when the scheduler runs in
`DisaggregationMode.DECODE`. On decode, registered per-room handoff metadata
populates `MetadataBuffers` (`output_ids`, `cached_tokens`, `bootstrap_room`)
as requests transition from `DecodePreallocQueue` to `DecodeTransferQueue`, so
stock `_commit_transfer_to_req` and `get_new_prebuilt_batch`
(`prepare_for_prebuilt` and `process_prebuilt`) commit the bootstrap token and
prompt context length without running a prefill forward on the decode engine.

`FakeKVSender` and `FakeKVReceiver` advance zero virtual time. The parent
`SglangDisaggregatedSession` `VirtualClock` and `CORE-51` `KvHandoffPolicy`
remain the sole timing authority.

## Frozen sweep, exact relations and disabled-path parity

The concurrent native sweep crosses three pool ratios (`1P+1D`, `1P+2D`,
`2P+1D`), two prompt lengths (`8` and `16` tokens) and two offered loads
(`8,000` and `32,000` requests per second, `125,000,000` and `31,250,000` ps
interarrival), yielding `12` concurrent cells with `8` requests and `4` decode
output tokens per request under a `100,000,000` ps declared handoff.

Six prospective relations are frozen:

- `R1`: every native request enters and completes both stock
  `DisaggregationMode.PREFILL` and `DisaggregationMode.DECODE` schedulers with
  its exact stable session `request_id` (`prefill_internal_request_id ==
  decode_internal_request_id == request_id`) and matching `bootstrap_room`.
- `R2`: every native decode request executes zero `RequestPhase.PREFILL`
  forward steps on the decode worker and exactly `4` `RequestPhase.DECODE`
  steps whose `context_length` values are `L + 1, L + 2, L + 3, L + 4` for
  prompt length `L`.
- `R3`: increasing the declared constant handoff on an isolated 8-token native
  request from `100,000,000` ps to `200,000,000` ps shifts TTFT by exactly
  `+100,000,000` ps and TPOT by `0` ps, leaving prefill queue, prefill service,
  decode wait and first-decode-token service identical.
- `R4`: replacing the `100,000,000` ps constant handoff with the `TRAF-62`
  packet handoff (`400` Gbit/s, `20,000,000` ps PCIe submission, `8` rank pairs
  from the `1P+1D` placement) on both 8-token (`393,216` B) and 16-token
  (`786,432` B) isolated native requests shifts TTFT by the exact signed
  `packet_handoff_duration_ps - 100,000,000` ps (`0` ps residual) and shifts
  TPOT by `0` ps, with `786,432 == 2 * 393,216` and strictly larger packet
  handoff duration at `16` tokens than at `8` tokens.
- `R5`: at `32,000` requests per second, every pool ratio forms at least one
  genuine multi-request batch (`batch_size >= 2`) in both native prefill and
  native decode schedulers.
- `R6`: leaving `use_native_pd_connector` at its default `False` (omitted vs
  explicit `False`) preserves driver-level join records (modulo child OS PID),
  `StepRecord` streams, timestamps, prefill and decode batches, and child
  Python and `torch` random draws byte-for-byte.

## Fatal guards and refusal controls

Seven unscored fatal guards enforce provenance, accepted baseline SHA-256
digests, single parent clock authority and child process isolation, zero KV
buffer bytes in both native roles, request/handoff/token conservation, zero-ps
TTFT decomposition residual and physical latency/serialization bounds. Six
refusal controls verify fail-closed rejection of invalid flags, combined
`use_native_pd_connector=True` with `project_remote_kv_length=True`, unopted
stock SGLang `prefill` + `fake` validation, unregistered or nonpositive
`bootstrap_room` metadata, invalid disaggregation modes and direct KV tensor
buffer reads.
