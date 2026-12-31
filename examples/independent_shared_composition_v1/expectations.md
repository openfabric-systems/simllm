# Independent native engine shared-resource composition expectations

This expectations-only contract precedes the implementation and first execution
of `CORE-70` (`examples/independent_shared_composition_v1`). Its source base is
`dbb5e383c7e8badedc218a32ad97931ff775b338`; `CORE-68`
(`examples/independent_engine_completion_v1`) and `CORE-71`
(`examples/shared_kv_handoff_v1`) are completed prerequisites. The expectations
commit must be recorded before any implementation or study execution commit. No
GPU or model weights are allocated, and `calibration_claim` is `false`.

## Physical model and preservation boundary

`CORE-68` established independent whole-engine completion over one `VirtualClock`
for isolated intra-node declared fluid collectives and single-sequence
synchronous `vLLM 0.27.1` scheduling. `CORE-71` added shared packetized
key/value-cache transfer timing over a tensor-free connector. `CORE-70` extends
that independent engine completion envelope across four previously excluded
surfaces when explicitly opted in via `IndependentCompositionPolicy`, while
preserving `CORE-68`'s default rejections (`composition=None`) and serialized
compatibility path byte-for-byte:

1. **Shared collective fabric and shared peer-packet timing authorities joined to
   the engine due event:** Multiple overlapping engines share one persistent
   native `FlowSession` (`SharedCollectiveFabricRuntime`,
   `simllm-shared-collective-fabric-v1` over `htsim_rnic --flow-session`) or one
   persistent physical peer-packet calendar (`SharedPeerPacketRuntime`,
   `simllm-shared-peer-packet-v1` over `GpuPeerPacketSession` and
   `NvlinkCausalEngine`). An engine step executes its ordered execution-graph
   artifacts incrementally on the shared event loop. While collective flows or
   peer flits are in flight, the pending engine receipt carries no guessed
   completion timestamp (`completed_at_ps is None`). If a second engine injects
   contending traffic mid-flight after the first engine's collective has already
   entered the shared fabric or switch, packet or flit queueing shifts the first
   engine's completion dynamically (late completion). Shared contention is never
   prepriced as an isolated constant.
2. **Collective registration visibility and critical-path request-metric
   reduction:** `CollectiveRegistrationModel` (`nccl-channel-registration-v1`,
   `20,000,000 ps` per `(communicator, generation, channel, buffer)` identity)
   and `SharedCollectiveRegistrationAuthority` serialize registration ahead of a
   collective's release. An in-flight registration `[t_0, t_0 + R]` is not
   visibly registered until `t_0 + R`: a concurrent step reaching that identity
   at `t_1 < t_0 + R` waits `t_0 + R - t_1` for visibility without double
   charging, and `sink.collective_registration_outcomes` publishes only at the
   engine step's due retirement. `HtsimRequestMetricReducer` consumes the
   realized step result, `StepLocalityOutcome`, and optional
   `PacketStepBreakdown` at due retirement so `StepResult.request_metrics` and
   `MediumAttribution` partition realized `TTFT` and `TPOT` across `queue_ps`,
   `kernel_ps`, `nvlink_ps`, `fabric_ps`, `co_critical_ps`,
   `collective_base_ps`, and `collective_registration_ps` with `0 ps` residual.
3. **Native producer-buffer retention during shared modeled KV transfer:**
   When `retain_producer_kv_blocks=True` is paired with `PendingKvHandoffPolicy`,
   `SimPdConnector.request_finished` returns `delay_free_blocks=True` so stock
   `vLLM 0.27.1` `Scheduler._free_request` retains the producer request's
   `BlockPool` blocks (`ref_cnt == 1`, absent from `free_block_queue`) while its
   `PendingKvHandoff` shards traverse the shared packet session. Only when the
   all-shard `KvHandoffJoin` completes at `C_join` does `SimPdConnector` emit
   `KVConnectorOutput(finished_sending=...)` into a native zero-service release
   step, invoking `Scheduler._update_from_kv_xfer_finished` to free the retained
   blocks at `C_join`. Under tight producer block capacity, waiting prefill
   requests experience genuine native `BlockPool` backpressure until `C_join`.
4. **Explicitly admitted multi-sequence, joined replay, paced virtual-delta, and
   framework-owned request/parallel extensions:** Opting in admits
   `max_num_seqs >= 1` (plus `enable_chunked_prefill` and
   `enable_prefix_caching`), `ReplayTokenSource` (`allow_replay=True`, keeping
   `replay.snapshot()` unmutated until due retirement), `mode="paced"`
   (`allow_paced=True`, sleeping shared `EngineStepRuntime` virtual-clock deltas
   rather than summing overlapping engine latencies), and `SimExecutor`-owned
   request/parallel fields (`data_parallel_size`, `pooling_params`,
   `mm_features`, `prompt_embeds`, `lora_request`, `resumable`) under
   `PINNED_VLLM_VERSION == "0.27.1"`, while routing `VLLM-8` (structured output,
   speculative decoding) and `VLLM-10` (`pipeline_parallel_size > 1`,
   `async_scheduling`) to their exact framework-owner refusals before native
   scheduling mutates state.

## Evidence classes

Fatal guards (`8`), exact closed-form oracles (`6`), prospective behavioral
instances (`16` across `4` families), and refusal/corruption controls (`10`) are
kept in strictly separate classes. Guards, exact oracles, and refusal controls
never inflate the behavioral denominator, and a single fatal guard violation
makes the run `VOID` with a null behavioral score.

### Fatal guards (`G1`-`G8`)

- `G1`: Pre-registration commit is an ancestor of `HEAD`, and `expectations.json`
  and `expectations.md` match their frozen git blobs by SHA-256.
- `G2`: All seven tracked prerequisite artifacts (`CORE-58`, `CORE-68`,
  `CORE-71`, and prompt trace) match their frozen SHA-256 digests, and
  `composition=None` preserves `CORE-68` rejections and serialized/independent
  `to_comparison_json()` outputs exactly.
- `G3`: Live runs execute real in-process `vLLM 0.27.1` (`InprocClient`, Granite
  `config.json` SHA-256 `ca4bb3a5c1bdef988ab413e0d731640446da65316e4ed16de3666cd96ecc3a0b`)
  with `CUDA` uninitialized and real `htsim_rnic --flow-session` reporting
  effective hardware SHA-256
  `252f6a502fe8f0ced3b8848a924a03f27a53acaa9123eea4b692ef7e71c668ae` at pinned
  backend commit `6efec16c54595e8905d37eb45ed9fc9fd7650be2`.
- `G4`: `EngineStepRuntime` is the sole public clock writer; at every pre-due
  checkpoint, `executor.step_results`, `sink.outcomes`,
  `sink.locality_outcomes`, `sink.collective_registration_outcomes`,
  `sink.packet_breakdowns`, `reducer.metrics`, and `replay.snapshot()` show zero
  early publications.
- `G5`: Exact byte, flow, packet, request, token, and critical-path attribution
  conservation holds across every cell (`2 * (W - 1) * P` directed ring bytes per
  collective, `0` active extents in `PacketPortLedger` after drain, and `0 ps`
  residual on `DisaggregatedRequestTimeline` and `MediumAttribution` sums).
- `G6`: Native producer-buffer retention holds exact `BlockPool` block IDs at
  `ref_cnt == 1` (absent from `free_block_queue`) across `[Cp, C_join)` and
  releases them through `Scheduler._update_from_kv_xfer_finished` at `C_join`
  with `0` leaked blocks at session teardown.
- `G7`: Dynamic shared steps hold `completed_at_ps is None` while shared fabric
  flows or peer-packet flits remain in flight, resolving only when the final
  artifact completes.
- `G8`: Entire campaign finishes within `600 s` wall time and `16 GiB` RSS.

### Exact closed-form oracles (`E1`-`E6`)

- `E1` (`composition=None` baseline): `2P2D` Granite `TP=8` (`2` simultaneous
  `8`-token requests, `100 us` handoff) yields `prefill = 95,424,000 ps`,
  `decode = 77,952,000 ps`, `TTFT = 273,376,000 ps`, `TPOT = 77,952,000 ps`, and
  independent makespan `507,232,000 ps` at `0 ps` residual.
- `E2` (disjoint shared collective fabric isolation): Two overlapping `1`-layer
  `TP=4` engines (`hidden_size = 1024`, `dtype_bytes = 2`) on disjoint
  `SharedCollectiveFabricRuntime` endpoints `(0..3)` and `(4..7)` over `rnic-nn`
  match isolated `6 * ((n + 1) * q + p)` per-collective fabric durations at
  `0 ps` residual across `M in {8, 16, 32}` (`n in {1, 2, 4}` full `4,096 B`
  packets per hop, `48` flows / `{196,608, 393,216, 786,432}` directed bytes per
  engine) and `rate in {200G, 400G}` (`{13,996,800, 14,995,200, 16,992,000} ps`
  at `200G`; `{12,998,400, 13,497,600, 14,496,000} ps` at `400G`).
- `E3` (collective registration visibility and reducer): Under
  `nccl-channel-registration-v1` (`1` channel, `20,000,000 ps` per identity),
  first-step registration adds `+40,000,000 ps` (`1`-layer, `2` sites) and
  `+960,000,000 ps` (`24`-layer live Granite, `48` sites) to Step 0,
  `MediumAttribution.collective_registration_ps`, and `TTFT`, and `0 ps` to
  subsequent decode steps and `TPOT`; a concurrent step reaching an in-flight
  `[0, 20,000,000]` registration at `15,000,000 ps` waits exact `5,000,000 ps`
  until visibility at `20,000,000 ps`.
- `E4` (native producer-buffer retention backpressure): On `1P2D` Granite
  `TP=8` (`max_model_len = 32`, `prefill_num_gpu_blocks_override = 2` leaving
  `1` usable `16`-token block after `null_block`, `2` simultaneous requests
  `r0, r1` at `t = 0`), enabling `retain_producer_kv_blocks=True` shifts `r1`'s
  `prefill_eligible_at_ps` from `Cp` (`95,424,000` or `114,936,000 ps`) to `r0`'s
  exact `KvHandoffJoin` timestamp `C_0` (`119,587,200 ps` at `8` tok / `200G`,
  `118,505,600 ps` at `8` tok / `400G`, `141,096,000 ps` at `16` tok / `200G`,
  `139,016,000 ps` at `16` tok / `400G`), shifting `r1` `TTFT` by exact
  `{24,163,200, 23,081,600, 26,160,000, 24,080,000} ps` while ample prefill
  capacity (`64` blocks) incurs `0 ps` stall (`r1` `prefill_eligible_at_ps == 95,424,000 ps`).
- `E5` (multi-sequence, joined replay, and paced virtual-delta): On `1P1D`
  Granite `TP=8` with `4` simultaneous `8`-token requests and `100 us` handoff,
  `max_num_seqs in {1, 2, 4}` yields exact last completions
  `{1,442,656,000, 860,248,000, 595,480,000} ps`; joined replay with `r0`
  stopping after `1` token `[38]` vs `4` baseline tokens reduces queued `r1`
  `TTFT` by exact `3 * 77,952,000 = 233,856,000 ps`; paced overlapping engines
  sleep exact shared virtual-clock delta `max_completion_ps < sum_latencies_ps`.
- `E6` (shared peer-packet isolation): Disjoint `TP=4` engines `(0..3)` and
  `(4..7)` on an uncongested `8`-GPU switched `SharedPeerPacketRuntime` match
  isolated single-engine durations at `0 ps` residual with `0` active extents
  after drain and `0 ps` `HtsimRequestMetricReducer` `nvlink_ps` residual.

### Prospective behavioral families (`16` instances)

- `B1` (`6` instances, overlapping-engine shared collective fabric load and
  message-size sweep): Across `1 < 2 < 3` co-resident `TP=4` engines sharing `4`
  host NIC endpoints on `SharedCollectiveFabricRuntime` (`rnic-nn`), message
  tokens `M in {8, 16, 32}` (`1, 2, 4` full packets per ring hop), and rates
  `{200G, 400G}`:
  - `B1.1` & `B1.2` (load scaling at `400G` and `200G` across all three message
    sizes, plus live `24`-layer Granite `vLLM 0.27.1` `load=1 < load=2`):
    `fabric_phase_service_ps` and request `TTFT` and `TPOT` strictly increase with
    overlapping engine load `T(1) < T(2) < T(3)`.
  - `B1.3` & `B1.4` (message-size scaling `M = 8 < 16 < 32` under `load = 2` at
    `400G` and `200G`): `fabric_phase_service_ps`, `MediumAttribution.fabric_ps`,
    and `TTFT` and `TPOT` strictly increase with payload size.
  - `B1.5` (rate scaling `200G > 400G` across all `load in {1, 2, 3}` and
    `M in {8, 16, 32}`): `200G` produces strictly larger `fabric_phase_service_ps`
    and `TTFT` and `TPOT` than `400G`, with `MediumAttribution.fabric_ps` tracking
    the step makespan shift to `0 ps`.
  - `B1.6` (mid-flight arrival late completion): Engine 1 arriving strictly
    after Engine 0's first collective flows have been injected into `FlowSession`
    (`t_arr_1 > compute_ps`) delays Engine 0's due completion strictly beyond its
    isolated completion (`T_0_midflight > T_0_isolated`), proving dynamic
    non-prepriced contention.
- `B2` (`4` instances, overlapping-engine shared peer-packet contention and
  message-size sweep): On `SharedPeerPacketRuntime` over an `8`-GPU switched
  NVLink domain with finite switch crossbar / shared port contention:
  - `B2.1`: Overlapping `2`-engine contention strictly increases
    `nvlink_service_ps` and `MediumAttribution.nvlink_ps` over `1`-engine
    execution (`T_contended > T_isolated`), including live `vLLM 0.27.1`
    `TTFT` and `TPOT` increase.
  - `B2.2`: Mid-flight second-engine peer injection after first-engine flit
    admission produces genuine late completion on Engine 0
    (`T_0_midflight > T_0_isolated`).
  - `B2.3`: Quadrupling collective payload (`M = 8 -> 32`, `16 KiB -> 64 KiB`)
    strictly increases contended `nvlink_service_ps` and `TTFT` and `TPOT`.
  - `B2.4`: Halving switch/link service rate strictly increases contended
    `nvlink_service_ps` and `MediumAttribution.nvlink_ps` while leaving
    `kernel_ps` invariant.
- `B3` (`4` instances, native producer-buffer retention live `TTFT` effect):
  - `B3.1`: Under tight prefill `BlockPool` (`2` blocks), enabling native
    producer-buffer retention strictly delays `r1`'s `prefill_eligible_at_ps` and
    `TTFT` relative to both unretained tight (`CORE-71`) and retained ample (`64`
    blocks) controls (`TTFT_tight_retained > TTFT_tight_unretained == TTFT_ample_retained`).
  - `B3.2`: Slowing shared KV link rate from `400G` to `200G` under tight
    producer retention strictly increases `r1`'s producer-buffer stall and
    `TTFT` (`TTFT_200g > TTFT_400g`).
  - `B3.3`: Doubling prompt length from `8` to `16` tokens (`12 -> 24` packets
    per shard) under tight producer retention strictly increases `r1`'s
    producer-buffer backpressure stall (`stall_16 > stall_8`).
  - `B3.4`: Destination-port sharing (`1` shared decode engine vs `2` disjoint
    decode engines) under tight producer retention strictly increases `r0`'s
    `KvHandoffJoin` duration and thereby delays `r2`'s prefill block release and
    `prefill_eligible_at_ps` on the producer pool.
- `B4` (`2` instances, multi-sequence and joined replay live serving effect):
  - `B4.1`: Increasing `max_num_seqs` across `1 < 2 < 4` on `1P1D` independent
    native serving (`4` simultaneous `8`-token requests) strictly reduces cell
    makespan (`1,442,656,000 > 860,248,000 > 595,480,000 ps`) and queued tail
    `TTFT`, and independent `max_num_seqs = 2` finishes strictly earlier than
    serialized `max_num_seqs = 2` (`860,248,000 < 875,184,000 ps`).
  - `B4.2`: Joined variable-length token replay (`r0` early stop at `1` token vs
    `4`-token fabricated baseline) strictly reduces queued `r1` decode admission
    wait and `TTFT` while conserving exact oracle token IDs.

### Refusal and corruption controls (`R1`-`R10`)

All ten controls (`R1`-`R10` in `expectations.json`) must fail closed before
native scheduler mutation or publication, leaving `0` leaked child processes and
`0` partial `StepResult` or `RequestMetric` rows.
