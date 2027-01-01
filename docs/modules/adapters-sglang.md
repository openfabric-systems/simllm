# simllm.adapters.sglang

SGLang frontend adapter, pinned to SGLang main commit **bfeae4e**
(2026-08-24; SGLang moves fast, so the pin is a commit, not a release). The
seam is the TP worker, installed without a fork through SGLang's plugin
framework.

## Interface

Simulated execution (`simllm/adapters/sglang/worker.py`):

```
SIMLLM_SGLANG_ENABLE=1 SIMLLM_SGLANG_MODE=virtual SIMLLM_SGLANG_GPU=b100 \
SIMLLM_SGLANG_STEP_RECORDS="${SIMLLM_DATA_ROOT:?configure SIMLLM_DATA_ROOT}/simllm/steps.jsonl" \
python -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B \
    --disable-overlap-schedule --max-total-tokens 32768
```

Selection: simllm declares a `sglang.srt.plugins` entry point
(pyproject.toml). SGLang runs it in `run_scheduler_process` before the
`Scheduler` is constructed, and it applies a `REPLACE` hook on
`Scheduler.init_tp_model_worker`, the exact construction point where SGLang
swaps in its own MLX worker. Two gates keep it inert by default: the plugin
is a no-op unless `SIMLLM_SGLANG_ENABLE=1` (SGLang loads every discovered
plugin when its `SGLANG_PLUGINS` allowlist is unset, so an installed simllm
must never hijack a real run), and `SGLANG_PLUGINS=simllm` works as an
additional opt-in. In-process drivers call
`simllm.adapters.sglang.install()` instead.

`SimTpModelWorker` subclasses SGLang's `TpModelWorker` (all scheduler
bookkeeping inherited, the MLX-worker pattern) and

- replaces the model runner with `SimModelRunnerStub`, which loads no
  weights and allocates no KV tensors: `ModelRunner.__init__` still runs
  for real (device selection, `init_torch_distributed`, the
  `forward_stream` the scheduler adopts), while `initialize` fabricates
  CPU-resident `ReqToTokenPool` / `TokenToKVPoolAllocator` pools around a
  bufferless KV cache. Pool sizing honors `--max-total-tokens` (falling
  back to the model context length) and `--max-running-requests`, so KV
  pressure, radix eviction and retraction respond exactly as in
  production. Unlike SGLang's own MLX stub it also sets
  `full_max_total_num_tokens` / `swa_max_total_num_tokens` (the base
  worker's `get_tokens_per_layer_info` reads them unconditionally);
- fabricates one `GenerationBatchResult` per `forward_batch_generation`:
  `LogitsProcessorOutput(next_token_logits=None)` plus `next_token_ids` as
  an int64 tensor of one mid-vocabulary token per request, on the batch
  device. Both halves are load-bearing at the pinned commit: the
  scheduler's FutureMap relay checks `isinstance(..., torch.Tensor)` and
  writes into a scheduler-device buffer without a device cast, so a list
  or a wrong-device tensor corrupts the next decode step silently;
- translates each batch into a `simllm.core.StepRecord` via a pure
  observation layer (`observe_schedule_batch` reads `reqs`,
  `forward_mode`, `extend_lens`, `seq_lens_cpu`, `decoding_reqs` and
  `Req.cached_tokens` with getattr, so stubs exercise it without SGLang).
  Phases: extend rows are PREFILL, decode batches and the mixed-batch rows
  listed in `decoding_reqs` are DECODE (their `prefix_lens` entries are
  synthetic and never read as radix hits). The admission-time radix hit
  (`Req.cached_tokens`, final by forward time) is reported once, on the
  request's first prefill record; a decode row never consumes that
  one-time report, so a retracted request that resumes as a prefill still
  reports its hit. Each record also carries the exact sampled count and the
  identity of the rows SGLang consumes a generated token from: an extend or
  mixed row counts only when its in-flight middle chunks are drained and it
  is neither finished nor retracted, and every decode row counts. Both fields
  are emitted together, because a count alone is refused as ambiguous
  whenever the sampling rows are not exactly the scheduled decode set, which
  two concurrent prefills violate. `SIMLLM_SGLANG_SAMPLE_IDENTITY=0` is the
  explicit compatibility path: both fields stay absent, every consumer reads
  the whole scheduled batch as sampled, and the records are byte-identical to
  the pre-SGL-12 stream. Step latency comes from the shared
  `simllm.compute` roofline (`ModelDims` built by
  `model_dims_from_sglang`, geometry fallbacks warned and stamped on
  `defaulted_fields`); a sink that returns a `StepResult` overrides the
  estimate, and records stream to the `SIMLLM_SGLANG_STEP_RECORDS` JSONL
  as each step completes (schema-tagged, shared with the vLLM adapter);
- refuses what the fabricated token would silently corrupt: a batch with
  `return_logprob` raises (SGLang dereferences
  `logits_output.next_token_logprobs` unguarded at the pinned commit, so a
  fabricated `None` would crash mid-batch anyway, only later and less
  clearly). Speculative decoding never reaches this worker: the scheduler
  only routes `spec_algorithm.is_none()` runs through the plain TP worker.

Timing has the same two modes as the vLLM adapter: `paced` (sleep the
simulated latency) and `virtual` (return immediately). Objects (a provider,
a host model, a sink, or an explicit per-rank `ModelDims` via `dims=`) go
through `configure()`, which reaches the worker when the scheduler runs in
this process and refuses disagreeing `SimWorkerConfig.model_dims_override` or
`step_sink.dims` selections before running a step. `reset_configuration()`
clears every hook and is the boundary between independent in-process runs, with
the same semantics as the vLLM adapter's: without it a multi-cell driver leaks
one cell's sink, device, geometry or replay configuration into the next.

Per-step host cost is chosen through `select_sglang_host_model`
(`simllm/adapters/sglang/host.py`). It resolves a profile name (`ideal`,
`turing-cuda-graph`, `turing-eager-host`) and a launch count into the three
objects that must travel together: the `HostInitiationModel`, the
`gtx1660-ti-sm75` device key its calibrated constants demand, and a provider
pinned to the accepted `b100` compute envelope so the device key can move
without the compute moving with it. The two consumers spell the provider
differently, so there are two accessors and not one: `worker_overrides()`
carries `configure`'s `compute_provider` and `sink_overrides()` carries
`HtsimStepSinkConfig`'s `provider`. Splatting either one into the other's
consumer raises `TypeError`, and a test pins both spellings against the real
signatures. `ideal` is the default and returns exactly
what a study built by hand before this seam existed, which is what keeps every
accepted artifact identical. A calibrated selection carries
`SGLANG_HOST_TRANSFER_DISCLOSURE`, because none of its constants was measured
on SGLang: the per-launch point is a GTX 1660 Ti capture from
`examples/host_step_cost_v1`, and compute stays on `b100`. The launch count
defaults to `SGLANG_TRANSFERRED_LAUNCH_COUNTS`, which is a study convention
rather than a per-class measurement: `examples/compute_fidelity_v1` enumerated
one eager decode step from vLLM 0.26.0 sources and froze its minimum and
maximum as the bracket `[440, 567]`, both endpoints apply to both launch
classes, and pairing 440 with CUDA graphs and 567 with eager launching only
reproduces the composed vLLM study's two headline cells. SGL-24 owns the
SGLang-side count that would replace the borrowed bracket. Every enabled row is
a disclosed three-source device hybrid and never a calibration.

Token serving has two paths. The default fabricates one mid-vocabulary token
for every row. `SIMLLM_SGLANG_REPLAY_RUN` instead names a joined pre-play
replay run, and `SglReplayTokenSource` then verifies the trace against its
recorded digest, requires each request to enter SGLang with
`max_new_tokens` equal to its oracle length, refuses stop strings, stop
regexes, an oracle token that would match a stop or EOS id before the last
position, structured output, speculative batches and logprob batches, and
serves each request's predefined token at the output index the scheduler
itself reports (`len(Req.output_ids)` at forward time). A mid-prompt chunk,
whose token SGLang discards, keeps the fabricated token and does not move the
oracle index. With no replay run configured the fabricated path is unchanged.

Completion visibility: the worker never sees finish decisions (EOS and
`max_new_tokens` are applied in `process_batch_result` after the forward
returns) and there is no drain step at this seam, so
`finished_request_ids` is always empty and a record consumer infers a
request's completion from the last record that schedules it, the same
convention as the vLLM adapter's in-process path.

In-process driving (`simllm/adapters/sglang/pump.py`) is what makes
`configure()` reachable at all. SGLang builds its `Scheduler` inside an
`mp.Process` and loads plugins in `run_scheduler_process`, so hooks set in a
parent process never reach the worker. `build_in_process_scheduler` removes
the boundary instead of reaching across it: it constructs the pinned
`Scheduler` in the calling process after `install()` and `configure(...)`
have run, mirroring `run_scheduler_process` minus the parts that only make
sense in a child (`publish(server_args, role="scheduler")` is required,
because the constructor reads the process-global config bags; the
parent-death watchdog and the process-title rewrite are not applied). SGLang
carries its own in-tree precedent for this in `srt/ray/scheduler_actor.py`.
`SglangSchedulerPump` then unrolls the body of `event_loop_normal` into one
synchronous `step()`: plan, run and settle a batch when the plan carries
one, call the scheduler's idle handler when it does not, publish
`last_batch`, all under `torch.no_grad()` because the real loop is decorated
`@DynamicGradMode()`, and with `cur_batch_for_debug` assigned because the
watchdog reads it. Ingress is the caller's own list through
`process_input_requests`, so an arrival gate on the worker's `VirtualClock`
decides when a request enters and the framework alone decides what to run. For
multi-rank tensor parallelism (`tp_size > 1`), `SglangTpCohortPump` launches
`tp_size` real `gloo`-joined SGLang scheduler and worker processes driven in
lockstep from rank 0 with synchronized pre-step virtual clocks, and
`SimWorkerConfig.require_tp_shard_match` (also wired through `configure(...)`,
`build_in_process_scheduler(...)` and `SIMLLM_SGLANG_REQUIRE_TP_SHARD_MATCH`)
fails closed whenever the executed `tp_size` or per-rank `ModelDims` disagrees
with the sink's declared `tp_ranks`.

The pump's only mutation of scheduler state is the egress socket. Generation
results leave through `scheduler.output_streamer.send_to_detokenizer`, a
`SenderWrapper` around a `zmq.PUSH` socket with no listener in this
configuration; the pump replaces that one object with
`SchedulerOutputCollector` and reads finished requests, their finish reason,
their token counts, their radix hit, their retraction count, and (via
`read_output_token_ids` / `pump.emitted_token_ids`) their streamed
`output_ids` token slices out of the
payloads, while `build_in_process_scheduler` optionally forwards
`enable_mixed_chunk` so chunked prefills can co-schedule with running decodes.
That is the completion signal the worker seam cannot report.
`attach_output_collector=False` is the exact off path and mutates nothing.
The pump admits chunked prefill on the default record path and refuses it only
on the compatibility stream. `chunked_prefill_refusal` is that gate: SGL-12
made every record carry `num_sampled` and `sampled_request_ids`, so a
mid-prompt extend row is excluded from the sampled set, while
`SIMLLM_SGLANG_SAMPLE_IDENTITY=0` restores the pre-SGL-12 stream in which every
scheduled row is read as having produced a token and a mid-prompt chunk would
be scored as a generated token. The gate reads that state through
`active_sample_identity`, whose authority is the constructed worker: the
scheduler builds the worker before the gate runs and the worker latches
`sample_identity` into its translator, so a later `configure` call or
environment change never reaches it, and the hook-or-environment derivation is
the fallback used only when no worker exists yet. Admitting chunked prefill is not a blanket safety certificate: the sampled-row
rule behind it is confirmed against a live in-process SGLang `Scheduler` across
chunked prefill, `MIXED` batches, and KV-pressure decode retraction (`SGL-22`,
[examples/sglang_live_sampled_rows_v1/RESULTS.md](../../examples/sglang_live_sampled_rows_v1/RESULTS.md)),
while hazards outside that rule remain outside what the gate inspects. The
module imports without SGLang and without torch, and its ordering contract is
tested against a stub scheduler.

RadixCache prefix matching, eviction and the token/request pool accounting
are scheduler-side index bookkeeping and stay real, so radix hit rates and
vRAM pressure respond to the workload exactly as in production. With
`--page-size` above one the worker takes SGLang's own allocator of pages
(`paged_pool.py`). That allocator computes its slots with a kernel on the GPU, and the
worker, which has none, uses the plain form of the same arithmetic that SGLang keeps
beside it. Earlier versions gave out single slots for every page size.

The KV cache by layers (`simllm/adapters/sglang/layer_kv.py`): by default the kernels of
a step contain the reads of the KV cache, and nothing contains its writes.
`SIMLLM_SGLANG_KV_SERVICE=per-layer` makes `SimTpModelWorker` report both, as
[the vLLM adapter](adapters-vllm.md) does: every layer has one write of the new tokens and
one read of the whole context for each request of a step. What the scheduler did to its
slots comes before them. `SglangKvStream` (`kv_stream.py`) stands around the methods of
the allocator, the radix tree and the request pool, and every call that changes something
becomes operations with the pages that these objects name:

| The scheduler | Operations |
|---|---|
| gives a request a row | `BIND_PREFIX` for what the tree has of its text, with `TOUCH` or `RETAIN` |
| evicts a leaf of the tree | `EVICT` |
| places new tokens | `RESERVE` and `ALLOCATE` for new pages, `WRITE` for the tokens |
| finds in the tree what a request has just computed | `RELEASE` and `FREE` for the copy, `TOUCH` or `RETAIN` for the pages of the tree |
| takes the slots of a request away | `RELEASE`, and `FREE` for the pages that the tree does not keep |
| retracts a request | the same, and `RECOMPUTE` |

Each operation has the tokens, the number of users of its pages and a cause. A block of
the pool is a page of SGLang, so by default it is a single token:

```python
rate_bps = round(0.7 * gpu.mem_bandwidth * 8)  # the memory rate of the roofline
pool = KvPoolSpec(
    pool_id="kv",
    block_bytes=page_size * layer_token_kv_bytes(dims) * dims.num_layers,
    block_tokens=page_size,
    capacity_blocks=max_total_tokens // page_size,
    num_layers=dims.num_layers,
)
configure(
    step_sink=DeviceRuntimeStepSink(
        SerialStepLowererConfig(
            dims=dims, gpu=gpu, tp_ranks=(0,), kv_service_rate_bps=rate_bps
        ),
        runtime=CoarseDeviceRuntime(
            CoarseDeviceProfile(hbm_rate_bps=rate_bps), kv_pools=(pool,)
        ),
        kv_statistics=KvStatistics(pool),
    ),
    config=SimWorkerConfig(kv_service="per-layer"),
)
```

The engine needs `--disable-overlap-schedule` and nothing else. After each step the pool
in the runtime must hold as many live and as many reclaimable blocks as the engine's own.
Requests give their slots back after their last step, and the next step brings that to the
sink; `worker.drain()` does it at the end of a run. `kv_statistics` is optional and works
as for vLLM. The observer tells it which waiting requests found no slots. SGLang drops a
waiting request without a word to its KV cache when its client gives up, so such a request
counts as waiting until the end of the run. One worker on one GPU is covered, and SGL-39
lists what is refused. Without the setting nothing stands around the scheduler's methods.
[The study](../../examples/sglang_kv_lifecycle_cases_v1/RESULTS.md) compares the cache
with that of vLLM for the same requests.

The geometry reader accepts strict single-GPU routed-MoE projections for
Granite MoE, Mixtral, Qwen3 MoE, Qwen2 MoE, GLM-4.5 and ERNIE 4.5. It maps global
routed experts, top-k, per-expert width, and resident experts into `ModelDims`; the
shared compute provider then uses top-k for active FLOPs and resident experts for
weight bytes. The last three have a shared expert, and the last two dense layers, so
they get [`MixedModelDims`](compute.md) by the rule of their own class
([results](../../examples/mixed_moe_layers_v1/RESULTS.md)). SGLang's Qwen classes
route every layer whatever the configuration says, and a configuration that asks for
dense ones is refused. Any MoE sentinel on an unknown family, a mechanism that the
class does not read, MLA, or TP/EP/MoE-DP greater than one fails before a dense
estimate can be produced (SGL-18). Quantized MoE weights
also fail until their element width is sourced explicitly. Dense geometry and
its loud fallback behavior are unchanged. Separately,
`moe_activation_precision_from_sglang` resolves directional MoE all-to-all
activation widths from SGLang `model_config` and `server_args` (`deepep`,
`mooncake` and `nixl` yielding `MoeActivationPrecision(1, 2)` under FP8 or
`(2, 2)` under `deepep_dispatcher_output_dtype="bf16"` /
`SGLANG_DEEPEP_BF16_DISPATCH=1`; `mori` yielding `(1, 2)` by default and
`(1, 1)` when low-precision combine is explicitly enabled via
`SGLANG_MORI_COMBINE_DTYPE=fp8|fp8_direct_cast` or `SGLANG_MORI_FP8_COMB=1`;
sub-byte `fp4`/`nvfp4` and unknown dtypes rejected fail-closed; `none` or
`directional_moe_precision=False` returning `None`) and `SimTpModelWorker`
binds a non-null precision to `MoePrecisionStepSink` sinks.

External workload driving (`simllm/adapters/sglang/client.py`) is a separate
standard-library surface. `sglang_generate_payload` maps one immutable
workload request to the pinned native streaming `/generate` schema.
`SglangOpenLoopDriver` paces every request against one monotonic origin while
prior requests remain in flight, and `SglangHttpSubmitter` records cumulative
streamed-token visibility. Client submission lateness stays separate from
TTFT and from simulated framework queueing. No SGLang import or GPU is needed
for payload, pacing, chunk, or metric tests. The standard-library transport is
bounded to 64 requests by default and rejects a larger plan unless the caller
explicitly provisions one response-drain thread per request; larger studies
need a selector or async transport so delayed reads do not distort visibility.
SGL-4's offered-load HTTP campaign owns that scalable transport requirement.

Simulated communication (`simllm/adapters/sglang/communicator.py`) is a
separate opt-in. `SIMLLM_SGLANG_COMMUNICATOR_TP_SIZE` binds one logical TP
group to `SimModelRunnerStub`; `SIMLLM_SGLANG_COMMUNICATOR_EVENTS` optionally
streams its immutable events from the scheduler process. The public surface
mirrors the pinned SGLang `all_reduce`, `all_gather`, `broadcast`, `send`, and
`recv` signatures, including SGLang's caller-owned
`all_gather(..., output_tensor_list=...)` form. It subclasses the unchanged
VLLM-14 torch-optional base, so both adapters share shape values, the
historical event schema, `CollectiveWork`, and the COMP-15 compatibility
stack.

The event sidecar truncates its target on first append so stale events cannot
mix with a new run. Only one stream instance may reach first append for a
resolved path in one process; a second instance raises before truncation. This
is stricter than silent multi-writer append and preserves a single event-order
authority per sidecar.

Each nonempty simulated model step currently observes one fixed 4,096-byte TP
all-reduce before compute settlement. The observation and all nested stack
events read the step's starting virtual time without advancing it. No
communication service time, runtime projection, `CompletionEvent`, or
`StepResult` contribution exists in this slice. With the TP-size flag absent,
no group or event sidecar is created and `observe_tp_step` is the identity
bypass.

## Status

The pure surfaces (batch observation for extend/decode/mixed/idle, the
report-once radix-hit translation, the SGLang geometry reader, the config)
are unit-tested without importing SGLang in `tests/test_adapters_sglang.py`.
The worker, runner stub and plugin hook are validated by a live end-to-end
run: on 2026-08-04 a real SGLang at pinned commit `8f2a3ad`, installed as an
editable fresh clone in a machine-local environment whose resolved historical
path is intentionally omitted, ran the offline `Engine` on the CPU engine
(`device="cpu"`, torch_native attention selection, gloo process groups,
`SGLANG_BUILD_RUST_EXTS=none`) with the plugin active via its entry point:
the scheduler subprocess constructed `SimTpModelWorker`, three requests generated 8
fabricated tokens each, and the streamed JSONL held 9 schema-tagged records
with exactly 3 prefill and 21 decode rows and monotonic virtual time.
RadixCache ran live (0 hits, correctly: first-contact prompts shorter than
any reusable prefix). The overlap path is out of scope for the first
iteration: run with `--disable-overlap-schedule` (nothing forces overlap
on, and PP asserts it off anyway).

For a current reproduction, `SIMLLM_SGLANG_ENV` may document a compatible
environment in local configuration, but it does not define the identity of the
recorded run.

SGL-12 is closed. Every record now carries the exact sampled count and
identity, transcribed from the pinned `process_batch_result_prefill` and
`process_batch_result_decode` rules rather than modeled, and the absent-field
stream stays selectable and byte-identical. The frozen twelve-cell study in
[examples/sglang_worker_seam_v1/RESULTS.md](../../examples/sglang_worker_seam_v1/RESULTS.md)
drove one stub batch stream per cell through the adapter seam and the shared
metric chain in both states: all 82 scored exact-oracle rows matched to the
picosecond and no fatal guard was violated. Without the fields a chunked
request's reported TTFT was the completion of its first extend step, i.e. 49.9
percent of its true TTFT with two chunks and 33.2 percent with three, and its
token count and TPOT were inflated by the mid-prompt steps. `SGL-22` then
confirmed the same rule against a running in-process SGLang `Scheduler` across
multi-chunk `EXTEND`, `MIXED` extend-plus-decode batches, and KV-pool-pressure
`retract_decode` followed by multi-chunk re-prefill
([examples/sglang_live_sampled_rows_v1/RESULTS.md](../../examples/sglang_live_sampled_rows_v1/RESULTS.md)),
with `0` per-step disagreements against `Req.output_ids` growth in
`process_batch_result` and an unchanged `sample_identity=False` compatibility
stream.

Joined pre-play token replay is implemented as `SglReplayTokenSource` with its
fabricated-token identity off path (`PLAY-7`) and is live-qualified under an
in-process SGLang `Scheduler` across both `v1` and `v2` trace schemas,
staggered `MIXED` chunked prefills, capacity-queued admission, and four live
refusal controls (`PLAY-16`,
[examples/sglang_live_replay_v1/RESULTS.md](../../examples/sglang_live_replay_v1/RESULTS.md)),
preserving a byte-identical `step-records.jsonl` stream when
`replay_run_path=None`.

The recorded smoke JSONL is exercised against the closed-loop sink as of
the M4 first slice: all 9 records load through
`simllm.core.step_records_from_jsonl` and replay through
`simllm.backends.HtsimStepSink` behind a declared tp=8 manifest, with
monotonic virtual time and every step's simulated latency above the
compute-only estimate (examples/m4/RESULTS.md check E). The live
closed-loop run of that slice used the vLLM adapter. SGL-8 closed the
remaining half: the sink seam now drives `htsim_rnic` live from a real
scheduler in one process, reported in
[examples/sglang_end_to_end_v1/RESULTS.md](../../examples/sglang_end_to_end_v1/RESULTS.md).

That slice is frozen by expectations-only commit `8907c53`. On 2026-08-13 four
requests entered a real `Scheduler` through the arrival gate on the worker's
own clock, across four fabric cells and one sink-free control, for 95 simulated
steps and 4,560 `htsim_rnic` invocations. All 11 fatal guards held, so the run
is not void; 5 of 5 scored exact relations and 4 of 4 scored behavioral
relations passed, in two classes that are never summed. Per-request TTFT and
TPOT match an independent standard-library recomputation exactly over 192
intervals, the 40,596 per-request directed-byte rows and 24,136 executed GOAL
rows agree with a recomputation straight from the trace, and the measured
per-step compute service inverts to within 0.1 percent of the hand-counted
resident weight bytes at both expert-parallel widths. The closed loop is
demonstrated rather than assumed: the framework took 26, 24 and 21 scheduler
steps at 400, 200 and 100 Gbit/s for the identical workload, while the
sink-free control took 16. This is the first SGLang run in this repository to
drive `htsim_rnic` at all, and the first routed study driven by an SGLang trace
rather than a vLLM one.

SGL-23 is closed. The chain now owns its per-step host cost instead of leaving
every study to build the zero model by hand, and the seam is frozen by
expectations-only commit `79b03da` and reported in
[examples/sglang_host_step_v1/RESULTS.md](../../examples/sglang_host_step_v1/RESULTS.md).
On 2026-08-14 the tracked nine-record SGLang smoke capture replayed through
`HtsimStepSink` in seven selector states, for 3,024 `htsim_rnic` invocations
plus 432 more for a hand-built pre-seam reference sink. All 7 fatal guards
held, so the run is not void; 63 of 63 scored exact-oracle rows and 18 of 18
scored behavioral instances passed, in two classes that are never summed. The
regime flip is one launch wide exactly where the closed form puts it: at 122
CUDA-graph launches every record records zero exposed host time and a
`represented_bound` equal to the `memory` bound its own provider reported, and
at 123 every record records `represented_bound == "host-initiation"` with a
positive exposure. That bound half was carried into the recorded rows only in
the fix round, after the first run scored the exposure half alone; the study
report states that chronology and the rerun changed no timing value. The
pre-registered warning that a fully masked calibrated cell is still not
identical to the ideal arm was confirmed: it runs 5 to 24 ns longer per step
because the two arms quantize the whole-nanosecond enclosure differently, so
`ideal` is the only exact off path. At the transferred vLLM bracket the
composed decode step is 76.44 percent (CUDA graph, 440) or 92.43 percent
(eager, 567) one transferred constant and the modeled B100 compute contributes
exactly zero, because the launch floor masks it. The fabric term is entirely
simulated packets and reproduces a hand closed form to 1 ps per collective.
Nothing in the run was measured on SGLang and no live scheduler was in the
loop: SGL-24 owns the launch count and SGL-26 owns live selection.

The SGL-11 zero-time communicator slice is frozen by expectations-only commit
`b0c5b73` and reported in
`examples/sgl_communicator_v1/RESULTS.md`. On 2026-08-10 the import-free study
passed 4/4 shape instances, 2/2 payload-scaling instances, the literal 14-name
nested stack, singleton identity, and unchanged VLLM-14 parity. A paired
offline CPU-engine run at the pinned SGLang commit produced two model steps in
both configurations. The flag-off and enabled step JSONL files were
byte-identical; only the enabled run emitted the frozen two-event TP order,
with 14 nested stack events per call and timestamps equal to the corresponding
step starts.

Post-specified integration review added a tracked LF byte fixture under
`tests/fixtures/sglang`. A CI-runnable test drives `SglStepTranslator`,
`observe_tp_step`, and `StepRecordStream` on one shared clock in both flag
states; both streams must equal the fixture exactly. SGL-12 added the sampled
count and identity to every record, so that original fixture is now the
compatibility baseline and the current default has a second fixture beside it.
The communicator flag must move neither. The pinned call-site
audit now derives every observed row from AST, and the correction supplement
in `examples/sgl_communicator_v1/RESULTS.md` identifies the actual
`output_tensor_list` callers without rewriting the frozen expectations file.

The TRAF-13 observation-aware backend handoff does not add an SGLang schedule
producer. The current communicator still emits its zero-time component event
sidecar rather than `ExecutionObservations`, and no source qualification,
runtime projection, TTFT, or TPOT relation was run for this adapter. SGL-17
owns that optional producer while preserving the current exact flag-off path.
The framework-oracle fallback is separate from the simulated worker and is
also inert by default. `SglangCpuRunner` selects the stock CPU engine,
`TpModelWorker`, `ModelRunner`, Granite model, sampler and
`return_routed_experts` response path. Observation hooks project the real
paged allocator, `RadixCache` matcher and eviction boundary, and decode
retraction decisions. SGLang's host capturer unconditionally requests pinned
memory, which initializes a CUDA pinned allocator even in its CPU engine. The
fallback substitutes an ordinary CPU tensor only for that capture buffer; it
retains every selected expert ID and does not replace model dispatch or
scheduler state. A one-request qualification reached the stock worker,
returned the selected expert IDs, observed an allocation and prefix lookup,
and wrote a strict v2 trace. The main 2026-08-12 study did not select this
fallback because the higher-fidelity vLLM CPU build qualified first. SGLang
therefore remains component evidence in
[the framework-oracle results](../../examples/framework_oracle_v1/RESULTS.md),
not part of its eight-instance behavioral headline.

The fallback's dispatch layer label now comes from SGLang. The pinned Granite
MoE block builds its router without a layer identity (`TopK(top_k=...,
renormalize=True)` at `models/granitemoe.py:65-68`) while handing the same
block's explicit `layer_id` to `FusedMoE` at `:71-79`, so the `None` reaches
SGLang's single capture gate (`layers/moe/topk.py:1829-1845`) and would index
the capture buffer at `state_capturer/base.py:38-40`. An AROUND hook on
`RoutedExpertsCapturer.create` reads the identity off the constructed model,
takes each router's own `layer_id` when a model forwards one and otherwise the
unique sibling `layer_id`, refuses any router whose resolved id disagrees with
the layer index in its registered module name, and binds the result by
`TopKConfig` identity. The gate hook substitutes that id only where SGLang
passes `None`; the capturer hook infers nothing and rejects an unlabeled
capture, which also covers models that bypass the gate
(`models/inkling_common/moe.py:450`). Provenance is `framework-layer-id`, the
same value the vLLM runner writes. With `SIMLLM_SGLANG_ORACLE_LAYER_AUDIT=1`
every capture is additionally compared against the replaced model-order
surrogate and a disagreement is fatal; the audit is off by default and adds no
sidecar row when off.

The initial SGL-16 Granite replacement was frozen by expectations-only commit
`f786510` and reported in
[examples/sglang_layer_id_v1/RESULTS.md](../../examples/sglang_layer_id_v1/RESULTS.md),
and full SGL-16 closure across the live closed-loop metric chain, a second
`sibling.layer_id` architecture (`MixtralForCausalLM`), and a strict-subset
decoder-layer MoE architecture (`Glm4MoeForCausalLM`, `first_k_dense_replace=2`,
`moe_layer_indices=(2, 3)`) is frozen by expectations-only refreeze
`4eaf06a9` and reported in
[examples/sglang_layer_id_metric_v2/RESULTS.md](../../examples/sglang_layer_id_metric_v2/RESULTS.md).
In the Granite phase, two prompt shapes and one real decode-retraction cell ran twice on a live CPU
engine at the pinned commit, once with the surrogate and once with the
framework identity. All nine frozen relation instances passed, of which 3 of 9
are genuine-risk behavioral evidence; the run is not void, every frozen fatal
guard held. The remaining six are retained as three R2 allocator-orthogonality
checks and three R3 treatment-trace validity controls. The study recorded 1,752
audited captures with zero label disagreements, byte-identical raw framework
responses, KV events and per-token dispatch rows, and one retraction of `p3` at
framework step 18 that resumed to its length cap in both phases.
The pressure probing behind that cell also established two properties of the
pinned scheduler worth recording: it clamps `max_new_tokens` to the token-pool
capacity rather than retracting a lone oversized request, and its prefill
admission reserves decode headroom, so a retraction needs more concurrent
requests than the pool can hold.

### Distance from the vLLM path

The mission names two frameworks. This is where the second one actually
stands, measured against what the vLLM path already does rather than against
this module's own task list.

- A real engine drives the schedule: partial. SGLang's real `Scheduler`,
  `RadixCache` and pools do run, and the plugin replaces only the TP worker.
  But the seam sits below the scheduler's decision record. The emitted
  `StepRecord` carries `scheduled` and nothing else; `finished_request_ids` is
  always empty and there is no preempted set, while the vLLM executor ingests
  vLLM's own `SchedulerOutput` including completions and preemptions and adds
  a drain step.
- Per-request identity reaches TTFT and TPOT: present, by the same route the
  vLLM path uses. `request_id` reaches `StepRecord`, the record now carries
  exactly which requests produced a token, and `HtsimRequestMetricReducer`
  projects the sink's own per-step outcomes into per-request TTFT and TPOT
  with the seven-component partition. `project_communicator` (SGL-13) and the
  KV service (SGL-9) also give the sink what they observed in the step, and
  the one runtime turns it into `CompletionEvent` and `StepResult`.
- Per-token routing reaches traffic: demonstrated. An SGLang v2 trace projects
  through `RoutedExperts` into `RoutedMoeSupply`, drives the per-layer MoE
  all-to-alls, is emitted as GOAL, executed by `htsim_rnic` and reaches TTFT
  and TPOT. Before SGL-8 every routed study in this repository used a vLLM
  trace.
- The observed schedule comes from the framework: partial. The KV service
  reports what the scheduler does with its slots, and when it retracts a
  request. The kernels of a step are still lowered one after the other.
  SGL-10 and SGL-17 own their observed order.

One gap is worth naming because it is not visible from the task list.
`configure()` is only reachable from an in-process scheduler driver, so a
normal `launch_server` run, where SGLang builds the worker inside its own
scheduler subprocess, still cannot install a sink and falls back to the JSONL
sidecar. The pump does not change that; it makes the in-process driver a
supported surface instead of a study-local one.

The honest summary is that SGLang is now a real frontend whose decisions reach
the reported metric on one supported path, the in-process pump, and a real
frontend whose decisions are only observed and recorded on every other path.
The routing authority the SGL-8 run consumed is the SGL-16 framework-layer-id
trace, and
[examples/sglang_layer_id_metric_v2/RESULTS.md](../../examples/sglang_layer_id_metric_v2/RESULTS.md)
subsequently closed SGL-16 end to end from `PlacementManifest` through GOAL
emission, `htsim_rnic`, `PacketStepBreakdown` `CompletionEvent` projection,
`StepResult`, and `HtsimRequestMetricReducer` request TTFT and TPOT across
Granite and Mixtral, alongside live strict-subset `Glm4MoeForCausalLM` layer
auditing against the resolved MoE sequence registered at
`RoutedExpertsCapturer.create`.

### Native COMP communicator entries (SGL-14)

`simllm.compute.nccl_stack` now exports native `ncclAllGather`, `ncclBroadcast`,
`ncclSend` and `ncclRecv` entry points alongside `ncclAllReduce`, and both the
shared base and the SGLang subclass route `all_gather` (including the
SGLang-only `all_gather(input_, output_tensor_list=...)` overload), `broadcast`,
`send` and `recv` to those entries by default (`native_stack_entries=True`),
representing zero payloads explicitly and conserving arbitrary positive byte
counts without the all-reduce ring-layout divisibility restriction
([native_communicator_entries_v1](../../examples/native_communicator_entries_v1/RESULTS.md),
closing SGL-14 and VLLM-20 while preserving the `native_stack_entries=False`
compatibility off path byte for byte and timestamp for timestamp).

The cost the SGLang communicator publishes for every mirrored collective
remains zero until runtime projection and dispatch calibration land. That is a
declared modeling choice, not a measurement and not a claim that the cost is
negligible: the named alternative is the calibrated dispatch, custom-op
routing, device-communicator selection and synchronization measurement that
SGL-15 registers, with SGL-13 projecting the result onto `CompletionEvent`,
`StepResult` and TTFT or TPOT. Until those land, any figure computed with the
SGLang communicator enabled understates communication by exactly the whole of
it.

The single-GPU MoE and workload-driver slice is frozen by expectations-only
commit `c48e785` and reported in
[examples/sglang_moe_workload_v1/RESULTS.md](../../examples/sglang_moe_workload_v1/RESULTS.md).
The import-free study retains diagnostic geometry, request-realization,
payload, and stream-reduction rows. It qualifies nothing because the frozen
run is void: its short length-trace guard contradicted the established
`TraceLengths` cycling contract. Separate import-free tests cover those seams
and native open-loop submission. No live SGLang or GPU ran, and the change does
not move the adapter onto the simulated metric chain described above. SGL-4
remains the live comparison, SGL-13 remains the missing metric-chain link
(SGL-12 has since closed), WORK-4 remains virtual server ingress, and SGL-18
owns unsupported MoE geometry and mechanisms.

The composed realistic-deployment study is frozen by expectations-only commit
`dd026c0` and reported in
[examples/sglang_composed_deployment_v1/RESULTS.md](../../examples/sglang_composed_deployment_v1/RESULTS.md).
On 2026-08-14 the live in-process chain ran the same four arrival-gated
requests through 18 cells: two declared deployments, one whose eight ranks
share a host and whose 24 attention allreduces and 48 MoE all-to-alls stay on
NVLink, and one whose eight ranks are eight hosts at 400 and 100 Gbit/s, each
under the `off`, `lower` and `upper` arms of a named fixed-cost envelope and
under the `ideal` and `turing-cuda-graph` host arms. 357 scheduler steps, 864
reduced intervals and 9,312 `htsim_rnic` runs, all of them cross-node because
an all-intra-node step invokes no backend. All 11 fatal guards held, so the run
is not void; 2 of 2 scored exact relations and 5 of 6 scored behavioral
relations passed, in classes that are never summed, and all 8 scored relations
were genuine risk. The `cross400-off-ideal` cell reproduced the accepted
SGL-8 `ep8-400g` artifact to every published digit despite a declared
placement manifest, the w14d selection seam and a different driver, which is
what makes the other 17 cells readable as changes from a known baseline. The
headline is a bracket: in the ten cells whose arm charges a nonzero surcharge,
70.6 to 95.3 percent of the upper median step is one per-collective constant
never measured on this chain, 57.6 to 95.3 percent per individual step, and
moving from `off` to `upper` multiplies summed TTFT by 4.95x to 37.1x. Two of
the twelve enabled cells charge nothing for it, because the intra-node `lower`
arm resolves to a zero surcharge and moves only the NVLink endpoint rate. B4 failed on its declared-risky half, the clause that the live TTFT
sensitivity to link rate falls as the arm constant grows: it holds on the
per-step quantity the closed form governs under both hosts and breaks on the
live one under `turing`, because at the `off` arm the 100 Gbit/s cell runs 17
steps against the 400 Gbit/s cell's 19 and the extra batching removes more
queueing than the slower link adds. The intra-node against cross-node ordering
is undetermined: matched by arm name the intra-node deployment looks cheaper
everywhere, but the two envelopes do not share arms, and matched on the
per-collective constant the ratio brackets one and inverts at 30,128,029 ps
because the corrected inventory makes the intra-node cell pay 72 surcharges
per step against 48. Nothing was calibrated and nothing was closed. TRAF-42
registers the fixed-cost surface's fabric-shaped self-description. That
composed matrix left SGL-26's second clause, the fallback path a
collective-free step would take, unreachable; SGL-26 has since closed with
[the live host-step result](../../examples/sglang_live_host_step_v1/RESULTS.md),
which settles the serial lowerer's whole-nanosecond enclosure
`1000 * ceil(max(C, N * g) / 1000)` as the single calibrated authority across
`HtsimStepSink.noncollective_step_latency_ps` and `SimTpModelWorker._settle`
while keeping `ideal` runs un-enclosed and byte-identical.

SGL-27 is closed. Frozen by expectations-only commit `be44aa0` and reported in
[examples/sglang_tp_shard_alignment_v1/RESULTS.md](../../examples/sglang_tp_shard_alignment_v1/RESULTS.md),
`SglangTpCohortPump` runs `tp_size` real `gloo`-joined SGLang `Scheduler`,
`RadixCache`, and `SimTpModelWorker` processes in lockstep with `0` ps
cross-rank virtual-clock skew while `require_tp_shard_match=True` fails closed
if SGLang's executed `tp_size` or per-rank `ModelDims` disagrees with the
sink's declared `tp_ranks`. Across `16` live cells (`TP8+EP8`, `TP4+EP4`,
`TP2+EP2`, pure `TP8`, `cross400` `TP1+EP8`, and collective-free `TP1+EP1`) and
`6` compatibility and diagnostic baselines, all `6/6` fatal guards held,
`10/10` exact-oracle rows and `5/5` refusal controls passed, and `5/6`
unwidened prospective behavioral instances passed (`1/1` post-specified `PS1`
capturing the `10` ns `24`-layer GOAL nanosecond truncation delta vs whole-step
truncation on `B2`, ledgered as Finding `F1`). Moving from unsharded `tp_size=1`
(`554,047,488` step-0 bytes) to shard-aligned `tp_size=8` (`421,582,848` bytes)
removes exactly `132,120,576` tensor-parallel attention weight bytes plus
`344,064` KV bytes (`132,464,640` bytes total), while single-rank
`step-records.jsonl` streams remain byte-identical when
`tp_size == len(tp_ranks) == 1`.

SGL-32 is complete. The 2026-08-25 qualification moved the pin to SGLang
commit `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3`, source tree
`9ffe149f40e1cd5bff7dadc6806ad1927d312e69`, installed as
`0.5.19.dev345+gbfeae4e79`. The dynamically built native registry retains Kimi
K3, Qwen3.5 and every required Granite family. Plugin, worker, CPU engine,
pump, communicator and extraction tests pass against that source, and the
CPU-only in-process pump reaches `SimTpModelWorker`. The worker mirror now
carries the current graph, weight-load, context-length and draft-attention
fields, and refuses speculative or hidden-state paths before fabricating a
result. Repeated Granite extraction produced the new canonical inventory
recorded in
[the pin-bump results](../../examples/framework_pin_bump_v1/RESULTS.md); the
`8f2a3ad` inventory and its study remain unchanged historical evidence.

The pinned DeepSeek-V3 configuration surface now publishes a complete logical
inventory beside vLLM's structurally identical record. Its physical code
objects and observed launches remain absent by design and name SGL-34 as the
framework-owned join; see
[the DeepSeek inventory results](../../examples/model_extraction_deepseek_v3_v1/RESULTS.md).

The SGLang disaggregated session runs stock schedulers in both prefill and
decode pools under one parent virtual clock. Stable session identities cross a
disclosed driver-level join, and the key-value cache handoff uses the shared
declared-constant and packet policies. Attention data parallelism, dense data
parallelism and expert parallelism project into placement groups and traffic
endpoints without claiming real tensor execution. The first concurrent study
held every fatal guard, conserved 144 request lifecycles and 576 decode tokens,
and produced a maximum time-to-first-token decomposition residual of 0 ps; see
[the disaggregated-session results](../../examples/sglang_pd_session_v1/RESULTS.md).
Replacing the uncalibrated decode roofline bootstrap with the content-addressed
Hopper candidate batch-service surface (`calibration_claim: false`) over a
42-cell, 1,344-request steady-state load sweep (`50` to `4,000` requests/s)
resolves the two uncalibrated throughput reversals: all 36 throughput segments
increase, all 36 per-token delay segments follow their zero-parameter queue
regime (`flat` below decode overlap on `50 -> 150` requests/s, `increase` above),
all 60 held-out bands at `250` and `2,000` requests/s hold, and both `SGL-33`
and `SGL-36` close while leaving `SGL-35` for the native connector; see
[the disaggregated load-surface results](../../examples/sglang_pd_load_surface_v1/RESULTS.md).

SGL-38 is complete. The default-off `project_remote_kv_length` session option
carries each driver-owned prompt length to the decode child under its immutable
pool-local request identity. The worker adds that length only to the logical
context projected into `KernelRequestShape`; it does not fabricate KV tensors,
report cached tokens, or change scheduler batches. The exact 32-request,
KV-2000 candidate key selected once with zero comparator misses in each of two
repetitions, the CORE-58 stable projection was equal, and the disabled prompt,
handoff, token and timestamp projection retained its pre-change digest. This
was an import-free contract qualification and not a scored flagship rerun; see
[the decode-shape result](../../examples/sglang_decode_shape_v1/RESULTS.md).

SGL-35 is complete. Frozen by expectations-only commit `d0eb36f1` and reported
in
[examples/sglang_native_pd_connector_v1/RESULTS.md](../../examples/sglang_native_pd_connector_v1/RESULTS.md),
`SglangPdSessionConfig(use_native_pd_connector=True)` makes stock SGLang
`DisaggregationMode.PREFILL` and `DisaggregationMode.DECODE` schedulers
reachable on CPU with the bufferless `SimModelRunnerStub` (`0` allocated KV
buffer bytes in both roles). `SimModelRunnerStub.initialize` resolves
`kv_cache_dtype_str` via `configure_kv_cache_dtype()`, sizes decode
`ReqToTokenPool` with `disaggregation_decode_extra_slots`, and exposes
metadata-only contiguous buffer queries on `_SimKVCache`;
`build_in_process_scheduler` applies a scope-limited prefill fake
transfer-backend allowance while keeping global `ServerArgs.resolve_once()`
strict outside the opt-in; and `SglangSchedulerPump` unrolls native prefill and
decode disaggregation steps while seeding registered `DisaggHandoffMetadata`
into decode `MetadataBuffers` so stock `prepare_for_prebuilt` skips prefill
forwards on decode and steps through exact prompt-inclusive context lengths.
Across `12` concurrent pool-ratio cells (`96` requests, `384` decode tokens),
constant and live `htsim_rnic` packet KV handoffs, and `4` disabled-parity
cells, all `7/7` fatal guards, `6/6` prospective relations (`0 ps` TTFT
decomposition residual, exact `+100,000,000 ps` constant and
`-76,918,400` / `-75,920,000 ps` packet `TTFT` shifts with `0 ps` `TPOT` delta,
and byte-identical `use_native_pd_connector=False` records and RNG state), and
`6/6` refusal controls held (`calibration_claim: false`).

SGL-13 is complete. Frozen by expectations-only commit `bfd843c1` alongside
`VLLM-19`, `SimWorkerConfig.project_communicator`
(`SIMLLM_SGLANG_PROJECT_COMMUNICATOR=1`) requires `communicator_tp_size` and an
`ObservationStepSink` (such as `CommunicatorRuntimeStepSink`), keeps
`simllm/adapters/sglang/communicator.py` byte-for-byte unchanged (`0`
coordinator clock mutations), and projects each step's provider compute plus
recorded `SimGroupCoordinator` `CollectiveWork` events (including SGLang's
3-argument `all_gather(..., output_tensor_list=...)` overload) through the
single `CoarseDeviceRuntime` and `CompletionReducer` authority into
`CompletionEvent`, `StepResult`, `TTFT`, and `TPOT`. On scored `run5` driving
live in-process SGLang `0.5.19.dev345+gbfeae4e79` `Scheduler` and
`SimTpModelWorker` over Granite MoE, enabling `project_communicator=True`
shifted every step's latency, `TTFT`, and `TPOT` above the `project_communicator=False`
baseline (`[952_989_257, 953_024_365, 953_059_474, 953_094_582] ps`) by exact
`+{0, 40_960, 61_440, 71_680} ps` at `800 Gbit/s` and exact `2.0x` at
`400 Gbit/s` (`0 ps` residual), while `project_communicator=False` preserved
`steps.jsonl` digests, timestamps, tokens, completion order, and tracked
communicator fixtures byte for byte (`6/6` fatal guards, `6/6` prospective
relations, `8/8` refusal controls, `calibration_claim: false`); see
[the communicator runtime-projection results](../../examples/communicator_runtime_projection_v1/RESULTS.md).

SGL-9 is complete. `SIMLLM_SGLANG_KV_SERVICE=per-layer` gives the whole stream of the KV
cache of a live SGLang engine. Every operation has its pool, pages, tokens, type, users,
cause, request, step and epoch, and the reads and writes of every layer follow. In 133
cells with 78,285 steps the 652,270 operations of the scheduler are the frozen ones, in
the same order. A witness that shares no code with the observer finds the same pages in
the allocator, the radix tree and the request pool after every pass and every step, and
the engine's own counters agree. In seven cells a live vLLM engine has the same stream,
and in 18 more the same one for every request. Without the setting, the records, the
times, the answers and the rows of `SIMLLM_SGLANG_ORACLE_CAPTURE` keep their bytes; see
[the study](../../examples/sglang_kv_lifecycle_cases_v1/RESULTS.md). Transfers went to
SGL-39.

## Open tasks

Closed this milestone: SGL-1 (the worker, this module). SGL-2 (upstream
worker-class selection flag) closed as moot 2026-08-04: SGLang's plugin
framework (`sglang.srt.plugins` entry points plus `HookRegistry` `REPLACE`
hooks, run before scheduler construction) is a supported non-fork selection
seam, so no upstream flag is needed. SGL-23 (the owned per-step host cost
selector) closed 2026-08-14 with `select_sglang_host_model` and the frozen
replay study, and SGL-26 (live in-process selection and whole-nanosecond
noncollective step authority) closed with
[the live host-step result](../../examples/sglang_live_host_step_v1/RESULTS.md);
SGLang's own per-step launch count remains registered as SGL-24.

### Precision
- SGL-4 (Precision; P1; L) (remaining half): a paced-mode run checked against
  SGLang's own wall-clock metrics, a workload that actually exercises radix
  hits
  (repeated shared prefixes) and retraction under KV pressure, and a
  `launch_server` (HTTP) run in addition to the offline `Engine` smoke. Run
  after the calibrated compute table, since CORE-3, CORE-4 and CORE-5
  have landed, using the same commit, model, parallel configuration,
  request trace, seed and warm-up policy on
  silicon and in simulation. Stage single-GPU compute, eight-GPU intra-node,
  two-node rail-RNIC, offered-load, KV-pressure, chunked/retraction and
  mixed/bursty cases. Report p50 through p99.9 TTFT/TPOT and attributed queue,
  KV, kernel, collective, DMA, WQE/NIC, flow and control residuals. Calibrate
  early stages and reserve later stages as holdouts.
- SGL-15 (Precision; P1; L): complete the SGLang half of the communicator
  bottleneck study now that SGL-13 has made the call metric-live. The zero-time
  surrogate is the explicit baseline. Measure pinned-SGLang Python dispatch,
  custom-op routing, device-communicator selection, and synchronization stalls
  over a frozen payload, group-size, and call-mode matrix. Hold out at least
  one model and group size, require modeled median and p95 call cost within a
  pre-registered band, then verify the signed TTFT/TPOT effect and exact
  zero-cost bypass.
- SGL-24 (Precision; P1; M): measure the per-step device-visible launch demand
  of SGLang's own model step, so the SGLang chain stops borrowing vLLM's. The
  current surrogate is the `[440, 567]` bracket enumerated statically from
  vLLM 0.26.0 sources for the pinned Granite MoE geometry in
  [examples/compute_fidelity_v1](../../examples/compute_fidelity_v1/expectations.md);
  SGLang's own model runner, its fused MoE path and the pump's unrolled
  `event_loop_normal` issue their own launches and nobody has counted them.
  SGL-10 is the sole producer of the physical graph and device-visible launch
  observations. This entry adds no second source-enumeration, CUPTI or Nsight
  capture path; it is the evidence-gated closure audit over SGL-10's graph.
  The identifying observable is its exact launch count per model step at the
  pinned commit for one fixed geometry, with source enumeration serving only
  as a cross-check. Acceptance requires an SGLang-specific bracket, the signed
  error of the transferred vLLM bracket against it, and an unchanged ideal
  path. Remove this entry only when the SGL-10 capture also satisfies that
  existing acceptance. The
  [first A100 pilot](../../examples/sglang_a100_kernel_pilot_v1/RESULTS.md)
  is `0/0, blocked before behavioral execution`: its exact PyTorch CUDA 13.0
  runtime could not initialize against Merlin driver 565.57.01, which exposes
  driver API level 12.7. The retained child journal stopped at runtime import,
  after its static source preflight. Parent-observable guards held, but the
  run-local package, imported-source, backend and CUDA identities were not
  reached, and no launch count was observed. SGL-24 therefore remains open.
  Its next attempt through SGL-10 must use a separate expectations-only v2
  freeze and a new versioned CUDA 12.9 runtime while retaining the exact SGLang
  source, model, workload, backends, profiler settings, ideal control and
  launch-count acceptance. The v1 runtime remains immutable evidence and must
  never be changed in place.

### Completeness

- SGL-34 (Completeness; P1; L): join the published DeepSeek-V3 logical
  inventory to SGLang's physical MLA, routed-expert, shared-expert, dense and
  MTP launches for the EP32 prefill and EP72 decode configurations used by
  CORE-54. Extend SGL-10's source-backed producer and SGL-17's semantic-site
  observations with the DeepSeek operation identities, then bind every launch
  through COMP-6 without coalescing redundant expert slots. Reject a missing
  or ambiguous family before emitting a partial physical envelope. With this
  producer absent or disabled, preserve both published logical inventory
  bytes, every accepted worker record and every existing capture byte exactly.

- SGL-10 (Completeness; P1; L): add a thin source-backed producer for the
  supported model runner's physical device schedule. Emit one concrete
  `ExecutionGraph` instance, a total set of observed
  `OperationImplementationBinding` records for noncollective launches and a
  total set of `CollectiveDeviceStageBinding` records for supported
  GPU-resident NCCL/RCCL stages under the same identity envelope as the compute
  profile. Preserve CUDA or ROCm stream and program order, event waits,
  physical kernel launches, supported collective launch and chunk boundaries,
  synchronous or asynchronous completion frontiers, radix events and
  overlap-scheduler dependencies. This adapter owns framework observation
  only: SGL-17 owns communicator
  semantic-site observations, COMP-6 owns the generic identity projection and
  totality checks, and compute and runtime own replay, service timing,
  `CompletionEvent`, `StepResult`, TTFT and TPOT. Never infer device
  concurrency from an aggregate phase duration. When this producer is disabled
  or absent, preserve every accepted worker record, event sidecar, sink call,
  timestamp, token and completion order exactly. Reject unsupported or
  incomplete capture before emitting a partial graph or either binding set.
  COMP-6 alone owns the separate topology projection and template hash.
- SGL-11 (Completeness; P1; L) (remaining after the zero-time first slice):
  extend the SGLang-shaped mirror only as accepted adapter modes make further
  pinned `GroupCoordinator` calls reachable. In particular, DCP attention and
  MoE paths still invoke `all_gather_into_tensor`, `reduce_scatter_tensor`,
  `all_gatherv`, and `reduce_scatterv`; the current dense TP worker neither
  claims nor silently fabricates them. Freeze each supported call site's
  signature, shape contract, enabled behavior, and exact disabled baseline
  before adding it. The landed slice mirrors `all_reduce`, `all_gather`,
  `broadcast`, `send`, and `recv`, including SGLang's added
  `all_gather(..., output_tensor_list=None)` form, routed to native
  `ncclAllReduce`, `ncclAllGather`, `ncclBroadcast`, `ncclSend`, and `ncclRecv`
  stack entries (SGL-14 closed) and projected into `CompletionEvent`,
  `StepResult`, and `TTFT` and `TPOT` when `project_communicator=True`
  (SGL-13 closed). SGL-15 preserves the real-call bottleneck-study clause.
- SGL-17 (Completeness; P2; L): add the SGLang communicator's source-backed
  observed schedule as `ExecutionObservations`, including exact per-layer
  semantic sites, logical streams, submission and program order, event-wait
  dependencies, request correlation, and completion frontier for every
  supported call. Derive concurrency only from the active communicator and
  scheduler source, with no overlap percentage or compatibility-schedule
  inference. When the producer is disabled or absent, preserve the accepted
  worker records, event sidecar, sink calls, timestamps, tokens, and completion
  order exactly.
- SGL-18 (Completeness; P2; L) (remaining half): the MoE geometries that SGLang's
  reader still refuses. Shared experts and dense layers beside routed ones are done
  for one GPU, with the live scheduler as the check
  ([results](../../examples/mixed_moe_layers_v1/RESULTS.md)). What remains is every
  model on more than one rank, with per-rank expert ownership and expert tensor
  sharding from the active `moe_ep_size`, `moe_dp_size` and `moe_tp_size`; redundant
  physical copies; MLA; DBRX's nested `ffn_config`; QuantMixtral and quantized MoE
  weight widths; and multimodal wrapper compute. The single-GPU path of the six
  families is the explicit supported baseline. Every unsupported sentinel combination
  must keep failing before it can be priced as dense. Acceptance requires exact
  per-rank active FLOPs and resident bytes, a supported end-to-end TTFT/TPOT change,
  and byte-identical dense and single-GPU baselines. The declared what-if counterpart
  of this extracted ownership already exists: PLACE-13 closed with
  `declared_sglang_manifest`, whose `ep`, `moe_tp` and `moe_dp` groups and contiguous
  expert blocks follow the same pinned commit
  ([study](../../examples/sglang_declared_layout_v1/RESULTS.md)), so a declared
  geometry can be stated for a family this reader still refuses.


- SGL-3 (Completeness; P2; M): RadixCache-aware studies: prefix-hit rate and
  re-prefill traffic vs shared-prefix workload structure. For one engine on one
  GPU [the KV study](../../examples/sglang_kv_lifecycle_cases_v1/RESULTS.md) has
  the hit rate and the tokens computed again over the number of shared texts,
  their length, the pool, the page size and the concurrency.

- SGL-5 (Completeness; P2; M): logprobs, speculative decoding and the
  dLLM/hybrid modes are refused or unreachable rather than fabricated.

- SGL-6 (Completeness; P2; L): overlap-schedule support (the scheduler-side
  dual-stream loop with its result queue; needs delayed-sample semantics in
  the fabricated result). Its observed host-side order and completion waits
  lower to graph dependencies; device overlap itself remains owned by
  CORE-4/TRAF-7.

- SGL-7 (Completeness; P2; L): mamba/hybrid-attention models need the
  auxiliary-state pool the stub does not build; the stub currently builds a
  plain `ReqToTokenPool` only.

- SGL-39 (Completeness; P2; L): the KV service by layers beyond one worker on one GPU
  with its radix tree. `SIMLLM_SGLANG_KV_SERVICE=per-layer` refuses steps that overlap,
  which change the slots for the next step before this one has run; several
  tensor-parallel, pipeline, data-parallel or context-parallel ranks, whose caches are
  parts of the same slots; disaggregated prefill and decode, with the transfer between
  them; HiCache, LMCache, FlexKV, HiSparse and unified memory, which keep slots in other
  places; speculative decoding and diffusion models, which write tokens that they later
  take back; sessions that stay open; `--strip-thinking-cache`; priorities that preempt; a
  tree with the states of a sliding window or of a state-space model; and MLA. One case is
  served and not exact: when a client gives up on a request that waits for slots, SGLang
  drops it without a word to its KV cache, and the statistics count it as waiting until
  the end of the run. Each case needs SGLang's own objects as its check, as the witness of
  the KV study has them, and the refusal is the path to preserve until then.
