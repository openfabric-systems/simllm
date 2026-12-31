# simllm.adapters.vllm

vLLM frontend adapter, pinned to **vLLM v0.27.1**. No fork required: the v1
engine resolves its executor class from a dotted import path, and injects an
arbitrary worker-extension class for the capture side. The engine also
resolves the worker class itself from a dotted path, which is the seam for
the flagged model-runner skeleton and the later coupling modes (VLLM-13).

## Interface

Simulated execution (`simllm/adapters/vllm/executor.py`):

```
SIMLLM_VLLM_MODE=virtual SIMLLM_VLLM_GPU=b100 \
SIMLLM_VLLM_STEP_RECORDS="${SIMLLM_DATA_ROOT:?configure SIMLLM_DATA_ROOT}/simllm/steps.jsonl" \
vllm serve meta-llama/Llama-3.1-8B \
    --distributed-executor-backend simllm.adapters.vllm.SimExecutor \
    --num-gpu-blocks-override 8192
```

`SimExecutor` subclasses `vllm.v1.executor.abstract.Executor` and implements
the three abstract methods (`_init_executor`, `collective_rpc`,
`check_health`). It

- services every init-path RPC in order (`get_kv_cache_spec`,
  `determine_available_memory`, `update_max_model_len`,
  `initialize_from_config`, `compile_or_warm_up_model`,
  `get_kv_connector_handshake_metadata`, `get_supported_tasks`) with
  model-derived values, plus the per-step and control RPCs (`execute_model`,
  `sample_tokens`, `take_draft_token_ids`, `execute_dummy_batch`,
  `profile(is_start, profile_prefix)`, `reset_encoder_cache`,
  `reset_mm_cache`, LoRA and sleep/wake calls). An unknown method name
  returns `None` per worker and is counted in `unhandled_rpcs` instead of
  raising, because vLLM calls optional RPCs a simulated executor has nothing
  to say about;
- reports one `FullAttentionSpec` per layer the rank owns, taking the
  pipeline split from vLLM's own `get_pp_indices`, and a fixed
  `determine_available_memory`, so `--num-gpu-blocks-override` pins the KV
  pool to an exact block count (v0.27.1 back-propagates the override into
  available memory before auto-fit);
- returns `CompilationTimes(0.0, 0.0)` per worker from
  `compile_or_warm_up_model` (a list of `None` crashes the engine's
  `max(t.language_model ...)` reduction) and reads `cache_config.num_gpu_blocks`
  instead of the removed `initialize_cache` RPC;
- returns `ModelRunnerOutput(req_ids, req_id_to_index, sampled_token_ids)` per
  step. Without a joined replay run, it uses the accepted fake
  mid-vocabulary token for every request whose prompt is complete and an empty
  list for a request still mid-prefill. With `SIMLLM_VLLM_REPLAY_RUN` set, it
  verifies the joined trace hash, requires an exact joined scheduler request
  ID and serves the oracle token selected by the scheduler-reported output
  index. Replay admission requires `max_tokens` to equal the joined oracle
  length and rejects an early EOS or stop token and a
  prompt-plus-oracle length beyond `max_model_len`. The complete replay batch
  validates before the sink, record stream or virtual clock changes;
  PP1 returns an already-completed `Future` and retains its original timing
  and output path. PP > 1 reserves work without advancing virtual time and
  publishes the oldest pending output when the engine consumes its future;
- keeps `supports_async_scheduling()` False and sets `supports_pp` True.
  The synchronous batch queue has a bounded execute/sample FIFO. Empty
  batches consume no sampling slot. Re-reading a future is idempotent,
  out-of-order reads retire the preceding tickets first, and a failed
  submission cannot turn into fabricated success;
- refuses configurations the fabricated token would silently corrupt:
  speculative decoding raises at construction (every draft would be
  rejected, i.e. an unstated 0% acceptance rate) and structured output
  raises at the first step whose
  `SchedulerOutput.has_structured_output_requests` is true (the grammar would
  reject the fabricated id and kill every such request at its first token).
  The scheduler sets that signal before executor dispatch at
  `vllm/v1/core/sched/scheduler.py:1236-1259`; both refusals are VLLM-8;
- translates each step into a `simllm.core.StepRecord` (phase, new tokens,
  prefix-cache hit at admission, context length, exact `num_sampled`, and the
  exact sampled request identities whenever `0 < num_sampled < len(scheduled)`
  or `SIMLLM_VLLM_SAMPLED_REQUEST_IDS=1`, closing CORE-17),
  hands it to an injected sink, and accumulates it on `step_records` for the
  offline trace described below. The exact count is the sum of the same
  `produces_token` flags used to fabricate `ModelRunnerOutput` rows, including
  zero for a mid-prompt chunk and a drain record. An empty-batch step that
  carries completions is recorded as a
  zero-cost drain record rather than dropped: under the `EngineCore` busy
  loop (`vllm serve`) the scheduler stays live while its finished set is
  non-empty, so the last requests' completions arrive on exactly such a
  step. The in-process `LLM.generate` loop stops stepping before that
  drain step and fires no teardown RPC (confirmed empirically on v0.27.1),
  so on that path the final completions are never reported by vLLM at all;
  a consumer infers a request's completion from the last record that
  schedules it. Attribution follows vLLM's own reporting:
  `finished_request_ids` on record N completed during step N-1 (the
  scheduler rebinds its finished set after constructing the step), while
  `preempted_request_ids` is same-step; consumers join a finished id to the
  preceding record's virtual time. Step latency comes from a
  `ComputeProvider` (default `RooflineProvider` over a per-rank
  `ModelDims`) plus a `HostInitiationModel`; a sink that returns a
  `StepResult` overrides the estimate, which is the closed-loop seam. The
  roofline sizes weights, KV cache and activations independently:
  `--kv-cache-dtype fp8` halves the KV read that dominates decode, a
  quantized checkpoint narrows the weight read (heuristic on the
  quantization method name), and any geometry field that fell back to its
  Llama-8B-shaped default is warned once and stamped on
  `ModelDims.defaulted_fields`.

When `SIMLLM_VLLM_NATIVE_STEPS` names a path, the adapter appends the native
ordered request IDs, per-request scheduled tokens, native total, preempted IDs
and finished IDs beside the independently translated `StepRecord`. This
capture and full-step `SIMLLM_VLLM_SAMPLED_REQUEST_IDS=1` are default-off, while
strict-subset steps (`0 < num_sampled < len(scheduled)`) populate
`sampled_request_ids` automatically so zero-sample and all-sample step streams
retain their exact wire bytes
([strict_subset_sampled_ids_v1](../../examples/strict_subset_sampled_ids_v1/RESULTS.md)).

`model_dims_from_vllm_config` reads the MoE geometry off vLLM's own resolved
MoE parallel shape rather than off the raw flags. `expert_parallel_geometry`
resolves that shape for the config's global rank (the flattened
`dp * pcp * tp` device set, whether expert parallelism is actually in use, the
resulting MoE tensor-parallel size, and the rank's expert group and index), and
`expert_group_ranks` returns the group itself, or `None` for a dense model
because vLLM builds no expert-parallel group for one. When expert parallelism is in use, `SimExecutor` binds that group once, before
any step, to a sink implementing `ExpertGroupStepSink.bind_expert_group`, and
`moe_activation_precision_from_vllm_config` binds directional
`MoeActivationPrecision` (`(1, 2)` for reducing all-to-all backends under
`128x128` block-FP8, per-token dynamic FP8 on `mori`/`flashinfer_nvlink_two_sided`
or `mxfp8` on `flashinfer_nvlink_one_sided`, `(2, 2)` for BF16/FP16 reducing
backends, fail-closed rejection on sub-byte `nvfp4`, and `None` under the
`directional_moe_precision=False` / `SIMLLM_VLLM_MOE_DIRECTIONAL_PRECISION=0`
symmetric bypass) to a sink implementing
`MoePrecisionStepSink.bind_moe_activation_precision`; with expert parallelism
disabled the executor binds nothing and the sink keeps the group and precision
its own configuration declared.

The experts themselves are read by the rule of the model's own class
([results](../../examples/mixed_moe_layers_v1/RESULTS.md)).
`EXPERT_FIELDS_BY_ARCHITECTURE` (`expert_fields.py`) holds, for ten classes of the
pinned version, the names of the fields for the count, the top-k and the width of the
experts, which layers are routed, and how wide the shared expert is. A model with
dense and routed layers or with a shared expert gets
[`MixedModelDims`](compute.md), and a pipeline stage gets its own layers.
`routed_layers_of_the_model` gives the same answer to the declared placement. Refused
with VLLM-57 are a class that is not in the table, a field that asks for a dense layer
or a shared expert and that the class does not read, and a shared expert whose
tensor-parallel ranks split the tokens.

vLLM's default expert backend, `allgather_reducescatter`, gathers the tokens of
all data-parallel engines, and one engine does not see how many the others
schedule. It is therefore refused unless `SIMLLM_VLLM_DP_PEERS=mirror` declares
that each of them schedules as many as this one. `all_gather_form` then derives
the `StepCollectiveForm` of the model: `SEQUENCE_PARALLELISM_BY_ARCHITECTURE`
records, for twelve architectures of the pinned version, whether the model code
splits the tokens over the tensor-parallel ranks around the expert block, around
the whole decoder layer, or not at all. The executor binds the group and the form
to a sink implementing `ExpertExchangeStepSink.bind_expert_exchange`, as
`HtsimStepSink` and `DeviceRuntimeStepSink` do ([results](../../examples/declared_collective_forms_v1/RESULTS.md)).

Timing has two modes: `paced` (sleep the simulated latency, stock vLLM
metrics stay meaningful) and `virtual` (return immediately, report sim-native
metrics). Configuration that no vLLM flag carries comes from `SIMLLM_VLLM_*`
environment variables (`MODE`, `KV_MEMORY_BYTES`, `GPU`, `PEAK_FLOPS`,
`MEM_BANDWIDTH`, `EFFICIENCY`, `HOST_INIT_PS`, `TOKEN_ID`, `STEP_RECORDS`,
`STEP_RESULTS`, `VIRTUAL_STATS`, `GPUS_PER_NODE`, `DP_PEERS`, `KV_SERVICE`,
`REPLAY_RUN`),
documented in the executor module docstring. Objects (a
provider, a host model, a sink) go through `configure()`, which reaches the
executor only when the engine core runs in the same process (`LLM(...)`, or
`VLLM_ENABLE_V1_MULTIPROCESSING=0`). Call `reset_configuration()` between
independent in-process engines to clear every accumulated hook. An explicit
constructor config takes priority over hooks and the environment.

Statistics in virtual time (`simllm/adapters/vllm/stat_logger.py`,
`virtual_stats.py`): under the virtual clock vLLM's own latency metrics say how
fast the simulator ran. `SimStatLogger` implements vLLM's `StatLoggerBase` and
computes them from the recorded steps instead. Each report becomes one JSON row
(`simllm-vllm-virtual-stats-v1`): the interval, its prompt and generated tokens
beside the counts of the engine's front end, first tokens, gaps between tokens,
and for every finished request the time to first token, the mean time per
output token as an exact fraction, the end-to-end latency and the token count,
all in picoseconds.

- Behind `vllm serve`, name three files. The engine core writes its steps and
  their results, and the logger, which lives in the API server process, reads
  them:

  ```
  SIMLLM_VLLM_VIRTUAL_STATS=stats.jsonl \
  SIMLLM_VLLM_STEP_RECORDS=steps.jsonl \
  SIMLLM_VLLM_STEP_RESULTS=results.jsonl \
  vllm serve ...
  ```

  The general plugin `simllm_virtual_stats` offers the logger to vLLM only where
  the first variable is set. The package metadata has no static
  `vllm.stat_logger_plugins` entry on purpose: vLLM 0.27.1 turns its statistics
  on as soon as it finds one such plugin, even under `--disable-log-stats`.
- In one process, pass `functools.partial(SimStatLogger, path=...)` in
  `stat_loggers`. The logger then reads the executor itself, which needs
  `SimExecutorConfig(emit_sampled_request_ids=True)`.
- A saved run needs no engine: feed `VirtualRequestStats.consume` from
  `step_records_from_jsonl` and `step_results_from_jsonl`.

The time to first token starts when a request is first scheduled
(`ttft_origin: "first-schedule"`), so the time in the queue is missing unless a
step sink that knows the arrivals reports request metrics (`"step-sink"`);
VLLM-54 tracks that. Several data-parallel replicas or API server processes
would share the files and are refused (VLLM-55).

The KV cache by layers (`simllm/adapters/vllm/layer_kv.py`): by default the kernels
of a step contain the reads of the KV cache, and nothing contains its writes.
`SIMLLM_VLLM_KV_SERVICE=per-layer` makes `SimWorker` report both. Every layer has one
write of the new tokens and one read of the whole context for each request of a step,
with the blocks, the token interval and the bytes. What the scheduler did to its block
pool comes before them, so the KV ledger of the runtime can check every access against
the blocks that the pool gave to the request. The step sink serves the bytes at the
memory rate. The computation of a layer gets shorter by its reads, and the step gets
longer by its writes:

```python
rate_bps = round(0.7 * gpu.mem_bandwidth * 8)  # the memory rate of the roofline
pool = KvPoolSpec(
    pool_id="kv",
    block_bytes=block_tokens * layer_token_kv_bytes(dims) * dims.num_layers,
    block_tokens=block_tokens,
    capacity_blocks=num_gpu_blocks - 1,  # vLLM keeps one block for itself
    num_layers=dims.num_layers,
)
configure(step_sink=DeviceRuntimeStepSink(
    SerialStepLowererConfig(
        dims=dims, gpu=gpu, tp_ranks=(0,), kv_service_rate_bps=rate_bps
    ),
    runtime=CoarseDeviceRuntime(
        CoarseDeviceProfile(hbm_rate_bps=rate_bps), kv_pools=(pool,)
    ),
))
```

The engine needs `--no-async-scheduling` and the KV observer in its process:
`SIMLLM_VLLM_ORACLE_CAPTURE=1`, `SIMLLM_VLLM_ORACLE_SCOPE=kv`,
`SIMLLM_VLLM_ORACLE_KV_DETAIL=v3` and a file in `SIMLLM_VLLM_ORACLE_LOG`. After each
step the pool in the runtime must hold as many live and as many reclaimable blocks as
the engine's own ([results](../../examples/vllm_layer_kv_service_v1/RESULTS.md)). One
worker on one GPU is covered, and VLLM-58 lists what is refused.

With `DeviceRuntimeStepSink(..., kv_statistics=KvStatistics(pool))` the sink also keeps
statistics over time: how full the pool was, evictions, waits for blocks, preemptions
and the tails of TTFT and TPOT. No KV operation says that a waiting request found no
blocks, so the observer tells it from vLLM's own refusals. `arrive(request_id, at_ps)`
says when a request came, and `report()` returns the numbers. Where vLLM has a metric of
its own, the two are equal in all 45 cells of a study with the live engine
([results](../../examples/vllm_kv_lifecycle_cases_v1/RESULTS.md)).

Declared placement (`declared_placement.py`): `SimExecutor.placement` is the
declared manifest that vLLM's parallel flags imply, together with this engine's
rank, its tensor-parallel and expert groups and its per-rank geometry. A sink
that prices the network is built from it, so the sizes are written once, as
vLLM flags:

```python
configure(step_sink=StepSinkFromPlacement(lambda placement: HtsimStepSink(
    HtsimStepSinkConfig(
        dims=placement.dims,
        tp_ranks=placement.tp_ranks,
        placement_manifest=placement.manifest,
        ...,
    ))))
```

vLLM refuses more than one node for a custom executor class, so no flag says how
many GPUs a node holds; `SIMLLM_VLLM_GPUS_PER_NODE` (default 8) does. A sink that
is configured directly is used as before.

Offline trace: `SimExecutor.render_goal_trace()` renders every step of a run
into one GOAL trace ([goal](goal.md)), and a single network simulation times the
run. The moments at which the engine waited for a request stay in the trace as
release times; `keep_idle_gaps=False` drops them. The trace is the serial chain
of the single-step renderer: computation and communication do not overlap, and
the engine's own time between steps is not in it. Several pipeline stages are
refused (VLLM-53). Mind the size: the time of the pinned network simulator grows
with the square of the number of messages (HTSIM-42).

Stand-in engine (`simllm/adapters/vllm_standin/`): inside `standin_vllm()` the
adapter is loaded against transcribed vLLM 0.27.1 types, and `StandinEngine`
drives the real `SimExecutor` through the initialization calls, the scheduler
and the pipeline batch queue. It needs neither vLLM nor torch nor a GPU, so CI
runs the adapter from end to end. It covers text requests that end at their
token limit, with chunked prefill, one or several pipeline stages, both of
vLLM's model runners and stat loggers. Prefix caching, preemption, speculative
decoding, structured output and asynchronous scheduling are not transcribed.
When the pin moves, `python -m simllm.adapters.vllm_standin.parity` lists every
point in which the transcription differs from the installed vLLM.

Disaggregated session driver (`simllm/adapters/vllm/pd_session.py`):

- `VllmDisaggregatedSession` constructs separate in-process prefill and decode
  engines with pool-local adapter configuration, calls
  `reset_configuration()` between constructions, and injects one shared
  virtual clock into every engine. The session configuration may select one
  provider per role while retaining its original shared provider as the exact
  default. A provider that publishes pricing provenance is projected into the
  request result; a provider with no provenance leaves that member absent.
- `VllmPdRequestResult.to_comparison_json()` deep-copies the complete ordinary
  serialization and excludes exactly `prefill_internal_request_id` and
  `decode_internal_request_id` at the root. Both identifiers must be nonblank
  strings. The named comparison schema declares those exclusions; nested
  identifiers, pricing, token outputs, timestamps and future fields remain
  present. Ordinary `to_json()` and all native state remain unchanged.
  Exact comparisons preserve Unicode code points and JSON scalar types;
  the calibration-record string normalizer is not this comparison encoder.
- The pinned vLLM v0.27.1 scheduler-side KV connector is the real control
  seam. It gates producer completion and consumer external-token admission,
  while an explicit core KV-handoff event is the sole transfer-time authority.
  Pool-local request IDs stay distinct and one stable session request ID is
  carried in connector metadata. Simulated workers have no paged KV tensors,
  so worker tensor transfer is explicitly false rather than fabricated.
- `VllmPdSessionConfig.engine_timing` selects `serialized` by default or
  `independent` explicitly. Independent service reserves one native step per
  engine, records its input at submission and keeps its price and generated
  tokens private until the shared clock reaches completion. The unchanged
  native frontend processes that due output; equal-time completions retire in
  insertion order before new admissions. Native finished-only steps drain at
  zero service. `timing_authority` names the selected owner without changing
  the accepted request-result wire schema.
- Independent mode defaults (`composition=None`) to in-process vLLM 0.27.1,
  synchronous scheduling, `max_num_seqs=1`, virtual time, isolated local
  collective service and the declared or shared packet handoff policy. Opting
  into `IndependentCompositionPolicy`
  ([independent_shared_composition_v1](../../examples/independent_shared_composition_v1/RESULTS.md),
  closing CORE-70) joins `SharedCollectiveFabricRuntime`,
  `SharedPeerPacketRuntime`, `SharedCollectiveRegistrationAuthority`,
  `HtsimRequestMetricReducer`, native producer `BlockPool` retention
  (`retain_producer_kv_blocks=True` until `KvHandoffJoin`), multi-sequence
  scheduling, `ReplayTokenSource` and virtual-delta `paced` mode to the sole
  engine due event without constant prepricing, while routing `VLLM-8` and
  `VLLM-10` exclusions to their framework owners before native mutation. An
  optional `completion_observer` receives read-only request/cache state and
  emitted frontend outputs at the submission and retirement boundaries. Pending
  input, provider, configuration, prepared price or publication changes poison
  the session. By default (`composition=None` or
  `allow_pending_cancellation=False`), pending cancellation, cache reset,
  `sleep` and un-aborted teardown remain rejected before mutation; opting into
  `IndependentCompositionPolicy(allow_pending_cancellation=True)`
  ([independent_engine_cancellation_v1](../../examples/independent_engine_cancellation_v1/RESULTS.md),
  closing CORE-69) routes pending `abort_request`, `reset_prefix_cache`,
  `reset_mm_cache`, `reset_encoder_cache`, due-boundary completion races and
  step-level failure aborts through `EngineCancellationAuthority` with zero
  early `BlockPool` release and zero retry on mutated scheduler state.
- A `SharedKvHandoffRuntime` selected as `handoff_policy` binds each actual
  engine to its deployment endpoints and retains one native packet child
  across request batches. Independent engine retirement submits future-dated
  shards; their exact all-shard join releases the decode scheduler. Native
  packet completions retire at their public time before new work is admitted.
  The [forty-request qualification](../../examples/shared_kv_handoff_v1/RESULTS.md)
  closes CORE-71 for the ideal endpoint profile and preserves complete
  serialized/independent declared off/constant results. Tensor ownership,
  physical topology and broader composition retain their owning tasks.
- Each engine's scheduler remains its only batching authority. The delivered
  concurrent path admits several stable session requests, releases each decode
  consumer from its own completed producer handoff and records the pool-local
  scheduler batches without assembling them in the driver. Exact deployment
  curve records reduce completed requests to aggregate output throughput and
  per-token request delay.

Flagged worker-boundary skeleton
(`simllm/adapters/vllm/worker.py`):

```
SIMLLM_VLLM_WORKER_MODE=skeleton \
SIMLLM_VLLM_MODE=virtual \
VLLM_USE_V2_MODEL_RUNNER=0 \
vllm serve <model> \
    --no-async-scheduling \
    --worker-cls simllm.adapters.vllm.SimWorker
```

`SimWorker` is a real subclass of v0.27.1's GPU `Worker` when vLLM is
installed, selected through the same dotted worker-class seam the stock
executor uses. `WorkerWrapperBase.init_worker` loads general plugins, accepts
only a string, resolves it, and rejects a class object
(`vllm/v1/worker/worker_base.py:230-259`). Construction requires the
exact high-level flag `SIMLLM_VLLM_WORKER_MODE=skeleton`; an absent, empty, or
different value raises before the stock worker can initialize a device.

In skeleton mode, the override of `init_device` does not call the stock body.
It leaves `device` unset and constructs `SimModelRunner`, while the stock body
would select and construct either its hardcoded V2 or V1 runner at the end of
device initialization (`vllm/v1/worker/gpu_worker.py:304-426`; there is no
model-runner class parameter). This first copied path mirrors the V1 runner
algorithm, so live validation pins `VLLM_USE_V2_MODEL_RUNNER=0`; respecting
both upstream runner variants belongs to the later GPU-present rebind mode.
A V2-selected configuration is rejected before stock worker construction.

This device-free slice also rejects Ray and external-launch executors. A
multiprocess worker must use `--no-async-scheduling`, preserving the qualified
device-free contract. v0.27.1's async output thread now guards its
`current_platform.set_device(self.worker.device)` call with `hasattr` at
`vllm/v1/executor/multiproc_executor.py:974-996`, but that source change alone
does not qualify asynchronous multiprocess execution. In-process execution with
`VLLM_ENABLE_V1_MULTIPROCESSING=0` may retain async scheduling because it does
not start that device-setting worker thread. Ray's compiled-DAG path likewise
requires a non-null worker device at `vllm/v1/executor/ray_utils.py:105-123`.
These combinations fail at construction with a direct remediation message.

The ordinary construction surface is mirrored in source order:
`init_device`, `load_model`, `get_kv_cache_spec`,
`determine_available_memory`, `initialize_from_config`,
`compile_or_warm_up_model`, `reset_mm_cache`, and `get_supported_tasks`.
The order comes from
`vllm/v1/executor/uniproc_executor.py:48-69`,
`vllm/v1/engine/core.py:257-332`,
`vllm/v1/executor/abstract.py:118-150`,
`vllm/v1/engine/llm_engine.py:123-142,205-210`, and
`vllm/entrypoints/llm.py:348`. Conditional and control methods are also
served: max-length update, KV handshake, multimodal and encoder cache resets,
dummy batch, profile, LoRA, sleep/wake, health, draft-token query, and
shutdown. Prefix-cache reset remains scheduler-only, matching
`vllm/v1/engine/core.py:787-790`.

The model runner keeps the selected V1 algorithm names and order from state
update through input/attention preparation, empty `_model_forward`, sampling,
bookkeeping, and EPLB update
(`vllm/v1/worker/gpu_model_runner.py:4166-4760`). As in the stock
path, nonempty `execute_model` returns `None` and the engine immediately calls
`sample_tokens` (`vllm/v1/engine/core.py:584-604`). Worker RPCs reach the
runner through `self.model_runner` in the stock source as well
(`vllm/v1/worker/gpu_worker.py:645-717,856-897,1012-1110`).

`SimExecutor` and `SimWorker` share the same model-derived KV specification,
configured available-memory answer, compilation-time answer, task answer,
conditional replay or token fabrication, translation, settlement, and
streaming helpers. The worker and runner share exactly one core
`VirtualClock`; empty model compute
has zero fallback latency, while a configured closed-loop sink can still
provide a nonzero `StepResult`. Only global rank zero is the mutable time and
stream authority, including when every process is locally marked as a driver.
Records use the unchanged
`atlahs-closed-loop-step-v1` JSONL path.

Simulated communication (`simllm/adapters/vllm/communicator.py`) is a separate
trimmed layer. `SimGroupCoordinator` mirrors the pinned v0.27.1 signatures for
`all_reduce`, `all_gather`, `broadcast`, `send`, and `recv`, plus `rank`,
`ranks`, `world_size`, `local_rank`, `rank_in_group`, and the six rank
navigation properties. Its constructor accepts resolved ranks and the
runner-owned `VirtualClock`; it never constructs a torch process group. The
module is torch-optional: it remains importable without torch, but `recv`
uses a guarded runtime torch import when the caller supplies a real
`torch.dtype`. The copied runner uses `ShapeTensor` for its deliberate
empty-computation calls.

Every successful boundary produces one immutable event with operation, group,
rank membership, payload bytes, virtual timestamp, semantic `CollectiveWork`,
and the nested COMP-15 events. By default (`native_stack_entries=True`), a
multi-rank call enters the operation-specific COMP stack entry
(`ncclAllReduce`, `ncclAllGather`, `ncclBroadcast`, `ncclSend`, or `ncclRecv`;
[native_communicator_entries_v1](../../examples/native_communicator_entries_v1/RESULTS.md),
closing VLLM-20). Zero-byte multi-rank calls on `all_gather`, `broadcast`,
`send`, and `recv` enter their native stack entries explicitly with zero chunks,
and arbitrary positive byte counts partition across active lanes without the
all-reduce ring divisibility restriction; `all_reduce` retains its ring layout
validator. Passing `native_stack_entries=False` selects the explicit
compatibility off path (`ncclAllReduce`-shaped lowering and
`stack_disposition="zero_payload_bypass"` for zero-byte payloads), reproducing
the original slice byte for byte and timestamp for timestamp. A singleton emits
the upper observation but takes the exact identity path and emits no stack
event. The V1 runner issues one shape-only TP call during `_model_forward`;
when DP size exceeds one it first issues the pinned runner helper's
`(4, dp_size)` int32 coordination all-reduce. Both groups share one observer
and clock, so their zero-time call order stays deterministic.

This slice is observability only. It does not create a runtime authority,
emit a `CompletionEvent`, change a `StepResult`, or model communication time.
It therefore makes no TTFT or TPOT claim. VLLM-19 and VLLM-48
(VLLM-21 folded into it on 2026-09-07) own the explicit residuals. CORE-4 and
CORE-5 have landed, so runtime projection is unblocked and is VLLM-19's
remaining work.

Placement capture (`simllm/adapters/vllm/worker_ext.py`), used on *real* runs:

```
vllm serve <model> -tp 8 \
    --worker-extension-cls simllm.adapters.vllm.PlacementExporter

entries = llm.collective_rpc("simllm_placement_entry")
manifest_from_worker_entries(entries).save("placement.json")
```

`PlacementExporter` exposes exactly one non-dunder name, because vLLM asserts
that no attribute of the extension class collides with the worker class. Each
rank returns a plain dict matching `simllm.placement.RankPlacement`: hostname,
local rank, GPU UUID and PCI bus id, the actual `GroupCoordinator.ranks` lists
for tp/pp/dp/ep/pcp/dcp/eplb (dcp matters: decode context parallelism
genuinely shards the KV cache across those ranks), the model's own
`start_layer`/`end_layer`, per-MoE-layer local expert ids from the
`expert_map`, and the EPLB `placement_epoch`.
Discovery is getattr-based throughout and never raises: a renamed internal
costs one optional field, it does not fail the capture run.

The v1 scheduler, KV-cache manager, block pool and prefix hashing are CPU-side
bookkeeping in the scheduler process and run unmodified.

## Dense pipeline execution

`SimExecutor` runs dense eager Llama, Qwen2 and Qwen3 with PP > 1 using the
pinned engine's real batch queue. Use the executor class in Python, or the
adapter's API entry point, which resolves the class before vLLM checks PP:

```python
from vllm import LLM
from simllm.adapters.vllm import SimExecutor

llm = LLM(model="Qwen/Qwen3-8B", distributed_executor_backend=SimExecutor,
          tensor_parallel_size=4, pipeline_parallel_size=2,
          enforce_eager=True, async_scheduling=False,
          num_gpu_blocks_override=8192)
```

```bash
python -m simllm.adapters.vllm.serve --model Qwen/Qwen3-8B \
    --tensor-parallel-size 4 --pipeline-parallel-size 2 \
    --enforce-eager --no-async-scheduling --num-gpu-blocks-override 8192
```

The stage partition comes from vLLM's `get_pp_indices`, including an explicit
`VLLM_PP_LAYER_PARTITION`. Each layer has one owner; only the final stage owns
the LM-head term. Every eager boundary contains hidden states and residuals.
Each TP lane sends its contiguous shard to the next stage's matching lane,
then the receiver gathers both tensors across its TP group. The declared
all-gather expansion carries `(TP-1)` times the tensor bytes and is refined
against device captures under VLLM-52. Non-divisible element counts are
rejected. A source-stage GPU fence preserves the worker's wait for its prior
send before beginning the next batch.

`PipelineRuntimeStepSink` uses the existing persistent `CoarseDeviceRuntime`.
Its immutable outcomes join graph operations, completion events, stage rank
and layer ownership, and parent `StepRecord` identity. The adapter advances
its sole clock on FIFO retirement. Enqueue latency and resource wait are
retained in `StepResult.step_latency_ps`; overlapping latencies must not be
summed into a request decomposition. Paced mode sleeps only the new clock
increment when several batches overlap.

Use `configure(step_sink=PipelineRuntimeStepSink(...))` to select a runtime
and endpoint map in an in-process driver. For example, `rank_map=(0,1,2,3,
8,9,10,11)` places TP4 groups on two nodes of the coarse eight-slot profile.
Unspecified placement uses consecutive endpoint IDs. The identity is a
declared study topology; COMP-35 and VLLM-52 qualify MI210/xGMI/CX6 profiles.
A legacy single-stage sink is rejected when PP is enabled.

The [pipeline study](../../examples/vllm_pipeline_v1/RESULTS.md) exercises
PP2/PP4, TP1/TP2, two link rates and a TP4 x PP2 smoke through the actual CPU
vLLM engine. It also prefills a fixed cohort before opening a resident-KV
decode window. Initialization TTFT is separate from scored decode timing;
aggregated/disaggregated PD comparison belongs to a subsequent experiment.
Generate-only, synchronous, text-only eager execution is explicit. Other
architectures, LoRA, speculative/structured output, external KV transfer,
DP/context/sequence parallelism and DBO fail at the PP boundary (VLLM-8).

## Status

The pure surfaces (step translation, drain records, output fabrication, the
roofline cost model with independent weight/KV dtype sizing, record
serialization, manifest assembly, the discovery helpers) are unit-tested
from transcribed inputs in `tests/test_adapters_vllm.py`. The mirror tests use
those same inputs against both the no-vLLM stand-in and the installed real
v0.27.1 `Worker`; the test module never imports vLLM directly. The executor
class itself, its RPC table and the streaming JSONL dump run in CI on the
stand-in engine (`tests/test_vllm_adapter_completeness.py`).
[The adapter completeness study](../../examples/vllm_adapter_completeness_v1/RESULTS.md)
ties that engine to the pinned release and closes VLLM-3, VLLM-5, VLLM-7 and
VLLM-9: it reproduces the recorded initialization order, schedules, pipeline
events and step times of vLLM 0.27.1, its transcribed types show no difference
from the installed ones, the statistics in virtual time equal their closed form
exactly at tensor widths 2, 4 and 8, the derived manifests are byte-identical to
declared ones, and a joined trace of up to 256 steps completes at exactly the
sum of its steps. Live runs came first:
on 2026-08-04 a live vLLM v0.26.0 from a machine-local pinned environment,
whose resolved historical path is intentionally omitted, used in-process
`LLM(...)` with `VLLM_ENABLE_V1_MULTIPROCESSING=0` and drove
`SimExecutor` in virtual mode with granite-3.0-1b-a400m-instruct: engine
init served every init RPC, `num_gpu_blocks_override=2048` pinned the KV
pool, 8 steps produced 24 scheduled entries and 35 new tokens, and the step
records streamed to the configured JSONL. That run is also what proved the
incremental dump necessary: vLLM never routed the in-process teardown
through the shutdown RPC, so each record is appended the moment its step
completes and `shutdown` only logs. The record JSON is the schema-tagged
form from `simllm.core.step` (`atlahs-closed-loop-step-v1`), shared with
the closed-loop wire format by construction.

For a current reproduction, `SIMLLM_VLLM_PYTHON` selects the compatible vLLM
interpreter.

The closed-loop seam is validated live as of the M4 first slice
(examples/m4/RESULTS.md): the same in-process pattern with
`tensor_parallel_size=8` was accepted on a single-GPU box (the executor
fabricates 8 workers and touches no device; v0.26.0's config validation
raised no device-count objection and the engine served all 8 workers'
init RPCs), and `configure(step_sink=HtsimStepSink(...))` put the
packet-level simulator inside the live step loop: 8 steps whose simulated
latencies each match the pre-registered closed form to 0 ps, with
sim-native TTFT/TPOT reported off the virtual clock. The recorded smoke
JSONL also replays through the same sink offline
(`simllm.core.step_records_from_jsonl`), reproducing the live latencies
row-for-row.

The VLLM-13 flagged skeleton first slice is implemented and live-reachable as
of 2026-08-10. The expectations were frozen in commit `582d3de` before code or
runs. The four-cell request-count by prompt-length study in
`examples/vllm_skeleton_v1/RESULTS.md` passes 4/4 exact-oracle rows and 4/4
behavioral relation instances. All mirrored calls, records, and results use
one injected nonzero virtual clock; the deliberate zero-compute and schema
checks pass as fatal unscored invariants.

Exactly one initial in-process vLLM v0.26.0 smoke used the cached Granite model,
`VLLM_ENABLE_V1_MULTIPROCESSING=0`, offline Hugging Face mode, the dotted
`worker_cls`, and a 64-block logical KV pool. It reached `SimWorker`, completed
engine initialization in 0.00 seconds, generated one request with two output
tokens, and streamed two schema-tagged step records. The host was not actually
GPU-invisible: extension setup warned that no CUDA runtime was found, but
vLLM then identified a GTX 1660 Ti and selected its CUDA platform. There was
no pre-worker platform blocker, and no retry was made.

The review-triggered expectations were frozen in commit `17b7bd1` before the
fix implementation and review-round runs. The same mirror test file now
passes 37/37 tests without vLLM and all 35 applicable tests against the real
v0.26.0 worker, with two absence-only tests skipped in that environment. The
deterministic study uses literal call-sequence oracles rather than importing
implementation constants and still passes 4/4 rows and 4/4 behavioral
relation instances. The executor's documented VLLM-8 refusal now keys on the
real `SchedulerOutput.has_structured_output_requests` signal, and the phantom
worker `reset_prefix_cache` projection is removed.

Exactly one strengthened smoke ran in the review round. It reached
`SimWorker`, asserted that the runner was `SimModelRunner`, generated token id
`24577` twice to match the worker's fabricated id, and asserted exactly two
`atlahs-closed-loop-step-v1` JSONL records. The host still exposed the GTX
1660 Ti despite masking, so the genuinely GPU-invisible version of this
asserted smoke remained open at that boundary.

The VLLM-16 three-mechanism isolation study ran on 2026-08-11 from expectations
frozen in commit `25e79be`. The invalid UUID left NVML and five NVIDIA
character nodes visible. A bubblewrap device namespace achieved genuine GPU
invisibility, but this CUDA-tagged vLLM package selected
`UnspecifiedPlatform` and failed device configuration before resolving
`SimWorker`. A forced `CpuPlatform` reached the skeleton and passed every
runner, token, record-count and schema assertion, but NVML and the physical
device nodes remained visible. No original row combined both requirements, so
that diagnostic headline remains 0/3 with genuine-risk fraction 3/3.

VLLM-16 then closed in the post-specified fix round. Additive expectations
were frozen in commit `9b7f854` before implementation and the one combined
attempt. The unchanged device namespace plus the unchanged `CpuPlatform`
override passed 1/1 with genuine-risk fraction 1/1 in the same child. Before
import it had no NVIDIA entry; after the smoke, `nvidia-caps` was preserved as
a directory with mode `0755` and the character-device count remained zero.
NVML was unavailable, Torch reported zero CUDA devices and zero allocated
bytes, and the exact worker, runner, two-token and two-record smoke passed. A
CPU-tagged vLLM build is therefore not a necessary host requirement. See
[the VLLM-16 results](../../examples/vllm_skeleton_v1/vllm16_RESULTS.md).

PLAY-3 joined-token replay is implemented in `SimExecutor` and the flagged
skeleton as of 2026-08-10. Expectations were frozen in commit `edcb2b9`
before implementation or any replay run. A joined
`simllm-preplay-replay-run-v1` is selected with
`SIMLLM_VLLM_REPLAY_RUN`; construction verifies the named trace bytes, and
sampling maps each scheduler-reported output index to the exact oracle token.
The adapter accepts only an exact joined scheduler request ID. Live replay
sets vLLM's audited request-ID no-randomization mode, and a suffix-shaped
lookalike fails as unjoined. Unknown IDs, cursor gaps, exhaustion, early stop
channels, model-length overflow and admission lengths that differ from the
oracle all fail before settlement. `reset_configuration()` prevents replay
state from leaking into a later in-process engine.

The four-cell metric study served exact oracle sequences through both adapter
paths. A review-amendment study then submitted the same two requests to the
real in-process vLLM scheduler in baseline and replay modes. The scheduler
itself moved `r0` completion from step 3 to step 0; the engine-produced records
changed TTFT and TPOT by every frozen exact relation. The absent-replay path
has a tracked LF-locked JSONL pytest fixture. A final in-process vLLM v0.26.0
Granite smoke asserted external and internal identity `length-cap`, returned
token ID 38 and retained a zero-latency completion drain. Earlier live
attempts exposed internal-ID randomization and the offline wrapper's
integer-only output sort; both remain explicit in
[the PLAY-3 results](../../examples/preplay_adapter_replay_v1/RESULTS.md),
along with their post-specified regression status. Speculative decoding and
structured output remain refused. SGLang replay is not implied by this status;
the SGLang adapter has since landed and live-qualified its own replay token
source (`PLAY-7` and `PLAY-16` in
[examples/sglang_live_replay_v1/RESULTS.md](../../examples/sglang_live_replay_v1/RESULTS.md)).
The VLLM-14 zero-time coordinator slice is implemented as of 2026-08-10. Its
expectations-only commit is `29221e4`, which precedes implementation and every
result-producing target run. The import-free study in
`examples/vllm_group_coordinator_v1/RESULTS.md` passes all 4 shape cells and
both payload-scaling instances. The fixed 4,096-byte all-reduce emits one
coordinator event, 14 nested COMP-15 events, and the frozen 17-event full stack
including communicator setup. Singleton identity and the accepted VLLM-13
step/token/clock baseline both pass as fatal unscored guards.

The scored in-process vLLM v0.26.0 smoke reached `SimWorker` and
`SimModelRunner` without a vLLM fork. Two model steps emitted the frozen
coordinator order `DP, TP, DP, TP` with payloads `64, 4096, 64, 4096` bytes and
nested stack counts `32, 14, 32, 14`. The request returned token id `24577`
twice and retained exactly two `atlahs-closed-loop-step-v1` records. As in the
earlier skeleton smoke, this host exposed a GTX 1660 Ti despite
`CUDA_VISIBLE_DEVICES=`, so the run is external-runtime seam evidence but not
GPU-invisible-host evidence.

VLLM-15 is complete. Expectations were frozen at commit `25d098c` before the
implementation and runs. The
[latent-knob study](../../examples/step_sink_latent_knobs/RESULTS.md) covers
mid-prompt and prompt-completing chunks, prefix-cache completion, decode, and
attach-mid-flight translation. Every record count equals the nonempty
fabricated output rows. The adapter-produced mixed batch reduces live fluid
TTFT by the frozen 32,000 ps relative to the absent-field bypass, and a real
vLLM v0.26.0 chunked-prefill smoke emits sample counts `(0, 1, 1)` for
scheduled-token counts `(2, 1, 1)`. Manually constructed records may still
omit the optional field; v1 readers and that compatibility path are unchanged.

The TRAF-13 component slice added the observation-aware step-sink handoff on
2026-08-12. `_SimStepRuntime` binds its single virtual clock into an explicitly
observation-capable sink and passes that sink the translated `StepRecord` plus
optional `ExecutionObservations`; legacy one-argument sinks retain their exact
call contract. `DeviceRuntimeStepSink` owns observed lowering, the coarse
device runtime, completion reduction, and the returned `StepResult`. A focused
component fixture routed supplied observations through that chain, produced
200 completion events and request metrics for both scheduled requests, and
preserved the frozen serial graph and GOAL digests. At that commit these were
component and fatal-unscored identity results only.

The first registered source and component qualification stopped before every
behavioral relation, as predicted by the expectations-only commit `409b4ad`.
The four-layer skeleton invoked the observation-capable sink once with no
`ExecutionObservations` and exposed one fixed 4,096-byte `all_reduce`, zero of
the required 48 semantic Granite MoE sites, and no layer, logical-stream,
dependency, request, or completion-frontier fields. The audited active source
had not yet been translated. No placement or TTFT/TPOT row ran, so that
historical genuine-risk result remains `0/0, blocked before behavioral
execution`.

A separate pre-VLLM-22 diagnostic reached a real vLLM 0.26.0 `LLM` using the
Granite skeleton runner. Its prefill and decode steps each exposed one 64-byte
DP event and one fixed 4,096-byte TP event, still with no
`ExecutionObservations`, per-layer operation, or EP dispatch and combine site.
That historical component evidence does not change the earlier blocked
behavioral denominator.

The 2026-08-12 VLLM-22 qualification was void. The opt-in `granite-dbo`
producer at the `SimWorker` model-forward boundary translates each real vLLM
v0.26.0 scheduler step into a Granite per-layer schedule. It records source
submission order, per-rank compute and shared communication queues,
participant-local edges, microbatch request correlation and request-visible
completion frontiers. The producer derives no overlap percentage or edge from
the serial compatibility graph. Unsupported model families, TP or PP shapes,
explicit microbatch sizes, padded DBO and multi-token DBO splits fail
explicitly; VLLM-23 owns those optional shapes. The audited vLLM wrapper
supplies the event-wait argument and contains no wrapper-level global barrier,
but `deep_ep` itself was not installed. Rank-local behavior below that wrapper
is inferred rather than directly source-backed.

That live eight-rank replay emitted observations on all 32 nonempty steps. All
steps carried 24 layers and 48 unique dispatch/combine sites; 23 DBO steps
carried 96 invocations. The run is void with findings because the fatal
`ttft_exact_single_batch` guard was violated. That guard tested the same
serial-versus-observed equivalence premise required to attribute the two
in-band TPOT reductions to DBO. DBO-off steps 24 through 31 bound the measured
non-DBO residual at 1.231 percent of the mean DBO reduction on both placements,
but the failure is not orthogonal and no behavioral pass fraction is reported.

Both arms use participant-local frontiers. Their structural differences are
the open TRAF-9 whole-layer MoE ordering approximation and the observed arm's
terminal logits plus `requests-visible` fan-in. TRAF-23 owns measured
frontiers only. The retained 440,115,200 directed bytes are a pre-TRAF-25
conservation identity over the source-multiplied table and are not portable.
The adapter emits zero-byte semantic all-to-allv markers. Those are an explicit
`no-byte-evidence` observation mode, named by
`simllm.traffic.observed_routed_byte_evidence`, and they no longer stand in for
a byte check: VLLM-24 closed that P0 gap. The
producer-disabled component path passed all 64 per-step direct serial
comparisons and both accepted graph and legacy diagnostic GOAL hashes. See
[the observed-schedule results](../../examples/vllm_observed_schedule_v1/RESULTS.md).

The 2026-08-13 TRAF-13 requalification drove the same unmodified producer
through a third, structure-matched arm and measured what the void run could
only name. Adding cross-microbatch serialization edges and nothing else
isolates DBO at 1,450,472.652 ps per decode step on one node and
13,051,993.043 ps across nodes, 99.6 percent of the communication ceiling that
the frozen routed table allows. The producer's structural signature is a
+17.97 microsecond layer-ordering shift against a -17.97 microsecond terminal
frontier, which cancel because the LM-head compute is relocated rather than
added; the remainder is the microbatch split's byte accounting. On the
single-batch prefill the serial and observed arms are now exactly equal on both
placements. That study covered the traffic-side decomposition but deliberately
left the adapter-owned qualification to a later closure. See
[the observed-overlap results](../../examples/vllm_observed_overlap_v1/RESULTS.md).

VLLM-22 is complete. Expectations were frozen at commit `6459c3c` before
implementation and the first measured run. The closing qualification drove
the real eight-rank vLLM v0.26.0 replay through all 32 nonempty steps and the
supported `ExecutionObservations` to `CompletionEvent`, `StepResult`, TTFT and
TPOT chain. Its three genuine-risk instances passed: the producer reduced
per-request TPOT by 1.436193 percent on one node and 11.587805 percent across
nodes, and the absolute reductions scaled by 8.999138 across the ninefold
link-rate change. No fatal guard was violated.

All 32 steps passed independently derived submission-order, dependency,
correlation, rank, logical-stream, completion-frontier and original-request
identity checks. Sequential single-batch comparison preserved full reducer
history before requiring exact graphs, execution events, timestamps,
completion order, `StepResult` and request metrics. The source audit names
the cooperative DBO wrapper, shared compute and communication streams and
DeepEP event waits, and found no overlap knob or compatibility-derived edge.
The disabled real replay made one one-argument legacy sink call per step and
matched the independent serial reference through the standard exact artifact
comparator for record, graph, diagnostic and graph-derived GOAL, execution,
completion and request-metric bytes. A tracked test calls that actual wrapper
without vLLM or `third_party` and proves the lock fails under one-byte
mutations. See
[the producer qualification results](../../examples/vllm_producer_qualification_v1/RESULTS.md).

VLLM-24 is complete. Expectations were frozen at commit `20f6017` and amended
at `1a4db9b`, both before the harness and every result-producing run; the
amendment corrected two frozen rule statements that were written as if every
routed byte leaves the owner, which is false for combine. The independent guard
lives in `simllm.traffic.routed_conservation` and runs on the full-step routed
plan from both the observation-aware lowerer and the serial renderer. Its
ownership side is built from the record's per-request scheduled token counts,
the declared `RoutedMoeSupply.engine_rank` and the model geometry, none of which
comes from the per-token routing walk that produces the byte table it inspects.
Five rules apply to every routed representation and four more need
deduplicated captured routing; the uniform destination approximation is
deliberately exempt from those four, because it never merges experts that share
a destination.

The study ran the captured Granite routing at EP worlds 2 and 8 against a
source-replicated arm that reproduces the pre-TRAF-25 shape. All 8 fatal guards
held and 5 of 5 executed scored instances passed, against a frozen denominator
of 9. At EP world 8 the replicated arm emitted 42,656 hops against an 8,448-hop
bound and was detected; at EP world 2 it emitted 2,112 against the same bound
and was not, which is a first-principles certainty rather than a measurement,
since a two-rank world admits at most one remote owner per token-layer. The
four unexecuted instances are the frozen decode cell: the frozen capture carries
22 prefill tokens and zero decode tokens, so that cell cannot be built from it
at all. A labeled post-specified one-token prefill chunk behaved as the frozen
decode cell predicted and is reported separately. See
[the conservation results](../../examples/routed_byte_conservation_v1/RESULTS.md).

VLLM-6 is complete. Expectations were frozen at commit `20f6017` before the
implementation and every run, replacing the earlier post-specified component
result that could not close the clause. The geometry reader now follows vLLM's
own resolved MoE parallel shape: the expert world is the flattened
`dp * pcp * tp` rather than `dp` alone, expert parallelism leaves the expert
weights entirely un-tensor-sharded while its absence shards them across that
whole flattened set, the global expert count includes the EPLB redundant
copies, and the per-rank local count follows vLLM's uneven remainder
distribution. An expert world wider than the expert count is refused rather
than handing a rank no experts. `SimExecutor` derives its expert group in
vLLM's `ExternalDP x DP x PP x PCP x TP` layout order, which excludes the other
pipeline stage, and binds it once to an expert-group-capable sink only when
expert parallelism is actually in use.

That study passed 22/22 scored instances with 5 of 5 fatal guard cases held,
over 12 geometry cells, 5 rank layout cells, 3 corrected directions and the two
binding cells. The parallel side of every cell was re-derived against the real
pinned `vllm.config.ParallelConfig` in a separate interpreter; 13 of 17 cells
constructed and agreed exactly, while vLLM v0.26.0 itself refuses prefill
context parallelism combined with data parallelism and the probe could not
supply the launcher convention the ExternalDP cell needs. See
[the geometry results](../../examples/vllm_moe_geometry_v1/RESULTS.md).

The pre-play framework oracle adds a separate, inert-by-default vLLM general
plugin. `VllmCpuRunner` enables it only inside an isolated CPU process. The
plugin observes the stock `CPUWorker`, `CPUModelRunner`, v1 KV manager, block
pool and scheduler. It records allocation, prefix-hit, eviction, preemption
and release decisions after the owning framework method decides them. It also
measures CUDA allocator bytes before and after model load and rejects any
increase.

The vLLM 0.26.0 CPU MoE path exposed one important capture gap: setting
`enable_return_routed_experts` allocated a response tensor, but the monolithic
`CPUFusedMOE` path left that tensor filled with zero because the built-in
callback is attached to the modular route. The plugin does not use those
zeros. It observes the exact expert IDs returned by
`cpu_fused_moe.select_experts` immediately before the unchanged expert kernel
uses them and passes the same IDs into the stock request capturer. The
framework remains the sampling, scheduling, dispatch and KV authority.

The 2026-08-12 study built vLLM 0.26.0+cpu from source, reached
`CpuPlatform`, `CPUWorker`, `CPUModelRunner` and Granite on CPU, and observed a
zero-byte CUDA allocation delta in both capacity cells. All three framework
outputs matched the Transformers oracle exactly. Every one of 1,512 aligned
routing rows was an order-only difference with the same selected expert set
and zero changed all-to-all bytes. The detailed evidence is in
[the framework-oracle results](../../examples/framework_oracle_v1/RESULTS.md).

VLLM-30 is complete. The 2026-08-25 qualification moved the pin to vLLM
0.27.1 at source commit `6e448d0ea9bf3d88d898b65449ca6dc2aec170ac`.
The native registry retains Kimi K3, Qwen3.5 and every required Granite
family. Executor, worker, communicator, serializer, placement and extraction
tests pass against the installed release, and both CPU-only in-process live
paths reach their intended seams. The worker mirror now carries the renamed
sleep fields and refuses vLLM fault tolerance before its device-backed worker
sentinel can start. Repeated Granite extraction produced the new canonical
inventory recorded in
[the pin-bump results](../../examples/framework_pin_bump_v1/RESULTS.md); the
v0.26.0 inventory and its study remain unchanged historical evidence.

The CORE-51 first slice reaches the real vLLM v0.27.1 disaggregated-prefill
control seam under `SimExecutor`. One eight-worker prefill engine hands its
stable session request to one eight-worker decode engine through the
scheduler-side connector and the shared virtual clock. All four frozen TTFT
decompositions have 0 ps residual, and all six behavioral relations pass.
The workers deliberately move no KV tensor because simulated GPUs allocate no
paged KV storage. The concurrent extension admits multiple requests across
one-plus-one, one-plus-two and two-plus-one pool ratios, conserves all 144
request lifecycles and exposes stock-scheduler batches as wide as eight. Its
exact throughput curves are live, while the frozen nondecreasing delay claim
is refuted and remains VLLM-35 through VLLM-39; see
[the concurrent-session results](../../examples/pd_session_concurrent_v1/RESULTS.md).

The imported-surface follow-up prices only the decode pool from two MEASURED
Granite rows in the merged Hopper candidate record and keeps batching service
separate from live scheduler queue wait. It conserves 2,304 request
lifecycles across 36 frozen cells and observes increasing per-token request
delay on all 30 segments. Scheduler queue wait dominates from the first 250
to 500 requests/s segment even while imported batch service per token falls.
Only 1 of 24 frozen held-out bands holds, refuting the queue model and its
1,056.6 and 2,113.2 requests/s predicted knees. The monotonic-delay claim is
validated, but the attempt is exposure-contaminated by a disclosed
pre-reader reconnaissance command, so VLLM-39 and VLLM-35 remain open on the
clean VLLM-40 repetition. VLLM-41 owns the distinct lower-load queue-onset
residual; see
[the imported-surface result](../../examples/pd_session_load_delay_v1/RESULTS.md).

The clean VLLM-40 repetition subsequently validated increasing delay on all
30 segments from 250 to 8,000 requests/s and closed VLLM-35, VLLM-39 and
VLLM-40 without changing the frozen model. VLLM-41 then froze and ran 78
lower-load cells from 50 to 250 requests/s. Its surface-and-arrival-only model
predicted a central onset at 225 to 230 requests/s, with 220 to 225 also
admitted by the measured-surface uncertainty. All six observed configurations
instead share the earlier 210 to 220 requests/s first queue-dominated segment,
after five non-queue-dominated segments. The run conserves 4,992 admissions,
handoffs and terminals plus 19,968 decode tokens at zero TTFT residual. All 30
held-out scheduler-wait bands hold, while only 14 of 30 separately scored
batching-service bands hold. VLLM-41 closes on the common sub-250 onset;
the successor phase-complete, service-only predictor advances the shared clock
through independently frozen prompt service and handoff before pricing decode
batch membership from the independent measured service surface. All 48
non-held-out and all 30 held-out bands hold, conserving 4,992 admissions,
handoffs and terminals plus 19,968 decode tokens at zero TTFT residual. This
qualifies VLLM-42 for the integrator's atomic registry and index closure with
no VLLM-50 residual. The common 210 to 220 requests/s onset and validated 250
to 8,000 requests/s direction remain settled and were not rescored; see
[the batching-service result](../../examples/pd_session_batching_service_v1/RESULTS.md).

The same live driver now accepts pool-specific content-addressed lookup
bindings for CORE-53. The retained candidate study selected its exact decode
row twice and surfaced candidate status without a calibration claim. Both
record-absent runs retained all accepted KV bytes and timestamps, but the
frozen complete-result byte guard was voided by vLLM's fresh pool-local request
identifier suffixes. The independent
[native identity study](../../examples/pd_session_identity_v1/RESULTS.md)
closes CORE-58: both fresh native processes match all four cells exactly after
excluding only those two root members, and all accepted compact values remain
unchanged. CORE-53 retains COMP-73's target-record coverage requirement; see
[the session kernel-cycle result](../../examples/pd_session_kernel_cycle_v1/RESULTS.md).

The DeepSeek-V3 configuration surface now publishes a complete logical
inventory beside SGLang's structurally identical record. Its physical code
objects and observed launches remain absent by design and name VLLM-38 as the
framework-owned join; see
[the DeepSeek inventory results](../../examples/model_extraction_deepseek_v3_v1/RESULTS.md).

VLLM-19 is complete. Frozen by expectations-only commit `bfd843c1` before
implementation and scored execution, `OBSERVED_SCHEDULE_COMMUNICATOR`
(`SIMLLM_VLLM_OBSERVED_SCHEDULE=communicator`) projects each step's recorded
`SimGroupCoordinator` `CollectiveWork` events (`all_reduce`, `all_gather`,
`broadcast`, `send`, and `recv`) through `observations_from_coordinator_events`
and `CommunicatorRuntimeStepSink` onto the single `CoarseDeviceRuntime` and
`CompletionReducer` authority (`check_completion_event_projection` verified on
every step), while leaving `simllm/adapters/vllm/communicator.py` byte-for-byte
unchanged (`0` coordinator clock mutations) and preserving `observed_schedule="off"`
records, `MirroredCall` sequences, tokens, and completion order exactly. On
scored `run5` across live `vLLM 0.27.1` (`SimWorker` skeleton) and live SGLang
(`SGL-13`), all `6/6` fatal guards, `6/6` prospective relations (`0 ps`
closed-form residual across all `5` operations at `W in {1, 2, 4, 8}`, exact
`+{0, 40_960, 61_440, 71_680} ps` TP and `+61,760 ps` `DP=2, TP=4` `TTFT` and
`TPOT` shifts at `800 Gbit/s`, `4` cross-node RNIC WQEs per step with `2.0x`
fabric scaling from `72,320` to `72,960 ps` under `DP=2, TP=8`, and `2.0x`
rate-halving deltas), and `8/8` refusal controls passed
(`calibration_claim: false`); see
[the communicator runtime-projection results](../../examples/communicator_runtime_projection_v1/RESULTS.md).

The first VLLM-11 normalization slice is complete. The ordered bridge
qualifies one stock manager against a pinned uniform geometry, maps native to
stable logical request IDs, and emits only sidecar-witnessed aggregate-pool
`KvCacheWork`: exact new block IDs, prefix bind then touch, release then free,
eviction before the allocation that reuses a cached block, and a
capacity-shaped recompute interval after preemption. The bridge fails closed
on an unknown sidecar kind. The pool block byte shape is derived exactly as
two times layers times KV heads times head size times dtype bytes times block
tokens. Every operation is a read-only projection of the CPU-oracle sidecar
and has zero service bytes; vLLM remains the cache authority.
`SIMLLM_VLLM_ORACLE_SCOPE=kv` installs only the same stock manager, block-pool
and preemption observers for deterministic simulated-worker capture; the
unset scope retains the accepted full CPU-oracle plugin bytes. The supported
vLLM v0.27.1 pin has no `max_num_partial_prefills` or
`max_long_partial_prefills` scheduler fields, so neither appears in adapter
configuration or causal provenance. This first projection is no complete evidence of
a lifecycle; the levels `v2` and `v3` below and the KV service by layers add the rest.

The nonvoid
[surrogate conformance study](../../examples/surrogate_conformance_v1/RESULTS.md)
runs the pinned vLLM 0.27.1 engine in process and retains each native
`SchedulerOutput` beside the adapter projection. All native-versus-projection
guards pass, as do the source hash, causal tuple, token conservation and
end-to-end mutation guards. The bridge therefore supplies a valid oracle for
this frozen comparison, but the framework-free surrogate is not certified:
14 family rows miss, including block-lifetime identity and prefix-cache token
intervals. The bridge's pre-decision `RESERVE` limitation remains explicitly
unscored under the governing amendment; the result neither closed nor widened
VLLM-11 and VLLM-44 through VLLM-47, which other studies closed. Certification
is scoped to this scheduler pin and must be re-earned after every pin bump.

Setting `SIMLLM_VLLM_ORACLE_KV_DETAIL=v2` upgrades the oracle sidecar to
`simllm-vllm-framework-observation-v2` and normalizes through
`simllm-vllm-kv-projection-v2`, closing VLLM-44 and VLLM-47 while leaving the
default `v1` sidecar, `v1` projection and oracle-disabled streams
byte-identical. The `v2` observer instruments `Scheduler.schedule`,
`KVCacheManager` and `BlockPool` around every `allocate_slots` decision,
recording `VllmKvReserveDecision` attempts (`attempt_id`, `attempt_index`,
`allocation_epoch`, `outcome`, `consequence`, and native `correlation_id` across
admitted, `preempted-running`, retry and `deferred-waiting` paths), exact pre-
and post-transition block reference counts and hash residency, `TOUCH` (`0 -> 1`
on reclaimable cached blocks) versus `RETAIN` (`k -> k + 1` on live shared
blocks), zero-byte metadata `WRITE` commits on `BlockPool.cache_full_blocks`,
and `FREE` strictly on discarded unhashed blocks (`usable_blocks =
num_gpu_blocks - 1` after `BlockPool.null_block`). Every `v2` stream replays
cleanly through `KvLifecycleLedger` at zero live, reclaimable or free-unhashed
block residual against live `BlockPool` state; see
[the native KV ownership study](../../examples/vllm_kv_ownership_v1/RESULTS.md).
Setting `SIMLLM_VLLM_ORACLE_KV_DETAIL=v3` (`simllm-vllm-framework-observation-v3`
and `simllm-vllm-kv-projection-v3`) extends `v2` without altering `disabled`,
`v1` or `v2` outputs: it records admitted `allocate_slots` full-table
`slot-write` token spans, cross-checks them 1-to-1 against `SimModelRunner`
`runner-kv-step` per-layer write byte conservation, orders `BIND_PREFIX` ahead
of `RESERVE` on mixed prefix/allocation admissions, and groups `RELEASE` by
homogeneous post-release reference count followed by unhashed-only `FREE`,
closing DEPLOY-20 across all six F6 and F7 cells in
[the surrogate F6 KV-accounting study](../../examples/surrogate_f6_kv_accounting_v1/RESULTS.md).

`SIMLLM_VLLM_KV_SERVICE=per-layer` closes VLLM-46 and VLLM-11. `follow_oracle_rows`
hands the rows of the observer to a reader in the same process, `VllmKvStream` projects
them while the engine runs, and `LayerKvObserver` adds the reads and writes of every
layer. On 17 cells with the live vLLM 0.27.1 engine all 104,820 accesses are the frozen
ones, in step, layer, request, tokens and blocks, and on 16 of them the calls of vLLM's own
CPU worker name the same. Every step takes exactly its writes longer, TTFT and TPOT grow
by the frozen fractions, and the ledger follows the engine's pool block by block. Without
the setting all records, results, runtime reports, observer files and projections keep
their bytes; see [the study](../../examples/vllm_layer_kv_service_v1/RESULTS.md).
VLLM-46 was VLLM-42 on the branch of the surrogate loop. It got its number at the
integration, because the queue-onset publication uses VLLM-42 for another residual.

## Open tasks

Folded 2026-09-07 (maintainer triage): VLLM-21 into VLLM-48. The in-situ
communicator wall-service seam measures the same Python dispatch, custom-op
indirection and synchronization stalls VLLM-21 named, and VLLM-49 runs it on
A100. VLLM-43 stays permanently reserved and unassigned: the queue-onset freeze
pre-registered it for differing onset segments and the run resolved it unused,
so its frozen bytes keep the name and no new task may take it.

### Precision

- VLLM-52 (Precision; P1; L): qualify dense pipeline timing against physical
  serving captures. Replace the declared pairwise receiver all-gather,
  zero metadata/sampling transport cost, stage-fused compute and default
  eight-slot coarse topology with observed algorithms, host service, final
  stage sampling cost and explicit device placement. VLLM-12 owns native
  capture, COMP-35 owns AMD peer/RCCL calibration and TRAF-54 owns collective
  protocol fidelity. Add overlapping-request critical-path attribution to
  the PP `StepResult`; current returned completions determine token times,
  but do not publish per-request additive decompositions. Freeze matched
  resident-KV decode shapes and compare stage boundaries, bytes, token
  intervals and throughput with and without the refined terms. Target <=10%
  median error in calibrated cells and <=15% on a separate holdout; preserve
  the exact PP1 bypass and report fit error separately from mechanism tests.

- VLLM-4 (Precision; P1; L) (remaining half): a paced-mode run whose TTFT/TPOT
  are compared with a real capture, a `vllm serve` run confirming the drain
  record lands under the `EngineCore` busy loop (source-verified only; the
  in-process loop is confirmed to never issue it), and the scheduler-side
  invariants
  under the fabricated executor: prefix-cache hit accounting with shared
  prefixes longer than one KV block (the 2026-08-04 smoke's shared prefix
  was shorter than the 16-token block, so hits were legitimately zero), and
  preemption behavior under KV pressure. Run only after the calibrated
  compute table and CORE-3 are ready, since CORE-4 and CORE-5 have landed.
  Use the identical vLLM commit,
  model, parallel configuration, request trace, seed and warm-up policy in
  simulation and silicon. Stage the comparison as single-GPU compute,
  eight-GPU intra-node, two-node rail-RNIC, offered-load sweep, KV pressure,
  chunked prefill/preemption, and mixed/bursty arrivals. Report p50, p90, p99
  and p99.9 TTFT/TPOT plus request queue, KV wait, kernel, collective, DMA,
  WQE/NIC, flow-completion and control-delay components. Calibrate only the
  early stages; hold out later stages, and choose the next accuracy task from
  their attributed residuals rather than aggregate error alone.
- VLLM-48 (Precision; P1; M): observe the wall service of every stock vLLM
  communicator invocation executed inside a live model-runner step. Bracket
  GPU calls with CUDA events and CPU calls with a monotonic host clock, then
  attach the collective kind, payload bytes, world size, group tag, layer
  metadata, timer and environment identity through an optional versioned
  `StepRecord` field. An absent field must preserve every accepted capture and
  byte-locked fixture exactly. Compare captured service with the aggregate
  collective-floor authority only at matching kind, byte and rank coordinates;
  refuse a capture/calibration environment mismatch by default and stamp an
  explicit acknowledgement into every deliberately accepted mismatch. Local
  closure requires a pinned vLLM 0.27.1 CPU source build running tensor
  parallel size two over gloo, exact captured-call and metadata conservation
  against the independently frozen Granite step population, exact shape
  reproduction over two fresh live runs, strict old-load and new-round-trip
  schema evidence, mutation controls for every scored family, and both the
  comparator refusal and acknowledgement paths. Local service values remain
  environment-labeled and unscored. The retained campaign includes attempt 2,
  in which both live runs completed and captured 100 calls but the original
  request-identity guards failed, making that attempt VOID with no behavioral
  score. A post-attempt-2 harness-reality amendment at `ad98074` pins vLLM's
  exact logical-ID plus eight-hex-character internal suffix rule from
  `vllm/v1/engine/input_processor.py:249` and requires fresh evidence. Attempt
  3 predates that amendment and is diagnostic only. Fresh attempt 4 passed
  every fatal guard under the amendment but scored five of seven: both M1
  instances expected a final logits `gather`, while standard vLLM executed
  `all_gather`. `LogitsProcessor` stores the platform's all-gather preference
  (`vllm/model_executor/layers/logits_processor.py:55`), the platform interface
  default returns true (`vllm/platforms/interface.py:1102`), and CPU inherits
  that default (`vllm/platforms/cpu.py:42`), so the freeze was wrong about the
  standard cross-platform logits path rather than this CPU build. The retained
  refutation leaves this task open. Closing the kind family requires successor
  expectations committed before another pair of fresh runs; no observed run
  may be relabeled as closure.
  VLLM-21's calibration clause folded here 2026-09-07: hold out at least one
  model and group size, require the modeled median and p95 call cost within a
  pre-registered relative or additive band over a frozen payload, group-size
  and call-mode matrix, then verify the signed TTFT/TPOT effect and the exact
  zero-cost bypass baseline; VLLM-49 carries the A100 lane.
- VLLM-49 (Precision; P1; L): run the VLLM-48 in-situ seam on the A100
  multi-GPU lane and score real collective service against an aggregate-floor
  calibration from the same A100 environment. The standard tensor-parallel
  logits path is expected to use `all_gather`, following the pinned platform
  default identified by VLLM-48, unless the A100 source pin explicitly
  overrides it. Freeze payload, rank and collective-kind sweeps before capture;
  state serialization and topology bounds before reading service values;
  require exact coordinate coverage and explain every floor violation or
  residual outside the registered band. Exercise the deferred CUDA event
  resolver, confirm that the model-step thread does not wait for event
  synchronization, and prove ordered record flush at process shutdown. A
  cross-environment acknowledgement is diagnostic only and cannot close this
  task. Carry the accepted service comparison into at least one signed time to
  first token or time per output token consequence while the capture-disabled
  baseline remains byte-identical.

- VLLM-51 (Precision; P1; M): finish absolute CPU loop attribution on a
  host that meets the frozen 10 percent repeated-median fatal guard, with
  instrumented versus plain loop cost within the separate 5 percent allowance.
  The controlled `examples/vllm_step_loop_cost_v1` attempt retained the exact
  128-request workload, eight-core affinity mask `ff000000`, one-thread timing
  and no concurrent local suite, but drift still reached 38.98 percent and
  made the attempt VOID. Every other evaluated fatal guard held. Instrumented
  versus plain medians differed by 6.72 to 23.09 percent; the reference gap
  was 11.84 percent despite a 0.032337 percent sum-of-phase-medians residual.
  The record names `Scheduler.schedule` as dominant by profile self time and
  reports roughly proportional scheduler cost with running requests and
  increasing allocation call cost with blocks touched; free-cost scaling is
  unidentifiable because every free releases six blocks. These remain
  diagnostic observations until fresh evidence meets the timing guards.
  Preserve the original source, workload, identity and accounting guards and
  validate the absolute per-request and per-block costs. The historical
  139,552,358 ns is a complete workload over 258 steps, with both scheduler
  work and `_observe_outputs` cumulative-token validation; no inherent-cost
  or removable-fraction claim is certified. DEPLOY-21 is unchanged.

### Completeness

- VLLM-45 (Completeness; P2; L): normalize stock vLLM offload connector swap
  and transfer events into the same pool and request identity envelope. The
  first bridge deliberately covers the recompute-only stock scheduler and
  emits no `SWAP` or `TRANSFER`. Observe source and destination pools, tier,
  blocks, token interval and exact bytes from the connector objects, reject a
  partial cross-pool join, and require the connector-disabled bridge,
  scheduler records and accepted oracle sidecar to remain byte-identical.

- VLLM-38 (Completeness; P2; L): join the published DeepSeek-V3 logical
  inventory to vLLM's physical MLA, routed-expert, shared-expert, dense and
  MTP launches on supported target silicon. Extend VLLM-12's source-backed
  producer with the DeepSeek operation identities and bind every launch by
  COMP-6's exact graph, operation and ordinal keys. Reject a missing or
  ambiguous family before emitting a partial physical envelope. With the
  DeepSeek capture absent or disabled, preserve both published logical
  inventory bytes, every StepRecord and every existing physical capture byte
  exactly.

- VLLM-12 (Completeness; P1; L): add a thin source-backed producer for the
  supported model runner's physical device schedule. Emit one concrete
  `ExecutionGraph` instance, a total set of observed
  `OperationImplementationBinding` records for noncollective launches and a
  total set of `CollectiveDeviceStageBinding` records for supported
  GPU-resident NCCL/RCCL stages under the same identity envelope as the compute
  profile. Preserve
  CUDA or ROCm stream and program order, event waits, physical kernel launches,
  supported NCCL/RCCL launch and chunk boundaries, and synchronous or
  asynchronous completion frontiers. Bind per-step shapes and framework KV
  events without inferring concurrency from aggregate phase timings. This
  adapter owns
  framework observation only: COMP-6 owns the generic identity projection and
  totality checks, while compute and runtime own replay, service timing,
  `CompletionEvent`, `StepResult`, TTFT and TPOT. VLLM-23 owns expansion beyond
  the currently accepted model and shape modes. When this producer is disabled
  or absent, preserve every accepted executor and worker record, event sidecar,
  sink call, timestamp, token and completion order exactly. Reject unsupported
  or incomplete capture before emitting a partial graph or either binding set.
  COMP-6 alone owns the separate topology projection and template hash.
- VLLM-13 (Completeness; P1; L) (remaining GPU-present half after the flagged
  skeleton): the skeleton DP coordination half has landed through
  `SimGroupCoordinator`, including consumption of its local padded-token
  projection into `StepRecord.num_tokens_after_padding`. Add the GPU-present
  mode that runs stock `Worker.init_device`, preserves its
  distributed groups and memory snapshot, respects the upstream V1/V2 runner
  selection, and then rebinds `self.model_runner`. Couple runner work to the
  simulated GPU service and NCCL path, including BACK-20 submission in
  GPU-initiated mode, then serve runner-internal DP coordination through those
  preserved real groups. Enable and validate device-free async multiprocessing,
  Ray, and external-launch execution, which this first slice rejects before
  their device or ownership assumptions can run. Every run must declare the
  CQ consumer and how completion reaches the model runner through BACK-20 and
  CORE-5. The executor-level `SimExecutor` and the gated skeleton remain
  supported without behavior changes. VLLM-12 device-schedule capture uses the
  same seam.
- VLLM-14 (Completeness; P1; L) (remaining after the zero-time first slice):
  the name-mirrored `SimGroupCoordinator`, shape-only results, rank-membership
  surface, boundary observations, `CollectiveWork` lowering, COMP-15 call, and
  copied-runner TP and DP calls have landed. Keep that narrow interface aligned
  with the pinned supported model paths and bind it into VLLM-13's later
  GPU-present runner mode without changing the skeleton or executor bypasses.
  Custom-allreduce, symmetric-memory fast paths, and off-main-path calls remain
  omitted or inert unless a supported study opts into them. SGL-11 remains the
  untouched SGLang half and should reuse this torch-optional shape/event base.
  This ID explicitly excludes calibrated call timing claims: VLLM-20 and
  VLLM-19 have closed native COMP stack entry routing and metric-live runtime
  projection, while VLLM-48 (VLLM-21 folded into it) owns real-call timing
  calibration on the landed CORE-4 and CORE-5 runtime and reduction path.
- VLLM-23 (Completeness; P2; L): extend the source-backed observation producer
  beyond the implemented Granite TP1, PP1, uniform one-token decode boundary.
  Add exact request and token-interval correlation for multi-token or padded
  DBO splits, explicit `ubatch_size`, TP greater than one and PP greater than
  one. The current path rejects each shape before emitting a plausible
  schedule. Acceptance must exercise every enabled shape through traffic
  rebinding and request completion while preserving those explicit refusals,
  the implemented Granite schedule and the producer-disabled serial path
  exactly.

- VLLM-8 (Completeness; P2; L): generate-only today. Speculative decoding and
  structured output are refused with explicit errors (fabricated tokens would
  silently model 0% draft acceptance or first-token grammar deaths); pooling
  models (`pooler_output`) and encoder/multimodal inputs are serviced with
  empty or `None` answers rather than fabricated outputs. The dense PP path
  explicitly rejects other architectures, LoRA, KV transfer, DP/context/sequence
  parallelism, DBO and asynchronous scheduling. Extend each with captured
  stage/tensor semantics and an exact disabled-path regression before enabling it.

- VLLM-53 (Completeness; P2; M): export a run with several pipeline stages as
  one GOAL trace. `SimExecutor.render_goal_trace` refuses it, because it chains
  whole steps and the stages of consecutive steps overlap. Give every stage its
  own ranks and compute chain, carry the stage-boundary transfer and the return
  of the sampled token that the dense pipeline timing already prices, and let a
  step start on a stage as soon as that stage is free. An export with one stage
  must stay byte-identical.

- VLLM-54 (Completeness; P2; M): count the time in the queue. The executor
  never learns when a request arrived, so `SimStatLogger` starts the time to
  first token at the first schedule unless a step sink reports request metrics.
  Carry an arrival in virtual time from the load generator to the statistics,
  under its own `ttft_origin`, for the in-process engine and for `vllm serve`.
  Without an arrival the rows must stay byte-identical.

- VLLM-55 (Completeness; P2; S): step files for several data-parallel replicas
  and API servers. The engine cores of one deployment inherit one environment,
  so `SIMLLM_VLLM_STEP_RECORDS` and `SIMLLM_VLLM_STEP_RESULTS` name the same
  files for all of them, and the stat logger refuses the combination. Give every
  replica files of its own and every logger the matching pair. A single replica
  keeps the names as given.

- VLLM-56 (Completeness; P2; L): deployments beyond the derived all-gather form.
  Four are refused: prefill context parallelism, which changes the groups; an
  architecture whose split of the tokens has not been read; LoRA adapters, which
  add an adapter index of 4 bytes to every token; and quantized activations,
  which send one-byte vectors with their scales. Two are not. The TRT-LLM kernels
  that vLLM prefers on Blackwell send the scores of all experts instead of the
  selected ones: with 128 experts and 8 selected, 256 bytes per token in place of
  64. And without expert parallelism several engines still gather their tokens,
  because vLLM then shards every expert over all of them; the executor warns and
  prices neither that traffic nor the work on the tokens of the others. Each needs
  the bytes and the groups of the pinned code as its check, and the forms that are
  derived today must stay as they are.
- VLLM-57 (Completeness; P2; L): the expert geometries of vLLM that the reader still
  refuses. Latent attention (`DeepseekV2ForCausalLM`, `DeepseekV3ForCausalLM`) has
  projections that the dims cannot hold. `GraniteMoeSharedForCausalLM` runs a shared
  MLP with a width of its own beside every mixture. Where the tensor-parallel ranks
  split the tokens of an expert layer, each one computes a shared expert whole for its
  own part. A model with several groups of experts keeps a round-robin map under some
  backends. Every other class with experts was not read. The earlier reader took six of
  them for fully routed stacks without a word: Llama 4, which has a shared expert;
  Jamba, whose layers alternate; and LongCat-Flash, Qwen3-VL-MoE, Mellum and
  MiMo-V2-Flash, whose experts got the width of a dense layer. So a class enters
  `EXPERT_FIELDS_BY_ARCHITECTURE` only after its code was read. Each needs the layers
  that vLLM's own constructors build and the collectives that its forward code calls as
  the check, and the refusal is the path to preserve until then.
- VLLM-58 (Completeness; P2; L): the KV service by layers beyond one worker on one GPU.
  `SIMLLM_VLLM_KV_SERVICE=per-layer` refuses several tensor-parallel, pipeline or
  data-parallel ranks, whose caches are parts of the same blocks; asynchronous scheduling,
  which changes the block pool for the next step before this one has run; speculative
  decoding, which writes tokens that it later takes back; KV connectors, which load and
  store blocks on their own; and `SimExecutor`, which has no model runner. On the other
  side `DeviceRuntimeStepSink` serves the operations of one rank only, with one
  computation for each layer and without launch costs. Each case needs the accesses of an
  untouched worker as its check, as the study of VLLM-46 has them, and the refusal is the
  path to preserve until then.
