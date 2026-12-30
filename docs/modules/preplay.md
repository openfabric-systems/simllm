# simllm.preplay

Offline CPU inference oracle, a separate module beside the simulator: run
the actual model, slowly and exactly, to pre-compute each request's
data-dependent outcome, then replay those outcomes so the fast simulation
never has to fabricate them.

## Why

The simulation replaces model execution, so every decision the real model
would make is otherwise fabricated: output token ids (one fixed
mid-vocabulary id on the absent-replay path), output length (drawn from a
workload distribution unless a joined replay run pins it), and MoE expert
routing (uniform only when no `RoutedMoeSupply` is attached). Those
decisions feed
back into exactly the things the simulation promises to keep real: the stop
position drives scheduler-visible completion and batch composition, token
identity drives prefix-cache hits, and routing drives the all-to-all
traffic shape. The pre-play oracle runs the real model once on CPU (very
slow, but exact and GPU-free) and freezes those decisions per request.
Replay then keeps the frameworks' real control behavior while every
request's route, length and output are predefined, which is what lets the
skeleton coupling mode (VLLM-13) run its name-mirrored virtual functions
and still produce a real simulation.

## Interface

The surface other code uses, all exported from `simllm.preplay`:

- **Capture.** `TransformersCpuRunner` is the baseline runner; `VllmCpuRunner`
  and `SglangCpuRunner` capture through the real frameworks. Each is
  configured by `SamplingConfig` and `SamplingMode` and yields a
  `PreplayTrace` or `FrameworkPreplayTrace` of `RequestTrace` and
  `ForwardTokenTrace` records with per-layer `LayerRouting`.
- **Artifacts.** `PREPLAY_TRACE_SCHEMA`, `FRAMEWORK_PREPLAY_TRACE_SCHEMA`,
  `ROUTED_EXPERTS_SCHEMA`, `ROUTING_ARENA_SCHEMA` and
  `PREPLAY_REPLAY_RUN_SCHEMA` tag the on-disk forms. `PreplayTraceWriter` and
  `PreplayTraceReader` stream them per request, and the `write_*` and
  `validate_*` families are the only supported way to emit or accept one.
- **Join.** `RequestArrival` plus a trace joins into `PreplayReplayRun` of
  `JoinedRequest` records, which is what pins each request's arrival, output
  length, stop reason and routing for a replay. `join_preplay_arrivals` reads a
  v1 trace and `join_framework_arrivals` a v2 one; both produce the same run
  record, and `read_replay_oracle_requests` is how a replay reads either named
  trace. The v2 join also returns a read-only
  `FrameworkKvReconciliation` beside the run.
- **Routing supply.** `RoutingArena` with `RoutingArenaIndex` and
  `RoutingArenaRequestView` is the packed per-token routing form the traffic
  expansion consumes; `RoutingReference` names the artifact a run used.
- **Observed dispatch.** `ObservedTokenDispatch` and `ObservedLayerDispatch`
  under `OBSERVED_DISPATCH_SOURCE` carry framework-observed routing, and
  `KvCacheEvent` with `KvEventKind` carries the framework's own KV decisions.
- **KV reconciliation.** `FRAMEWORK_KV_RECONCILIATION_SCHEMA` tags the
  read-only `FrameworkKvReconciliation` of `KvRequestReconciliation` rows,
  `KvAgreement` classes and `KvDefect` codes that
  `reconcile_framework_kv_events` produces from a v2 capture beside a joined
  run. `PRESSURE_RECONCILIATION_SCHEMA` tags `PressureRegimeReconciliation`,
  `RequestPressureReconciliation`, `PressureCapacityComparison`,
  `PressureMechanism` and `PressureDefectCode` produced by
  `reconcile_pressure_capture` and `compare_pressure_capacity_pair` to separate
  admission deferral from true scheduler recompute across paged-block
  capacities.

## Design

- **Runner.** Given the model identity (name, revision, dtype, tokenizer
  hash) and a request set, run inference on CPU with greedy decoding or
  seeded sampling. Capture per request: the output token ids, the output
  length and stop reason, plus per forwarded input token, per MoE layer, the
  top-k expert assignments. This includes every prompt token in the prefill
  forward and every nonterminal generated token forwarded during decode.
  `TransformersCpuRunner` remains the baseline. `VllmCpuRunner` captures the
  stock vLLM sampler, post-selection CPU expert dispatch, and scheduler-owned
  paged-KV decisions. `SglangCpuRunner` is the qualified fallback. Framework
  packages load lazily only when their runner executes.
- **Artifacts.** `simllm-preplay-trace-v1` remains the Transformers artifact.
  It is versioned and provenance-carrying, keyed by a stable request identity,
  and protected by a byte fixture. `simllm-preplay-trace-v2` is a separate
  strict framework-observation contract. It records explicit per-request
  outputs and finish reasons, post-selection expert IDs, framework page or
  slot identities, globally sequenced allocation, prefix-hit, eviction,
  preemption and release events, and independent observed versus
  authored-against framework source identities. Its canonical reader rejects
  unknown fields, incomplete or duplicate identities, inconsistent routing,
  nonmonotonic event sequences and footer disagreement. Bulk rows remain
  outside Git; the repository carries schemas and small fixtures only.
- **Join.** A workload arrival realization assigns each request its
  arrival timestamp at the framework entry point. The join produces
  per-request tracking records in the core bookkeeping (request identity,
  arrival time, predefined route, length and output), so a replay run
  knows every request's outcome up front without recomputing it. The strict
  `simllm-preplay-replay-run-v1` record names the resolved trace path and
  SHA-256, while each request carries a
  `simllm-preplay-routing-reference-v1` pointer to its trace row. One atomic
  `RequestBookkeeper.extend` call pins all framework-request objects only
  after the complete join validates. The optional in-process workload gate
  consumes those creation timestamps and delays the framework handoff until
  the shared virtual clock reaches each arrival. The join remains a read-only
  source of eligibility and does not choose a framework batch.
- **Replay.** The vLLM adapter serves v1 predefined token ids instead of a
  fabricated token and honors the oracle's stop position, so the scheduler
  sees the true completion step; the traffic layer consumes the captured
  routing for non-uniform all-to-all. Each scheduled request identity remains
  attached to its routed token slice and becomes a read-only partition of the
  aggregate physical pair table. Direct and execution-graph GOAL renderers
  fail closed unless every request, layer, phase and directed pair agrees with
  that routed authority under the selected placement. A v2 capture joins into
  the same replay run through `join_framework_arrivals`, and its KV event
  stream is reconciled beside that run rather than consulted by it. The
  SGLang adapter serves joined `v1` and `v2` replay tokens through a live
  in-process `Scheduler` with a byte-identical absent-replay record stream
  ([the PLAY-16 results](../../examples/sglang_live_replay_v1/RESULTS.md)).
- **Honesty rule.** A CPU run is one realization, not the deployment's
  exact token stream: CPU and GPU numerics differ, so sampled ids can
  diverge between the oracle and silicon. Greedy or fixed-seed sampling is
  the default and every trace records which was used. The claim is
  structural realism (lengths, stop reasons, routing pattern, cache-hit
  structure), never bit-exact parity with a GPU serve.

Routing is attributed to the executed forward pass that takes token `t` as
input and produces logits for token `t+1`. Prefill records exactly mirror the
prompt input token sequence. Decode records exactly mirror
`output_token_ids[:-1]`: generated token `i` is forwarded to produce token
`i+1`, while the terminal generated token is never forwarded and therefore
has no routing record. Traffic consumers must use this convention rather
than treating routing as a property of the token just produced.

The Transformers capture recomputes assignments with top-k selection and
softmax over hooked router logits. It does not observe the model's expert
dispatch. Discovery keys on Transformers-internal layer and router module
names, so both discovery and recomputation are version-sensitive. They have
been source-verified only for Transformers 5.14.1 and the pinned Granite
snapshot used by the PLAY-1 study.

The framework v2 path does observe dispatch. For vLLM 0.26.0 on CPU, the
stock response capturer allocates its routed-expert result but the monolithic
CPU MoE path does not populate it. The observation plugin therefore captures
the exact expert-ID tensor returned by `cpu_fused_moe.select_experts`
immediately before the unchanged expert kernel consumes it, then passes that
same tensor into vLLM's stock request capturer. KV hooks wrap the stock v1
manager, block pool and scheduler methods after their decisions; they never
replace allocation, eviction or preemption policy.

Module rules: nothing in the simulator core imports this module; the heavy
dependencies (torch, transformers or a framework CPU backend) import
lazily and only here; adapters and traffic consume the artifact through
versioned schemas rather than this module's internals, extending the core
forms where a representation is missing (CORE-6 carries only per-pair
sizes, so the per-token routing projection needs its own versioned form,
defined by PLAY-2 and PLAY-4).

## Status

PLAY-1, PLAY-2 and PLAY-3 are implemented. `simllm.preplay` provides the strict
`simllm-preplay-trace-v1` schema, a request-streaming writer, a strict reader
and a pinned Transformers CPU runner with greedy and seeded sampling. The
runner records EOS, length-cap and stop-string termination plus every
prompt token's prefill routing and every executed nonterminal decode token's
top-k expert IDs and normalized gate weights at each MoE layer. The Granite
3.0 1B A400M study passed seeded byte determinism, all three stop modes,
exact schema round trips and fatal routing-shape and attribution checks; its
evidence is recorded in [the PLAY-1 results](../../examples/preplay_trace_v1/RESULTS.md).

The arrival join adds strict replay-run and routing-reference schemas,
canonical run-record I/O and an atomic projection into existing core
bookkeeping. Its one-request and two-request study passed exact field
projection, a 7,000 ps arrival shift, trace-hash authority, cardinality scaling
and rollback gates; the evidence is recorded in
[the PLAY-2 results](../../examples/preplay_arrival_join_v1/RESULTS.md).

PLAY-12 is complete. A joined fixed Granite replay now passes through the
in-process arrival gate into the real vLLM scheduler. Arrival offset and
offered burst sweeps passed all 8/8 genuine-risk instances, every request kept
its captured tokens and stop reason, all 12 first-token rows conserved queue
plus service exactly, and the all-at-once bypass matched the direct loop byte
for byte; see [the PLAY-12 results](../../examples/arrival_admission_v1/RESULTS.md).
Server ingress and framework admission policy remain outside this path.

The joined routing supply now has its own strict
`simllm-routed-experts-v1` projection. It preserves joined request order,
prefill and decode input-token attribution, source-trace schema and hash,
and the exact per-layer expert identities while deliberately omitting gate
weights that the traffic expansion does not consume. Its canonical reader
rejects unknown fields and inconsistent phase, token, layer or expert shapes.
The captured-routing Granite oracle passed both tracked and full sources,
including six real decode forwards, exact canonical hashes and stable
request association under reversed join order. The same tracked assignments
then reached exact live traffic and JCT, closing PLAY-4; see
[the routing supply results](../../examples/routed_supply_v1/RESULTS.md).

The vLLM replay adapter consumes that joined run in both `SimExecutor` and the
flagged skeleton worker. It validates the named trace bytes, binds vLLM's
exact scheduler request identity to one joined request, serves tokens by the
scheduler-reported output index and requires the scheduler admission limit to
equal the oracle length. Replay also rejects an early EOS or stop token and a
prompt-plus-oracle length beyond `max_model_len` before a step settles. Its
real-scheduler study let vLLM choose both schedules: replay moved `r0`'s finish
from step 3 to step 0 and changed TTFT and TPOT by the frozen exact relations.
The live Granite smoke returned token ID 38 under the same external and
internal request ID. The absent-replay path is protected by a tracked JSONL
byte fixture in pytest, and `reset_configuration()` separates independent
in-process runs. The chronology and evidence are recorded in
[the PLAY-3 results](../../examples/preplay_adapter_replay_v1/RESULTS.md).

PLAY-4 is complete. The PLAY-5 routed replay half was validated as of
2026-08-11: both live bandwidth cells returned exact oracle completions, every
captured all-to-all table matched its closed form, and all 13 executed
completion, routed-stream, TTFT and TPOT relations passed. A post-specified
raw-trace recomputation then derived all ten GOAL tables without reading the
routing projection and matched 10/10. This corrects the primary evaluator's
overstated independence claim while leaving its result unchanged. The
chronology and exact evidence are recorded in
[the PLAY-5 results](../../examples/preplay_validation_v1/RESULTS.md).

PLAY-5 and PLAY-6 are complete as of 2026-08-12. An isolated vLLM 0.26.0 CPU
source build qualified on the AVX2 host with task-local GCC 13.4, CMake 4.4.2
and numactl headers. It selected `CpuPlatform`, exported
`init_cpu_memory_env`, constructed the stock CPU worker and model runner,
loaded Granite entirely on CPU, and showed a zero-byte CUDA allocation delta
in both study cells. All three requests matched the Transformers baseline on
complete output token sequence, length and finish reason. All 1,512 aligned
token-layer routing rows differed in tuple order but not expert set, producing
zero changed all-to-all bytes. The prefix relation passed. The registered
pressure relation failed because vLLM admitted or serialized the four pressure
requests without preempting any of them, even though the 64-token cell evicted
eight cached blocks. The exact build ladder, `7/8` genuine-risk result and
strict v1/v2 evidence are in
[the framework-oracle results](../../examples/framework_oracle_v1/RESULTS.md).

The independent `VllmCpuRunner` and fallback `SglangCpuRunner` are opt-in.
Missing packages and unsupported worker, model, device, dispatch and KV seams
are rejected before the canonical v2 writer runs. The Transformers runner and
v1 fixture remain byte-identical.

PLAY-7 is complete as a mechanism. `simllm.adapters.sglang.replay` serves each
request's predefined token IDs at the output index SGLang itself reports,
verifies the joined trace against its recorded digest, pins scheduler-visible
completion by requiring `max_new_tokens` to equal the oracle length, and keeps
the refusal boundaries that apply at this seam: stop strings and regexes, an
oracle token matching a stop or EOS id before the last position, structured
output, speculative batches and logprob batches. A mid-prompt chunked-prefill
row, whose token SGLang discards, keeps the fabricated token and does not move
the oracle index. With no replay run selected the fabricated-token path is
unchanged, which a pytest enforces alongside the adapter's
`reset_configuration()`. `PLAY-16` is now complete as well: `SglReplayTokenSource`
loads both `simllm-preplay-trace-v1` and `simllm-preplay-trace-v2` oracle
records through `read_replay_oracle_requests`, `SglangSchedulerPump` collects
emitted detokenizer `output_ids` slices alongside completion metadata and
exposes `enable_mixed_chunk` on `build_in_process_scheduler`, and a four-cell
live in-process `Scheduler` study passed `18/18` fatal guards, `18/18`
exact-oracle rows (`241` served and scheduler-emitted tokens across single,
batched, staggered `MIXED` chunked-prefill, and capacity-queued regimes plus
three byte-identical `replay_run_path=None` step-record streams), `7/7`
prospective behavioral relations (`0.839938` Wave-2 TTFT shift ratio, `0.833272`
makespan ratio, `0.999926` TPOT ratio), and `4/4` live refusal controls; see
[the PLAY-16 results](../../examples/sglang_live_replay_v1/RESULTS.md).

The v2 routing projection has a direct strict reader for traffic replay.
`project_framework_routing` copies request, phase-local token, layer and
framework-returned top-k tuple order without sorting and records the source
artifact hash. Traffic consumes that order only for
`RoutedMoeSupply.engine_rank`; peer EP ranks own experts but carry no
scheduled tokens in this isolated engine step. The corrected source, pair,
request and hop guards passed, while the timing study is void on an
independent physical-floor guard. This observation ends at the framework
return value; it does not claim the later kernel, NCCL or RNIC WQE sequence.
See [the dispatch sequence results](../../examples/dispatch_sequence_v1/RESULTS.md).

PLAY-11 is complete. Captured MoE traffic retains each scheduled request ID as
a read-only partition of the aggregate directed-pair demand through direct and
execution-graph GOAL rendering. The gate checks every request, layer, dispatch
or combine phase and directed pair before backend execution. Across one, two
and three co-scheduled requests and two placements, all exact tables and
physical GOAL hashes matched. Four synthetic and one Granite
aggregate-preserving request permutations left the aggregate check unchanged
but were rejected by the per-request gate. The result remains byte fidelity,
not per-request time attribution; see
[the PLAY-11 results](../../examples/per_request_fidelity_v1/RESULTS.md).

PLAY-13 is complete. A join may now build one strict
`simllm-routing-arena-index-v1` sidecar and contiguous uint8 payload directly
from the source trace. The arena is the sole routing authority when selected;
`simllm-routed-experts-v1` remains the validation-time compatibility form.
The read-only mmap exposes request extents without token copies or gate
weights, and its live views are released only by the core request lifetime.
On the real Granite capture it retained exactly 192 bytes per forwarded token,
32.86x and 32.48x less than the measured Python graphs for one and three
requests. All 32 real traffic steps remained byte-identical; see
[the routing lifetime results](../../examples/routing_lifetime_v1/RESULTS.md).

The whole mission claim now has one registered study rather than forty scoped
ones. `end_to_end_replay_v1` takes a pinned twelve-request Granite capture
through the live vLLM scheduler with arrival gating and token pinning, drives
the captured per-token routing onto a packet-level fabric timed by
`htsim_rnic`, and returns per-request TTFT and TPOT with a seven-component
partition that conserves exactly. Across five cells, 220 simulated steps and
10,560 backend invocations, all ten fatal guards held, thirteen of thirteen
exact-oracle relations passed and three of four behavioral relations passed.
Served token sequences, finish reasons and request identities are exact; an
independent standard-library recomputation of the capture matched every one of
20,976 token-layer expert selections, 104,580 per-request directed-pair byte
rows and 55,738 rows read back out of the executed GOAL artifacts; every
request's TTFT and TPOT decomposes with no unattributed remainder and no
component counted twice; and every TTFT is strictly positive, which the earlier
unregistered exploration failed for two of three requests. The study makes no
absolute-accuracy claim: it states an error budget putting the simulated decode
latency roughly 5x to 22x optimistic against a real deployment, dominated by a
zero fixed per-step cost and by a measured 2.000 us collective floor where a
real small-message all-to-all costs 15 to 30 us. Two mechanism notes worth
carrying forward, neither registered because no clause claimed either: the
seven-component attribution is reachable from the packet-level path only
through the new `simllm.backends.step_attribution` projection rather than from
inside the sink, and the additive visit work sum is not reachable there at all
because that sink records no queue visit. See
[the end-to-end results](../../examples/end_to_end_replay_v1/RESULTS.md).

PLAY-8 is complete. `join_framework_arrivals` reads a `simllm-preplay-trace-v2`
capture into the same `simllm-preplay-replay-run-v1` record the v1 join
produces, over the same replay identities, so the vLLM replay seam, the core
bookkeeping projection and the routed-expert projection consume it unchanged;
the seam now resolves its named trace through one schema-dispatched oracle
reader. The capture's KV event stream stays evidence: it is projected into a
separate read-only `simllm-preplay-kv-reconciliation-v1` record, a prefix-hit
shortfall and a preempted request's recompute surplus are admissible, a
counter that disagrees with its own events is a defect, and a defect is
reported rather than raised. Three real SGLang Granite captures joined into
sixteen live cells: 24 of 24 exact-oracle relations passed, including 376
step latencies matching an independent closed form to the picosecond; 62 of 63
scored instances passed; and no fatal guard was violated. Pinning the oracle
length moved `p4`'s TTFT 1.909 ms earlier, exactly the four steps the frozen
schedule predicted, while every TPOT moved by under 0.04 percent because the
modeled step is dominated by streaming resident expert weights. The one failure
refuted the study's own pessimistic prediction: the capture's release and
eviction records do reconstruct pool occupancy, peaking at exactly the declared
96-token capacity. The v1 join and absent-replay paths are locked byte- and
timestamp-identical in pytest against baselines captured before the
implementation existed. See
[the framework join results](../../examples/preplay_framework_join_v1/RESULTS.md).

PLAY-15 is complete. `HtsimRequestMetricReducer.decode_intervals` records each
inter-token decode interval together with its ordered scheduled-step
compositions (`ScheduledStepMember`, `IntervalStepComposition`,
`DecodeIntervalRecord`), and `compare_request_tpot_composition` splits any
cross-run TPOT shift into `composition_stable` serialization and
`composition_changed` co-scheduling terms as exact `Fraction` values while
leaving `RequestLatencyTotals` and its decode-span conservation identity
unchanged. Across nine live vLLM `0.27.1` + `HtsimStepSink` cells (`3` arrival
families across `400`, `200` and `100 Gbit/s`), `6/6` fatal guards, `12/12`
exact-oracle relations, `8/8` prospective behavioral instances and `4/4`
refusal controls passed on `run1`: all `315` composition-stable intervals obey
`1 < ratio < 2` (`1.0441` to `1.3475`), `r01`'s `2.6281x` `200 -> 100 Gbit/s`
excursion decomposes into a `1.1616x` (`+18.912 us`) stable-interval
serialization shift plus a `+360.274 us` `r02` prefill-intrusion co-scheduling
term, and removing arrival-gating stagger (`0 ps` control) sets the
co-scheduling term to `0` across all `6` comparisons (`r01` ratio `1.2242x`).
See
[the interval composition split results](../../examples/interval_composition_split_v1/RESULTS.md).

PLAY-9 is complete. `simllm.preplay.pressure` reconciles paged-block vLLM v1 KV
event streams (`PREFIX_HIT` with deferred waiting-queue polls, initial vs
post-preemption resume prefix commits, `ALLOCATION`, refcounted `RELEASE`,
zero-refcount cached-block `EVICTION`, and `PREEMPTION`) against scheduler
counters under the reserved null-block usable-capacity law and classifies each
capacity cell into `true-scheduler-recompute`, `admission-deferral`, or
`uncontended` (`simllm-preplay-pressure-reconciliation-v1`). On live vLLM
`0.27.1` CPU captures of Granite 3.0 1B A400M across `{80, 256}` configured KV
tokens (`{64, 240}` usable tokens) while keeping the published negative `64` vs
`256` study byte-locked as chronology, the decode-growth family (`13..14` prompt
tokens expanding from `1` to `2` blocks during `16`-token decode) triggered `2`
scheduler preemptions and `160` allocated slot-tokens (`+32` recompute surplus)
at `80` tokens versus `0` preemptions and `128` slot-tokens at `256` tokens,
whereas the matched `128`-slot-token admission-deferral control (`22..23` prompt
tokens requiring `2` blocks at admission) completed in two waves with `0`
preemptions; `6/6` prospective behavioral instances, `5/5` fatal guards, `16/16`
exact-oracle reconciliation and `TransformersCpuRunner` parity rows, and `6/6`
defect/schema refusal controls passed in separate classes. See
[the PLAY-9 results](../../examples/preplay_pressure_recompute_v1/RESULTS.md).

## Open tasks

Tags follow the legend in [backends.md](backends.md#open-tasks).

### Precision

- PLAY-14 (Precision; P1; L): replace framework-return order as the dispatch
  issue surrogate with an observed per-message post sequence from the
  framework collective or kernel boundary through NCCL and RNIC WQE
  submission. The evidence must join request, layer, phase, token, top-k
  position, source and destination identities, quantify any reordering or
  coalescing, recalibrate the sequence generator against that observation and
  retain framework-return order as an explicit fallback with unchanged bytes.

### Completeness

None.
