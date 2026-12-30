# Live target engine-scale qualification (v2)

This prospective execution protocol owns CORE-52 after the qualified
call-local dependency-lookup optimization (`examples/dependency_index_v1`). It
measures the existing disaggregated session through `16` prefill and `40` decode
engines, retaining `448` simulated workers simultaneously in one native process.
Its first run follows this expectations-only commit. All seven tracked files of
the retained `VOID` first campaign (`examples/pd_session_target_scale_v1`) stay
byte-locked as historical evidence.

## Why v1 stopped and what changed

`pd_session_target_scale_v1` froze a `1,200`-second per-scale host timeout
before measuring per-step host graph verification cost. On `p1-d1`, it
constructed two engines in `12.601` seconds (`1,068,044 KiB` maximum sampled
resident memory) and completed the four historical controls plus `65` of `80`
requests in the first serial cell (`~17.4` seconds per five-step request) before
hitting `1,200` seconds. `pd_host_execution_diagnostic_v1` then attributed `35.4`
to `36.1` percent of main-thread CPU time to GOAL dependency verification, and
`dependency_index_v1` reduced direct-verifier edge conversions by the frozen
factor of `33` (`8,976` to `272` at width `8`, depth `8`) without changing any
modeled outcome or rejection rule.

Even with the indexed dependency checker, each five-step request still executes
complete `ExecutionGraph` construction, collective-plan validation, locality
planning, locality verification and GOAL projection verification (`~12` seconds
per serial request on the integration host, or roughly `4,100` to `4,500`
seconds for `320` serial requests plus an `80`-request burst and `56`-engine
construction). Because request identity, release timestamp, placement,
dependency scope and mutable sink state all participate in valid verification,
neither whole-result caching nor shape-only skipping is permitted. Instead, `v2`
preserves the complete five-scale, `2,004`-request protocol and `16 GiB`
per-process resident-memory cap (`16,777,216 KiB`) while freezing a realistic
`9,000`-second per-scale wall-time limit (`2.5` hours per isolated scale
process).

## Physical mechanism and scope

An engine holds a real `vLLM` `0.27.1` serving frontend, its stock V1 scheduler,
a `SimExecutor` and eight simulated worker objects. Separate prefill engines
produce the prompt's key-value cache; a declared constant transfer makes it
available to a separate decode engine, which emits four tokens. There are no
model weights, GPU kernels or packet-backend runs in this host-scale retention
and routing experiment.

The session uses the globally serialized shared-clock compatibility timing
authority (`engine_timing="serialized"`). Its measured virtual request timing
proves routing, object retention and virtual-time conservation across all `56`
engines and `448` workers; it does not claim speedup from independent GPUs
working concurrently. CORE-68 separately closed single-sequence independent
engine completion; CORE-70 retains multi-sequence and shared-resource
independent engine extensions.

Each live sink uses its existing local eight-rank placement. The study joins
actual worker object identity to the declared global manifest through role,
engine ordinal and local rank as a read-only projection.

## Frozen sweep and retention proof

Run five fresh, isolated native processes at `1+1`, `2+5`, `4+10`, `8+20` and
`16+40` prefill/decode engines (`16`, `56`, `112`, `224` and `448` workers).
Each scale process owns an isolated cache and output directory and is monitored
independently for per-process `VmRSS` (`< 16,777,216 KiB`) and per-process
elapsed wall time (`< 9,000` seconds); the outer orchestrator may run the
isolated scale processes sequentially or with bounded process parallelism and
evaluates their evidence in canonical scale order. Retain all engines in a
session until every request finishes. Observe current resident memory,
construction time and clock state after every added engine, keeping peak-memory
high-water marks separate.

The construction observer keeps only scalar IDs and weak references. Re-enumerate
the session-owned pools before and after requests, join each executor to the
actual frontend engine core, and obtain worker identity through the frontend's
callable `collective_rpc`. The `p16-d40` target requires `448` distinct live
worker objects with the expected ranks and configuration identities; all `56`
engines share one `VirtualClock`, and constructing them advances it by `0 ps`.

If any process reaches the frozen `16 GiB` resident-memory cap or `9,000`-second
timeout, retain every completed construction row and the exact stopping point;
an incomplete target is `VOID` and leaves CORE-52 open.

## Request execution and metric chain

At each scale, run `80` serial requests for each of four cells: prompt lengths
`8` and `16` crossed with declared handoff durations `100` and `200`
microseconds (`100,000,000` and `200,000,000 ps`). Eighty is divisible by every
pool size (`1, 2, 4, 5, 8, 10, 16, 20, 40`), so every cell routes requests
through every declared engine and returns both round-robin cursors to zero. Then
admit one simultaneous burst of `80` requests with prompt length `16` and a
`100`-microsecond handoff; every declared engine must also serve that burst.

Report burst completed requests and decode tokens divided by actual virtual
makespan under `arrival_mode="simultaneous-burst"` with `offered_rate` equal to
`null`. Keep host request throughput (completed requests divided by measured
native wall time) separate and descriptive. Count shared executor steps once by
`(engine_id, step_index)` and partition final virtual clock time into unique
scheduled step service, serial handoff advances and justified burst wall-idle
intervals.

The `p1-d1` process first repeats the four CORE-51 baseline control requests
under their original labels and order; their complete comparison SHA-256 digests
must equal the accepted CORE-58 hashes, excluding only the two declared opaque
root internal request IDs. The `1+1` and `16+40` manifest-only off-path renders
also retain their exact byte counts and SHA-256 digests.

## Bounds written before execution

Cache storage is `49,152` bytes per prompt token (`393,216` bytes at `8` tokens;
`786,432` bytes at `16` tokens). At `400 Gbit/s` the transfer floors are
`7,864,320` and `15,728,640 ps`; at `10 Gbit/s` plus `50` microseconds the
ceilings are `364,572,800` and `679,145,600 ps`. Both declared handoffs
(`100,000,000` and `200,000,000 ps`) lie inside those intervals.

The resident per-rank compatibility weight inventory is `320,864,256` bytes,
giving a `40,108,032 ps` conditional all-resident streaming floor at the B100
`8 TB/s` memory ceiling (COMP-7 retains routed-expert compute demand). Every
serial decode step exceeds that conditional floor, every nonempty step lies in
`[1,000,000, 100,000,000,000] ps`, and each burst makespan lies between its
unique step service sum and that sum plus `80 x 100,000,000 ps`.

## Acceptance and evidence classes

- **Exact-oracle evidence (separate from behavioral scoring):** `4` CORE-58
  baseline comparison SHA-256 oracles on `p1-d1`, plus `20` serial-cell
  regression oracles (`80` requests per cell reproducing the accepted TTFT,
  TPOT, prefill service, first-decode service and KV bytes).
- **Scored behavioral families (`2` families, `20` instances total):**
  - `handoff-response` (`10` instances across `5` scales x `2` prompt lengths):
    adding `100,000,000 ps` to handoff adds `100,000,000 ps` to every matched
    request's TTFT and JCT and adds `8,000,000,000 ps` to serial cell makespan.
  - `prompt-response` (`10` instances across `5` scales x `2` handoffs): prompt
    `16` strictly increases prefill service, TTFT and JCT over prompt `8` for
    all `80` matched requests.
- **Fatal unscored guards and `10` semantic corruption controls:** all source,
  native-origin, retention, weak-reference, `448`-worker distinctness, global
  manifest projection, routing, step-partition, clock-conservation and
  corruption-discrimination checks are fatal and unscored. Any single failure
  makes the entire campaign `VOID` with `behavioral_score` equal to `null`.

A complete `PASS` across all five scales, including `p16-d40` (`56` engines,
`448` simultaneously retained workers), closes CORE-52.
