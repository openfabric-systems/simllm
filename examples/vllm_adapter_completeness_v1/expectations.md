# vLLM adapter completeness v1 expectations (VLLM-3, VLLM-5, VLLM-7, VLLM-9)

Frozen before any of the four features exists in the repository and before the
first scored run. The numbers live in `expectations.json`; this page says what
they mean, which of them were already known, and what would refute them. No
number here calibrates anything (`calibration_claim: false`).

## Scope

1. **VLLM-3 (virtual-time metrics export).** A stat logger that plugs into
   vLLM's own stat-logger interface and writes the time to first token, the
   time per output token, the end-to-end latency and the token totals in the
   simulator's virtual time. Wall-clock values never enter a row.
2. **VLLM-5 (stand-in harness).** Transcribed stand-ins for the vLLM types and
   for the engine's initialization order, step loop and pipeline batch queue,
   so that the adapter runs from end to end in an environment without vLLM,
   without torch and without a GPU.
3. **VLLM-7 (declared placement from the flags).** The executor derives its
   declared placement manifest from its own `ParallelConfig`, and a step sink
   can be built from that placement, so the caller no longer repeats the
   parallel sizes by hand.
4. **VLLM-9 (offline trace).** The accumulated step records become one GOAL
   dependency trace, simulated once.

## What was known before this freeze

The following ran on the unmodified repository at commit
`15343079efb2fa97f21a357b12280a25e3cc1b06`, some of it with the pinned vLLM
0.27.1 installed. Nothing from these runs is scored as a prediction.

- The pinned engine ran the workload below through the existing adapter: one
  stage at tensor-parallel width 4 with both token budgets and at widths 2 and
  8 with budget 128, and two pipeline stages with both budgets. The
  initialization order, the schedules, the queue events and the step times in
  `engine_reference` are those recordings. Family H therefore tests whether the
  stand-ins reproduce the measured engine.
- The step latencies in `virtual_stats` come from the existing roofline
  estimate, and the recordings agree with them. The per-request values are
  arithmetic on those latencies. No stat logger existed.
- A throwaway script, not kept, joined three rendered steps by hand for another
  workload (prompts of 64 and 32 tokens, width 4, 200 and 400 Gbit/s, both
  network profiles). The joined trace took the sum of its steps. The same
  script showed that a trace without messages runs, and that a `calc` on the
  second processor stream of a rank acts as an absolute release time.
- The existing locality planner was read for width 4 with 8, 2 and 1 GPUs per
  node, and the existing manifest builder and expert-group helper agreed on
  the four expert layouts listed in `placement`.
- vLLM's stat-logger discovery accepted a class offered by an in-memory
  package.

Prospective, that is never run in any form before this freeze: every trace cell
of this workload, everything at widths 2 and 8 or at 100 Gbit/s, the chunked
trace, the release cases, the 256-step trace, the placement grid derived from a
`ParallelConfig`, and every row of the stat logger.

## Fatal guards

A failed guard voids the run; it is not a score.

- `G1`: this freeze commit is a strict ancestor of `HEAD`, it touches only
  `examples/vllm_adapter_completeness_v1`, both expectation files still carry
  the LF SHA-256 they had in it, and the scored tree is clean.
- `G2`: every file in `locked_files_lf_sha256` keeps its digest. The list holds
  the single-step renderer, the step sink, the step lowerer and the manifest
  builder, so the default paths of VLLM-7 and VLLM-9 cannot have moved.
- `G3`: outside the real-engine lane, a process in which `vllm` and `torch`
  cannot be imported runs every mandatory family, and neither name is present
  in `sys.modules` except for the stand-ins while their environment is active.
- `G4`: the package metadata declares no `vllm.stat_logger_plugins` entry. The
  pinned `AsyncLLM` enables statistics as soon as one stat-logger plugin is
  found, even when the user disabled them, so a static entry would change
  deployments that never asked for this feature.
- `G5`: the network binary and the trace converter are the pinned builds, and
  their digests are recorded.

## Workload and units

Four requests of 64, 32, 16 and 16 prompt tokens, three output tokens each, on
a four-layer dense model with hidden size 4,096. The sizes are chosen so that
the ring chunk of every step at budget 128 is a whole number of 4,096-byte
packets at widths 2, 4 and 8. Budget 128 schedules one prefill step and two
decode steps; budget 32 splits the first prompt and mixes prefill with decode
over seven steps. All times are picoseconds.

## Family H: the stand-in engine (VLLM-5)

- `H1`: constructing the executor and initializing the caches issues exactly
  `init_rpc_order`, and asking for the supported tasks issues exactly one more
  call. The engine then holds the number of blocks from the configuration.
- `H2`: at one stage, both budgets reproduce `single_stage_steps` step for step
  (requests, phases, new tokens, context lengths, sampled requests, finished
  requests). The busy loop issues the final empty step; the in-process loop
  stops before it and records one step less.
- `H3`: at two stages, both budgets reproduce the recorded call events, the
  recorded return of every loop iteration, and the release time, latency and
  completion of every step.
- `H4`: leaving the stand-in environment restores `sys.modules` and the parent
  package attribute to the same objects as before, also after an exception and
  on a second use. Outside it, constructing the executor without vLLM still
  fails with the existing message.
- `H5` (real-engine lane): every transcribed data type (model-runner output,
  scheduler output with its new-request and cached-request records, attention
  spec, compilation times, scheduler statistics) has the field names, the field
  order and the defaults of the pinned type, and every method of the stand-in
  executor and stat-logger bases has the pinned signature. The stand-in
  configuration carries only attributes the adapter or the harness reads, and
  each of them exists on the pinned configuration. Mismatches: 0.

## Family S: virtual-time statistics (VLLM-3)

- `S1`: for widths 2, 4 and 8 and both budgets, every request's time to first
  token, time per output token (an exact fraction), end-to-end latency and
  token count equal `virtual_stats`. The time to first token starts at the
  first schedule of the request, because the executor has no arrival time; the
  rows say so in `ttft_origin`.
- `S2`: the rows sum to 128 prompt tokens and 12 generated tokens, and the
  count reported by the engine front end equals the count of sampled tokens in
  the step records.
- `S3`: reading the executor in the same process and reading the two exported
  streams (step records and step results) give the same rows.
- `S4`: calling the logger after every step, after every second step or once at
  the end changes the grouping of the rows and nothing else: the totals and all
  per-request values are equal.
- `S5`: the virtual and the paced clock modes give the same rows.
- `S6`: without an opt-in, no plugin is offered to vLLM, no file is written, and
  the step records and results are byte-identical to a run without the feature.
- `S7` (real-engine lane): the in-process engine at width 4 with both budgets
  gives the `S1` values. The asynchronous engine, whose core runs in another
  process and whose first schedule depends on arrival order, satisfies `S2`,
  finishes four requests of three tokens each, and its rows equal an
  independent recomputation from the two streams.

## Family M: declared placement (VLLM-7)

- `M1`: over tensor widths {1, 2, 4, 8}, pipeline widths {1, 2} and
  data-parallel widths {1, 2}, the manifest derived from the configuration is
  byte-identical to the one the existing builder writes for the same sizes.
- `M2`: independently of the builder, the global rank of every entry follows
  `global_rank`, its node is the rank divided by the GPUs per node, and its
  group members are the ranks that share the other coordinates.
- `M3`: a sink built from the derived placement splits the four-token decode
  step into fabric bytes and node-local bytes as in `decode_step_locality`. The
  total is `16 * (W - 1) * 32,768` bytes, and the fabric share is the share of
  ring edges that cross nodes.
- `M4`: changing only the tensor width of the configuration changes the ranks,
  the world size and the per-rank geometry the sink receives. Nothing else is
  edited.
- `M5`: for the four expert layouts, the expert group of rank 0 in the derived
  manifest equals the adapter's expert group and the list in the JSON.

## Family T: the offline trace (VLLM-9)

With `L = 4` layers, width `W`, chunk `C = tokens * 8,192 / W` bytes, `b`
picoseconds per byte, and `c` nanoseconds of computation per layer, one step
takes

`1000 * L * c + 2 * L * 2 * (W - 1) * R`, where

`R = 2,000,000 + C * b` on `rnic-nn-fluid`, and
`R = 2,000,000 + (C / 4,096 + 1) * 4,160 * b` on `rnic-nn` for whole packets.

- `T1`: for the 12 cells of width {2, 4, 8}, rate {100, 400} Gbit/s and both
  profiles, the last flow of the joined trace completes at the last entry of
  `completed_ps`, at 0 ps.
- `T2`: in the same cells, that time equals the sum of the three steps
  simulated alone, at 0 ps. For the chunked schedule this also holds on
  `rnic-nn`, where partial packets put the closed form out of scope.
- `T3`: the latest completion among the flows of one step's tag block equals
  the matching entry of `completed_ps`, for every step of every cell.
- `T4`: the chunked schedule at width 4 on the fluid profile follows
  `chunked_fluid_cell`. At width 1 there is no message, and the trace takes
  `compute_only`.
- `T5`: with the step results supplied, a step that was released after the
  previous completion waits for a timer at its recorded release, relative to
  the first release and rounded up to whole nanoseconds. The cases in
  `release_cases` follow `max(previous completion, timer) + step`. The case
  without a gap is byte-identical to the export without results.
- `T6`: the export of one record is byte-identical to the existing single-step
  renderer, for the three records at each of the three widths.
- `T7`: 256 identical decode steps take exactly 256 times one step, with the
  operation and message counts in `long_trace`.
- `T8`: the operations, the messages and the payload bytes of a joined trace are
  the sums over its steps, and no two steps share a tag.

## Bounds and directions

Every simulated time must lie between a floor and a ceiling: the floor is the
computation plus `2,000,000` ps for each of the `4 * L * (W - 1)` rounds of a
step, and the ceiling is the sum of the steps simulated alone, plus the latest
timer where the trace has one. Between them:

- `B1`: at every width and profile, 400 Gbit/s completes before 100 Gbit/s.
- `B2`: at every width and rate, `rnic-nn` completes after `rnic-nn-fluid`.
- `B3`: the share of the completion time that is not computation rises strictly
  with the width, for each rate and profile.
- `B4`: at both budgets, the time to first token and the time per output token
  of every request fall strictly as the width grows from 2 to 4 to 8, because
  these runs charge computation only.
- `B5`: splitting the first prompt over two steps raises its time to first token
  by a factor between 1.99 and 2.00 at every width, because the step is bound by
  reading the weights and not by the token count.
- `B6`: at two stages with budget 32, some step is released before the previous
  one completed; at one stage no step ever is.
- `B7`: for a fixed width, fewer GPUs per node never lower the fabric bytes, and
  the sum of fabric and node-local bytes stays the same.

## Refusal controls

- `R1`: exporting a run with more than one pipeline stage is refused, and the
  message names the registered task for it.
- `R2`: a trace export from no records, or from empty steps only, is refused.
- `R3`: records whose step indices do not increase are refused.
- `R4`: results that differ from the records in number or step index, or that
  complete before the release, are refused.
- `R5`: a stat logger that was requested but has neither an executor nor both
  streams is refused, and the message names the missing setting.
- `R6`: reading the streams with more than one data-parallel replica is refused.
- `R7`: a sink built from the placement refuses to run before an executor has
  resolved it, and a builder that returns something not callable is refused.
- `R8`: a number of GPUs per node below one is refused.

## Outside this study

The trace is the serial chain of the existing renderer: it does not overlap
computation with communication, and it does not add the engine's own time
between steps. A pipeline-parallel export is not part of it. The statistics are
model times and say nothing about the speed of any real device.
