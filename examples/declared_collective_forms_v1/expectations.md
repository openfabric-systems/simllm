# Declared collective forms v1 expectations (TRAF-5, TRAF-6, TRAF-40)

Frozen before any of the three features exists in the repository and before the
first scored run. The numbers live in `expectations.json`; this page says what
they mean, which of them were already known, and what would refute them. No
number here calibrates anything (`calibration_claim: false`).

## Scope

1. **TRAF-40 (declared expert exchange).** Today the renderers conclude from
   the presence of an expert group that a reducing all-to-all moves the expert
   traffic. The exchange becomes a declared input with three values: the
   reduction over the tensor-parallel group (naive expert parallelism), the
   pairwise all-to-all, and the all-gather with a reduce-scatter that vLLM uses
   by default under data parallelism. The last one has no renderer today.
2. **TRAF-6 (sequence parallelism).** Three places where a tensor-parallel group
   splits a step by tokens instead of repeating it: around the norms, around
   the expert block, and around the whole decoder layer.
3. **TRAF-5 (trace consumer).** Records in the documented
   `simllm-collective-trace-v1` format become one GOAL dependency trace.

Every data-parallel engine is taken to schedule as many tokens as the engine
that is simulated. vLLM itself changes the algorithm when the engines differ,
see "Outside this study".

## What was known before this freeze

Nothing from these runs is scored as a prediction. They used the pinned network
simulator with traces written by hand, the unmodified repository at commit
`dbd39eac672f026fc0a4509c2c4d40bdeafa97cc`, and the source of vLLM 0.27.1.

- One all-gather and one reduce-scatter of equal slices, written by hand as
  rings for 2 and 4 ranks (64 and 512 tokens, 8,256 and 8,192 bytes per token,
  100 and 400 Gbit/s), take `rounds * R(slice)` at 0 ps on both network
  profiles. `R` is defined below.
- With unequal slices, a ring whose next round waits only for the previous
  receive is up to 2.18 times slower than one that also waits for the previous
  send. Today's ring all-reduce uses the first rule, which is exact for equal
  slices. This is one reason why unequal engines are left out.
- The existing ring all-reduce takes `2 * (W - 1) * R(S / W)` at 0 ps for widths
  2, 4 and 8. The existing all-to-all takes the latency plus the bytes of the
  busiest link, and 1 ps more when it has more than two ranks: this held in six
  cells with uneven tables of four ranks and in the 12 all-to-all cells of
  `against_the_pairwise_exchange`, which are therefore not predictions.
- A phase that has transfers inside a node and between nodes takes the longer of
  the two, which was read in the step sink.
- The existing full-population all-to-all with 8 experts per token sends as many
  vectors per rank as an all-gather at widths 2, 4 and 8, and 1.98 and 3.98 times
  fewer at widths 16 and 32.
- The groups, the sizes and the order of vLLM's calls come from reading its
  source. Its all-to-all manager, its prepare and finalize steps and its final
  reduction also ran on a CPU with recording process groups, for the form
  without sequence parallelism and for the expert block.

Prospective, that is never run in any form before this freeze: every number in
`expectations.json`, every step with one of the new shapes, the placement cells,
the norm region with a token count that the width does not divide, the trace of
eight records, every adapter cell, and the decoder-layer form in any code.

## Fatal guards

A failed guard voids the run; it is not a score.

- `G1`: this freeze commit is a strict ancestor of `HEAD`, it touches only
  `examples/declared_collective_forms_v1`, both expectation files still carry
  the LF SHA-256 they had in it, and the scored tree is clean.
- `G2`: every file in `locked_files_lf_sha256` keeps its digest. The list holds
  the trace joiner, the locality rule, the rank mapper and the simulator
  binding, on which the expected times rest.
- `G3`: outside the real-engine lane, a process in which `vllm` and `torch`
  cannot be imported runs every mandatory family.
- `G4`: the network binary and the trace converter are the pinned builds, and
  their digests are recorded.

## Workload and units

A step of 512 tokens per engine on a three-layer mixture-of-experts model with
hidden size 4,096, 64 experts and 8 experts per token. Every layer computes for
10,000 ns. A token that is dispatched carries its vector (8,192 bytes) and, for
every selected expert, a weight and an index of 4 bytes each, together 8,256
bytes. The combine step returns the vector alone. All slices are whole numbers
of 4,096-byte packets. All times are picoseconds.

With `b` picoseconds per byte (80 at 100 Gbit/s, 20 at 400), one message takes

`R(S) = 2,000,000 + S * b` on `rnic-nn-fluid`, and
`R(S) = 2,000,000 + (S / 4,096 + 1) * 4,160 * b` on `rnic-nn` for whole packets.

`T` is the tensor-parallel width, `D` the number of engines, `E = T * D`, `N` the
tokens per engine, `C = ceil(N / T)`, `h = 8,192` and `w = 8,256`.

## Family E: the declared exchange (TRAF-40)

After the computation of a layer, the network adds:

- without sequence parallelism, `4 (T-1) R(N h / T) + (D-1) [R(N w) + R(N h)]`:
  the two all-reduces of a dense layer, and the exchange in `T` groups side by
  side, one engine per member;
- expert block, `2 (T-1) R(N h / T) + (E-1) [R(C w) + R(C h)] + (T-1) R(C h)`:
  the block takes `1/T` of the tokens, exchanges over all ranks, and gathers its
  output again instead of reducing it;
- decoder layer, `(T-1) R(C h) + (E-1) [R(C w) + R(C h)]`, plus `(T-1) R(C h)` in
  front of every layer but the first and `(T-1) R(2 C h)` after the last one: the
  attention output is scattered, and the next layer gathers its input.

The families check:

- `E1`: the 12 forms in `all_gather_forms`, at both rates and on both profiles,
  complete at `completed_ps`, at 0 ps (48 cells).
- `E2`: the operations of each form have the names, the order, the groups, the
  rounds and the bytes in the JSON. Every member of a group sends its bytes to
  the next member and to nobody else, once per round. The messages and the
  payload bytes of the step are the listed sums.
- `E3`: the same step through the execution graph has the same messages
  (operation, source, destination, bytes, tag), and the closed-loop step sink
  reports the time of `E1`, at 400 Gbit/s on both profiles (24 cells).
- `E4`: with every tensor-parallel block on one node, the step sink splits the
  bytes and takes the time in `blocks_on_nodes`, at both rates on the fluid
  profile (12 cells). With one GPU per node all bytes cross the network and the
  time is that of `E1`.
- `E5`: naive expert parallelism with its group declared adds no operation. The
  GOAL text is byte-identical to the render without a group, and unequal expert
  counts per rank charge each rank its own computation.
- `E6`: for one GPU per engine, the all-gather form and the existing all-to-all of
  the full population take the times in `against_the_pairwise_exchange`, at 0 ps.

## Family N: the norm region (TRAF-6)

Each all-reduce becomes a reduce-scatter and an all-gather of `C * h` bytes, with
the token count rounded up to a multiple of the width.

- `N1`: at 512 tokens and widths 2, 4 and 8 the GOAL text is byte-identical to
  today's all-reduce render, although the step now lists two operations at every
  site. A ring all-reduce already is these two halves, so the network part of
  this form changes nothing.
- `N2`: the 12 cells in `norm_region` complete at `completed_ps`, at 0 ps, at both
  rates and on both profiles. For 1, 5 and 515 tokens the padding is the only
  difference to the all-reduce.
- `N3`: at 512 tokens, the norm region beside the all-gather exchange and beside
  the all-to-all is byte-identical to the same form without it, for `T, D` equal
  to `2, 2` and `4, 2`.
- `N4`: the step sink reports the time of `N2` at width 4 and 400 Gbit/s.

## Family T: the trace consumer (TRAF-5)

- `T1`: the eight records in `collective_trace` complete at `completed_ps`, at both
  rates, at 0 ps; the all-to-all may end up to 3 ps later (one rounding for each
  of its three load changes). Records 0 and 1 run side by side, record 2 waits
  for both, record 3 waits for record 2, and the others wait for their release.
- `T2`: the 12 forms of family E and the existing all-to-all form, written as
  records and read back, give the messages of the step (source, destination,
  bytes, in the order of the operations). Released at the start of each operation
  in the original run, rounded up to a nanosecond, the last message ends 0 to
  999 ps after the original.
- `T3`: writing records, reading the file and writing them again gives the same
  records and the same bytes.

## Family V: the vLLM adapter

- `V1`: with the setting that declares the engines equal, the five cells in
  `vllm_adapter` bind the listed ranks and the listed form, and the part of every
  step that is not computation takes `network_ps_per_step`. The engine is the
  stand-in; no vLLM is installed.
- `V2`: without the setting, the default backend is refused as today, and the
  message names the setting. Dense, naive and reducing configurations write
  byte-identical step records and results.
- `V3` (real-engine lane): pinned vLLM code on a CPU, with recording process
  groups, issues for each of the three framings the calls, the groups and the
  bytes per rank that the inventory lists, for 8 and for 5 tokens per engine. The
  architectures in the JSON use the listed form in the pinned source.

## Family O: the off paths

- `O1`: without a declared form, the traces, the execution graphs, the step sink
  outcomes and the adapter streams of dense and routed steps are byte-identical
  to those of the freeze commit's code.
- `O2`: declaring the all-to-all is byte-identical to passing the group today, and
  declaring the reduction is byte-identical to leaving the group out.

## Directions

- `B1`: in every cell, 400 Gbit/s completes before 100 Gbit/s.
- `B2`: in every cell, `rnic-nn` completes after `rnic-nn-fluid`.
- `B3`: on a flat network the form without sequence parallelism completes first,
  then the decoder layer, then the expert block, at every width, rate and
  profile.
- `B4`: with the blocks on nodes, the form without sequence parallelism sends
  `T*T*(D-1) / (T*D-1)` times the bytes of the others between the nodes, that is
  4/3, 12/7 and 16/7, and still completes first, because its `T` groups use the
  `T` network ports of a node at the same time.
- `B5`: the dispatch of an all-gather sends `w / h` times the bytes of the
  full-population all-to-all at widths 2, 4 and 8, more than 1.9 times at width
  16 and more than 3.9 times at width 32.
- `B6`: the norm region never completes before the all-reduce, and completes with
  it exactly when the width divides the token count.
- `B7`: for a step of one token per engine at 400 Gbit/s, the network part of the
  all-gather form is 2.6 times that of the all-to-all with 4 engines and 4.8
  times with 8 (both to one decimal), because every round of the ring pays the
  latency; at 512 tokens the two differ by less than 3 percent.

## Refusal controls

Each case raises, and the message names what is wrong or the task that owns it.

- `R1`: a declared form without an exchange on a routed model.
- `R2`: an exchange on a dense model.
- `R3`: a group that contradicts the exchange: a reduction with a group other than
  the tensor-parallel one, an all-to-all or an all-gather without a group, or an
  all-gather over a single engine.
- `R4`: an all-gather group that is not made of whole tensor-parallel blocks, one
  of which is this engine's.
- `R5`: the expert block or the decoder layer without the all-gather exchange, or
  at width 1; routing bytes beside another exchange.
- `R6`: with one of the new shapes, every input that does not model it: captured
  routing, a declared token count per rank, split or routed layer computation, an
  observed schedule, a graph without its collective plan, calibrated fixed costs,
  registration, and the packet-level node network.
- `R7`: a trace record with an unknown schema or operation, a missing or unknown
  field, a repeated rank, a table of the wrong shape, or a release before the
  previous one.
- `R8`: unequal counts in a gather or a scatter; the message names the open task.
- `R9`: an unknown value of the adapter's setting, and a sink that cannot take a
  declared form.
- `R10`: an architecture outside the table at a tensor-parallel width above 1, and
  prefill context parallelism.

## Outside this study

- Engines with different token counts. vLLM then replaces the all-gather by one
  broadcast per engine and the reduce-scatter by one reduction per engine, and an
  idle engine runs a batch of one token.
- The algorithm inside NCCL. The rings here are the repository's convention, and
  NCCL may choose another algorithm.
- The time a collective needs before its first byte, and the computation of the
  other engines, which is taken to equal this engine's.
- The norm region's effect on computation, where every rank would normalize only
  its own share of the tokens.
- A step of one token in the decoder-layer form. The eager code of the pinned
  vLLM recognizes a split step by its shape, which fails for one token; the form
  here gathers at every size.
- The all-reduce after the embedding and the gather of the logits, which no
  renderer in this repository emits.
