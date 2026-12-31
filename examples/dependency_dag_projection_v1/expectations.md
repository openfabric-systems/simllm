# Dependency DAG projection v1 expectations (TRAF-15)

Frozen before the feature exists in the repository and before the first scored run.
The numbers live in `expectations.json`; this page says what they mean, which of them
were already known, and what would refute them. No number here calibrates anything
(`calibration_claim: false`).

## Scope

The step sink cuts an execution graph into causal levels and runs the levels one
after the other. That is exact when every operation of a level waits for the whole
level before. Any other graph is refused, because running it in levels would invent
an order between independent operations. Two kinds of real steps are refused that way:
a shared expert that runs beside the exchange of the routed experts, and a rank
outside the tensor-parallel group that computes longer than the group.

The sink gets a selection `artifact_order`.

- `causal-levels`, the default, is the behavior of today with its refusals.
- `dependencies` also takes the graphs that the levels cannot hold. Such a graph
  becomes one artifact per operation, and each artifact waits for the artifacts of its
  own predecessors and for nothing else. A graph whose levels are exact keeps them.

The step ends with the last operation of its completion boundary. The new record
`graph_schedules` names the predecessors, the start and the end of every artifact and
the chain that decides the step.

Two transfers can now overlap in time. Without a flow session, each transfer runs on
a network of its own, so an overlap on a common port is refused. With a flow session
all transfers of a step share one network and may overlap.

An artifact still waits for every rank of its predecessor. Ranks that go on alone stay
with TRAF-16.

## What was known before this freeze

These runs used the unmodified repository at commit `0729e81b` and the pinned
simulator. Nothing of them is scored as a prediction.

- The refusals of today, and a `KeyError` where a graph lists an operation before its
  predecessor.
- 56 steps with the shared expert set to zero, one operation after the other. They
  confirmed the formulas below for the exchanges and the reductions.
- 13 steps of the direct rendering beside the closed loop. With one tensor rank they
  agree at 0 ps for two and four expert ranks. With a tensor-parallel pair inside four
  expert ranks the direct rendering is 2.5 to 2.6 microseconds longer over two layers,
  and with eight expert ranks one packet longer.
- The step with eight expert ranks takes 91,313,920 ps with the default build of the
  simulator, which is the published number, and 91,189,760 ps with the build that has
  the composed network card. This study uses the second build, which the flow sessions
  need.
- Two exchanges that share both ports in one program and in one session, at eight and
  five offsets. They follow the formula of family S.
- The layer times of the roofline for 1 to 16 resident experts.

Prospective, that is never run in any form before this freeze: every step and every
graph with the new selection. The numbers come from the formulas and from a separate
longest-path solver, computed without repository code. The layer times of family U are
inputs from the unmodified roofline.

## Fatal guards

A failed guard voids the run; it is not a score.

- `G1`: this freeze commit is a strict ancestor of `HEAD`, it touches only
  `examples/dependency_dag_projection_v1`, both expectation files still carry the LF
  SHA-256 they had in it, and the scored tree is clean.
- `G2`: every file in `locked_files_lf_sha256` keeps its digest. The list holds the
  graph, its validation, the renderers, the locality rule, the session protocol and
  the attribution, on which the expected times rest.
- `G3`: the network binary and the trace converter are the pinned builds, and their
  digests are recorded.

## Formulas

With `b` picoseconds per byte (40 at 200 Gbit/s, 20 at 400), a round takes

- `2,000,000 + S b` on `rnic-nn-fluid`, with `S` bytes at the busiest port. A round
  with more than two ranks may end up to 3 ps later.
- `2,000,000 + (4,160 n + w) b` on `rnic-nn`, with `n` packets of up to 4,096 bytes at
  the busiest port and `w` bytes for the last one with its header of 64 bytes.

A ring all-reduce of two ranks takes two rounds with half of its payload. A round
inside a node takes its bytes at 450 GB/s, rounded up to a nanosecond.

Every expected time is exact, apart from those 3 ps for each exchange of more than two
ranks on the fluid network.

## Family L: the shared expert beside the exchange

Two layers, 32 prefill tokens and one decode token of one request, 2, 4 and 8 expert
ranks, one or two tensor ranks, both networks and both link rates. A layer computes
`p` before the dispatch, reduces for `t`, and then runs the dispatch, the routed
experts and the combine, together `e`, beside a shared expert of `s`. So the step takes
`2 (p + t + max(s, e))`, instead of `2 (p + t + s + e)` one after the other.

- `L1`: the 72 cells of `all_remote` take both numbers. The time to first token and the
  time per output token of the request are the prefill and the decode step.
- `L2`: the attribution of the request follows the chain. Where the shared expert is
  longer, the computation is `2 (p + s)` and the collectives are `2 t`. Elsewhere the
  computation is `p` and the routed experts, and the collectives are the rest.
- `L3`: with the tensor pair in one node and the four expert ranks on two, the cells of
  `tensor_pair_in_one_node` take both numbers.
- `L4`: with the balanced routing of the direct rendering, five steps take the numbers
  that `moe_layer_ordering_v1` published for it, and equal a direct rendering that runs
  beside them. The published numbers are an independent implementation of the overlap.
- `L5`: the cells at 400 Gbit/s on `rnic-nn` take the same time in a flow session.

## Family U: uneven experts beside a tensor-parallel pair

Ranks 0 and 1 are a tensor-parallel pair with 4 experts each, rank 2 has 2 and rank 3
has 4, 5, 6, 8 or 10. A layer computes, the pair reduces, and all four exchange.

- `U1`: a step takes `step_ps`, that is
  `2 (max(c0 + t, c3) + e)` with the exchange `e`.
- `U2`: with 4 experts on rank 3 the levels are exact, and both selections give the
  same step. With more, today's code refuses.

## Family D: named graphs

A row of `operations` holds the kind (`c` a computation, `r` a ring all-reduce, `x` a
pairwise all-to-all), the first rank, the nanoseconds or the payload bytes, and the
predecessors by index. A collective also takes the next rank. A row of the random
graphs adds the predecessors that bind the common ranks only, and the stream of a
computation.

- `D1`: the eight graphs of `cases` take `step_ps` on both networks at both rates.
- `D2`: every operation starts and ends when the solver says.
- `D3`: the two graphs with a completion boundary end with it, although background work
  goes on.

## Family R: random graphs

48 graphs with 6 to 14 operations on six ranks, with collectives on three pairs of
ranks. Every graph lists some operation before its predecessor. Collectives of a pair
share one queue, or each has its own.

- `R1`: with one queue per pair, the step takes `shared_queue_ps` on both networks, and
  every operation starts and ends when the solver says.
- `R2`: with a queue for each collective, the sink refuses exactly the graphs that
  `needs_a_session` marks, 19 on each network. The others take `own_queue_ps`.
- `R3`: in a flow session no graph is refused. An unmarked graph takes the same time,
  and a marked graph takes at least `own_queue_ps` and at most the sum of all its
  operations.

## Family S: two exchanges on the same two ports

Both ranks send `N` packets to each other, and a second exchange of the same size
starts later by `d`. With a slot of `q` = 83,200 ps, packets take turns while both are
active. The first exchange ends at `2,000,000 + 2 N q - q ceil(d / q)` and the last at
`2,000,000 + 2 N q + q`. If the first has sent everything, both take their own time.

- `S1`: in a flow session, the ten rows of `contention` take these times at 0 ps.
- `S2`: without a session, the nine rows whose intervals overlap are refused, and the
  tenth takes the same time. An interval ends with the last byte at the receiver, so
  the refusal is conservative by the time of flight.

## Family N: rounds inside a node

- `N1`: two reductions on separate pairs of one node take the longer one, and one after
  the other their sum.
- `N2`: with a fixed cost on every collective, the parallel pair pays it once on its
  longest chain, and the sequence pays it twice.

## Family O: the off path

- `O1`: without the selection, the results, the outcomes, the GOAL files and the
  completion files of the sink are byte-identical to those of the freeze commit's code.
- `O2`: the same with the default selection named.
- `O3`: with `dependencies`, a step whose levels are exact also gives the same bytes.
  Only `graph_schedules` is new.

## Directions

- `B1`: an independent computation of 1 ns on another rank forces one artifact per
  operation. Added to the split steps that run today, it changes no step time.
- `B2`: with one tensor rank and the longest shared expert, a step takes the same time
  at both link rates. With a shorter one it takes longer at 200 Gbit/s.
- `B3`: up to 6 experts on rank 3 the prefill step does not get longer, and up to 5 the
  decode step. Beyond that, both grow with the computation of rank 3 alone.
- `B4`: the same graph in a topological listing gives the same start and end for every
  operation.
- `B5`: a shared expert beside the exchange needs no additional network run.
- `B6`: with more than 4 experts on rank 3, running the levels in order would overstate
  the step by 5 to 22 percent (`in_levels_ps`).

## Refusal controls

- `R1`: with the default selection, the named graphs are refused in today's words
  before a file is written. A graph with an operation before its predecessor gets the
  documented message instead of a `KeyError`.
- `R2`: with the default selection, the lowerer refuses the overlapping shared expert
  in today's words, and it names the new selection.
- `R3`: two overlapping transfers on a common port, and two overlapping rounds inside a
  node on a common GPU, without a flow session. The message names both operations, and
  nothing is published.
- `R4`: an unknown `artifact_order`.
- `R5`: `dependencies` with an option that adds up a step from one sequence of
  artifacts: retained peer packets, the dependency cross-check, the registration
  charge, the packet breakdown, the bottleneck report, one GOAL rank per network card,
  and independent engines.
- `R6`: a completion boundary that some ranks of a collective have not reached, with
  both selections.
- `R7`: a projection that was changed: a missing or an additional predecessor, another
  order, two operations in one artifact, another completion count, and one artifact
  per operation for a graph whose levels are exact.
- `R8`: more than one transfer on `rnic-cn` without a flow session, as today.

## Sanity bounds

- Floor: no step ends before its longest operation, and none before 2,000,000 ps for
  every round on its longest chain.
- Ceiling: no step takes longer than the sum of all its operations.

## Outside this study

- Ranks that go on before the rest of their collective has finished (TRAF-16).
- Two computations at the same time on one GPU. Each takes its full speed here, as in
  the direct rendering. The record names the overlap for each rank.
- Which of the two orders a framework uses for its shared experts.
