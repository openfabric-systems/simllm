# Fixed-cost arm isolation v1 expectations (TRAF-38, TRAF-49, TRAF-99)

Frozen before any of the three features exists in the repository and before the
first scored run. The numbers live in `expectations.json`; this page says what
they mean, which of them were already known, and what would refute them. No
number here calibrates anything (`calibration_claim: false`).

## Scope

A fixed-cost envelope names three arms for the time that a collective needs
besides its bytes: `off`, `lower` and `upper`. A study runs all three and
publishes the interval. Three things are wrong with that today.

1. **TRAF-38 (an arm also sets the endpoint rate).** An active arm replaces the
   declared rate of the links inside a node by the 70.03 GB/s that were fitted
   together with its fixed cost, so the arms differ by more than the fixed cost
   as soon as a step has bytes inside a node. The step sink gets a selection
   `collective_endpoint_rate`: `profile`, the default, is the behavior of today,
   and `declared` keeps the declared rate on every arm. With `declared` the arms
   are also accepted on the packet-level null network `rnic-nn`.
2. **TRAF-49 (arms with different widths).** The only fixed cost that was
   measured between nodes covers width 2, and an envelope refuses arms with
   different widths. An envelope gets a field `coverage`: `identical`, the
   default, is the rule of today, and `intersection` covers the widths and the
   payloads that both arms anchor. A new named envelope,
   `cross-node-fixed-cost-measured-v1`, runs from the transferred estimate to the
   measurement.
3. **TRAF-99 (new, found while this study was prepared).** Both null networks
   charge 2,000,000 ps of propagation in every round. The ledger of the realized
   fixed cost, and the option that deducts the propagation from a complete
   intercept, count it once per collective. That is right for the pairwise
   exchange, which has one round, and wrong for a ring, which has `2 (W-1)`. The
   sink gets a selection `collective_propagation_per_round`, off by default.

## What was known before this freeze

These runs used the pinned network simulator and the unmodified repository at
commit `19bdcc857f`. Nothing of them is scored as a prediction.

- 36 single ring all-reduces of widths 2, 4 and 8 with 8 bytes, 64 KiB and
  256 KiB at 100 and 400 Gbit/s on both null networks. They showed the
  propagation of 2,000,000 ps in every round, which is also part of the closed
  forms that `declared_collective_forms_v1` froze.
- Eight one-layer steps (8 tokens, hidden size 1,024) through the step sink with
  the upper arm of the provisional envelope. They showed a ledger entry of
  2,000,000 ps beside a network time of 28,573,440 ps for a ring of width 8.
- The intercepts, their bands and the endpoint rates of the shipped profiles, and
  the measured 40,140,799 ps for an 8-byte all-reduce between two nodes.

Prospective, that is never run in any form before this freeze: every step in
`expectations.json`, every use of a new selection, and the new envelope. All
numbers come from the formulas below, computed without repository code.

## Fatal guards

A failed guard voids the run; it is not a score.

- `G1`: this freeze commit is a strict ancestor of `HEAD`, it touches only
  `examples/fixed_cost_arm_isolation_v1`, both expectation files still carry the
  LF SHA-256 they had in it, and the scored tree is clean.
- `G2`: every file in `locked_files_lf_sha256` keeps its digest. The list holds
  the lowering, the locality rule, the rank mapper and the simulator binding, on
  which the expected times rest.
- `G3`: the network binary and the trace converter are the pinned builds, and
  their digests are recorded.

## Workload and formulas

Two layers of 10,000 ns computation each, hidden size 4,096, two bytes per
element. A prefill step has 24 tokens and a decode step one, so the step times
are the time to first token and the time per output token of a request that runs
alone. A dense step has two ring all-reduces per layer. In the placement
`engine-per-node` two engines of four ranks share an expert group of eight; a
layer has one all-reduce in the engine and two all-to-alls over all eight ranks,
with 16 experts and 2 per token.

A round with `S` bytes at the busiest network port and `b` picoseconds per byte
(80 at 100 Gbit/s, 20 at 400) takes

- `2,000,000 + S b` on `rnic-nn-fluid`, where an all-to-all may end up to 3 ps
  later, and
- `2,000,000 + (S + 64 ceil(S / 4,096) + 4,160) b` on `rnic-nn`.

A round with `S` bytes at the busiest endpoint inside a node takes `S / rate`,
rounded up to a nanosecond. A round with both parts takes the longer one. A
collective takes its rounds plus the fixed cost of the arm, once.

## Family I: only the fixed cost changes (TRAF-38)

With the declared rate, for the five arms `off`, and `lower` and `upper` of the
two shipped envelopes:

- `I1`: the `off` arm takes `off_step_ps` in the 48 cells of `isolation`, at 0 ps
  on the ring placements, and at most 12 ps later in `engine-per-node`, which has
  four all-to-alls.
- `I2`: in every cell, and in `engine-per-node` on `rnic-nn` at both link rates,
  another arm adds exactly `arm_adds_ps`.
- `I3`: everything else is identical across the arms: the GOAL files and the
  completion files byte for byte, and the local service, the network service, the
  bytes and the phases of the locality record.
- `I4`: the recorded local and network services sum to `local_ps` and `fabric_ps`,
  and the records name the declared rate.

## Family C: the coupled selection, which stays the default

- `C1`: at 400 Gbit/s on the fluid network and with 450 GB/s declared, an active
  arm adds `arm_adds_ps` plus `rate_adds_ps`. The second part is the slower rate.
  It is zero where the network decides every round.
- `C2`: the recorded local service is that of the fitted rate.

## Family P: the propagation of every round (TRAF-99)

- `P1`: with the new booking, the ledger names `booked_per_round_ps` for every
  collective in the six placements of `booked`, at both rates and on both
  networks. That equals the recorded network time less the time of the bytes, at
  0 ps for the rings and within 3 ps for the all-to-all on the fluid network; the
  time of the all-to-all on `rnic-nn` has no formula here. Without the new booking
  the ledger names `booked_per_collective_ps`.
- `P2`: with the deduction, a ring of width `W` is charged
  `surcharge_per_round_ps`, or `surcharge_per_collective_ps` without the new
  booking, and the prefill steps take `deduplicated_steps_400g_fluid_ps`.
- `P3`: the charge and the propagation of a ring then add up to what the profiles
  themselves say. The provisional arm gives its own estimate at every width. The
  local arm gives the low edge of the provisional band, which that profile
  derived by replacing every link step of 1,617,160 ps by a network step of
  2,000,000 ps.
- `P4`: an 8-byte all-reduce between two nodes, charged with the measured profile,
  takes the measured 40,140,799 ps plus 160 ps for its bytes on the fluid network.
  This reproduces a calibration point and is not a prediction. Without the new
  booking it would take 5 percent more, and without any deduction 10 percent.

## Family M: the measured envelope (TRAF-49)

- `M1`: both shipped envelopes keep `bracket_ps` and `realized_bracket_ps` at
  every width.
- `M2`: the new envelope covers width 2 and payloads of 8 to 262,144 bytes, with
  the brackets in the JSON.
- `M3`: two ranks on two nodes take `step_ps` with its arms, with and without the
  deduction, at both rates and on both networks.

## Family O: the off paths

- `O1`: without the new selections, the results, the outcomes, the ledgers, the
  GOAL files and the completion files of the step sink are byte-identical to those
  of the freeze commit's code, over the placements, both shipped envelopes, their
  arms, the bare profiles and both deduction settings.
- `O2`: naming the defaults gives the same bytes as leaving them out.

## Directions

- `B1`: with the coupled selection, the `lower` arm of the intra-node envelope,
  whose fixed cost is zero, makes the all-local prefill step 1.718 times as long
  as `off`. With the declared rate the two are equal.
- `B2`: twice the declared rate inside a node shortens the all-local step by the
  same time on every arm, and changes no step in which the network decides every
  round.
- `B3`: four times the link rate shortens a step by the same time on every arm.
- `B4`: the deduction once per collective overstates the fixed cost of a ring, and
  more so for a wider one: 1.148, 1.416 and 1.525 times the provisional estimate
  at widths 2, 4 and 8.
- `B5`: on both networks and at both rates, the two arms of the measured envelope
  differ by 106,612,028 ps a step, with and without the deduction.

## Refusal controls

Each case raises before anything runs, and the message names what is wrong.

- `R1`: the declared rate or the booking per round without an envelope or a
  profile, an unknown rate selection, and a booking that is not a bool.
- `R2`: with the default selection, the refusals of today and their messages: an
  overridden declared rate beside an active arm, and an active arm on `rnic-nn`.
- `R3`: the declared rate with an active arm on `rnic-cn`, whose latency depends
  on the topology.
- `R4`: the declared rate for a profile that brings its own protocol model for the
  bytes.
- `R5`: today's refusal of arms with different widths, at the default coverage.
- `R6`: an unknown coverage, an intersection without a common width or without a
  common payload, and one whose lower arm is not cheaper at a common width.
- `R7`: a width that one arm anchors and the other does not, when the bracket is
  asked for and in the step sink; the message names the arm that lacks it.
- `R8`: the same for a payload, in the step sink.
- `R9`: an envelope whose arms have different endpoint rates, with the default
  selection.
- `R10`: the deduction with the booking per round, for an envelope whose arms
  change places once the whole source transport is deducted.

## Sanity bounds

- Floor: 14 rounds of 2,000,000 ps bound a ring of width 8 between nodes from
  below, whatever the arm; the ledger of today names 2,000,000 ps for it.
- Ceiling: the deducted provisional arm cannot exceed its own estimate, since its
  estimate already contains a network step for every round.

## Outside this study

- Which arm is right. The envelope is over the arms that a study can select.
- One envelope serves every collective of a step, also in a placement where some
  stay inside a node and others leave it.
- The measured arm is NCCL's kernel socket transport between two A100 nodes. It is
  not a measurement of the network that the simulator runs, and it covers one
  width.
- The deployment planner, which prices a collective without a network run and
  counts one propagation for it.
- Changing the defaults. Published results carry the coupled rate and the booking
  per collective.
