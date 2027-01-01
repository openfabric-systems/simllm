# Fixed-cost arm isolation v1 results (TRAF-38, TRAF-49, TRAF-99)

## Verdict

**PASS, except `R10` (first scored run, `calibration_claim: false`).** The run
scored commit `dfcfa07c8ccf44076ba2c81dace4e560b3fa30f3` against the
expectations frozen in `5b95490fd2533208925c857372af84d970d7732e`
(`expectations.json` LF SHA-256
`d273971a2568ad90714a2969cbe2d740b2bb6261687071d40b356e203119f9c3`,
`expectations.md` LF SHA-256
`773ee1b4230f14b7a2db6d9b777fd9e7ac3426dffaf99eb0bb59b846612159f5`). All
`3/3` fatal guards held. `15/15` families, `5/5` directions and `9/10` refusal
controls passed. `results.json` has the SHA-256
`034b5201cc4b6161d92d5130d2a72a350acbd9f2f4fbaf9f843d9e8b045049fd`.

`R10` failed because the freeze contradicts itself. It asks to refuse a deduction
for every envelope whose arms change places once their whole transport is deducted.
The measured envelope is one of these, and `M3` and `B5` run it with a deduction.
No code can meet all three, and this was found before the scored run. The rule that
was built instead is described [below](#the-control-that-the-freeze-contradicts).

What the study means for the three tasks:

- **TRAF-38.** With `collective_endpoint_rate="declared"` the arms of an envelope
  differ by their fixed cost and by nothing else, in every placement and on both
  null networks. Today's default also changes the rate of the links inside a node,
  so the `lower` arm of the intra-node envelope, whose fixed cost is zero, makes an
  all-local prefill step 1.718 times as long.
- **TRAF-49.** An envelope can cover the widths and the payloads that both of its
  arms anchor. `cross-node-fixed-cost-measured-v1` is the first one with a cost that
  was measured between nodes.
- **TRAF-99.** With `collective_propagation_per_round=True` the propagation is
  booked and deducted in every round, as the network charges it. A deducted ring
  then costs what its profile says. Counted once per collective, a ring of width 8
  between nodes costs 1.525 times that.

All three are selections. The defaults are those of before, and published results
do not move.

## Fatal guards

| Guard | Outcome | Evidence |
|---|---|---|
| `G1` freeze before code | PASS | the freeze commit is a strict ancestor of the scored commit and holds the two expectation files only; both are unchanged; the scored tree was clean |
| `G2` locked files | PASS | `13/13` digests, among them the lowering, the locality rule, the rank mapper and the simulator binding |
| `G3` pinned simulator | PASS | both tools were built from `6efec16c54595e8905d37eb45ed9fc9fd7650be2`, the commit of the submodule; `provenance` has their digests |

## Scored families

| Family | Task | Outcome | Observed |
|---|---|---|---|
| `I1` the `off` arm | TRAF-38 | PASS | `48/48` steps end at their closed form at `0 ps`, also in the placement with exchanges between its engines, for which the freeze allowed 12 ps |
| `I2` the other arms | TRAF-38 | PASS | `224/224` differences to `off` equal the fixed cost of the arm at `0 ps` |
| `I3` everything else | TRAF-38 | PASS | in all 56 cells the GOAL files, the completion files and the locality record without the fixed cost are identical across the five arms |
| `I4` the declared rate | TRAF-38 | PASS | the local and the network services sum to their closed forms, and every record names the declared rate |
| `C1` today's arms | TRAF-38 | PASS | `32/32` steps: the default adds the fixed cost and the time of the slower rate |
| `C2` today's rate | TRAF-38 | PASS | the local services are those of the fitted 70,027,079,100 bytes/s |
| `P1` the ledger | TRAF-99 | PASS | in `48/48` steps the booked propagation is the frozen one; booked per round, it equals the recorded network time less the time of the bytes |
| `P2` the deduction | TRAF-99 | PASS | `48/48` charges, totals and steps, for both ways of counting |
| `P3` the profiles' own numbers | TRAF-99 | PASS | a ring charged with the provisional profile costs its estimate, and one charged with the local profile the low edge of the provisional band, at widths 2, 4 and 8 |
| `P4` the measured all-reduce | TRAF-99 | PASS | 8 bytes between two nodes take `40,140,959 ps` on the fluid and `40,309,919 ps` on the packet network, against `40,140,799 ps` measured |
| `M1` the shipped envelopes | TRAF-49 | PASS | both keep both brackets at every width |
| `M2` the measured envelope | TRAF-49 | PASS | width 2, payloads of 8 to 262,144 bytes, `[13,487,792, 40,140,799]` ps |
| `M3` its steps | TRAF-49 | PASS | `20/20` steps at `0 ps` |
| `O1` the off path | all | PASS | 170 steps on seven placements, with every envelope, arm and profile, and 11 refusals are byte-identical to those of the freeze commit's code |
| `O2` named defaults | all | PASS | naming the two defaults changes none of these files |

A step of two layers at 400 Gbit/s on the fluid network with 450 GB/s declared
inside a node, in picoseconds, for the intra-node envelope:

| Placement | Step | `off` | `lower`, declared rate | `lower`, today | `upper`, declared rate | `upper`, today |
|---|---|---:|---:|---:|---:|---:|
| 8 ranks on one node | prompt of 24 tokens | `23,080,000` | `23,080,000` | `39,656,000` | `143,592,116` | `160,168,116` |
| 8 ranks on two nodes | prompt of 24 tokens | `159,525,120` | `159,525,120` | `159,525,120` | `280,037,236` | `280,037,236` |
| 8 ranks on eight nodes | prompt of 24 tokens | `159,525,120` | `159,525,120` | `159,525,120` | `280,037,236` | `280,037,236` |
| two engines of 4 ranks, a node each | prompt of 24 tokens | `45,048,640` | `45,048,640` | `52,152,640` | `197,051,090` | `204,155,090` |
| 8 ranks on one node | one token | `20,168,000` | `20,168,000` | `20,840,000` | `140,680,116` | `141,352,116` |
| 8 ranks on two nodes | one token | `133,146,880` | `133,146,880` | `133,146,880` | `253,658,996` | `253,658,996` |
| 8 ranks on eight nodes | one token | `133,146,880` | `133,146,880` | `133,146,880` | `253,658,996` | `253,658,996` |
| two engines of 4 ranks, a node each | one token | `28,715,360` | `28,715,360` | `29,015,360` | `180,717,810` | `181,017,810` |

What a ring all-reduce costs beyond its bytes, in picoseconds, when the propagation
is deducted from the profile. The profile's own number is the provisional estimate,
the low edge of its band for the local profile, and the measurement for the socket
profile:

| Profile | Width | Rounds | Profile's own number | Counted per round | Counted once, as today | Once over per round |
|---|---:|---:|---:|---:|---:|---:|
| `b200-nccl-2.27-local-v1` | 2 | 2 | `11,487,792` | `11,487,792` | `12,722,112` | 1.107 |
| `b200-nccl-2.27-local-v1` | 4 | 6 | `18,042,207` | `18,042,207` | `25,745,167` | 1.427 |
| `b200-nccl-2.27-local-v1` | 8 | 14 | `35,487,789` | `35,487,789` | `56,128,029` | 1.582 |
| `b200-nccl-2.27-cross-node-provisional-v1` | 2 | 2 | `13,487,792` | `13,487,792` | `15,487,792` | 1.148 |
| `b200-nccl-2.27-cross-node-provisional-v1` | 4 | 6 | `24,042,207` | `24,042,207` | `34,042,207` | 1.416 |
| `b200-nccl-2.27-cross-node-provisional-v1` | 8 | 14 | `49,487,789` | `49,487,789` | `75,487,789` | 1.525 |
| `a100-nccl-2.31-cross-node-socket-v1` | 2 | 2 | `40,140,799` | `40,140,799` | `42,140,799` | 1.050 |

A prefill step of two ranks on two nodes with the measured envelope, in picoseconds:

| Network | Gbit/s | `off` | `lower` | `upper` | `lower`, deducted per round | `upper`, deducted per round |
|---|---:|---:|---:|---:|---:|---:|
| `rnic-nn` | 100 | `102,560,000` | `156,511,168` | `263,123,196` | `140,511,168` | `247,123,196` |
| `rnic-nn` | 400 | `52,640,000` | `106,591,168` | `213,203,196` | `90,591,168` | `197,203,196` |
| `rnic-nn-fluid` | 100 | `98,914,560` | `152,865,728` | `259,477,756` | `136,865,728` | `243,477,756` |
| `rnic-nn-fluid` | 400 | `51,728,640` | `105,679,808` | `212,291,836` | `89,679,808` | `196,291,836` |

## Directions and refusals

- `B1`: the zero-cost arm makes the all-local prefill step 1.718 times as long when it
  sets the rate, and leaves it unchanged with the declared rate.
- `B2` and `B3`: a faster rate, inside a node or between nodes, shortens a step by
  the same time on all five arms, and by nothing where it is not used.
- `B4`: counting the propagation once overstates a ring 1.148, 1.416 and 1.525 times
  at widths 2, 4 and 8. The pairwise exchange has one round and does not change.
- `B5`: the arms of the measured envelope are 106,612,028 ps a step apart at both
  rates, on both networks, with and without the deduction.
- Without the new booking the measured all-reduce would take 5.0 percent more than
  was measured, and without any deduction 10.0 percent.
- Refusals: the cases of `R1` to `R9` each raise an error that names the cause, and
  the step sink raises it before a file is written.

## The control that the freeze contradicts

The deduction of a round takes the same 2,000,000 ps from both arms until the
transport of one of them is used up. The arms can meet or change places at that
point. `R10` looked at the end of this, where the whole transport is deducted. The
two arms of the measured envelope change places there, because nearly all of the
socket measurement is transport. No collective gets there: at width 2 the arms keep
their order for 16 rounds, and a ring has two.

The rule that was built looks at the rounds that a collective has. The bracket is
refused when its lower arm is not cheaper over these rounds, and the step sink asks
before it writes a file. Every shipped envelope keeps its order over a ring: the
provisional one for 2, 8 and 20 rounds at widths 2, 4 and 8, where a ring has 2, 6
and 14, and the intra-node one always. An envelope whose arms do change places over
a ring of two ranks is refused, and runs with the default booking. These checks were
written after the freeze and are listed apart, under `after_the_freeze`.

## What ran before the scored run

No step of this study ran in the network simulator before the scored run. These did
run:

- The probes that the frozen page lists.
- The unit tests, in which every network run takes the same made-up time.
- The older tests that need the simulator, with steps of their own.
- The whole harness with the closed form in place of the simulator. Twelve defects,
  put into copies of the code or into that closed form one at a time, were all
  noticed by at least one family or control.

No expectation changed. The unit tests of the new code were checked with 35
deliberate faults, and each fault made a test fail.

## Beyond the frozen expectations

- Two cells of `collective_fixed_cost_locality_v1` and `collective_propagation_dedup_v1`
  have 24 rings of width 4 between nodes in every step. Their ledgers book
  144,000,000 ps of propagation where 48 exchanges also leave the node, and
  96,000,000 ps where 24 do. Run again with the new booking, the ledgers name
  384,000,000 and 336,000,000 ps, and the step times are the published ones. These
  step times always contained every round, and only the ledger and the deduction did
  not. The published files stay as they are.
- The deployment planner does the same without a network run (DEPLOY-27).

## Limits

- One arm serves every collective of a step. Where some collectives stay inside a
  node and others leave it, no single envelope fits both (TRAF-100).
- The arms of the measured envelope belong to different transports, an estimate for
  RDMA and a measurement over NCCL's kernel socket transport. It covers one width.
- The declared rate and the fitted fixed cost do not come from the same fit. The
  study shows what each does alone, not which pair describes a machine.
- All times are model times. Nothing here is measured on a device.

## Reproduce

```bash
export SIMLLM_HTSIM_RNIC=<build>/datacenter/htsim_rnic SIMLLM_TXT2BIN=<build>/txt2bin
python examples/fixed_cost_arm_isolation_v1/run_study.py --output-root <new folder> --check
```

The study takes about 40 seconds on 32 cores.

The command gives these results at commit
`65b78881ce3fa64ec355b5426503cfe39521f5dd`. Guard `G2` compares the files that the
freeze lists with those of the tree, so on later code the study ends as VOID once
one of them has changed. At commit `656dd077d9bed810567d58c2db8c31b0f4454145`, where
four of the 13 had changed, every other check and number was the same.

## Closure

Closes TRAF-38, TRAF-49 and TRAF-99. Registers TRAF-100 and DEPLOY-27.
