# Dependency DAG projection v1 results (TRAF-15)

## Verdict

**PASS, except family `R3` and refusal control `R1`, which are wrong for one graph
each (first scored run, `calibration_claim: false`).** The run scored commit
`bf88f8c11eebba617ec2c096f58604665ce96e3e` against the expectations frozen in
`90aa0f743b996b0279c512299883c85c0e3c39d7` (`expectations.json` LF SHA-256
`54fdc62b44e1c132a4e1b01f3c36d6c5a984e35da2757ad29037644e76852517`,
`expectations.md` LF SHA-256
`a52c8d2137fb827a416b736df19255772b4cc95081ed2257f5f5e213398d82dd`). All
`3/3` fatal guards held. `19/20` families, `6/6` directions and `7/8` refusal
controls passed. `results.json` has the SHA-256
`466219f81f9f4069c16c3f0d2ad7ed3ed3e88595c4c7037436783998fea9b07a`.

Both misses were known from development runs before the scored run. The freeze was
not edited, and both are scored as failed.

- Family `R3` gives graph 18 the same time in a flow session as without one. It takes
  42,240 ps longer there, 0.11 percent, because the packet network has one clock for
  all its ports. The freeze left this clock out
  ([details](#the-clock-that-the-freeze-left-out)).
- Control `R1` expects today's code to refuse all eight named graphs. It accepts one
  of them and times it correctly ([details](#the-graph-that-runs-today)).

What the study means for TRAF-15:

- With `artifact_order="dependencies"` the step sink takes a graph that causal levels
  cannot hold. Every operation waits for its own predecessors and for nothing else.
- A shared expert can run beside the exchange of the routed experts, and a layer then
  takes the longer of the two. With four expert ranks at 400 Gbit/s on the packet
  network, 10 microseconds of shared expert in each of two layers no longer add to the
  prefill step, which takes 48.307 instead of 68.307 microseconds.
- A rank outside the tensor-parallel group can compute longer than the group. Running
  the levels one after the other would overstate these steps 1.059 to 1.215 times.
- The default is the behavior of before. 86 steps and graphs with their records and
  files are byte-identical to those of the freeze commit's code.

## Fatal guards

| Guard | Outcome | Evidence |
|---|---|---|
| `G1` freeze before code | PASS | the freeze commit is a strict ancestor of the scored commit and holds the two expectation files only; both are unchanged; the scored tree was clean |
| `G2` locked files | PASS | `14/14` digests, among them the graph, its validation, the renderers, the locality rule, the session protocol and the attribution |
| `G3` pinned simulator | PASS | both tools were built from `6efec16c54595e8905d37eb45ed9fc9fd7650be2`, the commit of the submodule; `provenance` has their digests |

## Scored families

| Family | Outcome | Observed |
|---|---|---|
| `L1` a shared expert beside the exchange | PASS | `144/144` times of 72 cells, one operation after the other and overlapping |
| `L2` the attribution of the request | PASS | `168/168`; the computation and the collectives are those of the longest chain |
| `L3` with the tensor pair in one node | PASS | `24/24` times |
| `L4` the direct rendering | PASS | `5/5` steps equal the published times and a direct rendering that ran beside them |
| `L5` in a flow session | PASS | `18/18` cells take the same time |
| `U1` uneven experts beside a tensor-parallel pair | PASS | `40/40` steps |
| `U2` where the levels are exact | PASS | `40/40`; both selections agree with 4 experts on rank 3, and today's code refuses the others |
| `D1` named graphs | PASS | `32/32` steps |
| `D2` their operations | PASS | in `32/32` runs every operation starts and ends when the solver says |
| `D3` a completion boundary | PASS | `8/8` steps end with it, although background work goes on |
| `R1` random graphs, one queue per pair | PASS | in `96/96` runs the step and every operation take their frozen times |
| `R2` a queue for each collective | PASS | the 19 marked graphs are refused on each network, and the others take their frozen times |
| `R3` the same in a flow session | **FAIL** | `47/48`; graph 18 takes 37,969,840 ps instead of 37,927,600 ps |
| `S1` two exchanges on the same ports | PASS | `10/10` rows at `0 ps` |
| `S2` the same without a session | PASS | the nine rows that overlap are refused, and the tenth takes the same time |
| `N1` rounds inside a node | PASS | `2/2`; two pairs of a node work at the same time |
| `N2` a fixed cost on them | PASS | `4/4`; the parallel pairs pay it once and the sequence twice |
| `O1` the off path | PASS | 86 steps and graphs and the words of the refusals are byte-identical to those of the freeze commit's code |
| `O2` the named default | PASS | naming it changes none of these files |
| `O3` the new selection on exact levels | PASS | the same files again |

A step of two layers with one tensor rank at 400 Gbit/s on the packet network, in
microseconds. The shared expert runs once in every layer:

| Step | Shared expert | 2 ranks, in turn | beside | 4 ranks, in turn | beside | 8 ranks, in turn | beside |
|---|---:|---:|---:|---:|---:|---:|---:|
| prompt of 32 tokens | 4 | 50.982 | 42.982 | 56.307 | 48.307 | 58.970 | 50.970 |
| prompt of 32 tokens | 10 | 62.982 | 42.982 | 68.307 | 48.307 | 70.970 | 50.970 |
| prompt of 32 tokens | 40 | 122.982 | 92.000 | 128.307 | 92.000 | 130.970 | 92.000 |
| one token | 1 | 15.666 | 13.666 | 16.167 | 14.167 | 17.417 | 15.417 |
| one token | 2.5 | 18.666 | 13.666 | 19.167 | 14.167 | 20.417 | 15.417 |
| one token | 10 | 33.666 | 23.000 | 34.167 | 23.000 | 35.417 | 23.000 |

A step of two layers where rank 3 has more experts than the tensor-parallel pair, on
the same network, in microseconds. `Levels` is what the levels would take one after
the other, which today's code refuses to run from 5 experts on:

| Experts on rank 3 | Prefill, levels | dependencies | ratio | Decode, levels | dependencies | ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 57.044 | 57.044 | 1.000 | 39.331 | 39.331 | 1.000 |
| 5 | 61.538 | 57.044 | 1.079 | 43.825 | 39.331 | 1.114 |
| 6 | 66.032 | 57.044 | 1.158 | 48.319 | 39.899 | 1.211 |
| 8 | 75.020 | 64.025 | 1.172 | 57.307 | 48.887 | 1.172 |
| 10 | 84.008 | 73.013 | 1.151 | 66.295 | 57.875 | 1.145 |

Two exchanges of 262,144 bytes on the same two ports in a flow session, in
microseconds. One alone takes 7.408:

| The second starts at | One ends at | The other ends at |
|---:|---:|---:|
| 0.000 | 12.650 | 12.733 |
| 1.331 | 11.318 | 12.733 |
| 2.662 | 9.987 | 12.733 |
| 3.993 | 8.656 | 12.733 |
| 6.656 | 7.408 | 14.064 |

## Directions and refusals

- `B1`: an independent computation on another rank forces one artifact per operation
  and changes no step in `72/72` cells.
- `B2`: a shared expert that is longer than the exchange makes the step independent of
  the link rate. With a shorter one the step takes longer at 200 Gbit/s.
- `B3`: up to 6 experts on rank 3 leave the prefill step unchanged, and up to 5 the
  decode step. Beyond that the step grows with the computation of rank 3 alone.
- `B4`: a topological listing gives the same start and end for every operation.
- `B5`: a shared expert beside the exchange needs no additional network run.
- `B6`: running the levels in order would overstate the 32 steps 1.059 to 1.215
  times.
- Refusals: the cases of `R2` to `R8` each raise an error that names the cause, and
  nothing is published. For `R1`, today's words refuse `55/56` graphs.
- No step of 738 is shorter than its floor or longer than its ceiling.

## The clock that the freeze left out

In a flow session all transfers of a step share one network. The ideal packet network
has one clock of packet slots for all its ports, with 83,200 ps a slot at 400 Gbit/s.
A flow that starts while another one is sending waits for the next slot, also when the
two have no port in common. The freeze gave such graphs the time that they take
without a session. In 28 of 29 graphs this holds for the step. In graph 18 a flow on
the longest chain waits. The clock belongs to the ideal profile and is described in
[pp_arrival_regimes_v1](../pp_arrival_regimes_v1/RESULTS.md).

After the freeze, `closed_forms.py` got a model of this network: the clock, the turns
on a common port, and a queue pair that reports its transfers in the order in which
they were posted. It has no number to adjust, but its rules were chosen with the
answers of the simulator at hand. It gives the start and the end of every operation in
all 48 random graphs and in the ten rows of family S (`58/58`). These checks are
listed apart, under `after_the_freeze`.

14 of the 19 graphs that need a session end later than they would with a network for
each transfer, by up to 3,827,200 ps.

## The graph that runs today

One level of `collective-and-computation-in-a-level` holds an exchange and a
computation of the same rank. The freeze lists it among the graphs that today's code
refuses. That code takes it, because every operation of the level waits for the whole
level before, and its 35,000,000 ps are the frozen time.

With `dependencies` this graph still gets one artifact per operation, as the freeze
expects, so that each operation has its own times. The levels are kept when each of
them holds one operation, or one computation on each of several ranks. `O3` covers
those graphs.

## What changed on the off path

- A graph that lists an operation before its predecessor raised a `KeyError`. It now
  gets the documented refusal.
- The projector refuses with `ArtifactOrderError`, which is a `ValueError`.
- The lowerer's refusal of the overlapping shared expert also names the new selection.

## What ran before the scored run

- The probes that the frozen page lists.
- The harness on the uncommitted code, several times, with the simulator. It showed
  both misses. One error of the harness itself was corrected: family `L2` used the
  formula of the network for a reduction inside a node.
- The unit tests, in which every network run takes a made-up time.

No expectation changed.

## Limits

- An artifact waits for every rank of its predecessors. Ranks that go on alone stay
  with TRAF-16.
- Two computations at the same time on one GPU each take their full speed, as in the
  direct rendering. The record `graph_schedules` names the time for each rank
  (COMP-93).
- In a flow session every rank has one queue pair, so collectives of different
  communicators wait for each other's reports. Without this rule the packet model gives
  another step for 6 of the 48 random graphs, between 1,248,000 ps shorter and
  541,440 ps longer (BACK-77).
- Options that add up a step from one sequence of artifacts are refused (TRAF-101).
- The study does not say which order a framework uses for its shared experts.
- All times are model times. Nothing here is measured on a device.

## Reproduce

```bash
export SIMLLM_HTSIM_RNIC=<build>/datacenter/htsim_rnic SIMLLM_TXT2BIN=<build>/txt2bin
python examples/dependency_dag_projection_v1/run_study.py --output-root <new folder> --check
```

The simulator needs the build option `HTSIM_ENABLE_SIMLLM_RNIC`, because the flow
sessions use the composed network card. The study takes about 20 seconds on 32 cores.

The command gives these results at commit
`9783085877ea4ea414d9c28f34324a881850a1b2`. Guard `G2` compares the files that the
freeze lists with those of the tree, so on later code the study ends as VOID once
one of them has changed. At commit `656dd077d9bed810567d58c2db8c31b0f4454145`, where
three of the 14 had changed, every other check and number was the same.

## Closure

Closes TRAF-15. Registers TRAF-101, COMP-93 and BACK-77.
