# Declared collective forms v1 results (TRAF-5, TRAF-6, TRAF-40)

## Verdict

**PASS (first scored run, `calibration_claim: false`).** The run scored commit
`ec59cd77bd2dea9dfbc8b10f313fa34c0c05432b` against the expectations frozen in
`a02f4d87869302c6a56bfca39ef7badd029aee8b` (`expectations.json` LF SHA-256
`de57c5963749803f2eb007d623ca14c1fa1591843271aaa4648c53ed120dfde3`,
`expectations.md` LF SHA-256
`717a6185369afcef5be67dfa9b637877405fdc74e2a280e1fd802c03692ee881`). All `4/4`
fatal guards held, and all `18/18` families, `7/7` directions and
`10/10` refusal controls passed. Every step ends at its frozen time, at `0 ps`
residual. One record of the trace, an all-to-all, ends 1 ps after its closed form,
inside the frozen rounding of 3 ps. `results.json` has the SHA-256
`be74b7520cb65ddefc8c6c6f3e39c67d903e13c3e0a2f614c9aa5457c82bc841`.

What that means for the three tasks:

- **TRAF-40.** A step declares how its experts exchange their tokens, and a
  declaration that contradicts the model or the groups is refused. The all-gather
  and the reduce-scatter that vLLM uses by default under data parallelism are
  rendered, in the three framings of vLLM's models. The pinned model code issues
  the same calls with the same groups and bytes. Without a declaration nothing
  changes.
- **TRAF-6.** The tensor-parallel ranks can split the tokens of a step around the
  norms, around the expert block, or around the whole decoder layer. Around the
  norms this sends the same messages as the all-reduce it replaces, unless tokens
  have to be padded.
- **TRAF-5.** A file in the `simllm-collective-trace-v1` format becomes a GOAL
  trace. A step written in that format gives back its messages and its time.

## Fatal guards

| Guard | Outcome | Evidence |
|---|---|---|
| `G1` freeze before code | PASS | the freeze commit is a strict ancestor of the scored commit and touches only this folder; both files are unchanged; the scored tree was clean |
| `G2` locked files | PASS | `16/16` digests, among them the trace joiner, the locality rule, the rank mapper and the simulator binding |
| `G3` no vLLM, no torch | PASS | every lane but the one with the real vLLM ran in a process that cannot import either |
| `G4` pinned simulator | PASS | both tools were built from `6efec16c54595e8905d37eb45ed9fc9fd7650be2`, the commit of the submodule; `provenance` has their digests |

## Scored families

| Family | Task | Outcome | Observed |
|---|---|---|---|
| `E1` completion time | TRAF-40 | PASS | 12 forms at both rates and on both profiles, `48/48` at `0 ps` |
| `E2` operations and bytes | TRAF-40 | PASS | names, order, groups, rounds and bytes of all 12 forms; every member of a group sends to the next one only, once per round |
| `E3` graph and step sink | TRAF-40 | PASS | the execution graph gives the same messages in `12/12` forms, and the step sink the same time in `24/24` cells |
| `E4` placement | TRAF-40 | PASS | with every engine on its own node, `18/18` cells have the frozen time and the frozen bytes inside and between nodes; with one GPU per node, `24/24` cells take the time of `E1` |
| `E5` naive expert parallelism | TRAF-40 | PASS | declaring the group adds no operation and leaves the GOAL text as it was; in the last layer, two ranks that own different numbers of experts compute for `462,372,000` and `199,478,000 ps` |
| `E6` against the all-to-all | TRAF-40 | PASS | both exchanges at 2, 4 and 8 engines, 1 and 512 tokens and both rates, `24/24` at `0 ps` |
| `N1` nothing to pad | TRAF-6 | PASS | at 512 tokens and widths 2, 4 and 8 the GOAL text equals that of the all-reduce, although every site now has two operations |
| `N2` padding | TRAF-6 | PASS | widths 2, 4 and 8 with 1, 5, 512 and 515 tokens, `48/48` times at `0 ps`, with the frozen messages and bytes |
| `N3` beside an exchange | TRAF-6 | PASS | `4/4` byte-identical to the same exchange without the norm region |
| `N4` step sink | TRAF-6 | PASS | `8/8` cells at `0 ps` |
| `T1` eight records | TRAF-5 | PASS | at 100 Gbit/s the records end between `200,257,921` and `10,515,316,480 ps`; seven end at `0 ps` from the closed form at both rates, and the all-to-all 1 ps after it, inside the frozen rounding of 3 ps |
| `T2` a step and back | TRAF-5 | PASS | 13 steps written as 6 to 36 records give the same messages in the same order, and end 640 to 960 ps later, because a record starts at a whole nanosecond |
| `T3` files | TRAF-5 | PASS | `14/14` files read and written again have the same records and the same bytes |
| `V1` derived forms | TRAF-40 | PASS | five deployments bind the frozen ranks and form; for `GraniteMoeForCausalLM` with two engines of two ranks, a prefill of 64 tokens spends `260,866,560 ps` on the network and a decode step `77,246,720 ps` |
| `V2` without the setting | TRAF-40 | PASS | the default backend is refused and the message names the setting; dense, naive and reducing deployments write the same bytes as before |
| `V3` real vLLM code | TRAF-40, TRAF-6 | PASS | vLLM 0.27.1 with recording process groups makes the 12 listed calls for each of the three framings, with 8 and with 5 tokens per engine; the nine architectures use the listed framing |
| `O1` without a form | all | PASS | 77 traces, 142 execution graphs, 141 step-sink outcomes and 8 adapter streams are byte-identical to those of the freeze commit's code |
| `O2` declared as before | TRAF-40 | PASS | declaring the all-to-all equals passing the group, and declaring the reduction equals leaving it out, as text and as graph |

Completion time of the three-layer step with 512 tokens per engine, in
picoseconds. `T` is the tensor-parallel width and `D` the number of engines. The
last two columns place every engine on a node of its own.

| T | D | Split of the tokens | 100 Gbit/s, `rnic-nn-fluid` | 400 Gbit/s, `rnic-nn-fluid` | 400 Gbit/s, `rnic-nn` | On nodes, 400 Gbit/s, `rnic-nn-fluid` | Bytes between nodes |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 2 | none | `2,063,130,240` | `547,282,560` | `555,676,800` | `547,282,560` | `50,528,256` |
| 1 | 4 | none | `6,129,390,720` | `1,581,847,680` | `1,607,030,400` | `1,581,847,680` | `303,169,536` |
| 1 | 8 | none | `14,261,911,680` | `3,650,977,920` | `3,709,737,600` | `3,650,977,920` | `1,414,791,168` |
| 2 | 2 | none | `4,100,396,160` | `1,074,599,040` | `1,091,856,000` | `603,214,560` | `101,056,512` |
| 2 | 2 | expert block | `4,625,644,800` | `1,219,411,200` | `1,239,398,400` | `865,872,840` | `75,792,384` |
| 2 | 2 | decoder layer | `4,284,100,480` | `1,129,525,120` | `1,147,952,000` | `856,549,840` | `75,792,384` |
| 2 | 4 | none | `8,166,656,640` | `2,109,164,160` | `2,143,209,600` | `1,637,779,680` | `606,339,072` |
| 2 | 4 | expert block | `8,715,905,280` | `2,277,976,320` | `2,315,750,400` | `1,924,437,960` | `353,697,792` |
| 2 | 4 | decoder layer | `8,374,360,960` | `2,188,090,240` | `2,224,304,000` | `1,915,114,960` | `353,697,792` |
| 4 | 2 | none | `5,155,029,120` | `1,374,257,280` | `1,397,443,200` | `631,198,560` | `202,113,024` |
| 4 | 2 | expert block | `5,969,902,080` | `1,618,475,520` | `1,646,880,000` | `1,061,181,480` | `88,424,448` |
| 4 | 2 | decoder layer | `5,448,585,600` | `1,474,646,400` | `1,500,336,000` | `1,047,192,480` | `88,424,448` |

## Directions and refusals

- `B1` and `B2`: the faster link completes earlier in all 69 comparisons, and the
  packet profile completes later than the fluid one in all 48.
- `B3`: on a flat network the form without a split completes first, then the
  decoder layer, then the expert block. The decoder layer takes 2.6 to 7.5
  percent more network time than no split, and the expert block 6.8 to 18.2 percent.
- `B4`: with the engines on nodes, the form without a split sends 4/3, 12/7 and
  16/7 times the bytes of the others between the nodes and still completes first.
  Its groups use all network ports of a node at once.
- `B5`: the dispatch of the all-gather sends 1.0078 times the bytes of the all-to-all
  at 2, 4 and 8 engines, 2.0156 times at 16 and 4.0312 times at 32.
- `B6`: the norm region costs time only when tokens have to be padded. At width 8,
  400 Gbit/s and the fluid profile, the network part grows by 7.1 percent for one
  token and by 0.8 percent for 515.
- `B7`: for one token per engine, the all-gather exchange takes 2.6062 times the
  network time of the all-to-all with 4 engines and 4.8147 times with 8, because
  every round pays the latency. At 512 tokens the two factors are 1.0196 and
  1.0243.
- Refusals: the 43 cases of `R1` to `R10` each raise an error whose message names
  the cause or the task that owns it.

## What ran before the scored run

No frozen cell ran in the network simulator before the scored run. These did run:

- Small cells outside the freeze, in the pinned simulator, while the code was
  written: 2 layers, hidden size 1,024, 8 experts with 2 per token, 96 or 3
  tokens, 400 Gbit/s. They covered steps with `T, D` equal to `1, 2` and `1, 3`,
  the three forms of `2, 2`, placed steps with `3, 2` and `2, 3`, the device
  runtime, a retained flow session and the dependency cross-check. The steps gave
  their closed forms, and the flow session and the cross-check the result of the
  plain run.
- The vLLM code of `V3` with 6 and 3 tokens per engine instead of 8 and 5, and
  its table of architectures as frozen.
- The programs of `O1` on both versions of the code with 2, 7 and 96 tokens in
  place of 1, 5 and 512. Their special configurations and the adapter streams were
  already those of the study. All files were equal.
- The whole harness with the closed form in place of the simulator. When that
  closed form was made wrong by 1 ps, every family that compares with a frozen
  time failed, and no other.

No expectation changed. The unit tests of the new code were checked with 50
deliberate faults, and each fault made a test fail.

## Beyond the frozen expectations

These are observations and carry no verdict.

- The frozen page counts 12 cells for `E4` with the engines on nodes. The frozen
  JSON, which holds the numbers, lists nine forms at two rates. All 18 are scored.
- The models that split their tokens do so beside a reducing all-to-all too: every
  tensor-parallel rank dispatches its share, and the outputs are gathered
  afterwards. The present render of the all-to-all sends all tokens of an engine
  from one rank and has no gather. For two engines with 512 tokens each at
  400 Gbit/s, the exchange of one layer therefore takes 1.85 times as long as the
  split one at width 2 and 3.25 times at width 4, in the simulator with the split
  traffic written by hand. TRAF-98 owns this.
- The compute model charges every rank with all selected experts of its tokens.
  With a tensor-parallel width above 1 the ranks of an engine share that work. On
  the shipped `h100` envelope and a model of Mixtral-8x7B's shape, a prefill of
  2,048 tokens is priced 7.12 times as long as with the rank's own share, at width
  8 with one expert per rank. Decode steps are bound by memory and do not change.
  COMP-92 owns this.

## Limits

- All engines schedule as many tokens as the simulated one. vLLM uses other
  collectives when they differ (TRAF-95).
- The collectives are rings, which is the convention of this repository. NCCL may
  choose another algorithm.
- Captured routing, a declared token count per rank, split or routed layer
  computation, observed schedules, the calibrated collective models and the
  packet-level node network are refused for a step with all-gathers (TRAF-96).
- The all-reduce after the embedding, the gather of the logits and the smaller
  computation of a split norm are not modeled (TRAF-97).
- The adapter refuses LoRA, quantized activations, prefill context parallelism and
  architectures whose code has not been read (VLLM-56).
- `V3` checks the calls, not the arithmetic. It runs vLLM's decoder layers, expert
  blocks, router, runner and exchange on a CPU for a small model (hidden size 64,
  16 experts with 4 per token, two engines of two ranks). The norms, the attention
  and the experts compute nothing, and the two operators that vLLM has for GPUs
  only are replaced: the sum over a token's experts by a plain sum, and the split
  of the tokens by vLLM's own Python version of it.
- All times are model times. Nothing here is measured on a device.

## Reproduce

```bash
export SIMLLM_HTSIM_RNIC=<build>/datacenter/htsim_rnic SIMLLM_TXT2BIN=<build>/txt2bin
python examples/declared_collective_forms_v1/run_study.py --output-root <new folder> --check
```

The interpreter needs the pinned vLLM. Without it, `--without-vllm` skips `V3` and
checks everything else. The whole study takes about 11 seconds on 32 cores.

The command gives these results at commit
`19bdcc850871698a368b776c49e55319cceaaf99`. On later code it does not finish. There
the adapter refuses `DeepseekV2ForCausalLM`, which one cell of `V1` uses, because it
does not know how vLLM's code reads the experts of that class (VLLM-57). Guard `G2`
compares the files that the freeze lists with those of the tree, so it fails there
too. At commit `656dd077d9bed810567d58c2db8c31b0f4454145`, where three of the 16 had
changed, all else was the same, the four other cells of `V1` included.

## Closure

Closes TRAF-5, TRAF-6 and TRAF-40. Registers TRAF-95, TRAF-96, TRAF-97, TRAF-98,
COMP-92 and VLLM-56.
