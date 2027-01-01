# The decode with its exchange and the overlap of two batches v1 expectations (CORE-65)

Frozen before any row of the H100 tables was read that
[the study of CORE-72](../published_decode_batch_v1/RESULTS.md) has not published, and before
the library has the new decode. `decode_rule.py` is the rule, and it is frozen as well. The
numbers live in `expectations.json`. Nothing is fitted to a published run
(`calibration_claim: false`), and no hardware is used.

## What is missing

The planner prices a decode step of DeepSeek-V3 by what one GPU computes. The messages
between the GPUs are only a floor beside it, and the longer of the two counts. But a layer
with experts cannot go on before its messages are there. So the exchange comes on top, unless
the GPU has a second batch to compute for in the meantime. The flagship has the same gap. At
32 requests on each GPU it is 27 percent faster than the published run.

CORE-72 had a rule for one setup: 72 GPUs, and no NVLink in the exchange. Here it becomes a
part of the planner, for two, four, eight and nine nodes of eight GPUs, and for every batch
from 2 to 256 requests on a GPU. The question is whether it holds there.

## The rule

Times are in microseconds. `t` is the number of tokens that go through a layer together on a
GPU: all requests in one batch, or half of them in each of two batches.

```
one batch:    prepare + core + router + dispatch + shared + experts + combine + rest
two batches:  2 x ( max(dispatch, 30 + shared + prepare) + experts
                  + max(combine, 39 + core + router) + rest )
```

`dispatch` takes every token to the GPUs of its eight experts, and `combine` brings the
results back. `prepare` is the norm and the products before the attention kernel, `core` the
attention from there on, and `shared` the shared experts. 58 layers are like this. Three
have no experts and always run with all requests, and so does the product with the vocabulary.
With two batches the first one runs its first attention alone, and the last one has nothing
of the other below its last messages. The order is that of the published code. The 30, the
39, the `router` with 24 and the `rest` with 5 are
[from the article and from DeepSeek's trace](../published_decode_batch_v1/expectations.md).

What is new is where the other times come from:

- **Exchange.** The tables have two, four and eight nodes with NVLink inside. There 1/2, 3/4
  and 7/8 of the messages go through the network card. A straight line in that share gives
  nine nodes (8/9), and machines that send everything over the network (71/72 for 72 GPUs).
  Above 256 tokens the line through the last two rows goes on.
- **Busiest GPU.** Every GPU waits for the busiest one. CORE-72 drew its load from the
  statistics of the experts. Here it is a formula. With `k` experts on each of `W` GPUs, `S = kW`
  and `z` for the mean of the largest of `W` normal numbers, its tokens over the mean are

  ```
  1 + z x sqrt( (S - 8) / (8 (S - 1)) / t + spread^2 / k )
  ```

  The first part is chance: eight experts for each token. The second says how far the use of
  an expert is from what its placement assumed. A spread of 0.031 gives the loads of CORE-72
  within 0.3 points. 0.119 gives the balancedness that the published run shows for its steps,
  0.875 in the mean. That one is the default, because a pass waits for the load of its own
  step. `combine` is read at the load over that of DeepEP's test, where the spread is 0.
- **Experts.** A GPU holds 16, 8 or 4 experts on 16, 32 or 64 GPUs, and 4 on 72, which have
  32 copies. Each width has its own rows. They form a line in the blocks of 128 tokens on the
  busiest GPU. In the mean the last block of each expert is half full.
- **Everything else** is a straight line between the two rows around it. The attention goes
  on beyond its longest context, up to twice that.

Only these four widths have an answer. One token in a batch has none, and neither have an
odd number of requests in two batches and a context beyond twice the longest row.

The rule leaves out what it left out before: the scheduler, the sampling, the last norm and
the activation of the three layers without experts. So it should rather be too fast.

## What stands in for the rows that were not read

72 of the 277 rows are public in the study of CORE-72. `decode_rule.py` puts a mechanism in
the place of the others. All of these numbers come from the 72 rows:

| part | mechanism | from |
| --- | --- | --- |
| exchange | 26.5 us and the bytes that leave the node at 46.5 GB/s, 93 percent of 400 Gbit/s | 36 rows of four and eight nodes, met within 6.1 percent |
| experts | 41.1 us and the longer of two: reading the weights, 13.1 us for each expert at 3.35 TB/s, or 8.7 us for each block | the two even rows of 64 GPUs. The third is met within 2 percent |
| attention, products | a straight line in the context and in the tokens | the rows at 16 to 256 requests |

So a GPU with 16 experts needs 251 us for them, however few tokens it has, and one with four
needs 94. And two batches read the weights twice.

## What was known before the freeze

- The study of CORE-72: its 92 rows, its result, and the eight throughputs that it read from
  a picture of the article, for 32 to 256 requests in one and in two batches. The rule is
  0.1 percent below one of these and up to 14.2 percent above the others. That comparison is
  not blind.
- **The same picture has bars for 2 to 16 requests as well. They were measured once, on the
  way to the other eight, and not written down.** No number here comes from them, but they do
  not count as blind.
- Of the H100 tables: the names of the columns, the key columns and the hashes. The planner
  has H200 tables with the experts at these widths, from another engine. No number here comes
  from them.
- The instructions of the published run (sgl-project/sglang#6017) have comments. What they
  say is not known here. Runs on other numbers of nodes may be among them.

## What the rule says with the stand-ins

Gain of the overlap in percent, with NVLink in the node and 2,048 tokens of context:

| requests on a GPU | 16 GPUs | 32 GPUs | 64 GPUs | 72 GPUs |
| ---: | ---: | ---: | ---: | ---: |
| 32 | -43.0 | -37.9 | -33.5 | -33.2 |
| 64 | -37.8 | -27.8 | -20.3 | -19.9 |
| 128 | -22.0 | -1.7 | 14.7 | 15.7 |
| 256 | -1.0 | 29.7 | 28.3 | 27.8 |

The narrower the group, the more a second batch has to bring in, because it reads more
weights once more. The passes themselves, for one batch and for two, in milliseconds:

| requests on a GPU | 16 GPUs | 32 GPUs | 64 GPUs | 72 GPUs |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 36.9, 64.9 | 32.7, 52.7 | 31.0, 46.6 | 31.1, 46.6 |
| 64 | 41.6, 66.8 | 39.5, 54.7 | 38.9, 48.8 | 39.1, 48.8 |
| 128 | 54.1, 69.3 | 56.2, 57.2 | 60.1, 52.4 | 60.7, 52.5 |
| 256 | 79.5, 80.3 | 93.6, 72.2 | 102.1, 79.6 | 103.1, 80.7 |

16 GPUs have room for about 78 requests with 2,100 tokens beside the weights, and 32 for 218.
The passes above that are there for the comparison.

Every pass has a floor. In one batch the messages at 400 Gbit/s and the weights at 3.35 TB/s
come one after the other, and two batches need the longer of the messages and twice the
weights. For 256 requests on 64 GPUs these are 48.5 and 44.7 ms. It has a ceiling as well:
two passes of one batch, each with half of the requests.

## What is scored

Guards make the study void, not failed.

| guard | |
| --- | --- |
| `G1` | the frozen files and the tables have the registered hashes |
| `G2` | every row of `decode_rule.py` is there once and positive, and the 72 public ones are the same |
| `G3` | `decode_rule.py` prints the registered predictions |
| `G4` | no exchange is faster than its bytes at 400 Gbit/s, and no evenly loaded experts are faster than their weights at 3.35 TB/s or their products at 1,979 TFLOP/s |
| `G5` | every pass of 32 to 256 requests lies between its floor and its ceiling |

**Blind rows.** In each group the stand-in is within 15 percent of the measured time for 95
percent of the rows. The planner has the same bar where it interpolates.

| | rows | |
| --- | --- | ---: |
| `B1` | exchange on two nodes, from 16 tokens on | 18 |
| `B2` | exchange with fewer than 16 tokens | 24 |
| `B3` | experts of other widths and loads | 16 |
| `B4` | attention of 16 to 256 requests at other contexts | 48 |
| `B5` | attention of 1 to 8 requests | 56 |
| `B6` | shared experts and products | 43 |

**Blind passes.** With the stand-ins the rule is within 10 percent of what it gives with all
rows: in each of the ten passes of 16 to 256 requests on 16 GPUs (`P1`) and on 32 (`P2`), and
for 64 requests with 512, 1,024, 4,096 and 8,192 tokens of context on 64 and 72 GPUs (`P3`).

**Directions**, with all rows:

| | |
| --- | --- |
| `D1` | on every width the overlap gains more with each step from 32 to 256 requests |
| `D2` | with 32 and with 64 requests it loses on every width |
| `D3` | with 128 requests it gains on 64 and on 72 GPUs and loses on 16 |
| `D4` | with 256 requests it gains at least 15 percent on 32, 64 and 72 GPUs, and at most 5 on 16 |
| `D5` | one batch of 32 requests gets faster from 16 to 32 to 64 GPUs, and one batch of 256 gets slower |
| `D6` | NVLink makes no pass of 16 to 256 requests longer, and with 256 it makes every one shorter |
| `D7` | every pass of 64 requests takes longer with each step from 512 to 8,192 tokens of context |

**Library.** The new decode of the planner

| | |
| --- | --- |
| `L1` | gives the time of `decode_rule.py` for every width, form, batch, context, spread and NVLink, within one part in a billion, and with a spread of 0.031 that of CORE-72 within 0.5 percent |
| `L2` | is the time between two tokens in `estimate_covered_decode_step`, and `scan_covered` finds the best points of `decode_rule.py` within 50 and 100 ms |
| `L3` | refuses what the rule has no answer for, and a pool of another shape, model or GPU |
| `L4` | changes nothing where it is not asked for: the study of the planner's coverages repeats to the byte |

**Published run**, not blind, on 72 GPUs without NVLink: each of the eight known throughputs
is met within 15 percent (`K1`), and each of the seven for fewer requests within 25 (`K2`): 2
to 16 in one batch and 4 to 16 in two.

**Controls that have to miss:**

| | |
| --- | --- |
| `N1` | without the exchange one batch of 256 requests is more than 50 percent faster than the published run |
| `N2` | with the experts of 64 GPUs two batches of 32 requests on 16 GPUs are more than 20 percent too fast |
| `N3` | if the longer of computing and exchange counted, as the planner has it now, 32 requests would gain from the overlap, and the published run loses 27 percent |

## What follows from it

- If the guards, `L1` to `L4` and `K1` hold, the planner has its exchange and its overlap, and
  CORE-65 is done. What is then left of the published run, 82.4 against 91.9 ms with the
  loads of CORE-72, goes to a task of its own.
- If a group of blind rows or passes misses, the rule still uses the measured rows. But then
  a mechanism is missing, and the result says which, and what it means for the widths that
  have no published run.
- If a direction misses, the statement about where the overlap pays is not made.

After the run the comments of the instructions are read. What they have about decode runs on
H100 is compared with the rule and reported, but not scored, because their settings are not
known before.

## What this does not show

No engine ran. The tables time single operations on another cluster than the published run and
with later software, and a pass is their sum along the published order. For two, four and
eight nodes no whole decode was measured here. It is DeepSeek-V3 on H100 with about 2,000
tokens of context, without multi-token prediction. It says nothing about first tokens.
