# The published decode runs at their own batch v1 expectations (CORE-72)

Frozen before any time in the H100 tables was read, and before the program that reads them
exists. `rule.py` is the rule itself, and it is frozen as well. The numbers live in
`expectations.json`. This page says where they come from, what was already known, and what
would refute the rule. No number here is fitted to a published result
(`calibration_claim: false`).

## What is missing

The flagship predicts 9,545 tokens per second and node for a decode run that SGLang published
with 22,282. But it has 32 requests on each GPU, and the published run
[had 256](../../docs/papers/deepseek-decode-batch-unit.md). CORE-72 asks for both published
runs at their own batch, with service that was measured at these shapes or derived from
tables by a rule that is fixed beforehand. This page fixes the rule. No hardware is used.

## What was published

[The article](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/) has DeepSeek-V3 on nine
nodes of eight H100 GPUs, with every GPU serving its own requests and the experts spread over
all 72.

| run | on each GPU | tokens per second and node | one pass |
| --- | --- | ---: | ---: |
| standard | 256 requests, 2,000 tokens of context | 22,282 | 91.9 ms |
| the same, second run | | 22,310 | 91.8 ms |
| the same without overlap | | the overlap gains 25.5 percent, so 17,777 | 115.2 ms |
| simulated MTP | 128 requests, 4,000 tokens of context | 17,373 | 100.2 ms |
| the same, second run | | 17,552 | 99.2 ms |
| the same without overlap | | 12,929 | 134.6 ms |

"Overlap" means that a GPU splits its requests into two batches and computes for one of them
while the messages of the other one fly. The article also says that this loses 27 percent
with 32 tokens on each GPU, and that it begins to pay between 64 and 128.

**The simulated MTP is not a run with 128 requests of 4,000 tokens.** The engine had no
multi-token prediction. It ran 256 requests with 2,000 tokens, and dummy kernels made the
attention as slow as in DeepSeek's profile. The throughput counts these as 128 requests with
1.7 tokens each, because 70 percent of the second tokens are assumed to be right. That is how
the last column comes from the third. DeepSeek's own profile confirms the 1.7: its 18,598
tokens per second and node are 93.6 ms a pass with it, and its trace has 95.9 ms. With one
token for each request it would be 55 ms.

## What the tables have

NVIDIA's AIConfigurator has public tables of operations that were timed on an H100. They are
pinned in `expectations.json` by commit, size and hash. Until this freeze only the names of
their columns, their key columns, their sizes and their hashes were read. `selection` there
says how a row is found: FlashAttention 3, 128 heads and FP8 weights for the attention, FP8
weights for the experts.

| part | rows | what was timed |
| --- | --- | --- |
| exchange | 256 experts on 4 and 8 nodes, 16 to 256 tokens on each GPU | DeepEP's own test with random tokens: on one GPU, the kernel that sends and then waits for the last message |
| experts | 64 GPUs, so four experts on each, 8,192 and 4,096 tokens in all | the three kernels of the routed experts |
| attention | 16 to 256 requests, one and 512 to 2,048 tokens of context | the attention module without its first product |
| shared experts | 16 to 256 tokens | the whole network |
| matrix | the products that the other rows lack | one product with the conversion of its input |

They have no row for 72 GPUs, none for experts with redundant copies, and none for 256
requests with 2,048 tokens of context. The attention comes from SGLang 0.5.9, the oldest
release that has 128 requests with 2,048 tokens, and everything else from 0.5.6.post2. Both
are more than half a year younger than the published run.

## The rule

All times are in microseconds. `t` is the number of tokens that go through a layer together:
128 with overlap and 256 without, for 256 requests on a GPU.

### One layer

The stages run in this order, as in the published code. With two batches the GPU computes
something else while the messages of an exchange fly:

| stage | what it is | what runs below its messages |
| --- | --- | --- |
| `dispatch` | every token goes to the GPUs of its eight experts | the `shared` experts of the same batch, then `prepare` of the other one: the norm and the products before its attention |
| `experts` | the routed experts | |
| `combine` | the results come back | `core` of the other batch, from the attention kernel to the output product, and its `router`, the choice of the experts |
| `rest` | the last sum | |

```
two batches:  2 x ( max(dispatch, 30 + shared + prepare) + experts
                  + max(combine, 39 + core + router) + rest )
one batch:    prepare + core + router + dispatch + shared + experts + combine + rest
```

A pass is 58 such layers, the first three layers without experts, which always run with all
tokens, and the product with the vocabulary. With two batches the first one runs its first
attention alone, and the second one has nothing of the other below its last messages. A
stage-by-stage replay of the published order gives the same time as this formula.

The 30 and 39 are the kernels of an exchange that does not have to wait. 30 is the article's
"0.06ms occupying SMs" for the two dispatches of a layer. 39, the `router` with 24 and the
`rest` with 5 are medians over 114 batches in DeepSeek's published decode trace, with the gaps
between the kernels.

### The exchange on nine nodes

Only the messages that leave the node go through the network card. With NVLink inside the
node, as in the tables, these are 3/4 of them on four nodes and 7/8 on eight. In the published
run they were 71 of 72. DeepEP used NVLink for this exchange only from 2025-05-23 on, and its
README of 2025-04-27 says "pure RDMA". A straight line in that share gives

```
time for the run = time on 8 nodes + 8/9 x (time on 8 nodes - time on 4 nodes)
```

Between two rows the time is a straight line in the tokens, and above 256 tokens it goes on
along the line through 160 and 256.

### The busiest GPU

Every GPU waits for the last message of an exchange, and that one comes from the busiest GPU.
It receives more tokens, computes more and returns more. `loads.py` works out how much more:
from the expert statistics that SGLang published with the runs, and with the placement code of
the published branch on the day before the article. DeepEP's test has random tokens, so its
combine waits for a busiest GPU as well, and only the difference counts there.

| tokens together | busiest over mean | the same in DeepEP's test | blocks of 128 tokens on the busiest |
| ---: | ---: | ---: | ---: |
| 16 | 1.210 | 1.204 | 4.00 |
| 32 | 1.152 | 1.145 | 4.36 |
| 64 | 1.111 | 1.102 | 6.33 |
| 128 | 1.082 | 1.072 | 10.69 |
| 256 | 1.063 | 1.051 | 19.02 |

`dispatch` is read at `t` times the first number, `combine` at `t` times the first over the
second. The experts' kernel works in blocks of 128 tokens for each expert, so `experts` is a
straight line in the blocks: through 4 (4,096 tokens, evenly spread), 8 (8,192 tokens, evenly
spread) and 20.23 (8,192 tokens, `power_law_0.6`, the mean of five random draws, for which
the blocks are known within 0.9).

### Attention and the other products

The rows of the attention lack its first product, so that is added. 0.43 of an attention
without context comes before the attention kernel, as in the trace. For 256 requests the
attention is the line through 512 and 1,024 tokens of context, at 2,048. In the simulated MTP
`core` is the one of DeepSeek's trace: 327 for 128 tokens and 583 for 256. Where a product has
another width than its row, the time is scaled with the width.

### What is left out

The scheduler between two passes, the sampling, the last norm and the activation of the three
dense layers. All of them make the real pass longer. The kernels of the tables are newer than
those of the run, and probably faster. So the prediction should rather be too fast.

## Where the answer was public before

`rule.py --checks` has the two new pieces of the rule on numbers that were public already.

| | rule | measured |
| --- | ---: | ---: |
| one layer of DeepSeek's trace, for one of its two batches, from its kernels and the exchange times of DeepEP's README | 715 | 711 |
| H800, eight nodes without NVLink from four and eight with it: dispatch | 188.8 | 186 |
| the same, combine | 349.9 | 353 |
| H20, the same from the pull request that brought NVLink: dispatch | 192.6 | 203 |
| the same, combine | 351.3 | 351 |

The line for 256 requests was tried on the H200 tables of this repository, which do have the
row: 502 in place of 508.

## What was known before the freeze

- All published numbers above, and the article's sentences about parts: the experts are 25
  percent slower than DeepSeek's, the combine takes twice as long, the dispatch 0.17 ms a
  layer. Its pictures with the times of the parts were not opened. They are for a comparison
  after the run.
- What the rule says with public numbers of other machines in place of the H100 rows
  (`before_the_run.py`: DeepEP's README, DeepSeek's trace, the H200 tables):

  | run | rule | published | difference |
  | --- | ---: | ---: | ---: |
  | standard | 23,059 | 22,282 | +3.5 % |
  | standard, without overlap | 17,285 | 17,777 | -2.8 % |
  | simulated MTP | 18,718 | 17,373 | +7.7 % |
  | simulated MTP, without overlap | 13,309 | 12,929 | +2.9 % |
  | gain of the overlap | 33.4 % and 40.6 % | 25.5 % and 35.8 % | |

  So the rule was made by someone who knew the answer, and with these numbers it is already
  within 10 percent. **What is still blind is whether the H100 tables lead to the same place.**
- Estimates by hand on the way here: 81 to 93 ms for the standard pass and 95 ms for the
  simulated MTP. The first loads came from the last version of the published branch, which
  places the experts in another way, and gave 1.18 for the busiest GPU. The version of the day
  before the article gives 1.08. That was corrected before any H100 time was read, and it was
  not chosen by its result.
- The sums of the H200 tables for 64 GPUs without any exchange: 76.3 ms with 256 requests.
- Of the H100 tables: which rows exist.

## What is scored

Guards make the study void, not failed.

| guard | |
| --- | --- |
| `G1` | the frozen files and the tables have the registered hashes |
| `G2` | every row that the rule asks for exists once and is a positive number |
| `G3` | a second calculation, written apart from `rule.py`, gives the same predictions |
| `G4` | `loads.py`, `rule.py --checks` and `before_the_run.py` give what is registered |

| | passes if |
| --- | --- |
| `P1` | the standard decode is within 10 percent of 22,282 tokens per second and node |
| `P2` | the simulated MTP is within 10 percent of 17,373 |
| `S1` | the overlap gains 25.5 percent with 256 tokens, within 10 points |
| `S2` | it gains 35.8 percent in the simulated MTP, within 10 points |
| `S3` | it gains more in the simulated MTP than in the standard decode |
| `S4` | it loses 27 percent with 32 tokens, within 10 points |
| `S5` | it gains at most 5 percent with 64 tokens, and something with 128 |

`P1` and `P2` decide about the rule. The others say whether it gets there for the right
reason. Ten percent is twice the bar of the flagship, because the tables come from another
cluster and from later software. Two public measurements of the same dispatch already differ
by 9 percent (186 and 203).

Two other readings of the published numbers have to miss by more than 30 percent: 256
requests on a node (`N1`), with the better of the two forms, and one token for each request in
the simulated MTP (`N2`).

Published with the result, whatever it is: both runs with every GPU equally busy, with NVLink
inside the node, with the exchange of DeepEP's README, with the exchange rows that carry the
label 288 experts, and with attention and experts of SGLang 0.5.10. The rows with 288 experts
do not count because the published script cannot make them: it refuses a number of experts
that the GPUs do not divide.

## What follows from it

- If `P1` passes, the 57 percent of CORE-65 came from a comparison at another batch. Then
  CORE-65 has found its gap, and it is proposed to close it. The capture of CORE-66 has 32
  requests on each GPU. It is proposed to register it again with 256, as a check of this rule
  and no longer as P0.
- If `P1` fails, both stay open, and the gap to explain is the one at 256 requests.
- Either way a capture with 32 requests cannot be compared with the published run.

The decision about the two tasks is the maintainer's. The bar of 5 percent for the flagship's
own curves is not touched.

## What this does not show

No engine ran. The tables time operations one by one, on another cluster than the published
one, and a pass here is their sum along the published order. The result holds for DeepSeek-V3
on 72 H100 GPUs with about 2,000 tokens of context. It says nothing about first tokens, about
other widths, or about the time of one request among many.
