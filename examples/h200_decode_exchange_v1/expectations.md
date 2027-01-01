# The decode with its exchange on H200 v1 expectations (DEPLOY-30)

Frozen before any time in SGLang's H200 tables was read, and before the library knows the H200.
`h200_rule.py` is the rule, `expectations.json` has the numbers, and the other files that are
frozen with them are named there. Nothing is fitted to a run of an engine
(`calibration_claim: false`), and no hardware is used.

## What is missing

The planner prices a decode of DeepSeek-V3 on H100 with the messages between its GPUs. That came
with [CORE-65](../decode_exchange_overlap_v1/RESULTS.md). On H200 its decode still has no message.
NVIDIA's tables have the same operations for this GPU at the same commit. So the pass can stay as
it is, and only its rows are new.

The rows also test something. An H200 has the cores, the NVLink and the network card of an H100.
In the files of the source that describe the two systems only the memory differs, with 4.8 TB/s in
the place of 3.35 and 141 GiB in the place of 80, and the release of a library that is not used
here. So whoever knows why an operation takes its time on H100 can say what it takes on H200.

## One mechanism

A kernel waits for its weights or for its arithmetic. A decode has few tokens in each step, so
most of its products wait for their weights, and these arrive sooner on H200:

```
time on H200 = time on H100 - bytes of weights x time of a byte on H100 x (1 - 3.35 / 4.8)
```

The time of a byte comes from two products on H100, the one with the vocabulary and one of the
dense layers, with one token each. It is 86 percent of the memory's speed. Nothing else changes:

| operation | weights | what the H200 saves |
| --- | ---: | ---: |
| dispatch and combine | none | nothing |
| each routed expert, and the shared experts | 44 MB | 4.6 us |
| attention, from the queries of its heads to its output | 189 MB | 19.7 us |
| product with the vocabulary, as the table has it | 940 MB | 98.0 us |
| each cached token of a request | no weights | nothing |

- A product never takes less than its share of the time with 512 tokens. There it computes all
  the time and does not wait for weights. This holds for the vocabulary with 256 tokens.
- A cached token has 1,152 bytes, and they come faster on H200 as well. But with the 128 heads of
  this model the arithmetic takes longer than the bytes. So nothing is saved there.
- The prediction for H100 had lacked two things: experts and blocks of tokens add up, and the
  attention has a step at 256 tokens of context. Here both are in the rows of H100, and so they
  are in the prediction.

The rows of H100 have to come from the same release of SGLang. That is 0.5.6.post2 for all but the
four products, for which the H200 has 0.5.14 only. `h100_rows.json` has 152 such rows that the
planner does not use, and the other 106 are its own. For 23 of the 115 points of the attention this
release has no row on H100. These are 14 long contexts and the nine with a single token. There the
row of 0.5.9 stands in, made 5.0 to 9.8 us longer. That is the median difference between the two
releases for so many requests.

## More requests

An H200 has room for 450 to 658 requests with 2,100 tokens beside the weights, and an H100 for 78
to 286. The tables go to 256 requests. But two batches put only half of the requests through a
layer with experts at once. So they can have 512, if the three other layers and the vocabulary
have a row for 512 tokens. The four products have one. The H100 rows of the planner do not, so
nothing changes there.

## Two other engines have it

The same tables have TensorRT-LLM and vLLM on both GPUs. Their rows were read before this freeze,
to see whether the mechanism holds at all. `other_engines.py` puts the saving of the rule on them,
with the same time of a byte:

| operation | rule | TensorRT-LLM | vLLM |
| --- | ---: | ---: | ---: |
| vocabulary, up to 128 tokens | 98.0 us | 101.0 | 84.9 |
| whole attention with weights in BF16, 374 MB | 39.0 us | 35.9 and 37.5 | 44.5 and 45.3 |
| whole attention with weights in FP8, 204 MB | 21.3 us | 16.5 and 17.5 | 21.9 and 22.7 |
| large products of the dense layers in FP8, 117 MB | 12.3 us | 9.9 and 11.2 | 3.2 and 4.0 |
| one routed expert, 44 MB | 4.6 us | 4.2 | no such row |

With 1.8 times the weights an attention saves about twice the time. 841 of its 848 rows are met
within 10 percent, and all 12 rows of the experts within 5. Of the products 57 of 60 are met within
15 percent in TensorRT-LLM and 48 in vLLM. An FP8 product of vLLM takes about as long for 15 MB of
weights as for 117, with medians of 80 and 85 us. There the weights matter less than the rule says.

A cached token shows the other limit. In TensorRT-LLM's kernel it takes 0.38 ns on H100 and 0.27 on
H200 with 64 heads, which is the ratio of the memories. With 128 heads it takes 0.46 and 0.44.

## What the rule says

Milliseconds between two tokens with 2,048 tokens of context and NVLink in the node, for one batch
and for two:

| requests on a GPU | 16 GPUs | 32 GPUs | 64 GPUs | 72 GPUs |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 29.5, 55.8 | 26.3, 46.7 | 23.9, 40.7 | 24.0, 40.7 |
| 32 | 31.9, 56.8 | 29.8, 47.7 | 28.2, 41.7 | 28.3, 41.7 |
| 64 | 36.8, 58.6 | 36.9, 49.5 | 36.3, 43.7 | 36.5, 43.7 |
| 128 | 50.2, 61.3 | 54.4, 52.5 | 57.7, 47.6 | 58.2, 47.6 |
| 256 | 79.1, 74.0 | 91.5, 71.4 | 100.5, 77.9 | 101.5, 79.0 |
| 384 | 89.9 in two | 97.7 in two | 109.8 in two | 111.2 in two |
| 512 | 107.5 in two | 123.2 in two | 141.2 in two | 143.2 in two |

This is what the H200 saves of the time on H100, in percent:

| requests on a GPU | 16 GPUs | 32 GPUs | 64 GPUs | 72 GPUs |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 17.2, 17.6 | 13.3, 14.1 | 11.0, 11.9 | 11.0, 11.9 |
| 64 | 14.3, 16.9 | 9.8, 13.4 | 7.5, 11.2 | 7.5, 11.2 |
| 128 | 10.9, 16.3 | 6.9, 12.7 | 4.9, 10.4 | 4.8, 10.4 |
| 256 | 7.0, 13.7 | 4.1, 7.3 | 2.7, 3.0 | 2.7, 2.9 |

Most is saved where a GPU reads the most weights, with 16 experts on each of 16 GPUs and two
batches that both read them. With 256 requests on 64 GPUs the pass waits for messages, and a
faster memory does not help.

The size of the memory counts for more. These are the most tokens per second and GPU:

| GPUs | room for requests, H100 and H200 | every 50 ms | every 100 ms | H100 every 100 ms |
| ---: | ---: | --- | --- | ---: |
| 16 | 78, 450 | 2,392 with 112 in one batch | 4,538 with 448 in two | 1,503 |
| 32 | 218, 588 | 2,244 with 112 in one batch | 3,931 with 384 in two | 3,040 |
| 64 | 286, 658 | 2,691 with 128 in two | 3,430 with 336 in two | 3,217 |
| 72 | 286, 658 | 2,690 with 128 in two | 3,384 with 336 in two | 3,174 |

On H100 64 GPUs are the best group within 100 ms, because fewer have no room for the requests. On
H200 they have it, and fewer GPUs send fewer messages through the network. So the order turns
around.

## What is scored

Guards make the study void, not failed.

| guard | |
| --- | --- |
| `G1` | the frozen files and the tables have the registered hashes |
| `G2` | every row of the rule is there once and positive |
| `G3` | `h200_rule.py` prints the registered predictions |
| `G4` | no exchange is faster than its bytes at 400 Gbit/s, no evenly loaded experts, attention or product faster than their weights at 4.8 TB/s, and no experts or product faster than their arithmetic at 1,979 TFLOP/s in FP8 and 989 in BF16 |
| `G5` | every pass of 32 to 256 requests lies between its floor and two passes of one batch with half of them |

**Mechanism.** What the H200 saves, against the rows of H100 in the same release:

| | | rule | has to be in |
| --- | --- | ---: | ---: |
| `M1` | an attention, median of 92 rows | 19.7 us | 14.8 to 24.6 |
| `M2` | each routed expert, median of 19 rows | 4.60 us | 3.45 to 5.75 |
| `M3` | the vocabulary up to 128 tokens, median | 98.0 us | 83.3 to 112.7 |
| `M4` | time of an exchange over that on H100, median of 78 | 1.00 | 0.95 to 1.05 |
| `M5` | what 1 to 64 requests need for their context, from 256 tokens to the longest that H100 has in this release, over that on H100 | 1.00 | 0.85 to 1.05 |

If the memory decided everything, `M4` and `M5` would be 0.70. If it decided nothing, `M1` to `M3`
would be zero.

**Blind rows.** The share of the rows that the rule meets:

| | rows | | within | share |
| --- | --- | ---: | ---: | ---: |
| `R1` | dispatch and combine | 78 | 15 % | 95 % |
| `R2` | routed experts | 19 | 10 % | 95 % |
| `R3` | attention | 115 | 10 % | 95 % |
| `R4` | shared experts and products | 69 | 15 % | 90 % |

Products jump between neighbouring numbers of tokens, in every engine, so their bar is lower.

**Blind passes.** With the predicted rows each pass is within 5 percent of what the measured rows
give: the 40 of 16 to 256 requests (`P1`), 32 of 64 requests with 512 to 8,192 tokens of context
(`P2`), and the eight of 384 and 512 requests (`P3`).

**Directions**, with the measured rows of both GPUs:

| | |
| --- | --- |
| `D1` | each of the 40 passes is shorter than on H100, and none saves more than 25 percent |
| `D2` | on 16 GPUs each of them saves more than on 64 |
| `D3` | with 256 requests it saves less than with 16 |
| `D4` | with 128 requests the overlap gains more than on H100 on every width, and on 32 GPUs it gains where it loses on H100 |
| `D5` | within 100 ms 16 GPUs give the most tokens for each of them, then 32, then 64, then 72 |
| `D6` | and 16 H200 give at least 2.5 times the 1,503 of 16 H100 |
| `D7` | for 16 to 256 requests with 2,049 tokens of context in one batch on 16, 32 and 64 GPUs the pass is longer than in the planner's older coverage, which has no message |

**Library.** The decode of the planner

| | |
| --- | --- |
| `L1` | gives the time of `h200_rule.py` for every width, form, batch, context, spread and NVLink, within one part in a billion |
| `L2` | is the time between two tokens in `estimate_covered_decode_step`, and `scan_covered` finds the best points of `h200_rule.py` within 50 and 100 ms |
| `L3` | refuses what the rule has no answer for, and a pool of the other GPU |
| `L4` | changes nothing that was there: the study of the decode on H100 repeats to the byte, and with it that of the planner's coverages |

**Controls that have to miss.** If nothing got faster, more than half of the 40 passes would be more
than 5 percent too long (`N1`). If everything got faster with the memory, each of them would be
more than 10 percent too short (`N2`).

## What was known before the freeze

- All rows of H100 in `h100_rows.json` and in the planner, and the results of CORE-65.
- The rows of TensorRT-LLM and vLLM on both GPUs in the twelve files of `tables.json`. The planner
  has TensorRT-LLM on H200 as well, in its older coverage. That coverage answers each of the 15
  points of `D7` with 2,049 tokens of context, and the predicted passes are 9 to 56 percent longer.
- Of SGLang's H200 tables: the names of the columns, the key columns, the number of rows and the
  hashes. Every key of the rule has one row. No column with a time was read.
- One row of H100 is odd. The vocabulary takes 390 us with 8 tokens and 330 with 4 or with 16. The
  rule carries that over, and the row will probably miss.

## What follows from it

- If the guards and `L1` to `L4` hold, the planner has its decode on H200 from measured rows, and
  DEPLOY-30 is done. None of the predictions is in its answers.
- If a part of the mechanism misses, the result says which operation waits for something else than
  the rule thinks, and what that means for a GPU without tables.
- If `D5` or `D6` misses, the statement about the best number of GPUs is not made.

## What this does not show

No engine ran. The tables time single operations, and no whole decode on H200 is compared. The
kernels that the tables lack, such as the choice of the experts, keep the times that they have in
DeepSeek's trace. It is DeepSeek-V3 with about 2,000 tokens of context and without multi-token
prediction, and it says nothing about first tokens.
