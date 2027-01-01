# The decode with its exchange v1 results (CORE-65)

## Verdict

**FAIL (first scored run, `calibration_claim: false`).** The planner has its exchange and its
overlap: all guards, the library and the published run hold, which is what the frozen page asks
for before CORE-65 is done. What failed are blind predictions. Most single times were not
predicted as well as registered, and two of 36 whole passes missed their limit.

The run scored commit `6cfb3bef84ad7fe6e720f695159b5b78a405ad97` against the rule and the
expectations frozen in `7fc2363adcafd07051ad40b4dbe496b73735057e` (`decode_rule.py` LF SHA-256
`ec38b45b4b0de823a0e13ec9ba1668976a1a29ae256a2dab42adb4dad1a26f8e`, `expectations.json`
`84bf5f0f3ceae893a55c10e4ecc9c5bd2833c8c843e9c8a2fb84d7439868b26f`, `expectations.md`
`c5923834fe0b5f8542f10ff83494f657252856a03d480f8e3f5790baae04cb93`). `results.json` has the
SHA-256 `b4ee7f392a48d00c1c0caf6f667717d1306ce05d6e15554f75d6f32bac719f54`.

| | what | held | |
| --- | --- | ---: | --- |
| `G1` to `G5` | fatal guards | 5 of 5 | passed |
| `L1` to `L4` | the library gives the frozen rule, the planner uses it, nothing else changes | 4 of 4 | passed |
| `K1` | eight throughputs of the published run that were known before, within 15 percent | 8 of 8 | passed |
| `K2` | three more for 2 and 8 requests, within 25 percent | 3 of 3 | passed |
| `D1` to `D7` | where the overlap pays, and what width, NVLink and context do | 7 of 7 | passed |
| `N1` to `N3` | wrong readings that have to miss | 3 of 3 | passed |
| `P1`, `P2` | blind passes on 16 and 32 GPUs, within 10 percent | 20 of 20 | passed |
| `P3` | blind passes with other contexts on 64 and 72 GPUs, within 10 percent | 14 of 16 | failed |
| `B1` to `B6` | blind single times, 95 percent of each group within 15 percent | 167 of 205 | 1 of 6 groups passed |

What the study means:

- **The planner can price a decode of DeepSeek-V3 on H100 with the messages between its GPUs,**
  on two, four, eight and nine nodes. Every time in it comes from a public measurement, and none
  was fitted to a whole run.
- **Two overlapping batches need enough requests and enough GPUs.** With 256 requests on each GPU
  they give 24 to 28 percent more tokens on 32 to 72 GPUs, and nothing on 16. With 128 they give
  15 percent more on 64, and 2.5 percent less on 32. With 64 or fewer they lose on every width.
- **The published run is met between 1 percent below and 14 percent above,** over its eleven
  batches. The rule is too fast for most of them, and CORE-73 is for what is missing.

## The answers

Milliseconds between two tokens with 2,048 tokens of context and NVLink inside a node, for one
batch and for two that overlap:

| requests on each GPU | 16 GPUs | | 32 GPUs | | 64 GPUs | | 72 GPUs | |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| | one | two | one | two | one | two | one | two |
| 16 | 35.4 | 67.0 | 30.0 | 53.6 | 26.6 | 45.5 | 26.6 | 45.5 |
| 32 | 37.9 | 68.1 | 33.7 | 54.7 | 31.0 | 46.6 | 31.1 | 46.6 |
| 64 | 42.6 | 70.1 | 40.6 | 56.7 | 38.9 | 48.8 | 39.1 | 48.8 |
| 128 | 55.9 | 72.5 | 57.9 | 59.5 | 60.1 | 52.4 | 60.7 | 52.5 |
| 256 | 83.9 | 84.0 | 94.2 | 75.7 | 102.1 | 79.6 | 103.1 | 80.7 |

The second batch reads the weights of the experts again. That costs most on 16 GPUs, where each
has 16 experts. On 64 a GPU has 4, and most messages leave the node, so there is more to hide.
With 2,100 tokens for each request 16 GPUs have room for 78 requests beside the weights, and 32
for 218. What the table has above that is there for the comparison.

The most tokens per second and GPU within a limit, for the requests that fit into the memory:

| GPUs | a token every 50 ms | every 100 ms |
| ---: | --- | --- |
| 16 | 1,503 with 64 requests in one batch | the same |
| 32 | 1,951 with 96 requests in one batch | 3,040 with 208 requests in two |
| 64 | 1,930 with 96 requests in one batch | 3,217 with 256 requests in two |
| 72 | 1,787 with 80 requests in one batch | 3,174 with 256 requests in two |

## What the predicted rows lacked

Before the run 72 of the 277 rows were public, and the other 205 were predicted from them. The
library has all 277 as they were measured, so none of these errors is in its answers. They show
what such a prediction lacks for a width, a load or a context that has no row. This part and the
next were worked out after the run by `after_the_run.py`.

| | | within 15 percent | errors in percent | what is missing |
| --- | --- | ---: | ---: | --- |
| `B1` | exchange of two nodes, from 16 tokens | 15 of 18 | -1.3 to +20.8 | the dispatch starts sooner |
| `B2` | exchange below 16 tokens | 20 of 24 | -3.1 to +33.2 | the same |
| `B3` | experts of other widths and loads | 12 of 16 | -18.9 to +23.3 | an expert and its blocks add up |
| `B4` | attention, 16 to 256 requests | 46 of 48 | -11.8 to +53.7 | passed |
| `B5` | attention, 1 to 8 requests | 45 of 56 | -8.6 to +90.9 | a step at 256 tokens of context |
| `B6` | shared experts and products | 29 of 43 | -34.1 to +16.3 | counts that are no power of two |

- **Experts.** The prediction took the longer of two times, one for each expert and one for each
  block of 128 tokens. In the table they add up: 24.4 us, 9.3 us for each expert and 6.9 us for
  each block meet all 19 rows between -8.3 and +5.5 percent. The longer of both misses at least
  one row by 14 percent or more, whatever its three numbers are. This is nearly the whole error
  of the passes on 16 and 32 GPUs, which came out 0.6 to 5.2 percent too short.
- **Attention.** From 256 tokens of context on, each request needs 0.46 ns for a token. That is
  its 1,152 bytes at 75 percent of the memory's speed. But from 128 to 256 tokens there is a step
  of 5 to 32 us, and the table does not say why. Most public rows had 1 and 2,048 tokens. The line
  between them had the step in it and was too steep. That is the whole error of `P3`: with 8,192
  tokens two batches came out 11.5 percent too long.
- **Exchange of two nodes.** The dispatch takes 20 us before its first token counts, and 25 to 27
  on four and eight nodes. The combine has no such difference.
- **Products.** With 80, 96, 160 or 192 tokens they take up to half as long again as the line
  between the powers of two says. In FP8, 160 tokens even take longer than 256. With one or two
  tokens the shared experts and some products are off as well.

## Where the library goes on without a row

There are two such places, and the last row of each line can test them:

- Nine nodes follow from four and eight by the share of the messages that leaves a node. In the
  same way eight nodes follow from two and four between -2.5 and +10.1 percent, 3.1 in the root
  mean square. Nine are only a ninth of that step away.
- It answers up to twice the longest context that was measured for so many requests. The longest
  row follows from the two before it between -0.5 and +3.1 percent.

It refuses other widths, more than 256 requests and longer contexts.

## The published run

SGLang's run on 72 H100, in tokens per second and node. It kept the messages inside a node on the
network too, so `nvlink` is off here:

| requests on each GPU | one batch, run | rule | | two batches, run | rule | |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 640 | 683 | +6.7 % | 390 | no answer | |
| 8 | 2,410 | 2,614 | +8.5 % | 1,440 | 1,425 | -1.0 % |
| 32 | 7,520 | 8,020 | +6.7 % | 5,500 | 5,495 | -0.1 % |
| 64 | 11,150 | 12,732 | +14.2 % | 10,350 | 10,491 | +1.4 % |
| 128 | 15,030 | 16,031 | +6.7 % | 17,230 | 19,517 | +13.3 % |
| 256 | 17,790 | 18,825 | +5.8 % | 22,320 | 23,527 | +5.4 % |

This comparison is not blind. Whoever made the rule knew the eight lower numbers. And one number
of the run is in the rule: how unevenly each step uses the experts, which the article shows.

The decode of the flagship has no exchange. It gives 9,545 for 32 requests, 27 percent more than
the run. This one gives 7 percent more.

## What others measured

The frozen page promised to read the comments on the
[instructions of the run](https://github.com/sgl-project/sglang/issues/6017) after the scored run.
No score depends on them. None of the 564 has the time of a pass on H100 with a known batch. Four
come near, and `comments.json` has their numbers:

- **The overlap lost on two nodes there too.** On 16 H20 with up to 128 requests each, two batches
  gave 31 and 38 percent fewer tokens than one. For 16 H100 the rule has 23 percent fewer. The H20
  computes more slowly, and the prefill is in these numbers, so only the direction compares.
- **Two runs on more nodes were much slower than the rule.** One had nine DGX nodes, most likely
  with H100, and 114 requests for each GPU. After the first token of its last request it took
  155 ms for each token that was left. The rule has 56 ms in one batch and 52 in two. In the
  other, three GPUs of type H800 on four nodes log a token every 131 ms with about 90 requests.
  The rule has 48 ms in one batch and 58 in two.
- Something else slowed both of them. The first took 2,084 s for prompts that took 148 s with 5
  tokens each in the place of 256, and its author asks what is missing. In the second 133 more
  requests wait for their cache on each GPU, and its author calls that transfer too slow. So they
  do not test the rule, and they do not support it.
- From four to six nodes somebody lost about 25 percent of the throughput, without naming the
  batch. In the rule 256 requests in one batch lose 8 percent from four to eight nodes.

## Not as registered

- The frozen page counts seven throughputs for fewer than 32 requests. The picture has four, for 2
  and for 8 requests, and for one request in each of two batches the rule has no answer. This was
  seen when the bars were measured, before any unread row was read. So `K2` has three.
- After the run `--rows` of `run_study.py` got a default, because the rows now lie in this
  repository. Nothing else in it changed.

## What follows

- CORE-65 is done. The frozen page asks for the guards, `L1` to `L4` and `K1`, and they hold.
- CORE-73 has the rest of the published run. With 256 requests in two batches the rule has 87.0 ms
  between two tokens, and the run 91.8.
- DEPLOY-30 has the same decode on H200. The commit of these tables has the exchange and the other
  operations for that GPU as well.

## Using it

```python
from simllm.calibration import load_h100_decode_rows
from simllm.deploy import DecodeWithExchange, estimate_covered_decode_step

decode = DecodeWithExchange(load_h100_decode_rows(), model.inventory_sha256, two_batches=True)
step = estimate_covered_decode_step(candidate, 256, inputs, decode)
```

`scan_covered` takes it in the same place. Without it the planner answers as before.

## Running it

```
python run_study.py --output-root NEW_FOLDER --check
python after_the_run.py
```

The first command repeats the scored run and compares. It needs this repository with its history
and a clean tree, and it takes about a minute. `read_rows.py` made `rows.json` from five of
NVIDIA's tables, whose commit and hashes are in that file. It needs pyarrow.

The freeze was pushed on 2027-01-01 at 13:51 UTC, and the library with its scorer at 14:01. The
rows were read after that.

## What this does not show

No engine ran, and no GPU was used. The tables time single operations on another cluster than the
published run and with later software, and a pass is their sum in the published order. No whole
decode was measured on two, four or eight nodes of H100. The result holds for DeepSeek-V3 with
about 2,000 tokens of context and without multi-token prediction. It says nothing about first
tokens.
