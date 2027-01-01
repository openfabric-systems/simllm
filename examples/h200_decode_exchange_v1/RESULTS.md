# The decode with its exchange on H200 v1 results (DEPLOY-30)

## Verdict

**FAIL (first scored run, `calibration_claim: false`).** The planner has its decode on H200: all
guards and the library hold, which is what the frozen page asks for before DEPLOY-30 is done. All
80 whole passes were predicted within 2.4 percent. What failed are single operations. An
attention saves less than the rule said, and two of the four groups of rows missed their share.

**Two of the passed tests say nothing.** The source has the same exchange for H100 and H200, to
the last digit. So `M4` and `R1` compared a table with itself. See
[below](#the-exchange-is-the-one-of-h100).

The run scored commit `5ef3369fe298ccae6e563a718279671f49ad01a5` against the rule and the
expectations frozen in `4dbc962fd1aad0d4e4a3112a99cf055b7d67afae` (`h200_rule.py` LF SHA-256
`a110d687245e5372eb4a8b6f02065c724795f213c98e2652daf5658ca624dd38`, `expectations.json`
`d4fd768fd065b1df44953fe5ad42eddd1355d18de0cfe2c8eff0fa8a53a6c40a`, `expectations.md`
`32fe4c20dad80ebad1e295b39d8f2365443bed427eef04117caa1396f952f248`). `results.json` has the
SHA-256 `1a85ff3ce2c8566690499a24a72b6c0d73bc6735886e19d9fbb16fa9bc9039f9`.

| | what | held | |
| --- | --- | ---: | --- |
| `G1` to `G5` | fatal guards | 5 of 5 | passed |
| `L1` to `L4` | the library gives the frozen rule, the planner uses it, nothing else changes | 4 of 4 | passed |
| `P1` to `P3` | blind passes, within 5 percent | 80 of 80 | passed |
| `D1` to `D7` | where the H200 is faster, by how much, and which group is best | 7 of 7 | passed |
| `N1`, `N2` | wrong readings that have to miss | 2 of 2 | passed |
| `M1` to `M5` | what single operations save | 4 of 5 | failed |
| `R1` to `R4` | blind single times, 90 or 95 percent of each group within 10 or 15 | 256 of 281 | 2 of 4 groups passed |

What the study means:

- **The planner can price a decode of DeepSeek-V3 on H200 with the messages between its GPUs,** on
  two, four, eight and nine nodes. 203 of its 281 times were measured on H200. The 78 of the
  exchange are the same as on H100, and each answer says so beside its source.
- **For a token every 100 ms 16 H200 are the best group,** with 4,626 tokens per second and GPU, and
  more GPUs give less. On H100 64 are the best with 3,217, because 16 have no room for the
  requests. For a token every 50 ms 64 H200 lead with 2,890.
- **The faster memory shortens the reading of weights, and little else.** This one mechanism, with
  one number from H100, gave the whole passes on H200 before their rows were read.

## The answers

Milliseconds between two tokens with 2,048 tokens of context and NVLink inside a node, for one
batch and for two that overlap:

| requests on each GPU | 16 GPUs | | 32 GPUs | | 64 GPUs | | 72 GPUs | |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| | one | two | one | two | one | two | one | two |
| 16 | 30.0 | 56.7 | 26.6 | 47.3 | 24.1 | 41.1 | 24.2 | 41.1 |
| 32 | 32.2 | 57.7 | 30.0 | 48.2 | 28.3 | 42.1 | 28.4 | 42.1 |
| 64 | 36.5 | 59.2 | 36.5 | 49.8 | 36.0 | 43.9 | 36.2 | 43.9 |
| 128 | 49.6 | 60.7 | 54.0 | 51.6 | 57.0 | 47.0 | 57.5 | 47.1 |
| 256 | 78.2 | 72.5 | 91.6 | 71.8 | 98.8 | 77.8 | 99.8 | 78.9 |
| 384 | | 88.3 | | 99.0 | | 109.0 | | 110.5 |
| 512 | | 105.4 | | 125.4 | | 139.9 | | 141.8 |

The H200 saves 3.1 to 17.0 percent of the time that these passes take with the operations of H100 in
the same releases. It saves most on 16 GPUs, where each reads 16 experts in every layer. With 256
requests on 64 GPUs the messages decide, and it saves 3 to 4 percent.

The most tokens per second and GPU within a limit, for the requests that fit into the memory with
2,100 tokens each:

| GPUs | room for | a token every 50 ms | every 100 ms | H100 every 100 ms |
| ---: | ---: | --- | --- | ---: |
| 16 | 450 | 2,581 with 128 requests in one batch | 4,626 with 448 requests in two | 1,503 |
| 32 | 588 | 2,266 with 112 requests in one batch | 3,880 with 384 requests in two | 3,040 |
| 64 | 658 | 2,890 with 144 requests in two | 3,448 with 336 requests in two | 3,217 |
| 72 | 658 | 2,717 with 128 requests in two | 3,402 with 336 requests in two | 3,174 |

The memory counts twice. It is faster, and it has room for many more requests. On 16 GPUs the
second matters most: 16 H200 give 3.1 times the tokens of 16 H100. The best group of H200 gives 44
percent more for each GPU than the best group of H100. The H100 column has the answers of the
planner, whose attention and products come from other releases.

## The exchange is the one of H100

After the run the 78 rows of the exchange turned out to be equal on both GPUs. The tables that they
come from have 95 rows, and these differ in nothing but the name of the GPU. So it is one
measurement under two names, and the source does not say on which GPU it was made. The hashes of
the two files had looked like two measurements before the freeze.

The rule expects the same, because these messages wait for the network card. But the study did not
test it. Something else can. A later release, 0.5.12, was measured on one node of each GPU, and
`one_node.json` has its times. No message takes the network card there. With the experts and the
tokens of DeepSeek-V3 an exchange on H200 takes 0.83 to 1.01 of the time on H100, and 0.93 in the
median of 22 cases. So it does get a little faster, and the rule is not exact. The memory alone
would give 0.70.

If every exchange on several nodes were faster by as much, the passes would be up to 5.7 percent
shorter. 16 GPUs would still give the most tokens within 100 ms, and then 32, 64 and 72.

## What the rule missed

This part and the numbers of the last one were worked out after the run by `after_the_run.py`.

| | | held | found |
| --- | --- | --- | --- |
| `M1` | an attention saves 19.7 us | failed | 13.5 |
| `M2` | each routed expert saves 4.6 us | passed | 4.5 |
| `M3` | the vocabulary saves 98.0 us | passed | 99.3 |
| `M4` | an exchange saves nothing | no test | the same table |
| `M5` | the context takes as long as on H100 | passed | 0.865 of it, and 0.85 was the limit |
| `R1` | exchange, within 15 percent | no test | 78 of 78 |
| `R2` | experts, within 10 percent | passed | 19 of 19 |
| `R3` | attention, within 10 percent | failed | 97 of 115 |
| `R4` | shared experts and products, within 15 percent | failed | 62 of 69, and 63 were needed |

- **An attention of few requests saves less.** With 16 requests or more it saves 20.3 us in the
  median of 40 rows, close to the rule. With 1 to 8 requests and up to 128 tokens of context it
  saves only 5 to 13, and 52 of the 92 rows have so few requests. All 18 misses of `R3` are rows
  with 1, 2 or 4 requests. The tables do not say what the GPU waits for then. It is not the memory.
- **A token of context gets a little cheaper.** It takes 0.447 ns on H100 and 0.415 on H200. The
  rule had no change, and the memory alone would give 0.312. This is why 256 requests on 16 GPUs
  came out 2.1 percent too long in two batches, the largest error of `P1`.
- **Products jump at other numbers of tokens** than on H100, for instance with 96 and 128. One of
  the seven misses was expected: the vocabulary with 8 tokens, whose row on H100 is odd.
- **One row is plainly wrong.** An attention of 4 requests with 4 tokens of context takes 333 us,
  and 108 with 1 or with 8 tokens. It stays as the source has it. It counts only for contexts of 2
  to 7 tokens.

The time that a pass saves is a harder test than the pass itself. The rule has 1.04 times the
measured saving in the median of the 40 passes, and 33 are within 10 percent. The worst has 2.8 ms
in the place of 4.4, with 256 requests in one batch on 72 GPUs.

## Not as registered

- **The second control.** `expectations.json` divides every row of H100 by the ratio of the
  memories. Its limit had been worked out with the whole pass divided by it. With the rows alone the
  prediction itself would have missed the limit of 10 percent, with 8.8. This was seen before any
  row of H200 was read, and the scorer takes the whole pass. The measured rows give 15.9 percent
  that way, and 10.0 with the rows alone.
- **After the run** `--rows` of `run_study.py` got a default, because the rows now lie in this
  repository. The library got the same default, and it names the shared exchange in the source of
  each answer on H200 and beside the rows of both GPUs. Nothing else in them changed.

## What follows

- DEPLOY-30 is done. The frozen page asks for the guards and for `L1` to `L4`, and they hold.
- DEPLOY-31 has the same decode on one node of eight GPUs. DeepSeek-V3 fits into eight H200, and the
  source has an exchange that was measured on them.
- DEPLOY-32 has the exchange between several nodes of H200, which has no measurement of its own.
- For a GPU without tables that differs from the H100 in its memory only, this mechanism gives a
  whole pass well enough. A single operation can be far off.

## Using it

```python
from simllm.calibration import load_h200_decode_rows
from simllm.deploy import DecodeWithExchange, estimate_covered_decode_step

decode = DecodeWithExchange(load_h200_decode_rows(), model.inventory_sha256, two_batches=True)
step = estimate_covered_decode_step(candidate, 448, inputs, decode)
```

The pools of the candidate have to name `h200`. `scan_covered` takes the decode in the same place.
The older coverage of H200, `deepseek_v3_h200_coverage`, stays as it was. It has another engine and
no message, and its passes are 8 to 36 percent shorter than these.

## Running it

```
python run_study.py --output-root NEW_FOLDER --check
python after_the_run.py
```

The first command repeats the scored run and compares. It needs this repository with its history
and a clean tree, and it takes about a minute and a half. `read_gpu_rows.py` made the rows of both
GPUs from NVIDIA's tables, whose commit and hashes are in `tables.json`. `one_node.py` made
`one_node.json`. Both need pyarrow.

The freeze was pushed on 2027-01-01 at 17:30 UTC, and the library with its scorer at 17:37. The rows
were read after that.

## What this does not show

No engine ran, and no GPU was used. The tables time single operations, and a pass is their sum in
the published order. No whole decode on H200 is compared. The exchange between nodes was not
measured on H200, or not on H100. The result holds for DeepSeek-V3 with about 2,000 tokens of
context and without multi-token prediction. It says nothing about first tokens.
