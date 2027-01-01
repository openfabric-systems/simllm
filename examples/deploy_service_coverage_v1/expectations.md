# Where the planner may interpolate measured service v1 expectations (DEPLOY-4, DEPLOY-5)

Frozen before the feature exists in the repository and before the first scored run.
The numbers live in `expectations.json`, and `predict.py` computes all of them again.
This page says what they mean, what was already known, and what would refute them.
No number here calibrates anything (`calibration_claim: false`).

## What is missing

The planner prices a decode step from one batch surface that the caller hands over, and only
for groups of 8, 16 and 72 GPUs. It takes the time of a prefill pass from the caller as well.
DEPLOY-4 asks for measured surfaces at every width, each with the keys of its measured
entries. DEPLOY-5 asks for the same for prefill, by prompt and by parallel width. Both allow
interpolation only where service that was held out is met within 15 percent, and both keep
what exists today: a width without a source is refused, and a declared service is used as it
was declared.

## What the tables have

The repository holds the public operation tables of an H200 (TensorRT-LLM 1.3.0rc10). They
time operators and not whole steps, so a pass here is a sum of parts:

| part | what it depends on | DeepSeek-V3 | Qwen3-32B-FP8 |
| --- | --- | --- | --- |
| attention | requests and their length | the whole attention module, 61 times | the attention kernel, norms and cache writes, 64 times |
| experts | GPUs in the group and its tokens | the routed experts, 58 times | none |
| tokens | tokens on one GPU | all other matrix products, norms and gates | the same, and the sums over the GPUs |
| last token | requests | the product with the vocabulary | the same |

A DeepSeek-V3 group has its experts spread over all GPUs, and every GPU has requests of its
own. The GPUs of a Qwen3-32B group share every request. The attention and the experts are
rows of the tables. The matrix products are the answer of the database: a row where it has
one, and its own rule between shapes where it has none (the dense layers and the vocabulary
of DeepSeek-V3, most shapes of Qwen3-32B). **No whole step was measured.** What is held out
below is the service that the rows give, and not the service of a running engine. That
comparison needs an H200 and stays with DEPLOY-11.

Two loads are used for the experts. In `deepseek-decode` the most popular experts are spread
so that the GPUs are about equally busy (`power_law_1.01_eplb`), in `deepseek-decode-skewed`
they are not (`power_law_1.2`).

## The split

The tables go in steps of two: 2, 4, 8 GPUs, 1, 2, 4 requests, 257, 513, 1,025 tokens. Every
second step is known, the others are blind.

| axis | known | blind |
| --- | --- | --- |
| GPUs in the group | 2, 8, 32, 128 | 4, 16, 64 |
| requests on a GPU, decode | 1, 2, 8, 32, 128, 512 | 4, 16, 64, 256 |
| tokens of context | 257, 1025, 4097, 16385, 65537 | 513, 2049, 8193, 32769 |
| prompts in a pass | 1, 4, 16 | 2, 8 |
| tokens of a prompt | 128, 512, 2048, 8192 | 256, 1024, 4096 |
| tokens on a GPU | 1, 2, 8, 32, 128, 512, 2048, 8192, 32768 | 4, 16, 64, 256, 1024, 4096, 16384 |
| tokens in the group | 4, 16, 64, 256, 1024, 4096, 16384 | 2, 8, 32, 128, 512, 2048, 8192 |

A row is known if all its steps are. A pass is blind if one of its rows is not known.
`predict.py` raises an error when something asks it for any other row.

## The rule

Each part is a straight line between the logarithms of its neighbours, along each of its own
axes. The parts are added up. For a service of the form `a + b x` such a line is always too
high, because the logarithm of the service is a convex function of the logarithm of `x`. Over
a step of four it is at most 6.1 percent too high for this form. It can be worse where a part
falls and rises again. The experts do: with few GPUs each one holds many experts and has to
read all their weights, and with 128 GPUs each one holds two, so that popular experts give
one GPU more than its share of the work.

The known rows say how much. Over equal steps `h` a line is `c h^2 / 8` too high in the
middle, where `c` is the second derivative, and the second difference of three known rows is
`c h^2`. The last number of each blind pass in `expectations.json` comes from that, weighted
with the share of each part. `H5` and `H6` test it.

In the finished coverage all rows are neighbours, known and blind. Then the steps are half as
long and the errors should be a quarter. The coverage still asks for the harder test: it
answers between measured passes only if **every corner of the box of neighbouring passes was
met within 15 percent by the rows that were known**. At a measured pass it gives the sum of
the rows. Everywhere else it gives nothing, and the planner does what it did before.

## The code that will be tested

- `simllm.calibration.external_pass_parts` composes the parts from the tables and keeps the
  key of every row.
- `simllm.deploy.service_coverage` holds the tables of a coverage, its split, its tolerance
  and its content digest. `estimate_covered_decode_step`, `estimate_covered_prefill_request`
  and `scan_covered` are the planner's functions with a coverage as one more argument.
- Without a coverage they are the landed functions. A batch surface or a prefill service that
  the caller declares is used as declared, coverage or not.
- A group of up to eight GPUs exchanges all bytes inside its node. One of whole nodes of eight
  gets the byte partition of the landed 16 and 72 GPU shapes, `1 / nodes` inside the node and
  one flow to each other node. Other widths need a partition from the caller, as today.

## What `predict.py` says

| coverage | known | blind | expected error, median | largest | beyond 15 percent |
| --- | ---: | ---: | ---: | ---: | ---: |
| `deepseek-decode` | 95 | 484 | 2.8 % | 16.9 % | 6 |
| `deepseek-decode-skewed` | 95 | 484 | 2.9 % | 11.2 % | 0 |
| `deepseek-prefill` | 10 | 70 | 4.7 % | 17.6 % | 1 |
| `qwen-prefill` | 8 | 88 | 1.6 % | 8.4 % | 0 |

The six passes have 64 GPUs and 128 or 256 requests on each. Fifteen more passes of each
decode coverage have only rows that were read before the freeze, and nine have no known
neighbour on one side. Neither kind counts.

The planner's answers, from the known rows and corrected by the expected error, for a token
every 50 ms and 4,097 tokens of context:

| GPUs in the group | 8 | 16 | 32 | 64 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| tokens per second and GPU, balanced load | 1,642 | 2,768 | 3,226 | 2,671 | 1,534 |
| the same, skewed load | 1,385 | 1,582 | 1,481 | 1,225 | 811 |

So 32 GPUs should be the best width with a balanced load, twice as good as 8 and as 128. With
the skewed load the best width serves half as much, and it is 16, closely followed by 32. For
72 GPUs with 32 requests on each and 2,000 tokens of context a step should take 23.9 ms. The
landed estimate is 6.7 ms, because it is the time to read the weights and the cache at the
full memory bandwidth.

## What is scored

Guards make the study void, not failed.

| guard | |
| --- | --- |
| `G1` | the frozen files, the locked files and the database are the registered ones |
| `G2` | `predict.py` still gives the predictions |
| `G3` | the known passes that the new code composes are the known passes of the freeze |
| `G4` | no pass is faster than its bytes at 4.8 TB/s or its arithmetic at 1,979 TFLOP/s |

| family | passes if |
| --- | --- |
| `I1` | the new code predicts all 1,364 passes as frozen, within 2 ps, and the 18 others not at all |
| `I2` | it serves every measured pass as the sum of its rows |
| `I3` | the parts of Qwen3-32B add up to the landed pass model |
| `I4` | it answers in the middle of a box exactly when an independent count finds every corner within 15 percent |
| `I5` | a coverage survives its JSON form, every changed file is refused, and a file with a new digest and a wrong blind row loses the boxes at that row |
| `I6` | without a coverage, with a declared service and outside the coverage the landed functions answer, byte for byte |
| `I7` | the 13 requests of the list are refused |
| `H1`, `H2` | 95 percent of the blind decode passes are within 15 percent, with either load |
| `H3`, `H4` | 90 percent of the DeepSeek-V3 prefill passes are, and all of Qwen3-32B |
| `H5` | four of five passes that should be 2 percent or more too long are too long |
| `H6` | four of five errors are within 5 points of the expected one |
| `H7` | every pass of `deepseek-decode` beyond 15 percent has 16 or 64 GPUs and 64 or more requests on each |
| `H8` | the coverages interpolate in 360 to 400 of 400 boxes, with either load, in 12 to 20 of 20 and in 42 of 42 |
| `F1` | 85 percent of 168 rows for the experts that lie between the finished steps are within 5 percent, and 98 percent within 15 |
| `F2` | 46 prefill passes with 1,536, 3,072 and 6,144 tokens are within 10 percent, half of them within 3 |
| `N1` | the ten planner numbers above are within 15 percent, and the best width is 32, with the skewed load 16 or 32 |
| `N2` | the best width with the skewed load serves 0.42 to 0.56 of the best one with the balanced load |
| `N3` | the step of 72 GPUs is within 9 percent of 23.9 ms, and 3.3 to 3.95 times the landed estimate |
| `N4` | a prompt of 3,000 tokens takes 125, 88 and 62 ms on 2, 4 and 8 GPUs, within 5 percent |

| control | has to fail |
| --- | --- |
| `C1` | the passes of 8 GPUs used for every width, as today's single surface would: within 15 percent in less than 40 percent of the passes |
| `C2` | only 2 and 128 GPUs known: within 15 percent in less than 55 percent of the passes between |

`F1` and `F2` use rows that are in neither half: 48, 80, 96 and more tokens in a group, and
three prompts. They test the finished tables, whose own rows no longer can.

The limits are wider than the numbers of `predict.py`, because the rows are measurements. They
scatter by some percent, and a kernel can change its method at some size. The known rows of
the skewed load show such a place at 8 GPUs and few requests, so `H7` is about the balanced
load only.

## What was known before the freeze

- The keys of all tables, and the first row of each. None of those rows is used here.
- 40 rows of the experts at 2, 8, 32 and 128 GPUs, and 40 of a second table for experts that
  is not used here. They were read when the split had the blind and the known numbers of
  requests the other way round. The table counts the tokens of the whole group, and that made
  these rows blind ones. So the two lists changed places. Every row that was read is a known
  one or one of the four with one token on each GPU, and no blind row was read.
- The passes that the known rows give. The limits above were chosen after looking at them and
  at the errors that `predict.py` expects. Two earlier forms of `predict.py` interpolated
  whole passes, or had the parts as now with two bytes instead of one for a cached value of
  Qwen3-32B. Whole passes were expected to miss by up to 18.9 percent, parts by 16.9.
- In a prefill pass the experts see only the tokens of the group. If the number of prompts and
  the prompt are both blind, their product can be a known number of tokens. Then only the
  attention row of the pass is blind.
- `C1` and `C2` are known for the known passes: 10 of 70 and 10 of 40 within 15 percent.
- Earlier studies composed passes of Qwen3-32B from the same tables. Nobody looked at their
  numbers for this study.

## What this does not show

How long a step of a running engine takes. The parts are added up without overlap, and the
exchange between the GPUs of a DeepSeek-V3 group is the planner's own floor, not a
measurement. The tables stop at 16,384 tokens in a group, so a long prompt on many GPUs has no
coverage. Whether the load of a real model is as balanced as `power_law_1.01_eplb` is not
known here.
