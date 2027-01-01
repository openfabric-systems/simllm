# The published decode runs at their own batch v1 results (CORE-72)

## Verdict

**FAIL (first scored run, `calibration_claim: false`).** The rule is 11.5 and 13.3 percent too
fast for the two published runs, and its limit was 10. The run scored commit
`ac72ae521d03bd3e15c5061af0482d6323ffff0a` against the rule and the expectations frozen in
`6dc40f0175c8add128b4083c5596b4e5e5e53078` (`rule.py` LF SHA-256
`dc1112ad8a58cc8f49323624750f30285c38b3adab5cf59f33e3601fd63f4edc`, `expectations.json`
`387ddc328cd49b6e0049c2a24fd979ea1039ee99270cb621574382f5084e4823`, `expectations.md`
`6679eab998357e943e326c171e3a8c300175743e9d75e70cd8ebd7c196aa94b5`). All `4/4` fatal guards
held, the five scores of the overlap passed (`5/5`), and the two wrong readings missed as they
have to (`2/2`). Both anchors failed (`0/2`). `results.json` has the SHA-256
`37828d6974d575e93f7ab4c2e67c0fe963d32754d8e8b3e6a3dde6d0de68b3a9`.

| | what | rule | published | difference | limit | |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `P1` | standard decode, tokens per second and node | 24,847 | 22,282 | +11.5 % | 10 % | failed |
| `P2` | simulated MTP, the same | 19,687 | 17,373 | +13.3 % | 10 % | failed |
| `S1` | gain of the overlap with 256 tokens | +25.8 % | +25.5 % | +0.3 points | 10 points | passed |
| `S2` | the same in the simulated MTP | +32.0 % | +35.8 % | -3.7 points | 10 points | passed |
| `S3` | the gain is larger in the simulated MTP | yes | yes | | | passed |
| `S4` | gain with 32 tokens | -32.1 % | -27 % | -5.1 points | 10 points | passed |
| `S5` | the overlap begins to pay between 64 and 128 tokens | yes | yes | | | passed |

What the study means:

- **The 57 percent of CORE-65 compare two different batches,** 32 requests on each GPU with 256.
  At the published batch, single operations that were timed on an H100 add up to 82.4 ms a
  pass, and the run took 91.9 ms.
- **At the batch of the flagship the sign turns around.** The article has a picture with 32
  requests on each GPU, and it shows 7,520 tokens per second and node. The flagship has 9,545,
  which is 27 percent too much. Its decode has no exchange between the GPUs. With the one of
  these tables it would have 6,878, which is 8.5 percent too little.
- **The gain of two overlapping batches is right at the published batch.** With 256 tokens on each
  GPU the error is 0.3 points, and 3.7 in the simulated MTP. The rule also has the overlap pay from
  the same size on as the run. But with 64 tokens, where it does not pay yet, the rule is 12.6
  points too low. No score asked for that one.
- **Half of the missing 9.5 ms is the load of the busiest GPU.** In the run it had 15 percent
  more to do than the mean. The published statistics and chance explain only 6. The article
  shows this in a picture that was opened after the run.

## Where the missing time is

Nothing from here on was frozen, and no score depends on it. Before the run, four pictures of
the article were left closed for this comparison. `pictures.json` has what they show, and
`after_the_run.py` sets the rule beside them.

| ms of a pass | standard | simulated MTP |
| --- | ---: | ---: |
| the rule | 82.4 | 88.4 |
| the load of the busiest GPU | +4.8 | +2.2 |
| the rest of the 58 layers | +2.2 | +2.9 |
| outside of them | +2.5 | +6.6 |
| published | 91.9 | 100.2 |

**The load.** For one run the article shows, step by step, the throughput and the tokens of a mean
GPU over those of the busiest. The run has the published throughput, 22,274 tokens per second and
node in the mean of its steps. The requests use the experts differently in every step, so the
second number moves between 0.78 and 0.91. Its mean is 0.875. The rule has 0.94 for the same number,
because it took the statistics over all steps and added chance alone. With the load of each step
the rule is between 4.5 and 7.2 percent too fast in each of the 70 steps that can be read, and
5.4 percent in the mean. With its own load it is between 8.5 and 24.5 percent too fast. So the load
explains the ups and downs of the run and about half of the error. The article has no such curve for
the simulated MTP, and the table takes the same mean load there.

**The layers.** This is one layer with experts, in ms for 256 tokens. With two batches an
exchange counts only as long as the GPU works for it or waits:

| | | dispatch | combine | experts | everything else | layer |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| two batches of 128 | run | 0.171 | 0.183 | 0.298 | 0.837 | 1.490 |
| | rule | 0.199 | 0.209 | 0.267 | 0.693 | 1.369 |
| | rule, load of the run | 0.225 | 0.253 | 0.280 | 0.693 | 1.451 |
| one batch of 256 | run | 0.396 | 0.707 | 0.234 | 0.594 | 1.931 |
| | rule | 0.351 | 0.657 | 0.204 | 0.528 | 1.740 |
| | rule, load of the run | 0.376 | 0.709 | 0.217 | 0.528 | 1.830 |
| one batch of 128, twice | run | 0.404 | 0.737 | 0.298 | 0.804 | 2.243 |
| | rule | 0.403 | 0.689 | 0.267 | 0.693 | 2.052 |
| | rule, load of the run | 0.428 | 0.733 | 0.280 | 0.693 | 2.134 |
| simulated MTP, two batches of 128 | run | 0.163 | 0.084 | 0.299 | 1.003 | 1.549 |
| | rule | 0.199 | 0.078 | 0.267 | 0.915 | 1.460 |
| | rule, load of the run | 0.225 | 0.078 | 0.280 | 0.915 | 1.498 |

- No single part is missing. With one batch, where nothing overlaps, the combine is within one
  percent once the load is right, and the dispatch is 5 percent too short or 6 too long.
- The experts stay 6 to 7 percent too short, and everything else is 9 to 17 percent too short. That
  fits newer software in the tables. In part it is the choice of the rule: the article has 0.134
  ms a layer for the small kernels of SGLang and 0.082 for those of DeepSeek, and the rule took
  the router and the last sum from DeepSeek's trace.
- With two batches the rule waits longer for the messages than the run did, because it has less to
  compute below them. That does not change the layer.

**Outside of the layers** the rule leaves out the scheduler between two passes and the sampling, as
the frozen page says. Why the simulated MTP has 6.6 ms there is not known. The article describes
nothing that would explain it.

## Every batch of the article

Another of these pictures has the throughput for every batch, and the rule can be asked for them
too. Only the gains with 256 and with 32 were scored:

| requests on each GPU | two batches, run | rule | | one batch, run | rule | | gain, run | gain, rule |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 5,500 | 5,495 | -0.1 % | 7,520 | 8,097 | +7.7 % | -26.9 % | -32.1 % |
| 64 | 10,350 | 10,498 | +1.4 % | 11,150 | 13,079 | +17.3 % | -7.2 % | -19.7 % |
| 128 | 17,230 | 19,593 | +13.7 % | 15,030 | 16,633 | +10.7 % | +14.6 % | +17.8 % |
| 256 | 22,320 | 24,847 | +11.3 % | 17,790 | 19,756 | +11.0 % | +25.5 % | +25.8 % |

One batch of 64 is the worst of the eight, with 17.3 percent. There the rule also expects much more
harm from the overlap than the run had. `S5` asked only whether the overlap pays.

## The other assumptions

The frozen page promised these whatever comes out. None of them is the prediction:

| assumption | standard | | simulated MTP | |
| --- | ---: | ---: | ---: | ---: |
| the rule | 24,847 | +11.5 % | 19,687 | +13.3 % |
| every GPU equally busy | 27,100 | +21.6 % | 20,672 | +19.0 % |
| NVLink inside the node | 26,827 | +20.4 % | 20,226 | +16.4 % |
| exchange from DeepEP's README | 24,271 | +8.9 % | 19,648 | +13.1 % |
| exchange rows with the label 288 experts | 25,090 | +12.6 % | 19,834 | +14.2 % |
| attention and experts of SGLang 0.5.10 | 24,973 | +12.1 % | 19,782 | +13.9 % |

The two that make the exchange easier are the furthest off.

## What follows

- `P1` failed, so CORE-65 and CORE-66 stay open, as the frozen page says. The gap to explain is
  now the one at 256 requests on each GPU: 82.4 ms against 91.9. What becomes of the two tasks is
  the maintainer's decision.
- CORE-72 is done. It asked for both anchors at their own batch, scored by a rule that was fixed
  beforehand.
- The frozen page says that a capture with 32 requests on each GPU cannot be compared with the
  published run. That is right for the run with 256, but it is not all. The picture above has the
  batch of 32 too. So the capture of CORE-66 has something to be compared with: 7,520 tokens per
  second and node, and not 22,282.
- The load of the busiest GPU cannot be worked out from statistics over all steps. A prediction for
  such a system needs the experts that its requests use in each step, or a measured balance.

## Running it

```
python run_study.py --output-root NEW_FOLDER --check
python after_the_run.py
```

The first command repeats the scored run from `rows.json` and compares. It needs this repository with
its history and a clean tree, and it takes seconds. With `--statistics` and the archive of expert
statistics it also repeats `loads.py`. `read_tables.py` made `rows.json`: 92 rows of seven tables of
NVIDIA's AIConfigurator, whose commit and hashes are in `expectations.json`. It needs pyarrow.

The freeze was pushed on 2027-01-01 at 10:23 UTC and the code that scores it at 10:28. The tables
were downloaded after that.

## What this does not show

No engine ran, and no GPU was used. Only the tables were blind: whoever made the rule knew the two
published numbers. The published side is these numbers and bars that were read from pictures, to
about one percent. What was found after the run explains the gap with data of the same article, so it
is no test of the rule. A test would need another run. The result holds for DeepSeek-V3 on 72 H100
GPUs with about 2,000 tokens of context, and says nothing about first tokens.
