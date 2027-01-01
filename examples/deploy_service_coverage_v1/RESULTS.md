# Where the planner may interpolate measured service v1 results (DEPLOY-4, DEPLOY-5)

## Verdict

**FAIL (first scored run, `calibration_claim: false`).** The run scored commit
`13a4724a4b08c96f5b73972a9bc565aae1028149` against the expectations frozen in
`7b8d33de5641e7a7b95d9c08b62c065115df76cd` (`expectations.json` LF SHA-256
`e3e7cfd7f3c88ca2f09288af1cfa6e79e56d8a9e0830adf6bef6ac8199e1d656`,
`expectations.md` LF SHA-256
`94165dd1b0d8f37ef9b5f54ca749330b74afd2ce520890f520e86f064bddbe17`,
`predict.py` LF SHA-256
`6cb275efa883137f43baea11d41850440a5353e2aebccc3f15429125affa332e`). All
`4/4` fatal guards held, and both controls were refused (`2/2`). `12/21` families
passed, among them the seven that test the code. Of the 14 that say how the measured rows
behave, nine did not. `results.json` has the SHA-256
`15ec2977ee3b15544faaac7ad19565e1c7a53db46c143b0d0ea343b477cfd60d`.

What the study means:

- The planner can now price a decode step of DeepSeek-V3 on groups of 2 to 128 H200, and a
  prefill pass of DeepSeek-V3 and of Qwen3-32B, from rows that were measured. Before, it had
  three group sizes and one table that the caller had to bring, and the caller had to declare
  the time of a prefill pass.
- With a balanced load of the experts, and for Qwen3-32B, which has none, it may also
  interpolate. Half of the rows met 640 of 642 held-out passes within 15 percent, and the
  other two are 15.9 and 16.1 percent off.
- With a skewed load it may not. There the rows jump, and only 417 of 484 held-out passes were
  met. The rule that was frozen looks at the neighbouring passes only, and that is not enough
  for such a table. After the run the coverage got a second condition, and now it answers only
  at measured passes for this load.
- At 50 ms a token 32 GPUs are the best group, with 3,140 tokens per second and GPU. A group
  of 8 has 1,687 and one of 128 has 1,548. With the skewed load 32 GPUs are the best as well, with
  1,742.
- A step of 72 GPUs takes 26.2 ms as the sum of its measured parts. The estimate that the planner
  had before is 6.7 ms, because it is the time to read the memory at full speed. No running
  engine was compared here.

## How well held-out passes are met

Half of the rows of each table were known and the other half predicted from them. The last
column counts the boxes between neighbouring passes in which the frozen rule lets the coverage
interpolate:

| coverage | held-out passes | within 15 % | median error | largest | boxes answered |
| --- | ---: | ---: | ---: | ---: | ---: |
| `deepseek-decode` | 484 | 482 | 3.7 % | 16.1 % | 384 of 400 |
| `deepseek-decode-skewed` | 484 | 417 | 4.2 % | 36.8 % | 212 of 400 |
| `deepseek-prefill` | 70 | 70 | 2.8 % | 14.7 % | 20 of 20 |
| `qwen-prefill` | 88 | 88 | 2.8 % | 13.7 % | 42 of 42 |

These are the errors by the size of the group. Plus means that the prediction is too long:

| coverage | 2 GPUs | 4 GPUs | 8 GPUs | 16 GPUs | 32 GPUs | 64 GPUs | 128 GPUs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `deepseek-decode` | -9.5 to +9.2 | -5.0 to +9.9 | -3.3 to +9.7 | -1.1 to +7.4 | -0.1 to +15.9 | -1.7 to +16.1 | -6.4 to +12.0 |
| `deepseek-decode-skewed` | -7.4 to +19.1 | -13.1 to +14.7 | -9.7 to +19.9 | -19.6 to +22.4 | -8.6 to +36.8 | +1.0 to +19.5 | -0.1 to +24.5 |
| `deepseek-prefill` | -10.4 to +6.6 | -5.3 to +7.0 | +0.0 to +10.0 | -1.8 to +8.0 | +0.0 to +11.9 | +11.4 to +14.7 | - |
| `qwen-prefill` | -1.4 to +10.5 | +3.0 to +13.7 | -0.0 to +8.7 | - | - | - | - |

## What did not come out as expected

| check | what was expected | what the run found |
| --- | --- | --- |
| `H2` | 95 percent of the passes with the skewed load within 15 percent | 86.2 percent |
| `H5` | 80 percent of the passes that should be 2 percent or more too long are too long | 78.7 percent |
| `H6` | 80 percent of the errors within 5 points of the expected one | 67.2 percent |
| `H7` | with the balanced load a pass beyond 15 percent has 16 or 64 GPUs and 64 or more requests on each | two passes, 32 GPUs with 64 requests and 64 GPUs with 16 requests |
| `H8` | 360 to 400 boxes answered with the skewed load | 212 |
| `F1` | of 168 rows for the experts between the steps, 85 percent within 5 percent and 98 percent within 15 | 53.0 and 91.7 percent |
| `N1` | with the skewed load 1,385 tokens per second and GPU on 8 GPUs and 1,481 on 32, within 15 percent | 1,089 and 1,742 |
| `N3` | 23.9 ms for the step of 72 GPUs, within 9 percent | 26.2 ms |
| `N4` | 88.0 ms for the prompt on 4 GPUs, within 5 percent | 83.2 ms |

`H5`, `H6` and `H7` expect errors that follow from the curvature of the known rows, and `F1`,
`N1`, `N3` and `N4` have limits that come from there. That takes the curve between the known rows
as smooth. The rows of the experts are not:

| coverage | part | held-out rows | median error | errors in percent | beyond 15 % |
| --- | ---: | ---: | ---: | ---: | ---: |
| `deepseek-decode` | attention | 60 | 4.1 % | -0.3 to +22.6 | 6 |
| `deepseek-decode` | experts | 63 | 5.9 % | -17.7 to +44.6 | 11 |
| `deepseek-decode-skewed` | experts | 63 | 10.3 % | -28.6 to +51.9 | 19 |
| `deepseek-prefill` | attention | 23 | 4.7 % | -4.5 to +13.1 | 0 |
| `deepseek-prefill` | experts | 33 | 5.9 % | -17.7 to +37.1 | 6 |
| `qwen-prefill` | attention | 81 | 9.7 % | -1.8 to +28.2 | 21 |

- Twice the tokens can take less time. With the balanced load that happens in 7 of 104 pairs of
  neighbouring rows, by up to 9 percent. With the skewed load it is 13, by up to 40: on 16
  GPUs 8 tokens take 12.2 ms and 16 tokens 7.3.
- Without the experts the expectation holds. If the truth had the experts that the known rows
  predict, 1,030 of 1,038 errors of DeepSeek-V3 would be within 5 points of the expected ones, and
  every pass would be within 15 percent.
- For Qwen3-32B, which has no experts, 68 of 88 errors are within 5 points. Its attention rows
  are off by up to 28 percent, but where it is more than 15 they are at most 13 percent of the
  pass. Every pass on 4 GPUs is shorter than predicted, by 3.0 to 13.7 percent, and so is the
  prompt of `N4`.

Three of the limits were missed by little: `H5` with 78.7 percent in place of 80, the step of
`N3` with 9.5 percent where 9 are allowed, and the prompt of `N4` with 5.4 in place of 5.

## A second condition

The tables have more rows for the experts between the steps, 84 for each load. The coverage
does not use them, so they can test it where it answers. For each pass that needs one of them
the next table puts the measured row in the place of the interpolated experts. It shows passes
that the frozen rule answers, with all four loads of the tables. The error is the largest over
the measured lengths of the context, as a share of the pass:

| load of the experts | held-out passes met | interpolated now | passes compared | beyond 15 % | largest |
| --- | ---: | ---: | ---: | ---: | ---: |
| `power_law_1.01_eplb` | 497 of 499 | yes | 62 | 0 | 12.3 % |
| `power_law_1.01` | 462 of 499 | no | 62 | 2 | 27.3 % |
| `power_law_1.2_eplb` | 480 of 499 | yes | 62 | 2 | 16.4 % |
| `power_law_1.2` | 432 of 499 | no | 61 | 3 | 23.3 % |

The frozen rule answers from a skewed table wherever the neighbours happen to be met, and then
a pass can be 23.3 percent off. So a coverage now interpolates only if the known rows
also meet 95 percent of all its held-out passes. That is the limit which `H1` and `H2` had in the
freeze. Two loads fail it and get no interpolation. A share of 95 percent still leaves one pass
in twenty, and with `power_law_1.2_eplb` two passes are just beyond 15 percent.

This condition came after the run, and no row of the experts is left that could test it.
`run_study.py` switches it off and scores the frozen rule, so it still gives the numbers of the
first run. `after_the_run.py` prints the numbers of this section and the last one.

With it the two tasks are done, although the study failed. DEPLOY-4 allows interpolation only
where held-out service is within 15 percent, and DEPLOY-5 asks that of the prefill passes,
where all 158 are. What failed are the frozen expectations about how even the rows are.

## What the planner answers

Tokens per second and GPU for a token every 50 ms and 4,097 tokens of context:

| load | 8 GPUs | 16 GPUs | 32 GPUs | 64 GPUs | 128 GPUs |
| --- | ---: | ---: | ---: | ---: | ---: |
| balanced, expected | 1,642 | 2,768 | 3,226 | 2,671 | 1,534 |
| balanced, found | 1,687 | 2,628 | 3,140 | 2,544 | 1,548 |
| skewed, expected | 1,385 | 1,582 | 1,481 | 1,225 | 811 |
| skewed, found with the frozen rule | 1,089 | 1,682 | 1,742 | 1,395 | 742 |
| skewed, with the second condition | 819 | 1,509 | 1,742 | 1,376 | 742 |

The last row is what the planner says today. It has measured passes only, so the requests on a
GPU are a power of two.

- 72 GPUs with 32 requests on each and 2,000 tokens of context: 26.2 ms, 3.9 times the landed
  estimate (`N3`).
- A prompt of 3,000 tokens for Qwen3-32B takes 125.8 ms on 2 GPUs, 83.2 on 4 and 62.4 on 8 (`N4`).

## The checks

| check |  | what the run found |
| --- | --- | --- |
| `G1` | pass | the freeze is an ancestor of the scored commit and has only its three files, which are unchanged; so are 8 locked files and the database; the tree was clean |
| `G2` | pass | `predict.py` gives the frozen predictions |
| `G3` | pass | the 208 known passes are those of the freeze |
| `G4` | pass | no pass is faster than the memory or the arithmetic allow; the nearest takes 1.9 times as long |
| `I1` | pass | the code predicts all 1,364 passes as frozen, to the picosecond, and 18 others not at all |
| `I2` | pass | it serves 1,508 measured passes as the sums of their rows |
| `I3` | pass | the parts of Qwen3-32B add up to the landed pass model, within 1 ps |
| `I4` | pass | in 862 boxes the coverage answers exactly where an independent count finds every corner within 15 percent |
| `I5` | pass | four coverages survive their JSON form, 3,044 changed values are all refused, and a wrong row under a new digest closes the boxes around it |
| `I6` | pass | without a coverage, with a declared service and outside the coverage 242 calls give what the landed functions give |
| `I7` | pass | the 13 requests of the list are refused |
| `H1` | pass | `deepseek-decode`: 482 of 484 held-out passes are within 15 percent, 99.6 percent |
| `H2` | **fail** | `deepseek-decode-skewed`: 417 of 484 held-out passes are within 15 percent, 86.2 percent |
| `H3` | pass | `deepseek-prefill`: 70 of 70 held-out passes are within 15 percent, 100.0 percent |
| `H4` | pass | `qwen-prefill`: 88 of 88 held-out passes are within 15 percent, 100.0 percent |
| `H5` | **fail** | 558 of 709 passes that should be too long are |
| `H6` | **fail** | 757 of 1,126 errors are within 5 points of the expected one |
| `H7` | **fail** | two passes of `deepseek-decode` are beyond 15 percent, and not where that was expected |
| `H8` | **fail** | the boxes of the first table |
| `F1` | **fail** | of 168 rows between the steps 89 are within 5 percent and 154 within 15; the worst is 43.8 percent off |
| `F2` | pass | 46 prefill passes with prompts between the steps are within 5.8 percent, half of them within 0.7 |
| `N1` | **fail** | eight of ten planner numbers are within 15 percent of the expected ones, and 32 GPUs are the best group with both loads |
| `N2` | pass | the best group serves 0.56 times as much with the skewed load as with the balanced one; 0.49 was expected and 0.42 to 0.56 allowed |
| `N3` | **fail** | the step of 72 GPUs takes 3.94 times the landed estimate, which is in its range, and is 9.5 percent longer than expected, which is not |
| `N4` | **fail** | the prompt takes as long as expected on 2 and 8 GPUs, and 5.4 percent less on 4 |
| `C1` | pass | passes of 8 GPUs used for all groups: 147 of 513 within 15 percent |
| `C2` | pass | only 2 and 128 GPUs known: 125 of 360 |

## What it does not show

- No whole step was measured. A pass is the sum of its parts without any overlap, and a running
  engine can be faster or slower. Two published systems give a rough idea. SGLang on 72 H100
  needs 91.9 ms for a step with 256 requests of 2,000 tokens on each GPU, and the parts of 64
  H200 add up to 76.3 ms. DeepSeek's own profile of 128 GPUs comes to 55.1 ms with 128
  requests of 4,096 tokens on each, and the parts of 128 H200 add up to 77.3 ms. An H100 is not
  an H200, and the profile does not name its GPU. With the other loads the sums are up to 1.7 times
  as long. DEPLOY-11 owns the comparison with an engine.
- These two steps follow from
  [the published](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/) 22,282 and 18,598
  tokens per second and node. Our
  [disclosures page](../../docs/papers/deepseek-deployment-disclosures.md) has the 256 requests
  as the batch of a node, and that is wrong. The source counts them on each device, and it
  reports about 100 ms for a token.
- The exchange between the GPUs of a group is the planner's own floor. It counts the largest
  flow of a port and not all that the port sends. DEPLOY-28 in
  [the planner's tasks](../../docs/modules/deploy.md#open-tasks) owns that.
- The expert table stops at 16,384 tokens in the whole group. So the prefill of DeepSeek-V3 ends
  at a prompt of 4,096 tokens on 4 GPUs and of 512 on 32 (DEPLOY-29).
- Nothing here says how balanced the load of a real model is.

## What ran before

[The frozen page](expectations.md) lists what was known before the freeze. After the freeze and
before the scored run:

- The new code was compared with the frozen predictions, which come from known rows only. All
  1,364 were the same.
- The whole scoring program ran three times with a made-up number in the place of every held-out
  row. In the first run the numbers had a scatter of 3 percent. `F1` did not pass, and one
  refusal of `I7` was tested in the wrong place. With that corrected and a scatter of 1 percent
  all families passed twice. So the limits were known to allow for little scatter. The freeze
  stayed as it was.
- The two controls ran on the known passes and gave the 10 of 70 and 10 of 40 of the frozen page.
- The unit tests used known rows and made-up tables. No held-out row was printed or looked at.
- One condition was added to the rule: each part has to be held out at one end of the step that
  it bridges. In these tables that is always so, and `I4` finds no box where it matters.

## How to run it again

The study needs this repository with its history and nothing else:

```bash
python examples/deploy_service_coverage_v1/run_study.py \
  --output-root <new folder outside the repository> --check
python examples/deploy_service_coverage_v1/after_the_run.py
```

The first takes a minute and a half and the second less than one. `predict.py` computes the
frozen numbers again from the known rows.

The command gives these results at commit `656dd077d9bed810567d58c2db8c31b0f4454145`. Guard
`G1` compares the files that the freeze lists with those of the tree, so on later code the
study ends as VOID once one of them has changed, even where its numbers are the same.
