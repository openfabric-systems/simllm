# What a live SGLang engine does with its KV cache v1 results (CORE-3, SGL-9)

## Verdict

**PASS (first scored run, `calibration_claim: false`).** The run scored commit
`0949f8e82c1ac0b21dd3b98e2a0fa5e3add6997a` against the expectations frozen in
`d836922dfee4967c5da486b209dec2680f6e0e89` (`expectations.json` LF SHA-256
`dc1de64d9dc131e93dc24c7ed385233b166ff0424a9d1e540ef5d33426e579e9`,
`expectations.md` LF SHA-256
`7580c0dc2966f5d8d07483bbf9b672cdbc8557105f39b671990e0050d4645d83`,
`predict.py` LF SHA-256
`36a539009e1b007056fe6b579bf9936cd893712e2144cc6a12fef4c063fb41b1`). All
`4/4` fatal guards held, and all `23/23` families and `2/2` controls passed. `results.json`
has the SHA-256 `6e6fc061e1d0a6720bb96c814768ac347c8a6ce1dd57f26b4c5164724f8102d6`.

What the study means:

- A simulated run of the live SGLang engine now tells all that its scheduler does with the KV
  cache, as a run of vLLM does. A small model of the engine had predicted the 652,270
  operations of 133 cells with their pages, tokens, users and causes, and the times of all
  78,285 steps to the picosecond. A second program, which shares no code with the observer,
  found the same pages in SGLang's own objects after every pass and every step.
- The same requests can find a good cache in vLLM and none in SGLang. Eight tenants whose
  texts are 3 percent larger than the pool find 56 percent of their tokens in vLLM and nothing
  in SGLang. SGLang evicts a whole text where vLLM evicts the few blocks that are missing.
- Requests that come at the same moment do not help each other in SGLang. Of eight requests
  with the same new text of 1,500 tokens six compute it, and the median request has its first
  token after 158 ms. In vLLM one computes it for all, and this takes 46 ms.
- A long prompt in pieces stops the other requests as long as a whole one, unless SGLang may
  mix prompts and outputs in a step (`--enable-mixed-chunk`, off by default).
- SGLang keeps room for the answers to come. In 58 workloads it takes the slots away from
  requests 18 times, and vLLM takes their blocks 140 times. The price is a longer wait for the
  first token if the answers are long.
- Without the new setting a run keeps every byte of its records, times, answers and observer
  rows, and the study of vLLM still finds its published results.

The fields of the tables have several numbers. Where the first column is `Workload` they are
those of vLLM with blocks of 16 tokens, of SGLang with pages of 16, and of SGLang with pages of
one token, its default. Both engines get the same requests, kernels and limits, and a pool with
as many tokens. Times are in milliseconds.

## Caches that are a little too small

`Found` is the percentage of all prompt tokens that were in the cache, and `Evicted` is in
thousands of tokens:

| Workload | Found | Evicted | TTFT p50 | TTFT p99 |
|---|---:|---:|---:|---:|
| `tenants-6` | 73 / 73 / 73 | 0.0 / 0.0 / 0.0 | 6.1 / 6.1 / 6.1 | 41.1 / 41.1 / 41.1 |
| `tenants-8` | 56 / 0 / 0 | 13.2 / 52.8 / 52.8 | 10.4 / 41.1 / 41.1 | 41.1 / 41.1 / 41.1 |
| `tenants-10` | 0 / 0 / 0 | 68.1 / 69.7 / 69.7 | 41.1 / 41.1 / 41.1 | 41.1 / 41.1 / 41.1 |
| `sessions-8` | 72 / 72 / 72 | 0.0 / 0.0 / 0.0 | 11.7 / 11.6 / 11.6 | 75.1 / 75.1 / 75.1 |
| `sessions-12` | 72 / 71 / 70 | 0.7 / 1.8 / 3.0 | 13.3 / 15.8 / 15.8 | 75.8 / 76.0 / 95.9 |
| `sessions-13` | 53 / 43 / 44 | 13.5 / 20.7 / 20.8 | 21.4 / 66.7 / 66.7 | 98.8 / 101 / 101 |
| `sessions-14` | 33 / 27 / 27 | 29.3 / 34.8 / 35.1 | 69.2 / 74.5 / 74.5 | 120 / 136 / 141 |
| `sessions-16` | 4 / 0 / 0 | 58.5 / 62.5 / 62.8 | 82.8 / 83.2 / 83.2 | 218 / 218 / 218 |
| `pool-9216` | 10 / 0 / 0 | 37.9 / 42.8 / 43.2 | 24.2 / 26.0 / 26.0 | 45.7 / 47.4 / 47.4 |
| `gap-240` | 63 / 0 / 0 | 9.9 / 42.8 / 43.2 | 9.5 / 26.0 / 26.0 | 29.7 / 47.4 / 47.4 |
| `pool-10752` | 63 / 50 / 50 | 9.4 / 16.4 / 16.6 | 9.5 / 10.4 / 10.4 | 29.7 / 29.9 / 29.9 |
| `pool-11264` | 63 / 60 / 60 | 8.8 / 11.1 / 11.3 | 9.5 / 9.8 / 9.8 | 29.7 / 29.7 / 29.7 |
| `pool-12288` | 63 / 63 / 64 | 7.8 / 7.9 / 8.1 | 9.5 / 9.6 / 9.6 | 29.7 / 29.7 / 29.7 |
| `requests-1` | 63 / 0 / 0 | 9.9 / 42.8 / 43.2 | 6,386 / 6,602 / 6,602 | 13,181 / 13,756 / 13,756 |
| `requests-2` | 63 / 32 / 32 | 9.9 / 26.9 / 27.2 | 2,813 / 2,975 / 2,974 | 5,954 / 6,345 / 6,343 |
| `requests-4` | 63 / 32 / 32 | 9.9 / 26.9 / 27.2 | 1,096 / 1,289 / 1,288 | 2,432 / 2,920 / 2,917 |
| `requests-8` | 63 / 63 / 64 | 10.5 / 10.0 / 10.2 | 387 / 476 / 475 | 1,030 / 1,177 / 1,172 |
| `private-500` | 0 / 18 / 28 | 51.9 / 41.9 / 36.0 | 937 / 963 / 924 | 2,116 / 2,127 / 2,010 |
| `groups-10` | 0 / 10 / 18 | 42.2 / 37.8 / 34.2 | 606 / 652 / 633 | 1,614 / 1,690 / 1,612 |

- Both engines first evict what was unused for longest. vLLM goes block by block and stops
  when it has enough. SGLang keeps its texts in a tree and always takes a whole node of it,
  such as a system prompt that several requests share. In `tenants-8` one round of all tenants
  has 520 tokens more than the pool. vLLM evicts 13,200 tokens in the whole run and SGLang
  52,800, and each system prompt goes before its tenant comes back.
- So SGLang needs more room before its cache is worth something. With the requests of
  `gap-240` and its 10,240 tokens it finds nothing, with 5 percent more room 50 percent, and
  with 20 percent more the same as vLLM.
- In `private-500` and `groups-10` it is the other way round. There SGLang often starts
  several requests in one pass. It looks up all of them before it evicts anything, so the last
  one can still find a text that the first ones push out. vLLM makes room for one request
  before it looks at the next.

## Texts that come at the same moment

In `together-N` N requests come at once and share 1,500 tokens that nobody had before.
`Computed twice` counts the tokens that a request of SGLang computed although the tree had
them by then:

| Workload | Found | Computed twice | TTFT p50 | TTFT p99 | Longest gap |
|---|---:|---:|---:|---:|---:|
| `together-1` | 0 / 0 / 0 | - / 0 / 0 | 33.7 / 33.7 / 33.7 | 37.3 / 37.0 / 37.0 | 31.1 / 37.3 / 37.3 |
| `together-2` | 46 / 0 / 0 | - / 23,808 / 24,000 | 37.0 / 64.6 / 64.6 | 39.3 / 68.0 / 68.0 | 33.2 / 68.3 / 68.3 |
| `together-4` | 70 / 0 / 0 | - / 35,712 / 36,000 | 39.4 / 126 / 126 | 43.4 / 129 / 129 | 37.7 / 130 / 130 |
| `together-8` | 81 / 23 / 23 | - / 29,760 / 30,000 | 46.4 / 158 / 158 | 46.4 / 190 / 190 | 6.4 / 38.1 / 37.6 |

vLLM promises a block to others when it gives it to the first request, and they read it within
the same step. In SGLang a text belongs to the tree when a request has computed it. Whoever
starts in the same step computes it again and gives the copy back afterwards.

## Long prompts in pieces

Six requests decode when a prompt of 12,000 tokens comes. The third number is SGLang with pages
of 16 and `--enable-mixed-chunk` here. The p99 of the time to first token is the long prompt:

| Long prompt | Longest gap | TTFT p50 | TTFT p99 |
|---|---:|---:|---:|
| `chunks-off` | 268 / 274 / - | 8.9 / 8.8 / - | 273 / 273 / - |
| `chunks-4096` | 94.5 / 274 / 94.8 | 8.9 / 8.8 / 8.9 | 273 / 273 / 273 |
| `chunks-1024` | 25.6 / 274 / 25.6 | 8.9 / 8.8 / 8.9 | 274 / 273 / 274 |
| `chunks-512` | 13.2 / 275 / 13.0 | 8.9 / 8.8 / 8.9 | 276 / 273 / 276 |
| `chunks-256` | 6.6 / 298 / 6.6 | 8.9 / 8.8 / 15.0 | 304 / 296 / 311 |

By default SGLang computes all pieces of a prompt one after the other before anybody decodes
again. Small pieces then only add steps, and with 256 tokens the others wait longer. With mixed
steps both engines give nearly the same numbers.

## Room for the answers

`Preempted` counts how often a request lost its slots, and `Computed again` the tokens that
were computed once more because of that. `Waiting` is the percentage of the time in which a
request waits for slots:

| Workload | Preempted | Computed again | Waiting | TTFT p50 | TTFT p99 | Longest gap |
|---|---:|---:|---:|---:|---:|---:|
| `base` | 8 / 0 / 0 | 653 / 0 / 0 | 74 / 75 / 75 | 387 / 476 / 475 | 1,030 / 1,177 / 1,172 | 138 / 54.3 / 54.3 |
| `burst-16` | 8 / 2 / 2 | 1,380 / 1,152 / 1,170 | 65 / 64 / 64 | 41.8 / 316 / 322 | 593 / 597 / 597 | 256 / 80.6 / 342 |
| `private-1000` | 10 / 1 / 1 | 306 / 2,040 / 1,043 | 86 / 89 / 86 | 1,405 / 1,702 / 1,624 | 3,219 / 3,836 / 3,704 | 109 / 281 / 1,213 |
| `mixed-12000` | 2 / 0 / 0 | 122 / 0 / 0 | 48 / 48 / 49 | 273 / 283 / 283 | 629 / 633 / 635 | 174 / 288 / 291 |
| `answers-100` | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 8.6 / 8.6 / 8.6 | 11.8 / 12.0 / 12.0 | 6.2 / 18.2 / 18.2 |
| `answers-200` | 3 / 3 / 4 | 978 / 1,075 / 1,430 | 18 / 45 / 19 | 8.6 / 8.8 / 8.6 | 11.8 / 1,157 / 12.0 | 319 / 284 / 331 |
| `answers-400` | 12 / 3 / 3 | 4,208 / 1,611 / 1,628 | 38 / 49 / 49 | 8.6 / 10.2 / 10.2 | 11.8 / 2,416 / 2,416 | 1,647 / 633 / 602 |
| `answers-800` | 27 / 3 / 3 | 11,325 / 2,604 / 2,631 | 56 / 67 / 67 | 8.6 / 4,882 / 4,883 | 11.8 / 9,784 / 9,785 | 6,594 / 6,162 / 6,137 |
| `long-first` | 12 / 2 / 1 | 5,261 / 1,736 / 1,351 | 46 / 65 / 65 | 26.1 / 27.4 / 27.4 | 2,436 / 4,776 / 4,817 | 2,405 / 2,855 / 2,800 |
| `long-last` | 12 / 2 / 2 | 4,944 / 1,748 / 1,762 | 47 / 90 / 90 | 26.1 / 27.4 / 27.4 | 2,467 / 2,406 / 2,408 | 2,178 / 2,854 / 2,811 |

- Before SGLang starts a request, it puts room aside for a part of the outputs to come. vLLM
  starts it when the prompt fits, and takes the blocks of the last request back when the pool
  is full. With answers of 800 tokens this happens 27 times in vLLM and three times in SGLang.
- The median request of `answers-800` waits 4.9 s for its first token in SGLang and 8.6 ms in
  vLLM. In both engines some request then stops for more than six seconds in the middle of its
  answer.
- SGLang takes the slots from the requests with the fewest outputs, and these go to the end of
  the queue. In `long-first` somebody waits 2.9 s in the middle of an answer because of two
  retractions, and 2.4 s in vLLM because of twelve.

## Larger pages

These are the requests of `base` with pages of several sizes. The first number is vLLM and the
second SGLang:

| Page | Found | Evicted | Empty | Preempted | TTFT p50 | Longest gap |
|---|---:|---:|---:|---:|---:|---:|
| `base@1` | - / 64 | - / 10.2 | - / 0.0 | - / 0 | - / 475 | - / 54.3 |
| `base@4` | 64 / 64 | 10.8 / 10.2 | 0.1 / 0.1 | 12 / 0 | 353 / 475 | 106 / 54.3 |
| `base@16` | 63 / 63 | 10.5 / 10.0 | 0.6 / 0.6 | 8 / 0 | 387 / 476 | 138 / 54.3 |
| `base@64` | 61 / 36 | 11.5 / 23.7 | 2.4 / 2.4 | 2 / 0 | 403 / 550 | 190 / 54.3 |
| `base@128` | 48 / 34 | 18.8 / 25.2 | 4.6 / 4.5 | 2 / 0 | 450 / 560 | 198 / 54.3 |
| `base@256` | 20 / 26 | 33.3 / 33.3 | 8.8 / 8.4 | 2 / 5 | 550 / 614 | 210 / 1,496 |

With 64 tokens in a page SGLang finds 36 percent and vLLM 61. With 256 tokens the pool has 40
pages. SGLang takes them away from a request five times, and somebody waits for 1.5 s in the
middle of an answer.

## Which rule makes the difference

`what_if.py` plays the model of SGLang with one rule of vLLM. It is not part of the frozen
checks. The numbers are those of vLLM, of SGLang, and of this changed model:

| Changed rule | Found | Preempted | TTFT p50 |
|---|---:|---:|---:|
| `tenants-8@16` | 56 / 0 / 56 | 0 / 0 / 0 | 10.4 / 41.1 / 10.4 |
| `requests-1@16` | 63 / 0 / 63 | 0 / 0 / 0 | 6,386 / 6,602 / 6,386 |
| `gap-240@16` | 63 / 0 / 60 | 0 / 0 / 0 | 9.5 / 26.0 / 9.7 |
| `base@64` | 61 / 36 / 51 | 2 / 0 / 0 | 403 / 550 / 508 |
| `private-500@16` | 0 / 18 / 0 | 0 / 0 / 0 | 937 / 963 / 1,058 |
| `groups-10@16` | 0 / 10 / 0 | 8 / 0 / 0 | 606 / 652 / 690 |
| `answers-200@16` | 0 / 0 / 0 | 3 / 3 / 5 | 8.6 / 8.8 / 8.6 |
| `answers-400@16` | 0 / 0 / 0 | 12 / 3 / 26 | 8.6 / 10.2 / 8.6 |
| `answers-800@16` | 0 / 0 / 0 | 27 / 3 / 53 | 8.6 / 4,882 / 8.6 |

- In the first four rows an eviction takes only the pages that are missing. `tenants-8` and
  `requests-1` then have vLLM's numbers, and the other two come closer to them.
- In the next two, a request gets its room before the next one is looked up. Then SGLang finds
  nothing there, like vLLM.
- In the last three, a request starts as soon as its prompt fits. Then SGLang retracts more
  requests than vLLM does, and the first token of the median request comes as early as in vLLM.

## The checks

| Check | What the run found |
|---|---|
| `G1` | the freeze is an ancestor of the scored commit and has only its three files, which are unchanged; the tree was clean |
| `G2` | the kernels, the roofline, the step types, both KV services, the older observer and the study of vLLM are those of the freeze |
| `G3` | 157 engines are SGLang at `bfeae4e79a` and 36 are vLLM 0.27.1, all with the sources of the freeze |
| `G4` | the old packages come from `869a94fd`, before the freeze and without the feature |
| `E1` | in 133 cells every step computes the predicted tokens of the predicted requests |
| `E2` | every step starts and ends at the predicted picosecond |
| `E3` | after every schedule the runtime's pool has the predicted live and reclaimable pages |
| `E4` | all 652,270 operations are the predicted ones, in their order and with every field; 179,536 tokens were computed twice |
| `E5` | every field of the statistics is the frozen one in every cell |
| `E6` | so are the rows of all 4,252 requests |
| `E7` | the tokens add up to what the workload alone gives |
| `L1` | the writes and the reads are the predicted ones in every layer |
| `L2` | every operation names its pool, its type, its request and its step |
| `V1` | SGLang's own statistics of its prefill batches count the same hits and the same tokens |
| `V2` | its cache reports the same 4,866 evictions with 2,017,545 tokens |
| `V3` | its answers name the same hits and retractions for every request |
| `I1` | a page table made from the operations alone has the free pages, the users and the rows of SGLang's own objects after 78,285 passes and 78,285 steps |
| `I2` | the 1,927,804 pages that the allocator gave out are those of the operations, and each of the 7,355 calls that give pages back is one of them |
| `I3` | each of the 44 retractions is one `RECOMPUTE` of the right request and number of tokens |
| `D1` | in 7 cells a live vLLM engine has the same stream, operation for operation, and the same times |
| `D2` | in 18 more its operations are the same for every request, in another order or with other pages |
| `W1` | in 23 new cells vLLM does what the model of its own study predicts |
| `O1` | in 8 cells the old packages, today's without the service and today's with it give the same bytes, with 11,038 rows of the older observer |
| `O2` | the study of vLLM finds its published results again |
| `R1` | all 14 settings, pools and changes that the observer cannot follow are refused for the right reason |
| `X1` | the ledger refuses all 6 wrong streams and stays as it was |
| `P1` | the observer takes 2.1 percent of the processor time of the step sink, and 9.1 percent in the cell where it is most |
| `C1` | three wrong models give other operations in 94, 95 and 4 cells and the same in all others, and the engine never does what they say |
| `C2` | the ledger of the baseline refuses the retraction of `w07` at step 24, and today's takes every step |

## What it does not show

- The times come from a roofline of a GPU and not from a measurement. They are good for a
  comparison of the cells. The time that each engine itself needs for a step is not in them.
- The pools are small, 768 to 65,536 tokens, so that they fill up within seconds of simulated
  time.
- Every engine returns the same token, and a request has a fixed number of them.
- It is one worker on one GPU, with steps that do not overlap and with SGLang's default policy
  for the queue. [SGL-39](../../docs/modules/adapters-sglang.md#open-tasks) lists what the
  observer refuses, and VLLM-58 does so for vLLM.
- The comparison is about the schedulers of these two versions, SGLang at `bfeae4e79a` and
  vLLM 0.27.1.

## What ran before

[The frozen page](expectations.md) lists what was known before the freeze. Three of its
sentences are not exact:

- The prototype also ran in the named cells `base@1`, `base@16` and `mixed-15000@1`, to see
  what it costs. Only the time was looked at there, and no operation was compared.
- In four random cells the rows of the older observer are said to be the same with the
  prototype and without it. They had been compared row by row in two of these cells. With the
  finished code all four were compared before the scored run, and they are the same.
- The path of their own file is said to be an exception. The rows have no such path. They have
  the number of their process, which is 1 in all runs of the study, so `O1` compares every
  byte.

After the freeze and before the scored run:

- The tests of the change ran while it was written. They use six small recorded runs of the
  live engine, none of which is a cell.
- The predicted operations of `waves@64` and of `tenants-6@1` went through the repaired ledger,
  and those of `waves@64` also through the programs behind `X1` and `C2`.
- The finished code ran in a live engine on 84 random cells and did what the model says. It
  also ran on 12 of them under three other policies for the queue, and on one with every refusal.
- The whole study program ran on 13 random cells, in a copy of the repository with a freeze of
  its own. The first try stopped, because vLLM does not take a pool as small as that of one of
  these cells, and the next two passed.
- 548 single changes were made in the outputs of such a run, and each of them failed in the
  right check.

No cell of the frozen page ran in a live engine between the freeze and the scored run.

## How to run it again

The study needs this repository with its history, an environment with SGLang at the commit in
`expectations.json`, and one with vLLM 0.27.1. It uses no GPU. It starts 207 engines, twelve at
a time, and takes about 53 minutes:

```bash
python examples/sglang_kv_lifecycle_cases_v1/run_study.py \
  --output-root <new folder outside the repository> \
  --sglang-python <the python of the environment with SGLang> \
  --vllm-python <the python of the environment with vLLM> --check
```

`python examples/sglang_kv_lifecycle_cases_v1/predict.py` computes the frozen numbers again in
three minutes. It needs neither engine nor the packages of this repository.

The command gives these results at commit `62cf68e73c1d5dbe937cafc723bb8ae4a400b62e`. Guard
`G2` compares the files that the freeze lists with those of the tree, so on later code the
study ends as VOID once one of them has changed, even where its numbers are the same.
