# What a live SGLang engine does with its KV cache v1 expectations (CORE-3, SGL-9)

Frozen before the feature exists in the repository and before the first scored run.
The numbers live in `expectations.json`, and `predict.py` computes all of them again.
This page says what they mean, what was already known, and what would refute them.
No number here calibrates anything (`calibration_claim: false`).

## Scope

The study `vllm_kv_lifecycle_cases_v1` followed the KV cache of a live vLLM engine through
hits, evictions and preemptions. This one asks for the same from a live SGLang engine, which
works by other rules:

- Its pool has token slots, or pages of them, and no hashed blocks. By default a page is one
  token.
- A radix tree knows the texts whose slots stay filled. A text belongs to the tree when a
  request has computed it, not when the request gets its slots. So two requests can compute
  the same text at the same time, and one of them gives its copy back afterwards.
- An eviction takes a whole node of the tree, however few slots are missing.
- Before a request starts, the scheduler puts room aside for a part of all outputs to come.
- If the slots run out all the same, the scheduler takes them from the requests with the
  fewest output tokens, and among these from the one with the longest prompt.
- Prompts go before outputs: while a prompt is computed, in pieces or at once, nobody decodes,
  unless SGLang may mix both (`enable_mixed_chunk`).

Today the repository sees only parts of that. The observer behind `SIMLLM_SGLANG_ORACLE_CAPTURE`
writes slot numbers and token counts, without an epoch, a reference count or an interval of
tokens. SGL-9 asks for the whole stream and CORE-3 for the cases.

**The stream.** `SIMLLM_SGLANG_KV_SERVICE=per-layer` puts an observer around the methods with
which the scheduler changes its slots. It decides nothing. Each step takes these operations to
the step sink, and the reads and writes of every layer behind them, as the adapter of vLLM
does.

| the scheduler | the operations |
| --- | --- |
| gives a request a row of slots | `BIND_PREFIX` for the pages that the tree had for it, and `TOUCH` or `RETAIN` for each of them |
| evicts a leaf of the tree | `EVICT` |
| places new tokens | `RESERVE` and `ALLOCATE` for new pages, `WRITE` for the tokens |
| finds in the tree what a request has just computed | `RELEASE` and `FREE` for the request's own pages, `TOUCH` or `RETAIN` for those of the tree, which it uses from now on |
| takes the row away | `RELEASE` for all pages, `FREE` for those that the tree does not keep |
| retracts a request | the same, and `RECOMPUTE` for its tokens |

Every operation names the pool, the type of its elements, its tokens, its pages, its cause,
how many requests use these pages after it, and its epoch. The epoch counts the scheduler
passes that led to a step, from 1 on. What happens after a step, when requests end, keeps the
epoch of this step. A page has the number that SGLang gives it. `RETAIN` is for a page that
somebody uses already, `TOUCH` for one that only the tree had. An operation never covers pages
with different numbers of users, and where the pages of a `WRITE` or a `BIND_PREFIX` have
different ones, it names none.

Not in scope: steps that overlap, more than one rank, split prefill and decode, tiers behind
the GPU, speculative decoding, priorities that preempt, sessions, and models with sliding
windows or state-space layers. The observer refuses them. The cells use SGLang's default
policy, which serves who came first. Its other policies change the order of the queue, some of
them by what the tree knows. The observer follows them too, but no cell uses them, so what the
cells show belongs to the default.

## What was known before this freeze

These runs used the unmodified repository at `baseline_commit`, SGLang at `sglang_commit`, and
code that is not in the repository. Nothing of them is scored as a prediction.

- The rules of SGLang's scheduler, its radix tree and its allocators. They were read in the
  source, and `predict.py` is a small model of them.
- This model against the live scheduler, without any KV operation: 65 named cells and 310
  random ones. The first are the 62 cells in `compared_before` and three more with pages of 64
  tokens. Schedule, times, the pool and the pages in every request and in the free list were
  the same in all of them, after one correction: without its tree, SGLang puts the pages that
  come back together in order.
- A prototype of the observer in the live scheduler, on 160 random cells with nearly 300,000
  steps, 40 of them new. After two corrections of the prototype all its operations were the
  predicted ones. In 50 of these cells each call that gave pages back was one operation. In 32
  of them a page table made from the operations alone had the same free pages, users and rows
  as SGLang's own objects after every pass and every step. In four of them the rows of
  `SIMLLM_SGLANG_ORACLE_CAPTURE` were the same with the prototype and without it, except for
  the path of their own file.
- The predicted operations of ten cells in the ledger, the runtime and the statistics of the
  repository. All gave the predicted times and statistics.
- The predicted operations of `waves@64` in the same ledger. It refuses them: a request
  exchanges its pages for those of the tree, sits out a step and is retracted after it, and
  the ledger has forgotten by then that the request had tokens. With a draft of the repair the
  cell gives the predicted times and statistics.
- Thirty random cells in a live vLLM engine. In all of them its operations were those of a
  small model of them. By the rules of family D, 13 had the same stream as SGLang's model and
  three more had it request by request, which are the ones for which the two models say so.

Prospective, that is never seen in a live engine before this freeze: the KV operations of
SGLang and their statistics in every cell below, the 71 cells that are not in
`compared_before` in all that they do, and the direct comparison with vLLM in every cell. Of
`pool-*`, `together-*`, `answers-*`, `long-*`, `waves` and `alone*` no cell has run in either
engine.

## Fatal guards

A failed guard voids the run; it is not a score.

- `G1`: this freeze commit is a strict ancestor of `HEAD`, it touches only
  `examples/sglang_kv_lifecycle_cases_v1`, its three files still carry the LF SHA-256 they had
  in it, and the scored tree is clean.
- `G2`: every file in `locked_files_lf_sha256` keeps its digest. These are the kernels, the
  roofline and the step types, on which all times rest, the KV service and the statistics that
  serve both engines, the code that makes vLLM's stream, the older observer of SGLang, and the
  model, the numbers and the program of the study of vLLM that this one builds on.
- `G3`: SGLang has the sources in `sglang_sources_sha256` and a version that names
  `sglang_commit`, and vLLM has the version and the sources that its own study names.
- `G4`: the old packages come from `baseline_commit`.

## The cells

A cell is a workload, a page size, and whether SGLang may mix prompts and outputs in one step:
`base@16` has pages of 16 tokens, and `base@1+mixed` has pages of one token and mixed steps.
A workload is a list of requests and the limits of the engine that gets them: the tokens in
the pool, the requests that may run, the longest context, and the size of the pieces in which
prompts are computed. The engine is SGLang's own scheduler with the simulated worker. Every
step returns the same fixed token.

Most workloads are those of the study of vLLM, with the same models, GPUs, requests and
limits. vLLM's budget of tokens for a step is the size of a piece here. `chunks-512` is its
`chunks-limit-512`. These are new, and all but `alone-sessions` use Qwen2.5-7B-Instruct on the
H100 envelope:

- `pool-N`: the requests of `gap-240` with a pool of N tokens. `gap-240` itself has 10,240.
- `together-N`: 32 requests, N at a time, at the same mean rate. The ones that come together
  share 1,500 tokens that nobody had before, and each has 100 of its own.
- `answers-N`: 24 requests, 10 ms apart, with 200 tokens each and N tokens of output. The pool
  holds 8,192 tokens.
- `long-first` and `long-last`: six waves of four requests with 400 tokens of output. Three of
  a wave have 100 tokens and one has 1,000. It is the first or the last of its wave.
- `waves@64`: four waves of two requests in a pool with twelve pages of 64 tokens.
- `alone`, `alone-chunks` and `alone-sessions`: the requests of `base` and of `sessions-8`, one
  at a time, in a pool that never fills. `alone-chunks` computes prompts in pieces of 512.

The pools are small, as in the study of vLLM, so pressure shows up within seconds of simulated
time, and the ratios between the cells are what to look at.

The first table has three numbers in every field: vLLM with blocks of 16 tokens, SGLang with
pages of 16, and SGLang with pages of one token. Times are in milliseconds, hits in percent of
the tokens of all prompts, and evictions in thousands of tokens. The last column is the longest
time between two tokens of a request.

| workload | steps | hits | evicted | preempted | TTFT p50 | longest gap |
| --- | --- | --- | --- | --- | --- | --- |
| `tenants-6` | 144 / 144 / 144 | 73 / 73 / 73 | 0.0 / 0.0 / 0.0 | 0 / 0 / 0 | 6.1 / 6.1 / 6.1 | 6.1 / 6.1 / 6.1 |
| `tenants-8` | 192 / 192 / 192 | 56 / 0 / 0 | 13.2 / 52.8 / 52.8 | 0 / 0 / 0 | 10.4 / 41.1 / 41.1 | 6.1 / 6.1 / 6.1 |
| `tenants-10` | 240 / 240 / 240 | 0 / 0 / 0 | 68.1 / 69.7 / 69.7 | 0 / 0 / 0 | 41.1 / 41.1 / 41.1 | 6.1 / 6.1 / 6.1 |
| `tenants-popular` | 240 / 240 / 240 | 46 / 46 / 46 | 29.2 / 30.5 / 30.5 | 0 / 0 / 0 | 41.1 / 41.1 / 41.1 | 6.1 / 6.1 / 6.1 |
| `sessions-8` | 552 / 546 / 546 | 72 / 72 / 72 | 0.0 / 0.0 / 0.0 | 0 / 0 / 0 | 11.7 / 11.6 / 11.6 | 66.7 / 77.5 / 77.5 |
| `sessions-12` | 831 / 824 / 823 | 72 / 71 / 70 | 0.7 / 1.8 / 3.0 | 0 / 0 / 0 | 13.3 / 15.8 / 15.8 | 66.7 / 77.5 / 102 |
| `sessions-13` | 839 / 810 / 810 | 53 / 43 / 44 | 13.5 / 20.7 / 20.8 | 0 / 0 / 0 | 21.4 / 66.7 / 66.7 | 90.9 / 102 / 102 |
| `sessions-14` | 841 / 815 / 814 | 33 / 27 / 27 | 29.3 / 34.8 / 35.1 | 0 / 0 / 0 | 69.2 / 74.5 / 74.5 | 90.9 / 193 / 193 |
| `sessions-16` | 826 / 789 / 789 | 4 / 0 / 0 | 58.5 / 62.5 / 62.8 | 0 / 0 / 0 | 82.8 / 83.2 / 83.2 | 182 / 193 / 193 |
| `chunks-off` | 117 / 118 / 118 | 0 / 0 / 0 | 0.0 / 0.0 / 0.0 | 0 / 0 / 0 | 8.9 / 8.8 / 8.8 | 268 / 274 / 274 |
| `chunks-4096` | 117 / 120 / 120 | 0 / 0 / 0 | 0.0 / 0.0 / 0.0 | 0 / 0 / 0 | 8.9 / 8.8 / 8.8 | 94.5 / 274 / 274 |
| `chunks-1024` | 117 / 129 / 129 | 0 / 0 / 0 | 0.0 / 0.0 / 0.0 | 0 / 0 / 0 | 8.9 / 8.8 / 8.8 | 25.6 / 274 / 274 |
| `chunks-256` | 117 / 164 / 164 | 0 / 0 / 0 | 0.0 / 0.0 / 0.0 | 0 / 0 / 0 | 8.9 / 8.8 / 8.8 | 6.6 / 298 / 298 |
| `chunks-512` | 117 / 141 / 141 | 0 / 0 / 0 | 0.0 / 0.0 / 0.0 | 0 / 0 / 0 | 8.9 / 8.8 / 8.8 | 13.2 / 275 / 275 |
| `mixed-3000` | 161 / 161 / 161 | 0 / 0 / 0 | 0.0 / 0.0 / 0.0 | 0 / 0 / 0 | 7.4 / 7.6 / 7.6 | 59.3 / 68.1 / 68.1 |
| `mixed-9000` | 131 / 138 / 138 | 0 / 0 / 0 | 4.3 / 12.1 / 12.1 | 1 / 0 / 0 | 158 / 158 / 158 | 174 / 211 / 214 |
| `mixed-12000` | 131 / 135 / 135 | 0 / 0 / 0 | 7.4 / 10.0 / 10.1 | 2 / 0 / 0 | 273 / 283 / 283 | 174 / 288 / 291 |
| `mixed-15000` | 154 / 156 / 155 | 0 / 0 / 0 | 10.4 / 16.3 / 16.4 | 1 / 0 / 0 | 481 / 502 / 481 | 19.5 / 20.5 / 20.1 |
| `burst-1` | 797 / 798 / 798 | 0 / 0 / 0 | 14.9 / 14.9 / 15.1 | 0 / 0 / 0 | 6.3 / 6.4 / 6.4 | 5.3 / 7.8 / 7.8 |
| `burst-4` | 727 / 730 / 730 | 0 / 0 / 0 | 14.9 / 15.4 / 15.1 | 0 / 0 / 0 | 17.7 / 20.9 / 20.9 | 15.7 / 13.0 / 13.0 |
| `burst-16` | 600 / 602 / 602 | 0 / 0 / 0 | 16.2 / 16.4 / 16.1 | 8 / 2 / 2 | 41.8 / 316 / 322 | 256 / 80.6 / 342 |
| `burst-16-no-cache` | 600 / 602 / 602 | 0 / 0 / 0 | 0.0 / 0.0 / 0.0 | 8 / 2 / 2 | 41.8 / 316 / 322 | 261 / 80.6 / 342 |
| `base` | 379 / 395 / 395 | 63 / 63 / 64 | 10.5 / 10.0 / 10.2 | 8 / 0 / 0 | 387 / 476 / 475 | 138 / 54.3 / 54.3 |
| `gap-240` | 1,230 / 1,157 / 1,157 | 63 / 0 / 0 | 9.9 / 42.8 / 43.2 | 0 / 0 / 0 | 9.5 / 26.0 / 26.0 | 24.1 / 54.2 / 54.2 |
| `gap-120` | 762 / 676 / 684 | 63 / 2 / 8 | 9.9 / 41.8 / 39.2 | 0 / 0 / 0 | 10.5 / 27.8 / 27.8 | 24.1 / 54.3 / 54.3 |
| `gap-60` | 421 / 434 / 434 | 63 / 54 / 56 | 9.9 / 15.0 / 14.2 | 1 / 0 / 0 | 14.3 / 81.4 / 69.9 | 24.1 / 54.3 / 54.3 |
| `gap-15` | 365 / 376 / 376 | 63 / 56 / 64 | 10.5 / 14.0 / 10.2 | 6 / 0 / 0 | 655 / 752 / 731 | 190 / 102 / 102 |
| `pool-9216` | 1,168 / 1,157 / 1,157 | 10 / 0 / 0 | 37.9 / 42.8 / 43.2 | 0 / 0 / 0 | 24.2 / 26.0 / 26.0 | 42.1 / 54.2 / 54.2 |
| `pool-10752` | 1,230 / 1,213 / 1,213 | 63 / 50 / 50 | 9.4 / 16.4 / 16.6 | 0 / 0 / 0 | 9.5 / 10.4 / 10.4 | 24.1 / 36.3 / 36.3 |
| `pool-11264` | 1,230 / 1,224 / 1,224 | 63 / 60 / 60 | 8.8 / 11.1 / 11.3 | 0 / 0 / 0 | 9.5 / 9.8 / 9.8 | 24.1 / 36.3 / 36.3 |
| `pool-12288` | 1,230 / 1,230 / 1,230 | 63 / 63 / 64 | 7.8 / 7.9 / 8.1 | 0 / 0 / 0 | 9.5 / 9.6 / 9.6 | 24.1 / 30.2 / 30.2 |
| `private-50` | 225 / 233 / 233 | 76 / 76 / 76 | 2.2 / 2.4 / 2.1 | 0 / 0 / 0 | 10.1 / 24.2 / 24.2 | 20.3 / 72.7 / 72.7 |
| `private-125` | 240 / 284 / 278 | 71 / 71 / 71 | 5.7 / 5.4 / 5.2 | 5 / 0 / 0 | 29.4 / 116 / 103 | 83.0 / 79.7 / 79.6 |
| `private-500` | 436 / 455 / 455 | 0 / 18 / 28 | 51.9 / 41.9 / 36.0 | 0 / 0 / 0 | 937 / 963 / 924 | 29.1 / 74.1 / 74.0 |
| `private-1000` | 539 / 620 / 620 | 0 / 0 / 10 | 72.0 / 75.7 / 65.1 | 10 / 1 / 1 | 1,405 / 1,702 / 1,624 | 109 / 281 / 1,213 |
| `groups-1` | 237 / 250 / 248 | 77 / 77 / 78 | 3.0 / 3.3 / 3.1 | 0 / 0 / 0 | 10.5 / 12.1 / 12.1 | 10.4 / 18.7 / 18.7 |
| `groups-2` | 234 / 245 / 245 | 75 / 75 / 76 | 4.0 / 4.3 / 4.3 | 0 / 0 / 0 | 10.4 / 12.8 / 12.5 | 24.1 / 36.2 / 36.2 |
| `groups-4` | 229 / 239 / 239 | 71 / 71 / 72 | 6.0 / 6.1 / 6.2 | 0 / 0 / 0 | 10.5 / 17.4 / 17.1 | 24.1 / 54.2 / 54.2 |
| `groups-6` | 232 / 266 / 243 | 67 / 67 / 68 | 8.0 / 8.2 / 8.3 | 0 / 0 / 0 | 12.5 / 70.9 / 53.1 | 24.1 / 54.3 / 54.3 |
| `groups-10` | 379 / 395 / 395 | 0 / 10 / 18 | 42.2 / 37.8 / 34.2 | 8 / 0 / 0 | 606 / 652 / 633 | 138 / 78.4 / 78.4 |
| `requests-1` | 2,400 / 2,400 / 2,400 | 63 / 0 / 0 | 9.9 / 42.8 / 43.2 | 0 / 0 / 0 | 6,386 / 6,602 / 6,602 | 6.1 / 6.1 / 6.1 |
| `requests-2` | 1,201 / 1,201 / 1,201 | 63 / 32 / 32 | 9.9 / 26.9 / 27.2 | 0 / 0 / 0 | 2,813 / 2,975 / 2,974 | 24.1 / 30.1 / 30.1 |
| `requests-4` | 618 / 636 / 636 | 63 / 32 / 32 | 9.9 / 26.9 / 27.2 | 0 / 0 / 0 | 1,096 / 1,289 / 1,288 | 24.1 / 78.3 / 78.3 |
| `requests-8` | 379 / 395 / 395 | 63 / 63 / 64 | 10.5 / 10.0 / 10.2 | 8 / 0 / 0 | 387 / 476 / 475 | 138 / 54.3 / 54.3 |
| `base-no-cache` | 379 / 395 / 395 | 0 / 0 / 0 | 0.0 / 0.0 / 0.0 | 8 / 0 / 0 | 666 / 690 / 690 | 156 / 78.4 / 78.4 |
| `together-1` | 214 / 214 / 214 | 0 / 0 / 0 | 35.9 / 37.5 / 36.1 | 0 / 0 / 0 | 33.7 / 33.7 / 33.7 | 31.1 / 37.3 / 37.3 |
| `together-2` | 265 / 193 / 193 | 46 / 0 / 0 | 12.1 / 14.2 / 14.2 | 0 / 0 / 0 | 37.0 / 64.6 / 64.6 | 33.2 / 68.3 / 68.3 |
| `together-4` | 276 / 176 / 176 | 70 / 0 / 0 | 0.2 / 4.6 / 4.4 | 0 / 0 / 0 | 39.4 / 126 / 126 | 37.7 / 130 / 130 |
| `together-8` | 160 / 164 / 164 | 81 / 23 / 23 | 0.0 / 0.0 / 0.0 | 0 / 0 / 0 | 46.4 / 158 / 158 | 6.4 / 38.1 / 37.6 |
| `answers-100` | 138 / 138 / 138 | 0 / 0 / 0 | 0.0 / 0.0 / 0.0 | 0 / 0 / 0 | 8.6 / 8.6 / 8.6 | 6.2 / 18.2 / 18.2 |
| `answers-200` | 288 / 425 / 290 | 0 / 0 / 0 | 2.0 / 1.9 / 2.2 | 3 / 3 / 4 | 8.6 / 8.8 / 8.6 | 319 / 284 / 331 |
| `answers-400` | 696 / 826 / 826 | 0 / 0 / 0 | 10.1 / 6.9 / 7.0 | 12 / 3 / 3 | 8.6 / 10.2 / 10.2 | 1,647 / 633 / 602 |
| `answers-800` | 1,885 / 2,419 / 2,419 | 0 / 0 / 0 | 26.8 / 16.4 / 16.4 | 27 / 3 / 3 | 8.6 / 4,882 / 4,883 | 6,594 / 6,162 / 6,137 |
| `long-first` | 807 / 1,204 / 1,206 | 0 / 0 / 0 | 14.3 / 10.1 / 10.2 | 12 / 2 / 1 | 26.1 / 27.4 / 27.4 | 2,405 / 2,855 / 2,800 |
| `long-last` | 814 / 864 / 861 | 0 / 0 / 0 | 14.0 / 10.7 / 10.8 | 12 / 2 / 2 | 26.1 / 27.4 / 27.4 | 2,178 / 2,854 / 2,811 |
| `alone` | 2,400 / 2,400 / 2,400 | 63 / 63 / 64 | 0.0 / 0.0 / 0.0 | 0 / 0 / 0 | 6,386 / 6,386 / 6,386 | 6.1 / 6.1 / 6.1 |

The other cells, each with one number in a field. Empty slots are in percent of the slots in
use:

| cell | steps | hits | evicted | preempted | empty | TTFT p50 | longest gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `chunks-4096@1+mixed` | 117 | 0 | 0.0 | 0 | 0.0 | 8.9 | 94.5 |
| `chunks-4096@16+mixed` | 117 | 0 | 0.0 | 0 | 0.9 | 8.9 | 94.8 |
| `chunks-1024@1+mixed` | 117 | 0 | 0.0 | 0 | 0.0 | 8.9 | 25.6 |
| `chunks-1024@16+mixed` | 117 | 0 | 0.0 | 0 | 1.0 | 8.9 | 25.6 |
| `chunks-256@1+mixed` | 117 | 0 | 0.0 | 0 | 0.0 | 8.9 | 6.6 |
| `chunks-256@16+mixed` | 118 | 0 | 0.0 | 0 | 0.8 | 15.0 | 6.6 |
| `chunks-512@1+mixed` | 117 | 0 | 0.0 | 0 | 0.0 | 8.9 | 13.0 |
| `chunks-512@16+mixed` | 117 | 0 | 0.0 | 0 | 1.0 | 8.9 | 13.0 |
| `mixed-12000@1+mixed` | 131 | 0 | 10.1 | 0 | 0.0 | 279 | 174 |
| `mixed-12000@16+mixed` | 131 | 0 | 10.1 | 0 | 0.4 | 277 | 174 |
| `base@4` | 395 | 64 | 10.2 | 0 | 0.1 | 475 | 54.3 |
| `base@64` | 395 | 36 | 23.7 | 0 | 2.4 | 550 | 54.3 |
| `base@128` | 395 | 34 | 25.2 | 0 | 4.5 | 560 | 54.3 |
| `base@256` | 413 | 26 | 33.3 | 5 | 8.4 | 614 | 1,496 |
| `base@1+mixed` | 383 | 64 | 10.2 | 0 | 0.0 | 424 | 29.0 |
| `base@16+mixed` | 383 | 63 | 10.0 | 0 | 0.6 | 425 | 29.2 |
| `waves@64` | 42 | 12 | 1.5 | 3 | 16.5 | 73.4 | 138 |
| `alone@4` | 2,400 | 64 | 0.0 | 0 | 0.1 | 6,386 | 6.1 |
| `alone@64` | 2,400 | 61 | 0.0 | 0 | 2.4 | 6,386 | 6.1 |
| `alone-chunks@16` | 2,416 | 63 | 0.0 | 0 | 0.6 | 6,400 | 6.1 |
| `alone-sessions@16` | 640 | 72 | 0.0 | 0 | 0.6 | 10.7 | 10.7 |

## Formulas

- The time of a step is that of the study of vLLM: kernels at 0.7 of the envelope, and the
  writes of every layer at 0.7 of its memory bandwidth, each in whole nanoseconds a layer.
- For every cell `written_tokens + found_tokens - lost_tokens` is `tokens_at_the_end`, which
  the workload alone gives: the tokens of all prompts and of all outputs but the last ones.
  What two requests compute twice counts for both of them.
- A request can start if its prompt, all its outputs and one more page fit beside what is
  spoken for: what the running requests may still say, times a share. The share starts at 0.7,
  falls a little in every step that decodes, down to 0.098, and a retraction sets it anew.

## Family E: what the engine does, and when

- `E1`: every step computes the tokens of `schedule_sha256`: step, start, request, tokens
  computed before, new tokens.
- `E2`: every step starts and ends at the picosecond of `times_sha256`.
- `E3`: after every schedule the runtime's pool has the live and the reclaimable pages of
  `pool_sha256`.
- `E4`: the stream has the operations of `operations_sha256`, in this order, each with its
  epoch, action, request, pages, first and last token, references and cause. `operations`
  counts them by action and cause, and `computed_twice` counts the tokens that a request
  computed although the tree had them by then.
- `E5`: the statistics have every field of `statistics`, exactly.
- `E6`: their rows of single requests hash to `requests_sha256`.
- `E7`: the tokens add up to `tokens_at_the_end`.

## Family L: what the layers do

- `L1`: in every layer the writes and reads hash to `accesses_sha256`: step, action, request,
  pages, first and last token, bytes. All writes of a step come first, then its reads.
- `L2`: every operation names the pool, the type of its elements, its request unless it is an
  eviction, and the step to which it belongs. The accesses name their layer too.

## Family V: what SGLang counts itself

- `V1`: the statistics of its prefill batches have `hit_tokens` and `prefill_tokens`, first for
  requests that start and then for those that start again. `prefill_tokens` are in whole pages.
- `V2`: its cache reports `evicted_tokens` in `evicted_nodes` evictions.
- `V3`: with every answer SGLang says how many tokens of the prompt it found and how often it
  retracted the request. These hash to the engine's `requests_sha256`.

## Family I: a second look at SGLang's own objects

A witness that shares no code with the observer patches SGLang's classes before the scheduler
exists. It replays the operations of the stream with a page table of its own.

- `I1`: after every pass and after every step, for every cell: the free pages are those of the
  allocator; the pages that nobody uses are those of the tree's nodes without a lock; a page
  of the tree has as many users as its node has locks, and any other page has one; and each
  request has the pages in its row of the request pool, in this order.
- `I2`: the pages that the allocator gives out are those of the `ALLOCATE` operations, in the
  same order. Each call that gives pages back is one `FREE` or one `EVICT`, also with the same
  pages in the same order, and there are no other ones.
- `I3`: there are as many `RECOMPUTE` operations as retractions, for the same requests and the
  same numbers of tokens.

## Family D: beside the stream of vLLM

The cells of `same_stream` and `same_requests` also run in a live vLLM engine with its own KV
observer. vLLM calls a block without a hash `unhashed-block-discard` where SGLang has a page
that is not full, `partial-page-discard`. Within an epoch vLLM gives one request all it needs
before it looks at the next one, and SGLang looks all of them up first. Here both streams are
in the order of `in_one_order`: first what requests give back, then what they get.

- `D1`: in the cells of `same_stream` both streams are the same, operation for operation and
  field for field, with the same pages and epochs. So are the accesses of the layers and the
  times of the steps.
- `D2`: in the cells of `same_requests` the engines take their steps in another order or evict
  other pages, but for every request the sums of pages and tokens over its operations of each
  kind are the same, and so are the spans that its steps write and read.

## Family W: what vLLM does in the new cells

- `W1`: in every cell of `vllm_cells` the live vLLM engine has the schedule, the times, the
  pool, the statistics and its own metrics that the frozen model of its study predicts.

## Family O: what does not change

- `O1`: for each of `off_path_cells` three runs give the same step records, step times and
  answers, and the same rows of `SIMLLM_SGLANG_ORACLE_CAPTURE`, byte for byte except for the
  path of their own file: the packages of `baseline_commit`, today's packages, and today's
  packages with the KV service. The first two get the time of a step from a sink without a KV
  pool.
- `O2`: the program in `landed_study`, which runs all 45 cells of the study of vLLM and the
  older study of the KV cache again, still finds its published results.

## Family R: what is refused

- `R1`: every entry of `refusals`, with a message that says why. The last one is a page that
  leaves the free list of the allocator without the scheduler; the run stops after this step.

## Family X: wrong streams

- `X1`: every entry of `mutations`. Each takes the operations of a step of `mutation_cell`,
  changes one thing and gives them to the ledger. The ledger refuses the step and stays as it
  was.

## Family P: what the observer costs

- `P1`: over all cells the observer takes at most a tenth of the processor time of the step
  sink.

## Controls

- `C1`: three wrong models would give other operations in the cells of `cells_that_notice`, and
  the same in all others. `newest_first` evicts first what was looked up last, `takes_the_last`
  retracts the request that joined the others last, as vLLM does, and `by_pages` evicts no more
  pages than it needs, as vLLM does. In each of these cells the stream of the engine is the
  one of `predict.py` and not the one of the wrong model.
- `C2`: the ledger of `baseline_commit` refuses the stream of `waves@64` at the step in which
  request `w07` is retracted, and today's ledger takes it.
