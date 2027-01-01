# What a live vLLM engine does with its KV cache v1 results (CORE-3)

## Verdict

**PASS (first scored run, `calibration_claim: false`).** The run scored commit
`8e9f2971946c774b64d4298ac8610d749fb2aedd` against the expectations frozen in
`cab0bd9886a7ff5d75d787ead873a7554aeb24e8` (`expectations.json` LF SHA-256
`cbfee9c0f9cf12501a69074b8dc8e2e8f6f23a49e6032dec50a56b7347d1fb8e`,
`expectations.md` LF SHA-256
`9d5ebc0ba75b12211cbc4badcf56a03ee504797645c85b8b323e0f43ad2717df`,
`predict.py` LF SHA-256
`e36bdc9396b8def31a7deece0d321f55f8b9a48fe8cebfc7822f4acaed99f8b1`). All
`4/4` fatal guards held, and all `19/19` families and `2/2` controls passed. `results.json`
has the SHA-256 `a5df4b80d920dedf2f92f1db7c42db8880e22dd234870842872d727d21dec8f1`.

What the study means:

- A simulated run of the live vLLM engine now tells what somebody who runs such a server
  wants to know about its KV cache: how much of the prompts it had, how long an evicted text
  had been unused, how long requests waited for blocks, and what all of this does to TTFT and
  TPOT. In 45 cells with 20,989 steps these are the numbers that a small model of the engine
  predicted, to the picosecond. Where vLLM has a metric of its own, it gives the same.
- A preemption has a price now. The 92 preemptions of the study took 106,663 tokens from
  their requests. The cache still had 82,928 of them, and 23,735 were computed again. In the
  two cells without a cache it was all of them.
- A cache that is a little too small is worth little. With room for seven system prompts, the
  engine finds 73 percent of all prompt tokens for six tenants and none for ten. With room for
  about twelve conversations it finds 72 percent for twelve and 4 percent for sixteen.
- One of vLLM's metrics does not show a cache that has no room left. In `base` half of the
  evicted blocks went to another request in the moment in which they came back. The idle time
  that vLLM reports for an evicted block is 386 ms there, in the median.
- A run without the statistics keeps every byte of its outputs, and so does a run with them.

## Prefixes that compete

`Found` is the percentage of all prompt tokens that were in the cache. `Unused for` is the
time from the last release of an evicted block to its eviction, in the median. This time, the
time to first token (TTFT) and later the longest time between two tokens of a request
(`Longest gap`) are in milliseconds:

| Cell | Found | Evicted | Unused for | TTFT p50 | TTFT p99 |
|---|---:|---:|---:|---:|---:|
| `tenants-6` | 73 | 0 | - | 6.1 | 41.1 |
| `tenants-8` | 56 | 825 | 1,359 | 10.4 | 41.1 |
| `tenants-10` | 0 | 4,257 | 1,529 | 41.1 | 41.1 |
| `tenants-popular` | 46 | 1,825 | 2,729 | 41.1 | 41.1 |
| `sessions-8` | 72 | 0 | - | 11.7 | 75.1 |
| `sessions-12` | 72 | 42 | 1,951 | 13.3 | 75.8 |
| `sessions-13` | 53 | 843 | 2,804 | 21.4 | 98.8 |
| `sessions-14` | 33 | 1,829 | 2,594 | 69.2 | 120 |
| `sessions-16` | 4 | 3,654 | 2,401 | 82.8 | 218 |

Tenants that take turns are the worst case for a cache that evicts what was unused for
longest: it drops each prompt shortly before it is needed. If one of ten tenants sends every
other request, its prompt stays, and nearly half of all tokens are found.

## Long prompts and bursts

`In use` is the average share of the pool that requests hold, and `Waiting` the share of the
time in which at least one request waits for blocks, both in percent:

| Cell | In use | Waiting | Preempted | TTFT p50 | TTFT p99 | Longest gap |
|---|---:|---:|---:|---:|---:|---:|
| `chunks-off` | 33 | 0 | 0 | 8.9 | 273 | 268 |
| `chunks-4096` | 27 | 0 | 0 | 8.9 | 273 | 94.5 |
| `chunks-1024` | 26 | 0 | 0 | 8.9 | 274 | 25.6 |
| `chunks-256` | 30 | 0 | 0 | 8.9 | 304 | 6.6 |
| `chunks-limit-512` | 27 | 0 | 0 | 8.9 | 276 | 13.2 |
| `mixed-3000` | 40 | 0 | 0 | 7.4 | 174 | 59.3 |
| `mixed-9000` | 56 | 30 | 1 | 158 | 414 | 174 |
| `mixed-12000` | 57 | 48 | 2 | 273 | 629 | 174 |
| `mixed-15000` | 53 | 59 | 1 | 481 | 851 | 19.5 |
| `burst-1` | 55 | 0 | 0 | 6.3 | 7.7 | 5.3 |
| `burst-4` | 61 | 16 | 0 | 17.7 | 52.0 | 15.7 |
| `burst-16` | 70 | 65 | 8 | 41.8 | 593 | 256 |
| `burst-16-no-cache` | 71 | 66 | 8 | 41.8 | 609 | 261 |

- A prompt of 12,000 tokens stops the six requests beside it for 268 ms if it is computed at
  once. In pieces of 1,024 tokens they wait for 25.6 ms at most, and the first token of the
  long prompt, which is the p99 here, comes 1.4 ms later. Pieces of 256 delay it by 32 ms.
- One long prompt also takes the room of the short ones. The median request has its first
  token after 7.4 ms beside a prompt of 3,000 tokens, and after 481 ms beside one of 15,000.
- The same 32 requests need at most 7.7 ms for their first token if they come one by one, and
  up to 593 ms if sixteen come at once. The pool has room for about half of those, and eight
  requests lose their blocks on the way.

## One change at a time

All of these cells change one thing in `base`. `Empty` is the percentage of token slots in the
blocks in use that hold nothing. `Lost` and `Computed again` count the tokens of the preempted
requests:

| Cell | Found | Empty | Waiting | Preempted | Lost | Computed again | TTFT p50 | TTFT p99 | Longest gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | 63 | 0.6 | 74 | 8 | 10,061 | 653 | 387 | 1,030 | 138 |
| `base-no-cache` | 0 | 0.6 | 80 | 8 | 10,061 | 10,061 | 666 | 1,776 | 156 |
| `block-4` | 64 | 0.1 | 74 | 12 | 15,097 | 729 | 353 | 1,004 | 106 |
| `block-64` | 61 | 2.4 | 74 | 2 | 2,504 | 712 | 403 | 1,004 | 190 |
| `block-128` | 48 | 4.6 | 75 | 2 | 2,504 | 1,480 | 450 | 1,128 | 198 |
| `block-256` | 20 | 8.8 | 77 | 2 | 2,533 | 1,509 | 550 | 1,394 | 210 |
| `gap-240` | 63 | 0.6 | 0 | 0 | 0 | 0 | 9.5 | 29.7 | 24.1 |
| `gap-120` | 63 | 0.6 | 0 | 0 | 0 | 0 | 10.5 | 30.3 | 24.1 |
| `gap-60` | 63 | 0.6 | 11 | 1 | 1,250 | 2 | 14.3 | 107 | 24.1 |
| `gap-15` | 63 | 0.6 | 78 | 6 | 7,588 | 676 | 655 | 1,565 | 190 |
| `private-50` | 76 | 1.0 | 0 | 0 | 0 | 0 | 10.1 | 35.8 | 20.3 |
| `private-125` | 71 | 0.8 | 37 | 5 | 5,643 | 331 | 29.4 | 123 | 83.0 |
| `private-500` | 0 | 0.5 | 82 | 0 | 0 | 0 | 937 | 2,116 | 29.1 |
| `private-1000` | 0 | 0.4 | 86 | 10 | 20,210 | 306 | 1,405 | 3,219 | 109 |
| `groups-1` | 77 | 2.0 | 0 | 0 | 0 | 0 | 10.5 | 33.8 | 10.4 |
| `groups-2` | 75 | 1.6 | 0 | 0 | 0 | 0 | 10.4 | 43.7 | 24.1 |
| `groups-4` | 71 | 1.2 | 0 | 0 | 0 | 0 | 10.5 | 43.7 | 24.1 |
| `groups-6` | 67 | 0.9 | 13 | 0 | 0 | 0 | 12.5 | 68.3 | 24.1 |
| `groups-10` | 0 | 0.6 | 79 | 8 | 10,061 | 653 | 606 | 1,614 | 138 |
| `requests-1` | 63 | 0.6 | 0 | 0 | 0 | 0 | 6,386 | 13,181 | 6.1 |
| `requests-2` | 63 | 0.6 | 0 | 0 | 0 | 0 | 2,813 | 5,954 | 24.1 |
| `requests-4` | 63 | 0.6 | 0 | 0 | 0 | 0 | 1,096 | 2,432 | 24.1 |
| `requests-8` | 63 | 0.6 | 54 | 8 | 10,061 | 653 | 387 | 1,030 | 138 |

- The edge is between a mean gap of 60 ms, where the median request has its first token after
  14.3 ms, and the 30 ms of `base`, where it takes 387 ms and somebody waits for blocks in
  three quarters of the time.
- Large blocks waste room twice. In blocks of 256 tokens 8.8 percent of the slots in use are
  empty, and only the 768 tokens in the full blocks of a shared text of 1,000 can be found
  again. The engine finds 20 percent of all tokens and not 63.
- The more groups share the pool, the less is found. The shared texts of ten groups alone
  would nearly fill it, and nothing is found any more.
- A limit of 8 requests gives the same schedule as the 16 of `base`: the pool is the limit
  there. With fewer requests at once nobody waits for blocks, and everybody waits for a place.

## What vLLM's own metrics leave out

- Its time of a block from its last use to its eviction counts from the last allocation or
  hit. A request that decodes for a second uses its blocks all the time, and this second is
  in the metric. `eviction_idle_ps` is the same number, and `eviction_age_ps` counts from the
  last release.
- Of its 39,915 eviction events here, 1,380 are about blocks that never were in the cache,
  such as the half full last block of a request.

## The checks

| Check | What the run found |
|---|---|
| `G1` | the freeze is an ancestor of the scored commit and has only the three frozen files, which are unchanged; the tree was clean |
| `G2` | the kernels, the roofline and the step types are the ones of the freeze |
| `G3` | all 61 engines are vLLM 0.27.1 with the sources of the freeze |
| `G4` | the old packages come from `fa4b6a25`, before the freeze and without the feature |
| `S1` | in 45 cells every step computes the predicted tokens of the predicted requests |
| `S2` | every step starts and ends at the predicted picosecond |
| `S3` | after every schedule the runtime's pool has the predicted live and reclaimable blocks |
| `M1` | every field of the statistics is the frozen one in every cell |
| `M2` | so are the rows of all 1,563 requests |
| `M3` | the tokens add up to what the workload alone gives |
| `V1` | vLLM's own metrics give the same evictions, preemptions and tails |
| `V2` | its 39,915 eviction events are the predicted ones, with their lifetimes, idle times and reuse gaps |
| `V3` | its prefix cache statistics count the same requests, tokens and hits |
| `V4` | its usage of the cache is the predicted one after every step |
| `R1` | every step marks the predicted number of written tokens as lost before |
| `R2` | the writes of its layers mark the bytes of these tokens |
| `R3` | 106,663 lost tokens are 23,735 computed again and 82,928 found again, and none is missing |
| `R4` | the 92 recomputes move no bytes and take no time |
| `U1` | in eight cells the old packages, today's without the statistics and today's with them give the same bytes |
| `U2` | `kv_cache_strategies` writes its published file |
| `X1` | all six misuses of the statistics are refused for the right reason |
| `X2` | the ledger refuses all five wrong recomputes and stays as it was |
| `P1` | the statistics take 0.8 percent of the processor time of the step sink, and 1.9 percent in the cell where it is most |
| `C1` | a pool that evicts first what came back last has other statistics in 42 cells, and the report of each of them fails against those |
| `C2` | without the epochs the statistics are wrong in 13 cells, the ones in which the engine sometimes has nothing to do, and right in the others |

## What it does not show

- The times come from a roofline of a GPU and not from a measurement. They are good for a
  comparison of the cells. The time that vLLM itself needs for a step is not in them.
- The pools are small, 4,096 to 16,384 tokens, so that they fill up within seconds of
  simulated time.
- Every engine returns the same token, and a request has a fixed number of them.
- It is one worker on one GPU with synchronous scheduling, without speculative decoding,
  swaps and KV connectors (VLLM-58, VLLM-45).
- SGLang keeps its cache in another way and takes other requests back. Its cases are open
  (CORE-3, SGL-9).

## What ran before

[The frozen page](expectations.md) lists what was known before the freeze. After it, and
before the scored run:

- The tests of the change ran while it was written.
- The twelve pilot cells of the frozen page ran again with the new code, and four of them with
  the old packages and without the statistics too, as in `U1`.
- The study program ran on the pilot cells. All families and both controls passed, and the
  guard `G1`, which asks for the freeze, failed as it has to there.
- 89 single changes were made in copies of its outputs, and the study program noticed each of
  them in the right family.

No cell of the frozen page ran in the engine before the scored run.

## How to run it again

The study needs this repository with its history and an environment with vLLM 0.27.1. It
uses no GPU. It starts 61 engines, eight at a time, and takes about ten minutes:

```bash
python examples/vllm_kv_lifecycle_cases_v1/run_study.py \
  --output-root <new folder outside the repository> \
  --vllm-python <the python of the environment with vLLM> --check
```

`python examples/vllm_kv_lifecycle_cases_v1/predict.py` computes the frozen numbers again in
15 seconds. It needs neither vLLM nor the packages of this repository.

The command gives these results at commit `656dd077d9bed810567d58c2db8c31b0f4454145`. Guard
`G2` compares the files that the freeze lists with those of the tree, so on later code the
study ends as VOID once one of them has changed, even where its numbers are the same.
