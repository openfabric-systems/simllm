# What a live vLLM engine does with its KV cache v1 expectations (CORE-3)

Frozen before the feature exists in the repository and before the first scored run.
The numbers live in `expectations.json`, and `predict.py` computes all of them again.
This page says what they mean, what was already known, and what would refute them.
No number here calibrates anything (`calibration_claim: false`).

## Scope

The study `kv_cache_strategies` followed a KV cache through hits, evictions and preemptions
with a small policy of its own. CORE-3 asks for the same from the live engine and for more
cases: tenants whose system prompts compete for the cache, conversations of several turns,
prompts that are computed in pieces, short requests beside a long one, and bursts. It asks
for sweeps, and for numbers that nobody reports today. Two changes make that possible.

**The tokens that a preemption costs.** When the pool runs out of blocks, vLLM takes all
blocks from one request and lets it start again. The operation `RECOMPUTE` says how many
tokens the request had. Today the KV ledger adds this number to a counter, and that is all.
The architecture contract wants it lowered to compute and a KV write. In a live engine this
work is in the graph already: the scheduler gives the request the lost tokens once more, so
a later step has them in its kernels and in the KV writes of its layers. A second charge at
the `RECOMPUTE` would count them twice. What is missing is the link between the two. So the
ledger now remembers which tokens a request has lost. Each later write says how many of its
tokens were lost before, each prefix hit how many it gives back, and what neither of them
has brought back stays missing. A `RECOMPUTE` itself moves no bytes and takes no time.

**Statistics over time.** An optional object at the step sink follows the pool from step to
step and reports what the next section defines. It decides nothing and changes no time.

Not in scope: SGLang (the other half of CORE-3), more than one rank, asynchronous
scheduling, speculative decoding, swaps and transfers.

## The statistics

A step's blocks and tokens count from its start, because the scheduler gives them out before
the model runs. A finished request gives its blocks back when its last step ends, although
the observer reports it with the next step. All other operations of a scheduler pass happen
when the step of that pass starts.

| field | meaning |
| --- | --- |
| `started_at_ps`, `ended_at_ps` | the start of the first step and the end of the last one |
| `live_block_ps` | blocks in use, summed over the time between these two |
| `cached_block_ps` | the same for the blocks that nobody uses but that hold a cached text |
| `live_token_ps` | the same for the tokens in the blocks in use |
| `peak_live_blocks` | the largest number of blocks in use |
| `peak_empty_slots` | the largest number of token slots in them that hold nothing |
| `fragmentation` | the share of empty slots, `1 - live_token_ps / (live_block_ps * block_tokens)` |
| `evicted_blocks` | the cached blocks that were given to another text |
| `eviction_age_ps` | from the last release of an evicted block to its eviction |
| `eviction_idle_ps` | from its last allocation or hit to its eviction |
| `eviction_lifetime_ps` | from its allocation to its eviction |
| `written_tokens`, `found_tokens` | the tokens that steps computed and those that requests found in the cache |
| `preemptions`, `lost_tokens` | how often a request lost its blocks, and the tokens it had then |
| `rewritten_tokens`, `refound_tokens`, `missing_tokens` | the lost tokens that were computed again, that the cache still had, and that are not back |
| `refusals` | how often the pool refused blocks to a waiting request |
| `blocked_ps` | the time in which at least one request waited for blocks |
| `capacity_wait_ps` | how long a request waited for blocks, for those that did |
| `ttft_ps` | from the arrival of a request to its first token |
| `tpot_ps` | the mean time between its tokens, as an exact fraction |
| `inter_token_ps` | every single time between two tokens of a request |

The peaks leave out states that last no time. A request waits for blocks from the pass that
refuses or preempts it to the pass that gives it blocks. The last fields are tails: the
count, `p50`, `p90`, `p99` and the maximum, by nearest rank and without interpolation, and
`null` without values. The report also has one row for every request: `ttft_ps`, `tpot_ps`,
the longest time between two tokens, its preemptions and lost tokens, its wait after a
refusal and after a preemption, and `recompute_ps`. That is the time from the pass that
takes the request back to the end of the step that computes its last lost token again, or to
the pass that preempts it once more, and zero if the cache had them all.

`eviction_idle_ps` is what vLLM calls idle before evict. It includes the time in which a
request still used the block. `eviction_age_ps` does not, so it says how long the cache kept
a text that nobody used.

## What was known before this freeze

These runs used the unmodified repository at `baseline_commit` and vLLM 0.27.1. Nothing of
them is scored as a prediction.

- The rules of vLLM's scheduler, its block pool and its metrics. They were read in the
  source, and `predict.py` is a small model of the first two.
- Twelve pilot cells with other prompts, pools and arrivals than the ones below, in the live
  engine. The first comparison showed that a step's time is cut to whole nanoseconds in every
  layer, which `predict.py` had missed. With that, it had every step right to the picosecond,
  the pool after every schedule, and everything that vLLM measures itself.
- In four of these pilots, that the observer's stream has the predicted number of refusals,
  evictions, tokens found and tokens lost, and that a release from before a pass can be told
  from one of the pass by its epoch.

Prospective, that is never run in any form before this freeze: every cell below in the
engine, and everything about the lost tokens and the statistics, which do not exist yet.

## Fatal guards

A failed guard voids the run; it is not a score.

- `G1`: this freeze commit is a strict ancestor of `HEAD`, it touches only
  `examples/vllm_kv_lifecycle_cases_v1`, its three files still carry the LF SHA-256 they had
  in it, and the scored tree is clean.
- `G2`: every file in `locked_files_lf_sha256` keeps its digest. The list holds the kernels,
  the roofline and the step types, on which all times rest.
- `G3`: vLLM is version 0.27.1 with the sources in `engine_sources_sha256`.
- `G4`: the old packages come from `baseline_commit`.

## The cells

A cell is a workload and an engine: a block size, a pool, a budget of tokens per step and a
limit of requests. A request arrives at a fixed time, or a think time after the answer to the
turn before it. The engine is vLLM's own with the simulated worker, whose KV reads and writes
are served layer by layer. Every engine returns the same fixed token. The conversations use
Qwen3-8B on the A100 envelope. All other cells use Qwen2.5-7B-Instruct, `mixed-*` on the H200
envelope, `burst-*` on the B100 and the rest on the H100. Both models have their published
configurations.

The pools are small. They hold 4,096 to 16,384 tokens, which is between 0.1 and 5 percent of
what fits beside these models in a real GPU. So pressure shows up within seconds of simulated
time, and the ratios between the cells are what to look at.

Times are in milliseconds, hits in percent of the tokens of all prompts, and empty slots in
percent of the slots in use. The last column is the longest time between two tokens of a
request.

| cell | steps | hits | evicted | preempted | empty | TTFT p50 | TTFT p99 | longest gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tenants-6` | 144 | 73 | 0 | 0 | 0.2 | 6.1 | 41.1 | 6.1 |
| `tenants-8` | 192 | 56 | 825 | 0 | 0.2 | 10.4 | 41.1 | 6.1 |
| `tenants-10` | 240 | 0 | 4,257 | 0 | 0.2 | 41.1 | 41.1 | 6.1 |
| `tenants-popular` | 240 | 46 | 1,825 | 0 | 0.2 | 41.1 | 41.1 | 6.1 |
| `sessions-8` | 552 | 72 | 0 | 0 | 0.6 | 11.7 | 75.1 | 66.7 |
| `sessions-12` | 831 | 72 | 42 | 0 | 0.6 | 13.3 | 75.8 | 66.7 |
| `sessions-13` | 839 | 53 | 843 | 0 | 0.6 | 21.4 | 98.8 | 90.9 |
| `sessions-14` | 841 | 33 | 1,829 | 0 | 0.6 | 69.2 | 120 | 90.9 |
| `sessions-16` | 826 | 4 | 3,654 | 0 | 0.6 | 82.8 | 218 | 182 |
| `chunks-off` | 117 | 0 | 0 | 0 | 0.7 | 8.9 | 273 | 268 |
| `chunks-4096` | 117 | 0 | 0 | 0 | 1.0 | 8.9 | 273 | 94.5 |
| `chunks-1024` | 117 | 0 | 0 | 0 | 1.0 | 8.9 | 274 | 25.6 |
| `chunks-256` | 117 | 0 | 0 | 0 | 0.8 | 8.9 | 304 | 6.6 |
| `chunks-limit-512` | 117 | 0 | 0 | 0 | 0.9 | 8.9 | 276 | 13.2 |
| `mixed-3000` | 161 | 0 | 0 | 0 | 0.5 | 7.4 | 174 | 59.3 |
| `mixed-9000` | 131 | 0 | 267 | 1 | 0.4 | 158 | 414 | 174 |
| `mixed-12000` | 131 | 0 | 460 | 2 | 0.4 | 273 | 629 | 174 |
| `mixed-15000` | 154 | 0 | 647 | 1 | 0.5 | 481 | 851 | 19.5 |
| `burst-1` | 797 | 0 | 929 | 0 | 1.4 | 6.3 | 7.7 | 5.3 |
| `burst-4` | 727 | 0 | 931 | 0 | 1.4 | 17.7 | 52.0 | 15.7 |
| `burst-16` | 600 | 0 | 1,014 | 8 | 1.5 | 41.8 | 593 | 256 |
| `burst-16-no-cache` | 600 | 0 | 0 | 8 | 1.5 | 41.8 | 609 | 261 |
| `base` | 379 | 63 | 655 | 8 | 0.6 | 387 | 1,030 | 138 |
| `block-4` | 376 | 64 | 2,700 | 12 | 0.1 | 353 | 1,004 | 106 |
| `block-64` | 379 | 61 | 180 | 2 | 2.4 | 403 | 1,004 | 190 |
| `block-128` | 379 | 48 | 147 | 2 | 4.6 | 450 | 1,128 | 198 |
| `block-256` | 379 | 20 | 130 | 2 | 8.8 | 550 | 1,394 | 210 |
| `gap-240` | 1,230 | 63 | 617 | 0 | 0.6 | 9.5 | 29.7 | 24.1 |
| `gap-120` | 762 | 63 | 618 | 0 | 0.6 | 10.5 | 30.3 | 24.1 |
| `gap-60` | 421 | 63 | 618 | 1 | 0.6 | 14.3 | 107 | 24.1 |
| `gap-15` | 365 | 63 | 659 | 6 | 0.6 | 655 | 1,565 | 190 |
| `private-50` | 225 | 76 | 139 | 0 | 1.0 | 10.1 | 35.8 | 20.3 |
| `private-125` | 240 | 71 | 355 | 5 | 0.8 | 29.4 | 123 | 83.0 |
| `private-500` | 436 | 0 | 3,243 | 0 | 0.5 | 937 | 2,116 | 29.1 |
| `private-1000` | 539 | 0 | 4,497 | 10 | 0.4 | 1,405 | 3,219 | 109 |
| `groups-1` | 237 | 77 | 187 | 0 | 2.0 | 10.5 | 33.8 | 10.4 |
| `groups-2` | 234 | 75 | 249 | 0 | 1.6 | 10.4 | 43.7 | 24.1 |
| `groups-4` | 229 | 71 | 373 | 0 | 1.2 | 10.5 | 43.7 | 24.1 |
| `groups-6` | 232 | 67 | 497 | 0 | 0.9 | 12.5 | 68.3 | 24.1 |
| `groups-10` | 379 | 0 | 2,639 | 8 | 0.6 | 606 | 1,614 | 138 |
| `requests-1` | 2,400 | 63 | 617 | 0 | 0.6 | 6,386 | 13,181 | 6.1 |
| `requests-2` | 1,201 | 63 | 618 | 0 | 0.6 | 2,813 | 5,954 | 24.1 |
| `requests-4` | 618 | 63 | 619 | 0 | 0.6 | 1,096 | 2,432 | 24.1 |
| `requests-8` | 379 | 63 | 655 | 8 | 0.6 | 387 | 1,030 | 138 |
| `base-no-cache` | 379 | 0 | 0 | 8 | 0.6 | 666 | 1,776 | 156 |

- `tenants-N`: N tenants take turns, each with a system prompt of 2,048 tokens. The pool has
  room for seven of them. In `tenants-popular` one of ten tenants sends every other request.
- `sessions-N`: N conversations of four turns, three seconds between an answer and the next
  question.
- `chunks-*`: a prompt of 12,000 tokens arrives beside six requests that are decoding. It is
  computed at once, in pieces that fill a budget of 4,096, 1,024 or 256 tokens, or in pieces
  of 512.
- `mixed-N`: a prompt of N tokens among six requests with 1,500 and sixteen with 120.
- `burst-N`: 32 requests at the same mean rate, one at a time or N at once.
- `base` and what follows: 40 requests at random times, 30 ms apart in the mean, with 1,000
  tokens from one of 8 groups and 250 of their own, and 60 tokens of output. The pool holds
  10,240 tokens. Each later cell changes one thing: the size of a block, the mean gap in
  milliseconds, the private tokens, the number of groups, or the limit of requests.

## Formulas

- With `b` bytes per token and layer and `W` bits per second, 0.7 of the envelope's memory
  bandwidth, a layer writes `n` new tokens of a request in `ceil(8 n b 10^12 / W)` ps.
- The kernels of a step take the longer of two times: its operations at 0.7 of the peak rate,
  or the bytes of the weights and of all contexts at 0.7 of the memory bandwidth. The layers
  share this time equally, each in whole nanoseconds. The writes of all layers come on top.
- For every cell `written_tokens + found_tokens - lost_tokens` is `tokens_at_the_end`, which
  the workload alone gives: the tokens of all prompts and of all outputs but the last ones.
- `lost_tokens = rewritten_tokens + refound_tokens + missing_tokens`, and nothing is missing
  when every request has finished.

## Family S: what the engine does, and when

- `S1`: every step computes the tokens of `schedule_sha256`: step, start, request, tokens
  computed before, new tokens.
- `S2`: every step starts and ends at the picosecond of `times_sha256`.
- `S3`: after every schedule the runtime's pool has the live and the reclaimable blocks of
  `pool_sha256`.

## Family M: the statistics

- `M1`: the report has every field of `statistics`, exactly.
- `M2`: its rows of single requests hash to `requests_sha256`.
- `M3`: the tokens add up to `tokens_at_the_end`.

## Family V: what vLLM measures itself

vLLM has metrics for its requests and, with `--kv-cache-metrics`, for its evictions. They
read a clock, and in this study that is the simulated one.

- `V1`: `eviction_lifetime_ps`, `eviction_idle_ps`, `ttft_ps`, `tpot_ps`, `inter_token_ps`,
  `evicted_blocks` and `preemptions` of the report equal the ones from vLLM's metrics. Its
  eviction events count only where the block was still in the cache; vLLM also reports blocks
  that never were.
- `V2`: all of these events, with their lifetime, idle time and reuse gaps, hash to
  `eviction_events_sha256`, and `eviction_events` and `events_of_blocks_never_cached` are
  their numbers.
- `V3`: vLLM's prefix cache statistics count the requests, tokens and hits in `admitted` and
  `admitted_after_preemption`, and all hits together are `found_tokens`.
- `V4`: its usage of the cache after every step gives the blocks of `used_blocks_sha256`.

## Family R: lost tokens

- `R1`: in every step the runtime's report marks as many written tokens as lost before as
  `rewritten_sha256` says.
- `R2`: the writes of the layers mark the bytes of `rewritten_bytes_sha256`, which are these
  tokens times the bytes of a token in all layers.
- `R3`: the lost tokens add up as above, in the ledger and in the statistics.
- `R4`: every `RECOMPUTE` moves no bytes and takes no time.

## Family U: what does not change

- `U1`: for each of `unchanged_cells` the packages of `baseline_commit`, today's packages
  without statistics and today's packages with them give the same bytes: the step records,
  the results, the runtime's reports and its KV reports in their printed form.
- `U2`: `kv_cache_strategies` writes a `results.json` with the digest under `landed_study`.

## Family X: what is refused

- `X1`: every entry of `refusals`.
- `X2`: every entry of `mutations`. Each takes the operations of a step of `mutation_cell` in
  which a request is preempted, changes one thing and gives them to the ledger. The ledger
  refuses the step and stays as it was.

## Family P: what the statistics cost

- `P1`: over all cells the statistics take at most a tenth of the processor time of the step
  sink.

## Controls

- `C1`: a pool that evicts first what came back last would have other statistics in the cells
  under `newest_first`. Compared with those, the report of each of them fails.
- `C2`: a second object gets the same operations without their epochs, so it takes every
  release for one of the current pass. Its report hashes to
  `statistics_with_late_releases_sha256` in every cell. It differs from the right one in the
  cells under `late_releases`, in which the engine sometimes has nothing to do, and in no
  other.
