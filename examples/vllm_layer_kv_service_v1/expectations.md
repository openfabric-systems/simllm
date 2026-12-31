# KV reads and writes of every vLLM layer v1 expectations (VLLM-46, VLLM-11)

Frozen before the feature exists in the repository and before the first scored run.
The numbers live in `expectations.json`, and `predict.py` computes all of them again.
This page says what they mean, what was already known, and what would refute them.
No number here calibrates anything (`calibration_claim: false`).

## Scope

A decode step reads the KV cache of every running request, and it writes one more token
to it. Today a simulated vLLM step hides the reads in its kernels and forgets the writes.
What the observer sees of the block pool goes to a file and never meets the runtime.

An optional setting changes that for the simulated worker:

- The model runner keeps the block table of each request, as vLLM's own runner does. For
  every layer and request of a step it reports one write of the new tokens and one read
  of the whole context, with the blocks, the token interval and the bytes.
- What the scheduler and its block pool did reaches the runtime's KV ledger before the
  layers, in the order in which it happened. The ledger accepts a layer's access only if
  it names the blocks that the pool gave to that request.
- The runtime serves the bytes at the memory rate, so they are part of the step's time.

A read is not new work. It was part of the kernel's time, so the kernel gets shorter by
what the read takes, and both together take what the kernel took before. A write is new:
vLLM copies the keys and values to the cache in a kernel of its own before each attention.
So a step gets longer by its writes and by nothing else.

Not in scope: more than one rank, asynchronous scheduling, speculative decoding, swaps and
transfers. The setting refuses them.

## What was known before this freeze

These runs used the unmodified repository at commit `e275b872` and vLLM 0.27.1.
Nothing of them is scored as a prediction.

- The rules of vLLM's scheduler, its block pool and its runner. They were read in the
  source, and `predict.py` is a small model of them.
- Ten pilot cells with other prompts and pools than the ones below, on vLLM's own CPU
  engine. `predict.py` had every write and read of every layer right, with the blocks. For
  four of them the simulated worker ran too, and the pool counts of `predict.py` were
  those of the observer after every schedule.
- One run of that engine with the weights of Granite 3.0 1B: three steps of 24 layers made
  72 write calls and 72 read calls.
- What the roofline gives for the steps of all cells below. Every read fits in the time of
  its layer, with at least 1.3 us to spare. The reads take 0.1 to 1.0 percent of a full
  prefill step, and 35 percent of a decode step with 64 requests of 2,050 tokens.
- How long the runtime itself needs on the development machine for a step with many KV
  operations: 10.4 seconds for 1,820 and 81.6 seconds for 3,612.

Prospective, that is never run in any form before this freeze: every cell below in either
engine, and everything that the setting does, since it does not exist yet.

## Fatal guards

A failed guard voids the run; it is not a score.

- `G1`: this freeze commit is a strict ancestor of `HEAD`, it touches only
  `examples/vllm_layer_kv_service_v1`, its three files still carry the LF SHA-256 they had
  in it, and the scored tree is clean.
- `G2`: every file in `locked_files_lf_sha256` keeps its digest. The list holds the
  kernels, the roofline and the step types, on which the unchanged times rest.
- `G3`: both installations of vLLM are version 0.27.1 with the sources in
  `engine_sources_sha256`.
- `G4`: the old packages come from `baseline_commit`.

## The cells

A cell is a list of requests, each with a prompt, a number of output tokens and the engine
step before which it arrives, and an engine with a block size, a pool, a budget of tokens
per step and a limit of requests. Every engine returns the same fixed token, so that all
of them hash the same text.

| cell | requests | steps | accesses | what it is for |
| --- | ---: | ---: | ---: | --- |
| `block-edges` | 5 | 18 | 246 | prompts of 15, 16, 17, 31 and 33 tokens in blocks of 16 |
| `same-step-prefix` | 6 | 7 | 126 | hits on blocks that are written in the same step |
| `three-turns` | 6 | 22 | 222 | two conversations that come back with their own answers |
| `evict-and-return` | 5 | 33 | 198 | seven evictions, and a conversation that finds five of its seven blocks |
| `preempt-without-cache` | 4 | 42 | 528 | one preemption, after which the request starts from its first token |
| `preempt-with-cache` | 4 | 37 | 552 | two preemptions, after which one request finds 64 of its tokens |
| `chunks-in-a-small-budget` | 4 | 14 | 186 | prompts in pieces beside decodes |
| `chunk-limit` | 3 | 7 | 90 | at most 30 prompt tokens per request and step |
| `whole-prompts-only` | 4 | 4 | 78 | a prompt waits until it fits in the budget |
| `blocks-of-64` | 4 | 68 | 474 | a request that grows by one block of 64 |
| `7b-one-long-prompt` | 1 | 5 | 280 | 4,096 tokens, H100 |
| `7b-batch-8-a100`, `-h100`, `-b100` | 8 | 6 | 2,688 | 1,024 tokens each, three memory rates |
| `7b-batch-64` | 64 | 16 | 43,176 | 512 tokens each, H100 |
| `7b-batch-64-long` | 64 | 20 | 43,400 | 2,048 tokens each, H100 |
| `8b-shared-prefix` | 16 | 10 | 7,200 | 768 tokens each with 256 in common, A100 |

The first ten use a made-up model of three layers. The others have the published
configurations of Qwen2.5-7B-Instruct and Qwen3-8B, that is 2,048 and 4,096 bytes per token
and layer. In the CPU engine these two get a tiny hidden size and MLP but keep their
layers, KV heads and head size, so the KV cache is the same. That engine runs every cell
but `7b-batch-64-long`.

## Formulas

With `b` bytes per token and layer and `W` bits per second, 0.7 of the envelope's memory
bandwidth, an access of `n` tokens takes `ceil(8 n b 10^12 / W)` picoseconds.

- A request with `c` tokens in the cache and `n` new ones writes `n` and reads `c + n` in
  every layer.
- `write_ps` and `read_ps` of a step are the sums over its layers and requests.
- A step takes `write_ps` longer than today. The time to first token grows by the sum of
  `write_ps` from the first step that schedules the request to the one that samples its first
  token, and the time per output token by the mean of `write_ps` over the later ones.

For a 4,096-token prompt on the H100 envelope the writes move 235 MB. They add 100 us to a
first token that takes 82 ms, and 24 ns to an output token that takes 6.1 ms. These are small
effects. The larger change is where the time goes: with 64 requests of 2,048 tokens a decode
step reads 7.5 GB, and these 3.2 ms of its 9.2 ms carry the name of the kernels today.

The real cost of a write is not measured here. It is at least 0.7 of the frozen number, if the
copy runs at the full memory bandwidth, and at most twice that number, if the copy also reads
its source from memory.

## Family I: who reads and writes what

- `I1`: in the CPU engine every layer of every step makes one write call and then one read
  call, and what they name is what `access_sha256` hashes: step, layer, action, request,
  token interval and blocks.
- `I2`: the operations that the runtime executes hash to the same digest, and each carries
  its layer, the KV type and its bytes.
- `I3`: the bytes of a step, summed over layers and requests, are `write_bytes` and
  `read_bytes`. They equal the tokens times the bytes per token of the whole pool.
- `I4`: the lifecycle operations that the runtime executes are the ones that the observer's
  file gives afterwards, with the same IDs in the same order, each once.
- `I5`: after the schedule of every step the ledger, the engine's pool and
  `pool_after_schedule` have the same number of live and of reclaimable blocks. At the end
  no block is live.

## Family T: what it takes

- `T1`: every step takes `write_ps` longer than with today's setting.
- `T2`: on the critical path of every step, KV takes `read_ps` plus `write_ps`, the kernels
  take `read_ps` less than with today's setting, and nothing else changes.
- `T3`: the metrics of every request grow by `ttft_added_ps` and `tpot_added_ps`.

## Family B: what does not change

The packages of `baseline_commit` run the same cells.

- `B1`: with the observer off and the setting off, the step records, the results and the
  runtime's reports are the same bytes.
- `B2`: the same with the observer at its most detailed level, and also its file and the
  projection of that file.
- `B3`: the files and projections of the two older levels are the same bytes for the cells in
  `detail_cells`.

## Family R: what is refused

- `R1`: every entry of `refusals`, before a step runs or at the first one.
- `R2`: every entry of `mutations`. Each takes the operations of one step, changes one thing
  and gives them to the runtime. The runtime refuses the step, and its ledger stays as it was.

## Family P: how long the simulator needs

- `P1`: the runtime needs at most a twentieth of the old one's time for a step with 32
  requests and 28 layers, on the same machine, and gives the same result.
- `P2`: a step with four times as many operations takes at most eight times as long.

## Controls

- `C1`: the three `7b-batch-8` cells differ in the memory rate alone. They have the same
  accesses, and only their times differ.
- `C2`: every run of a cell has the schedule of `schedule_sha256`, so a longer step moves no
  request to another step.
