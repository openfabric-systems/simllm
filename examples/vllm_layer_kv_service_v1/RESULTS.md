# KV reads and writes of every vLLM layer v1 results (VLLM-46, VLLM-11)

## Verdict

**PASS (first scored run, `calibration_claim: false`).** The run scored commit
`8ad495b58dbf20c5721939b3dc5581bdbf12ae52` against the expectations frozen in
`3dbb9db4d43761591b430a99fc012a991cbebe28` (`expectations.json` LF SHA-256
`3203a8ef899eee7feb1f6e0f80e77fff13a098ac3477f1d9346e4ca8cd124aba`,
`expectations.md` LF SHA-256
`b28013e961caec824d1a9653361ab8b1ac8d6d3f5469fc6af67b5e11ca3fce57`,
`predict.py` LF SHA-256
`3ba3285213892ea277faff6c537653f406813750c8a24ce4d925d02a0d682f49`). All
`4/4` fatal guards held, and all `15/15` families and `2/2` controls passed. `results.json`
has the SHA-256 `7a6a3abd87df64713171683fbd60de0d82bb36184dec54db24f01163d91fb341`.

What the study means:

- A simulated vLLM step can now show what it writes to the KV cache and what it reads from
  it, for every layer and request, with the blocks, the tokens and the bytes. These are the
  accesses that vLLM's own CPU worker makes.
- The KV ledger of the runtime follows the block pool of the live engine. After every step
  both hold the same number of live and of reclaimable blocks, through evictions,
  preemptions and shared prefixes.
- The writes make a step longer, and the reads only get their own name. For a prompt of
  4,096 tokens on an H100 the first token comes 0.1 ms later than the 82.0 ms of before.
  With 64 requests of 2,048 tokens the KV cache takes 35 percent of a decode step. The
  kernels had that time before.
- Such a step has thousands of operations, and the runtime can afford them. It takes
  0.2 seconds for 1,820 operations, where it took 10.
- Without the setting every byte of the outputs stays.

## The cells

The bytes are in megabytes. `Before` is the time of all steps with today's default, in
milliseconds. `Added` is what the writes add to it, in microseconds. The last column is the
largest part of one step that the KV cache takes, reads and writes together:

| Cell | Steps | Accesses | Written | Read | Before | Added | KV in a step |
|---|---:|---:|---:|---:|---:|---:|---:|
| `block-edges` | 18 | 246 | 0.1 | 1.0 | 0.072 | 0.049 | 1.8% |
| `same-step-prefix` | 7 | 126 | 0.1 | 1.1 | 0.028 | 0.056 | 3.1% |
| `three-turns` | 22 | 222 | 0.3 | 4.0 | 0.089 | 0.126 | 3.5% |
| `evict-and-return` | 33 | 198 | 0.3 | 1.9 | 0.132 | 0.141 | 1.9% |
| `preempt-without-cache` | 42 | 528 | 0.3 | 4.1 | 0.168 | 0.107 | 2.6% |
| `preempt-with-cache` | 37 | 552 | 0.2 | 4.3 | 0.149 | 0.081 | 1.7% |
| `chunks-in-a-small-budget` | 14 | 186 | 0.3 | 1.7 | 0.056 | 0.126 | 3.2% |
| `chunk-limit` | 7 | 90 | 0.1 | 0.9 | 0.028 | 0.060 | 2.2% |
| `whole-prompts-only` | 4 | 78 | 0.4 | 1.4 | 0.016 | 0.160 | 6.4% |
| `blocks-of-64` | 68 | 474 | 0.4 | 12.8 | 0.275 | 0.152 | 5.6% |
| `7b-one-long-prompt` | 5 | 280 | 235.1 | 1,175.0 | 106.559 | 100.260 | 1.6% |
| `7b-batch-8-a100` | 6 | 2,688 | 472.1 | 2,825.5 | 548.451 | 330.734 | 3.2% |
| `7b-batch-8-h100` | 6 | 2,688 | 472.1 | 2,825.5 | 187.948 | 201.304 | 3.2% |
| `7b-batch-8-b100` | 6 | 2,688 | 472.1 | 2,825.5 | 99.239 | 84.296 | 3.2% |
| `7b-batch-64` | 16 | 43,176 | 1,919.4 | 22,869.9 | 702.620 | 818.528 | 11.9% |
| `7b-batch-64-long` | 20 | 43,400 | 7,556.6 | 91,221.3 | 2,644.672 | 3,222.428 | 34.8% |
| `8b-shared-prefix` | 10 | 7,200 | 1,257.5 | 11,204.0 | 607.952 | 881.039 | 10.7% |

The first ten cells have a made-up model of three layers, and the others have the published
configurations of Qwen2.5-7B-Instruct and Qwen3-8B. For these the writes add 0.06 to 0.15
percent to the time of the run. The time to first token of the request that waits longest, in
milliseconds, and the largest addition to any, in microseconds:

| Cell | Before | Added |
|---|---:|---:|
| `7b-one-long-prompt` | 82.038 | 100.2 |
| `7b-batch-8-a100` | 497.265 | 329.1 |
| `7b-batch-8-h100` | 156.793 | 200.3 |
| `7b-batch-8-b100` | 86.193 | 83.9 |
| `7b-batch-64` | 311.306 | 400.7 |
| `7b-batch-64-long` | 637.040 | 801.3 |
| `8b-shared-prefix` | 266.355 | 423.2 |

## The checks

| Check | What the run found |
|---|---|
| `G1` | the freeze is an ancestor of the scored commit and has only the three frozen files, which are unchanged; the tree was clean |
| `G2` | the kernels, the roofline and the step types are the ones of the freeze |
| `G3` | both installations are vLLM 0.27.1 with the frozen sources |
| `G4` | the old packages come from `e275b872` |
| `I1` | 4,416 calls of the attention backend in 16 cells: in every step each layer writes once and then reads once, and the digest of what they name is the frozen one |
| `I2` | the 104,820 accesses that the runtime executed in 17 cells have the frozen digests, and each one carries its layer, the KV type and its bytes |
| `I3` | the bytes of every step are the tokens times the bytes per token of the whole pool |
| `I4` | the 3,647 operations of the block pool are the ones that the observer's file gives afterwards, in the same order |
| `I5` | ledger, engine and prediction agree on the live and the reclaimable blocks after every step, and no block is live at the end |
| `T1` | every step is longer by its writes, to the picosecond |
| `T2` | on the critical path the KV cache takes its reads and writes, the kernels lose the reads, and nothing else changes |
| `T3` | the time to first token and the time per output token of every request grow by the frozen fractions |
| `B1` | with the observer off, the step records, results and runtime reports are the same bytes as with the packages of `e275b872` |
| `B2` | the same with the most detailed observer, whose file and projection are also the same bytes |
| `B3` | the same for the two older levels of the observer in two cells |
| `R1` | all 12 cases are refused before a step has run |
| `R2` | all 11 changed steps are refused, and the ledger stays as it was |
| `P1` | the runtime is 50 times faster for 1,820 operations, with the same result |
| `P2` | 7,196 operations take 4.7 times as long as 1,820 |
| `C1` | three memory rates give the same accesses and three different times in every step |
| `C2` | all 109 runs have the frozen schedules, so a longer step moved no request |

## What it does not show

- The cost of a write is a charge and not a measurement. It is the bytes once at the memory
  rate of the roofline, and the real cost should lie between 0.7 and 2 times that number.
  COMP-96 asks for the measurement.
- The accesses are those of one worker on one GPU. The setting refuses several ranks,
  asynchronous scheduling, speculative decoding, KV connectors and `SimExecutor` (VLLM-58).
- `7b-batch-64-long` did not run in the CPU engine. Its accesses are compared with the
  prediction, as in all cells, and not with calls of vLLM.

## What ran before

[The frozen page](expectations.md) lists what was known before the freeze. After it, and
before the scored run:

- All 17 cells ran once with the unfinished setting, on 2026-12-31. Single cells, the
  refusals and the speed programs ran again while the study program was written.
- The whole study ran once from a tree with uncommitted changes. All families and controls
  passed, and only `G1` failed. No frozen number was changed. After it the packages got one
  more exported name and lost two blank lines, and the study program now unpacks the old
  packages with Python's filter for archives.
- In copies of that run's outputs 33 single changes were made, among them a step that is 1 ps
  longer, a missing call and another byte in a file. The study program noticed each of them
  in the right family.

Two things about the program itself. vLLM's process ID stands in the first row of the
observer's file, so every run sets it to 1. And the step whose speed is measured only reads,
because the old runtime has no pool that knows layers.

## How to run it again

The study needs two installations of vLLM 0.27.1, its CPU build and any other one. It needs no
GPU and takes about five minutes on 16 processor cores:

```bash
python examples/vllm_layer_kv_service_v1/run_study.py \
  --output-root <new folder outside the repository> \
  --native-python <python with vllm==0.27.1+cpu> \
  --vllm-python <python with vllm==0.27.1> --check
```

`python examples/vllm_layer_kv_service_v1/predict.py` computes the frozen numbers again. It
needs neither vLLM nor this repository.

The command gives these results at commit `656dd077d9bed810567d58c2db8c31b0f4454145`. Guard
`G2` compares the files that the freeze lists with those of the tree, so on later code the
study ends as VOID once one of them has changed, even where its numbers are the same.
