# vLLM adapter completeness v1 results (VLLM-3, VLLM-5, VLLM-7, VLLM-9)

## Verdict

**PASS (first scored run, `calibration_claim: false`).** The run scored commit
`53d6a3768259f93e23cb8f382adc644c300c9ba8` against the expectations frozen in
`7c09df6c85932a766cbfacd9f79fe359440b6740` (`expectations.json` LF SHA-256
`e90c1929f6dd4f3e8425ba19e408d9cae1bd0d9e8e3becbd991aece743a1720b`,
`expectations.md` LF SHA-256
`07ee8e15ce3c22bb48caa70fd16beed0a9c88914068cc2a48b40389faf8612b2`). All `5/5`
fatal guards held, and all `25/25` families, `7/7` directions, `8/8` refusal
controls and `23/23` bounds passed. Every time is equal to its frozen value: the
residual is `0 ps` throughout. `results.json` has the SHA-256
`ce0b97acc6efb1bff75ba2ef2fcdf294bfe722666c68361d12e695b139320c37`.

What that means for the four tasks:

- **VLLM-5.** An engine loop without vLLM, torch or a GPU gives the adapter the
  same initialization calls, schedules, pipeline events and step times as the
  pinned vLLM 0.27.1 did, so CI now runs the adapter from end to end.
- **VLLM-3.** vLLM's stat-logger interface now reports latencies in the time of
  the simulated device. They equal their closed form for every request.
- **VLLM-7.** The placement follows from vLLM's own parallel flags. Changing
  one flag moves the ranks, the geometry and the bytes on the network.
- **VLLM-9.** A whole recorded run becomes one network simulation, and it takes
  exactly the sum of its steps.

## Fatal guards

| Guard | Outcome | Evidence |
|---|---|---|
| `G1` freeze before code | PASS | the freeze commit is a strict ancestor of the scored commit and touches only this folder; both files are unchanged; the scored tree was clean |
| `G2` locked files | PASS | `20/20` digests, among them the single-step renderer, the step sink, the step lowerer and the manifest builder |
| `G3` no vLLM, no torch | PASS | the three mandatory lanes ran in processes that cannot import either |
| `G4` no static stat-logger entry | PASS | `pyproject.toml` declares no `vllm.stat_logger_plugins` group |
| `G5` pinned simulator | PASS | both tools were built from `6efec16c54595e8905d37eb45ed9fc9fd7650be2`, the commit of the submodule; `provenance` has their digests |

## Scored families

| Family | Task | Outcome | Observed |
|---|---|---|---|
| `H1` initialization | VLLM-5 | PASS | the five recorded calls in order, one more for the supported tasks, 128 blocks |
| `H2` one stage | VLLM-5 | PASS | 3 and 7 steps equal to the recording, field by field; the busy loop adds the empty last step |
| `H3` two stages | VLLM-5 | PASS | 17 and 31 pipeline events and 4 and 11 steps equal to the recording; the last completions are `1,228,736,480` and `2,170,113,760 ps` |
| `H4` clean exit | VLLM-5 | PASS | the modules are the same objects as before, also after an exception and a second use |
| `H5` parity | VLLM-5 | PASS | 15 types and 6 configuration classes compared with the installed vLLM 0.27.1: no difference, and nothing that no one reads |
| `S1` closed form | VLLM-3 | PASS | 24 requests over widths 2, 4 and 8 and both token budgets; at width 4 and budget 32, `req-0` has `267,457,096 ps` to the first token and `267,550,719/2 ps` per output token |
| `S2` totals | VLLM-3 | PASS | 128 prompt tokens and 12 generated tokens, equal to the count of the engine's front end |
| `S3` two ways to read | VLLM-3 | PASS | the executor in the same process and the two exported files give the same rows |
| `S4` report interval | VLLM-3 | PASS | budget 32 gives 8, 4 or 1 rows and budget 128 gives 4, 2 or 1, with equal totals and requests |
| `S5` clock modes | VLLM-3 | PASS | the virtual and the paced clock give the same rows |
| `S6` off path | VLLM-3 | PASS | no plugin, no file; records and results are unchanged |
| `S7` real engine | VLLM-3 | PASS | vLLM 0.27.1 in one process gives the `S1` values; the asynchronous engine finishes four requests of three tokens, and its rows equal an independent recomputation |
| `M1` manifest bytes | VLLM-7 | PASS | `16/16` layouts byte-identical to the existing builder |
| `M2` rank rule | VLLM-7 | PASS | `16/16` layouts, checked without the builder |
| `M3` local and remote bytes | VLLM-7 | PASS | `12/12` cells; at width 4, a decode step moves `1,572,864` bytes, of which 0, 0, `786,432` and `1,572,864` cross nodes with 8, 4, 2 and 1 GPUs per node |
| `M4` one source | VLLM-7 | PASS | only the tensor width changes, and ranks, world size and geometry follow |
| `M5` expert groups | VLLM-7 | PASS | `4/4` layouts |
| `T1` closed form | VLLM-9 | PASS | `12/12` cells |
| `T2` sum of the steps | VLLM-9 | PASS | `12/12` cells, and the chunked schedule on both profiles |
| `T3` every step | VLLM-9 | PASS | each step completes at its own frozen time in `12/12` cells |
| `T4` chunked, and no network | VLLM-9 | PASS | seven steps end at `1,875,570,880 ps`; width 1 takes `1,184,172,000 ps` of computation |
| `T5` waiting for a request | VLLM-9 | PASS | seven release cases; the one without a gap is byte-identical to the plain export |
| `T6` one step | VLLM-9 | PASS | `9/9` byte-identical to the single-step renderer |
| `T7` long trace | VLLM-9 | PASS | 256 steps, `102,400` operations and `49,152` messages end at `60,838,993,920 ps`, exactly 256 times `237,652,320 ps` |
| `T8` conservation | VLLM-9 | PASS | operations, messages and payload are the sums over the steps, and no tag repeats |

Completion time of the joined three-step trace, in picoseconds:

| Width | 100 Gbit/s, `rnic-nn-fluid` | 100 Gbit/s, `rnic-nn` | 400 Gbit/s, `rnic-nn-fluid` | 400 Gbit/s, `rnic-nn` |
|---:|---:|---:|---:|---:|
| 2 | `1,471,331,680` | `1,498,447,200` | `936,557,920` | `943,336,800` |
| 4 | `1,758,911,520` | `1,823,546,400` | `956,750,880` | `972,909,600` |
| 8 | `2,190,701,440` | `2,322,019,200` | `1,254,847,360` | `1,287,676,800` |

## Directions, bounds and refusals

- `B1` and `B2`: the faster link completes earlier in `6/6` pairs, and the packet
  profile completes later than the fluid one in `6/6` pairs.
- `B3`: the part of the time that is not computation rises with the width. At
  400 Gbit/s on the fluid profile it is 29.28, 58.05 and 78.41 percent at widths 2, 4 and 8.
- `B4`: both latencies of every request fall as the width grows. These runs
  charge computation only, so this is no statement about a network.
- `B5`: splitting the first prompt over two steps raises its time to first token
  1.99894, 1.99913 and 1.99935 times at widths 2, 4 and 8, inside the frozen range of 1.99 to 2.00.
- `B6`: two stages release 9 steps before the previous one completed, one stage
  releases none.
- `B7`: fewer GPUs per node never lower the bytes between nodes, and the total
  stays the same.
- Bounds: `23/23` simulated times lie between the floor (computation and
  propagation) and the ceiling (the steps simulated alone, plus the last timer).
  Every trace without a waiting time reaches the ceiling, because its steps form
  a chain.
- Refusals: `R1` to `R8` each raise an error whose message names the cause.

## What ran before the scored run

The lanes ran unscored while the harness was written, and so did the evaluation.
No expectation changed. The one full rehearsal lost the 256-step trace to the
ten-minute limit of `run_htsim_rnic`; the harness now allows two hours. During the
implementation, comparing with the real engine led to two corrections of the
stand-in: the prefill tokens that vLLM's newer model runner gets, and the type of
an empty preemption set. An engine in one process stops before the empty step that
names the last finished requests, so the statistics close such a request with the
engine's own report; `S3` holds because of that.

## Beyond the frozen expectations

These are observations and carry no verdict.

- The stand-in and vLLM 0.27.1 ran 24 random workloads side by side, with one and
  two pipeline stages and with both of vLLM's model runners. All 1,061 schedules
  are equal in every field.
- The adapter of the freeze commit and the present one wrote byte-identical
  records and results in ten runs that use none of the new features (`S6`).
- The network simulator limits the length of a trace. Its run time grows with the
  square of the number of messages or faster: 8 steps (1,536 messages) take
  0.6 s, 64 steps (12,288) take 25 s, and the 256 steps of `T7` take 13 minutes.
  Rendering that trace takes 2.4 s. HTSIM-42 tracks this.

## Limits

- The time to first token starts when a request is first scheduled. Its time in
  the queue is missing unless a step sink knows the arrivals (VLLM-54).
- A run with several pipeline stages has no trace export (VLLM-53), and several
  data-parallel replicas cannot share the files of the stat logger (VLLM-55).
- The trace is a serial chain. Computation and communication do not overlap, and
  the engine's own time between steps is not in it.
- The stand-in covers text requests that end at their token limit. Prefix
  caching, preemption, speculative decoding, structured output and asynchronous
  scheduling are not transcribed.
- All times are model times. Nothing here is measured on a device.

## Reproduce

```bash
export SIMLLM_HTSIM_RNIC=<build>/datacenter/htsim_rnic SIMLLM_TXT2BIN=<build>/txt2bin
python examples/vllm_adapter_completeness_v1/run_study.py --output-root <new folder> --check
```

The interpreter needs the pinned vLLM. Without it, `--without-vllm` skips `H5`,
`S7` and the comparison of schedules, and checks everything else.

The command gives these results at commit
`8317345539101a855adbf3546a084c65afab002b`. Guard `G2` compares the files that the
freeze lists with those of the tree, so on later code the study ends as VOID once
one of them has changed. At commit `656dd077d9bed810567d58c2db8c31b0f4454145`, where
seven of the 20 had changed, every other check and number was the same.

## Closure

Closes VLLM-3, VLLM-5, VLLM-7 and VLLM-9. Registers VLLM-53, VLLM-54, VLLM-55 and
HTSIM-42.
