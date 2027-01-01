# Mixed dense and routed layers v1 results (TRAF-34, VLLM-25, SGL-18)

## Verdict

**PASS, except one check each of families `I1` and `N2` (first scored run,
`calibration_claim: false`).** The run scored commit
`7d29b1be29a3dcd755af0dc0d51c47e39427fe23` against the expectations frozen in
`e64d8237693473345847044eaf3c127f2f4e47a0` (`expectations.json` LF SHA-256
`01366fbb905cc4b8ef37b951ae3b01da78a1cb73dad8236209e19024ac9d1880`,
`expectations.md` LF SHA-256
`b23a7389d995056db7d56de83c7206d5a65360cbe75520f1d8af8e3fc1404bfa`). All
`4/4` fatal guards held. `19/21` families, `3/3` directions and `6/6` refusal
controls passed. `results.json` has the SHA-256
`603d64f74bdd1ca8b2c2e437855d4f5a36be3def8eaedc7b8543afe198ffbde1`.

Both misses were known from development runs before the scored run. The freeze was
not edited, and both are scored as failed. In both, the freeze says something wrong
about a detail and the times of the steps are right.

- Family `I1` gives the bytes that the first rank sends in a step. With the
  all-to-all it counts both directions, but the first rank sends the dispatch and
  receives the combine ([details](#what-the-first-rank-sends)).
- Family `N2` compares a trace that ends with a computation to the picosecond. The
  simulator writes the end of a computation in whole nanoseconds
  ([details](#a-trace-that-ends-with-a-computation)).

What the study means:

- A model with dense and routed layers and with shared experts can be priced and sent
  through the network. `MixedModelDims` names the routed layers and the width of the
  shared expert, and plain dims keep every byte of their outputs.
- The live vLLM engine now gives the predicted times for ERNIE-4.5-21B-A3B,
  Qwen1.5-MoE-A2.7B, Qwen3-30B-A3B and GLM-4.5-Air. Before, its reader was wrong for
  three of them without a word: the time per output token of two was 6.5 and 9.0 times
  too short, and that of the third 7.7 times too long.
- SGLang's scheduler gives the same times on one GPU. Its reader refused three of them
  before, all but Qwen3-30B-A3B.
- Calling every layer routed, or every layer dense, does not replace the schedule. On
  the network the first makes a GLM step 1.07 to 1.58 times too long, and the
  second 2.3 to 5.3 times too short.

## The live engines

One request with 32 prompt tokens and 4 output tokens on an `h100` envelope at 0.7 of its
roofs, in milliseconds. `Before` is the same engine with the packages of the freeze
commit:

| Model | Time to first token | Time per output token | Before | |
|---|---:|---:|---:|---|
| ERNIE-4.5-21B-A3B | 18.611 | 18.611 | 2.856 | read as dense |
| Qwen1.5-MoE-A2.7B | 11.944 | 11.944 | 1.320 | read as dense |
| Qwen3-30B-A3B | 25.765 | 25.765 | 198.846 | experts as wide as a dense layer |
| GLM-4.5-Air | 90.584 | 90.584 | refused |  |
| the Qwen3-30B-A3B shape with every second layer dense (made up) | 13.692 | 13.692 | refused |  |

GLM-4.5-Air needs 211 GB for its weights, more than one such GPU holds. The run prices
the read and does not check the capacity.

With SGLang, dims given by hand show what the two approximations do to the time per
output token, in milliseconds:

| Model | By its schedule | Every layer dense | Every layer routed, no shared expert |
|---|---:|---:|---:|
| ERNIE-4.5-21B-A3B | 18.611 | 2.856 | 18.632 |
| GLM-4.5-Air | 90.584 | 10.087 | 91.694 |

Here the second one is close. It takes one layer of 28 or 46 for a routed one and leaves
out the shared experts, and both are a small part of the weights that a step reads. On
the network it is not close.

## The network

Six layers with GLM's shape on each rank, two tensor-parallel ranks in each of four
engines, a prompt of 64 tokens, 400 Gbit/s on the fluid network. Microseconds without
the computation:

| Schedule | Exchange | With the schedule | Every layer routed, no shared expert | Every layer dense |
|---|---|---:|---:|---:|
| one dense layer, then five routed | all-to-all | 927.8 | 991.7 | 173.8 |
| one dense layer, then five routed | all-gather and reduce-scatter | 549.6 | 624.8 | 173.8 |
| dense and routed in turn | all-to-all | 626.2 | 991.7 | 173.8 |
| dense and routed in turn | all-gather and reduce-scatter | 399.3 | 624.8 | 173.8 |

## Fatal guards

| Guard | Outcome | Evidence |
|---|---|---|
| `G1` freeze before code | PASS | the freeze commit is a strict ancestor of the scored commit and holds the two expectation files only; both are unchanged; the scored tree was clean |
| `G2` locked files | PASS | `14/14` digests, among them the plain dims, the kernels, the roofline, the graph, the emitter and the simulator binding |
| `G3` pinned simulator | PASS | both tools were built from `6efec16c54595e8905d37eb45ed9fc9fd7650be2`, the commit of the submodule; `provenance` has their digests |
| `G4` pinned engines | PASS | vLLM 0.27.1 and SGLang 0.5.19.dev345+gbfeae4e79 |

## Scored families

| Family | Outcome | Observed |
|---|---|---|
| `I1` what a step sends | **FAIL** | every layer of 114 cells has the collectives of the rules, with their ranks and bytes; the bytes that the first rank sends are right in the 54 all-gather cells and not in the 60 all-to-all cells |
| `I2` the other views | PASS | the serial graph, the sequenced rendering and the communication phases carry the messages of the direct rendering |
| `N1` the step sink | PASS | `456/456` steps, 114 cells on two networks at two link rates, at `0 ps` |
| `N2` the direct rendering | **FAIL** | 328 of 336 steps are exact, and 8 steps of 3 cells are up to 928 ps too short |
| `N3` the approximations | PASS | `4/4`; 1.07 to 1.58 times too long and 2.3 to 5.3 times too short |
| `E1` the dims of the readers | PASS | `9/9`: the parameters and weight bytes of five shapes with vLLM and four with SGLang |
| `E2` the reference models | PASS | `15/15`: five full-size models hold the predicted parameters, layer by layer |
| `E3` the FLOPs that PyTorch counts | PASS | `5/5` tiny models: two for every active parameter and token, in each layer |
| `C1` the layers of a step | PASS | `12/12`; their FLOPs and bytes add up to the step |
| `W1` what vLLM builds | PASS | `11/11` configurations: its constructors choose the layers of the reader, with the same parameters |
| `W2` what SGLang builds | PASS | `11/11` |
| `W3` what vLLM sends | PASS | `48/48`: 24 stacks of three layers call the predicted collectives, and the inventory lists the same |
| `L1` the engine of vLLM | PASS | `10/10` engines, five shapes on two GPUs, within 3 ps |
| `L2` the scheduler of SGLang | PASS | `8/8` engines, four shapes on two GPUs |
| `L3` vLLM before | PASS | `5/5`: three wrong times and two refusals |
| `L4` SGLang with dims given by hand | PASS | `4/4` |
| `V1` the vLLM adapter on the network | PASS | `8/8` runs of the stand-in engine on two tensor ranks and four engines |
| `O1` the off path | PASS | 468 files of plain dims are byte-identical to those of the freeze commit's code: renderings, graphs, steps and streams |
| `O2` all layers routed in the new form | PASS | 388 files are those of the plain dims |
| `O3` all layers dense in the new form | PASS | 48 files are those of the plain dims |
| `O4` the engines on the off path | PASS | `7/7`: the records and results of three models with vLLM and four with SGLang |

The time of the direct rendering with the all-to-all on `rnic-nn` was not predicted. It
is between 7.8 percent shorter and 6.5 percent longer than that of the
step sink, because the ranks leave an exchange at different times and go on.

## Directions and refusals

- `B1`: more routed layers take longer. Every second layer is shorter than a dense
  tail, which is shorter than a dense prefix, and one dense layer in the middle equals
  the prefix. Where whole decoder layers are split, the order is another one, as
  predicted.
- `B2`: a shared expert adds one all-reduce for each routed layer where the exchange
  returns sums, and nothing with the default backend.
- `B3`: a mixed step lies between the dense and the routed one with 64 tokens. With one
  token on four tensor ranks the dense layer is the slower one in 20 of 24 cells.
- `R1` to `R6`: 26 cases, each with a message that names the cause.
- No step of 776 is shorter than its floor or longer than its ceiling.

## What the first rank sends

The renderer gives the first rank of the expert group all tokens of its engine, and the
other ranks own experts only (TRAF-98). So the first rank sends the dispatch to the
others, and the combine comes back to it. The frozen `bytes_sent_by_a_rank` adds both.
That number is right for a symmetric exchange. Here it is the sum over the rounds of
what the busier side of the first rank's port carries, in all 114 cells
(`after_the_freeze`), and that side sets the time.

## A trace that ends with a computation

With one tensor-parallel rank a dense layer has no collective. If the last layers are
dense, the direct rendering ends with a computation, and the simulator writes the end
of a computation in whole nanoseconds. 8 steps of 3 cells lose a part of a nanosecond,
928 ps at most, and cutting the frozen times to whole nanoseconds gives them
exactly (`after_the_freeze`). The step sink adds its computations itself and is exact.

## What had to change beside the dims

- A dense layer has no collective that joins the engines, so the lowered graph of a
  mixed stack let some ranks go on alone, and the step sink refused it. Every stage of
  such a stack now waits for all of the one before it. The first comparison with the
  frozen times showed this.
- The vLLM reader refuses a class that is not in its table. The earlier one took any
  model with a field `num_local_experts` for a stack like Granite's.

## What ran before the scored run

- The probes that the frozen page lists.
- The library and the harness on the uncommitted code, several times, with the
  simulator and with both engines, and the whole study once. They showed both misses.
- These runs also led to repairs of the harness. The second prompt began with the
  tokens of the first, and SGLang took them from its prefix cache. PyTorch's counter
  does not know the grouped product of the experts, so the reference models evaluate
  them one by one. The recorder of vLLM's layers asked for a CUDA stream. One program
  loaded another copy of the repository, and it now checks which one it has. The
  comparison of the off path tried to split the tokens over a single tensor rank, which
  is refused.
- The unit tests, which use neither the simulator nor an engine.

No expectation changed.

## Limits

- A step has one roof for all its layers. In a mixture the dense layers become bound by
  the arithmetic at fewer tokens than the routed ones. Between the two points, from about
  320 to 2,700 prompt tokens here, the step is too short: by up to 1.7 percent for
  GLM-4.5-Air, 3.0 percent for ERNIE and 30 percent for the made-up stack with every
  second layer dense (COMP-95). These figures come from the formulas, after the freeze.
- The first rank sends all tokens of its engine in the all-to-all, which is too much when
  an engine has several tensor ranks (TRAF-98).
- A step reads all resident experts, also those that no token uses.
- The split of a layer around the exchange takes no stack with dense layers (TRAF-102).
  Routed compute, the Granite schedule and the checkpoint identity take neither dense
  layers nor shared experts (COMP-94).
- vLLM's other classes with experts are refused (VLLM-57), and SGLang reads mixed models
  on one GPU only (SGL-18).
- All times are model times. Nothing here is measured on a device.

## Reproduce

```bash
export SIMLLM_HTSIM_RNIC=<build>/datacenter/htsim_rnic SIMLLM_TXT2BIN=<build>/txt2bin
python examples/mixed_moe_layers_v1/run_study.py --output-root <new folder> \
  --vllm-python <python with vLLM 0.27.1> --sglang-python <python with SGLang> --check
```

`expectations.json` names the commit of SGLang. The engines load no weights and need no
GPU. The study takes about a minute on 32 cores.

The command gives these results at commit
`656dd077d9bed810567d58c2db8c31b0f4454145`. Guard `G2` compares the files that the
freeze lists with those of the tree, so on later code the study ends as VOID once
one of them has changed, even where its numbers are the same.

## Closure

Closes TRAF-34 and VLLM-25, and the single-GPU part of SGL-18. Registers TRAF-102,
VLLM-57, COMP-94 and COMP-95.
