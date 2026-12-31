# Mixed dense and routed layers v1 expectations (TRAF-34, VLLM-25, SGL-18)

Frozen before the feature exists in the repository and before the first scored run.
The numbers live in `expectations.json`; this page says what they mean, which of them
were already known, and what would refute them. No number here calibrates anything
(`calibration_claim: false`).

## Scope

`ModelDims` describes a model whose layers are all dense or all routed. Many released
mixtures are neither: their first layers are dense, or every routed layer also has a
shared expert that all tokens pass. Today the renderers cannot say that, the SGLang
reader refuses such models, and the vLLM reader refuses some and misreads others.

An optional form of the dims gets two more fields: the layers that are routed
(`moe_layers`) and the width of the shared expert of a routed layer
(`shared_expert_intermediate_size`). `ModelDims` itself stays as it is.

- A dense layer keeps its two all-reduces and gets no expert exchange.
- A routed layer gets the exchange. Its shared expert is reduced on its own where the
  exchange already returns sums, and together with the routed output elsewhere.
- A layer counts its own parameters: the routed experts of a token and the shared
  expert for the FLOPs, the resident experts and the shared expert for the bytes.
- Both readers build this form from the configuration, each by the rule of its own
  framework. What they cannot read stays refused.

## What was known before this freeze

These runs used the unmodified repository at commit `577ec456`, the pinned simulator
and the pinned frameworks. Nothing of them is scored as a prediction.

- What the vLLM reader makes of four public configurations: Qwen3-MoE gets experts of
  the dense width, 6,144 instead of 768. Qwen1.5-MoE and ERNIE-4.5 count as dense.
  GLM-4.5 is refused.
- The rules by which the code of vLLM and SGLang chooses the routed layers and reduces a
  shared expert. They were read in the source, not run.
- 160 steps of three layers, all routed without a shared expert or all dense. The
  formulas below give the closed loop at 0 ps in all of them, on both networks. The
  direct rendering agrees too, except for the all-to-all on `rnic-nn`: there the ranks
  leave an exchange at different times, and the step is 6.2 percent shorter to 1.8
  percent longer.
- 100 step durations of the roofline for such shapes, which the formulas give at 0 ps.
- The names of the parameters and of the modules of the reference models at tiny
  shapes, and that both engines start from a folder with only a `config.json`.
- The published configurations of the four released models, and the parameter counts on
  their model cards.

Prospective, that is never run in any form before this freeze: every step with a dense
and a routed layer, every step with a shared expert, every engine run of the five shapes
and every count of the reference models. The numbers come from the formulas, computed
without repository code.

## Fatal guards

A failed guard voids the run; it is not a score.

- `G1`: this freeze commit is a strict ancestor of `HEAD`, it touches only
  `examples/mixed_moe_layers_v1`, both expectation files still carry the LF SHA-256 they
  had in it, and the scored tree is clean.
- `G2`: every file in `locked_files_lf_sha256` keeps its digest. The list holds the
  dims, the kernels, the roofline, the graph, the emitter and the simulator binding, on
  which the expected numbers rest.
- `G3`: the network binary and the trace converter are the pinned builds, and their
  digests are recorded.
- `G4`: the engines are the versions in `pinned_frameworks`.

## The shapes

Four released models and one that was made up. The configurations are the published ones,
without fields that only training, sampling or the attention window reads:

| shape | layers | routed | experts | per token | shared |
| --- | ---: | --- | --- | ---: | --- |
| ERNIE-4.5-21B-A3B | 28 | all but the first | 64 of 1,536 | 6 | 3,072 |
| Qwen1.5-MoE-A2.7B | 24 | all | 60 of 1,408 | 4 | 5,632 |
| GLM-4.5-Air | 46 | all but the first | 128 of 1,408 | 8 | 1,408 |
| Qwen3-30B-A3B | 48 | all | 128 of 768 | 8 | none |
| `qwen3-every-second-layer` | 48 | 23, made up | 128 of 768 | 8 | none |

On paper, an ERNIE layer has 94.4 million MLP parameters if it is dense. A routed one uses
as many for each token, six experts and two shared ones of 11.8 million, but it holds 66,
that is 778.6 million. So a decode step reads 43.1 GB of weights instead of 6.2 GB, and on
an H100 envelope at 0.7 of its bandwidth that takes 18.6 ms instead of 2.9 ms. The FLOPs
do not change, so a long prefill takes the same time in both readings.

As a cross-check from outside, the model cards say 21 billion parameters for ERNIE, 14.3
for Qwen1.5-MoE, 30.5 for Qwen3-30B and 106 for GLM-4.5-Air, and 3, 2.7, 3.3 and 12
billion that a token uses. The table `exact_work` gives 21.8, 14.32, 30.53 and 106.85. A
token uses 3.08, 2.06, 2.72 and 12.16 without the embeddings, which add 0.62 billion for
both Qwen models.

## Formulas

With `b` picoseconds per byte (80 at 100 Gbit/s, 20 at 400), a round takes

- `2,000,000 + S b` on `rnic-nn-fluid`, with `S` bytes at the busiest port, and 1 ps more
  if a port serves more than one message.
- `2,000,000 + (4,160 n + w) b` on `rnic-nn`, with `n` packets of up to 4,096 bytes at
  the busiest port and `w` bytes for the last one with its header of 64 bytes.

A ring all-reduce over `W` ranks takes `2 (W - 1)` rounds with a `W`-th of the state. A
dispatch or a combine takes one round, in which a rank sends `state x k / E` to each of the
other `E - 1` ranks. A gather or a reduce-scatter over `G` ranks takes `G - 1` rounds.

With the default backend of vLLM, a model that splits whole decoder layers by tokens
gathers the state once between two routed layers. It gathers state and residual, twice
the bytes, before a dense layer that follows a routed one and at the end.

A step takes `max(FLOPs / peak, bytes / bandwidth) / 0.7`, as today. Its layers share
that time by their work on the longer of the two roofs. What is not MLP is alike in all
layers. The LM head is spread over them too, or it belongs to the last layer where the
provider gives a breakdown. The ends of the layers are cut to whole nanoseconds.

Every expected time is exact in the unit of its table, except where a tolerance is named.

## Family I: what a step sends

- `I1`: for every cell of `network`, every layer has the collectives that the rules say,
  with their ranks and bytes, and a rank sends `bytes_sent_by_a_rank` in the step.
- `I2`: the serial graph, the sequenced rendering and the communication phases carry the
  same messages as the direct rendering.

## Family N: how long that takes

Two shapes (GLM and ERNIE per rank), four schedules of six layers (a dense prefix, every
second layer, one dense layer in the middle, a dense tail), six forms, three groups of
ranks, 64 tokens or one token, both networks and both link rates. Every layer computes for
5,000 ns.

- `N1`: the closed loop takes the time of the cell plus 30,000,000 ps.
- `N2`: the direct rendering takes the same, except for the all-to-all on `rnic-nn`,
  whose time is recorded and not predicted.
- `N3`: against `approximations_rnic_nn_fluid_400`: taking every layer as routed without
  a shared expert makes the GLM step 1.07 and 1.58 times too long with the all-to-all,
  and 1.14 and 1.56 times with the default backend, for the dense prefix and for every
  second layer. Taking every layer as dense makes it 2.3 to 5.3 times too short.

## Family E: exact work

- `E1`: the dims that the adapters of both engines read have the parameters and the
  weight bytes of `exact_work`.
- `E2`: the reference models of the transformers library, built without memory at full
  size, hold `parameters_of_the_reference_model`. Layer by layer the projections of the
  attention, the MLPs, the experts and the shared experts are those of the dims. What
  the dims leave out are embeddings, norms, biases and routers.
- `E3`: the FLOPs that PyTorch counts in the MLPs of a tiny model of each kind are two
  for every active parameter and token, for each layer.

## Family C: the layers of a step

- `C1`: the computations of the serial graph take the nanoseconds of
  `layers_of_a_step_ns`, and their FLOPs and bytes add up to the step.

## Family W: what the frameworks do

- `W1`: the decoder layers of vLLM are built by its own constructors, with the parts
  below them replaced by recorders. The layers that become routed, and the MLP parameters
  that they ask for, held and used by a token, are those of the reader, for the eleven
  configurations of `layers_that_a_framework_routes`.
- `W2`: the same with SGLang. The two frameworks count the interval of ERNIE from
  different layers. The classes of SGLang for Qwen route every layer whatever the
  configuration says, so its reader refuses the others.
- `W3`: the forward code of vLLM runs a stack of three layers, dense and routed, with its
  own reductions, token splits, router and expert runner. Rank 0 calls the collectives
  of `stacks_in_vllm` in that order. The inventory of the repository lists the same.

## Family L: live engines

One request at a time, 32 or 2,048 prompt tokens and 4 output tokens, on an H100 and on a
B200 envelope. The time to first token is the prefill step and the time per output token
the mean of the three decode steps, within 3 ps.

- `L1`: the engine of vLLM with the five shapes gives the times of `engines`.
- `L2`: the scheduler of SGLang gives them for the four released ones.
- `L3`: with the packages of the freeze commit, vLLM gives the times of `vllm_before`
  for three shapes and refuses the two others. So the time per output token after 32
  prompt tokens on the H100 was 6.5 times too short for ERNIE, 9.0 times too short for
  Qwen1.5-MoE and 7.7 times too long for Qwen3-30B.
- `L4`: SGLang with dims given by hand, every layer dense or every layer routed without
  a shared expert, gives the times of `sglang_with_whole_model_dims`.

## Family V: the vLLM adapter on the network

- `V1`: the stand-in engine runs GLM with two and ERNIE with three dense layers of six,
  on two tensor ranks and four engines, with a reducing and with the default backend. A
  prefill step and a decode step take the computation and the network time of
  `adapter_on_the_network`.

## Family O: the off path

- `O1`: with plain `ModelDims`, the renderings, the graphs, the step results, the files
  and the streams of the stand-in engine are byte-identical to those of the freeze
  commit's code.
- `O2`: the new form with every layer routed and no shared expert gives the same bytes as
  the plain routed dims.
- `O3`: the new form with no routed layer gives the same bytes as the plain dense dims.
- `O4`: the real engines give the same records and results as with the freeze commit's
  code, for a dense model, Granite and Mixtral, and SGLang also for Qwen3-MoE.

## Directions

- `B1`: with 64 tokens, more routed layers take longer. The order is every second layer,
  dense tail, dense prefix, and one dense layer in the middle equals the prefix, except
  where whole decoder layers are split.
- `B2`: a shared expert adds one all-reduce for each routed layer where the exchange
  returns sums, and nothing with the default backend.
- `B3`: with 64 tokens, a mixed step is longer than the one with every layer dense, and
  not longer than the one with every layer routed and the shared expert. With one token
  on four tensor ranks and no shared expert the dense layer is the slower one in 20 of 24
  cells: its MLP reduction needs six rounds of latency, and an expert exchange two.

## Refusal controls

- `R1`: a schedule that names a layer twice, out of order or outside of the model, that
  has routed layers without experts, or that is missing, and a negative shared width.
- `R2`: a split of the layers into stages around the exchange, for dims with a dense
  layer.
- `R3`: routed compute, for dims with a dense layer or a shared expert.
- `R4`: a captured routing for other layers than those of the schedule.
- `R5`: configurations that the vLLM reader does not cover: latent attention, the shared
  MLP of Granite, a class that was not read, a field that the class ignores, and a
  shared expert where the ranks split the tokens.
- `R6`: the same for SGLang, and every mixed model on more than one rank.

## Sanity bounds

- Floor: no step ends before its weights were read once at full bandwidth, and none
  before 2,000,000 ps for every round.
- Ceiling: no step is longer than its two roofs, at the efficiency of the run, and its
  rounds one after the other.

## Outside this study

- Whether the frameworks exchange what the all-to-all of the renderer exchanges when an
  engine has more than one tensor rank. The renderer lets every rank send all tokens of
  its engine, which is too much (TRAF-98).
- A roof for each layer. The roofline prices a step as one kernel, so a layer bound by
  FLOPs can hide behind one bound by bytes.
- Experts that a step does not touch. A step reads all resident ones, as today (COMP-7).
- Mixed models on several ranks in SGLang, latent attention, and routers with groups.
