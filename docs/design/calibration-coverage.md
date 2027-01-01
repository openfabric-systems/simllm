# Calibration coverage matrix

SimLLM's device models are calibrated from direct measurement on real
silicon first. This document is the living coverage record of that
campaign: one matrix per serving framework, whose rows are GPU targets
and whose columns are models, where a cell is filled when that model's
kernel workload under that framework has been captured and measured on
that target through the qualified chain. Direct measurement on the
reachable cluster GPUs is the primary evidence for every cell. The
Accel-Sim sidecar serves only an explicitly missing exact A100 point
inside its qualified envelope, per the source precedence frozen in
[offline device calibration](offline-device-calibration.md): a kernel
that can be measured is measured, never simulated. Targets without
reachable silicon carry candidate-only architecture-derived entries
(COMP-52) and never validated status.

This file records status and links, never measured numbers; the numbers
live in study `RESULTS.md` files and device-release evidence ledgers.
The module registries under [modules](../modules/) own every task named
here.

## What fills a cell

A cell is one `(target, framework, model)` triple. It is filled by this
chain, each link owned by a registered task:

1. **Extraction** ([COMP-54 qualification](../../examples/kimi_k3_qualification_v1/RESULTS.md)): the
   model's logical operator inventory is extracted from the framework offline,
   producing the content-addressed execution-graph template, logical operator
   families, typed invocation shapes and per-phase visit counts that
   define the cell's denominators. No GPU is required for this link.
2. **Capture** ([VLLM-12](../modules/adapters-vllm.md#open-tasks) or
   [SGL-10](../modules/adapters-sglang.md#open-tasks), joined by
   [COMP-6](../modules/compute.md#open-tasks)): the physical device
   schedule with observed implementation identities is captured on the
   target.
3. **Qualification and measurement**
   ([COMP-5](../modules/compute.md#open-tasks)): the environment
   qualifies and the campaign measures under the frozen protocol.
4. **Acceptance and release**
   ([COMP-1](../modules/compute.md#open-tasks), COMP-50): the evidence
   compiles into a `simllm-device-model-v1` release whose ledger cites
   the study.

Cell states:

| State | Meaning |
|---|---|
| measured | The full chain landed and a device release cites the study |
| partial | Some strata, phases or launch modes are measured; the cell names the gap |
| planned | Inside the fill order below; no capture yet |
| gap-fill | An explicitly missing exact A100 point served by the qualified Accel-Sim sidecar between real anchors; legal on A100 rows only |
| derived | Candidate-only architecture-derived entry (COMP-52); never validated |
| blocked | A named freeze or environment gate must land first |
| anchor | Method evidence from a non-qualifying device; transfers pipeline and seams, never numbers |

## Targets (rows)

| Target | Where | Row status |
|---|---|---|
| NVIDIA A100-SXM4-80GB | Merlin `gmerlin7` cluster, `a100-*` partitions: five nodes of four GPUs in an NV4 all-pair NVLink3 mesh, EPYC host | Capture-capable: environment qualified by [a100_environment_qualification_v1](../../examples/a100_environment_qualification_v1/RESULTS.md) and the COMP-53 freeze amendment landed; the production protocol is gated on the COMP-45 cycle-normalized publication form and capture (VLLM-12, SGL-10, COMP-6) |
| NVIDIA GH200 | Merlin `gmerlin7` cluster, `gh-*` partitions: three nodes of four GPUs, Grace aarch64 host | Envelope measured by [gh200_hardware_envelope_v1](../../examples/gh200_hardware_envelope_v1/RESULTS.md); retained vLLM Nsys service partially fills Granite and DeepSeek-V3 through the candidate [local Hopper study](../../examples/hopper_kernel_cycle_candidate_v1/RESULTS.md), while the registered campaign and GH200 counter qualification remain COMP-72 and COMP-5 work |
| NVIDIA GTX 1660 Ti (TU116) | Local workstation | Anchor only: profiler counters are denied and display sharing breaks stability, so it can never qualify (COMP-5); its calibrated host profiles and fidelity study transfer method, not numbers |
| NVIDIA H100, B100, B200 | No reachable silicon | Derived lane only; calibrated requests fail closed today |
| AMD (`amd-rocm-target` slot) | No reachable silicon | Campaign slot unbound; binds to one immutable target identity when silicon is reachable |

Two standing facts shape the rows. The Hopper lane's first reachable
silicon is GH200, which is its own target identity, not an H100: SKU,
memory system and host differ, and host-coupled constants (launch cost,
host step cost) are measured per host and never transferred across
hosts. And the Accel-Sim sidecar is qualified only for a declared SM80
compute and memory region, so it is unreachable for GH200 and every
other non-A100 row.

## Models (columns)

A column's identity is the exact checkpoint: name, revision, config and
weight hashes, as recorded in its suite file. Columns are added by
COMP-54 extraction, which content-addresses the model's kernel inventory
before any cell of that column runs, and whose freeze verifies that the
pinned framework versions execute the architecture. A column the pinned
frameworks cannot execute is blocked pending a maintainer pin decision,
never silently bumped past the pins.

| Column | Identity | State |
|---|---|---|
| granite-3.0-1b-a400m-instruct | `ibm-granite/granite-3.0-1b-a400m-instruct`, revision `ffec3c35`, pinned with hashes in the [transformer-dag-v1 suite](../../offline/calibration/suites/transformer-dag-v1/suite.json) | Offline denominators published by [model_extraction_v1](../../examples/model_extraction_v1/RESULTS.md) and the [framework pin bump](../../examples/framework_pin_bump_v1/RESULTS.md): vLLM [v0.26.0](../../offline/calibration/model-inventories/e74e995a89588a304aa852593d3505cfab9a94d2c068c82dbe9c776da7119af9.json) and [v0.27.1](../../offline/calibration/model-inventories/33758c3c71d5dacae8f6a82cb937f5e70b0d28eaa7c2358c13baccbd8d8725e2.json); SGLang [`8f2a3ad`](../../offline/calibration/model-inventories/147fe4398d5615afe7954c9199134de37f706da2cecda8fc37d6514ad936c54c.json) and [`bfeae4e`](../../offline/calibration/model-inventories/3998b208bef6498709a9a4b6b2ca2e1825a9db54918186f4fc4387a9ee2b9b9a.json). This is the anchored first column and the small-MoE control for the beyond-node-memory route |
| Qwen3.8-27B | `Qwen/Qwen3.8-27B` (open Apache 2.0 dense multimodal checkpoint, 27.78B parameters, architecture `Qwen3_5ForConditionalGeneration`); exact revision and hashes pinned at its extraction freeze | Offline text-only denominators published by [model_extraction_qwen38_v2](../../examples/model_extraction_qwen38_v2/RESULTS.md): vLLM [0.27.1](../../offline/calibration/model-inventories/77ea0abb4803d2cab5689f6893563e9a973f0e29160ec1975f1c76b3046e30d1.json) and SGLang [`bfeae4e`](../../offline/calibration/model-inventories/9d1c6164d149b98a4d019bee31d8d3a7ce3ee38cb96b7e0bab03393fde3d4747.json) agree exactly on all 15 cases, the ordered 48 Gated DeltaNet plus 16 full-attention schedule, and 449 logical family visits per case; the [K3 qualification](../../examples/kimi_k3_qualification_v1/RESULTS.md) completes COMP-54 and reproduces both Qwen inventory addresses |
| Qwen3-32B-FP8 | `Qwen/Qwen3-32B-FP8` at exact revision `aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df` | Config-only text denominators published by the [Qwen3-32B suite](../../offline/calibration/suites/qwen3-32b-fp8-text-v1-frameworks-2026-08-28/suite.json): vLLM [0.27.1](../../offline/calibration/model-inventories/c8832ba8ba21e49517b6b74e89554c2abdb0d9e76530f647a7849f3f8448ec56.json) and SGLang [`bfeae4e`](../../offline/calibration/model-inventories/51740b52625002a964e75fddb679e9f8394a08a7d7c62556d2535c3bc60515e3.json) agree exactly on all 15 cases, five logical families and 257 visits per case. Tests verify that both committed objects are canonical at their content-addressed filenames and that their framework-neutral inventories are exact after removing source provenance. The [K3 compatibility extraction](../../examples/kimi_k3_qualification_v1/RESULTS.md) reproduces both accepted addresses in fresh native processes. This comparison-specific column records logical work only and does not claim physical kernel calibration |
| DeepSeek-V3 | `deepseek-ai/DeepSeek-V3` at revision `e815299b0bcbac849fa540c768ef21845365c9eb` (open-weight 671B MoE, 37B active, multi-head latent attention, shared plus routed experts, FP8-native); config, API shard digests and exact source pins are frozen in the suite | Offline text-only denominators published by [model_extraction_deepseek_v3_v1](../../examples/model_extraction_deepseek_v3_v1/RESULTS.md): vLLM [0.27.1](../../offline/calibration/model-inventories/2209f1bdb2055007d935d5e64e79e9cc89d36585415eb220dc90be9f333f53ff.json) and SGLang [`bfeae4e`](../../offline/calibration/model-inventories/5f3f92884fd028532aef0eaa884218a865060780dac92dc02e910beb260967a3.json) agree exactly across 20 cases and 14 families, with 666 ordinary or 667 MTP-enabled logical visits; the [deployment projection](../../offline/calibration/deployment-projections/ee154ed5f07c104269df9cf60d8730b8c6dced0ccf619fb7ff7146ec2ddfd5a2.json) publishes exact EP32, EP72 and EP144 rank classes for the [disclosed units](../papers/deepseek-deployment-disclosures.md), while COMP-69, COMP-70, VLLM-38 and SGL-34 own physical-balancer, realized-MTP and launch-identity residuals |
| Kimi K3 | `moonshotai/Kimi-K3` at exact revision `f831ab66814297da540d832a5235f8e904f29d06`; config and all 96 shard metadata identities are pinned in the [authored suite](../../offline/calibration/suites/kimi-k3-text-v1-frameworks-2026-09-09/suite.json) | The [fresh structural qualification](../../examples/kimi_k3_qualification_v1/RESULTS.md) publishes accepted vLLM [0.27.1](../../offline/calibration/model-inventories/825cb7628cc6635ae77c9d200992189f166c55621ee7ec00d2658d5e21f59bb8.json) and SGLang [`bfeae4e`](../../offline/calibration/model-inventories/7668beca110dc9418636996057be9349fb79e0b481f293347375dd069f809f3a.json) inventories for all 12 cases and closes COMP-54. Both fresh repeats preserve exact bytes. The original study stays void. Logical visits and retained state are qualified; physical identities and memory traffic remain unbound under COMP-59 and COMP-64. No checkpoint weights or GPU kernels are loaded |

Closed-weight models are out of scope regardless of interest: a column
requires open weights because capture executes the real checkpoint, so the
Qwen3.8-Max preview has no column until its weights are open. Initial
declared grids are text-only; multimodal encoder kernel families enter as
later grid extensions declared in their own extraction records.

## Launch modes

Every cell's denominators span the launch modes the backend supports: eager
and captured CUDA graph, per the frozen measurement design. vLLM serves
decode under CUDA graphs by default, so the captured-graph lane is the
deployment-realistic one. Launch mode never participates in kernel
dispatch; the launch-mode-conditioned host residual is owned by COMP-44
(COMP-48 folded into it on 2026-09-07),
and in-graph instrumentation follows the constraint the
[a100_graph_launch_v1](../../examples/a100_graph_launch_v1/RESULTS.md)
study measured: the driver refuses CUDA-event timing on capture-recorded
events, so in-graph evidence rides the profiler lane.

Capture additionally splits by serving pool, matching disaggregated
deployment: the prefill pool's eager or piecewise-compiled kernel stream
and the decode pool's replayed CUDA graph are separate capture
denominators for every cell, owned by the same VLLM-12 and SGL-10
producers (maintainer direction 2026-08-24).

## Repeat distributions and the KV axis

Two further protocol requirements bind every measured cell (maintainer
direction, 2026-08-24):

- **Repeat distributions.** Every CUDA-graph decode cell replays its
  graph hundreds of times and publishes the distribution, not only a
  center. A tight single peak is the expected outcome and evidences the
  kernel-time determinism ruling. Several peaks indicate a conditioned
  effect that must be named and published per condition; the known
  bimodal SM clock states and launch-path variants are the first
  suspects. A genuine width is an environment-stability defect handled
  under COMP-5, never averaged away. Eager cells repeat the same way at
  smaller counts. Distribution plots ship with the campaign artifacts,
  and the device model's uncertainty bound consumes the observed spread.
- **The KV axis.** A decode cell is a shard of a decode-pool step at a
  declared KV length, and its measured time must respond to that length.
  The capture populates real paged-attention state (dummy contents, real
  block tables) at sixteen KV lengths spanning one to one hundred
  percent of the model's supported context, so attention kernels
  traverse the true page count. For Qwen3.8-27B that grid reaches
  262,144 tokens, where only the sixteen full-attention layers scale
  while the Gated DeltaNet layers hold constant recurrent state, a
  measured hybrid signature. The decode shape vector carries the
  KV-length axis through the existing typed shape schema; no new
  interface is required. The simulator-side paged KV management has
  landed: the KV ledger follows the scheduler of a live engine (CORE-3 and
  SGL-9), and this protocol's evidence feeds its service times.
- **The memory split.** The component decomposition separates KV traffic
  from weight traffic inside the memory term: weight reads are constant
  per decode step while KV reads scale with length, so the two carry
  different extrapolation laws and are never fitted as one.
- **Cycles first, per-component domains.** Raw records carry elapsed SM
  cycles beside wall time with both the SM and DRAM clocks observed per
  window, because time depends on the SM frequency. Each component
  publishes in its own invariant domain: the compute term in SM cycles,
  the memory term as bytes over achieved bandwidth conditioned on the
  measured DRAM clock, and the fixed term in time with its host and
  front-end anchors. The bimodal SM clock states double as the empirical
  check: a compute-bound kernel's cycles agree across clock states while
  its time differs, and a memory-bound kernel's time agrees while its
  cycles differ.
- **Memory-subsystem constancy.** The campaign answers explicitly
  whether the DRAM clock is constant across cells, batches, KV lengths
  and SM clock states, and whether achieved memory throughput depends on
  placement or access pattern. The named suspect is scattered paged KV
  blocks: at fixed KV length, fresh contiguous block tables are measured
  against deliberately fragmented ones, and the verdict (scatter
  insensitive within noise, or a quantified penalty with its mechanism)
  is published with the evidence.

## Code objects

The CUDA graph is a runtime record of launches, not a compiler product:
the framework wraps its decode forward in stream capture, recording each
kernel's function handle, arguments, grid and dependencies, and replays
the instantiated graph per batch bucket. The kernels those graph nodes
point at come from three classes with different determinism regimes, and
every measured cell records which class each kernel belongs to
(maintainer direction, 2026-08-25):

- Triton just-in-time kernels (framework-authored kernels and the
  compiled-fusion output) are built at runtime per specialization and
  architecture through PTX and then SASS, cached on disk. They are
  reproducible for a fixed framework pin, toolchain and architecture
  once autotuning is pinned, and the campaign verifies that claim by
  harvesting the caches twice from clean state and asserting
  byte-identical manifests.
- Wheel-precompiled CUDA C++ kernels ship as fatbins whose SASS is fixed
  by the wheel hash; embedded PTX is extracted where present.
- Closed libraries (cuBLAS and cuBLASLt) ship SASS only, and their
  per-shape variant selection is a runtime heuristic: the campaign
  records the selected kernel name per shape and notes that a captured
  graph freezes the selection for its replays. A variant flip between
  captures at one shape has already been observed once and is the
  motivating instance.

The two frameworks genuinely differ in their code objects even where the
mathematics agree, so implementation identity is always per framework.
The deterministic extraction (per-kernel PTX and SASS digests with the
compile configuration) fills the implementation-reference contract the
calibration design freezes, is owned by the VLLM-12 and SGL-10 producers
with COMP-6's joins, and is the static complement to the dynamic SASS
traces the Accel-Sim sidecar consumes.

## The deployment target and the closed loop

The campaign's deployment target is a disaggregated cluster of 40 decode
nodes and 16 prefill nodes, eight GPUs each, 448 ranks (maintainer
direction, 2026-08-25). The end-to-end loop closes without measuring at
that scale: the real frontends run their schedulers for both pools over
simulated GPUs, per-token compute comes from the single-GPU dummy-weight
lookup record, and communication splits at the node boundary. Intra-node
collectives ride a declared constant (the NVLink path stays a black box
for now). Inter-node communication charges a declared constant for
submitting the doorbell and work-queue entry over PCIe to the RNIC, and
everything after that belongs to the packet simulator, which already
carries the RNIC, congestion control and fabric. Placement pins every
simulated GPU and NIC to a physical location through the placement and
fabric manifests, which is what makes the two pools sit at different
places on the same fabric. Landed: PLACE-4 and PLACE-5 (the 448-rank
physical target placement), TRAF-61, TRAF-62 and TRAF-64 (the bounded
and 448-rank target-topology prefill-to-decode packet KV handoff with
tail-free Ring-CAM sizing), and CORE-52 (live 56-engine / 448-worker
host retention and routing). Remaining owners: CORE-51 (with CORE-53
lookup-record pricing), with the constant arms
riding the existing collective-floor and registration mechanisms rather
than new ones.

Single-stream verification (2026-08-25): across every captured cell so
far (both models, tensor-parallel one through four, expert parallel,
graph and eager, about 1.5 million kernel records), every compute and
collective kernel executed on exactly one stream per run with zero
cross-stream overlap, so kernel order is total and a step's compute time
is the sum of its kernels plus gaps at these default configurations.
The claim is verified for the pinned vLLM; the SGLang capture arm
repeats the check when it lands, and any opted-in overlap feature must
re-verify before its cells are priced by summation.

## The lookup record and its keys

The campaign's product is one unified lookup record per campaign
(COMP-64): kernel-cycle decompositions keyed so the simulator can price
any step by lookup, compiled into the existing profile-table and
device-model service-entry forms rather than a second authority.
Scouting evidence (2026-08-25) sharpens the record's granularity:
family-level efficiency surfaces do not transfer across models (median
error 99.4 percent on the donor-covered 35.3 percent of a step, with
the closed library selecting different kernel variants per model and
shape regime), so entries key on implementation identity and every new
model column measures at least one anchor per kernel specialization.
The declared input-dependency contract (maintainer direction,
2026-08-25):

- A decode entry's key is the batch plus the per-request KV lengths.
  For a dense model that key is complete: the token values change no
  work, so every input prices identically at the same key. Content
  enters through exactly one door, MoE expert routing, whose
  per-token load split is captured evidence and keyed separately.
- A prefill entry's key is the computed new tokens plus the existing
  context. A radix or prefix hit is not a separate mechanism: it moves a
  request along those two axes (fewer computed tokens, more existing
  context), and the frameworks' own schedulers report both numbers per
  step, so cache effects price through the same key.
- Where the framework's compile step exposes the decode graph, the
  kernel list is inferred statically at compile time and cross-checked
  against the runtime recording; program-counter sampling attributes
  in-kernel cycles where the profiler grants it.

## Models beyond node memory

A frontier MoE column is filled without hosting the full checkpoint. The
standing kernel-time determinism ruling makes a kernel constant a pure
function of kernel family, phase, shape inputs and architecture profile,
so the column needs the model's kernel families at their deployment
shapes, not its full working set. The fleet arithmetic decides the route:
a 2.8T-parameter MXFP4 checkpoint is roughly 1.4 TB of weights, against
1.6 TB of total HBM across all five A100 nodes (twenty GPUs of 80 GB) and
about 1.15 TB across all three GH200 nodes (twelve GPUs of 96 GB), before
any KV or activation memory and atop an inter-node path that runs NCCL
over the kernel socket transport. Full-model serving capture for that
class is therefore out on this fleet.

Physical capture never requires the real checkpoint: the frameworks
instantiate the architecture with dummy-weight loading, so no download
and no real inference is involved, and only the resident parameter bytes
of the instantiated depth bound the target (maintainer direction
2026-08-24). The route: COMP-54 extracts the structure half from the
model configuration alone, and COMP-59 owns the reduced-depth
same-geometry physical capture envelope, now with dummy weights, that
supplies observed implementation identities and per-expert load grids on
the reachable targets. That
envelope is its own declared identity: it never claims the full
checkpoint's routing population, weights or end-to-end makespans. Numeric
format keeps cells honest per target: a native MXFP4 checkpoint executes
different kernel implementations on SM80 than on SM90, and the dispatch
signature separates them.

## vLLM matrix (pinned v0.27.1)

| Target | granite-3.0-1b-a400m-instruct | Qwen3.8-27B | DeepSeek-V3 | Kimi K3 |
|---|---|---|---|---|
| A100-SXM4-80GB | **blocked**: COMP-45 cycle-normalized protocol, then capture (VLLM-12, COMP-6), after the landed COMP-53 amendment. Retained non-filling evidence exists: the void [a100_kernel_constants_v1](../../examples/a100_kernel_constants_v1/RESULTS.md) and [a100_graph_launch_v1](../../examples/a100_graph_launch_v1/RESULTS.md) measured granite kernel families as microbenchmarks outside the framework chain | **planned**: follows the granite cells; single-GPU fit (about 56 GB of BF16 weights on an 80 GB part) with TP 1, 2 and 4 sweeps on the NV4 mesh; pin support verified at the extraction freeze | **blocked**: COMP-59 must qualify the reduced-depth envelope on the SM80 lane | **blocked**: COMP-59 must qualify the reduced-depth envelope on the MXFP4-on-SM80 lane |
| GH200 | **partial**: the candidate [local Hopper study](../../examples/hopper_kernel_cycle_candidate_v1/RESULTS.md) publishes Nsys service for 12 exact TP1 graph and eager scouting cells. The 1,212-cell registered grid, GH200 counters, retained route loads, code objects and other TP widths are absent under COMP-72, COMP-5 and COMP-71 | **planned**: after the registered environment qualification; single-GPU fit with headroom | **partial**: the same candidate study publishes three four-layer prefill rows and one four-layer decode row as MEASURED, plus four 61-over-4 full-depth rows as DECLARED. MTP, full-depth silicon, GH200 counters, retained route loads and other TP widths are absent | **blocked**: COMP-59 must qualify the reduced-depth envelope on SM90 |
| GTX 1660 Ti (TU116) | **anchor**: [compute_fidelity_v1](../../examples/compute_fidelity_v1/RESULTS.md) and [host_step_cost_v1](../../examples/host_step_cost_v1/RESULTS.md); never fills | not planned | not planned | not planned |
| H100, B100, B200 | **derived** (COMP-52); fail closed today | **derived** (COMP-52) | **derived** (COMP-52) | **derived** (COMP-52) |
| AMD slot | unbound | unbound | unbound | unbound |

## SGLang matrix (pinned main commit bfeae4e)

| Target | granite-3.0-1b-a400m-instruct | Qwen3.8-27B | DeepSeek-V3 | Kimi K3 |
|---|---|---|---|---|
| A100-SXM4-80GB | **planned**: the SGL-10 producer follows the vLLM cell on the same qualified environment | **planned**: follows the vLLM cell; pin support verified at the extraction freeze | **blocked**: COMP-59 must qualify the reduced-depth envelope after the vLLM route lands | **blocked**: COMP-59 must qualify the reduced-depth envelope after the vLLM route lands |
| GH200 | **planned**: vLLM's partial retained rows do not transfer across framework identity | **planned**: after the environment qualification | **planned**: no retained SGLang silicon row exists; vLLM's candidate service does not transfer | **blocked**: COMP-59 must qualify the reduced-depth envelope on SM90 |
| GTX 1660 Ti (TU116) | **anchor**: [sglang_host_step_v1](../../examples/sglang_host_step_v1/RESULTS.md) Turing host profiles; never fills | not planned | not planned | not planned |
| H100, B100, B200 | **derived** (COMP-52); fail closed today | **derived** (COMP-52) | **derived** (COMP-52) | **derived** (COMP-52) |
| AMD slot | unbound | unbound | unbound | unbound |

## Fill order

Maintainer direction (2026-08-24): measured silicon leads on the
reachable GPUs, and the sidecar is demand-driven.

1. COMP-54 extraction enumerates each column offline for both frameworks
   (landed for Granite, Qwen3.8-27B, Qwen3-32B-FP8, DeepSeek-V3 and
   Kimi K3); every later column enters the same way.
2. A100 granite cells: with the COMP-53 amendment landed, run the COMP-45
   cycle-normalized protocol, then the vLLM capture and measurement
   campaign, then the SGLang cell on the same environment.
3. GH200 lane: qualify the CUDA 12 aarch64 environment under COMP-5,
   then repeat the granite cells.
4. Qwen3.8-27B cells follow the granite cells on each qualified target,
   after its extraction freeze verifies pinned-framework support.
5. Kimi K3 cells enter through the beyond-node-memory route after COMP-59
   lands, with the granite reduced-depth control validated first.
6. Further columns by nomination: extraction first, then rows in the
   same order.
7. The Accel-Sim sidecar (COMP-51, Wave 1B) proceeds only when a
   measured A100 column exposes an explicitly missing exact point that
   measurement cannot serve; it never substitutes for a measurable
   kernel, and it never appears on a non-A100 row.

## Update discipline

Every cell transition lands in the same change as the evidence it
cites: a study `RESULTS.md`, a dataset manifest or a device release. A
transition to measured requires a non-void study; a void run leaves the
cell state unchanged and links the retained findings. Cells never carry
numbers. The matrix is reconciled at integration time together with the
registry, so a cell claim without its owning task or evidence link is a
violation of the same kind as an unregistered deferral.
