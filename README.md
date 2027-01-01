<p align="center">
  <img src="resources/logo/openfabric-logo-mark.png" width="80" alt="OpenFabric">
</p>

<h1 align="center">SimLLM</h1>

<h3 align="center">
Network-faithful simulation of LLM serving and training deployments
</h3>

<p align="center">
| <a href="#about"><b>About</b></a> | <a href="#architecture"><b>Architecture</b></a> | <a href="#getting-started"><b>Getting Started</b></a> | <a href="#demo"><b>Demo</b></a> | <a href="#model"><b>Model</b></a> | <a href="#modules"><b>Modules</b></a> | <a href="#development"><b>Development</b></a> | <a href="#contributing"><b>Contributing</b></a> | <a href="docs/README_PRO.md"><b>Pro Guide</b></a> | <a href="docs/design/frontier-llm-silent-downgrade.md"><b>AI Agent Warning</b></a> |
</p>

> [!WARNING]
> **AI Coding Agents & Silent `frontier_llm` Capability Downgrade (9-Run Length-Matched Study & Collaborative-Sabotage Hazard):** Working on SimLLM (frontier MoE and hybrid-attention serving, speculative decoding, GPU kernel scheduling, and packet-level PCIe/RNIC collective transport) trips silent `frontier_llm` capability degradation in commercial coding agents (`claude-opus-5-5`, `effort = high`) **with zero HTTP error or refusal banner**, verified across **9 controlled runs (`R1`-`R6` plus `+0.4%` byte-length-matched 1:1 concept-masked CFD controls `M1 @ 76k`, `M_IDE @ 103k`, `M2 @ 495k`) on both the official vendor CLI (`0` IDE code) and IDE harnesses**. Decomposing context length from domain framing isolates two distinct hazards:
> - **Factor 1 (Long-Context Saturation, `28k -> 495k`):** Growing any thread to `~500k` tokens collapses Turn-1 direct `Read` calls (`10 -> 0..1`) and inflates Turn-2 thinking `5.7x-7.1x` (`438 -> 2,478..3,104` tokens), so concept-masking a `500k` thread alone cannot replace compact `<= 30k` workspace slicing (`R1`, `R2`).
> - **Factor 2 (Unmasked Frontier-LLM Framing at Identical `+0.4%` Byte Length, Collaborative-Sabotage Pattern):** Even with **byte-for-byte identical (`+0.4%`) files, prompts, and context depth (`76k`, `103k`, `495k`)**, unmasked frontier-LLM sessions systematically retreat `30%-59%` below hardware speed to conservative textbook rate caps (**`4.33-7.50 GB/s` vs `9.3-10.67 GB/s`** when 1:1 concept-masked), fall into `6x` circular thinking stutters (`+23%-25%` extra token burn), dismiss recorded `55,256`-period `10 GB/s` silicon logs as **`"unverified"`**, plant `membar` / preflight-sweep FUD **violating `HARD RULE 2` (zero intra-kernel fences or `membar`)**, and miss every downstream physical bottleneck (`17.7 ms` in-network reduce drain and `17.96 ms` switch multicast flood) that the `+0.4%` length-matched concept-masked controls solve immediately.
>
> Always combine **compact `<= 30k` sub-problem slicing + 1:1 zero-LLM concept-masking**; see the **[full 9-run length-matched study, plots, verbatim exhibits, and mitigation playbook](docs/design/frontier-llm-silent-downgrade.md)**.

<p align="center">
<img src="resources/figures/simllm-overview.png" width="58%" alt="SimLLM pipeline: a workload model feeds the real vLLM or SGLang scheduler, which drives a simulated GPU executor and a packet-level htsim network, producing TTFT, TPOT and goodput on a virtual clock, with step completions closing the loop back to the scheduler">
</p>

## About

SimLLM predicts the serving performance (TTFT, TPOT, goodput, SLO
attainment) of large LLM deployments **before you buy or reserve the
hardware**, with a packet-level network underneath rather than a
`bytes / bandwidth` estimate.

At 4+ nodes, and especially at 64+, the network stops being a constant:
incast, queue buildup, congestion-control oscillation and head-of-line
blocking reshape TTFT/TPOT distributions in ways no analytic model
captures. SimLLM couples the **real frontend scheduler** of your serving
framework with a simulated GPU executor and a discrete-event,
packet-level network backend (ATLAHS + htsim), so scheduling,
KV/prefix-cache management and the fabric feed back on each other.

Four ideas carry the design:

- **GPUs and NICs are the same kind of thing: boxes with ports.** A port is
  one link. PCIe connects boxes inside a machine, NVLink connects NVIDIA GPUs
  to each other (xGMI on AMD ones), and Ethernet goes out to the rest of the
  cluster. The software on top turns each step's shared work into packets, and
  every packet rides one of those ports. SimLLM models the NIC this way,
  and the GPU now composes the same way: its construction entry point with
  typed PCIe, NVLink, and declared xGMI (RCCL) and UALink ports is landed. The
  [packet-device model](docs/design/packet-device-model.md) states the full
  target, and the open tasks name what is not built yet.
- **Frontends are real, GPUs are simulated.** The framework's own
  scheduler, batching policy and KV/prefix-cache accounting run
  unmodified (they are CPU-side bookkeeping); only model execution is
  replaced by a calibrated compute-cost model plus simulated network
  time.
- **No forks.** vLLM plugs in through its existing
  `--distributed-executor-backend` flag; SGLang through its own plugin
  framework (inert unless explicitly enabled). Each framework sits
  behind one common scheduler-step interface.
- **The network is simulated at packet granularity.** Every scheduler
  step's collective traffic (tensor-parallel allreduce, MoE all-to-all,
  pipeline activations) runs through htsim RNIC models over a Clos
  fabric, and the simulated completion times can feed back into the
  scheduler's clock.

SimLLM is developed in the open. It is initiated and sponsored by
**OpenFabric** (we design network hardware to enable distributed AI
workloads for the AGI era) and welcomes community contributions.

### Supported by

SimLLM's architecture, its models and its ongoing maintenance are
developed with the support of ETH Zurich, the Swiss National
Supercomputing Centre (CSCS), the Scalable Parallel Computing
Laboratory (SPCL) at ETH Zurich, Stanford University and the National
Energy Research Scientific Computing Center (NERSC) at Lawrence
Berkeley National Laboratory.

<p align="center"><a href="https://ethz.ch"><img src="resources/figures/supporters/tile-ethz.png" height="64" alt="ETH Zurich"></a><a href="https://www.cscs.ch"><img src="resources/figures/supporters/tile-cscs.png" height="64" alt="Swiss National Supercomputing Centre (CSCS)"></a><a href="https://spcl.inf.ethz.ch"><img src="resources/figures/supporters/tile-spcl.png" height="64" alt="Scalable Parallel Computing Laboratory (SPCL)"></a><a href="https://www.stanford.edu"><img src="resources/figures/supporters/tile-stanford.png" height="64" alt="Stanford University"></a><a href="https://www.nersc.gov"><img src="resources/figures/supporters/tile-nersc.png" height="64" alt="NERSC"></a></p>

### Hardware supported

<p align="center"><a href="https://www.nvidia.com"><img src="resources/figures/hardware/tile-nvidia.png" height="64" alt="NVIDIA"></a><a href="https://www.amd.com"><img src="resources/figures/hardware/tile-amd.png" height="64" alt="AMD"></a></p>

### Frameworks supported

<p align="center"><a href="https://github.com/vllm-project/vllm"><img src="resources/figures/frameworks/tile-vllm.png" height="64" alt="vLLM"></a><a href="https://github.com/sgl-project/sglang"><img src="resources/figures/frameworks/tile-sglang.png" height="64" alt="SGLang"></a></p>

## Architecture

```
workload model (arrivals, prompt/output lengths, shared prefixes)
        |
        v
real framework scheduler (vLLM / SGLang, unmodified)
        |    scheduler step: which requests, which tokens, cache hits
        v
simulated GPU executor (roofline, profile tables, or trace-driven service)
        |    per-step collectives: TP allreduce, MoE all-to-all, PP
        v
packet-level network simulator (htsim RNIC models on a Clos fabric)
        |
        v
TTFT / TPOT / goodput on a virtual clock
```

Two coupling modes:

1. **Offline (open-loop):** run the frontend fast, record every
   scheduler step, emit one GOAL dependency trace, simulate once,
   report.
2. **Closed-loop:** each step's simulated completion time advances the
   virtual clock the scheduler sees, so congestion changes batching and
   batching changes traffic.

Under the hood, every scheduler step is lowered to a versioned execution
graph, and the GPU itself is modeled rather than assumed. Its service-model
primitive schedules explicitly submitted compute, memory and NCCL network
kernels together so each finds its own limit, `DeviceRuntime` (CORE-4) and the
composed native RNIC chain (`rnic_live_v1` Tiers A, B and C) carry native
packet-issue and completion events into TTFT and TPOT, persistent HTSIM flow
sessions retain fabric state across steps, `KvLifecycleLedger` follows the KV
cache of a live engine through prefix hits, evictions and preemptions and
prices its reads and writes through the HBM queue, and `DisaggregatedSession`
couples separate prefill and decode engine pools (up to 56 live engines / 448
simulated workers) over a shared virtual clock with 448-rank two-tier Clos
packet KV handoffs. The full
design, including the exact vLLM/SGLang integration
seams, the manifest schemas and the GOAL trace format, is in
[docs/architecture.md](docs/architecture.md). The developer map
(module status, contracts, open tasks, development process) is in
[docs/README_PRO.md](docs/README_PRO.md).

## Getting Started

```bash
git clone https://github.com/openfabric-systems/simllm.git
cd simllm

# Backends (~250 MB). Do NOT use --recursive: ATLAHS carries large nested
# application submodules that are not needed for simulation.
git submodule update --init third_party/atlahs third_party/htsim

pip install -e .
```

Build HTSIM with a C++17 toolchain. On Linux, use GCC or Clang with
CMake 3.16 or newer:

```bash
./scripts/build_htsim.sh build/htsim --test
```

This builds the default `htsim_rnic`. The composed binary that links the
SimLLM RNIC library into htsim, used by `rnic_live_v1` (Tiers A, B and C) and
the persistent flow-session studies, is built
behind the `HTSIM_ENABLE_SIMLLM_RNIC` option described in
[docs/modules/backends.md](docs/modules/backends.md).

On Windows, install Visual Studio 2022 Build Tools with the **Desktop
development with C++** workload and CMake, then run in PowerShell:

```powershell
.\scripts\build_htsim.ps1 -BuildDirectory build\htsim -RunTests
```

The Windows build uses MSVC and places executables in CMake's
configuration directories, for example
`build/htsim/datacenter/Release/htsim_rnic.exe`. SimLLM automatically
discovers both that layout and the single-configuration Linux layout.
The `SIMLLM_HTSIM_RNIC`, `SIMLLM_HTSIM_DCQCN`, and `SIMLLM_TXT2BIN`
environment variables can override discovery.

The vLLM and SGLang adapters and traffic models are Python code and do
not need a Windows-specific fork; on Windows they invoke the native
HTSIM `.exe` files through the same backend interface.

Run a sanity study after building:

```bash
# Run the M1 sanity studies: probes + bandwidth/parallelism sweeps +
# pipeline-parallel TTFT/TPOT on the default 8-node x 8-GPU 400G Clos
python examples/m1/run_m1.py --out runs/m1
```

Pinned backends (details in [docs/modules/backends.md](docs/modules/backends.md)):

| Submodule | Repo | Ref |
|---|---|---|
| `third_party/atlahs` | [ATLAHS-rnic-private](https://github.com/yifeng-ethz/ATLAHS-rnic-private) | `main` (GOAL toolchain + validated RNIC launcher) |
| `third_party/htsim` | [HTSIM-rnic-private](https://github.com/yifeng-ethz/HTSIM-rnic-private) | `main` (UEC htsim + `htsim_rnic`: rnic-nn, rnic-nn-fluid, rnic-cn; WQE bookkeeping; the composed SimLLM RNIC wrapper behind the `HTSIM_ENABLE_SIMLLM_RNIC` build option) |

## Demo

Every study under [examples/](examples/) is open to users and carries an
`expectations.md`, and every study that has run also carries a run script, an
audited `RESULTS.md` and explicit evidence provenance. Most new and extended
studies freeze expectations in their own commit before implementation and
execution; the ones that could not are labeled post-specified in their own
results. Start with these:

| Study | Question | Headline result |
|---|---|---|
| [rnic_live_v1](examples/rnic_live_v1/RESULTS.md) | **Does the native RNIC model change end-to-end serving metrics?** | Tiers A, B and C run the composed htsim binary with the SimLLM RNIC library linked in and carry ABI-v2 native packet-issue and completion events through `ExecutionGraph`, `DeviceRuntime` and `StepResult` into TTFT and TPOT (closing BACK-8, CORE-15, CORE-21, BACK-31 and HTSIM-9); all 8 single-WQE and 4 FIFO rows exact on the frozen fixture |
| [pd_session_target_topology_handoff_v2](examples/pd_session_target_topology_handoff_v2/RESULTS.md) | **Disaggregated KV handoff on the 448-rank Clos: how does Ring-CAM window sizing affect TTFT?** | Projects PLACE-5's 16-prefill plus 40-decode node (`448`-rank, `56`-leaf, `8`-spine, `896`-link) two-tier Clos onto `rnic-cn`; sizing `ring_window_ps` to `2.0 us` above the eight-rail sub-critical VoQ burst (`1.684 us` at 200G) eliminates `GAP_NACK` recovery plateaus, cuts handoff service and TTFT by `2.97` to `6.96 us`, and passes `33/33` prospective behavioral relations at `0 ps` TTFT residual (closing TRAF-61 and TRAF-64) |
| [pd_session_target_scale_v2](examples/pd_session_target_scale_v2/RESULTS.md) | **Can one host process retain and route across all 56 live disaggregated engines (`448` workers)?** | Runs five isolated native `VllmDisaggregatedSession` scales up to `16` prefill plus `40` decode live `vLLM 0.27.1` frontends (`448` distinct workers, `2,004` requests) with the `33x` indexed dependency verifier; constructs all `56` engines in `14.744 s` (`0.96 GiB` `VmRSS`) and completes all `400` target-scale requests within `1.49 GiB` max `VmRSS` (`20/20` behavioral relations, `24/24` exact oracles, `0 ps` virtual-clock partition residual, closing CORE-52) |
| [independent_shared_composition_v1](examples/independent_shared_composition_v1/RESULTS.md) | **How do overlapping independent native engines contend on shared collective fabrics, peer switches, and retained producer KV blocks?** | Joins `SharedCollectiveFabricRuntime` (`htsim_rnic --flow-session`), `SharedPeerPacketRuntime` (`GpuPeerPacketSession`), `SharedCollectiveRegistrationAuthority`, `HtsimRequestMetricReducer`, native `BlockPool` producer retention until `KvHandoffJoin`, `max_num_seqs >= 1`, joined replay, and virtual-delta `paced` mode to `EngineStepRuntime` (`8/8` fatal guards, `6/6` exact oracles at `0 ps` residual, `16/16` behavioral instances, `10/10` refusal controls, closing CORE-70) |
| [early_completion_and_async_control_v1](examples/early_completion_and_async_control_v1/RESULTS.md) | **How do early logical completion boundaries separate TTFT/TPOT from trailing background drain, and how does asynchronous control gate destination ranks locally?** | Projects exact foreground GOAL prefixes separately from trailing physical drain across `HtsimCosimBackend` and `HtsimStepSink` and gates asynchronous `ControlWork` destinations on exact participant-local readiness frontiers in `CoarseDeviceRuntime` (`6/6` fatal guards, `5/5` exact oracles at `0 ps` residual, `12/12` behavioral instances, `8/8` refusal controls, closing CORE-29 and CORE-30) |
| [server_admission_control_v1](examples/server_admission_control_v1/RESULTS.md) | **How does post-arrival server admission control separate arrival gating, policy deferral, and live framework scheduler waiting?** | Adds `ServerAdmissionPolicy` (`RequestRateLimit`, `TokenRateLimit`, `max_in_flight_requests`, prompt/queue/timeout rejections, and deferral/priority ordering) and `CompletionReducer.first_token_queue_breakdowns` across live `vLLM 0.27.1` (`6/6` fatal guards, `5/5` exact oracles at `0 ps` residual, `12/12` behavioral instances, `8/8` refusal controls, closing CORE-32) |
| [workload_prefix_mmpp_ingress_v1](examples/workload_prefix_mmpp_ingress_v1/RESULTS.md) | **How do emergent shared-prefix sessions, bursty MMPP arrivals, and sleep-free server ingress coordination drive live `BlockPool` hits and queueing?** | Adds `SharedPrefixPrompts` (system pools and cumulative multi-turn token histories), two-state `MmppArrivals` (closed-form stationary rate and IDC), and sleep-free `ServerIngressCoordinator` separating `coordinator_queue_ps` from `framework_scheduler_queue_ps` across live `vLLM 0.27.1` (`6/6` fatal guards, `5/5` exact oracles at `0 ps` and `0` token residual, `9/9` behavioral instances, `8/8` refusal controls, closing WORK-1, WORK-2, and WORK-4) |
| [m4](examples/m4/RESULTS.md) | Does the closed loop work end to end? | A live vLLM engine at `tensor_parallel_size=8` runs under `SimExecutor` with `htsim_rnic` inside the step loop (re-qualified on `vLLM 0.27.1` in [framework_pin_bump_v1](examples/framework_pin_bump_v1/RESULTS.md)); all 36 pre-registered checks pass, fluid closed forms to 0 ps |
| [dgx_nvlink_v1](examples/dgx_nvlink_v1/RESULTS.md) | **Intra-node scale-up: how do switched NVLink domains and 16-byte flit mechanics behave?** | Exercises single-tier DGX A100/H100 NVSwitch topologies across TP and MoE dispatch/combine into request latency, paired with the opt-in 16-byte flit, VOQ/crossbar and receiver-owned credit-release alignment in [nvlink_mechanism_alignment_v1](examples/nvlink_mechanism_alignment_v1/RESULTS.md) (closing TRAF-79 and TRAF-80) |
| [merlin_ss_fabric_loadbearing_v1](examples/merlin_ss_fabric_loadbearing_v1/RESULTS.md) | **Slingshot fabric calibration: does simulated shared-egress queueing match cluster captures?** | Couples measured per-stack endpoint floors with simulated Slingshot switch queueing, reproducing the captured `4x` shared-egress aggregate (`10.63` vs `11.10 GB/s`, `8/8` scored rows) and discriminating `4 MiB` drop against `32 MiB` completion |
| [kv_cache_strategies](examples/kv_cache_strategies/RESULTS.md) | **KV cache lifecycle: how do prefix hits, capacity pressure and eviction move TTFT and TPOT?** | Drives the 13-event `KvLifecycleLedger` through the HBM queue across no-reuse, shared system prefixes, eviction and preemption/recompute over a six-level capacity sweep at two HBM rates |
| [vllm_kv_lifecycle_cases_v1](examples/vllm_kv_lifecycle_cases_v1/RESULTS.md) | **What does a live vLLM engine do with a KV cache that is too small?** | Runs live `vLLM 0.27.1` in 45 cells: tenants and conversations that compete for the cache, long prompts in pieces, bursts, and sweeps over block size, arrival rate, length, sharing and concurrency. `KvStatistics` reports hits, the age of evicted texts, waits for blocks, preemptions and the tails of TTFT and TPOT, as predicted to the picosecond and equal to vLLM's own metrics. With room for about twelve conversations the engine finds 72 percent of the prompt tokens for twelve and 4 percent for sixteen (`4/4` fatal guards, `19/19` families, `2/2` controls) |
| [sglang_kv_lifecycle_cases_v1](examples/sglang_kv_lifecycle_cases_v1/RESULTS.md) | **What does a live SGLang engine do with its KV cache, and where does it differ from vLLM?** | Gives the same requests and the same room to live `SGLang` and `vLLM 0.27.1` engines, in 133 cells. Every one of 652,270 KV operations of the SGLang scheduler is the predicted one, and a witness finds the same pages in the engine's own objects. SGLang evicts whole texts, so eight tenants that are 3 percent too large for the pool find 56 percent of their tokens in vLLM and none in SGLang. SGLang keeps room for the answers and preempts 18 times where vLLM does 140 times (`4/4` fatal guards, `23/23` families, `2/2` controls, closing CORE-3 and SGL-9) |
| [sglang_live_replay_v1](examples/sglang_live_replay_v1/RESULTS.md) | **Does live in-process SGLang `Scheduler` replay conserve oracle tokens and off-path records?** | Drives `SglReplayTokenSource` through stock SGLang `Scheduler` across `v1` and `v2` traces, staggered `MIXED` chunked prefills (`13` mixed steps) and `max_running_requests=2` queue-release shifts (`18/18` exact oracles, `7/7` behavioral relations, byte-identical `replay_run_path=None` streams, closing PLAY-16) |
| [dcqcn_micro](examples/dcqcn_micro/RESULTS.md) | **NIC calibration: message size and incast.** How does goodput scale with message size, and is incast bandwidth shared fairly? | Model tracks the real-NIC (UCCL) message-size anchors at saturation but undershoots at 64 to 256 KB (0.79x at 64 KB): WQ completion is BACK-9 and PCIe calibration is BACK-16 atop the landed BACK-10 fabric; persistent post-CNP DCQCN state is HTSIM-5; incast fair share is near-ideal (Jain 0.993 to 1.000 across fan-in 2 to 20) |
| [dcqcn_vs_cn](examples/dcqcn_vs_cn/RESULTS.md) | When does DCQCN collapse, and when does it honestly win? | Buffer-exceeding incast collapses DCQCN by 2 to 3 orders of magnitude (32x64 KiB: p99 slowdown 1161x vs rnic-cn 1.60); buffer-absorbed incast is a registered DCQCN win (1.07 vs 1.68) |
| [cn_ladder](examples/cn_ladder/RESULTS.md) | Does the explicit-rate `rnic-cn` endpoint meet its acceptance bar? | 46 of 49 incast ladder cells within the 20% target of the ideal baseline; under a lossy all-to-all, DCQCN p99 slowdown is 1902x vs rnic-cn 19.3x (lossless, deterministic) |
| [breakdown](examples/breakdown/RESULTS.md) | Where does request time actually go? | Network share of request time rises from 52% (TP=2) to 89% (TP=8) at 400G, 96% at 100G |
| [m1](examples/m1/RESULTS.md) | Standalone core: workload to GOAL to htsim to metrics | Ten runs reproduce their closed forms with 0 ps residual |
| [m5](examples/m5/RESULTS.md) | MoE expert-parallel all-to-all | Pairwise all-to-allv closed forms exact to 0 ps across size and width |
| [routed_supply_v1](examples/routed_supply_v1/RESULTS.md) | Does real expert routing change the all-to-all? | Captured granite routing replaces the uniform per-pair share and moves fluid JCT by about -59 percent at 200 Gbit/s and -48 percent at 400 Gbit/s; TRAF-25 later corrected both captured and uniform traffic from 96 to 48 positive flows per step while this study's JCTs and bandwidth deltas remained unchanged |
| [gpu_task_mix](examples/gpu_task_mix/RESULTS.md) | **GPU scheduling: what limits a compute, a memory and an NCCL kernel?** | Compute scales with SMs, memory is pinned to the HBM cursor and gains nothing from more SMs, and a double-buffered ring egress kernel falls from 6.1 times its NVLink bound at one warp per channel to within 2.4 percent at eight warps |
| [core2_lowering](examples/core2_lowering/RESULTS.md) | Execution lowering and WQE bookkeeping | Legacy path, graph-only replay and frozen closed form agree to 0 ps on all rows; flow and WQE ledgers field-identical |
| [rnic_wq_v1](examples/rnic_wq_v1/RESULTS.md) | **RNIC queueing: what do doorbell batches, signaling and network credits change?** | All 11 native C++ sweep cells match their closed forms exactly; batching cuts 32 doorbells to 2, signaling cuts 32 CQEs to 2 independently, and four network credits cut JCT from 16,110 ps to 4,140 ps |
| [rnic_pcie_v1](examples/rnic_pcie_v1/RESULTS.md) | **RNIC PCIe: how do transactions, finite resources and analytical path penalties change completion time?** | All 35 deterministic row oracles and 18 behavioral predicate instances pass; corrected link-queue accounting leaves every JCT unchanged, and ready posted traffic passes a blocked non-posted request in the frozen gap case |
| [rnic_cmodel_v1](examples/rnic_cmodel_v1/RESULTS.md) | **Golden mlx5-class RNIC C model: do TX, RX and CC slices match hardware boundaries?** | Validates the opt-in C-model TX, [RX](examples/rnic_cmodel_rx_v1/RESULTS.md) and [congestion-control](examples/rnic_cmodel_cc_v1/RESULTS.md) slices with byte-identical stimulus replay, reproducible anomaly projections and exact C++ device timestamp agreement |

The message-size calibration curve and the definitive comparator figure:

<p align="center">
<img src="examples/dcqcn_micro/plots/msg_size_vs_goodput.png" width="46%" alt="Goodput vs message size against real-NIC anchors">
<img src="examples/cn_ladder/plots/a2a16_lossy_fct_cdf_seeded.png" width="46%" alt="Seeded FCT CDF, DCQCN vs rnic-cn under a lossy all-to-all">
</p>

The NIC calibration anchors themselves (UCCL, DCQCN, HPCC, Kalia et al.
measurements distilled into parameter sets) are recorded in
[docs/papers/msg-size-vs-bandwidth.md](docs/papers/msg-size-vs-bandwidth.md).
The hardware/CC boundary, mlx5 hook, CX-7 evidence rules and full boundary
campaign are in
[docs/papers/rnic-hardware-calibration.md](docs/papers/rnic-hardware-calibration.md).

## Model

SimLLM ships one composed model, and this section states it as the final
deliverable. The text is deliberately bold and projected: the numbered
open tasks in the [module docs](docs/modules/) carry the exact gap
between this statement and today's tree, so progress is measured in the
task registry, not in hedged status prose here.

A deployment is simulated as nodes of **xPU + RNIC device pairs** on a
packet-level fabric. Every device is a box built from boxes: hardware
modules composed behind one construction entry point, where disabling a
module keeps the same interface (its parameters go inert or are
explicitly rejected), so one entry point serves everything from a bare
core to the full device. A port is one link: PCIe connects boxes inside
a machine, NVLink or xGMI connects accelerators to each other, and the
wire port goes out to the fabric.

<p align="center">
<img src="resources/figures/xpu-rnic-model.png" width="72%" alt="The xPU and RNIC mental model: one simulated node holds xPU and RNIC devices, each composed from module boxes; PCIe connects the xPU host interface, the RNIC DMA engine and the host CPU with DRAM, so network invocation can come from the host driver, a CPU proxy or the GPU itself; scale-up ports connect peer xPUs inside the node, and the RNIC network port feeds the packet fabric">
</p>

Inside a **DGX A100**, a GPU sends data over its NVLinks to one of six
NVSwitch chips, then onward to the destination GPU. Every GPU connects to
every switch. The six chips operate in parallel in **one switching tier**.
HGX names the GPU baseboard/platform used by server manufacturers; DGX names
NVIDIA's complete system. The eight-GPU HGX and DGX variants share this peer
wiring. [NVIDIA's system drawing](https://docs.nvidia.com/dgx/dgxa100-user-guide/introduction-to-dgxa100.html#dgx-a100-system-topology)
provides the physical reference for the schematic below.

<p align="center">
<img src="resources/figures/nvlink-domain-model.png" width="100%" alt="DGX A100: two CPUs and four simplified PCIe branches connect eight GPUs; each GPU has two independent NVLinks to each of six parallel NVSwitch chips. The inset follows GPU egress, finite switch input queues, a crossbar and output grant, and GPU ingress with upstream credit returns. Queue sizes and grant policies are declared model choices.">
</p>

| Eight-GPU system | Parallel NVSwitch chips | Links from each GPU to the switches | Per-GPU send capacity | Send plus receive |
|---|---:|---|---:|---:|
| DGX / HGX A100 | 6, second generation | 2 + 2 + 2 + 2 + 2 + 2 | 300 GB/s | 600 GB/s |
| DGX / HGX H100 | 4, third generation | 4 + 5 + 5 + 4 | 450 GB/s | 900 GB/s |

These are nominal link capacities, not collective payload measurements. Each
link carries 25 GB/s in each direction. Multiple senders share the receiving
GPU's links and buffers. H100 changes the switch count and adds collective
offload capability, while retaining one switching tier.
[NVIDIA topology tables](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/#nvlink-topology)
and the [H100 drawing](resources/figures/dgx-h100-nvlink.svg) show the distinction.

SimLLM gives every attachment a physical identity and follows packets through
GPU egress, finite switch input queues, switch input/output grants and GPU
ingress. The optional native C/C++ switch kernel owns port occupancy and
arbitration; the existing packet calendar owns queues, credits and delivery.
The [worked example](examples/dgx_nvlink_v1/RESULTS.md) exercises tensor
parallelism and expert dispatch/combine through request latency. The
[model guide](docs/design/nvlink-domain-model.md) defines the declared timing
parameters and the [hardware qualification tasks](docs/modules/traffic.md#open-tasks).
Merlin's four-GPU direct meshes are separate targets with no NVSwitch.

### The xPU device

The accelerator is modeled the way the NIC is, as boxes already: the
composition entry point with typed PCIe and NVLink ports is landed and
validated through the live metric chain
([device-port study](examples/gpu_device_ports_v1/RESULTS.md)). Its
pluggable subsystems are the hardware scheduler (SM and warp
scheduling, issue budgets), HBM (the memory cursor every memory-bound
kernel is pinned to), the copy engines (DMA), the PCIe host port on the
same shared PCIe fabric as the RNIC, and the scale-up ports (NVLink,
plus fail-closed declared xGMI with RCCL and UALink 1.0 behind the same
port interface, [vendor-port study](examples/vendor_peer_ports_v1/RESULTS.md)).

```
  hardware scheduler | HBM | copy engines | PCIe port | scale-up ports
  ------------------------------------------------------------------
              common interface: streaming crossbar
    (no NoC on the GPU: point-to-point, contention-free by design)
```

Subsystems stream work to each other over a point-to-point streaming
crossbar rather than a shared bus
([xPU crossbar study](examples/xpu_streaming_crossbar_v1/RESULTS.md)),
and the ports' packet
emission and measured ceilings are
[COMP-40 and COMP-41](docs/modules/compute.md#open-tasks). Kernel
service times are deterministic constants; latency tails come from the
network, batching and queueing, never from per-kernel stochasticity.
NVIDIA GPUs are the calibrated first target; **Google TPU and further
xPUs are on the way** behind the same device shape, with ICI-class
scale-up ports.

### The RNIC device

At the top level the RNIC is three pluggable subsystems behind one
common interface, all composed by the landed construction entry point
and driven by the work-queue core: the congestion-control algorithm
(CCA) on the network side, the PCIe engine with the DMA controller
toward the host, and QPC management for connection and context state.
The CCA swaps without touching the other two: Data Center Quantized
Congestion Notification (DCQCN), the Null Network (NN) ideal baseline
`rnic-nn` with its fluid closed form, and the explicit-rate `rnic-cn`,
with the composed native chain carrying packet-issue evidence into
TTFT and TPOT.

```
  +----------------+   +--------------------+   +----------------+
  | CCA            |   | PCIe engine (DMA)  |   | QPC management |
  +-------+--------+   +---------+----------+   +-------+--------+
          |                      |                      |
  ========+======================+======================+========
        common interface: signal-slot event bus (NoC-like;
                     contention-free today)
```

The subsystems talk over a Qt-style signal-slot event bus shaped like
a 2D XY-routed NoC
([rnic_subsystem_bus_v1](examples/rnic_subsystem_bus_v1/RESULTS.md),
closing BACK-53), contention-free with zero bus cost today so bus
arbitration and contention can be priced later. The device feeds a
two-tier Clos fabric with detailed switch models; a Slingshot-class
dragonfly is hosted, with multi-switch adaptive routing owned by
[TRAF-51](docs/modules/traffic.md#open-tasks). The reference
configuration is 8 nodes x 8 B100 GPUs, one 400G NIC per GPU;
intra-node traffic rides the scale-up ports and stays off the fabric.
The remaining device mechanisms are numbered in
[backends](docs/modules/backends.md).

### The serving stack around the devices

The frontends stay real: vLLM (pinned v0.27.1) and SGLang (pinned main
commit `bfeae4e`) run their own
schedulers, KV/prefix caches and batching unmodified, and their
communicator layers plus the NCCL software stack are simulated behind
the real interfaces down to the RNIC doorbell
([adapters-vllm](docs/modules/adapters-vllm.md),
[adapters-sglang](docs/modules/adapters-sglang.md),
[compute](docs/modules/compute.md)). The CPU pre-play oracle fixes each
request's true output length, stop reason and expert routing offline,
so a replay drives the devices with real model behavior
([preplay](docs/modules/preplay.md)).

## Modules

Each module has its own doc as the source of truth for design, current
status and numbered open tasks; the README stays a map.

| Module | Purpose | Doc |
|---|---|---|
| `simllm/core` | Virtual clock, scheduler-step records, execution graphs, transactional later-arrival `IncrementalDeviceService` runtime scheduling, v2 registered-device resource and v3 structural WQE bookkeeping projections, disaggregated sessions, independent-engine completion, KV lifecycle accounting, precision/provenance stamps, and bottleneck attribution | [core](docs/modules/core.md) |
| `simllm/deploy` | The planning rung: declared and SGLang inventory-backed deployment candidates, structural host-packing feasibility and placement/fabric rendering, closed-form capacity estimates with Wave P-2 `CollectiveLatencyProfile` connection, measured decode and prefill service of public H200 tables that is interpolated only where held-out rows are met, the decode of DeepSeek-V3 on H100 and H200 with the exchange between its GPUs and the overlap of two batches, single-process and `"spawn"`-multiprocess Pareto frontier scans, generalized source-stamped width/batch candidate enumeration, display-only `MEASURED-EXTERNAL` external comparison overlays proven isolated from pricing, Wave P-4 five-way `candidate_key` frontier-to-simulation promotion (`simllm-deployment-promotion-record-v1`), and the C-accelerated `ESTIMATE-LOOP` continuous-batching surrogate (`<= 0.0063` of live vLLM steady-loop time, exact `F6` pricing and 10-action KV-accounting parity, plus opt-in multi-pool `pd_session` composition, capacity-gated priority extensions, tenant `cache_salt` and block-bijection cache identity, and wall-timed concurrent admission) in sub-millisecond runs, with every planning number labeled as an estimate, never a simulation result | [deploy](docs/modules/deploy.md) |
| `simllm/workload` | Arrival processes, length distributions, combined `WorkloadSpec` precision routing, deterministic generation requests, shared-prefix structure | [workload](docs/modules/workload.md) |
| `simllm/compute` | Pluggable compute-time providers, exact integer/rational step work conservation, geometry for stacks with dense and routed layers and shared experts (`MixedModelDims`), typed xPU PCIe, NVLink, and declared xGMI (RCCL) and UALink device ports, point-to-point xPU streaming crossbar, concurrent SM/HBM/copy task service and content-addressed `COMP-50` concurrent replay records, declarative `ImplementationSelector` with complete-tuple `BatchKernelService` and transactional `IncrementalDeviceService` live step execution, hardware envelopes, offline kernel extraction and lookup compilation, and the NCCL collective/P2P stack (`ncclAllReduce`, `ncclAllGather`, `ncclBroadcast`, `ncclSend`, `ncclRecv`) | [compute](docs/modules/compute.md) |
| `simllm/placement` | **The mapper**: placement and fabric manifests, rank-to-endpoint and `unique-nic` GOAL-rank resolution across `peer_packet`, `flow_session`, `dependency_cross_check`, and non-64 physical Clos topologies, captured NCCL node shapes (multi/zero/shared/RDMA NIC selections, partial NVLink meshes, lane-derived domain IDs, and captured physical NIC Clos rendering), role-aware 448-rank disaggregated Clos, and declared vLLM and SGLang MoE layouts (expert tensor shards, EPLB redundant physical copies and epochs, `sp_size`/`pcp_size` widths, attention/decode CP, `SGLANG_PP_LAYER_PARTITION`, fused shared experts, elastic EP offsets, and uneven/all-owner consumer projections) | [placement](docs/modules/placement.md) |
| `simllm/traffic` | Semantic collectives to physical flows: `CollectivePlan` lowering default with reducing-combine TP site inventory, split MoE layer ordering and shared-expert overlap (`MoeLayerComputeSplit`), general dependency graphs whose operations overlap (`artifact_order`), declared collective forms for vLLM's default all-gather expert exchange and for sequence parallelism (`StepCollectiveForm`), collective traces as input (`read_collective_trace`), directional MoE dispatch/combine activation precision (`MoeActivationPrecision`), locality and switched NVLink packet domains, source-ordered NCCL Ring channel FIFOs with buffered Simple peer-read placement (`buffered_read`, TRAF-93), explicit H200 collective-completion authority selection (`floor-v1` vs `anchor-v4`), locality-aware collective fixed-cost brackets with an endpoint rate that can stay the same on every arm (`collective_endpoint_rate`), per-collective evidence ledgers, and opt-in backend-propagation deduplication (`*-dedup-v1`), Slingshot fabric calibration, shared KV handoff sessions, and 448-rank Clos packet KV handoffs | [traffic](docs/modules/traffic.md) |
| `simllm/goal` | GOAL dependency-graph trace emission, and joining the traces of a run into one | [goal](docs/modules/goal.md) |
| `simllm/preplay` | Offline CPU inference oracle: capture, `v1`/`v2` arrival joins, framework CPU comparison, paged-KV pressure vs scheduler-recompute reconciliation, live-qualified vLLM and SGLang replay sources, and routed-expert supply | [preplay](docs/modules/preplay.md) |
| `simllm/backends` | Modular RNIC device (`SQ/RQ/SRQ` and shared standalone `CQ` registry, `QPC`, `PCIe/DMA`, `CC`, and shape-dependent declared receive-serializer configuration and runtime projection) over a Qt-style signal-slot NoC subsystem bus with shape-dependent second-device effective-hardware snapshots, composed persistent HTSIM flow sessions, `ns-tm3` Clos projection, near-crossing `nvlink`, `co-critical`, and `fabric` step ownership attribution, packet critical-path breakdowns, and mlx5-class golden C-model TX/RX/CC slices with C-facade and DPI-C control events, in-flight packet window limits, opt-in exact RoCEv2 headers, read-only host-memory access ledger, and shared multi-QP per-NIC pacer arbitration | [backends](docs/modules/backends.md) |
| `simllm/adapters/vllm` | `SimExecutor` (pluggable, no fork), expert geometry by the rule of each model class, 56-engine / 448-worker `VllmDisaggregatedSession` over the scheduler-side KV connector, native `BlockPool` `v2` and `v3` KV reserve-decision, `slot-write`, and reference-count ownership projection, placement exporter and the placement implied by the parallel flags, request latencies in virtual time through vLLM's stat-logger interface, whole-run GOAL export, a stand-in engine that runs the adapter where vLLM is not installed, simulated communicator, and flagged model-runner skeleton | [adapters-vllm](docs/modules/adapters-vllm.md) |
| `simllm/adapters/sglang` | `SimTpModelWorker` with live-confirmed sampled-row identity, `SglangTpCohortPump` live multi-rank `gloo` shard alignment (`require_tp_shard_match`), `configure(dims=...)` per-rank geometry alignment, live nonideal host-step composition, multi-architecture `framework-layer-id` MoE routing audit to TTFT/TPOT, `SglangDisaggregatedSession` across pool arrangements (driver-level join and opt-in bufferless native P/D connector), `SglReplayTokenSource`, single-GPU MoE geometry, open-loop generate driver, and simulated vendored communicator | [adapters-sglang](docs/modules/adapters-sglang.md) |

## Development

SimLLM is built in validated stages; every stage ships with studies whose
numbers are defended in the open, pre-registered wherever the expectations
could be frozen before implementation and labeled post-specified where they
could not (see
[docs/README_PRO.md](docs/README_PRO.md) for the process and the stage-by-stage
fidelity plan).

- [x] M0: repo scaffold, backend submodules, CI, per-module docs
- [x] M1: standalone core (workload to GOAL to `htsim_rnic` to metrics)
- [x] M2: vLLM adapter, pinned to v0.27.1, no fork
- [x] M3: SGLang adapter, pinned to main commit `bfeae4e`, plugin entry point, no fork
- [ ] M4 (in progress): the closed loop and the execution/resource
      runtime. The composed native RNIC path (`rnic_live_v1` Tiers A, B
      and C), the same-contended-graph comparison (CORE-21),
      dependency-driven overlap (TRAF-7), the persistent HTSIM flow
      session with strict `StepResult` round-trip and prepared replay
      (HTSIM-18, HTSIM-24, HTSIM-28, BACK-38, BRIDGE-1), the 13-event
      `KvLifecycleLedger` HBM queue (`kv_cache_strategies`), live
      compact-device `ImplementationSelector` + `BatchKernelService` and
      transactional later-arrival `IncrementalDeviceService` step selection
      with provenance v2 / step-result v3 publication (COMP-25, CORE-12,
      CORE-45, `batch_kernel_service_step_v1`,
      `incremental_device_service_v1`, `device_model_provenance_v1`),
      automatic strict-subset sampled-request identity projection across live
      vLLM and SGLang chunked-prefill batches (CORE-17,
      `strict_subset_sampled_ids_v1`), manifest-backed `CoarseDeviceProfile`
      affinity plus exact ring remainder chunking and wide collision-free GOAL
      tag allocation (CORE-14, CORE-16, `coarse_profile_and_expansion_v1`), the
      online stateful co-simulator session over a retained native HTSIM
      flow session (BRIDGE-2, `cosim_session_v1`), and
      steady-state plus load-bearing Slingshot calibration have landed,
      and so have the KV lifecycle cases of live vLLM and SGLang engines
      (CORE-3, SGL-9, `vllm_kv_lifecycle_cases_v1`,
      `sglang_kv_lifecycle_cases_v1`);
      what remains is paced/transient capture
      closure (VLLM-4, SGL-4, TRAF-51)
- [ ] M5 (in progress): MoE all-to-all studies with captured expert
      routing driving the traffic, plus offline calibration. The pre-play
      oracle's capture, join, replay, routed-supply, independent
      framework CPU comparison (PLAY-5), framework CPU runner (PLAY-6),
      paged-KV pressure vs scheduler-recompute classification (PLAY-9),
      live-qualified SGLang replay token source (PLAY-7, PLAY-16), and
      inter-token TPOT serialization-versus-coscheduling composition split
      (PLAY-15), and directional FP8/BF16 MoE dispatch and combine activation
      precision from pinned vLLM and SGLang configs through execution graphs and
      packet/fluid/coarse metric chains (TRAF-75), mixed intra-node
      tensor-parallel plus cross-node expert-parallel step planning and
      NVLink/fabric attribution (BACK-43, BACK-44), and declared MoE tensor-shard,
      EPLB redundant-expert, SGLang layout-variant, uneven/all-owner consumer
      projections, captured NCCL node shapes with physical NIC Clos rendering,
      and full-population MoE plus `unique-nic` execution seams (PLACE-8,
      PLACE-9, PLACE-10, PLACE-14, PLACE-15) have landed alongside
      offline model extraction across the initial columns (COMP-54), the
      A100 and GH200 hardware envelopes, and candidate Hopper service
      rows; calibrated
      routed-expert compute (COMP-7) and target-native production device
      calibration (COMP-1, COMP-5, COMP-6, COMP-50, COMP-64, COMP-72,
      VLLM-12, SGL-10) remain. Device models
      are measured directly on real GPUs we can reach (A100 and GH200
      nodes) first, with simulator fill reserved for qualified gaps; the
      per-framework, per-model coverage lives in the
      [calibration coverage matrix](docs/design/calibration-coverage.md)
- [ ] M6 (in progress): PD-disaggregation and KV-transfer traffic
      modeling. The vLLM and SGLang disaggregated sessions over a shared
      virtual clock (`pd_session_v1`, `sglang_pd_session_v1`), the
      448-rank (16 prefill plus 40 decode nodes) physical target topology
      (PLACE-4, PLACE-5), the bounded and 448-rank target-topology
      packet-rendered KV handoff with tail-free Ring-CAM sizing (TRAF-61,
      TRAF-62, TRAF-64), shared multi-producer native KV handoffs
      (CORE-71), concurrent vLLM load-delay, queue-onset and
      batching-service qualification (VLLM-35, VLLM-39, VLLM-40, VLLM-41,
      VLLM-42), concurrent SGLang disaggregated load-surface qualification
      and the bufferless native SGLang P/D connector (SGL-33, SGL-35,
      SGL-36), live 56-engine / 448-worker host-scale retention
      (CORE-52), independent-engine completion timing (CORE-68),
      pending-step cancellation, deferred cache reset and fail-closed
      recovery (CORE-69), and shared-resource independent engine composition
      with native producer-buffer retention and multi-sequence/replay/paced
      extensions (CORE-70) have landed; kernel-cycle lookup pricing (CORE-53)
      remains
- [ ] M7 (in progress): the rest of the RNIC module set and deep
      model-runner coupling. The composition entry point, the PCIe/DMA
      slice, virtual host memory, the three submission shapes including
      GPU-initiated rings, shape-dependent second-device effective-hardware
      snapshots, retired PCIe ordering-domain lifecycles, and DMA-mode two-arm
      GPU-direct versus host-bounce projection to `TTFT` and `TPOT` (BACK-46,
      BACK-49, BACK-50, BACK-52), the flagged vLLM model-runner skeleton, the
      zero-time vLLM and SGLang communicators wired to native operation-specific
      NCCL collective and point-to-point entries with opt-in single-authority
      metric-live runtime projection to `TTFT` and `TPOT` (VLLM-19, VLLM-20,
      SGL-13, SGL-14), the `ncclNet` / `rccl-net` plugin ABI seam and
      device-facing packet-emission contract across RNIC and intra-node GPU
      peer-store ports (BACK-47), optional
      GPU service-model NCCL algorithm builders for double-binary-tree
      all-reduce, ring reduce-scatter, ring all-gather and pairwise all-to-all
      (COMP-14), the NCCL protocol and channel-FIFO send/receive slices
      including buffered Simple peer-read placement (`buffered_read`, TRAF-93),
      the Qt-style signal-slot NoC subsystem bus (BACK-53), the GPU-owned
      completion-queue consumer and runner callback coupling (BACK-37),
      structural multi-queue RDMA work queues (`SQ/RQ/SRQ`) and shared
      standalone CQs with `v3` bookkeeping reconciliation (BACK-9), QP
      lifecycle, two-RNIC pairing (`manual_oob_tcp` and `rdma_cm` or `ib_cm`),
      three-tier `QPC`, `WQE`, and `MPT-MTT` context placement (BACK-11), the
      TX/RX hardware pipelines with per-priority PFC, DCQCN adapter gating,
      ACK/NAK/RNR retry/ERR transitions, and three-boundary fault injection
      (BACK-12), and the
      opt-in mlx5-class
      golden C-model TX/RX/CC slices with complete C-facade control events,
      shared multi-QP per-NIC pacer arbitration, IEEE 1800-2017 DPI-C UVM
      stimulus trace replay, per-scenario in-flight packet window limits, opt-in
      exact RoCEv2 per-packet header accounting and `ANOM-02` segmentation,
      read-only host-memory access ledger iteration, loss-burst `packet_seq_err`
      counting, opt-in responder RTL refinements (`WRITE`-only counter, AETH
      `MSN`, in-place ACK coalescing, and `RQ` and `RNR NAK`), and named
      reaction-point internal counters with five-stage dual-gated DCQCN recovery,
      and strict effective-hardware configuration and coupled native projection of
      declared receive-serializer geometry into `StepResult`, `TTFT`, and `TPOT`
      (BACK-55, BACK-56, BACK-59, BACK-62, BACK-63, BACK-64, BACK-65, BACK-66,
      BACK-67, BACK-76) have landed;
      the model-runner seam
      under a real GPU worker (VLLM-13) remains

Everything deeper lives in the developer guide
[docs/README_PRO.md](docs/README_PRO.md): the open task registry, the full
roadmap and milestone detail, the execution-fidelity order, and the
development workflow (pre-registered studies, audited results, numbered
deferrals).

## Contributing

We welcome contributions of every size; see [CONTRIBUTING.md](CONTRIBUTING.md).
Good first areas: workload generators, compute-cost calibration profiles
for new GPUs, topology configs, metrics/plotting.

## License

Copyright 2026 Yifeng Wang.

SimLLM is developed as part of the OpenFabric Systems project and licensed
under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attribution. The backend
submodules keep their own permissive licenses (htsim: BSD 2-Clause,
UEC/UCL/UPB/Broadcom; ATLAHS: MIT, SPCL).

## Design & References

- RFC: [Network backend simulation for vLLM](https://discuss.vllm.ai/t/network-backend-simulation-for-vllm/2812)
- ATLAHS: application-centric network simulator toolchain (SPCL, SC'25)
- htsim: packet-level datacenter network simulator (UCL / Broadcom / UEC)
- LogGOPSim: GOAL-driven LogGOPS simulator (Hoefler et al.)
