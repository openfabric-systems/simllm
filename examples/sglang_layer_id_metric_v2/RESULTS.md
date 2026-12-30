# Results: SGLang Dispatch Layer Identity Metric-Chain and Multi-Architecture Audit Closure (`sglang_layer_id_metric_v2`)

## Verdict and Scope

- **Verdict**: `NONVOID` (`void: false`), `7/7` fatal guards, `8/8` prospective behavioral instances across `3` families, `11/12` pre-registered exact-oracle rows (`E7` ledgered as finding `F1` on 1-token local-only `top_k = 2` empty all-to-all steps, plus `1/1` post-specified `PS1` active-collective exact verification across all `24` Mixtral steps at `0 ps` residual), and `5/5` refusal controls.
- **Closed task**: `SGL-16` (`Precision; P1; M`).
- **Calibration claim**: `false` (`calibration_claim: false`). No hardware timing calibration is claimed; step durations combine analytical roofline kernel projections with `htsim_rnic` `rnic-nn-fluid` and packet-level `rnic-nn` fabric simulations.

## Freeze Chronology and Run Ledger

- **Initial expectations-only freeze commit**: `25f409428e318a5dcf2b41e0e8982ea181f73db0` (`examples/sglang_layer_id_metric_v2/{.gitattributes,expectations.json,expectations.md}`).
- **Pre-scoring aborts (`run1..run4`, preserved untouched)**:
  - `run1` and `run2` stopped before scoring while aligning SGLang `UnifiedRadixCache` prefix/eviction hooks and synthetic checkpoint EOS token IDs with pinned SGLang commit `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3`.
  - `run3` and `run4` stopped before scoring while wiring `RequestAdmissionGate` arrival declarations and `HtsimRequestMetricReducer` onto `PacketStepBreakdown.execution_result.events`.
- **Scored `run5` (`VOID`, preserved untouched)**: revealed two upstream facts before any acceptance closure:
  1. Pinned SGLang `bfeae4e` `Qwen3MoeDecoderLayer` (`python/sglang/srt/models/qwen3_moe.py:47`) sets `self.is_layer_sparse = True` unconditionally, ignoring `mlp_only_layers`, so `Qwen3MoeForCausalLM` never instantiates dense decoder layers in SGLang `bfeae4e`.
  2. Multi-flow `htsim_rnic` `rnic-nn-fluid` collectives emit `2,000,001 ps` (`+1 ps` discrete-event tie tick, `+48 ps` across `48` Granite prefill collectives, matching the `96,000,006 to 96,000,048 ps` propagation documented in `docs/modules/traffic.md`) while preserving all relative layer-mapping `TTFT` deltas to `0 ps`, and `dispatch-layer-agreement` audits fire once per forward batch per MoE layer (`8` vs `16`).
- **Post-`run5` expectations-only refreeze commit**: `4eaf06a984b323c82cca6f0b747beef21cde9295` (`expectations.json` SHA-256 `d10189595d11d0df080a40af6f6023d3b5b35ff89395f5e5eab208de4eed9b44`, switching the live strict-subset architecture to `Glm4MoeForCausalLM` with `first_k_dense_replace = 2` and `moe_layer_indices = (2, 3)`).
- **Scored `run6` (`VOID`, preserved untouched)**: `6/7` fatal guards, `10/12` exact-oracle rows, `6/8` behavioral instances, `5/5` refusal controls. In synthetic Mixtral and GLM4-MoE checkpoints, `lm_head.weight[0].fill_(-1e4)` produced large positive token-`0` logits whenever `sum(hidden_states) < 0` post-`RMSNorm`, causing early EOS termination (`output_tokens == 1`).
- **Scored `run7` (reported record)**: executed at commit `b8279691f919f701ad9bbafc838f5869ba0b771f` (zeroing special-token rows `lm_head.weight[:19]` and `lm_head.weight[49152:49155]` so random vocabulary rows strictly dominate `0.0`), pinned SGLang commit `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3`, tracked `results.json` SHA-256 `2f7fe4cb1b3009a59d338124baf99555726d75cd336d378ed6a0699f9072bdd0`.

## Evidence Summary (Strictly Separate Classes, Never Summed)

| Evidence class | Passed | Total | Notes |
|---|---:|---:|---|
| Fatal guards (`G1..G7`, unscored) | `7` | `7` | Pinned SGLang `bfeae4e`, `0` layer-audit disagreements across 3 architectures, real decode retraction + resume, dense-row zeros + audit-off byte identity, live closed-loop `CompletionEvent` + replay parity, `0 ps` conservation, no writes outside `--output-dir` |
| Prospective behavioral instances (`B1..B8` across `BF1..BF3`) | `8` | `8` | Layer-mapping `TTFT` sensitivity on fluid (`B1`) and packet `rnic-nn` (`B2`), packet framing overhead (`B3`), `400G -> 100G` closed-loop step feedback (`19 -> 14`, `B4`), live Mixtral `400G` fluid vs `100G` packet `TPOT` (`B5`), `100%` cross-layer routing diversity (`B6`), retraction audit (`1,464` audits, `0` disagreements, `B7`), `1:2` strict-subset vs all-MoE cardinality (`B8`) |
| Pre-registered exact-oracle rows (`E1..E12`) | `11` | `12` | `E1..E6`, `E8..E12` exact; `E7` ledgered as finding `F1` below |
| Post-specified exact verification (`PS1`, separate) | `1` | `1` | Active-collective `rnic-nn-fluid` closed form exact across all `24` steps of `mixtral_linear_fluid_400g` at `0 ps` residual |
| Refusal and negative controls (`R1..R5`) | `5` | `5` | Missing or ambiguous sibling `layer_id` (`R1`), module-name index mismatch (`R2`), unlabeled or out-of-order capture (`R3`), legacy `0 .. num_layers - 1` dense counter `4` disagreements on strict-subset MoE (`R4`), contaminated dense host-buffer slot rejected (`R5`) |

## Closed-Loop Metric-Chain Cell Summary

Every metric cell drives captured SGLang `dispatch_layer_mapping = "framework-layer-id"` v2 traces through `PlacementManifest`, `ExpertPlacementSnapshot`, `RoutedMoeSupply`, a live in-process SGLang `Scheduler` (`SglangSchedulerPump`, `SimTpModelWorker`, `SglReplayTokenSource`), `HtsimStepSink(emit_packet_breakdown=True)`, GOAL `.goal` and `.bin` emission, `htsim_rnic`, `PacketStepBreakdown.execution_result.events` (`CompletionEvent`), `StepResult`, and `HtsimRequestMetricReducer` (`TTFT` and `TPOT`) at `0 ps` conservation residual:

| Cell ID | Profile & rate | Steps | Total GOAL `send` bytes | First-request `TTFT` (`ps`) | Summed `TTFT` (`ps`) | Mean `TPOT` (`ps`) | `CompletionEvent` count |
|---|---|---:|---:|---:|---:|---:|---:|
| `granite_linear_fluid_400g` | `rnic-nn-fluid`, `400G` | `20` | `25,337,856` | `272,178,608` | `1,462,553,814` | `249,628,928.0` | `14,400` |
| `granite_cyclic_true_fluid_400g` | `rnic-nn-fluid`, `400G` | `20` | `25,030,656` | `271,523,248` | `1,451,412,646` | `249,260,286.5` | `14,400` |
| `granite_cyclic_shift1_fluid_400g` | `rnic-nn-fluid`, `400G` | `20` | `25,448,448` | `272,833,968` | `1,468,206,316` | `249,706,753.3` | `14,400` |
| `granite_cyclic_rev_fluid_400g` | `rnic-nn-fluid`, `400G` | `20` | `25,739,264` | `275,455,408` | `1,486,556,368` | `249,891,072.0` | `14,400` |
| `granite_cyclic_true_packet_400g` | `rnic-nn`, `400G` | `19` | `25,030,656` | `280,803,200` | `1,377,807,360` | `261,677,664.0` | `13,680` |
| `granite_cyclic_rev_packet_400g` | `rnic-nn`, `400G` | `19` | `25,739,264` | `284,379,520` | `1,415,825,920` | `262,466,784.0` | `13,680` |
| `granite_cyclic_true_packet_100g` | `rnic-nn`, `100G` | `14` | `25,030,656` | `538,428,800` | `2,686,172,160` | `463,516,688.0` | `10,080` |
| `mixtral_linear_fluid_400g` | `rnic-nn-fluid`, `400G` | `24` | `75,264` | `17,468,006` | `69,779,868` | `16,840,672.0` | `2,880` |
| `mixtral_linear_packet_100g` | `rnic-nn`, `100G` | `24` | `75,264` | `25,004,640` | `100,336,000` | `20,659,168.0` | `2,880` |

## Live Multi-Architecture Capture and Strict-Subset Audit Summary

- **`GraniteMoeForCausalLM` (`E9`, `G2`, `G3`, `B6`, `B7`)**: `source = ["sibling.layer_id"]`, `24` MoE layers `0..23`, `1,752` live audited batch-layer dispatches (`96` on `granite_short`, `192` on `granite_long`, `1,464` on `granite_preempt` with `1` real decode retraction on `p3` and resume to completion), `0` audit disagreements, `100%` cross-layer routing diversity.
- **`MixtralForCausalLM` (`E8`, `E10`, `G2`, `B5`, `B6`, `B8`)**: `source = ["sibling.layer_id"]`, `4` MoE layers `0..3`, `56` live audited batch-layer dispatches (`16` on `mixtral_short`, `16` on `mixtral_long`, `24` on `mixtral_closed_loop`), `0` audit disagreements, `44` and `140` traced token-layer dispatches on `short` and `long`, `100%` cross-layer routing diversity.
- **`Glm4MoeForCausalLM` (`E11`, `E12`, `G2`, `G4`, `B6`, `B8`, `R4`, `R5`)**: `source = ["topk.layer_id"]`, `4` decoder layers with `first_k_dense_replace = 2` and strict-subset `moe_layer_indices = (2, 3)`, `16` live audited batch-layer dispatches (`8` on `glm4_subset_short`, `8` on `glm4_subset_long`), `0` audit disagreements against the resolved MoE sequence `(2, 3)` while the legacy `0 .. num_layers - 1` dense counter incurs `4` disagreements (`R4`), untouched zero entries across dense decoder layers `(0, 1)` verified on every raw host-buffer response (`G4`), byte-identical `layer_audit=False` vs `layer_audit=True` captures (`G4`), `22` and `70` traced token-layer dispatches (`1:2` against `4`-MoE-layer Mixtral, `B8`), and `16`-entry `ExpertPlacementSnapshot` over layers `(2, 3)` (`E12`).

## Ledgered Finding (`F1` on Pre-Registered Exact Row `E7` and Post-Specified `PS1`)

- **`F1` (`E7` empty-flow 1-token `top_k = 2` propagation formula omission)**: On `mixtral_linear_fluid_400g`, total planned routed bytes and emitted `.goal` `send` bytes match to `0` bytes (`75,264 == 75,264`), and `22` of the `24` steps satisfy the pre-registered `8`-collective propagation bracket `[20 * B + 16,000,000, 20 * B + 16,000,008]` (`18` decode steps at `20 * B + 16,000,000 ps`, steps `0` and `12` at `+6 ps`, steps `6` and `18` at `+8 ps`). On single-token decode steps `1` and `23` (`routed_bytes = 1,024`), `1` of the `4` Mixtral layers selects both `top_k = 2` experts on local rank `0` (`owner = e // 2 = 0`), producing `pair_payload_bytes == ()` for that layer's dispatch and combine. `HtsimStepSink` executes `0` fabric runs for empty collectives, so `6` active collectives run instead of `8`, yielding `fabric_ps = 1,024 * 20 + 6 * 2,000,000 = 12,020,480 ps` rather than `16,020,480 ps`.
- **Post-specified verification (`PS1`, `1/1`, kept strictly separate from pre-registered `11/12`)**: Across all `24` steps of `mixtral_linear_fluid_400g`, `fabric_ps == 20 * routed_bytes + active_collectives * 2,000,000 + multi_flow_collectives` holds at `0 ps` residual (`active_collectives = 6` on steps `1` and `23`, `active_collectives = 8` on the remaining `22` steps). Per `docs/README_PRO.md` rule 2, `E7` is preserved unwidened as a pre-registration formula omission rather than re-registered.

## Reproduction

```bash
"${SIMLLM_SGLANG_PYTHON:?set SIMLLM_SGLANG_PYTHON}" \
  examples/sglang_layer_id_metric_v2/run_study.py \
  --granite-model "${HF_HOME:?set HF_HOME}/hub/models--ibm-granite--granite-3.0-1b-a400m-instruct/snapshots/ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445" \
  --sglang-source "${SIMLLM_SGLANG_ENV:?set SIMLLM_SGLANG_ENV}" \
  --htsim-rnic "${SIMLLM_HTSIM_RNIC:?set SIMLLM_HTSIM_RNIC}" \
  --output-dir "${SIMLLM_DATA_ROOT:?set SIMLLM_DATA_ROOT}/sgl16_runs/repro"
```
