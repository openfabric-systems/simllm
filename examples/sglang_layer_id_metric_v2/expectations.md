# Pre-Registration: SGLang Dispatch Layer Identity Metric-Chain and Multi-Architecture Audit Closure (`sglang_layer_id_metric_v2`)

## Governing Task and Closure Conditions

This study pre-registers full closure evidence for `SGL-16` (`Precision; P1; M`)
in `docs/modules/adapters-sglang.md` and resolves all three remaining conditions
recorded in `examples/sglang_layer_id_v1/RESULTS.md`:

1. **End-to-end live SGLang metric-chain reachability**: connect SGLang
   `dispatch_layer_mapping = "framework-layer-id"` v2 captures through
   `declared_sglang_manifest` (`PlacementManifest`), `ExpertPlacementSnapshot`,
   `RoutedMoeSupply`, live in-process SGLang `Scheduler` (`SglangSchedulerPump`,
   `SimTpModelWorker`, and `SglReplayTokenSource`), `HtsimStepSink` with
   `emit_packet_breakdown = True`, GOAL emission (`.goal` and `.bin`), native
   `htsim_rnic` execution (`rnic-nn-fluid` and packet-level `rnic-nn`),
   `PacketStepBreakdown.execution_result.events` (`CompletionEvent`),
   `StepResult`, and `HtsimRequestMetricReducer` request `TTFT` and `TPOT`.
2. **Second model architecture exercising `sibling.layer_id`**: capture and
   audit `MixtralForCausalLM` (`python/sglang/srt/models/mixtral.py:92-100`,
   where `TopK` omits `layer_id` and resolves it from sibling `FusedMoE`) on a
   live CPU `sglang.Engine` at pinned commit
   `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3`, and drive its captured v2 trace
   end to end through the same `PlacementManifest` to `CompletionEvent` to
   `StepResult` to `TTFT` and `TPOT` chain.
3. **Strict-subset decoder-layer MoE audit comparator**: replace the
   `0 .. capturer.num_layers - 1` dense-inclusive audit counter in
   `simllm/adapters/sglang/oracle.py` with the resolved execution-order MoE
   layer sequence registered at `RoutedExpertsCapturer.create`, extend
   `SglangCpuRunner` to extract qualified `moe_layer_indices` and `model_class`
   while verifying untouched zero entries on non-MoE decoder layers in SGLang's
   `(num_tokens, num_hidden_layers, top_k)` host-cache buffer, and validate live
   `SglangCpuRunner(..., layer_audit=True)` capture on `Glm4MoeForCausalLM`
   with `num_hidden_layers = 4` and `first_k_dense_replace = 2` (strict
   subset MoE layers `(2, 3)`).

No hardware timing calibration claim is made (`calibration_claim: false`).

## Swept Parameters and Cell Matrix

Two axes are swept across the live capture and closed-loop metric suites:

1. **Model architecture and MoE layer topology**:
   - `GraniteMoeForCausalLM` (`ibm-granite/granite-3.0-1b-a400m-instruct`,
     revision `ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445`, `24` MoE layers
     `0..23`, `32` experts, `top_k = 8`, `source = ["sibling.layer_id"]`).
   - `MixtralForCausalLM` (deterministic `seed = 173` snapshot, `4` MoE layers
     `0..3`, `8` experts, `top_k = 2`, `hidden_size = 64`,
     `source = ["sibling.layer_id"]`).
   - `Glm4MoeForCausalLM` (deterministic `seed = 173` snapshot, `4` decoder
     layers with `first_k_dense_replace = 2`, strict-subset MoE layers `(2, 3)`,
     `8` routed experts, `n_shared_experts = 0`, `top_k = 2`, `hidden_size = 64`,
     `source = ["topk.layer_id"]`).
2. **Layer-indexed `PlacementManifest` mapping and fabric regime**:
   - `PlacementManifest` expert maps on `EP = 8` (`8` nodes, `1` GPU per node,
     `engine_rank = 0`) for Granite (`p0..p3`, `8` prompt tokens,
     `max_new_tokens = 6`, `1 ms` arrival spacing, tracked routing fixture
     SHA-256
     `da0096b696564f365003d11565f4cbc5bed33ab47f7236c52b3ca7c989fd4982`):
     `declared_linear` (`owner(l, e) = e // 4`), `cyclic_true`
     (`owner(l, e) = ((e // 4) + l) % 8` with true `framework-layer-id`
     `l -> l`), `cyclic_shift1` (1-layer label shift `l -> (l + 1) % 24`), and
     `cyclic_rev` (reversed label map `l -> 23 - l`).
   - Fabric profiles and link rates: `("rnic-nn-fluid", 400G)`,
     `("rnic-nn", 400G)`, and `("rnic-nn", 100G)` across Granite (`EP = 8`) and
     live-captured Mixtral (`EP = 4`, `4` nodes, `1` GPU per node).

## First-Principles Closed-Form Derivations

In an isolated engine step (`engine_rank = 0`, `1` GPU per node across `W`
nodes), rank `0`'s single RNIC egress port serializes the sum of outgoing
dispatch vectors $\sum_{r=1}^{W-1} B_{0 \to r}(l)$ and rank `0`'s single RNIC
ingress port serializes the symmetric sum of returning combine vectors
$\sum_{r=1}^{W-1} B_{r \to 0}(l)$. Under `rnic-nn-fluid` (`20 ps/B` at
`400 Gbit/s`, `4`-hop two-tier Clos propagation `2,000,000 ps` per collective
artifact, `48` MoE artifacts per `24`-layer Granite step), `p0`'s single-request
prefill at `step 0` (`8` prompt tokens, completing before `p1` arrives at
`1,000,000,000 ps`) and the full `4`-request `max_new_tokens = 6` run (`52`
forwarded tokens) satisfy exact integer closed forms:

| Cell ID | Placement & layer mapping | Total GOAL `send` bytes | Step-0 routed bytes | Step-0 `rnic-nn-fluid` fabric service (`ps`) | Step-0 `TTFT(p0)` shift vs `cyclic_true` (`ps`) |
|---|---|---:|---:|---:|---:|
| `granite_linear_fluid_400g` | `owner(l, e) = e // 4`, `l -> l` | `25,337,856` | `3,862,528` | `173,250,608` | `+655,360` |
| `granite_cyclic_true_fluid_400g` | `owner(l, e) = ((e // 4) + l) % 8`, `l -> l` | `25,030,656` | `3,829,760` | `172,595,248` | `0` |
| `granite_cyclic_shift1_fluid_400g` | `owner(l, e) = ((e // 4) + l) % 8`, `l -> (l + 1) % 24` | `25,448,448` | `3,895,296` | `173,905,968` | `+1,310,720` |
| `granite_cyclic_rev_fluid_400g` | `owner(l, e) = ((e // 4) + l) % 8`, `l -> 23 - l` | `25,739,264` | `4,026,368` | `176,527,408` | `+3,932,160` |

## Post-`run5` Successor Refreeze (Committed Before `run6`)

Initial freeze `25f409428e318a5dcf2b41e0e8982ea181f73db0` (`run5`, preserved
untouched as `VOID`) uncovered two upstream framework and simulator mechanics
that required refreezing before `run6`:

1. **Pinned SGLang `bfeae4e` `Qwen3MoeDecoderLayer` hardcodes all-sparse
   layers**: `python/sglang/srt/models/qwen3_moe.py:47` sets
   `self.is_layer_sparse = True` unconditionally (`# Qwen3MoE all layers are
   sparse and have no nextn now`), ignoring `Qwen3MoeConfig.mlp_only_layers`.
   The refreeze switches the live strict-subset architecture (`E11`, `E12`,
   `G4`, `B6`, `B8`, `R4`) to `Glm4MoeForCausalLM`
   (`python/sglang/srt/models/glm4_moe.py`, `first_k_dense_replace = 2`,
   `num_hidden_layers = 4`, `moe_layer_indices = (2, 3)`), and sets
   `tie_word_embeddings = False` on the synthetic checkpoints so EOS token `0`
   suppression persists across reload.
2. **`htsim_rnic` `rnic-nn-fluid` `+1 ps` multi-flow discrete-event tick and
   per-batch MoE audit cardinality**: multi-flow `rnic-nn-fluid` collectives
   emit `2,000,001 ps` propagation (`+48 ps` across `48` Granite prefill
   collectives, matching `docs/modules/traffic.md`'s documented
   `96,000,006 to 96,000,048 ps` across `48` collectives, while preserving
   `+1,310,720 ps` and `+3,932,160 ps` `TTFT(p0)` deltas at `0 ps`), and
   `dispatch-layer-agreement` audits fire once per forward batch per MoE layer
   (`8` vs `16`) while traced token-layer dispatches equal `22/70` vs `44/140`
   (`B8`).

## Evidence Classes (Reported Separately, Never Summed)

1. **Fatal guards (`G1..G7`, unscored)**: Pinned SGLang commit
   `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3` and CPU worker qualification
   (`G1`), zero layer-audit disagreements across Granite, Mixtral, and
   strict-subset Qwen3-MoE (`G2`), real decode retraction and resume on
   `granite_preempt` (`G3`), untouched zero rows on dense layers `(0, 2)` plus
   `layer_audit` off vs on capture byte identity (`G4`), live closed-loop
   `CompletionEvent` emission and exact `SglReplayTokenSource` token parity
   (`G5`), `0 ps` conservation between `CompletionEvent`, `StepResult`, and
   `TTFT` and `TPOT` (`G6`), and no writes outside `--output-dir` (`G7`).
2. **Prospective behavioral instances (`B1..B8` across `BF1..BF3`)**: Monotonic
   layer-shift latency and byte ladder on `rnic-nn-fluid` (`B1`) and packet
   `rnic-nn` (`B2`), packet framing overhead (`B3`), `400G -> 100G` closed-loop
   step-count feedback on Granite (`B4`), `400G` fluid vs `100G` packet
   `rnic-nn` closed-loop scaling on live-captured `MixtralForCausalLM` (`B5`),
   `>= 90%` cross-layer routing diversity across all three architectures (`B6`),
   decode-retraction routing audit conservation (`B7`), and `1:2` strict-subset
   vs all-MoE capture cardinality (`B8`).
3. **Exact-oracle rows (`E1..E12`)**: Exact integer GOAL `send` bytes and
   `0 ps` closed-form `rnic-nn-fluid` step-0 fabric service (`E1..E4`), exact
   `.goal` pair-byte and `0 ps` conservation on packet `rnic-nn` (`E5..E6`),
   exact Mixtral closed-form fluid and packet `.goal` conservation (`E7..E8`),
   exact live `dispatch-layer-qualified` provenance across all three models
   (`E9..E11`), and exact strict-subset `ExpertPlacementSnapshot` projection
   (`E12`).
4. **Refusal and negative controls (`R1..R5`)**: Missing or conflicting sibling
   `layer_id` (`R1`), module-path layer-index disagreement (`R2`), unlabeled or
   out-of-order post-selection capture (`R3`), legacy `0 .. num_layers - 1`
   counter failure on strict-subset `Qwen3MoeForCausalLM` (`R4`), and
   non-zero dense-layer buffer contamination refusal (`R5`).

## Reproduction Command

```bash
"${SIMLLM_SGLANG_PYTHON:?set SIMLLM_SGLANG_PYTHON}" \
  examples/sglang_layer_id_metric_v2/run_study.py \
  --granite-model "${HF_HOME:?set HF_HOME}/hub/models--ibm-granite--granite-3.0-1b-a400m-instruct/snapshots/ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445" \
  --sglang-source "${SIMLLM_SGLANG_ENV:?set SIMLLM_SGLANG_ENV}" \
  --htsim-rnic "${SIMLLM_HTSIM_RNIC:?set SIMLLM_HTSIM_RNIC}" \
  --output-dir "${SIMLLM_DATA_ROOT:?set SIMLLM_DATA_ROOT}/sgl16_runs/run1"
```
