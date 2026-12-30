# Pre-Registration: Directional MoE Dispatch and Combine Activation Precision (`moe_directional_precision_v1`)

## Governing Task and Closure Scope

This expectations-only freeze precedes all implementation, testing, and study
execution for `TRAF-75` (`Precision; P1; M`) in `docs/modules/traffic.md`:

1. **Framework configuration extraction (`vLLM 0.27.1` and `SGLang bfeae4e`)**:
   - In pinned vLLM (`model_executor/layers/fused_moe/all2all_utils.py` and
     `prepare_finalize/{deepep_ht,deepep_ll,deepep_v2,mori,nixl_ep,flashinfer_nvlink_one_sided,flashinfer_nvlink_two_sided}.py`),
     reducing all-to-all expert-parallel configurations quantize expert dispatch
     to `1` byte per element under `128x128` block-quantized FP8 (plus `mxfp8` on
     `flashinfer_nvlink_one_sided` and per-token dynamic FP8 on `mori` and
     `flashinfer_nvlink_two_sided`) while returning ordinary BF16 combine at the
     model activation dtype (`2` bytes per element), yielding
     `MoeActivationPrecision(1, 2)`. Unquantized BF16 reducing configurations
     yield `MoeActivationPrecision(2, 2)`, while dense, naive-EP, non-reducing,
     or explicitly bypassed configurations yield `None`.
   - In pinned SGLang (`srt/layers/moe/utils.py`, `token_dispatcher/deepep.py`,
     and `token_dispatcher/moriep.py`), `moe_a2a_backend="deepep"` resolves FP8
     dispatch (`1` byte) with BF16 combine (`2` bytes), or symmetric BF16
     (`2` bytes, `2` bytes) under `deepep_dispatcher_output_dtype="bf16"` or
     `SGLANG_DEEPEP_BF16_DISPATCH=1`. Under `moe_a2a_backend="mori"`, FP8 MoE
     configurations default to `MoeActivationPrecision(1, 2)` and switch to
     `MoeActivationPrecision(1, 1)` when low-precision FP8 combine is explicitly
     enabled via `SGLANG_MORI_COMBINE_DTYPE` (`fp8` or `fp8_direct_cast`) or
     `SGLANG_MORI_FP8_COMB=1`.
   - Sub-byte `nvfp4` and `fp4` element widths and unknown dtype names fail
     closed rather than rounding silently to whole bytes.
2. **Execution-graph, conservation, and metric-chain propagation**:
   - Propagate `MoeActivationPrecision` through `renders_expert_combine`,
     `layer_tp_allreduce_sites`, `step_tp_allreduces`, `step_routed_moe_work`,
     `step_moe_message_sequences`, `render_sequenced_step_goal`,
     `compare_request_moe_fidelity`, `validate_request_moe_fidelity`,
     `routed_moe_conservation` (`RoutedTokenOwnership` directional vector widths
     and scaled transpose/egress conservation), `lower_step_observations`,
     `SerialStepLowerer`, `ObservedStepLowerer`, `lower_routed_step`,
     `DeviceRuntimeStepSink`, and `HtsimStepSink`.
   - Callers that omit directional precision (`None`) or select the symmetric
     bypass retain the exact pre-change symmetric model-dtype baseline byte for
     byte (`ExecutionGraph` wire digest, `GoalTrace` digest, and step/request
     latencies).

No hardware calibration claim is made (`calibration_claim: false`).

## Fixture and Closed-Form Predictions

On a `24`-layer Granite-shaped all-MoE geometry (`hidden_size = 1024`,
`dtype_bytes = 2`, `num_experts = 32`, `top_k = 8`, `local_num_experts = 4`)
placed across eight cross-node expert-parallel ranks `(0, 8, 16, 24, 32, 40, 48, 56)`
at `400 Gbit/s` (`20 ps` per byte) with two captured-routing requests (`16`
prefill tokens each on step `0`, followed by three `1`-token decode steps `1..3`):

- **Directed MoE payload bytes across steps `0..3`**:
  - Symmetric bypass (`None`) and `sym_2_2` (`2 B`, `2 B`): dispatch
    `[8,605,696, 538,624, 536,576, 534,528]`, combine
    `[8,605,696, 538,624, 536,576, 534,528]`.
  - FP8 dispatch with ordinary BF16 combine `dir_1_2` (`1 B`, `2 B`): dispatch
    halves to `[4,302,848, 269,312, 268,288, 267,264]`, combine remains
    `[8,605,696, 538,624, 536,576, 534,528]` (`3/4` total MoE bytes).
  - Explicitly enabled low-precision combine `low_1_1` (`1 B`, `1 B`): both
    dispatch and combine halve to `[4,302,848, 269,312, 268,288, 267,264]`
    (`1/2` total MoE bytes).
- **Closed-form `TTFT` and `TPOT` shifts**:
  - Under joint source-and-receiver serialization (`CoarseDeviceRuntime` with
    `receiver_ingress=True` and `HtsimStepSink` `rnic-nn-fluid`), `rank 0`
    serializes all dispatch egress and all `7 -> 1` combine incast bytes at
    `20 ps` per byte, so each halved phase lowers prefill `TTFT` by exactly
    `4,302,848 * 20 = 86,056,960 ps` (`393,931,840 -> 307,874,880 -> 221,817,920 ps`
    on `CoarseDeviceRuntime`; `489,931,888 -> 403,874,928 -> 317,817,968 ps` on
    `rnic-nn-fluid`) and mean decode `TPOT` by exactly
    `268,288 * 20 = 5,365,760 ps` (`71,199,040 -> 65,833,280 -> 60,467,520 ps`
    on `CoarseDeviceRuntime`; `167,199,088 -> 161,833,328 -> 156,467,568 ps` on
    `rnic-nn-fluid`).
  - Under packet-level `HtsimStepSink` (`rnic-nn` at `400 Gbit/s`), prefill
    multi-packet excess above the `145,704,000 ps` compute-plus-propagation floor
    scales inside `[0.735, 0.770]` for `dir_1_2` (`B1`) and `[0.490, 0.530]` for
    `low_1_1` (`B2`), whereas sub-MTU `1..4 KiB` single-packet decode excess
    above the `145,736,000 ps` mean floor retains fixed per-packet header bytes
    and scales inside `[0.770, 0.850]` for `dir_1_2` (`B3`) and `[0.550, 0.680]`
    for `low_1_1` (`B4`).

## Evidence Classes (Reported Strictly Separately, Never Summed)

1. **Fatal guards (`G1..G6`, unscored)**: Frozen `expectations.json` SHA-256 and
   ancestry (`G1`), live pinned `vLLM` and `SGLang` subprocess health (`G2`),
   directional routed conservation across all arms (`G3`), execution-graph and
   `CollectivePlan` schema validation (`G4`), strict class separation (`G5`), and
   clean worktree with `calibration_claim: false` (`G6`).
2. **Exact-oracle rows (`E1..E6`)**: Framework config precision matrix (`E1`),
   routed and uniform byte tables plus conservation reports (`E2`), baseline
   wire/GOAL/packet byte-identity (`E3`), exact `CoarseDeviceRuntime`
   source-only and `receiver_ingress=True` `TTFT`/`TPOT` (`E4`), exact
   `rnic-nn-fluid` `TTFT`/`TPOT` and `86,056,960 ps` / `5,365,760 ps` phase
   deltas (`E5`), and `ObservedStepLowerer` DBO microbatch, `lower_routed_step`,
   and sequenced GOAL lowering parity (`E6`).
3. **Prospective behavioral instances (`B1..B6`)**: Packet `rnic-nn` prefill and
   sub-MTU decode excess bands (`B1..B4`), strict end-to-end `TTFT`/`TPOT`
   ordering plus `200` vs `400 Gbit/s` `[1.95, 2.05]` inverse-rate scaling (`B5`),
   and two-microbatch DBO overlap reduction across all three precision modes
   (`B6`).
4. **Refusal controls (`R1..R6`)**: Invalid `MoeActivationPrecision` inputs
   (`R1`), sub-byte `nvfp4`/`fp4` refusals (`R2`), unknown framework dtype
   refusals (`R3`), directional conservation rejection of unscaled `1:1` combine
   under `1:2` ownership (`R4`) and non-vector-multiple payloads (`R5`), and
   `lower_step_observations` rejection of stale symmetric pair tables (`R6`).
