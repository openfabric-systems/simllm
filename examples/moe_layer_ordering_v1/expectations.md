# MoE Layer Compute and Collective Ordering (`TRAF-9`)

## Provenance and Scope

This pre-registration freezes the acceptance contract for `TRAF-9` before any
implementation of split MoE layer ordering in `simllm.traffic` or
`simllm.backends` and before any study execution. `calibration_claim: false`:
this study validates the causal DAG structure, GOAL dependency lowering,
`ExecutionGraph` / `HtsimStepSink` lowering, fluid closed forms, and packet
`htsim_rnic` queue behavior when per-layer MoE compute is split around
`dispatch` and `combine` all-to-alls and optionally overlapped with
shared-expert compute.

## Swept Parameters

1. **MoE layer ordering mode**:
   `{"whole-layer-serial", "split-around-alltoall", "split-with-shared-overlap"}`.
   `"whole-layer-serial"` remains the default compatibility off path and
   preserves every accepted GOAL trace, `ExecutionGraph`, and `StepResult` byte
   for byte.
2. **Expert-parallel width (`W`)**: `{2, 4, 8}` across both `rnic-nn-fluid` and
   packet `rnic-nn` at `400 Gbit/s` (`2,000,000` ps propagation).
3. **Shared-expert duration (`shared_expert_ns`)**: `{0, 4,000, 10,000, 25,000}`
   ns per layer against a `17,864,322` ps routed `dispatch + expert + combine`
   branch (`65,536` B/pair on `W = 4`, `routed_expert_ns = 6,000`).
4. **Mean-conserving per-rank routed-expert skew (`hot_expert_ns`)**:
   `{10,000, 16,000, 25,000}` ns on hot rank `0` with cold ranks `1..3` adjusted
   so the 4-rank sum stays conserved at `40,000` ns (`10,000` ns mean).

## Evidence Classes (Reported Separately, Never Summed)

### 1. Fatal Guards (`G1..G6`, Unscored; Any Failure Voids the Run)

- **`G1`**: Pure expectations-only commit precedes implementation and `HEAD`,
  and LF-normalized `expectations.json` matches the frozen SHA-256 digest.
- **`G2`**: Omitting `moe_layer_split` (or selecting `"whole-layer-serial"`)
  produces byte-identical GOAL text, `ExecutionGraph` operations, and
  `HtsimStepSink` `StepResult` compared with the unmodified serial baseline.
- **`G3`**: Split GOAL traces emit zero synthetic `calc 0` gate nodes (`1` ns
  floor avoidance); multi-predecessor barriers wire directly to positive
  compute or collective operations.
- **`G4`**: Total directed MoE payload bytes and per-layer compute FLOPs/HBM
  bytes are conserved across ordering modes.
- **`G5`**: Two fresh subprocess runs produce bit-identical JSON payloads.
- **`G6`**: Every GOAL trace compiles cleanly via `txt2bin` and completes
  quiescently in `htsim_rnic`.

### 2. Exact-Oracle Rows (`E1..E6`)

- **`E1` (`0` ps balanced conservation + `-12,000,000` ps dispatch release shift)**:
  On `2`-layer `W = 4` `rnic-nn-fluid` (`65,536` B/pair, `JCT_a2av = 5,932,161` ps,
  `20,000` ns/layer split into `8,000` ns pre-dispatch + `12,000` ns expert),
  both `"whole-layer-serial"` and `"split-around-alltoall"` complete at
  `63,728,644` ps (`0` ps delta) while layer-0 dispatch flows release
  `12,000,000` ps earlier (`8,000,000` vs `20,000,000` ps).
- **`E2` (`10,000` ns sub-branch shared-expert overlap)**: On `2`-layer `W = 4`
  `rnic-nn-fluid` (`pre = 6,000` ns, `routed = 6,000` ns, `shared = 10,000` ns),
  `"split-with-shared-overlap"` hides `100%` of shared-expert compute
  (`47,728,644` vs `67,728,644` ps, saving `20,000,000` ps).
- **`E3` (`25,000` ns super-branch shared-expert overlap)**: With
  `shared = 25,000` ns (`> 17,864,322` ps routed branch), `"split-with-shared-overlap"`
  hides `100%` of `dispatch + routed_expert + combine` (`62,000,000` vs
  `97,728,644` ps, saving `2 * 17,864,322 = 35,728,644` ps).
- **`E4` (`+15,000,000` ps straggler shift)**: On `1`-layer `W = 4`
  `rnic-nn-fluid` (`pre = 6,000` ns, skewed `routed = (25,000, 5,000, 5,000, 5,000)` ns
  vs uniform mean `10,000` ns), step makespan shifts from `27,864,322` ps to
  `42,864,322` ps (`+15,000,000` ps).
- **`E5` (Two-site TP + EP causal order)**: On `TP = 4`, `EP = 2` (non-reducing
  combine, `2` TP sites/layer), collective order moves `tp:expert-output` from
  before `ep:dispatch` (`["tp:attention-output", "tp:expert-output", "ep:dispatch", "ep:combine"]`)
  to causally after `ep:combine`
  (`["tp:attention-output", "ep:dispatch", "ep:combine", "tp:expert-output"]`).
- **`E6` (Closed-loop `HtsimStepSink` `TTFT` and `TPOT` propagation)**: Balanced
  split shifts `TTFT` and `TPOT` by `0` ps against `"whole-layer-serial"`,
  whereas skewed per-rank expert loads (`+15,000` ns prefill straggler,
  `+6,000` ns decode straggler) shift `TTFT` by `+15,000,000` ps and `TPOT` by
  `+6,000,000` ps.

### 3. Prospective Behavioral Relations (`B1..B6` Across 3 Families)

- **`F1` (`B1`, `B2`)**: Exact `min(T_shared, T_routed_branch)` shared-expert
  overlap envelope across `{0, 4,000, 10,000, 25,000}` ns on `rnic-nn-fluid` and
  across `W in {2, 4, 8}` on packet `rnic-nn`.
- **`F2` (`B3`, `B4`)**: Monotone makespan growth under mean-conserving expert
  load skew `{10,000, 16,000, 25,000}` ns (`B3`) and reduced hot-rank combine
  packet transit time (`completion - release`) on `W = 8` packet `rnic-nn` due
  to de-synchronized `7:1` receiver incast (`B4`).
- **`F3` (`B5`, `B6`)**: Cross-geometry `SerialStepLowerer` / `HtsimStepSink` /
  `render_step_goal` causal consistency (`B5`) and multi-layer (`L in {1, 2, 4}`)
  all-predecessor barrier enforcement on packet `rnic-nn` (`B6`).

### 4. Refusal Controls (`R1..R6`)

- **`R1`**: Rejects blank or unknown ordering mode names.
- **`R2`**: Rejects negative phase durations or per-layer sequences whose length
  disagrees with `dims.num_layers`.
- **`R3`**: Rejects `"split-with-shared-overlap"` when `shared_expert_ns` is all
  zero.
- **`R4`**: Rejects per-rank `routed_expert_ns` mappings that omit an active EP
  participant rank.
- **`R5`**: Rejects `MoeLayerComputeSplit` on dense (`num_experts` unset)
  `ModelDims` or steps without EP MoE all-to-alls.
- **`R6`**: Rejects enabling both `routed_compute` and `moe_layer_split` on
  `SerialStepLowererConfig`.
