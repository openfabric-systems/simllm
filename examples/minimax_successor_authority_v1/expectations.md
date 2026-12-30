# MiniMax Successor Collective-Completion Authority Rebinding (`TRAF-83`)

## Provenance and Scope

This pre-registration freezes the acceptance contract for `TRAF-83` before any
implementation of explicit collective-authority selectors, consumer rebinding,
or superseding MiniMax evaluation runs. `calibration_claim: false`: this study
introduces no new hardware measurement, no refit, and no widened acceptance
band. Instead, it makes the choice between `"off"`, the legacy piecewise
floor-plus-slope authority (`h200-nccl-2.26.2-aggregate-floor-v1`), and the
completed opaque geometric-transition authority
(`h200-nccl-2.26.2-aggregate-anchor-v4`) explicit across every consumer while
preserving the legacy MiniMax publication and the default `"off"` path byte for
byte, then republishes MiniMax `Family D` under the successor authority with
unchanged bands.

## Swept Parameters

1. **Expert-parallel width (`EP`)**: `{8, 32, 128, 256}` on MiniMax-M2.5
   (`62` layers, `nextn = 3`, `65` represented layer executions,
   `tokens_per_rank = 4`, `hidden_size = 3,072`, dense operation-buffer
   coordinate `196,608 * (EP / 8)` half-precision bytes per semantic phase).
   `EP in {8, 32, 128}` are scored against the unchanged `expectations_v2.md`
   packet-over-external lower bound of `1.0`; `EP = 256` remains an unscored
   post-specified component-wise diagnostic.
2. **Explicit collective-authority selection**:
   `{"off", "h200-nccl-2.26.2-aggregate-floor-v1", "h200-nccl-2.26.2-aggregate-anchor-v4"}`
   across three consumer seams:
   - `simllm.traffic` explicit authority resolution and
     `compare_collective_service_to_floor`,
   - `simllm.backends.HtsimStepSinkConfig` (`collective_floor_authority`), and
   - MiniMax expert-parallel scaling (`examples/minimax_ep_scaling_v1` legacy
     preservation plus this superseding `Family D` publication).
3. **Intra-node tensor-parallel width and payload matrix**:
   `W in {2, 4, 8}` by `P in {65,536, 196,608, 1,048,576}` bytes (`9` cells per
   authority) through `HtsimStepSink` and `HtsimRequestMetricReducer`.

## Evidence Classes (Reported Separately, Never Summed)

### 1. Fatal Guards (`G1..G6`, Unscored; Any Failure Voids the Run)

- **`G1` (Chronology and freeze digest)**: The pure expectations-only commit is
  a strict git ancestor of `HEAD`, and LF-normalized `expectations.json`
  matches the frozen SHA-256 digest.
- **`G2` (Fresh-process determinism)**: Two fresh subprocess evaluations
  produce bit-identical deterministic JSON payloads.
- **`G3` (Legacy MiniMax publication preservation)**: All tracked artifacts in
  `examples/minimax_ep_scaling_v1/` (`record.json`, `results.csv`,
  `figures/minimax_ep_scaling.png`, `figures/minimax_ep_scaling.pdf`,
  `figures/minimax_ep_scaling.metadata.json`, `expectations.md`,
  `expectations_v2.md`) retain their exact pinned SHA-256 digests, and all `16`
  published legacy MiniMax queries reproduce to `0` ps.
- **`G4` (Default and explicit `"off"` bypass)**: `HtsimStepSinkConfig` with
  default `None` and with explicit `collective_floor_authority="off"` matches
  `examples/collective_floor_calibration_v1/pre_wave_bypass_golden.json` byte
  for byte across timestamps, segment tuples, byte counts, completion order,
  backend invocation order, and RNG state.
- **`G5` (Live external SDK oracle parity)**: Live execution in
  `SIMLLM_EXTERNAL_AIC_VENV` reproduces all four frozen MiniMax external
  dispatch hex literals (`4/4` Family E bit-equal) and decode step totals
  (`4/4` Family C quotient `1.0`).
- **`G6` (Live Clos packet execution and physical floor)**: Live `txt2bin` plus
  `htsim_rnic` Clos packet runs at `EP 8` (`0` ps fabric), `EP 32`
  (`53,827,200` ps per phase), and `EP 128` (`227,075,200` ps per phase)
  complete cleanly and satisfy `modeled_phase_ps >= physical_floor_ps` on every
  evaluated phase.

### 2. Exact-Oracle Rows (`E1..E8`)

- **`E1`**: Resolved `h200-nccl-2.26.2-aggregate-anchor-v4` carries
  `model_form == "geometric-symmetric-transition-v4"` and canonical pre-run
  digest `04b694b18c9ccd02963617d71bbdddbed4b0873eab5cc64354126ea3cdb85f09`.
- **`E2`**: Successor `EP 8` (`ranks = 8`, `196,608` B) `half` `all_gather`
  serves `completion_ps = floor_charge_ps = 14,808,334`, `serialization_ps = 0`,
  `rule = "same-operation-affine"`, `evidence_class = "calibrated"`, anchored by
  `["half/all_gather/r8/i08", "half/all_gather/r8/i10"]`.
- **`E3`**: Successor `EP 8` (`ranks = 8`, `196,608` B) `half` `reduce_scatter`
  serves `completion_ps = floor_charge_ps = 13,186,667`, `serialization_ps = 0`,
  `rule = "same-operation-affine"`, `evidence_class = "calibrated"`, anchored by
  `["half/reduce_scatter/r8/i07", "half/reduce_scatter/r8/i09"]`.
- **`E4`**: Summing `65` represented MiniMax layers at `EP 8` shifts modeled
  communication from `2,131,828,400` ps (`2.131828400` ms, `32,797,360` ps per
  layer) to `1,819,675,065` ps (`1.819675065` ms, `27,995,001` ps per layer), an
  exact delta of `-312,153,335` ps (`-4,802,359` ps per layer) against the
  unchanged `1.922050` ms external arm.
- **`E5`**: Explicit compatibility donor transfers (`estimate_transfer` with
  rank-8 donor and `acknowledge_transferred_at_use = True`) at `EP 32`
  (`786,432` B), `EP 128` (`3,145,728` B), and unscored diagnostic `EP 256`
  (`6,291,456` B) reproduce `8,640,873,540` ps, `31,163,113,540` ps, and
  `62.65087460666667` ms (`<= 1e-12` ms).
- **`E6`**: On a single `1`-layer dense intra-node `TP = 8` `HtsimStepSink`
  step at `196,608` B (`2` ring `all-reduce`s), switching
  `collective_floor_authority` from legacy to successor shifts
  `StepResult.step_latency_ps` by `2 * (-4,802,359) = -9,604,718` ps.
- **`E7`**: `compare_collective_service_to_floor` on an observed `15,000,000` ps
  rank-8 `196,608` B `all_gather` invocation shifts `residual_ps` from
  `1,025,967` ps (legacy) to `191,666` ps (successor, delta `-834,301` ps).
- **`E8`**: `compare_collective_service_to_floor` on an observed `15,000,000` ps
  rank-8 `196,608` B `reduce_scatter` invocation shifts `residual_ps` from
  `-3,823,327` ps (legacy) to `1,813,333` ps (successor, delta `+5,636,660` ps).

### 3. Prospective Behavioral Relations (`B1..B6` Across 3 Families)

- **Family 1 (`F1`, MiniMax `Family D` superseding rebinding)**:
  - **`B1` (`EP 8` outcome reversal)**: Under unchanged lower bound `1.0`,
    `EP 8` reverses from legacy `1.1091430503889075 >= 1.0` (`PASS`) to
    successor `0.9467365911396686 < 1.0` (`REFUTED`).
  - **`B2` (Full `Family D` tally `0 of 3`)**: Across `EP in {8, 32, 128}`,
    `EP 32` (`0.4359189379766115 < 1.0`) and `EP 128`
    (`0.8472993823377812 < 1.0`) reject direct unfitted successor queries and
    remain `REFUTED` rank-8 donor transfers while `EP 256`
    (`1.2189965368336635`) remains `UNSCORED DIAGNOSTIC`, reducing `Family D`
    from `1 of 3` (legacy pin) to `0 of 3` (successor binding).
- **Family 2 (`F2`, Intra-node composition and closed-loop metric propagation)**:
  - **`B3` (`9`-cell `(W, P)` decomposition and width monotonicity)**: Across
    `W in {2, 4, 8}` and `P in {65,536, 196,608, 1,048,576}` B in
    `HtsimStepSink`, successor charges `100%` opaque floor (`local_service_ps == 0`
    on every ring phase), legacy splits positive floor plus positive
    serialization, `"off"` matches default `None` to `0` ps, and every payload
    satisfies `T(2, P) < T(4, P) < T(8, P)` plus
    `T(W, 1,048,576) > max(T(W, 65,536), T(W, 196,608))`.
  - **`B4` (Closed-loop `TTFT` and `TPOT` propagation)**: In a 2-step `TP = 8`
    run (`24`-token prefill = `196,608` B followed by `8`-request batched
    decode = `65,536` B), switching `collective_floor_authority` from legacy to
    successor shifts `TTFT` by `-9,604,718` ps and `TPOT` by `-12,701,518` ps,
    while `"off"` matches default `None` to `0` ps on both metrics.
- **Family 3 (`F3`, Cross-consumer authority consistency)**:
  - **`B5` (Three-consumer `0` ps parity)**: Direct MiniMax phase pricing,
    `HtsimStepSink` per-allreduce `composed_service_ps`, and
    `compare_collective_service_to_floor` summed `all_gather + reduce_scatter`
    completions agree to `0` ps across all `6` `(W in {2, 4, 8} x {legacy, successor})`
    cells at `196,608` B.
  - **`B6` (Disjoint calibrated vs donor-transfer widths)**: Across
    `EP in {8, 32, 128, 256}`, direct calibrated successor estimation succeeds
    strictly on `EP 8` and fails closed on `{32, 128, 256}`, whereas explicit
    compatibility donor transfer stamps `transferred-at-use` on `{32, 128, 256}`.

### 4. Refusal Controls (`R1..R8`)

- **`R1`**: Authority resolver rejects blank, implicit, or unknown aliases
  (`""`, `"default"`, `"latest"`, `"auto"`, `"successor"`, `"legacy"`,
  `"unknown-v9"`).
- **`R2`**: `HtsimStepSinkConfig` rejects implicit/unknown
  `collective_floor_authority` values and rejects `collective_floor_authority="off"`
  combined with non-`None` `collective_floor_calibration` or
  `collective_floor_dtype`.
- **`R3`**: `HtsimStepSinkConfig` rejects mismatched
  `(collective_floor_authority, collective_floor_calibration)` pairs.
- **`R4`**: `HtsimStepSink` under successor authority rejects cross-node
  collectives and unfitted `TP = 16`.
- **`R5`**: Direct successor `estimate()` rejects unfitted wider MiniMax ranks
  (`32`, `128`, `256`) and unfitted sparse operations (`moe_dispatch`,
  `moe_combine`).
- **`R6`**: `compare_collective_service_to_floor` under successor authority
  rejects unacknowledged cross-environment captures, unacknowledged out-of-range
  payloads (`536,870,912` B), and unfitted `world_size = 32`.
- **`R7`**: Compatibility donor transfer at `EP 32` rejects unacknowledged
  transfer (`acknowledge_transferred_at_use = False`).
- **`R8`**: `examples/minimax_ep_scaling_v1/run_study.py` rejects implicit or
  unknown `--authority` selectors (`"default"`, `"latest"`, `"auto"`).
