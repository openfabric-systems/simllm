# Integer-domain fused-versus-family kernel work sums v1: pre-registered expectations (COMP-8)

Status: **EXPECTATIONS_ONLY** (committed before `simllm/compute/exact_work.py`
and `run_study.py` exist).

## Claim and identifying observables

Above $2^{53} = 9,007,199,254,740,992$ FLOPs (reached by a `32,768`-token
prefill chunk on a 100B-to-405B-class rank), IEEE-754 double-precision `float`
spacing exceeds `1` FLOP (`ULP >= 2`, `4`, `8`, ...). Comparing
`sum(k.flops for k in families) == fused.flops` in `float` suffers two symmetric
defects:

1. **False double-rounding disagreement on exact integer sums:** at
   `num_new_tokens = 32,768` on cell `S1_dense_180b_32k_witness`, the exact
   integer step work is `27,766,778,372,440,836` FLOPs (`3.083 x 2^53`,
   `ULP = 4`), `step_kernel` rounds the integer sum once to
   `27,766,778,372,440,836.0`, while summing per-family `float` values produces
   `27,766,778,372,440,840.0` (`+4` FLOP discrepancy). Because
   `hybrid_step_kernel` previously summed `k.flops` across its `float` family
   `KernelSpec` list, `hybrid_step_kernel(HybridModelDims(dims=D))` also
   diverged from `step_kernel(D)` by `+4` FLOPs on the same plain dense model.
2. **Masked sub-ULP integer corruptions:** at `27,766,778,372,440,836` FLOPs,
   `float(exact + 1) == float(exact)` and `float(exact + 2) == float(exact)`, so
   a `+1` or `+2` FLOP defect in a family is invisible to a `float` invariant.

`COMP-8` introduces `simllm.compute.exact_work` (exact arbitrary-precision `int`
FLOPs and exact `Fraction` `bytes_moved` for both `ModelDims` and
`HybridModelDims`, keeping `simllm/compute/transformer.py` locked at SHA-256
`9bf8f98e3a34e5c60ecaa287c5f08daf60d8a4da951abeb57a7037faee389091`), updates
`hybrid_step_kernel` to round once from the exact sum so plain
`HybridModelDims(dims=D)` wrappers equal `step_kernel(D)` bit for bit above
$2^{53}$, and enforces integer/rational sum checks in unit tests and this
study.

## Evidence classes (evaluated separately, never summed)

### Fatal guards (`4` guards, `G1..G4`, unscored)

- **G1 (Provenance and `transformer.py` byte lock):** `expectations.json`
  SHA-256, freeze-commit ancestry, clean worktree, and
  `simllm/compute/transformer.py` SHA-256
  `9bf8f98e3a34e5c60ecaa287c5f08daf60d8a4da951abeb57a7037faee389091` match.
- **G2 (Super-$2^{53}$ coverage):** cells `S1..S5` each exceed
  `9,007,199,254,740,992` integer FLOPs (`> 2^53`).
- **G3 (Sub-$2^{53}$ exact float compatibility):** on `S6_sub_2_53_mixed_reference`,
  `float(exact.flops) == kernel.flops` and
  `float(exact.bytes_moved) == kernel.bytes_moved` across fused and all family
  kernels.
- **G4 (Repeat determinism):** two independent evaluations yield identical
  canonical digests.

### Scored exact-oracle relations (`16` rows across `4` families, `E1..E4`)

- **E1 (`6` rows, exact integer FLOP and `Fraction` byte conservation across `S1..S6`):**
  For each cell `S1..S6`, `sum(f.flops for f in families) == fused.flops` in
  `int`, `sum(f.bytes_moved for f in families) == fused.bytes_moved` in
  `Fraction`, and both match an independent stdlib closed-form recomputation
  with `0` residual.
- **E2 (`4` rows, plain `HybridModelDims(dims=D)` wrapper bit-identity above $2^{53}$):**
  Across `num_new_tokens` in `{32768, 32769, 40961, 65536}` on `S1`'s geometry,
  `hybrid_step_kernel(HybridModelDims(dims=D), rec, 3)` equals
  `step_kernel(D, rec, 3)` on `flops` and `bytes_moved` (`0.0` float
  discrepancy and `0` integer discrepancy).
- **E3 (`3` rows, IEEE-754 double-rounding and ULP-masking characterization on `S1`):**
  - Exact integer FLOPs on `S1` equal `27,766,778,372,440,836`.
  - Per-family `float` sum minus single-rounded `fused.flops` equals `+4`
    FLOPs while exact integer residual equals `0`.
  - **Post-specified tie-direction correction (after `FAIL` `run1`):** because
    `27,766,778,372,440,836 % 8 == 4` carries an odd LSB at `ULP = 4`,
    `float(exact_flops + 1) == float(exact_flops)` and
    `float(exact_flops - 1) == float(exact_flops)` hold (`±1` masked to
    `exact_flops`), while the `+2` midpoint ties to even (`float(exact_flops +
    2) == float(exact_flops + 4)`), whereas integer comparison distinguishes
    every `±1` and `+2` offset.
- **E4 (`3` rows, `RooflineProvider` picosecond agreement above $2^{53}$):**
  Across `{b100, h200, a100}`, `RooflineProvider(0.7).estimate` produces
  identical `DurationEstimate` tuples on `step_kernel(D)` and
  `hybrid_step_kernel(HybridModelDims(dims=D))` for `S1` and `S2`.

### Scored corruption and refusal controls (`8` controls, `R1..R2`)

- **R1 (`5` controls, sub-ULP `+1` FLOP family corruption caught in integer domain):**
  Adding `+1` FLOP to `attn_gemm`, `attn_score`, `linear_attn`, `mlp_gemm`, or
  `lm_head` on `S5_hybrid_deltanet_397b_64k_prefill` raises `ValueError` in
  `assert_exact_family_work_sum` with exact residual `+1` even when `float`
  comparison masks the `+1` perturbation.
- **R2 (`3` controls, fractional-byte corruption and invalid argument refusals):**
  - Adding `+Fraction(1, 8)` byte to `kv_read` raises `ValueError` in
    `assert_exact_family_work_sum`.
  - Passing `num_sampled = -1` or `num_sampled = True` (`bool`) raises
    `ValueError` / `TypeError`.
  - Passing an unsupported `dims` object raises `TypeError`.
