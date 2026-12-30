# Integer-domain fused-versus-family kernel work sums v1: results (COMP-8)

Status: **PASS** (`COMP-8` closed).

## Chronology and frozen provenance

- Baseline `as_of_commit`: `52a91ebbe22b1d1850136106431e1ceb639cde54`
- Expectations-only freeze commit:
  `6bf59a83b8eb927e4511b7c1f36d46322ac05fd7` (`expectations.json` SHA-256
  `b27845d16a5467205659bcc80af561747fb45a17832d941f8c76987d5102269e`,
  untouched across all runs)
- Implementation commit: `ddf3109306bc79a7249827699ced4b49d4eef5e8`
  (`simllm/compute/exact_work.py`, single-rounding fix in
  `simllm/compute/hybrid.py:hybrid_step_kernel`, unit tests, and `run_study.py`).
- `FAIL` `run1` (`results.json` SHA-256
  `0f1d047b14966f5eaac04552817560e84802558701a1389312a9eb016ab2aefd`,
  preserved unchanged): held `4/4` fatal guards, `8/8` corruption and refusal
  controls, and `15/16` exact-oracle rows; the single failing row in `E3`
  checked `float(s1_exact + 2) == float(s1_exact)`, whereas
  `27,766,778,372,440,836 % 8 == 4` has an odd mantissa LSB at `ULP = 4`, so
  `±1` round back to `s1_exact` while the `+2` midpoint ties to even
  (`s1_exact + 4`).
- Post-specified `E3` midpoint amendment commit `3f89035a` and checker commit
  `b1de33f2` (`expectations.json` untouched).
- Scored `run2` (`results.json` SHA-256
  `8abc4dcafa467458e36e4294f6709c823b8a6db572c8421d60df3ce5216ff69d`):
  **PASS** (`15/15` prospective exact-oracle rows, `1/1` post-specified
  IEEE-754 tie-to-even row, `8/8` corruption and refusal controls, and `4/4`
  fatal guards).

## Evidence summary by class (never summed)

| Evidence class | Held | Evaluated | Verdict |
|---|---:|---:|---|
| Fatal structural, byte-lock, regime, and determinism guards (`G1..G4`) | 4 | 4 | HELD |
| Prospective exact-oracle integer/Fraction conservation and wrapper-identity rows (`E1`, `E2`, `E3` rows 1-2, `E4`) | 15 | 15 | HELD |
| Post-specified IEEE-754 tie-to-even ULP-masking witness row (`E3` row 3) | 1 | 1 | HELD |
| Scored sub-ULP corruption and refusal controls (`R1..R2`) | 8 | 8 | HELD |

## Key findings

1. **Zero integer FLOP and rational byte residual across super-$2^{53}$ shapes (`E1`, `6/6`):**
   - Across `32,768`-, `65,536`-, and `65,537`-token prefill steps up to
     `131,073` context on 180B-to-405B dense, 671B routed-MoE, 4.5-bit-weight /
     6-bit-KV quantized, and 397B Gated-DeltaNet hybrid ranks (`2.78e16` to
     `9.58e16` FLOPs, up to `10.6x 2^53`), `verify_exact_family_work_sum`
     confirmed `0` integer FLOP residual and `0` `Fraction` byte residual
     against an independent stdlib closed-form oracle while keeping
     `simllm/compute/transformer.py` locked at SHA-256
     `9bf8f98e3a34e5c60ecaa287c5f08daf60d8a4da951abeb57a7037faee389091`.
2. **Elimination of `hybrid_step_kernel` double rounding above $2^{53}$ (`E2` `4/4`, `E3`, `E4` `3/3`):**
   - On `S1_dense_180b_32k_witness` (`27,766,778,372,440,836` exact FLOPs,
     `ULP = 4`), summing per-family `float` FLOPs yields
     `27,766,778,372,440,840.0` (`+4` FLOP double-rounding discrepancy).
     Computing `hybrid_step_kernel`'s fused `flops` and `bytes_moved` from one
     exact integer/rational sum before casting to `float` makes
     `hybrid_step_kernel(HybridModelDims(dims=D))` match `step_kernel(D)` and
     `RooflineProvider(0.7)` (`b100`, `h200`, `a100`) bit for bit across all
     four super-$2^{53}$ witness token lengths (`32768`, `32769`, `40961`,
     `65536`).
3. **Sub-ULP `+1` FLOP and `+1/8` byte defect detection (`R1..R2`, `8/8`):**
   - Injecting `+1` FLOP into any of the five compute-bearing families
     (`attn_gemm`, `attn_score`, `linear_attn`, `mlp_gemm`, `lm_head`) on `S5`
     or `+1/8` byte into `kv_read` raised `ValueError` in
     `assert_exact_family_work_sum` (`6/6`), and invalid `num_sampled` or `dims`
     inputs raised `ValueError` / `TypeError` (`2/2`).
