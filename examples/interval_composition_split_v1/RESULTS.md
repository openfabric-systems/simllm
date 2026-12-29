# Interval Composition Split Study Results (`PLAY-15`)

## Provenance and verdict

- **Task closed:** `PLAY-15`
- **Verdict:** **PASS** on `run1` (`0` pre-scoring, void, or failed runs)
- **Expectations freeze commit:** `5861fca8c1c85d76a86193cfd227be98d76f7ec6`
  (`expectations.json` SHA-256
  `0fd5d36d6ecce696e29b32455fb6ed3d25be9020fdc40672c2f6c69564e246b2`)
- **Implementation commit:** `4b06e8751493cc471313e6e2a6824dd6c6400e8e`
- **Scored result artifact:** `results.json` (SHA-256
  `d16b67e645065072f14e223730a650aa2c159e2aa3f2e9e0a62046f5d0aa35a2`)
- **Execution environment:** Python `3.10.18`, vLLM `0.27.1` (`SimWorker`),
  Transformers `5.15.1`, pinned `ibm-granite/granite-3.0-1b-a400m-instruct`
  snapshot `ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445` (`config.json` SHA-256
  `ca4bb3a5c1bdef988ab413e0d731640446da65316e4ed16de3666cd96ecc3a0b`),
  `HtsimStepSink` (`rnic-nn-fluid`, `ep_world = 8`), `b100` roofline (`0.7`
  derate), `ideal` host profile.
- **Portable reproduction command:**

```bash
SIMLLM_TXT2BIN="$SIMLLM_TXT2BIN" \
  PYTHONPATH=. "$SIMLLM_VLLM_PYTHON" \
  examples/interval_composition_split_v1/run_study.py \
  --cache-dir "$HF_HOME" \
  --htsim-rnic "$SIMLLM_HTSIM_RNIC" \
  --run-dir "$SIMLLM_RUN_DIR" \
  --max-parallel-cells 3
```

## Summary of evidence classes (kept strictly separate)

Counts from different evidence classes are never summed:

- **Fatal-unscored guards:** `6` declared, **`6` held** (`0` violated; run not
  void).
- **Scored exact-oracle relations:** **`12` of `12` passed** across `9` cells,
  `36` served request runs, `675` reduced inter-token decode intervals, `24`
  paired cross-bandwidth request comparisons, `166,836` per-request directed
  MoE byte rows, `93,066` executed `.goal` file rows, and `2,352` three-point
  fabric-affinity artifact checks (`0.0` worst relative residual).
- **Scored prospective behavioral relations:** **`8` of `8` instances passed**
  across `3` families (`6` family-halving stable-class serialization bound
  instances covering `315` composition-stable intervals, `1` causal isolation
  comparison on `r01`, and `1` matched-step/zero-queue-TTFT halving bound
  covering `107` matched steps and `10` zero-offset TTFT pairs).
- **Scored refusal controls:** **`4` of `4` passed** (`R1`..`R4`).

## Per-request TPOT composition split across all `24` paired comparisons

`HtsimRequestMetricReducer.decode_intervals()` records every inter-token decode
interval `k` (`1 <= k <= token_count - 1`) together with its ordered scheduled
step sequence `(request_id, phase, num_new_tokens, context_length)` while
keeping `RequestLatencyTotals` (`11` fields) and its conservation identity
`tpot_ps * (token_count - 1) == decode_attribution.total_ps == last_token_at_ps - first_token_at_ps`
unchanged. `compare_request_tpot_composition()` partitions intervals into
`composition_stable` (identical step cohort tuples `(request_id, phase,
num_new_tokens)` and `queue_ps == 0` on both sides) versus
`composition_changed`, decomposing `candidate_tpot_ps - reference_tpot_ps`
exactly into `serialization_tpot_delta_ps + coscheduling_tpot_delta_ps`:

| Family | Halving | Req | Tokens | Intervals (`S` / `C`) | Unsplit TPOT ratio | Stable-class TPOT ratio | Serialization delta (us) | Co-scheduling delta (us) |
|---|---|---|---:|---|---:|---:|---:|---:|
| `staggered_a` | `400G -> 200G` | `r00` | 24 | `23` (`18` / `5`) | `1.1388` | `1.0808` | `+13.436` | `+17.759` |
| `staggered_a` | `400G -> 200G` | `r01` | 3 | `2` (`2` / `0`) | `1.0896` | `1.0896` | `+19.157` | `+0.000` |
| `staggered_a` | `400G -> 200G` | `r02` | 32 | `31` (`29` / `2`) | `1.0712` | `1.0667` | `+13.052` | `+1.824` |
| `staggered_a` | `200G -> 100G` | `r00` | 24 | `23` (`17` / `6`) | `1.2563` | `1.1575` | `+26.994` | `+38.624` |
| `staggered_a` | `200G -> 100G` | `r01` | 3 | `2` (`1` / `1`) | **`2.6281`** | **`1.1616`** | **`+18.912`** | **`+360.274`** |
| `staggered_a` | `200G -> 100G` | `r02` | 32 | `31` (`28` / `3`) | `1.1436` | `1.1315` | `+26.713` | `+5.426` |
| `simultaneous_a` | `400G -> 200G` | `r00` | 24 | `23` (`23` / `0`) | `1.0910` | `1.0910` | `+19.558` | `+0.000` |
| `simultaneous_a` | `400G -> 200G` | `r01` | 3 | `2` (`2` / `0`) | `1.1262` | `1.1262` | `+28.221` | `+0.000` |
| `simultaneous_a` | `400G -> 200G` | `r02` | 32 | `31` (`31` / `0`) | `1.0799` | `1.0799` | `+16.960` | `+0.000` |
| `simultaneous_a` | `200G -> 100G` | `r00` | 24 | `23` (`23` / `0`) | `1.1668` | `1.1668` | `+39.115` | `+0.000` |
| `simultaneous_a` | `200G -> 100G` | `r01` | 3 | `2` (`2` / `0`) | **`1.2242`** | **`1.2242`** | **`+56.443`** | **`+0.000`** |
| `simultaneous_a` | `200G -> 100G` | `r02` | 32 | `31` (`31` / `0`) | `1.1479` | `1.1479` | `+33.920` | `+0.000` |
| `staggered_six` | `400G -> 200G` | `r00` | 24 | `23` (`7` / `16`) | `1.2798` | `1.1182` | `+8.008` | `+63.445` |
| `staggered_six` | `400G -> 200G` | `r01` | 3 | `2` (`2` / `0`) | `1.0896` | `1.0896` | `+19.157` | `+0.000` |
| `staggered_six` | `400G -> 200G` | `r02` | 32 | `31` (`14` / `17`) | `1.2000` | `1.1417` | `+14.596` | `+34.033` |
| `staggered_six` | `400G -> 200G` | `r03` | 20 | `19` (`11` / `8`) | `1.2448` | `1.1669` | `+22.734` | `+38.783` |
| `staggered_six` | `400G -> 200G` | `r04` | 24 | `23` (`15` / `8`) | `1.1952` | `1.1465` | `+21.961` | `+24.582` |
| `staggered_six` | `400G -> 200G` | `r05` | 16 | `15` (`8` / `7`) | `1.1993` | `1.1706` | `+21.482` | `+25.078` |
| `staggered_six` | `200G -> 100G` | `r00` | 24 | `23` (`8` / `15`) | `1.5078` | `1.3026` | `+29.572` | `+136.388` |
| `staggered_six` | `200G -> 100G` | `r01` | 3 | `2` (`1` / `1`) | `2.6281` | `1.1616` | `+18.912` | `+360.274` |
| `staggered_six` | `200G -> 100G` | `r02` | 32 | `31` (`13` / `18`) | `1.3415` | `1.2578` | `+28.543` | `+71.104` |
| `staggered_six` | `200G -> 100G` | `r03` | 20 | `19` (`8` / `11`) | `1.4176` | `1.3239` | `+39.613` | `+91.018` |
| `staggered_six` | `200G -> 100G` | `r04` | 24 | `23` (`13` / `10`) | `1.3526` | `1.2681` | `+40.695` | `+59.772` |
| `staggered_six` | `200G -> 100G` | `r05` | 16 | `15` (`8` / `7`) | `1.3720` | `1.3216` | `+49.824` | `+54.411` |

## Mechanism verification

1. **Resolution of the `end_to_end_replay_v1` `2.6281x` `r01` residual (`B2`):**
   Under `1.0 ms` arrival gating (`staggered_a`, `200G -> 100G`), `r01`
   reproduces its exact `2.6281x` unsplit TPOT ratio (`233.742 us -> 612.928 us`,
   `+379.186 us`). Splitting its two inter-token intervals by step composition
   shows interval `1` (`[r00 decode 1, r01 decode 1]` in both cells) moves by
   `1.1616x` (`+18.912 us` contribution to TPOT), strictly inside `(1, 2)`,
   whereas interval `2` changes from `[r00 decode 1, r01 decode 1]` (`2` tokens)
   to `[r00 decode 1, r01 decode 1, r02 prefill 18]` (`20` tokens), contributing
   `+360.274 us` (`95.01%` of the TPOT shift) as `coscheduling_tpot_delta_ps`.
2. **Simultaneous-arrival control (`E10`, `B2`):** Admitting the identical three
   requests at `0 ps` (`simultaneous_a`) eliminates arrival-gated schedule drift
   completely (`32` exact-matched steps at `400G`, `200G`, and `100G`;
   `changed_interval_count == 0` and `coscheduling_tpot_delta_ps == 0` on all
   `6` comparisons), bringing `r01`'s `200G -> 100G` TPOT ratio to `1.2242x`.
3. **Stable-class halving bound (`B1`):** Across all `6` family-halving pairs
   (`315` composition-stable intervals in total, including `108` under the
   six-request staggered arrival train `staggered_six`), every single
   composition-stable interval ratio lies in `[1.0441, 1.3475]`, strictly inside
   `(1, 2)` with `0` violations.

## Scope limits

Like `examples/end_to_end_replay_v1`, this study prices compute with the
uncalibrated `0.7` `b100` roofline (`ideal` host profile) and fluid fabric
service (`rnic-nn-fluid`); it supports structural conservation, causal
serialization-versus-coscheduling attribution, and relative bandwidth sweeps,
and makes no hardware calibration claim (`COMP-1` remains open).
