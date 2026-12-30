# Pre-play pressure vs scheduler-recompute expectations (PLAY-9)

Frozen before adding `simllm/preplay/pressure.py`, updating
`simllm/preplay/__init__.py`, writing unit tests or the study runner, or
executing any live `VllmCpuRunner` capacity cell. The published negative `64`
versus `256` result in [framework_oracle_v1](../framework_oracle_v1/RESULTS.md)
is retained verbatim and locked by SHA-256 as chronology.

## Physical diagnosis and pre-registered family (`PLAY-9`)

With `block_size = 16` tokens and vLLM's `1` reserved null block
(`usable_blocks = kv_token_capacity / 16 - 1`), a `4`-request submission group
experiences two structurally distinct mechanisms depending on when block 2 is
demanded:

1. **`decode_growth_recompute` (`recompute-a..d`, `13..14` prompt tokens,
   `max_new_tokens = 16`, `28..29` forwarded tokens):**
   - Each request requires `ceil(P / 16) = 1` block (`16` slot-tokens) at
     prefill admission and expands to `ceil((P + L - 1) / 16) = 2` blocks
     (`32` slot-tokens) when crossing token `16 -> 17` during decode.
   - At **low capacity (`80` configured tokens = `64` usable tokens = `4`
     usable blocks)**, all `4` requests admit simultaneously into
     `Scheduler.running` (`4 * 1 = 4` blocks). When running requests cross into
     their second block during decode with `0` free blocks remaining, vLLM's
     scheduler invokes `_preempt_request` (`true-scheduler-recompute`), freeing
     victim blocks and later re-prefilling the preempted requests with positive
     recompute block-allocation surplus.
   - At **high capacity (`256` configured tokens = `240` usable tokens = `15`
     usable blocks `>= 8` peak blocks)**, all `4` requests complete concurrently
     with `0` preemptions (`uncontended`) and bit-identical greedy output token
     sequences.
2. **`admission_deferral_control` (`deferral-a..d`, `22..23` prompt tokens,
   `max_new_tokens = 8`, `29..30` forwarded tokens):**
   - Identical aggregate completion demand (`4 * 2 = 8` blocks = `128`
     slot-tokens), but each request already requires `ceil(P / 16) = 2` blocks
     at prefill admission and `0` additional blocks during decode.
   - At **low capacity (`80` configured tokens = `4` usable blocks)**, vLLM
     admits only `2` requests into `Scheduler.running` (`2 * 2 = 4` blocks) and
     holds the remaining `2` in `Scheduler.waiting` (`admission-deferral`),
     completing all `4` requests in two waves with `0` preemptions and `0`
     recompute surplus. This reproduces and explains the first pressure study's
     negative mechanism while isolating true scheduler recompute in the paired
     decode-growth family.

## Evidence classes (strictly separate, never summed)

### 1. Scored prospective behavioral instances (`B1..B6`, `6` genuine-risk instances, evaluated before fatal checks)

- `B1_recompute_low_has_preemptions`: `decode_growth_recompute` at `80` tokens
  records `total_preemption_events >= 1` (`preempted_request_count >= 1`) and
  classifies as `true-scheduler-recompute`.
- `B2_recompute_low_has_recompute_surplus`: every preempted request in
  `recompute@80` records `recompute_surplus_tokens >= 16`, while every
  unpreempted request records `recompute_surplus_tokens == 0`.
- `B3_recompute_high_zero_preemptions`: `decode_growth_recompute` at `256`
  tokens records `0` preemptions, `0` recompute surplus, and classifies as
  `uncontended`.
- `B4_deferral_low_zero_preemptions`: `admission_deferral_control` at `80`
  tokens (`128 > 64` usable slot-tokens demand) records `0` preemptions, `0`
  recompute surplus, and classifies as `admission-deferral`.
- `B5_deferral_high_zero_preemptions`: `admission_deferral_control` at `256`
  tokens records `0` preemptions, classifies as `uncontended`, and matches
  `deferral@80` output tokens identically.
- `B6_paired_low_capacity_separation`: at identical `80`-token capacity and
  `128`-token logical block demand, `recompute@80` strictly exceeds
  `deferral@80` in both preemption count and total allocated slot-tokens.

### 2. Fatal structural, qualification, and chronology guards (`G1..G5`, unscored; any failure voids the run)

- `G1`: external `--out-dir` outside the checkout and frozen `expectations.json`
  SHA-256 intact.
- `G2`: `examples/framework_oracle_v1/RESULTS.md` and `expectations.md` match
  their frozen SHA-256 digests byte for byte.
- `G3`: live `VllmCpuRunner` CPU qualification (`CpuPlatform`, `CPUWorker`,
  `CPUModelRunner`, `GraniteMoeForCausalLM` on `cpu`, `0` CUDA allocation bytes,
  `kv_page_size = 16`, exact `80` and `256` capacities) holds in all four cells.
- `G4`: canonical `simllm-preplay-trace-v1`, `simllm-preplay-trace-v2`, and
  `simllm-preplay-pressure-reconciliation-v1` round-trips are lossless.
- `G5`: every cell obeys `0 < peak_live_tokens <= usable_token_capacity` and
  drains to `final_live_tokens == 0` at quiescence.

### 3. Exact-oracle reconciliation and cross-runner determinism rows (`16` rows across `E1..E3`, unscored exact oracle)

- `E1` (`4` rows): `0` counter-to-event or block-conservation defects across all
  four live `VllmCpuRunner` cells (`framework_preemption_count ==
  preemption_event_count` and `framework_cached_tokens ==
  initial_prefix_hit_tokens` for every request).
- `E2` (`4` rows): `recompute-a..d` greedy output token sequences and
  `length-cap` stop reasons match exactly between `recompute@80` (with
  preemption and recompute) and `recompute@256` (without preemption).
- `E3` (`8` rows): all `8` requests (`recompute-a..d` and `deferral-a..d`) match
  the independent `TransformersCpuRunner` `simllm-preplay-trace-v1` capture
  token for token.

### 4. Scored refusal and defect-detection controls (`R1..R6`, `6` instances)

- `R1..R5`: synthetic corruptions of preemption counters, initial prefix-hit
  tokens, unexplained allocation surplus without preemption, unreleased blocks
  at quiescence, and usable-capacity overrun each emit their exact defect code.
- `R6`: strict `simllm-preplay-pressure-reconciliation-v1` JSON reader and
  capacity-pair comparator reject malformed schemas, unknown fields, and
  mismatched request sets with `ValueError`.
