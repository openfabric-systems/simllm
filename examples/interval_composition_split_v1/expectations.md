# Interval Composition Split Expectations (`PLAY-15`)

This file and `expectations.json` are frozen before any library implementation
or study execution for `PLAY-15`.

## Question and identifying observation

`examples/end_to_end_replay_v1` registered that halving the fabric link rate
raises every step makespan and every request's TTFT and TPOT by a factor
strictly inside `(1, 2)` because compute and per-collective propagation do not
scale with bandwidth. Every matched-composition step makespan obeyed that bound
on both `400 -> 200 Gbit/s` and `200 -> 100 Gbit/s`, and five of six Case A
request TPOT comparisons obeyed it, but `r01` moved its unsplit TPOT by `2.628x`
from `200` to `100 Gbit/s`. At `100 Gbit/s` the slower fabric delayed earlier
steps enough that `r02`'s arrival-gated `18`-token prefill landed between
`r01`'s second and third tokens, turning one of `r01`'s two inter-token
intervals from a `2`-token decode step into a `20`-token mixed prefill+decode
step.

The identifying observation is the per-step scheduling composition behind each
inter-token decode interval. For request $r$ emitting $N_r \ge 2$ tokens at
completion timestamps $t_1 < t_2 < \dots < t_{N_r}$, interval
$k \in \{1, \dots, M_r\}$ ($M_r = N_r - 1$) spans $[t_k, t_{k+1}]$ with duration
$\Delta_r(k) = t_{k+1} - t_k$ and ordered scheduled-step sequence
$\Sigma_r(k) = (\sigma_1, \dots, \sigma_m)$, where each step $\sigma$ records
every scheduled member `(request_id, phase, num_new_tokens, context_length)` and
its batch-work cohort key `tuple((s.request_id, s.phase.value, s.num_new_tokens)
for s in record.scheduled)`.

Comparing a reference cell (`fast`) against a candidate cell (`slow`) for the
same request $r$ and token count $N_r$:

- Interval $k$ is **composition-stable** ($k \in \mathcal{S}$) iff its ordered
  step cohort signature agrees across both cells
  ($\Sigma_r^{\text{ref}}(k) == \Sigma_r^{\text{cand}}(k)$ on cohort keys) and
  neither side carries scheduler deferral queue wait inside the interval
  (`queue_ps == 0` on both sides).
- Otherwise interval $k$ is **composition-changed** ($k \in \mathcal{C}$), with
  $|\mathcal{S}| + |\mathcal{C}| = M_r = N_r - 1$.

The exact rational TPOT shift decomposes additively without remainder:

$$\text{TPOT}^{\text{cand}} - \text{TPOT}^{\text{ref}}
  = \underbrace{\frac{1}{M_r}\sum_{k \in \mathcal{S}}
      \left(\Delta_r^{\text{cand}}(k) - \Delta_r^{\text{ref}}(k)\right)}_{\text{serialization\_tpot\_delta\_ps}}
  + \underbrace{\frac{1}{M_r}\sum_{k \in \mathcal{C}}
      \left(\Delta_r^{\text{cand}}(k) - \Delta_r^{\text{ref}}(k)\right)}_{\text{coscheduling\_tpot\_delta\_ps}},$$

while `RequestLatencyTotals` and its existing identity
`tpot_ps * (token_count - 1) == decode_attribution.total_ps == last_token_at_ps - first_token_at_ps`
remain unchanged.

## Experimental matrix (`9` cells, `3` families x `3` bandwidths)

All cells run pinned `ibm-granite/granite-3.0-1b-a400m-instruct`
(`ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445`) through live in-process vLLM
`0.27.1` (`SimWorker`, `enable_chunked_prefill=False`, `max_num_seqs=16`,
`num_gpu_blocks_override=512`), CPU greedy preplay capture, `ep_world = 8`,
`rnic-nn-fluid` `HtsimStepSink`, `b100` roofline (`0.7` derate) and `ideal`
host initiation across `400`, `200` and `100 Gbit/s`:

1. `staggered_a` (`a_staggered_400g`, `a_staggered_200g`, `a_staggered_100g`):
   requests `r00..r02` under `ARRIVAL_GATED` admission at `1.0 ms`
   (`1,000,000,000 ps`) spacing (`6` paired request comparisons across the two
   halvings).
2. `simultaneous_a` (`a_simultaneous_400g`, `a_simultaneous_200g`,
   `a_simultaneous_100g`): control with the identical three requests `r00..r02`
   and identical captured routing admitted together at `0 ps` (`6` paired
   request comparisons).
3. `staggered_six` (`six_staggered_400g`, `six_staggered_200g`,
   `six_staggered_100g`): six requests `r00..r05` under `ARRIVAL_GATED`
   admission at `1.0 ms` spacing (`12` paired request comparisons).

## Evidence classes (kept strictly separate)

### Fatal-unscored guards (`6`)

- `G1_pinned_environment_and_capture`: vLLM `0.27.1`, pinned Granite snapshot
  (`config.json` SHA-256
  `ca4bb3a5c1bdef988ab413e0d731640446da65316e4ed16de3666cd96ecc3a0b`),
  executable `htsim_rnic`, non-empty CPU greedy capture covering `r00..r05`,
  and `quiescent == True` with `routing_mode == "captured"` on every simulated
  step of all `9` cells.
- `G2_makespan_and_inactive_components`: every step conserves
  `completed_at_ps == virtual_time_ps + step_latency_ps` and its artifact
  service sum, and every reduced `RequestMetric` has
  `kv_ps == dma_ps == nic_ps == control_ps == 0`.
- `G3_physical_step_service_bounds`: in `a_staggered_400g`, decode compute
  service lies in `[60 us, 200 us]`, prefill makespans lie in `[0.27 ms, 3.0 ms]`
  and pure-decode makespans lie in `[0.15 ms, 0.60 ms]`.
- `G4_staggered_case_a_schedule_divergence_realized`: `staggered_a` on
  `200 -> 100 Gbit/s` realizes at least `1` `composition_changed` inter-token
  interval and an unsplit `r01` TPOT ratio strictly above `2`.
- `G5_staggered_six_multi_intrusion_realized`: `staggered_six` across both
  halvings realizes at least `4` `composition_changed` inter-token intervals and
  at least `40` `composition_stable` inter-token intervals.
- `G6_request_latency_totals_schema_unchanged`: `RequestLatencyTotals` retains
  its exact `11` accepted field names and order without addition or removal.

### Scored exact-oracle relations (`12`)

- `E1_oracle_token_and_stop_replay`: all `36` served request runs reproduce the
  CPU greedy capture's output token IDs and stop reasons exactly.
- `E2_goal_artifact_routing_fidelity`: independent standard-library
  recomputation from `greedy.jsonl` matches `step_moe_alltoalls`, every
  executed `.goal` file on disk, and rank-0 dispatch/combine ownership across
  all `9` cells.
- `E3_existing_ttft_and_tpot_conservation`: all `36` `RequestLatencyTotals` rows
  conserve `ttft_ps`, `decode_attribution.total_ps`, `decode_media.total_ps`
  and `tpot_ps * (token_count - 1)`.
- `E4_decode_interval_contiguous_telescoping`: for all `36` request runs,
  `len(intervals) == token_count - 1`, endpoints telescope contiguously from
  `first_token_at_ps` to `last_token_at_ps`, and each interval conserves
  `latency_ps == attribution.total_ps == media.total_ps`.
- `E5_decode_interval_componentwise_rollup`: summing `interval.attribution` and
  `interval.media` across a request's intervals reproduces
  `totals.decode_attribution` and `totals.decode_media` across every field.
- `E6_interval_step_composition_matches_step_stream`: every interval's recorded
  `IntervalStepComposition` sequence matches the scheduled steps in
  `steps.jsonl` between its token boundaries.
- `E7_class_cardinality_and_span_partition`: across all `24` paired request
  comparisons, `stable_interval_count + changed_interval_count == token_count - 1`
  and stable plus changed span sums equal reference and candidate decode spans.
- `E8_rational_tpot_weighted_class_reconstitution`: across all `24` paired
  request comparisons, the cardinality-weighted sum of class-conditional TPOTs
  equals `reference_tpot_ps` and `candidate_tpot_ps` as exact `Fraction`s.
- `E9_additive_serialization_plus_coscheduling_identity`: across all `24` paired
  request comparisons,
  `reference_tpot_ps + serialization_tpot_delta_ps + coscheduling_tpot_delta_ps == candidate_tpot_ps`
  and
  `reference_decode_span_ps + serialization_span_delta_ps + coscheduling_span_delta_ps == candidate_decode_span_ps`.
- `E10_simultaneous_control_zero_coscheduling_term`: across all `6` paired
  request comparisons in `simultaneous_a`, `changed_interval_count == 0`,
  `coscheduling_span_delta_ps == 0`, `coscheduling_tpot_delta_ps == 0`, and
  step `exact_signature` sequences match across `400`, `200` and `100 Gbit/s`.
- `E11_three_point_fabric_affinity_over_matched_steps`: across every
  `exact_signature`-matched step shared across `400`, `200` and `100 Gbit/s` in
  each family, every active artifact satisfies
  `|S(100G) - 3*S(200G) + 2*S(400G)| <= max(1000 ps, 1e-6 * S(100G))`.
- `E12_reducer_determinism_on_replay`: re-reducing each cell's step stream into
  a fresh `HtsimRequestMetricReducer` produces identical `totals()` and
  `decode_intervals()` tuples.

### Scored behavioral relations (`3` families, `8` instances)

- `B1_stable_class_halving_bound` (`6` instances: `staggered_a`,
  `simultaneous_a`, `staggered_six` across `400 -> 200 Gbit/s` and
  `200 -> 100 Gbit/s`): every `composition_stable` inter-token interval obeys
  `1 < candidate_latency_ps / reference_latency_ps < 2`, and every request with
  `stable_interval_count >= 1` obeys `1 < stable_tpot_ratio < 2`.
- `B2_r01_causal_coscheduling_isolation` (`1` instance): on `200 -> 100 Gbit/s`,
  `r01` in `staggered_a` has unsplit TPOT ratio `> 2`, `stable_tpot_ratio`
  strictly inside `(1, 2)`, and `coscheduling_tpot_delta_ps > serialization_tpot_delta_ps > 0`
  with a prefill member present in its `composition_changed` interval; in
  `simultaneous_a`, `r01` has `coscheduling_tpot_delta_ps == 0` and overall TPOT
  ratio strictly inside `(1, 2)`.
- `B3_matched_step_and_zero_queue_ttft_halving_bound` (`1` instance): across all
  `6` family-halving pairs, every `exact_signature`-matched step makespan and
  every zero-arrival-offset (`arrived_at_ps == 0`) request TTFT obeys
  `1 < slow / fast < 2`.

### Refusal controls (`4`)

- `R1_mismatched_request_id_refused`
- `R2_mismatched_token_count_refused`
- `R3_single_token_request_without_tpot_refused`
- `R4_corrupted_interval_span_refused`
