# Expectations: live in-process SGLang nonideal host step cost (SGL-26)

Frozen before modifying `simllm/backends/step_sink.py` or
`simllm/adapters/sglang/worker.py`, before writing the study runner or tests,
and before executing any live nonideal SGLang scheduler cell. Every literal in
`expectations.json` is derived from model geometry and the frozen host-profile
constants with standard-library integer arithmetic only.

## Scope and honest transfer disclosure

`SGL-23` (`examples/sglang_host_step_v1`) added `select_sglang_host_model` and
replayed nine pre-captured `StepRecord` rows through `HtsimStepSink` without
importing or running SGLang. `SGL-26` closes the remaining live adapter gap:

1. Drive a real stock SGLang `Scheduler` and `SimTpModelWorker` in-process via
   `SglangSchedulerPump` at pinned commit
   `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3` (`0.5.19.dev345+gbfeae4e79`) across
   `ideal` and six calibrated host selections (`graph122`, `graph123`,
   `graph440`, `eager41`, `eager42`, `eager567`).
2. Carry the per-step host launch floor through emitted `StepResult` timestamps
   and `HtsimRequestMetricReducer` into per-request TTFT and TPOT.
3. Reproduce `examples/sglang_host_step_v1`'s exact per-step composition on the
   same emitted live `StepRecord` stream, while preserving every accepted live
   `ideal` SGLang artifact byte-for-byte.
4. Settle the collective-free fallback divergence between `HtsimStepSink` and
   `SimTpModelWorker._settle` before any run executes.

As in `SGL-23`, no constant in the enabled cells was measured on SGLang:

- Per-launch points (`809,306` ps for `turing-cuda-graph`, `2,364,255` ps for
  `turing-eager-host`) come from the GTX 1660 Ti (`gtx1660-ti-sm75`) capture on
  an AMD Ryzen 9 3950X host in `examples/host_step_cost_v1`.
- Transferred launch counts (`[440, 567]`) come from the static vLLM 0.26.0
  enumeration in `examples/compute_fidelity_v1`; SGLang's own per-step launch
  count remains `SGL-24`.
- Compute is priced against the `b100` envelope (`1.8e15` FLOP/s, `8.0e12` B/s,
  `0.7` efficiency) via `_PinnedEnvelopeProvider` while presenting
  `gtx1660-ti-sm75` to `HostInitiationModel`. Every enabled cell is a disclosed
  three-source device hybrid (`calibration_claim: false`).

## Pre-registered authority settlement for collective-free steps

When a step carries collectives (for example, expert-parallel width 8 on
`ep_ranks=(0..7)` with positive `new_tokens`), `HtsimStepSink` lowers through
`SerialStepLowerer.timing(record)` (`simllm/backends/step_lowerer.py`), which
encloses calibrated host-composed compute to the next whole nanosecond:

`enclosed_compute_ps = 1000 * ceil(max(C, N * g) / 1000)`

When a step carries no collective (every step of a single-rank run with
`tp_ranks=(0,)` and `ep_ranks=None`, or a zero-token drain step),
`HtsimStepSink._plan_step(record)` returns `None`. Prior to `SGL-26`,
`SimTpModelWorker._settle` fell back to `estimate_step_latency_ps`, charging
`max(C, N * g)` in raw picoseconds without whole-nanosecond enclosure and
disagreeing with `SerialStepLowerer` by up to `999` ps per step (`360` ps on
`graph440`, `415` ps on `eager567`).

This freeze settles the authority as follows:

1. **Calibrated host authority (`host_model.is_calibrated`):** the serial
   lowerer's whole-nanosecond enclosure `1000 * ceil(max(C, N * g) / 1000)` is
   the single authoritative step-compute duration on the SGLang chain across
   collective steps, collective-free sink steps, and sink-free single-rank
   worker runs.
   - `HtsimStepSink` (and by inheritance `HtsimPersistentStepSink`) exposes
     `noncollective_step_latency_ps(record) -> int`, returning
     `1000 * sum(max(calc_ns, 1) for calc_ns in timing.layer_calc_ns)` from its
     own `SerialStepLowerer`.
   - When `not self.host_model.is_ideal` and `self.step_sink is not None` and
     `self.step_sink(record)` returns `None`, `SimTpModelWorker._settle` calls
     `self.step_sink.noncollective_step_latency_ps(record)`. Any custom
     nonideal sink that returns `None` without implementing
     `noncollective_step_latency_ps` raises `RuntimeError` (fail-closed
     refusal).
   - When `self.host_model.is_calibrated` and `self.step_sink is None`,
     `SimTpModelWorker._settle` encloses `estimate_step_latency_ps` to
     `((latency_ps + 999) // 1000) * 1000`, agreeing with single-rank
     `HtsimStepSink(tp_ranks=(0,), ep_ranks=None)` on the same geometry to
     `0` ps on every step, TTFT, and TPOT.
2. **Ideal off-path preservation (`host_model.is_ideal`):** untouched.
   `estimate_step_latency_ps` remains un-enclosed when `result is None`, and
   `HtsimStepSink` retains its per-layer integer floor `24 * (C // 24000) * 1000`
   on collective steps, keeping every accepted live and replay SGLang artifact
   byte-identical.

## Frozen live workload and execution topologies

- Frontend: stock SGLang `Scheduler` + `SimTpModelWorker` + `SglangSchedulerPump`
  at commit `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3` (`0.5.19.dev345+gbfeae4e79`,
  Python `3.10.18`), `device="cpu"`, `dtype="float32"`, `tp_size=1`,
  `page_size=1`, `context_length=512`, `max_total_tokens=4096`,
  `max_running_requests=8`, `chunked_prefill_size=-1`, `random_seed=173`,
  `sample_identity=True`, fabricated `token_id=512`.
- Model checkpoint: cached `ibm-granite/granite-3.0-1b-a400m-instruct`
  (`ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445`, `config.json` SHA-256
  `ca4bb3a5c1bdef988ab413e0d731640446da65316e4ed16de3666cd96ecc3a0b`), with
  per-rank `EP=8` geometry (`local_num_experts=4`, resident bytes `553,654,272`,
  KV bytes per token `49,152`) supplied via `SimWorkerConfig(model_dims_override=dims)`
  and `HtsimStepSinkConfig(dims=dims, ...)`.
- Concurrent requests (`4` requests admitted at `t = 0`, `max_new_tokens = 4`):
  `p0..p3` with distinct 8-token prompts `(1000 + 100 * i + s for s in range(8))`
  so `RadixCache` prefix hits are zero (`cached_tokens == 0`).
- Live batch schedule (`4` steps):
  - Step `0` (`extend`): `new_tokens=32`, `kv_tokens=32`, `attention_pairs=128`,
    `sampled=4`, provider service `C_0 = 99,147,702` ps.
  - Step `1` (`decode`): `new_tokens=4`, `kv_tokens=36`, `attention_pairs=32`,
    `sampled=4`, provider service `C_1 = 99,182,811` ps.
  - Step `2` (`decode`): `new_tokens=4`, `kv_tokens=40`, `attention_pairs=36`,
    `sampled=4`, provider service `C_2 = 99,217,920` ps.
  - Step `3` (`decode`): `new_tokens=4`, `kv_tokens=44`, `attention_pairs=40`,
    `sampled=4`, provider service `C_3 = 99,253,028` ps.
- Seven host cells:
  `ideal` (`0`), `graph122` (`98,735,332` ps, masked on all 4 steps),
  `graph123` (`99,544,638` ps, host-bound on all 4 steps),
  `graph440` (`356,094,640` ps), `eager41` (`96,934,455` ps, masked on all 4
  steps), `eager42` (`99,298,710` ps, host-bound on all 4 steps), and
  `eager567` (`1,340,532,585` ps).
- Three live execution topologies across all seven host cells (`21` live cells
  plus `1` hand-built pre-seam `ideal` reference cell and `1` accepted
  `sglang_live_replay_v1` `v2-batch4-unchunked` byte-lock control):
  1. `ep8_sink`: multi-rank `HtsimStepSink` (`rnic-nn-fluid`, `400` Gbit/s,
     `tp_ranks=(0,)`, `ep_ranks=(0..7)`), paired with offline replay of each
     cell's emitted `step-records.jsonl` through a standalone `HtsimStepSink`.
  2. `single_rank_sink`: single-rank `HtsimStepSink` (`tp_ranks=(0,)`,
     `ep_ranks=None`), taking `_plan_step -> None -> noncollective_step_latency_ps`
     on every step.
  3. `single_rank_nosink`: single-rank `step_sink=None`, exercising `_settle`'s
     calibrated whole-nanosecond enclosure directly.

## Physical sanity bounds

- Provider compute floor: `553,654,272 / (8.0e12 * 0.7) = 98,866,834` ps. Every
  step's provider service (`99,147,702` to `99,253,028` ps) sits just above that
  memory-bandwidth floor and is strictly memory-bound.
- Multi-rank fabric bounds (`48` MoE all-to-alls per step at `400` Gbit/s):
  propagation floor `48 * 2,000,000 = 96,000,000` ps; uniform closed form
  `48 * (new_tokens * 2048 * 7 * 20 + 2,000,000) + 48` predicts `1,004,175,408` ps
  for the 32-token prefill step and `208,035,888` ps for each 4-token decode
  step.
- Step latency span: every single-rank step lies in `[99,000,000, 1,400,000,000]`
  ps and every `ep8_sink` step lies in `[194,866,834, 2,500,000,000]` ps
  (post-specified guard-floor refreeze after `run3` voided on an arithmetic typo
  that wrote `300,000,000` ps instead of the derived compute-plus-propagation
  floor `98,866,834 + 96,000,000 = 194,866,834` ps; zero scored exact-oracle,
  behavioral, or refusal expectations changed).

## Evidence classes (strictly separate, never summed)

### Fatal guards (unscored; any violation voids the run)

- `G1`: clean provenance, pinned SGLang `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3`
  (`0.5.19.dev345+gbfeae4e79`), Granite `config.json` SHA-256, and accepted
  `htsim_rnic` / `txt2bin` digests.
- `G2`: in-process live scheduler identity (`Scheduler`, `SimTpModelWorker`,
  `RadixCache` or `UnifiedRadixCache`, `4` emitted steps, `0` cached tokens, `0`
  retractions, `4` terminal completions with `finish_reason == "length"` and `4`
  tokens each) in every live cell.
- `G3`: `ideal` byte-identity both against the pre-seam hand-built `ep8_sink`
  reference (`step-records.jsonl` SHA-256, `StepResult` values, GOAL rollup
  SHA-256, TTFT, TPOT) and against the accepted live `v2-batch4-unchunked`
  off-path artifact in `examples/sglang_live_replay_v1/results.json`
  (`step-records.jsonl` SHA-256
  `ede0e1c2cdde192110925b5eaa5d42bba0a56e7eb1aceeb9cceaa4e9e48c3058`,
  `13,195` bytes, `20` steps, `ttft_ps == 476,635,062`,
  `tpot_ps == 9,062,736,815 / 19`, `final_clock_ps == 9,539,371,877`).
- `G4`: every calibrated cell reports `gpu.name == "gtx1660-ti-sm75"`,
  `provider_envelope == "b100"`, and nonblank `transfer_disclosure`, with
  `HtsimRequestMetricReducer` interval and makespan conservation holding on
  every interval.
- `G5`: physical step-service and fabric-service bounds hold across all cells.

### Scored exact-oracle relations (`130` rows total)

- `E1` (`28` rows: `7` `ep8_sink` cells x `4` steps): live `StepResult` and
  `StepNetworkOutcome` match offline `HtsimStepSink` replay on the cell's own
  emitted `step-records.jsonl` to `0` ps, and provider service `C_k` matches the
  frozen roofline values `[99,147,702, 99,182,811, 99,217,920, 99,253,028]` ps.
- `E2` (`24` rows: `6` calibrated `ep8_sink` cells x `4` steps): live
  `ep8_sink` step-latency delta vs `ideal` equals
  `1000 * (enclosed_calc_ns[cell][k] - enclosed_calc_ns["ideal"][k])` to `0` ps.
- `E3` (`12` rows: `6` calibrated `ep8_sink` cells x `2` request-level metrics
  `TTFT_delta` and `TPOT_delta` across all `4` requests): `HtsimRequestMetricReducer`
  `TTFT(cell) - TTFT(ideal)` and `TPOT(cell) - TPOT(ideal)` equal the frozen
  step-delta reductions to `0` ps.
- `E4` (`56` rows: `7` cells x `4` steps x `2` single-rank topologies
  `single_rank_sink` and `single_rank_nosink`): every live single-rank step
  latency equals the frozen authoritative single-rank duration (`C_k` on `ideal`,
  `1000 * enclosed_calc_ns[cell][k]` on all `6` calibrated cells), establishing
  `0` ps agreement between `HtsimStepSink` collective-free fallback and
  `step_sink=None`.
- `E5` (`10` rows: `5` single-rank metric-agreement checks across `ideal`,
  `graph122`, `graph123`, `graph440`, `eager567` x `2` metrics `TTFT` and `TPOT`):
  `single_rank_sink` and `single_rank_nosink` produce identical per-request TTFT
  and TPOT equal to the frozen single-rank exact values.

### Scored behavioral relations (`8` instances across `2` families)

- `B1` (`8` instances: `2` launch classes `turing-cuda-graph` `122 -> 123` and
  `turing-eager-host` `41 -> 42` x `4` live `ep8_sink` steps): on the masked
  side (`122` / `41`), `exposed_host_ps == 0` and
  `represented_bound == "memory"`; one launch higher (`123` / `42`),
  `exposed_host_ps > 0` and `represented_bound == "host-initiation"`, and both
  live TTFT and live TPOT strictly increase across the 1-launch crossover.

### Live refusal controls (`5` prospective fail-closed checks, unscored)

- `RF1`: nonideal worker (`graph440`) paired with `ideal` `HtsimStepSink` raises
  `RuntimeError`.
- `RF2`: nonideal worker (`graph440`) paired with `graph123` `HtsimStepSink`
  raises `RuntimeError`.
- `RF3`: calibrated host model (`graph440`) paired with `GPU_ENVELOPES["b100"]`
  raises `ValueError`.
- `RF4`: nonideal worker (`graph440`) paired with a plain callable sink lacking
  `host_model` raises `RuntimeError`.
- `RF5`: nonideal worker (`graph440`) paired with a custom host-aware sink that
  returns `None` without `noncollective_step_latency_ps` raises `RuntimeError`
  on live step settlement.
