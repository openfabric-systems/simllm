# `ESTIMATE-LOOP` multi-pool session, priority extensions, cache identity, and wall-timed admission result (`DEPLOY-14`, `DEPLOY-15`, `DEPLOY-16`, `DEPLOY-17`)

## Outcome

What ran: `examples/surrogate_loop_extensions_v1`, the pre-registered
`DEPLOY-14`, `DEPLOY-15`, `DEPLOY-16`, and `DEPLOY-17` qualification study on top
of baseline commit `85b3af6e8b04a8b10b0345009b61ae3c2de7a23d`
(`calibration_claim: false`). Initial expectations were frozen in
expectations-only commit `695f5af112d285422b2328912dabff1ccb9cdaf4` and amended
before any implementation commit or study run in expectations-only commit
`0903429b29b5db8099fd9ac63b702b075c12e880` (`expectations.json` LF SHA-256
`1eba49bbbc481e93be7cb225b533d494183fce7f7f6abd190e7c820e503a8edd`,
`expectations.md` LF SHA-256
`ba64b9a6253bec5ed9d4d4aba6346c06a8f466829a831995946dcd7ba57aacfd`).
Implementation landed in `5e57c36b` and the study harness finalized at
`fac08799626f3a98a74d48aac7bfccc2fa8788a4`.

What came out: scored `run2` completed with `status: "PASS"` and `findings: []`
(tracked [results.json](results.json) SHA-256
`3ef6e7ad9cc4159888e8b03b543da8c540b4fa3e83d941f64cbbed0373c4dab7`) and
reproduced identically under `--check`:

- `4` of `4` fatal baseline and off-path guards held (`8` of `8` baseline file
  digests, `60` of `60` published `surrogate_conformance_v1` `F1`, `F2`, `F3`,
  and `F5` artifact digests, C-vs-Python steady-loop parity, `11`-field default
  `causal_tuple`, native `FCFS` and `PRIORITY` victim/order preservation, and
  `0` subprocess spawns).
- `8` of `8` closed-form exact-oracle rows (`E1` through `E8`) matched verbatim
  as pre-registered with `0 ps`, `0 B`, and `0` token residual (`0` findings).
- `4` of `4` prospective behavioral relation families (`10` of `10`
  parameterized instances across `B1` through `B4`) passed.
- `12` of `12` fail-closed pre-artifact rejection controls (`R1` through `R12`)
  refused invalid configurations and violated conformance boundaries.

What it changes for the project: `DEPLOY-14`, `DEPLOY-15`, `DEPLOY-16`, and
`DEPLOY-17` close.

1. **`DEPLOY-14` (`SurrogatePdSession`, `SurrogatePdSessionConfig`):**
   Composes `P >= 1` prefill and `D >= 1` decode surrogate engines beneath
   `simllm.core.pd_session` (`ServingPoolRole`, `KvHandoffGeometry`,
   `KvHandoffPolicy`, `DeclaredKvHandoffPolicy`, `KvHandoffEvent`, and
   `DisaggregatedRequestTimeline`) with `RequestAdmissionGate`
   (`AdmissionMode.ARRIVAL_GATED`) as sole external-arrival authority and
   `handoff.completed_at_ps` as sole decode-eligibility authority.
2. **`DEPLOY-15` (`SurrogatePriorityExtension`, `SurrogatePriorityExtensionKind`):**
   Adds opt-in `shortest-remaining-prompt`, `aging-priority`
   (`aging_quantum_ps`), and `earliest-deadline-first`
   (`default_relative_deadline_ps`, `SurrogateRequest.deadline_ps`) behind the
   scheduler policy seam, running mandatory arrival readiness and capacity
   checks (`max_num_seqs`, `_waiting_new_tokens`, `can_allocate`) before any
   extension reorders waiting candidates.
3. **`DEPLOY-16` (`SurrogateCacheIdentityConfig`,
   `compare_kv_lifecycle_under_block_bijection`):**
   Records `cache_salt`, `python_version`, `pickle_protocol`, and
   `hash_implementation` (`cpython-pickle-sha256` and `canonical-le64-sha256`) in
   `SurrogateLoopConfig.causal_tuple`, isolates prefix hashes across distinct
   tenant salts, and proves cross-protocol / cross-implementation lifecycle
   equivalence under one global 1-to-1 block-ID bijection.
4. **`DEPLOY-17` (`SurrogateWallTimedAdmissionConfig`,
   `verify_wall_timed_conformance`):**
   Supports monotonic nanosecond wall-timed concurrent request admission
   strictly isolated from `VirtualClock`, `StepRecord.virtual_time_ps`,
   `StepResult`, and `TTFT`/`TPOT`, enforcing the adjacent-step boundary rule
   (`|observed_step - nominal_step| <= 1`) and declared aggregate batch-size
   band.

What it does not change: no hardware timing parameter is calibrated
(`calibration_claim: false`). Every default single-engine `ESTIMATE-LOOP` run
keeps its `11`-field `causal_tuple`, C-API `_loop_accel` execution path, and all
published `surrogate_conformance_v1`, `surrogate_loop_precision_v1`, and
`surrogate_f6_kv_accounting_v1` artifacts byte for byte.

## Closed-form exact oracles (`E1` through `E8`: `8/8`)

| Row | Task and configuration | Frozen expectation | Observed (`run2`) | Verdict |
|---|---|---|---|---|
| `E1` | `DEPLOY-14` `1P1D` across `off` (`0 ps`), `declared-constant` (`500 us`), and `packet` (`250 us` sub + `1,000 us` svc) | `TTFT` `{3.0, 3.5, 4.25} ms`, `TPOT = 1.0 ms`, `kv_bytes = 786,432 B`, `0 ps` decomposition residual | Exact match on all `3` arms (`0 ps` and `0 B` residual) | `PASS` |
| `E2` | `DEPLOY-14` `4`-request burst makespan and decode wait across `1P1D`, `1P2D`, `2P2D` | Makespans `{14.5, 11.5, 8.5} ms`; sum decode wait `{6.0, 0.0, 2.0} ms` | Makespans `{14.5, 11.5, 8.5} ms`; sum decode wait `{6.0, 0.0, 2.0} ms` | `PASS` |
| `E3` | `DEPLOY-15` `shortest-remaining-prompt` order and `FULL_ISL` capacity-first gate | `FCFS` `[r_long, r_mid, r_short]` (`3.0 ms`) vs `SRP` `[r_short, r_mid, r_long]` (`1.0 ms`); capacity gate `{r_anchor: 2.0, r_fit: 2.0, r_over: 3.0} ms` | Exact match on all completion orders and timestamps | `PASS` |
| `E4` | `DEPLOY-15` `aging-priority` (`1.0 ms` quantum) vs native `PRIORITY` | Native `{r_fresh: 4.0, r_starved: 5.0} ms`; aging `{r_starved: 4.0, r_fresh: 5.0} ms` | Exact crossover match (`0 ps` residual) | `PASS` |
| `E5` | `DEPLOY-16` tenant `cache_salt` isolation on `3` `32`-token shared prompts | Cached tokens `[0, 16, 16]` (`2` binds) same salt, `[0, 0, 0]` (`0` binds) distinct salts, `[0, 0, 16]` (`1` bind) mixed | Exact match on all cached/new token counts and `BIND_PREFIX` counts | `PASS` |
| `E6` | `DEPLOY-16` interpreter pinning and 1-to-1 block bijection (`proto 4`, `proto 5`, `canonical-le64`) | `15`-field `causal_tuple`, `3` distinct tuples, `4` mapped usable blocks, `0` record diffs, bijection `true` | `15` fields, `3` distinct tuples, `4` mapped blocks, `0` diffs, bijection `true` | `PASS` |
| `E7` | `DEPLOY-17` intra-step wall jitter (`+350`..`+999 ns`) and `+50 ms` wall-origin shift | `0` step shift and `0 ps` residual in `virtual_time_ps`, `TTFT`, and `TPOT` | `0` step shift and `0 ps` residual across all virtual timestamps | `PASS` |
| `E8` | `DEPLOY-17` `+1` adjacent-step boundary shift on `r2` | `conforms = true`, `max_abs_step_shift = 1`, `r2` delta `+1`, `band_holds = true`, `0 ps` step conservation residual | Exact match (`conforms = true`, `r2` delta `+1`, `0 ps` residual) | `PASS` |

## Prospective behavioral relations (`B1` through `B4`: `4/4` families, `10/10` instances)

| Family | Swept axis and prediction | Observed (`run2`) | Verdict |
|---|---|---|---|
| `B1` (`3` instances) | `1P1D > 1P2D > 1P4D` makespan on `8`-request decode-bound burst; `2P2D < 1P2D` mean `TTFT` on prefill-heavy burst; handoff `{0, 0.5, 2.0} ms` monotone `TTFT` with invariant `TPOT` | Decode makespans `49.5 > 25.5 > 14.5 ms`; prefill mean `TTFT` `8.5 < 14.5 ms`; handoff `TTFT` monotone with `1.0 ms` invariant `TPOT` | `3/3` `PASS` |
| `B2` (`3` instances) | `SRP < FCFS` bimodal mean completion; aging quantum `{0.5, 2.0, 10.0} ms` monotone starved-request wait; `EDF > FCFS` deadline attainment | `SRP < FCFS` mean completion; starved wait `2.0 < 8.0 < 12.0 ms`; `EDF` `4/4` > `FCFS` `2/4` attained | `3/3` `PASS` |
| `B3` (`2` instances) | Tenant salt count `K in {1, 2, 4}` strictly reduces cached tokens and increases capacity evictions (`num_kv_blocks = 4`) | Cached tokens `176 > 160 > 0`; evictions `21` (`K=4`) > `10` (`K=1`, with `11` at `K=2`) | `2/2` `PASS` |
| `B4` (`2` instances) | Wall-timed arrival spacing `{500, 1,000, 2,000} ns` strictly reduces mean batch size; conformance accepts `+1` shift and rejects `+2` shift or out-of-band batch | Mean batch `2.6667 > 1.7778 > 1.0000`; adjacent `+1` shift accepted while `+2` shift and `(3.9, 4.0)` band violation rejected | `2/2` `PASS` |

## Run chronology

Two runs occurred after implementation commit `5e57c36b`:

1. **`run1` (harness fixture capacity alignment before `fac08799`):** On `run1`,
   `reqs_w` configured `max_num_seqs = 2` while `r0` and `r1` occupied both
   sequence slots across Steps `0` and `1`, so `r2` first scheduled at Step `2`
   in both the virtual reference and the `+980 ns` early-poll wall run
   (`shifted_step_delta == 0` instead of `+1`), and `aging_stream` terminated
   after three high-priority arrivals (`6.0 ms`) so both `2.0 ms` and `10.0 ms`
   aging quanta drained `low` at `8.0 ms`. Harness commit `fac08799` raised
   `reqs_w` to `max_num_seqs = 4` (with `r0` `max_output_tokens = 4` keeping the
   step loop active across Steps `0..3`) and extended `aging_stream` with
   `hi4` (`8.0 ms`) and `hi5` (`10.0 ms`) without touching any library code or
   `expectations.{json,md}`.
2. **`run2` and `run2-check` (`fac08799`):** Passed `4/4` fatal guards, `8/8`
   exact-oracle rows verbatim as registered, `4/4` (`10/10`) behavioral
   instances, and `12/12` rejection controls, and reproduced identically under
   `--check`.

## Evidence accounting

Counts from separate evidence classes are reported separately and never summed:

- Fatal guards: `4 / 4`
- Closed-form exact-oracle rows: `8 / 8`
- Prospective behavioral relation families: `4 / 4` (`10 / 10` instances)
- Fail-closed pre-artifact rejection controls: `12 / 12`

## Reproduction

```bash
source .env.local.sh
PYTHONPATH=. python examples/surrogate_loop_extensions_v1/run_study.py --output-root "$SIMLLM_DATA_ROOT/surrogate_loop_extensions_v1"
PYTHONPATH=. python examples/surrogate_loop_extensions_v1/run_study.py --output-root "$SIMLLM_DATA_ROOT/surrogate_loop_extensions_v1_check" --check
```
