# Live target engine-scale qualification result (v2)

The live five-scale native disaggregated-session campaign **PASSES** across
every separate evidence class, retaining all `56` live `vLLM` `0.27.1` engines
(`16` prefill and `40` decode) and `448` distinct simulated workers
simultaneously in one process on `p16-d40` and closing CORE-52. Across the five
isolated scale processes (`p1-d1`, `p2-d5`, `p4-d10`, `p8-d20`, `p16-d40`,
`2,004` completed native requests total), all `20/20` prospectively scored
behavioral instances hold across two families, all `24/24` exact-oracle rows
hold in their separate classes (`4` CORE-58 baseline comparison SHA-256 digests
plus `20` 80-request serial cells), all `10/10` semantic corruption controls
discriminate their target guards, and all `258,421/258,421` unscored fatal
guards hold (`0` failures).

On the `p16-d40` target (`56` engines, `448` workers), constructing all `56`
engines takes `14.744` seconds (`0 ps` virtual clock advance) at
`1,006,200 KiB` (`0.96 GiB`) constructed resident memory, and completing all
`400` requests (`320` serial plus an `80`-request simultaneous burst across
`1,776` unique scheduled executor steps) finishes in `4,587.218` process wall
seconds (`0.088231` host requests/s) with `1,560,048 KiB` (`1.49 GiB`) maximum
sampled resident memory, less than `9.3` percent of the frozen `16 GiB`
(`16,777,216 KiB`) per-process stop threshold.

## Provenance and chronology

All seven tracked files of the retained `VOID` first campaign
([pd_session_target_scale_v1](../pd_session_target_scale_v1/RESULTS.md)) remain
byte-identical alongside `pd_session_v1`, `pd_session_identity_v1`, and
`disaggregated_target_topology_v1`.

The v2 expectations-only freeze landed in
`24b0c03815fff2025e28484a05656243b01fc0b8` (`freeze_sha256`
`a302a50b0b40fd760fab229f6d58314fbb6a3f89bff89cfd003d23c93b7e80dd`) before the
v2 harness and before any v2 execution, locking `simllm/traffic/execution_goal.py`
with the qualified `33x` dependency-verifier index
([dependency_index_v1](../dependency_index_v1/RESULTS.md)) and freezing a
`9,000`-second per-scale wall-time limit alongside the unchanged `16,777,216 KiB`
resident-memory stop and `2,004`-request five-scale protocol.

The initial v2 harness landed in `3162fd4961473da4bd59d88405666a1e04e65f95`. An
initial execution (`run1` under `$SIMLLM_PD_TARGET_V2_OUTPUT/run1`, raw summary
SHA-256 `7c79825320090371322dd2e8765a5e6347724fc678beccc31c2dc38af1ee4bc5`)
completed all five native scale processes cleanly in `4,851.4` to `5,168.6`
seconds (`<= 1,541,424 KiB` sampled RSS) and then tripped the post-run
`p1-d1:memory-high-water` guard (`VOID`). Inspection showed that `native.py`
read current `VmRSS` from procfs `self/status` (`get_mm_counter_sum`, summing
all 32 per-CPU `rss_stat` batch counters on Linux 6.12) while reading
`peak_rss` from `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss`
(`get_mm_hiwater_rss`, which uses `percpu_counter_read_positive` and lagged
un-flushed per-CPU batch pages by `3,760` to `5,096 KiB`). `run1` is retained
immutable in external run storage and never rescored.

Commit `5d5c29be` updated `native.py` to read both `(VmRSS, VmHWM)` from one
coherent procfs `self/status` snapshot without modifying `expectations.md`,
`expectations.json`, `checks.py`, `run_study.py`, or any `simllm/*` module, and
merge commit `e8062e9fed7ed0a25e2cdafb814b81b715fb05bb` integrated `main`
(`bbc59213`). The scored campaign (`run2` under
`$SIMLLM_PD_TARGET_V2_OUTPUT/run2`) executed fresh across all five isolated
scale processes at `source_commit` `e8062e9fed7ed0a25e2cdafb814b81b715fb05bb`
on Python `3.10.18` and `vLLM` `0.27.1`. The raw summary JSON has SHA-256
`53cea9be79c9b57495f5080f2a0ca9530faa8bd3d10bf0d76b90ca8f70cb894a`; the tracked
portable summary is [results.json](results.json).

## Separate evidence classes

- **Fatal unscored guards:** `258,421/258,421` passed (`unscored_guards_all_passed:
  true`, `0` findings), covering all 28 required protocol, manifest, baseline,
  construction, serial, burst, retention and accounting stages; weak-reference-only
  construction observation with all observed objects alive; distinctness of all
  `56` engines and `448` simulated workers via live `collective_rpc` on
  `p16-d40`; exact `1+1` (`15,772` bytes) and `16+40` (`2,639,042` bytes)
  manifest-only off-path byte and SHA-256 preservation; role- and ordinal-derived
  global rank/GPU/NIC manifest projection; exact round-robin routing across
  every prefill and decode engine in every serial and burst cell; unique
  `(engine_id, step_index)` partition with `0` unscheduled burst steps; `0 ps`
  virtual-clock conservation residual; and `10/10` semantic corruption controls
  (`missing-engine`, `duplicate-worker`, `wrong-global-rank`,
  `foreign-scheduled-request`, `duplicate-step-identity`,
  `shift-step-completion`, `drop-clock-advance`, `drop-terminal-request`,
  `alter-baseline-member`, `missing-stage`).
- **Exact-oracle rows (reported by class, never summed with behavioral counts):**
  - `4/4` CORE-58 baseline control comparison SHA-256 digests on `p1-d1`
    (`9ca1add5...`, `e653b93e...`, `fb7f30d8...`, `542e7085...`);
  - `20/20` 80-request serial-cell regression oracles (`5` scales x `4` cells =
    `1,600` serial requests reproducing the accepted TTFT, TPOT, prefill
    service, first-decode service and KV byte counts).
- **Prospectively scored behavioral relations:** `20/20` held across `2`
  families (`behavioral_score: {"families": 2, "instances": 20}`):
  - `10/10` `handoff-response` (`5` scales x `{8, 16}` prompt tokens: adding
    `100,000,000 ps` to declared handoff adds exactly `100,000,000 ps` to every
    matched request's TTFT and JCT and `8,000,000,000 ps` to every 80-request
    serial cell makespan, with unchanged TPOT and pool services);
  - `10/10` `prompt-response` (`5` scales x `{100, 200} us` handoffs: raising
    prompt length from `8` to `16` tokens strictly increases prefill service,
    TTFT and JCT across all `80` matched requests per cell).

## Measured host retention, construction, throughput and marginal scaling

| Scale | Engines (`P+D`) | Workers | Construction wall | Marginal construct / added engine | Constructed `VmRSS` | Post-request `VmRSS` (`VmHWM`) | Max sampled `VmRSS` | Marginal post-request `VmRSS` / added engine | Request wall (process wall) | Host RPS | Marginal host RPS / added engine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p1-d1` | `2` (`1+1`) | `16` | `8.488 s` | baseline | `996,824 KiB` | `1,518,884 KiB` (`1,522,200 KiB`) | `1,522,216 KiB` | baseline | `4,235.631 s` (`4,303.379 s`) | `0.094437` | baseline |
| `p2-d5` | `7` (`2+5`) | `56` | `9.343 s` | `+170.90 ms` | `999,868 KiB` | `1,514,236 KiB` (`1,518,432 KiB`) | `1,516,940 KiB` | `-929.6 KiB` | `4,236.323 s` (`4,257.998 s`) | `0.094422` | `-0.000003` |
| `p4-d10` | `14` (`4+10`) | `112` | `10.185 s` | `+120.25 ms` | `1,001,608 KiB` | `1,522,332 KiB` (`1,525,308 KiB`) | `1,525,840 KiB` | `+1,156.6 KiB` | `4,280.577 s` (`4,306.386 s`) | `0.093445` | `-0.000139` |
| `p8-d20` | `28` (`8+20`) | `224` | `11.684 s` | `+107.11 ms` | `1,000,176 KiB` | `1,530,436 KiB` (`1,533,104 KiB`) | `1,533,536 KiB` | `+578.9 KiB` | `4,383.348 s` (`4,417.895 s`) | `0.091254` | `-0.000156` |
| `p16-d40` | `56` (`16+40`) | `448` | `14.744 s` | `+109.27 ms` | `1,006,200 KiB` | `1,559,992 KiB` (`1,559,992 KiB`) | `1,560,048 KiB` | `+1,055.6 KiB` | `4,533.538 s` (`4,587.218 s`) | `0.088231` | `-0.000108` |

Across the full `2 -> 56` engine span (`+54` added engines, `+432` added
simulated workers), net marginal construction cost is `+115.84 ms` per added
engine above the `~8.26 s` one-time Python/vLLM import and first-pair startup,
net constructed resident memory grows by `+9,376 KiB` (`+173.6 KiB` per added
engine), and net post-request resident memory grows by `+41,108 KiB`
(`+761.3 KiB` per added engine).

## Virtual-time conservation and burst behavior

| Scale | Unique scheduled steps | Unique step service (`ps`) | Serial handoff (`ps`) | Burst wall-idle (`ps`) | Final virtual clock (`ps`) | Burst virtual makespan (`ps`) | Burst virtual RPS | Burst virtual decode TPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `p1-d1` | `1,670` | `142,841,904,000` | `48,600,000,000` | `0` | `191,441,904,000` | `7,722,240,000` | `10,359.688` | `41,438.754` |
| `p2-d5` | `1,660` | `141,926,664,000` | `48,000,000,000` | `0` | `189,926,664,000` | `8,475,144,000` | `9,439.368` | `37,757.471` |
| `p4-d10` | `1,673` | `142,905,048,000` | `48,000,000,000` | `0` | `190,905,048,000` | `9,453,528,000` | `8,462.449` | `33,849.797` |
| `p8-d20` | `1,712` | `145,840,032,000` | `48,000,000,000` | `0` | `193,840,032,000` | `12,388,512,000` | `6,457.596` | `25,830.382` |
| `p16-d40` | `1,776` | `150,716,736,000` | `48,000,000,000` | `0` | `198,716,736,000` | `17,265,216,000` | `4,633.594` | `18,534.376` |

At every scale, `unique_service_ps + serial_handoff_ps + burst_wall_idle_ps ==
final_clock_ps` holds to `0 ps` (`p1-d1` includes `+600,000,000 ps` of handoff
and `+20` steps from its `4` CORE-58 baseline control requests). During the
`80`-request simultaneous burst (`max_num_seqs = 8`), spreading `80` requests
over larger engine pools reduces per-engine batch size (`5` prefill requests/step
and `2` decode requests/step on `p16-d40`, producing `176` burst steps vs `50`
burst steps on `p1-d1` and `40` on `p2-d5`), which increases serialized burst
makespan and total step count under the disclosed
`engine_timing="serialized"` compatibility clock.

## Scope and registry closure

This campaign closes CORE-52: the live `16`-prefill plus `40`-decode
disaggregated session retains all `56` native frontend engines and `448`
simulated workers simultaneously, routes through every declared instance, and
conserves virtual time and off-path compatibility to `0 ps` and `0` bytes. As
frozen, it does not establish parallel multi-engine GPU throughput or hardware
calibration: single-sequence independent engine completion is closed under
CORE-68, multi-sequence and shared-resource independent engine extensions
remain CORE-70, and kernel-cycle lookup-record pricing under the CORE-51
umbrella remains CORE-53.

## Reproduction

```bash
python -m examples.pd_session_target_scale_v2.run_study \
  --native-python "$SIMLLM_VLLM_PYTHON" \
  --vllm-source "$SIMLLM_VLLM_PACKAGE_ROOT" \
  --hf-hub-cache "$HF_HOME/hub" \
  --output-root "$SIMLLM_PD_TARGET_V2_OUTPUT/run" \
  --portable-summary "$SIMLLM_PD_TARGET_V2_OUTPUT/portable_results.json" \
  --max-parallel-scales 5
```
