# Explicit early and background GOAL completion boundaries and asynchronous destination-local control results

`CORE-29` and `CORE-30` are complete (`calibration_claim: false`). Checked GOAL
projection (`project_execution_graph_goal` and `verify_execution_goal_projection`),
live `HtsimCosimBackend` (`htsim_rnic --flow-session`), `HtsimStepSink`
(`consume_graph`), `SessionStepEvidence`, `PeerStepEvidence`, and
`PacketStepBreakdown` now represent exact early logical framework completion
prefixes separately from trailing background physical drain while preserving
omitted and full-terminal baselines byte for byte and rejecting partial
collectives or mixed foreground-background stages fail closed (`CORE-29`). In
`CoarseDeviceRuntime`, `ControlWork(..., mode=ControlMode.ASYNCHRONOUS)` now
gates each destination rank's semantic send on its exact participant-local
readiness frontier `max(control_visit.completed_at_ps, readiness[destination])`
while keeping source logical completion at `control_visit.completed_at_ps`,
conserving the selected causal witness and timestamp through `RuntimeReport`,
bookkeeping projection, and `CompletionReducer` (`CORE-30`).

The study verdict is `PASS` in `1.037 s` wall time against untouched pure
pre-registration commit `940f1ce9567b01cda3f30d631af17ac2bc8b9115`. The four
evidence classes are reported in strictly separate denominators:

- Fatal guards: `6/6` passed (`G1` through `G6`, unscored).
- Exact closed-form oracles: `5/5` passed (`E1` through `E5`, `0 ps` residual, unscored).
- Prospective behavioral instances: `12/12` passed across `4/4` genuine-risk families (`B1` through `B4`).
- Refusal and corruption controls: `8/8` passed (`R1` through `R8`, unscored).

## Pre-registration lineage and run chronology

1. Initial pure expectations-only freeze commit
   `3810d90fdaf00e42d37f9a01814cfd431d3cda81` committed
   `examples/early_completion_and_async_control_v1/{.gitattributes,expectations.json,expectations.md}`
   on source base `d41633802f5b8ad1462b546ceb2390a9176fca47` before any
   implementation or execution.
2. Pre-implementation, pre-run pure expectations-only amendment
   `940f1ce9567b01cda3f30d631af17ac2bc8b9115` updated only
   `expectations.json` (`f66f4b20a03622d76061881445d744c33011be2b9cc4f31841bf440afc787180`)
   and `expectations.md` (`f6c2122ea59a5e290dcd23a1d3070fd2584894eb6e2de345a5634e254545385a`)
   to include `ComputeWork`'s `+200 ps` `completion_delivery_ps` term in `E3`,
   `E4`, and `E5` before any implementation or study run.
3. Initial implementation and study runner landed at `2e25a4b5`. An initial
   runner invocation failed at Python import before creating `run1`
   (`TIER_A_DMA_OBSERVATION_SCHEMA` module path), fixed in `0f189851`.
4. Pre-scoring aborts `run1` through `run6` in `$SIMLLM_DATA_ROOT/core29_30-runs`
   wrote no `results.json` or `summary.json` and exposed one genuine
   early-completion conservation bug plus five runner fixture omissions:
   - `run1` aborted in `HtsimCosimBackend.execute_step` (`e2_cosim`) because
     `StepLocalityOutcome` summed all projected artifacts instead of the
     foreground `resolved_completion_artifact_count` prefix, causing
     `attribute_step_detail` to reject the foreground makespan. Commit
     `497c6cf9` sliced `StepLocalityOutcome` in `HtsimCosimBackend` and
     `HtsimStepSink` and threaded `completion_artifact_count` into
     `PeerStepEvidence`.
   - `run2` through `run6` aborted in study fixture wiring before scoring:
     omitted `context_length` on `ScheduledRequest` (`bde6eb62`), omitted
     `channel_hint` on `CollectiveWork` (`fcdb0d45`), `flow_session` combined
     with `emit_packet_breakdown=True` in `B2.3` (`a497e6e9`),
     `RuntimeCriticalSegment.__post_init__` firing before `CompletionReducer`
     in `R7` (`8a2a2cb5`), and `rt_r8.wqe_records` attribute typo in `R8`
     (`8a2096dc`).
5. First scored run `run7` (`8a2096dc`) completed in `1.206 s` with `5/5` exact
   oracles passing at `0 ps` residual, `11/12` behavioral instances passing,
   `6/8` refusal controls passing, and verdict `VOID` (`5/6` fatal guards):
   `B4.3` omitted the symmetric destination consumer `dst8_post` so synchronous
   and asynchronous modes did not perform equal total work at quiescence, `R6`
   matched `"share no participant"` instead of `validate_execution_graph`'s
   `"no shared rank"` wording, and `R8` used an unbounded default
   `CoarseDeviceProfile` where rank `99` is valid under `divmod(99, 8)` rather
   than a 16-rank manifest-backed `CoarseDeviceProfile`.
6. Commit `e2f79dc1f2cfafce917bcbc584aec73264a7d57c` completed those three
   runner checks without touching `expectations.json`, `expectations.md`, or
   library semantics. External scored `run8`
   (`$SIMLLM_DATA_ROOT/core29_30-runs/run8/summary.json`, SHA-256
   `007f6616ae38eda4c87236b0483dcec598b4c5e90abca78cab70c28bceb2cf12`;
   `results.json`, SHA-256
   `f03d228c9da1769623ede17b1c481253a02753fc575953400da18f1a16173186`)
   achieved `PASS` (`6/6` fatal guards, `5/5` exact oracles, `12/12` behavioral
   instances, `8/8` refusal controls) in `1.037 s` using pinned `htsim_rnic`
   (`e33fcf89cfe8957cf51385d692a1c833da3ef1ba8a5acef4908a5d70fa7e4b61`,
   `third_party/htsim` commit `6efec16c54595e8905d37eb45ed9fc9fd7650be2`).

## Exact closed-form oracles (`5/5`, unscored)

| Oracle | Scope | Expected | Observed (`run8`) | Residual |
|---|---|---|---|---|
| `E1` | Omitted vs full-terminal 2-stage `(0, 4)` GOAL projection | `2` byte-identical `.goal` files, `completion_artifact_count = null` | `2` byte-identical `.goal` files, `completion_artifact_count = null` | `0 B` |
| `E2` | 4-stage `(0, 4)` early completion at `fg_ring` (`400 Gbit/s` `rnic-nn`) | `completion_artifact_count = 2` of `4`, logical `16,332,800 ps`, quiesced `25,832,000 ps`, excluded drain `9,499,200 ps` | `2` of `4`, `cosim_ttft_ps = stepsink_makespan_ps = 16,332,800 ps`, `quiesced_at_ps = 25,832,000 ps` | `0 ps` |
| `E3` | Async `ControlWork("notify", (1, 8), 4_096)` with local readiness `5,200`, `22,200`, `51,200 ps` | Source logical `5,700 ps`; dest `1` `22,200 -> 58,809 ps` (`dst_local_1`); dest `8` `51,200 -> 133,320 ps` (`dst_remote_8`) | Source `5,700 ps`; dest `1` `22,200 -> 58,809 ps`; dest `8` `51,200 -> 133,320 ps` | `0 ps` |
| `E4` | Downstream consumers `src_after` (rank `0`) and `dst8_after` (rank `8`) through `CompletionReducer` | `src_chain_ttft_ps = 15,900 ps` (`quiesced = 143,520 ps`); `dst8_chain_ttft_ps = 143,520 ps` (`control = 1,000`, `kernel = 60,400`, `nic = 82,120`, `queue = 0 ps`) | Exact match on all timestamps, segment chain, and 4 attribution components | `0 ps` |
| `E5` | Source-dominated readiness (`40,200 ps` vs `3,200 ps`) and off-path identity | Witness flips to `("src_prep", 0)` at `40,200 ps` (`40,700 -> 122,820 ps`); sync and non-local async byte-identical | Exact match (`40,700 -> 122,820 ps`) and byte-identical off-path traces | `0 ps` |

## Prospective behavioral families (`12/12` across `4/4` families)

- `B1` (`3/3` passed): Sweeping background ring payload across `{8, 32, 128, 512} KiB`
  (`B1.1`) held logical `TTFT` at exact `16,332,800 ps` while `quiesced_at_ps`
  rose strictly (`20,665,600 < 21,164,800 < 23,161,600 < 31,148,800 ps`).
  Sweeping trailing background depth across `{0, 1, 2, 3}` stages (`B1.2`) held
  logical `TTFT` at `16,332,800 ps` while `quiesced_at_ps` rose across
  `{16,332,800, 20,832,000, 23,832,000, 28,331,200} ps`. Halving fabric rate to
  `200 Gbit/s` (`B1.3`) scaled logical completion to `16,665,600 ps` in both
  `HtsimCosimBackend` and `HtsimStepSink` (`0 ps` residual) and `quiesced_at_ps`
  to `26,664,000 ps`.
- `B2` (`3/3` passed): Across a 3-step `HtsimCosimBackend` session (`1` prefill
  plus `2` decodes, `B2.1`), early completion matched a background-free control
  in `TTFT` and per-step `TPOT` to `0 ps` while `quiesced_at_ps > completed_at_ps`
  on every step. Advancing the completion cut across `fg_ring`, `bg_kv_flush`,
  and `bg_audit_r0` (`B2.2`) strictly increased logical `TTFT`
  (`16,332,800 < 20,832,000 < 25,832,000 ps`) at invariant `quiesced_at_ps = 25,832,000 ps`.
  `HtsimStepSink(emit_packet_breakdown=True)` (`B2.3`) conserved the foreground
  prefix (`operation_latency_ps = 16,332,800 ps`, `external_dependency_ps = 12,000,000 ps`,
  `service_ps = 4,332,800 ps`, `artifact_count = 2`, `graph_artifact_count = 4`).
- `B3` (`3/3` passed): Sweeping destination-8 readiness across `{0, 10, 40, 100} ns`
  (`B3.1`) kept source step latency invariant at `5,700 ps` while physical
  quiescence increased strictly (`87,820 < 93,320 < 123,320 < 183,320 ps`).
  Crossing `T_dst` across `T_src = 29,200 ps` (`B3.2`) flipped `segment(async_ctrl, 8)`'s
  causal witness from `("src_prep", 0)` at `{5,000, 20,000} ps` to
  `("dst_prep", 8)` at `{40,000, 80,000} ps`. Doubling RNIC rate across
  `{100, 200, 400} Gbit/s` (`B3.3`) halved post-readiness destination wire time
  (`327,680 -> 163,840 -> 81,920 ps`) at invariant `500 ps` source completion.
- `B4` (`3/3` passed): Staggered 4-destination fanout `(1, 8, 16, 24)` (`B4.1`)
  completed at `{0: 500, 1: 46,409, 8: 101,920, 16: 381,920, 24: 681,920} ps`,
  releasing earlier destinations without head-of-line blocking behind ranks `16`
  or `24`. `ComposedRnicSession` (`RnicAuthorityMode.STRUCTURAL`, `B4.2`) gated
  WQE eligibility at exact `50,000 ps` and conserved `CompletionReducer` `TTFT`
  at `0 ps` residual. Comparing `ASYNCHRONOUS` vs `SYNCHRONOUS` mode on
  identical source and destination consumers (`B4.3`) lowered source-chain step
  latency from `151,920 ps` to `10,500 ps` at identical `quiesced_at_ps = 151,920 ps`.

## Fatal guards (`6/6`) and refusal controls (`8/8`)

All `6/6` fatal guards (`G1` lineage/hash integrity, `G2` baseline digest and
off-path identity, `G3` pinned `htsim_rnic` and `ComposedRnicSession` structural
identity, `G4` `21` verified GOAL projections with `0` edge errors, `G5` `35`
verified runtime/bookkeeping/reducer conservation checks with `0` failures, and
`G6` transactional refusal invariance) and all `8/8` fail-closed refusal
controls (`R1` mixed-root stage, `R2` partial-participant collective cut, `R3`
mid-foreground independent background leak, `R4` tampered
`completion_artifact_count`, `R5` invented cross-artifact serialization, `R6`
disjoint participant-local edge, `R7` tampered destination `RuntimeCriticalSegment`
witness, and `R8` unmapped manifest destination rank rollback) passed.
