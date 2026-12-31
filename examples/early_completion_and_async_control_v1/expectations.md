# Explicit early/background GOAL completion boundaries and asynchronous destination-local control expectations

This expectations-only contract precedes implementation and execution of
`CORE-29` and `CORE-30` (`examples/early_completion_and_async_control_v1`). Its
source base is `d41633802f5b8ad1462b546ceb2390a9176fca47`, and
`calibration_claim` is `false`.

## Physical model and preservation boundary

1. **`CORE-29` (explicit early and background graph completion boundaries
   separately from full backend quiescence):**
   - Given a validated `ExecutionGraph` and its canonical causal-level partition
     `artifacts[0 .. K - 1]`, let `foreground_covered` be the closure of
     `{(op_id, rank) : op_id in completion_operation_ids, rank in participants(op_id)}`
     under all `(operation_id, rank)` dependency ancestors.
   - When `completion_operation_ids` is empty or `foreground_covered` equals all
     graph fragments (full terminal quiescence), `ExecutionGoalProjection` keeps
     `completion_artifact_count = None`
     (`resolved_completion_artifact_count == K`, `has_early_completion == False`),
     preserving every omitted and full-terminal artifact, digest, and timestamp
     byte for byte.
   - When `foreground_covered` is a strict subset of all graph fragments, an
     ordered GOAL artifact representation is exact **if and only if** (a) every
     operation having at least one fragment in `foreground_covered` has **all**
     of its canonical participant fragments in `foreground_covered` (no
     partial-participant collective across the boundary), and (b) letting
     `M = max(stage(op_id) for op_id in foreground_ops) + 1`, the prefix
     `artifacts[0 .. M - 1]` contains `foreground_ops` and nothing else, while
     `artifacts[M .. K - 1]` contains the dependent trailing physical drain
     operations (`background_operation_ids`). Any boundary violating (a) or (b)
     (such as an independent background operation in stage `< M` whose artifact
     quiescence would widen logical framework completion, or an invented
     cross-artifact serialization) is rejected fail-closed before writing any
     artifact.
   - On live `HtsimCosimBackend` (`htsim_rnic --flow-session`) and
     `HtsimStepSink`, `artifacts[0 .. M - 1]` determine logical framework
     completion (`StepResult.completed_at_ps`, `step_latency_ps`, `TTFT`, and
     `TPOT`) while `artifacts[M .. K - 1]` execute and drain to physical backend
     quiescence (`ExecutionResult.quiesced_at_ps >= completed_at_ps`).
2. **`CORE-30` (participant-local readiness on asynchronous `ControlWork`
   destination ranks in `CoarseDeviceRuntime`):**
   - For `ControlWork(..., mode=ControlMode.ASYNCHRONOUS)` on source
     `rank = operation.rank` with `destination_ranks`:
     - Source `control_visit` on `node-{n}:gpu-{g}:control` is gated on
       `readiness[rank]` and determines the operation's logical framework
       completion (`completed_at_ps == control_visit.completed_at_ps`) and
       `participant_completed_at_ps[rank]`.
     - Each destination `d != rank` schedules its semantic send with
       `submitted_at_ps = control_visit.completed_at_ps` and
       `eligible_at_ps = max(control_visit.completed_at_ps, readiness[d])`,
       selecting its `RuntimeCriticalSegment` causal witness from
       `max((control_visit.completed_at_ps, witness[rank]), (readiness[d], witness[d]))`
       and recording `participant_completed_at_ps[d] = transfer.completed_at_ps`
       and `physical_completed_at_ps = max_p participant_completed_at_ps[p]`.
   - Every participant segment conserves `breakdown` and `attribution` to `0 ps`
     through `RuntimeReport`, `check_completion_event_projection`,
     `check_bookkeeping_projection`, and `CompletionReducer`. Synchronous
     `ControlWork` and asynchronous `ControlWork` without destination-local
     edges remain byte- and timing-identical.

## Evidence classes

Fatal guards (`6`), exact closed-form oracles (`5`), prospective behavioral
instances (`12` across `4` families), and refusal/corruption controls (`8`) are
reported in strictly separate denominators.

### Fatal guards (`G1`-`G6`)

- `G1`: Pre-registration commit is an ancestor of `HEAD`, and `expectations.json`
  and `expectations.md` match their frozen git blobs by SHA-256.
- `G2`: Tracked baseline study digests match `input_dependencies_sha256`, and
  omitted, full-terminal, synchronous-control, and non-destination-local
  asynchronous-control paths are byte- and timing-identical to their off-path
  references.
- `G3`: Live packet runs execute compiled `htsim_rnic --flow-session` at pinned
  `third_party/htsim` commit `6efec16c54595e8905d37eb45ed9fc9fd7650be2`
  (effective hardware SHA-256
  `252f6a502fe8f0ced3b8848a924a03f27a53acaa9123eea4b692ef7e71c668ae`) and
  compiled `ComposedRnicSession` (`RnicAuthorityMode.STRUCTURAL`).
- `G4`: Every projected `ExecutionGoalProjection` passes
  `verify_execution_goal_projection` with `0` lost or invented dependency edges.
- `G5`: Every `CoarseDeviceRuntime` and `HtsimCosimBackend` execution passes
  `check_completion_event_projection`, `check_bookkeeping_projection`, and
  `CompletionReducer` conservation at `0 ps` residual.
- `G6`: Every refused projection or runtime execution leaves runtime state, WQE
  authorities, and `RequestBookkeeper` snapshots unmutated.

### Exact closed-form oracles (`E1`-`E5`)

- `E1`: Omitted (`()`) and full-terminal (`("fg_ring",)`) 2-stage projections
  over `(0, 4)` produce `2` byte-identical `.goal` artifacts with
  `completion_artifact_count = None` (`has_early_completion = False`).
- `E2`: On a 4-stage `(0, 4)` graph at `400 Gbit/s` `rnic-nn` (`12,000,000 ps`
  foreground compute -> `8,192 B` `fg_ring` `4,332,800 ps` -> `16,384 B`
  `bg_kv_flush` `4,499,200 ps` -> `5,000,000 ps` `bg_audit_r0`) with
  `completion_operation_ids = ("fg_ring",)`, `completion_artifact_count == 2`
  out of `4`, logical framework completion (`StepResult`, `cosim_ttft_ps`, and
  `stepsink_makespan_ps`) is exact `16,332,800 ps`, and physical quiescence is
  exact `25,832,000 ps` (`9,499,200 ps` excluded background drain).
- `E3`: On `CoarseDeviceProfile(launch_service_ps=1_000, control_service_ps=500, completion_delivery_ps=200)`,
  asynchronous `ControlWork("notify", (1, 8), 4_096)` on rank `0` with
  participant-local predecessors `src_prep` (`5,200 ps` on rank `0` including
  `200 ps` delivery), `dst_local_1` (`22,200 ps` on rank `1`), and
  `dst_remote_8` (`51,200 ps` on rank `8`) completes logically on rank `0` at
  `5,700 ps`, gates destination `1` NVLink transfer at `22,200 -> 58,809 ps`
  (`witness = ("dst_local_1", 1)`), and gates destination `8` RNIC WQE at
  `51,200 -> 133,320 ps` (`witness = ("dst_remote_8", 8)`,
  `physical_completed_at_ps = 133,320 ps`).
- `E4`: Downstream `src_after` (`10,000 ps` + `200 ps` delivery on rank `0`,
  `depends_on=("async_ctrl",)`) reduces to `TTFT = 15,900 ps` with
  `quiesced_at_ps = 143,520 ps`, while downstream `dst8_after` (`10,000 ps` +
  `200 ps` delivery on rank `8`, `participant_local_depends_on=("async_ctrl",)`)
  reduces along `[("dst_remote_8", 8), ("async_ctrl", 8), ("dst8_after", 8)]` to
  exact `TTFT = 143,520 ps` (`control_ps = 1,000`, `kernel_ps = 60,400`,
  `nic_ps = 82,120`, `queue_ps = 0`).
- `E5`: Reversing readiness so `src_prep` finishes at `40,200 ps` and
  `dst_remote_8` at `3,200 ps` flips `segment(async_ctrl, 8)`'s causal witness
  to `("src_prep", 0)` at `40,200 ps` (`eligible = 40,700`,
  `completed = 122,820 ps`), while synchronous and non-destination-local
  asynchronous baselines remain byte-identical.

### Prospective behavioral families (`12` instances)

- `B1` (`3` instances): Sweeping background payload `{8, 32, 128, 512} KiB`
  (`B1.1`) and background depth `{0, 1, 2, 3}` stages (`B1.2`) leaves early
  logical completion invariant (`0 ps` drift) while strictly increasing
  `quiesced_at_ps`; halving link rate `400 -> 200 Gbit/s` (`B1.3`) scales both
  foreground completion and background drain with `0 ps` `HtsimCosimBackend` vs
  `HtsimStepSink` residual.
- `B2` (`3` instances): Over a 3-step `HtsimCosimBackend` session (`1` prefill +
  `2` decodes), early completion matches a background-free control's `TTFT` and
  `TPOT` to `0 ps` while `quiesced_at_ps > completed_at_ps` (`B2.1`); moving
  `completion_operation_ids` across cut stages `{1, 2, 3}` strictly increases
  logical `TTFT` and `TPOT` at invariant `quiesced_at_ps` (`B2.2`); and
  `HtsimStepSink(emit_packet_breakdown=True)` conserves 5-segment breakdown on
  early completion (`B2.3`).
- `B3` (`3` instances): Sweeping destination-local readiness `{0, 10, 40, 100} ns`
  leaves source logical completion invariant while monotonically increasing
  destination and physical completion above the `5.5 ns` crossover (`B3.1`);
  sweeping `T_dst` across `T_src = 30 ns` flips `segment(async_ctrl, 8)`'s
  witness cleanly from source to destination (`B3.2`); and doubling RNIC rate
  `{100, 200, 400} Gbit/s` halves post-readiness destination wire time at
  invariant source logical completion (`B3.3`).
- `B4` (`3` instances): 4-destination staggered fanout `(1, 8, 16, 24)` gates
  each destination independently without head-of-line blocking earlier
  destinations behind later ones (`B4.1`); `ComposedRnicSession`
  (`RnicAuthorityMode.STRUCTURAL`) projects `v3` structural WQE bookkeeping and
  `CompletionReducer` metrics at `0 ps` residual (`B4.2`); and asynchronous mode
  strictly lowers source-chain `StepResult` latency below synchronous mode at
  identical physical `quiesced_at_ps` (`B4.3`).

### Refusal and corruption controls (`R1`-`R8`)

All eight controls (`R1`-`R8` in `expectations.json`) fail closed without
writing partial `.goal` files or mutating runtime/ledger state.
