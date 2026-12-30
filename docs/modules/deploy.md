# simllm.deploy

The deployment planner is SimLLM's lowest and fastest fidelity rung. It turns
a content-addressed model, declared role pools, device and fabric capacities,
a workload point, service-level targets and physical budgets into stamped
capacity estimates and a deterministic operating frontier without starting a
backend, allocating a GPU or importing a serving framework.

## Interface

- `DeploymentCandidate` is the immutable
  `simllm-deployment-candidate-v1` declaration. The top-level declaration
  rejects wrong schema tags and duplicate pool roles; its nested `ModelRef`,
  `PoolSpec`, `FabricSpec`, `WorkloadPoint`, `SlaSpec` and `BudgetSpec`
  records reject unknown fields, booleans in integer fields, nonpositive
  widths, devices absent from `GPU_ENVELOPES` and non-ASCII strings (the v1
  restriction that keeps the canonical identity total over valid
  candidates). `to_json` and `from_json` are the strict wire boundary,
  while `candidate_key` is the SHA-256 of its canonical JSON object.
- `check_feasibility` rejects pipeline-parallel pools that this rung cannot
  price, static per-rank state that meets or exceeds device high-bandwidth
  memory capacity, structurally unpackable pool geometries (when
  `structural_rendering=True`), and candidates above declared GPU or node
  budgets. With `structural_rendering=False` (the default), the node count is
  the number of declared engine slots so the one-engine-per-node arithmetic is
  preserved identically. With `structural_rendering=True`,
  `render_host_packing` computes role-isolated physical host packing (`gpus_per_node`,
  default `8`) for `BUDGET_NODES_EXCEEDED`, attaches `host_packing` to
  `FeasibilityReport`, and wires accepted candidates directly into
  `render_candidate_manifests` (`RenderedCandidateManifests` carrying validated
  `PlacementManifest` and `FabricTopologyManifest` pairs joined by
  `candidate_key`). An accepted `FeasibilityReport` has `accepted=True` and an
  empty reason tuple; every refusal uses stable reason codes.
- The capacity estimator prices prefill, decode, handoff and queue terms in
  integer picoseconds or exact fractions. `ModelWork` and `EnvelopeSpec`
  identify the content-addressed inventory and declared GPU roofline inputs.
  `estimate_decode_step` reproduces the frozen 8, 16 and 72 GPU byte
  partitions, ideal link floors and inter-then-intra telescoping identity.
  Zero collective work is an exact identity at TP2, TP4 and TP8, which lets a
  device-only scan retain its declared tensor-parallel structure without
  inventing network bytes; nonzero work and every wider width keep the
  existing sourced-partition requirements and fail-closed behavior.
  Optional `MEASURED` `BatchServicePoint` rows remain a separate scheduler
  service term. A `MEASURED-EXTERNAL` surface instead owns the decode
  `kernel_floor` directly, retains the imported slice and entry-key identity,
  and admits no positive roofline or declared fitted term into that scored
  stamp. Both forms interpolate only through the calibration module's
  installed surface function.
- `estimate_prefill_request` requires an explicit source-carrying prefill
  service and declared handoff. Its `step_ps` is the prefill service, while
  `request_ps` adds the causally subsequent handoff. `queue_delay_ps` uses the
  exact deterministic D/D/c overload form, and `match_pools` returns ceil-form
  engine requirements, exact utilization, capacities and service-level
  agreement membership for separate or combined role pools.
- `EstimateStamp` is the strict `simllm-deployment-estimate-v1` evidence
  record. Every stamped result record (`StepEstimate`, `RateMatchReport`)
  carries the candidate key, estimator class `ESTIMATE` or `ESTIMATE-LOOP`,
  and a uniquely named source for every consumed duration; the bare exact-arithmetic
  helpers (`queue_delay_ps`, `queue_occupancy`,
  `decode_capacity_requests_per_second`) return unstamped exact values by
  contract and take no candidate. Roofline work, declared link rates,
  measured surface entry keys and tracked simulation-record excess remain
  distinct evidence classes. Supplying no source for an enabled term is an
  error, and supplied batch-service points must state their evidence class
  explicitly.
- `ExternalQwen32BDeploymentBinding` joins an optional immutable
  `ExternalServingComposition` to imported operation services. Its
  `disaggregated_capacity` consumes the existing candidate and prefill/decode
  estimates, validates their service and shape identities, and preserves
  their stamps in the exact pool-capacity projection. `autoscaled_ttft`
  applies the external first-token heuristic to its issued prefill service
  with handoff outside the operator. Aggregate pricing shares only its three
  operation factors. Omitting the record preserves the legacy parameter path.
- `ScanInputs` supplies the feasibility bounds plus one `EstimatorInputs`
  record or a per-point resolver. `scan` retains candidate and batch
  declaration order, emits no points for rejected candidates, and records their
  stable reason codes; `scan_with_placements` (in `simllm.deploy.structural`,
  leaving `simllm/deploy/frontier.py` byte-locked) accepts `ScanInputs` plus
  `structural_rendering`, `gpus_per_node`, and `render_physical_topology` and
  returns the rendered `RenderedCandidateManifests` tuple in 1-to-1
  `candidate_key` order across accepted candidates when
  `structural_rendering=True`. Accepted points carry exact reduced fractions,
  the estimator stamp, and class `ESTIMATE` or `SIMULATED` according to whether
  tracked `SIM-DERIVED` excess terms were consumed.
- `FrontierRecord` is the strict
  `simllm-deployment-frontier-record-v1` wire boundary. It nests every
  candidate decision and point and carries measured external context as
  paired or y-only anchors; a y-only production anchor is never converted
  into an invented point. `pareto_front` maximizes both exact axes, keeps
  coordinate ties, and returns a canonical order independent of input order.
  `weak_dominance_pareto` applies the same coordinate-deduplicated rule to
  pool-composed throughput curves whose y axis is not `batch * decode_speed`.
  `frontier_at_threshold` preserves exact feasibility and the greatest
  throughput/identity tie rule on that generic coordinate surface.
  `compare_published_frontier` consumes a source-carrying `PublishedThreshold`
  and returns every maximal constant-selection segment over its exact
  interval, including infeasibility. Source qualification remains separate
  from whole-choice agreement. The issued immutable result retains ID and
  coordinate snapshots; the reader retains the original points and stamps.
- `prepare_plot_v3` emits
  `simllm-deployment-frontier-plot-contract-v3` data. It preserves the version
  2 analytical lines, simulated dots, measured white diamonds and dashed
  y-only anchors, then adds point-class marker metadata and Pareto-front
  emphasis. The installed scan and plot preparation are in-process closed
  forms with zero subprocesses.
- Promotion (`simllm.deploy.promotion`,
  `simllm-deployment-promotion-record-v1`) renders an accepted candidate
  through the repository placement, execution and simulation contracts
  (`PromotedFrontierPoint`, `PromotedExecutionRecord`,
  `PromotedSimulationRecord`, `promote_frontier_point`,
  `promote_surrogate_loop`, `scan_with_promotion`). The `candidate_key`
  remains the stable five-way join between `DeploymentCandidate`,
  `FrontierPoint` + `EstimateStamp` (`ESTIMATE` or `ESTIMATE-LOOP`),
  `DEPLOY-2`'s `RenderedCandidateManifests`, content-addressed `ExecutionGraph`
  records, and `StepResult` / `ExecutionResult` / `RunProvenance` simulation
  records, while `promote=False` preserves the planning-only `FrontierRecord`
  byte for byte with zero runner invocations.
- `SurrogateServingLoop` is the framework-free continuous-batching estimator.
  Its immutable causal tuple fixes the scheduled-token budget, sequence cap,
  chunked-prefill mode, prefix-cache enablement, long-prefill threshold, model
  length, queue policy, 16-token scheduler block geometry, block count,
  reservation mode and watermark. Ordered `SurrogateRequest` rows enter through
  `RequestAdmissionGate`. The loop owns scheduling, preemption, recompute and
  prefix-cache decisions, emits complete `StepRecord` rows plus ordered
  `KvCacheWork`, and advances one virtual clock only to the `StepResult`
  returned by the existing pricing sink. When a C11 compiler is available
  (`native_loop_accel_available()`), `SurrogateServingLoop.run()` compiles out
  of tree and executes the unified CPython C-API steady-loop engine
  `_loop_accel` over `@dataclass(slots=True)` step records
  and an `O(1)` intrusive block-pool deque while matching the pure-Python loop
  byte for byte across every emission, KV operation, bookkeeping fact and free
  block order.

## Estimator model class

Deployment pricing is a distinct model class, not a simulation shortcut. Each
estimate carries `simllm-deployment-estimate-v1`, the candidate key, the
resolved inputs and a per-term evidence label. Frontier points say `ESTIMATE`
for closed-form prices. A point says `SIMULATED` only when it consumes tracked
simulation-derived terms, and its stamp identifies those source records. The
planning scan itself never becomes a simulation result merely because it
reuses such evidence.

The continuous-batching engine is registered as estimator model class and
point class `ESTIMATE-LOOP`. It changes scheduler decisions while delegating
all duration pricing to the existing compute, locality and network surfaces.
Its native KV stream uses the same lifecycle vocabulary as the live vLLM
normalization bridge and enters the shared lowerer, device runtime, lifecycle
ledger and completion reducer without a framework precision setting.

`PrecisionConfig` continues to own duration-only pricing seams such as compute,
locality and network service. A deployment estimator may resolve a level at
those seams and record it, but it does not create a parallel precision surface.
Queue occupancy, pool sizing and rate matching are scheduler-decision
surrogates: they live in the estimator stamp and never enter `PrecisionConfig`,
because changing them can change which deployment is selected rather than only
how long an unchanged execution takes.

## Status

The strict candidate schema, canonical identity, backend-free feasibility
gate, stamped capacity estimator, deterministic frontier scan, exact Pareto
selection and plot-contract v3 preparation are installed with their v1
boundaries locked by tests. The estimator and frontier driver reproduce the
frozen roofline, byte partition, ideal network, telescoping, coordinate and
legacy plot-series forms without starting a process. The frozen
`deployment_scan_v1` study passes every scored family with 0 ps maximum error
across both 18-cell compatibility reproductions; its process guards fire zero
times, its 72-point primary pricing takes 0.030626657 seconds and its
6,000-point throughput grid takes 2.084882394 seconds on the disclosed study
machine. SGLang-side candidate construction and parallel scanning remain
explicit optional integrations under DEPLOY-3 and DEPLOY-7.

The single-engine `ESTIMATE-LOOP` path implements the pinned vLLM v0.27.1
synchronous continuous-batching rules over virtual arrivals:
running-before-waiting budget subtraction, FCFS and native priority queues,
sequence admission limits, chunked and threshold-limited prefill, recompute
preemption, full-extent prefix hashing, lazy least-recently-used eviction,
full-input reservation and watermark headroom. When prefix caching is off,
released hashless blocks append to the free queue for locality; the enabled
path retains its hashless-prepend and cached-tail ordering. The supported pin
has no `max_num_partial_prefills` or `max_long_partial_prefills` fields, so
neither is a surrogate input or provenance field. Records carry explicit
sampled identities, one-time cached counts, post-step contexts, same-step
preemptions and next-step finished identities. Multi-pool sessions, additional
priority-policy modes, selectable prefix salts and interpreter pins, and
wall-timed arrivals are separate opt-in extensions under DEPLOY-14 through
DEPLOY-17.

The nonvoid
[surrogate conformance study](../../examples/surrogate_conformance_v1/RESULTS.md)
has a corrected, nonvoid post-specified scoring record. F1 is 4 of 4, F2 is 8
of 8, F3 is 4 of 4, F5 is 4 of 4 and F7 is 5 of 5. F4 is 0 of 3, F6 is 0 of
3 and W is 0 of 1, so the loop is not certified. Adversarial review traced the
original F3 failures to the oracle recording allocation order before the
pinned engine freed each manager group in reverse. The corrected capture makes
every F3 row exact and closes DEPLOY-18, withdrawing the phantom surrogate
allocator defect. Cache-enabled F7 omits only FREE because VLLM-47 records
that the bridge cannot distinguish reclaimable cached blocks from discarded
content; its 4, 4 and 6 FREE divergences remain visible as unscored
observations. The follow-up
[surrogate loop precision study](../../examples/surrogate_loop_precision_v1/RESULTS.md)
preserves every file in `surrogate_conformance_v1` unchanged and closes both the
inter-arrival finish-step lag and the steady-loop wall-time gap on the same
pinned vLLM 0.27.1 surface: advancing `_admit_or_advance` across idle arrival
gaps aligns `finished_request_ids` and priced `step_index` on all three F4 cells
and F6's prefix cell (`4/4` scored instances, `0` normalized or direct native
`SchedulerOutput` mismatches) while reproducing all `60` published F1, F2, F3
and F5 artifact digests byte for byte, and the CPython C-API steady-loop engine
(`simllm.deploy._loop_accel`) reduces the frozen 128-request surrogate median
from `58,711,515` ns (`0.420713` ratio) to `762,786` ns against `131,936,292` ns
live (`0.005781 <= 0.01`, `172.97x` speedup) and prices a paired prefix-cached
128-request workload at `856,273` ns against `137,016,641` ns live
(`0.006249 <= 0.01`, `160.02x` speedup) with byte-identical C-versus-Python
projections across all 23 F1 through F5 cells plus both 128-request workloads.
The follow-up
[surrogate F6 KV-accounting study](../../examples/surrogate_f6_kv_accounting_v1/RESULTS.md)
closes DEPLOY-20 without touching any `surrogate_conformance_v1` file: opt-in
`SIMLLM_VLLM_ORACLE_KV_DETAIL=v3` (`simllm-vllm-kv-projection-v3`) records
admitted `allocate_slots` full-table `slot-write` intervals, cross-checks them
1-to-1 against `SimModelRunner` 24-layer service writes (`49,152` B/token),
orders `BIND_PREFIX` ahead of `RESERVE`, and emits homogeneous-reference
`RELEASE` plus unhashed-only `FREE`, achieving `0` mismatches across all three
frozen F6 pricing and KV-accounting rows (including client-arrival-anchored
`TTFT`/`TPOT` through `DeviceRuntimeStepSink(..., bookkeeping=...)`) and `0`
mismatches across the complete 10-action `KvCacheAction` alphabet and
`KvLifecycleLedger` pool reports on all six F6 and F7 cells (`6/6` fatal
guards, `4/4` exact oracles, `4/4` prospective behavioral instances, `6/6`
mutation and refusal controls on `run3`). All 78 fatal guards in
`surrogate_conformance_v1`, all 6 in `surrogate_loop_precision_v1`, and all 6
in `surrogate_f6_kv_accounting_v1` hold.

The nonvoid
[frontier comparison](../../examples/frontier_comparison_v1/RESULTS.md) binds
the exact Qwen3-32B-FP8 inventory to the declared H200 roofline and scans 5,070
bounded disaggregated candidates at each of three efficiency arms with zero
pricing subprocesses. Its corrected per-rank accounting produces a MIXED
result: decode e-star 0.586068 remains inside the frozen band, while prefill
e-star 0.142552 falls outside it and X2 passes 3 of 4 rows. X3b passes 10 of 10
through a disclosed two-point step-frontier degeneracy, while X3c passes only 3
of 10 against the frozen minimum of 8. The study validates the decode bracket
and refutes the prefill matched-point premise.

The first published
[matched-seam frontier](../../examples/matched_seam_frontier_v1/RESULTS.md) is
void against its own FG-1. That guard forbade roofline and fitted terms anywhere
in the scored arm, but the imported external resolver is speed-of-light
normalized and its serving composition applies empirical factors. The guard
was not widened, and every first-run number remains visible as void evidence.
The corrected run is nonvoid: all eight fatal guards hold, the two complete
fresh-process scored records are byte-identical, and the original register is
MIXED with S 13 of 13, R 10 of 10, F 12 of 13, M 2 of 2 and W 1 of 1. The valid
claim is narrow: every scored value bypasses SimLLM's `RooflineProvider`, all
eight external adjustments and their remove-one sensitivities are published,
and the protected two-arm record continues to compare the packet-priced
network with an arm that charges zero network service. Its append-only
[LogGOPSim third arm](../../examples/matched_seam_frontier_v1/DEPLOY12_RESULTS.md)
is nonvoid: all 15 fatal guards hold, two complete fresh-process evaluations
are byte-identical, and the explicit bypass reproduces the corrected unpriced
points and frontier byte for byte. LogGOP latency and sender serialization
price 2.295752 to 2.295758 ms of the network leg. At TP2 the packet leg is
4.661283 ms, leaving a 2.365525 ms residual beyond those terms and a maximum
frontier-visible penalty of 1.021231 on rows 1 through 3. The TP2 receiver
floor is 4.587520 ms, while TP4 and TP8 leave only 0.035927 to 0.036014 ms
network residuals; receiver-side shared-ingress serialization is therefore
identified only for this TP4-to-TP2 schedule shape. The
[publication precision study](../../examples/frontier_publication_precision_v1/RESULTS.md)
closes DEPLOY-13 with complete exact interval selection: all 40 parameter
checks, 15 boundary oracles and ten historical exact answers pass. Historical
rows one through eight are conditionally within the unchanged band; rows nine
and ten are indeterminate, with row ten retaining an infeasible segment.
DEPLOY-26 owns the exact source and historical-agreement evidence. DEPLOY-9
through DEPLOY-11 retain their breadth and silicon-precision scopes.

The additive
[aggregate arm](../../examples/matched_seam_frontier_v1/AGG_RESULTS.md) is
nonvoid: all 11 fatal guards hold, Family AR passes 25 of 25, W passes 1 of 1,
and the two complete fresh-process evaluations are byte-identical. SimLLM's
co-located TP4/TP8 composition reproduces the published aggregate TPOT with
quotients from 0.999930063 to 1.000074536. Its operating-point TTFT is
decomposed into 74.741222 to 127.620006 ms of pure prefill and 74.741222 to
186.414499 ms of queueing, leaving only the frozen three-decimal publication
residual. Both aggregate traffic arms are the exact zero-byte P/D handoff
identity and the packet arm starts no native process. The complete ten-factor
sensitivity identifies the three-step mixed-count correction as the dominant
aggregate-specific TPOT term and the queueing heuristic as the dominant TTFT
term. Both additive figure pairs pass visual inspection, making the projected
aggregate counterpart literal and closing DEPLOY-22 without changing any
protected disaggregated result.

The backend-free
[structural host-packing and rendering study](../../examples/deploy_structural_packing_v1/RESULTS.md)
closes DEPLOY-2 with zero subprocesses (`0` intercepted `subprocess.Popen` or
`os.posix_spawn` calls across `6/6` fatal guards, `10/10` prospective
behavioral instances, `10/10` exact-oracle rows and `6/6` refusal controls on
`run5`). `structural_rendering=True` tightens multi-node `16`-GPU (`2`-host) and
`72`-GPU (`9`-host) node budgets, unlocks sub-node `TP2`/`TP4` multi-engine
packing on `4` `8`-GPU hosts while refusing role-isolated tail-host overflows,
projects `{100, 200, 400}` Gbit/s Clos link rates onto validated
`FabricTopologyManifest` links, reproduces `disaggregated_manifests(16, 40)`
across all `448` ranks and `896` links field for field, and leaves the
`structural_rendering=False` one-engine-per-node path byte-identical.

The Wave P-4
[frontier promotion protocol study](../../examples/deploy_frontier_promotion_v1/RESULTS.md)
closes DEPLOY-8 (`NONVOID` on `run2` with `expectations.json` unwidened: `6/6`
fatal guards, `6/6` exact-oracle rows at `0 ps` residual, `5/6` prospective
behavioral instances plus `1/1` post-specified `100 Gbit/s` strict Pareto
pruning check, and `8/8` refusal controls in separate classes,
`calibration_claim: false`). `simllm.deploy.promotion` joins accepted
`FrontierPoint` and `EstimateStamp` (`ESTIMATE` and `ESTIMATE-LOOP`) records to
`DEPLOY-2`'s `RenderedCandidateManifests`, pool-isolated `ExecutionGraph`
records, and `HtsimStepSink` (`rnic-nn-fluid` and packet `rnic-nn`) /
`CoarseDeviceRuntime` / `SurrogateServingLoop` simulation records under one
`candidate_key` while keeping `promote=False` planning `FrontierRecord` JSON
and locked `estimator.py` / `frontier.py` files byte-identical. Promoted
packet `rnic-nn` execution breaks `400 Gbit/s` planning-rung memory-bound
coordinate ties between `1`-host `TP8` (`29,064,000 ps`) and `2`-host `TP16`
(`287,968,000 ps`, `9.91x` slower at `B = 8`). DEPLOY-25 retains the
three-rung estimate-versus-simulation-versus-measurement residual attribution
campaign.

## Open tasks

### Precision

- DEPLOY-26 (Precision; P1; M): resolve exact archived frontier agreement
  after publication uncertainty is represented explicitly. The active
  surrogate is a three-decimal throughput coordinate whose archive does not
  retain its exact pre-round value or complete numeric-export environment.
  A conditional enclosure can disclose possible selections but cannot prove
  unconditional agreement. Obtain independently source-carried exact
  coordinates with their environment and row/configuration joins, or prove
  the archive's export profile and sufficient bounds. A fresh source replay
  is separately identified evidence, never a recovered historical value.
  Freeze the comparison before acquisition, keep [0.75, 1.35] unchanged and
  require every claimed agreement row to resolve its complete selection set.
  Any remaining failure or indeterminacy stays explicit; retain F-2-09 and
  every historical artifact unchanged.
- DEPLOY-4 (Precision; P1; M): Replace the single input-local decode batch
  surface with content-addressed per-width coverage beyond the frozen 8, 16
  and 72 GPU shapes. Identify every width by measured entry keys and accept
  interpolation only when held-out service is within 15 percent; preserve the
  current fail-closed unsupported-width path outside that coverage.
- DEPLOY-5 (Precision; P1; M): Replace the explicit prefill-service term with
  measured prefill batch surfaces keyed by prompt and parallel width. Preserve
  the declared source-carrying input as the identity bypass, and require the
  measured path to predict held-out request service within 15 percent before
  it becomes the default for a covered cell.
- DEPLOY-11 (Precision; P1; L): Calibrate the declared H200 device envelope
  used by the Qwen3-32B frontier comparison against retained per-operation and
  end-to-end service observations on H200 silicon. The surrogate being
  replaced is the single declared roofline efficiency applied to inventory
  FLOPs and logical HBM bytes. Identify compute-bound, memory-bound, prefill
  and decode parameters from source-complete framework traces, then require
  held-out service within 15 percent across the registered prompt, context,
  batch and TP2, TP4 and TP8 cells. Keep the declared envelope as an explicit
  comparison-only bypass until the measured profile passes; installing either
  report-only e-star value is forbidden.

### Completeness

- DEPLOY-3 (Completeness; P2; M): Construct strict deployment candidates from
  SGLang configuration and inventory evidence without moving scheduling
  authority into `simllm.deploy`; preserve manual candidate construction and
  the adapter-disabled path exactly.
- DEPLOY-6 (Completeness; P2; M): In wave P-2, connect the analytical
  collective profile to deployment pricing through the existing compute and
  traffic contracts. Preserve the three frozen byte partitions, link floors
  and every baseline estimate exactly when the profile connection is disabled.
- DEPLOY-7 (Completeness; P2; M): In wave P-2, add an optional multiprocess
  runner for large deployment scans. Preserve the single-process runner as the
  identity off path, including candidate and batch order, exact fractions,
  stamps, rejection records and the zero-subprocess guarantee when parallel
  execution is disabled.
- DEPLOY-9 (Completeness; P2; M): Generalize deployment candidate enumeration
  beyond the frontier comparison's frozen TP2, TP4 and TP8 widths, positive
  role-worker splits and bounded decode batch ladder. Accept caller-declared,
  source-stamped width and batch families in deterministic order, reject any
  width whose work or network partition is unavailable, and reproduce the
  frozen comparison candidate keys, points and frontiers byte exactly when the
  generalized enumerator is disabled.
- DEPLOY-10 (Completeness; P2; M): Add display-only comparison adapters for
  external deployment planners and serving systems beyond the frozen
  aiconfigurator 0.11.0 rows. Each adapter pins tool, version, database,
  workload and source bytes, stamps every row `MEASURED-EXTERNAL`, and proves
  by process interception and estimator-input inspection that no external row
  enters pricing. With no adapter selected, preserve the accepted frontier
  record and figure bytes exactly.
- DEPLOY-14 (Completeness; P2; L): Add the multi-pool surrogate session slice
  beneath the existing `pd_session` records and handoff policy. Keep
  `RequestAdmissionGate` as the sole external-arrival authority and handoff
  completion as the sole decode-eligibility authority. When multi-pool mode is
  disabled, preserve every single-engine `ESTIMATE-LOOP` record, timestamp,
  KV operation, price and request metric exactly.
- DEPLOY-15 (Completeness; P2; M): Add priority-policy extensions beyond the
  pinned native FCFS and priority choices behind the scheduler policy seam.
  Mandatory readiness and capacity checks run before any extension may reorder
  candidates. Selecting either installed native policy must preserve its
  waiting order, preemption victim, timestamps and KV lifecycle exactly.
- DEPLOY-16 (Completeness; P2; M): Add explicit prefix-salt and
  interpreter-pinning modes to the surrogate cache identity. Record the salt,
  Python version, pickle protocol and hash implementation in the model input,
  compare lifecycle decisions under one stable block-ID bijection, and retain
  the installed salt-free process-local mode exactly when neither option is
  selected.
- DEPLOY-17 (Completeness; P2; M): Add optional wall-timed request admission
  for concurrent serving experiments. Keep virtual-time admission as the exact
  identity off path, isolate wall time from virtual timestamps and TTFT/TPOT,
  and accept only the separately frozen adjacent-step boundary rule and
  aggregate batch-size band for the wall-timed mode.

- DEPLOY-25 (Completeness; P1; L): close the loop between an estimated frontier
  point, its structural simulation and its measurement. DEPLOY-8 joins an
  accepted frontier point to the structural records by candidate key; this task
  adds the protocol that runs every promoted point through the structural
  simulation, compares the simulated TTFT and TPOT against the estimate and,
  when the target silicon is reachable, against the measured deployment, and
  reports one frontier distance per point (the signed relative error of
  throughput per GPU at matched per-request delay). The identity off path
  leaves the planning-only frontier record byte-identical. Acceptance: a frozen
  frontier of at least six points crosses all three rungs, every
  estimate-versus-simulation residual is explained by a named mechanism or
  filed as a defect, and the measured rung is scored on held-out points only.
