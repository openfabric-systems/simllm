# simllm.traffic

Semantic collectives to physical flows. Consumes three inputs: the
collective trace, the placement manifest and the fabric manifest; produces
the flow-level work the GOAL emitter renders.

## Interface

`compose_pipeline_graph(..., boundary_graphs=...)` accepts explicit typed
boundary graphs in place of its default single forward tensor. It validates
adjacent-stage membership, release identity, complete terminal frontiers and
canonical collective plans, then preserves stage-local queues and causal
frontiers. The dense vLLM producer declares two TP-sharded tensors and
receiver gathers through this seam. TRAF-8 retains physical capture and
packet-backed concurrent serving closure; VLLM-52 owns the declared PP
adapter's calibration and attribution.


`step_routed_moe_work` retains every selected expert row, including local
assignments and several experts on one destination, together with the existing
deduplicated dispatch/combine tables. The same immutable projection supplies
the compute histogram and placement epoch. The
[routed compute qualification](../../examples/routed_compute_v1/RESULTS.md)
uses it through actual runtime and request-metric completion. Ordinary
traffic-only calls preserve their existing projections and skip the added
assignment inventory.

`SharedKvHandoffRuntime` owns one framed native flow session for cache shards
from independent producer engines. Engine identities bind to the standard
deployment manifests' distinct global GPU and NIC endpoints. Submission
registers all shards at a strictly future eligibility without advancing the
public clock. Shared destination ports contend in the same packetized ideal
endpoint runtime; complete native arrivals produce request-level all-shard
joins. The explicit synchronous handoff policies retain their existing
interface and records. The
[shared-handoff qualification](../../examples/shared_kv_handoff_v1/RESULTS.md)
closes CORE-71 with native packet-to-token timing, complete compatibility and
fatal ownership/failure controls. TRAF-64 closes synchronous target-topology
packet qualification on PLACE-5's 448-rank Clos; CORE-70 owns native
producer-buffer retention.

`HtsimStepSinkConfig.peer_packet` binds the checked locality segments to the
fabric manifest's declared GPU attachments. The local phase executes through
one retained packet calendar, with source feed, directed links, switch ports,
finite buffer reservations, receiver ingress, credit returns and separate
consumer visibility. The analytic endpoint ledger remains the byte authority
for locality classification. Packet service supplies the selected timing
projection without charging the analytic local duration again.

- Collective trace (`simllm-collective-trace-v1`, JSONL): one record per
  communication op, i.e. `{step, layer, op, group_type, group_global_ranks,
  send_counts, element_bytes, hidden_size, placement_epoch,
  release_time_ns}` with `op` in ALL_REDUCE / ALL_GATHER / REDUCE_SCATTER /
  ALL_TO_ALLV / SEND_RECV / KV_TRANSFER, and optionally the `routing_bytes`
  that travel with every vector. `read_collective_trace` refuses a malformed
  line by its number. `render_collective_trace` hands every record to pattern
  expansion; a record starts at its release time, once its ranks are done with
  the records before it. `step_trace_records` writes a step in this format
  ([results](../../examples/declared_collective_forms_v1/RESULTS.md)).
- For MoE, `expert_owners[layer][global_expert_id]` (from the placement
  manifest, per placement epoch) turns routed tokens into all-to-allv
  destinations.
- Semantic collectives are expanded into the algorithm actually used (ring,
  tree, pairwise all-to-allv, or a custom collective-network schedule) as
  chunked send/recv chains.
- `step_comm` (M4): one `StepRecord` plus a per-rank `ModelDims` plus a
  tensor-parallel group of GOAL ranks maps to the step's TP collective
  work. `step_tp_allreduces` lists, per transformer layer, the ring allreduces
  `layer_tp_allreduce_sites` reports for the model and its expert-parallel
  declaration, each of payload
  `total_new_tokens * hidden_size * dtype_bytes`; a TP world of size 1 or
  a zero-token drain record produces no ops.
- `layer_tp_allreduce_sites` is that site rule. Every layer reduces its MLP
  output exactly once and the rule names which mechanism does it. A dense
  layer reduces at both row-parallel outputs, the attention output projection
  and the MLP down projection. A routed layer whose output arrives through a
  combine all-to-all reduces only after attention, because that combine
  returns finished expert vectors and the token's home rank forms the layer
  output by a local weighted sum, so no partial sum spans the TP group. The
  condition is exactly `renders_expert_combine`, the shared predicate
  `step_moe_alltoalls` takes its own early exits from, so the two inventories
  cannot disagree. That includes the degenerate uniform case: when the
  per-pair share floors to zero bytes no all-to-all is rendered at all, so the
  layer keeps both sites and its output is still reduced once.
- Declaring the expert-parallel group to a renderer therefore asserts an
  all-to-all whose combine returns an already reduced output, which is a
  narrower claim than expert parallelism, and two pinned vLLM 0.26.0
  conditions must both hold for it. First,
  `model_executor/layers/fused_moe/config.py:1052-1055` makes
  `use_all2all_kernels` require expert parallelism AND one of `dp_size > 1`,
  `pcp_size > 1` or sequence parallelism, so a `tp=8, ep=8, dp=1` deployment
  runs naive expert parallelism with no all-to-all at all. Second, the
  selected backend must reduce: `config/parallel.py:186` defaults
  `all2all_backend` to `allgather_reducescatter`, whose prepare-finalize
  returns `output_is_reduced()` False
  (`model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py:109` and
  `:242`), while the deepep, mori, nixl and flashinfer families return True.
  When either fails,
  `model_executor/layers/fused_moe/runner/moe_runner.py:436-465` all-reduces
  the fused output over the TP group. The naive shape is rendered by not
  declaring the group: two allreduce sites and no all-to-all, which is what
  the framework executes. The vLLM producer classifies both conditions before
  it binds a group. The allgather and the reduce-scatter of the default backend
  are a traffic shape of their own, which only the declared form below renders.
- `StepCollectiveForm` states how a step exchanges its tokens, instead of leaving
  it to be concluded from the presence of a group
  ([results](../../examples/declared_collective_forms_v1/RESULTS.md)).
  `render_step_goal`, `SerialStepLowererConfig` and `HtsimStepSinkConfig` take it
  as `collective_form`, and without it every output keeps its bytes. It has two
  parts:
  - `expert_exchange`. `tensor-reduction` is naive expert parallelism: the group
    may be declared, so that every rank pays for the experts it owns, and no
    expert traffic is rendered. `all-to-all` is the reducing exchange described
    above. `all-gather-reduce-scatter` is vLLM's default under data parallelism:
    each rank gathers the tokens of all engines, every vector with a weight and
    an index for each selected expert, and a reduce-scatter returns the outputs.
    All engines take part with as many tokens as this one, and their
    tensor-parallel collectives are rendered beside its own, because they share
    the network.
  - `sequence_parallelism`. `norm-region` replaces every allreduce by a
    reduce-scatter and an allgather of `ceil(tokens / width)` vectors around the
    norm. `expert-block` and `decoder-layer` are the two places at which vLLM's
    models split the tokens of an all-gather exchange, which then runs over all
    ranks.
- `gathering_step_collectives` lists the collectives of such a step in their
  order. A form that contradicts the model or the rank groups is refused, and so
  is every input that is not modeled for a step with gathers (TRAF-96). Engines
  with different token counts are TRAF-95.
- [`MixedModelDims`](compute.md) names the routed layers of a stack and the width
  of their shared expert
  ([results](../../examples/mixed_moe_layers_v1/RESULTS.md)).
  - A dense layer keeps both allreduce sites and exchanges nothing.
    `layer_tp_allreduce_sites` needs the `layer` where a stack has both kinds.
  - A shared expert is all-reduced over the TP group even on the reducing
    all-to-all path (`model_executor/layers/fused_moe/runner/moe_runner.py:416-433`),
    so its layer keeps the mlp site, after the combine. With the all-gather
    exchange its partial sums join those of the routed experts, and one reduction
    carries both.
  - With `decoder-layer`, only routed layers split their tokens. The layer after
    a split one gathers the hidden states, and the residual too if it is dense.
  - A captured routing names the routed layers and no others.
- `moe_tp` above 1 is not expressible in the dims and not guessed (TRAF-35).
- `step_moe_alltoalls`: the same record plus MoE
  `ModelDims` plus an expert-parallel group of W GOAL ranks maps to the
  step's MoE traffic: per MoE layer, a dispatch pairwise all-to-allv then
  a combine pairwise all-to-allv. Optional `MoeActivationPrecision`
  (`dispatch_dtype_bytes`, `combine_dtype_bytes`) scales expert-dispatch and
  expert-combine vector widths independently across `renders_expert_combine`,
  `layer_tp_allreduce_sites`, `step_tp_allreduces`, `step_moe_alltoalls`,
  `step_routed_moe_work`, `step_moe_message_sequences`,
  `render_sequenced_step_goal`, `routed_moe_conservation`
  (`RoutedTokenOwnership.combine_vector_bytes`), `lower_step_observations`,
  `SerialStepLowerer`, `ObservedStepLowerer`, `lower_routed_step`,
  `DeviceRuntimeStepSink` and `HtsimStepSink` (`TRAF-75`,
  [examples/moe_directional_precision_v1/RESULTS.md](../../examples/moe_directional_precision_v1/RESULTS.md));
  omitting it (`None`) retains the exact symmetric `ModelDims.dtype_bytes`
  baseline byte for byte. Without an optional `RoutedMoeSupply`,
  the first EP rank is the one modeled engine and uses the uniform payload
  `total_new_tokens * top_k * hidden_size * phase_dtype_bytes // W` to every
  other rank. The router spreads this one engine's (token, expert)
  assignments evenly over the EP group and its own 1/W share stays local,
  off the fabric. `RoutedMoeSupply` instead declares one `engine_rank`, then
  joins either the strict `simllm-routed-experts-v1` projection or the packed
  routing arena to immutable placement snapshots and a step-to-epoch map. It
  slices each scheduled prefill or decode phase, emits one hidden vector from
  that engine per token and remote destination rank at the dispatch element
  width, pre-reduces combine to the transposed pair table scaled by the combine
  element width and records the selected epoch on the graph
  operation. Peer EP ranks own experts but carry zero scheduled tokens in
  this isolated projection. Full peer-engine population requires explicit,
  independently routed peer workloads under TRAF-26. Dense dims, an EP world
  below 2 or a zero-token record produce no ops.
- `MoeLayerComputeSplit` (`MOE_LAYER_ORDERINGS`: `whole-layer-serial`,
  `split-around-alltoall`, `split-with-shared-overlap`) splits MoE layer
  compute around the dispatch and combine all-to-alls across `render_step_goal`,
  `SerialStepLowerer`, and `HtsimStepSink` while keeping `whole-layer-serial`
  byte-identical by default. `split-around-alltoall` wires multi-predecessor
  `requires` frontiers (`after_multi`, `pairwise_all_to_allv_frontiers`) with
  zero `calc 0` join gates, supports per-rank skewed expert MLP durations and
  two-site `TP != EP` (`retain_mlp_tp_allreduce=True`) causal ordering, and
  `split-with-shared-overlap` pins concurrent shared-expert GOAL work to
  `cpu 1` in parallel with `dispatch -> routed-expert (cpu 0) -> combine`. In the
  closed loop, `HtsimStepSink` runs the shared expert beside the exchange with
  `artifact_order="dependencies"` and refuses it otherwise. A stack with a dense
  layer is refused (TRAF-102).
- `step_moe_message_sequences` is the explicit
  `captured-message-sequence` precision level. It retains request identity and
  every contributing `(token_index, top_k_index)` position while emitting
  either one message per token and unique remote destination or one
  whole-layer request/source/destination group ordered by its first
  contribution. `render_sequenced_step_goal` projects that tuple order into
  source-local issue dependencies. The aggregate APIs above remain the
  default and expose no second fidelity selector; `simllm.core.PrecisionConfig`
  is the one selection surface.
- `NetworkLevel.LOGGOPSIM_IDEAL` selects the ideal-network step sink. It
  preserves the graph-owned collective plan, GOAL rendering, analytic
  intra-node service and standard `StepResult` metric path while replacing
  only remote packet execution with the LogGOP cost model. The level records
  declared `L`, `o`, `g`, `G`, `O` and `S` values, including the exact `G`
  string derived from bit rate. It rejects composed-native RNIC hardware at
  precision validation because those two remote-network authorities cannot
  own the same step.
- `plan_step_locality` expands TP ring rounds and MoE dispatch/combine tables
  into ordered directed phases over semantic global ranks, then joins an
  optional placement manifest through `RankMapper.is_intra_node` before any
  GOAL-rank projection. Missing placement is the exact accepted all-remote
  compatibility classification. An explicit all-remote placement under
  `gpu-rank` mapping takes the same identity path. This direct `StepRecord`
  planner remains independently executable through `render_step_goal`. It is
  the ordering authority for a standalone direct-GOAL run and an observational
  cross-check, never the active graph-projected sink's ordering authority.
- `plan_execution_graph_locality` expands only graph-owned collective
  operations, tags and request partitions, then classifies their directed
  segments as local or fabric traffic. Its exact verifier recomputes the plan
  from the graph and rejects a lost, duplicated or mutated operation, edge,
  rank, payload, tag or request partition.
- In the placement-enabled path, each phase's intra-node segments use a flat
  analytic per-endpoint serializer. `ClassifiedCommunicationPhase` carries an
  explicit sorted `nvlink_endpoint_bytes` ledger of
  `(rank, egress_bytes, ingress_bytes)` built from the local segments
  themselves, with no transpose or symmetry assumption, and rebuilds it in
  `__post_init__` so a ledger, byte conservation or service that disagrees with
  its own segments cannot be constructed. The declared first-cut rate is
  450,000,000,000 bytes/s. The modeled port is full duplex, matching NVLink and
  NVSwitch ports, so one endpoint's load is
  `max(egress_bytes, ingress_bytes)`, its service is
  `ceil(endpoint_load * 1e9 / rate)` whole nanoseconds, and the serial phase
  costs the largest of them. The rejected alternative, a shared half-duplex port
  charged `egress_bytes + ingress_bytes`, would double a symmetric exchange the
  hardware serves on independent lanes; see
  [the endpoint service results](../../examples/endpoint_service_v1/RESULTS.md).
  Only cross-node segments reach `render_fabric_phase_goal` and htsim.
  `HtsimStepSink`
  executes graph-ordered causal artifacts. Within a placement-split collective
  it uses `max(local_service, fabric_service)` for each directed phase and sums
  those phase services. An all-intra-node step invokes no fabric backend. The
  450,000,000,000 bytes/s value remains the exact `None` and `legacy`
  compatibility level. Selecting `b200-nccl-2.27-local-v1` replaces its
  endpoint rate and adds one width-indexed semantic-collective base latency
  outside the phase-local maximum. TRAF-31 owns the missing same-generation
  point-to-point capture.
- `b200-nccl-2.27-local-firstparty-v1` is the first-party answer to most of
  that clause: one shared serializer of 76,201,055,302 bytes/s with intercepts
  of 9,169,338, 12,827,518 and 23,092,555 ps at widths 2, 4 and 8, refitted
  from this project's own capture of NVLink-joined B200 GPUs in a rented
  container. Each width's rows come from the stage that measured it, width 2
  from a pinned two-GPU pair and widths 4 and 8 from an eight-GPU board, with
  the slope shared across all 27 rows. Every row at or below 1 MiB is a CUDA
  graph replay of 200 captured iterations, so no host dispatch sits between
  them, and the idle ranks wait in a CPU-backed barrier group rather than
  spinning on the devices being timed. Each width's held-out 4 KiB row lands
  0.689, 0.092 and 0.669 us from its prediction. The repetitions are narrower
  than the constants' own bands but none of them is across machines: two
  rentals of the same two-GPU machine refit width 2 within 0.77 percent, the
  eight-GPU board's own width-2 rows sit 0.33 percent from the carried
  intercept, and a rerun of that board agrees within 1.36 percent on the
  intercepts. The profile carries only those three widths and refuses every
  other. It claims nothing about switch behaviour, cross-node paths or bare
  metal: the capture is a marketplace container that sees no NVSwitch, and the
  public `b200-nccl-2.27-local-v1` it was compared against keeps its own
  constants, which this study leaves untouched. That profile is refuted at
  every measured width, always low, by up to 2.569 us at width 2, 5.443 at
  width 4 and 13.179 at width 8, which is why the study refits rather than
  validates. See
  [the B200 NVLink envelope results](../../examples/b200_nvlink_envelope_v1/RESULTS.md).
- `CollectiveFixedCostEnvelope` is that same selection expressed as a named
  bracket rather than one silently chosen constant. An envelope names a
  `lower` and an `upper` profile beside the `off` arm that charges nothing,
  and it refuses a pair that does not isolate the fixed cost: both arms must
  share the endpoint rate, the source payload interval, the propagation
  reference and the supported widths, both must carry provenance, and the
  lower arm must be strictly cheaper at every width. With
  `coverage="intersection"` the arms may differ in their rate, widths and
  payloads. The envelope then covers what both of them anchor, and refuses a
  width or a payload that only one anchors. The bracket is over the
  arms a study can select, not over the physical value: an arm's own declared
  band may reach past the arm above it, and the envelope's `claim` string has
  to say what the bracket does and does not assert. Three envelopes ship.
  `intra-node-fixed-cost-v1` runs from `collective-fixed-cost-floor-v1`, which
  adds no surcharge so the claimed fixed cost is `0` ps on an all-local
  collective and the `2,000,000` ps propagation reference the fabric backend
  already charges when a collective crosses the fabric, to
  `b200-nccl-2.27-local-v1` (`realized_bracket_ps` `[0, 30,128,029]` ps at
  width 8 locally vs `[2,000,000, 32,128,029]` ps for one round across the
  fabric).
  `cross-node-fixed-cost-provisional-v1` runs from `b200-nccl-2.27-local-v1`,
  a floor because a fabric hop cannot be cheaper than the NVLink hop it
  replaces, to `b200-nccl-2.27-cross-node-provisional-v1`, which is the
  pessimistic selectable edge rather than a ceiling: its own band reaches
  77,487,789 ps at width 8, 57 percent above the 49,487,789 ps it charges, and
  no evidence here establishes a ceiling at all.
  `cross-node-fixed-cost-measured-v1` covers width 2 and runs from that estimate
  to the measurement in `a100-nccl-2.31-cross-node-socket-v1`, which are two
  different transports. Both
  `CollectiveLatencyProfile.realized_fixed_cost_ps` and
  `CollectiveFixedCostEnvelope.realized_bracket_ps` accept
  `crosses_fabric: bool = True` and `fabric_rounds: int = 1` so a consumer
  queries the realized fixed cost of the path that actually ran. The null
  networks charge the propagation reference in every round, which is once for a
  pairwise exchange and `2 (W-1)` times for a ring. Every profile also declares
  `source_transport_ps` per width (`0` ps on `collective-fixed-cost-floor-v1`,
  `2 * (W - 1) * 1,617,160` ps on `b200-nccl-2.27-local-v1`,
  `2 * (W - 1) * 3,000,000` ps on `b200-nccl-2.27-cross-node-provisional-v1`,
  and `37,580,800` ps at width 2 on `a100-nccl-2.31-cross-node-socket-v1`), and
  opt-in `deduplicate_backend_propagation: bool = False` (or the named
  `*-dedup-v1` profiles and `intra-node-fixed-cost-dedup-v1` and
  `cross-node-fixed-cost-provisional-dedup-v1` envelopes) deducts
  `min(source_transport_ps[W], propagation_reference_ps)` only on
  fabric-crossing collectives (`0` ps locally) while keeping the uncorrected
  `v1` baselines byte-identical. `HtsimStepSinkConfig` takes the envelope and
  the arm as one selection (plus optional `deduplicate_backend_propagation`),
  mutually exclusive with the bare profile spelling; the `off` arm resolves to
  no profile and is exactly the default path. Two more selections qualify an
  arm. `collective_endpoint_rate="declared"` keeps the declared NVLink rate on
  every arm and admits `rnic-nn`, while the default lets the profile set the rate.
  `collective_propagation_per_round=True` books and deducts the propagation in
  every round, while the default counts it once per collective.
- Every profile that joins an envelope carries a
  `CollectiveLatencyProvenance` record: an evidence class of `calibrated`,
  `transferred-at-use`, `provisional-transferred` or `structural-floor`, the
  source, the locator inside that source, the transfer performed, an
  inclusive uncertainty band per participant width, and optionally the
  `captured_collectives` `(operation, algorithm)` pairs and
  `captured_crosses_fabric` locality on which a `calibrated` profile was
  actually measured (`(("all-reduce", "ring"), False)` on
  `b200-nccl-2.27-local-v1` and `(("all-reduce", "ring"), True)` on
  `a100-nccl-2.31-cross-node-socket-v1`). A profile whose point
  value falls outside its own declared band is refused at construction, and a
  width no band anchors fails closed. An envelope additionally declares a
  conservative arm-level point-of-use class (`transferred-at-use` for
  `b200-nccl-2.27-local-v1` on both envelopes), while
  `collective_evidence_class` and `collective_evidence_note` on both the
  profile and the envelope resolve the exact per-collective class for each
  executed `(operation, algorithm, crosses_fabric)` tuple so
  `StepCollectiveTimingOutcome.executed_collectives`
  (`ExecutedCollectiveFixedCost`, summarized via `to_locality_record()` with
  `dataclasses.asdict(outcome)` kept byte-identical) credits `calibrated` where
  the capture's operation and locality match and `transferred-at-use` where
  either differs. Only a `calibrated` profile may be downgraded and every
  downgrade states its reason.
- `b200-nccl-2.27-cross-node-provisional-v1` is provisional-transferred and
  never calibrated. Every fabric step is the measured 2,000,000 ps propagation
  reference plus a per-step initiation term: nothing at the lower edge,
  1,000,000 ps at the point estimate (one half of the about 2 us commodity
  RDMA round-trip anchor of Kalia et al. ATC'16), and 3,000,000 ps at the
  upper edge (the top of the p50 ACK turnaround in UCCL Table 2, restricted to
  that table's Light columns, whose message sizes match this workload). Each
  such step replaces one 1,617,160 ps NVLink step from the two-point slope of
  the source table. The `2(W-1)` decomposition is this repository's own
  expansion model rather than an attribute of the capture, which names no
  algorithm; a `2 log2(W)` tree at the same per-step delta would move the
  width-8 point estimate from 49.49 to 38.43 us. TRAF-36 owns the missing
  cross-node measurement and the algorithm question with it.
- `a100-nccl-2.31-cross-node-socket-v1` is the first `calibrated` cross-node
  profile, measured on two A100 nodes whose only inter-node path is NCCL's
  kernel socket transport over Cray Cassini Slingshot 200Gb ports with
  GPUDirect RDMA disabled. It charges a 40,140,799 ps width-2 floor, banded to
  the 55,808,000 ps isolated reading, and carries a four-anchor
  `CollectiveBandwidthCurve`. It supports width 2 and fails closed at every
  other width, so it is an envelope arm at width 2 only. The measured floor is
  3.744 times the
  `b200-nccl-2.27-local-v1` width-2 intercept the cross-node envelope charges on
  its `lower` arm, and the measured 20.070 us fabric ring step is 4.0 times the
  5.000 us upper edge this module prices a fabric step at. That is one transport
  on one machine and not the 400 Gbit/s RDMA path the reference configuration
  assumes; TRAF-48 owns that capture. No default selects the profile, and no
  reported TTFT or TPOT moves.
- The regime break that
  [collective regime curve](../../examples/collective_regime_curve_v1/RESULTS.md)
  could only hypothesize is now a measured mechanism. NCCL logs its algorithm
  and protocol per call, and on the cross-node socket path it switches from `LL`
  to `SIMPLE` between 786,432 and 1,048,576 bytes, exactly where the measured
  completion time *falls* from 1456.49 to 822.84 us while the payload grows.
  `LL` carries a 4-byte flag for every 4 bytes of payload, so it puts twice the
  bytes on the wire: nearly free on NVLink, dominant on a bandwidth-starved
  socket transport. The intra-node dip and this cross-node step are the same
  mechanism with opposite signs, and the boundary is observable at communicator
  init without any fitting.
- The fabric side now has a first-party flow-level reference dataset: the
  [Merlin fabric flow capture](../../examples/merlin_fabric_flow_capture_v1/RESULTS.md)
  publishes byte-locked long-running NCCL per-chunk completion series over
  the Cray Cassini Slingshot fabric (kernel socket transport, GDR
  disabled): a 300-second solo stream at 4.991 GB/s steady, a degree-2
  incast whose aggregate reaches 1.71 times the solo rate because each
  flow rides its own source stack and destination port, a two-node cell
  in which four same-node source stacks sharing one port reach 11.1 GB/s
  (aggregate scales with stack count, not port count), a mixed
  A100-plus-GH200 pair with a 2.77x direction asymmetry (the Grace-sourced
  leg is the slow one), and a post-specified, unscored two-flow join in which the
  established flow loses nothing at the join. It changes no profile, no
  envelope and no reported metric; TRAF-51 owns the htsim comparison
  against it and TRAF-52 the families still queued behind cluster
  reservations.
- The TRAF-51 comparison ran in wave 19:
  [merlin ss fabric calibration](../../examples/merlin_ss_fabric_calibration_v1/RESULTS.md)
  pinned the htsim ss-dragonfly fabric merge, declared a single-switch
  Merlin instance with per-parameter provenance, and validated the
  instance's exact serialization arithmetic and a frozen composition
  rule separating the measured endpoint host-stack floor (78.7 to 84.5
  percent of an 8 MiB chunk's life) from fabric serialization for the
  captured steady-state families. The fabric side passed 11 of 11 rows,
  three of them hand-derived exact oracles confirmed to the bin, and
  every composed steady quantity landed within 7.3 percent of its
  measured counterpart from solo anchors alone. The study states its
  own limit as its discrimination statement: the captured loads run
  each stack at under a fifth of a port, so any non-bottleneck fabric
  model yields identical composed verdicts, and what is validated is
  the composition rule and instance arithmetic, not fabric-model
  discrimination. The 119-second simultaneous-start transient is
  registered as un-modeled endpoint dynamics (TRAF-53) rather than
  fitted, the mixed pair stays out of the fabric's scored scope by the
  frozen exclusion, and the open-loop shared-egress artifact regime is
  echoed only as a positive control. It changes no profile, no envelope
  and no reported metric.
- The wave-21 load-bearing recalibration
  ([merlin ss fabric loadbearing](../../examples/merlin_ss_fabric_loadbearing_v1/RESULTS.md))
  reran the comparison with the fabric genuinely carrying risk through
  the pinned load harness: the measured per-stack endpoint floors enter
  as closed-loop think times and the sharing waits are simulated, so
  the composed quantities are simulator outputs rather than external
  arithmetic. All 8 scored rows passed with no guard fired: the
  captured x4 shared-egress aggregate is reproduced within the frozen
  band (composed 10.63 against measured 11.10 GB/s; the whole 4.21
  percent residual is simulated queueing, and the disclosed fluid
  napkin predicted it to 0.4 percent; the band is coarse by
  construction, separating fluid-like sharing from a chunk-serializing
  egress near 0.74 while tolerating up to roughly 2.5 times the
  observed wait, so the sharing-mechanism class is validated rather
  than a 4-percent tolerance), two buffer configurations
  byte-identical at capture-shaped load produce opposite registered
  verdicts on the composed x4 cell (4 MiB faults by the registered
  closed-loop drop signature, 32 MiB completes in band) plus banded
  saturating-arm separations, and the p50-static endpoint floor
  overshoots the measured aggregate by the registered 12.7 percent,
  refuting static p50 floors for skewed shared-port families (TRAF-53
  evidence). None of this claims which buffer value the Merlin switch
  physically has: the closed-loop abstraction carries no loss
  recovery while the real transport does. A frozen late-arrival path
  stands ready to score any tranche-2 shared-egress group with no
  code change. It changes no profile, no envelope and no reported
  metric.
- Because the table is a surcharge on a transport that already contains one
  propagation delay a round, `realized_fixed_cost_ps` is what a run actually
  charges, and it exceeds a source capture that was itself a complete fixed cost
  by up to `propagation_reference_ps` in every round. The deduction removes one
  of them, and all of them when the propagation is booked per round.
- `arm_ratio_envelope` is the reporting helper an envelope study publishes
  with. Given one `(arm, numerator_ps, denominator_ps)` row per arm it returns
  the per-arm ratios, the interval they span, and whether that interval
  brackets 1, i.e. whether the evidence determines the sign of the comparison
  at all. Quotients are exact before conversion to float, so a large fixed
  cost cannot swallow the low-order digits of a ratio.
- `lower_step_observations` joins that traffic plan to framework-neutral
  `ExecutionObservations`. The adapter tuple order, logical queues, dependency
  edges, gates, priorities, correlations and completion frontier pass through
  unchanged. Each observed collective identifies one layer and semantic site;
  traffic validates its group and payload, supplies the algorithm, routed pair
  table and placement epoch, and requires every planned site exactly once.
  `ObservedStepLowerer` exposes this path through the standard
  `ExecutionLowerer` contract. Omitting observations delegates directly to
  `SerialStepLowerer` as the exact compatibility off path.
- `render_step_goal` renders the serial per-rank chain (per layer: `calc`,
  the layer's TP allreduce sites when the TP world produces them, then for MoE
  dims with `ep_ranks` given the dispatch and combine all-to-allvs) through the
  existing `ring_allreduce` and `pairwise_all_to_allv` patterns; tags are
  disjoint per collective. The calc input may be one compatibility scalar or
  an ordered value per layer, and `num_goal_ranks` idle-fills a larger GOAL
  layout. A scalar step without MoE work renders byte-identically to the
  pre-M5 emitter (golden test). The direct renderer deliberately constructs
  its own ATLAHS schedule so it can remain an independent debug cross-check;
  it is not used to repair or override graph-projected ordering.
- `plan_execution_graph_collectives` attaches one immutable `CollectivePlan`
  per collective operation and returns the planned `ExecutionGraph`. The plan
  is the sole explicit-plan authority for algorithm, rank order, rounds, tags,
  channels, chunk sizes, endpoint actions, their rank-local predecessors and
  the directed extents with their request partitions. A canonical SHA-256 over
  that content is its integrity identity, so a partially changed handoff is
  rejected before scheduling, and the semantic fields are compared against the
  `CollectiveWork` they join to, so a byte-conserving rank-order or tag change
  cannot pass. Coverage is all or nothing: a graph that plans only some of its
  collectives is invalid. Tags come from the accepted `collective_goal_tags`
  allocator rather than a second implementation, and that allocator reads them
  back out of the plan once it is attached. `collective_plan_by_operation`
  returns the validated inventory and `render_collective_plan` renders the
  declared actions, choosing only how a finished round is exposed to a
  successor. A graph with no plan keeps the accepted compatibility path,
  including the coarse runtime's own expansion, byte for byte.
- `render_serial_execution_graph_goal` is the CORE-2 graph-only diagnostic
  replay. It accepts validated per-rank compute, ring allreduce and pairwise
  all-to-allv operations, preserves `participant_local_depends_on` edges and
  representable single-rank FIFO predecessors, and never reduces a distributed
  whole-operation barrier through rank-local ancestry. It fails loudly on
  explicit or implicit cross-rank barriers and work or timing semantics the
  serial GOAL subset cannot represent. Sparse pair tables preserve exact idle
  rank frontiers, including a zero-byte semantic collective when every routed
  destination is local. It consumes no `StepRecord` after lowering.
- `project_execution_graph_goal` is the checked active projection. It assigns
  graph operations to canonical causal-level artifacts (including mixed
  proper-subgroup intra-node TP collectives followed by wider cross-node EP
  synchronization joins when non-TP sibling compute is duration-dominated and
  rank-idle across the subgroup stages, closing BACK-44), renders supported
  rank-local relations with structured provenance, records distributed
  whole-operation edges as ordered artifact boundaries and inventories other
  cross-artifact edges, and resolves exact early logical completion prefixes
  separately from trailing background physical drain while rejecting partial
  collectives or mixed foreground-background stages fail closed (closing
  CORE-29). `verify_execution_goal_projection` independently
  checks the canonical partition and exact operation, edge, rank, message,
  payload, tag, request-partition and completion-boundary inventories.
  `artifact_order="dependencies"` also takes the graphs that causal levels
  cannot hold. Each of their operations becomes one artifact,
  `artifact_predecessors` names the artifacts that it waits for, and nothing
  orders independent operations. A graph is projected as before when its levels
  are exact and each holds one operation, or one computation on each of several
  ranks. The default, `causal-levels`, refuses the other graphs with an
  `ArtifactOrderError`.

Deliberately out of scope: exact TP weight-storage intervals (packed QKV,
gate/up packing, quantization padding); group memberships plus activation
shapes suffice for communication simulation.

## Collective completion and registration, the interim contract

This section is the public statement of the collective carve-out in the
maintainer's kernel-time determinism ruling of 2026-08-18. Everything else in
that ruling makes a kernel's service time a deterministic constant with no
tail. Collective work is the one exception, and this is what the exception
means while it lasts.

**Completions are deterministic no-tail constants.** For a given traffic and a
given fabric state, a collective's completion time through the ATLAHS and htsim
chain is a constant. It is not sampled, it carries no per-call jitter, and it
is identical across ranks and across runs for the same inputs. Latency spread
in a served deployment comes from the network, from batching and from queueing,
never from a collective drawing a different number twice. An executed artifact
composes as `registration + base_latency + max(local_service,
fabric_transport)`, and every term of that sum is a deterministic function of
its inputs.

**Registration gates the completion.** A collective may not complete on memory
the communication stack has not registered. The first collective to use a
`(communicator, generation, channel, buffer)` identity pays an explicit
one-time registration cost, serialized ahead of its own completion; every later
collective on a registered identity pays nothing. Exactly three events force a
re-registration: a new buffer, a new peer set, and a communicator rebuild.

**Where the halves live, and where they are not yet joined.** The cost model,
the identity rules and the ledger are traffic-owned, in
`simllm.traffic.collective_registration`. The live charge reaches TTFT and TPOT
through `HtsimStepSinkConfig.collective_registration`, which is off by default;
with no model named, the ledger charges zero, records nothing, and every
accepted artifact, timestamp and metric stays byte-identical to the baseline.
Those two are one authority with an explicit projection. The registration
boundary is separately mirrored at the plugin seam in
`simllm.compute.nccl_stack`, where `ncclNetRegMr` mirrors the net plugin's
`regMr` together with the channel FIFO establishment that follows it and
`require_buffer_registration` is the gate; that seam declares a cost and never
advances a clock, which is that module's standing contract. The seam is not
joined to the ledger: it keeps its own per-communicator registered-buffer
state, that state carries no generation, and the live chain never consults it.
TRAF-58 unifies them.

**Almost all of this is declared, not measured.** Exactly two things rest on
evidence. `regMr` and `regMrDmaBuf` are members of the documented `ncclNet_v6`
struct and NCCL calls them so an RDMA NIC can prepare a buffer, so a
registration entry point exists at this seam; and RCCL exposes the same ABI, so
one seam serves both stacks (see
[the AMD GPU fabric note](../papers/amd-gpu-fabric.md)). Everything else is a
model choice this repository declares: that the cost is paid once rather than
per call, that the identity is scoped to a buffer, that a channel belongs to
that identity, that exactly three events force a re-registration, and the 20
microsecond duration. Asking the shipped cost for a calibrated value raises
rather than returning the declared constant under a calibrated label; TRAF-56
is the calibration, and it has to measure the model choices as well as the
constant.

**This is interim.** The registered destiny is a packetized NCCL and RCCL
collective path over the GPU's own NVLink, xGMI and UALink ports, where a
channel is bound to a port, a chunk becomes packets, and the registration
handshake becomes port traffic instead of a declared constant. TRAF-54,
TRAF-55 and TRAF-57 carry that work, above the packetized intra-node leg established by TRAF-45 and the
peer-port events and common vocabulary established by the live peer study. When they land, the constant completion becomes an
emergent one and this section is replaced rather than amended.

## Status

The [live peer packet study](../../examples/local_peer_packet_runtime_v1/RESULTS.md) closes TRAF-45 with converging routed
expert traffic through one prefill and two decode steps. One or three donor
GPUs, two receiver rates and direct or switched attachments produce exactly
the frozen TTFT and TPOT changes. The complete accepted analytic locality and
mixed-attribution artifacts remain byte-identical. Every extent has one logical
completion while acknowledgements and credits retain their own physical drain.
The study uses declared physical resources and a synthetic compute control;
hardware identification remains owned by TRAF-65, TRAF-73 and TRAF-86.

The declared forward pipeline publishes exact packet queue, receiver holding,
recovery and request-completion evidence in the
[queue study](../../examples/pp_rail_contention_v2/RESULTS.md). Its 96 executions
are valid and its 24 trace selections preserve every accepted timing and byte
comparison. Expert traffic adds queue service at depths two, four and eight;
the two-stage request absorbs that delay with unchanged time to first token,
while the deeper requests gain about 2.54 milliseconds through shared-buffer
loss, retry timers and ordered delivery. TRAF-88 owns the remaining physically
scoped penalty qualification. The [arrival study](../../examples/pp_arrival_regimes_v1/RESULTS.md)
retains a void result: its ideal shift assumption misses the active slot
calendar, and one original packet reaches the receiver too late instead of
being fabric-dropped. TRAF-88 owns the next prospective oracle and mechanism
qualification; TRAF-8 owns captured stages, microbatches and general serving
integration.

Pattern expansion landed with M1 (`simllm.traffic.patterns`): scatter,
gather, ring allreduce (reduce-scatter + allgather, 2(W-1) chained rounds),
pairwise all-to-allv, and binomial-tree broadcast, all rendered as GOAL
send/recv chains with explicit dependencies (TRAF-1 closed). Backend
validation coverage differs by pattern: scatter/gather are validated end to
end against the packet-level backends with picosecond-exact closed forms
(examples/m1/RESULTS.md), the M4 studies did the same for ring allreduce on
both null-network profiles (examples/m4/RESULTS.md checks A and C), and the
M5 studies closed the pairwise all-to-allv part of TRAF-4 (retracted on
2026-09-07; its broadcast part is no longer registered) on the fluid
profile (examples/m5/RESULTS.md check A: symmetric all-to-allv exact to
0 ps across size x width, using the whole-bps floor and whole-ps ceil
quantization of the fluid manifold read from the backend source); the
binomial tree still has structural unit tests only. The `step_comm` TP
mapping landed with M4 and is validated end to end by the examples/m4 grid
and the live tp=8 closed-loop run; the MoE mapping (uniform-routing first
half of TRAF-2) landed with M5 and is validated by the examples/m5 step
grid (fluid MoE step makespans exact to 0 ps across EP x step-shape).

The declared collective forms and the JSONL trace consumer landed with TRAF-40,
TRAF-6 and TRAF-5 ([results](../../examples/declared_collective_forms_v1/RESULTS.md)).
Twelve steps with an all-gather exchange, over tensor-parallel widths 1, 2 and 4
and two to eight engines, complete at their closed forms at 0 ps on both
null-network profiles, and also with every engine on its own node. The model code
of the pinned vLLM 0.27.1 issues the same calls with the same groups and bytes.
On a flat network, splitting the tokens at the decoder layer costs 3 to 8 percent
more network time than not splitting them, and splitting them at the expert block
7 to 18 percent more. With every engine on its own node the order stays: the form
without a split sends 1.3 to 2.3 times the bytes between the nodes and still
completes first, because its groups use all network ports of a node at once.

The captured-routing half of TRAF-2 is implemented behind the explicit
`RoutedMoeSupply` seam. Its absent path is the single-engine uniform
approximation, while its enabled path is live through `SerialStepLowerer`,
`render_step_goal` and `HtsimStepSink`. The original combined Granite study
passed exact graph and GOAL pair tables at two placement epochs and four
fluid-JCT cells with 0 ps residual, closing TRAF-2. TRAF-25 later corrected
both paths' source population and reran the traffic section with 48 rather
than 96 positive flows while retaining all four JCT values; see
[the routing supply results](../../examples/routed_supply_v1/RESULTS.md).

CORE-2 additionally proved that serial GOAL rendered only from a
JSON-round-tripped `ExecutionGraph` is byte- and timing-equivalent to the
legacy step path over TP width and link-rate sweeps, including a MoE sentinel
([results](../../examples/core2_lowering/RESULTS.md)).

The BACK-5/BACK-7 step-sink study additionally validates unequal ordered calc
values over layer-count and TP-width sweeps, plus explicit 64-rank padding on
the fluid and physical-topology paths. Every valid comparison has 0 ps timing
residual; see
[examples/step_sink_precision/RESULTS.md](../../examples/step_sink_precision/RESULTS.md).

The TRAF-10 first-cut locality split is live through `HtsimStepSink` and
`StepResult`; see
[the NVLink locality results](../../examples/nvlink_locality_v1/RESULTS.md).
Across a fixed captured Granite step, raw fabric bytes increased and local
bytes decreased exactly from one node to two nodes to all remote at both
payloads. Single-node TP widths 1 through 8 emitted no fabric bytes, while the
explicit all-remote cells matched omitted placement. TRAF-12 made
`ExecutionGraph` the semantic authority for the active sink and aligned the
coarse runtime, locality and backend projection to one effective edge
inventory. The corrected dependency rerun retained the graph census exactly:
144 operations, 423 effective edges, 72 causal artifacts, 47 required
distributed FIFO boundaries and 376 other serialized edges. The corrected
direct diagnostic is 20,392 bytes and 144 flows at both payloads. At 1,024 and
2,048 vector bytes, it completed in 150,838,767 ps and 205,653,487 ps, while
the graph-authoritative path completed in 155,702,768 ps and 215,381,488 ps.
The graph-minus-direct changes are therefore 4,864,001 ps and 9,728,001 ps;
see
[the dependency authority results](../../examples/dependency_authority_v1/RESULTS.md).
The authority conclusion is unchanged. In the serial sink,
`dependency_cross_check="atlahs-goal"` keeps the `ExecutionGraph` projection
authoritative and does not change the `StepResult`. Its structural comparator
inspects all 423 canonical effective edges and reports 94 differences: 47
whole-operation logical-queue FIFO differences and 47 participant-local
syntactic-frontier differences. The raw timing subset remains the 47
whole-operation boundaries, with 32/47 unequal, early gaps. These are
diagnostic findings rather than values folded into the live result. The
default-off path preserves the accepted artifacts and results exactly. The
current cross-check is restricted to the all-remote compatibility
classification; a placement with local NVLink work is rejected, and TRAF-16
owns the participant-local frontier precision needed before that comparison
is meaningful. The corrected single-node `AAAA` values remain pending
CORE-41's ingress-aware analytic service correction and are not a precision
acceptance oracle. `simllm.core.PrecisionConfig` and `RunProvenance` own the
unified fidelity selection and record; this option is only a traffic/backend
diagnostic switch and names no seam level.
Historical
`examples/breakdown` fabric-TP columns remain byte-unchanged and are the
all-remote, cross-node what-if under this model.

The `loggopsim-ideal` level passes the frozen
[ideal-network study](../../examples/loggopsim_ideal_v1/RESULTS.md): 30 of 30
exact arithmetic observables, 3 of 3 live metric-chain identities and 3 of 3
wall-time ceilings in separate evidence classes, with all fatal guards held.
The live step's independently reproduced network makespan and its TTFT delta
against the zero-collective control are both exactly 202,000 ps. The
[frontier ladder](../../examples/frontier_ladder_v1/RESULTS.md) measures
modeled error against pinned packet observations through M-1, M-2 and M-3,
but executes no packet reference and therefore measures no packet wall clock.
The level refuses overlapping multi-source receiver fan-in by default, with
an explicit acknowledgment and provenance stamp for deliberate envelope
measurements. The separately frozen
[acceptance study](../../examples/loggopsim_acceptance_v1/RESULTS.md) executes
both arms seven times on each of the twelve byte-identical flow sets. The
packet arm reproduces all twelve pinned completions exactly and all three
enforcement predicates pass, but the full qualification is honestly REFUTED:
1.088866981 packet seconds over 0.029767114 ideal seconds is 36.579528x,
below the frozen 50x floor. All four fatal guards hold, so TRAF-20 stays open
on that speed miss rather than on packet anchoring or envelope enforcement.

TRAF-7 is complete for observation-driven step lowering and the coarse live
metric chain. The frozen two-layer study crossed `C/D` from 1/2 to 2 and
realized independent, two-stage pipeline and serial graphs at their exact
closed forms. Pipeline TTFT and TPOT were exactly 5/6 of serial in all four
registered metric cells. A separate shared-versus-split NCCL-channel fixture
changed JCT by exactly 999 ps, and the absent-observation graph and GOAL bytes
retained their accepted hashes. All 16 scored relations, 22 exact-oracle rows
and 12 fatal unscored guards passed; see
[the overlap results](../../examples/compute_comm_overlap_v1/RESULTS.md).
The vLLM adapter now emits one implemented source-backed schedule. Its current
qualification is void, as recorded below. The runtime's GPU-side contention
gaps remain explicit under CORE-26, CORE-27 and COMP-22.

The 2026-08-13 TRAF-14 qualification closed the duplicated collective
expansion. Ring rounds and pairwise extents now live in one immutable
traffic-owned `CollectivePlan` carried through `ExecutionGraph`, and the
coarse runtime schedules those declared extents instead of re-deriving them.
Compared with the shipped `ring_allreduce` and `pairwise_all_to_allv`
expansions over worlds 2 and 4, payloads 3, 4 and 4,096 bytes, the three
routed sparse cases and both GOAL frontier modes, all 18 comparisons are
identical in messages, dependencies, tags, chunks, per-rank frontiers and
rendered text. The two registered byte-conserving perturbations, a changed
plan tag and a changed semantic rank order, are both rejected by validation
and by runtime preflight with zero work requests submitted, while the same
rank-order change is absorbed silently by the absent-plan surrogate at an
unchanged 120 ps and unchanged 24 bytes. The explicit plan carries a 3-byte
four-rank ring that the compatibility runtime rejects outright and reaches
TTFT and TPOT of exactly 120 ps at 400 Gbit/s and 240 ps at 200 Gbit/s across
one prefill and two decode steps. All six genuine-risk instances in two
families passed and no fatal guard was violated; the absent-plan arm keeps its
559-byte v1 wire form and its exact runtime timing, including under a nonzero
collective channel service. See
[the collective plan results](../../examples/collective_plan_v1/RESULTS.md).
CORE-48 supplies the opt-in coarse joint source and receiver reservation for
cross-node ingress. Its [receiver study](../../examples/receiver_ingress_v1/RESULTS.md)
qualifies that service through request metrics; the source-only compatibility
path and the packet-backed results above retain their separate evidence.

The 2026-08-13 TRAF-28 qualification then made that plan the lowering default
and closed the task. `SerialStepLowererConfig.attach_collective_plan` and the
matching `lower_step_observations` keyword default to True, so both shipped
lowerers hand the runtime a fully planned graph and the runtime's own semantic
reconstruction is unreachable on the production path. Setting the flag False is
the explicit bypass: the graph then carries no plan, its v1 wire form omits the
field so the accepted 559-byte anchor is unchanged, and the runtime falls back
to its own expansion. The first run is void because its physical bound charged
the swept fabric rate to a live arm placed entirely on one node, where the
coarse runtime serves same-node sends over a fixed NVLink rate; the transport
refreeze pinned one rank per node and made the bound charge each extent to the
link the model selects. The corrected run passed 4/4 scored families over 20
instances with every fatal guard held. Default and bypass produced identical
completion times, quiescence, completion events and every WQE timestamp across
two tensor-parallel widths, two rates and both lowering paths. A changed plan
tag and a changed semantic rank order are both rejected with zero work requests
submitted on the default path, while the bypass absorbs the same rank-order
change silently at unchanged 196,608 bytes and unchanged 4,730,040 ps. With the
absent-plan branch made fatal, every default cell still executes and every
bypass cell raises. On the replayed 54-token Granite step the live TTFT and
TPOT are 709,803,840 ps and 132,794,880 ps at 400 Gbit/s and exactly the
inverse-rate pair at 200 Gbit/s, with both network terms scaling by 2.0000. The
reconstruction is now dead code on the production path and live code on the
compatibility path: the explicit bypass, deserialized v1 graphs without a plan
field, and directly constructed `ExecutionGraph` values still reach it, so
deleting it requires first retiring the absent-plan wire form. See
[the plan default results](../../examples/collective_plan_default_v1/RESULTS.md).
The 2026-08-12 TRAF-13 qualification added `DeviceRuntimeStepSink`, which binds
the adapter's sole `VirtualClock` and carries optional observations through
`ObservedStepLowerer`, `CoarseDeviceRuntime`, `CompletionEvent`,
`RuntimeReport`, `CompletionReducer` and request-attributed `StepResult`
metrics. Its first component qualification passed the accepted exact serial
graph and GOAL identity checks but emitted no framework schedule, so its
historical behavioral result remains `0/0, blocked before behavioral
execution`. See
[the observed-schedule qualification results](../../examples/observed_schedule_v1/RESULTS.md).
A separate pre-VLLM-22 live diagnostic confirmed that earlier boundary across
one prefill and one decode step. It is historical component evidence and does
not change that blocked denominator.

TRAF-13 is complete. The source-backed vLLM qualification on 2026-08-12 was
void because the fatal `ttft_exact_single_batch` guard tested a
serial-versus-observed arm-equivalence premise that is false, and that premise
was also what attributed its decode reductions to DBO. The 2026-08-13
requalification does not assume the premise. It adds a third arm: the observed
operation tuple with only cross-microbatch serialization edges added, holding
every operation identity, queue, work object, correlation and completion
endpoint byte-identical. Overlap is `control - observed`, structure is
`serial - control`, and structure splits at the last collective completion into
a layer-ordering term and a terminal-frontier term.

The two structural causes are now measured rather than named. On a decode step
the TRAF-9 whole-layer ordering moves the MoE phase by about +17.97
microseconds and the observed arm's terminal logits plus `requests-visible`
frontier moves the tail by about -17.97 microseconds, because the producer
relocates the LM-head compute while conserving the per-rank total. They cancel
to -903.913 ps single-node and -7,123.478 ps cross-node, and that remainder is
the extra summed peak per-source egress created by splitting each collective
into two microbatch collectives, predicted at 791.5 and 7,123.5 ps from the
frozen routed table. Overlap is 1,450,472.652 and 13,051,993.043 ps, which is
99.61 and 99.59 percent of the arithmetic communication ceiling registered
before the run. The cross-node to single-node overlap ratio is 8.998 against
the exact 9.0 link-rate ratio, so B2 discriminates the overlap mechanism by its
response to bandwidth. The terminal term's ratio is exactly 1.000, but B3 is
reclassified post-specified as a fatal-unscored structural invariant carrying
no evidential weight for this frozen producer: its interval starts after the
last collective completion, and the only later operations are logits compute
and zero-duration visibility compute. The producer emits no control work, and
all placement-dependent link-rate service defines the collective frontier
instead. All 19 registered fatal guards and the reclassified invariant held,
and 3 of 5 genuine-risk instances passed; the two failures are one refuted
expectation that the serial arm would stay strictly slower on the single-batch
prefill, where the two arms are in fact exactly equal. See
[the observed-overlap results](../../examples/vllm_observed_overlap_v1/RESULTS.md).

The vLLM wrapper shows event waits and no wrapper-level global barrier, but
`deep_ep` itself was not installed; lower level rank-local completion is
inferred, not directly source-backed.

The retained 440,115,200 directed bytes are a pre-TRAF-25 conservation
identity over the source-multiplied table and are not portable. The duration
model keys on maximum per-endpoint load, not total bytes. It keyed on maximum
per-source egress until CORE-41, which was the same quantity only while the
local traffic matrix stayed symmetric. Under TRAF-25,
dispatch egress from the owning rank stays fixed while combine collapses, so
the communication term changes by roughly a factor of two rather than the
eightfold total-byte change. `_validate_microbatch_partition` conserves the
inflated planner table against itself and cannot detect the defect; it is not a
byte-correctness guard. VLLM-24 later added the guard that can:
`simllm.traffic.routed_conservation` checks the planned routed table against
independently derived token ownership. Both reduction bands are consequently
non-portable across TRAF-25. See
[the source-backed results](../../examples/vllm_observed_schedule_v1/RESULTS.md).

TRAF-25 corrected the source-multiplicity defect in both captured and uniform
MoE rendering. One `StepRecord` now has one engine source, while peer EP ranks
remain expert owners with zero scheduled tokens in the isolated projection.
The Granite EP-width sweep passed 3/3 genuine-risk families and 9/9 instances.
At EP width 8, total traffic changed from 207,499,264 to 25,563,136 bytes while
peak-rank egress changed from 27,060,224 to 12,781,568 bytes. The live 400
Gbit/s fluid and packet results were 706,622,768 and 724,527,360 ps, both above
the 255,631,360 ps corrected serialization floor. Five affected traffic
consumers were rerun, the framework oracle was audited as unaffected, and all
old source-multiplied numeric surfaces are listed in
[the token ownership results](../../examples/token_ownership_v1/RESULTS.md).

VLLM-24 added the independent routed-byte conservation guard in
`simllm.traffic.routed_conservation`, and both `lower_step_observations` and
`render_step_goal` now run it on the full-step routed plan. Its ownership side
comes from the record's per-request scheduled token counts, the declared
`RoutedMoeSupply.engine_rank` and the model geometry, so it never consumes the
per-token routing walk it inspects. Five rules apply to every routed
representation, including the uniform destination approximation:
`source-attribution`, `destination-legality`, `owner-egress`,
`transpose-symmetry` and the `step-hop-bound`
`bytes <= total_new_tokens * top_k * num_layers * 2 * vector_bytes`. Four more,
`vector-granularity`, `request-identity`, `per-request-hop-bound` and
`per-layer-hop-bound`, need deduplicated captured routing and are deliberately
not applied to the uniform approximation, which exceeds
`min(top_k, W - 1)` per token by construction because it never merges experts
that share a destination. A violated rule is fatal and unscored.

The qualifying study replayed the captured Granite routing at EP worlds 2 and 8
against a source-replicated arm reproducing the pre-TRAF-25 shape. At world 8
the replicated arm emitted 42,656 hops against an 8,448-hop bound and was
caught; at world 2 it emitted 2,112 against the same bound and was not, because
a two-rank world admits at most one remote owner per token-layer, so
`2 * hops_A(2) <= 4224` for any routing at all. The captured-only per-layer
rule caught it at both worlds, but it is unavailable to the uniform
approximation, which is why the wide-world step bound is the rule that
generalizes. See
[the conservation results](../../examples/routed_byte_conservation_v1/RESULTS.md).

TRAF-21's explicit captured-message sequence interface remains complete.
TRAF-25 now makes the aggregate and sequenced projections consume one ordered
contribution authority owned by `RoutedMoeSupply.engine_rank`. The
EP-width-eight regression requires exact ordered-pair equality and an
independent hop ceiling for both grouping modes. The old source loop would add
non-engine source pairs and emit 101,318 Granite hops against the 20,736
ceiling, so it fails both guards.

The corrected ownership refreeze reached every native cell, but the run is
void because four aggregate or expert-group fluid cells violated a fatal
floor that incorrectly treated full-duplex dispatch and combine loads as
serial. No corrected behavioral fraction is reported. All exact ownership,
pair, request, hop, input-identity and quiescence guards passed. At Granite
scale the three modes emitted 336, 1,008 and 12,482 messages with 25,563,136
bytes each. The per-token mode rendered and compiled in 17.020 seconds, used
17.166 MiB peak traced memory, produced 2.140 MiB of GOAL text and completed
its packet and fluid backend runs in 32.890 and 24.592 seconds. That run keeps
its void record and its raw observations. See
[the dispatch sequence results](../../examples/dispatch_sequence_v1/RESULTS.md).

The 2026-08-13 TRAF-22 requalification is a fresh qualification on the
corrected floor and closes the task. The modeled port is full duplex, so the
payload floor of a single-home-rank step is one endpoint charged in its busier
direction, `max(egress, ingress) * 8 / rate`: 655,360 ps at 200 Gbit/s and
327,680 ps at 400 Gbit/s on the retained synthetic fixture, exactly half the
summed floors the void freeze used. Every bound is now computed from the
actually rendered messages, the packet ceiling from the backend's
full-envelope calendar, and the freeze added a held-out routing shape and
1,024-byte payload that had never been rendered or executed. All six fatal
guard groups held and all 34 scored instances in 5 families passed across 24
synthetic and 12 Granite cells. The registered but previously unexecuted
200/400 Gbit/s Granite scaling check passed on all six cells, with every
network-term ratio within 0.06 percent of two after subtracting the
rate-independent `24 * 4,139 ns` compute. Granite at 200 Gbit/s completes in
908,419,960 ps packet and 879,134,570 ps fluid for the aggregate default,
1,131,907,000 and 1,027,865,000 for expert groups, and 2,092,043,000 and
1,121,909,000 per token. The aggregate default reproduced its GOAL identity and
both retained 400 Gbit/s completions exactly, which is also the evidence that
the pairwise frontier documentation alignment and the collective-plan lowering
default moved no rendered byte. The per-token 200 Gbit/s packet backend ran
58.02 seconds against the 60-second limit, which is the measured practical
boundary of this scale point. The documented `pairwise_all_to_allv` source-only
frontier now matches its implementation, a rank's first send; moving it to the
last send would change accepted timing and needs its own freeze. See
[the requalification results](../../examples/dispatch_sequence_v2/RESULTS.md).

The [collective latency floor study](../../examples/collective_latency_floor_v1/RESULTS.md)
closes TRAF-11, with its sole undemonstrated source clause moved to TRAF-31.
Attempt one is retained as void because two fatal sensitivity oracles encoded
the fluid backend's whole-picosecond result one picosecond low. Attempt two
changed only those harness oracles and preserved every raw measurement, but
closure review found that C3 was mathematically entailed and that the fatal
harness lacked a mixed-placement cell. Attempt three changed no modeled
behavior. The final classification replay passed both non-entailed genuine-risk
families, C1 and C2; C3 and C4 passed as exact-unscored relations; and every
fatal guard held, including a two-node collective with simultaneous local and
fabric service. TTFT and TPOT reach is established by
`step_service_conservation`.
The 4 KiB held-out errors at participant widths 2, 4 and 8 were 0.261, 0.347
and 0.080 microseconds. The selected profile adds 1.446145392 ms across the
reference step's 48 collectives, moving the mission network budget from
0.106 ms to 1.552145392 ms. The 1.651145392 ms whole-step figure is arithmetic
on main's published 0.205 ms literal, not a measured composed run. It applies a
DGX B200 intra-node NVLink ALL-REDUCE intercept unchanged to cross-node
pairwise ALL-TO-ALLV. The 1.446145392 ms addition is 0.4 percent above the
mission budget's nominal 1.44 ms endpoint, so the direction of residual error
remains ambiguous. The legacy and all-remote
identity paths remained exact. The public evidence supplies a B200 collective
capture and a vendor capacity ceiling, but not the same-generation
point-to-point payload capture required by the original clause.

The [composed step budget study](../../examples/composed_step_budget_v1/RESULTS.md)
then measured the composition that study left open. Running the mission chain
with the floor and the same-wave host term both enabled charges the floor
additively: a step is `max(C, N * g)` plus one 30,128,029 ps base latency per
semantic collective plus the raw fabric transport, so the arithmetic
1.651145392 ms whole-step figure above understates the measured 1.916754 ms
CUDA-graph composition by 13.9 percent and describes no host profile. The floor
stays outside the raw transport: over 31 matched decode compositions
`2 * fabric(400G) - fabric(200G)` returns 96,000,006 to 96,000,048 ps, the
mission study's own 48 propagation charges of 2.000 us plus backend
quantization. It also compresses bandwidth sensitivity as an additive term
should, moving the 400 to 200 Gbit/s decode-step ratio from the published
1.0441 to 1.4760 down to 1.0047 to 1.0148. Two limits are now quantified rather
than asserted: the floor is 74.73 to 75.45 percent of the composed step at the
CUDA-graph profile, so the transferred ALL-REDUCE intercept dominates a number
this repository reports, and the width-8 endpoint envelope's 458,752-byte
ceiling was reached to within 17 percent by a 34-token prefill step, so a
larger case would be rejected at planning time.

The [fixed-cost envelope study](../../examples/collective_fixed_cost_envelope_v1/RESULTS.md)
then replaced the silent choice of that intercept with a bracket. Sixteen cells
over four named arms, two link rates and two expert-parallel widths, replayed
through the fluid backend on an all-remote placement, put the per-collective
surcharge at width 8 between 0 and 49,487,789 ps and the realized fixed cost,
propagation included, between 2,000,000 and 51,487,789 ps, a factor of 25.7.
Across the fixture's 48 collectives that is 46.0 to 95.6 percent of a decode
step, so the fixed cost dominates every arm including the default, and the
default is the only arm that does not say so. The arm envelope of the
ep4-to-ep8 decode ratio is 0.547454 to 1.248990 at 400 Gbit/s and 0.549095 to
1.224748 at 200 Gbit/s: both brackets contain 1, so the sign of the
expert-parallel width ordering is not determined by the available evidence. The
compression is equally large, moving the 200 to 400 Gbit/s ep8 decode ratio
from 1.065947 under the default to 1.005326 under the provisional cross-node
arm. Every one of the 40 simulated steps is reproduced to the picosecond by
`compute_service_ps + 48 * fabric_service_ps + 48 * surcharge`, with the fluid
backend returning exactly one picosecond above the closed-form fabric service
at all eight width, phase and rate points. Attempt one is retained as void
because the structural fatal guard compared a list of tuples against a list of
lists and could not hold for any data; attempt two repaired only that
comparison and reproduced every raw measurement exactly.

The 2026-08-14 TRAF-33 qualification corrected the tensor-parallel allreduce
site inventory and closes the task. A layer's sites come from
`layer_tp_allreduce_sites`, so a layer whose output arrives through a combine
all-to-all reduces once, after attention, instead of twice. Over 54 frozen
cells crossing model kind, tensor-parallel width, layer count and token count,
the GOAL renderer, the communication-phase planner and the graph lowerer with
its collective plan each reproduced one frozen closed form exactly, and the
all-to-all tag base moved down with the shortened ring list without sharing a
tag with any ring block. All 120 pre-registered scored instances in four
families passed and no fatal guard was violated, though only 48 of the 120
exercise a layer the change alters; the other 72 are dense and
expert-tensor-sharded regression arms whose value is that they did not move.
The reference 24-layer cell with an 8-rank tensor-parallel group and a declared
8-rank all-to-all expert-parallel group renders 24 allreduces plus 48
all-to-alls, that is 72 collectives and 8,257,536 tensor-parallel bytes,
against 96 collectives and 16,515,072 bytes before. Per site the rendered
344,064 bytes sit exactly on the `2(W-1)P` bandwidth-optimal floor at width 8
and a factor of four below the naive all-gather ceiling. Every arm that renders
no all-to-all, dense, expert-tensor-sharded and naive expert-parallel alike, is
byte-identical to the pre-change renderer with its digest pinned in the tests.
See [the allreduce site results](../../examples/moe_tp_sites_v1/RESULTS.md).

Two integrator reviews then corrected the merged rule, the producer feeding it
and two of that report's statements; all of the following is post-specified.
The first rule keyed on the dims alone and was wrong for naive expert
parallelism, so it now keys on the declared group as described in the interface
above, and a further 18 post-specified cells covering that shape passed 36 of
36 in the same three path families. Those instances are a separate evidence
class and are not summed with the 120. The second review found three defects
one level out from the rule. The vLLM producer bound the group unconditionally,
so it still declared an all-to-all for a `dp=1` deployment and for the default
non-reducing backend; it now classifies both pinned conditions and refuses the
backend whose allgather and reduce-scatter traffic this repository renders
nothing for. The reader's refusal list was a strict subset of the SGLang list
it claimed to mirror and now reaches parity with it on the shared-expert and mixed-schedule
families with per-field predicates, the MLA, speculative and
quantization refusals staying outside this guard's scope. And the one-reduction invariant had a representable
counterexample, a uniform per-pair share flooring to zero bytes, which left a
layer reduced zero times; both inventories now take their exits from one shared
predicate and a new fatal guard measures the invariant on all 72 cells. The
freeze's registered invariance clauses for rank relabeling and expert-parallel
group width, unexecuted in the first run, now run at every cell along with a
sweep of the resident-expert count the corrected rule no longer reads, and the
routed byte totals are asserted against a closed form confirmed identical to
the merge base over all 72 cells. The end-to-end weight is the per-collective
base latency rather than the bytes: removing 24 phantom collectives removes
`24 * 30,128,029` ps, that is 0.723073 ms of additive base latency, which is
21.50 percent of the 3.362899 ms defective step and 27.39 percent of the
2.639827 ms corrected step once a tensor-parallel group is declared. The
earlier 38 percent figure divided by a 1.916754 ms step measured at
`tp_ranks=(0,)`, a configuration with no allreduce at all, and is retracted, as
is the freeze's napkin line that charged an aggregate byte count to a single
link and overstated the serialization surplus eightfold.

On 2026-12-30 TRAF-41 closed, requalifying the one rendered surface and
amending the one prose projection that TRAF-33 had left stale
([collective_plan_default_requal_v1](../../examples/collective_plan_default_requal_v1/RESULTS.md)).
Rerunning `examples/collective_plan_default_v1` (`20/20` scored instances across
`4/4` families, all fatal guards held) moved its Granite live cells (`tp_ranks`
and `ep_ranks` both `(0, 8, 16, 24, 32, 40, 48, 56)`) from `48` to `24`
attention-site TP ring all-reduces alongside `48` MoE pairwise all-to-alls
(`3,024` messages, `74,317,824` prefill and `4,128,768` decode fabric bytes,
`616,906,560 ps` TTFT and `127,633,920 ps` TPOT at `400 Gbit/s`,
`1,134,477,120 ps` TTFT and `156,387,840 ps` TPOT at `200 Gbit/s`, `2.0000`
inverse-rate ratios), while keeping every dense cell (`196,608` bytes and
`4,730,040 ps`, `559`-byte wire anchor) and all `18` `moe_tp_sites_v1` dense
rows byte-identical. In `examples/composed_step_budget_v1/RESULTS.md`, the
reducing-EP counterfactual addition was amended to
`24 * 30,128,029 = 723,072,696 ps` (`24.92` to `37.72` percent of the composed
decode step, with `1,446,145,392 ps` retained explicitly for naive expert
parallelism), leaving the measured `1,446,145,392 ps` `48`-all-to-all floor at
`tp_ranks=(0,)` untouched.

The corrected inventory and the fixed-cost envelope were exercised together on
a live chain for the first time by
[examples/sglang_composed_deployment_v1](../../examples/sglang_composed_deployment_v1/RESULTS.md).
Its intra-node cell declares one 8-rank group as both the tensor-parallel and
the expert-parallel group over expert-parallel dims, the same shape TRAF-41
requalified on the plan-default Granite live arm, and it reported the corrected 24 attention
allreduces plus 48 MoE all-to-alls on every one of its steps, 408 executed
artifacts, with the summed base equal to the collective count times the arm
constant exactly, which is the check that a ring is charged once rather than
once per round. Two limits of the fixed-cost surface became measurable there,
were registered as TRAF-42, and are now closed by
[examples/collective_fixed_cost_locality_v1](../../examples/collective_fixed_cost_locality_v1/RESULTS.md)
(6/6 fatal guards, 12/12 exact-oracle rows, 6/6 prospective behavioral
instances across 3 families, and 6/6 refusal controls held in separate classes
and never summed). First, `realized_fixed_cost_ps` and `realized_bracket_ps`
now condition `propagation_reference_ps` on `crosses_fabric`, so
`intra-node-fixed-cost-v1` publishes `[0, 30,128,029]` ps at width 8 on an
all-intra-node collective (`off` has no physical propagation floor, measuring
885 ns per collective on the composed deployment study's first prefill step,
all endpoint serialization) and `[2,000,000, 32,128,029]` ps when crossing the
fabric. Second, `StepCollectiveTimingOutcome.executed_collectives`
(`ExecutedCollectiveFixedCost`) attaches per-collective locality, realized
fixed cost and `collective_evidence_class` without altering
`dataclasses.asdict(outcome)`, partitioning an intra-node TP8 plus
reducing-EP8 MoE step under `intra-node-fixed-cost-v1` `upper` automatically
into 24 `calibrated` `all-reduce`s (723,072,696 ps) and 48
`transferred-at-use` `all-to-allv`s (1,446,145,392 ps), crediting all 48
`all-reduce`s as `calibrated` (1,446,145,392 ps) on intra-node dense TP8, and
carrying both `[0, 15,745,167]` ps local and `[2,000,000, 17,745,167]` ps
fabric brackets inside one two-node BACK-43 mixed-locality step while
reproducing `collective_fixed_cost_envelope_v1` at 0 ps residual. The composed
deployment study also confirms that a resolved profile replaces the declared
NVLink endpoint rate as well as adding a surcharge: the same step's local
service is 10,052,000 ps at 450,000,000,000 bytes/s and 63,746,000 ps at the
profile's 70,027,079,100 bytes/s, so on a locality-bearing cell the `lower`
arm is a bandwidth arm rather than a null arm. That coupling is intended, since
the intercept and the slope were fitted together, and it is recorded here so a
study reports all three arms rather than treating `lower` as `off`; the declared
endpoint rate described below removes it. Opt-in
backend-propagation deduplication (TRAF-37) is validated by
[examples/collective_propagation_dedup_v1](../../examples/collective_propagation_dedup_v1/RESULTS.md)
(6/6 fatal guards, 8/8 exact-oracle rows, 6/6 prospective behavioral instances
across 3 families, and 6/6 refusal controls held in separate classes and never
summed): subtracting `min(source_transport_ps[W], propagation_reference_ps)`
only when `op_crosses_fabric` is true leaves all-intra-node NVLink predictions
unchanged to 0 ps, cuts fabric 4 KiB held-out residuals across widths 2, 4 and
8 from 2,284,032, 1,688,048 and 1,961,390 ps down to 284,032, 311,952 and
38,610 ps (passing all three widths), removes the 18.65, 12.70 and 6.64 percent
double-counted propagation surcharge (`-96,000,000` ps on a 48-fabric-collective
step), and preserves `composed_step_budget_v1`, `collective_latency_floor_v1`
and `collective_fixed_cost_locality_v1` at 0 ps residual when left off.

[examples/fixed_cost_arm_isolation_v1](../../examples/fixed_cost_arm_isolation_v1/RESULTS.md)
measured what an arm changes besides the fixed cost, on four placements and both
null networks. With `collective_endpoint_rate="declared"` two arms differ by their
fixed cost at 0 ps, and the GOAL files, the completion files and every other term of
the step are byte-identical. With the default the zero-cost `lower` arm makes an
all-local prefill step of width 8 1.718 times as long, 39,656,000 against
23,080,000 ps, because it also sets the rate. The study also found that the ledger
and the deduction count the propagation once per collective, while a ring of width 8
between nodes waits for it 14 times. The brackets and the deductions above are
therefore those of a one-round exchange. Counted once, a deducted ring costs 1.148,
1.416 and 1.525 times the provisional estimate at widths 2, 4 and 8. Booked per
round it costs exactly that estimate, and an 8-byte all-reduce between two nodes
charged with the socket measurement takes the measured 40,140,799 ps plus 160 ps for
its bytes. The simulated times always contained every round. Only the deduction was
too small for a ring, and a step changes only where the new booking is selected.

The interim collective-registration cost is implemented in
`simllm.traffic.collective_registration` and gated at the mirrored plugin seam
by `ncclNetRegMr` and `require_buffer_registration`. It is off by default: a
`CollectiveRegistrationLedger` built with no model charges zero, records
nothing, and leaves every accepted artifact, timestamp and metric exactly where
it was. The declared cost is 20,000,000 ps per identity, `calibrated_cost_ps`
fails closed on it, and TRAF-56 is the calibration. The
[registration study](../../examples/nccl_registration_v1/RESULTS.md) is
interpretable with all nine fatal guards held, 6 of 6 exact-oracle rows and 3
of 3 behavioral families over 7 instances, in two classes never summed. The
opt-in moves TTFT by exactly 1,280,000,000 ps in a TP2 prefill cell whose 64
collectives register 64 identities, by exactly twice that at two channels, and
by exactly 80,000,000 ps in a two-node TP4 cell where every collective is split
into several executed artifacts and a real `htsim_rnic` process decides each
fabric term. Every later step, every GOAL artifact digest and the
default-constructed arm are unchanged.

The declared-constant and target-topology packet halves of TRAF-61 and TRAF-64
are qualified and closed in the CORE-51 session. One handoff record derives
393,216, 786,432 or 1,081,344 bytes from the Granite KV geometry at prompt
lengths 8, 16 and 22, advances the shared clock by 100 or 200 microseconds on
the declared-constant arm, and emits no backend run or packet artifact.
Doubling the constant moves every TTFT by exactly 100,000,000 ps and moves no
TPOT. Its explicit packet arm (`PacketKvHandoffPolicy`) renders eight pairwise
rail shards through GOAL and `htsim_rnic` after one 20,000,000 ps PCIe
submission term, either on the bounded 16-rank cell (`deployment=None`, closing
TRAF-62) or projected onto PLACE-5's fixed 448-rank, 56-leaf, 8-spine, 896-link
two-tier Clos (`DisaggregatedClosProjection`) with role-derived endpoint pairs
and eight resolved four-link Clos paths per request. On the 448-rank `rnic-cn`
Clos, the initial study ([target-topology v1](../../examples/pd_session_target_topology_handoff_v1/RESULTS.md))
held all fatal guards and all 20 exact-oracle rows at 0 ps TTFT residual, and is
preserved as `REFUTED` (`11/12` behavioral relations) because omitting
`-rnic_cn_ring_window_ps` left the receiver Ring-CAM delay window at 783,879 ps,
below the eight-rail sub-critical VoQ phase-collision burst (42,112 wire bytes:
1,684,480 ps at 200 Gbit/s and 842,240 ps at 400 Gbit/s), pinning `boundary` at
200 Gbit/s to an `attempt = 1` `GAP_NACK` recovery plateau of 16,300,800 ps.
Exposing `ring_window_ps` and setting the network-calculus tail-free window of
2,000,000 ps in the prospectively frozen successor ([target-topology v2](../../examples/pd_session_target_topology_handoff_v2/RESULTS.md))
eliminates `GAP_NACK` retransmissions, cuts `boundary` packet service and TTFT
by 2.97 to 6.96 microseconds below the default-window comparator, holds 33 of
33 prospective behavioral relations across four families (including held-out
`mid` `56..63 -> 280..287` and full-fixture 22-token transfers) plus 39
exact-oracle rows and 12 post-specified regressions in separate classes at 0 ps
TTFT residual, and closes TRAF-64 and TRAF-61; see also
[the constant-arm results](../../examples/pd_session_v1/RESULTS.md),
[the bounded packet-arm results](../../examples/pd_session_fabric_handoff_v1/RESULTS.md)
and [the target-topology manifest result](../../examples/disaggregated_target_topology_v1/RESULTS.md).

The 2026-08-26
[clean finite-boundary repetition](../../examples/deployment_curve_v1/traf67_calibration_result.md)
closes TRAF-66 and TRAF-67 under their literal clean-pass clause. The
field-addressed access ledger contains one visible 1K COMP-75 row and the
held-out ledger is empty; the reader stopped after 2,193 of 8,415 bytes, before
any later record field. The unchanged two-child form remains
`max(C, P) + min(C, P) / 2`, with all 116 dispatch and 116 combine launches and
completions, 232 yields and 234 child-stage advances conserved. Its independent
visible residual moves from -0.592425 percent to -23.423673 percent, exactly
reproducing the -22.831248 percentage-point movement, and all 27 prior-artifact
locks pass. No 2K or 4K value was accessed or compared, no scored run was
performed, and decode pricing, TRAF-65 and the NVLink scope remain untouched.
The third scored run alone owns the held-out comparison. The frontier ladder
below carries the next fabric-specific comparison without rescoring those
held-out anchors.

The first frozen
[two-network bottleneck map](../../examples/deployment_frontier_v1/RESULTS.md)
publishes both elapsed attributions and both raw excesses at all 18 CORE-62
points. The raw fabric mechanism is serialization in the two-node arm and
incast in the nine-node arm; the candidate intra-node module is TX credits and
packetization throughout, with zero pass-through switch contention. Seventeen
points are roofline-bound, one B100 batch-32 point is intra-node-bound and no
point is inter-node-bound. The nine-node batch-32 raw incast excess is
6.743004420 ms but remains off critical below the 9.535537623 ms H100 roofline.
That misses the frozen positive elapsed-incast direction, so the step-level
study remains an honest refutation of its positive elapsed-incast prediction.
The A100 NVLink3 profile remains cross-architecture candidate evidence, not
H100 or B100 measurement evidence. The TX, switch and RX queues, analytic
identity bypass, frozen identification map and current evidence split are
documented in the [NVLink domain-model study](../design/nvlink-domain-model.md).

The
[frontier ladder](../../examples/frontier_ladder_v1/RESULTS.md) carries 24
ESTIMATE and 30 SIMULATED points without merging their authorities. The six
B100 ideal-rung points are closed-form ESTIMATE points with no execution; the
twelve H100 ideal-rung points execute from rendered GOALs through the
digest-pinned binary with the exact `G` string `0.02`. All twelve native legs
match the frozen literals across seven repetitions, and all four fatal guards
reject genuine mutations.
At batch 32, the packet-to-ideal quotient is 1.015637 for the serialized
two-node shape, 8.110405 for eight-into-one incast and 1.015682 for the
isolated incast control. The mechanism is explicit: the ideal receiver charges
no per-byte gap, while the packet receiver serializes the shared ingress. At
step level, the H100 kernel masks every fabric difference and the sole rung
movement remains the pinned B100 batch-32 intra-node excess. The original
published median is 0.034612 seconds for all twelve ideal legs. The quantified
packet-error envelope completes TRAF-20's modeled-error half. The
[acceptance study](../../examples/loggopsim_acceptance_v1/RESULTS.md) executes
the same twelve byte-identical flow sets through both arms with seven samples
per arm. B passes 12 of 12 with every packet quotient exactly 1.0, and C passes
3 of 3 for refusal, acknowledged fan-in, and clean-path identity. A passes
only 1 of 2: the 0.029767114-second ideal total meets its one-second ceiling,
but the 1.088866981-second packet total yields 36.579528x rather than the
required 50x. The valid refutation keeps TRAF-20 open. The fabric-leg view
that exposes the contention masked by the original step map closes TRAF-68.
Neither result makes an absolute-accuracy claim against silicon.

The scored NV4 domain now publishes its packet-level flow joins, convergence,
divergence and flow-completion-time distributions in
[the TRAF-69 result](../../examples/nvlink_flow_dynamics_v1/RESULTS.md).
The 1-to-2 open identity lands at 13,886 ps and the 2-to-1 solo-target identity
at 16,684 ps, both with 0 ps residual. The reverse-target schedule completes
flow C, flow B, then flow A, and all 219 stable raw-bin rate checks pass. Every
one of the 21 incast-degree-by-size CDF cells passes its frozen p50 and p95
bands. Simulated payload reaches 94.009808, 187.880751 and 194.562756 GB/s at
degrees one through three, respectively, without exceeding the frozen
94.117647, 188.235294 and 194.919456 GB/s ceilings. The published 281.65 GB/s
sender fan-out row remains separate and is honestly refuted by a 46.334975
percent miss. All 13 fatal guards and all 60 preservation locks pass, including
the byte-identical default flow-inactive path, so TRAF-69 closes. The result
keeps the measured TX and RX plateaus, ten declared candidate parameters and
the structural pass-through switch, the score's eleven unchanged internals in
total, visibly separate; TRAF-65 remains open on its live held-out integration
bar.

The [TRAF-71 comparison](../../examples/nvlink_rnic_comparison_v1/RESULTS.md)
places that scored three-module credit domain and pinned htsim `rnic-nn` on one
zero-fit NVLink physical mapping and the byte-identical seven-rung, nine-seed
staggered workload. rnic-nn is tighter in 8 of 21 rung-degree cells, NVLink in
11, with two ties; at 64 KiB and above rnic-nn is tighter in only 5 of 9, so
the frozen 7-of-9 smoothness prediction is honestly refuted. The merged NVLink
raw sample and CDF hashes reproduce exactly. No credit-window stall occurs:
the first credit returns at 210.880 ns while one 256-packet bonded-link round
spans 696.320 ns. The small-rung roughness instead follows finite empirical-CDF
steps and frozen stagger alignment, with RX arbitration contributing to the
NVLink transport shape. Both arms share the degree-3-left-of-degree-1 sign only
at 1 KiB; the five larger NVLink-only signs stay attributed to release-aware
packet round robin and stable RX admission order. The pinned rnic-nn profile is
central max-min packet-slot pacing with zero ACK events and reverse bytes, not
ACK pacing. All 16 fatal guards pass, the inherited 60 artifacts and all 18
merged flow-dynamics files remain byte-identical, both final figure pairs pass
visual inspection, the two frozen scientific misses E3 and E5 remain visible,
and TRAF-71 closes.

TRAF-72 supersedes TRAF-71's degree-3 interpretation without editing that
merged study. The pre-run audit finds no capacity-value deficit: the legacy
rnic-nn receiver received 100.000, 200.000 and 207.101921876 GB/s at degrees
1, 2 and 3, so degree 3 divided exactly the same 207.101921876 GB/s aggregate
that limits the NVLink composition. Its 1.000000 raw capacity ratio cannot
explain the reported `30.203976 / 18.145397 = 1.664553` p50 ratio. The deficit
is instead the mapped fair-share entity. TRAF-71 admitted each overlapping
transfer as an independent max-min flow while the NVLink side queued extents
within an ordered-pair source class. On the frozen release interval `3S/4`,
the normalized nearest-rank p50 ratio is `(601S/160)/(9S/4) = 601/360 =
1.669444`, within 0.3 percent of the observation. TRAF-72 freezes one active
fair-share entity per ordered pair, the htsim fluid null reference, and the
incast extension to degrees 4, 8 and 16.

The [TRAF-72 result](../../examples/nvlink_rnic_comparison_v2/RESULTS.md)
confirms the mapping-deficit verdict. At degree 3 and 512 KiB the corrected
rnic-nn p50 is 18.120617 us, left of the regenerated NVLink value 18.145397
us, and the legacy-to-corrected ratio is 1.66683 against the frozen 1.669444
prediction. The fluid arm agrees with its independent continuous-service
oracle to 0 ps in all 42 cells. Its stronger location hypothesis is honestly
refuted in 13 of 252 comparisons because an indivisible packet slot can
complete a selected 256 B or 1 KiB flow before equal continuous fluid shares
finish. The mesh tail hypothesis is also honestly refuted: both fair-share
references beat NVLink in all 36 frozen small-flow p99 and worst-flow
comparisons, but none of the 12 relative advantages grows monotonically with
degree. The fairness hypothesis passes 11 of 24 clauses; in particular, 256 B
packet-slot discreteness makes both references less fair than NVLink through
degree 16. All 126 capacity and byte-ledger cells, 12 fatal guards and 16
TRAF-71 preservation locks pass, so TRAF-72 closes while its three behavioral
refutations remain part of the result.

TRAF-73 separates credit ownership from downstream arbitration. Public NVLink
documents establish credit flow control and describe multiple virtual-channel
classes, but they do not identify the A100 credit quantum, allocation scope,
virtual-channel count, buffer depth or product arbiter. The model carries one
implicit virtual channel and keeps the existing 256-credit, 272-byte and
200,000 ps values as declared candidates on each physical link. Incast
contention sits at destination ingress and memory acceptance on NV4, plus a
crossbar output on an NVSwitch path. Release-aware round robin is the declared
baseline candidate, with static interleave and greedy capture selectable as
alternatives. None of these policy labels is a product fact or hardware
measurement.

The [TRAF-73 simulation result](../../examples/nvlink_credit_arbitration_v1/RESULTS.md)
passes all 15 frozen policy and degree instances with all 105 fatal guards
intact. The physical degree-3 cell predicts raw wire shares of 87.159, 59.921
and 59.921 GB/s for release-aware round robin; 60.000 GB/s per source for
static interleave; and 99.760, 53.621 and 53.621 GB/s for greedy capture.
Degrees 4, 8 and 16 remain labeled simulated mesh extrapolations. These values
are frozen predictions for the registered hardware discriminator, not a
promotion of any arbitration policy.

**Expert-parallel collectives are priced over both intra-node accelerator
transport and cross-node fabric, with fixed launch, synchronization and
algorithm-selection overheads carried once in the common metric chain.**

The MiniMax expert-parallel packet arm routes a study-only balanced population
as whole token-expert assignments, emits messages only to realized
destinations, and declares FP8 dispatch separately from BF16 combine. The
[MiniMax scaling result](../../examples/minimax_ep_scaling_v1/RESULTS.md)
publishes the original run as void, then compares two cost models on the same
requested generic half-precision all-gather plus reduce-scatter element count.
The external arm is an opaque eight-rank NCCL table measurement scaled by a
rank factor, with no source, destination, path or message ledger. The packet
arm is a direct all-pairs realization on a concrete Clos placement. Their
ratio is not contention isolation. The aggregate collective authority corrects
the measured ratios from the superseded 0.025905, 0.353015 and 0.802618 to
1.109143, 0.435919 and 0.847299 at expert-parallel widths 8, 32 and 128. The
unchanged lower bound is 1.0, so EP 8 passes while EP 32 and EP 128 remain
refuted. EP 8 has zero cross-node senders per receiver and is not a contention
cell. The EP 256 component-wise diagnostic ratio is 1.218997, superseding
1.187022. It remains unscored because its extrapolation rule was specified
after the corrected expectations freeze.

The external table identifies its dtype only as `half`, not BF16. Its source
coordinate is an element count despite the SDK interpolation label
`message_bytes`; the corrected aggregate authority converts that coordinate
to true bytes using the dtype width before fitting. The
[aggregate calibration](../../examples/collective_floor_calibration_v1/RESULTS.md)
reduces held-out median error from 91.6161 percent for the actual current ring
path to 3.2671 percent. Its frozen precision family remains refuted because 12
of 63 held-out cells exceed 10 percent and p95 is 19.7972 percent. The D8
coordinate freeze maps the external query to its operation buffer: 98,304 half
elements, or 196,608 bytes per phase. That matched query prices the EP-8
zero-fan-in cell at 2.131828400 ms, 1.109143050 of its 1.922050 ms external
arm, and refutes the unchanged `[0.90, 1.10]` band. The unscored physical
endpoint reading at 172,032 bytes is 2.060523530 ms, or 1.072044707 of the
external arm. The earlier 344,064-byte query doubled already physical bytes
and does not support a pass. The earlier Family D publication omitted this
aggregate term from its packet arm. Its old EP 8 refutation was therefore an
artifact of the omission, not a finding about the external planner. The old
EP 256 rule also multiplied the whole EP 128 phase by `31 / 15`; the corrected
rule scales only fabric service, queries the EP 256 aggregate byte coordinate,
and adds each fixed floor once. The corrected sequence is not monotone because
EP 8 passes before EP 32 and EP 128 refute, while EP 256 is unscored. The
published single crossover near expert parallelism 200 is withdrawn, and the
study makes no contention-attribution claim.

The unscored sparse arm simulates every realized message at every width and
uses the same aggregate authority through acknowledged FP8-dispatch and
BF16-combine donor transfers. Its corrected sparse-to-dense step ratios are
1.072932, 0.489749, 0.336183 and 0.302797 at widths 8, 32, 128 and 256; its
floor-omitting values remain labeled superseded. At EP 256 it reconstructs
29.78125 cross-node senders per receiver from simulator completion rows,
against an analytical 29.576912, and carries 97,920 dispatch plus 195,840
combine bytes per rank. The isolated-engine default is unchanged. The
existing MiniMax publication is complete only for its pinned legacy authority.
Its EP 8 PASS holds only under that legacy authority pin; explicit successor
binding gives quotient 0.946736591 against the MiniMax freeze's
packet-over-external floor of 1.0 and therefore refutes the cell. That
rebinding and superseding publication (TRAF-83) are now closed by
[examples/minimax_successor_authority_v1](../../examples/minimax_successor_authority_v1/RESULTS.md)
(NONVOID: 6/6 fatal guards, 8/8 exact-oracle rows, 5/6 unwidened prospective
behavioral instances with F1 ledgered on B3's legacy W=8 65,536 B vs 1,048,576 B
piecewise-BIC boundary inversion plus 1/1 post-specified PS1, and 8/8 refusal
controls held in separate classes): `resolve_h200_collective_authority`,
`HtsimStepSinkConfig.collective_floor_authority`,
`compare_collective_service_to_floor`, and `--authority` require explicit
selection among `"off"`, `h200-nccl-2.26.2-aggregate-floor-v1` and
`h200-nccl-2.26.2-aggregate-anchor-v4` (refusing implicit aliases), preserve
the default `"off"` path and all legacy MiniMax artifacts byte for byte, and
republish MiniMax Family D as 0 of 3 under successor binding (`EP 8`
`1.819675065` ms, quotient `0.946736591 < 1.0` `REFUTED`; `EP 32` and `EP 128`
direct unfitted ranks rejected and explicit rank-8 compatibility donor
transfers `REFUTED` at `0.435918938` and `0.847299382`; `EP 256` kept
`UNSCORED DIAGNOSTIC` at `1.218996537`). TRAF-76's aggregate surface records a post-specified regression on
an adaptively reused 63-cell evaluation set with training-cell-only numeric
evaluation: all 63 H200 cells pass with 2.5010 percent median, 8.6958 percent
p95 and 9.9262 percent maximum relative error. The matched D8 coordinate moves
from quotient 1.109143050 to 0.946736591 inside that Family D8 comparison's
unchanged `[0.90, 1.10]` band. Its opaque completion is one charge with zero
exposed serialization, and the accepted floor-plus-slope donor transfers
remain byte-identical. TRAF-76 stays open for packet integration, explicit
MiniMax successor rebinding and genuinely independent H200 validation, owned
by TRAF-82, TRAF-83 and TRAF-84 respectively.
TRAF-78 owns observed routing geometry, TRAF-75 owns supported-path directional
precision, TRAF-77 owns hardware transport calibration, and TRAF-26 owns
complete production peer workloads.

The [measurement-boundary audit](../../examples/nvlink_measurement_boundary_v1/RESULTS.md)
separates producer service, source release, common phase timing and packet
transport. TRAF-91 closes the inference correction: four packet-free size pairs
trigger the historical attribution function, including one whose small cell
misses the original 16 percent band. All 20 synthetic exact checks have zero
residual. The old size rule does not identify packetization.

The second TRAF-74 capture retains all 42 observations and its original score.
Its reported 1.129 percent launch-skew fraction is a declared budget divided
by a local elapsed time, with no observed common-clock start interval. Its
aligned model qualification is void because that fatal precondition is
undecidable. This does not establish that hardware alignment failed. The
captured low rates remain diagnostic; their cause is unidentified. TRAF-74's
completed capture stays in the historical task ledger, while its non-void
qualification and packet-identification claims are withdrawn. TRAF-86 owns
fresh discrimination and qualification through the explicit four-card request.

NVLink hardware incast identification is long-flow only. Sender launches on
the real node serialize through sequential PCIe writes, so nanosecond-scale
true synchronous small-flow co-arrival cannot be constructed. Simulated
small-flow incast is a model prediction with no direct hardware check. Degrees
4, 8 and 16 are a declared simulated mesh extrapolation with no hardware
counterpart on an NV4 node; an NVSwitch-class configuration is the physical
route to those higher degrees.

TRAF-79 reverse engineers the NVLink packet domain from public documents. Its
28-choice reconciliation confirms 10 current choices, contradicts 6 and
leaves 12 undocumented. The deciding correction is that the documented family
unit is a 128-bit, 16-byte flit and a packet occupies 1 through 18 flits; 272
bytes is therefore one 17-flit occupancy, not the universal unit. The
[mechanism record](../design/nvlink-mechanism-reverse-engineering.md) makes the
public evidence boundary literal and closes TRAF-79. TRAF-80 delivers the model
alignment, while TRAF-73 remains open to identify the A100-specific credit and
arbitration parameters after that structure lands.

TRAF-80 aligns the three-module domain without moving an inherited result. The
aligned authority packetizes generation-scoped 16-byte flits, records optional
control occupancy, link acknowledgement and replay, explicit traffic class and
virtual channel, receiver-owned credit release and ordered visibility. Its
NVSwitch path owns input ports, destination virtual output queues and two-sided
crossbar grants behind an identity policy. The compatibility authority remains
the sole owner for every merged consumer that ran before this alignment.

The frozen 1 MiB sanity job reaches 94.117647 GB/s for repeated 17-flit packets
and 88.888889 GB/s for repeated 18-flit packets on four 25 GB/s links. The
optional flit raises serialization by exactly 5.882352941176471 percent. At
12.5 GB/s per link both serialization terms double exactly. All 13 fatal guards
pass, including receiver ownership, byte conservation, error-free replay,
direct-mesh identity and physical bounds. The first attempt is retained as void
because a historical source lock was initially evaluated against the evolving
working file; the preserved Git blob and all current behavior artifacts pass
on the final run. The 22 consumer roots and 95 recursively inherited artifacts
have zero failures. Flow dynamics, both transport comparisons, incast
validation, the analytical frontier and two-network map, and deployment pricing
publish signed shifts of +0 on their pinned authorities. This is the literal
TRAF-80 mechanism and evidence deliverable. TRAF-73 remains open and owns every
unidentified A100 credit, buffer, virtual-channel, return-encoding, striping
and arbiter value.

The [causal service study](../../examples/nvlink_causal_service_v1/RESULTS.md)
closes TRAF-90 with 84 model configurations, 36 independent exact completion
oracles at zero residual and 22 nonzero timing relations in five families.
All fatal guards hold; four compatibility controls preserve their complete
canonical results and the absent-profile path preserves object identity. One
calendar owns causal eligibility, finite downstream reservations, link and
source grants, receiver visibility and hop-specific credit return. A future
submission cannot reserve past service and a read response cannot bypass its
request. Logical completion and physical drain are separate observables. This
is component correctness; TRAF-45 owns live request latency and physical switched
attachment, while TRAF-73 and TRAF-86 own hardware identification.

The [MoE layer-ordering study](../../examples/moe_layer_ordering_v1/RESULTS.md)
closes TRAF-9 (`PASS`: `6/6` fatal guards, `6/6` exact-oracle rows at `0 ps`
residual, `6/6` prospective behavioral instances across `3` families, and `6/6`
refusal controls in separate classes, `calibration_claim: false`). Splitting
MoE compute around `dispatch` and `combine` with zero `calc 0` gates preserves
balanced `whole-layer-serial` makespans and artifacts byte for byte while
exposing hot-rank expert straggler delays (`+15.0 ms` prefill `TTFT` and
`+6.0 ms` decode `TPOT` in `HtsimStepSink`), staggered-combine `W=8` packet
incast relief (`-40,960 ps`), causal `TP=4 != EP=2` post-combine `mlp`
all-reduce ordering, and `0 ps`-exact shared-expert stream overlap on `cpu 1`
across fluid and packet `rnic-nn` sweeps.

The [dependency DAG study](../../examples/dependency_dag_projection_v1/RESULTS.md)
closes TRAF-15. Its first scored run passes `3/3` fatal guards, `19/20` families,
`6/6` directions and `7/8` refusal controls (`calibration_claim: false`). The two
that fail are each wrong for one graph. With `artifact_order="dependencies"` the
step sink takes general dependency graphs. In 48 random graphs every operation
starts and ends when a separate solver says. A layer with a shared expert beside
the exchange takes the longer of the two, and running the levels of a graph with
uneven experts one after the other would overstate the step 1.059 to 1.215 times.
The family that fails left out the slot clock that all ports of the packet network
share in a flow session.

The [mixed layers study](../../examples/mixed_moe_layers_v1/RESULTS.md) closes
TRAF-34 and VLLM-25 and extends SGLang's reader (SGL-18). Its first scored run passes
`4/4` fatal guards, `19/21` families, `3/3` directions and `6/6` refusal controls
(`calibration_claim: false`), and one check fails in each of two families. The step
sink takes its frozen time at `0 ps` in 456 steps of six dense and routed layers,
with and without a shared expert, over six forms of the exchange. With the shapes of
GLM-4.5-Air, a stack that counts as routed throughout and without a shared expert
takes 1.07 to 1.58 times as long, and one that counts as dense is 2.3 to 5.3 times
too short.

## Open tasks

Folded 2026-09-07 (maintainer triage): TRAF-3 into TRAF-61 (the disaggregated
KV transfer is the prefill-decode record it named) and TRAF-59 and TRAF-60 into
TRAF-58 (one registration gate and one authority also settles the cross-check
offset and the prepared-but-unconsumed replay). Retracted 2026-09-07 by
maintainer decision: TRAF-4, the binomial broadcast closed-form validation; no
active path renders a broadcast, and the M1, M4 and M5 patterns cover the
shipped collectives.

The next transport-calibration priority after P0 correctness work is the
single-node tensor-parallel (TP) and expert-parallel (EP) workstream:
PLACE-6 binds captured physical topology, BACK-74 extends native switch
service, and TRAF-92 identifies the product and closes live precision.
TRAF-54 supplies collective protocol and TRAF-44 selectable direct-mesh profiles.
The [retained causal report](../../examples/peer_critical_path_v1/RESULTS.md)
supplies the qualified BACK-73 attribution boundary. These P1 slices precede further
multi-node transport calibration and optional P2 expansion. Merlin endpoint
qualification under TRAF-65, TRAF-73 and TRAF-86 can proceed without an
NVSwitch allocation; it does not qualify an eight-GPU switched board.

### Precision

- TRAF-92 (Precision; P1; L): calibrate and qualify realistic one-node TP and
  EP on an eight-A100 HGX/DGX NVSwitch system and on the separately identified
  Merlin direct meshes. The live peer engine already moves request time to
  first token (TTFT) and time per output token (TPOT), but its generic switch
  and packet parameters are declared. The
  [DGX A100/H100 software study](../../examples/dgx_nvlink_v1/RESULTS.md)
  demonstrates exact native/Python agreement and live transport effects,
  but does not establish a hardware-qualified eight-A100 model. Replace that
  declared surrogate with a versioned, topology- and software-scoped measured
  profile. Its 192 component and 36 live configurations are conformance
  evidence, not hardware-calibration samples.
  PLACE-6 supplies captured port binding; BACK-74 extends native conformance;
  TRAF-54 owns protocol expansion, not a second transport scheduler. Reuse
  TRAF-65, TRAF-73 and TRAF-86 endpoint evidence only within its documented
  topology, producer and observation boundaries. Merlin A100 `NV4` and GH200
  `NV6` have no NVSwitch to measure; obtain a qualified eight-A100 switched
  allocation for the switch arm. If unavailable, record that arm as blocked
  while the Merlin arm proceeds, with no substituted eight-rank cross-node
  capture or transferred switch calibration.
  A read-only scheduler inventory on 2026-09-09 confirmed that Merlin's GPU
  cluster exposes four-A100-SXM4 and four-GH200 nodes, with no eight-GPU
  switched target listed. The switched hardware arm therefore waits on a
  separately identified allocation; the Merlin arm remains available.
  Freeze parameter-identification cells, physical bounds, held-out cells and
  error bands in an expectations-only commit before harness changes and runs.
  Start with all ordered peer pairs, disjoint simultaneous pairs, bidirectional
  pairs, source fan-out and receiver fan-in. Sweep payload and concurrency,
  including one through seven donors on the eight-GPU board. Compare producer
  issue, documented link/counter observations and destination visibility;
  distinguish source/HBM supply, wire serialization, switch grants and receiver
  acceptance. Do not fit hidden packet size, buffer depth or arbitration from
  aggregate completion time alone. The switched A100 ceilings are 300 GB/s
  per GPU per direction and 50 GB/s per GPU per switch plane; the Merlin A100
  direct-pair ceiling is 100 GB/s. Useful payload cannot exceed these limits.
  Then capture TP all-reduce, all-gather and reduce-scatter, and EP dispatch
  and combine with both balanced and skewed expert assignments. Use widths
  2, 4 and 8 only where one physical node supports them, multiple payload and
  token batches, and isolated versus overlapping compute/communication.
  Pin software, clocks, actual algorithm/protocol/channel selection and the
  destination-byte checksum. Separate GPU reduction work, memory service,
  launch/registration and communication so each is charged once; do not assign
  a later-generation switch's reduction capability to A100.
  Acceptance: all required fatal observations are decidable and hold; every
  held-out phase completion is within max(10 percent, 1 microsecond) of its
  observation, with the old surrogate's errors reported on the same cells;
  and original-graph prefill plus multiple decode steps reach per-request
  TTFT/TPOT within a prospectively frozen end-to-end band. Publish raw flow
  completion time and phase makespan, and use only realized critical-path
  waits in the additive latency breakdown. Preserve exact bytes, timestamps,
  order and metrics with the new profile disabled. Component conformance,
  calibration and live metric evidence stay separate. Closure advances M4
  local communication and M5 EP precision; it does not calibrate cross-node
  Slingshot, H200, B200 or NVL72, whose product evidence remains separate.

- TRAF-81 (Precision; P1; L): complete the blocked rank-16 cell in the
  [independent collective-floor extrapolation study](../../examples/collective_floor_extrapolation_v1/RESULTS.md).
  The frozen rank-2 and rank-4 training cells and rank-8 holdout completed on
  Merlin A100 GPUs with all fatal guards held and every measured rate inside
  its physical envelope. At the first locality crossing, rank-4 donor
  extrapolation misses rank-8 all-gather by 62.889 percent median and 155.593
  percent p95, and reduce-scatter by 61.111 percent median and 144.544 percent
  p95, against frozen 25 and 50 percent bands. The floor-fraction family also
  fails both operations. This refutes normalized-efficiency and
  floor-versus-slope transfer from one NV4 node to two nodes on the measured
  A100 system. The formal verdict remains `BLOCKED`, not a completed
  refutation, because Merlin's per-job quality-of-service limits admit no more
  than eight GPUs while rank 16 needs 16, leaving the frozen error-growth and
  sign family unevaluated. Obtain a conforming four-node rank-16 allocation,
  run only the frozen missing cell without substituting another topology or
  transport, then publish its descriptive fit, byte-level errors and S3
  result. The evidence remains shape-only across architectures: no A100
  absolute latency, bandwidth, floor or slope calibrates H200. This study
  changes no installed authority or signature metric by itself.
- TRAF-86 (Precision; P1; L): identify and replace the NVLink domain's
  producer-to-packet service conversion through independently observed source,
  memory, link and destination boundaries. The surrogate maps each logical
  flow directly to 256-byte payload plus 16-byte header packets at the declared
  profile's service rates. The TRAF-74 capture is diagnostic evidence with an
  undecidable alignment precondition; its size trend does not identify a
  packetization parameter, as the completed TRAF-91 audit demonstrates. Do not
  fit that trend into a replacement conversion. Execute the
  [four-card request](../../examples/nvlink_measurement_boundary_v1/measurement-request.json)
  after qualifying the producer and clocks and freezing its exact cells and
  physical bands. Separate retained paced, unpaced scalar/vector and copy-engine
  producers, eager and warm graph launch, local and peer memory paths, and
  aligned and staggered sharing. Record actual source starts, destination
  visibility, bounded clock mappings, compiled memory instructions and
  documented counter units. A missing fatal observation voids qualification.
  Preserve every original capture and score and keep the current conversion as
  a byte-identical off path. After an observable discriminates a named mechanism,
  freeze its replacement and new 16 MiB/32 MiB held-out cells before
  implementation or capture. Acceptance requires a non-void degree-1, degree-2
  and degree-3 comparison inside its pre-run per-source and common-phase bands,
  with no double charge of producer or registration service, and an end-to-end
  time-to-first-token or time-per-output-token change through the supported
  metric chain. This remains open for collector qualification, hardware
  reservation, identification and live precision. Four cards do not validate
  physical incast degrees 4, 8 or 16.

- TRAF-77 (Precision; P1; L): replace the MiniMax scaling study's borrowed
  32 MiB switch-wide buffer and uncalibrated rnic-cn transport service with
  independently observed multi-node phase timing, queueing and buffering
  evidence. The corrected study path supplies full realized populations,
  explicit routing geometry and directional byte widths to the transport, but
  it has no H200 hardware capture and still selects its switch buffer from
  another physical RNIC runtime. Capture phase release and completion times,
  receiver ingress occupancy, path choices, queue waits and buffer high-water
  marks for at least two routing concentrations and two expert-parallel widths.
  Freeze the sweep and expected directions before capture. Acceptance reports
  the transport surrogate's before error, fits no scored holdout, reproduces
  phase makespan and receiver occupancy inside frozen quantitative bands, and
  demonstrates an end-to-end TTFT or TPOT change through the supported metric
  chain. The explicit uncalibrated transport mode remains selectable and
  reproduces the corrected result exactly when hardware calibration is
  disabled. The first frozen
  [Merlin multi-node capture](../../examples/merlin_collective_capture_v1/RESULTS.md)
  narrows this entry to the achieved evidence: phase timing at widths 2 and 8
  with anchors held; endpoint proxies captured; concentration control refuted
  pending a working pinning mechanism; switch occupancy remains unobservable.
  All 352 frozen cells and all three consistency anchors were captured, but
  cell-scoped fatal guard FG-2 finds 317 contradicted cells, 35 cells below the
  frozen 1 MiB signal minimum and zero proven cells when TX and RX are tested
  separately. Family R therefore publishes 129 VOID rows, 21 UNEVALUABLE rows
  and no scoreable row. Only FG-4 can void this campaign, and it held, so the
  campaign is nonvoid while its concentration-control refutation stands. The
  phase timings and ladder completeness remain independent observations, not
  transport calibration.
  H200 capture, working concentration, receiver occupancy, queue waits, buffer
  high-water marks, switch occupancy, holdout reproduction and the supported
  TTFT or TPOT effect all remain open. TRAF-87 owns the next concentration
  mechanism and counter authority. TRAF-78 owns observed assignment geometry,
  TRAF-75 owns
  directional precision selection, TRAF-26 supplies complete peer workloads,
  and COMP-89 separately owns the donor NCCL extrapolation.
- TRAF-87 (Precision; P1; L): replace the refuted
  `NCCL_SOCKET_IFNAME` concentration surrogate with a working TX-side route or
  provider control and identify authoritative Cassini TX and RX counter
  semantics. The first TRAF-77 capture selected NCCL's built-in Socket
  transport with GDR disabled: one-port logs exposed only hsn0 and listened on
  hsn0, yet gpu101 charged about 262.6 GB of TX to hsn2 while its
  payload-matched 25.5 GB of RX arrived on hsn0. Four-port width-8 jobs spread
  RX across all four ports but charged more than 99.95 percent of TX to one
  port per node. Opposite-node packet totals remained close and errors plus
  drops stayed zero while `ip link` TX bytes were about ten times RX bytes.
  Those packet and error fields cannot exclude retransmission below the
  offload accounting boundary. Linux TX and RX byte fields are not symmetric
  wire-byte authorities, and their exact semantics remain unidentified.
  Capture route, rule, route-get, socket-binding and provider state; obtain
  authoritative Cassini hardware bytes and packets; and reconcile them with
  `ip link` before using byte fractions as routing proof. Freeze the repair
  before a new capture. One-port acceptance requires hsn0 to carry at least
  95 percent of TX and at least 95 percent of RX separately on every node.
  Four-port acceptance requires every hsn port to carry at least 5 percent of
  TX and at least 5 percent of RX separately, with no frozen band widened. The
  fatal per-cell conservation guard passes only when packet and byte totals,
  after documented header and offload normalization, reconcile to within 2
  percent of the larger nonzero opposite-end total and error and drop deltas
  are exactly zero. Any miss voids that cell before routing scoring. Preserve an
  explicit uncontrolled capture path and prove its submitted bytes unchanged.
  Also make the NCCL wheel finder architecture aware and select a Python 3.7+
  interpreter portably on login and compute nodes so the supported runner
  needs no `PYTHONPATH` or personal absolute-path default. A successful
  capture unblocks concentration scoring for TRAF-77; it does not supply H200
  evidence or switch telemetry.
- TRAF-78 (Precision; P1; L): replace the MiniMax full-population packet
  arm's deterministic balanced assignment surrogate with independently
  observed per-rank expert assignments. The corrected surrogate routes whole
  token-expert assignments only to destinations they reach and preserves its
  exact off path, but it does not identify a deployed engine's routing
  distribution. Freeze at least two routing concentrations and two
  expert-parallel widths before capture. Acceptance reports distinct
  destinations per source, cross-node senders per receiver, phase makespan and
  the resulting TTFT or TPOT change against held-out multi-node evidence.
  TRAF-26 owns supplying complete peer workloads; this entry owns the active
  surrogate's routing-geometry precision.
- TRAF-76 (Precision; P1; L): complete H200 intra-node collective precision
  beyond the selectable aggregate completion authority. The
  [completion publication](../../examples/collective_floor_calibration_v1/COMPLETION_RESULTS.md)
  records a post-specified regression on an adaptively reused 63-cell
  evaluation set with training-cell-only numeric evaluation. The completed
  surface moves that regression from 51 of 63 to 63 of 63 inside the larger of
  10 percent or two GPU cycles, with 2.5010 percent median, 8.6958 percent p95
  and 9.9262 percent maximum relative error. It is not an untouched holdout
  qualification because the model form, trough preservation, reduce-scatter
  floor, transition coordinates and rank-8 branches were selected after this
  evaluation set had been observed. At the matched 196,608-byte D8 coordinate
  it predicts 1.819675065 ms, quotient 0.946736591 inside the unchanged
  `[0.90, 1.10]` Family D8 band, which completes Leg B without tuning its band.
  It charges one whole completion and exposes zero serialization service. The
  original floor-plus-slope authority remains byte-identical for explicit
  donor transfers, all 16 published MiniMax legacy queries reproduce exactly,
  and the pre-wave timestamps, byte counts, completion order, backend
  invocation order and random state remain exact. Those reproductions do not
  establish successor validity: the existing MiniMax EP 8 PASS holds only
  under the legacy authority pin, while successor binding yields quotient
  0.946736591 against the MiniMax freeze's packet-over-external requirement of
  at least 1.0 and refutes it. MiniMax Family D is 0 of 3 under
  successor binding; EP 32 and EP 128 remain refuted legacy rank-8 donor
  transfers, and the successor rejects their unfitted ranks.
  [examples/minimax_successor_authority_v1](../../examples/minimax_successor_authority_v1/RESULTS.md)
  closes TRAF-83 with explicit authority selection across every consumer and
  unchanged bands, so no successor is silently defaulted. Attempt 0005 remains
  visible as a 46-of-63 refutation of the paired-operation trend ratio. TRAF-76
  stays open for the packet integration in TRAF-82 and genuinely
  independent H200 validation in TRAF-84. TRAF-77 owns cross-node transport
  calibration, TRAF-78 owns destination geometry, directional dispatch and
  combine precision selection landed in TRAF-75, and COMP-89 owns independent
  calibration of the
  external NCCL extrapolation.
- TRAF-82 (Precision; P1; L): complete the packetized H200 intra-node
  collective. The
  [design boundary](../design/traf82-h200-packet-collective.md) freezes
  zero-fan-in participants 2 and 8 and nonzero-fan-in participants 4 and 8 at
  65,536-byte and 1,048,576-byte payloads. The completion wave did not execute
  or score those cells because the opaque H200 table cannot independently
  identify credit, queue, port, switch or arbitration values, and the current
  tree lacks the prerequisite generation-scoped flit, receiver-owned credit,
  explicit virtual-channel, replay, receive-order, virtual-output-queue and
  two-sided crossbar structure. Land that structure through TRAF-80, identify
  every H200 product parameter from independent evidence, then run the frozen
  PZ and PN families. Acceptance requires the larger of 10 percent or two GPU
  cycles for every matched phase completion, before and after errors, exact
  byte conservation, one timing authority, zero aggregate charge when packet
  timing is enabled, deterministic replay and a byte-identical identity off
  path. Until then the nonzero-fan-in packet mechanism remains an explicitly
  transferred local component and TRAF-76 stays open. This entry's packet
  scope is unchanged; landing it alone does not close TRAF-76 while TRAF-84
  remains open.
- TRAF-84 (Precision; P1; L): independently validate the completed H200
  aggregate surface on cells never used in any fitting, model-form selection,
  branch selection, threshold selection or prior evaluation decision. Freeze
  the independent matrix, physical floor and ceiling checks, and the unchanged
  larger of 10 percent or two GPU cycles band before measuring or importing
  any cell. Publish every cell and fatal guard, with a violated fatal guard
  voiding the run. The existing 63-of-63 result remains a post-specified
  regression on an adaptively reused 63-cell evaluation set with
  training-cell-only numeric evaluation and never enters the independent
  denominator. Acceptance requires every newly pre-specified independent cell
  to pass and preserves the current surface and legacy donor authority as
  explicit, separately selectable paths.
  Independent A100 evidence now tests the shape premise behind that wider-rank
  transfer. A rank-4 donor misses untouched rank-8 all-gather and
  reduce-scatter curves by 62.889 and 61.111 percent median respectively, and
  both floor-fraction decompositions fail their frozen bands at the first
  locality crossing, a boundary that on the measured cluster combines node
  locality with a transport-stack change (NVLink inside the node, NCCL Socket
  over Slingshot with GPU Direct RDMA disabled between nodes). TRAF-87 remains
  formally blocked on rank 16, so it does not supply an error-growth result,
  but the available rank-8 evidence removes unqualified shape confidence from
  the EP 32 and EP 128 donor transfers. It neither transfers an A100 absolute
  band to H200 nor changes the exact H200 rank-8 measurements.
- TRAF-20 (Precision; P2; M): qualify the delivered `loggopsim-ideal`
  fast level for schedule-shape studies that do not need per-flow transport
  behavior. The
  [frontier ladder](../../examples/frontier_ladder_v1/RESULTS.md) measures the
  modeled-error half against pinned packet observations through M-1, M-2 and
  M-3: batch-32 packet over ideal is 1.015637 for serialized traffic, 8.110405
  for incast and 1.015682 for the isolated incast control. It executes no
  packet reference and therefore measures no packet wall clock. The level now
  computes receiver fan-in from each rendered GOAL and refuses overlapping
  flows from multiple sources by default, naming the unmodeled receiver
  per-byte gap, the about 8x frozen-cell optimism and the ladder evidence. An
  explicit `acknowledge_fan_in=True` permits a deliberate run and stamps both
  fan-in and acknowledgment in provenance; fan-in-free runs preserve their
  accepted GOAL bytes. The
  [acceptance study](../../examples/loggopsim_acceptance_v1/RESULTS.md)
  satisfies the live packet anchoring and enforcement clauses: all twelve
  packet completions reproduce the pinned record exactly, and default refusal,
  explicit acknowledgment with stamp, and the byte-identical clean path all
  pass. Its full verdict is REFUTED because the measured packet-over-ideal
  wall-clock gain is 36.579528x against the frozen 50x floor, even though the
  0.029767114-second ideal total meets its one-second ceiling. All four fatal
  guards hold. TRAF-20 therefore remains open solely on the registered speed
  qualification; neither the passing subfamilies nor a future repetition may
  be presented as closure unless every frozen scored predicate passes.
- TRAF-51 (Precision; P1; L): complete the Slingshot fabric calibration
  beyond the steady-state partial. The wave-19 comparison
  ([merlin ss fabric calibration](../../examples/merlin_ss_fabric_calibration_v1/RESULTS.md),
  freeze `7f7550e`) validated, on a declared single-switch Merlin
  instance with per-parameter provenance, the instance's exact
  per-packet serialization arithmetic (three hand-derived oracles) and
  a frozen composition rule that separates the measured endpoint
  host-stack floor (1256.4 and 1858.2 us per 8 MiB chunk on the two
  A100 pairs, 78.7 to 84.5 percent of chunk life) from the 340.4 us
  fabric term: all 11 simulation rows passed and all 10 conditional
  consistency rows confirmed, with every captured steady quantity
  within 7.3 percent of its solo-anchor prediction. The operative claim
  is composition-rule validity given a non-bottleneck fabric: the
  captured loads (each stack under a fifth of a port) cannot
  discriminate between fabric models, and the conditional rows are
  simulation-insensitive by the disclosed cancellation, so no
  fabric-model discrimination is claimed. Addressed without scoring,
  under the freeze's entailment rule: the registered 1.71x aggregate
  and 0.9795/0.991 Jain clauses are arithmetic functions of the scored
  per-flow rows and were reported as explicitly-unscored derived rows
  (composed 1.77 and 0.983 against measured 1.72, 0.979 and 0.991); the
  mixed pair's 2.77x clause took the frozen out-of-scope branch with
  its endpoint floors handed to TRAF-53. What remains before the
  registered clause is fully met, after the wave-21 load-bearing
  recalibration
  ([merlin ss fabric loadbearing](../../examples/merlin_ss_fabric_loadbearing_v1/RESULTS.md),
  freeze `179cdc9`) closed the load-bearing gap for the captured
  shared-egress family: on the same declared instance, with the
  pinned load harness's think-time seam carrying the per-stack
  rate-derived endpoint floors, all 8 scored rows passed with no
  guard fired, the x4 aggregate landed at 0.958 of measured inside
  the frozen [0.90, 1.001] band with the entire residual being
  simulated sharing waits (a coarse band by construction: it
  distinguishes the sharing-mechanism class, tolerating up to roughly
  2.5 times the observed wait), composed-level discrimination between two
  buffer configurations was demonstrated (byte-identical at
  capture-shaped load, opposite registered verdicts under the
  composed x4 cell, banded saturating separations), and the
  p50-static floor was refuted for skewed shared-port families (the
  registered 12.7 percent overshoot, handed to TRAF-53). What remains
  before the registered clause is fully met: reproducing the
  119-second simultaneous-start convergence transient (impossible
  under a static endpoint floor; needs the TRAF-53 endpoint-dynamics
  term), the tranche-2 families (their captures are TRAF-52; the
  recalibration's frozen late-arrival path scores any shared-egress
  group among them with no code change), any multi-switch
  adaptive-routing claim (structurally unreachable at the
  single-switch shape that five-node discovery determines), the true
  source-shared x4 mapping (inexpressible until HTSIM-32 and HTSIM-33
  land; the destination-shared abstraction is declared with its cost
  stated), and any statement about which fabric configuration Merlin
  physically has, which needs fabric-side measurements the capture
  does not contain. Acceptance: the remaining behaviors within
  tolerances stated in a freeze chain against byte-locked captures,
  with the endpoint floor an explicit separate term and no validated
  steady quantity regressing outside its accepted residual.
- TRAF-53 (Precision; P2; L): model the endpoint host-stack dynamics
  the TRAF-51 composition holds static. The calibration study separated
  a per-pair static endpoint floor (1256.4 and 1858.2 us per chunk on
  the A100 pairs; 2164.5 and 6515.0 us on the mixed pairs, derived and
  unscored there) and showed that floor plus the calibrated fabric
  reproduces every captured steady quantity within 7.3 percent; what no
  static floor can produce is the measured dynamics: the 119-second
  simultaneous-start incast convergence against 0-second staggered-join
  settling on the same pairs, the source-identity rate asymmetry
  (gpu105 sustains 4.89 to 4.99 GB/s where gpu103 sustains 3.66 to
  4.02), burst-versus-sustained differences of tens of percent with
  pair-dependent sign, and the mixed pair's 2.775x direction asymmetry.
  The wave-21 recalibration added a measured refutation of the p50
  form of the static floor on the shared-port x4 family: p50-derived
  think times overshoot the measured aggregate by the registered 12.7
  percent because the captured cadences are right-skewed (mean over
  median 1.082 to 1.248 per stack), so no single static think time
  reproduces both the mean and the median; an endpoint-process model
  with genuine cadence dispersion is what closes that gap.
  The identifying observables are in the byte-locked capture dataset;
  the surrogate being replaced is the static floor. Acceptance: an
  endpoint-process model that reproduces the i2 convergence transient
  and the staggered-join contrast within a frozen band while every
  calibrated steady quantity stays inside its accepted residual.
- TRAF-52 (Precision; P2; M): complete the GH200-to-GH200 flow-capture
  family, the last family the wave-18 windows could not run. Every frozen
  A100 cell is now captured, scored against the unchanged bands and
  folded into the byte-locked dataset (x4 first, then i3, i4 and j3 in
  the 2026-08-18 tranche-2 landing; the full 18-relation denominator is
  evaluated at 16 pass and 2 honest failures, E-J-2 and E-J-3, classified
  in the study's RESULTS as a specification error of the freeze's
  shared-bottleneck and stationarity premises, with the bands left
  unwidened). The GH cells were declared but never frozen, because their
  jitter ladder (job 195700, still pending) cannot run before the
  psicourse02 reservation lifts and the chunk size is not frozen before
  the ladder is measured; they arrive only under a freeze-2
  expectations-only commit with their own guard list and scored
  denominator. Acceptance: the GH family captured under freeze 2 or its
  impossibility documented with scheduler evidence, scored against its
  own frozen bands, and folded into the published dataset through a
  packaging commit that preserves every existing byte lock.
- TRAF-48 (Precision; P1; L): capture a cross-node collective on an RDMA fabric
  with GPUDirect RDMA active, which is the fabric the shipped cross-node
  envelope actually targets. The
  [cross-node collective envelope](../../examples/crossnode_collective_envelope_v1/RESULTS.md)
  supplies the repository's first measured cross-node numbers, but the only
  inter-node path this project can reach is four Cray Cassini Slingshot 200Gb
  ports per node carrying NCCL's kernel socket transport with GDR disabled,
  because no NCCL network plugin is installed and the nodes expose no
  InfiniBand device. That measurement anchors a port ceiling and a stack
  efficiency on a named machine; it does not anchor the 400 Gbit/s RDMA path
  the deployment reference configuration assumes, and the transport is a
  first-order term rather than a detail. The identifying observable is the
  completion time of a small-payload ALL-REDUCE and pairwise ALL-TO-ALLV over
  an RDMA fabric with the GDR status recorded from `NCCL_DEBUG=INFO`, at the
  widths a cluster can express with one rank per node. Report the socket
  profile's before error at every width the RDMA capture reaches, and preserve
  the socket profile as an explicitly transport-labeled selection rather than
  replacing it, since a kernel-socket deployment is a real configuration and
  not only a limitation.
- TRAF-32 (Precision; P1; M): widen or refit the endpoint-byte envelope the
  calibrated profiles accept, which is currently too narrow for the mission
  workload. Registered late and by a different change from the one that
  declared it: the composed-step-budget freeze reserved this ID in advance for
  a collective floor defect and its study then reported the ID unused, so it
  was never entered in any module registry. The declared trigger, that freeze's
  G8 endpoint-envelope guard firing, never fired; this registration rests
  instead on fresh evidence from the fixed-cost envelope study, which found the
  width-8 ceiling reached exactly by a 32-token prefill on the reference
  geometry. Of the two clauses that freeze declared, only the envelope-width
  clause is live. The double-charge clause is closed by construction, because
  `StepCollectiveTimingOutcome` already raises when a semantic collective
  receives more than one base latency, with both the pass branch and the raise
  branch driven by tests. The live clause: the width-8 envelope
  ceiling of 458,752 bytes is reached by a 34-token prefill step and reached
  exactly by a 32-token prefill on the eight-wide expert-parallel reference
  geometry, and the width-4 ceiling of 393,216 bytes is lower still, so a
  realistic prefill is rejected at planning time rather than priced. Capture or
  derive collective completion across the endpoint loads a mission prefill
  actually produces, extend the profile's validity interval to cover them with
  stated held-out error, and keep the explicit rejection for loads outside the
  extended interval. Acceptance must show a mission-scale prefill step
  completing under an active arm and must preserve every accepted decode-step
  timestamp exactly.
- TRAF-36 (Precision; P1; L): measure the real cross-node per-collective fixed
  cost and replace `b200-nccl-2.27-cross-node-provisional-v1`, which is
  transferred from an intra-node capture and carries no cross-node
  measurement. Identifying observable: the completion time of a small-payload
  collective, at participant widths 2, 4 and 8 with one rank per node, over a
  400 Gbit/s fabric, as a function of payload across the profile's 8-byte to
  256-KiB interval, so the width-indexed intercept separates from the endpoint
  serializer by the same regression the intra-node profile used. Capture both
  ring ALL-REDUCE and pairwise ALL-TO-ALLV, reserve at least one payload and
  one width as holdout, and require held-out completion error no larger than
  10 percent or 2 microseconds, whichever is larger. The same capture has to
  settle the algorithm question the current transfer papers over: neither the
  intra-node source nor this profile records which algorithm NCCL selected, the
  `2(W-1)` decomposition is this repository's own expansion model, and NCCL on
  an eight-GPU NVSwitch node ordinarily selects NVLS or a tree for a small
  ALL-REDUCE, which at the same per-step delta would move the width-8 point
  estimate from 49.49 to 38.43 us. Record the selected algorithm per width,
  either from `NCCL_DEBUG=INFO` topology output or by pinning `NCCL_ALGO`, and
  refit the step count to match it. Report the provisional-transferred
  profile's before error at every measured width, relabel the refitted profile
  `calibrated` only if the holdouts pass, and preserve the `off` arm and the
  existing intra-node arm exactly.

  Partial evidence now exists and the task stays open. The
  [cross-node collective envelope](../../examples/crossnode_collective_envelope_v1/RESULTS.md)
  measured the width-2 one-rank-per-node cell on two A100 nodes and found the
  transferred profile a factor 2.976 too small there, with the measurement above
  even that profile's own declared upper band edge of 17.488 us. It also settles
  the algorithm question at that width: NCCL's log names `RING`, and twice the
  measured one-way point-to-point time reproduces the measured all-reduce floor
  to 6.8 percent, so the `2(W-1)` decomposition is confirmed at width 2 on the
  algorithm NCCL actually chose. Three clauses remain unsatisfiable on the
  hardware this project can reach and the reason is recorded so the dead end is
  not re-attempted: the only inter-node path is NCCL's kernel socket transport
  over Cray Cassini Slingshot ports with GPUDirect RDMA disabled rather than a
  400 Gbit/s RDMA fabric, and width 8 at one rank per node needs eight nodes
  on a five-node cluster. The mixed-ring width-8 cell (two nodes by four
  GPUs) did land late, on 2026-08-18, and its frozen relations all passed;
  the one-rank-per-node width-8 clause stays physically unsatisfiable here.
  TRAF-48 owns the RDMA capture and TRAF-50 the profile fold-in of the
  measured width.
- TRAF-50 (Precision; P2; M): fold the measured width-8 mixed ring into the
  first-party cross-node profile behind a fresh freeze. The
  [cross-node collective envelope](../../examples/crossnode_collective_envelope_v1/RESULTS.md)
  measured width 2 at publication; its queued width-8 cell (two nodes by
  four GPUs) landed 2026-08-18 and was scored by the study's committed
  reproduction path, so every width-scaling relation its freeze wrote now
  passes (8 B floor 50.790 us, width-8 over width-2 bus bandwidth 3.194,
  the transferred width-8 intercept within 2.6 percent of measurement) and
  the capture half of this task is done. A ring with some NVLink hops and some
  fabric hops is the shape a real two-node tensor-parallel deployment has, and
  it is the shape the composed SGLang deployment study prices with a transferred
  constant, so it is the width that matters most. The identifying observable is
  the 8-byte ALL-REDUCE and ALL-TO-ALLV floor and the asymptotic bus bandwidth
  at four ranks per node on two nodes, with the per-call protocol read from
  `NCCL_DEBUG=INFO` as that study did. Acceptance adds the measured widths to
  `a100-nccl-2.31-cross-node-socket-v1` behind a fresh freeze and preserves the
  width-2 row exactly.
- TRAF-39 (Precision; P1; M): identify the per-collective fixed cost of a
  pairwise ALL-TO-ALLV separately from the ring ALL-REDUCE the profiles are
  fitted on. Every shipped profile applies an ALL-REDUCE intercept unchanged to
  the MoE dispatch and combine all-to-alls, which are the only collectives the
  expert-parallel reference geometry emits, so the operation-shape transfer is
  a first-class contributor to the width of the published bracket rather than a
  secondary caveat. Capture both operations at the same widths, payloads and
  stack, report the ratio between their intercepts per width, and either add a
  per-operation table or state with evidence that one table serves both.
  Acceptance must move the published envelope width and must preserve the
  existing arms as explicit selections.
- TRAF-31 (Precision; P1; L): obtain the same-generation point-to-point
  payload capture absent from the `b200-nccl-2.27-local-v1` calibration. The
  selectable profile currently identifies its 70,027,079,100 bytes/s endpoint
  serializer from a public eight-B200 all-reduce capture and uses the DGX B200
  aggregate NVSwitch specification only as a physical ceiling. Capture pinned
  B200 NVLink point-to-point completion across the profile's 8-byte to
  256-KiB payload envelope and representative peer placements on the
  eight-GPU node, reserving at least one payload as holdout. Validate or refit
  the serializer and require held-out completion error no larger than
  10 percent or 1 microsecond, whichever is larger. Report the current-profile
  before error, rerun the collective holdouts after any refit, and preserve the
  exact `legacy` and all-remote identity paths. The
  [A100 hardware envelope](../../examples/a100_hardware_envelope_v1/RESULTS.md)
  supplies the analogous A100 capture and a warning that applies to the B200
  fit as much as to its own: fitting `t = alpha + S / beta` over an 8-byte to
  256-KiB window on a 4-GPU A100 `NV4` mesh returns 68.10 GB/s, within 3
  percent of the B200 profile's 70,027,079,100 bytes/s, while that window's
  own achieved algorithm bandwidth at 256 KiB is only 14.46 GB/s and the
  asymptotic value at 1 GiB is 141.93 GB/s. A slope fitted inside the
  latency-dominated regime is not a fabric bandwidth, so the B200 refit must
  extend past the payload where bus bandwidth flattens rather than only adding
  point-to-point samples inside the existing window. Both stages ran on
  2026-09-15 and registered `b200-nccl-2.27-local-firstparty-v1` at widths 2,
  4 and 8; see
  [the results](../../examples/b200_nvlink_envelope_v1/RESULTS.md) and the
  [freeze](../../examples/b200_nvlink_envelope_v1/expectations.md) they ran
  under. The three widths are refitted under one shared slope, each held out at
  4 KiB, and the eight-GPU placement cells (the 56 ordered pairs, the disjoint
  pairs, the fan-out and the fan-ins) are measured and inside their bands. What
  remains open is what a container cannot show: the switch side, which stays
  with PLACE-12, since no NVSwitch device is visible to a tenant and every
  NVLink remote is the virtual fabric address; the algorithm and protocol NCCL
  selects per call, which needs a finer debug level than the capture takes and
  which TRAF-54 and TRAF-94 own; and whether a bare-metal DGX B200 behaves as
  this marketplace container did, which no rental of this kind can answer. The
  public profile is now refuted at every width it carries, so this task stays
  open on those three questions rather than on the calibration.
- TRAF-94 (Precision; P1; L): identify the channel model's GPU and control
  service costs with the [standardized primitive experiment](../design/nccl-primitive-identification-v1.md)
  and its [versioned matrix](../../examples/nccl_primitive_identification_v1/manifest.json).
  The design is frozen in `22e9690a`; the runner and hardware campaign remain
  unimplemented. The surrogate is the declared cycle/memory profile, whose
  polling and publication effects are not separately identified by collective
  timing. Build source-faithful ready-peer/delayed-publication,
  delayed-consumption, empty/nonempty, copy/reduction and memory-working-set
  probes before expanding to channel/warp/SM sharing. Freeze the expanded,
  capability-qualified cell inventory before ordinary timing. Capture exact
  source/build identity, realized geometry, local timer boundaries and source
  work separately from timed runs. Do not subtract clocks from different GPUs
  or interpret a requested SM grant as actual block residency. Acceptance:
  complete five-process records with valid source/byte/identity guards;
  parameter separability or explicit joint intervals; resolved held-out
  intervention deltas within the greater of 10 percent or the frozen
  repeat-spread threshold. TRAF-93 supplies the Simple read branch;
  TRAF-43 retains full collective accuracy and uncertainty qualification,
  COMP-44 retains host cost. No new hardware primitive results are claimed.
- TRAF-43 (Precision; P1; M): replace the single-slope collective serializer
  with a regime-aware form. The shipped model charges one
  `bandwidth_bytes_per_second` at every payload, and the
  [A100 hardware envelope](../../examples/a100_hardware_envelope_v1/RESULTS.md)
  measured how wrong that is on real intra-node NVLink. Anchoring the intercept
  at the measured 8-byte floor and the slope at the 1-GiB algorithm bandwidth
  reproduces both anchors exactly and is optimistic everywhere between them, by
  50.8 percent at width 2 and 1 MiB and by 45.8 percent at width 4 and 2 MiB.
  The cause is identified: bus bandwidth is still climbing across that window,
  passing half its asymptote only at 2.45 MiB at width 2 and 8.24 MiB at width
  4, and reaching 90 percent of it only at 128 MiB. A high fit R-squared does
  not detect this, because the largest payloads dominate an ordinary least
  squares fit; the A100 fit scored 0.9997 while placing an 87.36 microsecond
  intercept where the measured floor is 9.11 microseconds. The identifying
  observable is measured completion time across the full payload decade range
  at a fixed width. Acceptance requires a form whose worst signed error over
  the measured sweep is at most 15 percent at both widths, an unchanged result
  at the two anchors, and a bypass that preserves the accepted single-slope
  artifacts exactly. This is now confirmed on two architectures. The
  [GH200 hardware envelope](../../examples/gh200_hardware_envelope_v1/RESULTS.md)
  froze the reproduction as a pre-run prediction with an explicit falsifier and
  both held: on a 4-GPU GH200 `NV6` mesh the same two-anchor model is
  optimistic at every payload between its anchors, worst at -48.1 percent at
  1 MiB and width 2 against the A100's -50.8 percent at the same point, and the
  same wide-window fit places a 56.44 microsecond intercept where the measured
  floor is 6.22 microseconds, a factor 9.07 against the A100's 9.59, at an
  R-squared of 0.99968. A defect that survives a change of link generation,
  link count, channel count and host architecture is a property of the model
  form, so this task needs no further hardware evidence to justify it.
  The first candidate replacement is landed and refuted. The
  [collective regime curve](../../examples/collective_regime_curve_v1/RESULTS.md)
  added `CollectiveBandwidthCurve`, a payload-indexed serialization bandwidth
  with geometric interpolation between measured anchors, and scored `16 of 20`
  against a frozen five-anchor rule and a 16-payload held-out split. It clears
  the bar at width 4 on both machines, at -11.86 and -9.95 percent, and misses
  it at width 2 on both, at -27.76 and -27.35 percent, in both cases at exactly
  1 MiB. The cause is identified and is itself a finding: measured
  serialization bandwidth is **not monotone in payload**. It dips 26 percent on
  the A100 and 22 percent on the GH200 at 1 MiB at width 2, and about 7 percent
  at 2 MiB at width 4, so any interpolation between anchors that straddle the
  dip predicts a faster collective than the hardware delivers. The dip has the
  shape of a protocol transition but this study did not instrument NCCL's
  selection, so that mechanism is a hypothesis. The next candidate must anchor
  at the transition rather than on a log-spaced grid, keep a held-out payload
  inside the dip so the check still measures generalization, and be frozen
  before its error is computed. The mechanism stays landed and inert: no
  shipped profile carries a curve, an uncurved width charges exactly the flat
  slope it always did, and no reported TTFT or TPOT moves.
  The [dense Merlin follow-up](../../examples/nccl_transition_v1/RESULTS.md)
  identifies the two-GPU mechanism through direct NCCL callbacks and fixed
  protocol interventions: Ring/LL changes to Ring/Simple between 576 and
  592 KiB on A100 and between 864 and 880 KiB on GH200, with eight channels
  on both sides. On the matched control intervals, fixing Ring/LL reduces the
  automatic 57.28 and 20.64 percent increases to 4.89 and 1.75 percent.
  Its 241-size grid also refutes extending the sparse A100 four-GPU pass to
  arbitrary intermediate payloads: the unchanged model misses the inherited
  timing median by 20.20 percent at 1552 KiB. The independent benchmark's
  worst four-GPU A100 error is 19.69 percent. Both GH200 four-GPU comparisons
  remain within 15 percent. These residuals are post-specified descriptive
  checks, with the earlier measurements and model left unchanged. The next
  candidate has measured protocol boundaries and channel-count changes to
  represent; this task stays open for its accuracy and bypass acceptance.
  The A100 timing methods fail their 10 percent or 2 microsecond agreement
  bound, so their boundaries remain separate in calibration. Launch-mode
  sensitivity supplies component evidence for COMP-44 without closing its
  host-cost identification or changing any reported token latency.
  The [protocol-work follow-up](../../examples/nccl_protocol_model_v1/RESULTS.md)
  adds a selectable Ring model with LL and LL128 data/flag occupancy, Simple
  synchronization and publication costs, source-derived channels and work
  rounds, and NCCL's own protocol-selection costs. The shaded software and
  timing-method envelope covers all 480 medians on another 60-size grid
  captured after the parameter lock. Each original GPU-event curve stays within 12.25 percent;
  four-GPU A100 still reaches 11.04 percent reference error and a 47.09 percent
  full band against the frozen 10 and 40 percent limits. Those limits and the
  existing full-range/anchor requirements keep this task open. The scoped
  256-KiB to 4-MiB model rejects unsupported shapes; its explicit absence
  preserves the earlier path. Enabled lower, central and upper profiles reach
  StepResult and live TTFT/TPOT: a controlled graph's token-time difference is
  exactly twice its collective-service difference. This is integration evidence,
  not end-to-end inference accuracy. A first independent candidate's coverage
  failure is retained; its data become development inputs only after a new
  expectations freeze, and no second-grid value sets the final band. The
  isolated A100 timing controls identify no general host-side cause, leaving
  COMP-44 open. TRAF-54 retains packet expansion and the physical timing
  authority; this analytic profile cannot run alongside a second peer-packet
  calendar. [Public reference controls](../../examples/nccl_protocol_model_v1/public_comparisons.md)
  distinguish vendor benchmark examples from comparable hardware evidence.
  The [source-derived FIFO plan](../design/nccl-channel-fifo-model.md), informed
  by the [article and primary-source review](../papers/nccl-channel-fifo-source-review.md),
  sets the next implementation and identification sequence. TRAF-54 supplies
  finite per-channel state and shared GPU resource service; this task validates
  their independently identified costs against new observations. Vary actual
  channel count, available streaming multiprocessors and LL/LL128/Simple
  separately, with source-faithful partial work and buffer-reuse controls.
  Previously inspected grids remain retrospective for the new candidate.
  Freeze the source, interventions and acceptance before implementation, then
  lock parameters before opening new validation. Preserve the 10-percent
  reference, 15-percent original-method and 40-percent full-band requirements,
  together with this task's inherited range, anchor and bypass obligations.
  Reproduce resolved intervention deltas within the plan's quantitative bound;
  a band that covers points without identifying those costs does not close it.
  The [channel-resource study](../../examples/nccl_channel_fifo_v1/RESULTS.md)
  makes the source path and original-graph metrics executable with declared
  costs. Its sensitivity matrix has nearly aligned polling/publication
  responses, so those terms still need independent primitive probes. The
  [identification capture](../../examples/nccl_channel_fifo_v1/hardware_expectations.md)
  keeps requested and realized channels separate; incomplete or unrealized
  controls cannot establish a causal service-cost contrast. The
  [Simple buffered-read study](../../examples/nccl_simple_read_v1/RESULTS.md)
  closes TRAF-93 so `connection_mode="buffered_read"` executes sender-local
  Simple FIFOs and gated peer reads on the retained calendar before fitting
  Ampere's default read-capable branch. TRAF-94 supplies independently
  identified costs; TRAF-54 remains the wider protocol integration task. No
  hardware bar changes.
  The completed [A100 identification](../../examples/nccl_channel_fifo_v1/HARDWARE_RESULTS.md)
  contains 1,398 five-repeat payload/control points. At 1 MiB and 32 active
  LL128 channels, an 8-to-32-SM green-context intervention reduces time from
  132.076 to 41.431 microseconds, resolving a resource effect while preserving
  the physical link hardware. The 420 unrealized channel-control points have
  no qualified fixed-request causal claim. GH200 timing completion remains
  queued on its original node; its partial prefix cannot be a complete curve.
- TRAF-16 (Precision; P1; L): preserve participant-local per-rank frontiers
  across graph-artifact and placement-subphase process boundaries. Current
  process quiescence strengthens 284 participant-local edges to artifact-wide
  order. Acceptance must compare raw per-rank starts and completions with the
  graph scope, move live JCT by the registered direction and magnitude, and
  retain the current supported artifact bytes and timing as the explicit off
  path.
- TRAF-23 (Precision; P1; L): measure per-rank completion frontiers on the
  VLLM-22 path. Capture dispatch and combine return, next-compute eligibility,
  final-logits completion and terminal `requests-visible` fan-in on a B100
  NVLink node and a 400 Gbit/s cross-node placement. Fit only identifiable
  latency and frontier terms, hold out at least one payload and step shape, and
  require registered held-out error bounds on those measured frontiers. Any
  one-edge perturbation criterion must be no larger than one measured target
  collective's service time; a whole-step reduction fraction is not an
  admissible minimum. The current source schedule and producer-disabled serial
  identities remain the exact off paths.
- TRAF-19 (Precision; P2; L): add a statistical flow-completion level
  beside the fluid and packet-level network models. Fit a completion-time
  distribution offline from packet-level runs over a declared topology,
  load and collective shape, then draw from it, so a large sweep keeps
  network side effects such as ECMP hash collisions, incast tails and
  link failures as a measured tail instead of deleting them by assuming
  an infinite pipe. The fit must carry its calibration envelope and be
  refused outside it, the draw must be seeded and reproducible, and the
  packet-level path stays the exact reference the fit is validated
  against. Acceptance compares fitted quantiles against held-out
  packet-level runs at registered accuracy, and states plainly that a
  marginal fit does not reproduce correlations it never observed.
- TRAF-56 (Precision; P1; M): calibrate the collective registration cost and
  the model choices around it. `DECLARED_NCCL_CHANNEL_REGISTRATION_COST` charges
  20,000,000 ps per `(communicator, generation, channel, buffer)` identity, and
  the ABI behind it establishes only that a registration entry point exists at
  the plugin seam and that one seam serves NCCL and RCCL. The surrogate being
  replaced is therefore larger than the constant: the once-per-identity
  charging rule, the per-buffer identity scope, the channel factor and the
  three-event re-registration set are declared model choices with no
  measurement behind them, and a calibration that fits the duration while
  leaving them assumed has calibrated the smaller half. `calibrated_cost_ps`
  already fails closed so no consumer can read the constant as measured. The
  identifying observable is the wall time between the plugin entering `regMr`
  for a buffer and the first collective on that buffer becoming eligible,
  captured at more than one buffer size and more than one channel count so the
  size and channel dependence the declared constant ignores is either measured
  or refuted, and repeated across a buffer reuse and a communicator rebuild so
  the once-per-identity rule is tested rather than assumed. Acceptance: a
  `calibrated` cost with its measurement named, held-out error reported against
  the capture, each surviving model choice restated as measured or explicitly
  retained as declared, the declared constant kept selectable for reproducing
  accepted runs, and a before-and-after TTFT delta on the
  `nccl_registration_v1` live cell. P1 because
  `examples/nccl_registration_v1` opts the registration on, which makes its
  calibration active-path precision.
- TRAF-65 (Precision; P1; L): identify and land the A100 NVLink3 packet
  service that replaces the active flat endpoint serializer. The
  [A100 hardware envelope](../../examples/a100_hardware_envelope_v1/RESULTS.md)
  measured 94.00 to 94.07 GB/s on every four-link ordered pair and
  281.65 GB/s under three-way fan-out, but those rates identify only an
  envelope. They do not identify packet boundaries, four-link bonding,
  request and response direction, finite credits, FIFO placement or
  head-of-line blocking. The current model therefore cannot say why the
  measured pair rate is within 0.13 percent of the candidate
  `100 * 256 / (256 + 16) = 94.1176 GB/s`, and it cannot distinguish that
  packet-overhead explanation from copy-engine coalescing. Run a dedicated
  study on one qualified four-A100-SXM4-80GB `NV4` Merlin node. Freeze the
  expectations-only commit before the harness and first timed run. Use a
  persistent SM peer-write producer, a dependent SM peer-read producer and a
  copy-engine reference, with NCCL send and receive as a protocol validation
  rather than as the packet-format authority. Each named parameter sweep below
  is one case. The frozen catalog has five corners with exactly 16 cases each:

  - **Packetization, `CORNER_NVPKT_001` through `CORNER_NVPKT_016`:** every
    payload byte from 1 through 512; candidate-boundary neighbours through
    4096; `256k+r` residuals; destination alignment; source alignment; access
    width; active warp lanes; lane-mask shape; address stride; fixed total
    bytes with varied message size; fixed message size with varied count;
    address reuse versus separation; peer-write length and alignment; peer-read
    length and alignment; copy-engine versus SM producers; and a seeded blind
    holdout of lengths, masks and alignments.
    Stable names in case order: `CORNER_NVPKT_001_payload_bytes`,
    `CORNER_NVPKT_002_candidate_boundaries`,
    `CORNER_NVPKT_003_256b_residuals`,
    `CORNER_NVPKT_004_destination_alignment`,
    `CORNER_NVPKT_005_source_alignment`, `CORNER_NVPKT_006_access_width`,
    `CORNER_NVPKT_007_active_warp_lanes`,
    `CORNER_NVPKT_008_lane_mask_shape`, `CORNER_NVPKT_009_address_stride`,
    `CORNER_NVPKT_010_fixed_total_bytes`,
    `CORNER_NVPKT_011_fixed_message_size`,
    `CORNER_NVPKT_012_address_reuse`, `CORNER_NVPKT_013_peer_write`,
    `CORNER_NVPKT_014_peer_read`, `CORNER_NVPKT_015_producer_comparison` and
    `CORNER_NVPKT_016_blind_holdout`.
  - **Bond and wire, `CORNER_NVBOND_017` through `CORNER_NVBOND_032`:** all
    ordered pairs; per-link balance; stream count; producer concurrency;
    bandwidth ramp; offered rate; burst length; source fan-out; destination
    fan-in envelope; symmetric bidirectional traffic; asymmetric
    bidirectional traffic; disjoint unidirectional pairs; disjoint
    bidirectional pairs; all ordered mesh flows; cold versus warm startup; and
    node-and-time repeatability.
    Stable names in case order: `CORNER_NVBOND_017_ordered_pair_matrix`,
    `CORNER_NVBOND_018_per_link_balance`, `CORNER_NVBOND_019_stream_count`,
    `CORNER_NVBOND_020_producer_concurrency`,
    `CORNER_NVBOND_021_bandwidth_ramp`, `CORNER_NVBOND_022_offered_rate`,
    `CORNER_NVBOND_023_burst_length`, `CORNER_NVBOND_024_source_fanout`,
    `CORNER_NVBOND_025_destination_fanin`,
    `CORNER_NVBOND_026_symmetric_bidirectional`,
    `CORNER_NVBOND_027_asymmetric_bidirectional`,
    `CORNER_NVBOND_028_disjoint_unidirectional`,
    `CORNER_NVBOND_029_disjoint_bidirectional`,
    `CORNER_NVBOND_030_full_mesh`, `CORNER_NVBOND_031_startup_state` and
    `CORNER_NVBOND_032_node_time_repeatability`.
  - **Incast and destination FIFO, `CORNER_NVINC_033` through
    `CORNER_NVINC_048`:** one-source baseline; two-source simultaneous incast;
    three-source simultaneous incast; fixed aggregate rate across fan-in;
    per-source offered rate; start skew; step-wise join and leave; burst depth;
    equal message sizes; unequal sizes; one elephant with two mice; two
    elephants with one mouse; push incast into distinct buffers; pull gather
    from three buffers; a hot destination region with a dispersed-address
    control; and a long fairness, tail and drain soak. A 3-to-1 `NV4` incast
    uses three distinct four-link bundles, so any shared limit is attributed
    first to destination ingress, its merge FIFO or memory acceptance, never
    to one contended wire.
    Stable names in case order: `CORNER_NVINC_033_one_source`,
    `CORNER_NVINC_034_two_source`, `CORNER_NVINC_035_three_source`,
    `CORNER_NVINC_036_fixed_aggregate_rate`,
    `CORNER_NVINC_037_per_source_rate`, `CORNER_NVINC_038_start_skew`,
    `CORNER_NVINC_039_join_leave`, `CORNER_NVINC_040_burst_depth`,
    `CORNER_NVINC_041_equal_message_size`,
    `CORNER_NVINC_042_unequal_message_size`,
    `CORNER_NVINC_043_one_elephant_two_mice`,
    `CORNER_NVINC_044_two_elephants_one_mouse`,
    `CORNER_NVINC_045_push_distinct_buffers`,
    `CORNER_NVINC_046_pull_gather`, `CORNER_NVINC_047_hot_destination` and
    `CORNER_NVINC_048_long_soak`.
  - **Credit depletion and return, `CORNER_NVCRD_049` through
    `CORNER_NVCRD_064`:** dependent round trip; outstanding-write sweeps at
    16, 32, 64, 128 and 256 bytes; outstanding reads; outstanding atomics;
    burst length at a fixed window; inter-message gap; inter-burst recovery
    gap; duty cycle; a predeclared adaptive zoom around the first 95-percent
    throughput knee; two streams on one pair; one source to two peers; and
    opposite directions on one pair.
    Stable names in case order: `CORNER_NVCRD_049_dependent_round_trip`,
    `CORNER_NVCRD_050_outstanding_write_16b`,
    `CORNER_NVCRD_051_outstanding_write_32b`,
    `CORNER_NVCRD_052_outstanding_write_64b`,
    `CORNER_NVCRD_053_outstanding_write_128b`,
    `CORNER_NVCRD_054_outstanding_write_256b`,
    `CORNER_NVCRD_055_outstanding_read`,
    `CORNER_NVCRD_056_outstanding_atomic`,
    `CORNER_NVCRD_057_burst_length`, `CORNER_NVCRD_058_inter_message_gap`,
    `CORNER_NVCRD_059_inter_burst_gap`, `CORNER_NVCRD_060_duty_cycle`,
    `CORNER_NVCRD_061_adaptive_knee_zoom`,
    `CORNER_NVCRD_062_two_streams_one_pair`,
    `CORNER_NVCRD_063_one_source_two_peers` and
    `CORNER_NVCRD_064_opposite_directions`.
  - **FIFO partition and head-of-line behavior, `CORNER_NVHOL_065` through
    `CORNER_NVHOL_080`:** small behind large; large behind small; separate
    streams on one pair; alternating sizes; a seeded bimodal mix; a latency
    flow under same-pair bulk; a latency flow under other-peer bulk from the
    same source; a latency flow under remote incast; write with write; read
    with read; read and write whose payloads use the same direction; read and
    write whose payloads use opposite directions; distinct memory regions; a
    shared-cache-line hotspot with a dispersed control; post-burst drain; and
    a seeded blind mixed soak.
    Stable names in case order: `CORNER_NVHOL_065_small_behind_large`,
    `CORNER_NVHOL_066_large_behind_small`,
    `CORNER_NVHOL_067_separate_streams`,
    `CORNER_NVHOL_068_alternating_sizes`, `CORNER_NVHOL_069_bimodal_mix`,
    `CORNER_NVHOL_070_same_pair_bulk`, `CORNER_NVHOL_071_other_peer_bulk`,
    `CORNER_NVHOL_072_remote_incast`, `CORNER_NVHOL_073_write_write`,
    `CORNER_NVHOL_074_read_read`,
    `CORNER_NVHOL_075_same_direction_read_write`,
    `CORNER_NVHOL_076_opposite_direction_read_write`,
    `CORNER_NVHOL_077_distinct_regions`,
    `CORNER_NVHOL_078_shared_cache_line`,
    `CORNER_NVHOL_079_post_burst_drain` and
    `CORNER_NVHOL_080_blind_mixed_soak`.

  Every case runs both isolated and in ordered continuous `corner_frame` mode;
  the complete catalog also runs once as `all_corners_frame`. Record logical
  bytes, per-link and per-direction raw and data counter deltas, batch time,
  issuer-local latency, completion and drain time, per-source rate, checksum,
  topology, clocks, competing processes and CRC, replay and recovery deltas.
  Repeat small operations until counter quantization is negligible, and never
  launch or synchronize once per message. Fatal guards are payload corruption,
  a non-`NV4` or fallback path, raw bytes below data bytes, a non-monotone
  counter, an unexplained nominal replay or error, a rate above 25 GB/s per
  physical link, 100 GB/s per ordered pair or 300 GB/s per GPU direction, and
  a measurement contaminated by throttling or another process. A fired guard
  voids the affected run rather than reducing a pass fraction.

  The live physical binding represents reverse credit and acknowledgement
  control as propagation plus explicitly declared processing. It does not
  allocate reverse control packet bytes or link occupancy. Identify any such
  occupancy from directional raw/data counter deltas and controlled contention
  before adding it to the candidate. A zero-byte control observation is a
  declared abstraction, never a measurement of an NVLink control encoding.

  Fit only what the observations identify: payload and overhead granularity,
  maximum packet payload, four directional serializers and their bond policy,
  an effective credit unit and window with return latency, per-link ingress
  FIFO service and any shared destination merge service. Exact undocumented
  virtual-channel counts, credit counts, buffer depths, bit fields and
  arbitration rules remain unnamed unless independent observables identify
  them. A fitted knee is reported as effective capacity, not promoted to a
  literal hardware register. Acceptance requires exact logical-byte and
  request/response conservation, packet-overhead steps within counter
  resolution, held-out throughput and completion error no larger than
  10 percent or 1 microsecond, whichever is larger, and the first saturation
  knee within one frozen sweep point. The resulting structural model keeps
  packetization, credits, FIFO visits and wire serialization explicit, then
  reaches the supported TRAF-45 and TRAF-54 path so a registered contention
  cell changes TTFT or TPOT in the frozen direction. The analytic path and any
  uncalibrated architecture remain exact selectable bypasses. Capture alone is
  component evidence and does not close this task. The handoff is explicitly
  two-phase rather than a completion cycle: the hardware run publishes a
  versioned `candidate` profile and conformance fixtures while TRAF-65 remains
  open; TRAF-45 and TRAF-54 consume that candidate without waiting for this
  task to close; the live held-out result promotes it to `calibrated` and closes
  TRAF-65. No downstream task depends on TRAF-65 being closed.

  Local-arm progress on 2026-08-26 does not close this entry. The final
  expectations-only commit is `d74b123`, with SHA-256
  `212a7a26f54e444c9b18f1e528bd0d00b5a28e4f9e005b0dc137f477ad642571`.
  The GPU-free arm compiled the three-producer mock harness and completed all
  86 resumable cells: 80 isolated, five ordered `corner_frame` and one
  `all_corners_frame`, totaling 14,035 rows whose manifests verify. Those rows
  carry no measurement claim. The additive htsim candidate composes separate
  TX, switch and RX modules, makes the A100 direct-mesh switch an exact
  pass-through, and returns the caller's analytic result by object identity
  when no candidate is selected. Its comparison uses only the already
  published 94.00 to 94.07 GB/s ordered-pair and 281.65 GB/s fan-out envelope
  rows. The 80-case on-silicon campaign remains this entry's own resumable
  remainder, so reserved IDs TRAF-67 and TRAF-68 are not consumed. Maintenance
  reservation `SD26082026` holds every Merlin GPU node down until
  `2026-08-28T06:30`; the exact digest-pinned staging, pending-index and
  `sbatch` commands are in the
  [TRAF-65 resume record](../../examples/a100_nvlink_packet_v1/RESUME.md).

  The on-silicon remainder executed early after the integrator verified on
  2026-08-27 that reservation `SD26082026` had lifted and the A100 partitions
  were visible in mixed and allocated states. Merlin job `198968` ran the exact
  frozen head on one exclusive `NV4` node with the registered `%1` pacing. All
  86 cells completed on `gpu105`, all 14,035 rows and manifests verify, every
  scheduler task exited `0:0`, no stop record exists, and the post-run pending
  set is empty. The written maintenance date and its verified early
  supersession are both retained in the resume record.

  The literal score is
  [COMPLETE_VOID_86_OF_86](../../examples/a100_nvlink_packet_v1/RESULTS.md),
  not a calibration. The hardware row schema records elapsed time but no
  observed per-row raw/data, link, direction, replay, recovery or error
  deltas. Its checksum is a point-id hash rather than a destination-byte
  comparison, it derives `candidate_packet_count` and `candidate_raw_bytes`
  from the hypothesis, it parses but does not apply access width, lane mask,
  stream count, outstanding window, burst length, gap or offered rate in the
  hardware path, and the copy-engine loop enqueues once per message. Five
  frozen fatal guards are therefore undecidable and the completed timings are
  void for promotion. The visible rate reductions refute the capture
  procedure's three scored bond bands and all 16 incast bands, not the physical
  NVLink constants. Packet overhead versus copy-engine coalescing remains
  unidentifiable; every TX and RX parameter remains declared and unmeasured;
  the A100 pass-through switch stands as a structural direct-mesh invariant,
  not a hardware measurement. The candidate profile stays `candidate` with no
  parameter value changed, and TRAF-65 stays OPEN.

  TRAF-70 replaced that void identification capture without changing the
  TRAF-65 expectations. The corrected expectations-only freeze is SHA-256
  `f0ab026e054873a56614af63ab3a7ae3219dc0b045423808cb41522910fa6da6`.
  Merlin jobs `199957` and `199960` completed all 86 cells and 11,542 rows on
  one qualified exclusive `NV4` node; every accepted task exited `0:0`, the
  pending set is empty, and the producer binary has one verified digest. The
  [corrected score](../../examples/a100_nvlink_packet_v2/RESULTS.md) is
  `COMPLETE_VALID_86_OF_86`. All ten fatal guards are decidable passes, every
  result-row throttle verdict is `CLEAR`, and observations never consume
  candidate-derived packet fields.

  The frozen rules identify an effective TX endpoint egress rate of
  `160795737454` bytes per second and an effective RX ingress rate of
  `207101921876` bytes per second, refuting and replacing the two 300 GB/s
  candidates. They confirm the existing request and response direction,
  `extent_sequence` reassembly and `per_extent` delivery with measured
  rule-specific evidence. The packet size and header, link count and rate,
  bond policy, effective credits, RX buffer and return latency, and queue scope
  remain inconclusive declared candidates. The direct-mesh switch remains
  structural. The pre-score profile is preserved at its original
  `899712c4...e354f` digest; the live profile moved only after the score was
  committed and now exposes parameter-specific evidence. The flow-dynamics
  gate is `OPEN`. TRAF-65 remains open for its separately required live
  held-out integration result.
  This entry was registered as TRAF-73 and renumbered to TRAF-74 by the
  integrator at merge time, because a concurrently dispatched study
  claimed the same identifier; the study's own frozen artifacts keep the
  original string so their digests stay intact.

- TRAF-73 (Precision; P1; M): identify the effective NVLink credit window,
  credit-pool scope and downstream incast arbitration on the qualified NV4
  node. The surrogate being replaced is the pair-keyed credit ledger plus an
  undocumented scheduling choice. Public documents establish credit flow
  control and multiple virtual-channel classes, but not the A100 allocation
  scope or quantum. The aligned authority separates variable flit occupancy
  from the unchanged 256-credit and 272-byte accounting candidates, names the
  active virtual channel and keys candidate pools by link, destination and
  virtual channel. It does not claim a physical virtual-channel count.
  Release-aware round robin is the declared NV4 receiver baseline candidate;
  static interleave and greedy capture are explicit alternatives. TRAF-73
  measures among those candidates on the aligned structure.

  The expectations-only specification is
  [nvlink_credit_arbitration_v1](../../examples/nvlink_credit_arbitration_v1/expectations.md).
  H1 sweeps 31 payload sizes from 4 KiB through 8 MiB on every directed NV4
  pair and zooms around the 262,144-byte payload counterpart of the four-link
  candidate window. A repeated persistent latency break identifies an
  effective window and return delay; no break is inconclusive because the
  declared return is shorter than one link's window serialization. H2 repeats
  the zoom with one, two and three senders into receiver 3. Stable per-sender
  knees with aggregate outstanding bytes proportional to sender count support
  per-link pools; knees divided by sender count with constant aggregate bytes
  support a shared pool. H3 uses 500 ms steady streams at raw offers 100, 60
  and 60 GB/s and rotates the greedy source. Small senders at their offered
  rates with the greedy sender receiving the remainder support fair
  arbitration; a greedy sender at least 95 GB/s with a small sender below
  57 GB/s supports greedy capture; equal 57 to 63 GB/s shares with unused
  receiver service support static non-borrowing interleave.

  Before hardware runs, publish all three simulation arms at degrees 2, 3, 4,
  8 and 16, labeling 4, 8 and 16 as simulated mesh extrapolations with no NV4
  counterpart. Acceptance for the implementation slice is full-suite green,
  exact logical and wire conservation, the expected directional separation,
  the scored candidate profile unchanged, and all 89 files in the merged
  packet, flow and comparison studies byte-identical. Acceptance for closure
  is a nonvoid hardware classification under the frozen rules, including an
  honest inconclusive result with no promotion. Until then all credit numbers
  and arbitration policies remain declared candidates and TRAF-73 stays open.

  The simulation slice is complete: all 15 policy and degree instances pass
  their frozen per-source share bands, all 105 fatal guards pass, the candidate
  profile is unchanged, and the 89-file merged-study preservation lock is
  byte-identical. The first run retained two false aggregate refutations
  because its aggregate quantization bound allowed one packet for a sum over
  16 sources. The post-specified correction multiplies that already frozen
  per-source packet bound by degree; workloads, windows, per-source results and
  expectations remain unchanged. H1, H2 and H3 are registered but not run, so
  no candidate value or policy is promoted and TRAF-73 remains open.

- TRAF-89 (Precision; P2; S): account for the one-nanosecond `calc 0` joins in
  the exact standalone ring oracle. The collective width tail study's eight
  standalone ring points and four rate relations miss their zero-tolerance
  prediction by exactly `(2W-3)` ns (13,000; 29,000; 61,000; 125,000 ps at
  widths 8 to 64), because exact-frontier rendering inserts one `calc 0` join
  per inter-round boundary and the pinned backend executes each as 1 ns. The
  supported sink runs rounds as ordered artifacts and agrees exactly.
  Acceptance: a re-frozen oracle that names the join term matches all twelve
  rows at 0 ps, and no backend timing changes.

- TRAF-88 (Precision; P1; L): qualify a physically scoped live pipeline
  contention penalty after the all-depth hypothesis is refuted. The valid
  [queue study](../../examples/pp_rail_contention_v2/RESULTS.md) completes all
  96 executions, establishes independent expert DATA service ahead at depths
  two, four and eight, and preserves 24 exact trace pairs plus 48 historical
  completion controls. Its fixed receiver window removes the old unloaded
  spine-count confound. The two-stage request gains 0 ps because later arrival
  reduces holding exactly; four- and eight-stage requests gain 2540.681 and
  2540.064 microseconds through shared-buffer loss, physical retries and ordered
  delivery. The successful critical retries use fresh expected-arrival release,
  so actual-arrival selection is not necessary for every network-induced
  penalty. This mixed result does not satisfy the frozen all-instance bar.
  HTSIM-40/41 recovery, complete phase evidence, read-only packet/queue traces
  and receiver-window separation are completed prerequisites, not residual work.
  The 72-execution [arrival study](../../examples/pp_arrival_regimes_v1/RESULTS.md)
  is void: eight loaded ideal controls refute its shift-invariant oracle, and
  the four-stage, 80-nanosecond case refutes the assumption that every critical
  original is fabric-dropped. It reaches the receiver 2,289,520 ps too late
  instead. Four additional recorded rail guard failures compare changing
  renderer tags; their physical timing is exact and the future comparator is
  corrected with explicitly post-specified checks. The retained run is never
  rescored. The next qualification must freeze a calendar-aware ideal oracle
  and a receiver-admission hypothesis before new implementation or execution.
  It must prospectively identify its load, pipeline arrival and recovery
  regime and its expected direction and quantitative band,
  then connect observed source, receiver and ordering dependencies to positive
  hop and request changes within that declared scope. Preserve the measured
  two-stage absorption and deeper recovery cases as regressions; do not tune
  their window or rescore them to manufacture an all-depth result. Exact ideal,
  full-bisection, trace-disabled and phase/receiver byte-floor guards remain
  mandatory. Per-visit queue-work sums and whole-phase cut bytes cannot supply
  an additive request penalty. Source eligibility and recursively selected
  competing switch dependencies remain outside the delivered trace's scope;
  any attribution that needs them must add authoritative observations. The
  original contention study remains void. TRAF-8 retains captured stages,
  microbatches and general serving metrics. BACK-38 supplies persistent
  physical execution within a checked step; BRIDGE-2 owns cross-step state.
- TRAF-97 (Precision; P2; M): what a step with a declared form still leaves out.
  No path renders the allreduce after the embedding or the gather of the logits.
  Under the `norm-region` form every rank normalizes only its share of the
  tokens, but the computation is still charged in full; the compiler pass of
  vLLM that `PassConfig.enable_sp` turns on is this form, and the adapter does
  not derive it. And the eager DeepSeek layer of vLLM 0.27.1 recognizes a split
  step by its shape, which fails for a step of one token, while the
  `decoder-layer` form gathers at every size. Each part needs its own closed form
  and an exact path without it.
- TRAF-98 (Precision; P1; M): the reducing all-to-all of engines with a
  tensor-parallel width above 1. The models that split their tokens
  (`SEQUENCE_PARALLELISM_BY_ARCHITECTURE`) do so beside the reducing backends of
  vLLM as well: every rank of an engine dispatches `1 / width` of the tokens, and
  the outputs are gathered over the tensor-parallel group. The present render
  sends all tokens of the engine from its first rank and has no gather. For two
  engines with 512 tokens each at 400 Gbit/s, one layer's exchange takes 1.85
  times as long as the split one at width 2 and 3.25 times at width 4
  ([observed beside the study](../../examples/declared_collective_forms_v1/RESULTS.md)).
  Allow `expert-block` and `decoder-layer` beside `all-to-all`, which the form
  refuses today, and let the adapter bind them. The calls of the pinned model
  code and closed forms at 0 ps are the checks, and a group without a form keeps
  the present render byte for byte.

### Completeness

- TRAF-95 (Completeness; P2; L): data-parallel engines that schedule different
  numbers of tokens. The all-gather exchange takes all engines to be equal. As
  soon as they differ, vLLM replaces the allgather by one broadcast per engine
  and the reduce-scatter by one reduction per engine, and an idle engine still
  runs a batch of one token. Acceptance needs a token count per engine on the
  form, those two shapes with their own byte and time checks, computation per
  engine, and byte-identical output for equal counts. The ring rule of today
  cannot simply be given unequal slices: with them, a ring in which a round waits
  only for the previous receive is up to 2.18 times slower than one that also
  waits for its previous send. The gathers and scatters of a collective trace
  refuse unequal counts for the same reason.
- TRAF-96 (Completeness; P2; L): inputs that a step with all-gathers refuses:
  captured routing; `uniform_tokens_per_rank`; `moe_layer_split` and
  `routed_compute`; observed schedules; a graph without its collective plan; the
  calibrated fixed-cost, completion and registration models; and the packet-level
  node network. Each of them needs a definition for groups that run side by side.
  Until it has one, the refusal is the path to preserve. The refusal of sequence
  parallelism beside a reducing all-to-all names this entry too; TRAF-98 owns it.
- TRAF-102 (Completeness; P2; S): split the compute around the exchange in a stack
  with dense layers. `MoeLayerComputeSplit` gives every layer the four stages of a
  routed one, so the direct rendering and the step lowerer refuse it for such dims.
  A dense layer needs one duration of its own, before its two reductions. A shared
  expert is no obstacle, because the split has a stage for it and the dims keep its
  reduction. Acceptance needs mixed stacks whose steps equal the sum of the stages
  and the rounds of each layer in all three orderings, and byte-identical results
  for stacks that are routed throughout.
- TRAF-35 (Completeness; P2; M): represent an expert-parallel group that
  still tensor-shards the expert weights, i.e. `moe_tp` above 1. `ModelDims`
  has no field for that width, so a declared expert-parallel group is taken to
  mean `moe_tp` equal to 1, which is the only shape either adapter produces
  today: the vLLM geometry sets `moe_tp_size` to 1 whenever expert
  parallelism is in use, and the SGLang reader refuses anything but
  TP = EP = MoE-DP = 1. A `moe_tp` above 1 needs a third reduction site, an
  allreduce of the expert output over the `moe_tp` subgroup sitting between
  dispatch and combine, which no current path renders. Acceptance requires the
  subgroup membership on the dims or the group inputs, that rendered subgroup
  allreduce, and byte-identical `moe_tp` equal to 1 and dense renders as the
  off path.
- TRAF-100 (Completeness; P2; M): select the fixed-cost arm of a collective by
  its locality. One envelope serves every collective of a step, so a placement
  in which the all-reduces stay inside a node and the exchanges between engines
  leave it charges both with intra-node costs or both with cross-node costs.
  Acceptance needs one selection that names an envelope for local and one for
  crossing collectives, a ledger entry that says which of them was charged, and
  a mixed-placement study with a closed form for every arm pair. The off path is
  the single envelope of today, byte for byte.
- TRAF-103 (Completeness; P2; M): carry KV transfers through the packet network.
  `CoarseDeviceRuntime` sends the blocks of a `TRANSFER` through the network card of
  their rank at a flat rate. `render_serial_execution_graph_goal`, and with it
  `HtsimStepSink` and the co-simulation, refuses a graph with any KV operation, so a
  transfer cannot meet the collectives of a step in a switch. The packet handoff between
  prefill and decode nodes has a path of its own. Acceptance needs one message for
  each transfer to another node, with its bytes and its place in the dependency
  order, a transfer alone that takes the time of an all-to-all with this one pair, a
  transfer and a collective that share a port, a stated rule for the KV operations
  that stay on the GPU or the host, and byte-identical GOAL for graphs without KV
  operations. The refusal is the path to preserve until then.
- TRAF-101 (Completeness; P2; L): let the remaining options of the step sink take
  artifacts that overlap. With `artifact_order="dependencies"` the sink refuses
  retained peer packets, the dependency cross-check, the registration charge, the
  packet breakdown, the bottleneck report and one GOAL rank per network card, and
  independent engines refuse such a sink. Each of them adds up a step from one
  sequence of artifacts, which does not describe artifacts that run at the same
  time. Acceptance takes each option on a graph with overlapping artifacts: its
  parts add up to the longest chain at `0 ps`, `causal-levels` keeps today's bytes,
  and every option that is not done stays refused.
- TRAF-44 (Completeness; P1; M): add a selectable A100-scoped intra-node
  collective profile so an A100 study stops borrowing B200 numbers. The only
  calibrated local profile today is `b200-nccl-2.27-local-v1`, fitted from a
  published third-party capture of hardware this project cannot reach. The
  [A100 hardware envelope](../../examples/a100_hardware_envelope_v1/RESULTS.md)
  measured the equivalent first-party numbers on a 4-GPU A100-SXM4-80GB `NV4`
  mesh under NCCL 2.31.2: per-collective latency floors of 9,113,600 ps at
  width 2 and 12,953,600 ps at width 4, and an asymptotic all-reduce algorithm
  bandwidth of 72,774,312,725 and 141,927,693,992 bytes/s. The width-4
  intercept sits close to the B200 profile's 15,745,167 ps, so intercepts
  transfer between NVLink generations far better than slopes do. The new
  profile must carry its own provenance record, declare a validity window that
  states where its bandwidth term holds rather than implying one slope
  everywhere, and refuse widths it did not measure, which here excludes width
  8. This is P1 since 2026-09-09 because TRAF-92 selects the Merlin direct-mesh
  arm; it supplies no eight-A100 NVSwitch calibration. Land it after or
  together with TRAF-43, since adding a second
  single-slope profile would propagate the mid-range error that task exists to
  remove. Acceptance requires the new arm to be an explicit selection whose
  absence preserves every accepted artifact byte for byte.

  A second first-party profile is now also available and belongs in the same
  change. The
  [GH200 hardware envelope](../../examples/gh200_hardware_envelope_v1/RESULTS.md)
  measured latency floors of 6,220,800 ps at width 2 and 8,457,600 ps at width
  4, with asymptotic all-reduce algorithm bandwidths of 115,151,100,868 and
  224,623,611,127 bytes/s, on a 4-GPU GH200 120GB `NV6` mesh. Landing both
  profiles together is what makes the selection meaningful, because the pair
  demonstrates what a single profile cannot: ring efficiency against a GPU's
  own link ceiling is 71.0 percent on Ampere and 74.9 percent on Hopper, 3.9
  percentage points apart, while the ceiling itself moves by exactly 1.5 times,
  from 300 to 450 GB/s. The transferable quantity is much closer to the
  efficiency than to the bandwidth. Use the payload rate of 25 GB/s per NVLink
  link per direction on both generations: `nvidia-smi nvlink -s` reports 25 for
  NVLink3 but the 26.5625 GB/s raw signalling rate for NVLink4, and taking that
  report at face value overstates a Hopper ceiling by 6.25 percent.

- TRAF-26 (Completeness; P2; L): extend the isolated one-engine routed-step
  projection to a full DP times EP group population. Each peer engine must
  carry an explicit captured workload or a reproducible independently sampled
  workload, and its routing must be independently observed or sampled.
  Replaying one engine's routing table on every peer is forbidden because it
  manufactures correlated hot-expert incast. The MiniMax study's explicit
  uniform token count per rank is a controlled symmetric surrogate, not an
  independently routed workload, so it does not close this entry. Acceptance
  compares group bytes, peak egress, incast fan-in, TTFT and TPOT against a
  multi-engine capture, while selecting the isolated mode preserves every
  accepted TRAF-25 byte, timestamp and completion order exactly.

- TRAF-54 (Completeness; P1; L): land the packetized NCCL and RCCL collective
  protocol layer over the GPU ports. The opt-in buffered Ring float32
  source slice executes LL, LL128 and Simple (`connection_mode` in
  `("buffered", "buffered_read")`) on two/four-rank direct meshes
  through `PeerPacketConfig.nccl` and the retained physical calendar. Its
  declared GPU costs are uncalibrated. The
  [channel execution study](../../examples/nccl_channel_fifo_v1/RESULTS.md)
  and [Simple buffered-read study](../../examples/nccl_simple_read_v1/RESULTS.md)
  check partial-warp stores, sender-local Simple FIFOs with gated peer-read
  request/owner-memory/response ordering (TRAF-93 closed), shared connection
  sequences, finite SM residency, source progress, and the original graph's
  token metrics. Hardware
  identification follows the separately frozen
  [Merlin control matrix](../../examples/nccl_channel_fifo_v1/hardware_expectations.md).
  Hardware qualification and the wider source paths follow the
  [source-derived channel FIFO plan](../design/nccl-channel-fifo-model.md).
  The aggregate surrogate remains the exact bypass. The enabled source path
  replaces its maximum-channel operator with per-channel first-in, first-out
  (FIFO) progress and shared GPU service. Complete qualification of persistent
  communicator/channel/directed-connection state,
  eight-slot sequence and reuse accounting, LL/LL128 readiness flags, Simple
  progress counters shared across protocol switches on the same connection,
  partial channel and active-lane work, and the source's
  conditional polling, barrier, fence and publication operations. LL and LL128
  also have buffer-reuse gates; do not add an unconditional round trip or a
  separately launched polling kernel.
  Pin the actual NCCL version and connection branches. The zero-time
  `simllm.compute.nccl_stack` name skeleton remains an observation projection;
  it does not become another timing authority. Extend the existing
  `NvlinkCausalEngine` admission and completion seam so each source operation
  releases its successors on the same retained calendar. Keep logical channels,
  physical link/path identities and hardware virtual channels separate.
  The closed TRAF-45 supplies live physical packet service; reuse that leg,
  COMP-40's port events and BACK-48's port-kind-independent vocabulary.
  Required peer-read or control request/response behavior must reach this
  retained path before a source branch that uses it qualifies.
  Model finite streaming-multiprocessor residency and shared memory/link
  resource service. Fit startup, work, polling and synchronization using
  independent source-faithful channel, resource, protocol and receiver-delay
  interventions, not payload-specific offsets. TRAF-43 owns the measured
  accuracy, interval and intervention-delta bars; COMP-44 owns host initiation.
  TRAF-65's candidate A100 profile remains scoped by its evidence, and
  TRAF-73/TRAF-86 retain unidentified transport parameters. Captured geometry
  and byte/control transitions are separate fatal guards from timing accuracy.
  Source instruction groups remain declared service units until independent
  instruction, memory, polling and publication probes identify their costs.
  TRAF-93 closed buffered Simple read placement (`connection_mode="buffered_read"`);
  TRAF-94 owns standardized primitive cost identification. Registered/direct-read,
  proxy and switched branches reject explicitly. The pinned source selects
  sender-side Simple buffers on direct Ampere NVLink by default, and its
  physical read request, owner-memory service and response dependencies are now
  executable before fitting A100 Simple. Per-channel Ring permutations, separate
  per-SM shared-memory service, minimum allocated block warps and source-to-
  packet identity joins are executable. Actual source traces, selected buffer
  placement, channel partitions and binary resource footprints still require
  the separate diagnostic qualification.
  GPU-plus-packet critical-path report composition remains required; the
  generic packet-only breakdown rejects this selection and protocol resource
  visits remain additive work observations. Do not infer hardware accuracy or
  pure barrier/fence latency from passing source-state and token-metric checks.
  Acceptance: source-conformant FIFO transitions, no overwrite or early reuse,
  exact useful and protocol-byte accounting, and collective completion after
  every required output visibility and kernel dependency. The last payload
  packet alone does not establish completion. Propagate the resulting time
  through `CompletionEvent`, `StepResult`, time to first token and time per
  output token with an original-graph sanity study. Charge no aggregate
  collective time when structural execution owns completion. The explicit
  analytic bypass preserves every accepted `nvlink_locality_v1`,
  `mixed_attribution_v1` and `nccl_registration_v1` artifact, as well as the
  existing analytic protocol profile, byte-identically.
  The hardware identification can proceed before the full software path is
  integrated, under its own expectations freeze; component evidence alone
  cannot close this task. TRAF-92 consumes the qualified path for one-node
  tensor-parallel and balanced/skewed expert-parallel workloads on PLACE-6's
  captured topology. BACK-74 extends native switch ownership only for switched
  systems; the retained BACK-73 reporter supplies critical-path attribution.
  Wider collective and RCCL protocol support remain in this entry until
  source-specific conformance and live acceptance hold. Unimplemented selected
  branches reject explicitly and keep the analytic off path available.
  Replace the interim constant-completion section when that wider scope lands;
  the first Ring implementation does not close the entire task.
- TRAF-55 (Completeness; P2; M): make the registration handshake port traffic.
  `CollectiveRegistrationLedger` charges a declared constant that no packet
  carries, so a registration is invisible to every port, occupies no link and
  contends with nothing. Model the handshake as what it is, the descriptor and
  completion exchange a plugin performs when it registers a buffer with a
  device, emitted through the same port the registered channel will use and
  carrying its own extent and attempt identity. Scope boundary: BACK-47 owns
  the device-facing emission contract at the plugin seam and this task owns
  only the collective-protocol side of it, i.e. which registrations happen, in
  what order, on which channel. Acceptance: a registration's cost is the
  completion time of its own port traffic rather than a configuration constant,
  the declared-constant path stays selectable and byte-identical, the three
  re-registration events each produce their own observable exchange, and
  TRAF-56's calibration target moves from a constant to a per-size model.
  Trigger: TRAF-54 binds channels to ports and BACK-47 lands the seam emission
  contract.
- TRAF-57 (Completeness; P2; L): make the collective path port-kind
  independent across NVLink, xGMI and UALink. The registration model, the
  channel plan and the chunk expansion all currently assume one intra-node
  medium and name it NVLink, in the medium label, in the declared bandwidth
  default and in the fixed-cost envelope claims. A collective whose channels
  run over xGMI or UALink ports must be expressible without a second code path
  and without a port-kind switch in any consumer. Scope boundary: the port-kind
  taxonomy itself belongs to the compute module and BACK-48 owns making the
  packet vocabulary reachable from a non-wire port; this task owns the
  collective layer's use of them, including which per-port capability a
  collective channel may require and how a request for an unavailable one is
  refused. Acceptance: one collective plan runs unchanged over all three port
  kinds, a capability a port cannot honor is rejected before any state mutation
  rather than silently ignored, the medium labels a run publishes name the port
  kind that actually carried the traffic, and every accepted NVLink-only
  artifact stays byte-identical. Trigger: BACK-48 lands the
  port-kind-independent vocabulary and the compute-side port taxonomy carries a
  UALink row.
- TRAF-58 (Completeness; P2; M): give collective registration one gate and one
  authority. Two registration states exist today and agree only by convention.
  `CollectiveRegistrationLedger` keys
  `(communicator, generation, channel, buffer)` and owns the charge, while
  `simllm.compute.nccl_stack`'s `require_buffer_registration` gate keeps a
  separate per-communicator `registered_buffers` map that carries no
  generation, is never invalidated by a rebuild, and is never consulted by the
  live chain. A run can therefore satisfy the seam gate and pay nothing, or pay
  and fail the seam gate, with nothing detecting either. Make the ledger the
  sole authority and the seam a read-only projection joined by the same
  identity, so the gate refuses exactly the collectives the ledger has not
  charged. Acceptance: one identity type serves both, a rebuild invalidates the
  seam gate as well as the ledger, a gated collective that the ledger has not
  charged is refused, and both the ungated seam path and the disabled ledger
  path stay byte-identical, including every accepted `nccl_stack_v1` sequence
  and every `nccl_registration_v1` artifact. Trigger: any study that opts the
  seam gate and the live charge in at once, which none does today.
  Folded here 2026-09-07: TRAF-59 (selecting `dependency_cross_check` together
  with `collective_registration` must either subtract the semantic
  registration term before comparing or be refused before the workdir exists,
  with the accepted cross-check artifacts byte-identical) and TRAF-60 (the
  ledger total and the published `StepCollectiveRegistrationOutcome` values
  agree after any prefix of a prepared persistent-sink batch is consumed, with
  the serial sink byte-identical). Both acceptance clauses are kept.

- TRAF-8 (Completeness; P1; L): capture pipeline-stage attribution from serving
  adapters and connect concurrent pipeline microbatches to packet-backed
  completion events and request TTFT/TPOT metrics. The declared forward slice
  uses `PipelineStepLowerer` to compose existing stage graphs and
  `step_pp_activations` to send the full new-token activation from each
  stage's last rank to the next stage's first rank. Width one delegates to the
  original lowerer with byte-identical graph, GOAL and runtime evidence.
  Multi-rank stage barriers retain whole-operation dependencies; a fully
  concurrent packet runtime must preserve them without serializing unrelated
  expert traffic. The [rail study](../../examples/pp_rail_topology_v1/RESULTS.md)
  supplies packet-flow evidence and separate coarse-runtime request-metric
  reachability, not calibrated serving closure. Acceptance needs captured
  stage and microbatch identities, exact forward-byte conservation and
  receive-before-compute ordering, packet completions reaching TTFT/TPOT, and
  unchanged disabled-path artifacts and metrics. PLACE-1 owns general fabric
  discovery beyond the two fixed 64-endpoint manifest variants.
  P1 since 2026-09-07: TRAF-88 is the first consumer; the declared forward
  slice above landed with the pipeline rail topology study and the width-one
  identity path is tested.
