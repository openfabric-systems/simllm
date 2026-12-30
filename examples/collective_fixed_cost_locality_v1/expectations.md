# Pre-Registered Expectations: Locality-Aware Collective Fixed Cost and Per-Collective Evidence Attribution (`TRAF-42`)

- **Study ID:** `collective_fixed_cost_locality_v1`
- **Task closed:** `TRAF-42` (`Completeness; P1; M`)
- **Calibration claim:** `false` (`calibration_claim: false`; this study closes the fixed-cost and evidence-attribution record surface without claiming a new silicon measurement; `TRAF-39` retains capturing an `ALL-TO-ALLV` intercept of its own).

## Motivation and Problem Statement

`examples/sglang_composed_deployment_v1` exposed two consequences of one root cause on the collective fixed-cost surface:

1. `CollectiveLatencyProfile.realized_fixed_cost_ps` and `CollectiveFixedCostEnvelope.realized_bracket_ps` added `propagation_reference_ps` (`2,000,000 ps`) unconditionally. As a result, `intra-node-fixed-cost-v1` published `[2,000,000, 32,128,029] ps` at width `8` even on an all-intra-node NVLink step that invokes no fabric backend (`0` `htsim_rnic` runs) and actually realizes `[0, 30,128,029] ps`. On local NVLink, the `off` and `lower` arms carry `0 ps` physical fixed-cost floor (only endpoint serialization).
2. Point-of-use evidence attribution (`applied_evidence_class`) was reported only once per envelope arm rather than per executed collective. An intra-node `TP=8 + reducing-EP=8` MoE step charges `b200-nccl-2.27-local-v1` (`30,128,029 ps` at width `8`) to `24` intra-node NVLink `("all-reduce", "ring")` collectives at their captured operation and interconnect (`723,072,696 ps`, `calibrated`) and to `48` pairwise `("all-to-allv", "pairwise")` collectives by operation-shape transfer (`1,446,145,392 ps`, `transferred-at-use`), forcing the record to collapse the entire step under a single conservative `"transferred-at-use"` label.

## Swept Parameters

1. **Placement / Locality Topology (`4` topologies):**
   - `all_intra_nvlink`: `8` GPUs on `1` node (`tp_ranks=(0..7)`, `ep_ranks=(0..7)`, `crosses_fabric=False` on all collectives, `0` fabric runs).
   - `mixed_aabb_node_local_even`: `4` GPUs across `2` nodes (`("a", "a", "b", "b")`, `tp_ranks == ep_ranks == (0, 1, 2, 3)`) with the `BACK-43` `node-local-even` Granite routing capture so `24` even-layer `all-to-allv` collectives stay intra-node on `node-a` (`crosses_fabric=False`) while `48` collectives (`24` odd-layer `all-to-allv`s + `24` `tp-attention` ring `all-reduce`s) cross the fabric (`crosses_fabric=True`, `168` fabric runs).
   - `cross_2node_tp4_ep4`: `4` GPUs across `2` nodes (`("a", "a", "b", "b")`, `tp_ranks == ep_ranks == (0, 1, 2, 3)`, uniform routing) where all `72` collectives cross the inter-node fabric (`crosses_fabric=True`, `192` fabric runs).
   - `all_remote_compat`: `8` ranks with `placement_manifest=None` (`tp_ranks=(0,)`, `ep_ranks=(0..7)`, `crosses_fabric=True` on all `48` MoE collectives, `48` fabric runs).
2. **Operation Mix (`2` 24-layer model geometries, `dtype_bytes=2`):**
   - `dense_tp`: `48` `("all-reduce", "ring")` collectives per step.
   - `moe_reducing_ep`: Granite-shaped 24-layer MoE (`num_experts=32, top_k=8`), emitting `24` attention `("all-reduce", "ring")` + `48` MoE `("all-to-allv", "pairwise")` = `72` collectives when `tp_world > 1`, and `48` MoE `("all-to-allv", "pairwise")` collectives when `tp_world == 1`.
3. **Envelope & Profile Selection (`6` selections) and Fabric Rate (`{400, 200}` Gbit/s on mixed-locality cells):**
   - `intra-off`, `intra-lower`, `intra-upper` (`intra-node-fixed-cost-v1`)
   - `cross-lower`, `cross-upper` (`cross-node-fixed-cost-provisional-v1`)
   - `bare-b200-local` (`collective_latency_profile="b200-nccl-2.27-local-v1"`)

## Frozen Exact Oracles (`E1..E12`)

- **`E1`:** `intra-node-fixed-cost-v1` returns `realized_bracket_ps(w, crosses_fabric=False) == [0, base_upper(w)]` (`[0, 10,722,112]`, `[0, 15,745,167]`, `[0, 30,128,029]` ps at `w in {2, 4, 8}`) and `realized_bracket_ps(w, crosses_fabric=True) == [2,000,000, 2,000,000 + base_upper(w)]` (`[2,000,000, 12,722,112]`, `[2,000,000, 17,745,167]`, `[2,000,000, 32,128,029]` ps).
- **`E2`:** `cross-node-fixed-cost-provisional-v1` returns `[12,722,112, 15,487,792]`, `[17,745,167, 26,042,207]`, `[32,128,029, 51,487,789]` ps when `crosses_fabric=True` and `[10,722,112, 13,487,792]`, `[15,745,167, 24,042,207]`, `[30,128,029, 49,487,789]` ps when `crosses_fabric=False`.
- **`E3`:** On `all_intra_nvlink` + `moe_reducing_ep` + `intra-upper` (width `8`), the step's `72` executed-collective records partition into exact `24` `"calibrated"` collectives (`723,072,696 ps` surcharge, `0 ps` propagation) and `48` `"transferred-at-use"` collectives (`1,446,145,392 ps` surcharge, `0 ps` propagation), totaling `2,169,218,088 ps`.
- **`E4`:** On `all_intra_nvlink` + `dense_tp` + `intra-upper` (width `8`), all `48` executed collectives carry `"calibrated"` (`1,446,145,392 ps` surcharge, `0` `"transferred-at-use"`, `0 ps` propagation).
- **`E5`:** On `all_intra_nvlink` + `moe_reducing_ep` + `intra-lower` (width `8`), all `72` executed collectives carry `"structural-floor"` with `realized_fixed_cost_ps == 0` and `realized_propagation_ps == 0`.
- **`E6`:** On `mixed_aabb_node_local_even` + `moe_reducing_ep` + `intra-upper` (width `4`), within the same step, `24` node-local even-layer `all-to-allv` collectives realize `0 ps` propagation (`377,884,008 ps` realized fixed cost, bracket `[0, 15,745,167]` ps) and `48` fabric-crossing collectives realize `2,000,000 ps` propagation (`851,768,016 ps` realized fixed cost, bracket `[2,000,000, 17,745,167]` ps), totaling `1,133,652,024 ps` surcharge and `1,229,652,024 ps` realized fixed cost across `72` `"transferred-at-use"` collectives.
- **`E7`:** On `cross_2node_tp4_ep4` + `moe_reducing_ep` + `intra-upper` (width `4`), all `72` collectives cross the fabric (`crosses_fabric=True`), so even the `24` `("all-reduce", "ring")` collectives downgrade to `"transferred-at-use"` (`0` `"calibrated"`, `72` `"transferred-at-use"`, `1,133,652,024 ps` surcharge, `1,277,652,024 ps` realized fixed cost).
- **`E8` & `E9`:** All-remote `ep8-400g-*` cells reproduce the accepted `collective_fixed_cost_envelope_v1` step latencies to `0 ps`, keep `examples/collective_fixed_cost_envelope_v1/results-summary.json` unchanged, keep `dataclasses.asdict(outcome)` on `StepCollectiveTimingOutcome` at its exact 9-field schema, and preserve byte-identity between default and `off` arms across all outputs and `.goal` files.
- **`E10`:** `a100-nccl-2.31-cross-node-socket-v1` (width `2`) attributes `"calibrated"` (`42,140,799 ps` realized fixed cost) only to cross-fabric `("all-reduce", "ring")`, downgrading both intra-node `("all-reduce", "ring")` (`40,140,799 ps`) and cross-fabric `("all-to-allv", "pairwise")` (`42,140,799 ps`) to `"transferred-at-use"`.
- **`E11`:** Selecting `b200-nccl-2.27-local-v1` through `intra-upper`, `cross-lower`, or bare `profile_id` yields identical per-collective `evidence_class` and `realized_fixed_cost_ps` on every topology.
- **`E12`:** 4-request staggered closed-loop execution through `HtsimRequestMetricReducer` conserves `step_latency_ps` into per-request `TTFT` and `TPOT` at `0 ps` residual across `all_intra_nvlink`, `cross_2node_tp4_ep4`, and `all_remote_compat`.

## Prospective Behavioral Relations (`B1..B6`), Fatal Guards (`G1..G6`), and Refusal Controls (`R1..R6`)

- **`B1`..`B6`**, **`G1`..`G6`**, and **`R1`..`R6`** are evaluated strictly as defined in `expectations.json`, with all four evidence classes reported separately and never summed.
