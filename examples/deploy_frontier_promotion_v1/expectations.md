# Deployment Frontier Promotion Protocol Pre-Registration (`DEPLOY-8`)

## Scope and Non-Calibration Declaration

This study pre-registers the Wave P-4 promotion protocol (`DEPLOY-8`, `Completeness; P1; L`) in `simllm.deploy.promotion`:

1. Joining an accepted `FrontierPoint` and its `EstimateStamp` (`ESTIMATE` or `ESTIMATE-LOOP`) to `DEPLOY-2`'s `RenderedCandidateManifests` (`RenderedHostPacking`, `PlacementManifest`, and `FabricTopologyManifest`), lowered `ExecutionGraph` records (`PromotedExecutionRecord`), and executed simulation records (`PromotedSimulationRecord` carrying `StepResult`, optional `ExecutionResult`, and optional `RunProvenance` / `RunProvenanceV2`) by `candidate_key`.
2. Preserving the planning-only `FrontierRecord` byte for byte with zero execution or simulation invocations when promotion is disabled (`promote=False`), while keeping `simllm/deploy/estimator.py` and `simllm/deploy/frontier.py` untouched at their frozen SHA-256 digests.

`calibration_claim` is `false`: this study qualifies structural five-way contract joining, canonical wire round-trips, closed-form intra-node vs Clos fabric promotion arithmetic, and fail-closed cross-record validation. `DEPLOY-25` owns the subsequent three-rung estimate-versus-simulation-versus-measurement residual attribution campaign.

## Swept Axes

- **Tensor-parallel widths (`gpus_per_node = 8`):** `TP in {2, 4, 8, 16}` (`TP2`, `TP4`, `TP8` intra-node on one `8`-GPU host; `TP16` spanning two `8`-GPU hosts across a two-tier Clos), plus a disaggregated `1 x prefill(TP4) + 1 x decode(TP8)` two-host candidate.
- **Decode batch per GPU:** `batch_per_gpu in {1, 8, 32}`.
- **Inter-node Clos link rate:** `{100, 200, 400}` Gbit/s (`intra_node_bytes_per_second = 450,000,000,000 B/s`).
- **Promoted simulation authorities:** `HtsimStepSink` (`rnic-nn-fluid` and packet `rnic-nn`), `CoarseDeviceRuntime`, and multi-step `SurrogateServingLoop` (`ESTIMATE-LOOP`).

## Derived Closed-Form Oracles (`E1..E6`)

For the frozen `2`-layer dense fixture (`hidden_size = 4,096`, `dtype_bytes = 2`, `kernel_floor_ps(B) = (20 + B) * 1,000,000 ps`, `4` ring all-reduces per step of `8,192 * B` total bytes each):

- **`E1` (Intra-node `B = 8`, `kernel_floor = 28,000,000 ps`):**
  - `TP2`: `8` ring rounds of `32,768 B` -> `ceil(32,768 / 450) * 1,000 = 73,000 ps` per round -> `28,000,000 + 584,000 = 28,584,000 ps`.
  - `TP4`: `24` ring rounds of `16,384 B` -> `ceil(16,384 / 450) * 1,000 = 37,000 ps` per round -> `28,000,000 + 888,000 = 28,888,000 ps`.
  - `TP8`: `56` ring rounds of `8,192 B` -> `ceil(8,192 / 450) * 1,000 = 19,000 ps` per round -> `28,000,000 + 1,064,000 = 29,064,000 ps` (planning `estimate.step_ps = 28,000,000 ps`).
- **`E2` (Cross-node `2`-host `TP16`, `B = 8`, `rnic-nn-fluid`):**
  - `120` ring rounds of `4,096 B` (`10,000 ps` masked NVLink per round, `1` cross-leaf `4,096 B` flow per NIC direction `7 -> 8` and `15 -> 0`):
  - `400G`: `2,000,000 + 81,920 = 2,081,920 ps` per round -> `28,000,000 + 120 * 2,081,920 = 277,830,400 ps`.
  - `200G`: `2,000,000 + 163,840 = 2,163,840 ps` per round -> `28,000,000 + 120 * 2,163,840 = 287,660,800 ps`.
  - `100G`: `2,000,000 + 327,680 = 2,327,680 ps` per round -> `28,000,000 + 120 * 2,327,680 = 307,321,600 ps`.
- **`E3` & `E4` (Cross-node `2`-host `TP16`, `B = 8`, packet `rnic-nn`):**
  - `4,096 B` payload + `64 B` header = `1` wire packet of `4,160 B`; store-and-forward single-flow FCT is `2,000,000 ps + 2 * (4,160 * 8 * 10^12 / B_link)`:
  - `400G`: `2,166,400 ps` per round -> `287,968,000 ps` (`+10,137,600 ps` over fluid).
  - `200G`: `2,332,800 ps` per round -> `307,936,000 ps` (`+20,275,200 ps` over fluid).
  - `100G`: `2,665,600 ps` per round -> `347,872,000 ps` (`+40,550,400 ps` over fluid).
- **`E5` (Disaggregated `1P(TP4) + 1D(TP8)` rank isolation):**
  - `prefill` pool binds global ranks `[0, 1, 2, 3]` on `prefill-node-000`; `decode` pool binds global ranks `[4, 5, 6, 7, 8, 9, 10, 11]` on `decode-node-000`; both `PromotedExecutionRecord` and `PromotedSimulationRecord` pairs join under the candidate's `candidate_key`.
- **`E6` (Exact rational ratios):**
  - `x_est / x_sim == y_est / y_sim == Fraction(sim_step_ps, est_step_ps)` (`29,064,000 / 28,000,000` on `TP8` `B = 8`; `287,968,000 / 28,000,000` on `TP16` `B = 8` `400G` `rnic-nn`).

## Evidence Classes

Fatal guards (`G1..G6`, unscored), exact-oracle rows (`E1..E6`), prospective behavioral instances (`B1..B6` across `F1..F3`), and refusal controls (`R1..R8`) are evaluated and reported in separate tables and never summed.
