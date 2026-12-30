# Pre-Registration: Collective Backend-Propagation Deduplication (`collective_propagation_dedup_v1`)

## Governing Task and Closure Scope

This expectations-only freeze precedes all implementation, testing, and study
execution for `TRAF-37` (`Precision; P1; M`) in `docs/modules/traffic.md`:

1. **Root cause and source-transport identification**:
   - Under `HtsimStepSink` (`rnic-nn-fluid`), a collective's fixed-cost
     surcharge sits outside `max(local_service, fabric_service)`. When a
     collective crosses the fabric (`crosses_fabric = True`), `fabric_service`
     already contains one fluid propagation delay
     (`propagation_reference_ps = 2,000,000 ps`), so charging the full captured
     intercept `I(W)` realizes `I(W) + 2,000,000 ps`, over-counting a complete
     source fixed-cost capture by `2.000 us` (`18.65%` at width `2`, `12.70%`
     at width `4`, and `6.64%` at width `8` on `b200-nccl-2.27-local-v1`).
   - Each profile declares `source_transport_ps`, identifying how much of each
     width's intercept `I(W)` is per-hop transport in its source model:
     - `collective-fixed-cost-floor-v1`: `{2: 0, 4: 0, 8: 0}` ps (`0` surcharge;
       relies entirely on backend propagation).
     - `b200-nccl-2.27-local-v1`: `2(W - 1) * 1,617,160` =
       `{2: 3,234,320, 4: 9,702,960, 8: 22,640,240}` ps from the two-point
       NVLink ring-step slope, leaving `{7,487,792, 6,042,207, 7,487,789}` ps of
       non-transport startup untouched.
     - `b200-nccl-2.27-cross-node-provisional-v1`: `2(W - 1) * 3,000,000` =
       `{2: 6,000,000, 4: 18,000,000, 8: 42,000,000}` ps of provisional fabric
       ring steps.
     - `a100-nccl-2.31-cross-node-socket-v1`: `{2: 37,580,800}` ps (`2` steps
       at the measured `18,790,400` ps 8-byte one-way point-to-point time).
2. **Conditional propagation deduction and byte-identical baseline**:
   - When propagation deduplication is enabled (`deduplicate_backend_propagation=True`
     or named `*-dedup-v1` profiles and envelopes), a collective deducts
     `0 ps` when `crosses_fabric = False` (because no fabric backend runs) and
     `min(source_transport_ps[W], propagation_reference_ps)` when
     `crosses_fabric = True`, subtracting only the transport share already
     priced by the fluid backend and never subtracting non-transport startup.
   - All existing `v1` profiles and envelopes keep
     `deduplicate_backend_propagation=False` as the explicit accepted baseline,
     preserving `collective_latency_floor_v1`, `composed_step_budget_v1`,
     `collective_fixed_cost_envelope_v1`, and `collective_fixed_cost_locality_v1`
     byte for byte.

No new hardware calibration claim is made (`calibration_claim: false`).

## Swept Parameters and Prospective Predictions

Sweeping participant widths `{2, 4, 8}`, placement localities
(`all_intra_nvlink`, `mixed_aabb_node_local_even`, `cross_2node_tp4_ep4`, and
`all_remote_compat`), link speeds `{400, 200}` Gbit/s, and source-transport
shares (`0`, partial `1,250,000 < 2,000,000` ps, and `>= 2,000,000` ps):

- **Held-out `4 KiB` completions (`B1`, `E3`)**: On `1`-phase fabric-crossing
  collectives carrying the `4 KiB` held-out endpoint loads
  (`4,096`, `6,144`, `7,168` B at widths `2, 4, 8` against observed captures
  `10,520,000`, `16,180,000`, `30,310,000` ps), the uncorrected fabric charge
  misses the `max(1,000,000 ps, 10%)` bar at widths `2` and `4` (`> 2.26 us` and
  `> 1.65 us` error), whereas the deduplicated arm passes at every width and
  strictly improves accuracy at all three widths.
- **Over-count elimination and topology scaling (`B2`, `B3`, `E4..E6`)**:
  Deduplication reduces the fabric fixed-cost over-count from `18.65%`, `12.70%`,
  and `6.64%` to `0.0%`, saves `0`, `96,000,000`, and `144,000,000` ps across
  `0`, `48`, and `72` fabric-crossing collectives (`all_intra_nvlink ->
  mixed_aabb -> cross_2node`), and lowers all-remote `EP=8` prefill `TTFT` and
  decode `TPOT` by `48 * 2,000,000 = 96,000,000` ps on `upper` with `0` ps shift
  on `off` and `lower`.
- **Closed-loop envelope width, link-rate invariance, and partial transport
  (`B4..B6`)**: Closed-loop `ArmRatioEnvelope` width `upper / lower` narrows on
  `TTFT` and `TPOT`; `200G - 400G` serialization increments remain invariant to
  `0` ps; and a partial-transport profile (`1,250,000` ps at width `2`) deducts
  only `1,250,000` ps while capping width `4` (`3,000,000` ps) at `2,000,000` ps.

## Evidence Classes (Reported Separately, Never Summed)

Fatal guards (`G1..G6`, unscored), exact-oracle rows (`E1..E8`), prospective
behavioral instances (`B1..B6`), and refusal controls (`R1..R6`) are scored and
published in strictly separate ledgers.
