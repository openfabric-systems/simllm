# RNIC DMA Composed Observations, GPU Endpoint Metric Projection, and Ordering-Domain Retirement Expectations (`rnic_dma_gpu_projection_v1`)

## Scope and Pre-Registration Status

This pre-registration freezes the acceptance contract, closed-form equations,
off-path byte-identity locks, and refusal controls for three tasks in
`docs/modules/backends.md` before any mechanism or test edits exist on the
branch:

1. **BACK-52 (`PcieFabric` ordering-domain retirement):** Retire released PCIe
   ordering domains upon device teardown (`~GpuDevice`, `~RnicDevice`) the same
   way endpoint identities are retired, refusing subsequent device reuse of a
   released domain with `std::invalid_argument` and retiring the domain's
   `posted_visibility_ps` and `nonposted_completion_ps` cursors from
   `PcieFabric` while keeping failed-constructor rollback retryable and keeping
   every accepted PCIe/DMA timestamp byte-identical.
2. **BACK-49 (DMA-mode composed-observation cell family):** Teach
   `ComposedRnicCell` (`cell_family="dma"`, default `"scalar"`),
   `ComposedDmaEvidence`, and `ComposedRnicDmaObservations`
   (`simllm-rnic-dma-observations-v1`) to validate native DMA-mode cells where
   `doorbell_service_ps == 0` and WQE `eligible_at_ps` (`admitted_at_ps > 0`)
   derives from shared-fabric PCIe transactions (`WqeRead`, `QpcIcm`, `MttMpt`,
   `PayloadRead`) plus positive CQE PCIe write visibility, driving
   `ComposedRnicSession -> CoarseDeviceRuntime (RnicAuthorityMode.STRUCTURAL) -> CompletionReducer`
   to `StepResult` (`1`-WQE and `2`-WQE FIFO, ABI v1 and ABI v2) while holding
   `cell_family="scalar"` and every accepted Tier A, Tier B, and Tier C
   `rnic_live_v1` contract unchanged.
3. **BACK-46 clause 4 (two-device GPU endpoint projection to `TTFT` and `TPOT`):**
   Project the frozen two-arm GPU-endpoint comparison (`host_bounce` vs
   `gpu_direct` across `payload_bytes in {4096, 16384}` B, `lane_count in {8, 16}`
   PCIe Gen5 lanes, and `link_rate_gbps in {200, 400}` Gb/s) through the new
   DMA-mode `ComposedRnicSession` live chain into `StepResult`, `TTFT`, and
   `TPOT` in the registered direction (`host_bounce > gpu_direct` by exact
   closed-form staging serialization).

`calibration_claim` is `false`; all timings derive from deterministic discrete-event
PCIe Gen5 TLP accounting and wire serialization.

## Closed-Form Physical Equations

Under `defaultPcieFabricConfig()` (`Gen5`, `32 GT/s` per lane, `128b/130b`
encoding, `MPS = 256`, `MRRS = 512`, `RCB = 64`, `24`-byte posted-write and
read-request overhead, `20`-byte completion overhead, `0 ps` service/credit
latencies) with `host_endpoint_id = 4000`, `nic_endpoint_id = 4001`, and
`gpu_endpoint_id = 4002`:

- Exact link byte cost:
  $$\text{ps\_per\_byte}(L) = \frac{8 \times 130 \times 10^6}{32000 \times L \times 128}$$
  (`15.869140625 ps/B` at `L = 16`, `31.73828125 ps/B` at `L = 8`).
- `host_bounce` GPU-to-host posted-write staging duration (`0` in `gpu_direct`):
  $$T_{\text{stage}}(\text{host\_bounce}, P, L) = \left\lceil \left(P + 24 \cdot \frac{P}{256}\right) \cdot \text{ps\_per\_byte}(L) \right\rceil$$
  giving `71,094 ps` `(4096, 16)`, `142,188 ps` `(4096, 8)`, `284,375 ps`
  `(16384, 16)`, and `568,750 ps` `(16384, 8)`.
- Direct PCIe admission duration (`WqeRead` + queue-page-list + `QpcIcm` +
  `MttMpt` + `PayloadRead`):
  `80,811 ps` `(4096, 16)`, `161,617 ps` `(4096, 8)`, `291,045 ps` `(16384, 16)`,
  and `582,085 ps` `(16384, 8)`.
- Wire serialization at `R in {200, 400}` Gb/s:
  $$T_{\text{wire}}(P, R) = \frac{8000 \cdot P}{R}$$
  (`163,840` and `81,920 ps` at `P = 4096`; `655,360` and `327,680 ps` at
  `P = 16384`).
- CQE PCIe visibility duration (`8`-byte queue-page-list read + `64`-byte
  posted `CqeWrite`): `2,223 ps` at `L = 16` and `4,444 ps` at `L = 8`.
- Single-WQE step latency, `TTFT`, and `TPOT` across a 3-step request
  (1 prefill + 2 decode steps released from `T_0 = 7,000 ps`):
  $$J(\text{arm}, P, L, R) = T_{\text{stage}}(\text{arm}, P, L) + T_{\text{admit}}(P, L) + T_{\text{wire}}(P, R) + T_{\text{cqe}}(L)$$
  $$\text{TTFT}(\text{host\_bounce}) - \text{TTFT}(\text{gpu\_direct}) = \text{TPOT}(\text{host\_bounce}) - \text{TPOT}(\text{gpu\_direct}) = T_{\text{stage}}(\text{host\_bounce}, P, L) > 0.$$

## Evidence Classes

1. **Fatal Guards (`G1`-`G6`, unscored, single failure voids closure):**
   Freeze SHA-256 ancestry and external `--out-dir`; `-Werror` Release CTest
   pass; byte-identical disk and live-regenerated `BACK-10`, `BACK-19`,
   `BACK-20`, and `BACK-46` (`fdd37c93...`) artifacts; unchanged default scalar
   `ComposedRnicCell` / `ComposedRnicObservations` and Tier A/B/C contracts;
   sole `SimllmNativeRnicSession` authority with `check_completion_event_projection`
   and `0` RNG draws; and transactional cross-device and ordering-domain
   refusal invariance.
2. **Exact Oracles (`E1`-`E5`, `0 ps` / `0 B` residual):**
   `E1` ordering-domain retirement and horizon clearing (`568,750 ps -> 0 ps`);
   `E2` 16-cell / 48-step closed-form `StepResult`, `TTFT`, and `TPOT`;
   `E3` 8-pair `host_bounce - gpu_direct` exact staging serialization delta on
   `TTFT` and `TPOT`; `E4` 16-cell endpoint byte conservation (`4002` vs `4000`,
   `8` vs `9` crossings); `E5` 8-triple `200` vs `400` Gb/s wire delta
   invariance (`81,920` and `327,680 ps`).
3. **Behavioral Instances (`B1`-`B4`):**
   `B1` 2-WQE contended DMA FIFO + ABI v2 packet projection; `B2` `16 -> 8`
   PCIe lane slowdown and `2.0x` bounce-penalty doubling; `B3` 3-step chained
   `(k + 1) * T_stage` token-completion accumulation (`24/24` tokens); `B4`
   in-process coexistence with frozen Tier B and Tier C checkers.
4. **Refusal Controls (`R1`-`R6`):**
   Nonzero scalar doorbell in DMA cell; zero/non-monotonic/pre-staging WQE
   eligibility in DMA cell; positive eligibility at zero doorbell in scalar
   family; released GPU/RNIC ordering-domain reuse; malformed DMA observation
   schema or endpoint conservation mismatch; transactional `ComposedRnicSession`
   abort on WQE-count or payload mismatch.
