# RNIC DMA Composed Observations, GPU Endpoint Metric Projection, and Ordering-Domain Retirement Results (`rnic_dma_gpu_projection_v1`)

## Provenance and Summary

- **Study ID:** `rnic_dma_gpu_projection_v1` (`calibration_claim: false`)
- **Tasks closed:** `BACK-46` (clause 4 completion), `BACK-49`, `BACK-52`
- **Pure expectations freeze commit:** `cafda22b63ad986a75cf708400527b94d09397e9`
  - `expectations.json` SHA-256: `c711674d5f5c347b19bcfc7662886dbf7cf2a9c83a046b62aae29dd60d446f6d`
  - `expectations.md` SHA-256: `7e976ea835dfd82337c5784f09eb49ef85a9faaa7f7823e8dfa2725053443194`
- **Scored implementation commit:** `89453e4938583bf658de458ca81be40a12398788`
- **Scored external run:** `run1` (first scored execution; `0` aborted or voided scored runs)
  - `results.json` SHA-256: `4fa632fe61f9200d71b257e2eab9999cad709bb5c4521e44417665b9051e4f6e`
  - `raw_dma_observations_abi1.json` SHA-256: `2c65813f462b42fb5bc512652329f5b638838446a5e342f8e319aa295ce9cbad`
  - `raw_dma_observations_abi2.json` SHA-256: `c5300650cf758c2b7f8cc9a3a06ba87943c511c90c8bf3e99cca80ec68f055dd`
  - `simllm_rnic_dma_gpu_projection_probe` SHA-256: `7b30d4c0b876d36860db0f92e60e2f5d48cc93a5ed4221c76940be869fd66e62`
- **Outcome:** **`STUDY_STATUS=PASS`** across all four separated evidence classes:
  - Fatal guards: **`6/6` passed**
  - Exact oracles: **`5/5` passed (`0 ps` / `0 B` residual)**
  - Behavioral instances: **`4/4` passed**
  - Refusal controls: **`6/6` passed**

Reproduction command (portable environment-variable form):

```bash
PYTHONPATH=. "$SIMLLM_VLLM_PYTHON" examples/rnic_dma_gpu_projection_v1/run_study.py --out-dir "$SIMLLM_DATA_ROOT/back46-49-52-runs/run1"
```

## Fatal Guards (`6/6`)

- **`G1` (freeze ancestry and external output root):** `cafda22b63ad986a75cf708400527b94d09397e9` is an ancestor of `89453e4938583bf658de458ca81be40a12398788`, both expectation files matched their frozen SHA-256 digests byte for byte, and `--out-dir` resolved outside the repository worktree.
- **`G2` (native Release `-Werror` CTest):** `13/13` CTest targets passed at the scored commit (and `14/14` after merging `BACK-59`'s ISO C11 DPI-C target).
- **`G3` (accepted artifact byte identity on disk and live regeneration):** All `8` tracked `BACK-10`, `BACK-19`, `BACK-20`, and `BACK-46` artifacts retained their frozen SHA-256 digests (`examples/rnic_wq_v1/results.csv`, `examples/rnic_pcie_v1/results.csv`, `examples/rnic_device_v1/results.csv`, `examples/rnic_device_v1/native_tests.csv`, `examples/rnic_session_records_v1/results.json`, `examples/rnic_hostmem_v1/results.csv`, `examples/rnic_submission_v1/results.csv`, and `examples/rnic_gpu_endpoint_v1/results.csv` `fdd37c93...`), and rebuilding `simllm_rnic` regenerated all four live study CSVs byte for byte.
- **`G4` (scalar family and `rnic_live_v1` Tier A/B/C neutrality):** Default `cell_family="scalar"` and the complete frozen Tier B (`32/32` genuine-risk instances) and Tier C (`8/8` genuine-risk instances) checkers passed without modification.
- **`G5` (sole native authority and completion-event projection):** Every projected step across all `24` native DMA cells (`72` steps total) ran under `SimllmNativeRnicSession` (`RnicAuthorityMode.STRUCTURAL`), passed `check_completion_event_projection`, and drew `0` RNG samples.
- **`G6` (transactional rejection invariance):** Reclaiming released GPU or RNIC ordering domains threw `std::invalid_argument` while leaving `PcieFabric::generation()` and transaction accounting unchanged.

## Exact Oracles (`5/5`, `0 ps` Residual)

- **`E1` (`BACK-52` ordering-domain retirement and horizon clearing):** A `16,384 B` `VisibilityDependency` write from `GpuDevice` (`endpoint 4002`, `ordering_domain 31`) on Gen5 x8 established a `568,750 ps` visibility horizon at caller clock `0`. Upon `~GpuDevice` teardown, subsequent claims of domain `31` by a second `GpuDevice` or cross-kind `RnicDevice` (as well as reuse of a torn-down RNIC's namespace-derived domains `(21, 20)`) failed closed with `std::invalid_argument` and unchanged fabric generation, direct `fabric->submit` on domain `31` at `10,000 ps` observed `waits.ordering_ps == 0` (`completed_at_ps == 10,000 ps`), and failed-constructor rollback (`rollbackOrderingDomains`) preserved retry on domains `(89, 88)`.
- **`E2` (`BACK-49` + `BACK-46` 16-cell / 48-step closed-form DMA projection):** Every single-WQE native DMA cell emitted `doorbell_service_ps == 0`, `eligible_at_ps == T_stage + T_admit > 0`, and `completed_at_ps == J(arm, P, L, R) = T_stage + T_admit + T_wire + T_cqe`, and 3-step `CoarseDeviceRuntime` (`STRUCTURAL`) + `CompletionReducer` projection matched `step_latency_ps == ttft_ps == tpot_ps == J` at `0 ps` residual across all `16` cells / `48` steps.
- **`E3` (`BACK-46` clause 4 two-arm `TTFT` and `TPOT` staging delta):** Across all `8` paired `(P, L, R)` comparisons, `TTFT(host_bounce) > TTFT(gpu_direct)` and `TPOT(host_bounce) > TPOT(gpu_direct)` by the exact closed-form PCIe Gen5 staging serialization (`0 ps` residual):

| `payload_bytes` | `lane_count` | `link_rate_gbps` | `gpu_direct` `TTFT` / `TPOT` (ps) | `host_bounce` `TTFT` / `TPOT` (ps) | `TTFT` / `TPOT` delta (ps) | Closed-form `T_stage` (ps) |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 16 | 400 | 164,954 | 236,048 | +71,094 | 71,094 |
| 4,096 | 16 | 200 | 246,874 | 317,968 | +71,094 | 71,094 |
| 4,096 | 8 | 400 | 247,981 | 390,169 | +142,188 | 142,188 |
| 4,096 | 8 | 200 | 329,901 | 472,089 | +142,188 | 142,188 |
| 16,384 | 16 | 400 | 620,948 | 905,323 | +284,375 | 284,375 |
| 16,384 | 16 | 200 | 948,628 | 1,233,003 | +284,375 | 284,375 |
| 16,384 | 8 | 400 | 914,209 | 1,482,959 | +568,750 | 568,750 |
| 16,384 | 8 | 200 | 1,241,889 | 1,810,639 | +568,750 | 568,750 |

- **`E4` (`BACK-46` endpoint byte conservation):** Across `16/16` cells, `gpu_direct` charged `payload_bytes` to GPU endpoint `4002` as completer (`8` attributed crossings), while `host_bounce` charged `payload_bytes` to GPU endpoint `4002` as staging requester and host endpoint `4000` as payload-read completer (`9` attributed crossings).
- **`E5` (`200` vs `400` Gb/s wire-rate delta invariance):** Across `8/8` `(arm, P, L)` triples, `TTFT(200) - TTFT(400) == TPOT(200) - TPOT(400) == 81,920 ps` at `4 KiB` and `327,680 ps` at `16 KiB` (`0 ps` residual).

## Behavioral Instances (`4/4`) and Refusal Controls (`6/6`)

- **`B1` (2-WQE contended DMA FIFO and ABI v2 packet projection):** Native 2-WQE `4 KiB` Gen5 x16 DMA FIFO cells in both ABI v1 (`TTFT = TPOT = 410,714 ps` at `200G`, `246,874 ps` at `400G`) and ABI v2 (`415,834 ps` at `200G`, `249,434 ps` at `400G`, plus `4`-packet `16 KiB` single-WQE ABI v2 cells preserving `+284,375 ps` bounce delta) exhibited contended PCIe admission (`wqe0 = 80,811 ps < wqe1 = 160,732 ps`), contended wire FIFO serialization, `4,446 ps` (`2 x 2,223 ps`) CQE DMA visibility per step, and exact `packet_tx_started` projection.
- **`B2` (PCIe `16 -> 8` lane halving):** `8/8` `(arm, P, R)` configurations slowed strictly at `8` lanes and the `host_bounce - gpu_direct` `TTFT`/`TPOT` penalty doubled (`2.0x` at both `4 KiB` and `16 KiB`).
- **`B3` (3-step chained decode accumulation):** `24/24` token completion separations matched `(k + 1) * T_stage(P, L)` at `0 ps` residual.
- **`B4` (in-process Tier B and Tier C coexistence):** Both frozen scalar checkers passed `100%` alongside DMA-family `ComposedRnicSession` projection.
- **`R1`-`R6` (`6/6` refusal controls):** Nonzero scalar doorbell on DMA cells (`R1`), zero/non-monotonic/pre-staging WQE eligibility (`R2`), positive eligibility at zero doorbell in scalar family (`R3`), released GPU/RNIC ordering-domain reuse (`R4`), malformed DMA schema or endpoint transaction mismatch (`R5`), and `ComposedRnicSession` WQE-count or payload mismatch (`R6`, `0` committed transactions) all failed closed cleanly.
