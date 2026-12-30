# Results: Vendor Peer-Port Instantiation for AMD xGMI/RCCL and UALink (`vendor_peer_ports_v1`)

## Provenance and Verdict

- **Task closed**: `COMP-35` (`Completeness; P1; M`) in `docs/modules/compute.md`
- **Calibration claim**: `false` (`calibration_claim: false`; this study closes fail-closed vendor peer-port instantiation for AMD `XGMI` with `RCCL` and UALink 1.0 `UALINK` behind the `simllm.compute.gpu_device` port boundary without claiming silicon calibration, which remains `COMP-41`)
- **Expectations freeze commit**: `4b5140289a684f00c04549247edb88faaed5dbd8` (`examples/vendor_peer_ports_v1/expectations.json` SHA-256 `3f8314d3bd4a779d134b31dbb183cdba1f1641b78fd56dcdf5996cae24ae2360`, frozen before implementation and before any run)
- **Implementation and scored execution commit**: `8fa6030b5160c4f824259113b16847a84c69be3f` (`run2` `results.json` SHA-256 `ce0680f615fa926ff1ec8bb5f0620f2d74b983ebf26ccac5931605c6d3540ddb`, reproducing every numerical cell of `run1` `51c878fcd495d6b42408a6a412fe20747d759ae3` / SHA-256 `178b44c12ea7d4cae0f63ef7c6c44bcaa2b935a3e90cd98448c186871f1a34de` after restoring COMP-34's exact undeclared-port diagnostic wording locked by `tests/test_kernel_determinism.py`; `run1` preserved unmodified)
- **Verdict**: `PASS` (`void: false`)

## Evidence Summary by Class (Never Summed)

| Evidence class | Result | Summary |
|---|---|---|
| Fatal guards (`G1..G6`, unscored) | `6/6` hold | Frozen `expectations.json` SHA-256 and git ancestry (`G1`); byte-for-byte reproduction of `gpu_device_ports_v1` (`54` guards, `11/11` scored instances, `21`-column `GpuPortReport` CSV lock) and all accepted NVIDIA `gpu_task_mix`, `gpu_service_model`, and `mixed_makespan_v1` baselines (`G2`); default NVIDIA `device.architecture is base_architecture` object identity and `GpuCollectiveProducer.NCCL` default (`G3`); instantiation of `XGMI` (`RCCL`) and `UALINK` (`NCCL` and `RCCL`) on an `nvlink = None` base architecture with renamed derived `profile_id` and rescoped provenance (`G4`); disabled vendor ports remaining inert (`NOT_APPLICABLE`, `ceiling = None`, `84,000` ps host DMA preserved) while rejecting capability requests (`G5`); clean worktree and external output confinement (`G6`) |
| Exact-oracle rows (`E1..E5`) | `5/5` pass | Unidirectional `1 GHz` payload ceilings exact across AMD CDNA tiers (`200.0`, `448.0`, `537.6` B/cycle) and UALink 1.0 widths (`25.0`, `50.0`, `100.0`, `800.0` B/cycle) (`E1`); `6/6` SM peer-store replay cycle rows (`328`, `456`, `712`, `456`, `712`, `1,224` cycles across `{64, 128}` B x `{16.0, 8.0, 4.0}` B/cycle) exact on both `XGMI` and `UALINK` over an `nvlink = None` base (`E2`); `0` ps host PCIe `HOST_TO_DEVICE` and `DEVICE_TO_HOST` drift (`84,000` ps at `4,096` B, `276,000` ps at `16,384` B) across all `7` vendor P2P override configs (`E3`); regenerated `gpu_task_mix` and `gpu_service_model` CSV digests exact (`E4`); uncertainty (`0.02 -> 0.25` and `0.30`), `created` date, and reference propagation exact (`E5`) |
| Prospective behavioral instances (`B1..B6`) | `6/6` pass | Strict SM peer-store cycle reduction across AMD CDNA tiers `mi250x_gcd -> mi300x -> mi355x` (`872 -> 520 -> 456` cycles, `B1`) and UALink 1.0 lane widths `x1 -> x2 -> x4 -> 8x4_pod` (`5,448 -> 2,824 -> 1,512 -> 392` cycles, `B2`); strict P2P copy-engine DMA JCT reduction across `{65,536; 262,144}` B on both ladders with `0` ps host drift (`B3`); halved `8.0` B/cycle `XGMI` and `UALINK` ring launches landing inside `[8,392, 8,493]` at `8,493` cycles above the `4,397`-cycle baseline (`B4`); `0`-cycle difference between `nvlink = None` and an underlying `900.0` B/cycle, `5`-cycle `NvlinkProfile` (`520` vs `165` control cycles on `mi300x`, `1,512` vs `165` on `ualink_x4`, proving zero NVLink rate borrowing, `B5`); `4` distinct `(protocol, collective_producer)` bindings `("nvlink", "nccl")`, `("xgmi", "rccl")`, `("ualink", "nccl")`, `("ualink", "rccl")` on `GpuVendorPortReport` (`B6`) |
| Refusal controls (`R01..R12`) | `12/12` pass | Undeclared `XGMI` (`R01`) and `UALINK` (`R02`) ports fail closed naming the port and `COMP-35`; `FIRST_PARTY_MEASURED` provenance claims on `XGMI` (`R03`) and `UALINK` (`R04`) rejected; missing or blank `validity_window` rejected (`R05`); AMD `directions = 2` bidirectional-sum trap rejected (`R06`); UALink `212.5` GT/s raw layer-1 and FEC signalling-rate trap rejected (`R07`); `XGMI` without `RCCL` rejected (`R08`); `NVLINK` claiming `RCCL` rejected (`R09`); `UALINK` omitting explicit `collective_producer` rejected (`R10`); `XGMI` and `UALINK` on `HOST_LINK` rejected (`R11`); unmeasured vendor ceiling narrowing a measured calibration's `relative_uncertainty` (`0.02 <= 0.05`) rejected (`R12`) |

## Key Quantitative Tables

### 1. Unidirectional Payload Ceilings (`1 GHz` Reference Clock), SM Peer-Store Cycles (`32 x 4,096` B), and P2P DMA JCTs

| Protocol and collective stack | Tier or lane width | Unidirectional ceiling (B/cycle @ `1 GHz`) | Unidirectional payload rate (GB/s) | SM peer-store replay (`32 x 4,096` B, cycles) | P2P DMA `65,536` B JCT (ps) | P2P DMA `262,144` B JCT (ps) | Host `H2D` and `D2H` `4,096` / `16,384` B (ps) |
|---|---|---:|---:|---:|---:|---:|---:|
| `XGMI` + `RCCL` | `mi250x_gcd` (`25.0` Gbps x `16` x `4`) | `200.0` | `200.0` | `872` | `348,000` | `1,331,000` | `84,000` / `276,000` |
| `XGMI` + `RCCL` | `mi300x` (`32.0` Gbps x `16` x `7`) | `448.0` | `448.0` | `520` | `167,000` | `606,000` | `84,000` / `276,000` |
| `XGMI` + `RCCL` | `mi355x` (`38.4` Gbps x `16` x `7`) | `537.6` | `537.6` | `456` | `142,000` | `508,000` | `84,000` / `276,000` |
| `UALINK` + `NCCL` or `RCCL` | `ualink_x1` (`200.0` GT/s x `1`) | `25.0` | `25.0` | `5,448` | `2,642,000` | `10,506,000` | `84,000` / `276,000` |
| `UALINK` + `NCCL` or `RCCL` | `ualink_x2` (`200.0` GT/s x `2`) | `50.0` | `50.0` | `2,824` | `1,331,000` | `5,263,000` | `84,000` / `276,000` |
| `UALINK` + `NCCL` or `RCCL` | `ualink_x4` (`200.0` GT/s x `4`) | `100.0` | `100.0` | `1,512` | `676,000` | `2,642,000` | `84,000` / `276,000` |
| `UALINK` + `NCCL` or `RCCL` | `ualink_8x4_pod` (`200.0` GT/s x `32`) | `800.0` | `800.0` | `392` | `102,000` | `348,000` | `84,000` / `276,000` |

## Residual Risks Beyond `COMP-35`

- Attaching first-party measured per-port ceilings to shipped hardware profiles remains `COMP-41`; binding GPU host ports to the ABI v2 packet vocabulary remains `COMP-40`; multi-link peer topology, routing, and ingress service remain `COMP-31`; and reifying the xPU streaming crossbar across subsystems remains `COMP-49`.

## Reproduction

```bash
python3 examples/vendor_peer_ports_v1/run_study.py \
  --output-dir "${SIMLLM_DATA_ROOT:?set SIMLLM_DATA_ROOT}/comp35_runs/repro"
```
