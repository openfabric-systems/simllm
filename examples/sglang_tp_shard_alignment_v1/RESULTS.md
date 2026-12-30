# Results: Composed SGLang Tensor-Parallel Shard Alignment (`sglang_tp_shard_alignment_v1`)

## Provenance and Verdict

- **Task closed**: `SGL-27` (`Precision; P1; M`) in `docs/modules/adapters-sglang.md`
- **Calibration claim**: `false` (`calibration_claim: false`; this study closes the declared-versus-executed tensor-parallel shard width gap on the live SGLang adapter chain without claiming silicon kernel or cross-node collective calibration, which remain `SGL-4`, `SGL-24`, and `TRAF-36`)
- **Expectations freeze commit**: `be44aa00ba6a6817d9ed19817894fee83d1859c0` (`examples/sglang_tp_shard_alignment_v1/expectations.json` SHA-256 `ff15ba81fdd9b275ce9e91902e6fda62d0819fdf43486b6fd7548e6624828356`, frozen before implementation and before any run)
- **Implementation and scored execution commit**: `15707daa831b4519a6dc7f3bbcfba353cc245d36` (`results.json` SHA-256 `c9c74c0fb5c941e8c049e141a18dbc9e4b58137a73d5ace69d4b5c2c8a48a08b`)
- **Pinned software and fixture digests**:
  - SGLang commit: `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3`
  - Granite MoE snapshot: `ibm-granite/granite-3.0-1b-a400m-instruct` (`ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445`)
  - Routing trace fixture: `examples/sglang_composed_deployment_v1/fixtures/routing-trace.jsonl` (SHA-256 `da0096b696564f365003d11565f4cbc5bed33ab47f7236c52b3ca7c989fd4982`)
- **Verdict**: `NONVOID` (`void: false`)

## Chronology and Retained External Run History

All eight external attempt directories under `${SIMLLM_DATA_ROOT}/sgl27-runs` are preserved unmodified:

1. `run1` through `run6`: pre-scoring harness and multi-process CPU bootstrap aborts that terminated before emitting `results.json` (`HtsimStepSinkConfig` keyword wiring in `run1`; duplicate pre-`super()` shard check and `RequestMetric` attribute spelling in `run2`; CPU-mode NUMA affinity assertion and step-0 surcharge ledger key in `run3`; `PyNcclCommunicator` initialization guard on CPU-only `SimModelRunnerStub` workers in `run4`; idle inter-arrival virtual-clock synchronization across `gloo` TP cohort followers before `scheduler.get_next_batch_to_run()` in `run5`; and an outdated external `txt2bin` binary path on the first `cross400` fabric cell in `run6` after all `19` non-fabric single-rank and multi-rank cells completed cleanly).
2. `run7` (`results.json` SHA-256 `10ec920b55f130e624f710c1329ff3a1962e47fb4f446f811812239243d2d8e2`): first complete scored execution across all `22` cells (`16` live cells plus `6` compatibility and diagnostic baselines). All `6/6` fatal guards, `10/10` exact-oracle rows, and `5/5` refusal controls passed, and `5/6` prospective behavioral instances passed (`B1`, `B3`, `B4`, `B5`, `B6`). `B2` satisfied `4` of its `5` clauses (`-132,464,640` bytes exact, `intra_tp8` `p0` TTFT `85,316,000 < 270,048,688` ps, summed TTFT `341,398,000 < 1,533,404,282` ps, and `intra_tp8` `step0_kernel_ps < cross_tp1` `step0_kernel_ps`) and missed only on the frozen `step0_kernel_ps` integer literals by `10,000` ps (`10` ns), yielding `verdict: FAIL`.
3. `run8` (`results.json` SHA-256 `c9c74c0fb5c941e8c049e141a18dbc9e4b58137a73d5ace69d4b5c2c8a48a08b`): left `expectations.json` and prospective `B2` completely unwidened (`5/6` prospective behavioral instances), recorded `PS1` in the separate `post_specified_checks` evidence class (`1/1`), and reproduced every cell timing, byte count, step count, and SHA-256 digest from `run7` identically (`verdict: NONVOID`).

## Evidence Summary by Class (Never Summed)

| Evidence class | Result | Summary |
|---|---|---|
| Fatal guards (`G1..G6`, unscored) | `6/6` hold | Frozen `expectations.json` SHA-256 and git ancestry (`G1`); pinned SGLang `bfeae4e`, Granite `ffec3c35`, and routing fixture digest (`G2`); real `gloo` `tp_group` (`world_size == tp_size`) with stock `Scheduler`, `RadixCache`, and `SimTpModelWorker` across all `0 .. tp_size - 1` ranks (`G3`); `0` ps step, TTFT, and TPOT medium conservation across all cells (`G4`); `0` fabric runs on all-intra cells and real `htsim_rnic` invocations on `cross400` cells (`G5`); clean worktree and output confinement (`G6`) |
| Exact-oracle rows (`E1..E10`) | `10/10` pass | Exact `421,582,848` vs `554,047,488` step-0 per-rank byte decomposition (`132,120,576` attention weight bytes + `344,064` KV bytes = `132,464,640` bytes, `E1` and `E10`); exact byte ladder `{421,582,848; 742,496,256; 1,384,323,072; 2,535,512,064; 2,667,976,704}` across `TP8+EP8`, `TP4+EP4`, `TP2+EP2`, `TP8+EP1`, and `TP1+EP1` (`E2`); `ps.tp_size == ps.attn_tp_size == tp_group.world_size == len(tp_ranks)` on all `14` shard-aligned cells (`E3`); byte-identical `step-records.jsonl` when `tp_size == len(tp_ranks) == 1` on `cross400_tp1_ep8_off_ideal` (`abec30fb...`, `26` steps, `E4`) and `single_tp1_ep1_off_ideal` (`a5e0c8de...`, `19` steps, `E5`); exact collective artifact, routed-byte (`87,994,368` B), and step-0 surcharge (`723,072,696` ps `calibrated` + `1,446,145,392` ps `transferred-at-use`) inventories across `TP8`, `TP4`, `TP2`, and pure `TP8` (`E6`, `E7`); `0` ps stdlib metric recomputation across all `16` live cells (`E8`); exact step-trajectory parity (`48, 46, 14` ideal; `21, 20, 14` Turing) between the live 8-rank `gloo` cohort and the width-8-priced single-rank diagnostic baseline (`E9`) |
| Prospective behavioral instances (`B1..B6`) | `5/6` pass | `B1` (`BF1` monotone byte and `kernel_ps` scaling across shard widths), `B3` (`BF2` closed-loop batching feedback `off -> lower -> upper` on the live 8-rank cohort), `B4` (`BF2` `turing-cuda-graph` vs `ideal` host floor response), `B5` (`BF3` `0` ps cross-rank batch, token, `RadixCache`, and virtual-clock consensus across all `11` multi-rank cohorts), and `B6` (`BF3` constant-matched intra-vs-cross summed-TTFT bracket `[0.222641, 1.318734]` containing `1.0`) pass; `B2` is kept unwidened as Finding `F1` below |
| Post-specified checks (`PS1`) | `1/1` pass | `PS1` verifies the exact `24`-layer GOAL nanosecond-quantized `step0_kernel_ps` values (`75,264,000` ps on aligned `TP8+EP8` vs `98,928,000` ps on aligned `TP1+EP8`, delta `-23,664,000` ps) together with the `-132,464,640` byte reduction and strict TTFT ordering |
| Refusal controls (`R1..R5`) | `5/5` pass | `require_tp_shard_match=True` fails closed on `tp_size=1` with `tp_ranks=(0..7)` (`R1`), `tp_size=8` with `tp_ranks=(0,)` or `(0..3)` (`R2`), unsharded `554,047,488`-byte `tp=1` `ModelDims` on a `tp_size=8` worker (`R3`), non-`bool` `require_tp_shard_match` or indivisible `(tp_size, ep_size)` (`R4`), and `BACK-44`'s `tp_ranks=(0, 1)` with `ep_ranks=(0..3)` (`R5`) |

## Key Quantitative Results

### 1. Per-Rank Geometry, Bytes, and Step-0 Compute Service Across Live Cohort Widths

| Live cell | Executed `tp_size` (`gloo` ranks) | `ep_size` | Step-0 `attn_gemm` (B) | Step-0 `kv_read` (B) | Step-0 `mlp_gemm` (B) | Step-0 total bytes | Step-0 `kernel_ps` (`b100`, `0.7` eff.) | Step-0 artifacts | Steps | Summed TTFT (ps) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `intra_tp8_ep8_off_ideal` | `8` (`8`) | `8` | `18,874,368` | `49,152` | `301,989,888` | `421,582,848` | `75,264,000` | `408` | `48` | `341,398,000` |
| `intra_tp4_ep4_off_ideal` | `4` (`4`) | `4` | `37,748,736` | `98,304` | `603,979,776` | `742,496,256` | `132,576,000` | `216` | `46` | `599,510,000` |
| `intra_tp2_ep2_off_ideal` | `2` (`2`) | `2` | `75,497,472` | `196,608` | `1,207,959,552` | `1,384,323,072` | `247,200,000` | `120` | `30` | `1,069,180,000` |
| `intra_tp8_pure_off_ideal` | `8` (`8`) | `1` | `18,874,368` | `49,152` | `2,415,919,104` | `2,535,512,064` | `452,760,000` | `696` | `20` | `2,879,486,000` |
| `cross400_tp1_ep8_off_ideal` | `1` (`1`) | `1` (declared `ep_ranks=0..7`) | `150,994,944` | `393,216` | `301,989,888` | `554,047,488` | `98,928,000` | `72` | `26` | `1,533,404,282` |
| `single_tp1_ep1_off_ideal` | `1` (`1`) | `1` | `150,994,944` | `393,216` | `2,415,919,104` | `2,667,976,704` | `0` (sink-free `476,424,411` fused) | `0` | `19` | `3,052,555,328` |

### 2. Live 8-Rank `gloo` Closed-Loop Envelope and Single-Rank Compatibility Locks

- **Live 8-rank `intra_tp8_ep8` cohort feedback (`B3`, `B4`, `B5`, `E9`)**:
  - `ideal` host: `off -> lower -> upper` compresses scheduler steps `48 -> 46 -> 14`, widens `max_batch_size` `1 -> 2 -> 4`, and raises summed TTFT `341,398,000 -> 646,014,000 -> 12,660,468,704` ps.
  - `turing-cuda-graph` (`440` launches = `356,095,000` ps enclosed compute service): `off -> lower -> upper` runs `21 -> 20 -> 14` steps at `max_batch_size = 4`, raising summed TTFT `1,961,992,000 -> 2,253,667,000 -> 14,907,044,704` ps.
  - Across all `11` multi-rank cohorts (`TP8+EP8` x `6`, `TP4+EP4` x `2`, `TP2+EP2` x `2`, `TP8+EP1` x `1`), all `0 .. tp_size - 1` worker processes agree with `0` ps clock skew on batch membership, sampled request IDs, `RadixCache` hit reporting, and virtual-clock completion timestamps.
- **Single-rank byte-identity (`E4`, `E5`)**:
  - Enabling `require_tp_shard_match=True` when `tp_size == len(tp_ranks) == 1` preserves `step-records.jsonl` byte-for-byte against `require_tp_shard_match=False` on both `cross400_tp1_ep8_off_ideal` (SHA-256 `abec30fb084b238bac04a22f2d04fdb85fdd12b13f6f9b68accf3670b7e1cad1`) and `single_tp1_ep1_off_ideal` (SHA-256 `a5e0c8deeff1a12e52a133bb9693e6a6b09336d570d211de17adda4a547ce12b`).

## Ledgered Finding (`F1`: Whole-Step vs Per-Layer GOAL Nanosecond Truncation in `B2`)

- **Finding `F1`**: Prospective instance `B2` froze `cross_tp1_step0_kernel_ps = 98,937,000` ps and `intra_tp8_step0_kernel_ps = 75,283,000` ps (delta `-23,654,000` ps) by truncating the fused roofline estimates (`98,937,051` ps and `75,282,651` ps) once at the whole-step level (`// 1000 * 1000`). In actual execution, `SerialStepLowerer.timing` (`simllm/core/lowering.py`) divides a step's fused compute service across the model's `24` layers in whole GOAL nanoseconds (`per_layer_ns = compute_estimate_ps // (24 * 1000)`), producing `24 * 4,122 * 1,000 = 98,928,000` ps (`-9` ns) and `24 * 3,136 * 1,000 = 75,264,000` ps (`-19` ns), for an observed delta of `-23,664,000` ps (`10` ns wider than the whole-step truncation). Every byte-reduction and TTFT inequality in `B2` held as predicted (`132,464,640` bytes exact; `p0` TTFT `85,316,000 < 270,048,688` ps; summed TTFT `341,398,000 < 1,533,404,282` ps). Per SimLLM pre-registration rules, `B2` is retained unwidened as a `5/6` prospective score and the exact `24`-layer GOAL nanosecond closed form is verified separately in `PS1` (`1/1` post-specified).

## Residual Risks Beyond `SGL-27`

- Silicon-calibrated SGLang per-step kernel launch counts remain `SGL-24` (via `SGL-10`), wall-clock paced SGLang validation remains `SGL-4`, and measured cross-node MoE all-to-all fixed-cost calibration remains `TRAF-36`.

## Reproduction

```bash
"${SIMLLM_SGLANG_ENV:?set SIMLLM_SGLANG_ENV}/bin/python" \
  examples/sglang_tp_shard_alignment_v1/run_study.py \
  --htsim-rnic "${SIMLLM_HTSIM_RNIC:?set SIMLLM_HTSIM_RNIC}" \
  --txt2bin "${SIMLLM_TXT2BIN:?set SIMLLM_TXT2BIN}" \
  --out "${SIMLLM_DATA_ROOT:?set SIMLLM_DATA_ROOT}/sgl27-runs/repro"
```
