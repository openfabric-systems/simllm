# Deployment planning completeness v1 results (DEPLOY-3, DEPLOY-6, DEPLOY-7, DEPLOY-9, DEPLOY-10)

## Verdict

**PASS (`run1`, first scored execution, zero pre-scoring aborts, `calibration_claim: false`).**
Evaluated against untouched pre-implementation expectations-only freeze commit
`60d4d4a363c86d2c754bfe3bf1556f0576c915f9`
(`expectations.json` LF SHA-256
`1617bc7caba393cf19dd5dfcc2d938cd750cec388452dd20f2fd2ea4b1ac47d4`,
`expectations.md` LF SHA-256
`83689aa08650a7636ac1e351639249a23170070f85266d9a07bfad8adccdc7b7`),
all `4/4` fatal guards held, all `10/10` exact analytical oracles (`E1` through
`E10`) passed at `0 ps` and `0` digest residual, all `5/5` prospective
behavioral families (`B1` through `B5`) passed, and all `12/12` pre-artifact
refusal controls (`R1` through `R12`) passed (`results.json` SHA-256
`8107aac1d844b40ac7a754fe57ec4d4ae945dc014aa340c93578017cb020165b`, reproduced
byte for byte via `run_study.py --check`).

## Fatal guards

| Guard | Outcome | Evidence |
|---|---|---|
| `G1` Pre-implementation freeze chronology and clean tree | PASS | `60d4d4a363c86d2c754bfe3bf1556f0576c915f9` is an ancestor of `HEAD`, touched only `examples/deploy_planning_completeness_v1/`, and both `expectations.json` and `expectations.md` match their freeze blobs on a clean worktree |
| `G2` Locked deploy and predecessor study digests | PASS | All `8/8` locked SHA-256 digests (`simllm/deploy/estimator.py`, `simllm/deploy/frontier.py`, `deployment_scan_v1/results.json`, `frontier_comparison_v1/results.json`, both `frontier_comparison_v1` figures, and both Qwen3-32B-FP8 inventories) verified unchanged |
| `G3` Zero subprocess on single-process and isolated comparison lanes | PASS | `subprocess.Popen`, `os.posix_spawn`, and `multiprocessing.Process.start` were intercepted across `DEPLOY-3`, `DEPLOY-6`, `DEPLOY-7` (`enabled=False`), `DEPLOY-9`, and `DEPLOY-10` (`run_isolated_comparison_pricing`); `0` spawns fired |
| `G4` No `sglang` import or scheduler authority in `simllm.deploy` | PASS | `"sglang" not in sys.modules` throughout execution; `FORBIDDEN_SGLANG_SCHEDULER_FIELDS` (`10` scheduler knobs) rejected at candidate construction |

## Scored exact analytical oracles (`10/10` in separate class)

| Oracle | Task | Outcome | Observed value |
|---|---|---|---|
| `E1` SGLang disaggregated candidate identity and off-path | DEPLOY-3 | PASS | `candidate_key = 99d573c748646c0e1ae7b78121085e91f86112c3b28b24d08946256bcb2e6d2b`, field-equal to manual construction; `enabled=False` returns manual object untouched |
| `E2` SGLang combined-pool candidate identity and host packing | DEPLOY-3 | PASS | `candidate_key = 11a3ad25c6d4c579038647d6a71dd55fed09b948feebaccd096da6a15cfb15fa`; `structural_rendering=True` packs `2 x TP8` onto `16` GPUs across `2` hosts |
| `E3` Disabled collective profile `CORE-62` reproduction | DEPLOY-6 | PASS | `18/18` cells at `0 ps` max error (`3,448,398,380`, `4,257,218,560`, `8,234,981,205`, and `9,535,537,623 ps` spot literals exact) |
| `E4` Intra-node `B200_NCCL_2_27_LOCAL_PROFILE` crossover (`B = 8`, `128` all-reduces) | DEPLOY-6 | PASS | Endpoint bytes `(65,536, 98,304, 114,688)`, `intra_floor_ps` `(1,492,221,312, 2,195,067,776, 4,066,021,888)` ps, composed `step_ps` `(4,260,044,800, 2,195,067,776, 4,066,021,888)` ps |
| `E5` Cross-node `A100_NCCL_2_31_CROSS_NODE_SOCKET_DEDUP_PROFILE` (`2`-node `TP2`) | DEPLOY-6 | PASS | `fabric_floor_ps = 26,915,858,816 ps` (`128 x (40,140,799 + 170,139,348) ps`) |
| `E6` Multiprocess scan byte identity (`240 x 6 = 1,440` points, `4` `"spawn"` workers, `chunk_size = 17`) | DEPLOY-7 | PASS | Canonical `FrontierRecord` SHA-256 `462c504d...` identical across `scan(...)`, `enabled=False` (`0` spawns), and `enabled=True` (`4` workers) |
| `E7` Disabled generalized enumerator `frontier_comparison_v1` reproduction | DEPLOY-9 | PASS | `5,070` candidate keys (`cae60877...`) and `0.6`/`0.8`/`1.0` frontiers (`13`, `13`, `14` points; `50b583ae...`, `e1daf4ae...`, `e458d5b1...`) reproduced byte for byte |
| `E8` Generalized `(1, 2, 4, 8, 16)` width family and `5`-batch ladder (`32`-GPU H200 `e = 1.0`) | DEPLOY-9 | PASS | `8,475` candidates, `4,843` SLA-eligible points, `5`-point Pareto frontier `[p-tp1-w13-d-tp16-w1-b128, p-tp1-w11-d-tp16-w1-b64, p-tp8-w1-d-tp16-w1-b32, p-tp2-w2-d-tp16-w1-b8, p-tp1-w1-d-tp16-w1-b1]` at `[2,273,305,600, 1,344,878,933, 880,665,600, 532,505,600, 430,958,933]` ps |
| `E9` Zero-adapter preservation of `FrontierRecord`, plot contract, and figures | DEPLOY-10 | PASS | `prepare_comparison_plot_data` SHA-256 `ea77362966cdbeda070c114be06a822f510321c5d6818086870cc904acefb90d`, `FrontierRecord` bytes, and tracked `frontier-comparison.{pdf,png}` bytes preserved verbatim |
| `E10` Multi-adapter (`vllm`, `sglang`, `external-planner`) pricing isolation proof | DEPLOY-10 | PASS | `5` `MEASURED-EXTERNAL` rows attached; `0` subprocess attempts, `0` external terms in `EstimatorInputs` or priced stamps, and byte-invariant `priced_candidates_sha256` across `0`, `3`, and permuted adapter sets |

## Prospective behavioral families (`5/5` in separate class)

- `B1` (`PASS`): Matched SGLang and vLLM Qwen3-32B-FP8 disaggregated candidates
  produce distinct framework-stamped `candidate_key` digests while pricing to
  `0 ps` step difference.
- `B2` (`PASS`): Connecting `B200_NCCL_2_27_LOCAL_PROFILE` (`128` ring
  all-reduces per decode step) shifts the small-batch (`B = 8`, `64 KiB` per
  collective) Qwen3-32B H200 decode step minimum from `TP8`
  (`1,065,011,200 ps` ideal-link -> `4,066,021,888 ps` profiled) to `TP4`
  (`2,195,067,776 ps`), while at large batch (`B = 128`, `256 KiB` per
  collective) HBM bandwidth dominates (`18,186,444,800`, `9,093,222,400`, and
  `4,694,924,160 ps`) and `TP8` regains the minimum.
- `B3` (`PASS`): `scan_parallel` across `(workers, chunk_size)` pairs
  `{(1, 1), (2, 17), (4, 64)}` produces the identical canonical
  `FrontierRecord` SHA-256.
- `B4` (`PASS`): Generalized enumeration preserves caller-declared non-sorted
  width `(8, 2, 4)` and batch `(32, 8, 1)` order (`first_three_ids ==
  ["c-tp8-w1-b32", "c-tp8-w1-b8", "c-tp8-w1-b1"]`) and prices `"combined"`
  role-pool candidates cleanly.
- `B5` (`PASS`): Display-only comparison adapters preserve `None` x-coordinates
  on y-only external anchors (`y_only == True`, no `"x"` key invented in
  `prepare_plot_v3["y_only_anchor"]`) and leave `prepare_plot_v3["curves"]`
  unchanged.

## Refusal controls (`12/12` in separate class)

All `12` pre-registered refusal controls (`R1` non-`"sglang"` inventory, `R2`
SGLang scheduler-authority fields, `R3` tampered inventory SHA-256, `R4`
unattributed `CollectiveLatencyProfile`, `R5` out-of-envelope collective
payload, `R6` invalid worker/chunk/start-method config, `R7` duplicate/blank/zero
width or batch family, `R8` missing `ModelWork` width, `R9` missing network byte
partition width, `R10` tampered external `source_bytes` SHA-256, `R11` blank
external provenance pin, and `R12` `MEASURED-EXTERNAL` injection into isolated
pricing) failed closed before emitting a partial artifact.

## Closure

Closes `DEPLOY-3`, `DEPLOY-6`, `DEPLOY-7`, `DEPLOY-9`, and `DEPLOY-10`.
`DEPLOY-4`, `DEPLOY-5`, `DEPLOY-11`, `DEPLOY-25`, and `DEPLOY-26` retain their
measured-surface, H200 silicon calibration, three-rung frontier-distance, and
historical-archive precision scopes.
