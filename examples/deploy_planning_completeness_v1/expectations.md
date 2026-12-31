# Deployment planning completeness v1 expectations (DEPLOY-3, DEPLOY-6, DEPLOY-7, DEPLOY-9, DEPLOY-10)

Frozen before creating `simllm/deploy/planning_extensions.py`, editing
`simllm/deploy/__init__.py`, adding unit tests, or authoring the study harness.
This study validates the five backend-free planning-rung completeness
extensions while keeping `simllm/deploy/estimator.py`,
`simllm/deploy/frontier.py`, `examples/deployment_scan_v1/results.json`, and
`examples/frontier_comparison_v1` artifacts byte-locked at their tracked
SHA-256 digests (`calibration_claim: false`).

## Scope

1. **DEPLOY-3 (SGLang candidate construction without scheduler authority):**
   Construct strict `DeploymentCandidate` specs from SGLang role configurations
   (`disaggregation_mode` in `{"null", "prefill", "decode"}` or explicit pool
   declarations) and content-addressed `ModelKernelInventory` records with
   `framework.id == "sglang"`, without importing `sglang` inside
   `simllm.deploy` or admitting scheduler knobs (`schedule_policy`,
   `chunked_prefill_size`, `max_running_requests`, `schedule_conservativeness`,
   `disable_radix_cache`) into `DeploymentCandidate`. When disabled, return the
   manual `DeploymentCandidate` unchanged.
2. **DEPLOY-6 (Wave P-2 analytical collective profile pricing connection):**
   Connect `CollectiveLatencyProfile` (`simllm.traffic`) and `CollectiveWork` /
   `critical_collective_endpoint_bytes` together with `RooflineProvider`
   (`simllm.compute`) to deployment decode-step and frontier pricing. When
   disabled (`enabled=False`), delegate directly to `estimate_decode_step` and
   `scan`, preserving the three frozen byte partitions (`8`, `16`, `72`), link
   floors, and every baseline `CORE-62` estimate at `0 ps` residual.
3. **DEPLOY-7 (Wave P-2 optional multiprocess scan runner):**
   Provide `MultiprocessScanConfig` and `scan_parallel` for large candidate
   grids using deterministic chunk partitioning and exact wire reconstruction.
   When disabled (`enabled=False`), execute the single-process `scan` path with
   zero subprocess creations (`0` intercepted `subprocess.Popen`,
   `os.posix_spawn`, or `multiprocessing.Process` calls) and byte-identical
   candidate order, batch order, exact `Fraction` coordinates, `EstimateStamp`
   records, and `rejection_reasons`.
4. **DEPLOY-9 (Generalized source-stamped candidate enumeration):**
   Generalize deployment candidate enumeration beyond the frozen `TP2`, `TP4`,
   `TP8` widths, positive role-worker splits, and `15`-point decode batch ladder
   of `frontier_comparison_v1`. Accept caller-declared, source-stamped width
   families (including optional source-stamped byte partitions and `"combined"`
   role pools) and batch families in deterministic caller order, reject any
   width whose `ModelWork` or network byte partition is unavailable, and
   reproduce all `5,070` frozen candidate keys and all three `0.6`, `0.8`, and
   `1.0` frontiers byte for byte when disabled (`enabled=False`).
5. **DEPLOY-10 (Display-only external planner and serving comparison adapters):**
   Add display-only comparison adapters (`vllm-benchmark-serving-json-v1`,
   `sglang-bench-serving-jsonl-v1`, and `external-planner-csv-v1`, plus the
   legacy `aiconfigurator-csv-v1` projection) that pin `tool`, `tool_version`,
   `database`, `workload`, and `source_bytes` SHA-256, stamp every emitted row
   `MEASURED-EXTERNAL`, and prove via both process-creation interception and
   `EstimatorInputs` / `EstimateStamp` inspection that zero external rows enter
   pricing. With no adapter selected (`adapters=()`), preserve the accepted
   `FrontierRecord`, plot contract JSON, and tracked figure bytes verbatim.

## Fatal guards

- `G1`: This freeze commit is a strict ancestor of `HEAD`, modifies only files
  under `examples/deploy_planning_completeness_v1/`, and both
  `expectations.json` and `expectations.md` remain byte-identical (LF SHA-256)
  to their freeze blobs on a clean worktree.
- `G2`: All eight locked digests in `locked_files_sha256` (`estimator.py`,
  `frontier.py`, `deployment_scan_v1/results.json`,
  `frontier_comparison_v1/results.json`, both `frontier_comparison_v1` figure
  files, and both Qwen3-32B-FP8 vLLM and SGLang inventories) match before any
  scored family runs.
- `G3`: Process creation (`subprocess.Popen`, `os.posix_spawn`, and
  `multiprocessing.Process.start`) is intercepted across all single-process
  pricing paths (`DEPLOY-3`, `DEPLOY-6`, `DEPLOY-7` `enabled=False`,
  `DEPLOY-9`, and `DEPLOY-10` `run_isolated_comparison_pricing`) and fires `0`
  times.
- `G4`: Importing and running `simllm.deploy.planning_extensions` leaves
  `sglang` absent from `sys.modules` and admits zero scheduler-decision fields
  into `DeploymentCandidate`.

## Exact analytical oracles (`E1` through `E10`)

- `E1`: SGLang disaggregated candidate `sglang-qwen3-32b-p5x4-d3x4` built from
  tracked SGLang inventory
  `d25471742a987e31d872dc6fbf8c60ee8746ba17eb25e95a245689064ed3a8d7` has exact
  `candidate_key`
  `99d573c748646c0e1ae7b78121085e91f86112c3b28b24d08946256bcb2e6d2b`, matches
  manual construction field for field, and returns the manual candidate
  untouched when `enabled=False`.
- `E2`: SGLang combined-pool candidate `sglang-qwen3-32b-comb-2x8`
  (`disaggregation_mode="null"`, `tp_size=8`, `workers=2`) has exact
  `candidate_key`
  `11a3ad25c6d4c579038647d6a71dd55fed09b948feebaccd096da6a15cfb15fa` and packs
  onto `16` GPUs across `2` hosts (`8` GPUs per host).
- `E3`: With `CollectiveProfilePricingConfig(enabled=False)`, all `18`
  `CORE-62` compatibility cells match `examples/deployment_scan_v1/results.json`
  with `0 ps` maximum error (`3,448,398,380`, `4,257,218,560`,
  `8,234,981,205`, and `9,535,537,623 ps` spot literals verified).
- `E4`: On Qwen3-32B-FP8 H200 (`e = 1.0`, `B = 8`, `128` ring all-reduces per
  step at `65,536` bytes payload each), `B200_NCCL_2_27_LOCAL_PROFILE` yields
  ring endpoint bytes `(65,536, 98,304, 114,688)`, `intra_floor_ps` values
  `(1,492,221,312, 2,195,067,776, 4,066,021,888)` ps, and composed `step_ps`
  values `(4,260,044,800, 2,195,067,776, 4,066,021,888)` ps across `(TP2, TP4,
  TP8)`.
- `E5`: For `2`-node `1`-GPU-per-node `TP2` (`crosses_fabric=True`, `128` ring
  all-reduces at `65,536` bytes each),
  `A100_NCCL_2_31_CROSS_NODE_SOCKET_DEDUP_PROFILE` charges
  `40,140,799 + 170,139,348 = 210,280,147 ps` per collective and exact
  `26,915,858,816 ps` `fabric_floor_ps`.
- `E6`: Across a `240`-candidate by `6`-batch scan (`1,440` operating points
  plus rejected candidates), `scan_parallel` with `enabled=True, max_workers=4,
  chunk_size=17, start_method="spawn"` produces canonical `FrontierRecord` JSON
  byte-identical to `enabled=False` and `scan(...)`.
- `E7`: With `GeneralizedEnumerationConfig(enabled=False)`, enumeration emits
  the exact `5,070` frozen candidate keys
  (`cae60877627493e51f6dc8c0bdd757537c1b5e3cced628096379a4ada946e940`) and
  reproduces all three frozen `0.6`, `0.8`, and `1.0` Pareto frontiers (`13`,
  `13`, and `14` points; digests `50b583ae...`, `e1daf4ae...`, and
  `e458d5b1...`).
- `E8`: Enabling generalized width family `(1, 2, 4, 8, 16)` with declared
  zero-byte partitions and batch family `(1, 8, 32, 64, 128)` under the
  `32`-GPU Qwen3-32B H200 `e = 1.0` budget enumerates `8,475` candidates,
  `4,843` SLA-eligible points, and the exact `5`-point Pareto frontier
  `[p-tp1-w13-d-tp16-w1-b128, p-tp1-w11-d-tp16-w1-b64, p-tp8-w1-d-tp16-w1-b32,
  p-tp2-w2-d-tp16-w1-b8, p-tp1-w1-d-tp16-w1-b1]` at decode steps
  `[2,273,305,600, 1,344,878,933, 880,665,600, 532,505,600, 430,958,933]` ps.
- `E9`: With `adapters=()`, `attach_display_only_comparisons` preserves
  `FrontierRecord` bytes identically, `prepare_comparison_plot_data` matches
  `ea77362966cdbeda070c114be06a822f510321c5d6818086870cc904acefb90d`, and
  tracked `frontier_comparison_v1` figure files remain byte-identical.
- `E10`: Pinned `vllm-benchmark-serving-json-v1`,
  `sglang-bench-serving-jsonl-v1`, and `external-planner-csv-v1` payloads parse
  into `MEASURED-EXTERNAL` rows and `ExternalAnchor` overlays while
  `run_isolated_comparison_pricing` proves `0` subprocess spawns, `0`
  `MEASURED-EXTERNAL` terms in `EstimatorInputs` or priced stamps, and `0`
  priced-byte sensitivity to adding, permuting, or removing external adapters.

## Prospective behavioral families (`B1` through `B5`)

- `B1`: Matched SGLang and vLLM Qwen3-32B-FP8 candidates carry distinct
  framework-stamped `candidate_key` digests while pricing to `0 ps` step
  difference under framework-neutral inventory projections.
- `B2`: Connecting `B200_NCCL_2_27_LOCAL_PROFILE` (`128` all-reduces per step)
  flips the small-batch (`B = 8`, `65,536` B per collective) Qwen3-32B H200
  decode step optimum from `TP8` (`1,065,011,200 ps` ideal-link ->
  `4,066,021,888 ps` profiled) to `TP4` (`2,195,067,776 ps`), while at large
  batch (`B = 128`, `262,144` B per collective across `128` collectives, where
  HBM roof is `18,186,444,800`, `9,093,222,400`, and `4,546,611,200 ps` and
  profiled `TP8` is `4,694,924,160 ps`) `TP8` regains the step-time minimum.
- `B3`: `scan_parallel` across worker counts `{1, 2, 4}` and chunk sizes
  `{1, 17, 64}` produces identical canonical `FrontierRecord` SHA-256 digests.
- `B4`: Generalized enumeration preserves caller-declared non-sorted width and
  batch order (`(8, 2, 4)` and `(32, 8, 1)`) deterministically and prices
  `"combined"` role-pool enumerations alongside `"disaggregated"` splits.
- `B5`: Display-only comparison adapters preserve `None` x-coordinates on
  y-only external rows (`ExternalAnchor.y_only == True`) without inventing an x
  coordinate and project paired plus y-only external overlays cleanly into
  `prepare_plot_v3`.

## Refusal and mutation controls (`R1` through `R12`)

- `R1`: Passing a `"vllm"` inventory to SGLang candidate construction raises
  `ValueError`.
- `R2`: Passing SGLang scheduler-authority fields (`schedule_policy`,
  `chunked_prefill_size`, `max_running_requests`, `disable_radix_cache`) into
  SGLang candidate construction raises `ValueError`.
- `R3`: Passing an inventory whose canonical SHA-256 disagrees with its
  declared `inventory_sha256` raises `ValueError`.
- `R4`: Connecting an unattributed `CollectiveLatencyProfile` (`provenance=None`)
  raises `ValueError`.
- `R5`: Pricing a width or per-collective payload outside a connected
  `CollectiveLatencyProfile`'s calibrated participant set or endpoint-byte
  envelope raises `ValueError`.
- `R6`: `MultiprocessScanConfig` rejects `max_workers < 1`, `chunk_size < 1`,
  booleans in integer fields, or unknown start methods.
- `R7`: `DeclaredWidthFamily` and `DeclaredBatchFamily` reject blank sources,
  duplicate entries, or nonpositive integers.
- `R8`: Generalized enumeration rejects a declared width whose `ModelWork`
  entry is missing from the supplied work family.
- `R9`: Generalized enumeration rejects a declared width whose network byte
  partition is absent from both frozen and caller-declared partition tables.
- `R10`: External comparison adapters reject `1`-byte tampered `source_bytes`
  against `expected_source_sha256`.
- `R11`: External comparison adapters reject pins with blank `tool`,
  `tool_version`, `database`, or `workload_id`, or rows with nonpositive
  throughput coordinates.
- `R12`: `run_isolated_comparison_pricing` raises `ValueError` if a caller
  attempts to feed a `MEASURED-EXTERNAL` surface or external adapter digest
  into `EstimatorInputs` during an isolated comparison scan.
