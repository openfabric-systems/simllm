# Pre-Registered Expectations: Composed SGLang Tensor-Parallel Shard Alignment (`sglang_tp_shard_alignment_v1`)

## Task and Scope

- **Task**: `SGL-27` (`Precision; P1; M`) in `docs/modules/adapters-sglang.md`
- **Calibration claim**: `false` (`calibration_claim: false`; this study closes the framework-versus-declared tensor-parallel shard width alignment gap on the live SGLang adapter chain without claiming silicon kernel or cross-node collective calibration, which remain `SGL-4`, `SGL-24`, and `TRAF-36`)
- **Pinned environment**:
  - SGLang commit: `bfeae4e79a8dc4600e006f1a5fbc85321a01c1a3`
  - Model snapshot: `ibm-granite/granite-3.0-1b-a400m-instruct` (`ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445`: `24` layers, `hidden_size=1024`, `intermediate_size=512`, `num_heads=16`, `num_kv_heads=8`, `head_size=64`, `vocab_size=49155`, `dtype_bytes=2`, `num_experts=32`, `top_k=8`, `moe_intermediate_size=512`)
  - Tracked routing fixture: `examples/sglang_composed_deployment_v1/fixtures/routing-trace.jsonl` (SHA-256 `da0096b696564f365003d11565f4cbc5bed33ab47f7236c52b3ca7c989fd4982`)
  - Arrival-gated workload: `4` requests `("p0", "p1", "p2", "p3")`, `8` prompt tokens each, `12` generated tokens each, `1,000,000,000` ps (`1.0` ms) arrival spacing, `chunked_prefill_size=-1`, `page_size=1`, `random_seed=173`

## Swept Parameters (Two Independent Axes, `16` Live Cells)

1. **Executed SGLang TP/EP shard topology (`tp_size == len(tp_ranks)` enforced via `require_tp_shard_match=True`):**
   - `intra_tp8_ep8`: `tp_size=8, ep_size=8`, `8` live `gloo`-joined SGLang `Scheduler` + `RadixCache` + `SimTpModelWorker` processes, `tp_ranks == ep_ranks == (0..7)`, `hostnames = ("node-0",) * 8`, per-rank `ModelDims` `(num_heads=2, num_kv_heads=1, intermediate_size=64, local_num_experts=4)`
   - `intra_tp4_ep4`: `tp_size=4, ep_size=4`, `4` live `gloo`-joined processes, `tp_ranks == ep_ranks == (0..3)`, `hostnames = ("node-0",) * 4`, per-rank `ModelDims` `(num_heads=4, num_kv_heads=2, intermediate_size=128, local_num_experts=8)`
   - `intra_tp2_ep2`: `tp_size=2, ep_size=2`, `2` live `gloo`-joined processes, `tp_ranks == ep_ranks == (0, 1)`, `hostnames = ("node-0",) * 2`, per-rank `ModelDims` `(num_heads=8, num_kv_heads=4, intermediate_size=256, local_num_experts=16)`
   - `intra_tp8_pure`: `tp_size=8, ep_size=1`, `8` live `gloo`-joined processes, `tp_ranks = (0..7)`, `ep_ranks = None`, `hostnames = ("node-0",) * 8`, per-rank `ModelDims` `(num_heads=2, num_kv_heads=1, intermediate_size=64, local_num_experts=32)`
   - `cross400_tp1_ep8`: `tp_size=1, ep_size=1`, `1` live process, `tp_ranks = (0,)`, `ep_ranks = (0..7)`, `hostnames = ("node-0" .. "node-7")` at `400` Gbit/s, per-rank `ModelDims` `(num_heads=16, num_kv_heads=8, intermediate_size=512, local_num_experts=4)` (plus `compat_cross400_tp1_ep8_off_ideal` with `require_tp_shard_match=False` on `build_in_process_scheduler`)
   - `single_tp1_ep1`: `tp_size=1, ep_size=1`, `1` live process, `tp_ranks = (0,)`, `ep_ranks = None`, `hostnames = ("node-0",)`, per-rank `ModelDims` `(num_heads=16, num_kv_heads=8, intermediate_size=512, local_num_experts=32)` (plus `compat_single_tp1_ep1_off_ideal` with `require_tp_shard_match=False`)

2. **Collective fixed-cost envelope arm (`off`, `lower`, `upper`) and host initiation arm (`ideal`, `turing-cuda-graph` at `440` launches = `356,095,000` ps enclosed compute service).**

## Closed-Form Per-Rank Byte Decomposition (`step 0`, Single `8`-Token Prefill)

- **`tp_size=1` with `ep_world=8` (`num_heads=16, num_kv_heads=8, local_num_experts=4`)**:
  - `attn_gemm = 150,994,944` bytes
  - `mlp_gemm = 301,989,888` bytes
  - `lm_head = 100,669,440` bytes
  - `kv_read = 393,216` bytes
  - **Total = `554,047,488` bytes** (`98,937,000` ps `kernel_ps` on `b100` at `0.7` roofline efficiency)
- **`tp_size=8` with `ep_world=8` (`num_heads=2, num_kv_heads=1, local_num_experts=4`)**:
  - `attn_gemm = 18,874,368` bytes (`-132,120,576` bytes of tensor-parallel attention weight)
  - `mlp_gemm = 301,989,888` bytes (`0` byte change)
  - `lm_head = 100,669,440` bytes (`0` byte change)
  - `kv_read = 49,152` bytes (`-344,064` bytes of KV from `8 -> 1` KV heads)
  - **Total = `421,582,848` bytes** (`75,283,000` ps `kernel_ps` on `b100` at `0.7` roofline efficiency; total reduction `132,464,640` bytes = `132,120,576 + 344,064`)
- **Intermediate and pure-TP widths (`step 0`, `8`-token prefill)**:
  - `intra_tp4_ep4`: `742,496,256` bytes (`37,748,736 + 603,979,776 + 100,669,440 + 98,304`)
  - `intra_tp2_ep2`: `1,384,323,072` bytes (`75,497,472 + 1,207,959,552 + 100,669,440 + 196,608`)
  - `intra_tp8_pure`: `2,535,512,064` bytes (`18,874,368 + 2,415,919,104 + 100,669,440 + 49,152`)
  - `single_tp1_ep1`: `2,667,976,704` bytes (`150,994,944 + 2,415,919,104 + 100,669,440 + 393,216`; exact `+132,464,640` byte delta over `intra_tp8_pure`)

## Evidence Classes (Reported Strictly Separately, Never Summed)

- **Fatal guards (`G1..G6`)**: frozen SHA-256 and git ancestry, pinned SGLang `bfeae4e` / Granite `ffec3c35` / routing fixture SHA-256, real `gloo` `tp_group` (`world_size == tp_size`) and stock `Scheduler` + `RadixCache` + `SimTpModelWorker` across all `0 .. tp_size - 1` ranks, `0` ps step/TTFT/TPOT medium attribution conservation, `0` fabric runs on all-intra cells and real `htsim_rnic` execution on `cross400` cells, and clean worktree discipline.
- **Exact-oracle rows (`E1..E10`)**: exact `421,582,848` vs `554,047,488` (`132,120,576 + 344,064`) byte decomposition (`E1`, `E10`), exact byte ladder across `{2, 4, 8}` and `(1, 1)` (`E2`), exact `ps.tp_size == ps.attn_tp_size == tp_group.world_size == len(tp_ranks)` across all `14` shard-aligned cells (`E3`), byte-for-byte single-rank artifact identity when `tp_size == len(tp_ranks) == 1` on both `cross400` (`E4`) and collective-free `single_tp1_ep1` (`E5`), exact collective/artifact/byte/surcharge inventories (`E6`, `E7`), `0` ps independent stdlib metric recomputation (`E8`), and exact parity of the live 8-rank `intra_tp8_ep8_*` cohort's step trajectory with the width-8-priced model (`E9`).
- **Prospective behavioral instances (`B1..B6` across `BF1..BF3`)**: monotone byte and `kernel_ps` scaling across shard widths (`B1`), `-132,464,640` byte / `-23,654,000` ps step-0 compute shift and TTFT ordering between aligned `TP8+EP8` and `TP1+EP8` (`B2`), closed-loop batching feedback across `off -> lower -> upper` on the live 8-rank cohort (`B3`), `turing-cuda-graph` vs `ideal` host floor response (`B4`), `0` ps cross-rank batch/token/RadixCache/clock consensus across all multi-rank cohorts (`B5`), and preservation of the constant-matched intra-vs-cross summed-TTFT bracket containing `1.0` (`B6`).
- **Refusal controls (`R1..R5`)**: `require_tp_shard_match=True` rejects `tp_size=1` with `tp_ranks=(0..7)` (`R1`), rejects `tp_size=8` with `tp_ranks=(0,)` or `(0..3)` (`R2`), rejects unsharded `554,047,488`-byte `tp=1` `ModelDims` on a `tp_size=8` worker (`R3`), rejects non-`bool` `require_tp_shard_match` or indivisible `(tp_size, ep_size)` cohort configurations (`R4`), and preserves the `BACK-44` refusal on `tp_ranks=(0, 1)` with `ep_ranks=(0, 1, 2, 3)` (`R5`).
