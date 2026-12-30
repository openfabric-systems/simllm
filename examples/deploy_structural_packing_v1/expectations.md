# Structural placement, fabric rendering, and rendered host-packing feasibility expectations (DEPLOY-2)

Frozen before editing `simllm/deploy/` or creating `simllm/deploy/structural.py`,
unit tests, or `examples/deploy_structural_packing_v1/run_study.py`, and before
executing any study run (`calibration_claim: false`).

## Mechanism and structural contracts

1. **Role-isolated host packing (`simllm/deploy/structural.py`):**
   - Each `PoolSpec` (`role` in `{"prefill", "decode", "combined"}`) packs onto
     dedicated role-owned physical hosts of capacity `gpus_per_node` (default `8`
     GPUs/host) without mixing pool roles on one `FabricNodePlacement` and
     without splitting an intra-node engine across hosts:
     - When `gpus_per_engine <= gpus_per_node`: requires
       `gpus_per_node % gpus_per_engine == 0`, packing up to
       `engines_per_node = gpus_per_node // gpus_per_engine` whole engines per
       host across `ceil(engines / engines_per_node)` physical hosts.
     - When `gpus_per_engine > gpus_per_node`: requires
       `gpus_per_engine % gpus_per_node == 0`, spanning each engine across
       `nodes_per_engine = gpus_per_engine // gpus_per_node` dedicated physical
       hosts (`engines * nodes_per_engine` hosts for the pool).
   - Within each engine (`W = gpus_per_engine`), parallel factors must cover `W`
     either via `W == tensor_parallel * pipeline_parallel * data_parallel` with
     `(tensor_parallel * data_parallel) % expert_parallel == 0`, or via the
     `CORE-62` cross-TP-group MoE form `data_parallel == 1` and
     `W == tensor_parallel * pipeline_parallel * expert_parallel`. Violating
     either parallel coverage or host-boundary alignment is refused with the
     stable feasibility reason code `structural-placement-infeasible`.
2. **Placement and fabric rendering (`render_candidate_manifests`):**
   - Accepted candidates render directly into validated
     `simllm-placement-manifest-v1` (`PlacementManifest`) and
     `simllm-fabric-topology-v1` (`FabricTopologyManifest`) pairs joined by
     `candidate_key(candidate)`, projecting `candidate.fabric.inter_node_bits_per_second`
     onto the two-tier Clos endpoint and leaf-spine `FabricLink` entries when
     `render_physical_topology=True` and reproducing
     `simllm.placement.disaggregated_manifests(prefill_nodes=16, decode_nodes=40, gpus_per_node=8)`
     rank for rank and link for link on the 448-rank target deployment.
3. **Feasibility and frontier scan integration (`check_feasibility`, `ScanInputs`, `scan`, `scan_with_placements`):**
   - With `structural_rendering=False` (the default), `check_feasibility` and
     `scan` preserve the declared one-engine-per-node arithmetic
     (`required_nodes = sum(pool.engines)`), `FeasibilityReport` equality, and
     `FrontierRecord` wire bytes identically.
   - With `structural_rendering=True`, `check_feasibility` evaluates
     `BUDGET_NODES_EXCEEDED` against `host_packing.total_nodes`, attaches
     `host_packing` and (for accepted candidates only) the validated
     `RenderedCandidateManifests`, and `scan_with_placements` returns
     `(FrontierRecord, tuple[RenderedCandidateManifests, ...])` joined 1-to-1 by
     `candidate_key` across accepted candidates.

## Separate evidence classes (never summed)

1. **Fatal guards (`G1..G6`, `6` guards, unscored):** external `--out-dir` and
   frozen `expectations.json` ancestry/SHA-256; armed `subprocess.Popen` /
   `os.posix_spawn` zero-subprocess interception; `structural_rendering=False`
   equality and byte preservation; `FabricTopologyManifest.validate()`,
   `DisaggregatedDeploymentManifests.validate()`, and `RankMapper` totality on
   every rendered candidate; zero emitted manifests or points on rejected
   candidates; and SHA-256 locks on all four pinned `deployment_scan_v1` /
   `deployment_frontier_v1` chronology files.
2. **Scored prospective behavioral instances (`B1..B10`, `10` instances):**
   multi-node engine budget tightening at `16` GPUs (`2` hosts, `B1`) and `72`
   GPUs (`9` hosts, `B2`); sub-node packing unlocking `8xTP2 + 4xTP4` on `4`
   `8`-GPU hosts (`B3`); role-isolated tail-host fragmentation refusal on
   `3xTP2 + 13xTP2` (`32` GPUs requiring `1 + 4 = 5 > 4` hosts, `B4`);
   `gpus_per_node` `{8 -> 4}` host-capacity sweep (`3 -> 6` hosts, `B5`);
   `{100G, 200G, 400G}` Clos link-rate projection (`B6`);
   `render_physical_topology` `{False, True}` toggle (`B7`); 5-candidate mixed
   `scan_with_placements` filtering and `candidate_key` bijection (`B8`);
   `RankMapper.is_intra_node` locality over packed sub-node TP groups (`B9`);
   and single-node (`EP8`) versus multi-node (`EP72`) MoE `ep` group projection
   (`B10`).
3. **Exact-oracle preservation and equivalence rows (`E1..E4`, `10` rows,
   unscored):** `16P + 40D` `448`-rank exact equivalence against
   `disaggregated_manifests` (`E1`), `18`-point `CORE-62` scan exactness (`E2`),
   host-packing conservation identities (`E3`), and JSON/save-load round-trip
   determinism (`E4`).
4. **Scored refusal controls (`R1..R6`, `6` instances):** non-partition sub-node
   width (`R1`), non-multiple multi-node width (`R2`), parallel-factor mismatch
   (`R3`), non-dividing `expert_parallel` (`R4`), canonical multi-reason
   ordering (`R5`), and invalid option types/ranges (`R6`).
