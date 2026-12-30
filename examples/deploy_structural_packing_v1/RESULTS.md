# Structural placement, fabric rendering, and rendered host-packing feasibility results (DEPLOY-2)

Pre-registered study closing `DEPLOY-2` (`calibration_claim: false`).

## Chronology and artifact provenance

- Expectations-only freeze commit: `26174ccf79dd9012ef5db04a0040f69e34494a15`
  (`examples/deploy_structural_packing_v1/expectations.json` LF-normalized
  SHA-256 `104db5e9fd00e12133dc327fe234db9ee1427ecae978356079d971f8d76cd8ae`).
- Implementation and harness chronology (every external run directory preserved
  untouched under `$SIMLLM_DATA_ROOT/deploy2-runs/`):
  - `run1` (`37de0e28`), `run2` (`c167c266`), and `run3` (`88ad4b49`): pre-scoring
    harness aborts before any `results.json` was written (`KeyError` on
    `frozen_frontier["sweep"]`, `KeyError` on nested
    `row["accounting"]["analytical_step_ps"]`, and zero-collective width-16
    estimator setup in `B8`'s synthetic scan helper).
  - `run4` (`7f47936e`): `VOID` (`results.json` SHA-256
    `9f27c1165182074a70241493c8b050490a0d97bbe03accdfced122f1baa9374e`), where
    every behavioral (`10/10`), exact-oracle (`10/10`), and refusal (`6/6`) row
    evaluated clean, but `G4` checked a mis-counted `validated_manifest_count == 15`
    literal in `run_study.py` against `17` validated manifest pairs (that count
    literal was not in `expectations.json`).
  - `run5` (`c0739cb4a21c780196c3e83f7a39a6b6283af23d`, `26174ccf` strict
    ancestor): scored `verdict: "PASS"` (`results.json` SHA-256
    `e9451c7a56a9ecc49e25aeac37587e958d3b3ec1179b7977240e86a42283caca`).
  - `run6` (`23a69ce12413aa5c444f7b05c4d9a5d1c8abf472`, after moving
    `scan_with_placements` into `simllm/deploy/structural.py` so
    `simllm/deploy/frontier.py` stays byte-locked at its frozen SHA-256
    `31e827288d8adcd4a48978b2f8d1295824e8497bc560c2e0a6a50680b853ef5e`): scored
    `verdict: "PASS"` (`results.json` SHA-256
    `c80fa7507c39f968208d2d5dd91876d3bb11a27b35ec3a4f41be422242d78988`),
    reproducing every `run5` value across all `20` rendered manifest pairs.
- Portable reproduction command:

```bash
PYTHONPATH=. "$SIMLLM_VLLM_PYTHON" examples/deploy_structural_packing_v1/run_study.py \
  --out-dir "$SIMLLM_DATA_ROOT/deploy2-runs/run6"
```

## Mechanism summary

1. **Role-isolated physical host packing (`simllm/deploy/structural.py`):**
   `render_host_packing(candidate, gpus_per_node=8)` computes exact physical host
   counts per `PoolSpec` without mixing pool roles on one `FabricNodePlacement`
   or splitting an intra-node engine across hosts:
   - Sub-node or whole-node engines (`gpus_per_engine <= gpus_per_node`) require
     `gpus_per_node % gpus_per_engine == 0`, packing up to
     `gpus_per_node // gpus_per_engine` whole engines per host across
     `ceil(engines / engines_per_node)` hosts.
   - Multi-node engines (`gpus_per_engine > gpus_per_node`) require
     `gpus_per_engine % gpus_per_node == 0`, spanning
     `gpus_per_engine // gpus_per_node` dedicated hosts per engine.
   - Parallel factors must cover `gpus_per_engine` either as
     `tensor_parallel * pipeline_parallel * data_parallel` with
     `expert_parallel` dividing `tensor_parallel * data_parallel`, or as the
     `CORE-62` cross-TP-group MoE layout (`data_parallel == 1` and
     `gpus_per_engine == tensor_parallel * pipeline_parallel * expert_parallel`).
     Invalid layouts raise `StructuralPlacementError` and report the stable
     feasibility reason code `structural-placement-infeasible`.
2. **Structural placement and Clos fabric rendering (`render_candidate_manifests`):**
   Accepted candidates render into `simllm-placement-manifest-v1`
   (`PlacementManifest`) and `simllm-fabric-topology-v1`
   (`FabricTopologyManifest`) records joined by `candidate_key(candidate)`,
   projecting `candidate.fabric.inter_node_bits_per_second` onto the two-tier
   Clos endpoint and leaf-spine links when `render_physical_topology=True` and
   validating through `FabricTopologyManifest.validate()`,
   `DisaggregatedDeploymentManifests.validate()`, and `RankMapper`.
3. **Feasibility and frontier scan integration (`check_feasibility`, `ScanInputs`, `scan`, `scan_with_placements`):**
   `structural_rendering=False` (default) preserves the one-engine-per-node
   arithmetic (`required_nodes = sum(pool.engines)`), `FeasibilityReport`
   equality, and `FrontierRecord` JSON bytes identically. Enabling
   `structural_rendering=True` evaluates `BUDGET_NODES_EXCEEDED` against
   `host_packing.total_nodes`, attaches `host_packing` plus (for accepted
   candidates only) `RenderedCandidateManifests`, and returns accepted
   manifest pairs from `scan_with_placements` in 1-to-1 `candidate_key` order.

## Separate evidence classes (never summed)

| Evidence class | Tally | Details |
|---|---:|---|
| Fatal guards (`G1..G6`, unscored) | `6 / 6` held | `G1` external `--out-dir` and frozen `expectations.json` SHA-256/ancestry; `G2` `0` intercepted `subprocess.Popen` / `os.posix_spawn` calls; `G3` `structural_rendering=False` equality and `CORE-62` `FrontierRecord` SHA-256 `289de66526ca9022a01f13152553f8adcc48fc9eea12b4e8d510a136c4a88fdc`; `G4` manifest and `RankMapper` totality across all `20` rendered candidate pairs; `G5` `0` emitted manifests or points across `9` rejected candidates; `G6` all `4` pinned chronology SHA-256 digests unchanged |
| Scored prospective behavioral instances (`B1..B10`) | `10 / 10` passed | `B1` `16`-GPU (`2`-host) tightening (`max_nodes=1` rejected when enabled, accepted at `max_nodes=2` with `10` switches and `32` links); `B2` `72`-GPU (`9`-host, `EP72`) tightening (`max_nodes=8` rejected when enabled, accepted at `max_nodes=9` with `17` switches and `144` links); `B3` sub-node packing unlocking `8xTP2 + 4xTP4` on `4` `8`-GPU hosts (`2` prefill + `2` decode hosts, `0` cross-host TP pairs); `B4` role-isolated tail-host fragmentation refusing `3xTP2 + 13xTP2` (`32` GPUs requiring `1 + 4 = 5 > 4` hosts); `B5` `gpus_per_node` `{8 -> 4}` host-capacity sweep (`3 -> 6` hosts); `B6` `{100G, 200G, 400G}` Clos link-rate projection with invariant `PlacementManifest`; `B7` `render_physical_topology` `{False, True}` toggle; `B8` `5`-candidate `scan_with_placements` filtering (`3` accepted, `2` rejected) and `candidate_key` bijection; `B9` `RankMapper.is_intra_node` locality across packed hosts; `B10` single-node `EP8` vs multi-node `EP72` `ep` group projection |
| Exact-oracle preservation and equivalence rows (`E1..E4`, unscored) | `10 / 10` exact | `E1` `3/3` field-exact equality between `render_candidate_manifests` on `16P + 40D` (`448` ranks, `56` nodes, `64` switches, `896` links) and `simllm.placement.disaggregated_manifests` (physical topology on and off); `E2` `3/3` (`18` points) `CORE-62` analytic `step_ps` exactness; `E3` `2/2` GPU and host conservation identities; `E4` `2/2` `PlacementManifest` save/load and candidate wire `candidate_key` round-trips |
| Scored refusal controls (`R1..R6`) | `6 / 6` passed | Non-partition sub-node width `W=6, G=8` (`R1`), non-multiple multi-node width `W=12, G=8` (`R2`), parallel product mismatch (`R3`), non-dividing `expert_parallel=3` (`R4`), canonical 5-reason ordering (`R5`), and `4/4` invalid boolean/integer option refusals (`R6`) |

## Scope boundary

This closure wires accepted `DeploymentCandidate` declarations into the
structural `PlacementManifest` and `FabricTopologyManifest` renderers and
returns rendered role-isolated host packing to feasibility (`DEPLOY-2`) while
preserving the one-engine-per-node off path (`structural_rendering=False`).
End-to-end promotion of frontier points into execution and simulation run
records (`DEPLOY-8`) and three-rung estimate-versus-simulation-versus-silicon
frontier distance closure (`DEPLOY-25`) remain with their registered tasks.
