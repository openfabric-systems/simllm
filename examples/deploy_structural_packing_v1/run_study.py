#!/usr/bin/env python3
"""Scored backend-free study runner for DEPLOY-2 structural host packing and rendering."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from simllm.deploy import (
    BUDGET_GPUS_EXCEEDED,
    BUDGET_NODES_EXCEEDED,
    HBM_CAPACITY_EXCEEDED,
    PIPELINE_PARALLEL_UNPRICED,
    STRUCTURAL_PLACEMENT_INFEASIBLE,
    BudgetSpec,
    DeploymentCandidate,
    EnvelopeSpec,
    EstimatorInputs,
    FabricSpec,
    FeasibilityReport,
    ModelRef,
    ModelWork,
    PoolSpec,
    ScanInputs,
    SlaSpec,
    StructuralPlacementError,
    WorkloadPoint,
    candidate_from_json,
    candidate_key,
    candidate_to_json,
    check_feasibility,
    frontier_record_to_json,
    render_candidate_manifests,
    scan,
    scan_with_placements,
)
from simllm.placement import (
    DisaggregatedDeploymentManifests,
    RankMapper,
    disaggregated_manifests,
)
from simllm.placement.manifest import PlacementManifest

ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
EXPECTED_FREEZE_COMMIT = "26174ccf79dd9012ef5db04a0040f69e34494a15"
EXPECTED_FROZEN_SHA256 = (
    "104db5e9fd00e12133dc327fe234db9ee1427ecae978356079d971f8d76cd8ae"
)


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _canonical_sha256(obj: Any) -> str:
    raw = (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()


@contextlib.contextmanager
def _forbid_subprocesses(counter: list[int]):
    orig_popen = subprocess.Popen
    orig_spawn = getattr(os, "posix_spawn", None)

    def _blocked(*_args: Any, **_kwargs: Any) -> Any:
        counter[0] += 1
        raise RuntimeError("subprocess creation is forbidden in simllm.deploy")

    subprocess.Popen = _blocked  # type: ignore[assignment]
    if orig_spawn is not None:
        os.posix_spawn = _blocked  # type: ignore[assignment]
    try:
        yield
    finally:
        subprocess.Popen = orig_popen  # type: ignore[assignment]
        if orig_spawn is not None:
            os.posix_spawn = orig_spawn  # type: ignore[assignment]


def _load_scan_study_module():
    path = ROOT / "examples" / "deployment_scan_v1" / "run_study.py"
    spec = importlib.util.spec_from_file_location("_deploy_scan_v1_helper", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("unable to load deployment_scan_v1/run_study.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_candidate(
    candidate_id: str,
    pools: tuple[PoolSpec, ...],
    *,
    framework: str = "vllm",
    inter_bps: int = 400_000_000_000,
    max_gpus: int | None = None,
    max_nodes: int | None = None,
) -> DeploymentCandidate:
    return DeploymentCandidate(
        candidate_id=candidate_id,
        model=ModelRef(
            framework=framework,
            model_id="Qwen/Qwen3-32B-FP8",
            inventory_sha256="b" * 64,
        ),
        pools=pools,
        fabric=FabricSpec(
            inter_node_bits_per_second=inter_bps,
            intra_node_bytes_per_second=450_000_000_000,
        ),
        workload=WorkloadPoint(
            arrival_rate_rps=100,
            prompt_tokens=512,
            output_tokens=32,
            kv_context_tokens=2048,
        ),
        sla=SlaSpec(tpot_target_ps=None, ttft_target_ps=None),
        budget=BudgetSpec(max_gpus=max_gpus, max_nodes=max_nodes),
    )


def _sizing(candidate: DeploymentCandidate) -> tuple[dict[str, int], dict[str, int]]:
    return (
        {pool.role: 40_000_000_000 for pool in candidate.pools},
        {pool.device: 192_000_000_000 for pool in candidate.pools},
    )


def _verify_rendered_totality(
    candidate: DeploymentCandidate,
    rendered: Any,
) -> None:
    if rendered.candidate_key != candidate_key(candidate):
        raise AssertionError("rendered candidate_key mismatch")
    rendered.fabric.validate()
    DisaggregatedDeploymentManifests(
        placement=rendered.placement,
        fabric=rendered.fabric,
    ).validate()
    RankMapper(
        rendered.placement,
        mode=rendered.fabric.goal_rank_mapping,
        fabric=rendered.fabric,
    )


def run_study(out_dir: Path) -> dict[str, Any]:
    resolved_out = out_dir.resolve()
    resolved_root = ROOT.resolve()
    if resolved_out == resolved_root or resolved_out.is_relative_to(resolved_root):
        raise ValueError("--out-dir must resolve outside the repository checkout")
    resolved_out.mkdir(parents=True, exist_ok=True)

    expectations_sha = _lf_sha256(EXPECTATIONS_PATH)
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    head_commit = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT)
        .decode("utf-8")
        .strip()
    )
    ancestry_rc = subprocess.call(
        [
            "git",
            "merge-base",
            "--is-ancestor",
            EXPECTED_FREEZE_COMMIT,
            head_commit,
        ],
        cwd=ROOT,
    )

    chronology_ok = all(
        _lf_sha256(ROOT / rel) == sha
        for rel, sha in expectations["preserved_chronology_sha256"].items()
    )

    scan_mod = _load_scan_study_module()
    frozen_frontier = json.loads(
        (ROOT / "examples" / "deployment_frontier_v1" / "expectations.json").read_text(
            encoding="utf-8"
        )
    )
    published_frontier = json.loads(
        (ROOT / "examples" / "deployment_frontier_v1" / "result.json").read_text(
            encoding="utf-8"
        )
    )

    subprocess_attempts = [0]
    validated_manifest_count = 0
    rejected_checked_count = 0

    behavioral_rows: list[dict[str, Any]] = []
    exact_rows: list[dict[str, Any]] = []
    refusal_rows: list[dict[str, Any]] = []

    with _forbid_subprocesses(subprocess_attempts):
        # Build CORE-62 compatibility candidates and ScanInputs from deployment_scan_v1.
        core62_configs = list(frozen_frontier["configurations"])
        core62_candidates = tuple(
            scan_mod._candidate(cfg) for cfg in core62_configs
        )
        batches = tuple(scan_mod.BATCHES)
        static_decode = {
            "decode": frozen_frontier["model_inventory"]["static_logical_hbm_bytes"]
        }
        hbm_caps = {"h100": 80_000_000_000, "b100": 192_000_000_000}

        scan_off = scan_mod._scan_inputs(frozen_frontier, {}, simulated=False)
        scan_on = replace(
            scan_off,
            structural_rendering=True,
            gpus_per_node=8,
        )
        rec_off = scan(core62_candidates, batches, scan_off)
        rec_on, core62_placements = scan_with_placements(
            core62_candidates,
            batches,
            scan_on,
        )
        disabled_json_equal = frontier_record_to_json(rec_off) == frontier_record_to_json(
            rec_on
        )
        for cand, rend in zip(core62_candidates, core62_placements, strict=True):
            _verify_rendered_totality(cand, rend)
            validated_manifest_count += 1

        # Exact oracle E2: all 18 CORE-62 analytic step_ps values across 3 configs.
        pub_by_cfg: dict[str, dict[int, int]] = {}
        for row in published_frontier["points"]:
            pub_by_cfg.setdefault(row["configuration_id"], {})[
                row["batch_per_gpu"]
            ] = row["accounting"]["analytical_step_ps"]
        for c_front in rec_on.candidates:
            ok = all(
                pt.step_ps == pub_by_cfg[c_front.configuration_id][pt.batch_per_gpu]
                for pt in c_front.points
            )
            exact_rows.append(
                {
                    "group": "E2_core62_scan_exact_preservation",
                    "id": f"E2_{c_front.configuration_id}",
                    "point_count": len(c_front.points),
                    "status": "PASS" if (ok and disabled_json_equal) else "FAIL",
                }
            )

        # B1: 2-node 16-GPU tightening.
        c_16_b1 = replace(
            core62_candidates[1],
            budget=BudgetSpec(max_gpus=16, max_nodes=1),
        )
        c_16_b2 = core62_candidates[1]
        rep_16_off = check_feasibility(
            c_16_b1,
            static_rank_bytes_per_pool=static_decode,
            device_hbm_capacity_bytes=hbm_caps,
            structural_rendering=False,
        )
        rep_16_on_1 = check_feasibility(
            c_16_b1,
            static_rank_bytes_per_pool=static_decode,
            device_hbm_capacity_bytes=hbm_caps,
            structural_rendering=True,
            gpus_per_node=8,
        )
        rep_16_on_2 = check_feasibility(
            c_16_b2,
            static_rank_bytes_per_pool=static_decode,
            device_hbm_capacity_bytes=hbm_caps,
            structural_rendering=True,
            gpus_per_node=8,
        )
        rejected_checked_count += int(
            not rep_16_on_1.accepted and rep_16_on_1.rendered is None
        )
        assert rep_16_on_2.rendered is not None
        _verify_rendered_totality(c_16_b2, rep_16_on_2.rendered)
        validated_manifest_count += 1
        b1_ok = (
            rep_16_off == FeasibilityReport(accepted=True, reasons=())
            and not rep_16_on_1.accepted
            and rep_16_on_1.reasons == (BUDGET_NODES_EXCEEDED,)
            and rep_16_on_1.host_packing is not None
            and rep_16_on_1.host_packing.total_nodes == 2
            and rep_16_on_2.accepted
            and len(rep_16_on_2.rendered.placement.ranks) == 16
            and len(rep_16_on_2.rendered.fabric.switches) == 10
            and len(rep_16_on_2.rendered.fabric.links) == 32
        )
        behavioral_rows.append(
            {
                "id": "B1_multi_node_engine_budget_tightening_2node_16gpu",
                "rendered_nodes": rep_16_on_2.rendered.host_packing.total_nodes,
                "status": "PASS" if b1_ok else "FAIL",
            }
        )

        # B2: 9-node 72-GPU tightening.
        c_72_b8 = replace(
            core62_candidates[2],
            budget=BudgetSpec(max_gpus=72, max_nodes=8),
        )
        c_72_b9 = core62_candidates[2]
        rep_72_off = check_feasibility(
            c_72_b8,
            static_rank_bytes_per_pool=static_decode,
            device_hbm_capacity_bytes=hbm_caps,
            structural_rendering=False,
        )
        rep_72_on_8 = check_feasibility(
            c_72_b8,
            static_rank_bytes_per_pool=static_decode,
            device_hbm_capacity_bytes=hbm_caps,
            structural_rendering=True,
            gpus_per_node=8,
        )
        rep_72_on_9 = check_feasibility(
            c_72_b9,
            static_rank_bytes_per_pool=static_decode,
            device_hbm_capacity_bytes=hbm_caps,
            structural_rendering=True,
            gpus_per_node=8,
        )
        rejected_checked_count += int(
            not rep_72_on_8.accepted and rep_72_on_8.rendered is None
        )
        assert rep_72_on_9.rendered is not None
        _verify_rendered_totality(c_72_b9, rep_72_on_9.rendered)
        validated_manifest_count += 1
        ep_w = len(rep_72_on_9.rendered.placement.ranks[0].groups["ep"].global_ranks)
        tp_w = len(rep_72_on_9.rendered.placement.ranks[0].groups["tp"].global_ranks)
        b2_ok = (
            rep_72_off == FeasibilityReport(accepted=True, reasons=())
            and not rep_72_on_8.accepted
            and rep_72_on_8.reasons == (BUDGET_NODES_EXCEEDED,)
            and rep_72_on_8.host_packing is not None
            and rep_72_on_8.host_packing.total_nodes == 9
            and rep_72_on_9.accepted
            and ep_w == 72
            and tp_w == 8
            and len(rep_72_on_9.rendered.fabric.switches) == 17
            and len(rep_72_on_9.rendered.fabric.links) == 144
        )
        behavioral_rows.append(
            {
                "ep_group_width": ep_w,
                "id": "B2_multi_node_engine_budget_tightening_9node_72gpu",
                "rendered_nodes": rep_72_on_9.rendered.host_packing.total_nodes,
                "status": "PASS" if b2_ok else "FAIL",
            }
        )

        # B3 & B9: sub-node packing 8xTP2 + 4xTP4 on 4 hosts of 8 GPUs.
        c_sub = _make_candidate(
            "p8tp2-d4tp4",
            (
                PoolSpec("prefill", 8, 2, 2, 1, 1, 1, "h200"),
                PoolSpec("decode", 4, 4, 4, 1, 1, 1, "h200"),
            ),
            max_gpus=32,
            max_nodes=4,
        )
        sb_sub, cb_sub = _sizing(c_sub)
        rep_sub_off = check_feasibility(
            c_sub,
            static_rank_bytes_per_pool=sb_sub,
            device_hbm_capacity_bytes=cb_sub,
            structural_rendering=False,
        )
        rep_sub_on = check_feasibility(
            c_sub,
            static_rank_bytes_per_pool=sb_sub,
            device_hbm_capacity_bytes=cb_sub,
            structural_rendering=True,
            gpus_per_node=8,
        )
        assert rep_sub_on.rendered is not None
        _verify_rendered_totality(c_sub, rep_sub_on.rendered)
        validated_manifest_count += 1
        sub_mapper = RankMapper(
            rep_sub_on.rendered.placement,
            fabric=rep_sub_on.rendered.fabric,
        )
        cross_host_tp = sum(
            0 if sub_mapper.is_intra_node(r.global_rank, peer) else 1
            for r in rep_sub_on.rendered.placement.ranks
            for peer in r.groups["tp"].global_ranks
        )
        b3_ok = (
            not rep_sub_off.accepted
            and rep_sub_off.reasons == (BUDGET_NODES_EXCEEDED,)
            and rep_sub_on.accepted
            and rep_sub_on.rendered.host_packing.nodes_by_role
            == {"prefill": 2, "decode": 2}
            and rep_sub_on.rendered.host_packing.total_nodes == 4
            and cross_host_tp == 0
        )
        behavioral_rows.append(
            {
                "cross_host_tp_pairs": cross_host_tp,
                "id": "B3_subnode_engine_packing_unlocks_4host_32gpu_disaggregated",
                "rendered_nodes": 4,
                "status": "PASS" if b3_ok else "FAIL",
            }
        )

        # B4: role-isolated tail-host fragmentation 3xTP2 + 13xTP2 = 32 GPUs -> 5 hosts > 4.
        c_frag = _make_candidate(
            "p3tp2-d13tp2",
            (
                PoolSpec("prefill", 3, 2, 2, 1, 1, 1, "h200"),
                PoolSpec("decode", 13, 2, 2, 1, 1, 1, "h200"),
            ),
            max_gpus=32,
            max_nodes=4,
        )
        rep_frag = check_feasibility(
            c_frag,
            static_rank_bytes_per_pool=sb_sub,
            device_hbm_capacity_bytes=cb_sub,
            structural_rendering=True,
            gpus_per_node=8,
        )
        rejected_checked_count += int(
            not rep_frag.accepted and rep_frag.rendered is None
        )
        b4_ok = (
            not rep_frag.accepted
            and rep_frag.reasons == (BUDGET_NODES_EXCEEDED,)
            and rep_frag.host_packing is not None
            and rep_frag.host_packing.total_gpus == 32
            and rep_frag.host_packing.nodes_by_role == {"prefill": 1, "decode": 4}
            and rep_frag.host_packing.total_nodes == 5
        )
        behavioral_rows.append(
            {
                "id": "B4_role_isolated_tail_host_fragmentation_refusal",
                "rendered_nodes": 5,
                "status": "PASS" if b4_ok else "FAIL",
            }
        )

        # B5: gpus_per_node {8 -> 4} sweep on 2xTP4 prefill + 2xTP8 decode (24 GPUs).
        c_gpn = _make_candidate(
            "p2tp4-d2tp8",
            (
                PoolSpec("prefill", 2, 4, 4, 1, 1, 1, "h200"),
                PoolSpec("decode", 2, 8, 8, 1, 1, 1, "h200"),
            ),
            max_gpus=24,
            max_nodes=4,
        )
        rep_g8 = check_feasibility(
            c_gpn,
            static_rank_bytes_per_pool=sb_sub,
            device_hbm_capacity_bytes=cb_sub,
            structural_rendering=True,
            gpus_per_node=8,
        )
        rep_g4 = check_feasibility(
            c_gpn,
            static_rank_bytes_per_pool=sb_sub,
            device_hbm_capacity_bytes=cb_sub,
            structural_rendering=True,
            gpus_per_node=4,
        )
        assert rep_g8.rendered is not None
        _verify_rendered_totality(c_gpn, rep_g8.rendered)
        validated_manifest_count += 1
        rejected_checked_count += int(not rep_g4.accepted and rep_g4.rendered is None)
        rend_g4_unbounded = render_candidate_manifests(c_gpn, gpus_per_node=4)
        _verify_rendered_totality(c_gpn, rend_g4_unbounded)
        validated_manifest_count += 1
        b5_ok = (
            rep_g8.accepted
            and rep_g8.rendered.host_packing.total_nodes == 3
            and not rep_g4.accepted
            and rep_g4.reasons == (BUDGET_NODES_EXCEEDED,)
            and rep_g4.host_packing is not None
            and rep_g4.host_packing.total_nodes == 6
        )
        behavioral_rows.append(
            {
                "id": "B5_host_width_sweep_4gpu_vs_8gpu_nodes",
                "nodes_g4": 6,
                "nodes_g8": 3,
                "status": "PASS" if b5_ok else "FAIL",
            }
        )

        # B6: {100G, 200G, 400G} fabric link-rate projection.
        rates = (100_000_000_000, 200_000_000_000, 400_000_000_000)
        rate_placements = []
        rate_ok = True
        for rate in rates:
            c_r = _make_candidate(
                f"rate-{rate}",
                (
                    PoolSpec("prefill", 2, 8, 8, 1, 1, 1, "h200"),
                    PoolSpec("decode", 2, 8, 8, 1, 1, 1, "h200"),
                ),
                inter_bps=rate,
            )
            rend_r = render_candidate_manifests(c_r, gpus_per_node=8)
            _verify_rendered_totality(c_r, rend_r)
            validated_manifest_count += 1
            rate_placements.append(rend_r.placement)
            if not all(lnk.link_rate_bps == rate for lnk in rend_r.fabric.links):
                rate_ok = False
        placement_inv = (
            rate_placements[0] == rate_placements[1] == rate_placements[2]
        )
        behavioral_rows.append(
            {
                "id": "B6_fabric_link_rate_projection_100g_200g_400g",
                "placement_invariant": placement_inv,
                "status": "PASS" if (rate_ok and placement_inv) else "FAIL",
            }
        )

        # B7: render_physical_topology False vs True.
        rend_phys_on = render_candidate_manifests(
            c_sub,
            gpus_per_node=8,
            render_physical_topology=True,
        )
        rend_phys_off = render_candidate_manifests(
            c_sub,
            gpus_per_node=8,
            render_physical_topology=False,
        )
        _verify_rendered_totality(c_sub, rend_phys_on)
        _verify_rendered_totality(c_sub, rend_phys_off)
        validated_manifest_count += 2
        b7_ok = (
            rend_phys_on.fabric.physical_rendering_enabled is True
            and rend_phys_off.fabric.physical_rendering_enabled is False
            and rend_phys_off.fabric.switches == ()
            and rend_phys_off.fabric.links == ()
            and rend_phys_on.placement == rend_phys_off.placement
            and len(rend_phys_on.fabric.nodes) == len(rend_phys_off.fabric.nodes) == 4
        )
        behavioral_rows.append(
            {
                "id": "B7_physical_topology_off_vs_on_rendering",
                "status": "PASS" if b7_ok else "FAIL",
            }
        )

        # B8: 5-candidate mixed scan_with_placements filtering and candidate_key bijection.
        unit_envelopes = {
            dev: EnvelopeSpec(
                device=dev,
                peak_flops_per_second=8_000_000_000_000_000,
                hbm_bytes_per_second=8_000_000_000_000,
                efficiency=1.0,
                source="study-synthetic-envelope",
            )
            for dev in ("b100", "h100", "h200")
        }

        def _mixed_resolver(cand: DeploymentCandidate, _batch: int) -> EstimatorInputs:
            decode_pool = next(p for p in cand.pools if p.role == "decode")
            coll_bytes = 1_000_000_000 if decode_pool.gpus_per_engine > 8 else 0
            return EstimatorInputs(
                model_work=ModelWork(
                    kernel_name="decode_step",
                    flops_per_batch_item=8_000_000_000_000,
                    static_logical_hbm_bytes=10_000_000_000,
                    dynamic_hbm_bytes_per_batch_item=0,
                    logical_collective_bytes_per_gpu_per_batch_item=coll_bytes,
                    inventory_sha256="b" * 64,
                    source="study-synthetic-work",
                ),
                envelopes=unit_envelopes,
            )
        c_sub_scan = _make_candidate(
            "d8tp2-4host-decode",
            (PoolSpec("decode", 16, 2, 2, 1, 1, 1, "h200"),),
            max_gpus=32,
            max_nodes=4,
        )
        c_frag_scan = _make_candidate(
            "p3tp2-d13tp2-5host",
            (
                PoolSpec("prefill", 3, 2, 2, 1, 1, 1, "h200"),
                PoolSpec("decode", 13, 2, 2, 1, 1, 1, "h200"),
            ),
            max_gpus=32,
            max_nodes=4,
        )
        mixed_grid = (
            replace(
                core62_candidates[0],
                model=replace(core62_candidates[0].model, inventory_sha256="b" * 64),
            ),
            replace(
                c_16_b1,
                candidate_id="h100-two-node-max1",
                model=replace(c_16_b1.model, inventory_sha256="b" * 64),
            ),
            replace(
                c_16_b2,
                candidate_id="h100-two-node-max2",
                model=replace(c_16_b2.model, inventory_sha256="b" * 64),
            ),
            c_sub_scan,
            c_frag_scan,
        )
        mixed_inputs = ScanInputs(
            estimator_inputs=_mixed_resolver,
            static_rank_bytes_per_pool={"prefill": 40_000_000_000, "decode": 40_000_000_000},
            device_hbm_capacity_bytes={
                "b100": 192_000_000_000,
                "h100": 141_000_000_000,
                "h200": 141_000_000_000,
            },
            structural_rendering=True,
            gpus_per_node=8,
        )
        mixed_rec, mixed_placements = scan_with_placements(
            mixed_grid,
            (1, 8),
            mixed_inputs,
        )
        for cand, rend in zip(
            (c for c, cf in zip(mixed_grid, mixed_rec.candidates, strict=True) if cf.accepted),
            mixed_placements,
            strict=True,
        ):
            _verify_rendered_totality(cand, rend)
            validated_manifest_count += 1
        accepted_keys = [
            cf.candidate_key for cf in mixed_rec.candidates if cf.accepted
        ]
        rejected_empty_pts = all(
            cf.points == () for cf in mixed_rec.candidates if not cf.accepted
        )
        b8_ok = (
            [cf.accepted for cf in mixed_rec.candidates]
            == [True, False, True, True, False]
            and rejected_empty_pts
            and [p.candidate_key for p in mixed_placements] == accepted_keys
            and len(mixed_placements) == 3
        )
        behavioral_rows.append(
            {
                "accepted_count": len(accepted_keys),
                "id": "B8_frontier_scan_structural_filtering_and_candidate_key_join",
                "status": "PASS" if b8_ok else "FAIL",
            }
        )

        # B9: locality classification over packed sub-node TP groups and cross-role ranks.
        prefill_ranks = [
            r.global_rank
            for r in rep_sub_on.rendered.placement.ranks
            if r.pool_role == "prefill"
        ]
        decode_ranks = [
            r.global_rank
            for r in rep_sub_on.rendered.placement.ranks
            if r.pool_role == "decode"
        ]
        cross_role_inter = all(
            not sub_mapper.is_intra_node(pr, dr)
            for pr in prefill_ranks
            for dr in decode_ranks
        )
        b9_ok = cross_host_tp == 0 and cross_role_inter
        behavioral_rows.append(
            {
                "id": "B9_goal_collective_locality_classification_over_packed_hosts",
                "status": "PASS" if b9_ok else "FAIL",
            }
        )

        # B10: single-node EP8 vs multi-node EP72 group projection.
        c_ep8 = _make_candidate(
            "ep8-one-node",
            (PoolSpec("decode", 1, 8, 8, 1, 8, 1, "b100"),),
            framework="sglang",
            max_gpus=8,
            max_nodes=1,
        )
        rend_ep8 = render_candidate_manifests(c_ep8, gpus_per_node=8)
        _verify_rendered_totality(c_ep8, rend_ep8)
        validated_manifest_count += 1
        ep8_mapper = RankMapper(rend_ep8.placement, fabric=rend_ep8.fabric)
        ep8_intra = all(
            ep8_mapper.is_intra_node(0, peer)
            for peer in rend_ep8.placement.ranks[0].groups["ep"].global_ranks
        )
        ep72_mapper = RankMapper(
            rep_72_on_9.rendered.placement,
            fabric=rep_72_on_9.rendered.fabric,
        )
        ep72_tp_intra = all(
            ep72_mapper.is_intra_node(r.global_rank, peer)
            for r in rep_72_on_9.rendered.placement.ranks
            for peer in r.groups["tp"].global_ranks
        )
        b10_ok = (
            len(rend_ep8.placement.ranks[0].groups["ep"].global_ranks) == 8
            and ep8_intra
            and ep_w == 72
            and ep72_tp_intra
        )
        behavioral_rows.append(
            {
                "id": "B10_moe_ep_group_projection_single_and_multinode",
                "status": "PASS" if b10_ok else "FAIL",
            }
        )

        # Exact oracle E1: 16P + 40D 448-rank equivalence against disaggregated_manifests (3 rows).
        c_448 = _make_candidate(
            "target-16p-40d",
            (
                PoolSpec("prefill", 16, 8, 8, 1, 1, 1, "b100"),
                PoolSpec("decode", 40, 8, 8, 1, 1, 1, "b100"),
            ),
            framework="vllm",
            inter_bps=400_000_000_000,
            max_gpus=448,
            max_nodes=56,
        )
        rend_448_on = render_candidate_manifests(
            c_448,
            gpus_per_node=8,
            render_physical_topology=True,
        )
        ref_448_on = disaggregated_manifests(
            prefill_nodes=16,
            decode_nodes=40,
            gpus_per_node=8,
            framework="vllm",
            render_physical_topology=True,
        )
        rend_448_off = render_candidate_manifests(
            c_448,
            gpus_per_node=8,
            render_physical_topology=False,
        )
        ref_448_off = disaggregated_manifests(
            prefill_nodes=16,
            decode_nodes=40,
            gpus_per_node=8,
            framework="vllm",
            render_physical_topology=False,
        )
        _verify_rendered_totality(c_448, rend_448_on)
        _verify_rendered_totality(c_448, rend_448_off)
        validated_manifest_count += 2
        exact_rows.extend(
            [
                {
                    "group": "E1_target_448_disaggregated_manifests_equivalence",
                    "id": "E1_placement_ranks_448_exact",
                    "status": "PASS"
                    if rend_448_on.placement == ref_448_on.placement
                    else "FAIL",
                },
                {
                    "group": "E1_target_448_disaggregated_manifests_equivalence",
                    "id": "E1_fabric_clos_896_links_exact",
                    "status": "PASS"
                    if rend_448_on.fabric == ref_448_on.fabric
                    else "FAIL",
                },
                {
                    "group": "E1_target_448_disaggregated_manifests_equivalence",
                    "id": "E1_physical_disabled_inventory_exact",
                    "status": "PASS"
                    if rend_448_off.fabric == ref_448_off.fabric
                    else "FAIL",
                },
            ]
        )

        # Exact oracle E3: host-packing conservation identities (2 rows).
        c_comb = _make_candidate(
            "combined-3tp4",
            (PoolSpec("combined", 3, 4, 4, 1, 1, 1, "h200"),),
            max_gpus=12,
            max_nodes=2,
        )
        rend_comb = render_candidate_manifests(c_comb, gpus_per_node=8)
        _verify_rendered_totality(c_comb, rend_comb)
        validated_manifest_count += 1
        for tag, r_obj in (("combined", rend_comb), ("disaggregated", rep_sub_on.rendered)):
            hp = r_obj.host_packing
            cons_ok = (
                sum(p.pool_gpus for p in hp.pools)
                == hp.total_gpus
                == len(r_obj.placement.ranks)
                and sum(p.pool_nodes for p in hp.pools)
                == hp.total_nodes
                == len(r_obj.fabric.nodes)
            )
            exact_rows.append(
                {
                    "group": "E3_host_packing_conservation_identities",
                    "id": f"E3_{tag}_conservation",
                    "status": "PASS" if cons_ok else "FAIL",
                }
            )

        # Exact oracle E4: round-trip determinism (2 rows).
        pl_path = resolved_out / "placement_roundtrip.json"
        rend_comb.placement.save(pl_path)
        pl_reloaded = PlacementManifest.load(pl_path)
        cand_rt = candidate_from_json(candidate_to_json(c_448))
        exact_rows.extend(
            [
                {
                    "group": "E4_manifest_and_candidate_round_trip_determinism",
                    "id": "E4_placement_save_load_roundtrip",
                    "status": "PASS" if pl_reloaded == rend_comb.placement else "FAIL",
                },
                {
                    "group": "E4_manifest_and_candidate_round_trip_determinism",
                    "id": "E4_candidate_wire_key_invariance",
                    "status": "PASS"
                    if (cand_rt == c_448 and candidate_key(cand_rt) == rend_448_on.candidate_key)
                    else "FAIL",
                },
            ]
        )

        # Refusal controls R1..R6.
        for rid, bad_pool in (
            (
                "R1_subnode_non_partition_width_refused",
                PoolSpec("decode", 2, 6, 6, 1, 1, 1, "b100"),
            ),
            (
                "R2_multinode_non_multiple_width_refused",
                PoolSpec("decode", 1, 12, 4, 1, 1, 3, "b100"),
            ),
            (
                "R3_parallel_product_mismatch_refused",
                PoolSpec("decode", 1, 8, 4, 1, 1, 1, "b100"),
            ),
            (
                "R4_expert_parallel_non_divisor_refused",
                PoolSpec("decode", 1, 8, 8, 1, 3, 1, "b100"),
            ),
        ):
            c_bad = _make_candidate(rid, (bad_pool,))
            sb_bad, cb_bad = _sizing(c_bad)
            raised = False
            try:
                render_candidate_manifests(c_bad, gpus_per_node=8)
            except StructuralPlacementError:
                raised = True
            rep_bad = check_feasibility(
                c_bad,
                static_rank_bytes_per_pool=sb_bad,
                device_hbm_capacity_bytes=cb_bad,
                structural_rendering=True,
                gpus_per_node=8,
            )
            rejected_checked_count += int(not rep_bad.accepted and rep_bad.rendered is None)
            refusal_rows.append(
                {
                    "id": rid,
                    "status": "PASS"
                    if (
                        raised
                        and not rep_bad.accepted
                        and rep_bad.reasons == (STRUCTURAL_PLACEMENT_INFEASIBLE,)
                        and rep_bad.rendered is None
                    )
                    else "FAIL",
                }
            )

        # R5: combined 5-reason canonical ordering.
        c_all_bad = _make_candidate(
            "all-five-reasons",
            (PoolSpec("decode", 2, 6, 6, 2, 1, 1, "b100"),),
            max_gpus=1,
            max_nodes=1,
        )
        rep_all_bad = check_feasibility(
            c_all_bad,
            static_rank_bytes_per_pool={"decode": 192_000_000_000},
            device_hbm_capacity_bytes={"b100": 192_000_000_000},
            structural_rendering=True,
            gpus_per_node=8,
        )
        rejected_checked_count += int(
            not rep_all_bad.accepted and rep_all_bad.rendered is None
        )
        r5_ok = rep_all_bad.reasons == (
            PIPELINE_PARALLEL_UNPRICED,
            HBM_CAPACITY_EXCEEDED,
            STRUCTURAL_PLACEMENT_INFEASIBLE,
            BUDGET_GPUS_EXCEEDED,
            BUDGET_NODES_EXCEEDED,
        )
        refusal_rows.append(
            {
                "id": "R5_combined_reason_ordering_deterministic",
                "reasons": list(rep_all_bad.reasons),
                "status": "PASS" if r5_ok else "FAIL",
            }
        )

        # R6: invalid option types/ranges refused.
        r6_count = 0
        for bad_kwargs, expected_exc in (
            ({"structural_rendering": 1}, ValueError),
            ({"structural_rendering": True, "gpus_per_node": True}, ValueError),
            ({"structural_rendering": True, "gpus_per_node": 0}, ValueError),
            ({"structural_rendering": True, "render_physical_topology": "no"}, ValueError),
        ):
            try:
                check_feasibility(
                    c_sub,
                    static_rank_bytes_per_pool=sb_sub,
                    device_hbm_capacity_bytes=cb_sub,
                    **bad_kwargs,  # type: ignore[arg-type]
                )
            except expected_exc:
                r6_count += 1
        refusal_rows.append(
            {
                "id": "R6_invalid_boolean_or_nonpositive_options_refused",
                "refused_calls": r6_count,
                "status": "PASS" if r6_count == 4 else "FAIL",
            }
        )

    fatal_guards = [
        {
            "expectations_freeze_commit": EXPECTED_FREEZE_COMMIT,
            "expectations_sha256": expectations_sha,
            "id": "G1_external_out_dir_and_frozen_expectations_sha",
            "run_commit": head_commit,
            "status": "PASS"
            if (expectations_sha == EXPECTED_FROZEN_SHA256 and ancestry_rc == 0)
            else "FAIL",
        },
        {
            "id": "G2_zero_subprocess_interception",
            "intercepted_spawns": subprocess_attempts[0],
            "status": "PASS" if subprocess_attempts[0] == 0 else "FAIL",
        },
        {
            "core62_frontier_sha256": _canonical_sha256(frontier_record_to_json(rec_off)),
            "id": "G3_disabled_path_byte_and_equality_preservation",
            "status": "PASS" if disabled_json_equal else "FAIL",
        },
        {
            "id": "G4_manifest_and_mapper_totality_across_all_accepted",
            "status": "PASS" if validated_manifest_count == 20 else "FAIL",
            "validated_manifest_count": validated_manifest_count,
        },
        {
            "id": "G5_rejected_candidates_never_emit_manifests_or_points",
            "rejected_checked_count": rejected_checked_count,
            "status": "PASS"
            if (rejected_checked_count == 9 and rejected_empty_pts)
            else "FAIL",
        },
        {
            "id": "G6_preserved_chronology_digests",
            "status": "PASS" if chronology_ok else "FAIL",
        },
    ]

    def _tally(rows: list[dict[str, Any]]) -> dict[str, int]:
        passed = sum(1 for row in rows if row["status"] == "PASS")
        return {"failed": len(rows) - passed, "passed": passed, "total": len(rows)}

    tallies = {
        "exact_oracle_rows": _tally(exact_rows),
        "fatal_guards": _tally(fatal_guards),
        "scored_behavioral_instances": _tally(behavioral_rows),
        "scored_refusal_controls": _tally(refusal_rows),
    }
    verdict = (
        "PASS"
        if all(item["failed"] == 0 for item in tallies.values())
        else "FAIL"
    )
    payload = {
        "calibration_claim": False,
        "chronology": {
            "expectations_freeze_commit": EXPECTED_FREEZE_COMMIT,
            "expectations_sha256": expectations_sha,
            "run_commit": head_commit,
        },
        "completed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evidence_class_tallies": tallies,
        "exact_oracle_rows": exact_rows,
        "fatal_guards": fatal_guards,
        "pre_registered": True,
        "schema": "simllm-deploy-structural-packing-results-v1",
        "scored_behavioral_instances": behavioral_rows,
        "scored_refusal_controls": refusal_rows,
        "study_id": "deploy_structural_packing_v1",
        "task_ids": ["DEPLOY-2"],
        "verdict": verdict,
    }
    out_file = resolved_out / "results.json"
    out_file.write_bytes(
        (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run_study(args.out_dir)
    print(
        json.dumps(
            {
                "evidence_class_tallies": result["evidence_class_tallies"],
                "verdict": result["verdict"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
