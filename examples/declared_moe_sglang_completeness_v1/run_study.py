"""Run the frozen PLACE-8, PLACE-14, and PLACE-15 qualification study.

The study qualifies three connected placement and consumer completeness slices:
1. PLACE-15: declared MoE dimensions on DeclaredExpertLayout and RankPlacement
   (expert tensor shard slice, EPLB redundant physical experts with
   physical-to-logical maps and rebalancing epochs, and explicit sp_size,
   pcp_size, and all2all_backend widths behind round-robin fallback).
2. PLACE-14: opt-in SGLang declared layout variants on declared_sglang_manifest
   (attention DP and CP, decode CP, SGLANG_PP_LAYER_PARTITION stage overrides
   checked against the installed SGLang get_pp_indices oracle, redundant
   physical copies and non-identity EPLB maps, fused shared experts, elastic EP
   joiner offsets, launcher base_gpu_id and gpu_id_step numbering, and moe_tp
   expert tensor shards).
3. PLACE-8: uneven per-rank expert ownership and all-owner projections across
   ExpertPlacementSnapshot, HtsimStepSink, the vLLM Granite execution schedule,
   and calibration extraction plus ExternalOperationDatabase.

Usage:

    python examples/declared_moe_sglang_completeness_v1/run_study.py
    python examples/declared_moe_sglang_completeness_v1/run_study.py --check
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = STUDY_DIR.parents[1]
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
AMENDMENT_PATH = STUDY_DIR / "expectations-amendment-2026-12-31.json"
RESULTS_PATH = STUDY_DIR / "results.json"
STUDY_NAME = "declared_moe_sglang_completeness_v1"
EXPECTATIONS_COMMIT = "67bb4b5379ffdfce4a6508617dbaafcacc68da79"
AMENDMENT_COMMIT = "ac177a5c1c2d51866b1fe74b0bccc4de925453a3"
RESULT_SCHEMA = "simllm-declared-moe-sglang-completeness-result-v1"
DATA_ROOT_ENV = "SIMLLM_DATA_ROOT"
SGLANG_ENV = "SIMLLM_SGLANG_ENV"

PLACE3_STUDY = Path("examples") / "declared_expert_placement_v1" / "run_study.py"
PLACE13_STUDY = Path("examples") / "sglang_declared_layout_v1" / "run_study.py"
PLACE7_11_STUDY = Path("examples") / "declared_expert_variants_v1" / "run_study.py"

if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

L48 = {"num_layers": 48, "moe_layers": tuple(range(48)), "num_experts": 32}
L24_32 = {"num_layers": 24, "moe_layers": tuple(range(24)), "num_experts": 32}
L24_30 = {"num_layers": 24, "moe_layers": tuple(range(24)), "num_experts": 30}

ORACLE_OVERRIDE_SCRIPT = """
import json
import os
import sys

import sglang
from sglang.srt.distributed.utils import get_pp_indices

cases = json.loads(sys.argv[2])
rows = {}
for key, spec in cases.items():
    os.environ["SGLANG_PP_LAYER_PARTITION"] = spec["partition"]
    num_layers = spec["num_layers"]
    pp = spec["pp"]
    rows[key] = [list(get_pp_indices(num_layers, stage, pp)) for stage in range(pp)]
os.environ.pop("SGLANG_PP_LAYER_PARTITION", None)
with open(sys.argv[1], "w", encoding="utf-8") as handle:
    json.dump({"version": sglang.__version__, "rows": rows}, handle)
"""


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _git_output(*args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _require_expectations_ancestor() -> None:
    for label, commit in (
        ("expectations freeze", EXPECTATIONS_COMMIT),
        ("C6 amendment", AMENDMENT_COMMIT),
    ):
        completed = subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
            cwd=REPOSITORY_ROOT,
            check=False,
        )
        if completed.returncode != 0:
            raise SystemExit(f"the {label} commit is not an ancestor of HEAD")


def _default_output_root() -> Path | None:
    from simllm._local_config import path_from_env

    data_root = path_from_env(DATA_ROOT_ENV)
    return None if data_root is None else data_root / STUDY_NAME


def _default_sglang_python() -> Path | None:
    from simllm._local_config import path_from_env

    environment = path_from_env(SGLANG_ENV)
    return None if environment is None else environment / "bin" / "python"


def _refusal(thunk) -> str | None:
    from simllm.calibration.extraction import ModelExtractionError

    try:
        thunk()
    except (ValueError, ModelExtractionError) as error:
        return str(error)
    return None


def run_compatibility_digests(output_root: Path) -> dict[str, Any]:
    from simllm.placement import declared_manifest, declared_pipeline_placement

    cell_root = output_root / "compatibility-digests"
    cell_root.mkdir(parents=True, exist_ok=True)
    builders = {
        "m4_tp8": lambda: declared_manifest(tp=8),
        "m5_tp1_dp8": lambda: declared_manifest(tp=1, dp=8),
        "rail_pp8": lambda: declared_pipeline_placement(8),
        "width_tp64": lambda: declared_manifest(tp=64, nodes=8, gpus_per_node=8),
        "worked_example_tp4_pp2_dp2": lambda: declared_manifest(tp=4, pp=2, dp=2),
    }
    rows: dict[str, Any] = {}
    for label, build in builders.items():
        payload = build().save(cell_root / f"{label}.json").read_bytes()
        rows[label] = {
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    return rows


def run_study_check(
    output_root: Path,
    study: Path,
    label: str,
    sglang_python: Path | None,
) -> dict[str, Any]:
    cell_root = output_root / label
    cell_root.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        str(REPOSITORY_ROOT)
        if not existing
        else f"{REPOSITORY_ROOT}{os.pathsep}{existing}"
    )
    if sglang_python is not None and SGLANG_ENV not in environment:
        environment[SGLANG_ENV] = str(sglang_python.parent.parent)
    completed = subprocess.run(
        [
            sys.executable,
            str(study),
            "--check",
            "--output-root",
            str(cell_root / "run"),
        ],
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    return {
        "reproduces": completed.returncode == 0
        and "check: this run reproduces" in completed.stdout,
        "study": study.as_posix(),
    }


def run_off_path_defaults() -> dict[str, Any]:
    from simllm.placement import (
        DeclaredExpertLayout,
        RankPlacement,
        declared_manifest,
        declared_sglang_manifest,
    )

    layout = DeclaredExpertLayout(**L48)
    vllm_rank = declared_manifest(tp=4, pp=2, dp=2, experts=layout).by_rank(0)
    sglang_rank = declared_sglang_manifest(tp=8, ep_size=2, experts=layout).by_rank(0)
    bare_rank = RankPlacement(global_rank=0, hostname="node-0", local_rank=0)
    return {
        "all2all_backend_default_none": layout.all2all_backend is None,
        "bare_rank_optional_fields_empty": (
            bare_rank.expert_tensor_shard is None
            and bare_rank.local_physical_expert_map == {}
            and bare_rank.fused_shared_expert_ids == {}
            and bare_rank.elastic_ep_rank is None
        ),
        "expert_intermediate_size_default_none": layout.expert_intermediate_size is None,
        "num_fused_shared_experts_default_zero": layout.num_fused_shared_experts == 0,
        "num_redundant_experts_default_none": layout.num_redundant_experts is None,
        "pcp_size_default_one": layout.pcp_size == 1,
        "physical_to_logical_map_default_none": layout.physical_to_logical_map is None,
        "record_expert_tensor_shard_default_false": (
            layout.record_expert_tensor_shard is False
        ),
        "sglang_rank_omits_new_fields": (
            sglang_rank.expert_tensor_shard is None
            and sglang_rank.local_physical_expert_map == {}
            and sglang_rank.fused_shared_expert_ids == {}
            and sglang_rank.elastic_ep_rank is None
            and list(sglang_rank.groups) == ["tp", "pp", "dp", "ep", "moe_tp", "moe_dp"]
        ),
        "sp_size_default_one": layout.sp_size == 1,
        "vllm_rank_omits_new_fields": (
            vllm_rank.expert_tensor_shard is None
            and vllm_rank.local_physical_expert_map == {}
            and vllm_rank.fused_shared_expert_ids == {}
            and vllm_rank.elastic_ep_rank is None
        ),
    }


def run_c1(output_root: Path) -> dict[str, Any]:
    from simllm.placement import (
        DeclaredExpertLayout,
        PlacementManifest,
        declared_manifest,
        declared_sglang_manifest,
    )

    cell_root = output_root / "c1-tensor-shard"
    cell_root.mkdir(parents=True, exist_ok=True)
    vllm_off = declared_manifest(
        tp=4,
        pp=2,
        dp=2,
        experts=DeclaredExpertLayout(
            **L48,
            expert_parallel=False,
            expert_intermediate_size=2048,
        ),
    )
    vllm_on = declared_manifest(
        tp=4,
        pp=1,
        dp=2,
        experts=DeclaredExpertLayout(
            **L48,
            expert_parallel=True,
            expert_intermediate_size=2048,
        ),
    )
    sglang_sharded = declared_sglang_manifest(
        tp=8,
        pp=1,
        ep_size=2,
        moe_dp_size=1,
        experts=DeclaredExpertLayout(
            **L48,
            expert_intermediate_size=2048,
        ),
    )
    round_trips = (
        PlacementManifest.load(vllm_off.save(cell_root / "vllm_off.json")) == vllm_off
        and PlacementManifest.load(sglang_sharded.save(cell_root / "sglang.json"))
        == sglang_sharded
    )
    r9 = vllm_off.by_rank(9)
    r3 = vllm_on.by_rank(3)
    s5 = sglang_sharded.by_rank(5)
    assert r9.expert_tensor_shard is not None
    assert r3.expert_tensor_shard is not None
    assert s5.expert_tensor_shard is not None
    return {
        "round_trips": round_trips,
        "sglang_rank_5": {
            "intermediate_size_per_partition": (
                s5.expert_tensor_shard.intermediate_size_per_partition
            ),
            "owned_experts": list(s5.local_expert_ids[0]),
            "shard_count": s5.expert_tensor_shard.shard_count,
            "shard_rank": s5.expert_tensor_shard.shard_rank,
        },
        "vllm_ep_off_rank_9": {
            "intermediate_size_per_partition": (
                r9.expert_tensor_shard.intermediate_size_per_partition
            ),
            "owned_count": len(r9.local_expert_ids[0]),
            "shard_count": r9.expert_tensor_shard.shard_count,
            "shard_rank": r9.expert_tensor_shard.shard_rank,
        },
        "vllm_ep_on_rank_3": {
            "intermediate_size_per_partition": (
                r3.expert_tensor_shard.intermediate_size_per_partition
            ),
            "shard_count": r3.expert_tensor_shard.shard_count,
            "shard_rank": r3.expert_tensor_shard.shard_rank,
        },
    }


def run_c2(output_root: Path) -> dict[str, Any]:
    from simllm.placement import (
        DeclaredExpertLayout,
        DeclaredExpertMapExceptions,
        PlacementManifest,
        declared_manifest,
        declared_resolved_placement_strategy,
    )

    cell_root = output_root / "c2-eplb-redundant"
    cell_root.mkdir(parents=True, exist_ok=True)
    epoch0_layout = DeclaredExpertLayout(
        **L24_30,
        placement_strategy="round_robin",
        placement_epoch=0,
        exceptions=DeclaredExpertMapExceptions(eplb=True),
        num_redundant_experts=2,
    )
    epoch0 = declared_manifest(tp=1, dp=8, experts=epoch0_layout)
    rebalanced_row = tuple(range(28)) + (27, 28, 29, 5)
    epoch3_layout = DeclaredExpertLayout(
        **L24_30,
        placement_epoch=3,
        exceptions=DeclaredExpertMapExceptions(eplb=True),
        num_redundant_experts=2,
        physical_to_logical_map=rebalanced_row,
    )
    epoch3 = declared_manifest(tp=1, dp=8, experts=epoch3_layout)
    r7_0 = epoch0.by_rank(7)
    r7_3 = epoch3.by_rank(7)
    round_trips = (
        PlacementManifest.load(epoch3.save(cell_root / "epoch3.json")) == epoch3
    )
    return {
        "rank_7_epoch_0": {
            "local_expert_ids": list(r7_0.local_expert_ids[0]),
            "physical_to_logical": [
                list(pair) for pair in r7_0.local_physical_expert_map[0]
            ],
        },
        "rank_7_epoch_3": {
            "local_expert_ids": list(r7_3.local_expert_ids[0]),
            "physical_to_logical": [
                list(pair) for pair in r7_3.local_physical_expert_map[0]
            ],
            "placement_epoch": r7_3.placement_epoch,
        },
        "resolved_strategy_from_round_robin": declared_resolved_placement_strategy(
            epoch0_layout, 8, dp_size=8
        ),
        "round_trips": round_trips,
    }


def run_c3() -> dict[str, Any]:
    from simllm.placement import (
        DeclaredExpertLayout,
        declared_manifest,
        declared_resolved_placement_strategy,
    )

    def resolve(dp_size: int, pcp_size: int, sp_size: int, backend: str) -> str:
        layout = DeclaredExpertLayout(
            **L24_32,
            placement_strategy="round_robin",
            pcp_size=pcp_size,
            sp_size=sp_size,
            all2all_backend=backend,
        )
        return declared_resolved_placement_strategy(layout, 8, dp_size=dp_size)

    pcp_manifest = declared_manifest(
        tp=2,
        pp=1,
        dp=2,
        experts=DeclaredExpertLayout(**L24_32, pcp_size=2),
    )
    r5 = pcp_manifest.by_rank(5)
    return {
        "dp1_pcp1_sp1_ht": resolve(1, 1, 1, "deepep_high_throughput"),
        "dp1_pcp1_sp2_ht": resolve(1, 1, 2, "deepep_high_throughput"),
        "dp1_pcp2_sp1_ht": resolve(1, 2, 1, "deepep_high_throughput"),
        "dp1_pcp2_sp1_ll": resolve(1, 2, 1, "deepep_low_latency"),
        "dp2_pcp1_sp1_nixl": resolve(2, 1, 1, "nixl_ep"),
        "pcp2_manifest": {
            "rank_5": {
                "ep_group": list(r5.groups["ep"].global_ranks),
                "ep_rank": r5.groups["ep"].rank_in_group,
                "pcp_group": list(r5.groups["pcp"].global_ranks),
                "pcp_rank": r5.groups["pcp"].rank_in_group,
                "tp_group": list(r5.groups["tp"].global_ranks),
                "tp_rank": r5.groups["tp"].rank_in_group,
            },
            "world_size": len(pcp_manifest.ranks),
        },
    }


def run_c4() -> dict[str, Any]:
    from simllm.placement import DeclaredExpertLayout, declared_sglang_manifest

    shared_cp = declared_sglang_manifest(
        tp=8,
        ep_size=4,
        moe_dp_size=1,
        attn_cp_size=2,
        experts=DeclaredExpertLayout(**L48),
    )
    sc5 = shared_cp.by_rank(5)

    full = declared_sglang_manifest(
        tp=8,
        ep_size=4,
        moe_dp_size=2,
        attn_dp_size=2,
        attn_cp_size=2,
        decode_cp_size=2,
        experts=DeclaredExpertLayout(**L48),
    )
    f5 = full.by_rank(5)
    return {
        "attn_cp2_moe_dp1_shares_moe_dp": {
            "rank_5_attn_cp": list(sc5.groups["attn_cp"].global_ranks),
            "rank_5_attn_tp": list(sc5.groups["attn_tp"].global_ranks),
            "rank_5_moe_dp": list(sc5.groups["moe_dp"].global_ranks),
        },
        "attn_dp2_attn_cp2_dcp2_rank_5": {
            "attn_cp": list(f5.groups["attn_cp"].global_ranks),
            "attn_cp_rank": f5.groups["attn_cp"].rank_in_group,
            "attn_dp": list(f5.groups["attn_dp"].global_ranks),
            "attn_dp_rank": f5.groups["attn_dp"].rank_in_group,
            "attn_tp": list(f5.groups["attn_tp"].global_ranks),
            "attn_tp_rank": f5.groups["attn_tp"].rank_in_group,
            "dcp": list(f5.groups["dcp"].global_ranks),
            "dcp_rank": f5.groups["dcp"].rank_in_group,
            "ep": list(f5.groups["ep"].global_ranks),
            "moe_dp": list(f5.groups["moe_dp"].global_ranks),
        },
    }


def run_c5(output_root: Path, sglang_python: Path | None) -> dict[str, Any]:
    from simllm.placement import (
        DeclaredExpertLayout,
        declared_sglang_manifest,
        declared_sglang_pipeline_partition,
    )

    specs = {
        "24/2:10,14": {"num_layers": 24, "partition": "10,14", "pp": 2},
        "30/4:7,7,8,8": {"num_layers": 30, "partition": "7,7,8,8", "pp": 4},
        "61/4:14,15,16,16": {"num_layers": 61, "partition": "14,15,16,16", "pp": 4},
    }
    declared_rows: dict[str, list[list[int]]] = {}
    manifest_agrees = True
    for key, spec in specs.items():
        intervals = declared_sglang_pipeline_partition(
            spec["num_layers"],
            spec["pp"],
            layer_partition=spec["partition"],
        )
        declared_rows[key] = [list(item) for item in intervals]
        manifest = declared_sglang_manifest(
            tp=2,
            pp=spec["pp"],
            ep_size=2,
            pp_layer_partition=spec["partition"],
            experts=DeclaredExpertLayout(
                num_layers=spec["num_layers"],
                moe_layers=tuple(range(spec["num_layers"])),
                num_experts=16,
            ),
        )
        stage_ranges = [
            list(manifest.by_rank(stage * 2).pipeline_layer_range or ())
            for stage in range(spec["pp"])
        ]
        if stage_ranges != declared_rows[key]:
            manifest_agrees = False

    oracle_ran = False
    oracle_version = ""
    oracle_matches = False
    if sglang_python is not None and sglang_python.exists():
        cell_root = output_root / "c5-sglang-oracle"
        cell_root.mkdir(parents=True, exist_ok=True)
        oracle_out = cell_root / "oracle.json"
        completed = subprocess.run(
            [
                str(sglang_python),
                "-c",
                ORACLE_OVERRIDE_SCRIPT,
                str(oracle_out),
                json.dumps(specs),
            ],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0
        payload = json.loads(oracle_out.read_text(encoding="utf-8"))
        oracle_ran = True
        oracle_version = str(payload["version"])
        oracle_matches = payload["rows"] == declared_rows

    return {
        "declared_rows": declared_rows,
        "manifest_agrees": manifest_agrees,
        "oracle_matches": oracle_matches,
        "oracle_ran": oracle_ran,
        "oracle_version": oracle_version,
    }


def run_c6(output_root: Path) -> dict[str, Any]:
    from simllm.placement import (
        DeclaredExpertLayout,
        PlacementManifest,
        declared_sglang_manifest,
    )

    cell_root = output_root / "c6-sglang-variants"
    cell_root.mkdir(parents=True, exist_ok=True)

    gpu_manifest = declared_sglang_manifest(
        tp=2,
        pp=2,
        nodes=1,
        gpus_per_node=8,
        base_gpu_id=1,
        gpu_id_step=2,
    )
    fused_eplb = declared_sglang_manifest(
        tp=4,
        ep_size=4,
        experts=DeclaredExpertLayout(
            num_layers=12,
            moe_layers=tuple(range(12)),
            num_experts=14,
            num_redundant_experts=2,
            num_fused_shared_experts=2,
        ),
    )
    elastic = declared_sglang_manifest(
        tp=4,
        ep_size=4,
        ep_join_rank_offset=4,
        elastic_ep_initial_size=4,
        experts=DeclaredExpertLayout(
            num_layers=12,
            moe_layers=tuple(range(12)),
            num_experts=32,
        ),
    )
    round_trips = (
        PlacementManifest.load(fused_eplb.save(cell_root / "fused_eplb.json"))
        == fused_eplb
        and PlacementManifest.load(elastic.save(cell_root / "elastic.json")) == elastic
    )
    el1 = elastic.by_rank(1)
    fe3 = fused_eplb.by_rank(3)
    return {
        "elastic_joiner_rank_1": {
            "elastic_ep_rank": el1.elastic_ep_rank,
            "local_expert_ids": list(el1.local_expert_ids[0]),
            "physical_slots": [
                phys for phys, _log in el1.local_physical_expert_map[0]
            ],
        },
        "fused_shared_and_eplb_rank_3": {
            "fused_shared_expert_ids": list(fe3.fused_shared_expert_ids[0]),
            "local_expert_ids": list(fe3.local_expert_ids[0]),
        },
        "gpu_numbering_local_ranks": [r.local_rank for r in gpu_manifest.ranks],
        "round_trips": round_trips,
    }


def run_c7(output_root: Path) -> dict[str, Any]:
    from examples.m5.run_m5 import STEP_SHAPES, G, moe_dims
    from simllm.adapters.vllm.schedule import (
        VllmBatchSlice,
        build_granite_execution_observations,
    )
    from simllm.backends import HtsimStepSink, HtsimStepSinkConfig
    from simllm.calibration.external_db import ExternalOperationDatabase
    from simllm.calibration.extraction import _case_dims
    from simllm.compute import GPU_ENVELOPES, HostInitiationModel, RooflineProvider
    from simllm.core import ComputeWork, RequestPhase, ScheduledRequest, StepRecord
    from simllm.placement import (
        DeclaredExpertLayout,
        declared_manifest,
        local_experts_by_rank_from_manifest,
    )
    from simllm.preplay import (
        PREPLAY_TRACE_SCHEMA,
        ForwardPhase,
        RoutedExperts,
        RoutedLayer,
        RoutedRequest,
        RoutedToken,
    )
    from simllm.traffic import step_moe_alltoalls
    from simllm.traffic.routed_moe import ExpertPlacementSnapshot, RoutedMoeSupply

    cell_root = output_root / "c7-consumers"
    cell_root.mkdir(parents=True, exist_ok=True)
    record = STEP_SHAPES["decode8x2048"]()
    world = 8
    ep_ranks = tuple(range(world))

    # 1. Uneven 30-expert manifest -> HtsimStepSink live run
    uneven_manifest = declared_manifest(
        tp=1, dp=world, experts=DeclaredExpertLayout(**L24_30)
    )
    uneven_counts = local_experts_by_rank_from_manifest(uneven_manifest, ep_ranks)
    uneven_base_dims = replace(moe_dims(world), num_experts=30, local_num_experts=4)
    uneven_sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0,),
            dims=uneven_base_dims,
            workdir=cell_root / "uneven-sink",
            ep_ranks=ep_ranks,
            linkspeed_bps=400 * G,
            local_experts_by_rank=uneven_counts,
        )
    )
    uneven_outcome = uneven_sink(record)
    assert uneven_outcome is not None
    uneven_rank_weights = uneven_sink.rank_weight_bytes()
    uneven_rank_timings = uneven_sink._serial_lowerer().rank_timings(record)

    floor_dims = replace(moe_dims(world), num_experts=30, local_num_experts=3)
    floor_sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0,),
            dims=floor_dims,
            workdir=cell_root / "floor-shortcut-sink",
            ep_ranks=ep_ranks,
            linkspeed_bps=400 * G,
        )
    )
    floor_outcome = floor_sink(record)
    assert floor_outcome is not None

    # 2. All-owner expert_parallel=False manifest -> snapshot -> RoutedMoeSupply
    all_owner_manifest = declared_manifest(
        tp=1,
        dp=world,
        experts=DeclaredExpertLayout(**L24_32, expert_parallel=False),
    )
    engine_rank = 3
    all_owner_snapshot = ExpertPlacementSnapshot.from_manifest(
        all_owner_manifest,
        ep_ranks,
        multi_owner="local-or-lowest",
        local_rank=engine_rank,
    )
    routed_step = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[
            ScheduledRequest(
                request_id="alpha",
                phase=RequestPhase.DECODE,
                num_new_tokens=1,
                context_length=3,
            ),
            ScheduledRequest(
                request_id="beta",
                phase=RequestPhase.DECODE,
                num_new_tokens=1,
                context_length=3,
            ),
        ],
    )
    routed_requests = tuple(
        RoutedRequest(
            request_id=req_id,
            prompt_token_count=2,
            output_token_count=2,
            tokens=tuple(
                RoutedToken(
                    phase=phase,
                    token_index=tok_idx,
                    token_id=100 + tok_idx,
                    layers=tuple(
                        RoutedLayer(
                            layer_index=layer_idx,
                            expert_ids=tuple(
                                (layer_idx + tok_idx + k * 3) % 32
                                for k in range(8)
                            ),
                        )
                        for layer_idx in range(24)
                    ),
                )
                for phase, count in (
                    (ForwardPhase.PREFILL, 2),
                    (ForwardPhase.DECODE, 1),
                )
                for tok_idx in range(count)
            ),
        )
        for req_id in ("alpha", "beta")
    )
    supply = RoutedMoeSupply(
        engine_rank=engine_rank,
        placements=(all_owner_snapshot,),
        step_placement_epochs=((routed_step.step_index, 0),),
        routed_experts=RoutedExperts(
            trace_schema=PREPLAY_TRACE_SCHEMA,
            trace_sha256="a" * 64,
            expert_count=32,
            top_k=8,
            moe_layer_indices=tuple(range(24)),
            requests=routed_requests,
        ),
    )
    routed_a2a = step_moe_alltoalls(
        routed_step,
        moe_dims(world),
        ep_ranks,
        routed_supply=supply,
    )
    routed_message_count = sum(len(op.pair_payload_bytes) for op in routed_a2a)

    sharded_all_owner_sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(engine_rank,),
            dims=moe_dims(world),
            workdir=cell_root / "all-owner-sharded",
            linkspeed_bps=400 * G,
        )
    )
    unsharded_dims = replace(moe_dims(world), local_num_experts=32)
    unsharded_all_owner_sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(engine_rank,),
            dims=unsharded_dims,
            workdir=cell_root / "all-owner-unsharded",
            linkspeed_bps=400 * G,
        )
    )

    # 3. Granite vLLM uneven execution observations
    slices = (
        VllmBatchSlice(
            None,
            tuple(req.request_id for req in record.scheduled),
            record.total_new_tokens,
        ),
    )
    granite_obs, _granite_timing = build_granite_execution_observations(
        record,
        uneven_base_dims,
        ep_ranks,
        slices,
        RooflineProvider(efficiency=0.7),
        GPU_ENVELOPES["b100"],
        HostInitiationModel.ideal(),
        local_experts_by_rank=uneven_counts,
    )
    expert_ops = {
        op.rank: dict(op.work.config)["resident_experts"]
        for op in granite_obs.operations
        if isinstance(op.work, ComputeWork)
        and op.work.kernel == "vllm:granitemoe:experts"
        and dict(op.work.config)["layer"] == 0
    }

    # 4. Calibration extraction & ExternalOperationDatabase uneven handling
    ext_bottleneck = _case_dims(
        replace(uneven_base_dims, local_num_experts=30),
        {"id": "uneven-0", "family": "moe-communication-decode", "expert_participants": 8},
        allow_uneven_experts=True,
    )
    ext_tail = _case_dims(
        replace(uneven_base_dims, local_num_experts=30),
        {
            "id": "uneven-7",
            "family": "moe-communication-decode",
            "expert_participants": 8,
            "expert_rank": 7,
        },
        allow_uneven_experts=True,
    )
    db = ExternalOperationDatabase.load()
    sol_floor = db._moe_sol(
        num_tokens=64,
        hidden_size=4096,
        inter_size=1536,
        topk=8,
        num_experts=30,
        moe_tp_size=1,
        moe_ep_size=8,
        quant_mode="bfloat16",
        is_gated=True,
    )
    sol_uneven = db._moe_sol(
        num_tokens=64,
        hidden_size=4096,
        inter_size=1536,
        topk=8,
        num_experts=30,
        moe_tp_size=1,
        moe_ep_size=8,
        quant_mode="bfloat16",
        is_gated=True,
        uneven_expert_ownership=True,
    )
    sol_explicit_4 = db._moe_sol(
        num_tokens=64,
        hidden_size=4096,
        inter_size=1536,
        topk=8,
        num_experts=30,
        moe_tp_size=1,
        moe_ep_size=8,
        quant_mode="bfloat16",
        is_gated=True,
        local_num_experts=4,
    )

    owners = all_owner_snapshot.owner_map()
    return {
        "all_owner_projection": {
            "all_pairs_owned_by_engine_rank": all(
                rank == engine_rank for rank in owners.values()
            ),
            "distinct_pairs": len(owners),
            "noncollective_sharded_makespan_ps": (
                sharded_all_owner_sink.noncollective_step_latency_ps(record)
            ),
            "noncollective_unsharded_makespan_ps": (
                unsharded_all_owner_sink.noncollective_step_latency_ps(record)
            ),
            "routed_network_messages": routed_message_count,
        },
        "calibration": {
            "external_db_uneven_equals_explicit_4": sol_uneven == sol_explicit_4,
            "external_db_uneven_exceeds_floor": sol_uneven > sol_floor,
            "extraction_bottleneck_local_experts": ext_bottleneck.local_num_experts,
            "extraction_tail_local_experts": ext_tail.local_num_experts,
        },
        "granite_schedule_uneven": {
            "rank_0_experts_resident": expert_ops[0],
            "rank_7_experts_resident": expert_ops[7],
        },
        "uneven_step_sink_live": {
            "bottleneck_layer_calc_ns": uneven_rank_timings[0].per_layer_calc_ns,
            "bottleneck_rank_weight_bytes": uneven_rank_weights[0],
            "conserved_cluster_weight_bytes": sum(uneven_rank_weights.values()),
            "floor_divided_cluster_weight_bytes": floor_dims.weight_bytes * world,
            "floor_divided_shortcut_makespan_ps": floor_outcome.step_latency_ps,
            "makespan_delta_over_floor_shortcut_ps": (
                uneven_outcome.step_latency_ps - floor_outcome.step_latency_ps
            ),
            "tail_layer_calc_ns": uneven_rank_timings[7].per_layer_calc_ns,
            "tail_rank_weight_bytes": uneven_rank_weights[7],
            "uneven_makespan_ps": uneven_outcome.step_latency_ps,
        },
    }


def run_c8() -> dict[str, Any]:
    from examples.m5.run_m5 import STEP_SHAPES, moe_dims
    from simllm.adapters.vllm.schedule import (
        VllmBatchSlice,
        build_granite_execution_observations,
    )
    from simllm.calibration.extraction import _case_dims
    from simllm.compute import GPU_ENVELOPES, HostInitiationModel, RooflineProvider
    from simllm.placement import (
        DeclaredExpertLayout,
        DeclaredExpertMapExceptions,
        declared_manifest,
        declared_sglang_manifest,
    )
    from simllm.traffic.routed_moe import ExpertPlacementSnapshot

    record = STEP_SHAPES["decode8x2048"]()
    uneven_dims = replace(moe_dims(8), num_experts=30, local_num_experts=4)
    slices = (
        VllmBatchSlice(
            None,
            tuple(req.request_id for req in record.scheduled),
            record.total_new_tokens,
        ),
    )
    all_owner_manifest = declared_manifest(
        tp=1,
        dp=8,
        experts=DeclaredExpertLayout(**L24_32, expert_parallel=False),
    )
    controls = {
        "expert_intermediate_size 2050 indivisible by shard_count 8": lambda: (
            declared_manifest(
                tp=4,
                dp=2,
                experts=DeclaredExpertLayout(
                    **L24_32,
                    expert_parallel=False,
                    expert_intermediate_size=2050,
                ),
            )
        ),
        "vllm num_redundant_experts 2 without eplb": lambda: declared_manifest(
            tp=1,
            dp=8,
            experts=DeclaredExpertLayout(**L24_30, num_redundant_experts=2),
        ),
        "vllm eplb global_num_experts 34 indivisible by ep_size 8": lambda: (
            declared_manifest(
                tp=1,
                dp=8,
                experts=DeclaredExpertLayout(
                    **L24_32,
                    exceptions=DeclaredExpertMapExceptions(eplb=True),
                    num_redundant_experts=2,
                ),
            )
        ),
        "physical_to_logical_map missing logical expert 0": lambda: (
            DeclaredExpertLayout(
                num_layers=4,
                moe_layers=(0, 1, 2, 3),
                num_experts=4,
                physical_to_logical_map=(1, 1, 2, 3),
            )
        ),
        "unknown vllm all2all_backend": lambda: DeclaredExpertLayout(
            **L24_32, all2all_backend="unknown_ep_kernel"
        ),
        "pcp_size 0": lambda: DeclaredExpertLayout(**L24_32, pcp_size=0),
        "sp_size True": lambda: DeclaredExpertLayout(**L24_32, sp_size=True),
        "sglang tp 8 indivisible by attn_dp_size 3": lambda: (
            declared_sglang_manifest(tp=8, attn_dp_size=3)
        ),
        "sglang attn_cp_size 2 with moe_dp_size 4": lambda: (
            declared_sglang_manifest(
                tp=8, ep_size=2, moe_dp_size=4, attn_cp_size=2
            )
        ),
        "sglang tp 8 indivisible by decode_cp_size 3": lambda: (
            declared_sglang_manifest(tp=8, decode_cp_size=3)
        ),
        "sglang pp_layer_partition wrong stage count": lambda: (
            declared_sglang_manifest(
                tp=2, pp=4, pp_layer_partition="15,15,31"
            )
        ),
        "sglang pp_layer_partition wrong layer sum": lambda: (
            declared_sglang_manifest(
                tp=2,
                pp=2,
                ep_size=2,
                pp_layer_partition="10,10",
                experts=DeclaredExpertLayout(**L24_32),
            )
        ),
        "sglang gpu_id exceeds gpus_per_node": lambda: (
            declared_sglang_manifest(
                tp=4, gpus_per_node=8, base_gpu_id=2, gpu_id_step=2
            )
        ),
        "sglang ep_join_rank_offset without elastic_ep_initial_size": lambda: (
            declared_sglang_manifest(tp=4, ep_size=4, ep_join_rank_offset=4)
        ),
        "snapshot default refuses multi-owner manifest": lambda: (
            ExpertPlacementSnapshot.from_manifest(all_owner_manifest, tuple(range(8)))
        ),
        "granite schedule default refuses uneven local_num_experts": lambda: (
            build_granite_execution_observations(
                record,
                uneven_dims,
                tuple(range(8)),
                slices,
                RooflineProvider(efficiency=0.7),
                GPU_ENVELOPES["b100"],
                HostInitiationModel.ideal(),
            )
        ),
        "calibration extraction default refuses uneven participant count": lambda: (
            _case_dims(
                replace(uneven_dims, local_num_experts=30),
                {
                    "id": "uneven-default",
                    "family": "moe-communication-decode",
                    "expert_participants": 8,
                },
            )
        ),
    }
    refusals = {label: _refusal(thunk) for label, thunk in controls.items()}
    return {
        "all_refused": all(msg is not None for msg in refusals.values()),
        "refusals": refusals,
    }


def analyze_observation(
    observation: dict[str, Any],
    frozen: dict[str, Any],
    amendment: dict[str, Any],
) -> dict[str, Any]:
    findings: list[str] = []
    cells = observation["cells"]
    fc = frozen["cells"]

    if observation.get("expectations_commit") != EXPECTATIONS_COMMIT:
        findings.append("expectations commit identity")

    # Fatal compatibility digests
    for label, expected in frozen["baseline"]["placement_records"].items():
        row = cells["compatibility_digests"].get(label, {})
        if row.get("bytes") != expected["bytes"] or row.get("sha256") != expected["sha256"]:
            findings.append(f"digest {label}")

    # Fatal prior study checks
    for study_key, frozen_key in (
        ("place3_study_check", "place3_study_check_reproduces"),
        ("place13_study_check", "place13_study_check_reproduces"),
        ("place7_11_study_check", "place7_11_study_check_reproduces"),
    ):
        if cells[study_key]["reproduces"] is not frozen["baseline"]["prior_study_checks"][frozen_key]:
            findings.append(study_key)

    # Fatal off-path defaults
    if not all(cells["off_path_defaults"].values()):
        findings.append("off_path_defaults")

    # C1
    c1 = cells["c1_expert_tensor_shard"]
    fc1 = fc["c1_expert_tensor_shard"]
    if not c1["round_trips"]:
        findings.append("c1: round_trips")
    if c1["vllm_ep_off_rank_9"] != fc1["vllm_ep_off"]["rank_9"]:
        findings.append("c1: vllm_ep_off_rank_9")
    if c1["vllm_ep_on_rank_3"] != fc1["vllm_ep_on"]["rank_3"]:
        findings.append("c1: vllm_ep_on_rank_3")
    if c1["sglang_rank_5"] != fc1["sglang"]["rank_5"]:
        findings.append("c1: sglang_rank_5")

    # C2
    c2 = cells["c2_eplb_redundant_and_epochs"]
    fc2 = fc["c2_eplb_redundant_and_epochs"]
    if not c2["round_trips"]:
        findings.append("c2: round_trips")
    if c2["rank_7_epoch_0"] != fc2["rank_7_epoch_0_trivial"]:
        findings.append("c2: rank_7_epoch_0")
    if c2["rank_7_epoch_3"] != fc2["rank_7_epoch_3_rebalanced"]:
        findings.append("c2: rank_7_epoch_3")
    if c2["resolved_strategy_from_round_robin"] != fc2["resolved_strategy_from_round_robin"]:
        findings.append("c2: resolved_strategy")

    # C3
    c3 = cells["c3_all2all_widths_and_backends"]
    fc3 = fc["c3_all2all_widths_and_backends"]
    if (
        c3["dp1_pcp1_sp1_ht"] != fc3["dp1_pcp1_sp1_ht_keeps_round_robin"]
        or c3["dp1_pcp1_sp2_ht"] != fc3["dp1_pcp1_sp2_ht_forces_linear"]
        or c3["dp1_pcp2_sp1_ht"] != fc3["dp1_pcp2_sp1_ht_forces_linear"]
        or c3["dp1_pcp2_sp1_ll"] != fc3["dp1_pcp2_sp1_ll_keeps_round_robin"]
        or c3["dp2_pcp1_sp1_nixl"] != fc3["dp2_pcp1_sp1_nixl_keeps_round_robin"]
        or c3["pcp2_manifest"]["rank_5"] != fc3["pcp2_manifest"]["rank_5"]
        or c3["pcp2_manifest"]["world_size"] != fc3["pcp2_manifest"]["world_size"]
    ):
        findings.append("c3: all2all widths and pcp manifest")

    # C4
    c4 = cells["c4_sglang_attention_and_dcp_groups"]
    fc4 = fc["c4_sglang_attention_and_dcp_groups"]
    for key in ("rank_5_attn_cp", "rank_5_attn_tp", "rank_5_moe_dp"):
        if c4["attn_cp2_moe_dp1_shares_moe_dp"][key] != fc4["attn_cp2_moe_dp1_shares_moe_dp"][key]:
            findings.append(f"c4: shared cp {key}")
    if c4["attn_dp2_attn_cp2_dcp2_rank_5"] != fc4["attn_dp2_attn_cp2_dcp2"]["rank_5"]:
        findings.append("c4: attn_dp2_attn_cp2_dcp2_rank_5")

    # C5
    c5 = cells["c5_sglang_partition_override_and_oracle"]
    fc5 = fc["c5_sglang_partition_override_and_oracle"]
    if c5["declared_rows"] != fc5["overrides"] or not c5["manifest_agrees"]:
        findings.append("c5: partition overrides")
    if fc5["oracle_required_for_closure"] and (
        not c5["oracle_ran"]
        or not c5["oracle_matches"]
        or fc5["oracle_version_suffix"] not in c5["oracle_version"]
    ):
        findings.append("c5: sglang partition oracle")

    # C6
    c6 = cells["c6_sglang_eplb_shared_elastic_and_gpu_ids"]
    fc6 = fc["c6_sglang_eplb_shared_elastic_and_gpu_ids"]
    if not c6["round_trips"]:
        findings.append("c6: round_trips")
    if (
        c6["gpu_numbering_local_ranks"]
        != amendment["c6_gpu_numbering"]["local_ranks_node_0"]
    ):
        findings.append("c6: gpu_numbering")
    if (
        c6["fused_shared_and_eplb_rank_3"]["fused_shared_expert_ids"]
        != fc6["fused_shared_and_eplb"]["fused_shared_expert_ids"]
        or c6["fused_shared_and_eplb_rank_3"]["local_expert_ids"]
        != fc6["fused_shared_and_eplb"]["rank_3_local_expert_ids"]
    ):
        findings.append("c6: fused_shared_and_eplb")
    if c6["elastic_joiner_rank_1"] != fc6["elastic_joiner"]["rank_1"]:
        findings.append("c6: elastic_joiner_rank_1")

    # C7 scored prospective rows (7 rows)
    c7 = cells["c7_consumers_uneven_and_all_owner_live"]
    fc7 = fc["c7_consumers_uneven_and_all_owner_live"]
    u_live = c7["uneven_step_sink_live"]
    fu_live = fc7["uneven_step_sink_live"]
    ao = c7["all_owner_projection"]
    fao = fc7["all_owner_projection"]
    gr = c7["granite_schedule_uneven"]
    fgr = fc7["granite_schedule_uneven"]
    cal = c7["calibration"]
    fcal = fc7["calibration"]

    scored_checks = {
        "row1_uneven_live_makespan": (
            u_live["uneven_makespan_ps"] == fu_live["expected_uneven_makespan_ps"]
            and u_live["bottleneck_layer_calc_ns"] == fu_live["bottleneck_layer_calc_ns"]
            and u_live["tail_layer_calc_ns"] == fu_live["tail_layer_calc_ns"]
        ),
        "row2_uneven_delta_over_floor_shortcut": (
            u_live["floor_divided_shortcut_makespan_ps"]
            == fu_live["floor_divided_shortcut_makespan_ps"]
            and u_live["makespan_delta_over_floor_shortcut_ps"]
            == fu_live["makespan_delta_over_floor_shortcut_ps"]
        ),
        "row3_cluster_weight_byte_conservation": (
            u_live["conserved_cluster_weight_bytes"]
            == fu_live["conserved_cluster_weight_bytes"]
            and u_live["floor_divided_cluster_weight_bytes"]
            == fu_live["floor_divided_cluster_weight_bytes"]
            and u_live["bottleneck_rank_weight_bytes"]
            == fu_live["bottleneck_rank_weight_bytes"]
            and u_live["tail_rank_weight_bytes"] == fu_live["tail_rank_weight_bytes"]
        ),
        "row4_all_owner_zero_fabric_routing": (
            ao["all_pairs_owned_by_engine_rank"]
            and ao["distinct_pairs"] == fao["distinct_pairs"]
            and ao["routed_network_messages"] == fao["routed_network_messages"]
        ),
        "row5_all_owner_sharded_vs_unsharded_latency": (
            ao["noncollective_sharded_makespan_ps"]
            == fao["noncollective_sharded_makespan_ps"]
            and ao["noncollective_unsharded_makespan_ps"]
            == fao["noncollective_unsharded_makespan_ps"]
        ),
        "row6_granite_uneven_schedule": (
            gr["rank_0_experts_resident"] == fgr["rank_0_experts_resident"]
            and gr["rank_7_experts_resident"] == fgr["rank_7_experts_resident"]
        ),
        "row7_calibration_remainder_preservation": (
            cal["extraction_bottleneck_local_experts"]
            == fcal["extraction_bottleneck_local_experts"]
            and cal["extraction_tail_local_experts"]
            == fcal["extraction_tail_local_experts"]
            and cal["external_db_uneven_equals_explicit_4"]
            and cal["external_db_uneven_exceeds_floor"]
        ),
    }
    for name, passed in scored_checks.items():
        if not passed:
            findings.append(f"c7: {name}")

    # C8 rejection controls
    c8 = cells["c8_refusals"]
    if (
        sorted(c8["refusals"]) != sorted(fc["c8_refusals"])
        or not c8["all_refused"]
    ):
        findings.append("c8: refusals")

    passed_scored = sum(1 for ok in scored_checks.values() if ok)
    return {
        "evidence": {
            "fatal_compatibility_digests": len(frozen["baseline"]["placement_records"]),
            "fatal_off_path_defaults": 1,
            "fatal_prior_study_checks": 3,
            "rejection_controls": len(c8["refusals"]),
            "scored_prospective_passed": passed_scored,
            "scored_prospective_total": len(scored_checks),
            "structural_exact_cells": len(frozen["evidence"]["structural_exact_cells"]),
        },
        "findings": findings,
        "scored_checks": scored_checks,
        "status": "VOID" if findings else "PASS",
    }


def run_study(output_root: Path, sglang_python: Path | None) -> dict[str, Any]:
    frozen = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    amendment = json.loads(AMENDMENT_PATH.read_text(encoding="utf-8"))
    cells = {
        "c1_expert_tensor_shard": run_c1(output_root),
        "c2_eplb_redundant_and_epochs": run_c2(output_root),
        "c3_all2all_widths_and_backends": run_c3(),
        "c4_sglang_attention_and_dcp_groups": run_c4(),
        "c5_sglang_partition_override_and_oracle": run_c5(output_root, sglang_python),
        "c6_sglang_eplb_shared_elastic_and_gpu_ids": run_c6(output_root),
        "c7_consumers_uneven_and_all_owner_live": run_c7(output_root),
        "c8_refusals": run_c8(),
        "compatibility_digests": run_compatibility_digests(output_root),
        "off_path_defaults": run_off_path_defaults(),
        "place13_study_check": run_study_check(
            output_root, PLACE13_STUDY, "place13-study-check", sglang_python
        ),
        "place3_study_check": run_study_check(
            output_root, PLACE3_STUDY, "place3-study-check", sglang_python
        ),
        "place7_11_study_check": run_study_check(
            output_root, PLACE7_11_STUDY, "place7-11-study-check", sglang_python
        ),
    }
    observation = {"cells": cells, "expectations_commit": EXPECTATIONS_COMMIT}
    analysis = analyze_observation(observation, frozen, amendment)
    return {
        "amendment_commit": AMENDMENT_COMMIT,
        "cells": cells,
        "evidence": analysis["evidence"],
        "expectations_commit": EXPECTATIONS_COMMIT,
        "findings": analysis["findings"],
        "implementation_commit": _git_output("rev-parse", "HEAD"),
        "schema": RESULT_SCHEMA,
        "scored_checks": analysis["scored_checks"],
        "status": analysis["status"],
    }


def comparable(summary: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(summary)
    out.pop("implementation_commit", None)
    c5 = out.get("cells", {}).get("c5_sglang_partition_override_and_oracle")
    if (
        isinstance(c5, dict)
        and isinstance(c5.get("oracle_version"), str)
        and c5["oracle_version"].endswith("+gbfeae4e79")
    ):
        c5.pop("oracle_version", None)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the PLACE-8, PLACE-14, and PLACE-15 qualification study"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=_default_output_root(),
        help=f"fresh external artifact directory; defaults to {DATA_ROOT_ENV}/{STUDY_NAME}",
    )
    parser.add_argument(
        "--sglang-python",
        type=Path,
        default=_default_sglang_python(),
        help=f"Python interpreter with SGLang installed; defaults to {SGLANG_ENV}/bin/python",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare this run against the tracked results.json instead of writing it",
    )
    args = parser.parse_args()
    if args.output_root is None:
        raise SystemExit(f"provide --output-root or set {DATA_ROOT_ENV}")
    output_root = args.output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise SystemExit("output root must be absent or empty")
    output_root.mkdir(parents=True, exist_ok=True)
    _require_expectations_ancestor()

    summary = run_study(output_root, args.sglang_python)
    _write_json(output_root / "results.json", summary)
    print(
        json.dumps(
            {
                "evidence": summary["evidence"],
                "findings": summary["findings"],
                "scored_checks": summary["scored_checks"],
                "status": summary["status"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    if args.check:
        tracked = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        if tracked.get("expectations_commit") != EXPECTATIONS_COMMIT:
            raise SystemExit(
                f"tracked results.json names expectations commit "
                f"{tracked.get('expectations_commit')!r}, not {EXPECTATIONS_COMMIT!r}"
            )
        if tracked.get("amendment_commit") != AMENDMENT_COMMIT:
            raise SystemExit(
                f"tracked results.json names amendment commit "
                f"{tracked.get('amendment_commit')!r}, not {AMENDMENT_COMMIT!r}"
            )
        if comparable(summary) != comparable(tracked):
            raise SystemExit("this run disagrees with the tracked results.json")
        print("check: this run reproduces the tracked results.json")
    else:
        _write_json(RESULTS_PATH, summary)

    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
