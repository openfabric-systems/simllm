"""PLACE-8, PLACE-14, and PLACE-15: declared MoE dimensions, SGLang variants, and uneven/all-owner consumers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from examples.m5.run_m5 import STEP_SHAPES, moe_dims
from simllm.adapters.vllm.schedule import (
    VllmBatchSlice,
    build_granite_execution_observations,
)
from simllm.backends.step_lowerer import SerialStepLowerer, SerialStepLowererConfig
from simllm.calibration.external_db import ExternalOperationDatabase
from simllm.calibration.extraction import ModelExtractionError, _case_dims
from simllm.compute import GPU_ENVELOPES, HostInitiationModel, RooflineProvider
from simllm.core import CollectiveWork, ComputeWork
from simllm.placement import (
    DECLARED_VLLM_ALL2ALL_BACKENDS,
    DECLARED_VLLM_ROUND_ROBIN_ALL2ALL_BACKENDS,
    DeclaredExpertLayout,
    DeclaredExpertMapExceptions,
    ExpertTensorShard,
    PlacementManifest,
    declared_manifest,
    declared_pipeline_placement,
    declared_resolved_placement_strategy,
    declared_sglang_manifest,
    declared_sglang_pipeline_partition,
    local_experts_by_rank_from_manifest,
)
from simllm.traffic.routed_moe import (
    MULTI_OWNER_SNAPSHOT_POLICIES,
    ExpertPlacementSnapshot,
)

ROOT = Path(__file__).resolve().parents[1]
EXPECTATIONS_PATH = (
    ROOT / "examples" / "declared_moe_sglang_completeness_v1" / "expectations.json"
)
L48 = {"num_layers": 48, "moe_layers": tuple(range(48)), "num_experts": 32}
L24_32 = {"num_layers": 24, "moe_layers": tuple(range(24)), "num_experts": 32}
L24_30 = {"num_layers": 24, "moe_layers": tuple(range(24)), "num_experts": 30}


def _expectations() -> dict:
    return json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))


def test_five_reference_manifests_remain_byte_identical(tmp_path: Path) -> None:
    frozen = _expectations()["baseline"]["placement_records"]
    builders = {
        "m4_tp8": lambda: declared_manifest(tp=8),
        "m5_tp1_dp8": lambda: declared_manifest(tp=1, dp=8),
        "rail_pp8": lambda: declared_pipeline_placement(8),
        "width_tp64": lambda: declared_manifest(tp=64, nodes=8, gpus_per_node=8),
        "worked_example_tp4_pp2_dp2": lambda: declared_manifest(tp=4, pp=2, dp=2),
    }
    for name, build in builders.items():
        payload = build().save(tmp_path / f"{name}.json").read_bytes()
        assert len(payload) == frozen[name]["bytes"]
        assert hashlib.sha256(payload).hexdigest() == frozen[name]["sha256"]


def test_place15_expert_tensor_shard_vllm_and_sglang_round_trip(
    tmp_path: Path,
) -> None:
    fc1 = _expectations()["cells"]["c1_expert_tensor_shard"]
    vllm_off = declared_manifest(
        tp=4,
        pp=2,
        dp=2,
        experts=DeclaredExpertLayout(
            **L48, expert_parallel=False, expert_intermediate_size=2048
        ),
    )
    assert vllm_off.by_rank(9).expert_tensor_shard == ExpertTensorShard(
        shard_rank=fc1["vllm_ep_off"]["rank_9"]["shard_rank"],
        shard_count=fc1["vllm_ep_off"]["rank_9"]["shard_count"],
        intermediate_size_per_partition=fc1["vllm_ep_off"]["rank_9"][
            "intermediate_size_per_partition"
        ],
    )
    assert (
        PlacementManifest.load(vllm_off.save(tmp_path / "vllm_off.json"))
        == vllm_off
    )

    # record_expert_tensor_shard without intermediate_size omits partition width in JSON
    unpriced = declared_manifest(
        tp=2,
        dp=2,
        experts=DeclaredExpertLayout(
            **L24_32, expert_parallel=False, record_expert_tensor_shard=True
        ),
    )
    unpriced_path = unpriced.save(tmp_path / "unpriced.json")
    raw = json.loads(unpriced_path.read_text(encoding="utf-8"))
    assert raw["ranks"][3]["expert_tensor_shard"] == {
        "shard_count": 4,
        "shard_rank": 3,
    }
    assert PlacementManifest.load(unpriced_path) == unpriced

    sglang = declared_sglang_manifest(
        tp=8,
        ep_size=2,
        experts=DeclaredExpertLayout(**L48, expert_intermediate_size=2048),
    )
    assert sglang.by_rank(5).expert_tensor_shard == ExpertTensorShard(
        shard_rank=1,
        shard_count=4,
        intermediate_size_per_partition=512,
    )
    assert PlacementManifest.load(sglang.save(tmp_path / "sglang.json")) == sglang


def test_place15_eplb_redundant_physical_experts_and_rebalance_epochs(
    tmp_path: Path,
) -> None:
    fc2 = _expectations()["cells"]["c2_eplb_redundant_and_epochs"]
    epoch0 = declared_manifest(
        tp=1,
        dp=8,
        experts=DeclaredExpertLayout(
            **L24_30,
            placement_strategy="round_robin",
            exceptions=DeclaredExpertMapExceptions(eplb=True),
            num_redundant_experts=2,
        ),
    )
    r7_0 = epoch0.by_rank(7)
    assert r7_0.local_expert_ids[0] == fc2["rank_7_epoch_0_trivial"]["local_expert_ids"]
    assert [list(p) for p in r7_0.local_physical_expert_map[0]] == fc2[
        "rank_7_epoch_0_trivial"
    ]["physical_to_logical"]
    assert local_experts_by_rank_from_manifest(epoch0, range(8)) == {
        rank: 4 for rank in range(8)
    }

    per_layer_map = {
        layer: tuple(range(28)) + (27, 28, 29, 5) for layer in range(24)
    }
    epoch3 = declared_manifest(
        tp=1,
        dp=8,
        experts=DeclaredExpertLayout(
            **L24_30,
            placement_epoch=3,
            exceptions=DeclaredExpertMapExceptions(eplb=True),
            num_redundant_experts=2,
            physical_to_logical_map=per_layer_map,
        ),
    )
    r7_3 = epoch3.by_rank(7)
    assert r7_3.placement_epoch == 3
    assert r7_3.local_expert_ids[0] == fc2["rank_7_epoch_3_rebalanced"]["local_expert_ids"]
    assert PlacementManifest.load(epoch3.save(tmp_path / "epoch3.json")) == epoch3


def test_place15_all2all_widths_and_pcp_rank_space() -> None:
    assert "deepep_low_latency" in DECLARED_VLLM_ROUND_ROBIN_ALL2ALL_BACKENDS
    assert "nixl_ep" in DECLARED_VLLM_ROUND_ROBIN_ALL2ALL_BACKENDS
    assert len(DECLARED_VLLM_ALL2ALL_BACKENDS) == 12

    for dp_size, pcp_size, sp_size, backend, expected in (
        (1, 1, 1, "deepep_high_throughput", "round_robin"),
        (1, 1, 2, "deepep_high_throughput", "linear"),
        (1, 2, 1, "deepep_high_throughput", "linear"),
        (1, 2, 1, "deepep_low_latency", "round_robin"),
        (2, 1, 1, "nixl_ep", "round_robin"),
    ):
        layout = DeclaredExpertLayout(
            **L24_32,
            placement_strategy="round_robin",
            pcp_size=pcp_size,
            sp_size=sp_size,
            all2all_backend=backend,
        )
        assert (
            declared_resolved_placement_strategy(layout, 8, dp_size=dp_size)
            == expected
        )

    manifest = declared_manifest(
        tp=2,
        pp=1,
        dp=2,
        pcp=2,
        experts=DeclaredExpertLayout(**L24_32, pcp_size=2),
    )
    assert len(manifest.ranks) == 8
    r5 = manifest.by_rank(5)
    assert r5.groups["pcp"].global_ranks == [5, 7]
    assert r5.groups["ep"].global_ranks == list(range(8))
    assert r5.groups["ep"].rank_in_group == 5


def test_place14_sglang_attention_dcp_partitions_elastic_shared_and_gpu_ids(
    tmp_path: Path,
) -> None:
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
    assert f5.groups["dcp"].global_ranks == [4, 5]
    assert f5.groups["attn_dp"].global_ranks == [1, 5]
    assert f5.groups["attn_cp"].global_ranks == [5, 7]
    assert f5.groups["attn_tp"].global_ranks == [4, 5]

    shared_cp = declared_sglang_manifest(
        tp=8,
        ep_size=4,
        moe_dp_size=1,
        attn_cp_size=2,
        experts=DeclaredExpertLayout(**L48),
    )
    assert (
        shared_cp.by_rank(5).groups["moe_dp"].global_ranks
        == shared_cp.by_rank(5).groups["attn_cp"].global_ranks
        == [1, 5]
    )

    assert declared_sglang_pipeline_partition(
        61, 4, layer_partition="14,15,16,16"
    ) == ((0, 14), (14, 29), (29, 45), (45, 61))
    assert declared_sglang_pipeline_partition(
        24, 2, layer_partition=(10, 14)
    ) == ((0, 10), (10, 24))

    gpu_manifest = declared_sglang_manifest(
        tp=2, pp=2, nodes=1, gpus_per_node=8, base_gpu_id=1, gpu_id_step=2
    )
    assert [r.local_rank for r in gpu_manifest.ranks] == [1, 3, 3, 5]

    fused_shared = declared_sglang_manifest(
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
    assert fused_shared.by_rank(3).fused_shared_expert_ids[0] == [14, 15]
    assert local_experts_by_rank_from_manifest(fused_shared, range(4)) == {
        0: 6,
        1: 6,
        2: 6,
        3: 6,
    }

    elastic = declared_sglang_manifest(
        tp=4,
        ep_size=4,
        ep_join_rank_offset=4,
        elastic_ep_initial_size=4,
        experts=DeclaredExpertLayout(
            num_layers=12, moe_layers=tuple(range(12)), num_experts=32
        ),
    )
    assert elastic.by_rank(1).elastic_ep_rank == 5
    assert elastic.by_rank(1).local_expert_ids[0] == list(range(8, 16))
    assert [p for p, _ in elastic.by_rank(1).local_physical_expert_map[0]] == list(
        range(40, 48)
    )
    assert PlacementManifest.load(elastic.save(tmp_path / "elastic.json")) == elastic


def test_place8_snapshot_multi_owner_policies_and_lowerer_uneven_ranks() -> None:
    assert MULTI_OWNER_SNAPSHOT_POLICIES == (
        "refuse",
        "local-or-lowest",
        "lowest-rank",
        "round-robin",
    )
    all_owner = declared_manifest(
        tp=1,
        dp=8,
        experts=DeclaredExpertLayout(**L24_32, expert_parallel=False),
    )
    all_table = ExpertPlacementSnapshot.all_owners_from_manifest(
        all_owner, range(8)
    )
    assert len(all_table) == 768
    assert all_table[(0, 0)] == tuple(range(8))

    with pytest.raises(ValueError, match="expert has multiple owners"):
        ExpertPlacementSnapshot.from_manifest(all_owner, range(8))

    local_snap = ExpertPlacementSnapshot.from_manifest(
        all_owner, range(8), multi_owner="local-or-lowest", local_rank=3
    )
    assert set(local_snap.owner_map().values()) == {3}

    lowest_snap = ExpertPlacementSnapshot.from_manifest(
        all_owner, range(8), multi_owner="lowest-rank"
    )
    assert set(lowest_snap.owner_map().values()) == {0}

    rr_snap = ExpertPlacementSnapshot.from_manifest(
        all_owner, range(8), multi_owner="round-robin"
    )
    assert set(rr_snap.owner_map().values()) == set(range(8))

    uneven = declared_manifest(
        tp=1, dp=8, experts=DeclaredExpertLayout(**L24_30)
    )
    counts = local_experts_by_rank_from_manifest(uneven, range(8))
    assert counts == {0: 4, 1: 4, 2: 4, 3: 4, 4: 4, 5: 4, 6: 3, 7: 3}

    record = STEP_SHAPES["decode8x2048"]()
    base_dims = replace(moe_dims(8), num_experts=30, local_num_experts=4)
    lowerer = SerialStepLowerer(
        SerialStepLowererConfig(
            dims=base_dims,
            tp_ranks=(0,),
            ep_ranks=tuple(range(8)),
            local_experts_by_rank=counts,
        )
    )
    timings = lowerer.rank_timings(record)
    assert timings[0].per_layer_calc_ns == 10_111
    assert timings[7].per_layer_calc_ns == 9_549
    graph = lowerer.lower(record)
    by_id = {op.operation_id: op for op in graph.operations}
    assert by_id["step-0:layer-0:rank-0:compute"].work.nominal_duration_ps == 10_111_000
    assert by_id["step-0:layer-0:rank-7:compute"].work.nominal_duration_ps == 9_549_000

    slices = (
        VllmBatchSlice(
            None,
            tuple(req.request_id for req in record.scheduled),
            record.total_new_tokens,
        ),
    )
    with pytest.raises(ValueError, match="ep_ranks disagree"):
        build_granite_execution_observations(
            record,
            base_dims,
            range(8),
            slices,
            RooflineProvider(efficiency=0.7),
            GPU_ENVELOPES["b100"],
            HostInitiationModel.ideal(),
        )
    obs_uneven, _ = build_granite_execution_observations(
        record,
        base_dims,
        range(8),
        slices,
        RooflineProvider(efficiency=0.7),
        GPU_ENVELOPES["b100"],
        HostInitiationModel.ideal(),
        allow_uneven_experts=True,
    )
    expert_ops = {
        op.rank: op.work.hbm_bytes
        for op in obs_uneven.operations
        if isinstance(op.work, ComputeWork)
        and op.work.kernel == "vllm:granitemoe:experts"
        and dict(op.work.config)["layer"] == 0
    }
    assert expert_ops[0] > expert_ops[7]

    obs_all, _ = build_granite_execution_observations(
        record,
        replace(moe_dims(8), local_num_experts=32),
        range(8),
        slices,
        RooflineProvider(efficiency=0.7),
        GPU_ENVELOPES["b100"],
        HostInitiationModel.ideal(),
        all_owners=True,
    )
    assert not any(
        isinstance(op.work, CollectiveWork) for op in obs_all.operations
    )


def test_place8_calibration_extraction_and_external_db_uneven_experts() -> None:
    dims30 = replace(moe_dims(8), num_experts=30, local_num_experts=30)
    cell = {
        "id": "moe-decode-30",
        "family": "moe-communication-decode",
        "expert_participants": 8,
    }
    with pytest.raises(ModelExtractionError, match="experts do not divide"):
        _case_dims(dims30, cell)

    assert _case_dims(dims30, cell, allow_uneven_experts=True).local_num_experts == 4
    assert (
        _case_dims(
            dims30,
            {**cell, "expert_rank": 7, "uneven_expert_ownership": True},
        ).local_num_experts
        == 3
    )
    assert (
        _case_dims(dims30, {**cell, "all_owner_experts": True}).local_num_experts
        == 30
    )

    db = ExternalOperationDatabase.load()
    floor_sol = db._moe_sol(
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
    ceil_sol = db._moe_sol(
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
    assert ceil_sol > floor_sol
