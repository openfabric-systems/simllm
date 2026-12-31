"""Unit tests for manifest-backed CoarseDeviceProfile (CORE-14) and ring/tag expansion (CORE-16)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from simllm.core import (
    CONTROL_GOAL_TAG_OFFSET,
    MAX_GOAL_TAG,
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CollectiveWork,
    ControlMode,
    ControlWork,
    EventPhase,
    ExecutionGraph,
    ExecutionOperation,
    RequestBookkeeper,
    ResourceKind,
    collective_goal_tags,
    control_goal_tag_bases,
    execution_result_to_json,
    ring_shard_bytes,
)
from simllm.placement import (
    FabricNodePlacement,
    FabricTopologyManifest,
    GpuFabricPlacement,
    NicFabricPlacement,
    PlacementManifest,
    RankPlacement,
    declared_manifest,
    declared_shared_nic_fabric,
)
from simllm.traffic import (
    plan_execution_graph_collectives,
    project_execution_graph_goal,
)


def test_default_profile_preserves_8x8_and_expansion_off_paths() -> None:
    with pytest.raises(ValueError, match="exactly eight GPUs"):
        CoarseDeviceProfile(gpus_per_node=4)
    with pytest.raises(ValueError, match="exactly eight RNICs"):
        CoarseDeviceProfile(rnics_per_node=4)

    rt = CoarseDeviceRuntime()
    for bad_payload in (0, 1, 3, 7):
        g_ring = ExecutionGraph(
            f"off-ring-{bad_payload}",
            0,
            0,
            (
                ExecutionOperation(
                    "ring",
                    0,
                    "nccl",
                    CollectiveWork("all-reduce", (0, 1, 2, 3), bad_payload, "ring"),
                ),
            ),
        )
        with pytest.raises(ValueError, match="CORE-16"):
            rt.execute(g_ring)

    g_ctrl = ExecutionGraph(
        "off-ctrl-1025",
        0,
        0,
        (
            ExecutionOperation(
                "ctrl",
                0,
                "ctrl",
                ControlWork("wide", tuple(range(1, 1026)), 64),
            ),
        ),
    )
    with pytest.raises(ValueError, match="at most 1024 destinations"):
        rt.execute(g_ctrl)
    assert rt.last_report is None
    assert rt.bypass_ledger is not None
    assert rt.bypass_ledger.records == ()


def test_manifest_backed_8x8_matches_fixed_profile_byte_for_byte() -> None:
    pm = declared_manifest(tp=8, dp=2, nodes=2, gpus_per_node=8)
    fm = declared_shared_nic_fabric(pm, gpus_per_nic=1)
    fixed = CoarseDeviceProfile(rnic_rate_bps=400_000_000_000)
    manifest_prof = CoarseDeviceProfile.from_manifests(
        pm,
        fm,
        rnic_rate_bps=400_000_000_000,
        allow_ring_remainder_chunking=True,
        allow_wide_goal_tags=True,
    )
    assert manifest_prof.has_manifests is True
    assert manifest_prof.gpus_per_node == 8
    assert manifest_prof.rnics_per_node == 8
    assert manifest_prof.mapped_ranks == tuple(range(16))

    graph = ExecutionGraph(
        "equiv-8x8",
        0,
        5_000,
        (
            ExecutionOperation(
                "ring",
                0,
                "nccl",
                CollectiveWork("all-reduce", (0, 8), 1024, "ring", "tp"),
            ),
            ExecutionOperation(
                "ctrl",
                0,
                "ctrl",
                ControlWork("notify", (8, 9), 512, ControlMode.SYNCHRONOUS),
                depends_on=("ring",),
            ),
        ),
    )
    rt_fixed = CoarseDeviceRuntime(fixed)
    rt_man = CoarseDeviceRuntime(manifest_prof)
    res_fixed = rt_fixed.execute(graph)
    res_man = rt_man.execute(graph)
    assert execution_result_to_json(res_man) == execution_result_to_json(res_fixed)
    assert rt_man.last_report is not None and rt_fixed.last_report is not None
    assert rt_man.last_report.wqes == rt_fixed.last_report.wqes


def test_shared_nic_and_heterogeneous_manifests_resolve_locality_and_contention() -> None:
    pm = declared_manifest(tp=4, dp=2, nodes=2, gpus_per_node=4)
    fm_ded = declared_shared_nic_fabric(pm, gpus_per_nic=1)
    fm_sh2 = declared_shared_nic_fabric(pm, gpus_per_nic=2)

    ops = tuple(
        ExecutionOperation(
            f"c-{r}",
            r,
            f"l-{r}",
            ControlWork("send", (r + 4,), 1_048_576, ControlMode.SYNCHRONOUS),
        )
        for r in range(4)
    )
    rt_ded = CoarseDeviceRuntime(CoarseDeviceProfile.from_manifests(pm, fm_ded))
    rt_sh2 = CoarseDeviceRuntime(CoarseDeviceProfile.from_manifests(pm, fm_sh2))
    res_ded = rt_ded.execute(ExecutionGraph("ded", 0, 0, ops))
    res_sh2 = rt_sh2.execute(ExecutionGraph("sh2", 0, 0, ops))
    assert res_ded.completed_at_ps == 20_971_520
    assert res_sh2.completed_at_ps == 41_943_040
    assert rt_sh2.last_report is not None
    assert {w.rnic_id for w in rt_sh2.last_report.wqes} == {
        "node-0:rnic-0",
        "node-0:rnic-1",
    }

    # Heterogeneous manifest: 2 GPUs / 1 NIC on host-a, 1 GPU / 1 NIC on host-b
    p_het = PlacementManifest(
        ranks=[
            RankPlacement(0, "host-a", 0),
            RankPlacement(1, "host-a", 1),
            RankPlacement(2, "host-b", 0),
        ]
    )
    f_het = FabricTopologyManifest(
        nodes=[
            FabricNodePlacement(
                node_id="host-a",
                pool_role="declared",
                gpus=(
                    GpuFabricPlacement(0, "g0", "host-a", "p0", "host-a:nic-0"),
                    GpuFabricPlacement(1, "g1", "host-a", "p1", "host-a:nic-0"),
                ),
                nics=(
                    NicFabricPlacement("host-a:nic-0", "host-a", "f0", 0),
                ),
            ),
            FabricNodePlacement(
                node_id="host-b",
                pool_role="declared",
                gpus=(
                    GpuFabricPlacement(2, "g2", "host-b", "p0", "host-b:nic-0"),
                ),
                nics=(
                    NicFabricPlacement("host-b:nic-0", "host-b", "f0", 2),
                ),
            ),
        ],
        goal_rank_mapping="unique-nic",
    )
    prof_het = CoarseDeviceProfile.from_manifests(p_het, f_het)
    assert prof_het.gpus_per_node is None
    assert prof_het.rnics_per_node == 1
    assert prof_het.manifest_hostname(2) == "host-b"
    assert prof_het.manifest_nic_id(1) == "host-a:nic-0"
    rt_het = CoarseDeviceRuntime(prof_het)
    rt_het.execute(
        ExecutionGraph(
            "het-intra",
            0,
            0,
            (
                ExecutionOperation(
                    "ring-01",
                    0,
                    "nccl",
                    CollectiveWork("all-reduce", (0, 1), 64, "ring"),
                ),
            ),
        )
    )
    assert rt_het.last_report is not None
    assert rt_het.last_report.wqes == ()
    assert any(
        v.resource.kind is ResourceKind.NVLINK for v in rt_het.last_report.visits
    )


def test_manifest_validation_rejects_incomplete_or_mismatched_inputs() -> None:
    pm = declared_manifest(tp=4, dp=1, nodes=1, gpus_per_node=4)
    fm = declared_shared_nic_fabric(pm, gpus_per_nic=1)

    with pytest.raises(ValueError, match="requires both"):
        CoarseDeviceProfile(placement_manifest=pm)
    with pytest.raises(ValueError, match="gpus_per_node disagrees"):
        CoarseDeviceProfile.from_manifests(pm, fm, gpus_per_node=8)

    rt = CoarseDeviceRuntime(CoarseDeviceProfile.from_manifests(pm, fm))
    bk = RequestBookkeeper()
    with pytest.raises(ValueError, match="absent from the configured"):
        rt.execute(
            ExecutionGraph(
                "unmapped",
                0,
                0,
                (
                    ExecutionOperation(
                        "c",
                        0,
                        "c",
                        ControlWork("m", (7,), 64),
                    ),
                ),
            ),
            bookkeeping=bk,
        )
    assert rt.last_report is None
    assert bk.snapshot().entries == ()


@pytest.mark.parametrize("payload_bytes", [0, 1, 3, 4, 7, 9, 15])
def test_ring_remainder_chunking_conserves_bytes_and_matches_goal_and_plan(
    payload_bytes: int,
) -> None:
    pm = PlacementManifest(
        ranks=[RankPlacement(i, f"node-{i}", 0) for i in range(4)]
    )
    fm = FabricTopologyManifest(
        nodes=[
            FabricNodePlacement(
                node_id=f"node-{i}",
                pool_role="declared",
                gpus=(
                    GpuFabricPlacement(i, f"g{i}", f"node-{i}", "p0", f"n{i}"),
                ),
                nics=(NicFabricPlacement(f"n{i}", f"node-{i}", "f0", i),),
            )
            for i in range(4)
        ],
        goal_rank_mapping="unique-nic",
    )
    prof = CoarseDeviceProfile.from_manifests(
        pm,
        fm,
        rnic_rate_bps=8_000_000_000,
        allow_ring_remainder_chunking=True,
    )
    graph = ExecutionGraph(
        f"rem-{payload_bytes}",
        0,
        0,
        (
            ExecutionOperation(
                "ring",
                0,
                "nccl",
                CollectiveWork("all-reduce", (0, 1, 2, 3), payload_bytes, "ring"),
            ),
        ),
    )
    for rnd in range(6):
        assert (
            sum(ring_shard_bytes(payload_bytes, 4, idx, rnd) for idx in range(4))
            == payload_bytes
        )

    rt = CoarseDeviceRuntime(prof)
    res = rt.execute(graph, bookkeeping=RequestBookkeeper())
    assert rt.last_report is not None
    assert sum(w.payload_bytes for w in rt.last_report.wqes) == 6 * payload_bytes
    comp = [
        e
        for e in res.events
        if e.operation_id == "ring"
        and e.phase is EventPhase.COMPLETED
        and e.subject_object_id is None
    ]
    assert len(comp) == 1 and comp[0].completed_bytes == payload_bytes

    proj = project_execution_graph_goal(
        graph, num_goal_ranks=4, allow_ring_remainder_chunking=True
    )
    goal_msgs = [
        (m.source_rank, m.destination_rank, m.tag, m.payload_bytes)
        for art in proj.artifacts
        for m in art.trace.messages
    ]
    planned = plan_execution_graph_collectives(
        graph, allow_ring_remainder_chunking=True
    )
    rt_plan = CoarseDeviceRuntime(prof)
    rt_plan.execute(planned)
    assert rt_plan.last_report is not None
    wqe_tuples = [
        (w.source_rank, w.destination_rank, w.goal_tag, w.payload_bytes)
        for w in rt.last_report.wqes
    ]
    plan_tuples = [
        (w.source_rank, w.destination_rank, w.goal_tag, w.payload_bytes)
        for w in rt_plan.last_report.wqes
    ]
    assert goal_msgs == wqe_tuples == plan_tuples


def test_wide_goal_tag_allocator_prevents_collisions_and_checks_uint32_bound() -> None:
    pm = declared_manifest(tp=8, dp=257, nodes=257, gpus_per_node=8)
    fm = declared_shared_nic_fabric(pm, gpus_per_nic=1)
    prof = CoarseDeviceProfile.from_manifests(
        pm,
        fm,
        allow_wide_goal_tags=True,
    )
    graph = ExecutionGraph(
        "wide-ctrl",
        0,
        0,
        (
            ExecutionOperation(
                "ring-a",
                0,
                "nccl",
                CollectiveWork("all-reduce", (0, 8, 16, 24), 1024, "ring"),
            ),
            ExecutionOperation(
                "ctrl-1300",
                0,
                "ctrl",
                ControlWork("c1", tuple(range(8, 1308)), 64),
                depends_on=("ring-a",),
            ),
            ExecutionOperation(
                "ctrl-1600",
                0,
                "ctrl",
                ControlWork("c2", tuple(range(8, 1608)), 64),
                depends_on=("ctrl-1300",),
            ),
        ),
    )
    rt = CoarseDeviceRuntime(prof)
    rt.execute(graph)
    assert rt.last_report is not None
    coll_tags = set(collective_goal_tags(graph, allow_wide_goal_tags=True)["ring-a"])
    c1_tags = [w.goal_tag for w in rt.last_report.wqes if w.operation_id == "ctrl-1300"]
    c2_tags = [w.goal_tag for w in rt.last_report.wqes if w.operation_id == "ctrl-1600"]
    assert len(c1_tags) == 1300 and len(c2_tags) == 1600
    assert len(set(c1_tags + c2_tags)) == 2900
    assert not (coll_tags & set(c1_tags + c2_tags))
    bases = control_goal_tag_bases(graph, allow_wide_goal_tags=True)
    assert bases[2] - bases[1] == 1300

    prof_ovf = replace(
        prof,
        goal_base_tag=MAX_GOAL_TAG - CONTROL_GOAL_TAG_OFFSET - 1,
    )
    rt_ovf = CoarseDeviceRuntime(prof_ovf)
    with pytest.raises(ValueError, match="32-bit unsigned tag limit"):
        rt_ovf.execute(
            ExecutionGraph(
                "ovf",
                0,
                0,
                (
                    ExecutionOperation(
                        "c",
                        0,
                        "c",
                        ControlWork("m", (8, 9, 10, 11), 64),
                    ),
                ),
            )
        )
    assert rt_ovf.last_report is None
