"""Unit tests for PLACE-9 captured NCCL shapes and PLACE-10 unique-NIC seams."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest

import simllm.backends.step_sink as step_sink_module
from simllm.backends import (
     UNIQUE_NIC_SEAMS,
    FlowCompletion,
    GeneralClosProjection,
    HtsimStepSink,
    HtsimStepSinkConfig,
    RnicRunResult,
    SerialStepLowerer,
    SerialStepLowererConfig,
    project_physical_clos,
)
from simllm.backends.htsim_nvlink import (
    NvlinkCandidateProfile,
    NvlinkSwitchConfig,
    NvlinkSwitchMode,
    load_nvlink_candidate_profile,
)
from simllm.backends.peer_step import PeerPacketConfig
from simllm.compute import GPU_ENVELOPES, ModelDims, RooflineProvider
from simllm.core import RequestPhase, ScheduledRequest, StepRecord
from simllm.placement import (
    CAPTURED_NIC_SELECTIONS,
    CAPTURED_RDMA_NIC_SELECTIONS,
    FabricTopologyManifest,
    NcclTopologyDump,
    RankMapper,
    captured_fabric_node,
    captured_physical_fabric,
    captured_switched_node,
    declared_manifest,
    declared_shared_nic_fabric,
    nccl_topology,
)

ROOT = Path(__file__).resolve().parents[1]
PERLMUTTER_XML = (
    ROOT
    / "tests"
    / "fixtures"
    / "nccl_topology"
    / "perlmutter_a100_nid001056"
    / "nccl_topo.xml"
)
VASTAI_H200_XML = (
    ROOT
    / "tests"
    / "fixtures"
    / "nccl_topology"
    / "vastai_hgx_h200_8x"
    / "nccl_topo.xml"
)
SCHEMA_BUILDERS = (
    "FabricLink",
    "FabricNodePlacement",
    "FabricSwitchPlacement",
    "FabricSwitchPort",
    "FabricTopologyManifest",
    "GpuFabricPlacement",
    "NicFabricPlacement",
    "PeerFabric",
    "PeerPortPlacement",
    "PeerRoute",
)


def _perlmutter_text() -> str:
    return PERLMUTTER_XML.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def _vastai_text() -> str:
    return VASTAI_H200_XML.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def _mutate_xml(source_xml: str, mutator) -> NcclTopologyDump:
    root = ElementTree.fromstring(source_xml)
    mutator(root)
    return NcclTopologyDump.parse(ElementTree.tostring(root, encoding="unicode"))


def _add_second_nic_numa3(root: ElementTree.Element) -> None:
    cpu = root.find("cpu[@numaid='3']")
    assert cpu is not None
    extra = copy.deepcopy(cpu.find("pci[@busid='0000:01:00.0']"))
    assert extra is not None
    extra.set("busid", "0000:02:00.0")
    net = extra.find("nic/net")
    assert net is not None
    net.set("name", "cxi4")
    net.set("dev", "4")
    cpu.append(extra)


def _remove_nic_numa3(root: ElementTree.Element) -> None:
    cpu = root.find("cpu[@numaid='3']")
    assert cpu is not None
    nic_pci = cpu.find("pci[@busid='0000:01:00.0']")
    assert nic_pci is not None
    cpu.remove(nic_pci)


def _share_nic_numa3(root: ElementTree.Element) -> None:
    cpu2 = root.find("cpu[@numaid='2']")
    cpu3 = root.find("cpu[@numaid='3']")
    assert cpu2 is not None and cpu3 is not None
    moved = cpu2.find("pci[@busid='0000:41:00.0']")
    assert moved is not None
    cpu2.remove(moved)
    cpu3.append(moved)


def _ring_only_nvlinks(count: int):
    bus_by_dev = {
        0: "0000:03:00.0",
        1: "0000:41:00.0",
        2: "0000:82:00.0",
        3: "0000:c1:00.0",
    }
    diagonals = {
        (bus_by_dev[0], bus_by_dev[2]),
        (bus_by_dev[2], bus_by_dev[0]),
        (bus_by_dev[1], bus_by_dev[3]),
        (bus_by_dev[3], bus_by_dev[1]),
    }

    def change(root: ElementTree.Element) -> None:
        for gpu in root.findall("cpu/pci/gpu"):
            parent_pci = next(
                p for p in root.findall("cpu/pci") if p.find("gpu") is gpu
            )
            src_bus = parent_pci.attrib["busid"]
            for row in list(gpu.findall("nvlink")):
                if (src_bus, row.attrib["target"]) in diagonals:
                    gpu.remove(row)
                else:
                    row.set("count", str(count))

    return change


def _add_switched_board_gdr_nics(*, per_switch: bool):
    def change(root: ElementTree.Element) -> None:
        if per_switch:
            idx = 0
            for cpu in root.findall("cpu"):
                for switch in cpu.findall("pci[@class='0x060400']"):
                    bus_prefix = switch.attrib["busid"][:7]
                    nic_pci = ElementTree.SubElement(
                        switch,
                        "pci",
                        {
                            "busid": f"{bus_prefix}:01.0",
                            "class": "0x020700",
                            "vendor": "0x15b3",
                            "device": "0x1021",
                            "link_speed": "32.0 GT/s PCIe",
                            "link_width": "16",
                        },
                    )
                    nic_el = ElementTree.SubElement(nic_pci, "nic")
                    ElementTree.SubElement(
                        nic_el,
                        "net",
                        {
                            "name": f"mlx5_{idx}",
                            "dev": str(idx + 1),
                            "speed": "400000",
                            "port": "1",
                            "guid": f"0x100{idx}",
                            "maxconn": "131072",
                            "gdr": "1",
                        },
                    )
                    idx += 1
        else:
            for idx, cpu in enumerate(root.findall("cpu")):
                nic_pci = ElementTree.SubElement(
                    cpu,
                    "pci",
                    {
                        "busid": f"0000:e{idx}:00.0",
                        "class": "0x020700",
                        "vendor": "0x15b3",
                        "device": "0x1021",
                        "link_speed": "32.0 GT/s PCIe",
                        "link_width": "16",
                    },
                )
                nic_el = ElementTree.SubElement(nic_pci, "nic")
                ElementTree.SubElement(
                    nic_el,
                    "net",
                    {
                        "name": f"mlx5_{idx}",
                        "dev": str(idx + 1),
                        "speed": "400000",
                        "port": "1",
                        "guid": f"0x200{idx}",
                        "maxconn": "131072",
                        "gdr": "1",
                    },
                )

    return change


def _nvlink_profile(rate_bytes_per_s: int = 25_000_000_000) -> NvlinkCandidateProfile:
    base = load_nvlink_candidate_profile(
        ROOT / "examples" / "a100_nvlink_packet_v1" / "candidate-profile-pre-traf70.json"
    )
    return replace(
        base,
        tx=replace(
            base.tx,
            links_per_peer=1,
            per_link_rate_bytes_per_second=rate_bytes_per_s,
            endpoint_egress_rate_bytes_per_second=12 * rate_bytes_per_s,
            credits_per_destination=256,
        ),
        rx=replace(
            base.rx,
            ingress_rate_bytes_per_second=12 * rate_bytes_per_s,
            buffer_capacity_bytes=65536,
            credit_return_latency_ps=0,
        ),
        switch=NvlinkSwitchConfig(mode=NvlinkSwitchMode.PASS_THROUGH),
    )


def _moe_dims(world: int = 16, *, layers: int = 2) -> ModelDims:
    return ModelDims(
        num_layers=layers,
        hidden_size=1024,
        intermediate_size=512,
        num_heads=16,
        num_kv_heads=8,
        head_size=64,
        vocab_size=49152,
        dtype_bytes=2,
        num_experts=32,
        top_k=8,
        moe_intermediate_size=512,
        local_num_experts=32 // world,
    )


def _decode_8() -> StepRecord:
    return StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[
            ScheduledRequest(
                f"d{idx}",
                RequestPhase.DECODE,
                num_new_tokens=1,
                context_length=2048,
            )
            for idx in range(8)
        ],
    )


@pytest.fixture
def no_schema_objects(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("schema object constructed before refusal")

    for name in SCHEMA_BUILDERS:
        monkeypatch.setattr(nccl_topology, name, refuse)


def test_place9_s1_captured_nic_selections():
    assert CAPTURED_NIC_SELECTIONS == ("strict-numa", "numa-or-nearest", "explicit")
    ranks = {0: 0, 1: 1, 2: 2, 3: 3}

    multi = _mutate_xml(_perlmutter_text(), _add_second_nic_numa3)
    node_multi, _ = captured_fabric_node(
        multi,
        node_id="nid001056",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks,
        nvlink_propagation_delay_ps=1000,
        nic_selection="numa-or-nearest",
    )
    assert len(node_multi.nics) == 4
    assert node_multi.gpus[0].nic_id == "nid001056:cxi3"

    node_exp, _ = captured_fabric_node(
        multi,
        node_id="nid001056",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks,
        nvlink_propagation_delay_ps=1000,
        nic_selection="explicit",
        nic_by_gpu_dev={0: "cxi4", 1: "cxi2", 2: "cxi1", 3: "cxi0"},
    )
    assert node_exp.gpus[0].nic_id == "nid001056:cxi4"

    zero = _mutate_xml(_perlmutter_text(), _remove_nic_numa3)
    node_zero, _ = captured_fabric_node(
        zero,
        node_id="nid001056",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks,
        nvlink_propagation_delay_ps=1000,
        nic_selection="numa-or-nearest",
    )
    assert len(node_zero.nics) == 3
    assert node_zero.gpus[0].nic_id == "nid001056:cxi2"
    cxi2 = next(nic for nic in node_zero.nics if nic.nic_id == "nid001056:cxi2")
    assert cxi2.affine_gpu_rank == 0

    shared = _mutate_xml(_perlmutter_text(), _share_nic_numa3)
    node_shared, mesh_shared = captured_fabric_node(
        shared,
        node_id="nid001056",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks,
        nvlink_propagation_delay_ps=1000,
        nic_selection="numa-or-nearest",
    )
    assert len(node_shared.nics) == 3
    placement = declared_manifest(tp=4, gpus_per_node=4, hostname_pattern="nid001056")
    fabric = FabricTopologyManifest(
        nodes=[node_shared],
        goal_rank_mapping="unique-nic",
        source="extracted",
        peer_fabrics=(mesh_shared,),
    )
    mapper = RankMapper(placement, mode="unique-nic", fabric=fabric)
    assert [mapper.goal_rank(dev) for dev in range(4)] == [2, 2, 1, 0]


def test_place9_s2_partial_mesh_and_lane_domains():
    ranks = {0: 0, 1: 1, 2: 2, 3: 3}
    partial_nv2 = _mutate_xml(_perlmutter_text(), _ring_only_nvlinks(2))
    _, mesh_default = captured_fabric_node(
        partial_nv2,
        node_id="nid001056",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks,
        nvlink_propagation_delay_ps=1000,
        allow_partial_mesh=True,
    )
    assert mesh_default.domain_id == "nid001056:nv4"
    assert (len(mesh_default.ports), len(mesh_default.links), len(mesh_default.routes)) == (
        16,
        8,
        8,
    )

    _, mesh_derived = captured_fabric_node(
        partial_nv2,
        node_id="nid001056",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks,
        nvlink_propagation_delay_ps=1000,
        allow_partial_mesh=True,
        derive_peer_domain_from_lanes=True,
    )
    assert mesh_derived.domain_id == "nid001056:nv2"

    def set_all_6(root: ElementTree.Element) -> None:
        for row in root.findall("cpu/pci/gpu/nvlink"):
            row.set("count", "6")

    nv6 = _mutate_xml(_perlmutter_text(), set_all_6)
    _, mesh_nv6 = captured_fabric_node(
        nv6,
        node_id="nid001056",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks,
        nvlink_propagation_delay_ps=1000,
        derive_peer_domain_from_lanes=True,
    )
    assert mesh_nv6.domain_id == "nid001056:nv6"
    assert (len(mesh_nv6.ports), len(mesh_nv6.links), len(mesh_nv6.routes)) == (72, 36, 12)

    def set_hetero(root: ElementTree.Element) -> None:
        pair = {("0000:03:00.0", "0000:41:00.0"), ("0000:41:00.0", "0000:03:00.0")}
        for pci in root.findall("cpu/pci"):
            gpu = pci.find("gpu")
            if gpu is None:
                continue
            src = pci.attrib["busid"]
            for row in gpu.findall("nvlink"):
                if (src, row.attrib["target"]) in pair:
                    row.set("count", "2")

    hetero = _mutate_xml(_perlmutter_text(), set_hetero)
    _, mesh_hetero = captured_fabric_node(
        hetero,
        node_id="nid001056",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks,
        nvlink_propagation_delay_ps=1000,
        derive_peer_domain_from_lanes=True,
    )
    assert mesh_hetero.domain_id == "nid001056:nv2-4"


def test_place9_s3_switched_board_gdr_rdma_nics():
    assert CAPTURED_RDMA_NIC_SELECTIONS == ("refuse", "pci-switch-or-numa", "explicit")
    ranks = {idx: idx for idx in range(8)}

    per_sw = _mutate_xml(_vastai_text(), _add_switched_board_gdr_nics(per_switch=True))
    with pytest.raises(ValueError, match="GPU Direct RDMA"):
        captured_switched_node(
            per_sw,
            generation="h100",
            node_id="h200-0",
            pool_role="serving",
            global_rank_by_gpu_dev=ranks,
            propagation_delay_ps=1000,
            switch_input_buffer_bytes=65536,
        )

    node_sw, mesh_sw = captured_switched_node(
        per_sw,
        generation="h100",
        node_id="h200-0",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks,
        propagation_delay_ps=1000,
        switch_input_buffer_bytes=65536,
        rdma_nic_selection="pci-switch-or-numa",
    )
    assert len(node_sw.nics) == 8
    assert node_sw.gpus[0].nic_id == "h200-0:mlx5_0"
    assert node_sw.gpus[7].nic_id == "h200-0:mlx5_7"

    shared_numa = _mutate_xml(
        _vastai_text(), _add_switched_board_gdr_nics(per_switch=False)
    )
    node_numa, _ = captured_switched_node(
        shared_numa,
        generation="h100",
        node_id="h200-0",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks,
        propagation_delay_ps=1000,
        switch_input_buffer_bytes=65536,
        rdma_nic_selection="pci-switch-or-numa",
    )
    assert len(node_numa.nics) == 2
    placement = declared_manifest(tp=8, gpus_per_node=8, hostname_pattern="h200-0")
    fabric = FabricTopologyManifest(
        nodes=[node_numa],
        goal_rank_mapping="unique-nic",
        source="extracted",
        peer_fabrics=(mesh_sw,),
    )
    mapper = RankMapper(placement, mode="unique-nic", fabric=fabric)
    assert mapper.num_goal_ranks() == 2


def test_place9_s4_and_place10_physical_clos_projection():
    dump = NcclTopologyDump.parse(_perlmutter_text())
    n0, m0 = captured_fabric_node(
        dump,
        node_id="nid001056",
        pool_role="serving",
        global_rank_by_gpu_dev={0: 0, 1: 1, 2: 2, 3: 3},
        nvlink_propagation_delay_ps=1000,
    )
    n1, m1 = captured_fabric_node(
        dump,
        node_id="nid001057",
        pool_role="serving",
        global_rank_by_gpu_dev={0: 4, 1: 5, 2: 6, 3: 7},
        nvlink_propagation_delay_ps=1000,
    )
    fab1 = captured_physical_fabric([(n0, m0, dump)])
    proj1 = project_physical_clos(fab1)
    assert isinstance(proj1, GeneralClosProjection)
    assert proj1.endpoint_count == 4
    assert proj1.endpoint_rate_bps == 200_000_000_000

    fab2 = captured_physical_fabric([(n0, m0, dump), (n1, m1, dump)])
    proj2 = project_physical_clos(fab2)
    assert proj2.endpoint_count == 8
    assert len(fab2.links) == 16
    assert len(fab2.path_between_ranks(0, 4)) == 4
    assert "Nodes 8\n" in proj2.topology_text
    assert "Downlink_speed_Gbps 200\n" in proj2.topology_text

    placement16 = declared_manifest(tp=1, dp=16)
    for g, expected_nodes in ((1, 16), (2, 8), (4, 4)):
        shared_fab = declared_shared_nic_fabric(
            placement16,
            gpus_per_nic=g,
            render_physical_topology=True,
            link_rate_bps=400_000_000_000,
        )
        proj = project_physical_clos(shared_fab)
        assert proj.endpoint_count == expected_nodes
        assert proj.goal_rank_mapping == "unique-nic"
        assert proj.endpoint_by_goal_rank == tuple(range(expected_nodes))


def test_place9_e7_and_b4_partial_mesh_peer_packet_ring_and_refusal(tmp_path):
    dump_full = NcclTopologyDump.parse(_perlmutter_text())
    dump_ring4 = _mutate_xml(_perlmutter_text(), _ring_only_nvlinks(4))
    dump_ring2 = _mutate_xml(_perlmutter_text(), _ring_only_nvlinks(2))
    placement = declared_manifest(tp=4, gpus_per_node=4, hostname_pattern="nid001056")
    dims = ModelDims(
        num_layers=1,
        hidden_size=512,
        intermediate_size=512,
        num_heads=8,
        num_kv_heads=4,
        head_size=64,
        vocab_size=49152,
        dtype_bytes=2,
    )
    rec = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[
            ScheduledRequest("req-0", RequestPhase.PREFILL, 256, context_length=256)
        ],
        num_sampled=1,
    )

    def run_ring(label: str, dump_obj: NcclTopologyDump, tp_order: tuple[int, ...], partial: bool):
        node, mesh = captured_fabric_node(
            dump_obj,
            node_id="nid001056",
            pool_role="serving",
            global_rank_by_gpu_dev={0: 0, 1: 1, 2: 2, 3: 3},
            nvlink_propagation_delay_ps=1000,
            allow_partial_mesh=partial,
        )
        fabric = FabricTopologyManifest(
            nodes=[node],
            peer_fabrics=(mesh,),
            source="extracted",
        )
        sink = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=tp_order,
                dims=dims,
                workdir=tmp_path / label,
                placement_manifest=placement,
                peer_packet=PeerPacketConfig(
                    fabric,
                    ((mesh.domain_id, _nvlink_profile(25_000_000_000)),),
                ),
            )
        )
        res = sink(rec)
        assert res is not None
        return res.step_latency_ps, sink.locality_outcomes[0].nvlink_service_ps, mesh

    lat_full, _nv_full, _ = run_ring("full", dump_full, (0, 1, 2, 3), False)
    lat_ring4, nv_ring4, mesh_ring4 = run_ring("ring4", dump_ring4, (0, 1, 2, 3), True)
    _lat_ring2, nv_ring2, _ = run_ring("ring2", dump_ring2, (0, 1, 2, 3), True)

    assert (len(mesh_ring4.ports), len(mesh_ring4.links), len(mesh_ring4.routes)) == (
        32,
        16,
        8,
    )
    assert lat_ring4 == lat_full
    assert nv_ring2 > nv_ring4

    with pytest.raises(ValueError, match="route"):
        run_ring("bad-diag", dump_ring4, (0, 2, 1, 3), True)


def test_place10_s5_and_r11_gpu_rank_enforced_join_and_uniform_tokens(
    tmp_path, monkeypatch
):
    assert UNIQUE_NIC_SEAMS == (
        "peer_packet",
        "flow_session",
        "dependency_cross_check",
        "topology",
    )

    lowerer = SerialStepLowerer(
        SerialStepLowererConfig(
            dims=_moe_dims(16),
            tp_ranks=(0,),
            ep_ranks=tuple(range(16)),
            uniform_tokens_per_rank=8,
        )
    )
    graph = lowerer.lower(_decode_8())
    collectives = [op for op in graph.operations if hasattr(op.work, "pair_payload_bytes")]
    assert len(collectives) == 4
    assert all(len(op.work.pair_payload_bytes) == 238 for op in collectives)
    assert all(
        sum(size for _, _, size in op.work.pair_payload_bytes) == 1_966_080
        for op in collectives
    )

    def fake_typed_run(config):
        # Parse rendered messages from .goal next to .bin
        goal_text = config.goal_bin.with_suffix(".goal").read_text(encoding="utf-8")
        flows = []
        current_src = 0
        for line in goal_text.splitlines():
            if line.startswith("rank "):
                current_src = int(line.split()[1])
            elif ": send " in line:
                parts = line.split(": ", 1)[1].split()
                size = int(parts[1].rstrip("b"))
                dst = int(parts[3])
                tag = int(parts[5])
                flows.append(
                    FlowCompletion(
                        profile=config.profile,
                        flow_id=len(flows) + 1,
                        source=current_src,
                        destination=dst,
                        tag=tag,
                        payload_bytes=size,
                        start_time_ps=0,
                        completion_time_ps=2_000_000 + size * 20,
                        fct_ps=2_000_000 + size * 20,
                    )
                )
        return RnicRunResult(
            flows,
            [],
            True,
            max((f.completion_time_ps for f in flows), default=0),
        )

    monkeypatch.setattr(step_sink_module, "to_binary", lambda path: path.with_suffix(".bin"))
    monkeypatch.setattr(step_sink_module, "run_htsim_rnic", fake_typed_run)

    placement8 = declared_manifest(tp=4, dp=2, nodes=2, gpus_per_node=4)
    dense_dims = ModelDims(
        num_layers=1,
        hidden_size=512,
        intermediate_size=512,
        num_heads=8,
        num_kv_heads=4,
        head_size=64,
        vocab_size=49152,
        dtype_bytes=2,
    )
    rec = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[
            ScheduledRequest("req-0", RequestPhase.PREFILL, 16, context_length=16)
        ],
        num_sampled=1,
    )
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0, 4, 1, 5),
            dims=dense_dims,
            workdir=tmp_path / "s5-join",
            placement_manifest=placement8,
            enforce_fabric_completion_join=True,
            provider=RooflineProvider(efficiency=0.7),
            gpu=GPU_ENVELOPES["b100"],
        )
    )
    sink(rec)
    assert len(sink.fabric_join_outcomes) == 1
    join_out = sink.fabric_join_outcomes[0]
    assert join_out.goal_rank_mapping == "gpu-rank"
    assert join_out.tag_multiplier == 1
    assert len(join_out.segments) == 48

    # R11: unmatched double row fails closed when enforce_fabric_completion_join=True
    def fake_unmatched_run(_config):
        return RnicRunResult(
            [SimpleNamespace(start_time_ps=0, completion_time_ps=100, fct_ps=100)],
            [],
            True,
            100,
        )

    monkeypatch.setattr(step_sink_module, "run_htsim_rnic", fake_unmatched_run)
    bad_sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0, 4, 1, 5),
            dims=dense_dims,
            workdir=tmp_path / "r11-bad",
            placement_manifest=placement8,
            enforce_fabric_completion_join=True,
        )
    )
    with pytest.raises(ValueError, match="completion join"):
        bad_sink(rec)


def test_place9_and_place10_refusals(tmp_path, no_schema_objects):
    # Partial mesh refuses completely unlinked dump
    def drop_all_nvlinks(root: ElementTree.Element) -> None:
        for gpu in root.findall("cpu/pci/gpu"):
            for row in list(gpu.findall("nvlink")):
                gpu.remove(row)

    unlinked = _mutate_xml(_perlmutter_text(), drop_all_nvlinks)
    with pytest.raises(ValueError, match="zero peer NVLink"):
        captured_fabric_node(
            unlinked,
            node_id="nid001056",
            pool_role="serving",
            global_rank_by_gpu_dev={0: 0, 1: 1, 2: 2, 3: 3},
            nvlink_propagation_delay_ps=1000,
            allow_partial_mesh=True,
        )

    dump = NcclTopologyDump.parse(_perlmutter_text())
    with pytest.raises(ValueError, match="unknown PCI NIC"):
        captured_fabric_node(
            dump,
            node_id="nid001056",
            pool_role="serving",
            global_rank_by_gpu_dev={0: 0, 1: 1, 2: 2, 3: 3},
            nvlink_propagation_delay_ps=1000,
            nic_selection="explicit",
            nic_by_gpu_dev={0: "cxi99", 1: "cxi2", 2: "cxi1", 3: "cxi0"},
        )

    vast = NcclTopologyDump.parse(_vastai_text())
    with pytest.raises(ValueError, match="rdma_nic_selection"):
        captured_switched_node(
            vast,
            generation="h100",
            node_id="h200-0",
            pool_role="serving",
            global_rank_by_gpu_dev={i: i for i in range(8)},
            propagation_delay_ps=1000,
            switch_input_buffer_bytes=65536,
            rdma_nic_selection="bogus",
        )


def test_place10_sink_and_clos_refusals(tmp_path):
    placement = declared_manifest(tp=1, dp=16)
    fabric = declared_shared_nic_fabric(placement, gpus_per_nic=2)

    with pytest.raises(ValueError, match="physical rendering"):
        project_physical_clos(fabric)

    bad_dir = tmp_path / "no-create"
    with pytest.raises(ValueError, match="unknown unique_nic_seams"):
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0,),
            ep_ranks=tuple(range(16)),
            dims=_moe_dims(16),
            workdir=bad_dir,
            placement_manifest=placement,
            fabric_manifest=fabric,
            goal_rank_mapping="unique-nic",
            unique_nic_seams=("bogus",),
        )
    assert not bad_dir.exists()

    with pytest.raises(ValueError, match="uniform_tokens_per_rank"):
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0,),
            ep_ranks=tuple(range(16)),
            dims=_moe_dims(16),
            workdir=bad_dir,
            uniform_tokens_per_rank=0,
        )
    assert not bad_dir.exists()

    with pytest.raises(ValueError, match="captured_nodes"):
        captured_physical_fabric([])

    dump_200 = NcclTopologyDump.parse(_perlmutter_text())

    def set_400g(root: ElementTree.Element) -> None:
        for net in root.findall("cpu/pci/nic/net"):
            net.set("speed", "400000")

    dump_400 = _mutate_xml(_perlmutter_text(), set_400g)
    n0, m0 = captured_fabric_node(
        dump_200,
        node_id="n0",
        pool_role="serving",
        global_rank_by_gpu_dev={0: 0, 1: 1, 2: 2, 3: 3},
        nvlink_propagation_delay_ps=1000,
    )
    n1, m1 = captured_fabric_node(
        dump_400,
        node_id="n1",
        pool_role="serving",
        global_rank_by_gpu_dev={0: 4, 1: 5, 2: 6, 3: 7},
        nvlink_propagation_delay_ps=1000,
    )
    with pytest.raises(ValueError, match="mixed link rates"):
        captured_physical_fabric([(n0, m0, dump_200), (n1, m1, dump_400)])
