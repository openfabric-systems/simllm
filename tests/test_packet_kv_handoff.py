from __future__ import annotations

import json
from pathlib import Path

from simllm.backends.htsim_rnic import (
    FlowCompletion,
    RnicRunResult,
)
from simllm.core import (
    PACKET_KV_HANDOFF_AUTHORITY,
    DeclaredKvHandoffPolicy,
    VirtualClock,
)
from simllm.traffic import PacketKvHandoffPolicy
from simllm.traffic import kv_handoff as kv_handoff_module


def _policy(tmp_path: Path) -> PacketKvHandoffPolicy:
    txt2bin = tmp_path / "txt2bin"
    htsim = tmp_path / "htsim_rnic"
    txt2bin.touch()
    htsim.touch()
    return PacketKvHandoffPolicy(
        artifact_dir=tmp_path / "packet",
        linkspeed_bps=400_000_000_000,
        txt2bin=txt2bin,
        htsim_rnic=htsim,
    )


def _install_backend_standins(monkeypatch) -> None:
    def convert(goal_path, binary_path, *, tool):
        del goal_path, tool
        Path(binary_path).write_bytes(b"goal-binary")
        return Path(binary_path)

    def run(config, *, binary, timeout_s):
        del binary, timeout_s
        flows = [
            FlowCompletion(
                profile="rnic-nn",
                flow_id=index,
                source=index,
                destination=index + 8,
                tag=6_200,
                payload_bytes=49_152,
                start_time_ps=20_000_000,
                completion_time_ps=21_000_000 + index,
                fct_ps=1_000_000 + index,
            )
            for index in range(8)
        ]
        return RnicRunResult(
            flows=flows,
            manifest=["[RNIC manifest] physical_quiescence=verified"],
            quiescent=True,
            goal_completion_time_ps=21_001_000,
        )

    monkeypatch.setattr(kv_handoff_module, "to_binary", convert)
    from simllm.backends import htsim_rnic as htsim_rnic_module

    monkeypatch.setattr(htsim_rnic_module, "run_htsim_rnic", run)


def test_packet_policy_renders_exact_pairs_and_prices_last_arrival(
    tmp_path,
    monkeypatch,
):
    _install_backend_standins(monkeypatch)
    policy = _policy(tmp_path)
    clock = VirtualClock(start_ps=7)

    event = policy.apply(
        clock,
        request_id="request-packet",
        kv_bytes=393_216,
    )

    assert event.authority == PACKET_KV_HANDOFF_AUTHORITY
    assert event.pricing_arm == "packet"
    assert event.submitted_at_ps == 7
    assert event.eligible_at_ps == event.started_at_ps == 20_000_007
    assert event.finished_at_ps == event.completed_at_ps == 21_000_014
    assert event.submission_ps == 20_000_000
    assert event.service_ps == 1_000_007
    assert event.total_ps == 21_000_007
    assert clock.now_ps == event.completed_at_ps

    artifact = policy.artifacts[0]
    assert artifact.chunk_bytes == (49_152,) * 8
    assert sum(artifact.chunk_bytes) == 393_216
    assert [
        (message.source_rank, message.destination_rank)
        for message in artifact.messages
    ] == [(index, index + 8) for index in range(8)]
    assert artifact.last_required_arrival_ps == max(
        flow.completion_time_ps for flow in artifact.flows
    )
    goal = artifact.goal_path.read_text()
    assert goal.count("calc 20000") == 8
    assert goal.count("send 49152b") == 8
    manifest = json.loads(artifact.manifest_path.read_text())
    assert manifest["aggregate_kv_bytes"] == 393_216
    assert manifest["packet_service_ps"] == 1_000_007


def test_constant_and_off_arms_create_no_packet_artifacts(tmp_path):
    clock = VirtualClock()
    DeclaredKvHandoffPolicy(100).apply(
        clock,
        request_id="constant",
        kv_bytes=8,
    )
    DeclaredKvHandoffPolicy.off().apply(
        clock,
        request_id="off",
        kv_bytes=8,
    )

    assert list(tmp_path.iterdir()) == []


def test_packet_policy_partitions_nondivisible_bytes_exactly(tmp_path):
    policy = _policy(tmp_path)

    assert policy._chunks(11) == (2, 2, 2, 1, 1, 1, 1, 1)


def test_target_topology_packet_policy_derives_ranks_paths_and_clos_topo(
    tmp_path,
    monkeypatch,
):
    import pytest

    from simllm.placement import disaggregated_manifests

    txt2bin = tmp_path / "txt2bin"
    htsim = tmp_path / "htsim_rnic"
    txt2bin.touch()
    htsim.touch()
    deployment = disaggregated_manifests(
        prefill_nodes=16, decode_nodes=40, render_physical_topology=True
    )

    with pytest.raises(ValueError, match="expected 'prefill'"):
        PacketKvHandoffPolicy(
            artifact_dir=tmp_path / "bad-role",
            linkspeed_bps=400_000_000_000,
            txt2bin=txt2bin,
            htsim_rnic=htsim,
            profile="rnic-cn",
            deployment=deployment,
            prefill_node_id="decode-node-0",
            decode_node_id="decode-node-1",
        )

    with pytest.raises(ValueError, match="Ring-CAM requirement"):
        PacketKvHandoffPolicy(
            artifact_dir=tmp_path / "small-ring",
            linkspeed_bps=400_000_000_000,
            txt2bin=txt2bin,
            htsim_rnic=htsim,
            profile="rnic-cn",
            deployment=deployment,
            prefill_node_id="prefill-node-15",
            decode_node_id="decode-node-39",
            ring_wire_capacity_bytes=1 << 20,
        )

    captured_cfg = {}

    def convert(goal_path, binary_path, *, tool):
        del goal_path, tool
        Path(binary_path).write_bytes(b"goal-binary-448")
        return Path(binary_path)

    def run(config, *, binary, timeout_s):
        del binary, timeout_s
        captured_cfg["config"] = config
        flows = [
            FlowCompletion(
                profile="rnic-cn",
                flow_id=index,
                source=120 + index,
                destination=440 + index,
                tag=6_200,
                payload_bytes=49_152,
                start_time_ps=20_000_000,
                completion_time_ps=82_000_000 + index,
                fct_ps=62_000_000 + index,
            )
            for index in range(8)
        ]
        return RnicRunResult(
            flows=flows,
            manifest=[
                "[RNIC manifest] schema=rnic-atlahs-model-v1 profile=rnic-cn",
                (
                    "[RNIC manifest] resolved_rank_mapping=gpu-rank "
                    "ranks=448 cpus=1 nics=1 physical_nodes=448 "
                    "endpoint_link_bps=200000000000"
                ),
                (
                    f"[RNIC manifest] topology={config.topology} "
                    "clos_tiers=2 switch=ns-tm3 latency_source=topology-file"
                ),
                "[RNIC manifest] physical_quiescence=verified",
            ],
            quiescent=True,
            goal_completion_time_ps=82_001_000,
        )

    monkeypatch.setattr(kv_handoff_module, "to_binary", convert)
    from simllm.backends import htsim_rnic as htsim_rnic_module

    monkeypatch.setattr(htsim_rnic_module, "run_htsim_rnic", run)

    policy = PacketKvHandoffPolicy(
        artifact_dir=tmp_path / "target-packet",
        linkspeed_bps=200_000_000_000,
        txt2bin=txt2bin,
        htsim_rnic=htsim,
        profile="rnic-cn",
        deployment=deployment,
        prefill_node_id="prefill-node-15",
        decode_node_id="decode-node-39",
    )
    assert policy.prefill_ranks == tuple(range(120, 128))
    assert policy.decode_ranks == tuple(range(440, 448))

    clock = VirtualClock(start_ps=100)
    event = policy.apply(clock, request_id="target-boundary", kv_bytes=393_216)
    assert event.started_at_ps == 20_000_100
    assert event.completed_at_ps == 82_000_107

    cfg = captured_cfg["config"]
    assert cfg.profile == "rnic-cn"
    assert cfg.topology is not None and cfg.topology.is_file()
    assert cfg.extra_flags == {
        "-nodes": "448",
        "-goal_rank_mapping": "gpu-rank",
        "-rnic_cn_prbs_seed": "1",
        "-rnic_cn_ring_capacity_bytes": "2097152",
    }

    artifact = policy.artifacts[0]
    assert len(artifact.resolved_paths) == 8
    assert all(len(p.link_ids) == 4 for p in artifact.resolved_paths)
    assert all(p.propagation_delay_ps == 4_000_000 for p in artifact.resolved_paths)
    assert artifact.resolved_paths[0].source_switch_id == "leaf-015"
    assert artifact.resolved_paths[0].destination_switch_id == "leaf-055"
    manifest = json.loads(artifact.manifest_path.read_text())
    assert manifest["target_topology"]["rank_count"] == 448
    assert manifest["artifacts"]["topology"] == "target-clos.topo"


def test_target_topology_packet_policy_forwards_and_verifies_ring_window_ps(
    tmp_path,
    monkeypatch,
):
    import pytest

    from simllm.placement import disaggregated_manifests

    txt2bin = tmp_path / "txt2bin"
    htsim = tmp_path / "htsim_rnic"
    txt2bin.touch()
    htsim.touch()
    deployment = disaggregated_manifests(
        prefill_nodes=16, decode_nodes=40, render_physical_topology=True
    )

    with pytest.raises(ValueError, match="ring_window_ps requires"):
        PacketKvHandoffPolicy(
            artifact_dir=tmp_path / "bounded-ring-window",
            linkspeed_bps=400_000_000_000,
            txt2bin=txt2bin,
            htsim_rnic=htsim,
            ring_window_ps=2_000_000,
        )

    with pytest.raises(ValueError, match="valid only for profile='rnic-cn'"):
        PacketKvHandoffPolicy(
            artifact_dir=tmp_path / "nn-ring-window",
            linkspeed_bps=400_000_000_000,
            txt2bin=txt2bin,
            htsim_rnic=htsim,
            profile="rnic-nn",
            deployment=deployment,
            prefill_node_id="prefill-node-7",
            decode_node_id="decode-node-19",
            ring_window_ps=2_000_000,
        )

    captured_cfg = {}

    def convert(goal_path, binary_path, *, tool):
        del goal_path, tool
        Path(binary_path).write_bytes(b"goal-binary-448")
        return Path(binary_path)

    def run(config, *, binary, timeout_s):
        del binary, timeout_s
        captured_cfg["config"] = config
        flows = [
            FlowCompletion(
                profile="rnic-cn",
                flow_id=index,
                source=56 + index,
                destination=280 + index,
                tag=6_200,
                payload_bytes=135_168,
                start_time_ps=20_000_000,
                completion_time_ps=30_000_000 + index,
                fct_ps=10_000_000 + index,
            )
            for index in range(8)
        ]
        return RnicRunResult(
            flows=flows,
            manifest=[
                "[RNIC manifest] schema=rnic-atlahs-model-v1 profile=rnic-cn",
                (
                    "[RNIC manifest] resolved_rank_mapping=gpu-rank "
                    "ranks=448 cpus=1 nics=1 physical_nodes=448 "
                    "endpoint_link_bps=400000000000"
                ),
                (
                    f"[RNIC manifest] topology={config.topology} "
                    "clos_tiers=2 switch=ns-tm3 latency_source=topology-file"
                ),
                "[RNIC manifest] ring_window_ps=2000000 ring_tick_ps=16000",
                "[RNIC manifest] physical_quiescence=verified",
            ],
            quiescent=True,
            goal_completion_time_ps=30_001_000,
        )

    monkeypatch.setattr(kv_handoff_module, "to_binary", convert)
    from simllm.backends import htsim_rnic as htsim_rnic_module

    monkeypatch.setattr(htsim_rnic_module, "run_htsim_rnic", run)

    policy = PacketKvHandoffPolicy(
        artifact_dir=tmp_path / "tail-free-mid",
        linkspeed_bps=400_000_000_000,
        txt2bin=txt2bin,
        htsim_rnic=htsim,
        profile="rnic-cn",
        deployment=deployment,
        prefill_node_id="prefill-node-7",
        decode_node_id="decode-node-19",
        ring_wire_capacity_bytes=4_194_304,
        ring_window_ps=2_000_000,
    )
    assert policy.prefill_ranks == tuple(range(56, 64))
    assert policy.decode_ranks == tuple(range(280, 288))
    clock = VirtualClock()
    event = policy.apply(clock, request_id="mid-22", kv_bytes=1_081_344)
    assert event.completed_at_ps == 30_000_007
    assert captured_cfg["config"].extra_flags["-rnic_cn_ring_window_ps"] == "2000000"
    manifest = json.loads(policy.artifacts[0].manifest_path.read_text())
    assert manifest["target_topology"]["ring_window_ps"] == 2_000_000


def test_traffic_package_imports_cleanly_before_backends() -> None:
    import subprocess
    import sys

    completed = subprocess.run(
        [sys.executable, "-c", "import simllm.traffic"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr

