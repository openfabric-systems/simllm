"""Packet rendering and timing authority for a disaggregated KV handoff."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from simllm.core import (
    PACKET_KV_HANDOFF_AUTHORITY,
    KvHandoffEvent,
    ServingPoolRole,
    VirtualClock,
)
from simllm.goal import GoalMessage, GoalTrace, to_binary
from simllm.placement.disaggregated import DisaggregatedDeploymentManifests
from simllm.traffic.patterns import pairwise_all_to_allv

if TYPE_CHECKING:
    from simllm.backends.htsim_rnic import FlowCompletion
    from simllm.backends.rail_topology import DisaggregatedClosProjection

PACKET_KV_HANDOFF_SCHEMA = "simllm-packet-kv-handoff-artifact-v1"
DEFAULT_PACKET_KV_TAG = 6_200
_DEFAULT_PREFILL_RANKS = tuple(range(8))
_DEFAULT_DECODE_RANKS = tuple(range(8, 16))


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _nonnegative_int(name: str, value: object) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _rank_tuple(name: str, value: object) -> tuple[int, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{name} must be a tuple")
    if not value:
        raise ValueError(f"{name} must not be empty")
    for rank in value:
        if isinstance(rank, bool) or type(rank) is not int:
            raise TypeError(f"{name} must contain integers")
        if rank < 0:
            raise ValueError(f"{name} must contain nonnegative ranks")
    if len(value) != len(set(value)):
        raise ValueError(f"{name} must contain distinct ranks")
    return value


def _message_json(message: GoalMessage) -> dict[str, object]:
    return {
        "operation_id": message.operation_id,
        "source_rank": message.source_rank,
        "destination_rank": message.destination_rank,
        "payload_bytes": message.payload_bytes,
        "tag": message.tag,
        "send_label": message.send_label,
        "receive_label": message.receive_label,
        "request_payload_bytes": [list(row) for row in message.request_payload_bytes],
    }


def _derive_role_node_ranks(
    deployment: DisaggregatedDeploymentManifests,
    node_id: str,
    expected_role: ServingPoolRole,
) -> tuple[int, ...]:
    if type(node_id) is not str or not node_id.strip():
        raise ValueError("node_id must be a nonblank string")
    fabric_nodes = {node.node_id: node for node in deployment.fabric.nodes}
    fabric_node = fabric_nodes.get(node_id)
    if fabric_node is None:
        raise ValueError(f"unknown fabric node {node_id!r}")
    if fabric_node.pool_role != expected_role.value:
        raise ValueError(
            f"node {node_id!r} has role {fabric_node.pool_role!r}, "
            f"expected {expected_role.value!r}"
        )
    node_ranks = sorted(
        (rank for rank in deployment.placement.ranks if rank.hostname == node_id),
        key=lambda rank: rank.local_rank,
    )
    if not node_ranks:
        raise ValueError(f"placement contains no ranks for node {node_id!r}")
    if [rank.local_rank for rank in node_ranks] != list(range(len(node_ranks))):
        raise ValueError(f"node {node_id!r} must own dense ordered local ranks")
    global_ranks = tuple(rank.global_rank for rank in node_ranks)
    for rank in node_ranks:
        if rank.pool_role != expected_role.value:
            raise ValueError("placement rank role disagrees with fabric node role")
        tp_group = rank.groups.get("tp")
        if (
            tp_group is None
            or tuple(tp_group.global_ranks) != global_ranks
            or tp_group.rank_in_group != rank.local_rank
        ):
            raise ValueError("node ranks must form one ordered tensor-parallel group")
    return global_ranks


def _next_power_of_two_at_least(minimum: int) -> int:
    if minimum <= (1 << 20):
        return 1 << 20
    return 1 << (minimum - 1).bit_length()


@dataclass(frozen=True)
class PacketKvResolvedPath:
    """Resolved physical fabric path for one rendered KV shard message."""

    source_rank: int
    destination_rank: int
    source_nic_id: str
    destination_nic_id: str
    source_switch_id: str
    destination_switch_id: str
    link_ids: tuple[str, ...]
    bottleneck_rate_bps: int
    propagation_delay_ps: int

    def to_json(self) -> dict[str, object]:
        return {
            "source_rank": self.source_rank,
            "destination_rank": self.destination_rank,
            "source_nic_id": self.source_nic_id,
            "destination_nic_id": self.destination_nic_id,
            "source_switch_id": self.source_switch_id,
            "destination_switch_id": self.destination_switch_id,
            "link_ids": list(self.link_ids),
            "link_count": len(self.link_ids),
            "bottleneck_rate_bps": self.bottleneck_rate_bps,
            "propagation_delay_ps": self.propagation_delay_ps,
        }


@dataclass(frozen=True)
class PacketKvHandoffArtifact:
    """Read-only projection of one rendered and completed packet handoff."""

    request_id: str
    aggregate_kv_bytes: int
    chunk_bytes: tuple[int, ...]
    messages: tuple[GoalMessage, ...]
    flows: tuple[FlowCompletion, ...]
    goal_path: Path
    goal_binary_path: Path
    completion_csv_path: Path
    manifest_path: Path
    goal_completion_time_ps: int | None
    first_packet_start_ps: int
    last_required_arrival_ps: int
    quiescent: bool
    topology_path: Path | None = None
    resolved_paths: tuple[PacketKvResolvedPath, ...] = ()
    target_topology_summary: dict[str, object] | None = None

    @property
    def packet_service_ps(self) -> int:
        return self.last_required_arrival_ps - self.first_packet_start_ps

    def to_json(self) -> dict[str, object]:
        artifacts: dict[str, str] = {
            "goal": self.goal_path.name,
            "goal_binary": self.goal_binary_path.name,
            "completion_csv": self.completion_csv_path.name,
            "manifest": self.manifest_path.name,
        }
        if self.topology_path is not None:
            artifacts["topology"] = self.topology_path.name
        payload: dict[str, object] = {
            "schema": PACKET_KV_HANDOFF_SCHEMA,
            "request_id": self.request_id,
            "aggregate_kv_bytes": self.aggregate_kv_bytes,
            "chunk_bytes": list(self.chunk_bytes),
            "messages": [_message_json(message) for message in self.messages],
            "flows": [asdict(flow) for flow in self.flows],
            "artifacts": artifacts,
            "goal_completion_time_ps": self.goal_completion_time_ps,
            "first_packet_start_ps": self.first_packet_start_ps,
            "last_required_arrival_ps": self.last_required_arrival_ps,
            "packet_service_ps": self.packet_service_ps,
            "quiescent": self.quiescent,
        }
        if self.target_topology_summary is not None:
            payload["target_topology"] = dict(self.target_topology_summary)
            payload["resolved_paths"] = [
                path.to_json() for path in self.resolved_paths
            ]
        return payload


@dataclass
class PacketKvHandoffPolicy:
    """Render one request's rank-local KV shards and price their last arrival."""

    artifact_dir: Path
    linkspeed_bps: int
    txt2bin: Path
    htsim_rnic: Path
    pcie_submission_ps: int = 20_000_000
    prefill_ranks: tuple[int, ...] = _DEFAULT_PREFILL_RANKS
    decode_ranks: tuple[int, ...] = _DEFAULT_DECODE_RANKS
    profile: str = "rnic-nn"
    tag: int = DEFAULT_PACKET_KV_TAG
    timeout_s: int = 600
    deployment: DisaggregatedDeploymentManifests | None = None
    prefill_node_id: str | None = None
    decode_node_id: str | None = None
    prbs_seed: int = 1
    ring_wire_capacity_bytes: int | None = None
    ring_window_ps: int | None = None
    artifacts: list[PacketKvHandoffArtifact] = field(
        default_factory=list,
        init=False,
        repr=False,
    )
    _clos_projection: DisaggregatedClosProjection | None = field(
        default=None,
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_dir, Path):
            raise TypeError("artifact_dir must be a Path")
        for name in ("txt2bin", "htsim_rnic"):
            path = getattr(self, name)
            if not isinstance(path, Path):
                raise TypeError(f"{name} must be a Path")
            if not path.is_file():
                raise FileNotFoundError(f"{name} does not exist: {path}")
        _positive_int("linkspeed_bps", self.linkspeed_bps)
        _positive_int("pcie_submission_ps", self.pcie_submission_ps)
        if self.pcie_submission_ps % 1_000:
            raise ValueError("pcie_submission_ps must be a whole GOAL nanosecond")
        _nonnegative_int("prbs_seed", self.prbs_seed)
        if self.ring_wire_capacity_bytes is not None:
            _positive_int("ring_wire_capacity_bytes", self.ring_wire_capacity_bytes)
        if self.ring_window_ps is not None:
            _positive_int("ring_window_ps", self.ring_window_ps)

        if self.deployment is None:
            if self.prefill_node_id is not None or self.decode_node_id is not None:
                raise ValueError(
                    "prefill_node_id and decode_node_id require deployment manifests"
                )
            if self.ring_wire_capacity_bytes is not None:
                raise ValueError(
                    "ring_wire_capacity_bytes requires a physical target deployment"
                )
            if self.ring_window_ps is not None:
                raise ValueError(
                    "ring_window_ps requires a physical target deployment"
                )
            self.prefill_ranks = _rank_tuple("prefill_ranks", self.prefill_ranks)
            self.decode_ranks = _rank_tuple("decode_ranks", self.decode_ranks)
            if self.profile != "rnic-nn":
                raise ValueError(
                    "the accepted bounded packet KV arm requires profile='rnic-nn'"
                )
        else:
            if not isinstance(self.deployment, DisaggregatedDeploymentManifests):
                raise TypeError(
                    "deployment must be a DisaggregatedDeploymentManifests"
                )
            self.deployment.validate()
            if not self.deployment.fabric.physical_rendering_enabled:
                raise ValueError(
                    "target-topology packet KV handoff requires enabled physical rendering"
                )
            if self.prefill_node_id is None or self.decode_node_id is None:
                raise ValueError(
                    "target-topology packet KV handoff requires prefill_node_id and decode_node_id"
                )
            derived_prefill = _derive_role_node_ranks(
                self.deployment, self.prefill_node_id, ServingPoolRole.PREFILL
            )
            derived_decode = _derive_role_node_ranks(
                self.deployment, self.decode_node_id, ServingPoolRole.DECODE
            )
            if (
                self.prefill_ranks != _DEFAULT_PREFILL_RANKS
                and self.prefill_ranks != derived_prefill
            ):
                raise ValueError(
                    "explicit prefill_ranks disagree with role-derived node placement"
                )
            if (
                self.decode_ranks != _DEFAULT_DECODE_RANKS
                and self.decode_ranks != derived_decode
            ):
                raise ValueError(
                    "explicit decode_ranks disagree with role-derived node placement"
                )
            self.prefill_ranks = derived_prefill
            self.decode_ranks = derived_decode
            if self.profile not in ("rnic-cn", "rnic-nn"):
                raise ValueError(
                    "target-topology packet KV arm requires profile in ('rnic-cn', 'rnic-nn')"
                )
            if self.profile == "rnic-nn" and self.ring_wire_capacity_bytes is not None:
                raise ValueError(
                    "ring_wire_capacity_bytes is valid only for profile='rnic-cn'"
                )
            if self.profile == "rnic-nn" and self.ring_window_ps is not None:
                raise ValueError(
                    "ring_window_ps is valid only for profile='rnic-cn'"
                )
            from simllm.backends.rail_topology import project_disaggregated_clos

            projection = project_disaggregated_clos(
                self.deployment.fabric, linkspeed_bps=self.linkspeed_bps
            )
            rank_count = len(self.deployment.placement.ranks)
            if projection.endpoint_by_rank != tuple(range(rank_count)):
                raise ValueError(
                    "target-topology packet KV handoff requires identity GPU-to-leaf-slot order"
                )
            if self.profile == "rnic-cn":
                minimum_ring = projection.required_ring_wire_capacity_bytes()
                if (
                    self.ring_wire_capacity_bytes is not None
                    and self.ring_wire_capacity_bytes < minimum_ring
                ):
                    raise ValueError(
                        f"ring_wire_capacity_bytes ({self.ring_wire_capacity_bytes}) "
                        f"is below the Clos Ring-CAM requirement ({minimum_ring})"
                    )
            self._clos_projection = projection

        if len(self.prefill_ranks) != len(self.decode_ranks):
            raise ValueError("prefill and decode rank sets must have equal width")
        if set(self.prefill_ranks) & set(self.decode_ranks):
            raise ValueError("prefill and decode rank sets must be disjoint")
        _positive_int("tag", self.tag)
        _positive_int("timeout_s", self.timeout_s)

    def _chunks(self, kv_bytes: int) -> tuple[int, ...]:
        kv_bytes = _positive_int("kv_bytes", kv_bytes)
        width = len(self.prefill_ranks)
        if kv_bytes < width:
            raise ValueError("kv_bytes must permit one positive chunk per rank pair")
        quotient, remainder = divmod(kv_bytes, width)
        chunks = tuple(
            quotient + (1 if index < remainder else 0) for index in range(width)
        )
        if any(chunk <= 0 for chunk in chunks) or sum(chunks) != kv_bytes:
            raise RuntimeError("KV chunk partition did not conserve aggregate bytes")
        return chunks

    def _request_dir(self, request_id: str) -> Path:
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("request_id must be a nonblank string")
        digest = hashlib.sha256(request_id.encode("utf-8")).hexdigest()[:16]
        return self.artifact_dir / f"request-{digest}"

    def _resolve_target_paths(
        self, trace: GoalTrace
    ) -> tuple[PacketKvResolvedPath, ...]:
        assert self.deployment is not None
        fabric = self.deployment.fabric
        raw_paths = fabric.resolve_goal_paths(trace)
        if len(raw_paths) != len(trace.messages):
            raise RuntimeError("resolved path count disagrees with rendered GOAL")
        resolved: list[PacketKvResolvedPath] = []
        for message, links in zip(trace.messages, raw_paths, strict=True):
            if len(links) != 4:
                raise RuntimeError(
                    "cross-pool target KV handoff must traverse a four-link Clos path"
                )
            src_nic = fabric.by_nic(fabric.by_rank(message.source_rank).nic_id)
            dst_nic = fabric.by_nic(fabric.by_rank(message.destination_rank).nic_id)
            assert src_nic.switch_id is not None and dst_nic.switch_id is not None
            if src_nic.switch_id == dst_nic.switch_id:
                raise RuntimeError(
                    "prefill and decode ranks must not share a leaf switch"
                )
            switch_hops = 3
            switch_delay = switch_hops * (fabric.switch_latency_ps or 0)
            propagation_ps = (
                sum(link.propagation_delay_ps for link in links) + switch_delay
            )
            bottleneck_bps = min(link.link_rate_bps for link in links)
            resolved.append(
                PacketKvResolvedPath(
                    source_rank=message.source_rank,
                    destination_rank=message.destination_rank,
                    source_nic_id=src_nic.nic_id,
                    destination_nic_id=dst_nic.nic_id,
                    source_switch_id=src_nic.switch_id,
                    destination_switch_id=dst_nic.switch_id,
                    link_ids=tuple(link.link_id for link in links),
                    bottleneck_rate_bps=bottleneck_bps,
                    propagation_delay_ps=propagation_ps,
                )
            )
        return tuple(resolved)

    def _render(
        self,
        request_id: str,
        chunks: tuple[int, ...],
    ) -> tuple[
        GoalTrace,
        Path,
        Path,
        Path,
        Path,
        Path | None,
        tuple[PacketKvResolvedPath, ...],
    ]:
        request_dir = self._request_dir(request_id)
        request_dir.mkdir(parents=True, exist_ok=False)
        goal_path = request_dir / "kv-handoff.goal"
        binary_path = request_dir / "kv-handoff.bin"
        completion_path = request_dir / "flow-completions.csv"
        manifest_path = request_dir / "packet-handoff.json"

        num_ranks = (
            len(self.deployment.placement.ranks)
            if self.deployment is not None
            else max((*self.prefill_ranks, *self.decode_ranks)) + 1
        )
        trace = GoalTrace(num_ranks)
        operation_id = (
            f"kv-handoff-{hashlib.sha256(request_id.encode()).hexdigest()[:16]}"
        )
        after = {
            rank: trace.rank(rank).calc(
                self.pcie_submission_ps // 1_000,
                operation_id=operation_id,
            )
            for rank in self.prefill_ranks
        }
        send_bytes = {
            (source, destination): chunk
            for source, destination, chunk in zip(
                self.prefill_ranks,
                self.decode_ranks,
                chunks,
                strict=True,
            )
        }
        pairwise_all_to_allv(
            trace,
            [*self.prefill_ranks, *self.decode_ranks],
            send_bytes,
            self.tag,
            after,
            operation_id=operation_id,
            request_send_bytes={
                pair: ((request_id, payload_bytes),)
                for pair, payload_bytes in send_bytes.items()
            },
        )
        resolved_paths: tuple[PacketKvResolvedPath, ...] = ()
        topology_path: Path | None = None
        if self.deployment is not None:
            resolved_paths = self._resolve_target_paths(trace)
            if self.profile == "rnic-cn":
                assert self._clos_projection is not None
                topology_path = request_dir / "target-clos.topo"
                topology_path.write_text(
                    self._clos_projection.topology_text,
                    encoding="utf-8",
                    newline="\n",
                )
        trace.write(goal_path)
        to_binary(goal_path, binary_path, tool=self.txt2bin)
        return (
            trace,
            goal_path,
            binary_path,
            completion_path,
            manifest_path,
            topology_path,
            resolved_paths,
        )

    @staticmethod
    def _validate_flow_projection(
        messages: tuple[GoalMessage, ...],
        flows: tuple[FlowCompletion, ...],
    ) -> None:
        expected = sorted(
            (
                message.source_rank,
                message.destination_rank,
                message.tag,
                message.payload_bytes,
            )
            for message in messages
        )
        observed = sorted(
            (flow.source, flow.destination, flow.tag, flow.payload_bytes)
            for flow in flows
        )
        if observed != expected:
            raise RuntimeError(
                "backend flows do not conserve rendered endpoints, tags and bytes"
            )

    def _validate_target_backend_manifest(
        self,
        manifest_lines: list[str],
        rank_count: int,
        topology_path: Path | None,
    ) -> dict[str, object]:
        joined = "\n".join(manifest_lines)
        required_tokens = [
            f"profile={self.profile}",
            "resolved_rank_mapping=gpu-rank",
            f"ranks={rank_count}",
            "nics=1",
            f"physical_nodes={rank_count}",
            f"endpoint_link_bps={self.linkspeed_bps}",
            "physical_quiescence=verified",
        ]
        if self.profile == "rnic-cn":
            assert topology_path is not None
            required_tokens.extend(
                [
                    f"topology={topology_path}",
                    "clos_tiers=2",
                    "switch=ns-tm3",
                    "latency_source=topology-file",
                ]
            )
            if self.ring_window_ps is not None:
                required_tokens.append(f"ring_window_ps={self.ring_window_ps}")
        for token in required_tokens:
            if token not in joined:
                raise RuntimeError(
                    f"backend RNIC manifest missing required target token {token!r}"
                )
        assert self.deployment is not None
        assert self._clos_projection is not None
        return {
            "topology_name": self.deployment.fabric.topology_name,
            "evidence_class": self.deployment.fabric.evidence_class,
            "prefill_node_id": self.prefill_node_id,
            "decode_node_id": self.decode_node_id,
            "prefill_ranks": list(self.prefill_ranks),
            "decode_ranks": list(self.decode_ranks),
            "rank_count": rank_count,
            "leaf_switches": self._clos_projection.leaf_count,
            "spine_switches": self._clos_projection.spine_count,
            "link_count": len(self.deployment.fabric.links),
            "profile": self.profile,
            "linkspeed_bps": self.linkspeed_bps,
        }

    def schedule(
        self,
        *,
        submitted_at_ps: int,
        request_id: str,
        kv_bytes: int,
    ) -> KvHandoffEvent:
        """Run the packet arm and return its sole immutable timing projection."""

        if isinstance(submitted_at_ps, bool) or type(submitted_at_ps) is not int:
            raise TypeError("submitted_at_ps must be an integer")
        if submitted_at_ps < 0:
            raise ValueError("submitted_at_ps must be nonnegative")
        chunks = self._chunks(kv_bytes)
        from simllm.backends.htsim_rnic import HtsimRnicConfig, run_htsim_rnic

        (
            trace,
            goal_path,
            binary_path,
            completion_path,
            manifest_path,
            topology_path,
            resolved_paths,
        ) = self._render(
            request_id,
            chunks,
        )
        extra_flags: dict[str, str] = {}
        if self.deployment is not None:
            rank_count = len(self.deployment.placement.ranks)
            extra_flags["-nodes"] = str(rank_count)
            extra_flags["-goal_rank_mapping"] = "gpu-rank"
            if self.profile == "rnic-cn":
                assert self._clos_projection is not None
                minimum_ring = self._clos_projection.required_ring_wire_capacity_bytes()
                ring_bytes = (
                    self.ring_wire_capacity_bytes
                    if self.ring_wire_capacity_bytes is not None
                    else _next_power_of_two_at_least(minimum_ring)
                )
                extra_flags["-rnic_cn_prbs_seed"] = str(self.prbs_seed)
                extra_flags["-rnic_cn_ring_capacity_bytes"] = str(ring_bytes)
                if self.ring_window_ps is not None:
                    extra_flags["-rnic_cn_ring_window_ps"] = str(self.ring_window_ps)
            else:
                propagations = {path.propagation_delay_ps for path in resolved_paths}
                if len(propagations) != 1:
                    raise RuntimeError(
                        "rnic-nn target projection requires uniform resolved path propagation"
                    )
                extra_flags["-rnic_nn_propagation_ps"] = str(next(iter(propagations)))

        run = run_htsim_rnic(
            HtsimRnicConfig(
                goal_bin=binary_path,
                profile=self.profile,
                linkspeed_bps=self.linkspeed_bps,
                completion_csv=completion_path,
                topology=topology_path,
                extra_flags=extra_flags,
            ),
            binary=self.htsim_rnic,
            timeout_s=self.timeout_s,
        )
        flows = tuple(run.flows)
        messages = trace.messages
        if len(messages) != len(self.prefill_ranks) or len(flows) != len(messages):
            raise RuntimeError("packet handoff must produce one flow per rank pair")
        if any(flow.profile != self.profile for flow in flows):
            raise RuntimeError("backend completion profile disagrees with policy")
        self._validate_flow_projection(messages, flows)
        target_summary: dict[str, object] | None = None
        if self.deployment is not None:
            target_summary = self._validate_target_backend_manifest(
                run.manifest,
                len(self.deployment.placement.ranks),
                topology_path,
            )
            if self.profile == "rnic-cn":
                target_summary["ring_wire_capacity_bytes"] = int(
                    extra_flags["-rnic_cn_ring_capacity_bytes"]
                )
                target_summary["prbs_seed"] = self.prbs_seed
                if self.ring_window_ps is not None:
                    target_summary["ring_window_ps"] = self.ring_window_ps
            else:
                target_summary["resolved_forward_propagation_ps"] = int(
                    extra_flags["-rnic_nn_propagation_ps"]
                )
        first_packet_start = min(flow.start_time_ps for flow in flows)
        last_required_arrival = max(flow.completion_time_ps for flow in flows)
        if first_packet_start != self.pcie_submission_ps:
            raise RuntimeError(
                "first packet service did not start at the declared PCIe boundary"
            )
        if any(flow.start_time_ps < self.pcie_submission_ps for flow in flows):
            raise RuntimeError("a packet started before PCIe submission completed")
        if last_required_arrival <= first_packet_start:
            raise RuntimeError("packet handoff has no positive service interval")

        artifact = PacketKvHandoffArtifact(
            request_id=request_id,
            aggregate_kv_bytes=kv_bytes,
            chunk_bytes=chunks,
            messages=messages,
            flows=flows,
            goal_path=goal_path,
            goal_binary_path=binary_path,
            completion_csv_path=completion_path,
            manifest_path=manifest_path,
            goal_completion_time_ps=run.goal_completion_time_ps,
            first_packet_start_ps=first_packet_start,
            last_required_arrival_ps=last_required_arrival,
            quiescent=run.quiescent,
            topology_path=topology_path,
            resolved_paths=resolved_paths,
            target_topology_summary=target_summary,
        )
        manifest_path.write_text(
            json.dumps(artifact.to_json(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        self.artifacts.append(artifact)
        return KvHandoffEvent(
            request_id=request_id,
            kv_bytes=kv_bytes,
            submitted_at_ps=submitted_at_ps,
            eligible_at_ps=submitted_at_ps + self.pcie_submission_ps,
            started_at_ps=submitted_at_ps + first_packet_start,
            finished_at_ps=submitted_at_ps + last_required_arrival,
            completed_at_ps=submitted_at_ps + last_required_arrival,
            pricing_arm="packet",
            authority=PACKET_KV_HANDOFF_AUTHORITY,
        )

    def apply(
        self,
        clock: VirtualClock,
        *,
        request_id: str,
        kv_bytes: int,
    ) -> KvHandoffEvent:
        """Run one packet handoff and advance the session to its last arrival."""

        if not isinstance(clock, VirtualClock):
            raise TypeError("clock must be a VirtualClock")
        event = self.schedule(
            submitted_at_ps=clock.now_ps,
            request_id=request_id,
            kv_bytes=kv_bytes,
        )
        clock.advance_to(event.completed_at_ps)
        return event


__all__ = [
    "DEFAULT_PACKET_KV_TAG",
    "PACKET_KV_HANDOFF_SCHEMA",
    "PacketKvHandoffArtifact",
    "PacketKvHandoffPolicy",
    "PacketKvResolvedPath",
]
