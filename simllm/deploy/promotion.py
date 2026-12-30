# SPDX-FileCopyrightText: Copyright (c) 2026 Yifeng Wang
# SPDX-License-Identifier: Apache-2.0
"""Wave P-4 promotion protocol joining frontier points to placement, execution, and simulation records."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

from simllm.core._wire import (
    _array,
    _enum_value,
    _fields,
    _integer,
    _object,
    _require_tuple,
    _string,
)
from simllm.core.execution import ExecutionGraph, ExecutionResult
from simllm.core.execution_io import (
    execution_graph_from_json,
    execution_graph_to_json,
    execution_result_from_json,
    execution_result_to_json,
    operation_participant_ranks,
    validate_execution_graph,
)
from simllm.core.precision import (
    RUN_PROVENANCE_SCHEMA,
    RUN_PROVENANCE_V2_SCHEMA,
    RunProvenance,
    RunProvenanceV2,
    run_provenance_from_json,
    run_provenance_to_json,
    run_provenance_v2_from_json,
    run_provenance_v2_to_json,
)
from simllm.core.step import StepResult
from simllm.core.step_io import step_result_from_json, step_result_to_json
from simllm.deploy.candidate import (
    DeploymentCandidate,
    candidate_from_json,
    candidate_key,
    candidate_to_json,
    check_feasibility,
)
from simllm.deploy.estimator import (
    PICOSECONDS_PER_SECOND,
    EstimateStamp,
    EstimatorClass,
    estimate_stamp_from_json,
    estimate_stamp_to_json,
)
from simllm.deploy.frontier import (
    FrontierPoint,
    FrontierRecord,
    PointClass,
    ScanInputs,
    pareto_front,
    scan,
)
from simllm.deploy.loop import SurrogateLoopResult
from simllm.deploy.structural import (
    DECLARED_CLOS_ENDPOINTS_PER_LEAF,
    PoolHostPacking,
    RenderedCandidateManifests,
    render_host_packing,
)
from simllm.placement.disaggregated import DisaggregatedDeploymentManifests
from simllm.placement.manifest import (
    FABRIC_SCHEMA,
    PLACEMENT_SCHEMA,
    FabricLink,
    FabricNodePlacement,
    FabricSwitchPlacement,
    FabricSwitchPort,
    FabricTopologyManifest,
    GpuFabricPlacement,
    GroupMembership,
    NicFabricPlacement,
    PlacementManifest,
    RankPlacement,
)
from simllm.placement.mapper import RankMapper

DEPLOYMENT_PROMOTION_RECORD_SCHEMA = "simllm-deployment-promotion-record-v1"
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def _canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _sha256(value: object, path: str) -> str:
    digest = _string(value, path)
    if _SHA256_RE.fullmatch(digest) is None:
        raise ValueError(f"{path}: expected 64 lowercase hexadecimal digits")
    return digest


def _require_bool(value: object, path: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{path}: expected a boolean")
    return value


def _fraction(value: object, path: str) -> Fraction:
    if not isinstance(value, Fraction):
        raise TypeError(f"{path}: expected Fraction")
    if value <= 0:
        raise ValueError(f"{path}: must be positive")
    return value


def _fraction_to_json(value: Fraction) -> dict[str, int]:
    _fraction(value, "fraction")
    return {"numerator": value.numerator, "denominator": value.denominator}


def _fraction_from_json(value: object, path: str) -> Fraction:
    payload = _object(value, path)
    _fields(payload, path, required={"numerator", "denominator"})
    return Fraction(
        _integer(payload["numerator"], f"{path}.numerator", minimum=1),
        _integer(payload["denominator"], f"{path}.denominator", minimum=1),
    )


def _frontier_point_to_json(point: FrontierPoint) -> dict[str, Any]:
    point.__post_init__()
    return {
        "candidate_key": point.candidate_key,
        "configuration_id": point.configuration_id,
        "batch_per_gpu": point.batch_per_gpu,
        "x_tokens_per_second_per_request": _fraction_to_json(
            point.x_tokens_per_second_per_request
        ),
        "y_tokens_per_second_per_gpu": _fraction_to_json(
            point.y_tokens_per_second_per_gpu
        ),
        "point_class": point.point_class.value,
        "step_ps": point.step_ps,
        "stamp": estimate_stamp_to_json(point.stamp),
    }


def _frontier_point_from_json(value: object, path: str) -> FrontierPoint:
    payload = _object(value, path)
    _fields(
        payload,
        path,
        required={
            "candidate_key",
            "configuration_id",
            "batch_per_gpu",
            "x_tokens_per_second_per_request",
            "y_tokens_per_second_per_gpu",
            "point_class",
            "step_ps",
            "stamp",
        },
    )
    return FrontierPoint(
        candidate_key=_sha256(payload["candidate_key"], f"{path}.candidate_key"),
        configuration_id=_string(
            payload["configuration_id"], f"{path}.configuration_id"
        ),
        batch_per_gpu=_integer(payload["batch_per_gpu"], f"{path}.batch_per_gpu", minimum=1),
        x_tokens_per_second_per_request=_fraction_from_json(
            payload["x_tokens_per_second_per_request"],
            f"{path}.x_tokens_per_second_per_request",
        ),
        y_tokens_per_second_per_gpu=_fraction_from_json(
            payload["y_tokens_per_second_per_gpu"],
            f"{path}.y_tokens_per_second_per_gpu",
        ),
        point_class=_enum_value(
            PointClass, payload["point_class"], f"{path}.point_class"
        ),
        step_ps=_integer(payload["step_ps"], f"{path}.step_ps", minimum=1),
        stamp=estimate_stamp_from_json(payload["stamp"]),
    )


def _placement_to_dict(placement: PlacementManifest) -> dict[str, Any]:
    raw = asdict(placement)
    for rank in raw["ranks"]:
        if rank["pool_role"] is None:
            del rank["pool_role"]
    return raw


def _placement_from_dict(raw_obj: object, path: str) -> PlacementManifest:
    raw = dict(_object(raw_obj, path))
    if raw.get("schema") != PLACEMENT_SCHEMA:
        raise ValueError(f"{path}.schema: unsupported schema {raw.get('schema')!r}")
    ranks = []
    for index, r_obj in enumerate(_array(raw.get("ranks"), f"{path}.ranks")):
        r = dict(_object(r_obj, f"{path}.ranks[{index}]"))
        groups_raw = dict(_object(r.pop("groups", {}), f"{path}.ranks[{index}].groups"))
        groups = {
            name: GroupMembership(**dict(_object(g, f"{path}.groups.{name}")))
            for name, g in groups_raw.items()
        }
        layer_range = r.pop("pipeline_layer_range", None)
        expert_raw = dict(
            _object(r.pop("local_expert_ids", {}), f"{path}.ranks[{index}].local_expert_ids")
        )
        expert_ids = {int(layer): list(ids) for layer, ids in expert_raw.items()}
        ranks.append(
            RankPlacement(
                **r,
                groups=groups,
                pipeline_layer_range=tuple(layer_range) if layer_range else None,
                local_expert_ids=expert_ids,
            )
        )
    return PlacementManifest(
        ranks=ranks,
        source=raw.get("source", "declared"),
        framework=raw.get("framework"),
        framework_version=raw.get("framework_version"),
    )


def _fabric_from_dict(raw_obj: object, path: str) -> FabricTopologyManifest:
    from simllm.placement.peer_topology import PeerFabric

    raw = dict(_object(raw_obj, path))
    if raw.get("schema") != FABRIC_SCHEMA:
        raise ValueError(f"{path}.schema: unsupported schema {raw.get('schema')!r}")
    nodes = []
    for index, node_obj in enumerate(_array(raw.get("nodes"), f"{path}.nodes")):
        node = dict(_object(node_obj, f"{path}.nodes[{index}]"))
        nodes.append(
            FabricNodePlacement(
                node_id=node["node_id"],
                pool_role=node["pool_role"],
                gpus=tuple(
                    GpuFabricPlacement(**gpu) for gpu in node.get("gpus", ())
                ),
                nics=tuple(
                    NicFabricPlacement(**nic) for nic in node.get("nics", ())
                ),
            )
        )
    switches = tuple(
        FabricSwitchPlacement(
            switch_id=switch["switch_id"],
            tier=switch["tier"],
            ports=tuple(
                FabricSwitchPort(**port) for port in switch.get("ports", ())
            ),
        )
        for switch in raw.get("switches", ())
    )
    links = tuple(FabricLink(**link) for link in raw.get("links", ()))
    return FabricTopologyManifest(
        nodes=nodes,
        goal_rank_mapping=raw.get("goal_rank_mapping", "gpu-rank"),
        source=raw.get("source", "declared"),
        physical_rendering_enabled=raw.get("physical_rendering_enabled", False),
        topology_name=raw.get("topology_name"),
        evidence_class=raw.get("evidence_class"),
        switch_latency_ps=raw.get("switch_latency_ps"),
        switches=switches,
        links=links,
        peer_fabrics=tuple(
            PeerFabric.from_dict(row) for row in raw.get("peer_fabrics", ())
        ),
    )


def _pool_rank_sets(
    candidate: DeploymentCandidate,
    rendered: RenderedCandidateManifests,
) -> dict[str, set[int]]:
    """Return the exact role-isolated global rank partition from host packing."""

    by_role: dict[str, set[int]] = {}
    cursor = 0
    for pool in rendered.host_packing.pools:
        ranks = set(range(cursor, cursor + pool.pool_gpus))
        by_role[pool.role] = ranks
        cursor += pool.pool_gpus
    manifest_ranks = {rank.global_rank for rank in rendered.placement.ranks}
    if set().union(*by_role.values()) != manifest_ranks:
        raise ValueError(
            "rendered placement global ranks do not match host_packing pool partition"
        )
    declared_roles = tuple(pool.role for pool in candidate.pools)
    if tuple(by_role) != declared_roles:
        raise ValueError(
            "rendered host_packing pool roles disagree with candidate.pools order"
        )
    return by_role


@dataclass(frozen=True, slots=True)
class PromotedExecutionRecord:
    """One lowered ExecutionGraph bound to a candidate role pool and batch size."""

    candidate_key: str
    pool_role: str
    engine_index: int
    batch_per_gpu: int
    participant_global_ranks: tuple[int, ...]
    execution_graph: ExecutionGraph
    execution_graph_sha256: str | None = None

    def __post_init__(self) -> None:
        _sha256(self.candidate_key, "execution.candidate_key")
        _string(self.pool_role, "execution.pool_role")
        _integer(self.engine_index, "execution.engine_index", nonnegative=True)
        _integer(self.batch_per_gpu, "execution.batch_per_gpu", minimum=1)
        ranks = _require_tuple(
            self.participant_global_ranks,
            "execution.participant_global_ranks",
        )
        if not ranks:
            raise ValueError("execution.participant_global_ranks: must be nonempty")
        checked_ranks = tuple(
            _integer(r, f"execution.participant_global_ranks[{idx}]", nonnegative=True)
            for idx, r in enumerate(ranks)
        )
        if tuple(sorted(set(checked_ranks))) != checked_ranks:
            raise ValueError(
                "execution.participant_global_ranks: must be strictly sorted and unique"
            )
        if not isinstance(self.execution_graph, ExecutionGraph):
            raise TypeError("execution.execution_graph: expected ExecutionGraph")
        validate_execution_graph(self.execution_graph)
        observed_ranks = {
            rank
            for op in self.execution_graph.operations
            for rank in operation_participant_ranks(op)
        }
        if not observed_ranks.issubset(set(checked_ranks)):
            outside = sorted(observed_ranks - set(checked_ranks))
            raise ValueError(
                "execution.execution_graph: operation ranks "
                f"{outside} fall outside declared participant_global_ranks"
            )
        computed_sha = _canonical_sha256(execution_graph_to_json(self.execution_graph))
        if self.execution_graph_sha256 is None:
            object.__setattr__(self, "execution_graph_sha256", computed_sha)
        else:
            _sha256(self.execution_graph_sha256, "execution.execution_graph_sha256")
            if self.execution_graph_sha256 != computed_sha:
                raise ValueError(
                    "execution.execution_graph_sha256: digest disagrees with canonical ExecutionGraph JSON"
                )

    @property
    def execution_id(self) -> str:
        return self.execution_graph.execution_id

    @property
    def step_index(self) -> int:
        return self.execution_graph.step_index


@dataclass(frozen=True, slots=True)
class PromotedSimulationRecord:
    """Simulation contracts produced by executing one PromotedExecutionRecord."""

    candidate_key: str
    execution_id: str
    pool_role: str
    batch_per_gpu: int
    authority: str
    step_result: StepResult
    execution_result: ExecutionResult | None = None
    run_provenance: RunProvenance | RunProvenanceV2 | None = None
    requires_physical_topology: bool = False
    step_result_sha256: str | None = None
    execution_result_sha256: str | None = None
    run_provenance_sha256: str | None = None

    def __post_init__(self) -> None:
        _sha256(self.candidate_key, "simulation.candidate_key")
        _string(self.execution_id, "simulation.execution_id")
        _string(self.pool_role, "simulation.pool_role")
        _integer(self.batch_per_gpu, "simulation.batch_per_gpu", minimum=1)
        _string(self.authority, "simulation.authority")
        _require_bool(
            self.requires_physical_topology,
            "simulation.requires_physical_topology",
        )
        if not isinstance(self.step_result, StepResult):
            raise TypeError("simulation.step_result: expected StepResult")
        if self.step_result.step_latency_ps < 0:
            raise ValueError(
                "simulation.step_result.step_latency_ps: promoted step latency must be nonnegative"
            )
        computed_step_sha = _canonical_sha256(step_result_to_json(self.step_result))
        if self.step_result_sha256 is None:
            object.__setattr__(self, "step_result_sha256", computed_step_sha)
        else:
            _sha256(self.step_result_sha256, "simulation.step_result_sha256")
            if self.step_result_sha256 != computed_step_sha:
                raise ValueError(
                    "simulation.step_result_sha256: digest disagrees with canonical StepResult JSON"
                )

        if self.execution_result is not None:
            if not isinstance(self.execution_result, ExecutionResult):
                raise TypeError(
                    "simulation.execution_result: expected ExecutionResult or None"
                )
            if self.execution_result.execution_id != self.execution_id:
                raise ValueError(
                    "simulation.execution_result.execution_id disagrees with simulation.execution_id"
                )
            if self.execution_result.completed_at_ps != self.step_result.completed_at_ps:
                raise ValueError(
                    "simulation.execution_result.completed_at_ps disagrees with step_result.completed_at_ps"
                )
            computed_exec_sha = _canonical_sha256(
                execution_result_to_json(self.execution_result)
            )
            if self.execution_result_sha256 is None:
                object.__setattr__(self, "execution_result_sha256", computed_exec_sha)
            else:
                _sha256(
                    self.execution_result_sha256,
                    "simulation.execution_result_sha256",
                )
                if self.execution_result_sha256 != computed_exec_sha:
                    raise ValueError(
                        "simulation.execution_result_sha256: digest disagrees with canonical ExecutionResult JSON"
                    )
        elif self.execution_result_sha256 is not None:
            raise ValueError(
                "simulation.execution_result_sha256: must be None when execution_result is absent"
            )

        if self.run_provenance is not None:
            if isinstance(self.run_provenance, RunProvenance):
                prov_json = run_provenance_to_json(self.run_provenance)
            elif isinstance(self.run_provenance, RunProvenanceV2):
                prov_json = run_provenance_v2_to_json(self.run_provenance)
            else:
                raise TypeError(
                    "simulation.run_provenance: expected RunProvenance, RunProvenanceV2, or None"
                )
            computed_prov_sha = _canonical_sha256(prov_json)
            if self.run_provenance_sha256 is None:
                object.__setattr__(self, "run_provenance_sha256", computed_prov_sha)
            else:
                _sha256(
                    self.run_provenance_sha256,
                    "simulation.run_provenance_sha256",
                )
                if self.run_provenance_sha256 != computed_prov_sha:
                    raise ValueError(
                        "simulation.run_provenance_sha256: digest disagrees with canonical RunProvenance JSON"
                    )
        elif self.run_provenance_sha256 is not None:
            raise ValueError(
                "simulation.run_provenance_sha256: must be None when run_provenance is absent"
            )

    @property
    def simulated_step_ps(self) -> int:
        return self.step_result.step_latency_ps

    @property
    def simulated_x_tokens_per_second_per_request(self) -> Fraction:
        if self.step_result.step_latency_ps <= 0:
            raise ValueError(
                "simulated_x_tokens_per_second_per_request requires positive step_latency_ps"
            )
        return Fraction(PICOSECONDS_PER_SECOND, self.step_result.step_latency_ps)

    @property
    def simulated_y_tokens_per_second_per_gpu(self) -> Fraction:
        return self.batch_per_gpu * self.simulated_x_tokens_per_second_per_request


@dataclass(frozen=True, slots=True)
class PromotedFrontierPoint:
    """Five-way join of candidate, frontier point + stamp, placement, execution, and simulation."""

    candidate: DeploymentCandidate
    frontier_point: FrontierPoint
    estimate_stamp: EstimateStamp
    rendered_manifests: RenderedCandidateManifests
    executions: tuple[PromotedExecutionRecord, ...]
    simulations: tuple[PromotedSimulationRecord, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.candidate, DeploymentCandidate):
            raise TypeError("promotion.candidate: expected DeploymentCandidate")
        self.candidate.__post_init__()
        key = candidate_key(self.candidate)

        if not isinstance(self.frontier_point, FrontierPoint):
            raise TypeError("promotion.frontier_point: expected FrontierPoint")
        self.frontier_point.__post_init__()
        if self.frontier_point.candidate_key != key:
            raise ValueError(
                "promotion.frontier_point.candidate_key does not match candidate_key(candidate)"
            )
        if self.frontier_point.configuration_id != self.candidate.candidate_id:
            raise ValueError(
                "promotion.frontier_point.configuration_id does not match candidate.candidate_id"
            )

        if not isinstance(self.estimate_stamp, EstimateStamp):
            raise TypeError("promotion.estimate_stamp: expected EstimateStamp")
        self.estimate_stamp.__post_init__()
        if self.estimate_stamp.candidate_key != key:
            raise ValueError(
                "promotion.estimate_stamp.candidate_key does not match candidate_key(candidate)"
            )
        if (
            self.estimate_stamp.estimator_class is EstimatorClass.ESTIMATE
            and self.estimate_stamp != self.frontier_point.stamp
        ):
            raise ValueError(
                "promotion.estimate_stamp disagrees with frontier_point.stamp"
            )

        if not isinstance(self.rendered_manifests, RenderedCandidateManifests):
            raise TypeError(
                "promotion.rendered_manifests: expected RenderedCandidateManifests"
            )
        if self.rendered_manifests.candidate_key != key:
            raise ValueError(
                "promotion.rendered_manifests.candidate_key does not match candidate_key(candidate)"
            )
        if self.rendered_manifests.candidate_id != self.candidate.candidate_id:
            raise ValueError(
                "promotion.rendered_manifests.candidate_id does not match candidate.candidate_id"
            )
        if self.rendered_manifests.host_packing.candidate_key != key:
            raise ValueError(
                "promotion.rendered_manifests.host_packing.candidate_key does not match candidate_key"
            )
        expected_packing = render_host_packing(
            self.candidate,
            gpus_per_node=self.rendered_manifests.host_packing.gpus_per_node,
        )
        if self.rendered_manifests.host_packing != expected_packing:
            raise ValueError(
                "promotion.rendered_manifests.host_packing disagrees with render_host_packing(candidate)"
            )
        DisaggregatedDeploymentManifests(
            placement=self.rendered_manifests.placement,
            fabric=self.rendered_manifests.fabric,
        ).validate()
        RankMapper(
            self.rendered_manifests.placement,
            mode=self.rendered_manifests.fabric.goal_rank_mapping,
            fabric=self.rendered_manifests.fabric,
        )
        role_ranks = _pool_rank_sets(self.candidate, self.rendered_manifests)

        exec_tup = _require_tuple(self.executions, "promotion.executions")
        sim_tup = _require_tuple(self.simulations, "promotion.simulations")
        if not exec_tup:
            raise ValueError("promotion.executions: requires at least one execution record")
        if len(sim_tup) != len(exec_tup):
            raise ValueError(
                "promotion.simulations: must join 1-to-1 with promotion.executions"
            )

        seen_exec_ids: set[str] = set()
        for index, (exec_rec, sim_rec) in enumerate(
            zip(exec_tup, sim_tup, strict=True)
        ):
            if not isinstance(exec_rec, PromotedExecutionRecord):
                raise TypeError(
                    f"promotion.executions[{index}]: expected PromotedExecutionRecord"
                )
            if not isinstance(sim_rec, PromotedSimulationRecord):
                raise TypeError(
                    f"promotion.simulations[{index}]: expected PromotedSimulationRecord"
                )
            if exec_rec.candidate_key != key:
                raise ValueError(
                    f"promotion.executions[{index}].candidate_key does not match candidate_key"
                )
            if sim_rec.candidate_key != key:
                raise ValueError(
                    f"promotion.simulations[{index}].candidate_key does not match candidate_key"
                )
            if exec_rec.execution_id in seen_exec_ids:
                raise ValueError(
                    f"promotion.executions: duplicate execution_id {exec_rec.execution_id!r}"
                )
            seen_exec_ids.add(exec_rec.execution_id)
            if sim_rec.execution_id != exec_rec.execution_id:
                raise ValueError(
                    f"promotion.simulations[{index}].execution_id {sim_rec.execution_id!r} "
                    f"disagrees with execution {exec_rec.execution_id!r}"
                )
            if sim_rec.pool_role != exec_rec.pool_role:
                raise ValueError(
                    f"promotion.simulations[{index}].pool_role disagrees with execution.pool_role"
                )
            if exec_rec.pool_role not in role_ranks:
                raise ValueError(
                    f"promotion.executions[{index}].pool_role {exec_rec.pool_role!r} "
                    "is absent from rendered candidate pools"
                )
            allowed_ranks = role_ranks[exec_rec.pool_role]
            if not set(exec_rec.participant_global_ranks).issubset(allowed_ranks):
                raise ValueError(
                    f"promotion.executions[{index}].participant_global_ranks "
                    f"{exec_rec.participant_global_ranks} cross outside role {exec_rec.pool_role!r} "
                    f"ranks {sorted(allowed_ranks)}"
                )
            if (
                self.estimate_stamp.estimator_class is EstimatorClass.ESTIMATE
                and exec_rec.batch_per_gpu != self.frontier_point.batch_per_gpu
            ):
                raise ValueError(
                    f"promotion.executions[{index}].batch_per_gpu ({exec_rec.batch_per_gpu}) "
                    f"disagrees with frontier_point.batch_per_gpu ({self.frontier_point.batch_per_gpu})"
                )
            if sim_rec.batch_per_gpu != exec_rec.batch_per_gpu:
                raise ValueError(
                    f"promotion.simulations[{index}].batch_per_gpu disagrees with execution.batch_per_gpu"
                )
            if sim_rec.step_result.step_index != exec_rec.step_index:
                raise ValueError(
                    f"promotion.simulations[{index}].step_result.step_index "
                    f"({sim_rec.step_result.step_index}) disagrees with "
                    f"execution.step_index ({exec_rec.step_index})"
                )
            if (
                exec_rec.execution_graph.operations
                and sim_rec.step_result.step_latency_ps <= 0
            ):
                raise ValueError(
                    f"promotion.simulations[{index}].step_result.step_latency_ps: "
                    "nonempty ExecutionGraph requires positive step latency"
                )
            if (
                sim_rec.requires_physical_topology
                and not self.rendered_manifests.fabric.physical_rendering_enabled
            ):
                raise ValueError(
                    f"promotion.simulations[{index}] requires physical Clos topology rendering, "
                    "but rendered_manifests.fabric.physical_rendering_enabled is False"
                )

    @property
    def candidate_key(self) -> str:
        return self.frontier_point.candidate_key

    @property
    def primary_decode_simulation(self) -> PromotedSimulationRecord:
        for sim in self.simulations:
            if sim.pool_role in {"decode", "combined"} and sim.simulated_step_ps > 0:
                return sim
        for sim in self.simulations:
            if sim.simulated_step_ps > 0:
                return sim
        return self.simulations[-1]

    @property
    def estimate_to_simulation_step_ratio(self) -> Fraction:
        """Exact rational ratio simulated_step_ps / frontier_point.step_ps."""

        sim = self.primary_decode_simulation
        return Fraction(sim.simulated_step_ps, self.frontier_point.step_ps)


PromotionRunner = Callable[
    [DeploymentCandidate, FrontierPoint, RenderedCandidateManifests],
    tuple[tuple[PromotedExecutionRecord, ...], tuple[PromotedSimulationRecord, ...]],
]


def promotion_record_to_json(record: PromotedFrontierPoint) -> dict[str, Any]:
    """Serialize one PromotedFrontierPoint to its strict v1 JSON dictionary."""

    if not isinstance(record, PromotedFrontierPoint):
        raise TypeError("record: expected PromotedFrontierPoint")
    record.__post_init__()
    hp = record.rendered_manifests.host_packing
    return {
        "schema": DEPLOYMENT_PROMOTION_RECORD_SCHEMA,
        "candidate_key": record.candidate_key,
        "candidate": candidate_to_json(record.candidate),
        "frontier_point": _frontier_point_to_json(record.frontier_point),
        "estimate_stamp": estimate_stamp_to_json(record.estimate_stamp),
        "rendered_manifests": {
            "candidate_key": record.rendered_manifests.candidate_key,
            "candidate_id": record.rendered_manifests.candidate_id,
            "gpus_per_node": hp.gpus_per_node,
            "placement": _placement_to_dict(record.rendered_manifests.placement),
            "fabric": record.rendered_manifests.fabric.to_dict(),
        },
        "executions": [
            {
                "candidate_key": ex.candidate_key,
                "pool_role": ex.pool_role,
                "engine_index": ex.engine_index,
                "batch_per_gpu": ex.batch_per_gpu,
                "participant_global_ranks": list(ex.participant_global_ranks),
                "execution_graph_sha256": ex.execution_graph_sha256,
                "execution_graph": execution_graph_to_json(ex.execution_graph),
            }
            for ex in record.executions
        ],
        "simulations": [
            {
                "candidate_key": sim.candidate_key,
                "execution_id": sim.execution_id,
                "pool_role": sim.pool_role,
                "batch_per_gpu": sim.batch_per_gpu,
                "authority": sim.authority,
                "requires_physical_topology": sim.requires_physical_topology,
                "step_result_sha256": sim.step_result_sha256,
                "step_result": step_result_to_json(sim.step_result),
                "execution_result_sha256": sim.execution_result_sha256,
                "execution_result": (
                    execution_result_to_json(sim.execution_result)
                    if sim.execution_result is not None
                    else None
                ),
                "run_provenance_sha256": sim.run_provenance_sha256,
                "run_provenance": (
                    run_provenance_to_json(sim.run_provenance)
                    if isinstance(sim.run_provenance, RunProvenance)
                    else (
                        run_provenance_v2_to_json(sim.run_provenance)
                        if isinstance(sim.run_provenance, RunProvenanceV2)
                        else None
                    )
                ),
            }
            for sim in record.simulations
        ],
    }


def promotion_record_sha256(record: PromotedFrontierPoint) -> str:
    """Return the canonical SHA-256 digest of a PromotedFrontierPoint."""

    return _canonical_sha256(promotion_record_to_json(record))


def promotion_record_from_json(value: object) -> PromotedFrontierPoint:
    """Deserialize and re-validate one PromotedFrontierPoint from v1 JSON."""

    payload = _object(value, "promotion")
    schema = _string(payload.get("schema"), "promotion.schema")
    if schema != DEPLOYMENT_PROMOTION_RECORD_SCHEMA:
        raise ValueError(
            f"promotion.schema: unsupported schema {schema!r}; "
            f"expected {DEPLOYMENT_PROMOTION_RECORD_SCHEMA!r}"
        )
    _fields(
        payload,
        "promotion",
        required={
            "schema",
            "candidate_key",
            "candidate",
            "frontier_point",
            "estimate_stamp",
            "rendered_manifests",
            "executions",
            "simulations",
        },
    )
    top_key = _sha256(payload["candidate_key"], "promotion.candidate_key")
    cand = candidate_from_json(payload["candidate"])
    if candidate_key(cand) != top_key:
        raise ValueError(
            "promotion.candidate_key disagrees with deserialized candidate"
        )
    point = _frontier_point_from_json(
        payload["frontier_point"], "promotion.frontier_point"
    )
    stamp = estimate_stamp_from_json(payload["estimate_stamp"])

    rm_raw = _object(payload["rendered_manifests"], "promotion.rendered_manifests")
    _fields(
        rm_raw,
        "promotion.rendered_manifests",
        required={
            "candidate_key",
            "candidate_id",
            "gpus_per_node",
            "placement",
            "fabric",
        },
    )
    rm_key = _sha256(
        rm_raw["candidate_key"], "promotion.rendered_manifests.candidate_key"
    )
    rm_id = _string(
        rm_raw["candidate_id"], "promotion.rendered_manifests.candidate_id"
    )
    gpn = _integer(
        rm_raw["gpus_per_node"],
        "promotion.rendered_manifests.gpus_per_node",
        minimum=1,
    )
    placement = _placement_from_dict(
        rm_raw["placement"], "promotion.rendered_manifests.placement"
    )
    fabric = _fabric_from_dict(
        rm_raw["fabric"], "promotion.rendered_manifests.fabric"
    )
    packing = render_host_packing(cand, gpus_per_node=gpn)
    rendered = RenderedCandidateManifests(
        candidate_key=rm_key,
        candidate_id=rm_id,
        host_packing=packing,
        placement=placement,
        fabric=fabric,
    )

    executions: list[PromotedExecutionRecord] = []
    for idx, ex_obj in enumerate(_array(payload["executions"], "promotion.executions")):
        epath = f"promotion.executions[{idx}]"
        ex_raw = _object(ex_obj, epath)
        _fields(
            ex_raw,
            epath,
            required={
                "candidate_key",
                "pool_role",
                "engine_index",
                "batch_per_gpu",
                "participant_global_ranks",
                "execution_graph_sha256",
                "execution_graph",
            },
        )
        ranks = tuple(
            _integer(r, f"{epath}.participant_global_ranks[{r_idx}]", nonnegative=True)
            for r_idx, r in enumerate(
                _array(
                    ex_raw["participant_global_ranks"],
                    f"{epath}.participant_global_ranks",
                )
            )
        )
        executions.append(
            PromotedExecutionRecord(
                candidate_key=_sha256(ex_raw["candidate_key"], f"{epath}.candidate_key"),
                pool_role=_string(ex_raw["pool_role"], f"{epath}.pool_role"),
                engine_index=_integer(
                    ex_raw["engine_index"], f"{epath}.engine_index", nonnegative=True
                ),
                batch_per_gpu=_integer(
                    ex_raw["batch_per_gpu"], f"{epath}.batch_per_gpu", minimum=1
                ),
                participant_global_ranks=ranks,
                execution_graph=execution_graph_from_json(ex_raw["execution_graph"]),
                execution_graph_sha256=_sha256(
                    ex_raw["execution_graph_sha256"],
                    f"{epath}.execution_graph_sha256",
                ),
            )
        )

    simulations: list[PromotedSimulationRecord] = []
    for idx, sim_obj in enumerate(
        _array(payload["simulations"], "promotion.simulations")
    ):
        spath = f"promotion.simulations[{idx}]"
        sim_raw = _object(sim_obj, spath)
        _fields(
            sim_raw,
            spath,
            required={
                "candidate_key",
                "execution_id",
                "pool_role",
                "batch_per_gpu",
                "authority",
                "requires_physical_topology",
                "step_result_sha256",
                "step_result",
                "execution_result_sha256",
                "execution_result",
                "run_provenance_sha256",
                "run_provenance",
            },
        )
        exec_res = (
            execution_result_from_json(sim_raw["execution_result"])
            if sim_raw["execution_result"] is not None
            else None
        )
        exec_res_sha = (
            _sha256(
                sim_raw["execution_result_sha256"],
                f"{spath}.execution_result_sha256",
            )
            if sim_raw["execution_result_sha256"] is not None
            else None
        )
        prov_raw = sim_raw["run_provenance"]
        if prov_raw is None:
            prov_val: RunProvenance | RunProvenanceV2 | None = None
        else:
            prov_dict = _object(prov_raw, f"{spath}.run_provenance")
            pschema = prov_dict.get("schema")
            if pschema == RUN_PROVENANCE_SCHEMA:
                prov_val = run_provenance_from_json(prov_dict)
            elif pschema == RUN_PROVENANCE_V2_SCHEMA:
                prov_val = run_provenance_v2_from_json(prov_dict)
            else:
                raise ValueError(
                    f"{spath}.run_provenance.schema: unsupported schema {pschema!r}"
                )
        prov_sha = (
            _sha256(
                sim_raw["run_provenance_sha256"],
                f"{spath}.run_provenance_sha256",
            )
            if sim_raw["run_provenance_sha256"] is not None
            else None
        )
        simulations.append(
            PromotedSimulationRecord(
                candidate_key=_sha256(
                    sim_raw["candidate_key"], f"{spath}.candidate_key"
                ),
                execution_id=_string(sim_raw["execution_id"], f"{spath}.execution_id"),
                pool_role=_string(sim_raw["pool_role"], f"{spath}.pool_role"),
                batch_per_gpu=_integer(
                    sim_raw["batch_per_gpu"], f"{spath}.batch_per_gpu", minimum=1
                ),
                authority=_string(sim_raw["authority"], f"{spath}.authority"),
                step_result=step_result_from_json(sim_raw["step_result"]),
                execution_result=exec_res,
                run_provenance=prov_val,
                requires_physical_topology=_require_bool(
                    sim_raw["requires_physical_topology"],
                    f"{spath}.requires_physical_topology",
                ),
                step_result_sha256=_sha256(
                    sim_raw["step_result_sha256"], f"{spath}.step_result_sha256"
                ),
                execution_result_sha256=exec_res_sha,
                run_provenance_sha256=prov_sha,
            )
        )

    return PromotedFrontierPoint(
        candidate=cand,
        frontier_point=point,
        estimate_stamp=stamp,
        rendered_manifests=rendered,
        executions=tuple(executions),
        simulations=tuple(simulations),
    )


def promote_frontier_point(
    candidate: DeploymentCandidate,
    point: FrontierPoint,
    *,
    inputs: ScanInputs,
    runner: PromotionRunner,
    gpus_per_node: int = DECLARED_CLOS_ENDPOINTS_PER_LEAF,
    render_physical_topology: bool = True,
    rendered_manifests: RenderedCandidateManifests | None = None,
) -> PromotedFrontierPoint:
    """Promote one accepted FrontierPoint through DEPLOY-2 manifests and runner."""

    if not isinstance(candidate, DeploymentCandidate):
        raise TypeError("candidate: expected DeploymentCandidate")
    if not isinstance(point, FrontierPoint):
        raise TypeError("point: expected FrontierPoint")
    if not isinstance(inputs, ScanInputs):
        raise TypeError("inputs: expected ScanInputs")
    if not callable(runner):
        raise TypeError("runner: expected a callable PromotionRunner")
    key = candidate_key(candidate)
    if point.candidate_key != key:
        raise ValueError(
            "point.candidate_key does not match candidate_key(candidate)"
        )
    feasibility = check_feasibility(
        candidate,
        static_rank_bytes_per_pool=inputs.resolve_static_rank_bytes(candidate),
        device_hbm_capacity_bytes=inputs.device_hbm_capacity_bytes,
        structural_rendering=True,
        gpus_per_node=gpus_per_node,
        render_physical_topology=render_physical_topology,
    )
    if not feasibility.accepted or feasibility.rendered is None:
        raise ValueError(
            f"cannot promote rejected candidate {candidate.candidate_id!r}: "
            f"{feasibility.reasons}"
        )
    manifests = (
        rendered_manifests
        if rendered_manifests is not None
        else feasibility.rendered
    )
    executions, simulations = runner(candidate, point, manifests)
    return PromotedFrontierPoint(
        candidate=candidate,
        frontier_point=point,
        estimate_stamp=point.stamp,
        rendered_manifests=manifests,
        executions=executions,
        simulations=simulations,
    )


def promote_surrogate_loop(
    candidate: DeploymentCandidate,
    frontier_point: FrontierPoint,
    loop_result: SurrogateLoopResult,
    *,
    rendered_manifests: RenderedCandidateManifests,
    pool_role: str,
    engine_index: int = 0,
    participant_global_ranks: Sequence[int],
    execution_graphs: Sequence[ExecutionGraph],
    authority: str = "surrogate-serving-loop",
    execution_results: Sequence[ExecutionResult | None] | None = None,
) -> PromotedFrontierPoint:
    """Join a multi-step ESTIMATE-LOOP SurrogateLoopResult to candidate manifests and ExecutionGraphs."""

    if not isinstance(loop_result, SurrogateLoopResult):
        raise TypeError("loop_result: expected SurrogateLoopResult")
    if loop_result.stamp.estimator_class is not EstimatorClass.ESTIMATE_LOOP:
        raise ValueError("loop_result.stamp: expected EstimatorClass.ESTIMATE_LOOP")
    key = candidate_key(candidate)
    if loop_result.stamp.candidate_key != key:
        raise ValueError(
            "loop_result.stamp.candidate_key does not match candidate_key(candidate)"
        )
    emissions = loop_result.emissions
    if not emissions:
        raise ValueError("loop_result.emissions: requires at least one emitted step")
    graphs = tuple(execution_graphs)
    if len(graphs) != len(emissions):
        raise ValueError(
            "execution_graphs length does not match loop_result.emissions length"
        )
    exec_res_list: tuple[ExecutionResult | None, ...]
    if execution_results is None:
        exec_res_list = (None,) * len(emissions)
    else:
        exec_res_list = tuple(execution_results)
        if len(exec_res_list) != len(emissions):
            raise ValueError(
                "execution_results length does not match loop_result.emissions length"
            )
    ranks_tuple = tuple(sorted(int(r) for r in participant_global_ranks))
    exec_records: list[PromotedExecutionRecord] = []
    sim_records: list[PromotedSimulationRecord] = []
    for emission, graph, exec_res in zip(
        emissions, graphs, exec_res_list, strict=True
    ):
        batch = max(1, len(emission.record.scheduled))
        exec_records.append(
            PromotedExecutionRecord(
                candidate_key=key,
                pool_role=pool_role,
                engine_index=engine_index,
                batch_per_gpu=batch,
                participant_global_ranks=ranks_tuple,
                execution_graph=graph,
            )
        )
        sim_records.append(
            PromotedSimulationRecord(
                candidate_key=key,
                execution_id=graph.execution_id,
                pool_role=pool_role,
                batch_per_gpu=batch,
                authority=authority,
                step_result=emission.result,
                execution_result=exec_res,
            )
        )
    return PromotedFrontierPoint(
        candidate=candidate,
        frontier_point=frontier_point,
        estimate_stamp=loop_result.stamp,
        rendered_manifests=rendered_manifests,
        executions=tuple(exec_records),
        simulations=tuple(sim_records),
    )


def scan_with_promotion(
    candidates: Iterable[DeploymentCandidate],
    batches: Iterable[int],
    inputs: ScanInputs,
    *,
    promote: bool = False,
    runner: PromotionRunner | None = None,
    pareto_only: bool = True,
    gpus_per_node: int = DECLARED_CLOS_ENDPOINTS_PER_LEAF,
    render_physical_topology: bool = True,
) -> tuple[FrontierRecord, tuple[PromotedFrontierPoint, ...]]:
    """Run the planning scan and optionally promote accepted frontier points.

    When ``promote=False`` (the default), delegates directly to :func:`scan`
    without touching ``simllm/deploy/frontier.py`` or invoking ``runner``,
    preserving the planning-only ``FrontierRecord`` byte for byte.
    """

    _require_bool(promote, "promote")
    _require_bool(pareto_only, "pareto_only")
    candidate_tuple = tuple(candidates)
    batch_tuple = tuple(batches)
    if not promote:
        return scan(candidate_tuple, batch_tuple, inputs), ()
    if runner is None or not callable(runner):
        raise ValueError("runner: required when promote=True")

    from simllm.deploy.structural import scan_with_placements

    record, placements = scan_with_placements(
        candidate_tuple,
        batch_tuple,
        inputs,
        structural_rendering=True,
        gpus_per_node=gpus_per_node,
        render_physical_topology=render_physical_topology,
    )
    assert isinstance(record, FrontierRecord)
    candidate_by_key = {candidate_key(c): c for c in candidate_tuple}
    manifests_by_key = {m.candidate_key: m for m in placements}
    all_points = tuple(
        point
        for cf in record.candidates
        if cf.accepted
        for point in cf.points
    )
    target_points = pareto_front(all_points) if pareto_only else all_points
    promoted: list[PromotedFrontierPoint] = []
    for point in target_points:
        cand = candidate_by_key[point.candidate_key]
        manifests = manifests_by_key[point.candidate_key]
        executions, simulations = runner(cand, point, manifests)
        promoted.append(
            PromotedFrontierPoint(
                candidate=cand,
                frontier_point=point,
                estimate_stamp=point.stamp,
                rendered_manifests=manifests,
                executions=executions,
                simulations=simulations,
            )
        )
    return record, tuple(promoted)


__all__ = [
    "DEPLOYMENT_PROMOTION_RECORD_SCHEMA",
    "PoolHostPacking",
    "PromotedExecutionRecord",
    "PromotedFrontierPoint",
    "PromotedSimulationRecord",
    "PromotionRunner",
    "promote_frontier_point",
    "promote_surrogate_loop",
    "promotion_record_from_json",
    "promotion_record_sha256",
    "promotion_record_to_json",
    "scan_with_promotion",
]
